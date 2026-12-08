//! Text decoder (Qwen3.5-0.8B hybrid stack) on Metal: prefill of the
//! image + prompt sequence for a batch of pages, then batched greedy decode.
//!
//! Layer `i` is full attention when `(i + 1) % 4 == 0` (3, 7, ..., 23) and
//! Gated DeltaNet otherwise. Every layer: `h += mixer(rms(h))`,
//! `h += down(silu(gate(rms(h))) * up(rms(h)))`.
//!
//! Decode state lives in [`Slots`]: per slot an f16 KV cache for the 6
//! attention layers, the f32 recurrent state and the 3-row conv window for
//! the 18 DeltaNet layers. Rows of a decode step address slots through a
//! small per-step table, so finished rows drop out without moving any state.

use crate::config::Config;
use crate::repeat::{Guard, MAX_PERIOD};
use crate::sys::{self, Arg, Buf, Cmd, Enc, Gpu, Pso};
use crate::weights::{DType, Weights};

pub const HIDDEN: usize = 1024;
const MLP: usize = 3584;
const QKV: usize = 6144;
const ZDIM: usize = 2048;
const GDN_HEADS: usize = 16;
const ATT_HEADS: usize = 8;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
const N_LAYERS: usize = 24;
const N_GDN: usize = 18;
const N_ATT: usize = 6;
const GDN_STATE: usize = GDN_HEADS * 128 * 128;
const SLOT_STATE: usize = N_GDN * GDN_STATE;
const CONV_STATE: usize = N_GDN * 3 * QKV;
/// Keys per split of decode attention (fixed: splits depend only on a row's length).
const ATTN_CHUNK: usize = 256;
/// Vocabulary rows per threadgroup of the fused lm_head + argmax.
const ARGMAX_SPAN: usize = 64;
const EPS: f32 = 1e-6;
/// Stop tokens: `<|im_end|>` and `<|endoftext|>`.
pub const STOP: [i32; 2] = [crate::prompt::IM_END, crate::prompt::END_OF_TEXT];
/// KV cache bytes per cached position of one slot: K and V, f16, for the 6
/// attention layers x 2 KV heads x 256 dims (12 KiB).
pub const KV_BYTES_PER_POSITION: usize = 2 * N_ATT * KV_HEADS * HEAD_DIM * 2;

fn u(x: usize) -> u32 {
    u32::try_from(x).expect("dimension exceeds u32")
}

/// A GPU buffer of `len` bytes, or an error naming `what` (no panic).
fn alloc(gpu: &Gpu, len: usize, what: &str) -> Result<Buf, String> {
    gpu.try_buffer(len).ok_or_else(|| format!("GPU memory: could not allocate {len} bytes for {what}"))
}

/// `a * b * ...` or an error when it overflows.
fn bytes(dims: &[usize], what: &str) -> Result<usize, String> {
    dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).ok_or_else(|| format!("GPU memory: size of {what} overflows"))
}

/// Why a prefill produced no first tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepError {
    /// A command buffer failed.
    Gpu(String),
    /// argmax returned an id outside the vocabulary (non-finite logits).
    Token(String),
}

impl std::fmt::Display for StepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StepError::Gpu(e) | StepError::Token(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for StepError {}

impl From<StepError> for String {
    fn from(e: StepError) -> String {
        e.to_string()
    }
}

/// Binding of `buf` at byte offset `off`.
fn at(buf: &Buf, off: usize) -> Arg<'_> {
    Arg { buf, off }
}

/// An MLX 8-bit affine weight: byte offsets of the packed words, scales, biases.
#[derive(Clone, Copy, Debug)]
struct Q8 {
    w: usize,
    s: usize,
    b: usize,
    n: usize,
    k: usize,
}

fn q8(w: &Weights, name: &str, n: usize, k: usize) -> Result<Q8, String> {
    Ok(Q8 {
        w: w.expect(&format!("{name}.weight"), DType::U32, &[n, k / 4])?,
        s: w.expect(&format!("{name}.scales"), DType::BF16, &[n, k / 64])?,
        b: w.expect(&format!("{name}.biases"), DType::BF16, &[n, k / 64])?,
        n,
        k,
    })
}

enum Mixer {
    Gdn { idx: usize, qkv: Q8, z: Q8, a: Q8, b: Q8, conv_w: usize, a_log: usize, dt_bias: usize, norm_w: usize, out: Q8 },
    Attn { idx: usize, q: Q8, k: Q8, v: Q8, o: Q8, q_norm: usize, k_norm: usize },
}

struct Layer {
    in_norm: usize,
    post_norm: usize,
    mixer: Mixer,
    gate: Q8,
    up: Q8,
    down: Q8,
}

struct Pipelines {
    qgemm: Pso,
    rmsnorm: Pso,
    gdn_conv: Pso,
    gdn_conv_dec: Pso,
    conv_save: Pso,
    gdn_scan: Pso,
    gdn_step_dec: Pso,
    gated_norm: Pso,
    attn_prep: Pso,
    attn_prep_dec: Pso,
    attn_prefill: Pso,
    attn_dec: Pso,
    attn_dec_combine: Pso,
    qmv: Pso,
    qmv_pair: Pso,
    qmv_argmax: Pso,
    argmax_reduce: Pso,
    embed_rows: Pso,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QGemmParams {
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldc: u32,
    ldr: u32,
    epi: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsParams {
    d: u32,
    eps: f32,
    stride: u32,
    off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnConvParams {
    l: u32,
    eps_n: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnDecParams {
    layer: u32,
    eps_n: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ConvSaveParams {
    l: u32,
    layer: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ScanParams {
    l: u32,
    layer: u32,
    slot_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GatedNormParams {
    eps: f32,
    ldz: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PrepParams {
    l: u32,
    cap: u32,
    layer: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FaParams {
    l: u32,
    cap: u32,
    layer: u32,
    scale: f32,
    /// First 32-query block (grid x counts blocks from here).
    qb0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DecAttnParams {
    cap: u32,
    layer: u32,
    chunk: u32,
    nsplit: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QmvParams {
    n: u32,
    k: u32,
    b: u32,
    ldx: u32,
    ldy: u32,
    ldr: u32,
    epi: u32,
    nparts: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QmvPairParams {
    n1: u32,
    n2: u32,
    k: u32,
    b: u32,
    ldx: u32,
    ld1: u32,
    ld2: u32,
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OneU32 {
    v: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedRowParams {
    d: u32,
    vocab: u32,
}

/// Epilogue of a matrix product.
#[derive(Clone, Copy)]
enum Epi<'a> {
    Store,
    /// `C = acc + R` (residual; R may alias C).
    Add(Arg<'a>, usize),
    /// `C = silu(R) * acc` (SwiGLU; R may alias C).
    SiluMul(Arg<'a>, usize),
}

impl Epi<'_> {
    fn code(&self) -> u32 {
        match self {
            Epi::Store => 0,
            Epi::Add(..) => 1,
            Epi::SiluMul(..) => 2,
        }
    }
}

/// Rows of the prefill activations a step works on: row `i` of the
/// selection is buffer row `first + i * step`, for `i < m`.
#[derive(Clone, Copy)]
struct RowSel {
    m: usize,
    first: usize,
    step: usize,
}

impl RowSel {
    /// Binding of the selection's first row in an f32 `[rows][width]`
    /// buffer, and the leading dimension between selected rows.
    fn of(self, buf: &Buf, width: usize) -> (Arg<'_>, usize) {
        (at(buf, self.first * width * 4), self.step * width)
    }
}

/// Per-slot decode state, currently shaped as `n` slots of `cap` positions.
/// The KV buffers hold `positions` cached positions in all and the
/// recurrent buffers `rows` slots; [`Slots::shape`] lays out any `n <= rows`
/// slots with `n * cap <= positions` over them (`cap` is the KV stride of a
/// slot, so a new shape invalidates every slot's state).
pub struct Slots {
    n: usize,
    cap: usize,
    rows: usize,
    positions: usize,
    kc: Buf,
    vc: Buf,
    state: Buf,
    conv: Buf,
}

impl Slots {
    /// `n` slots of `cap` positions.
    pub fn new(gpu: &Gpu, n: usize, cap: usize) -> Result<Slots, String> {
        let positions = n.checked_mul(cap).ok_or("GPU memory: slot positions overflow")?;
        let mut s = Slots::alloc(gpu, n, positions)?;
        s.shape(n, cap)?;
        Ok(s)
    }

    /// Up to `rows` slots and `positions` KV positions in all (shaped as
    /// `rows` slots of `positions / rows` until [`Slots::shape`]).
    pub fn alloc(gpu: &Gpu, rows: usize, positions: usize) -> Result<Slots, String> {
        let kv = bytes(&[positions, KV_BYTES_PER_POSITION / 2], "KV cache")?;
        Ok(Slots {
            n: rows,
            cap: positions / rows.max(1),
            rows,
            positions,
            kc: alloc(gpu, kv, "the K cache")?,
            vc: alloc(gpu, kv, "the V cache")?,
            state: alloc(gpu, bytes(&[rows, SLOT_STATE, 4], "DeltaNet state")?, "DeltaNet state")?,
            conv: alloc(gpu, bytes(&[rows, CONV_STATE, 4], "conv state")?, "conv state")?,
        })
    }

    /// Lays out `n` slots of `cap` positions over the buffers.
    pub fn shape(&mut self, n: usize, cap: usize) -> Result<(), String> {
        if n > self.rows || n.checked_mul(cap).is_none_or(|p| p > self.positions) {
            return Err(format!("{n} slots of {cap} positions exceed the allocation ({} slots, {} positions)", self.rows, self.positions));
        }
        self.n = n;
        self.cap = cap;
        Ok(())
    }

    /// Slots in the current shape.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Positions per slot in the current shape (the KV stride of a slot).
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Bytes of GPU memory held.
    pub fn bytes(&self) -> usize {
        2 * sys::len(&self.kc) + sys::len(&self.state) + sys::len(&self.conv)
    }
}

/// Prefill scratch for up to `cap_pages` pages of `l` positions each, of
/// which the next prefill runs `pages` ([`PrefillBuf::set_pages`]). Every
/// kernel's extent and every offset follow `pages` and `l`, never the
/// capacity, so a buffer larger than the chunk gives the same results.
pub struct PrefillBuf {
    pages: usize,
    cap_pages: usize,
    pub l: usize,
    /// Residual stream `[pages * l][1024]` f32; holds the input embeddings on entry.
    /// After `Text::prefill` only the last row of each page (`h[page * l + l - 1]`)
    /// holds the final hidden state; the other rows stop at layer 23's input
    /// unless that layer was captured (`PrefillCapture::want`).
    pub h: Buf,
    xn: Buf,
    a: Buf,
    bb: Buf,
    c: Buf,
    d: Buf,
    ab: Buf,
    gb: Buf,
    posid: Buf,
    slots: Buf,
    last: Buf,
    pv: Buf,
    pi: Buf,
    tok: Buf,
}

impl PrefillBuf {
    /// Pages the next prefill runs.
    pub fn pages(&self) -> usize {
        self.pages
    }

    /// Runs the next prefill on `n` pages (1 ..= the allocated capacity).
    pub fn set_pages(&mut self, n: usize) {
        assert!((1..=self.cap_pages).contains(&n), "{n} pages vs prefill capacity {}", self.cap_pages);
        self.pages = n;
    }
}

/// Decode scratch for up to `rows` rows per step and slots of up to
/// `nsplit * 256` positions.
pub struct DecodeBuf {
    rows: usize,
    nsplit: usize,
    h: Buf,
    xn: Buf,
    a: Buf,
    bb: Buf,
    c: Buf,
    d: Buf,
    ab: Buf,
    gb: Buf,
    qd: Buf,
    part: Buf,
    pv: Buf,
    pi: Buf,
    tok: [Buf; 2],
    rp: [Buf; 2],
}

/// Hidden states captured during prefill for parity tests.
#[derive(Default)]
pub struct PrefillCapture {
    /// Layers whose output to capture (input).
    pub want: Vec<usize>,
    /// `(layer, [pages * l][1024])` after each layer in `want`.
    pub layers: Vec<(usize, Vec<f32>)>,
    /// `[pages][vocab]` logits of each page's last position.
    pub logits: Vec<f32>,
}

/// One decode row: a page whose prompt has been prefilled into `slot`.
#[derive(Clone, Copy, Debug)]
pub struct RowInit {
    pub slot: usize,
    /// Token predicted by prefill (the first output token).
    pub first: i32,
    /// Prompt length (cached positions).
    pub len: usize,
    /// MRoPE position of the first generated token (last prompt position + 1).
    pub pos: i32,
    /// Maximum number of output tokens, the first one included.
    pub max_tokens: usize,
    /// Length of a periodic output tail (period up to
    /// [`repeat::MAX_PERIOD`](crate::repeat::MAX_PERIOD)) that ends the row
    /// as a runaway, without a stop token ([`crate::repeat`]); 0: off.
    pub repeat_span: usize,
}

/// Decode statistics.
#[derive(Debug, Default, Clone, Copy)]
pub struct DecodeStats {
    pub steps: usize,
    /// Row-steps executed (including the at most one wasted step per row after it stopped).
    pub row_steps: usize,
    pub gpu_s: f64,
    pub wall_s: f64,
}

pub struct Text {
    layers: Vec<Layer>,
    norm_w: usize,
    embed: Q8,
    invf: Buf,
    p: Pipelines,
    /// Decode issues paired products (qkv+z, b+a, k+v, gate+up as SwiGLU)
    /// as one dispatch each. Same results either way; off only for timing.
    pub fused_decode: bool,
}

impl Text {
    pub fn new(gpu: &Gpu, w: &Weights, cfg: &Config) -> Result<Text, String> {
        let t = &cfg.text_config;
        let ok = t.num_hidden_layers == N_LAYERS
            && t.full_attention_interval == 4
            && t.num_attention_heads == ATT_HEADS
            && t.num_key_value_heads == KV_HEADS
            && t.intermediate_size == MLP
            && t.linear_num_key_heads == GDN_HEADS
            && t.linear_num_value_heads == GDN_HEADS
            && t.linear_conv_kernel_dim == 4
            && t.rope_parameters.mrope_section == [11, 11, 10]
            && (t.rope_parameters.partial_rotary_factor - 0.25).abs() < 1e-9
            && (t.rms_norm_eps - EPS).abs() < 1e-12;
        if !ok {
            return Err("unsupported text config (engine implements the Qwen3.5-0.8B layout only)".into());
        }
        let mut layers = Vec::with_capacity(N_LAYERS);
        let (mut gi, mut ai) = (0, 0);
        for i in 0..N_LAYERS {
            let n = |s: &str| format!("language_model.model.layers.{i}.{s}");
            let bf = |s: &str, shape: &[usize]| w.expect(&n(s), DType::BF16, shape);
            let mixer = if (i + 1) % 4 == 0 {
                ai += 1;
                Mixer::Attn {
                    idx: ai - 1,
                    q: q8(w, &n("self_attn.q_proj"), 2 * ATT_HEADS * HEAD_DIM, HIDDEN)?,
                    k: q8(w, &n("self_attn.k_proj"), KV_HEADS * HEAD_DIM, HIDDEN)?,
                    v: q8(w, &n("self_attn.v_proj"), KV_HEADS * HEAD_DIM, HIDDEN)?,
                    o: q8(w, &n("self_attn.o_proj"), HIDDEN, ATT_HEADS * HEAD_DIM)?,
                    q_norm: bf("self_attn.q_norm.weight", &[HEAD_DIM])?,
                    k_norm: bf("self_attn.k_norm.weight", &[HEAD_DIM])?,
                }
            } else {
                gi += 1;
                Mixer::Gdn {
                    idx: gi - 1,
                    qkv: q8(w, &n("linear_attn.in_proj_qkv"), QKV, HIDDEN)?,
                    z: q8(w, &n("linear_attn.in_proj_z"), ZDIM, HIDDEN)?,
                    a: q8(w, &n("linear_attn.in_proj_a"), GDN_HEADS, HIDDEN)?,
                    b: q8(w, &n("linear_attn.in_proj_b"), GDN_HEADS, HIDDEN)?,
                    conv_w: bf("linear_attn.conv1d.weight", &[QKV, 4, 1])?,
                    a_log: bf("linear_attn.A_log", &[GDN_HEADS])?,
                    dt_bias: bf("linear_attn.dt_bias", &[GDN_HEADS])?,
                    norm_w: bf("linear_attn.norm.weight", &[128])?,
                    out: q8(w, &n("linear_attn.out_proj"), HIDDEN, ZDIM)?,
                }
            };
            layers.push(Layer {
                in_norm: bf("input_layernorm.weight", &[HIDDEN])?,
                post_norm: bf("post_attention_layernorm.weight", &[HIDDEN])?,
                mixer,
                gate: q8(w, &n("mlp.gate_proj"), MLP, HIDDEN)?,
                up: q8(w, &n("mlp.up_proj"), MLP, HIDDEN)?,
                down: q8(w, &n("mlp.down_proj"), HIDDEN, MLP)?,
            });
        }
        // inv_freq = 1 / theta^(2i/64), i < 32 (mlx compute_inv_freq, in f32).
        let theta = t.rope_parameters.rope_theta;
        let invf: Vec<f32> = (0..32).map(|i| (1.0 / theta.powf((2 * i) as f64 / 64.0)) as f32).collect();
        Ok(Text {
            layers,
            norm_w: w.expect("language_model.model.norm.weight", DType::BF16, &[HIDDEN])?,
            embed: q8(w, "language_model.model.embed_tokens", t.vocab_size, HIDDEN)?,
            invf: gpu.buffer_from(&invf),
            fused_decode: true,
            p: Pipelines {
                qgemm: gpu.pso("qgemm"),
                rmsnorm: gpu.pso("rmsnorm"),
                gdn_conv: gpu.pso("gdn_conv"),
                gdn_conv_dec: gpu.pso("gdn_conv_dec"),
                conv_save: gpu.pso("conv_save"),
                gdn_scan: gpu.pso("gdn_scan"),
                gdn_step_dec: gpu.pso("gdn_step_dec"),
                gated_norm: gpu.pso("gated_norm"),
                attn_prep: gpu.pso("attn_prep"),
                attn_prep_dec: gpu.pso("attn_prep_dec"),
                attn_prefill: gpu.pso("attn_prefill"),
                attn_dec: gpu.pso("attn_dec"),
                attn_dec_combine: gpu.pso("attn_dec_combine"),
                qmv: gpu.pso("qmv"),
                qmv_pair: gpu.pso("qmv_pair"),
                qmv_argmax: gpu.pso("qmv_argmax"),
                argmax_reduce: gpu.pso("argmax_reduce"),
                embed_rows: gpu.pso("embed_rows"),
            },
        })
    }

    pub fn vocab(&self) -> usize {
        self.embed.n
    }

    /// Allocates prefill scratch for up to `pages` pages; `posid` is the
    /// `[3][l]` MRoPE table shared by all pages.
    pub fn prefill_buf(&self, gpu: &Gpu, pages: usize, posid: &[i32]) -> Result<PrefillBuf, String> {
        let l = posid.len() / 3;
        let rows = bytes(&[pages, l], "prefill rows")?;
        let f = 4;
        let nparts = self.vocab() / ARGMAX_SPAN;
        let b = |dims: &[usize], what: &str| alloc(gpu, bytes(dims, what)?, what);
        Ok(PrefillBuf {
            pages,
            cap_pages: pages,
            l,
            h: b(&[rows, HIDDEN, f], "prefill h")?,
            xn: b(&[rows, HIDDEN, f], "prefill xn")?,
            a: b(&[rows, QKV, f], "prefill a")?,
            bb: b(&[rows, ZDIM, f], "prefill bb")?,
            // Also holds attention Q as f16 [pages][8][l][256] plus one block of slack.
            c: alloc(gpu, bytes(&[rows, QKV, f], "prefill c")?.max(bytes(&[rows * ATT_HEADS + 32, HEAD_DIM, 2], "prefill c")?), "prefill c")?,
            d: b(&[rows, ZDIM, f], "prefill d")?,
            ab: b(&[rows, 32, f], "prefill ab")?,
            gb: b(&[rows, 32, f], "prefill gb")?,
            posid: gpu.try_buffer_from(posid).ok_or("GPU memory: could not allocate the position table")?,
            slots: b(&[pages, 4], "prefill slots")?,
            last: b(&[pages, HIDDEN, f], "prefill last")?,
            pv: b(&[pages, nparts, f], "prefill pv")?,
            pi: b(&[pages, nparts, 4], "prefill pi")?,
            tok: b(&[pages, 4], "prefill tok")?,
        })
    }

    /// Decode scratch for up to `rows` rows on slots of up to `cap` positions.
    pub fn decode_buf(&self, gpu: &Gpu, rows: usize, cap: usize) -> Result<DecodeBuf, String> {
        let f = 4;
        let nsplit = cap.div_ceil(ATTN_CHUNK);
        let nparts = self.vocab() / ARGMAX_SPAN;
        let b = |dims: &[usize], what: &str| alloc(gpu, bytes(dims, what)?, what);
        Ok(DecodeBuf {
            rows,
            nsplit,
            h: b(&[rows, HIDDEN, f], "decode h")?,
            xn: b(&[rows, HIDDEN, f], "decode xn")?,
            a: b(&[rows, QKV, f], "decode a")?,
            bb: b(&[rows, ZDIM, f], "decode bb")?,
            c: b(&[rows, QKV, f], "decode c")?,
            d: b(&[rows, ZDIM, f], "decode d")?,
            ab: b(&[rows, 32, f], "decode ab")?,
            gb: b(&[rows, 32, f], "decode gb")?,
            qd: b(&[rows, ATT_HEADS, HEAD_DIM, f], "decode qd")?,
            part: b(&[rows, ATT_HEADS, nsplit, 258, f], "decode attention splits")?,
            pv: b(&[rows, nparts, f], "decode pv")?,
            pi: b(&[rows, nparts, 4], "decode pi")?,
            tok: [b(&[rows, 4], "decode tok")?, b(&[rows, 4], "decode tok")?],
            rp: [b(&[rows, 16], "decode rows")?, b(&[rows, 16], "decode rows")?],
        })
    }

    /// Splits of decode attention on `slots` (dispatch width and `part`
    /// stride: one per 256 positions of the slot capacity).
    fn nsplit(slots: &Slots) -> usize {
        slots.cap.div_ceil(ATTN_CHUNK)
    }

    // ----- primitive encoders -------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn qgemm(&self, e: &Enc, wb: &Buf, a: Arg, lda: usize, q: Q8, epi: Epi, c: Arg, ldc: usize, m: usize) {
        assert!(q.k.is_multiple_of(64) && q.n.is_multiple_of(2));
        let (r, ldr) = match epi {
            Epi::Store => (c, 0),
            Epi::Add(r, l) | Epi::SiluMul(r, l) => (r, l),
        };
        // The epilogue reads R and writes C two columns at a time.
        assert!(lda.is_multiple_of(4) && a.off.is_multiple_of(16), "qgemm A alignment");
        assert!(ldc.is_multiple_of(2) && ldr.is_multiple_of(2) && c.off.is_multiple_of(8) && r.off.is_multiple_of(8), "qgemm C/R alignment");
        let p = QGemmParams { m: u(m), n: u(q.n), k: u(q.k), lda: u(lda), ldc: u(ldc), ldr: u(ldr), epi: epi.code() };
        let wa = |off| Arg { buf: wb, off };
        e.dispatch(&self.p.qgemm, &[a, wa(q.w), wa(q.s), wa(q.b), r, c], &p, (q.n.div_ceil(64), m.div_ceil(64), 1), 128);
    }

    #[allow(clippy::too_many_arguments)]
    fn qmv(&self, e: &Enc, wb: &Buf, x: Arg, ldx: usize, q: Q8, epi: Epi, y: Arg, ldy: usize, rows: usize) {
        assert!(q.k.is_multiple_of(256) && q.n.is_multiple_of(8));
        let (r, ldr) = match epi {
            Epi::Store => (y, 0),
            Epi::Add(r, l) | Epi::SiluMul(r, l) => (r, l),
        };
        let p = QmvParams { n: u(q.n), k: u(q.k), b: u(rows), ldx: u(ldx), ldy: u(ldy), ldr: u(ldr), epi: epi.code(), nparts: 0 };
        let wa = |off| Arg { buf: wb, off };
        e.dispatch(&self.p.qmv, &[x, wa(q.w), wa(q.s), wa(q.b), r, y], &p, (q.n / 8, rows.div_ceil(8), 1), 64);
    }

    /// Two decode products of `x` in one dispatch: `y1 = x q1^T` and
    /// `y2 = x q2^T` (`swiglu == false`), or `y1 = silu(x q1^T) * (x q2^T)`
    /// (`swiglu == true`, `y2` unused). Bitwise identical to separate `qmv` calls.
    #[allow(clippy::too_many_arguments)]
    fn qmv_pair(&self, e: &Enc, wb: &Buf, x: Arg, q1: Q8, q2: Q8, y1: (Arg, usize), y2: (Arg, usize), swiglu: bool, rows: usize) {
        assert!(q1.k == q2.k && q1.k.is_multiple_of(256) && q1.n.is_multiple_of(8) && q2.n.is_multiple_of(8));
        assert!(!swiglu || q1.n == q2.n);
        let p = QmvPairParams { n1: u(q1.n), n2: u(q2.n), k: u(q1.k), b: u(rows), ldx: u(q1.k), ld1: u(y1.1), ld2: u(y2.1), mode: u32::from(swiglu) };
        let wa = |off| Arg { buf: wb, off };
        let gx = if swiglu { q1.n / 8 } else { q1.n / 8 + q2.n / 8 };
        e.dispatch(&self.p.qmv_pair, &[x, wa(q1.w), wa(q1.s), wa(q1.b), wa(q2.w), wa(q2.s), wa(q2.b), y1.0, y2.0], &p, (gx, rows.div_ceil(8), 1), 64);
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm(&self, e: &Enc, wb: &Buf, x: Arg, w: usize, y: Arg, rows: usize, stride: usize, off: usize) {
        let p = RmsParams { d: u(HIDDEN), eps: EPS, stride: u(stride), off: u(off) };
        e.dispatch(&self.p.rmsnorm, &[x, Arg { buf: wb, off: w }, y], &p, (rows, 1, 1), 256);
    }

    /// Final norm of `rows` hidden rows (row r read at `r * stride + off`)
    /// and the fused lm_head + argmax into `tok`.
    #[allow(clippy::too_many_arguments)]
    fn lm_argmax(&self, e: &Enc, wb: &Buf, h: &Buf, stride: usize, off: usize, xn: &Buf, pv: &Buf, pi: &Buf, tok: &Buf, rows: usize) {
        self.rmsnorm(e, wb, h.into(), self.norm_w, xn.into(), rows, stride, off);
        let q = self.embed;
        let nparts = q.n / ARGMAX_SPAN;
        let p = QmvParams { n: u(q.n), k: u(q.k), b: u(rows), ldx: u(HIDDEN), ldy: 0, ldr: 0, epi: 0, nparts: u(nparts) };
        let wa = |off| Arg { buf: wb, off };
        e.dispatch(&self.p.qmv_argmax, &[xn.into(), wa(q.w), wa(q.s), wa(q.b), pv.into(), pi.into()], &p, (nparts, rows.div_ceil(8), 1), 64);
        e.dispatch(&self.p.argmax_reduce, &[pv.into(), pi.into(), tok.into()], &OneU32 { v: u(nparts) }, (rows, 1, 1), 256);
    }

    // ----- prefill --------------------------------------------------------

    /// One prefill layer over all rows. With `last_only` (an attention
    /// layer), K/V still go to the cache for every row, but Q, attention,
    /// o_proj, the post-norm and the MLP run only for each page's last row:
    /// the only row the final norm and lm_head read after the last layer.
    /// That row's values are the same either way (every kernel computes a
    /// row independently of the others); the other rows of `pb.h` are left
    /// as the layer's input, and stale values in `pb.a` reach only queries
    /// whose outputs are not read.
    fn prefill_layer(&self, e: &Enc, wb: &Buf, pb: &PrefillBuf, slots: &Slots, layer: &Layer, last_only: bool) {
        let rows = pb.pages * pb.l;
        let wa = |off| Arg { buf: wb, off };
        e.tag("prefill.in_norm");
        self.rmsnorm(e, wb, (&pb.h).into(), layer.in_norm, (&pb.xn).into(), rows, 1, 0);
        let xn: Arg = (&pb.xn).into();
        let sel = if last_only { RowSel { m: pb.pages, first: pb.l - 1, step: pb.l } } else { RowSel { m: rows, first: 0, step: 1 } };
        match &layer.mixer {
            Mixer::Gdn { .. } if last_only => unreachable!("last_only on a DeltaNet layer"),
            Mixer::Gdn { idx, qkv, z, a, b, conv_w, a_log, dt_bias, norm_w, out } => {
                e.tag("prefill.gdn.qkv_proj");
                self.qgemm(e, wb, xn, HIDDEN, *qkv, Epi::Store, (&pb.a).into(), QKV, rows);
                e.tag("prefill.gdn.z_proj");
                self.qgemm(e, wb, xn, HIDDEN, *z, Epi::Store, (&pb.bb).into(), ZDIM, rows);
                e.tag("prefill.gdn.b_a_proj");
                self.qgemm(e, wb, xn, HIDDEN, *b, Epi::Store, at(&pb.ab, 0), 32, rows);
                self.qgemm(e, wb, xn, HIDDEN, *a, Epi::Store, at(&pb.ab, 16 * 4), 32, rows);
                let cp = GdnConvParams { l: u(pb.l), eps_n: EPS / 128.0 };
                e.tag("prefill.gdn.conv");
                e.dispatch(
                    &self.p.gdn_conv,
                    &[(&pb.a).into(), wa(*conv_w), (&pb.ab).into(), wa(*a_log), wa(*dt_bias), (&pb.c).into(), (&pb.gb).into()],
                    &cp,
                    (48, rows, 1),
                    128,
                );
                let sp = ConvSaveParams { l: u(pb.l), layer: u(*idx) };
                e.tag("prefill.gdn.conv_save");
                e.dispatch(&self.p.conv_save, &[(&pb.a).into(), (&slots.conv).into(), (&pb.slots).into()], &sp, (3, pb.pages, 1), 256);
                let scp = ScanParams { l: u(pb.l), layer: u(*idx), slot_stride: u(SLOT_STATE) };
                e.tag("prefill.gdn.scan");
                e.dispatch(
                    &self.p.gdn_scan,
                    &[(&pb.c).into(), (&pb.gb).into(), (&pb.d).into(), (&slots.state).into(), (&pb.slots).into()],
                    &scp,
                    (8, GDN_HEADS, pb.pages),
                    64,
                );
                let gp = GatedNormParams { eps: EPS, ldz: u(ZDIM) };
                e.tag("prefill.gdn.gated_norm");
                e.dispatch(&self.p.gated_norm, &[(&pb.d).into(), (&pb.bb).into(), wa(*norm_w)], &gp, (GDN_HEADS, rows, 1), 128);
                e.tag("prefill.gdn.out_proj");
                self.qgemm(e, wb, (&pb.d).into(), ZDIM, *out, Epi::Add((&pb.h).into(), HIDDEN), (&pb.h).into(), HIDDEN, rows);
            }
            Mixer::Attn { idx, q, k, v, o, q_norm, k_norm } => {
                e.tag("prefill.attn.q_proj");
                let ((xq, ldx), (qa, ldq)) = (sel.of(&pb.xn, HIDDEN), sel.of(&pb.a, 4096));
                self.qgemm(e, wb, xq, ldx, *q, Epi::Store, qa, ldq, sel.m);
                e.tag("prefill.attn.k_v_proj");
                self.qgemm(e, wb, xn, HIDDEN, *k, Epi::Store, at(&pb.bb, 0), 1024, rows);
                self.qgemm(e, wb, xn, HIDDEN, *v, Epi::Store, at(&pb.bb, 512 * 4), 1024, rows);
                let pp = PrepParams { l: u(pb.l), cap: u(slots.cap), layer: u(*idx), eps: EPS };
                e.tag("prefill.attn.qknorm_rope_kv_store");
                e.dispatch(
                    &self.p.attn_prep,
                    &[
                        (&pb.a).into(),
                        (&pb.bb).into(),
                        wa(*q_norm),
                        wa(*k_norm),
                        (&pb.posid).into(),
                        (&self.invf).into(),
                        (&pb.c).into(),
                        (&slots.kc).into(),
                        (&slots.vc).into(),
                        (&pb.slots).into(),
                    ],
                    &pp,
                    (12, rows, 1),
                    256,
                );
                // Only the 32-query block holding the last row when last_only.
                let (qb0, nqb) = if last_only { ((pb.l - 1) / 32, 1) } else { (0, pb.l.div_ceil(32)) };
                let fp = FaParams { l: u(pb.l), cap: u(slots.cap), layer: u(*idx), scale: (HEAD_DIM as f32).powf(-0.5), qb0: u(qb0) };
                e.tag("prefill.attn.attention");
                e.dispatch(
                    &self.p.attn_prefill,
                    &[(&pb.c).into(), (&slots.kc).into(), (&slots.vc).into(), (&pb.a).into(), (&pb.d).into(), (&pb.slots).into()],
                    &fp,
                    (nqb, ATT_HEADS, pb.pages),
                    128,
                );
                e.tag("prefill.attn.o_proj");
                let ((d, ldd), (h, ldh)) = (sel.of(&pb.d, ZDIM), sel.of(&pb.h, HIDDEN));
                self.qgemm(e, wb, d, ldd, *o, Epi::Add(h, ldh), h, ldh, sel.m);
            }
        }
        // MLP input and intermediate are compact (sel.m rows); h is addressed through sel.
        let (h, ldh) = sel.of(&pb.h, HIDDEN);
        e.tag("prefill.post_norm");
        self.rmsnorm(e, wb, (&pb.h).into(), layer.post_norm, (&pb.xn).into(), sel.m, sel.step, sel.first);
        e.tag("prefill.mlp.gate");
        self.qgemm(e, wb, xn, HIDDEN, layer.gate, Epi::Store, (&pb.a).into(), MLP, sel.m);
        e.tag("prefill.mlp.up_silu_mul");
        self.qgemm(e, wb, xn, HIDDEN, layer.up, Epi::SiluMul((&pb.a).into(), MLP), (&pb.a).into(), MLP, sel.m);
        e.tag("prefill.mlp.down");
        self.qgemm(e, wb, (&pb.a).into(), MLP, layer.down, Epi::Add(h, ldh), h, ldh, sel.m);
    }

    /// Runs the 24 layers over `pb.h` (input embeddings of `pb.pages` pages),
    /// writing each page's decode state into `slot_ids[page]`, and returns
    /// the first output token of each page plus GPU seconds.
    ///
    /// The last layer (23) runs for each page's last row only, since that is
    /// the only row the final norm and lm_head read. Afterwards `pb.h` holds
    /// the final hidden state in the last row of each page only; the other
    /// rows are layer 23's input, not its output. The full layer, and so a
    /// complete `pb.h`, runs only when `capture` asks for layer 23.
    pub fn prefill(
        &self,
        gpu: &Gpu,
        w: &Weights,
        pb: &PrefillBuf,
        slots: &Slots,
        slot_ids: &[usize],
        mut capture: Option<&mut PrefillCapture>,
    ) -> Result<(Vec<i32>, f64), StepError> {
        assert_eq!(slot_ids.len(), pb.pages);
        assert!(pb.l >= 3 && pb.l <= slots.cap, "prompt length {} vs slot capacity {}", pb.l, slots.cap);
        assert!(slot_ids.iter().all(|&s| s < slots.n), "slot id out of range");
        let ids: Vec<u32> = slot_ids.iter().map(|&s| u(s)).collect();
        sys::write(&pb.slots, 0, &ids);
        let wb = w.buf();
        let rows = pb.pages * pb.l;
        let mut secs = 0.0;
        let mut cmd = gpu.cmd();
        let mut e = cmd.encoder();
        for (i, layer) in self.layers.iter().enumerate() {
            // After the last layer only each page's last row is read, unless
            // the caller captures that layer's hidden states.
            let last_only = i + 1 == self.layers.len() && !capture.as_ref().is_some_and(|c| c.want.contains(&i));
            self.prefill_layer(&e, wb, pb, slots, layer, last_only);
            if let Some(c) = capture.as_deref_mut()
                && c.want.contains(&i)
            {
                e.end();
                cmd.commit();
                secs += cmd.wait().map_err(StepError::Gpu)?;
                c.layers.push((i, sys::read(&pb.h, 0, rows * HIDDEN)));
                cmd = gpu.cmd();
                e = cmd.encoder();
            }
        }
        e.tag("prefill.final_norm_lm_head_argmax");
        self.lm_argmax(&e, wb, &pb.h, pb.l, pb.l - 1, &pb.last, &pb.pv, &pb.pi, &pb.tok, pb.pages);
        if let Some(c) = capture {
            let logits = gpu.buffer(pb.pages * self.vocab() * 4);
            self.qmv(&e, wb, (&pb.last).into(), HIDDEN, self.embed, Epi::Store, (&logits).into(), self.vocab(), pb.pages);
            e.end();
            cmd.commit();
            secs += cmd.wait().map_err(StepError::Gpu)?;
            c.logits = sys::read(&logits, 0, pb.pages * self.vocab());
        } else {
            e.end();
            cmd.commit();
            secs += cmd.wait().map_err(StepError::Gpu)?;
        }
        let toks: Vec<i32> = sys::read(&pb.tok, 0, pb.pages);
        for (p, &t) in toks.iter().enumerate() {
            self.check_token(t).map_err(|e| StepError::Token(format!("prefill page {p}: {e}")))?;
        }
        Ok((toks, secs))
    }

    /// `Ok` if `t` is a vocabulary id; argmax over non-finite logits yields
    /// the sentinel `i32::MAX`.
    fn check_token(&self, t: i32) -> Result<(), String> {
        if usize::try_from(t).is_ok_and(|t| t < self.vocab()) { Ok(()) } else { Err(format!("argmax produced invalid token {t} (non-finite logits?)")) }
    }

    /// `Err` unless `rows` decode rows fit `db` on `slots`' current shape.
    fn check_fit(db: &DecodeBuf, slots: &Slots, rows: usize) -> Result<(), String> {
        let nsplit = Self::nsplit(slots);
        if rows > db.rows || nsplit > db.nsplit {
            return Err(format!("{rows} rows of {nsplit} attention splits exceed the decode buffer ({} rows, {} splits)", db.rows, db.nsplit));
        }
        Ok(())
    }

    /// GPU seconds of each op of prefill layer `li` (one command buffer per
    /// op) on whatever `pb` holds. Profiling only; overwrites slot state.
    pub fn profile_prefill_layer(&self, gpu: &Gpu, w: &Weights, pb: &PrefillBuf, slots: &Slots, li: usize) -> Result<Vec<(String, f64)>, String> {
        let wb = w.buf();
        let rows = pb.pages * pb.l;
        let layer = &self.layers[li];
        let run = |name: &str, enc: &dyn Fn(&Enc)| -> Result<(String, f64), String> {
            let cmd = gpu.cmd();
            let e = cmd.encoder();
            enc(&e);
            e.end();
            cmd.commit();
            Ok((name.to_string(), cmd.wait()?))
        };
        let xn: Arg = (&pb.xn).into();
        let mut v = vec![run("rmsnorm", &|e| self.rmsnorm(e, wb, (&pb.h).into(), layer.in_norm, xn, rows, 1, 0))?];
        match &layer.mixer {
            Mixer::Gdn { qkv, z, a, b, .. } => {
                v.push(run("gemm qkv 6144", &|e| self.qgemm(e, wb, xn, HIDDEN, *qkv, Epi::Store, (&pb.a).into(), QKV, rows))?);
                v.push(run("gemm z 2048", &|e| self.qgemm(e, wb, xn, HIDDEN, *z, Epi::Store, (&pb.bb).into(), ZDIM, rows))?);
                v.push(run("gemm a+b 2x16", &|e| {
                    self.qgemm(e, wb, xn, HIDDEN, *b, Epi::Store, at(&pb.ab, 0), 32, rows);
                    self.qgemm(e, wb, xn, HIDDEN, *a, Epi::Store, at(&pb.ab, 64), 32, rows);
                })?);
            }
            Mixer::Attn { q, k, v: vv, .. } => {
                v.push(run("gemm q 4096", &|e| self.qgemm(e, wb, xn, HIDDEN, *q, Epi::Store, (&pb.a).into(), 4096, rows))?);
                v.push(run("gemm k+v 2x512", &|e| {
                    self.qgemm(e, wb, xn, HIDDEN, *k, Epi::Store, at(&pb.bb, 0), 1024, rows);
                    self.qgemm(e, wb, xn, HIDDEN, *vv, Epi::Store, at(&pb.bb, 2048), 1024, rows);
                })?);
            }
        }
        // The mixer core as one buffer (it depends on the projections above).
        let total = run("whole layer", &|e| self.prefill_layer(e, wb, pb, slots, layer, false))?;
        v.push(run("gemm gate 3584", &|e| self.qgemm(e, wb, xn, HIDDEN, layer.gate, Epi::Store, (&pb.a).into(), MLP, rows))?);
        v.push(run("gemm up+swiglu 3584", &|e| self.qgemm(e, wb, xn, HIDDEN, layer.up, Epi::SiluMul((&pb.a).into(), MLP), (&pb.a).into(), MLP, rows))?);
        v.push(run("gemm down 1024", &|e| self.qgemm(e, wb, (&pb.a).into(), MLP, layer.down, Epi::Add((&pb.d).into(), HIDDEN), (&pb.d).into(), HIDDEN, rows))?);
        match &layer.mixer {
            Mixer::Gdn { idx, conv_w, a_log, dt_bias, norm_w, out, .. } => {
                let wa = |off| Arg { buf: wb, off };
                v.push(run("gdn conv+norm", &|e| {
                    let cp = GdnConvParams { l: u(pb.l), eps_n: EPS / 128.0 };
                    e.dispatch(
                        &self.p.gdn_conv,
                        &[(&pb.a).into(), wa(*conv_w), (&pb.ab).into(), wa(*a_log), wa(*dt_bias), (&pb.c).into(), (&pb.gb).into()],
                        &cp,
                        (48, rows, 1),
                        128,
                    );
                })?);
                v.push(run("gdn scan", &|e| {
                    let scp = ScanParams { l: u(pb.l), layer: u(*idx), slot_stride: u(SLOT_STATE) };
                    e.dispatch(
                        &self.p.gdn_scan,
                        &[(&pb.c).into(), (&pb.gb).into(), (&pb.d).into(), (&slots.state).into(), (&pb.slots).into()],
                        &scp,
                        (8, GDN_HEADS, pb.pages),
                        64,
                    );
                })?);
                v.push(run("gated norm", &|e| {
                    let gp = GatedNormParams { eps: EPS, ldz: u(ZDIM) };
                    e.dispatch(&self.p.gated_norm, &[(&pb.d).into(), (&pb.bb).into(), wa(*norm_w)], &gp, (GDN_HEADS, rows, 1), 128);
                })?);
                v.push(run("gemm out 1024", &|e| self.qgemm(e, wb, (&pb.d).into(), ZDIM, *out, Epi::Store, (&pb.a).into(), HIDDEN, rows))?);
            }
            Mixer::Attn { idx, o, .. } => {
                v.push(run("attention", &|e| {
                    let fp = FaParams { l: u(pb.l), cap: u(slots.cap), layer: u(*idx), scale: (HEAD_DIM as f32).powf(-0.5), qb0: 0 };
                    e.dispatch(
                        &self.p.attn_prefill,
                        &[(&pb.c).into(), (&slots.kc).into(), (&slots.vc).into(), (&pb.a).into(), (&pb.d).into(), (&pb.slots).into()],
                        &fp,
                        (pb.l.div_ceil(32), ATT_HEADS, pb.pages),
                        128,
                    );
                })?);
                v.push(run("gemm o 1024", &|e| self.qgemm(e, wb, (&pb.d).into(), ZDIM, *o, Epi::Store, (&pb.a).into(), HIDDEN, rows))?);
            }
        }
        v.push(total);
        Ok(v)
    }

    /// GPU seconds per op group of a decode step: each op of DeltaNet layer
    /// 0, attention layer 3 and the lm_head, timed `reps` times back to back
    /// in one command buffer (so per-dispatch launch gaps are included).
    pub fn profile_decode_ops(
        &self,
        gpu: &Gpu,
        w: &Weights,
        slots: &Slots,
        db: &DecodeBuf,
        rows: &[RowInit],
        reps: usize,
    ) -> Result<Vec<(String, f64)>, String> {
        Self::check_fit(db, slots, rows.len())?;
        let rp: Vec<i32> = rows.iter().enumerate().flat_map(|(j, r)| [r.slot as i32, r.len as i32, r.pos, j as i32]).collect();
        sys::write(&db.rp[0], 0, &rp);
        let wb = w.buf();
        let b = rows.len();
        let wa = |off| Arg { buf: wb, off };
        let rpa: Arg = (&db.rp[0]).into();
        let h: Arg = (&db.h).into();
        let xn: Arg = (&db.xn).into();
        let run = |name: &str, enc: &dyn Fn(&Enc)| -> Result<(String, f64), String> {
            let cmd = gpu.cmd();
            let e = cmd.encoder();
            for _ in 0..reps {
                enc(&e);
            }
            e.end();
            cmd.commit();
            Ok((name.to_string(), cmd.wait()? / reps as f64))
        };
        let mut v = Vec::new();
        let l0 = &self.layers[0];
        let l3 = &self.layers[3];
        v.push(run("rmsnorm", &|e| self.rmsnorm(e, wb, h, l0.in_norm, xn, b, 1, 0))?);
        if let Mixer::Gdn { idx, qkv, z, a, b: bq, conv_w, a_log, dt_bias, norm_w, out } = &l0.mixer {
            v.push(run("qmv qkv 6144", &|e| self.qmv(e, wb, xn, HIDDEN, *qkv, Epi::Store, (&db.a).into(), QKV, b))?);
            v.push(run("qmv z 2048", &|e| self.qmv(e, wb, xn, HIDDEN, *z, Epi::Store, (&db.bb).into(), ZDIM, b))?);
            v.push(run("qmv a+b", &|e| {
                self.qmv(e, wb, xn, HIDDEN, *bq, Epi::Store, at(&db.ab, 0), 32, b);
                self.qmv(e, wb, xn, HIDDEN, *a, Epi::Store, at(&db.ab, 64), 32, b);
            })?);
            v.push(run("gdn conv", &|e| {
                let cp = GdnDecParams { layer: u(*idx), eps_n: EPS / 128.0 };
                e.dispatch(
                    &self.p.gdn_conv_dec,
                    &[(&db.a).into(), wa(*conv_w), (&db.ab).into(), wa(*a_log), wa(*dt_bias), (&db.c).into(), (&db.gb).into(), (&slots.conv).into(), rpa],
                    &cp,
                    (48, b, 1),
                    128,
                );
            })?);
            v.push(run("gdn step", &|e| {
                let sp = ScanParams { l: 1, layer: u(*idx), slot_stride: u(SLOT_STATE) };
                e.dispatch(&self.p.gdn_step_dec, &[(&db.c).into(), (&db.gb).into(), (&db.d).into(), (&slots.state).into(), rpa], &sp, (8, GDN_HEADS, b), 64);
            })?);
            v.push(run("gated norm", &|e| {
                let gp = GatedNormParams { eps: EPS, ldz: u(ZDIM) };
                e.dispatch(&self.p.gated_norm, &[(&db.d).into(), (&db.bb).into(), wa(*norm_w)], &gp, (GDN_HEADS, b, 1), 128);
            })?);
            v.push(run("qmv out 1024", &|e| self.qmv(e, wb, (&db.d).into(), ZDIM, *out, Epi::Store, (&db.c).into(), HIDDEN, b))?);
        }
        v.push(run("qmv gate 3584", &|e| self.qmv(e, wb, xn, HIDDEN, l0.gate, Epi::Store, (&db.a).into(), MLP, b))?);
        v.push(run("qmv up 3584", &|e| self.qmv(e, wb, xn, HIDDEN, l0.up, Epi::SiluMul((&db.a).into(), MLP), (&db.a).into(), MLP, b))?);
        v.push(run("qmv down 1024", &|e| self.qmv(e, wb, (&db.a).into(), MLP, l0.down, Epi::Store, (&db.c).into(), HIDDEN, b))?);
        if let Mixer::Attn { idx, q, k, v: vv, o, q_norm, k_norm } = &l3.mixer {
            v.push(run("attn qmv q 4096", &|e| self.qmv(e, wb, xn, HIDDEN, *q, Epi::Store, (&db.a).into(), 4096, b))?);
            v.push(run("attn qmv k+v", &|e| {
                self.qmv(e, wb, xn, HIDDEN, *k, Epi::Store, at(&db.bb, 0), 1024, b);
                self.qmv(e, wb, xn, HIDDEN, *vv, Epi::Store, at(&db.bb, 2048), 1024, b);
            })?);
            v.push(run("attn prep", &|e| {
                let pp = PrepParams { l: 1, cap: u(slots.cap), layer: u(*idx), eps: EPS };
                e.dispatch(
                    &self.p.attn_prep_dec,
                    &[
                        (&db.a).into(),
                        (&db.bb).into(),
                        wa(*q_norm),
                        wa(*k_norm),
                        rpa,
                        (&self.invf).into(),
                        (&db.qd).into(),
                        (&slots.kc).into(),
                        (&slots.vc).into(),
                    ],
                    &pp,
                    (12, b, 1),
                    256,
                );
            })?);
            let nsplit = Self::nsplit(slots);
            let ap = DecAttnParams { cap: u(slots.cap), layer: u(*idx), chunk: u(ATTN_CHUNK), nsplit: u(nsplit), scale: (HEAD_DIM as f32).powf(-0.5) };
            v.push(run("attn split", &|e| {
                e.dispatch(
                    &self.p.attn_dec,
                    &[(&db.qd).into(), (&slots.kc).into(), (&slots.vc).into(), rpa, (&db.part).into()],
                    &ap,
                    (nsplit, KV_HEADS, b),
                    128,
                );
            })?);
            v.push(run("attn combine", &|e| {
                e.dispatch(&self.p.attn_dec_combine, &[(&db.part).into(), (&db.a).into(), rpa, (&db.d).into()], &ap, (ATT_HEADS, b, 1), 256);
            })?);
            v.push(run("attn qmv o 1024", &|e| self.qmv(e, wb, (&db.d).into(), ZDIM, *o, Epi::Store, (&db.c).into(), HIDDEN, b))?);
        }
        v.push(run("lm_head+argmax", &|e| self.lm_argmax(e, wb, &db.h, 1, 0, &db.xn, &db.pv, &db.pi, &db.tok[0], b))?);
        Ok(v)
    }

    /// GPU seconds of one decode step for `rows` rows already set up by a
    /// previous `decode` call (slots and buffers hold valid state). Profiling only.
    pub fn profile_decode_step(&self, gpu: &Gpu, w: &Weights, slots: &Slots, db: &DecodeBuf, rows: &[RowInit]) -> Result<f64, String> {
        Self::check_fit(db, slots, rows.len())?;
        let rp: Vec<i32> = rows.iter().enumerate().flat_map(|(j, r)| [r.slot as i32, r.len as i32, r.pos, j as i32]).collect();
        sys::write(&db.rp[0], 0, &rp);
        let cmd = gpu.cmd();
        let e = cmd.encoder();
        self.decode_step(&e, w.buf(), db, slots, rows.len(), 0);
        e.end();
        cmd.commit();
        cmd.wait()
    }

    // ----- decode ---------------------------------------------------------

    fn decode_step(&self, e: &Enc, wb: &Buf, db: &DecodeBuf, slots: &Slots, rows: usize, par: usize) {
        let wa = |off| Arg { buf: wb, off };
        let rp: Arg = (&db.rp[par]).into();
        let q = self.embed;
        e.tag("decode.embed");
        e.dispatch(
            &self.p.embed_rows,
            &[(&db.tok[1 - par]).into(), rp, wa(q.w), wa(q.s), wa(q.b), (&db.h).into()],
            &EmbedRowParams { d: u(HIDDEN), vocab: u(q.n) },
            (rows, 1, 1),
            256,
        );
        let h: Arg = (&db.h).into();
        let xn: Arg = (&db.xn).into();
        for layer in &self.layers {
            e.tag("decode.in_norm");
            self.rmsnorm(e, wb, h, layer.in_norm, xn, rows, 1, 0);
            match &layer.mixer {
                Mixer::Gdn { idx, qkv, z, a, b, conv_w, a_log, dt_bias, norm_w, out } => {
                    if self.fused_decode {
                        e.tag("decode.gdn.qkv_z_proj");
                        self.qmv_pair(e, wb, xn, *qkv, *z, ((&db.a).into(), QKV), ((&db.bb).into(), ZDIM), false, rows);
                        e.tag("decode.gdn.b_a_proj");
                        self.qmv_pair(e, wb, xn, *b, *a, (at(&db.ab, 0), 32), (at(&db.ab, 16 * 4), 32), false, rows);
                    } else {
                        e.tag("decode.gdn.qkv_z_proj");
                        self.qmv(e, wb, xn, HIDDEN, *qkv, Epi::Store, (&db.a).into(), QKV, rows);
                        self.qmv(e, wb, xn, HIDDEN, *z, Epi::Store, (&db.bb).into(), ZDIM, rows);
                        e.tag("decode.gdn.b_a_proj");
                        self.qmv(e, wb, xn, HIDDEN, *b, Epi::Store, at(&db.ab, 0), 32, rows);
                        self.qmv(e, wb, xn, HIDDEN, *a, Epi::Store, at(&db.ab, 16 * 4), 32, rows);
                    }
                    let cp = GdnDecParams { layer: u(*idx), eps_n: EPS / 128.0 };
                    e.tag("decode.gdn.conv");
                    e.dispatch(
                        &self.p.gdn_conv_dec,
                        &[(&db.a).into(), wa(*conv_w), (&db.ab).into(), wa(*a_log), wa(*dt_bias), (&db.c).into(), (&db.gb).into(), (&slots.conv).into(), rp],
                        &cp,
                        (48, rows, 1),
                        128,
                    );
                    let sp = ScanParams { l: 1, layer: u(*idx), slot_stride: u(SLOT_STATE) };
                    e.tag("decode.gdn.state_step");
                    e.dispatch(
                        &self.p.gdn_step_dec,
                        &[(&db.c).into(), (&db.gb).into(), (&db.d).into(), (&slots.state).into(), rp],
                        &sp,
                        (8, GDN_HEADS, rows),
                        64,
                    );
                    let gp = GatedNormParams { eps: EPS, ldz: u(ZDIM) };
                    e.tag("decode.gdn.gated_norm");
                    e.dispatch(&self.p.gated_norm, &[(&db.d).into(), (&db.bb).into(), wa(*norm_w)], &gp, (GDN_HEADS, rows, 1), 128);
                    e.tag("decode.gdn.out_proj");
                    self.qmv(e, wb, (&db.d).into(), ZDIM, *out, Epi::Add(h, HIDDEN), h, HIDDEN, rows);
                }
                Mixer::Attn { idx, q, k, v, o, q_norm, k_norm } => {
                    e.tag("decode.attn.q_proj");
                    self.qmv(e, wb, xn, HIDDEN, *q, Epi::Store, (&db.a).into(), 4096, rows);
                    e.tag("decode.attn.k_v_proj");
                    if self.fused_decode {
                        self.qmv_pair(e, wb, xn, *k, *v, (at(&db.bb, 0), 1024), (at(&db.bb, 512 * 4), 1024), false, rows);
                    } else {
                        self.qmv(e, wb, xn, HIDDEN, *k, Epi::Store, at(&db.bb, 0), 1024, rows);
                        self.qmv(e, wb, xn, HIDDEN, *v, Epi::Store, at(&db.bb, 512 * 4), 1024, rows);
                    }
                    let pp = PrepParams { l: 1, cap: u(slots.cap), layer: u(*idx), eps: EPS };
                    e.tag("decode.attn.qknorm_rope_kv_store");
                    e.dispatch(
                        &self.p.attn_prep_dec,
                        &[
                            (&db.a).into(),
                            (&db.bb).into(),
                            wa(*q_norm),
                            wa(*k_norm),
                            rp,
                            (&self.invf).into(),
                            (&db.qd).into(),
                            (&slots.kc).into(),
                            (&slots.vc).into(),
                        ],
                        &pp,
                        (12, rows, 1),
                        256,
                    );
                    let nsplit = Self::nsplit(slots);
                    let ap = DecAttnParams { cap: u(slots.cap), layer: u(*idx), chunk: u(ATTN_CHUNK), nsplit: u(nsplit), scale: (HEAD_DIM as f32).powf(-0.5) };
                    e.tag("decode.attn.attn_partial");
                    e.dispatch(
                        &self.p.attn_dec,
                        &[(&db.qd).into(), (&slots.kc).into(), (&slots.vc).into(), rp, (&db.part).into()],
                        &ap,
                        (nsplit, KV_HEADS, rows),
                        128,
                    );
                    e.tag("decode.attn.attn_combine_gate");
                    e.dispatch(&self.p.attn_dec_combine, &[(&db.part).into(), (&db.a).into(), rp, (&db.d).into()], &ap, (ATT_HEADS, rows, 1), 256);
                    e.tag("decode.attn.o_proj");
                    self.qmv(e, wb, (&db.d).into(), ZDIM, *o, Epi::Add(h, HIDDEN), h, HIDDEN, rows);
                }
            }
            e.tag("decode.post_norm");
            self.rmsnorm(e, wb, h, layer.post_norm, xn, rows, 1, 0);
            e.tag("decode.mlp.gate_up_silu");
            if self.fused_decode {
                self.qmv_pair(e, wb, xn, layer.gate, layer.up, ((&db.a).into(), MLP), ((&db.a).into(), MLP), true, rows);
            } else {
                self.qmv(e, wb, xn, HIDDEN, layer.gate, Epi::Store, (&db.a).into(), MLP, rows);
                self.qmv(e, wb, xn, HIDDEN, layer.up, Epi::SiluMul((&db.a).into(), MLP), (&db.a).into(), MLP, rows);
            }
            e.tag("decode.mlp.down");
            self.qmv(e, wb, (&db.a).into(), MLP, layer.down, Epi::Add(h, HIDDEN), h, HIDDEN, rows);
        }
        e.tag("decode.final_norm_lm_head_argmax");
        self.lm_argmax(e, wb, &db.h, 1, 0, &db.xn, &db.pv, &db.pi, &db.tok[par], rows);
    }

    /// Greedy decode of `rows` (each already prefilled into its slot) until
    /// every row has finished ([`Decoder`]). Returns each row's tokens: the
    /// prefill token first, the stop token (if reached) last. An `Err` means
    /// the state of every slot in `rows` is unusable.
    pub fn decode(&self, gpu: &Gpu, w: &Weights, slots: &Slots, db: &DecodeBuf, rows: &[RowInit]) -> Result<(Vec<Vec<i32>>, DecodeStats), String> {
        let mut d = Decoder::new(self, gpu, w, slots, db);
        for (i, r) in rows.iter().enumerate() {
            d.add(i, *r).map_err(|e| format!("row {i}: {e}"))?;
        }
        let mut out = vec![Vec::new(); rows.len()];
        for (i, toks) in d.run(usize::MAX)? {
            out[i] = toks;
        }
        Ok((out, d.stats))
    }
}

/// A row in a [`Decoder`]: the caller's id, its start, its output so far,
/// how many tokens it has been fed, its runaway guard, and whether it has
/// finished.
struct Row {
    id: usize,
    init: RowInit,
    out: Vec<i32>,
    fed: usize,
    guard: Option<Guard>,
    done: bool,
}

impl Row {
    /// Ended on a stop token or reached its token limit.
    fn finished(&self) -> bool {
        self.out.last().is_some_and(|t| STOP.contains(t)) || self.out.len() >= self.init.max_tokens
    }
}

/// Greedy decode of rows that join between steps: each row is prefilled
/// into its own slot, then [`Decoder::add`]ed; [`Decoder::run`] decodes all
/// rows together until enough of them have finished (stop token, token
/// limit, or a periodic tail of `repeat_span` tokens, [`crate::repeat`]) and
/// hands those back, so their slots can take new rows while the others carry
/// on. A row's tokens do not depend on the other rows or on when it joined
/// (batch invariance, `kernels/text.metal`).
///
/// Within a run, steps are pipelined two deep: step n + 1 is committed
/// before step n's tokens are read back (its embedding reads them on the
/// GPU through the per-step row table's `src`), so a finished row is
/// noticed one step late and dropped from the following step. A run ends
/// with no step in flight; the next run starts from each row's last token,
/// written by the CPU.
///
/// Every token is checked against the vocabulary: the prefill token by
/// `add`, each step's tokens when they are read back. A step can run on an
/// invalid id read back too late; `embed_rows` clamps the id into the table,
/// so that step reads no memory out of bounds, and the error is returned
/// only after it completes, so no command buffer outlives the run. No step
/// is committed after an invalid token has been read back.
pub struct Decoder<'a> {
    text: &'a Text,
    gpu: &'a Gpu,
    w: &'a Weights,
    slots: &'a Slots,
    db: &'a DecodeBuf,
    rows: Vec<Row>,
    pub stats: DecodeStats,
}

impl<'a> Decoder<'a> {
    pub fn new(text: &'a Text, gpu: &'a Gpu, w: &'a Weights, slots: &'a Slots, db: &'a DecodeBuf) -> Decoder<'a> {
        Decoder { text, gpu, w, slots, db, rows: Vec::new(), stats: DecodeStats::default() }
    }

    /// Rows in the decoder (not yet handed back).
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Adds a row prefilled into slot `row.slot` (no other row of the decoder
    /// may use it); `id` names it in [`Decoder::run`]'s result.
    pub fn add(&mut self, id: usize, row: RowInit) -> Result<(), String> {
        let (n, cap) = (self.slots.n, self.slots.cap);
        if row.slot >= n || row.len + row.max_tokens + 1 > cap || self.rows.iter().any(|r| r.init.slot == row.slot) {
            return Err(format!("row {row:?} does not fit slots (n {n}, cap {cap}, or its slot is taken)"));
        }
        self.text.check_token(row.first).map_err(|e| format!("prefill token: {e}"))?;
        let guard = (row.repeat_span > 0).then(|| Guard::new(MAX_PERIOD, row.repeat_span));
        self.rows.push(Row { id, init: row, out: vec![row.first], fed: 0, guard, done: false });
        Ok(())
    }

    /// Decodes until at least `want` rows have finished (rows already
    /// finished when added count) or none is left, and returns the finished
    /// rows' ids and tokens (prefill token first, stop token last if
    /// reached), in the order they were added. On `Err` every row is dropped
    /// and the state of their slots is unusable.
    pub fn run(&mut self, want: usize) -> Result<Vec<(usize, Vec<i32>)>, String> {
        let r = self.step_until(want);
        if r.is_err() {
            self.rows.clear();
        }
        r?;
        let (fin, keep): (Vec<Row>, Vec<Row>) = std::mem::take(&mut self.rows).into_iter().partition(|r| r.done);
        self.rows = keep;
        Ok(fin.into_iter().map(|r| (r.id, r.out)).collect())
    }

    /// The step loop of [`Decoder::run`]: marks finished rows `done`.
    fn step_until(&mut self, want: usize) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        let (text, gpu, slots, db) = (self.text, self.gpu, self.slots, self.db);
        let wb = self.w.buf();
        let rows = &mut self.rows;
        let st = &mut self.stats;
        for r in rows.iter_mut() {
            r.done = r.finished();
        }
        let mut nfin = rows.iter().filter(|r| r.done).count();
        let mut cur: Vec<usize> = (0..rows.len()).filter(|&i| !rows[i].done).collect();
        Text::check_fit(db, slots, cur.len())?;
        // Step 0 reads tok[1]: each row's last token, in `cur` order (src = identity).
        let last: Vec<i32> = cur.iter().map(|&i| *rows[i].out.last().expect("a row has its prefill token")).collect();
        sys::write(&db.tok[1], 0, &last);
        let mut prev_list: Vec<usize> = cur.clone();
        let mut inflight: Option<(Cmd, Vec<usize>, usize)> = None;
        let mut step = 0usize;
        loop {
            let mut this: Option<(Cmd, Vec<usize>, usize)> = None;
            if !cur.is_empty() && nfin < want {
                let par = step % 2;
                let mut rp = Vec::with_capacity(cur.len() * 4);
                for (j, &i) in cur.iter().enumerate() {
                    let src = if step == 0 { j } else { prev_list.iter().position(|&x| x == i).expect("row in previous step") };
                    let r = &mut rows[i];
                    let k = r.fed;
                    rp.extend_from_slice(&[r.init.slot as i32, (r.init.len + k) as i32, r.init.pos + k as i32, src as i32]);
                    r.fed += 1;
                }
                sys::write(&db.rp[par], 0, &rp);
                let cmd = gpu.cmd();
                let e = cmd.encoder();
                text.decode_step(&e, wb, db, slots, cur.len(), par);
                e.end();
                cmd.commit();
                st.steps += 1;
                st.row_steps += cur.len();
                this = Some((cmd, cur.clone(), par));
                step += 1;
            }
            if let Some((cmd, list, par)) = inflight.take() {
                let read = cmd.wait().and_then(|s| {
                    st.gpu_s += s;
                    let toks: Vec<i32> = sys::read(&db.tok[par], 0, list.len());
                    for (j, &i) in list.iter().enumerate() {
                        let r = &mut rows[i];
                        if r.done {
                            continue;
                        }
                        let t = toks[j];
                        text.check_token(t).map_err(|e| format!("row {}: {e}", r.id))?;
                        r.out.push(t);
                        r.done = r.finished() || r.guard.as_mut().is_some_and(|g| g.push(&r.out));
                        nfin += usize::from(r.done);
                    }
                    Ok(())
                });
                if let Err(e) = read {
                    // The step committed above may still be running on these
                    // buffers: let it finish before the caller reuses them.
                    if let Some((cmd, _, _)) = this {
                        let _ = cmd.wait();
                    }
                    st.wall_s += t0.elapsed().as_secs_f64();
                    return Err(e);
                }
            }
            match this {
                Some((cmd, list, par)) => {
                    prev_list = list.clone();
                    cur = list.iter().copied().filter(|&i| !rows[i].done).collect();
                    inflight = Some((cmd, list, par));
                }
                None => break,
            }
        }
        st.wall_s += t0.elapsed().as_secs_f64();
        Ok(())
    }
}
