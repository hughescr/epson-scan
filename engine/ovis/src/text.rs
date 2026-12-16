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

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use crate::config::Config;
use crate::fault::{self, Faults};
use crate::repeat::{Guard, MAX_PERIOD};
use crate::spec::Drafts;
use crate::sys::{self, Arg, Buf, Cmd, Enc, Gpu, Pso};
use crate::weights::{DType, Weights};
use lookup_draft::bpe::{Bpe, Cache};
use lookup_draft::live::{Hint, Page as LivePage};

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
    gdn_conv_bank: Pso,
    gdn_step_bank: Pso,
    slot_copy: Pso,
    gated_norm: Pso,
    attn_prep: Pso,
    attn_prep_dec: Pso,
    attn_prefill: Pso,
    attn_dec: Pso,
    attn_dec_pipe2: Pso,
    attn_dec_pipe4: Pso,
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
///
/// With `banks > 0` (speculative verify rounds, [`Text::verify_round`]) the
/// recurrent buffers also hold `groups` groups of `banks` extra DeltaNet
/// states and conv windows ("state banks", pseudo-slots past the `rows`
/// real ones, [`Slots::bank`]). A page in verify rounds holds one group;
/// its bank 0 is its slot's own state. With fewer groups than slots, only
/// that many pages decode in rounds at once ([`Decoder::set_live`]).
pub struct Slots {
    n: usize,
    cap: usize,
    rows: usize,
    banks: usize,
    groups: usize,
    positions: usize,
    kc: Buf,
    vc: Buf,
    state: Buf,
    conv: Buf,
}

/// Bytes of one slot's (or one state bank's) recurrent state: DeltaNet state
/// plus conv window, f32 (20.2 MB).
pub const RECURRENT_BYTES: usize = (SLOT_STATE + CONV_STATE) * 4;

impl Slots {
    /// `n` slots of `cap` positions.
    pub fn new(gpu: &Gpu, n: usize, cap: usize) -> Result<Slots, String> {
        Slots::with_banks(gpu, n, cap, 0)
    }

    /// `n` slots of `cap` positions and a group of `banks` state banks (0 to
    /// [`crate::spec::MAX_K`]) per slot.
    pub fn with_banks(gpu: &Gpu, n: usize, cap: usize, banks: usize) -> Result<Slots, String> {
        Slots::with_bank_groups(gpu, n, cap, banks, n)
    }

    /// `n` slots of `cap` positions and `groups` (at most `n`) groups of
    /// `banks` state banks (0 to [`crate::spec::MAX_K`]).
    pub fn with_bank_groups(gpu: &Gpu, n: usize, cap: usize, banks: usize, groups: usize) -> Result<Slots, String> {
        let positions = n.checked_mul(cap).ok_or("GPU memory: slot positions overflow")?;
        let mut s = Slots::alloc_banks(gpu, n, positions, banks, groups)?;
        s.shape(n, cap)?;
        Ok(s)
    }

    /// Up to `rows` slots and `positions` KV positions in all (shaped as
    /// `rows` slots of `positions / rows` until [`Slots::shape`]).
    pub fn alloc(gpu: &Gpu, rows: usize, positions: usize) -> Result<Slots, String> {
        Slots::alloc_banks(gpu, rows, positions, 0, 0)
    }

    /// Recurrent states (slots and banks) of `rows` slots and `groups`
    /// groups of `banks` state banks; `Err` past [`crate::spec::MAX_K`]
    /// banks, more groups than slots, or on overflow.
    fn recurrent_states(rows: usize, banks: usize, groups: usize) -> Result<usize, String> {
        if banks > crate::spec::MAX_K {
            return Err(format!("{banks} state banks per group: at most {}", crate::spec::MAX_K));
        }
        if groups > rows {
            return Err(format!("{groups} groups of state banks for {rows} slots"));
        }
        banks.checked_mul(groups).and_then(|b| rows.checked_add(b)).ok_or_else(|| "GPU memory: state banks overflow".into())
    }

    /// As [`Slots::alloc`], with `groups` groups of `banks` state banks.
    fn alloc_banks(gpu: &Gpu, rows: usize, positions: usize, banks: usize, groups: usize) -> Result<Slots, String> {
        let recurrent = Slots::recurrent_states(rows, banks, groups)?;
        let kv = bytes(&[positions, KV_BYTES_PER_POSITION / 2], "KV cache")?;
        Ok(Slots {
            n: rows,
            cap: positions / rows.max(1),
            rows,
            banks,
            groups: if banks == 0 { 0 } else { groups },
            positions,
            kc: alloc(gpu, kv, "the K cache")?,
            vc: alloc(gpu, kv, "the V cache")?,
            state: alloc(gpu, bytes(&[recurrent, SLOT_STATE, 4], "DeltaNet state")?, "DeltaNet state")?,
            conv: alloc(gpu, bytes(&[recurrent, CONV_STATE, 4], "conv state")?, "conv state")?,
        })
    }

    /// Recurrent-state index of bank `j` of group `group` for a page in
    /// slot `slot` (bank 0: the slot's own state, whatever the group; banks
    /// `1..=banks` are pseudo-slots past the real ones).
    pub fn bank(&self, slot: usize, group: usize, j: usize) -> usize {
        assert!(slot < self.rows && j <= self.banks, "bank {j} of slot {slot} (rows {}, banks {})", self.rows, self.banks);
        if j == 0 {
            return slot;
        }
        assert!(group < self.groups, "bank group {group} of {}", self.groups);
        self.rows + group * self.banks + j - 1
    }

    /// Groups of state banks ([`Slots::with_bank_groups`]; 0 without banks).
    pub fn groups(&self) -> usize {
        self.groups
    }

    /// Recurrent-state indices in all (slots and their banks).
    fn recurrent(&self) -> usize {
        self.rows + self.groups * self.banks
    }

    /// Raw words of the DeltaNet state at recurrent index `idx` ([`Slots::bank`]).
    /// Tests and diagnostics; read while no command buffer uses the slots.
    pub fn read_state(&self, idx: usize) -> Vec<u32> {
        assert!(idx < self.recurrent(), "state index {idx}");
        sys::read(&self.state, idx * SLOT_STATE, SLOT_STATE)
    }

    /// Raw words of the conv windows at recurrent index `idx` (as [`Slots::read_state`]).
    pub fn read_conv(&self, idx: usize) -> Vec<u32> {
        assert!(idx < self.recurrent(), "conv index {idx}");
        sys::read(&self.conv, idx * CONV_STATE, CONV_STATE)
    }

    /// Element offset of position 0 of (`slot`, attention layer, KV head) in the KV buffers.
    fn kv_base(&self, slot: usize, layer: usize, head: usize) -> usize {
        ((slot * N_ATT + layer) * KV_HEADS + head) * self.cap * HEAD_DIM
    }

    /// Raw f16 bits of the K then V cache of `slot` at `positions`, every
    /// attention layer and KV head (tests and diagnostics).
    pub fn read_kv(&self, slot: usize, positions: std::ops::Range<usize>) -> Vec<u16> {
        assert!(slot < self.n && positions.end <= self.cap, "KV of slot {slot} at {positions:?}");
        let mut out = Vec::with_capacity(2 * N_ATT * KV_HEADS * positions.len() * HEAD_DIM);
        for buf in [&self.kc, &self.vc] {
            for layer in 0..N_ATT {
                for head in 0..KV_HEADS {
                    let off = self.kv_base(slot, layer, head) + positions.start * HEAD_DIM;
                    out.extend(sys::read::<u16>(buf, off, positions.len() * HEAD_DIM));
                }
            }
        }
        out
    }

    /// Fills the K and V cache of `slot` at `positions` with the f16 bits
    /// `value` (tests: poison positions no step may read).
    pub fn fill_kv(&self, slot: usize, positions: std::ops::Range<usize>, value: u16) {
        assert!(slot < self.n && positions.end <= self.cap, "KV of slot {slot} at {positions:?}");
        let fill = vec![value; positions.len() * HEAD_DIM];
        for buf in [&self.kc, &self.vc] {
            for layer in 0..N_ATT {
                for head in 0..KV_HEADS {
                    sys::write(buf, self.kv_base(slot, layer, head) + positions.start * HEAD_DIM, &fill);
                }
            }
        }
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

impl DecodeBuf {
    /// The residual stream of the last step's first `rows` rows (each row's
    /// last layer output, before the final norm). Tests and diagnostics.
    pub fn read_h(&self, rows: usize) -> Vec<f32> {
        assert!(rows <= self.rows, "{rows} rows of {}", self.rows);
        sys::read(&self.h, 0, rows * HIDDEN)
    }

    /// Fills the decode attention's split buffer with the f32 bits `bits`
    /// (tests: a NaN there shows any split the combine reads but no
    /// attention dispatch wrote in the step).
    #[doc(hidden)]
    pub fn fill_splits(&self, bits: u32) {
        sys::write(&self.part, 0, &vec![bits; sys::len(&self.part) / 4]);
    }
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
    /// Steps (verify rounds included).
    pub steps: usize,
    /// Row-steps executed (including the at most one wasted step per row after it stopped).
    pub row_steps: usize,
    pub gpu_s: f64,
    pub wall_s: f64,
    /// Verify rounds: page-rounds by tokens emitted (index 1..=7; 8+ in 0)
    /// and rounds by rows (index = rows, up to [`MAX_ROUND_ROWS`]).
    pub round_tokens: [usize; 8],
    pub round_rows: [usize; MAX_ROUND_ROWS + 1],
    /// Verify rounds: proposed tokens fed, and of those accepted.
    pub drafted: usize,
    pub accepted: usize,
    /// GPU seconds of state-bank copies (canonicalising).
    pub copy_s: f64,
    /// Live proposals: pages whose drafter panicked and that decoded on
    /// without proposals.
    pub dropped: usize,
}

impl DecodeStats {
    /// Adds `o`'s counts and times.
    pub fn add(&mut self, o: &DecodeStats) {
        self.steps += o.steps;
        self.row_steps += o.row_steps;
        self.gpu_s += o.gpu_s;
        self.wall_s += o.wall_s;
        for (a, b) in self.round_tokens.iter_mut().zip(o.round_tokens) {
            *a += b;
        }
        for (a, b) in self.round_rows.iter_mut().zip(o.round_rows) {
            *a += b;
        }
        self.drafted += o.drafted;
        self.accepted += o.accepted;
        self.copy_s += o.copy_s;
        self.dropped += o.dropped;
    }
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
    /// Decode attention kernel; `Auto` picks one of the three per step by
    /// the step's working splits ([`Text::attn_auto`]). Same results bit for
    /// bit; the others only for timing.
    pub attn_kernel: AttnKernel,
    /// Dispatch decode attention over the whole slot capacity instead of the
    /// step's longest row (same results; timing comparisons only).
    pub attn_cap_width: bool,
    /// Developer-only timing switch (env `OVIS_DECODE_ONE_DEEP=1` when the
    /// model loads): [`Decoder::run`] waits for each step's tokens before it
    /// commits the next, instead of keeping two steps in flight, to measure
    /// the host gap a loop that must read every step back would pay. Same
    /// tokens either way (a finished row is dropped one step earlier). It
    /// changes host scheduling whether verify rounds are on or off.
    pub one_deep_decode: bool,
}

/// Most rows a verify round holds ([`Text::verify_round`]). A decoder in
/// verify-round mode with more live rows than this runs plain steps until
/// enough of them finish ([`Decoder::set_spec`]).
pub const MAX_ROUND_ROWS: usize = 16;

/// Decode attention kernel (`kernels/text.metal`): all give the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKernel {
    Auto,
    /// One key at a time.
    Plain,
    /// K/V loads pipelined in groups of 2 keys.
    Pipe2,
    /// K/V loads pipelined in groups of 4 keys.
    Pipe4,
}

/// One page's strip in a verify round ([`Text::verify_round`]): its last
/// output token (not yet fed) followed by proposed next tokens, fed at
/// consecutive positions of the page's slot.
#[derive(Clone, Copy, Debug)]
pub struct Strip<'a> {
    pub slot: usize,
    /// KV write index of the first input (the page's cached positions).
    pub len: usize,
    /// MRoPE position of the first input.
    pub pos: i32,
    /// The page's group of state banks ([`Slots::bank`]; read only for a
    /// strip wider than 1 or a `bank` above 0).
    pub group: usize,
    /// State bank holding the page's current recurrent state (0: the slot's own).
    pub bank: usize,
    /// The inputs: the last output token, then the proposals.
    pub inputs: &'a [i32],
}

/// Rows of a verify round. Strips are taken widest first (ties in input
/// order) and their rows are position-major: position `j` of every strip at
/// least `j + 1` wide is the contiguous block `groups[j] = (first row, rows)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundLayout {
    pub rows: usize,
    pub groups: Vec<(usize, usize)>,
    /// Per strip (input order), the row of each of its positions.
    pub row_of: Vec<Vec<usize>>,
}

/// The [`RoundLayout`] of strips of `widths` inputs each.
pub fn round_layout(widths: &[usize]) -> RoundLayout {
    let mut order: Vec<usize> = (0..widths.len()).collect();
    order.sort_by_key(|&s| std::cmp::Reverse(widths[s]));
    let widest = widths.iter().copied().max().unwrap_or(0);
    let mut groups = Vec::with_capacity(widest);
    let mut row_of = vec![Vec::new(); widths.len()];
    let mut r0 = 0;
    for j in 0..widest {
        let n = order.iter().take_while(|&&s| widths[s] > j).count();
        for (q, &s) in order[..n].iter().enumerate() {
            row_of[s].push(r0 + q);
        }
        groups.push((r0, n));
        r0 += n;
    }
    RoundLayout { rows: r0, groups, row_of }
}

/// `Err` unless every `(slot, KV index)` is a decode row of its own slot
/// among `n` slots of `cap` positions (`slot < n`, `len < cap`, no slot
/// twice): a decode step writes each row's recurrent state in place, so two
/// rows of one slot would race.
fn check_row_slots(n: usize, cap: usize, rows: impl Iterator<Item = (usize, usize)>) -> Result<(), String> {
    let mut seen: Vec<usize> = Vec::new();
    for (i, (slot, len)) in rows.enumerate() {
        if slot >= n || len >= cap || seen.contains(&slot) {
            return Err(format!("row {i} (slot {slot}, KV index {len}) does not fit slots (n {n}, cap {cap}, or its slot is taken)"));
        }
        seen.push(slot);
    }
    Ok(())
}

/// `Err` unless the recurrent-state copies `(src, dst)` can run as one
/// dispatch over `states` states: each in range, no state copied onto
/// itself, no destination written twice or also read by another pair (the
/// pairs run in no set order).
fn check_copy_pairs(states: usize, pairs: &[(usize, usize)]) -> Result<(), String> {
    for (i, &(s, d)) in pairs.iter().enumerate() {
        if s >= states || d >= states || s == d {
            return Err(format!("recurrent copy {s} -> {d} outside {states} states (or onto itself)"));
        }
        if pairs.iter().enumerate().any(|(j, &(s2, d2))| s2 == d || (j != i && d2 == d)) {
            return Err(format!("recurrent copies {pairs:?}: state {d} is written twice or written and read"));
        }
    }
    Ok(())
}

/// `Err` unless the tables of a [`ProfileStep`] of `n` rows fit `slots`
/// slots of `cap` positions and `db_rows` decode rows: every row in the
/// slots and reading a token of the step, no KV position `(slot, len)`
/// written twice, a DeltaNet table (when given, and required with extra
/// dispatches) of one entry per row (plus one for the extra dispatches)
/// inside the slots, and no recurrent state (the DeltaNet table's slots,
/// else the rows') written by two rows.
fn check_profile_tables(slots: usize, cap: usize, db_rows: usize, s: &ProfileStep) -> Result<(), String> {
    let n = s.rows.len();
    if n == 0 {
        return Err("a step needs at least one row".into());
    }
    let idx = |v: i32, below: usize| usize::try_from(v).ok().filter(|&x| x < below);
    let in_slots = |t: &[i32; 4]| idx(t[0], slots).is_some() && idx(t[1], cap).is_some();
    if let Some(bad) = s.rows.iter().find(|t| !in_slots(t) || idx(t[3], n).is_none()) {
        return Err(format!("row {bad:?} is outside the slots ({slots} of {cap} positions) or reads a token past row {n}"));
    }
    if let Some((i, t)) = s.rows.iter().enumerate().find(|(i, t)| s.rows[..*i].iter().any(|o| o[..2] == t[..2])) {
        return Err(format!("row {i} ({t:?}) writes a KV position another row writes"));
    }
    let want = n + usize::from(s.extra > 0);
    if s.extra > 0 && (s.gdn.is_none() || want > db_rows) {
        return Err(format!("extra dispatches need a DeltaNet table of {want} entries and {want} decode rows ({db_rows} allocated)"));
    }
    let recurrent = match s.gdn {
        Some(g) => {
            if g.len() != want || !g.iter().all(in_slots) {
                return Err(format!("the DeltaNet table needs {want} entries inside the slots"));
            }
            g
        }
        None => s.rows,
    };
    if let Some((i, t)) = recurrent.iter().enumerate().find(|(i, t)| recurrent[..*i].iter().any(|o| o[0] == t[0])) {
        return Err(format!("DeltaNet entry {i} ({t:?}) writes the recurrent state of a slot another entry writes"));
    }
    Ok(())
}

/// A decode step for timing only ([`Text::profile_step`]): explicit row
/// tables instead of [`RowInit`]s, so rows can share a slot's KV cache at
/// consecutive positions (a strip of positions of one page).
pub struct ProfileStep<'a> {
    /// `(slot, len, pos, src)` per row, as the decode row table: the
    /// embedding reads token `src` of the step's input, the KV cache write
    /// and attention use `slot` at position `len`, MRoPE uses `pos`.
    pub rows: &'a [[i32; 4]],
    /// When given, the DeltaNet dispatches (conv window and recurrent state)
    /// address slots through this table instead (entry `r` for row `r`), so
    /// rows sharing a KV slot can keep separate recurrent scratch state.
    pub gdn: Option<&'a [[i32; 4]]>,
    /// One-row DeltaNet decode dispatch pairs (conv, state step) added after
    /// each DeltaNet layer's own, on activation row `rows.len()` and DeltaNet
    /// table entry `rows.len()` (so `gdn` must have one more entry). Their
    /// values are not used; they cost what per-position dispatches would.
    pub extra: usize,
}

/// Extra dispatches of a decode step ([`ProfileStep`]) or a verify round's
/// per-position DeltaNet dispatches ([`Text::verify_round`]); none in a
/// plain decode step.
#[derive(Clone, Copy, Default)]
struct StepVariant<'a> {
    gdn_table: bool,
    extra: usize,
    extra_row: usize,
    /// Verify round: the DeltaNet conv and state dispatches run once per
    /// position block `(first row, rows)` ([`RoundLayout::groups`]) on the
    /// bank kernels, addressed through the bank table in `rp[1]`.
    banks: Option<&'a [(usize, usize)]>,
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
            attn_kernel: AttnKernel::Auto,
            attn_cap_width: false,
            one_deep_decode: std::env::var("OVIS_DECODE_ONE_DEEP").is_ok_and(|v| v == "1"),
            p: Pipelines {
                qgemm: gpu.pso("qgemm"),
                rmsnorm: gpu.pso("rmsnorm"),
                gdn_conv: gpu.pso("gdn_conv"),
                gdn_conv_dec: gpu.pso("gdn_conv_dec"),
                conv_save: gpu.pso("conv_save"),
                gdn_scan: gpu.pso("gdn_scan"),
                gdn_step_dec: gpu.pso("gdn_step_dec"),
                gdn_conv_bank: gpu.pso("gdn_conv_bank"),
                gdn_step_bank: gpu.pso("gdn_step_bank"),
                slot_copy: gpu.pso("slot_copy"),
                gated_norm: gpu.pso("gated_norm"),
                attn_prep: gpu.pso("attn_prep"),
                attn_prep_dec: gpu.pso("attn_prep_dec"),
                attn_prefill: gpu.pso("attn_prefill"),
                attn_dec: gpu.pso("attn_dec"),
                attn_dec_pipe2: gpu.pso("attn_dec_pipe2"),
                attn_dec_pipe4: gpu.pso("attn_dec_pipe4"),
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

    /// Splits of decode attention on `slots`: the `part` stride, one per 256
    /// positions of the slot capacity.
    fn nsplit(slots: &Slots) -> usize {
        slots.cap.div_ceil(ATTN_CHUNK)
    }

    /// Width of a decode step's attention dispatch: the splits of the
    /// longest row, whose cache holds `max_len` positions before the step
    /// (the step attends over `max_len + 1` keys). A row's own splits
    /// (`ceil((len + 1) / 256)`) are at most this, and the threadgroups past
    /// a shorter row's length return at once, as those past `cap` did, so
    /// each row's arithmetic is the same whatever the width.
    fn live_splits(max_len: usize) -> usize {
        (max_len + 1).div_ceil(ATTN_CHUNK)
    }

    /// Decode attention dispatch width: [`Text::live_splits`], or the slot
    /// capacity's splits with `attn_cap_width` (timing only).
    fn attn_width(&self, slots: &Slots, max_len: usize) -> usize {
        if self.attn_cap_width { Self::nsplit(slots) } else { Self::live_splits(max_len) }
    }

    /// Splits holding keys in a step whose rows' caches hold `lens`
    /// positions (each row attends over `len + 1` keys): the attention's
    /// working threadgroups, per KV head.
    fn step_splits(lens: impl Iterator<Item = usize>) -> usize {
        lens.map(Self::live_splits).sum()
    }

    /// `(max_len, splits)` of a step whose row table holds the cache lengths
    /// `lens`, one per row: the longest ([`Text::attn_width`]) and
    /// [`Text::step_splits`]. A verify round passes every row of every strip
    /// (`len + j`), not the strips' first rows: a strip's later rows attend
    /// over more keys and may need one more split.
    fn step_keys(lens: impl Iterator<Item = usize> + Clone) -> (usize, usize) {
        (lens.clone().max().unwrap_or(0), Self::step_splits(lens))
    }

    /// The decode attention kernel for a step with `splits` working splits
    /// ([`Text::step_splits`]). Every kernel gives the same bits, so the
    /// choice is speed only ([`Text::attn_auto`] for `Auto`).
    fn attn_pso(&self, splits: usize) -> &Pso {
        self.attn_kernel_pso(Self::attn_select(self.attn_kernel, splits))
    }

    /// The kernel `kernel` runs for a step of `splits` working splits:
    /// itself, or [`Text::attn_auto`]'s choice for `Auto`.
    fn attn_select(kernel: AttnKernel, splits: usize) -> AttnKernel {
        if kernel == AttnKernel::Auto { Self::attn_auto(splits) } else { kernel }
    }

    fn attn_kernel_pso(&self, kernel: AttnKernel) -> &Pso {
        match kernel {
            AttnKernel::Pipe2 => &self.p.attn_dec_pipe2,
            AttnKernel::Pipe4 => &self.p.attn_dec_pipe4,
            AttnKernel::Plain | AttnKernel::Auto => &self.p.attn_dec,
        }
    }

    /// `Auto`'s kernel for `splits` working splits per KV head, fitted with
    /// `bench --attn-sweep` on the M3 Max (1..=16 rows at contexts 1100,
    /// 4142, 8083 and 12000) and checked at 2500, 6000 and 10000: at most
    /// about 3% above the fastest kernel and never measurably above the
    /// plain kernel. With few threadgroups load latency is exposed and the
    /// deepest pipeline (4 keys) is fastest (up to 65% less attention time);
    /// with more, its registers cost occupancy and 2 keys is fastest (8-17%
    /// less), except in two bands where the plain kernel's threadgroups fill
    /// the GPU better (pipelining was 1-18% slower at most points there; the
    /// second band is narrow and only 1-3% either way).
    fn attn_auto(splits: usize) -> AttnKernel {
        match splits {
            0..=80 => AttnKernel::Pipe4,
            130..=180 | 276..=300 => AttnKernel::Plain,
            _ => AttnKernel::Pipe2,
        }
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

    /// `Err` unless `rows` fit `db` and `slots` for one decode step: each in
    /// its own slot of the current shape, with room in it for the step's key
    /// (`len + 1 <= cap`). The profiling entry points' check (the decoder's
    /// is [`Decoder::add`]).
    fn check_rows(db: &DecodeBuf, slots: &Slots, rows: &[RowInit]) -> Result<(), String> {
        Self::check_fit(db, slots, rows.len())?;
        check_row_slots(slots.n, slots.cap, rows.iter().map(|r| (r.slot, r.len)))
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
        Self::check_rows(db, slots, rows)?;
        if reps == 0 {
            return Err("profile_decode_ops: reps must be at least 1".into());
        }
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
            let max_len = rows.iter().map(|r| r.len).max().unwrap_or(0);
            let live = self.attn_width(slots, max_len);
            let ap = DecAttnParams { cap: u(slots.cap), layer: u(*idx), chunk: u(ATTN_CHUNK), nsplit: u(nsplit), scale: (HEAD_DIM as f32).powf(-0.5) };
            let attn = self.attn_pso(Self::step_splits(rows.iter().map(|r| r.len)));
            v.push(run("attn split", &|e| {
                e.dispatch(attn, &[(&db.qd).into(), (&slots.kc).into(), (&slots.vc).into(), rpa, (&db.part).into()], &ap, (live, KV_HEADS, b), 128);
            })?);
            v.push(run("attn combine", &|e| {
                e.dispatch(&self.p.attn_dec_combine, &[(&db.part).into(), (&db.a).into(), rpa, (&db.d).into()], &ap, (ATT_HEADS, b, 1), 256);
            })?);
            v.push(run("attn qmv o 1024", &|e| self.qmv(e, wb, (&db.d).into(), ZDIM, *o, Epi::Store, (&db.c).into(), HIDDEN, b))?);
        }
        v.push(run("lm_head+argmax", &|e| self.lm_argmax(e, wb, &db.h, 1, 0, &db.xn, &db.pv, &db.pi, &db.tok[0], b))?);
        Ok(v)
    }

    /// GPU seconds of one decode attention dispatch (`attn_kernel`'s choice)
    /// for `rows`, the mean of `reps` back to back in one command buffer.
    /// Profiling only.
    pub fn profile_decode_attn(&self, gpu: &Gpu, slots: &Slots, db: &DecodeBuf, rows: &[RowInit], reps: usize) -> Result<f64, String> {
        Self::check_rows(db, slots, rows)?;
        if reps == 0 {
            return Err("profile_decode_attn: reps must be at least 1".into());
        }
        let rp: Vec<i32> = rows.iter().enumerate().flat_map(|(j, r)| [r.slot as i32, r.len as i32, r.pos, j as i32]).collect();
        sys::write(&db.rp[0], 0, &rp);
        let max_len = rows.iter().map(|r| r.len).max().unwrap_or(0);
        let ap = DecAttnParams { cap: u(slots.cap), layer: 0, chunk: u(ATTN_CHUNK), nsplit: u(Self::nsplit(slots)), scale: (HEAD_DIM as f32).powf(-0.5) };
        let pso = self.attn_pso(Self::step_splits(rows.iter().map(|r| r.len)));
        let cmd = gpu.cmd();
        let e = cmd.encoder();
        for _ in 0..reps {
            e.dispatch(
                pso,
                &[(&db.qd).into(), (&slots.kc).into(), (&slots.vc).into(), (&db.rp[0]).into(), (&db.part).into()],
                &ap,
                (self.attn_width(slots, max_len), KV_HEADS, rows.len()),
                128,
            );
        }
        e.end();
        cmd.commit();
        Ok(cmd.wait()? / reps as f64)
    }

    /// GPU seconds of one decode step for `rows` rows already set up by a
    /// previous `decode` call (slots and buffers hold valid state). Profiling only.
    pub fn profile_decode_step(&self, gpu: &Gpu, w: &Weights, slots: &Slots, db: &DecodeBuf, rows: &[RowInit]) -> Result<f64, String> {
        Self::check_rows(db, slots, rows)?;
        let rp: Vec<i32> = rows.iter().enumerate().flat_map(|(j, r)| [r.slot as i32, r.len as i32, r.pos, j as i32]).collect();
        sys::write(&db.rp[0], 0, &rp);
        let max_len = rows.iter().map(|r| r.len).max().unwrap_or(0);
        let splits = Self::step_splits(rows.iter().map(|r| r.len));
        let cmd = gpu.cmd();
        let e = cmd.encoder();
        self.decode_step(&e, w.buf(), db, slots, rows.len(), max_len, splits, 0);
        e.end();
        cmd.commit();
        cmd.wait()
    }

    /// GPU seconds and wall seconds (encode, commit, wait) of one decode
    /// step given as explicit row tables ([`ProfileStep`]), on whatever the
    /// slots and buffers hold. Timing only: overwrites the state of every
    /// slot the tables name and the decode buffers' contents. The row table
    /// goes to `db.rp[0]`, the DeltaNet table to `db.rp[1]`; the embedding
    /// reads `db.tok[1]`.
    pub fn profile_step(&self, gpu: &Gpu, w: &Weights, slots: &Slots, db: &DecodeBuf, s: &ProfileStep) -> Result<(f64, f64), String> {
        let n = s.rows.len();
        Self::check_fit(db, slots, n)?;
        check_profile_tables(slots.n, slots.cap, db.rows, s)?;
        if let Some(g) = s.gdn {
            let flat: Vec<i32> = g.iter().flatten().copied().collect();
            sys::write(&db.rp[1], 0, &flat);
        }
        let flat: Vec<i32> = s.rows.iter().flatten().copied().collect();
        sys::write(&db.rp[0], 0, &flat);
        let v = StepVariant { gdn_table: s.gdn.is_some(), extra: s.extra, extra_row: n, banks: None };
        let (max_len, splits) = Self::step_keys(s.rows.iter().map(|t| t[1] as usize));
        let t0 = std::time::Instant::now();
        let cmd = gpu.cmd();
        let e = cmd.encoder();
        self.decode_step_as(&e, w.buf(), db, slots, n, max_len, splits, 0, v);
        e.end();
        cmd.commit();
        let g = cmd.wait()?;
        Ok((g, t0.elapsed().as_secs_f64()))
    }

    // ----- speculative verify rounds ----------------------------------------

    /// One verify round of speculative decoding, as one synchronous command
    /// buffer: every strip's inputs are fed at consecutive positions of its
    /// slot (`len + j`, MRoPE `pos + j`), all strips together as the rows of
    /// one decode step ([`round_layout`]). Every kernel but the DeltaNet conv
    /// and state step runs once over all rows, unchanged; those two run
    /// once per position on copies that load position `j`'s state from bank
    /// `j - 1` (position 0: the strip's `bank`) and store it to bank `j`.
    /// So the K/V, state and output of position `j` are those of feeding the
    /// inputs one at a time (rows are computed independently; attention of
    /// position `j` reads keys `0..=len + j`, written by this round's earlier
    /// positions). The attention's width and kernel follow every row of the
    /// round ([`Text::round_keys`]). Returns each strip's argmax per
    /// position, and GPU seconds.
    ///
    /// The slots need `banks >= width - 1`; K/V positions `len..len + width`
    /// and banks `1..width` of each strip's slot are overwritten. A round
    /// holds at most [`MAX_ROUND_ROWS`] rows.
    pub fn verify_round(&self, gpu: &Gpu, w: &Weights, slots: &Slots, db: &DecodeBuf, strips: &[Strip]) -> Result<(Vec<Vec<i32>>, f64), String> {
        let (lay, g) = self.round(gpu, w, slots, db, strips, false)?;
        let toks: Vec<i32> = sys::read(&db.tok[0], 0, lay.rows);
        Ok((lay.row_of.iter().map(|rows| rows.iter().map(|&r| toks[r]).collect()).collect(), g))
    }

    /// Timing only (`bench --spec-a1`): GPU seconds of [`Text::verify_round`]
    /// of `strips` with its DeltaNet bank dispatches issued once over all
    /// rows instead of once per strip position. Its values are wrong (a
    /// position reads a bank its predecessor writes in the same dispatch),
    /// so it returns none; it measures what the per-position dispatches
    /// cost. Overwrites what `verify_round` would.
    #[doc(hidden)]
    pub fn profile_round_merged(&self, gpu: &Gpu, w: &Weights, slots: &Slots, db: &DecodeBuf, strips: &[Strip]) -> Result<f64, String> {
        self.round(gpu, w, slots, db, strips, true).map(|r| r.1)
    }

    /// Runs a verify round ([`Text::verify_round`]), its DeltaNet bank
    /// dispatches merged into one per layer when `merged` (timing only).
    fn round(&self, gpu: &Gpu, w: &Weights, slots: &Slots, db: &DecodeBuf, strips: &[Strip], merged: bool) -> Result<(RoundLayout, f64), String> {
        let lay = self.round_tables(slots, db, strips)?;
        let (max_len, splits) = Self::round_keys(strips);
        let all = [(0, lay.rows)];
        let groups: &[(usize, usize)] = if merged { &all } else { &lay.groups };
        let cmd = gpu.cmd();
        let e = cmd.encoder();
        let v = StepVariant { banks: Some(groups), ..StepVariant::default() };
        self.decode_step_as(&e, w.buf(), db, slots, lay.rows, max_len, splits, 0, v);
        e.end();
        cmd.commit();
        let g = cmd.wait()?;
        Ok((lay, g))
    }

    /// `(max_len, splits)` of a verify round ([`Text::step_keys`]) over all
    /// its rows: position `j` of a strip has cached `len + j` positions, so
    /// the round's attention is as wide as its longest strip's last row, and
    /// the kernel follows the splits of every strip row. Taken from the
    /// strips' first rows alone, a strip crossing a 256-key boundary would
    /// lose its last split.
    fn round_keys(strips: &[Strip]) -> (usize, usize) {
        Self::step_keys(strips.iter().flat_map(|s| (0..s.inputs.len()).map(move |j| s.len + j)))
    }

    /// Tests: the decode attention of a verify round of `strips` on
    /// `slots`, as [`Text::verify_round`] dispatches it: width in splits
    /// per row, working splits, kernel.
    #[doc(hidden)]
    pub fn round_attn(&self, slots: &Slots, strips: &[Strip]) -> (usize, usize, AttnKernel) {
        let (max_len, splits) = Self::round_keys(strips);
        (self.attn_width(slots, max_len), splits, Self::attn_select(self.attn_kernel, splits))
    }

    /// Checks `strips` and writes a verify round's tables: the row table
    /// (`rp[0]`: slot, KV index, position, input index), the bank table
    /// (`rp[1]`: state index read, state index written) and the inputs
    /// (`tok[1]`).
    fn round_tables(&self, slots: &Slots, db: &DecodeBuf, strips: &[Strip]) -> Result<RoundLayout, String> {
        if strips.is_empty() || strips.iter().any(|s| s.inputs.is_empty()) {
            return Err("a verify round needs strips of at least one input".into());
        }
        let widths: Vec<usize> = strips.iter().map(|s| s.inputs.len()).collect();
        let lay = round_layout(&widths);
        if lay.rows > MAX_ROUND_ROWS {
            return Err(format!("a verify round of {} rows: at most {MAX_ROUND_ROWS}", lay.rows));
        }
        Self::check_fit(db, slots, lay.rows)?;
        for (i, s) in strips.iter().enumerate() {
            let w = s.inputs.len();
            if s.slot >= slots.n || strips[..i].iter().any(|o| o.slot == s.slot) {
                return Err(format!("strip {i}: slot {} is out of range (n {}) or taken", s.slot, slots.n));
            }
            if s.bank > slots.banks || w - 1 > slots.banks {
                return Err(format!("strip {i}: bank {} or width {w} needs more than the {} state banks", s.bank, slots.banks));
            }
            let banked = |s: &Strip| s.inputs.len() > 1 || s.bank > 0;
            if banked(s) && (s.group >= slots.groups || strips[..i].iter().any(|o| banked(o) && o.group == s.group)) {
                return Err(format!("strip {i}: bank group {} is out of range ({} groups) or taken", s.group, slots.groups));
            }
            if s.len.checked_add(w).is_none_or(|end| end > slots.cap) || s.pos.checked_add(i32::try_from(w).unwrap_or(i32::MAX)).is_none() {
                return Err(format!("strip {i}: positions {}..{} exceed the slot capacity {}", s.len, s.len.saturating_add(w), slots.cap));
            }
            for &t in s.inputs {
                self.check_token(t).map_err(|e| format!("strip {i}: input {e}"))?;
            }
        }
        let mut rp = vec![0i32; lay.rows * 4];
        let mut rs = vec![0i32; lay.rows * 4];
        let mut toks = vec![0i32; lay.rows];
        for (s, rows) in strips.iter().zip(&lay.row_of) {
            for (j, &r) in rows.iter().enumerate() {
                let src = if j == 0 { slots.bank(s.slot, s.group, s.bank) } else { slots.bank(s.slot, s.group, j - 1) };
                rp[r * 4..r * 4 + 4].copy_from_slice(&[s.slot as i32, (s.len + j) as i32, s.pos + j as i32, r as i32]);
                rs[r * 4..r * 4 + 4].copy_from_slice(&[src as i32, slots.bank(s.slot, s.group, j) as i32, 0, 0]);
                toks[r] = s.inputs[j];
            }
        }
        sys::write(&db.rp[0], 0, &rp);
        sys::write(&db.rp[1], 0, &rs);
        sys::write(&db.tok[1], 0, &toks);
        Ok(lay)
    }

    /// One plain decode step (the production dispatches) of rows `(slot,
    /// KV index, MRoPE position, input token)`, on each slot's own state;
    /// returns each row's argmax. Each row in its own slot. Tests: the
    /// serial reference a verify round is compared with.
    pub fn teacher_step(&self, gpu: &Gpu, w: &Weights, slots: &Slots, db: &DecodeBuf, rows: &[(usize, usize, i32, i32)]) -> Result<Vec<i32>, String> {
        if rows.is_empty() {
            return Err("teacher_step: no rows".into());
        }
        Self::check_fit(db, slots, rows.len())?;
        check_row_slots(slots.n, slots.cap, rows.iter().map(|r| (r.0, r.1))).map_err(|e| format!("teacher_step: {e}"))?;
        for r in rows {
            self.check_token(r.3)?;
        }
        let rp: Vec<i32> = rows.iter().enumerate().flat_map(|(j, r)| [r.0 as i32, r.1 as i32, r.2, j as i32]).collect();
        let toks: Vec<i32> = rows.iter().map(|r| r.3).collect();
        sys::write(&db.rp[0], 0, &rp);
        sys::write(&db.tok[1], 0, &toks);
        let (max_len, splits) = Self::step_keys(rows.iter().map(|r| r.1));
        let cmd = gpu.cmd();
        let e = cmd.encoder();
        self.decode_step(&e, w.buf(), db, slots, rows.len(), max_len, splits, 0);
        e.end();
        cmd.commit();
        cmd.wait()?;
        Ok(sys::read(&db.tok[0], 0, rows.len()))
    }

    /// Copies whole recurrent states, DeltaNet state and conv window, from
    /// recurrent index `src` to `dst` for each pair ([`Slots::bank`]), as raw
    /// words in one command buffer. Canonicalises selected state banks. No
    /// state may be written twice, or both written and read (the pairs run
    /// in no set order).
    pub fn copy_recurrent(&self, gpu: &Gpu, slots: &Slots, pairs: &[(usize, usize)]) -> Result<f64, String> {
        if pairs.is_empty() {
            return Ok(0.0);
        }
        check_copy_pairs(slots.recurrent(), pairs)?;
        let cmd = gpu.cmd();
        let e = cmd.encoder();
        e.tag("decode.bank_copy");
        self.encode_slot_copy(gpu, &e, &[(&slots.state, SLOT_STATE / 4), (&slots.conv, CONV_STATE / 4)], pairs)?;
        e.end();
        cmd.commit();
        cmd.wait()
    }

    /// Copies KV slot `src` to `dst` whole: K/V cache, DeltaNet state and
    /// conv window (tests: a scratch copy of a page's state).
    pub fn copy_slot(&self, gpu: &Gpu, slots: &Slots, src: usize, dst: usize) -> Result<f64, String> {
        if src >= slots.n || dst >= slots.n || src == dst {
            return Err(format!("slot copy {src} -> {dst} outside {} slots", slots.n));
        }
        let kv4 = N_ATT * KV_HEADS * slots.cap * HEAD_DIM * 2 / 16;
        let cmd = gpu.cmd();
        let e = cmd.encoder();
        let bufs = [(&slots.kc, kv4), (&slots.vc, kv4), (&slots.state, SLOT_STATE / 4), (&slots.conv, CONV_STATE / 4)];
        self.encode_slot_copy(gpu, &e, &bufs, &[(src, dst)])?;
        e.end();
        cmd.commit();
        cmd.wait()
    }

    /// Encodes `slot_copy` of `pairs` over each `(buffer, uint4 per slot)`.
    fn encode_slot_copy(&self, gpu: &Gpu, e: &Enc, bufs: &[(&Buf, usize)], pairs: &[(usize, usize)]) -> Result<(), String> {
        let flat: Vec<i32> = pairs.iter().flat_map(|&(s, d)| [s as i32, d as i32]).collect();
        let table = gpu.try_buffer_from(&flat).ok_or("GPU memory: could not allocate a copy table")?;
        for &(buf, n4) in bufs {
            e.dispatch(&self.p.slot_copy, &[buf.into(), (&table).into()], &OneU32 { v: u(n4) }, (n4.div_ceil(256), pairs.len(), 1), 256);
        }
        Ok(())
    }

    // ----- decode ---------------------------------------------------------

    /// One decode step of `rows` rows (row table `db.rp[par]`) whose longest
    /// cache holds `max_len` positions before the step, `splits` working
    /// attention splits in all ([`Text::step_splits`]).
    #[allow(clippy::too_many_arguments)]
    fn decode_step(&self, e: &Enc, wb: &Buf, db: &DecodeBuf, slots: &Slots, rows: usize, max_len: usize, splits: usize, par: usize) {
        self.decode_step_as(e, wb, db, slots, rows, max_len, splits, par, StepVariant::default());
    }

    /// [`Text::decode_step`] with the extras of `v` (none in plain decode:
    /// the same dispatches and bindings). `max_len` and `splits` describe
    /// every row of the step's row table, strip rows included: the attention
    /// is as wide as the longest row and its kernel follows all rows' splits.
    #[allow(clippy::too_many_arguments)]
    fn decode_step_as(&self, e: &Enc, wb: &Buf, db: &DecodeBuf, slots: &Slots, rows: usize, max_len: usize, splits: usize, par: usize, v: StepVariant) {
        debug_assert!(Self::live_splits(max_len) <= Self::nsplit(slots), "a row's keys exceed its slot");
        let live = self.attn_width(slots, max_len);
        let wa = |off| Arg { buf: wb, off };
        let rp: Arg = (&db.rp[par]).into();
        // The DeltaNet dispatches' row table: the step's own in production.
        let grp: Arg = if v.gdn_table { (&db.rp[1]).into() } else { rp };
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
                    let sp = ScanParams { l: 1, layer: u(*idx), slot_stride: u(SLOT_STATE) };
                    if let Some(groups) = v.banks {
                        // Verify round: one conv and one state dispatch per
                        // strip position, in position order, each on its
                        // block of rows (bindings offset to the block).
                        for &(r0, n) in groups {
                            let tab = at(&db.rp[1], r0 * 16);
                            e.tag("decode.gdn.conv_bank");
                            e.dispatch(
                                &self.p.gdn_conv_bank,
                                &[
                                    at(&db.a, r0 * QKV * 4),
                                    wa(*conv_w),
                                    at(&db.ab, r0 * 32 * 4),
                                    wa(*a_log),
                                    wa(*dt_bias),
                                    at(&db.c, r0 * QKV * 4),
                                    at(&db.gb, r0 * 32 * 4),
                                    (&slots.conv).into(),
                                    tab,
                                ],
                                &cp,
                                (48, n, 1),
                                128,
                            );
                            e.tag("decode.gdn.state_step_bank");
                            e.dispatch(
                                &self.p.gdn_step_bank,
                                &[at(&db.c, r0 * QKV * 4), at(&db.gb, r0 * 32 * 4), at(&db.d, r0 * ZDIM * 4), (&slots.state).into(), tab],
                                &sp,
                                (8, GDN_HEADS, n),
                                64,
                            );
                        }
                    } else {
                        e.tag("decode.gdn.conv");
                        e.dispatch(
                            &self.p.gdn_conv_dec,
                            &[
                                (&db.a).into(),
                                wa(*conv_w),
                                (&db.ab).into(),
                                wa(*a_log),
                                wa(*dt_bias),
                                (&db.c).into(),
                                (&db.gb).into(),
                                (&slots.conv).into(),
                                grp,
                            ],
                            &cp,
                            (48, rows, 1),
                            128,
                        );
                        e.tag("decode.gdn.state_step");
                        e.dispatch(
                            &self.p.gdn_step_dec,
                            &[(&db.c).into(), (&db.gb).into(), (&db.d).into(), (&slots.state).into(), grp],
                            &sp,
                            (8, GDN_HEADS, rows),
                            64,
                        );
                    }
                    // Timing only: one-row dispatch pairs on row `extra_row`.
                    let x = v.extra_row;
                    for _ in 0..v.extra {
                        let xr = at(&db.rp[1], x * 16);
                        e.dispatch(
                            &self.p.gdn_conv_dec,
                            &[
                                at(&db.a, x * QKV * 4),
                                wa(*conv_w),
                                at(&db.ab, x * 32 * 4),
                                wa(*a_log),
                                wa(*dt_bias),
                                at(&db.c, x * QKV * 4),
                                at(&db.gb, x * 32 * 4),
                                (&slots.conv).into(),
                                xr,
                            ],
                            &cp,
                            (48, 1, 1),
                            128,
                        );
                        e.dispatch(
                            &self.p.gdn_step_dec,
                            &[at(&db.c, x * QKV * 4), at(&db.gb, x * 32 * 4), at(&db.d, x * ZDIM * 4), (&slots.state).into(), xr],
                            &sp,
                            (8, GDN_HEADS, 1),
                            64,
                        );
                    }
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
                        self.attn_pso(splits),
                        &[(&db.qd).into(), (&slots.kc).into(), (&slots.vc).into(), rp, (&db.part).into()],
                        &ap,
                        (live, KV_HEADS, rows),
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

    /// Test hook: each decode attention kernel (plain, pipe2, pipe4 and
    /// `Auto`'s choice) at the live dispatch width against the plain kernel
    /// at the capacity width, on random K/V/Q in every attention layer: bit
    /// for bit over every split the combine reads, the combined outputs, and
    /// no write to a split the combine does not read. Steps: 20 lengths
    /// around the 256-key split and group edges; short rows only; a mix of
    /// 255, 256 and 257 keys; and one step at each side of every edge of
    /// `Auto`'s rule (80/81, 129/130, 180/181, 275/276, 300/301 working
    /// splits), where the selected kernel must be the rule's. Every step's
    /// live width is below the 20 reserved splits. `Err` carries the counts.
    #[doc(hidden)]
    pub fn attn_kernels_bitwise_check(&self, gpu: &Gpu) -> Result<String, String> {
        use AttnKernel::{Auto, Pipe2, Pipe4, Plain};
        // Rows may share a slot (attention only reads the cache).
        let (nslots, cap, max_rows) = (6, 5000, 24);
        let slots = Slots::new(gpu, nslots, cap)?;
        let db = self.decode_buf(gpu, max_rows, cap)?;
        let nsplit = Self::nsplit(&slots);
        // Rows of `s` working splits in all, at most 17 per row; lengths
        // vary within each row's last split (full, one key, in between).
        let rows_of = |s: usize| -> Vec<usize> {
            let ks: Vec<usize> = (0..s.div_ceil(17)).map(|j| (s - 17 * j).min(17)).collect();
            ks.iter()
                .enumerate()
                .map(|(j, &k)| match j % 3 {
                    0 => ATTN_CHUNK * k - 1,
                    1 => ATTN_CHUNK * (k - 1),
                    _ => ATTN_CHUNK * (k - 1) + 1 + (j * 37) % 255,
                })
                .collect()
        };
        // (name, row cache lengths, for a rule edge: working splits and the rule's kernel)
        type Step = (String, Vec<usize>, Option<(usize, AttnKernel)>);
        let mut steps: Vec<Step> = vec![
            ("mixed lengths".into(), vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 255, 256, 257, 258, 511, 512, 513, 1000, 2049, 4141, 4142], None),
            ("short rows".into(), vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 511, 512, 513], None),
            ("255/256/257 keys".into(), vec![254, 255, 256, 256, 255, 254, 255], None),
        ];
        for (s, k) in [(80, Pipe4), (81, Pipe2), (129, Pipe2), (130, Plain), (180, Plain), (181, Pipe2), (275, Pipe2), (276, Plain), (300, Plain), (301, Pipe2)]
        {
            steps.push((format!("auto edge S={s}"), rows_of(s), Some((s, k))));
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Finite halves of magnitude 2^-6 .. 2^2, random sign and mantissa.
        let half = |r: u64| -> u16 { (((r >> 20) & 1) as u16) << 15 | ((9 + (r % 8)) as u16) << 10 | ((r >> 32) & 0x3ff) as u16 };
        for buf in [&slots.kc, &slots.vc] {
            let len = sys::len(buf) / 2;
            let v: Vec<u16> = (0..len).map(|_| half(next())).collect();
            sys::write(buf, 0, &v);
        }
        let q: Vec<f32> = (0..max_rows * ATT_HEADS * HEAD_DIM).map(|_| ((next() % 2001) as f32 - 1000.0) / 250.0).collect();
        sys::write(&db.qd, 0, &q);
        let g: Vec<f32> = (0..max_rows * QKV).map(|_| ((next() % 2001) as f32 - 1000.0) / 500.0).collect();
        sys::write(&db.a, 0, &g);
        // All-ones bits (a NaN) mark what no kernel wrote.
        let (poison_part, poison_d) = (vec![u8::MAX; sys::len(&db.part)], vec![u8::MAX; sys::len(&db.d)]);
        let mut report = String::new();
        let mut bad = 0usize;
        for (name, lens, auto) in &steps {
            let n = lens.len();
            let max_len = lens.iter().copied().max().unwrap_or(0);
            let live = Self::live_splits(max_len);
            let s = Self::step_splits(lens.iter().copied());
            if n > max_rows || max_len >= cap || live >= nsplit {
                return Err(format!("{name}: {n} rows, longest {max_len}, live width {live}: not a valid check against {nsplit} reserved splits"));
            }
            let chosen = Self::attn_select(Auto, s);
            let mut line = format!("{name}: {n} rows, live width {live} of {nsplit}, {s} working splits, auto -> {chosen:?}");
            if let Some((want_s, want_k)) = *auto {
                if s != want_s {
                    return Err(format!("{name}: rows give {s} working splits, not {want_s}"));
                }
                if chosen != want_k {
                    bad += 1;
                    line += &format!(" (rule: {want_k:?}: MISMATCH)");
                }
            }
            report += &line;
            report.push('\n');
            let rp: Vec<i32> = lens.iter().enumerate().flat_map(|(j, &l)| [(j % nslots) as i32, l as i32, 0, j as i32]).collect();
            sys::write(&db.rp[0], 0, &rp);
            // Per kernel: split values compared, differing, written past a
            // row's splits, outputs compared, differing; over all layers.
            let mut tally = [[0usize; 5]; 4];
            for layer in 0..N_ATT {
                let ap = DecAttnParams { cap: u(cap), layer: u(layer), chunk: u(ATTN_CHUNK), nsplit: u(nsplit), scale: (HEAD_DIM as f32).powf(-0.5) };
                let run = |pso: &Pso, width: usize| -> Result<(Vec<f32>, Vec<f32>), String> {
                    sys::write(&db.part, 0, &poison_part);
                    sys::write(&db.d, 0, &poison_d);
                    let cmd = gpu.cmd();
                    let e = cmd.encoder();
                    let rpa: Arg = (&db.rp[0]).into();
                    e.dispatch(pso, &[(&db.qd).into(), (&slots.kc).into(), (&slots.vc).into(), rpa, (&db.part).into()], &ap, (width, KV_HEADS, n), 128);
                    e.dispatch(&self.p.attn_dec_combine, &[(&db.part).into(), (&db.a).into(), rpa, (&db.d).into()], &ap, (ATT_HEADS, n, 1), 256);
                    e.end();
                    cmd.commit();
                    cmd.wait()?;
                    Ok((sys::read(&db.part, 0, n * ATT_HEADS * nsplit * 258), sys::read(&db.d, 0, n * ZDIM)))
                };
                // Splits written past each row's own (`ceil((len + 1) / 256)`).
                let stray = |p: &[f32]| -> usize {
                    let mut c = 0;
                    for (row, &len) in lens.iter().enumerate() {
                        for h in 0..ATT_HEADS {
                            let off = (row * ATT_HEADS + h) * nsplit * 258;
                            c += p[off + Self::live_splits(len) * 258..off + nsplit * 258].iter().filter(|x| x.to_bits() != u32::MAX).count();
                        }
                    }
                    c
                };
                let (pr, or) = run(&self.p.attn_dec, nsplit)?;
                let rstray = stray(&pr);
                if rstray > 0 {
                    bad += rstray;
                    report += &format!("  layer {layer} reference: {rstray} values written past a row's splits\n");
                }
                for (t, kernel) in tally.iter_mut().zip([Plain, Pipe2, Pipe4, Auto]) {
                    let (pn, on) = run(self.attn_kernel_pso(Self::attn_select(kernel, s)), live)?;
                    for (row, &len) in lens.iter().enumerate() {
                        let ns = Self::live_splits(len);
                        for h in 0..ATT_HEADS {
                            let off = (row * ATT_HEADS + h) * nsplit * 258;
                            let (a, b) = (&pn[off..off + ns * 258], &pr[off..off + ns * 258]);
                            t[0] += a.len();
                            t[1] += a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                        }
                    }
                    t[2] += stray(&pn);
                    t[3] += on.len();
                    t[4] += on.iter().zip(&or).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                }
            }
            for (t, kname) in tally.iter().zip(["plain", "pipe2", "pipe4", "auto"]) {
                bad += t[1] + t[2] + t[4];
                report += &format!("  {kname}: {} split values ({} differ, {} stray), {} outputs ({} differ)\n", t[0], t[1], t[2], t[3], t[4]);
            }
        }
        report += &format!("total mismatches {bad}\n");
        if bad == 0 { Ok(report) } else { Err(report) }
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
    /// State bank holding the row's recurrent state (verify rounds); 0 when
    /// added (prefill writes the slot's own state) and after canonicalising.
    bank: usize,
    /// The row's group of state banks while it decodes in verify rounds;
    /// `None` when added and after canonicalising.
    group: Option<usize>,
    /// Where its proposals come from (verify rounds).
    proposer: Proposer,
}

/// Where a row's proposals come from in verify rounds.
pub enum Proposer {
    /// None: every round of the row is one row.
    None,
    /// Replayed from a drafts file ([`crate::spec`]).
    Replay(Arc<Drafts>),
    /// Drafted while it decodes from its hint and its own output
    /// ([`lookup_draft::live`]).
    Live(Box<LivePage>),
}

impl Row {
    /// Ended on a stop token or reached its token limit.
    fn finished(&self) -> bool {
        self.out.last().is_some_and(|t| STOP.contains(t)) || self.out.len() >= self.init.max_tokens
    }
}

/// After row `r`'s drafter panicked: the drafter and the tokenizer cache it
/// shares with the other rows (either may be half-updated) are dropped, not
/// reused; the row decodes on without proposals (rounds of one row for it,
/// the same tokens) and the other rows' drafters start a new cache.
fn drop_drafter(r: &mut Row, cache: &mut Cache, st: &mut DecodeStats) {
    r.proposer = Proposer::None;
    *cache = Cache::new();
    st.dropped += 1;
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
///
/// Speculative verify rounds ([`Decoder::set_spec`], [`Decoder::set_live`]):
/// proposals replayed from each row's [`Drafts`] ([`Decoder::add_drafted`])
/// or drafted while the row decodes ([`Decoder::add_live`]). Each round is
/// one synchronous command buffer ([`Text::verify_round`]): every row feeds
/// its last token plus up to `k` proposals for its next tokens; it keeps the
/// longest prefix of proposals equal to the model's own greedy choices plus
/// the one verified token after it, folded one at a time through the same
/// token check, stop and limit test and runaway guard as a plain step, so
/// its tokens, stop and guard index are those of plain decode, whatever was
/// proposed. Its state is then the bank of the last input it consumed; a
/// row's state is copied back to its own slot ("canonicalised") before plain
/// steps and before its slot is handed back. While more rows are live than
/// rounds take ([`Decoder::set_live`]'s `max_pages`, else
/// [`MAX_ROUND_ROWS`]), the decoder runs plain steps, two deep as above,
/// until enough of them finish; a run that starts with more rows than that
/// (rows join between runs) goes back to plain steps. A live drafter that
/// panics in `propose` or `commit` is dropped with the tokenizer cache
/// (either may be half-updated): its row decodes on without proposals, the
/// same tokens ([`DecodeStats::dropped`]).
pub struct Decoder<'a> {
    text: &'a Text,
    gpu: &'a Gpu,
    w: &'a Weights,
    slots: &'a Slots,
    db: &'a DecodeBuf,
    rows: Vec<Row>,
    /// Verify rounds with up to this many proposals per row (0: plain decode).
    spec: usize,
    /// Most live rows that decode in verify rounds.
    spec_pages: usize,
    /// The tokenizer of live proposals ([`Decoder::set_live`]) and its cache.
    bpe: Option<Arc<Bpe>>,
    cache: Cache,
    pub stats: DecodeStats,
}

impl<'a> Decoder<'a> {
    pub fn new(text: &'a Text, gpu: &'a Gpu, w: &'a Weights, slots: &'a Slots, db: &'a DecodeBuf) -> Decoder<'a> {
        Decoder {
            text,
            gpu,
            w,
            slots,
            db,
            rows: Vec::new(),
            spec: 0,
            spec_pages: MAX_ROUND_ROWS,
            bpe: None,
            cache: Cache::new(),
            stats: DecodeStats::default(),
        }
    }

    /// Developer option: decode in verify rounds feeding each row up to `k`
    /// replayed proposals (0: plain decode, the default; at most
    /// [`crate::spec::MAX_K`]). The slots need at least `k` state banks; a
    /// round never holds more rows than the decode buffers or
    /// [`MAX_ROUND_ROWS`] (proposals are cut to fit). While more than
    /// [`MAX_ROUND_ROWS`] rows are live, the decoder runs plain steps.
    pub fn set_spec(&mut self, k: usize) -> Result<(), String> {
        if k > 0 {
            crate::spec::check_k(k)?;
        }
        if k > self.slots.banks {
            return Err(format!("verify rounds of {k} proposals need {k} state banks per slot ({} allocated)", self.slots.banks));
        }
        let pages = MAX_ROUND_ROWS.min(self.slots.n);
        if k > 0 && self.slots.groups < pages {
            return Err(format!("verify rounds of up to {pages} pages need {pages} groups of state banks ({} allocated)", self.slots.groups));
        }
        self.spec = k;
        self.spec_pages = MAX_ROUND_ROWS;
        Ok(())
    }

    /// Verify rounds with up to `k` proposals per row drafted while it
    /// decodes ([`Decoder::add_live`], tokenizer `bpe`), while at most
    /// `max_pages` rows are live (1 to [`MAX_ROUND_ROWS`]); plain steps while
    /// more are. The slots need `k` state banks in `min(max_pages, slots)`
    /// groups.
    pub fn set_live(&mut self, k: usize, max_pages: usize, bpe: Arc<Bpe>) -> Result<(), String> {
        crate::spec::check_k(k)?;
        if !(1..=MAX_ROUND_ROWS).contains(&max_pages) {
            return Err(format!("verify rounds of 1 to {MAX_ROUND_ROWS} pages, not {max_pages}"));
        }
        let groups = max_pages.min(self.slots.n);
        if k > self.slots.banks || self.slots.groups < groups {
            return Err(format!(
                "verify rounds of {k} proposals for {groups} pages need {groups} groups of {k} state banks ({} of {} allocated)",
                self.slots.groups, self.slots.banks
            ));
        }
        self.spec = k;
        self.spec_pages = max_pages;
        self.bpe = Some(bpe);
        Ok(())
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
        self.add_drafted(id, row, None)
    }

    /// [`Decoder::add`] with proposals to replay in verify rounds
    /// ([`Decoder::set_spec`]; ignored in plain decode).
    pub fn add_drafted(&mut self, id: usize, row: RowInit, drafts: Option<Arc<Drafts>>) -> Result<(), String> {
        self.add_with(id, row, drafts.map_or(Proposer::None, Proposer::Replay))
    }

    /// [`Decoder::add`] with proposals drafted while the row decodes, from
    /// `hint` (the page's text from another reader; `None`: none) and its
    /// own output ([`Decoder::set_live`] first; ignored in plain decode).
    pub fn add_live(&mut self, id: usize, row: RowInit, hint: Option<Arc<Hint>>) -> Result<(), String> {
        if self.bpe.is_none() {
            return Err("live proposals without a tokenizer (Decoder::set_live)".into());
        }
        self.add_with(id, row, Proposer::Live(Box::new(LivePage::new(hint))))
    }

    fn add_with(&mut self, id: usize, row: RowInit, proposer: Proposer) -> Result<(), String> {
        let (n, cap) = (self.slots.n, self.slots.cap);
        if row.slot >= n || row.len + row.max_tokens + 1 > cap || self.rows.iter().any(|r| r.init.slot == row.slot) {
            return Err(format!("row {row:?} does not fit slots (n {n}, cap {cap}, or its slot is taken)"));
        }
        self.text.check_token(row.first).map_err(|e| format!("prefill token: {e}"))?;
        let guard = (row.repeat_span > 0).then(|| Guard::new(MAX_PERIOD, row.repeat_span));
        self.rows.push(Row { id, init: row, out: vec![row.first], fed: 0, guard, done: false, bank: 0, group: None, proposer });
        Ok(())
    }

    /// Decodes until at least `want` rows have finished (rows already
    /// finished when added count) or none is left, and returns the finished
    /// rows' ids and tokens (prefill token first, stop token last if
    /// reached), in the order they were added. On `Err` every row is dropped
    /// and the state of their slots is unusable.
    pub fn run(&mut self, want: usize) -> Result<Vec<(usize, Vec<i32>)>, String> {
        let r = if self.spec > 0 { self.round_until(want) } else { self.canonicalize(|_| true).and_then(|()| self.step_until(want, 0)) };
        // Finished rows hand their slots back with their state in the slot.
        let r = r.and_then(|()| self.canonicalize(|r| r.done));
        if r.is_err() {
            self.rows.clear();
        }
        r?;
        let (fin, keep): (Vec<Row>, Vec<Row>) = std::mem::take(&mut self.rows).into_iter().partition(|r| r.done);
        self.rows = keep;
        Ok(fin.into_iter().map(|r| (r.id, r.out)).collect())
    }

    /// Copies the selected state bank of each row `which` picks, if not its
    /// own state, back to its slot (one command buffer; none if no row
    /// needs it), and frees those rows' groups of state banks.
    fn canonicalize(&mut self, which: impl Fn(&Row) -> bool) -> Result<(), String> {
        let slots = self.slots;
        let pairs: Vec<(usize, usize)> = self
            .rows
            .iter()
            .filter(|r| r.bank != 0 && which(r))
            .map(|r| (slots.bank(r.init.slot, r.group.expect("a row in a bank has a group"), r.bank), r.init.slot))
            .collect();
        if !pairs.is_empty() {
            let t0 = std::time::Instant::now();
            let g = self.text.copy_recurrent(self.gpu, slots, &pairs)?;
            self.stats.copy_s += g;
            self.stats.gpu_s += g;
            self.stats.wall_s += t0.elapsed().as_secs_f64();
        }
        for r in self.rows.iter_mut().filter(|r| which(r)) {
            r.bank = 0;
            r.group = None;
        }
        Ok(())
    }

    /// The round loop of [`Decoder::run`] in verify-round mode: marks
    /// finished rows `done`. While more rows are live than rounds take
    /// (`spec_pages`), plain steps on canonical state; rows only leave
    /// within a run, so verify rounds follow once enough finish.
    fn round_until(&mut self, want: usize) -> Result<(), String> {
        for r in &mut self.rows {
            r.done = r.done || r.finished();
        }
        if self.rows.iter().filter(|r| !r.done).count() > self.spec_pages {
            self.canonicalize(|r| !r.done)?;
            self.step_until(want, self.spec_pages)?;
        }
        let t0 = std::time::Instant::now();
        let r = self.rounds(want);
        self.stats.wall_s += t0.elapsed().as_secs_f64();
        r
    }

    fn rounds(&mut self, want: usize) -> Result<(), String> {
        let (text, gpu, w, slots, db, k, spec_pages) = (self.text, self.gpu, self.w, self.slots, self.db, self.spec, self.spec_pages);
        let rows = &mut self.rows;
        let st = &mut self.stats;
        let (bpe, cache) = (self.bpe.as_deref(), &mut self.cache);
        for r in rows.iter_mut() {
            r.done = r.done || r.finished();
        }
        let mut nfin = rows.iter().filter(|r| r.done).count();
        loop {
            let cur: Vec<usize> = (0..rows.len()).filter(|&i| !rows[i].done).collect();
            // Done, or plain steps ended on `want` with more rows live than
            // rounds take (the next run goes on from there).
            if cur.is_empty() || nfin >= want || cur.len() > spec_pages {
                return Ok(());
            }
            // A group of state banks for every live row: at most `spec_pages`
            // are live, and the slots hold that many groups.
            if cur.iter().any(|&i| rows[i].group.is_none()) {
                let mut taken = vec![false; slots.groups];
                for g in rows.iter().filter_map(|r| r.group) {
                    taken[g] = true;
                }
                for &i in &cur {
                    if rows[i].group.is_none() {
                        let g = taken.iter().position(|t| !t).ok_or("no free group of state banks for a verify round")?;
                        taken[g] = true;
                        rows[i].group = Some(g);
                    }
                }
            }
            // Each row's strip: its last token, then its proposal for its
            // next output position, cut to k, to the tokens it may still
            // emit (a row that has not finished has fewer than max_tokens),
            // and before any id outside the vocabulary.
            let mut inputs: Vec<Vec<i32>> = Vec::with_capacity(cur.len());
            for &i in &cur {
                let r = &mut rows[i];
                let room = r.init.max_tokens - r.out.len() - 1;
                let mut v = Vec::with_capacity(k + 1);
                v.push(*r.out.last().expect("a row has its prefill token"));
                let valid = |&&t: &&i32| text.check_token(t).is_ok();
                let mut dropped = false;
                match &mut r.proposer {
                    Proposer::None => {}
                    Proposer::Replay(d) => v.extend(d.at(r.out.len()).iter().take(k.min(room)).take_while(valid)),
                    Proposer::Live(p) => {
                        let bpe = bpe.ok_or("live proposals without a tokenizer")?;
                        // A drafter that panics only loses its page's
                        // proposals (`drop_drafter`); the page goes on in
                        // rounds of one row, with the same tokens.
                        let (id, out) = (r.id, &r.out);
                        let drafted = catch_unwind(AssertUnwindSafe(|| {
                            Faults::drafter(fault::get().propose, id, out.len());
                            p.propose(bpe, cache, out, k).iter().map_while(|&t| i32::try_from(t).ok()).collect::<Vec<i32>>()
                        }));
                        match drafted {
                            Ok(ids) => v.extend(ids.iter().take(k.min(room)).take_while(valid)),
                            Err(_) => dropped = true,
                        }
                    }
                }
                if dropped {
                    drop_drafter(r, cache, st);
                }
                inputs.push(v);
            }
            // All strips in one round (the decode rows, at most
            // MAX_ROUND_ROWS): shorten the widest (the last of equals) until
            // they fit. Every live row fits one row (round_until).
            let fit = db.rows.min(MAX_ROUND_ROWS);
            let mut total: usize = inputs.iter().map(Vec::len).sum();
            while total > fit {
                let i = (0..inputs.len()).max_by_key(|&i| inputs[i].len()).expect("rows");
                if inputs[i].len() == 1 {
                    break;
                }
                inputs[i].pop();
                total -= 1;
            }
            let strips: Vec<Strip> = cur
                .iter()
                .zip(&inputs)
                .map(|(&i, inp)| {
                    let r = &rows[i];
                    let group = r.group.expect("a live row has a group");
                    Strip { slot: r.init.slot, len: r.init.len + r.fed, pos: r.init.pos + r.fed as i32, group, bank: r.bank, inputs: inp }
                })
                .collect();
            let (ys, g) = text.verify_round(gpu, w, slots, db, &strips)?;
            st.steps += 1;
            st.row_steps += total;
            st.gpu_s += g;
            st.round_rows[total] += 1;
            // Fold each row's verified ids in order, one at a time, exactly
            // as plain steps would: position j's output counts only if the
            // input it was fed (proposal j) equals the output before it.
            for ((&i, inp), y) in cur.iter().zip(&inputs).zip(&ys) {
                let r = &mut rows[i];
                let mut used = 0;
                for (j, &t) in y.iter().enumerate() {
                    text.check_token(t).map_err(|e| format!("row {}: {e}", r.id))?;
                    r.out.push(t);
                    used = j + 1;
                    r.done = r.finished() || r.guard.as_mut().is_some_and(|g| g.push(&r.out));
                    if r.done || inp.get(j + 1) != Some(&t) {
                        break;
                    }
                }
                // Inputs 0..used were on the greedy path: the state after the last is in bank used - 1.
                r.fed += used;
                r.bank = used - 1;
                nfin += usize::from(r.done);
                if let (Proposer::Live(p), Some(bpe)) = (&mut r.proposer, bpe) {
                    let (id, len) = (r.id, r.out.len());
                    let committed = catch_unwind(AssertUnwindSafe(|| {
                        Faults::drafter(fault::get().commit, id, len);
                        p.commit(bpe, inp.len() - 1, used - 1);
                    }));
                    if committed.is_err() {
                        drop_drafter(r, cache, st);
                    }
                }
                st.drafted += inp.len() - 1;
                st.accepted += used - 1;
                st.round_tokens[if used < 8 { used } else { 0 }] += 1;
            }
        }
    }

    /// The step loop of [`Decoder::run`]: marks finished rows `done`. Commits
    /// no step once `floor` or fewer rows are live (0: none live); every
    /// committed step is read back before it returns.
    fn step_until(&mut self, want: usize, floor: usize) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        let (text, gpu, slots, db) = (self.text, self.gpu, self.slots, self.db);
        let wb = self.w.buf();
        let rows = &mut self.rows;
        let st = &mut self.stats;
        for r in rows.iter_mut() {
            r.done = r.done || r.finished();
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
        // Timing only (`Text::one_deep_decode`): wait for each step before the next.
        let one_deep = text.one_deep_decode;
        loop {
            let mut this: Option<(Cmd, Vec<usize>, usize)> = None;
            if cur.len() > floor && nfin < want {
                let par = step % 2;
                let mut rp = Vec::with_capacity(cur.len() * 4);
                let (mut max_len, mut splits) = (0, 0);
                for (j, &i) in cur.iter().enumerate() {
                    let src = if step == 0 { j } else { prev_list.iter().position(|&x| x == i).expect("row in previous step") };
                    let r = &mut rows[i];
                    let k = r.fed;
                    rp.extend_from_slice(&[r.init.slot as i32, (r.init.len + k) as i32, r.init.pos + k as i32, src as i32]);
                    max_len = max_len.max(r.init.len + k);
                    splits += Text::live_splits(r.init.len + k);
                    r.fed += 1;
                }
                sys::write(&db.rp[par], 0, &rp);
                let cmd = gpu.cmd();
                let e = cmd.encoder();
                text.decode_step(&e, wb, db, slots, cur.len(), max_len, splits, par);
                e.end();
                cmd.commit();
                st.steps += 1;
                st.row_steps += cur.len();
                this = Some((cmd, cur.clone(), par));
                step += 1;
            }
            // One deep: the step just committed is read back now, not next time.
            let mut waited: Option<Vec<usize>> = None;
            if one_deep && let Some((cmd, list, par)) = this.take() {
                waited = Some(list.clone());
                inflight = Some((cmd, list, par));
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
            match (this, waited) {
                (Some((cmd, list, par)), _) => {
                    prev_list = list.clone();
                    cur = list.iter().copied().filter(|&i| !rows[i].done).collect();
                    inflight = Some((cmd, list, par));
                }
                (None, Some(list)) => {
                    cur = list.iter().copied().filter(|&i| !rows[i].done).collect();
                    prev_list = list;
                }
                (None, None) => break,
            }
        }
        st.wall_s += t0.elapsed().as_secs_f64();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_rows_are_position_major_widest_first() {
        // Strips of widths 2, 4, 1, 4: order by width (ties in input order) is 1, 3, 0, 2.
        let lay = round_layout(&[2, 4, 1, 4]);
        assert_eq!(lay.rows, 11);
        assert_eq!(lay.groups, vec![(0, 4), (4, 3), (7, 2), (9, 2)]);
        assert_eq!(lay.row_of, vec![vec![2, 6], vec![0, 4, 7, 9], vec![3], vec![1, 5, 8, 10]]);
        // Every row once.
        let mut all: Vec<usize> = lay.row_of.concat();
        all.sort_unstable();
        assert_eq!(all, (0..11).collect::<Vec<_>>());
        let one = round_layout(&[1, 1]);
        assert_eq!((one.rows, one.groups, one.row_of), (2, vec![(0, 2)], vec![vec![0], vec![1]]));
    }

    #[test]
    fn state_banks_are_bounded_and_counted_without_overflow() {
        let max = crate::spec::MAX_K;
        assert_eq!(Slots::recurrent_states(16, 0, 16), Ok(16));
        assert_eq!(Slots::recurrent_states(16, max, 16), Ok(16 * (max + 1)));
        // Groups for 4 pages: 4 x 3 banks past the 16 slots.
        assert_eq!(Slots::recurrent_states(16, 3, 4), Ok(16 + 12));
        for banks in [max + 1, 1 << 40, usize::MAX] {
            assert!(Slots::recurrent_states(1, banks, 1).is_err(), "banks {banks}");
        }
        // More groups than slots.
        assert!(Slots::recurrent_states(2, 1, 3).is_err());
        assert!(Slots::recurrent_states(usize::MAX, 1, usize::MAX).is_err());
    }

    #[test]
    fn decode_rows_need_their_own_slots() {
        assert!(check_row_slots(4, 100, [(0, 10), (3, 99)].into_iter()).is_ok());
        // Two rows of one slot (each would write its recurrent state).
        assert!(check_row_slots(4, 100, [(1, 10), (1, 11)].into_iter()).is_err());
        assert!(check_row_slots(4, 100, [(4, 10)].into_iter()).is_err());
        assert!(check_row_slots(4, 100, [(0, 100)].into_iter()).is_err());
    }

    #[test]
    fn recurrent_copies_never_collide() {
        assert!(check_copy_pairs(10, &[(5, 0), (6, 1), (9, 2)]).is_ok());
        assert!(check_copy_pairs(10, &[(5, 5)]).is_err());
        assert!(check_copy_pairs(10, &[(10, 0)]).is_err());
        assert!(check_copy_pairs(10, &[(0, 10)]).is_err());
        // One destination twice.
        assert!(check_copy_pairs(10, &[(5, 0), (6, 0)]).is_err());
        // A destination another pair reads: the order would decide the value.
        assert!(check_copy_pairs(10, &[(1, 0), (2, 1)]).is_err());
        assert!(check_copy_pairs(10, &[(2, 1), (1, 0)]).is_err());
        // One source to two destinations is fine.
        assert!(check_copy_pairs(10, &[(5, 0), (5, 1)]).is_ok());
    }

    #[test]
    fn profile_tables_are_checked() {
        let check = |rows: &[[i32; 4]], gdn: Option<&[[i32; 4]]>, extra: usize| check_profile_tables(4, 100, 8, &ProfileStep { rows, gdn, extra });
        // Independent rows on their own slots.
        assert!(check(&[[0, 10, 10, 0], [1, 10, 10, 1]], None, 0).is_ok());
        // A strip of one slot with a DeltaNet table of scratch slots, plus the extra entry.
        let strip = [[0, 10, 10, 0], [0, 11, 11, 1]];
        assert!(check(&strip, Some(&[[1, 10, 10, 0], [2, 11, 11, 1]]), 0).is_ok());
        assert!(check(&strip, Some(&[[1, 10, 10, 0], [2, 11, 11, 1], [3, 10, 10, 2]]), 1).is_ok());
        // Rows sharing a slot without a DeltaNet table: one recurrent state twice.
        assert!(check(&strip, None, 0).is_err());
        // A DeltaNet table naming one slot twice.
        assert!(check(&strip, Some(&[[1, 10, 10, 0], [1, 11, 11, 1]]), 0).is_err());
        assert!(check(&strip, Some(&[[1, 10, 10, 0], [2, 11, 11, 1], [2, 10, 10, 2]]), 1).is_err());
        // One KV position written by two rows.
        assert!(check(&[[0, 10, 10, 0], [0, 10, 11, 1]], Some(&[[1, 10, 10, 0], [2, 10, 11, 1]]), 0).is_err());
        // Outside the slots, a token past the step, no rows, a short table, extra without a table.
        assert!(check(&[[4, 10, 10, 0]], None, 0).is_err());
        assert!(check(&[[0, 100, 10, 0]], None, 0).is_err());
        assert!(check(&[[0, -1, 10, 0]], None, 0).is_err());
        assert!(check(&[[0, 10, 10, 1]], None, 0).is_err());
        assert!(check(&[], None, 0).is_err());
        assert!(check(&strip, Some(&[[1, 10, 10, 0]]), 0).is_err());
        assert!(check(&[[0, 10, 10, 0]], None, 1).is_err());
    }
}
