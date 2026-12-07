//! Vision encoder (Qwen3-VL ViT, 12 blocks) and the visual-token embedding
//! path on Metal, batched over pages of one grid size.
//!
//! Per block: LN1 -> qkv GEMM -> 2D RoPE + head split -> bidirectional
//! flash attention per page -> proj GEMM (+residual) -> LN2 -> fc1 GEMM +
//! gelu_tanh -> fc2 GEMM (+residual). Merger: LN -> view 4 patches as one
//! 3072-wide row -> fc1 + gelu(erf) -> fc2 -> 1024-wide LLM embedding.

use crate::config::Config;
use crate::preprocess::{self, Grid, PATCH_DIM};
use crate::sys::{self, Arg, Buf, Enc, Gpu, Pso};
use crate::weights::{DType, Weights};

const D: usize = 768;
const HEADS: usize = 12;
const HEAD_DIM: usize = 64;
const MLP: usize = 3072;
const OUT: usize = 1024;
const MERGED: usize = 4 * D;

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmParams {
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldc: u32,
    res_rows: u32,
    act: u32,
    has_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    d: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RopeParams {
    n: u32,
    h: u32,
    rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnParams {
    n: u32,
    h: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedParams {
    l: u32,
    d: u32,
    img_start: u32,
    n_img: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Act {
    None = 0,
    GeluTanh = 1,
    GeluErf = 2,
}

struct Block {
    norm1_w: usize,
    norm1_b: usize,
    qkv_w: usize,
    qkv_b: usize,
    proj_w: usize,
    proj_b: usize,
    norm2_w: usize,
    norm2_b: usize,
    fc1_w: usize,
    fc1_b: usize,
    fc2_w: usize,
    fc2_b: usize,
}

/// Arithmetic of the ViT matrix products. Accumulation is f32 in both;
/// `Mixed` stages GEMM operands as f16 in threadgroup memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F32,
    Mixed,
}

struct Pipelines {
    gemm_bf16: Pso,
    gemm_h_bf16: Pso,
    gemm_f32: Pso,
    layernorm: Pso,
    rope_split: Pso,
    rope_split_h: Pso,
    attention: Pso,
    attention_h: Pso,
    embed: Pso,
}

/// Queries per attention threadgroup (`BQ` = 32 * `QF` in `vit_attention`):
/// `vit_attention_f32` uses QF = 1, `vit_attention_f16` QF = 2.
const ATTN_BQ_F32: usize = 32;
const ATTN_BQ_F16: usize = 64;

/// Static vision weights: byte offsets into the mmapped file plus the
/// folded patch-embedding matrix.
pub struct Vision {
    patch_w: Buf,
    patch_b: Buf,
    blocks: Vec<Block>,
    merger_norm_w: usize,
    merger_norm_b: usize,
    merger_fc1_w: usize,
    merger_fc1_b: usize,
    merger_fc2_w: usize,
    merger_fc2_b: usize,
    pos_table: Vec<f32>,
    pos_side: usize,
    embed_q: usize,
    embed_s: usize,
    embed_b: usize,
    vocab: usize,
    hidden: usize,
    pub precision: Precision,
    p: Pipelines,
}

/// Scratch for up to `cap_pages` pages of one `grid`, of which the next
/// encode runs `pages` ([`VisionBatch::set_pages`]). Every kernel's extent
/// and every offset (including the Q/K/V split of `big`) follow `pages`,
/// never the capacity, and the GEMMs load rows past their M as zero, so a
/// batch larger than the chunk gives the same results.
pub struct VisionBatch {
    pub grid: Grid,
    pages: usize,
    cap_pages: usize,
    pos: Buf,
    rope: Buf,
    pixels: Buf,
    x: Buf,
    ln: Buf,
    qkv: Buf,
    big: Buf,
    pub out: Buf,
}

impl VisionBatch {
    /// Pages the next encode runs.
    pub fn pages(&self) -> usize {
        self.pages
    }

    /// Runs the next encode on `n` pages (1 ..= the allocated capacity).
    pub fn set_pages(&mut self, n: usize) {
        assert!((1..=self.cap_pages).contains(&n), "{n} pages vs vision batch capacity {}", self.cap_pages);
        self.pages = n;
    }
}

/// GPU seconds per phase of one `encode` call.
#[derive(Debug, Default, Clone, Copy)]
pub struct VisionTimes {
    pub patch_embed: f64,
    pub blocks: f64,
    pub merger: f64,
}

/// Intermediate activations captured for parity tests.
#[derive(Default)]
pub struct Capture {
    pub patch_embed: Vec<f32>,
    pub block0: Vec<f32>,
    pub blocks_out: Vec<f32>,
}

fn u(x: usize) -> u32 {
    u32::try_from(x).expect("dimension exceeds u32")
}

/// The GEMM kernels read bf16 weight matrices four elements (8 bytes) at a
/// time, so a mapped matrix must start on an 8-byte boundary. The safetensors
/// loader only guarantees 4, so this is checked at model load.
fn check_gemm_align(name: &str, off: usize) -> Result<usize, String> {
    if off.is_multiple_of(8) { Ok(off) } else { Err(format!("{name}: offset {off} not 8-byte aligned (vision GEMM kernels read weights 8 bytes at a time)")) }
}

/// `Weights::expect` for a bf16 matrix read by a GEMM kernel, plus the 8-byte alignment check.
fn gemm_weight(w: &Weights, name: &str, shape: &[usize]) -> Result<usize, String> {
    check_gemm_align(name, w.expect(name, DType::BF16, shape)?)
}

impl Vision {
    pub fn new(gpu: &Gpu, w: &Weights, cfg: &Config) -> Result<Vision, String> {
        let v = &cfg.vision_config;
        let pe = "vision_tower.patch_embed.proj.weight";
        w.expect(pe, DType::BF16, &[D, 2, 16, 16, 3])?;
        // Fold the two identical temporal frames: W'[o][c][y][x] = W[o][0][y][x][c] + W[o][1][y][x][c].
        let raw = w.f32_of_bf16(pe)?;
        let mut folded = vec![0f32; D * PATCH_DIM];
        for o in 0..D {
            for t in 0..2 {
                for y in 0..16 {
                    for x in 0..16 {
                        for c in 0..3 {
                            let src = (((o * 2 + t) * 16 + y) * 16 + x) * 3 + c;
                            folded[o * PATCH_DIM + c * 256 + y * 16 + x] += raw[src];
                        }
                    }
                }
            }
        }
        let patch_w = gpu.buffer_from(&folded);
        let patch_b = gpu.buffer_from(&w.f32_of_bf16("vision_tower.patch_embed.proj.bias")?);
        let mut blocks = Vec::with_capacity(v.depth);
        for i in 0..v.depth {
            let n = |s: &str| format!("vision_tower.blocks.{i}.{s}");
            blocks.push(Block {
                norm1_w: w.expect(&n("norm1.weight"), DType::BF16, &[D])?,
                norm1_b: w.expect(&n("norm1.bias"), DType::BF16, &[D])?,
                qkv_w: gemm_weight(w, &n("attn.qkv.weight"), &[3 * D, D])?,
                qkv_b: w.expect(&n("attn.qkv.bias"), DType::BF16, &[3 * D])?,
                proj_w: gemm_weight(w, &n("attn.proj.weight"), &[D, D])?,
                proj_b: w.expect(&n("attn.proj.bias"), DType::BF16, &[D])?,
                norm2_w: w.expect(&n("norm2.weight"), DType::BF16, &[D])?,
                norm2_b: w.expect(&n("norm2.bias"), DType::BF16, &[D])?,
                fc1_w: gemm_weight(w, &n("mlp.linear_fc1.weight"), &[MLP, D])?,
                fc1_b: w.expect(&n("mlp.linear_fc1.bias"), DType::BF16, &[MLP])?,
                fc2_w: gemm_weight(w, &n("mlp.linear_fc2.weight"), &[D, MLP])?,
                fc2_b: w.expect(&n("mlp.linear_fc2.bias"), DType::BF16, &[D])?,
            });
        }
        let m = |s: &str| format!("vision_tower.merger.{s}");
        let pos_side = (v.num_position_embeddings as f64).sqrt() as usize;
        let t = &cfg.text_config;
        let groups = t.hidden_size / 64;
        Ok(Vision {
            patch_w,
            patch_b,
            blocks,
            merger_norm_w: w.expect(&m("norm.weight"), DType::BF16, &[D])?,
            merger_norm_b: w.expect(&m("norm.bias"), DType::BF16, &[D])?,
            merger_fc1_w: gemm_weight(w, &m("linear_fc1.weight"), &[MERGED, MERGED])?,
            merger_fc1_b: w.expect(&m("linear_fc1.bias"), DType::BF16, &[MERGED])?,
            merger_fc2_w: gemm_weight(w, &m("linear_fc2.weight"), &[OUT, MERGED])?,
            merger_fc2_b: w.expect(&m("linear_fc2.bias"), DType::BF16, &[OUT])?,
            pos_table: w.f32_of_bf16("vision_tower.pos_embed.weight")?,
            pos_side,
            embed_q: w.expect("language_model.model.embed_tokens.weight", DType::U32, &[t.vocab_size, t.hidden_size / 4])?,
            embed_s: w.expect("language_model.model.embed_tokens.scales", DType::BF16, &[t.vocab_size, groups])?,
            embed_b: w.expect("language_model.model.embed_tokens.biases", DType::BF16, &[t.vocab_size, groups])?,
            vocab: t.vocab_size,
            hidden: t.hidden_size,
            precision: Precision::Mixed,
            p: Pipelines {
                gemm_bf16: gpu.pso("gemm_bf16"),
                gemm_h_bf16: gpu.pso("gemm_h_bf16"),
                gemm_f32: gpu.pso("gemm_f32"),
                layernorm: gpu.pso("layernorm"),
                rope_split: gpu.pso("vit_rope_split_f32"),
                rope_split_h: gpu.pso("vit_rope_split_f16"),
                attention: gpu.pso("vit_attention_f32"),
                attention_h: gpu.pso("vit_attention_f16"),
                embed: gpu.pso("embed_tokens"),
            },
        })
    }

    /// Allocates buffers for up to `pages` pages of `grid`.
    pub fn batch(&self, gpu: &Gpu, grid: Grid, pages: usize) -> Result<VisionBatch, String> {
        let n = grid.patches();
        let rows = pages * n;
        let f = std::mem::size_of::<f32>();
        let oom = |what: &str| format!("GPU memory: could not allocate the vision {what} for {pages} page(s) of {}x{} patches", grid.height, grid.width);
        let buf = |dims: &[usize], what: &str| {
            let len = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| oom(what))?;
            gpu.try_buffer(len).ok_or_else(|| oom(what))
        };
        let pos = gpu.try_buffer_from(&preprocess::interpolate_pos_embed(&self.pos_table, self.pos_side, D, grid)).ok_or_else(|| oom("position table"))?;
        let ang = preprocess::vision_rope_angles(grid, HEAD_DIM);
        let mut rope = vec![0f32; n * HEAD_DIM];
        for (i, a) in ang.as_chunks::<{ HEAD_DIM / 2 }>().0.iter().enumerate() {
            for (j, &t) in a.iter().enumerate() {
                rope[i * HEAD_DIM + j] = t.cos();
                rope[i * HEAD_DIM + 32 + j] = t.sin();
            }
        }
        Ok(VisionBatch {
            grid,
            pages,
            cap_pages: pages,
            pos,
            rope: gpu.try_buffer_from(&rope).ok_or_else(|| oom("rope table"))?,
            pixels: buf(&[rows, PATCH_DIM, f], "pixels")?,
            x: buf(&[rows, D, f], "activations")?,
            ln: buf(&[rows, D, f], "activations")?,
            qkv: buf(&[rows, 3 * D, f], "activations")?,
            big: buf(&[rows, MLP, f], "activations")?,
            out: buf(&[rows / 4, OUT, f], "output")?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, e: &Enc, pso: &Pso, a: Arg, w: Arg, bias: Arg, res: Option<(Arg, usize)>, c: Arg, m: usize, n: usize, k: usize, act: Act) {
        assert!(k.is_multiple_of(32) && n.is_multiple_of(64), "gemm shape {m}x{n}x{k} not tile-aligned");
        let (r, res_rows) = res.unwrap_or((a, 0));
        // A rows are read 16 bytes at a time and C and R two columns at a time (scratch
        // buffers, aligned by construction). W is read 8 bytes at a time; its offset
        // comes from the checkpoint and is validated at load by `gemm_weight`.
        assert!(a.off.is_multiple_of(16) && c.off.is_multiple_of(8) && r.off.is_multiple_of(8), "gemm alignment");
        debug_assert!(w.off.is_multiple_of(8), "gemm weight alignment (checked at load)");
        let p = GemmParams { m: u(m), n: u(n), k: u(k), lda: u(k), ldc: u(n), res_rows: u(res_rows), act: act as u32, has_bias: 1 };
        e.dispatch(pso, &[a, w, bias, r, c], &p, (n / 64, m.div_ceil(64), 1), 128);
    }

    /// GEMM pipeline for bf16 weights at the selected precision.
    fn wgemm(&self) -> &Pso {
        match self.precision {
            Precision::F32 => &self.p.gemm_bf16,
            Precision::Mixed => &self.p.gemm_h_bf16,
        }
    }

    /// LayerNorm of `rows` rows of x into y; `(g, b)` are the weight and bias offsets in `wb`.
    fn layernorm(&self, e: &Enc, wb: &Buf, x: Arg, (g, b): (usize, usize), y: Arg, rows: usize) {
        let p = NormParams { d: u(D), eps: 1e-6 };
        e.dispatch(&self.p.layernorm, &[x, Arg { buf: wb, off: g }, Arg { buf: wb, off: b }, y], &p, (rows, 1, 1), 256);
    }

    /// Q, K, V (f32 or f16 per `precision`) live in the MLP scratch during attention.
    fn qkv_args<'a>(&self, vb: &'a VisionBatch) -> [Arg<'a>; 3] {
        let rows = vb.pages * vb.grid.patches();
        let elt = if self.precision == Precision::Mixed { 2 } else { 4 };
        [0, 1, 2].map(|i| Arg { buf: &vb.big, off: i * rows * D * elt })
    }

    fn rope_split(&self, e: &Enc, vb: &VisionBatch) {
        let n = vb.grid.patches();
        let rows = vb.pages * n;
        let [qa, ka, va] = self.qkv_args(vb);
        let rp = RopeParams { n: u(n), h: u(HEADS), rows: u(rows) };
        let pso = if self.precision == Precision::Mixed { &self.p.rope_split_h } else { &self.p.rope_split };
        e.dispatch(pso, &[(&vb.qkv).into(), (&vb.rope).into(), qa, ka, va], &rp, ((rows * HEADS * 32).div_ceil(256), 1, 1), 256);
    }

    fn attention(&self, e: &Enc, vb: &VisionBatch) {
        let n = vb.grid.patches();
        let [qa, ka, va] = self.qkv_args(vb);
        let ap = AttnParams { n: u(n), h: u(HEADS), scale: (HEAD_DIM as f32).powf(-0.5) };
        let (pso, bq) = match self.precision {
            Precision::Mixed => (&self.p.attention_h, ATTN_BQ_F16),
            Precision::F32 => (&self.p.attention, ATTN_BQ_F32),
        };
        e.dispatch(pso, &[qa, ka, va, (&vb.ln).into()], &ap, (n.div_ceil(bq), HEADS, vb.pages), 128);
    }

    fn encode_block(&self, e: &Enc, wb: &Buf, vb: &VisionBatch, blk: &Block) {
        let rows = vb.pages * vb.grid.patches();
        let wa = |off| Arg { buf: wb, off };
        let g = self.wgemm();
        e.tag("vision.ln1");
        self.layernorm(e, wb, (&vb.x).into(), (blk.norm1_w, blk.norm1_b), (&vb.ln).into(), rows);
        e.tag("vision.qkv");
        self.gemm(e, g, (&vb.ln).into(), wa(blk.qkv_w), wa(blk.qkv_b), None, (&vb.qkv).into(), rows, 3 * D, D, Act::None);
        e.tag("vision.rope_split");
        self.rope_split(e, vb);
        e.tag("vision.attention");
        self.attention(e, vb);
        e.tag("vision.proj");
        self.gemm(e, g, (&vb.ln).into(), wa(blk.proj_w), wa(blk.proj_b), Some(((&vb.x).into(), rows)), (&vb.x).into(), rows, D, D, Act::None);
        e.tag("vision.ln2");
        self.layernorm(e, wb, (&vb.x).into(), (blk.norm2_w, blk.norm2_b), (&vb.ln).into(), rows);
        e.tag("vision.fc1_gelu");
        self.gemm(e, g, (&vb.ln).into(), wa(blk.fc1_w), wa(blk.fc1_b), None, (&vb.big).into(), rows, MLP, D, Act::GeluTanh);
        e.tag("vision.fc2");
        self.gemm(e, g, (&vb.big).into(), wa(blk.fc2_w), wa(blk.fc2_b), Some(((&vb.x).into(), rows)), (&vb.x).into(), rows, D, MLP, Act::None);
    }

    /// Runs the encoder on `pixels` (`[pages][patches][768]`, from
    /// `preprocess::patchify`) and leaves `[pages][tokens][1024]` visual
    /// embeddings in `vb.out`. With `capture`, intermediate activations are
    /// read back (and phases split into separate command buffers).
    pub fn encode(&self, gpu: &Gpu, w: &Weights, vb: &VisionBatch, pixels: &[f32], mut capture: Option<&mut Capture>) -> Result<VisionTimes, String> {
        let n = vb.grid.patches();
        let rows = vb.pages * n;
        assert_eq!(pixels.len(), rows * PATCH_DIM, "pixel buffer size");
        sys::write(&vb.pixels, 0, pixels);
        let wb = w.buf();
        let mut t = VisionTimes::default();

        let cmd = gpu.cmd();
        let e = cmd.encoder();
        e.tag("vision.patch_embed_pos");
        self.gemm(
            &e,
            &self.p.gemm_f32,
            (&vb.pixels).into(),
            (&self.patch_w).into(),
            (&self.patch_b).into(),
            Some(((&vb.pos).into(), n)),
            (&vb.x).into(),
            rows,
            D,
            PATCH_DIM,
            Act::None,
        );
        e.end();
        cmd.commit();
        t.patch_embed = cmd.wait()?;
        if let Some(c) = capture.as_deref_mut() {
            c.patch_embed = sys::read(&vb.x, 0, rows * D);
        }

        let split = capture.is_some();
        let mut cmd = gpu.cmd();
        let mut e = cmd.encoder();
        for (i, blk) in self.blocks.iter().enumerate() {
            self.encode_block(&e, wb, vb, blk);
            if split && i == 0 {
                e.end();
                cmd.commit();
                t.blocks += cmd.wait()?;
                if let Some(c) = capture.as_deref_mut() {
                    c.block0 = sys::read(&vb.x, 0, rows * D);
                }
                cmd = gpu.cmd();
                e = cmd.encoder();
            }
        }
        e.end();
        cmd.commit();
        t.blocks += cmd.wait()?;
        if let Some(c) = capture.as_mut() {
            c.blocks_out = sys::read(&vb.x, 0, rows * D);
        }

        let cmd = gpu.cmd();
        let e = cmd.encoder();
        let wa = |off| Arg { buf: wb, off };
        e.tag("vision.merger_ln");
        self.layernorm(&e, wb, (&vb.x).into(), (self.merger_norm_w, self.merger_norm_b), (&vb.ln).into(), rows);
        let g = self.wgemm();
        e.tag("vision.merger_fc1_gelu");
        self.gemm(&e, g, (&vb.ln).into(), wa(self.merger_fc1_w), wa(self.merger_fc1_b), None, (&vb.big).into(), rows / 4, MERGED, MERGED, Act::GeluErf);
        e.tag("vision.merger_fc2");
        self.gemm(&e, g, (&vb.big).into(), wa(self.merger_fc2_w), wa(self.merger_fc2_b), None, (&vb.out).into(), rows / 4, OUT, MERGED, Act::None);
        e.end();
        cmd.commit();
        t.merger = cmd.wait()?;
        Ok(t)
    }

    /// GPU seconds of each op of one ViT block (one command buffer per op),
    /// on whatever activations `vb` holds. For profiling only.
    pub fn profile_block(&self, gpu: &Gpu, w: &Weights, vb: &VisionBatch) -> Result<Vec<(&'static str, f64)>, String> {
        let n = vb.grid.patches();
        let rows = vb.pages * n;
        let wb = w.buf();
        let blk = &self.blocks[0];
        let wa = |off| Arg { buf: wb, off };
        let g = self.wgemm();
        let run = |name: &'static str, enc: &dyn Fn(&Enc)| -> Result<(&'static str, f64), String> {
            let cmd = gpu.cmd();
            let e = cmd.encoder();
            enc(&e);
            e.end();
            cmd.commit();
            Ok((name, cmd.wait()?))
        };
        Ok(vec![
            run("layernorm x2", &|e| {
                self.layernorm(e, wb, (&vb.x).into(), (blk.norm1_w, blk.norm1_b), (&vb.ln).into(), rows);
                self.layernorm(e, wb, (&vb.x).into(), (blk.norm2_w, blk.norm2_b), (&vb.ln).into(), rows);
            })?,
            run("qkv gemm", &|e| self.gemm(e, g, (&vb.ln).into(), wa(blk.qkv_w), wa(blk.qkv_b), None, (&vb.qkv).into(), rows, 3 * D, D, Act::None))?,
            run("rope+split", &|e| self.rope_split(e, vb))?,
            run("attention", &|e| self.attention(e, vb))?,
            run("proj gemm", &|e| self.gemm(e, g, (&vb.ln).into(), wa(blk.proj_w), wa(blk.proj_b), None, (&vb.qkv).into(), rows, D, D, Act::None))?,
            run("fc1 gemm+gelu", &|e| self.gemm(e, g, (&vb.ln).into(), wa(blk.fc1_w), wa(blk.fc1_b), None, (&vb.big).into(), rows, MLP, D, Act::GeluTanh))?,
            run("fc2 gemm", &|e| self.gemm(e, g, (&vb.big).into(), wa(blk.fc2_w), wa(blk.fc2_b), None, (&vb.qkv).into(), rows, D, MLP, Act::None))?,
        ])
    }

    pub fn read_tokens(&self, vb: &VisionBatch) -> Vec<f32> {
        sys::read(&vb.out, 0, vb.pages * vb.grid.tokens() * OUT)
    }

    /// Builds input embeddings `[pages][ids.len()][hidden]` for one prompt
    /// layout whose image tokens occupy `img_start..img_start + tokens`.
    pub fn embed(&self, gpu: &Gpu, w: &Weights, vb: &VisionBatch, ids: &[i32], img_start: usize) -> Result<(Vec<f32>, f64), String> {
        let out = gpu.buffer(vb.pages * ids.len() * self.hidden * std::mem::size_of::<f32>());
        let secs = self.embed_to(gpu, w, vb, ids, img_start, &out)?;
        Ok((sys::read(&out, 0, vb.pages * ids.len() * self.hidden), secs))
    }

    /// As [`Vision::embed`], writing `[pages][ids.len()][hidden]` f32 into `out`
    /// (e.g. the text prefill's residual stream); returns GPU seconds.
    pub fn embed_to(&self, gpu: &Gpu, w: &Weights, vb: &VisionBatch, ids: &[i32], img_start: usize, out: &Buf) -> Result<f64, String> {
        let n_img = vb.grid.tokens();
        assert!(img_start + n_img <= ids.len());
        assert!(ids.iter().all(|&i| usize::try_from(i).is_ok_and(|i| i < self.vocab)), "token id out of range");
        let l = ids.len();
        assert!(sys::len(out) >= vb.pages * l * self.hidden * std::mem::size_of::<f32>(), "embedding output buffer too small");
        let idb = gpu.buffer_from(ids);
        let wb = w.buf();
        let cmd = gpu.cmd();
        let e = cmd.encoder();
        let p = EmbedParams { l: u(l), d: u(self.hidden), img_start: u(img_start), n_img: u(n_img) };
        let wa = |off| Arg { buf: wb, off };
        e.tag("prefill.embed");
        e.dispatch(
            &self.p.embed,
            &[(&idb).into(), wa(self.embed_q), wa(self.embed_s), wa(self.embed_b), (&vb.out).into(), out.into()],
            &p,
            (l, vb.pages, 1),
            256,
        );
        e.end();
        cmd.commit();
        cmd.wait()
    }
}

#[cfg(test)]
mod tests {
    use super::check_gemm_align;

    #[test]
    fn gemm_weight_offsets_must_be_8_aligned() {
        assert_eq!(check_gemm_align("w", 0), Ok(0));
        assert_eq!(check_gemm_align("w", 4096), Ok(4096));
        for off in [4, 12, 8 * 1000 + 4] {
            let err = check_gemm_align("vision_tower.blocks.3.attn.qkv.weight", off).unwrap_err();
            assert!(err.contains("vision_tower.blocks.3.attn.qkv.weight") && err.contains(&off.to_string()), "{err}");
        }
    }
}
