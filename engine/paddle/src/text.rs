//! Text decoder: batched prefill of all crops' prompts packed into one
//! sequence (no padding; attention is per-sequence causal), then batched
//! greedy decode of all unfinished sequences with per-row early stop and row
//! compaction. Only token ids come back to the CPU each step.

use crate::config::Config;
use crate::preprocess::Grid;
use crate::sys::{Arg, Batch, Buf, Gpu, Queue, pod_bytes, read_buf, write_buf};
use crate::tokenizer::prompt::{PREFIX, SUFFIX};
use crate::vision::{Act, EngineError, gemm};
use crate::weights::{Lin, Weights};

pub const H: usize = 1024;
pub const QD: usize = 2048;
pub const KVD: usize = 256;
pub const FF: usize = 3072;
pub const HEAD_DIM: usize = 128;
/// Keys per threadgroup in split-K decode attention (DCH in text.metal).
const DECODE_CHUNK: usize = 64;
/// rope_text threadgroups of 64 per row: 18 heads x 64 pairs, then 256 V copies.
const ROPE_GROUPS: usize = (18 * 64 + 256) / 64;

struct Layer {
    ln1: usize,
    ln2: usize,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    gate: Lin,
    up: Lin,
    down: Lin,
}

pub struct Text {
    layers: Vec<Layer>,
    norm: usize,
    lm_head: Lin,
    embed: Lin,
    vocab: usize,
    eps: f32,
    inv_freq: [f32; 64],
    eos: u32,
    image_token: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QmvArgs {
    m: u32,
    n: u32,
    k: u32,
    w_off: u32,
    s_off: u32,
    b_off: u32,
    has_res: u32,
    x_stride: u32,
    y_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsArgs {
    d: u32,
    w_off: u32,
    use_map: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TAttnBlock {
    q_row: u32,
    len: u32,
    q0: u32,
    kv_base: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DecRow {
    kv_base: u32,
    len: u32,
    pad0: u32,
    pad1: u32,
}

/// Decode GEMV kernel family (see `Text::qmv_with`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QmvKind {
    Rows,
    Batched(usize, usize),
}

fn u(x: usize) -> u32 {
    u32::try_from(x).expect("value fits u32")
}

/// The model's `max_new_tokens`: no sequence generates more than this.
pub const MAX_NEW: usize = 512;
/// Bytes of KV cache per token slot over all layers (18 x K and V x 256 bf16).
pub const KV_BYTES_PER_SLOT: usize = 18 * 2 * KVD * 2;

/// One sequence of a decode batch.
#[derive(Clone, Copy, Debug)]
pub struct SeqSpec {
    pub grid: Grid,
    /// New-token KV slots reserved up front (from the caller's length hint).
    /// A sequence that reaches it before end-of-sequence gets a larger region
    /// (its cache is moved) and continues; results do not depend on it.
    pub reserve: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct DecodeOpts {
    /// Hard cap on new tokens per sequence; reaching it without
    /// end-of-sequence marks the sequence truncated.
    pub cap: usize,
    /// Decode steps on a concurrent encoder with explicit barriers, so
    /// independent kernels (q/k/v, gate/up) run side by side.
    pub concurrent: bool,
    /// lm_head fused with argmax in decode steps (no logits buffer).
    pub fused_head: bool,
}

impl Default for DecodeOpts {
    fn default() -> Self {
        DecodeOpts { cap: MAX_NEW, concurrent: true, fused_head: true }
    }
}

/// Per-sequence bookkeeping.
struct Seq {
    prompt_len: usize,
    kv_base: usize,
    /// New-token slots in this sequence's KV region.
    reserve: usize,
    /// Text position of the first generated token (max prompt position + 1).
    next_pos: usize,
    tokens: Vec<u32>,
    done: bool,
    truncated: bool,
}

pub struct Generation {
    pub tokens: Vec<Vec<u32>>,
    /// Sequence reached `DecodeOpts::cap` new tokens without end-of-sequence.
    pub truncated: Vec<bool>,
    pub prefill_gpu_s: f64,
    pub decode_gpu_s: f64,
    pub decode_steps: usize,
    /// Times a sequence outgrew its reserved KV slots and was moved.
    pub regrows: usize,
    /// Logits of the first decode step per sequence (bf16 bits), when requested.
    pub first_logits: Option<Vec<u16>>,
}

/// Per-layer K and V caches: `[slot][2 heads][128]` bf16 each.
struct KvCache {
    k: Vec<Buf>,
    v: Vec<Buf>,
    cap_slots: usize,
    used: usize,
}

impl KvCache {
    fn new(gpu: &Gpu, layers: usize, slots: usize) -> Result<KvCache, EngineError> {
        let alloc = || gpu.buffer(slots * KVD * 2);
        Ok(KvCache {
            k: (0..layers).map(|_| alloc()).collect::<Result<_, _>>()?,
            v: (0..layers).map(|_| alloc()).collect::<Result<_, _>>()?,
            cap_slots: slots,
            used: slots,
        })
    }

    /// Give `s` a fresh region with `reserve` new-token slots, moving the
    /// `live` slots it has written. Reallocates (and copies) the caches when
    /// they are full. Runs and waits on the GPU (rare path).
    fn regrow(&mut self, gpu: &Gpu, s: &mut Seq, reserve: usize, live: usize) -> Result<(), EngineError> {
        let need = s.prompt_len + reserve;
        let new_base = self.used;
        let b = gpu.begin()?;
        b.tag("decode.kv_regrow");
        let copy = |b: &Batch<'_>, src: &Buf, so: usize, dst: &Buf, d_o: usize, slots: usize| {
            let n = u(slots * KVD * 2 / 16);
            b.dispatch(
                "copy16",
                &[Arg::Buf(src, so * KVD * 2), Arg::Buf(dst, d_o * KVD * 2), Arg::Bytes(pod_bytes(&n))],
                ((n as usize).div_ceil(256), 1, 1),
                256,
            );
        };
        if new_base + need > self.cap_slots {
            let cap = (new_base + need).max(self.cap_slots + self.cap_slots / 4);
            let fresh = |old: &[Buf]| -> Result<Vec<Buf>, EngineError> {
                old.iter()
                    .map(|o| {
                        let nb = gpu.buffer(cap * KVD * 2)?;
                        copy(&b, o, 0, &nb, 0, self.used);
                        Ok(nb)
                    })
                    .collect()
            };
            let (nk, nv) = (fresh(&self.k)?, fresh(&self.v)?);
            self.k = nk;
            self.v = nv;
            self.cap_slots = cap;
        }
        for buf in self.k.iter().chain(&self.v) {
            copy(&b, buf, s.kv_base, buf, new_base, s.prompt_len + live);
        }
        b.finish()?;
        self.used = new_base + need;
        s.kv_base = new_base;
        s.reserve = reserve;
        Ok(())
    }
}

impl Text {
    pub fn new(w: &Weights, cfg: &Config) -> Result<Text, EngineError> {
        let t = &cfg.text;
        let mut layers = Vec::with_capacity(t.layers);
        for i in 0..t.layers {
            let p = format!("language_model.model.layers.{i}");
            layers.push(Layer {
                ln1: w.offset(&format!("{p}.input_layernorm.weight"))?,
                ln2: w.offset(&format!("{p}.post_attention_layernorm.weight"))?,
                q: w.lin(&format!("{p}.self_attn.q_proj"))?,
                k: w.lin(&format!("{p}.self_attn.k_proj"))?,
                v: w.lin(&format!("{p}.self_attn.v_proj"))?,
                o: w.lin(&format!("{p}.self_attn.o_proj"))?,
                gate: w.lin(&format!("{p}.mlp.gate_proj"))?,
                up: w.lin(&format!("{p}.mlp.up_proj"))?,
                down: w.lin(&format!("{p}.mlp.down_proj"))?,
            });
        }
        // inv_freq = 1 / theta^(arange(0, 128, 2) / 128) in f32 (MLX compute_inv_freq).
        let mut inv_freq = [0f32; 64];
        for (j, f) in inv_freq.iter_mut().enumerate() {
            *f = 1.0 / t.rope_theta.powf((2 * j) as f32 / HEAD_DIM as f32);
        }
        let all_q8 =
            layers.iter().all(|l| [l.q, l.k, l.v, l.o, l.gate, l.up, l.down].iter().all(|x| matches!(x, Lin::Q8 { .. })));
        if !all_q8 {
            return Err(EngineError("decoder projections must be 8-bit quantised".into()));
        }
        Ok(Text {
            layers,
            norm: w.offset("language_model.model.norm.weight")?,
            lm_head: w.lin("language_model.lm_head")?,
            embed: w.lin("language_model.model.embed_tokens")?,
            vocab: t.vocab,
            eps: t.rms_eps,
            inv_freq,
            eos: cfg.eos,
            image_token: cfg.image_token,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm(&self, b: &Batch<'_>, w: &Weights, x: &Buf, y: &Buf, rows: usize, w_off: usize, map: Option<&Buf>) {
        let a = RmsArgs { d: u(H), w_off: u(w_off), use_map: u32::from(map.is_some()), eps: self.eps };
        b.dispatch(
            "rmsnorm",
            &[Arg::Buf(x, 0), Arg::Buf(&w.buf, 0), Arg::Buf(y, 0), Arg::Bytes(pod_bytes(&a)), Arg::Buf(map.unwrap_or(x), 0)],
            (rows, 1, 1),
            256,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn qmv(&self, b: &Batch<'_>, w: &Weights, lin: Lin, x: &Buf, y: &Buf, res: Option<&Buf>, m: usize) {
        // Measured (bench qmv, M=8 and 32): 4 outputs x 4 rows per simdgroup is
        // the fastest batched shape for every decoder matrix; 1-2 rows stay on
        // the one-output-per-simdgroup kernel, which is near bandwidth there.
        let kind = if m <= 2 { QmvKind::Rows } else { QmvKind::Batched(4, 4) };
        self.qmv_with(b, w, lin, x, y, res, m, kind);
    }

    /// Bytes of GPU buffers `generate` allocates up front for `specs` (before
    /// any regrowth): prefill activations, KV cache, logits and scratch.
    pub fn bytes_for(&self, specs: &[SeqSpec]) -> usize {
        let fixed = PREFIX.len() + SUFFIX.len();
        let prompt: usize = specs.iter().map(|s| s.grid.tokens() + fixed).sum();
        let slots: usize = specs.iter().map(|s| s.grid.tokens() + fixed + s.reserve).sum();
        let longest = specs.iter().map(|s| s.grid.tokens() + fixed + s.reserve).max().unwrap_or(0);
        let n = specs.len();
        let nch = longest.div_ceil(DECODE_CHUNK).max(1);
        prompt * ((2 * H + 2 * QD + 2 * KVD + 2 * FF) * 2 + 28 + H * 2)
            + slots * KV_BYTES_PER_SLOT
            + n * (self.vocab * 2 + self.vocab / 32 * 8 + 2 * nch * (8 * HEAD_DIM * 4 + 64) + 64)
    }

    /// Decode GEMV with an explicit kernel choice. `Rows`: one output per
    /// simdgroup, up to 32 input rows per dispatch (each output re-reads x).
    /// `Batched(r, mb)`: r outputs x mb input rows per simdgroup. Both give
    /// bit-identical results (same per-element arithmetic).
    #[allow(clippy::too_many_arguments)]
    pub fn qmv_with(&self, b: &Batch<'_>, w: &Weights, lin: Lin, x: &Buf, y: &Buf, res: Option<&Buf>, m: usize, kind: QmvKind) {
        let Lin::Q8 { w: w_off, scales, biases, out, inp } = lin else { panic!("qmv needs a quantised weight") };
        if let QmvKind::Batched(r, mb) = kind {
            let a = QmvArgs {
                m: u(m),
                n: u(out),
                k: u(inp),
                w_off: u(w_off),
                s_off: u(scales),
                b_off: u(biases),
                has_res: u32::from(res.is_some()),
                x_stride: u(inp),
                y_stride: u(out),
            };
            assert!(out % (8 * r) == 0, "qmvb needs N divisible by 8 r");
            b.dispatch(
                &format!("qmvb{r}_{mb}"),
                &[Arg::Buf(x, 0), Arg::Buf(&w.buf, 0), Arg::Buf(y, 0), Arg::Buf(res.unwrap_or(y), 0), Arg::Bytes(pod_bytes(&a))],
                (out / (8 * r), m.div_ceil(mb), 1),
                256,
            );
            return;
        }
        let mut r0 = 0;
        while r0 < m {
            let rows = (m - r0).min(32);
            let mr = rows.next_power_of_two();
            let a = QmvArgs {
                m: u(rows),
                n: u(out),
                k: u(inp),
                w_off: u(w_off),
                s_off: u(scales),
                b_off: u(biases),
                has_res: u32::from(res.is_some()),
                x_stride: u(inp),
                y_stride: u(out),
            };
            let xo = r0 * inp * 2;
            let yo = r0 * out * 2;
            let r = res.unwrap_or(y);
            // One output row per simdgroup. Measured: 2-4 rows per simdgroup
            // (shared x loads) made decode slower (0.66 s vs 0.41 s on the
            // test page), because k/v projections then get too few threadgroups.
            b.dispatch(
                &format!("qmv{mr}_1"),
                &[Arg::Buf(x, xo), Arg::Buf(&w.buf, 0), Arg::Buf(y, yo), Arg::Buf(r, yo), Arg::Bytes(pod_bytes(&a))],
                (out.div_ceil(8), 1, 1),
                256,
            );
            r0 += rows;
        }
    }

    /// Greedy OCR for a batch of crops whose image-token embeddings are in
    /// `vis` ([sum tokens][1024] bf16, crops in order).
    pub fn generate(
        &self,
        gpu: &Gpu,
        w: &Weights,
        specs: &[SeqSpec],
        vis: &[u16],
        opts: &DecodeOpts,
        want_first_logits: bool,
    ) -> Result<Generation, EngineError> {
        let nseq = specs.len();
        let max_new = opts.cap;
        // ---- Build packed prompt tables.
        let mut ids = Vec::new();
        let mut img_row: Vec<i32> = Vec::new();
        let mut pos: Vec<[u32; 4]> = Vec::new();
        let mut slot: Vec<u32> = Vec::new();
        let mut seqs = Vec::with_capacity(nseq);
        let mut blocks = Vec::new();
        let mut last_rows = Vec::with_capacity(nseq);
        let mut kv_base = 0usize;
        let mut vis_row = 0usize;
        for spec in specs {
            let g = spec.grid;
            let reserve = spec.reserve.clamp(1, max_new.max(1));
            let (lh, lw) = (g.gh / 2, g.gw / 2);
            let q_row = ids.len();
            let np = PREFIX.len();
            for (i, &t) in PREFIX.iter().enumerate() {
                ids.push(t);
                img_row.push(-1);
                pos.push([u(i), u(i), u(i), 0]);
            }
            for y in 0..lh {
                for x in 0..lw {
                    ids.push(self.image_token);
                    img_row.push(i32::try_from(vis_row).expect("rows fit i32"));
                    vis_row += 1;
                    pos.push([u(np), u(np + y), u(np + x), 0]);
                }
            }
            let st = np + lh.max(lw);
            for (j, &t) in SUFFIX.iter().enumerate() {
                ids.push(t);
                img_row.push(-1);
                pos.push([u(st + j), u(st + j), u(st + j), 0]);
            }
            let len = ids.len() - q_row;
            for i in 0..len {
                slot.push(u(kv_base + i));
            }
            for q0 in (0..len).step_by(32) {
                blocks.push(TAttnBlock { q_row: u(q_row), len: u(len), q0: u(q0), kv_base: u(kv_base) });
            }
            last_rows.push(u(ids.len() - 1));
            seqs.push(Seq {
                prompt_len: len,
                kv_base,
                reserve,
                next_pos: st + SUFFIX.len(),
                tokens: Vec::new(),
                done: false,
                truncated: false,
            });
            kv_base += len + reserve;
        }
        let t = ids.len();
        let nl = self.layers.len();

        // ---- Buffers.
        let ids_b = gpu.buffer_from(&ids)?;
        let img_b = gpu.buffer_from(&img_row)?;
        let vis_b = gpu.buffer_from(vis)?;
        let pos_b = gpu.buffer_from(&pos)?;
        let slot_b = gpu.buffer_from(&slot)?;
        let blocks_b = gpu.buffer_from(&blocks)?;
        let last_b = gpu.buffer_from(&last_rows)?;
        let mut kv = KvCache::new(gpu, nl, kv_base)?;
        let rows_max = t.max(nseq);
        let h = gpu.buffer(rows_max * H * 2)?;
        let hn = gpu.buffer(rows_max * H * 2)?;
        let q = gpu.buffer(rows_max * QD * 2)?;
        let k = gpu.buffer(rows_max * KVD * 2)?;
        let v = gpu.buffer(rows_max * KVD * 2)?;
        let att = gpu.buffer(rows_max * QD * 2)?;
        let g = gpu.buffer(rows_max * FF * 2)?;
        let up = gpu.buffer(rows_max * FF * 2)?;
        let logits = gpu.buffer(nseq * self.vocab * 2)?;
        let next = gpu.buffer(nseq * 4)?;
        let scale = (HEAD_DIM as f32).powf(-0.5);

        // ---- Prefill (MLX qmm numerics: the GEMM path).
        let b = gpu.begin()?;
        let Lin::Q8 { w: ew, scales: es, biases: eb, .. } = self.embed else {
            return Err(EngineError("embed_tokens not quantised".into()));
        };
        let ea = [u(t), u(ew), u(es), u(eb)];
        b.tag("prefill.embed");
        b.dispatch(
            "embed_tokens",
            &[
                Arg::Buf(&ids_b, 0),
                Arg::Buf(&img_b, 0),
                Arg::Buf(&vis_b, 0),
                Arg::Buf(&w.buf, 0),
                Arg::Buf(&h, 0),
                Arg::Bytes(pod_bytes(&ea)),
            ],
            (H.div_ceil(256), t, 1),
            256,
        );
        let tu = u(t);
        for (li, l) in self.layers.iter().enumerate() {
            b.tag("prefill.rmsnorm1");
            self.rmsnorm(&b, w, &h, &hn, t, l.ln1, None);
            b.tag("prefill.q_proj");
            gemm(&b, w, l.q, None, (&hn, 0), (&q, 0), None, t, Act::None, true)?;
            b.tag("prefill.k_proj");
            gemm(&b, w, l.k, None, (&hn, 0), (&k, 0), None, t, Act::None, true)?;
            b.tag("prefill.v_proj");
            gemm(&b, w, l.v, None, (&hn, 0), (&v, 0), None, t, Act::None, true)?;
            b.tag("prefill.rope_kv_store");
            b.dispatch(
                "rope_text",
                &[
                    Arg::Buf(&q, 0),
                    Arg::Buf(&k, 0),
                    Arg::Buf(&kv.k[li], 0),
                    Arg::Buf(&pos_b, 0),
                    Arg::Buf(&slot_b, 0),
                    Arg::Bytes(pod_bytes(&self.inv_freq)),
                    Arg::Bytes(pod_bytes(&tu)),
                    Arg::Buf(&v, 0),
                    Arg::Buf(&kv.v[li], 0),
                ],
                (ROPE_GROUPS, t, 1),
                64,
            );
            b.tag("prefill.attention");
            b.dispatch(
                "attn_text_prefill",
                &[
                    Arg::Buf(&q, 0),
                    Arg::Buf(&kv.k[li], 0),
                    Arg::Buf(&kv.v[li], 0),
                    Arg::Buf(&att, 0),
                    Arg::Buf(&blocks_b, 0),
                    Arg::Bytes(pod_bytes(&scale)),
                ],
                (blocks.len(), 16, 1),
                128,
            );
            b.tag("prefill.o_proj");
            gemm(&b, w, l.o, None, (&att, 0), (&h, 0), Some((&h, 0)), t, Act::None, true)?;
            b.tag("prefill.rmsnorm2");
            self.rmsnorm(&b, w, &h, &hn, t, l.ln2, None);
            b.tag("prefill.gate_proj");
            gemm(&b, w, l.gate, None, (&hn, 0), (&g, 0), None, t, Act::None, true)?;
            b.tag("prefill.up_proj");
            gemm(&b, w, l.up, None, (&hn, 0), (&up, 0), None, t, Act::None, true)?;
            let n = u(t * FF);
            b.tag("prefill.swiglu");
            b.dispatch(
                "swiglu",
                &[Arg::Buf(&g, 0), Arg::Buf(&up, 0), Arg::Buf(&g, 0), Arg::Bytes(pod_bytes(&n))],
                ((t * FF).div_ceil(256), 1, 1),
                256,
            );
            b.tag("prefill.down_proj");
            gemm(&b, w, l.down, None, (&g, 0), (&h, 0), Some((&h, 0)), t, Act::None, true)?;
        }
        // Final norm on each sequence's last row only, then lm_head (qmm path:
        // MLX computes the prefill logits for all rows with quantized_matmul).
        b.tag("prefill.final_norm");
        self.rmsnorm(&b, w, &h, &hn, nseq, self.norm, Some(&last_b));
        b.tag("prefill.lm_head");
        gemm(&b, w, self.lm_head, None, (&hn, 0), (&logits, 0), None, nseq, Act::None, true)?;
        let vu = u(self.vocab);
        b.tag("prefill.argmax");
        b.dispatch("argmax_rows", &[Arg::Buf(&logits, 0), Arg::Buf(&next, 0), Arg::Bytes(pod_bytes(&vu))], (nseq, 1, 1), 1024);
        let prefill_gpu_s = b.finish()?;
        let first_logits = want_first_logits.then(|| read_buf::<u16>(&logits, 0, nseq * self.vocab));
        let first: Vec<u32> = read_buf(&next, 0, nseq);
        let accept = |s: &mut Seq, tok: u32| {
            if tok == self.eos {
                s.done = true;
            } else if s.tokens.len() >= max_new {
                // The cap is reached and the model still wants more text.
                s.done = true;
                s.truncated = true;
            } else {
                s.tokens.push(tok);
            }
        };
        for (s, &tok) in seqs.iter_mut().zip(&first) {
            accept(s, tok);
        }

        // ---- Decode (MLX qmv numerics), one step per command buffer.
        let mut decode_gpu_s = 0.0;
        let mut steps = 0;
        let mut regrows = 0;
        let step_ids = gpu.buffer(nseq * 4)?;
        let step_img = gpu.buffer_from(&vec![-1i32; nseq])?;
        let step_pos = gpu.buffer(nseq * 16)?;
        let step_slot = gpu.buffer(nseq * 4)?;
        let step_rows = gpu.buffer(nseq * 16)?;
        let head_tg = self.vocab / 32;
        let head_part = gpu.buffer(if opts.fused_head { nseq * head_tg * 8 } else { 16 })?;
        // Split-K decode attention scratch: per (row, KV head, 64-key chunk),
        // 8 heads x 128 partial outputs and 8 (max, sum) pairs, all f32.
        // Sized for the longest sequence region; regrown with the cache.
        let scratch = |seqs: &[Seq]| -> Result<(usize, Buf, Buf), EngineError> {
            let max_len = seqs.iter().map(|s| s.prompt_len + s.reserve).max().unwrap_or(0);
            let nch = max_len.div_ceil(DECODE_CHUNK).max(1);
            Ok((nch, gpu.buffer(nseq * 2 * nch * 8 * HEAD_DIM * 4)?, gpu.buffer(nseq * 2 * nch * 16 * 4)?))
        };
        let (mut nch, mut part_o, mut part_ml) = scratch(&seqs)?;
        loop {
            // A sequence about to write past its reserved slots gets a larger
            // region (doubled, at most the cap) before the step.
            let mut grew = false;
            for s in seqs.iter_mut().filter(|s| !s.done) {
                let fed = s.tokens.len() - 1;
                if fed >= s.reserve {
                    let reserve = (s.reserve * 2).max(s.reserve + 32).min(max_new);
                    kv.regrow(gpu, s, reserve, fed)?;
                    regrows += 1;
                    grew = true;
                }
            }
            if grew {
                (nch, part_o, part_ml) = scratch(&seqs)?;
            }
            let nch_u = u(nch);
            let active: Vec<usize> = (0..nseq).filter(|&i| !seqs[i].done).collect();
            if active.is_empty() {
                break;
            }
            let m = active.len();
            let mut sid = Vec::with_capacity(m);
            let mut spos = Vec::with_capacity(m);
            let mut sslot = Vec::with_capacity(m);
            let mut srows = Vec::with_capacity(m);
            for &i in &active {
                let s = &seqs[i];
                let kidx = s.tokens.len() - 1; // index of the token being fed
                let p = u(s.next_pos + kidx);
                sid.push(*s.tokens.last().expect("active sequences have a token"));
                spos.push([p, p, p, 0]);
                let sl = s.kv_base + s.prompt_len + kidx;
                sslot.push(u(sl));
                srows.push(DecRow { kv_base: u(s.kv_base), len: u(s.prompt_len + kidx + 1), pad0: 0, pad1: 0 });
            }
            let step_chunks = srows.iter().map(|r| (r.len as usize).div_ceil(DECODE_CHUNK)).max().unwrap_or(1);
            write_buf(&step_ids, 0, &sid);
            write_buf(&step_pos, 0, &spos);
            write_buf(&step_slot, 0, &sslot);
            write_buf(&step_rows, 0, &srows);
            let mu = u(m);
            // Concurrent encoder: dispatches between two barriers may overlap,
            // so every read-after-write and write-after-read below is split
            // by a barrier (barriers are ignored by the serial encoder).
            let b = gpu.begin_on(Queue::Main, opts.concurrent)?;
            let ea = [mu, u(ew), u(es), u(eb)];
            b.tag("decode.embed");
            b.dispatch(
                "embed_tokens",
                &[
                    Arg::Buf(&step_ids, 0),
                    Arg::Buf(&step_img, 0),
                    Arg::Buf(&vis_b, 0),
                    Arg::Buf(&w.buf, 0),
                    Arg::Buf(&h, 0),
                    Arg::Bytes(pod_bytes(&ea)),
                ],
                (H.div_ceil(256), m, 1),
                256,
            );
            b.barrier();
            for (li, l) in self.layers.iter().enumerate() {
                b.tag("decode.rmsnorm1");
                self.rmsnorm(&b, w, &h, &hn, m, l.ln1, None);
                b.barrier();
                b.tag("decode.q_proj");
                self.qmv(&b, w, l.q, &hn, &q, None, m);
                b.tag("decode.k_proj");
                self.qmv(&b, w, l.k, &hn, &k, None, m);
                b.tag("decode.v_proj");
                self.qmv(&b, w, l.v, &hn, &v, None, m);
                b.barrier();
                b.tag("decode.rope_kv_store");
                b.dispatch(
                    "rope_text",
                    &[
                        Arg::Buf(&q, 0),
                        Arg::Buf(&k, 0),
                        Arg::Buf(&kv.k[li], 0),
                        Arg::Buf(&step_pos, 0),
                        Arg::Buf(&step_slot, 0),
                        Arg::Bytes(pod_bytes(&self.inv_freq)),
                        Arg::Bytes(pod_bytes(&mu)),
                        Arg::Buf(&v, 0),
                        Arg::Buf(&kv.v[li], 0),
                    ],
                    (ROPE_GROUPS, m, 1),
                    64,
                );
                b.barrier();
                b.tag("decode.attn_partial");
                b.dispatch(
                    "attn_decode_part",
                    &[
                        Arg::Buf(&q, 0),
                        Arg::Buf(&kv.k[li], 0),
                        Arg::Buf(&kv.v[li], 0),
                        Arg::Buf(&part_o, 0),
                        Arg::Buf(&part_ml, 0),
                        Arg::Buf(&step_rows, 0),
                        Arg::Bytes(pod_bytes(&scale)),
                        Arg::Bytes(pod_bytes(&nch_u)),
                    ],
                    (step_chunks, m * 2, 1),
                    256,
                );
                b.barrier();
                b.tag("decode.attn_merge");
                b.dispatch(
                    "attn_decode_merge",
                    &[
                        Arg::Buf(&part_o, 0),
                        Arg::Buf(&part_ml, 0),
                        Arg::Buf(&att, 0),
                        Arg::Buf(&step_rows, 0),
                        Arg::Bytes(pod_bytes(&nch_u)),
                    ],
                    (16, m, 1),
                    128,
                );
                b.barrier();
                b.tag("decode.o_proj");
                self.qmv(&b, w, l.o, &att, &h, Some(&h), m);
                b.barrier();
                b.tag("decode.rmsnorm2");
                self.rmsnorm(&b, w, &h, &hn, m, l.ln2, None);
                b.barrier();
                b.tag("decode.gate_proj");
                self.qmv(&b, w, l.gate, &hn, &g, None, m);
                b.tag("decode.up_proj");
                self.qmv(&b, w, l.up, &hn, &up, None, m);
                b.barrier();
                let n = u(m * FF);
                b.tag("decode.swiglu");
                b.dispatch(
                    "swiglu",
                    &[Arg::Buf(&g, 0), Arg::Buf(&up, 0), Arg::Buf(&g, 0), Arg::Bytes(pod_bytes(&n))],
                    ((m * FF).div_ceil(256), 1, 1),
                    256,
                );
                b.barrier();
                b.tag("decode.down_proj");
                self.qmv(&b, w, l.down, &g, &h, Some(&h), m);
                b.barrier();
            }
            b.tag("decode.final_norm");
            self.rmsnorm(&b, w, &h, &hn, m, self.norm, None);
            b.barrier();
            if opts.fused_head {
                self.head_argmax(&b, w, &hn, &head_part, &next, m);
            } else {
                b.tag("decode.lm_head");
                self.qmv(&b, w, self.lm_head, &hn, &logits, None, m);
                b.barrier();
                b.tag("decode.argmax");
                b.dispatch(
                    "argmax_rows",
                    &[Arg::Buf(&logits, 0), Arg::Buf(&next, 0), Arg::Bytes(pod_bytes(&vu))],
                    (m, 1, 1),
                    1024,
                );
            }
            decode_gpu_s += b.finish()?;
            steps += 1;
            let toks: Vec<u32> = read_buf(&next, 0, m);
            for (&i, &tok) in active.iter().zip(&toks) {
                accept(&mut seqs[i], tok);
            }
        }
        Ok(Generation {
            truncated: seqs.iter().map(|s| s.truncated).collect(),
            tokens: seqs.into_iter().map(|s| s.tokens).collect(),
            prefill_gpu_s,
            decode_gpu_s,
            decode_steps: steps,
            regrows,
            first_logits,
        })
    }

    /// lm_head + argmax in two dispatches without a logits buffer (bit-identical
    /// logits to the qmv path; same first-index tie rule as `argmax_rows`).
    fn head_argmax(&self, b: &Batch<'_>, w: &Weights, x: &Buf, part: &Buf, next: &Buf, m: usize) {
        let Lin::Q8 { w: w_off, scales, biases, out, inp } = self.lm_head else { panic!("lm_head must be quantised") };
        let a = QmvArgs {
            m: u(m),
            n: u(out),
            k: u(inp),
            w_off: u(w_off),
            s_off: u(scales),
            b_off: u(biases),
            has_res: 0,
            x_stride: u(inp),
            y_stride: u(out),
        };
        let ntg = out / 32;
        let (kernel, mb) = if m <= 2 { ("head_argmax1", 1) } else { ("head_argmax4", 4) };
        b.tag("decode.lm_head_argmax");
        b.dispatch(
            kernel,
            &[Arg::Buf(x, 0), Arg::Buf(&w.buf, 0), Arg::Buf(part, 0), Arg::Bytes(pod_bytes(&a))],
            (ntg, m.div_ceil(mb), 1),
            256,
        );
        b.barrier();
        let n = u(ntg);
        b.tag("decode.argmax_partials");
        b.dispatch("argmax_partials", &[Arg::Buf(part, 0), Arg::Buf(next, 0), Arg::Bytes(pod_bytes(&n))], (m, 1, 1), 1024);
    }
}
