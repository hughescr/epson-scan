//! Vision encoder + projector for a batch of crops, on Metal.
//!
//! All crops' patches are packed into one sequence of T rows with no padding:
//! every linear layer is one GEMM over all T rows; only attention is
//! segmented (a crop attends to itself), via a block table.

use crate::config::Config;
use crate::preprocess::{Grid, PATCH, Patches};
use crate::sys::{Arg, Batch, Buf, Gpu, GpuError, Queue, pod_bytes, read_buf};
use crate::weights::{Lin, WeightError, Weights};

pub const D: usize = 1152;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 72;
pub const FF: usize = 4304;
pub const KPATCH: usize = PATCH * PATCH * 3;
pub const MERGED: usize = 4 * D;
pub const OUT: usize = 1024;
/// Queries per attention threadgroup (AQ in kernels.metal).
const ATTN_Q: usize = 64;

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmArgs {
    m: u32,
    n: u32,
    k: u32,
    w_off: u32,
    s_off: u32,
    b_off: u32,
    bias_off: u32,
    act: u32,
    round_mm: u32,
    has_res: u32,
    x_stride: u32,
    y_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormArgs {
    d: u32,
    w_off: u32,
    b_off: u32,
    in_stride: u32,
    out_stride: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnBlock {
    start: u32,
    len: u32,
    q0: u32,
    pad: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Act {
    None = 0,
    GeluTanh = 1,
    GeluErf = 2,
}

#[derive(Debug)]
pub struct EngineError(pub String);
impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for EngineError {}
impl From<GpuError> for EngineError {
    fn from(e: GpuError) -> Self {
        EngineError(e.0)
    }
}
impl From<WeightError> for EngineError {
    fn from(e: WeightError) -> Self {
        EngineError(e.0)
    }
}

fn off32(x: usize) -> Result<u32, EngineError> {
    u32::try_from(x).map_err(|_| EngineError(format!("offset {x} exceeds 4 GiB")))
}

/// One fused GEMM dispatch: `y = epilogue(x . W^T)`.
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    b: &Batch<'_>,
    w: &Weights,
    lin: Lin,
    bias: Option<usize>,
    x: (&Buf, usize),
    y: (&Buf, usize),
    res: Option<(&Buf, usize)>,
    m: usize,
    act: Act,
    round_mm: bool,
) -> Result<(), EngineError> {
    let (kernel, w_off, s_off, b_off) = match lin {
        Lin::Q8 { w, scales, biases, .. } => ("gemm_q8", w, scales, biases),
        Lin::Bf16 { w, .. } => ("gemm_bf16", w, 0, 0),
    };
    let (n, k) = (lin.out(), lin.inp());
    let args = GemmArgs {
        m: off32(m)?,
        n: off32(n)?,
        k: off32(k)?,
        w_off: off32(w_off)?,
        s_off: off32(s_off)?,
        b_off: off32(b_off)?,
        bias_off: match bias {
            Some(o) => off32(o)?,
            None => u32::MAX,
        },
        act: act as u32,
        round_mm: u32::from(round_mm),
        has_res: u32::from(res.is_some()),
        x_stride: off32(k)?,
        y_stride: off32(n)?,
    };
    let r = res.unwrap_or(y);
    b.dispatch(
        kernel,
        &[Arg::Buf(x.0, x.1), Arg::Buf(&w.buf, 0), Arg::Buf(y.0, y.1), Arg::Buf(r.0, r.1), Arg::Bytes(pod_bytes(&args))],
        (n.div_ceil(64), m.div_ceil(64), 1),
        128,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn layernorm(
    b: &Batch<'_>,
    w: &Weights,
    prefix: &str,
    x: (&Buf, usize),
    y: (&Buf, usize),
    rows: usize,
    d: usize,
    eps: f32,
) -> Result<(), EngineError> {
    let args = NormArgs {
        d: off32(d)?,
        w_off: off32(w.offset(&format!("{prefix}.weight"))?)?,
        b_off: off32(w.offset(&format!("{prefix}.bias"))?)?,
        in_stride: off32(d)?,
        out_stride: off32(d)?,
        eps,
    };
    b.dispatch(
        "layernorm",
        &[Arg::Buf(x.0, x.1), Arg::Buf(&w.buf, 0), Arg::Buf(y.0, y.1), Arg::Bytes(pod_bytes(&args))],
        (rows, 1, 1),
        256,
    );
    Ok(())
}

struct Layer {
    ln1: String,
    ln2: String,
    qkv: Lin,
    qkv_b: usize,
    out: Lin,
    out_b: usize,
    fc1: Lin,
    fc1_b: usize,
    fc2: Lin,
    fc2_b: usize,
}

pub struct Vision {
    layers: Vec<Layer>,
    patch: Lin,
    patch_b: usize,
    pos_table: Buf,
    pos_grid: usize,
    l1: Lin,
    l1_b: usize,
    l2: Lin,
    l2_b: usize,
    inv_freq: [f32; 18],
    eps: f32,
}

/// Intermediate tensors returned for parity tests (f32, per stage, all crops packed).
#[derive(Default)]
pub struct Taps {
    pub embed: Vec<f32>,
    pub layer0: Vec<f32>,
    pub vision_out: Vec<f32>,
}

pub struct VisionOutput {
    /// Image-token embeddings, bf16 bits, [sum tokens][1024], crops in order.
    pub tokens: Vec<u16>,
    /// Row offset of each crop's first token.
    pub token_offsets: Vec<usize>,
    pub gpu_seconds: f64,
}

impl Vision {
    pub fn new(gpu: &Gpu, w: &Weights, cfg: &Config) -> Result<Vision, EngineError> {
        let v = &cfg.vision;
        let mut layers = Vec::with_capacity(v.layers);
        for i in 0..v.layers {
            let p = format!("visual.layers.{i}");
            layers.push(Layer {
                ln1: format!("{p}.layer_norm1"),
                ln2: format!("{p}.layer_norm2"),
                qkv: w.lin(&format!("{p}.self_attn.qkv"))?,
                qkv_b: w.offset(&format!("{p}.self_attn.qkv.bias"))?,
                out: w.lin(&format!("{p}.self_attn.out_proj"))?,
                out_b: w.offset(&format!("{p}.self_attn.out_proj.bias"))?,
                fc1: w.lin(&format!("{p}.mlp.fc1"))?,
                fc1_b: w.offset(&format!("{p}.mlp.fc1.bias"))?,
                fc2: w.lin(&format!("{p}.mlp.fc2"))?,
                fc2_b: w.offset(&format!("{p}.mlp.fc2.bias"))?,
            });
        }
        let pw = w.info("visual.embeddings.patch_embedding.weight")?;
        if pw.shape != [D, PATCH, PATCH, 3] {
            return Err(EngineError(format!("patch_embedding shape {:?}", pw.shape)));
        }
        let (table, rows, cols) = w.dequant_rows_bf16("visual.embeddings.position_embedding")?;
        if rows != v.pos_grid * v.pos_grid || cols != D {
            return Err(EngineError("position_embedding shape".into()));
        }
        // inv_freq = 1 / 10000^(arange(0, 36, 2) / 36), in f32 like MLX.
        let mut inv_freq = [0f32; 18];
        for (j, f) in inv_freq.iter_mut().enumerate() {
            *f = 1.0 / 10000f32.powf((2 * j) as f32 / 36.0);
        }
        Ok(Vision {
            layers,
            patch: Lin::Bf16 { w: pw.offset, out: D, inp: KPATCH },
            patch_b: w.offset("visual.embeddings.patch_embedding.bias")?,
            pos_table: gpu.buffer_from(&table)?,
            pos_grid: v.pos_grid,
            l1: w.lin("visual.projector.linear_1")?,
            l1_b: w.offset("visual.projector.linear_1.bias")?,
            l2: w.lin("visual.projector.linear_2")?,
            l2_b: w.offset("visual.projector.linear_2.bias")?,
            inv_freq,
            eps: v.ln_eps,
        })
    }

    /// Bytes of GPU buffers `encode` allocates for crops totalling `patches`.
    pub fn bytes_for(patches: usize) -> usize {
        let mt = patches / 4;
        // x0, h, hn, qkv, att, ff + tables; merged, p1, out.
        patches * (KPATCH + 3 * D + 3 * D + FF) * 2 + patches * 24 + mt * (2 * MERGED + OUT) * 2
    }

    /// Run the vision tower and projector for a batch of preprocessed crops.
    pub fn encode(
        &self,
        gpu: &Gpu,
        w: &Weights,
        crops: &[Patches],
        taps: Option<&mut Taps>,
    ) -> Result<VisionOutput, EngineError> {
        self.encode_on(gpu, w, crops, taps, Queue::Main)?.wait()
    }

    /// Encode the vision tower and projector for `crops` on `queue` and commit
    /// without waiting (unless `taps` are requested, which read intermediate
    /// results). `VisionRun::wait` returns the image-token embeddings.
    pub fn encode_on(
        &self,
        gpu: &Gpu,
        w: &Weights,
        crops: &[Patches],
        mut taps: Option<&mut Taps>,
        queue: Queue,
    ) -> Result<VisionRun, EngineError> {
        let sync = taps.is_some();
        let mut pending = Vec::new();
        let mut gpu_s = 0.0;
        // With taps every command buffer is waited on at once; otherwise all
        // are committed in order on one queue and waited on in VisionRun::wait.
        let mut submit = |b: Batch<'_>| -> Result<(), EngineError> {
            if sync {
                gpu_s += b.finish()?;
            } else {
                pending.push(b.commit());
            }
            Ok(())
        };
        let t: usize = crops.iter().map(|c| c.grid.patches()).sum();
        let mt = t / 4;
        // CPU-side tables.
        let mut patches = Vec::with_capacity(t * KPATCH);
        let mut pos = Vec::with_capacity(t);
        let mut rowinfo = Vec::with_capacity(t);
        let mut blocks = Vec::new();
        let mut merge_src = Vec::with_capacity(mt * 4);
        let mut token_offsets = Vec::with_capacity(crops.len());
        let mut start = 0usize;
        for c in crops {
            let Grid { gh, gw } = c.grid;
            patches.extend_from_slice(&c.data);
            for y in 0..gh {
                for x in 0..gw {
                    pos.push([y as u16, x as u16]);
                    rowinfo.push([y as u16, x as u16, gh as u16, gw as u16]);
                }
            }
            let n = gh * gw;
            for q0 in (0..n).step_by(ATTN_Q) {
                blocks.push(AttnBlock { start: off32(start)?, len: off32(n)?, q0: off32(q0)?, pad: 0 });
            }
            token_offsets.push(merge_src.len() / 4);
            for by in 0..gh / 2 {
                for bx in 0..gw / 2 {
                    for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        merge_src.push(off32(start + (2 * by + dy) * gw + 2 * bx + dx)?);
                    }
                }
            }
            start += n;
        }
        let bytes = |rows: usize, cols: usize| rows * cols * 2;
        let x0 = gpu.buffer_from(&patches)?;
        let pos_b = gpu.buffer_from(&pos)?;
        let rowinfo_b = gpu.buffer_from(&rowinfo)?;
        let blocks_b = gpu.buffer_from(&blocks)?;
        let merge_b = gpu.buffer_from(&merge_src)?;
        let h = gpu.buffer(bytes(t, D))?;
        let hn = gpu.buffer(bytes(t, D))?;
        let qkv = gpu.buffer(bytes(t, 3 * D))?;
        let att = gpu.buffer(bytes(t, D))?;
        let ff = gpu.buffer(bytes(t, FF))?;
        let merged = gpu.buffer(bytes(mt, MERGED))?;
        let p1 = gpu.buffer(bytes(mt, MERGED))?;
        let out = gpu.buffer(bytes(mt, OUT))?;

        let tu = off32(t)?;
        let pos_args = [tu, off32(self.pos_grid)?];
        let b = gpu.begin_on(queue, false)?;
        b.tag("vision.patch_embed");
        gemm(&b, w, self.patch, Some(self.patch_b), (&x0, 0), (&h, 0), None, t, Act::None, true)?;
        b.tag("vision.pos_embed");
        b.dispatch(
            "add_pos_embed",
            &[Arg::Buf(&h, 0), Arg::Buf(&self.pos_table, 0), Arg::Buf(&rowinfo_b, 0), Arg::Bytes(pod_bytes(&pos_args))],
            (D.div_ceil(256), t, 1),
            256,
        );
        submit(b)?;
        if let Some(tp) = taps.as_deref_mut() {
            tp.embed = to_f32(&read_buf::<u16>(&h, 0, t * D));
        }

        let scale = (HEAD_DIM as f32).powf(-0.5);
        for (li, l) in self.layers.iter().enumerate() {
            let b = gpu.begin_on(queue, false)?;
            b.tag("vision.ln1");
            layernorm(&b, w, &l.ln1, (&h, 0), (&hn, 0), t, D, 1e-6)?;
            b.tag("vision.qkv");
            gemm(&b, w, l.qkv, Some(l.qkv_b), (&hn, 0), (&qkv, 0), None, t, Act::None, true)?;
            b.tag("vision.rope");
            b.dispatch(
                "rope_vision",
                &[Arg::Buf(&qkv, 0), Arg::Buf(&pos_b, 0), Arg::Bytes(pod_bytes(&self.inv_freq)), Arg::Bytes(pod_bytes(&tu))],
                ((2 * HEADS * 36).div_ceil(64), t, 1),
                64,
            );
            b.tag("vision.attention");
            b.dispatch(
                "attn_vision",
                &[Arg::Buf(&qkv, 0), Arg::Buf(&att, 0), Arg::Buf(&blocks_b, 0), Arg::Bytes(pod_bytes(&scale))],
                (blocks.len(), HEADS, 1),
                256,
            );
            b.tag("vision.out_proj");
            gemm(&b, w, l.out, Some(l.out_b), (&att, 0), (&h, 0), Some((&h, 0)), t, Act::None, true)?;
            b.tag("vision.ln2");
            layernorm(&b, w, &l.ln2, (&h, 0), (&hn, 0), t, D, 1e-6)?;
            b.tag("vision.fc1_gelu");
            gemm(&b, w, l.fc1, Some(l.fc1_b), (&hn, 0), (&ff, 0), None, t, Act::GeluTanh, true)?;
            b.tag("vision.fc2");
            gemm(&b, w, l.fc2, Some(l.fc2_b), (&ff, 0), (&h, 0), Some((&h, 0)), t, Act::None, false)?;
            submit(b)?;
            if li == 0
                && let Some(tp) = taps.as_deref_mut()
            {
                tp.layer0 = to_f32(&read_buf::<u16>(&h, 0, t * D));
            }
        }

        let b = gpu.begin_on(queue, false)?;
        b.tag("vision.post_ln");
        layernorm(&b, w, "visual.post_layernorm", (&h, 0), (&hn, 0), t, D, self.eps)?;
        submit(b)?;
        if let Some(tp) = taps {
            tp.vision_out = to_f32(&read_buf::<u16>(&hn, 0, t * D));
        }
        let b = gpu.begin_on(queue, false)?;
        b.tag("vision.proj_pre_norm");
        layernorm(&b, w, "visual.projector.pre_norm", (&hn, 0), (&h, 0), t, D, 1e-6)?;
        let mu = off32(mt)?;
        b.tag("vision.proj_merge2x2");
        b.dispatch(
            "merge2x2",
            &[Arg::Buf(&h, 0), Arg::Buf(&merged, 0), Arg::Buf(&merge_b, 0), Arg::Bytes(pod_bytes(&mu))],
            (MERGED.div_ceil(256), mt, 1),
            256,
        );
        b.tag("vision.proj_linear1_gelu");
        gemm(&b, w, self.l1, Some(self.l1_b), (&merged, 0), (&p1, 0), None, mt, Act::GeluErf, true)?;
        b.tag("vision.proj_linear2");
        gemm(&b, w, self.l2, Some(self.l2_b), (&p1, 0), (&out, 0), None, mt, Act::None, true)?;
        submit(b)?;
        Ok(VisionRun { pending, out, mt, token_offsets, gpu_s })
    }
}

/// Committed vision work; `wait` reads back the image-token embeddings.
pub struct VisionRun {
    pending: Vec<crate::sys::Pending>,
    out: Buf,
    mt: usize,
    token_offsets: Vec<usize>,
    gpu_s: f64,
}

impl VisionRun {
    pub fn wait(self) -> Result<VisionOutput, EngineError> {
        let mut gpu_s = self.gpu_s;
        let mut err = None;
        for p in self.pending {
            match p.wait() {
                Ok(t) => gpu_s += t,
                Err(e) => err = Some(e),
            }
        }
        if let Some(e) = err {
            return Err(e.into());
        }
        Ok(VisionOutput {
            tokens: read_buf::<u16>(&self.out, 0, self.mt * OUT),
            token_offsets: self.token_offsets,
            gpu_seconds: gpu_s,
        })
    }
}

pub fn to_f32(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&x| crate::num::bf16_to_f32(x)).collect()
}
