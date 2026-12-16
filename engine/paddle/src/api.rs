//! Public entry point: OCR of a job of block crops.
//!
//! `read_crops` takes every crop of a job (encoded PNG/JPEG bytes or raw
//! RGB8, each with an optional output-length hint), splits them into batches
//! that fit a memory budget, and returns one result per crop in input order.
//! A crop that fails (undecodable image) fails alone.
//!
//! Pipeline per batch: decode + preprocess on CPU threads, vision tower and
//! projector on the GPU's second queue, then packed prefill and batched greedy
//! decode on the main queue. With `overlap`, the vision work of batch k+1 is
//! committed before the decode of batch k starts, so the two run side by side,
//! and the CPU preprocessing of batch k+2 runs on a thread meanwhile.
//!
//! Length hints and the truncation rule: a hint only sizes the KV cache and
//! orders crops into batches; it never stops generation. A crop that reaches
//! its hint before end-of-sequence has its cache moved to a larger region and
//! continues, so its tokens are the same with any hint. Generation stops at
//! end-of-sequence or at `MAX_NEW` (512, the model's limit) new tokens; a crop
//! that reaches 512 without end-of-sequence is returned as
//! `ReadError::Truncated` carrying the text read so far.
//!
//! Determinism: every kernel computes each crop's rows independently of the
//! other rows of its batch (no cross-row reductions, fixed summation order),
//! so a crop's tokens do not depend on which batch it lands in.

use crate::Engine;
use crate::preprocess::{Patches, Rgb, check_source_dims, decode_image, image_dims, preprocess, target_size};
use crate::sys::Queue;
use crate::text::{DecodeOpts, MAX_NEW, SeqSpec};
use crate::vision::{EngineError, Vision};
use std::time::Instant;

/// Pixels of one crop.
#[derive(Clone)]
pub enum CropImage {
    /// PNG or JPEG file bytes (binary PPM is accepted too).
    Encoded(Vec<u8>),
    /// 8-bit RGB, rows top to bottom, `width * height * 3` bytes.
    Rgb8 { width: usize, height: usize, data: Vec<u8> },
}

#[derive(Clone)]
pub struct Crop {
    pub image: CropImage,
    /// Upper estimate of the crop's output length in tokens (sizes the KV
    /// cache; never limits the output).
    pub max_tokens: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct ReadOptions {
    /// Bound on the engine's GPU memory: mapped weights plus the buffers of
    /// the batches in flight (default 8 GiB). Jobs larger than this are split
    /// into batches automatically.
    pub memory_budget: usize,
    /// Upper bound on crops per batch (decode rows per step).
    pub max_batch_crops: usize,
    /// Run the vision work of the next batch during the decode of the current one.
    pub overlap: bool,
    pub decode: DecodeOpts,
    /// Override the model's `min_pixels` / `max_pixels` (the defaults are the
    /// model's preprocessor values, which the reference uses; `paddle-serve`
    /// passes a request's `min_pixels`, `paddle-read` both).
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    /// Cap each crop at `scale^2` of its own pixel count
    /// (e.g. 2/3 renders 300 dpi text as if scanned at 200 dpi). `min_pixels`
    /// still applies after the cap, so small crops keep the size they get
    /// with no scale (at least `min_pixels`, whole 28 px cells).
    pub pixel_scale: Option<f64>,
    /// CPU threads for decode + preprocessing (0: all cores).
    pub threads: usize,
}

impl Default for ReadOptions {
    fn default() -> Self {
        ReadOptions {
            memory_budget: 8 << 30,
            max_batch_crops: 64,
            overlap: true,
            decode: DecodeOpts::default(),
            min_pixels: None,
            max_pixels: None,
            pixel_scale: None,
            threads: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadError {
    /// The crop's bytes could not be decoded, or its pixel buffer is malformed.
    Image(String),
    /// 512 new tokens without end-of-sequence; `text` is what was read.
    Truncated { text: String },
    /// GPU or engine failure for the batch this crop was in.
    Engine(String),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::Image(e) => write!(f, "image: {e}"),
            ReadError::Truncated { text } => write!(f, "truncated at {MAX_NEW} tokens ({} bytes read)", text.len()),
            ReadError::Engine(e) => write!(f, "engine: {e}"),
        }
    }
}
impl std::error::Error for ReadError {}

/// Where the time of a `read_crops` call went (seconds; GPU figures are GPU
/// execution time, which overlaps when `overlap` is on).
#[derive(Clone, Debug, Default)]
pub struct ReadStats {
    pub wall: f64,
    /// CPU decode + preprocessing, summed over batches (wall time of the
    /// threads that did it; overlapped with GPU work after the first batch).
    pub preprocess: f64,
    pub vision_gpu: f64,
    pub prefill_gpu: f64,
    pub decode_gpu: f64,
    /// Wall time waiting for vision results (not hidden behind decode).
    pub vision_wait: f64,
    pub batches: usize,
    pub crops: usize,
    pub patches: usize,
    pub new_tokens: usize,
    pub decode_steps: usize,
    pub regrows: usize,
}

/// Load the engine from the default model directory and read `crops`.
/// Prefer `Engine::read_crops` to reuse a loaded engine across jobs.
pub fn read_crops(crops: &[Crop], opts: &ReadOptions) -> Vec<Result<String, ReadError>> {
    match Engine::load(&crate::default_model_dir()) {
        Ok(eng) => eng.read_crops(crops, opts),
        Err(e) => crops.iter().map(|_| Err(ReadError::Engine(e.to_string()))).collect(),
    }
}

/// A crop after planning: its index, size and KV reservation.
struct Planned {
    idx: usize,
    patches: usize,
    reserve: usize,
}

/// New-token KV slots for a hint: the hint plus a quarter and 8 tokens of
/// slack (hints are estimates), at most `MAX_NEW`; no hint: `MAX_NEW`.
pub fn reserve_for(hint: Option<usize>) -> usize {
    hint.map_or(MAX_NEW, |h| (h + h / 4 + 8).min(MAX_NEW))
}

/// Result of decoding and preprocessing one crop.
type Prepped = Result<Patches, ReadError>;

fn crop_rgb(c: &Crop) -> Result<Rgb, ReadError> {
    match &c.image {
        CropImage::Encoded(b) => decode_image(b).map_err(ReadError::Image),
        CropImage::Rgb8 { width, height, data } => {
            check_source_dims(*width, *height).map_err(ReadError::Image)?;
            if width.checked_mul(*height).and_then(|n| n.checked_mul(3)) != Some(data.len()) {
                return Err(ReadError::Image(format!("RGB8 buffer of {} bytes for {width}x{height}", data.len())));
            }
            Ok(Rgb { width: *width, height: *height, data: data.clone() })
        }
    }
}

/// The crop's size, from the header for encoded bytes; an error for a size
/// outside `check_source_dims` (nothing is decoded or allocated for it).
fn crop_dims(c: &Crop) -> Result<(usize, usize), ReadError> {
    let (w, h) = match &c.image {
        CropImage::Encoded(b) => image_dims(b).map_err(ReadError::Image)?,
        CropImage::Rgb8 { width, height, .. } => (*width, *height),
    };
    check_source_dims(w, h).map_err(ReadError::Image)?;
    Ok((w, h))
}

impl Engine {
    fn pre_cfg(&self, opts: &ReadOptions) -> crate::config::Preprocess {
        let mut p = self.cfg.pre.clone();
        if let Some(v) = opts.min_pixels {
            p.min_pixels = v;
        }
        if let Some(v) = opts.max_pixels {
            p.max_pixels = v;
        }
        p
    }

    /// Resize bounds for one crop of `w` x `h` pixels.
    fn crop_pre(pre: &crate::config::Preprocess, opts: &ReadOptions, w: usize, h: usize) -> crate::config::Preprocess {
        let mut p = pre.clone();
        if let Some(s) = opts.pixel_scale {
            p.max_pixels = p.max_pixels.min((w as f64 * h as f64 * s * s).round() as usize).max(1);
        }
        p
    }

    /// OCR of every crop of a job; one result per crop, in input order.
    pub fn read_crops(&self, crops: &[Crop], opts: &ReadOptions) -> Vec<Result<String, ReadError>> {
        self.read_crops_with_stats(crops, opts).0
    }

    pub fn read_crops_with_stats(&self, crops: &[Crop], opts: &ReadOptions) -> (Vec<Result<String, ReadError>>, ReadStats) {
        let t0 = Instant::now();
        let mut stats = ReadStats { crops: crops.len(), ..Default::default() };
        let mut results: Vec<Option<Result<String, ReadError>>> = vec![None; crops.len()];
        let pre = self.pre_cfg(opts);

        // ---- Plan: patch counts from image headers, KV reservation from hints.
        let mut planned = Vec::with_capacity(crops.len());
        for (idx, c) in crops.iter().enumerate() {
            match crop_dims(c) {
                Ok((w, h)) => {
                    let p = Self::crop_pre(&pre, opts, w, h);
                    match target_size(h, w, p.min_pixels, p.max_pixels) {
                        Ok((rh, rw)) => {
                            planned.push(Planned { idx, patches: (rh / 14) * (rw / 14), reserve: reserve_for(c.max_tokens) });
                        }
                        Err(e) => results[idx] = Some(Err(ReadError::Image(e))),
                    }
                }
                Err(e) => results[idx] = Some(Err(e)),
            }
        }
        let batches = self.plan_batches(planned, opts);
        stats.batches = batches.len();

        // ---- Run, with the next batch's vision overlapping this batch's decode.
        let threads = if opts.threads == 0 { std::thread::available_parallelism().map_or(4, |n| n.get()) } else { opts.threads };
        let prep = |batch: &[Planned]| -> (Vec<Prepped>, f64) {
            let t = Instant::now();
            let out = parallel_map(batch, threads, |p| {
                crop_rgb(&crops[p.idx]).and_then(|img| {
                    preprocess(&img, &Self::crop_pre(&pre, opts, img.width, img.height)).map_err(ReadError::Image)
                })
            });
            (out, t.elapsed().as_secs_f64())
        };
        if batches.is_empty() {
            stats.wall = t0.elapsed().as_secs_f64();
            return (
                results.into_iter().map(|r| r.unwrap_or_else(|| Err(ReadError::Engine("not scheduled".into())))).collect(),
                stats,
            );
        }
        // Commit the vision work of batch k (preprocessed): grids or errors per
        // crop, and the pending GPU run for the decodable ones.
        let start = |k: usize, prepped: Vec<Prepped>| {
            let mut ok = Vec::new();
            let grids: Vec<Result<crate::preprocess::Grid, ReadError>> = prepped
                .into_iter()
                .map(|p| {
                    p.map(|patches| {
                        let g = patches.grid;
                        ok.push(patches);
                        g
                    })
                })
                .collect();
            let run = if ok.is_empty() {
                Err(EngineError("no decodable crops".into()))
            } else {
                self.vision.encode_on(&self.gpu, &self.weights, &ok, None, Queue::Second)
            };
            (k, grids, run)
        };
        std::thread::scope(|sc| {
            let (prep, batches) = (&prep, &batches);
            let spawn_prep = |j: usize| (j < batches.len()).then(|| sc.spawn(move || prep(&batches[j])));
            let (p0, s0) = prep(&batches[0]);
            stats.preprocess += s0;
            let mut inflight = Some(start(0, p0));
            let mut next_prep = spawn_prep(1);
            // Join the next batch's preprocessing, commit its vision work and
            // start preprocessing the one after.
            let advance = |k: usize, next_prep: &mut Option<_>, stats: &mut ReadStats| {
                let h: std::thread::ScopedJoinHandle<'_, (Vec<Prepped>, f64)> = next_prep.take()?;
                let (p, s) = h.join().unwrap_or_else(|_| (Vec::new(), 0.0));
                stats.preprocess += s;
                *next_prep = spawn_prep(k + 2);
                Some(start(k + 1, p))
            };
            while let Some((k, grids, run)) = inflight.take() {
                let tw = Instant::now();
                let vis = run.and_then(crate::vision::VisionRun::wait);
                stats.vision_wait += tw.elapsed().as_secs_f64();
                if opts.overlap {
                    inflight = advance(k, &mut next_prep, &mut stats);
                }
                self.finish_batch(&batches[k], grids, vis, &opts.decode, &mut results, &mut stats);
                if !opts.overlap {
                    inflight = advance(k, &mut next_prep, &mut stats);
                }
            }
        });
        stats.wall = t0.elapsed().as_secs_f64();
        let out = results.into_iter().map(|r| r.unwrap_or_else(|| Err(ReadError::Engine("crop not scheduled".into())))).collect();
        (out, stats)
    }

    /// Sort by reservation (long outputs together, so short crops do not wait
    /// on long ones), then fill batches up to `max_batch_crops` and half the
    /// memory left after the weights (two batches are in flight with overlap).
    fn plan_batches(&self, mut planned: Vec<Planned>, opts: &ReadOptions) -> Vec<Vec<Planned>> {
        planned.sort_by(|a, b| b.reserve.cmp(&a.reserve).then(a.idx.cmp(&b.idx)));
        // Mapped weights, the dequantised position table and slack.
        let fixed = self.weights.mapped_len() + (64 << 20);
        let per_batch = opts.memory_budget.saturating_sub(fixed) / if opts.overlap { 2 } else { 1 };
        let mut out: Vec<Vec<Planned>> = Vec::new();
        let mut cur: Vec<Planned> = Vec::new();
        let cost = |b: &[Planned]| -> usize {
            let patches: usize = b.iter().map(|p| p.patches).sum();
            let specs: Vec<SeqSpec> = b
                .iter()
                .map(|p| SeqSpec { grid: crate::preprocess::Grid { gh: 2, gw: p.patches / 2 }, reserve: p.reserve })
                .collect();
            // CPU patches of the batch being prepared + the larger GPU phase.
            patches * crate::vision::KPATCH * 2 + Vision::bytes_for(patches).max(self.text.bytes_for(&specs))
        };
        for p in planned {
            cur.push(p);
            if cur.len() > 1 && (cur.len() > opts.max_batch_crops || cost(&cur) > per_batch) {
                let last = cur.pop().expect("non-empty");
                out.push(std::mem::take(&mut cur));
                cur.push(last);
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
        out
    }

    fn finish_batch(
        &self,
        batch: &[Planned],
        grids: Vec<Result<crate::preprocess::Grid, ReadError>>,
        vis: Result<crate::vision::VisionOutput, EngineError>,
        dopts: &DecodeOpts,
        results: &mut [Option<Result<String, ReadError>>],
        stats: &mut ReadStats,
    ) {
        let tok = &self.tokenizer;
        let mut specs = Vec::new();
        let mut owners = Vec::new();
        for (p, r) in batch.iter().zip(grids) {
            match r {
                Ok(grid) => {
                    stats.patches += grid.patches();
                    specs.push(SeqSpec { grid, reserve: p.reserve });
                    owners.push(p.idx);
                }
                Err(e) => results[p.idx] = Some(Err(e)),
            }
        }
        if specs.is_empty() {
            return;
        }
        let gen_out = vis.and_then(|v| {
            stats.vision_gpu += v.gpu_seconds;
            self.text.generate(&self.gpu, &self.weights, &specs, &v.tokens, dopts, false)
        });
        match gen_out {
            Ok(g) => {
                stats.prefill_gpu += g.prefill_gpu_s;
                stats.decode_gpu += g.decode_gpu_s;
                stats.decode_steps += g.decode_steps;
                stats.regrows += g.regrows;
                for ((idx, toks), trunc) in owners.iter().zip(&g.tokens).zip(&g.truncated) {
                    stats.new_tokens += toks.len();
                    let text = tok.decode(toks);
                    results[*idx] = Some(if *trunc { Err(ReadError::Truncated { text }) } else { Ok(text) });
                }
            }
            Err(e) => {
                for idx in owners {
                    results[idx] = Some(Err(ReadError::Engine(e.0.clone())));
                }
            }
        }
    }
}

/// Map `f` over `items` on up to `threads` scoped threads, keeping order.
fn parallel_map<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let chunk = items.len().div_ceil(threads.max(1)).max(1);
    std::thread::scope(|sc| {
        let handles: Vec<_> = items.chunks(chunk).map(|c| sc.spawn(|| c.iter().map(&f).collect::<Vec<R>>())).collect();
        handles.into_iter().flat_map(|h| h.join().expect("preprocess thread panicked")).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_from_hint() {
        assert_eq!(reserve_for(None), MAX_NEW);
        assert_eq!(reserve_for(Some(0)), 8);
        assert_eq!(reserve_for(Some(40)), 58);
        assert_eq!(reserve_for(Some(500)), MAX_NEW);
    }

    #[test]
    fn bad_crops_are_image_errors() {
        let bad = Crop { image: CropImage::Encoded(b"GIF89a".to_vec()), max_tokens: None };
        assert!(matches!(crop_dims(&bad), Err(ReadError::Image(_))));
        let short = Crop { image: CropImage::Rgb8 { width: 4, height: 4, data: vec![0; 47] }, max_tokens: None };
        assert!(matches!(crop_rgb(&short), Err(ReadError::Image(_))));
        let empty = Crop { image: CropImage::Rgb8 { width: 0, height: 4, data: vec![] }, max_tokens: None };
        assert!(matches!(crop_dims(&empty), Err(ReadError::Image(_))));
    }

    #[test]
    fn scaled_small_crops_plan_like_unscaled_ones() {
        let base = crate::config::Preprocess { min_pixels: 112896, max_pixels: 1003520, mean: [0.5; 3], std: [0.5; 3] };
        for (w, h, want) in [(145, 49, (196, 588)), (435, 53, (140, 980))] {
            for s in [0.5, 0.25] {
                let opts = ReadOptions { pixel_scale: Some(s), ..ReadOptions::default() };
                let p = Engine::crop_pre(&base, &opts, w, h);
                assert_eq!(target_size(h, w, p.min_pixels, p.max_pixels), Ok(want), "{w}x{h} at scale {s}");
            }
        }
    }

    #[test]
    fn absurd_bounds_give_no_target() {
        let base = crate::config::Preprocess { min_pixels: usize::MAX, max_pixels: 1003520, mean: [0.5; 3], std: [0.5; 3] };
        let p = Engine::crop_pre(&base, &ReadOptions::default(), 145, 49);
        assert!(target_size(49, 145, p.min_pixels, p.max_pixels).is_err());
    }

    #[test]
    fn parallel_map_keeps_order() {
        let v: Vec<usize> = (0..103).collect();
        assert_eq!(parallel_map(&v, 7, |x| x * 2), v.iter().map(|x| x * 2).collect::<Vec<_>>());
    }
}
