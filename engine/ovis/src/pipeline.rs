//! Whole-job entry point: page images in, page text out.
//!
//! Pages are grouped by patch grid (a job's scans normally share one size).
//! Within a group, pages run in waves of at most `decode_rows`: each wave is
//! encoded `batch` pages at a time (vision encoder, embedding, text prefill
//! into the page's decode slot), then all its pages are decoded together
//! with greedy argmax. CPU work for the next chunk (JPEG/PNG decode, resize,
//! patchify) runs on worker threads while the GPU works on the current one.
//!
//! A page's text does not depend on which other pages share its job, chunk
//! or wave (see the batch-invariance note in `kernels/text.metal`).

use std::collections::HashMap;
use std::time::Instant;

use crate::preprocess::{self, Grid, PATCH_DIM, Rgb8};
use crate::text::{DecodeBuf, PrefillBuf, RowInit, Slots};
use crate::tokenizer::{self, Detokenizer};
use crate::vision::VisionBatch;
use crate::{Model, prompt};

/// Why a page produced no text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The image bytes could not be decoded.
    Image(String),
    /// Model loading or GPU execution failed.
    Engine(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Image(e) => write!(f, "image: {e}"),
            Error::Engine(e) => write!(f, "engine: {e}"),
        }
    }
}

impl std::error::Error for Error {}

#[derive(Debug, Clone)]
pub struct ReadOptions {
    /// Resize limits (model card: 448^2 .. 2880^2).
    pub min_pixels: usize,
    pub max_pixels: usize,
    /// Output token limit per page, the first token included (card: 16384).
    pub max_tokens: usize,
    /// Optional per-page limits (same order as the images); each is capped by `max_tokens`.
    pub page_max_tokens: Option<Vec<usize>>,
    /// Pages per vision + prefill batch.
    pub batch: usize,
    /// Pages decoded together (decode slots).
    pub decode_rows: usize,
    /// Apply the model card's post-processing (strip, drop image-tag
    /// paragraphs, trim a truncated trailing repeat).
    pub postprocess: bool,
}

impl Default for ReadOptions {
    fn default() -> Self {
        ReadOptions {
            min_pixels: preprocess::MIN_PIXELS,
            max_pixels: preprocess::MAX_PIXELS,
            max_tokens: 16384,
            page_max_tokens: None,
            batch: 1,
            decode_rows: 16,
            postprocess: true,
        }
    }
}

/// One page's output.
#[derive(Debug, Clone)]
pub struct PageText {
    /// Final text (post-processed if requested).
    pub text: String,
    /// Raw detokenised output (stop token removed).
    pub raw: String,
    /// Output tokens including the stop token.
    pub tokens: Vec<i32>,
    /// Ended on a stop token (false: hit its token limit).
    pub stopped: bool,
}

/// Seconds per phase for a whole job. GPU phases are summed command-buffer
/// GPU times; `cpu_prep` is the CPU time of decode + resize + patchify
/// (overlapped with GPU work except for the first chunk); `total` is wall.
#[derive(Debug, Default, Clone, Copy)]
pub struct Timings {
    pub pages: usize,
    pub cpu_prep: f64,
    pub prep_wait: f64,
    pub vision: f64,
    pub embed: f64,
    pub prefill: f64,
    pub decode_gpu: f64,
    pub decode_wall: f64,
    pub detok: f64,
    pub total: f64,
    pub out_tokens: usize,
    pub decode_steps: usize,
}

/// Loaded model plus detokeniser; reuse across jobs.
pub struct Engine {
    pub model: Model,
    pub detok: Detokenizer,
}

/// CPU-side result for one chunk: patchified pixels of the pages that decoded.
struct Prepared {
    pages: Vec<usize>,
    pixels: Vec<f32>,
    failed: Vec<(usize, Error)>,
    secs: f64,
}

fn prepare(images: &[&[u8]], idx: &[usize], grid: Grid, limits: (usize, usize)) -> Prepared {
    let t = Instant::now();
    let per = grid.patches() * PATCH_DIM;
    let decoded: Vec<Result<Rgb8, String>> = std::thread::scope(|s| {
        let hs: Vec<_> = idx.iter().map(|&i| s.spawn(move || Rgb8::decode(images[i]))).collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("decoder panicked".into()))).collect()
    });
    let mut pages = Vec::new();
    let mut imgs = Vec::new();
    let mut failed = Vec::new();
    for (&i, d) in idx.iter().zip(decoded) {
        match d {
            Ok(img) if Grid::for_image(img.height, img.width, limits.0, limits.1) == grid => {
                pages.push(i);
                imgs.push(img);
            }
            Ok(img) => failed.push((i, Error::Image(format!("decoded size {}x{} differs from the header's", img.width, img.height)))),
            Err(e) => failed.push((i, Error::Image(e))),
        }
    }
    let mut pixels = vec![0f32; pages.len() * per];
    std::thread::scope(|s| {
        for (img, out) in imgs.iter().zip(pixels.chunks_mut(per)) {
            s.spawn(move || preprocess::patchify(img, grid, out));
        }
    });
    Prepared { pages, pixels, failed, secs: t.elapsed().as_secs_f64() }
}

/// Image dimensions from the header only, (height, width).
fn dims(bytes: &[u8]) -> Result<(usize, usize), String> {
    let r = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().map_err(|e| format!("{e}"))?;
    let (w, h) = r.into_dimensions().map_err(|e| format!("{e}"))?;
    Ok((h as usize, w as usize))
}

impl Engine {
    pub fn load(dir: &std::path::Path) -> Result<Engine, Error> {
        let model = Model::load(dir).map_err(Error::Engine)?;
        let detok = Detokenizer::load(dir).map_err(Error::Engine)?;
        Ok(Engine { model, detok })
    }

    /// Text of each page (JPEG or PNG bytes), in input order.
    pub fn read_pages(&self, images: &[&[u8]], opts: &ReadOptions) -> Vec<Result<String, Error>> {
        self.read_pages_timed(images, opts).0.into_iter().map(|r| r.map(|p| p.text)).collect()
    }

    pub fn read_pages_timed(&self, images: &[&[u8]], opts: &ReadOptions) -> (Vec<Result<PageText, Error>>, Timings) {
        let t0 = Instant::now();
        let mut tm = Timings { pages: images.len(), ..Timings::default() };
        let mut out: Vec<Option<Result<PageText, Error>>> = vec![None; images.len()];
        // Group by grid, keeping input order within a group.
        let mut groups: Vec<(Grid, Vec<usize>)> = Vec::new();
        for (i, b) in images.iter().enumerate() {
            match dims(b) {
                Ok((h, w)) => {
                    let g = Grid::for_image(h, w, opts.min_pixels, opts.max_pixels);
                    match groups.iter_mut().find(|(gg, _)| *gg == g) {
                        Some((_, v)) => v.push(i),
                        None => groups.push((g, vec![i])),
                    }
                }
                Err(e) => out[i] = Some(Err(Error::Image(e))),
            }
        }
        for (grid, idx) in &groups {
            if let Err(e) = self.run_group(images, *grid, idx, opts, &mut out, &mut tm) {
                for &i in idx {
                    if out[i].is_none() {
                        out[i] = Some(Err(e.clone()));
                    }
                }
            }
        }
        tm.total = t0.elapsed().as_secs_f64();
        (out.into_iter().map(|o| o.unwrap_or_else(|| Err(Error::Engine("page not processed".into())))).collect(), tm)
    }

    fn page_limit(&self, opts: &ReadOptions, i: usize) -> usize {
        let hint = opts.page_max_tokens.as_ref().and_then(|v| v.get(i)).copied().unwrap_or(opts.max_tokens);
        hint.clamp(1, opts.max_tokens.max(1))
    }

    fn run_group(
        &self,
        images: &[&[u8]],
        grid: Grid,
        idx: &[usize],
        opts: &ReadOptions,
        out: &mut [Option<Result<PageText, Error>>],
        tm: &mut Timings,
    ) -> Result<(), Error> {
        let m = &self.model;
        let eng = Error::Engine;
        let ids = prompt::ids(grid.tokens());
        let (posid, _) = prompt::mrope_positions(grid.height / 2, grid.width / 2);
        let posid = posid.concat();
        let l = ids.len();
        let next_pos = posid[3 * l - 1] + 1;
        let batch = opts.batch.max(1);
        let rows = opts.decode_rows.max(1).min(idx.len());
        let max_limit = idx.iter().map(|&i| self.page_limit(opts, i)).max().unwrap_or(1);
        let slots = Slots::new(&m.gpu, rows, l + max_limit + 1);
        let db: DecodeBuf = m.text.decode_buf(&m.gpu, rows, slots.cap);
        let mut vbs: HashMap<usize, (VisionBatch, PrefillBuf)> = HashMap::new();
        for wave in idx.chunks(rows) {
            let chunks: Vec<&[usize]> = wave.chunks(batch).collect();
            let mut decode_rows: Vec<(usize, RowInit)> = Vec::new();
            let mut next = 0usize;
            std::thread::scope(|s| -> Result<(), Error> {
                let limits = (opts.min_pixels, opts.max_pixels);
                let first = chunks[0];
                let mut pending = Some(s.spawn(move || prepare(images, first, grid, limits)));
                while let Some(h) = pending.take() {
                    let tw = Instant::now();
                    let prep = h.join().map_err(|_| eng("preprocessing thread panicked".into()))?;
                    tm.prep_wait += tw.elapsed().as_secs_f64();
                    next += 1;
                    if next < chunks.len() {
                        let c = chunks[next];
                        pending = Some(s.spawn(move || prepare(images, c, grid, limits)));
                    }
                    tm.cpu_prep += prep.secs;
                    for (i, e) in prep.failed {
                        out[i] = Some(Err(e));
                    }
                    let n = prep.pages.len();
                    if n == 0 {
                        continue;
                    }
                    let (vb, pb) = &*vbs.entry(n).or_insert_with(|| (m.vision.batch(&m.gpu, grid, n), m.text.prefill_buf(&m.gpu, n, &posid)));
                    let vt = m.vision.encode(&m.gpu, &m.weights, vb, &prep.pixels, None).map_err(eng)?;
                    tm.vision += vt.patch_embed + vt.blocks + vt.merger;
                    tm.embed += m.vision.embed_to(&m.gpu, &m.weights, vb, &ids, prompt::PREFIX.len(), &pb.h).map_err(eng)?;
                    let base = decode_rows.len();
                    let slot_ids: Vec<usize> = (base..base + n).collect();
                    let (first, secs) = m.text.prefill(&m.gpu, &m.weights, pb, &slots, &slot_ids, None).map_err(eng)?;
                    tm.prefill += secs;
                    for (k, &page) in prep.pages.iter().enumerate() {
                        let max_tokens = self.page_limit(opts, page);
                        decode_rows.push((page, RowInit { slot: base + k, first: first[k], len: l, pos: next_pos, max_tokens }));
                    }
                }
                Ok(())
            })?;
            if decode_rows.is_empty() {
                continue;
            }
            let inits: Vec<RowInit> = decode_rows.iter().map(|r| r.1).collect();
            let (toks, st) = m.text.decode(&m.gpu, &m.weights, &slots, &db, &inits).map_err(eng)?;
            tm.decode_gpu += st.gpu_s;
            tm.decode_wall += st.wall_s;
            tm.decode_steps += st.steps;
            let td = Instant::now();
            for ((page, _), t) in decode_rows.iter().zip(toks) {
                tm.out_tokens += t.len();
                let stopped = t.last().is_some_and(|x| crate::text::STOP.contains(x));
                let body: Vec<i32> = t.iter().copied().filter(|x| !crate::text::STOP.contains(x)).collect();
                let raw = self.detok.decode(&body);
                let text = if opts.postprocess { tokenizer::postprocess(&raw, true) } else { raw.clone() };
                out[*page] = Some(Ok(PageText { text, raw, tokens: t, stopped }));
            }
            tm.detok += td.elapsed().as_secs_f64();
        }
        Ok(())
    }
}

/// Convenience: loads the default model, reads `images`, drops the model.
/// For repeated jobs keep an [`Engine`] instead (load is about 0.1 s plus
/// kernel compilation).
pub fn read_pages(images: &[&[u8]], opts: &ReadOptions) -> Vec<Result<String, Error>> {
    match Engine::load(&crate::default_model_dir()) {
        Ok(e) => e.read_pages(images, opts),
        Err(e) => vec![Err(e); images.len()],
    }
}
