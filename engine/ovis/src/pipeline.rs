//! Whole-job entry point: page images in, page text out.
//!
//! Pages are ordered by patch grid (grids in order of first appearance,
//! input order within a grid) and run in waves of at most `decode_rows`
//! pages, which may span grids. Each wave is encoded in chunks of at most
//! `batch` pages of one grid (vision encoder, embedding, text prefill into
//! the page's own decode slot), then all its pages are decoded together with
//! greedy argmax whatever their grids: a decode row carries its own prompt
//! length and position. CPU work for the next chunk (JPEG/PNG decode,
//! resize, patchify) runs on worker threads while the GPU works on the
//! current one.
//!
//! A page's text does not depend on which other pages share its job, chunk
//! or wave (see the batch-invariance note in `kernels/text.metal`).

use std::collections::{HashMap, VecDeque};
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

/// The prompt of one grid: ids, the `[3][l]` MRoPE table, and the position
/// of the first generated token.
struct Prompt {
    grid: Grid,
    ids: Vec<i32>,
    posid: Vec<i32>,
    next_pos: i32,
}

impl Prompt {
    fn new(grid: Grid) -> Prompt {
        let ids = prompt::ids(grid.tokens());
        let (posid, _) = prompt::mrope_positions(grid.height / 2, grid.width / 2);
        let posid = posid.concat();
        let next_pos = posid[3 * ids.len() - 1] + 1;
        Prompt { grid, ids, posid, next_pos }
    }
}

/// Vision and prefill buffers by pages per chunk, for the one grid being encoded.
#[derive(Default)]
struct EncodeBufs {
    grid: Option<Grid>,
    by_pages: HashMap<usize, (VisionBatch, PrefillBuf)>,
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
        // Group by grid, keeping input order within a group. The grid sizes
        // the prompt and the GPU buffers, so it comes from checked header
        // dimensions: a page over the size or aspect limits fails alone here,
        // before anything is decoded or allocated for it.
        let mut groups: Vec<(Grid, Vec<usize>)> = Vec::new();
        for (i, b) in images.iter().enumerate() {
            let grid = preprocess::header_dims(b).and_then(|(h, w)| Grid::checked(h, w, opts.min_pixels, opts.max_pixels));
            match grid {
                Ok(g) => match groups.iter_mut().find(|(gg, _)| *gg == g) {
                    Some((_, v)) => v.push(i),
                    None => groups.push((g, vec![i])),
                },
                Err(e) => out[i] = Some(Err(Error::Image(e))),
            }
        }
        // Queue grid by grid; vision and prefill run per grid, decode waves may span grids.
        let queue: VecDeque<(Grid, usize)> = groups.iter().flat_map(|(g, idx)| idx.iter().map(move |&i| (*g, i))).collect();
        if !queue.is_empty() {
            let prompts: Vec<Prompt> = groups.iter().map(|(g, _)| Prompt::new(*g)).collect();
            self.run(images, &prompts, queue, opts, &mut out, &mut tm);
        }
        tm.total = t0.elapsed().as_secs_f64();
        (out.into_iter().map(|o| o.unwrap_or_else(|| Err(Error::Engine("page not processed".into())))).collect(), tm)
    }

    fn page_limit(&self, opts: &ReadOptions, i: usize) -> usize {
        let hint = opts.page_max_tokens.as_ref().and_then(|v| v.get(i)).copied().unwrap_or(opts.max_tokens);
        hint.clamp(1, opts.max_tokens.max(1))
    }

    /// Reads the pages of `queue` (grid, input index; grouped by grid) in
    /// waves of at most `decode_rows` pages that may span grids. One set of
    /// decode slots serves the whole job, sized for the longest prompt and
    /// the largest token limit. A failed GPU step fails the pages of the
    /// grids it involved that have no result yet (an encoding step: its
    /// grid; a decode: every grid with a row in the wave), in this wave and
    /// still queued; the other grids carry on.
    fn run(
        &self,
        images: &[&[u8]],
        prompts: &[Prompt],
        mut queue: VecDeque<(Grid, usize)>,
        opts: &ReadOptions,
        out: &mut [Option<Result<PageText, Error>>],
        tm: &mut Timings,
    ) {
        let m = &self.model;
        let prompt_of = |g: Grid| prompts.iter().find(|p| p.grid == g).expect("a prompt for every grid");
        let batch = opts.batch.max(1);
        let rows = opts.decode_rows.max(1).min(queue.len());
        let max_l = prompts.iter().map(|p| p.ids.len()).max().unwrap_or(0);
        let max_limit = queue.iter().map(|&(_, i)| self.page_limit(opts, i)).max().unwrap_or(1);
        let slots = Slots::new(&m.gpu, rows, max_l + max_limit + 1);
        let db: DecodeBuf = m.text.decode_buf(&m.gpu, rows, slots.cap);
        let mut bufs = EncodeBufs::default();
        let limits = (opts.min_pixels, opts.max_pixels);
        while !queue.is_empty() {
            let wave: Vec<(Grid, usize)> = queue.drain(..rows.min(queue.len())).collect();
            // Chunks of at most `batch` consecutive pages of one grid.
            let mut chunks: Vec<(Grid, Vec<usize>)> = Vec::new();
            for &(g, i) in &wave {
                match chunks.last_mut() {
                    Some((cg, c)) if *cg == g && c.len() < batch => c.push(i),
                    _ => chunks.push((g, vec![i])),
                }
            }
            // (grid, page, row); slots are numbered in encoding order within the wave.
            let mut decode_rows: Vec<(Grid, usize, RowInit)> = Vec::new();
            let mut failed: Vec<(Grid, Error)> = Vec::new();
            let mut next_slot = 0usize;
            std::thread::scope(|s| {
                let spawn = |k: usize| {
                    let (g, idx) = (chunks[k].0, chunks[k].1.as_slice());
                    s.spawn(move || prepare(images, idx, g, limits))
                };
                let mut pending = Some(spawn(0));
                for (k, &(grid, _)) in chunks.iter().enumerate() {
                    let tw = Instant::now();
                    let joined = pending.take().expect("chunk in preparation").join();
                    tm.prep_wait += tw.elapsed().as_secs_f64();
                    if k + 1 < chunks.len() {
                        pending = Some(spawn(k + 1));
                    }
                    if failed.iter().any(|(g, _)| *g == grid) {
                        continue;
                    }
                    let Ok(prep) = joined else {
                        failed.push((grid, Error::Engine("preprocessing thread panicked".into())));
                        decode_rows.retain(|r| r.0 != grid);
                        continue;
                    };
                    tm.cpu_prep += prep.secs;
                    for (i, e) in prep.failed {
                        out[i] = Some(Err(e));
                    }
                    if prep.pages.is_empty() {
                        continue;
                    }
                    let p = prompt_of(grid);
                    let base = next_slot;
                    next_slot += prep.pages.len();
                    match self.encode(p, &prep.pixels, prep.pages.len(), &mut bufs, &slots, base, tm) {
                        Ok(first) => {
                            for (k, &page) in prep.pages.iter().enumerate() {
                                let max_tokens = self.page_limit(opts, page);
                                let row = RowInit { slot: base + k, first: first[k], len: p.ids.len(), pos: p.next_pos, max_tokens };
                                decode_rows.push((grid, page, row));
                            }
                        }
                        Err(e) => {
                            failed.push((grid, e));
                            decode_rows.retain(|r| r.0 != grid);
                        }
                    }
                }
            });
            for (g, e) in &failed {
                fail_grid(*g, e, &wave, &mut queue, out);
            }
            if decode_rows.is_empty() {
                continue;
            }
            let inits: Vec<RowInit> = decode_rows.iter().map(|r| r.2).collect();
            let (toks, st) = match m.text.decode(&m.gpu, &m.weights, &slots, &db, &inits) {
                Ok(r) => r,
                Err(e) => {
                    let e = Error::Engine(e);
                    for &(g, _, _) in &decode_rows {
                        fail_grid(g, &e, &wave, &mut queue, out);
                    }
                    continue;
                }
            };
            tm.decode_gpu += st.gpu_s;
            tm.decode_wall += st.wall_s;
            tm.decode_steps += st.steps;
            let td = Instant::now();
            for (&(_, page, _), t) in decode_rows.iter().zip(toks) {
                tm.out_tokens += t.len();
                let stopped = t.last().is_some_and(|x| crate::text::STOP.contains(x));
                let body: Vec<i32> = t.iter().copied().filter(|x| !crate::text::STOP.contains(x)).collect();
                let raw = self.detok.decode(&body);
                let text = if opts.postprocess { tokenizer::postprocess(&raw, true) } else { raw.clone() };
                out[page] = Some(Ok(PageText { text, raw, tokens: t, stopped }));
            }
            tm.detok += td.elapsed().as_secs_f64();
        }
    }

    /// Vision encoder, embedding and prefill of one chunk of `n` pages of
    /// `p.grid` (patchified `pixels`) into decode slots `base..base + n`;
    /// returns each page's first output token. Prefill writes only those
    /// slots, so rows already prefilled for the wave keep their state.
    #[allow(clippy::too_many_arguments)]
    fn encode(&self, p: &Prompt, pixels: &[f32], n: usize, bufs: &mut EncodeBufs, slots: &Slots, base: usize, tm: &mut Timings) -> Result<Vec<i32>, Error> {
        let m = &self.model;
        let eng = Error::Engine;
        if bufs.grid != Some(p.grid) {
            // Grids come in order, so each grid's buffers are made once per job.
            bufs.by_pages.clear();
            bufs.grid = Some(p.grid);
        }
        let (vb, pb) = &*bufs.by_pages.entry(n).or_insert_with(|| (m.vision.batch(&m.gpu, p.grid, n), m.text.prefill_buf(&m.gpu, n, &p.posid)));
        let vt = m.vision.encode(&m.gpu, &m.weights, vb, pixels, None).map_err(eng)?;
        tm.vision += vt.patch_embed + vt.blocks + vt.merger;
        tm.embed += m.vision.embed_to(&m.gpu, &m.weights, vb, &p.ids, prompt::PREFIX.len(), &pb.h).map_err(eng)?;
        let slot_ids: Vec<usize> = (base..base + n).collect();
        let (first, secs) = m.text.prefill(&m.gpu, &m.weights, pb, slots, &slot_ids, None).map_err(eng)?;
        tm.prefill += secs;
        Ok(first)
    }
}

/// Fails every page of grid `g` without a result, in `wave` and in `queue`,
/// with `e`, and drops the grid's pages from the queue.
fn fail_grid(g: Grid, e: &Error, wave: &[(Grid, usize)], queue: &mut VecDeque<(Grid, usize)>, out: &mut [Option<Result<PageText, Error>>]) {
    for &(pg, i) in wave.iter().chain(queue.iter()) {
        if pg == g && out[i].is_none() {
            out[i] = Some(Err(e.clone()));
        }
    }
    queue.retain(|&(pg, _)| pg != g);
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
