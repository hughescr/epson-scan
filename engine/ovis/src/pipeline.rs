//! Whole-job entry point: page images in, page text out.
//!
//! Pages are ordered by patch grid (grids in order of first appearance,
//! input order within a grid) and decoded together with greedy argmax
//! whatever their grids, in up to `decode_rows` rows (fewer where their KV
//! cache would exceed `kv_budget`, [`decode_rows`]): a decode row carries
//! its own prompt length and position. Pages are encoded in chunks of at
//! most `batch` pages of one grid (vision encoder, embedding, text prefill
//! into the page's own decode slot) as rows become free: a page that
//! finishes frees its row for the next page while the other rows carry on
//! (continuous batching). CPU work for the next chunk (JPEG/PNG decode,
//! resize, patchify) runs on a worker thread while the GPU works.
//!
//! A page's text does not depend on which other pages share its job, chunk
//! or decode steps (see the batch-invariance note in `kernels/text.metal`).

use std::time::Instant;

use crate::preprocess::{self, Grid, PATCH_DIM, Rgb8};
use crate::text::{DecodeBuf, Decoder, KV_BYTES_PER_POSITION, PrefillBuf, RowInit, Slots, StepError};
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

/// Default [`ReadOptions::kv_budget`]: 5 GiB, enough for 16 rows of the
/// largest grid (2880^2, prompt 8083) at the card's 16384-token limit:
/// 16 x (8083 + 16384 + 1) x 12 KiB = 4.48 GiB.
pub const DEFAULT_KV_BUDGET: usize = 5 << 30;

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
    /// Most pages decoded together (decode slots).
    pub decode_rows: usize,
    /// KV cache bytes the decode slots may hold: `n` rows for a job whose
    /// longest prompt is `l` and largest token limit `t` need
    /// `n * (l + t + 1) * 12 KiB` ([`kv_bytes`]). Rows are cut to fit
    /// ([`decode_rows`]); with one row over the budget, pages are still
    /// read, one at a time.
    pub kv_budget: usize,
    /// Apply the model card's post-processing (strip, drop image-tag
    /// paragraphs, trim a truncated trailing repeat).
    pub postprocess: bool,
    /// End a page whose output ends in this many tokens repeating with a
    /// period of at most [`repeat::MAX_PERIOD`](crate::repeat::MAX_PERIOD):
    /// a runaway, read as not stopped, as if it had hit its token limit
    /// ([`crate::repeat`]). 0: off.
    pub repeat_span: usize,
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
            kv_budget: DEFAULT_KV_BUDGET,
            postprocess: true,
            repeat_span: crate::repeat::SPAN,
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
/// GPU times; `cpu_prep` is the CPU time of decode + resize + patchify of
/// every chunk encoded (overlapped with GPU work except for the first
/// chunk); `prep_wait` is the time spent waiting for those preparations;
/// `total` is wall.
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
    /// Decode rows of the job ([`decode_rows`]).
    pub rows: usize,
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

/// KV cache bytes of `rows` decode slots of `cap` positions (saturating).
pub fn kv_bytes(rows: usize, cap: usize) -> usize {
    rows.saturating_mul(cap).saturating_mul(KV_BYTES_PER_POSITION)
}

/// Slot capacity a job of pages `(prompt length, token limit)` needs: its
/// longest prompt plus its largest limit plus one (decode writes the KV of
/// every token it feeds back, the last one included).
fn job_cap(pages: impl IntoIterator<Item = (usize, usize)>) -> usize {
    let (l, t) = pages.into_iter().fold((0, 0), |(l, t), (pl, pt)| (l.max(pl), t.max(pt)));
    l.saturating_add(t).saturating_add(1)
}

/// Decode rows for a job of `pages` pages whose slots hold `cap` positions:
/// at most `max_rows` and `pages`, and as many as fit `budget` ([`kv_bytes`]);
/// at least one, even if one slot alone exceeds the budget.
pub fn decode_rows(pages: usize, cap: usize, max_rows: usize, budget: usize) -> usize {
    let most = max_rows.min(pages).max(1);
    (1..=most).rev().find(|&r| kv_bytes(r, cap) <= budget).unwrap_or(1)
}

/// Chunks of at most `batch` consecutive pages of one grid.
fn chunks_of(queue: &[(Grid, usize)], batch: usize) -> Vec<(Grid, Vec<usize>)> {
    let mut chunks: Vec<(Grid, Vec<usize>)> = Vec::new();
    for &(g, i) in queue {
        match chunks.last_mut() {
            Some((cg, c)) if *cg == g && c.len() < batch => c.push(i),
            _ => chunks.push((g, vec![i])),
        }
    }
    chunks
}

/// Vision and prefill buffers of the one grid being encoded, sized for that
/// grid's largest chunk in the job and reused for its smaller chunks.
#[derive(Default)]
struct EncodeBufs {
    set: Option<(VisionBatch, PrefillBuf)>,
}

/// How far an encoding failure reaches.
enum Failure {
    /// The chunk's grid: its pages in this chunk and still queued.
    Grid(Error),
    /// The chunk's pages (an invalid prefill token).
    Chunk(Error),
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
        // Queue grid by grid; vision and prefill run per grid, decode rows may hold any grids.
        let queue: Vec<(Grid, usize)> = groups.iter().flat_map(|(g, idx)| idx.iter().map(move |&i| (*g, i))).collect();
        if !queue.is_empty() {
            let prompts: Vec<Prompt> = groups.iter().map(|(g, _)| Prompt::new(*g)).collect();
            self.run(images, &prompts, &queue, opts, &mut out, &mut tm);
        }
        tm.total = t0.elapsed().as_secs_f64();
        (out.into_iter().map(|o| o.unwrap_or_else(|| Err(Error::Engine("page not processed".into())))).collect(), tm)
    }

    fn page_limit(&self, opts: &ReadOptions, i: usize) -> usize {
        let hint = opts.page_max_tokens.as_ref().and_then(|v| v.get(i)).copied().unwrap_or(opts.max_tokens);
        hint.clamp(1, opts.max_tokens.max(1))
    }

    /// Reads the pages of `queue` (grid, input index; grouped by grid) with
    /// one [`Decoder`] of [`decode_rows`] rows, each row in its own slot of
    /// one size for the job ([`job_cap`] of every page). Pages are encoded
    /// in [`chunks_of`] at most `batch` pages of one grid (vision encoder,
    /// embedding, text prefill into free slots) whenever enough slots are
    /// free for the next chunk, and the decoder runs until enough rows have
    /// finished for it (or, with nothing left to encode, to the end): a
    /// finished page's slot takes the next page while the other rows carry
    /// on. CPU work for the next chunk runs on a worker thread meanwhile.
    ///
    /// Failures: an encoding step that fails (vision, embedding, prefill
    /// command buffer, or its buffers) fails its chunk's pages and every
    /// page of its grid still queued; an invalid prefill token fails its
    /// chunk's pages; a failed decode, or an invalid decode token, fails the
    /// pages decoding at the time. Other pages carry on.
    fn run(
        &self,
        images: &[&[u8]],
        prompts: &[Prompt],
        queue: &[(Grid, usize)],
        opts: &ReadOptions,
        out: &mut [Option<Result<PageText, Error>>],
        tm: &mut Timings,
    ) {
        let m = &self.model;
        let prompt_of = |g: Grid| prompts.iter().find(|p| p.grid == g).expect("a prompt for every grid");
        let need = |&(g, i): &(Grid, usize)| (prompt_of(g).ids.len(), self.page_limit(opts, i));
        let cap = job_cap(queue.iter().map(need));
        let rows = decode_rows(queue.len(), cap, opts.decode_rows, opts.kv_budget);
        let chunks = chunks_of(queue, opts.batch.clamp(1, rows));
        // Largest chunk of each grid: its vision and prefill buffers' size.
        let mut max_chunk: Vec<(Grid, usize)> = Vec::new();
        for (g, c) in &chunks {
            match max_chunk.iter_mut().find(|x| x.0 == *g) {
                Some(x) => x.1 = x.1.max(c.len()),
                None => max_chunk.push((*g, c.len())),
            }
        }
        let alloc = Slots::new(&m.gpu, rows, cap).and_then(|s| Ok((s, m.text.decode_buf(&m.gpu, rows, cap)?)));
        let (slots, db): (Slots, DecodeBuf) = match alloc {
            Ok(x) => x,
            Err(e) => {
                fail_pages(&Error::Engine(e), queue.iter().map(|q| q.1), out);
                return;
            }
        };
        tm.rows = rows;
        let mut bufs = EncodeBufs::default();
        let limits = (opts.min_pixels, opts.max_pixels);
        let mut dec = Decoder::new(&m.text, &m.gpu, &m.weights, &slots, &db);
        // The page decoding in each slot (a row's id in `dec` is its slot).
        let mut in_slot: Vec<Option<usize>> = vec![None; rows];
        let mut failed: Vec<Grid> = Vec::new();
        std::thread::scope(|s| {
            let spawn = |k: usize| {
                let (g, idx) = (chunks[k].0, chunks[k].1.as_slice());
                (k, s.spawn(move || prepare(images, idx, g, limits)))
            };
            // The next chunk to encode (of a grid that has not failed), and its preparation.
            let skip = |k: usize, failed: &[Grid]| (k..chunks.len()).find(|&j| !failed.contains(&chunks[j].0));
            let mut next = skip(0, &failed);
            let mut pending = next.map(spawn);
            loop {
                let free: Vec<usize> = (0..rows).filter(|&k| in_slot[k].is_none()).collect();
                let Some(k) = next.filter(|&k| chunks[k].1.len() <= free.len()) else {
                    if dec.is_empty() {
                        break;
                    }
                    // Decode until the next chunk fits, or to the end.
                    let want = next.map_or(usize::MAX, |k| chunks[k].1.len() - free.len());
                    match dec.run(want) {
                        Ok(fin) => {
                            let td = Instant::now();
                            for (slot, toks) in fin {
                                let page = in_slot[slot].take().expect("a page in every busy slot");
                                tm.out_tokens += toks.len();
                                out[page] = Some(Ok(self.page_text(toks, opts)));
                            }
                            tm.detok += td.elapsed().as_secs_f64();
                        }
                        Err(e) => fail_pages(&Error::Engine(e), in_slot.iter_mut().filter_map(Option::take), out),
                    }
                    continue;
                };
                let grid = chunks[k].0;
                let (pk, handle) = pending.take().expect("the next chunk is being prepared");
                debug_assert_eq!(pk, k);
                let tw = Instant::now();
                let joined = handle.join();
                tm.prep_wait += tw.elapsed().as_secs_f64();
                if joined.is_err() {
                    failed.push(grid);
                    fail_grid(grid, &Error::Engine("preprocessing thread panicked".into()), &chunks[k..], out);
                }
                // Prepare the following chunk while the GPU works on this one.
                next = skip(k + 1, &failed);
                pending = next.map(spawn);
                let Ok(prep) = joined else {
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
                let slot_ids = &free[..prep.pages.len()];
                let size = max_chunk.iter().find(|x| x.0 == grid).map_or(prep.pages.len(), |x| x.1);
                match self.encode(p, &prep.pixels, slot_ids, size, &mut bufs, &slots, tm) {
                    Ok(first) => {
                        for ((&page, &slot), first) in prep.pages.iter().zip(slot_ids).zip(first) {
                            let max_tokens = self.page_limit(opts, page);
                            let row = RowInit { slot, first, len: p.ids.len(), pos: p.next_pos, max_tokens, repeat_span: opts.repeat_span };
                            match dec.add(slot, row) {
                                Ok(()) => in_slot[slot] = Some(page),
                                Err(e) => out[page] = Some(Err(Error::Engine(e))),
                            }
                        }
                    }
                    Err(Failure::Grid(e)) => {
                        failed.push(grid);
                        fail_grid(grid, &e, &chunks[k..], out);
                        if next.is_some_and(|j| chunks[j].0 == grid) {
                            // Its preparation is no longer wanted: join it (a
                            // panic there is consumed, not left to the scope).
                            if let Some((_, h)) = pending.take() {
                                let _ = h.join();
                            }
                            next = skip(k + 1, &failed);
                            pending = next.map(spawn);
                        }
                    }
                    Err(Failure::Chunk(e)) => fail_pages(&e, prep.pages.iter().copied(), out),
                }
            }
        });
        tm.decode_gpu += dec.stats.gpu_s;
        tm.decode_wall += dec.stats.wall_s;
        tm.decode_steps += dec.stats.steps;
    }

    /// A finished row's [`PageText`].
    fn page_text(&self, tokens: Vec<i32>, opts: &ReadOptions) -> PageText {
        let stopped = tokens.last().is_some_and(|x| crate::text::STOP.contains(x));
        let body: Vec<i32> = tokens.iter().copied().filter(|x| !crate::text::STOP.contains(x)).collect();
        let raw = self.detok.decode(&body);
        let text = if opts.postprocess { tokenizer::postprocess(&raw, true) } else { raw.clone() };
        PageText { text, raw, tokens, stopped }
    }

    /// Vision encoder, embedding and prefill of one chunk of
    /// `slot_ids.len()` pages of `p.grid` (patchified `pixels`) into those
    /// decode slots; returns each page's first output token. Prefill writes
    /// only those slots, so rows decoding in other slots keep their state.
    /// The grid's buffers hold `cap` pages (its largest chunk in the job).
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        p: &Prompt,
        pixels: &[f32],
        slot_ids: &[usize],
        cap: usize,
        bufs: &mut EncodeBufs,
        slots: &Slots,
        tm: &mut Timings,
    ) -> Result<Vec<i32>, Failure> {
        let m = &self.model;
        let n = slot_ids.len();
        let grid = |e: String| Failure::Grid(Error::Engine(e));
        if bufs.set.as_ref().is_none_or(|(vb, _)| vb.grid != p.grid) {
            // Grids come in order, so each grid's buffers are made once per
            // job; the previous grid's are freed first.
            bufs.set = None;
            let vb = m.vision.batch(&m.gpu, p.grid, cap).map_err(grid)?;
            let pb = m.text.prefill_buf(&m.gpu, cap, &p.posid).map_err(grid)?;
            bufs.set = Some((vb, pb));
        }
        let (vb, pb) = bufs.set.as_mut().expect("buffers for this grid");
        vb.set_pages(n);
        pb.set_pages(n);
        let vt = m.vision.encode(&m.gpu, &m.weights, vb, pixels, None).map_err(grid)?;
        tm.vision += vt.patch_embed + vt.blocks + vt.merger;
        tm.embed += m.vision.embed_to(&m.gpu, &m.weights, vb, &p.ids, prompt::PREFIX.len(), &pb.h).map_err(grid)?;
        let (first, secs) = m.text.prefill(&m.gpu, &m.weights, pb, slots, slot_ids, None).map_err(|e| match e {
            StepError::Gpu(e) => grid(e),
            StepError::Token(e) => Failure::Chunk(Error::Engine(e)),
        })?;
        tm.prefill += secs;
        Ok(first)
    }
}

/// Fails each page of `pages` that has no result yet with `e`.
fn fail_pages(e: &Error, pages: impl IntoIterator<Item = usize>, out: &mut [Option<Result<PageText, Error>>]) {
    for i in pages {
        if out[i].is_none() {
            out[i] = Some(Err(e.clone()));
        }
    }
}

/// Encoding failure of grid `g`: fails with `e` every page of `g` in
/// `chunks` (the failed chunk and those still queued) that has no result.
fn fail_grid(g: Grid, e: &Error, chunks: &[(Grid, Vec<usize>)], out: &mut [Option<Result<PageText, Error>>]) {
    fail_pages(e, chunks.iter().filter(|c| c.0 == g).flat_map(|c| c.1.iter().copied()), out);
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

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    #[test]
    fn rows_fit_the_budget() {
        // No budget pressure: the row limit, or the page count.
        assert_eq!(decode_rows(40, 1001, 16, usize::MAX), 16);
        assert_eq!(decode_rows(3, 1001, 16, usize::MAX), 3);
        assert_eq!(decode_rows(0, 1001, 16, usize::MAX), 1);
        assert_eq!(decode_rows(40, 1001, 0, usize::MAX), 1);
        // 100 MiB: 8 rows of 1001 positions need 94 MiB, 9 need 106 MiB.
        assert_eq!(decode_rows(40, 1001, 16, 100 * MIB), 8);
        // One slot of 8083 + 16384 + 1 positions (287 MiB) is over the budget: one row still.
        assert_eq!(decode_rows(40, 8083 + 16384 + 1, 16, 100 * MIB), 1);
        assert_eq!(decode_rows(40, 1001, 16, 1), 1);
        // The default budget holds 16 rows of the largest grid at the card's limit.
        assert_eq!(decode_rows(40, 8083 + 16384 + 1, 16, DEFAULT_KV_BUDGET), 16);
    }

    #[test]
    fn job_cap_and_bytes() {
        assert_eq!(job_cap([(10, 5), (3, 20)]), 31);
        assert_eq!(kv_bytes(16, 8083 + 16384 + 1), 16 * 24468 * 12 * 1024);
        assert_eq!(kv_bytes(usize::MAX, 2), usize::MAX);
    }

    type Out = Vec<Option<Result<PageText, Error>>>;

    /// Per page: `None` (no result), `Some(None)` (text), `Some(Some(e))` (error).
    fn summary(out: &Out) -> Vec<Option<Option<Error>>> {
        out.iter().map(|o| o.as_ref().map(|r| r.as_ref().err().cloned())).collect()
    }

    #[test]
    fn failure_scope() {
        let a = Grid { height: 32, width: 32 };
        let b = Grid { height: 32, width: 64 };
        let e = Error::Engine("boom".into());
        let bad = Error::Image("bad".into());
        // Chunks [a0 a1] [b2] [a3] [b4 b5] [a6]: the failed chunk first, the
        // rest still queued. Page 0 already has its text (as it cannot in a
        // real chunk, to check it is kept), page 1 failed on its image.
        let chunks = vec![(a, vec![0, 1]), (b, vec![2]), (a, vec![3]), (b, vec![4, 5]), (a, vec![6])];
        let fresh = || -> Out {
            let mut out: Out = vec![None; 7];
            out[0] = Some(Ok(PageText { text: "done".into(), raw: "done".into(), tokens: vec![], stopped: true }));
            out[1] = Some(Err(bad.clone()));
            out
        };
        let (ok, err) = (Some(None), |e: &Error| Some(Some(e.clone())));
        // Decode failure: the pages decoding (here 0, 1, 2) without a result; others untouched.
        let mut out = fresh();
        fail_pages(&e, [0, 1, 2], &mut out);
        assert_eq!(summary(&out), vec![ok.clone(), err(&bad), err(&e), None, None, None, None]);
        // Encoding failure of grid a: a's pages in the chunk and queued; b carries on.
        let mut out = fresh();
        fail_grid(a, &e, &chunks, &mut out);
        assert_eq!(summary(&out), vec![ok, err(&bad), None, err(&e), None, None, err(&e)]);
    }

    #[test]
    fn chunks_split_by_grid_and_batch() {
        let a = Grid { height: 32, width: 32 };
        let b = Grid { height: 32, width: 64 };
        let queue = [(a, 0), (a, 1), (a, 2), (b, 3), (a, 4)];
        assert_eq!(chunks_of(&queue, 2), vec![(a, vec![0, 1]), (a, vec![2]), (b, vec![3]), (a, vec![4])]);
    }
}
