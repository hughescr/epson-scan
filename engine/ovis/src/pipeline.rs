//! Whole-job entry point: page images in, page text out.
//!
//! Pages are ordered by patch grid (grids in order of first appearance,
//! input order within a grid) and run in decode waves that may span grids:
//! at most `decode_rows` pages, cut short where the wave's KV cache would
//! exceed `kv_budget` ([`plan_waves`]). Each wave is encoded in chunks of at
//! most `batch` pages of one grid (vision encoder, embedding, text prefill
//! into the page's own decode slot), then all its pages are decoded together
//! with greedy argmax whatever their grids: a decode row carries its own
//! prompt length and position. CPU work for the next chunk (JPEG/PNG
//! decode, resize, patchify) runs on worker threads while the GPU works on
//! the current one.
//!
//! A page's text does not depend on which other pages share its job, chunk
//! or wave (see the batch-invariance note in `kernels/text.metal`).

use std::collections::VecDeque;
use std::ops::Range;
use std::time::Instant;

use crate::preprocess::{self, Grid, PATCH_DIM, Rgb8};
use crate::text::{DecodeBuf, KV_BYTES_PER_POSITION, PrefillBuf, RowInit, Slots, StepError};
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
    /// KV cache bytes a decode wave may hold: a wave of `n` rows whose
    /// longest prompt is `l` and largest token limit `t` needs
    /// `n * (l + t + 1) * 12 KiB` ([`kv_bytes`]). Waves are cut short to
    /// fit; a page that does not fit alone is still read, in a wave of its own.
    pub kv_budget: usize,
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
            kv_budget: DEFAULT_KV_BUDGET,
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
/// GPU times; `cpu_prep` is the CPU time of decode + resize + patchify of
/// every chunk prepared, including chunks prepared ahead and then abandoned
/// because their grid or wave failed (overlapped with GPU work except for
/// each wave's first chunk); `prep_wait` is the time spent waiting for
/// those preparations; `total` is wall.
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
    /// Decode waves started (a planned wave emptied by an earlier grid
    /// failure is not counted).
    pub waves: usize,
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

/// Slot capacity a wave of pages `(prompt length, token limit)` needs: its
/// longest prompt plus its largest limit plus one (decode writes the KV of
/// every token it feeds back, the last one included).
fn wave_cap(pages: impl IntoIterator<Item = (usize, usize)>) -> usize {
    let (l, t) = pages.into_iter().fold((0, 0), |(l, t), (pl, pt)| (l.max(pl), t.max(pt)));
    l.saturating_add(t).saturating_add(1)
}

/// Splits pages `(prompt length, token limit)`, in queue order, into
/// consecutive waves of at most `max_rows` pages whose KV cache
/// ([`kv_bytes`] of the wave's rows and [`wave_cap`]) fits `budget`: each
/// wave takes pages while the next one still fits. A page that does not fit
/// alone forms a wave of its own.
pub fn plan_waves(pages: &[(usize, usize)], max_rows: usize, budget: usize) -> Vec<Range<usize>> {
    let max_rows = max_rows.max(1);
    let mut waves = Vec::new();
    let mut start = 0;
    while start < pages.len() {
        let mut end = start + 1;
        while end < pages.len() && end - start < max_rows && kv_bytes(end + 1 - start, wave_cap(pages[start..=end].iter().copied())) <= budget {
            end += 1;
        }
        waves.push(start..end);
        start = end;
    }
    waves
}

/// Chunks of at most `batch` consecutive pages of one grid.
fn chunks_of(wave: &[(Grid, usize)], batch: usize) -> Vec<(Grid, Vec<usize>)> {
    let mut chunks: Vec<(Grid, Vec<usize>)> = Vec::new();
    for &(g, i) in wave {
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
    /// The chunk's grid: its pages in this wave and still queued.
    Grid(Error),
    /// The wave's pages, as for a decode failure.
    Wave(Error),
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

    /// Reads the pages of `queue` (grid, input index; grouped by grid) in
    /// the waves of [`plan_waves`]. One allocation of decode slots and
    /// buffers serves the job, sized for its largest wave (most rows, most
    /// KV positions, largest slot capacity) and reshaped for each wave. A
    /// failed encoding step (vision, embedding, prefill command buffer, or
    /// its buffers) fails its grid's pages that have no result yet, in this
    /// wave and still queued; a failed decode, or an invalid token from
    /// prefill or decode, fails this wave's pages only. Other pages carry on.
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
        let batch = opts.batch.max(1);
        let need = |&(g, i): &(Grid, usize)| (prompt_of(g).ids.len(), self.page_limit(opts, i));
        let needs: Vec<(usize, usize)> = queue.iter().map(need).collect();
        let plan = plan_waves(&needs, opts.decode_rows, opts.kv_budget);
        let (mut rows, mut positions, mut max_cap) = (0, 0, 0);
        for w in &plan {
            let cap = wave_cap(needs[w.clone()].iter().copied());
            rows = rows.max(w.len());
            positions = positions.max(w.len().saturating_mul(cap));
            max_cap = max_cap.max(cap);
        }
        let mut waves: VecDeque<Vec<(Grid, usize)>> = plan.into_iter().map(|w| queue[w].to_vec()).collect();
        // Largest chunk of each grid: its vision and prefill buffers' size.
        let mut max_chunk: Vec<(Grid, usize)> = Vec::new();
        for (g, c) in waves.iter().flat_map(|w| chunks_of(w, batch)) {
            match max_chunk.iter_mut().find(|x| x.0 == g) {
                Some(x) => x.1 = x.1.max(c.len()),
                None => max_chunk.push((g, c.len())),
            }
        }
        let decode_bufs = Slots::alloc(&m.gpu, rows, positions).and_then(|s| Ok((s, m.text.decode_buf(&m.gpu, rows, max_cap)?)));
        let (mut slots, db): (Slots, DecodeBuf) = match decode_bufs {
            Ok(x) => x,
            Err(e) => {
                fail_wave(&Error::Engine(e), queue, out);
                return;
            }
        };
        let mut bufs = EncodeBufs::default();
        let limits = (opts.min_pixels, opts.max_pixels);
        while let Some(wave) = waves.pop_front() {
            if wave.is_empty() {
                continue;
            }
            // Pages dropped by an earlier grid failure only shrink a wave, so it still fits.
            if let Err(e) = slots.shape(wave.len(), wave_cap(wave.iter().map(need))) {
                fail_wave(&Error::Engine(e), &wave, out);
                continue;
            }
            tm.waves += 1;
            let chunks = chunks_of(&wave, batch);
            // (grid, page, row); slots are numbered in encoding order within the wave.
            let mut wave_rows: Vec<(Grid, usize, RowInit)> = Vec::new();
            let mut failed: Vec<(Grid, Error)> = Vec::new();
            let mut wave_err: Option<Error> = None;
            let mut next_slot = 0usize;
            std::thread::scope(|s| {
                let spawn = |k: usize| {
                    let (g, idx) = (chunks[k].0, chunks[k].1.as_slice());
                    (k, s.spawn(move || prepare(images, idx, g, limits)))
                };
                let mut pending = Some(spawn(0));
                while let Some((k, handle)) = pending.take() {
                    let grid = chunks[k].0;
                    let tw = Instant::now();
                    let joined = handle.join();
                    tm.prep_wait += tw.elapsed().as_secs_f64();
                    if let Ok(prep) = &joined {
                        tm.cpu_prep += prep.secs;
                    }
                    // Prepare the next chunk of a grid that has not failed,
                    // while the GPU works on this one; none once the wave failed.
                    if wave_err.is_none() {
                        pending = (k + 1..chunks.len()).find(|&j| failed.iter().all(|(g, _)| *g != chunks[j].0)).map(spawn);
                    }
                    if wave_err.is_some() || failed.iter().any(|(g, _)| *g == grid) {
                        continue;
                    }
                    let Ok(prep) = joined else {
                        failed.push((grid, Error::Engine("preprocessing thread panicked".into())));
                        wave_rows.retain(|r| r.0 != grid);
                        continue;
                    };
                    for (i, e) in prep.failed {
                        out[i] = Some(Err(e));
                    }
                    if prep.pages.is_empty() {
                        continue;
                    }
                    let p = prompt_of(grid);
                    let base = next_slot;
                    next_slot += prep.pages.len();
                    let cap = max_chunk.iter().find(|x| x.0 == grid).map_or(prep.pages.len(), |x| x.1);
                    match self.encode(p, &prep.pixels, prep.pages.len(), cap, &mut bufs, &slots, base, tm) {
                        Ok(first) => {
                            for (k, &page) in prep.pages.iter().enumerate() {
                                let max_tokens = self.page_limit(opts, page);
                                let row = RowInit { slot: base + k, first: first[k], len: p.ids.len(), pos: p.next_pos, max_tokens };
                                wave_rows.push((grid, page, row));
                            }
                        }
                        Err(Failure::Grid(e)) => {
                            failed.push((grid, e));
                            wave_rows.retain(|r| r.0 != grid);
                        }
                        Err(Failure::Wave(e)) => wave_err = Some(e),
                    }
                }
            });
            for (g, e) in &failed {
                fail_grid(*g, e, &wave, &mut waves, out);
            }
            if let Some(e) = wave_err {
                fail_wave(&e, &wave, out);
                continue;
            }
            if wave_rows.is_empty() {
                continue;
            }
            let inits: Vec<RowInit> = wave_rows.iter().map(|r| r.2).collect();
            let (toks, st) = match m.text.decode(&m.gpu, &m.weights, &slots, &db, &inits) {
                Ok(r) => r,
                Err(e) => {
                    fail_wave(&Error::Engine(e), &wave, out);
                    continue;
                }
            };
            tm.decode_gpu += st.gpu_s;
            tm.decode_wall += st.wall_s;
            tm.decode_steps += st.steps;
            let td = Instant::now();
            for (&(_, page, _), t) in wave_rows.iter().zip(toks) {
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
    /// slots, so rows already prefilled for the wave keep their state. The
    /// grid's buffers hold `cap` pages (its largest chunk in the job).
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        p: &Prompt,
        pixels: &[f32],
        n: usize,
        cap: usize,
        bufs: &mut EncodeBufs,
        slots: &Slots,
        base: usize,
        tm: &mut Timings,
    ) -> Result<Vec<i32>, Failure> {
        let m = &self.model;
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
        let slot_ids: Vec<usize> = (base..base + n).collect();
        let (first, secs) = m.text.prefill(&m.gpu, &m.weights, pb, slots, &slot_ids, None).map_err(|e| match e {
            StepError::Gpu(e) => grid(e),
            StepError::Token(e) => Failure::Wave(Error::Engine(e)),
        })?;
        tm.prefill += secs;
        Ok(first)
    }
}

/// Encoding failure of grid `g`: fails every page of `g` without a result,
/// in `wave` and in the waves still queued, with `e`, and drops the grid's
/// pages from the queued waves.
fn fail_grid(g: Grid, e: &Error, wave: &[(Grid, usize)], queued: &mut VecDeque<Vec<(Grid, usize)>>, out: &mut [Option<Result<PageText, Error>>]) {
    for &(pg, i) in wave.iter().chain(queued.iter().flatten()) {
        if pg == g && out[i].is_none() {
            out[i] = Some(Err(e.clone()));
        }
    }
    for w in queued.iter_mut() {
        w.retain(|&(pg, _)| pg != g);
    }
}

/// Decode failure (or a failure before any wave): fails every page of
/// `wave` without a result with `e`. Queued waves are untouched.
fn fail_wave(e: &Error, wave: &[(Grid, usize)], out: &mut [Option<Result<PageText, Error>>]) {
    for &(_, i) in wave {
        if out[i].is_none() {
            out[i] = Some(Err(e.clone()));
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    #[test]
    fn waves_fit_the_budget() {
        // Twelve pages, (prompt length, token limit): a small grid, a large
        // one, then the small grid again with a large limit on one page.
        let mut pages = vec![(400, 600); 4];
        pages.extend([(8083, 1024); 3]);
        pages.extend([(400, 600), (400, 600), (400, 16384), (400, 600), (400, 600)]);
        // No budget pressure: rows only.
        assert_eq!(plan_waves(&pages, 16, usize::MAX), vec![0..12]);
        assert_eq!(plan_waves(&pages, 5, usize::MAX), vec![0..5, 5..10, 10..12]);
        // 100 MiB: 4 small rows need 4 x 1001 x 12 KiB = 47 MiB; adding a
        // large page makes the cap 8083 + 1024 + 1 = 9108 (5 rows: 534 MiB).
        // Two large rows (213 MiB) do not fit, one alone (107 MiB) is
        // over budget yet still read. A 16384 limit (cap 16785, 197 MiB)
        // exceeds the budget alone and also stands alone.
        let budget = 100 * MIB;
        let plan = plan_waves(&pages, 16, budget);
        assert_eq!(plan, vec![0..4, 4..5, 5..6, 6..7, 7..9, 9..10, 10..12]);
        for w in &plan {
            let need = kv_bytes(w.len(), wave_cap(pages[w.clone()].iter().copied()));
            assert!(w.len() == 1 || need <= budget, "{w:?} needs {need}");
        }
        // Every page in a wave of its own under a tiny budget.
        assert_eq!(plan_waves(&pages, 16, 1).len(), pages.len());
        // Waves cover the queue in order, with no gaps.
        let flat: Vec<usize> = plan.iter().flat_map(Clone::clone).collect();
        assert_eq!(flat, (0..pages.len()).collect::<Vec<_>>());
        assert!(plan_waves(&[], 16, budget).is_empty());
        // The default budget holds 16 rows of the largest grid at the card's limit.
        assert_eq!(plan_waves(&[(8083, 16384); 16], 16, DEFAULT_KV_BUDGET), vec![0..16]);
    }

    #[test]
    fn wave_cap_and_bytes() {
        assert_eq!(wave_cap([(10, 5), (3, 20)]), 31);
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
        // Wave [a0 a1 b2], queued [[a3 b4], [b5 a6]]; page 0 already has its
        // text (as it cannot in a real wave, to check it is kept), page 1
        // failed on its image.
        let wave = vec![(a, 0), (a, 1), (b, 2)];
        let fresh = || -> (VecDeque<Vec<(Grid, usize)>>, Out) {
            let mut out: Out = vec![None; 7];
            out[0] = Some(Ok(PageText { text: "done".into(), raw: "done".into(), tokens: vec![], stopped: true }));
            out[1] = Some(Err(bad.clone()));
            (VecDeque::from(vec![vec![(a, 3), (b, 4)], vec![(b, 5), (a, 6)]]), out)
        };
        let (ok, err) = (Some(None), |e: &Error| Some(Some(e.clone())));
        // Decode failure: this wave's pages without a result; queued pages untouched.
        let (queued, mut out) = fresh();
        fail_wave(&e, &wave, &mut out);
        assert_eq!(summary(&out), vec![ok.clone(), err(&bad), err(&e), None, None, None, None]);
        assert_eq!(queued, VecDeque::from(vec![vec![(a, 3), (b, 4)], vec![(b, 5), (a, 6)]]));
        // Encoding failure of grid a: a's pages here and queued; b carries on.
        let (mut queued, mut out) = fresh();
        fail_grid(a, &e, &wave, &mut queued, &mut out);
        assert_eq!(summary(&out), vec![ok, err(&bad), None, err(&e), None, None, err(&e)]);
        assert_eq!(queued, VecDeque::from(vec![vec![(b, 4)], vec![(b, 5)]]));
    }

    #[test]
    fn chunks_split_by_grid_and_batch() {
        let a = Grid { height: 32, width: 32 };
        let b = Grid { height: 32, width: 64 };
        let wave = [(a, 0), (a, 1), (a, 2), (b, 3), (a, 4)];
        assert_eq!(chunks_of(&wave, 2), vec![(a, vec![0, 1]), (a, vec![2]), (b, vec![3]), (a, vec![4])]);
    }
}
