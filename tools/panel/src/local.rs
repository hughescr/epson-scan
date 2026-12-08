//! The three local readers, run on this Mac with scand's own code and its
//! default settings:
//!
//! - `vision`: Apple Vision ([`scand::vision`]: accurate level, `en-US`,
//!   language correction on), its lines put in reading order by scand's
//!   layout step ([`scand::layout::group_page`]), one line per Vision line and
//!   a blank line between blocks.
//! - `paddle`: PaddleOCR-VL 1.8 through `engine:paddle` at block scope: one
//!   crop per Vision layout block, cut and masked by scand's pipeline exactly
//!   as `scand process` does, prompt `OCR:`; the block readings are joined in
//!   block order with a blank line between them.
//! - `ovis`: OvisOCR2 through `engine:ovis` at page scope, the whole page as
//!   scanned with the prompt its model card documents.
//!
//! The engines run through [`scand::pipeline::prepare`] (with the readings
//! kept), which runs one engine batch at a time, so the two never use the GPU
//! together. Pages go in chunks of the same resolution (scand's `--dpi`, from
//! [`Page::effective_dpi`]) and the same set of pending readers. Vision runs
//! once per chunk and its pages are handed to the pipeline.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use scand::layout;
use scand::pipeline::{self, Options as PipelineOptions};
use scand::reader::engine::EngineOptions;
use scand::reader::{
    BatchItem, MultiRequest, PagePolicy, ReadError, Reader, Scope, SpecOptions, StripPolicy, parse_spec_with_engines,
};
use scand::vision;

use crate::collect::Tally;
use crate::manifest::Page;
use crate::store::{Record, Status, Store};

/// The local readers' names (their folders in the store).
pub const VISION: &str = "vision";
pub const PADDLE: &str = "paddle";
pub const OVIS: &str = "ovis";

/// Settings of a local run.
#[derive(Debug, Clone)]
pub struct LocalOptions {
    pub retry_failed: bool,
    /// The folder that holds `paddle-serve` and `ovis-serve`.
    pub engine_dir: PathBuf,
    /// scand's reader timeout (the engine batch deadline adds to it).
    pub timeout: Duration,
    /// Pages per pipeline call.
    pub chunk: usize,
}

/// A reader shared between pipeline calls, so the engine server it started
/// stays up (the model is loaded once).
struct Shared(Arc<dyn Reader>);

impl Reader for Shared {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn scope(&self) -> Scope {
        self.0.scope()
    }
    fn identity(&self) -> String {
        self.0.identity()
    }
    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        self.0.read(image, media_type)
    }
    fn batch_limit(&self) -> Option<usize> {
        self.0.batch_limit()
    }
    fn strip_policy(&self) -> Option<StripPolicy> {
        self.0.strip_policy()
    }
    fn page_policy(&self) -> Option<PagePolicy> {
        self.0.page_policy()
    }
    fn begin_document(&self) {
        self.0.begin_document();
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        self.0.read_batch(items)
    }
    fn ask(&self, request: &MultiRequest<'_>) -> Result<String, ReadError> {
        self.0.ask(request)
    }
}

/// A short class for a read error, no text.
pub fn error_class(e: &ReadError) -> &'static str {
    match e {
        ReadError::Spawn(_) => "spawn",
        ReadError::Timeout(_) => "timeout",
        ReadError::Protocol(_) => "protocol",
        ReadError::Http { .. } => "http",
        ReadError::Transport(_) => "transport",
        ReadError::Malformed(_) => "malformed",
        ReadError::Panicked => "panicked",
        ReadError::Image(_) => "crop",
        ReadError::Truncated(_) => "truncated",
        ReadError::TooLarge(_) => "too_large",
        ReadError::Engine(_) => "engine",
        ReadError::Stopped => "stopped",
        ReadError::EmptyStrip => "empty_strip",
        ReadError::EngineTooOld => "engine_too_old",
    }
}

/// Vision's text of a page: blocks in layout order, lines in block order.
pub fn vision_text(page: &vision::Page) -> String {
    let lay = layout::group_page(page, &layout::Options::default());
    lay.blocks
        .iter()
        .map(|b| b.lines.iter().filter_map(|&i| page.lines.get(i)).map(|l| l.text.as_str()).collect::<Vec<_>>().join("\n"))
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// The pipeline outcome of one engine reader on one page, folded into a
/// status, a reading and a class.
#[derive(Debug, Clone, PartialEq)]
pub struct Folded {
    pub status: Status,
    pub text: Option<String>,
    pub class: Option<String>,
    pub items: u32,
    pub elapsed: Duration,
}

/// Fold a page's outcomes of one reader (block outcomes in any order). No
/// outcome at all is an empty reading (the page has no block with words).
pub fn fold(outcomes: &[&pipeline::ReadOutcome]) -> Folded {
    let mut sorted: Vec<&pipeline::ReadOutcome> = outcomes.to_vec();
    sorted.sort_by_key(|o| o.block);
    let elapsed = sorted.iter().map(|o| o.elapsed).max().unwrap_or_default();
    let items = sorted.len() as u32;
    if let Some(err) = sorted.iter().find_map(|o| o.result.as_ref().err()) {
        let status = if matches!(err, ReadError::Timeout(_)) { Status::Timeout } else { Status::Failed };
        return Folded { status, text: None, class: Some(error_class(err).to_owned()), items, elapsed };
    }
    let text = sorted.iter().filter_map(|o| o.result.as_ref().ok()).map(String::as_str).collect::<Vec<_>>().join("\n\n");
    let status = if text.trim().is_empty() { Status::Empty } else { Status::Ok };
    Folded { status, text: Some(text), class: None, items, elapsed }
}

fn record(page: &Page, reader: &str, model: &str, prep: String, f: &Folded) -> Record {
    let text = f.text.as_deref().unwrap_or("");
    Record {
        page: page.id.clone(),
        reader: reader.to_owned(),
        model: model.to_owned(),
        prep,
        requests: f.items,
        duration_ms: f.elapsed.as_millis() as u64,
        out_chars: text.chars().count(),
        out_words: text.split_whitespace().count(),
        status: f.status,
        error_class: f.class.clone(),
        usage: None,
        image_sha256: crate::hash::file_sha256(&page.png),
        ts: 0,
    }
}

fn commit(
    store: &Store,
    tally: &mut Tally,
    page: &Page,
    reader: &str,
    model: &str,
    prep: String,
    f: &Folded,
) -> Result<(), String> {
    if let Some(t) = &f.text {
        store.write_reading(reader, &page.id, t)?;
    }
    store.append(&record(page, reader, model, prep, f))?;
    *tally.entry(reader.to_owned()).or_default().entry(f.status.as_str()).or_default() += 1;
    Ok(())
}

const VISION_MODEL: &str = "apple-vision (accurate, en-US, language correction)";
const PADDLE_MODEL: &str = "PaddleOCR-VL-1.8-8bit (engine:paddle)";
const OVIS_MODEL: &str = "ovisocr2-int8-mlx (engine:ovis)";

/// Run the local readers named in `wanted` over `pages`.
pub fn run_local(pages: &[Page], wanted: &[&str], store: &Store, opts: &LocalOptions) -> Result<Tally, String> {
    let latest = store.latest()?;
    let need = |p: &Page, r: &str| wanted.contains(&r) && store.pending(&latest, &p.id, r, opts.retry_failed);
    // Chunks: same pending set, same resolution, at most `chunk` pages.
    let mut groups: BTreeMap<(bool, bool, bool, u32), Vec<&Page>> = BTreeMap::new();
    for p in pages {
        let key = (need(p, VISION), need(p, PADDLE), need(p, OVIS), p.effective_dpi().round() as u32);
        if key.0 || key.1 || key.2 {
            groups.entry(key).or_default().push(p);
        }
    }
    let engines = EngineOptions { dir: Some(opts.engine_dir.clone()), ..EngineOptions::default() };
    let spec = SpecOptions { timeout: opts.timeout, allow_remote: false };
    let mut paddle: Option<Arc<dyn Reader>> = None;
    let mut ovis: Option<Arc<dyn Reader>> = None;
    let mut tally = Tally::new();
    let total: usize = groups.values().map(Vec::len).sum();
    let mut done = 0;
    let started = Instant::now();
    for ((want_vision, want_paddle, want_ovis, dpi), group) in &groups {
        if *want_paddle && paddle.is_none() {
            let s = parse_spec_with_engines("engine:paddle", &spec, &engines).map_err(|e| format!("engine:paddle: {e}"))?;
            paddle = Some(Arc::from(s.build()));
        }
        if *want_ovis && ovis.is_none() {
            let s = parse_spec_with_engines("engine:ovis", &spec, &engines).map_err(|e| format!("engine:ovis: {e}"))?;
            ovis = Some(Arc::from(s.build()));
        }
        for chunk in group.chunks(opts.chunk.max(1)) {
            let images: Vec<Vec<u8>> = chunk.iter().map(|p| std::fs::read(&p.png).unwrap_or_default()).collect();
            let t0 = Instant::now();
            let seen = vision::recognize_pages(&images, &vision::Options::default(), vision::DEFAULT_WORKERS);
            let vision_each = t0.elapsed() / chunk.len() as u32;
            if *want_vision {
                for (p, v) in chunk.iter().zip(&seen) {
                    let f = match v {
                        Ok(vp) => {
                            let text = vision_text(vp);
                            let status = if text.trim().is_empty() { Status::Empty } else { Status::Ok };
                            Folded { status, text: Some(text), class: None, items: 1, elapsed: vision_each }
                        }
                        Err(_) => Folded {
                            status: Status::Failed,
                            text: None,
                            class: Some("vision".into()),
                            items: 1,
                            elapsed: vision_each,
                        },
                    };
                    commit(store, &mut tally, p, VISION, VISION_MODEL, format!("page as scanned {}x{}", p.width, p.height), &f)?;
                }
            }
            if *want_paddle || *want_ovis {
                let mut readers: Vec<Box<dyn Reader>> = Vec::new();
                if *want_paddle && let Some(r) = &paddle {
                    readers.push(Box::new(Shared(Arc::clone(r))));
                }
                if *want_ovis && let Some(r) = &ovis {
                    readers.push(Box::new(Shared(Arc::clone(r))));
                }
                let vision_ok: Vec<bool> = seen.iter().map(Result::is_ok).collect();
                let pages_in: Vec<Result<vision::Page, vision::VisionError>> = seen
                    .into_iter()
                    .zip(chunk)
                    .map(|(v, p)| Ok(v.unwrap_or_else(|_| vision::Page { width: p.width, height: p.height, lines: Vec::new() })))
                    .collect();
                let options = PipelineOptions { dpi: f64::from(*dpi), keep_readings: true, ..PipelineOptions::default() };
                let result = pipeline::prepare(&images, move || pages_in, &readers, &options);
                let label = |r: &Option<Arc<dyn Reader>>| r.as_ref().map(|r| r.name().to_owned()).unwrap_or_default();
                let (paddle_label, ovis_label) = (label(&paddle), label(&ovis));
                for (i, p) in chunk.iter().enumerate() {
                    let outcomes: Vec<&pipeline::ReadOutcome> = match &result {
                        Ok(prepared) => prepared.get(i).map(|pp| pp.readings.iter().collect()).unwrap_or_default(),
                        Err(_) => Vec::new(),
                    };
                    let pipeline_failed = Folded {
                        status: Status::Failed,
                        text: None,
                        class: Some("pipeline".into()),
                        items: 0,
                        elapsed: Duration::ZERO,
                    };
                    if *want_paddle {
                        let mine: Vec<&pipeline::ReadOutcome> =
                            outcomes.iter().copied().filter(|o| o.reader == paddle_label).collect();
                        let f = if result.is_err() {
                            pipeline_failed.clone()
                        } else if !vision_ok[i] {
                            Folded { class: Some("no_layout".into()), ..pipeline_failed.clone() }
                        } else {
                            fold(&mine)
                        };
                        let prep = format!("{} Vision layout block crop(s) at {dpi} dpi (scand defaults)", mine.len());
                        commit(store, &mut tally, p, PADDLE, PADDLE_MODEL, prep, &f)?;
                    }
                    if *want_ovis {
                        let mine: Vec<&pipeline::ReadOutcome> =
                            outcomes.iter().copied().filter(|o| o.reader == ovis_label).collect();
                        let f = if result.is_err() {
                            pipeline_failed.clone()
                        } else if mine.is_empty() {
                            Folded { class: Some("no_outcome".into()), ..pipeline_failed.clone() }
                        } else {
                            fold(&mine)
                        };
                        let prep = format!("page as scanned {}x{} (scand defaults)", p.width, p.height);
                        commit(store, &mut tally, p, OVIS, OVIS_MODEL, prep, &f)?;
                    }
                }
            }
            done += chunk.len();
            eprintln!("panel: local {done}/{total} pages ({:.0} s)", started.elapsed().as_secs_f64());
        }
    }
    Ok(tally)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outcome(block: Option<usize>, result: Result<&str, ReadError>) -> pipeline::ReadOutcome {
        pipeline::ReadOutcome {
            reader: "engine:paddle".into(),
            block,
            started: Duration::ZERO,
            elapsed: Duration::from_millis(5),
            result: result.map(str::to_owned),
        }
    }

    #[test]
    fn block_readings_are_joined_in_block_order() {
        let (a, b) = (outcome(Some(1), Ok("second")), outcome(Some(0), Ok("first")));
        let f = fold(&[&a, &b]);
        assert_eq!(f.status, Status::Ok);
        assert_eq!(f.text.as_deref(), Some("first\n\nsecond"));
        assert_eq!(f.items, 2);
    }

    #[test]
    fn a_failed_block_fails_the_page_and_a_timeout_is_its_own_status() {
        let (a, b) = (outcome(Some(0), Ok("x")), outcome(Some(1), Err(ReadError::Engine("gpu".into()))));
        let f = fold(&[&a, &b]);
        assert_eq!((f.status, f.class.as_deref(), f.text), (Status::Failed, Some("engine"), None));
        let t = outcome(None, Err(ReadError::Timeout(Duration::from_secs(1))));
        assert_eq!(fold(&[&t]).status, Status::Timeout);
        assert_eq!(fold(&[]).status, Status::Empty);
        let blank = outcome(None, Ok(" \n"));
        assert_eq!(fold(&[&blank]).status, Status::Empty);
    }
}
