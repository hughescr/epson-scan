//! The end-to-end run: page JPEGs in, one corrected searchable PDF out.
//!
//! Per page:
//!
//! 1. **Vision** reads the page ([`vision`]): lines with word boxes.
//! 2. **Layout** groups the lines into blocks in reading order ([`layout`]),
//!    and the page's words are numbered in that flattened order: all words of
//!    the first block, then of the second, and so on. That is the order in
//!    which a model reads a column-aware page, and the order
//!    [`correct::correct`] expects the reading to follow.
//! 3. **Readers** each transcribe the whole page image blind ([`reader`]), in
//!    parallel across readers and pages on a bounded number of threads
//!    ([`read_pages`]), concurrently with Vision. Each reading is cleaned by
//!    [`sanitise`] and becomes a [`correct::Reading`] whose span is the whole
//!    page. A reader that fails costs its own reading only.
//! 4. **Correction** ([`correct::correct`]) decides for each word; the
//!    decisions are applied by [`apply_decision`]:
//!    - `Keep`: Vision's word.
//!    - `Replace`: the replacement, except under the digit rule below.
//!    - `Dispute`: Vision's word, counted and reported. Resolving disputes is
//!      not built yet.
//!    - **Digit rule.** A word whose Vision text or replacement contains an
//!      ASCII digit is replaced only if at least two readers agree on the
//!      replacement; otherwise it is *held* (Vision's word is kept and it is
//!      reported). [`correct::correct`] itself replaces only on agreement of
//!      two or more readings, so today the rule never holds anything back
//!      and with fewer than two readers no word is replaced at all; the rule
//!      is checked here anyway so it stays true if that rule is relaxed.
//!    - **Regroups and insertions** are not applied, as [`correct`]'s docs
//!      specify: a regroup (a merge or split with the same characters) counts
//!      as the same text, so Vision's words and boxes stay; an insertion is a
//!      reading word with no Vision word and is never placed. Both are
//!      counted in the summary. No position is derived for any word.
//! 5. **Lines.** Each block's lines are turned into PDF lines
//!    ([`rows::LineGroup`]): fragments of one printed row are merged only
//!    within a block ([`rows::merge_rows`]); an unmerged line takes its
//!    baseline and height from Vision's corner points (bottom-left to
//!    bottom-right, and the left edge's length), a merged line is fitted to
//!    its word boxes ([`pdf::Line::from_boxes`]); a tilt under
//!    [`pdf::baseline::LEVEL_SLOPE`] is written level either way. Blocks are
//!    written in layout order.
//! 6. **PDF** ([`write_pdf`]) streams the pages into [`pdf::PdfWriter`].
//!
//! [`prepare_page`] is the pure part (everything between Vision and the
//! writer); [`prepare`] runs Vision and the readers around it; [`cli`] is the
//! `scand process` command.
//!
//! [`sanitise`]: crate::reader::sanitise::sanitise

pub mod cli;
pub mod rows;

use std::fmt;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::correct::{self, Decision, Outcome, Params, Reading, Source};
use crate::layout::{self, Layout};
use crate::pdf::baseline::Fit;
use crate::pdf::{self, Baseline, PageReport, PdfError, PdfWriter};
use crate::reader::sanitise::sanitise;
use crate::reader::{ReadError, Reader, media_type};
use crate::vision::{self, Point, VisionError};
use rows::{LineGroup, merge_rows};

/// Default number of reader calls in flight at once.
pub const DEFAULT_WORKERS: usize = 8;

/// Default scan resolution, in dots per inch.
pub const DEFAULT_DPI: f64 = 300.0;

/// Settings for a run.
#[derive(Debug, Clone)]
pub struct Options {
    /// Reader calls in flight at once (at least 1). Default
    /// [`DEFAULT_WORKERS`].
    pub workers: usize,
    /// Scan resolution of the page images. Default [`DEFAULT_DPI`].
    pub dpi: f64,
    /// The correction guardrail.
    pub params: Params,
    /// Layout grouping constants.
    pub layout: layout::Options,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            workers: DEFAULT_WORKERS,
            dpi: DEFAULT_DPI,
            params: Params::default(),
            layout: layout::Options::default(),
        }
    }
}

/// What one reader did with one page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadOutcome {
    /// The reader's label.
    pub reader: String,
    /// How long the call took.
    pub elapsed: Duration,
    /// The reader's text as returned (not yet sanitised), or why it has none.
    pub result: Result<String, ReadError>,
}

/// A word that was replaced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Replacement {
    /// The word's number in layout order.
    pub word: usize,
    /// Vision's text.
    pub vision: String,
    /// The text now in the PDF.
    pub text: String,
    /// The readers that agreed on it.
    pub readers: Vec<String>,
}

/// One reading of a disputed word that differs from Vision's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Alternative {
    /// The text, or `None` where the reading had nothing at that place.
    pub text: Option<String>,
    /// The readers that said so.
    pub readers: Vec<String>,
}

/// A word whose evidence conflicts; Vision's text was kept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dispute {
    /// The word's number in layout order.
    pub word: usize,
    /// Vision's text.
    pub vision: String,
    /// What the readers said instead, in order of first appearance.
    pub alternatives: Vec<Alternative>,
}

/// A reading that took no part in the correction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscardedReading {
    /// The reader's label.
    pub reader: String,
    /// Why: the reader failed, or the guardrail dropped the reading.
    pub reason: String,
}

/// One reader's time on one page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReaderTiming {
    /// The reader's label.
    pub reader: String,
    /// How long the call took.
    pub elapsed: Duration,
    /// Whether it returned text.
    pub succeeded: bool,
}

/// What happened to one page.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PageSummary {
    /// Vision's words.
    pub words: usize,
    /// PDF lines built (before the writer skips any).
    pub lines: usize,
    /// Layout blocks.
    pub blocks: usize,
    /// Words replaced.
    pub replaced: Vec<Replacement>,
    /// Words disputed (Vision's text kept).
    pub disputed: Vec<Dispute>,
    /// Replacements withheld by the digit rule (Vision's text kept).
    pub held: Vec<Replacement>,
    /// Readings that failed or were dropped by the guardrail.
    pub discarded: Vec<DiscardedReading>,
    /// Merges and splits that counted as the same text (not applied).
    pub regroups: usize,
    /// Reading words with no Vision word (not applied).
    pub insertions: usize,
    /// Every reader's time, in reader order.
    pub timings: Vec<ReaderTiming>,
    /// Anything else worth saying (a correction that could not run).
    pub warnings: Vec<String>,
}

impl fmt::Display for PageSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} words in {} lines, {} blocks; {} replaced, {} disputed",
            self.words,
            self.lines,
            self.blocks,
            self.replaced.len(),
            self.disputed.len()
        )?;
        if !self.held.is_empty() {
            write!(f, ", {} held by the digit rule", self.held.len())?;
        }
        write!(
            f,
            "; {} regroups and {} insertions (not applied)",
            self.regroups, self.insertions
        )?;
        for r in &self.replaced {
            write!(
                f,
                "\n  replaced word {}: {} -> {} ({})",
                r.word,
                r.vision,
                r.text,
                r.readers.join(", ")
            )?;
        }
        for r in &self.held {
            write!(
                f,
                "\n  held word {}: {} -> {} ({}); digits need two readers",
                r.word,
                r.vision,
                r.text,
                r.readers.join(", ")
            )?;
        }
        for d in &self.disputed {
            let alternatives: Vec<String> = d
                .alternatives
                .iter()
                .map(|a| {
                    format!(
                        "{} ({})",
                        a.text.as_deref().unwrap_or("<missing>"),
                        a.readers.join(", ")
                    )
                })
                .collect();
            write!(
                f,
                "\n  disputed word {}: {} vs {}",
                d.word,
                d.vision,
                alternatives.join(" | ")
            )?;
        }
        for d in &self.discarded {
            write!(f, "\n  discarded {}: {}", d.reader, d.reason)?;
        }
        for w in &self.warnings {
            write!(f, "\n  warning: {w}")?;
        }
        if !self.timings.is_empty() {
            let timings: Vec<String> = self
                .timings
                .iter()
                .map(|t| {
                    format!(
                        "{} {:.2}s{}",
                        t.reader,
                        t.elapsed.as_secs_f64(),
                        if t.succeeded { "" } else { " (failed)" }
                    )
                })
                .collect();
            write!(f, "\n  readers: {}", timings.join(", "))?;
        }
        Ok(())
    }
}

/// One page ready for the writer.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedPage {
    /// The text layer's lines, block by block in layout order.
    pub lines: Vec<pdf::Line>,
    /// What happened.
    pub summary: PageSummary,
    /// What every reader returned, as it came (for `--dump-readings`).
    pub readings: Vec<ReadOutcome>,
}

/// Why a run failed.
#[derive(Debug)]
pub enum PipelineError {
    /// Vision could not read a page.
    Vision {
        /// Zero-based page number.
        page: usize,
        /// Vision's error.
        error: VisionError,
    },
    /// The number of pages does not match the number of images.
    PageCount {
        /// How many were expected.
        expected: usize,
        /// How many there were.
        got: usize,
    },
    /// The PDF writer failed.
    Pdf {
        /// Zero-based page number, or `None` for the document.
        page: Option<usize>,
        /// The writer's error.
        error: PdfError,
    },
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vision { page, error } => write!(f, "page {}: {error}", page + 1),
            Self::PageCount { expected, got } => {
                write!(f, "expected {expected} pages, got {got}")
            }
            Self::Pdf {
                page: Some(page),
                error,
            } => write!(f, "page {}: {error}", page + 1),
            Self::Pdf { page: None, error } => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for PipelineError {}

// ---- decisions ------------------------------------------------------------

/// What to do with one word, after the digit rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Applied {
    /// Keep Vision's word.
    Keep,
    /// Use this text.
    Replace(String),
    /// A replacement the digit rule withheld; Vision's word is kept.
    Held(String),
    /// Conflicting evidence; Vision's word is kept.
    Dispute,
}

/// Apply the digit rule to one decision for the Vision word `vision`.
#[must_use]
pub fn apply_decision(vision: &str, decision: &Decision) -> Applied {
    match decision {
        Decision::Keep => Applied::Keep,
        Decision::Dispute { .. } => Applied::Dispute,
        Decision::Replace { text, readings } => {
            let has_digit = |s: &str| s.bytes().any(|b| b.is_ascii_digit());
            if (has_digit(vision) || has_digit(text)) && readings.len() < 2 {
                Applied::Held(text.clone())
            } else {
                Applied::Replace(text.clone())
            }
        }
    }
}

// ---- readers ----------------------------------------------------------------

/// Run every reader on every image with at most `workers` calls in flight.
/// The result has one entry per image, each with one [`ReadOutcome`] per
/// reader, both in input order. A reader that panics gives
/// [`ReadError::Panicked`].
#[must_use]
pub fn read_pages<B>(
    images: &[B],
    readers: &[Box<dyn Reader>],
    workers: usize,
) -> Vec<Vec<ReadOutcome>>
where
    B: AsRef<[u8]> + Sync,
{
    let jobs = images.len() * readers.len();
    let mut slots: Vec<Option<ReadOutcome>> = (0..jobs).map(|_| None).collect();
    if jobs > 0 {
        let next = AtomicUsize::new(0);
        thread::scope(|scope| {
            let handles: Vec<_> = (0..workers.clamp(1, jobs))
                .map(|_| {
                    scope.spawn(|| {
                        let mut done = Vec::new();
                        loop {
                            let job = next.fetch_add(1, Ordering::Relaxed);
                            if job >= jobs {
                                break;
                            }
                            let image = images[job / readers.len()].as_ref();
                            done.push((
                                job,
                                read_once(readers[job % readers.len()].as_ref(), image),
                            ));
                        }
                        done
                    })
                })
                .collect();
            for handle in handles {
                match handle.join() {
                    Ok(done) => {
                        for (job, outcome) in done {
                            slots[job] = Some(outcome);
                        }
                    }
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
        });
    }
    let mut outcomes = slots.into_iter().flatten();
    images
        .iter()
        .map(|_| outcomes.by_ref().take(readers.len()).collect())
        .collect()
}

/// One timed call, with a panic turned into an error.
fn read_once(reader: &dyn Reader, image: &[u8]) -> ReadOutcome {
    let started = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(|| reader.read(image, media_type(image))))
        .unwrap_or(Err(ReadError::Panicked));
    ReadOutcome {
        reader: reader.name().to_owned(),
        elapsed: started.elapsed(),
        result,
    }
}

// ---- one page -------------------------------------------------------------

/// The page's words in layout order: every word of the first block's lines,
/// then of the second's, and so on.
fn flat_words<'a>(page: &'a vision::Page, layout: &Layout) -> Vec<&'a str> {
    layout
        .order
        .iter()
        .filter_map(|&line| page.lines.get(line))
        .flat_map(|line| line.words.iter().map(|w| w.text.as_str()))
        .collect()
}

/// The baseline and height of a Vision line from its corner points
/// (top-left, top-right, bottom-right, bottom-left of the text itself): the
/// bottom edge is the baseline, the left edge's length the height. `None` if
/// a coordinate is not finite or the box is empty or runs leftwards.
fn corner_fit(corners: &[Point; 4]) -> Option<Fit> {
    let [top_left, _, bottom_right, bottom_left] = *corners;
    let height = (top_left.x - bottom_left.x).hypot(top_left.y - bottom_left.y);
    let usable = [
        bottom_left.x,
        bottom_left.y,
        bottom_right.x,
        bottom_right.y,
        height,
    ]
    .iter()
    .all(|v| v.is_finite())
        && bottom_right.x > bottom_left.x
        && height > 0.0;
    usable.then_some(Fit {
        baseline: Baseline {
            start: (bottom_left.x, bottom_left.y),
            end: (bottom_right.x, bottom_right.y),
        },
        height,
    })
}

/// The PDF lines of a page, block by block, with each word's final text in
/// `texts[line][word]` (indexed like `page.lines`).
fn build_lines(page: &vision::Page, layout: &Layout, texts: &[Vec<String>]) -> Vec<pdf::Line> {
    let mut lines = Vec::new();
    for block in &layout.blocks {
        let groups: Vec<LineGroup> = block
            .lines
            .iter()
            .filter_map(|&i| Some((page.lines.get(i)?, texts.get(i)?)))
            .filter(|(line, _)| !line.words.is_empty())
            .map(|(line, words)| {
                let words = line
                    .words
                    .iter()
                    .zip(words)
                    .map(|(w, text)| {
                        pdf::Word::new(
                            text.clone(),
                            w.bounds.x,
                            w.bounds.y,
                            w.bounds.width,
                            w.bounds.height,
                        )
                    })
                    .collect();
                match corner_fit(&line.corners) {
                    Some(fit) => LineGroup::with_geometry(words, fit),
                    None => LineGroup::new(words),
                }
            })
            .collect();
        lines.extend(
            merge_rows(groups)
                .into_iter()
                .filter_map(LineGroup::into_line),
        );
    }
    lines
}

/// The reason a reading was dropped by the guardrail.
fn guardrail_reason(d: &correct::Discarded, limit: f64) -> String {
    format!(
        "differs from Vision in {} of {} words ({:.1}% > {:.0}% limit)",
        d.differing,
        d.total,
        d.fraction * 100.0,
        limit * 100.0
    )
}

/// What [`apply_outcome`] needs to know about the page.
struct Context<'a> {
    /// Vision's words in layout order.
    words: &'a [&'a str],
    /// The label of each reading, by reading index.
    reader_names: &'a [&'a str],
    /// The guardrail's change fraction, for the reasons.
    limit: f64,
}

/// Turn the decisions of [`correct::correct`] into final word texts
/// (`final_text`, one per Vision word) and the page's summary.
fn apply_outcome(
    outcome: &Outcome,
    context: &Context<'_>,
    final_text: &mut [String],
    summary: &mut PageSummary,
) {
    let names = |ids: &[usize]| -> Vec<String> {
        ids.iter()
            .map(|&i| context.reader_names[i].to_owned())
            .collect()
    };
    for (n, decision) in outcome.decisions.iter().enumerate() {
        let vision = context.words[n];
        let supporters = match decision {
            Decision::Replace { readings, .. } => names(readings),
            _ => Vec::new(),
        };
        match apply_decision(vision, decision) {
            Applied::Keep => {}
            Applied::Replace(text) => {
                final_text[n].clone_from(&text);
                summary.replaced.push(Replacement {
                    word: n,
                    vision: vision.to_owned(),
                    text,
                    readers: supporters,
                });
            }
            Applied::Held(text) => summary.held.push(Replacement {
                word: n,
                vision: vision.to_owned(),
                text,
                readers: supporters,
            }),
            Applied::Dispute => {
                if let Decision::Dispute { candidates } = decision {
                    summary.disputed.push(Dispute {
                        word: n,
                        vision: vision.to_owned(),
                        // The first candidate is Vision's own text.
                        alternatives: candidates
                            .iter()
                            .skip(1)
                            .map(|c| Alternative {
                                text: c.text.clone(),
                                readers: c
                                    .sources
                                    .iter()
                                    .map(|s| match s {
                                        Source::Vision => "Vision".to_owned(),
                                        Source::Reading(i) => context.reader_names[*i].to_owned(),
                                    })
                                    .collect(),
                            })
                            .collect(),
                    });
                }
            }
        }
    }
    summary.regroups = outcome.regroups.len();
    summary.insertions = outcome.insertions.len();
    for d in &outcome.discarded {
        summary.discarded.push(DiscardedReading {
            reader: context.reader_names[d.reading].to_owned(),
            reason: guardrail_reason(d, context.limit),
        });
    }
}

/// Everything between Vision and the PDF writer for one page: layout, words
/// in layout order, one reading per successful outcome (sanitised), the
/// correction, the decisions, and the PDF lines.
///
/// No readings gives Vision's own text, still block-ordered.
#[must_use]
pub fn prepare_page(
    page: &vision::Page,
    outcomes: &[ReadOutcome],
    options: &Options,
) -> PreparedPage {
    let layout = layout::group_page(page, &options.layout);
    let words = flat_words(page, &layout);
    let mut summary = PageSummary {
        words: words.len(),
        blocks: layout.blocks.len(),
        timings: outcomes
            .iter()
            .map(|o| ReaderTiming {
                reader: o.reader.clone(),
                elapsed: o.elapsed,
                succeeded: o.result.is_ok(),
            })
            .collect(),
        ..PageSummary::default()
    };

    // One reading per reader that gave text, whole page.
    let mut readings = Vec::new();
    let mut names: Vec<&str> = Vec::new();
    for outcome in outcomes {
        match &outcome.result {
            Ok(text) => {
                readings.push(Reading::new(
                    outcome.reader.as_str(),
                    &sanitise(text),
                    0..words.len(),
                ));
                names.push(&outcome.reader);
            }
            Err(e) => summary.discarded.push(DiscardedReading {
                reader: outcome.reader.clone(),
                reason: format!("failed: {e}"),
            }),
        }
    }

    let mut final_text: Vec<String> = words.iter().map(|w| (*w).to_owned()).collect();
    if !readings.is_empty() {
        match correct::correct(&words, &readings, &options.params) {
            Ok(outcome) => apply_outcome(
                &outcome,
                &Context {
                    words: &words,
                    reader_names: &names,
                    limit: options.params.max_change_fraction,
                },
                &mut final_text,
                &mut summary,
            ),
            Err(e) => summary.warnings.push(format!("correction skipped: {e}")),
        }
    }

    // Hand the final texts back to their lines, in the order they were numbered.
    let mut texts: Vec<Vec<String>> = vec![Vec::new(); page.lines.len()];
    let mut next = final_text.into_iter();
    for &line in &layout.order {
        if let Some(l) = page.lines.get(line) {
            texts[line] = next.by_ref().take(l.words.len()).collect();
        }
    }

    let lines = build_lines(page, &layout, &texts);
    summary.lines = lines.len();
    PreparedPage {
        lines,
        summary,
        readings: outcomes.to_vec(),
    }
}

// ---- the run ---------------------------------------------------------------

/// Run Vision and the readers on every image, then [`prepare_page`] on each.
///
/// `recognize` is called once, on the calling thread, while the readers run on
/// others, and must return one Vision result per image in order (the normal
/// value is `|| vision::recognize_pages(&images, &vision::Options::default(),
/// vision::DEFAULT_WORKERS)`; tests pass hand-built pages). The readers do not
/// wait for Vision, so a Vision failure still costs their calls.
///
/// # Errors
/// [`PipelineError::PageCount`] if `recognize` returns the wrong number of
/// results, [`PipelineError::Vision`] for the first page Vision failed on.
///
/// # Panics
/// Only if a worker thread panics, which is a bug.
pub fn prepare<B, F>(
    images: &[B],
    recognize: F,
    readers: &[Box<dyn Reader>],
    options: &Options,
) -> Result<Vec<PreparedPage>, PipelineError>
where
    B: AsRef<[u8]> + Sync,
    F: FnOnce() -> Vec<Result<vision::Page, VisionError>>,
{
    let (recognized, outcomes) = thread::scope(|scope| {
        let reading = scope.spawn(|| read_pages(images, readers, options.workers));
        let recognized = recognize();
        match reading.join() {
            Ok(outcomes) => (recognized, outcomes),
            Err(panic) => std::panic::resume_unwind(panic),
        }
    });
    if recognized.len() != images.len() {
        return Err(PipelineError::PageCount {
            expected: images.len(),
            got: recognized.len(),
        });
    }
    recognized
        .into_iter()
        .zip(&outcomes)
        .enumerate()
        .map(|(page, (vision, outcomes))| match vision {
            Ok(vision) => Ok(prepare_page(&vision, outcomes, options)),
            Err(error) => Err(PipelineError::Vision { page, error }),
        })
        .collect()
}

/// Stream the pages into a PDF on `out`: `images[i]` is page `i`'s JPEG,
/// embedded as received, with `pages[i]`'s text layer. Returns the finished
/// sink and one report per page.
///
/// # Errors
/// [`PipelineError::PageCount`] if the slices differ in length,
/// [`PipelineError::Pdf`] for any writer error (no pages, an unreadable JPEG,
/// a bad `dpi`, a failed write).
pub fn write_pdf<W, B>(
    out: W,
    images: &[B],
    pages: &[PreparedPage],
    dpi: f64,
) -> Result<(W, Vec<PageReport>), PipelineError>
where
    W: Write,
    B: AsRef<[u8]>,
{
    if images.len() != pages.len() {
        return Err(PipelineError::PageCount {
            expected: images.len(),
            got: pages.len(),
        });
    }
    let whole = |error| PipelineError::Pdf { page: None, error };
    let mut writer = PdfWriter::new(out).map_err(whole)?;
    let mut reports = Vec::with_capacity(pages.len());
    for (page, (image, prepared)) in images.iter().zip(pages).enumerate() {
        let report = writer
            .add_page(&pdf::Page {
                jpeg: image.as_ref(),
                dpi,
                lines: &prepared.lines,
            })
            .map_err(|error| PipelineError::Pdf {
                page: Some(page),
                error,
            })?;
        reports.push(report);
    }
    let sink = writer.finish().map_err(whole)?;
    Ok((sink, reports))
}

/// The lines, words and page sizes a PDF should report, in the JSON format of
/// `tools/pdf-text-check.swift` (the same file `examples/sample_pdf.rs`
/// writes next to its PDF).
#[must_use]
pub fn expected_json(pages: &[PreparedPage], reports: &[PageReport], dpi: f64) -> Value {
    let pages: Vec<Value> = pages
        .iter()
        .zip(reports)
        .map(|(page, report)| {
            json!({
                "width_pt": report.width_pt,
                "height_pt": report.height_pt,
                "dpi": dpi,
                "lines": page.lines.iter().map(|l| json!({
                    "baseline": [l.baseline.start, l.baseline.end],
                    "height": l.height,
                    "words": l.words.iter().map(|w| json!({
                        "text": w.text, "x": w.x, "y": w.y, "w": w.width, "h": w.height
                    })).collect::<Vec<_>>(),
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    json!({ "pages": pages })
}

#[cfg(test)]
mod tests;
