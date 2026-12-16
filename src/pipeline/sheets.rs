//! The bleed-through step of a run ([`crate::bleed`]): right after Vision,
//! before anything is cut or sent for the readers. For every sheet whose two
//! sides are both in the run, each side's words are judged against the other
//! side; the words that are bleed-through leave Vision's page, and the page
//! every later step cuts from is the page as shown with those words painted
//! out (with the paper colour around them, as a block's neighbours are,
//! [`mask::paint`]), so no reader is shown them and the missed-words stage
//! does not find them again. A side with at least
//! [`bleed::MIN_WORDS_FOR_SHOW_THROUGH`] such words at one consistent shift
//! has the rest of the other side's faint print ([`bleed::ShowThrough`])
//! painted out of that page too.
//!
//! Removal and paint agree. A page whose paint cannot be made (its runs over
//! the mask budget, its pixels over the painter's limit or in a format that
//! cannot be painted, a decode or encode failure, or the run's painted pages
//! over their byte budget) keeps every word: its removal is skipped, and its
//! summary says why. A removed word whose place was not all painted (no
//! reliable paper colour around it) is kept too. A run in which nothing reads
//! the pages as shown (no reader and no missed-words stage) paints nothing
//! and removes the words.
//!
//! A page that loses no word is untouched: its input bytes and Vision's
//! geometry are as without the step.
//!
//! Memory: each sheet's decode (both sides, one at a time, to grey) and each
//! page's paint (the decoded page and its painted pixels) reserve their
//! working bytes from the run's crop budget before anything is decoded; the
//! painted pages the run keeps for its later steps are held under their own
//! byte budget ([`super::Options::paint_budget`]). The step checks the stop
//! flag before each sheet and before each page's paint, and starts nothing
//! once Vision has timed out on a page (the run ends with that error).

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use crate::bleed::{self, Frame, Pairing, Params, Raster, Report, ShowThrough, Sides, Verdict};
use crate::imageio::PixelRect;
use crate::layout;
use crate::orient::{Recognition, Turn};
use crate::vision::{self, VisionError};

use super::crop::{Cutter, PaintedPage, mask};
use super::pool::{CropBudget, Reservation};

/// The most sheets judged at once.
const THREADS: usize = 4;

/// What the step needs besides the pages.
pub struct Settings<'a> {
    /// Decodes and paints the pages.
    pub cutter: &'a dyn Cutter,
    /// The scan resolution.
    pub dpi: f64,
    /// Layout grouping, for the block counts of the report.
    pub layout: &'a layout::Options,
    /// The rule's thresholds.
    pub params: Params,
    /// Whether anything reads the pages as shown: without, nothing is
    /// painted.
    pub paint: bool,
}

/// The run's bounds on the step.
pub(super) struct Limits<'a> {
    /// The run's crop budget: each decode and paint reserves its working
    /// bytes from it first.
    pub budget: &'a Arc<CropBudget>,
    /// The run's stop flag.
    pub stop: Option<&'a AtomicBool>,
    /// The most bytes of painted pages the run keeps.
    pub paint_budget: usize,
    /// The bytes of painted pages kept so far.
    pub held: AtomicUsize,
}

impl Limits<'_> {
    fn stopped(&self) -> bool {
        self.stop.is_some_and(|s| s.load(Ordering::SeqCst))
    }

    fn reserve(&self, bytes: u64) -> Reservation {
        self.budget
            .reserve(usize::try_from(bytes).unwrap_or(usize::MAX), || {})
    }

    /// Count `bytes` more of painted pages, if they fit the budget.
    fn hold(&self, bytes: usize) -> bool {
        self.held
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |held| {
                held.checked_add(bytes).filter(|&h| h <= self.paint_budget)
            })
            .is_ok()
    }
}

/// One side of a sheet as the step sees it.
#[derive(Clone, Copy)]
pub struct SideInput<'a> {
    /// The side's file as the run was given it: the frame the mirror is taken
    /// in.
    pub file: &'a [u8],
    /// The bytes the run decodes for the page as shown: the file, or its
    /// turned copy ([`Recognition::bytes`]).
    pub shown: &'a [u8],
    /// Vision's page, upright.
    pub page: &'a vision::Page,
    /// The turn the orientation step gave the page.
    pub turn: Turn,
}

/// What the step did to one side.
#[derive(Debug, Clone)]
pub struct SideResult {
    /// The verdict on each of Vision's words, line by line (empty if the
    /// side was not judged).
    pub verdicts: Vec<Verdict>,
    /// Per word of Vision's page, whether it was removed in the end.
    pub removed: Vec<bool>,
    /// Vision's page without the removed words; `None` if none was removed.
    pub page: Option<vision::Page>,
    /// The page as shown with them painted out, if it was painted.
    pub painted: Option<PaintedPage>,
    /// The boxes of the removed words.
    pub removed_boxes: Vec<vision::Rect>,
    /// The counts.
    pub report: Report,
}

impl SideResult {
    /// A side left as it is, with `report`.
    fn unchanged(page: &vision::Page, verdicts: Vec<Verdict>, report: Report) -> Self {
        let words = page.lines.iter().map(|l| l.words.len()).sum();
        Self {
            verdicts,
            removed: vec![false; words],
            page: None,
            painted: None,
            removed_boxes: Vec::new(),
            report,
        }
    }

    /// A side that was not judged, and why.
    fn not_checked(page: &vision::Page, why: &str, elapsed: Duration) -> Self {
        let report = Report {
            words: page.lines.iter().map(|l| l.words.len()).sum(),
            elapsed,
            skipped: Some(why.to_owned()),
            ..Report::default()
        };
        Self::unchanged(page, Vec::new(), report)
    }
}

/// What the step did to a run.
#[derive(Debug, Default)]
pub(super) struct Cleared {
    /// Per page, what was removed; `None` for a page whose other side is
    /// not in the run.
    pub reports: Vec<Option<Report>>,
    /// Per page that lost words, the page as shown with them painted out,
    /// as the cutter encodes a page.
    pub painted: Vec<Option<Vec<u8>>>,
    /// Per page, the boxes of the words removed from it.
    pub removed: Vec<Vec<vision::Rect>>,
}

/// Judge every sheet of `pairing` in the run (`images` as the run was given them,
/// `recognition` Vision's pages), remove the bleed-through from
/// `recognition`'s pages and paint it out of the pages as shown.
pub(super) fn clear<B: AsRef<[u8]> + Sync>(
    images: &[B],
    recognition: &mut Recognition,
    pairing: &Pairing,
    settings: &Settings<'_>,
    limits: &Limits<'_>,
) -> Cleared {
    let n = images.len();
    let mut cleared = Cleared {
        reports: vec![None; n],
        painted: vec![None; n],
        removed: vec![Vec::new(); n],
    };
    if recognition.pages.len() != n {
        return cleared;
    }
    // A Vision read that did not answer in time ends the run with that
    // error: nothing more is started.
    if recognition
        .pages
        .iter()
        .any(|p| p.as_ref().is_err_and(VisionError::is_timeout))
    {
        return cleared;
    }
    let pairs: Vec<(usize, usize)> = pairing
        .pairs()
        .into_iter()
        .filter(|&(p, q)| p < n && q < n)
        .collect();
    if pairs.is_empty() {
        return cleared;
    }
    let results = judge_pairs(images, recognition, &pairs, settings, limits);
    for (page, result) in results.into_iter().enumerate() {
        let Some(result) = result else {
            continue;
        };
        if let Some(new) = result.page {
            recognition.pages[page] = Ok(new);
        }
        cleared.painted[page] = result.painted.map(|p| p.bytes);
        cleared.removed[page] = result.removed_boxes;
        cleared.reports[page] = Some(result.report);
    }
    cleared
}

/// Each page's result (`None` for a page in no pair), the sheets judged
/// [`THREADS`] at a time. A sheet not started because the run was stopped
/// is reported so.
fn judge_pairs<B: AsRef<[u8]> + Sync>(
    images: &[B],
    recognition: &Recognition,
    pairs: &[(usize, usize)],
    settings: &Settings<'_>,
    limits: &Limits<'_>,
) -> Vec<Option<SideResult>> {
    let slots: Vec<Mutex<Option<SideResult>>> = images.iter().map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let work = || {
        while !limits.stopped() {
            let Some(&(p, q)) = pairs.get(next.fetch_add(1, Ordering::SeqCst)) else {
                break;
            };
            let started = Instant::now();
            let results = catch_unwind(AssertUnwindSafe(|| {
                judge_pair(images, recognition, (p, q), settings, Some(limits))
            }));
            let results = match results {
                Ok(results) => results,
                Err(_) => [p, q].map(|page| {
                    recognition.pages[page].as_ref().ok().map(|vision| {
                        SideResult::not_checked(vision, "the check panicked", started.elapsed())
                    })
                }),
            };
            for (page, result) in [p, q].into_iter().zip(results) {
                *slots[page].lock().unwrap_or_else(PoisonError::into_inner) = result;
            }
        }
    };
    thread::scope(|scope| {
        let mut started = 0;
        for _ in 0..THREADS.min(pairs.len()) {
            // A thread that cannot start leaves its share to the others.
            if thread::Builder::new().spawn_scoped(scope, work).is_ok() {
                started += 1;
            }
        }
        if started == 0 {
            work();
        }
    });
    let mut results: Vec<Option<SideResult>> = slots
        .into_iter()
        .map(|slot| slot.into_inner().unwrap_or_else(PoisonError::into_inner))
        .collect();
    // The sheets the stop left alone.
    for &(p, q) in pairs {
        for page in [p, q] {
            if results[page].is_none()
                && let Ok(vision) = &recognition.pages[page]
            {
                results[page] = Some(SideResult::not_checked(vision, "stopped", Duration::ZERO));
            }
        }
    }
    results
}

/// One sheet of the run: its two pages' results, `None` for a page Vision
/// did not read.
fn judge_pair<B: AsRef<[u8]>>(
    images: &[B],
    recognition: &Recognition,
    (p, q): (usize, usize),
    settings: &Settings<'_>,
    limits: Option<&Limits<'_>>,
) -> [Option<SideResult>; 2] {
    let (front, back) = match (&recognition.pages[p], &recognition.pages[q]) {
        (Ok(front), Ok(back)) => (front, back),
        (front, back) => {
            let why = "Vision did not read both sides";
            return [front, back].map(|page| {
                page.as_ref()
                    .ok()
                    .map(|v| SideResult::not_checked(v, why, Duration::ZERO))
            });
        }
    };
    let input = |page: usize, vision| SideInput {
        file: images[page].as_ref(),
        shown: recognition.bytes(page, images[page].as_ref()),
        page: vision,
        turn: recognition.orientation(page).turn,
    };
    sheet([input(p, front), input(q, back)], settings, limits)
        .0
        .map(Some)
}

/// Both sides of one sheet judged, each against the other, and cleared, as
/// the run does it, for a caller outside the run (the measurement driver):
/// no budget, no stop flag, nothing held.
#[must_use]
pub fn clear_sheet(sides: [SideInput<'_>; 2], settings: &Settings<'_>) -> [SideResult; 2] {
    sheet(sides, settings, None).0
}

/// [`clear_sheet`], with the two sides' working rasters (front, back; each
/// in its file's frame, not mirrored) when both were made: what the blank
/// check's own-mark guard measures against
/// ([`crate::blank::show_through`]).
#[must_use]
pub fn clear_sheet_with_rasters(
    sides: [SideInput<'_>; 2],
    settings: &Settings<'_>,
) -> ([SideResult; 2], Option<[Raster; 2]>) {
    sheet(sides, settings, None)
}

/// Both sides of one sheet judged, each against the other (each decoded
/// once, in its file's frame, to grey, and reduced to the working raster),
/// then each side cleared ([`clear_side`]); with the rasters, when both were
/// made.
fn sheet(
    sides: [SideInput<'_>; 2],
    settings: &Settings<'_>,
    limits: Option<&Limits<'_>>,
) -> ([SideResult; 2], Option<[Raster; 2]>) {
    let started = Instant::now();
    let not_checked = |why: &str| {
        (
            sides.map(|s| SideResult::not_checked(s.page, why, started.elapsed())),
            None,
        )
    };
    if limits.is_some_and(Limits::stopped) {
        return not_checked("stopped");
    }
    // The sizes and the memory a decode takes, from the files' headers,
    // before anything is decoded.
    let header = |bytes: &[u8]| {
        catch_unwind(AssertUnwindSafe(|| settings.cutter.page_header(bytes)))
            .ok()
            .and_then(Result::ok)
            .flatten()
    };
    let heads = sides.map(|s| header(s.file));
    if let [Some(a), Some(b)] = heads
        && !bleed::sizes_comparable((a.width, a.height), (b.width, b.height))
    {
        return not_checked("the sides differ in size");
    }
    let working = heads
        .iter()
        .flatten()
        .map(crate::imageio::ImageHeader::working_bytes)
        .max()
        .unwrap_or(0);
    let reservation = limits.map(|l| l.reserve(working));
    let rasters = sides.map(|s| raster(s, settings));
    drop(reservation);
    let [own, other] = match rasters {
        [Ok(a), Ok(b)] => [a, b],
        [Err(why), _] | [_, Err(why)] => return not_checked(&why),
    };
    if !bleed::comparable(&own, &other) {
        return not_checked("the sides differ in size or resolution");
    }
    let judged = started.elapsed();
    let mirrored = [own.mirrored(), other.mirrored()];
    let rasters = [&own, &other];
    let mut k = 0;
    let results = sides.map(|side| {
        let started = Instant::now();
        let (own, other) = (rasters[k], &mirrored[1 - k]);
        k += 1;
        let s = Sides::new(own, other, &settings.params);
        let frame = Frame { turn: side.turn };
        let verdicts = bleed::judge(side.page, frame, &s, &settings.params);
        let show_through = bleed::sheet_shift(&verdicts)
            .map(|shift| ShowThrough::of(own, other, shift, &settings.params));
        clear_side(
            side,
            verdicts,
            show_through,
            settings,
            limits,
            judged + started.elapsed(),
        )
    });
    (results, Some([own, other]))
}

/// One side's grey pixels in its file's frame, reduced to the working
/// raster.
fn raster(side: SideInput<'_>, settings: &Settings<'_>) -> Result<Raster, String> {
    let vision = side.page;
    let (width, height) = match side.turn {
        Turn::Cw90 | Turn::Cw270 => (vision.height, vision.width),
        Turn::None | Turn::Cw180 => (vision.width, vision.height),
    };
    let whole = PixelRect {
        x: 0,
        y: 0,
        width,
        height,
    };
    let gray = catch_unwind(AssertUnwindSafe(|| {
        settings.cutter.cut_gray(side.file, &[whole])
    }))
    .unwrap_or_else(|_| vec![Err("the decoder panicked".to_owned())])
    .pop()
    .unwrap_or_else(|| Err("the cutter returned nothing".to_owned()))?;
    Raster::reduce(gray.pixels(), gray.width(), gray.height(), settings.dpi)
        .ok_or_else(|| "the side could not be reduced".to_owned())
}

/// Remove one side's bleed-through words (`verdicts`) from its page and
/// paint them, and its `show_through`, out of the page as shown. `elapsed`
/// is the time the side's judgement took.
#[allow(clippy::too_many_lines)] // one page: plan, mask, paint, check, keep
fn clear_side(
    side: SideInput<'_>,
    verdicts: Vec<Verdict>,
    show_through: Option<ShowThrough>,
    settings: &Settings<'_>,
    limits: Option<&Limits<'_>>,
    elapsed: Duration,
) -> SideResult {
    let started = Instant::now();
    let flags: Vec<bool> = verdicts.iter().map(|v| v.bleed).collect();
    let mut report = Report {
        words: flags.len(),
        judged: flags.iter().filter(|&&b| b).count(),
        ..Report::default()
    };
    if report.judged == 0 {
        report.elapsed = elapsed + started.elapsed();
        return SideResult::unchanged(side.page, verdicts, report);
    }
    let skip = |mut report: Report, verdicts: Vec<Verdict>, why: String| {
        report.elapsed = elapsed + started.elapsed();
        report.skipped = Some(why);
        SideResult::unchanged(side.page, verdicts, report)
    };
    let mut page = side.page.clone();
    let mut removal = bleed::remove(&mut page, &flags);
    let frame = Frame { turn: side.turn };
    let extra = match show_through {
        Some(s) => show_through_runs(&s, frame, (page.width, page.height)),
        None => Some(Vec::new()),
    };
    let Some(mask) = extra.and_then(|extra| mask::removed_mask(&page, &removal, extra)) else {
        return skip(
            report,
            verdicts,
            "its paint is over the mask budget".to_owned(),
        );
    };
    let mut removed = flags;
    let painted = if settings.paint {
        if limits.is_some_and(Limits::stopped) {
            return skip(report, verdicts, "stopped".to_owned());
        }
        let working = catch_unwind(AssertUnwindSafe(|| settings.cutter.page_header(side.shown)))
            .ok()
            .and_then(Result::ok)
            .flatten()
            .map_or(0, |h| h.working_bytes());
        let reservation = limits.map(|l| l.reserve(working));
        let painted = catch_unwind(AssertUnwindSafe(|| {
            settings.cutter.paint_page(side.shown, &mask.runs)
        }))
        .unwrap_or_else(|_| Err("the painter panicked".to_owned()));
        drop(reservation);
        let painted = match painted {
            Ok(painted) => painted,
            Err(why) => {
                return skip(
                    report,
                    verdicts,
                    format!("the page could not be painted: {why}"),
                );
            }
        };
        // A removed word stays removed only if all of its place was painted.
        let done = mask::merge_runs(painted.painted.clone());
        let positions: Vec<usize> = (0..removed.len()).filter(|&i| removed[i]).collect();
        for (&position, runs) in positions.iter().zip(&mask.words) {
            if mask::uncovered(runs, &done) {
                removed[position] = false;
                report.kept_unpainted += 1;
            }
        }
        Some(painted)
    } else {
        None
    };
    if report.kept_unpainted > 0 {
        page = side.page.clone();
        removal = bleed::remove(&mut page, &removed);
    }
    if removal.words.is_empty() {
        // Nothing is removed in the end: the page stays as it was.
        report.elapsed = elapsed + started.elapsed();
        return SideResult::unchanged(side.page, verdicts, report);
    }
    if let (Some(limits), Some(p)) = (limits, &painted)
        && !limits.hold(p.bytes.len())
    {
        return skip(
            report,
            verdicts,
            format!(
                "the run's painted pages would be over {} MiB",
                limits.paint_budget >> 20
            ),
        );
    }
    report.removed_words = removal.words.len();
    report.removed_lines = removal.lines;
    report.painted = painted.is_some();
    report.blocks_before = layout::group_page(side.page, settings.layout).blocks.len();
    report.blocks_after = layout::group_page(&page, settings.layout).blocks.len();
    report.elapsed = elapsed + started.elapsed();
    SideResult {
        verdicts,
        removed,
        page: Some(page),
        painted,
        removed_boxes: removal.words.iter().map(|w| w.bounds).collect(),
        report,
    }
}

/// The runs of the page as shown (`size`, turned from its file as `frame`
/// says) that `show_through` covers, row by row, left to right; `None` as
/// soon as they would be over the mask budget of a page
/// ([`mask::MAX_PAGE_BYTES`]).
fn show_through_runs(
    show_through: &ShowThrough,
    frame: Frame,
    size: (u32, u32),
) -> Option<Vec<mask::Run>> {
    let limit = mask::MAX_PAGE_BYTES / size_of::<mask::Run>();
    let mut runs = Vec::new();
    for y in 0..size.1 {
        let mut start = None;
        for x in 0..=size.0 {
            let on = x < size.0 && show_through.covers(frame, (x, y), size);
            match (on, start) {
                (true, None) => start = Some(x),
                (false, Some(x0)) => {
                    if runs.len() == limit {
                        return None;
                    }
                    runs.push(mask::Run { y, x0, x1: x });
                    start = None;
                }
                _ => {}
            }
        }
    }
    Some(runs)
}
