//! The end-to-end run: page JPEGs in, one corrected searchable PDF out.
//!
//! Per page:
//!
//! 1. **Vision** reads the page ([`vision`]): lines with word boxes.
//!    With [`Options::bleed_through`], each page whose other side of the
//!    sheet is in the run then loses the words that are that side showing
//!    through the paper ([`bleed`], `sheets.rs`), and every later step cuts
//!    from the page with those words painted out. A page reader of such a
//!    page waits for this step instead of reading while Vision works.
//! 2. **Layout** groups the lines into blocks in reading order ([`layout`]),
//!    and the page's words are numbered in that flattened order: all words of
//!    the first block, then of the second, and so on. That is the order in
//!    which a model reads a column-aware page, and the order in which
//!    [`correct::correct_with_layout`] first aligns every reading. It is
//!    also given each line's word range and each block's line range
//!    ([`Layout::line_ranges`]), to find another order of the lines for a
//!    reading that does not follow this one.
//! 3. **Readers** transcribe ([`crate::reader`]) at their [`Scope`]. No reader
//!    changes its text because of Vision's: `engine:ovis` is sent Vision's
//!    text only as a drafting hint for speculative decoding
//!    ([`Reader::wants_hints`]), which never changes its output, and
//!    `engine:paddle` never sees it. A `page`
//!    reader gets the whole page image, concurrently with Vision (except as
//!    step 1 says). A `block`
//!    reader gets one lossless crop per layout block ([`crop`]): the block's
//!    bounds plus a margin of half the page's median line height, cut from the
//!    page's JPEG as the run was given it, at full resolution, all of a page's
//!    crops from one decode.
//!    Every call of both kinds goes through one pool of [`Options::workers`]
//!    threads (see [`prepare`]), except the calls of a reader that takes
//!    whole-document batches ([`Reader::batch_limit`], the local model
//!    engines): it gets all of the document's items of its scope in batches,
//!    on one extra thread that runs one batch at a time. A page that Vision
//!    found no word on once the bleed-through step is done is left out of
//!    the page items queued after Vision answers (`Run::wordless`): a page
//!    reading only confirms or disputes Vision's words, so it could add
//!    nothing; its summary says the reader was not asked
//!    ([`ReaderStats::skipped`]: no call, no failure). Each reading is
//!    cleaned by [`sanitise`] and
//!    becomes a [`correct::Reading`]: a page reading spans every word, a block
//!    reading only its block's words. A call that fails (or a crop that cannot
//!    be cut) costs its own reading only.
//! 4. **Correction** ([`correct::correct_with_layout`]) decides for each
//!    word; the decisions are applied by [`decide_word`]:
//!    - **Classes.** A reading that passes the guardrail in layout order is
//!      class A; one that passes only in its own order of the lines is class
//!      B and is reported as *kept re-ordered: confirms and disputes only*
//!      (see [`correct`]'s docs, "Classes"). A replacement is applied only on
//!      class-A votes: one whose supporters include a class-B reading, or on
//!      a word where a class-B reading agrees with Vision, is a dispute.
//!      [`correct::correct_with_layout`] never decides such a replacement;
//!      [`decide_word`] checks it again where text changes.
//!    - **Moved texts.** A replacement needs two supporters whose votes are
//!      not [moved](correct::WordVote::moved) (the text may be a
//!      neighbouring cell's, from a reading that took a table's cells in
//!      another order) and not [beside an
//!      insertion](correct::WordVote::beside_insertion) (the reader may have
//!      split the word and slipped a count across the split, `$1,000` read
//!      as `$1, 0000`); else it is a dispute. Also checked by both.
//!    - **Count rule.** A word where two of Vision's text, the replacement
//!      and the readers' texts differ only in how many times a character
//!      repeats ([`correct::count`]) is [`Applied::CountDispute`]: Vision's
//!      word, a dispute labelled `(count)` in the summary, which the
//!      tiebreaker is asked to count. Checked first, by
//!      [`correct::correct_with_layout`] and again by [`decide_word`].
//!    - **Fill-equal is `Same`.** A reading's word that differs from Vision's
//!      only in the length or characters of a fill run (leader dots, the
//!      underscores of a blank, a rule: [`correct::fill::differ_only_in_fill`],
//!      `Total.....100` against `Total...100`) votes `Same`: no count
//!      dispute, no tiebreak, Vision's text kept. Nothing is rewritten or
//!      deleted because of fill (see [`correct`]'s docs, "Comparison
//!      rules").
//!    - `Keep`: Vision's word.
//!    - `Replace`: the replacement, except under the digit rule and the
//!      similarity guard below ([`apply_decision`]).
//!    - **Similarity guard.** A replacement is applied only if the character
//!      edit distance between Vision's word and the replacement, divided by
//!      the longer length (case-sensitive, after trimming), is at most
//!      0.5 ([`is_similar`]). Otherwise it is downgraded to a dispute
//!      and counted as *held: dissimilar*. Two readers that agree on an
//!      unrelated word are most likely both misaligned, not both right.
//!    - `Dispute`: Vision's word, counted and reported. With `--tiebreak`
//!      tiers the disputes (and the replacements held back as dissimilar or by
//!      the digit rule) are settled afterwards, over the page's
//!      [`TextLayer`], by [`tiebreak::run`]; a dispute no tier settles keeps
//!      Vision's word.
//!    - **Digit rule.** A word whose Vision text or replacement contains an
//!      ASCII digit is replaced only if at least two readers agree on the
//!      replacement; otherwise it is *held* (Vision's word is kept and it is
//!      reported). [`correct::correct`] itself replaces only on agreement of
//!      two or more readings, so the rule never holds anything back
//!      and with fewer than two readers no word is replaced at all; the rule
//!      is checked here anyway so it stays true if that rule is relaxed.
//!    - **Regroups and insertions** are not applied, as [`correct`]'s docs
//!      specify: a regroup (a merge or split with the same characters) counts
//!      as the same text, so Vision's words and boxes stay; an insertion is a
//!      reading word with no Vision word and is never placed. Both are
//!      counted in the summary, from class-A readings only. No position is
//!      derived for any word.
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
pub mod compact;
pub mod crop;
mod lane;
mod pages;
pub mod place;
mod pool;
pub mod rows;
pub mod sheets;
pub mod textlayer;

use std::fmt;
use std::io::Write;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Sender;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::bleed;
pub use crate::correct::is_similar;
use crate::correct::{self, Class, Decision, Outcome, Params, Reading, Source, Vote, WordVote};
use crate::imageio::{GrayImage, PixelRect};
use crate::layout::{self, Layout};
use crate::missed;
use crate::orient::{self, PageOrientation, Recognition};
use crate::pageimage::Stored;
use crate::pdf::baseline::Fit;
use crate::pdf::meta::Metadata;
use crate::pdf::{self, Baseline, PageReport, PdfError, PdfWriter};
use crate::reader::engine::pixel_scale;
use crate::reader::sanitise::sanitise;
use crate::reader::{
    PADDLEOCR_MAX_PIXELS, PageHint, PagePolicy, ReadError, Reader, Scope, StripPolicy,
};
use crate::tiebreak::{self, TierStats};
use crate::vision::{self, Point, VisionError};
use crop::{Cutter, ImageIoCutter, MaskedRect, strips};
use pool::{
    CancelOnDrop, CloseOnDrop, Crop, CropBudget, Done, Job, LaneEnd, Latch, Payload, Queue,
};
pub use textlayer::{TextLayer, WordEdit};

/// Default number of reader calls in flight at once.
pub const DEFAULT_WORKERS: usize = 8;

/// Default scan resolution, in dots per inch.
pub const DEFAULT_DPI: f64 = 300.0;

/// The lowest resolution `scand process --dpi` accepts.
pub const MIN_DPI: f64 = 50.0;

/// The highest resolution `scand process --dpi` accepts.
pub const MAX_DPI: f64 = 2400.0;

/// Whether `jpeg` ends with an end-of-image marker (`FF D9`), allowing zero
/// padding after it. A scan cut short by a failed transfer does not, and
/// embedding it would put a half-decodable image in a PDF that looks fine.
#[must_use]
pub fn jpeg_is_complete(jpeg: &[u8]) -> bool {
    let end = jpeg.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
    jpeg[..end].ends_with(&[0xFF, 0xD9])
}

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
    /// The margin around a block crop, as a multiple of the page's median
    /// line height. Default [`crop::DEFAULT_MARGIN_FACTOR`].
    pub crop_margin: f64,
    /// Keep what every reader returned in [`PreparedPage::readings`] (for
    /// `--dump-readings`). Off by default: raw readings are the page's text,
    /// and a run that does not write them out has no reason to hold them
    /// after the page is corrected.
    pub keep_readings: bool,
    /// The most bytes of block crops that are cut but not yet read, across
    /// the worker pool and the batch lane (at least one crop is always let
    /// through). Default [`DEFAULT_CROP_BUDGET`].
    pub crop_budget: usize,
    /// Add the words Vision missed (`--recover-missed`, [`crate::missed`]):
    /// `Some` with the second Vision pass to use
    /// ([`missed::reread_with_vision`]; tests pass their own). Default
    /// `None`: off, and the run is as without the stage.
    pub recover_missed: Option<missed::Reread>,
    /// Remove the words that are bleed-through from the other side of the
    /// sheet (`--bleed-through`, [`crate::bleed`]): `Some` with which pages
    /// of the run are the two sides of one sheet. Default `None`: off, and
    /// the run is as without the step.
    pub bleed_through: Option<bleed::Pairing>,
    /// The most bytes of pages with their bleed-through painted out that
    /// a run keeps for its later steps ([`sheets`]); a page whose painted
    /// copy would take the run over it keeps its words. Default
    /// [`DEFAULT_PAINT_BUDGET`].
    pub paint_budget: usize,
}

/// The default [`Options::crop_budget`]: 256 MiB.
pub const DEFAULT_CROP_BUDGET: usize = 256 << 20;

/// The default [`Options::paint_budget`]: 512 MiB.
pub const DEFAULT_PAINT_BUDGET: usize = 512 << 20;

impl Default for Options {
    fn default() -> Self {
        Self {
            workers: DEFAULT_WORKERS,
            dpi: DEFAULT_DPI,
            params: Params::default(),
            layout: layout::Options::default(),
            crop_margin: crop::DEFAULT_MARGIN_FACTOR,
            keep_readings: false,
            crop_budget: DEFAULT_CROP_BUDGET,
            recover_missed: None,
            bleed_through: None,
            paint_budget: DEFAULT_PAINT_BUDGET,
        }
    }
}

/// One reader call on one page: the whole page, or one block's crop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadOutcome {
    /// The reader's label.
    pub reader: String,
    /// The layout block this call read, or `None` for a whole-page call.
    pub block: Option<usize>,
    /// When the call started, as an offset from the start of the run.
    pub started: Duration,
    /// How long the call took.
    pub elapsed: Duration,
    /// The reader's text as returned (not yet sanitised), or why it has none.
    pub result: Result<String, ReadError>,
}

/// A configured reader as the page summary names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReaderInfo {
    /// The reader's label.
    pub name: String,
    /// What one of its calls reads.
    pub scope: Scope,
}

impl ReaderInfo {
    /// The labels and scopes of `readers`, in order.
    #[must_use]
    pub fn of(readers: &[Box<dyn Reader>]) -> Vec<Self> {
        readers
            .iter()
            .enumerate()
            .map(|(i, r)| Self {
                name: pool::safe_name(r.as_ref(), i),
                scope: pool::safe_scope(r.as_ref()),
            })
            .collect()
    }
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
    /// A count dispute ([`Applied::CountDispute`]): two of the texts differ
    /// only in how many times a character repeats. The tiebreaker is asked
    /// to count; the summary labels it.
    pub count: bool,
}

/// A reading that took no part in the correction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscardedReading {
    /// The reader's label.
    pub reader: String,
    /// The layout block of a block reading, `None` for a page reading.
    pub block: Option<usize>,
    /// Why: the reader failed, or the guardrail dropped the reading. Safe to
    /// print: a classified error kind, or counts.
    pub reason: String,
    /// The same reason with the raw detail of a failure (an error body, a
    /// diagnostic), which can hold document text; only
    /// [`PageSummary::with_text`] prints it.
    pub private_reason: Option<String>,
}

/// A reading that failed the guardrail in Vision's order and was kept in its
/// own order of Vision's lines ([`correct::Class::Reordered`]): it confirms
/// and disputes words, and never makes a replacement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReorderedReading {
    /// The reader's label.
    pub reader: String,
    /// The layout block of a block reading, `None` for a page reading.
    pub block: Option<usize>,
    /// The guardrail's counts in both orders. Safe to print.
    pub reason: String,
}

/// What one reader did on one page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReaderStats {
    /// The reader's label.
    pub reader: String,
    /// What one of its calls reads.
    pub scope: Scope,
    /// Calls made (a block whose crop could not be cut counts as a failed
    /// call: its reading is lost all the same).
    pub calls: usize,
    /// Calls that gave no text.
    pub failed: usize,
    /// Readings the guardrail dropped.
    pub discarded: usize,
    /// Readings kept in their own order of the lines (class B).
    pub reordered: usize,
    /// Wall time from the first call's start to the last call's end (for a
    /// page reader, the one call's time; for a block reader the calls
    /// overlap).
    pub wall: Duration,
    /// The page reader was not asked about this page: Vision found no word
    /// on it (after the bleed-through step), and a page reading can only
    /// confirm or dispute Vision's words. Not a failure: no call, no
    /// reading, no vote.
    pub skipped: bool,
}

/// What cutting a page's block crops cost.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CropStats {
    /// Crops made.
    pub cut: usize,
    /// Crops that could not be made.
    pub failed: usize,
    /// Crops with more pixels than `PaddleOCR-VL` takes without downsizing
    /// ([`PADDLEOCR_MAX_PIXELS`]).
    pub oversize: usize,
    /// Time for the page: one decode and every crop.
    pub elapsed: Duration,
}

/// How many strips a block was cut into for one reader that cuts strips.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockStrips {
    /// The reader's label.
    pub reader: String,
    /// The layout block.
    pub block: usize,
    /// The strips it was read as; 1: it was read whole (not cut).
    pub strips: usize,
}

/// What a reader that asked for reshaped pages ([`PagePolicy`]) was sent for
/// one page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageInput {
    /// The reader's label.
    pub reader: String,
    /// What was done, or why the page was sent as scanned
    /// ([`compact::Outcome`]); counts only.
    pub detail: String,
}

/// Wall-clock times of a run's stages: its `timings:` lines
/// ([`Display`](fmt::Display), counts, labels and seconds only).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StageTimes {
    /// Vision's first pass, orientation included.
    pub vision: Duration,
    /// The bleed-through step (`None`: off, and not in the line).
    pub bleed: Option<Duration>,
    /// Layout, cutting and encoding the block crops and making the pages
    /// as shown: the run's own work from the bleed-through step until every
    /// item was handed to the readers (waits for crop-budget room included).
    pub cutting: Duration,
    /// Per reader, in reader order: how long the run waited for it after
    /// the cutting was done.
    pub readers: Vec<ReaderTime>,
    /// The correction of every page.
    pub correction: Duration,
    /// The missed-words stage (`None`: off, or not run).
    pub missed: Option<MissedTimes>,
}

/// How long a run waited for one reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReaderTime {
    /// The reader's label.
    pub reader: String,
    /// For a reader served by the batch lane, the lane's calls of it and
    /// their summed time; `None` for a reader of the worker pool. A call is
    /// one `read_batch`, which an engine may send as several requests (its
    /// own `engine request:` lines count those).
    pub lane: Option<(usize, Duration)>,
    /// Its calls (a lane reader's items).
    pub calls: usize,
    /// From the end of the cutting to the end of its last call (zero if it
    /// was done before).
    pub wait: Duration,
}

/// The times of the missed-words stage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MissedTimes {
    /// Planning (regions, the second Vision pass, the gates before the
    /// witness, the bands) in all, on its own thread.
    pub planning: Duration,
    /// The part of `planning` done while the readers were still at work.
    pub beside: Duration,
    /// The pages planned while the readers were still at work.
    pub pages_beside: usize,
    /// How long the run waited for the stage's planning after every reader
    /// call had returned (the witness's time not counted).
    pub after_readers: Duration,
    /// The witness reading its bands, after the readers.
    pub witness: Duration,
    /// The last gates and the composing of every page.
    pub finish: Duration,
}

impl fmt::Display for StageTimes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = |d: Duration| d.as_secs_f64();
        write!(f, "timings: vision pass 1 {:.2} s", s(self.vision))?;
        if let Some(bleed) = self.bleed {
            write!(f, "; bleed-through {:.2} s", s(bleed))?;
        }
        write!(
            f,
            "; layout+crop+encode {:.2} s; correction {:.2} s",
            s(self.cutting),
            s(self.correction)
        )?;
        if !self.readers.is_empty() {
            f.write_str("\ntimings: lane wait after the cutting:")?;
            for (n, r) in self.readers.iter().enumerate() {
                let sep = if n == 0 { " " } else { "; " };
                write!(f, "{sep}{} {:.2} s", r.reader, s(r.wait))?;
                match r.lane {
                    Some((lane_calls, busy)) => write!(
                        f,
                        " ({} items in {lane_calls} lane calls, busy {:.2} s)",
                        r.calls,
                        s(busy)
                    )?,
                    None => write!(f, " ({} calls)", r.calls)?,
                }
            }
        }
        if let Some(m) = &self.missed {
            write!(
                f,
                "\ntimings: missed words: planning {:.2} s ({:.2} s of it on {} pages beside \
                 the readers); waited {:.2} s for it after the readers; witness {:.2} s; \
                 finish {:.2} s",
                s(m.planning),
                s(m.beside),
                m.pages_beside,
                s(m.after_readers),
                s(m.witness),
                s(m.finish)
            )?;
        }
        Ok(())
    }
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
    /// Replacements withheld because the new text is not similar to Vision's
    /// (Vision's text kept; each is also in `disputed`).
    pub held_dissimilar: Vec<Replacement>,
    /// Readings that failed or were dropped by the guardrail.
    pub discarded: Vec<DiscardedReading>,
    /// Readings that failed the guardrail in Vision's order and were kept in
    /// their own order of the lines: confirms and disputes only.
    pub reordered: Vec<ReorderedReading>,
    /// Merges and splits that counted as the same text (not applied).
    pub regroups: usize,
    /// Reading words with no Vision word (not applied).
    pub insertions: usize,
    /// Every reader's calls on this page, in reader order.
    pub readers: Vec<ReaderStats>,
    /// The block crops cut for this page.
    pub crops: CropStats,
    /// For every reader that cuts strips, the strips of each block that went
    /// to it, in block order.
    pub strips: Vec<BlockStrips>,
    /// For every reader that asked for reshaped pages, what its page was
    /// sent as.
    pub page_inputs: Vec<PageInput>,
    /// What was done about the page's orientation ([`crate::orient`]);
    /// `None` when the run did not orient its pages (Vision's results were
    /// given as they are).
    pub orientation: Option<PageOrientation>,
    /// What the bleed-through step removed from Vision's words before the
    /// rest of the run (`None` with it off, or for a page whose other side
    /// was not in the run). `words` above is after the removal.
    pub bleed: Option<bleed::Report>,
    /// What each dispute tiebreak tier did on this page, in tier order (empty
    /// without `--tiebreak`).
    pub tiebreak: Vec<TierStats>,
    /// Every dispute that went through the tiebreak, with the candidates and
    /// what each tier did. Holds document text; printed only by
    /// [`PageSummary::with_text`].
    pub tiebreak_records: Vec<tiebreak::Record>,
    /// What the missed-words stage did on this page (`None` with it off).
    /// Its added words' text is printed only by [`PageSummary::with_text`].
    pub missed: Option<missed::Report>,
    /// Anything else worth saying (a correction that could not run).
    pub warnings: Vec<String>,
}

/// One line of the summary for a replacement, applied or held. The words
/// are printed only with `show_text`.
fn write_replacement(
    f: &mut fmt::Formatter<'_>,
    verb: &str,
    r: &Replacement,
    note: &str,
    show_text: bool,
) -> fmt::Result {
    if show_text {
        write!(
            f,
            "\n  {verb} word {}: {} -> {} ({}){note}",
            r.word,
            r.vision,
            r.text,
            r.readers.join(", ")
        )
    } else {
        write!(
            f,
            "\n  {verb} word {} ({}){note}",
            r.word,
            r.readers.join(", ")
        )
    }
}

/// A page summary with its document text: the words that were replaced,
/// held or disputed, and the raw detail of every failure. Made by
/// [`PageSummary::with_text`]; print it only when the user asked to see text
/// (`--show-text`).
#[derive(Debug, Clone, Copy)]
pub struct SummaryWithText<'a>(&'a PageSummary);

impl fmt::Display for SummaryWithText<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.write(f, true)
    }
}

impl PageSummary {
    /// The summary with the document text it holds (see
    /// [`SummaryWithText`]). Its [`Display`](fmt::Display) has none.
    #[must_use]
    pub fn with_text(&self) -> SummaryWithText<'_> {
        SummaryWithText(self)
    }

    /// How many of the disputes are count disputes ([`Dispute::count`]).
    #[must_use]
    pub fn count_disputes(&self) -> usize {
        self.disputed.iter().filter(|d| d.count).count()
    }
}

/// Safe to print anywhere: counts, word and block indices, reader names,
/// timings and classified error kinds, and no word of the document.
impl fmt::Display for PageSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write(f, false)
    }
}

impl PageSummary {
    /// The summary's first line: counts only.
    fn write_counts(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} words in {} lines, {} blocks; {} replaced, {} disputed",
            self.words,
            self.lines,
            self.blocks,
            self.replaced.len(),
            self.disputed.len()
        )?;
        let counts = self.count_disputes();
        if counts > 0 {
            write!(f, " ({counts} on a count)")?;
        }
        if !self.held.is_empty() {
            write!(f, ", {} held by the digit rule", self.held.len())?;
        }
        if !self.held_dissimilar.is_empty() {
            write!(f, ", {} held: dissimilar", self.held_dissimilar.len())?;
        }
        write!(
            f,
            "; {} regroups and {} insertions (not applied)",
            self.regroups, self.insertions
        )
    }

    fn write(&self, f: &mut fmt::Formatter<'_>, show_text: bool) -> fmt::Result {
        self.write_counts(f)?;
        for r in &self.replaced {
            write_replacement(f, "replaced", r, "", show_text)?;
        }
        for r in &self.held {
            write_replacement(f, "held", r, "; digits need two readers", show_text)?;
        }
        for r in &self.held_dissimilar {
            write_replacement(f, "held", r, "; not similar to Vision's word", show_text)?;
        }
        for d in &self.disputed {
            write_dispute(f, d, show_text)?;
        }
        for d in &self.discarded {
            let reason = match (&d.private_reason, show_text) {
                (Some(private), true) => private,
                _ => &d.reason,
            };
            match d.block {
                Some(b) => write!(f, "\n  discarded {} (block {b}): {reason}", d.reader)?,
                None => write!(f, "\n  discarded {}: {reason}", d.reader)?,
            }
        }
        for r in &self.reordered {
            match r.block {
                Some(b) => write!(
                    f,
                    "\n  kept re-ordered {} (block {b}): confirms and disputes only; {}",
                    r.reader, r.reason
                )?,
                None => write!(
                    f,
                    "\n  kept re-ordered {}: confirms and disputes only; {}",
                    r.reader, r.reason
                )?,
            }
        }
        for w in &self.warnings {
            write!(f, "\n  warning: {w}")?;
        }
        if self.crops.cut + self.crops.failed > 0 {
            write!(
                f,
                "\n  crops: {} cut, {} failed, {} over {} px in {:.2}s",
                self.crops.cut,
                self.crops.failed,
                self.crops.oversize,
                PADDLEOCR_MAX_PIXELS,
                self.crops.elapsed.as_secs_f64()
            )?;
        }
        if let Some(orientation) = &self.orientation {
            write!(f, "\n  orientation: {orientation}")?;
        }
        if let Some(bleed) = &self.bleed {
            write!(f, "\n  {bleed}")?;
        }
        self.write_strips(f)?;
        for input in &self.page_inputs {
            write!(f, "\n  page input ({}): {}", input.reader, input.detail)?;
        }
        for r in &self.readers {
            if r.skipped {
                write!(
                    f,
                    "\n  reader {} ({}): not asked: Vision found no words to confirm or dispute",
                    r.reader, r.scope
                )?;
                continue;
            }
            write!(
                f,
                "\n  reader {} ({}): calls {}, failed {}, discarded {}, re-ordered {}, wall {:.2}s",
                r.reader,
                r.scope,
                r.calls,
                r.failed,
                r.discarded,
                r.reordered,
                r.wall.as_secs_f64()
            )?;
        }
        for tier in &self.tiebreak {
            write!(f, "\n  {tier}")?;
        }
        if let Some(missed) = &self.missed {
            f.write_str("\n  ")?;
            missed.write(f, show_text)?;
        }
        if show_text {
            for record in &self.tiebreak_records {
                f.write_str("\n  ")?;
                record.write(f)?;
            }
        }
        Ok(())
    }
}

impl PageSummary {
    /// One line per reader that cuts strips: the blocks that were cut and
    /// into how many strips, and how many blocks were read whole.
    fn write_strips(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut seen: Vec<&str> = Vec::new();
        for entry in &self.strips {
            if seen.contains(&entry.reader.as_str()) {
                continue;
            }
            seen.push(&entry.reader);
            let mine = || self.strips.iter().filter(|s| s.reader == entry.reader);
            let cut: Vec<String> = mine()
                .filter(|s| s.strips > 1)
                .map(|s| format!("block {} in {}", s.block, s.strips))
                .collect();
            let whole = mine().filter(|s| s.strips <= 1).count();
            let cut = if cut.is_empty() {
                "no block cut".to_owned()
            } else {
                cut.join(", ")
            };
            write!(
                f,
                "\n  strips ({}): {cut}; {whole} blocks read whole",
                entry.reader
            )?;
        }
        Ok(())
    }
}

/// One disputed word's line of a page summary; its words only with `show_text`.
fn write_dispute(f: &mut fmt::Formatter<'_>, d: &Dispute, show_text: bool) -> fmt::Result {
    let alternatives: Vec<String> = d
        .alternatives
        .iter()
        .map(|a| {
            let readers = a.readers.join(", ");
            match (&a.text, show_text) {
                (Some(text), true) => format!("{text} ({readers})"),
                (None, true) => format!("<missing> ({readers})"),
                (_, false) => format!("({readers})"),
            }
        })
        .collect();
    let label = if d.count { " (count)" } else { "" };
    if show_text {
        write!(
            f,
            "\n  disputed word {}{label}: {} vs {}",
            d.word,
            d.vision,
            alternatives.join(" | ")
        )
    } else {
        write!(
            f,
            "\n  disputed word {}{label}: {} alternative(s) {}",
            d.word,
            d.alternatives.len(),
            alternatives.join(" | ")
        )
    }
}

/// One page ready for the writer.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PreparedPage {
    /// The text layer's lines, block by block in layout order.
    pub lines: Vec<pdf::Line>,
    /// What happened.
    pub summary: PageSummary,
    /// What every reader returned, as it came (for `--dump-readings`).
    pub readings: Vec<ReadOutcome>,
    /// The page's words with their current text, kept so that the dispute
    /// tiebreaker can read and correct them ([`PreparedPage::retext`]). Set
    /// by [`prepare_page`]; `None` for a page built by hand.
    pub text: Option<TextLayer>,
    /// The words that the missed-words stage added, and every candidate it
    /// dropped ([`crate::missed`]); `None` with the stage off. The added
    /// words are in [`lines`](Self::lines) but never in
    /// [`text`](Self::text): they are not corrected, never vote and the
    /// tiebreaker never sees them.
    pub missed: Option<missed::Outcome>,
}

impl PreparedPage {
    /// Apply tiebreak edits to the page's words and rebuild
    /// [`lines`](Self::lines) from them (the added words placed again).
    /// Returns how many words changed; 0 (and nothing rebuilt) for a page
    /// without a [`TextLayer`] or with no effective edit. Positions stay
    /// Vision's.
    pub fn retext(&mut self, edits: &[WordEdit]) -> usize {
        let Some(text) = self.text.as_mut() else {
            return 0;
        };
        let changed = text.apply(edits);
        if changed > 0 {
            self.lines = text.lines();
            if let Some(outcome) = &mut self.missed {
                missed::settle(outcome, &self.lines);
                self.summary.missed = Some(outcome.report.clone());
                self.lines = missed::compose(std::mem::take(&mut self.lines), outcome);
            }
        }
        changed
    }

    /// The words Vision must read on the page's stored picture (the reading
    /// check, [`crate::pageimage::verify`]): each word of the text layer
    /// that Vision found (not an added word), with the text layer's text and
    /// Vision's own reading of the scan when a reader changed it
    /// ([`crate::pageimage::verify::expected_of`], from the places the
    /// [`TextLayer`] holds). A page built by hand, without a text layer,
    /// gives its lines' words as they are.
    #[must_use]
    pub fn expected_words(&self) -> Vec<crate::pageimage::verify::Expected> {
        use crate::pageimage::verify;
        match &self.text {
            Some(text) => verify::expected_of(text.vision(), text.kept_words()),
            None => self
                .lines
                .iter()
                .flat_map(|l| &l.words)
                .filter(|w| w.added.is_none() && !w.text.is_empty())
                .map(|w| verify::Expected {
                    x: w.x,
                    y: w.y,
                    width: w.width,
                    height: w.height,
                    texts: vec![w.text.clone()],
                })
                .collect(),
        }
    }

    /// The page's text as the name model is given it: its
    /// [`base_lines`](Self::base_lines) in reading order, one per line, the
    /// words of each joined by a space.
    #[must_use]
    pub fn reading_text(&self) -> String {
        self.base_lines()
            .iter()
            .map(|line| {
                line.words
                    .iter()
                    .map(|w| w.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The page's lines without the added words: Vision's words as
    /// corrected, for uses that must not rest on the second pass (the
    /// document's name).
    #[must_use]
    pub fn base_lines(&self) -> Vec<pdf::Line> {
        if self.missed.is_none() {
            return self.lines.clone();
        }
        self.lines
            .iter()
            .filter_map(|line| {
                let words: Vec<pdf::Word> = line
                    .words
                    .iter()
                    .filter(|w| w.added.is_none())
                    .cloned()
                    .collect();
                (!words.is_empty()).then(|| pdf::Line {
                    words,
                    ..line.clone()
                })
            })
            .collect()
    }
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
    /// A reader worker thread could not be created.
    Spawn(std::io::ErrorKind),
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
            Self::Spawn(kind) => write!(f, "a reader worker thread could not start ({kind})"),
        }
    }
}

impl std::error::Error for PipelineError {}

/// A [`PipelineError`] with the document text its cause may carry. Made by
/// [`PipelineError::reveal`]; print it only when the user asked to see text.
#[derive(Debug, Clone, Copy)]
pub struct ErrorWithText<'a>(&'a PipelineError);

impl fmt::Display for ErrorWithText<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            PipelineError::Vision { page, error } => {
                write!(f, "page {}: {}", page + 1, error.reveal())
            }
            other => write!(f, "{other}"),
        }
    }
}

impl PipelineError {
    /// This error with the recognised text its cause may carry.
    #[must_use]
    pub fn reveal(&self) -> ErrorWithText<'_> {
        ErrorWithText(self)
    }
}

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
    /// A replacement that is not similar to Vision's word; Vision's word is
    /// kept and the word is disputed.
    Dissimilar(String),
    /// Conflicting evidence; Vision's word is kept.
    Dispute,
    /// A dispute in which two of the texts (Vision's, the replacement, any
    /// reading's) differ only in how many times a character repeats
    /// ([`correct::differ_in_count`]); Vision's word is kept and the
    /// tiebreaker is asked to count.
    CountDispute,
}

/// Apply the class rule and then [`apply_decision`] to one Vision word: its
/// text `vision`, its decision, and the votes on it
/// ([`Outcome::votes_for`]). This is the decision [`prepare_page`] applies.
///
/// A replacement is applied only on class-A votes ([`Class::InOrder`]): if a
/// reading that supports it is class B, or a class-B reading votes `Same` on
/// the word, it becomes [`Applied::Dispute`]. [`correct::correct_with_layout`]
/// never decides such a replacement; this keeps the rule true at the point
/// where text changes. In the same way, a replacement that has a supporter
/// whose vote is [moved](WordVote::moved) or [beside an
/// insertion](WordVote::beside_insertion) and fewer than two supporters whose
/// votes are neither is [`Applied::Dispute`].
///
/// The count rule comes first: a word where two of Vision's text, the
/// replacement and the texts of `votes` [differ only in a
/// count](correct::differ_in_count) is [`Applied::CountDispute`], whatever
/// the decision ([`correct::correct_with_layout`] never decides such a
/// replacement either).
///
/// `decision` and `votes` must come from the same [`Outcome`], for the same
/// word: `decision` is `outcome.decisions[n]` and `votes` is
/// `outcome.votes_for(n)`. The class rule reads the classes of the readers
/// the decision names from `votes`; with votes of another outcome or word it
/// checks the wrong readings, and a replacement can pass that a class-B
/// reading supports.
#[must_use]
pub fn decide_word(vision: &str, decision: &Decision, votes: &[WordVote]) -> Applied {
    let replacement = match decision {
        Decision::Replace { text, .. } => Some(text.as_str()),
        Decision::Keep | Decision::Dispute { .. } => None,
    };
    let read = votes.iter().filter_map(|v| match &v.vote {
        Vote::Different(text) => Some(text.as_str()),
        Vote::Same | Vote::Missing => None,
    });
    if decision.is_count_dispute()
        || correct::has_count_difference(std::iter::once(vision).chain(replacement).chain(read))
    {
        return Applied::CountDispute;
    }
    if let Decision::Replace { readings, .. } = decision {
        let reordered = |reading: usize| {
            votes
                .iter()
                .any(|v| v.reading == reading && v.class == Class::Reordered)
        };
        let reordered_same = votes
            .iter()
            .any(|v| v.class == Class::Reordered && v.vote == Vote::Same);
        if reordered_same || readings.iter().any(|&r| reordered(r)) {
            return Applied::Dispute;
        }
        let flagged = readings
            .iter()
            .filter(|&&r| {
                votes
                    .iter()
                    .any(|v| v.reading == r && (v.moved || v.beside_insertion))
            })
            .count();
        if flagged > 0 && readings.len() - flagged < 2 {
            return Applied::Dispute;
        }
    }
    apply_decision(vision, decision)
}

/// Apply the guards to one decision for the Vision word `vision`: a dispute
/// that [is a count dispute](Decision::is_count_dispute), and a replacement
/// whose text [differs from Vision's only in a
/// count](correct::differ_in_count), are [`Applied::CountDispute`]; else a
/// replacement with a digit in either word needs two agreeing readers (else
/// it is [`Applied::Held`]), and a replacement that is not [`is_similar`] to
/// Vision's word is [`Applied::Dissimilar`], whatever the number of readers.
/// The count rule is checked first, then the digit rule.
#[must_use]
pub fn apply_decision(vision: &str, decision: &Decision) -> Applied {
    match decision {
        Decision::Keep => Applied::Keep,
        Decision::Dispute { .. } if decision.is_count_dispute() => Applied::CountDispute,
        Decision::Dispute { .. } => Applied::Dispute,
        Decision::Replace { text, .. } if correct::differ_in_count(vision, text) => {
            Applied::CountDispute
        }
        Decision::Replace { text, readings } => {
            let has_digit = |s: &str| s.bytes().any(|b| b.is_ascii_digit());
            if (has_digit(vision) || has_digit(text)) && readings.len() < 2 {
                Applied::Held(text.clone())
            } else if !is_similar(vision, text) {
                Applied::Dissimilar(text.clone())
            } else {
                Applied::Replace(text.clone())
            }
        }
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
    /// The layout block of each reading (`None` for a page reading), by
    /// reading index.
    reading_blocks: &'a [Option<usize>],
    /// The guardrail's change fraction, for the reasons.
    limit: f64,
}

/// What the readings said instead of Vision's text for one word, from the
/// votes of the readings that cover it: each distinct different text, and
/// "nothing here" (`None`), in order of first appearance, with the labels of
/// the readers that said so. A reading that agreed with Vision is not an
/// alternative. A text that only re-ordered (class-B) readings gave comes
/// after every text with class-A support, and in each class the texts that
/// differ in a count from Vision's text `vision` or from another come first
/// ([`class_a_first`]).
fn alternatives_of(vision: &str, votes: &[WordVote], reader_names: &[&str]) -> Vec<Alternative> {
    let mut out: Vec<Alternative> = Vec::new();
    let mut in_order: Vec<bool> = Vec::new();
    for WordVote {
        reading,
        vote,
        class,
        ..
    } in votes
    {
        let text = match vote {
            Vote::Same => continue,
            Vote::Different(text) => Some(text.as_str()),
            Vote::Missing => None,
        };
        let reader = reader_names
            .get(*reading)
            .map_or_else(String::new, |name| (*name).to_owned());
        if let Some(known) = out.iter().position(|a| a.text.as_deref() == text) {
            out[known].readers.push(reader);
            in_order[known] |= *class == Class::InOrder;
        } else {
            out.push(Alternative {
                text: text.map(str::to_owned),
                readers: vec![reader],
            });
            in_order.push(*class == Class::InOrder);
        }
    }
    class_a_first(vision, out, &in_order)
}

/// The alternatives of a word the correction step disputed: its candidates
/// after the first, which is Vision's own text, each with the labels of the
/// readers behind it, a text that only re-ordered (class-B) readings gave
/// last, and in each class the texts that differ in a count from another
/// first ([`class_a_first`]). `votes` are the word's.
fn dispute_alternatives(
    candidates: &[correct::Candidate],
    votes: &[WordVote],
    reader_names: &[&str],
) -> Vec<Alternative> {
    let others = &candidates[candidates.len().min(1)..];
    let in_order: Vec<bool> = others
        .iter()
        .map(|c| {
            c.sources.iter().any(|s| match s {
                Source::Reading(i) => votes
                    .iter()
                    .any(|v| v.reading == *i && v.class == Class::InOrder),
                Source::Vision => false,
            })
        })
        .collect();
    let alternatives = others
        .iter()
        .map(|c| Alternative {
            text: c.text.clone(),
            readers: c
                .sources
                .iter()
                .map(|s| match s {
                    Source::Vision => "Vision".to_owned(),
                    Source::Reading(i) => reader_names[*i].to_owned(),
                })
                .collect(),
        })
        .collect();
    let vision = candidates
        .first()
        .and_then(|c| c.text.as_deref())
        .unwrap_or_default();
    class_a_first(vision, alternatives, &in_order)
}

/// `alternatives` with those whose flag in `in_order` is set (some class-A
/// reading supports them) first; within each of the two classes, a text
/// that [differs only in a count](correct::differ_in_count) from Vision's
/// text `vision` or from another alternative's comes before the other
/// alternatives; otherwise each keeps its order. The tiebreaker caps its
/// candidates by cutting from the end, so this keeps a class-A candidate
/// from being cut in favour of one only a re-ordered reading gave, and the
/// texts of a count dispute that differ in a count from being cut in favour
/// of other variants (a dispute that is no count dispute has no such text,
/// and keeps its order). Compares every pair of texts, so it is for the few
/// alternatives of one word.
fn class_a_first(
    vision: &str,
    alternatives: Vec<Alternative>,
    in_order: &[bool],
) -> Vec<Alternative> {
    let counted: Vec<bool> = alternatives
        .iter()
        .enumerate()
        .map(|(i, a)| {
            a.text.as_deref().is_some_and(|text| {
                correct::differ_in_count(vision, text)
                    || alternatives.iter().enumerate().any(|(j, other)| {
                        j != i
                            && other
                                .text
                                .as_deref()
                                .is_some_and(|o| correct::differ_in_count(o, text))
                    })
            })
        })
        .collect();
    let mut ranked: Vec<(u8, Alternative)> = alternatives
        .into_iter()
        .zip(in_order)
        .zip(counted)
        .map(|((a, &in_order), counted)| (u8::from(!in_order) * 2 + u8::from(!counted), a))
        .collect();
    // Stable: each rank keeps its order.
    ranked.sort_by_key(|(rank, _)| *rank);
    ranked.into_iter().map(|(_, a)| a).collect()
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
        match decide_word(vision, decision, outcome.votes_for(n)) {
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
            Applied::Dissimilar(text) => {
                // Downgraded to a dispute: Vision's word stays, and the hold
                // is counted apart. The dispute keeps every aligned vote for
                // the word, not only the agreed text: a third reading (a
                // digit, or "nothing here") must reach the tiebreaker, or
                // the digit rule could be dodged.
                summary.disputed.push(Dispute {
                    word: n,
                    vision: vision.to_owned(),
                    alternatives: alternatives_of(
                        vision,
                        outcome.votes_for(n),
                        context.reader_names,
                    ),
                    // `decide_word` checks the count rule first.
                    count: false,
                });
                summary.held_dissimilar.push(Replacement {
                    word: n,
                    vision: vision.to_owned(),
                    text,
                    readers: supporters,
                });
            }
            applied @ (Applied::Dispute | Applied::CountDispute) => {
                let alternatives = match decision {
                    Decision::Dispute { candidates } => {
                        dispute_alternatives(candidates, outcome.votes_for(n), context.reader_names)
                    }
                    // A replacement the class rule or the count rule turned
                    // down.
                    _ => alternatives_of(vision, outcome.votes_for(n), context.reader_names),
                };
                summary.disputed.push(Dispute {
                    word: n,
                    vision: vision.to_owned(),
                    alternatives,
                    count: applied == Applied::CountDispute,
                });
            }
        }
    }
    summary.regroups = outcome.regroups.len();
    summary.insertions = outcome.insertions.len();
    for d in &outcome.discarded {
        summary.discarded.push(DiscardedReading {
            reader: context.reader_names[d.reading].to_owned(),
            block: context.reading_blocks[d.reading],
            reason: guardrail_reason(d, context.limit),
            private_reason: None,
        });
    }
    for r in &outcome.reordered {
        let d = &r.in_order;
        summary.reordered.push(ReorderedReading {
            reader: context.reader_names[d.reading].to_owned(),
            block: context.reading_blocks[d.reading],
            reason: format!(
                "{}; in its own order of the lines {} of {} words differ",
                guardrail_reason(d, context.limit),
                r.differing,
                r.total
            ),
        });
    }
}

/// The per-reader line of the summary: calls, failures, guardrail drops, and
/// the wall time from the first call's start to the last call's end.
/// `dropped` holds the label of every reading the guardrail discarded,
/// `reordered` of every reading kept as class B.
fn reader_stats(
    readers: &[ReaderInfo],
    outcomes: &[ReadOutcome],
    dropped: &[&str],
    reordered: &[&str],
) -> Vec<ReaderStats> {
    readers
        .iter()
        .map(|info| {
            let mine: Vec<&ReadOutcome> =
                outcomes.iter().filter(|o| o.reader == info.name).collect();
            let first = mine.iter().map(|o| o.started).min();
            let last = mine.iter().map(|o| o.started + o.elapsed).max();
            ReaderStats {
                reader: info.name.clone(),
                scope: info.scope,
                calls: mine.len(),
                failed: mine.iter().filter(|o| o.result.is_err()).count(),
                discarded: dropped.iter().filter(|n| **n == info.name).count(),
                reordered: reordered.iter().filter(|n| **n == info.name).count(),
                wall: first
                    .zip(last)
                    .map_or(Duration::ZERO, |(first, last)| last.saturating_sub(first)),
                skipped: false,
            }
        })
        .collect()
}

/// The readings of one page that can be aligned, with who gave them.
struct Gathered<'a> {
    /// One reading per call that gave usable text: the whole page for a page
    /// call, the block's words for a block call.
    readings: Vec<Reading>,
    /// The reader of each reading.
    names: Vec<&'a str>,
    /// The layout block of each reading (`None` for a page reading).
    blocks: Vec<Option<usize>>,
    /// The readers of readings that were set aside, one entry each, for the
    /// per-reader counts: a failed call is counted as failed, these as
    /// discarded.
    dropped: Vec<&'a str>,
}

/// Turn the outcomes of a page's reader calls into readings, setting aside
/// (and listing in `summary.discarded`) each call that failed, named a block
/// the page lacks, or gave a reading that is unusable. One bad reading costs
/// only itself: not the other readings of the page, and not the page.
fn gather_readings<'a>(
    outcomes: &'a [ReadOutcome],
    word_count: usize,
    spans: &[Range<usize>],
    block_count: usize,
    summary: &mut PageSummary,
) -> Gathered<'a> {
    let mut gathered = Gathered {
        readings: Vec::new(),
        names: Vec::new(),
        blocks: Vec::new(),
        dropped: Vec::new(),
    };
    for outcome in outcomes {
        let mut discard = |reason: String, private: Option<String>| {
            summary.discarded.push(DiscardedReading {
                reader: outcome.reader.clone(),
                block: outcome.block,
                reason,
                private_reason: private,
            });
        };
        let text = match &outcome.result {
            Ok(text) => text,
            Err(e) => {
                discard(
                    format!("failed: {e}"),
                    Some(format!("failed: {}", e.reveal())),
                );
                continue;
            }
        };
        let (label, span) = match outcome.block {
            None => (outcome.reader.clone(), Some(0..word_count)),
            Some(b) => (
                format!("{}#block{b}", outcome.reader),
                spans.get(b).cloned().filter(|s| !s.is_empty()),
            ),
        };
        let Some(span) = span else {
            discard(
                format!(
                    "block {} has no words on this page ({block_count} blocks)",
                    outcome.block.unwrap_or_default(),
                ),
                None,
            );
            continue;
        };
        let cleaned = match sanitise(text) {
            Ok(cleaned) => cleaned,
            Err(e) => {
                discard(format!("unusable reading: {e}"), None);
                gathered.dropped.push(&outcome.reader);
                continue;
            }
        };
        let reading = Reading::new(label, &cleaned, span);
        if !correct::fits(reading.span().len(), reading.words().len()) {
            discard(
                format!(
                    "too large to align ({} words against {} of Vision's)",
                    reading.words().len(),
                    reading.span().len()
                ),
                None,
            );
            gathered.dropped.push(&outcome.reader);
            continue;
        }
        gathered.readings.push(reading);
        gathered.names.push(&outcome.reader);
        gathered.blocks.push(outcome.block);
    }
    gathered
}

/// Everything between Vision and the PDF writer for one page: layout, words
/// in layout order, one reading per successful outcome (sanitised), the
/// correction, the decisions, and the PDF lines.
///
/// A page-scope outcome (`block` of `None`) is a reading of the whole page,
/// whose span is every word. A block outcome is a reading of one layout block
/// and its span is that block's word range ([`Layout::word_spans`]); an
/// outcome that names a block the page does not have, or one without words,
/// is discarded. `readers` lists every configured reader, so that the summary
/// names one that made no call on this page.
///
/// No readings gives Vision's own text, still block-ordered.
#[must_use]
pub fn prepare_page(
    page: &vision::Page,
    readers: &[ReaderInfo],
    outcomes: &[ReadOutcome],
    options: &Options,
) -> PreparedPage {
    let layout = layout::group_page(page, &options.layout);
    let words = flat_words(page, &layout);
    let counts: Vec<usize> = page.lines.iter().map(|l| l.words.len()).collect();
    let spans = layout.word_spans(&counts);
    let (line_words, block_lines) = layout.line_ranges(&counts);
    let mut summary = PageSummary {
        words: words.len(),
        blocks: layout.blocks.len(),
        ..PageSummary::default()
    };

    let Gathered {
        readings,
        names,
        blocks,
        mut dropped,
    } = gather_readings(
        outcomes,
        words.len(),
        &spans,
        layout.blocks.len(),
        &mut summary,
    );

    let mut final_text: Vec<String> = words.iter().map(|w| (*w).to_owned()).collect();
    let mut reordered: Vec<&str> = Vec::new();
    if !readings.is_empty() {
        let corrected = match correct::correct_with_layout(
            &words,
            &line_words,
            &block_lines,
            &readings,
            &options.params,
        ) {
            // A layout that does not tile its words (never seen) costs the
            // class-B readings only.
            Err(correct::CorrectError::BadLayout) => {
                correct::correct(&words, &readings, &options.params)
            }
            other => other,
        };
        match corrected {
            Ok(outcome) => {
                dropped.extend(outcome.discarded.iter().map(|d| names[d.reading]));
                reordered.extend(outcome.reordered.iter().map(|r| names[r.in_order.reading]));
                apply_outcome(
                    &outcome,
                    &Context {
                        words: &words,
                        reader_names: &names,
                        reading_blocks: &blocks,
                        limit: options.params.max_change_fraction,
                    },
                    &mut final_text,
                    &mut summary,
                );
            }
            Err(e) => summary.warnings.push(format!("correction skipped: {e}")),
        }
    }
    summary.readers = reader_stats(readers, outcomes, &dropped, &reordered);

    // The layer hands the final texts back to their lines, in the order they
    // were numbered, and builds the PDF lines.
    let text = TextLayer::new(page.clone(), layout, final_text);
    let lines = text.lines();
    summary.lines = lines.len();
    PreparedPage {
        lines,
        summary,
        readings: if options.keep_readings {
            outcomes.to_vec()
        } else {
            Vec::new()
        },
        text: Some(text),
        missed: None,
    }
}

// ---- the run ---------------------------------------------------------------

/// Run Vision and the readers on every image, then [`prepare_page`] on each.
///
/// All reader calls, of both scopes, go through one pool of
/// [`Options::workers`] threads, so at most that many calls are in flight at
/// once:
///
/// 1. The calls of every `page`-scope reader are queued at once, one per
///    page whose file is shown as stored (no orientation tag, or tag 1).
/// 2. `recognize` is called once, on the calling thread, while those run, and
///    must return one Vision result per image in order (the normal value is
///    `|| vision::recognize_pages(&images, &vision::Options::default(),
///    vision::DEFAULT_WORKERS)`; tests pass hand-built pages). Each page is
///    then as its file shows it; [`prepare_upright`] takes a `recognize` that
///    also brings the pages upright. The early page calls do not wait for
///    Vision, so a Vision failure still costs them.
/// 3. Each page whose file is not shown as stored, or that was turned, is
///    encoded once as shown ([`Cutter::shown_page`]) and its page readers'
///    calls are queued with it; a page turned after its early calls keeps
///    only these readings.
/// 4. If any reader has `block` scope, then for each page Vision read: the
///    layout gives the blocks, [`crop::block_rects`] their crop rectangles,
///    [`crop::block_masks`] the parts of each that are other blocks' lines
///    and not the block's own, the [`Cutter`] cuts all of the page's crops
///    in one call (one decode of the page, upright: the bytes of a turned
///    page carry its turn in their orientation tag) with those parts painted
///    out where that is safe, and one call per block and block-scope reader
///    is queued.
///    A block with no words is neither cut nor read. A crop that cannot be cut
///    costs the readers' calls on that block only: each gets a failed outcome
///    ([`ReadError::Image`]) and nothing is sent.
///
/// A reader whose [`Reader::batch_limit`] is `Some(n)` (a local model
/// engine) is not served by the pool. Every reader first hears
/// [`Reader::begin_document`]. Then a batch reader of `page` scope gets all
/// pages, `n` at a time, queued before `recognize` is called; one of `block`
/// scope gets all crops of all pages, `n` at a time, queued once every page
/// is cut. One extra thread, the batch lane, runs those
/// [`Reader::read_batch`] calls one at a time in that order, while the pool
/// serves the other readers. Each item becomes one outcome, timed as its
/// batch; a batch that panics fails all of its items, and a result list of
/// the wrong length fails the items without a result.
///
/// A reader that panics gives [`ReadError::Panicked`] for that call.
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
    prepare_with(images, recognize, readers, options, &ImageIoCutter)
}

/// The block calls of one page: cut the page's crops in one call and queue
/// one job per block and block reader of the pool; the crops for the batch
/// readers go to `feed`, which sends a batch as soon as it is full. Each
/// crop is taken from the run's [`CropBudget`] before it is queued (waiting
/// for room if need be). Returns what the cutting cost, and the outcomes of
/// the calls that could not be made because a crop could not be cut; the
/// blocks that went to a strip reader are added to `strips`.
fn queue_blocks<'a>(
    page: usize,
    image: &[u8],
    vision: &vision::Page,
    readers: &[Box<dyn Reader>],
    run: &Run<'_, 'a>,
    feed: &mut LaneFeed<'a, '_>,
    strips: &mut Vec<BlockStrips>,
) -> (CropStats, Vec<Done>) {
    let block_readers = run.block_readers;
    let layout = layout::group_page(vision, &run.options.layout);
    let all_rects = crop::block_rects(vision, &layout, run.options.crop_margin);
    let wanted: Vec<(usize, PixelRect)> = all_rects
        .iter()
        .enumerate()
        .filter_map(|(block, rect)| Some((block, (*rect)?)))
        .collect();
    let mut stats = CropStats::default();
    let mut failed_calls = Vec::new();
    if wanted.is_empty() {
        return (stats, failed_calls);
    }
    // Vision's boxes and the cutter's pixels are both of the page as shown
    // (its file's orientation tag applied, and its turn), so every page is
    // masked.
    let masks = crop::block_masks(vision, &layout, &all_rects);
    let strippers = run.strippers();
    if !strippers.is_empty() {
        let block = Blocks {
            page,
            image,
            vision,
            layout: &layout,
            wanted: &wanted,
            masks: &masks,
        };
        return queue_striped_blocks(&block, readers, &strippers, run, feed, strips);
    }
    let jobs: Vec<MaskedRect<'_>> = wanted
        .iter()
        .map(|&(block, rect)| MaskedRect::whole(rect, masks.get(block).map_or(&[], Vec::as_slice)))
        .collect();
    let started = Instant::now();
    let mut cuts = catch_unwind(AssertUnwindSafe(|| run.cutter.cut_masked(image, &jobs)))
        .unwrap_or_else(|_| {
            jobs.iter()
                .map(|_| Err("the cutter panicked".to_owned()))
                .collect()
        });
    cuts.resize_with(jobs.len(), || {
        Err("the cutter returned too few crops".to_owned())
    });
    stats.elapsed = started.elapsed();
    for ((block, rect), cut) in wanted.into_iter().zip(cuts) {
        match cut {
            Ok(bytes) => {
                stats.cut += 1;
                if u64::from(rect.width) * u64::from(rect.height) > PADDLEOCR_MAX_PIXELS {
                    stats.oversize += 1;
                }
                run.budget.take(bytes.len(), || feed.flush());
                let shared = Arc::new(Crop::new(bytes, run.budget));
                for &reader in block_readers {
                    run.queue.push(Job {
                        page,
                        reader,
                        block: Some(block),
                        image: Payload::Crop(Arc::clone(&shared)),
                    });
                }
                for &reader in run.block_batchers {
                    feed.push(
                        reader,
                        lane::Item {
                            page,
                            block: Some(block),
                            image: Payload::Crop(Arc::clone(&shared)),
                            part: None,
                            hint: None,
                        },
                    );
                }
            }
            Err(message) => {
                stats.failed += 1;
                for &reader in block_readers.iter().chain(run.block_batchers) {
                    failed_calls.push(image_failed(page, reader, block, readers, run, &message));
                }
            }
        }
    }
    (stats, failed_calls)
}

/// The outcome of a block call that could not be made because a crop of the
/// block could not be cut (`message`).
fn image_failed(
    page: usize,
    reader: usize,
    block: usize,
    readers: &[Box<dyn Reader>],
    run: &Run<'_, '_>,
    message: &str,
) -> Done {
    Done {
        page,
        reader,
        outcome: ReadOutcome {
            reader: pool::safe_name(readers[reader].as_ref(), reader),
            block: Some(block),
            started: run.t0.elapsed(),
            elapsed: Duration::ZERO,
            result: Err(ReadError::Image(message.to_owned())),
        },
        shown: false,
    }
}

/// The outcome of a page reader's call (reader `reader`, named `name`) that
/// could not be made because the page as shown could not be made
/// (`message`).
fn page_failed(page: usize, reader: usize, name: &str, t0: Instant, message: &str) -> Done {
    Done {
        page,
        reader,
        outcome: ReadOutcome {
            reader: name.to_owned(),
            block: None,
            started: t0.elapsed(),
            elapsed: Duration::ZERO,
            result: Err(ReadError::Image(message.to_owned())),
        },
        shown: true,
    }
}

/// One page's blocks to cut: what [`queue_striped_blocks`] works on.
struct Blocks<'p> {
    page: usize,
    /// The page's bytes as the cutter decodes them ([`Recognition::bytes`]).
    image: &'p [u8],
    vision: &'p vision::Page,
    layout: &'p Layout,
    /// The blocks that have a crop, with its rectangle.
    wanted: &'p [(usize, PixelRect)],
    /// Per block of the layout, the runs of its crop to paint out
    /// ([`crop::block_masks`]).
    masks: &'p [Vec<crop::Run>],
}

/// The rectangles each strip reader (of `strippers`) reads for each of the
/// page's blocks (`wanted`, in order): the block's strips, or its one
/// rectangle if it is not cut. The pixels of a block are looked at only if
/// some reader could cut it (it has more text lines than the reader's limit
/// and room for two strips, and no more than [`strips::MAX_GRAY_BYTES`] of
/// pixels), in one call for the page. Every strip is checked against the
/// reader's floor and aspect limit ([`strips::strip_fits`]).
fn plan_strips(
    blocks: &Blocks<'_>,
    strippers: &[(usize, StripPolicy)],
    run: &Run<'_, '_>,
) -> Vec<Vec<Vec<PixelRect>>> {
    let limits: Vec<(usize, f64)> = strippers
        .iter()
        .map(|(_, policy)| {
            let scale = pixel_scale(policy.max_dpi, run.options.dpi).unwrap_or(1.0);
            (policy.max_lines as usize, scale)
        })
        .collect();
    let max_strips = |rect: &PixelRect, n: usize| {
        let area = u64::from(rect.width) * u64::from(rect.height);
        strips::max_strips(area, limits[n].1, strippers[n].1.floor_pixels)
    };
    // Per wanted block: its line extents, and whether any reader could cut it.
    let bands: Vec<Vec<strips::Band>> = blocks
        .wanted
        .iter()
        .map(|(block, rect)| {
            blocks.layout.blocks.get(*block).map_or_else(Vec::new, |b| {
                strips::block_bands(blocks.vision, &b.lines, *rect)
            })
        })
        .collect();
    let rows: Vec<usize> = bands.iter().map(|b| strips::line_rows(b).len()).collect();
    // A block whose pixels would be over the memory bound is read whole.
    let small =
        |rect: &PixelRect| u64::from(rect.width) * u64::from(rect.height) <= strips::MAX_GRAY_BYTES;
    let cuttable: Vec<usize> = (0..blocks.wanted.len())
        .filter(|&i| {
            small(&blocks.wanted[i].1)
                && (0..strippers.len())
                    .any(|n| rows[i] > limits[n].0 && max_strips(&blocks.wanted[i].1, n) >= 2)
        })
        .collect();
    let mut grays: Vec<Option<GrayImage>> = vec![None; blocks.wanted.len()];
    if !cuttable.is_empty() {
        // The plan is made on the page's own pixels, not on the painted crop:
        // painting can break a table rule that the planner ignores as a rule
        // only while it is unbroken, and painted pixels are a guess of who
        // owns them. A neighbour's ink in a gap makes the planner keep that
        // gap uncut, which is the safe side.
        let rects: Vec<PixelRect> = cuttable.iter().map(|&i| blocks.wanted[i].1).collect();
        let cut = catch_unwind(AssertUnwindSafe(|| {
            run.cutter.cut_gray(blocks.image.as_ref(), &rects)
        }))
        .unwrap_or_default();
        for (&i, gray) in cuttable.iter().zip(cut) {
            grays[i] = gray.ok();
        }
    }
    blocks
        .wanted
        .iter()
        .zip(&bands)
        .zip(&grays)
        .map(|(((_, rect), bands), gray)| {
            (0..strippers.len())
                .map(|n| {
                    strips::strip_rects(
                        *rect,
                        gray.as_ref(),
                        bands,
                        &strips::StripLimits {
                            max_lines: limits[n].0,
                            max_strips: max_strips(rect, n),
                            scale: limits[n].1,
                            floor_pixels: strippers[n].1.floor_pixels,
                        },
                    )
                })
                .collect()
        })
        .collect()
}

/// Where the crops of one block are in the page's list of crops to cut.
struct CropAt {
    /// The block's whole crop, if anything reads it.
    whole: Option<usize>,
    /// Per strip reader, the positions of the block's strips; `None`: the
    /// block was not cut for that reader, which reads the whole crop.
    strips: Vec<Option<Vec<usize>>>,
}

/// The rectangles to cut for `wanted` blocks with the strip readers' `plans`
/// ([`plan_strips`]), and where each block's crops are among them. A block's
/// whole rectangle is cut if `whole_wanted` (other readers read it) or if a
/// strip reader reads it because the block was not cut for it. A strip is cut
/// with its block's mask, painted on the block's whole rectangle (so a strip
/// is those rows of the painted block); a block's crops are listed together,
/// so the cutter paints the block once.
fn crop_list<'p>(
    blocks: &Blocks<'p>,
    plans: &[Vec<Vec<PixelRect>>],
    whole_wanted: bool,
) -> (Vec<MaskedRect<'p>>, Vec<CropAt>) {
    let mut jobs: Vec<MaskedRect<'p>> = Vec::new();
    let mut at = Vec::with_capacity(blocks.wanted.len());
    for ((block, frame), plan) in blocks.wanted.iter().zip(plans) {
        let mask = blocks.masks.get(*block).map_or(&[][..], Vec::as_slice);
        let mut push = |rect: PixelRect| {
            jobs.push(MaskedRect {
                rect,
                frame: *frame,
                mask,
            });
            jobs.len() - 1
        };
        let whole = (whole_wanted || plan.iter().any(|p| p.len() < 2)).then(|| push(*frame));
        let strips = plan
            .iter()
            .map(|p| (p.len() >= 2).then(|| p.iter().map(|r| push(*r)).collect()))
            .collect();
        at.push(CropAt { whole, strips });
    }
    (jobs, at)
}

/// Every crop of `jobs` cut from `image` in one call; each result can be
/// taken once.
fn cut_crops(
    image: &[u8],
    jobs: &[MaskedRect<'_>],
    run: &Run<'_, '_>,
) -> Vec<Option<Result<Vec<u8>, String>>> {
    let mut cuts = catch_unwind(AssertUnwindSafe(|| run.cutter.cut_masked(image, jobs)))
        .unwrap_or_else(|_| {
            jobs.iter()
                .map(|_| Err("the cutter panicked".to_owned()))
                .collect()
        });
    cuts.resize_with(jobs.len(), || {
        Err("the cutter returned too few crops".to_owned())
    });
    cuts.into_iter().map(Some).collect()
}

/// [`queue_blocks`] when a batch reader wants strips ([`StripPolicy`]): each
/// such reader gets a block as its strips, one batch item each (so they count
/// against its batch limit, the crop budget and the batch's deadline like
/// any other crop), and the block's reading is made from their readings by
/// the lane ([`lane::Part`]). Every other reader gets the block's one crop,
/// whole. The page is decoded once for the blocks' pixels (only if a
/// block could be cut) and once for all the crops. Every block that was sent
/// to a strip reader is added to `notes` with the number of strips it was sent
/// as (1: whole); a block whose crops could not be cut is not.
#[allow(clippy::too_many_lines)] // one block at a time: whole crop, then strips
fn queue_striped_blocks<'a>(
    blocks: &Blocks<'_>,
    readers: &[Box<dyn Reader>],
    strippers: &[(usize, StripPolicy)],
    run: &Run<'_, 'a>,
    feed: &mut LaneFeed<'a, '_>,
    notes: &mut Vec<BlockStrips>,
) -> (CropStats, Vec<Done>) {
    let page = blocks.page;
    let started = Instant::now();
    let plans = plan_strips(blocks, strippers, run);
    // A reader that reads blocks whole besides the strip readers wants every
    // block's whole crop; else only the blocks that were not cut want it.
    let whole_wanted =
        !(run.block_readers.is_empty() && run.block_batchers.len() == strippers.len());
    let (jobs, at) = crop_list(blocks, &plans, whole_wanted);
    let mut cuts = cut_crops(blocks.image, &jobs, run);
    let mut stats = CropStats {
        elapsed: started.elapsed(),
        ..CropStats::default()
    };
    // The crops are what was cut (the strips, not the rectangle of the
    // block they came from), so these count what is sent.
    for (rect, cut) in jobs.iter().map(|j| &j.rect).zip(&cuts) {
        match cut {
            Some(Ok(_)) => {
                stats.cut += 1;
                if u64::from(rect.width) * u64::from(rect.height) > PADDLEOCR_MAX_PIXELS {
                    stats.oversize += 1;
                }
            }
            Some(Err(_)) => stats.failed += 1,
            None => {}
        }
    }
    let mut failed_calls = Vec::new();
    let plain: Vec<usize> = run
        .block_batchers
        .iter()
        .copied()
        .filter(|r| strippers.iter().all(|(s, _)| s != r))
        .collect();
    for ((block, _), at) in blocks.wanted.iter().zip(&at) {
        let (block, strip_at) = (*block, &at.strips);
        // The whole crop: for the pool's readers, the batch readers that do
        // not cut strips, and the strip readers for which this block was not
        // cut.
        let mut crop = None;
        let mut whole_failed = None;
        if let Some(i) = at.whole {
            match cuts[i].take() {
                Some(Ok(bytes)) => {
                    run.budget.take(bytes.len(), || feed.flush());
                    crop = Some(Arc::new(Crop::new(bytes, run.budget)));
                }
                Some(Err(message)) => whole_failed = Some(message),
                None => {}
            }
        }
        let whole_batchers: Vec<usize> = plain
            .iter()
            .copied()
            .chain(
                strippers
                    .iter()
                    .zip(strip_at)
                    .filter(|(_, indices)| indices.is_none())
                    .map(|((reader, _), _)| *reader),
            )
            .collect();
        match (&crop, &whole_failed) {
            (Some(shared), _) => {
                for &reader in run.block_readers {
                    run.queue.push(Job {
                        page,
                        reader,
                        block: Some(block),
                        image: Payload::Crop(Arc::clone(shared)),
                    });
                }
                for &reader in &whole_batchers {
                    feed.push(
                        reader,
                        lane::Item {
                            page,
                            block: Some(block),
                            image: Payload::Crop(Arc::clone(shared)),
                            part: None,
                            hint: None,
                        },
                    );
                }
                // A strip reader that was sent the whole crop read the block
                // whole.
                for (&(reader, _), indices) in strippers.iter().zip(strip_at) {
                    if indices.is_none() {
                        notes.push(BlockStrips {
                            reader: pool::safe_name(readers[reader].as_ref(), reader),
                            block,
                            strips: 1,
                        });
                    }
                }
            }
            (None, Some(message)) => {
                for &reader in run.block_readers.iter().chain(&whole_batchers) {
                    failed_calls.push(image_failed(page, reader, block, readers, run, message));
                }
            }
            (None, None) => {}
        }
        // Not held while the strips wait for room in the crop budget.
        drop(crop);
        for (&(reader, _), indices) in strippers.iter().zip(strip_at) {
            let Some(indices) = indices else {
                continue;
            };
            let pieces: Vec<Result<Vec<u8>, String>> = indices
                .iter()
                .map(|&i| {
                    cuts[i]
                        .take()
                        .unwrap_or_else(|| Err("the crop was already used".to_owned()))
                })
                .collect();
            if let Some(message) = pieces.iter().find_map(|p| p.as_ref().err()) {
                failed_calls.push(image_failed(page, reader, block, readers, run, message));
                continue;
            }
            let count = pieces.len();
            notes.push(BlockStrips {
                reader: pool::safe_name(readers[reader].as_ref(), reader),
                block,
                strips: count,
            });
            for (index, bytes) in pieces.into_iter().flatten().enumerate() {
                run.budget.take(bytes.len(), || feed.flush());
                feed.push(
                    reader,
                    lane::Item {
                        page,
                        block: Some(block),
                        image: Payload::Crop(Arc::new(Crop::new(bytes, run.budget))),
                        part: Some(lane::Part { index, count }),
                        hint: None,
                    },
                );
            }
        }
    }
    (stats, failed_calls)
}

/// What the producer of a run shares with its pool.
struct Run<'q, 'a> {
    queue: &'q Queue<'a>,
    cutter: &'q dyn Cutter,
    options: &'q Options,
    /// The start of the run, for the calls' start offsets.
    t0: Instant,
    /// The `block` readers served by the pool.
    block_readers: &'q [usize],
    /// The `block` readers that take batches.
    block_batchers: &'q [usize],
    /// The bytes of crops cut and not yet read.
    budget: &'q Arc<CropBudget>,
    /// Per reader position, how the reader wants its blocks cut into strips
    /// (`None`: whole, the default).
    strips: &'q [Option<StripPolicy>],
    /// Each page as the steps after Vision see it.
    upright: &'q Upright<'q>,
    /// [`Upright::bytes`] of every page.
    bytes: &'q [&'q [u8]],
    /// Each page's hint cell ([`PageHint`]) for the requests queued once
    /// Vision has answered, for the page readers that want hints; empty when
    /// none does. A page that was queued before and turned since has a cell
    /// of its own here (its first request's cell was closed).
    hints: &'q [Arc<PageHint>],
    /// Per reader position, whether it wants hints ([`Reader::wants_hints`]).
    wants_hints: &'q [bool],
    /// Per page, whether Vision read it and found no word on it once the
    /// bleed-through step was done: a page reading can only confirm or
    /// dispute Vision's words (an insertion is never applied, and the
    /// missed-words stage takes an `engine:ovis` reading as a witness only
    /// next to a word of the text layer), so the page items queued from here
    /// on leave such a page out. The items queued before Vision answered
    /// are already on their way.
    wordless: &'q [bool],
}

impl Run<'_, '_> {
    /// [`hint_for`] page `page` and reader `reader` of this run.
    fn hint(&self, reader: usize, page: usize) -> Option<Arc<PageHint>> {
        hint_for(self.hints, self.wants_hints, reader, page)
    }

    /// Whether `page` is [wordless](Run::wordless): its page readers are not
    /// asked about it.
    fn wordless(&self, page: usize) -> bool {
        self.wordless.get(page).copied().unwrap_or(false)
    }
}

/// The hint cell of page `page` for batch reader `reader`, if it wants
/// hints ([`Reader::wants_hints`]) and the run made them.
fn hint_for(
    hints: &[Arc<PageHint>],
    wants: &[bool],
    reader: usize,
    page: usize,
) -> Option<Arc<PageHint>> {
    wants
        .get(reader)
        .copied()
        .unwrap_or(false)
        .then(|| hints.get(page).cloned())
        .flatten()
}

/// Each page of a run as the steps after Vision see it: upright
/// ([`crate::orient`]).
struct Upright<'r> {
    /// The bytes the cutter decodes for each page that was not painted
    /// ([`Recognition::bytes`]): the file the run was given, or the copy whose
    /// orientation tag turns it upright.
    files: Vec<&'r [u8]>,
    /// The page as shown with its bleed-through painted out ([`sheets`]),
    /// for each page that was painted, until the steps that read it are done
    /// ([`Upright::take_painted`]); shared with the missed-words stage's
    /// planning, which may read it longer.
    painted: Vec<Option<Arc<Vec<u8>>>>,
    /// Whether a page reader is sent the page as shown
    /// ([`Cutter::shown_page`]) rather than its file: the file is not shown
    /// as stored (a reader might not apply its tag), the page was turned, or
    /// its bleed-through was painted out.
    shown: Vec<bool>,
    /// Whether the page's page-reader calls were not queued before Vision
    /// answered ([`queue_pages`]) and are queued with the shown pages.
    late: Vec<bool>,
}

impl<'r> Upright<'r> {
    /// The pages of `images` after `recognition`; `stored_up` says which
    /// files are shown as stored, `early` which pages' page-reader calls
    /// were queued before Vision answered, and `painted` holds the pages the
    /// bleed-through step painted (empty for none).
    fn of<B: AsRef<[u8]>>(
        images: &'r [B],
        recognition: &'r Recognition,
        (stored_up, early): (&[bool], &[bool]),
        painted: Vec<Option<Vec<u8>>>,
    ) -> Self {
        let mut painted: Vec<Option<Arc<Vec<u8>>>> =
            painted.into_iter().map(|p| p.map(Arc::new)).collect();
        painted.resize_with(images.len(), || None);
        Self {
            files: images
                .iter()
                .enumerate()
                .map(|(page, image)| recognition.bytes(page, image.as_ref()))
                .collect(),
            shown: stored_up
                .iter()
                .enumerate()
                .map(|(page, &up)| {
                    !up || recognition.orientation(page).turn != orient::Turn::None
                        || painted[page].is_some()
                })
                .collect(),
            painted,
            late: early.iter().map(|&e| !e).collect(),
        }
    }

    /// The bytes the cutter decodes for `page`: its painted copy, its turned
    /// copy, or its file.
    fn bytes(&self, page: usize) -> &[u8] {
        self.painted
            .get(page)
            .and_then(Option::as_deref)
            .map_or(self.files[page], Vec::as_slice)
    }

    /// [`Upright::bytes`] of every page.
    fn all(&self) -> Vec<&[u8]> {
        (0..self.files.len()).map(|page| self.bytes(page)).collect()
    }

    /// Whether `page`'s bytes are its painted copy, already the page as
    /// shown, encoded: a page reader is sent it as it is.
    fn is_painted(&self, page: usize) -> bool {
        self.painted.get(page).is_some_and(Option::is_some)
    }

    /// The painted copies, taken out (the pages' bytes are their files or
    /// turned copies after this). Called once nothing else shares them, so
    /// nothing is copied.
    fn take_painted(&mut self) -> Vec<Option<Vec<u8>>> {
        let n = self.painted.len();
        std::mem::replace(&mut self.painted, vec![None; n])
            .into_iter()
            .map(|p| p.map(|p| Arc::try_unwrap(p).unwrap_or_else(|shared| (*shared).clone())))
            .collect()
    }

    /// Drop this run's share of the painted copies: a page's copy is freed
    /// unless the missed-words stage's planning still reads it.
    fn drop_painted(&mut self) {
        let n = self.painted.len();
        self.painted = vec![None; n];
    }

    /// Each page as the missed-words stage reads it ([`Upright::bytes`]),
    /// owned or shared so that the stage can read it beside the rest of the
    /// run: its painted copy, its turned copy (`turned`, from the
    /// [`Recognition`]), or its file.
    fn planned<'i, B: AsRef<[u8]>>(
        &self,
        images: &'i [B],
        turned: &[Option<Arc<Vec<u8>>>],
    ) -> Vec<PageBytes<'i>> {
        images
            .iter()
            .enumerate()
            .map(|(page, image)| {
                match (
                    self.painted.get(page).and_then(Option::as_ref),
                    turned.get(page).and_then(Option::as_ref),
                ) {
                    (Some(copy), _) | (None, Some(copy)) => PageBytes::Copy(Arc::clone(copy)),
                    (None, None) => PageBytes::File(image.as_ref()),
                }
            })
            .collect()
    }
}

/// A page's bytes as the missed-words stage's planning holds them: borrowed
/// from the run's input, or a shared copy (turned, or painted).
enum PageBytes<'a> {
    File(&'a [u8]),
    Copy(Arc<Vec<u8>>),
}

impl PageBytes<'_> {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::File(bytes) => bytes,
            Self::Copy(copy) => copy,
        }
    }
}

impl Run<'_, '_> {
    /// The `block` readers that take batches and want strips, with their
    /// policies.
    fn strippers(&self) -> Vec<(usize, StripPolicy)> {
        self.block_batchers
            .iter()
            .filter_map(|&reader| Some((reader, (*self.strips.get(reader)?)?)))
            .collect()
    }
}

/// The producer's side of the batch lane: the items of each batch reader
/// that do not yet fill a batch, and every item handed to the lane (so that
/// a lane that could not start or that panicked can fail them).
struct LaneFeed<'a, 's> {
    lane: &'s Sender<lane::Batch<'a>>,
    /// The batch size of each reader (`None` for one the pool serves).
    limits: &'s [Option<usize>],
    /// Per reader position, the items waiting for a full batch.
    pending: Vec<Vec<lane::Item<'a>>>,
    /// Every item sent.
    given: Vec<Given>,
}

/// `(page, reader, block, shown)` of an item handed to the batch lane
/// (`shown`: the item is a page as shown upright, [`Payload::Shown`]).
type Given = (usize, usize, Option<usize>, bool);

impl<'a, 's> LaneFeed<'a, 's> {
    fn new(lane: &'s Sender<lane::Batch<'a>>, limits: &'s [Option<usize>]) -> Self {
        Self {
            lane,
            limits,
            pending: limits.iter().map(|_| Vec::new()).collect(),
            given: Vec::new(),
        }
    }

    /// The batch size of `reader` (at least 1).
    fn limit(&self, reader: usize) -> usize {
        self.limits[reader].unwrap_or(1)
    }

    /// Add an item for `reader`; a full batch is sent at once.
    fn push(&mut self, reader: usize, item: lane::Item<'a>) {
        let limit = self.limits[reader].unwrap_or(1);
        self.pending[reader].push(item);
        if self.pending[reader].len() >= limit {
            self.send(reader);
        }
    }

    /// Send every reader's waiting items, full batch or not.
    fn flush(&mut self) {
        for reader in 0..self.pending.len() {
            if !self.pending[reader].is_empty() {
                self.send(reader);
            }
        }
    }

    fn send(&mut self, reader: usize) {
        let items = std::mem::take(&mut self.pending[reader]);
        // One entry per block, however many strips it was cut into (a lane
        // that fails gives one failed outcome for each entry).
        self.given.extend(
            items
                .iter()
                .filter(|item| item.part.is_none_or(|part| part.index == 0))
                .map(|item| (item.page, reader, item.block, item.image.is_shown())),
        );
        // A lane that did not start or that panicked has dropped its end:
        // the items come back here and are dropped (freeing their crops);
        // they fail when the lane is joined.
        let _ = self.lane.send(lane::Batch { reader, items });
    }
}

/// Which readers take batches, and how many items each: `None` for a reader
/// served by the pool. A panic in `batch_limit` counts as `None`; a limit of
/// 0 as 1.
fn batch_limits(readers: &[Box<dyn Reader>]) -> Vec<Option<usize>> {
    readers
        .iter()
        .map(|r| {
            catch_unwind(AssertUnwindSafe(|| r.batch_limit()))
                .ok()
                .flatten()
                .map(|n| n.max(1))
        })
        .collect()
}

/// What a run noted of one page, for its summary.
#[derive(Debug, Default)]
struct PageNotes {
    /// The strips of the blocks that went to a strip reader.
    strips: Vec<BlockStrips>,
    /// What each reader that asked for reshaped pages was sent.
    inputs: Vec<PageInput>,
    /// The page readers not asked about the page (by position): Vision
    /// found no word on it ([`Run::wordless`]).
    skipped: Vec<usize>,
}

/// What each reader wants of its pages: its [`PagePolicy`], if it takes
/// batches of `page` scope (the policy is a batch reader's) and asks for
/// something; a panic in `page_policy` counts as `None`.
fn page_policies(
    readers: &[Box<dyn Reader>],
    infos: &[ReaderInfo],
    limits: &[Option<usize>],
) -> Vec<Option<PagePolicy>> {
    readers
        .iter()
        .zip(infos)
        .zip(limits)
        .map(|((reader, info), limit)| {
            limit
                .filter(|_| info.scope == Scope::Page)
                .and_then(|_| {
                    catch_unwind(AssertUnwindSafe(|| reader.page_policy()))
                        .ok()
                        .flatten()
                })
                .filter(|policy| policy.compact || policy.glyph_px > 0)
        })
        .collect()
}

/// Per reader position, whether it takes Vision's text of each page as a
/// hint: a batch reader of `page` scope whose [`Reader::wants_hints`] says
/// so (a panic there counts as `false`).
fn hint_readers(
    readers: &[Box<dyn Reader>],
    infos: &[ReaderInfo],
    limits: &[Option<usize>],
) -> Vec<bool> {
    readers
        .iter()
        .zip(infos)
        .zip(limits)
        .map(|((reader, info), limit)| {
            limit.is_some()
                && info.scope == Scope::Page
                && catch_unwind(AssertUnwindSafe(|| reader.wants_hints())).unwrap_or(false)
        })
        .collect()
}

/// Closes every hint cell of a run when dropped ([`PageHint::close`]; a
/// cell already settled keeps what it has), so a page waiting for its hint
/// is never left waiting by a run that ends or unwinds before Vision's
/// call has returned.
struct CloseHintsOnDrop<'h>(&'h [Arc<PageHint>]);

impl Drop for CloseHintsOnDrop<'_> {
    fn drop(&mut self) {
        for hint in self.0 {
            hint.close();
        }
    }
}

/// Whether the hints are still worth making once Vision is done: the run is
/// not stopping, and a reader that wanted them at the start
/// ([`hint_readers`]) still does ([`Reader::wants_hints`]: an `engine:ovis`
/// reader whose server turned out to offer no speculative decoding no
/// longer does; a panic there counts as `false`).
fn hints_wanted(readers: &[Box<dyn Reader>], wanted: &[bool], stop: Option<&AtomicBool>) -> bool {
    !stop.is_some_and(|s| s.load(std::sync::atomic::Ordering::SeqCst))
        && readers.iter().zip(wanted).any(|(reader, &wanted)| {
            wanted && catch_unwind(AssertUnwindSafe(|| reader.wants_hints())).unwrap_or(false)
        })
}

/// What each reader wants of its blocks: its [`StripPolicy`], if it takes
/// batches (the policy is a batch reader's); a panic in `strip_policy`
/// counts as `None`.
fn strip_policies(
    readers: &[Box<dyn Reader>],
    limits: &[Option<usize>],
) -> Vec<Option<StripPolicy>> {
    readers
        .iter()
        .zip(limits)
        .map(|(reader, limit)| {
            limit.and_then(|_| {
                catch_unwind(AssertUnwindSafe(|| reader.strip_policy()))
                    .ok()
                    .flatten()
                    .filter(|policy| policy.max_lines > 0)
            })
        })
        .collect()
}

/// The block step of a run: if any reader has `block` scope and Vision gave
/// one result per page, cut every page Vision read ([`queue_blocks`]); the
/// batch readers' crops go to `feed` as they are cut, and what is left over
/// is sent at the end. Returns each page's cutting statistics and the
/// outcomes of the calls that could not be made; the strips each block was
/// cut into go to the page's `notes`. `images` are the pages' bytes as the
/// cutter decodes them ([`Recognition::bytes`]).
fn cut_blocks<'a>(
    images: &[&[u8]],
    recognized: &[Result<vision::Page, VisionError>],
    readers: &[Box<dyn Reader>],
    run: &Run<'_, 'a>,
    feed: &mut LaneFeed<'a, '_>,
    notes: &mut [PageNotes],
) -> (Vec<CropStats>, Vec<Done>) {
    let mut crops = vec![CropStats::default(); images.len()];
    let mut done = Vec::new();
    let cutting = !(run.block_readers.is_empty() && run.block_batchers.is_empty());
    if !cutting || recognized.len() != images.len() {
        return (crops, done);
    }
    for (page, (&image, result)) in images.iter().zip(recognized).enumerate() {
        if let Ok(vision) = result {
            let (stats, failed_calls) = queue_blocks(
                page,
                image,
                vision,
                readers,
                run,
                feed,
                &mut notes[page].strips,
            );
            crops[page] = stats;
            done.extend(failed_calls);
        }
    }
    feed.flush();
    (crops, done)
}

/// The positions of the readers of each kind: the `page` and `block` readers
/// of the pool, then the `page` and `block` readers that take batches.
fn reader_kinds(infos: &[ReaderInfo], limits: &[Option<usize>]) -> [Vec<usize>; 4] {
    [
        (Scope::Page, false),
        (Scope::Block, false),
        (Scope::Page, true),
        (Scope::Block, true),
    ]
    .map(|(scope, batched)| {
        (0..infos.len())
            .filter(|&r| infos[r].scope == scope && limits[r].is_some() == batched)
            .collect()
    })
}

/// The failed outcomes of every item handed to a batch lane that could not
/// start or that panicked: each fails with `error`, so the page keeps
/// Vision's text and the summary counts the failed calls.
fn lane_failed(
    given: &[Given],
    readers: &[Box<dyn Reader>],
    t0: Instant,
    error: &ReadError,
) -> Vec<Done> {
    given
        .iter()
        .map(|&(page, reader, block, shown)| Done {
            page,
            reader,
            outcome: ReadOutcome {
                reader: pool::safe_name(readers[reader].as_ref(), reader),
                block,
                started: t0.elapsed(),
                elapsed: Duration::ZERO,
                result: Err(error.clone()),
            },
            shown,
        })
        .collect()
}

/// Per reader, how long the run waited for it after the cutting was done
/// (`cut_done`, from the start of the run): the end of its last call, from
/// `done`, and for a reader of the batch lane its calls (`lane`).
fn reader_times(
    infos: &[ReaderInfo],
    limits: &[Option<usize>],
    done: &[Done],
    lane: &[lane::Call],
    cut_done: Duration,
) -> Vec<ReaderTime> {
    infos
        .iter()
        .enumerate()
        .map(|(reader, info)| {
            let mine = || done.iter().filter(move |d| d.reader == reader);
            let last = mine()
                .map(|d| d.outcome.started.saturating_add(d.outcome.elapsed))
                .max()
                .unwrap_or_default();
            let calls = lane.iter().filter(|c| c.reader == reader);
            ReaderTime {
                reader: info.name.clone(),
                lane: limits.get(reader).copied().flatten().map(|_| {
                    (
                        calls.clone().count(),
                        calls.clone().map(|c| c.elapsed).sum(),
                    )
                }),
                calls: if limits.get(reader).copied().flatten().is_some() {
                    calls.map(|c| c.items).sum()
                } else {
                    mine().count()
                },
                wait: last.saturating_sub(cut_done),
            }
        })
        .collect()
}

/// [`prepare`] with another [`Cutter`] (tests pass a fake one).
///
/// # Errors
/// As [`prepare`].
///
/// # Panics
/// Only if a worker thread panics, which is a bug.
pub fn prepare_with<B, F>(
    images: &[B],
    recognize: F,
    readers: &[Box<dyn Reader>],
    options: &Options,
    cutter: &dyn Cutter,
) -> Result<Vec<PreparedPage>, PipelineError>
where
    B: AsRef<[u8]> + Sync,
    F: FnOnce() -> Vec<Result<vision::Page, VisionError>>,
{
    prepare_stoppable(images, recognize, readers, options, cutter, None)
}

/// [`prepare_with`] under a stop flag: once `stop` is set, the batch lane
/// starts no new engine batch, the call in flight is given the flag
/// ([`Reader::read_batch_until`]: an engine gives up its request), and every
/// batch item not yet read fails with [`ReadError::Stopped`] (the caller,
/// which set the flag, does not publish the result).
///
/// # Errors
/// As [`prepare`].
///
/// # Panics
/// Only if a worker thread of the pool panics, which is a bug. A panic of
/// the batch lane, or a lane that cannot start, fails the lane's items
/// instead.
pub fn prepare_stoppable<B, F>(
    images: &[B],
    recognize: F,
    readers: &[Box<dyn Reader>],
    options: &Options,
    cutter: &dyn Cutter,
    stop: Option<&AtomicBool>,
) -> Result<Vec<PreparedPage>, PipelineError>
where
    B: AsRef<[u8]> + Sync,
    F: FnOnce() -> Vec<Result<vision::Page, VisionError>>,
{
    prepare_upright(
        images,
        || recognize().into(),
        readers,
        options,
        cutter,
        stop,
    )
}

/// [`prepare_stoppable`] with a `recognize` that brings the pages upright
/// and says what it did ([`orient::recognize_upright`]): the steps after
/// Vision use each page's [`Recognition::bytes`], and each page's summary
/// has its [`PageOrientation`].
///
/// # Errors
/// As [`prepare`].
///
/// # Panics
/// As [`prepare_stoppable`].
pub fn prepare_upright<B, F>(
    images: &[B],
    recognize: F,
    readers: &[Box<dyn Reader>],
    options: &Options,
    cutter: &dyn Cutter,
    stop: Option<&AtomicBool>,
) -> Result<Vec<PreparedPage>, PipelineError>
where
    B: AsRef<[u8]> + Sync,
    F: FnOnce() -> Recognition,
{
    prepare_painted(images, recognize, readers, options, cutter, stop, false)
        .map(|(pages, _, _)| pages)
}

/// Per page of a run, the page as shown with its bleed-through painted out,
/// encoded; `None` for a page that was not painted.
pub(crate) type PaintedPages = Vec<Option<Vec<u8>>>;

/// [`prepare_upright`], and with `keep_painted`, each page as shown with
/// its bleed-through painted out (`None` for a page that was not painted),
/// for the dispute tiebreaker, which cuts its word pictures after the run.
/// Without it the painted pages are dropped as soon as the run's last step
/// that reads them is done. Also returns the run's [`StageTimes`].
///
/// # Errors
/// As [`prepare`].
///
/// # Panics
/// As [`prepare_stoppable`].
#[allow(clippy::too_many_lines)] // one run: queue, recognize, reshape, cut, collect
pub(crate) fn prepare_painted<B, F>(
    images: &[B],
    recognize: F,
    readers: &[Box<dyn Reader>],
    options: &Options,
    cutter: &dyn Cutter,
    stop: Option<&AtomicBool>,
    keep_painted: bool,
) -> Result<(Vec<PreparedPage>, PaintedPages, StageTimes), PipelineError>
where
    B: AsRef<[u8]> + Sync,
    F: FnOnce() -> Recognition,
{
    let infos = ReaderInfo::of(readers);
    let limits = batch_limits(readers);
    let strips = strip_policies(readers, &limits);
    let [page_readers, block_readers, page_batchers, block_batchers] =
        reader_kinds(&infos, &limits);
    // A page reader that wants its pages reshaped waits for Vision (the
    // reshaping needs its words); the others do not.
    let page_policies = page_policies(readers, &infos, &limits);
    let (reshaped_pages, page_batchers): (Vec<usize>, Vec<usize>) = page_batchers
        .into_iter()
        .partition(|&reader| page_policies[reader].is_some());
    let reshaped_pages: Vec<pages::Policed> = reshaped_pages
        .into_iter()
        .filter_map(|reader| {
            let name = pool::safe_name(readers[reader].as_ref(), reader);
            Some((reader, name, page_policies[reader]?))
        })
        .collect();
    // Hints: Vision's text of each page, for the page batch readers that
    // want it; a cell per page, settled once Vision's call has returned
    // (below), which the reader waits for before it sends the page.
    let wants_hints = hint_readers(readers, &infos, &limits);
    let hints: Vec<Arc<PageHint>> = if wants_hints.contains(&true) {
        images.iter().map(|_| Arc::new(PageHint::new())).collect()
    } else {
        Vec::new()
    };
    for reader in readers {
        // A reader that panics here fails in its calls, not in the run.
        let _ = catch_unwind(AssertUnwindSafe(|| reader.begin_document()));
    }
    let t0 = Instant::now();
    let queue = Queue::new();
    let budget = Arc::new(CropBudget::new(options.crop_budget));
    let pooled = page_readers.len() + block_readers.len();
    let workers = if pooled == 0 {
        0
    } else {
        options.workers.clamp(1, cli::MAX_WORKERS)
    };
    let batching =
        !(page_batchers.is_empty() && block_batchers.is_empty() && reshaped_pages.is_empty());
    // The missed-words stage plans on its own thread beside the readers
    // ([`recover_missed`]): it is handed its pages once Vision and the
    // bleed-through step are done, and reads no witness band before
    // `lane_done` opens.
    let lane_done = Latch::default();
    let recovery = options.recover_missed.map(|reread| Recovery {
        cutter,
        reread,
        readers,
        crop_bytes: options.crop_budget,
        dpi: options.dpi,
        stop,
        lane_done: &lane_done,
    });
    let (to_planner, planner_input) = std::sync::mpsc::channel::<Planning<'_>>();

    let scoped = thread::scope(|scope| {
        // However the producer ends (a worker that cannot start included),
        // the workers are told to finish: the guard exists before the first
        // worker does. The lane ends when `to_lane` is dropped, which an
        // unwinding producer does too.
        let closer = CloseOnDrop(&queue);
        // However the producer ends before it settles the hint cells (a
        // panic in Vision's call included), they are closed before the lane
        // is joined: no page waits for a hint that cannot come.
        let _hints_closed = CloseHintsOnDrop(&hints);
        let (to_lane, lane_input) = std::sync::mpsc::channel::<lane::Batch<'_>>();
        let mut handles = Vec::with_capacity(workers);
        let mut failed = None;
        for n in 0..workers {
            match pool::spawn_worker(scope, n, || queue.work(readers, t0)) {
                Ok(handle) => handles.push(handle),
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = failed {
            drop(closer);
            for handle in handles {
                let _ = handle.join();
            }
            return Err(PipelineError::Spawn(e.kind()));
        }
        // A lane that cannot start is not the end of the run: its items
        // fail (below), and the pages keep Vision's text and the pool's
        // readings.
        let mut lane_start_error = None;
        let lane_handle = if batching {
            match pool::spawn_worker(scope, workers, move || {
                lane::run(&lane_input, readers, options.dpi, t0, stop)
            }) {
                Ok(handle) => Some(handle),
                Err(e) => {
                    lane_start_error = Some(e);
                    None
                }
            }
        } else {
            None
        };
        // Opened as drained once every reader call of the run has returned
        // (below), or as cancelled when the run unwinds before that: the
        // planning never waits on it forever, and reads no band for a run
        // that is unwinding.
        let lane_closed = CancelOnDrop(&lane_done);
        // A planning thread that cannot start: the stage plans after the
        // lane instead (below).
        let planner = recovery.as_ref().map(|recovery| {
            pool::spawn_worker(scope, workers + 2, move || {
                planner_input
                    .recv()
                    .ok()
                    .map(|input| recover_missed(&input, recovery))
            })
        });

        let mut feed = LaneFeed::new(&to_lane, &limits);
        // The pages' calls do not wait for Vision when the file is shown as
        // stored (most pages) and its other side is not to be checked for
        // bleed-through (a batch reader that wants hints then waits in its
        // call for its pages' hint cells, settled below); the blocks' calls
        // do.
        let stored_up: Vec<bool> = images
            .iter()
            .map(|image| orient::stored_orientation(image.as_ref()).is_up())
            .collect();
        let early: Vec<bool> = stored_up
            .iter()
            .enumerate()
            .map(|(page, &up)| {
                let paired = options
                    .bleed_through
                    .as_ref()
                    .is_some_and(|pairing| pairing.partner(page).is_some());
                up && !paired
            })
            .collect();
        queue_pages(
            images,
            &early,
            &queue,
            &page_readers,
            &page_batchers,
            &mut feed,
            (&hints, &wants_hints),
        );
        let mut times = StageTimes::default();
        let clock = Instant::now();
        let mut recognition = recognize();
        times.vision = clock.elapsed();
        // The hints, once Vision's call has returned: every cell is settled
        // now, with the page's text as Vision read it (before any
        // bleed-through is taken out), cut to its bound, or closed with
        // none: a page Vision did not read, and every page if no reader
        // still wants hints (its server offers no speculative decoding) or
        // the run is stopping. The pages waiting for them go now.
        //
        // A page queued before Vision answered that Vision's answer turns is
        // read again as shown, and only that reading is kept (`stale`,
        // below): its first request is superseded, so its cell is closed
        // without the hint, and the request as shown gets a cell of its own,
        // filled with it (`shown_hints`, the cells the steps after Vision
        // hand out). An early page is never paired, so it is shown
        // otherwise than stored only if it was turned.
        let filling = recognition.pages.len() == hints.len()
            && !hints.is_empty()
            && hints_wanted(readers, &wants_hints, stop);
        let shown_hints: Vec<Arc<PageHint>> = hints
            .iter()
            .enumerate()
            .map(|(n, hint)| match recognition.pages.get(n) {
                Some(Ok(page)) if filling => {
                    let text = PageHint::vision_text(page);
                    if early[n] && recognition.orientation(n).turn != orient::Turn::None {
                        hint.close();
                        let own = PageHint::new();
                        own.set(text);
                        Arc::new(own)
                    } else {
                        hint.set(text);
                        Arc::clone(hint)
                    }
                }
                _ => {
                    hint.close();
                    Arc::clone(hint)
                }
            })
            .collect();
        let clock = Instant::now();
        let sheets::Cleared {
            reports: bleed_reports,
            painted,
            removed,
        } = match &options.bleed_through {
            Some(pairing) => sheets::clear(
                images,
                &mut recognition,
                pairing,
                &sheets::Settings {
                    cutter,
                    dpi: options.dpi,
                    layout: &options.layout,
                    params: bleed::Params::default(),
                    // Nothing reads the pages as shown without a reader or
                    // the missed-words stage: nothing is painted.
                    paint: !readers.is_empty() || options.recover_missed.is_some(),
                },
                &sheets::Limits {
                    budget: &budget,
                    stop,
                    paint_budget: options.paint_budget,
                    held: std::sync::atomic::AtomicUsize::new(0),
                },
            ),
            None => sheets::Cleared::default(),
        };
        times.bleed = options.bleed_through.as_ref().map(|_| clock.elapsed());
        let clock = Instant::now();
        // The missed-words stage does not run when a read of Vision's first
        // pass did not answer in time: the run fails on it (`assemble`), and
        // a stuck reader may still hold Vision.
        let pass1_timed_out = recognition
            .pages
            .iter()
            .any(|r| r.as_ref().err().is_some_and(VisionError::is_timeout));
        let recovering = options.recover_missed.is_some()
            && recognition.pages.len() == images.len()
            && !pass1_timed_out;
        // Vision's pages are shared with the planning until it is done, and
        // given back to the run's result after it.
        let shared_pages = Arc::new(std::mem::take(&mut recognition.pages));
        let mut upright = Upright::of(images, &recognition, (&stored_up, &early), painted);
        let recognized: &Vec<Result<vision::Page, VisionError>> = &shared_pages;
        let mut plan_here = None;
        if recovering {
            let input = Planning {
                pages: Arc::clone(&shared_pages),
                actions: (0..images.len())
                    .map(|page| recognition.orientations.get(page).map(|o| o.action))
                    .collect(),
                images: upright.planned(images, &recognition.turned),
            };
            if let Err(std::sync::mpsc::SendError(input)) = to_planner.send(input) {
                plan_here = Some(input);
            }
        }
        drop(to_planner);
        let bytes = upright.all();
        let wordless: Vec<bool> = recognized
            .iter()
            .map(|r| {
                r.as_ref()
                    .is_ok_and(|page| page.lines.iter().all(|l| l.words.is_empty()))
            })
            .collect();

        let run = Run {
            queue: &queue,
            cutter,
            options,
            t0,
            block_readers: &block_readers,
            block_batchers: &block_batchers,
            budget: &budget,
            strips: &strips,
            upright: &upright,
            bytes: &bytes,
            hints: &shown_hints,
            wants_hints: &wants_hints,
            wordless: &wordless,
        };
        let shown_failed = if recognized.len() == images.len() {
            queue_shown_pages(
                images,
                readers,
                (&page_readers, &page_batchers),
                &run,
                &mut feed,
            )
        } else {
            Vec::new()
        };
        let mut notes: Vec<PageNotes> = images.iter().map(|_| PageNotes::default()).collect();
        // The page readers each wordless page was not sent to: those that
        // would have been sent it as shown or late, and every reader of
        // reshaped pages.
        for (page, note) in notes.iter_mut().enumerate() {
            if !run.wordless(page) {
                continue;
            }
            if recognized.len() == images.len() && (upright.shown[page] || upright.late[page]) {
                note.skipped
                    .extend(page_readers.iter().chain(&page_batchers));
            }
            note.skipped
                .extend(reshaped_pages.iter().map(|&(reader, _, _)| reader));
        }
        // The reshaping of the opted-in readers' pages runs beside the
        // cutting of the other readers' blocks (its own thread and its own
        // feed of the lane), so neither waits for the other.
        let (crops, mut done, reshape_notes, reshape_given) = thread::scope(|inner| {
            let reshape = || {
                let mut own = LaneFeed::new(&to_lane, &limits);
                let mut inputs: Vec<PageNotes> =
                    images.iter().map(|_| PageNotes::default()).collect();
                let failed = pages::queue_reshaped_pages(
                    images,
                    recognized,
                    &reshaped_pages,
                    &run,
                    &mut own,
                    stop,
                    &mut inputs,
                );
                (inputs, std::mem::take(&mut own.given), failed)
            };
            let reshaping = (!reshaped_pages.is_empty())
                .then(|| pool::spawn_worker(inner, workers + 1, reshape))
                // A thread that cannot start: reshape here, before the blocks.
                .map(|started| started.map_err(|_| ()));
            let inline = match &reshaping {
                Some(Err(())) => Some(reshape()),
                _ => None,
            };
            let (crops, mut done) =
                cut_blocks(&bytes, recognized, readers, &run, &mut feed, &mut notes);
            let (inputs, given, failed) = match (reshaping, inline) {
                (Some(Ok(handle)), _) => match handle.join() {
                    Ok(reshaped) => reshaped,
                    Err(panic) => std::panic::resume_unwind(panic),
                },
                (_, Some(reshaped)) => reshaped,
                (_, None) => (Vec::new(), Vec::new(), Vec::new()),
            };
            done.extend(failed);
            (crops, done, inputs, given)
        });
        done.extend(shown_failed);
        for (note, reshaped) in notes.iter_mut().zip(reshape_notes) {
            note.inputs = reshaped.inputs;
        }
        times.cutting = clock.elapsed();
        let cut_done = t0.elapsed();
        // Every block is cut and every page payload made: the run's share of
        // the painted pages goes now, while the readers work, unless the
        // caller still reads them. A page the missed-words stage's planning
        // still reads is freed when the planning is done with it.
        if !keep_painted {
            upright.drop_painted();
        }
        let mut given = std::mem::take(&mut feed.given);
        given.extend(reshape_given);
        drop(feed);
        drop(closer);
        drop(to_lane);

        for handle in handles {
            match handle.join() {
                Ok(finished) => done.extend(finished),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        let lane_result = match (lane_handle, lane_start_error) {
            (Some(handle), _) => handle.join().map_err(|_| ReadError::Panicked),
            (None, Some(e)) => Err(ReadError::Spawn(format!(
                "the batch lane could not start: {e}"
            ))),
            (None, None) => Ok((Vec::new(), Vec::new())),
        };
        let lane_calls = match lane_result {
            Ok((finished, calls)) => {
                done.extend(finished);
                calls
            }
            Err(error) => {
                done.extend(lane_failed(&given, readers, t0, &error));
                Vec::new()
            }
        };
        times.readers = reader_times(&infos, &limits, &done, &lane_calls, cut_done);
        // Every reader call of the run has returned: the missed-words
        // stage's witness may read its bands now (never before, so its calls
        // cannot delay or time out a correction's, and the readers' batches
        // are the same as in a run without it). Then the stage's plans.
        let readers_done = Instant::now();
        // A stop set by now came while the readers worked: the stage then
        // plans no page and reads no band.
        lane_done.open(LaneEnd::Drained {
            stopped: stop.is_some_and(|s| s.load(std::sync::atomic::Ordering::SeqCst)),
        });
        drop(lane_closed);
        let recovered = match planner {
            Some(Ok(handle)) => match handle.join() {
                Ok(recovered) => recovered,
                Err(panic) => std::panic::resume_unwind(panic),
            },
            _ => match (plan_here, &recovery) {
                (Some(input), Some(recovery)) => Some(recover_missed(&input, recovery)),
                _ => None,
            },
        };
        let plans = match recovered {
            Some((plans, mut missed)) => {
                // What the run waited for after the readers, less the
                // witness: the planning that was not done beside them.
                missed.after_readers = readers_done.elapsed().saturating_sub(missed.witness);
                times.missed = Some(missed);
                plans
            }
            None => Vec::new(),
        };
        // The readings of a page that was queued before Vision answered and
        // was turned since are of the page before its turn: the page's readings
        // as shown replace them (and had its hint: `shown_hints`). The
        // superseded requests still run (nothing takes back an item already
        // queued); only their readings are dropped here.
        let stale: Vec<bool> = early
            .iter()
            .zip(&upright.shown)
            .map(|(&early, &shown)| early && shown)
            .collect();
        done.retain(|d| {
            let early = page_readers.contains(&d.reader) || page_batchers.contains(&d.reader);
            !(stale[d.page] && early && d.outcome.block.is_none() && !d.shown)
        });
        let painted = if keep_painted {
            upright.take_painted()
        } else {
            Vec::new()
        };
        drop(upright);
        // The planning is done: Vision's pages are the run's alone again.
        recognition.pages =
            Arc::try_unwrap(shared_pages).unwrap_or_else(|shared| (*shared).clone());
        let extras = (crops, notes, plans, bleed_reports, removed);
        Ok((recognition, done, extras, painted, times))
    });
    let (recognition, done, extras, painted, mut times) = scoped?;
    let pages = assemble(
        images.len(),
        recognition,
        done,
        extras,
        (&infos, options),
        &mut times,
    )?;
    Ok((pages, painted, times))
}

/// What the missed-words stage of a run works with.
struct Recovery<'a> {
    cutter: &'a dyn Cutter,
    reread: missed::Reread,
    readers: &'a [Box<dyn Reader>],
    /// The size of the run's crop budget. The stage keeps its own soft
    /// account of that size beside the run's (it plans while the readers'
    /// crops are held): half for the images of one Vision call, half for
    /// the witness bands not yet read.
    crop_bytes: usize,
    dpi: f64,
    stop: Option<&'a AtomicBool>,
    /// Open once every reader call of the run has returned; no witness band
    /// is read before.
    lane_done: &'a Latch,
}

/// The pages the missed-words stage plans, handed over once Vision and the
/// bleed-through step are done.
struct Planning<'a> {
    /// Vision's first pass, one result per page.
    pages: Arc<Vec<Result<vision::Page, VisionError>>>,
    /// What orientation did on each page (`None`: the run did not orient).
    actions: Vec<Option<orient::Action>>,
    /// Each page as the steps after Vision read it.
    images: Vec<PageBytes<'a>>,
}

/// The missed-words stage on every page Vision read, up to
/// [`missed::finish`]; `None` for a page Vision failed on. It runs on its own
/// thread beside the readers, on the schedule of [`schedule_missed`]: each
/// page's grey pixels come from the cutter and [`missed::plan_page`] reads
/// its regions again and makes the witness bands of its risky words (only
/// when the run has an `engine:paddle` reader). Returns the plans and the
/// times of the planning and of the witness.
fn recover_missed(
    input: &Planning<'_>,
    run: &Recovery<'_>,
) -> (Vec<Option<missed::Plan>>, MissedTimes) {
    let mut plan_one = |page: usize, vision: &vision::Page, limits: &missed::Limits<'_>| {
        let action = input.actions.get(page).copied().flatten();
        let gray = (missed::may_try(action) && vision.width > 0 && vision.height > 0)
            .then(|| {
                let whole = PixelRect {
                    x: 0,
                    y: 0,
                    width: vision.width,
                    height: vision.height,
                };
                let image = input.images.get(page)?;
                catch_unwind(AssertUnwindSafe(|| {
                    run.cutter.cut_gray(image.bytes(), &[whole])
                }))
                .ok()
                .and_then(|mut cut| cut.pop())
                .and_then(Result::ok)
            })
            .flatten();
        missed::plan_page(vision, gray.as_ref(), action, run.reread, limits)
    };
    let witness = missed::witness_reader(run.readers)
        .map(|(reader, limit)| (run.readers[reader].as_ref(), limit));
    schedule_missed(
        &input.pages,
        &mut plan_one,
        &MissedSchedule {
            crop_bytes: run.crop_bytes,
            witness,
            dpi: run.dpi,
            stop: run.stop,
            lane_done: run.lane_done,
        },
    )
}

/// One page's planning as [`schedule_missed`] calls it: the page's index,
/// Vision's page and the page's limits in, its plan out.
type PlanPage<'p> = dyn FnMut(usize, &vision::Page, &missed::Limits<'_>) -> missed::Plan + 'p;

/// What [`schedule_missed`] works with.
struct MissedSchedule<'a> {
    /// The size of the crop budget ([`Recovery::crop_bytes`]).
    crop_bytes: usize,
    /// The witness reader and its batch size.
    witness: Option<(&'a dyn Reader, usize)>,
    dpi: f64,
    stop: Option<&'a AtomicBool>,
    /// Open once every reader call of the run has returned; no witness band
    /// is read before.
    lane_done: &'a Latch,
}

/// The missed-words stage's schedule.
///
/// Page by page, in page order: a page Vision failed on gets `None`; before
/// a page Vision read, the bands waiting for the witness are all read
/// (partial batch included) if they hold more than a quarter of the crop
/// budget; the stop flag is checked (a stopped page is skipped); the page is
/// planned (`plan_one`) with room for half the budget less the waiting
/// bands; the first page whose crop read did not answer in time ends the
/// stage for the document ([`abandon`]); and after the page, the waiting
/// bands are read in whole witness batches once there are a batch of them.
/// At the end every band still waiting is read. So the witness requests
/// depend only on the pages and the budget, not on when the planning runs:
/// the same bands, in the same order, cut at the same batch boundaries, and
/// every page plans with the same room.
///
/// The planning runs beside the readers until the first witness request:
/// there it waits until every reader call of the run has returned
/// (`lane_done`), so a witness call never runs beside a reader's, and the
/// rest of the stage runs after the readers. It also waits there before it
/// ends (or abandons), and what it learns of the readers' end decides the
/// result: if the run unwinds, nothing is read and the plans are given up
/// (empty); if the stop flag was set while the readers worked, every page
/// Vision read is skipped as stopped and nothing is read, whatever the
/// planning did beside the readers.
fn schedule_missed(
    pages: &[Result<vision::Page, VisionError>],
    plan_one: &mut PlanPage<'_>,
    s: &MissedSchedule<'_>,
) -> (Vec<Option<missed::Plan>>, MissedTimes) {
    let started = Instant::now();
    let mut times = MissedTimes::default();
    // Time waiting for the lane (the readers' time, not the stage's).
    let lane_wait = std::cell::Cell::new(Duration::ZERO);
    let half = s.crop_bytes / 2;
    let waiting = |plans: &[Option<missed::Plan>]| {
        plans
            .iter()
            .flatten()
            .map(missed::Plan::waiting)
            .fold((0, 0), |(n, b), (m, c)| (n + m, b + c))
    };
    // Wait for the lane; `Err` with the stage's result if the readers'
    // end decides it.
    let lane = || {
        let waited = Instant::now();
        let end = s.lane_done.wait();
        lane_wait.set(lane_wait.get() + waited.elapsed());
        match end {
            LaneEnd::Drained { stopped: false } => Ok(()),
            LaneEnd::Drained { stopped: true } => Err(stopped_stage(pages)),
            LaneEnd::Cancelled => Err(Vec::new()),
        }
    };
    // A witness call, made only once the lane is done.
    let read = |plans: &mut Vec<Option<missed::Plan>>,
                times: &mut MissedTimes,
                witness: Option<(&dyn Reader, usize)>,
                whole: bool| {
        lane()?;
        let reading = Instant::now();
        missed::witness(plans, witness, s.dpi, s.stop, whole);
        times.witness += reading.elapsed();
        Ok(())
    };
    let finished = |times: &mut MissedTimes| {
        times.planning = started
            .elapsed()
            .saturating_sub(lane_wait.get() + times.witness);
    };
    let mut plans: Vec<Option<missed::Plan>> = Vec::with_capacity(pages.len());
    for (page, vision) in pages.iter().enumerate() {
        let Ok(vision) = vision else {
            plans.push(None);
            continue;
        };
        if let Some((reader, limit)) = s.witness {
            // Room for this page's bands: the waiting ones are read first
            // when they hold more than half of theirs.
            if waiting(&plans).1 > half / 2
                && let Err(ended) = read(&mut plans, &mut times, Some((reader, limit)), false)
            {
                finished(&mut times);
                return (ended, times);
            }
        }
        if s.stop
            .is_some_and(|s| s.load(std::sync::atomic::Ordering::SeqCst))
        {
            plans.push(Some(missed::Plan::skipped(missed::Skip::Stopped)));
            continue;
        }
        let limits = missed::Limits {
            crop_bytes: s.crop_bytes,
            band_bytes: half.saturating_sub(waiting(&plans).1),
            stop: s.stop,
            witness: s.witness.is_some(),
        };
        let beside = s.lane_done.peek().is_none();
        let planning = Instant::now();
        let plan = plan_one(page, vision, &limits);
        if beside {
            times.beside += planning.elapsed();
            times.pages_beside += 1;
        }
        let timed_out = plan.report.skipped == Some(missed::Skip::VisionTimeout);
        plans.push(Some(plan));
        if timed_out {
            let result = match lane() {
                Ok(()) => abandon(plans, pages),
                Err(ended) => ended,
            };
            finished(&mut times);
            return (result, times);
        }
        if let Some((reader, limit)) = s.witness
            && waiting(&plans).0 >= limit
            && let Err(ended) = read(&mut plans, &mut times, Some((reader, limit)), true)
        {
            finished(&mut times);
            return (ended, times);
        }
    }
    if let Err(ended) = read(&mut plans, &mut times, s.witness, false) {
        plans = ended;
    }
    finished(&mut times);
    (plans, times)
}

/// The stage's result when the stop flag was set while the readers worked:
/// every page Vision read skipped as stopped, nothing read.
fn stopped_stage(pages: &[Result<vision::Page, VisionError>]) -> Vec<Option<missed::Plan>> {
    pages
        .iter()
        .map(|p| {
            p.as_ref()
                .ok()
                .map(|_| missed::Plan::skipped(missed::Skip::Stopped))
        })
        .collect()
}

/// The stage after a crop read of the second pass did not answer in time
/// (its Vision reader was abandoned, see `vision::watch`): no more Vision
/// call and no witness call for the document, and no page gets an added
/// word. The page that timed out says so; every other page Vision read is
/// skipped as [`missed::Skip::Abandoned`], its bands unread.
fn abandon(
    mut plans: Vec<Option<missed::Plan>>,
    pages: &[Result<vision::Page, VisionError>],
) -> Vec<Option<missed::Plan>> {
    // A plan replaced drops its candidates and its waiting bands.
    for plan in plans.iter_mut().flatten() {
        if plan.report.skipped != Some(missed::Skip::VisionTimeout) {
            *plan = missed::Plan::skipped(missed::Skip::Abandoned);
        }
    }
    let done = plans.len();
    plans.extend(pages[done..].iter().map(|p| {
        p.as_ref()
            .ok()
            .map(|_| missed::Plan::skipped(missed::Skip::Abandoned))
    }));
    plans
}

/// Queue the page items of the pages marked `early` (their files are shown
/// as stored, and their other side is not to be checked for bleed-through),
/// before Vision answers: the pool's page readers' calls, and the batching
/// page readers' items through `feed` (sent at once, full batch or not). A
/// page that Vision's answer turns is read again as shown
/// ([`queue_shown_pages`]) and these readings of it are dropped; any other
/// page waits for that step.
fn queue_pages<'a, B: AsRef<[u8]>>(
    images: &'a [B],
    early: &[bool],
    queue: &Queue<'a>,
    page_readers: &[usize],
    page_batchers: &[usize],
    feed: &mut LaneFeed<'a, '_>,
    (hints, wants_hints): (&[Arc<PageHint>], &[bool]),
) {
    let pages = || images.iter().enumerate().filter(|&(page, _)| early[page]);
    for (page, image) in pages() {
        for &reader in page_readers {
            queue.push(Job {
                page,
                reader,
                block: None,
                image: Payload::Page(image.as_ref()),
            });
        }
    }
    for &reader in page_batchers {
        for (page, image) in pages() {
            feed.push(
                reader,
                lane::Item {
                    page,
                    block: None,
                    image: Payload::Page(image.as_ref()),
                    part: None,
                    hint: hint_for(hints, wants_hints, reader, page),
                },
            );
        }
    }
    feed.flush();
}

/// The whole page `page` as a page reader is sent it once Vision has
/// answered: its file as the run was given it (`original`), or the page as shown
/// ([`Cutter::shown_page`]) for a page whose file is not shown as stored or
/// that was turned or painted ([`Upright::shown`]). Making the page as shown
/// decodes it (a painted page is already made): its working bytes (from its
/// header) are reserved from the crop budget while it is made, as a reshaped
/// page's are. The page as shown is then held in the crop budget until its
/// last reader is done with it; `flush` is called before the producer waits
/// for room.
fn page_payload<'a>(
    page: usize,
    original: &'a [u8],
    run: &Run<'_, 'a>,
    flush: &mut dyn FnMut(),
) -> Result<Payload<'a>, String> {
    if !run.upright.shown[page] {
        return Ok(Payload::Page(original));
    }
    let image = run.bytes[page];
    if run.upright.is_painted(page) {
        run.budget.take(image.len(), flush);
        return Ok(Payload::Shown(Arc::new(Crop::new(
            image.to_vec(),
            run.budget,
        ))));
    }
    let working = match catch_unwind(AssertUnwindSafe(|| run.cutter.page_header(image))) {
        Ok(Ok(Some(header))) => usize::try_from(header.working_bytes()).unwrap_or(usize::MAX),
        // A header that cannot be read: the decode below says why.
        _ => 0,
    };
    let reservation = run.budget.reserve(working, &mut *flush);
    let bytes = catch_unwind(AssertUnwindSafe(|| run.cutter.shown_page(image)))
        .unwrap_or_else(|_| Err("the cutter panicked".to_owned()));
    drop(reservation);
    let bytes = bytes?;
    run.budget.take(bytes.len(), flush);
    Ok(Payload::Shown(Arc::new(Crop::new(bytes, run.budget))))
}

/// Queue the page items that wait for Vision's answer: every page reader's
/// (pool and batch) call on each page that is sent as shown
/// ([`Upright::shown`]), one encoded page shared by all of them, and on each
/// page whose calls were not queued before Vision answered
/// ([`Upright::late`]). Returns the failed calls of the pages that could not
/// be made.
fn queue_shown_pages<'a, B: AsRef<[u8]>>(
    images: &'a [B],
    readers: &[Box<dyn Reader>],
    (page_readers, page_batchers): (&[usize], &[usize]),
    run: &Run<'_, 'a>,
    feed: &mut LaneFeed<'a, '_>,
) -> Vec<Done> {
    let mut failed = Vec::new();
    if page_readers.is_empty() && page_batchers.is_empty() {
        return failed;
    }
    for (page, image) in images.iter().enumerate() {
        if !(run.upright.shown[page] || run.upright.late[page]) || run.wordless(page) {
            continue;
        }
        let payload = match page_payload(page, image.as_ref(), run, &mut || feed.flush()) {
            Ok(payload @ (Payload::Shown(_) | Payload::Page(_))) => payload,
            Ok(Payload::Crop(_)) => continue,
            Err(message) => {
                let all = page_readers.iter().chain(page_batchers);
                failed.extend(all.map(|&r| {
                    let name = pool::safe_name(readers[r].as_ref(), r);
                    page_failed(page, r, &name, run.t0, &message)
                }));
                continue;
            }
        };
        let share = || match &payload {
            Payload::Page(bytes) => Payload::Page(bytes),
            Payload::Shown(crop) => Payload::Shown(Arc::clone(crop)),
            Payload::Crop(crop) => Payload::Crop(Arc::clone(crop)),
        };
        for &reader in page_readers {
            run.queue.push(Job {
                page,
                reader,
                block: None,
                image: share(),
            });
        }
        for &reader in page_batchers {
            feed.push(
                reader,
                lane::Item {
                    page,
                    block: None,
                    image: share(),
                    part: None,
                    hint: run.hint(reader, page),
                },
            );
        }
    }
    feed.flush();
    failed
}

/// Per page of a run, what its stages noted besides the readings: the crop
/// counts, the page notes, the missed-words plan, the bleed-through report
/// and the boxes of the words removed as bleed-through.
type Noted = (
    Vec<CropStats>,
    Vec<PageNotes>,
    Vec<Option<missed::Plan>>,
    Vec<Option<bleed::Report>>,
    Vec<Vec<vision::Rect>>,
);

/// The prepared pages of a run: each page's outcomes in reader order, then
/// block order, through [`prepare_page`]. The correction's and the
/// missed-words stage's last time are added to `times`.
fn assemble(
    pages: usize,
    recognition: Recognition,
    done: Vec<Done>,
    (crops, notes, mut plans, mut bleed, removed): Noted,
    (infos, options): (&[ReaderInfo], &Options),
    times: &mut StageTimes,
) -> Result<Vec<PreparedPage>, PipelineError> {
    let orientations = recognition.orientations;
    let recognized = recognition.pages;
    if recognized.len() != pages {
        return Err(PipelineError::PageCount {
            expected: pages,
            got: recognized.len(),
        });
    }
    // A Vision read that did not answer in time is reported before any other
    // failure: it decides the exit status and that the program ends (a
    // reader may still be stuck, see `vision::watch`).
    if let Some((page, error)) = recognized.iter().enumerate().find_map(|(page, r)| {
        r.as_ref()
            .err()
            .filter(|e| e.is_timeout())
            .map(|e| (page, e))
    }) {
        return Err(PipelineError::Vision {
            page,
            error: error.clone(),
        });
    }
    let mut per_page: Vec<Vec<(usize, ReadOutcome)>> = vec![Vec::new(); pages];
    for d in done {
        per_page[d.page].push((d.reader, d.outcome));
    }
    recognized
        .into_iter()
        .zip(per_page)
        .zip(crops.into_iter().zip(notes))
        .enumerate()
        .map(|(page, ((vision, mut calls), (crops, notes)))| {
            calls.sort_by_key(|(reader, o)| (*reader, o.block.map_or(0, |b| b + 1)));
            let outcomes: Vec<ReadOutcome> = calls.into_iter().map(|(_, o)| o).collect();
            match vision {
                Ok(vision) => {
                    let clock = Instant::now();
                    let mut prepared = prepare_page(&vision, infos, &outcomes, options);
                    times.correction += clock.elapsed();
                    prepared.summary.crops = crops;
                    prepared.summary.strips = notes.strips;
                    prepared.summary.page_inputs = notes.inputs;
                    for &reader in &notes.skipped {
                        if let Some(stats) = prepared.summary.readers.get_mut(reader) {
                            stats.skipped = true;
                        }
                    }
                    prepared.summary.orientation = orientations.get(page).copied();
                    prepared.summary.bleed = bleed.get_mut(page).and_then(Option::take);
                    // The added words join the lines after the correction,
                    // which never saw them.
                    if let Some(plan) = plans.get_mut(page).and_then(Option::take) {
                        let clock = Instant::now();
                        // Nothing comes back where bleed-through was removed.
                        let evidence = missed_evidence(&prepared, &outcomes, options)
                            .removed(removed.get(page).map_or(&[], Vec::as_slice));
                        let outcome = missed::finish_with(plan, &evidence);
                        prepared.summary.missed = Some(outcome.report.clone());
                        prepared.lines =
                            missed::compose(std::mem::take(&mut prepared.lines), &outcome);
                        prepared.missed = Some(outcome);
                        if let Some(missed) = times.missed.as_mut() {
                            missed.finish += clock.elapsed();
                        }
                    }
                    Ok(prepared)
                }
                Err(error) => Err(PipelineError::Vision { page, error }),
            }
        })
        .collect()
}

/// What the page holds for the missed-words stage's last gates
/// ([`missed::Evidence`]): the page's lines after the correction, the
/// whole-page calls of the `engine:ovis` reader and every block call of the
/// `engine:paddle` reader, each with the crop of its layout block (from the
/// layout, whatever became of the call). Every call counts as the reader
/// gave it: a reading that the correction discarded (the 30 % rule) or kept
/// only re-ordered is used too, since neither the count of a word nor its
/// neighbours on a line depend on the order of the lines; a call that failed
/// or was cut off gives nothing.
fn missed_evidence(
    prepared: &PreparedPage,
    outcomes: &[ReadOutcome],
    options: &Options,
) -> missed::Evidence {
    let ovis: Vec<&Result<String, ReadError>> = outcomes
        .iter()
        .filter(|o| o.block.is_none() && o.reader.starts_with("engine:ovis"))
        .map(|o| &o.result)
        .collect();
    let blocks: Vec<&ReadOutcome> = outcomes
        .iter()
        .filter(|o| o.block.is_some() && o.reader.starts_with("engine:paddle"))
        .collect();
    let rects = match &prepared.text {
        Some(text) if !blocks.is_empty() => {
            crop::block_rects(text.vision(), text.layout(), options.crop_margin)
        }
        _ => Vec::new(),
    };
    let area = |r: PixelRect| {
        missed::detect::Area::of(
            f64::from(r.x),
            f64::from(r.y),
            f64::from(r.width),
            f64::from(r.height),
        )
    };
    // Every layout block, with its Paddle calls (none: a block Paddle did
    // not read, which still holds its candidates), then any call of a block
    // the layout does not have.
    let mut paddle: Vec<missed::BlockCall<'_>> = Vec::with_capacity(rects.len());
    for (b, rect) in rects.iter().enumerate() {
        let start = paddle.len();
        paddle.extend(
            blocks
                .iter()
                .filter(|o| o.block == Some(b))
                .map(|o| (rect.map(area), Some(&o.result))),
        );
        if paddle.len() == start {
            paddle.push((rect.map(area), None));
        }
    }
    paddle.extend(
        blocks
            .iter()
            .filter(|o| o.block.is_some_and(|b| b >= rects.len()))
            .map(|o| (None, Some(&o.result))),
    );
    missed::Evidence::new(&prepared.lines, &ovis, &paddle)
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
    write_pdf_with_metadata(out, images, pages, dpi, Metadata::untitled_now())
}

/// [`write_pdf`] with the document's metadata given ([`pdf::meta`]): a
/// document that was scanned says when, and what it is called.
///
/// # Errors
/// As [`write_pdf`].
pub fn write_pdf_with_metadata<W, B>(
    out: W,
    images: &[B],
    pages: &[PreparedPage],
    dpi: f64,
    metadata: Metadata,
) -> Result<(W, Vec<PageReport>), PipelineError>
where
    W: Write,
    B: AsRef<[u8]>,
{
    let stored = vec![Stored::Original; images.len()];
    write_pdf_stored(out, images, &stored, pages, dpi, metadata)
}

/// What a page shows when its picture is stored as received
/// ([`Stored::Original`]) where that is not the page's own image: the
/// scanner's JPEG of a page whose sheet [`crate::geometry`] placed, as
/// received, or the picture of a page whose show-through was removed
/// ([`place::CleanPage::picture`], [`Original::page_picture`]); and where it
/// goes on the page ([`pdf::Placement`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Original {
    /// The JPEG file, embedded as it is.
    pub jpeg: Vec<u8>,
    /// The rendered page's size and the map onto it.
    pub placement: pdf::Placement,
}

impl Original {
    /// `jpeg`, a picture of the page itself with no orientation tag (a
    /// cleaned page's picture), drawn pixel for pixel over the whole page
    /// (the identity map: the page shows it as it shows the page's own
    /// image); `None` when its header cannot be read.
    #[must_use]
    pub fn page_picture(jpeg: Vec<u8>) -> Option<Self> {
        let header = crate::imageio::ImageHeader::read(&jpeg).ok()?;
        Some(Self {
            placement: pdf::Placement {
                width: header.width,
                height: header.height,
                to_page: crate::geometry::Affine::IDENTITY,
                paper_rgb: [255, 255, 255],
            },
            jpeg,
        })
    }
}

/// [`write_pdf_with_metadata`] with each page's picture stored as `stored[i]`
/// says ([`crate::pageimage`]): the scan as received, a re-encoded image, or
/// layers. The text layer is the same whatever the picture; its content
/// streams are compressed (Flate) when any picture is re-encoded. A stored
/// picture the writer rejects (a validation error: nothing of it was
/// written) is replaced by the scan as received, so one bad picture never
/// fails the document, and the page's report says so
/// ([`PageReport::picture_replaced`]); the encoder checks the same before
/// it chooses a picture, so this does not happen in a run.
///
/// # Errors
/// As [`write_pdf`]; [`PipelineError::PageCount`] also if `stored` differs
/// in length.
pub fn write_pdf_stored<W, B>(
    out: W,
    images: &[B],
    stored: &[Stored],
    pages: &[PreparedPage],
    dpi: f64,
    metadata: Metadata,
) -> Result<(W, Vec<PageReport>), PipelineError>
where
    W: Write,
    B: AsRef<[u8]>,
{
    write_pdf_placed(out, images, &[], stored, pages, dpi, metadata)
}

/// [`write_pdf_stored`] where some pages were placed by
/// [`crate::geometry`] or had their show-through removed: `images[i]` is
/// then the rendered or cleaned page (as the pipeline turned it upright,
/// [`crate::orient`]), and `originals[i]` the scanner's JPEG with its
/// placement, or the cleaned page's picture over the whole page
/// ([`Original::page_picture`]). Where such a page's picture is the scan
/// as received ([`Stored::Original`], or the replacement of a picture the
/// writer refused), that JPEG is drawn untouched through the placement
/// composed with the page's upright turn ([`PdfWriter::add_placed_page`]);
/// every other picture is made from `images[i]`. A placement the writer
/// refuses (a validation error: nothing of it was written) is replaced by the
/// rendered page, and the
/// page's report says so ([`PageReport::picture_replaced`]). An empty
/// `originals` places no page.
///
/// # Errors
/// As [`write_pdf_stored`]; [`PipelineError::PageCount`] also if
/// `originals` is neither empty nor one per page.
#[allow(clippy::too_many_arguments)]
pub fn write_pdf_placed<W, B>(
    out: W,
    images: &[B],
    originals: &[Option<Original>],
    stored: &[Stored],
    pages: &[PreparedPage],
    dpi: f64,
    metadata: Metadata,
) -> Result<(W, Vec<PageReport>), PipelineError>
where
    W: Write,
    B: AsRef<[u8]>,
{
    for count in [pages.len(), stored.len()] {
        if images.len() != count {
            return Err(PipelineError::PageCount {
                expected: images.len(),
                got: count,
            });
        }
    }
    if !originals.is_empty() && originals.len() != images.len() {
        return Err(PipelineError::PageCount {
            expected: images.len(),
            got: originals.len(),
        });
    }
    let whole = |error| PipelineError::Pdf { page: None, error };
    // Content streams are compressed when any picture is re-encoded; a
    // document whose pictures are all stored as received keeps its content
    // streams uncompressed.
    let compress = stored.iter().any(|s| *s != Stored::Original);
    let mut writer = PdfWriter::new(out)
        .map_err(whole)?
        .with_metadata(metadata)
        .with_compressed_content(compress);
    let mut reports = Vec::with_capacity(pages.len());
    for (page, ((image, prepared), stored)) in images.iter().zip(pages).zip(stored).enumerate() {
        let lines = &prepared.lines;
        let placed = originals.get(page).and_then(Option::as_ref);
        // The scan as received: the scanner's JPEG placed on the rendered
        // page, a cleaned page's picture over the whole page, or the page's
        // own JPEG. Where the writer refuses the
        // placement (which a plan never makes: nothing of it was written),
        // the rendered page is written instead and the page's picture
        // counts as replaced (the second value).
        let own = pdf::Page {
            jpeg: image.as_ref(),
            dpi,
            lines,
        };
        let as_received = |writer: &mut PdfWriter<W>| match placed {
            Some(original) => match writer.add_placed_page(
                &pdf::Page {
                    jpeg: &original.jpeg,
                    dpi,
                    lines,
                },
                &original.placement,
                orient::stored_orientation(image.as_ref()),
            ) {
                Err(e) if e.is_validation() => (writer.add_page(&own), true),
                other => (other, false),
            },
            None => (writer.add_page(&own), false),
        };
        let written = match stored {
            Stored::Original => as_received(&mut writer),
            Stored::Recompressed(image) => (writer.add_picture_page(image, dpi, lines), false),
            Stored::Layered(layers) => (writer.add_layered_page(layers, dpi, lines), false),
        };
        // A rejected picture wrote nothing: the page gets the scan.
        let (written, replaced) = match written {
            (Err(e), _) if e.is_validation() && *stored != Stored::Original => {
                (as_received(&mut writer).0, true)
            }
            other => other,
        };
        let report = written.map_err(|error| PipelineError::Pdf {
            page: Some(page),
            error,
        })?;
        reports.push(PageReport {
            picture_replaced: replaced,
            ..report
        });
    }
    let sink = writer.finish().map_err(whole)?;
    Ok((sink, reports))
}

/// Words of one page that did not reach the PDF's text layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Omission {
    /// The page, from 0.
    pub page: usize,
    /// Vision's words minus the words the writer wrote: every word that is
    /// missing, whether a line was never built (no usable geometry) or the
    /// writer refused it.
    pub words: usize,
    /// Added words ([`crate::missed`]) that the writer did not write,
    /// counted apart so that they neither hide nor add to Vision's losses.
    pub added: usize,
    /// Lines the writer refused ([`PageReport::lines_skipped`]).
    pub lines_skipped: usize,
}

/// The pages that lost words between Vision and the PDF's text layer, given
/// the pages as prepared and what the writer reported for each. A page with
/// nothing missing is not listed.
#[must_use]
pub fn omissions(pages: &[PreparedPage], reports: &[PageReport]) -> Vec<Omission> {
    pages
        .iter()
        .zip(reports)
        .enumerate()
        .filter_map(|(page, (prepared, report))| {
            // Words the tiebreaker removed on purpose are not losses.
            let removed = prepared.text.as_ref().map_or(0, TextLayer::removed);
            let words = prepared
                .summary
                .words
                .saturating_sub(removed)
                .saturating_sub(report.words_written.saturating_sub(report.added_written));
            let added = prepared
                .missed
                .as_ref()
                .map_or(0, |m| m.report.added)
                .saturating_sub(report.added_written);
            (words > 0 || added > 0 || report.lines_skipped > 0).then_some(Omission {
                page,
                words,
                added,
                lines_skipped: report.lines_skipped,
            })
        })
        .collect()
}

/// The lines, words and page sizes a PDF should report, in the JSON format of
/// `tools/pdf-text-check.swift` (the same file `examples/sample_pdf.rs`
/// writes next to its PDF). The text of a missed-words candidate that was
/// not added is in it only with `show_text` (`--show-text`).
#[must_use]
pub fn expected_json(
    pages: &[PreparedPage],
    reports: &[PageReport],
    dpi: f64,
    show_text: bool,
) -> Value {
    let pages: Vec<Value> = pages
        .iter()
        .zip(reports)
        .map(|(page, report)| {
            let word = |w: &pdf::Word| {
                let mut entry = json!({
                    "text": w.text, "x": w.x, "y": w.y, "w": w.width, "h": w.height
                });
                if let Some(id) = w.added {
                    let witness = page
                        .missed
                        .as_ref()
                        .and_then(|m| m.candidates.get(id as usize))
                        .and_then(|c| c.witness.clone());
                    entry["added"] = json!(true);
                    entry["reads"] = json!(["plain", "doubled"]);
                    entry["witness"] = json!(witness);
                }
                entry
            };
            let mut entry = json!({
                "width_pt": report.width_pt,
                "height_pt": report.height_pt,
                "dpi": dpi,
                "lines": page.lines.iter().map(|l| json!({
                    "baseline": [l.baseline.start, l.baseline.end],
                    "height": l.height,
                    "words": l.words.iter().map(word).collect::<Vec<_>>(),
                })).collect::<Vec<_>>(),
            });
            if let Some(m) = &page.missed {
                entry["missed"] = missed_json(m, show_text);
            }
            entry
        })
        .collect();
    json!({ "pages": pages })
}

/// The missed-words stage of one page for the `--expected` file: its counts,
/// and every candidate with its box and the gate that dropped it (`null`
/// for an added word). A dropped candidate's text is in it only with
/// `show_text`: it is document text that is in no other output (an added
/// word's text is in the PDF anyway).
fn missed_json(m: &missed::Outcome, show_text: bool) -> Value {
    let r = &m.report;
    let dropped: serde_json::Map<String, Value> = missed::Gate::ALL
        .iter()
        .zip(r.dropped)
        .map(|(g, n)| (g.name().to_owned(), json!(n)))
        .collect();
    json!({
        "skipped": r.skipped.map(|s| format!("{s:?}")),
        "regions": r.regions,
        "regions_read": r.regions_read,
        "images": r.images,
        "candidates": r.candidates,
        "added": r.added,
        "dropped": dropped,
        "admitted": {
            "paddle_band": r.admitted[0],
            "ovis_copy": r.admitted[1],
            "paddle_copy": r.admitted[2],
        },
        "cap_exempt": r.cap_exempt,
        "cap_saved": r.cap_saved,
        "bands": r.bands,
        "over_budget": r.over_budget,
        "seconds": r.elapsed.as_secs_f64(),
        "witness_seconds": r.witness_elapsed.as_secs_f64(),
        "words": m.candidates.iter().map(|c| {
            let mut word = json!({
                "x": c.area.x0, "y": c.area.y0, "w": c.area.width(), "h": c.area.height(),
                "gate": c.gate.map(missed::Gate::name),
                "risky": c.risky,
                "witness": c.witness,
                "contrast": c.contrast,
                "ink_fill": c.ink.fill,
                "ink_columns": c.ink.columns,
                "aspect": c.aspect,
            });
            if show_text || c.gate.is_none() {
                word["text"] = json!(c.text);
            }
            word
        }).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests;
