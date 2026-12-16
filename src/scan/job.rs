//! What happens to the sides after the scan: blank-side detection, the page
//! pipeline (the same library path as `scand process`), publishing, and the
//! spool's fate. [`finish`] turns an [`Acquired`] scan and its [`Spool`] into
//! the run's [`JobResult`].
//!
//! # Failure rules
//!
//! `DESIGN.md` "Document flow", "Failure rules", as implemented:
//!
//! * "**Scanned pages are never lost.** The spool stays until the PDF is
//!   saved." The spool is deleted only after the PDF is published (and not
//!   even then with `--keep-spool`); on every failure before that it is kept
//!   and its path is printed. The one exception is a job in which no side was
//!   ever completed: there are no pages to lose, so the empty spool is
//!   removed (unless `--keep-spool`).
//! * "**Jam mid-document.** Keep the pages scanned so far. A side whose
//!   transfer did not finish (no `pen` page end) is left out. Whether to
//!   build a PDF from the kept pages and mark it incomplete, or to hold them
//!   and append the rescanned pages, is open." The design leaves this open;
//!   this command builds the PDF from the completed sides and names it
//!   `... (incomplete)` by default (`--on-failure publish-partial`), or with
//!   `--on-failure keep-spool` publishes nothing and keeps the spool and its
//!   manifest for a later resume (resume is not built). The same applies to a
//!   device error, a cancel, a stall and a lost connection: they differ only
//!   in what [`JobResult`] reports about the scanner.
//! * "**Reader or hosted-model failure.** A failed reader call costs only
//!   that reading ... A failed filename call falls back to the default name."
//!   That is the pipeline's behaviour, and for the filename the rule of
//!   "Names" below.
//!
//! # Names
//!
//! The name is chosen after OCR and correction and recorded in the manifest
//! with its source (`explicit`, `model`, `default`; [`Spool::set_name`])
//! before anything is staged, so before the publish intent is recorded. In
//! order: the name the job already recorded (used exactly; no model is called
//! again, so recovery of a job whose name was chosen keeps it); `--name` (no
//! model is called); unless `--name-model none`, the model's title as the
//! description ([`crate::namegen`]); else no description. The file is
//! `YYYY-MM-DD <description>.pdf`, or `YYYY-MM-DD Scan.pdf` without
//! one, or the given name as it is ([`crate::scan::name`]); the date is the
//! day of the job's scan time (`started`, which a recovered job takes from
//! its manifest), never the day it is processed. The log says `name: model`,
//! `name: recorded` or `name: default (<category>)`, and nothing else about
//! it. A title is document text: it is in the file name (and so in the
//! opt-in notification), in the PDF's title, in the manifest (name and
//! publish intent), and nowhere else. The staging file in the output folder
//! is named after the job id, not the document. Every message of this job
//! that would show the title (a path in a progress line, a warning or an
//! error) shows the directory and `<named by model>` in its place, and the
//! result says `model_named` so the daemon's log lines do the same.
//!
//! # What the document says about itself
//!
//! The PDF carries a document information dictionary and an XMP packet
//! ([`crate::pdf::meta`]): the title (the description alone, `Scan` without
//! one, the given name), the scan time and its offset, `scand`, the version
//! and the keyword `scan`. The published file carries the scanner's make and
//! model as `kMDItemWhereFroms` (if the session learned it) and the scan time
//! as its creation and modification times ([`crate::filemeta`]), set on the
//! staging file before it is published; a failure to set them is one warning
//! (no path, no text) and the document is published anyway.
//!
//! # Page geometry
//!
//! With `page_geometry` `mac` (as the job's manifest records it; a job from
//! before the setting is `scanner`), every sheet is first placed on its
//! page ([`crate::pipeline::place`], `Job::place_sheets`): from then on the
//! blank check, Vision, the readers and the page pictures read the rendered
//! page, and a page stored as received shows the scanner's JPEG drawn
//! through the placement (unless its show-through was removed: below). A
//! sheet that cannot be placed is processed as scanned. One line per
//! sheet, numbers only. Each placed side is bound to
//! the SHA-256 of the file bytes it was placed from: when the PDF is built
//! the side file is read again, and if its bytes are no longer those, the
//! job fails and keeps its spool (as for a side file whose length is no
//! longer the recorded one) rather than publish a JPEG the page was not
//! made from. A side dropped as blank lets go of its rendered page at once.
//!
//! # Show-through removed
//!
//! With `--bleed-through remove` (the default) each duplex sheet with both
//! faces gets its other face's show-through removed from the pages the
//! blank check, the readers and the PDF's pictures read
//! ([`crate::showthrough`], the removal the joint decision judges):
//! placed, in the placement step with its
//! joint decision; not placed, where the blank check decodes it for the
//! joint decision (`joint::judge_pairs`), or with no blank check in a step
//! of its own (`Job::clean_unplaced`). `Job::page_bytes` is that page
//! wherever one was made: the production pixel rule, Vision in the blank
//! check, the show-through check and the whole pipeline (Vision, the
//! bleed-through step, the page and block readers, the missed-words stage,
//! the tiebreaker, the name model) read it, and the PDF's picture is made
//! from it, turned upright as it was read, at every `pdf_images` level.
//! That page is a JPEG at [`place::PAGE_QUALITY`] ([`place::CleanPage`]);
//! the re-encoded pictures are made from and checked against it. Stored as
//! received (with `original`, or a page that falls back to it) a cleaned
//! page is its picture: the same lifted pixels encoded no larger than the
//! scanner's JPEG of that side ([`place::picture_jpeg`]), not the scanner's
//! JPEG, which still shows the show-through; that picture's size is also
//! what a re-encoded picture must beat. A face the removal did not change,
//! or a sheet whose removal failed, keeps the scanner's JPEG (placed: drawn
//! through the placement). One `show-through:` line per sheet
//! (where its map came from, the strength and the pixels and levels lifted
//! per face, the times; or why nothing was removed). A cleaned page of a
//! sheet not placed is bound to the side file's SHA-256 as a placed page
//! is. `--bleed-through keep` removes nothing; simplex sides and sheets
//! missing a face are read as scanned.
//!
//! # Blank sides
//!
//! Each duplex sheet whose two faces paired ([`crate::spool::sheet_pairs`])
//! and completed is judged as one ([`crate::sheetblank::judge_sheet`],
//! `Job::judge_sheets`, the rules of `joint`) on the pages the readers
//! read: with page geometry `mac` in the placement step, from the frames
//! and plan it holds; otherwise here, each side file decoded once, within
//! the same memory admission as the pixel rule below. The joint decision
//! calling a face blank is needed to drop it and is never enough: the
//! production pixel rule's dark pixels (on the same page) less those the
//! decision explained (backing, crease) must stay under the limit; and
//! the per-side check's own protections still keep it (Vision's words on
//! that page, where it confirms blank sides: a face it reads no word on
//! goes; with the show-through rule, words go only when the show-through
//! check confirms them and its own-mark guard finds nothing, under that
//! rule's partner rule). A face is dropped only while both side files of
//! its sheet are the bytes the decision judged. One line per sheet (its
//! folds and time, or why it could not be judged) and one per face (the
//! breakdown, the production count and what kept or dropped it), numbers
//! only. A sheet it cannot judge is judged side by side as below; its
//! failure never drops a side.
//!
//! Every other side is judged by the pixel rule of [`crate::blank`]
//! on a downscaled gray copy, on up to [`Settings::workers`] threads within a
//! decode-memory admission limit (`judging`; the verdicts are used in side
//! order). A side flagged blank is dropped only if it is
//! also confirmed: with `--blank-check pixels` the pixel rule alone decides;
//! otherwise Vision must find no text on it at all (`ocr`, and `show-through`
//! for every side the show-through rule does not judge), and a Vision failure
//! keeps the side. With `--blank-check show-through` (the default) and
//! `--bleed-through remove` a side with a partner on its sheet (a front as
//! much as a back) that is a candidate, or has no ink darker than
//! show-through can be, is also dropped when the bleed-through rule confirms
//! words on it as the partner showing through, the own-mark guard finds no
//! darkness on it that the show-through does not account for, and nothing
//! else is left once the show-through is painted out; any word not confirmed
//! is let go ([`crate::blank::show_through`]). Its partner is read by Vision
//! too, and the sheet is cleared as the pipeline clears it. A side without a
//! partner (a single-sided job, an unpaired sheet) or with `--bleed-through
//! keep` is judged exactly as under `ocr`. A side that cannot be decoded or
//! judged is kept, and so is a sheet whose side files are no longer the
//! bytes Vision read and the pixel rule judged, or whose Vision answers do
//! not match its pages one for one. Only side indices, counts and kinds are
//! reported, never anything read from a page; each side gets one line with
//! what the check measured and decided (`Decided`). A stop asked for during the
//! pixel rule, during or between the Vision reads or before a sheet's
//! show-through check ends the check: nothing is dropped or recorded as
//! dropped, and the job is deferred. The pages Vision read as scanned in the
//! check go to the pipeline (`reuse`): no side is read twice as scanned.
//!
//! With `--bleed-through remove`, the kept sides go to the page pipeline
//! with the two faces of each sheet paired for the bleed-through step
//! ([`crate::bleed`]) by [`crate::spool::sheet_pairs`], from every side
//! record of the job; a side whose other side was dropped as blank, or
//! whose sheet could not be told for certain, has no partner, and the count
//! of such sheets is reported.
//!
//! # Before anything is decoded
//!
//! Every completed side's JPEG frame header is read (a prefix of the file,
//! no decoding) and checked against the pixel limits of
//! [`crate::spool::check_frame`], and the kept sides together must fit the
//! job's byte limit: the pages are held in memory together for OCR and the
//! PDF writer (bounded-memory publishing of very long documents is not
//! built), so a job over the limit fails with a clear error instead of
//! exhausting memory. Either failure keeps the spool.
//!
//! # Exactly-once publication
//!
//! Processing is counted in the manifest before it begins
//! ([`Spool::begin_attempt`]) and uncounted when it ends without a crash, so
//! a job whose processing crashed the program twice is quarantined by
//! start-up recovery. A job in which a Vision read did not answer in time
//! (whether it failed with [`NoDocument::VisionTimeout`] or the retry
//! answered) counts as such a crash: the program ends after it (the daemon
//! restarts itself), so its attempt is not uncounted.
//! Before the PDF becomes visible the manifest records
//! the name about to be taken and the PDF's SHA-256 and length (the publish
//! intent); after the rename the output directory is flushed, then the
//! manifest says `published`, and only then is the spool deleted. Any
//! failure in that chain keeps the spool, and the intent lets the next start
//! recognise the published PDF instead of publishing it twice.
//!
//! # Stopping
//!
//! With [`Settings::stop`] set, the flag is checked at each phase boundary
//! (before the blank check, before the pipeline, after the pipeline, and
//! after naming, before anything is staged), and the pipeline's batch lane
//! starts no new engine batch once it is set and gives up the engine
//! request in flight within 0.1 s. A stop
//! there ends processing cleanly: nothing is published, the spool is kept
//! and the job stays open for the next start ([`NoDocument::Deferred`]).

use std::collections::HashMap;
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use chrono::{DateTime, FixedOffset};

use super::acquire::Acquired;
use super::name::{
    NameSuggester, PLAIN, base_name, description_room, file_name, fit_for, pdf_file_name, suffix,
    suggested_description, title_of,
};
use super::outcome::{
    Document, Failure, HIDDEN_NAME, JobResult, NoDocument, ScanEnd, SpoolFate, log_path,
};
use crate::blank::{self, THUMB_SIDE, show_through};
use crate::bleed;
use crate::esci2::feed::FeedStats;
use crate::filemeta::{self, FileMeta};
use crate::imageio::DecodedImage;
use crate::namegen::{Failure as NameFailure, NameModel};
use crate::orient;
use crate::pdf::meta::Metadata;
use crate::pipeline::cli::{
    PageSettings, Pictures, Recognize, RunError, prepare_pages, write_document,
};
use crate::pipeline::place::{self, Placed};
use crate::pipeline::{Original, PreparedPage};
use crate::progress::Tracker;
use crate::publish::{PublishError, Staging};
use crate::reader::Reader;
use crate::sheetblank::{self, FaceVerdict, SheetVerdict};
use crate::spool::{
    Cleanup, JobState, NameImage, NameSource, PublishIntent, RecordedName, SideRecord, Spool,
    check_side_file,
};
use crate::tiebreak::Context;
use crate::vision;

/// How many sides the blank check reads in one call to Vision: bounds the
/// memory the confirmation holds (a side is about 4 MB).
const CONFIRM_BATCH: usize = 8;

/// What to do with the sides of a scan that ended early.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnFailure {
    /// Build a PDF from the completed sides and mark it incomplete.
    #[default]
    PublishPartial,
    /// Publish nothing; keep the spool and its manifest.
    KeepSpool,
}

/// How a blank candidate is confirmed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlankCheck {
    /// Vision must find no text on it.
    Ocr,
    /// The pixel rule alone.
    Pixels,
    /// As [`BlankCheck::Ocr`], and a side on which the bleed-through rule
    /// confirms the other side of its sheet showing through and that is
    /// blank once the show-through is painted out, whatever its other words,
    /// is dropped too ([`crate::blank::show_through`]; only with
    /// `--bleed-through remove`, and only for a side with a partner on its
    /// sheet: any other side is judged as under [`BlankCheck::Ocr`]). On a
    /// duplex sheet the joint decision judges ([`crate::sheetblank`]) a
    /// face must also be blank to it, and these protections still keep it:
    /// with `--bleed-through remove` a face Vision reads words on goes only
    /// through the show-through check above; with `keep`, any word keeps it.
    #[default]
    ShowThrough,
}

impl BlankCheck {
    /// `ocr`, `pixels` or `show-through`.
    ///
    /// # Errors
    /// A message for any other text.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "ocr" => Ok(Self::Ocr),
            "pixels" => Ok(Self::Pixels),
            "show-through" => Ok(Self::ShowThrough),
            other => Err(format!(
                "must be \"ocr\", \"pixels\" or \"show-through\", got {other:?}"
            )),
        }
    }

    /// The word for it on the command line and in the configuration.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Ocr => "ocr",
            Self::Pixels => "pixels",
            Self::ShowThrough => "show-through",
        }
    }
}

/// Who finds, straightens and fits each sheet onto its page
/// (`page_geometry`, `--page-geometry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PageGeometry {
    /// The scanner returns its whole frame (no deskew, crop or paper-end
    /// detection) and scand places each sheet itself
    /// ([`crate::geometry`]), on the `paper_size` page when it fits.
    #[default]
    Mac,
    /// The scanner straightens and crops each side; nothing more is done.
    Scanner,
    /// The scanner's whole frame, as it is.
    None,
}

impl PageGeometry {
    /// `mac`, `scanner` or `none`.
    ///
    /// # Errors
    /// A message for any other text.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "mac" => Ok(Self::Mac),
            "scanner" => Ok(Self::Scanner),
            "none" => Ok(Self::None),
            other => Err(format!(
                "must be \"mac\", \"scanner\" or \"none\", got {other:?}"
            )),
        }
    }

    /// The word for it on the command line, in the configuration and in
    /// the manifest.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Mac => "mac",
            Self::Scanner => "scanner",
            Self::None => "none",
        }
    }
}

/// What the pixel rule says of a side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pixels {
    /// A blank candidate ([`crate::blank::assess`]).
    Blank,
    /// Not one, but no ink darker than show-through can be
    /// ([`show_through::may_be_show_through`]).
    Faint,
    /// Ink of its own.
    Ink,
}

/// What the pixel rule measured on a side, for its log line.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Measured {
    /// The rule with the run's settings ([`crate::blank::assess`]).
    plain: blank::Verdict,
    /// The rule with the show-through dark ratio
    /// ([`show_through::faint_params`]), when it was asked: with the
    /// show-through rule on, for a side that is not a candidate.
    faint: Option<blank::Verdict>,
    /// The thumbnail's interior (outside the ignored margin), in pixels:
    /// the count `plain`'s dark fraction is of.
    interior: u64,
}

/// The pixel rule's answer on one side: what it says, the digest of the
/// bytes judged (with the show-through rule on), and what it measured.
type Judgement = (Pixels, Option<reuse::Digest>, Measured);

/// The pixel rule's verdicts sorted ([`Job::sort_verdicts`]): the blank
/// candidates, the faint sides, the digests of the bytes judged and what was
/// measured, by side index.
type Sorted = (
    Vec<usize>,
    Vec<usize>,
    HashMap<usize, reuse::Digest>,
    HashMap<usize, Measured>,
);

/// The kept pages' bytes for the pipeline and the pictures (with
/// show-through removed where that was made), and for each page placed by
/// the page geometry and not cleaned the scanner's JPEG and where it goes,
/// and for each cleaned page its picture stored as received
/// ([`Job::kept_pages`]).
type KeptPages = (Vec<Vec<u8>>, Vec<Option<Original>>);

/// What the blank check decided.
#[derive(Default)]
struct Checked {
    /// Sides dropped as blank, by index.
    blank: Vec<usize>,
    /// Sides dropped as blank apart from show-through, by index.
    show_through: Vec<usize>,
    /// Vision's pages of the kept sides it read, for the pipeline.
    read: reuse::Read,
}

/// What the blank check found before the show-through check.
#[derive(Clone, Copy)]
struct Found<'a> {
    /// The sides to judge for show-through, by index (each has a partner).
    judged: &'a [usize],
    /// Vision's pages, by side index, with the digest of the bytes read.
    pages: &'a HashMap<usize, (reuse::Digest, vision::Page)>,
    /// The digest of the bytes the pixel rule judged, by side index.
    judged_bytes: &'a HashMap<usize, reuse::Digest>,
    /// The sides already dropped as blank.
    blank: &'a [usize],
}

/// Everything [`finish`] needs besides the scan.
#[allow(clippy::struct_excessive_bools)]
pub struct Settings<'a> {
    pub out_dir: &'a Path,
    /// The validated `--name`, if given.
    pub name: Option<&'a str>,
    pub keep_spool: bool,
    pub on_failure: OnFailure,
    /// `--blank-threshold`: see [`crate::blank::Params::max_dark_fraction`].
    pub blank_threshold: f64,
    pub blank_check: BlankCheck,
    /// The scan resolution, for the PDF's page size.
    pub dpi: f64,
    pub workers: usize,
    pub readers: &'a [Box<dyn Reader>],
    pub tiebreaks: &'a [Box<dyn Reader>],
    pub tiebreak_context: Context,
    /// Ask the tiebreaker about lone omissions (`--tiebreak-omissions`).
    pub tiebreak_omissions: bool,
    /// What to do about each page's orientation (`--orientation`).
    pub orientation: orient::Setting,
    /// Add the words Vision missed (`--recover-missed`).
    pub recover_missed: bool,
    /// Remove the bleed-through of a sheet's other side
    /// (`--bleed-through`): its show-through from the pages the readers
    /// read ([`crate::showthrough`]) and its words ([`crate::bleed`]),
    /// in the pipeline and in the blank check. `keep` removes neither.
    pub bleed_through: bleed::Setting,
    /// How each page's picture is stored in the PDF (`--pdf-images`,
    /// [`crate::pageimage`]).
    pub pdf_images: crate::pageimage::Level,
    /// How the inks of layered pages draw the edges of strokes
    /// (`--pdf-edges`, [`crate::pageimage::Edge`]).
    pub pdf_edges: crate::pageimage::Edge,
    /// The reader of the drawn page pictures for the reading check: Vision
    /// ([`crate::pageimage::verify::read_by_vision`]), or a fake in tests.
    pub read_drawings: crate::pageimage::ReadDrawings<'a>,
    pub strict: bool,
    pub show_text: bool,
    /// The model that writes the document's title (`--name-model`), if any.
    /// Never asked when `name` is set or the job already recorded a name.
    pub name_model: Option<&'a NameModel>,
    /// The daemon's stop flag, checked at phase boundaries.
    pub stop: Option<&'a AtomicBool>,
    /// Where the job worker observes processing's progress
    /// ([`crate::progress`]): the blank check, the pages kept, naming by the
    /// model and the PDF's building. `None` for `scand scan`.
    pub progress: Option<&'a Tracker<'a>>,
}

impl<'a> Settings<'a> {
    /// How the pages' pictures are stored (`--pdf-images`, `--pdf-edges`,
    /// the workers, the stop flag and the drawings' reader).
    fn pictures(&self) -> Pictures<'a> {
        Pictures {
            level: self.pdf_images,
            edge: self.pdf_edges,
            workers: self.workers,
            stop: self.stop,
            read: self.read_drawings,
        }
    }
}

/// Turn a finished scan into a published document and a [`JobResult`]. See
/// the module documentation for the rules. Progress and the outcome go to
/// `err` (counts, indices, timings and paths only, unless `show_text`).
pub fn finish(
    spool: Spool,
    acquired: Acquired,
    settings: &Settings<'_>,
    recognize: Recognize<'_>,
    suggester: &dyn NameSuggester,
    started: DateTime<FixedOffset>,
    err: &mut dyn Write,
) -> JobResult {
    let clock = Instant::now();
    let Acquired {
        end,
        scanner,
        warnings,
        feed,
    } = acquired;
    let mut job = Job {
        spool,
        settings,
        err,
        warnings: Vec::new(),
        attempt_open: false,
        abandoned_before: crate::vision::watch::abandoned(),
        cleanup_ok: false,
        hidden: Vec::new(),
        placed: HashMap::new(),
        cleaned: HashMap::new(),
        joint: HashMap::new(),
    };
    for warning in warnings {
        job.warn(warning);
    }
    let sides_scanned = job.spool.completed().count();
    let incomplete = matches!(end, ScanEnd::Failed(_));
    match &end {
        ScanEnd::Complete => {}
        ScanEnd::EmptyFeeder => job.say("the feeder is empty; nothing was scanned"),
        ScanEnd::Failed(failure @ (Failure::Unreachable(_) | Failure::Busy)) => {
            job.say(&format!("no scan was made: {failure}"));
        }
        ScanEnd::Failed(failure) => job.say(&format!("the scan ended early: {failure}")),
    }
    if sides_scanned > 0 {
        job.say(&format!(
            "scanned {sides_scanned} {}",
            plural(sides_scanned, "side", "sides")
        ));
    }
    // Whenever anything was fed, also when no side completed (a failure
    // after data on the first side, before its page end).
    if let Some(feed) = feed.filter(FeedStats::fed) {
        job.say(&feed.to_string());
    }

    let (document, dropped) = if sides_scanned == 0 {
        (NoDocument::NothingScanned.into(), Dropped::default())
    } else if kept_by_policy(&end, settings.on_failure) {
        job.say("--on-failure keep-spool: nothing is published");
        (NoDocument::KeptByPolicy.into(), Dropped::default())
    } else {
        job.process(incomplete, recognize, suggester, started, clock)
    };

    let job_id = job.job_id();
    let (spool, warnings) = job.settle(&document, sides_scanned);
    JobResult {
        job_id,
        scan: end,
        scanner,
        sides_scanned,
        blank_dropped: dropped.blank,
        show_through_dropped: dropped.show_through,
        document,
        spool,
        warnings,
    }
}

/// Whether the pages of a scan that ended with `end` are only kept, as the
/// failure policy `on_failure` says (an incomplete scan under
/// `--on-failure keep-spool`): [`finish`] holds them and processes nothing.
#[must_use]
pub fn kept_by_policy(end: &ScanEnd, on_failure: OnFailure) -> bool {
    matches!(end, ScanEnd::Failed(_)) && on_failure == OnFailure::KeepSpool
}

impl From<NoDocument> for Document {
    fn from(why: NoDocument) -> Self {
        Self::NotPublished(why)
    }
}

fn plural<'a>(n: usize, one: &'a str, many: &'a str) -> &'a str {
    if n == 1 { one } else { many }
}

/// The sides the blank check dropped, by index, and why.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Dropped {
    /// Blank: no ink, no words.
    blank: Vec<usize>,
    /// Blank apart from the other side of the sheet showing through.
    show_through: Vec<usize>,
}

impl Dropped {
    fn contains(&self, index: usize) -> bool {
        self.blank.contains(&index) || self.show_through.contains(&index)
    }
}

/// The state of one `finish`.
struct Job<'a, 'e> {
    spool: Spool,
    settings: &'a Settings<'a>,
    err: &'e mut dyn Write,
    warnings: Vec<String>,
    /// A processing attempt is counted in the manifest and not yet ended.
    attempt_open: bool,
    /// The process's count of abandoned Vision reads when the job began
    /// ([`crate::vision::watch::abandoned`]).
    abandoned_before: usize,
    /// The publication is durable and recorded: the spool may go.
    cleanup_ok: bool,
    /// The names of a document named by the model (document text), kept out
    /// of everything this job prints or returns as a message: its base name,
    /// and once the publish step ran, the first file name it tried and the
    /// last (the one it published, or the one an error names; a numbered
    /// name can be shortened as well, [`file_name`]). No other try can reach
    /// a message, so however many names were taken, at most three are kept.
    /// Empty for any other name. See [`Job::scrub`].
    hidden: Vec<String>,
    /// With `page_geometry` `mac`, each side whose sheet was placed on its
    /// page ([`crate::pipeline::place`]), by index: the rendered page every
    /// later stage reads ([`Job::page_bytes`]), where the scanner's JPEG
    /// goes on it, and the digest of the side file it was placed from. A
    /// side not here is read as scanned.
    placed: HashMap<usize, PlacedSide>,
    /// Each side of a duplex sheet not placed whose show-through was
    /// removed, by index: the page every reader reads instead of the side
    /// file ([`Job::page_bytes`]) and its picture, bound to the side file's
    /// bytes it was made from. (A placed side's cleaned page is in its
    /// [`Placed`].)
    cleaned: HashMap<usize, CleanedSide>,
    /// The joint blank decision ([`crate::sheetblank`]) of each duplex
    /// sheet placed with page geometry `mac`, made from its frames and its
    /// plan as it was placed: by the front's index, the back's index, the
    /// SHA-256 of the two side files it judged (front, back) and the
    /// decision (or why it could not be made).
    joint: HashMap<usize, (usize, [reuse::Digest; 2], place::Judged)>,
}

/// A side placed on its page, bound to the bytes it was placed from.
struct PlacedSide {
    /// The rendered page (as scanned, and with the show-through removed)
    /// and the placement.
    placed: Placed,
    /// The SHA-256 of the side file's bytes placement read.
    source: reuse::Digest,
}

/// A sheet's two side files as read (front, back).
type SheetBytes = (Vec<u8>, Vec<u8>);

/// Either side of an unplaced sheet with at least one face lifted.
struct CleanedSide {
    /// Its pixels as shown with the other face's show-through lifted,
    /// encoded ([`place::clean_unplaced`]); `None` for a source only.
    page: Option<place::CleanPage>,
    /// The SHA-256 of the side file's bytes it was made from.
    source: reuse::Digest,
}

/// The `show-through:` line of a sheet (`which`): what the removal did, or
/// why it was not made. Kinds and numbers only.
fn cleaned_line(which: &str, cleaned: &place::Cleaned) -> String {
    match cleaned {
        Ok(report) => format!("show-through: {which}: {report}"),
        Err(why) => format!("show-through: {which}: not removed ({why}); read as scanned"),
    }
}

/// A duplex sheet the joint blank decision judged: its sides by index, the
/// SHA-256 of the two side files it judged (front, back) and the decision.
struct JointSheet {
    front: usize,
    back: usize,
    digests: [reuse::Digest; 2],
    verdict: Box<SheetVerdict>,
}

impl JointSheet {
    /// Each face: its index, its other face's and its verdict.
    fn faces(&self) -> [(usize, usize, &FaceVerdict); 2] {
        [
            (self.front, self.back, &self.verdict.front),
            (self.back, self.front, &self.verdict.back),
        ]
    }
}

/// The sheets the joint blank decision decided, and the sides' own pixel
/// rule verdicts made from the same decodes, by index
/// ([`Job::judge_sheets`]).
type SheetsJudged = (Vec<JointSheet>, HashMap<usize, Result<Judgement, String>>);

/// A sheet's joint blank decision with the SHA-256 of the two side files it
/// judged (front, back), or why it could not be made.
type BoundVerdict = Result<([reuse::Digest; 2], Box<SheetVerdict>), String>;

/// A side decided by its sheet's joint blank decision, for its log line:
/// its other face, the decision's breakdown, what the production pixel
/// rule said of it, its show-through check where one ran, and why it was
/// kept or dropped.
struct JointLine {
    partner: usize,
    face: FaceVerdict,
    production: joint::Production,
    check: Option<show_through::SideCheck>,
    reason: String,
}

/// The log line facts of every face of `sheets` (`standing` the same
/// sheets' standings, `checks` the show-through checks run on them), with
/// the reasons of [`joint::candidates`] and [`joint::decide`].
fn joint_lines(
    sheets: &[JointSheet],
    standing: &[joint::Sheet],
    why: &HashMap<usize, String>,
    checks: &HashMap<usize, show_through::SideCheck>,
) -> HashMap<usize, JointLine> {
    let mut lines = HashMap::new();
    for (s, st) in sheets.iter().zip(standing) {
        for ((side, partner, face), production) in s.faces().into_iter().zip(&st.production) {
            let line = JointLine {
                partner,
                face: face.clone(),
                production: production.clone(),
                check: checks.get(&side).cloned(),
                reason: why.get(&side).cloned().unwrap_or_else(|| "kept".to_owned()),
            };
            lines.insert(side, line);
        }
    }
    lines
}

/// A sheet's frames read for placement: the front's bytes and digest, and
/// the back's when the sheet has one.
type SheetFrames = ((Vec<u8>, reuse::Digest), Option<(Vec<u8>, reuse::Digest)>);

/// The frames of a chunk of sheets ([`read_frames`]): those read, by
/// position in the chunk, and those that could not be, with why.
type ChunkFrames = (Vec<(usize, SheetFrames)>, Vec<(usize, String)>);

/// The digests of a sheet's front and back side files as placement read
/// them.
type SheetDigests = (reuse::Digest, Option<reuse::Digest>);

/// The frames of `chunk`'s sheets (front, optional back) read with `read`,
/// each with the SHA-256 of its bytes; a sheet one of whose sides could not
/// be read is listed with why (a kind, no path). `stopping` is asked before
/// every read: once it says so, nothing more is read and `None` comes back.
fn read_frames(
    chunk: &[(SideRecord, Option<SideRecord>)],
    read: &dyn Fn(&SideRecord) -> io::Result<Vec<u8>>,
    stopping: &dyn Fn() -> bool,
) -> Option<ChunkFrames> {
    let mut frames = Vec::with_capacity(chunk.len());
    let mut unread = Vec::new();
    let one = |side: &SideRecord| -> Option<io::Result<(Vec<u8>, reuse::Digest)>> {
        if stopping() {
            return None;
        }
        Some(read(side).map(|bytes| {
            let digest = reuse::digest(&bytes);
            (bytes, digest)
        }))
    };
    for (k, (front, back)) in chunk.iter().enumerate() {
        let front = match one(front)? {
            Ok(front) => front,
            Err(e) => {
                unread.push((k, format!("a side could not be read ({})", e.kind())));
                continue;
            }
        };
        let back = match back.as_ref().map(one) {
            None => None,
            Some(None) => return None,
            Some(Some(Ok(back))) => Some(back),
            Some(Some(Err(e))) => {
                unread.push((k, format!("a side could not be read ({})", e.kind())));
                continue;
            }
        };
        frames.push((k, (front, back)));
    }
    Some((frames, unread))
}

impl Job<'_, '_> {
    /// `text` with a model-written document name replaced by
    /// [`HIDDEN_NAME`]: the title is document text, and a path in a log line,
    /// a warning or an error would carry it. The longest name is replaced
    /// first, so that no part of a longer one is left.
    fn scrub(&self, text: &str) -> String {
        let mut names: Vec<&String> = self
            .hidden
            .iter()
            .filter(|name| text.contains(name.as_str()))
            .collect();
        if names.is_empty() {
            return text.to_owned();
        }
        names.sort_by_key(|name| std::cmp::Reverse(name.len()));
        names.into_iter().fold(text.to_owned(), |text, name| {
            text.replace(name.as_str(), HIDDEN_NAME)
        })
    }

    /// The path as a message may show it: a path whose file name holds a
    /// model-written name is its directory and [`HIDDEN_NAME`]
    /// ([`log_path`]).
    fn shown(&self, path: &Path) -> String {
        let named = self.hidden.iter().any(|name| {
            path.file_name()
                .is_some_and(|file| file.to_string_lossy().contains(name.as_str()))
        });
        if named {
            log_path(path, true)
        } else {
            self.scrub(&path.display().to_string())
        }
    }

    /// Whether a stop was asked for (checked at phase boundaries).
    fn stopping(&self) -> bool {
        self.settings.stop.is_some_and(|s| s.load(Ordering::SeqCst))
    }
    /// The checks that need no decoding: every completed side's frame header
    /// within the pixel limits, and the sides together within the job's
    /// byte limit.
    fn check_sides(&self) -> Result<(), String> {
        let limits = self.spool.limits();
        let mut total = 0_u64;
        for side in self.spool.completed() {
            check_side_file(&self.spool.side_path(side), limits.side_bytes)
                .map_err(|e| format!("side {}: {e}", side.index))?;
            total = total.saturating_add(side.bytes);
        }
        if total > limits.job_bytes {
            return Err(format!(
                "the sides total {total} bytes, over the job limit of {} bytes; \
                 a document this large is not built (the spool is kept)",
                limits.job_bytes
            ));
        }
        Ok(())
    }
    /// A progress line on stderr: counts, indices, timings and paths only.
    fn say(&mut self, line: &str) {
        let _ = writeln!(self.err, "{line}");
    }

    fn warn(&mut self, line: String) {
        let _ = writeln!(self.err, "warning: {line}");
        self.warnings.push(line);
    }

    fn job_id(&self) -> String {
        self.spool.manifest().job_id.clone()
    }

    /// A stop was asked for before anything was dropped: said, and the job
    /// is left for the next start.
    fn deferred(&mut self) -> (Document, Dropped) {
        self.say("stopping: processing is left for the next start");
        (NoDocument::Deferred.into(), Dropped::default())
    }

    /// The page geometry ([`Job::place_sheets`]), blank detection, the page
    /// pipeline and publishing. Returns what became of the document and the
    /// indices of the sides dropped, and why.
    #[allow(clippy::too_many_lines)] // the job's phases in order
    fn process(
        &mut self,
        incomplete: bool,
        recognize: Recognize<'_>,
        suggester: &dyn NameSuggester,
        started: DateTime<FixedOffset>,
        clock: Instant,
    ) -> (Document, Dropped) {
        if self.stopping() {
            return self.deferred();
        }
        if let Err(why) = self.check_sides() {
            self.say(&format!("could not publish: {why}"));
            return (NoDocument::Failed(why).into(), Dropped::default());
        }
        if let Err(e) = self.spool.begin_attempt() {
            let why = format!("the manifest cannot count the attempt: {e}");
            self.say(&format!("could not publish: {why}"));
            return (NoDocument::Failed(why).into(), Dropped::default());
        }
        self.attempt_open = true;
        // Each sheet on its page first: everything after reads the pages,
        // the readers with each sheet's show-through removed.
        self.place_sheets();
        if self.stopping() {
            return self.deferred();
        }
        self.clean_unplaced();
        if self.stopping() {
            return self.deferred();
        }
        let checking = Instant::now();
        let checked = self.drop_blank_sides(recognize);
        self.say(&format!(
            "timings: blank check {:.2} s",
            checking.elapsed().as_secs_f64()
        ));
        let Checked {
            blank,
            show_through,
            read,
        } = match checked {
            Ok(checked) => checked,
            Err(why) => {
                self.say(&format!("could not publish: {why}"));
                return (NoDocument::VisionTimeout(why).into(), Dropped::default());
            }
        };
        // A stop asked for during the check: what it found may be partial,
        // so nothing is dropped or recorded; the next start checks again.
        if self.stopping() {
            return self.deferred();
        }
        let dropped = Dropped {
            blank,
            show_through,
        };
        // A dropped side's rendered and cleaned pages are never read again:
        // let them go now rather than hold them to the end of the job.
        self.placed.retain(|index, _| !dropped.contains(*index));
        self.cleaned.retain(|index, _| !dropped.contains(*index));
        if let Err(e) = self
            .spool
            .mark_dropped(&dropped.blank, &dropped.show_through)
        {
            self.warn(format!("the manifest could not be updated: {e}"));
        }
        let list = |sides: &[usize]| {
            sides
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        if !dropped.blank.is_empty() {
            let n = dropped.blank.len();
            self.say(&format!(
                "dropped {n} blank {}: {}",
                plural(n, "side", "sides"),
                list(&dropped.blank)
            ));
        }
        if !dropped.show_through.is_empty() {
            let n = dropped.show_through.len();
            self.say(&format!(
                "dropped {n} {} blank apart from show-through: {}",
                plural(n, "side", "sides"),
                list(&dropped.show_through)
            ));
        }
        let kept: Vec<SideRecord> = self
            .spool
            .completed()
            .filter(|s| !dropped.contains(s.index))
            .cloned()
            .collect();
        if kept.is_empty() {
            self.say("every side was blank; nothing is published");
            return (NoDocument::AllBlank.into(), dropped);
        }
        Tracker::or_off(self.settings.progress).recognising(kept.len());
        // The pipeline's Vision pass takes the pages the blank check read.
        let reuse = |images: &[Vec<u8>]| read.recognize(images, recognize);
        let document = match self.publish(&kept, incomplete, &reuse, suggester, started, clock) {
            Ok(document) => document,
            // A stop asked for during the pipeline: Vision leaves the pages
            // it did not read with an error, which is no failure of the job.
            Err(_) if self.stopping() => {
                self.say("stopping: processing is left for the next start");
                NoDocument::Deferred.into()
            }
            Err(RunError {
                message,
                vision_timeout,
            }) => {
                self.say(&format!("could not publish: {message}"));
                if vision_timeout {
                    NoDocument::VisionTimeout(message).into()
                } else {
                    NoDocument::Failed(message).into()
                }
            }
        };
        (document, dropped)
    }

    /// The bytes the blank check's pixel rule and every reader read for
    /// `side` (Vision in the blank check and in the pipeline, the
    /// show-through check, the page and block readers): its page with the
    /// other face's show-through removed where that was made, else its
    /// rendered page when its sheet was placed, else the side file.
    fn page_bytes(&self, side: &SideRecord) -> io::Result<Vec<u8>> {
        if let Some(placed) = self.placed.get(&side.index) {
            return Ok(placed.placed.read_page().to_vec());
        }
        match self.cleaned.get(&side.index).and_then(|c| c.page.as_ref()) {
            Some(page) => Ok(page.read.clone()),
            None => self.spool.read_side(side),
        }
    }

    /// With `page_geometry` `mac` (as the job's manifest records it; a job
    /// from before the setting is `scanner`): every sheet of the completed
    /// sides placed on its page ([`place::place_sheets`]; the two faces of
    /// a sheet that pairs, [`crate::spool::sheet_pairs`], together, any
    /// other side alone), a few sheets at a time. One line per sheet:
    /// its sides, the page's size class (or `natural`), what it contains,
    /// the angle, the reduction, the padding rows; or why it could not be
    /// placed, and then its sides are processed as scanned (as with
    /// `none`). Never fails the job. Each placed side keeps the digest of
    /// the bytes it was placed from ([`PlacedSide`]). Unless blank sides
    /// are kept (`--blank-threshold 0`), each placed duplex sheet also gets
    /// its joint blank decision from the frames and plan of its placement
    /// ([`Job::joint`]). A stop, checked before each chunk of sheets,
    /// before every side file read and after each chunk is placed, ends the
    /// step at once and leaves the sheets not placed as scanned (the caller
    /// defers the job).
    #[allow(clippy::too_many_lines)] // the placement's steps in order
    fn place_sheets(&mut self) {
        let params = self.spool.manifest().params;
        if params.page_geometry != PageGeometry::Mac {
            return;
        }
        let placing = Instant::now();
        let sides: Vec<SideRecord> = self.spool.completed().cloned().collect();
        let pairs = crate::spool::sheet_pairs(&self.spool.manifest().sides).pairs;
        let mut sheets: Vec<(SideRecord, Option<SideRecord>)> = Vec::new();
        for side in &sides {
            if pairs.iter().any(|&(_, back)| back == side.index) {
                continue;
            }
            let back = pairs
                .iter()
                .find(|&&(front, _)| front == side.index)
                .and_then(|&(_, back)| sides.iter().find(|s| s.index == back));
            sheets.push((side.clone(), back.cloned()));
        }
        let threads = self.settings.workers.min(place::MAX_THREADS);
        let (dpi, target) = (self.settings.dpi, params.paper_size);
        // The joint blank decision of each duplex sheet is made where its
        // frames are decoded and planned, unless blank sides are kept.
        let judge = (self.settings.blank_threshold > 0.0).then(|| self.joint_params());
        // The readers read each duplex sheet with its show-through removed,
        // unless bleed-through is kept.
        let clean = self.settings.bleed_through == bleed::Setting::Remove;
        let stop = self.settings.stop;
        let stopping = move || stop.is_some_and(|s| s.load(Ordering::SeqCst));
        for chunk in sheets.chunks(2 * place::MAX_THREADS) {
            let read = |s: &SideRecord| self.spool.read_side(s);
            // A stop before the chunk or between its reads: no more.
            let Some((frames, unread)) = read_frames(chunk, &read, &stopping) else {
                return;
            };
            let input: Vec<place::Sheet<'_>> = frames
                .iter()
                .map(|(_, ((f, _), b))| place::Sheet {
                    front: f,
                    back: b.as_ref().map(|(b, _)| b.as_slice()),
                })
                .collect();
            let outcomes = place::place_sheets(
                &input,
                dpi,
                target,
                threads,
                self.settings.stop,
                place::Also {
                    judge: judge.as_ref(),
                    clean,
                },
            );
            drop(input);
            // A stop while the chunk was placed: the job is deferred, and
            // nothing of it is kept.
            if self.stopping() {
                return;
            }
            let mut done: Vec<(usize, place::Outcome, Option<SheetDigests>)> = frames
                .into_iter()
                .zip(outcomes)
                .map(|((k, ((_, front), back)), outcome)| {
                    (k, outcome, Some((front, back.map(|(_, d)| d))))
                })
                .chain(
                    unread
                        .into_iter()
                        .map(|(k, why)| (k, place::Outcome::Failed(why), None)),
                )
                .collect();
            done.sort_by_key(|(k, ..)| *k);
            for (k, outcome, digests) in done {
                let (front, back) = &chunk[k];
                let which = match back {
                    Some(back) => format!(
                        "sheet {} (sides {} and {})",
                        front.sheet, front.index, back.index
                    ),
                    None => format!("sheet {} (side {})", front.sheet, front.index),
                };
                match (outcome, digests) {
                    (place::Outcome::Placed(sheet), Some((front_source, back_source))) => {
                        self.say(&format!("page geometry: {which}: {}", sheet.report));
                        if let Some(cleaned) = &sheet.cleaning {
                            self.say(&cleaned_line(&which, cleaned));
                        }
                        let place::PlacedSheet {
                            front: f,
                            back: b,
                            blank,
                            ..
                        } = *sheet;
                        if let (Some(side), Some(judged), Some(back_digest)) =
                            (back, blank, back_source)
                        {
                            self.joint.insert(
                                front.index,
                                (side.index, [front_source, back_digest], judged),
                            );
                        }
                        self.placed.insert(
                            front.index,
                            PlacedSide {
                                placed: f,
                                source: front_source,
                            },
                        );
                        if let (Some(side), Some(placed), Some(source)) = (back, b, back_source) {
                            self.placed
                                .insert(side.index, PlacedSide { placed, source });
                        }
                    }
                    (place::Outcome::Failed(why), _) => self.say(&format!(
                        "page geometry: {which}: could not be placed ({why}); processed as scanned"
                    )),
                    // Not started (a stop), or a sheet that was never read,
                    // which is only ever failed.
                    _ => {}
                }
            }
        }
        self.say(&format!(
            "timings: page geometry {:.2} s",
            placing.elapsed().as_secs_f64()
        ));
    }

    /// The show-through removal of an unplaced sheet (`sides`: front,
    /// back; `digests` of the side files it was made from): its line, and
    /// each changed face's page kept for the readers and the picture.
    fn keep_cleaned(
        &mut self,
        sides: [&SideRecord; 2],
        digests: [reuse::Digest; 2],
        report: &place::Cleaned,
        pages: [Option<place::CleanPage>; 2],
    ) {
        let which = format!(
            "sheet {} (sides {} and {})",
            sides[0].sheet, sides[0].index, sides[1].index
        );
        self.say(&cleaned_line(&which, report));
        // Even an unlifted partner supplied the prediction. Verify both
        // source files at publication, not only the page that changed.
        if pages.iter().any(Option::is_some) {
            for ((side, source), page) in sides.into_iter().zip(digests).zip(pages) {
                self.cleaned
                    .insert(side.index, CleanedSide { page, source });
            }
        }
    }

    /// With `--bleed-through remove` and no blank check
    /// (`--blank-threshold 0`: no joint decision measures the sheets), the
    /// show-through of each duplex sheet not placed (page geometry
    /// `scanner` or `none`, or a placement that failed) is removed for the
    /// readers here ([`place::clean_pair`]), up to
    /// [`place::MAX_THREADS`] sheets at once; with a blank check it is
    /// removed where the joint decision measures the sheet
    /// ([`Job::judge_sheets`]). One line per sheet. Never fails the job: a
    /// sheet whose removal fails is read as scanned. A stop, checked before
    /// each chunk of sheets, ends the step (the caller defers the job).
    fn clean_unplaced(&mut self) {
        if self.settings.bleed_through != bleed::Setting::Remove
            || self.settings.blank_threshold > 0.0
        {
            return;
        }
        let sides: Vec<SideRecord> = self.spool.completed().cloned().collect();
        let completed = |i: usize| sides.iter().find(|s| s.index == i);
        let pairs: Vec<(SideRecord, SideRecord)> =
            crate::spool::sheet_pairs(&self.spool.manifest().sides)
                .pairs
                .into_iter()
                .filter(|(f, b)| !self.placed.contains_key(f) && !self.placed.contains_key(b))
                .filter_map(|(f, b)| Some((completed(f)?.clone(), completed(b)?.clone())))
                .collect();
        let dpi = self.settings.dpi;
        for chunk in pairs.chunks(place::MAX_THREADS) {
            if self.stopping() {
                return;
            }
            let read: Vec<Result<SheetBytes, String>> = chunk
                .iter()
                .map(|(front, back)| {
                    let one = |s: &SideRecord| {
                        self.spool
                            .read_side(s)
                            .map_err(|e| format!("a side could not be read ({})", e.kind()))
                    };
                    Ok((one(front)?, one(back)?))
                })
                .collect();
            let outcomes: Vec<Result<place::CleanedPages, String>> = std::thread::scope(|scope| {
                let jobs: Vec<_> = read
                    .iter()
                    .map(|r| {
                        scope.spawn(move || {
                            let (front, back) = r.as_ref().map_err(Clone::clone)?;
                            place::clean_pair(front, back, dpi)
                        })
                    })
                    .collect();
                jobs.into_iter()
                    .map(|j| {
                        j.join()
                            .unwrap_or_else(|_| Err("the show-through removal panicked".to_owned()))
                    })
                    .collect()
            });
            for (((front, back), bytes), outcome) in chunk.iter().zip(&read).zip(outcomes) {
                let Ok((f, b)) = bytes else {
                    let which = format!(
                        "sheet {} (sides {} and {})",
                        front.sheet, front.index, back.index
                    );
                    self.say(&cleaned_line(&which, &outcome.map(|(r, _)| r)));
                    continue;
                };
                let digests = [reuse::digest(f), reuse::digest(b)];
                let (report, pages) = match outcome {
                    Ok((report, pages)) => (Ok(report), pages),
                    Err(why) => (Err(why), [None, None]),
                };
                self.keep_cleaned([front, back], digests, &report, pages);
            }
        }
    }

    /// The blank rule's settings for this run (`--blank-threshold`).
    fn blank_params(&self) -> blank::Params {
        blank::Params {
            max_dark_fraction: self.settings.blank_threshold,
            ..blank::Params::default()
        }
    }

    /// The joint blank decision's settings for this run.
    fn joint_params(&self) -> sheetblank::Params {
        sheetblank::Params {
            blank: self.blank_params(),
            ..sheetblank::Params::default()
        }
    }

    /// The sides to drop. Each duplex sheet with both faces completed is
    /// judged as one ([`Job::judge_sheets`]) and its faces decided by the
    /// rules of [`joint`]: the joint decision's "blank" is needed, and
    /// every protection of the per-side check below can still keep a face
    /// (the production pixel rule's count beyond what the decision
    /// explains, Vision's words where it is asked, the show-through
    /// check's own-mark guard and partner rule); a face is dropped only
    /// while both side files of its sheet are the bytes judged
    /// ([`Job::bind_joint_drops`]). A failed joint decision keeps both
    /// sides. For single sides and inputs too small for removal: those the pixel rule
    /// calls blank and, except with `--blank-check pixels`, that Vision
    /// finds no text on; with `--blank-check show-through` (and
    /// `--bleed-through remove`) also those that are blank apart from the
    /// other side of the sheet showing through
    /// ([`Job::show_through_drops`]). A side that cannot be judged is
    /// kept. Vision's pages of the kept sides it read go to the pipeline.
    ///
    /// # Errors
    /// The message of a side whose Vision read did not answer in time (its
    /// reader may still be stuck: the job fails, see `vision::watch`).
    #[allow(clippy::too_many_lines)] // the check's steps in order
    fn drop_blank_sides(&mut self, recognize: Recognize<'_>) -> Result<Checked, String> {
        if self.settings.blank_threshold <= 0.0 {
            return Ok(Checked::default());
        }
        Tracker::or_off(self.settings.progress).checking_blanks();
        let params = self.blank_params();
        let all: Vec<SideRecord> = self.spool.completed().cloned().collect();
        // `show-through` (with `--bleed-through remove`) also asks the pixel
        // rule which sides may be blank apart from show-through; `ocr` and
        // `pixels` ask it only for blank candidates.
        let show_through = self.settings.blank_check == BlankCheck::ShowThrough
            && self.settings.bleed_through == bleed::Setting::Remove;
        // The duplex sheets first, each as one; a stop ends the check.
        let Some((joint_sheets, mut verdicts)) = self.judge_sheets(&all, show_through) else {
            return Ok(Checked::default());
        };
        // The pixel rule on every side the sheet pass did not judge, on the
        // page the readers read (as placed, with show-through removed where
        // it was): the sides judged alone, and the faces of the sheets
        // placed with their joint decision, whose count that decision must
        // account for.
        let rest: Vec<SideRecord> = all
            .iter()
            .filter(|s| !verdicts.contains_key(&s.index))
            .cloned()
            .collect();
        let rest_verdicts = judge_sides(
            &|side| self.page_bytes(side).map_err(|e| e.to_string()),
            &rest,
            &params,
            show_through,
            self.settings.workers,
            self.settings.stop,
        );
        verdicts.extend(rest.iter().map(|s| s.index).zip(rest_verdicts));
        // A stop asked for during the check: the job is deferred (the
        // caller sees the flag), nothing is dropped and nothing is warned.
        if self.stopping() {
            return Ok(Checked::default());
        }
        // The sides judged alone, as before the joint decision.
        let decided: Vec<usize> = joint_sheets
            .iter()
            .flat_map(|s| [s.front, s.back])
            .collect();
        let sides: Vec<SideRecord> = all
            .iter()
            .filter(|s| !decided.contains(&s.index))
            .cloned()
            .collect();
        let side_verdicts: Vec<Result<Judgement, String>> = sides
            .iter()
            .map(|s| {
                verdicts
                    .remove(&s.index)
                    .unwrap_or_else(|| Err(judging::STOPPED.to_owned()))
            })
            .collect();
        let (candidates, faint, mut judged_bytes, measured) =
            self.sort_verdicts(&sides, side_verdicts);
        // Each jointly judged face: what the production rule says of its
        // page, and its standing.
        let joint_standing: Vec<joint::Sheet> = joint_sheets
            .iter()
            .map(|s| {
                let faces = s.faces();
                let production = faces.map(|(side, _, face)| {
                    joint::production_of(face, verdicts.get(&side), &params)
                });
                joint::Sheet {
                    front: s.front,
                    back: s.back,
                    blank: faces.map(|(_, _, face)| face.blank),
                    show_through: faces.map(|(_, _, face)| joint::through_removal(face)),
                    production,
                }
            })
            .collect();
        for side in &decided {
            if let Some(Ok((_, Some(digest), _))) = verdicts.get(side) {
                judged_bytes.insert(*side, *digest);
            }
        }
        let (joint_candidates, mut why) = joint::candidates(&joint_standing);
        // As for a side judged alone: a face the joint decision calls blank
        // whose own pixel rule could not run is kept, and warned.
        for s in &joint_standing {
            for (k, side) in [s.front, s.back].into_iter().enumerate() {
                if let joint::Production::Failed(e) = &s.production[k]
                    && s.blank[k]
                {
                    self.warn(format!(
                        "side {side}: the blank check could not run ({e}); the side is kept"
                    ));
                }
            }
        }
        if self.settings.blank_check == BlankCheck::Pixels {
            let (mut joint_blank, mut joint_show) = joint::decide(
                &joint_standing,
                &joint_candidates,
                &|_| joint::Confirm::Clear,
                &mut why,
            );
            let none = HashMap::new();
            self.bind_joint_drops(
                &all,
                &joint_sheets,
                &none,
                (&mut joint_blank, &mut joint_show),
                &mut why,
            );
            let lines = joint_lines(&joint_sheets, &joint_standing, &why, &HashMap::new());
            let mut blank = candidates.clone();
            blank.extend(joint_blank);
            blank.sort_unstable();
            self.say_decided(
                &all,
                &params,
                &Decided {
                    pixels_only: true,
                    show_through: false,
                    measured: &measured,
                    candidates: &candidates,
                    faint: &[],
                    partners: &HashMap::new(),
                    pages: &none,
                    blank: &candidates,
                    checks: &HashMap::new(),
                    dropped: &[],
                    joint: &lines,
                },
            );
            return Ok(Checked {
                blank,
                show_through: joint_show,
                ..Checked::default()
            });
        }
        // The sheets, and the sides that may be blank apart from
        // show-through (a candidate or a faint side with a partner). Without
        // the show-through rule nothing is paired, and every side is judged
        // as under `ocr`.
        let sheets = if show_through {
            crate::spool::sheet_pairs(&self.spool.manifest().sides).pairs
        } else {
            Vec::new()
        };
        let partner = |index: usize| {
            sheets.iter().find_map(|&(front, back)| {
                (front == index)
                    .then_some(back)
                    .or_else(|| (back == index).then_some(front))
            })
        };
        let judged: Vec<usize> = candidates
            .iter()
            .chain(&faint)
            .copied()
            .filter(|&i| partner(i).is_some())
            .collect();
        // Vision reads the candidates, the faint sides to judge and their
        // partners: the partners are read here for the bleed-through rule,
        // and the pipeline takes the pages of the kept ones.
        // The jointly judged faces left to Vision are read as blank
        // candidates are, and with the show-through rule their other faces
        // too, for the show-through check of a face Vision finds words on
        // (a kept face's page goes to the pipeline either way).
        let joint_partner = |index: usize| {
            joint_sheets.iter().find_map(|s| {
                (s.front == index)
                    .then_some(s.back)
                    .or_else(|| (s.back == index).then_some(s.front))
            })
        };
        let mut wanted: Vec<usize> = candidates
            .iter()
            .chain(&judged)
            .chain(&joint_candidates)
            .copied()
            .chain(judged.iter().filter_map(|&i| partner(i)))
            .chain(
                joint_candidates
                    .iter()
                    .filter(|_| show_through)
                    .filter_map(|&i| joint_partner(i)),
            )
            .collect();
        wanted.sort_unstable();
        wanted.dedup();
        let confirming: Vec<usize> = candidates
            .iter()
            .chain(&joint_candidates)
            .copied()
            .collect();
        let pages = self.read_with_vision(&all, &wanted, &confirming, &judged, recognize)?;
        let mut blank: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|i| pages.get(i).is_some_and(|(_, page)| page.lines.is_empty()))
            .collect();
        // A stop asked for while Vision read: the job is deferred (the
        // caller sees the flag), nothing more is judged.
        let joint_checks = if show_through && !self.stopping() {
            let found = Found {
                judged: &joint_candidates,
                pages: &pages,
                judged_bytes: &judged_bytes,
                blank: &[],
            };
            self.joint_checks(&all, &joint_sheets, &found, &params)
        } else {
            HashMap::new()
        };
        let confirm = |side: usize| -> joint::Confirm {
            let veto = |why: &str| joint::Confirm::Veto(why.to_owned());
            match pages.get(&side) {
                None => veto("kept: vetoed by Vision (it could not be read)"),
                Some((_, page)) if page.lines.is_empty() => joint::Confirm::Clear,
                Some(_) if !show_through => veto("kept: vetoed by Vision (words found)"),
                Some(_) => {
                    let other = joint_partner(side).and_then(|p| joint_checks.get(&p));
                    match (joint_checks.get(&side), other) {
                        (Some(check), Some(other)) => {
                            joint::confirm_by_check(&check.check, &other.check)
                        }
                        _ => veto("kept: vetoed by the show-through check (not judged)"),
                    }
                }
            }
        };
        let (mut joint_blank, mut joint_show) =
            joint::decide(&joint_standing, &joint_candidates, &confirm, &mut why);
        let (mut dropped, checks) = if show_through && !self.stopping() && !judged.is_empty() {
            let found = Found {
                judged: &judged,
                pages: &pages,
                judged_bytes: &judged_bytes,
                blank: &blank,
            };
            self.show_through_drops(&sides, &sheets, &found, &params)
        } else {
            (Vec::new(), HashMap::new())
        };
        self.bind_joint_drops(
            &all,
            &joint_sheets,
            &pages,
            (&mut joint_blank, &mut joint_show),
            &mut why,
        );
        let lines = joint_lines(&joint_sheets, &joint_standing, &why, &joint_checks);
        // One line per side, unless a stop came: what it found may be
        // partial, and the next start checks again.
        if !self.stopping() {
            let partners: HashMap<usize, usize> = sides
                .iter()
                .filter_map(|s| Some((s.index, partner(s.index)?)))
                .collect();
            self.say_decided(
                &all,
                &params,
                &Decided {
                    pixels_only: false,
                    show_through,
                    measured: &measured,
                    candidates: &candidates,
                    faint: &faint,
                    partners: &partners,
                    pages: &pages,
                    blank: &blank,
                    checks: &checks,
                    dropped: &dropped,
                    joint: &lines,
                },
            );
        }
        blank.extend(joint_blank);
        blank.sort_unstable();
        dropped.extend(joint_show);
        dropped.sort_unstable();
        let read = pages
            .into_iter()
            .filter(|(i, _)| !blank.contains(i) && !dropped.contains(i))
            .map(|(_, read)| read)
            .collect();
        Ok(Checked {
            blank,
            show_through: dropped,
            read,
        })
    }

    /// The joint blank decision of every duplex sheet of `sides` (its two
    /// faces paired by [`crate::spool::sheet_pairs`], both completed). A
    /// sheet placed on its page brings the decision made from its frames
    /// and plan ([`Job::place_sheets`]); a sheet not placed (page geometry
    /// `scanner` or `none`, or a placement that failed) is judged here from
    /// its side files as scanned, without a plan ([`joint::judge_pairs`]:
    /// a sheet at a time within the blank check's memory admission, each
    /// frame decoded once, the sides' own pixel rule taken from the same
    /// decodes). Each decision is bound to the SHA-256 of the two side files
    /// it judged. One line per sheet: the decision's attribution and time,
    /// or why it could not be made and both faces are kept. Returns the
    /// sheets decided, and the sides' own verdicts
    /// made here (by index); `None` when a stop was asked for (checked
    /// before every sheet is read and after the sheets are judged).
    fn judge_sheets(&mut self, sides: &[SideRecord], show_through: bool) -> Option<SheetsJudged> {
        let completed = |i: usize| sides.iter().find(|s| s.index == i);
        let pairs: Vec<(SideRecord, SideRecord)> =
            crate::spool::sheet_pairs(&self.spool.manifest().sides)
                .pairs
                .into_iter()
                .filter_map(|(f, b)| Some((completed(f)?.clone(), completed(b)?.clone())))
                .collect();
        let mut judged: Vec<(usize, usize, BoundVerdict)> = Vec::new();
        let mut unplaced: Vec<(SideRecord, SideRecord)> = Vec::new();
        for (front, back) in pairs {
            match self.joint.remove(&front.index) {
                Some((b, digests, verdict)) if b == back.index => {
                    judged.push((front.index, b, verdict.map(|v| (digests, v))));
                }
                // Read as scanned: judged here.
                _ if !self.placed.contains_key(&front.index)
                    && !self.placed.contains_key(&back.index) =>
                {
                    unplaced.push((front, back));
                }
                // Placed with no decision (none is asked for without a
                // blank check): each side alone.
                _ => {}
            }
        }
        let mut early: HashMap<usize, Result<Judgement, String>> = HashMap::new();
        let params = self.joint_params();
        let read = |s: &SideRecord| self.spool.read_side(s);
        let clean = self.settings.bleed_through == bleed::Setting::Remove;
        let outcomes = joint::judge_pairs(
            &unplaced,
            &read,
            self.settings.dpi,
            &params,
            show_through,
            clean,
            self.settings.workers,
            self.settings.stop,
        );
        if self.stopping() {
            return None;
        }
        for ((front, back), outcome) in unplaced.iter().zip(outcomes) {
            match outcome {
                Ok(joint::PairJudged {
                    sides: [f, b],
                    digests,
                    verdict,
                    cleaned,
                }) => {
                    early.insert(front.index, f);
                    early.insert(back.index, b);
                    if let Some((report, pages)) = cleaned {
                        self.keep_cleaned([front, back], digests, &report, pages);
                    }
                    if let Some(verdict) = verdict {
                        judged.push((front.index, back.index, verdict.map(|v| (digests, v))));
                    }
                }
                Err(why) => judged.push((front.index, back.index, Err(why))),
            }
        }
        judged.sort_by_key(|&(front, ..)| front);
        let mut decided = Vec::with_capacity(judged.len());
        for (front, back, verdict) in judged {
            match verdict {
                Ok((digests, verdict)) => {
                    self.say(&format!(
                        "blank check: sides {front} and {back}: joint decision ({} {}), {:.0} ms",
                        verdict.folds,
                        plural(verdict.folds, "fold", "folds"),
                        verdict.millis
                    ));
                    decided.push(JointSheet {
                        front,
                        back,
                        digests,
                        verdict,
                    });
                }
                Err(why) => {
                    self.say(&format!(
                        "blank check: sides {front} and {back}: the joint decision could not be \
                         made ({why}); both sides are kept"
                    ));
                    // Neither a plain blank candidate nor a faint page
                    // may enter the single-side path on a sheet failure.
                    for side in [front, back] {
                        early.insert(side, Err(why.clone()));
                    }
                }
            }
        }
        Some((decided, early))
    }

    /// The show-through check ([`Job::check_sheet`]) of each jointly judged
    /// sheet (`sheets`) with a face of `found.judged` (the faces left to
    /// Vision) that Vision found text on: each face's check by index (both
    /// faces of such a sheet). A stop asked for before a sheet checks no
    /// more.
    fn joint_checks(
        &mut self,
        sides: &[SideRecord],
        sheets: &[JointSheet],
        found: &Found<'_>,
        params: &blank::Params,
    ) -> HashMap<usize, show_through::SideCheck> {
        let mut out = HashMap::new();
        for s in sheets {
            let wanted: Vec<usize> = [s.front, s.back]
                .into_iter()
                .filter(|i| {
                    found.judged.contains(i)
                        && found
                            .pages
                            .get(i)
                            .is_some_and(|(_, page)| !page.lines.is_empty())
                })
                .collect();
            if wanted.is_empty() {
                continue;
            }
            if self.stopping() {
                break;
            }
            let checks = self.check_sheet(sides, [s.front, s.back], &wanted, found, params);
            out.extend([s.front, s.back].into_iter().zip(checks));
        }
        out
    }

    /// The joint drops (`drops`: as blank, as blank apart from
    /// show-through) bound to the bytes they were decided on, just before
    /// they are committed: for each sheet of `sheets` with a face to drop,
    /// both its side files (of `sides`) are read again and must be the
    /// bytes its decision judged, a placed face's must be the bytes it was
    /// placed from, and a page Vision read of either face (`pages`) must be
    /// the page now; otherwise neither face of the sheet is dropped (warned,
    /// and the reason set in `why`). The pipeline then meets the changed
    /// file as it meets any other ([`Job::kept_pages`]).
    fn bind_joint_drops(
        &mut self,
        sides: &[SideRecord],
        sheets: &[JointSheet],
        pages: &HashMap<usize, (reuse::Digest, vision::Page)>,
        drops: (&mut Vec<usize>, &mut Vec<usize>),
        why: &mut HashMap<usize, String>,
    ) {
        let (blank, show) = drops;
        for s in sheets {
            let faces = [s.front, s.back];
            let dropping = |i: &usize| blank.contains(i) || show.contains(i);
            if !faces.iter().any(dropping) {
                continue;
            }
            let same = faces.into_iter().zip(s.digests).all(|(index, judged)| {
                let Some(side) = sides.iter().find(|r| r.index == index) else {
                    return false;
                };
                let Ok(bytes) = self.spool.read_side(side) else {
                    return false;
                };
                let now = reuse::digest(&bytes);
                // The page the readers read, made from these very bytes.
                let page = match (self.placed.get(&index), self.cleaned.get(&index)) {
                    (Some(placed), _) if placed.source == now => {
                        reuse::digest(placed.placed.read_page())
                    }
                    (None, Some(cleaned)) if cleaned.source == now => cleaned
                        .page
                        .as_ref()
                        .map_or(now, |p| reuse::digest(&p.read)),
                    (None, None) => now,
                    _ => return false,
                };
                now == judged && pages.get(&index).is_none_or(|(read, _)| *read == page)
            });
            if same {
                continue;
            }
            for index in faces {
                if dropping(&index) {
                    why.insert(
                        index,
                        "kept: a side file of its sheet changed since it was judged".to_owned(),
                    );
                }
            }
            blank.retain(|i| !faces.contains(i));
            show.retain(|i| !faces.contains(i));
            self.warn(format!(
                "sides {} and {}: a side file changed since the joint blank decision judged it; \
                 neither side is dropped",
                s.front, s.back
            ));
        }
    }

    /// One line per side of `sides` on stderr: what the blank check found
    /// and decided ([`Decided::line`]).
    fn say_decided(&mut self, sides: &[SideRecord], params: &blank::Params, decided: &Decided<'_>) {
        for side in sides {
            self.say(&decided.line(side.index, params));
        }
    }

    /// The pixel rule's `verdicts` on `sides` (one each, in order) sorted:
    /// the blank candidates and the faint sides, by index, the digests
    /// of the bytes judged (the show-through rule), which the show-through
    /// check binds its verdict to, and what it measured on each side it
    /// judged. A side that could not be judged is said and kept.
    fn sort_verdicts(
        &mut self,
        sides: &[SideRecord],
        verdicts: Vec<Result<Judgement, String>>,
    ) -> Sorted {
        let mut candidates = Vec::new();
        let mut faint = Vec::new();
        let mut judged_bytes: HashMap<usize, reuse::Digest> = HashMap::new();
        let mut measured: HashMap<usize, Measured> = HashMap::new();
        for (side, judged) in sides.iter().zip(verdicts) {
            match judged {
                Ok((pixels, digest, found)) => {
                    if let Some(digest) = digest {
                        judged_bytes.insert(side.index, digest);
                    }
                    measured.insert(side.index, found);
                    match pixels {
                        Pixels::Blank => candidates.push(side.index),
                        Pixels::Faint => faint.push(side.index),
                        Pixels::Ink => {}
                    }
                }
                Err(why) => self.warn(format!(
                    "side {}: the blank check could not run ({why}); the side is kept",
                    side.index
                )),
            }
        }
        (candidates, faint, judged_bytes, measured)
    }

    /// Vision's page of each side of `wanted` (by index, in batches of
    /// [`CONFIRM_BATCH`]), with the digest of the bytes it read, for the
    /// sides it read; a side it could not read is left out, and said if it
    /// is one of `candidates` (blank candidates) or `faint` (sides to judge
    /// for show-through). A stop asked for between batches reads no more.
    ///
    /// # Errors
    /// The message of a side whose Vision read did not answer in time.
    fn read_with_vision(
        &mut self,
        sides: &[SideRecord],
        wanted: &[usize],
        candidates: &[usize],
        faint: &[usize],
        recognize: Recognize<'_>,
    ) -> Result<HashMap<usize, (reuse::Digest, vision::Page)>, String> {
        let mut pages = HashMap::new();
        for batch in wanted.chunks(CONFIRM_BATCH) {
            // A stop asked for while Vision read the last batch: the job is
            // deferred (the caller sees the flag), nothing more is read.
            if self.stopping() {
                break;
            }
            let mut images = Vec::with_capacity(batch.len());
            let mut readable = Vec::with_capacity(batch.len());
            for side in batch
                .iter()
                .filter_map(|&i| sides.iter().find(|s| s.index == i))
            {
                match self.page_bytes(side) {
                    Ok(bytes) => {
                        images.push(bytes);
                        readable.push(side.index);
                    }
                    Err(e) if candidates.contains(&side.index) || faint.contains(&side.index) => {
                        self.warn(format!("side {}: {e}; the side is kept", side.index));
                    }
                    // A partner only: the pipeline reads it again.
                    Err(_) => {}
                }
            }
            if images.is_empty() {
                continue;
            }
            let read = recognize(&images);
            // A stop asked for while Vision read: the caller sees the flag
            // and uses none of it (a stopped read leaves pages unread).
            if self.stopping() {
                break;
            }
            // One answer per side, or none of them is used: which answer is
            // whose cannot be told. A reported timeout still ends the job.
            if read.len() != images.len() {
                if let Some(e) = read
                    .iter()
                    .filter_map(|r| r.as_ref().err())
                    .find(|e| e.is_timeout())
                {
                    let batch: Vec<String> = readable.iter().map(ToString::to_string).collect();
                    return Err(format!(
                        "one of sides {}: {}",
                        batch.join(", "),
                        e.clone().as_read(crate::vision::ReadKind::BlankCheck)
                    ));
                }
                self.warn(format!(
                    "Vision answered {} times for {} sides; {} kept",
                    read.len(),
                    images.len(),
                    plural(images.len(), "the side is", "the sides are")
                ));
                continue;
            }
            for ((index, bytes), page) in readable.into_iter().zip(&images).zip(read) {
                match page {
                    Ok(page) => {
                        pages.insert(index, (reuse::digest(bytes), page));
                    }
                    Err(e) if e.is_timeout() => {
                        return Err(format!(
                            "side {index}: {}",
                            e.as_read(crate::vision::ReadKind::BlankCheck)
                        ));
                    }
                    Err(_) if candidates.contains(&index) => self.warn(format!(
                        "side {index}: Vision could not confirm the blank side; the side is kept"
                    )),
                    Err(_) if faint.contains(&index) => self.warn(format!(
                        "side {index}: Vision could not read the side for the show-through \
                         check; the side is kept"
                    )),
                    Err(_) => {}
                }
            }
        }
        Ok(pages)
    }

    /// The sides of `found.judged` (by index; each has a partner in
    /// `sheets`) that are blank apart from show-through
    /// ([`show_through`]): each sheet that holds one is cleared as the
    /// pipeline clears it and the side judged; [`show_through::drops`] keeps
    /// a sheet whole. A side that cannot be judged is kept; a stop asked for
    /// before a sheet or during the check judges no more and drops nothing.
    /// The counts and kinds of what was found go to stderr. Returns the
    /// sides to drop, and each judged side's check with its counts.
    fn show_through_drops(
        &mut self,
        sides: &[SideRecord],
        sheets: &[(usize, usize)],
        found_so_far: &Found<'_>,
        params: &blank::Params,
    ) -> (Vec<usize>, HashMap<usize, show_through::SideCheck>) {
        let Found { judged, blank, .. } = *found_so_far;
        let mut found: Vec<show_through::Judged> = Vec::new();
        let mut counted: HashMap<usize, show_through::SideCheck> = HashMap::new();
        for &(front, back) in sheets {
            let wanted: Vec<usize> = [front, back]
                .into_iter()
                .filter(|i| judged.contains(i) && !blank.contains(i))
                .collect();
            if wanted.is_empty() {
                continue;
            }
            if self.stopping() {
                return (Vec::new(), HashMap::new());
            }
            let checks = self.check_sheet(sides, [front, back], &wanted, found_so_far, params);
            for (k, (side, checked)) in [front, back].into_iter().zip(checks).enumerate() {
                if wanted.contains(&side) {
                    found.push(show_through::Judged {
                        side,
                        partner: [front, back][1 - k],
                        check: checked.check.clone(),
                    });
                    counted.insert(side, checked);
                }
            }
        }
        // A stop asked for during the check: nothing is dropped.
        if self.stopping() {
            return (Vec::new(), HashMap::new());
        }
        let dropped = show_through::drops(&found, blank);
        let mut kinds: Vec<(&str, usize)> = Vec::new();
        for j in found.iter().filter(|j| !dropped.contains(&j.side)) {
            let why = j
                .check
                .kept_because()
                .unwrap_or("its other side is clean too or dropped");
            match kinds.iter_mut().find(|(k, _)| *k == why) {
                Some((_, n)) => *n += 1,
                None => kinds.push((why, 1)),
            }
        }
        let kept: Vec<String> = kinds.iter().map(|(why, n)| format!("{n} {why}")).collect();
        self.say(&format!(
            "show-through check: {} {} judged, {} dropped{}",
            found.len(),
            plural(found.len(), "side", "sides"),
            dropped.len(),
            if kept.is_empty() {
                String::new()
            } else {
                format!(", kept: {}", kept.join("; "))
            }
        ));
        (dropped, counted)
    }

    /// The checks of a sheet's two sides (`sheet`: front, back, by index),
    /// of which those in `wanted` are wanted ([`show_through::check_sheet`]);
    /// a side without words is [`show_through::Check::NoWords`] and a sheet
    /// that cannot be read, whose two pages Vision did not both read, or
    /// whose side files are no longer the bytes Vision read and the pixel
    /// rule judged (`found`'s digests) is not judged.
    fn check_sheet(
        &mut self,
        sides: &[SideRecord],
        sheet: [usize; 2],
        wanted: &[usize],
        found: &Found<'_>,
        params: &blank::Params,
    ) -> [show_through::SideCheck; 2] {
        let not_judged = |why: &str| {
            sheet.map(|_| {
                show_through::SideCheck::without_counts(show_through::Check::NotJudged(
                    why.to_owned(),
                ))
            })
        };
        let [Some((front_read, front)), Some((back_read, back))] =
            sheet.map(|i| found.pages.get(&i))
        else {
            return not_judged("Vision did not read both sides");
        };
        let words = |page: &vision::Page| page.lines.iter().map(|l| l.words.len()).sum::<usize>();
        let worded = [front, back].map(|page| words(page) > 0);
        if !sheet
            .iter()
            .zip(worded)
            .any(|(i, worded)| worded && wanted.contains(i))
        {
            return sheet
                .map(|_| show_through::SideCheck::without_counts(show_through::Check::NoWords));
        }
        // Each side's page as the readers read it (the bytes the pixel rule
        // judged too).
        let mut files = Vec::with_capacity(2);
        for index in sheet {
            let read = sides
                .iter()
                .find(|s| s.index == index)
                .ok_or_else(|| "no such side".to_owned())
                .and_then(|side| self.page_bytes(side).map_err(|e| e.to_string()));
            match read {
                Ok(bytes) => files.push(bytes),
                Err(_) => return not_judged("a side could not be read"),
            }
        }
        // The verdict is of the bytes Vision read and the pixel rule
        // judged, or of nothing.
        let read_as = [front_read, back_read];
        let same = files
            .iter()
            .zip(sheet)
            .zip(read_as)
            .all(|((bytes, index), read)| {
                let digest = reuse::digest(bytes);
                digest == *read
                    && found
                        .judged_bytes
                        .get(&index)
                        .is_none_or(|judged| *judged == digest)
            });
        if !same {
            return not_judged("a side changed since it was read");
        }
        // A side without words is `NoWords` here too (nothing of it is
        // judged).
        show_through::check_sheet(
            [&files[0], &files[1]],
            [front, back],
            self.settings.dpi,
            params,
        )
    }

    /// The pairing of the kept sides (`kept`, in run order) for the
    /// bleed-through step, from every side record of the job
    /// ([`crate::spool::sheet_pairs`]), with `--bleed-through remove`; the
    /// sheets that could not be told are counted on stderr.
    fn pairing(&mut self, kept: &[SideRecord]) -> Option<bleed::Pairing> {
        if self.settings.bleed_through != bleed::Setting::Remove {
            return None;
        }
        let sheets = crate::spool::sheet_pairs(&self.spool.manifest().sides);
        let position = |index: usize| kept.iter().position(|s| s.index == index);
        let pairs: Vec<(usize, usize)> = sheets
            .pairs
            .iter()
            .filter_map(|&(front, back)| Some((position(front)?, position(back)?)))
            .collect();
        if !sheets.abstained.is_empty() {
            let mut kinds: Vec<&str> = sheets.abstained.iter().map(|&(_, why)| why).collect();
            kinds.sort_unstable();
            kinds.dedup();
            let n = sheets.abstained.len();
            self.say(&format!(
                "bleed-through: {n} {} not checked ({})",
                plural(n, "sheet", "sheets"),
                kinds.join("; ")
            ));
        }
        Some(bleed::Pairing::of_pairs(kept.len(), &pairs))
    }

    /// Publish the staged PDF under `dest` or the next free name, recording
    /// the intent (name, hash, length) in the manifest before the name
    /// becomes visible. Returns the name and whether its folder entry is
    /// durable.
    fn make_visible(
        &mut self,
        mut staged: Staging,
        name: &RecordedName,
        started: DateTime<FixedOffset>,
        incomplete: bool,
    ) -> Result<(std::path::PathBuf, bool), String> {
        let out_dir = self.settings.out_dir;
        let dest = out_dir.join(file_name(name, started, incomplete, 0));
        let (sha256, bytes) = staged.digest().map_err(|e| {
            format!(
                "{}: cannot read the staged document back: {e}",
                self.shown(&dest)
            )
        })?;
        let spool = &mut self.spool;
        let model_named = !self.hidden.is_empty();
        // The first name tried and the last: a message names one of them
        // (the published path, or the name an error is about).
        let mut first = None;
        let mut last = None;
        // The name for each try: a model's name gives up source characters,
        // then title characters, to make room for its number.
        let published = staged.publish_candidates_with(
            &mut |n| {
                let file = file_name(name, started, incomplete, n);
                if model_named {
                    if first.is_none() {
                        first = Some(file.clone());
                    } else {
                        last = Some(file.clone());
                    }
                }
                out_dir.join(file)
            },
            &mut |candidate| {
                spool
                    .set_intent(PublishIntent {
                        path: candidate.to_path_buf(),
                        sha256,
                        bytes,
                    })
                    .map_err(io::Error::other)
            },
        );
        self.hidden.extend(first.into_iter().chain(last));
        match published {
            Ok(path) => Ok((path, true)),
            Err(PublishError::NotDurable { path, source }) => {
                self.warn(format!(
                    "{}: its folder could not be flushed to disk ({source}); the spool is kept \
                     and the next start finishes it without publishing again",
                    self.shown(&path)
                ));
                Ok((path, false))
            }
            Err(e) => Err(self.scrub(&e.to_string())),
        }
    }

    /// Choose the document's name ([`Job::document_name`]), record it in the
    /// manifest if it is not there yet, and return it with the PDF's title.
    /// A name a model wrote (now or in the run that recorded it) is kept out
    /// of every message this job prints (see [`Job::scrub`]). `images` are
    /// the kept pages' bytes, each as it reads upright.
    fn record_name(
        &mut self,
        pages: &[PreparedPage],
        images: &[Vec<u8>],
        suggester: &dyn NameSuggester,
        started: DateTime<FixedOffset>,
        incomplete: bool,
    ) -> Result<Option<(RecordedName, String)>, String> {
        let naming = Instant::now();
        let first_image = images.first().map(Vec::as_slice);
        let recorded = self.document_name(pages, first_image, suggester, incomplete);
        self.say(&format!(
            "timings: naming {:.2} s",
            naming.elapsed().as_secs_f64()
        ));
        let Some(recorded) = recorded else {
            return Ok(None);
        };
        let title = title_of(&recorded);
        if recorded.source == NameSource::Model {
            self.hidden = vec![base_name(&recorded, started, &suffix(incomplete, 0))];
        }
        if self.spool.manifest().name.as_ref() != Some(&recorded) {
            self.spool
                .set_name(recorded.clone())
                .map_err(|e| format!("the manifest cannot record the name: {e}"))?;
        }
        Ok(Some((recorded, title)))
    }

    /// Set the file's attribute and times ([`crate::filemeta`]) on the staged
    /// file, so that it appears complete under its name. A failure is said
    /// once (no path, no text) and does not stop the publish.
    fn set_file_metadata(&mut self, staged: &Staging, scan_time: DateTime<FixedOffset>) {
        let scanner = self.spool.manifest().scanner.clone();
        if let Some(why) = filemeta::apply(
            staged.file_ref(),
            &FileMeta {
                scan_time,
                scanner: scanner.as_deref(),
            },
        ) {
            self.warn(format!("the file's metadata could not be set ({why})"));
        }
    }

    /// The document's name as chosen, and where it came from
    /// ([`RecordedName`]: the text, the document's source and where the name
    /// came from; the file name
    /// follows from them and the scan time, see [`file_name`]). In order:
    ///
    /// 1. the name the job recorded in its manifest
    ///    ([`Spool::set_name`], written before anything was staged), used
    ///    exactly: no model is called again;
    /// 2. `--name`, if given: no model is called;
    /// 3. with a name model, its title and source as the description; the
    ///    log line says `name: model (<counts>)`: how much text was sent,
    ///    whether a source was found and whether the file name (of an
    ///    `incomplete` document or not, before any number) keeps it whole,
    ///    shortened or not at all, the characters of source and title before
    ///    and after, and how a shortening call ended if one was made
    ///    ([`crate::namegen::Sent::outcome`]); or `name: default (<category>;
    ///    <counts>)` when the model gave nothing usable
    ///    ([`NameModel::explain`]: the category, a rejected title's rule, and
    ///    how many pages, characters and tokens were sent). Never text;
    /// 4. the suggester's description, if it has one, else no description
    ///    (`YYYY-MM-DD Scan`).
    ///
    /// With `--name-input image+text` (the default) and Apple's model
    /// ([`NameModel::wants_image`]), `first_image` (the first kept page's
    /// bytes as it reads upright) is written to the job's spool for the
    /// model ([`crate::spool::Spool::write_name_image`]) and deleted when
    /// naming ends; if it cannot be written the requests go with the text
    /// alone and the log line says so (`picture: not used (no picture)`).
    ///
    /// `None`: the stop flag was raised while the model was asked, and no
    /// name is chosen (start-up recovery gives the document the default
    /// name).
    fn document_name(
        &mut self,
        pages: &[PreparedPage],
        first_image: Option<&[u8]>,
        suggester: &dyn NameSuggester,
        incomplete: bool,
    ) -> Option<RecordedName> {
        let settings = self.settings;
        if let Some(recorded) = self.spool.manifest().name.clone() {
            self.say("name: recorded");
            return Some(recorded);
        }
        if let Some(explicit) = settings.name {
            return Some(RecordedName {
                base: explicit.to_owned(),
                source: NameSource::Explicit,
                document_source: None,
            });
        }
        if let Some(model) = settings.name_model {
            // The page's picture, only when a request is to carry it.
            let picture = first_image
                .filter(|_| model.wants_image())
                .and_then(|bytes| match self.spool.write_name_image(bytes) {
                    Ok(picture) => Some(picture),
                    Err(e) => {
                        self.warn(format!(
                            "the page's picture for the name model could not be written ({}); \
                             it is named from the text alone",
                            e.kind()
                        ));
                        None
                    }
                });
            Tracker::or_off(settings.progress).choosing_filename();
            // The title's room is the description's in this document's file
            // name: smaller for an incomplete one.
            let outcome = model.suggest_with_image(
                &page_texts(pages),
                picture.as_ref().map(NameImage::path),
                settings.stop,
                description_room(incomplete),
            );
            drop(picture);
            match outcome {
                Ok(named) => {
                    let recorded = RecordedName {
                        base: named.title,
                        source: NameSource::Model,
                        document_source: named.source,
                    };
                    // Counts only: how much text the model was given and
                    // what became of its source and title.
                    match model.sent() {
                        Some(sent) => {
                            let fitted = fit_for(&recorded, &suffix(incomplete, 0));
                            self.say(&format!("name: model ({sent}; {})", sent.outcome(&fitted)));
                        }
                        None => self.say("name: model"),
                    }
                    return Some(recorded);
                }
                // Stopped while the model was asked: nothing is recorded.
                Err(NameFailure::Stopped) => return None,
                Err(why) => self.say(&format!("name: default ({})", model.explain(why))),
            }
        }
        // A suggester describes from the page's text: document text, like a
        // model's title.
        Some(
            match suggested_description(suggester, &|| first_page_text(pages)) {
                Some(description) => RecordedName {
                    base: description,
                    source: NameSource::Model,
                    document_source: None,
                },
                None => RecordedName {
                    base: PLAIN.to_owned(),
                    source: NameSource::Default,
                    document_source: None,
                },
            },
        )
    }

    /// The pages of the `kept` sides for the pipeline and the PDF's
    /// pictures: cleaned (show-through removed), else as placed (handed
    /// over, not copied), else as scanned; and for a placed page that was
    /// not cleaned the scanner's JPEG and where it goes, and for a cleaned
    /// page its picture over the whole page ([`place::CleanPage::picture`]:
    /// the scanner's JPEG still shows the show-through) (empty when there is
    /// none of either). A placed or cleaned side's file must still be the
    /// bytes its page was made from.
    ///
    /// # Errors
    /// Which side could not be read, and why; or which placed side's file
    /// changed since it was placed (the job fails and the spool is kept, as
    /// for a side file whose length changed).
    fn kept_pages(&mut self, kept: &[SideRecord]) -> Result<KeptPages, String> {
        let mut images = Vec::with_capacity(kept.len());
        let mut originals: Vec<Option<Original>> = Vec::with_capacity(kept.len());
        for side in kept {
            let read = |e: io::Error| format!("side {}: {e}", side.index);
            let scanned = self.spool.read_side(side).map_err(read)?;
            let changed = |how: &str| {
                format!(
                    "side {}: the side file is not the one its page was {how} from \
                     (it changed since it was read)",
                    side.index
                )
            };
            if let Some(PlacedSide { placed, source }) = self.placed.remove(&side.index) {
                if reuse::digest(&scanned) != source {
                    return Err(changed("placed"));
                }
                if let Some(cleaned) = placed.cleaned {
                    originals.push(Original::page_picture(cleaned.picture));
                    images.push(cleaned.read);
                } else {
                    originals.push(Some(Original {
                        jpeg: scanned,
                        placement: placed.placement,
                    }));
                    images.push(placed.page);
                }
            } else if let Some(CleanedSide { page, source }) = self.cleaned.remove(&side.index) {
                if reuse::digest(&scanned) != source {
                    return Err(changed("made"));
                }
                if let Some(page) = page {
                    originals.push(Original::page_picture(page.picture));
                    images.push(page.read);
                } else {
                    originals.push(None);
                    images.push(scanned);
                }
            } else {
                originals.push(None);
                images.push(scanned);
            }
        }
        if originals.iter().all(Option::is_none) {
            originals.clear();
        }
        Ok((images, originals))
    }

    /// Run the page pipeline on the kept sides and publish the PDF.
    fn publish(
        &mut self,
        kept: &[SideRecord],
        incomplete: bool,
        recognize: Recognize<'_>,
        suggester: &dyn NameSuggester,
        started: DateTime<FixedOffset>,
        clock: Instant,
    ) -> Result<Document, RunError> {
        let (mut images, originals) = self.kept_pages(kept)?;
        let settings = self.settings;
        let bleed_through = self.pairing(kept);
        let pages = prepare_pages(
            &mut images,
            recognize,
            &PageSettings {
                readers: settings.readers,
                tiebreaks: settings.tiebreaks,
                tiebreak_context: settings.tiebreak_context,
                tiebreak_omissions: settings.tiebreak_omissions,
                workers: settings.workers,
                dpi: settings.dpi,
                keep_readings: false,
                show_text: settings.show_text,
                stop: settings.stop,
                orientation: settings.orientation,
                recover_missed: settings.recover_missed,
                bleed_through,
            },
            self.err,
        )?;
        for (side, page) in kept.iter().zip(&pages) {
            let line = if settings.show_text {
                format!("side {}: {}", side.index, page.summary.with_text())
            } else {
                format!("side {}: {}", side.index, page.summary)
            };
            self.say(&line);
        }
        if self.stopping() {
            self.say("stopping: processing is left for the next start");
            return Ok(NoDocument::Deferred.into());
        }

        // The name is chosen after OCR and correction, and recorded in the
        // manifest before anything is staged or the publish intent is
        // recorded: a recovered job publishes under exactly this name.
        let named = self.record_name(&pages, &images, suggester, started, incomplete)?;
        // Naming can take a while (a model call): a stop that arrived during
        // it is honoured before anything is staged (the Apple model's request
        // is abandoned at once, and then no name is recorded).
        let Some((name, title)) = named.filter(|_| !self.stopping()) else {
            self.say("stopping: processing is left for the next start");
            return Ok(NoDocument::Deferred.into());
        };
        // Saving: building, writing and publishing the PDF.
        Tracker::or_off(settings.progress).building_pdf();
        let dest = settings
            .out_dir
            .join(file_name(&name, started, incomplete, 0));
        // The staging file is named after the job, never after the document:
        // a title must not reach the output folder before it is published.
        let neutral = settings.out_dir.join(pdf_file_name(&self.job_id(), false));
        let mut staged = Staging::create_beside(&neutral)
            .map_err(|e| format!("{}: cannot write there: {e}", self.shown(&dest)))?;
        // A message about the document names it by the label, not the path.
        let label = settings.out_dir.join(pdf_file_name(
            &self.scrub(&base_name(&name, started, &suffix(incomplete, 0))),
            incomplete,
        ));
        write_document(
            &mut staged,
            &images,
            &originals,
            &pages,
            settings.dpi,
            settings.strict,
            &label,
            Metadata::new(title, started),
            settings.pictures(),
            self.err,
        )
        .map_err(|why| self.scrub(&why))?;
        self.set_file_metadata(&staged, started);
        let (path, durable) = self.make_visible(staged, &name, started, incomplete)?;
        self.say(&format!(
            "published {}: {} {}{} in {:.1} s",
            self.shown(&path),
            pages.len(),
            plural(pages.len(), "page", "pages"),
            if incomplete {
                " (incomplete: the scan ended early)"
            } else {
                ""
            },
            clock.elapsed().as_secs_f64()
        ));
        if durable {
            self.spool.end_attempt();
            self.attempt_open = false;
            match self.spool.set_published(&path) {
                Ok(()) => self.cleanup_ok = true,
                Err(e) => self.warn(format!(
                    "the manifest could not record the publication ({e}); the spool is kept \
                     and the next start finishes it without publishing again"
                )),
            }
        }
        Ok(Document::Published {
            path,
            pages: pages.len(),
            incomplete,
            model_named: !self.hidden.is_empty(),
        })
    }

    /// What becomes of the spool: deleted after a publish that is durable
    /// and recorded, unless `--keep-spool`; deleted when it never held a side
    /// (unless `--keep-spool`); otherwise kept, its state recorded (`held`,
    /// `all-blank`, or still open after a failure or a stop), and its path
    /// said.
    fn settle(mut self, document: &Document, sides_scanned: usize) -> (SpoolFate, Vec<String>) {
        let dir = self.spool.dir().to_path_buf();
        let nothing_to_lose = sides_scanned == 0;
        let keep = self.settings.keep_spool;
        // A Vision read that did not answer in time ends the program (a stuck
        // thread cannot be ended otherwise; the daemon restarts itself), even
        // when its retry answered: the attempt stays counted, as for any
        // processing the program died in, so a job that does it twice is
        // quarantined by start-up recovery.
        let vision_hung = matches!(
            document,
            Document::NotPublished(NoDocument::VisionTimeout(_))
        ) || crate::vision::watch::abandoned() > self.abandoned_before;
        if self.attempt_open && !vision_hung {
            self.spool.end_attempt();
        }
        let remove = match document {
            Document::Published { .. } => self.cleanup_ok && !keep,
            Document::NotPublished(_) => nothing_to_lose && !keep,
        };
        if remove {
            let Job {
                spool,
                err,
                mut warnings,
                ..
            } = self;
            let mut warn = |text: String| {
                let _ = writeln!(err, "warning: {text}");
                warnings.push(text);
            };
            match spool.remove() {
                Ok(Cleanup::Removed) => return (SpoolFate::Removed, warnings),
                Ok(Cleanup::LeftInPlace { dir, foreign }) => {
                    warn(format!(
                        "{}: the job's files are deleted, but the folder holds other files \
                         ({}) and is left in place",
                        dir.display(),
                        foreign.join(", ")
                    ));
                    return (SpoolFate::Kept(dir), warnings);
                }
                Err(e) => warn(format!("the spool could not be removed: {e}")),
            }
            let _ = writeln!(err, "kept the spool: {}", dir.display());
            return (SpoolFate::Kept(dir), warnings);
        }
        let state = match document {
            // `set_published` recorded it (or could not, and the intent
            // covers it).
            Document::Published { .. } => None,
            Document::NotPublished(NoDocument::NothingScanned | NoDocument::KeptByPolicy) => {
                Some(JobState::Held)
            }
            Document::NotPublished(NoDocument::AllBlank) => Some(JobState::AllBlank),
            Document::NotPublished(
                NoDocument::Failed(_) | NoDocument::VisionTimeout(_) | NoDocument::Deferred,
            ) => Some(JobState::Open),
        };
        if let Some(state) = state
            && let Err(e) = self.spool.set_state(state)
        {
            self.warn(format!("the manifest could not be updated: {e}"));
        }
        let _ = writeln!(self.err, "kept the spool: {}", dir.display());
        (SpoolFate::Kept(dir), self.warnings)
    }
}

/// What the blank check found and decided, for one log line per side
/// ([`Decided::line`]): numbers and counts only, never page text.
struct Decided<'a> {
    /// `--blank-check pixels`: the pixel rule alone decided.
    pixels_only: bool,
    /// The show-through rule was on (`--blank-check show-through` with
    /// `--bleed-through remove`).
    show_through: bool,
    /// What the pixel rule measured, by side index (none: it could not run).
    measured: &'a HashMap<usize, Measured>,
    /// The blank candidates.
    candidates: &'a [usize],
    /// The sides that are not candidates but have no ink darker than
    /// show-through can be.
    faint: &'a [usize],
    /// The other face of each side's sheet, with the show-through rule on.
    partners: &'a HashMap<usize, usize>,
    /// Vision's page of each side it read.
    pages: &'a HashMap<usize, (reuse::Digest, vision::Page)>,
    /// The sides dropped as blank.
    blank: &'a [usize],
    /// The show-through check of each side it judged.
    checks: &'a HashMap<usize, show_through::SideCheck>,
    /// The sides dropped as blank apart from show-through.
    dropped: &'a [usize],
    /// The sides their sheet's joint blank decision decided.
    joint: &'a HashMap<usize, JointLine>,
}

impl Decided<'_> {
    /// The log line of side `index` decided by its sheet's joint decision:
    /// its other face, the paper level, the rule's dark pixels and how many
    /// of them lie on the scanner's backing (of them, at the paper's edge
    /// beside it), are explained by a crease and are left (with those
    /// given back by the whole-mark rule), the limit, the verdict, whether
    /// the plain rule (nothing explained) agrees and, where show-through
    /// was removed, what the plain rule says of the page as scanned, what
    /// the production pixel rule counted on the page and how much of it
    /// the decision does not explain, Vision's word count where it read the
    /// side, the show-through check where it ran, and why it was kept or
    /// dropped (naming the protection that kept a face the decision calls
    /// blank). Thumbnail pixels.
    fn joint_line(&self, index: usize, line: &JointLine) -> String {
        let f = &line.face;
        let said = |blank: bool| if blank { "blank" } else { "not blank" };
        let plain = f.plain.is_blank();
        let mut parts = vec![
            format!("joint with side {}", line.partner),
            format!("paper {}", f.level),
            format!(
                "counted {}, backing {} (edge {}), crease {}, remainder {} (crease returned {}, \
                 edge returned {}), limit {:.1}",
                f.counted,
                f.backing,
                f.backing_edge,
                f.crease,
                f.remainder,
                f.crease_returned,
                f.edge_returned,
                f.limit
            ),
            said(f.blank).to_owned(),
            format!(
                "plain rule {} ({})",
                said(plain),
                if plain == f.blank {
                    "agrees"
                } else {
                    "differs"
                }
            ),
        ];
        if let Some(scanned) = f.scanned {
            parts.push(format!("as scanned {}", said(scanned.is_blank())));
        }
        if f.blank {
            parts.push(match &line.production {
                joint::Production::Counted {
                    blank,
                    dark,
                    unexplained,
                    ..
                } => format!(
                    "production rule {} ({dark} dark, {unexplained} not explained)",
                    said(*blank)
                ),
                joint::Production::NotPaper => "production rule: not paper".to_owned(),
                joint::Production::Failed(_) => "production rule: could not run".to_owned(),
            });
        }
        if let Some((_, page)) = self.pages.get(&index) {
            let n: usize = page.lines.iter().map(|l| l.words.len()).sum();
            parts.push(format!("Vision {n} {}", plural(n, "word", "words")));
        }
        if let Some(check) = &line.check {
            parts.push(format!("{} judged bleed-through", check.confirmed));
            parts.extend(guard_words(check.guard).map(str::to_owned));
        }
        parts.push(line.reason.clone());
        format!("side {index}: blank check: {}", parts.join(", "))
    }

    /// The log line of side `index`: the paper level, the share of pixels
    /// darker than the candidate threshold (and than the show-through
    /// threshold where it was asked), whether it is a candidate, its partner
    /// (with the show-through rule on), Vision's word count and how many of
    /// them were judged bleed-through, the own-mark guard where it ran, and
    /// why it was kept or dropped.
    fn line(&self, index: usize, params: &blank::Params) -> String {
        if let Some(line) = self.joint.get(&index) {
            return self.joint_line(index, line);
        }
        let mut parts: Vec<String> = Vec::new();
        match self.measured.get(&index) {
            Some(measured) => {
                parts.extend(measures(measured, params));
                parts.push(
                    if self.candidates.contains(&index) {
                        "candidate"
                    } else {
                        "not a candidate"
                    }
                    .to_owned(),
                );
            }
            None => parts.push("not measured".to_owned()),
        }
        if self.show_through {
            parts.push(match self.partners.get(&index) {
                Some(partner) => format!("partner side {partner}"),
                None => "no partner".to_owned(),
            });
        }
        if let Some((_, page)) = self.pages.get(&index) {
            let n: usize = page.lines.iter().map(|l| l.words.len()).sum();
            parts.push(format!("Vision {n} {}", plural(n, "word", "words")));
        }
        if let Some(check) = self.checks.get(&index) {
            parts.push(format!("{} judged bleed-through", check.confirmed));
            parts.extend(guard_words(check.guard).map(str::to_owned));
        }
        parts.push(self.reason(index));
        format!("side {index}: blank check: {}", parts.join(", "))
    }

    /// Why side `index` was kept or dropped, in plain words, from the
    /// branches the check took.
    fn reason(&self, index: usize) -> String {
        let Some(measured) = self.measured.get(&index) else {
            return "kept: the pixel rule could not run".to_owned();
        };
        let candidate = self.candidates.contains(&index);
        if self.pixels_only {
            return if candidate {
                "dropped: blank (the pixel rule alone)"
            } else {
                "kept: not a candidate"
            }
            .to_owned();
        }
        if self.blank.contains(&index) {
            return "dropped: blank".to_owned();
        }
        if self.dropped.contains(&index) {
            return "dropped: show-through only".to_owned();
        }
        let partner = self.partners.get(&index).filter(|_| self.show_through);
        if !candidate && !self.faint.contains(&index) {
            return if measured.faint.is_some() {
                "kept: not a candidate, ink darker than show-through can be"
            } else {
                "kept: not a candidate"
            }
            .to_owned();
        }
        if !candidate && partner.is_none() {
            return "kept: not a candidate, no partner side to judge show-through by".to_owned();
        }
        if !self.pages.contains_key(&index) {
            return "kept: Vision could not read it".to_owned();
        }
        let Some(partner) = partner else {
            return "kept: Vision found words".to_owned();
        };
        let Some(check) = self.checks.get(&index) else {
            return "kept: not judged for show-through".to_owned();
        };
        match &check.check {
            show_through::Check::Clean if self.blank.contains(partner) => {
                "kept: show-through only, but its other side is dropped as blank".to_owned()
            }
            show_through::Check::Clean => {
                "kept: show-through only, but so is its other side".to_owned()
            }
            show_through::Check::NoWords => {
                "kept: no Vision words to place the other side by".to_owned()
            }
            show_through::Check::NoneConfirmed => "kept: no word judged bleed-through".to_owned(),
            show_through::Check::InkLeft => {
                "kept: ink left once the show-through is painted out".to_owned()
            }
            show_through::Check::OwnMarks => {
                "kept: the own-mark guard found a mark of its own".to_owned()
            }
            show_through::Check::NotJudged(why) => {
                format!("kept: the show-through check could not judge it ({why})")
            }
        }
    }
}

/// What the own-mark guard found, for a log line (nothing when it did not
/// run).
fn guard_words(guard: show_through::Guard) -> Option<&'static str> {
    match guard {
        show_through::Guard::NotRun => None,
        show_through::Guard::Clear => Some("guard: nothing of its own"),
        show_through::Guard::Marks => Some("guard: a mark of its own"),
        show_through::Guard::Failed => Some("guard: could not measure"),
    }
}

/// What the pixel rule measured on a side, in words: the paper level, the
/// share of the interior darker than the candidate threshold against the
/// largest share a candidate may have, and the share darker than the
/// show-through threshold where it was asked.
fn measures(measured: &Measured, params: &blank::Params) -> Vec<String> {
    let fraction = |verdict: &blank::Verdict| match *verdict {
        blank::Verdict::Blank { dark_fraction, .. }
        | blank::Verdict::Keep(blank::KeepReason::Ink { dark_fraction, .. }) => Some(dark_fraction),
        blank::Verdict::Keep(_) => None,
    };
    let percent = |share: f64| share * 100.0;
    match measured.plain {
        blank::Verdict::Keep(blank::KeepReason::NoInterior) => {
            vec!["no interior to measure".to_owned()]
        }
        blank::Verdict::Keep(blank::KeepReason::NotPaper { level }) => vec![
            format!("paper {level}"),
            format!("under {}: not paper", params.min_paper_level),
        ],
        blank::Verdict::Blank {
            level,
            dark_fraction,
        }
        | blank::Verdict::Keep(blank::KeepReason::Ink {
            level,
            dark_fraction,
        }) => {
            let mut parts = vec![
                format!("paper {level}"),
                format!(
                    "{:.4} % darker than {:.0} % of it (a candidate is under {:.4} %)",
                    percent(dark_fraction),
                    percent(params.dark_ratio),
                    percent(params.max_dark_fraction)
                ),
            ];
            if let Some(faint) = measured.faint.as_ref().and_then(fraction) {
                parts.push(format!(
                    "{:.4} % darker than {:.0} %",
                    percent(faint),
                    percent(show_through::faint_params(params).dark_ratio)
                ));
            }
            parts
        }
    }
}

/// The pixel rule ([`judge`]) on every side of `sides`, one verdict per side
/// in their order, or why a side could not be judged. The sides are read
/// with `read` here (the page as placed, or the side file), one after
/// another, and judged (a decode and a thumbnail each) on up to `workers`
/// threads, each once its decode memory fits the admission limit
/// ([`judging`]). Once `stop` is set no more side is read, and the sides
/// not judged say so. `show_through` as [`judge`].
fn judge_sides(
    read: &dyn Fn(&SideRecord) -> Result<Vec<u8>, String>,
    sides: &[SideRecord],
    params: &blank::Params,
    show_through: bool,
    workers: usize,
    stop: Option<&AtomicBool>,
) -> Vec<Result<Judgement, String>> {
    judging::judge_sides_with(
        sides,
        &mut |side| read(side),
        &|bytes| judge(bytes, params, show_through),
        &judging::decode_weight,
        judging::Budgets::DEFAULT,
        workers,
        stop,
    )
    .verdicts
}

/// What the pixel rule says of the side (its JPEG bytes): a blank candidate
/// or not. With `show_through` (the show-through rule is on) also whether a side
/// that is not one has no ink darker than show-through can be (one decode
/// and one thumbnail serve both), and the digest of the bytes judged, which
/// the show-through check binds its verdict to. With what it measured.
fn judge(bytes: &[u8], params: &blank::Params, show_through: bool) -> Result<Judgement, String> {
    let image = DecodedImage::decode(bytes).map_err(|e| e.to_string())?;
    judge_decoded(&image, bytes, params, show_through)
}

/// [`judge`] of `image`, decoded from `bytes`.
fn judge_decoded(
    image: &DecodedImage,
    bytes: &[u8],
    params: &blank::Params,
    show_through: bool,
) -> Result<Judgement, String> {
    let thumb = image
        .thumbnail_gray(THUMB_SIDE)
        .map_err(|e| e.to_string())?;
    let plain = blank::assess(&thumb, params);
    let faint = (show_through && !plain.is_blank())
        .then(|| blank::assess(&thumb, &show_through::faint_params(params)));
    let inner = |length: u32| {
        let margin = blank::margin_pixels(length, params.margin);
        u64::from(length).saturating_sub(2 * margin as u64)
    };
    let interior = inner(thumb.width()).saturating_mul(inner(thumb.height()));
    let pixels = if plain.is_blank() {
        Pixels::Blank
    } else if faint.is_some_and(|f| f.is_blank()) {
        Pixels::Faint
    } else {
        Pixels::Ink
    };
    Ok((
        pixels,
        show_through.then(|| reuse::digest(bytes)),
        Measured {
            plain,
            faint,
            interior,
        },
    ))
}

/// The text of the first page, line by line: Vision's words as corrected,
/// without the words the missed-words stage added (a name rests on the
/// first pass only).
fn first_page_text(pages: &[PreparedPage]) -> String {
    pages
        .first()
        .map_or_else(String::new, PreparedPage::reading_text)
}

/// Every kept page's text, in order, for the name model (which leads with the
/// first and adds the others as its budget allows): each page's
/// [`PreparedPage::reading_text`].
fn page_texts(pages: &[PreparedPage]) -> Vec<String> {
    pages.iter().map(PreparedPage::reading_text).collect()
}

mod joint;
mod judging;
mod reuse;
#[cfg(test)]
mod tests;
