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
//! `YYYY-MM-DD Scan of <description>.pdf`, or `YYYY-MM-DD Scan.pdf` without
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
//! # Blank sides
//!
//! Every completed side is first judged by the pixel rule of [`crate::blank`]
//! on a downscaled gray copy, on up to [`Settings::workers`] threads within a
//! decode-memory admission limit (`judging`; the verdicts are used in side
//! order). A side flagged blank is dropped only if it is
//! also confirmed: with `--blank-check ocr` (the default) Vision must find no
//! text on it at all, and a Vision failure keeps the side; with
//! `--blank-check pixels` the pixel rule alone decides. Any word Vision finds
//! keeps the side, whatever the bleed-through setting. A side that cannot be
//! decoded is kept. Only side indices are reported, never anything read from
//! a page. A stop asked for during the pixel rule or between the
//! confirmation batches ends the check (the job is then deferred).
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

use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use chrono::{DateTime, FixedOffset};

use super::acquire::Acquired;
use super::name::{
    NameSuggester, PLAIN, base_name, pdf_file_name, suggested_description, title_of,
};
use super::outcome::{
    Document, Failure, HIDDEN_NAME, JobResult, NoDocument, ScanEnd, SpoolFate, log_path,
};
use crate::blank::{self, THUMB_SIDE};
use crate::bleed;
use crate::filemeta::{self, FileMeta};
use crate::imageio::DecodedImage;
use crate::namegen::{Failure as NameFailure, NameModel};
use crate::orient;
use crate::pdf::meta::Metadata;
use crate::pipeline::PreparedPage;
use crate::pipeline::cli::{PageSettings, Recognize, RunError, prepare_pages, write_document};
use crate::publish::{PublishError, Staging};
use crate::reader::Reader;
use crate::spool::{
    Cleanup, JobState, NameSource, PublishIntent, RecordedName, SideRecord, Spool, check_side_file,
};
use crate::tiebreak::Context;

/// How many blank candidates are confirmed in one call to Vision: bounds the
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
    #[default]
    Ocr,
    /// The pixel rule alone.
    Pixels,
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
    /// (`--bleed-through`, [`crate::bleed`]), from the pages and in the
    /// blank check.
    pub bleed_through: bleed::Setting,
    pub strict: bool,
    pub show_text: bool,
    /// The model that writes the document's title (`--name-model`), if any.
    /// Never asked when `name` is set or the job already recorded a name.
    pub name_model: Option<&'a NameModel>,
    /// The daemon's stop flag, checked at phase boundaries.
    pub stop: Option<&'a AtomicBool>,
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
    } = acquired;
    let mut job = Job {
        spool,
        settings,
        err,
        warnings: Vec::new(),
        attempt_open: false,
        abandoned_before: crate::vision::watch::abandoned(),
        cleanup_ok: false,
        hidden: None,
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

    let (document, blank_dropped) = if sides_scanned == 0 {
        (NoDocument::NothingScanned.into(), Vec::new())
    } else if incomplete && settings.on_failure == OnFailure::KeepSpool {
        job.say("--on-failure keep-spool: nothing is published");
        (NoDocument::KeptByPolicy.into(), Vec::new())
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
        blank_dropped,
        document,
        spool,
        warnings,
    }
}

impl From<NoDocument> for Document {
    fn from(why: NoDocument) -> Self {
        Self::NotPublished(why)
    }
}

fn plural<'a>(n: usize, one: &'a str, many: &'a str) -> &'a str {
    if n == 1 { one } else { many }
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
    /// The base name of a document named by the model (document text): kept
    /// out of everything this job prints or returns as a message. See
    /// [`Job::scrub`].
    hidden: Option<String>,
}

impl Job<'_, '_> {
    /// `text` with a model-written document name replaced by
    /// [`HIDDEN_NAME`]: the title is document text, and a path in a log line,
    /// a warning or an error would carry it.
    fn scrub(&self, text: &str) -> String {
        match &self.hidden {
            Some(name) => text.replace(name.as_str(), HIDDEN_NAME),
            None => text.to_owned(),
        }
    }

    /// The path as a message may show it: a path whose file name holds a
    /// model-written name is its directory and [`HIDDEN_NAME`]
    /// ([`log_path`]).
    fn shown(&self, path: &Path) -> String {
        let named = self.hidden.as_deref().is_some_and(|name| {
            path.file_name()
                .is_some_and(|file| file.to_string_lossy().contains(name))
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

    /// Blank detection, the page pipeline and publishing. Returns what became
    /// of the document and the indices of the sides dropped as blank.
    fn process(
        &mut self,
        incomplete: bool,
        recognize: Recognize<'_>,
        suggester: &dyn NameSuggester,
        started: DateTime<FixedOffset>,
        clock: Instant,
    ) -> (Document, Vec<usize>) {
        if self.stopping() {
            self.say("stopping: processing is left for the next start");
            return (NoDocument::Deferred.into(), Vec::new());
        }
        if let Err(why) = self.check_sides() {
            self.say(&format!("could not publish: {why}"));
            return (NoDocument::Failed(why).into(), Vec::new());
        }
        if let Err(e) = self.spool.begin_attempt() {
            let why = format!("the manifest cannot count the attempt: {e}");
            self.say(&format!("could not publish: {why}"));
            return (NoDocument::Failed(why).into(), Vec::new());
        }
        self.attempt_open = true;
        let checking = Instant::now();
        let checked = self.drop_blank_sides(recognize);
        self.say(&format!(
            "timings: blank check {:.2} s",
            checking.elapsed().as_secs_f64()
        ));
        let blank = match checked {
            Ok(blank) => blank,
            Err(why) => {
                self.say(&format!("could not publish: {why}"));
                return (NoDocument::VisionTimeout(why).into(), Vec::new());
            }
        };
        if let Err(e) = self.spool.mark_blank(&blank) {
            self.warn(format!("the manifest could not be updated: {e}"));
        }
        if self.stopping() {
            self.say("stopping: processing is left for the next start");
            return (NoDocument::Deferred.into(), blank);
        }
        if !blank.is_empty() {
            let list: Vec<String> = blank.iter().map(ToString::to_string).collect();
            self.say(&format!(
                "dropped {} blank {}: {}",
                blank.len(),
                plural(blank.len(), "side", "sides"),
                list.join(", ")
            ));
        }
        let kept: Vec<SideRecord> = self
            .spool
            .completed()
            .filter(|s| !blank.contains(&s.index))
            .cloned()
            .collect();
        if kept.is_empty() {
            self.say("every side was blank; nothing is published");
            return (NoDocument::AllBlank.into(), blank);
        }
        let document = match self.publish(&kept, incomplete, recognize, suggester, started, clock) {
            Ok(document) => document,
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
        (document, blank)
    }

    /// The indices of the sides to drop: those the pixel rule calls blank and,
    /// with `--blank-check ocr`, that Vision finds no text on. A side that
    /// cannot be judged is kept.
    ///
    /// # Errors
    /// The message of a side whose Vision read did not answer in time (its
    /// reader may still be stuck: the job fails, see `vision::watch`).
    fn drop_blank_sides(&mut self, recognize: Recognize<'_>) -> Result<Vec<usize>, String> {
        if self.settings.blank_threshold <= 0.0 {
            return Ok(Vec::new());
        }
        let params = blank::Params {
            max_dark_fraction: self.settings.blank_threshold,
            ..blank::Params::default()
        };
        let sides: Vec<SideRecord> = self.spool.completed().cloned().collect();
        let verdicts = judge_sides(
            &self.spool,
            &sides,
            &params,
            self.settings.workers,
            self.settings.stop,
        );
        // A stop asked for during the check: the job is deferred (the
        // caller sees the flag), nothing is dropped and nothing is warned.
        if self.stopping() {
            return Ok(Vec::new());
        }
        let mut candidates = Vec::new();
        for (side, judged) in sides.into_iter().zip(verdicts) {
            match judged {
                Ok(true) => candidates.push(side),
                Ok(false) => {}
                Err(why) => self.warn(format!(
                    "side {}: the blank check could not run ({why}); the side is kept",
                    side.index
                )),
            }
        }
        if self.settings.blank_check == BlankCheck::Pixels {
            return Ok(candidates.into_iter().map(|side| side.index).collect());
        }
        let mut dropped = Vec::new();
        for batch in candidates.chunks(CONFIRM_BATCH) {
            // A stop asked for while Vision confirmed the last batch: the
            // job is deferred (the caller sees the flag), nothing more is
            // read.
            if self.stopping() {
                break;
            }
            let mut images = Vec::with_capacity(batch.len());
            let mut readable = Vec::with_capacity(batch.len());
            for side in batch {
                match self.spool.read_side(side) {
                    Ok(bytes) => {
                        images.push(bytes);
                        readable.push(side.index);
                    }
                    Err(e) => self.warn(format!("side {}: {e}; the side is kept", side.index)),
                }
            }
            if images.is_empty() {
                continue;
            }
            let pages = recognize(&images);
            for (index, page) in readable.into_iter().zip(pages) {
                match page {
                    Ok(page) if page.lines.is_empty() => dropped.push(index),
                    Ok(_) => {}
                    Err(e) if e.is_timeout() => {
                        return Err(format!(
                            "side {index}: {}",
                            e.as_read(crate::vision::ReadKind::BlankCheck)
                        ));
                    }
                    Err(_) => self.warn(format!(
                        "side {index}: Vision could not confirm the blank side; the side is kept"
                    )),
                }
            }
        }
        Ok(dropped)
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
        dest: &Path,
    ) -> Result<(std::path::PathBuf, bool), String> {
        let (sha256, bytes) = staged.digest().map_err(|e| {
            format!(
                "{}: cannot read the staged document back: {e}",
                self.shown(dest)
            )
        })?;
        let spool = &mut self.spool;
        let published = staged.publish_numbered_with(dest, &mut |candidate| {
            spool
                .set_intent(PublishIntent {
                    path: candidate.to_path_buf(),
                    sha256,
                    bytes,
                })
                .map_err(io::Error::other)
        });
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
    /// manifest if it is not there yet, and return the file's base name and
    /// the PDF's title. A name a model wrote (now or in the run that recorded
    /// it) is kept out of every message this job prints (see
    /// [`Job::scrub`]).
    fn record_name(
        &mut self,
        pages: &[PreparedPage],
        suggester: &dyn NameSuggester,
        started: DateTime<FixedOffset>,
    ) -> Result<Option<(String, String)>, String> {
        let naming = Instant::now();
        let recorded = self.document_name(pages, suggester);
        self.say(&format!(
            "timings: naming {:.2} s",
            naming.elapsed().as_secs_f64()
        ));
        let Some(recorded) = recorded else {
            return Ok(None);
        };
        let name = base_name(recorded.source, &recorded.base, started);
        let title = title_of(recorded.source, &recorded.base);
        if recorded.source == NameSource::Model {
            self.hidden = Some(name.clone());
        }
        if self.spool.manifest().name.as_ref() != Some(&recorded) {
            self.spool
                .set_name(recorded)
                .map_err(|e| format!("the manifest cannot record the name: {e}"))?;
        }
        Ok(Some((name, title)))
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
    /// ([`RecordedName`]: the text and the source; the file name follows from
    /// them and the scan time, see [`base_name`]). In order:
    ///
    /// 1. the name the job recorded in its manifest
    ///    ([`Spool::set_name`], written before anything was staged), used
    ///    exactly: no model is called again;
    /// 2. `--name`, if given: no model is called;
    /// 3. with a name model, its title as the description; the log line says
    ///    only `name: model`, or `name: default (<category>)` when the model
    ///    gave nothing usable (the category never holds text);
    /// 4. the suggester's description, if it has one, else no description
    ///    (`YYYY-MM-DD Scan`).
    ///
    /// `None`: the stop flag was raised while the model was asked, and no
    /// name is chosen (start-up recovery gives the document the default
    /// name).
    fn document_name(
        &mut self,
        pages: &[PreparedPage],
        suggester: &dyn NameSuggester,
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
            });
        }
        if let Some(model) = settings.name_model {
            match model.suggest_until(&first_page_text(pages), settings.stop) {
                Ok(title) => {
                    self.say("name: model");
                    return Some(RecordedName {
                        base: title,
                        source: NameSource::Model,
                    });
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
                },
                None => RecordedName {
                    base: PLAIN.to_owned(),
                    source: NameSource::Default,
                },
            },
        )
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
        let mut images = kept
            .iter()
            .map(|side| {
                self.spool
                    .read_side(side)
                    .map_err(|e| format!("side {}: {e}", side.index))
            })
            .collect::<Result<Vec<_>, _>>()?;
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
        let named = self.record_name(&pages, suggester, started)?;
        // Naming can take a while (a model call): a stop that arrived during
        // it is honoured before anything is staged (the Apple model's request
        // is abandoned at once, and then no name is recorded).
        let Some((name, title)) = named.filter(|_| !self.stopping()) else {
            self.say("stopping: processing is left for the next start");
            return Ok(NoDocument::Deferred.into());
        };
        let dest = settings.out_dir.join(pdf_file_name(&name, incomplete));
        // The staging file is named after the job, never after the document:
        // a title must not reach the output folder before it is published.
        let neutral = settings.out_dir.join(pdf_file_name(&self.job_id(), false));
        let mut staged = Staging::create_beside(&neutral)
            .map_err(|e| format!("{}: cannot write there: {e}", self.shown(&dest)))?;
        // A message about the document names it by the label, not the path.
        let label = settings
            .out_dir
            .join(pdf_file_name(&self.scrub(&name), incomplete));
        write_document(
            &mut staged,
            &images,
            &pages,
            settings.dpi,
            settings.strict,
            &label,
            Metadata::new(title, started),
            self.err,
        )
        .map_err(|why| self.scrub(&why))?;
        self.set_file_metadata(&staged, started);
        let (path, durable) = self.make_visible(staged, &dest)?;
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
            model_named: self.hidden.is_some(),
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

/// The pixel rule ([`judge`]) on every side of `sides`, one verdict per side
/// in their order, or why a side could not be judged. The sides are read
/// from `spool` here, one after another, and judged (a decode and a
/// thumbnail each) on up to `workers` threads, each once its decode memory
/// fits the admission limit ([`judging`]). Once `stop` is set no more side
/// is read, and the sides not judged say so.
fn judge_sides(
    spool: &Spool,
    sides: &[SideRecord],
    params: &blank::Params,
    workers: usize,
    stop: Option<&AtomicBool>,
) -> Vec<Result<bool, String>> {
    judging::judge_sides_with(
        sides,
        &mut |side| spool.read_side(side).map_err(|e| e.to_string()),
        &|bytes| judge(bytes, params),
        &judging::decode_weight,
        judging::Budgets::DEFAULT,
        workers,
        stop,
    )
    .verdicts
}

/// Whether the pixel rule calls the side (its JPEG bytes) a blank candidate.
fn judge(bytes: &[u8], params: &blank::Params) -> Result<bool, String> {
    let image = DecodedImage::decode(bytes).map_err(|e| e.to_string())?;
    let thumb = image
        .thumbnail_gray(THUMB_SIDE)
        .map_err(|e| e.to_string())?;
    Ok(blank::assess(&thumb, params).is_blank())
}

/// The text of the first page, line by line: Vision's words as corrected,
/// without the words the missed-words stage added (a name rests on the
/// first pass only).
fn first_page_text(pages: &[PreparedPage]) -> String {
    pages.first().map_or_else(String::new, |page| {
        page.base_lines()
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
    })
}

mod judging;
#[cfg(test)]
mod tests;
