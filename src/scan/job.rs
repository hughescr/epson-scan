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
//!   That is the pipeline's and [`choose_name`]'s behaviour, unchanged.
//!
//! # Blank sides
//!
//! Every completed side is first judged by the pixel rule of [`crate::blank`]
//! on a downscaled gray copy. A side flagged blank is dropped only if it is
//! also confirmed: with `--blank-check ocr` (the default) Vision must find no
//! text on it at all, and a Vision failure keeps the side; with
//! `--blank-check pixels` the pixel rule alone decides. A side that cannot be
//! decoded is kept. Only side indices are reported, never anything read from
//! a page.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use chrono::{DateTime, FixedOffset};

use super::acquire::Acquired;
use super::name::{NameSuggester, choose_name, pdf_file_name};
use super::outcome::{Document, Failure, JobResult, NoDocument, ScanEnd, SpoolFate};
use crate::blank::{self, THUMB_SIDE};
use crate::imageio::DecodedImage;
use crate::pipeline::PreparedPage;
use crate::pipeline::cli::{PageSettings, Recognize, prepare_pages, write_document};
use crate::publish::Staging;
use crate::reader::Reader;
use crate::spool::Spool;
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
    pub strict: bool,
    pub show_text: bool,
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
}

impl Job<'_, '_> {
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
        let blank = self.drop_blank_sides(recognize);
        if let Err(e) = self.spool.mark_blank(&blank) {
            self.warn(format!("the manifest could not be updated: {e}"));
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
        let kept: Vec<(usize, PathBuf)> = self
            .spool
            .completed()
            .filter(|s| !blank.contains(&s.index))
            .map(|s| (s.index, self.spool.side_path(s)))
            .collect();
        if kept.is_empty() {
            self.say("every side was blank; nothing is published");
            return (NoDocument::AllBlank.into(), blank);
        }
        let document = match self.publish(&kept, incomplete, recognize, suggester, started, clock) {
            Ok(document) => document,
            Err(why) => {
                self.say(&format!("could not publish: {why}"));
                NoDocument::Failed(why).into()
            }
        };
        (document, blank)
    }

    /// The indices of the sides to drop: those the pixel rule calls blank and,
    /// with `--blank-check ocr`, that Vision finds no text on. A side that
    /// cannot be judged is kept.
    fn drop_blank_sides(&mut self, recognize: Recognize<'_>) -> Vec<usize> {
        if self.settings.blank_threshold <= 0.0 {
            return Vec::new();
        }
        let params = blank::Params {
            max_dark_fraction: self.settings.blank_threshold,
            ..blank::Params::default()
        };
        let sides: Vec<(usize, PathBuf)> = self
            .spool
            .completed()
            .map(|s| (s.index, self.spool.side_path(s)))
            .collect();
        let mut candidates = Vec::new();
        for (index, path) in sides {
            match judge(&path, &params) {
                Ok(true) => candidates.push((index, path)),
                Ok(false) => {}
                Err(why) => self.warn(format!(
                    "side {index}: the blank check could not run ({why}); the side is kept"
                )),
            }
        }
        if self.settings.blank_check == BlankCheck::Pixels {
            return candidates.into_iter().map(|(index, _)| index).collect();
        }
        let mut dropped = Vec::new();
        for batch in candidates.chunks(CONFIRM_BATCH) {
            let mut images = Vec::with_capacity(batch.len());
            let mut readable = Vec::with_capacity(batch.len());
            for (index, path) in batch {
                match std::fs::read(path) {
                    Ok(bytes) => {
                        images.push(bytes);
                        readable.push(*index);
                    }
                    Err(e) => self.warn(format!("side {index}: {e}; the side is kept")),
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
                    Err(_) => self.warn(format!(
                        "side {index}: Vision could not confirm the blank side; the side is kept"
                    )),
                }
            }
        }
        dropped
    }

    /// Run the page pipeline on the kept sides and publish the PDF.
    fn publish(
        &mut self,
        kept: &[(usize, PathBuf)],
        incomplete: bool,
        recognize: Recognize<'_>,
        suggester: &dyn NameSuggester,
        started: DateTime<FixedOffset>,
        clock: Instant,
    ) -> Result<Document, String> {
        let images = kept
            .iter()
            .map(|(_, path)| std::fs::read(path).map_err(|e| format!("{}: {e}", path.display())))
            .collect::<Result<Vec<_>, _>>()?;
        let settings = self.settings;
        let pages = prepare_pages(
            &images,
            recognize,
            &PageSettings {
                readers: settings.readers,
                tiebreaks: settings.tiebreaks,
                tiebreak_context: settings.tiebreak_context,
                workers: settings.workers,
                dpi: settings.dpi,
                keep_readings: false,
                show_text: settings.show_text,
            },
            self.err,
        )?;
        for ((index, _), page) in kept.iter().zip(&pages) {
            let line = if settings.show_text {
                format!("side {index}: {}", page.summary.with_text())
            } else {
                format!("side {index}: {}", page.summary)
            };
            self.say(&line);
        }

        let name = choose_name(
            settings.name,
            suggester,
            &|| first_page_text(&pages),
            started,
        );
        let dest = settings.out_dir.join(pdf_file_name(&name, incomplete));
        let mut staged = Staging::create_beside(&dest)
            .map_err(|e| format!("{}: cannot write there: {e}", dest.display()))?;
        write_document(
            &mut staged,
            &images,
            &pages,
            settings.dpi,
            settings.strict,
            &dest,
            self.err,
        )?;
        let path = staged.publish_numbered(&dest).map_err(|e| e.to_string())?;
        self.say(&format!(
            "published {}: {} {}{} in {:.1} s",
            path.display(),
            pages.len(),
            plural(pages.len(), "page", "pages"),
            if incomplete {
                " (incomplete: the scan ended early)"
            } else {
                ""
            },
            clock.elapsed().as_secs_f64()
        ));
        if let Err(e) = self.spool.set_published(&path) {
            self.warn(format!("the manifest could not be updated: {e}"));
        }
        Ok(Document::Published {
            path,
            pages: pages.len(),
            incomplete,
        })
    }

    /// What becomes of the spool: deleted after a successful publish unless
    /// `--keep-spool`; deleted when it never held a side (unless
    /// `--keep-spool`); otherwise kept, and its path said.
    fn settle(mut self, document: &Document, sides_scanned: usize) -> (SpoolFate, Vec<String>) {
        let dir = self.spool.dir().to_path_buf();
        let nothing_to_lose = sides_scanned == 0;
        let published = matches!(document, Document::Published { .. });
        if (published || nothing_to_lose) && !self.settings.keep_spool {
            match self.spool.remove() {
                Ok(()) => return (SpoolFate::Removed, self.warnings),
                Err(e) => {
                    let _ = writeln!(self.err, "warning: the spool could not be removed: {e}");
                    self.warnings
                        .push(format!("the spool could not be removed: {e}"));
                }
            }
        }
        let _ = writeln!(self.err, "kept the spool: {}", dir.display());
        (SpoolFate::Kept(dir), self.warnings)
    }
}

/// Whether the pixel rule calls the side at `path` a blank candidate.
fn judge(path: &Path, params: &blank::Params) -> Result<bool, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let image = DecodedImage::decode(&bytes).map_err(|e| e.to_string())?;
    drop(bytes);
    let thumb = image
        .thumbnail_gray(THUMB_SIDE)
        .map_err(|e| e.to_string())?;
    Ok(blank::assess(&thumb, params).is_blank())
}

/// The text of the first page, line by line.
fn first_page_text(pages: &[PreparedPage]) -> String {
    pages.first().map_or_else(String::new, |page| {
        page.lines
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

#[cfg(test)]
mod tests;
