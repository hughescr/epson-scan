//! Start-up recovery (`DESIGN.md` "Failure rules": "Scanned pages are never
//! lost. The spool stays until the PDF is saved. At start-up, the daemon
//! finishes any job left in the spool and reports it.").
//!
//! [`recover`] runs before discovery starts and touches only the disk. The
//! spool root must be owned by this user and not writable by group or
//! others, or nothing in it is touched. Then, oldest job first, it looks at
//! every job directory (stopping between jobs, and at processing's phase
//! boundaries, when the stop flag is set):
//!
//! * a job another process holds open (its directory lock is taken: a
//!   `scand scan` that is running right now): left alone;
//! * a directory that fails the trust checks, has no manifest, an unreadable
//!   or old-format (version 1) manifest, or a manifest that the files on disk
//!   contradict ([`crate::spool::Spool::open`]): preserved whole, never
//!   published from or deleted, and listed by path (nothing of its text is
//!   repeated);
//! * a job made by `scand scan` (origin `manual`), or one in a terminal or
//!   held state (`held`, `all-blank`): left untouched and listed by path;
//! * a job whose processing was begun [`MAX_ATTEMPTS`] times without ending
//!   (the program died during it): quarantined, left in place, never retried
//!   automatically, and listed by path;
//! * a job recorded as `published` (its cleanup was interrupted): cleanup is
//!   finished;
//! * a job whose publish intent names a file that exists with the recorded
//!   length and SHA-256 (the program died after the PDF became visible and
//!   before the manifest said so): recorded as published and cleaned up,
//!   without publishing again;
//! * a consistent job with no completed side and no side file at all:
//!   nothing to lose, the directory is removed;
//! * otherwise the sides are processed and published exactly like a job's,
//!   to the job's own recorded output directory and under its own failure
//!   and keep-spool policies; the document is marked incomplete when the
//!   scan phase did not complete (`scanning`: the program died during it;
//!   `failed`). Its name is the name the job recorded before staging, used
//!   exactly; a job that recorded none gets the default `YYYY-MM-DD Scan`
//!   name. The date is the day of the job's own scan time (`started` in its
//!   manifest), not of the restart. Recovery never asks a name model.
//!
//! Log lines show a file name that a model wrote (or one whose source the
//! manifest does not record) as its folder and `<named by model>`.
//!
//! Each job that is processed (not one its failure policy only keeps) is one
//! generation of the job worker's progress ([`crate::progress`]), begun once
//! it is found eligible and ended before the next job is looked at: Reading,
//! with the sheets its reopened manifest pairs, then processing's own steps;
//! never naming.
//!
//! Each finished job is notified: its full notice ([`Notice::Recovered`] or
//! [`Notice::RecoveryFailed`]) and, when its outcome needs attention, its
//! failure-only notice ([`crate::notify::attention`]), which says whether a
//! full notice told the same outcome (an all-blank or kept job has none).
//! Quarantined jobs get one failure-only notice per run, however many there
//! are.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use super::jobs::{JobSettings, LineLog};
use super::{Log, summarise};
use crate::notify::{self, Attention, Notice, Notifier};
use crate::pipeline::cli::Recognize;
use crate::progress::{Kind, Sink, Tracker};
use crate::publish::{check_private_dir, current_uid, file_matches, sync_dir};
use crate::scan::acquire::Acquired;
use crate::scan::job::{Settings, finish, kept_by_policy};
use crate::scan::name::NoSuggestion;
use crate::scan::outcome::{
    Document, Failure, JobResult, Link, NoDocument, ScanEnd, ScannerStatus, log_path,
};
use crate::spool::{Cleanup, JobState, MAX_ATTEMPTS, NameSource, Origin, Phase, Spool, SpoolError};

/// One job that was finished.
#[derive(Debug)]
pub struct Recovered {
    pub job_dir: PathBuf,
    pub result: JobResult,
}

/// What start-up recovery found and did.
#[derive(Debug, Default)]
pub struct Report {
    pub recovered: Vec<Recovered>,
    /// Job directories with no manifest, or one that cannot be read or is
    /// of an older format: left as they are.
    pub unreadable: Vec<PathBuf>,
    /// Jobs held open by another process, left alone.
    pub live: Vec<PathBuf>,
    /// Directories (or a spool root) that fail the trust checks: untouched.
    pub untrusted: Vec<PathBuf>,
    /// Jobs whose files the manifest does not explain: preserved whole.
    pub inconsistent: Vec<PathBuf>,
    /// Jobs whose processing crashed [`MAX_ATTEMPTS`] times: left in place.
    pub quarantined: Vec<PathBuf>,
    /// Jobs not for the daemon to finish (`scand scan` jobs, held and
    /// all-blank jobs): untouched.
    pub left_alone: Vec<PathBuf>,
    /// Jobs found already published; their cleanup was finished.
    pub already_published: usize,
    /// Jobs with no completed side, removed.
    pub empty_removed: usize,
    /// Job directories whose own files were deleted but that hold other
    /// files: left in place.
    pub left_in_place: Vec<PathBuf>,
}

impl Report {
    fn is_empty(&self) -> bool {
        self.recovered.is_empty()
            && self.unreadable.is_empty()
            && self.live.is_empty()
            && self.untrusted.is_empty()
            && self.inconsistent.is_empty()
            && self.quarantined.is_empty()
            && self.left_alone.is_empty()
            && self.already_published == 0
            && self.empty_removed == 0
            && self.left_in_place.is_empty()
    }
}

/// Finish the jobs left in `spool_root`. See the module documentation.
/// `progress` (`None`: progress is off) observes each document that is
/// processed, one generation each ([`crate::progress`]).
pub fn recover(
    spool_root: &Path,
    settings: &JobSettings,
    recognize: Recognize<'_>,
    stop: &AtomicBool,
    notifier: &mut dyn Notifier,
    progress: Option<&dyn Sink>,
    log: &dyn Log,
) -> Report {
    let mut report = Report::default();
    match check_private_dir(spool_root, current_uid()) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return report,
        Err(e) => {
            log.line(&format!(
                "recovery: the spool folder is not trusted, nothing in it is touched: {e}"
            ));
            report.untrusted.push(spool_root.to_path_buf());
            return report;
        }
    }
    let entries = match fs::read_dir(spool_root) {
        Ok(entries) => entries,
        Err(e) => {
            log.line(&format!(
                "recovery: cannot read {} ({})",
                spool_root.display(),
                e.kind()
            ));
            return report;
        }
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .filter(|entry| !entry.file_name().to_string_lossy().starts_with('.'))
        .map(|entry| entry.path())
        .collect();
    // Job names are start times: the oldest job first.
    dirs.sort();
    for dir in dirs {
        if stop.load(Ordering::SeqCst) {
            log.line("recovery: stopping; the jobs not yet looked at wait for the next start");
            break;
        }
        recover_one(
            &dir,
            settings,
            recognize,
            stop,
            notifier,
            progress,
            log,
            &mut report,
        );
    }
    // One notice for this start, however many are set aside: the manifest
    // counts attempts, not notices, so a later start says it again.
    if !report.quarantined.is_empty() {
        notifier.notify(&Notice::Attention {
            what: Attention::Quarantined,
            blocked: false,
            covered: false,
        });
    }
    if !report.is_empty() {
        log.line(&format!(
            "recovery: {} finished, {} already published, {} empty removed, {} running, \
             {} unreadable, {} untrusted, {} inconsistent, {} quarantined, {} left alone, \
             {} left in place",
            report.recovered.len(),
            report.already_published,
            report.empty_removed,
            report.live.len(),
            report.unreadable.len(),
            report.untrusted.len(),
            report.inconsistent.len(),
            report.quarantined.len(),
            report.left_alone.len(),
            report.left_in_place.len(),
        ));
    }
    report
}

/// Finish the cleanup of a published job; say what became of it.
fn clean_up(spool: Spool, dir: &Path, log: &dyn Log, report: &mut Report) {
    let job_id = spool.manifest().job_id.clone();
    match spool.remove() {
        Ok(Cleanup::Removed) => {
            log.line(&format!(
                "recovery: job {job_id} was already published; its spool is removed"
            ));
            report.already_published += 1;
        }
        Ok(Cleanup::LeftInPlace { foreign, .. }) => {
            log.line(&format!(
                "recovery: job {job_id} was already published; {} holds other files ({}) and is left in place",
                dir.display(),
                foreign.join(", ")
            ));
            report.already_published += 1;
            report.left_in_place.push(dir.to_path_buf());
        }
        Err(e) => {
            log.line(&format!(
                "recovery: job {job_id} was already published, but its spool cannot be removed ({e})"
            ));
            report.already_published += 1;
            report.left_in_place.push(dir.to_path_buf());
        }
    }
}

/// Open the job at `dir`, or say why it is left as it is.
fn open_job(
    dir: &Path,
    settings: &JobSettings,
    log: &dyn Log,
    report: &mut Report,
) -> Option<Spool> {
    match Spool::open(dir, settings.limits) {
        Ok(spool) => Some(spool),
        Err(SpoolError::Locked(_)) => {
            log.line(&format!(
                "recovery: {} is in use by a running job; left alone",
                dir.display()
            ));
            report.live.push(dir.to_path_buf());
            None
        }
        Err(SpoolError::Untrusted { why, .. }) => {
            log.line(&format!(
                "recovery: {} is not trusted and is left as it is ({why})",
                dir.display()
            ));
            report.untrusted.push(dir.to_path_buf());
            None
        }
        Err(SpoolError::Inconsistent { why, .. }) => {
            log.line(&format!(
                "recovery: {} is preserved as it is: {why}",
                dir.display()
            ));
            report.inconsistent.push(dir.to_path_buf());
            None
        }
        Err(SpoolError::OldFormat(version)) => {
            log.line(&format!(
                "recovery: {} holds a version {version} job, which this program does not \
                 finish; it is left as it is",
                dir.display()
            ));
            report.unreadable.push(dir.to_path_buf());
            None
        }
        Err(SpoolError::Io { source, .. }) => {
            // A read that failed is not "nothing there": the job is kept.
            log.line(&format!(
                "recovery: cannot read the job at {} ({}); it is left as it is",
                dir.display(),
                source.kind()
            ));
            report.inconsistent.push(dir.to_path_buf());
            None
        }
        Err(SpoolError::NoManifest(_) | SpoolError::Manifest(_) | SpoolError::Exists(_)) => {
            // Nothing of the manifest is repeated: the path is enough.
            log.line(&format!(
                "recovery: cannot read the job at {}; it is left as it is",
                dir.display()
            ));
            report.unreadable.push(dir.to_path_buf());
            None
        }
    }
}

/// A job with a publish intent: if the file it names is the one this job
/// published, record that and clean up (never publish again) and return
/// `None`; if it is not there or is another file, return the spool to
/// publish again under a free name. A check that cannot be made preserves
/// the job.
fn check_intent(mut spool: Spool, dir: &Path, log: &dyn Log, report: &mut Report) -> Option<Spool> {
    let manifest = spool.manifest().clone();
    let Some(intent) = &manifest.intent else {
        return Some(spool);
    };
    // The intent's file name may hold a model's title: unless the manifest
    // says the name was explicit or the default, the log shows the folder
    // and `<named by model>` (an older manifest without a recorded source
    // is treated as model-named).
    let model_named = manifest
        .name
        .as_ref()
        .is_none_or(|name| name.source == NameSource::Model);
    let shown = log_path(&intent.path, model_named);
    match file_matches(&intent.path, &intent.sha256, intent.bytes) {
        Ok(true) => {
            // Published before the program stopped: record it, make the
            // name durable, and clean up. Never publish it again.
            let durable = sync_dir(&manifest.info.out_dir);
            match durable
                .map_err(|e| e.to_string())
                .and_then(|()| spool.set_published(&intent.path).map_err(|e| e.to_string()))
            {
                Ok(()) if manifest.info.keep_spool => {
                    log.line(&format!(
                        "recovery: job {} was already published as {shown}; its spool is kept",
                        manifest.job_id,
                    ));
                    report.already_published += 1;
                }
                Ok(()) => clean_up(spool, dir, log, report),
                Err(e) => {
                    // The error may name the intent's path too.
                    let why = e.replace(&intent.path.display().to_string(), &shown);
                    log.line(&format!(
                        "recovery: job {} was already published as {shown}, but cannot be \
                         recorded ({why}); its spool is kept",
                        manifest.job_id,
                    ));
                    report.already_published += 1;
                }
            }
            None
        }
        // Not there, or another file under that name: publish (again),
        // choosing a free name.
        Ok(false) => Some(spool),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Some(spool),
        Err(e) => {
            log.line(&format!(
                "recovery: {} is preserved as it is: its published file cannot be checked ({})",
                dir.display(),
                e.kind()
            ));
            report.inconsistent.push(dir.to_path_buf());
            None
        }
    }
}

/// Remove a job that holds no completed side. `Spool::open` accepted it, so
/// no side file is on disk either: there is nothing to lose.
fn remove_empty(spool: Spool, dir: &Path, log: &dyn Log, report: &mut Report) {
    let job_id = spool.manifest().job_id.clone();
    match spool.remove() {
        Ok(Cleanup::Removed) => {
            log.line(&format!(
                "recovery: job {job_id} holds no scanned page; removed"
            ));
            report.empty_removed += 1;
        }
        Ok(Cleanup::LeftInPlace { foreign, .. }) => {
            log.line(&format!(
                "recovery: job {job_id} holds no scanned page; {} holds other files ({}) and is left in place",
                dir.display(),
                foreign.join(", ")
            ));
            report.left_in_place.push(dir.to_path_buf());
        }
        Err(e) => log.line(&format!(
            "recovery: job {job_id} holds no scanned page, but cannot be removed ({e})"
        )),
    }
}

#[allow(clippy::too_many_arguments)] // `recover`'s, and the report it fills
fn recover_one(
    dir: &Path,
    settings: &JobSettings,
    recognize: Recognize<'_>,
    stop: &AtomicBool,
    notifier: &mut dyn Notifier,
    progress: Option<&dyn Sink>,
    log: &dyn Log,
    report: &mut Report,
) {
    let Some(spool) = open_job(dir, settings, log, report) else {
        return;
    };
    let manifest = spool.manifest().clone();
    if manifest.info.origin == Origin::Manual {
        log.line(&format!(
            "recovery: {} was made by scand scan; it is left for its owner",
            dir.display()
        ));
        report.left_alone.push(dir.to_path_buf());
        return;
    }
    match manifest.state {
        JobState::Open => {}
        JobState::Published if !manifest.info.keep_spool => {
            clean_up(spool, dir, log, report);
            return;
        }
        state => {
            log.line(&format!(
                "recovery: {} is {}; it is left as it is",
                dir.display(),
                state.name()
            ));
            report.left_alone.push(dir.to_path_buf());
            return;
        }
    }
    if manifest.attempts >= MAX_ATTEMPTS {
        log.line(&format!(
            "recovery: {} is quarantined: processing it stopped the program {} times; \
             it is never retried automatically",
            dir.display(),
            manifest.attempts
        ));
        report.quarantined.push(dir.to_path_buf());
        return;
    }
    let Some(spool) = check_intent(spool, dir, log, report) else {
        return;
    };
    if spool.completed().count() == 0 {
        remove_empty(spool, dir, log, report);
        return;
    }
    log.line(&format!(
        "recovery: finishing job {} (phase {})",
        manifest.job_id,
        manifest.phase.name()
    ));
    let acquired = Acquired {
        end: match manifest.phase {
            Phase::Scanned => ScanEnd::Complete,
            // The program died during the scan, or the scan failed: either
            // way the document is incomplete.
            Phase::Scanning | Phase::Failed => ScanEnd::Failed(Failure::Interrupted),
        },
        scanner: ScannerStatus {
            link: Link::Lost,
            feeder: None,
        },
        warnings: Vec::new(),
        feed: None,
    };
    // A display generation of its own only for a document that is now
    // processed: not for one its failure policy only keeps, nor at a stop
    // (processing would leave it at once).
    let kept = kept_by_policy(&acquired.end, manifest.info.on_failure);
    let tracker = if kept || stop.load(Ordering::SeqCst) {
        Tracker::off()
    } else {
        Tracker::start_if(progress, Kind::Recovery)
    };
    // Reading, with the sheets the reopened manifest pairs.
    tracker.resuming(&spool.manifest().sides);
    let job_settings = Settings {
        stop: Some(stop),
        progress: Some(&tracker),
        ..settings.recovery_settings(&manifest.info, f64::from(manifest.params.dpi))
    };
    let mut lines = LineLog::new(log);
    let result = finish(
        spool,
        acquired,
        &job_settings,
        recognize,
        &NoSuggestion,
        manifest.started,
        &mut lines,
    );
    drop(lines);
    // Ended (and sealed) before the next document begins.
    tracker.end_result(&result);
    log.line(&format!("recovery: {}", summarise(&result)));
    tell(&result, notifier);
    report.recovered.push(Recovered {
        job_dir: dir.to_path_buf(),
        result,
    });
}

/// The notices of a recovered job: the full notice of its document or of
/// its failure, and its failure-only notice if it needs attention
/// ([`notify::attention`]; a stopped attempt is paused, not failed).
fn tell(result: &JobResult, notifier: &mut dyn Notifier) {
    // Whether a full notice tells this outcome (full mode shows it alone).
    let covered = match &result.document {
        Document::Published {
            path,
            pages,
            incomplete,
            model_named,
        } => {
            notifier.notify(&Notice::Recovered {
                name: path
                    .file_name()
                    .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
                pages: *pages,
                incomplete: *incomplete,
                model_named: *model_named,
            });
            true
        }
        Document::NotPublished(NoDocument::Failed(_) | NoDocument::VisionTimeout(_)) => {
            notifier.notify(&Notice::RecoveryFailed);
            true
        }
        Document::NotPublished(_) => false,
    };
    if let Some(what) = notify::attention(result) {
        notifier.notify(&Notice::Attention {
            what,
            blocked: false,
            covered,
        });
    }
}

#[cfg(test)]
mod tests;
