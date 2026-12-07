//! Start-up recovery (`DESIGN.md` "Failure rules": "Scanned pages are never
//! lost. The spool stays until the PDF is saved. At start-up, the daemon
//! finishes any job left in the spool and reports it.").
//!
//! [`recover`] looks at every job directory under the spool root:
//!
//! * a manifest that cannot be read: left in place and reported by path only
//!   (nothing of its text is repeated);
//! * a job another process holds open (its directory lock is taken: a
//!   `scand scan` that is running right now): left alone;
//! * a manifest with a `published` path: already done, left alone (it is
//!   there because `--keep-spool` or a failed removal);
//! * no completed side: nothing to lose, the directory is removed;
//! * otherwise sides were scanned and nothing was published: the sides are
//!   processed and published exactly like a job's, and the document is marked
//!   incomplete when the scan phase did not complete (`scanning`: the program
//!   died during it; `failed`).

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use super::jobs::{JobSettings, LineLog};
use super::{Log, summarise};
use crate::notify::{Notice, Notifier};
use crate::pipeline::cli::Recognize;
use crate::scan::acquire::Acquired;
use crate::scan::job::finish;
use crate::scan::name::NoSuggestion;
use crate::scan::outcome::{
    Document, Failure, JobResult, Link, NoDocument, ScanEnd, ScannerStatus,
};
use crate::spool::{Phase, Spool, SpoolError};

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
    /// Job directories with no readable manifest, left as they are.
    pub unreadable: Vec<PathBuf>,
    /// Jobs held open by another process, left alone.
    pub live: Vec<PathBuf>,
    /// Jobs already published, left alone.
    pub already_published: usize,
    /// Jobs with no completed side, removed.
    pub empty_removed: usize,
}

/// Finish the jobs left in `spool_root`. See the module documentation.
pub fn recover(
    spool_root: &Path,
    settings: &JobSettings,
    recognize: Recognize<'_>,
    stop: &AtomicBool,
    notifier: &mut dyn Notifier,
    log: &dyn Log,
) -> Report {
    let mut report = Report::default();
    let entries = match fs::read_dir(spool_root) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return report,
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
        .filter(|entry| {
            entry.file_type().is_ok_and(|t| t.is_dir())
                && !entry.file_name().to_string_lossy().starts_with('.')
        })
        .map(|entry| entry.path())
        .collect();
    // Job names are start times: the oldest job first.
    dirs.sort();
    for dir in dirs {
        if stop.load(Ordering::SeqCst) {
            log.line("recovery: stopping; the jobs not yet looked at wait for the next start");
            break;
        }
        recover_one(&dir, settings, recognize, notifier, log, &mut report);
    }
    if !(report.recovered.is_empty()
        && report.unreadable.is_empty()
        && report.live.is_empty()
        && report.already_published == 0
        && report.empty_removed == 0)
    {
        log.line(&format!(
            "recovery: {} finished, {} unreadable, {} running, {} already published, {} empty removed",
            report.recovered.len(),
            report.unreadable.len(),
            report.live.len(),
            report.already_published,
            report.empty_removed
        ));
    }
    report
}

fn recover_one(
    dir: &Path,
    settings: &JobSettings,
    recognize: Recognize<'_>,
    notifier: &mut dyn Notifier,
    log: &dyn Log,
    report: &mut Report,
) {
    let spool = match Spool::open(dir) {
        Ok(spool) => spool,
        Err(SpoolError::Locked(_)) => {
            log.line(&format!(
                "recovery: {} is in use by a running job; left alone",
                dir.display()
            ));
            report.live.push(dir.to_path_buf());
            return;
        }
        Err(_) => {
            // Nothing of the manifest is repeated: the path is enough.
            log.line(&format!(
                "recovery: cannot read the job at {}; it is left as it is",
                dir.display()
            ));
            report.unreadable.push(dir.to_path_buf());
            return;
        }
    };
    let manifest = spool.manifest().clone();
    if manifest.published.is_some() {
        log.line(&format!(
            "recovery: job {} is already published; left alone",
            manifest.job_id
        ));
        report.already_published += 1;
        return;
    }
    if spool.completed().count() == 0 {
        match spool.remove() {
            Ok(()) => {
                log.line(&format!(
                    "recovery: job {} holds no scanned page; removed",
                    manifest.job_id
                ));
                report.empty_removed += 1;
            }
            Err(e) => log.line(&format!(
                "recovery: job {} holds no scanned page, but cannot be removed ({e})",
                manifest.job_id
            )),
        }
        return;
    }
    log.line(&format!(
        "recovery: finishing job {} (phase {})",
        manifest.job_id,
        match manifest.phase {
            Phase::Scanning => "scanning",
            Phase::Scanned => "scanned",
            Phase::Failed => "failed",
        }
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
    };
    let mut lines = LineLog::new(log);
    let result = finish(
        spool,
        acquired,
        &settings.scan_settings(f64::from(manifest.params.dpi)),
        recognize,
        &NoSuggestion,
        manifest.started,
        &mut lines,
    );
    drop(lines);
    log.line(&format!("recovery: {}", summarise(&result)));
    match &result.document {
        Document::Published {
            path,
            pages,
            incomplete,
        } => notifier.notify(&Notice::Recovered {
            name: path
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
            pages: *pages,
            incomplete: *incomplete,
        }),
        Document::NotPublished(NoDocument::Failed(_)) => notifier.notify(&Notice::RecoveryFailed),
        Document::NotPublished(_) => {}
    }
    report.recovered.push(Recovered {
        job_dir: dir.to_path_buf(),
        result,
    });
}

#[cfg(test)]
mod tests;
