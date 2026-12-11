//! The real job runner: one job on its own thread, and the job's body.
//!
//! One job at a time is structural: [`ThreadJobs`] owns its one running slot,
//! and [`ThreadJobs::start`] refuses ([`StartError::Busy`]) while the slot is
//! taken. The state machine's `Scanning` state prevents a second start as
//! well; this is the second lock.
//!
//! # Stopping
//!
//! A stop request (the daemon's stop flag) never interrupts the scan: the
//! scanner must be released cleanly, and a half-fed sheet is the worst thing
//! to leave in it. The job checks the flag once the scan is over and the
//! pages are on disk. If it is set and there are pages, the job ends with
//! [`JobEnd::Interrupted`] and leaves the spool for start-up recovery
//! ([`super::recover`]): that is quick, and the next start finishes the
//! document (a job left this way does not first ask the scanner its name for
//! the file's "Where from", see [`crate::scan::scanner_name`]; the recovered
//! document goes without). Processing itself checks the flag again at each phase boundary
//! (before the blank check, before recognition, before publishing) and
//! leaves the spool for the next start when it is set.
//!
//! # Limits
//!
//! Before the scanner is contacted the spool's filesystem must have the
//! configured free space; during the scan the spool enforces the byte, side,
//! deadline and free-space limits ([`crate::spool::SpoolLimits`]). A limit
//! ends the scan cleanly (the scanner is released) as a device failure, with
//! the completed sides kept.

use std::io::{self, Read, Write};
use std::net::SocketAddr;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, TryRecvError};
use std::thread::{Builder, JoinHandle};
use std::time::Duration;

use chrono::{DateTime, FixedOffset};

use super::{JobEnd, JobRunner, JobTarget, Log, StartError};
use crate::bleed;
use crate::esci2::session::{ScanLimits, sleep_idle};
use crate::namegen::NameModel;
use crate::orient;
use crate::pageimage;
use crate::pipeline::cli::{Recognize, vision_recognize_until};
use crate::reader::Reader;
use crate::scan::acquire::{Acquired, acquire, scan_params};
use crate::scan::cli::{check_out_dir, connect_addr, create_spool};
use crate::scan::job::{BlankCheck, OnFailure, Settings, finish};
use crate::scan::name::{NoSuggestion, local_now};
use crate::scan::outcome::{
    Document, Failure, JobResult, Link, NoDocument, ScanEnd, ScannerStatus, SpoolFate,
};
use crate::scan::scanner_name::{self, Named};
use crate::spool::{FreeSpace, JobInfo, JobParams, Origin, Phase, SpoolLimits};
use crate::tiebreak::Context;
use crate::trigger::Feeder;

/// Everything a job needs from the configuration. One field per setting, so
/// the switches are separate booleans.
#[allow(clippy::struct_excessive_bools)]
pub struct JobSettings {
    pub out_dir: PathBuf,
    pub spool_dir: PathBuf,
    pub dpi: u32,
    pub keep_spool: bool,
    pub on_failure: OnFailure,
    pub blank_threshold: f64,
    pub blank_check: BlankCheck,
    pub workers: usize,
    pub strict: bool,
    pub readers: Vec<Box<dyn Reader>>,
    pub tiebreaks: Vec<Box<dyn Reader>>,
    pub tiebreak_context: Context,
    /// Ask the tiebreaker about lone omissions (`tiebreak_omissions`).
    pub tiebreak_omissions: bool,
    /// What to do about each page's orientation (`orientation`).
    pub orientation: orient::Setting,
    /// Add the words Vision missed (`recover_missed`).
    pub recover_missed: bool,
    /// Remove the bleed-through of a sheet's other side (`bleed_through`).
    pub bleed_through: bleed::Setting,
    /// How each page's picture is stored in the PDF (`pdf_images`).
    pub pdf_images: pageimage::Level,
    /// How the inks of layered pages draw the edges of strokes
    /// (`pdf_edges`).
    pub pdf_edges: pageimage::Edge,
    /// The reader of the drawn page pictures for the reading check: Vision
    /// ([`pageimage::verify::read_by_vision`]), or a fake in tests.
    pub read_drawings: pageimage::ReadDrawings<'static>,
    /// The model that writes document titles (`name_model`), if any.
    pub name_model: Option<NameModel>,
    /// The acquisition budgets (bytes, sides, deadline, free space).
    pub limits: SpoolLimits,
}

impl JobSettings {
    /// The settings in the form `scan::job::finish` takes. Never shows
    /// document text.
    #[must_use]
    pub fn scan_settings(&self, dpi: f64) -> Settings<'_> {
        Settings {
            out_dir: &self.out_dir,
            name: None,
            keep_spool: self.keep_spool,
            on_failure: self.on_failure,
            blank_threshold: self.blank_threshold,
            blank_check: self.blank_check,
            dpi,
            workers: self.workers,
            readers: &self.readers,
            tiebreaks: &self.tiebreaks,
            tiebreak_context: self.tiebreak_context,
            tiebreak_omissions: self.tiebreak_omissions,
            orientation: self.orientation,
            recover_missed: self.recover_missed,
            bleed_through: self.bleed_through,
            pdf_images: self.pdf_images,
            pdf_edges: self.pdf_edges,
            read_drawings: self.read_drawings,
            strict: self.strict,
            show_text: false,
            name_model: self.name_model.as_ref(),
            stop: None,
        }
    }

    /// The settings for a job recovered from the spool: its own recorded
    /// destination, name and policies, and this program's processing
    /// settings, without the name model. A recovered job publishes under the
    /// base name it recorded (used exactly), or, if it recorded none, the
    /// default name; it never asks a model.
    #[must_use]
    pub fn recovery_settings<'a>(&'a self, info: &'a JobInfo, dpi: f64) -> Settings<'a> {
        Settings {
            out_dir: &info.out_dir,
            name: info.name.as_deref(),
            keep_spool: info.keep_spool,
            on_failure: info.on_failure,
            name_model: None,
            ..self.scan_settings(dpi)
        }
    }

    /// The record a new daemon job starts with.
    #[must_use]
    pub fn job_info(&self) -> JobInfo {
        JobInfo {
            origin: Origin::Daemon,
            out_dir: self.out_dir.clone(),
            name: None,
            on_failure: self.on_failure,
            keep_spool: self.keep_spool,
        }
    }
}

/// How a job reaches the outside world: tests supply fakes.
pub struct JobHooks<'a, C> {
    pub connect: C,
    /// The scanner's make and model for the file's `kMDItemWhereFroms`, asked
    /// after the scan, in a session of its own (see [`scanner_name`]);
    /// production: [`scanner_name::lookup_addr`].
    pub scanner_name: &'a dyn Fn(SocketAddr) -> Named,
    pub recognize: Recognize<'a>,
    pub now: &'a dyn Fn() -> DateTime<FixedOffset>,
    pub idle: &'a mut dyn FnMut(),
    /// How the spool's free space is measured (`None`: the filesystem's).
    pub free_space: Option<FreeSpace>,
}

/// Lines written to a writer become log lines (`finish` reports its progress
/// to a [`Write`]).
pub(super) struct LineLog<'a> {
    log: &'a dyn Log,
    partial: Vec<u8>,
}

impl<'a> LineLog<'a> {
    pub(super) fn new(log: &'a dyn Log) -> Self {
        Self {
            log,
            partial: Vec::new(),
        }
    }
}

impl Write for LineLog<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        for &b in bytes {
            if b == b'\n' {
                self.emit();
            } else {
                self.partial.push(b);
            }
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl LineLog<'_> {
    fn emit(&mut self) {
        let text = String::from_utf8_lossy(&self.partial);
        let text: String = text.chars().filter(|c| !c.is_control()).collect();
        if !text.is_empty() {
            self.log.line(&text);
        }
        self.partial.clear();
    }
}

impl Drop for LineLog<'_> {
    fn drop(&mut self) {
        self.emit();
    }
}

/// A result for a job that ended before it reached the scanner.
fn not_started(why: String) -> JobResult {
    JobResult {
        job_id: String::new(),
        scan: ScanEnd::Failed(Failure::NotStarted(why)),
        // The scanner was not asked anything: the caller must look.
        scanner: ScannerStatus {
            link: Link::Up,
            feeder: None,
        },
        sides_scanned: 0,
        blank_dropped: Vec::new(),
        show_through_dropped: Vec::new(),
        document: Document::NotPublished(NoDocument::NothingScanned),
        spool: SpoolFate::Removed,
        warnings: Vec::new(),
    }
}

/// The job body: set up, connect, scan, and (unless `stop` is set once the
/// scan is on disk) process and publish.
pub fn run_job<C, T>(
    settings: &JobSettings,
    stop: &AtomicBool,
    target: &JobTarget,
    hooks: JobHooks<'_, C>,
    log: &dyn Log,
) -> JobEnd
where
    C: FnOnce(SocketAddr) -> io::Result<T>,
    T: Read + Write,
{
    let started = (hooks.now)();
    let done = |result: JobResult| JobEnd::Done(Box::new(result));

    // What can be checked without the scanner, before the scanner: a Desktop
    // permission prompt comes now, not after a scan.
    if let Err(why) = check_out_dir(&settings.out_dir) {
        log.line(&format!("the job cannot start: {why}"));
        return done(not_started(why));
    }
    let para = scan_params(settings.dpi);
    let mut spool = match create_spool(
        &settings.spool_dir,
        started,
        JobParams::from_para(&para),
        &settings.job_info(),
        settings.limits,
    ) {
        Ok(spool) => spool,
        Err(e) => {
            let why = format!("cannot create the job spool: {e}");
            log.line(&format!("the job cannot start: {why}"));
            return done(not_started(why));
        }
    };
    let JobHooks {
        connect,
        scanner_name: ask_name,
        recognize,
        idle,
        free_space,
        ..
    } = hooks;
    if let Some(probe) = free_space {
        spool.set_free_space(probe);
    }
    // The free-space floor, before the scanner is asked for anything.
    if let Err(limit) = spool.check_free() {
        let why = limit.to_string();
        log.line(&format!("the job cannot start: {why}"));
        if let Err(e) = spool.remove() {
            log.line(&format!("the empty job spool could not be removed: {e}"));
        }
        return done(not_started(why));
    }
    log.line(&format!(
        "job {}: connecting to the scanner",
        spool.manifest().job_id
    ));

    let acquired = match connect(target.addr) {
        Err(e) => {
            let failure = Failure::Unreachable(e.kind());
            let _ = spool.set_phase(Phase::Failed, Some(failure.kind()));
            Acquired {
                end: ScanEnd::Failed(failure),
                scanner: ScannerStatus {
                    link: Link::Lost,
                    feeder: None,
                },
                warnings: Vec::new(),
            }
        }
        Ok(io) => acquire(io, &mut spool, &para, ScanLimits::default(), &mut *idle),
    };

    // Told to stop while the scan ran: the scan is done and the scanner is
    // released. Leave processing for the next start.
    if stop.load(Ordering::SeqCst) && spool.completed().count() > 0 {
        let dir = spool.dir().to_path_buf();
        drop(spool);
        log.line(&format!(
            "the daemon is stopping: {} is left for start-up recovery",
            dir.display()
        ));
        return JobEnd::Interrupted { spool: dir };
    }

    // The scanner is released. Only now, and only for a job with something to
    // publish, it is asked what it is, in a session of its own: best effort,
    // once per process, and nothing about the job changes if it fails. (A job
    // left for start-up recovery does not wait for it: its file has no
    // "Where from".)
    scanner_name::learn(
        &mut spool,
        &acquired.end,
        settings.on_failure,
        || ask_name(target.addr),
        &mut |line| log.line(line),
    );

    let mut lines = LineLog::new(log);
    let job_settings = Settings {
        stop: Some(stop),
        ..settings.scan_settings(f64::from(settings.dpi))
    };
    let result = finish(
        spool,
        acquired,
        &job_settings,
        recognize,
        &NoSuggestion,
        started,
        &mut lines,
    );
    drop(lines);
    done(result)
}

/// The function a job thread runs.
pub type JobFn = Arc<dyn Fn(&JobTarget) -> JobEnd + Send + Sync>;

/// The production job: the real scanner connection, Apple Vision and the
/// system clock.
#[must_use]
pub fn real_job(settings: Arc<JobSettings>, stop: Arc<AtomicBool>, log: Arc<dyn Log>) -> JobFn {
    Arc::new(move |target| {
        // Before the scan, never during one: if the executable or Vision's
        // model cache changed since the last check, check again (a failed
        // check restarts the daemon, which repairs); a model that failed its
        // check refuses the job, and the paper stays in the feeder.
        let gate = {
            let mut lines = LineLog::new(&*log);
            crate::vision::health::before_job(&mut lines)
        };
        if let Err(damaged) = gate {
            return JobEnd::Done(Box::new(not_started(damaged.to_string())));
        }
        let mut idle = sleep_idle;
        // Vision stops reading when the daemon is asked to stop.
        let recognize = |images: &[Vec<u8>]| vision_recognize_until(images, &stop);
        run_job(
            &settings,
            &stop,
            target,
            JobHooks {
                connect: connect_addr,
                scanner_name: &scanner_name::lookup_addr,
                recognize: &recognize,
                now: &local_now,
                idle: &mut idle,
                free_space: None,
            },
            &*log,
        )
    })
}

struct Running {
    rx: Receiver<JobEnd>,
    handle: JoinHandle<()>,
}

/// Runs [`JobFn`]s on threads, one at a time.
pub struct ThreadJobs {
    job: JobFn,
    running: Option<Running>,
}

impl ThreadJobs {
    #[must_use]
    pub fn new(job: JobFn) -> Self {
        Self { job, running: None }
    }

    /// The end of a job whose thread ended without sending one.
    fn lost_end() -> JobEnd {
        JobEnd::Done(Box::new(JobResult {
            scan: ScanEnd::Failed(Failure::Protocol(
                "internal error: the job thread ended without a result".to_owned(),
            )),
            ..not_started(String::new())
        }))
    }

    /// Collect a finished job: join its thread and free the slot.
    fn take(&mut self, end: Option<JobEnd>) -> JobEnd {
        if let Some(running) = self.running.take() {
            let _ = running.handle.join();
        }
        end.unwrap_or_else(Self::lost_end)
    }
}

impl JobRunner for ThreadJobs {
    fn start(&mut self, target: &JobTarget) -> Result<(), StartError> {
        if self.running.is_some() {
            return Err(StartError::Busy);
        }
        let (tx, rx) = mpsc::channel();
        let job = Arc::clone(&self.job);
        let target = *target;
        let handle = Builder::new()
            .name("scand-job".to_owned())
            .spawn(move || {
                let end = catch_unwind(AssertUnwindSafe(|| job(&target))).unwrap_or_else(|_| {
                    JobEnd::Done(Box::new(JobResult {
                        scan: ScanEnd::Failed(Failure::Protocol(
                            "internal error: the job thread panicked".to_owned(),
                        )),
                        // Whatever the scanner was doing is unknown: the
                        // caller must look.
                        ..not_started(String::new())
                    }))
                });
                let _ = tx.send(end);
            })
            .map_err(|e| StartError::Spawn(e.kind()))?;
        self.running = Some(Running { rx, handle });
        Ok(())
    }

    fn try_result(&mut self) -> Option<JobEnd> {
        let received = self.running.as_ref()?.rx.try_recv();
        match received {
            Ok(end) => Some(self.take(Some(end))),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(self.take(None)),
        }
    }

    fn is_busy(&self) -> bool {
        self.running.is_some()
    }

    fn wait(&mut self, bound: Duration) -> Option<JobEnd> {
        let received = self.running.as_ref()?.rx.recv_timeout(bound);
        match received {
            Ok(end) => Some(self.take(Some(end))),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => Some(self.take(None)),
        }
    }
}

/// `--observe-only`: a job that is "started" and ends at once with the
/// feeder found empty, without touching the scanner.
#[derive(Default)]
pub struct ObserveJobs {
    pending: bool,
    started: usize,
}

impl ObserveJobs {
    /// How many jobs the state machine asked for (none was run).
    #[must_use]
    pub fn asked(&self) -> usize {
        self.started
    }
}

impl JobRunner for ObserveJobs {
    fn start(&mut self, _target: &JobTarget) -> Result<(), StartError> {
        if self.pending {
            return Err(StartError::Busy);
        }
        self.pending = true;
        self.started += 1;
        Ok(())
    }

    fn try_result(&mut self) -> Option<JobEnd> {
        if !std::mem::take(&mut self.pending) {
            return None;
        }
        Some(JobEnd::Done(Box::new(JobResult {
            job_id: "observe-only".to_owned(),
            scan: ScanEnd::EmptyFeeder,
            scanner: ScannerStatus {
                link: Link::Up,
                feeder: Some(Feeder::Empty),
            },
            ..not_started(String::new())
        })))
    }

    fn is_busy(&self) -> bool {
        self.pending
    }

    fn wait(&mut self, _bound: Duration) -> Option<JobEnd> {
        self.try_result()
    }
}

#[cfg(test)]
mod tests;
