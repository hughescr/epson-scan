//! `scand daemon`: notices the scanner, watches its feeder, and runs the scan
//! job at the right moment (`DESIGN.md` "Goal", "Trigger").
//!
//! * [`Daemon`] is the loop. It is pure in the sense that every outside thing
//!   is injected: a [`Clock`], a [`Discovery`] source, a [`StatusSource`], a
//!   [`JobRunner`], a [`Notifier`] and a [`Log`]. Tests drive it with a
//!   virtual clock and scripted timelines (the test-only `testkit` module).
//! * [`jobs`]: the real [`JobRunner`] (one job on its own thread; one at a
//!   time is structural) and the job body.
//! * [`recover`]: start-up recovery of spools an earlier run left behind.
//! * [`cli`]: the command line (`daemon`, `install-agent`, `uninstall-agent`).
//!
//! # Observations become events
//!
//! The loop polls eSCL status while the scanner is announced, every
//! [`Timing::poll`] while it answers and with exponential backoff up to
//! [`Timing::poll_max`] while it does not. A poll that answers gives the
//! feeder reading `Empty` or `Loaded`; an `AdfState` that is neither is
//! *unknown*: its literal is logged once and it changes nothing (it never
//! starts a scan, and it never ends a jam). Events fed to
//! [`trigger::step`](crate::trigger::step):
//!
//! * the first answer after absence: `ScannerAppeared(feeder)` (unknown is
//!   taken as `Empty`: a scan never starts on a reading that is not
//!   `Loaded`);
//! * a later answer that differs from the previous reading: `FeederLoaded`
//!   or `FeederEmpty`;
//! * [`Timing::max_failures`] failed polls in a row, or discovery withdrawing
//!   the announcement: `ScannerDisappeared`;
//! * the settle deadline passing on a poll that reads `Loaded`:
//!   `SettleExpired`;
//! * the job's [`JobResult::trigger_event`], with a fresh poll as its
//!   `polled` argument when the job is not certain of the scanner.

pub mod cli;
pub mod jobs;
pub mod recover;
#[cfg(test)]
pub(crate) mod testkit;

use std::collections::HashSet;
use std::fmt;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::discover::{Discovery, DiscoveryEvent, Endpoint};
use crate::escl::{AdfState, StatusSource, Target, sanitise_token};
use crate::notify::{Notice, Notifier};
use crate::scan::outcome::{Document, JobResult};
use crate::trigger::{
    Action, Actions, Event, Feeder, ScannerAfterJob, State, step as trigger_step,
};

/// The longest the loop sleeps at once: how late a stop request or a
/// finished job is noticed.
pub const TICK: Duration = Duration::from_millis(200);

/// Where log lines go. Lines carry states, events, timings, counts, paths and
/// protocol tokens, never document text.
pub trait Log: Send + Sync {
    /// One line, without a trailing newline.
    fn line(&self, text: &str);

    /// One state machine step. The default writes it as a line; a test
    /// collects them.
    fn step(&self, step: &Step) {
        self.line(&step.to_string());
    }
}

/// One step of the state machine, as the loop took it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step {
    /// The loop's time when the event was fed.
    pub at: Duration,
    pub from: State,
    pub event: Event,
    pub to: State,
    pub action: Actions,
}

impl fmt::Display for Step {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} + {:?} -> {:?}", self.from, self.event, self.to)?;
        if let Some(action) = self.action {
            write!(f, " [{action:?}]")?;
        }
        Ok(())
    }
}

/// Time, as the loop sees it.
pub trait Clock {
    /// Time since some fixed start; never goes back.
    fn now(&self) -> Duration;
    /// Wait for `d`.
    fn sleep(&mut self, d: Duration);
}

/// Where the scan job connects (ESC/I-2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobTarget {
    pub host: String,
    pub port: u16,
}

/// How a job thread ended.
#[derive(Debug)]
pub enum JobEnd {
    /// The job ran to an outcome.
    Done(Box<JobResult>),
    /// The daemon was told to stop after the scan was safely on disk: the
    /// scanner is released, the pages are in this spool directory, and
    /// processing was left for start-up recovery.
    Interrupted { spool: PathBuf },
}

/// Why a job did not start.
#[derive(Debug, PartialEq, Eq)]
pub enum StartError {
    /// A job is already running.
    Busy,
    /// The job's thread could not be created.
    Spawn(io::ErrorKind),
}

/// Runs scan jobs, one at a time.
pub trait JobRunner {
    /// Start a job on its own thread.
    ///
    /// # Errors
    /// [`StartError::Busy`] while another job runs.
    fn start(&mut self, target: &JobTarget) -> Result<(), StartError>;
    /// The running job's end, if it has ended (taken: asked once).
    fn try_result(&mut self) -> Option<JobEnd>;
    /// Whether a job is running (started and not yet taken).
    fn is_busy(&self) -> bool;
    /// Wait up to `bound` for the running job to end.
    fn wait(&mut self, bound: Duration) -> Option<JobEnd>;
}

/// The loop's timing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Timing {
    /// The settle delay (`DESIGN.md` "a few seconds, configurable").
    pub settle: Duration,
    /// The status poll interval while the scanner answers.
    pub poll: Duration,
    /// The longest backoff between polls that fail.
    pub poll_max: Duration,
    /// Failed polls in a row that mean the scanner is gone.
    pub max_failures: u32,
    /// How long a stop waits for a running job.
    pub shutdown_wait: Duration,
}

impl Default for Timing {
    fn default() -> Self {
        Self {
            settle: Duration::from_secs(5),
            poll: Duration::from_secs(2),
            poll_max: Duration::from_secs(30),
            max_failures: 3,
            shutdown_wait: Duration::from_secs(600),
        }
    }
}

/// What the loop is made of.
pub struct Parts<'a> {
    pub clock: &'a mut dyn Clock,
    pub discovery: &'a mut dyn Discovery,
    pub status: &'a mut dyn StatusSource,
    pub jobs: &'a mut dyn JobRunner,
    pub notifier: &'a mut dyn Notifier,
    pub log: &'a dyn Log,
}

/// What became of a job that was running when the loop stopped.
#[derive(Debug, PartialEq, Eq)]
pub enum Shutdown {
    /// No job was running.
    NoJob,
    /// The job ended within the wait.
    JobFinished,
    /// The job stopped after its scan; the spool is left for recovery.
    JobInterrupted(PathBuf),
    /// The wait ran out with the job still running.
    WaitExpired,
}

/// How the loop ended.
#[derive(Debug, PartialEq, Eq)]
pub struct Outcome {
    pub state: State,
    pub shutdown: Shutdown,
}

/// What the latest status poll said.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LastPoll {
    /// Nothing polled yet (or the announcement was withdrawn since).
    None,
    /// The scanner did not answer.
    Failed,
    /// It answered, with an `AdfState` that is no feeder reading.
    Unknown,
    /// It answered `Empty` or `Loaded`.
    Known(Feeder),
}

/// A job end that waits for a fresh look at the scanner before the machine
/// can hear of it.
enum Pending {
    Result(Box<JobResult>),
    /// The job's thread could not be created.
    SpawnFailed,
}

impl Pending {
    fn after_job(&self) -> Option<ScannerAfterJob> {
        match self {
            Self::Result(result) => result.after_job(),
            Self::SpawnFailed => None,
        }
    }

    fn event(&self, polled: ScannerAfterJob) -> Event {
        match self {
            Self::Result(result) => result.trigger_event(polled),
            Self::SpawnFailed => Event::JobFailed(polled),
        }
    }
}

/// The most distinct unknown tokens logged in one run.
const MAX_LOGGED_TOKENS: usize = 32;

/// The loop.
// The flags are independent one-way latches (a log line was written, a
// deadline was polled, the scanner is present), not one state to model.
#[allow(clippy::struct_excessive_bools)]
pub struct Daemon<'a> {
    parts: Parts<'a>,
    timing: Timing,
    stop: &'a AtomicBool,
    observe_only: bool,
    /// The machine's state (`trigger::step` is the only thing that changes
    /// it).
    state: State,
    /// Where the scanner is announced (or `--host`), if it is.
    announced: Option<Endpoint>,
    /// Whether the machine has been told the scanner is there.
    present: bool,
    /// Status polls that failed in a row.
    failures: u32,
    /// When the next status poll is due; `None` while nothing is announced.
    next_poll: Option<Duration>,
    last_poll: LastPoll,
    /// The feeder as last told to the machine (the basis of change events).
    last_feeder: Option<Feeder>,
    /// When the settle timer runs out, while the machine is `Settling`.
    settle_deadline: Option<Duration>,
    /// The poll that checks the paper at the deadline has been made.
    deadline_polled: bool,
    pending: Option<Pending>,
    logged_tokens: HashSet<String>,
    logged_missing_adf: bool,
}

impl<'a> Daemon<'a> {
    #[must_use]
    pub fn new(parts: Parts<'a>, timing: Timing, stop: &'a AtomicBool) -> Self {
        Self {
            parts,
            timing,
            stop,
            observe_only: false,
            state: State::Absent,
            announced: None,
            present: false,
            failures: 0,
            next_poll: None,
            last_poll: LastPoll::None,
            last_feeder: None,
            settle_deadline: None,
            deadline_polled: false,
            pending: None,
            logged_tokens: HashSet::new(),
            logged_missing_adf: false,
        }
    }

    /// Observe-only mode: the state machine runs as usual, but a job's end
    /// changes nothing the loop remembers of the feeder, so paper that stays
    /// in the feeder is not "scanned" again and again.
    pub fn set_observe_only(&mut self, on: bool) {
        self.observe_only = on;
    }

    /// Run until the stop flag is set; then give a running job up to
    /// [`Timing::shutdown_wait`] to end.
    pub fn run(&mut self) -> Outcome {
        self.parts.log.line(&format!(
            "watching for the scanner: settle delay {:?}, status poll every {:?}{}",
            self.timing.settle,
            self.timing.poll,
            if self.observe_only {
                "; observe-only, no job will start"
            } else {
                ""
            }
        ));
        while !self.stop.load(Ordering::SeqCst) {
            self.tick();
            self.parts.clock.sleep(TICK);
        }
        self.parts.log.line("stopping");
        let shutdown = self.shut_down();
        Outcome {
            state: self.state,
            shutdown,
        }
    }

    /// One pass of the loop: what discovery says, what a job ended with,
    /// the status poll if it is due, the settle timer.
    fn tick(&mut self) {
        for event in self.parts.discovery.poll() {
            self.on_discovery(event);
        }
        if let Some(end) = self.parts.jobs.try_result() {
            self.on_job_end(end);
        }
        let now = self.parts.clock.now();
        if self.announced.is_some() && self.next_poll.is_some_and(|at| at <= now) {
            self.poll();
        }
        self.check_settle();
    }

    fn on_discovery(&mut self, event: DiscoveryEvent) {
        match event {
            DiscoveryEvent::Appeared(endpoint) => {
                self.parts
                    .log
                    .line(&format!("the scanner is announced at {endpoint}"));
                self.announced = Some(endpoint);
                // Read the feeder now, whether this is the first
                // announcement or a repeated one.
                self.next_poll = Some(self.parts.clock.now());
            }
            DiscoveryEvent::Disappeared => {
                self.parts.log.line("the scanner's announcement is gone");
                self.announced = None;
                self.next_poll = None;
                self.failures = 0;
                self.last_poll = LastPoll::None;
                self.go_absent();
                self.resolve_pending();
            }
        }
    }

    /// Tell the machine the scanner is gone, if it thinks it is there.
    fn go_absent(&mut self) {
        if self.present {
            self.present = false;
            self.last_feeder = None;
            self.feed(Event::ScannerDisappeared);
        }
    }

    /// The wait after `failures` failed polls in a row: the poll interval
    /// doubled for each failure after the first, up to the limit.
    fn backoff(&self) -> Duration {
        let doublings = self.failures.saturating_sub(1).min(16);
        self.timing
            .poll
            .saturating_mul(1 << doublings)
            .min(self.timing.poll_max)
    }

    /// One status poll, now.
    fn poll(&mut self) {
        let Some(endpoint) = self.announced.clone() else {
            return;
        };
        let now = self.parts.clock.now();
        let target = Target {
            host: endpoint.host,
            port: endpoint.escl_port,
        };
        match self.parts.status.status(&target) {
            Ok(status) => {
                self.failures = 0;
                self.next_poll = Some(now + self.timing.poll);
                self.on_answer(&status.adf);
            }
            Err(error) => {
                self.failures += 1;
                self.last_poll = LastPoll::Failed;
                self.next_poll = Some(now + self.backoff());
                self.parts.log.line(&format!(
                    "status poll failed ({} in a row): {error}",
                    self.failures
                ));
                if self.failures >= self.timing.max_failures {
                    self.go_absent();
                }
            }
        }
        self.resolve_pending();
    }

    /// The scanner answered a poll.
    fn on_answer(&mut self, adf: &AdfState) {
        match adf {
            AdfState::Unknown(token) => self.log_unknown(token),
            AdfState::Missing if !self.logged_missing_adf => {
                self.logged_missing_adf = true;
                self.parts
                    .log
                    .line("the status reply has no AdfState; it gives no feeder reading");
            }
            _ => {}
        }
        let feeder = adf.feeder();
        self.last_poll = feeder.map_or(LastPoll::Unknown, LastPoll::Known);
        if !self.present {
            // A scan never starts on a reading that is not `Loaded`.
            let feeder = feeder.unwrap_or(Feeder::Empty);
            self.present = true;
            self.last_feeder = Some(feeder);
            self.feed(Event::ScannerAppeared(feeder));
        } else if let Some(feeder) = feeder
            && self.last_feeder != Some(feeder)
        {
            self.last_feeder = Some(feeder);
            self.feed(match feeder {
                Feeder::Loaded => Event::FeederLoaded,
                Feeder::Empty => Event::FeederEmpty,
            });
        }
    }

    /// An `AdfState` this program does not know is a protocol token, not
    /// document text: its literal is logged, once.
    fn log_unknown(&mut self, token: &str) {
        let token = sanitise_token(token);
        if self.logged_tokens.len() < MAX_LOGGED_TOKENS && self.logged_tokens.insert(token.clone())
        {
            self.parts.log.line(&format!(
                "the scanner reports an AdfState this program does not know: {token}; \
                 it is taken as no feeder reading"
            ));
        }
    }

    /// Hand one event to the state machine and carry out its action.
    fn feed(&mut self, event: Event) {
        let now = self.parts.clock.now();
        let from = self.state;
        let (to, action) = trigger_step(from, event);
        self.state = to;
        self.parts.log.step(&Step {
            at: now,
            from,
            event,
            to,
            action,
        });
        if to != State::Settling {
            self.settle_deadline = None;
        }
        match action {
            Some(Action::StartSettleTimer) => {
                self.settle_deadline = Some(now + self.timing.settle);
                self.deadline_polled = false;
            }
            Some(Action::CancelSettleTimer) => self.settle_deadline = None,
            Some(Action::StartJob) => self.start_job(),
            Some(Action::Notify(reason)) => self.parts.notifier.notify(&Notice::Trigger(reason)),
            None => {}
        }
    }

    /// The settle timer: when it has run out and the latest poll read the
    /// paper as still there, the machine hears `SettleExpired`. If the
    /// latest poll cannot say (no answer, or an unknown value), the feeder is
    /// read once more at the deadline, and after that the first poll that
    /// reads `Loaded` ends the wait.
    fn check_settle(&mut self) {
        let Some(deadline) = self.settle_deadline else {
            return;
        };
        if self.state != State::Settling || self.parts.clock.now() < deadline {
            return;
        }
        if self.last_poll == LastPoll::Known(Feeder::Loaded) {
            self.feed(Event::SettleExpired);
        } else if !self.deadline_polled && self.announced.is_some() {
            self.deadline_polled = true;
            self.poll();
            self.check_settle();
        }
    }

    fn start_job(&mut self) {
        let now = self.parts.clock.now();
        let Some(endpoint) = self.announced.clone() else {
            self.parts
                .log
                .line("no job started: the scanner is not announced");
            self.hold(Pending::SpawnFailed);
            return;
        };
        if self.observe_only {
            self.parts
                .log
                .line("observe-only: a job would start here (no scanner contact is made)");
        }
        let target = JobTarget {
            host: endpoint.host,
            port: endpoint.esci2_port,
        };
        match self.parts.jobs.start(&target) {
            Ok(()) => {
                // The polls keep their rhythm from the moment the job starts.
                self.next_poll = Some(now + self.timing.poll);
                self.parts.log.line("job started");
            }
            Err(error) => {
                self.parts
                    .log
                    .line(&format!("the job could not be started ({error:?})"));
                self.hold(Pending::SpawnFailed);
            }
        }
    }

    fn on_job_end(&mut self, end: JobEnd) {
        match end {
            JobEnd::Done(result) => {
                self.report(&result);
                self.hold(Pending::Result(result));
            }
            JobEnd::Interrupted { spool } => {
                self.parts.log.line(&format!(
                    "the job stopped after its scan; the pages are in {} and start-up recovery finishes them",
                    spool.display()
                ));
            }
        }
    }

    /// Log what a job did and announce the document it published.
    fn report(&mut self, result: &JobResult) {
        self.parts.log.line(&summarise(result));
        if let Document::Published {
            path,
            pages,
            incomplete,
        } = &result.document
        {
            self.parts.notifier.notify(&Notice::Published {
                name: path
                    .file_name()
                    .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
                pages: *pages,
                incomplete: *incomplete,
            });
        }
    }

    /// A job ended: feed the machine as soon as the scanner's state is known.
    /// If the job is not certain of it, the scanner is polled now, and until
    /// a poll answers (or the scanner counts as gone) the machine waits.
    fn hold(&mut self, pending: Pending) {
        if let Some(certain) = pending.after_job() {
            self.finish(&pending, certain);
            return;
        }
        self.pending = Some(pending);
        if self.announced.is_some() {
            self.poll();
        } else {
            self.resolve_pending();
        }
    }

    /// Feed a held job end if a poll has settled what the scanner is.
    fn resolve_pending(&mut self) {
        if self.pending.is_none() {
            return;
        }
        let polled = if self.announced.is_none() {
            ScannerAfterJob::Gone
        } else {
            match self.last_poll {
                LastPoll::Known(feeder) => ScannerAfterJob::Present(feeder),
                // After a job that did not end well, a feeder the scanner
                // cannot call empty is taken as holding paper (a jam).
                LastPoll::Unknown => ScannerAfterJob::Present(Feeder::Loaded),
                LastPoll::Failed if self.failures >= self.timing.max_failures => {
                    ScannerAfterJob::Gone
                }
                LastPoll::Failed | LastPoll::None => return,
            }
        };
        if let Some(pending) = self.pending.take() {
            self.finish(&pending, polled);
        }
    }

    fn finish(&mut self, pending: &Pending, polled: ScannerAfterJob) {
        let event = pending.event(polled);
        let scanner = match event {
            Event::JobFinished(scanner) | Event::JobFailed(scanner) => scanner,
            _ => polled,
        };
        match scanner {
            ScannerAfterJob::Present(feeder) => {
                // Observe-only never scanned anything: its "job" says nothing
                // about the feeder, so paper that stays is not asked about
                // again and again.
                if !self.observe_only {
                    self.last_feeder = Some(feeder);
                }
            }
            ScannerAfterJob::Gone => {
                self.present = false;
                self.last_feeder = None;
            }
        }
        self.feed(event);
    }

    /// Stop: no more events. A running job gets up to
    /// [`Timing::shutdown_wait`] to end.
    fn shut_down(&mut self) -> Shutdown {
        if !self.parts.jobs.is_busy() {
            return Shutdown::NoJob;
        }
        self.parts.log.line(&format!(
            "a scan is running; waiting up to {:?} for it to end",
            self.timing.shutdown_wait
        ));
        match self.parts.jobs.wait(self.timing.shutdown_wait) {
            None => {
                self.parts
                    .log
                    .line("the scan is still running; leaving it (start-up recovery finishes any pages it leaves)");
                Shutdown::WaitExpired
            }
            Some(JobEnd::Interrupted { spool }) => {
                self.parts.log.line(&format!(
                    "the scan is on disk in {}; start-up recovery finishes it",
                    spool.display()
                ));
                Shutdown::JobInterrupted(spool)
            }
            Some(JobEnd::Done(result)) => {
                self.report(&result);
                Shutdown::JobFinished
            }
        }
    }
}

/// One log line for a finished job: counts, kinds and paths, never text.
pub(crate) fn summarise(result: &JobResult) -> String {
    use crate::scan::outcome::{NoDocument, ScanEnd};
    let scan = match &result.scan {
        ScanEnd::Complete => "complete".to_owned(),
        ScanEnd::EmptyFeeder => "the feeder was empty".to_owned(),
        ScanEnd::Failed(failure) => format!("failed ({})", failure.kind()),
    };
    let document = match &result.document {
        Document::Published {
            path,
            pages,
            incomplete,
        } => format!(
            "published {} ({pages} pages{})",
            path.display(),
            if *incomplete { ", incomplete" } else { "" }
        ),
        Document::NotPublished(NoDocument::NothingScanned) => "nothing to publish".to_owned(),
        Document::NotPublished(NoDocument::KeptByPolicy) => {
            "kept in the spool by policy".to_owned()
        }
        Document::NotPublished(NoDocument::AllBlank) => "every side was blank".to_owned(),
        Document::NotPublished(NoDocument::Failed(why)) => format!("not published: {why}"),
    };
    format!(
        "job {}: scan {scan}, {} sides, {} blank, {document}",
        result.job_id,
        result.sides_scanned,
        result.blank_dropped.len()
    )
}

#[cfg(test)]
mod tests;
