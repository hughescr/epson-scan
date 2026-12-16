//! `scand daemon`: notices the scanner, watches its feeder, and runs the scan
//! job at the right moment (`DESIGN.md` "Components", "Trigger").
//!
//! * [`Daemon`] is the loop. It is pure in the sense that every outside thing
//!   is injected: a [`Clock`], a [`Discovery`] source, a [`StatusSource`], a
//!   [`JobRunner`], a [`Notifier`] and a [`Log`]. Tests drive it with a
//!   virtual clock and scripted timelines (the test-only `testkit` module).
//! * [`process_jobs`]: the real [`JobRunner`]: each job runs in the job
//!   worker process ([`worker`], one job at a time), which loads what jobs
//!   need while a scan runs and ends once it has been idle for
//!   `idle_unload_seconds`, so that the daemon itself holds no model.
//! * [`jobs`]: the job body, and the observe-only runner.
//! * [`recover`]: start-up recovery of spools an earlier run left behind
//!   (run by the start-up worker).
//! * [`lease`]: the worker lease and the daemon lock in the spool folder.
//! * [`logfile`]: the log file, opened by the daemon, and its rotation.
//! * [`cli`]: the command line (`daemon`; the service is installed by
//!   [`crate::install`]).
//!
//! # Observations become events
//!
//! The loop polls eSCL status while the scanner is announced, every
//! [`Timing::poll`] while it answers and with exponential backoff up to
//! [`Timing::poll_max`] while it does not. A poll that answers gives the
//! feeder reading `Empty` or `Loaded`; an `AdfState` that is neither gives
//! no reading and changes nothing (it never starts a scan, and it never ends
//! a jam). `ScannerAdfProcessing` is known and not logged; a standard fault
//! value (`ScannerAdfJam`, `ScannerAdfHatchOpen`, ...) is known and logged in
//! plain words once per occurrence; any other value is *unknown* and its
//! literal is logged once. While a job runs and
//! [`Timing::poll_during_scan`] is false (a diagnostic), no status request
//! is made at all: the polls resume when the job's end is taken. Events fed to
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
//!   `SettleExpired`. The deadline is [`Timing::appear_settle`] after
//!   `ScannerAppeared(Loaded)` (zero: the same pass of the loop, so the job
//!   starts at once; the daemon's first answer counts as an appearance) and
//!   [`Timing::settle`] after `FeederLoaded` or a job that left paper;
//! * the job's [`JobResult::trigger_event`], with a fresh poll as its
//!   `polled` argument when the job is not certain of the scanner.
//!
//! # Where a job connects
//!
//! A job goes only to the address on which the latest successful status
//! poll verified the pinned certificate, on the configured ESC/I-2 port
//! (1865 unless set). A changed or withdrawn announcement clears that
//! address, so no job starts until the new one has proved the certificate.
//! This binds the job to the scanner's address; it does not authenticate
//! ESC/I-2, which is plaintext (see [`crate::discover`]). The first
//! certificate pinned is logged once on a line starting `ENROLLED`.
//!
//! Discovery may force an early poll at most once a second
//! ([`FORCED_POLL_SPACING`]), and the next poll is timed from when the
//! previous one ended. The stop flag is checked again just before a job is
//! dispatched.
//!
//! # Notices
//!
//! A published document is announced when its job's end is taken
//! ([`Notice::Published`]); the trigger's `Notify` action is
//! [`Notice::Trigger`] ([`Notice::TriggerDeferred`] for a job that only left
//! its processing for the next start, and for a dispatch the stop held
//! back). The one failure-only notice of a job's end ([`Notice::Attention`])
//! is sent once the machine has heard of that end, so it can say whether
//! the feeder must be emptied; a job end the machine never heard of before
//! the loop stopped is told without that, and so is the scan error of a job
//! that stopped after its scan ([`JobEnd::Interrupted`] with `failed`). It
//! says whether a full notice of the same outcome went out (`covered`).
//! Which of them reach Notification Centre is the notifier's affair
//! ([`crate::notify::notification`]).

pub mod cli;
pub mod jobs;
pub mod lease;
pub mod logfile;
#[cfg(test)]
mod measure;
pub mod process_jobs;
pub mod recover;
#[cfg(test)]
pub(crate) mod testkit;
pub mod worker;

use std::collections::HashSet;
use std::fmt;
use std::io;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::discover::{DEFAULT_ESCI2_PORT, Discovery, DiscoveryEvent, Endpoint};
use crate::escl::pin::to_hex;
use crate::escl::{AdfFault, AdfState, StatusSource, Target};

/// The least time between two polls that discovery forces.
pub const FORCED_POLL_SPACING: Duration = Duration::from_secs(1);
use crate::notify::{self, Attention, Notice, Notifier};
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

    /// A line another process of this program wrote to its log (the job
    /// worker's, already time-stamped), written as it is. The default logs
    /// it as a line of its own.
    fn relay(&self, text: &str) {
        self.line(text);
    }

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

/// Where the scan job connects (ESC/I-2): the numeric address whose eSCL
/// certificate was just verified against the pin, on the configured
/// ESC/I-2 port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobTarget {
    pub addr: SocketAddr,
}

/// How a job ended.
#[derive(Debug, PartialEq)]
pub enum JobEnd {
    /// The job ran to an outcome.
    Done(Box<JobResult>),
    /// The daemon was told to stop after the scan was safely on disk: the
    /// scanner is released, the pages are in this spool directory, and
    /// processing was left for start-up recovery. `failed`: the scan itself
    /// ended in an error (a jam, a lost connection) before the stop was
    /// seen, which still needs the owner's attention.
    Interrupted { spool: PathBuf, failed: bool },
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
    /// Called on every pass of the loop with the loop's time, before the
    /// job's end is looked for: the job worker is released here once it has
    /// been idle long enough ([`process_jobs`]). The default does nothing.
    fn tick(&mut self, now: Duration) {
        let _ = now;
    }
}

/// The loop's timing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Timing {
    /// The settle delay after paper is put into a scanner that is already
    /// on the network (`DESIGN.md` "Trigger"), and after a job that left
    /// paper in the feeder.
    pub settle: Duration,
    /// The settle delay after the scanner first appears with paper already
    /// loaded (the daemon's first answer included); zero starts the job at
    /// once.
    pub appear_settle: Duration,
    /// The status poll interval while the scanner answers.
    pub poll: Duration,
    /// Whether the status poll goes on while a job runs. False (a
    /// diagnostic) makes no status request from the moment a job starts
    /// until its end is taken.
    pub poll_during_scan: bool,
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
            settle: Duration::from_secs(2),
            appear_settle: Duration::ZERO,
            poll: Duration::from_secs(2),
            poll_during_scan: true,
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
    /// No job was running and the restart check said yes
    /// ([`Daemon::set_restart_when`]): the caller restarts the process.
    Restart,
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
    /// The job could not be dispatched (no verified address, no worker).
    SpawnFailed,
    /// No job was dispatched because the service is stopping: the machine
    /// hears a failed job, but the owner is not told of a failure.
    Stopping,
}

impl Pending {
    fn after_job(&self) -> Option<ScannerAfterJob> {
        match self {
            Self::Result(result) => result.after_job(),
            Self::SpawnFailed | Self::Stopping => None,
        }
    }

    fn event(&self, polled: ScannerAfterJob) -> Event {
        match self {
            Self::Result(result) => result.trigger_event(polled),
            Self::SpawnFailed | Self::Stopping => Event::JobFailed(polled),
        }
    }

    /// What the failure-only notice says of this end ([`notify::attention`]).
    fn attention(&self) -> Option<Attention> {
        match self {
            Self::Result(result) => notify::attention(result),
            Self::SpawnFailed => Some(Attention::CouldNotStart),
            Self::Stopping => None,
        }
    }

    /// Whether the job only left its processing for the next start
    /// ([`notify::is_deferral`]).
    fn is_deferral(&self) -> bool {
        matches!(self, Self::Result(result) if notify::is_deferral(result))
    }

    /// Whether the trigger's notice of this end is no failure and is not
    /// shown ([`Notice::TriggerDeferred`]): a deferral, or a dispatch the
    /// stop held back.
    fn quiet_trigger(&self) -> bool {
        matches!(self, Self::Stopping) || self.is_deferral()
    }

    /// Whether the end's document was announced ([`Daemon::report`]): a
    /// full notice of the outcome already went out.
    fn announced(&self) -> bool {
        matches!(self, Self::Result(result) if matches!(result.document, Document::Published { .. }))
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
    /// Where the scanner is announced (or `scanner_address`), if it is.
    announced: Option<Endpoint>,
    /// The status address on which the pinned certificate was last
    /// verified (cleared when the announcement changes or goes).
    verified: Option<SocketAddr>,
    /// The ESC/I-2 port jobs use.
    esci2_port: u16,
    /// When discovery last forced a poll (at most one a second).
    last_forced: Option<Duration>,
    /// The certificate fingerprint has been shown (observe-only).
    shown_fingerprint: bool,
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
    /// The feeder fault the latest answer reported and the log has told of:
    /// a fault is logged when it differs from this, so once per occurrence.
    /// Cleared by any answer without a fault and when the scanner goes.
    reported_fault: Option<AdfFault>,
    /// Whether the process should restart once no job runs (a Vision read
    /// was abandoned, see [`Daemon::set_restart_when`]).
    restart_when: Option<&'a dyn Fn() -> bool>,
    /// The restart waits for the feeder to be emptied (said once).
    logged_restart_wait: bool,
    /// The job end being fed is no failure ([`Pending::quiet_trigger`]): its
    /// trigger notice is [`Notice::TriggerDeferred`].
    feeding_deferral: bool,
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
            verified: None,
            esci2_port: DEFAULT_ESCI2_PORT,
            last_forced: None,
            shown_fingerprint: false,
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
            reported_fault: None,
            restart_when: None,
            logged_restart_wait: false,
            feeding_deferral: false,
        }
    }

    /// Ask `check` after every pass of the loop: once it says yes, and no
    /// job runs and the last job's end has been reported, the loop ends with
    /// [`Shutdown::Restart`]. Not while the machine is `Blocked` (paper a
    /// failed job left in the feeder): a new process would scan it, so the
    /// restart waits until the feeder was emptied.
    pub fn set_restart_when(&mut self, check: &'a dyn Fn() -> bool) {
        self.restart_when = Some(check);
    }

    /// Whether the loop ends now for a restart.
    fn restart_due(&mut self) -> bool {
        let Some(check) = self.restart_when else {
            return false;
        };
        if self.stop.load(Ordering::SeqCst)
            || self.parts.jobs.is_busy()
            || self.pending.is_some()
            || !check()
        {
            return false;
        }
        match self.state {
            State::Absent | State::Waiting | State::Settling => true,
            State::Scanning => false,
            State::Blocked => {
                if !self.logged_restart_wait {
                    self.logged_restart_wait = true;
                    self.parts.log.line(
                        "the daemon restarts once the feeder has been emptied: paper the failed \
                         job left in the feeder is scanned only after the feeder was emptied and \
                         loaded again",
                    );
                }
                false
            }
        }
    }

    /// Observe-only mode: the state machine runs as usual, but a job's end
    /// changes nothing the loop remembers of the feeder, so paper that stays
    /// in the feeder is not "scanned" again and again.
    pub fn set_observe_only(&mut self, on: bool) {
        self.observe_only = on;
    }

    /// The ESC/I-2 port jobs connect to (1865 unless configured).
    pub fn set_esci2_port(&mut self, port: u16) {
        self.esci2_port = port;
    }

    /// Run until the stop flag is set; then give a running job up to
    /// [`Timing::shutdown_wait`] to end.
    pub fn run(&mut self) -> Outcome {
        self.parts.log.line(&format!(
            "watching for the scanner: settle delay {:?} when the scanner appears with paper, \
             {:?} when paper is put into a scanner already online, status poll every {:?}{}{}",
            self.timing.appear_settle,
            self.timing.settle,
            self.timing.poll,
            if self.timing.poll_during_scan {
                ""
            } else {
                " (none while a job runs)"
            },
            if self.observe_only {
                "; observe-only, no job will start"
            } else {
                ""
            }
        ));
        while !self.stop.load(Ordering::SeqCst) {
            self.tick();
            if self.restart_due() {
                self.parts.log.line("stopping the loop to restart");
                return Outcome {
                    state: self.state,
                    shutdown: Shutdown::Restart,
                };
            }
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
        let now = self.parts.clock.now();
        self.parts.jobs.tick(now);
        if let Some(end) = self.parts.jobs.try_result() {
            self.on_job_end(end);
        }
        let now = self.parts.clock.now();
        // With `poll_during_scan` off, no status request is made while a job
        // runs. `next_poll` is left as it is, so the first poll after the
        // job's end is taken (just above) is due at once and is a poll like
        // any other; the gap counts as no failed poll.
        let suspended = !self.timing.poll_during_scan && self.parts.jobs.is_busy();
        if !suspended && self.announced.is_some() && self.next_poll.is_some_and(|at| at <= now) {
            self.poll();
        }
        self.check_settle();
    }

    fn on_discovery(&mut self, event: DiscoveryEvent) {
        match event {
            DiscoveryEvent::Appeared(endpoint) => {
                if self.announced != Some(endpoint) {
                    self.parts
                        .log
                        .line(&format!("the scanner is announced at {endpoint}"));
                    // A new address must prove the pinned certificate
                    // before a job may go to it.
                    self.verified = None;
                }
                self.announced = Some(endpoint);
                // Read the feeder soon, whether this is the first
                // announcement or a repeated one: at most one poll a second
                // is forced by discovery, however busy the network is.
                let now = self.parts.clock.now();
                let earliest = self.last_forced.map_or(now, |at| at + FORCED_POLL_SPACING);
                let at = now.max(earliest);
                if self.next_poll.is_none_or(|due| due > at) {
                    self.next_poll = Some(at);
                    self.last_forced = Some(at);
                }
            }
            DiscoveryEvent::Disappeared => {
                self.parts.log.line("the scanner's announcement is gone");
                self.announced = None;
                self.verified = None;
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
        // A scanner that comes back is a new occurrence of any fault.
        self.reported_fault = None;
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
        let Some(endpoint) = self.announced else {
            return;
        };
        let target = Target {
            addr: endpoint.status,
        };
        let polled = self.parts.status.status(&target);
        // The next poll is timed from when this one ended, so a slow peer
        // cannot make the polls run back to back.
        let now = self.parts.clock.now();
        match polled {
            Ok(status) => {
                self.failures = 0;
                self.next_poll = Some(now + self.timing.poll);
                self.verified = Some(endpoint.status);
                if let Some(fingerprint) = self.parts.status.take_enrolment() {
                    self.parts.log.line(&format!(
                        "ENROLLED: the scanner's certificate is now pinned: sha256 {} at {} \
                         (to enrol another certificate, delete the pin file)",
                        to_hex(&fingerprint),
                        endpoint.status
                    ));
                    self.shown_fingerprint = true;
                }
                if self.observe_only
                    && !self.shown_fingerprint
                    && let Some(fingerprint) = self.parts.status.verified_fingerprint()
                {
                    self.shown_fingerprint = true;
                    self.parts.log.line(&format!(
                        "observe-only: the scanner at {} presents certificate sha256 {}",
                        endpoint.status,
                        to_hex(&fingerprint)
                    ));
                }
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
        let fault = match adf {
            AdfState::Fault(fault) => Some(*fault),
            _ => None,
        };
        if fault != self.reported_fault {
            if let Some(fault) = fault {
                self.parts
                    .log
                    .line(&format!("the scanner reports {}", fault.describe()));
            }
            self.reported_fault = fault;
        }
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
        // The parser keeps unknown tokens already rendered (`render_untrusted`).
        let token = token.to_owned();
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
                // The scanner's appearance with paper waits `appear_settle`;
                // paper put in later (or left after a job) waits `settle`.
                let delay = if matches!(event, Event::ScannerAppeared(_)) {
                    self.timing.appear_settle
                } else {
                    self.timing.settle
                };
                self.settle_deadline = Some(now + delay);
                self.deadline_polled = false;
            }
            Some(Action::CancelSettleTimer) => self.settle_deadline = None,
            Some(Action::StartJob) => self.start_job(),
            Some(Action::Notify(reason)) => self.parts.notifier.notify(&if self.feeding_deferral {
                Notice::TriggerDeferred(reason)
            } else {
                Notice::Trigger(reason)
            }),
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
        if self.stop.load(Ordering::SeqCst) {
            self.parts
                .log
                .line("no job started: the service is stopping");
            self.hold(Pending::Stopping);
            return;
        }
        let Some(verified) = self.verified else {
            self.parts.log.line(
                "no job started: no address has a verified certificate (the scanner is not announced, or its address changed)",
            );
            self.hold(Pending::SpawnFailed);
            return;
        };
        if self.observe_only {
            self.parts
                .log
                .line("observe-only: a job would start here (no scanner contact is made)");
        }
        let mut addr = verified;
        addr.set_port(self.esci2_port);
        let target = JobTarget { addr };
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
            JobEnd::Interrupted { spool, failed } => {
                self.parts.log.line(&format!(
                    "the job stopped after its scan; the pages are in {} and start-up recovery finishes them",
                    spool.display()
                ));
                self.attend_interrupted(failed);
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
            model_named,
        } = &result.document
        {
            self.parts.notifier.notify(&Notice::Published {
                name: path
                    .file_name()
                    .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
                pages: *pages,
                incomplete: *incomplete,
                model_named: *model_named,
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
        let from = self.state;
        let quiet = pending.quiet_trigger();
        // Whether the machine's step sends the trigger's notice, shown in
        // full mode (the step is a pure function; `feed` takes it again).
        let trigger_shown =
            !quiet && matches!(trigger_step(from, event), (_, Some(Action::Notify(_))));
        self.feeding_deferral = quiet;
        self.feed(event);
        self.feeding_deferral = false;
        let blocked = from != State::Blocked && self.state == State::Blocked;
        self.attend(pending, blocked, trigger_shown);
    }

    /// The one failure-only notice of a job's end, once the scanner's state
    /// is known (`blocked`: the end left the machine `Blocked`, paper in the
    /// feeder; `trigger_shown`: the trigger's notice of this end went out
    /// and full mode shows it). A deferral is no failure: it is told only
    /// when it left the feeder blocked, with the instruction to empty it.
    fn attend(&mut self, pending: &Pending, blocked: bool, trigger_shown: bool) {
        let what = pending
            .attention()
            .or_else(|| (pending.is_deferral() && blocked).then_some(Attention::Paused));
        if let Some(what) = what {
            self.parts.notifier.notify(&Notice::Attention {
                what,
                blocked,
                covered: trigger_shown || pending.announced(),
            });
        }
    }

    /// The failure-only notice of a job that stopped after its scan
    /// ([`JobEnd::Interrupted`]): none for a clean pause, and the scan's own
    /// error, if it had one, told once. The machine never hears of this end,
    /// so no feeder state is assumed and no full notice covers it.
    fn attend_interrupted(&mut self, failed: bool) {
        if failed {
            self.parts.notifier.notify(&Notice::Attention {
                what: Attention::DidNotFinish,
                blocked: false,
                covered: false,
            });
        }
    }

    /// Stop: no more events. A running job gets up to
    /// [`Timing::shutdown_wait`] to end. A job end the machine never heard
    /// of is told once, without a feeder state.
    fn shut_down(&mut self) -> Shutdown {
        if let Some(pending) = self.pending.take() {
            self.attend(&pending, false, false);
        }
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
            Some(JobEnd::Interrupted { spool, failed }) => {
                self.parts.log.line(&format!(
                    "the scan is on disk in {}; start-up recovery finishes it",
                    spool.display()
                ));
                self.attend_interrupted(failed);
                Shutdown::JobInterrupted(spool)
            }
            Some(JobEnd::Done(result)) => {
                self.report(&result);
                self.attend(&Pending::Result(result), false, false);
                Shutdown::JobFinished
            }
        }
    }
}

/// One log line for a finished job: counts, kinds and paths, never text. A
/// file name a model wrote is shown as [`log_path`] shows it.
pub(crate) fn summarise(result: &JobResult) -> String {
    use crate::scan::outcome::{NoDocument, ScanEnd, log_path};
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
            model_named,
        } => format!(
            "published {} ({pages} pages{})",
            log_path(path, *model_named),
            if *incomplete { ", incomplete" } else { "" }
        ),
        Document::NotPublished(NoDocument::NothingScanned) => "nothing to publish".to_owned(),
        Document::NotPublished(NoDocument::KeptByPolicy) => {
            "kept in the spool by policy".to_owned()
        }
        Document::NotPublished(NoDocument::AllBlank) => "every side was blank".to_owned(),
        Document::NotPublished(NoDocument::Failed(why) | NoDocument::VisionTimeout(why)) => {
            format!("not published: {why}")
        }
        Document::NotPublished(NoDocument::Deferred) => {
            "processing left for the next start".to_owned()
        }
    };
    // Sides dropped as blank apart from show-through are counted apart, and
    // only when there are any.
    let show_through = match result.show_through_dropped.len() {
        0 => String::new(),
        n => format!(", {n} show-through only"),
    };
    format!(
        "job {}: scan {scan}, {} sides, {} blank{show_through}, {document}",
        result.job_id,
        result.sides_scanned,
        result.blank_dropped.len()
    )
}

#[cfg(test)]
mod tests;
