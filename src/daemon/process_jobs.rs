//! The daemon's side of the job worker ([`super::worker`]): [`ProcessJobs`]
//! runs each job in the worker process and ends that process once it has
//! been idle for the idle time, so that nothing a job loaded (Apple Vision's
//! model, the engine servers and their models, the job's memory) stays
//! loaded between jobs.
//!
//! # The hand-over
//!
//! At most one worker is *current*: the one jobs go to. Every decision about
//! it is made on the daemon's loop thread ([`JobRunner::start`],
//! [`JobRunner::tick`], [`JobRunner::try_result`]), so they are ordered:
//!
//! * The worker is released only by [`JobRunner::tick`], and only when no
//!   job runs and none has run for the idle time. Releasing closes its
//!   input and moves it out of the current slot into the retiring list in
//!   one step; it ends on its own once its input is closed (and is killed if
//!   it has not ended [`RETIRE_KILL`] later).
//! * A job always goes to the current worker; when there is none (never
//!   started, released, or ended on its own), a new one is started first.
//!   So a job never goes to a worker that is being released: a job that
//!   comes while the last one still ends gets a new worker, which loads
//!   everything again while the scan runs, and the old one ends meanwhile.
//! * A job that comes before the idle time is over goes to the current
//!   worker, with everything still loaded, and the idle time starts again
//!   when it ends.
//! * A worker that ended on its own while idle is noticed and dropped; one
//!   that ended during a job, or wrote a damaged or unexpected message,
//!   gives a failed job (the scanner's state unknown, so the daemon polls)
//!   and asks the daemon to restart, so that start-up recovery finishes
//!   whatever it left in the spool.
//!
//! # The handshake
//!
//! A new worker is sent nothing until it has said hello with this daemon's
//! [`PROTOCOL`], within [`HELLO_WAIT`]: then it gets the daemon's resolved
//! configuration (one snapshot, the same for every worker of this daemon),
//! and only then its first job or the start-up work. A worker of another
//! version (the installed program was replaced) is ended unread, before it
//! touched the scanner or the spool, and the daemon restarts; one that says
//! nothing within the wait, ends first, or writes something else is ended
//! too, and the job (or the start-up) fails.
//!
//! The start-up work itself, and a running job, have no time limit here: a
//! job of hundreds of pages, or a start-up recovery of several, legitimately
//! takes many minutes. Their steps are bounded where they wait on something
//! outside: the scan by `scan_deadline_seconds`, each Vision read by its
//! watchdog, each reader request by `reader_timeout_seconds`.
//!
//! The current worker is also written to only from that thread; the lines it
//! writes are read by a thread of the [`Link`] and handed over in order, and
//! its standard error, line by line, by another that writes each to the
//! daemon's log ([`Log::relay`]).

use std::io::{self, BufRead, Read};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::jobs::{lost_end, refused_end};
use super::worker::{self, FromWorker, PROTOCOL};
use super::{JobEnd, JobRunner, JobTarget, Log, StartError};

/// How long a released worker may take to end before it is killed.
pub const RETIRE_KILL: Duration = Duration::from_secs(30);

/// How long a new worker may take to say hello.
pub const HELLO_WAIT: Duration = Duration::from_secs(30);

/// How long the workers may take to end before the daemon executes itself
/// again (then they are killed: no job runs at that moment).
pub const EXEC_REAP: Duration = Duration::from_secs(10);

/// The waits before the start-up worker is tried again after it could not
/// be started or ended before it was done; after the last try the daemon
/// ends with a failure, and launchd starts it again.
pub const STARTUP_RETRIES: [Duration; 2] = [Duration::from_secs(2), Duration::from_secs(10)];

/// The longest line read from a worker (a job's result).
const MAX_LINE: u64 = 4 << 20;

/// The longest line of a worker's standard error relayed as one log line;
/// a longer one is relayed in pieces.
const MAX_LOG_LINE: u64 = 64 * 1024;

/// What a worker's next line was.
#[derive(Debug, PartialEq, Eq)]
pub enum Received {
    Line(String),
    /// A line that cannot be a message (too long, cut short, not UTF-8);
    /// nothing more is read from the worker.
    Damaged(String),
    /// Nothing within the wait.
    Nothing,
    /// The worker's output closed: it ended.
    Closed,
}

/// One worker process, as the daemon sees it.
pub trait Link: Send {
    /// Write one line to the worker.
    ///
    /// # Errors
    /// The worker's input is closed (it ended).
    fn send(&mut self, line: &str) -> io::Result<()>;
    /// The worker's next line, waiting at most `wait`.
    fn recv(&mut self, wait: Duration) -> Received;
    /// Close the worker's input: it ends once it is not running a job.
    fn close(&mut self);
    /// Ask the worker to stop as the daemon stops (`SIGTERM`): a running scan
    /// is finished and its processing left for start-up recovery.
    fn stop(&mut self);
    /// How the worker ended, once it has (it is reaped then); `None` while
    /// it runs.
    fn exited(&mut self) -> Option<String>;
    /// End the worker now (`SIGKILL`) and reap it.
    fn kill(&mut self);
}

/// Starts workers.
pub trait Launch: Send {
    /// A new worker process, not yet greeted.
    ///
    /// # Errors
    /// The process could not be started.
    fn launch(&mut self) -> io::Result<Box<dyn Link>>;
}

/// How the start-up worker's work ended.
#[derive(Debug, PartialEq, Eq)]
pub enum Startup {
    /// Done; the worker stays as the current one. `refused`: Vision's model
    /// may not be used (jobs are refused before they scan until the
    /// program or its model cache changes); `restart`: the daemon must
    /// restart (the reason is also kept for [`ProcessJobs::restart_reason`]).
    Ready {
        refused: Option<String>,
        restart: Option<String>,
    },
    /// The worker ended without finishing, said no hello in time, or wrote
    /// something it should not (how); it was ended and reaped.
    Lost(String),
    /// A stop came and the wait for the worker ran out.
    Abandoned,
    /// The worker could not be started.
    Failed(io::ErrorKind),
    /// The worker speaks another protocol: the installed program changed.
    /// It was ended unread; the daemon must restart (the reason is kept for
    /// [`ProcessJobs::restart_reason`]).
    Changed,
}

/// Why a new worker could not be had.
enum Fresh {
    Spawn(io::ErrorKind),
    /// It speaks this protocol.
    Changed(u64),
    Failed(String),
}

/// What a dispatch did.
enum Dispatched {
    Sent,
    /// The job was not sent: its end.
    Refused(JobEnd),
}

/// Runs jobs in the job worker process (see the module documentation).
pub struct ProcessJobs {
    launch: Box<dyn Launch>,
    current: Option<Box<dyn Link>>,
    /// A job was sent to the current worker and its end not yet taken.
    running: bool,
    /// The end of a job refused before it reached a worker.
    pending: Option<JobEnd>,
    idle_after: Duration,
    /// When the last job ended (or the worker became current), in the loop's
    /// time; `None` while a job runs.
    idle_since: Option<Duration>,
    /// The loop's time at the last tick.
    now: Duration,
    retiring: Vec<(Box<dyn Link>, Duration)>,
    /// Vision's model was refused at start-up: the fingerprint of the program
    /// and its model cache then, and why.
    refused: Option<(u64, String)>,
    fingerprint: Box<dyn Fn() -> u64 + Send>,
    restart: Arc<Mutex<Option<String>>>,
    /// The configuration line every new worker gets after its hello.
    config_line: String,
    hello_wait: Duration,
    log: Arc<dyn Log>,
}

/// The reason a worker of another protocol gives the daemon's restart.
fn changed_reason(protocol: u64) -> String {
    format!(
        "the job worker speaks protocol {protocol}, this daemon {PROTOCOL}: the installed program \
         changed"
    )
}

impl ProcessJobs {
    /// Jobs run in workers from `launch`, each released `idle_after` after
    /// its last job; each new worker gets `config_line`
    /// ([`worker::config_line`]) after its hello. `fingerprint` identifies the
    /// program and Vision's model cache ([`crate::vision::health::fingerprint`]).
    #[must_use]
    pub fn new(
        launch: Box<dyn Launch>,
        idle_after: Duration,
        config_line: String,
        fingerprint: Box<dyn Fn() -> u64 + Send>,
        log: Arc<dyn Log>,
    ) -> Self {
        Self {
            launch,
            current: None,
            running: false,
            pending: None,
            idle_after,
            idle_since: None,
            now: Duration::ZERO,
            retiring: Vec::new(),
            refused: None,
            fingerprint,
            restart: Arc::new(Mutex::new(None)),
            config_line,
            hello_wait: HELLO_WAIT,
            log,
        }
    }

    /// Another wait for a new worker's hello than [`HELLO_WAIT`] (tests).
    #[must_use]
    pub fn with_hello_wait(mut self, wait: Duration) -> Self {
        self.hello_wait = wait;
        self
    }

    /// Why the daemon must restart, once a worker said so (or ended during
    /// a job); shared with the loop's restart check.
    #[must_use]
    pub fn restart_reason(&self) -> Arc<Mutex<Option<String>>> {
        Arc::clone(&self.restart)
    }

    fn ask_restart(&self, why: String) {
        let mut reason = self
            .restart
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        reason.get_or_insert(why);
    }

    /// Whether a worker is current (it has not been released or ended).
    #[must_use]
    pub fn has_worker(&self) -> bool {
        self.current.is_some()
    }

    /// Workers released and not yet ended.
    #[must_use]
    pub fn retiring(&self) -> usize {
        self.retiring.len()
    }

    /// Wait for `link`'s hello (at most the hello wait) and, if it speaks
    /// this protocol, send it the configuration.
    fn handshake(&self, link: &mut dyn Link) -> Result<(), Fresh> {
        let until = Instant::now() + self.hello_wait;
        loop {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(Fresh::Failed(format!(
                    "it said no hello within {} s",
                    self.hello_wait.as_secs_f64()
                )));
            }
            match link.recv(left.min(super::TICK)) {
                Received::Nothing => {}
                Received::Closed => {
                    return Err(Fresh::Failed(format!(
                        "it ended before its hello ({})",
                        reap(link)
                    )));
                }
                Received::Damaged(why) => return Err(Fresh::Failed(why)),
                Received::Line(text) => {
                    return match FromWorker::parse(&text) {
                        Ok(FromWorker::Hello { protocol }) if protocol == PROTOCOL => link
                            .send(&self.config_line)
                            .map_err(|e| Fresh::Failed(format!("its input closed ({e})"))),
                        Ok(FromWorker::Hello { protocol }) => Err(Fresh::Changed(protocol)),
                        Ok(_) | Err(_) => Err(Fresh::Failed(
                            "it wrote something else before its hello".to_owned(),
                        )),
                    };
                }
            }
        }
    }

    /// A new worker, greeted and configured; one that fails the handshake is
    /// ended (and a changed protocol asks the daemon to restart).
    fn fresh(&mut self) -> Result<Box<dyn Link>, Fresh> {
        let mut link = self.launch.launch().map_err(|e| Fresh::Spawn(e.kind()))?;
        match self.handshake(&mut *link) {
            Ok(()) => Ok(link),
            Err(e) => {
                link.kill();
                if let Fresh::Changed(protocol) = &e {
                    self.ask_restart(changed_reason(*protocol));
                }
                Err(e)
            }
        }
    }

    /// Start the start-up worker and wait until its start-up work is done
    /// (the Vision check, with repairs, and start-up recovery). After `stop`
    /// is set the worker is asked to stop and waited for at most `bound`.
    pub fn startup(&mut self, stop: &AtomicBool, bound: Duration) -> Startup {
        let mut starting = match self.launch.launch() {
            Ok(started) => started,
            Err(e) => return Startup::Failed(e.kind()),
        };
        let hello_by = Instant::now() + self.hello_wait;
        // A hello came and the start-up work was sent (again after each
        // restart the worker makes for a repair: it says hello again).
        let mut greeted = false;
        let mut until: Option<Instant> = None;
        loop {
            if until.is_none() && stop.load(Ordering::SeqCst) {
                starting.stop();
                until = Some(Instant::now() + bound);
            }
            if until.is_some_and(|t| Instant::now() >= t) {
                self.retire(starting);
                return Startup::Abandoned;
            }
            if !greeted && Instant::now() >= hello_by {
                starting.kill();
                return Startup::Lost(format!(
                    "it said no hello within {} s",
                    self.hello_wait.as_secs_f64()
                ));
            }
            match starting.recv(super::TICK) {
                Received::Nothing => {}
                Received::Closed => {
                    let how = reap(&mut *starting);
                    return Startup::Lost(how);
                }
                Received::Damaged(why) => {
                    starting.kill();
                    return Startup::Lost(why);
                }
                Received::Line(text) => match FromWorker::parse(&text) {
                    Ok(FromWorker::Hello { protocol }) if protocol != PROTOCOL => {
                        starting.kill();
                        self.ask_restart(changed_reason(protocol));
                        return Startup::Changed;
                    }
                    Ok(FromWorker::Hello { .. }) => {
                        let sent = starting
                            .send(&self.config_line)
                            .and_then(|()| starting.send(worker::STARTUP_LINE));
                        if sent.is_err() {
                            let how = reap(&mut *starting);
                            return Startup::Lost(how);
                        }
                        greeted = true;
                    }
                    Ok(FromWorker::Ready { refused, restart }) if greeted => {
                        if let Some(why) = &refused {
                            self.refused = Some(((self.fingerprint)(), why.clone()));
                        }
                        if let Some(why) = &restart {
                            self.ask_restart(why.clone());
                        }
                        self.current = Some(starting);
                        self.idle_since = Some(self.now);
                        return Startup::Ready { refused, restart };
                    }
                    Ok(_) | Err(_) => {
                        starting.kill();
                        return Startup::Lost("it wrote a message out of turn".to_owned());
                    }
                },
            }
        }
    }

    /// [`Self::startup`], tried again after each wait of `backoff` while the
    /// worker could not be started or ended before it was done (each try is
    /// logged); the last outcome. A stop ends the waits.
    pub fn startup_retrying(
        &mut self,
        stop: &AtomicBool,
        bound: Duration,
        backoff: &[Duration],
    ) -> Startup {
        let mut outcome = self.startup(stop, bound);
        for wait in backoff {
            let how = match &outcome {
                Startup::Lost(how) => how.clone(),
                Startup::Failed(kind) => format!("it could not be started: {kind}"),
                _ => return outcome,
            };
            if stop.load(Ordering::SeqCst) {
                return outcome;
            }
            self.log.line(&format!(
                "the start-up worker did not finish ({how}); trying again in {} s",
                wait.as_secs_f64()
            ));
            let until = Instant::now() + *wait;
            while Instant::now() < until {
                if stop.load(Ordering::SeqCst) {
                    return outcome;
                }
                std::thread::sleep(
                    super::TICK.min(until.saturating_duration_since(Instant::now())),
                );
            }
            outcome = self.startup(stop, bound);
        }
        outcome
    }

    /// Release `link`: close its input and keep it until it has ended.
    fn retire(&mut self, mut link: Box<dyn Link>) {
        link.close();
        self.retiring.push((link, self.now));
    }

    /// Close every worker's input, wait at most `bound` for all to end, kill
    /// the ones that have not, and reap them all: before the daemon executes
    /// itself again, whose new image cannot wait for children it does not
    /// know of. No job runs at that moment.
    pub fn reap_all(&mut self, bound: Duration) {
        let mut all: Vec<Box<dyn Link>> = self
            .current
            .take()
            .into_iter()
            .chain(self.retiring.drain(..).map(|(link, _)| link))
            .collect();
        for link in &mut all {
            link.close();
        }
        let until = Instant::now() + bound;
        while Instant::now() < until && all.iter_mut().any(|l| l.exited().is_none()) {
            std::thread::sleep(Duration::from_millis(20));
        }
        for link in &mut all {
            if link.exited().is_none() {
                self.log.line(&format!(
                    "a job worker did not end within {} s; it is killed",
                    bound.as_secs_f64()
                ));
                link.kill();
            }
        }
        self.running = false;
    }

    /// Drop the current worker if it ended on its own.
    fn forget_ended(&mut self) {
        if let Some(link) = self.current.as_mut()
            && let Some(how) = link.exited()
        {
            self.log.line(&format!(
                "the job worker had ended ({how}); the next job starts a new one"
            ));
            self.current = None;
        }
    }

    /// Send `target` to the current worker, starting (and greeting) one
    /// first if there is none; once more with a new worker if the current
    /// one is gone.
    fn dispatch(&mut self, target: &JobTarget) -> Result<Dispatched, StartError> {
        let job = worker::job_line(target);
        for _ in 0..2 {
            if self.current.is_none() {
                match self.fresh() {
                    Ok(started) => self.current = Some(started),
                    Err(Fresh::Spawn(kind)) => return Err(StartError::Spawn(kind)),
                    Err(Fresh::Changed(_)) => {
                        return Ok(Dispatched::Refused(refused_end(
                            "the installed program changed since the daemon started; it restarts"
                                .to_owned(),
                        )));
                    }
                    Err(Fresh::Failed(why)) => {
                        self.log.line(&format!("a new job worker was ended: {why}"));
                        return Err(StartError::Spawn(io::ErrorKind::TimedOut));
                    }
                }
            }
            let Some(current) = self.current.as_mut() else {
                continue;
            };
            match current.send(&job) {
                Ok(()) => return Ok(Dispatched::Sent),
                Err(_) => {
                    if let Some(mut gone) = self.current.take() {
                        gone.kill();
                    }
                }
            }
        }
        Err(StartError::Spawn(io::ErrorKind::BrokenPipe))
    }

    /// The running job's worker is no longer trusted (`why`): it is ended,
    /// the job fails, and the daemon restarts so that start-up recovery
    /// finishes whatever the job left in the spool.
    fn lose_worker(&mut self, why: &str) -> JobEnd {
        if let Some(mut gone) = self.current.take() {
            gone.kill();
        }
        self.running = false;
        self.ask_restart(format!(
            "the job worker {why}; the daemon restarts so that start-up recovery finishes what \
             the job left in the spool"
        ));
        lost_end(&format!("internal error: the job worker {why}"))
    }

    /// The current worker's lines while a job runs, waiting at most `wait`
    /// for the first: the job's end once it came.
    fn take_end(&mut self, wait: Duration) -> Option<JobEnd> {
        let current = self.current.as_mut()?;
        match current.recv(wait) {
            Received::Nothing => None,
            Received::Closed => {
                let how = reap(&mut **current);
                self.current = None;
                self.running = false;
                self.ask_restart(format!(
                    "the job worker ended during a job ({how}); the daemon restarts so that \
                     start-up recovery finishes what the job left in the spool"
                ));
                Some(lost_end(
                    "internal error: the job worker ended during the job",
                ))
            }
            Received::Damaged(why) => {
                Some(self.lose_worker(&format!("wrote a damaged line ({why})")))
            }
            Received::Line(text) => match FromWorker::parse(&text) {
                Ok(FromWorker::End { end, restart }) => {
                    self.running = false;
                    match restart {
                        Some(why) => self.ask_restart(why),
                        // The worker's model was sound: the daemon's
                        // restarts in a row start again.
                        None => crate::vision::health::job_ran(),
                    }
                    Some(end)
                }
                Ok(FromWorker::Hello { .. } | FromWorker::Ready { .. }) => {
                    Some(self.lose_worker("wrote a message out of turn"))
                }
                Err(why) => Some(self.lose_worker(&format!("wrote a damaged message ({why})"))),
            },
        }
    }
}

/// How `link` ended, waiting a little for it to be reaped.
fn reap(link: &mut dyn Link) -> String {
    let until = Instant::now() + Duration::from_secs(2);
    loop {
        if let Some(how) = link.exited() {
            return how;
        }
        if Instant::now() >= until {
            link.kill();
            return link.exited().unwrap_or_else(|| "killed".to_owned());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

impl JobRunner for ProcessJobs {
    fn start(&mut self, target: &JobTarget) -> Result<(), StartError> {
        if self.running || self.pending.is_some() {
            return Err(StartError::Busy);
        }
        if let Some((at, why)) = &self.refused {
            if (self.fingerprint)() == *at {
                self.pending = Some(refused_end(why.clone()));
                return Ok(());
            }
            self.log.line(
                "the program or Vision's model cache changed since the model was refused; the \
                 job runs in a new worker, which checks the model again",
            );
            self.refused = None;
            if let Some(link) = self.current.take() {
                self.retire(link);
            }
        }
        self.forget_ended();
        match self.dispatch(target)? {
            Dispatched::Sent => {
                self.running = true;
                self.idle_since = None;
            }
            Dispatched::Refused(end) => self.pending = Some(end),
        }
        Ok(())
    }

    fn try_result(&mut self) -> Option<JobEnd> {
        if let Some(end) = self.pending.take() {
            return Some(end);
        }
        if !self.running {
            return None;
        }
        self.take_end(Duration::ZERO)
    }

    fn is_busy(&self) -> bool {
        self.running || self.pending.is_some()
    }

    fn wait(&mut self, bound: Duration) -> Option<JobEnd> {
        if let Some(end) = self.pending.take() {
            return Some(end);
        }
        if !self.running {
            return None;
        }
        if let Some(link) = self.current.as_mut() {
            link.stop();
        }
        let until = Instant::now() + bound;
        loop {
            let left = until.saturating_duration_since(Instant::now());
            if let Some(end) = self.take_end(left.min(super::TICK)) {
                return Some(end);
            }
            if left.is_zero() || !self.running {
                return None;
            }
        }
    }

    fn tick(&mut self, now: Duration) {
        self.now = now;
        let log = Arc::clone(&self.log);
        self.retiring.retain_mut(|(link, since)| {
            if link.exited().is_some() {
                return false;
            }
            if now.saturating_sub(*since) >= RETIRE_KILL {
                log.line("a released job worker did not end; it is killed");
                link.kill();
                return false;
            }
            true
        });
        if self.running || self.pending.is_some() {
            return;
        }
        self.forget_ended();
        let since = *self.idle_since.get_or_insert(now);
        if self.current.is_some() && now.saturating_sub(since) >= self.idle_after {
            if let Some(link) = self.current.take() {
                self.retire(link);
            }
            self.log.line(&format!(
                "no job for {} s: the job worker ends, and with it the models it loaded",
                self.idle_after.as_secs()
            ));
        }
    }
}

impl Drop for ProcessJobs {
    /// The workers' input is closed: an idle worker ends at once; one that
    /// still runs a job (the daemon's wait for it ran out) takes the closed
    /// input as a stop, finishes its scan, and ends after the job, holding
    /// the worker lease ([`super::lease`]) until it has.
    fn drop(&mut self) {
        if let Some(link) = self.current.as_mut() {
            link.close();
        }
        for (link, _) in &mut self.retiring {
            link.close();
        }
    }
}

/// A worker process: `scand worker` of this executable.
struct ChildLink {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<Result<String, String>>,
    ended: Option<String>,
}

impl Link for ChildLink {
    fn send(&mut self, line: &str) -> io::Result<()> {
        use std::io::Write as _;
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| io::Error::from(io::ErrorKind::BrokenPipe))?;
        stdin.write_all(line.as_bytes())?;
        stdin.write_all(b"\n")?;
        stdin.flush()
    }

    fn recv(&mut self, wait: Duration) -> Received {
        match self.lines.recv_timeout(wait) {
            Ok(Ok(line)) => Received::Line(line),
            Ok(Err(why)) => Received::Damaged(why),
            Err(RecvTimeoutError::Disconnected) => Received::Closed,
            Err(RecvTimeoutError::Timeout) => Received::Nothing,
        }
    }

    fn close(&mut self) {
        self.stdin = None;
    }

    fn stop(&mut self) {
        if self.ended.is_some() {
            return;
        }
        // Signalled only while it is not reaped, so the id is still its own.
        if let Ok(Some(_)) = self.child.try_wait() {
            return;
        }
        if let Some(pid) = i32::try_from(self.child.id())
            .ok()
            .and_then(rustix::process::Pid::from_raw)
        {
            let _ = rustix::process::kill_process(pid, rustix::process::Signal::TERM);
        }
    }

    fn exited(&mut self) -> Option<String> {
        if self.ended.is_none()
            && let Ok(Some(status)) = self.child.try_wait()
        {
            self.ended = Some(status.to_string());
        }
        self.ended.clone()
    }

    fn kill(&mut self) {
        self.stdin = None;
        if self.ended.is_none() {
            let _ = self.child.kill();
            if let Ok(status) = self.child.wait() {
                self.ended = Some(status.to_string());
            }
        }
    }
}

/// The worker's messages, one line each, until its output closes or a line
/// is damaged (then nothing more is read).
fn pump_messages(stdout: impl Read, tx: &mpsc::Sender<Result<String, String>>) {
    let mut out = io::BufReader::new(stdout);
    loop {
        let mut line = Vec::new();
        match (&mut out).take(MAX_LINE + 1).read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        if line.pop() != Some(b'\n') {
            let why = if line.len() as u64 >= MAX_LINE {
                format!("a line longer than {} MiB", MAX_LINE >> 20)
            } else {
                "a line cut short".to_owned()
            };
            let _ = tx.send(Err(why));
            return;
        }
        let Ok(text) = String::from_utf8(line) else {
            let _ = tx.send(Err("a line that is not UTF-8".to_owned()));
            return;
        };
        let text = text.trim();
        if !text.is_empty() && tx.send(Ok(text.to_owned())).is_err() {
            return;
        }
    }
}

/// The worker's standard error, one log line at a time, to the daemon's log
/// (whose writer is the only one of the log file), until it closes.
fn relay_log(stderr: impl Read, log: &dyn Log) {
    let mut err = io::BufReader::new(stderr);
    loop {
        let mut line = Vec::new();
        match (&mut err).take(MAX_LOG_LINE).read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        let text = String::from_utf8_lossy(&line);
        let text = text.trim_end_matches(['\n', '\r']);
        if !text.is_empty() {
            log.relay(text);
        }
    }
}

/// Starts `scand worker` from this executable. Its standard input and
/// output are the messages; its standard error is read by the daemon and
/// written to the daemon's log line by line ([`Log::relay`]). It runs in a
/// process group of its own, so that a Ctrl-C at the terminal reaches only
/// the daemon, which passes the stop on once ([`Link::stop`]): a second
/// signal would make the worker end at once, in the middle of a scan.
pub struct ChildLaunch {
    pub exe: PathBuf,
    pub log: Arc<dyn Log>,
}

impl Launch for ChildLaunch {
    fn launch(&mut self) -> io::Result<Box<dyn Link>> {
        let mut child = Command::new(&self.exe)
            .arg(worker::COMMAND)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .spawn()?;
        let (Some(stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(io::Error::other("the worker's pipes could not be opened"));
        };
        let (tx, lines) = mpsc::channel();
        let pumped = std::thread::Builder::new()
            .name("scand-worker-output".to_owned())
            .spawn(move || pump_messages(stdout, &tx));
        let log = Arc::clone(&self.log);
        let relayed = pumped.and_then(|_| {
            std::thread::Builder::new()
                .name("scand-worker-log".to_owned())
                .spawn(move || relay_log(stderr, &*log))
        });
        if let Err(e) = relayed {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
        Ok(Box::new(ChildLink {
            child,
            stdin: Some(stdin),
            lines,
            ended: None,
        }))
    }
}

#[cfg(test)]
mod tests;
