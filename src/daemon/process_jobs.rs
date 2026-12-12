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
//!   that ended during a job gives a failed job (the scanner's state unknown,
//!   so the daemon polls) and asks the daemon to restart, so that start-up
//!   recovery finishes whatever it left in the spool.
//!
//! The current worker is also written to only from that thread; the lines it
//! writes are read by a thread of the [`Link`] and handed over in order.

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

/// The longest line read from a worker (a job's result).
const MAX_LINE: u64 = 4 << 20;

/// What a worker's next line was.
#[derive(Debug, PartialEq, Eq)]
pub enum Received {
    Line(String),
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
    /// A new worker; `startup` makes it the start-up worker (the Vision check
    /// with repairs, and start-up recovery, before jobs).
    ///
    /// # Errors
    /// The process could not be started.
    fn launch(&mut self, startup: bool) -> io::Result<Box<dyn Link>>;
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
    /// The worker ended without finishing (how it ended); jobs start a new
    /// one.
    Lost(String),
    /// A stop came and the wait for the worker ran out.
    Abandoned,
    /// The worker could not be started.
    Failed(io::ErrorKind),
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
    log: Arc<dyn Log>,
}

impl ProcessJobs {
    /// Jobs run in workers from `launch`, each released `idle_after` after
    /// its last job. `fingerprint` identifies the program and Vision's model
    /// cache ([`crate::vision::health::fingerprint`]).
    #[must_use]
    pub fn new(
        launch: Box<dyn Launch>,
        idle_after: Duration,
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
            log,
        }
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

    /// Start the start-up worker and wait until its start-up work is done
    /// (the Vision check, with repairs, and start-up recovery). After `stop`
    /// is set the worker is asked to stop and waited for at most `bound`.
    pub fn startup(&mut self, stop: &AtomicBool, bound: Duration) -> Startup {
        let mut starting = match self.launch.launch(true) {
            Ok(started) => started,
            Err(e) => return Startup::Failed(e.kind()),
        };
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
            match starting.recv(super::TICK) {
                Received::Nothing => {}
                Received::Closed => {
                    let how = reap(&mut *starting);
                    return Startup::Lost(how);
                }
                Received::Line(text) => match FromWorker::parse(&text) {
                    Ok(FromWorker::Hello { protocol }) if protocol != PROTOCOL => {
                        starting.kill();
                        return Startup::Lost(format!(
                            "it speaks protocol {protocol}, not {PROTOCOL}"
                        ));
                    }
                    Ok(FromWorker::Hello { .. }) => {}
                    Ok(FromWorker::Ready { refused, restart }) => {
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
                    Ok(FromWorker::End { .. }) | Err(_) => {
                        self.log
                            .line("the start-up worker wrote a line it should not; it is ignored");
                    }
                },
            }
        }
    }

    /// Release `link`: close its input and keep it until it has ended.
    fn retire(&mut self, mut link: Box<dyn Link>) {
        link.close();
        self.retiring.push((link, self.now));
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

    /// Send `target` to the current worker, starting one first if there is
    /// none; once more with a new worker if the current one is gone.
    fn dispatch(&mut self, target: &JobTarget) -> Result<(), StartError> {
        let job = worker::job_line(target);
        for _ in 0..2 {
            if self.current.is_none() {
                let started = self
                    .launch
                    .launch(false)
                    .map_err(|e| StartError::Spawn(e.kind()))?;
                self.current = Some(started);
            }
            let Some(current) = self.current.as_mut() else {
                continue;
            };
            match current.send(&job) {
                Ok(()) => return Ok(()),
                Err(_) => {
                    if let Some(mut gone) = self.current.take() {
                        gone.kill();
                    }
                }
            }
        }
        Err(StartError::Spawn(io::ErrorKind::BrokenPipe))
    }

    /// The current worker's lines while a job runs, waiting at most `wait`
    /// for the first: the job's end once it came.
    fn take_end(&mut self, wait: Duration) -> Option<JobEnd> {
        let mut wait = wait;
        loop {
            let current = self.current.as_mut()?;
            match current.recv(wait) {
                Received::Nothing => return None,
                Received::Closed => {
                    let how = reap(&mut **current);
                    self.current = None;
                    self.running = false;
                    self.ask_restart(format!(
                        "the job worker ended during a job ({how}); the daemon restarts so that \
                         start-up recovery finishes what the job left in the spool"
                    ));
                    return Some(lost_end(
                        "internal error: the job worker ended during the job",
                    ));
                }
                Received::Line(text) => match FromWorker::parse(&text) {
                    Ok(FromWorker::Hello { protocol }) if protocol != PROTOCOL => {
                        if let Some(mut other) = self.current.take() {
                            other.kill();
                        }
                        self.running = false;
                        self.ask_restart(format!(
                            "the job worker speaks protocol {protocol}, this daemon {PROTOCOL}: \
                             the installed program changed"
                        ));
                        return Some(refused_end(
                            "the installed program changed since the daemon started; it \
                             restarts"
                                .to_owned(),
                        ));
                    }
                    Ok(FromWorker::End { end, restart }) => {
                        self.running = false;
                        match restart {
                            Some(why) => self.ask_restart(why),
                            // The worker's model was sound: the daemon's
                            // restarts in a row start again.
                            None => crate::vision::health::job_ran(),
                        }
                        return Some(end);
                    }
                    Ok(FromWorker::Hello { .. } | FromWorker::Ready { .. }) => {}
                    Err(why) => self.log.line(&format!(
                        "the job worker wrote a line this daemon does not read ({why})"
                    )),
                },
            }
            // More lines may follow at once (the hello, then the end).
            wait = Duration::ZERO;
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
        self.dispatch(target)?;
        self.running = true;
        self.idle_since = None;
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
    /// The workers' input is closed: an idle worker ends at once, one that
    /// still runs a job (the daemon's wait for it ran out) ends after it.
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
    lines: Receiver<Option<String>>,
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
            Ok(Some(line)) => Received::Line(line),
            Ok(None) | Err(RecvTimeoutError::Disconnected) => Received::Closed,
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

/// Starts `scand worker` from this executable, with the daemon's own
/// arguments; the worker shares the daemon's standard error (the log). It
/// runs in a process group of its own, so that a Ctrl-C at the terminal
/// reaches only the daemon, which passes the stop on once ([`Link::stop`]):
/// a second signal would make the worker end at once, in the middle of a
/// scan.
pub struct ChildLaunch {
    pub exe: PathBuf,
    pub args: Vec<std::ffi::OsString>,
}

impl Launch for ChildLaunch {
    fn launch(&mut self, startup: bool) -> io::Result<Box<dyn Link>> {
        let mut command = Command::new(&self.exe);
        command.arg(worker::COMMAND);
        if startup {
            command.arg(worker::STARTUP);
        }
        let mut child = command
            .args(&self.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .process_group(0)
            .spawn()?;
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(io::Error::other("the worker's pipes could not be opened"));
        };
        let (tx, lines) = mpsc::channel();
        let pumped = std::thread::Builder::new()
            .name("scand-worker-output".to_owned())
            .spawn(move || {
                let mut out = io::BufReader::new(stdout);
                loop {
                    let mut line = Vec::new();
                    match (&mut out).take(MAX_LINE).read_until(b'\n', &mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            let text = String::from_utf8_lossy(&line).trim().to_owned();
                            if !text.is_empty() && tx.send(Some(text)).is_err() {
                                return;
                            }
                        }
                    }
                }
                let _ = tx.send(None);
            });
        if let Err(e) = pumped {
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
