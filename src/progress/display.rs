//! The menu bar progress display: the job worker's supervisor thread, which
//! takes what the jobs observe from [`Latest`] and shows it through the
//! helper program `scand-progress` (`bridge/scand-progress`; GitHub issue
//! #2, "Six rules for the helper").
//!
//! # One thread, never in a job's way
//!
//! With `progress` on, the worker starts one supervisor thread
//! ([`start`]); with it off there is none. The thread blocks only in
//! [`Latest::wait`], in a helper's start and in bounded waits for a helper
//! to end; a job's thread never waits for it (see [`Latest`]), so a slow,
//! stalled, crashed or missing display never delays a job, its result or
//! the lines the worker sends the daemon. If the thread cannot be started,
//! the worker goes on without it.
//!
//! The thread never writes to the log itself: the worker's log is a pipe
//! to the daemon behind a lock the jobs' logging takes, and a write to it
//! can block. What it has to say is one of a few fixed [`Diagnostic`]s,
//! handed without waiting to a queue of at most [`DIAGNOSTICS`], and
//! dropped when the queue is full; a thread of its own writes them to the
//! log. What a diagnostic reports (a pipe closed, a deadline set, a helper
//! killed) is done before it is handed over.
//!
//! # One helper per generation
//!
//! The first live snapshot of a generation starts a helper for it, unless
//! the generation was already sealed (a late start must not show a job that
//! has ended), after the helper of any earlier generation has been retired:
//! its pipe closed, asked to end (`SIGTERM`), given [`RETIRE_WAIT`], then
//! killed and reaped within [`KILL_WAIT`]. A newer generation begun retires
//! the helper of an older one as soon as the thread sees it, even before
//! the newer one has anything to show (a slow connection, a failure before
//! the first snapshot, or a result that replaced its first snapshot): the
//! older one's grace ends there. Its snapshots go to it as the lines of
//! [`super::wire`] on its standard input, a pipe of its own that is written
//! without blocking, each made at the moment it is written. When the pipe
//! has no room (the helper is not reading), the newest snapshot is kept and
//! tried again after [`RETRY`] or with the next one: only the latest state
//! is ever owed. At the generation's end the terminal snapshot is written
//! and the pipe closed; if it cannot be written, the pipe is closed all the
//! same, which the helper takes as the display's end. A generation sealed
//! without its terminal (the tracker was dropped, the worker lost its job)
//! closes the pipe at once.
//!
//! After the close the helper has [`GRACE`] (its five-second open-menu
//! grace, which only a received terminal allows) and [`ALLOWANCE`] more to
//! end; then it is killed and reaped. Whether it ended is looked at
//! whenever the thread wakes, and at that deadline; a helper's exit wakes
//! the thread itself (a thread per helper waits for the exit with
//! `waitid(WNOWAIT)`, which reaps nothing), so a helper that crashes while
//! nothing else happens is reaped at once, without polling.
//!
//! A helper that cannot be started (not there, not executable, refused by
//! the checks below, or the spawn failed), whose pipe breaks, or that ends
//! while its pipe is open (a crash, or input it refused) ends the display of
//! that generation: one diagnostic, no new helper until the next
//! generation.
//!
//! # The process
//!
//! The helper is looked for in one place only ([`helper_for`]): inside an
//! application bundle (`…/X.app/Contents/MacOS/scand`), at
//! [`BUNDLE_HELPER`] in that bundle; otherwise beside the executable
//! (development builds). Never through `PATH`. It must be a regular file
//! owned by this user or root, executable by its owner and not writable by
//! group or others. It runs by that absolute path with no arguments, an
//! environment of `PATH` ([`PATH`]) and `HOME` only, the working directory
//! `/`, standard output and error discarded, as the leader of its own
//! process group, and no descriptor of the worker but its standard input
//! (`child_fds`, whatever another thread opens during the spawn): not the
//! scanner's socket, the worker lease, the spool's files or the daemon's
//! pipes. The writing end of its pipe is close-on-exec, so no later child
//! of the worker holds it open. A write to a helper that has gone is an
//! error (`EPIPE`), never a signal: Rust programs ignore `SIGPIPE`.
//!
//! The helper's process group is registered with the program's shutdown
//! (`reader::group`) without holding the registry's lock across the spawn
//! (`Group::spawn_then_register`), so a helper slow to start holds up no
//! engine server's or name helper's start and not the shutdown: the
//! worker's self-replacement ([`crate::vision::health::restart`]) and its
//! exit kill and reap it, and no helper starts after; one whose spawn was
//! under way is killed as soon as its spawn returns.
//!
//! # The worker's end
//!
//! Dropping the [`SupervisorThread`] stops it and waits for it at most
//! [`SHUTDOWN_WAIT`] in all. Within that bound the thread makes one attempt,
//! without waiting, to write the shown generation's terminal snapshot if
//! the job gave it and it was not yet written, then closes the pipe, gives
//! the helper half the time left to read the end of its input and go, asks
//! it to end (`SIGTERM`) for half of what then remains, and kills it, so a
//! helper that ignores `SIGTERM` is gone within the bound too. A thread
//! still busy at the bound (a helper's start that stalls, a check of its
//! file) is left to finish on its own; the worker goes on ending without
//! it, and the helper it may still start cannot outlive the worker
//! unsupervised: see [`SupervisorThread`]. If the worker ends abruptly, the
//! helper reads the end of its input and goes; macOS reaps the orphan.
//!
//! # Limits
//!
//! The helper is not isolated from the worker beyond the above: it is
//! `scand`'s own program at a fixed path in its bundle, run as the same
//! user, which could do whatever the worker can, so the file checks only
//! refuse a misplaced or loosely protected file. A helper killed by the
//! self-replacement that the kernel has not released within the shutdown's
//! kill wait is left to a background reaper thread that the `exec` ends: it
//! stays a zombie until the new worker image exits.

use std::fmt;
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rustix::fs::{OFlags, fcntl_getfl, fcntl_setfl};
use rustix::io::{Errno, FdFlags, fcntl_getfd, fcntl_setfd};
use rustix::process::{Pid, WaitId, WaitIdOptions, waitid};

use super::{Latest, Snapshot, Step, wire};
use crate::daemon::Log;
use crate::reader::group::Group;

/// The helper's file name, beside a development build's executable.
pub const HELPER_NAME: &str = "scand-progress";

/// The helper inside an application bundle, from the bundle's folder.
pub const BUNDLE_HELPER: &str = "Contents/Helpers/scand Progress.app/Contents/MacOS/scand-progress";

/// The helper's `PATH`, its whole environment with `HOME`.
pub const PATH: &str = "/usr/bin:/bin";

/// The helper's open-menu grace after a received terminal.
pub const GRACE: Duration = Duration::from_secs(5);

/// What a helper is given, past [`GRACE`], to end after its pipe was
/// closed, before it is killed.
pub const ALLOWANCE: Duration = Duration::from_secs(2);

/// How long a retired helper is given to end after `SIGTERM`.
pub const RETIRE_WAIT: Duration = Duration::from_secs(1);

/// How long a killed helper is waited for before a background reaper takes
/// it.
pub const KILL_WAIT: Duration = Duration::from_secs(1);

/// When a snapshot the pipe had no room for is tried again.
pub const RETRY: Duration = Duration::from_millis(500);

/// The longest the worker's end waits for the display, in all: the
/// supervisor's stop, its last terminal and its helper's end.
pub const SHUTDOWN_WAIT: Duration = Duration::from_secs(1);

/// The most diagnostics waiting for the log; more are dropped.
pub const DIAGNOSTICS: usize = 16;

/// How this `scand` was built (from `build.rs`): `built`, `skipped`
/// (`SCAND_SKIP_PROGRESS_HELPER=1`), `unsupported` (not macOS) or `failed`.
const BUILD: &str = env!("SCAND_PROGRESS_HELPER");

/// What became of one line written to the helper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sent {
    /// All of it is in the pipe.
    Written,
    /// None of it: the pipe has no room (the helper is not reading).
    Full,
    /// The pipe is broken or closed: the helper is gone.
    Gone,
}

/// One running helper, as the supervisor uses it. Nothing here waits
/// longer than the bounds of [`RETIRE_WAIT`] and [`KILL_WAIT`], or the
/// deadline given.
pub trait Helper: Send {
    /// Write `line` (one [`wire::line`]) without waiting.
    fn send(&mut self, line: &[u8]) -> Sent;

    /// Close its input (once; again is nothing).
    fn close(&mut self);

    /// Whether it has ended; if it has, it is reaped.
    fn exited(&mut self) -> bool;

    /// Close its input, ask it to end, wait at most [`RETIRE_WAIT`], then
    /// kill it and wait at most [`KILL_WAIT`] for it.
    fn retire(&mut self);

    /// Close its input, kill it and wait at most [`KILL_WAIT`] for it.
    fn kill(&mut self);

    /// The worker is ending: close its input and have it gone by
    /// `deadline` (see the module documentation), waiting no longer.
    fn shut_down(&mut self, deadline: Instant);
}

/// Why no helper was started. The texts are fit for a log line: a fixed
/// sentence and at most the helper's path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotShown {
    /// The directory of the running executable is not known.
    NoExecutable,
    /// The helper is not where it is looked for.
    Missing(PathBuf),
    /// Its owner may not execute it.
    NotExecutable(PathBuf),
    /// It fails a check: not a regular file, another user's, or writable
    /// by group or others.
    Unsafe(PathBuf, &'static str),
    /// The spawn failed.
    CannotStart(io::ErrorKind),
    /// The program is shutting down: no helper starts.
    ShuttingDown,
}

impl fmt::Display for NotShown {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoExecutable => f.write_str("the folder of the scand program is not known"),
            Self::Missing(path) => {
                write!(
                    f,
                    "the helper is not installed ({} is missing",
                    path.display()
                )?;
                match BUILD {
                    "skipped" => f.write_str(
                        "; this scand was built without it, SCAND_SKIP_PROGRESS_HELPER=1)",
                    ),
                    "unsupported" => f.write_str("; this scand was built for another system)"),
                    "failed" => {
                        f.write_str("; this scand was built without it: the Swift build failed)")
                    }
                    _ => f.write_str(")"),
                }
            }
            Self::NotExecutable(path) => {
                write!(f, "the helper {} is not executable", path.display())
            }
            Self::Unsafe(path, why) => {
                write!(f, "the helper {} is not used: {why}", path.display())
            }
            Self::CannotStart(kind) => write!(f, "the helper cannot be started ({kind})"),
            Self::ShuttingDown => f.write_str("the program is shutting down"),
        }
    }
}

/// What the display has to tell the log: a fixed set of facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Diagnostic {
    /// No helper was started for a generation.
    NotShown(NotShown),
    /// The terminal could not be written: the pipe was closed without it.
    NotReading,
    /// The helper ended, or its pipe broke, while it still had input.
    EndedUnexpectedly,
    /// The helper did not end in time after its pipe was closed.
    Killed,
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotShown(why) => {
                write!(f, "progress display: {why}; no menu bar item for this job")
            }
            Self::NotReading => f.write_str(
                "progress display: the helper is not reading its input; it is closed without \
                 the job's end",
            ),
            Self::EndedUnexpectedly => f.write_str(
                "progress display: the helper ended unexpectedly; no menu bar item until the \
                 next job",
            ),
            Self::Killed => {
                f.write_str("progress display: the helper did not end in time; it was killed")
            }
        }
    }
}

/// Where the supervisor's diagnostics go. It must not wait: [`start`]'s
/// hands them to a bounded queue.
pub type Report = Box<dyn Fn(Diagnostic) + Send>;

/// The supervisor's clock: when a line is made.
pub type Clock = Box<dyn Fn() -> Instant + Send>;

/// What wakes the supervisor's thread when a helper ends.
pub type Wake = Arc<dyn Fn() + Send + Sync>;

/// What starts a helper: the process, or a fake in the tests.
pub trait Launcher: Send {
    type Helper: Helper;

    /// Start a helper for a new generation.
    ///
    /// # Errors
    /// Why none was started.
    fn launch(&mut self) -> Result<Self::Helper, NotShown>;

    /// Call `wake` whenever a helper it started ends (from any thread).
    fn wake_on_exit(&mut self, wake: Wake) {
        let _ = wake;
    }
}

/// What the supervisor asks of the slot besides what `wait` gives it: the
/// consumer's side of [`Latest`].
pub trait Source {
    /// Whether `generation` has ended.
    fn is_sealed(&self, generation: u64) -> bool;
    /// The newest generation begun.
    fn begun(&self) -> u64;
    /// The next snapshot, without waiting.
    fn take(&self) -> Option<Snapshot>;
}

impl Source for Latest {
    fn is_sealed(&self, generation: u64) -> bool {
        Latest::is_sealed(self, generation)
    }

    fn begun(&self) -> u64 {
        Latest::begun(self)
    }

    fn take(&self) -> Option<Snapshot> {
        Latest::take(self)
    }
}

/// The helper of the generation shown.
struct Shown<H> {
    generation: u64,
    helper: H,
    /// `None` while its pipe is open; once closed, when it must have ended.
    closed: Option<Instant>,
    /// The newest live snapshot the pipe had no room for, and when it is
    /// tried again.
    pending: Option<(Snapshot, Instant)>,
    /// The step last written, and when it was first seen.
    step: Option<(Step, Instant)>,
}

/// The stop of a supervisor's thread: set once, with the deadline of the
/// worker's end.
#[derive(Default)]
struct Stop {
    deadline: OnceLock<Instant>,
    flag: AtomicBool,
}

impl Stop {
    fn is_set(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    /// Stop by `deadline`.
    fn set(&self, deadline: Instant) {
        let _ = self.deadline.set(deadline);
        self.flag.store(true, Ordering::SeqCst);
    }

    fn deadline(&self) -> Instant {
        self.deadline
            .get()
            .copied()
            .unwrap_or_else(|| Instant::now() + SHUTDOWN_WAIT)
    }
}

/// The supervisor's state: at most one helper, the generation it shows,
/// and the newest generation whose display failed. Driven by
/// [`Supervisor::handle`] on every return of [`Latest::wait`], with the
/// time of the wake passed in (the tests' clock is their own).
pub struct Supervisor<L: Launcher> {
    launcher: L,
    report: Report,
    clock: Clock,
    stop: Arc<Stop>,
    shown: Option<Shown<L::Helper>>,
    /// The newest generation whose display failed: nothing of it, or of an
    /// older one, starts a helper (0: none).
    failed: u64,
}

impl<L: Launcher> Supervisor<L> {
    /// A supervisor starting helpers with `launcher`, telling `report` what
    /// went wrong, on the real clock.
    #[must_use]
    pub fn new(launcher: L, report: Report) -> Self {
        Self {
            launcher,
            report,
            clock: Box::new(Instant::now),
            stop: Arc::new(Stop::default()),
            shown: None,
            failed: 0,
        }
    }

    /// The same, with lines made at the times `clock` gives (tests).
    #[must_use]
    pub fn with_clock(mut self, clock: Clock) -> Self {
        self.clock = clock;
        self
    }

    /// The same, starting no helper once `stop` is set.
    fn stopped_by(mut self, stop: Arc<Stop>) -> Self {
        self.stop = stop;
        self
    }

    /// The generation whose helper is shown with its pipe still open.
    #[must_use]
    pub fn open_generation(&self) -> Option<u64> {
        self.shown
            .as_ref()
            .filter(|shown| shown.closed.is_none())
            .map(|shown| shown.generation)
    }

    /// The generation whose helper is still there, open or closed.
    #[must_use]
    pub fn shown_generation(&self) -> Option<u64> {
        self.shown.as_ref().map(|shown| shown.generation)
    }

    /// When the supervisor must run again though nothing happened: a
    /// closed helper's deadline, or a retry of a snapshot the pipe had no
    /// room for. `None`: only an event (a helper's exit is one).
    #[must_use]
    pub fn deadline(&self) -> Option<Instant> {
        let shown = self.shown.as_ref()?;
        shown.closed.or(shown.pending.map(|(_, at)| at))
    }

    /// One return of [`Latest::wait`], which gave `got`, at `now`: the
    /// consumer's contract of [`Latest`]. A live snapshot is shown (after
    /// the helper of an earlier generation is retired); a terminal of the
    /// generation shown is written and the pipe closed, any other terminal
    /// ignored; a helper of a generation older than the newest begun is
    /// retired; if the generation shown has ended without its terminal
    /// given, one more `take`, and without the terminal the pipe is closed.
    /// Then whatever is due: a helper that ended is reaped, one past its
    /// deadline killed, a held snapshot tried again.
    pub fn handle(&mut self, got: Option<Snapshot>, source: &dyn Source, now: Instant) {
        let mut now = now;
        if let Some(snapshot) = got {
            now = self.apply(snapshot, source, now);
        }
        // A newer generation has begun, whether or not it has shown
        // anything yet: the older one's display, open or in its grace,
        // goes now.
        if self
            .shown_generation()
            .is_some_and(|shown| source.begun() > shown)
        {
            self.retire();
            now = now.max((self.clock)());
        }
        if let Some(generation) = self.open_generation()
            && source.is_sealed(generation)
        {
            if let Some(snapshot) = source.take() {
                now = self.apply(snapshot, source, now);
            }
            if self.open_generation() == Some(generation) {
                self.close(now + ALLOWANCE);
            }
        }
        self.tick(now);
    }

    /// The worker is ending: one attempt, without waiting, to write the
    /// shown generation's terminal snapshot if the job gave it (in `got`,
    /// what the last `wait` returned, or still in `source`) and it was not
    /// written yet; then the helper is closed and gone by `deadline`.
    pub fn shut_down(&mut self, got: Option<Snapshot>, source: &dyn Source, deadline: Instant) {
        if let Some(generation) = self.open_generation() {
            let ends_shown = |snapshot: &Snapshot| {
                snapshot.generation == generation && snapshot.terminal.is_some()
            };
            let terminal = got
                .filter(ends_shown)
                .or_else(|| source.take().filter(ends_shown));
            if let (Some(terminal), Some(shown)) = (terminal, self.shown.as_mut()) {
                let now = (self.clock)();
                let _ = shown
                    .helper
                    .send(wire::line(&terminal, now, now).as_bytes());
            }
        }
        if let Some(mut shown) = self.shown.take() {
            shown.helper.shut_down(deadline);
        }
    }

    /// `snapshot`, given at `now`; the time once it is dealt with (a
    /// helper's retirement and start take time).
    fn apply(&mut self, snapshot: Snapshot, source: &dyn Source, now: Instant) -> Instant {
        let generation = snapshot.generation;
        if snapshot.terminal.is_some() {
            // No display starts for a result.
            if self.open_generation() == Some(generation) {
                self.finish(&snapshot, now);
            }
            return now;
        }
        if generation <= self.failed {
            return now;
        }
        match self.shown_generation() {
            Some(shown) if shown == generation => {
                if self.open_generation() == Some(generation) {
                    self.send(snapshot, now);
                }
                now
            }
            // An older generation's snapshot: obsolete.
            Some(shown) if shown > generation => now,
            _ => {
                self.retire();
                // A late start must not show a job that has ended, and no
                // helper starts once the worker is ending.
                if source.is_sealed(generation) || self.stop.is_set() {
                    return now.max((self.clock)());
                }
                let launched = self.launcher.launch();
                // The first line is made when it is written, not when the
                // supervisor woke.
                let now = now.max((self.clock)());
                match launched {
                    Ok(helper) => {
                        self.shown = Some(Shown {
                            generation,
                            helper,
                            closed: None,
                            pending: None,
                            step: None,
                        });
                        // Sealed while it started: the terminal, if there
                        // is one, is all it is given.
                        if !source.is_sealed(generation) && !self.stop.is_set() {
                            self.send(snapshot, now);
                        }
                    }
                    Err(why) => {
                        self.failed = generation;
                        (self.report)(Diagnostic::NotShown(why));
                    }
                }
                now
            }
        }
    }

    /// Write the live `snapshot` to the open helper.
    fn send(&mut self, snapshot: Snapshot, now: Instant) {
        let Some(shown) = self.shown.as_mut() else {
            return;
        };
        let since = match shown.step {
            Some((step, since)) if step == snapshot.step => since,
            _ => {
                shown.step = Some((snapshot.step, now));
                now
            }
        };
        let line = wire::line(&snapshot, now, since);
        match shown.helper.send(line.as_bytes()) {
            Sent::Written => shown.pending = None,
            Sent::Full => shown.pending = Some((snapshot, now + RETRY)),
            Sent::Gone => self.lost(now),
        }
    }

    /// Write the terminal `snapshot` and close the pipe; if it cannot be
    /// written, close the pipe all the same (the helper then removes the
    /// item at once).
    fn finish(&mut self, snapshot: &Snapshot, now: Instant) {
        let Some(shown) = self.shown.as_mut() else {
            return;
        };
        shown.pending = None;
        let line = wire::line(snapshot, now, now);
        match shown.helper.send(line.as_bytes()) {
            Sent::Written => self.close(now + GRACE + ALLOWANCE),
            Sent::Full => {
                self.close(now + ALLOWANCE);
                (self.report)(Diagnostic::NotReading);
            }
            Sent::Gone => self.lost(now),
        }
    }

    /// Close the pipe; the helper must have ended by `deadline`.
    fn close(&mut self, deadline: Instant) {
        if let Some(shown) = self.shown.as_mut()
            && shown.closed.is_none()
        {
            shown.helper.close();
            shown.closed = Some(deadline);
            shown.pending = None;
        }
    }

    /// The helper's pipe broke: this generation's display has failed.
    fn lost(&mut self, now: Instant) {
        let Some(generation) = self.shown_generation() else {
            return;
        };
        self.failed = self.failed.max(generation);
        self.close(now + ALLOWANCE);
        (self.report)(Diagnostic::EndedUnexpectedly);
    }

    /// Reap a helper that ended, kill one past its deadline, try a held
    /// snapshot again.
    fn tick(&mut self, now: Instant) {
        let Some(shown) = self.shown.as_mut() else {
            return;
        };
        if shown.helper.exited() {
            let generation = shown.generation;
            let open = shown.closed.is_none();
            self.shown = None;
            if open {
                // It ended while it still had input to read: a crash, or
                // input it refused.
                self.failed = self.failed.max(generation);
                (self.report)(Diagnostic::EndedUnexpectedly);
            }
            return;
        }
        match (shown.closed, shown.pending) {
            (Some(deadline), _) if now >= deadline => {
                shown.helper.kill();
                self.shown = None;
                (self.report)(Diagnostic::Killed);
            }
            (None, Some((snapshot, at))) if now >= at => self.send(snapshot, now),
            _ => {}
        }
    }

    /// Retire the helper there is, of whatever generation.
    fn retire(&mut self) {
        if let Some(mut shown) = self.shown.take() {
            shown.helper.retire();
        }
    }
}

/// Where the helper is for the executable `exe` (see the module
/// documentation): in its application bundle if `exe` is
/// `…/X.app/Contents/MacOS/<name>`, else beside it. `None` if `exe` has no
/// folder.
#[must_use]
pub fn helper_for(exe: &Path) -> Option<PathBuf> {
    let dir = exe.parent()?;
    let bundle = Some(dir)
        .filter(|dir| dir.file_name().is_some_and(|name| name == "MacOS"))
        .and_then(Path::parent)
        .filter(|contents| contents.file_name().is_some_and(|name| name == "Contents"))
        .and_then(Path::parent)
        .filter(|app| app.extension().is_some_and(|ext| ext == "app"));
    Some(match bundle {
        Some(app) => app.join(BUNDLE_HELPER),
        None => dir.join(HELPER_NAME),
    })
}

/// Where the production helper is: [`helper_for`] the running executable,
/// its symbolic links resolved.
///
/// # Errors
/// [`NotShown::NoExecutable`] when the executable is not known.
pub fn installed_helper() -> Result<PathBuf, NotShown> {
    let exe = std::env::current_exe()
        .and_then(fs::canonicalize)
        .map_err(|_| NotShown::NoExecutable)?;
    helper_for(&exe).ok_or(NotShown::NoExecutable)
}

/// The checks of the module documentation on the helper at `path`.
fn usable(path: &Path) -> Result<(), NotShown> {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return Err(NotShown::Missing(path.to_path_buf()));
    };
    let me = rustix::process::getuid().as_raw();
    let unsafe_ = |why| Err(NotShown::Unsafe(path.to_path_buf(), why));
    if !meta.file_type().is_file() {
        return unsafe_("it is not a regular file");
    }
    if meta.uid() != me && meta.uid() != 0 {
        return unsafe_("it belongs to neither this user nor root");
    }
    if meta.mode() & 0o022 != 0 {
        return unsafe_("group or others may write it");
    }
    if meta.mode() & 0o100 == 0 {
        return Err(NotShown::NotExecutable(path.to_path_buf()));
    }
    Ok(())
}

/// Where a [`ProcessLauncher`] finds its helper.
type Resolve = Box<dyn Fn() -> Result<PathBuf, NotShown> + Send>;

/// The real launcher: the helper process of the module documentation, at
/// the place its resolver names.
pub struct ProcessLauncher {
    resolve: Resolve,
    wake: Option<Wake>,
}

impl ProcessLauncher {
    /// The production launcher: the helper at [`installed_helper`], looked
    /// for again for each generation.
    #[must_use]
    pub fn installed() -> Self {
        Self::resolved_by(Box::new(installed_helper))
    }

    /// The helper at `path`, with the same checks (tests, and programs of
    /// the build other than `scand`).
    #[must_use]
    pub fn at(path: PathBuf) -> Self {
        Self::resolved_by(Box::new(move || Ok(path.clone())))
    }

    /// The helper wherever `resolve` says, with the same checks.
    #[must_use]
    pub fn resolved_by(resolve: Resolve) -> Self {
        Self {
            resolve,
            wake: None,
        }
    }
}

impl Launcher for ProcessLauncher {
    type Helper = ProcessHelper;

    fn launch(&mut self) -> Result<ProcessHelper, NotShown> {
        let path = (self.resolve)()?;
        usable(&path)?;
        let mut command = Command::new(&path);
        command
            .env_clear()
            .env("PATH", PATH)
            .current_dir("/")
            .process_group(0)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if let Some(home) = std::env::var_os("HOME") {
            command.env("HOME", home);
        }
        crate::child_fds::only_the_pipes(&mut command);
        let (mut group, pipes) =
            Group::spawn_then_register(&mut command, KILL_WAIT).map_err(|e| {
                if e.kind() == io::ErrorKind::Interrupted {
                    NotShown::ShuttingDown
                } else {
                    NotShown::CannotStart(e.kind())
                }
            })?;
        let prepared = pipes
            .stdin
            .ok_or_else(|| io::Error::other("no pipe"))
            .and_then(|stdin| {
                // Written without blocking; close-on-exec, so that no later
                // child of the worker holds it open (std makes it so;
                // made sure here).
                fcntl_setfl(&stdin, fcntl_getfl(&stdin)? | OFlags::NONBLOCK)?;
                fcntl_setfd(&stdin, fcntl_getfd(&stdin)? | FdFlags::CLOEXEC)?;
                Ok(stdin)
            });
        match prepared {
            Ok(stdin) => {
                if let (Some(wake), Some(pid)) = (&self.wake, group.pid()) {
                    watch_exit(pid, Arc::clone(wake));
                }
                Ok(ProcessHelper {
                    group,
                    stdin: Some(stdin),
                })
            }
            Err(e) => {
                group.kill_reap_within(KILL_WAIT);
                Err(NotShown::CannotStart(e.kind()))
            }
        }
    }

    fn wake_on_exit(&mut self, wake: Wake) {
        self.wake = Some(wake);
    }
}

/// Call `wake` when the child `pid` exits, from a thread of its own that
/// waits for it with `waitid(WNOWAIT)`: the child stays a zombie for its
/// [`Group`] to reap and signal safely. If the child was reaped already the
/// wait fails at once (and `wake` is called for nothing). Without the
/// thread, the exit is seen at the supervisor's next wake.
fn watch_exit(pid: Pid, wake: Wake) {
    let _ = thread::Builder::new()
        .name("scand-progress-exit".to_owned())
        .spawn(move || {
            let options = WaitIdOptions::EXITED | WaitIdOptions::NOWAIT;
            while let Err(Errno::INTR) = waitid(WaitId::Pid(pid), options) {}
            wake();
        });
}

/// A running helper process: its process group and the writing end of its
/// input. Dropped, it is killed and reaped (bounded).
pub struct ProcessHelper {
    group: Group,
    stdin: Option<ChildStdin>,
}

impl Helper for ProcessHelper {
    fn send(&mut self, line: &[u8]) -> Sent {
        let Some(stdin) = self.stdin.as_mut() else {
            return Sent::Gone;
        };
        loop {
            // A line is never longer than `PIPE_BUF`, so a write to a pipe
            // is all or nothing; a short write, a broken pipe or any other
            // error ends the stream.
            return match stdin.write(line) {
                Ok(n) if n == line.len() => Sent::Written,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => Sent::Full,
                Ok(_) | Err(_) => Sent::Gone,
            };
        }
    }

    fn close(&mut self) {
        self.stdin = None;
    }

    fn exited(&mut self) -> bool {
        self.group.exited().is_some() || self.group.is_reaped()
    }

    fn retire(&mut self) {
        self.stdin = None;
        self.group.terminate();
        if !self.group.reap_within(RETIRE_WAIT) {
            self.group.kill_reap_within(KILL_WAIT);
        }
    }

    fn kill(&mut self) {
        self.stdin = None;
        self.group.kill_reap_within(KILL_WAIT);
    }

    fn shut_down(&mut self, deadline: Instant) {
        let left = || deadline.saturating_duration_since(Instant::now());
        // The end of its input: a helper that has its terminal shows it
        // and goes, one without it goes at once.
        self.stdin = None;
        if self.group.reap_within(left() / 2) {
            return;
        }
        // In its open-menu grace, or not reading.
        self.group.terminate();
        if self.group.reap_within(left() / 2) {
            return;
        }
        // Ignoring `SIGTERM` too; a leader the kernel has not let go of by
        // the deadline goes to a background reaper.
        self.group.kill_reap_within(left());
    }
}

/// The supervisor's thread; stopped (its helper shut down) when dropped,
/// waiting at most [`SHUTDOWN_WAIT`] for it.
pub struct SupervisorThread {
    latest: Arc<Latest>,
    stop: Arc<Stop>,
    /// Disconnected when the thread's function returns.
    done: mpsc::Receiver<()>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for SupervisorThread {
    /// Stop the thread and wait for it until [`SHUTDOWN_WAIT`] from now;
    /// then go on without it.
    ///
    /// A thread still busy then is detached. It starts no helper after the
    /// stop, and the helper it may already be starting cannot outlive the
    /// worker unsupervised: that helper's group is registered with the
    /// program's shutdown as soon as its spawn returns, and the worker's
    /// exit kills it (or, if the shutdown came first, the thread kills it
    /// itself); a helper whose spawn has not returned when the worker
    /// ends reads the end of its input at once (the worker held the
    /// pipe's only writing end, close-on-exec, which its exit or `exec`
    /// closes), and the helper removes its item and ends on that end.
    fn drop(&mut self) {
        let deadline = Instant::now() + SHUTDOWN_WAIT;
        self.stop.set(deadline);
        self.latest.nudge();
        let Some(thread) = self.thread.take() else {
            return;
        };
        match self
            .done
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        {
            Err(RecvTimeoutError::Timeout) => drop(thread),
            Ok(()) | Err(RecvTimeoutError::Disconnected) => {
                let _ = thread.join();
            }
        }
    }
}

/// Start the supervisor of `latest` on a thread of its own, starting
/// helpers with `launcher` and handing its diagnostics, without waiting, to
/// a thread that writes them to `log`. `None` (and a log line) if the
/// thread cannot be started: the jobs then run without a display.
pub fn start<L>(
    latest: Arc<Latest>,
    mut launcher: L,
    log: &Arc<dyn Log>,
) -> Option<SupervisorThread>
where
    L: Launcher + 'static,
{
    let stop = Arc::new(Stop::default());
    let waker = Arc::downgrade(&latest);
    launcher.wake_on_exit(Arc::new(move || {
        if let Some(latest) = waker.upgrade() {
            latest.nudge();
        }
    }));
    let report = queued(log);
    let (finished, done) = mpsc::channel::<()>();
    let spawned = {
        let (latest, stop) = (Arc::clone(&latest), Arc::clone(&stop));
        thread::Builder::new()
            .name("scand-progress-display".to_owned())
            .spawn(move || {
                let _finished = finished;
                let supervisor = Supervisor::new(launcher, report).stopped_by(Arc::clone(&stop));
                run(&latest, supervisor, &stop);
            })
    };
    match spawned {
        Ok(thread) => Some(SupervisorThread {
            latest,
            stop,
            done,
            thread: Some(thread),
        }),
        Err(e) => {
            log.line(&format!(
                "progress display: its thread cannot be started ({}); jobs run without the menu \
                 bar item",
                e.kind()
            ));
            None
        }
    }
}

/// A [`Report`] that hands each diagnostic to a queue of at most
/// [`DIAGNOSTICS`] without waiting (dropping it when the queue is full),
/// and a thread that writes the queue to `log`. That thread waits on the
/// log as any of the worker's loggers does; nothing waits for it, and it
/// ends when the report is dropped and the queue drained.
fn queued(log: &Arc<dyn Log>) -> Report {
    let (queue, diagnostics) = mpsc::sync_channel::<Diagnostic>(DIAGNOSTICS);
    let writer = Arc::clone(log);
    let spawned = thread::Builder::new()
        .name("scand-progress-log".to_owned())
        .spawn(move || {
            for diagnostic in diagnostics {
                writer.line(&diagnostic.to_string());
            }
        });
    match spawned {
        Ok(_) => Box::new(move |diagnostic| {
            let _ = queue.try_send(diagnostic);
        }),
        Err(e) => {
            log.line(&format!(
                "progress display: its log thread cannot be started ({}); its problems are not \
                 logged",
                e.kind()
            ));
            Box::new(drop::<Diagnostic>)
        }
    }
}

/// The supervisor's loop: wait for the slot (or a deadline), handle what
/// came, until stopped; then shut down, with what the last wait gave.
fn run<L: Launcher>(latest: &Latest, mut supervisor: Supervisor<L>, stop: &Stop) {
    let mut got = None;
    while !stop.is_set() {
        let timeout = supervisor.deadline().map_or(Duration::MAX, |at| {
            at.saturating_duration_since(Instant::now())
        });
        got = latest.wait(timeout);
        if stop.is_set() {
            break;
        }
        supervisor.handle(got.take(), latest, Instant::now());
    }
    supervisor.shut_down(got, latest, stop.deadline());
}

#[cfg(test)]
pub(crate) mod testkit;

#[cfg(test)]
mod tests;
