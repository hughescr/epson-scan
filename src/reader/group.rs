//! A child process that runs in its own process group, and the process-wide
//! registry of the engine servers' groups.
//!
//! # Signalling
//!
//! A process group is named by its leader's process id, and that id can be
//! given to a new process once the leader has been reaped. So the group is
//! only ever signalled while the leader is not yet reaped: either still
//! running, or a zombie (which keeps its id, and with it the group's). The
//! guard peeks at the leader's exit with `waitid(WNOWAIT)` (it stays a
//! zombie), kills the group, and only then reaps it. After the leader is
//! reaped nothing is signalled again. Every cleanup is idempotent.
//!
//! After SIGKILL the wait for the leader is bounded ([`KILL_WAIT`]); a leader
//! that is still there after it (stuck in the kernel) is handed to a
//! background thread that reaps it whenever it goes, and is never signalled
//! again.
//!
//! # The registry
//!
//! The engine servers ([`super::engine`]) are long-lived children in their
//! own process groups: if the program ended without killing them, they would
//! outlive it. Their groups are registered when they are spawned
//! ([`Group::spawn_registered`]), and [`stop_all`] (the program's shutdown,
//! on every exit path) kills and reaps every registered group and refuses
//! every later spawn, so a job thread that is still running cannot start a
//! new server after it. The Apple name model's helper
//! ([`crate::namegen::apple`]) is registered the same way for the second or
//! so it runs, so a shutdown kills it too and starts no new one. These
//! spawns hold the registry's lock across the spawn, so that [`stop_all`]
//! never misses a group. The menu bar progress display's helper
//! ([`crate::progress::display`]) is registered for the job it shows
//! too, but without that lock across its spawn
//! ([`Group::spawn_then_register`]), since nothing may wait for the display:
//! a helper whose spawn was under way when [`stop_all`] ran is killed as
//! soon as its spawn returns. The worker's self-replacement
//! ([`crate::vision::health::restart`], which stops the registered groups
//! before its `exec`) and its exit then reap it, and none starts after.

use std::io;
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, ExitStatus};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::thread;
use std::time::{Duration, Instant};

use rustix::process::{Pid, Signal, WaitId, WaitIdOptions, kill_process_group, waitid};

/// How long the leader may take to go after SIGKILL before the wait gives
/// up (the leader is then reaped in the background).
pub const KILL_WAIT: Duration = Duration::from_secs(5);

/// How often the bounded wait looks at the leader.
const REAP_POLL: Duration = Duration::from_millis(5);

/// The leader and what is known of it.
struct Leader {
    /// `None` once handed to a background reaper.
    child: Option<Child>,
    pid: Option<Pid>,
    /// The leader has been reaped (or handed away): never signal again.
    reaped: bool,
    status: Option<ExitStatus>,
    /// What was done to the leader, in order (`signal`, `reap`), for tests.
    #[cfg(test)]
    events: Vec<&'static str>,
}

impl Leader {
    /// SIGKILL to the whole group, only while the leader is not reaped.
    fn signal(&mut self) {
        if self.reaped {
            return;
        }
        if let Some(pid) = self.pid {
            #[cfg(test)]
            self.events.push("signal");
            let _ = kill_process_group(pid, Signal::KILL);
        }
    }

    /// Whether the leader has exited: peeked without reaping, then the group
    /// is killed (descendants included) and the leader reaped.
    fn poll_exit(&mut self) -> Option<ExitStatus> {
        if self.reaped {
            return self.status;
        }
        let pid = self.pid?;
        let options = WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
        match waitid(WaitId::Pid(pid), options) {
            Ok(Some(_)) => {
                self.signal();
                self.reap(None);
                self.status
            }
            _ => None,
        }
    }

    /// Reap the leader, waiting at most `bound` (`None`: it is known to have
    /// exited). `true` once reaped.
    fn reap(&mut self, bound: Option<Duration>) -> bool {
        if self.reaped {
            return true;
        }
        let Some(child) = self.child.as_mut() else {
            self.reaped = true;
            return true;
        };
        let until = bound.map(|b| Instant::now() + b);
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    self.status = Some(status);
                    self.reaped = true;
                    #[cfg(test)]
                    self.events.push("reap");
                    return true;
                }
                Ok(None) => {}
                // No such child: it cannot be signalled or reaped any more.
                Err(_) => {
                    self.reaped = true;
                    return true;
                }
            }
            match until {
                Some(until) if Instant::now() >= until => return false,
                _ => thread::sleep(REAP_POLL),
            }
        }
    }

    /// Kill the group, then reap the leader within [`KILL_WAIT`]. Idempotent.
    fn kill_and_reap(&mut self) -> bool {
        if self.reaped {
            return true;
        }
        self.signal();
        self.reap(Some(KILL_WAIT))
    }

    /// The last resort of a drop: a leader that did not go in time is reaped
    /// by a thread of its own, and never signalled again.
    fn abandon(&mut self) {
        if self.reaped {
            return;
        }
        if let Some(mut child) = self.child.take() {
            let _ = thread::Builder::new()
                .name("reaper".to_owned())
                .spawn(move || {
                    let _ = child.wait();
                });
        }
        self.reaped = true;
    }
}

type Shared = Arc<Mutex<Leader>>;

fn lock(shared: &Shared) -> std::sync::MutexGuard<'_, Leader> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The child process and its group, killed and reaped when dropped.
pub(crate) struct Group {
    shared: Shared,
}

impl Group {
    /// Guard `child`, which was spawned as the leader of its own process
    /// group ([`std::os::unix::process::CommandExt::process_group`]`(0)`).
    pub(crate) fn new(child: Child) -> Self {
        let pid = i32::try_from(child.id()).ok().and_then(Pid::from_raw);
        Self {
            shared: Arc::new(Mutex::new(Leader {
                child: Some(child),
                pid,
                reaped: false,
                status: None,
                #[cfg(test)]
                events: Vec::new(),
            })),
        }
    }

    /// What was done to the leader so far (`signal`, `reap`), in order.
    #[cfg(test)]
    pub(crate) fn events(&self) -> Vec<&'static str> {
        lock(&self.shared).events.clone()
    }

    /// Spawn `command` (which must put the child in its own process group)
    /// and register its group, so that [`stop_all`] kills it. After
    /// [`stop_all`] nothing is spawned.
    ///
    /// # Errors
    /// The spawn's error, or [`io::ErrorKind::Interrupted`] after
    /// [`stop_all`].
    pub(crate) fn spawn_registered(command: &mut Command) -> io::Result<(Self, Pipes)> {
        Self::spawn_registered_in(&REGISTRY, command)
    }

    /// [`Group::spawn_registered`] with `registry` (tests: one of their
    /// own).
    fn spawn_registered_in(
        registry: &Mutex<Registry>,
        command: &mut Command,
    ) -> io::Result<(Self, Pipes)> {
        let mut registry = registry.lock().unwrap_or_else(PoisonError::into_inner);
        if registry.closed {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "the program is shutting down; no helper process is started",
            ));
        }
        let mut child = command.spawn()?;
        // The pipes go to the caller; the guard keeps the process.
        let pipes = Pipes {
            stdin: child.stdin.take(),
            stdout: child.stdout.take(),
            stderr: child.stderr.take(),
        };
        let group = Self::new(child);
        registry.groups.retain(|g| g.strong_count() > 0);
        registry.groups.push(Arc::downgrade(&group.shared));
        Ok((group, pipes))
    }

    /// Spawn `command` (which must put the child in its own process group)
    /// and register its group, like [`Group::spawn_registered`], but
    /// without holding the registry's lock across the spawn: a spawn that
    /// stalls (a slow `exec`) holds up no other spawn and not [`stop_all`].
    /// For the progress display's helper, which nothing may wait for.
    ///
    /// Nothing is spawned once [`stop_all`] has run. If it runs while the
    /// spawn is under way, the child is killed and reaped here within
    /// `kill_wait` (then handed to a background reaper) as soon as the
    /// spawn returns, and the spawn reports the shutdown. A child whose
    /// spawn has not returned when the process replaces itself or ends is
    /// in no registry; the caller's design must cover it (the display's
    /// helper reads its standard input, whose only writing end is this
    /// process's, close-on-exec: it reads the end of its input and goes).
    ///
    /// # Errors
    /// The spawn's error, or [`io::ErrorKind::Interrupted`] after
    /// [`stop_all`].
    pub(crate) fn spawn_then_register(
        command: &mut Command,
        kill_wait: Duration,
    ) -> io::Result<(Self, Pipes)> {
        Self::spawn_then_register_in(&REGISTRY, command, kill_wait)
    }

    /// [`Group::spawn_then_register`] with `registry` (tests: one of their
    /// own, which they may close).
    fn spawn_then_register_in(
        registry: &Mutex<Registry>,
        command: &mut Command,
        kill_wait: Duration,
    ) -> io::Result<(Self, Pipes)> {
        let refused = || {
            io::Error::new(
                io::ErrorKind::Interrupted,
                "the program is shutting down; no helper process is started",
            )
        };
        if registry
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .closed
        {
            return Err(refused());
        }
        let mut child = command.spawn()?;
        let pipes = Pipes {
            stdin: child.stdin.take(),
            stdout: child.stdout.take(),
            stderr: child.stderr.take(),
        };
        let mut group = Self::new(child);
        {
            let mut registry = registry.lock().unwrap_or_else(PoisonError::into_inner);
            if !registry.closed {
                registry.groups.retain(|g| g.strong_count() > 0);
                registry.groups.push(Arc::downgrade(&group.shared));
                return Ok((group, pipes));
            }
        }
        // The shutdown began during the spawn: this child is not left.
        drop(pipes);
        group.kill_reap_within(kill_wait);
        Err(refused())
    }

    /// The leader's process id (`None` if it does not fit one).
    pub(crate) fn pid(&self) -> Option<Pid> {
        lock(&self.shared).pid
    }

    /// Whether the leader has exited; if it has, the group is killed and the
    /// leader reaped (in that order).
    pub(crate) fn exited(&mut self) -> Option<ExitStatus> {
        lock(&self.shared).poll_exit()
    }

    /// Whether the leader has been reaped (or handed to a background
    /// reaper).
    pub(crate) fn is_reaped(&self) -> bool {
        lock(&self.shared).reaped
    }

    /// Kill the whole group and reap the leader, waiting at most
    /// [`KILL_WAIT`]. Idempotent.
    pub(crate) fn kill_and_reap(&mut self) {
        lock(&self.shared).kill_and_reap();
    }

    /// SIGTERM to the whole group, only while the leader is not reaped: a
    /// request to end, which [`Group::reap_within`] then waits for.
    pub(crate) fn terminate(&mut self) {
        let leader = lock(&self.shared);
        if leader.reaped {
            return;
        }
        if let Some(pid) = leader.pid {
            let _ = kill_process_group(pid, Signal::TERM);
        }
    }

    /// Wait at most `bound` for the leader to exit, signalling nothing
    /// before it has; once it has, the group is killed and the leader reaped
    /// (as [`Group::exited`] does). `true` once reaped.
    pub(crate) fn reap_within(&mut self, bound: Duration) -> bool {
        let until = Instant::now() + bound;
        loop {
            let mut leader = lock(&self.shared);
            if leader.reaped || leader.poll_exit().is_some() {
                return true;
            }
            drop(leader);
            if Instant::now() >= until {
                return false;
            }
            thread::sleep(REAP_POLL);
        }
    }

    /// Kill the whole group and reap the leader within `budget`; a leader
    /// still there after it is handed to a background reaper (and never
    /// signalled again), so this is the only wait: dropping the guard
    /// afterwards waits for nothing. Idempotent.
    pub(crate) fn kill_reap_within(&mut self, budget: Duration) {
        let mut leader = lock(&self.shared);
        if leader.reaped {
            return;
        }
        leader.signal();
        if !leader.reap(Some(budget)) {
            leader.abandon();
        }
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        let mut leader = lock(&self.shared);
        if !leader.kill_and_reap() {
            leader.abandon();
        }
    }
}

/// The pipes of a child spawned by [`Group::spawn_registered`].
pub(crate) struct Pipes {
    pub stdin: Option<ChildStdin>,
    pub stdout: Option<ChildStdout>,
    pub stderr: Option<ChildStderr>,
}

/// The registered groups.
struct Registry {
    /// [`stop_all`] ran: nothing more is spawned.
    closed: bool,
    groups: Vec<Weak<Mutex<Leader>>>,
}

impl Registry {
    const fn new() -> Self {
        Self {
            closed: false,
            groups: Vec::new(),
        }
    }
}

static REGISTRY: Mutex<Registry> = Mutex::new(Registry::new());

/// Whether [`stop_all`] has run: the program is shutting down.
pub(crate) fn shutting_down() -> bool {
    REGISTRY
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .closed
}

/// Kill and reap every registered group, and refuse every later
/// [`Group::spawn_registered`]. The program's shutdown calls it on every exit
/// path. Returns how many groups were still there.
pub fn stop_all() -> usize {
    stop_all_in(&REGISTRY)
}

/// [`stop_all`] of `registry`.
fn stop_all_in(registry: &Mutex<Registry>) -> usize {
    let groups = {
        let mut registry = registry.lock().unwrap_or_else(PoisonError::into_inner);
        registry.closed = true;
        std::mem::take(&mut registry.groups)
    };
    let mut live = 0;
    for shared in groups.iter().filter_map(Weak::upgrade) {
        let mut leader = lock(&shared);
        if !leader.reaped {
            live += 1;
        }
        if !leader.kill_and_reap() {
            leader.abandon();
        }
    }
    live
}

#[cfg(test)]
mod tests;
