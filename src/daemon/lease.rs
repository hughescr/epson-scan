//! The service's two locks, kept as files in the spool folder (whose name
//! starts with a dot, so start-up recovery never takes them for jobs):
//!
//! * [`DAEMON_LOCK`]: held by a `scand daemon` (not `--observe-only`) for
//!   as long as it runs. A second daemon on the same spool refuses to start,
//!   and `scand install` refuses to start the service while a daemon that is
//!   not the login job's holds it. The holder writes its process id into the
//!   file, and the file's modification time is when that daemon started.
//! * [`WORKER_LEASE`]: held by a job worker while it works: from before a
//!   job connects to the scanner until the job's end is sent, and around
//!   start-up recovery. A worker that ends while it works (a stop, a lost
//!   daemon, a job that needs a fresh process) keeps it until the process
//!   itself has ended. So while the lease is held, a scan may be feeding or
//!   a job's pages may be half processed: `scand install` and `scand
//!   uninstall` wait for it before they replace or remove anything, and a
//!   starting daemon's start-up worker waits for it before recovery (so a
//!   job an earlier worker still holds is finished as soon as that worker
//!   has ended, not skipped until the next start), and a job worker that
//!   cannot take it does not open the scanner.
//!
//! Both are `flock`s, released by the system when the holder's descriptor
//! closes, at the latest when its process ends: a crashed holder leaves no
//! stale lock. The descriptors are close-on-exec and close-on-fork, so no
//! child (an engine server, the name helper) ever holds them. The files are
//! opened without following a symbolic link and must be regular files owned
//! by this user.

use std::fs::File;
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use rustix::fs::{FlockOperation, Mode, OFlags};

use crate::publish::{current_uid, ensure_private_dir};
use crate::spool::O_CLOFORK;

/// The daemon's lock, in the spool folder.
pub const DAEMON_LOCK: &str = ".daemon.lock";

/// The job worker's lease, in the spool folder.
pub const WORKER_LEASE: &str = ".worker.lock";

/// How often a wait for a lock looks again.
pub const POLL: Duration = Duration::from_millis(100);

/// The daemon's lock of `spool_root`.
#[must_use]
pub fn daemon_lock(spool_root: &Path) -> PathBuf {
    spool_root.join(DAEMON_LOCK)
}

/// The worker's lease of `spool_root`.
#[must_use]
pub fn worker_lease(spool_root: &Path) -> PathBuf {
    spool_root.join(WORKER_LEASE)
}

/// A lock this process holds; released when dropped, or when the process
/// ends.
#[derive(Debug)]
pub struct Held {
    file: File,
}

impl Held {
    /// Keep the lock until this process has ended: its descriptor is never
    /// closed before then (the worker that ends while it works).
    pub fn until_exit(self) {
        std::mem::forget(self.file);
    }
}

/// Who holds a lock, as another process sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Free,
    /// Held, by the process whose id the file names (if it names one).
    Held(Option<u32>),
}

fn untrusted(path: &Path, why: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        format!("{}: {why}", path.display()),
    )
}

/// Open `path` as a lock file: never through a symbolic link, close-on-exec
/// and close-on-fork, and only if it is a regular file owned by this user.
fn open_lock(path: &Path, create: bool) -> io::Result<File> {
    let mut flags =
        OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK | OFlags::from_bits_retain(O_CLOFORK);
    flags |= if create {
        OFlags::RDWR | OFlags::CREATE
    } else {
        OFlags::RDONLY
    };
    let fd = match rustix::fs::open(path, flags, Mode::from_raw_mode(0o600)) {
        Ok(fd) => fd,
        Err(rustix::io::Errno::LOOP) => return Err(untrusted(path, "is a symbolic link")),
        Err(e) => return Err(e.into()),
    };
    let file = File::from(fd);
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(untrusted(path, "is not a regular file"));
    }
    if meta.uid() != current_uid() {
        return Err(untrusted(path, "is not owned by this user"));
    }
    Ok(file)
}

/// The process id written in a lock file.
fn holder(file: &File) -> Option<u32> {
    let mut buf = [0_u8; 24];
    let n = file.read_at(&mut buf, 0).ok()?;
    std::str::from_utf8(&buf[..n]).ok()?.trim().parse().ok()
}

/// Take the lock at `path` if no process holds it, creating the file (and
/// its folder, owner only) if missing; `None` if another process holds it.
/// The holder's process id is written into the file.
///
/// # Errors
/// The folder or the file fails the checks of the module documentation, or
/// cannot be created or locked.
pub fn try_take(path: &Path) -> io::Result<Option<Held>> {
    if let Some(dir) = path.parent() {
        ensure_private_dir(dir, current_uid())?;
    }
    let file = open_lock(path, true)?;
    match rustix::fs::flock(&file, FlockOperation::NonBlockingLockExclusive) {
        Ok(()) => {}
        Err(rustix::io::Errno::WOULDBLOCK) => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    let pid = format!("{}\n", std::process::id());
    file.set_len(0)?;
    file.write_all_at(pid.as_bytes(), 0)?;
    Ok(Some(Held { file }))
}

/// Take the lock at `path`, waiting while another process holds it, at most
/// until `deadline` (if any) and only until `stop` is set; `on_wait` is
/// called once, with the holder's process id, if it has to wait. `None`: the
/// wait ended without the lock.
///
/// # Errors
/// As [`try_take`].
pub fn take_waiting(
    path: &Path,
    stop: &AtomicBool,
    deadline: Option<Instant>,
    mut on_wait: impl FnMut(Option<u32>),
) -> io::Result<Option<Held>> {
    let mut waited = false;
    loop {
        if let Some(held) = try_take(path)? {
            return Ok(Some(held));
        }
        if !waited {
            waited = true;
            let pid = match probe(path) {
                Ok(State::Held(pid)) => pid,
                _ => None,
            };
            on_wait(pid);
        }
        if stop.load(Ordering::SeqCst) || deadline.is_some_and(|d| Instant::now() >= d) {
            return Ok(None);
        }
        std::thread::sleep(POLL);
    }
}

/// Whether some process holds the lock at `path`, without taking it (a
/// shared lock, let go at once, so that two lookers never get in each
/// other's way). A missing file is a free lock.
///
/// # Errors
/// The file fails the checks of the module documentation.
pub fn probe(path: &Path) -> io::Result<State> {
    let file = match open_lock(path, false) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(State::Free),
        Err(e) => return Err(e),
    };
    match rustix::fs::flock(&file, FlockOperation::NonBlockingLockShared) {
        Ok(()) => Ok(State::Free),
        Err(rustix::io::Errno::WOULDBLOCK) => Ok(State::Held(holder(&file))),
        Err(e) => Err(e.into()),
    }
}

/// When the lock at `path` was last taken (its file's modification time),
/// if a process holds it now.
#[must_use]
pub fn held_since(path: &Path) -> Option<std::time::SystemTime> {
    match probe(path) {
        Ok(State::Held(_)) => open_lock(path, false)
            .ok()?
            .metadata()
            .ok()?
            .modified()
            .ok(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::testdir::Scratch;

    #[test]
    fn a_lock_is_held_until_dropped_and_its_holder_is_named() {
        let scratch = Scratch::new("lease");
        let root = scratch.path("spool");
        let path = worker_lease(&root);
        assert_eq!(probe(&path).unwrap(), State::Free, "no file: free");
        let held = try_take(&path).unwrap().expect("taken");
        assert_eq!(probe(&path).unwrap(), State::Held(Some(std::process::id())));
        // A second descriptor of this very process is refused too.
        assert!(try_take(&path).unwrap().is_none());
        assert!(held_since(&path).is_some());
        drop(held);
        assert_eq!(probe(&path).unwrap(), State::Free);
        assert!(held_since(&path).is_none());
        assert!(try_take(&path).unwrap().is_some());
    }

    #[test]
    fn a_wait_takes_the_lock_once_the_holder_lets_go_and_ends_on_stop_or_deadline() {
        let scratch = Scratch::new("lease");
        let path = worker_lease(&scratch.path("spool"));
        let held = try_take(&path).unwrap().unwrap();
        let stop = AtomicBool::new(false);
        // A deadline ends the wait without the lock.
        let mut told = Vec::new();
        let none = take_waiting(
            &path,
            &stop,
            Some(Instant::now() + Duration::from_millis(150)),
            |pid| told.push(pid),
        )
        .unwrap();
        assert!(none.is_none());
        assert_eq!(
            told,
            [Some(std::process::id())],
            "told once, with the holder"
        );
        // A stop ends it too.
        stop.store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(take_waiting(&path, &stop, None, |_| {}).unwrap().is_none());
        stop.store(false, std::sync::atomic::Ordering::SeqCst);
        // Released meanwhile: taken.
        let letting_go = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            drop(held);
        });
        let started = Instant::now();
        let taken = take_waiting(&path, &stop, None, |_| {}).unwrap();
        assert!(taken.is_some());
        assert!(started.elapsed() >= Duration::from_millis(150));
        letting_go.join().unwrap();
    }

    #[test]
    fn a_lock_file_that_is_a_symbolic_link_or_not_a_file_is_refused() {
        let scratch = Scratch::new("lease");
        let root = scratch.path("spool");
        std::fs::create_dir(&root).unwrap();
        std::fs::set_permissions(&root, std::os::unix::fs::PermissionsExt::from_mode(0o700))
            .unwrap();
        let target = scratch.path("elsewhere");
        std::fs::write(&target, "").unwrap();
        std::os::unix::fs::symlink(&target, daemon_lock(&root)).unwrap();
        let e = try_take(&daemon_lock(&root)).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::PermissionDenied, "{e}");
        assert!(probe(&daemon_lock(&root)).is_err());
        std::fs::create_dir(worker_lease(&root)).unwrap();
        assert!(try_take(&worker_lease(&root)).is_err());
    }
}
