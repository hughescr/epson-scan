//! The one `unsafe` of the helper programs `scand` starts (the Apple name
//! model's `scand-apple-name`, [`crate::namegen::apple`], and the menu bar
//! progress display's `scand-progress`, [`crate::progress::display`]): no
//! descriptor of `scand` other than the helper's three standard descriptors
//! reaches the helper.
//!
//! Every file `scand` opens through std is close-on-exec already, but a
//! descriptor opened by a framework or library without that flag would be
//! inherited by every child. So, in the child, after `fork` and before
//! `exec` (a `pre_exec` hook), every descriptor number from 3 up to a bound
//! is marked close-on-exec; `exec` then closes them all. Descriptors 0 to 2
//! are the pipes (or `/dev/null`) std has just put in place. They are
//! marked, not closed: std reports a failed `exec` to the parent through a
//! close-on-exec pipe of its own, which must stay open until the `exec`.
//!
//! # The bound
//!
//! The child cannot list its descriptors (`opendir` is not
//! async-signal-safe), so the numbers are walked up to a bound taken in the
//! parent just before the spawn: the size of the descriptor table
//! (`getdtablesize`, the `RLIMIT_NOFILE` soft limit capped by the system's
//! per-process limit), above which no descriptor can be opened, or one past
//! the highest descriptor `/dev/fd` lists if that is higher (a descriptor
//! opened before the limit was lowered stays open). So a descriptor that
//! another thread opens between the bound and the `fork` is below it and
//! marked too; only a thread that raised the limit in that interval and
//! opened a descriptor above the old one could escape, and `scand` never
//! raises it. Walking the whole table costs about 20 ms in the child at the
//! system's largest table (245,760), nothing at launchd's default of 256.
//!
//! # Failing closed
//!
//! The hook calls raw `fcntl` alone (async-signal-safe), allocates nothing
//! and names descriptors only by number (a number that is not open fails
//! with `EBADF` and is skipped). Any other failure, to read or to set a
//! descriptor's flags, makes the hook fail: the child then does not run the
//! helper, and the spawn fails with that error. If the bound cannot be
//! taken (`/dev/fd` cannot be listed), the hook fails every spawn the same
//! way.
#![allow(unsafe_code)]

use std::fs;
use std::io;
use std::os::fd::RawFd;
use std::os::unix::process::CommandExt;
use std::process::Command;

/// One past the highest descriptor number that can be open in this process
/// now: see the module documentation. `None` if `/dev/fd` cannot be listed.
fn bound() -> Option<RawFd> {
    // SAFETY: `getdtablesize` takes nothing and only reads limits.
    let table = unsafe { libc::getdtablesize() };
    let mut highest: RawFd = 2;
    for entry in fs::read_dir("/dev/fd").ok()? {
        let name = entry.ok()?.file_name();
        // Every entry is a number; anything else is a listing not understood.
        highest = highest.max(name.to_str()?.parse::<RawFd>().ok()?);
    }
    Some(table.max(highest.saturating_add(1)))
}

/// Mark every descriptor from 3 below `bound` close-on-exec. For the child
/// between `fork` and `exec`: raw `fcntl` only, nothing allocated.
///
/// # Errors
/// The first failure other than a number that is not open (`EBADF`).
fn mark_all_below(bound: RawFd) -> io::Result<()> {
    for fd in 3..bound {
        // SAFETY: `fcntl` with `F_GETFD` and `F_SETFD` reads and sets one
        // descriptor's flags; a number that is not open fails with `EBADF`.
        // No Rust object refers to these numbers in the child.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if flags == -1 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() == Some(libc::EBADF) {
                continue;
            }
            return Err(error);
        }
        if flags & libc::FD_CLOEXEC == 0
            // SAFETY: as above.
            && unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) } == -1
        {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Make `command`'s child mark every inherited descriptor above 2
/// close-on-exec before it runs the program, or not run it at all (see the
/// module documentation).
pub(crate) fn only_the_pipes(command: &mut Command) {
    let bound = bound();
    // SAFETY: the hook runs in the child between `fork` and `exec`, where
    // only async-signal-safe calls are allowed: it calls `fcntl` alone (and
    // reads `errno`), allocates nothing and touches no lock.
    unsafe {
        command.pre_exec(move || match bound {
            Some(bound) => mark_all_below(bound),
            // Isolation cannot be established: the helper is not run.
            None => Err(io::Error::from_raw_os_error(libc::EMFILE)),
        });
    }
}

/// Make `command`'s child stop before its `exec` until the parent lets it
/// go: it writes its process id (4 bytes, native order) to `entered`, then
/// reads one byte from `gate`. Both are the numbers of open descriptors (of
/// pipes) that the test keeps open until the spawn has returned. So a test
/// can hold a spawn inside `fork`/`exec`, as a slow start of the program
/// would.
#[cfg(test)]
pub(crate) fn hold_before_exec(command: &mut Command, entered: RawFd, gate: RawFd) {
    // SAFETY: in the child, `getpid`, `write` and `read` on two descriptors
    // the test keeps open: all async-signal-safe, nothing allocated.
    unsafe {
        command.pre_exec(move || {
            let pid = libc::getpid().to_ne_bytes();
            let _ = libc::write(entered, pid.as_ptr().cast(), pid.len());
            let mut byte = [0_u8; 1];
            let _ = libc::read(gate, byte.as_mut_ptr().cast(), 1);
            Ok(())
        });
    }
}

/// The process id a child held by [`hold_before_exec`] wrote.
#[cfg(test)]
pub(crate) fn held_pid(entered: &mut impl std::io::Read) -> i32 {
    let mut pid = [0_u8; 4];
    entered.read_exact(&mut pid).unwrap();
    i32::from_ne_bytes(pid)
}

#[cfg(test)]
mod tests;
