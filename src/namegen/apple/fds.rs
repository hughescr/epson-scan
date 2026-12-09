//! The one `unsafe` of the Apple model bridge: no descriptor of `scand`
//! other than the helper's three pipes reaches the helper.
//!
//! Every file `scand` opens through std is close-on-exec already, but a
//! descriptor opened by a framework or library without that flag would be
//! inherited by every child. So, in the child, after `fork` and before
//! `exec` (a `pre_exec` hook), every descriptor from 3 up to the highest one
//! `scand` had open just before the spawn is marked close-on-exec; `exec`
//! then closes them all. Only `fcntl` is called there, which is
//! async-signal-safe, and nothing is allocated. Descriptors 0 to 2 are the
//! pipes std has just put in place.
#![allow(unsafe_code)]

use std::fs;
use std::os::fd::{BorrowedFd, RawFd};
use std::os::unix::process::CommandExt;
use std::process::Command;

use rustix::io::{FdFlags, fcntl_getfd, fcntl_setfd};

/// The highest descriptor this process has open now (`/dev/fd`), at least 2.
fn highest_open() -> RawFd {
    // Without the listing: a bound well above what `scand` opens.
    fs::read_dir("/dev/fd")
        .map_or(1024, |entries| {
            entries
                .filter_map(|e| e.ok()?.file_name().to_str()?.parse::<RawFd>().ok())
                .max()
                .unwrap_or(2)
        })
        .max(2)
}

/// Make `command`'s child mark every inherited descriptor above 2
/// close-on-exec before it runs the program.
pub(super) fn only_the_pipes(command: &mut Command) {
    let highest = highest_open();
    // SAFETY: the hook runs in the child between `fork` and `exec`, where
    // only async-signal-safe calls are allowed: it calls `fcntl` alone and
    // allocates nothing. Each `BorrowedFd` lives only for its two calls, in
    // a single-threaded child where nothing else closes descriptors; one
    // that is not open makes `fcntl` fail with `EBADF`, which is ignored.
    unsafe {
        command.pre_exec(move || {
            for raw in 3..=highest {
                let fd = BorrowedFd::borrow_raw(raw);
                if let Ok(flags) = fcntl_getfd(fd) {
                    let _ = fcntl_setfd(fd, flags | FdFlags::CLOEXEC);
                }
            }
            Ok(())
        });
    }
}
