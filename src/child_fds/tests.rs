//! The isolation of a helper's descriptors holds whatever another thread
//! opens while the helper is spawned.

use std::fs::File;
use std::os::fd::{AsRawFd, RawFd};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

use super::only_the_pipes;

/// The descriptors `/bin/ls` sees open in itself: its standard three and
/// the two it opens itself to list `/dev/fd` (the lowest free numbers),
/// plus every descriptor it inherited, which either shows as a number of
/// its own or pushes those two up.
fn listing(isolated: bool) -> Vec<String> {
    let mut command = Command::new("/bin/ls");
    command.args(["-1", "/dev/fd"]).stdin(Stdio::null());
    if isolated {
        only_the_pipes(&mut command);
    }
    let output = command.output().unwrap();
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect()
}

#[test]
fn descriptors_another_thread_opens_during_the_spawns_never_reach_the_child() {
    // At rest: the standard three and `ls`'s own, nothing inherited.
    let expected = listing(true);
    assert_eq!(expected, ["0", "1", "2", "3", "4"]);
    // A second thread opens inheritable descriptors (`dup` never sets
    // close-on-exec) without pause, a hundred at a time, while the spawns
    // run: each `fork` happens with some of them freshly open, numbers
    // above whatever was open when the spawn began included.
    let null = Arc::new(File::open("/dev/null").unwrap());
    let stop = Arc::new(AtomicBool::new(false));
    let count = Arc::new(AtomicUsize::new(0));
    let opener = {
        let (null, stop, opened) = (Arc::clone(&null), Arc::clone(&stop), Arc::clone(&count));
        thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let mut held: Vec<RawFd> = Vec::with_capacity(100);
                for _ in 0..100 {
                    // SAFETY: `dup` of a descriptor this test owns; the copy
                    // is this thread's and closed below.
                    let fd = unsafe { libc::dup(null.as_raw_fd()) };
                    assert!(fd >= 0);
                    // SAFETY: as above.
                    let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
                    assert_eq!(flags & libc::FD_CLOEXEC, 0, "inheritable");
                    held.push(fd);
                }
                opened.fetch_add(held.len(), Ordering::Relaxed);
                for fd in held {
                    // SAFETY: closes only the copies made above.
                    unsafe { libc::close(fd) };
                }
            }
        })
    };
    let mut leaked = Vec::new();
    for _ in 0..40 {
        let seen = listing(true);
        if seen != expected {
            leaked.push(seen);
        }
    }
    // Without the isolation the same race does reach the child.
    let mut plain_leaked = false;
    for _ in 0..200 {
        if listing(false) != expected {
            plain_leaked = true;
            break;
        }
    }
    stop.store(true, Ordering::Relaxed);
    opener.join().unwrap();
    assert!(count.load(Ordering::Relaxed) > 0);
    assert!(leaked.is_empty(), "inherited: {leaked:?}");
    assert!(plain_leaked, "the race never reached an unprotected child");
}
