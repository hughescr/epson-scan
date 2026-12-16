//! The process-group guard: the group is signalled only while its leader is
//! not reaped, cleanup is idempotent, and a leader that exits on its own
//! still takes its group with it.

use std::io::{BufRead, BufReader};
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use rustix::process::{Pid, test_kill_process};

use super::Group;

fn spawn(script: &str) -> (Group, Option<std::process::ChildStdout>) {
    let mut child = Command::new("/bin/sh")
        .args(["-c", script])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .process_group(0)
        .spawn()
        .unwrap();
    let stdout = child.stdout.take();
    (Group::new(child), stdout)
}

fn alive(pid: i32) -> bool {
    test_kill_process(Pid::from_raw(pid).unwrap()).is_ok()
}

fn wait_gone(pid: i32) -> bool {
    let until = Instant::now() + Duration::from_secs(3);
    while Instant::now() < until {
        if !alive(pid) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    false
}

#[test]
fn a_leader_that_exited_is_signalled_once_before_it_is_reaped_and_never_after() {
    let (mut group, _) = spawn("exit 0");
    let until = Instant::now() + Duration::from_secs(5);
    while group.exited().is_none() {
        assert!(Instant::now() < until, "the leader never exited");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(group.is_reaped());
    assert_eq!(group.events(), ["signal", "reap"]);
    // Every later cleanup is a no-op: no signal goes to a reaped leader's
    // group, whose id may belong to another process by now.
    assert!(group.exited().is_some());
    group.kill_and_reap();
    group.kill_and_reap();
    assert_eq!(group.events(), ["signal", "reap"]);
}

#[test]
fn kill_and_reap_is_idempotent_and_signals_before_it_reaps() {
    let (mut group, _) = spawn("sleep 600");
    group.kill_and_reap();
    assert_eq!(group.events(), ["signal", "reap"]);
    group.kill_and_reap();
    assert!(group.exited().is_some());
    assert_eq!(group.events(), ["signal", "reap"]);
}

#[test]
fn a_leader_that_exits_on_its_own_takes_its_group_with_it() {
    // The leader starts a descendant in its group and exits at once.
    let (mut group, stdout) = spawn("sleep 600 & echo $!; exit 0");
    let mut line = String::new();
    BufReader::new(stdout.unwrap())
        .read_line(&mut line)
        .unwrap();
    let sleeper: i32 = line.trim().parse().unwrap();
    assert!(alive(sleeper));
    let until = Instant::now() + Duration::from_secs(5);
    while group.exited().is_none() {
        assert!(Instant::now() < until, "the leader never exited");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(wait_gone(sleeper), "the descendant outlived its leader");
}

#[test]
fn dropping_the_guard_kills_the_group() {
    let (group, stdout) = spawn("sleep 600 & echo $!; sleep 600");
    let mut line = String::new();
    BufReader::new(stdout.unwrap())
        .read_line(&mut line)
        .unwrap();
    let sleeper: i32 = line.trim().parse().unwrap();
    drop(group);
    assert!(wait_gone(sleeper));
}

#[test]
fn a_stalled_display_style_spawn_holds_no_lock_a_reader_style_spawn_or_the_shutdown_needs() {
    use std::io::Write as _;
    use std::os::fd::AsRawFd;
    use std::sync::{Mutex, mpsc};

    use super::{Registry, stop_all_in};

    // A registry of the test's own: other tests' spawns cannot hold its
    // lock.
    let registry = Mutex::new(Registry::new());
    // The child stops between `fork` and `exec` until let go: the spawn
    // (the progress display's way) does not return meanwhile.
    let (mut entered_r, entered_w) = std::io::pipe().unwrap();
    let (gate_r, mut gate_w) = std::io::pipe().unwrap();
    let mut held = Command::new("/bin/sleep");
    held.arg("600").stdin(Stdio::null()).process_group(0);
    crate::child_fds::hold_before_exec(&mut held, entered_w.as_raw_fd(), gate_r.as_raw_fd());
    std::thread::scope(|scope| {
        let spawning = scope
            .spawn(|| Group::spawn_then_register_in(&registry, &mut held, Duration::from_secs(1)));
        let _ = crate::child_fds::held_pid(&mut entered_r);
        // An engine server's or the name helper's spawn (which holds the
        // registry's lock across its own spawn) goes on meanwhile.
        let (done, other) = mpsc::channel();
        let registry = &registry;
        scope.spawn(move || {
            let mut command = Command::new("/usr/bin/true");
            command.stdin(Stdio::null()).process_group(0);
            let _ = done.send(Group::spawn_registered_in(registry, &mut command).map(drop));
        });
        let other = other.recv_timeout(Duration::from_secs(5));
        // Let the held spawn go whatever happened, then judge.
        gate_w.write_all(b"x").unwrap();
        let (group, _) = spawning.join().unwrap().unwrap();
        let other = other.expect("a reader-style spawn waited for the stalled one");
        assert!(other.is_ok(), "{other:?}");
        // The held one is registered: the shutdown kills it.
        assert_eq!(stop_all_in(registry), 1);
        assert!(group.is_reaped());
    });
    drop((entered_w, gate_r));
}

#[test]
fn a_child_whose_spawn_was_under_way_when_the_shutdown_ran_is_killed_as_the_spawn_returns() {
    use std::io::Write as _;
    use std::os::fd::AsRawFd;
    use std::sync::Mutex;

    use super::{Registry, stop_all_in};

    let registry = Mutex::new(Registry::new());
    // The child stops between `fork` and `exec` until let go: the spawn
    // does not return meanwhile.
    let (mut entered_r, entered_w) = std::io::pipe().unwrap();
    let (gate_r, mut gate_w) = std::io::pipe().unwrap();
    let mut command = Command::new("/bin/sleep");
    command.arg("600").stdin(Stdio::null()).process_group(0);
    crate::child_fds::hold_before_exec(&mut command, entered_w.as_raw_fd(), gate_r.as_raw_fd());
    std::thread::scope(|scope| {
        let spawning = scope.spawn(|| {
            Group::spawn_then_register_in(&registry, &mut command, Duration::from_secs(1))
        });
        let pid = crate::child_fds::held_pid(&mut entered_r);
        // The shutdown waits for no spawn under way; it finds nothing yet.
        let began = Instant::now();
        assert_eq!(stop_all_in(&registry), 0);
        assert!(began.elapsed() < Duration::from_millis(500));
        gate_w.write_all(b"x").unwrap();
        let spawned = spawning.join().unwrap();
        assert_eq!(
            spawned.err().map(|e| e.kind()),
            Some(std::io::ErrorKind::Interrupted)
        );
        assert!(wait_gone(pid), "the child outlived the shutdown");
    });
    // Nothing is spawned after it.
    let mut later = Command::new("/usr/bin/true");
    later.stdin(Stdio::null()).process_group(0);
    let refused = Group::spawn_then_register_in(&registry, &mut later, Duration::from_secs(1));
    assert_eq!(
        refused.err().map(|e| e.kind()),
        Some(std::io::ErrorKind::Interrupted)
    );
    drop((entered_w, gate_r));
}
