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
