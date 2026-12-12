//! The program's shutdown kills a running Apple model helper and its
//! descendants, and starts no helper after it.
//!
//! A test binary of its own: the shutdown (`stop_servers`) closes the
//! process-wide registry, which no other test may share. The helper is a
//! scripted stand-in that hangs; no model is asked.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use rustix::process::{Pid, test_kill_process};
use scand::namegen::apple::{Bridge, BridgeError, ProcessBridge, Request};

const REQUEST: Request<'static> = Request {
    image: None,
    instructions: "Name it.",
    head: "<page-text>\n",
    text: "Acme Bank monthly statement of your savings account",
    tail: "\n</page-text>\n",
    budget: 4096,
    deadline: None,
};

/// Whether `pid` is gone within 5 s (a killed descendant is reaped by
/// launchd once its parent is gone).
fn gone(pid: i32) -> bool {
    let until = Instant::now() + Duration::from_secs(5);
    while Instant::now() < until {
        if test_kill_process(Pid::from_raw(pid).unwrap()).is_err() {
            return true;
        }
        thread::sleep(Duration::from_millis(10));
    }
    false
}

fn read_pids(pids: &Path) -> (i32, i32) {
    let until = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(text) = fs::read_to_string(pids) {
            let mut numbers = text.split_whitespace().map(|n| n.parse::<i32>().unwrap());
            return (numbers.next().unwrap(), numbers.next().unwrap());
        }
        assert!(Instant::now() < until, "the helper never started");
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn shutdown_kills_the_running_helper_and_its_child_and_starts_no_other() {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("scand-apple-shutdown-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let pids = dir.join("pids");
    let helper = dir.join("helper");
    fs::write(
        &helper,
        format!(
            "#!/bin/sh\ncat >/dev/null\nsleep 60 &\necho \"$$ $!\" > '{0}.tmp'\nmv '{0}.tmp' '{0}'\nsleep 60\n",
            pids.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&helper, fs::Permissions::from_mode(0o755)).unwrap();

    let bridge = ProcessBridge::with_program(helper.clone(), Duration::from_secs(60));
    let asking = {
        let bridge = bridge.clone();
        thread::spawn(move || {
            let began = Instant::now();
            (bridge.name(&REQUEST, None), began.elapsed())
        })
    };
    let (leader, child) = read_pids(&pids);
    // The program's shutdown, as `main` runs it on every exit path.
    let stopped = scand::reader::engine::stop_servers();
    assert_eq!(stopped, 1, "the helper's group was registered");
    let (outcome, took) = asking.join().unwrap();
    assert_eq!(outcome, Err(BridgeError::Stopped));
    assert!(took < Duration::from_secs(10), "{took:?}");
    assert!(gone(leader), "the helper {leader} is still running");
    assert!(gone(child), "its child {child} is still running");

    // After the shutdown no helper starts.
    fs::remove_file(&pids).unwrap();
    assert_eq!(bridge.name(&REQUEST, None), Err(BridgeError::Stopped));
    thread::sleep(Duration::from_millis(300));
    assert!(!pids.exists(), "a helper started after the shutdown");
    let _ = fs::remove_dir_all(&dir);
}
