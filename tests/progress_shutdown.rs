//! The program's shutdown (`stop_servers`, which the job worker's
//! self-replacement runs before its `exec`, and `main` on every exit path)
//! kills and reaps a running progress display helper, and starts none
//! after it.
//!
//! A test binary of its own: the shutdown closes the process-wide registry,
//! which no other test may share. The helper is a scripted stand-in that
//! ignores its input's end; no menu bar item is shown.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use rustix::process::{Pid, test_kill_process};
use scand::daemon::Log;
use scand::progress::display::{self, ProcessLauncher};
use scand::progress::{Count, Kind, Latest, Sink, Snapshot, Step};

#[derive(Default)]
struct Lines(Mutex<Vec<String>>);

impl Log for Lines {
    fn line(&self, text: &str) {
        self.0.lock().unwrap().push(text.to_owned());
    }
}

/// Whether `pid` is gone (reaped) within 5 s.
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

fn read_pid(path: &Path) -> i32 {
    let until = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(text) = fs::read_to_string(path) {
            return text.trim().parse().unwrap();
        }
        assert!(Instant::now() < until, "the helper never started");
        thread::sleep(Duration::from_millis(10));
    }
}

fn live(generation: u64) -> Snapshot {
    Snapshot {
        generation,
        sequence: 1,
        kind: Kind::Live,
        step: Step::Feeding,
        count: Count::None,
        started: Instant::now(),
        terminal: None,
    }
}

#[test]
fn shutdown_kills_and_reaps_the_display_helper_and_starts_no_other() {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("scand-progress-shutdown-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let pid_file = dir.join("pid");
    let helper = dir.join("helper");
    fs::write(
        &helper,
        format!(
            "#!/bin/sh\necho $$ > '{0}.tmp'\nmv '{0}.tmp' '{0}'\ntrap '' TERM\nexec sleep 60\n",
            pid_file.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&helper, fs::Permissions::from_mode(0o755)).unwrap();

    let latest = Arc::new(Latest::new());
    let lines = Arc::new(Lines::default());
    let log: Arc<dyn Log> = Arc::clone(&lines) as Arc<dyn Log>;
    let supervisor =
        display::start(Arc::clone(&latest), ProcessLauncher::at(helper), &log).unwrap();
    let g = latest.begin();
    latest.replace(live(g));
    let pid = read_pid(&pid_file);

    // What the worker's self-replacement does before its `exec`.
    let began = Instant::now();
    let stopped = scand::reader::engine::stop_servers();
    assert_eq!(stopped, 1, "the helper's group was registered");
    assert!(
        began.elapsed() < Duration::from_secs(6),
        "{:?}",
        began.elapsed()
    );
    assert!(gone(pid), "the helper was not killed and reaped");

    // A later generation starts no helper.
    fs::remove_file(&pid_file).unwrap();
    latest.seal(g);
    let g2 = latest.begin();
    latest.replace(live(g2));
    let until = Instant::now() + Duration::from_secs(10);
    while !lines
        .0
        .lock()
        .unwrap()
        .iter()
        .any(|line| line.contains("shutting down"))
    {
        assert!(Instant::now() < until, "{:?}", lines.0.lock().unwrap());
        thread::sleep(Duration::from_millis(10));
    }
    assert!(!pid_file.exists(), "a helper started after the shutdown");
    drop(supervisor);
    let _ = fs::remove_dir_all(&dir);
}
