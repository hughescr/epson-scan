//! The `curl` argument vector, its status line, and [`Curl`] driving a fake
//! child (a shell script in `curl`'s place): large standard error, a stall,
//! a non-zero exit, a sink that fails, and an interrupt. Nothing here uses
//! the network or sends a signal to the test process.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::{Curl, Fetch, FetchError, SinkError, curl_args, split_status, time_limit};
use crate::testdir::Scratch;

const URL: &str = "https://huggingface.co/a/b/resolve/0123/x.json";

#[test]
fn curl_speaks_https_only_ignores_curlrc_resumes_by_offset_and_has_a_time_limit() {
    let args = curl_args(URL, 0, Duration::from_secs(300));
    assert_eq!(args[0], "-q", "-q must come first to be honoured");
    for pair in [
        ["--proto", "=https"],
        ["--proto-redir", "=https"],
        ["--output", "-"],
        ["--max-time", "300"],
    ] {
        assert!(
            args.windows(2).any(|w| w[0] == pair[0] && w[1] == pair[1]),
            "{pair:?} in {args:?}"
        );
    }
    for flag in ["--fail", "--tlsv1.2", "--location"] {
        assert!(args.iter().any(|a| a == flag), "{flag}");
    }
    assert!(!args.iter().any(|a| a == "--continue-at"));
    assert!(
        !args
            .iter()
            .any(|a| a.contains("uthorization") || a == "--netrc" || a == "-n")
    );
    assert_eq!(&args[args.len() - 2..], ["--", URL]);
    let resumed = curl_args("https://huggingface.co/x", 1234, Duration::from_secs(1));
    assert!(
        resumed
            .windows(2)
            .any(|w| w[0] == "--continue-at" && w[1] == "1234")
    );
    // In proportion to the size: about six hours for 1.1 GB.
    assert_eq!(time_limit(0), Duration::from_secs(120));
    assert_eq!(time_limit(1_100_000_000), Duration::from_secs(120 + 22_000));
}

#[test]
fn the_status_is_the_last_line_of_standard_error() {
    assert_eq!(
        split_status("curl: (22) The requested URL returned error: 404\n\n404\n"),
        (
            Some(404),
            "curl: (22) The requested URL returned error: 404".to_owned()
        )
    );
    assert_eq!(split_status("\n200\n"), (Some(200), String::new()));
    assert_eq!(
        split_status("curl: (6) Could not resolve host\n\n000\n").0,
        Some(0)
    );
}

/// A fake `curl`: `script` run by `/bin/sh`, its process id written to
/// `pid` first (`$$`; the script `exec`s what should be killed).
struct Fake {
    _scratch: Scratch,
    program: PathBuf,
    pid: PathBuf,
}

fn fake(script: &str) -> Fake {
    let scratch = Scratch::new("fake-curl");
    let program = scratch.path("curl");
    let pid = scratch.path("pid");
    fs::write(
        &program,
        format!("#!/bin/sh\necho $$ > '{}'\n{script}\n", pid.display()),
    )
    .unwrap();
    fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
    Fake {
        _scratch: scratch,
        program,
        pid,
    }
}

fn one_second(_: u64) -> Duration {
    Duration::from_secs(1)
}

fn a_minute(_: u64) -> Duration {
    Duration::from_secs(60)
}

/// Fetch with the fake child; the bytes received, the result, the time.
fn run(
    f: &Fake,
    limit: fn(u64) -> Duration,
    interrupt: Arc<AtomicBool>,
    sink_fails: bool,
) -> (Vec<u8>, Result<(), FetchError>, Duration) {
    let mut curl = Curl::fake(f.program.clone(), interrupt, limit);
    let mut got = Vec::new();
    let started = Instant::now();
    let result = curl.fetch(URL, 0, 10, &mut |bytes: &[u8]| {
        if sink_fails {
            return Err(SinkError::Local("No space left on device".to_owned()));
        }
        got.extend_from_slice(bytes);
        Ok(())
    });
    (got, result, started.elapsed())
}

/// The child whose id the fake wrote is gone (killed and reaped).
fn assert_reaped(pid_file: &Path) {
    let pid: i32 = fs::read_to_string(pid_file)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let pid = rustix::process::Pid::from_raw(pid).unwrap();
    assert_eq!(
        rustix::process::test_kill_process(pid),
        Err(rustix::io::Errno::SRCH),
        "the child is gone"
    );
}

#[test]
fn a_large_standard_error_does_not_block_the_transfer() {
    let f = fake(
        "head -c 1000000 /dev/zero | tr '\\0' e >&2\nprintf hello\nprintf '\\n200\\n' >&2\nexit 0",
    );
    let (got, result, _) = run(&f, a_minute, Arc::new(AtomicBool::new(false)), false);
    assert_eq!(result, Ok(()));
    assert_eq!(got, b"hello");
}

#[test]
fn a_stalled_child_is_killed_and_reaped_at_the_time_limit() {
    let f = fake("printf abc\nexec sleep 30");
    let (got, result, took) = run(&f, one_second, Arc::new(AtomicBool::new(false)), false);
    assert!(
        matches!(&result, Err(FetchError::Failed(why)) if why.contains("time limit")),
        "{result:?}"
    );
    assert_eq!(got, b"abc");
    assert!(took < Duration::from_secs(10), "{took:?}");
    assert_reaped(&f.pid);
}

#[test]
fn a_non_zero_exit_says_why() {
    let f =
        fake("printf 'curl: (22) The requested URL returned error: 404\\n\\n404\\n' >&2\nexit 22");
    let (_, result, _) = run(&f, a_minute, Arc::new(AtomicBool::new(false)), false);
    assert_eq!(result, Err(FetchError::NotFound(404)));
    let f = fake("printf 'curl: (6) Could not resolve host: x\\n\\n000\\n' >&2\nexit 6");
    let (_, result, _) = run(&f, a_minute, Arc::new(AtomicBool::new(false)), false);
    assert_eq!(
        result,
        Err(FetchError::Failed(
            "curl: (6) Could not resolve host: x".to_owned()
        ))
    );
}

#[test]
fn a_failed_write_here_is_a_local_error_and_the_child_is_reaped() {
    let f = fake("head -c 100000 /dev/zero\nexec sleep 30");
    let (_, result, took) = run(&f, a_minute, Arc::new(AtomicBool::new(false)), true);
    assert_eq!(
        result,
        Err(FetchError::Local("No space left on device".to_owned()))
    );
    assert!(took < Duration::from_secs(10), "{took:?}");
    assert_reaped(&f.pid);
}

#[test]
fn an_interrupt_kills_and_reaps_the_child() {
    let f = fake("printf x\nexec sleep 30");
    let interrupt = Arc::new(AtomicBool::new(false));
    let setter = {
        let interrupt = Arc::clone(&interrupt);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            interrupt.store(true, Ordering::SeqCst);
        })
    };
    let (_, result, took) = run(&f, a_minute, interrupt, false);
    setter.join().unwrap();
    assert_eq!(result, Err(FetchError::Interrupted));
    assert!(took < Duration::from_secs(10), "{took:?}");
    assert_reaped(&f.pid);
}
