//! The lines between the daemon and its job worker, and the progress of a
//! job the worker serves.

use std::io::{self, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use super::{
    FromWorker, PROTOCOL, STARTUP_LINE, ToWorker, VISION_CHECKED, config_line, job_line, parse_job,
    parse_to_worker, serve,
};
use crate::config::{Config, Raw};
use crate::daemon::testkit::{jammed, scanned_ok};
use crate::daemon::{JobEnd, JobTarget, Log};
use crate::progress::display::testkit::{Call, FakeLauncher, Shared};
use crate::progress::display::{self};
use crate::progress::{Latest, Outcome, Sink, Snapshot};
use crate::testdir::Scratch;

// ---- a served job's progress ----------------------------------------------------------------------------------

#[derive(Default)]
struct Lines(Mutex<Vec<String>>);

impl Log for Lines {
    fn line(&self, text: &str) {
        self.0.lock().unwrap().push(text.to_owned());
    }
}

/// The worker's messages, each with what the progress slot held at the
/// moment it was written: whether generation 1 was sealed, and the next
/// snapshot a display supervisor would take.
struct AtEachLine {
    latest: Arc<Latest>,
    lines: Vec<(String, bool, Option<Snapshot>)>,
}

impl Write for AtEachLine {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let line = String::from_utf8_lossy(buf).trim_end().to_owned();
        let sealed = self.latest.is_sealed(1);
        let next = self.latest.take();
        self.lines.push((line, sealed, next));
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn a_served_job_is_sealed_with_its_terminal_snapshot_when_its_end_is_written() {
    // The real worker loop and job: the scanner is a local listener that
    // accepts the connection (Scanning) and hangs up, so the scan fails.
    // Vision's check is taken as done: none runs here.
    VISION_CHECKED.store(true, Ordering::SeqCst);
    let scratch = Scratch::new("worker-progress");
    std::fs::create_dir(scratch.path("out")).unwrap();
    let raw = Raw::from_json(&format!(
        r#"{{"out_dir": {:?}, "spool_dir": {:?}, "readers": [], "name_model": null,
            "min_free_mib": 1}}"#,
        scratch.path("out"),
        scratch.path("spool"),
    ))
    .unwrap();
    let config = Config::resolve(raw, Some(&scratch.path("home"))).unwrap();
    assert!(config.progress, "on by default");
    let settings = Arc::new(config.job_settings().unwrap());
    let scanner = TcpListener::bind("127.0.0.1:0").unwrap();
    let target = JobTarget {
        addr: scanner.local_addr().unwrap(),
    };
    let hang_up = std::thread::spawn(move || drop(scanner.accept()));
    let (daemon, inbox) = mpsc::channel();
    daemon.send(job_line(&target)).unwrap();
    // The input closes after the job: the worker ends after its end line.
    drop(daemon);
    let latest = Arc::new(Latest::new());
    let mut out = AtEachLine {
        latest: Arc::clone(&latest),
        lines: Vec::new(),
    };
    let log: Arc<dyn Log> = Arc::new(Lines::default());
    let stop = Arc::new(AtomicBool::new(false));
    serve(
        &config,
        &settings,
        &stop,
        &log,
        &inbox,
        Some(&*latest as &dyn Sink),
        &mut out,
    );
    hang_up.join().unwrap();
    let [(line, sealed, next)] = &out.lines[..] else {
        panic!("one line: {:?}", out.lines);
    };
    let Ok(FromWorker::End {
        end: JobEnd::Done(result),
        ..
    }) = FromWorker::parse(line)
    else {
        panic!("not a job's end: {line}");
    };
    assert!(!result.is_finished(), "the scan failed: {result:?}");
    assert!(*sealed, "sealed before the end line was written");
    let last = next.expect("the terminal snapshot was there to take");
    assert_eq!(last.generation, 1);
    assert!(
        matches!(
            last.terminal.map(|t| t.outcome),
            Some(Outcome::Attention(_))
        ),
        "{last:?}"
    );
    assert_eq!(latest.take(), None, "the live snapshot was dropped");
}

/// Serve one job with the real worker loop, with a display supervisor whose
/// helper hangs in its start (a fake launcher held at its gate) until
/// `gate` gives way. The scanner accepts the connection (Scanning) and hangs
/// up once the supervisor is inside the launch, so the scan fails. The
/// supervisor and its launcher's record.
fn serve_a_job_while_the_helper_starts(
    gate: mpsc::Receiver<()>,
) -> (display::SupervisorThread, Shared) {
    VISION_CHECKED.store(true, Ordering::SeqCst);
    let scratch = Scratch::new("worker-display");
    std::fs::create_dir(scratch.path("out")).unwrap();
    let raw = Raw::from_json(&format!(
        r#"{{"out_dir": {:?}, "spool_dir": {:?}, "readers": [], "name_model": null,
            "min_free_mib": 1}}"#,
        scratch.path("out"),
        scratch.path("spool"),
    ))
    .unwrap();
    let config = Config::resolve(raw, Some(&scratch.path("home"))).unwrap();
    let settings = Arc::new(config.job_settings().unwrap());
    let scanner = TcpListener::bind("127.0.0.1:0").unwrap();
    let target = JobTarget {
        addr: scanner.local_addr().unwrap(),
    };
    let (entered, launching) = mpsc::channel();
    let hang_up = std::thread::spawn(move || {
        let connection = scanner.accept();
        // The job is in Scanning now; hang up once the supervisor is
        // inside its launch.
        launching
            .recv_timeout(Duration::from_secs(20))
            .expect("the supervisor starts a helper");
        drop(connection);
    });
    let (daemon, inbox) = mpsc::channel();
    daemon.send(job_line(&target)).unwrap();
    drop(daemon);
    let latest = Arc::new(Latest::new());
    let (mut launcher, shared) = FakeLauncher::new();
    launcher.entered = Some(entered);
    launcher.gate = Some(gate);
    let log: Arc<dyn Log> = Arc::new(Lines::default());
    let display = display::start(Arc::clone(&latest), launcher, &log).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let mut out = Vec::new();
    serve(
        &config,
        &settings,
        &stop,
        &log,
        &inbox,
        Some(&*latest as &dyn Sink),
        &mut out,
    );
    hang_up.join().unwrap();
    let text = String::from_utf8(out).unwrap();
    let Ok(FromWorker::End { .. }) = FromWorker::parse(text.trim_end()) else {
        panic!("not a job's end: {text}");
    };
    assert_eq!(shared.launched(), 0, "the helper is still starting");
    (display, shared)
}

#[test]
fn a_served_job_s_end_never_waits_for_a_display_that_cannot_start() {
    // The job's end line is written all the same.
    let (release, gate) = mpsc::channel();
    let (display, shared) = serve_a_job_while_the_helper_starts(gate);
    release.send(()).unwrap();
    drop(display);
    // Started after the job's end: given the end only (or nothing), and
    // shut down.
    let calls = shared.calls();
    assert!(
        calls.iter().all(|call| match call {
            Call::Line(_, line, _) => line.get("result").is_some(),
            _ => true,
        }),
        "{calls:?}"
    );
    assert_eq!(calls.last(), Some(&Call::ShutDown(0)));
}

#[test]
fn the_worker_s_end_waits_at_most_its_bound_for_a_display_whose_start_never_returns() {
    let (release, gate) = mpsc::channel::<()>();
    let (display, shared) = serve_a_job_while_the_helper_starts(gate);
    // The helper's start is never let go while the worker ends.
    let began = Instant::now();
    drop(display);
    let took = began.elapsed();
    assert!(
        took < display::SHUTDOWN_WAIT + Duration::from_millis(300),
        "{took:?}"
    );
    assert_eq!(shared.launched(), 0, "still starting");
    // Let the thread left behind finish (in the worker, the process's end
    // ends it).
    drop(release);
}

#[test]
fn the_daemon_s_configuration_reaches_the_worker_exactly_as_resolved() {
    let home = Path::new("/Users/Shared/someone");
    let raw = Raw::from_json(
        r#"{"dpi": 600, "readers": ["lmstudio:a"], "name_model": null,
            "spool_dir": "/Users/Shared/spool", "idle_unload_seconds": 5}"#,
    )
    .unwrap();
    let config = Config::resolve(raw, Some(home)).unwrap();
    let line = config_line(&config.to_json(), Some(Path::new("/l/scand.log")));
    assert!(!line.contains('\n'), "one line: {line}");
    let ToWorker::Config {
        config: text,
        log_file,
    } = parse_to_worker(&line).unwrap()
    else {
        panic!("not the configuration")
    };
    assert_eq!(log_file.as_deref(), Some(Path::new("/l/scand.log")));
    let again = Config::resolve(Raw::from_json(&text).unwrap(), Some(home)).unwrap();
    assert_eq!(again, config);
    // Without a log file.
    let line = config_line(&config.to_json(), None);
    assert!(matches!(
        parse_to_worker(&line).unwrap(),
        ToWorker::Config { log_file: None, .. }
    ));
}

#[test]
fn every_configuration_carries_the_keys_that_need_protocol_3() {
    // A default configuration, as the daemon sends it: `progress` and the
    // `"failures"` word, which a worker of protocol 2 refuses. The protocol
    // changed with them.
    assert_eq!(PROTOCOL, 3);
    let config = Config::resolve(Raw::default(), Some(Path::new("/Users/Shared/someone"))).unwrap();
    let line = config_line(&config.to_json(), None);
    let ToWorker::Config { config: text, .. } = parse_to_worker(&line).unwrap() else {
        panic!("not the configuration")
    };
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(value["progress"], serde_json::json!(true));
    assert_eq!(value["notify"], serde_json::json!("failures"));
    let hello: serde_json::Value =
        serde_json::from_str(&FromWorker::Hello { protocol: PROTOCOL }.to_line()).unwrap();
    assert_eq!(hello["protocol"], serde_json::json!(3));
}

#[test]
fn the_daemon_s_messages_are_told_apart() {
    assert_eq!(parse_to_worker(STARTUP_LINE).unwrap(), ToWorker::Startup);
    let target = JobTarget {
        addr: "192.0.2.10:1865".parse().unwrap(),
    };
    assert_eq!(
        parse_to_worker(&job_line(&target)).unwrap(),
        ToWorker::Job(target)
    );
    for bad in [
        r#"{"type":"config","config":[]}"#,
        r#"{"type":"config","config":{},"log_file":3}"#,
        r#"{"type":"stop"}"#,
        "",
    ] {
        assert!(parse_to_worker(bad).is_err(), "{bad}");
    }
}

#[test]
fn every_message_comes_back_as_it_was_sent() {
    let messages = [
        FromWorker::Hello { protocol: PROTOCOL },
        FromWorker::Ready {
            refused: None,
            restart: None,
        },
        FromWorker::Ready {
            refused: Some("the model is damaged".to_owned()),
            restart: Some("1 Vision read did not answer in time".to_owned()),
        },
        FromWorker::End {
            end: JobEnd::Done(Box::new(scanned_ok())),
            restart: None,
        },
        FromWorker::End {
            end: JobEnd::Done(Box::new(jammed())),
            restart: Some("why".to_owned()),
        },
        FromWorker::End {
            end: JobEnd::Interrupted {
                spool: PathBuf::from("/tmp/spool/20261206-143012"),
                failed: false,
            },
            restart: None,
        },
        FromWorker::End {
            end: JobEnd::Interrupted {
                spool: PathBuf::from("/tmp/spool/20261206-143012"),
                failed: true,
            },
            restart: None,
        },
    ];
    for message in messages {
        let line = message.to_line();
        assert!(!line.contains('\n'), "one line: {line}");
        assert_eq!(FromWorker::parse(&line).unwrap(), message);
    }
}

#[test]
fn a_clean_pause_keeps_its_line_and_only_a_failed_scan_says_so() {
    let end = |failed| FromWorker::End {
        end: JobEnd::Interrupted {
            spool: PathBuf::from("/s/j"),
            failed,
        },
        restart: None,
    };
    let clean = end(false).to_line();
    assert!(!clean.contains("failed"), "{clean}");
    assert!(end(true).to_line().contains(r#""failed":true"#));
    // A line without the key (as a clean pause has always been written) is
    // a clean pause.
    assert_eq!(
        FromWorker::parse(r#"{"type":"end","interrupted":"/s/j","restart":null}"#).unwrap(),
        end(false)
    );
}

#[test]
fn a_job_line_names_its_address() {
    let target = JobTarget {
        addr: "192.0.2.10:1865".parse().unwrap(),
    };
    let line = job_line(&target);
    assert_eq!(parse_job(&line).unwrap(), target);
    let v6 = JobTarget {
        addr: "[fe80::1%2]:1865".parse().unwrap(),
    };
    assert_eq!(parse_job(&job_line(&v6)).unwrap(), v6);
}

#[test]
fn lines_that_are_not_messages_are_errors() {
    for bad in [
        "",
        "{",
        "{}",
        r#"{"type":"hello"}"#,
        r#"{"type":"end"}"#,
        r#"{"type":"end","result":{},"interrupted":"/x"}"#,
        r#"{"type":"end","interrupted":"/x","failed":"yes"}"#,
        r#"{"type":"ready","refused":3}"#,
        r#"{"type":"surprise"}"#,
    ] {
        assert!(FromWorker::parse(bad).is_err(), "{bad}");
    }
    for bad in [
        "",
        r#"{"type":"job"}"#,
        r#"{"type":"job","addr":"scanner.local:1865"}"#,
        r#"{"type":"stop","addr":"192.0.2.10:1865"}"#,
    ] {
        assert!(parse_job(bad).is_err(), "{bad}");
    }
}
