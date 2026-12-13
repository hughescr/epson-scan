//! The lines between the daemon and its job worker.

use std::path::{Path, PathBuf};

use super::{
    FromWorker, PROTOCOL, STARTUP_LINE, ToWorker, config_line, job_line, parse_job, parse_to_worker,
};
use crate::config::{Config, Raw};
use crate::daemon::testkit::{jammed, scanned_ok};
use crate::daemon::{JobEnd, JobTarget};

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
