//! The lines between the daemon and its job worker.

use std::path::PathBuf;

use super::{FromWorker, PROTOCOL, job_line, parse_job};
use crate::daemon::testkit::{jammed, scanned_ok};
use crate::daemon::{JobEnd, JobTarget};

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
