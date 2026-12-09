//! The scanner-name lookup: the session it runs, the cache that asks at most
//! once, and the rules for when it is asked at all.

use std::cell::Cell;
use std::net::TcpListener;

use super::{NameCache, Named, ask, learn, lookup_addr, will_publish};
use crate::esci2::fixtures::INFO_DATA;
use crate::esci2::session::ScanLimits;
use crate::esci2::testutil::{
    Fake, ScanScript, Step, assert_released, cmd_steps, fin_steps, head64, info_steps,
    lock_refused, open_steps, sent,
};
use crate::scan::acquire::{acquire, scan_params};
use crate::scan::job::OnFailure;
use crate::scan::outcome::{Failure, ScanEnd};
use crate::spool::{JobParams, MANIFEST_NAME, Spool};
use crate::testdir::Scratch;
use chrono::{FixedOffset, TimeZone};

const LABEL: &str = "EPSON ES-C320W";

fn jpeg() -> Vec<u8> {
    let mut v = vec![0xFF, 0xD8];
    v.extend([7_u8; 100]);
    v.extend([0xFF, 0xD9]);
    v
}

// ---- the session ---------------------------------------------------------------------------

#[test]
fn the_lookup_session_is_the_probes_welcome_lock_fs_x_info_fin_unlock() {
    let script = [open_steps(), info_steps(), fin_steps()].concat();
    let (fake, handle) = Fake::new(script);
    assert_eq!(ask(fake), Ok(LABEL.to_owned()));
    assert_eq!(
        sent(&handle),
        [
            "LOCK".to_owned(),
            "FS X".to_owned(),
            "INFO".to_owned(),
            format!("READ {}", INFO_DATA.len()),
            "FIN".to_owned(),
            "UNLOCK".to_owned(),
        ]
    );
    assert_released(&handle);
    assert_eq!(handle.steps_left(), 0);
    // Nothing that could feed paper or start a scan.
    for forbidden in [&b"STAT"[..], b"PARA", b"TRDT", b"IMG ", b"CAPA"] {
        assert!(
            !handle.written().windows(4).any(|w| w == forbidden),
            "{} was sent",
            String::from_utf8_lossy(forbidden)
        );
    }
}

#[test]
fn only_the_product_name_comes_out_of_the_reply() {
    let (fake, _) = Fake::new([open_steps(), info_steps(), fin_steps()].concat());
    let label = ask(fake).unwrap();
    assert_eq!(label, LABEL);
    assert!(!label.contains("ZZZZ"), "the serial number is not in it");
}

#[test]
fn a_refused_lock_is_a_failure_and_nothing_more_is_sent() {
    let (fake, handle) = Fake::new(vec![Step::Reply(lock_refused())]);
    let why = ask(fake).unwrap_err();
    assert_eq!(why, "the scanner refused the lock");
    assert_eq!(sent(&handle), ["LOCK"]);
}

#[test]
fn a_reply_without_a_product_name_is_a_failure_and_the_scanner_is_released() {
    let data = b"#IMXi0065535i0065535#EXI";
    let head = head64("INFO", u32::try_from(data.len()).unwrap(), b"");
    let script = [open_steps(), cmd_steps(&head, data, 100), fin_steps()].concat();
    let (fake, handle) = Fake::new(script);
    assert_eq!(
        ask(fake),
        Err("the scanner's reply has no usable product name".to_owned())
    );
    assert_released(&handle);
}

#[test]
fn an_info_that_gets_no_answer_is_a_failure_and_the_scanner_is_released() {
    let (fake, handle) = Fake::new(open_steps());
    let why = ask(fake).unwrap_err();
    assert!(why.starts_with("the connection failed"), "{why}");
    assert_released(&handle);
}

#[test]
fn a_scanner_that_does_not_answer_the_lock_is_a_failure_that_names_no_byte() {
    let (fake, _) = Fake::new(Vec::new());
    let why = ask(fake).unwrap_err();
    assert!(why.starts_with("the connection failed"), "{why}");
}

// ---- the cache --------------------------------------------------------------------------------

#[test]
fn a_known_name_is_asked_once_per_address() {
    let cache = NameCache::new();
    let asked = Cell::new(0);
    let ask = || {
        asked.set(asked.get() + 1);
        Ok(LABEL.to_owned())
    };
    assert_eq!(cache.get("10.0.0.1:1865", ask), Named::known(LABEL));
    assert_eq!(cache.get("10.0.0.1:1865", ask), Named::known(LABEL));
    assert_eq!(cache.get("10.0.0.1:1865", ask), Named::known(LABEL));
    assert_eq!(asked.get(), 1);
    // Another address is another scanner.
    assert_eq!(cache.get("10.0.0.2:1865", ask), Named::known(LABEL));
    assert_eq!(asked.get(), 2);
}

#[test]
fn a_failure_is_asked_once_and_said_once_per_address() {
    let cache = NameCache::new();
    let asked = Cell::new(0);
    let ask = || {
        asked.set(asked.get() + 1);
        Err("no connection (timed out)".to_owned())
    };
    let first = cache.get("10.0.0.1:1865", ask);
    assert_eq!(first.label, None);
    assert_eq!(first.failure.as_deref(), Some("no connection (timed out)"));
    for _ in 0..3 {
        assert_eq!(cache.get("10.0.0.1:1865", ask), Named::unknown());
    }
    assert_eq!(asked.get(), 1);
    // Another address fails and is said on its own.
    assert!(cache.get("10.0.0.2:1865", ask).failure.is_some());
    assert_eq!(asked.get(), 2);
}

#[test]
fn the_production_lookup_of_an_unreachable_scanner_fails_fast_and_once() {
    // A port nothing listens on: bind, note the port, close.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    let first = lookup_addr(address);
    assert_eq!(first.label, None);
    let why = first.failure.expect("the first failure is said");
    assert!(why.starts_with("no connection"), "{why}");
    assert!(!why.contains('/'), "no path in {why}");
    assert_eq!(lookup_addr(address), Named::unknown());
}

// ---- when it is asked --------------------------------------------------------------------------

fn spool(scratch: &Scratch) -> Spool {
    let started = FixedOffset::west_opt(8 * 3600)
        .unwrap()
        .with_ymd_and_hms(2026, 12, 6, 14, 30, 12)
        .unwrap();
    Spool::create(
        &scratch.path("spool"),
        "job-1",
        started,
        JobParams::from_para(&scan_params(300)),
        crate::spool::test_info(&scratch.path("out")),
        crate::spool::test_limits(),
    )
    .unwrap()
}

/// A spool holding one scanned sheet (two sides).
fn scanned(scratch: &Scratch) -> Spool {
    let mut spool = spool(scratch);
    let script = ScanScript::new().sheet(&jpeg(), &jpeg(), 100).steps();
    let (fake, _) = Fake::new(script);
    let done = acquire(
        fake,
        &mut spool,
        &scan_params(300),
        ScanLimits::default(),
        || {},
    );
    assert_eq!(done.end, ScanEnd::Complete);
    spool
}

fn manifest_text(spool: &Spool) -> String {
    std::fs::read_to_string(spool.dir().join(MANIFEST_NAME)).unwrap()
}

fn jam() -> ScanEnd {
    ScanEnd::Failed(Failure::Protocol("jam".to_owned()))
}

#[test]
fn a_job_with_sides_to_publish_asks_once_and_the_manifest_keeps_the_name() {
    let scratch = Scratch::new("name-learn");
    let mut spool = scanned(&scratch);
    let asked = Cell::new(0);
    let mut said = Vec::new();
    learn(
        &mut spool,
        &ScanEnd::Complete,
        OnFailure::PublishPartial,
        || {
            asked.set(asked.get() + 1);
            Named::known(LABEL)
        },
        &mut |line| said.push(line.to_owned()),
    );
    assert_eq!(asked.get(), 1);
    assert!(said.is_empty(), "{said:?}");
    assert_eq!(spool.manifest().scanner.as_deref(), Some(LABEL));
    assert!(manifest_text(&spool).contains(LABEL));
}

#[test]
fn a_failed_lookup_is_said_once_and_records_nothing() {
    let scratch = Scratch::new("name-fail");
    let mut spool = scanned(&scratch);
    let before = manifest_text(&spool);
    let mut said = Vec::new();
    learn(
        &mut spool,
        &ScanEnd::Complete,
        OnFailure::PublishPartial,
        || Named {
            label: None,
            failure: Some("the scanner refused the lock".to_owned()),
        },
        &mut |line| said.push(line.to_owned()),
    );
    assert_eq!(said.len(), 1, "{said:?}");
    assert!(said[0].contains("the scanner refused the lock"), "{said:?}");
    assert!(!said[0].contains('/'), "{said:?}");
    assert_eq!(spool.manifest().scanner, None);
    assert_eq!(manifest_text(&spool), before, "the manifest is untouched");

    // A later job for the same scanner: the cache says nothing more.
    learn(
        &mut spool,
        &ScanEnd::Complete,
        OnFailure::PublishPartial,
        Named::unknown,
        &mut |line| said.push(line.to_owned()),
    );
    assert_eq!(said.len(), 1, "{said:?}");
}

#[test]
fn nothing_is_asked_when_nothing_will_be_published() {
    let scratch = Scratch::new("name-none");
    let asks = |spool: &mut Spool, end: &ScanEnd, on_failure: OnFailure| {
        let asked = Cell::new(0);
        learn(
            spool,
            end,
            on_failure,
            || {
                asked.set(asked.get() + 1);
                Named::known(LABEL)
            },
            &mut |_| {},
        );
        asked.get()
    };

    // No side was scanned, whatever the end.
    let mut empty = spool(&scratch);
    for end in [ScanEnd::EmptyFeeder, jam(), ScanEnd::Complete] {
        assert_eq!(asks(&mut empty, &end, OnFailure::PublishPartial), 0);
    }
    assert_eq!(empty.manifest().scanner, None);

    // Sides, but the scan ended early and the policy keeps the spool.
    let other = Scratch::new("name-keep");
    let mut kept = scanned(&other);
    assert!(!will_publish(&kept, &jam(), OnFailure::KeepSpool));
    assert_eq!(asks(&mut kept, &jam(), OnFailure::KeepSpool), 0);
    assert_eq!(kept.manifest().scanner, None);

    // The same sides with a policy that publishes what there is.
    assert!(will_publish(&kept, &jam(), OnFailure::PublishPartial));
    assert_eq!(asks(&mut kept, &jam(), OnFailure::PublishPartial), 1);
    // A complete scan publishes under either policy.
    assert!(will_publish(
        &kept,
        &ScanEnd::Complete,
        OnFailure::KeepSpool
    ));
}
