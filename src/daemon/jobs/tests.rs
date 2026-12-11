//! The job runner (one job at a time, structurally) and the job body against
//! a scripted scanner, synthetic JPEG sides and a fake recogniser.

use std::cell::RefCell;
use std::fs;
use std::io;
use std::net::SocketAddr;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, FixedOffset, TimeZone};

use super::{JobFn, JobHooks, JobSettings, ObserveJobs, ThreadJobs, run_job};
use crate::blank::MAX_DARK_FRACTION;
use crate::daemon::{JobEnd, JobRunner, JobTarget, Log, StartError};
use crate::esci2::testutil::{
    Fake, Handle, ScanScript, assert_released, fin_steps, open_steps, stat_paper_empty,
};
use crate::esci2::token::Side;
use crate::scan::job::{BlankCheck, OnFailure};
use crate::scan::outcome::{Document, Failure, JobResult, ScanEnd, SpoolFate};
use crate::scan::scanner_name::Named;
use crate::scan::testkit::{BLANK, FakeVision, TEXT_A, pdf_page_count, pdf_page_text};
use crate::spool::{FreeSpace, MANIFEST_NAME, Manifest, Phase, SpoolLimits};
use crate::testdir::Scratch;
use crate::tiebreak::Context;
use crate::trigger::{Event, Feeder, ScannerAfterJob};

fn target() -> JobTarget {
    JobTarget {
        addr: "192.0.2.10:1865".parse().unwrap(),
    }
}

fn done(end: JobEnd) -> JobResult {
    match end {
        JobEnd::Done(result) => *result,
        other @ JobEnd::Interrupted { .. } => panic!("{other:?}"),
    }
}

// ---- ThreadJobs ---------------------------------------------------------------------------------------

fn finished_result() -> JobResult {
    crate::daemon::testkit::scanned_ok()
}

#[test]
fn a_second_job_cannot_start_while_one_runs() {
    let (release, gate) = mpsc::channel::<()>();
    let gate = Arc::new(Mutex::new(gate));
    let job: JobFn = Arc::new(move |_| {
        gate.lock().unwrap().recv().unwrap();
        JobEnd::Done(Box::new(finished_result()))
    });
    let mut jobs = ThreadJobs::new(job);
    assert!(!jobs.is_busy());
    jobs.start(&target()).unwrap();
    assert!(jobs.is_busy());
    assert_eq!(jobs.start(&target()), Err(StartError::Busy));
    assert!(jobs.try_result().is_none(), "still running");
    assert!(jobs.is_busy());
    // A wait that runs out leaves the job running.
    assert!(jobs.wait(Duration::from_millis(50)).is_none());
    assert!(jobs.is_busy());
    release.send(()).unwrap();
    let end = jobs.wait(Duration::from_secs(5)).expect("the job ends");
    assert_eq!(done(end), finished_result());
    assert!(!jobs.is_busy());
    assert!(jobs.try_result().is_none(), "a result is handed over once");
}

#[test]
fn a_finished_job_frees_the_slot_for_the_next() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let seen = calls.clone();
    let job: JobFn = Arc::new(move |t: &JobTarget| {
        seen.lock().unwrap().push(*t);
        JobEnd::Done(Box::new(finished_result()))
    });
    let mut jobs = ThreadJobs::new(job);
    for _ in 0..3 {
        jobs.start(&target()).unwrap();
        let end = loop {
            if let Some(end) = jobs.try_result() {
                break end;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        assert!(matches!(end, JobEnd::Done(_)));
    }
    assert_eq!(calls.lock().unwrap().len(), 3);
}

#[test]
fn a_job_thread_that_panics_is_a_failed_job_not_a_stuck_one() {
    let job: JobFn = Arc::new(|_| panic!("boom"));
    let mut jobs = ThreadJobs::new(job);
    jobs.start(&target()).unwrap();
    let result = done(jobs.wait(Duration::from_secs(5)).expect("an end"));
    assert!(matches!(result.scan, ScanEnd::Failed(Failure::Protocol(_))));
    assert!(!result.is_finished());
    // The scanner's state is unknown: the trigger takes the caller's poll.
    assert_eq!(result.after_job(), None);
    assert_eq!(
        result.trigger_event(ScannerAfterJob::Present(Feeder::Loaded)),
        Event::JobFailed(ScannerAfterJob::Present(Feeder::Loaded))
    );
    assert!(!jobs.is_busy());
}

// ---- observe-only -----------------------------------------------------------------------------------------

#[test]
fn observe_only_jobs_end_at_once_with_the_feeder_found_empty_and_touch_nothing() {
    let mut jobs = ObserveJobs::default();
    assert!(!jobs.is_busy());
    assert!(jobs.try_result().is_none());
    jobs.start(&target()).unwrap();
    assert!(jobs.is_busy());
    assert_eq!(jobs.start(&target()), Err(StartError::Busy));
    let result = done(jobs.try_result().expect("ended"));
    assert_eq!(result.scan, ScanEnd::EmptyFeeder);
    assert!(result.is_finished());
    assert_eq!(result.sides_scanned, 0);
    assert_eq!(result.spool, SpoolFate::Removed);
    assert_eq!(jobs.asked(), 1);
    assert!(!jobs.is_busy());
    jobs.start(&target()).unwrap();
    assert_eq!(jobs.asked(), 2);
    assert!(jobs.wait(Duration::from_secs(1)).is_some());
}

// ---- the job body ---------------------------------------------------------------------------------------------

#[derive(Default)]
struct Lines(Mutex<Vec<String>>);

impl Log for Lines {
    fn line(&self, text: &str) {
        self.0.lock().unwrap().push(text.to_owned());
    }
}

struct Env {
    scratch: Scratch,
    settings: JobSettings,
}

impl Env {
    fn new() -> Self {
        let scratch = Scratch::new("job");
        let out = scratch.path("out");
        fs::create_dir(&out).unwrap();
        let settings = JobSettings {
            out_dir: out,
            spool_dir: scratch.path("spool"),
            dpi: 300,
            keep_spool: false,
            on_failure: OnFailure::PublishPartial,
            blank_threshold: MAX_DARK_FRACTION,
            blank_check: BlankCheck::Ocr,
            workers: 2,
            strict: false,
            readers: Vec::new(),
            tiebreaks: Vec::new(),
            tiebreak_context: Context::Document,
            tiebreak_omissions: false,
            orientation: crate::orient::Setting::Auto,
            recover_missed: false,
            bleed_through: crate::bleed::Setting::Remove,
            pdf_images: crate::pageimage::Level::default(),
            pdf_edges: crate::pageimage::Edge::default(),
            read_drawings: &crate::scan::testkit::read_no_words,
            name_model: None,
            limits: SpoolLimits {
                min_free_bytes: 0,
                ..SpoolLimits::default()
            },
        };
        Self { scratch, settings }
    }

    fn out_names(&self) -> Vec<String> {
        self.scratch.names_in(&self.settings.out_dir)
    }

    fn spools(&self) -> Vec<String> {
        if self.settings.spool_dir.exists() {
            self.scratch.names_in(&self.settings.spool_dir)
        } else {
            Vec::new()
        }
    }
}

fn started() -> DateTime<FixedOffset> {
    FixedOffset::west_opt(8 * 3600)
        .unwrap()
        .with_ymd_and_hms(2026, 12, 6, 14, 30, 12)
        .unwrap()
}

struct Ran {
    end: JobEnd,
    log: Vec<String>,
    handle: Option<Handle>,
    connects: Vec<SocketAddr>,
    /// The addresses the scanner-name lookup was asked for.
    named: Vec<SocketAddr>,
}

fn run(env: &Env, stop: &AtomicBool, steps: Option<Vec<crate::esci2::testutil::Step>>) -> Ran {
    run_with_free(env, stop, steps, None)
}

fn run_with_free(
    env: &Env,
    stop: &AtomicBool,
    steps: Option<Vec<crate::esci2::testutil::Step>>,
    free_space: Option<FreeSpace>,
) -> Ran {
    run_named(env, stop, steps, free_space, &Named::unknown())
}

/// A run in which the scanner-name lookup answers `answer`.
fn run_named(
    env: &Env,
    stop: &AtomicBool,
    steps: Option<Vec<crate::esci2::testutil::Step>>,
    free_space: Option<FreeSpace>,
    answer: &Named,
) -> Ran {
    let mut free_space = free_space;
    let named = RefCell::new(Vec::new());
    let ask_name = |addr: SocketAddr| {
        named.borrow_mut().push(addr);
        answer.clone()
    };
    let vision = FakeVision::standard();
    let handle = RefCell::new(None);
    let connects = RefCell::new(Vec::new());
    let log = Lines::default();
    let recognize = |images: &[Vec<u8>]| vision.recognize(images);
    let now = started;
    let mut idle = || {};
    let end = run_job(
        &env.settings,
        stop,
        &target(),
        JobHooks {
            connect: |addr: SocketAddr| {
                connects.borrow_mut().push(addr);
                match steps {
                    Some(steps) => {
                        let (fake, h) = Fake::new(steps);
                        *handle.borrow_mut() = Some(h);
                        Ok(fake)
                    }
                    None => Err(io::Error::from(io::ErrorKind::ConnectionRefused)),
                }
            },
            scanner_name: &ask_name,
            recognize: &recognize,
            now: &now,
            idle: &mut idle,
            free_space: free_space.take(),
        },
        &log,
    );
    Ran {
        end,
        log: log.0.into_inner().unwrap(),
        handle: handle.into_inner(),
        connects: connects.into_inner(),
        named: named.into_inner(),
    }
}

fn two_sides() -> Vec<crate::esci2::testutil::Step> {
    ScanScript::new()
        .side(Side::A, TEXT_A, 16 * 1024)
        .side(Side::B, BLANK, 16 * 1024)
        .steps()
}

#[test]
fn a_job_scans_the_feeder_and_publishes_one_pdf() {
    let env = Env::new();
    let stop = AtomicBool::new(false);
    let ran = run(&env, &stop, Some(two_sides()));
    assert_eq!(ran.connects, ["192.0.2.10:1865".parse().unwrap()]);
    let result = done(ran.end);
    assert!(result.is_finished(), "{result:?}");
    let name = "2026-12-06 Scan.pdf";
    assert_eq!(
        result.document,
        Document::Published {
            path: env.settings.out_dir.join(name),
            pages: 1,
            incomplete: false,
            model_named: false,
        }
    );
    assert_eq!(env.out_names(), [name]);
    let pdf = fs::read(env.settings.out_dir.join(name)).unwrap();
    assert_eq!(pdf_page_count(&pdf), 1);
    assert!(pdf_page_text(&pdf, 1).contains("Invoice received"));
    assert!(
        env.spools().is_empty(),
        "the spool is deleted after publishing"
    );
    assert_released(ran.handle.as_ref().unwrap());
    // The log has the job's progress lines and none of the page's text.
    assert!(
        ran.log.iter().any(|l| l.contains("published")),
        "{:?}",
        ran.log
    );
    for line in &ran.log {
        assert!(
            !line.contains("Invoice") && !line.contains("Roma"),
            "{line}"
        );
    }
}

/// The published file's `kMDItemWhereFroms` attribute, if it has one.
fn where_from(path: &std::path::Path) -> Option<Vec<u8>> {
    let mut buf = vec![0_u8; 1024];
    rustix::fs::getxattr(path, crate::filemeta::WHERE_FROMS, &mut buf)
        .ok()
        .map(|n| {
            buf.truncate(n);
            buf
        })
}

/// The scan session's bytes carry no `INFO` command, whatever the lookup does.
fn assert_no_info_on_the_scan_session(handle: &Handle) {
    assert!(
        !handle.written().windows(4).any(|w| w == b"INFO"),
        "the scan session sent INFO"
    );
}

#[test]
fn the_scanner_is_named_after_the_scan_in_a_lookup_of_its_own() {
    let env = Env::new();
    let stop = AtomicBool::new(false);
    let answer = Named::known("EPSON ES-C320W");
    let ran = run_named(&env, &stop, Some(two_sides()), None, &answer);
    // Asked once, for the address the scan used; the scan session itself
    // (the only connection the scripted scanner saw) never sent INFO.
    assert_eq!(ran.named, [target().addr]);
    assert_eq!(ran.connects, [target().addr]);
    assert_no_info_on_the_scan_session(ran.handle.as_ref().unwrap());
    assert_released(ran.handle.as_ref().unwrap());
    let result = done(ran.end);
    assert!(result.is_finished(), "{result:?}");
    assert_eq!(
        where_from(&env.settings.out_dir.join("2026-12-06 Scan.pdf")),
        Some(crate::filemeta::where_froms_plist("EPSON ES-C320W"))
    );
}

#[test]
fn a_lookup_that_fails_leaves_the_attribute_out_and_changes_nothing_else() {
    let stop = AtomicBool::new(false);
    let named = Env::new();
    let good = run_named(
        &named,
        &stop,
        Some(two_sides()),
        None,
        &Named::known("EPSON ES-C320W"),
    );
    let failed = Env::new();
    let why = "no connection (timed out)";
    let bad = run_named(
        &failed,
        &stop,
        Some(two_sides()),
        None,
        &Named {
            label: None,
            failure: Some(why.to_owned()),
        },
    );
    assert_eq!(bad.named.len(), 1);
    assert_no_info_on_the_scan_session(bad.handle.as_ref().unwrap());
    assert_released(bad.handle.as_ref().unwrap());
    let (good, bad_result) = (done(good.end), done(bad.end));
    // The same job, outcome for outcome: only the attribute differs.
    assert_eq!(bad_result.scan, good.scan);
    assert_eq!(bad_result.scanner, good.scanner);
    assert_eq!(bad_result.sides_scanned, good.sides_scanned);
    assert_eq!(bad_result.blank_dropped, good.blank_dropped);
    assert_eq!(bad_result.spool, good.spool);
    assert_eq!(bad_result.warnings, good.warnings);
    assert_eq!(bad_result.exit_code(), good.exit_code());
    assert_eq!(bad_result.document, {
        let mut same = good.document.clone();
        if let Document::Published { path, .. } = &mut same {
            *path = failed.settings.out_dir.join("2026-12-06 Scan.pdf");
        }
        same
    });
    assert!(bad_result.is_finished(), "{bad_result:?}");
    assert_eq!(
        where_from(&failed.settings.out_dir.join("2026-12-06 Scan.pdf")),
        None
    );
}

#[test]
fn a_failed_lookup_is_one_log_line_without_a_path() {
    let env = Env::new();
    let stop = AtomicBool::new(false);
    let why = "the scanner refused the lock";
    let ran = run_named(
        &env,
        &stop,
        Some(two_sides()),
        None,
        &Named {
            label: None,
            failure: Some(why.to_owned()),
        },
    );
    let lines: Vec<&String> = ran
        .log
        .iter()
        .filter(|l| l.contains("Where from"))
        .collect();
    assert_eq!(lines.len(), 1, "{:?}", ran.log);
    assert!(lines[0].contains(why), "{}", lines[0]);
    assert!(!lines[0].contains('/'), "no path in {}", lines[0]);
}

#[test]
fn nothing_to_publish_asks_the_scanner_nothing() {
    let stop = AtomicBool::new(false);
    // An empty feeder: nothing scanned.
    let env = Env::new();
    let steps = [open_steps(), stat_paper_empty(), fin_steps()].concat();
    let ran = run(&env, &stop, Some(steps));
    assert!(ran.named.is_empty(), "{:?}", ran.named);
    // No connection at all.
    let env = Env::new();
    let ran = run(&env, &stop, None);
    assert!(ran.named.is_empty(), "{:?}", ran.named);
    // A jam before the first page.
    let env = Env::new();
    let jam = ScanScript::new()
        .reply(b"#errADF PJ  ", &[])
        .then(fin_steps())
        .raw();
    let ran = run(&env, &stop, Some(jam));
    assert!(ran.named.is_empty(), "{:?}", ran.named);
    // A jam after a page, with --on-failure keep-spool: the pages stay in the
    // spool, nothing is published.
    let mut env = Env::new();
    env.settings.on_failure = OnFailure::KeepSpool;
    let jam = ScanScript::new()
        .side(Side::A, TEXT_A, 16 * 1024)
        .reply(b"#typIMGB#errADF PJ  ", &[])
        .then(fin_steps())
        .raw();
    let ran = run(&env, &stop, Some(jam));
    assert!(ran.named.is_empty(), "{:?}", ran.named);
    // A stop after the scan: the job is left for recovery without waiting.
    let env = Env::new();
    let stopped = AtomicBool::new(true);
    let ran = run(&env, &stopped, Some(two_sides()));
    assert!(ran.named.is_empty(), "{:?}", ran.named);
}

#[test]
fn a_stop_after_the_scan_leaves_the_pages_in_the_spool_for_recovery() {
    let env = Env::new();
    let stop = AtomicBool::new(true);
    let ran = run(&env, &stop, Some(two_sides()));
    // The scanner was still released, and nothing was published.
    assert_released(ran.handle.as_ref().unwrap());
    let JobEnd::Interrupted { spool } = ran.end else {
        panic!("not interrupted: {:?}", ran.end);
    };
    assert!(env.out_names().is_empty());
    assert_eq!(env.spools().len(), 1);
    assert!(spool.starts_with(&env.settings.spool_dir));
    let manifest =
        Manifest::from_json(&fs::read_to_string(spool.join(MANIFEST_NAME)).unwrap()).unwrap();
    assert_eq!(manifest.phase, Phase::Scanned);
    assert_eq!(manifest.sides.iter().filter(|s| s.complete).count(), 2);
    assert!(manifest.published.is_none());
    assert!(
        ran.log.iter().any(|l| l.contains("recovery")),
        "{:?}",
        ran.log
    );
}

#[test]
fn a_stop_before_any_page_arrived_has_nothing_to_leave() {
    // An empty feeder: the stop changes nothing, the job reports it.
    let env = Env::new();
    let stop = AtomicBool::new(true);
    let steps = [open_steps(), stat_paper_empty(), fin_steps()].concat();
    let ran = run(&env, &stop, Some(steps));
    assert!(ran.named.is_empty(), "nothing to publish, nothing asked");
    let result = done(ran.end);
    assert_eq!(result.scan, ScanEnd::EmptyFeeder);
    assert_eq!(
        result.trigger_event(ScannerAfterJob::Gone),
        Event::JobFinished(ScannerAfterJob::Present(Feeder::Empty))
    );
    assert!(env.spools().is_empty());
}

#[test]
fn a_spool_disk_below_the_free_space_floor_fails_the_job_before_the_scanner_is_contacted() {
    let mut env = Env::new();
    env.settings.limits.min_free_bytes = 1 << 30;
    let stop = AtomicBool::new(false);
    let ran = run_with_free(
        &env,
        &stop,
        Some(two_sides()),
        Some(Box::new(|_| Ok(1 << 20))),
    );
    assert!(ran.connects.is_empty(), "the scanner was not contacted");
    let result = done(ran.end);
    assert!(
        matches!(&result.scan, ScanEnd::Failed(Failure::NotStarted(why)) if why.contains("free")),
        "{result:?}"
    );
    assert!(env.spools().is_empty(), "{:?}", env.spools());
}

#[test]
fn a_publish_that_fails_logs_its_error_and_never_the_page_text() {
    use crate::publish::fault::{self, Point};
    // The sentinel is document text: the page's own words, as Vision reads
    // them. Neither the failing run nor a good one puts it in a log line, as
    // the real log writes it.
    const SENTINEL: &str = "Invoice received";
    let env = Env::new();
    let stop = AtomicBool::new(false);
    fault::reset();
    fault::fail_at(Point::IntentRecorded, 0);
    let ran = run(&env, &stop, Some(two_sides()));
    fault::reset();
    let result = done(ran.end);
    assert!(
        matches!(result.document, Document::NotPublished(_)),
        "{result:?}"
    );
    assert!(env.out_names().is_empty(), "{:?}", env.out_names());
    assert_eq!(env.spools().len(), 1, "the pages are kept");
    assert!(
        ran.log.iter().any(|l| l.contains("injected failure")),
        "the error reached the log: {:?}",
        ran.log
    );
    let read = crate::scan::testkit::FakeVision::standard()
        .recognize(&[crate::scan::testkit::TEXT_A.to_vec()]);
    assert!(
        format!("{read:?}").contains(SENTINEL),
        "the sentinel is on the page"
    );
    let clean = run(&env, &stop, Some(two_sides()));
    assert!(matches!(
        done(clean.end).document,
        Document::Published { .. }
    ));
    for line in ran.log.iter().chain(&clean.log) {
        let written = crate::daemon::cli::log_safe(line);
        assert!(
            !written.contains("Invoice") && !written.contains("received"),
            "{written}"
        );
    }
}

#[test]
fn an_unwritable_output_directory_fails_the_job_before_the_scanner_is_contacted() {
    let mut env = Env::new();
    env.settings.out_dir = env.scratch.path("no-such-dir");
    let stop = AtomicBool::new(false);
    let ran = run(&env, &stop, Some(two_sides()));
    assert!(ran.connects.is_empty(), "the scanner was not contacted");
    let result = done(ran.end);
    assert!(matches!(
        result.scan,
        ScanEnd::Failed(Failure::NotStarted(_))
    ));
    assert!(!result.is_finished());
    assert_eq!(result.after_job(), None, "the caller must ask the scanner");
    assert!(env.spools().is_empty());
}

#[test]
fn an_unreachable_scanner_fails_the_job_and_leaves_no_spool() {
    let env = Env::new();
    let stop = AtomicBool::new(false);
    let ran = run(&env, &stop, None);
    let result = done(ran.end);
    assert!(matches!(
        result.scan,
        ScanEnd::Failed(Failure::Unreachable(io::ErrorKind::ConnectionRefused))
    ));
    assert_eq!(result.after_job(), None);
    assert!(env.out_names().is_empty());
    assert!(env.spools().is_empty(), "{:?}", env.spools());
}

#[test]
fn the_settings_scan_job_never_shows_text_and_uses_the_given_resolution() {
    let env = Env::new();
    let s = env.settings.scan_settings(200.0);
    assert!(!s.show_text);
    assert!((s.dpi - 200.0).abs() < f64::EPSILON);
    assert_eq!(s.out_dir, env.settings.out_dir);
    assert_eq!(s.on_failure, OnFailure::PublishPartial);
    assert!(s.name.is_none());
}
