//! Start-up recovery on hand-built spool directories: scanned and not
//! published, a torn manifest, already published, a job that is live, and the
//! rest. Vision is a fake; the decoder, the pipeline and the PDF writer are
//! real.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

use chrono::{DateTime, FixedOffset, TimeZone};

use super::{Report, recover};
use crate::blank::MAX_DARK_FRACTION;
use crate::daemon::Log;
use crate::daemon::jobs::JobSettings;
use crate::esci2::session::ScanSink;
use crate::esci2::token::{ImageFormat, PageEnd, PageStart, ParaParams, Side};
use crate::notify::{Notice, Notifier};
use crate::scan::job::{BlankCheck, OnFailure};
use crate::scan::outcome::{Document, Failure, NoDocument, ScanEnd, SpoolFate};
use crate::scan::testkit::{
    BLANK, FakeVision, Sees, TEXT_A, TEXT_B, pdf_page_count, pdf_page_text,
};
use crate::spool::{JobParams, MANIFEST_NAME, Manifest, Phase, Spool};
use crate::testdir::Scratch;
use crate::tiebreak::Context;

fn at(second: u32) -> DateTime<FixedOffset> {
    FixedOffset::west_opt(8 * 3600)
        .unwrap()
        .with_ymd_and_hms(2026, 12, 6, 14, 30, second)
        .unwrap()
}

fn name_of(second: u32) -> String {
    format!("Scan 2026-12-06 14.30.{second:02}")
}

struct Env {
    scratch: Scratch,
    settings: JobSettings,
    vision: FakeVision,
}

impl Env {
    fn new() -> Self {
        let scratch = Scratch::new("recover");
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
        };
        Self {
            scratch,
            settings,
            vision: FakeVision::standard(),
        }
    }

    fn root(&self) -> &Path {
        &self.settings.spool_dir
    }

    fn jobs(&self) -> Vec<String> {
        if self.root().exists() {
            self.scratch.names_in(self.root())
        } else {
            Vec::new()
        }
    }

    fn out_names(&self) -> Vec<String> {
        self.scratch.names_in(&self.settings.out_dir)
    }

    fn run(&self) -> (Report, Vec<Notice>, Vec<String>) {
        self.run_with_stop(&AtomicBool::new(false))
    }

    fn run_with_stop(&self, stop: &AtomicBool) -> (Report, Vec<Notice>, Vec<String>) {
        let recognize = |images: &[Vec<u8>]| self.vision.recognize(images);
        let mut notifier = Notices::default();
        let log = Lines::default();
        let report = recover(
            self.root(),
            &self.settings,
            &recognize,
            stop,
            &mut notifier,
            &log,
        );
        (report, notifier.0, log.0.into_inner().unwrap())
    }
}

#[derive(Default)]
struct Notices(Vec<Notice>);

impl Notifier for Notices {
    fn notify(&mut self, notice: &Notice) {
        self.0.push(notice.clone());
    }
}

#[derive(Default)]
struct Lines(Mutex<Vec<String>>);

impl Log for Lines {
    fn line(&self, text: &str) {
        self.0.lock().unwrap().push(text.to_owned());
    }
}

const START: PageStart = PageStart {
    width: 850,
    padding: 10,
    height_estimate: 1550,
};
const END: PageEnd = PageEnd {
    width: 850,
    height: 1550,
};

/// A job directory as an earlier run left it: these completed sides, and a
/// manifest in this phase.
fn build(root: &Path, id: &str, second: u32, sides: &[&[u8]], phase: Phase) -> PathBuf {
    let mut spool = Spool::create(
        root,
        id,
        at(second),
        JobParams::from_para(&ParaParams::us_legal(
            300,
            ImageFormat::Jpeg { quality: 95 },
        )),
    )
    .expect("create");
    for (i, bytes) in sides.iter().enumerate() {
        let side = if i % 2 == 0 { Side::A } else { Side::B };
        spool.side_started(side, START).unwrap();
        spool.data(side, bytes).unwrap();
        spool.side_ended(side, END).unwrap();
    }
    let failure = (phase == Phase::Failed).then(|| "device error ADF/PJ".to_owned());
    spool.set_phase(phase, failure).unwrap();
    let dir = spool.dir().to_path_buf();
    drop(spool);
    dir
}

fn manifest(dir: &Path) -> Manifest {
    Manifest::from_json(&fs::read_to_string(dir.join(MANIFEST_NAME)).unwrap()).unwrap()
}

// ---- scanned, not published ---------------------------------------------------------------------------

#[test]
fn a_job_scanned_but_never_published_is_finished_and_its_spool_removed() {
    let env = Env::new();
    let dir = build(env.root(), "job-a", 12, &[TEXT_A, BLANK], Phase::Scanned);
    let (report, notices, log) = env.run();
    assert_eq!(report.recovered.len(), 1);
    let done = &report.recovered[0];
    assert_eq!(done.job_dir, dir);
    assert_eq!(
        done.result.document,
        Document::Published {
            path: env.settings.out_dir.join(format!("{}.pdf", name_of(12))),
            pages: 1,
            incomplete: false
        },
        "{log:?}"
    );
    assert_eq!(done.result.spool, SpoolFate::Removed);
    assert!(done.result.is_finished());
    assert_eq!(env.out_names(), [format!("{}.pdf", name_of(12))]);
    let pdf = fs::read(env.settings.out_dir.join(format!("{}.pdf", name_of(12)))).unwrap();
    assert_eq!(pdf_page_count(&pdf), 1, "the blank back was dropped");
    assert!(pdf_page_text(&pdf, 1).contains("Invoice received"));
    assert!(env.jobs().is_empty());
    assert_eq!(
        notices,
        [Notice::Recovered {
            name: format!("{}.pdf", name_of(12)),
            pages: 1,
            incomplete: false
        }]
    );
    // The log names the job and the counts, never the page.
    assert!(log.iter().any(|l| l.contains("job-a")), "{log:?}");
    for line in &log {
        assert!(
            !line.contains("Invoice") && !line.contains("Roma"),
            "{line}"
        );
    }
}

#[test]
fn a_job_the_program_died_in_the_middle_of_becomes_an_incomplete_document() {
    let env = Env::new();
    let dir = build(
        env.root(),
        "job-b",
        30,
        &[TEXT_A, BLANK, TEXT_B],
        Phase::Scanning,
    );
    // The third side's page had started and was cut off: its `.part` file is
    // still there, and the manifest knows it is incomplete.
    let mut m = manifest(&dir);
    m.sides.push(crate::spool::SideRecord {
        index: 4,
        sheet: 2,
        face: Side::B,
        file: "side-0004.jpg".to_owned(),
        bytes: 2000,
        complete: false,
        blank: false,
    });
    fs::write(dir.join(MANIFEST_NAME), m.to_json()).unwrap();
    fs::write(dir.join("side-0004.jpg.part"), &TEXT_B[..2000]).unwrap();

    let (report, notices, _log) = env.run();
    let done = &report.recovered[0];
    let name = format!("{} (incomplete).pdf", name_of(30));
    assert_eq!(
        done.result.document,
        Document::Published {
            path: env.settings.out_dir.join(&name),
            pages: 2,
            incomplete: true
        }
    );
    assert!(matches!(
        done.result.scan,
        ScanEnd::Failed(Failure::Interrupted)
    ));
    // The trigger's view of it, were anyone to ask: a failed job.
    assert!(!done.result.is_finished());
    assert_eq!(env.out_names(), std::slice::from_ref(&name));
    assert!(env.jobs().is_empty());
    assert_eq!(
        notices,
        [Notice::Recovered {
            name,
            pages: 2,
            incomplete: true
        }]
    );
}

#[test]
fn a_job_whose_scan_failed_is_published_incomplete_too() {
    let env = Env::new();
    build(env.root(), "job-c", 40, &[TEXT_A], Phase::Failed);
    let (report, ..) = env.run();
    assert!(matches!(
        report.recovered[0].result.document,
        Document::Published {
            incomplete: true,
            ..
        }
    ));
}

#[test]
fn a_side_that_was_renamed_but_not_recorded_is_found_again() {
    let env = Env::new();
    let dir = build(env.root(), "job-d", 12, &[TEXT_A, TEXT_B], Phase::Scanning);
    // The program died between renaming side 2 into place and writing the
    // manifest: the manifest says incomplete, the file is a whole JPEG.
    let mut m = manifest(&dir);
    m.sides[1].complete = false;
    m.sides[1].bytes = 0;
    fs::write(dir.join(MANIFEST_NAME), m.to_json()).unwrap();
    let (report, ..) = env.run();
    match &report.recovered[0].result.document {
        Document::Published { pages, .. } => assert_eq!(*pages, 2),
        other @ Document::NotPublished(_) => panic!("{other:?}"),
    }
}

// ---- left alone ------------------------------------------------------------------------------------------

#[test]
fn a_torn_manifest_is_left_in_place_and_reported_by_path_only() {
    let env = Env::new();
    let dir = build(env.root(), "job-e", 12, &[TEXT_A], Phase::Scanned);
    let whole = fs::read_to_string(dir.join(MANIFEST_NAME)).unwrap();
    let torn = &whole[..whole.len() / 2];
    fs::write(dir.join(MANIFEST_NAME), torn).unwrap();
    let before = env.scratch.names_in(&dir);
    let (report, notices, log) = env.run();
    assert!(report.recovered.is_empty());
    assert_eq!(report.unreadable, std::slice::from_ref(&dir));
    assert_eq!(fs::read_to_string(dir.join(MANIFEST_NAME)).unwrap(), torn);
    assert_eq!(env.scratch.names_in(&dir), before, "nothing was touched");
    assert!(env.out_names().is_empty());
    assert!(notices.is_empty());
    let mentions: Vec<&String> = log.iter().filter(|l| l.contains("job-e")).collect();
    assert_eq!(mentions.len(), 1, "{log:?}");
    assert!(
        mentions[0].contains(&dir.display().to_string()),
        "{mentions:?}"
    );
    // Nothing from inside the manifest is repeated.
    assert!(
        !mentions[0].contains("version") && !mentions[0].contains("started"),
        "{mentions:?}"
    );
}

#[test]
fn a_missing_manifest_and_a_foreign_directory_are_unreadable_not_deleted() {
    let env = Env::new();
    fs::create_dir_all(env.root().join("not-a-job")).unwrap();
    fs::write(env.root().join("not-a-job/notes.txt"), "mine").unwrap();
    fs::write(env.root().join("stray-file.txt"), "x").unwrap();
    fs::create_dir_all(env.root().join(".hidden")).unwrap();
    let (report, ..) = env.run();
    assert_eq!(report.unreadable, [env.root().join("not-a-job")]);
    assert!(env.root().join("not-a-job/notes.txt").exists());
    assert!(env.root().join("stray-file.txt").exists());
}

#[test]
fn a_job_already_published_is_left_alone() {
    let env = Env::new();
    let dir = build(env.root(), "job-f", 12, &[TEXT_A], Phase::Scanned);
    let mut m = manifest(&dir);
    m.published = Some("/Users/Shared/Desktop/Done.pdf".to_owned());
    fs::write(dir.join(MANIFEST_NAME), m.to_json()).unwrap();
    let (report, notices, _) = env.run();
    assert!(report.recovered.is_empty());
    assert_eq!(report.already_published, 1);
    assert!(dir.join("side-0001.jpg").exists());
    assert!(env.out_names().is_empty());
    assert!(notices.is_empty());
}

#[test]
fn a_job_that_is_running_right_now_is_not_touched() {
    let env = Env::new();
    // A live job: its spool is open (the directory lock is held).
    let mut live = Spool::create(
        env.root(),
        "job-live",
        at(12),
        JobParams::from_para(&ParaParams::us_legal(
            300,
            ImageFormat::Jpeg { quality: 95 },
        )),
    )
    .unwrap();
    live.side_started(Side::A, START).unwrap();
    live.data(Side::A, TEXT_A).unwrap();
    live.side_ended(Side::A, END).unwrap();
    let dir = live.dir().to_path_buf();

    let (report, notices, _) = env.run();
    assert!(report.recovered.is_empty());
    assert_eq!(report.live, std::slice::from_ref(&dir));
    assert!(dir.join("side-0001.jpg").exists());
    assert_eq!(manifest(&dir).phase, Phase::Scanning);
    assert!(notices.is_empty());

    // The job ends (or its process dies): the lock goes, and the next
    // start-up finishes it.
    drop(live);
    let (report, ..) = env.run();
    assert_eq!(report.recovered.len(), 1);
    assert!(report.live.is_empty());
}

#[test]
fn a_job_with_no_completed_side_has_nothing_to_lose_and_is_removed() {
    let env = Env::new();
    let dir = build(env.root(), "job-g", 12, &[], Phase::Scanning);
    let (report, notices, _) = env.run();
    assert_eq!(report.empty_removed, 1);
    assert!(report.recovered.is_empty());
    assert!(!dir.exists());
    assert!(notices.is_empty());
    assert!(env.out_names().is_empty());
}

#[test]
fn a_missing_spool_root_is_an_empty_report_and_creates_nothing() {
    let env = Env::new();
    let (report, notices, log) = env.run();
    assert!(report.recovered.is_empty() && report.unreadable.is_empty() && report.live.is_empty());
    assert_eq!(report.already_published + report.empty_removed, 0);
    assert!(notices.is_empty());
    assert!(!env.root().exists());
    assert!(log.is_empty(), "{log:?}");
}

// ---- several jobs ----------------------------------------------------------------------------------------

#[test]
fn jobs_are_finished_in_order_and_one_that_fails_does_not_stop_the_others() {
    let env = Env::new();
    // Vision cannot read the first job's page: its processing fails, and the
    // job stays in the spool.
    let bad: &[u8] = crate::scan::testkit::PENCIL;
    env.vision.sees(bad, 1275, 2100, Sees::Fails);
    let first = build(env.root(), "20261206-143001", 1, &[bad], Phase::Scanned);
    let second = build(env.root(), "20261206-143002", 2, &[TEXT_A], Phase::Scanned);
    let (report, notices, log) = env.run();
    assert_eq!(report.recovered.len(), 2);
    assert_eq!(report.recovered[0].job_dir, first);
    assert!(matches!(
        report.recovered[0].result.document,
        Document::NotPublished(NoDocument::Failed(_))
    ));
    assert_eq!(
        report.recovered[0].result.spool,
        SpoolFate::Kept(first.clone())
    );
    assert!(first.exists(), "the pages stay for the next start-up");
    assert_eq!(report.recovered[1].job_dir, second);
    assert!(matches!(
        report.recovered[1].result.document,
        Document::Published { .. }
    ));
    assert!(!second.exists());
    assert_eq!(notices.len(), 2);
    assert_eq!(notices[0], Notice::RecoveryFailed);
    assert!(matches!(notices[1], Notice::Recovered { .. }));
    assert!(log.iter().any(|l| l.contains("20261206-143001")), "{log:?}");
}

#[test]
fn a_finished_job_is_not_done_twice() {
    let mut env = Env::new();
    env.settings.keep_spool = true;
    let dir = build(env.root(), "job-h", 12, &[TEXT_A], Phase::Scanned);
    let (first, ..) = env.run();
    assert_eq!(first.recovered.len(), 1);
    assert!(dir.exists(), "--keep-spool keeps it");
    assert!(manifest(&dir).published.is_some());
    let (second, notices, _) = env.run();
    assert!(second.recovered.is_empty());
    assert_eq!(second.already_published, 1);
    assert_eq!(env.out_names().len(), 1, "no second PDF");
    assert!(notices.is_empty());
}

#[test]
fn a_stop_between_jobs_leaves_the_rest_for_the_next_start() {
    let env = Env::new();
    let a = build(env.root(), "20261206-143001", 1, &[TEXT_A], Phase::Scanned);
    let b = build(env.root(), "20261206-143002", 2, &[TEXT_A], Phase::Scanned);
    let stop = AtomicBool::new(true);
    let (report, ..) = env.run_with_stop(&stop);
    assert!(report.recovered.is_empty());
    assert!(a.exists() && b.exists());
    assert!(env.out_names().is_empty());
}
