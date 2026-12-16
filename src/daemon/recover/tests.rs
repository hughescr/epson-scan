//! Start-up recovery on hand-built spool directories: scanned and not
//! published, a torn manifest, already published, a job that is live, jobs
//! that are not the daemon's to finish, jobs whose files the manifest does
//! not explain, and crashes injected at the named points of publication.
//! Vision is a fake; the decoder, the pipeline and the PDF writer are real.

use std::fs;
use std::os::unix::fs::PermissionsExt;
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
use crate::namegen::testkit::Scripted;
use crate::notify::{Attention, Notice, Notifier};
use crate::progress::testkit::{Event, Recording, pages, sheets};
use crate::progress::{Count, Kind, Outcome, Sink, Step};
use crate::publish::fault::{self, Point};
use crate::scan::job::{BlankCheck, OnFailure};
use crate::scan::outcome::{Document, Failure, NoDocument, ScanEnd, SpoolFate};
use crate::scan::testkit::{
    BLANK, FakeVision, Sees, TEXT_A, TEXT_B, pdf_page_count, pdf_page_text,
};
use crate::spool::{
    JobInfo, JobParams, JobState, MANIFEST_NAME, Manifest, NameSource, Origin, Phase,
    PublishIntent, RecordedName, Spool, SpoolLimits,
};
use crate::testdir::Scratch;
use crate::tiebreak::Context;

/// The scan time of job `n`: 14:30:12 local, `n` days after 2026-01-01. A
/// file name carries the day, so the jobs of one test get different names.
fn at(n: u32) -> DateTime<FixedOffset> {
    FixedOffset::west_opt(8 * 3600)
        .unwrap()
        .with_ymd_and_hms(2026, 1, 1, 14, 30, 12)
        .unwrap()
        + chrono::TimeDelta::days(i64::from(n))
}

/// The file name (without extension) of job `n` published with no
/// description.
fn name_of(n: u32) -> String {
    format!("{} Scan", at(n).format("%Y-%m-%d"))
}

fn pdf_of(second: u32) -> String {
    format!("{}.pdf", name_of(second))
}

fn roomy() -> SpoolLimits {
    SpoolLimits {
        min_free_bytes: 0,
        ..SpoolLimits::default()
    }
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
            page_geometry: crate::scan::job::PageGeometry::Scanner,
            paper_size: crate::geometry::StandardSize::Letter,
            scanner_jpeg_quality: 95,
            scanner_extras: crate::scan::acquire::RequestExtras::default(),
            scanner_idle_poll: std::time::Duration::from_millis(50),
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
            limits: roomy(),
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

    /// The visible files of the output directory (a crash may leave a
    /// hidden staging file, as a real one would).
    fn out_names(&self) -> Vec<String> {
        self.scratch
            .names_in(&self.settings.out_dir)
            .into_iter()
            .filter(|n| !n.starts_with('.'))
            .collect()
    }

    fn run(&self) -> (Report, Vec<Notice>, Vec<String>) {
        self.run_with_stop(&AtomicBool::new(false))
    }

    fn run_with_stop(&self, stop: &AtomicBool) -> (Report, Vec<Notice>, Vec<String>) {
        self.run_observed(stop, None)
    }

    /// Run recovery with its progress observed into `progress`.
    fn run_watched(&self, progress: &Recording) -> (Report, Vec<Notice>, Vec<String>) {
        self.run_observed(&AtomicBool::new(false), Some(progress))
    }

    fn run_observed(
        &self,
        stop: &AtomicBool,
        progress: Option<&dyn Sink>,
    ) -> (Report, Vec<Notice>, Vec<String>) {
        let recognize = |images: &[Vec<u8>]| self.vision.recognize(images);
        let mut notifier = Notices::default();
        let log = Lines::default();
        let report = recover(
            self.root(),
            &self.settings,
            &recognize,
            stop,
            &mut notifier,
            progress,
            &log,
        );
        (report, notifier.0, log.0.into_inner().unwrap())
    }

    /// Run recovery with a crash planned at `point` (after `skip` passes);
    /// `true` if it crashed there.
    fn run_crashing_at(&self, point: Point, skip: usize) -> bool {
        fault::reset();
        fault::crash_at(point, skip);
        let crashed = fault::crashes(|| self.run());
        fault::reset();
        crashed
    }

    fn info(&self) -> JobInfo {
        self.settings.job_info()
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

/// A job directory as an earlier run left it: these completed sides, a
/// manifest in this phase, and this job record.
fn build_with(
    env: &Env,
    id: &str,
    second: u32,
    sides: &[&[u8]],
    phase: Phase,
    info: JobInfo,
) -> PathBuf {
    let mut spool = Spool::create(
        env.root(),
        id,
        at(second),
        JobParams::from_para(&ParaParams::us_legal(
            300,
            ImageFormat::Jpeg { quality: 95 },
        )),
        info,
        roomy(),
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

fn build(env: &Env, id: &str, second: u32, sides: &[&[u8]], phase: Phase) -> PathBuf {
    build_with(env, id, second, sides, phase, env.info())
}

fn manifest(dir: &Path) -> Manifest {
    Manifest::from_json(&fs::read_to_string(dir.join(MANIFEST_NAME)).unwrap()).unwrap()
}

fn rewrite(dir: &Path, edit: impl FnOnce(&mut Manifest)) {
    let mut m = manifest(dir);
    edit(&mut m);
    fs::write(dir.join(MANIFEST_NAME), m.to_json()).unwrap();
}

fn assert_no_page_text(log: &[String]) {
    for line in log {
        assert!(
            !line.contains("Invoice") && !line.contains("Roma"),
            "{line}"
        );
    }
}

// ---- scanned, not published ---------------------------------------------------------------------------

#[test]
fn a_job_scanned_but_never_published_is_finished_and_its_spool_removed() {
    let env = Env::new();
    let dir = build(&env, "job-a", 12, &[TEXT_A, BLANK], Phase::Scanned);
    let (report, notices, log) = env.run();
    assert_eq!(report.recovered.len(), 1);
    let done = &report.recovered[0];
    assert_eq!(done.job_dir, dir);
    assert_eq!(
        done.result.document,
        Document::Published {
            path: env.settings.out_dir.join(pdf_of(12)),
            pages: 1,
            incomplete: false,
            model_named: false,
        },
        "{log:?}"
    );
    assert_eq!(done.result.spool, SpoolFate::Removed);
    assert!(done.result.is_finished());
    assert_eq!(env.out_names(), [pdf_of(12)]);
    let pdf = fs::read(env.settings.out_dir.join(pdf_of(12))).unwrap();
    assert_eq!(pdf_page_count(&pdf), 1, "the blank back was dropped");
    assert!(pdf_page_text(&pdf, 1).contains("Invoice received"));
    assert!(env.jobs().is_empty());
    assert_eq!(
        notices,
        [Notice::Recovered {
            name: pdf_of(12),
            pages: 1,
            incomplete: false,
            model_named: false,
        }]
    );
    assert!(log.iter().any(|l| l.contains("job-a")), "{log:?}");
    assert_no_page_text(&log);
}

#[test]
fn a_job_the_program_died_in_the_middle_of_becomes_an_incomplete_document() {
    let env = Env::new();
    let dir = build(&env, "job-b", 30, &[TEXT_A, BLANK, TEXT_B], Phase::Scanning);
    rewrite(&dir, |m| {
        m.sides.push(crate::spool::SideRecord {
            index: 4,
            sheet: 2,
            face: Side::B,
            bytes: 2000,
            complete: false,
            blank: false,
            show_through: false,
        });
    });
    fs::write(dir.join("side-0004.jpg.part"), &TEXT_B[..2000]).unwrap();

    let (report, notices, _log) = env.run();
    let done = &report.recovered[0];
    let name = format!("{} (incomplete).pdf", name_of(30));
    assert_eq!(
        done.result.document,
        Document::Published {
            path: env.settings.out_dir.join(&name),
            pages: 2,
            incomplete: true,
            model_named: false,
        }
    );
    assert!(matches!(
        done.result.scan,
        ScanEnd::Failed(Failure::Interrupted)
    ));
    assert!(!done.result.is_finished());
    assert_eq!(env.out_names(), std::slice::from_ref(&name));
    assert!(env.jobs().is_empty());
    assert_eq!(
        notices,
        [
            Notice::Recovered {
                name,
                pages: 2,
                incomplete: true,
                model_named: false,
            },
            Notice::Attention {
                what: Attention::IncompletePdf,
                blocked: false,
                covered: true,
            },
        ]
    );
}

#[test]
fn a_job_whose_scan_failed_is_published_incomplete_too() {
    let env = Env::new();
    build(&env, "job-c", 40, &[TEXT_A], Phase::Failed);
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
    let dir = build(&env, "job-d", 12, &[TEXT_A, TEXT_B], Phase::Scanning);
    rewrite(&dir, |m| {
        m.sides[1].complete = false;
        m.sides[1].bytes = 0;
    });
    let (report, ..) = env.run();
    match &report.recovered[0].result.document {
        Document::Published { pages, .. } => assert_eq!(*pages, 2),
        other @ Document::NotPublished(_) => panic!("{other:?}"),
    }
}

// ---- the job's own record decides (item 9) ----------------------------------------------------------------

#[test]
fn a_job_is_published_to_its_recorded_folder_under_its_recorded_name() {
    let mut env = Env::new();
    let elsewhere = env.scratch.path("elsewhere");
    fs::create_dir(&elsewhere).unwrap();
    let info = JobInfo {
        out_dir: elsewhere.clone(),
        name: Some("Library letter".to_owned()),
        ..env.info()
    };
    build_with(&env, "job-r", 12, &[TEXT_A], Phase::Scanned, info);
    // The daemon's own setting has changed since.
    env.settings.out_dir = env.scratch.path("out");
    let (report, ..) = env.run();
    assert_eq!(
        report.recovered[0].result.document,
        Document::Published {
            path: elsewhere.join("Library letter.pdf"),
            pages: 1,
            incomplete: false,
            model_named: false,
        }
    );
    assert!(env.out_names().is_empty());
}

#[test]
fn a_job_whose_policy_is_keep_spool_on_failure_is_held_not_published() {
    let env = Env::new();
    let info = JobInfo {
        on_failure: OnFailure::KeepSpool,
        ..env.info()
    };
    let dir = build_with(&env, "job-k", 12, &[TEXT_A], Phase::Failed, info);
    let (report, ..) = env.run();
    assert!(matches!(
        report.recovered[0].result.document,
        Document::NotPublished(NoDocument::KeptByPolicy)
    ));
    assert!(env.out_names().is_empty());
    assert_eq!(manifest(&dir).state, JobState::Held);
    // Held is terminal: the next start leaves it alone.
    let (again, ..) = env.run();
    assert!(again.recovered.is_empty());
    assert_eq!(again.left_alone, [dir]);
}

#[test]
fn manual_held_and_all_blank_jobs_are_untouched_and_listed_once_by_path() {
    let env = Env::new();
    let manual = build_with(
        &env,
        "job-manual",
        1,
        &[TEXT_A],
        Phase::Scanned,
        JobInfo {
            origin: Origin::Manual,
            ..env.info()
        },
    );
    let held = build(&env, "job-held", 2, &[TEXT_A], Phase::Scanned);
    rewrite(&held, |m| m.state = JobState::Held);
    let blank = build(&env, "job-blank", 3, &[BLANK], Phase::Scanned);
    rewrite(&blank, |m| m.state = JobState::AllBlank);
    let before: Vec<Vec<String>> = [&manual, &held, &blank]
        .iter()
        .map(|d| env.scratch.names_in(d))
        .collect();
    let (report, notices, log) = env.run();
    assert!(report.recovered.is_empty());
    let mut left = report.left_alone.clone();
    left.sort();
    let mut expect = vec![manual.clone(), held.clone(), blank.clone()];
    expect.sort();
    assert_eq!(left, expect);
    assert!(env.out_names().is_empty());
    assert!(notices.is_empty());
    for (dir, names) in [&manual, &held, &blank].iter().zip(before) {
        assert_eq!(env.scratch.names_in(dir), names);
        let mentions = log
            .iter()
            .filter(|l| l.contains(&dir.display().to_string()))
            .count();
        assert_eq!(mentions, 1, "{dir:?}: {log:?}");
    }
}

// ---- left alone: unreadable, untrusted, inconsistent (items 3, 4) --------------------------------------------

#[test]
fn a_torn_manifest_is_left_in_place_and_reported_by_path_only() {
    let env = Env::new();
    let dir = build(&env, "job-e", 12, &[TEXT_A], Phase::Scanned);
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
    assert!(
        !mentions[0].contains("version") && !mentions[0].contains("started"),
        "{mentions:?}"
    );
}

#[test]
fn a_version_1_job_is_left_in_place_and_listed() {
    let env = Env::new();
    let dir = build(&env, "job-v1", 12, &[TEXT_A], Phase::Scanned);
    let old = r#"{"version":1,"job_id":"job-v1","sides":[{"index":1,"file":"side-0001.jpg"}]}"#;
    fs::write(dir.join(MANIFEST_NAME), old).unwrap();
    let (report, _, log) = env.run();
    assert_eq!(report.unreadable, std::slice::from_ref(&dir));
    assert!(dir.join("side-0001.jpg").exists());
    assert!(log.iter().any(|l| l.contains("version 1")), "{log:?}");
}

#[test]
fn a_missing_manifest_and_a_foreign_directory_are_unreadable_not_deleted() {
    let env = Env::new();
    fs::create_dir_all(env.root().join("not-a-job")).unwrap();
    fs::set_permissions(env.root(), fs::Permissions::from_mode(0o700)).unwrap();
    fs::write(env.root().join("not-a-job/notes.txt"), "mine").unwrap();
    fs::write(env.root().join("stray-file.txt"), "x").unwrap();
    fs::create_dir_all(env.root().join(".hidden")).unwrap();
    let (report, ..) = env.run();
    assert_eq!(report.unreadable, [env.root().join("not-a-job")]);
    assert!(env.root().join("not-a-job/notes.txt").exists());
    assert!(env.root().join("stray-file.txt").exists());
}

#[test]
fn a_spool_root_others_can_write_to_is_not_touched_at_all() {
    let env = Env::new();
    let dir = build(&env, "job-t", 12, &[TEXT_A], Phase::Scanned);
    fs::set_permissions(env.root(), fs::Permissions::from_mode(0o777)).unwrap();
    let (report, ..) = env.run();
    fs::set_permissions(env.root(), fs::Permissions::from_mode(0o700)).unwrap();
    assert_eq!(report.untrusted, [env.root().to_path_buf()]);
    assert!(report.recovered.is_empty());
    assert!(dir.join("side-0001.jpg").exists());
    assert!(env.out_names().is_empty());
}

#[test]
fn a_job_with_an_unexplained_side_file_is_preserved_whole() {
    let env = Env::new();
    let dir = build(&env, "job-x", 12, &[TEXT_A], Phase::Scanned);
    fs::write(dir.join("side-0002.jpg"), TEXT_B).unwrap();
    let before = env.scratch.names_in(&dir);
    let (report, notices, log) = env.run();
    assert_eq!(report.inconsistent, std::slice::from_ref(&dir));
    assert!(report.recovered.is_empty());
    assert_eq!(env.scratch.names_in(&dir), before, "nothing was deleted");
    assert!(env.out_names().is_empty(), "nothing was published");
    assert!(notices.is_empty());
    assert!(
        log.iter().any(|l| l.contains(&dir.display().to_string())),
        "{log:?}"
    );
}

#[test]
fn a_job_with_no_recorded_side_but_a_side_file_on_disk_is_not_removed_as_empty() {
    let env = Env::new();
    let dir = build(&env, "job-y", 12, &[], Phase::Scanning);
    fs::write(dir.join("side-0001.jpg"), TEXT_A).unwrap();
    let (report, ..) = env.run();
    assert_eq!(report.empty_removed, 0);
    assert_eq!(report.inconsistent, std::slice::from_ref(&dir));
    assert!(dir.join("side-0001.jpg").exists());
}

#[test]
fn a_job_whose_side_cannot_be_read_or_has_another_length_is_preserved() {
    let env = Env::new();
    let short = build(&env, "job-s", 12, &[TEXT_A, TEXT_B], Phase::Scanned);
    let side = short.join("side-0002.jpg");
    let bytes = fs::read(&side).unwrap();
    fs::write(&side, &bytes[..bytes.len() - 10]).unwrap();
    let locked = build(&env, "job-u", 13, &[TEXT_A], Phase::Scanned);
    fs::set_permissions(
        locked.join("side-0001.jpg"),
        fs::Permissions::from_mode(0o000),
    )
    .unwrap();
    let (report, ..) = env.run();
    fs::set_permissions(
        locked.join("side-0001.jpg"),
        fs::Permissions::from_mode(0o600),
    )
    .unwrap();
    let mut got = report.inconsistent.clone();
    got.sort();
    assert_eq!(got, [short, locked]);
    assert!(env.out_names().is_empty());
}

#[test]
fn a_job_recorded_as_published_has_its_cleanup_finished_without_publishing_again() {
    let env = Env::new();
    let dir = build(&env, "job-f", 12, &[TEXT_A], Phase::Scanned);
    rewrite(&dir, |m| {
        m.published = Some("/Users/Shared/Desktop/Done.pdf".to_owned());
        m.state = JobState::Published;
    });
    // Cleanup had already begun: the side is gone.
    fs::remove_file(dir.join("side-0001.jpg")).unwrap();
    let (report, notices, _) = env.run();
    assert!(report.recovered.is_empty());
    assert_eq!(report.already_published, 1);
    assert!(!dir.exists());
    assert!(env.out_names().is_empty());
    assert!(notices.is_empty());
}

#[test]
fn a_job_that_is_running_right_now_is_not_touched() {
    let env = Env::new();
    let mut live = Spool::create(
        env.root(),
        "job-live",
        at(12),
        JobParams::from_para(&ParaParams::us_legal(
            300,
            ImageFormat::Jpeg { quality: 95 },
        )),
        env.info(),
        roomy(),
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

    drop(live);
    let (report, ..) = env.run();
    assert_eq!(report.recovered.len(), 1);
    assert!(report.live.is_empty());
}

#[test]
fn a_job_with_no_completed_side_and_no_side_file_has_nothing_to_lose_and_is_removed() {
    let env = Env::new();
    let dir = build(&env, "job-g", 12, &[], Phase::Scanning);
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
    let bad: &[u8] = crate::scan::testkit::PENCIL;
    env.vision.sees(bad, 1275, 2100, Sees::Fails);
    let first = build(&env, "20261206-143001", 1, &[bad], Phase::Scanned);
    let second = build(&env, "20261206-143002", 2, &[TEXT_A], Phase::Scanned);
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
    assert_eq!(
        manifest(&first).attempts,
        0,
        "a failure that is not a crash"
    );
    assert_eq!(report.recovered[1].job_dir, second);
    assert!(matches!(
        report.recovered[1].result.document,
        Document::Published { .. }
    ));
    assert!(!second.exists());
    assert_eq!(notices.len(), 3);
    assert_eq!(notices[0], Notice::RecoveryFailed);
    // One failure-only notice for the failed job, none for the other.
    assert_eq!(
        notices[1],
        Notice::Attention {
            what: Attention::DidNotFinish,
            blocked: false,
            covered: true,
        }
    );
    assert!(matches!(notices[2], Notice::Recovered { .. }));
    assert!(log.iter().any(|l| l.contains("20261206-143001")), "{log:?}");
}

#[test]
fn a_finished_job_kept_by_keep_spool_is_not_done_twice() {
    let mut env = Env::new();
    env.settings.keep_spool = true;
    let dir = build(&env, "job-h", 12, &[TEXT_A], Phase::Scanned);
    let (first, ..) = env.run();
    assert_eq!(first.recovered.len(), 1);
    assert!(dir.exists(), "--keep-spool keeps it");
    assert!(manifest(&dir).published.is_some());
    assert_eq!(manifest(&dir).state, JobState::Held);
    let (second, notices, _) = env.run();
    assert!(second.recovered.is_empty());
    assert_eq!(second.left_alone, [dir]);
    assert_eq!(env.out_names().len(), 1, "no second PDF");
    assert!(notices.is_empty());
}

#[test]
fn a_stop_between_jobs_leaves_the_rest_for_the_next_start() {
    let env = Env::new();
    let a = build(&env, "20261206-143001", 1, &[TEXT_A], Phase::Scanned);
    let b = build(&env, "20261206-143002", 2, &[TEXT_A], Phase::Scanned);
    let stop = AtomicBool::new(true);
    let (report, ..) = env.run_with_stop(&stop);
    assert!(report.recovered.is_empty());
    assert!(a.exists() && b.exists());
    assert!(env.out_names().is_empty());
}

// ---- exactly-once publication: crashes at the named points (item 5) ------------------------------------

#[test]
fn a_crash_after_the_intent_and_before_the_pdf_is_visible_publishes_once_on_restart() {
    let env = Env::new();
    let dir = build(&env, "job-i", 12, &[TEXT_A], Phase::Scanned);
    assert!(env.run_crashing_at(Point::IntentRecorded, 0));
    assert!(env.out_names().is_empty(), "nothing is visible yet");
    let intent = manifest(&dir).intent.expect("the intent is on disk");
    assert_eq!(intent.path, env.settings.out_dir.join(pdf_of(12)));

    let (report, ..) = env.run();
    assert!(matches!(
        report.recovered[0].result.document,
        Document::Published { .. }
    ));
    assert_eq!(env.out_names(), [pdf_of(12)]);
    assert!(!dir.exists());
}

#[test]
fn a_crash_after_the_pdf_is_visible_and_before_it_is_recorded_does_not_publish_twice() {
    for point in [
        Point::PdfPublished,
        Point::SyncOutDir,
        Point::MarkingPublished,
    ] {
        let env = Env::new();
        let dir = build(&env, "job-p", 12, &[TEXT_A], Phase::Scanned);
        assert!(env.run_crashing_at(point, 0), "{point:?}");
        assert_eq!(env.out_names(), [pdf_of(12)], "{point:?}");
        assert_eq!(manifest(&dir).state, JobState::Open, "{point:?}");
        let pdf = fs::read(env.settings.out_dir.join(pdf_of(12))).unwrap();

        let (report, notices, _) = env.run();
        assert!(report.recovered.is_empty(), "{point:?}");
        assert_eq!(report.already_published, 1, "{point:?}");
        assert_eq!(env.out_names(), [pdf_of(12)], "{point:?}: no second PDF");
        assert_eq!(
            fs::read(env.settings.out_dir.join(pdf_of(12))).unwrap(),
            pdf
        );
        assert!(!dir.exists(), "{point:?}: cleanup was finished");
        assert!(notices.is_empty());
    }
}

#[test]
fn a_crash_after_the_pdf_was_recorded_finishes_the_cleanup_on_restart() {
    let env = Env::new();
    let dir = build(&env, "job-m", 12, &[TEXT_A], Phase::Scanned);
    assert!(env.run_crashing_at(Point::MarkedPublished, 0));
    assert_eq!(manifest(&dir).state, JobState::Published);
    let (report, ..) = env.run();
    assert_eq!(report.already_published, 1);
    assert!(!dir.exists());
    assert_eq!(env.out_names(), [pdf_of(12)]);
}

#[test]
fn a_failed_publication_record_keeps_the_spool_and_the_restart_makes_no_duplicate() {
    let env = Env::new();
    let dir = build(&env, "job-w", 12, &[TEXT_A], Phase::Scanned);
    fault::reset();
    fault::fail_at(Point::MarkingPublished, 0);
    let (report, ..) = env.run();
    fault::reset();
    assert!(matches!(
        report.recovered[0].result.document,
        Document::Published { .. }
    ));
    assert_eq!(
        report.recovered[0].result.spool,
        SpoolFate::Kept(dir.clone())
    );
    assert!(dir.join("side-0001.jpg").exists(), "the spool is kept");
    assert_eq!(env.out_names(), [pdf_of(12)]);

    let (again, ..) = env.run();
    assert!(again.recovered.is_empty());
    assert_eq!(again.already_published, 1);
    assert_eq!(env.out_names(), [pdf_of(12)], "no second PDF");
    assert!(!dir.exists());
}

/// What a test saw of a directory, for a failure's message: its names, or
/// that it is gone.
fn listing(env: &Env, dir: &Path) -> String {
    if dir.exists() {
        format!("{:?}", env.scratch.names_in(dir))
    } else {
        "gone".to_owned()
    }
}

#[test]
fn an_output_folder_that_cannot_be_flushed_keeps_the_spool_and_the_restart_makes_no_duplicate() {
    let env = Env::new();
    let dir = build(&env, "job-n", 12, &[TEXT_A], Phase::Scanned);
    fault::reset();
    fault::fail_at(Point::SyncOutDir, 0);
    let first = env.run();
    // Taken before the reset. This test failed now and then under the whole
    // suite's load and never alone; every assertion below prints all of
    // this, so the next failure says which step and what state.
    let trace = fault::trace();
    fault::reset();
    let state = |stage: &str, again: Option<&(Report, Vec<Notice>, Vec<String>)>| {
        let manifest = fs::read_to_string(dir.join(MANIFEST_NAME))
            .unwrap_or_else(|e| format!("(unreadable: {e})"));
        format!(
            "failed at: {stage}\nfault points passed in the first run: {trace:?}\nfirst run: \
             {:#?}\nfirst run notices: {:?}\nfirst run log: {:#?}\nsecond run: {again:#?}\n\
             spool directory now: {}\nmanifest now: {manifest}\noutput folder now: {:?}",
            first.0,
            first.1,
            first.2,
            listing(&env, &dir),
            env.out_names()
        )
    };
    assert_eq!(
        first.0.recovered.first().map(|r| &r.result.spool),
        Some(&SpoolFate::Kept(dir.clone())),
        "{}",
        state("the first run kept the spool", None)
    );
    assert_eq!(
        env.out_names(),
        [pdf_of(12)],
        "{}",
        state("the first run published one PDF", None)
    );
    let again = env.run();
    assert_eq!(
        again.0.already_published,
        1,
        "{}",
        state("the restart found the PDF published", Some(&again))
    );
    assert_eq!(
        env.out_names(),
        [pdf_of(12)],
        "{}",
        state("the restart made no second PDF", Some(&again))
    );
    assert!(
        !dir.exists(),
        "{}",
        state("the restart removed the spool", Some(&again))
    );
}

#[test]
fn an_intent_whose_name_holds_another_file_publishes_under_the_next_name() {
    let env = Env::new();
    let dir = build(&env, "job-o", 12, &[TEXT_A], Phase::Scanned);
    let taken = env.settings.out_dir.join(pdf_of(12));
    fs::write(&taken, b"someone else's file").unwrap();
    rewrite(&dir, |m| {
        m.intent = Some(PublishIntent {
            path: taken.clone(),
            sha256: [1; 32],
            bytes: 12_345,
        });
    });
    let (report, ..) = env.run();
    let Document::Published { path, .. } = &report.recovered[0].result.document else {
        panic!("{:?}", report.recovered[0].result.document);
    };
    assert_ne!(path, &taken);
    assert_eq!(fs::read(&taken).unwrap(), b"someone else's file");
    assert_eq!(env.out_names().len(), 2);
}

#[test]
fn a_job_whose_processing_crashed_twice_is_quarantined_and_never_retried() {
    let env = Env::new();
    let dir = build(&env, "job-q", 12, &[TEXT_A], Phase::Scanned);
    assert!(env.run_crashing_at(Point::AttemptRecorded, 0));
    assert_eq!(manifest(&dir).attempts, 1);
    // The second crash comes later in processing: it counts the same.
    assert!(env.run_crashing_at(Point::IntentRecorded, 0));
    assert_eq!(manifest(&dir).attempts, 2);

    // A second job set aside the same way.
    let other = build(&env, "job-r", 13, &[TEXT_A], Phase::Scanned);
    rewrite(&other, |m| m.attempts = 2);

    let before = env.scratch.names_in(&dir);
    let (report, notices, log) = env.run();
    assert_eq!(report.quarantined, [dir.clone(), other.clone()]);
    assert!(report.recovered.is_empty());
    assert_eq!(env.scratch.names_in(&dir), before, "left in place");
    assert!(env.out_names().is_empty());
    // One attention notice for this start, not one per job.
    let quarantined = Notice::Attention {
        what: Attention::Quarantined,
        blocked: false,
        covered: false,
    };
    assert_eq!(notices, std::slice::from_ref(&quarantined));
    assert!(
        log.iter()
            .any(|l| l.contains("quarantined") && l.contains(&dir.display().to_string())),
        "{log:?}"
    );
    // And again: still never retried, and said again at this start.
    let (again, notices, _) = env.run();
    assert_eq!(again.quarantined, [dir, other]);
    assert!(env.out_names().is_empty());
    assert_eq!(notices, std::slice::from_ref(&quarantined));
    // No full notice tells it: full mode shows the fixed notice too.
    crate::daemon::testkit::assert_told_once(
        &notices,
        Attention::Quarantined,
        false,
        &[],
        "quarantined",
    );
}

/// Every failure-only notice of a recovered job ([`super::tell`]), in each
/// mode: off shows nothing, failures the one fixed notice, full the
/// recovery's own full notice or, where it has none, the fixed notice.
#[test]
fn every_recovered_outcome_that_needs_attention_is_shown_once_in_each_mode() {
    use crate::scan::outcome::{JobResult, Link, ScannerStatus};

    let recovered = |scan: ScanEnd, document: Document| JobResult {
        job_id: "20261206-143012".to_owned(),
        scan,
        scanner: ScannerStatus {
            link: Link::Lost,
            feeder: None,
        },
        sides_scanned: 2,
        blank_dropped: Vec::new(),
        show_through_dropped: Vec::new(),
        document,
        spool: SpoolFate::Removed,
        warnings: Vec::new(),
    };
    let cut_off = || ScanEnd::Failed(Failure::Interrupted);
    let incomplete = Notice::Recovered {
        name: "2026-12-06 Scan (incomplete).pdf".to_owned(),
        pages: 1,
        incomplete: true,
        model_named: false,
    };
    for (name, result, what, full) in [
        (
            "incomplete",
            recovered(
                cut_off(),
                Document::Published {
                    path: PathBuf::from("/out/2026-12-06 Scan (incomplete).pdf"),
                    pages: 1,
                    incomplete: true,
                    model_named: false,
                },
            ),
            Attention::IncompletePdf,
            vec![incomplete],
        ),
        (
            "all blank",
            recovered(
                ScanEnd::Complete,
                Document::NotPublished(NoDocument::AllBlank),
            ),
            Attention::AllBlank,
            Vec::new(),
        ),
        (
            "kept",
            recovered(cut_off(), Document::NotPublished(NoDocument::KeptByPolicy)),
            Attention::KeptNoPdf,
            Vec::new(),
        ),
        (
            "nothing usable",
            recovered(
                ScanEnd::Complete,
                Document::NotPublished(NoDocument::NothingScanned),
            ),
            Attention::NoPagesScanned,
            Vec::new(),
        ),
        (
            "failed",
            recovered(
                ScanEnd::Complete,
                Document::NotPublished(NoDocument::Failed("cannot write".to_owned())),
            ),
            Attention::DidNotFinish,
            vec![Notice::RecoveryFailed],
        ),
        (
            "vision timeout",
            recovered(
                cut_off(),
                Document::NotPublished(NoDocument::VisionTimeout("no answer".to_owned())),
            ),
            Attention::DidNotFinish,
            vec![Notice::RecoveryFailed],
        ),
    ] {
        let mut notices = Notices::default();
        super::tell(&result, &mut notices);
        crate::daemon::testkit::assert_told_once(&notices.0, what, false, &full, name);
    }
    // A stopped attempt is paused, not failed: nothing in any mode.
    let mut notices = Notices::default();
    super::tell(
        &recovered(cut_off(), Document::NotPublished(NoDocument::Deferred)),
        &mut notices,
    );
    assert!(notices.0.is_empty(), "{:?}", notices.0);
}

#[test]
fn a_stop_at_a_phase_boundary_leaves_the_job_for_the_next_start() {
    let env = Env::new();
    let dir = build(&env, "job-z", 12, &[TEXT_A], Phase::Scanned);
    // A stop that arrives once processing is under way: the flag is set
    // when the job's processing reads it at its first phase boundary.
    let stopping = AtomicBool::new(true);
    let recognize = |images: &[Vec<u8>]| env.vision.recognize(images);
    let info = manifest(&dir).info;
    let job_settings = crate::scan::job::Settings {
        stop: Some(&stopping),
        ..env.settings.recovery_settings(&info, 300.0)
    };
    let spool = Spool::open(&dir, roomy()).unwrap();
    let acquired = crate::scan::acquire::Acquired {
        end: ScanEnd::Complete,
        scanner: crate::scan::outcome::ScannerStatus {
            link: crate::scan::outcome::Link::Lost,
            feeder: None,
        },
        warnings: Vec::new(),
        feed: None,
    };
    let result = crate::scan::job::finish(
        spool,
        acquired,
        &job_settings,
        &recognize,
        &crate::scan::name::NoSuggestion,
        at(12),
        &mut Vec::new(),
    );
    assert_eq!(
        result.document,
        Document::NotPublished(NoDocument::Deferred)
    );
    assert!(dir.join("side-0001.jpg").exists());
    assert_eq!(manifest(&dir).state, JobState::Open);
    assert_eq!(manifest(&dir).attempts, 0);
    assert!(env.out_names().is_empty());
    let (report, ..) = env.run();
    assert!(matches!(
        report.recovered[0].result.document,
        Document::Published { .. }
    ));
}

// ---- recorded names and model-written titles ---------------------------------------------------------------

fn model_name(base: &str) -> RecordedName {
    RecordedName {
        base: base.to_owned(),
        source: NameSource::Model,
        document_source: None,
    }
}

#[test]
fn a_job_with_no_recorded_name_is_recovered_under_the_default_name_without_asking_a_model() {
    let mut env = Env::new();
    let model = Scripted::titling("Never Asked");
    env.settings.name_model = Some(model.namer());
    let dir = build(&env, "job-n", 12, &[TEXT_A], Phase::Scanned);
    // A manifest written before base names were recorded: an intent whose
    // file is not there, and no name.
    let old = env.settings.out_dir.join("2026-12-06 Old Title (2).pdf");
    rewrite(&dir, |m| {
        m.name = None;
        m.intent = Some(PublishIntent {
            path: old,
            sha256: [0; 32],
            bytes: 1,
        });
    });
    let (report, ..) = env.run();
    assert_eq!(model.calls(), 0);
    assert_eq!(env.out_names(), [pdf_of(12)]);
    assert!(matches!(
        report.recovered[0].result.document,
        Document::Published {
            model_named: false,
            ..
        }
    ));
}

#[test]
fn a_recovered_job_publishes_under_its_recorded_name_exactly() {
    let mut env = Env::new();
    let model = Scripted::titling("Never Asked");
    env.settings.name_model = Some(model.namer());
    let dir = build(&env, "job-r", 12, &[TEXT_A], Phase::Scanned);
    rewrite(&dir, |m| {
        m.name = Some(model_name("Minutes-1"));
    });
    let (report, notices, _) = env.run();
    assert_eq!(model.calls(), 0);
    // The date is the original scan time's, not today's.
    assert_eq!(
        env.out_names(),
        [format!("{} Minutes-1.pdf", at(12).format("%Y-%m-%d"))]
    );
    assert!(matches!(
        report.recovered[0].result.document,
        Document::Published {
            model_named: true,
            ..
        }
    ));
    assert!(matches!(
        notices[..],
        [Notice::Recovered {
            model_named: true,
            ..
        }]
    ));
}

/// Every log line recovery writes through the daemon's real log writer and
/// log notifier, for a job published by recovery and one already published
/// whose record cannot be written (an error path): the model's title is in
/// none of them.
#[test]
fn a_model_written_name_reaches_no_recovery_log_line() {
    use std::sync::Arc;

    use crate::daemon::cli::WriterLog;
    use crate::notify::{Fanout, HIDDEN_NAME, LogNotifier};

    const SENTINEL: &str = "ZEBRAFISHTITLE";
    let env = Env::new();
    // A job whose PDF became visible before a crash, then one that was never
    // published.
    let dir = build(&env, "job-1", 11, &[TEXT_A], Phase::Scanned);
    rewrite(&dir, |m| {
        m.name = Some(model_name(&format!("{SENTINEL} Letter")));
    });
    assert!(env.run_crashing_at(Point::PdfPublished, 0));
    let dir = build(&env, "job-3", 13, &[TEXT_A], Phase::Scanned);
    rewrite(&dir, |m| {
        m.name = Some(model_name(&format!("{SENTINEL} Statement")));
    });

    let log = Arc::new(WriterLog::new(Vec::<u8>::new()));
    let dyn_log: Arc<dyn Log> = log.clone();
    let mut notifier = Fanout(vec![Box::new(LogNotifier::new(Arc::clone(&dyn_log)))]);
    let recognize = |images: &[Vec<u8>]| env.vision.recognize(images);
    // The first already-published job cannot record its publication.
    fault::reset();
    fault::fail_at(Point::MarkingPublished, 0);
    let report = recover(
        env.root(),
        &env.settings,
        &recognize,
        &AtomicBool::new(false),
        &mut notifier,
        None,
        dyn_log.as_ref(),
    );
    fault::reset();
    drop(notifier);
    drop(dyn_log);
    let written = Arc::try_unwrap(log).ok().unwrap().into_inner();
    let text = String::from_utf8(written).unwrap();
    assert_eq!(report.already_published, 1, "{text}");
    assert_eq!(report.recovered.len(), 1, "{text}");
    assert!(text.contains("cannot be recorded"), "{text}");
    assert!(text.contains("notice: Scan recovered"), "{text}");
    assert!(!text.contains(SENTINEL), "{text}");
    assert!(
        text.matches(HIDDEN_NAME).count() >= 4,
        "the paths are shown as their folder and the marker: {text}"
    );
    // The files themselves carry the titles.
    assert_eq!(
        env.out_names()
            .iter()
            .filter(|n| n.contains(SENTINEL))
            .count(),
        2
    );
}

// ---- progress -------------------------------------------------------------------------------------------------

#[test]
fn a_resumed_document_shows_reading_with_its_sheets_and_is_never_named() {
    let mut env = Env::new();
    let model = Scripted::titling("Never Asked");
    env.settings.name_model = Some(model.namer());
    // Two duplex sheets with blank backs, the scan finished.
    build(
        &env,
        "job-p",
        12,
        &[TEXT_A, BLANK, TEXT_B, BLANK],
        Phase::Scanned,
    );
    let progress = Recording::default();
    let (report, ..) = env.run_watched(&progress);
    assert!(matches!(
        report.recovered[0].result.document,
        Document::Published { pages: 2, .. }
    ));
    assert_eq!(model.calls(), 0);
    // Counted from the reopened manifest; blank backs leave the page count
    // after the blank check; no naming step for a resumed document.
    assert_eq!(
        progress.shown(),
        [
            (Step::CountingSheets, sheets(2), None),
            (Step::CheckingBlanks, sheets(2), None),
            (Step::RecognisingText, pages(2), None),
            (Step::BuildingPdf, pages(2), None),
            (Step::BuildingPdf, pages(2), Some(Outcome::Saved)),
        ]
    );
    assert!(progress.kinds().iter().all(|k| *k == Kind::Recovery));
}

#[test]
fn a_resumed_document_with_no_whole_sheet_has_no_count_until_its_pages() {
    let env = Env::new();
    // One front: the program died before its back.
    build(&env, "job-p", 12, &[TEXT_A], Phase::Scanning);
    let progress = Recording::default();
    env.run_watched(&progress);
    assert_eq!(
        progress.shown(),
        [
            (Step::CountingSheets, Count::None, None),
            (Step::CheckingBlanks, Count::None, None),
            (Step::RecognisingText, pages(1), None),
            (Step::BuildingPdf, pages(1), None),
            (
                Step::BuildingPdf,
                pages(1),
                Some(Outcome::Attention(Attention::IncompletePdf))
            ),
        ]
    );
}

#[test]
fn an_all_blank_resumed_document_ends_after_its_blank_check() {
    let env = Env::new();
    build(&env, "job-b", 12, &[BLANK, BLANK], Phase::Scanned);
    let progress = Recording::default();
    env.run_watched(&progress);
    assert_eq!(
        progress.shown(),
        [
            (Step::CountingSheets, sheets(1), None),
            (Step::CheckingBlanks, sheets(1), None),
            (
                Step::CheckingBlanks,
                sheets(1),
                Some(Outcome::Attention(Attention::AllBlank))
            ),
        ]
    );
}

#[test]
fn recovery_shows_nothing_for_a_document_it_does_not_process() {
    let env = Env::new();
    // Made by `scand scan`.
    build_with(
        &env,
        "job-1-manual",
        1,
        &[TEXT_A],
        Phase::Scanned,
        JobInfo {
            origin: Origin::Manual,
            ..env.info()
        },
    );
    // Held.
    let held = build(&env, "job-2-held", 2, &[TEXT_A], Phase::Scanned);
    rewrite(&held, |m| m.state = JobState::Held);
    // Quarantined.
    let quarantined = build(&env, "job-3-quarantined", 3, &[TEXT_A], Phase::Scanned);
    rewrite(&quarantined, |m| m.attempts = 2);
    // Already published, its cleanup interrupted.
    let published = build(&env, "job-4-published", 4, &[TEXT_A], Phase::Scanned);
    rewrite(&published, |m| m.state = JobState::Published);
    // Nothing scanned.
    build(&env, "job-5-empty", 5, &[], Phase::Scanned);
    // A failed scan whose policy only keeps the pages.
    build_with(
        &env,
        "job-6-kept",
        6,
        &[TEXT_A],
        Phase::Failed,
        JobInfo {
            on_failure: OnFailure::KeepSpool,
            ..env.info()
        },
    );
    let progress = Recording::default();
    let (report, ..) = env.run_watched(&progress);
    assert_eq!(report.quarantined, [quarantined]);
    assert_eq!(report.recovered.len(), 1, "only the kept job is finished");
    assert!(matches!(
        report.recovered[0].result.document,
        Document::NotPublished(NoDocument::KeptByPolicy)
    ));
    assert!(progress.events().is_empty(), "{:?}", progress.events());
}

#[test]
fn each_resumed_document_is_a_generation_ended_before_the_next_begins() {
    let env = Env::new();
    build(&env, "job-1", 1, &[TEXT_A], Phase::Scanned);
    let held = build(&env, "job-2", 2, &[TEXT_A], Phase::Scanned);
    rewrite(&held, |m| m.state = JobState::Held);
    build(&env, "job-3", 3, &[TEXT_B], Phase::Scanned);
    let progress = Recording::default();
    let (report, ..) = env.run_watched(&progress);
    assert_eq!(report.recovered.len(), 2);
    let order: Vec<String> = progress
        .events()
        .into_iter()
        .map(|event| match event {
            Event::Begin(g) => format!("begin {g}"),
            Event::Seal(g) => format!("seal {g}"),
            Event::Snapshot(s) if s.terminal.is_some() => format!("end {}", s.generation),
            Event::Snapshot(s) => format!("{}", s.generation),
        })
        .collect();
    assert_eq!(
        order,
        [
            "begin 1", "1", "1", "1", "1", "end 1", "seal 1", "begin 2", "2", "2", "2", "2",
            "end 2", "seal 2",
        ]
    );
}

#[test]
fn recovery_with_progress_off_publishes_the_same() {
    let quiet = Env::new();
    let watched = Env::new();
    for env in [&quiet, &watched] {
        build(
            env,
            "job-s",
            12,
            &[TEXT_A, BLANK, TEXT_B, BLANK],
            Phase::Scanned,
        );
    }
    let (off, ..) = quiet.run();
    let progress = Recording::default();
    let (on, ..) = watched.run_watched(&progress);
    assert!(!progress.events().is_empty());
    assert_eq!(off.recovered.len(), 1);
    assert_eq!(on.recovered.len(), 1);
    let (off, on) = (&off.recovered[0].result, &on.recovered[0].result);
    assert_eq!(
        (&off.scan, off.sides_scanned, &off.blank_dropped, &off.spool),
        (&on.scan, on.sides_scanned, &on.blank_dropped, &on.spool)
    );
    assert_eq!(quiet.out_names(), watched.out_names());
    let name = &quiet.out_names()[0];
    crate::scan::testkit::assert_same_pdf(
        &fs::read(quiet.settings.out_dir.join(name)).unwrap(),
        &fs::read(watched.settings.out_dir.join(name)).unwrap(),
    );
}
