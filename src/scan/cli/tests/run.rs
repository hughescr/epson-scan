//! The whole of `scand scan` against a scripted scanner, synthetic JPEG sides
//! and a fake recogniser: the decoder (`ImageIO`) is real, Apple Vision is
//! not (it does not run in the sandbox).
#![allow(clippy::assert_is_empty)]

use std::cell::{Cell, RefCell};
use std::ffi::OsString;
use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use chrono::{DateTime, FixedOffset, TimeZone};

use crate::esci2::testutil::{
    Fake, Handle, ScanScript, Step, assert_released, can_steps, fin_steps, lock_refused,
    open_steps, sent, stat_paper_empty,
};
use crate::esci2::token::Side;
use crate::esci2::transcript::Replay;
use crate::scan::acquire::{
    DEFAULT_IDLE_POLL_MS, JPEG_QUALITY, acquire, scan_limits_for, scan_params_with,
};
use crate::scan::cli::{Hooks, run_with};
use crate::scan::job::PageGeometry;
use crate::scan::name::NoSuggestion;
use crate::scan::outcome::{
    Document, EXIT_EMPTY_FEEDER, EXIT_FAILED, EXIT_OK, EXIT_PARTIAL, EXIT_SCAN_FAILED,
    EXIT_UNREACHABLE, EXIT_USAGE, Failure, JobResult, Link, NoDocument, ScanEnd, SpoolFate,
};
use crate::scan::scanner_name::Named;
use crate::scan::testkit::{
    BLANK, BLANK_GREY, FakeVision, PENCIL, Sees, TEXT_A, TEXT_B, pdf_page_count, pdf_page_text,
};
use crate::spool::{JobParams, MANIFEST_NAME, Manifest, Phase, Spool};
use crate::testdir::{Scratch, mode};
use crate::trigger::{Event, Feeder, ScannerAfterJob};

const HOST: &str = "192.0.2.10";
const DEFAULT_NAME: &str = "2026-12-06 Scan";

fn started() -> DateTime<FixedOffset> {
    FixedOffset::west_opt(8 * 3600)
        .unwrap()
        .with_ymd_and_hms(2026, 12, 6, 14, 30, 12)
        .unwrap()
}

struct Env {
    scratch: Scratch,
    out: PathBuf,
    spool: PathBuf,
}

impl Env {
    fn new() -> Self {
        let scratch = Scratch::new("scan-run");
        let out = scratch.path("out");
        fs::create_dir(&out).unwrap();
        let spool = scratch.path("spool");
        Self {
            scratch,
            out,
            spool,
        }
    }

    fn out_names(&self) -> Vec<String> {
        self.scratch.names_in(&self.out)
    }

    /// The job directories in the spool root (none if the root is missing).
    fn jobs(&self) -> Vec<String> {
        if self.spool.exists() {
            self.scratch.names_in(&self.spool)
        } else {
            Vec::new()
        }
    }

    fn pdf(&self, name: &str) -> Vec<u8> {
        fs::read(self.out.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }
}

struct Ran {
    code: u8,
    result: Option<JobResult>,
    stdout: String,
    stderr: String,
    handle: Option<Handle>,
    connects: Vec<(String, u16)>,
    /// What the scanner-name lookup was asked for.
    named: Vec<(String, u16)>,
    idles: usize,
}

impl Ran {
    fn result(&self) -> &JobResult {
        self.result.as_ref().expect("a job ran")
    }

    fn handle(&self) -> &Handle {
        self.handle.as_ref().expect("the scanner was connected")
    }
}

/// How the fake scanner answers a connection attempt.
enum Scanner {
    Script(Vec<Step>),
    Refuses,
}

fn args(env: &Env, extra: &[&str]) -> Vec<OsString> {
    let mut list: Vec<OsString> = vec![
        HOST.into(),
        "--out-dir".into(),
        env.out.clone().into(),
        "--spool-dir".into(),
        env.spool.clone().into(),
    ];
    list.extend(extra.iter().map(OsString::from));
    list
}

fn go_with(list: &[OsString], scanner: Scanner, vision: &FakeVision, home: Option<PathBuf>) -> Ran {
    go_named(list, scanner, vision, home, &Named::unknown())
}

/// A run in which the scanner-name lookup answers `answer`.
fn go_named(
    list: &[OsString],
    scanner: Scanner,
    vision: &FakeVision,
    home: Option<PathBuf>,
    answer: &Named,
) -> Ran {
    // The default name model is Apple's: these tests must not ask the real
    // one (or depend on whether this Mac has it). A test that installed a
    // fake Apple bridge keeps the default, which then reaches the fake.
    let mut list = list.to_vec();
    if !list.iter().any(|a| a == "--name-model")
        && crate::namegen::testkit::installed_bridge().is_none()
    {
        list.extend(["--name-model".into(), "none".into()]);
    }
    // The fixtures are pages, not the scanner's frames: placed as the
    // scanner made them unless a test asks otherwise.
    if !list.iter().any(|a| a == "--page-geometry") {
        list.extend(["--page-geometry".into(), "scanner".into()]);
    }
    let list = list.as_slice();
    let handle = RefCell::new(None);
    let connects = RefCell::new(Vec::new());
    let named = RefCell::new(Vec::new());
    let ask_name = |host: &str, port: u16| {
        named.borrow_mut().push((host.to_owned(), port));
        answer.clone()
    };
    let idles = Cell::new(0);
    let mut out = Vec::new();
    let mut err = Vec::new();
    let recognize = |images: &[Vec<u8>]| vision.recognize(images);
    let now = started;
    let mut idle = || idles.set(idles.get() + 1);
    let (code, result) = run_with(
        list,
        &mut out,
        &mut err,
        Hooks {
            connect: |host: &str, port: u16| {
                connects.borrow_mut().push((host.to_owned(), port));
                match scanner {
                    Scanner::Script(steps) => {
                        let (fake, h) = Fake::new(steps);
                        *handle.borrow_mut() = Some(h);
                        Ok(fake)
                    }
                    Scanner::Refuses => Err(io::Error::from(io::ErrorKind::ConnectionRefused)),
                }
            },
            scanner_name: &ask_name,
            recognize: &recognize,
            now: &now,
            suggester: &NoSuggestion,
            idle: &mut idle,
            home,
        },
    );
    Ran {
        code,
        result,
        stdout: String::from_utf8(out).unwrap(),
        stderr: String::from_utf8(err).unwrap(),
        handle: handle.into_inner(),
        connects: connects.into_inner(),
        named: named.into_inner(),
        idles: idles.get(),
    }
}

fn go(env: &Env, extra: &[&str], scanner: Scanner, vision: &FakeVision) -> Ran {
    go_with(&args(env, extra), scanner, vision, None)
}

/// A scripted scan of these sides, alternating front and back.
fn script(sides: &[&[u8]]) -> ScanScript {
    let mut s = ScanScript::new();
    for (i, bytes) in sides.iter().enumerate() {
        let side = if i % 2 == 0 { Side::A } else { Side::B };
        s = s.side(side, bytes, 16 * 1024);
    }
    s
}

fn complete(sides: &[&[u8]]) -> Scanner {
    Scanner::Script(script(sides).steps())
}

/// Two sides, then a jam while the third is open.
fn jam_after_two_sides() -> Vec<Step> {
    script(&[TEXT_A, BLANK])
        .reply(b"#typIMGA#pstd850d010d155", &[&TEXT_B[..5000]])
        .reply(b"#typIMGA#errADF PJ  ", &[])
        .then(fin_steps())
        .raw()
}

/// The scan request [`go`] makes by default (`--page-geometry scanner`, the
/// default quality), as a recorded transcript holds it.
fn recorded_params() -> crate::esci2::token::ParaParams {
    scan_params_with(
        300,
        PageGeometry::Scanner,
        crate::geometry::StandardSize::Letter,
        JPEG_QUALITY,
    )
}

fn published_path(ran: &Ran) -> PathBuf {
    match &ran.result().document {
        Document::Published { path, .. } => path.clone(),
        other @ Document::NotPublished(_) => {
            panic!("nothing published: {other:?}\n{}", ran.stderr)
        }
    }
}

fn read_manifest(dir: &Path) -> Manifest {
    Manifest::from_json(&fs::read_to_string(dir.join(MANIFEST_NAME)).unwrap()).unwrap()
}

// ---- success -------------------------------------------------------------------------------

#[test]
fn a_two_sheet_job_drops_the_blank_backs_and_publishes_one_pdf() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &[],
        complete(&[TEXT_A, BLANK, TEXT_B, BLANK_GREY]),
        &vision,
    );

    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    let path = env.out.join(format!("{DEFAULT_NAME}.pdf"));
    assert_eq!(
        env.out_names(),
        [format!("{DEFAULT_NAME}.pdf")],
        "no staging file left"
    );
    let result = ran.result();
    assert_eq!(
        result.document,
        Document::Published {
            path: path.clone(),
            pages: 2,
            incomplete: false,
            model_named: false,
        }
    );
    assert_eq!(result.scan, ScanEnd::Complete);
    assert_eq!(result.sides_scanned, 4);
    assert_eq!(result.blank_dropped, [2, 4]);
    assert_eq!(result.spool, SpoolFate::Removed);
    assert!(env.jobs().is_empty(), "the spool is gone: {:?}", env.jobs());
    assert_eq!(ran.stdout, format!("{}\n", path.display()));
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );

    let pdf = env.pdf(&format!("{DEFAULT_NAME}.pdf"));
    assert_eq!(pdf_page_count(&pdf), 2);
    assert!(pdf_page_text(&pdf, 1).contains("Invoice received from Caf\u{e9} Roma"));
    assert!(pdf_page_text(&pdf, 2).contains("Quarterly statement of account"));

    // Blank candidates were confirmed (2 images), then the 2 kept sides read.
    assert_eq!(vision.images_asked(), 4);
    assert!(result.is_finished());
    assert_eq!(
        result.trigger_event(ScannerAfterJob::Gone),
        Event::JobFinished(ScannerAfterJob::Present(Feeder::Empty))
    );
    assert_eq!(ran.connects, [(HOST.to_owned(), 1865)]);
    assert_released(ran.handle());
    assert!(
        ran.stderr.contains("dropped 2 blank sides: 2, 4"),
        "{}",
        ran.stderr
    );
}

#[test]
fn a_blank_that_vision_finds_text_on_is_never_dropped() {
    let env = Env::new();
    let vision = FakeVision::standard();
    vision.sees(
        BLANK,
        1275,
        2100,
        Sees::Lines(vec!["faint pencil note".to_owned()]),
    );
    let ran = go(&env, &[], complete(&[TEXT_A, BLANK]), &vision);
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    assert!(ran.result().blank_dropped.is_empty());
    let pdf = env.pdf(&format!("{DEFAULT_NAME}.pdf"));
    assert_eq!(pdf_page_count(&pdf), 2);
    assert!(pdf_page_text(&pdf, 2).contains("faint pencil note"));
}

#[test]
fn pixels_only_checking_drops_without_asking_vision_about_the_blank() {
    let env = Env::new();
    let vision = FakeVision::standard();
    vision.sees(
        BLANK,
        1275,
        2100,
        Sees::Lines(vec!["faint pencil note".to_owned()]),
    );
    let ran = go(
        &env,
        &["--blank-check", "pixels"],
        complete(&[TEXT_A, BLANK]),
        &vision,
    );
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    assert_eq!(ran.result().blank_dropped, [2]);
    assert!(!vision.was_asked_about(BLANK));
    assert_eq!(pdf_page_count(&env.pdf(&format!("{DEFAULT_NAME}.pdf"))), 1);
}

#[test]
fn a_vision_failure_on_a_blank_candidate_keeps_it_and_the_pipeline_then_fails_the_job() {
    let env = Env::new();
    let vision = FakeVision::standard();
    vision.sees(BLANK, 1275, 2100, Sees::Fails);
    let ran = go(&env, &[], complete(&[TEXT_A, BLANK]), &vision);
    // Kept (not dropped), and the run fails like `process` does on a page
    // Vision cannot read; the pages are in the spool.
    assert_eq!(ran.code, EXIT_FAILED);
    assert!(ran.result().blank_dropped.is_empty());
    assert!(matches!(
        ran.result().document,
        Document::NotPublished(NoDocument::Failed(_))
    ));
    assert!(matches!(ran.result().spool, SpoolFate::Kept(_)));
    assert!(env.out_names().is_empty());
}

#[test]
fn a_threshold_of_zero_keeps_every_side() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &["--blank-threshold", "0"],
        complete(&[TEXT_A, BLANK, TEXT_B, BLANK_GREY]),
        &vision,
    );
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    assert!(ran.result().blank_dropped.is_empty());
    assert_eq!(pdf_page_count(&env.pdf(&format!("{DEFAULT_NAME}.pdf"))), 4);
}

#[test]
fn light_pencil_marks_are_kept_even_when_vision_reads_nothing() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(&env, &[], complete(&[TEXT_A, PENCIL]), &vision);
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    assert!(ran.result().blank_dropped.is_empty());
    assert_eq!(pdf_page_count(&env.pdf(&format!("{DEFAULT_NAME}.pdf"))), 2);
}

#[test]
fn every_side_blank_publishes_nothing_and_keeps_the_spool() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(&env, &[], complete(&[BLANK, BLANK_GREY]), &vision);
    assert_eq!(ran.code, EXIT_FAILED);
    let result = ran.result();
    assert_eq!(
        result.document,
        Document::NotPublished(NoDocument::AllBlank)
    );
    assert_eq!(result.blank_dropped, [1, 2]);
    assert!(!result.is_finished());
    assert!(env.out_names().is_empty());
    let SpoolFate::Kept(dir) = &result.spool else {
        panic!("{:?}", result.spool)
    };
    assert!(
        ran.stderr.contains(&dir.display().to_string()),
        "{}",
        ran.stderr
    );
    let manifest = read_manifest(dir);
    assert!(manifest.sides.iter().all(|s| s.complete && s.blank));
}

#[test]
fn keep_spool_leaves_the_spool_after_a_successful_publish() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(&env, &["--keep-spool"], complete(&[TEXT_A, BLANK]), &vision);
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    let path = published_path(&ran);
    let SpoolFate::Kept(dir) = ran.result().spool.clone() else {
        panic!("{:?}", ran.result().spool)
    };
    assert_eq!(env.jobs().len(), 1);
    assert_eq!(dir.parent(), Some(env.spool.as_path()));
    let manifest = read_manifest(&dir);
    assert_eq!(manifest.phase, Phase::Scanned);
    assert_eq!(manifest.published.as_deref(), path.to_str());
    let blank: Vec<bool> = manifest.sides.iter().map(|s| s.blank).collect();
    assert_eq!(blank, [false, true]);
    assert_eq!(fs::read(dir.join("side-0001.jpg")).unwrap(), TEXT_A);
    assert_eq!(fs::read(dir.join("side-0002.jpg")).unwrap(), BLANK);
    assert_eq!(mode(&dir), 0o700);
    assert_eq!(mode(&dir.join(MANIFEST_NAME)), 0o600);
    assert_eq!(mode(&dir.join("side-0001.jpg")), 0o600);
}

#[test]
fn the_job_directory_is_named_by_the_start_time_and_a_taken_name_gets_a_suffix() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let first = go(&env, &["--keep-spool"], complete(&[TEXT_A]), &vision);
    let second = go(
        &env,
        &["--keep-spool", "--name", "Second"],
        complete(&[TEXT_A]),
        &vision,
    );
    let (SpoolFate::Kept(a), SpoolFate::Kept(b)) = (&first.result().spool, &second.result().spool)
    else {
        panic!("both kept");
    };
    assert_ne!(a, b);
    let names: Vec<String> = [a, b]
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert!(names[0].starts_with("20261206-143012"), "{names:?}");
    assert!(names[1].starts_with("20261206-143012"), "{names:?}");
}

// ---- naming and publishing -------------------------------------------------------------------

#[test]
fn a_name_collision_is_numbered_and_the_existing_file_is_untouched() {
    let env = Env::new();
    let taken = env.out.join(format!("{DEFAULT_NAME}.pdf"));
    fs::write(&taken, b"keep me").unwrap();
    let vision = FakeVision::standard();
    let ran = go(&env, &[], complete(&[TEXT_A]), &vision);
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    assert_eq!(fs::read(&taken).unwrap(), b"keep me");
    let numbered = env.out.join(format!("{DEFAULT_NAME}-1.pdf"));
    assert_eq!(published_path(&ran), numbered);
    assert_eq!(pdf_page_count(&fs::read(&numbered).unwrap()), 1);
    assert_eq!(env.out_names().len(), 2);

    let again = go(&env, &[], complete(&[TEXT_A]), &vision);
    assert_eq!(
        published_path(&again),
        env.out.join(format!("{DEFAULT_NAME}-2.pdf"))
    );
}

#[test]
fn name_gives_the_file_name_and_pdf_is_not_doubled() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &["--name", "Tax 2026.pdf"],
        complete(&[TEXT_A]),
        &vision,
    );
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    assert_eq!(env.out_names(), ["Tax 2026.pdf"]);
}

#[test]
fn an_illegal_name_is_a_usage_error_before_anything_is_touched() {
    let env = Env::new();
    let vision = FakeVision::standard();
    for bad in ["a/b", "12:30", ".hidden", ""] {
        let ran = go(&env, &["--name", bad], complete(&[TEXT_A]), &vision);
        assert_eq!(ran.code, EXIT_USAGE, "{bad:?}");
        assert!(ran.connects.is_empty(), "the scanner was not contacted");
        assert!(ran.stderr.contains("usage: scand scan"), "{}", ran.stderr);
    }
    assert!(env.out_names().is_empty());
    assert!(env.jobs().is_empty());
    assert_eq!(vision.calls(), 0);
}

#[test]
fn the_default_directories_come_from_home() {
    let env = Env::new();
    let home = env.scratch.path("home");
    fs::create_dir_all(home.join("Desktop")).unwrap();
    let vision = FakeVision::standard();
    let ran = go_with(
        &[HOST.into()],
        complete(&[TEXT_A]),
        &vision,
        Some(home.clone()),
    );
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    assert_eq!(
        published_path(&ran),
        home.join("Desktop").join(format!("{DEFAULT_NAME}.pdf"))
    );
    let root = home.join("Library/Application Support/scand/spool");
    assert!(root.is_dir(), "the default spool root was created");
    assert_eq!(mode(&root), 0o700);
    assert!(
        env.scratch.names_in(&root).is_empty(),
        "the job's spool is gone"
    );
}

#[test]
fn without_a_home_and_without_dirs_the_run_stops_before_the_scanner() {
    let vision = FakeVision::standard();
    let ran = go_with(&[HOST.into()], complete(&[TEXT_A]), &vision, None);
    assert_eq!(ran.code, EXIT_FAILED);
    assert!(ran.connects.is_empty());
    assert!(ran.stderr.contains("--out-dir"), "{}", ran.stderr);
}

// ---- the first checks touch no scanner ---------------------------------------------------------

#[test]
fn a_missing_or_unwritable_out_dir_stops_before_the_scanner() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let missing = env.scratch.path("nope");
    let list = args(&env, &["--out-dir", missing.to_str().unwrap()]);
    // A repeated --out-dir is a usage error; build the list by hand instead.
    let list: Vec<OsString> = list
        .into_iter()
        .enumerate()
        .filter(|(i, _)| *i != 1 && *i != 2)
        .map(|(_, a)| a)
        .collect();
    let ran = go_with(&list, complete(&[TEXT_A]), &vision, None);
    assert_eq!(ran.code, EXIT_FAILED, "{}", ran.stderr);
    assert!(ran.connects.is_empty());
    assert!(env.jobs().is_empty());

    fs::set_permissions(&env.out, fs::Permissions::from_mode(0o500)).unwrap();
    let ran = go(&env, &[], complete(&[TEXT_A]), &vision);
    assert_eq!(ran.code, EXIT_FAILED, "{}", ran.stderr);
    assert!(ran.connects.is_empty());
    assert!(env.jobs().is_empty(), "{:?}", env.jobs());
    fs::set_permissions(&env.out, fs::Permissions::from_mode(0o700)).unwrap();
}

#[test]
fn an_unusable_spool_root_stops_before_the_scanner() {
    let env = Env::new();
    fs::write(&env.spool, b"a file where the spool root should be").unwrap();
    let vision = FakeVision::standard();
    let ran = go(&env, &[], complete(&[TEXT_A]), &vision);
    assert_eq!(ran.code, EXIT_FAILED, "{}", ran.stderr);
    assert!(ran.connects.is_empty());
    assert_eq!(
        fs::read(&env.spool).unwrap(),
        b"a file where the spool root should be"
    );
}

// ---- nothing scanned -----------------------------------------------------------------------------

#[test]
fn an_empty_feeder_has_its_own_exit_code_and_scans_nothing() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &[],
        Scanner::Script([open_steps(), stat_paper_empty(), fin_steps()].concat()),
        &vision,
    );
    assert_eq!(ran.code, EXIT_EMPTY_FEEDER);
    assert!(ran.named.is_empty(), "nothing to publish, nothing asked");
    let result = ran.result();
    assert_eq!(result.scan, ScanEnd::EmptyFeeder);
    assert_eq!(result.sides_scanned, 0);
    assert!(result.is_finished());
    assert_eq!(result.spool, SpoolFate::Removed);
    assert!(env.jobs().is_empty());
    assert!(env.out_names().is_empty());
    assert_eq!(vision.calls(), 0);
    assert!(ran.stderr.contains("feeder is empty"), "{}", ran.stderr);
    assert!(ran.stdout.is_empty());
    assert_eq!(
        sent(ran.handle()),
        ["LOCK", "FS X", "STAT", "READ 12", "FIN", "UNLOCK"]
    );
    assert_released(ran.handle());
    assert_eq!(
        result.trigger_event(ScannerAfterJob::Gone),
        Event::JobFinished(ScannerAfterJob::Present(Feeder::Empty))
    );
}

#[test]
fn a_scanner_that_cannot_be_reached_is_exit_4_and_leaves_nothing() {
    let env = Env::new();
    let record = env.scratch.path("t.transcript");
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &["--record", record.to_str().unwrap()],
        Scanner::Refuses,
        &vision,
    );
    assert_eq!(ran.code, EXIT_UNREACHABLE);
    let result = ran.result();
    assert_eq!(
        result.scan,
        ScanEnd::Failed(Failure::Unreachable(io::ErrorKind::ConnectionRefused))
    );
    assert_eq!(result.scanner.link, Link::Lost);
    assert_eq!(result.after_job(), None);
    assert_eq!(
        result.trigger_event(ScannerAfterJob::Gone),
        Event::JobFailed(ScannerAfterJob::Gone)
    );
    assert!(env.jobs().is_empty());
    assert!(env.out_names().is_empty());
    assert!(!record.exists(), "the transcript exists only for a session");
    assert!(ran.stderr.contains("cannot connect"), "{}", ran.stderr);
}

#[test]
fn a_scanner_locked_by_someone_else_is_exit_4_and_gets_nothing_more() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &[],
        Scanner::Script(vec![Step::Reply(lock_refused())]),
        &vision,
    );
    assert_eq!(ran.code, EXIT_UNREACHABLE);
    assert_eq!(ran.result().scan, ScanEnd::Failed(Failure::Busy));
    assert_eq!(sent(ran.handle()), ["LOCK"]);
    assert!(env.jobs().is_empty());
}

#[test]
fn a_jam_before_the_first_side_publishes_nothing_and_leaves_no_spool() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &[],
        Scanner::Script(
            ScanScript::new()
                .reply(b"#errADF PJ  ", &[])
                .then(fin_steps())
                .raw(),
        ),
        &vision,
    );
    assert_eq!(ran.code, EXIT_SCAN_FAILED);
    assert!(matches!(
        ran.result().scan,
        ScanEnd::Failed(Failure::Device(_))
    ));
    assert_eq!(
        ran.result().document,
        Document::NotPublished(NoDocument::NothingScanned)
    );
    assert!(env.jobs().is_empty(), "no pages, nothing to keep");
    assert!(env.out_names().is_empty());
    assert!(ran.stderr.contains("paper jam"), "{}", ran.stderr);
    assert_released(ran.handle());
}

#[test]
fn keep_spool_also_keeps_a_spool_with_no_sides_so_the_manifest_can_be_read() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &["--keep-spool"],
        Scanner::Script(
            ScanScript::new()
                .reply(b"#errADF PJ  ", &[])
                .then(fin_steps())
                .raw(),
        ),
        &vision,
    );
    assert_eq!(ran.code, EXIT_SCAN_FAILED);
    let SpoolFate::Kept(dir) = &ran.result().spool else {
        panic!("{:?}", ran.result().spool)
    };
    let manifest = read_manifest(dir);
    assert_eq!(manifest.phase, Phase::Failed);
    assert_eq!(manifest.failure.as_deref(), Some("device error ADF/PJ"));
}

// ---- failures with completed sides ----------------------------------------------------------------

#[test]
fn a_jam_mid_job_publishes_an_incomplete_pdf_of_the_sides_so_far() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(&env, &[], Scanner::Script(jam_after_two_sides()), &vision);

    assert_eq!(ran.code, EXIT_PARTIAL, "{}", ran.stderr);
    let name = format!("{DEFAULT_NAME} (incomplete).pdf");
    assert_eq!(env.out_names(), std::slice::from_ref(&name));
    let result = ran.result();
    assert_eq!(
        result.document,
        Document::Published {
            path: env.out.join(&name),
            pages: 1,
            incomplete: true,
            model_named: false,
        }
    );
    assert!(matches!(result.scan, ScanEnd::Failed(Failure::Device(_))));
    assert_eq!(result.sides_scanned, 2, "the half side is not counted");
    assert_eq!(result.blank_dropped, [2]);
    assert!(!result.is_finished());
    assert_eq!(
        result.spool,
        SpoolFate::Removed,
        "published, so the spool goes"
    );
    assert!(env.jobs().is_empty());
    let pdf = env.pdf(&name);
    assert_eq!(pdf_page_count(&pdf), 1);
    assert!(pdf_page_text(&pdf, 1).contains("Total amount due"));
    assert_eq!(ran.stdout, format!("{}\n", env.out.join(&name).display()));
    // The scanner state the trigger needs: reachable, feeder unknown after a
    // jam, so the caller's own poll decides.
    assert_eq!(result.after_job(), None);
    assert_eq!(
        result.trigger_event(ScannerAfterJob::Present(Feeder::Loaded)),
        Event::JobFailed(ScannerAfterJob::Present(Feeder::Loaded))
    );
    assert!(ran.stderr.contains("incomplete"), "{}", ran.stderr);
    assert_released(ran.handle());
}

#[test]
fn an_incomplete_name_applies_to_a_given_name_too() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &["--name", "Tax 2026"],
        Scanner::Script(jam_after_two_sides()),
        &vision,
    );
    assert_eq!(ran.code, EXIT_PARTIAL, "{}", ran.stderr);
    assert_eq!(env.out_names(), ["Tax 2026 (incomplete).pdf"]);
}

#[test]
fn on_failure_keep_spool_publishes_nothing_and_keeps_everything_for_a_resume() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &["--on-failure", "keep-spool"],
        Scanner::Script(jam_after_two_sides()),
        &vision,
    );
    assert_eq!(ran.code, EXIT_SCAN_FAILED, "{}", ran.stderr);
    assert!(env.out_names().is_empty());
    assert_eq!(vision.calls(), 0, "nothing was processed");
    let result = ran.result();
    assert_eq!(
        result.document,
        Document::NotPublished(NoDocument::KeptByPolicy)
    );
    let SpoolFate::Kept(dir) = &result.spool else {
        panic!("{:?}", result.spool)
    };
    assert!(
        ran.stderr.contains(&dir.display().to_string()),
        "{}",
        ran.stderr
    );
    let names = env.scratch.names_in(dir);
    assert_eq!(names, [MANIFEST_NAME, "side-0001.jpg", "side-0002.jpg"]);
    let manifest = read_manifest(dir);
    assert_eq!(manifest.phase, Phase::Failed);
    assert_eq!(manifest.failure.as_deref(), Some("device error ADF/PJ"));
    assert_eq!(manifest.sides.len(), 3);
    assert!(manifest.sides[0].complete && manifest.sides[1].complete);
    assert!(!manifest.sides[2].complete);
    assert_eq!(fs::read(dir.join("side-0001.jpg")).unwrap(), TEXT_A);
    assert_released(ran.handle());
}

/// A way a scan can end: its name, the script, and what the failure must be.
type Ending = (&'static str, Vec<Step>, fn(&Failure) -> bool);

/// Each way a scan can end after two good sides, as a script tail.
fn endings() -> Vec<Ending> {
    let base = || script(&[TEXT_A, BLANK]);
    vec![
        (
            "device error",
            base().reply(b"#errADF PJ  ", &[]).then(fin_steps()).raw(),
            |f| matches!(f, Failure::Device(_)),
        ),
        (
            "cancel",
            base()
                .reply(b"#atnCAN ", &[])
                .then(can_steps())
                .then(fin_steps())
                .raw(),
            |f| *f == Failure::Cancelled,
        ),
        (
            "stall",
            // More empty polls in a row than the limit at the default idle
            // wait allows.
            (0..=scan_limits_for(std::time::Duration::from_millis(DEFAULT_IDLE_POLL_MS))
                .max_idle_polls)
                .fold(base(), |s, _| s.reply(b"", &[]))
                .then(fin_steps())
                .raw(),
            |f| *f == Failure::Stalled,
        ),
        (
            "connection dropped",
            base()
                .reply(b"#typIMGA#pstd850d010d155", &[b"\xFF\xD8"])
                .then(vec![Step::ReplyThenEof(Vec::new())])
                .raw(),
            |f| matches!(f, Failure::ConnectionLost(_)),
        ),
        ("scanner silent", base().raw(), |f| {
            matches!(f, Failure::ConnectionLost(io::ErrorKind::TimedOut))
        }),
    ]
}

#[test]
fn every_early_end_with_sides_publishes_an_incomplete_document_and_releases_the_scanner() {
    for (name, steps, expect) in endings() {
        let env = Env::new();
        let vision = FakeVision::standard();
        let ran = go(&env, &[], Scanner::Script(steps), &vision);
        let result = ran.result();
        let ScanEnd::Failed(failure) = &result.scan else {
            panic!("{name}: {:?}\n{}", result.scan, ran.stderr);
        };
        assert!(expect(failure), "{name}: {failure:?}");
        assert_eq!(ran.code, EXIT_PARTIAL, "{name}: {}", ran.stderr);
        assert_eq!(
            env.out_names(),
            [format!("{DEFAULT_NAME} (incomplete).pdf")],
            "{name}"
        );
        assert_eq!(result.sides_scanned, 2, "{name}");
        assert_released(ran.handle());
    }
}

#[test]
fn a_lost_connection_reports_the_link_lost_and_the_feeder_unknown() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(&env, &[], Scanner::Script(script(&[TEXT_A]).raw()), &vision);
    let result = ran.result();
    assert_eq!(result.scanner.link, Link::Lost);
    assert_eq!(result.scanner.feeder, None);
    assert_eq!(result.after_job(), None);
    assert_eq!(
        result.trigger_event(ScannerAfterJob::Gone),
        Event::JobFailed(ScannerAfterJob::Gone)
    );
}

// ---- options reaching the scan -----------------------------------------------------------------------

#[test]
fn port_and_dpi_reach_the_scanner() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &["--port", "1999", "--dpi", "600"],
        complete(&[TEXT_A]),
        &vision,
    );
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    assert_eq!(ran.connects, [(HOST.to_owned(), 1999)]);
    let para = ran
        .handle()
        .requests()
        .iter()
        .filter(|(_, p)| p.len() > 8)
        .map(|(_, p)| p[8..].to_vec())
        .find(|body| body.starts_with(b"#ADF"))
        .expect("PARA payload");
    let text = String::from_utf8(para).unwrap();
    assert!(text.contains("#RSMd600#RSSd600"), "{text}");
    assert!(text.contains("#FMTJPG #JPGd050"), "{text}");
    assert!(text.starts_with("#ADFDPLXSKEWCRP #COLC024"), "{text}");
    // The pipeline got the same resolution: 900 px at 600 dpi is 108 pt.
    let pdf = env.pdf(&format!("{DEFAULT_NAME}.pdf"));
    let doc = lopdf::Document::load_mem(&pdf).unwrap();
    let page = doc.get_pages()[&1];
    let media = doc
        .get_object(page)
        .unwrap()
        .as_dict()
        .unwrap()
        .get(b"MediaBox")
        .unwrap();
    let boxed: Vec<f64> = media
        .as_array()
        .unwrap()
        .iter()
        .map(|o| f64::from(o.as_float().unwrap()))
        .collect();
    assert!((boxed[2] - 108.0).abs() < 0.01, "{boxed:?}");
}

#[test]
fn the_page_geometry_and_paper_size_reach_the_para_request_and_the_manifest() {
    for (flags, head, tail, recorded) in [
        (
            &["--page-geometry", "scanner"][..],
            "#ADFDPLXSKEWCRP #COLC024",
            "i0002550i0004200",
            PageGeometry::Scanner,
        ),
        (
            &["--page-geometry", "none", "--paper-size", "legal"],
            "#ADFDPLX#COLC024",
            "i0002550i0004200",
            PageGeometry::None,
        ),
        (
            &["--page-geometry", "mac", "--paper-size", "a4"],
            "#ADFDPLX#COLC024",
            "i0002550i0003508",
            PageGeometry::Mac,
        ),
    ] {
        let env = Env::new();
        let vision = FakeVision::standard();
        let mut extra = flags.to_vec();
        extra.push("--keep-spool");
        let ran = go(&env, &extra, complete(&[TEXT_A]), &vision);
        assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
        let para = ran
            .handle()
            .requests()
            .iter()
            .filter(|(_, p)| p.len() > 8)
            .map(|(_, p)| p[8..].to_vec())
            .find(|body| body.starts_with(b"#ADF"))
            .expect("PARA payload");
        let text = String::from_utf8(para).unwrap();
        assert!(text.starts_with(head), "{text}");
        assert!(text.ends_with(tail), "{text}");
        let dir = fs::read_dir(&env.spool)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        assert_eq!(read_manifest(&dir).params.page_geometry, recorded);
    }
}

#[test]
fn the_scanner_jpeg_quality_reaches_the_para_request() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &["--scanner-jpeg-quality", "80"],
        complete(&[TEXT_A]),
        &vision,
    );
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    let para = ran
        .handle()
        .requests()
        .iter()
        .filter(|(_, p)| p.len() > 8)
        .map(|(_, p)| p[8..].to_vec())
        .find(|body| body.starts_with(b"#ADF"))
        .expect("PARA payload");
    let text = String::from_utf8(para).unwrap();
    assert!(text.contains("#FMTJPG #JPGd080#RSMd300"), "{text}");
}

#[test]
fn the_diagnostic_request_flags_reach_the_para_request() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &[
            "--scanner-adf-flag",
            "PEDT",
            "--scanner-para-extra",
            "#PAGd000#LAMOFF ",
        ],
        complete(&[TEXT_A]),
        &vision,
    );
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    let para = ran
        .handle()
        .requests()
        .iter()
        .filter(|(_, p)| p.len() > 8)
        .map(|(_, p)| p[8..].to_vec())
        .find(|body| body.starts_with(b"#ADF"))
        .expect("PARA payload");
    let text = String::from_utf8(para).unwrap();
    assert!(text.starts_with("#ADFDPLXSKEWCRP PEDT#COLC024"), "{text}");
    assert!(
        text.ends_with("#ACQi0000000i0000000i0002550i0004200#PAGd000#LAMOFF "),
        "{text}"
    );
}

#[test]
fn a_dpi_the_feeder_lacks_is_a_usage_error() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(&env, &["--dpi", "150"], complete(&[TEXT_A]), &vision);
    assert_eq!(ran.code, EXIT_USAGE);
    assert!(ran.connects.is_empty());
}

#[test]
fn idle_polls_use_the_idle_hook() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let steps = ScanScript::new()
        .reply(b"", &[])
        .reply(b"", &[])
        .side(Side::A, TEXT_A, 16 * 1024)
        .steps();
    let ran = go(&env, &[], Scanner::Script(steps), &vision);
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    assert_eq!(ran.idles, 2);
}

// ---- the scanner's name ---------------------------------------------------------------------------------

/// The published file's `kMDItemWhereFroms` attribute, if it has one.
fn where_from(path: &Path) -> Option<Vec<u8>> {
    let mut buf = vec![0_u8; 1024];
    rustix::fs::getxattr(path, crate::filemeta::WHERE_FROMS, &mut buf)
        .ok()
        .map(|n| {
            buf.truncate(n);
            buf
        })
}

#[test]
fn the_scanner_is_named_after_the_scan_and_the_scan_session_sends_no_info() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go_named(
        &args(&env, &[]),
        complete(&[TEXT_A, BLANK]),
        &vision,
        None,
        &Named::known("EPSON ES-C320W"),
    );
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    // Asked once, for the host and port the scan used.
    assert_eq!(ran.named, [(HOST.to_owned(), 1865)]);
    assert_eq!(ran.connects, [(HOST.to_owned(), 1865)]);
    // The scripted scanner saw exactly one session, and no INFO in it.
    let wire = sent(ran.handle());
    assert_eq!(&wire[..3], ["LOCK", "FS X", "STAT"]);
    assert!(!wire.iter().any(|c| c == "INFO"), "{wire:?}");
    assert!(
        !ran.handle().written().windows(4).any(|w| w == b"INFO"),
        "the scan session sent INFO"
    );
    assert_released(ran.handle());
    assert_eq!(
        where_from(&published_path(&ran)),
        Some(crate::filemeta::where_froms_plist("EPSON ES-C320W"))
    );
    assert!(!ran.stderr.contains("Where from"), "{}", ran.stderr);
}

#[test]
fn a_lookup_that_fails_leaves_the_attribute_out_and_the_job_unchanged() {
    let vision = FakeVision::standard();
    let named_env = Env::new();
    let good = go_named(
        &args(&named_env, &[]),
        complete(&[TEXT_A, BLANK]),
        &vision,
        None,
        &Named::known("EPSON ES-C320W"),
    );
    let env = Env::new();
    let why = "no connection (timed out)";
    let bad = go_named(
        &args(&env, &[]),
        complete(&[TEXT_A, BLANK]),
        &vision,
        None,
        &Named {
            label: None,
            failure: Some(why.to_owned()),
        },
    );
    assert_eq!(bad.code, EXIT_OK, "{}", bad.stderr);
    assert_eq!(bad.code, good.code);
    let (g, b) = (good.result(), bad.result());
    assert_eq!(b.scan, g.scan);
    assert_eq!(b.scanner, g.scanner);
    assert_eq!(b.sides_scanned, g.sides_scanned);
    assert_eq!(b.blank_dropped, g.blank_dropped);
    assert_eq!(b.spool, g.spool);
    assert_eq!(b.warnings, g.warnings);
    assert_eq!(b.is_finished(), g.is_finished());
    assert_eq!(env.out_names(), named_env.out_names());
    assert_eq!(
        where_from(&published_path(&bad)),
        None,
        "no attribute without a name"
    );
    // Said once, with no path and nothing of a reply.
    let lines: Vec<&str> = bad
        .stderr
        .lines()
        .filter(|l| l.contains("Where from"))
        .collect();
    assert_eq!(lines.len(), 1, "{}", bad.stderr);
    assert!(lines[0].contains(why), "{}", lines[0]);
    assert!(!lines[0].contains('/'), "{}", lines[0]);
    assert!(b.warnings.is_empty(), "{:?}", b.warnings);
}

#[test]
fn nothing_to_publish_asks_the_scanner_nothing() {
    let vision = FakeVision::standard();
    // No connection at all.
    let env = Env::new();
    let ran = go(&env, &[], Scanner::Refuses, &vision);
    assert_eq!(ran.code, EXIT_UNREACHABLE);
    assert!(ran.named.is_empty(), "{:?}", ran.named);
    // A jam before the first page.
    let env = Env::new();
    let ran = go(
        &env,
        &[],
        Scanner::Script(
            ScanScript::new()
                .reply(b"#errADF PJ  ", &[])
                .then(fin_steps())
                .raw(),
        ),
        &vision,
    );
    assert_eq!(ran.code, EXIT_SCAN_FAILED);
    assert!(ran.named.is_empty(), "{:?}", ran.named);
    // A jam after a page with --on-failure keep-spool: nothing is published.
    let env = Env::new();
    let ran = go(
        &env,
        &["--on-failure", "keep-spool"],
        Scanner::Script(
            ScanScript::new()
                .side(Side::A, TEXT_A, 16 * 1024)
                .reply(b"#typIMGB#errADF PJ  ", &[])
                .then(fin_steps())
                .raw(),
        ),
        &vision,
    );
    assert!(env.out_names().is_empty());
    assert!(ran.named.is_empty(), "{:?}", ran.named);
    // The same jam with the default policy publishes the page: asked.
    let env = Env::new();
    let ran = go(
        &env,
        &[],
        Scanner::Script(
            ScanScript::new()
                .side(Side::A, TEXT_A, 16 * 1024)
                .reply(b"#typIMGB#errADF PJ  ", &[])
                .then(fin_steps())
                .raw(),
        ),
        &vision,
    );
    assert_eq!(ran.code, EXIT_PARTIAL);
    assert_eq!(ran.named.len(), 1);
}

// ---- --record ---------------------------------------------------------------------------------------------

#[test]
fn the_lookup_is_not_part_of_the_transcript() {
    let env = Env::new();
    let record = env.scratch.path("t.transcript");
    let vision = FakeVision::standard();
    let list = args(&env, &["--record", record.to_str().unwrap()]);
    let ran = go_named(
        &list,
        complete(&[TEXT_A]),
        &vision,
        None,
        &Named::known("EPSON ES-C320W"),
    );
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    assert_eq!(ran.named.len(), 1);
    // The transcript replays through the scan code and every recorded byte
    // is consumed: it holds the scan session and nothing else.
    let text = fs::read_to_string(&record).unwrap();
    let scratch = Scratch::new("scan-replay-named");
    let mut spool = Spool::create(
        &scratch.path("spool"),
        "replayed",
        started(),
        JobParams::from_para(&recorded_params()),
        crate::spool::test_info(&scratch.path("out")),
        crate::spool::test_limits(),
    )
    .unwrap();
    let mut replay = Replay::parse(&text).unwrap();
    let done = acquire(
        &mut replay,
        &mut spool,
        &recorded_params(),
        crate::esci2::session::ScanLimits::default(),
        || {},
    );
    assert_eq!(done.end, ScanEnd::Complete);
    replay.finish().expect("every recorded byte was consumed");
}

#[test]
fn record_writes_an_owner_only_transcript_that_replays_the_session() {
    let env = Env::new();
    let record = env.scratch.path("t.transcript");
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &["--record", record.to_str().unwrap()],
        complete(&[TEXT_A, BLANK]),
        &vision,
    );
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    assert_eq!(mode(&record), 0o600);
    let text = fs::read_to_string(&record).unwrap();
    assert!(
        text.starts_with("# scand scan transcript"),
        "{}",
        &text[..60]
    );
    assert!(text.lines().any(|l| l.starts_with("< ")));
    assert!(text.lines().any(|l| l.starts_with("> ")));
    assert!(
        ran.stderr.contains("images"),
        "the page images are in it: {}",
        ran.stderr
    );

    // Replaying the recorded session through the scan code reproduces it.
    let scratch = Scratch::new("scan-replay");
    let mut spool = Spool::create(
        &scratch.path("spool"),
        "replayed",
        started(),
        JobParams::from_para(&recorded_params()),
        crate::spool::test_info(&scratch.path("out")),
        crate::spool::test_limits(),
    )
    .unwrap();
    let mut replay = Replay::parse(&text).unwrap();
    let done = acquire(
        &mut replay,
        &mut spool,
        &recorded_params(),
        crate::esci2::session::ScanLimits::default(),
        || {},
    );
    assert_eq!(done.end, ScanEnd::Complete);
    replay.finish().expect("every recorded byte was consumed");
    let sides: Vec<Vec<u8>> = spool
        .completed()
        .map(|s| spool.read_side(s).unwrap())
        .collect();
    assert_eq!(sides, [TEXT_A, BLANK]);
}

#[test]
fn an_existing_record_file_is_never_overwritten_and_stops_the_run_before_the_scanner() {
    let env = Env::new();
    let record = env.scratch.path("t.transcript");
    fs::write(&record, b"precious").unwrap();
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &["--record", record.to_str().unwrap()],
        complete(&[TEXT_A]),
        &vision,
    );
    assert_eq!(ran.code, EXIT_FAILED);
    assert!(ran.connects.is_empty());
    assert_eq!(fs::read(&record).unwrap(), b"precious");
    assert!(env.jobs().is_empty());
}

#[test]
fn a_record_that_is_a_symlink_or_in_a_missing_directory_stops_the_run_before_the_scanner() {
    let env = Env::new();
    let vision = FakeVision::standard();
    let target = env.scratch.path("target");
    fs::write(&target, b"precious").unwrap();
    let link = env.scratch.path("link.transcript");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    for path in [link, env.scratch.path("nodir").join("t.transcript")] {
        let ran = go(
            &env,
            &["--record", path.to_str().unwrap()],
            complete(&[TEXT_A]),
            &vision,
        );
        assert_eq!(ran.code, EXIT_FAILED, "{}", ran.stderr);
        assert!(ran.connects.is_empty());
        assert!(env.jobs().is_empty());
    }
    assert_eq!(fs::read(&target).unwrap(), b"precious", "never followed");
}

// ---- privacy ---------------------------------------------------------------------------------------------------

#[test]
fn the_default_output_holds_no_document_text() {
    const SECRET: &str = "ZEBRAFISHQ";
    let env = Env::new();
    let vision = FakeVision::new();
    vision.sees(
        TEXT_A,
        900,
        360,
        Sees::Lines(vec![
            format!("Dear {SECRET} customer"),
            "your balance is due today".to_owned(),
        ]),
    );
    let ran = go(&env, &["--keep-spool"], complete(&[TEXT_A, BLANK]), &vision);
    assert_eq!(ran.code, EXIT_OK, "{}", ran.stderr);
    let SpoolFate::Kept(dir) = ran.result().spool.clone() else {
        panic!("kept")
    };
    let manifest = fs::read_to_string(dir.join(MANIFEST_NAME)).unwrap();
    let everything = [
        ran.stderr.as_str(),
        ran.stdout.as_str(),
        manifest.as_str(),
        &format!("{:?}", ran.result()),
    ]
    .join("\n");
    for word in [SECRET, "Dear", "customer", "balance", "today"] {
        assert!(!everything.contains(word), "{word} leaked:\n{everything}");
    }
    // What it does hold: counts, indices, timings, paths.
    assert!(ran.stderr.contains("2 sides"), "{}", ran.stderr);
}

#[test]
fn a_failed_run_prints_no_document_text_either() {
    const SECRET: &str = "ZEBRAFISHQ";
    let env = Env::new();
    let vision = FakeVision::new();
    vision.sees(
        TEXT_A,
        900,
        360,
        Sees::Lines(vec![format!("Dear {SECRET}")]),
    );
    vision.sees(BLANK, 1275, 2100, Sees::Fails);
    let ran = go(&env, &[], complete(&[TEXT_A, BLANK]), &vision);
    assert_eq!(ran.code, EXIT_FAILED);
    assert!(!ran.stderr.contains(SECRET), "{}", ran.stderr);
    assert!(!ran.stderr.contains("Dear"), "{}", ran.stderr);
}

#[test]
fn the_name_suggestion_extension_point_gets_the_first_page_text_and_nothing_prints_it() {
    // Through `job::finish` directly: see the job tests. Here, the default
    // suggester gives the default name even though text exists.
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(&env, &[], complete(&[TEXT_A]), &vision);
    assert_eq!(env.out_names(), [format!("{DEFAULT_NAME}.pdf")]);
    assert!(!ran.stderr.contains("Roma"));
}

// ---- the default name model, through the command line --------------------------------------------------------

#[test]
fn without_a_name_model_flag_the_apple_model_names_the_document() {
    use crate::namegen::testkit::{FakeBridge, install_bridge};
    let bridge = FakeBridge::titling("Statement from Acme Bank");
    let _installed = install_bridge(&bridge);
    let env = Env::new();
    let vision = FakeVision::standard();
    // No --name-model at all: the default wiring.
    let ran = go(&env, &[], complete(&[TEXT_A]), &vision);
    assert_eq!(ran.code, 0, "{}", ran.stderr);
    assert_eq!(bridge.calls(), 1);
    assert_eq!(env.out_names(), ["2026-12-06 Statement from Acme Bank.pdf"]);
    assert!(ran.stderr.contains("name: model"), "{}", ran.stderr);
    assert!(!ran.stderr.contains("Acme"), "{}", ran.stderr);
}

#[test]
fn name_model_none_asks_nothing() {
    use crate::namegen::testkit::{FakeBridge, install_bridge};
    let bridge = FakeBridge::titling("Statement from Acme Bank");
    let _installed = install_bridge(&bridge);
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(
        &env,
        &["--name-model", "none"],
        complete(&[TEXT_A]),
        &vision,
    );
    assert_eq!(ran.code, 0, "{}", ran.stderr);
    assert_eq!(bridge.calls(), 0);
    assert_eq!(env.out_names(), [format!("{DEFAULT_NAME}.pdf")]);
    assert!(!ran.stderr.contains("name:"), "{}", ran.stderr);
}

#[test]
fn an_unavailable_default_model_still_publishes_under_the_default_name() {
    use crate::namegen::apple::Unavailable;
    use crate::namegen::testkit::{FakeBridge, install_bridge};
    let bridge = FakeBridge::unavailable(&Unavailable::AppleIntelligenceNotEnabled);
    let _installed = install_bridge(&bridge);
    let env = Env::new();
    let vision = FakeVision::standard();
    let ran = go(&env, &[], complete(&[TEXT_A]), &vision);
    assert_eq!(ran.code, 0, "{}", ran.stderr);
    assert_eq!(bridge.calls(), 1);
    assert_eq!(env.out_names(), [format!("{DEFAULT_NAME}.pdf")]);
    assert!(
        ran.stderr
            .contains("name: default (model unavailable: Apple Intelligence is turned off"),
        "{}",
        ran.stderr
    );
}
