//! `finish`: what becomes of the sides of a scan. The spool is built by hand
//! through its sink; the blank decoder (`ImageIO`) is real, Vision is a fake.
#![allow(clippy::assert_is_empty)]

use std::cell::RefCell;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use chrono::{DateTime, FixedOffset, TimeZone};

use super::{BlankCheck, OnFailure, Settings, finish};
use crate::esci2::session::ScanSink;
use crate::esci2::token::{DeviceError, ImageFormat, PageEnd, PageStart, ParaParams, Side};
use crate::scan::acquire::Acquired;
use crate::scan::name::{NameSuggester, NoSuggestion};
use crate::scan::outcome::{
    Document, Failure, JobResult, Link, NoDocument, ScanEnd, ScannerStatus, SpoolFate,
};
use crate::scan::testkit::{
    BLANK, BLANK_GREY, FakeReader, FakeVision, PENCIL, Sees, TEXT_A, TEXT_B, pdf_page_count,
    pdf_page_text,
};
use crate::spool::{JobParams, MANIFEST_NAME, Manifest, Phase, Spool};
use crate::testdir::Scratch;
use crate::trigger::Feeder;

const STEM: &str = "Scan 2026-12-06 14.30.12";

fn started() -> DateTime<FixedOffset> {
    FixedOffset::west_opt(8 * 3600)
        .unwrap()
        .with_ymd_and_hms(2026, 12, 6, 14, 30, 12)
        .unwrap()
}

fn jam() -> Failure {
    Failure::Device(DeviceError {
        part: *b"ADF ",
        reason: *b"PJ  ",
    })
}

/// A job directory holding these completed sides (front, back, front, ...),
/// and, if `torn`, one more side that was cut off. The manifest says what the
/// scan's end would have made it say.
fn spool_with(scratch: &Scratch, sides: &[&[u8]], torn: bool) -> Spool {
    let mut spool = Spool::create(
        &scratch.path("spool"),
        "job-1",
        started(),
        JobParams::from_para(&ParaParams::us_legal(
            300,
            ImageFormat::Jpeg { quality: 95 },
        )),
        crate::spool::test_info(&scratch.path("out")),
        crate::spool::test_limits(),
    )
    .expect("create");
    let start = PageStart {
        width: 850,
        padding: 10,
        height_estimate: 1550,
    };
    let end = PageEnd {
        width: 850,
        height: 1550,
    };
    for (i, bytes) in sides.iter().enumerate() {
        let side = if i % 2 == 0 { Side::A } else { Side::B };
        spool.side_started(side, start).unwrap();
        spool.data(side, bytes).unwrap();
        spool.side_ended(side, end).unwrap();
    }
    if torn {
        let side = if sides.len().is_multiple_of(2) {
            Side::A
        } else {
            Side::B
        };
        spool.side_started(side, start).unwrap();
        spool.data(side, &TEXT_B[..2000]).unwrap();
        spool.abort_open_sides();
    }
    let phase = if torn { Phase::Failed } else { Phase::Scanned };
    spool
        .set_phase(phase, torn.then(|| "device error ADF/PJ".to_owned()))
        .unwrap();
    spool
}

/// Always suggests the same name.
struct Fixed;

impl NameSuggester for Fixed {
    fn suggest(&self, _: &str) -> Option<String> {
        Some("Electric bill".to_owned())
    }
}

fn up() -> ScannerStatus {
    ScannerStatus {
        link: Link::Up,
        feeder: Some(Feeder::Empty),
    }
}

fn complete() -> Acquired {
    Acquired {
        end: ScanEnd::Complete,
        scanner: up(),
        warnings: Vec::new(),
    }
}

fn failed(failure: Failure) -> Acquired {
    Acquired {
        end: ScanEnd::Failed(failure),
        scanner: ScannerStatus {
            link: Link::Up,
            feeder: None,
        },
        warnings: Vec::new(),
    }
}

fn settings(out_dir: &Path) -> Settings<'_> {
    Settings {
        out_dir,
        name: None,
        keep_spool: false,
        on_failure: OnFailure::PublishPartial,
        blank_threshold: crate::blank::MAX_DARK_FRACTION,
        blank_check: BlankCheck::Ocr,
        dpi: 300.0,
        workers: 2,
        readers: &[],
        tiebreaks: &[],
        tiebreak_context: crate::tiebreak::Context::default(),
        strict: false,
        show_text: false,
        stop: None,
    }
}

struct Ran {
    result: JobResult,
    stderr: String,
}

fn run(spool: Spool, acquired: Acquired, settings: &Settings<'_>, vision: &FakeVision) -> Ran {
    run_named(spool, acquired, settings, vision, &NoSuggestion)
}

fn run_named(
    spool: Spool,
    acquired: Acquired,
    settings: &Settings<'_>,
    vision: &FakeVision,
    suggester: &dyn NameSuggester,
) -> Ran {
    let mut err = Vec::new();
    let recognize = |images: &[Vec<u8>]| vision.recognize(images);
    let result = finish(
        spool,
        acquired,
        settings,
        &recognize,
        suggester,
        started(),
        &mut err,
    );
    Ran {
        result,
        stderr: String::from_utf8(err).unwrap(),
    }
}

fn manifest_in(dir: &Path) -> Manifest {
    Manifest::from_json(&fs::read_to_string(dir.join(MANIFEST_NAME)).unwrap()).unwrap()
}

struct Dirs {
    scratch: Scratch,
    out: PathBuf,
}

fn dirs() -> Dirs {
    let scratch = Scratch::new("job");
    let out = scratch.path("out");
    fs::create_dir(&out).unwrap();
    Dirs { scratch, out }
}

impl Dirs {
    fn out_names(&self) -> Vec<String> {
        self.scratch.names_in(&self.out)
    }

    fn jobs(&self) -> Vec<String> {
        let root = self.scratch.path("spool");
        if root.exists() {
            self.scratch.names_in(&root)
        } else {
            Vec::new()
        }
    }
}

// ---- the checks before any decode (item 2) ------------------------------------------------------------

#[test]
fn a_side_whose_frame_is_over_the_pixel_limits_fails_the_job_before_any_decode_or_vision() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B], false);
    let dir = spool.dir().to_path_buf();
    // The second side's file now claims 50,000 by 50,000 pixels (the same
    // length, so the record still matches it).
    let huge = crate::testdir::frame_jpeg(50_000, 50_000, TEXT_B.len() - 23);
    assert_eq!(huge.len(), TEXT_B.len());
    fs::write(dir.join("side-0002.jpg"), &huge).unwrap();
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    assert!(
        matches!(
            ran.result.document,
            Document::NotPublished(NoDocument::Failed(_))
        ),
        "{:?}",
        ran.result.document
    );
    assert_eq!(vision.calls(), 0, "Vision was never asked");
    assert!(d.out_names().is_empty());
    assert!(dir.join("side-0001.jpg").exists(), "the sides are kept");
    assert!(ran.stderr.contains("side 2"), "{}", ran.stderr);
}

#[test]
fn sides_over_the_job_limit_fail_cleanly_and_keep_the_spool() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B], false);
    let dir = spool.dir().to_path_buf();
    let job_bytes = u64::try_from(TEXT_A.len()).unwrap();
    // The same job, reopened with a job limit below its two sides' total.
    drop(spool);
    let spool = Spool::open(
        &dir,
        crate::spool::SpoolLimits {
            job_bytes,
            ..crate::spool::test_limits()
        },
    )
    .unwrap();
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    assert!(matches!(
        ran.result.document,
        Document::NotPublished(NoDocument::Failed(_))
    ));
    assert_eq!(vision.calls(), 0);
    assert!(ran.stderr.contains("job limit"), "{}", ran.stderr);
    assert!(dir.join("side-0002.jpg").exists());
}

// ---- the good path ---------------------------------------------------------------------------------

#[test]
fn kept_sides_become_a_pdf_in_scan_order_and_the_spool_goes() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B], false);
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    let path = d.out.join(format!("{STEM}.pdf"));
    assert_eq!(
        ran.result.document,
        Document::Published {
            path: path.clone(),
            pages: 2,
            incomplete: false
        }
    );
    assert_eq!(ran.result.scan, ScanEnd::Complete);
    assert_eq!(ran.result.sides_scanned, 2);
    assert!(ran.result.blank_dropped.is_empty());
    assert_eq!(ran.result.spool, SpoolFate::Removed);
    assert_eq!(ran.result.job_id, "job-1");
    assert_eq!(ran.result.scanner, up());
    assert!(d.jobs().is_empty());
    let pdf = fs::read(&path).unwrap();
    assert_eq!(pdf_page_count(&pdf), 2);
    assert!(pdf_page_text(&pdf, 1).contains("Invoice received"));
    assert!(pdf_page_text(&pdf, 2).contains("Quarterly statement"));
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert!(ran.stderr.contains("scanned 2 sides"), "{}", ran.stderr);
    assert!(
        ran.stderr.contains(&path.display().to_string()),
        "{}",
        ran.stderr
    );
}

#[test]
fn blank_sides_are_confirmed_by_vision_and_dropped_with_their_indices_reported() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A, BLANK, TEXT_B, BLANK_GREY], false);
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    assert_eq!(ran.result.blank_dropped, [2, 4]);
    assert_eq!(ran.result.sides_scanned, 4);
    let Document::Published { pages, .. } = ran.result.document else {
        panic!("{:?}", ran.result.document)
    };
    assert_eq!(pages, 2);
    // Two candidate confirmations and two pages: the text sides are never
    // sent to the confirmation, the blank ones are never sent to the pipeline.
    assert_eq!(vision.images_asked(), 4);
    assert!(
        ran.stderr.contains("dropped 2 blank sides: 2, 4"),
        "{}",
        ran.stderr
    );
}

#[test]
fn a_single_dropped_side_reads_in_the_singular() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A, BLANK], false);
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    assert!(
        ran.stderr.contains("dropped 1 blank side: 2"),
        "{}",
        ran.stderr
    );
}

#[test]
fn text_found_on_a_blank_candidate_keeps_it() {
    let d = dirs();
    let vision = FakeVision::standard();
    vision.sees(
        BLANK,
        1275,
        2100,
        Sees::Lines(vec!["a faint note".to_owned()]),
    );
    let spool = spool_with(&d.scratch, &[TEXT_A, BLANK], false);
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    assert!(ran.result.blank_dropped.is_empty());
    let Document::Published { path, pages, .. } = ran.result.document else {
        panic!()
    };
    assert_eq!(pages, 2);
    assert!(pdf_page_text(&fs::read(path).unwrap(), 2).contains("faint note"));
}

#[test]
fn pixel_only_checking_never_calls_vision_for_a_candidate() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A, BLANK], false);
    let mut s = settings(&d.out);
    s.blank_check = BlankCheck::Pixels;
    let ran = run(spool, complete(), &s, &vision);
    assert_eq!(ran.result.blank_dropped, [2]);
    assert!(!vision.was_asked_about(BLANK));
    assert_eq!(vision.images_asked(), 1, "only the kept page");
}

#[test]
fn a_document_with_no_blank_candidates_asks_vision_once_per_page() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B, PENCIL], false);
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    assert!(ran.result.blank_dropped.is_empty());
    assert_eq!(vision.images_asked(), 3);
    assert_eq!(vision.calls(), 1, "one batch for the pages");
}

#[test]
fn candidates_are_confirmed_in_one_batch() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A, BLANK, TEXT_B, BLANK_GREY], false);
    let _ = run(spool, complete(), &settings(&d.out), &vision);
    assert_eq!(vision.calls(), 2, "one batch to confirm, one for the pages");
}

#[test]
fn a_vision_failure_on_a_candidate_keeps_it_and_says_so_without_failing_the_job_by_itself() {
    let d = dirs();
    let vision = FakeVision::new();
    vision.sees(
        TEXT_A,
        900,
        360,
        Sees::Lines(vec!["hello there".to_owned()]),
    );
    // Fails only the first time it is asked: the confirmation.
    let spool = spool_with(&d.scratch, &[TEXT_A, BLANK], false);
    vision.sees(BLANK, 1275, 2100, Sees::Fails);
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    assert!(ran.result.blank_dropped.is_empty(), "kept");
    // The pipeline asks Vision again for the kept page and gets the same
    // failure: that is a failed run, with the pages safe in the spool.
    assert!(matches!(
        ran.result.document,
        Document::NotPublished(NoDocument::Failed(_))
    ));
    assert!(matches!(ran.result.spool, SpoolFate::Kept(_)));
    assert!(d.out_names().is_empty());
}

// ---- the threshold ---------------------------------------------------------------------------------

#[test]
fn a_threshold_of_zero_drops_nothing() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A, BLANK], false);
    let mut s = settings(&d.out);
    s.blank_threshold = 0.0;
    let ran = run(spool, complete(), &s, &vision);
    assert!(ran.result.blank_dropped.is_empty());
    let Document::Published { pages, .. } = ran.result.document else {
        panic!()
    };
    assert_eq!(pages, 2);
}

#[test]
fn a_generous_threshold_drops_a_sparse_page_when_vision_agrees() {
    let d = dirs();
    let vision = FakeVision::standard();
    // TEXT_B (one line of text) at 5 %: a candidate; Vision finds text on it,
    // so it stays.
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B], false);
    let mut s = settings(&d.out);
    s.blank_threshold = 0.05;
    let ran = run(spool, complete(), &s, &vision);
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
}

#[test]
fn a_generous_threshold_with_pixels_only_does_drop_the_sparse_page() {
    // Why the default is far lower, and why `--blank-check ocr` is the
    // default: the pixel rule alone, loosened, drops a page with a line of
    // text.
    let d = dirs();
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B], false);
    let mut s = settings(&d.out);
    s.blank_threshold = 0.05;
    s.blank_check = BlankCheck::Pixels;
    let ran = run(spool, complete(), &s, &FakeVision::standard());
    assert_eq!(ran.result.blank_dropped, [2]);
}

// ---- nothing to publish ----------------------------------------------------------------------------------

#[test]
fn every_side_blank_publishes_nothing_and_keeps_the_spool_with_blank_marks() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[BLANK, BLANK_GREY], false);
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    assert_eq!(
        ran.result.document,
        Document::NotPublished(NoDocument::AllBlank)
    );
    assert_eq!(ran.result.blank_dropped, [1, 2]);
    let SpoolFate::Kept(dir) = &ran.result.spool else {
        panic!("{:?}", ran.result.spool)
    };
    assert!(dir.is_dir());
    assert!(manifest_in(dir).sides.iter().all(|s| s.blank && s.complete));
    assert!(
        ran.stderr.contains(&dir.display().to_string()),
        "{}",
        ran.stderr
    );
    assert!(d.out_names().is_empty());
}

#[test]
fn a_scan_with_no_sides_leaves_no_spool_unless_asked() {
    for keep in [false, true] {
        let d = dirs();
        let vision = FakeVision::standard();
        let spool = spool_with(&d.scratch, &[], false);
        let mut s = settings(&d.out);
        s.keep_spool = keep;
        let ran = run(spool, failed(jam()), &s, &vision);
        assert_eq!(
            ran.result.document,
            Document::NotPublished(NoDocument::NothingScanned)
        );
        assert_eq!(vision.calls(), 0);
        if keep {
            assert!(matches!(ran.result.spool, SpoolFate::Kept(_)));
            assert_eq!(d.jobs(), ["job-1"]);
        } else {
            assert_eq!(ran.result.spool, SpoolFate::Removed);
            assert!(d.jobs().is_empty());
        }
    }
}

#[test]
fn an_empty_feeder_removes_its_empty_spool() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[], false);
    let acquired = Acquired {
        end: ScanEnd::EmptyFeeder,
        scanner: up(),
        warnings: Vec::new(),
    };
    let ran = run(spool, acquired, &settings(&d.out), &vision);
    assert_eq!(ran.result.spool, SpoolFate::Removed);
    assert!(ran.result.is_finished());
    assert!(d.jobs().is_empty());
    assert!(d.out_names().is_empty());
    assert!(ran.stderr.contains("feeder is empty"), "{}", ran.stderr);
}

// ---- failures with completed sides ---------------------------------------------------------------------------

#[test]
fn a_failed_scan_publishes_the_completed_sides_as_incomplete_and_leaves_the_torn_one_out() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B], true);
    let ran = run(spool, failed(jam()), &settings(&d.out), &vision);
    let path = d.out.join(format!("{STEM} (incomplete).pdf"));
    assert_eq!(
        ran.result.document,
        Document::Published {
            path: path.clone(),
            pages: 2,
            incomplete: true
        }
    );
    assert_eq!(ran.result.sides_scanned, 2);
    assert_eq!(ran.result.spool, SpoolFate::Removed);
    assert!(!ran.result.is_finished());
    assert_eq!(pdf_page_count(&fs::read(&path).unwrap()), 2);
    assert!(ran.stderr.contains("paper jam"), "{}", ran.stderr);
    assert!(ran.stderr.contains("incomplete"), "{}", ran.stderr);
}

#[test]
fn the_incomplete_suffix_follows_a_given_or_suggested_name() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A], true);
    let mut s = settings(&d.out);
    s.name = Some("Tax 2026");
    let ran = run(spool, failed(Failure::Cancelled), &s, &vision);
    assert_eq!(d.out_names(), ["Tax 2026 (incomplete).pdf"]);
    assert!(matches!(
        ran.result.document,
        Document::Published {
            incomplete: true,
            ..
        }
    ));

    let d = dirs();
    let spool = spool_with(&d.scratch, &[TEXT_A], true);
    let _ = run_named(
        spool,
        failed(Failure::Stalled),
        &settings(&d.out),
        &vision,
        &Fixed,
    );
    assert_eq!(d.out_names(), ["Electric bill (incomplete).pdf"]);
}

#[test]
fn keep_spool_policy_publishes_nothing_and_never_calls_vision() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B], true);
    let mut s = settings(&d.out);
    s.on_failure = OnFailure::KeepSpool;
    let ran = run(spool, failed(jam()), &s, &vision);
    assert_eq!(
        ran.result.document,
        Document::NotPublished(NoDocument::KeptByPolicy)
    );
    assert_eq!(vision.calls(), 0);
    assert!(d.out_names().is_empty());
    let SpoolFate::Kept(dir) = &ran.result.spool else {
        panic!()
    };
    assert_eq!(
        d.scratch.names_in(dir),
        [MANIFEST_NAME, "side-0001.jpg", "side-0002.jpg"]
    );
    let m = manifest_in(dir);
    assert_eq!(m.phase, Phase::Failed);
    assert!(m.published.is_none());
    assert!(
        ran.stderr.contains(&dir.display().to_string()),
        "{}",
        ran.stderr
    );
}

#[test]
fn an_all_blank_partial_scan_publishes_nothing() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[BLANK], true);
    let ran = run(spool, failed(jam()), &settings(&d.out), &vision);
    assert_eq!(
        ran.result.document,
        Document::NotPublished(NoDocument::AllBlank)
    );
    assert!(matches!(ran.result.spool, SpoolFate::Kept(_)));
}

#[test]
fn a_connection_that_was_lost_is_reported_as_it_was() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A], true);
    let acquired = Acquired {
        end: ScanEnd::Failed(Failure::ConnectionLost(std::io::ErrorKind::TimedOut)),
        scanner: ScannerStatus {
            link: Link::Lost,
            feeder: None,
        },
        warnings: Vec::new(),
    };
    let ran = run(spool, acquired, &settings(&d.out), &vision);
    assert_eq!(ran.result.scanner.link, Link::Lost);
    assert_eq!(ran.result.after_job(), None);
    assert!(matches!(
        ran.result.document,
        Document::Published {
            incomplete: true,
            ..
        }
    ));
}

// ---- the spool after a success -----------------------------------------------------------------------------------

#[test]
fn keep_spool_leaves_the_directory_with_the_published_path_and_blank_marks() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A, BLANK], false);
    let mut s = settings(&d.out);
    s.keep_spool = true;
    let ran = run(spool, complete(), &s, &vision);
    let Document::Published { path, .. } = &ran.result.document else {
        panic!()
    };
    let SpoolFate::Kept(dir) = &ran.result.spool else {
        panic!()
    };
    let m = manifest_in(dir);
    assert_eq!(m.published.as_deref(), path.to_str());
    assert_eq!(
        m.sides.iter().map(|s| s.blank).collect::<Vec<_>>(),
        [false, true]
    );
    assert_eq!(
        d.scratch.names_in(dir),
        [MANIFEST_NAME, "side-0001.jpg", "side-0002.jpg"]
    );
}

#[test]
fn a_failed_publish_keeps_the_spool_and_says_where() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    fs::set_permissions(&d.out, fs::Permissions::from_mode(0o500)).unwrap();
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    fs::set_permissions(&d.out, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(matches!(
        ran.result.document,
        Document::NotPublished(NoDocument::Failed(_))
    ));
    let SpoolFate::Kept(dir) = &ran.result.spool else {
        panic!("{:?}", ran.result.spool)
    };
    assert_eq!(
        d.scratch.names_in(dir),
        [MANIFEST_NAME, "side-0001.jpg"],
        "every page is still there"
    );
    assert!(
        ran.stderr.contains(&dir.display().to_string()),
        "{}",
        ran.stderr
    );
    assert!(d.out_names().is_empty(), "no staging file left");
    assert!(!ran.result.is_finished());
}

#[test]
fn an_existing_name_is_numbered_not_replaced() {
    let d = dirs();
    let vision = FakeVision::standard();
    let taken = d.out.join(format!("{STEM}.pdf"));
    fs::write(&taken, b"mine").unwrap();
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    assert_eq!(fs::read(&taken).unwrap(), b"mine");
    let Document::Published { path, .. } = ran.result.document else {
        panic!()
    };
    assert_eq!(path, d.out.join(format!("{STEM} (2).pdf")));
}

// ---- readers and options reaching the pipeline ------------------------------------------------------------------------

#[test]
fn readers_correct_the_text_like_process_does() {
    let d = dirs();
    let vision = FakeVision::standard();
    let readers: Vec<Box<dyn crate::reader::Reader>> = vec![Box::new(FakeReader {
        name: "fake:one",
        text: "Invoice received from Cafe Roma\nTotal amount due is 42 dollars\nPlease remit payment within 30 days",
    })];
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let mut s = settings(&d.out);
    s.readers = &readers;
    let ran = run(spool, complete(), &s, &vision);
    assert!(
        matches!(ran.result.document, Document::Published { .. }),
        "{}",
        ran.stderr
    );
    assert!(
        ran.stderr.contains("fake:one"),
        "per-page summary names the reader: {}",
        ran.stderr
    );
}

#[test]
fn the_dpi_sets_the_page_size() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let mut s = settings(&d.out);
    s.dpi = 600.0;
    let ran = run(spool, complete(), &s, &vision);
    let Document::Published { path, .. } = ran.result.document else {
        panic!()
    };
    let doc = lopdf::Document::load_mem(&fs::read(path).unwrap()).unwrap();
    let page = doc.get_pages()[&1];
    let media = doc
        .get_object(page)
        .unwrap()
        .as_dict()
        .unwrap()
        .get(b"MediaBox")
        .unwrap()
        .as_array()
        .unwrap();
    // 900 px wide at 600 dpi is 108 points.
    let width = f64::from(media[2].as_float().unwrap());
    assert!((width - 108.0).abs() < 0.01, "{width}");
}

// ---- names -----------------------------------------------------------------------------------------------------------------

struct Recording {
    seen: RefCell<Vec<String>>,
    answer: Option<&'static str>,
}

impl NameSuggester for Recording {
    fn suggest(&self, first_page_text: &str) -> Option<String> {
        self.seen.borrow_mut().push(first_page_text.to_owned());
        self.answer.map(str::to_owned)
    }
}

#[test]
fn the_suggester_gets_the_first_kept_pages_text_and_its_name_is_used() {
    let d = dirs();
    let vision = FakeVision::standard();
    let suggester = Recording {
        seen: RefCell::new(Vec::new()),
        answer: Some("Electric bill"),
    };
    // The blank first side is dropped; the first kept page is TEXT_A.
    let spool = spool_with(&d.scratch, &[BLANK, TEXT_A], false);
    let ran = run_named(spool, complete(), &settings(&d.out), &vision, &suggester);
    assert_eq!(d.out_names(), ["Electric bill.pdf"]);
    let seen = suggester.seen.borrow();
    assert_eq!(seen.len(), 1);
    assert!(seen[0].contains("Total amount due"), "{:?}", seen[0]);
    assert!(seen[0].contains("Invoice received"), "{:?}", seen[0]);
    // The text went to the suggester and nowhere else.
    assert!(!ran.stderr.contains("Roma"), "{}", ran.stderr);
}

#[test]
fn an_explicit_name_wins_and_the_suggester_is_not_asked() {
    let d = dirs();
    let vision = FakeVision::standard();
    let suggester = Recording {
        seen: RefCell::new(Vec::new()),
        answer: Some("Ignored"),
    };
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let mut s = settings(&d.out);
    s.name = Some("Mine");
    let _ = run_named(spool, complete(), &s, &vision, &suggester);
    assert_eq!(d.out_names(), ["Mine.pdf"]);
    assert!(suggester.seen.borrow().is_empty());
}

#[test]
fn an_invalid_suggestion_falls_back_to_the_default_name() {
    let d = dirs();
    let vision = FakeVision::standard();
    let suggester = Recording {
        seen: RefCell::new(Vec::new()),
        answer: Some("../escape"),
    };
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let _ = run_named(spool, complete(), &settings(&d.out), &vision, &suggester);
    assert_eq!(d.out_names(), [format!("{STEM}.pdf")]);
}

// ---- privacy and warnings -----------------------------------------------------------------------------------------------------

#[test]
fn acquire_warnings_are_carried_into_the_result() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let mut acquired = complete();
    acquired.warnings.push("FIN failed".to_owned());
    let ran = run(spool, acquired, &settings(&d.out), &vision);
    assert_eq!(ran.result.warnings, ["FIN failed"]);
    assert!(ran.stderr.contains("FIN failed"), "{}", ran.stderr);
}

#[test]
fn nothing_read_from_a_page_reaches_stderr_the_result_or_the_manifest() {
    const SECRET: &str = "ZEBRAFISHQ";
    let d = dirs();
    let vision = FakeVision::new();
    vision.sees(
        TEXT_A,
        900,
        360,
        Sees::Lines(vec![
            format!("Dear {SECRET} customer"),
            "pay today".to_owned(),
        ]),
    );
    let spool = spool_with(&d.scratch, &[TEXT_A, BLANK], false);
    let mut s = settings(&d.out);
    s.keep_spool = true;
    let ran = run(spool, complete(), &s, &vision);
    let SpoolFate::Kept(dir) = &ran.result.spool else {
        panic!()
    };
    let all = format!(
        "{}\n{:?}\n{}",
        ran.stderr,
        ran.result,
        fs::read_to_string(dir.join(MANIFEST_NAME)).unwrap()
    );
    for word in [SECRET, "customer", "pay today"] {
        assert!(!all.contains(word), "{word} leaked: {all}");
    }
}

#[test]
fn show_text_is_what_turns_page_text_on_in_the_summaries() {
    const SECRET: &str = "ZEBRAFISHQ";
    let d = dirs();
    let vision = FakeVision::new();
    vision.sees(
        TEXT_A,
        900,
        360,
        Sees::Lines(vec![format!("Dear {SECRET}")]),
    );
    let readers: Vec<Box<dyn crate::reader::Reader>> = vec![Box::new(FakeReader {
        name: "fake:one",
        text: "Dear ZEBRAFISHZ",
    })];
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let mut s = settings(&d.out);
    s.readers = &readers;
    s.show_text = true;
    let ran = run(spool, complete(), &s, &vision);
    assert!(
        ran.stderr.contains(SECRET) || ran.stderr.contains("ZEBRAFISHZ"),
        "{}",
        ran.stderr
    );
}
