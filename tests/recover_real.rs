//! Start-up recovery end to end: a spool directory an earlier run left
//! behind, finished by `scand::daemon::recover::recover` with real Apple
//! Vision, the real page pipeline and PDF writer, and fake readers (two that
//! agree on one correction), then read back with `lopdf`.
//!
//! Vision does not run inside the Claude command sandbox, so this follows the
//! skip pattern of `tests/process_page.rs`: the Vision self-check first
//! (`vision_for_test`), which skips inside the sandbox with a distinct
//! `SKIPPED:` line, fails under `REQUIRE_VISION=1`, and repairs a damaged
//! model (or fails). Outside the sandbox a Vision that does not run fails the
//! tests.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

use chrono::{DateTime, FixedOffset, TimeZone};
use scand::blank::MAX_DARK_FRACTION;
use scand::daemon::Log;
use scand::daemon::jobs::JobSettings;
use scand::daemon::recover::recover;
use scand::esci2::session::ScanSink;
use scand::esci2::token::{ImageFormat, PageEnd, PageStart, ParaParams, Side};
use scand::notify::{Attention, Notice, Notifier};
use scand::reader::{ReadError, Reader};
use scand::scan::job::{BlankCheck, OnFailure};
use scand::scan::outcome::Document;
use scand::spool::{JobInfo, JobParams, Origin, Phase, Spool, SpoolLimits};
use scand::tiebreak::Context;
use scand::vision;
use scand::vision::health::vision_for_test;

fn fixture(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"))
}

/// `true` if Vision works here (see `vision_for_test`).
fn vision_available() -> bool {
    vision_for_test()
}

/// Answers every image with the same text.
struct Fake(&'static str);

impl Reader for Fake {
    fn name(&self) -> &str {
        self.0
    }
    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        assert!(image.len() > 4, "a real image was sent");
        assert_eq!(media_type, "image/jpeg");
        Ok(CORRECTED.to_owned())
    }
}

const CORRECTED: &str = "Invoice received from Caf\u{e9} Rome\nTotal amount due is 42 dollars\nPlease remit payment within 30 days";

/// A scratch directory below the temporary directory, removed on drop.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("scand-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("scratch directory");
        Self(path)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn started() -> DateTime<FixedOffset> {
    FixedOffset::west_opt(8 * 3600)
        .unwrap()
        .with_ymd_and_hms(2026, 12, 6, 14, 30, 12)
        .unwrap()
}

/// A job directory as an earlier run left it: a text page front and a blank
/// back, in this phase.
fn leave_job(root: &Path, out: &Path, id: &str, phase: Phase) -> PathBuf {
    let mut spool = Spool::create(
        root,
        id,
        started(),
        JobParams::from_para(&ParaParams::us_legal(
            300,
            ImageFormat::Jpeg { quality: 95 },
        )),
        JobInfo {
            origin: Origin::Daemon,
            out_dir: out.to_path_buf(),
            name: None,
            on_failure: OnFailure::PublishPartial,
            keep_spool: false,
        },
        roomy(),
    )
    .expect("create");
    for (side, bytes) in [
        (Side::A, fixture("vision", "upright.jpg")),
        (Side::B, fixture("scan", "blank-white.jpg")),
    ] {
        spool
            .side_started(
                side,
                PageStart {
                    width: 850,
                    padding: 10,
                    height_estimate: 1550,
                },
            )
            .unwrap();
        spool.data(side, &bytes).unwrap();
        spool
            .side_ended(
                side,
                PageEnd {
                    width: 850,
                    height: 1550,
                },
            )
            .unwrap();
    }
    spool.set_phase(phase, None).unwrap();
    let dir = spool.dir().to_path_buf();
    drop(spool);
    dir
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

fn settings(out: &Path, spool: &Path) -> JobSettings {
    JobSettings {
        out_dir: out.to_path_buf(),
        spool_dir: spool.to_path_buf(),
        dpi: 300,
        page_geometry: scand::scan::job::PageGeometry::Scanner,
        paper_size: scand::geometry::StandardSize::Letter,
        scanner_jpeg_quality: 95,
        scanner_extras: scand::scan::acquire::RequestExtras::default(),
        scanner_idle_poll: std::time::Duration::from_millis(50),
        keep_spool: false,
        on_failure: OnFailure::PublishPartial,
        blank_threshold: MAX_DARK_FRACTION,
        blank_check: BlankCheck::Ocr,
        workers: 2,
        strict: false,
        readers: vec![Box::new(Fake("fake-a")), Box::new(Fake("fake-b"))],
        tiebreaks: Vec::new(),
        tiebreak_context: Context::Document,
        tiebreak_omissions: false,
        orientation: scand::orient::Setting::Auto,
        recover_missed: false,
        bleed_through: scand::bleed::Setting::Remove,
        pdf_images: scand::pageimage::Level::Original,
        pdf_edges: scand::pageimage::Edge::default(),
        read_drawings: &scand::pageimage::verify::read_by_vision,
        name_model: None,
        limits: roomy(),
    }
}

/// The default limits without the free-space floor (a test machine's disk
/// may be fuller than 1 GiB short).
fn roomy() -> SpoolLimits {
    SpoolLimits {
        min_free_bytes: 0,
        ..SpoolLimits::default()
    }
}

fn recover_all(
    root: &Path,
    settings: &JobSettings,
) -> (scand::daemon::recover::Report, Notices, Vec<String>) {
    let recognize = |images: &[Vec<u8>]| {
        vision::recognize_pages(images, &vision::Options::default(), vision::DEFAULT_WORKERS)
    };
    let mut notices = Notices::default();
    let log = Lines::default();
    let report = recover(
        root,
        settings,
        &recognize,
        &AtomicBool::new(false),
        &mut notices,
        None,
        &log,
    );
    (report, notices, log.0.into_inner().unwrap())
}

fn text_of(pdf: &Path, pages: usize) -> String {
    let doc = lopdf::Document::load_mem(&fs::read(pdf).unwrap()).expect("a PDF lopdf can read");
    assert_eq!(doc.get_pages().len(), pages);
    doc.extract_text(&[1]).expect("text")
}

#[test]
fn recovery_publishes_a_scanned_job_with_real_vision_and_removes_its_spool() {
    if !vision_available() {
        return;
    }
    let dir = Dir::new("recover-scanned");
    let (out, spool) = (dir.0.join("out"), dir.0.join("spool"));
    fs::create_dir(&out).unwrap();
    let job = leave_job(&spool, &out, "job-a", Phase::Scanned);

    let (report, notices, log) = recover_all(&spool, &settings(&out, &spool));
    assert_eq!(report.recovered.len(), 1, "{log:?}");
    let expected = out.join("2026-12-06 Scan.pdf");
    assert_eq!(
        report.recovered[0].result.document,
        Document::Published {
            path: expected.clone(),
            pages: 1,
            incomplete: false,
            model_named: false,
        },
        "the blank back is dropped: {log:?}"
    );
    let text = text_of(&expected, 1);
    assert!(text.contains("Caf\u{e9} Rome"), "{text:?}");
    assert!(text.contains("Total amount due is 42 dollars"), "{text:?}");
    assert!(!job.exists(), "the spool is removed once the PDF is saved");
    assert_eq!(
        notices.0,
        [Notice::Recovered {
            name: "2026-12-06 Scan.pdf".to_owned(),
            pages: 1,
            incomplete: false,
            model_named: false,
        }]
    );
    // Counts and paths only: no line carries page text.
    for line in &log {
        assert!(
            !line.contains("Invoice") && !line.contains("Rome") && !line.contains("dollars"),
            "{line}"
        );
    }
}

#[test]
fn recovery_marks_a_job_cut_off_in_its_scan_as_incomplete() {
    if !vision_available() {
        return;
    }
    let dir = Dir::new("recover-cut");
    let (out, spool) = (dir.0.join("out"), dir.0.join("spool"));
    fs::create_dir(&out).unwrap();
    let job = leave_job(&spool, &out, "job-b", Phase::Scanning);

    let (report, notices, log) = recover_all(&spool, &settings(&out, &spool));
    let expected = out.join("2026-12-06 Scan (incomplete).pdf");
    assert_eq!(
        report.recovered[0].result.document,
        Document::Published {
            path: expected.clone(),
            pages: 1,
            incomplete: true,
            model_named: false,
        },
        "{log:?}"
    );
    assert!(text_of(&expected, 1).contains("Caf\u{e9} Rome"));
    assert!(!job.exists());
    // The recovery's full notice, then its failure-only notice, which full
    // mode does not show beside it.
    assert_eq!(
        notices.0,
        [
            Notice::Recovered {
                name: "2026-12-06 Scan (incomplete).pdf".to_owned(),
                pages: 1,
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
fn recovery_leaves_a_torn_manifest_alone_and_reports_its_path_only() {
    if !vision_available() {
        return;
    }
    let dir = Dir::new("recover-left");
    let (out, spool) = (dir.0.join("out"), dir.0.join("spool"));
    fs::create_dir(&out).unwrap();
    let torn = spool.join("job-torn");
    fs::create_dir_all(&torn).unwrap();
    fs::write(torn.join("manifest.json"), b"{\"version\":1,\"job").unwrap();

    let (report, notices, log) = recover_all(&spool, &settings(&out, &spool));
    assert!(report.recovered.is_empty());
    assert_eq!(report.unreadable, std::slice::from_ref(&torn));
    assert!(torn.join("manifest.json").exists(), "left in place");
    assert_eq!(notices.0.len(), 0);
    assert!(
        log.iter().any(|l| l.contains(&torn.display().to_string())),
        "reported by path: {log:?}"
    );
    assert!(
        log.iter().all(|l| !l.contains("\"job")),
        "the manifest text is not repeated: {log:?}"
    );
    assert!(fs::read_dir(&out).unwrap().next().is_none());
}
