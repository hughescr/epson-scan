//! `finish`: what becomes of the sides of a scan. The spool is built by hand
//! through its sink; the blank decoder (`ImageIO`) is real, Vision is a fake.
#![allow(clippy::assert_is_empty)]

use std::cell::RefCell;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use chrono::{DateTime, FixedOffset, TimeZone};

use super::{BlankCheck, CONFIRM_BATCH, OnFailure, PageGeometry, Settings, finish};
use crate::blank::show_through;
use crate::esci2::feed::FeedStats;
use crate::esci2::session::ScanSink;
use crate::esci2::token::{DeviceError, ImageFormat, PageEnd, PageStart, ParaParams, Side};
use crate::geometry::StandardSize;
use crate::namegen::NameModel;
use crate::namegen::testkit::Scripted;
use crate::scan::acquire::Acquired;
use crate::scan::name::{NameSuggester, NoSuggestion};
use crate::scan::outcome::{
    Document, Failure, JobResult, Link, NoDocument, ScanEnd, ScannerStatus, SpoolFate,
};
use crate::scan::testkit::{
    BLANK, BLANK_GREY, FakeReader, FakeVision, PENCIL, Sees, TEXT_A, TEXT_B, pdf_info,
    pdf_page_count, pdf_page_text,
};
use crate::spool::{JobParams, MANIFEST_NAME, Manifest, NameSource, Phase, RecordedName, Spool};
use crate::testdir::Scratch;
use crate::trigger::Feeder;

const STEM: &str = "2026-12-06 Scan";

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
    spool_of(scratch, sides, torn, true)
}

/// [`spool_with`] of a single-sided job: every side is the front of a sheet
/// of its own.
fn simplex_spool(scratch: &Scratch, sides: &[&[u8]]) -> Spool {
    spool_of(scratch, sides, false, false)
}

/// [`spool_with`] with sides alternately of the two faces if `duplex`, else
/// all of the first.
fn spool_of(scratch: &Scratch, sides: &[&[u8]], torn: bool, duplex: bool) -> Spool {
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
        let side = if i % 2 == 0 || !duplex {
            Side::A
        } else {
            Side::B
        };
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
        feed: None,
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
        feed: None,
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
        tiebreak_omissions: false,
        orientation: crate::orient::Setting::Auto,
        recover_missed: false,
        bleed_through: crate::bleed::Setting::Remove,
        pdf_images: crate::pageimage::Level::Original,
        pdf_edges: crate::pageimage::Edge::default(),
        read_drawings: &crate::scan::testkit::read_no_words,
        strict: false,
        show_text: false,
        name_model: None,
        stop: None,
        progress: None,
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
    run_at(spool, acquired, settings, vision, suggester, started())
}

/// [`run_named`] for a job that was scanned at `scan_time`.
fn run_at(
    spool: Spool,
    acquired: Acquired,
    settings: &Settings<'_>,
    vision: &FakeVision,
    suggester: &dyn NameSuggester,
    scan_time: DateTime<FixedOffset>,
) -> Ran {
    let mut err = Vec::new();
    let recognize = |images: &[Vec<u8>]| vision.recognize(images);
    let result = finish(
        spool, acquired, settings, &recognize, suggester, scan_time, &mut err,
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
fn the_feeding_timings_line_follows_the_count_of_sides_scanned() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B], false);
    let acquired = Acquired {
        feed: Some(FeedStats {
            bytes: 8_000_000,
            data_polls: 8,
            side_bytes: vec![4_000_000, 4_000_000],
            side_times: vec![Duration::from_secs(2), Duration::from_secs(2)],
            ..FeedStats::default()
        }),
        ..complete()
    };
    let ran = run(spool, acquired, &settings(&d.out), &vision);
    let lines: Vec<&str> = ran.stderr.lines().collect();
    let at = lines
        .iter()
        .position(|l| *l == "scanned 2 sides")
        .expect("the count of sides is said");
    assert!(
        lines[at + 1].starts_with("timings: feeding 0.0 s: 8.0 MB in 8 data polls"),
        "{}",
        ran.stderr
    );
    assert!(
        lines[at + 1].ends_with("sides 4.0/4.0/4.0 MB, 2.0/2.0/2.0 s (min/median/max)"),
        "{}",
        ran.stderr
    );
}

#[test]
fn the_feeding_timings_line_is_said_when_the_first_side_failed_after_data_but_before_its_end() {
    let d = dirs();
    let vision = FakeVision::standard();
    // Data of the first side arrived and its page end did not: no side
    // completed, yet something was fed.
    let spool = spool_with(&d.scratch, &[], true);
    let acquired = Acquired {
        feed: Some(FeedStats {
            bytes: 2000,
            data_polls: 1,
            empty_polls: 3,
            ..FeedStats::default()
        }),
        ..failed(Failure::ConnectionLost(std::io::ErrorKind::TimedOut))
    };
    let ran = run(spool, acquired, &settings(&d.out), &vision);
    let line = ran
        .stderr
        .lines()
        .find(|l| l.starts_with("timings: feeding"))
        .unwrap_or_else(|| panic!("no feeding line: {}", ran.stderr));
    assert!(line.contains("0.0 MB in 1 data poll,"), "{line}");
    assert!(!line.contains("sides"), "{line}");
    assert!(!ran.stderr.contains("scanned 0 sides"), "{}", ran.stderr);

    // A scan that fed nothing says nothing, as before.
    let d = dirs();
    let spool = spool_with(&d.scratch, &[], false);
    let acquired = Acquired {
        feed: Some(FeedStats::default()),
        ..failed(Failure::ConnectionLost(std::io::ErrorKind::TimedOut))
    };
    let ran = run(spool, acquired, &settings(&d.out), &vision);
    assert!(!ran.stderr.contains("timings: feeding"), "{}", ran.stderr);
}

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
            incomplete: false,
            model_named: false,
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
fn blank_sides_are_dropped_before_missed_word_recovery_which_never_sees_them() {
    // The blank check runs first and wins: with `--recover-missed` the same
    // sides are dropped, Vision is asked about the same images, and only the
    // kept sides get a missed-words report.
    let d = dirs();
    let sides: &[&[u8]] = &[TEXT_A, BLANK, TEXT_B, BLANK_GREY];
    let off_vision = FakeVision::standard();
    let off = run(
        spool_with(&d.scratch, sides, false),
        complete(),
        &settings(&d.out),
        &off_vision,
    );
    let on_dirs = dirs();
    let on_vision = FakeVision::standard();
    let mut s = settings(&on_dirs.out);
    s.recover_missed = true;
    let on = run(
        spool_with(&on_dirs.scratch, sides, false),
        complete(),
        &s,
        &on_vision,
    );
    assert_eq!(off.result.blank_dropped, [2, 4]);
    assert_eq!(on.result.blank_dropped, off.result.blank_dropped);
    assert_eq!(on_vision.images_asked(), off_vision.images_asked());
    let Document::Published { pages, .. } = on.result.document else {
        panic!("{:?}", on.result.document)
    };
    assert_eq!(pages, 2);
    let reported: Vec<&str> = on
        .stderr
        .lines()
        .filter(|l| l.trim_start().starts_with("missed words"))
        .collect();
    assert_eq!(reported.len(), 2, "{}", on.stderr);
    assert!(!off.stderr.contains("missed words"), "{}", off.stderr);
    // A dropped side has its blank check's line and no page summary.
    for blank in ["side 2:", "side 4:"] {
        assert!(
            on.stderr
                .lines()
                .filter(|l| l.starts_with(blank))
                .all(|l| l.contains(": blank check: ") && l.ends_with("dropped: blank")),
            "{}",
            on.stderr
        );
    }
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

/// The height of the show-through sheets below: 1.97 in at 300 dpi, too
/// small for the joint blank decision ([`crate::sheetblank`]), so their
/// sides are judged by the per-side rules these tests are about (the
/// fallback of a sheet the joint decision cannot judge).
const SHEET_H: usize = 590;
const SHEET_H_PX: u32 = 590;

/// The height at which the joint decision judges the same sheets: 2 in.
const JOINT_SHEET_H: usize = 600;

/// A sheet whose back is blank paper with the front's print showing through
/// it, faint and mirrored, where the fake Vision reads three words on the
/// back: the front's and the back's images (grey JPEGs, 900 x
/// [`SHEET_H`]).
fn sheet_with_show_through() -> (Vec<u8>, Vec<u8>) {
    sheet_showing_through(0.15)
}

/// [`sheet_with_show_through`] with the front's print showing through at
/// `strength` (its share of the print's darkness).
fn sheet_showing_through(strength: f64) -> (Vec<u8>, Vec<u8>) {
    sheet_with_own_marks(strength, 0)
}

/// [`sheet_showing_through`] with faint strokes of the back's own, `mark`
/// grey levels below the paper, where the fake Vision reads a second line of
/// two words on it (`vision_page`: line 2 at y 100, words 100 x 30 px at x
/// 20 and 130), where nothing is behind the paper; none for a `mark` of 0.
fn sheet_with_own_marks(strength: f64, mark: u8) -> (Vec<u8>, Vec<u8>) {
    sheet_built(strength, mark, false)
}

/// [`sheet_with_own_marks`], and with `checker` the front's print behind the
/// back's second line too (two words, so the fake Vision page's second line
/// shows through), and a band of paper around the back's first line (up to
/// 12 px outside its words' boxes) whose pixels alternate 15 grey levels
/// above and below the paper: no reliable paper colour borders the first
/// line's place, so the paint leaves its words while it paints the second
/// line's, and the band's 2 x 2 means (the working raster) are plain paper.
fn sheet_built(strength: f64, mark: u8, checker: bool) -> (Vec<u8>, Vec<u8>) {
    sheet_built_high(strength, mark, checker, SHEET_H)
}

/// [`sheet_built`], `height` pixels high.
fn sheet_built_high(strength: f64, mark: u8, checker: bool, height: usize) -> (Vec<u8>, Vec<u8>) {
    const W: usize = 900;
    const PAPER: u8 = 240;
    // Front pixel (x, y) is behind back pixel (W - 1 - x - DX, y - DY). Even
    // shifts keep each 2 x 2 block of the working raster (150 dpi from 300)
    // behind one block of the other side.
    const DX: usize = 6;
    const DY: usize = 4;
    let h = height;
    let mut front = vec![PAPER; W * h];
    // The back's words (`vision_page`): line 1, 100 x 30 px, 110 px apart;
    // with `checker` line 2 (40 px lower) too.
    let mut behind: Vec<(usize, usize, usize)> = [7_usize, 11, 13]
        .into_iter()
        .enumerate()
        .map(|(i, seed)| (i, 40, seed))
        .collect();
    if checker {
        behind.extend([(0, 100, 17), (1, 100, 19)]);
    }
    for (i, by, seed) in behind {
        let bx = 20 + 110 * i;
        let (fx, fy) = (W - 1 - (bx + 99) - DX, by + DY);
        let mut at = fx;
        let mut k = seed;
        while at + 4 < fx + 100 {
            k = (k * 1_103_515_245 + 12_345) % (1 << 31);
            let stroke = 2 + k % 3;
            let top = fy + (k >> 3) % 10;
            let bottom = fy + 30 - (k >> 7) % 7;
            for row in top..bottom {
                front[row * W + at..row * W + (at + stroke).min(fx + 100)].fill(30);
            }
            at += stroke + 3 + (k >> 11) % 6;
        }
    }
    let mut back = vec![PAPER; W * h];
    for y in 0..h - DY {
        for x in 0..W - DX {
            let ink = f64::from(PAPER - front[(y + DY) * W + (W - 1 - x - DX)].min(PAPER));
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                back[y * W + x] = (f64::from(PAPER) - strength * ink).round() as u8;
            }
        }
    }
    if mark > 0 {
        // Letter-like strokes, 4 px wide and 20 px tall, in both words.
        for x0 in [20, 130] {
            for x in (x0 + 10..x0 + 90).step_by(10) {
                for row in 105..125 {
                    back[row * W + x..row * W + x + 4].fill(PAPER - mark);
                }
            }
        }
    }
    if checker {
        // The first line's words are x 20 to 120, 130 to 230 and 240 to
        // 340, y 40 to 70.
        for y in 28..82 {
            for x in 8..352 {
                let in_word = (40 - 1..70 + 1).contains(&y)
                    && (0..3).any(|i| (20 + 110 * i - 1..20 + 110 * i + 101).contains(&x));
                if !in_word {
                    back[y * W + x] = if (x + y) % 2 == 0 {
                        PAPER + 15
                    } else {
                        PAPER - 15
                    };
                }
            }
        }
    }
    let jpeg = |px: Vec<u8>| {
        let png = crate::imageio::GrayImage::new(900, u32::try_from(h).unwrap(), px)
            .unwrap()
            .png()
            .unwrap();
        crate::imageio::DecodedImage::decode(&png)
            .unwrap()
            .jpeg(if checker { 1.0 } else { 0.95 })
            .unwrap()
    };
    (jpeg(front), jpeg(back))
}

#[test]
fn a_blank_candidate_with_any_words_is_kept_whatever_they_are() {
    // The back is blank paper with the front showing through it; Vision
    // reads words there. Any word keeps the side, with either setting.
    let (front, back) = sheet_with_show_through();
    let vision = FakeVision::standard();
    vision.sees(&front, 900, SHEET_H, Sees::Lines(vec!["front".to_owned()]));
    vision.sees(
        &back,
        900,
        SHEET_H,
        Sees::Lines(vec!["through the paper".to_owned()]),
    );
    for setting in [crate::bleed::Setting::Remove, crate::bleed::Setting::Keep] {
        let d = dirs();
        let spool = spool_with(&d.scratch, &[&front, &back], false);
        let mut s = settings(&d.out);
        s.bleed_through = setting;
        let ran = run(spool, complete(), &s, &vision);
        assert!(
            ran.result.blank_dropped.is_empty(),
            "{setting}: {}",
            ran.stderr
        );
    }
}

// ---- blank apart from show-through (`--blank-check show-through`) -------------------------------

/// The fake Vision of a show-through sheet: one word on the front, three on
/// the back where the front shows through.
fn show_through_vision(front: &[u8], back: &[u8]) -> FakeVision {
    show_through_vision_seeing(
        front,
        Sees::Lines(vec!["front".to_owned()]),
        back,
        Sees::Lines(vec!["through the paper".to_owned()]),
    )
}

/// The fake Vision of a show-through sheet that sees `on_front` on the
/// front and `on_back` on the back.
fn show_through_vision_seeing(
    front: &[u8],
    on_front: Sees,
    back: &[u8],
    on_back: Sees,
) -> FakeVision {
    let vision = FakeVision::standard();
    vision.sees(front, 900, SHEET_H, on_front);
    vision.sees(back, 900, SHEET_H, on_back);
    vision
}

/// `--blank-check show-through`, orientation off (so Vision is asked about
/// each side as scanned only) and the spool kept, to read its manifest.
fn show_through_settings(out: &Path) -> Settings<'_> {
    let mut s = settings(out);
    s.blank_check = BlankCheck::ShowThrough;
    s.orientation = crate::orient::Setting::Off;
    s.keep_spool = true;
    s
}

#[test]
fn show_through_mode_drops_a_back_whose_only_words_are_the_front_showing_through() {
    let (front, back) = sheet_with_show_through();
    let vision = show_through_vision(&front, &back);
    let d = dirs();
    let spool = spool_with(&d.scratch, &[&front, &back], false);
    let ran = run(spool, complete(), &show_through_settings(&d.out), &vision);
    assert_eq!(ran.result.show_through_dropped, [2], "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty());
    let Document::Published { pages, .. } = &ran.result.document else {
        panic!("{:?}\n{}", ran.result.document, ran.stderr)
    };
    assert_eq!(*pages, 1);
    assert_eq!(ran.result.exit_code(), 0);
    assert!(
        ran.stderr
            .contains("show-through check: 1 side judged, 1 dropped\n"),
        "{}",
        ran.stderr
    );
    assert!(
        ran.stderr
            .contains("dropped 1 side blank apart from show-through: 2"),
        "{}",
        ran.stderr
    );
    // Each side read by Vision once: both in the blank check (the back as a
    // candidate, the front as its partner), neither again in the pipeline.
    assert_eq!(vision.images_asked(), 2);
    assert_eq!(vision.calls(), 1);
    // The manifest says the side was dropped, and why.
    let SpoolFate::Kept(dir) = &ran.result.spool else {
        panic!("{:?}", ran.result.spool)
    };
    let sides = manifest_in(dir).sides;
    assert!(!sides[0].blank && !sides[0].show_through);
    assert!(sides[1].blank && sides[1].show_through);
}

/// The line the blank check wrote for `side` (`side N: blank check: ...`).
fn blank_line(stderr: &str, side: usize) -> &str {
    let start = format!("side {side}: blank check: ");
    let mut lines = stderr.lines().filter(|l| l.starts_with(&start));
    let line = lines
        .next()
        .unwrap_or_else(|| panic!("no line for side {side}:\n{stderr}"));
    assert!(lines.next().is_none(), "one line per side:\n{stderr}");
    line
}

#[test]
fn the_blank_check_logs_each_sides_numbers_and_why() {
    // Show-through mode: the front is ink and kept; the back is a
    // candidate, its words are the front showing through, the guard finds
    // nothing, and it is dropped.
    let (front, back) = sheet_with_show_through();
    let vision = show_through_vision(&front, &back);
    let d = dirs();
    let spool = spool_with(&d.scratch, &[&front, &back], false);
    let ran = run(spool, complete(), &show_through_settings(&d.out), &vision);
    let first = blank_line(&ran.stderr, 1);
    let second = blank_line(&ran.stderr, 2);
    for (line, wanted) in [
        (
            first,
            &[
                "side 1: blank check: paper ",
                " % darker than 80 % of it (a candidate is under 0.0100 %), ",
                " % darker than 40 %, not a candidate, partner side 2, Vision 1 word, kept: not \
                 a candidate, ink darker than show-through can be",
            ][..],
        ),
        (
            second,
            &[
                "side 2: blank check: paper ",
                ", candidate, partner side 1, Vision 3 words, 3 judged bleed-through, guard: \
                 nothing of its own, dropped: show-through only",
            ][..],
        ),
    ] {
        for part in wanted {
            assert!(line.contains(part), "{part:?} in\n{line}");
        }
    }
    // A candidate is not measured again at 40 %.
    assert!(!second.contains("40 %"), "{second}");

    // Strong show-through: not a candidate, but nothing darker than 40 % of
    // the paper; Vision finds no word on it, so nothing places the front
    // behind it, and it is kept.
    let (front, back) = sheet_showing_through(0.3);
    let vision = show_through_vision_seeing(
        &front,
        Sees::Lines(vec!["front".to_owned()]),
        &back,
        Sees::Lines(Vec::new()),
    );
    let d = dirs();
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &show_through_settings(&d.out),
        &vision,
    );
    let second = blank_line(&ran.stderr, 2);
    assert!(
        second.contains(
            " % darker than 40 %, not a candidate, partner side 1, Vision 0 words, \
             0 judged bleed-through, kept: no Vision words to place the other side by"
        ),
        "{second}"
    );

    // `ocr`: no partner is named, and a candidate Vision finds words on is
    // kept for them.
    let (front, back) = sheet_with_show_through();
    let vision = show_through_vision(&front, &back);
    let d = dirs();
    let mut ocr = show_through_settings(&d.out);
    ocr.blank_check = BlankCheck::Ocr;
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &ocr,
        &vision,
    );
    let second = blank_line(&ran.stderr, 2);
    assert!(
        second.ends_with(", candidate, Vision 3 words, kept: Vision found words"),
        "{second}"
    );
    assert!(
        blank_line(&ran.stderr, 1).ends_with(", not a candidate, kept: not a candidate"),
        "{}",
        ran.stderr
    );

    // `pixels`: the rule alone.
    let d = dirs();
    let mut pixels = settings(&d.out);
    pixels.blank_check = BlankCheck::Pixels;
    let ran = run(
        spool_with(&d.scratch, &[TEXT_A, BLANK], false),
        complete(),
        &pixels,
        &FakeVision::standard(),
    );
    assert!(
        blank_line(&ran.stderr, 2).ends_with(", candidate, dropped: blank (the pixel rule alone)"),
        "{}",
        ran.stderr
    );
    assert!(
        blank_line(&ran.stderr, 1).ends_with(", not a candidate, kept: not a candidate"),
        "{}",
        ran.stderr
    );
}

#[test]
fn strong_show_through_that_the_pixel_rule_keeps_is_dropped_only_in_show_through_mode() {
    // At 0.3 the show-through is darker than 80 % of the paper: not a
    // candidate of the pixel rule, so `ocr` never asks Vision about it in
    // the blank check, and keeps it.
    let (front, back) = sheet_showing_through(0.3);
    let vision = show_through_vision(&front, &back);
    let d = dirs();
    let mut ocr = show_through_settings(&d.out);
    ocr.blank_check = BlankCheck::Ocr;
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &ocr,
        &vision,
    );
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.show_through_dropped.is_empty());
    assert_eq!(vision.calls(), 1, "the pages only");

    let vision = show_through_vision(&front, &back);
    let d = dirs();
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &show_through_settings(&d.out),
        &vision,
    );
    assert_eq!(ran.result.show_through_dropped, [2], "{}", ran.stderr);
    assert_eq!(vision.images_asked(), 2);
}

/// The run of a show-through sheet whose back has a second line of two
/// words where nothing is behind the paper (not show-through), with own
/// strokes `mark` grey levels below the paper there (none for 0).
fn run_with_a_second_line(mark: u8) -> Ran {
    let (front, back) = sheet_with_own_marks(0.15, mark);
    let vision = show_through_vision_seeing(
        &front,
        Sees::Lines(vec!["front".to_owned()]),
        &back,
        Sees::Lines(vec!["through the paper".to_owned(), "a note".to_owned()]),
    );
    let d = dirs();
    let s = show_through_settings(&d.out);
    let spool = spool_with(&d.scratch, &[&front, &back], false);
    run(spool, complete(), &s, &vision)
}

#[test]
fn show_through_mode_words_not_confirmed_do_not_keep_the_side_on_their_own() {
    // Bare paper under the unconfirmed words, or strokes 5 grey levels
    // below it, under the guard's level: the guard finds nothing, the
    // painted page passes the pixel rule, and the side goes (a mark this
    // faint is not protected).
    for mark in [0, 5] {
        let ran = run_with_a_second_line(mark);
        assert_eq!(
            ran.result.show_through_dropped,
            [2],
            "{mark}: {}",
            ran.stderr
        );
        assert!(
            ran.stderr
                .contains("show-through check: 1 side judged, 1 dropped\n"),
            "{}",
            ran.stderr
        );
    }
}

#[test]
fn the_guard_keeps_a_side_whose_own_faint_strokes_the_pixel_rule_passes() {
    // Strokes 40 grey levels below the paper where nothing is behind it:
    // lighter than the pixel rule's 80 % of the paper, so the painted page
    // passes it; the guard sees darkness that the front showing through
    // does not account for, before the pixel rule (one Vision call: the
    // sides as scanned).
    let ran = run_with_a_second_line(40);
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty());
    assert!(
        ran.stderr.contains(
            "show-through check: 1 side judged, 0 dropped, kept: 1 darkness show-through does \
             not account for"
        ),
        "{}",
        ran.stderr
    );
    let Document::Published { pages, .. } = ran.result.document else {
        panic!()
    };
    assert_eq!(pages, 2);
}

#[test]
fn show_through_mode_strokes_the_pixel_rule_sees_keep_the_side_through_the_guard_first() {
    // Strokes 70 grey levels below the paper: darker than 80 % of it, so
    // the pixel rule would keep the side too; the guard, which comes first,
    // keeps it.
    let ran = run_with_a_second_line(70);
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty());
    assert!(
        ran.stderr.contains(
            "show-through check: 1 side judged, 0 dropped, kept: 1 darkness show-through does \
             not account for"
        ),
        "{}",
        ran.stderr
    );
}

/// [`run_with_a_second_line`] on the sheet [`JOINT_SHEET_H`] high, which
/// the joint blank decision judges, with `--blank-check` `check`.
fn run_jointly_with_a_second_line(mark: u8, check: BlankCheck) -> Ran {
    let (front, back) = sheet_built_high(0.15, mark, false, JOINT_SHEET_H);
    let vision = FakeVision::standard();
    vision.sees(
        &front,
        900,
        JOINT_SHEET_H,
        Sees::Lines(vec!["front".to_owned()]),
    );
    vision.sees(
        &back,
        900,
        JOINT_SHEET_H,
        Sees::Lines(vec!["through the paper".to_owned(), "a note".to_owned()]),
    );
    let d = dirs();
    let mut s = show_through_settings(&d.out);
    s.blank_check = check;
    let spool = spool_with(&d.scratch, &[&front, &back], false);
    run(spool, complete(), &s, &vision)
}

#[test]
fn the_own_mark_guard_still_keeps_a_back_the_joint_decision_calls_blank() {
    // The guard's sheet 600 px high: the joint decision judges it and
    // calls the back blank (its strokes, 40 levels under the paper, are
    // lighter than the pixel rule's 80 %, as is the show-through); the
    // show-through check that the per-side path ran keeps it for them.
    let ran = run_jointly_with_a_second_line(40, BlankCheck::ShowThrough);
    assert!(
        ran.stderr
            .contains("blank check: sides 1 and 2: joint decision ("),
        "{}",
        ran.stderr
    );
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
    let back = blank_line(&ran.stderr, 2);
    for part in [
        "side 2: blank check: joint with side 1, ",
        ", blank, plain rule blank (agrees), as scanned blank, production rule blank (",
        ", Vision 5 words, 3 judged bleed-through, guard: a mark of its own, kept: vetoed by the \
         own-mark guard (darkness show-through does not account for)",
    ] {
        assert!(back.contains(part), "{part:?} in\n{back}");
    }
    let Document::Published { pages, .. } = ran.result.document else {
        panic!("{}", ran.stderr)
    };
    assert_eq!(pages, 2);
}

#[test]
fn a_jointly_blank_back_whose_words_are_all_show_through_is_dropped_as_before() {
    // Bare paper under the second line: the show-through check confirms
    // the words and the guard finds nothing, as on the per-side path.
    let ran = run_jointly_with_a_second_line(0, BlankCheck::ShowThrough);
    assert_eq!(ran.result.show_through_dropped, [2], "{}", ran.stderr);
    assert!(
        blank_line(&ran.stderr, 2)
            .ends_with(", guard: nothing of its own, dropped: blank apart from show-through"),
        "{}",
        ran.stderr
    );
}

#[test]
fn where_vision_confirms_blank_sides_any_word_keeps_a_jointly_blank_back() {
    for check in [BlankCheck::Ocr, BlankCheck::ShowThrough] {
        let ran = if check == BlankCheck::ShowThrough {
            // `show-through` with `--bleed-through keep` confirms as `ocr`.
            let (front, back) = sheet_built_high(0.15, 0, false, JOINT_SHEET_H);
            let vision = FakeVision::standard();
            vision.sees(
                &back,
                900,
                JOINT_SHEET_H,
                Sees::Lines(vec!["through the paper".to_owned()]),
            );
            let d = dirs();
            let mut s = show_through_settings(&d.out);
            s.bleed_through = crate::bleed::Setting::Keep;
            run(
                spool_with(&d.scratch, &[&front, &back], false),
                complete(),
                &s,
                &vision,
            )
        } else {
            run_jointly_with_a_second_line(0, check)
        };
        assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
        assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
        assert!(
            blank_line(&ran.stderr, 2).ends_with(", kept: vetoed by Vision (words found)"),
            "{}",
            ran.stderr
        );
    }
}

/// A spool of `sheets` show-through sheets (front, then back), and a fake
/// Vision that reads the front's word and the backs' show-through words.
fn show_through_sheets(scratch: &Scratch, sheets: usize) -> (Spool, FakeVision) {
    let (front, back) = sheet_with_show_through();
    let vision = show_through_vision(&front, &back);
    let sides: Vec<&[u8]> = (0..sheets).flat_map(|_| [&front[..], &back[..]]).collect();
    (spool_with(scratch, &sides, false), vision)
}

#[test]
fn sheets_across_a_batch_boundary_are_each_judged_and_dropped() {
    // Ten sheets: twenty sides, read in batches of CONFIRM_BATCH; every
    // back is dropped, on both sides of the boundaries, and every front
    // kept.
    let d = dirs();
    let (spool, vision) = show_through_sheets(&d.scratch, 10);
    let ran = run(spool, complete(), &show_through_settings(&d.out), &vision);
    assert_eq!(
        ran.result.show_through_dropped,
        [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
        "{}",
        ran.stderr
    );
    assert!(
        ran.stderr
            .contains("show-through check: 10 sides judged, 10 dropped\n"),
        "{}",
        ran.stderr
    );
    assert!(vision.calls() >= 20_usize.div_ceil(CONFIRM_BATCH));
    let Document::Published { pages, .. } = ran.result.document else {
        panic!("{}", ran.stderr)
    };
    assert_eq!(pages, 10);
}

#[test]
fn a_stop_during_the_last_read_of_the_check_drops_and_records_nothing() {
    let d = dirs();
    let (spool, vision) = show_through_sheets(&d.scratch, 10);
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    // The last of the three batches of the check.
    let vision = vision.stopping_on_call(&stop, 3);
    let mut s = show_through_settings(&d.out);
    s.stop = Some(&*stop);
    let ran = run(spool, complete(), &s, &vision);
    assert!(stop.load(Ordering::SeqCst));
    assert_eq!(vision.calls(), 3);
    assert_eq!(
        ran.result.document,
        Document::NotPublished(NoDocument::Deferred)
    );
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty());
    assert!(!ran.stderr.contains("show-through check"), "{}", ran.stderr);
    let SpoolFate::Kept(dir) = &ran.result.spool else {
        panic!("{:?}", ran.result.spool)
    };
    assert!(
        manifest_in(dir)
            .sides
            .iter()
            .all(|s| !s.blank && !s.show_through)
    );
}

#[test]
fn a_recogniser_that_answers_too_few_keeps_the_whole_batch() {
    // The sides as scanned: one answer short for two sides. Neither page is
    // used; the side is kept, and the pipeline reads both again.
    let (front, back) = sheet_with_show_through();
    let vision = show_through_vision(&front, &back).short_on_call(1);
    let d = dirs();
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &show_through_settings(&d.out),
        &vision,
    );
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty());
    assert!(
        ran.result
            .warnings
            .iter()
            .any(|w| w == "Vision answered 1 times for 2 sides; the sides are kept"),
        "{:?}",
        ran.result.warnings
    );
    assert!(
        ran.stderr
            .contains("show-through check: 1 side judged, 0 dropped, kept: 1 could not be judged"),
        "{}",
        ran.stderr
    );
    assert_eq!(vision.calls(), 2, "the pipeline read both sides");
    // A short answer that holds a timeout still ends the job with it.
    let (front, back) = sheet_with_show_through();
    let vision = show_through_vision_seeing(
        &front,
        Sees::TimesOut,
        &back,
        Sees::Lines(vec!["through the paper".to_owned()]),
    )
    .short_on_call(1);
    let d = dirs();
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &show_through_settings(&d.out),
        &vision,
    );
    let Document::NotPublished(NoDocument::VisionTimeout(why)) = &ran.result.document else {
        panic!("{:?}\n{}", ran.result.document, ran.stderr);
    };
    assert_eq!(
        why,
        "one of sides 1, 2: Vision did not answer within 162 s (blank-side check; tried twice)"
    );
}

#[test]
fn a_side_file_that_changed_since_vision_read_it_is_not_judged() {
    // While Vision reads the sides as scanned, the back's file changes (one
    // byte of its image data, its size kept): the show-through check reads
    // other bytes than Vision and the pixel rule did, and keeps the side.
    let (front, back) = sheet_with_show_through();
    let d = dirs();
    let spool = spool_with(&d.scratch, &[&front, &back], false);
    let file = spool.dir().join("side-0002.jpg");
    let vision = show_through_vision(&front, &back).with_hook(move |call| {
        if call == 1 {
            let mut bytes = fs::read(&file).unwrap();
            let middle = bytes.len() / 2;
            bytes[middle] ^= 0x01;
            fs::write(&file, bytes).unwrap();
        }
    });
    let ran = run(spool, complete(), &show_through_settings(&d.out), &vision);
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(
        ran.stderr
            .contains("show-through check: 1 side judged, 0 dropped, kept: 1 could not be judged"),
        "{}",
        ran.stderr
    );
}

#[test]
fn a_removed_word_whose_place_could_not_all_be_painted_keeps_the_side() {
    // A band of alternating pixels around the back's first line: its place
    // has no reliable paper colour, so the paint leaves it and the step
    // keeps its three words. The second line's two words are removed and
    // painted, and the page as painted would pass; the side is not judged.
    let (front, back) = sheet_built(0.15, 0, true);
    let pages = [
        crate::scan::testkit::vision_page(900, SHEET_H_PX, &["front"]),
        crate::scan::testkit::vision_page(900, SHEET_H_PX, &["through the paper", "a note"]),
    ];
    let cleared = show_through::clear([&front, &back], [&pages[0], &pages[1]], 300.0);
    let partly = &cleared.results[1];
    assert_eq!(partly.removed, [false, false, false, true, true]);
    assert_eq!(partly.report.kept_unpainted, 3);
    assert!(partly.painted.is_some());
    let params = crate::blank::Params::default();
    let [_, checked] =
        show_through::check_sheet([&front, &back], [&pages[0], &pages[1]], 300.0, &params);
    let check = checked.check;
    assert!(
        matches!(&check, show_through::Check::NotJudged(why) if why.contains("not all painted")),
        "{check:?}"
    );
    // So does the job.
    let vision = show_through_vision_seeing(
        &front,
        Sees::Lines(vec!["front".to_owned()]),
        &back,
        Sees::Lines(vec!["through the paper".to_owned(), "a note".to_owned()]),
    );
    let d = dirs();
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &show_through_settings(&d.out),
        &vision,
    );
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
}

#[test]
fn a_sheet_fed_the_other_way_up_has_its_front_judged_as_a_back_would_be() {
    // The show-through side scanned as the front, the printed one as the
    // back: blank apart from show-through, the front is dropped; with own
    // strokes 40 grey levels deep where nothing is behind it, the guard
    // keeps it.
    let (printed, through) = sheet_with_own_marks(0.15, 0);
    let vision = show_through_vision(&printed, &through);
    let d = dirs();
    let spool = spool_with(&d.scratch, &[&through, &printed], false);
    let ran = run(spool, complete(), &show_through_settings(&d.out), &vision);
    assert_eq!(ran.result.show_through_dropped, [1], "{}", ran.stderr);

    let (printed, marked) = sheet_with_own_marks(0.15, 40);
    let vision = show_through_vision_seeing(
        &printed,
        Sees::Lines(vec!["front".to_owned()]),
        &marked,
        Sees::Lines(vec!["through the paper".to_owned(), "a note".to_owned()]),
    );
    let d = dirs();
    let spool = spool_with(&d.scratch, &[&marked, &printed], false);
    let ran = run(spool, complete(), &show_through_settings(&d.out), &vision);
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(
        ran.stderr.contains(
            "show-through check: 1 side judged, 0 dropped, kept: 1 darkness show-through does \
             not account for"
        ),
        "{}",
        ran.stderr
    );
}

#[test]
fn a_new_attempt_records_its_own_drops_and_clears_an_earlier_attempts() {
    // The first attempt drops the back as show-through and records it, then
    // cannot publish (the output folder is read-only): the spool stays. The
    // next attempt on the same spool (as start-up recovery makes it) keeps
    // the bleed-through, so nothing is show-through and the back, on which
    // Vision reads words, is kept: its flags go.
    let (front, back) = sheet_with_show_through();
    let d = dirs();
    let spool = spool_with(&d.scratch, &[&front, &back], false);
    let dir = spool.dir().to_path_buf();
    fs::set_permissions(&d.out, fs::Permissions::from_mode(0o500)).unwrap();
    let ran = run(
        spool,
        complete(),
        &show_through_settings(&d.out),
        &show_through_vision(&front, &back),
    );
    fs::set_permissions(&d.out, fs::Permissions::from_mode(0o700)).unwrap();
    assert_eq!(ran.result.show_through_dropped, [2], "{}", ran.stderr);
    assert!(matches!(
        ran.result.document,
        Document::NotPublished(NoDocument::Failed(_))
    ));
    let flags = |m: &Manifest| -> Vec<(bool, bool)> {
        m.sides.iter().map(|s| (s.blank, s.show_through)).collect()
    };
    assert_eq!(flags(&manifest_in(&dir)), [(false, false), (true, true)]);

    let spool = Spool::open(&dir, crate::spool::test_limits()).unwrap();
    let mut s = show_through_settings(&d.out);
    s.bleed_through = crate::bleed::Setting::Keep;
    let ran = run(spool, complete(), &s, &show_through_vision(&front, &back));
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty());
    let Document::Published { pages, .. } = ran.result.document else {
        panic!("{:?}\n{}", ran.result.document, ran.stderr)
    };
    assert_eq!(pages, 2);
    assert_eq!(flags(&manifest_in(&dir)), [(false, false), (false, false)]);
}

#[test]
fn a_side_without_a_partner_is_not_judged_and_is_kept() {
    // The back alone, as the front of a sheet of its own.
    let (_, back) = sheet_with_show_through();
    let vision = show_through_vision(&[], &back);
    let d = dirs();
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B, &back], false);
    let ran = run(spool, complete(), &show_through_settings(&d.out), &vision);
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty());
    assert!(!ran.stderr.contains("show-through check"), "{}", ran.stderr);
}

#[test]
fn a_sheet_that_cannot_be_told_is_not_judged_and_is_kept() {
    let (front, back) = sheet_with_show_through();
    let vision = show_through_vision(&front, &back);
    let d = dirs();
    let spool = spool_with(&d.scratch, &[&front, &back], false);
    // The manifest says the back is the front of a second sheet: no sheet
    // pairs.
    let dir = spool.dir().to_path_buf();
    drop(spool);
    let mut manifest = manifest_in(&dir);
    manifest.sides[1].sheet = 2;
    manifest.sides[1].face = Side::A;
    fs::write(dir.join(MANIFEST_NAME), manifest.to_json()).unwrap();
    let spool = Spool::open(&dir, crate::spool::test_limits()).unwrap();
    let ran = run(spool, complete(), &show_through_settings(&d.out), &vision);
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty());
    assert!(!ran.stderr.contains("show-through check"), "{}", ran.stderr);
}

#[test]
fn a_failed_vision_read_of_either_side_keeps_the_side() {
    let (front, back) = sheet_with_show_through();
    // The partner cannot be read: the side is not judged.
    let back_words = || Sees::Lines(vec!["through the paper".to_owned()]);
    let vision = show_through_vision_seeing(&front, Sees::Fails, &back, back_words());
    let d = dirs();
    let spool = spool_with(&d.scratch, &[&front, &back], false);
    let ran = run(spool, complete(), &show_through_settings(&d.out), &vision);
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(
        ran.stderr
            .contains("show-through check: 1 side judged, 0 dropped, kept: 1 could not be judged"),
        "{}",
        ran.stderr
    );
    // The side itself cannot be read: it is kept, and said so.
    let vision = show_through_vision_seeing(
        &front,
        Sees::Lines(vec!["front".to_owned()]),
        &back,
        Sees::Fails,
    );
    let d = dirs();
    let spool = spool_with(&d.scratch, &[&front, &back], false);
    let ran = run(spool, complete(), &show_through_settings(&d.out), &vision);
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty());
    assert!(
        ran.result
            .warnings
            .iter()
            .any(|w| w == "side 2: Vision could not confirm the blank side; the side is kept"),
        "{:?}",
        ran.result.warnings
    );
}

#[test]
fn with_bleed_through_kept_show_through_mode_drops_no_show_through() {
    let (front, back) = sheet_with_show_through();
    let vision = show_through_vision(&front, &back);
    let d = dirs();
    let mut s = show_through_settings(&d.out);
    s.bleed_through = crate::bleed::Setting::Keep;
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &s,
        &vision,
    );
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty());
    assert!(!ran.stderr.contains("show-through check"), "{}", ran.stderr);
    // As `ocr`: the candidate is read in the blank check, and not again.
    assert_eq!(vision.images_asked(), 2);
    assert!(vision.was_asked_about(&front));
}

/// What the blank check did in a run: the sides dropped as blank and as
/// show-through, the pages of the document, and what Vision was asked.
fn blank_check_outcome(
    ran: &Ran,
    vision: &FakeVision,
) -> (Vec<usize>, Vec<usize>, usize, usize, usize) {
    let Document::Published { pages, .. } = ran.result.document else {
        panic!("{:?}\n{}", ran.result.document, ran.stderr)
    };
    assert!(
        !ran.stderr.contains("show-through check"),
        "no side was judged: {}",
        ran.stderr
    );
    (
        ran.result.blank_dropped.clone(),
        ran.result.show_through_dropped.clone(),
        pages,
        vision.calls(),
        vision.images_asked(),
    )
}

/// A job the show-through rule cannot judge: its sides, whether it is
/// duplex, its `--bleed-through`, and the sides it drops as blank.
type UnjudgedJob<'a> = (&'a [&'a [u8]], bool, crate::bleed::Setting, &'a [usize]);

#[test]
fn a_side_the_show_through_rule_cannot_judge_is_judged_exactly_as_under_ocr() {
    use crate::bleed::Setting::{Keep, Remove};
    // `show-through` needs a partner on the sheet and `--bleed-through
    // remove`. Without them a pixel-blank side is dropped only if Vision
    // finds no word on it (never kept for other reasons, never dropped for
    // show-through), as under `ocr`: the same sides dropped, the same
    // document, the same Vision calls.
    let (front, back) = sheet_with_show_through();
    let words = |vision: &FakeVision| {
        vision.sees(&front, 900, SHEET_H, Sees::Lines(vec!["front".to_owned()]));
        vision.sees(
            &back,
            900,
            SHEET_H,
            Sees::Lines(vec!["through the paper".to_owned()]),
        );
    };
    let cases: [UnjudgedJob; 6] = [
        // A single-sided job: every side its sheet's only face.
        (&[TEXT_A, BLANK, &back], false, Remove, &[2]),
        (&[&front, &back, BLANK], false, Remove, &[3]),
        // An unpaired side after a sheet of two pages.
        (&[TEXT_A, TEXT_B, BLANK], true, Remove, &[3]),
        (&[TEXT_A, TEXT_B, &back], true, Remove, &[]),
        // `--bleed-through keep`: sheets are not paired.
        (&[&front, &back], true, Keep, &[]),
        (&[TEXT_A, BLANK], true, Keep, &[2]),
    ];
    for (k, (sides, duplex, bleed_through, dropped)) in cases.into_iter().enumerate() {
        let mut outcomes = Vec::new();
        for mode in [BlankCheck::ShowThrough, BlankCheck::Ocr] {
            let d = dirs();
            let vision = FakeVision::standard();
            words(&vision);
            let spool = if duplex {
                spool_with(&d.scratch, sides, false)
            } else {
                simplex_spool(&d.scratch, sides)
            };
            let mut s = show_through_settings(&d.out);
            s.blank_check = mode;
            s.bleed_through = bleed_through;
            let ran = run(spool, complete(), &s, &vision);
            let outcome = blank_check_outcome(&ran, &vision);
            assert_eq!(outcome.0, dropped, "case {k}, {mode:?}: {}", ran.stderr);
            assert!(outcome.1.is_empty(), "case {k}, {mode:?}: {}", ran.stderr);
            outcomes.push(outcome);
        }
        assert_eq!(outcomes[0], outcomes[1], "case {k}");
    }
}

#[test]
fn a_stop_during_the_blank_check_drops_nothing_as_show_through() {
    let (front, back) = sheet_with_show_through();
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let vision = show_through_vision(&front, &back).stopping(&stop);
    let d = dirs();
    let mut s = show_through_settings(&d.out);
    s.stop = Some(&*stop);
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &s,
        &vision,
    );
    assert!(stop.load(Ordering::SeqCst));
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert_eq!(
        ran.result.document,
        Document::NotPublished(NoDocument::Deferred)
    );
    assert!(!ran.stderr.contains("show-through check"), "{}", ran.stderr);
}

#[test]
fn a_stop_between_blank_confirmation_batches_reads_no_more() {
    // More blank candidates than one confirmation batch; the stop is asked
    // for while Vision reads the first.
    let d = dirs();
    let sides: Vec<&[u8]> = std::iter::once(TEXT_A)
        .chain(std::iter::repeat_n(BLANK, CONFIRM_BATCH + 2))
        .collect();
    let spool = spool_with(&d.scratch, &sides, false);
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let vision = FakeVision::standard().stopping(&stop);
    let mut s = settings(&d.out);
    s.stop = Some(&*stop);
    let ran = run(spool, complete(), &s, &vision);
    assert!(stop.load(Ordering::SeqCst));
    // One batch of candidates was read; the rest were not.
    assert!(
        vision.images_asked() <= CONFIRM_BATCH,
        "{} images read",
        vision.images_asked()
    );
    assert!(ran.result.blank_dropped.len() <= CONFIRM_BATCH);
}

#[test]
fn a_duplex_job_pairs_its_sheets_and_says_which_it_could_not() {
    let vision = FakeVision::standard();
    // Two sheets, the second without its back: the first pairs, the second
    // is counted.
    let d = dirs();
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B, TEXT_A], false);
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    assert!(
        ran.stderr
            .contains("bleed-through: 1 sheet not checked (one face only)"),
        "{}",
        ran.stderr
    );
    // With `keep` nothing is paired and nothing said.
    let d = dirs();
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B, TEXT_A], false);
    let mut keep = settings(&d.out);
    keep.bleed_through = crate::bleed::Setting::Keep;
    let ran = run(spool, complete(), &keep, &vision);
    assert!(!ran.stderr.contains("bleed-through"), "{}", ran.stderr);
}

#[test]
fn a_blank_candidate_whose_other_side_was_not_scanned_is_kept_if_vision_finds_words() {
    // The back alone: no front to explain its words.
    let (_, back) = sheet_with_show_through();
    let vision = FakeVision::standard();
    vision.sees(
        &back,
        900,
        SHEET_H,
        Sees::Lines(vec!["through the paper".to_owned()]),
    );
    let d = dirs();
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B, &back], false);
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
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
    // One batch for the pages, and one more for the one page (the pencil
    // marks, with no text) that has too little text to tell which way is
    // up: it is looked at once more, upside down.
    assert_eq!(vision.images_asked(), 4);
    assert_eq!(vision.calls(), 2);
    // With orientation off, once per page.
    let d = dirs();
    let mut settings = settings(&d.out);
    settings.orientation = crate::orient::Setting::Off;
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B, PENCIL], false);
    run(spool, complete(), &settings, &vision);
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

#[test]
fn a_page_read_that_timed_out_fails_the_job_with_its_own_status_and_keeps_the_attempt() {
    let d = dirs();
    let vision = FakeVision::new();
    vision.sees(
        TEXT_A,
        900,
        360,
        Sees::Lines(vec!["hello there".to_owned()]),
    );
    vision.sees(TEXT_B, 1275, 2100, Sees::TimesOut);
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B], false);
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    let Document::NotPublished(NoDocument::VisionTimeout(why)) = &ran.result.document else {
        panic!("{:?}\n{}", ran.result.document, ran.stderr);
    };
    assert_eq!(
        why,
        "page 2: Vision did not answer within 162 s (first read of the page; tried twice)"
    );
    assert_eq!(
        ran.result.exit_code(),
        crate::scan::outcome::EXIT_VISION_TIMEOUT
    );
    assert!(!ran.result.is_finished(), "a failed job");
    assert!(d.out_names().is_empty(), "nothing published");
    let SpoolFate::Kept(dir) = &ran.result.spool else {
        panic!("the spool is kept");
    };
    // The job stays open for start-up recovery, and its attempt stays
    // counted: the program ends after a stuck read, as if it had died.
    let manifest = manifest_in(dir);
    assert_eq!(manifest.state, crate::spool::JobState::Open);
    assert_eq!(manifest.attempts, 1);
    assert!(
        ran.stderr
            .contains("could not publish: page 2: Vision did not answer")
    );
}

#[test]
fn a_blank_check_that_timed_out_fails_the_job_naming_the_side_and_the_read() {
    let d = dirs();
    let vision = FakeVision::new();
    vision.sees(BLANK, 1275, 2100, Sees::TimesOut);
    let spool = spool_with(&d.scratch, &[TEXT_A, BLANK], false);
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    let Document::NotPublished(NoDocument::VisionTimeout(why)) = &ran.result.document else {
        panic!("{:?}\n{}", ran.result.document, ran.stderr);
    };
    assert_eq!(
        why,
        "side 2: Vision did not answer within 162 s (blank-side check; tried twice)"
    );
    assert_eq!(vision.calls(), 1, "the pages were not read after it");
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
        feed: None,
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
            incomplete: true,
            model_named: false,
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
    assert_eq!(d.out_names(), ["2026-12-06 Electric bill (incomplete).pdf"]);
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
        feed: None,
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
    assert_eq!(path, d.out.join(format!("{STEM}-1.pdf")));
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
    assert_eq!(d.out_names(), ["2026-12-06 Electric bill.pdf"]);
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

// ---- model-written names (--name-model) ------------------------------------------------------------------------

/// Run a job whose first page is [`TEXT_A`] with `namer` as the title model.
fn run_titled(d: &Dirs, namer: &NameModel, sides: &[&[u8]], acquired: Acquired) -> Ran {
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, sides, false);
    let mut s = settings(&d.out);
    s.name_model = Some(namer);
    run(spool, acquired, &s, &vision)
}

#[test]
fn a_model_title_names_the_file_with_the_scan_date() {
    let d = dirs();
    let model = Scripted::titling("Acme Electric Bill");
    let namer = model.namer();
    let ran = run_titled(&d, &namer, &[TEXT_A], complete());
    // The scan date is 2026-12-06 14:30 local, whatever the UTC date.
    assert_eq!(d.out_names(), ["2026-12-06 Acme Electric Bill.pdf"]);
    assert!(matches!(
        ran.result.document,
        Document::Published {
            incomplete: false,
            ..
        }
    ));
    assert_eq!(model.calls(), 1);
    assert!(ran.stderr.contains("name: model"), "{}", ran.stderr);
}

#[test]
fn the_model_gets_the_first_kept_pages_text_only() {
    const SECOND: &str = "SENTINELTWO appears only on the second page";
    let d = dirs();
    let vision = FakeVision::new();
    vision.sees(
        TEXT_A,
        900,
        360,
        Sees::Lines(vec![
            "SENTINELONE Bank statement for your savings account".to_owned(),
            "Account 1234 5678 9012 closes on 12/31/2026".to_owned(),
        ]),
    );
    vision.sees(TEXT_B, 1275, 2100, Sees::Lines(vec![SECOND.to_owned()]));
    let model = Scripted::titling("Bank Statement");
    let namer = model.namer();
    // A reader takes no picture, whatever the input setting: none is written.
    assert!(!namer.wants_image());
    // A blank side first: the first kept page is TEXT_A.
    let spool = spool_with(&d.scratch, &[BLANK, TEXT_A, TEXT_B], false);
    let mut s = settings(&d.out);
    s.name_model = Some(&namer);
    let _ = run(spool, complete(), &s, &vision);
    let seen = model.seen();
    assert_eq!(seen.len(), 1);
    assert!(seen[0].text.contains("SENTINELONE"), "{}", seen[0].text);
    assert!(!seen[0].text.contains("SENTINELTWO"), "{}", seen[0].text);
    assert!(!seen[0].system.contains("SENTINEL"));
    assert_eq!(seen[0].images, 0, "no image is sent");
    // The account number, the date and the word are all kept.
    assert!(seen[0].text.contains("1234 5678 9012"), "{}", seen[0].text);
    assert!(seen[0].text.contains("12/31/2026"), "{}", seen[0].text);
    assert_eq!(d.out_names(), ["2026-12-06 Bank Statement.pdf"]);
}

#[test]
fn every_failure_falls_back_to_the_default_name_and_logs_only_its_category() {
    use crate::reader::ReadError;
    let cases: Vec<(Result<String, ReadError>, &str)> = vec![
        (
            Err(ReadError::Timeout(std::time::Duration::from_secs(30))),
            "timeout",
        ),
        (
            Err(ReadError::Transport("ZEBRAFISHERR refused".to_owned())),
            "model error",
        ),
        (Ok("ZEBRAFISHANSWER not json".to_owned()), "invalid answer"),
        (Ok("{\"title\":\"  \"}".to_owned()), "empty title"),
        (
            Ok("{\"title\":\"ZEBRAFISHTITLE from <shop>\"}".to_owned()),
            "rejected title: angle brackets",
        ),
    ];
    for (reply, category) in cases {
        let d = dirs();
        let model = Scripted::new(vec![reply]);
        let namer = model.namer();
        let ran = run_titled(&d, &namer, &[TEXT_A], complete());
        assert_eq!(d.out_names(), [format!("{STEM}.pdf")], "{category}");
        // The category, then the rule of a rejected title and the counts.
        assert!(
            ran.stderr.contains(&format!("name: default ({category}")),
            "{category}: {}",
            ran.stderr
        );
        assert!(
            ran.stderr.contains("sent page 1 of 1, "),
            "{category}: {}",
            ran.stderr
        );
        assert!(!ran.stderr.contains("ZEBRAFISH"), "{}", ran.stderr);
        assert_eq!(model.calls(), 1, "one attempt, no retry");
    }
}

#[test]
fn the_apple_model_names_the_file() {
    use crate::namegen::testkit::FakeBridge;
    let d = dirs();
    let bridge = FakeBridge::titling("Acme Electric Bill");
    let namer = bridge.namer();
    let ran = run_titled(&d, &namer, &[TEXT_A], complete());
    assert_eq!(d.out_names(), ["2026-12-06 Acme Electric Bill.pdf"]);
    assert_eq!(bridge.calls(), 1);
    assert!(ran.stderr.contains("name: model"), "{}", ran.stderr);
    // The first page's picture went with the text, by default.
    assert!(bridge.seen()[0].image.is_some());
    assert!(ran.stderr.contains("; picture: sent;"), "{}", ran.stderr);
}

#[test]
fn by_default_a_mac_or_helper_without_pictures_still_names_from_the_text() {
    use crate::namegen::apple::{Availability, BridgeError};
    use crate::namegen::testkit::{FakeBridge, answer};
    for (error, logged) in [
        (
            BridgeError::ImageUnsupported,
            "; picture: not used (the model cannot take a picture here), text only;",
        ),
        (
            BridgeError::ImageNotAttached,
            "; picture: not used (the helper did not confirm the picture), text only;",
        ),
    ] {
        let d = dirs();
        let bridge = FakeBridge::new(
            Availability::Available {
                context_tokens: 8192,
            },
            vec![Err(error), Ok(answer("Acme Electric Bill"))],
        );
        let namer = bridge.namer();
        let ran = run_titled(&d, &namer, &[TEXT_A], complete());
        assert_eq!(d.out_names(), ["2026-12-06 Acme Electric Bill.pdf"]);
        let seen = bridge.seen();
        assert_eq!(seen.len(), 2, "{logged}");
        assert!(seen[0].image.is_some(), "{logged}");
        assert_eq!(seen[1].image, None, "{logged}");
        // The fallback is a category in the log line, with counts only.
        assert!(ran.stderr.contains("name: model ("), "{}", ran.stderr);
        assert!(ran.stderr.contains(logged), "{logged}: {}", ran.stderr);
        assert!(!ran.stderr.contains("ZEBRAFISH"), "{}", ran.stderr);
        assert!(!ran.stderr.contains("Acme"), "{}", ran.stderr);
        // A fallback is no outage: the next document asks again.
        assert!(!namer.rests(), "{logged}");
    }
}

#[test]
fn with_text_input_no_picture_is_written_or_sent() {
    use crate::namegen::testkit::FakeBridge;
    use crate::namegen::{InputMode, NameInput};
    let d = dirs();
    let bridge = FakeBridge::titling("Acme Electric Bill");
    let namer = bridge
        .namer()
        .with_input(NameInput::from_setting(InputMode::Text));
    let ran = run_titled(&d, &namer, &[TEXT_A], complete());
    assert_eq!(d.out_names(), ["2026-12-06 Acme Electric Bill.pdf"]);
    assert_eq!(bridge.seen()[0].image, None);
    assert!(!ran.stderr.contains("picture"), "{}", ran.stderr);
}

#[test]
fn by_default_the_first_kept_page_goes_to_the_apple_model_and_is_deleted() {
    use crate::namegen::testkit::FakeBridge;
    let d = dirs();
    let bridge = FakeBridge::titling("Acme Electric Bill");
    let namer = bridge.namer();
    // A blank side first: the picture is of the first kept page.
    let ran = run_titled(&d, &namer, &[BLANK, TEXT_A], complete());
    assert_eq!(d.out_names(), ["2026-12-06 Acme Electric Bill.pdf"]);
    let seen = bridge.seen();
    assert_eq!(seen.len(), 1);
    let picture = seen[0].image.clone().expect("a picture was sent");
    assert_eq!(
        picture.file_name().and_then(|n| n.to_str()),
        Some(crate::spool::NAME_IMAGE)
    );
    // It was the first kept side's bytes while the model was asked ...
    assert_eq!(seen[0].image_bytes, Some(TEXT_A.len() as u64));
    // ... and is gone once naming ended.
    assert!(!picture.exists());
    assert!(ran.stderr.contains("; picture: sent;"), "{}", ran.stderr);
}

#[test]
fn an_unavailable_apple_model_still_publishes_under_the_default_name() {
    use crate::namegen::apple::{BridgeError, Unavailable};
    use crate::namegen::testkit::FakeBridge;
    let cases = [
        (
            FakeBridge::unavailable(&Unavailable::AppleIntelligenceNotEnabled),
            "name: default (model unavailable: Apple Intelligence is turned off",
        ),
        (
            FakeBridge::unavailable(&Unavailable::NotBuilt(
                crate::namegen::apple::NotBuilt::Failed,
            )),
            "name: default (model unavailable: this scand was built without",
        ),
        (
            FakeBridge::unavailable(&Unavailable::Missing(std::path::PathBuf::from(
                "/opt/scand/scand-apple-name",
            ))),
            "name: default (model unavailable: the Apple model helper is not installed beside scand",
        ),
        (
            FakeBridge::failing(BridgeError::Refused),
            "name: default (model refused; sent page 1 of 1, ",
        ),
        (
            FakeBridge::failing(BridgeError::Context),
            "name: default (text too long for the model; sent page 1 of 1, ",
        ),
        (
            FakeBridge::failing(BridgeError::Timeout(std::time::Duration::from_secs(30))),
            "name: default (timeout: timed out after 30 s; the model is not asked again for 10 minutes; sent page 1 of 1, ",
        ),
        (
            FakeBridge::failing(BridgeError::Failed),
            "name: default (model error; sent page 1 of 1, ",
        ),
        (
            FakeBridge::failing(BridgeError::Protocol(crate::namegen::apple::Fault::NotJson)),
            "name: default (model error: the Apple model helper failed: its answer is not a JSON object; the model is not asked again for 10 minutes; sent page 1 of 1, ",
        ),
    ];
    for (bridge, logged) in cases {
        let d = dirs();
        // The text alone: a declined request with the picture is asked
        // again with the text (image_tests.rs, and the fallback test above).
        let namer = bridge
            .namer()
            .with_input(crate::namegen::NameInput::from_setting(
                crate::namegen::InputMode::Text,
            ));
        let ran = run_titled(&d, &namer, &[TEXT_A], complete());
        assert_eq!(d.out_names(), [format!("{STEM}.pdf")], "{logged}");
        assert!(
            matches!(
                ran.result.document,
                Document::Published {
                    incomplete: false,
                    ..
                }
            ),
            "{logged}"
        );
        assert!(ran.stderr.contains(logged), "{logged}: {}", ran.stderr);
        assert!(!ran.stderr.contains("ZEBRAFISH"), "{}", ran.stderr);
        assert_eq!(bridge.calls(), 1, "one attempt, no retry");
    }
}

#[test]
fn an_apple_title_rejected_from_the_first_page_is_asked_again_with_the_next() {
    use crate::namegen::apple::Availability;
    use crate::namegen::testkit::{FakeBridge, answer};
    let d = dirs();
    let vision = FakeVision::new();
    vision.sees(
        TEXT_A,
        900,
        360,
        Sees::Lines(vec![
            "ZEBRAFISHONE Acme Electric statement of your account for the month of November"
                .to_owned(),
        ]),
    );
    vision.sees(
        TEXT_B,
        1275,
        2100,
        Sees::Lines(vec!["ZEBRAFISHTWO usage and charges".to_owned()]),
    );
    // A copied placeholder refuses the first title.
    let bridge = FakeBridge::new(
        Availability::Available {
            context_tokens: 8192,
        },
        vec![
            Ok(answer("Statement from &lt;ZEBRAFISH&gt;")),
            Ok(answer("Title: Statement\nSource: Acme Electric")),
        ],
    );
    let namer = bridge.namer();
    let spool = spool_with(&d.scratch, &[TEXT_A, TEXT_B], false);
    let mut s = settings(&d.out);
    s.name_model = Some(&namer);
    let ran = run(spool, complete(), &s, &vision);
    assert_eq!(
        d.out_names(),
        ["2026-12-06 Acme Electric - Statement.pdf"],
        "{}",
        ran.stderr
    );
    let seen = bridge.seen();
    assert_eq!(seen.len(), 2);
    assert!(!seen[0].text.contains("ZEBRAFISHTWO"), "{}", seen[0].text);
    assert!(seen[1].text.contains("ZEBRAFISHONE"), "{}", seen[1].text);
    assert!(seen[1].text.contains("ZEBRAFISHTWO"), "{}", seen[1].text);
    // Both attempts carried the first page's picture (the default).
    assert!(seen.iter().all(|request| request.image.is_some()));
    assert!(
        ran.stderr.contains(
            "name: model (sent pages 1 and 2 of 2, 125 characters, 600 tokens; picture: sent; \
             second attempt, page 1 alone failed: rejected title: angle brackets; source: kept, \
             13 characters; title: 9 characters, generic)"
        ),
        "{}",
        ran.stderr
    );
    assert!(!ran.stderr.contains("ZEBRAFISH"), "{}", ran.stderr);
    assert!(!ran.stderr.contains("Acme"), "{}", ran.stderr);
}

#[test]
fn an_apple_title_over_the_limit_is_shortened_by_a_second_request() {
    use crate::namegen::testkit::FakeBridge;
    let d = dirs();
    let vision = FakeVision::new();
    vision.sees(
        TEXT_A,
        900,
        360,
        Sees::Lines(vec![
            "ZEBRAFISH Acme Electric statement of your account for the month of November"
                .to_owned(),
        ]),
    );
    let long = "Statement of Your Electricity Account for the Month of November and the Charges \
                of ZEBRAFISH";
    let bridge = FakeBridge::new(
        crate::namegen::apple::Availability::Available {
            context_tokens: 8192,
        },
        vec![
            Ok(crate::namegen::testkit::answer(&format!(
                "Title: {long}\nSource: ZEBRAFISH Acme Electric"
            ))),
            Ok(crate::namegen::testkit::answer(
                "Electricity Account Statement for November",
            )),
        ],
    );
    let namer = bridge.namer();
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let mut s = settings(&d.out);
    s.name_model = Some(&namer);
    let ran = run(spool, complete(), &s, &vision);
    // The title was over the limit: shortened, and the source does not fit
    // beside the shorter title.
    assert_eq!(
        d.out_names(),
        ["2026-12-06 Electricity Account Statement for November.pdf"],
        "{}",
        ran.stderr
    );
    assert_eq!(bridge.calls(), 2);
    assert!(
        ran.stderr.contains(
            "; source: left out, 23 characters (over 45 characters beside the title); title: 92 \
             to 42 characters, shortening call: accepted)"
        ),
        "{}",
        ran.stderr
    );
    assert!(
        ran.stderr.contains("name: model (sent page 1 of 1, "),
        "{}",
        ran.stderr
    );
    assert!(!ran.stderr.contains("ZEBRAFISH"), "{}", ran.stderr);
}

#[test]
fn an_explicit_name_wins_and_no_model_is_called() {
    let d = dirs();
    let vision = FakeVision::standard();
    let model = Scripted::titling("Ignored");
    let namer = model.namer();
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let mut s = settings(&d.out);
    s.name = Some("Mine");
    s.name_model = Some(&namer);
    let ran = run(spool, complete(), &s, &vision);
    assert_eq!(d.out_names(), ["Mine.pdf"]);
    assert_eq!(model.calls(), 0);
    assert!(!ran.stderr.contains("name:"), "{}", ran.stderr);
}

#[test]
fn a_first_page_of_fewer_than_five_words_makes_no_call() {
    let d = dirs();
    let vision = FakeVision::new();
    vision.sees(
        TEXT_A,
        900,
        360,
        Sees::Lines(vec!["Two words".to_owned(), "and two".to_owned()]),
    );
    let model = Scripted::titling("Never Used");
    let namer = model.namer();
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let mut s = settings(&d.out);
    s.name_model = Some(&namer);
    let ran = run(spool, complete(), &s, &vision);
    assert_eq!(model.calls(), 0);
    assert_eq!(d.out_names(), [format!("{STEM}.pdf")]);
    assert!(
        ran.stderr.contains("name: default (too little text)"),
        "{}",
        ran.stderr
    );
}

#[test]
fn no_model_configured_changes_nothing() {
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    assert_eq!(d.out_names(), [format!("{STEM}.pdf")]);
    assert!(!ran.stderr.contains("name:"), "{}", ran.stderr);
}

#[test]
fn the_incomplete_suffix_follows_a_model_title() {
    let d = dirs();
    let model = Scripted::titling("Acme Electric Bill");
    let namer = model.namer();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A], true);
    let mut s = settings(&d.out);
    s.name_model = Some(&namer);
    let ran = run(spool, failed(Failure::Stalled), &s, &vision);
    assert_eq!(
        d.out_names(),
        ["2026-12-06 Acme Electric Bill (incomplete).pdf"]
    );
    assert!(matches!(
        ran.result.document,
        Document::Published {
            incomplete: true,
            ..
        }
    ));
}

#[test]
fn a_taken_model_name_is_numbered_and_the_other_file_is_untouched() {
    let d = dirs();
    let taken = d.out.join("2026-12-06 Acme Electric Bill.pdf");
    fs::write(&taken, b"mine").unwrap();
    let model = Scripted::titling("Acme Electric Bill");
    let namer = model.namer();
    let ran = run_titled(&d, &namer, &[TEXT_A], complete());
    assert_eq!(fs::read(&taken).unwrap(), b"mine");
    let Document::Published { path, .. } = ran.result.document else {
        panic!()
    };
    assert_eq!(path, d.out.join("2026-12-06 Acme Electric Bill-1.pdf"));
}

#[test]
fn a_readers_and_apples_source_and_title_make_the_same_name() {
    use crate::namegen::testkit::FakeBridge;
    // A reader model (`claude:` and the like) answers JSON; Apple's two
    // lines. The page prints the source, `Café Roma`.
    let reader = Scripted::answering(r#"{"title":"Invoice","source":"Café Roma"}"#);
    let apple = FakeBridge::titling("Title: Invoice\nSource: Caf\u{e9} Roma");
    for namer in [reader.namer(), apple.namer()] {
        let d = dirs();
        let ran = run_titled(&d, &namer, &[TEXT_A], complete());
        assert_eq!(
            d.out_names(),
            ["2026-12-06 Caf\u{e9} Roma - Invoice.pdf"],
            "{}",
            ran.stderr
        );
        assert!(
            ran.stderr
                .contains("; source: kept, 9 characters; title: 7 characters, generic)"),
            "{}",
            ran.stderr
        );
        assert!(!ran.stderr.contains("Roma"), "{}", ran.stderr);
        assert!(!ran.stderr.contains("Invoice -"), "{}", ran.stderr);
    }
}

#[test]
fn a_taken_name_at_the_namers_limit_keeps_its_source_beside_its_number() {
    // 9 + 3 + 33: the namer's whole 45 characters, well within the file
    // name's 80, so `-1` takes nothing from the source or the title.
    let title = "Invoice for Catering Services Tab";
    assert_eq!(title.chars().count(), 33);
    let d = dirs();
    let taken = d
        .out
        .join(format!("2026-12-06 Caf\u{e9} Roma - {title}.pdf"));
    assert_eq!(
        taken.file_name().unwrap().to_string_lossy().chars().count(),
        11 + crate::scan::name::DESCRIPTION_SOFT + 4
    );
    fs::write(&taken, b"mine").unwrap();
    let model = Scripted::answering(
        &serde_json::json!({ "title": title, "source": "Caf\u{e9} Roma" }).to_string(),
    );
    let namer = model.namer();
    let ran = run_titled(&d, &namer, &[TEXT_A], complete());
    assert_eq!(fs::read(&taken).unwrap(), b"mine");
    let path = published_path(&ran);
    assert_eq!(
        path,
        d.out
            .join(format!("2026-12-06 Caf\u{e9} Roma - {title}-1.pdf"))
    );
    // The log line holds the fit of the first name tried, and no path holds
    // the words.
    assert!(
        ran.stderr
            .contains("; source: kept, 9 characters; title: 33 characters)"),
        "{}",
        ran.stderr
    );
    for secret in ["Roma", "Catering"] {
        assert!(!ran.stderr.contains(secret), "{secret}: {}", ran.stderr);
    }
}

#[test]
fn many_taken_names_keep_every_message_free_of_the_title() {
    let d = dirs();
    let title = "Acme Electric Bill";
    for n in 0..30 {
        let file = crate::scan::name::file_name(
            &RecordedName {
                base: title.to_owned(),
                source: NameSource::Model,
                document_source: None,
            },
            crate::scan::name::local_now(),
            false,
            n,
        );
        // The names the publish step tries, on the scan's day.
        let file = format!("2026-12-06{}", &file["2026-12-06".len()..]);
        fs::write(d.out.join(file), b"mine").unwrap();
    }
    let model = Scripted::titling(title);
    let namer = model.namer();
    let ran = run_titled(&d, &namer, &[TEXT_A], complete());
    assert_eq!(
        published_path(&ran),
        d.out.join("2026-12-06 Acme Electric Bill-30.pdf")
    );
    for secret in ["Acme", "Electric"] {
        assert!(!ran.stderr.contains(secret), "{secret}: {}", ran.stderr);
    }
}

#[test]
fn a_job_with_a_recorded_name_publishes_under_exactly_that_name_and_never_asks_the_model() {
    // Descriptions that end the way a numbered or incomplete file name does
    // are kept whole: the recorded description is used exactly, not
    // re-derived from a path.
    for base in ["Recorded Title", "Minutes-1", "Draft (incomplete)"] {
        let d = dirs();
        let vision = FakeVision::standard();
        let model = Scripted::titling("A Different Title");
        let namer = model.namer();
        let mut spool = spool_with(&d.scratch, &[TEXT_A], false);
        spool
            .set_name(RecordedName {
                base: base.to_owned(),
                source: NameSource::Model,
                document_source: None,
            })
            .unwrap();
        let mut s = settings(&d.out);
        s.name_model = Some(&namer);
        let ran = run(spool, complete(), &s, &vision);
        assert_eq!(model.calls(), 0, "{base}");
        assert_eq!(d.out_names(), [format!("2026-12-06 {base}.pdf")], "{base}");
        assert!(ran.stderr.contains("name: recorded"), "{}", ran.stderr);
        assert!(!ran.stderr.contains(base), "{base}: {}", ran.stderr);
        assert!(matches!(
            ran.result.document,
            Document::Published {
                model_named: true,
                ..
            }
        ));
    }
}

#[test]
fn a_recorded_name_of_an_incomplete_job_gets_one_suffix() {
    let d = dirs();
    let vision = FakeVision::standard();
    let model = Scripted::titling("Not Used");
    let namer = model.namer();
    let mut spool = spool_with(&d.scratch, &[TEXT_A], true);
    spool
        .set_name(RecordedName {
            base: "Recorded Title".to_owned(),
            source: NameSource::Model,
            document_source: None,
        })
        .unwrap();
    let mut s = settings(&d.out);
    s.name_model = Some(&namer);
    let _ = run(spool, failed(Failure::Stalled), &s, &vision);
    assert_eq!(model.calls(), 0);
    assert_eq!(
        d.out_names(),
        ["2026-12-06 Recorded Title (incomplete).pdf"]
    );
}

#[test]
fn the_chosen_name_and_its_source_are_recorded_before_anything_is_staged() {
    // A crash right after the intent is recorded: the staging file is left
    // in the output folder (as a real crash would leave it) and the
    // manifest holds the name and its source.
    use crate::publish::fault::{self, Point};
    const TITLE: &str = "ZEBRAFISHTITLE Statement";
    let d = dirs();
    let model = Scripted::titling(TITLE);
    let namer = model.namer();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let dir = spool.dir().to_path_buf();
    let mut s = settings(&d.out);
    s.name_model = Some(&namer);
    fault::reset();
    fault::crash_at(Point::IntentRecorded, 0);
    let crashed = fault::crashes(|| {
        let _ = run(spool, complete(), &s, &vision);
    });
    fault::reset();
    assert!(crashed);
    let recorded = manifest_in(&dir).name.expect("the name is recorded");
    assert_eq!(recorded.base, TITLE);
    assert_eq!(recorded.source, NameSource::Model);
    // The staging file is there, named after the job, never the title.
    let staged = d.out_names();
    assert_eq!(staged.len(), 1, "{staged:?}");
    assert!(staged[0].starts_with(".job-1"), "{staged:?}");
    assert!(!staged[0].contains("ZEBRAFISH"), "{staged:?}");
}

#[test]
fn a_stop_that_arrives_during_naming_stages_nothing() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    let d = dirs();
    let model = Scripted::titling("Acme Electric Bill");
    let stop = Arc::new(AtomicBool::new(false));
    model.raising(Arc::clone(&stop));
    let namer = model.namer();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let dir = spool.dir().to_path_buf();
    let mut s = settings(&d.out);
    s.name_model = Some(&namer);
    s.stop = Some(&stop);
    let ran = run(spool, complete(), &s, &vision);
    assert_eq!(model.calls(), 1);
    assert_eq!(
        ran.result.document,
        Document::NotPublished(NoDocument::Deferred)
    );
    assert!(d.out_names().is_empty(), "{:?}", d.out_names());
    // The name is kept for the next start, which does not ask again.
    let m = manifest_in(&dir);
    assert_eq!(
        m.name.map(|n| n.base),
        Some("Acme Electric Bill".to_owned())
    );
    assert!(m.intent.is_none());
}

#[test]
fn a_stop_that_abandons_the_apple_request_records_no_name_and_stages_nothing() {
    use crate::namegen::NameModel;
    use crate::namegen::apple::{Answer, Availability, Bridge, BridgeError, Request};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    /// The daemon is told to stop while the model is asked; the bridge
    /// gives up at once, as the process bridge does.
    struct StoppedWhileAsked(Arc<AtomicBool>, Arc<AtomicUsize>);
    impl Bridge for StoppedWhileAsked {
        fn check(&self) -> Availability {
            Availability::Available {
                context_tokens: 8192,
            }
        }
        fn name(&self, _: &Request<'_>, stop: Option<&AtomicBool>) -> Result<Answer, BridgeError> {
            self.1.fetch_add(1, Ordering::SeqCst);
            self.0.store(true, Ordering::SeqCst);
            assert!(stop.is_some_and(|s| s.load(Ordering::SeqCst)));
            Err(BridgeError::Stopped)
        }
    }
    let d = dirs();
    let stop = Arc::new(AtomicBool::new(false));
    let calls = Arc::new(AtomicUsize::new(0));
    let namer = NameModel::apple(Box::new(StoppedWhileAsked(
        Arc::clone(&stop),
        Arc::clone(&calls),
    )));
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let dir = spool.dir().to_path_buf();
    let mut s = settings(&d.out);
    s.name_model = Some(&namer);
    s.stop = Some(&stop);
    let ran = run(spool, complete(), &s, &vision);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        ran.result.document,
        Document::NotPublished(NoDocument::Deferred)
    );
    assert!(d.out_names().is_empty(), "{:?}", d.out_names());
    let m = manifest_in(&dir);
    assert!(m.name.is_none(), "no name is recorded");
    assert!(m.intent.is_none());
    assert!(!ran.stderr.contains("name: default"), "{}", ran.stderr);
}

#[test]
fn the_title_is_in_the_file_name_but_in_no_log_line() {
    const TITLE: &str = "ZEBRAFISHTITLE Statement";
    // Published, published under a number, and failing to publish.
    for scenario in ["plain", "taken", "unwritable"] {
        let d = dirs();
        let model = Scripted::titling(TITLE);
        let namer = model.namer();
        let vision = FakeVision::standard();
        let spool = spool_with(&d.scratch, &[TEXT_A], false);
        match scenario {
            "taken" => {
                fs::write(d.out.join(format!("2026-12-06 {TITLE}.pdf")), b"mine").unwrap();
            }
            "unwritable" => {
                fs::set_permissions(&d.out, fs::Permissions::from_mode(0o500)).unwrap();
            }
            _ => {}
        }
        let mut s = settings(&d.out);
        s.name_model = Some(&namer);
        let ran = run(spool, complete(), &s, &vision);
        fs::set_permissions(&d.out, fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(model.calls(), 1, "{scenario}");
        if scenario == "unwritable" {
            assert!(
                matches!(
                    ran.result.document,
                    Document::NotPublished(NoDocument::Failed(_))
                ),
                "{:?}",
                ran.result.document
            );
        } else {
            let Document::Published { path, .. } = &ran.result.document else {
                panic!("{scenario}: {:?}", ran.result.document)
            };
            // It is the file's name, and the notification shows the file name.
            assert!(
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .contains("ZEBRAFISHTITLE"),
                "{path:?}"
            );
        }
        // Every line the job logged, and the failure it carries.
        let mut everything = ran.stderr.clone();
        if let Document::NotPublished(NoDocument::Failed(why)) = &ran.result.document {
            everything.push_str(why);
        }
        everything.push_str(&ran.result.warnings.join("\n"));
        assert!(
            !everything.contains("ZEBRAFISH"),
            "{scenario}: {everything}"
        );
        assert!(
            everything.contains("name: model"),
            "{scenario}: {everything}"
        );
    }
}

#[test]
fn a_job_that_did_not_publish_keeps_its_model_name_for_the_next_start() {
    // A failed publish keeps the spool; its manifest records the chosen base
    // name and its source, so the next start publishes under the same name
    // without asking the model again. The manifest is the job's private
    // record (mode 0600 in a 0700 folder), not a log.
    let d = dirs();
    let model = Scripted::titling("ZEBRAFISHTITLE Statement");
    let namer = model.namer();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    fs::set_permissions(&d.out, fs::Permissions::from_mode(0o500)).unwrap();
    let mut s = settings(&d.out);
    s.name_model = Some(&namer);
    let ran = run(spool, complete(), &s, &vision);
    fs::set_permissions(&d.out, fs::Permissions::from_mode(0o700)).unwrap();
    let SpoolFate::Kept(dir) = &ran.result.spool else {
        panic!("{:?}", ran.result.spool)
    };
    let m = manifest_in(dir);
    assert_eq!(
        m.name,
        Some(RecordedName {
            base: "ZEBRAFISHTITLE Statement".to_owned(),
            source: NameSource::Model,
            document_source: None,
        })
    );
    assert!(m.intent.is_none());
    assert!(!ran.stderr.contains("ZEBRAFISH"), "{}", ran.stderr);
}

// ---- the file name's date, the number after a clash, and the metadata --------------------------------

fn published_path(ran: &Ran) -> PathBuf {
    match &ran.result.document {
        Document::Published { path, .. } => path.clone(),
        other @ Document::NotPublished(_) => panic!("not published: {other:?}"),
    }
}

/// The where-from attribute of the file at `path`, if it has one.
fn where_from(path: &Path) -> Option<Vec<u8>> {
    let mut buf = vec![0_u8; 1024];
    rustix::fs::getxattr(path, crate::filemeta::WHERE_FROMS, &mut buf)
        .ok()
        .map(|n| {
            buf.truncate(n);
            buf
        })
}

/// A job at `scan_time` whose first page [`TEXT_A`] a model titles
/// `title` (or, with `None`, no model).
fn run_scanned_at(
    d: &Dirs,
    scan_time: DateTime<FixedOffset>,
    title: Option<&str>,
    scanner: Option<&str>,
    given: Option<&str>,
    acquired: Acquired,
) -> Ran {
    let vision = FakeVision::standard();
    let mut spool = spool_with(&d.scratch, &[TEXT_A], false);
    if let Some(scanner) = scanner {
        spool.set_scanner(scanner).unwrap();
    }
    let model = title.map(Scripted::titling);
    let namer = model.as_ref().map(Scripted::namer);
    let mut s = settings(&d.out);
    s.name_model = namer.as_ref();
    s.name = given;
    run_at(spool, acquired, &s, &vision, &NoSuggestion, scan_time)
}

#[test]
fn the_name_is_dated_with_the_scan_time_whenever_the_job_is_finished() {
    // Scanned at 23:59:58 on the 6th, finished after midnight: the 6th, the
    // day of the scan. (The job is given the scan time, not the clock.)
    let late = FixedOffset::west_opt(8 * 3600)
        .unwrap()
        .with_ymd_and_hms(2026, 12, 6, 23, 59, 58)
        .unwrap();
    let d = dirs();
    let ran = run_scanned_at(&d, late, Some("Letter"), None, None, complete());
    assert_eq!(d.out_names(), ["2026-12-06 Letter.pdf"]);
    drop(ran);
    // Three seconds later is the next day.
    let early = late + chrono::TimeDelta::seconds(5);
    let d = dirs();
    let _ = run_scanned_at(&d, early, Some("Letter"), None, None, complete());
    assert_eq!(d.out_names(), ["2026-12-07 Letter.pdf"]);
    // And the same without a description.
    let d = dirs();
    let _ = run_scanned_at(&d, late, None, None, None, complete());
    assert_eq!(d.out_names(), ["2026-12-06 Scan.pdf"]);
}

#[test]
fn a_clash_takes_the_next_free_number_after_the_name() {
    let d = dirs();
    fs::write(d.out.join("2026-12-06 Scan.pdf"), b"zero").unwrap();
    fs::write(d.out.join("2026-12-06 Scan-1.pdf"), b"one").unwrap();
    let ran = run_scanned_at(&d, started(), None, None, None, complete());
    assert_eq!(
        published_path(&ran),
        d.out.join("2026-12-06 Scan-2.pdf"),
        "an existing -1 is skipped"
    );
    assert_eq!(
        fs::read(d.out.join("2026-12-06 Scan.pdf")).unwrap(),
        b"zero"
    );
    assert_eq!(
        fs::read(d.out.join("2026-12-06 Scan-1.pdf")).unwrap(),
        b"one"
    );
    // The next one is -3, and the manifest's intent named each name taken.
    let again = run_scanned_at(&dirs_reusing(&d), started(), None, None, None, complete());
    assert_eq!(published_path(&again), d.out.join("2026-12-06 Scan-3.pdf"));
}

/// A second job into the same output folder (its own spool).
fn dirs_reusing(d: &Dirs) -> Dirs {
    Dirs {
        scratch: Scratch::new("job-again"),
        out: d.out.clone(),
    }
}

#[test]
fn the_number_of_an_incomplete_document_follows_its_suffix() {
    let d = dirs();
    fs::write(d.out.join("2026-12-06 Letter (incomplete).pdf"), b"x").unwrap();
    let ran = run_scanned_at(
        &d,
        started(),
        Some("Letter"),
        None,
        None,
        failed(Failure::Stalled),
    );
    assert_eq!(
        published_path(&ran),
        d.out.join("2026-12-06 Letter (incomplete)-1.pdf")
    );
}

#[test]
fn a_given_name_is_numbered_but_never_dated() {
    let d = dirs();
    fs::write(d.out.join("Tax 2026.pdf"), b"x").unwrap();
    let ran = run_scanned_at(
        &d,
        started(),
        Some("Ignored"),
        None,
        Some("Tax 2026"),
        complete(),
    );
    assert_eq!(published_path(&ran), d.out.join("Tax 2026-1.pdf"));
    let pdf = fs::read(published_path(&ran)).unwrap();
    assert_eq!(pdf_info(&pdf, "Title").as_deref(), Some("Tax 2026"));
}

#[test]
fn the_longest_description_and_every_suffix_fit_a_file_name() {
    // 50 four-byte characters, the longest title a name allows (200 bytes).
    let title = "\u{1f4c4}".repeat(50);
    assert_eq!(title.len(), 200);
    let d = dirs();
    let vision = FakeVision::standard();
    let mut spool = spool_with(&d.scratch, &[TEXT_A], true);
    spool
        .set_name(RecordedName {
            base: title.clone(),
            source: NameSource::Model,
            document_source: None,
        })
        .unwrap();
    let ran = run(spool, failed(Failure::Stalled), &settings(&d.out), &vision);
    let first = published_path(&ran);
    let name = first.file_name().unwrap().to_string_lossy().into_owned();
    assert!(name.len() <= 255, "{}", name.len());
    assert!(name.starts_with("2026-12-06 "), "{name}");
    assert!(
        name.ends_with(&format!("{title} (incomplete).pdf")),
        "{name}"
    );
}

#[test]
fn a_scanned_document_carries_its_title_dates_and_the_scanners_name() {
    let d = dirs();
    let ran = run_scanned_at(
        &d,
        started(),
        Some("Acme Electric Bill"),
        Some("EPSON ES-C320W"),
        None,
        complete(),
    );
    let path = published_path(&ran);
    let pdf = fs::read(&path).unwrap();
    // The title is the description alone: no date.
    assert_eq!(
        pdf_info(&pdf, "Title").as_deref(),
        Some("Acme Electric Bill")
    );
    assert_eq!(
        pdf_info(&pdf, "CreationDate").as_deref(),
        Some("D:20261206143012-08'00'")
    );
    assert_eq!(
        pdf_info(&pdf, "ModDate").as_deref(),
        Some("D:20261206143012-08'00'")
    );
    // No `/Creator`: Spotlight would show it as the author.
    assert_eq!(pdf_info(&pdf, "Creator"), None);
    assert_eq!(pdf_info(&pdf, "Keywords").as_deref(), Some("scan"));
    assert!(pdf_info(&pdf, "Producer").unwrap().starts_with("scand "));
    assert_eq!(pdf_info(&pdf, "Author"), None);
    assert_eq!(pdf_info(&pdf, "Subject"), None);
    // The file: where it came from, and when it was made.
    assert_eq!(
        where_from(&path).unwrap(),
        crate::filemeta::where_froms_plist("EPSON ES-C320W")
    );
    let meta = fs::metadata(&path).unwrap();
    let when = std::time::SystemTime::from(started());
    assert_eq!(meta.modified().unwrap(), when);
    assert_eq!(meta.created().unwrap(), when);
    assert!(ran.result.warnings.is_empty(), "{:?}", ran.result.warnings);
}

#[test]
fn without_a_description_the_title_is_scan_and_with_a_name_it_is_the_name() {
    let d = dirs();
    let ran = run_scanned_at(&d, started(), None, None, None, complete());
    let pdf = fs::read(published_path(&ran)).unwrap();
    assert_eq!(pdf_info(&pdf, "Title").as_deref(), Some("Scan"));
    let d = dirs();
    let ran = run_scanned_at(&d, started(), None, None, Some("Tax 2026"), complete());
    let pdf = fs::read(published_path(&ran)).unwrap();
    assert_eq!(pdf_info(&pdf, "Title").as_deref(), Some("Tax 2026"));
}

#[test]
fn an_unknown_scanner_leaves_out_the_where_from_but_not_the_times() {
    let d = dirs();
    let ran = run_scanned_at(&d, started(), None, None, None, complete());
    let path = published_path(&ran);
    assert_eq!(where_from(&path), None);
    assert_eq!(
        fs::metadata(&path).unwrap().modified().unwrap(),
        std::time::SystemTime::from(started())
    );
}

#[test]
fn a_failure_to_set_the_attribute_is_logged_once_without_text_and_the_publish_succeeds() {
    use crate::publish::fault::{self, Point};
    let d = dirs();
    fault::reset();
    fault::fail_at(Point::FileMetadata, 0);
    let ran = run_scanned_at(
        &d,
        started(),
        Some("ZEBRAFISHTITLE Statement"),
        Some("EPSON ES-C320W"),
        None,
        complete(),
    );
    fault::reset();
    let path = published_path(&ran);
    assert_eq!(pdf_page_count(&fs::read(&path).unwrap()), 1);
    assert_eq!(where_from(&path), None, "the attribute failed");
    let about: Vec<&String> = ran
        .result
        .warnings
        .iter()
        .filter(|w| w.contains("metadata"))
        .collect();
    assert_eq!(about.len(), 1, "{:?}", ran.result.warnings);
    assert_eq!(
        ran.stderr.matches("metadata could not be set").count(),
        1,
        "{}",
        ran.stderr
    );
    for text in [about[0].as_str(), ran.stderr.as_str()] {
        assert!(!text.contains("ZEBRAFISH"), "{text}");
        assert!(
            !text.contains("Invoice") && !text.contains("Roma"),
            "{text}"
        );
    }
    // The spool is gone as for any publish: the failure was not one.
    assert_eq!(ran.result.spool, SpoolFate::Removed);
    assert!(ran.result.is_finished());
}

/// Twelve sides of every kind; with `broken`, the third one is not an image.
fn mixed_sides(scratch: &Scratch, broken: bool) -> Spool {
    let sides: &[&[u8]] = &[
        TEXT_A, BLANK, TEXT_B, BLANK_GREY, PENCIL, BLANK, TEXT_A, BLANK, BLANK_GREY, TEXT_B, BLANK,
        TEXT_A,
    ];
    let spool = spool_with(scratch, sides, false);
    if broken {
        // An undecodable side, as long as the manifest says.
        let third = spool.dir().join("side-0003.jpg");
        let len = usize::try_from(fs::metadata(&third).unwrap().len()).unwrap();
        fs::write(&third, vec![b'x'; len]).unwrap();
    }
    spool
}

#[test]
fn the_pixel_rule_judges_sides_in_parallel_with_the_verdicts_of_one_thread_in_order() {
    let d = dirs();
    let spool = mixed_sides(&d.scratch, true);
    let records: Vec<crate::spool::SideRecord> = spool.completed().cloned().collect();
    let params = crate::blank::Params {
        max_dark_fraction: crate::blank::MAX_DARK_FRACTION,
        ..crate::blank::Params::default()
    };
    let read = |side: &crate::spool::SideRecord| spool.read_side(side).map_err(|e| e.to_string());
    for show_through in [false, true] {
        let serial = super::judge_sides(&read, &records, &params, show_through, 1, None);
        assert_eq!(serial.len(), 12);
        assert!(serial[2].is_err(), "{serial:?}");
        let pixels: Vec<super::Pixels> = serial
            .iter()
            .filter_map(|v| v.as_ref().ok().map(|(p, _, _)| *p))
            .collect();
        assert!(pixels.contains(&super::Pixels::Blank), "{pixels:?}");
        assert!(pixels.contains(&super::Pixels::Ink), "{pixels:?}");
        // `ocr` and `pixels` ask the pixel rule only for candidates: no
        // faint sides, no digests.
        let digests = serial
            .iter()
            .filter(|v| v.as_ref().is_ok_and(|(_, d, _)| d.is_some()))
            .count();
        if show_through {
            assert_eq!(digests, 11);
        } else {
            assert!(!pixels.contains(&super::Pixels::Faint));
            assert_eq!(digests, 0);
        }
        for workers in [0, 2, 3, 8, 64] {
            assert!(
                super::judge_sides(&read, &records, &params, show_through, workers, None) == serial,
                "{workers} workers"
            );
        }
    }
}

#[test]
fn a_parallel_blank_check_drops_and_warns_as_a_serial_one() {
    let job = |workers: usize| {
        let d = dirs();
        let vision = FakeVision::standard();
        let mut s = settings(&d.out);
        s.workers = workers;
        let ran = run(mixed_sides(&d.scratch, false), complete(), &s, &vision);
        let pages = match ran.result.document {
            Document::Published { pages, .. } => pages,
            other @ Document::NotPublished(_) => panic!("{other:?}"),
        };
        (
            ran.result.blank_dropped,
            ran.result.warnings,
            vision.images_asked(),
            pages,
        )
    };
    let serial = job(1);
    assert!(!serial.0.is_empty(), "{serial:?}");
    assert_eq!(job(6), serial);
}

#[test]
fn the_scanners_serial_number_is_nowhere_in_the_document() {
    let d = dirs();
    let ran = run_scanned_at(
        &d,
        started(),
        None,
        Some("EPSON ES-C320W"),
        None,
        complete(),
    );
    let path = published_path(&ran);
    let pdf = fs::read(&path).unwrap();
    let text = String::from_utf8_lossy(&pdf);
    assert!(
        !text.contains("ZZZZ") && !text.contains("ES-C320W"),
        "the PDF"
    );
    assert!(!ran.stderr.contains("ZZZZ"));
}

// ---- page geometry -----------------------------------------------------------------------------------------------------

/// A duplex job whose manifest says `page_geometry` `mac` on Letter paper,
/// holding `sides` (front, back, ...).
fn placed_spool(scratch: &Scratch, sides: &[&[u8]]) -> Spool {
    let mut spool = Spool::create(
        &scratch.path("spool"),
        "job-1",
        started(),
        JobParams::from_para(&ParaParams {
            skew: false,
            crop: false,
            ..ParaParams::us_legal(150, ImageFormat::Jpeg { quality: 50 })
        })
        .with_geometry(PageGeometry::Mac, StandardSize::Letter),
        crate::spool::test_info(&scratch.path("out")),
        crate::spool::test_limits(),
    )
    .expect("create");
    let start = PageStart {
        width: 850,
        padding: 10,
        height_estimate: 1100,
    };
    let end = PageEnd {
        width: 850,
        height: 1100,
    };
    for (i, bytes) in sides.iter().enumerate() {
        let side = if i % 2 == 0 { Side::A } else { Side::B };
        spool.side_started(side, start).unwrap();
        spool.data(side, bytes).unwrap();
        spool.side_ended(side, end).unwrap();
    }
    spool.set_phase(Phase::Scanned, None).unwrap();
    spool
}

/// The media box of page 1 of the PDF at `path`, points.
fn media_box(path: &Path) -> Vec<f64> {
    let doc = lopdf::Document::load_mem(&fs::read(path).unwrap()).unwrap();
    let page = doc.get_pages()[&1];
    doc.get_object(page)
        .unwrap()
        .as_dict()
        .unwrap()
        .get(b"MediaBox")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|v| f64::from(v.as_float().unwrap()))
        .collect()
}

#[test]
fn with_page_geometry_mac_each_sheet_is_placed_before_the_blank_check_and_the_pdf_page_is_letter() {
    use crate::pipeline::place::tests::{DPI, frame};
    let d = dirs();
    let (front, back) = (frame(1.0, false), frame(1.0, true));
    let vision = FakeVision::standard();
    let mut s = settings(&d.out);
    s.dpi = DPI;
    let ran = run(
        placed_spool(&d.scratch, &[&front, &back]),
        complete(),
        &s,
        &vision,
    );
    // One line for the sheet, numbers only, before the blank check.
    let line = ran
        .stderr
        .lines()
        .find(|l| l.starts_with("page geometry: sheet 1 (sides 1 and 2): letter, paper, angle "))
        .unwrap_or_else(|| panic!("{}", ran.stderr));
    assert!(
        line.contains(", reduction 0.00 %, padding rows 0/0, "),
        "{line}"
    );
    let at = |needle: &str| ran.stderr.find(needle).unwrap();
    assert!(at("page geometry: sheet 1") < at("timings: blank check"));
    // The blank check and Vision read the pages, not the frames: the blank
    // back is dropped, and Vision never saw a frame.
    assert_eq!(ran.result.blank_dropped, [2], "{}", ran.stderr);
    assert!(!vision.was_asked_about(&front) && !vision.was_asked_about(&back));
    let Document::Published { path, pages, .. } = &ran.result.document else {
        panic!("{}", ran.stderr)
    };
    assert_eq!(*pages, 1);
    // Exactly Letter, with the scanner's JPEG in it untouched.
    assert_eq!(media_box(path), [0.0, 0.0, 612.0, 792.0]);
    let pdf = fs::read(path).unwrap();
    assert!(pdf.windows(front.len()).any(|w| w == front.as_slice()));
}

#[test]
fn a_sheet_the_page_geometry_cannot_place_is_processed_as_scanned() {
    use crate::imageio::jpeg_of_pixels;
    // A side too small to be a frame (the geometry refuses it): the job
    // goes on with the side as it came.
    let mut px = vec![255_u8; 50 * 40 * 4];
    px[..40].fill(0);
    let small = jpeg_of_pixels(&px, 50, 40, 4, 0.9).unwrap();
    let d = dirs();
    let vision = FakeVision::standard();
    let mut s = settings(&d.out);
    s.dpi = 150.0;
    s.blank_threshold = 0.0;
    let ran = run(placed_spool(&d.scratch, &[&small]), complete(), &s, &vision);
    assert!(
        ran.stderr.contains(
            "page geometry: sheet 1 (side 1): could not be placed (frame 50x40 is too small or \
             too large); processed as scanned"
        ),
        "{}",
        ran.stderr
    );
    let Document::Published { path, .. } = &ran.result.document else {
        panic!("{}", ran.stderr)
    };
    // 50 x 40 pixels at 150 dpi.
    let media = media_box(path);
    assert!(
        (media[2] - 24.0).abs() < 1e-3 && (media[3] - 19.2).abs() < 1e-3,
        "{media:?}"
    );
    assert!(vision.was_asked_about(&small));
}

#[test]
fn a_job_from_before_page_geometry_is_processed_as_the_scanner_placed_it() {
    // The manifest of an older job has no `page_geometry`: `scanner`.
    let d = dirs();
    let vision = FakeVision::standard();
    let spool = spool_with(&d.scratch, &[TEXT_A], false);
    let dir = spool.dir().to_path_buf();
    let mut doc: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dir.join(MANIFEST_NAME)).unwrap()).unwrap();
    let params = doc["params"].as_object_mut().unwrap();
    params.remove("page_geometry");
    params.remove("paper_size");
    drop(spool);
    fs::write(dir.join(MANIFEST_NAME), doc.to_string()).unwrap();
    let spool = Spool::open(&dir, crate::spool::test_limits()).unwrap();
    assert_eq!(spool.manifest().params.page_geometry, PageGeometry::Scanner);
    let ran = run(spool, complete(), &settings(&d.out), &vision);
    assert!(!ran.stderr.contains("page geometry"), "{}", ran.stderr);
    assert!(
        matches!(ran.result.document, Document::Published { pages: 1, .. }),
        "{}",
        ran.stderr
    );
    assert!(vision.was_asked_about(TEXT_A));
}

#[test]
fn a_placed_side_whose_file_changed_since_it_was_placed_fails_the_job_and_keeps_the_spool() {
    use crate::pipeline::place::tests::{DPI, frame};
    // While Vision confirms the blank back (the blank check), the front's
    // file is replaced by other bytes of the same length: its rendered page
    // was made from the old bytes, so the new ones are not published as its
    // picture. The sheet's joint blank decision was made on the old bytes,
    // so the back is not dropped on it either. The job fails as for a side
    // file whose length changed, and the spool is kept.
    let d = dirs();
    let (front, back) = (frame(1.0, false), frame(1.0, true));
    let spool = placed_spool(&d.scratch, &[&front, &back]);
    let dir = spool.dir().to_path_buf();
    let file = dir.join("side-0001.jpg");
    let vision = FakeVision::standard().with_hook(move |call| {
        if call == 1 {
            let mut bytes = fs::read(&file).unwrap();
            let middle = bytes.len() / 2;
            bytes[middle] ^= 0x01;
            fs::write(&file, bytes).unwrap();
        }
    });
    let mut s = settings(&d.out);
    s.dpi = DPI;
    let ran = run(spool, complete(), &s, &vision);
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
    assert!(
        ran.stderr.contains(
            "warning: sides 1 and 2: a side file changed since the joint blank decision judged \
             it; neither side is dropped\n"
        ),
        "{}",
        ran.stderr
    );
    let Document::NotPublished(NoDocument::Failed(why)) = &ran.result.document else {
        panic!("{:?}\n{}", ran.result.document, ran.stderr)
    };
    assert_eq!(
        why,
        "side 1: the side file is not the one its page was placed from (it changed since it \
         was read)"
    );
    assert!(
        matches!(ran.result.spool, SpoolFate::Kept(_)),
        "{:?}",
        ran.result.spool
    );
    assert!(d.out_names().is_empty(), "{:?}", d.out_names());
    assert!(dir.join("side-0001.jpg").exists());
}

/// A full-frame Letter sheet at 300 dpi (paper 238 to the frame's edges)
/// with a black rectangle (left, top, width, height) on it, as the scanner
/// sends it.
fn paper_frame(mark: (u32, u32, u32, u32)) -> Vec<u8> {
    use crate::imageio::jpeg_of_pixels;
    let (w, h) = (2550_u32, 3300_u32);
    let mut px = [238_u8, 238, 238, 255].repeat((w * h) as usize);
    let (x, y, dx, dy) = mark;
    for row in y..y + dy {
        let at = ((row * w + x) * 4) as usize;
        px[at..at + (dx * 4) as usize]
            .as_chunks_mut::<4>()
            .0
            .fill([0, 0, 0, 255]);
    }
    jpeg_of_pixels(&px, w, h, 4, 0.5).unwrap()
}

#[test]
fn a_back_with_a_dark_mark_near_its_end_is_not_dropped_as_blank() {
    // Paper to the frame's end on both faces: its last rows are paper, not
    // padding, so the page is the frame unshifted, and a 320 x 8 black mark
    // 100 rows above the back's end stays where the blank check sees it.
    let d = dirs();
    let front = paper_frame((500, 500, 512, 256));
    let back = paper_frame((500, 3192, 320, 8));
    let vision = FakeVision::standard();
    let ran = run(
        placed_spool(&d.scratch, &[&front, &back]),
        complete(),
        &settings(&d.out),
        &vision,
    );
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
    assert!(
        matches!(ran.result.document, Document::Published { pages: 2, .. }),
        "{:?}\n{}",
        ran.result.document,
        ran.stderr
    );
    assert!(
        ran.stderr.contains(
            "page geometry: sheet 1 (sides 1 and 2): letter, paper, angle 0.00 deg, reduction \
             0.00 %, padding rows 0/0, "
        ),
        "{}",
        ran.stderr
    );
}

#[test]
fn a_stop_during_placement_reads_no_more_side_files() {
    use crate::spool::SideRecord;
    let side = |index: usize| SideRecord {
        index,
        sheet: u32::try_from(index.div_ceil(2)).unwrap(),
        face: if index % 2 == 1 { Side::A } else { Side::B },
        bytes: 1,
        complete: true,
        blank: false,
        show_through: false,
    };
    let chunk = [
        (side(1), Some(side(2))),
        (side(3), Some(side(4))),
        (side(5), None),
    ];
    let stop = AtomicBool::new(false);
    let reads = RefCell::new(Vec::new());
    let read = |s: &SideRecord| -> std::io::Result<Vec<u8>> {
        reads.borrow_mut().push(s.index);
        // The stop comes while the second side file is read.
        if s.index == 2 {
            stop.store(true, Ordering::SeqCst);
        }
        Ok(vec![u8::try_from(s.index).unwrap()])
    };
    let stopping = || stop.load(Ordering::SeqCst);
    assert!(super::read_frames(&chunk, &read, &stopping).is_none());
    assert_eq!(*reads.borrow(), [1, 2]);
    // Without a stop every side is read, each with the digest of its bytes,
    // and a sheet with a side that cannot be read is listed with why.
    stop.store(false, Ordering::SeqCst);
    reads.borrow_mut().clear();
    let read = |s: &SideRecord| -> std::io::Result<Vec<u8>> {
        reads.borrow_mut().push(s.index);
        if s.index == 4 {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        Ok(vec![u8::try_from(s.index).unwrap()])
    };
    let (frames, unread) = super::read_frames(&chunk, &read, &|| false).unwrap();
    assert_eq!(*reads.borrow(), [1, 2, 3, 4, 5]);
    assert_eq!(frames.iter().map(|(k, _)| *k).collect::<Vec<_>>(), [0, 2]);
    let ((bytes, digest), back) = &frames[0].1;
    assert_eq!(bytes, &[1]);
    assert_eq!(*digest, super::reuse::digest(&[1]));
    assert_eq!(back.as_ref().unwrap().1, super::reuse::digest(&[2]));
    assert_eq!(
        unread,
        [(1, "a side could not be read (invalid data)".to_owned())]
    );
}

mod joint;
mod paired;
