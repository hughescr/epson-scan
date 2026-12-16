//! The joint blank decision of a duplex sheet in the job
//! ([`crate::sheetblank`], [`super::super::joint`]): synthetic Letter
//! sheets at 150 dpi, a front of text-like print and a back showing it
//! through.

// Synthetic pictures: their casts are of pixel coordinates and levels.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]

use std::sync::{Arc, Mutex};

use super::{
    BLANK, BlankCheck, Document, FakeVision, Sees, TEXT_B, complete, dirs, placed_spool, run,
    settings, show_through_settings, simplex_spool, spool_with,
};
use crate::imageio::jpeg_of_pixels;
use crate::scan::testkit::CapturingReader;

pub(super) const DPI: f64 = 150.0;
pub(super) const W: usize = 1275;
pub(super) const H: usize = 1650;
const PAPER: f32 = 238.0;
/// Where a point of the mirrored back lies on the front: `x + A`, `y + C`.
const A: f32 = 0.37;
const C: f32 = -3.3;
/// A part of the front with no print, `(x0, y0, x1, y1)`.
const HOLE: (usize, usize, usize, usize) = (760, 1130, 1180, 1530);

/// A small deterministic generator.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next() as usize) % (hi - lo)
    }
    fn noise(&mut self, sd: f32) -> f32 {
        let s: f32 = (0..4)
            .map(|_| self.next() as f32 / (1_u64 << 31) as f32)
            .sum();
        (s - 2.0) * sd * 3.0_f32.sqrt()
    }
}

/// Text-like print (0 to 1) over the page but [`HOLE`].
fn text(seed: u64) -> Vec<f32> {
    let mut rng = Lcg(seed);
    let mut ink = vec![0_f32; W * H];
    let in_hole = |x: usize, y: usize| {
        let (x0, y0, x1, y1) = HOLE;
        x + 8 >= x0 && x <= x1 + 8 && y + 20 >= y0 && y <= y1 + 8
    };
    let mut y = 90;
    while y + 20 < H - 90 {
        let mut x = 100 + rng.range(0, 30);
        while x + 80 < W - 100 {
            let word = rng.range(15, 70);
            let mut cx = x;
            while cx < x + word {
                let stroke = rng.range(2, 4);
                let tall = if rng.next().is_multiple_of(5) { 5 } else { 0 };
                if !in_hole(cx, y) {
                    for yy in y - tall..y + 11 {
                        ink[yy * W + cx..yy * W + cx + stroke].fill(0.85);
                    }
                }
                cx += stroke + rng.range(1, 4);
            }
            x += word + rng.range(8, 20);
        }
        y += rng.range(24, 34);
    }
    ink
}

/// A Gaussian blur of `sigma` pixels, across then down.
fn blur(plane: &[f32], sigma: f32) -> Vec<f32> {
    let r = (sigma * 3.0).ceil() as usize;
    let taps: Vec<f32> = (0..=2 * r)
        .map(|k| {
            let d = k as f32 - r as f32;
            (-(d * d) / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let sum: f32 = taps.iter().sum();
    let pass = |src: &[f32], across: bool| {
        let mut out = vec![0_f32; W * H];
        for y in 0..H {
            for x in 0..W {
                let mut acc = 0.0;
                for (k, &t) in taps.iter().enumerate() {
                    let (xx, yy) = if across {
                        ((x + k).saturating_sub(r).min(W - 1), y)
                    } else {
                        (x, (y + k).saturating_sub(r).min(H - 1))
                    };
                    acc += t * src[yy * W + xx];
                }
                out[y * W + x] = acc / sum;
            }
        }
        out
    };
    pass(&pass(plane, true), false)
}

/// `plane` at `(x, y)`, bilinear, 0 outside.
fn sample(plane: &[f32], x: f32, y: f32) -> f32 {
    if x < 0.0 || y < 0.0 || x >= (W - 1) as f32 || y >= (H - 1) as f32 {
        return 0.0;
    }
    let (x0, y0) = (x as usize, y as usize);
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let i = y0 * W + x0;
    let top = plane[i] + (plane[i + 1] - plane[i]) * fx;
    let bottom = plane[i + W] + (plane[i + W + 1] - plane[i + W]) * fx;
    top + (bottom - top) * fy
}

/// A grey frame of `level` per pixel, with noise, as a JPEG.
fn jpeg(level: impl Fn(usize, usize) -> f32, seed: u64) -> Vec<u8> {
    noisy_jpeg(level, 2.0, seed)
}

/// [`jpeg`] with noise of `sd` levels.
fn noisy_jpeg(level: impl Fn(usize, usize) -> f32, sd: f32, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut px = vec![255_u8; W * H * 4];
    for y in 0..H {
        for x in 0..W {
            let v = (level(x, y) + rng.noise(sd)).round().clamp(0.0, 255.0) as u8;
            px[(y * W + x) * 4..(y * W + x) * 4 + 3].fill(v);
        }
    }
    jpeg_of_pixels(&px, W as u32, H as u32, 4, 0.95).unwrap()
}

/// A sheet: the front's print, and the back showing it through
/// (mirrored, off the whole pixel) at 20 % of its darkness, with the noise
/// of a JPEG at quality 50 (8 levels), so that the ghost keeps the back as
/// scanned; with `mark`, a dark 40 px square on the back where nothing is
/// behind it.
pub(super) fn sheet(mark: bool) -> (Vec<u8>, Vec<u8>) {
    let ink = blur(&text(7), 0.5);
    let front = jpeg(|x, y| PAPER * (1.0 - ink[y * W + x]), 11);
    let back = noisy_jpeg(
        |x, y| {
            if mark && (200..240).contains(&x) && (1300..1340).contains(&y) {
                return 60.0;
            }
            let ghost = sample(&ink, (W - 1 - x) as f32 + A, y as f32 + C);
            PAPER * (1.0 - 0.20 * ghost)
        },
        8.0,
        12,
    );
    (front, back)
}

/// The cleaned pages of a sheet not placed (front, back), where its
/// show-through is removed ([`crate::pipeline::place::clean_pair`]):
/// `None` for a face left as scanned.
fn cleaned_pages(front: &[u8], back: &[u8]) -> [Option<crate::pipeline::place::CleanPage>; 2] {
    crate::pipeline::place::clean_pair(front, back, DPI)
        .expect("measured")
        .1
}

/// The pages the readers read of a sheet not placed (front, back), where
/// its show-through is removed: `None` for a face left as scanned.
fn cleaned(front: &[u8], back: &[u8]) -> [Option<Vec<u8>>; 2] {
    cleaned_pages(front, back).map(|p| p.map(|p| p.read))
}

/// The blank check's line for `side`.
pub(super) fn line(stderr: &str, side: usize) -> &str {
    let start = format!("side {side}: blank check: ");
    stderr
        .lines()
        .find(|l| l.starts_with(&start))
        .unwrap_or_else(|| panic!("no line for side {side}:\n{stderr}"))
}

#[test]
fn a_back_blank_but_for_the_front_showing_through_is_dropped_once_vision_finds_no_words() {
    let (front, back) = sheet(false);
    let d = dirs();
    let vision = FakeVision::new();
    let mut s = show_through_settings(&d.out);
    s.dpi = DPI;
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &s,
        &vision,
    );
    assert_eq!(ran.result.show_through_dropped, [2], "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
    assert!(
        ran.stderr
            .contains("blank check: sides 1 and 2: joint decision (0 folds), "),
        "{}",
        ran.stderr
    );
    // Judged on the page with the ghost removed: blank to the plain rule
    // and the production rule there, not as scanned.
    let back_line = line(&ran.stderr, 2);
    for part in [
        "side 2: blank check: joint with side 1, paper ",
        ", blank, plain rule blank (agrees), as scanned not blank, production rule blank (",
        " not explained), Vision 0 words, dropped: blank apart from show-through",
    ] {
        assert!(back_line.contains(part), "{part:?} in\n{back_line}");
    }
    assert!(
        line(&ran.stderr, 1).ends_with(
            ", not blank, plain rule not blank (agrees), as scanned not blank, Vision 0 words, \
             kept: not blank"
        ),
        "{}",
        ran.stderr
    );
    // Vision confirms the back as the per-side check does, and reads the
    // front with it (for the show-through check of a back with words); the
    // pipeline takes the front's page. It reads the back with the front's
    // show-through removed, never as scanned.
    let back_read = cleaned(&front, &back)[1]
        .clone()
        .expect("the ghost is removed");
    assert!(vision.was_asked_about(&back_read));
    assert!(!vision.was_asked_about(&back));
    assert_eq!(vision.images_asked(), 2);
    let Document::Published { pages, .. } = &ran.result.document else {
        panic!("{}", ran.stderr)
    };
    assert_eq!(*pages, 1);
}

#[test]
fn the_show_through_line_says_what_was_lifted_on_each_face() {
    let (front, back) = sheet(false);
    let d = dirs();
    let mut s = settings(&d.out);
    s.blank_check = BlankCheck::Pixels;
    s.dpi = DPI;
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &s,
        &FakeVision::new(),
    );
    let sheet_line = ran
        .stderr
        .lines()
        .find(|l| l.starts_with("show-through: sheet 1 (sides 1 and 2): sheet fit ("))
        .unwrap_or_else(|| panic!("{}", ran.stderr));
    let lifted = |face: &str| -> u64 {
        let key = "pixels lifted: ";
        let after = &sheet_line[sheet_line.find(key).unwrap() + key.len()..];
        let at = after.find(&format!("{face} ")).unwrap() + face.len() + 1;
        after[at..]
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    // The front has nothing behind it; the back's ghost is lifted.
    assert_eq!(lifted("front"), 0, "{sheet_line}");
    assert!(lifted("back") > 10_000, "{sheet_line}");
    // The back's line has the breakdown with the backing's edge terms.
    assert!(
        line(&ran.stderr, 2).contains(", backing 0 (edge 0), crease "),
        "{}",
        ran.stderr
    );
    assert!(
        line(&ran.stderr, 2).contains(", edge returned 0), limit "),
        "{}",
        ran.stderr
    );
}

#[test]
fn a_back_with_a_mark_of_its_own_is_kept() {
    let (front, back) = sheet(true);
    let d = dirs();
    let vision = FakeVision::new();
    let mut s = show_through_settings(&d.out);
    s.dpi = DPI;
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &s,
        &vision,
    );
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
    // The ghost is removed as on the sheet without the mark; the mark
    // stays.
    let back_line = line(&ran.stderr, 2);
    assert!(
        back_line.ends_with(
            ", not blank, plain rule not blank (agrees), as scanned not blank, kept: not blank"
        ),
        "{back_line}"
    );
}

#[test]
fn where_vision_confirms_blank_sides_words_keep_a_jointly_blank_back() {
    let (front, back) = sheet(false);
    let d = dirs();
    let vision = FakeVision::new();
    // Vision reads a word on the back as the readers read it (with the
    // front's show-through removed).
    let back_read = cleaned(&front, &back)[1]
        .clone()
        .expect("the ghost is removed");
    vision.sees(&back_read, W, H, Sees::Lines(vec!["through".to_owned()]));
    let mut s = settings(&d.out);
    s.blank_check = BlankCheck::Ocr;
    s.dpi = DPI;
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &s,
        &vision,
    );
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
    assert!(
        line(&ran.stderr, 2).ends_with(", Vision 1 word, kept: vetoed by Vision (words found)"),
        "{}",
        ran.stderr
    );
}

/// Whether `needle` is somewhere in `hay`.
pub(super) fn holds(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

/// A run of the ghost sheet (`sheet(false)`, not placed) with a reader
/// that keeps what it is given, Vision reading a word on `seen` (and
/// nothing on anything else), the page pictures stored as received:
/// the run, what the reader was given, and the published PDF.
fn run_reading(
    threshold: f64,
    bleed: crate::bleed::Setting,
    seen: &[u8],
) -> (super::Ran, Vec<Vec<u8>>, Vec<u8>, FakeVision) {
    let (front, back) = sheet(false);
    let d = dirs();
    let vision = FakeVision::new();
    vision.sees(seen, W, H, Sees::Lines(vec!["seen".to_owned()]));
    let given = Arc::new(Mutex::new(Vec::new()));
    let readers: Vec<Box<dyn crate::reader::Reader>> = vec![Box::new(CapturingReader {
        seen: Arc::clone(&given),
    })];
    let mut s = settings(&d.out);
    s.dpi = DPI;
    s.blank_threshold = threshold;
    s.bleed_through = bleed;
    s.readers = &readers;
    s.orientation = crate::orient::Setting::Off;
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &s,
        &vision,
    );
    let Document::Published { pages, .. } = &ran.result.document else {
        panic!("{}", ran.stderr)
    };
    assert_eq!(*pages, 2, "{}", ran.stderr);
    let names = d.out_names();
    assert_eq!(names.len(), 1, "{names:?}");
    let pdf = std::fs::read(d.out.join(&names[0])).unwrap();
    let given = given.lock().unwrap().clone();
    (ran, given, pdf, vision)
}

#[test]
fn every_reader_and_the_pdf_have_the_back_with_the_fronts_show_through_removed() {
    let (front, back) = sheet(false);
    let [front_read, back_cleaned] = cleaned_pages(&front, &back);
    // The front has nothing behind it: read as scanned.
    assert!(front_read.is_none());
    let back_cleaned = back_cleaned.expect("the ghost is removed");
    let back_read = back_cleaned.read.clone();
    // Without a blank check (the removal made on its own) and with one
    // (made with the joint decision, which keeps the back for Vision's
    // word): the same page.
    for threshold in [0.0, crate::blank::MAX_DARK_FRACTION] {
        let (ran, given, pdf, vision) =
            run_reading(threshold, crate::bleed::Setting::Remove, &back_read);
        assert!(
            ran.stderr
                .contains("show-through: sheet 1 (sides 1 and 2): sheet fit (")
                && ran.stderr.contains("; pixels lifted: front 0, back "),
            "{}",
            ran.stderr
        );
        // Vision and the page reader read the cleaned back, never the side
        // file as scanned.
        assert!(vision.was_asked_about(&back_read));
        assert!(!vision.was_asked_about(&back));
        assert_eq!(given, vec![back_read.clone()], "threshold {threshold}");
        // The back's picture is the cleaned back's picture, no larger than
        // its side file; the front, which the removal did not change,
        // keeps its side file.
        assert!(back_cleaned.picture.len() <= back.len());
        assert!(holds(&pdf, &back_cleaned.picture));
        if back_cleaned.picture != back_read {
            assert!(!holds(&pdf, &back_read));
        }
        assert!(!holds(&pdf, &back));
        assert!(holds(&pdf, &front));
    }
}

#[test]
fn with_bleed_through_kept_nothing_is_removed() {
    let (front, back) = sheet(false);
    for threshold in [0.0, crate::blank::MAX_DARK_FRACTION] {
        let (ran, given, pdf, vision) = run_reading(threshold, crate::bleed::Setting::Keep, &back);
        assert!(
            !ran.stderr.contains("show-through: sheet"),
            "{}",
            ran.stderr
        );
        assert!(vision.was_asked_about(&back));
        // Without the bleed-through step the page reader reads while
        // Vision does: both side files, as scanned.
        assert!(given.contains(&back));
        assert!(given.iter().all(|g| *g == front || *g == back));
        assert!(holds(&pdf, &back) && holds(&pdf, &front));
    }
}

/// A colour frame of `rgb` per pixel, with grey noise of `sd` levels, as a
/// JPEG (quality 0.95).
fn colour_jpeg(rgb: impl Fn(usize, usize) -> [f32; 3], sd: f32, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut px = vec![255_u8; W * H * 4];
    for y in 0..H {
        for x in 0..W {
            let noise = rng.noise(sd);
            for (c, v) in rgb(x, y).into_iter().enumerate() {
                px[(y * W + x) * 4 + c] = (v + noise).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    jpeg_of_pixels(&px, W as u32, H as u32, 4, 0.95).unwrap()
}

#[test]
fn a_coloured_stamp_the_joint_count_does_not_see_keeps_the_back() {
    // A stamp's outline in muted violet (228, 172, 228) on paper 238 at
    // 300 dpi: its luma (195) is lighter than 80 % of the paper's, so the
    // joint decision counts none of it, but the production thumbnail's
    // grey sees it dark. What the production rule counts and the joint
    // decision does not explain keeps the back.
    let ink = blur(&text(7), 0.5);
    let front = jpeg(|x, y| PAPER * (1.0 - ink[y * W + x]), 11);
    let (cx, cy) = (640.0_f32, 900.0_f32);
    let back = colour_jpeg(
        |x, y| {
            let r = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
            let square = (x as f32 - cx).abs().max((y as f32 - cy).abs());
            if (150.0..160.0).contains(&r) || (90.0..98.0).contains(&square) {
                [228.0, 172.0, 228.0]
            } else {
                [PAPER; 3]
            }
        },
        0.0,
        12,
    );
    let d = dirs();
    let mut s = show_through_settings(&d.out);
    s.dpi = 300.0;
    let ran = run(
        spool_with(&d.scratch, &[&front, &back], false),
        complete(),
        &s,
        &FakeVision::new(),
    );
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
    let back_line = line(&ran.stderr, 2);
    for part in [
        "side 2: blank check: joint with side 1, ",
        ", blank, plain rule blank (agrees), as scanned blank, production rule not blank (",
        "kept: vetoed by the production pixel rule (",
    ] {
        assert!(back_line.contains(part), "{part:?} in\n{back_line}");
    }
    let Document::Published { pages, .. } = &ran.result.document else {
        panic!("{}", ran.stderr)
    };
    assert_eq!(*pages, 2);
}

#[test]
fn a_side_file_replaced_after_the_joint_decision_is_not_dropped_on_it() {
    // While Vision confirms the jointly blank back, its file is replaced by
    // other bytes of the same length: the decision was made on the old
    // ones, so neither side of the sheet is dropped on it.
    let (front, back) = sheet(false);
    let d = dirs();
    let spool = spool_with(&d.scratch, &[&front, &back], false);
    let file = spool.dir().join("side-0002.jpg");
    let vision = FakeVision::new().with_hook(move |call| {
        if call == 1 {
            let mut bytes = std::fs::read(&file).unwrap();
            let at = bytes.len() - 100;
            bytes[at] ^= 0x01;
            std::fs::write(&file, bytes).unwrap();
        }
    });
    let mut s = show_through_settings(&d.out);
    s.dpi = DPI;
    let ran = run(spool, complete(), &s, &vision);
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
    assert!(
        ran.stderr.contains(
            "warning: sides 1 and 2: a side file changed since the joint blank decision judged \
             it; neither side is dropped\n"
        ),
        "{}",
        ran.stderr
    );
    assert!(
        line(&ran.stderr, 2)
            .ends_with(", kept: a side file of its sheet changed since it was judged"),
        "{}",
        ran.stderr
    );
}

#[test]
fn a_failed_joint_decision_keeps_both_sides_even_when_grey_sees_no_mark() {
    // Unlike a side scanned alone, this pair was meant to be judged
    // together. A grey-only fallback misses a yellow stroke.
    let front = colour_jpeg(
        |x, y| {
            if (300..900).contains(&x) && (400..406).contains(&y) {
                [238.0, 238.0, 16.0]
            } else {
                [PAPER; 3]
            }
        },
        0.0,
        12,
    );
    let d = dirs();
    let vision = FakeVision::standard();
    let mut s = show_through_settings(&d.out);
    s.dpi = DPI;
    let ran = run(
        spool_with(&d.scratch, &[&front, TEXT_B], false),
        complete(),
        &s,
        &vision,
    );
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
    assert!(
        ran.stderr.contains(
            "blank check: sides 1 and 2: the joint decision could not be made (the two faces' \
             frames differ in size); both sides are kept\n"
        ),
        "{}",
        ran.stderr
    );
    // Prefer keeping a genuinely blank side to losing a mark.
    let d = dirs();
    let ran = run(
        spool_with(&d.scratch, &[&front, BLANK], false),
        complete(),
        &s,
        &FakeVision::standard(),
    );
    assert!(ran.stderr.contains("could not be made"), "{}", ran.stderr);
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
}

#[test]
fn a_single_sided_job_is_judged_side_by_side() {
    let (front, back) = sheet(false);
    let d = dirs();
    let mut s = show_through_settings(&d.out);
    s.dpi = DPI;
    let ran = run(
        simplex_spool(&d.scratch, &[&front, &back]),
        complete(),
        &s,
        &FakeVision::new(),
    );
    assert!(!ran.stderr.contains("joint"), "{}", ran.stderr);
    // The ghost alone is ink to the per-side rule: both kept.
    assert!(ran.result.blank_dropped.is_empty(), "{}", ran.stderr);
    assert!(ran.result.show_through_dropped.is_empty(), "{}", ran.stderr);
}

/// The job on a folder of real duplex frames (`side-NNNN.jpg`, 300 dpi,
/// page geometry `mac` on Letter, `--blank-check show-through`, a fake
/// Vision that reads nothing unless `SCAND_JOINT_REAL_VISION=1` selects
/// the real Apple Vision reader): its log (numbers only) on stderr and the
/// sides dropped. `SCAND_JOINT_SIDES` names the folder;
/// `SCAND_JOINT_THRESHOLD` sets `--blank-threshold` (0: no blank check,
/// to compare the time and memory), `SCAND_JOINT_WORKERS` the workers
/// (default 8). Run in release with `--ignored --nocapture`.
#[test]
#[ignore = "needs a folder of real frames"]
fn real_sheets() {
    use crate::esci2::session::ScanSink;
    use crate::esci2::token::{ImageFormat, PageEnd, PageStart, ParaParams, Side};
    use crate::geometry::StandardSize;
    use crate::spool::{JobParams, Phase, Spool};
    let dir = std::path::PathBuf::from(std::env::var("SCAND_JOINT_SIDES").unwrap());
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("side-"))
                && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("jpg"))
        })
        .collect();
    files.sort();
    let d = dirs();
    let mut spool = Spool::create(
        &d.scratch.path("spool"),
        "job-1",
        super::started(),
        JobParams::from_para(&ParaParams {
            skew: false,
            crop: false,
            ..ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 50 })
        })
        .with_geometry(super::PageGeometry::Mac, StandardSize::Letter),
        crate::spool::test_info(&d.scratch.path("out")),
        crate::spool::test_limits(),
    )
    .unwrap();
    for (i, path) in files.iter().enumerate() {
        let side = if i % 2 == 0 { Side::A } else { Side::B };
        let (width, height) = (2550, 3300);
        spool
            .side_started(
                side,
                PageStart {
                    width,
                    padding: 0,
                    height_estimate: height,
                },
            )
            .unwrap();
        spool.data(side, &std::fs::read(path).unwrap()).unwrap();
        spool.side_ended(side, PageEnd { width, height }).unwrap();
    }
    spool.set_phase(Phase::Scanned, None).unwrap();
    let mut s = show_through_settings(&d.out);
    s.keep_spool = false;
    s.dpi = 300.0;
    s.workers = std::env::var("SCAND_JOINT_WORKERS").map_or(8, |w| w.parse().unwrap());
    if let Ok(t) = std::env::var("SCAND_JOINT_THRESHOLD") {
        s.blank_threshold = t.parse().unwrap();
    }
    let started = std::time::Instant::now();
    let (result, stderr) = if std::env::var_os("SCAND_JOINT_REAL_VISION").is_some_and(|v| v == "1")
    {
        let mut err = Vec::new();
        let result = super::finish(
            spool,
            complete(),
            &s,
            &crate::pipeline::cli::vision_recognize,
            &crate::scan::name::NoSuggestion,
            super::started(),
            &mut err,
        );
        (result, String::from_utf8(err).unwrap())
    } else {
        let ran = run(spool, complete(), &s, &FakeVision::new());
        (ran.result, ran.stderr)
    };
    eprintln!("{stderr}");
    eprintln!(
        "dropped blank {:?}, show-through {:?}, {:.2} s",
        result.blank_dropped,
        result.show_through_dropped,
        started.elapsed().as_secs_f64()
    );
}

#[test]
fn with_page_geometry_mac_the_decision_is_made_with_the_plan_where_the_sheet_is_placed() {
    use crate::pipeline::place::tests::{DPI as PLACE_DPI, frame};
    let (front, back) = (frame(1.0, false), frame(1.0, true));
    let d = dirs();
    let vision = FakeVision::standard();
    let mut s = settings(&d.out);
    s.blank_check = BlankCheck::Pixels;
    s.dpi = PLACE_DPI;
    let ran = run(
        placed_spool(&d.scratch, &[&front, &back]),
        complete(),
        &s,
        &vision,
    );
    assert_eq!(ran.result.blank_dropped, [2], "{}", ran.stderr);
    let at = |needle: &str| ran.stderr.find(needle).unwrap();
    assert!(at("page geometry: sheet 1") < at("blank check: sides 1 and 2: joint decision ("));
    assert!(
        line(&ran.stderr, 2).ends_with(
            ", blank, plain rule blank (agrees), as scanned blank, production rule blank (0 \
             dark, 0 not explained), dropped: blank"
        ),
        "{}",
        ran.stderr
    );
    let Document::Published { pages, .. } = &ran.result.document else {
        panic!("{}", ran.stderr)
    };
    assert_eq!(*pages, 1);
}
