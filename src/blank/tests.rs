//! The blank-side rule on synthetic pixel buffers (no decoder involved).

use super::{KeepReason, Params, Verdict, assess};
use crate::imageio::GrayImage;

const W: u32 = 700;
const H: u32 = 1000;
const PAPER: u8 = 250;

/// A page of one flat level.
fn flat(level: u8) -> Vec<u8> {
    vec![level; (W * H) as usize]
}

fn image(pixels: Vec<u8>) -> GrayImage {
    GrayImage::new(W, H, pixels).expect("a W x H buffer")
}

/// Fill the rectangle `x..x+w`, `y..y+h` (clipped to the page) with `level`.
fn fill(pixels: &mut [u8], x: u32, y: u32, w: u32, h: u32, level: u8) {
    for row in y..(y + h).min(H) {
        for col in x..(x + w).min(W) {
            pixels[(row * W + col) as usize] = level;
        }
    }
}

/// A small deterministic generator (a linear congruential one is enough to
/// scatter specks), so the tests need no random-number crate.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        u32::try_from((self.0 >> 33) % u64::from(below)).unwrap()
    }
}

/// `count` single pixels of `level` scattered over the interior (clear of the
/// margin band).
fn specks(pixels: &mut [u8], count: u32, level: u8, seed: u64) {
    let mut rng = Lcg(seed);
    for _ in 0..count {
        let x = 40 + rng.next(W - 80);
        let y = 40 + rng.next(H - 80);
        pixels[(y * W + x) as usize] = level;
    }
}

/// A line of "text": `glyphs` blocks of 5 x 14 pixels, 12 pixels apart.
fn text_line(pixels: &mut [u8], x: u32, y: u32, glyphs: u32, level: u8) {
    for g in 0..glyphs {
        fill(pixels, x + g * 12, y, 5, 14, level);
    }
}

fn verdict(pixels: Vec<u8>) -> Verdict {
    assess(&image(pixels), &Params::default())
}

#[track_caller]
fn assert_blank(v: Verdict) {
    assert!(v.is_blank(), "expected a blank candidate, got {v:?}");
}

#[track_caller]
fn assert_ink(v: Verdict) -> f64 {
    match v {
        Verdict::Keep(KeepReason::Ink { dark_fraction, .. }) => dark_fraction,
        other => panic!("expected the side to be kept for ink, got {other:?}"),
    }
}

#[test]
fn clean_white_paper_is_blank() {
    match verdict(flat(PAPER)) {
        Verdict::Blank {
            level,
            dark_fraction,
        } => {
            assert_eq!(level, PAPER);
            assert!(dark_fraction.abs() < f64::EPSILON);
        }
        other @ Verdict::Keep(_) => panic!("{other:?}"),
    }
}

#[test]
fn light_speckle_and_a_few_dark_specks_are_blank() {
    let mut pixels = flat(PAPER);
    // Thousands of faint specks (not 20 % under the paper) ...
    specks(&mut pixels, 4000, 225, 1);
    // ... and a few really dark ones (dust): under the threshold.
    specks(&mut pixels, 30, 90, 2);
    assert_blank(verdict(pixels));
}

#[test]
fn shadow_inside_the_margin_band_is_ignored() {
    let mut pixels = flat(PAPER);
    // 2 % of the width at the left and right edges, 2 % of the height at the
    // top and bottom: all inside the 3 % band.
    fill(&mut pixels, 0, 0, 14, H, 20);
    fill(&mut pixels, W - 14, 0, 14, H, 20);
    fill(&mut pixels, 0, 0, W, 20, 20);
    fill(&mut pixels, 0, H - 20, W, 20, 20);
    assert_blank(verdict(pixels));
}

#[test]
fn shadow_wider_than_the_margin_band_counts_as_ink() {
    let mut pixels = flat(PAPER);
    fill(&mut pixels, 0, 0, 60, H, 20);
    let fraction = assert_ink(verdict(pixels));
    assert!(fraction > 0.01, "{fraction}");
}

#[test]
fn one_line_of_text_is_kept() {
    let mut pixels = flat(PAPER);
    text_line(&mut pixels, 100, 300, 40, 30);
    let fraction = assert_ink(verdict(pixels));
    // 40 glyphs of 70 pixels in about 0.6 million interior pixels.
    assert!(fraction > 0.003, "{fraction}");
}

#[test]
fn a_line_of_text_is_kept_on_grey_paper_too() {
    let mut pixels = flat(190);
    text_line(&mut pixels, 100, 300, 40, 60);
    assert_ink(verdict(pixels));
}

#[test]
fn light_pencil_marks_are_kept() {
    let mut pixels = flat(PAPER);
    // Three thin strokes, 2 pixels wide, at 170 (32 % under the paper).
    fill(&mut pixels, 100, 200, 2, 140, 170);
    fill(&mut pixels, 140, 210, 2, 120, 170);
    fill(&mut pixels, 300, 400, 90, 2, 170);
    assert_ink(verdict(pixels));
}

#[test]
fn marks_less_than_the_dark_ratio_under_the_paper_are_not_seen() {
    // The documented limit of the rule: 15 % under the paper is not "dark".
    let mut pixels = flat(PAPER);
    fill(&mut pixels, 100, 200, 200, 40, 215);
    assert_blank(verdict(pixels));
}

#[test]
fn a_small_dark_mark_over_the_threshold_is_kept() {
    // A 12 x 12 check-mark-sized blob: 144 pixels, over about 60.
    let mut pixels = flat(PAPER);
    fill(&mut pixels, 300, 500, 12, 12, 40);
    assert_ink(verdict(pixels));
}

#[test]
fn uniform_grey_paper_is_blank() {
    for level in [200, 190, 160] {
        match verdict(flat(level)) {
            Verdict::Blank { level: got, .. } => assert_eq!(got, level),
            other @ Verdict::Keep(_) => panic!("level {level}: {other:?}"),
        }
    }
}

#[test]
fn a_gentle_lighting_gradient_is_blank() {
    let mut pixels = flat(PAPER);
    for row in 0..H {
        for col in 0..W {
            // 250 on the left to 215 on the right: under 15 % apart.
            let level = 250 - (35 * col) / W;
            pixels[(row * W + col) as usize] = u8::try_from(level).unwrap();
        }
    }
    assert_blank(verdict(pixels));
}

#[test]
fn a_dark_page_is_never_blank_paper() {
    for level in [0, 60, 150, 159] {
        match verdict(flat(level)) {
            Verdict::Keep(KeepReason::NotPaper { level: got }) => assert_eq!(got, level),
            other => panic!("level {level}: {other:?}"),
        }
    }
}

#[test]
fn text_near_the_edge_but_outside_the_margin_is_kept() {
    let mut pixels = flat(PAPER);
    // Left edge of the text at x = 35 (5 %), past the 21 pixel band.
    text_line(&mut pixels, 35, 500, 40, 30);
    assert_ink(verdict(pixels));
}

#[test]
fn text_entirely_inside_the_margin_band_is_ignored() {
    // The documented limit: a page number in the band is not seen by the
    // pixel rule (the Vision confirmation is what protects it).
    let mut pixels = flat(PAPER);
    text_line(&mut pixels, 100, H - 25, 40, 30);
    assert_blank(verdict(pixels));
}

#[test]
fn the_threshold_is_exclusive_and_zero_never_drops() {
    let mut pixels = flat(PAPER);
    fill(&mut pixels, 100, 100, 10, 6, 30); // 60 dark pixels
    let image = image(pixels);
    let interior = f64::from((W - 2 * 21) * (H - 2 * 30));
    let at = 60.0 / interior;
    let params = |max_dark_fraction| Params {
        max_dark_fraction,
        ..Params::default()
    };
    // Exactly at the threshold: kept.
    assert_ink(assess(&image, &params(at)));
    // A little above: blank.
    assert_blank(assess(&image, &params(at * 1.01)));
    // Zero: never blank, not even a clean page.
    assert_ink(assess(
        &GrayImage::new(W, H, flat(PAPER)).unwrap(),
        &params(0.0),
    ));
}

#[test]
fn an_image_with_no_interior_is_kept() {
    for (w, h) in [(1, 1), (2, 2), (2, 40), (40, 2)] {
        let image = GrayImage::new(w, h, vec![PAPER; (w * h) as usize]).unwrap();
        assert_eq!(
            assess(&image, &Params::default()),
            Verdict::Keep(KeepReason::NoInterior),
            "{w}x{h}"
        );
    }
}

#[test]
fn a_margin_of_half_or_more_leaves_no_interior() {
    let params = Params {
        margin: 0.5,
        ..Params::default()
    };
    assert_eq!(
        assess(&image(flat(PAPER)), &params),
        Verdict::Keep(KeepReason::NoInterior)
    );
}

#[test]
fn a_negative_or_nan_margin_is_no_margin() {
    let mut pixels = flat(PAPER);
    fill(&mut pixels, 0, 0, 14, H, 20);
    for margin in [-1.0, f64::NAN] {
        let params = Params {
            margin,
            ..Params::default()
        };
        assert_ink(assess(&image(pixels.clone()), &params));
    }
}

#[test]
fn gray_image_new_checks_its_buffer() {
    assert!(GrayImage::new(2, 2, vec![0; 4]).is_some());
    assert!(GrayImage::new(2, 2, vec![0; 3]).is_none());
    assert!(GrayImage::new(0, 2, Vec::new()).is_none());
    assert!(GrayImage::new(2, 0, Vec::new()).is_none());
}

#[test]
fn the_defaults_are_the_documented_constants() {
    let p = Params::default();
    assert!((p.margin - 0.03).abs() < f64::EPSILON);
    assert_eq!(p.min_paper_level, 160);
    assert!((p.dark_ratio - 0.80).abs() < f64::EPSILON);
    assert!((p.max_dark_fraction - 0.0001).abs() < f64::EPSILON);
}
