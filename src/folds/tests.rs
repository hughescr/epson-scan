//! Folds on synthetic duplex sheets (no decoder involved): a sheet of
//! textured paper, both faces in their scanned frames (the back mirrored
//! left to right against the front), at a resolution where a millimetre is
//! about three pixels.

// Pixel coordinates and levels.
#![allow(clippy::many_single_char_names)]

use super::plane::sliding_median;
use super::{Axis, Face, PixelClass, attribute_sheet, detect};
use crate::blank::Params;
use crate::imageio::GrayImage;

const W: usize = 700;
const H: usize = 900;
const DPI: f64 = 80.0;
const PAPER: f64 = 226.0;
/// The back lies this many rows lower than the front (registration).
const BACK_SHIFT: f64 = 2.0;

/// A small deterministic generator for paper texture.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let u = (self.0 >> 11) as f64 / (1_u64 << 53) as f64;
        u
    }
}

/// A face being drawn, in levels (rounded and clamped when finished).
struct Face2 {
    px: Vec<f64>,
    mirror: bool,
}

impl Face2 {
    fn paper(seed: u64, mirror: bool) -> Self {
        Self::textured(seed, mirror, 6.0)
    }

    /// Paper with texture of `spread` levels from lightest to darkest.
    fn textured(seed: u64, mirror: bool, spread: f64) -> Self {
        let mut rng = Lcg(seed);
        Self {
            px: (0..W * H)
                .map(|_| PAPER + (rng.unit() - 0.5) * spread)
                .collect(),
            mirror,
        }
    }

    /// The sheet's column under this face's column `x`.
    fn sheet_x(&self, x: usize) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let x = if self.mirror { W - 1 - x } else { x } as f64;
        x
    }

    /// A crease along `row(sheet x)`: the paper `step` levels lighter after
    /// the line than before it (half each way), and a core `core(sheet x)`
    /// levels deep (negative: a ridge) about 1 px wide.
    fn crease(&mut self, row: &dyn Fn(f64) -> f64, step: f64, core: &dyn Fn(f64) -> f64) {
        let shift = if self.mirror { BACK_SHIFT } else { 0.0 };
        for y in 0..H {
            for x in 0..W {
                let sx = self.sheet_x(x);
                #[allow(clippy::cast_precision_loss)]
                let d = y as f64 - (row(sx) + shift);
                let light = step * ((1.0 / (1.0 + (-d / 1.5).exp())) - 0.5);
                let shade = -core(sx) * (-d * d / (2.0 * 1.1 * 1.1)).exp();
                self.px[y * W + x] += light + shade;
            }
        }
    }

    /// Darken the pixels within `half` of the polyline `pts` (this face's own
    /// pixel coordinates) by `strength` levels, as ink over whatever shading
    /// is there; returns the mask of the pixels drawn.
    fn ink(&mut self, pts: &[(f64, f64)], half: f64, strength: f64) -> Vec<bool> {
        let mut mask = vec![false; W * H];
        for seg in pts.windows(2) {
            let ((x0, y0), (x1, y1)) = (seg[0], seg[1]);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let n = ((x1 - x0).hypot(y1 - y0) * 4.0).ceil().max(1.0) as usize;
            for i in 0..=n {
                #[allow(clippy::cast_precision_loss)]
                let f = i as f64 / n as f64;
                let (x, y) = (x0 + (x1 - x0) * f, y0 + (y1 - y0) * f);
                #[allow(clippy::cast_possible_truncation)]
                for yy in (y - half).round() as isize..=(y + half).round() as isize {
                    #[allow(clippy::cast_possible_truncation)]
                    for xx in (x - half).round() as isize..=(x + half).round() as isize {
                        #[allow(clippy::cast_possible_wrap)]
                        if xx >= 0 && yy >= 0 && xx < W as isize && yy < H as isize {
                            #[allow(clippy::cast_sign_loss)]
                            let i = yy as usize * W + xx as usize;
                            mask[i] = true;
                        }
                    }
                }
            }
        }
        for (p, &m) in self.px.iter_mut().zip(&mask) {
            if m {
                *p -= strength;
            }
        }
        mask
    }

    fn image(&self) -> GrayImage {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let px = self
            .px
            .iter()
            .map(|&v| v.round().clamp(0.0, 255.0) as u8)
            .collect();
        #[allow(clippy::cast_possible_truncation)]
        GrayImage::new(W as u32, H as u32, px).expect("a W x H buffer")
    }
}

/// A fold across the sheet at `row`, as both faces show it: the same
/// lighting step on both, a shadow valley on the front and a highlight
/// ridge on the back. The valley's depth wanders slowly along the fold
/// about the depth at which its core turns dark, so that the paper texture
/// breaks its dark pixels into short dashes, as on real weak-face creases.
fn folded(row: &dyn Fn(f64) -> f64) -> (Face2, Face2) {
    let mut front = Face2::textured(1, false, 16.0);
    let mut back = Face2::textured(2, true, 16.0);
    let valley = |x: f64| 46.0 + 3.0 * (x / 40.0).sin();
    front.crease(row, 22.0, &valley);
    back.crease(row, 22.0, &|_| -14.0);
    (front, back)
}

fn level_row(_: f64) -> f64 {
    430.0
}

/// The blank rule's limit, in dark pixels, for these images.
fn limit(at: &super::Attribution) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let l = at.interior as f64 * Params::default().max_dark_fraction;
    l
}

#[track_caller]
fn no_mark_pixel_is_crease(at: &super::Attribution, mask: &[bool]) -> u64 {
    let mut dark = 0;
    for (i, &m) in mask.iter().enumerate() {
        if !m {
            continue;
        }
        let c = at.classes()[i];
        assert_ne!(c, PixelClass::Crease, "a mark pixel was taken for crease");
        dark += u64::from(c == PixelClass::Dark);
    }
    dark
}

#[test]
fn a_valley_and_ridge_pair_on_two_faces_is_a_fold_and_its_shadow_is_explained() {
    let (front, back) = folded(&level_row);
    let (f, b) = (front.image(), back.image());
    let folds = detect(&f, &b, DPI);
    assert_eq!(folds.len(), 1, "{folds:?}");
    let fold = &folds[0];
    assert_eq!(fold.axis, Axis::Across);
    #[allow(clippy::cast_precision_loss)]
    let expect = 430.0 / H as f64;
    assert!((fold.position - expect).abs() < 0.01, "{}", fold.position);
    assert!(fold.slope_deg.abs() < 0.3, "{}", fold.slope_deg);
    assert!(fold.confidence > 0.7, "{}", fold.confidence);
    assert_eq!(fold.support.0, fold.support.1);
    // Both faces step the same way; the front shows the valley, the back
    // (a ridge on the step) much less of one.
    assert!(fold.front.step > 10.0 && fold.back.step > 10.0, "{fold:?}");
    assert!(
        fold.front.dip < -20.0 && fold.back.dip > fold.front.dip + 20.0,
        "{fold:?}"
    );

    let (af, ab) = attribute_sheet(&f, &b, &folds, DPI, &Params::default());
    // The front's crease is over the limit as scanned, and explained.
    #[allow(clippy::cast_precision_loss)]
    let dark = af.dark as f64;
    assert!(
        dark > 3.0 * limit(&af),
        "dark {} limit {}",
        af.dark,
        limit(&af)
    );
    #[allow(clippy::cast_precision_loss)]
    let remaining = af.remaining() as f64;
    assert!(remaining < limit(&af), "{af:?}");
    assert_eq!(ab.dark, 0);
}

#[test]
fn a_printed_rule_across_the_page_is_not_a_fold() {
    let mut front = Face2::paper(3, false);
    let mut back = Face2::paper(4, true);
    // A 2-pixel black rule across the front, its show-through on the back.
    let rule: Vec<(f64, f64)> = vec![(20.0, 400.0), (680.0, 400.0)];
    front.ink(&rule, 0.5, 200.0);
    let shadow: Vec<(f64, f64)> = vec![(20.0, 400.0 + BACK_SHIFT), (680.0, 400.0 + BACK_SHIFT)];
    back.ink(&shadow, 0.5, 18.0);
    let folds = detect(&front.image(), &back.image(), DPI);
    assert!(folds.is_empty(), "{folds:?}");
}

#[test]
fn a_rule_drawn_exactly_on_a_fold_stays_content() {
    let (mut front, back) = folded(&level_row);
    // 1 pixel wide, 80 mm, on the crease's core, from faint pencil to pen.
    for strength in [40.0, 60.0, 100.0, 140.0] {
        let mut f = Face2 {
            px: front.px.clone(),
            mirror: false,
        };
        let mask = f.ink(&[(150.0, 430.0), (400.0, 430.0)], 0.0, strength);
        let (fi, bi) = (f.image(), back.image());
        let folds = detect(&fi, &bi, DPI);
        assert_eq!(folds.len(), 1, "{folds:?}");
        let (af, _) = attribute_sheet(&fi, &bi, &folds, DPI, &Params::default());
        let kept = no_mark_pixel_is_crease(&af, &mask);
        assert!(kept > 200, "{kept}");
        #[allow(clippy::cast_precision_loss)]
        let remaining = af.remaining() as f64;
        assert!(remaining > limit(&af), "{af:?}");
    }
    // The same rule printed over the whole width.
    let mask = front.ink(&[(10.0, 430.0), (690.0, 430.0)], 0.5, 200.0);
    let (fi, bi) = (front.image(), back.image());
    let folds = detect(&fi, &bi, DPI);
    let (af, _) = attribute_sheet(&fi, &bi, &folds, DPI, &Params::default());
    assert!(no_mark_pixel_is_crease(&af, &mask) > 1000);
}

#[test]
fn a_signature_crossing_a_fold_stays_content() {
    let (mut front, back) = folded(&level_row);
    // A wavy stroke crossing the crease back and forth over 60 mm, and a
    // tick across it.
    let sig: Vec<(f64, f64)> = (0..190)
        .map(|i| {
            let x = 200.0 + f64::from(i);
            (x, 430.0 + 9.0 * (f64::from(i) / 9.0).sin())
        })
        .collect();
    let mut mask = front.ink(&sig, 0.5, 130.0);
    let tick = front.ink(
        &[(500.0, 425.0), (506.0, 436.0), (520.0, 410.0)],
        0.0,
        110.0,
    );
    for (m, t) in mask.iter_mut().zip(&tick) {
        *m |= *t;
    }
    let (fi, bi) = (front.image(), back.image());
    let folds = detect(&fi, &bi, DPI);
    assert_eq!(folds.len(), 1, "{folds:?}");
    let (af, _) = attribute_sheet(&fi, &bi, &folds, DPI, &Params::default());
    let kept = no_mark_pixel_is_crease(&af, &mask);
    assert!(kept > 300, "{kept}");
}

#[test]
fn dark_pixels_another_cause_explains_do_not_protect_but_marks_do() {
    let (front, back) = folded(&level_row);
    // Strokes crossing the crease: as show-through of the other face's
    // print (explained elsewhere), and as a mark of this face.
    let strokes: Vec<Vec<(f64, f64)>> = (0..6)
        .map(|k| {
            let x = 120.0 + 90.0 * f64::from(k);
            vec![(x, 418.0), (x + 6.0, 442.0)]
        })
        .collect();
    let mut drawn = Face2 {
        px: front.px.clone(),
        mirror: false,
    };
    let mut mask = vec![false; W * H];
    for s in &strokes {
        for (m, d) in mask.iter_mut().zip(drawn.ink(s, 0.5, 90.0)) {
            *m |= d;
        }
    }
    let (fi, bi) = (drawn.image(), back.image());
    let folds = detect(&fi, &bi, DPI);
    assert_eq!(folds.len(), 1, "{folds:?}");
    let p = Params::default();
    // As marks: none of them is crease, and the crease about them is given
    // back.
    let (marked, _) = super::attribute_sheet(&fi, &bi, &folds, DPI, &p);
    let kept = no_mark_pixel_is_crease(&marked, &mask);
    assert!(kept > 100, "{kept}");
    assert!(marked.protected > 0, "{marked:?}");
    // Explained by another cause (lifted to paper, as the joint decision
    // lifts show-through): still none is crease, and the crease about them
    // is no longer given back.
    let lifted: Vec<u8> = fi
        .pixels()
        .iter()
        .zip(&mask)
        .map(|(&v, &m)| if m { u8::MAX } else { v })
        .collect();
    let plain = GrayImage::new(fi.width(), fi.height(), lifted).unwrap();
    let (other, _) =
        super::attribute_sheet_explained(&fi, &bi, &folds, DPI, &p, [Some(&plain), None]);
    no_mark_pixel_is_crease(&other, &mask);
    assert!(
        other.crease > marked.crease + 20,
        "{} vs {}",
        other.crease,
        marked.crease
    );
    // An explanation of another size is ignored.
    let small = GrayImage::new(10, 10, vec![255; 100]).unwrap();
    let (ignored, _) =
        super::attribute_sheet_explained(&fi, &bi, &folds, DPI, &p, [Some(&small), None]);
    assert_eq!(ignored.crease, marked.crease);
}

#[test]
fn a_slanted_and_bowed_crease_is_followed() {
    // 1.5 degrees, and its middle 2 mm off the chord through its ends.
    let slope = 1.5_f64.to_radians().tan();
    let sag = 2.0 * DPI / 25.4;
    let row = move |x: f64| {
        let u = (x - 350.0) / 350.0;
        470.0 + slope * (x - 350.0) + sag * (1.0 - u * u)
    };
    let (front, back) = folded(&row);
    let (f, b) = (front.image(), back.image());
    let folds = detect(&f, &b, DPI);
    assert_eq!(folds.len(), 1, "{folds:?}");
    let fold = &folds[0];
    assert!((fold.slope_deg - 1.5).abs() < 0.4, "{}", fold.slope_deg);
    assert!(fold.bow_mm.abs() > 0.8, "{}", fold.bow_mm);
    for x in [60.0, 200.0, 350.0, 500.0, 640.0] {
        #[allow(clippy::cast_precision_loss)]
        let traced = fold.trace(Face::Front, (x + 0.5) / W as f64) * H as f64;
        assert!(
            (traced - row(x)).abs() < 3.0,
            "at {x}: {traced} vs {}",
            row(x)
        );
    }
    let (af, _) = attribute_sheet(&f, &b, &folds, DPI, &Params::default());
    #[allow(clippy::cast_precision_loss)]
    let remaining = af.remaining() as f64;
    assert!(af.dark > 0 && remaining < limit(&af), "{af:?}");
}

#[test]
fn a_line_on_one_face_only_is_not_a_fold() {
    // The front has a crease's lighting and core; the back is flat paper.
    let mut front = Face2::paper(5, false);
    front.crease(&level_row, 22.0, &|_| 40.0);
    let back = Face2::paper(6, true);
    let folds = detect(&front.image(), &back.image(), DPI);
    assert!(folds.is_empty(), "{folds:?}");
}

#[test]
fn flat_paper_and_faces_of_different_sizes_have_no_folds() {
    let (f, b) = (
        Face2::paper(7, false).image(),
        Face2::paper(8, true).image(),
    );
    assert!(detect(&f, &b, DPI).is_empty());
    let small = GrayImage::new(10, 10, vec![200; 100]).unwrap();
    assert!(detect(&f, &small, DPI).is_empty());
    let (af, ab) = attribute_sheet(&f, &b, &[], DPI, &Params::default());
    assert_eq!((af.crease, ab.crease), (0, 0));
}

#[test]
fn the_dark_count_is_the_blank_rules() {
    let (front, back) = folded(&level_row);
    let (f, b) = (front.image(), back.image());
    let (af, _) = attribute_sheet(&f, &b, &[], DPI, &Params::default());
    assert!(af.dark > 0);
    match crate::blank::assess(&f, &Params::default()) {
        crate::blank::Verdict::Keep(crate::blank::KeepReason::Ink {
            dark_fraction,
            level,
        })
        | crate::blank::Verdict::Blank {
            dark_fraction,
            level,
        } => {
            #[allow(clippy::cast_precision_loss)]
            let ours = af.dark as f64 / af.interior as f64;
            assert!(
                (ours - dark_fraction).abs() < 1e-12,
                "{ours} {dark_fraction}"
            );
            assert_eq!(af.level, level);
        }
        other @ crate::blank::Verdict::Keep(_) => panic!("{other:?}"),
    }
}

#[test]
fn the_sliding_median_is_the_sorted_middle() {
    let mut rng = Lcg(9);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let v: Vec<u8> = (0..300).map(|_| (rng.unit() * 255.0) as u8).collect();
    for window in [1, 2, 7, 15, 40] {
        let fast = sliding_median(&v, window);
        assert_eq!(fast.len(), v.len() - window + 1);
        for (i, &m) in fast.iter().enumerate() {
            let mut s = v[i..i + window].to_vec();
            s.sort_unstable();
            assert_eq!(m, s[window / 2], "window {window} at {i}");
        }
    }
}
