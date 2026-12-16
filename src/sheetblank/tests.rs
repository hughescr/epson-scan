//! Synthetic sheets for the joint blank decision: a face of text-like
//! print, the other face's ghost of it (and the print face's ghost of the
//! other face's marks) at a known strength, blur and sub-pixel offset;
//! creases, the scanner's backing beside a narrow sheet, and marks.

// Test pictures are small; their casts are of pixel coordinates.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names
)]

use super::{Error, Params, SheetVerdict, judge_and_clean, judge_sheet, thumb};
use crate::geometry::Affine;
use crate::imageio::RgbaImage;

/// 8.5 x 11 in at 150 dpi.
const DPI: f64 = 150.0;
const W: usize = 1275;
const H: usize = 1650;
const PAPER: f32 = 238.0;
/// Relative darkness of print under paper.
const INK: f32 = 0.85;
/// Where a point of the mirrored back lies on the front: `x + A`, `y + C`
/// (the usual offsets at 150 dpi, off the whole pixel).
const A: f32 = 0.37;
const C: f32 = -3.3;
/// The paper's spread, pixels (1 px at 300 dpi).
const BLUR: f32 = 0.5;
/// A region of the front with no print, `(x0, y0, x1, y1)`.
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
    fn unit(&mut self) -> f32 {
        self.next() as f32 / (1_u64 << 31) as f32
    }
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next() as usize) % (hi - lo)
    }
    fn noise(&mut self, sd: f32) -> f32 {
        let s: f32 = (0..4).map(|_| self.unit()).sum();
        (s - 2.0) * sd * 3.0_f32.sqrt()
    }
}

/// Text-like print (1 ink) over the whole page but [`HOLE`].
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
                let tall = if rng.unit() < 0.2 { 5 } else { 0 };
                if !in_hole(cx, y) {
                    for yy in y - tall..y + 11 {
                        for xx in cx..cx + stroke {
                            ink[yy * W + xx] = 1.0;
                        }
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

/// A Gaussian blur, across then down.
fn blur(plane: &[f32], sigma: f32) -> Vec<f32> {
    let r = (sigma * 3.0).ceil() as isize;
    let taps: Vec<f32> = (-r..=r)
        .map(|d| (-(d * d) as f32 / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f32 = taps.iter().sum();
    let taps: Vec<f32> = taps.iter().map(|t| t / sum).collect();
    let mut across = vec![0_f32; W * H];
    for y in 0..H {
        for (k, &t) in taps.iter().enumerate() {
            let d = k as isize - r;
            for x in 0..W {
                let xx = (x as isize + d).clamp(0, W as isize - 1) as usize;
                across[y * W + x] += t * plane[y * W + xx];
            }
        }
    }
    let mut out = vec![0_f32; W * H];
    for y in 0..H {
        for (k, &t) in taps.iter().enumerate() {
            let yy = (y as isize + k as isize - r).clamp(0, H as isize - 1) as usize;
            for x in 0..W {
                out[y * W + x] += t * across[yy * W + x];
            }
        }
    }
    out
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

/// A layer of the sheet (front coordinates) as the back sees it.
fn onto_back(front: &[f32]) -> Vec<f32> {
    let mut out = vec![0_f32; W * H];
    for y in 0..H {
        for x in 0..W {
            out[y * W + x] = sample(front, (W - 1 - x) as f32 + A, y as f32 + C);
        }
    }
    out
}

/// A layer of the back (as scanned) as the front sees it.
fn onto_front(back: &[f32]) -> Vec<f32> {
    let mut out = vec![0_f32; W * H];
    for y in 0..H {
        for x in 0..W {
            out[y * W + x] = sample(back, (W - 1) as f32 - (x as f32 - A), y as f32 - C);
        }
    }
    out
}

/// A face: paper, own print (relative darkness), the other face's ghost
/// (relative darkness, blurred) at strength `k`, an own mark of coverage
/// `mark` at level `mark_level`, noise.
fn face(own: &[f32], ghost: &[f32], k: f32, mark: Option<(&[f32], f32)>, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    (0..W * H)
        .map(|i| {
            let mut v = PAPER * (1.0 - own[i]) - PAPER * k * ghost[i];
            if let Some((cover, level)) = mark
                && cover[i] > 0.0
                && level < v
            {
                v -= cover[i] * (v - level);
            }
            (v + rng.noise(3.0)).round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

fn rgba(px: &[u8]) -> RgbaImage {
    let bytes = px.iter().flat_map(|&v| [v, v, v, 255]).collect();
    RgbaImage::new(W as u32, H as u32, bytes).expect("size")
}

/// A pen stroke of radius `r` along `points` (front coordinates), into
/// `cover`.
fn stroke(cover: &mut [f32], points: &[(f32, f32)], r: f32) {
    for pair in points.windows(2) {
        let ((x0, y0), (x1, y1)) = (pair[0], pair[1]);
        let steps = ((x1 - x0).hypot(y1 - y0) * 4.0).ceil().max(1.0) as usize;
        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let (cx, cy) = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
            let ri = r.ceil() as isize;
            for dy in -ri..=ri {
                for dx in -ri..=ri {
                    let (x, y) = (cx.round() as isize + dx, cy.round() as isize + dy);
                    if x >= 0
                        && y >= 0
                        && (x as usize) < W
                        && (y as usize) < H
                        && (x as f32 - cx).hypot(y as f32 - cy) <= r
                    {
                        cover[y as usize * W + x as usize] = 1.0;
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Mark {
    Signature,
    RuledLine,
    Tick,
    Pencil,
}

/// The mark's coverage (front coordinates) with its top-left near
/// `(x0, y0)`, and its level.
fn mark(kind: Mark, (x0, y0): (f32, f32)) -> (Vec<f32>, f32) {
    let mut cover = vec![0_f32; W * H];
    match kind {
        Mark::Signature => {
            let pts: Vec<(f32, f32)> = (0..=300)
                .map(|t| {
                    let t = t as f32;
                    (
                        x0 + t + 14.0 * (t / 6.0).cos(),
                        y0 + 30.0 + 22.0 * (t / 8.0).sin() + 9.0 * (t / 2.7 + 1.0).sin(),
                    )
                })
                .collect();
            stroke(&mut cover, &pts, 1.5);
            (cover, 155.0)
        }
        Mark::RuledLine => {
            for y in y0 as usize..y0 as usize + 2 {
                for x in x0 as usize..x0 as usize + 400 {
                    cover[y * W + x] = 1.0;
                }
            }
            (cover, 60.0)
        }
        Mark::Tick => {
            stroke(
                &mut cover,
                &[(x0, y0 + 60.0), (x0 + 30.0, y0 + 96.0), (x0 + 95.0, y0)],
                1.5,
            );
            (cover, 60.0)
        }
        Mark::Pencil => {
            let pts: Vec<(f32, f32)> = (0..=330)
                .map(|t| {
                    let t = t as f32;
                    (x0 + t, y0 + 20.0 + 12.0 * (t / 5.0).sin())
                })
                .collect();
            stroke(&mut cover, &pts, 1.5);
            (cover, 175.0)
        }
    }
}

/// A sheet: the front prints `ink`, the back shows it at strength `k` and
/// carries `mark` (if any; front coordinates), and the front shows the
/// mark likewise. Front and back frames as scanned.
fn sheet(ink: &[f32], k: f32, mark: Option<&(Vec<f32>, f32)>) -> (RgbaImage, RgbaImage) {
    let print = blur(&ink.iter().map(|&v| v * INK).collect::<Vec<_>>(), BLUR);
    let back_ghost = onto_back(&print);
    let back_mark = mark.map(|(cover, level)| (onto_back(cover), *level));
    let back = face(
        &vec![0.0; W * H],
        &back_ghost,
        k,
        back_mark.as_ref().map(|(c, l)| (c.as_slice(), *l)),
        12,
    );
    let front_ghost = back_mark.as_ref().map_or_else(
        || vec![0.0; W * H],
        |(cover, level)| {
            let dark: Vec<f32> = cover.iter().map(|&c| c * (PAPER - level) / PAPER).collect();
            onto_front(&blur(&dark, BLUR))
        },
    );
    let own: Vec<f32> = ink.iter().map(|&v| v * INK).collect();
    let front = face(&own, &front_ghost, k, None, 11);
    (rgba(&front), rgba(&back))
}

fn params() -> Params {
    Params::default()
}

/// Judge a sheet on its pages with show-through removed.
fn judge_cleaned(front: &RgbaImage, back: &RgbaImage) -> SheetVerdict {
    judge_and_clean(front, back, DPI, None, &params(), true)
        .expect("judged")
        .0
}

/// What `m` keeps on a sheet with nothing printed (blank front).
fn alone(m: &(Vec<f32>, f32)) -> u64 {
    let (_, back) = sheet(&vec![0.0; W * H], 0.0, Some(m));
    let front = rgba(&vec![PAPER as u8; W * H]);
    judge_sheet(&front, &back, DPI, None, &params())
        .expect("judged")
        .back
        .remainder
}

/// [`sheet`] with the paper's noise `sd` levels on the back (a JPEG at
/// quality 50 measured about 7).
fn noisy_sheet(ink: &[f32], k: f32, sd: f32) -> (RgbaImage, RgbaImage) {
    let (front, _) = sheet(ink, k, None);
    let print = blur(&ink.iter().map(|&v| v * INK).collect::<Vec<_>>(), BLUR);
    let ghost = onto_back(&print);
    let mut rng = Lcg(13);
    let back: Vec<u8> = ghost
        .iter()
        .map(|&g| {
            (PAPER - PAPER * k * g + rng.noise(sd))
                .round()
                .clamp(0.0, 255.0) as u8
        })
        .collect();
    (front, rgba(&back))
}

#[test]
fn a_ghost_of_the_print_is_blank_once_removed() {
    let ink = text(7);
    for (k, sd) in [(0.07, 3.0), (0.07, 8.0), (0.15, 8.0), (0.20, 8.0)] {
        let (front, back) = noisy_sheet(&ink, k, sd);
        let v = judge_cleaned(&front, &back);
        let scanned = judge_sheet(&front, &back, DPI, None, &params()).expect("judged");
        let b = &v.back;
        eprintln!(
            "ghost at {k}, noise {sd}: as scanned counted {} / cleaned counted {} remainder {} \
             limit {:.0}",
            scanned.back.counted, b.counted, b.remainder, b.limit
        );
        assert!(!v.front.blank, "the print face is kept");
        assert!(b.blank, "ghost at {k}: {b:?}");
        assert!(b.scanned.is_some());
        assert_eq!(b.counted, b.backing + b.crease + b.remainder);
        if k >= 0.20 {
            // The ghost keeps the page as scanned: its removal did it.
            assert!(!scanned.back.blank, "ghost at {k}");
            assert!(b.scanned.is_some_and(|s| !s.is_blank()));
        }
    }
}

#[test]
fn a_ghost_darker_than_a_fifth_of_the_paper_is_own_ink_to_the_fit() {
    // The fit takes a pixel over a fifth of the paper under it for own
    // ink: a ghost that dark everywhere is left, and the side kept.
    let (front, back) = sheet(&text(7), 0.30, None);
    let b = judge_cleaned(&front, &back).back;
    eprintln!(
        "ghost at 0.30: counted {} remainder {} limit {:.0}",
        b.counted, b.remainder, b.limit
    );
    assert!(!b.blank, "{b:?}");
}

#[test]
fn a_ghost_and_a_small_mark_away_from_the_print_is_kept() {
    let ink = text(7);
    let m = mark(Mark::Tick, (850.0, 1250.0));
    let (front, back) = sheet(&ink, 0.15, Some(&m));
    let b = judge_cleaned(&front, &back).back;
    assert!(!b.blank, "{b:?}");
    assert!(b.remainder as f64 > 2.0 * b.limit, "{b:?}");
}

#[test]
fn own_marks_opposite_print_are_kept() {
    let ink = text(7);
    // Away from the print (in the hole), straddling the hole's edge, and
    // directly over the print.
    let places = [(850.0, 1250.0), (620.0, 1100.0), (250.0, 480.0)];
    for kind in [Mark::Signature, Mark::RuledLine, Mark::Tick, Mark::Pencil] {
        for &at in &places {
            let m = mark(kind, at);
            let (front, back) = sheet(&ink, 0.15, Some(&m));
            let v = judge_cleaned(&front, &back);
            let b = &v.back;
            let a = alone(&m);
            eprintln!(
                "{kind:?} at {at:?}: alone {a} / counted {} remainder {} limit {:.0}",
                b.counted, b.remainder, b.limit
            );
            assert!(!v.front.blank);
            assert!(!b.blank, "{kind:?} at {at:?}: {b:?}");
            assert!(
                b.remainder * 5 >= a * 4,
                "{kind:?} at {at:?}: {} of {a} left",
                b.remainder
            );
        }
    }
}

/// [`text`] with a block of dense striped print (stripes 2 px wide every
/// `pitch` px) where the marks below lie.
fn striped(pitch: usize) -> Vec<f32> {
    let mut ink = text(7);
    for y in 435..565 {
        for x in 200..650 {
            ink[y * W + x] = if x % pitch < 2 && y % 14 < 12 {
                1.0
            } else {
                0.0
            };
        }
    }
    ink
}

#[test]
fn pen_lines_over_dense_print_are_kept() {
    for pitch in [4, 6] {
        let ink = striped(pitch);
        for (kind, at) in [
            (Mark::Signature, (260.0, 460.0)),
            (Mark::Tick, (400.0, 450.0)),
            (Mark::Pencil, (250.0, 470.0)),
        ] {
            let m = mark(kind, at);
            let (front, back) = sheet(&ink, 0.07, Some(&m));
            let b = judge_cleaned(&front, &back).back;
            let a = alone(&m);
            eprintln!(
                "{kind:?} over stripes {pitch}: alone {a} / counted {} remainder {}",
                b.counted, b.remainder
            );
            assert!(!b.blank, "{kind:?} over {pitch}: {b:?}");
            assert!(
                b.remainder * 5 >= a * 4,
                "{kind:?} over {pitch}: {} of {a}",
                b.remainder
            );
        }
    }
}

/// The front's row of a fold across the sheet.
const FOLD_ROW: f32 = 515.0;

/// `img` (grey) with a crease across it at `row(x)`: the paper `step`
/// levels lighter after the line than before it, and a core `core(x)`
/// levels deep (negative: a ridge) about a pixel wide.
fn creased(img: &RgbaImage, row: f32, step: f32, core: &dyn Fn(f32) -> f32) -> RgbaImage {
    let px: Vec<u8> = img
        .pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let (x, y) = ((i % W) as f32, (i / W) as f32);
            let d = y - row;
            let light = step * ((1.0 / (1.0 + (-d / 1.8).exp())) - 0.5);
            let shade = -core(x) * (-d * d / (2.0 * 1.3 * 1.3)).exp();
            (f32::from(p[0]) + light + shade).round().clamp(0.0, 255.0) as u8
        })
        .collect();
    rgba(&px)
}

/// The sheet of [`sheet`] folded across [`FOLD_ROW`]: a shadow valley on
/// the back (deep enough for the blank rule, wandering so that the noise
/// breaks it into dashes), a highlight on the front, the same lighting
/// step on both.
fn folded_sheet(ink: &[f32], k: f32, mark: Option<&(Vec<f32>, f32)>) -> (RgbaImage, RgbaImage) {
    let (front, back) = sheet(ink, k, mark);
    let front = creased(&front, FOLD_ROW, 22.0, &|_| -14.0);
    // A front point at row y lies on the back at row y - C.
    let back = creased(&back, FOLD_ROW - C, 22.0, &|x| 41.0 + 6.0 * (x / 9.0).sin());
    (front, back)
}

#[test]
fn a_crease_alone_is_explained() {
    let nothing = vec![0.0; W * H];
    let (front, back) = folded_sheet(&nothing, 0.0, None);
    let v = judge_sheet(&front, &back, DPI, None, &params()).expect("judged");
    let b = &v.back;
    eprintln!(
        "crease alone: counted {} crease {} remainder {}",
        b.counted, b.crease, b.remainder
    );
    assert_eq!(v.folds, 1);
    assert!(b.counted as f64 > 3.0 * b.limit, "{b:?}");
    assert!(b.blank, "{b:?}");
}

#[test]
fn marks_on_a_crease_over_a_ghost_are_kept() {
    let ink = text(7);
    let nothing = vec![0.0; W * H];
    // A tick and a signature crossing the crease and the ghost, and pencil
    // crossing them too; and the same on a sheet with no print.
    let marks = [
        (Mark::Tick, (600.0, FOLD_ROW - 60.0)),
        (Mark::Signature, (300.0, FOLD_ROW - 30.0)),
        (Mark::Pencil, (400.0, FOLD_ROW - 20.0)),
    ];
    for ((kind, at), ink) in marks.iter().flat_map(|&m| [(m, &ink), (m, &nothing)]) {
        let m = mark(kind, at);
        let (front, back) = folded_sheet(ink, 0.15, Some(&m));
        let b = judge_cleaned(&front, &back).back;
        let a = alone(&m);
        eprintln!(
            "{kind:?} on the crease: alone {a} / counted {} crease {} remainder {} returned {}",
            b.counted, b.crease, b.remainder, b.crease_returned
        );
        assert!(!b.blank, "{kind:?}: {b:?}");
        assert!(
            b.remainder * 5 >= a * 4,
            "{kind:?}: {} of {a} left",
            b.remainder
        );
    }
}

#[test]
fn a_dashed_rule_along_a_fold_is_not_crease() {
    // A back with the fold's lighting step but no shadow valley and a rule
    // at 175, 3 px thick, dashed along the fold.
    let flat = rgba(&vec![PAPER as u8; W * H]);
    let front = creased(&flat, FOLD_ROW, 22.0, &|_| -14.0);
    for (period, on) in [(24, 18), (30, 24), (15, 12), (20, 15)] {
        let mut px = creased(&flat, FOLD_ROW - C, 22.0, &|_| 0.0)
            .luminance()
            .pixels()
            .to_vec();
        let mut only = vec![PAPER as u8; W * H];
        for y in 517..520 {
            for x in 40..1235 {
                if x % period < on {
                    px[y * W + x] = 175;
                    only[y * W + x] = 175;
                }
            }
        }
        let v = judge_sheet(&front, &rgba(&px), DPI, None, &params()).expect("judged");
        let a = judge_sheet(&flat, &rgba(&only), DPI, None, &params()).expect("judged");
        let b = &v.back;
        eprintln!(
            "rule {on} on / {} off: alone {} / counted {} crease {} remainder {}",
            period - on,
            a.back.remainder,
            b.counted,
            b.crease,
            b.remainder
        );
        assert!(!b.blank, "{period}/{on}: {b:?}");
        assert!(
            b.remainder * 5 >= a.back.remainder * 4,
            "{period}/{on}: {} of {} left",
            b.remainder,
            a.back.remainder
        );
    }
}

#[test]
fn the_upright_thumbnail_is_the_placed_one() {
    let (w, h) = (310, 407);
    let mut rng = Lcg(5);
    let plane: Vec<u8> = (0..w * h).map(|_| (rng.next() % 256) as u8).collect();
    let page = thumb::Page {
        to_source: Affine::IDENTITY,
        size: (w as u32, h as u32),
        fill: 77,
    };
    for size in [(131, 172), (310, 407), (97, 300)] {
        let placed = thumb::thumbnails(&[&plane], w, h, &page, size);
        let upright = thumb::thumbnails_upright(&[&plane], w, h, 77, size);
        let worst = placed[0]
            .iter()
            .zip(&upright[0])
            .map(|(a, b)| a.abs_diff(*b))
            .max();
        assert!(worst.is_some_and(|d| d <= 1), "{size:?}: {worst:?}");
    }
}

#[test]
fn the_thumbnail_has_the_blank_rules_size() {
    assert_eq!(thumb::thumb_size((2550, 3300), 1400), (1082, 1400));
    assert_eq!(thumb::thumb_size((3300, 2550), 1400), (1400, 1082));
    assert_eq!(thumb::thumb_size((1000, 1200), 1400), (1000, 1200));
}

#[test]
fn a_flat_frame_gives_a_flat_thumbnail() {
    let (w, h) = (300, 400);
    let plane = vec![200_u8; w * h];
    let page = thumb::Page {
        to_source: Affine::IDENTITY,
        size: (300, 400),
        fill: 90,
    };
    let t = thumb::thumbnails(&[&plane], w, h, &page, (150, 200));
    // Away from the frame's border (where the kernel meets the fill).
    for y in 3..197 {
        assert!(t[0][y * 150 + 3..y * 150 + 147].iter().all(|&v| v == 200));
    }
    // Shifted by half the frame: the left half is fill.
    let shifted = thumb::Page {
        to_source: Affine {
            tx: -150.0,
            ..Affine::IDENTITY
        },
        ..page
    };
    let t = thumb::thumbnails(&[&plane], w, h, &shifted, (150, 200));
    assert_eq!(t[0][100 * 150 + 10], 90);
    assert_eq!(t[0][100 * 150 + 140], 200);
}

/// The front's first column of scanner backing (the back's are mirrored):
/// a sheet narrower than the frame.
const EDGE: usize = 1155;

/// The backing's colour (luma about 110, its blue-green tint).
const BACKING_RGB: [u8; 3] = [100, 116, 113];

/// Front and back (grey levels, as scanned) of a sheet whose paper ends at
/// [`EDGE`] on the front: the backing beyond it on both faces (mirrored on
/// the back), and the paper's blurred edge before it, darkest next to the
/// backing (a mark there stays as dark as it is).
fn backed(front: &[u8], back: &[u8]) -> (RgbaImage, RgbaImage) {
    let ramp = [100_u8, 150, 205];
    let make = |px: &[u8], mirrored: bool| {
        let mut out = Vec::with_capacity(W * H * 4);
        for (i, &v) in px.iter().enumerate() {
            let x = i % W;
            let xf = if mirrored { W - 1 - x } else { x };
            if xf >= EDGE {
                out.extend(BACKING_RGB);
            } else if xf + ramp.len() >= EDGE {
                let r = ramp[EDGE - 1 - xf].min(v);
                out.extend([r, r, r]);
            } else {
                out.extend([v, v, v]);
            }
            out.push(255);
        }
        RgbaImage::new(W as u32, H as u32, out).expect("size")
    };
    (make(front, false), make(back, true))
}

/// Blank paper with noise, and the same with `mark` (front coordinates of
/// the face it is on, levels) on it.
fn paper(mark: Option<&(Vec<f32>, f32)>, seed: u64) -> Vec<u8> {
    face(
        &vec![0.0; W * H],
        &vec![0.0; W * H],
        0.0,
        mark.map(|(c, l)| (c.as_slice(), *l)),
        seed,
    )
}

/// Judge a backed sheet through its own placement, on its cleaned pages.
fn judge_backed(front: &RgbaImage, back: &RgbaImage) -> SheetVerdict {
    let plan = crate::geometry::plan_sheet(front, Some(back), DPI, None).expect("planned");
    judge_and_clean(front, back, DPI, Some(&plan), &params(), true)
        .expect("judged")
        .0
}

#[test]
fn the_paper_edge_beside_the_backing_is_backing() {
    let (front, back) = backed(&paper(None, 11), &paper(None, 12));
    let v = judge_backed(&front, &back);
    for (name, f) in [("front", &v.front), ("back", &v.back)] {
        eprintln!(
            "{name}: counted {} backing {} edge {} remainder {} limit {:.0}",
            f.counted, f.backing, f.backing_edge, f.remainder, f.limit
        );
        // The paper's edge alone would keep the side: the backing mixed
        // into the cells explains it.
        assert!(f.backing_edge as f64 > 3.0 * f.limit, "{name}: {f:?}");
        assert!(!f.plain.is_blank(), "{name}");
        assert!(f.blank, "{name}: {f:?}");
        assert_eq!(f.edge_returned, 0, "{name}: {f:?}");
    }
}

#[test]
fn marks_at_the_paper_edge_are_kept() {
    // A stroke running into the edge, and a ruled line along it a few
    // pixels in (on the back, in front coordinates).
    let mut into = vec![0_f32; W * H];
    stroke(&mut into, &[(1040.0, 800.0), (EDGE as f32, 800.0)], 1.0);
    let mut beside = vec![0_f32; W * H];
    for row in beside.as_chunks_mut::<W>().0.iter_mut().skip(600).take(300) {
        row[EDGE - 8..EDGE - 6].fill(1.0);
    }
    for (name, cover) in [("into the edge", into), ("along the edge", beside)] {
        let m = (onto_back(&cover), 60.0);
        let (front, back) = backed(&paper(None, 11), &paper(Some(&m), 12));
        let v = judge_backed(&front, &back);
        // The same mark on paper with no edge near it.
        let blank_front = rgba(&paper(None, 11));
        let alone = rgba(&paper(Some(&m), 12));
        let a = judge_sheet(&blank_front, &alone, DPI, None, &params()).expect("judged");
        let b = &v.back;
        eprintln!(
            "{name}: alone {} / counted {} backing {} edge {} remainder {} returned {}",
            a.back.remainder, b.counted, b.backing, b.backing_edge, b.remainder, b.edge_returned
        );
        assert!(!b.blank, "{name}: {b:?}");
        assert!(
            b.remainder * 5 >= a.back.remainder * 4,
            "{name}: {} of {} left",
            b.remainder,
            a.back.remainder
        );
        assert!(v.front.blank, "{name}: {:?}", v.front);
    }
}

#[test]
fn a_rule_at_the_paper_edge_is_not_the_edge_ramp() {
    // A rule 2 px wide in the first paper columns beside the backing (the
    // paper's blurred edge, 100 and 150 there), 600 px long, at 90, 120
    // and 145, and the same rule a pixel further in. (At 145 in the first
    // columns it lies 5 levels under the edge's own blur: nothing to see.)
    for (inset, levels) in [(0, &[90_u8, 120][..]), (1, &[90, 120, 145][..])] {
        for &level in levels {
            let mut px = vec![PAPER as u8; W * H];
            for y in 550..1150 {
                // The back is mirrored: its paper begins at column W - EDGE.
                let x0 = W - EDGE + inset;
                px[y * W + x0..y * W + x0 + 2].fill(level);
            }
            let (front, back) = backed(&vec![PAPER as u8; W * H], &px);
            let v = judge_backed(&front, &back);
            let flat = rgba(&vec![PAPER as u8; W * H]);
            let a = judge_sheet(&flat, &rgba(&px), DPI, None, &params()).expect("judged");
            let b = &v.back;
            eprintln!(
                "rule at {level}, {inset} in: alone {} / counted {} backing {} edge {} remainder {}",
                a.back.remainder, b.counted, b.backing, b.backing_edge, b.remainder
            );
            assert!(!b.blank, "{level}, {inset} in: {b:?}");
            assert!(
                b.remainder * 2 >= a.back.remainder,
                "{level}, {inset} in: {} of {} left",
                b.remainder,
                a.back.remainder
            );
        }
    }
}

#[test]
fn the_edge_ramp_is_a_rising_edge_only() {
    use super::edge_ramp;
    let ramp = |levels: &[u8]| edge_ramp(110, levels.iter().copied(), 238, 3);
    // Backing 110, paper 238, at most 3 rising pixels: a blurred edge
    // rises to the paper, after at most 2 at the backing's level.
    assert_eq!(ramp(&[100, 150, 205, 238]), 3);
    assert_eq!(ramp(&[110, 100, 150, 205, 238]), 4);
    assert_eq!(ramp(&[93, 140, 200, 230]), 3);
    assert_eq!(ramp(&[238]), 0);
    // A flat run, a run that falls, one darker than the backing, one that
    // rises too slowly or does not reach the paper within the width, a
    // third pixel at the backing's level: none of it.
    assert_eq!(ramp(&[120, 120, 238]), 0);
    assert_eq!(ramp(&[110, 100, 120, 205, 238]), 0);
    assert_eq!(ramp(&[150, 140, 238]), 0);
    assert_eq!(ramp(&[60, 150, 238]), 0);
    assert_eq!(ramp(&[120, 150, 180, 200]), 0);
    assert_eq!(ramp(&[100, 140, 180, 200, 210, 230]), 0);
    assert_eq!(ramp(&[110, 105, 100, 150, 205, 238]), 0);
    assert_eq!(ramp(&[90, 90, 205, 238]), 0);
    assert_eq!(ramp(&[110, 90, 90, 205, 238]), 0);
    assert_eq!(ramp(&[100, 100, 150, 205, 238]), 0);
}

#[test]
fn print_hanging_from_a_printed_bar_is_not_backing() {
    // Both faces: a full-width bar at the backing's level along the top
    // and a tab of it hanging down from the bar.
    for bottom in [false, true] {
        let mut px = vec![PAPER as u8; W * H];
        for y in 0..95 {
            let j = if bottom { H - 1 - y } else { y };
            let row = &mut px[j * W..(j + 1) * W];
            if y < 5 {
                row.fill(110);
            } else {
                row[610..665].fill(110);
            }
        }
        let face = rgba(&px);
        let plan = crate::geometry::plan_sheet(&face, Some(&face), DPI, None).expect("plan");
        let y = if bottom { H as u32 - 71 } else { 70 };
        assert!(!plan.front().mask().backing_at(630, y), "bottom {bottom}");
        let v = judge_sheet(&face, &face, DPI, Some(&plan), &params()).expect("judged");
        for (name, f) in [("front", &v.front), ("back", &v.back)] {
            eprintln!(
                "tab (bottom {bottom}) {name}: counted {} backing {} remainder {}",
                f.counted, f.backing, f.remainder
            );
            assert!(!f.blank, "bottom {bottom} {name}: {f:?}");
        }
    }
}

#[test]
fn a_coloured_rule_too_light_for_both_grey_thumbnails_is_kept() {
    let mut front = rgba(&vec![238; W * H]);
    let mut back = front.clone();
    // Two adjacent frame pixels of chroma noise aren't a mark.
    front.pixels_mut().as_chunks_mut::<4>().0[600 * W + 200..600 * W + 202]
        .fill([238, 238, 154, 255]);
    let pixels = back.pixels_mut().as_chunks_mut::<4>().0;
    for y in 600..604 {
        for p in &mut pixels[y * W + 200..y * W + 900] {
            p[..3].copy_from_slice(&[238, 238, 16]);
        }
    }
    let png = back
        .clone()
        .into_png_scaled(W as u32, H as u32)
        .expect("encode");
    let page = crate::imageio::DecodedImage::decode(&png).expect("decode");
    let thumb = page.thumbnail_gray(crate::blank::THUMB_SIDE).expect("grey");
    assert!(crate::blank::assess(&thumb, &params().blank).is_blank());
    for clean in [false, true] {
        let (v, _) = judge_and_clean(&front, &back, DPI, None, &params(), clean).expect("judged");
        assert!(v.front.blank);
        assert_eq!(v.back.remainder, 0);
        assert!(!v.back.blank, "clean {clean}: {:?}", v.back);
    }
}

#[test]
fn a_black_tick_under_the_area_limit_is_kept() {
    let blank_front = rgba(&paper(None, 11));
    for (x2, y2, r) in [
        (24.0, 22.0, 1.0),
        (17.0, 20.0, 1.5),
        (25.0, 20.0, 1.5),
        (32.0, 36.0, 1.0),
        (37.0, 41.0, 1.0),
    ] {
        let mut cover = vec![0_f32; W * H];
        stroke(
            &mut cover,
            &[(400.0, 500.0), (410.0, 510.0), (400.0 + x2, 510.0 - y2)],
            r,
        );
        let back = rgba(&paper(Some(&(cover, 20.0)), 12));
        let v = judge_and_clean(&blank_front, &back, DPI, None, &params(), true)
            .expect("judged")
            .0;
        let b = &v.back;
        eprintln!(
            "tick {x2} x {y2}, radius {r}: counted {} remainder {} limit {:.0} stroke {:.1} mm",
            b.counted, b.remainder, b.limit, v.stroke_mm[1]
        );
        assert!(!b.blank, "{x2} x {y2}, radius {r}: {b:?}");
        assert!(v.stroke_mm[1] >= super::STROKE_MM, "{:?}", v.stroke_mm);
    }
    // A dot (1 mm) may go: it is no stroke.
    let mut dot = vec![0_f32; W * H];
    stroke(&mut dot, &[(400.0, 500.0), (401.0, 500.0)], 2.0);
    let back = rgba(&paper(Some(&(dot, 20.0)), 12));
    let v = judge_sheet(&blank_front, &back, DPI, None, &params()).expect("judged");
    eprintln!(
        "dot: counted {} stroke {:.1} mm",
        v.back.counted, v.stroke_mm[1]
    );
    assert!(v.stroke_mm[1] < super::STROKE_MM, "{:?}", v.stroke_mm);
}

#[test]
fn a_plan_of_other_frames_is_refused() {
    let (front, back) = backed(&paper(None, 11), &paper(None, 12));
    let plan = crate::geometry::plan_sheet(&front, Some(&back), DPI, None).expect("plan");
    let mut px = paper(None, 12);
    for y in 500..1100 {
        px[y * W + 75..y * W + 80].fill(10);
    }
    let marked = rgba(&px);
    let blank_front = rgba(&paper(None, 11));
    assert_eq!(
        judge_sheet(&blank_front, &marked, DPI, Some(&plan), &params()).err(),
        Some(Error::PlanMismatch)
    );
    assert_eq!(
        judge_sheet(&front, &marked, DPI, Some(&plan), &params()).err(),
        Some(Error::PlanMismatch)
    );
    assert!(judge_sheet(&front, &back, DPI, Some(&plan), &params()).is_ok());
}
