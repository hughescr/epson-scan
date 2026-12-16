//! Synthetic sheets for the show-through removal: a face of text-like (or
//! densely striped) print, the other face's ghost of it at a known
//! strength, blur and sub-pixel offset, and own marks over and beside the
//! ghost. Each test prints what the lift did to each mark (pixels and
//! levels; `--nocapture`).

// Test pictures are small; their casts are of pixel coordinates.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names
)]

use super::{Cleaning, PanelRows, Stage, careful_lift, clean_sheet};
use crate::imageio::RgbaImage;

/// 7.33 x 9.33 in at 150 dpi.
const DPI: f64 = 150.0;
const W: usize = 1100;
const H: usize = 1400;
const PAPER: f32 = 238.0;
/// Relative darkness of print under paper.
const INK: f32 = 0.85;
/// Where a point of the mirrored back lies on the front: `x + A`, `y + C`
/// (the scanner's usual offsets, at 150 dpi, off the whole pixel).
const A: f32 = 0.52;
const C: f32 = -3.3;
/// The paper's spread, pixels (1 px at 300 dpi).
const BLUR: f32 = 0.5;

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

/// Text-like print (1 ink) over the page, with `stripes` (pitch, the
/// region `(x0, y0, x1, y1)`) of 2-pixel bars instead in one region.
fn print(seed: u64, stripes: Option<(usize, (usize, usize, usize, usize))>) -> Vec<f32> {
    let mut rng = Lcg(seed);
    let mut ink = vec![0_f32; W * H];
    let mut y = 70;
    while y + 20 < H - 70 {
        let mut x = 70 + rng.range(0, 30);
        while x + 80 < W - 70 {
            let word = rng.range(15, 70);
            let mut cx = x;
            while cx < x + word {
                let stroke = rng.range(2, 4);
                let tall = if rng.unit() < 0.2 { 5 } else { 0 };
                for yy in y - tall..y + 11 {
                    for xx in cx..cx + stroke {
                        ink[yy * W + xx] = 1.0;
                    }
                }
                cx += stroke + rng.range(1, 4);
            }
            x += word + rng.range(8, 20);
        }
        y += rng.range(24, 34);
    }
    if let Some((pitch, (x0, y0, x1, y1))) = stripes {
        for yy in y0..y1 {
            for xx in x0..x1 {
                ink[yy * W + xx] = f32::from(u8::from(xx % pitch < 2));
            }
        }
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

/// A layer of the front as the back (as scanned) sees it; `slip` moves
/// the rows from `slip.0` on by `slip.1` more along the feed (a panel that
/// slipped at a fold).
fn onto_back(front: &[f32], slip: (usize, f32)) -> Vec<f32> {
    let mut out = vec![0_f32; W * H];
    for y in 0..H {
        let c = if y >= slip.0 { C + slip.1 } else { C };
        for x in 0..W {
            out[y * W + x] = sample(front, (W - 1 - x) as f32 + A, y as f32 + c);
        }
    }
    out
}

/// A layer of the back (as scanned) as the front sees it.
fn onto_front(back: &[f32], slip: (usize, f32)) -> Vec<f32> {
    let mut out = vec![0_f32; W * H];
    for y in 0..H {
        let c = if y >= slip.0 { C + slip.1 } else { C };
        for x in 0..W {
            out[y * W + x] = sample(back, (W - 1) as f32 - (x as f32 - A), y as f32 - c);
        }
    }
    out
}

fn rgba(px: &[u8]) -> RgbaImage {
    let bytes = px.iter().flat_map(|&v| [v, v, v, 255]).collect();
    RgbaImage::new(W as u32, H as u32, bytes).expect("size")
}

/// A pen stroke of radius `r` along `points`, into `cover`.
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
    /// Pen at 155.
    Signature,
    /// A tick at 60.
    Tick,
    /// A stamp's outline at 110.
    Stamp,
    /// A ruled line 2 pixels wide at 60.
    RuledLine,
    /// Pencil at 175.
    Pencil,
    /// Faint pencil at 215.
    FaintPencil,
}

const MARKS: [Mark; 6] = [
    Mark::Signature,
    Mark::Tick,
    Mark::Stamp,
    Mark::RuledLine,
    Mark::Pencil,
    Mark::FaintPencil,
];

/// The mark's coverage (back as scanned) with its top-left at `(x0, y0)`,
/// and its level.
fn mark(kind: Mark, (x0, y0): (f32, f32)) -> (Vec<f32>, f32) {
    let mut cover = vec![0_f32; W * H];
    let level = match kind {
        Mark::Signature => {
            let pts: Vec<(f32, f32)> = (0..=200)
                .map(|t| {
                    let t = t as f32;
                    (
                        x0 + t + 10.0 * (t / 6.0).cos(),
                        y0 + 25.0 + 18.0 * (t / 8.0).sin() + 7.0 * (t / 2.7 + 1.0).sin(),
                    )
                })
                .collect();
            stroke(&mut cover, &pts, 1.2);
            155.0
        }
        Mark::Tick => {
            stroke(
                &mut cover,
                &[(x0, y0 + 30.0), (x0 + 15.0, y0 + 48.0), (x0 + 48.0, y0)],
                1.2,
            );
            60.0
        }
        Mark::Stamp => {
            let (x1, y1) = (x0 + 150.0, y0 + 60.0);
            stroke(
                &mut cover,
                &[(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)],
                1.5,
            );
            110.0
        }
        Mark::RuledLine => {
            for y in y0 as usize..y0 as usize + 2 {
                for x in x0 as usize..x0 as usize + 220 {
                    cover[y * W + x] = 1.0;
                }
            }
            60.0
        }
        Mark::Pencil | Mark::FaintPencil => {
            let pts: Vec<(f32, f32)> = (0..=200)
                .map(|t| {
                    let t = t as f32;
                    (x0 + t, y0 + 15.0 + 9.0 * (t / 5.0).sin())
                })
                .collect();
            stroke(&mut cover, &pts, 1.2);
            if matches!(kind, Mark::Pencil) {
                175.0
            } else {
                215.0
            }
        }
    };
    (cover, level)
}

/// A sheet: the front prints `ink`, the back shows it at strength `k`
/// (blurred, offset) and carries `marks` (each its coverage in the back's
/// frame and its level), which the front shows likewise. Front and back
/// frames as scanned, and the back's marks' coverage.
fn sheet(
    ink: &[f32],
    k: f32,
    marks: &[(Vec<f32>, f32)],
    slip: (usize, f32),
) -> (RgbaImage, RgbaImage) {
    let print = blur(&ink.iter().map(|&v| v * INK).collect::<Vec<_>>(), BLUR);
    let ghost_on_back = onto_back(&print, slip);
    let mut rng = Lcg(12);
    let back: Vec<u8> = (0..W * H)
        .map(|i| {
            let mut v = PAPER - PAPER * k * ghost_on_back[i];
            for (cover, level) in marks {
                if cover[i] > 0.0 && *level < v {
                    v = *level;
                }
            }
            (v + rng.noise(3.0)).round().clamp(0.0, 255.0) as u8
        })
        .collect();
    // The front sees the back's marks (not the back's ghost of itself).
    let mut mark_dark = vec![0_f32; W * H];
    for (cover, level) in marks {
        for (d, &c) in mark_dark.iter_mut().zip(cover) {
            if c > 0.0 {
                *d = d.max((PAPER - level) / PAPER);
            }
        }
    }
    let ghost_on_front = onto_front(&blur(&mark_dark, BLUR), slip);
    let mut rng = Lcg(11);
    let front: Vec<u8> = (0..W * H)
        .map(|i| {
            let v = PAPER * (1.0 - ink[i] * INK) - PAPER * k * ghost_on_front[i];
            (v + rng.noise(3.0)).round().clamp(0.0, 255.0) as u8
        })
        .collect();
    (rgba(&front), rgba(&back))
}

fn grey(img: &RgbaImage) -> Vec<u8> {
    img.pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| p[0])
        .collect()
}

/// Pixels at least 12 levels under the paper in rows `rows` (40 pixels in
/// from the sides).
fn visible(px: &[u8], rows: (usize, usize)) -> u64 {
    (rows.0..rows.1)
        .flat_map(|y| (40..W - 40).map(move |x| y * W + x))
        .filter(|&i| f32::from(px[i]) <= PAPER - 12.0)
        .count() as u64
}

/// What the lift did to a mark (`cover`, back as scanned): its pixels, those
/// lifted, the levels lifted, the largest lift, and the largest lift of a
/// pixel 60 or more levels under the paper.
fn damage(cover: &[f32], back: &[u8], c: &Cleaning) -> (u64, u64, u64, u8, u8) {
    let (mut n, mut lifted, mut levels, mut most, mut dark) = (0, 0, 0, 0, 0);
    for (i, &cv) in cover.iter().enumerate() {
        if cv == 0.0 {
            continue;
        }
        n += 1;
        let l = c.back.lift_at(i);
        if l > 0 {
            lifted += 1;
            levels += u64::from(l);
            most = most.max(l);
            if f32::from(back[i]) <= PAPER - 60.0 {
                dark = dark.max(l);
            }
        }
    }
    (n, lifted, levels, most, dark)
}

/// Own print of the front (its pixels 60 or more levels under the paper)
/// that the lift touches.
fn own_print_lifted(front: &[u8], c: &Cleaning) -> u64 {
    front
        .iter()
        .enumerate()
        .filter(|&(i, &v)| f32::from(v) <= PAPER - 60.0 && c.front.lift_at(i) > 0)
        .count() as u64
}

#[test]
fn the_careful_gate_lifts_only_within_the_ghosts_reach() {
    // Under a one-level ghost nothing.
    assert!(careful_lift(0.9, 200.0, 238.0).abs() < f32::EPSILON);
    // A ghost of 10: lift up to 18, only where the darkness is 30 or less.
    assert!((careful_lift(10.0, 228.0, 238.0) - 10.0).abs() < 1e-5);
    assert!((careful_lift(10.0, 218.0, 238.0) - 18.0).abs() < 1e-5);
    assert!((careful_lift(10.0, 208.0, 238.0) - 18.0).abs() < 1e-5);
    assert!(careful_lift(10.0, 207.0, 238.0).abs() < f32::EPSILON);
    // Never past the paper.
    assert!((careful_lift(10.0, 236.0, 238.0) - 2.0).abs() < 1e-5);
    assert!(careful_lift(10.0, 240.0, 238.0).abs() < f32::EPSILON);
}

#[test]
fn a_ghost_of_text_is_removed_and_the_print_is_untouched() {
    let ink = print(1, None);
    let (front, back) = sheet(&ink, 0.07, &[], (H, 0.0));
    let c = clean_sheet(&front, &back, DPI, &[]).expect("clean");
    assert_eq!(c.sheet.stage, Stage::Sheet);
    assert!(c.sheet.residual.is_some_and(|r| r < 0.5), "{:?}", c.sheet);
    let b = grey(&back);
    let after: Vec<u8> = b
        .iter()
        .enumerate()
        .map(|(i, &v)| v.saturating_add(c.back.lift_at(i)))
        .collect();
    let (before_n, after_n) = (visible(&b, (40, H - 40)), visible(&after, (40, H - 40)));
    eprintln!(
        "ghost of text at k 0.07: visible {before_n} -> {after_n}; strength {:.3}",
        c.back.fit.k()
    );
    assert!(before_n > 20_000, "{before_n}");
    assert!(after_n * 20 < before_n, "{before_n} -> {after_n}");
    // The front's own print: not a pixel of it lifted (its back is blank).
    let f = grey(&front);
    assert_eq!(own_print_lifted(&f, &c), 0);
}

/// The back's marks at their places: over the ghost of the text, and beside
/// it (in the margin below the print).
fn placed_marks() -> Vec<(Mark, (f32, f32))> {
    let mut out = Vec::new();
    for (k, &m) in MARKS.iter().enumerate() {
        let over = (
            80.0 + 160.0 * (k % 3) as f32,
            200.0 + 120.0 * (k / 3) as f32,
        );
        let beside = (
            600.0 + 70.0 * (k % 2) as f32,
            520.0 + 110.0 * (k / 2) as f32,
        );
        out.push((m, over));
        out.push((m, beside));
    }
    out
}

fn marks_kept(ink: &[f32], k: f32, label: &str) {
    let placed = placed_marks();
    let marks: Vec<(Vec<f32>, f32)> = placed.iter().map(|&(m, at)| mark(m, at)).collect();
    let (front, back) = sheet(ink, k, &marks, (H, 0.0));
    let c = clean_sheet(&front, &back, DPI, &[]).expect("clean");
    let b = grey(&back);
    for ((kind, at), (cover, level)) in placed.iter().zip(&marks) {
        let (n, lifted, levels, most, dark) = damage(cover, &b, &c);
        eprintln!(
            "{label} k {k}: {kind:?} at {:.0},{:.0} level {level}: {n} px, {lifted} lifted, \
             {levels} levels, at most {most}; dark (60+) at most {dark}",
            at.0, at.1
        );
        // Ink 60 or more levels under the paper is never lightened.
        assert_eq!(dark, 0, "{label}: {kind:?} lost dark ink");
        // Marks darker than the gate allows are identical.
        if *level <= 175.0 {
            assert_eq!(lifted, 0, "{label}: {kind:?} lightened");
        }
    }
    let f = grey(&front);
    assert_eq!(own_print_lifted(&f, &c), 0, "{label}: own print lightened");
}

#[test]
fn marks_over_and_beside_a_ghost_keep_their_ink() {
    marks_kept(&print(2, None), 0.07, "text");
}

#[test]
fn marks_over_dense_stripes_keep_their_ink() {
    for pitch in [4, 6] {
        let ink = print(3, Some((pitch, (60, 180, 1040, 760))));
        marks_kept(&ink, 0.07, &format!("stripes {pitch}"));
    }
}

#[test]
fn marks_under_strong_show_through_keep_their_dark_ink() {
    marks_kept(&print(4, None), 0.12, "strong");
}

#[test]
fn strong_ghosts_do_not_lift_pencil_or_coloured_ink() {
    // Long solid bars mixed with text: a believable fit can predict a
    // much darker ghost here than on a thin stroke.
    let mut ink = print(9, None);
    for y in 180..600 {
        if y % 32 < 14 {
            ink[y * W + 400..y * W + 1000].fill(1.0);
        }
    }
    let pencil = mark(Mark::Pencil, (160.0, 250.0));
    let (stamp, _) = mark(Mark::Stamp, (180.0, 410.0));
    let (front, mut back) = sheet(&ink, 0.18, std::slice::from_ref(&pencil), (H, 0.0));
    let pixels = back.pixels_mut().as_chunks_mut::<4>().0;
    for (p, &s) in pixels.iter_mut().zip(&stamp) {
        if s > 0.0 {
            p[..3].copy_from_slice(&[238, 238, 16]);
        }
    }
    let c = clean_sheet(&front, &back, 200.0, &[]).expect("clean");
    let b = grey(&back);
    let p = damage(&pencil.0, &b, &c);
    let s = damage(&stamp, &b, &c);
    eprintln!(
        "200 dpi: k {:.4}, pencil {p:?}, stamp {s:?}",
        c.back.fit.k()
    );
    assert!(c.back.fit.lifted > 10_000, "the ghost must be lifted");
    assert_eq!((p.1, s.1), (0, 0));
}

#[test]
fn a_fit_that_is_no_show_through_lifts_nothing() {
    use super::Fit;
    let fit = |weights: [f64; 5]| Fit {
        weights,
        ..Fit::default()
    };
    // Real faces with print behind them.
    assert!(fit([0.003, 0.11, -0.101, 0.089, -0.034]).plausible());
    assert!(fit([-0.008, 0.154, -0.152, 0.134, -0.083]).plausible());
    // Faces whose other face is blank (real fits).
    assert!(!fit([-0.145, 0.811, -0.895, -0.819, 0.474]).plausible());
    assert!(!fit([0.5, 1.9, -0.4, 0.2, 0.3]).plausible());
    assert!(!fit([0.0; 5]).plausible());
    // A small sum can hide large weights of opposite signs. The total
    // and each signed coefficient have independent limits.
    assert!(!fit([0.4, -0.3, 0.0, 0.0, 0.0]).plausible());
    assert!(!fit([0.2, 0.2, 0.0, 0.0, 0.0]).plausible());
    assert!(fit([0.25, -0.25, 0.25, 0.0, 0.0]).plausible());
    assert!(!fit([f64::NAN; 5]).plausible());
    // The front of a sheet whose back is blank but for specks along a
    // line (a crease's dust): nothing of its print is lifted.
    let ink = print(7, None);
    let mut specks = vec![0_f32; W * H];
    for k in 0..40 {
        let (x, y) = (60 + k * 24, 700 + (k % 3));
        stroke(
            &mut specks,
            &[(x as f32, y as f32), (x as f32 + 2.0, y as f32)],
            1.5,
        );
    }
    let (front, back) = sheet(&ink, 0.07, &[(specks, 70.0)], (H, 0.0));
    let c = clean_sheet(&front, &back, DPI, &[]).expect("clean");
    eprintln!(
        "blank back with specks: front strength {:.3} (plausible {}), lifted {}",
        c.front.fit.k(),
        c.front.fit.plausible(),
        c.front.fit.lifted
    );
    assert_eq!(own_print_lifted(&grey(&front), &c), 0);
}

#[test]
fn registration_never_refuses() {
    // Flat paper, no possible match: use the 200 dpi constants without
    // manufacturing a ghost, even right at the frame's edge.
    let flat = rgba(&vec![238; W * H]);
    let c = clean_sheet(&flat, &flat, 200.0, &[]).expect("clean");
    assert_eq!(c.sheet, super::constants(200.0, (W, H)));
    assert!(!c.front.changes() && !c.back.changes());
    // With noisy paper a global shift may be found instead.
    let blank = vec![0_f32; W * H];
    let (front, back) = sheet(&blank, 0.07, &[], (H, 0.0));
    let c = clean_sheet(&front, &back, DPI, &[]).expect("clean");
    assert!(
        matches!(c.sheet.stage, Stage::Global | Stage::Constants),
        "{:?}",
        c.sheet
    );
    eprintln!(
        "blank sheet: {}, lifted {} / {}",
        c.sheet.stage, c.front.fit.lifted, c.back.fit.lifted
    );
    // A few words only: too few matches, the global shift.
    let mut ink = vec![0_f32; W * H];
    for y in 600..612 {
        for x in (500..560).filter(|x| x % 5 < 2) {
            ink[y * W + x] = 1.0;
        }
    }
    let (front, back) = sheet(&ink, 0.07, &[], (H, 0.0));
    let c = clean_sheet(&front, &back, DPI, &[]).expect("clean");
    assert_ne!(c.sheet.stage, Stage::Sheet, "{:?}", c.sheet);
}

#[test]
fn a_single_row_of_matches_cannot_set_a_panels_scale() {
    // Reversing a row of matches moves each centre by its measured
    // shift. A fit can mistake that subpixel scatter for leverage and
    // map the entire panel back onto the single original row.
    let shifts: Vec<_> = (0..7)
        .map(|i| {
            super::Shift {
                x: 152.0 + 128.0 * f64::from(i),
                y: 280.0,
                dx: -1.0,
                dy: 6.0 + f64::from(i % 3) / 4.0,
            }
            .reversed()
        })
        .collect();
    let fit = super::affine_fit(&shifts, (550.0, 700.0));
    assert!(fit.is_none(), "use the sheet map, not {fit:?}");
}

#[test]
fn a_fit_without_enough_inliers_falls_back() {
    let shifts = [(0, 0), (0, 2), (2, 0), (2, 2), (1, 1), (1, 1)].map(|(x, y)| super::Shift {
        x: 152.0 + 128.0 * f64::from(x),
        y: 152.0 + 128.0 * f64::from(y),
        dx: 1.0,
        dy: -6.0,
    });
    let mut bad = shifts;
    bad[5].dy += 12.0;
    let fit = super::affine_fit(&bad, (550.0, 700.0));
    assert!(fit.is_none(), "too few after clipping: {fit:?}");
    assert!(super::affine_fit(&shifts, (550.0, 700.0)).is_some());
}

#[test]
fn a_slipped_panel_is_registered_on_its_own() {
    // The back's rows from 700 on slipped 3 pixels along the feed.
    let ink = print(5, None);
    let (front, back) = sheet(&ink, 0.07, &[], (700, 3.0));
    let panels = [
        PanelRows {
            front: (0, 690),
            back: (0, 690),
        },
        PanelRows {
            front: (712, H),
            back: (712, H),
        },
    ];
    let b = grey(&back);
    let left = |c: &Cleaning| {
        let after: Vec<u8> = b
            .iter()
            .enumerate()
            .map(|(i, &v)| v.saturating_add(c.back.lift_at(i)))
            .collect();
        [visible(&after, (60, 680)), visible(&after, (730, H - 60))]
    };
    let whole = clean_sheet(&front, &back, DPI, &[]).expect("clean");
    let split = clean_sheet(&front, &back, DPI, &panels).expect("clean");
    let before = [visible(&b, (60, 680)), visible(&b, (730, H - 60))];
    let (one, two) = (left(&whole), left(&split));
    eprintln!(
        "slipped panel: visible {before:?}, sheet map {one:?} (residual {:?}), panel maps \
         {two:?} ({:?})",
        whole.sheet.residual,
        split
            .panels
            .iter()
            .map(|p| (p.map.stage, p.map.residual))
            .collect::<Vec<_>>()
    );
    assert!(split.panels.iter().all(|p| p.map.stage == Stage::Panel));
    assert!(two[0] + two[1] < one[0] + one[1]);
    assert!(
        two.iter().zip(before).all(|(&a, b)| a * 10 < b),
        "{two:?} {before:?}"
    );
}

#[test]
fn the_lift_adds_to_each_channel_and_the_luma_follows() {
    let ink = print(6, None);
    let (front, back) = sheet(&ink, 0.07, &[], (H, 0.0));
    let c = clean_sheet(&front, &back, DPI, &[]).expect("clean");
    let luma = c.back.luma(&back);
    let mut lifted = back.clone();
    assert!(c.back.apply(&mut lifted));
    assert_eq!(luma, grey(&lifted));
    for (i, (a, b)) in back
        .pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(lifted.pixels().as_chunks::<4>().0)
        .enumerate()
    {
        let up = c.back.lift_at(i);
        assert_eq!(b[0], a[0].saturating_add(up));
        assert_eq!(b[3], a[3]);
    }
    // A frame of another size is left alone.
    let mut other = RgbaImage::new(4, 4, vec![9; 64]).expect("size");
    assert!(!c.back.apply(&mut other));
}
