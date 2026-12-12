//! The bleed-through rule on invented sheets: printed words, light grey
//! words, and each side showing through the other.
// The sheets are a few hundred pixels: their coordinates convert between
// integer and float types without loss.
#![allow(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

use super::*;
use crate::vision::{Line, Page, Rect, Word};

/// The test sheet's sides, at 300 dpi: 4 x 2 inches.
const W: usize = 1200;
const H: usize = 600;
const PAPER: u8 = 240;
/// How the back lies against the front: front pixel `(x, y)` is behind back
/// pixel `(W - 1 - x - DX, y - DY)`.
const DX: i64 = 6;
const DY: i64 = 4;

/// A made-up word: strokes of the pseudo-random widths and heights that
/// `seed` gives, `ink` grey, in `rect` (x, y, width, height).
fn draw_word(px: &mut [u8], (x, y, w, h): (usize, usize, usize, usize), ink: u8, seed: u64) {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        usize::try_from(state % n).unwrap_or(0)
    };
    let mut at = x;
    while at + 4 < x + w {
        let stroke = 2 + next(3);
        let top = y + next(h as u64 / 3 + 1);
        let bottom = y + h - next(h as u64 / 4 + 1);
        let horizontal = next(3) == 0;
        for row in top..bottom {
            for col in at..(at + stroke).min(x + w) {
                px[row * W + col] = ink;
            }
        }
        if horizontal {
            let row = top + next((bottom - top) as u64);
            for col in at..(at + 10).min(x + w) {
                for r in row..(row + 2).min(y + h) {
                    px[r * W + col] = ink;
                }
            }
        }
        at += stroke + 3 + next(6);
        if next(7) == 0 {
            at += 8;
        }
    }
}

/// `px` blurred by a 3 x 3 box.
fn blurred(px: &[u8]) -> Vec<u8> {
    let mut out = px.to_vec();
    for y in 1..H - 1 {
        for x in 1..W - 1 {
            let mut sum = 0_u32;
            for dy in 0..3 {
                for dx in 0..3 {
                    sum += u32::from(px[(y + dy - 1) * W + x + dx - 1]);
                }
            }
            out[y * W + x] = u8::try_from(sum / 9).unwrap_or(u8::MAX);
        }
    }
    out
}

/// `side` with `other` (the other side of the sheet, as its own file
/// shows it) showing through at `strength`: `front` says which way the
/// sheet's registration offset applies.
fn show_through(side: &[u8], other: &[u8], strength: f64, front: bool) -> Vec<u8> {
    let soft = blurred(other);
    let mut out = side.to_vec();
    for y in 0..H {
        for x in 0..W {
            let (sx, sy) = if front {
                (W as i64 - 1 - x as i64 - DX, y as i64 - DY)
            } else {
                (W as i64 - 1 - x as i64 - DX, y as i64 + DY)
            };
            if sx < 0 || sy < 0 || sx >= W as i64 || sy >= H as i64 {
                continue;
            }
            let ink = f64::from(PAPER) - f64::from(soft[sy as usize * W + sx as usize]);
            let v = f64::from(out[y * W + x]) - strength * ink.max(0.0);
            out[y * W + x] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn rect(x: f64, y: f64, w: f64, h: f64) -> Rect {
    Rect {
        x,
        y,
        width: w,
        height: h,
    }
}

fn corners(r: Rect) -> [Point; 4] {
    [
        Point { x: r.x, y: r.y },
        Point {
            x: r.right(),
            y: r.y,
        },
        Point {
            x: r.right(),
            y: r.y + r.height,
        },
        Point {
            x: r.x,
            y: r.y + r.height,
        },
    ]
}

fn word(text: &str, r: Rect) -> Word {
    Word {
        text: text.to_owned(),
        bounds: r,
        corners: corners(r),
    }
}

/// One line per word.
fn page_of(words: &[(&str, Rect)]) -> Page {
    Page {
        width: W as u32,
        height: H as u32,
        lines: words
            .iter()
            .map(|&(text, r)| Line {
                text: text.to_owned(),
                candidates: vec![text.to_owned()],
                bounds: r,
                corners: corners(r),
                words: vec![word(text, r)],
            })
            .collect(),
    }
}

/// Where a front rectangle shows through on the back.
fn behind(x: usize, y: usize, w: usize, h: usize) -> Rect {
    rect(
        (W as i64 - x as i64 - w as i64 - DX) as f64,
        (y as i64 - DY) as f64,
        w as f64,
        h as f64,
    )
}

struct Sheet {
    front: Vec<u8>,
    back: Vec<u8>,
}

/// A sheet: two dark words on the front; on the back a dark word of its
/// own, a light grey word with nothing behind it, and a light grey word
/// printed over the front's second word showing through. Both sides show
/// the other through the paper.
fn sheet(strength: f64) -> Sheet {
    let mut front = vec![PAPER; W * H];
    draw_word(&mut front, (100, 100, 300, 40), 30, 1);
    draw_word(&mut front, (600, 300, 260, 40), 30, 2);
    let mut back = vec![PAPER; W * H];
    draw_word(&mut back, (150, 460, 300, 40), 30, 3);
    draw_word(&mut back, (700, 470, 250, 36), 190, 4);
    // Over the front's second word: it shows through at x 334..594,
    // y 296..336.
    draw_word(&mut back, (340, 306, 240, 36), 190, 5);
    Sheet {
        front: show_through(&front, &back, strength, true),
        back: show_through(&back, &front, strength, false),
    }
}

fn verdicts(own: &[u8], other: &[u8], page: &Page) -> Vec<bool> {
    let own = Raster::reduce(own, W as u32, H as u32, 300.0).unwrap();
    let other = Raster::reduce(other, W as u32, H as u32, 300.0).unwrap();
    let mirrored = other.mirrored();
    let params = Params::default();
    let sides = Sides::new(&own, &mirrored, &params);
    judge(page, Frame { turn: Turn::None }, &sides, &params)
        .into_iter()
        .map(|v| v.bleed)
        .collect()
}

fn bleed_verdict(shift: (i32, i32)) -> Verdict {
    Verdict {
        bleed: true,
        features: Some(Features {
            ncc: 0.6,
            side: 0.1,
            own: 20.0,
            source: 150.0,
            rest: 10.0,
            blob: 0,
            shift,
        }),
    }
}

#[test]
fn the_sheet_shift_needs_a_majority_of_three_or_more() {
    // Two of three agree: not the three the paint needs.
    let split = [
        bleed_verdict((0, 0)),
        bleed_verdict((1, 0)),
        bleed_verdict((9, 9)),
    ];
    assert_eq!(sheet_shift(&split), None);
    // Three of seven agree: not a majority.
    let mut minority = vec![
        bleed_verdict((0, 0)),
        bleed_verdict((1, 0)),
        bleed_verdict((0, 1)),
    ];
    minority.extend([(9, 9), (-9, 9), (9, -9), (-9, -9)].map(bleed_verdict));
    assert_eq!(sheet_shift(&minority), None);
    // Three of five agree: a majority.
    let mut majority = vec![
        bleed_verdict((0, 0)),
        bleed_verdict((1, 0)),
        bleed_verdict((0, 1)),
    ];
    majority.extend([(9, 9), (-9, -9)].map(bleed_verdict));
    assert_eq!(sheet_shift(&majority), Some((0, 0)));
}

#[test]
fn the_sheet_shift_needs_three_words_that_agree() {
    let kept = Verdict {
        bleed: false,
        features: None,
    };
    let two = [bleed_verdict((-3, -3)), bleed_verdict((-3, -2)), kept];
    assert_eq!(sheet_shift(&two), None);
    let agreeing = [
        bleed_verdict((-3, -3)),
        bleed_verdict((-2, -3)),
        bleed_verdict((-3, -4)),
        bleed_verdict((9, 9)),
    ];
    // The median of each coordinate (the upper one of an even count).
    assert_eq!(sheet_shift(&agreeing), Some((-2, -3)));
    let scattered = [
        bleed_verdict((-9, 0)),
        bleed_verdict((0, 0)),
        bleed_verdict((9, 9)),
    ];
    assert_eq!(sheet_shift(&scattered), None);
}

#[test]
fn the_show_through_covers_the_other_sides_print_and_not_the_sides_own() {
    let s = sheet(0.18);
    let own = Raster::reduce(&s.back, W as u32, H as u32, 300.0).unwrap();
    let other = Raster::reduce(&s.front, W as u32, H as u32, 300.0).unwrap();
    let mirrored = other.mirrored();
    let params = Params::default();
    let sides = Sides::new(&own, &mirrored, &params);
    let page = page_of(&[("through", behind(100, 100, 300, 40))]);
    let verdict = judge(&page, Frame { turn: Turn::None }, &sides, &params)[0];
    assert!(verdict.bleed);
    let show = ShowThrough::of(&own, &mirrored, verdict.features.unwrap().shift, &params);
    let size = (W as u32, H as u32);
    let upright = Frame { turn: Turn::None };
    let covered = |x0: u32, y0: u32, w: u32, h: u32| {
        (y0..y0 + h)
            .flat_map(|y| (x0..x0 + w).map(move |x| (x, y)))
            .filter(|&p| show.covers(upright, p, size))
            .count()
    };
    // Behind the front's first word: much of it is covered.
    let b = behind(100, 100, 300, 40);
    assert!(covered(b.x as u32, b.y as u32, 300, 40) > 300 * 40 / 5);
    // The back's own dark word has no print behind it, and the paper is
    // clear.
    assert_eq!(covered(150, 460, 300, 40), 0);
    assert_eq!(covered(20, 20, 60, 60), 0);
    // Every marked working pixel is darker than the paper, and no darker
    // than the print behind it allows: nothing white is painted, nothing
    // the side printed itself.
    let paper = f64::from(median(&own.px));
    let mut marked = 0;
    for (i, &m) in show.mask.iter().enumerate() {
        if m {
            marked += 1;
            let d = paper - f64::from(own.px[i]);
            assert!(d >= SHOW_THROUGH_MIN_DARKNESS, "pixel {i}: {d}");
            assert!(
                d <= params.max_ratio * 255.0 + SHOW_THROUGH_NOISE,
                "pixel {i}: {d}"
            );
        }
    }
    assert_eq!(marked, show.count());
    // Turned half a turn, the same pixels are found at the turned place.
    let turned = Frame { turn: Turn::Cw180 };
    let at = |p: (u32, u32)| show.covers(upright, p, size);
    let at_turned =
        |p: (u32, u32)| show.covers(turned, (W as u32 - 1 - p.0, H as u32 - 1 - p.1), size);
    for y in (b.y as u32..b.y as u32 + 40).step_by(3) {
        for x in (b.x as u32..b.x as u32 + 300).step_by(7) {
            assert_eq!(at((x, y)), at_turned((x, y)), "({x}, {y})");
        }
    }
}

#[test]
fn the_other_sides_print_showing_through_is_bleed_and_real_print_is_not() {
    for strength in [0.1, 0.18] {
        let s = sheet(strength);
        let back = page_of(&[
            ("through", behind(100, 100, 300, 40)),
            ("dark", rect(150.0, 460.0, 300.0, 40.0)),
            ("grey", rect(700.0, 470.0, 250.0, 36.0)),
            ("over", rect(340.0, 306.0, 240.0, 36.0)),
        ]);
        assert_eq!(
            verdicts(&s.back, &s.front, &back),
            [true, false, false, false],
            "strength {strength}"
        );
        // The front's own print is darker than anything behind it.
        let front = page_of(&[
            ("a", rect(100.0, 100.0, 300.0, 40.0)),
            ("b", rect(600.0, 300.0, 260.0, 40.0)),
        ]);
        assert_eq!(
            verdicts(&s.front, &s.back, &front),
            [false, false],
            "strength {strength}"
        );
    }
}

/// A raster of `w` x `h` working pixels (scanned at the working
/// resolution, so reduced by 1) from `px`.
fn working(px: &[u8], w: usize, h: usize) -> Raster {
    let r = Raster::reduce(px, w as u32, h as u32, WORK_DPI).unwrap();
    assert_eq!(r.factor, 1);
    r
}

#[test]
fn the_show_through_grows_only_into_faint_pixels() {
    // A 20 x 20 working raster. The other side's print (mirrored) is a dark
    // block at 8..12 x 8..12; the side shows it faintly there.
    let (w, h) = (20, 20);
    let mut other = vec![PAPER; w * h];
    let mut own = vec![PAPER; w * h];
    for y in 8..12 {
        for x in 8..12 {
            other[y * w + x] = 40;
            own[y * w + x] = PAPER - 30;
        }
    }
    // Beside it, outside the print: a dark pixel of the side's own print, a
    // pixel as light as the paper, and a faint one (the paper's spread).
    own[8 * w + 7] = 30;
    own[9 * w + 7] = PAPER;
    own[10 * w + 7] = PAPER - 20;
    let (own, other) = (working(&own, w, h), working(&other, w, h));
    let show = ShowThrough::of(&own, &other, (0, 0), &Params::default());
    let at = |x: usize, y: usize| show.mask[y * w + x];
    assert!((8..12).all(|y| (8..12).all(|x| at(x, y))));
    assert!(!at(7, 8), "the side's own dark print is not painted");
    assert!(!at(7, 9), "paper is not painted");
    assert!(at(7, 10), "a faint pixel beside the print is");
    // The block and that pixel; every other pixel around it is paper.
    assert_eq!(show.count(), 16 + 1);
}

#[test]
fn without_the_mirror_nothing_matches() {
    let s = sheet(0.18);
    let back = page_of(&[("through", behind(100, 100, 300, 40))]);
    // The other side as scanned, not mirrored: the print is elsewhere.
    let own = Raster::reduce(&s.back, W as u32, H as u32, 300.0).unwrap();
    let other = Raster::reduce(&s.front, W as u32, H as u32, 300.0).unwrap();
    let params = Params::default();
    let sides = Sides::new(&own, &other, &params);
    let v = judge(&back, Frame { turn: Turn::None }, &sides, &params);
    assert!(!v[0].bleed);
}

#[test]
fn a_turned_page_is_judged_in_its_files_frame() {
    // The back was turned 180 degrees upright: Vision's box is in the turned
    // frame, the pixels are not.
    let s = sheet(0.18);
    let b = behind(100, 100, 300, 40);
    let turned = rect(
        W as f64 - b.right(),
        H as f64 - b.y - b.height,
        b.width,
        b.height,
    );
    let back = page_of(&[("through", turned)]);
    let own = Raster::reduce(&s.back, W as u32, H as u32, 300.0).unwrap();
    let other = Raster::reduce(&s.front, W as u32, H as u32, 300.0).unwrap();
    let mirrored = other.mirrored();
    let params = Params::default();
    let sides = Sides::new(&own, &mirrored, &params);
    let v = judge(&back, Frame { turn: Turn::Cw180 }, &sides, &params);
    assert!(v[0].bleed);
}

#[test]
fn quarter_turned_pages_are_judged_in_their_files_frame() {
    // The back turned a quarter either way: Vision's box is in the turned
    // frame (H x W), the pixels in the file's.
    let s = sheet(0.18);
    let b = behind(100, 100, 300, 40);
    let own = Raster::reduce(&s.back, W as u32, H as u32, 300.0).unwrap();
    let other = Raster::reduce(&s.front, W as u32, H as u32, 300.0).unwrap();
    let mirrored = other.mirrored();
    let params = Params::default();
    let sides = Sides::new(&own, &mirrored, &params);
    // File point (x, y) shows at (H - y, x) turned clockwise, and at
    // (y, W - x) turned counter-clockwise.
    let cw = rect(H as f64 - b.y - b.height, b.x, b.height, b.width);
    let ccw = rect(b.y, W as f64 - b.right(), b.height, b.width);
    for (turn, r) in [(Turn::Cw90, cw), (Turn::Cw270, ccw)] {
        let mut page = page_of(&[("through", r)]);
        page.width = H as u32;
        page.height = W as u32;
        let v = judge(&page, Frame { turn }, &sides, &params);
        assert!(v[0].bleed, "{turn:?}");
    }
}

#[test]
fn a_stroke_of_its_own_keeps_a_word_the_other_side_otherwise_explains() {
    // A 50 x 40 patch (2000 working pixels): 500 of them over the other
    // side's print (30) and showing it at 204, 1480 paper over paper, and 20
    // the side's own ink (190) over paper, in one 4 x 5 group. The leftover's
    // spread up to its 98th percentile misses 1 % of the patch.
    let (w, h) = (50, 40);
    let mut own = vec![PAPER; w * h];
    let mut other = vec![PAPER; w * h];
    for y in 0..10 {
        for x in 0..50 {
            own[y * w + x] = 204;
            other[y * w + x] = 30;
        }
    }
    let mut with_stroke = own.clone();
    for y in 30..35 {
        for x in 40..44 {
            with_stroke[y * w + x] = 190;
        }
    }
    let other = working(&other, w, h);
    let whole = Patch { x: 0, y: 0, w, h };
    let params = Params::default();
    let left = unexplained(
        &working(&with_stroke, w, h),
        whole,
        &other,
        whole,
        params.blob_level,
    );
    assert!(
        left.rest <= params.max_rest,
        "the spread alone passes it: {left:?}"
    );
    assert_eq!(left.blob, 20);
    assert!(left.blob > params.max_blob);
    // Without the stroke nothing is left over.
    let clean = unexplained(
        &working(&own, w, h),
        whole,
        &other,
        whole,
        params.blob_level,
    );
    assert_eq!(clean.blob, 0);
    assert!(clean.rest <= params.max_rest);
}

#[test]
fn a_stroke_of_its_own_keeps_a_bleed_through_word() {
    // The sheet's show-through of the front's first word, with a short rule
    // of the back's own (a separator) drawn into it.
    let mut s = sheet(0.18);
    let b = behind(100, 100, 300, 40);
    let through = page_of(&[("through", b)]);
    assert_eq!(verdicts(&s.back, &s.front, &through), [true]);
    let (x0, y0) = (b.x as usize + 120, b.y as usize + 44);
    for y in y0..y0 + 3 {
        for x in x0..x0 + 16 {
            s.back[y * W + x] = 200;
        }
    }
    assert_eq!(verdicts(&s.back, &s.front, &through), [false]);
}

#[test]
fn a_ruled_line_is_not_a_distinct_match() {
    // A faint rule on the back over a dark rule on the front: it matches the
    // front at every shift along it, so its match is not distinctive.
    let mut front = vec![PAPER; W * H];
    let mut back = vec![PAPER; W * H];
    for y in 300..304 {
        for x in 40..1160 {
            front[y * W + x] = 30;
        }
    }
    let soft = blurred(&front);
    for y in 0..H {
        for x in 0..W {
            let ink = f64::from(PAPER) - f64::from(soft[y * W + W - 1 - x]);
            back[y * W + x] = (f64::from(PAPER) - 0.18 * ink).round() as u8;
        }
    }
    let rule = page_of(&[("rule", rect(300.0, 296.0, 600.0, 12.0))]);
    let own = Raster::reduce(&back, W as u32, H as u32, 300.0).unwrap();
    let other = Raster::reduce(&front, W as u32, H as u32, 300.0).unwrap();
    let mirrored = other.mirrored();
    let params = Params::default();
    let sides = Sides::new(&own, &mirrored, &params);
    let v = judge(&rule, Frame { turn: Turn::None }, &sides, &params)[0];
    let f = v.features.unwrap();
    assert!(!v.bleed, "{f:?}");
    assert!(f.ncc - f.side < params.min_peak, "{f:?}");
    // Every other condition holds: only the distinctiveness check keeps it.
    let lax = Params {
        min_peak: -1.0,
        ..params
    };
    assert!(judge(&rule, Frame { turn: Turn::None }, &sides, &lax)[0].bleed);
}

#[test]
fn the_correlation_is_exact_on_long_bright_patches() {
    // 600 x 60 working pixels near white, varying by a few levels: the
    // naive one-pass sums of squares lose this in f32 and strain f64.
    let (w, h) = (600, 60);
    let px: Vec<u8> = (0..w * h)
        .map(|i| 250 + ((i * 7 + i / w * 3) % 6) as u8)
        .collect();
    let r = working(&px, w, h);
    let p = Patch { x: 0, y: 0, w, h };
    let t = Template::of(&r, p).unwrap();
    // Against itself: exactly 1.
    let c = t.ncc(&r, (0, 0)).unwrap();
    assert!((c - 1.0).abs() < 1e-12, "{c}");
    // Against an inverted copy: exactly -1.
    let inverted: Vec<u8> = px
        .iter()
        .map(|&v| 505 - u16::from(v))
        .map(|v| v as u8)
        .collect();
    let c = t.ncc(&working(&inverted, w, h), (0, 0)).unwrap();
    assert!((c + 1.0).abs() < 1e-12, "{c}");
    // A two-pass reference on a shifted copy.
    let shifted: Vec<u8> = (0..w * h).map(|i| px[(i + 1) % (w * h)]).collect();
    let n = (w * h) as f64;
    let (ma, mb) = (
        px.iter().map(|&v| f64::from(v)).sum::<f64>() / n,
        shifted.iter().map(|&v| f64::from(v)).sum::<f64>() / n,
    );
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (&a, &b) in px.iter().zip(&shifted) {
        let (a, b) = (f64::from(a) - ma, f64::from(b) - mb);
        ab += a * b;
        aa += a * a;
        bb += b * b;
    }
    let reference = ab / (aa * bb).sqrt();
    let c = t.ncc(&working(&shifted, w, h), (0, 0)).unwrap();
    assert!((c - reference).abs() < 1e-9, "{c} vs {reference}");
}

#[test]
fn flat_and_tiny_patches_are_passed() {
    let (w, h) = (100, 40);
    let flat = working(&vec![PAPER; w * h], w, h);
    let p = Patch {
        x: 10,
        y: 10,
        w: 20,
        h: 10,
    };
    assert!(Template::of(&flat, p).is_none());
    assert!(Template::of(&flat, Patch { w: 0, ..p }).is_none());
    // A template on a flat other side has no correlation.
    let mut px = vec![PAPER; w * h];
    px[15 * w + 15] = 0;
    let t = Template::of(&working(&px, w, h), p).unwrap();
    assert_eq!(t.ncc(&flat, (0, 0)), None);
    // Off the other side: none either.
    assert_eq!(t.ncc(&flat, (-11, 0)), None);
    assert_eq!(t.ncc(&flat, (71, 0)), None);
    // A word box under 4 working pixels has no patch; a box off the page,
    // or not a number, neither; a box half off the page is clipped.
    let r = Raster::reduce(&vec![PAPER; W * H], W as u32, H as u32, 300.0).unwrap();
    let up = Frame { turn: Turn::None };
    let tiny = word("i", rect(10.0, 10.0, 2.0, 2.0));
    assert_eq!(patch_of(&tiny, up, &r, 0.3), None);
    let off = word("off", rect(2000.0, 10.0, 100.0, 40.0));
    assert_eq!(patch_of(&off, up, &r, 0.3), None);
    let nan = word("nan", rect(f64::NAN, 10.0, 100.0, 40.0));
    assert_eq!(patch_of(&nan, up, &r, 0.3), None);
    let half = word("half", rect(1150.0, -20.0, 100.0, 40.0));
    let p = patch_of(&half, up, &r, 0.3).unwrap();
    assert!(
        p.x + p.w <= r.width && p.y + p.h <= r.height && p.y == 0,
        "{p:?}"
    );
    // Judged, all of them pass.
    let own = Raster::reduce(&vec![PAPER; W * H], W as u32, H as u32, 300.0).unwrap();
    let sides = Sides::new(&own, &r, &Params::default());
    let page = page_of(&[
        ("i", tiny.bounds),
        ("off", off.bounds),
        ("nan", nan.bounds),
        ("half", half.bounds),
    ]);
    let v = judge(&page, up, &sides, &Params::default());
    assert!(v.iter().all(|v| *v == Verdict::PASS), "{v:?}");
}

#[test]
fn unequal_patches_are_never_explained() {
    let (w, h) = (40, 20);
    let r = working(&vec![PAPER; w * h], w, h);
    let a = Patch {
        x: 0,
        y: 0,
        w: 10,
        h: 10,
    };
    let left = unexplained(&r, a, &r, Patch { w: 11, ..a }, 32.0);
    assert!(left.rest.is_infinite());
    assert_eq!(left.blob, usize::MAX);
}

#[test]
fn the_search_reaches_its_radius_and_never_past_it() {
    // 0.2 in at 150 dpi is 30 working pixels; at 149.9 dpi, 29.98: 29.
    assert_eq!(radius(0.2, 150.0), 30);
    assert_eq!(radius(0.2, 149.9), 29);
    assert_eq!(radius(0.0, 150.0), 0);
    // A mark on the other side exactly `r` away is found; one `r + 1` away
    // is not, and no shift past `r` is taken in its place.
    let (w, h) = (200, 120);
    let r = 30;
    let mut own = vec![PAPER; w * h];
    for y in 50..62 {
        for x in 80..110 {
            if (x + y) % 5 < 2 {
                own[y * w + x] = 120;
            }
        }
    }
    let moved = |d: usize| {
        let mut other = vec![PAPER; w * h];
        for y in 0..h {
            for x in d..w {
                other[y * w + x] = own[y * w + x - d];
            }
        }
        working(&other, w, h)
    };
    let mine = working(&own, w, h);
    let p = Patch {
        x: 76,
        y: 46,
        w: 38,
        h: 20,
    };
    let fine = Template::of(&mine, p).unwrap();
    for (d, found) in [(r as usize, true), (r as usize + 1, false)] {
        let other = moved(d);
        let sides = Sides::new(&mine, &other, &Params::default());
        let (c, shift) = best_match(&sides, p, &fine, r).unwrap();
        assert!(shift.0.abs() <= r && shift.1.abs() <= r, "{d}: {shift:?}");
        assert_eq!(
            (c > 0.99 && shift == (d as i32, 0)),
            found,
            "{d}: {c} at {shift:?}"
        );
    }
}

#[test]
fn frames_map_upright_points_back_to_the_file() {
    // A file 100 x 50; its point (10, 5) is shown at (45, 10) turned 90
    // degrees clockwise, at (90, 45) turned 180 and at (5, 90) turned 270.
    let p = |x, y| Point { x, y };
    let file = p(10.0, 5.0);
    for (turn, shown) in [
        (Turn::None, p(10.0, 5.0)),
        (Turn::Cw90, p(45.0, 10.0)),
        (Turn::Cw180, p(90.0, 45.0)),
        (Turn::Cw270, p(5.0, 90.0)),
    ] {
        assert_eq!(Frame { turn }.to_file(shown, 100.0, 50.0), file, "{turn:?}");
    }
}

#[test]
fn consecutive_pairs_fronts_and_backs() {
    let p = Pairing::consecutive(5);
    assert_eq!(p.partner(0), Some(1));
    assert_eq!(p.partner(1), Some(0));
    assert_eq!(p.partner(3), Some(2));
    assert_eq!(p.partner(4), None);
    assert_eq!(p.pairs(), vec![(0, 1), (2, 3)]);
}

#[test]
fn explicit_pairs_pair_only_their_two_pages() {
    let p = Pairing::of_pairs(8, &[(0, 1), (3, 4), (6, 7)]);
    assert_eq!(p.pairs(), vec![(0, 1), (3, 4), (6, 7)]);
    assert_eq!(p.partner(2), None);
    assert_eq!(p.partner(4), Some(3));
    assert_eq!(p.len(), 8);
    // A page named twice, a page with itself, or a page out of range pairs
    // nothing.
    let p = Pairing::of_pairs(6, &[(0, 1), (1, 2), (3, 3), (4, 9)]);
    assert!(p.pairs().is_empty());
    assert_eq!(p.partner(0), None);
}

#[test]
fn settings_parse_and_print() {
    assert_eq!(Setting::parse("remove"), Ok(Setting::Remove));
    assert_eq!(Setting::parse("keep"), Ok(Setting::Keep));
    assert!(Setting::parse("on").is_err());
    assert_eq!(Setting::Keep.to_string(), "keep");
}

#[test]
fn the_default_is_to_remove_bleed_through() {
    assert_eq!(DEFAULT_SETTING, Setting::Remove);
    assert_eq!(Setting::default(), DEFAULT_SETTING);
}

#[test]
fn removing_words_trims_lines_and_drops_empty_ones() {
    let a = rect(10.0, 10.0, 40.0, 20.0);
    let b = rect(60.0, 10.0, 40.0, 20.0);
    let c = rect(110.0, 10.0, 40.0, 20.0);
    let d = rect(10.0, 50.0, 40.0, 20.0);
    let whole = rect(10.0, 10.0, 140.0, 20.0);
    let mut page = Page {
        width: 200,
        height: 100,
        lines: vec![
            Line {
                text: "one two three".to_owned(),
                candidates: vec!["one two three".to_owned()],
                bounds: whole,
                corners: corners(whole),
                words: vec![word("one", a), word("two", b), word("three", c)],
            },
            Line {
                text: "four".to_owned(),
                candidates: vec!["four".to_owned()],
                bounds: d,
                corners: corners(d),
                words: vec![word("four", d)],
            },
        ],
    };
    let removal = remove(&mut page, &[false, false, true, true]);
    assert_eq!(removal.lines, 1);
    assert_eq!(
        removal
            .words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>(),
        ["three", "four"]
    );
    // The kept line lost its last word: one piece, its two words.
    let pieces = removal.pieces[0].as_ref().unwrap();
    assert_eq!(pieces.len(), 1);
    assert_eq!(pieces[0].bounds, rect(10.0, 10.0, 90.0, 20.0));
    assert_eq!(page.lines.len(), 1);
    let line = &page.lines[0];
    assert_eq!(line.text, "one two");
    assert_eq!(line.candidates, ["one two"]);
    assert_eq!(line.bounds, rect(10.0, 10.0, 90.0, 20.0));
    assert!((line.corners[1].x - 100.0).abs() < 1e-9);
    assert!((line.corners[0].x - 10.0).abs() < 1e-9);
}

#[test]
fn nothing_marked_changes_nothing() {
    let r = rect(10.0, 10.0, 40.0, 20.0);
    let mut page = page_of(&[("one", r)]);
    let before = page.clone();
    let removal = remove(&mut page, &[false]);
    assert!(removal.words.is_empty());
    assert_eq!(removal.lines, 0);
    assert_eq!(removal.pieces, [None]);
    assert_eq!(page, before);
}

#[test]
fn a_removed_middle_word_splits_its_line_into_pieces() {
    let a = rect(10.0, 10.0, 40.0, 20.0);
    let b = rect(60.0, 10.0, 40.0, 20.0);
    let c = rect(110.0, 10.0, 40.0, 20.0);
    let d = rect(160.0, 10.0, 40.0, 20.0);
    let whole = rect(10.0, 10.0, 190.0, 20.0);
    let mut page = Page {
        width: 220,
        height: 40,
        lines: vec![Line {
            text: "a b c d".to_owned(),
            candidates: vec!["a b c d".to_owned()],
            bounds: whole,
            corners: corners(whole),
            words: vec![word("a", a), word("b", b), word("c", c), word("d", d)],
        }],
    };
    let removal = remove(&mut page, &[false, true, false, false]);
    let pieces = removal.pieces[0].as_ref().unwrap();
    assert_eq!(pieces.len(), 2);
    assert_eq!(pieces[0].bounds, a);
    assert_eq!(pieces[1].bounds, rect(110.0, 10.0, 90.0, 20.0));
    // Neither piece reaches over the removed word.
    for p in pieces {
        assert!(
            p.corners.iter().all(|q| q.x <= b.x || q.x >= b.right()),
            "{p:?}"
        );
    }
    // The line itself still spans its kept words.
    assert_eq!(page.lines[0].bounds, whole);
}

#[test]
fn the_report_is_counts_only() {
    let r = Report {
        words: 50,
        judged: 26,
        removed_words: 26,
        removed_lines: 9,
        painted: true,
        blocks_before: 11,
        blocks_after: 4,
        elapsed: Duration::from_millis(120),
        ..Report::default()
    };
    assert_eq!(
        r.to_string(),
        "bleed-through: removed 26 of 50 words, 9 whole lines; blocks 11 -> 4 (120 ms)"
    );
    let unpainted = Report {
        painted: false,
        kept_unpainted: 2,
        ..r.clone()
    };
    assert_eq!(
        unpainted.to_string(),
        "bleed-through: removed 26 of 50 words, 9 whole lines; blocks 11 -> 4; \
         not painted (nothing reads the page); 2 kept (no paper colour to paint them with) (120 ms)"
    );
    let none = Report {
        words: 3,
        ..Report::default()
    };
    assert_eq!(none.to_string(), "bleed-through: none of 3 words (0 ms)");
    let skipped = Report {
        words: 40,
        judged: 12,
        skipped: Some("the page could not be painted: it is too large".to_owned()),
        ..Report::default()
    };
    assert_eq!(
        skipped.to_string(),
        "bleed-through: removal skipped, 12 of 40 words judged bleed-through kept \
         (the page could not be painted: it is too large)"
    );
    let unchecked = Report {
        words: 40,
        skipped: Some("the sides differ in size".to_owned()),
        ..Report::default()
    };
    assert_eq!(
        unchecked.to_string(),
        "bleed-through: not checked (the sides differ in size)"
    );
}

#[test]
fn only_sides_of_one_size_and_resolution_are_compared() {
    let raster = |w: u32, h: u32, dpi: f64| {
        Raster::reduce(&vec![PAPER; (w * h) as usize], w, h, dpi).unwrap()
    };
    let a = raster(1000, 100, 300.0);
    assert!(comparable(&a, &raster(1010, 100, 300.0)));
    assert!(comparable(&a, &raster(1000, 101, 300.0)));
    // Width, or height, more than 2 % apart.
    assert!(!comparable(&a, &raster(1050, 100, 300.0)));
    assert!(!comparable(&a, &raster(1000, 110, 300.0)));
    // Another resolution, even one reduced by the same factor.
    assert!(!comparable(&a, &raster(1000, 100, 310.0)));
    assert!(!comparable(&a, &raster(1000, 100, 150.0)));
    assert!(Raster::reduce(&[PAPER; 4], 2, 2, 0.0).is_none());
    assert!(Raster::reduce(&[PAPER; 4], 2, 2, f64::NAN).is_none());
}
