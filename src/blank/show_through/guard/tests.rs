//! The own-mark guard on hand-made sheets: a back that is blank apart from
//! the front's print showing through it, and the same back with a faint
//! mark of its own over that print or on bare paper.

use super::{Residual, side_shift};
use crate::blank::show_through::{GUARD_GROUP, GUARD_LEVEL, holds_marks};
use crate::bleed::{Features, Raster, Verdict};
use crate::pipeline::crop::mask::Run;

const W: usize = 600;
const H: usize = 800;
const PAPER: f64 = 240.0;
/// Front pixel `(x, y)` is behind back pixel `(W - 1 - x - DX, y - DY)`:
/// own pixel `p` of the back lies over the front's mirrored pixel
/// `p + (DX, DY) / 2` on the working raster (150 dpi from 300).
const DX: usize = 6;
const DY: usize = 4;
const SHIFT: (i32, i32) = (3, 2);

/// The front: lines of letter-like strokes (6 px wide, 24 px tall, 14 px
/// apart, at 30) in rows 100 to 500, columns 100 to 500.
fn front() -> Vec<f64> {
    let mut px = vec![PAPER; W * H];
    for line in 0..8 {
        let top = 100 + 50 * line;
        for x0 in (100..500).step_by(14) {
            for y in top..top + 24 {
                for x in x0..x0 + 6 {
                    px[y * W + x] = 30.0;
                }
            }
        }
    }
    px
}

/// Where a mark of the back's own lies.
#[derive(Clone, Copy)]
enum Place {
    /// Over the front's print seen from behind.
    OverPrint,
    /// Below it, on bare paper.
    Bare,
}

/// The back: blank paper darkened by `strength` of the front's darkness
/// seen from behind (blurred once by a 3 x 3 box), registered `misregister`
/// px off the shift above (300 dpi pixels, across), with a frame of strokes
/// 6 px wide `mark` grey levels deep at `place` (none for 0), and a little
/// deterministic noise (at most 2 grey levels).
fn back(strength: f64, mark: f64, place: Place, misregister: usize) -> Vec<f64> {
    let front = front();
    let mut dark = vec![0.0; W * H];
    for y in 0..H - DY {
        for x in 0..W - DX - misregister {
            let fx = W - 1 - x - DX - misregister;
            dark[y * W + x] = PAPER - front[(y + DY) * W + fx];
        }
    }
    let mut px = vec![PAPER; W * H];
    let mut seed: u64 = 12_345;
    for y in 1..H - 1 {
        for x in 1..W - 1 {
            let mut sum = 0.0;
            for dy in 0..3 {
                for dx in 0..3 {
                    sum += dark[(y + dy - 1) * W + x + dx - 1];
                }
            }
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            #[allow(clippy::cast_precision_loss)]
            let noise = ((seed >> 33) % 5) as f64 - 2.0;
            px[y * W + x] = PAPER - strength * sum / 9.0 + noise;
        }
    }
    if mark > 0.0 {
        let (x0, y0) = match place {
            Place::OverPrint => (180, 180),
            Place::Bare => (180, 620),
        };
        for y in y0..y0 + 80 {
            for x in x0..x0 + 160 {
                let edge = (x - x0).min(x0 + 159 - x).min((y - y0).min(y0 + 79 - y));
                if edge < 6 || (x - x0) % 40 < 6 {
                    px[y * W + x] -= mark;
                }
            }
        }
    }
    px
}

fn raster(px: &[f64]) -> Raster {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let gray: Vec<u8> = px
        .iter()
        .map(|&v| v.round().clamp(0.0, 255.0) as u8)
        .collect();
    let size = |n: usize| u32::try_from(n).expect("a small page");
    Raster::reduce(&gray, size(W), size(H), 300.0).expect("a W x H raster")
}

/// The runs the paint changes: the print area seen from behind.
fn painted() -> Vec<Run> {
    (96..500).map(|y| Run { y, x0: 90, x1: 500 }).collect()
}

fn measure(back: &[f64]) -> Residual {
    Residual::measure(&raster(back), &raster(&front()), SHIFT, &painted(), 0.03)
        .expect("the relation is measured")
}

#[test]
fn show_through_alone_is_accounted_for_at_every_strength() {
    for strength in [0.1, 0.18, 0.28] {
        let residual = measure(&back(strength, 0.0, Place::Bare, 0));
        let fitted = f64::from(residual.relation.strength);
        // The box blur takes some darkness from thin strokes; the fit sees
        // it through the blur it chooses.
        assert!(
            (fitted - strength).abs() <= 0.25 * strength,
            "{strength}: fitted {fitted}"
        );
        assert!(!holds_marks(&residual), "{strength}: {residual:?}");
    }
}

#[test]
fn a_registration_a_pixel_off_is_not_a_mark() {
    let residual = measure(&back(0.28, 0.0, Place::Bare, 2));
    assert!(!holds_marks(&residual));
}

#[test]
fn a_faint_mark_over_the_print_or_on_bare_paper_is_found() {
    for strength in [0.1, 0.28] {
        let over = measure(&back(strength, 15.0, Place::OverPrint, 0));
        assert!(holds_marks(&over), "{strength}");
        assert!(over.largest(GUARD_LEVEL).painted >= GUARD_GROUP);
        let bare = measure(&back(strength, 15.0, Place::Bare, 0));
        assert!(holds_marks(&bare), "{strength}");
        let groups = bare.largest(GUARD_LEVEL);
        assert!(groups.unpainted >= GUARD_GROUP && groups.painted < GUARD_GROUP);
    }
}

#[test]
fn a_mark_fainter_than_the_level_is_not_found() {
    let residual = measure(&back(0.18, f64::from(GUARD_LEVEL) - 4.0, Place::Bare, 0));
    assert!(!holds_marks(&residual));
}

#[test]
fn the_edges_are_not_judged() {
    // A mark in the band the pixel rule leaves out: with a margin of a
    // quarter the bare-paper mark (rows 620 to 700 of 800) is inside it.
    let back = back(0.18, 40.0, Place::Bare, 0);
    assert!(holds_marks(&measure(&back)));
    let wide = Residual::measure(&raster(&back), &raster(&front()), SHIFT, &painted(), 0.25)
        .expect("measured");
    assert!(!holds_marks(&wide));
}

#[test]
fn too_little_print_behind_the_side_cannot_be_measured() {
    let paper = vec![PAPER; W * H];
    let err = Residual::measure(&raster(&paper), &raster(&paper), SHIFT, &[], 0.03);
    assert!(err.is_err());
}

fn verdict(bleed: bool, shift: (i32, i32)) -> Verdict {
    Verdict {
        bleed,
        features: Some(Features {
            ncc: 0.9,
            side: 0.1,
            own: 20.0,
            source: 200.0,
            rest: 2.0,
            blob: 0,
            shift,
        }),
    }
}

#[test]
fn the_shift_is_the_sheets_or_that_of_the_removed_words_when_they_agree() {
    // Three or more words at one shift: the sheet's.
    let three = [
        verdict(true, (3, 2)),
        verdict(true, (3, 2)),
        verdict(true, (4, 2)),
    ];
    assert_eq!(side_shift(&three, &[true; 3]), Some((3, 2)));
    // Two removed words within 2 px of each other: their median.
    let two = [
        verdict(true, (3, 2)),
        verdict(true, (5, 1)),
        verdict(false, (40, 40)),
    ];
    assert_eq!(side_shift(&two, &[true, true, false]), Some((5, 2)));
    // Words that disagree, or none removed: no shift.
    let apart = [verdict(true, (3, 2)), verdict(true, (12, 2))];
    assert_eq!(side_shift(&apart, &[true, true]), None);
    assert_eq!(side_shift(&apart, &[false, false]), None);
    // A word confirmed but not removed in the end (its place not painted)
    // does not count.
    assert_eq!(side_shift(&apart, &[true, false]), Some((3, 2)));
}
