//! The strip cutter on synthetic bitmaps: what counts as ink, the columns
//! that are ignored as rules, where a cut may be made, the line counts, the
//! floor-aware limits, the per-strip checks, and that no cut goes through
//! ink.

// Synthetic images: sizes and rows are small, and a one-range list is the
// answer of a block that is not cut.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::single_range_in_vec_init
)]

use std::ops::Range;

use super::*;
use crate::vision::{self, Point};

const WIDTH: u32 = 120;

/// A white `WIDTH` x `height` image with a black bar of 6 pixels in every
/// row of `ink`. Each entry of `ink` has its own columns (as text has its own
/// strokes), so that no column is inked in many rows and ink stays a small
/// part of the image.
fn image(height: u32, ink: &[Range<usize>]) -> GrayImage {
    let mut pixels = vec![255_u8; (WIDTH * height) as usize];
    for (i, rows) in ink.iter().enumerate() {
        let left = 10 + 8 * (i % 10);
        for y in rows.clone() {
            let start = y * WIDTH as usize + left;
            pixels[start..start + 6].fill(0);
        }
    }
    GrayImage::new(WIDTH, height, pixels).unwrap()
}

/// `gray` with `value` in the `columns` of the `rows`.
fn paint(gray: &GrayImage, columns: Range<usize>, rows: Range<usize>, value: u8) -> GrayImage {
    let width = gray.width() as usize;
    let mut pixels = gray.pixels().to_vec();
    for y in rows {
        pixels[y * width + columns.start..y * width + columns.end].fill(value);
    }
    GrayImage::new(gray.width(), gray.height(), pixels).unwrap()
}

/// `count` lines of 10 rows with a gap of `gap` rows between them and 5 rows
/// of margin above and below: the ink ranges, and the image's height.
fn lines(count: usize, gap: usize) -> (Vec<Range<usize>>, usize) {
    let ink: Vec<Range<usize>> = (0..count)
        .map(|i| {
            let top = 5 + i * (10 + gap);
            top..top + 10
        })
        .collect();
    let height = 5 + count * 10 + (count - 1) * gap + 5;
    (ink, height)
}

/// The line extents as Vision's boxes would give them: the ink rows.
fn bands(ink: &[Range<usize>]) -> Vec<Band> {
    ink.iter().map(|r| (r.start as f64, r.end as f64)).collect()
}

/// The image of `ink` and, besides it, ink across the gap before line `k`
/// for each `k` of `bridged` (a descender, a stray stroke), which Vision's
/// boxes do not know about.
fn bridged(ink: &[Range<usize>], height: usize, bridged: &[usize]) -> GrayImage {
    let mut all = ink.to_vec();
    all.extend(bridged.iter().map(|&k| ink[k - 1].end..ink[k].start));
    image(height as u32, &all)
}

fn page_rect(y: u32, height: u32) -> PixelRect {
    PixelRect {
        x: 7,
        y,
        width: WIDTH,
        height,
    }
}

/// The cut plan of the crop `gray` with the gaps' runs read from its pixels.
fn plan(
    gray: &GrayImage,
    bands: &[Band],
    max_lines: usize,
    max_strips: usize,
) -> Vec<Range<usize>> {
    let ink = Ink::new(gray).expect("a light crop");
    strip_rows(
        bands,
        gray.height() as usize,
        max_lines,
        max_strips,
        &mut |gap| ink.gap_runs(&gap.window, gap.line_height),
    )
}

/// The blank runs of the gap before line `index` of `bands`.
fn runs_at(gray: &GrayImage, bands: &[Band], index: usize) -> Vec<Range<usize>> {
    let ink = Ink::new(gray).expect("a light crop");
    let gap = gap_before(&line_rows(bands), index, gray.height() as usize).expect("a gap");
    ink.gap_runs(&gap.window, gap.line_height)
}

/// The limits of a reader with no floor and no resolution cap.
fn limits(max_lines: usize, max_strips: usize) -> StripLimits {
    StripLimits {
        max_lines,
        max_strips,
        scale: 1.0,
        floor_pixels: 0,
    }
}

// ---- line_rows ---------------------------------------------------------------

#[test]
fn lines_side_by_side_are_one_printed_row() {
    // Two boxes at the same height, and a third below them.
    let rows = line_rows(&[(10.0, 30.0), (11.0, 31.0), (50.0, 70.0)]);
    assert_eq!(rows, [(10.0, 31.0), (50.0, 70.0)]);
}

#[test]
fn lines_that_barely_touch_are_two_rows() {
    // Overlap of 3 of 20 rows is well under half.
    let rows = line_rows(&[(10.0, 30.0), (27.0, 47.0)]);
    assert_eq!(rows, [(10.0, 30.0), (27.0, 47.0)]);
}

#[test]
fn line_rows_are_sorted_and_drop_unusable_boxes() {
    let rows = line_rows(&[
        (50.0, 70.0),
        (f64::NAN, 5.0),
        (10.0, 30.0),
        (8.0, f64::INFINITY),
        (40.0, 40.0),
    ]);
    assert_eq!(rows, [(10.0, 30.0), (50.0, 70.0)]);
    assert!(line_rows(&[]).is_empty());
}

#[test]
fn bands_are_in_the_rows_of_the_crop() {
    let line = |y: f64, height: f64| vision::Line {
        text: String::new(),
        candidates: Vec::new(),
        bounds: vision::Rect {
            x: 0.0,
            y,
            width: 10.0,
            height,
        },
        corners: [Point { x: 0.0, y }; 4],
        words: Vec::new(),
    };
    let page = vision::Page {
        width: 500,
        height: 500,
        lines: vec![line(120.0, 20.0), line(150.5, 20.0), line(f64::NAN, 5.0)],
    };
    // Lines 0, 1, 2 and a missing 9; the crop starts at row 100.
    let rect = PixelRect {
        x: 0,
        y: 100,
        width: 50,
        height: 100,
    };
    assert_eq!(
        block_bands(&page, &[0, 1, 2, 9], rect),
        [(20.0, 40.0), (50.5, 70.5)]
    );
}

// ---- ink and blank runs ------------------------------------------------------

#[test]
fn the_blank_runs_are_the_bands_between_ink() {
    let (ink, height) = lines(3, 10);
    let gray = image(height as u32, &ink);
    let ink_of = Ink::new(&gray).unwrap();
    // The margins at the top and the bottom are not between ink.
    assert_eq!(ink_of.gap_runs(&(0..height), 10), [15..25, 35..45]);
    // Only the runs that meet the window are given.
    assert_eq!(ink_of.gap_runs(&(20..30), 10), [15..25]);
    assert!(ink_of.gap_runs(&(27..30), 10).is_empty());
    assert!(ink_of.gap_runs(&(5..5), 10).is_empty());
    assert!(ink_of.gap_runs(&(5..height + 1), 10).is_empty());
}

#[test]
fn a_run_of_one_row_is_not_a_run() {
    let gray = image(30, &[2..10, 11..20]);
    let ink = Ink::new(&gray).unwrap();
    assert!(ink.gap_runs(&(0..30), 5).is_empty());
    let gray = image(30, &[2..10, 12..20]);
    assert_eq!(Ink::new(&gray).unwrap().gap_runs(&(0..30), 5), [10..12]);
}

#[test]
fn ink_is_sixteen_levels_darker_than_the_background() {
    // The median is 200, so ink is below 184: 184 is not ink, 183 is.
    let mut pixels = vec![200_u8; (WIDTH * 20) as usize];
    // Ink at rows 1 and 18 so that the rows between are bounded.
    pixels[WIDTH as usize + 3] = 0;
    pixels[18 * WIDTH as usize + 3] = 0;
    let at = |level_at_5: u8, level_at_12: u8| {
        let mut pixels = pixels.clone();
        pixels[5 * WIDTH as usize + 9] = level_at_5;
        pixels[12 * WIDTH as usize + 9] = level_at_12;
        let gray = GrayImage::new(WIDTH, 20, pixels).unwrap();
        Ink::new(&gray).unwrap().gap_runs(&(0..20), 5)
    };
    assert_eq!(at(184, 184), [2..18]);
    assert_eq!(at(184, 183), [2..12, 13..18]);
    assert_eq!(at(183, 183), [2..5, 6..12, 13..18]);
}

#[test]
fn a_dark_background_is_not_looked_at() {
    // Median grey 127: a dark page, where the ink is the light part.
    let dark = GrayImage::new(WIDTH, 20, vec![127_u8; (WIDTH * 20) as usize]).unwrap();
    assert!(Ink::new(&dark).is_none());
    let light = GrayImage::new(WIDTH, 20, vec![128_u8; (WIDTH * 20) as usize]).unwrap();
    assert!(Ink::new(&light).is_some());
    // Light text on a black block: more than half of the pixels are dark.
    let (ink, height) = lines(8, 10);
    let pixels: Vec<u8> = image(height as u32, &ink)
        .pixels()
        .iter()
        .map(|p| 255 - p)
        .collect();
    let gray = GrayImage::new(WIDTH, height as u32, pixels).unwrap();
    assert!(Ink::new(&gray).is_none());
    // And the block is read whole.
    let rect = page_rect(1000, height as u32);
    assert_eq!(
        strip_rects(rect, Some(&gray), &bands(&ink), &limits(4, 99)),
        [rect]
    );
}

#[test]
fn a_grey_stroke_across_the_gap_blocks_the_cut() {
    // Level 220 on white: darker than the old margin of 40 saw (215), and
    // darker than the margin of 16 (239). A stroke that crosses a gap and
    // runs two rows beyond it is not a rule.
    let (ink, height) = lines(8, 10);
    let crossing = |level: u8| {
        let mut gray = image(height as u32, &ink);
        for k in 1..8 {
            gray = paint(&gray, 100..101, ink[k - 1].end - 2..ink[k].start + 2, level);
        }
        gray
    };
    assert_eq!(plan(&crossing(240), &bands(&ink), 4, 99).len(), 2);
    // 239 is the background less 16: not darker, so not ink; 238 is.
    assert_eq!(plan(&crossing(239), &bands(&ink), 4, 99).len(), 2);
    assert_eq!(plan(&crossing(238), &bands(&ink), 4, 99), [0..height]);
    assert_eq!(plan(&crossing(220), &bands(&ink), 4, 99), [0..height]);
    // The one gap: no run meets it.
    assert!(runs_at(&crossing(220), &bands(&ink), 4).is_empty());
    assert_eq!(runs_at(&crossing(240), &bands(&ink), 4), [75..85]);
}

#[test]
fn a_continuous_table_rule_is_ignored_and_the_block_is_cut_between_its_rows() {
    let (ink, height) = lines(8, 10);
    let gray = image(height as u32, &ink);
    // A rule through every row, 6 px wide at most.
    for width in [1, 3, MAX_RULE_WIDTH] {
        let ruled = paint(&gray, 100..100 + width, 0..height, 0);
        assert_eq!(plan(&ruled, &bands(&ink), 4, 99), [0..80, 80..height]);
        assert_eq!(runs_at(&ruled, &bands(&ink), 4), [75..85]);
    }
    // Wider than that it is a band of ink, not a rule.
    let band = paint(&gray, 100..100 + MAX_RULE_WIDTH + 1, 0..height, 0);
    assert_eq!(plan(&band, &bands(&ink), 4, 99), [0..height]);
    // A rule at the edge of the crop too.
    let edge = paint(&gray, 0..2, 0..height, 0);
    assert_eq!(plan(&edge, &bands(&ink), 4, 99), [0..80, 80..height]);
}

#[test]
fn a_rule_that_a_mask_paints_in_part_is_no_rule_so_strips_are_planned_unpainted() {
    // The table rule of the test above, and a neighbour's text over it above
    // the gaps (rows 66..70 and 86..90 at columns 95..110), as a block mask
    // paints it. Painted, the rule is broken within a line of each gap that
    // a cut is tried in (before lines 4, 3 and 5) and is ink in the gaps:
    // the block would not be cut. This is why the pipeline plans the strips
    // on the page as scanned and paints only the strips it cuts.
    let (ink, height) = lines(8, 10);
    let ruled = paint(&image(height as u32, &ink), 100..102, 0..height, 0);
    assert_eq!(plan(&ruled, &bands(&ink), 4, 99), [0..80, 80..height]);
    let frame = PixelRect {
        x: 0,
        y: 0,
        width: WIDTH,
        height: height as u32,
    };
    let mask: Vec<super::super::Run> = (66..70)
        .chain(86..90)
        .map(|y| super::super::Run { y, x0: 95, x1: 110 })
        .collect();
    let mut pixels = ruled.pixels().to_vec();
    let painted = super::super::mask::paint(&mut pixels, 1, frame, &mask);
    assert_eq!(painted, mask, "painted with the white around it");
    let broken = GrayImage::new(WIDTH, height as u32, pixels).unwrap();
    assert_eq!(plan(&broken, &bands(&ink), 4, 99), [0..height]);
}

#[test]
fn a_rule_must_run_a_line_past_the_gap_on_both_sides() {
    let (ink, height) = lines(8, 10);
    let gray = image(height as u32, &ink);
    // The gap before line 4 is rows 75..85 (window 73..87) between lines 10
    // rows tall: a rule covers 63..97.
    let rule = |rows: Range<usize>| runs_at(&paint(&gray, 100..102, rows, 0), &bands(&ink), 4);
    assert_eq!(rule(63..97), [75..85]);
    assert!(rule(64..97).is_empty(), "one row short above");
    assert!(rule(63..96).is_empty(), "one row short below");
    // A stroke that fills the gap and no more is not a rule.
    assert!(rule(75..85).is_empty());
    assert!(rule(73..87).is_empty());
    // Nor one with a break in it: the one blank row is not a run.
    let mut broken = paint(&gray, 100..102, 63..97, 0);
    broken = paint(&broken, 100..102, 80..81, 255);
    assert!(runs_at(&broken, &bands(&ink), 4).is_empty());
}

#[test]
fn stacked_stems_with_a_descender_are_text_not_a_rule() {
    // Digits "1" stacked in a column: a stem in every line, separate from the
    // next by a gap, together inked in more than half of the rows, and a
    // descender that runs down from a stem to just short of the next line.
    let (ink, height) = lines(8, 10);
    let mut gray = image(height as u32, &ink);
    for rows in &ink {
        gray = paint(&gray, 100..102, rows.clone(), 0);
    }
    // The stems alone are half of the rows: by the old rule (a column inked
    // in half the rows is a rule) the column was ignored.
    let stems: usize = ink.iter().map(Range::len).sum();
    assert!(stems * 2 >= height);
    for k in 1..8 {
        // 9 of the gap's 10 rows, leaving one blank before the next line.
        gray = paint(&gray, 100..102, ink[k - 1].end..ink[k].start - 1, 0);
    }
    let inked = (0..height)
        .filter(|&y| gray.pixels()[y * WIDTH as usize + 100] < 128)
        .count();
    assert!(inked * 2 > height, "{inked} of {height} rows");
    // The column is not a rule, so the descender is ink and no gap has a run
    // of two blank rows.
    for k in 1..8 {
        assert!(runs_at(&gray, &bands(&ink), k).is_empty(), "gap {k}");
    }
    assert_eq!(plan(&gray, &bands(&ink), 4, 99), [0..height]);
    // The same column without the descenders: the gap is blank.
    let mut clean = image(height as u32, &ink);
    for rows in &ink {
        clean = paint(&clean, 100..102, rows.clone(), 0);
    }
    assert_eq!(plan(&clean, &bands(&ink), 4, 99), [0..80, 80..height]);
}

// ---- max_strips, target_strips and strip_fits --------------------------------

#[test]
fn the_strip_limit_is_the_whole_floors_in_the_scaled_area() {
    // 56448 px floor.
    assert_eq!(max_strips(56_448, 1.0, 56_448), 1);
    assert_eq!(max_strips(56_447, 1.0, 56_448), 0);
    assert_eq!(max_strips(564_480, 1.0, 56_448), 10);
    // 300 dpi capped at 150: a quarter of the area.
    assert_eq!(max_strips(2_257_920, 0.5, 56_448), 10);
    assert_eq!(max_strips(2_257_919, 0.5, 56_448), 9);
    // A scale that is not in (0, 1] counts as 1.
    assert_eq!(max_strips(564_480, 0.0, 56_448), 10);
    assert_eq!(max_strips(564_480, 2.0, 56_448), 10);
    assert_eq!(max_strips(564_480, f64::NAN, 56_448), 10);
    assert_eq!(max_strips(564_480, 1.0, 0), 0);
}

#[test]
fn the_target_is_the_strips_that_hold_the_lines_within_the_limits() {
    assert_eq!(target_strips(8, 4, 99), 2);
    assert_eq!(target_strips(9, 4, 99), 3);
    assert_eq!(target_strips(9, 4, 2), 2);
    assert_eq!(target_strips(4, 4, 99), 1);
    assert_eq!(target_strips(3, 4, 99), 1);
    assert_eq!(target_strips(9, 0, 99), 1);
    assert_eq!(target_strips(9, 4, 1), 1);
    assert_eq!(target_strips(9, 4, 0), 1);
}

#[test]
fn a_strip_holds_the_floor_with_a_margin_and_is_not_too_thin() {
    // 1.15 times the floor of 56448 is 64915.2.
    assert!(!strip_fits(100, 649, 1.0, 56_448));
    assert!(strip_fits(100, 650, 1.0, 56_448));
    // The scale counts squared: 800 x 284 at half the size is 56800 px,
    // above the floor itself and under the margin.
    assert!(!strip_fits(800, 284, 0.5, 56_448));
    assert!(strip_fits(800, 284, 0.5, 49_000));
    assert!(strip_fits(800, 284, 1.0, 56_448));
    // A scale outside (0, 1] counts as 1.
    assert!(strip_fits(800, 284, 2.0, 56_448));
    // The long side may be 100 times the short one, not more.
    assert!(strip_fits(10_000, 100, 1.0, 1_000));
    assert!(!strip_fits(10_100, 100, 1.0, 1_000));
    assert!(!strip_fits(100, 10_100, 1.0, 1_000));
    assert!(!strip_fits(6000, 26, 1.0, 10_000));
    // No floor: only the shape counts, and an empty strip never fits.
    assert!(strip_fits(120, 80, 1.0, 0));
    assert!(!strip_fits(120, 0, 1.0, 0));
    assert!(!strip_fits(0, 80, 1.0, 0));
}

// ---- strip_rows --------------------------------------------------------------

/// The cut rows of `ranges`: the starts of every strip but the first.
fn cuts(ranges: &[Range<usize>]) -> Vec<usize> {
    ranges.iter().skip(1).map(|r| r.start).collect()
}

/// The number of lines of `ink` that start in each of `ranges`.
fn held(ranges: &[Range<usize>], ink: &[Range<usize>]) -> Vec<usize> {
    ranges
        .iter()
        .map(|r| ink.iter().filter(|i| r.contains(&i.start)).count())
        .collect()
}

#[test]
fn eight_lines_in_strips_of_four_are_cut_in_the_middle_of_their_gap() {
    let (ink, height) = lines(8, 10);
    let ranges = plan(&image(height as u32, &ink), &bands(&ink), 4, usize::MAX);
    // Line 3 ends at 75 and line 4 starts at 85.
    assert_eq!(ranges, [0..80, 80..height]);
}

#[test]
fn strips_have_nearly_equal_line_counts() {
    // 9 lines at most 4 each: 3 strips of 3, not 4, 4, 1.
    let (ink, height) = lines(9, 10);
    let ranges = plan(&image(height as u32, &ink), &bands(&ink), 4, usize::MAX);
    assert_eq!(held(&ranges, &ink), [3, 3, 3]);
    // 10 lines at most 4: 3 strips of 4, 3, 3.
    let (ink, height) = lines(10, 10);
    let ranges = plan(&image(height as u32, &ink), &bands(&ink), 4, usize::MAX);
    assert_eq!(held(&ranges, &ink), [4, 3, 3]);
}

#[test]
fn a_block_of_at_most_the_limit_stays_whole() {
    let (ink, height) = lines(4, 10);
    let gray = image(height as u32, &ink);
    assert_eq!(plan(&gray, &bands(&ink), 4, 99), [0..height]);
    assert_eq!(plan(&gray, &bands(&ink), 5, 99), [0..height]);
    // The printed rows count, not the boxes: eight boxes in four rows.
    let doubled: Vec<Band> = bands(&ink).into_iter().flat_map(|b| [b, b]).collect();
    assert_eq!(doubled.len(), 8);
    assert_eq!(plan(&gray, &doubled, 4, 99), [0..height]);
}

#[test]
fn no_more_strips_than_the_limit_allows() {
    let (ink, height) = lines(12, 10);
    let gray = image(height as u32, &ink);
    // 12 lines at 3 each would be 4 strips.
    assert_eq!(plan(&gray, &bands(&ink), 3, 99).len(), 4);
    assert_eq!(plan(&gray, &bands(&ink), 3, 3).len(), 3);
    assert_eq!(plan(&gray, &bands(&ink), 3, 2).len(), 2);
    // Fewer than two: the block as it is.
    assert_eq!(plan(&gray, &bands(&ink), 3, 1), [0..height]);
    assert_eq!(plan(&gray, &bands(&ink), 3, 0), [0..height]);
}

#[test]
fn a_block_with_no_blank_scanline_stays_whole() {
    // Ink in every row (a diagonal stroke, so no column is a rule), but
    // Vision sees eight lines.
    let height = 100_u32;
    let mut pixels = vec![255_u8; (WIDTH * height) as usize];
    for y in 0..height as usize {
        pixels[y * WIDTH as usize + 10 + y] = 0;
    }
    let gray = GrayImage::new(WIDTH, height, pixels).unwrap();
    let boxes: Vec<Band> = (0..8)
        .map(|i| (f64::from(i) * 12.0, f64::from(i) * 12.0 + 10.0))
        .collect();
    assert_eq!(plan(&gray, &boxes, 4, 99), [0..height as usize]);
}

#[test]
fn a_gap_with_no_blank_run_gives_its_cut_to_the_gap_before_it() {
    // Seven lines at 4: the cut is planned after the 4th line, but that gap
    // is inked (a descender into the line below). The gap before it is
    // blank: the strips hold 3 and 4 lines.
    let (ink, height) = lines(7, 10);
    let gray = bridged(&ink, height, &[4]);
    let ranges = plan(&gray, &bands(&ink), 4, 99);
    assert_eq!(held(&ranges, &ink), [3, 4]);
    // Line 3 ends at 55 and line 4 starts at 65.
    assert_eq!(cuts(&ranges), [60]);
}

#[test]
fn if_the_gap_before_is_inked_too_the_gap_after_it_is_tried() {
    let (ink, height) = lines(7, 10);
    let gray = bridged(&ink, height, &[3, 4]);
    let ranges = plan(&gray, &bands(&ink), 4, 99);
    // The 5th gap: 5 lines and 2.
    assert_eq!(held(&ranges, &ink), [5, 2]);
    assert_eq!(cuts(&ranges), [100]);
    // The gap before is tried first.
    let gray = bridged(&ink, height, &[4]);
    assert_eq!(held(&plan(&gray, &bands(&ink), 4, 99), &ink), [3, 4]);
}

#[test]
fn three_inked_gaps_in_a_row_leave_the_block_whole() {
    let (ink, height) = lines(7, 10);
    let gray = bridged(&ink, height, &[3, 4, 5]);
    assert_eq!(plan(&gray, &bands(&ink), 4, 99), [0..height]);
}

#[test]
fn a_gap_that_moved_its_cut_costs_the_other_cuts_nothing() {
    // Nine lines in three strips; the second boundary (the 6th gap) is
    // inked, so it is cut at the 5th gap.
    let (ink, height) = lines(9, 10);
    let gray = bridged(&ink, height, &[6]);
    let ranges = plan(&gray, &bands(&ink), 4, 99);
    assert_eq!(held(&ranges, &ink), [3, 2, 4]);
    assert_eq!(cuts(&ranges), [60, 100]);
    // No two boundaries share a gap: with the 3rd gap inked and the 2nd
    // blank the first cut moves up, and the second stays.
    let gray = bridged(&ink, height, &[3]);
    let ranges = plan(&gray, &bands(&ink), 4, 99);
    assert_eq!(held(&ranges, &ink), [2, 4, 3]);
    assert_eq!(cuts(&ranges), [40, 120]);
}

#[test]
fn boundaries_that_would_meet_are_left_out() {
    // Four lines in three strips (one line a strip, at most 3 strips: gaps
    // wanted at 2 and 3), with the 2nd gap inked: the 1st is cut instead, and
    // the 3rd is the second boundary's.
    let (ink, height) = lines(4, 10);
    let gray = bridged(&ink, height, &[2]);
    let ranges = plan(&gray, &bands(&ink), 1, 3);
    assert_eq!(held(&ranges, &ink), [1, 2, 1]);
    // With the 1st and 2nd inked, the first boundary would have to take the
    // 3rd gap, which is the second boundary's: only one cut is made.
    let gray = bridged(&ink, height, &[1, 2]);
    let ranges = plan(&gray, &bands(&ink), 1, 3);
    assert_eq!(held(&ranges, &ink), [3, 1]);
}

#[test]
fn the_cut_is_the_middle_of_the_blank_run_whatever_vision_says() {
    // The real gap is rows 40..60 but Vision's boxes are 3 rows too tall on
    // each end: the cut is still the middle of the blank run.
    let ink = [5..15, 20..30, 30..40, 60..70, 70..80, 85..95];
    let gray = image(100, &ink);
    let boxes: Vec<Band> = ink
        .iter()
        .map(|r| (r.start as f64 - 3.0, r.end as f64 + 3.0))
        .collect();
    // Boxes that overlap by 6 rows of 16 are still separate rows (< half).
    assert_eq!(plan(&gray, &boxes, 3, 99), [0..50, 50..100]);
}

#[test]
fn the_nearest_blank_run_to_the_gap_is_taken() {
    // Between lines 4 and 5 there is a speck of ink, so two runs: 40..45 and
    // 46..70. The gap's middle is 55.
    let ink = [
        0..10,
        10..20,
        20..30,
        30..40,
        45..46,
        70..80,
        80..90,
        90..100,
    ];
    let gray = image(110, &ink);
    let boxes: Vec<Band> = [
        (0, 10),
        (10, 20),
        (20, 30),
        (30, 40),
        (70, 80),
        (80, 90),
        (90, 100),
    ]
    .iter()
    .map(|&(a, b)| (f64::from(a), f64::from(b)))
    .collect();
    // 7 lines at 4: two strips of 4 and 3; the cut is after the 4th line.
    assert_eq!(cuts(&plan(&gray, &boxes, 4, 99)), [58]);
}

#[test]
fn a_blank_run_far_from_the_gap_is_not_a_cut() {
    // The only blank run is far above the gap Vision reports (rows 12..14
    // between a short and a very tall stroke): it does not meet the gap
    // between lines 4 and 5 or its neighbours.
    let ink = [0..12, 14..100];
    let gray = image(110, &ink);
    let boxes: Vec<Band> = (0..8)
        .map(|i| (20.0 + f64::from(i) * 10.0, 28.0 + f64::from(i) * 10.0))
        .collect();
    assert_eq!(plan(&gray, &boxes, 4, 99), [0..110]);
}

#[test]
fn a_mark_that_belongs_to_the_line_above_is_not_cut_off_from_it() {
    // The upper line's box is rows 80..108: its body is rows 80..96 and a
    // detached mark (an accent, a dot) rows 103..107. The next line starts at
    // 108. The blank rows 96..103 lie in the middle of the box, not in the
    // gap (which, widened by 20% of the line, is 102.4 to 113.6): no cut.
    let height = 170;
    let mut ink = vec![80..96, 103..107, 108..132];
    let rows = [(80.0, 108.0), (108.0, 136.0)];
    let cut = |ink: &[Range<usize>]| {
        let gray = image(height as u32, ink);
        let ink = Ink::new(&gray).unwrap();
        plan_rows(&rows, height, 2, &mut |gap| {
            ink.gap_runs(&gap.window, gap.line_height)
        })
    };
    assert_eq!(cut(&ink), [0..height]);
    // Without the mark, the blank band 96..108 is the gap's: cut inside it,
    // in the part that is in the gap.
    ink.remove(1);
    assert_eq!(cut(&ink), [0..105, 105..height]);
}

#[test]
fn boxes_that_overlap_too_much_leave_no_gap() {
    // Two lines whose boxes overlap by 8 of 20 rows (not one printed row):
    // the gap widened by 20% of the line is empty.
    let rows = [(10.0, 30.0), (22.0, 42.0)];
    let gray = image(60, &[12..20, 33..40]);
    let ink = Ink::new(&gray).unwrap();
    let cut = plan_rows(&rows, 60, 2, &mut |gap| {
        ink.gap_runs(&gap.window, gap.line_height)
    });
    assert_eq!(cut, [0..60]);
    // Overlapping by a little, they do have one, with a blank run in it.
    let rows = [(10.0, 30.0), (27.0, 47.0)];
    let gray = image(60, &[12..20, 35..40]);
    let ink = Ink::new(&gray).unwrap();
    let cut = plan_rows(&rows, 60, 2, &mut |gap| {
        ink.gap_runs(&gap.window, gap.line_height)
    });
    assert_eq!(cut.len(), 2);
    assert!((26..31).contains(&cut[1].start), "{cut:?}");
}

#[test]
fn no_cut_goes_through_ink_whatever_the_layout() {
    for count in 2..=14 {
        for gap in [1, 2, 3, 10] {
            for max_lines in 1..=6 {
                for max_strips in [0, 1, 2, 3, 5, 99] {
                    let (ink, height) = lines(count, gap);
                    let gray = image(height as u32, &ink);
                    let ranges = plan(&gray, &bands(&ink), max_lines, max_strips);
                    let what = format!("{count} lines, gap {gap}, {max_lines}/{max_strips}");
                    // They tile the crop.
                    assert_eq!(ranges.first().map(|r| r.start), Some(0), "{what}");
                    assert_eq!(ranges.last().map(|r| r.end), Some(height), "{what}");
                    for pair in ranges.windows(2) {
                        assert_eq!(pair[0].end, pair[1].start, "{what}");
                    }
                    // Every strip is non-empty, and every cut has a blank
                    // row on each side.
                    for r in &ranges {
                        assert!(r.start < r.end, "{what}: {r:?}");
                    }
                    let inked = |y: usize| ink.iter().any(|r| r.contains(&y));
                    for cut in cuts(&ranges) {
                        assert!(!inked(cut) && !inked(cut - 1), "{what}: cut {cut} is ink");
                    }
                    // No more strips than allowed.
                    assert!(ranges.len() <= max_strips.max(1), "{what}");
                    // A gap of one row has no cut; with every gap cuttable no
                    // strip holds more lines than allowed unless the strip
                    // limit forced it.
                    if gap == 1 {
                        assert_eq!(ranges.len(), 1, "{what}");
                    } else if max_strips >= count.div_ceil(max_lines) {
                        for lines_held in held(&ranges, &ink) {
                            assert!(lines_held <= max_lines.max(1), "{what}: {lines_held}");
                        }
                    }
                }
            }
        }
    }
}

// ---- strip_rects -------------------------------------------------------------

#[test]
fn strips_are_page_rectangles_below_the_block_origin() {
    let (ink, height) = lines(8, 10);
    let gray = image(height as u32, &ink);
    let rect = page_rect(1000, height as u32);
    let rects = strip_rects(rect, Some(&gray), &bands(&ink), &limits(4, 99));
    assert_eq!(
        rects,
        [
            PixelRect {
                x: 7,
                y: 1000,
                width: WIDTH,
                height: 80
            },
            PixelRect {
                x: 7,
                y: 1080,
                width: WIDTH,
                height: height as u32 - 80
            },
        ]
    );
}

#[test]
fn a_block_that_cannot_be_looked_at_or_cut_is_its_own_strip() {
    let (ink, height) = lines(8, 10);
    let gray = image(height as u32, &ink);
    let rect = page_rect(1000, height as u32);
    // No pixels.
    assert_eq!(
        strip_rects(rect, None, &bands(&ink), &limits(4, 99)),
        [rect]
    );
    // Pixels of another size.
    let other = page_rect(1000, height as u32 + 1);
    assert_eq!(
        strip_rects(other, Some(&gray), &bands(&ink), &limits(4, 99)),
        [other]
    );
    // Strips off, or too few allowed, or few lines.
    let whole =
        |limits: &StripLimits, bands: &[Band]| strip_rects(rect, Some(&gray), bands, limits);
    assert_eq!(whole(&limits(0, 99), &bands(&ink)), [rect]);
    assert_eq!(whole(&limits(4, 1), &bands(&ink)), [rect]);
    assert_eq!(whole(&limits(4, 99), &bands(&ink)[..4]), [rect]);
    // No lines at all.
    assert_eq!(whole(&limits(4, 99), &[]), [rect]);
}

#[test]
fn a_block_over_the_memory_bound_is_not_looked_at() {
    // 8200 x 8200 px of greyscale is over 64 MiB.
    let side = 8200_u32;
    assert!(u64::from(side) * u64::from(side) > MAX_GRAY_BYTES);
    let gray = GrayImage::new(side, side, vec![255_u8; (side as usize).pow(2)]).unwrap();
    let rect = PixelRect {
        x: 0,
        y: 0,
        width: side,
        height: side,
    };
    let boxes: Vec<Band> = (0..8)
        .map(|i| (100.0 * f64::from(i), 100.0 * f64::from(i) + 50.0))
        .collect();
    assert_eq!(
        strip_rects(rect, Some(&gray), &boxes, &limits(4, 99)),
        [rect]
    );
}

#[test]
fn a_strip_that_would_be_enlarged_to_the_floor_is_not_made() {
    // The reviewer's block: 1420 x 190 px, seven 20-row lines at a pitch of
    // 25 rows from row 10, at 200 of 300 dpi, with the floor of 56448 and
    // up to six lines a strip. Its scaled area holds two floors (119 911 px)
    // and the cut at row 107 is a fine one, but the strip below it is 83 rows,
    // 52 382 px at that scale: it would be enlarged.
    let (width, height) = (1420_u32, 190_u32);
    let mut pixels = vec![255_u8; (width * height) as usize];
    let boxes: Vec<Band> = (0..7)
        .map(|i| (10.0 + 25.0 * f64::from(i), 30.0 + 25.0 * f64::from(i)))
        .collect();
    for (i, &(top, bottom)) in boxes.iter().enumerate() {
        for y in top as usize..bottom as usize {
            let at = y * width as usize + 10 + 8 * i;
            pixels[at..at + 6].fill(0);
        }
    }
    let gray = GrayImage::new(width, height, pixels).unwrap();
    let rect = PixelRect {
        x: 0,
        y: 500,
        width,
        height,
    };
    let scale = 200.0 / 300.0;
    let area = u64::from(width * height);
    let floor = 56_448;
    let allowed = max_strips(area, scale, floor);
    assert_eq!(allowed, 2);
    let at = |scale: f64| StripLimits {
        max_lines: 6,
        max_strips: allowed,
        scale,
        floor_pixels: floor,
    };
    assert_eq!(
        strip_rects(rect, Some(&gray), &boxes, &at(scale)),
        [rect],
        "the block is sent whole"
    );
    // At full size the same cut gives two strips that hold the floor.
    let rects = strip_rects(rect, Some(&gray), &boxes, &at(1.0));
    assert_eq!(rects.len(), 2);
    for strip in &rects {
        assert!(
            strip_fits(strip.width, strip.height, 1.0, floor),
            "{strip:?}"
        );
    }
}

#[test]
fn a_block_too_wide_for_its_height_stays_whole() {
    // 6000 x 52 px with four lines: strips of two lines are 26 rows, 230 to
    // 1, past what the engine takes. The cut itself is possible (two blank
    // rows between the lines).
    let (width, height) = (6000_u32, 52_u32);
    let mut pixels = vec![255_u8; (width * height) as usize];
    let boxes: Vec<Band> = (0..4)
        .map(|i| (2.0 + 12.0 * f64::from(i), 12.0 + 12.0 * f64::from(i)))
        .collect();
    for (i, &(top, bottom)) in boxes.iter().enumerate() {
        for y in top as usize..bottom as usize {
            let at = y * width as usize + 10 + 8 * i;
            pixels[at..at + 6].fill(0);
        }
    }
    let gray = GrayImage::new(width, height, pixels).unwrap();
    let rect = PixelRect {
        x: 3,
        y: 7,
        width,
        height,
    };
    let limits = StripLimits {
        max_lines: 2,
        max_strips: 99,
        scale: 1.0,
        floor_pixels: 10_000,
    };
    assert_eq!(
        plan(&gray, &boxes, 2, 99).len(),
        2,
        "the pixels allow a cut"
    );
    assert_eq!(strip_rects(rect, Some(&gray), &boxes, &limits), [rect]);
}

#[test]
fn a_block_with_a_strip_too_small_is_cut_into_one_strip_fewer() {
    // Nine lines in 180 rows of 120 px, at most 4 lines a strip: three
    // strips of 60 rows (7 200 px each) are under 1.15 times the floor of
    // 8000; two, of 100 and 80 rows, are not.
    let (ink, height) = lines(9, 10);
    let gray = image(height as u32, &ink);
    let rect = page_rect(0, height as u32);
    let at = |floor_pixels: u32| StripLimits {
        max_lines: 4,
        max_strips: 99,
        scale: 1.0,
        floor_pixels,
    };
    let three = strip_rects(rect, Some(&gray), &bands(&ink), &at(6_000));
    assert_eq!(
        three.iter().map(|r| r.height).collect::<Vec<_>>(),
        [60, 60, 60]
    );
    let two = strip_rects(rect, Some(&gray), &bands(&ink), &at(8_000));
    assert_eq!(two.iter().map(|r| r.height).collect::<Vec<_>>(), [100, 80]);
    // Under the floor all the way down: the block.
    assert_eq!(
        strip_rects(rect, Some(&gray), &bands(&ink), &at(12_000)),
        [rect]
    );
}
