//! Crop geometry as pure logic: padding, clipping against neighbouring lines,
//! clamping, the target's mark, the scale factor and the pixel limits.

use super::fixture::{corners, page, text_line};
use crate::imageio::{MARK_BAND, Mark, PixelRect};
use crate::tiebreak::geometry::{MAX_SCALE, MAX_SIDE, PageGeometry, Refusal, line_crop, scale_for};
use crate::vision;

fn px(x: u32, y: u32, width: u32, height: u32) -> PixelRect {
    PixelRect {
        x,
        y,
        width,
        height,
    }
}

/// `line` with every box `height` high.
fn with_height(mut line: vision::Line, height: f64) -> vision::Line {
    line.bounds.height = height;
    line.corners = corners(line.bounds);
    for w in &mut line.words {
        w.bounds.height = height;
        w.corners = corners(w.bounds);
    }
    line
}

/// `line` moved down by `dy`.
fn moved(mut line: vision::Line, dx: f64, dy: f64) -> vision::Line {
    line.bounds.x += dx;
    line.bounds.y += dy;
    line.corners = corners(line.bounds);
    for w in &mut line.words {
        w.bounds.x += dx;
        w.bounds.y += dy;
        w.corners = corners(w.bounds);
    }
    line
}

/// Two lines of two words each, `gap` px apart (they are 40 px high, so
/// the second starts at `140 + gap`); the first starts at y = 100.
fn two_lines(gap: f64) -> vision::Page {
    page(vec![
        text_line("aaa bbb", 100.0, 100.0),
        text_line("ccc ddd", 100.0, 140.0 + gap),
    ])
}

#[test]
fn the_crop_is_the_union_of_the_lines_word_boxes_grown_by_a_quarter_of_the_median_line_height() {
    // Words: alpha 100..200, beta 220..300, gamma 320..420, delta 440..540 at
    // y 200..240; the median line height is 40, so the margin is 10.
    let p = page(vec![text_line("alpha beta gamma delta", 100.0, 200.0)]);
    let crop = line_crop(&p, 0, 2).expect("a crop");
    assert_eq!(crop.rect, px(90, 190, 460, 60));
    // The same line for every word of it.
    for word in 0..4 {
        assert_eq!(line_crop(&p, 0, word).unwrap().rect, crop.rect);
    }
    // The page geometry (the median is worked out once per page) gives the
    // same crops.
    let geometry = PageGeometry::new(&p);
    for word in 0..4 {
        assert_eq!(geometry.crop(0, word), line_crop(&p, 0, word));
    }
}

#[test]
fn the_mark_is_the_target_words_own_columns_not_its_place_in_a_count() {
    let p = page(vec![text_line("alpha beta gamma delta", 100.0, 200.0)]);
    // beta is 220..300, delta 440..540.
    assert_eq!(
        line_crop(&p, 0, 1).unwrap().mark,
        Mark { x: 220, width: 80 }
    );
    assert_eq!(
        line_crop(&p, 0, 3).unwrap().mark,
        Mark { x: 440, width: 100 }
    );
    // Rounded outwards to whole pixels.
    let mut odd = p.clone();
    odd.lines[0].words[1].bounds.x = 220.4;
    odd.lines[0].words[1].bounds.width = 80.2;
    assert_eq!(
        line_crop(&odd, 0, 1).unwrap().mark,
        Mark { x: 220, width: 81 }
    );
    // The word the dispute is about, not the first: a reversed word order
    // changes nothing.
    let mut line = text_line("aaa bbb ccc", 100.0, 200.0);
    line.words.reverse();
    let q = page(vec![line]);
    assert_eq!(
        line_crop(&q, 0, 0).unwrap().mark,
        Mark { x: 260, width: 60 }
    );
}

#[test]
fn the_crop_is_clamped_to_the_page() {
    // Top left: 4 - 10 and 3 - 10 are off the page.
    let p = page(vec![text_line("ab cd", 4.0, 3.0)]);
    assert_eq!(line_crop(&p, 0, 0).unwrap().rect, px(0, 0, 114, 53));
    // Bottom right: the line runs 2800..3020 and 2970..3010.
    let q = page(vec![text_line("abcdefg hij", 2800.0, 2970.0)]);
    assert_eq!(line_crop(&q, 0, 1).unwrap().rect, px(2790, 2960, 210, 40));
    // The mark stays inside the crop.
    let m = line_crop(&q, 0, 1).unwrap();
    assert!(m.mark.x >= m.rect.x && m.mark.x + m.mark.width <= m.rect.x + m.rect.width);
}

#[test]
fn the_margin_follows_the_median_line_height_of_the_page() {
    // Heights 24, 24 and 100: the median is 24, so the margin is 6.
    let p = page(vec![
        with_height(text_line("one two", 100.0, 100.0), 24.0),
        with_height(text_line("three four", 100.0, 300.0), 24.0),
        with_height(text_line("big", 100.0, 500.0), 100.0),
    ]);
    // "one two": 100..200 (one 60, two 60, gap 20 = 140 -> 100..240), 100..124.
    let crop = line_crop(&p, 0, 0).unwrap();
    assert_eq!(crop.rect, px(94, 94, 152, 36));
}

// ---- outlying boxes and unusable boxes ---------------------------------------------

#[test]
fn an_outlying_word_box_does_not_stretch_the_crop_and_is_not_a_target() {
    let mut p = page(vec![text_line("alpha beta gamma delta", 100.0, 200.0)]);
    // Vision put delta's box far to the right, outside the line's box.
    p.lines[0].words[3].bounds.x = 2500.0;
    p.lines[0].words[3].corners = corners(p.lines[0].words[3].bounds);
    // alpha..gamma only: 100..420 grown by 10.
    assert_eq!(line_crop(&p, 0, 0).unwrap().rect, px(90, 190, 340, 60));
    assert_eq!(line_crop(&p, 0, 2).unwrap().rect, px(90, 190, 340, 60));
    assert_eq!(line_crop(&p, 0, 3), Err(Refusal::BadTarget));
}

#[test]
fn a_target_box_that_is_degenerate_or_mostly_outside_its_line_is_refused() {
    let base = page(vec![text_line("alpha beta gamma", 100.0, 200.0)]);
    let set = |edit: &dyn Fn(&mut vision::Rect)| {
        let mut p = base.clone();
        edit(&mut p.lines[0].words[1].bounds);
        p
    };
    // Degenerate: no area, negative size, not finite.
    for p in [
        set(&|r| r.width = 0.0),
        set(&|r| r.height = 0.0),
        set(&|r| r.width = -80.0),
        set(&|r| r.height = -40.0),
        set(&|r| r.x = f64::NAN),
        set(&|r| r.width = f64::INFINITY),
        set(&|r| r.y = f64::NEG_INFINITY),
    ] {
        assert_eq!(
            line_crop(&p, 0, 1),
            Err(Refusal::BadTarget),
            "{:?}",
            p.lines[0].words[1].bounds
        );
    }
    // Mostly outside the line's box: below it, or sideways.
    assert_eq!(
        line_crop(&set(&|r| r.y += 30.0), 0, 1),
        Err(Refusal::BadTarget)
    );
    assert_eq!(
        line_crop(&set(&|r| r.x += 400.0), 0, 1),
        Err(Refusal::BadTarget)
    );
    // More than half inside is fine (an outlying pixel or two is not an error).
    assert!(line_crop(&set(&|r| r.y += 10.0), 0, 1).is_ok());
    // A bad word that is not the target only drops out of the union.
    let mut other = base.clone();
    other.lines[0].words[2].bounds.x = f64::NAN;
    assert_eq!(line_crop(&other, 0, 0).unwrap().rect, px(90, 190, 220, 60));
}

#[test]
fn a_line_or_word_that_does_not_exist_or_has_no_usable_box_gives_no_box() {
    let p = page(vec![text_line("alpha beta", 100.0, 200.0)]);
    assert_eq!(line_crop(&p, 1, 0), Err(Refusal::NoBox), "no such line");
    assert_eq!(line_crop(&p, 0, 2), Err(Refusal::NoBox), "no such word");
    let mut flat = p.clone();
    flat.lines[0].bounds.height = 0.0;
    assert_eq!(line_crop(&flat, 0, 0), Err(Refusal::NoBox));
    let mut nan = p.clone();
    nan.lines[0].bounds.x = f64::NAN;
    assert_eq!(line_crop(&nan, 0, 0), Err(Refusal::NoBox));
    let mut off = p;
    off.lines[0].bounds.x = 5000.0;
    for w in &mut off.lines[0].words {
        w.bounds.x += 4900.0;
    }
    assert!(
        line_crop(&off, 0, 0).is_err(),
        "nothing of it is on the page"
    );
}

// ---- neighbouring lines ----------------------------------------------------------------

#[test]
fn padding_stops_midway_in_the_gap_to_a_neighbouring_line() {
    // 5 px between the lines: each side of the gap gets 2.5 px at most, and
    // the crop edge rounds into the gap, never past the middle of it.
    let p = two_lines(5.0);
    let first = line_crop(&p, 0, 0).unwrap().rect;
    let second = line_crop(&p, 1, 0).unwrap().rect;
    assert_eq!(first, px(90, 90, 160, 52), "first line: 90 .. 142");
    assert_eq!(second, px(90, 143, 160, 52), "second line: 143 .. 195");
    // Neither crop reaches the other line's boxes (100..140 and 145..185).
    assert!(first.y + first.height <= 145);
    assert!(second.y >= 140);
    // A gap wider than twice the margin changes nothing.
    let wide = two_lines(30.0);
    assert_eq!(line_crop(&wide, 0, 0).unwrap().rect, px(90, 90, 160, 60));
    assert_eq!(line_crop(&wide, 1, 0).unwrap().rect, px(90, 160, 160, 60));
}

#[test]
fn lines_that_touch_get_no_padding_on_that_side() {
    let p = two_lines(0.0);
    assert_eq!(line_crop(&p, 0, 0).unwrap().rect, px(90, 90, 160, 50));
    assert_eq!(line_crop(&p, 1, 0).unwrap().rect, px(90, 140, 160, 50));
}

#[test]
fn lines_that_overlap_by_a_sliver_are_cropped_with_no_padding_there_and_more_is_refused() {
    // 40 px text: a sliver is up to 4 px.
    let sliver = two_lines(-3.0);
    assert_eq!(line_crop(&sliver, 0, 0).unwrap().rect, px(90, 90, 160, 50));
    assert_eq!(line_crop(&sliver, 1, 0).unwrap().rect, px(90, 137, 160, 50));
    let deep = two_lines(-6.0);
    assert_eq!(line_crop(&deep, 0, 0), Err(Refusal::Crowded));
    assert_eq!(line_crop(&deep, 1, 0), Err(Refusal::Crowded));
}

#[test]
fn a_line_that_does_not_overlap_the_crop_horizontally_does_not_clip_it() {
    let mut p = two_lines(5.0);
    p.lines[1] = moved(p.lines[1].clone(), 2000.0, 0.0);
    assert_eq!(line_crop(&p, 0, 0).unwrap().rect, px(90, 90, 160, 60));
    // Beside the line, clear of its padding: nothing to clip.
    let mut side = page(vec![
        text_line("aaa bbb", 100.0, 100.0),
        text_line("ccc ddd", 400.0, 100.0),
    ]);
    assert_eq!(line_crop(&side, 0, 0).unwrap().rect, px(90, 90, 160, 60));
    // Poking into the crop from the side: more than a sliver, so refused.
    side.lines[1] = moved(side.lines[1].clone(), -155.0, 0.0);
    assert_eq!(line_crop(&side, 0, 0), Err(Refusal::Crowded));
}

// ---- the scale and the pixel limits ----------------------------------------------------------

#[test]
fn a_line_is_enlarged_until_its_text_is_48_px_high_and_never_past_four_times() {
    // The factor is the smallest whole number that reaches 48 px.
    let cases = [
        (100.0, 1),
        (48.0, 1),
        (47.9, 2),
        (24.0, 2),
        (23.9, 3),
        (16.0, 3),
        (15.9, 4),
        (12.0, 4),
        (1.0, 4),
    ];
    for (height, factor) in cases {
        assert_eq!(scale_for(height, 500, 50), Some(factor), "text {height} px");
    }
    assert_eq!(MAX_SCALE, 4);
    // No usable height: the largest factor.
    for bad in [0.0, -5.0, f64::NAN, f64::INFINITY] {
        assert_eq!(scale_for(bad, 500, 50), Some(4), "{bad}");
    }
}

#[test]
fn a_picture_never_passes_4000_px_on_a_side_band_included() {
    assert_eq!(MAX_SIDE, 4000);
    // 12 px text wants 4x.
    assert_eq!(scale_for(12.0, 1000, 18), Some(4), "4000 px is allowed");
    assert_eq!(scale_for(12.0, 1001, 18), Some(3));
    assert_eq!(scale_for(12.0, 1999, 18), Some(2));
    assert_eq!(scale_for(12.0, 2001, 18), Some(1));
    assert_eq!(scale_for(12.0, 4000, 18), Some(1));
    // The white band under the picture counts against the height.
    let band = MARK_BAND;
    assert_eq!(scale_for(12.0, 18, (4000 - band) / 4), Some(4));
    assert_eq!(scale_for(12.0, 18, (4000 - band) / 4 + 1), Some(3));
    assert_eq!(scale_for(12.0, 18, 4000 - band), Some(1));
    // Too large even at 1x: no picture.
    assert_eq!(scale_for(12.0, 4001, 18), None);
    assert_eq!(scale_for(12.0, 18, 4001 - band), None);
    assert_eq!(scale_for(12.0, 9000, 18), None);
}

#[test]
fn the_enlargement_is_part_of_the_crop() {
    let small = page(vec![with_height(
        text_line("tiny words here", 100.0, 200.0),
        12.0,
    )]);
    assert_eq!(line_crop(&small, 0, 0).unwrap().scale, 4);
    let normal = page(vec![text_line("alpha beta", 100.0, 200.0)]);
    assert_eq!(line_crop(&normal, 0, 0).unwrap().scale, 2);
    let big = page(vec![with_height(
        text_line("alpha beta", 100.0, 200.0),
        60.0,
    )]);
    assert_eq!(line_crop(&big, 0, 0).unwrap().scale, 1);
    // 2900 px of 12 px text wants 4x; only 1x keeps it within 4000 px.
    let long: String = "x".repeat(145);
    let wide = page(vec![with_height(text_line(&long, 40.0, 200.0), 12.0)]);
    let crop = line_crop(&wide, 0, 0).unwrap();
    assert_eq!(crop.scale, 1, "{crop:?}");
    assert!(crop.rect.width * crop.scale <= MAX_SIDE);
    assert!(crop.rect.height * crop.scale + MARK_BAND <= MAX_SIDE);
}

#[test]
fn a_crop_too_large_even_at_1x_is_refused() {
    let long: String = "x".repeat(205);
    let mut wide = page(vec![with_height(text_line(&long, 40.0, 200.0), 12.0)]);
    wide.width = 6000;
    assert_eq!(line_crop(&wide, 0, 0), Err(Refusal::TooLarge));
}
