//! Crop geometry as pure logic: padding, clamping, scale factor and the
//! position of the word on its line.

use super::fixture::{corners, page, text_line};
use crate::imageio::PixelRect;
use crate::tiebreak::geometry::{MAX_SCALE, line_crop, scale_for};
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

#[test]
fn the_crop_is_the_whole_line_grown_by_a_quarter_of_the_median_line_height() {
    // Words: alpha 100..200, beta 220..300, gamma 320..420, delta 440..540 at
    // y 200..240; the median line height is 40, so the margin is 10.
    let p = page(vec![text_line("alpha beta gamma delta", 100.0, 200.0)]);
    let crop = line_crop(&p, 0, 2).expect("a crop");
    assert_eq!(crop.rect, px(90, 190, 460, 60));
    // The same line for every word of it.
    for word in 0..4 {
        assert_eq!(line_crop(&p, 0, word).unwrap().rect, crop.rect);
    }
}

#[test]
fn the_position_counts_from_the_left_out_of_the_words_on_the_line() {
    let p = page(vec![text_line("alpha beta gamma delta", 100.0, 200.0)]);
    let at = |word| {
        let c = line_crop(&p, 0, word).unwrap();
        (c.position, c.count)
    };
    assert_eq!(at(0), (1, 4));
    assert_eq!(at(2), (3, 4));
    assert_eq!(at(3), (4, 4));
    let one = page(vec![text_line("solo", 100.0, 200.0)]);
    let c = line_crop(&one, 0, 0).unwrap();
    assert_eq!((c.position, c.count), (1, 1));
}

#[test]
fn the_position_follows_the_boxes_not_the_order_vision_listed_the_words() {
    let mut line = text_line("aaa bbb ccc", 100.0, 200.0);
    line.words.reverse();
    let p = page(vec![line]);
    // Listed first, printed last.
    assert_eq!(line_crop(&p, 0, 0).unwrap().position, 3);
    assert_eq!(line_crop(&p, 0, 2).unwrap().position, 1);
}

#[test]
fn the_crop_is_clamped_to_the_page() {
    // Top left: 4 - 10 and 3 - 10 are off the page.
    let p = page(vec![text_line("ab cd", 4.0, 3.0)]);
    assert_eq!(line_crop(&p, 0, 0).unwrap().rect, px(0, 0, 114, 53));
    // Bottom right: the line runs 2800..3020 and 2970..3010.
    let q = page(vec![text_line("abcdefg hij", 2800.0, 2970.0)]);
    assert_eq!(line_crop(&q, 0, 1).unwrap().rect, px(2790, 2960, 210, 40));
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

#[test]
fn a_box_that_is_not_usable_gives_no_crop() {
    let p = page(vec![text_line("alpha beta", 100.0, 200.0)]);
    assert!(line_crop(&p, 1, 0).is_none(), "no such line");
    assert!(line_crop(&p, 0, 2).is_none(), "no such word");
    let mut nan = p.clone();
    nan.lines[0].words[1].bounds.x = f64::NAN;
    assert!(line_crop(&nan, 0, 1).is_none());
    let mut flat = p.clone();
    flat.lines[0].bounds.height = 0.0;
    assert!(line_crop(&flat, 0, 0).is_none());
    let mut off = p;
    off.lines[0].bounds.x = 5000.0;
    for w in &mut off.lines[0].words {
        w.bounds.x += 4900.0;
    }
    assert!(
        line_crop(&off, 0, 0).is_none(),
        "nothing of it is on the page"
    );
}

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
        assert_eq!(scale_for(height, 500, 50), factor, "text {height} px");
    }
    assert_eq!(MAX_SCALE, 4);
    // No usable height: the largest factor.
    for bad in [0.0, -5.0, f64::NAN, f64::INFINITY] {
        let got = scale_for(bad, 500, 50);
        assert!((1..=4).contains(&got), "{bad}: {got}");
    }
    assert_eq!(scale_for(0.0, 500, 50), 4);
}

#[test]
fn a_picture_never_passes_8000_px_on_a_side() {
    // 12 px text wants 4x, but 2906 x 4 is 11 624 px.
    assert_eq!(scale_for(12.0, 2906, 18), 2);
    assert_eq!(scale_for(12.0, 1999, 18), 4);
    assert_eq!(scale_for(12.0, 2001, 18), 3);
    assert_eq!(scale_for(12.0, 18, 4000), 2);
    // Already past the limit at 1x: still 1, never 0.
    assert_eq!(scale_for(12.0, 9000, 18), 1);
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
    let long: String = "x".repeat(145);
    let wide = page(vec![with_height(text_line(&long, 40.0, 200.0), 12.0)]);
    let crop = line_crop(&wide, 0, 0).unwrap();
    assert_eq!(crop.scale, 2, "{crop:?}");
    assert!(crop.rect.width * crop.scale <= 8000);
}
