//! Crop rectangles as pure logic: padding, rounding, clamping, empty blocks.

use super::*;
use crate::layout::{self, Rect};
use crate::vision::{self, Point};

fn px(x: u32, y: u32, width: u32, height: u32) -> PixelRect {
    PixelRect {
        x,
        y,
        width,
        height,
    }
}

fn word(text: &str, r: vision::Rect) -> vision::Word {
    vision::Word {
        text: text.to_owned(),
        bounds: r,
        corners: [Point { x: r.x, y: r.y }; 4],
    }
}

/// A Vision line with one word per entry of `words`, all in one box.
fn line(x: f64, y: f64, width: f64, height: f64, words: &[&str]) -> vision::Line {
    let bounds = vision::Rect {
        x,
        y,
        width,
        height,
    };
    vision::Line {
        text: words.join(" "),
        candidates: vec![words.join(" ")],
        bounds,
        corners: [Point { x, y }; 4],
        words: words.iter().map(|w| word(w, bounds)).collect(),
    }
}

fn page(width: u32, height: u32, lines: Vec<vision::Line>) -> vision::Page {
    vision::Page {
        width,
        height,
        lines,
    }
}

// ---- padded_rect -----------------------------------------------------------

#[test]
fn a_box_is_grown_by_the_margin_on_every_side() {
    let rect = padded_rect(Rect::new(100.0, 200.0, 300.0, 50.0), 10.0, 1000, 1000);
    assert_eq!(rect, Some(px(90, 190, 320, 70)));
}

#[test]
fn fractional_edges_round_outwards_so_no_text_is_cut() {
    // left 100.4 - 10 = 90.4 -> 90; top 200.6 - 10 = 190.6 -> 190;
    // right 100.4 + 299.2 + 10 = 409.6 -> 410; bottom 200.6 + 49.9 + 10 = 260.5 -> 261.
    let rect = padded_rect(Rect::new(100.4, 200.6, 299.2, 49.9), 10.0, 1000, 1000);
    assert_eq!(rect, Some(px(90, 190, 320, 71)));
}

#[test]
fn a_zero_margin_gives_the_box_itself() {
    let rect = padded_rect(Rect::new(100.0, 200.0, 300.0, 50.0), 0.0, 1000, 1000);
    assert_eq!(rect, Some(px(100, 200, 300, 50)));
}

#[test]
fn the_rectangle_is_clamped_to_the_page_on_all_four_sides() {
    // Top-left corner: the margin would reach before the origin.
    assert_eq!(
        padded_rect(Rect::new(2.0, 3.0, 50.0, 20.0), 10.0, 1000, 1000),
        Some(px(0, 0, 62, 33))
    );
    // Bottom-right corner: the margin would reach past the page.
    assert_eq!(
        padded_rect(Rect::new(950.0, 980.0, 40.0, 15.0), 10.0, 1000, 1000),
        Some(px(940, 970, 60, 30))
    );
    // A box that sticks out of the page (Vision may place a box a little
    // outside the image) is cut at the page edge.
    assert_eq!(
        padded_rect(Rect::new(-5.0, -5.0, 2000.0, 2000.0), 0.0, 300, 200),
        Some(px(0, 0, 300, 200))
    );
}

#[test]
fn a_box_with_no_area_inside_the_page_gives_no_rectangle() {
    // Wholly outside, even with the margin.
    assert_eq!(
        padded_rect(Rect::new(2000.0, 10.0, 50.0, 20.0), 10.0, 1000, 1000),
        None
    );
    assert_eq!(
        padded_rect(Rect::new(10.0, -500.0, 50.0, 20.0), 10.0, 1000, 1000),
        None
    );
    // A page with no area.
    assert_eq!(
        padded_rect(Rect::new(0.0, 0.0, 5.0, 5.0), 1.0, 0, 100),
        None
    );
}

#[test]
fn a_box_that_is_not_finite_gives_no_rectangle() {
    for bounds in [
        Rect::new(f64::NAN, 0.0, 10.0, 10.0),
        Rect::new(0.0, f64::INFINITY, 10.0, 10.0),
        Rect::new(0.0, 0.0, f64::NEG_INFINITY, 10.0),
        Rect::new(0.0, 0.0, 10.0, f64::NAN),
    ] {
        assert_eq!(padded_rect(bounds, 5.0, 1000, 1000), None, "{bounds:?}");
    }
    assert_eq!(
        padded_rect(Rect::new(0.0, 0.0, 10.0, 10.0), f64::NAN, 1000, 1000),
        None
    );
}

#[test]
fn a_box_with_negative_size_is_normalised_like_the_layout_does() {
    assert_eq!(
        padded_rect(Rect::new(400.0, 250.0, -300.0, -50.0), 0.0, 1000, 1000),
        Some(px(100, 200, 300, 50))
    );
}

// ---- median line height ----------------------------------------------------

#[test]
fn the_median_line_height_is_taken_over_positive_finite_heights() {
    let lines = vec![
        line(0.0, 0.0, 10.0, 30.0, &["a"]),
        line(0.0, 50.0, 10.0, 50.0, &["b"]),
        line(0.0, 100.0, 10.0, 40.0, &["c"]),
        line(0.0, 150.0, 10.0, 0.0, &["zero"]),
        line(0.0, 200.0, 10.0, f64::NAN, &["nan"]),
    ];
    assert!((median_line_height(&page(1000, 1000, lines)) - 40.0).abs() < 1e-9);
    // An even count takes the midpoint of the middle two.
    let even = vec![
        line(0.0, 0.0, 10.0, 30.0, &["a"]),
        line(0.0, 50.0, 10.0, 50.0, &["b"]),
    ];
    assert!((median_line_height(&page(1000, 1000, even)) - 40.0).abs() < 1e-9);
}

#[test]
fn with_no_usable_height_the_median_falls_back_to_a_fiftieth_of_the_page() {
    assert!((median_line_height(&page(1000, 500, Vec::new())) - 10.0).abs() < 1e-9);
    assert!((median_line_height(&page(1000, 0, Vec::new())) - 1.0).abs() < 1e-9);
}

// ---- block_rects -----------------------------------------------------------

fn blocks_of(page: &vision::Page) -> Layout {
    layout::group_page(page, &layout::Options::default())
}

/// The block that holds line `i`.
fn block_of(layout: &Layout, i: usize) -> usize {
    layout
        .blocks
        .iter()
        .position(|b| b.lines.contains(&i))
        .unwrap()
}

#[test]
fn each_block_gets_its_bounds_padded_by_half_the_median_line_height() {
    // Lines 40 px high, so the margin is 20 px.
    let p = page(
        3000,
        3000,
        vec![
            line(100.0, 100.0, 400.0, 40.0, &["left", "one"]),
            line(100.0, 150.0, 300.0, 40.0, &["left", "two"]),
            line(1500.0, 100.0, 500.0, 40.0, &["right", "one"]),
        ],
    );
    let layout = blocks_of(&p);
    assert_eq!(layout.blocks.len(), 2);
    let rects = block_rects(&p, &layout, DEFAULT_MARGIN_FACTOR);
    assert_eq!(rects.len(), 2);
    assert_eq!(rects[block_of(&layout, 0)], Some(px(80, 80, 440, 130)));
    assert_eq!(rects[block_of(&layout, 2)], Some(px(1480, 80, 540, 80)));
}

#[test]
fn the_margin_factor_scales_the_padding() {
    let p = page(
        3000,
        3000,
        vec![line(100.0, 100.0, 400.0, 40.0, &["only", "line"])],
    );
    let layout = blocks_of(&p);
    assert_eq!(
        block_rects(&p, &layout, 0.0),
        vec![Some(px(100, 100, 400, 40))]
    );
    assert_eq!(
        block_rects(&p, &layout, 1.0),
        vec![Some(px(60, 60, 480, 120))]
    );
}

#[test]
fn a_block_at_the_page_edge_is_clamped() {
    let p = page(
        600,
        300,
        vec![line(5.0, 10.0, 590.0, 40.0, &["wide", "line"])],
    );
    let layout = blocks_of(&p);
    assert_eq!(
        block_rects(&p, &layout, DEFAULT_MARGIN_FACTOR),
        vec![Some(px(0, 0, 600, 70))]
    );
}

#[test]
fn a_block_with_no_words_gets_no_rectangle() {
    let p = page(
        3000,
        3000,
        vec![
            line(100.0, 100.0, 400.0, 40.0, &["has", "words"]),
            line(100.0, 1000.0, 400.0, 40.0, &[]),
            line(100.0, 2000.0, 400.0, 40.0, &["more"]),
        ],
    );
    let layout = blocks_of(&p);
    assert_eq!(layout.blocks.len(), 3);
    let rects = block_rects(&p, &layout, DEFAULT_MARGIN_FACTOR);
    assert!(rects[block_of(&layout, 0)].is_some());
    assert_eq!(rects[block_of(&layout, 1)], None);
    assert!(rects[block_of(&layout, 2)].is_some());
}

#[test]
fn a_page_with_no_lines_has_no_rectangles() {
    let p = page(3000, 3000, Vec::new());
    assert_eq!(
        block_rects(&p, &blocks_of(&p), DEFAULT_MARGIN_FACTOR),
        Vec::new()
    );
}

/// A cutter that only knows the plain `cut`: it returns the rectangle's width
/// as one byte per rectangle, except that it returns too few results when
/// `short` is set.
struct PlainCutter {
    short: bool,
}

impl Cutter for PlainCutter {
    fn cut(&self, _image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        let mut out: Vec<Result<Vec<u8>, String>> = rects
            .iter()
            .map(|r| Ok(vec![u8::try_from(r.width).unwrap_or(u8::MAX)]))
            .collect();
        if self.short {
            out.pop();
        }
        out
    }
}

#[test]
fn the_default_scaled_cut_delegates_unscaled_jobs_to_cut() {
    let jobs = [
        ScaledRect {
            rect: px(0, 0, 7, 3),
            scale: 1,
            mark: None,
        },
        ScaledRect {
            rect: px(1, 1, 9, 3),
            scale: 1,
            mark: None,
        },
    ];
    let cuts = PlainCutter { short: false }.cut_scaled(b"x", &jobs);
    assert_eq!(cuts, [Ok(vec![7]), Ok(vec![9])]);
}

#[test]
fn the_default_scaled_cut_refuses_an_enlargement_per_job_only() {
    let jobs = [
        ScaledRect {
            rect: px(0, 0, 7, 3),
            scale: 1,
            mark: None,
        },
        ScaledRect {
            rect: px(0, 0, 8, 3),
            scale: 3,
            mark: None,
        },
    ];
    let cuts = PlainCutter { short: false }.cut_scaled(b"x", &jobs);
    assert_eq!(cuts[0], Ok(vec![7]));
    assert!(
        cuts[1].as_ref().is_err_and(|e| e.contains("enlarge")),
        "{cuts:?}"
    );
}

#[test]
fn the_default_scaled_cut_refuses_a_marked_job_per_job_only() {
    let jobs = [
        ScaledRect {
            rect: px(0, 0, 7, 3),
            scale: 1,
            mark: None,
        },
        ScaledRect {
            rect: px(0, 0, 8, 3),
            scale: 1,
            mark: Some(Mark { x: 2, width: 3 }),
        },
    ];
    let cuts = PlainCutter { short: false }.cut_scaled(b"x", &jobs);
    assert_eq!(cuts[0], Ok(vec![7]));
    assert!(
        cuts[1].as_ref().is_err_and(|e| e.contains("mark")),
        "{cuts:?}"
    );
}

#[test]
fn the_default_scaled_cut_always_returns_one_result_per_job() {
    let jobs = [
        ScaledRect {
            rect: px(0, 0, 7, 3),
            scale: 1,
            mark: None,
        },
        ScaledRect {
            rect: px(0, 0, 8, 3),
            scale: 1,
            mark: None,
        },
    ];
    let cuts = PlainCutter { short: true }.cut_scaled(b"x", &jobs);
    assert_eq!(cuts.len(), 2);
    assert_eq!(cuts[0], Ok(vec![7]));
    assert!(cuts[1].is_err());
    assert_eq!(
        PlainCutter { short: false }.cut_scaled(b"x", &[]),
        Vec::new()
    );
}

#[test]
fn a_cutter_that_cannot_paint_cuts_the_plain_crops_for_masked_jobs() {
    let mask = [Run { y: 1, x0: 0, x1: 5 }];
    let jobs = [
        MaskedRect::whole(px(0, 0, 7, 3), &mask),
        MaskedRect {
            rect: px(1, 1, 9, 3),
            frame: px(0, 0, 20, 20),
            mask: &[],
        },
    ];
    let cuts = PlainCutter { short: false }.cut_masked(b"x", &jobs);
    assert_eq!(cuts, [Ok(vec![7]), Ok(vec![9])]);
    assert_eq!(
        PlainCutter { short: false }.cut_masked(b"x", &[]),
        Vec::new()
    );
}

#[test]
fn an_unplaceable_line_gets_no_rectangle_and_costs_nothing_else() {
    let p = page(
        3000,
        3000,
        vec![
            line(100.0, 100.0, 400.0, 40.0, &["fine"]),
            line(f64::NAN, 100.0, 400.0, 40.0, &["lost"]),
        ],
    );
    let layout = blocks_of(&p);
    let rects = block_rects(&p, &layout, DEFAULT_MARGIN_FACTOR);
    assert_eq!(rects.len(), layout.blocks.len());
    assert!(rects[block_of(&layout, 0)].is_some());
    assert_eq!(rects[block_of(&layout, 1)], None);
}
