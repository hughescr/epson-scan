//! Neighbour masks as pure logic: which runs of a crop are other blocks'
//! lines, never the block's own, and how they are painted.

use super::*;
use crate::layout::{Block, Rect};
use crate::vision::Rect as VRect;

fn px(x: u32, y: u32, width: u32, height: u32) -> PixelRect {
    PixelRect {
        x,
        y,
        width,
        height,
    }
}

fn point(x: f64, y: f64) -> Point {
    Point { x, y }
}

/// A line whose corners are its box.
fn upright(x: f64, y: f64, width: f64, height: f64) -> vision::Line {
    tilted([
        point(x, y),
        point(x + width, y),
        point(x + width, y + height),
        point(x, y + height),
    ])
}

/// A line with the given corners (top-left, top-right, bottom-right,
/// bottom-left of the text) and the box around them.
fn tilted(corners: [Point; 4]) -> vision::Line {
    let xs = corners.map(|p| p.x);
    let ys = corners.map(|p| p.y);
    let (x0, x1) = (
        xs.iter().copied().fold(f64::INFINITY, f64::min),
        xs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );
    let (y0, y1) = (
        ys.iter().copied().fold(f64::INFINITY, f64::min),
        ys.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );
    vision::Line {
        text: "x".to_owned(),
        candidates: vec!["x".to_owned()],
        bounds: VRect {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        },
        corners,
        words: Vec::new(),
    }
}

fn page(lines: Vec<vision::Line>) -> vision::Page {
    vision::Page {
        width: 2000,
        height: 2000,
        lines,
    }
}

/// A layout with one block per entry of `blocks` (the indices of its lines).
fn layout_of(blocks: &[&[usize]]) -> Layout {
    let mut layout = Layout::default();
    for lines in blocks {
        let start = layout.order.len();
        layout.order.extend(lines.iter().copied());
        layout.blocks.push(Block {
            lines: lines.to_vec(),
            bounds: Rect::new(0.0, 0.0, 0.0, 0.0),
            range: start..layout.order.len(),
        });
    }
    layout
}

fn covers(mask: &[Run], x: u32, y: u32) -> bool {
    mask.iter().any(|r| r.y == y && r.x0 <= x && x < r.x1)
}

fn row_of(mask: &[Run], y: u32) -> Vec<(u32, u32)> {
    mask.iter()
        .filter(|r| r.y == y)
        .map(|r| (r.x0, r.x1))
        .collect()
}

// ---- runs ------------------------------------------------------------------

#[test]
fn runs_of_a_row_that_touch_or_overlap_are_joined() {
    let runs = vec![
        Run {
            y: 3,
            x0: 10,
            x1: 20,
        },
        Run {
            y: 3,
            x0: 20,
            x1: 25,
        },
        Run {
            y: 3,
            x0: 40,
            x1: 50,
        },
        Run { y: 2, x0: 5, x1: 9 },
        Run {
            y: 3,
            x0: 45,
            x1: 60,
        },
    ];
    assert_eq!(
        merged(runs),
        [
            Run { y: 2, x0: 5, x1: 9 },
            Run {
                y: 3,
                x0: 10,
                x1: 25
            },
            Run {
                y: 3,
                x0: 40,
                x1: 60
            },
        ]
    );
}

#[test]
fn taking_runs_away_splits_trims_and_drops_but_only_in_the_same_row() {
    let from = vec![
        Run {
            y: 1,
            x0: 0,
            x1: 100,
        },
        Run {
            y: 2,
            x0: 0,
            x1: 100,
        },
        Run {
            y: 3,
            x0: 0,
            x1: 10,
        },
        Run {
            y: 3,
            x0: 20,
            x1: 100,
        },
    ];
    let taken = vec![
        Run {
            y: 1,
            x0: 30,
            x1: 40,
        },
        Run {
            y: 1,
            x0: 60,
            x1: 70,
        },
        Run {
            y: 3,
            x0: 5,
            x1: 30,
        },
        Run {
            y: 4,
            x0: 0,
            x1: 100,
        },
    ];
    assert_eq!(
        minus(&from, &taken),
        [
            Run {
                y: 1,
                x0: 0,
                x1: 30
            },
            Run {
                y: 1,
                x0: 40,
                x1: 60
            },
            Run {
                y: 1,
                x0: 70,
                x1: 100
            },
            Run {
                y: 2,
                x0: 0,
                x1: 100
            },
            Run { y: 3, x0: 0, x1: 5 },
            Run {
                y: 3,
                x0: 30,
                x1: 100
            },
        ]
    );
}

// ---- masks -----------------------------------------------------------------

/// Block 0: a line at x 100..400, rows 100..120. Block 1: a line right
/// below it, rows 140..160, so block 0's crop (margin 30 px) takes in most
/// of it.
fn stacked() -> (vision::Page, Layout, Vec<Option<PixelRect>>) {
    let page = page(vec![
        upright(100.0, 100.0, 300.0, 20.0),
        upright(100.0, 140.0, 300.0, 20.0),
    ]);
    let layout = layout_of(&[&[0], &[1]]);
    let rects = vec![Some(px(70, 70, 360, 80)), Some(px(70, 110, 360, 80))];
    (page, layout, rects)
}

#[test]
fn a_neighbour_line_inside_the_crop_is_masked_and_the_blocks_own_line_is_not() {
    let (page, layout, rects) = stacked();
    let masks = block_masks(&page, &layout, &rects);
    // Block 0's crop is rows 70..150; block 1's line is rows 140..160 grown
    // by 4: its rows 136..150 are in the crop.
    assert!(
        covers(&masks[0], 96, 145),
        "the line's left edge less the halo"
    );
    assert!(covers(&masks[0], 403, 145));
    assert!(!covers(&masks[0], 95, 145));
    assert!(!covers(&masks[0], 404, 145));
    for y in 100..120 {
        assert!(
            row_of(&masks[0], y).is_empty(),
            "row {y} is the block's own line"
        );
    }
    // The other way round: block 0's rows 96..120 are in block 1's crop.
    assert!(covers(&masks[1], 250, 115));
    assert!(row_of(&masks[1], 140).is_empty());
}

#[test]
fn the_blocks_own_ink_within_the_halo_of_its_line_is_kept() {
    // A descender or an ascender outside Vision's tight box: the block's
    // own line grown by OWN_HALO (0.15 x 20 = 3 px) is never masked, even
    // where the neighbour's line, grown by 4 px, reaches over it (the boxes
    // are 4 px apart).
    let page = page(vec![
        upright(100.0, 100.0, 300.0, 20.0),
        upright(100.0, 124.0, 300.0, 20.0),
    ]);
    let layout = layout_of(&[&[0], &[1]]);
    let rects = vec![Some(px(70, 70, 360, 60)), Some(px(70, 94, 360, 60))];
    let masks = block_masks(&page, &layout, &rects);
    // Block 0's own zone is rows 97..123 (box 100..120 plus 3 each side);
    // the neighbour's zone, rows 120..148, starts inside it. The own zone's
    // columns are 97..403.
    for y in 97..123 {
        for x in 97..403 {
            assert!(!covers(&masks[0], x, y), "own pixel ({x}, {y}) was masked");
        }
    }
    // The gap between the boxes (rows 120..124) is within the own line's
    // reach (CONTEST_HALO, 6 px): either line's ink may be there, so it is
    // not painted. The neighbour's own box from row 124 is.
    for y in 120..124 {
        assert!(!covers(&masks[0], 200, y), "contested row {y}");
    }
    assert_eq!(row_of(&masks[0], 124), [(100, 400)], "inside its box only");
    assert_eq!(row_of(&masks[0], 127), [(96, 404)], "past the reach");
    // And the neighbour's own zone is kept in its crop: rows 121..147.
    for y in 121..147 {
        for x in 97..403 {
            assert!(!covers(&masks[1], x, y), "own pixel ({x}, {y}) was masked");
        }
    }
    assert!(covers(&masks[1], 200, 110));
    assert!(covers(&masks[1], 200, 119));
    assert!(!covers(&masks[1], 200, 120), "contested");
}

#[test]
fn own_ink_at_the_side_of_a_line_is_kept_within_the_halo() {
    // The neighbour's line runs on past the left of the block's own line
    // (its box starts at x 60, the own line's at 100): the neighbour is
    // masked left of the own line's grown box (x 97), not inside it.
    let page = page(vec![
        upright(100.0, 100.0, 300.0, 20.0),
        upright(60.0, 110.0, 400.0, 20.0),
    ]);
    let layout = layout_of(&[&[0], &[1]]);
    let rects = vec![Some(px(40, 70, 440, 80)), Some(px(40, 80, 440, 80))];
    let masks = block_masks(&page, &layout, &rects);
    assert_eq!(
        row_of(&masks[0], 112),
        [(56, 97), (403, 464)],
        "the neighbour's grown row, less the own line's grown row"
    );
}

#[test]
fn a_block_with_no_neighbour_in_its_rectangle_has_an_empty_mask() {
    let page = page(vec![
        upright(100.0, 100.0, 300.0, 20.0),
        upright(100.0, 900.0, 300.0, 20.0),
    ]);
    let layout = layout_of(&[&[0], &[1]]);
    let rects = vec![Some(px(70, 70, 360, 80)), Some(px(70, 870, 360, 80))];
    let masks = block_masks(&page, &layout, &rects);
    assert_eq!(masks, [Vec::new(), Vec::new()]);
    assert!(!touches(&masks[0], rects[0].unwrap()));
}

#[test]
fn a_block_without_a_rectangle_has_no_mask_and_is_still_a_neighbour() {
    let (page, layout, mut rects) = stacked();
    rects[1] = None;
    let masks = block_masks(&page, &layout, &rects);
    assert!(masks[1].is_empty());
    assert!(covers(&masks[0], 200, 145));
}

#[test]
fn overlapping_rectangles_each_blank_only_the_other_blocks_lines() {
    // Two columns whose rectangles overlap in x 300..350: the left block is
    // rows 100..300 at x 100..340, the right 280..520 on the same rows.
    let mut lines = Vec::new();
    for row in 0..4 {
        let y = 100.0 + 50.0 * f64::from(row);
        lines.push(upright(100.0, y, 240.0, 20.0));
    }
    for row in 0..4 {
        let y = 100.0 + 50.0 * f64::from(row);
        lines.push(upright(380.0, y, 140.0, 20.0));
    }
    let page = page(lines);
    let layout = layout_of(&[&[0, 1, 2, 3], &[4, 5, 6, 7]]);
    let rects = vec![Some(px(70, 70, 300, 180)), Some(px(350, 70, 200, 180))];
    let masks = block_masks(&page, &layout, &rects);
    // Left crop x 70..370: the right column starts at 380 less the halo (4),
    // so x 376..370 is outside: nothing to blank.
    assert!(masks[0].is_empty());
    // Move the right crop over the left column: x 300..550 holds x 300..344
    // of the left lines (box right edge 340 plus the halo).
    let rects = vec![Some(px(70, 70, 300, 180)), Some(px(300, 70, 250, 180))];
    let masks = block_masks(&page, &layout, &rects);
    assert_eq!(row_of(&masks[1], 110), [(300, 344)]);
    assert!(row_of(&masks[1], 135).is_empty(), "between two lines");
    assert!(masks[1].iter().all(|r| r.x0 >= 300 && r.x1 <= 550));
    assert!(masks[0].is_empty());
    // Every row of the right column's own lines, and a halo around them, is
    // clear of the mask.
    for y in 96..124 {
        assert!(!covers(&masks[1], 400, y));
    }
}

#[test]
fn a_skewed_line_is_masked_where_its_text_is_not_where_its_box_is() {
    // A neighbour line tilted down to the right: top edge 0.05 x slope, 20 px
    // tall. Its axis-aligned box spans x 100..1100, y 100..170, but at row
    // 160 the text is only in the right part of it (its lower edge is at
    // y 120 + 0.05 (x - 100)).
    let slanted = tilted([
        point(100.0, 100.0),
        point(1100.0, 150.0),
        point(1100.0, 170.0),
        point(100.0, 120.0),
    ]);
    let page = page(vec![upright(100.0, 400.0, 1000.0, 20.0), slanted]);
    let layout = layout_of(&[&[0], &[1]]);
    let rects = vec![Some(px(50, 90, 1100, 360)), None];
    let masks = block_masks(&page, &layout, &rects);
    let at_160 = row_of(&masks[0], 160);
    assert_eq!(at_160.len(), 1);
    let (x0, x1) = at_160[0];
    // The lower edge, 120 + 0.05 (x - 100), reaches row 160 at x 900; grown
    // by 4 px it does so about 80 px sooner. The box would start at 96.
    assert!((820..=840).contains(&x0), "span starts at {x0}");
    assert!(x1 >= 1100);
    // At row 110 the text is only at the left.
    let at_110 = row_of(&masks[0], 110);
    assert_eq!(at_110.len(), 1);
    assert!(at_110[0].0 <= 100 && at_110[0].1 < 400, "{:?}", at_110[0]);
}

#[test]
fn a_skewed_block_keeps_its_own_tilted_lines_clear_of_the_mask() {
    // Two tilted lines one above the other: boxes overlap (each box is 70
    // rows tall for a 20 px line), the quadrilaterals do not.
    let corners = |y: f64| {
        [
            point(100.0, y),
            point(1100.0, y + 50.0),
            point(1100.0, y + 70.0),
            point(100.0, y + 20.0),
        ]
    };
    let page = page(vec![tilted(corners(100.0)), tilted(corners(160.0))]);
    let layout = layout_of(&[&[0], &[1]]);
    let rects = vec![Some(px(50, 90, 1100, 200)), Some(px(50, 90, 1100, 260))];
    let masks = block_masks(&page, &layout, &rects);
    // At x 200 line 0's text is rows 105..125 (its grown zone 101..129);
    // line 1's is rows 165..185.
    for y in 101..129 {
        assert!(!covers(&masks[0], 200, y), "own text of block 0 at row {y}");
    }
    assert!(
        covers(&masks[0], 200, 170),
        "the neighbour's text is blanked"
    );
    for y in 161..189 {
        assert!(!covers(&masks[1], 200, y), "own text of block 1 at row {y}");
    }
    assert!(covers(&masks[1], 200, 110));
    // Inside the neighbour's box but outside its text, nothing is blanked:
    // at x 200 the neighbour's text ends at row 189, its box at row 230.
    assert!(!covers(&masks[0], 200, 205));
    assert!(!covers(&masks[0], 200, 150));
}

#[test]
fn quarter_turned_lines_are_masked_across_their_text_height() {
    // Text running up the page (a rotated scan or a spine label): each
    // line's corners start at its bottom-left, so its height is along x.
    // Two lines, x 100..120 (own) and 126..146 (neighbour), rows 100..400.
    let up = |x: f64| {
        tilted([
            point(x, 400.0),
            point(x, 100.0),
            point(x + 20.0, 100.0),
            point(x + 20.0, 400.0),
        ])
    };
    let page = page(vec![up(100.0), up(126.0)]);
    let layout = layout_of(&[&[0], &[1]]);
    let rects = vec![Some(px(80, 80, 80, 340)), None];
    let mask = &block_masks(&page, &layout, &rects)[0];
    // The neighbour's own quadrilateral, x 126..146, is painted, grown by
    // 4 px to x 150 and to rows 96..404; its halo on the own side (x
    // 122..126) is within the own line's reach (6 px) and is not.
    for y in 96..404 {
        assert_eq!(row_of(mask, y), [(126, 150)], "row {y}");
    }
    assert_eq!(mask.len(), 404 - 96);
}

#[test]
fn a_tiny_block_is_clipped_to_its_one_pixel_rectangle() {
    // A one pixel line (its grown zone is the pixel's row and columns
    // 99..102) with a neighbour on its right, in a 6 x 6 crop.
    let page = page(vec![
        upright(100.0, 100.0, 1.0, 1.0),
        upright(103.0, 96.0, 30.0, 10.0),
    ]);
    let layout = layout_of(&[&[0], &[1]]);
    let rects = vec![Some(px(98, 98, 6, 6)), Some(px(100, 90, 40, 20))];
    let masks = block_masks(&page, &layout, &rects);
    assert_eq!(row_of(&masks[0], 98), [(101, 104)]);
    assert_eq!(row_of(&masks[0], 100), [(102, 104)], "less the own pixel");
    assert!(masks[0].iter().all(|r| (98..104).contains(&r.y)));
    assert!(masks[0].iter().all(|r| r.x0 >= 98 && r.x1 <= 104));
    // The other way round, the one pixel line (grown) is in the big crop.
    assert_eq!(row_of(&masks[1], 100), [(100, 101)]);
}

#[test]
fn a_neighbour_with_unusable_corners_is_not_painted() {
    let unusable: [[Point; 4]; 4] = [
        // One point.
        [point(100.0, 140.0); 4],
        // Four distinct points on one line.
        [
            point(100.0, 150.0),
            point(200.0, 150.0),
            point(300.0, 150.0),
            point(400.0, 150.0),
        ],
        // Edges that cross (a bow tie).
        [
            point(100.0, 140.0),
            point(400.0, 160.0),
            point(400.0, 140.0),
            point(100.0, 160.0),
        ],
        // Not finite.
        [point(f64::NAN, 140.0); 4],
    ];
    for corners in unusable {
        let mut odd = upright(100.0, 140.0, 300.0, 20.0);
        odd.corners = corners;
        let page = page(vec![upright(100.0, 100.0, 300.0, 20.0), odd]);
        let layout = layout_of(&[&[0], &[1]]);
        let rects = vec![Some(px(70, 70, 360, 80)), Some(px(70, 110, 360, 80))];
        let masks = block_masks(&page, &layout, &rects);
        assert!(masks[0].is_empty(), "{corners:?} painted");
        // In its own block it is protected by its box (rows 137..163 with
        // the halo): the other line's grown rows 96..124 are painted, and
        // nothing from row 137.
        assert!(covers(&masks[1], 200, 115), "{corners:?}");
        assert!(masks[1].iter().all(|r| r.y < 137), "{corners:?}");
    }
}

#[test]
fn an_own_line_with_unusable_corners_is_protected_by_its_box_and_its_corners_box() {
    // Collinear corners along the line's top edge pass the edge-length
    // checks; the line is protected by its box (and the corners' box) grown
    // by OWN_HALO, so the neighbour that runs into it is not painted there.
    let mut own = upright(100.0, 100.0, 300.0, 20.0);
    own.corners = [
        point(100.0, 100.0),
        point(200.0, 100.0),
        point(300.0, 100.0),
        point(420.0, 100.0),
    ];
    let neighbour = upright(380.0, 110.0, 200.0, 20.0);
    let page = page(vec![own, neighbour]);
    let layout = layout_of(&[&[0], &[1]]);
    let rects = vec![Some(px(70, 70, 600, 80)), None];
    let masks = block_masks(&page, &layout, &rects);
    // The box with the corners' box is x 100..420, rows 100..120; grown by
    // 3 px: x 97..423, rows 97..123.
    assert_eq!(row_of(&masks[0], 115), [(423, 584)]);
    // Past the own zone, the neighbour's halo left of its box is still
    // within the own line's reach (6 px) on row 125, not on row 127.
    assert_eq!(row_of(&masks[0], 125), [(380, 584)]);
    assert_eq!(row_of(&masks[0], 127), [(376, 584)]);
}

#[test]
fn a_block_with_an_own_line_that_cannot_be_placed_is_not_masked() {
    let mut nowhere = upright(100.0, 140.0, 300.0, 20.0);
    nowhere.corners = [point(f64::NAN, 0.0); 4];
    nowhere.bounds.width = f64::NAN;
    let page = page(vec![upright(100.0, 100.0, 300.0, 20.0), nowhere]);
    let layout = layout_of(&[&[0], &[1]]);
    let rects = vec![Some(px(70, 70, 360, 80)), Some(px(70, 110, 360, 80))];
    let masks = block_masks(&page, &layout, &rects);
    assert!(masks[0].is_empty(), "the neighbour cannot be placed");
    assert!(masks[1].is_empty(), "its own line could be anywhere");
}

/// `line` with one word per entry of `words` (its corners; the box around
/// them).
fn with_words(mut line: vision::Line, words: &[[Point; 4]]) -> vision::Line {
    line.words = words
        .iter()
        .map(|&corners| {
            let w = tilted(corners);
            vision::Word {
                text: "x".to_owned(),
                bounds: w.bounds,
                corners,
            }
        })
        .collect();
    line
}

fn rect_corners(x0: f64, y0: f64, x1: f64, y1: f64) -> [Point; 4] {
    [point(x0, y0), point(x1, y0), point(x1, y1), point(x0, y1)]
}

/// The review's page: a wide line A (x 20..100, rows 20..30) and two
/// fragments below it (rows 33..43), B at x 20..45 and C at x 75..97. `a_word`
/// is the corners of A's one word.
fn wide_line_and_fragments(a_word: [Point; 4]) -> vision::Page {
    let a = with_words(upright(20.0, 20.0, 80.0, 10.0), &[a_word]);
    let b = with_words(
        upright(20.0, 33.0, 25.0, 10.0),
        &[rect_corners(20.0, 33.0, 45.0, 43.0)],
    );
    let c = with_words(
        upright(75.0, 33.0, 22.0, 10.0),
        &[rect_corners(75.0, 33.0, 97.0, 43.0)],
    );
    vision::Page {
        width: 200,
        height: 100,
        lines: vec![a, b, c],
    }
}

#[test]
fn the_gap_between_an_own_line_and_a_neighbour_below_it_is_not_painted() {
    // The default layout makes A and B one block and C another, inside the
    // first one's rectangle; the default margin is half the median line
    // height. Pixel (78, 32) is under A, above C: a descender of A could be
    // there, so it is not painted; C's own box (from row 33) is.
    let page = wide_line_and_fragments(rect_corners(20.0, 20.0, 100.0, 30.0));
    let layout = crate::layout::group_page(&page, &crate::layout::Options::default());
    let lines: Vec<&[usize]> = layout.blocks.iter().map(|b| b.lines.as_slice()).collect();
    assert_eq!(lines, [&[0_usize, 1][..], &[2][..]], "the review's layout");
    let rects = super::super::block_rects(&page, &layout, super::super::DEFAULT_MARGIN_FACTOR);
    let rect = rects[0].unwrap();
    assert!(rect.x <= 75 && rect.x + rect.width >= 97, "{rect:?}");
    let masks = block_masks(&page, &layout, &rects);
    for y in 30..33 {
        assert!(!covers(&masks[0], 78, y), "contested pixel (78, {y})");
    }
    assert!(covers(&masks[0], 78, 33), "C's own box is painted");
    assert!(covers(&masks[0], 78, 40));
}

#[test]
fn an_own_words_box_is_protected_where_it_reaches_past_its_line() {
    // A's one word reaches down to row 35 at x 70..90 (a descender that
    // Vision's word box holds and its line box does not): the word grown by
    // OWN_HALO (1.5 px) is never painted, even inside C's box.
    let page = wide_line_and_fragments([
        point(20.0, 20.0),
        point(100.0, 20.0),
        point(100.0, 35.0),
        point(20.0, 35.0),
    ]);
    let layout = layout_of(&[&[0, 1], &[2]]);
    let rects = vec![Some(px(15, 15, 90, 33)), None];
    let masks = block_masks(&page, &layout, &rects);
    for y in 30..36 {
        assert!(!covers(&masks[0], 78, y), "own word at (78, {y})");
    }
    assert!(covers(&masks[0], 78, 37), "C below the word's zone");
}

/// Whether `p` is inside the convex quadrilateral `q` (either orientation,
/// edges included to within a millionth of a pixel).
fn inside(q: &[Point; 4], p: Point) -> bool {
    let turns: Vec<f64> = (0..4)
        .map(|i| {
            let (a, b) = (q[i], q[(i + 1) % 4]);
            (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)
        })
        .collect();
    turns.iter().all(|&t| t >= -1e-6) || turns.iter().all(|&t| t <= 1e-6)
}

#[test]
fn growing_a_usable_quadrilateral_never_shrinks_it() {
    let quads = [
        rect_corners(20.0, 20.0, 120.0, 40.0),
        // A line tilted down to the right, and up.
        [
            point(100.0, 100.0),
            point(1100.0, 150.0),
            point(1100.0, 170.0),
            point(100.0, 120.0),
        ],
        [
            point(100.0, 150.0),
            point(1100.0, 100.0),
            point(1100.0, 120.0),
            point(100.0, 170.0),
        ],
        // The review's trapezoid, and one turned the other way round.
        [
            point(20.0, 20.0),
            point(120.0, 20.0),
            point(30.0, 40.0),
            point(20.0, 40.0),
        ],
        [
            point(20.0, 40.0),
            point(30.0, 40.0),
            point(120.0, 20.0),
            point(20.0, 20.0),
        ],
        // A rectangle turned a quarter (text running down the page).
        [
            point(200.0, 100.0),
            point(200.0, 400.0),
            point(180.0, 400.0),
            point(180.0, 100.0),
        ],
    ];
    for q in quads {
        let sign = orientation(&q).unwrap_or_else(|| panic!("{q:?} is usable"));
        let d = 3.0;
        let g = grown(&q, sign, d);
        for i in 0..4 {
            let (a, b) = (q[i], q[(i + 1) % 4]);
            assert!(inside(&g, a), "{q:?}: corner {a:?} outside {g:?}");
            // Every point d outside an edge's middle, along its normal.
            let length = dist(a, b);
            let mid = point(f64::midpoint(a.x, b.x), f64::midpoint(a.y, b.y));
            let normal = point(sign * (b.y - a.y) / length, -sign * (b.x - a.x) / length);
            let out = point(mid.x + 0.999 * d * normal.x, mid.y + 0.999 * d * normal.y);
            assert!(inside(&g, out), "{q:?}: {out:?} outside {g:?}");
        }
    }
}

#[test]
fn a_non_parallelogram_own_line_is_protected_by_its_bounds_and_its_whole_quad() {
    // The review's trapezoid: growing along its top and left axes moved its
    // right edge in at row 20, and (116, 20), inside the quad, was painted.
    let own = tilted([
        point(20.0, 20.0),
        point(120.0, 20.0),
        point(30.0, 40.0),
        point(20.0, 40.0),
    ]);
    let neighbour = upright(100.0, 12.0, 60.0, 12.0);
    let page = page(vec![own, neighbour]);
    let layout = layout_of(&[&[0], &[1]]);
    let rects = vec![Some(px(0, 0, 200, 60)), None];
    let masks = block_masks(&page, &layout, &rects);
    for y in 17..44 {
        for x in 17..124 {
            assert!(!covers(&masks[0], x, y), "own zone ({x}, {y}) painted");
        }
    }
    assert!(
        covers(&masks[0], 140, 18),
        "the neighbour past it is painted"
    );
}

#[test]
fn a_page_of_thousands_of_lines_with_huge_crops_stays_within_the_page_budget() {
    // The review's page: 6000 x 8000, 2400 separate lines (4 columns of
    // 600), one block each, and a margin of 1000 line heights, so every
    // block's crop is the whole page. The masks keep at most MAX_PAGE_BYTES
    // of runs; the blocks past it are not masked.
    let mut lines = Vec::new();
    for col in 0..4 {
        for row in 0..600 {
            let x = 100.0 + 1450.0 * f64::from(col);
            let y = 20.0 + 13.2 * f64::from(row);
            lines.push(upright(x, y, 1300.0, 10.0));
        }
    }
    let page = vision::Page {
        width: 6000,
        height: 8000,
        lines,
    };
    let blocks: Vec<Vec<usize>> = (0..2400).map(|i| vec![i]).collect();
    let refs: Vec<&[usize]> = blocks.iter().map(Vec::as_slice).collect();
    let layout = layout_of(&refs);
    let rects = vec![Some(px(0, 0, 6000, 8000)); 2400];
    let masks = block_masks(&page, &layout, &rects);
    let bytes: usize = masks.iter().map(|m| m.capacity() * size_of::<Run>()).sum();
    assert!(bytes <= MAX_PAGE_BYTES, "{bytes} bytes kept");
    assert!(!masks[0].is_empty(), "the first blocks are masked");
    assert!(masks[2399].is_empty(), "the last are not");
}

#[test]
fn a_block_whose_spans_would_be_too_many_is_not_masked() {
    // A neighbour line 150,000 rows tall: its shape and its box are more
    // spans than MAX_CROP_SPANS together, counted before any is made.
    let tall = upright(10.0, 0.0, 50.0, 150_000.0);
    let own = upright(100.0, 10.0, 50.0, 10.0);
    let page = vision::Page {
        width: 200,
        height: 300_000,
        lines: vec![own, tall],
    };
    let layout = layout_of(&[&[0], &[1]]);
    let rects = vec![Some(px(0, 0, 200, 300_000)), None];
    assert!(block_masks(&page, &layout, &rects)[0].is_empty());
    // The same neighbour, a tenth as tall, is masked.
    let mut page = page;
    page.lines[1] = upright(10.0, 0.0, 50.0, 15_000.0);
    assert!(!block_masks(&page, &layout, &rects)[0].is_empty());
}

#[test]
fn a_rectangle_too_large_to_paint_gets_no_mask() {
    let (page, layout, _) = stacked();
    // 8193 x 8193 pixels is over MAX_BYTES even at a byte a pixel.
    let page = vision::Page {
        width: 9000,
        height: 9000,
        ..page
    };
    let rects = vec![Some(px(0, 0, 8193, 8193)), None];
    assert!(block_masks(&page, &layout, &rects)[0].is_empty());
    let rects = vec![Some(px(0, 0, 8192, 8192)), None];
    assert!(!block_masks(&page, &layout, &rects)[0].is_empty());
}

#[test]
fn lines_are_found_through_the_band_index_wherever_they_are() {
    // Lines in many bands, a block's rectangle across a band edge: the mask
    // is the same as with every line looked at (the bands only skip lines
    // whose shapes do not reach the rectangle's rows).
    let mut lines = vec![upright(100.0, 120.0, 300.0, 20.0)];
    for row in 0..40 {
        lines.push(upright(100.0, 5.0 + 31.0 * f64::from(row), 300.0, 20.0));
    }
    let page = vision::Page {
        width: 1000,
        height: 1400,
        lines,
    };
    let others: Vec<usize> = (1..41).collect();
    let layout = layout_of(&[&[0], &others]);
    let rects = vec![Some(px(50, 60, 400, 140)), None];
    let mask = &block_masks(&page, &layout, &rects)[0];
    // Every neighbour line with rows inside the rectangle is painted on some
    // of them, and none outside it is.
    for row in 0..40 {
        let top = 5 + 31 * row;
        let rows = top..top + 20;
        let expected = rows.clone().any(|y| (60..200).contains(&y));
        let found = mask.iter().any(|r| rows.contains(&r.y));
        assert_eq!(found, expected, "line at row {top}");
    }
}

// ---- pixels ----------------------------------------------------------------

/// Samples of one region from grey levels.
fn grey(levels: &[u8]) -> Vec<(u32, [u8; 3])> {
    levels.iter().map(|&v| (0, [v; 3])).collect()
}

#[test]
fn the_paper_of_a_region_is_the_median_of_its_border_not_its_ink() {
    // 10 border pixels: 3 ink (20), 7 paper around 240 with noise.
    let mut levels = vec![20_u8; 3];
    levels.extend((0..7).map(|i| 238 + u8::try_from(i % 5).unwrap()));
    let paper = paper_of(&grey(&levels)).unwrap();
    assert!((238..=242).contains(&paper[0]), "{paper:?}");
    assert_eq!(paper[0], paper[1]);
    assert_eq!(paper[3], 255);
}

#[test]
fn the_paper_of_a_colour_region_has_its_own_tint_channel_by_channel() {
    let mut samples = vec![(0, [10, 10, 10]); 2];
    samples.extend(std::iter::repeat_n((0, [250, 240, 220]), 8));
    assert_eq!(paper_of(&samples), Some([250, 240, 220, 255]));
}

#[test]
fn a_region_with_too_few_or_disagreeing_border_pixels_has_no_paper() {
    assert_eq!(paper_of(&grey(&[240; 7])), None, "under 8 pixels");
    assert!(paper_of(&grey(&[240; 8])).is_some());
    // Half black, half white: no level is the paper.
    let mut split = vec![0_u8; 10];
    split.extend([255; 10]);
    assert_eq!(paper_of(&grey(&split)), None);
    // Six in ten within 24 levels of the median is enough.
    let mut most = vec![200_u8; 6];
    most.extend([0; 4]);
    assert_eq!(paper_of(&grey(&most)).map(|p| p[0]), Some(200));
}

/// A 10 x 4 crop at page (20, 30): paper 250 with an ink pixel (0) in every
/// column of row 1 (a neighbour's text) and of row 3 (own text).
fn inked_crop() -> (Vec<u8>, PixelRect) {
    let mut pixels = vec![250_u8; 40];
    pixels[10..20].fill(0);
    pixels[30..40].fill(0);
    (pixels, px(20, 30, 10, 4))
}

#[test]
fn painting_blanks_the_masked_runs_with_paper_and_leaves_every_other_pixel() {
    let (mut pixels, rect) = inked_crop();
    let before = pixels.clone();
    let mask = [Run {
        y: 31,
        x0: 22,
        x1: 28,
    }];
    assert_eq!(paint(&mut pixels, 1, rect, &mask), mask, "painted as asked");
    for (i, (&now, &was)) in pixels.iter().zip(&before).enumerate() {
        let (x, y) = (i % 10, i / 10);
        if y == 1 && (2..8).contains(&x) {
            assert_eq!(now, 250, "masked pixel ({x}, {y})");
        } else {
            assert_eq!(now, was, "pixel ({x}, {y}) changed");
        }
    }
}

/// A grey crop of `width` x `height` at page (100, 200), all `level`.
fn flat(width: u32, height: u32, level: u8) -> (Vec<u8>, PixelRect) {
    (
        vec![level; (width * height) as usize],
        px(100, 200, width, height),
    )
}

/// Fill the crop's columns `xs` of rows `ys` (crop pixels) with `level`.
fn fill(pixels: &mut [u8], width: u32, xs: Range<u32>, ys: Range<u32>, level: u8) {
    for y in ys {
        let row = (y * width) as usize;
        pixels[row + xs.start as usize..row + xs.end as usize].fill(level);
    }
}

/// The runs of the crop's columns `xs` on rows `ys` (crop pixels), in the
/// page pixels of a crop at (100, 200).
fn block(xs: Range<u32>, ys: Range<u32>) -> Vec<Run> {
    ys.map(|y| Run {
        y: 200 + y,
        x0: 100 + xs.start,
        x1: 100 + xs.end,
    })
    .collect()
}

#[test]
fn a_region_inside_a_dark_callout_is_painted_dark_not_with_the_pages_paper() {
    // A light page (240) with a dark callout (40) at columns 20..40; inside
    // it, a neighbour's light text (230) at columns 25..35, rows 5..10.
    let (mut pixels, rect) = flat(40, 20, 240);
    fill(&mut pixels, 40, 20..40, 0..20, 40);
    fill(&mut pixels, 40, 25..35, 5..10, 230);
    let mask = block(24..36, 4..11);
    assert_eq!(paint(&mut pixels, 1, rect, &mask), mask);
    for y in 4..11_usize {
        for x in 24..36 {
            assert_eq!(pixels[y * 40 + x], 40, "({x}, {y})");
        }
    }
    // The page around is untouched.
    assert!(pixels[..20].iter().all(|&p| p == 240));
}

#[test]
fn an_inverted_crop_is_painted_with_its_dark_ground() {
    // A dark ground (20) everywhere and light text (230) under the mask:
    // a single paper colour for the crop would be white.
    let (mut pixels, rect) = flat(30, 12, 20);
    fill(&mut pixels, 30, 5..25, 3..8, 230);
    let mask = block(4..26, 2..9);
    assert_eq!(paint(&mut pixels, 1, rect, &mask), mask);
    assert!(pixels.iter().all(|&p| p == 20), "{pixels:?}");
}

#[test]
fn a_mostly_ink_crop_is_painted_with_the_paper_around_the_region() {
    // 80 % of the crop is ink (10); the region sits in a frame of paper
    // (240), which is what it is painted with.
    let (mut pixels, rect) = flat(20, 10, 10);
    fill(&mut pixels, 20, 4..16, 3..7, 240);
    fill(&mut pixels, 20, 5..15, 4..6, 10);
    let mask = block(5..15, 4..6);
    assert_eq!(paint(&mut pixels, 1, rect, &mask), mask);
    for y in 4..6_usize {
        for x in 5..15 {
            assert_eq!(pixels[y * 20 + x], 240, "({x}, {y})");
        }
    }
}

#[test]
fn a_region_with_no_reliable_paper_is_left_alone_and_others_are_painted() {
    // Region A (columns 2..8) is bordered by black on the left half and
    // white on the right: no paper. Region B (columns 20..26) is bordered by
    // paper 200.
    let (mut pixels, rect) = flat(30, 10, 200);
    fill(&mut pixels, 30, 0..5, 0..10, 0);
    fill(&mut pixels, 30, 5..10, 0..10, 255);
    fill(&mut pixels, 30, 3..7, 3..7, 90);
    fill(&mut pixels, 30, 21..25, 3..7, 90);
    let before = pixels.clone();
    let mut mask = block(2..8, 2..8);
    mask.extend(block(20..26, 2..8));
    mask.sort();
    let painted = paint(&mut pixels, 1, rect, &mask);
    assert_eq!(painted, block(20..26, 2..8).into_iter().collect::<Vec<_>>());
    for y in 0..10_usize {
        for x in 0..30 {
            let i = y * 30 + x;
            if (20..26).contains(&x) && (2..8).contains(&y) {
                assert_eq!(pixels[i], 200, "({x}, {y})");
            } else {
                assert_eq!(pixels[i], before[i], "({x}, {y}) changed");
            }
        }
    }
}

#[test]
fn a_region_that_fills_the_crop_has_no_border_and_is_left_alone() {
    let (mut pixels, rect) = flat(6, 3, 0);
    let mask = block(0..6, 0..3);
    assert!(paint(&mut pixels, 1, rect, &mask).is_empty());
    assert!(pixels.iter().all(|&p| p == 0));
}

#[test]
fn regions_that_touch_at_a_corner_are_one_region() {
    // Two runs touching diagonally: one region, painted with one colour from
    // a border that only together has enough pixels.
    let (mut pixels, rect) = flat(8, 4, 180);
    let mask = vec![
        Run {
            y: 201,
            x0: 101,
            x1: 103,
        },
        Run {
            y: 202,
            x0: 103,
            x1: 105,
        },
    ];
    pixels[8 + 1] = 0;
    pixels[16 + 4] = 0;
    assert_eq!(paint(&mut pixels, 1, rect, &mask), mask);
    assert!(pixels.iter().all(|&p| p == 180));
}

#[test]
fn painting_clips_runs_that_reach_outside_the_crop() {
    let (mut pixels, rect) = inked_crop();
    let mask = [
        Run {
            y: 5,
            x0: 0,
            x1: 99,
        },
        Run {
            y: 31,
            x0: 0,
            x1: 24,
        },
        Run {
            y: 31,
            x0: 24,
            x1: 99,
        },
        Run {
            y: 99,
            x0: 20,
            x1: 30,
        },
    ];
    assert_eq!(
        paint(&mut pixels, 1, rect, &mask),
        [Run {
            y: 31,
            x0: 20,
            x1: 30
        }]
    );
    assert!(pixels[10..20].iter().all(|&p| p == 250));
    assert!(pixels[30..40].iter().all(|&p| p == 0), "own row untouched");
}

#[test]
fn painting_colour_pixels_writes_the_papers_tint_in_all_four_bytes() {
    let mut pixels = Vec::new();
    for i in 0..16 {
        if i == 5 || i == 6 {
            pixels.extend([5, 5, 5, 255]);
        } else {
            pixels.extend([200, 210, 220, 255]);
        }
    }
    let rect = px(0, 0, 4, 4);
    let before = pixels.clone();
    let run = Run { y: 1, x0: 1, x1: 3 };
    assert_eq!(paint(&mut pixels, 4, rect, &[run]), [run]);
    assert_eq!(&pixels[20..28], [200, 210, 220, 255, 200, 210, 220, 255]);
    assert_eq!(pixels[..20], before[..20]);
    assert_eq!(pixels[28..], before[28..]);
}

#[test]
fn a_buffer_of_the_wrong_size_or_channel_count_is_left_alone() {
    let run = [Run {
        y: 31,
        x0: 20,
        x1: 30,
    }];
    let (mut pixels, rect) = inked_crop();
    pixels.pop();
    let before = pixels.clone();
    assert!(paint(&mut pixels, 1, rect, &run).is_empty());
    assert_eq!(pixels, before);
    // Three bytes a pixel is not a layout that is painted.
    let mut rgb = vec![250_u8; 10 * 4 * 3];
    assert!(paint(&mut rgb, 3, px(20, 30, 10, 4), &run).is_empty());
    assert!(rgb.iter().all(|&p| p == 250));
}

#[test]
fn a_rectangle_at_the_end_of_the_coordinates_does_not_overflow() {
    // The rectangle of the review: its bottom edge is past `u32::MAX`.
    let far = px(0, u32::MAX, 1, 2);
    let mask = [Run {
        y: u32::MAX,
        x0: 0,
        x1: 1,
    }];
    assert!(touches(&mask, far));
    assert!(!touches(&mask, px(1, u32::MAX, u32::MAX, 2)));
    let mut pixels = vec![9_u8; 2];
    assert!(paint(&mut pixels, 1, far, &mask).is_empty(), "no border");
    let wide = px(u32::MAX, 0, 2, 1);
    let mut pixels = vec![9_u8; 2];
    assert!(
        paint(
            &mut pixels,
            1,
            wide,
            &[Run {
                y: 0,
                x0: u32::MAX,
                x1: u32::MAX
            }]
        )
        .is_empty()
    );
    // And a huge one is not painted (its buffer is not the size).
    assert!(paint(&mut [], 4, px(0, 0, u32::MAX, u32::MAX), &mask).is_empty());
}

#[test]
fn a_mask_touches_a_rectangle_only_if_a_run_is_in_its_rows_and_columns() {
    let mask = [
        Run {
            y: 10,
            x0: 50,
            x1: 60,
        },
        Run {
            y: 20,
            x0: 0,
            x1: 5,
        },
    ];
    assert!(touches(&mask, px(55, 5, 10, 10)));
    assert!(!touches(&mask, px(60, 5, 10, 10)), "right of the run");
    assert!(!touches(&mask, px(55, 11, 10, 9)), "between the rows");
    assert!(touches(&mask, px(0, 20, 1, 1)));
    assert!(!touches(&[], px(0, 0, 10, 10)));
}

/// A word whose corners are its box.
fn word_at(x: f64, y: f64, width: f64, height: f64) -> vision::Word {
    let line = upright(x, y, width, height);
    vision::Word {
        text: "w".to_owned(),
        bounds: line.bounds,
        corners: line.corners,
    }
}

#[test]
fn removed_words_are_painted_with_a_halo_but_never_over_a_kept_word() {
    // A kept line 20 px high at rows 100..120 and a removed word 5 px below
    // it, at rows 125..145, columns 100..200.
    let mut kept = upright(100.0, 100.0, 200.0, 20.0);
    kept.words = vec![word_at(100.0, 100.0, 200.0, 20.0)];
    let page = page(vec![kept]);
    let removal = |words: Vec<vision::Word>| crate::bleed::Removal {
        lines: words.len(),
        words,
        pieces: vec![None],
    };
    let removed = removal(vec![word_at(100.0, 125.0, 100.0, 20.0)]);
    let mask = removed_mask(&page, &removed, Vec::new()).unwrap();
    // The word's own runs are the ones painted.
    assert_eq!(mask.words.len(), 1);
    assert!(!uncovered(&mask.words[0], &mask.runs));
    let mask = mask.runs;
    // The word and its halo (0.2 x 20 = 4 px) are painted ...
    assert!(covers(&mask, 150, 135));
    assert!(covers(&mask, 97, 135));
    assert!(covers(&mask, 150, 148));
    assert!(!covers(&mask, 150, 150));
    assert!(!covers(&mask, 205, 135));
    // ... except where the kept line's zone (0.15 x 20 = 3 px) reaches.
    assert!(!covers(&mask, 150, 122));
    assert!(covers(&mask, 150, 124));
    // Nothing removed: nothing painted.
    let nothing = removal(Vec::new());
    assert!(
        removed_mask(&page, &nothing, Vec::new())
            .unwrap()
            .runs
            .is_empty()
    );
    // Show-through runs are painted too, but not over the kept line's zone.
    let extra = vec![
        Run {
            y: 110,
            x0: 0,
            x1: 400,
        },
        Run {
            y: 300,
            x0: 10,
            x1: 20,
        },
    ];
    let mask = removed_mask(&page, &nothing, extra).unwrap().runs;
    assert_eq!(row_of(&mask, 110), [(0, 97), (303, 400)]);
    assert_eq!(row_of(&mask, 300), [(10, 20)]);
}

#[test]
fn a_removed_middle_word_is_painted_between_the_kept_ones() {
    // One line of three words at rows 100..120: 100..160, 180..240 and
    // 260..320. The middle one is bleed-through.
    let word = |x: f64| word_at(x, 100.0, 60.0, 20.0);
    let mut line = upright(100.0, 100.0, 220.0, 20.0);
    line.words = vec![word(100.0), word(180.0), word(260.0)];
    let mut page = page(vec![line]);
    let removal = crate::bleed::remove(&mut page, &[false, true, false]);
    let mask = removed_mask(&page, &removal, Vec::new()).unwrap();
    // The middle word and its halo (0.2 x 20 = 4 px) are painted: the
    // line's own zone does not bridge it, and the kept words are spared.
    assert_eq!(row_of(&mask.runs, 110), [(176, 244)]);
    // Protected as one line, the middle word would be spared.
    let whole = crate::bleed::Removal {
        pieces: vec![None],
        ..removal
    };
    let bridged = removed_mask(&page, &whole, Vec::new()).unwrap().runs;
    assert!(!covers(&bridged, 210, 110));
}

#[test]
fn a_word_partly_left_unpainted_is_uncovered() {
    let runs = [
        Run {
            y: 5,
            x0: 10,
            x1: 20,
        },
        Run {
            y: 6,
            x0: 10,
            x1: 20,
        },
    ];
    assert!(!uncovered(&runs, &runs));
    let wider = [
        Run {
            y: 5,
            x0: 0,
            x1: 30,
        },
        Run {
            y: 6,
            x0: 0,
            x1: 30,
        },
    ];
    assert!(!uncovered(&runs, &wider));
    assert!(uncovered(&runs, &runs[..1]));
    assert!(uncovered(
        &runs,
        &[
            Run {
                y: 5,
                x0: 10,
                x1: 20
            },
            Run {
                y: 6,
                x0: 10,
                x1: 19
            }
        ]
    ));
    assert!(!uncovered(&[], &[]));
}
