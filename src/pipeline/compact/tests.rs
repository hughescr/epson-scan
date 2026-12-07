//! Tests of the page input policy on synthetic bitmaps.

// Pixel positions are small whole numbers kept as floats for the boxes, and
// one range is a legitimate list of kept rows.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::single_range_in_vec_init
)]

use super::*;
use crate::vision::{Line, Point, Rect, Word};

/// A blank page of `width` x `height` pixels, all `paper` bright.
struct Canvas {
    width: usize,
    height: usize,
    /// Red, green, blue and an unused byte per pixel.
    pixels: Vec<u8>,
}

impl Canvas {
    fn new(width: usize, height: usize, paper: u8) -> Self {
        let mut pixels = vec![paper; width * height * 4];
        for pixel in pixels.as_chunks_mut::<4>().0 {
            pixel[3] = 255;
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    /// Fill `x` by `y` (half-open ranges) with `grey`.
    fn fill(&mut self, x: Range<usize>, y: Range<usize>, grey: u8) {
        self.fill_rgb(x, y, [grey; 3]);
    }

    /// Fill `x` by `y` (half-open ranges) with a colour.
    fn fill_rgb(&mut self, x: Range<usize>, y: Range<usize>, rgb: [u8; 3]) {
        for row in y {
            for col in x.clone() {
                let at = (row * self.width + col) * 4;
                self.pixels[at..at + 3].copy_from_slice(&rgb);
            }
        }
    }

    /// Every pixel `grey`.
    fn fill_all(&mut self, grey: u8) {
        self.fill(0..self.width, 0..self.height, grey);
    }

    fn image(&self) -> RgbaImage {
        RgbaImage::new(
            u32::try_from(self.width).unwrap(),
            u32::try_from(self.height).unwrap(),
            self.pixels.clone(),
        )
        .unwrap()
    }
}

/// A word box of `width` x `height` at (`x`, `y`), upright.
fn word(text: &str, x: f64, y: f64, width: f64, height: f64) -> Word {
    let (right, bottom) = (x + width, y + height);
    Word {
        text: text.to_owned(),
        bounds: Rect {
            x,
            y,
            width,
            height,
        },
        corners: [
            Point { x, y },
            Point { x: right, y },
            Point {
                x: right,
                y: bottom,
            },
            Point { x, y: bottom },
        ],
    }
}

/// A word running up the page (rotated a quarter turn): its box is `cross`
/// wide and `length` tall at (`x`, `y`), its corners are the text's own, so
/// its height across the text is `cross`.
fn rotated_word(text: &str, x: f64, y: f64, length: f64, cross: f64) -> Word {
    let (right, bottom) = (x + cross, y + length);
    Word {
        text: text.to_owned(),
        bounds: Rect {
            x,
            y,
            width: cross,
            height: length,
        },
        corners: [
            Point { x, y: bottom },
            Point { x, y },
            Point { x: right, y },
            Point {
                x: right,
                y: bottom,
            },
        ],
    }
}

/// One upright line of `n` words of 40 x `height` pixels at (`x`, `y`).
fn line(n: usize, x: f64, y: f64, height: f64) -> Line {
    let words: Vec<Word> = (0..n)
        .map(|i| word("word", x + 60.0 * i as f64, y, 40.0, height))
        .collect();
    let width = 60.0 * n as f64 - 20.0;
    Line {
        text: vec!["word"; n].join(" "),
        candidates: Vec::new(),
        bounds: Rect {
            x,
            y,
            width,
            height,
        },
        corners: [
            Point { x, y },
            Point { x: x + width, y },
            Point {
                x: x + width,
                y: y + height,
            },
            Point { x, y: y + height },
        ],
        words,
    }
}

fn vision(canvas: &Canvas, lines: Vec<Line>) -> vision::Page {
    vision::Page {
        width: u32::try_from(canvas.width).unwrap(),
        height: u32::try_from(canvas.height).unwrap(),
        lines,
    }
}

fn policy(compact: bool, glyph_px: u32) -> PagePolicy {
    PagePolicy {
        compact,
        glyph_px,
        max_pixels: 4_194_304,
    }
}

/// Paint the ink of `lines` as dark boxes (every line a bar of its box).
fn paint(canvas: &mut Canvas, lines: &[Line]) {
    for l in lines {
        let b = l.bounds;
        canvas.fill(
            b.x as usize..(b.x + b.width) as usize,
            b.y as usize..(b.y + b.height) as usize,
            0,
        );
    }
}

/// A 2000 x 3000 white page with a block of twelve lines (rows 200 to 660)
/// at the top and a footer at the bottom (rows 2700 to 2720), 20-pixel
/// lines, and Vision's reading of them.
fn page_with_footer() -> (Canvas, vision::Page) {
    let mut canvas = Canvas::new(2000, 3000, 255);
    let mut lines: Vec<Line> = (0..12)
        .map(|i| line(20, 300.0, 200.0 + 40.0 * f64::from(i), 20.0))
        .collect();
    // A footer far below, under a large blank band.
    lines.push(line(6, 300.0, 2700.0, 20.0));
    paint(&mut canvas, &lines);
    let page = vision(&canvas, lines);
    (canvas, page)
}

/// Whether every row and column of `ink` that is ink is in `kept`.
fn keeps_all_ink(ink: &Ink, kept: &Kept) -> bool {
    let covered = |ranges: &[Range<usize>], i: usize| ranges.iter().any(|r| r.contains(&i));
    ink.rows
        .iter()
        .enumerate()
        .all(|(i, &f)| !f || covered(&kept.rows, i))
        && ink
            .cols
            .iter()
            .enumerate()
            .all(|(i, &f)| !f || covered(&kept.cols, i))
}

fn as_ranges(ranges: &[Range<u32>]) -> Vec<Range<usize>> {
    ranges
        .iter()
        .map(|r| r.start as usize..r.end as usize)
        .collect()
}

#[test]
fn the_median_is_the_paper() {
    assert_eq!(median_grey(&[]), 255);
    assert_eq!(median_grey(&[10, 20, 30]), 20);
    assert_eq!(median_grey(&[255, 255, 255, 0]), 255);
    assert_eq!(median_grey(&[0, 0, 0, 255]), 0);
    let mut pixels = vec![200_u8; 51];
    pixels.extend(vec![10_u8; 49]);
    assert_eq!(median_grey(&pixels), 200);
}

#[test]
fn smart_resize_is_the_models_rounding() {
    let (min, max) = (MIN_PIXELS, 2880 * 2880);
    // Rounded to a multiple of 32 within the bounds.
    assert_eq!(smart_resize(1000, 800, 32, min, max), (992, 800));
    assert_eq!(smart_resize(1008, 800, 32, min, max), (1024, 800));
    // Halves round to even: 1040 / 32 = 32.5 -> 32, 1072 / 32 = 33.5 -> 34.
    assert_eq!(smart_resize(1040, 1040, 32, min, max), (1024, 1024));
    assert_eq!(smart_resize(1072, 1072, 32, min, max), (1088, 1088));
    // Down by the floor, keeping the shape.
    assert_eq!(smart_resize(3328, 2545, 32, min, 4_194_304), (2336, 1760));
    // Up by the ceiling.
    assert_eq!(smart_resize(100, 100, 32, min, max), (448, 448));
    assert_eq!(smart_resize(300, 900, 32, min, max), (288, 896));
    // Up by the ceiling when the rounded area is below the minimum.
    assert_eq!(smart_resize(200, 900, 32, min, max), (224, 960));
    // A grid is a fixed point.
    for (h, w) in [(992, 800), (2336, 1760), (480, 480)] {
        assert_eq!(smart_resize(h, w, 32, min, 4_194_304), (h, w));
    }
}

#[test]
fn a_grid_is_exact_or_there_is_none() {
    // The page's own size within the budget.
    assert_eq!(fit_grid(1000, 800, 4_194_304, 4_194_304), Some((992, 800)));
    // The budget caps it.
    let (h, w) = fit_grid(3000, 2000, 4_194_304, 4_194_304).unwrap();
    assert!(h * w <= 4_194_304 && h % 32 == 0 && w % 32 == 0, "{h}x{w}");
    // The print-size budget is below the page: its own pixels times the
    // scale squared.
    let budget = print_budget(3000, 2000, 0.5);
    assert_eq!(budget, 1_500_000);
    let (h, w) = fit_grid(3000, 2000, budget, 4_194_304).unwrap();
    assert!(h * w <= 1_500_000 && h * w > 1_300_000, "{h}x{w}");
    // The model's minimum applies.
    assert_eq!(print_budget(100, 100, 0.5), MIN_PIXELS);
    let (h, w) = fit_grid(100, 100, MIN_PIXELS, 4_194_304).unwrap();
    assert!(h * w >= MIN_PIXELS, "{h}x{w}");
    // A budget below the model's minimum has no exact grid.
    assert_eq!(fit_grid(1000, 800, MIN_PIXELS, 100_000), None);
    // A strip no processor takes (over 200:1).
    assert_eq!(fit_grid(32, 8000, MIN_PIXELS, 4_194_304), None);
    // Whatever comes out is a fixed point of the server's own resize.
    for (h, w, budget) in [
        (3300, 2550, 4_194_304),
        (2000, 1700, 1_000_000),
        (640, 4000, 4_194_304),
        (777, 555, 300_000),
    ] {
        if let Some(grid) = fit_grid(h, w, budget, 4_194_304) {
            assert_eq!(
                smart_resize(grid.0, grid.1, 32, MIN_PIXELS, 4_194_304),
                grid
            );
        }
    }
}

#[test]
fn a_grid_next_to_the_first_rounding_is_used_when_that_misses() {
    // A 2000 x 3000 page at 0.14: 117 600 pixels, which the model's minimum
    // raises to 200 704. The model's own rounding of that is 544 x 352 =
    // 191 488 pixels, under the minimum; the neighbours are 544 x 384,
    // 576 x 352 and 576 x 384, and the one nearest the size asked for is
    // 544 x 384.
    let budget = print_budget(3000, 2000, 0.14);
    assert_eq!(budget, MIN_PIXELS);
    assert_eq!(smart_resize(3000, 2000, 32, MIN_PIXELS, budget), (544, 352));
    assert_eq!(fit_grid(3000, 2000, budget, 4_194_304), Some((544, 384)));
}

#[test]
fn a_grid_is_never_larger_than_the_page_but_for_the_models_minimum() {
    // 1008 x 800 rounds to 1024 x 800 (the page is 16 rows short): the grid
    // stays inside the page.
    assert_eq!(fit_grid(1008, 800, 4_194_304, 4_194_304), Some((992, 800)));
    // 1650 x 1275 (a 150 dpi letter page) too.
    let (h, w) = fit_grid(1650, 1275, 4_194_304, 4_194_304).unwrap();
    assert!(h <= 1650 && w <= 1275, "{h}x{w}");
    // Pixels fewer than the model's minimum are enlarged to it.
    assert_eq!(fit_grid(300, 600, MIN_PIXELS, 4_194_304), Some((320, 640)));
    // A page of more pixels than the minimum that cannot reach it by
    // rounding down has no grid, and is not enlarged: 445 x 460.
    assert_eq!(fit_grid(445, 460, MIN_PIXELS, 4_194_304), None);
}

#[test]
fn the_smallest_print_is_the_fifth_percentile_of_word_heights() {
    let mut page = vision::Page {
        width: 100,
        height: 100,
        lines: vec![],
    };
    let heights = [30.0, 12.0, 22.0, 14.0, 40.0, 18.0, 16.0, 15.0, 20.0, 25.0];
    let words: Vec<Word> = heights
        .iter()
        .map(|&h| word("text", 0.0, 0.0, 10.0, h))
        // A one-character word and a punctuation mark are not counted.
        .chain([
            word("a", 0.0, 0.0, 10.0, 2.0),
            word("--", 0.0, 0.0, 10.0, 1.0),
        ])
        .collect();
    page.lines.push(Line {
        text: String::new(),
        candidates: Vec::new(),
        bounds: Rect {
            x: 0.0,
            y: 0.0,
            width: 10.0,
            height: 10.0,
        },
        corners: [Point { x: 0.0, y: 0.0 }; 4],
        words,
    });
    let sorted = word_heights(&page);
    assert_eq!(sorted.len(), 10);
    assert!(sorted.windows(2).all(|w| w[0] <= w[1]));
    // Ten words: the 5th percentile is index 0, the least.
    assert_eq!(smallest_print(&sorted), Some(12.0));
    // Twenty words: index 1.
    let twenty: Vec<f64> = (1..=20).map(f64::from).collect();
    assert_eq!(smallest_print(&twenty), Some(2.0));
    assert_eq!(smallest_print(&[]), None);
}

#[test]
fn print_scales_down_only() {
    assert!((print_scale(32.0, 32.0, 16) - 0.5).abs() < 1e-12);
    assert!((print_scale(16.0, 16.0, 16) - 1.0).abs() < 1e-12);
    assert!((print_scale(10.0, 10.0, 16) - 1.0).abs() < 1e-12);
}

/// A page of the given words in one line (all that matters is their text and
/// heights).
fn page_of(words: Vec<Word>) -> vision::Page {
    vision::Page {
        width: 100,
        height: 100,
        lines: vec![Line {
            text: String::new(),
            candidates: Vec::new(),
            bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 10.0,
                height: 10.0,
            },
            corners: [Point { x: 0.0, y: 0.0 }; 4],
            words,
        }],
    }
}

#[test]
fn a_small_word_among_large_print_is_not_scaled_below_the_legible_floor() {
    // Nineteen words 40 px tall and one two-letter footnote word 12 px tall,
    // a target of 14: the 5th percentile is 40 (0.35), but the footnote
    // would be 4 px, so the page is not scaled.
    let mut words: Vec<Word> = (0..19)
        .map(|_| word("text", 0.0, 0.0, 80.0, 40.0))
        .collect();
    words.push(word("ab", 0.0, 0.0, 20.0, 12.0));
    let page = page_of(words);
    let heights = word_heights(&page);
    assert_eq!(heights.len(), 20);
    let smallest = smallest_print(&heights).unwrap();
    assert!((smallest - 40.0).abs() < 1e-12, "{smallest}");
    let least = least_word_height(&page).unwrap();
    assert!((least - 12.0).abs() < 1e-12, "{least}");
    assert!((print_scale(smallest, least, 14) - 1.0).abs() < 1e-12);
    // Without the footnote, the scale is the target's: 14 / 40.
    let page = page_of(
        (0..20)
            .map(|_| word("text", 0.0, 0.0, 80.0, 40.0))
            .collect(),
    );
    let least = least_word_height(&page).unwrap();
    assert!((print_scale(40.0, least, 14) - 0.35).abs() < 1e-12);
    // The floor binds between: a 20 px least word at a target of 14 over 40
    // px print goes no lower than 0.6.
    assert!((print_scale(40.0, 20.0, 14) - 0.6).abs() < 1e-12);
}

#[test]
fn a_one_letter_word_sets_the_floor_but_not_the_percentile() {
    let mut words: Vec<Word> = (0..10)
        .map(|_| word("text", 0.0, 0.0, 80.0, 30.0))
        .collect();
    words.push(word("7", 0.0, 0.0, 8.0, 9.0));
    words.push(word("--", 0.0, 0.0, 8.0, 2.0));
    let page = page_of(words);
    assert_eq!(word_heights(&page).len(), 10);
    // A punctuation mark has no letter or digit; the digit does.
    assert_eq!(least_word_height(&page), Some(9.0));
}

#[test]
fn a_rotated_word_is_measured_across_its_text() {
    // 60 px long, 6 px across.
    let page = page_of(vec![rotated_word("ab", 10.0, 100.0, 60.0, 6.0)]);
    assert_eq!(word_heights(&page), [6.0]);
    assert_eq!(least_word_height(&page), Some(6.0));
    // Its box's own height is 60, which is not what is measured.
    assert!((page.lines[0].words[0].bounds.height - 60.0).abs() < 1e-12);
    // Corners that give no height fall back to the box's.
    let mut flat = word("ab", 0.0, 0.0, 30.0, 17.0);
    flat.corners = [Point { x: 0.0, y: 0.0 }; 4];
    assert_eq!(word_heights(&page_of(vec![flat])), [17.0]);
}

#[test]
fn the_text_height_is_the_median_of_lines_with_three_letters() {
    let mut page = vision::Page {
        width: 100,
        height: 100,
        lines: vec![
            line(2, 0.0, 0.0, 10.0),
            line(2, 0.0, 20.0, 30.0),
            line(2, 0.0, 50.0, 20.0),
        ],
    };
    assert_eq!(text_height(&page), Some(20.0));
    // A short line does not count.
    let mut short = line(1, 0.0, 70.0, 99.0);
    short.text = "ab".to_owned();
    page.lines.push(short);
    assert_eq!(text_height(&page), Some(20.0));
    page.lines.clear();
    assert_eq!(text_height(&page), None);
}

#[test]
fn a_rotated_line_has_its_own_text_height() {
    // A line rotated a quarter turn: its box is tall, its text 20 high.
    let mut rotated = line(1, 0.0, 0.0, 20.0);
    rotated.bounds = Rect {
        x: 10.0,
        y: 100.0,
        width: 20.0,
        height: 400.0,
    };
    rotated.corners = [
        Point { x: 10.0, y: 500.0 },
        Point { x: 10.0, y: 100.0 },
        Point { x: 30.0, y: 100.0 },
        Point { x: 30.0, y: 500.0 },
    ];
    assert_eq!(text_height_of(&rotated), Some(20.0));
    let page = vision::Page {
        width: 1000,
        height: 1000,
        lines: vec![rotated],
    };
    assert_eq!(text_height(&page), Some(20.0));
    // The box is grown by a quarter of the larger of the text height and
    // the box's own height (at most 200): 50.
    let spans = line_spans(&page, 1000, 1000);
    assert_eq!(
        spans,
        [Span {
            x0: 0,
            y0: 50,
            x1: 80,
            y1: 550
        }]
    );
}

#[test]
fn line_boxes_are_grown_and_clamped() {
    let page = vision::Page {
        width: 200,
        height: 100,
        lines: vec![line(1, 2.0, 3.0, 40.0)],
    };
    // 40 high: padded by 10 on every side, clamped to the page.
    assert_eq!(
        line_spans(&page, 200, 100),
        [Span {
            x0: 0,
            y0: 0,
            x1: 52,
            y1: 53
        }]
    );
    // A box off the page has no span.
    let off = vision::Page {
        width: 200,
        height: 100,
        lines: vec![line(1, 900.0, 3.0, 40.0)],
    };
    assert!(line_spans(&off, 200, 100).is_empty());
}

#[test]
fn ink_differs_from_the_local_paper_and_needs_a_neighbour() {
    let mut canvas = Canvas::new(100, 100, 255);
    // A bar of ink, a mark of two pixels, a pale pencil mark (grey 230), and
    // a mark that is too pale to be ink (grey 245).
    canvas.fill(10..30, 10..14, 100);
    canvas.fill(50..52, 50..51, 0);
    canvas.fill(5..15, 40..45, 230);
    canvas.fill(70..90, 70..75, 245);
    let ink = ink_flags(&canvas.image(), &[]);
    assert!((10..14).all(|y| ink.rows[y]));
    assert!((10..30).all(|x| ink.cols[x]));
    // Two pixels side by side are ink on both axes.
    assert!(ink.rows[50] && ink.cols[50] && ink.cols[51]);
    // So is pale pencil.
    assert!((40..45).all(|y| ink.rows[y]));
    assert!((5..15).all(|x| ink.cols[x]));
    // A mark under 16 levels from the paper is not.
    assert!(!ink.rows[72] && !ink.cols[80]);
    assert_eq!(ink.rows.iter().filter(|&&f| f).count(), 4 + 1 + 5);
    // Columns 5 to 30 (the pencil and the bar), and the two of the mark.
    assert_eq!(ink.cols.iter().filter(|&&f| f).count(), 25 + 2);
}

#[test]
fn a_lone_pixel_is_dust_and_a_diagonal_pair_is_not() {
    let mut canvas = Canvas::new(100, 100, 255);
    canvas.fill(80..81, 20..21, 0);
    canvas.fill(60..61, 60..61, 0);
    canvas.fill(61..62, 61..62, 0);
    let ink = ink_flags(&canvas.image(), &[]);
    assert!(!ink.rows[20] && !ink.cols[80]);
    assert!(ink.rows[60] && ink.rows[61] && ink.cols[60] && ink.cols[61]);
}

#[test]
fn a_one_pixel_rule_is_ink_on_both_axes() {
    let mut canvas = Canvas::new(300, 100, 255);
    canvas.fill(20..220, 50..51, 0);
    canvas.fill(280..281, 10..90, 0);
    let ink = ink_flags(&canvas.image(), &[]);
    assert!(ink.rows[50] && (20..220).all(|x| ink.cols[x]));
    assert!(ink.cols[280] && (10..90).all(|y| ink.rows[y]));
    assert!(!ink.cols[19] && !ink.cols[220] && !ink.rows[5] && !ink.rows[95]);
}

#[test]
fn a_coloured_mark_is_ink_even_when_it_is_bright() {
    let mut canvas = Canvas::new(100, 100, 255);
    // Bright yellow: its brightness is 226, only 29 under white, and a stamp
    // in blue-free ink differs by 255 in one channel.
    canvas.fill_rgb(20..60, 20..40, [255, 255, 0]);
    // A faint tint: 12 in one channel is not ink.
    canvas.fill_rgb(70..90, 70..90, [255, 255, 243]);
    let ink = ink_flags(&canvas.image(), &[]);
    assert!((20..40).all(|y| ink.rows[y]));
    assert!((20..60).all(|x| ink.cols[x]));
    assert!(!ink.rows[80] && !ink.cols[80]);
}

#[test]
fn a_dark_tile_is_ink_as_a_whole_and_the_paper_is_local() {
    let mut canvas = Canvas::new(192, 128, 255);
    // The top left tile is grey 100: dark, so all ink, however even.
    canvas.fill(0..64, 0..64, 100);
    // The middle tiles are grey 155, a larger region of the page, with grey
    // 130 writing; the right tiles are white with grey 130 writing too.
    canvas.fill(64..128, 0..128, 155);
    canvas.fill(70..90, 70..74, 130);
    canvas.fill(130..150, 100..104, 130);
    let ink = ink_flags(&canvas.image(), &[]);
    assert!((0..64).all(|y| ink.rows[y]) && (0..64).all(|x| ink.cols[x]));
    // The writing on grey 155 and on white is ink (25 and 125 levels away
    // from the paper next to it), and the grey 155 itself is not.
    assert!((70..74).all(|y| ink.rows[y]) && (70..90).all(|x| ink.cols[x]));
    assert!((100..104).all(|y| ink.rows[y]) && (130..150).all(|x| ink.cols[x]));
    assert!(!ink.rows[64] && !ink.rows[80] && !ink.rows[110]);
    assert!(!ink.cols[100] && !ink.cols[160] && !ink.cols[190]);
}

#[test]
fn a_line_box_of_vision_is_ink_even_where_the_page_is_blank() {
    let canvas = Canvas::new(300, 200, 255);
    let spans = [Span {
        x0: 20,
        y0: 40,
        x1: 22,
        y1: 60,
    }];
    // A box only two columns wide still protects its rows and columns.
    let ink = ink_flags(&canvas.image(), &spans);
    assert!((40..60).all(|y| ink.rows[y]));
    assert!(ink.cols[20] && ink.cols[21] && !ink.cols[22]);
    assert!(!ink.rows[39] && !ink.rows[60]);
}

#[test]
fn blank_runs_are_shrunk_to_the_gap_keeping_both_ends() {
    // 3 blank, ink, 10 blank, ink, 2 blank.
    let mut flags = vec![false; 3];
    flags.push(true);
    flags.extend(vec![false; 10]);
    flags.push(true);
    flags.extend(vec![false; 2]);
    // A gap of 6: runs of 6 or fewer are whole, 10 becomes 3 + 3.
    assert_eq!(shrink_runs(&flags, 0, flags.len(), 6), [0..7, 11..17]);
    assert_eq!(shrink_runs(&flags, 0, flags.len(), 10), [0..flags.len()]);
    // An odd gap keeps the larger half at the end.
    assert_eq!(shrink_runs(&flags, 4, 14, 3), [4..5, 12..14]);
}

#[test]
fn compaction_crops_to_the_ink_with_a_margin_and_shrinks_bands() {
    let mut canvas = Canvas::new(1000, 2000, 255);
    // Two blocks of ink 600 rows apart, and a column band between them.
    canvas.fill(200..300, 300..340, 0);
    canvas.fill(200..300, 940..980, 0);
    canvas.fill(800..850, 300..340, 0);
    let ink = ink_flags(&canvas.image(), &[]);
    // Lines of 20 px: margin 20, row gap 30, column gap 40.
    let kept = compact(&ink, 20.0).unwrap();
    // Rows: 20 above 300, the first block, 30 of the 600 blank rows (15 + 15),
    // the second block, 20 below.
    assert_eq!(kept.rows, [280..355, 925..1000]);
    assert_eq!(kept.row_count(), 20 + 40 + 30 + 40 + 20);
    // Columns: 20, 100 ink, 40 of the 500 blank, 50 ink, 20.
    assert_eq!(kept.col_count(), 20 + 100 + 40 + 50 + 20);
    assert_eq!(kept.cols.first().unwrap().start, 180);
    assert_eq!(kept.cols.last().unwrap().end, 870);
    assert!(keeps_all_ink(&ink, &kept));
    let fraction = kept.fraction(1000, 2000);
    assert!((fraction - (150.0 * 230.0) / 2_000_000.0).abs() < 1e-12);
}

#[test]
fn the_margin_stops_at_the_edge_of_the_page() {
    let mut canvas = Canvas::new(300, 300, 255);
    canvas.fill(5..40, 3..30, 0);
    let ink = ink_flags(&canvas.image(), &[]);
    let kept = compact(&ink, 20.0).unwrap();
    assert_eq!(kept.rows, [0..50]);
    assert_eq!(kept.cols, [0..60]);
}

#[test]
fn a_page_with_no_ink_has_no_compaction() {
    let canvas = Canvas::new(100, 100, 255);
    let ink = ink_flags(&canvas.image(), &[]);
    assert_eq!(compact(&ink, 20.0), None);
}

#[test]
fn a_page_is_compacted_and_scaled_to_an_exact_grid() {
    let (canvas, page) = page_with_footer();
    let plan = plan(&canvas.image(), &page, &policy(true, 0)).unwrap();
    let shape = &plan.shape;
    // The grid is the model's own: multiples of 32, in the budget.
    let (w, h) = (shape.width as usize, shape.height as usize);
    assert!(w % 32 == 0 && h % 32 == 0 && w * h <= 4_194_304 && w * h >= MIN_PIXELS);
    assert_eq!(
        smart_resize(h, w, 32, MIN_PIXELS, 4_194_304),
        (h, w),
        "the server does not resize it again"
    );
    assert!(plan.report.kept < 0.5, "{:?}", plan.report);
    assert_eq!(plan.report.compaction, Compaction::Done);
    // Compaction alone does not scale the print: a page this size keeps its
    // pixels, but for the rounding down to the grid (never up: the grid is
    // not larger than the kept pixels).
    let kept_rows: usize = shape.rows.iter().map(|r| (r.end - r.start) as usize).sum();
    let kept_cols: usize = shape.cols.iter().map(|r| (r.end - r.start) as usize).sum();
    assert!(
        h <= kept_rows && w <= kept_cols && kept_rows - h < 32 && kept_cols - w < 32,
        "{h}x{w} from {kept_rows}x{kept_cols}"
    );
    assert!(plan.report.to_string().contains("kept"), "{}", plan.report);
}

#[test]
fn print_size_alone_scales_the_whole_page() {
    let (canvas, page) = page_with_footer();
    // 20-pixel print to a target of 16: 0.8.
    let plan = plan(&canvas.image(), &page, &policy(false, 16)).unwrap();
    assert_eq!(plan.shape.rows, [0..3000]);
    assert_eq!(plan.shape.cols, [0..2000]);
    assert!((plan.report.kept - 1.0).abs() < 1e-12);
    assert_eq!(plan.report.compaction, Compaction::Off);
    assert!((plan.report.smallest_print - 20.0).abs() < 1e-12);
    // 6 000 000 x 0.64 = 3 840 000 pixels.
    let pixels = plan.shape.width as usize * plan.shape.height as usize;
    assert!(
        (3_500_000..=3_840_000).contains(&pixels),
        "{pixels}: {:?}",
        plan.report
    );
    assert!((plan.report.scale - 0.8).abs() < 0.03, "{:?}", plan.report);
}

#[test]
fn both_options_scale_the_compacted_page() {
    let (canvas, page) = page_with_footer();
    let both = plan(&canvas.image(), &page, &policy(true, 16)).unwrap();
    let only_compact = plan(&canvas.image(), &page, &policy(true, 0)).unwrap();
    let pixels = |p: &Plan| p.shape.width as usize * p.shape.height as usize;
    assert!(pixels(&both) < pixels(&only_compact));
    assert_eq!(both.shape.rows, only_compact.shape.rows);
    assert_eq!(both.shape.cols, only_compact.shape.cols);
    assert!(both.report.scale < 0.85, "{:?}", both.report);
}

#[test]
fn the_print_target_never_enlarges() {
    let (canvas, page) = page_with_footer();
    // 20-pixel print, a target of 32: no scaling, and nothing to gain
    // (the page is as big as the server would make it anyway).
    let result = plan(&canvas.image(), &page, &policy(false, 32));
    assert_eq!(
        result,
        Err(Reason::NoGain {
            kept: None,
            scaling: NoScaling::NoShrink
        })
    );
    assert!(
        Outcome::AsScanned(result.unwrap_err())
            .to_string()
            .contains("needs no shrinking")
    );
}

#[test]
fn a_page_that_lands_on_the_servers_size_says_it_is_the_pixel_limit() {
    let (canvas, page) = page_with_footer();
    // 20-pixel print, a target of 14: a scale of 0.7, but a cap of 300 000
    // pixels brings the page and the scaled page to the same size.
    let capped = PagePolicy {
        compact: false,
        glyph_px: 14,
        max_pixels: 300_000,
    };
    let result = plan(&canvas.image(), &page, &capped);
    assert_eq!(
        result,
        Err(Reason::NoGain {
            kept: None,
            scaling: NoScaling::SamePixelLimit
        })
    );
    let said = Outcome::AsScanned(result.unwrap_err()).to_string();
    assert!(said.contains("same pixel limit"), "{said}");
    assert!(!said.contains("no shrinking"), "{said}");
}

#[test]
fn a_dark_page_is_left_as_scanned() {
    let (mut canvas, page) = page_with_footer();
    canvas.fill_all(60);
    assert_eq!(
        plan(&canvas.image(), &page, &policy(true, 16)),
        Err(Reason::DarkPage { median: 60 })
    );
    // Just at the limit is fine.
    canvas.fill_all(128);
    assert!(plan(&canvas.image(), &page, &policy(true, 16)).is_ok());
    canvas.fill_all(127);
    assert!(plan(&canvas.image(), &page, &policy(true, 16)).is_err());
}

#[test]
fn a_page_with_no_words_is_left_as_scanned() {
    let (canvas, mut page) = page_with_footer();
    for l in &mut page.lines {
        l.words.clear();
    }
    assert_eq!(
        plan(&canvas.image(), &page, &policy(true, 16)),
        Err(Reason::NoWords)
    );
    page.lines.clear();
    assert_eq!(
        plan(&canvas.image(), &page, &policy(true, 16)),
        Err(Reason::NoWords)
    );
}

#[test]
fn fewer_than_five_words_are_not_enough_to_measure() {
    let mut canvas = Canvas::new(2000, 3000, 255);
    let lines = vec![line(4, 300.0, 200.0, 20.0)];
    paint(&mut canvas, &lines);
    let page = vision(&canvas, lines);
    assert_eq!(
        plan(&canvas.image(), &page, &policy(true, 16)),
        Err(Reason::FewWords { words: 4 })
    );
    // A one-letter word is not counted.
    let mut lines = vec![line(4, 300.0, 200.0, 20.0)];
    lines[0].words.push(word("x", 0.0, 0.0, 10.0, 20.0));
    let page = vision(&canvas, lines);
    assert_eq!(
        plan(&canvas.image(), &page, &policy(true, 16)),
        Err(Reason::FewWords { words: 4 })
    );
    // Five are.
    let lines = vec![line(5, 300.0, 200.0, 20.0)];
    let page = vision(&canvas, lines);
    assert!(plan(&canvas.image(), &page, &policy(true, 16)).is_ok());
}

#[test]
fn a_page_of_another_size_than_vision_read_is_left_as_scanned() {
    let (canvas, mut page) = page_with_footer();
    page.width += 1;
    assert_eq!(
        plan(&canvas.image(), &page, &policy(true, 16)),
        Err(Reason::SizeMismatch)
    );
}

#[test]
fn compaction_that_keeps_most_of_the_page_is_not_done() {
    // Ink over nearly the whole page.
    let mut canvas = Canvas::new(1000, 1000, 255);
    let lines: Vec<Line> = (0..24)
        .map(|i| line(15, 40.0, 40.0 + 40.0 * f64::from(i), 20.0))
        .collect();
    paint(&mut canvas, &lines);
    let page = vision(&canvas, lines);
    // Alone: nothing to gain.
    let alone = plan(&canvas.image(), &page, &policy(true, 0));
    assert!(
        matches!(alone, Err(Reason::NoGain { kept: Some(k), scaling: NoScaling::NotAsked }) if k > MAX_KEPT),
        "{alone:?}"
    );
    // With print-size scaling the page is scaled, whole.
    let both = plan(&canvas.image(), &page, &policy(true, 14)).unwrap();
    assert_eq!(both.shape.rows, [0..1000]);
    assert_eq!(both.shape.cols, [0..1000]);
    assert!(matches!(both.report.compaction, Compaction::NoGain(k) if k > MAX_KEPT));
    assert!(both.report.to_string().contains("compaction skipped"));
}

/// Whether every index of `range` is in one of `ranges`.
fn covers(ranges: &[Range<usize>], range: Range<usize>) -> bool {
    range
        .into_iter()
        .all(|i| ranges.iter().any(|r| r.contains(&i)))
}

/// The rows and columns that compaction alone keeps of `canvas`.
fn compacted(canvas: &Canvas, page: &vision::Page) -> (Vec<Range<usize>>, Vec<Range<usize>>) {
    let plan = plan(&canvas.image(), page, &policy(true, 0)).unwrap();
    (as_ranges(&plan.shape.rows), as_ranges(&plan.shape.cols))
}

#[test]
fn a_faint_stamp_in_a_blank_area_is_kept() {
    // Grey 200 on white 255: Vision did not see it. A stamp far to the right
    // of the text; so is pale pencil (grey 230).
    for grey in [200, 230] {
        let (mut canvas, page) = page_with_footer();
        canvas.fill(1500..1700, 1200..1300, grey);
        let (rows, cols) = compacted(&canvas, &page);
        assert!(covers(&rows, 1200..1300), "{grey}: {rows:?}");
        assert!(covers(&cols, 1500..1700), "{grey}: {cols:?}");
    }
    // A mark under 16 levels from the paper (grey 245) is not ink and may go.
    let (mut canvas, page) = page_with_footer();
    canvas.fill(1500..1700, 1200..1300, 245);
    let (_, cols) = compacted(&canvas, &page);
    assert!(!cols.iter().any(|r| r.contains(&1600)));
}

#[test]
fn a_bright_yellow_stamp_outside_every_box_of_vision_is_kept() {
    let (mut canvas, page) = page_with_footer();
    canvas.fill_rgb(1500..1700, 2400..2460, [255, 255, 0]);
    let (rows, cols) = compacted(&canvas, &page);
    assert!(covers(&rows, 2400..2460), "{rows:?}");
    assert!(covers(&cols, 1500..1700), "{cols:?}");
}

#[test]
fn a_one_pixel_rule_is_kept_the_full_width() {
    let (mut canvas, page) = page_with_footer();
    canvas.fill(200..1800, 1500..1501, 0);
    let (rows, cols) = compacted(&canvas, &page);
    assert!(covers(&rows, 1500..1501), "{rows:?}");
    assert!(covers(&cols, 200..1800), "{cols:?}");
}

#[test]
fn an_isolated_two_pixel_mark_is_kept() {
    let (mut canvas, page) = page_with_footer();
    canvas.fill(1000..1002, 1500..1501, 0);
    let (rows, cols) = compacted(&canvas, &page);
    assert!(covers(&rows, 1500..1501), "{rows:?}");
    assert!(covers(&cols, 1000..1002), "{cols:?}");
}

#[test]
fn writing_on_a_white_patch_of_a_grey_page_is_kept() {
    // The page is grey 155 but for a white patch (tile aligned) in its upper
    // right; grey 130 writing on the patch is 125 levels from its paper, and
    // only 25 from the page's median, which is what the page-wide rule used.
    let mut canvas = Canvas::new(2000, 3000, 155);
    canvas.fill(1216..2000, 0..1472, 255);
    let lines: Vec<Line> = (0..12)
        .map(|i| line(10, 300.0, 200.0 + 40.0 * f64::from(i), 20.0))
        .collect();
    paint(&mut canvas, &lines);
    let page = vision(&canvas, lines);
    canvas.fill(1500..1700, 1200..1260, 130);
    let (rows, cols) = compacted(&canvas, &page);
    assert!(covers(&rows, 1200..1260), "{rows:?}");
    assert!(covers(&cols, 1500..1700), "{cols:?}");
    // The grey 155 ground itself is not ink: the page is cropped.
    let kept: usize = rows.iter().map(ExactSizeIterator::len).sum();
    assert!(kept < 1000, "{rows:?}");
}

#[test]
fn single_dark_pixels_do_not_block_compaction() {
    let (canvas, page) = page_with_footer();
    let clean = compacted(&canvas, &page);
    let mut dusty = Canvas::new(canvas.width, canvas.height, 255);
    dusty.pixels.clone_from(&canvas.pixels);
    for (x, y) in [(100, 1000), (1900, 2000), (1000, 1500), (60, 2900)] {
        dusty.fill(x..x + 1, y..y + 1, 0);
    }
    assert_eq!(compacted(&dusty, &page), clean);
    let (rows, cols) = clean;
    assert!(!covers(&rows, 1500..1501) && !covers(&cols, 1900..1901));
}

#[test]
fn large_print_scaled_hard_still_gets_a_grid() {
    // 100 px print to a target of 14 on a 2000 x 3000 page: the model's own
    // rounding misses the minimum, a neighbouring grid does not.
    let mut canvas = Canvas::new(2000, 3000, 255);
    let lines: Vec<Line> = (0..3)
        .map(|i| line(4, 300.0, 300.0 + 300.0 * f64::from(i), 100.0))
        .collect();
    paint(&mut canvas, &lines);
    let page = vision(&canvas, lines);
    let plan = plan(&canvas.image(), &page, &policy(false, 14)).unwrap();
    assert_eq!((plan.shape.width, plan.shape.height), (384, 544));
    assert_eq!(plan.shape.rows, [0..3000]);
    assert_eq!(plan.shape.cols, [0..2000]);
    assert!((plan.report.smallest_print - 100.0).abs() < 1e-12);
}

#[test]
fn a_two_letter_footnote_is_not_shrunk_by_the_print_size() {
    // Twenty words of print 40 px and a footnote word of 12: a target of 14
    // would scale the page to 0.35, and the footnote to 4 px; it holds the
    // page at its own size instead, so the page is not reshaped.
    let mut canvas = Canvas::new(2000, 3000, 255);
    let mut lines: Vec<Line> = (0..4)
        .map(|i| line(5, 300.0, 200.0 + 100.0 * f64::from(i), 40.0))
        .collect();
    let mut foot = line(1, 300.0, 2800.0, 12.0);
    foot.words[0].text = "ab".to_owned();
    foot.text = "ab".to_owned();
    lines.push(foot);
    paint(&mut canvas, &lines);
    let page = vision(&canvas, lines);
    let result = plan(&canvas.image(), &page, &policy(false, 14));
    assert_eq!(
        result,
        Err(Reason::NoGain {
            kept: None,
            scaling: NoScaling::NoShrink
        })
    );
}

#[test]
fn a_footer_under_a_large_blank_band_is_kept() {
    let (canvas, page) = page_with_footer();
    let plan = plan(&canvas.image(), &page, &policy(true, 0)).unwrap();
    let rows = as_ranges(&plan.shape.rows);
    let covered = |y: usize| rows.iter().any(|r| r.contains(&y));
    // The heading and the footer, with their margins.
    assert!((200..660).all(covered));
    assert!((2700..2720).all(covered));
    assert!((2680..2740).all(covered));
    // The band between them is shrunk to 30 rows (1.5 lines) and the page's
    // blank top and bottom are gone.
    assert!(!covered(0) && !covered(2999));
    let kept: usize = rows.iter().map(ExactSizeIterator::len).sum();
    assert!(kept < 700, "{kept}");
    assert_eq!(rows.len(), 2, "the band is cut: {rows:?}");
    assert!(rows[1].start - rows[0].end > 1500, "{rows:?}");
}

#[test]
fn rotated_margin_text_is_kept() {
    // Text running up the left margin, far from the body: Vision's box for
    // it is tall and narrow.
    let mut canvas = Canvas::new(2000, 3000, 255);
    let mut lines: Vec<Line> = (0..6)
        .map(|i| line(8, 900.0, 200.0 + 40.0 * f64::from(i), 20.0))
        .collect();
    let mut margin = line(5, 0.0, 0.0, 20.0);
    margin.bounds = Rect {
        x: 60.0,
        y: 800.0,
        width: 20.0,
        height: 700.0,
    };
    margin.corners = [
        Point { x: 60.0, y: 1500.0 },
        Point { x: 60.0, y: 800.0 },
        Point { x: 80.0, y: 800.0 },
        Point { x: 80.0, y: 1500.0 },
    ];
    // Its words are rotated too: tall boxes 120 long and 20 across, which
    // count for the percentile at their 20 across the text, not at the 120
    // of their boxes.
    margin.words = (0..5)
        .map(|i| rotated_word("word", 60.0, 800.0 + 140.0 * f64::from(i), 120.0, 20.0))
        .collect();
    paint(&mut canvas, &lines);
    // Faint but real ink in the margin, not as dark as the body.
    canvas.fill(60..80, 800..1500, 120);
    lines.push(margin);
    let page = vision(&canvas, lines);
    let plan = plan(&canvas.image(), &page, &policy(true, 0)).unwrap();
    let rows = as_ranges(&plan.shape.rows);
    let cols = as_ranges(&plan.shape.cols);
    assert!(
        (800..1500).all(|y| rows.iter().any(|r| r.contains(&y))),
        "{rows:?}"
    );
    assert!(
        (60..80).all(|x| cols.iter().any(|r| r.contains(&x))),
        "{cols:?}"
    );
    // Vision's box of the margin line is grown by 50 (a quarter of its
    // 200-capped box height) and protects the columns that far, and the
    // page's own margin of one line comes before it.
    assert_eq!(cols.first().map(|r| r.start), Some(0));
    assert!(
        (10..130).all(|x| cols.iter().any(|r| r.contains(&x))),
        "{cols:?}"
    );
    // The blank columns between the margin text and the body (from 130 to
    // 895) are shrunk to two lines, 40.
    let between = cols
        .iter()
        .map(|r| r.clone().filter(|&x| (130..895).contains(&x)).count())
        .sum::<usize>();
    assert_eq!(between, 40, "{cols:?}");
}

#[test]
fn the_plan_never_drops_a_row_or_column_of_ink_or_of_a_line_box() {
    let (mut canvas, page) = page_with_footer();
    canvas.fill(1500..1700, 1200..1300, 200);
    canvas.fill(100..103, 2000..2050, 20);
    let image = canvas.image();
    let spans = line_spans(&page, canvas.width, canvas.height);
    let ink = ink_flags(&image, &spans);
    let kept = compact(&ink, text_height(&page).unwrap()).unwrap();
    assert!(keeps_all_ink(&ink, &kept));
    // The same holds for the shape a plan returns.
    let plan = plan(&image, &page, &policy(true, 16)).unwrap();
    let as_kept = Kept {
        rows: as_ranges(&plan.shape.rows),
        cols: as_ranges(&plan.shape.cols),
    };
    assert!(keeps_all_ink(&ink, &as_kept));
    // The ranges are in order and do not touch (touching ones are joined).
    for ranges in [&as_kept.rows, &as_kept.cols] {
        assert!(ranges.windows(2).all(|w| w[0].end < w[1].start));
    }
    for span in &spans {
        assert!((span.y0..span.y1).all(|y| as_kept.rows.iter().any(|r| r.contains(&y))));
        assert!((span.x0..span.x1).all(|x| as_kept.cols.iter().any(|r| r.contains(&x))));
    }
}

#[test]
fn the_grid_fits_the_budget() {
    let (canvas, page) = page_with_footer();
    let small = PagePolicy {
        compact: true,
        glyph_px: 0,
        max_pixels: 300_000,
    };
    let plan = plan(&canvas.image(), &page, &small).unwrap();
    let pixels = plan.shape.width as usize * plan.shape.height as usize;
    assert!((MIN_PIXELS..=300_000).contains(&pixels), "{pixels}");
    // A budget below the model's minimum has no exact grid.
    let tiny = PagePolicy {
        max_pixels: 100_000,
        ..small
    };
    assert_eq!(
        super::plan(&canvas.image(), &page, &tiny),
        Err(Reason::BadGrid)
    );
}

#[test]
fn an_outcome_says_what_was_done_without_text() {
    let (canvas, page) = page_with_footer();
    let reshaped = Outcome::Reshaped(
        plan(&canvas.image(), &page, &policy(true, 16))
            .unwrap()
            .report,
    );
    let text = reshaped.to_string();
    for part in [
        "kept",
        "% of the area",
        "smallest print 20.0 px",
        "scale",
        "grid",
    ] {
        assert!(text.contains(part), "{part}: {text}");
    }
    let left = Outcome::AsScanned(Reason::FewWords { words: 3 }).to_string();
    assert!(left.starts_with("left as scanned: only 3 words"), "{left}");
    for reason in [
        Reason::NoVision,
        Reason::SizeMismatch,
        Reason::DarkPage { median: 7 },
        Reason::NoWords,
        Reason::NoLineHeight,
        Reason::BadGrid,
        Reason::NoGain {
            kept: Some(0.95),
            scaling: NoScaling::NotAsked,
        },
        Reason::NoGain {
            kept: None,
            scaling: NoScaling::NoShrink,
        },
        Reason::NoGain {
            kept: Some(0.95),
            scaling: NoScaling::SamePixelLimit,
        },
        Reason::Turned { orientation: 6 },
        Reason::TooLarge { mebibytes: 600 },
        Reason::Failed,
    ] {
        assert!(!Outcome::AsScanned(reason).to_string().is_empty());
    }
}
