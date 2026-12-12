//! Tests for the layout module: synthetic pages built from plain rectangles
//! (every line is 20 px high, so the median line height is 20 and the default
//! thresholds are: vertical gap < 16, side-by-side gap <= 40, alignment
//! tolerance 10), invariants over a deterministic random generator, and the
//! reading-order cut on its own.

use super::*;

const PAGE: PageSize = PageSize {
    width: 1000.0,
    height: 1400.0,
};

/// A small count as a coordinate multiplier.
fn f(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(0))
}

fn r(x: f64, y: f64, w: f64) -> Rect {
    Rect::new(x, y, w, 20.0)
}

fn run(lines: &[Rect]) -> Layout {
    group_lines(lines, PAGE, &Options::default())
}

fn block_lines(layout: &Layout) -> Vec<Vec<usize>> {
    layout.blocks.iter().map(|b| b.lines.clone()).collect()
}

/// Rectangles of the lines in flattened reading order.
fn flat_rects(lines: &[Rect], layout: &Layout) -> Vec<Rect> {
    layout.order.iter().map(|&i| lines[i]).collect()
}

/// Appends a left-aligned paragraph, 24 px line pitch, and returns the y at
/// which the next paragraph starts (a 30 px gap below this one).
fn paragraph(lines: &mut Vec<Rect>, x: f64, y: f64, widths: &[f64]) -> f64 {
    let mut y = y;
    for &w in widths {
        lines.push(r(x, y, w));
        y += 24.0;
    }
    y - 24.0 + 20.0 + 30.0
}

// ---- group 1: synthetic layouts ----------------------------------------

#[test]
fn layout_single_column_of_paragraphs() {
    let mut lines = Vec::new();
    let y = paragraph(&mut lines, 100.0, 100.0, &[700.0, 720.0, 650.0]);
    let y = paragraph(&mut lines, 100.0, y, &[600.0, 400.0]);
    paragraph(&mut lines, 100.0, y, &[720.0, 700.0, 710.0, 300.0]);
    let layout = run(&lines);
    assert_eq!(
        block_lines(&layout),
        vec![vec![0, 1, 2], vec![3, 4], vec![5, 6, 7, 8]]
    );
    assert_eq!(layout.order, (0..9).collect::<Vec<_>>());
    let ranges: Vec<_> = layout.blocks.iter().map(|b| b.range.clone()).collect();
    assert_eq!(ranges, vec![0..3, 3..5, 5..9]);
    assert_eq!(
        layout.blocks[0].bounds,
        Rect::new(100.0, 100.0, 720.0, 68.0)
    );
}

#[test]
fn layout_two_columns_side_by_side_are_read_one_after_the_other() {
    let left = [300.0, 280.0, 300.0, 250.0, 300.0, 290.0];
    let right = [300.0, 300.0, 270.0, 300.0, 210.0, 300.0];
    let mut lines = Vec::new();
    for k in 0..6 {
        let y = 100.0 + 24.0 * f(k);
        lines.push(r(100.0, y, left[k]));
        lines.push(r(500.0, y, right[k]));
    }
    let layout = run(&lines);
    assert_eq!(
        block_lines(&layout),
        vec![vec![0, 2, 4, 6, 8, 10], vec![1, 3, 5, 7, 9, 11]]
    );
    assert_eq!(layout.order, vec![0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]);
}

/// A letter head: full-width title, a left block (one of its rows broken
/// into two fragments) and a right block at the same height, then two
/// full-width body paragraphs. Input order is top to bottom, left to right,
/// as OCR emits it.
fn letter_head() -> Vec<Rect> {
    vec![
        r(100.0, 50.0, 800.0),  // 0 title
        r(100.0, 130.0, 250.0), // 1 left, row 0
        r(600.0, 130.0, 300.0), // 2 right, row 0
        r(100.0, 154.0, 140.0), // 3 left, row 1, fragment a
        r(260.0, 154.0, 90.0),  // 4 left, row 1, fragment b (gap 20)
        r(600.0, 154.0, 280.0), // 5 right, row 1
        r(100.0, 178.0, 230.0), // 6 left, row 2
        r(600.0, 178.0, 300.0), // 7 right, row 2
        r(600.0, 202.0, 200.0), // 8 right, row 3
        r(100.0, 300.0, 800.0), // 9 body 1
        r(100.0, 324.0, 760.0), // 10 body 1
        r(100.0, 374.0, 800.0), // 11 body 2
        r(100.0, 398.0, 790.0), // 12 body 2
        r(100.0, 422.0, 300.0), // 13 body 2
    ]
}

const LETTER_HEAD_BLOCKS: [&[usize]; 5] =
    [&[0], &[1, 3, 4, 6], &[2, 5, 7, 8], &[9, 10], &[11, 12, 13]];

fn assert_letter_head(layout: &Layout) {
    let got = block_lines(layout);
    let want: Vec<Vec<usize>> = LETTER_HEAD_BLOCKS.iter().map(|b| b.to_vec()).collect();
    assert_eq!(got, want);
    assert_eq!(
        layout.order,
        vec![0, 1, 3, 4, 6, 2, 5, 7, 8, 9, 10, 11, 12, 13]
    );
}

#[test]
fn layout_letter_head_title_then_left_then_right_then_body() {
    let layout = run(&letter_head());
    assert_letter_head(&layout);
    assert_eq!(
        layout.blocks[1].bounds,
        Rect::new(100.0, 130.0, 250.0, 68.0)
    );
    let ranges: Vec<_> = layout.blocks.iter().map(|b| b.range.clone()).collect();
    assert_eq!(ranges, vec![0..1, 1..5, 5..9, 9..11, 11..14]);
}

#[test]
fn layout_three_column_row() {
    let mut lines = Vec::new();
    for row in 0..3 {
        for col in 0..3 {
            let w = if row == 1 { 200.0 } else { 260.0 };
            lines.push(r(50.0 + 320.0 * f(col), 100.0 + 24.0 * f(row), w));
        }
    }
    let layout = run(&lines);
    assert_eq!(
        block_lines(&layout),
        vec![vec![0, 3, 6], vec![1, 4, 7], vec![2, 5, 8]]
    );
    assert_eq!(layout.order, vec![0, 3, 6, 1, 4, 7, 2, 5, 8]);
}

#[test]
fn b1_stacked_lines_in_one_row_are_listed_top_first_whatever_their_left_edges() {
    // Index 0 is the lower line and starts further left (90 against 100);
    // they share 190 of the narrower's 200 px, and 12 of 20 px of height, so
    // they sit on one row and are stacked, not side by side.
    let lines = [
        Rect::new(90.0, 108.0, 300.0, 20.0),
        Rect::new(100.0, 100.0, 200.0, 20.0),
    ];
    let layout = run(&lines);
    assert_eq!(block_lines(&layout), vec![vec![1, 0]]);
    assert_eq!(layout.order, vec![1, 0]);
}

#[test]
fn b1_a_column_of_three_stacked_lines_is_read_top_to_bottom() {
    let lines = [
        Rect::new(80.0, 114.0, 300.0, 20.0),
        Rect::new(100.0, 100.0, 260.0, 20.0),
        Rect::new(90.0, 107.0, 280.0, 20.0),
    ];
    let layout = run(&lines);
    assert_eq!(layout.order, vec![1, 2, 0]);
}

#[test]
fn b1_lines_side_by_side_stay_left_to_right_even_when_the_right_one_is_higher() {
    // Same row, no horizontal overlap: not stacked.
    let lines = [
        Rect::new(100.0, 108.0, 100.0, 20.0),
        Rect::new(220.0, 100.0, 100.0, 20.0),
    ];
    let layout = run(&lines);
    assert_eq!(layout.order, vec![0, 1]);
}

#[test]
fn b1_an_overlap_of_exactly_half_the_narrower_is_not_stacked() {
    // The narrower line (100 px) overlaps the other by 50 px: not more than
    // half, so the order is by left edge.
    let lines = [
        Rect::new(100.0, 108.0, 150.0, 20.0),
        Rect::new(200.0, 100.0, 100.0, 20.0),
    ];
    let layout = run(&lines);
    assert_eq!(layout.order, vec![0, 1]);
    // A pixel more is stacked, and the higher line comes first.
    let lines = [
        Rect::new(100.0, 108.0, 151.0, 20.0),
        Rect::new(200.0, 100.0, 100.0, 20.0),
    ];
    let layout = run(&lines);
    assert_eq!(layout.order, vec![1, 0]);
}

#[test]
fn layout_right_aligned_block_with_ragged_left_edge() {
    let widths = [300.0, 120.0, 250.0, 40.0, 200.0];
    let mut lines: Vec<Rect> = widths
        .iter()
        .enumerate()
        .map(|(k, &w)| r(600.0 - w, 100.0 + 24.0 * f(k), w))
        .collect();
    // A 4 px wide mark whose right edge is 7 px past the others: it does not
    // overlap the line above it, so only the right-alignment rule joins it.
    lines.push(r(603.0, 220.0, 4.0));
    let layout = run(&lines);
    assert_eq!(block_lines(&layout), vec![vec![0, 1, 2, 3, 4, 5]]);
    assert_eq!(
        layout.blocks[0].bounds,
        Rect::new(300.0, 100.0, 307.0, 140.0)
    );
}

#[test]
fn layout_left_alignment_joins_a_tiny_line_only_within_tolerance() {
    let lines = vec![
        r(100.0, 100.0, 300.0),
        r(95.0, 124.0, 3.0), // left edge 5 px off, no overlap: joined
        r(78.0, 148.0, 3.0), // left edge 22 px off, no overlap: not joined
    ];
    let layout = run(&lines);
    assert_eq!(block_lines(&layout), vec![vec![0, 1], vec![2]]);
}

/// Table-like grid: 4 rows by 3 columns of short cells, row-major indices.
fn grid(column_x: [f64; 3]) -> Vec<Rect> {
    let mut lines = Vec::new();
    for row in 0..4 {
        for &x in &column_x {
            lines.push(Rect::new(x, 100.0 + 30.0 * f64::from(row), 60.0, 20.0));
        }
    }
    lines
}

fn assert_is_permutation(layout: &Layout, n: usize) {
    let mut seen = layout.order.clone();
    seen.sort_unstable();
    assert_eq!(seen, (0..n).collect::<Vec<_>>());
}

#[test]
fn layout_table_grid_places_every_cell_once() {
    // Only the permutation is asserted; the orders below are what results and
    // are documented in the module docs.
    //
    // Column gaps of 140 px (more than twice the line height): one block per
    // column, read down the first column, then the second, then the third:
    // [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11] with row-major cell numbers.
    let wide = grid([100.0, 300.0, 500.0]);
    let layout = run(&wide);
    assert_is_permutation(&layout, wide.len());
    // Column gaps of 20 px (within the side-by-side limit) but the outer
    // columns 100 px apart: the first two columns merge into one block read
    // row by row, and the veto keeps the third column a block of its own:
    // [0, 1, 3, 4, 6, 7, 9, 10, 2, 5, 8, 11].
    let tight = grid([100.0, 180.0, 260.0]);
    let layout = run(&tight);
    assert_is_permutation(&layout, tight.len());
}

#[test]
fn layout_tilted_page_gives_the_same_blocks() {
    let lines = letter_head();
    for degrees in [1.5, -1.5, 0.75] {
        let layout = run(&rotated(&lines, degrees));
        assert_letter_head(&layout);
    }
}

/// Rotates the rectangles' centres about the page centre; sizes are kept.
fn rotated(lines: &[Rect], degrees: f64) -> Vec<Rect> {
    let (sin, cos) = degrees.to_radians().sin_cos();
    let (cx, cy) = (PAGE.width / 2.0, PAGE.height / 2.0);
    lines
        .iter()
        .map(|l| {
            let dx = l.x + l.width / 2.0 - cx;
            let dy = l.y + l.height / 2.0 - cy;
            let x = cx + dx * cos - dy * sin;
            let y = cy + dx * sin + dy * cos;
            Rect::new(x - l.width / 2.0, y - l.height / 2.0, l.width, l.height)
        })
        .collect()
}

#[test]
fn layout_paragraph_break_starts_a_new_block() {
    // Gap of 15 px joins, gap of 17 px splits (limit is 0.8 x 20 = 16).
    let joined = run(&[r(100.0, 100.0, 300.0), r(100.0, 135.0, 300.0)]);
    assert_eq!(block_lines(&joined), vec![vec![0, 1]]);
    let split = run(&[r(100.0, 100.0, 300.0), r(100.0, 137.0, 300.0)]);
    assert_eq!(block_lines(&split), vec![vec![0], vec![1]]);
}

#[test]
fn layout_same_height_fragments_join_only_within_the_gap_limit() {
    let near = run(&[r(100.0, 100.0, 200.0), r(340.0, 103.0, 100.0)]); // gap 40
    assert_eq!(block_lines(&near), vec![vec![0, 1]]);
    let far = run(&[r(100.0, 100.0, 200.0), r(341.0, 100.0, 100.0)]); // gap 41
    assert_eq!(block_lines(&far), vec![vec![0], vec![1]]);
}

#[test]
fn layout_a_title_touching_both_columns_never_joins_the_columns() {
    let mut lines = vec![r(100.0, 100.0, 800.0)];
    for k in 0..3 {
        let y = 130.0 + 24.0 * f64::from(k);
        lines.push(r(100.0, y, 250.0));
        lines.push(r(600.0, y, 250.0));
    }
    let layout = run(&lines);
    assert_is_permutation(&layout, lines.len());
    for block in &layout.blocks {
        let has_left = block.lines.iter().any(|&i| i > 0 && i % 2 == 1);
        let has_right = block.lines.iter().any(|&i| i > 0 && i % 2 == 0);
        assert!(!(has_left && has_right), "block mixes columns: {block:?}");
    }
}

#[test]
fn layout_input_order_does_not_change_the_result() {
    let lines = letter_head();
    let want = run(&lines);
    let mut rng = Rng(7);
    for _ in 0..20 {
        let mut perm: Vec<usize> = (0..lines.len()).collect();
        shuffle(&mut perm, &mut rng);
        let shuffled: Vec<Rect> = perm.iter().map(|&i| lines[i]).collect();
        let got = run(&shuffled);
        // Indices refer to the shuffled input; map them back.
        let back: Vec<usize> = got.order.iter().map(|&i| perm[i]).collect();
        assert_eq!(back, want.order);
        let back_blocks: Vec<Vec<usize>> = got
            .blocks
            .iter()
            .map(|b| b.lines.iter().map(|&i| perm[i]).collect())
            .collect();
        assert_eq!(back_blocks, block_lines(&want));
    }
}

// ---- group 2: odd input never panics ----------------------------------------

#[test]
fn layout_empty_page_and_single_line() {
    let empty = run(&[]);
    assert_eq!(empty, Layout::default());

    let one = run(&[r(10.0, 10.0, 50.0)]);
    assert_eq!(block_lines(&one), vec![vec![0]]);
    assert_eq!(one.order, vec![0]);
    assert_eq!(one.blocks[0].range, 0..1);
}

#[test]
fn layout_identical_rectangles_form_one_block() {
    let lines = vec![r(100.0, 100.0, 300.0); 3];
    let layout = run(&lines);
    assert_eq!(block_lines(&layout), vec![vec![0, 1, 2]]);
}

#[test]
fn layout_zero_size_rectangles_are_kept() {
    let lines = vec![
        Rect::new(10.0, 10.0, 0.0, 0.0),
        Rect::new(10.0, 10.0, 0.0, 0.0),
        Rect::new(500.0, 500.0, 0.0, 20.0),
        Rect::new(600.0, 500.0, 30.0, 0.0),
    ];
    let layout = run(&lines);
    assert_is_permutation(&layout, lines.len());
    // Also when nothing on the page has any height, and for a useless page size.
    let flat = vec![Rect::new(0.0, 0.0, 10.0, 0.0); 3];
    let layout = group_lines(
        &flat,
        PageSize {
            width: 0.0,
            height: f64::NAN,
        },
        &Options::default(),
    );
    assert_is_permutation(&layout, 3);
}

#[test]
fn layout_non_finite_rectangles_become_singleton_blocks_at_the_end() {
    let lines = vec![
        Rect::new(f64::NAN, 10.0, 50.0, 20.0),
        r(100.0, 100.0, 300.0),
        Rect::new(0.0, 0.0, f64::INFINITY, 20.0),
        r(100.0, 124.0, 300.0),
        Rect::new(f64::MAX, f64::MAX, f64::MAX, f64::MAX),
    ];
    let layout = run(&lines);
    assert_eq!(
        block_lines(&layout),
        vec![vec![1, 3], vec![0], vec![2], vec![4]]
    );
    assert_eq!(layout.order, vec![1, 3, 0, 2, 4]);
}

#[test]
fn layout_negative_sizes_are_normalised() {
    let a = run(&[Rect::new(100.0, 120.0, -300.0, -20.0)]);
    let b = run(&[Rect::new(-200.0, 100.0, 300.0, 20.0)]);
    assert_eq!(a.blocks[0].bounds, b.blocks[0].bounds);
    assert_eq!(a.blocks[0].bounds, Rect::new(-200.0, 100.0, 300.0, 20.0));
}

#[test]
fn layout_non_finite_options_do_not_panic() {
    let lines = letter_head();
    let options = Options {
        vertical_gap_factor: f64::NAN,
        overlap_fraction: f64::INFINITY,
        align_tolerance_factor: f64::NEG_INFINITY,
        row_overlap_fraction: f64::NAN,
        side_by_side_gap_factor: f64::NAN,
    };
    let layout = group_lines(&lines, PAGE, &options);
    assert_is_permutation(&layout, lines.len());
}

#[test]
fn layout_default_options() {
    let o = Options::default();
    assert_eq!(o.vertical_gap_factor, 0.8);
    assert_eq!(o.overlap_fraction, 0.3);
    assert_eq!(o.side_by_side_gap_factor, 2.0);
    assert_eq!(o.row_overlap_fraction, 0.5);
    assert_eq!(o.align_tolerance_factor, 0.5);
}

// ---- group 3: word spans for the correction step ----------------------------

#[test]
fn layout_word_spans_follow_the_flattened_order() {
    let lines = vec![
        r(100.0, 100.0, 300.0), // 0, left, 3 words
        r(500.0, 100.0, 300.0), // 1, right, 2 words
        r(100.0, 124.0, 300.0), // 2, left, 4 words
        r(500.0, 124.0, 300.0), // 3, right, 5 words
    ];
    let layout = run(&lines);
    assert_eq!(layout.order, vec![0, 2, 1, 3]);
    let spans = layout.word_spans(&[3, 2, 4, 5]);
    assert_eq!(spans, vec![0..7, 7..14]);
    // Missing counts are zero words.
    assert_eq!(layout.word_spans(&[3]), vec![0..3, 3..3]);
}

#[test]
fn layout_line_ranges_follow_the_flattened_order() {
    let lines = vec![
        r(100.0, 100.0, 300.0), // 0, left, 3 words
        r(500.0, 100.0, 300.0), // 1, right, 2 words
        r(100.0, 124.0, 300.0), // 2, left, 4 words
        r(500.0, 124.0, 300.0), // 3, right, 5 words
    ];
    let layout = run(&lines);
    let (words, blocks) = layout.line_ranges(&[3, 2, 4, 5]);
    // Lines in the order 0, 2, 1, 3; blocks of two lines each.
    assert_eq!(words, vec![0..3, 3..7, 7..9, 9..14]);
    assert_eq!(blocks, vec![0..2, 2..4]);
    // The blocks' word ranges are the word spans.
    let spans: Vec<_> = blocks
        .iter()
        .map(|b| words[b.start].start..words[b.end - 1].end)
        .collect();
    assert_eq!(spans, layout.word_spans(&[3, 2, 4, 5]));
    // Missing counts are zero words.
    assert_eq!(layout.line_ranges(&[3]).0, vec![0..3, 3..3, 3..3, 3..3]);
}

#[test]
fn layout_word_counts_that_do_not_fit_a_usize_are_capped_not_a_panic() {
    let lines = vec![
        r(100.0, 100.0, 300.0),
        r(500.0, 100.0, 300.0),
        r(100.0, 124.0, 300.0),
        r(500.0, 124.0, 300.0),
    ];
    let layout = run(&lines);
    let max = usize::MAX;
    // Lines in the order 0, 2, 1, 3: the total is at the cap after two.
    let counts = [max - 1, 7, 5, max];
    assert_eq!(layout.word_spans(&counts), vec![0..max, max..max]);
    let (words, blocks) = layout.line_ranges(&counts);
    assert_eq!(words, vec![0..max - 1, max - 1..max, max..max, max..max]);
    assert_eq!(blocks, vec![0..2, 2..4]);
}

// ---- group 4: invariants over random rectangles ---------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % u64::try_from(n).unwrap_or(1)).unwrap_or(0)
    }

    fn float(&mut self, lo: f64, hi: f64) -> f64 {
        let unit = f64::from(u32::try_from(self.next() >> 32).unwrap_or(0)) / 4_294_967_296.0;
        lo + (hi - lo) * unit
    }
}

fn shuffle<T>(items: &mut [T], rng: &mut Rng) {
    for i in (1..items.len()).rev() {
        items.swap(i, rng.below(i + 1));
    }
}

fn random_lines(seed: u64) -> Vec<Rect> {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let anchors = [
        rng.float(20.0, 200.0),
        rng.float(300.0, 500.0),
        rng.float(600.0, 800.0),
    ];
    let n = 1 + rng.below(80);
    let mut lines: Vec<Rect> = Vec::with_capacity(n);
    for _ in 0..n {
        if !lines.is_empty() && rng.below(12) == 0 {
            let copy = lines[rng.below(lines.len())];
            lines.push(copy); // identical rectangle
            continue;
        }
        let x = if rng.below(10) < 7 {
            anchors[rng.below(3)] + rng.float(-3.0, 3.0)
        } else {
            rng.float(0.0, 900.0)
        };
        let y = if rng.below(2) == 0 {
            24.0 * f(rng.below(55)) + rng.float(-2.0, 2.0)
        } else {
            rng.float(0.0, 1300.0)
        };
        lines.push(Rect::new(
            x,
            y,
            rng.float(20.0, 400.0),
            rng.float(16.0, 26.0),
        ));
    }
    lines
}

fn assert_invariants(lines: &[Rect], layout: &Layout) {
    // Every line in exactly one block and exactly once in the flattened order.
    let n = lines.len();
    let mut in_blocks: Vec<usize> = layout.blocks.iter().flat_map(|b| b.lines.clone()).collect();
    in_blocks.sort_unstable();
    assert_eq!(in_blocks, (0..n).collect::<Vec<_>>());
    assert_is_permutation(layout, n);
    // Block ranges are contiguous, disjoint, in order, and cover the order,
    // and each is exactly its block's lines.
    let mut next = 0;
    for block in &layout.blocks {
        assert_eq!(block.range.start, next);
        assert_eq!(block.range.len(), block.lines.len());
        assert_eq!(&layout.order[block.range.clone()], block.lines.as_slice());
        next = block.range.end;
    }
    assert_eq!(next, n);
    // A block's bounds contain its lines.
    for block in &layout.blocks {
        for &i in &block.lines {
            let l = lines[i];
            let b = block.bounds;
            let eps = 1e-9;
            assert!(b.x <= l.x + eps && b.y <= l.y + eps);
            assert!(l.x + l.width <= b.x + b.width + eps);
            assert!(l.y + l.height <= b.y + b.height + eps);
        }
    }
    // Side-by-side lines far apart are never in one block.
    let boxes: Vec<_> = lines.iter().filter_map(|l| Bounds::from_rect(*l)).collect();
    let options = Options::default();
    let median = group::median_height(&boxes, PAGE);
    for block in &layout.blocks {
        for (a, &i) in block.lines.iter().enumerate() {
            for &j in &block.lines[a + 1..] {
                assert!(
                    !group::never_together(&boxes[i], &boxes[j], median, &options),
                    "lines {i} and {j} are side by side but share a block"
                );
            }
        }
    }
}

#[test]
fn layout_random_pages_keep_every_line_once() {
    for seed in 0..300 {
        let lines = random_lines(seed);
        let layout = run(&lines);
        assert_invariants(&lines, &layout);
        assert_eq!(layout, run(&lines), "seed {seed} is not deterministic");
    }
}

#[test]
fn layout_random_pages_do_not_depend_on_input_order() {
    for seed in 0..300 {
        let lines = random_lines(seed);
        let want = run(&lines);
        let mut rng = Rng(seed + 1000);
        let mut perm: Vec<usize> = (0..lines.len()).collect();
        shuffle(&mut perm, &mut rng);
        let shuffled: Vec<Rect> = perm.iter().map(|&i| lines[i]).collect();
        let got = run(&shuffled);
        assert_eq!(
            flat_rects(&shuffled, &got),
            flat_rects(&lines, &want),
            "seed {seed}: reading order changed with input order"
        );
        assert_eq!(got.blocks.len(), want.blocks.len(), "seed {seed}");
        for (g, w) in got.blocks.iter().zip(&want.blocks) {
            assert_eq!(g.bounds, w.bounds, "seed {seed}");
            assert_eq!(g.range, w.range, "seed {seed}");
        }
    }
}

// ---- group 5: reading order of blocks -----------------------------------

fn order_of(rects: &[Rect]) -> Vec<usize> {
    let boxes: Vec<Bounds> = rects.iter().filter_map(|r| Bounds::from_rect(*r)).collect();
    order::reading_order(&boxes)
}

fn block(x: f64, y: f64, w: f64, h: f64) -> Rect {
    Rect::new(x, y, w, h)
}

#[test]
fn layout_order_header_then_left_then_right_then_body() {
    let rects = [
        block(100.0, 374.0, 800.0, 70.0), // 0 body 2
        block(600.0, 130.0, 300.0, 90.0), // 1 right
        block(100.0, 50.0, 800.0, 20.0),  // 2 header
        block(100.0, 300.0, 800.0, 50.0), // 3 body 1
        block(100.0, 130.0, 250.0, 70.0), // 4 left
    ];
    assert_eq!(order_of(&rects), vec![2, 4, 1, 3, 0]);
}

#[test]
fn layout_order_tie_prefers_the_horizontal_cut() {
    // 2 x 2 grid of 100 x 100 blocks with equal gaps of 10 on both axes:
    // relative gaps are equal, so the horizontal cut wins (rows first).
    let rects = [
        block(0.0, 0.0, 100.0, 100.0),     // top left
        block(110.0, 0.0, 100.0, 100.0),   // top right
        block(0.0, 110.0, 100.0, 100.0),   // bottom left
        block(110.0, 110.0, 100.0, 100.0), // bottom right
    ];
    assert_eq!(order_of(&rects), vec![0, 1, 2, 3]);
}

#[test]
fn layout_order_wider_relative_vertical_gap_wins() {
    // Vertical gap 30 of a 230 wide group (0.130) beats horizontal gap 10 of a
    // 210 high group (0.048): columns first.
    let rects = [
        block(0.0, 0.0, 100.0, 100.0),
        block(130.0, 0.0, 100.0, 100.0),
        block(0.0, 110.0, 100.0, 100.0),
        block(130.0, 110.0, 100.0, 100.0),
    ];
    assert_eq!(order_of(&rects), vec![0, 2, 1, 3]);
}

#[test]
fn layout_order_compares_gaps_relative_to_their_axis() {
    // The vertical gap is larger in pixels (10 against 9) but small against a
    // 1000 px wide group; the horizontal gap is 9 of a 99 px high group.
    let rects = [
        block(0.0, 0.0, 495.0, 45.0),
        block(505.0, 0.0, 495.0, 45.0),
        block(0.0, 54.0, 495.0, 45.0),
        block(505.0, 54.0, 495.0, 45.0),
    ];
    assert_eq!(order_of(&rects), vec![0, 1, 2, 3]);
}

#[test]
fn layout_order_without_a_clean_cut_sorts_by_top_then_left() {
    // Pinwheel: no horizontal or vertical line separates the blocks.
    let rects = [
        block(100.0, 200.0, 200.0, 100.0), // 0 bottom
        block(200.0, 0.0, 100.0, 200.0),   // 1 right
        block(0.0, 0.0, 200.0, 100.0),     // 2 top
        block(0.0, 100.0, 100.0, 200.0),   // 3 left
    ];
    assert_eq!(order_of(&rects), vec![2, 1, 3, 0]);
}

#[test]
fn layout_order_cuts_recursively() {
    // Left column of two blocks and a right column of two blocks, below a
    // header: header, left top, left bottom, right top, right bottom.
    let rects = [
        block(600.0, 200.0, 200.0, 50.0),
        block(0.0, 0.0, 800.0, 40.0),
        block(0.0, 100.0, 300.0, 50.0),
        block(600.0, 100.0, 200.0, 50.0),
        block(0.0, 200.0, 300.0, 50.0),
    ];
    assert_eq!(order_of(&rects), vec![1, 2, 4, 3, 0]);
}
