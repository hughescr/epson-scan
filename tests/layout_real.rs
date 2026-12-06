//! Layout grouping on the line boxes of a synthetic one-page typed letter.
//!
//! The fixture (`tests/fixtures/layout/letter.txt`) holds numbers only: the
//! page size and one box per OCR line, in Vision's order. Line indices below
//! are positions in that file.

use scand::layout::{Layout, Options, PageSize, Rect, group_lines};

const FIXTURE: &str = include_str!("fixtures/layout/letter.txt");

fn load() -> (PageSize, Vec<Rect>) {
    let mut rows = FIXTURE
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            l.split_whitespace()
                .map(|v| v.parse::<f64>().expect("fixture holds only numbers"))
                .collect::<Vec<f64>>()
        });
    let size = rows.next().expect("page size row");
    let page = PageSize {
        width: size[0],
        height: size[1],
    };
    let lines = rows.map(|v| Rect::new(v[0], v[1], v[2], v[3])).collect();
    (page, lines)
}

fn run() -> (Vec<Rect>, Layout) {
    let (page, lines) = load();
    let layout = group_lines(&lines, page, &Options::default());
    (lines, layout)
}

#[test]
fn layout_real_letter_blocks_and_reading_order() {
    let (lines, layout) = run();
    assert_eq!(lines.len(), 36);

    let expected: Vec<(&str, Vec<usize>)> = vec![
        // Sender heading at the top left: a small line and the logo line,
        // which share a row but are stacked (they overlap horizontally by
        // 377 of the small line's 380 px): the small line, which is higher,
        // first, then the logo line, although the logo line starts further
        // left.
        ("sender heading", vec![0, 1]),
        // The one-row address fragment at the left, in two OCR fragments.
        ("left address fragment", vec![2, 3]),
        // Reference block at the top right: five OCR lines in three rows.
        ("right reference block", vec![4, 5, 6, 7, 8]),
        // Its last two lines, staggered right of the line above them: they
        // touch it end to end without overlapping, so the rule does not join
        // them. Same column, and read right after the block above.
        ("right reference block tail", vec![9, 10]),
        // Recipient address: three rows, the last in two OCR fragments.
        ("recipient address", vec![11, 12, 13, 14]),
        // A short number alone in the left margin.
        ("margin number", vec![15]),
        // Two lines of identification labels and values.
        ("identification lines", vec![16, 17]),
        // A single centred line after a blank line.
        ("form line", vec![18]),
        // Greeting line.
        ("greeting", vec![19]),
        // One-line opening paragraph.
        ("body paragraph 1", vec![20]),
        // Nine-line paragraph.
        ("body paragraph 2", (21..=29).collect()),
        // Two-line hanging bullet.
        ("body paragraph 3", vec![30, 31]),
        ("body paragraph 4", vec![32, 33]),
        ("body paragraph 5", vec![34, 35]),
    ];
    let got: Vec<Vec<usize>> = layout.blocks.iter().map(|b| b.lines.clone()).collect();
    let want: Vec<Vec<usize>> = expected.iter().map(|(_, v)| v.clone()).collect();
    assert_eq!(got, want, "blocks differ; expected, in order: {expected:?}");
}

#[test]
fn layout_real_letter_never_mixes_left_and_right_columns() {
    let (lines, layout) = run();
    assert!(layout.blocks.len() > 1);
    // The reference block starts right of x = 1400; everything else that sits
    // in the top band (y < 450) starts left of x = 1000.
    let is_right = |i: usize| lines[i].x > 1400.0 && lines[i].y < 450.0;
    for block in &layout.blocks {
        let right = block.lines.iter().filter(|&&i| is_right(i)).count();
        assert!(
            right == 0 || right == block.lines.len(),
            "block mixes columns: {block:?}"
        );
    }
}

#[test]
fn layout_real_letter_flattened_order_is_a_permutation_with_contiguous_ranges() {
    let (lines, layout) = run();
    let mut seen = layout.order.clone();
    seen.sort_unstable();
    assert_eq!(seen, (0..lines.len()).collect::<Vec<_>>());
    let mut next = 0;
    for block in &layout.blocks {
        assert_eq!(block.range.start, next);
        assert_eq!(&layout.order[block.range.clone()], block.lines.as_slice());
        next = block.range.end;
    }
    assert_eq!(next, lines.len());
}
