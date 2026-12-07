//! Page-layout grouping: cut a page's OCR lines into blocks, in reading order.
//!
//! Two consumers need a page's lines grouped into blocks:
//!
//! 1. **The PDF text layer.** A viewer rebuilds reading order partly from the
//!    order in which text is written. Writing lines strictly top to bottom
//!    interleaves an address block on the left with a reference block on the
//!    right at the same height, so selecting one drags in the other. Writing
//!    all lines of one block, then all of the next, avoids that.
//! 2. **Text correction.** A language model reads an image of a region and
//!    returns plain text, which is aligned to OCR words by word order (see
//!    [`correct`](crate::correct): "Classes"). A region that spans two
//!    side-by-side blocks is read straight across while OCR lists the blocks
//!    separately, and the alignment in layout order fails; such a reading
//!    can only confirm and dispute. Reading block-sized regions avoids that;
//!    [`Layout::word_spans`] turns the blocks into the `span`s a reading is
//!    anchored by, and [`Layout::line_ranges`] gives the lines and blocks the
//!    correction step looks for in a reading, once words are numbered in
//!    [`Layout::order`].
//!
//! It is pure logic: no I/O, no Vision calls. The core ([`group_lines`])
//! takes anything with a bounding box ([`LineBounds`]) and the page size, and
//! is tested on plain [`Rect`]s; [`group_page`] is the thin adapter for a
//! [`vision::Page`](crate::vision::Page).
//!
//! # Grouping rule
//!
//! Let `m` be the median line height of the page. Two lines are *directly
//! related* when one of these holds, tried in this order:
//!
//! 1. **Same row** (their vertical extents overlap by at least
//!    [`Options::row_overlap_fraction`] of the smaller height) and the
//!    horizontal gap between them is at most
//!    [`Options::side_by_side_gap_factor`] x `m`: fragments of one printed
//!    row. The overlap is a fraction of heights, not a comparison of tops, so
//!    a scan skewed by a degree or two, which puts the right fragment a few
//!    pixels higher or lower, still counts as one row. Same-row lines with a
//!    larger gap are *never* in one block (see below).
//! 2. **Vertically adjacent** (vertical gap, which is negative when the
//!    extents overlap a little, below [`Options::vertical_gap_factor`] x `m`)
//!    and either the horizontal overlap is at least
//!    [`Options::overlap_fraction`] of the narrower line's width, or the left
//!    edges, or the right edges, agree within
//!    [`Options::align_tolerance_factor`] x `m`. (Aligned edges almost always
//!    overlap as well; the alignment test exists for a line narrower than the
//!    tolerance, such as a lone mark.)
//!
//! A paragraph break, a gap of `m` or more, therefore starts a new block.
//! Blocks are the connected components of that relation, with one veto: two
//! components are not merged if any line of one and any line of the other are
//! on the same row with a horizontal gap above the limit. This keeps the
//! "never" rule true across chains. A title line that touches both of two
//! columns, for example, joins the column it is merged with first (smallest
//! vertical gap, then topmost-leftmost) and never the other.
//!
//! # Reading order
//!
//! Blocks are ordered by a recursive XY-cut on their bounding rectangles; see
//! `order` (a private module). Inside a block, lines are listed row by row from top to bottom,
//! and left to right within a row. Lines that are stacked within a row (each
//! overlapping the one before it horizontally by more than half of the
//! narrower line) are listed top first, by vertical centre, however far left
//! the lower one starts.
//!
//! # Odd input
//!
//! Nothing here panics. A line whose box has a non-finite coordinate (NaN,
//! infinity, or an edge that overflows) cannot be placed on the page: it
//! becomes a block of its own, listed after all other blocks in input order,
//! with the box as given. No line is dropped, so text that has no usable box
//! is still written, last. Boxes with a negative width or height are
//! normalised (the edges are swapped). Zero-size boxes are ordinary lines
//! (they do not count towards the median height). With no positive height on
//! the page, the median falls back to a fiftieth of the page height, or 1 px
//! if that is no use either. Identical boxes are one row and join. The
//! options are used as given; NaN or out of range values give some grouping,
//! not a panic, and are not meaningful.
//!
//! # Cost
//!
//! With `n` lines: one sort and a sweep over a sliding vertical band
//! (O(n log n + n k), `k` being the lines within about a line height plus the
//! gap limit above a line, which is a few per column); the merge veto test
//! compares each pair of lines at most once, O(n²) worst case over float
//! comparisons, far below that on real pages; the block order is
//! O(n² log n) worst case, O(n log² n) for balanced layouts. A page of a few
//! hundred lines takes microseconds.
//!
//! # Constants
//!
//! Tuned on the scanned-letter fixture (`tests/fixtures/layout/letter.txt`,
//! one page, median line height `m` = 44 px at about 300 dpi). On that page:
//!
//! - gaps between lines inside a paragraph are 2 to 15 px (up to 0.34 `m`);
//! - blank-line paragraph breaks are 52 to 59 px (1.2 to 1.3 `m`);
//! - the small sender line and the address line under the logo are 43 px apart
//!   (0.98 `m`) and must be separate blocks;
//! - same-row fragments are 10 to 78 px apart (0.2 to 1.8 `m`);
//! - the reference block at the right is 503 px (11 `m`) from the address
//!   fragment at the left.
//!
//! [`Options::vertical_gap_factor`] is the one default tuned away from the
//! specified 1.0 to 0.8: at 1.0 the 43 px gap (0.98 `m`) joins the sender
//! heading to the address line. Any value between 0.35 and 0.97 reproduces
//! the page; 0.8 leaves room for looser line spacing (a 1.5 spaced paragraph
//! has gaps of about 0.7 `m`) and for a few pixels of box noise. The other
//! constants keep their specified values, which sit well inside the clusters.
//!
//! # Known limits
//!
//! - Two lines in consecutive rows that merely touch at their ends, with no
//!   horizontal overlap and no common edge, are not related. On the fixture
//!   this splits the last two lines of the right-hand reference block (they
//!   are staggered to the right of the line above) into a block of their own,
//!   which still reads in the right order.
//! - A table of short cells: columns more than `side_by_side_gap_factor` x
//!   `m` apart become one block per column, read down each column in turn.
//!   Where adjacent columns are closer than that but the outer ones are not,
//!   the leftmost pair merges first and the veto then keeps the next column
//!   out (cells 100/180/260 px, 60 px wide, 20 px high: the first two columns
//!   are one block read row by row, the third column another). Every cell
//!   appears exactly once either way.

mod adapter;
mod group;
mod order;
#[cfg(test)]
mod tests;

use std::ops::Range;

pub use adapter::group_page;

/// An axis-aligned rectangle in pixels, origin top-left, larger `y` lower on
/// the page. Same shape as `vision::Rect`, kept separate so this module has
/// no dependency on Vision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Rect {
    /// A rectangle from its top-left corner and size.
    #[must_use]
    pub fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Anything that has a bounding box on the page.
pub trait LineBounds {
    /// The line's axis-aligned bounding box in pixels.
    fn bounds(&self) -> Rect;
}

impl LineBounds for Rect {
    fn bounds(&self) -> Rect {
        *self
    }
}

/// Page size in pixels. Used only as a fallback scale when no line has a
/// positive height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PageSize {
    pub width: f64,
    pub height: f64,
}

/// Tuning constants for [`group_lines`]. Factors are multiples of the page's
/// median line height; fractions are in `0.0..=1.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Lines are vertically adjacent when the gap between them is below this
    /// many median line heights. Default 0.8 (see the module docs).
    pub vertical_gap_factor: f64,
    /// Vertically adjacent lines are related when they overlap horizontally
    /// by at least this fraction of the narrower line's width. Default 0.3.
    pub overlap_fraction: f64,
    /// Vertically adjacent lines are also related when their left edges, or
    /// their right edges, differ by at most this many median line heights.
    /// Default 0.5.
    pub align_tolerance_factor: f64,
    /// Two lines are on one row when their vertical extents overlap by at
    /// least this fraction of the smaller height. Default 0.5.
    pub row_overlap_fraction: f64,
    /// Lines on one row with a horizontal gap above this many median line
    /// heights are never in one block; up to it they are fragments of one
    /// row. Default 2.0.
    pub side_by_side_gap_factor: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            vertical_gap_factor: 0.8,
            overlap_fraction: 0.3,
            align_tolerance_factor: 0.5,
            row_overlap_fraction: 0.5,
            side_by_side_gap_factor: 2.0,
        }
    }
}

/// One block of lines.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    /// Indices of the block's lines (positions in the input), in reading
    /// order: rows top to bottom, left to right within a row, stacked lines
    /// top first.
    pub lines: Vec<usize>,
    /// Bounding rectangle of the block's lines; for an unplaceable line (see
    /// the module docs) the line's own box, as given.
    pub bounds: Rect,
    /// Where the block's lines sit in [`Layout::order`].
    pub range: Range<usize>,
}

/// A grouped page.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Layout {
    /// Blocks in reading order.
    pub blocks: Vec<Block>,
    /// Every line index exactly once: the lines of the first block, then of
    /// the second, and so on. `blocks[b].range` is the contiguous run of
    /// `order` that holds block `b`.
    pub order: Vec<usize>,
}

impl Layout {
    /// The block ranges in units of words, for numbering the page's words in
    /// [`Layout::order`]. `word_counts[i]` is the number of words of line
    /// `i` (a missing entry counts as zero); the result has one word range
    /// per block, usable as a `span` for the correction step. A running
    /// total that would pass `usize::MAX` stays there.
    #[must_use]
    pub fn word_spans(&self, word_counts: &[usize]) -> Vec<Range<usize>> {
        let mut starts = Vec::with_capacity(self.order.len().saturating_add(1));
        let mut total = 0_usize;
        starts.push(0);
        for &line in &self.order {
            total = total.saturating_add(word_counts.get(line).copied().unwrap_or(0));
            starts.push(total);
        }
        let at = |k: usize| starts.get(k).copied().unwrap_or(total);
        self.blocks
            .iter()
            .map(|b| at(b.range.start)..at(b.range.end))
            .collect()
    }

    /// The lines and blocks the correction step works with, with the page's
    /// words numbered in [`Layout::order`]: one word range per entry of
    /// `order` (the `k`th line in reading order), and one range of those
    /// lines per block (its [`Block::range`]). `word_counts` is as for
    /// [`Layout::word_spans`], and the running total is capped the same way.
    #[must_use]
    pub fn line_ranges(&self, word_counts: &[usize]) -> (Vec<Range<usize>>, Vec<Range<usize>>) {
        let mut total = 0_usize;
        let lines = self
            .order
            .iter()
            .map(|&line| {
                let start = total;
                total = total.saturating_add(word_counts.get(line).copied().unwrap_or(0));
                start..total
            })
            .collect();
        let blocks = self.blocks.iter().map(|b| b.range.clone()).collect();
        (lines, blocks)
    }
}

/// A finite, normalised box: `left <= right`, `top <= bottom`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Bounds {
    left: f64,
    top: f64,
    right: f64,
    bottom: f64,
}

impl Bounds {
    /// `None` when any edge is not finite.
    fn from_rect(r: Rect) -> Option<Self> {
        let (x2, y2) = (r.x + r.width, r.y + r.height);
        let b = Self {
            left: r.x.min(x2),
            top: r.y.min(y2),
            right: r.x.max(x2),
            bottom: r.y.max(y2),
        };
        [b.left, b.top, b.right, b.bottom]
            .iter()
            .all(|v| v.is_finite())
            .then_some(b)
    }

    fn width(&self) -> f64 {
        self.right - self.left
    }

    fn height(&self) -> f64 {
        self.bottom - self.top
    }

    fn union(&self, o: &Self) -> Self {
        Self {
            left: self.left.min(o.left),
            top: self.top.min(o.top),
            right: self.right.max(o.right),
            bottom: self.bottom.max(o.bottom),
        }
    }

    fn to_rect(self) -> Rect {
        Rect::new(self.left, self.top, self.width(), self.height())
    }
}

/// Group lines into blocks in reading order. Line indices in the result are
/// positions in `lines`. See the module docs for the rules.
#[must_use]
pub fn group_lines<L: LineBounds>(lines: &[L], page: PageSize, options: &Options) -> Layout {
    let rects: Vec<Rect> = lines.iter().map(LineBounds::bounds).collect();
    let mut placed: Vec<usize> = Vec::with_capacity(rects.len());
    let mut boxes: Vec<Bounds> = Vec::with_capacity(rects.len());
    let mut unplaceable: Vec<usize> = Vec::new();
    for (i, r) in rects.iter().enumerate() {
        match Bounds::from_rect(*r) {
            Some(b) => {
                placed.push(i);
                boxes.push(b);
            }
            None => unplaceable.push(i),
        }
    }

    let median = group::median_height(&boxes, page);
    let components = group::components(&boxes, median, options);
    let block_lines: Vec<Vec<usize>> = components
        .iter()
        .map(|members| group::reading_lines(members, &boxes, options))
        .collect();
    let block_boxes: Vec<Bounds> = components
        .iter()
        .filter_map(|members| {
            members
                .iter()
                .filter_map(|&m| boxes.get(m))
                .copied()
                .reduce(|a, b| a.union(&b))
        })
        .collect();

    let mut layout = Layout::default();
    let mut push = |lines: Vec<usize>, bounds: Rect| {
        let start = layout.order.len();
        layout.order.extend(&lines);
        layout.blocks.push(Block {
            lines,
            bounds,
            range: start..layout.order.len(),
        });
    };
    for k in order::reading_order(&block_boxes) {
        let (Some(members), Some(bounds)) = (block_lines.get(k), block_boxes.get(k)) else {
            continue;
        };
        let original = members
            .iter()
            .filter_map(|&m| placed.get(m).copied())
            .collect();
        push(original, bounds.to_rect());
    }
    for i in unplaceable {
        if let Some(r) = rects.get(i) {
            push(vec![i], *r);
        }
    }
    layout
}
