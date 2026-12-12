//! Neighbour masks: what a block's crop must not show of other blocks.
//!
//! A block's crop is its bounds plus a margin, so it takes in whatever of the
//! page's other lines lies inside that rectangle: a column next door, a line
//! of the block above that the margin reaches, or the lines of another block
//! that sit inside the bounds of an L-shaped or nested block. A reader that
//! is shown those words reads them, and the reading then differs from
//! Vision's words for the block. The mask hides most of them: the parts of
//! the crop that are other blocks' lines, and that are not the block's own,
//! are painted over with the paper colour around them. The crop keeps its
//! size, so the reader's input limits (minimum and maximum pixels) are
//! untouched.
//!
//! Erasing the block's own ink is worse than leaving a neighbour's in view,
//! so wherever a pixel's owner is uncertain, or an input is unusual, the
//! mask leaves the pixel alone. [`block_masks`] is pure code on Vision's
//! geometry; for each block it gives the [`Run`]s (a row and a span of
//! columns, in page pixels) to paint:
//!
//! - **Painted**: another block's line ([`vision::Line::corners`], its text
//!   quadrilateral, so a skewed line covers only its text) grown by
//!   [`NEIGHBOUR_HALO`] x its height, for the ascenders, descenders and
//!   punctuation just outside Vision's tight boxes (on the synthetic pages
//!   the ink past a box is under 0.1 x the line height for nine lines in
//!   ten).
//! - **Never painted**, the block's protected zone: each of its own lines
//!   and each of their words, grown by [`OWN_HALO`] x their height; and,
//!   outside the other lines' own quadrilaterals, its lines grown by
//!   [`CONTEST_HALO`]. The gap between an own line and a neighbour's is
//!   contested (either line's ink may reach into it), so it is left alone
//!   there; only the inside of a neighbour's quadrilateral is painted that
//!   close to the block's own text, and even there not within [`OWN_HALO`].
//!   The price is that neighbour ink near the block's own lines stays.
//!
//! A shape is grown so that it never shrinks: a quadrilateral that is
//! convex with one orientation, has no straight corner and is nearly a
//! parallelogram has each edge moved out along its normal; any other usable
//! quadrilateral is replaced by its axis-aligned bounds, grown. Corners that
//! are not finite, are collinear, cross, or enclose under a pixel are not
//! used: such an own line or word is protected by its bounding box (Vision's
//! box and its corners' box together), and such a neighbour's line is not
//! painted at all. A block one of whose own lines has no usable geometry at
//! all is not masked.
//!
//! The work is bounded. Lines are indexed by bands of rows, and a block's
//! rectangle looks only at the lines of its bands whose shapes reach into it.
//! A crop's spans are counted before they are made: a block whose spans would
//! be over [`MAX_CROP_SPANS`], whose rectangle is over [`MAX_BYTES`] pixels,
//! or whose mask would take the page's masks over [`MAX_PAGE_BYTES`], gets no
//! mask (its crop is the plain crop). Rows are batch data: a shape is turned
//! into its spans for all rows it touches in one pass, and unions and
//! differences are merges over sorted runs.
//!
//! [`paint`] is the pixel step, also pure. It paints a crop's runs region by
//! region (runs that touch, 8-connected), each with the per-channel median of
//! the unpainted pixels that border the region, so a dark callout is painted
//! dark and a light page light. A region with fewer than
//! [`MIN_PAPER_SAMPLES`] border pixels, or whose border pixels do not agree
//! (under [`PAPER_AGREEMENT`] of them within [`PAPER_TOLERANCE`] luminance
//! levels of their median), is left as it is: there is no reliable paper
//! colour to paint it with.

use std::ops::Range;

use crate::imageio::PixelRect;
use crate::layout::Layout;
use crate::vision::{self, Point};

/// How far a neighbour's line is grown on every side before it is painted,
/// as a multiple of its height.
pub const NEIGHBOUR_HALO: f64 = 0.2;

/// How far the block's own lines and words are grown on every side to make
/// the zone that is never painted, as a multiple of their height.
pub const OWN_HALO: f64 = 0.15;

/// How far the block's own lines reach into the gap around a neighbour's
/// line, as a multiple of their height: outside the neighbour's own
/// quadrilateral, nothing this close to an own line is painted.
pub const CONTEST_HALO: f64 = 0.3;

/// The largest working buffer, in bytes, of a crop that is painted (its
/// pixels at their own size). A larger crop is cut unpainted, so the buffer a
/// mask needs stays bounded; [`block_masks`] gives no mask to a rectangle of
/// more pixels than this, as no crop of it could be painted.
pub const MAX_BYTES: u64 = 64 << 20;

/// The most spans one block's mask is made from (its neighbours' shapes and
/// its own protected zone, counted row by row before any is made). A block
/// over it gets no mask.
pub const MAX_CROP_SPANS: usize = 1 << 18;

/// The most bytes of runs the masks of one page keep. A block whose mask
/// would take the page over it gets no mask.
pub const MAX_PAGE_BYTES: usize = 32 << 20;

/// The fewest border pixels a painted region's paper colour is taken from.
pub const MIN_PAPER_SAMPLES: usize = 8;

/// How far, in luminance levels, a border pixel may be from the border's
/// median and still agree with it.
pub const PAPER_TOLERANCE: u8 = 24;

/// The fraction of a region's border pixels that must agree with their
/// median for the region to be painted.
pub const PAPER_AGREEMENT: f64 = 0.6;

/// The rows of one band of the line index.
const BAND_ROWS: u32 = 64;

/// How far a quadrilateral's opposite edges may differ (as vectors), as a
/// fraction of its shortest edge, for it to be grown edge by edge.
const PARALLEL_TOLERANCE: f64 = 0.1;

/// The smallest sine of a corner of a quadrilateral that is grown edge by
/// edge (corners of 30 to 150 degrees), so a moved corner stays near.
const MIN_CORNER_SINE: f64 = 0.5;

/// One horizontal run of pixels: row `y`, columns `x0..x1`, in page pixels.
/// Runs order by row, then by left edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Run {
    /// The row, from the top of the page.
    pub y: u32,
    /// The first column of the run.
    pub x0: u32,
    /// One past the last column, greater than `x0`.
    pub x1: u32,
}

type Quad = [Point; 4];

/// Left, top, right and bottom edges.
type Bounds = [f64; 4];

fn dist(a: Point, b: Point) -> f64 {
    (a.x - b.x).hypot(a.y - b.y)
}

/// The cross product of the edges `a -> b` and `b -> c`.
fn turn(a: Point, b: Point, c: Point) -> f64 {
    (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x)
}

/// The orientation (1 or -1) of `q` if it is usable: finite corners, every
/// edge over half a pixel, every corner a turn the same way (so it is convex
/// and its edges do not cross; three corners on a line are not a turn), and
/// an area of at least a pixel.
fn orientation(quad: &Quad) -> Option<f64> {
    if !quad.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
        return None;
    }
    let mut left: Option<bool> = None;
    let mut twice_area = 0.0;
    for i in 0..4 {
        let (from, at, to) = (quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]);
        let (before, after) = (dist(from, at), dist(at, to));
        if before <= 0.5 || after <= 0.5 {
            return None;
        }
        let cross = turn(from, at, to);
        // A corner whose sine is under 1e-6 is a straight line through it.
        if cross.abs() <= 1e-6 * before * after {
            return None;
        }
        let this = cross > 0.0;
        if *left.get_or_insert(this) != this {
            return None;
        }
        twice_area += from.x * at.y - at.x * from.y;
    }
    let sign = if left? { 1.0 } else { -1.0 };
    (twice_area.abs() >= 2.0).then_some(sign)
}

fn bounds_of(points: &[Point]) -> Bounds {
    points.iter().fold(
        [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ],
        |b, p| [b[0].min(p.x), b[1].min(p.y), b[2].max(p.x), b[3].max(p.y)],
    )
}

fn union(a: Bounds, b: Bounds) -> Bounds {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

/// The rectangle `b` as a quadrilateral (top-left, top-right, bottom-right,
/// bottom-left; orientation 1).
fn rect_quad(b: Bounds) -> Quad {
    [
        Point { x: b[0], y: b[1] },
        Point { x: b[2], y: b[1] },
        Point { x: b[2], y: b[3] },
        Point { x: b[0], y: b[3] },
    ]
}

/// Whether the usable `q` is nearly a parallelogram with no sharp corner.
fn near_parallelogram(q: &Quad) -> bool {
    let shortest = (0..4)
        .map(|i| dist(q[i], q[(i + 1) % 4]))
        .fold(f64::INFINITY, f64::min);
    let off = |a: Point, b: Point, c: Point, d: Point| {
        ((b.x - a.x) - (c.x - d.x)).hypot((b.y - a.y) - (c.y - d.y))
    };
    // Top against bottom, left against right, as vectors.
    let parallel = off(q[0], q[1], q[2], q[3]).max(off(q[0], q[3], q[2], q[1]))
        <= PARALLEL_TOLERANCE * shortest;
    parallel
        && (0..4).all(|i| {
            let (a, b, c) = (q[i], q[(i + 1) % 4], q[(i + 2) % 4]);
            turn(a, b, c).abs() >= MIN_CORNER_SINE * dist(a, b) * dist(b, c)
        })
}

/// The usable `q` (orientation `sign`) grown by `d` px so that it holds every
/// point within `d` of `q`: a near-parallelogram has each edge moved out by
/// `d` along its normal (the corners are where the moved edges meet); any
/// other quadrilateral becomes its bounds grown by `d`.
fn grown(quad: &Quad, sign: f64, by: f64) -> Quad {
    if !near_parallelogram(quad) {
        let b = bounds_of(quad);
        return rect_quad([b[0] - by, b[1] - by, b[2] + by, b[3] + by]);
    }
    // Each edge as a point on its moved line and its unit direction. The
    // outward normal of an edge is its direction turned against the
    // orientation.
    let edges: [(Point, Point); 4] = std::array::from_fn(|i| {
        let (start, end) = (quad[i], quad[(i + 1) % 4]);
        let length = dist(start, end);
        let along = Point {
            x: (end.x - start.x) / length,
            y: (end.y - start.y) / length,
        };
        let out = Point {
            x: sign * along.y,
            y: -sign * along.x,
        };
        (
            Point {
                x: start.x + by * out.x,
                y: start.y + by * out.y,
            },
            along,
        )
    });
    std::array::from_fn(|i| {
        let (p1, t1) = edges[(i + 3) % 4];
        let (p2, t2) = edges[i];
        // The corners are not straight (sine at least MIN_CORNER_SINE), so
        // the two moved edges meet.
        let s = ((p2.x - p1.x) * t2.y - (p2.y - p1.y) * t2.x) / (t1.x * t2.y - t1.y * t2.x);
        Point {
            x: p1.x + s * t1.x,
            y: p1.y + s * t1.y,
        }
    })
}

/// The shorter and the longer of the left and right edges of `q`: its text
/// height.
fn heights(q: &Quad) -> (f64, f64) {
    let (left, right) = (dist(q[0], q[3]), dist(q[1], q[2]));
    (left.min(right), left.max(right))
}

/// The box of an element whose corners are not usable: its axis-aligned box
/// together with its corners' box, as far as either is finite, if that has
/// some width and height.
fn fallback_box(bounds: vision::Rect, corners: &Quad) -> Option<Bounds> {
    let (x2, y2) = (bounds.x + bounds.width, bounds.y + bounds.height);
    let given = [bounds.x, bounds.y, x2, y2]
        .iter()
        .all(|v| v.is_finite())
        .then(|| {
            [
                bounds.x.min(x2),
                bounds.y.min(y2),
                bounds.x.max(x2),
                bounds.y.max(y2),
            ]
        });
    let cornered = corners
        .iter()
        .all(|p| p.x.is_finite() && p.y.is_finite())
        .then(|| bounds_of(corners));
    let b = match (given, cornered) {
        (Some(a), Some(b)) => union(a, b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => return None,
    };
    (b[2] - b[0] > 0.5 && b[3] - b[1] > 0.5).then_some(b)
}

/// The protection of an own element (a line or a word) grown by `halo` x its
/// height: its usable quadrilateral grown (never smaller than it), or its
/// [`fallback_box`] grown.
fn protection(bounds: vision::Rect, corners: &Quad, halo: f64) -> Option<Quad> {
    if let Some(sign) = orientation(corners) {
        return Some(grown(corners, sign, halo * heights(corners).1));
    }
    let b = fallback_box(bounds, corners)?;
    let d = halo * (b[3] - b[1]);
    Some(rect_quad([b[0] - d, b[1] - d, b[2] + d, b[3] + d]))
}

/// The shapes of every line of a page, made once per page.
struct Shapes {
    /// What is painted of the line where it is a neighbour (grown by
    /// [`NEIGHBOUR_HALO`]); `None` if its corners are not usable.
    foreign: Vec<Option<Quad>>,
    /// The line's own quadrilateral, where it is usable.
    core: Vec<Option<Quad>>,
    /// The never-painted zone of the line where it is the block's own
    /// ([`OWN_HALO`]); `None` if it cannot be placed.
    own: Vec<Option<Quad>>,
    /// The line's reach into a neighbour's gap ([`CONTEST_HALO`]).
    contest: Vec<Option<Quad>>,
    /// The never-painted zones of every line's words, and which are whose.
    words: Vec<Quad>,
    word_range: Vec<Range<usize>>,
    /// The bounds of all of a line's shapes.
    reach: Vec<Option<Bounds>>,
}

impl Shapes {
    fn new(page: &vision::Page) -> Self {
        let n = page.lines.len();
        let mut shapes = Self {
            foreign: Vec::with_capacity(n),
            core: Vec::with_capacity(n),
            own: Vec::with_capacity(n),
            contest: Vec::with_capacity(n),
            words: Vec::new(),
            word_range: Vec::with_capacity(n),
            reach: Vec::with_capacity(n),
        };
        for line in &page.lines {
            let sane = orientation(&line.corners).map(|s| (line.corners, s));
            let core = sane.map(|(q, _)| q);
            let foreign = sane.map(|(q, s)| grown(&q, s, NEIGHBOUR_HALO * heights(&q).0));
            let own = protection(line.bounds, &line.corners, OWN_HALO);
            let contest = protection(line.bounds, &line.corners, CONTEST_HALO);
            let start = shapes.words.len();
            shapes.words.extend(
                line.words
                    .iter()
                    .filter_map(|w| protection(w.bounds, &w.corners, OWN_HALO)),
            );
            let range = start..shapes.words.len();
            let reach = foreign
                .iter()
                .chain(&own)
                .chain(&contest)
                .chain(&shapes.words[range.clone()])
                .map(|q| bounds_of(q))
                .reduce(union);
            shapes.foreign.push(foreign);
            shapes.core.push(core);
            shapes.own.push(own);
            shapes.contest.push(contest);
            shapes.word_range.push(range);
            shapes.reach.push(reach);
        }
        shapes
    }
}

/// The lines of a page by bands of [`BAND_ROWS`] rows: the lines whose
/// shapes reach into each band.
struct BandIndex {
    /// Band `b`'s lines are `lines[starts[b]..starts[b + 1]]`.
    starts: Vec<usize>,
    lines: Vec<usize>,
}

impl BandIndex {
    fn new(reach: &[Option<Bounds>], height: u32) -> Self {
        let bands = height.div_ceil(BAND_ROWS).max(1) as usize;
        let span = |b: &Bounds| -> Option<Range<usize>> {
            let top = row_edge(b[1].floor(), height);
            let bottom = row_edge(b[3].ceil(), height);
            (top < bottom)
                .then(|| (top / BAND_ROWS) as usize..((bottom - 1) / BAND_ROWS) as usize + 1)
        };
        let mut counts = vec![0_usize; bands + 1];
        for range in reach.iter().flatten().filter_map(span) {
            for band in range {
                counts[band + 1] += 1;
            }
        }
        for b in 0..bands {
            counts[b + 1] += counts[b];
        }
        let mut fill = counts.clone();
        let mut lines = vec![0; counts[bands]];
        for (i, b) in reach.iter().enumerate() {
            if let Some(range) = b.as_ref().and_then(span) {
                for band in range {
                    lines[fill[band]] = i;
                    fill[band] += 1;
                }
            }
        }
        Self {
            starts: counts,
            lines,
        }
    }

    /// The lines of the bands that hold rows `rows`; a line may come more
    /// than once.
    fn lines_of(&self, rows: Range<u32>) -> &[usize] {
        let bands = self.starts.len() - 1;
        let first = ((rows.start / BAND_ROWS) as usize).min(bands);
        let last = (rows.end.div_ceil(BAND_ROWS) as usize).min(bands);
        &self.lines[self.starts[first]..self.starts[last.max(first)]]
    }
}

/// A float edge as a whole row inside `0..=limit`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn row_edge(value: f64, limit: u32) -> u32 {
    // `max` and `min` map a NaN to 0.
    value.max(0.0).min(f64::from(limit)) as u32
}

/// `rect` as bounds.
fn rect_bounds(rect: PixelRect) -> Bounds {
    [
        f64::from(rect.x),
        f64::from(rect.y),
        f64::from(rect.x) + f64::from(rect.width),
        f64::from(rect.y) + f64::from(rect.height),
    ]
}

fn overlaps(a: Bounds, b: Bounds) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

/// The rows of `area` whose centre line crosses `q`.
fn rows_in(q: &Quad, area: PixelRect) -> Range<u32> {
    let b = bounds_of(q);
    let bottom = u64::from(area.y) + u64::from(area.height);
    #[allow(clippy::cast_precision_loss)]
    let bottom = bottom as f64;
    let first = (b[1] - 0.5).ceil().max(f64::from(area.y));
    let last = (b[3] - 0.5).ceil().min(bottom);
    // Also empty for a NaN edge.
    if (first..last).is_empty() {
        return 0..0;
    }
    // Both are whole numbers inside `area`'s rows, so the casts are exact.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let rows = first as u32..last as u32;
    rows
}

/// The spans of `q` on the rows of `area`, appended to `out` (in row order):
/// for each row whose centre line crosses the quadrilateral, the columns
/// between the two crossings, rounded outwards and clipped to `area`.
fn spans(q: &Quad, area: PixelRect, out: &mut Vec<Run>) {
    let rows = rows_in(q, area);
    let left = f64::from(area.x);
    let right = left + f64::from(area.width);
    for y in rows {
        let yc = f64::from(y) + 0.5;
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for i in 0..4 {
            let (a, b) = (q[i], q[(i + 1) % 4]);
            if (a.y <= yc) != (b.y <= yc) {
                let x = a.x + (yc - a.y) * (b.x - a.x) / (b.y - a.y);
                lo = lo.min(x);
                hi = hi.max(x);
            }
        }
        let (x0, x1) = (lo.floor().max(left), hi.ceil().min(right));
        if x0 < x1 {
            // Whole numbers inside `area`'s columns.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            out.push(Run {
                y,
                x0: x0 as u32,
                x1: x1 as u32,
            });
        }
    }
}

/// Sort `runs` and join the runs of a row that overlap or touch, in place.
fn merge(runs: &mut Vec<Run>) {
    runs.sort_unstable();
    let mut kept = 0;
    for i in 0..runs.len() {
        let run = runs[i];
        if kept > 0 && runs[kept - 1].y == run.y && run.x0 <= runs[kept - 1].x1 {
            runs[kept - 1].x1 = runs[kept - 1].x1.max(run.x1);
        } else {
            runs[kept] = run;
            kept += 1;
        }
    }
    runs.truncate(kept);
}

/// `runs` sorted, with the runs of a row that overlap or touch joined.
#[cfg(test)]
fn merged(mut runs: Vec<Run>) -> Vec<Run> {
    merge(&mut runs);
    runs
}

/// The columns of `from` that are not in `taken` (both sorted and merged),
/// appended to `out`.
fn minus_into(from: &[Run], taken: &[Run], out: &mut Vec<Run>) {
    let mut j = 0;
    for run in from {
        // Skip what lies before this run; a taken run that reaches into the
        // next run of the row stays for it.
        while let Some(t) = taken.get(j) {
            if (t.y, t.x1) <= (run.y, run.x0) {
                j += 1;
            } else {
                break;
            }
        }
        let mut at = run.x0;
        let mut k = j;
        while let Some(t) = taken.get(k).filter(|t| t.y == run.y && t.x0 < run.x1) {
            if t.x0 > at {
                out.push(Run {
                    y: run.y,
                    x0: at,
                    x1: t.x0,
                });
            }
            at = at.max(t.x1);
            k += 1;
        }
        if at < run.x1 {
            out.push(Run {
                y: run.y,
                x0: at,
                x1: run.x1,
            });
        }
    }
}

/// The columns of `from` that are not in `taken`; both sorted and merged.
#[cfg(test)]
fn minus(from: &[Run], taken: &[Run]) -> Vec<Run> {
    let mut out = Vec::new();
    minus_into(from, taken, &mut out);
    out
}

/// The buffers of one page's masks, reused from block to block.
#[derive(Default)]
struct Work {
    candidates: Vec<usize>,
    painted: Vec<Run>,
    cores: Vec<Run>,
    spared: Vec<Run>,
    contest: Vec<Run>,
    ring: Vec<Run>,
}

/// For each of the layout's blocks (`rects` has one entry per block, as
/// [`block_rects`](super::block_rects) gives), the runs of the page that its
/// crop paints: the parts of other blocks' lines inside its rectangle that
/// are not in its protected zone (see the module docs). Sorted, merged, in
/// page pixels; empty for a block with no rectangle, for a block with no
/// neighbour inside its rectangle, and for a block that is not masked (an
/// own line that cannot be placed, or over a bound).
#[must_use]
pub fn block_masks(
    page: &vision::Page,
    layout: &Layout,
    rects: &[Option<PixelRect>],
) -> Vec<Vec<Run>> {
    let shapes = Shapes::new(page);
    let mut owner: Vec<Option<usize>> = vec![None; page.lines.len()];
    for (b, block) in layout.blocks.iter().enumerate() {
        for &line in &block.lines {
            if let Some(slot) = owner.get_mut(line) {
                *slot = Some(b);
            }
        }
    }
    let index = BandIndex::new(&shapes.reach, page.height);
    let mut seen = vec![usize::MAX; page.lines.len()];
    let mut work = Work::default();
    let mut budget = MAX_PAGE_BYTES / size_of::<Run>();
    layout
        .blocks
        .iter()
        .zip(rects)
        .enumerate()
        .map(|(b, (block, rect))| {
            let Some(rect) = *rect else {
                return Vec::new();
            };
            let page = PageParts {
                shapes: &shapes,
                owner: &owner,
                index: &index,
            };
            let mask = block_mask(&page, b, &block.lines, rect, &mut seen, &mut work, budget);
            budget -= mask.len();
            mask
        })
        .collect()
}

/// What [`block_mask`] needs of the page.
struct PageParts<'a> {
    shapes: &'a Shapes,
    owner: &'a [Option<usize>],
    index: &'a BandIndex,
}

/// The mask of block `b` (its lines `lines`, its rectangle `rect`), if it
/// takes at most `budget` runs. `seen` marks the lines already looked at for
/// this block.
fn block_mask(
    page: &PageParts<'_>,
    b: usize,
    lines: &[usize],
    rect: PixelRect,
    seen: &mut [usize],
    work: &mut Work,
    budget: usize,
) -> Vec<Run> {
    let shapes = page.shapes;
    if u64::from(rect.width) * u64::from(rect.height) > MAX_BYTES {
        return Vec::new();
    }
    // An own line that cannot be placed could be anywhere.
    if lines
        .iter()
        .any(|&i| shapes.own.get(i).is_none_or(Option::is_none))
    {
        return Vec::new();
    }
    let area = rect_bounds(rect);
    let bottom = u32::try_from(u64::from(rect.y) + u64::from(rect.height)).unwrap_or(u32::MAX);
    // The spans are counted before any is made, and the count stops as soon
    // as it is over the limit.
    let limit = MAX_CROP_SPANS.min(budget);
    let rows = |q: &Option<Quad>| q.as_ref().map_or(0, |q| rows_in(q, rect).len());
    let mut estimate = 0_usize;
    for &i in lines {
        estimate += rows(&shapes.own[i]) + rows(&shapes.contest[i]);
        estimate += shapes.words[shapes.word_range[i].clone()]
            .iter()
            .map(|q| rows_in(q, rect).len())
            .sum::<usize>();
        if estimate > limit {
            return Vec::new();
        }
    }
    work.candidates.clear();
    for &i in page.index.lines_of(rect.y..bottom) {
        if seen[i] == b || page.owner.get(i) == Some(&Some(b)) {
            continue;
        }
        seen[i] = b;
        if shapes.reach[i].is_some_and(|r| overlaps(r, area))
            && shapes.foreign[i].is_some_and(|q| overlaps(bounds_of(&q), area))
        {
            estimate += rows(&shapes.foreign[i]) + rows(&shapes.core[i]);
            if estimate > limit {
                return Vec::new();
            }
            work.candidates.push(i);
        }
    }
    if work.candidates.is_empty() {
        return Vec::new();
    }
    let Work {
        candidates,
        painted,
        cores,
        spared,
        contest,
        ring,
    } = work;
    for v in [
        &mut *painted,
        &mut *cores,
        &mut *spared,
        &mut *contest,
        &mut *ring,
    ] {
        v.clear();
    }
    for &i in candidates.iter() {
        if let Some(q) = &shapes.foreign[i] {
            spans(q, rect, painted);
        }
        if let Some(q) = &shapes.core[i] {
            spans(q, rect, cores);
        }
    }
    for &i in lines {
        if let Some(q) = &shapes.own[i] {
            spans(q, rect, spared);
        }
        if let Some(q) = &shapes.contest[i] {
            spans(q, rect, contest);
        }
        for q in &shapes.words[shapes.word_range[i].clone()] {
            spans(q, rect, spared);
        }
    }
    for v in [&mut *painted, &mut *cores, &mut *spared, &mut *contest] {
        merge(v);
    }
    // The own lines' reach into the gaps around the neighbours, outside the
    // neighbours' own quadrilaterals, is never painted either.
    minus_into(contest, cores, ring);
    spared.append(ring);
    merge(spared);
    let mut mask = Vec::new();
    minus_into(painted, spared, &mut mask);
    mask.shrink_to_fit();
    mask
}

/// What to paint of a page's bleed-through ([`removed_mask`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BleedMask {
    /// All the runs to paint, sorted and merged, in page pixels.
    pub runs: Vec<Run>,
    /// Per removed word (in the order given), its own runs among them,
    /// sorted and merged: the word is out of the readers' sight only if all
    /// of them were painted ([`uncovered`]).
    pub words: Vec<Vec<Run>>,
}

/// The runs of the page to paint over the words removed from it as
/// bleed-through ([`crate::bleed`], `removal`): each removed word's
/// quadrilateral grown by [`NEIGHBOUR_HALO`] x its height (its box grown, if
/// its corners are not usable), and the runs `extra` (the rest of the other
/// side's show-through, [`crate::bleed::ShowThrough`]), less the protected
/// zone ([`OWN_HALO`]) of every word left on `page` and of every line left on
/// it. A line that lost a word between two kept ones is protected piece by
/// piece ([`crate::bleed::Removal::pieces`]), so its protection does not
/// bridge the removed word. In page pixels; `None` if the runs would be over
/// [`MAX_PAGE_BYTES`] (the page cannot be painted).
#[must_use]
pub fn removed_mask(
    page: &vision::Page,
    removal: &crate::bleed::Removal,
    extra: Vec<Run>,
) -> Option<BleedMask> {
    let area = PixelRect {
        x: 0,
        y: 0,
        width: page.width,
        height: page.height,
    };
    let limit = MAX_PAGE_BYTES / size_of::<Run>();
    let mut held = extra.len();
    if held > limit {
        return None;
    }
    let mut words: Vec<Vec<Run>> = Vec::with_capacity(removal.words.len());
    for word in &removal.words {
        let shape = match orientation(&word.corners) {
            Some(sign) => Some(grown(
                &word.corners,
                sign,
                NEIGHBOUR_HALO * heights(&word.corners).0,
            )),
            None => protection(word.bounds, &word.corners, NEIGHBOUR_HALO),
        };
        let mut runs = Vec::new();
        if let Some(q) = shape {
            spans(&q, area, &mut runs);
        }
        held += runs.len();
        if held > limit {
            return None;
        }
        merge(&mut runs);
        words.push(runs);
    }
    let mut spared = Vec::new();
    for (k, line) in page.lines.iter().enumerate() {
        let own: Vec<Quad> = match removal.pieces.get(k) {
            Some(Some(pieces)) => pieces
                .iter()
                .filter_map(|p| protection(p.bounds, &p.corners, OWN_HALO))
                .collect(),
            _ => protection(line.bounds, &line.corners, OWN_HALO)
                .into_iter()
                .collect(),
        };
        let kept = line
            .words
            .iter()
            .filter_map(|w| protection(w.bounds, &w.corners, OWN_HALO));
        for q in own.into_iter().chain(kept) {
            spans(&q, area, &mut spared);
        }
        if held + spared.len() > limit {
            return None;
        }
    }
    merge(&mut spared);
    let mut all = extra;
    for runs in &mut words {
        let mut left = Vec::with_capacity(runs.len());
        minus_into(runs, &spared, &mut left);
        *runs = left;
        all.extend_from_slice(runs);
    }
    merge(&mut all);
    let mut mask = Vec::with_capacity(all.len());
    minus_into(&all, &spared, &mut mask);
    Some(BleedMask { runs: mask, words })
}

/// Whether some of `runs` lies outside `painted` (both sorted and merged):
/// a removed word whose place was not all painted.
#[must_use]
pub fn uncovered(runs: &[Run], painted: &[Run]) -> bool {
    let mut left = Vec::new();
    minus_into(runs, painted, &mut left);
    !left.is_empty()
}

/// `runs` sorted, with the runs of a row that overlap or touch joined.
#[must_use]
pub fn merge_runs(mut runs: Vec<Run>) -> Vec<Run> {
    merge(&mut runs);
    runs
}

/// Whether painting `mask` over `rect` would change any pixel: some run lies
/// in the rectangle's rows and overlaps its columns. Any rectangle is taken,
/// even one whose far edge is past `u32::MAX`.
#[must_use]
pub fn touches(mask: &[Run], rect: PixelRect) -> bool {
    let bottom = u64::from(rect.y) + u64::from(rect.height);
    let right = u64::from(rect.x) + u64::from(rect.width);
    let from = mask.partition_point(|r| r.y < rect.y);
    mask[from..]
        .iter()
        .take_while(|r| u64::from(r.y) < bottom)
        .any(|r| u64::from(r.x0) < right && r.x1 > rect.x)
}

/// The paper colour of one region from its border pixels (colour bytes;
/// grey has the same byte three times): the per-channel median, if there are
/// at least [`MIN_PAPER_SAMPLES`] and [`PAPER_AGREEMENT`] of them are within
/// [`PAPER_TOLERANCE`] luminance levels of the median luminance. The fourth
/// byte is 255.
fn paper_of(samples: &[(u32, [u8; 3])]) -> Option<[u8; 4]> {
    let n = samples.len();
    if n < MIN_PAPER_SAMPLES {
        return None;
    }
    let mut channel = [[0_u32; 256]; 3];
    let mut luma = [0_u32; 256];
    for (_, p) in samples {
        for (c, &v) in p.iter().enumerate() {
            channel[c][usize::from(v)] += 1;
        }
        let l = (77 * u32::from(p[0]) + 150 * u32::from(p[1]) + 29 * u32::from(p[2])) >> 8;
        luma[l as usize] += 1;
    }
    let median = |counts: &[u32; 256]| -> usize {
        let mut seen = 0_usize;
        for (level, &k) in counts.iter().enumerate() {
            seen += k as usize;
            if 2 * seen >= n {
                return level;
            }
        }
        255
    };
    let m = median(&luma);
    let tolerance = usize::from(PAPER_TOLERANCE);
    let near: usize = luma[m.saturating_sub(tolerance)..=(m + tolerance).min(255)]
        .iter()
        .map(|&k| k as usize)
        .sum();
    #[allow(clippy::cast_precision_loss)]
    if (near as f64) < PAPER_AGREEMENT * n as f64 {
        return None;
    }
    // Levels are at most 255.
    let level = |c: usize| u8::try_from(median(&channel[c])).unwrap_or(u8::MAX);
    Some([level(0), level(1), level(2), u8::MAX])
}

/// Paint the part of `mask` (page pixels, sorted by row) that lies in
/// `frame` in the crop of `frame`'s `pixels` (`channels` bytes a pixel, 1 for
/// grey or 4 for colour with a fourth byte that is not colour; rows from the
/// top, no padding). Each region (runs that touch, 8-connected) is painted
/// with the paper colour of its border (the per-channel median of the
/// unpainted pixels around it, if most of them are near it) or, if that is not
/// reliable, left alone. Returns the runs that were painted, in page
/// pixels, sorted. Nothing is painted in a buffer that is not the size of
/// `frame` or has another number of channels.
#[must_use]
pub fn paint(pixels: &mut [u8], channels: usize, frame: PixelRect, mask: &[Run]) -> Vec<Run> {
    let size = (u64::from(frame.width) * u64::from(frame.height)).checked_mul(channels as u64);
    if !matches!(channels, 1 | 4) || u64::try_from(pixels.len()).ok() != size {
        return Vec::new();
    }
    let local = local_runs(frame, mask);
    if local.is_empty() {
        return Vec::new();
    }
    let height = frame.height as usize;
    // Row `y`'s runs are `local[row[y]..row[y + 1]]`.
    let mut row = vec![0_usize; height + 1];
    for run in &local {
        row[run.y as usize + 1] += 1;
    }
    for y in 0..height {
        row[y + 1] += row[y];
    }
    let root = regions(&local, &row);
    let mut image = Image {
        pixels,
        channels,
        width: frame.width as usize,
    };
    let mut samples = border_samples(&image, &local, &row, &root);
    samples.sort_unstable_by_key(|s| s.0);
    let mut colour: Vec<Option<[u8; 4]>> = vec![None; local.len()];
    for group in samples.chunk_by(|a, b| a.0 == b.0) {
        colour[group[0].0 as usize] = paper_of(group);
    }
    let spans = local
        .iter()
        .zip(&root)
        .filter_map(|(run, &r)| Some((*run, colour[r]?)));
    let mut painted = fill(&mut image, spans);
    for run in &mut painted {
        run.y += frame.y;
        run.x0 += frame.x;
        run.x1 += frame.x;
    }
    painted
}

/// A crop's pixels: `channels` bytes a pixel, `width` pixels a row.
struct Image<'a> {
    pixels: &'a mut [u8],
    channels: usize,
    width: usize,
}

impl Image<'_> {
    /// The colour of pixel (`x`, `y`).
    fn at(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.width + x) * self.channels;
        if self.channels == 1 {
            [self.pixels[i]; 3]
        } else {
            [self.pixels[i], self.pixels[i + 1], self.pixels[i + 2]]
        }
    }
}

/// The runs of `mask` (sorted by row) inside `frame`, in the frame's own
/// pixels, sorted and merged.
fn local_runs(frame: PixelRect, mask: &[Run]) -> Vec<Run> {
    let bottom = u64::from(frame.y) + u64::from(frame.height);
    let right = u64::from(frame.x) + u64::from(frame.width);
    let from = mask.partition_point(|r| r.y < frame.y);
    let mut local: Vec<Run> = mask[from..]
        .iter()
        .take_while(|r| u64::from(r.y) < bottom)
        .filter_map(|r| {
            let x0 = r.x0.max(frame.x);
            // At most the frame's right edge, which `x0` is below.
            let x1 = u32::try_from(u64::from(r.x1).min(right)).ok()?;
            // A mask that is not sorted may hold rows above the frame.
            let y = r.y.checked_sub(frame.y)?;
            (x0 < x1).then(|| Run {
                y,
                x0: x0 - frame.x,
                x1: x1 - frame.x,
            })
        })
        .collect();
    merge(&mut local);
    local
}

/// The region of each run of `local` (indexed by rows as `row`): runs of
/// neighbouring rows that touch, corners included, are one region, named by
/// its first run.
fn regions(local: &[Run], row: &[usize]) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..local.len()).collect();
    let find = |parent: &mut Vec<usize>, mut i: usize| {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    };
    for pair in row.windows(3) {
        let (mut up, mut down) = (pair[0], pair[1]);
        while up < pair[1] && down < pair[2] {
            let (above, below) = (local[up], local[down]);
            if above.x0 <= below.x1 && below.x0 <= above.x1 {
                let (first, second) = (find(&mut parent, up), find(&mut parent, down));
                parent[first.max(second)] = first.min(second);
            }
            if above.x1 < below.x1 {
                up += 1;
            } else {
                down += 1;
            }
        }
    }
    (0..local.len()).map(|i| find(&mut parent, i)).collect()
}

/// The border of each region: the unpainted pixels beside, above and below
/// its runs, each with its region's number.
fn border_samples(
    image: &Image<'_>,
    local: &[Run],
    row: &[usize],
    root: &[usize],
) -> Vec<(u32, [u8; 3])> {
    let (width, height) = (image.width, row.len() - 1);
    let mut samples = Vec::new();
    for (run, &root) in local.iter().zip(root) {
        // Regions are named by their first run, a run's index.
        let region = u32::try_from(root).unwrap_or(u32::MAX);
        let (y, x0, x1) = (run.y as usize, run.x0 as usize, run.x1 as usize);
        if x0 > 0 {
            samples.push((region, image.at(x0 - 1, y)));
        }
        if x1 < width {
            samples.push((region, image.at(x1, y)));
        }
        let (lo, hi) = (x0.saturating_sub(1), (x1 + 1).min(width));
        let beside = [y.checked_sub(1), Some(y + 1).filter(|&r| r < height)];
        for other in beside.into_iter().flatten() {
            let mut col = lo;
            let others = &local[row[other]..row[other + 1]];
            let skip = others.partition_point(|r| (r.x1 as usize) <= lo);
            for covered in &others[skip..] {
                if covered.x0 as usize >= hi {
                    break;
                }
                samples.extend((col..covered.x0 as usize).map(|x| (region, image.at(x, other))));
                col = col.max(covered.x1 as usize);
            }
            samples.extend((col..hi).map(|x| (region, image.at(x, other))));
        }
    }
    samples
}

/// Fill each run of `spans` with its colour, a slice at a time, choosing
/// the pixel format once. Returns the runs filled.
fn fill(image: &mut Image<'_>, spans: impl Iterator<Item = (Run, [u8; 4])>) -> Vec<Run> {
    let mut painted = Vec::new();
    let width = image.width;
    let range = |run: &Run| {
        let start = run.y as usize * width;
        start + run.x0 as usize..start + run.x1 as usize
    };
    if image.channels == 1 {
        for (run, colour) in spans {
            image.pixels[range(&run)].fill(colour[0]);
            painted.push(run);
        }
    } else {
        let (pixels, _) = image.pixels.as_chunks_mut::<4>();
        for (run, colour) in spans {
            pixels[range(&run)].fill(colour);
            painted.push(run);
        }
    }
    painted
}

#[cfg(test)]
mod tests;
