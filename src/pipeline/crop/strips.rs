//! Strips: a block crop cut into full-width pieces of a few text lines, for
//! the readers that take them (`engine:paddle` with `--paddle-strip-lines`,
//! [`StripPolicy`](crate::reader::StripPolicy)). Off unless asked for.
//!
//! A model that reads one crop at a time spends its time in proportion to
//! the pixels and the text it writes; a block of many lines read as one
//! picture is slow and, at the engine's smaller input floor, can be cut off.
//! A strip of a few lines is quick and stays inside what the model reads
//! well. The cut must never go through a line of text, so it is made in a
//! blank band between two lines, on the pixels. When in doubt the block is
//! not cut: a whole block is always a correct reading. The pixels are the
//! block's crop before painting: the neighbour masks ([`mask`](super::mask)) are
//! painted on the strips once they are planned, not on what is planned on
//! (painting can break a table rule, which is ignored only while unbroken).
//!
//! The pure part, with no image library:
//!
//! 1. [`block_bands`] and [`line_rows`]: the block's lines as Vision boxes,
//!    in the crop's rows, lines that share a printed row counted once. This
//!    is the count of lines ([`strip_rows`] uses it, not the pixels).
//! 2. [`Ink`]: the pixels of the crop. The background is the median grey and
//!    ink is anything [`INK_MARGIN`] darker; a crop whose median grey is
//!    below [`MIN_BACKGROUND`] (a dark or inverted page) is not looked at.
//!    For one gap between two lines, [`Ink::gap_runs`] finds the blank runs
//!    (at least [`MIN_BLANK_RUN`] rows, with ink above and below) that meet
//!    the gap. A pixel column is ignored there, as a table rule or a page
//!    edge, only if it is inked without a break over the whole gap and for a
//!    line height above and below it, and the ignored columns that touch are
//!    at most [`MAX_RULE_WIDTH`] px wide: a stack of separate digit stems is
//!    not a rule, and a descender in its column is ink.
//! 3. [`plan_rows`]: the rows to cut at. `n` lines are cut into strips of
//!    nearly equal line counts; each cut is in a blank run that meets the
//!    gap between the two lines it separates (the gap between the upper
//!    line's box bottom and the lower line's box top, widened by
//!    [`GAP_SLACK`] of the smaller line on each side), with a blank row on
//!    both sides of the cut. If the planned gap has no such run, the gap one
//!    line earlier and then the one one line later are tried; a strip may
//!    therefore hold one line more than the target, and more if no gap can
//!    be cut (then that boundary is left out).
//! 4. [`strip_rects`] puts these together for one block: its page rectangle
//!    in, the page rectangles of its strips out (one, the block itself, if
//!    it is not cut). Every strip is checked ([`strip_fits`]); if one fails,
//!    the block is cut into one strip fewer, down to the whole block. The
//!    pipeline cuts those from the page like any other crop.
//!
//! Why the limit [`max_strips`] and the check [`strip_fits`]: the engine
//! enlarges an input below its minimum size to it, which costs time and reads
//! worse, and it refuses one that is too long and thin. A strip must hold its
//! floor, with a margin for the engine's rounding of each side to 28 px.

use std::collections::HashMap;
use std::ops::Range;

use crate::imageio::{GrayImage, PixelRect};
use crate::vision;

/// How much darker than the background a pixel must be to count as ink. A
/// light grey stroke counts: it is a stroke of something.
pub const INK_MARGIN: u8 = 16;

/// The darkest background (median grey) of a crop that is looked at. A darker
/// one is a dark or inverted page, where ink is the light part: not cut.
pub const MIN_BACKGROUND: u8 = 128;

/// The fewest rows of a blank run that is cut: a cut has a blank row on each
/// side of it.
pub const MIN_BLANK_RUN: usize = 2;

/// The most px of width of ignored columns that touch: a table rule, not a
/// band of ink.
pub const MAX_RULE_WIDTH: usize = 6;

/// How much a gap between two lines is widened on each side, as a fraction of
/// the smaller line's height, to allow for Vision's boxes being a little
/// tight.
pub const GAP_SLACK: f64 = 0.2;

/// Two lines whose vertical extents overlap by more than this fraction of the
/// shorter one are one printed row (two columns of one table row).
pub const SAME_ROW_OVERLAP: f64 = 0.5;

/// The most bytes of greyscale pixels of a block that are looked at; a larger
/// block is read whole.
pub const MAX_GRAY_BYTES: u64 = 64 << 20;

/// The margin on a strip's area over the reader's floor. The engine rounds
/// each side of its input to a multiple of 28 px; this keeps a strip that
/// would round to just under the floor from being enlarged. (The main crate
/// does not depend on the engine crate, so the arithmetic is kept here,
/// conservatively.)
pub const FLOOR_MARGIN: f64 = 1.15;

/// The longest the long side of a strip may be, as a multiple of its short
/// side. The engine refuses 200 to 1 and above; this stays well inside that.
pub const MAX_ASPECT: f64 = 100.0;

/// The vertical extent of a text line: its top and bottom, in rows from the
/// top of the crop. Vision's boxes are not rounded.
pub type Band = (f64, f64);

/// The vertical extents of the lines `lines` (indices into `page.lines`, a
/// layout block's [`lines`](crate::layout::Block::lines)) in the rows of the
/// crop at `rect`. A line with no usable box is left out.
#[must_use]
pub fn block_bands(page: &vision::Page, lines: &[usize], rect: PixelRect) -> Vec<Band> {
    let top = f64::from(rect.y);
    lines
        .iter()
        .filter_map(|&i| page.lines.get(i))
        .filter_map(|line| {
            let (y0, y1) = (line.bounds.y, line.bounds.y + line.bounds.height);
            (y0.is_finite() && y1.is_finite()).then(|| (y0.min(y1) - top, y0.max(y1) - top))
        })
        .collect()
}

/// The printed rows of a set of line extents, top to bottom: extents that
/// overlap by more than [`SAME_ROW_OVERLAP`] of the shorter one are merged
/// into one row. Empty and non-finite extents are dropped.
#[must_use]
pub fn line_rows(bands: &[Band]) -> Vec<Band> {
    let mut sorted: Vec<Band> = bands
        .iter()
        .copied()
        .filter(|(a, b)| a.is_finite() && b.is_finite() && b > a)
        .collect();
    sorted.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
    let mut rows: Vec<Band> = Vec::with_capacity(sorted.len());
    for band in sorted {
        match rows.last_mut() {
            Some(row) => {
                let overlap = row.1.min(band.1) - row.0.max(band.0);
                let shorter = (row.1 - row.0).min(band.1 - band.0);
                if overlap > SAME_ROW_OVERLAP * shorter {
                    row.1 = row.1.max(band.1);
                } else {
                    rows.push(band);
                }
            }
            None => rows.push(band),
        }
    }
    rows
}

/// The pixels of a crop, as ink and background.
#[derive(Debug, Clone, Copy)]
pub struct Ink<'a> {
    pixels: &'a [u8],
    width: usize,
    height: usize,
    /// A pixel below this is ink.
    threshold: u8,
}

impl<'a> Ink<'a> {
    /// The ink of `gray`: the background is its median grey and ink is
    /// [`INK_MARGIN`] darker. `None` for an empty image or one whose median
    /// grey is below [`MIN_BACKGROUND`] (a dark or inverted background).
    #[must_use]
    pub fn new(gray: &'a GrayImage) -> Option<Self> {
        let (width, height) = (gray.width() as usize, gray.height() as usize);
        let pixels = gray.pixels();
        if width == 0 || height == 0 || pixels.len() != width * height {
            return None;
        }
        let mut histogram = [0_usize; 256];
        for &p in pixels {
            histogram[usize::from(p)] += 1;
        }
        let half = pixels.len() / 2;
        let mut seen = 0;
        let mut background = 255_u8;
        for (level, &count) in (0_u8..=255).zip(&histogram) {
            seen += count;
            if seen > half {
                background = level;
                break;
            }
        }
        (background >= MIN_BACKGROUND).then(|| Self {
            pixels,
            width,
            height,
            threshold: background.saturating_sub(INK_MARGIN),
        })
    }

    fn inked(&self, x: usize, y: usize) -> bool {
        self.pixels[y * self.width + x] < self.threshold
    }

    /// Whether column `x` is inked in every row of `rows`.
    fn spans(&self, x: usize, rows: &Range<usize>) -> bool {
        rows.clone().all(|y| self.inked(x, y))
    }

    /// The columns to ignore for a gap whose rows are `window`, between
    /// lines `line_height` rows tall: those inked without a break over the
    /// window and `line_height` rows above and below it (as far as the
    /// crop goes), in groups of at most [`MAX_RULE_WIDTH`] adjacent columns.
    fn rule_columns(&self, window: &Range<usize>, line_height: usize) -> Vec<bool> {
        let rows = window.start.saturating_sub(line_height)
            ..window.end.saturating_add(line_height).min(self.height);
        let mut ignored = vec![false; self.width];
        let mut x = 0;
        while x < self.width {
            if !self.spans(x, &rows) {
                x += 1;
                continue;
            }
            let start = x;
            while x < self.width && self.spans(x, &rows) {
                x += 1;
            }
            if x - start <= MAX_RULE_WIDTH {
                ignored[start..x].fill(true);
            }
        }
        ignored
    }

    /// Whether row `y` has no ink outside the `ignored` columns.
    fn row_blank(&self, y: usize, ignored: &[bool]) -> bool {
        let row = &self.pixels[y * self.width..(y + 1) * self.width];
        row.iter()
            .zip(ignored)
            .all(|(&p, &skip)| skip || p >= self.threshold)
    }

    /// The maximal runs of blank rows that meet `window` (the rows of the
    /// gap), are at least [`MIN_BLANK_RUN`] rows long, and have a row with
    /// ink above and below them: a run at the top or bottom edge of the crop
    /// (its margin) separates nothing. `line_height` is the height of the
    /// taller of the two lines, which a rule must extend beyond the gap by.
    #[must_use]
    pub fn gap_runs(&self, window: &Range<usize>, line_height: usize) -> Vec<Range<usize>> {
        if window.start >= window.end || window.end > self.height {
            return Vec::new();
        }
        let ignored = self.rule_columns(window, line_height);
        let blank = |y: usize| self.row_blank(y, &ignored);
        let mut start = window.start;
        while start > 0 && blank(start - 1) {
            start -= 1;
        }
        let mut end = window.end;
        while end < self.height && blank(end) {
            end += 1;
        }
        let mut runs = Vec::new();
        let mut open = None;
        for y in start..end {
            match (blank(y), open) {
                (true, None) => open = Some(y),
                (false, Some(s)) => {
                    runs.push(s..y);
                    open = None;
                }
                _ => {}
            }
        }
        if let Some(s) = open {
            runs.push(s..end);
        }
        runs.retain(|run| {
            run.len() >= MIN_BLANK_RUN
                && run.start > 0
                && run.end < self.height
                && run.start < window.end
                && run.end > window.start
        });
        runs
    }
}

/// The most strips a block of `area_pixels` may be cut into: the whole
/// floors its area holds after the engine's resolution cap shrinks it by
/// `scale` (a factor in (0, 1]; anything else counts as 1), that is
/// `floor(area * scale^2 / floor_pixels)`. 0 for a floor of 0.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn max_strips(area_pixels: u64, scale: f64, floor_pixels: u32) -> usize {
    if floor_pixels == 0 {
        return 0;
    }
    // A crop's area is far below 2^52, so the float is exact; the quotient
    // is a count of strips, and a float to integer cast saturates.
    (area_pixels as f64 * scale_of(scale).powi(2) / f64::from(floor_pixels)).floor() as usize
}

/// A resolution cap factor as one in (0, 1]; anything else counts as 1.
fn scale_of(scale: f64) -> f64 {
    if scale.is_finite() && scale > 0.0 && scale <= 1.0 {
        scale
    } else {
        1.0
    }
}

/// Whether a strip of `width` x `height` px is safe to send to a reader whose
/// input floor is `floor_pixels` after the resolution cap shrinks it by
/// `scale`: its area at that scale holds [`FLOOR_MARGIN`] times the floor
/// (the engine rounds each side to a multiple of 28 px, which can lose some),
/// and its long side is at most [`MAX_ASPECT`] times its short one.
#[must_use]
pub fn strip_fits(width: u32, height: u32, scale: f64, floor_pixels: u32) -> bool {
    let scale = scale_of(scale);
    let (w, h) = (f64::from(width) * scale, f64::from(height) * scale);
    let short = w.min(h);
    short > 0.0 && w * h >= FLOOR_MARGIN * f64::from(floor_pixels) && w.max(h) / short <= MAX_ASPECT
}

/// A float row as a whole row from 0.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn row(value: f64) -> usize {
    value.max(0.0).min(f64::from(u32::MAX)) as usize
}

/// The gap between two printed rows of the crop, where a cut may be made.
#[derive(Debug, Clone, PartialEq)]
pub struct Gap {
    /// The gap's place in the block: it separates line rows `index - 1` and
    /// `index`.
    pub index: usize,
    /// The rows that the gap touches: from the upper box's bottom to the
    /// lower box's top, widened by [`GAP_SLACK`] of the smaller line's height
    /// on each side.
    pub window: Range<usize>,
    /// The rows `c` that a cut may be at (the strip below starts at row `c`):
    /// those inside the widened gap, never the first row of the crop.
    pub cuts: Range<usize>,
    /// The height of the taller of the two lines, in rows, at least 1.
    pub line_height: usize,
    /// The middle of the unwidened gap, in rows.
    pub middle: f64,
}

/// The gap before line row `index`, or `None` if there is none (the first
/// row, past the last, or boxes that overlap so much that the widened gap is
/// empty).
fn gap_before(rows: &[Band], index: usize, height: usize) -> Option<Gap> {
    let above = *rows.get(index.checked_sub(1)?)?;
    let below = *rows.get(index)?;
    let (taller, smaller) = {
        let (a, b) = (above.1 - above.0, below.1 - below.0);
        (a.max(b), a.min(b))
    };
    let slack = GAP_SLACK * smaller;
    let (low, high) = (above.1 - slack, below.0 + slack);
    let window = row(low.floor())..row(high.ceil()).min(height);
    // A cut at row c lies between rows c - 1 and c, at the height c.
    let cuts = row(low.ceil()).max(1)..row(high.floor()).saturating_add(1).min(height);
    (window.start < window.end && cuts.start < cuts.end).then(|| Gap {
        index,
        window,
        cuts,
        line_height: row(taller.ceil()).max(1),
        middle: f64::midpoint(above.1, below.0),
    })
}

/// The cut in `gap`: in the blank run of `runs` whose cut is nearest the
/// gap's middle. A cut is a row `c` with `c - 1` and `c` both blank, one of
/// the gap's [`cuts`](Gap::cuts) and after row `after`; it is the middle of
/// that range of a run. `None` if no run has one.
fn cut_in(gap: &Gap, runs: &[Range<usize>], after: usize) -> Option<usize> {
    runs.iter()
        .filter(|run| run.len() >= MIN_BLANK_RUN)
        .filter_map(|run| {
            let low = (run.start + 1).max(gap.cuts.start).max(after + 1);
            let high = (run.end - 1).min(gap.cuts.end - 1);
            (low <= high).then(|| {
                let cut = usize::midpoint(low, high);
                #[allow(clippy::cast_precision_loss)]
                let distance = (cut as f64 - gap.middle).abs();
                (distance, cut)
            })
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, cut)| cut)
}

/// The strips to aim for: one for a block of at most `max_lines` printed
/// rows (`lines`), for no strips (`max_lines` 0) or fewer than 2 allowed
/// (`max_strips`); else `ceil(lines / max_lines)`, at most `max_strips`.
#[must_use]
pub fn target_strips(lines: usize, max_lines: usize, max_strips: usize) -> usize {
    if max_lines == 0 || lines <= max_lines || max_strips < 2 {
        1
    } else {
        lines.div_ceil(max_lines).min(max_strips)
    }
}

/// The row ranges that a crop of `height` rows holding the line rows `rows`
/// is cut into with `strips` strips as the target, in order, together
/// covering it. One range (the whole crop) if fewer than 2 strips are asked
/// for or no gap can be cut.
///
/// The `rows` are grouped into `strips` groups of nearly equal line counts,
/// the first `rows % strips` groups one more. Each boundary between two groups
/// is cut in the gap at the boundary (a cut is a boundary between two blank
/// rows, in a blank run that meets the gap); if that gap has none, the
/// gap one line earlier is tried, then the one one line later; if none has,
/// the boundary is left out and its two groups are one strip. `runs` gives the
/// blank runs of a gap ([`Ink::gap_runs`]).
#[must_use]
#[allow(clippy::single_range_in_vec_init)] // the one strip is the whole crop
pub fn plan_rows(
    rows: &[Band],
    height: usize,
    strips: usize,
    runs: &mut dyn FnMut(&Gap) -> Vec<Range<usize>>,
) -> Vec<Range<usize>> {
    let lines = rows.len();
    let strips = strips.min(lines);
    if strips < 2 || height == 0 {
        return vec![0..height];
    }
    let (base, extra) = (lines / strips, lines % strips);
    let mut cuts = vec![0_usize];
    let mut planned = 0;
    // The gap of the last cut: the next is after it.
    let mut last_gap = 0;
    for group in 0..strips - 1 {
        planned += base + usize::from(group < extra);
        // The boundaries still to come each need a gap of their own.
        let latest = lines - 1 - (strips - 2 - group);
        let after = cuts.last().copied().unwrap_or(0);
        let tries = [Some(planned), planned.checked_sub(1), Some(planned + 1)];
        let found = tries
            .into_iter()
            .flatten()
            .filter(|&g| g > last_gap && g <= latest)
            .find_map(|g| {
                let gap = gap_before(rows, g, height)?;
                let found = runs(&gap);
                cut_in(&gap, &found, after).map(|cut| (g, cut))
            });
        if let Some((g, cut)) = found {
            cuts.push(cut);
            last_gap = g;
        }
    }
    cuts.push(height);
    cuts.windows(2).map(|w| w[0]..w[1]).collect()
}

/// [`plan_rows`] for the printed rows of `bands` ([`line_rows`]), aiming for
/// [`target_strips`] strips.
#[must_use]
pub fn strip_rows(
    bands: &[Band],
    height: usize,
    max_lines: usize,
    max_strips: usize,
    runs: &mut dyn FnMut(&Gap) -> Vec<Range<usize>>,
) -> Vec<Range<usize>> {
    let rows = line_rows(bands);
    let strips = target_strips(rows.len(), max_lines, max_strips);
    plan_rows(&rows, height, strips, runs)
}

/// What a reader allows of the strips of a block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StripLimits {
    /// The most text lines to aim for in a strip; 0: no strips.
    pub max_lines: usize,
    /// The most strips ([`max_strips`]).
    pub max_strips: usize,
    /// The reader's resolution cap as a factor of the crop's size, in (0, 1].
    pub scale: f64,
    /// The reader's input floor, in pixels.
    pub floor_pixels: u32,
}

/// The page rectangles of the strips of the block at `rect`: `rect` itself
/// if the block is not cut. `gray` is the block's pixels; one that is not
/// the size of `rect`, one of more than [`MAX_GRAY_BYTES`], or `None` (the
/// pixels could not be had) leaves the block whole, as does a crop that
/// [`Ink::new`] will not look at. `bands` are the block's line extents
/// ([`block_bands`]).
///
/// The block is cut into [`target_strips`] strips; if any of them is not
/// [`strip_fits`], into one fewer, and so on down to the whole block.
#[must_use]
pub fn strip_rects(
    rect: PixelRect,
    gray: Option<&GrayImage>,
    bands: &[Band],
    limits: &StripLimits,
) -> Vec<PixelRect> {
    let whole = || vec![rect];
    let Some(gray) = gray.filter(|g| {
        g.width() == rect.width
            && g.height() == rect.height
            && g.pixels().len() as u64 <= MAX_GRAY_BYTES
    }) else {
        return whole();
    };
    let rows = line_rows(bands);
    let target = target_strips(rows.len(), limits.max_lines, limits.max_strips);
    // Cheap exit first: no pixels are looked at for a block that is not cut.
    if target < 2 {
        return whole();
    }
    let Some(ink) = Ink::new(gray) else {
        return whole();
    };
    // The runs of a gap do not change when fewer strips are tried.
    let mut seen: HashMap<usize, Vec<Range<usize>>> = HashMap::new();
    let mut runs = |gap: &Gap| {
        seen.entry(gap.index)
            .or_insert_with(|| ink.gap_runs(&gap.window, gap.line_height))
            .clone()
    };
    for strips in (2..=target).rev() {
        let ranges = plan_rows(&rows, gray.height() as usize, strips, &mut runs);
        if ranges.len() < 2 {
            continue;
        }
        let cut: Option<Vec<PixelRect>> = ranges
            .into_iter()
            .map(|r| {
                let (top, bottom) = (u32::try_from(r.start).ok()?, u32::try_from(r.end).ok()?);
                Some(PixelRect {
                    x: rect.x,
                    y: rect.y + top,
                    width: rect.width,
                    height: bottom - top,
                })
            })
            .collect();
        if let Some(cut) = cut
            && cut
                .iter()
                .all(|r| strip_fits(r.width, r.height, limits.scale, limits.floor_pixels))
        {
            return cut;
        }
    }
    whole()
}

#[cfg(test)]
mod tests;
