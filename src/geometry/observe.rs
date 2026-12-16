//! What one face shows: which pixels are positively backing (and so which
//! are not), the scanner's padding rows at the frame's end, the first
//! paper-bright run along every row and column (for the angle and the size
//! class), and the sheet's angle from those runs.

// Pixel counts and coordinates (at most `MAX_OUTPUT_SIDE` squared) are
// exact in f64.
#![allow(clippy::cast_precision_loss)]

use super::{
    BACKING_SMOOTH, EDGE_PX, FACE_AGREEMENT_DEG, FAINT_TINT_SMOOTH, MAX_TILT_DEG, MIN_TILT_DEG,
    PADDING_LUMA, PADDING_ROWS, PAPER_BRIGHT, PAPER_RUN, TRANSITION_ROWS,
};
use crate::imageio::RgbaImage;

/// No paper-bright run on the line.
pub(super) const NO_RUN: u32 = u32::MAX;

/// Whether an observation is a run (not [`NO_RUN`]).
pub(super) fn is_run(depth: u32) -> bool {
    depth != NO_RUN
}

/// Rec. 601 integer luma of a pixel's red, green and blue.
#[inline]
pub(super) fn luma(p: &[u8]) -> u8 {
    let v = (77 * u32::from(p[0]) + 150 * u32::from(p[1]) + 29 * u32::from(p[2]) + 128) >> 8;
    // At most (256 * 255 + 128) >> 8 = 255.
    #[allow(clippy::cast_possible_truncation)]
    let v = v as u8;
    v
}

/// The largest 3 x 3 brightness range a pixel of this colour may have and
/// still be backing, or `None` if it has not the backing's colour:
/// brightness 28 to 187, blue within -9 to +12 of green, and either the
/// backing's blue-green tint (red 2 to 22 under green: [`BACKING_SMOOTH`])
/// or, at brightness 80 to 140 only, a faint one (red from 1 under to 2
/// over green: [`FAINT_TINT_SMOOTH`]).
#[inline]
fn backing_smooth(p: &[u8], luma: u8) -> Option<u8> {
    let rg = i16::from(p[0]) - i16::from(p[1]);
    let bg = i16::from(p[2]) - i16::from(p[1]);
    if !(28..PAPER_BRIGHT).contains(&luma) || !(-9..=12).contains(&bg) {
        None
    } else if (-22..=-2).contains(&rg) {
        Some(BACKING_SMOOTH)
    } else if (-1..=2).contains(&rg) && (80..=140).contains(&luma) {
        Some(FAINT_TINT_SMOOTH)
    } else {
        None
    }
}

/// One face's pixels, four bytes each, and the tests on them.
#[derive(Clone, Copy)]
pub(super) struct Pixels<'a> {
    px: &'a [u8],
    pub w: usize,
    pub h: usize,
    /// The rows above the padding: the backing test's neighbourhood stops
    /// there, as at the frame's border.
    rows: usize,
}

impl<'a> Pixels<'a> {
    pub fn of(image: &'a RgbaImage) -> Self {
        let h = image.height() as usize;
        Self {
            px: image.pixels(),
            w: image.width() as usize,
            h,
            rows: h,
        }
    }

    /// The same, with `padding` rows at the frame's end.
    pub fn above(self, padding: u32) -> Self {
        Self {
            rows: self.h - (padding as usize).min(self.h - 1),
            ..self
        }
    }

    /// The red, green and blue of pixel `(x, y)`.
    #[inline]
    pub fn rgb(&self, x: usize, y: usize) -> &'a [u8] {
        let i = (y * self.w + x) * 4;
        &self.px[i..i + 3]
    }

    #[inline]
    pub fn luma(&self, x: usize, y: usize) -> u8 {
        luma(self.rgb(x, y))
    }

    /// Whether pixel `(x, y)` is positively backing: the backing's colour,
    /// and no brightness step over [`BACKING_SMOOTH`] (over
    /// [`FAINT_TINT_SMOOTH`] if only faintly tinted) in its 3 x 3
    /// neighbourhood (the frame's border and the padding rows clip it).
    /// Anything else (paper, print, the paper's blurred edge, padding, a
    /// mark in the backing's own colour where it meets anything else) is
    /// not backing.
    pub fn backing(&self, x: usize, y: usize) -> bool {
        let colour = self.rgb(x, y);
        let level = luma(colour);
        let Some(most) = backing_smooth(colour, level) else {
            return false;
        };
        let last = if y < self.rows { self.rows } else { self.h } - 1;
        let (mut lo, mut hi) = (level, level);
        for row in y.saturating_sub(1)..=(y + 1).min(last) {
            for column in x.saturating_sub(1)..=(x + 1).min(self.w - 1) {
                let near = self.luma(column, row);
                lo = lo.min(near);
                hi = hi.max(near);
            }
        }
        hi - lo <= most
    }
}

/// Per row of a face, how far the pixels of one kind (positively backing,
/// or what is not content) reach in from each end: `lead[y]` pixels from
/// the left and `trail[y]` from the right are of the kind, and the pixels
/// `lead[y]..w - trail[y]` start and end with a pixel that is not. A row
/// with no such pixel has both equal to `w`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Extents {
    pub w: u32,
    pub lead: Vec<u32>,
    pub trail: Vec<u32>,
}

/// Where the first pixel that is not of a kind (`of(x)` false) lies from
/// each end of a row of `w` pixels; both `w` if there is none.
fn row_ends(w: usize, of: impl Fn(usize) -> bool) -> (u32, u32) {
    let l = (0..w).find(|&x| !of(x)).unwrap_or(w);
    let t = if l == w {
        w
    } else {
        (0..w).find(|&k| !of(w - 1 - k)).unwrap_or(w)
    };
    // A frame side is at most `MAX_OUTPUT_SIDE`.
    #[allow(clippy::cast_possible_truncation)]
    (l as u32, t as u32)
}

impl Extents {
    fn of(p: &Pixels<'_>) -> Self {
        let (lead, trail) = (0..p.h).map(|y| row_ends(p.w, |x| p.backing(x, y))).unzip();
        // A frame side is at most `MAX_OUTPUT_SIDE`.
        #[allow(clippy::cast_possible_truncation)]
        let w = p.w as u32;
        Self { w, lead, trail }
    }

    /// Whether pixel `x` of row `y` lies in the row's run of the kind at
    /// either end.
    #[inline]
    pub fn at_ends(&self, x: u32, y: usize) -> bool {
        x < self.lead[y] || x + self.trail[y] >= self.w
    }
}

/// What one face shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Seen {
    pub w: u32,
    pub h: u32,
    /// The rows at the frame's end every pixel of which is at least
    /// [`PADDING_LUMA`] (at most [`PADDING_ROWS`]): the scanner's padding,
    /// unless the other face shows something there.
    pub padding: u32,
    /// The positively backing pixels at the ends of each row.
    pub extents: Extents,
    /// What is not content at the ends of each row: the backing, and in
    /// the transition rows the transition pixels too (see
    /// [`settle_transitions`]; until then the same as `extents`).
    pub bare: Extents,
    /// The transition: its first row and, for each of its rows, which
    /// pixels are the backing blending into the padding.
    pub transition: Transition,
    /// The paper-bright runs, outside the padding rows.
    pub runs: Runs,
}

/// The rows `top..` up to the padding, and per pixel of them (row by row)
/// whether it is a transition pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Transition {
    pub top: usize,
    pub pixels: Vec<bool>,
}

impl Transition {
    /// How many transition pixels there are.
    pub fn count(&self) -> u64 {
        self.pixels.iter().filter(|&&t| t).count() as u64
    }
}

impl Seen {
    /// Observe `image`; `sc` is its resolution over 300 dpi.
    pub fn of(image: &RgbaImage, sc: f64) -> Self {
        let p = Pixels::of(image);
        let padding = padding_rows(&p, sc);
        let p = p.above(padding);
        let extents = Extents::of(&p);
        Self {
            w: image.width(),
            h: image.height(),
            padding,
            bare: extents.clone(),
            extents,
            transition: Transition {
                top: p.h - padding as usize,
                pixels: Vec::new(),
            },
            runs: Runs::of(&p, padding),
        }
    }

    /// Whether pixel `(x, y)` is in neither this face's padding rows nor
    /// its backing at the row's ends (the transition not considered).
    fn not_backing(&self, x: u32, y: usize) -> bool {
        y + (self.padding as usize) < self.h as usize && !self.extents.at_ends(x, y)
    }

    /// Whether pixel `(x, y)` is something this face shows: not in its
    /// padding rows, and not positively backing or a transition pixel at
    /// the row's ends.
    pub fn content(&self, x: u32, y: usize) -> bool {
        y + (self.padding as usize) < self.h as usize && !self.bare.at_ends(x, y)
    }

    /// Whether pixel `(x, y)` is a transition pixel.
    pub fn transition_at(&self, x: usize, y: usize) -> bool {
        y >= self.transition.top
            && self
                .transition
                .pixels
                .get((y - self.transition.top) * self.w as usize + x)
                .is_some_and(|&t| t)
    }

    /// The transition of this face, `other` the other face: within the
    /// [`TRANSITION_ROWS`] rows (at 300 dpi) just above the padding, if
    /// there is any, every pixel not positively backing at its row's ends
    /// whose column is so in the row just above those rows, and where
    /// `other` shows nothing at the mirrored place (its backing and padding
    /// alone count, so the two faces' transitions do not depend on each
    /// other).
    fn transition_of(&self, other: Option<&Seen>, sc: f64) -> Transition {
        let (w, h) = (self.w as usize, self.h as usize);
        let end = h - self.padding as usize;
        // A few rows at any accepted resolution.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let rows = (TRANSITION_ROWS * sc).round().max(1.0) as usize;
        if self.padding == 0 || end <= rows {
            return Transition {
                top: end,
                pixels: Vec::new(),
            };
        }
        let top = end - rows;
        let e = &self.extents;
        let mut pixels = Vec::with_capacity(rows * w);
        for y in top..end {
            pixels.extend((0..self.w).map(|x| {
                !e.at_ends(x, y)
                    && e.at_ends(x, top - 1)
                    && !other.is_some_and(|o| o.not_backing(self.w - 1 - x, y))
            }));
        }
        Transition { top, pixels }
    }

    /// Take `transition` as this face's, and the content's row ends with
    /// it.
    fn settle(&mut self, transition: Transition) {
        let width = self.w as usize;
        for (k, row) in transition.pixels.chunks(width.max(1)).enumerate() {
            let y = transition.top + k;
            let backing = &self.extents;
            // Inside the frame: x < w.
            #[allow(clippy::cast_possible_truncation)]
            let (lead, trail) = row_ends(width, |x| row[x] || backing.at_ends(x as u32, y));
            self.bare.lead[y] = lead;
            self.bare.trail[y] = trail;
        }
        self.transition = transition;
    }

    /// Whether pixel `(x, y)` is the scanner's padding: in this face's
    /// padding rows, and not where `other` (the other face) shows content
    /// at the mirrored place.
    pub fn padding_at(&self, other: Option<&Seen>, x: usize, y: usize) -> bool {
        // Inside the frame: x < w, so the mirror is too.
        #[allow(clippy::cast_possible_truncation)]
        let mirrored = (self.w as usize - 1 - x) as u32;
        y + self.padding as usize >= self.h as usize
            && !other.is_some_and(|o| o.content(mirrored, y))
    }
}

/// Find and take both faces' transitions (each from the other face before
/// either has its own).
pub(super) fn settle_transitions(front: &mut Seen, back: Option<&mut Seen>, sc: f64) {
    let own = front.transition_of(back.as_deref(), sc);
    let theirs = back.as_deref().map(|b| b.transition_of(Some(front), sc));
    front.settle(own);
    if let (Some(b), Some(t)) = (back, theirs) {
        b.settle(t);
    }
}

/// The rows at the end of the frame (at most [`PADDING_ROWS`] at 300 dpi,
/// scaled by `sc`) every pixel of which has brightness at least
/// [`PADDING_LUMA`]; the first row from the end with a darker pixel ends
/// them.
fn padding_rows(p: &Pixels<'_>, sc: f64) -> u32 {
    // A few dozen rows at any accepted resolution.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let most = (PADDING_ROWS * sc).round() as usize;
    let n = (0..p.h)
        .rev()
        .take(most)
        .take_while(|&y| (0..p.w).all(|x| p.luma(x, y) >= PADDING_LUMA))
        .count();
    // At most `most`.
    #[allow(clippy::cast_possible_truncation)]
    let n = n as u32;
    n
}

/// One face's paper-bright runs: for each row (`left`, `right`) and column
/// (`top`, `bottom`), how many pixels from that end of the frame the first
/// run of [`PAPER_RUN`] paper-bright pixels starts (0: at the frame's
/// border), or [`NO_RUN`]. The padding rows are not looked at: their rows
/// have no run, and the columns are searched from the first row above them
/// (the depths still count from the frame's end).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Runs {
    pub w: u32,
    pub h: u32,
    pub left: Vec<u32>,
    pub right: Vec<u32>,
    pub top: Vec<u32>,
    pub bottom: Vec<u32>,
}

impl Runs {
    fn of(p: &Pixels<'_>, padding: u32) -> Self {
        let (w, h) = (p.w, p.h);
        let rows = h - (padding as usize).min(h);
        let mut left = vec![NO_RUN; h];
        let mut right = vec![NO_RUN; h];
        for y in 0..rows {
            left[y] = first_run((0..w).map(|x| p.luma(x, y)));
            if is_run(left[y]) {
                right[y] = first_run((0..w).rev().map(|x| p.luma(x, y)));
            }
        }
        let top = column_runs(p, 0..rows, 0);
        let bottom = column_runs(p, (0..rows).rev(), padding);
        // Both at most `MAX_OUTPUT_SIDE`.
        #[allow(clippy::cast_possible_truncation)]
        let (w, h) = (w as u32, h as u32);
        Self {
            w,
            h,
            left,
            right,
            top,
            bottom,
        }
    }

    /// The paper's measured width and length, pixels: the 90th percentile
    /// of the rows' spans between their runs, and the median of the
    /// columns' spans over the middle half of the frame (a line without a
    /// run spans nothing). Separate from placement: a sheet that turns
    /// while it feeds has a turned outline wider than the sheet.
    pub fn size(&self) -> (f64, f64) {
        let span = |a: u32, b: u32, len: u32| {
            if is_run(a) && is_run(b) {
                f64::from(len.saturating_sub(a).saturating_sub(b))
            } else {
                0.0
            }
        };
        let mut rows: Vec<f64> = self
            .left
            .iter()
            .zip(&self.right)
            .map(|(&l, &r)| span(l, r, self.w))
            .collect();
        rows.sort_unstable_by(f64::total_cmp);
        let quarter = self.w as usize / 4;
        let mut columns: Vec<f64> = self.top[quarter..self.w as usize - quarter]
            .iter()
            .zip(&self.bottom[quarter..])
            .map(|(&t, &b)| span(t, b, self.h))
            .collect();
        (
            rows[rows.len() * 9 / 10],
            median(&mut columns).unwrap_or(0.0),
        )
    }

    /// The median colour of the paper where the runs start (the middle of
    /// each run, every 8th line), or white if there are none.
    pub fn paper_rgb(&self, image: &RgbaImage) -> [u8; 3] {
        let (w, h) = (self.w as usize, self.h as usize);
        let px = image.pixels();
        let mut samples: [Vec<u8>; 3] = Default::default();
        let mid = u32::try_from(PAPER_RUN / 2).unwrap_or(0);
        let mut take = |x: usize, y: usize| {
            for (k, s) in samples.iter_mut().enumerate() {
                s.push(px[(y * w + x) * 4 + k]);
            }
        };
        for y in (0..h).step_by(8) {
            if is_run(self.left[y]) && is_run(self.right[y]) {
                take((self.left[y] + mid) as usize, y);
                take(w - 1 - (self.right[y] + mid) as usize, y);
            }
        }
        for x in (0..w).step_by(8) {
            if is_run(self.top[x]) && is_run(self.bottom[x]) {
                take(x, (self.top[x] + mid) as usize);
                take(x, h - 1 - (self.bottom[x] + mid) as usize);
            }
        }
        samples.map(|mut s| {
            if s.is_empty() {
                return u8::MAX;
            }
            let n = s.len() / 2;
            *s.select_nth_unstable(n).1
        })
    }
}

/// Where the first run of [`PAPER_RUN`] paper-bright pixels starts along a
/// line of brightnesses, or [`NO_RUN`].
fn first_run(line: impl Iterator<Item = u8>) -> u32 {
    let mut n = 0;
    for (i, l) in line.enumerate() {
        if l >= PAPER_BRIGHT {
            n += 1;
            if n == PAPER_RUN {
                // A frame side is at most `MAX_OUTPUT_SIDE`.
                #[allow(clippy::cast_possible_truncation)]
                return (i + 1 - PAPER_RUN) as u32;
            }
        } else {
            n = 0;
        }
    }
    NO_RUN
}

/// [`first_run`] down (or up) every column at once, row by row in the
/// order of `rows`, following only the columns still open; each depth
/// found has `offset` added (the rows skipped before the first).
fn column_runs(
    p: &Pixels<'_>,
    rows: impl ExactSizeIterator<Item = usize>,
    offset: u32,
) -> Vec<u32> {
    let w = p.w;
    let mut found = vec![NO_RUN; w];
    let mut count = vec![0_usize; w];
    let mut open: Vec<usize> = (0..w).collect();
    for (k, y) in rows.enumerate() {
        if open.is_empty() {
            break;
        }
        open.retain(|&x| {
            if p.luma(x, y) >= PAPER_BRIGHT {
                count[x] += 1;
                if count[x] == PAPER_RUN {
                    // As in `first_run`.
                    #[allow(clippy::cast_possible_truncation)]
                    let start = (k + 1 - PAPER_RUN) as u32;
                    found[x] = start + offset;
                    return false;
                }
            } else {
                count[x] = 0;
            }
            true
        });
    }
    found
}

/// The median of `v` (reordered), or `None` if empty.
fn median(v: &mut [f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let n = v.len();
    v.sort_unstable_by(f64::total_cmp);
    Some(f64::midpoint(v[n / 2], v[(n - 1) / 2]))
}

/// A side edge's angle from one face: degrees in that face's own frame,
/// and the bins that support it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Track {
    degrees: f64,
    support: usize,
}

/// The median-slope fit of a side edge: `depth[y]` is the edge's distance
/// from its frame border on row `y` (`None`: no reading), `sign` +1 for a
/// right edge, -1 for a left one. Depths are taken in bins of 32 rows (at
/// 300 dpi), each the median of its readings if at least half its rows
/// have one, kept from 3 to 150 pixels deep; the slope is the median of
/// the slopes between bins far enough apart. `None` unless at least 36
/// bins (about 100 mm of edge) lie within 8 pixels of the line, the
/// median distance from it is at most 4 pixels and the tilt at most
/// [`MAX_TILT_DEG`].
fn track(depth: &[Option<f64>], sign: f64, sc: f64) -> Option<Track> {
    const NEEDED: usize = 36;
    // At least one row, far inside usize at any accepted resolution.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let bin = (32.0 * sc).round().max(1.0) as usize;
    let mut points = Vec::new();
    for (i, chunk) in depth.chunks(bin).enumerate() {
        let mut v: Vec<f64> = chunk.iter().flatten().copied().collect();
        if 2 * v.len() < bin {
            continue;
        }
        let d = median(&mut v)?;
        if (3.0 * sc..150.0 * sc).contains(&d) {
            let centre = (i * bin) as f64 + 0.5 * chunk.len() as f64;
            points.push((centre, d));
        }
    }
    if points.len() < NEEDED {
        return None;
    }
    let apart = 0.375 * points.len() as f64 * bin as f64;
    let mut slopes = Vec::new();
    for (i, &(y, d)) in points.iter().enumerate() {
        for &(z, e) in &points[i + 1..] {
            if z - y >= apart {
                slopes.push((e - d) / (z - y));
            }
        }
    }
    let k = median(&mut slopes)?;
    let mut offsets: Vec<f64> = points.iter().map(|(y, d)| d - k * y).collect();
    let b = median(&mut offsets)?;
    let mut residuals: Vec<f64> = points.iter().map(|(y, d)| (d - k * y - b).abs()).collect();
    let residual = median(&mut residuals)?;
    let support = residuals.iter().filter(|&&r| r <= 8.0 * sc).count();
    let degrees = sign * k.atan().to_degrees();
    (support >= NEEDED && residual <= 4.0 * sc && degrees.abs() <= MAX_TILT_DEG)
        .then_some(Track { degrees, support })
}

/// The edge readings of one side of a face: the run's depth `own[y]`, kept
/// only where the strip between the frame's border and the run is
/// positively backing up to at most [`EDGE_PX`] (at 300 dpi) before the
/// run (`backing[y]`, the row's backing pixels from that border: the
/// paper's blurred edge is not backing), and dropped where `other` (the
/// other face's runs along the same physical border, already in this
/// face's rows) shows paper further out by more than 6 pixels (at 300 dpi)
/// within a row. A run with print, not backing, in front of it is no edge.
fn readings(own: &[u32], backing: &[u32], other: Option<&[u32]>, sc: f64) -> Vec<Option<f64>> {
    let tol = 6.0 * sc;
    let edge = EDGE_PX * sc;
    own.iter()
        .zip(backing)
        .enumerate()
        .map(|(y, (&d, &b))| {
            if d == 0 || !is_run(d) || b == 0 || f64::from(d) > f64::from(b) + edge {
                return None;
            }
            let d = f64::from(d);
            let beaten = other.is_some_and(|o| {
                o[y.saturating_sub(1)..(y + 2).min(o.len())]
                    .iter()
                    .any(|&e| is_run(e) && f64::from(e) + tol < d)
            });
            (!beaten).then_some(d)
        })
        .collect()
}

/// One physical edge from both faces (the back's angle already mirrored):
/// both, if they agree within [`FACE_AGREEMENT_DEG`], else neither.
fn combine(a: Option<Track>, b: Option<Track>) -> Option<Track> {
    match (a, b) {
        (Some(a), Some(b)) => {
            ((a.degrees - b.degrees).abs() <= FACE_AGREEMENT_DEG).then(|| Track {
                degrees: f64::midpoint(a.degrees, b.degrees),
                support: a.support + b.support,
            })
        }
        (one, other) => one.or(other),
    }
}

/// The sheet's angle in the front's frame, degrees: the better supported
/// of its two side edges, each seen by both faces (the back mirrored, so
/// its left edge is the front's right); 0 if neither edge gives one or the
/// tilt is under [`MIN_TILT_DEG`].
pub(super) fn sheet_angle(front: &Seen, back: Option<&Seen>, sc: f64) -> f64 {
    let side = |seen: &Seen, left: bool, other: Option<&Seen>| {
        let (own, backing, theirs, sign) = if left {
            (
                &seen.runs.left,
                &seen.extents.lead,
                other.map(|o| o.runs.right.as_slice()),
                -1.0,
            )
        } else {
            (
                &seen.runs.right,
                &seen.extents.trail,
                other.map(|o| o.runs.left.as_slice()),
                1.0,
            )
        };
        track(&readings(own, backing, theirs, sc), sign, sc)
    };
    let mirrored = |t: Option<Track>| {
        t.map(|t| Track {
            degrees: -t.degrees,
            ..t
        })
    };
    let back_side = |left| back.and_then(|b| mirrored(side(b, left, Some(front))));
    // The front's left edge is the back's right one, and the other way round.
    let edges = [
        combine(side(front, true, back), back_side(false)),
        combine(side(front, false, back), back_side(true)),
    ];
    let best = edges
        .into_iter()
        .flatten()
        .max_by_key(|t| t.support)
        .map_or(0.0, |t| t.degrees);
    if best.abs() < MIN_TILT_DEG { 0.0 } else { best }
}
