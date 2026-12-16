//! Bleed-through: print of the other side of the same sheet that shows
//! through thin paper, faint and mirrored, and that Vision reads as words.
//!
//! In a duplex job the two sides of a sheet are scanned together, so the
//! other side's pixels are at hand. A word that Vision found on one side is
//! bleed-through when all of these hold:
//!
//! - **It matches the other side, mirrored.** The word's patch of pixels
//!   (its box plus a margin) correlates with the other side's pixels at the
//!   mirrored place: the normalized cross-correlation of the two patches is
//!   at least [`Params::min_ncc`] at the best shift within
//!   [`Params::search`] inches, whole working pixels, never more (the two
//!   sides are scanned by two sensors and are never registered exactly).
//! - **The match is distinctive.** The best correlation a character's width
//!   or more away from the best shift, across or down, is at least
//!   [`Params::min_peak`] lower. Ruled lines, repeated digits and a form's
//!   repeated boxes match the other side at many shifts: such a word is kept.
//! - **It is faint against that print.** The word's contrast (the spread of
//!   its patch between the 5th and 95th percentile of grey) is at most
//!   [`Params::max_ratio`] of the matched patch's contrast on the other side,
//!   and that patch is real print: its contrast is at least
//!   [`Params::min_source_contrast`] grey levels.
//! - **The other side explains all of it.** Fitted as a straight-line
//!   function of the matched patch (as it is, or blurred once or twice, as
//!   the paper spreads ink), the word's patch has no more than
//!   [`Params::max_rest`] grey levels of darkness left over (the spread of
//!   the leftover between its 5th and 98th percentile), and no connected
//!   group of more than [`Params::max_blob`] working pixels is left over
//!   darker than [`Params::blob_level`]. A stroke of its own (a thin rule, a
//!   small digit, a separator), however small a share of the patch, keeps
//!   the word.
//!
//! Requiring all of them keeps pencil, light grey print and stamps: a faint
//! word that does not have the shape of the print behind it does not match
//! and is not explained by it, and a word that matches the other side
//! because it is the source of the other side's own bleed-through is darker
//! than its mirror image, not fainter. Without the other side nothing is
//! judged: faintness alone cannot tell bleed-through from light print (see
//! `DESIGN.md`, Bleed-through, for how the thresholds were set).
//!
//! What the rule cannot tell apart: faint print on one side that is an
//! exact, proportionally fainter mirror copy of the other side's print at
//! the mirrored place looks to it exactly like bleed-through, and is removed.
//!
//! # Frames
//!
//! The mirror is a property of the scanner, so it is taken in each file's
//! own frame (the pixels as its orientation tag shows them, before any turn
//! the orientation step made): a point at column `x` of one side lies behind
//! column `width - x` of the other, on the same row. Vision's boxes are in
//! the frame of the page as shown upright; [`Frame`] maps them back through
//! the page's turn.
//!
//! # Cost
//!
//! Each side is decoded once, to grey, and reduced to about [`WORK_DPI`]
//! ([`Raster`]); every word of the side is judged on that raster. A word
//! whose contrast is too high to be anyone's bleed-through, or whose search
//! area on the other side holds no print, is passed without a search. The
//! search is coarse to fine: every shift on a raster reduced twice more,
//! then the best few refined on the working raster. Correlations are summed
//! in `f64` over centred values, and the other side's sums of grey levels
//! and their squares in whole numbers, so long patches stay exact.

use std::ops::Range;
use std::time::Duration;

use crate::orient::{Orientation, Turn};
use crate::vision::{self, Point};

/// The resolution the sides are compared at, in dots per inch: the scan is
/// reduced by the whole factor that comes nearest.
pub const WORK_DPI: f64 = 150.0;

/// The thresholds of the rule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    /// How far the other side's print may be from the mirrored place, in
    /// inches, in each direction (whole working pixels up to it, never past).
    pub search: f64,
    /// The margin around a word's box, as a fraction of its height.
    pub margin: f64,
    /// The least normalized cross-correlation of a match.
    pub min_ncc: f64,
    /// How much lower than the match the best correlation a character's
    /// width or more away must be.
    pub min_peak: f64,
    /// The most a word's contrast may be of its match's.
    pub max_ratio: f64,
    /// The least contrast, in grey levels, of the other side's patch.
    pub min_source_contrast: f64,
    /// The most darkness, in grey levels, that the other side's patch may
    /// leave unexplained in the word's patch (its spread).
    pub max_rest: f64,
    /// The grey levels of unexplained darkness from which a working pixel
    /// counts towards a stroke of the word's own.
    pub blob_level: f64,
    /// The largest connected group of such pixels, in working pixels, that
    /// a bleed-through word may hold.
    pub max_blob: usize,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            search: 0.2,
            margin: 0.3,
            min_ncc: 0.45,
            min_peak: 0.05,
            max_ratio: 0.5,
            min_source_contrast: 60.0,
            max_rest: 20.0,
            blob_level: 32.0,
            max_blob: 6,
        }
    }
}

/// Whether bleed-through is removed (`--bleed-through`, config key
/// `bleed_through`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Setting {
    /// Remove the other side of the sheet showing through (only where that
    /// side is known): its show-through from the pages the readers read
    /// ([`crate::showthrough`]), and the words that are bleed-through
    /// (this module).
    Remove,
    /// Remove nothing: the readers read the pages as scanned, and every
    /// word Vision found is kept.
    Keep,
}

/// The setting when none is given: the one place it is chosen.
pub const DEFAULT_SETTING: Setting = Setting::Remove;

impl Default for Setting {
    fn default() -> Self {
        DEFAULT_SETTING
    }
}

impl Setting {
    /// `remove` or `keep`.
    ///
    /// # Errors
    /// A message for any other text.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "remove" => Ok(Self::Remove),
            "keep" => Ok(Self::Keep),
            other => Err(format!("must be \"remove\" or \"keep\", got {other:?}")),
        }
    }
}

impl std::fmt::Display for Setting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Remove => "remove",
            Self::Keep => "keep",
        })
    }
}

/// The other side of each page of a run, by position in the run: `None` for
/// a page whose other side is not in the run (a simplex page, a loose image,
/// a sheet whose other side was dropped as blank, or a sheet that could not
/// be told for certain, [`crate::spool::sheet_pairs`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Pairing {
    partner: Vec<Option<usize>>,
}

impl Pairing {
    /// Pages `2k` and `2k + 1` as the front and back of sheet `k` (`scand
    /// process --duplex`); an odd last page has no partner.
    #[must_use]
    pub fn consecutive(pages: usize) -> Self {
        Self {
            partner: (0..pages)
                .map(|p| {
                    let other = p ^ 1;
                    (other < pages).then_some(other)
                })
                .collect(),
        }
    }

    /// `pages` pages, of which each of `pairs` (two positions) are the two
    /// sides of one sheet. A position out of range, or named by more than
    /// one pair, pairs nothing.
    #[must_use]
    pub fn of_pairs(pages: usize, pairs: &[(usize, usize)]) -> Self {
        let mut named = vec![0_u8; pages];
        for &(a, b) in pairs {
            for p in [a, b] {
                if let Some(n) = named.get_mut(p) {
                    *n = n.saturating_add(1);
                }
            }
        }
        let mut partner = vec![None; pages];
        for &(a, b) in pairs {
            if a != b && a < pages && b < pages && named[a] == 1 && named[b] == 1 {
                partner[a] = Some(b);
                partner[b] = Some(a);
            }
        }
        Self { partner }
    }

    /// The partner of `page`, if it has one.
    #[must_use]
    pub fn partner(&self, page: usize) -> Option<usize> {
        self.partner.get(page).copied().flatten()
    }

    /// Each pair once, lower page first.
    #[must_use]
    pub fn pairs(&self) -> Vec<(usize, usize)> {
        self.partner
            .iter()
            .enumerate()
            .filter_map(|(p, q)| q.filter(|&q| q > p).map(|q| (p, q)))
            .collect()
    }

    /// The number of pages it was made for.
    #[must_use]
    pub fn len(&self) -> usize {
        self.partner.len()
    }

    /// Whether it was made for no page.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.partner.is_empty()
    }
}

/// One side's grey pixels at the working resolution, in its file's frame,
/// 255 white.
#[derive(Debug, Clone, PartialEq)]
pub struct Raster {
    width: usize,
    height: usize,
    px: Vec<u8>,
    /// File pixels per raster pixel.
    factor: usize,
    /// The file's size in pixels.
    file: (u32, u32),
    /// The scan's resolution, dots per inch.
    dpi: f64,
}

impl Raster {
    /// `gray` (the whole file, as its tag shows it, `width` x `height`,
    /// scanned at `dpi`) reduced by the whole factor nearest
    /// `dpi / WORK_DPI` (at least 1), each raster pixel the mean of its
    /// block; `None` for a buffer that is not `width * height` bytes, a side
    /// of 0, or a resolution that is not a positive number.
    #[must_use]
    pub fn reduce(gray: &[u8], width: u32, height: u32, dpi: f64) -> Option<Self> {
        let (w, h) = (width as usize, height as usize);
        if w == 0 || h == 0 || gray.len() != w.checked_mul(h)? || !(dpi.is_finite() && dpi > 0.0) {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let factor = ((dpi / WORK_DPI).round().max(1.0) as usize).min(w).min(h);
        let (rw, rh) = (w / factor, h / factor);
        let mut sums = vec![0_u32; rw];
        let mut px = Vec::with_capacity(rw * rh);
        let area = u32::try_from(factor * factor).ok()?;
        for ry in 0..rh {
            sums.fill(0);
            for row in gray[ry * factor * w..(ry + 1) * factor * w].chunks_exact(w) {
                for (sum, block) in sums.iter_mut().zip(row.chunks_exact(factor)) {
                    *sum += block.iter().map(|&v| u32::from(v)).sum::<u32>();
                }
            }
            // A mean of bytes is a byte.
            #[allow(clippy::cast_possible_truncation)]
            px.extend(sums.iter().map(|&s| ((s + area / 2) / area) as u8));
        }
        Some(Self {
            width: rw,
            height: rh,
            px,
            factor,
            file: (width, height),
            dpi,
        })
    }

    /// The raster mirrored left to right: what the other side sees.
    #[must_use]
    pub fn mirrored(&self) -> Self {
        let mut px = Vec::with_capacity(self.px.len());
        for row in self.px.chunks_exact(self.width) {
            px.extend(row.iter().rev());
        }
        Self { px, ..self.clone() }
    }

    /// The raster's width, in its own pixels.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The raster's height, in its own pixels.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// The raster's grey levels, row by row.
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        &self.px
    }

    /// File pixels per raster pixel.
    #[must_use]
    pub fn factor(&self) -> usize {
        self.factor
    }

    /// The raster's own resolution, dots per inch.
    #[allow(clippy::cast_precision_loss)]
    fn working_dpi(&self) -> f64 {
        self.dpi / self.factor as f64
    }

    /// The raster reduced by two (each pixel the mean of a 2 x 2 block).
    fn halved(&self) -> Self {
        let (w, h) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let mut sum = 0_u32;
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let (sx, sy) = (
                        (2 * x + dx).min(self.width - 1),
                        (2 * y + dy).min(self.height - 1),
                    );
                    sum += u32::from(self.px[sy * self.width + sx]);
                }
                // A mean of four bytes is a byte.
                #[allow(clippy::cast_possible_truncation)]
                px.push(((sum + 2) / 4) as u8);
            }
        }
        Self {
            width: w,
            height: h,
            px,
            factor: self.factor * 2,
            file: self.file,
            dpi: self.dpi,
        }
    }
}

/// How a page's coordinates (the page as shown upright, Vision's frame) map
/// to its file's frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    /// The turn the orientation step gave the page.
    pub turn: Turn,
}

impl Frame {
    /// The file-frame point of the upright-frame point `p`, for a file of
    /// `width` x `height` pixels (as its tag shows it).
    #[must_use]
    pub fn to_file(&self, p: Point, width: f64, height: f64) -> Point {
        match self.turn {
            Turn::None => p,
            Turn::Cw90 => Point {
                x: p.y,
                y: height - p.x,
            },
            Turn::Cw180 => Point {
                x: width - p.x,
                y: height - p.y,
            },
            Turn::Cw270 => Point {
                x: width - p.y,
                y: p.x,
            },
        }
    }

    /// The orientation that shows the file turned as the page is.
    #[must_use]
    pub fn orientation(&self) -> Orientation {
        Orientation::Up.then(self.turn)
    }
}

/// What the rule measured of one word.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Features {
    /// The best normalized cross-correlation with the other side, mirrored.
    pub ncc: f64,
    /// The best correlation a character's width or more from the best
    /// shift, across or down (`-1` where none could be measured): how sharp
    /// the match is.
    pub side: f64,
    /// The word's contrast, in grey levels.
    pub own: f64,
    /// The contrast of the matched patch of the other side.
    pub source: f64,
    /// The darkness the matched patch does not explain, in grey levels.
    pub rest: f64,
    /// The largest connected group of working pixels that the matched patch
    /// leaves darker than [`Params::blob_level`].
    pub blob: usize,
    /// The best shift, in raster pixels.
    pub shift: (i32, i32),
}

/// The verdict on one word.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Verdict {
    /// The word is bleed-through.
    pub bleed: bool,
    /// What was measured; `None` for a word that was passed without a
    /// search (no ink, too dark, outside the raster, or nothing behind it).
    pub features: Option<Features>,
}

impl Verdict {
    const PASS: Self = Self {
        bleed: false,
        features: None,
    };
}

/// One word's patch: its rectangle on the working raster.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Patch {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

/// The spread of `values`' grey levels: their 95th percentile less their
/// 5th.
fn contrast(values: impl Iterator<Item = u8>) -> f64 {
    spread(values, 0.05, 0.95)
}

/// The `hi` quantile of `values` less their `lo` quantile.
fn spread(values: impl Iterator<Item = u8>, lo: f64, hi: f64) -> f64 {
    let mut hist = [0_u32; 256];
    let mut n = 0_u32;
    for v in values {
        hist[usize::from(v)] += 1;
        n += 1;
    }
    if n == 0 {
        return 0.0;
    }
    let at = |q: f64| -> usize {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let want = ((f64::from(n) * q).ceil() as u32).max(1);
        let mut seen = 0;
        for (level, &k) in hist.iter().enumerate() {
            seen += k;
            if seen >= want {
                return level;
            }
        }
        255
    };
    #[allow(clippy::cast_precision_loss)]
    let spread = at(hi) as f64 - at(lo) as f64;
    spread
}

/// The pixels of `p` on `r`, row by row.
fn pixels(r: &Raster, p: Patch) -> impl Iterator<Item = u8> + '_ {
    (p.y..p.y + p.h).flat_map(move |y| {
        r.px[y * r.width + p.x..y * r.width + p.x + p.w]
            .iter()
            .copied()
    })
}

/// A patch as zero-mean values and their norm; `None` for a flat patch.
struct Template {
    values: Vec<f64>,
    norm: f64,
    patch: Patch,
}

impl Template {
    fn of(r: &Raster, p: Patch) -> Option<Self> {
        let n = p.w * p.h;
        if n == 0 {
            return None;
        }
        // The mean from a whole-number sum: exact.
        let sum: u64 = pixels(r, p).map(u64::from).sum();
        #[allow(clippy::cast_precision_loss)]
        let mean = sum as f64 / n as f64;
        let values: Vec<f64> = pixels(r, p).map(|v| f64::from(v) - mean).collect();
        let norm = values.iter().map(|v| v * v).sum::<f64>().sqrt();
        (norm > 1.0).then_some(Self {
            values,
            norm,
            patch: p,
        })
    }

    /// The normalized cross-correlation of the template with `other` at the
    /// template's place moved by `shift`; `None` where that is off `other`
    /// or `other` is flat there. The template is centred, so the cross sum
    /// needs no mean of `other`; `other`'s variance comes from whole-number
    /// sums of its levels and their squares.
    fn ncc(&self, other: &Raster, (dx, dy): (i32, i32)) -> Option<f64> {
        let p = self.patch;
        let x = i64::try_from(p.x).ok()? + i64::from(dx);
        let y = i64::try_from(p.y).ok()? + i64::from(dy);
        if x < 0 || y < 0 {
            return None;
        }
        let (x, y) = (usize::try_from(x).ok()?, usize::try_from(y).ok()?);
        if x + p.w > other.width || y + p.h > other.height {
            return None;
        }
        let (mut cross, mut sum, mut sq) = (0.0_f64, 0_u64, 0_u64);
        for (row, template) in self.values.chunks_exact(p.w).enumerate() {
            let start = (y + row) * other.width + x;
            for (&t, &v) in template.iter().zip(&other.px[start..start + p.w]) {
                cross += t * f64::from(v);
                sum += u64::from(v);
                sq += u64::from(v) * u64::from(v);
            }
        }
        let n = u128::try_from(p.w * p.h).ok()?;
        // n * sum of squares - sum^2 = n^2 x variance, exactly.
        let scaled = (n * u128::from(sq)).checked_sub(u128::from(sum) * u128::from(sum))?;
        #[allow(clippy::cast_precision_loss)]
        let var = scaled as f64 / n as f64;
        (var > 1.0).then(|| cross / (self.norm * var.sqrt()))
    }
}

/// The working rasters of one judgement: the side's own, the other side's
/// mirrored, and both reduced twice more for the coarse search.
pub struct Sides<'a> {
    own: &'a Raster,
    other: &'a Raster,
    coarse_own: Raster,
    coarse_other: Raster,
    /// Per pixel of `other`, whether it is print (darker than its paper by
    /// [`Params::min_source_contrast`]), as a summed-area table.
    print: Vec<u32>,
}

impl<'a> Sides<'a> {
    /// `own` against `other_mirrored` ([`Raster::mirrored`] of the other
    /// side).
    #[must_use]
    pub fn new(own: &'a Raster, other_mirrored: &'a Raster, params: &Params) -> Self {
        let coarse_own = own.halved().halved();
        let coarse_other = other_mirrored.halved().halved();
        let paper = f64::from(median(&other_mirrored.px));
        let (w, h) = (other_mirrored.width, other_mirrored.height);
        let mut print = vec![0_u32; (w + 1) * (h + 1)];
        for y in 0..h {
            let mut row = 0;
            for x in 0..w {
                if paper - f64::from(other_mirrored.px[y * w + x]) >= params.min_source_contrast {
                    row += 1;
                }
                print[(y + 1) * (w + 1) + x + 1] = print[y * (w + 1) + x + 1] + row;
            }
        }
        Self {
            own,
            other: other_mirrored,
            coarse_own,
            coarse_other,
            print,
        }
    }

    /// Whether the rectangle `x0..x1, y0..y1` (clipped) of the other side
    /// holds any print.
    fn print_in(&self, x0: i64, y0: i64, x1: i64, y1: i64) -> bool {
        let (w, h) = (self.other.width, self.other.height);
        let clip = |v: i64, max: usize| usize::try_from(v.max(0)).unwrap_or(0).min(max);
        let (x0, x1, y0, y1) = (clip(x0, w), clip(x1, w), clip(y0, h), clip(y1, h));
        if x0 >= x1 || y0 >= y1 {
            return false;
        }
        let at = |x: usize, y: usize| self.print[y * (w + 1) + x];
        at(x1, y1) + at(x0, y0) > at(x0, y1) + at(x1, y0)
    }
}

/// The fewest words of a side that must be bleed-through, at one consistent
/// shift, before the rest of the other side's show-through is painted out of
/// that side too ([`ShowThrough`]); below it only those words are.
pub const MIN_WORDS_FOR_SHOW_THROUGH: usize = 3;

/// The grey levels a show-through pixel may be darker than its share of the
/// other side's print allows ([`Params::max_ratio`] of it): scanner noise.
const SHOW_THROUGH_NOISE: f64 = 12.0;

/// The least darkness, in grey levels below the side's paper, of a pixel
/// that is painted as show-through: a pixel as light as the paper needs no
/// paint.
pub const SHOW_THROUGH_MIN_DARKNESS: f64 = 8.0;

/// Where a side shows the other side of its sheet through the paper, beyond
/// the words Vision read there: the working-raster pixels (in the side's own
/// file frame) behind which the other side has print, at the shift the
/// side's bleed-through words matched at, that are darker than the paper
/// ([`SHOW_THROUGH_MIN_DARKNESS`]) and faint enough to be that print's
/// show-through. Grown by one working pixel, because the paper spreads ink,
/// but only into pixels that are themselves darker than the paper and faint
/// enough against the print beside them. Painted out of what the readers
/// see, so that they are not shown faint mirrored text that Vision did not
/// read as words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShowThrough {
    width: usize,
    height: usize,
    factor: usize,
    mask: Vec<bool>,
}

impl ShowThrough {
    /// The show-through of `own` from `other_mirrored` at `shift` (own pixel
    /// `p` lies over the other side's mirrored pixel `p + shift`).
    #[must_use]
    pub fn of(own: &Raster, other_mirrored: &Raster, shift: (i32, i32), params: &Params) -> Self {
        let (w, h) = (own.width, own.height);
        let own_paper = f64::from(median(&own.px));
        let other_paper = f64::from(median(&other_mirrored.px));
        // Per own pixel: the print behind it (0 off the other side) and its
        // own darkness.
        let mut source = vec![0.0_f64; w * h];
        let (dx, dy) = (i64::from(shift.0), i64::from(shift.1));
        let index = |v: usize, d: i64, max: usize| {
            i64::try_from(v)
                .ok()
                .and_then(|v| usize::try_from(v + d).ok())
                .filter(|&s| s < max)
        };
        for y in 0..h {
            let Some(sy) = index(y, dy, other_mirrored.height) else {
                continue;
            };
            for x in 0..w {
                if let Some(sx) = index(x, dx, other_mirrored.width) {
                    source[y * w + x] =
                        other_paper - f64::from(other_mirrored.px[sy * other_mirrored.width + sx]);
                }
            }
        }
        let darkness = |i: usize| own_paper - f64::from(own.px[i]);
        let faint = |i: usize, print: f64| {
            let d = darkness(i);
            d >= SHOW_THROUGH_MIN_DARKNESS && d <= params.max_ratio * print + SHOW_THROUGH_NOISE
        };
        let seed: Vec<bool> = (0..w * h)
            .map(|i| source[i] >= params.min_source_contrast && faint(i, source[i]))
            .collect();
        // Grown by one pixel into the pixels that are faint against the
        // print behind them or behind the seed beside them.
        let mut mask = seed.clone();
        for y in 0..h {
            for x in 0..w {
                if !seed[y * w + x] {
                    continue;
                }
                let print = source[y * w + x];
                for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                    for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        let n = ny * w + nx;
                        if !mask[n] && faint(n, print.max(source[n])) {
                            mask[n] = true;
                        }
                    }
                }
            }
        }
        Self {
            width: w,
            height: h,
            factor: own.factor,
            mask,
        }
    }

    /// How many working pixels are marked.
    #[must_use]
    pub fn count(&self) -> usize {
        self.mask.iter().filter(|&&m| m).count()
    }

    /// Whether the pixel `(x, y)` of the page as shown (`width` x `height`
    /// pixels, turned from its file as `frame` says) is show-through.
    #[must_use]
    pub fn covers(&self, frame: Frame, (x, y): (u32, u32), (width, height): (u32, u32)) -> bool {
        let (fw, fh) = match frame.turn {
            Turn::Cw90 | Turn::Cw270 => (height, width),
            Turn::None | Turn::Cw180 => (width, height),
        };
        let centre = Point {
            x: f64::from(x) + 0.5,
            y: f64::from(y) + 0.5,
        };
        let file = frame.to_file(centre, f64::from(fw), f64::from(fh));
        #[allow(clippy::cast_precision_loss)]
        let factor = self.factor as f64;
        if !(file.x >= 0.0 && file.y >= 0.0) {
            return false;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (rx, ry) = ((file.x / factor) as usize, (file.y / factor) as usize);
        rx < self.width && ry < self.height && self.mask[ry * self.width + rx]
    }
}

/// The shift most of `verdicts`' bleed-through words matched at (the median
/// of each coordinate), if at least [`MIN_WORDS_FOR_SHOW_THROUGH`] of them
/// matched within 2 working pixels of it and those are more than half of
/// them.
#[must_use]
pub fn sheet_shift(verdicts: &[Verdict]) -> Option<(i32, i32)> {
    let shifts: Vec<(i32, i32)> = verdicts
        .iter()
        .filter(|v| v.bleed)
        .filter_map(|v| v.features.map(|f| f.shift))
        .collect();
    if shifts.len() < MIN_WORDS_FOR_SHOW_THROUGH {
        return None;
    }
    let middle = |mut values: Vec<i32>| {
        values.sort_unstable();
        values[values.len() / 2]
    };
    let shift = (
        middle(shifts.iter().map(|s| s.0).collect()),
        middle(shifts.iter().map(|s| s.1).collect()),
    );
    // Within 2 working pixels of it (about 0.013 in at 150 dpi), or the paper
    // is not lying still against itself.
    let near = shifts
        .iter()
        .filter(|s| (s.0 - shift.0).abs() <= 2 && (s.1 - shift.1).abs() <= 2)
        .count();
    (near >= MIN_WORDS_FOR_SHOW_THROUGH && 2 * near > shifts.len()).then_some(shift)
}

fn median(px: &[u8]) -> u8 {
    let mut hist = [0_usize; 256];
    for &v in px {
        hist[usize::from(v)] += 1;
    }
    let mut seen = 0;
    for (level, &k) in hist.iter().enumerate() {
        seen += k;
        if 2 * seen >= px.len() {
            // A level is a byte.
            #[allow(clippy::cast_possible_truncation)]
            return level as u8;
        }
    }
    255
}

/// The working-raster patch of a word: its box (Vision's frame) mapped to
/// the file's frame and reduced, grown by `margin` x its height, clipped.
fn patch_of(word: &vision::Word, frame: Frame, own: &Raster, margin: f64) -> Option<Patch> {
    let b = word.bounds;
    let (fw, fh) = (f64::from(own.file.0), f64::from(own.file.1));
    let corners = [
        Point { x: b.x, y: b.y },
        Point {
            x: b.x + b.width,
            y: b.y,
        },
        Point {
            x: b.x + b.width,
            y: b.y + b.height,
        },
        Point {
            x: b.x,
            y: b.y + b.height,
        },
    ]
    .map(|p| frame.to_file(p, fw, fh));
    if !corners.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let f = own.factor as f64;
    let x0 = corners.iter().map(|p| p.x).fold(f64::INFINITY, f64::min) / f;
    let x1 = corners
        .iter()
        .map(|p| p.x)
        .fold(f64::NEG_INFINITY, f64::max)
        / f;
    let y0 = corners.iter().map(|p| p.y).fold(f64::INFINITY, f64::min) / f;
    let y1 = corners
        .iter()
        .map(|p| p.y)
        .fold(f64::NEG_INFINITY, f64::max)
        / f;
    // The text height: the box's smaller side (a turned word is tall).
    let grow = margin * (x1 - x0).min(y1 - y0);
    #[allow(clippy::cast_precision_loss)]
    let (w, h) = (own.width as f64, own.height as f64);
    let (x0, y0) = ((x0 - grow).floor().max(0.0), (y0 - grow).floor().max(0.0));
    let (x1, y1) = ((x1 + grow).ceil().min(w), (y1 + grow).ceil().min(h));
    if x1 - x0 < 4.0 || y1 - y0 < 4.0 {
        return None;
    }
    // Whole numbers inside the raster.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Some(Patch {
        x: x0 as usize,
        y: y0 as usize,
        w: (x1 - x0) as usize,
        h: (y1 - y0) as usize,
    })
}

/// How many coarse peaks are refined on the working raster.
const REFINE: usize = 3;

/// The search radius in working pixels for `search` inches on a raster of
/// `dpi`: the whole pixels within it, so a shift never reaches past it.
fn radius(search: f64, dpi: f64) -> i32 {
    #[allow(clippy::cast_possible_truncation)]
    let r = (search * dpi).floor().clamp(0.0, f64::from(i32::MAX / 8)) as i32;
    r
}

/// The best correlation of the word's patch `p` (its template `fine`) with
/// the other side within `r` working pixels, and its shift: the coarse
/// rasters are searched at every shift and the best [`REFINE`] peaks refined
/// on the working ones. A word too small for the coarse raster is searched
/// at every shift of the working one. No shift past `r` is taken.
fn best_match(sides: &Sides<'_>, p: Patch, fine: &Template, r: i32) -> Option<(f64, (i32, i32))> {
    let rc = (r + 3) / 4;
    let cp = Patch {
        x: p.x / 4,
        y: p.y / 4,
        w: (p.w / 4).max(1),
        h: (p.h / 4).max(1),
    };
    let mut peaks: Vec<(f64, (i32, i32))> = Vec::new();
    if let Some(coarse) = (cp.w >= 3 && cp.h >= 2)
        .then(|| Template::of(&sides.coarse_own, cp))
        .flatten()
    {
        for dy in -rc..=rc {
            for dx in -rc..=rc {
                if let Some(c) = coarse.ncc(&sides.coarse_other, (dx, dy)) {
                    peaks.push((c, (dx, dy)));
                }
            }
        }
        peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
        peaks.truncate(REFINE);
    }
    let mut best: Option<(f64, (i32, i32))> = None;
    let mut consider = |shift: (i32, i32)| {
        if shift.0.abs() > r || shift.1.abs() > r {
            return;
        }
        if let Some(c) = fine.ncc(sides.other, shift)
            && best.is_none_or(|b| c > b.0)
        {
            best = Some((c, shift));
        }
    };
    if peaks.is_empty() {
        for dy in -r..=r {
            for dx in -r..=r {
                consider((dx, dy));
            }
        }
    } else {
        for &(_, (cx, cy)) in &peaks {
            for dy in -5..=5 {
                for dx in -5..=5 {
                    consider((4 * cx + dx, 4 * cy + dy));
                }
            }
        }
    }
    best
}

/// The best correlation of `fine` a character's width (`step` working
/// pixels) to twice that away from `shift`, across (rows within one) or down
/// (columns within one); `None` where no such shift is on the raster.
fn side_lobe(sides: &Sides<'_>, fine: &Template, shift: (i32, i32), step: i32) -> Option<f64> {
    let away = |c: i32| (c - 2 * step..=c - step).chain(c + step..=c + 2 * step);
    let across = (shift.1 - 1..=shift.1 + 1).flat_map(|dy| away(shift.0).map(move |dx| (dx, dy)));
    let down = (shift.0 - 1..=shift.0 + 1).flat_map(|dx| away(shift.1).map(move |dy| (dx, dy)));
    across
        .chain(down)
        .filter_map(|s| fine.ncc(sides.other, s))
        .reduce(f64::max)
}

/// Judge one word's patch `p` (working raster) against the other side.
fn judge_patch(sides: &Sides<'_>, p: Patch, params: &Params) -> Verdict {
    let own = contrast(pixels(sides.own, p));
    // No ink, or darker than any bleed-through could be.
    if own < 4.0 || own > params.max_ratio * 255.0 {
        return Verdict::PASS;
    }
    let dpi = sides.own.working_dpi();
    let r = radius(params.search, dpi);
    let ix = |v: usize| i64::try_from(v).unwrap_or(i64::MAX);
    if !sides.print_in(
        ix(p.x) - i64::from(r),
        ix(p.y) - i64::from(r),
        ix(p.x + p.w) + i64::from(r),
        ix(p.y + p.h) + i64::from(r),
    ) {
        return Verdict::PASS;
    }
    let Some(fine) = Template::of(sides.own, p) else {
        return Verdict::PASS;
    };
    let Some((ncc, shift)) = best_match(sides, p, &fine, r) else {
        return Verdict::PASS;
    };
    // A character's width: about 0.06 in.
    #[allow(clippy::cast_possible_truncation)]
    let step = (0.06 * dpi).round().max(2.0) as i32;
    let side = side_lobe(sides, &fine, shift, step);
    let moved = Patch {
        x: usize::try_from(i64::try_from(p.x).unwrap_or(0) + i64::from(shift.0)).unwrap_or(0),
        y: usize::try_from(i64::try_from(p.y).unwrap_or(0) + i64::from(shift.1)).unwrap_or(0),
        ..p
    };
    let source = contrast(pixels(sides.other, moved));
    let left = unexplained(sides.own, p, sides.other, moved, params.blob_level);
    // A match that cannot be told from its neighbours' is no match.
    let distinct = side.is_some_and(|s| ncc - s >= params.min_peak);
    let bleed = ncc >= params.min_ncc
        && distinct
        && source >= params.min_source_contrast
        && own <= params.max_ratio * source
        && left.rest <= params.max_rest
        && left.blob <= params.max_blob;
    Verdict {
        bleed,
        features: Some(Features {
            ncc,
            side: side.unwrap_or(-1.0),
            own,
            source,
            rest: left.rest,
            blob: left.blob,
            shift,
        }),
    }
}

/// What the other side's patch leaves unexplained in a word's patch.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Left {
    /// The spread of the leftover darkness, grey levels ([`leftover`]).
    rest: f64,
    /// The largest connected group of pixels left darker than the level
    /// asked for ([`largest_blob`]).
    blob: usize,
}

/// How much darker than the other side explains the word's patch `word` is:
/// the patch fitted as a straight-line function of the other side's patch
/// `source` (as it is, or blurred once or twice by the paper, whichever
/// leaves the least spread), and of the darkness left over, its spread (its
/// 5th to 98th percentile) and its largest connected group of pixels darker
/// than `level`. Bleed-through leaves only noise; a word printed over
/// bleed-through leaves its strokes.
fn unexplained(own: &Raster, word: Patch, other: &Raster, source: Patch, level: f64) -> Left {
    let ys: Vec<f64> = pixels(own, word).map(f64::from).collect();
    if ys.is_empty() || source.w != word.w || source.h != word.h {
        return Left {
            rest: f64::INFINITY,
            blob: usize::MAX,
        };
    }
    let border = BLUR_BORDER;
    let (cols, rows) = (source.w + 2 * border, source.h + 2 * border);
    let mut grid: Vec<f64> = Vec::with_capacity(cols * rows);
    for row in 0..rows {
        let sy = (source.y + row)
            .saturating_sub(border)
            .min(other.height - 1);
        for col in 0..cols {
            let sx = (source.x + col).saturating_sub(border).min(other.width - 1);
            grid.push(f64::from(other.px[sy * other.width + sx]));
        }
    }
    let mut best: Option<(f64, Vec<f64>)> = None;
    for pass in 0..=border {
        if pass > 0 {
            grid = blurred(&grid, cols, rows);
        }
        let xs: Vec<f64> = (0..source.h)
            .flat_map(|row| {
                let start = (row + border) * cols + border;
                grid[start..start + source.w].iter().copied()
            })
            .collect();
        let left = residual(&xs, &ys);
        let rest = leftover(&left);
        if best.as_ref().is_none_or(|(b, _)| rest < *b) {
            best = Some((rest, left));
        }
    }
    let Some((rest, left)) = best else {
        return Left {
            rest: f64::INFINITY,
            blob: usize::MAX,
        };
    };
    Left {
        rest,
        blob: largest_blob(&left, word.w, level),
    }
}

/// How many times [`unexplained`] blurs the other side's patch, and so the
/// border it reads around it.
const BLUR_BORDER: usize = 2;

/// `grid` (`w` x `h`) blurred by the binomial kernel 1 2 1 across and down;
/// the outermost pixels are kept.
fn blurred(grid: &[f64], w: usize, h: usize) -> Vec<f64> {
    let mut across = grid.to_vec();
    for y in 0..h {
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            across[i] = (grid[i - 1] + 2.0 * grid[i] + grid[i + 1]) / 4.0;
        }
    }
    let mut down = across.clone();
    for y in 1..h.saturating_sub(1) {
        for x in 0..w {
            let i = y * w + x;
            down[i] = (across[i - w] + 2.0 * across[i] + across[i + w]) / 4.0;
        }
    }
    down
}

/// Per value of `ys`, how much darker it is than its best straight-line fit
/// (of slope at least zero) on `xs` predicts, in grey levels (0 where it is
/// not darker).
fn residual(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    #[allow(clippy::cast_precision_loss)]
    let n = ys.len() as f64;
    let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (x, y) in xs.iter().zip(ys) {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx) * (x - mx);
    }
    // Bleed-through darkens where the other side is dark: a slope of at
    // least zero.
    let slope = if sxx > 0.0 { (sxy / sxx).max(0.0) } else { 0.0 };
    xs.iter()
        .zip(ys)
        .map(|(x, y)| (my + slope * (x - mx) - y).max(0.0))
        .collect()
}

/// The upper spread of the leftover darkness `left`, in whole grey levels,
/// up to its 98th percentile: a word that Vision ran together with
/// bleed-through keeps a few strokes.
fn leftover(left: &[f64]) -> f64 {
    // Whole grey levels, clamped to a byte.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let levels = left.iter().map(|v| v.round().clamp(0.0, 255.0) as u8);
    spread(levels, 0.05, 0.98)
}

/// The size of the largest group of pixels of `left` (rows of `width`) at
/// `level` or more that touch, corners included.
fn largest_blob(left: &[f64], width: usize, level: f64) -> usize {
    if width == 0 {
        return 0;
    }
    let height = left.len() / width;
    let mut seen: Vec<bool> = left.iter().map(|&v| v < level).collect();
    let mut largest = 0;
    let mut stack = Vec::new();
    for start in 0..left.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let mut size = 0;
        while let Some(i) = stack.pop() {
            size += 1;
            let (x, y) = (i % width, i / width);
            for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let n = ny * width + nx;
                    if !seen[n] {
                        seen[n] = true;
                        stack.push(n);
                    }
                }
            }
        }
        largest = largest.max(size);
    }
    largest
}

/// The verdict on every word of `page` (line by line, word by word), whose
/// boxes are in the upright frame `frame` of the file `sides` was made from.
#[must_use]
pub fn judge(
    page: &vision::Page,
    frame: Frame,
    sides: &Sides<'_>,
    params: &Params,
) -> Vec<Verdict> {
    page.lines
        .iter()
        .flat_map(|l| &l.words)
        .map(
            |word| match patch_of(word, frame, sides.own, params.margin) {
                Some(p) => judge_patch(sides, p, params),
                None => Verdict::PASS,
            },
        )
        .collect()
}

/// A word's contrast on `raster` as the rule measures it (the spread of its
/// patch, its box in the frame `frame` grown by `margin` x its height,
/// between the 5th and 95th percentile of grey: about the paper level less
/// the level of its ink), in grey levels; `None` for a word whose patch is
/// not on the raster.
#[must_use]
pub fn word_contrast(
    word: &vision::Word,
    frame: Frame,
    raster: &Raster,
    margin: f64,
) -> Option<f64> {
    patch_of(word, frame, raster, margin).map(|p| contrast(pixels(raster, p)))
}

/// How much the two sides' widths, and their heights, may differ, as a
/// fraction of the larger: beyond it the mirror of one is not the other's
/// place, and nothing is judged.
pub const MAX_SIZE_DIFFERENCE: f64 = 0.02;

/// Whether two sides of `a` and `b` file pixels can be compared: their
/// widths differ by at most [`MAX_SIZE_DIFFERENCE`], and so do their
/// heights.
#[must_use]
pub fn sizes_comparable(a: (u32, u32), b: (u32, u32)) -> bool {
    let near = |p: u32, q: u32| {
        let (p, q) = (f64::from(p), f64::from(q));
        (p - q).abs() <= MAX_SIZE_DIFFERENCE * p.max(q)
    };
    near(a.0, b.0) && near(a.1, b.1)
}

/// Whether the rasters of a sheet's two sides can be compared: their files'
/// sizes are comparable ([`sizes_comparable`]), they were scanned at the same
/// resolution (to a millionth of a dot per inch) and are reduced by the same
/// factor.
#[must_use]
pub fn comparable(a: &Raster, b: &Raster) -> bool {
    sizes_comparable(a.file, b.file) && (a.dpi - b.dpi).abs() <= 1e-6 && a.factor == b.factor
}

/// What was removed from one page.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    /// Vision's words before.
    pub words: usize,
    /// Words the rule judged bleed-through.
    pub judged: usize,
    /// Words removed as bleed-through.
    pub removed_words: usize,
    /// Lines removed whole (all their words were bleed-through).
    pub removed_lines: usize,
    /// Words judged bleed-through and kept because their place could not
    /// be painted out (no reliable paper colour around them).
    pub kept_unpainted: usize,
    /// Whether the page the readers see was painted; `false` where no
    /// reader or later step sees it.
    pub painted: bool,
    /// Layout blocks before the removal.
    pub blocks_before: usize,
    /// Layout blocks after it.
    pub blocks_after: usize,
    /// The time the step took on the page (decoding both sides included).
    pub elapsed: Duration,
    /// Why the page was not judged, or its removal was skipped, if so
    /// (counts and kinds only).
    pub skipped: Option<String>,
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(why) = &self.skipped {
            if self.judged > 0 {
                return write!(
                    f,
                    "bleed-through: removal skipped, {} of {} words judged bleed-through kept ({why})",
                    self.judged, self.words
                );
            }
            return write!(f, "bleed-through: not checked ({why})");
        }
        if self.removed_words == 0 {
            write!(f, "bleed-through: none of {} words", self.words)?;
        } else {
            write!(
                f,
                "bleed-through: removed {} of {} words, {} whole lines; blocks {} -> {}",
                self.removed_words,
                self.words,
                self.removed_lines,
                self.blocks_before,
                self.blocks_after,
            )?;
            if !self.painted {
                write!(f, "; not painted (nothing reads the page)")?;
            }
        }
        if self.kept_unpainted > 0 {
            write!(
                f,
                "; {} kept (no paper colour to paint them with)",
                self.kept_unpainted
            )?;
        }
        write!(f, " ({} ms)", self.elapsed.as_millis())
    }
}

/// A piece of a kept line that is never painted: its corners and box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Piece {
    /// The line's text quadrilateral cut to the piece's words.
    pub corners: [Point; 4],
    /// The union of the piece's words' boxes.
    pub bounds: vision::Rect,
}

/// What [`remove`] took from a page.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Removal {
    /// The removed words, in page order.
    pub words: Vec<vision::Word>,
    /// How many lines lost every word.
    pub lines: usize,
    /// Per line left on the page, the pieces of it to protect when the page
    /// is painted: `None` for a line that lost no word (the whole line is
    /// protected), else one piece per run of words that kept their
    /// neighbours, so the protection never bridges a removed word.
    pub pieces: Vec<Option<Vec<Piece>>>,
}

/// Remove the words `bleed` marks (one entry per word, line by line) from
/// `page`. A line that loses every word goes; a line that keeps some has its
/// text made of the words it keeps, joined by spaces (its candidates become
/// that text alone), its box the union of their boxes and its corners cut
/// along its text to their extent.
pub fn remove(page: &mut vision::Page, bleed: &[bool]) -> Removal {
    let mut flags = bleed.iter().copied();
    let mut removal = Removal::default();
    let lines = std::mem::take(&mut page.lines);
    for mut line in lines {
        let marks: Vec<bool> = line
            .words
            .iter()
            .map(|_| flags.next().unwrap_or(false))
            .collect();
        if !marks.iter().any(|&m| m) {
            page.lines.push(line);
            removal.pieces.push(None);
            continue;
        }
        // The runs of kept words that no removed word splits.
        let mut runs: Vec<Range<usize>> = Vec::new();
        let mut kept_index = 0;
        let mut open = false;
        for &m in &marks {
            if m {
                open = false;
            } else {
                match (open, runs.last_mut()) {
                    (true, Some(run)) => run.end = kept_index + 1,
                    _ => runs.push(kept_index..kept_index + 1),
                }
                open = true;
                kept_index += 1;
            }
        }
        let (gone, kept): (Vec<_>, Vec<_>) = line.words.drain(..).zip(marks).partition(|(_, m)| *m);
        removal.words.extend(gone.into_iter().map(|(w, _)| w));
        let kept: Vec<vision::Word> = kept.into_iter().map(|(w, _)| w).collect();
        if kept.is_empty() {
            removal.lines += 1;
            continue;
        }
        let pieces = runs
            .iter()
            .map(|run| Piece {
                corners: cut_corners(&line.corners, &kept[run.clone()]),
                bounds: union_bounds(&kept[run.clone()]),
            })
            .collect();
        line.text = kept
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        line.candidates = vec![line.text.clone()];
        line.corners = cut_corners(&line.corners, &kept);
        line.bounds = union_bounds(&kept);
        line.words = kept;
        page.lines.push(line);
        removal.pieces.push(Some(pieces));
    }
    removal
}

/// The union of the words' boxes.
fn union_bounds(words: &[vision::Word]) -> vision::Rect {
    let x0 = words
        .iter()
        .map(|w| w.bounds.x)
        .fold(f64::INFINITY, f64::min);
    let y0 = words
        .iter()
        .map(|w| w.bounds.y)
        .fold(f64::INFINITY, f64::min);
    let x1 = words
        .iter()
        .map(|w| w.bounds.right())
        .fold(f64::NEG_INFINITY, f64::max);
    let y1 = words
        .iter()
        .map(|w| w.bounds.y + w.bounds.height)
        .fold(f64::NEG_INFINITY, f64::max);
    vision::Rect {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    }
}

/// The line's corners (`c`: top-left, top-right, bottom-right, bottom-left
/// of its text) cut along the text to the extent of `words`: the positions of
/// the words' corners along the top edge give the fraction kept.
fn cut_corners(c: &[Point; 4], words: &[vision::Word]) -> [Point; 4] {
    let (ux, uy) = (c[1].x - c[0].x, c[1].y - c[0].y);
    let len2 = ux * ux + uy * uy;
    if !(len2.is_finite() && len2 > 0.0) {
        return *c;
    }
    let along = |p: &Point| ((p.x - c[0].x) * ux + (p.y - c[0].y) * uy) / len2;
    let ts: Vec<f64> = words
        .iter()
        .flat_map(|w| w.corners.iter().map(along))
        .filter(|t| t.is_finite())
        .collect();
    if ts.is_empty() {
        return *c;
    }
    let t0 = ts
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .clamp(0.0, 1.0);
    let t1 = ts
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .clamp(0.0, 1.0);
    if t1 <= t0 {
        return *c;
    }
    let lerp = |a: Point, b: Point, t: f64| Point {
        x: a.x + (b.x - a.x) * t,
        y: a.y + (b.y - a.y) * t,
    };
    [
        lerp(c[0], c[1], t0),
        lerp(c[0], c[1], t1),
        lerp(c[3], c[2], t1),
        lerp(c[3], c[2], t0),
    ]
}

#[cfg(test)]
mod tests;
