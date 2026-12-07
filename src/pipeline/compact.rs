//! The page input policy of `engine:ovis`: crop a page to its ink, shrink its
//! blank bands, and scale it so its smallest print is a set height at the
//! model's input, instead of a fixed pixel budget.
//!
//! The model reads a page in time that grows with the pixels it is given. A
//! page that is a third white paper, read at a scale chosen for its smallest
//! print and not for its size, takes about half the time of the same page
//! read whole at the pixel budget. Two independent options ask for this
//! ([`PagePolicy`]): `compact` crops and shrinks, `glyph_px` scales. Both are
//! off by default, and a page that cannot safely be reshaped is sent as
//! scanned. The reading that comes back is plain text, read against Vision's
//! words by their order alone, so nothing maps back to the scan.
//!
//! This module is pure: [`plan`] takes the page's colour pixels and Vision's
//! reading of it and returns either a [`Plan`] (the kept rows and columns,
//! and the size to scale them to) or the [`Reason`] the page is left as
//! scanned. The pixels are cut and scaled elsewhere
//! ([`Cutter::reshape_page`](super::crop::Cutter::reshape_page)).
//!
//! # What is ink
//!
//! The paper is found per tile: the page is split into [`TILE`] x [`TILE`]
//! pixel tiles, and each tile's paper is the median of each of its red, green
//! and blue values. A tile whose median brightness is below
//! [`MIN_MEDIAN_GREY`] is ink as a whole (dark ground or dense print is never
//! removed). Elsewhere a pixel is ink if any of its channels differs from its
//! tile's paper by [`INK_DELTA`] or more, so pale pencil on white and a
//! coloured stamp are ink, and so is writing on a locally white patch of a
//! grey page. An ink pixel counts only if one of its 8 neighbours is ink too
//! (a lone pixel is dust). A row or a column is an ink row or column if it
//! has one counted ink pixel, or lies inside a line box of Vision grown by a
//! quarter of the line's height.
//!
//! # Compaction
//!
//! The page is cropped to the bounding box of the ink rows and columns plus a
//! margin of one median line height. Inside the crop, a run of rows that are
//! not ink longer than 1.5 median line heights is shrunk to that length, and
//! so is a run of columns that are not ink (blank over the full height of the
//! page) longer than 2 line heights; the ends of the run stay, the middle goes.
//! A row or column that is ink is never removed.
//!
//! # Print size
//!
//! The height of a word is its side across the text (the mean of the two side
//! edges of Vision's quadrilateral, so a rotated word is measured across its
//! text and not along it), or its box's height if the quadrilateral gives
//! none. The smallest print is the 5th percentile of these over the words with
//! at least two letters or digits. The page is scaled by
//! `min(1, max(target / smallest, LEGIBLE_PX / least))`, where `least` is the
//! height of the least word with any letter or digit: no word is made smaller
//! than [`LEGIBLE_PX`] by the scaling, so a footnote among large print is not
//! shrunk out of reading. The page is only ever made smaller. The pixel count
//! at the model's input is the kept area times the scale squared, at least the
//! model's minimum of 448 x 448 and at most the reader's budget; the size is
//! rounded to a multiple of 32, the grid the server would resize the page to
//! ([`fit_grid`]), so it does not resize it again, and is never larger than
//! the kept pixels in either side unless they are fewer than 448 x 448.
//!
//! # When in doubt, the page is sent as scanned
//!
//! A page whose median brightness is below 128 (white print on dark, or a
//! dark scan), a page Vision found no words on or fewer than
//! [`MIN_WORDS`] words of at least two letters or digits (too few to measure
//! the smallest print), a page without a usable median line height, a page
//! whose size is not the size Vision read, a page whose orientation tag is not
//! upright (Vision's boxes may be in another frame; checked by the caller
//! from the header), a page whose working memory would pass
//! [`MAX_WORKING_BYTES`], and a page whose size does not come out on an exact
//! grid are left as scanned. Compaction that would keep more than 90 % of the
//! area is not done (the page is then only scaled, if it is to be). A page
//! that would come out the size the server gives it is sent as scanned.
//!
//! Ink is a pixel that differs from the local paper: scanner edge shadows and
//! show-through from the other side are not handled, and a mark that differs
//! from its tile's paper by less than 16 levels in every channel and that
//! Vision did not see is not ink.

use std::fmt;
use std::ops::Range;

use crate::imageio::{PageShape, RgbaImage};
use crate::reader::PagePolicy;
use crate::vision;

/// The model's minimum pixels per page (448 x 448).
pub const MIN_PIXELS: usize = 448 * 448;

/// The multiple of 32 that both sides of the model's input are.
pub const GRID: usize = 32;

/// The model's patch side in pixels.
pub const PATCH: usize = 16;

/// The longest side to shortest side the model's image processor accepts.
pub const MAX_ASPECT_RATIO: f64 = 200.0;

/// A page whose median brightness is below this is not reshaped, and a tile
/// whose median brightness is below this is ink as a whole.
pub const MIN_MEDIAN_GREY: u8 = 128;

/// The side of a tile, in pixels, in which the paper is found.
pub const TILE: usize = 64;

/// A pixel with a channel this far from its tile's paper is ink.
pub const INK_DELTA: u8 = 16;

/// No word is scaled below this height, in pixels, by the print size.
pub const LEGIBLE_PX: f64 = 12.0;

/// A page whose decode and reshape would take more working memory than this
/// is sent as scanned without being decoded.
pub const MAX_WORKING_BYTES: u64 = 512 * 1024 * 1024;

/// A line box of Vision is grown by this fraction of the line's height.
pub const BOX_PAD: f64 = 0.25;

/// The line height a box's padding is taken from is at most this many pixels
/// when it comes from the box (a rotated line's box is large).
pub const BOX_PAD_CAP: f64 = 200.0;

/// The margin kept around the ink, in median line heights.
pub const MARGIN_LINES: f64 = 1.0;

/// The longest blank band of rows kept, in median line heights.
pub const ROW_GAP_LINES: f64 = 1.5;

/// The longest blank band of columns kept, in median line heights.
pub const COLUMN_GAP_LINES: f64 = 2.0;

/// The shortest band kept, in pixels.
pub const MIN_GAP: usize = 4;

/// Compaction that keeps more than this fraction of the area is not done.
pub const MAX_KEPT: f64 = 0.9;

/// The fewest words of at least two letters or digits a page needs.
pub const MIN_WORDS: usize = 5;

/// The percentile of the word heights that is the smallest print.
pub const PERCENTILE: f64 = 0.05;

/// Why scaling to the print size changes nothing for a page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoScaling {
    /// Scaling was not asked for.
    NotAsked,
    /// The scale is 1: the smallest print is at or below the target, or the
    /// smallest word is at the legibility floor.
    NoShrink,
    /// The scale is below 1, but the page and the scaled page both come out
    /// at the same pixel limit (the cap or the model's minimum).
    SamePixelLimit,
}

/// Why a page is sent as scanned.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reason {
    /// Vision gave no reading of the page.
    NoVision,
    /// The page's size is not the size Vision read.
    SizeMismatch,
    /// The page's median brightness is below [`MIN_MEDIAN_GREY`].
    DarkPage {
        /// The median brightness, 0 to 255.
        median: u8,
    },
    /// Vision found no words.
    NoWords,
    /// Fewer than [`MIN_WORDS`] words of at least two letters or digits.
    FewWords {
        /// How many there were.
        words: usize,
    },
    /// No line of Vision gives a usable text height.
    NoLineHeight,
    /// The size that results is not an exact grid within the budget.
    BadGrid,
    /// The image says it is not upright (an orientation tag other than 1):
    /// Vision's boxes may be in another frame than the pixels.
    Turned {
        /// The orientation tag.
        orientation: u32,
    },
    /// The page's working memory would pass [`MAX_WORKING_BYTES`]; it was not
    /// decoded.
    TooLarge {
        /// The estimate, in mebibytes.
        mebibytes: u64,
    },
    /// Reshaping would not change what the server is sent.
    NoGain {
        /// The fraction of the area compaction would keep, if compaction was
        /// asked for.
        kept: Option<f64>,
        /// Why scaling to the print size would not, if it was asked for.
        scaling: NoScaling,
    },
    /// The page could not be decoded, cut or encoded.
    Failed,
}

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoVision => f.write_str("Vision gave no reading of the page"),
            Self::SizeMismatch => f.write_str("the page is not the size Vision read"),
            Self::DarkPage { median } => write!(f, "the page is dark (median grey {median})"),
            Self::NoWords => f.write_str("Vision found no words"),
            Self::FewWords { words } => write!(
                f,
                "only {words} words of at least two letters or digits (the smallest print needs {MIN_WORDS})"
            ),
            Self::NoLineHeight => f.write_str("no line of Vision gives a text height"),
            Self::BadGrid => f.write_str("the size does not come out on an exact grid"),
            Self::Turned { orientation } => {
                write!(f, "the image is turned (orientation {orientation})")
            }
            Self::TooLarge { mebibytes } => write!(
                f,
                "the page would take about {mebibytes} MiB to reshape (the limit is {} MiB)",
                MAX_WORKING_BYTES / (1024 * 1024)
            ),
            Self::NoGain { kept, scaling } => {
                let mut parts = Vec::new();
                if let Some(kept) = kept {
                    parts.push(format!(
                        "compaction would keep {:.0} % of the area",
                        kept * 100.0
                    ));
                }
                match scaling {
                    NoScaling::NotAsked => {}
                    NoScaling::NoShrink => parts.push(format!(
                        "the print needs no shrinking (at or below the target, or its smallest word is at the {LEGIBLE_PX} px floor)"
                    )),
                    NoScaling::SamePixelLimit => parts.push(
                        "the scaled page lands on the same pixel limit as the page itself"
                            .to_owned(),
                    ),
                }
                write!(f, "{}: nothing to gain", parts.join(" and "))
            }
            Self::Failed => f.write_str("the page could not be reshaped"),
        }
    }
}

/// What compaction did, if it was asked for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Compaction {
    /// Not asked for.
    Off,
    /// The page was cropped and its blank bands shrunk.
    Done,
    /// It would have kept this fraction of the area, more than [`MAX_KEPT`]:
    /// the page keeps all its rows and columns.
    NoGain(f64),
}

/// What the plan does to a page, for the diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Report {
    /// The fraction of the page's area that is kept (1.0: all).
    pub kept: f64,
    /// The smallest print: the 5th percentile of the word heights, in the
    /// page's pixels.
    pub smallest_print: f64,
    /// The scale from the kept pixels to the model's input.
    pub scale: f64,
    /// The width of the model's input in pixels.
    pub width: usize,
    /// The height of the model's input in pixels.
    pub height: usize,
    /// What compaction did.
    pub compaction: Compaction,
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "kept {:.0} % of the area, smallest print {:.1} px, scale {:.2}, grid {}x{} patches ({}x{} px)",
            self.kept * 100.0,
            self.smallest_print,
            self.scale,
            self.width / PATCH,
            self.height / PATCH,
            self.width,
            self.height
        )?;
        if let Compaction::NoGain(kept) = self.compaction {
            write!(
                f,
                "; compaction skipped: it would keep {:.0} % of the area",
                kept * 100.0
            )?;
        }
        Ok(())
    }
}

/// What was done with one page.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Outcome {
    /// The page is reshaped as the report says.
    Reshaped(Report),
    /// The page is sent as scanned.
    AsScanned(Reason),
}

impl fmt::Display for Outcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reshaped(report) => report.fmt(f),
            Self::AsScanned(reason) => write!(f, "left as scanned: {reason}"),
        }
    }
}

/// A page's plan: what to keep and what to scale it to.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// The rows and columns kept and the size they are scaled to.
    pub shape: PageShape,
    /// What the plan does, for the diagnostics.
    pub report: Report,
}

/// A rectangle of pixels, half-open: `x0..x1` by `y0..y1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    /// Left edge.
    pub x0: usize,
    /// Top edge.
    pub y0: usize,
    /// One past the right edge.
    pub x1: usize,
    /// One past the bottom edge.
    pub y1: usize,
}

/// Which rows and columns of a page hold ink.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ink {
    /// Per row, whether it is an ink row.
    pub rows: Vec<bool>,
    /// Per column, whether it is an ink column.
    pub cols: Vec<bool>,
}

/// The rows and columns that compaction keeps, as ranges in order. Every ink
/// row and column is in them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kept {
    /// The kept rows.
    pub rows: Vec<Range<usize>>,
    /// The kept columns.
    pub cols: Vec<Range<usize>>,
}

impl Kept {
    /// Every row and column of a page of `width` x `height`.
    #[must_use]
    pub fn all(width: usize, height: usize) -> Self {
        Self {
            rows: std::iter::once(0..height).collect(),
            cols: std::iter::once(0..width).collect(),
        }
    }

    /// How many rows are kept.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.rows.iter().map(ExactSizeIterator::len).sum()
    }

    /// How many columns are kept.
    #[must_use]
    pub fn col_count(&self) -> usize {
        self.cols.iter().map(ExactSizeIterator::len).sum()
    }

    /// The fraction of a page of `width` x `height` that is kept.
    #[must_use]
    pub fn fraction(&self, width: usize, height: usize) -> f64 {
        to_f64(self.row_count()) * to_f64(self.col_count()) / (to_f64(width) * to_f64(height))
    }
}

/// An integer as a float; the pixel counts here are far below 2^52.
#[allow(clippy::cast_precision_loss)]
fn to_f64(n: usize) -> f64 {
    n as f64
}

/// A float pixel edge as a whole pixel inside `0..=limit` (clamped first, so
/// the cast cannot truncate or change sign).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn edge(value: f64, limit: usize) -> usize {
    value.clamp(0.0, to_f64(limit)) as usize
}

/// A non-negative float rounded to a whole number (clamped to what a `usize`
/// of a page can be).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn whole(value: f64) -> usize {
    value.round().clamp(0.0, 1e12) as usize
}

/// The median brightness of `pixels`: the least value that at least half of
/// them do not exceed. 255 for no pixels.
#[must_use]
pub fn median_grey(pixels: &[u8]) -> u8 {
    let mut histogram = [0_usize; 256];
    for &value in pixels {
        histogram[usize::from(value)] += 1;
    }
    histogram_median(&histogram, pixels.len())
}

/// The median of `total` values counted in `histogram`: the least value that
/// at least half of them do not exceed. 255 for none.
fn histogram_median(histogram: &[usize; 256], total: usize) -> u8 {
    let half = total / 2;
    let mut seen = 0;
    for (value, count) in histogram.iter().enumerate() {
        seen += count;
        if seen > half {
            return u8::try_from(value).unwrap_or(u8::MAX);
        }
    }
    u8::MAX
}

/// The brightness of an RGB pixel, `(299 r + 587 g + 114 b) / 1000`: the
/// formula of [`RgbaImage::luminance`].
fn brightness(r: u8, g: u8, b: u8) -> u8 {
    let sum = u32::from(r) * 299 + u32::from(g) * 587 + u32::from(b) * 114;
    // At most 255 * 1000 / 1000.
    u8::try_from(sum / 1000).unwrap_or(u8::MAX)
}

/// The median brightness of the whole page (the page is dark if it is below
/// [`MIN_MEDIAN_GREY`]).
#[must_use]
pub fn page_median(image: &RgbaImage) -> u8 {
    let mut histogram = [0_usize; 256];
    for pixel in image.pixels().as_chunks::<4>().0 {
        histogram[usize::from(brightness(pixel[0], pixel[1], pixel[2]))] += 1;
    }
    histogram_median(&histogram, image.width() as usize * image.height() as usize)
}

/// Letters and digits in `text`.
fn alphanumerics(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphanumeric()).count()
}

/// The height of a quadrilateral across its text: the mean of its two side
/// edges (corners in the order top-left, top-right, bottom-right,
/// bottom-left of the text itself, so a rotated text is its own height, not
/// its box's). `None` if the corners give no positive finite height.
fn quad_height(c: &[vision::Point; 4]) -> Option<f64> {
    let side = |a: vision::Point, b: vision::Point| (a.x - b.x).hypot(a.y - b.y);
    let height = f64::midpoint(side(c[0], c[3]), side(c[1], c[2]));
    (height.is_finite() && height > 0.0).then_some(height)
}

/// The height of a line across its text, see [`quad_height`].
fn text_height_of(line: &vision::Line) -> Option<f64> {
    quad_height(&line.corners)
}

/// The print height of a word: across its quadrilateral, else its box's
/// height. `None` if neither is a positive finite number.
fn word_height(word: &vision::Word) -> Option<f64> {
    quad_height(&word.corners)
        .or_else(|| Some(word.bounds.height).filter(|h| h.is_finite() && *h > 0.0))
}

/// The median height of the lines with at least three letters or digits
/// (their text height, or their box's height if their corners give none).
/// The even-length median is the upper middle value. `None` if no line has
/// one.
#[must_use]
pub fn text_height(page: &vision::Page) -> Option<f64> {
    let mut heights: Vec<f64> = page
        .lines
        .iter()
        .filter(|line| alphanumerics(&line.text) >= 3)
        .filter_map(|line| {
            text_height_of(line)
                .or_else(|| Some(line.bounds.height).filter(|h| h.is_finite() && *h > 0.0))
        })
        .collect();
    heights.sort_by(f64::total_cmp);
    heights.get(heights.len() / 2).copied()
}

/// The print heights of Vision's words with at least two letters or digits,
/// ascending (measured across the text, see the module's *Print size*; words
/// without a usable height are left out).
#[must_use]
pub fn word_heights(page: &vision::Page) -> Vec<f64> {
    let mut heights: Vec<f64> = page
        .lines
        .iter()
        .flat_map(|line| &line.words)
        .filter(|word| alphanumerics(&word.text) >= 2)
        .filter_map(word_height)
        .collect();
    heights.sort_by(f64::total_cmp);
    heights
}

/// The least print height of any word of Vision with at least one letter or
/// digit. `None` for none.
#[must_use]
pub fn least_word_height(page: &vision::Page) -> Option<f64> {
    page.lines
        .iter()
        .flat_map(|line| &line.words)
        .filter(|word| alphanumerics(&word.text) >= 1)
        .filter_map(word_height)
        .min_by(f64::total_cmp)
}

/// The smallest print: the [`PERCENTILE`] of the ascending `heights`. `None`
/// for none.
#[must_use]
pub fn smallest_print(heights: &[f64]) -> Option<f64> {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let at = (to_f64(heights.len()) * PERCENTILE) as usize;
    heights.get(at).copied()
}

/// The scale that makes `smallest` pixels `target` pixels, but not so small
/// that the `least` word of the page is under [`LEGIBLE_PX`] pixels, and
/// never above 1.
#[must_use]
pub fn print_scale(smallest: f64, least: f64, target: u32) -> f64 {
    (f64::from(target) / smallest)
        .max(LEGIBLE_PX / least)
        .min(1.0)
}

/// Vision's line boxes grown by [`BOX_PAD`] of the line's height, as pixel
/// spans of a `width` x `height` page. A line with a non-finite box is
/// skipped; spans with no area are left out.
#[must_use]
pub fn line_spans(page: &vision::Page, width: usize, height: usize) -> Vec<Span> {
    page.lines
        .iter()
        .filter_map(|line| {
            let b = line.bounds;
            let (x1, y1) = (b.x + b.width, b.y + b.height);
            if ![b.x, b.y, x1, y1].iter().all(|v| v.is_finite()) {
                return None;
            }
            let own = b.height.abs().min(BOX_PAD_CAP);
            let pad = BOX_PAD * text_height_of(line).unwrap_or(0.0).max(own);
            let span = Span {
                x0: edge((b.x.min(x1) - pad).floor(), width),
                y0: edge((b.y.min(y1) - pad).floor(), height),
                x1: edge((b.x.max(x1) + pad).ceil(), width),
                y1: edge((b.y.max(y1) + pad).ceil(), height),
            };
            (span.x1 > span.x0 && span.y1 > span.y0).then_some(span)
        })
        .collect()
}

/// What the paper of one tile is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Paper {
    /// The tile is dark as a whole: all of it is ink.
    Dark,
    /// The tile's median red, green and blue.
    Light([u8; 3]),
}

/// The paper of the tile `x0..x1` by `y0..y1` of `image`: the median of each
/// channel, or [`Paper::Dark`] if the median brightness is below
/// [`MIN_MEDIAN_GREY`].
fn tile_paper(image: &RgbaImage, x0: usize, x1: usize, y0: usize, y1: usize) -> Paper {
    let width = image.width() as usize;
    let mut channels = [[0_usize; 256]; 3];
    let mut grey = [0_usize; 256];
    for y in y0..y1 {
        let row = &image.pixels()[(y * width + x0) * 4..(y * width + x1) * 4];
        for pixel in row.as_chunks::<4>().0 {
            for (histogram, &value) in channels.iter_mut().zip(pixel) {
                histogram[usize::from(value)] += 1;
            }
            grey[usize::from(brightness(pixel[0], pixel[1], pixel[2]))] += 1;
        }
    }
    let total = (x1 - x0) * (y1 - y0);
    if histogram_median(&grey, total) < MIN_MEDIAN_GREY {
        return Paper::Dark;
    }
    Paper::Light(channels.map(|histogram| histogram_median(&histogram, total)))
}

/// Whether any of the 8 neighbours of (`x`, `y`) in the `width` x `height`
/// `mask` is ink.
fn has_ink_neighbour(mask: &[bool], width: usize, height: usize, x: usize, y: usize) -> bool {
    (y.saturating_sub(1)..=(y + 1).min(height - 1)).any(|ny| {
        (x.saturating_sub(1)..=(x + 1).min(width - 1))
            .any(|nx| (nx, ny) != (x, y) && mask[ny * width + nx])
    })
}

/// The ink rows and columns of `image`: a row or column that holds a counted
/// ink pixel (see the module's *What is ink*: a pixel with a channel
/// [`INK_DELTA`] or more from its [`TILE`]'s paper, in a tile that is not
/// dark as a whole, or any pixel of a dark tile; counted if a neighbour is
/// ink too), or lies in a span of `spans`; and every row and column a span
/// covers.
///
/// # Panics
/// If a span lies outside the page.
#[must_use]
pub fn ink_flags(image: &RgbaImage, spans: &[Span]) -> Ink {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let mut mask = vec![false; width * height];
    for y0 in (0..height).step_by(TILE) {
        let y1 = (y0 + TILE).min(height);
        for x0 in (0..width).step_by(TILE) {
            let x1 = (x0 + TILE).min(width);
            let paper = tile_paper(image, x0, x1, y0, y1);
            for y in y0..y1 {
                let row = &image.pixels()[(y * width + x0) * 4..(y * width + x1) * 4];
                let out = &mut mask[y * width + x0..y * width + x1];
                match paper {
                    Paper::Dark => out.fill(true),
                    Paper::Light(paper) => {
                        for (ink, pixel) in out.iter_mut().zip(row.as_chunks::<4>().0) {
                            *ink = pixel
                                .iter()
                                .zip(paper)
                                .any(|(&value, paper)| value.abs_diff(paper) >= INK_DELTA);
                        }
                    }
                }
            }
        }
    }
    let mut rows = vec![false; height];
    let mut cols = vec![false; width];
    for y in 0..height {
        for x in 0..width {
            if mask[y * width + x] && has_ink_neighbour(&mask, width, height, x, y) {
                rows[y] = true;
                cols[x] = true;
            }
        }
    }
    // A box is ink where it covers, whatever the pixels there are.
    for span in spans {
        rows[span.y0..span.y1].fill(true);
        cols[span.x0..span.x1].fill(true);
    }
    Ink { rows, cols }
}

/// The first and last `true` of `flags`.
fn extent(flags: &[bool]) -> Option<(usize, usize)> {
    Some((
        flags.iter().position(|&f| f)?,
        flags.iter().rposition(|&f| f)?,
    ))
}

/// Append `range` to `ranges`, joined to the last one if they touch.
fn push_range(ranges: &mut Vec<Range<usize>>, range: Range<usize>) {
    if range.is_empty() {
        return;
    }
    match ranges.last_mut() {
        Some(last) if last.end == range.start => last.end = range.end,
        _ => ranges.push(range),
    }
}

/// The kept ranges of `ink[lo..hi]`: every ink flag, every blank run of at
/// most `gap` flags whole, and of a longer blank run only `gap` flags: the
/// first half and the last half of it.
#[must_use]
pub fn shrink_runs(ink: &[bool], lo: usize, hi: usize, gap: usize) -> Vec<Range<usize>> {
    let mut kept = Vec::new();
    let mut i = lo;
    while i < hi {
        if ink[i] {
            push_range(&mut kept, i..i + 1);
            i += 1;
            continue;
        }
        let start = i;
        while i < hi && !ink[i] {
            i += 1;
        }
        if i - start <= gap {
            push_range(&mut kept, start..i);
        } else {
            let head = gap / 2;
            push_range(&mut kept, start..start + head);
            push_range(&mut kept, i - (gap - head)..i);
        }
    }
    kept
}

/// The rows and columns of a page that compaction keeps, given the page's ink
/// and the median line height: the ink's bounding box with a margin of
/// [`MARGIN_LINES`] lines, and inside it blank runs of rows shrunk to
/// [`ROW_GAP_LINES`] lines and blank runs of columns to [`COLUMN_GAP_LINES`]
/// lines (the margins are kept whole). `None` if the page has no ink.
#[must_use]
pub fn compact(ink: &Ink, line_height: f64) -> Option<Kept> {
    let (first_row, last_row) = extent(&ink.rows)?;
    let (first_col, last_col) = extent(&ink.cols)?;
    let (height, width) = (ink.rows.len(), ink.cols.len());
    let margin = whole(MARGIN_LINES * line_height);
    let gap_of = |lines: f64| whole(lines * line_height).max(MIN_GAP);
    let band = |flags: &[bool], first: usize, last: usize, limit: usize, gap: usize| {
        let mut kept = Vec::new();
        push_range(&mut kept, first.saturating_sub(margin)..first);
        for range in shrink_runs(flags, first, last + 1, gap) {
            push_range(&mut kept, range);
        }
        push_range(&mut kept, last + 1..(last + 1 + margin).min(limit));
        kept
    };
    Some(Kept {
        rows: band(
            &ink.rows,
            first_row,
            last_row,
            height,
            gap_of(ROW_GAP_LINES),
        ),
        cols: band(
            &ink.cols,
            first_col,
            last_col,
            width,
            gap_of(COLUMN_GAP_LINES),
        ),
    })
}

/// Python's `round` (halves to even), as the model's image processor rounds.
fn round_half_even(x: f64) -> f64 {
    x.round_ties_even()
}

/// The size (height, width) the model's image processor gives an image of
/// `height` x `width` (Qwen2-VL's `smart_resize`): both sides rounded to a
/// multiple of `factor`, then the image's area brought into `min_pixels` to
/// `max_pixels` keeping its shape (down by the floor, up by the ceiling).
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let (h, w, f) = (to_f64(height), to_f64(width), to_f64(factor));
    let mut rounded = (
        (round_half_even(h / f) * f) as usize,
        (round_half_even(w / f) * f) as usize,
    );
    if rounded.0 * rounded.1 > max_pixels {
        let beta = (h * w / to_f64(max_pixels)).sqrt();
        rounded = (
            factor.max(((h / beta / f).floor() * f) as usize),
            factor.max(((w / beta / f).floor() * f) as usize),
        );
    } else if rounded.0 * rounded.1 < min_pixels {
        let beta = (to_f64(min_pixels) / (h * w)).sqrt();
        rounded = (
            ((h * beta / f).ceil() * f) as usize,
            ((w * beta / f).ceil() * f) as usize,
        );
    }
    rounded
}

/// The pixels the model's input has for `kept_height` x `kept_width` pixels
/// of page scaled by `scale`: their area times the scale squared, at least
/// [`MIN_PIXELS`].
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn print_budget(kept_height: usize, kept_width: usize, scale: f64) -> usize {
    let area = to_f64(kept_height) * to_f64(kept_width) * scale * scale;
    area.max(to_f64(MIN_PIXELS)) as usize
}

/// Whether `grid` (height, width) is exact: a multiple of [`GRID`] on both
/// sides, [`MIN_PIXELS`] to `max_pixels` pixels, a shape the model's
/// processor takes, and unchanged by the server's own resize with
/// `max_pixels`, which is what makes the server leave the page as it is.
fn is_exact_grid(grid: (usize, usize), max_pixels: usize) -> bool {
    let (height, width) = grid;
    height > 0
        && width > 0
        && height % GRID == 0
        && width % GRID == 0
        && (MIN_PIXELS..=max_pixels).contains(&(height * width))
        && to_f64(height.max(width)) / to_f64(height.min(width)) <= MAX_ASPECT_RATIO
        && smart_resize(height, width, GRID, MIN_PIXELS, max_pixels) == grid
}

/// The size (height, width) of the model's input for `kept_height` x
/// `kept_width` pixels of page within `budget` pixels (and the reader's
/// `max_pixels`), or `None` if there is no exact grid (see below).
///
/// The model's own rounding is tried first. If it is not exact, the four
/// grids around the size the budget asks for (each side rounded down and up
/// to a multiple of [`GRID`]) are tried, and the exact one nearest the asked
/// size (the least summed log distance of the two sides) is the answer. A
/// grid is never larger than the kept pixels in either side, except when the
/// kept pixels are fewer than [`MIN_PIXELS`]: the model's minimum then
/// enlarges them.
#[must_use]
pub fn fit_grid(
    kept_height: usize,
    kept_width: usize,
    budget: usize,
    max_pixels: usize,
) -> Option<(usize, usize)> {
    if kept_height == 0 || kept_width == 0 {
        return None;
    }
    let source = kept_height.saturating_mul(kept_width);
    let may_enlarge = source < MIN_PIXELS;
    let acceptable = |grid: (usize, usize)| {
        is_exact_grid(grid, max_pixels)
            && (may_enlarge || (grid.0 <= kept_height && grid.1 <= kept_width))
    };
    let cap = budget.min(max_pixels);
    let first = smart_resize(kept_height, kept_width, GRID, MIN_PIXELS, cap);
    if acceptable(first) {
        return Some(first);
    }
    // The pixels the budget asks for, never above the kept pixels except as
    // far as the model's minimum.
    let asked = cap.min(source.max(MIN_PIXELS)).max(MIN_PIXELS);
    let scale = (to_f64(asked) / to_f64(source)).sqrt();
    let (want_height, want_width) = (to_f64(kept_height) * scale, to_f64(kept_width) * scale);
    let around = |want: f64| {
        let steps = want / to_f64(GRID);
        [steps.floor(), steps.ceil()].map(|n| whole(n * to_f64(GRID)).max(GRID))
    };
    let distance = |(height, width): (usize, usize)| {
        (to_f64(height) / want_height).ln().abs() + (to_f64(width) / want_width).ln().abs()
    };
    let mut best: Option<((usize, usize), f64)> = None;
    for height in around(want_height) {
        for width in around(want_width) {
            let grid = (height, width);
            if !acceptable(grid) {
                continue;
            }
            let d = distance(grid);
            if best.is_none_or(|(_, least)| d < least) {
                best = Some((grid, d));
            }
        }
    }
    best.map(|(grid, _)| grid)
}

/// Plan the reshaping of one page: `image` is its colour pixels, `vision` the
/// reading of Vision of the same image, `policy` what is asked for. `Err` is
/// the reason the page is sent as scanned.
///
/// # Errors
/// See [`Reason`].
pub fn plan(image: &RgbaImage, vision: &vision::Page, policy: &PagePolicy) -> Result<Plan, Reason> {
    let (width, height) = (image.width() as usize, image.height() as usize);
    if vision.width as usize != width || vision.height as usize != height {
        return Err(Reason::SizeMismatch);
    }
    let paper = page_median(image);
    if paper < MIN_MEDIAN_GREY {
        return Err(Reason::DarkPage { median: paper });
    }
    if vision.lines.iter().all(|line| line.words.is_empty()) {
        return Err(Reason::NoWords);
    }
    let heights = word_heights(vision);
    if heights.len() < MIN_WORDS {
        return Err(Reason::FewWords {
            words: heights.len(),
        });
    }
    let smallest = smallest_print(&heights).ok_or(Reason::NoWords)?;
    let least = least_word_height(vision).ok_or(Reason::NoWords)?;
    let line_height = text_height(vision).ok_or(Reason::NoLineHeight)?;
    let max_pixels = usize::try_from(policy.max_pixels).unwrap_or(usize::MAX);

    let mut kept = Kept::all(width, height);
    let mut compaction = Compaction::Off;
    if policy.compact {
        let spans = line_spans(vision, width, height);
        let ink = ink_flags(image, &spans);
        compaction = Compaction::NoGain(1.0);
        if let Some(found) = compact(&ink, line_height) {
            let fraction = found.fraction(width, height);
            if fraction > MAX_KEPT {
                compaction = Compaction::NoGain(fraction);
            } else {
                kept = found;
                compaction = Compaction::Done;
            }
        }
    }
    let (kept_height, kept_width) = (kept.row_count(), kept.col_count());
    // Without print-size scaling the budget alone limits the page, as it
    // does when the server resizes it.
    let print = (policy.glyph_px > 0).then(|| print_scale(smallest, least, policy.glyph_px));
    let budget = print.map_or(max_pixels, |scale| {
        print_budget(kept_height, kept_width, scale)
    });
    let (grid_height, grid_width) =
        fit_grid(kept_height, kept_width, budget, max_pixels).ok_or(Reason::BadGrid)?;
    let whole_page = compaction != Compaction::Done;
    // A whole page that is not made smaller by the print size is read as the
    // server would read it, however the grid rounds.
    let no_shrink = print.is_none_or(|scale| scale >= 1.0);
    let same_as_server =
        (grid_height, grid_width) == smart_resize(height, width, GRID, MIN_PIXELS, max_pixels);
    if whole_page && (no_shrink || same_as_server) {
        return Err(Reason::NoGain {
            kept: match compaction {
                Compaction::NoGain(fraction) => Some(fraction),
                _ => None,
            },
            scaling: match print {
                None => NoScaling::NotAsked,
                Some(scale) if scale >= 1.0 => NoScaling::NoShrink,
                Some(_) => NoScaling::SamePixelLimit,
            },
        });
    }
    let (Ok(out_width), Ok(out_height)) = (u32::try_from(grid_width), u32::try_from(grid_height))
    else {
        return Err(Reason::BadGrid);
    };
    let ranges = |ranges: &[Range<usize>]| -> Option<Vec<Range<u32>>> {
        ranges
            .iter()
            .map(|r| Some(u32::try_from(r.start).ok()?..u32::try_from(r.end).ok()?))
            .collect()
    };
    let (Some(rows), Some(cols)) = (ranges(&kept.rows), ranges(&kept.cols)) else {
        return Err(Reason::BadGrid);
    };
    Ok(Plan {
        shape: PageShape {
            rows,
            cols,
            width: out_width,
            height: out_height,
        },
        report: Report {
            kept: kept.fraction(width, height),
            smallest_print: smallest,
            scale: to_f64(grid_height) / to_f64(kept_height),
            width: grid_width,
            height: grid_height,
            compaction,
        },
    })
}

#[cfg(test)]
mod tests;
