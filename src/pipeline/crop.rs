//! Block crops for the readers whose scope is `block`.
//!
//! The pure part ([`block_rects`], [`padded_rect`], [`median_line_height`])
//! turns the layout's blocks into pixel rectangles: each block's bounding
//! rectangle, grown on every side by a margin ([`DEFAULT_MARGIN_FACTOR`] x the
//! page's median line height) so that the ascenders and descenders Vision's
//! boxes sit tight around are inside the crop, rounded outwards to whole
//! pixels and clamped to the page. A block with no words, or whose box is not
//! usable, gets no rectangle and no reader call.
//!
//! The impure part is the [`Cutter`]: given one page's encoded image and *all*
//! of that page's rectangles, it returns one lossless PNG per rectangle. The
//! real one ([`ImageIoCutter`]) decodes the page once through `ImageIO` and cuts
//! every block from that one decode ([`crate::imageio`]); the crops come from
//! the original scanner JPEG at full resolution, never from a downscaled copy.
//! A cutter that is asked for a page's rectangles in one call cannot decode the
//! page per block. Tests pass a fake cutter.
//!
//! [`Cutter::reshape_page`] is the same decode for a whole page: it lets the
//! caller look at the page's colour pixels, then keeps the rows and columns
//! that the caller chose and scales them to an exact size (the page input
//! policy of `engine:ovis`, [`crate::pipeline::compact`]); a shape that only
//! scales does not copy the page. [`Cutter::page_header`] gives the page's
//! size and orientation without a decode, so the caller can reserve the
//! memory first.
//!
//! [`strips`] cuts a block's rectangle into full-width strips of a few text
//! lines for the readers that ask for them ([`crate::reader::StripPolicy`]).
//! It is pure code on the block's pixels, which come from
//! [`Cutter::cut_gray`].

use crate::imageio::{DecodedImage, GrayImage, ImageHeader, Mark, PageShape, PixelRect, RgbaImage};
use crate::layout::{self, Layout};
use crate::vision;

pub mod strips;

/// The default crop margin, as a multiple of the page's median line height.
pub const DEFAULT_MARGIN_FACTOR: f64 = 0.5;

/// Median of the positive, finite heights of the page's lines, like the
/// layout step's median (so the margin follows the same text size). With no
/// usable height, a fiftieth of the page height, or 1 px if that is no use
/// either.
#[must_use]
pub fn median_line_height(page: &vision::Page) -> f64 {
    let mut heights: Vec<f64> = page
        .lines
        .iter()
        .map(|l| l.bounds.height)
        .filter(|h| h.is_finite() && *h > 0.0)
        .collect();
    if heights.is_empty() {
        return if page.height > 0 {
            f64::from(page.height) / 50.0
        } else {
            1.0
        };
    }
    heights.sort_by(f64::total_cmp);
    let mid = heights.len() / 2;
    let upper = heights.get(mid).copied().unwrap_or(1.0);
    if heights.len() % 2 == 1 {
        upper
    } else {
        let lower = heights.get(mid - 1).copied().unwrap_or(upper);
        f64::midpoint(lower, upper)
    }
}

/// A float pixel edge as a whole pixel inside `0..=limit`. The value is
/// clamped first, so the cast cannot truncate or change sign.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn edge(value: f64, limit: u32) -> u32 {
    value.clamp(0.0, f64::from(limit)) as u32
}

/// The pixel rectangle for `bounds` grown by `margin` on every side, rounded
/// outwards (left and top down, right and bottom up) and clamped to a page of
/// `width` x `height` pixels. `None` if an edge or the margin is not finite,
/// or nothing of the grown box lies inside the page. A box with a negative
/// width or height is normalised first, as the layout does.
#[must_use]
pub fn padded_rect(
    bounds: layout::Rect,
    margin: f64,
    width: u32,
    height: u32,
) -> Option<PixelRect> {
    let (x2, y2) = (bounds.x + bounds.width, bounds.y + bounds.height);
    // `min` and `max` skip a NaN, so every input is checked first.
    if ![bounds.x, bounds.y, x2, y2, margin]
        .iter()
        .all(|v| v.is_finite())
    {
        return None;
    }
    let margin = margin.max(0.0);
    let left = (bounds.x.min(x2) - margin).floor();
    let top = (bounds.y.min(y2) - margin).floor();
    let right = (bounds.x.max(x2) + margin).ceil();
    let bottom = (bounds.y.max(y2) + margin).ceil();
    let (x0, y0) = (edge(left, width), edge(top, height));
    let (x1, y1) = (edge(right, width), edge(bottom, height));
    (x1 > x0 && y1 > y0).then_some(PixelRect {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    })
}

/// One entry per layout block, in block order: the block's crop rectangle
/// ([`padded_rect`] with `margin_factor` x [`median_line_height`]), or `None`
/// for a block with no words or no usable box.
#[must_use]
pub fn block_rects(
    page: &vision::Page,
    layout: &Layout,
    margin_factor: f64,
) -> Vec<Option<PixelRect>> {
    let margin = margin_factor * median_line_height(page);
    let counts: Vec<usize> = page.lines.iter().map(|l| l.words.len()).collect();
    layout
        .word_spans(&counts)
        .iter()
        .zip(&layout.blocks)
        .map(|(span, block)| {
            if span.is_empty() {
                None
            } else {
                padded_rect(block.bounds, margin, page.width, page.height)
            }
        })
        .collect()
}

/// One enlarged crop to cut: a rectangle and the integer factor to enlarge it
/// by (1 for none).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScaledRect {
    /// The rectangle, in the page's pixels.
    pub rect: PixelRect,
    /// The enlargement factor, at least 1.
    pub scale: u32,
    /// A horizontal extent (page pixels) to mark with a black bar in a white
    /// band added under the crop, or `None` for a plain crop.
    pub mark: Option<Mark>,
}

/// Cuts a page image into block crops.
pub trait Cutter: Sync {
    /// The lossless crop of every rectangle in `rects` from the encoded page
    /// image `image`: exactly one entry per rectangle, in order, each the
    /// encoded image or why it could not be made. All of a page's rectangles
    /// come in one call so that the page is decoded once.
    fn cut(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>>;

    /// Like [`cut`](Self::cut), but each crop as 8-bit grayscale pixels at
    /// its own size, for the strip cutter ([`strips`]), which looks for the
    /// blank scanlines between text lines. The default cannot, and fails
    /// every crop: a block whose pixels are not available is read whole.
    fn cut_gray(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<GrayImage, String>> {
        let _ = image;
        rects
            .iter()
            .map(|_| Err("this cutter cannot read pixels".to_owned()))
            .collect()
    }

    /// The size and orientation of the encoded page `image`, read from its
    /// header without decoding it: what the page input policy needs to bound
    /// the memory of a reshape and to leave a turned page alone. `Ok(None)`
    /// (the default) if this cutter does not say; the page is then reshaped
    /// without a reservation.
    ///
    /// # Errors
    /// Why the header could not be read.
    fn page_header(&self, image: &[u8]) -> Result<Option<ImageHeader>, String> {
        let _ = image;
        Ok(None)
    }

    /// Reshape one whole page for a page reader that asks for it
    /// ([`crate::reader::PagePolicy`], [`crate::pipeline::compact`]): decode
    /// `image` once, show `decide` its colour pixels, and if `decide` answers
    /// with a [`PageShape`], return the page cut to its rows and columns and
    /// scaled to its size, as a PNG. `Ok(None)` if `decide` answers `None`
    /// (the page is sent as it is). The default cannot, and fails: the page
    /// is then sent as scanned.
    ///
    /// # Errors
    /// Why the page could not be decoded, cut or encoded.
    fn reshape_page(
        &self,
        image: &[u8],
        decide: &mut dyn FnMut(&RgbaImage) -> Option<PageShape>,
    ) -> Result<Option<Vec<u8>>, String> {
        let _ = (image, decide);
        Err("this cutter cannot reshape pages".to_owned())
    }

    /// Like [`cut`](Self::cut), enlarging each crop by its own integer factor
    /// and encoding it as a grayscale PNG (the dispute tiebreaker's crops).
    /// The default cuts unscaled crops through [`cut`](Self::cut) and refuses
    /// any enlargement, for a cutter that cannot scale.
    fn cut_scaled(&self, image: &[u8], jobs: &[ScaledRect]) -> Vec<Result<Vec<u8>, String>> {
        let rects: Vec<PixelRect> = jobs.iter().map(|j| j.rect).collect();
        let mut cuts = self.cut(image, &rects);
        cuts.resize_with(jobs.len(), || {
            Err("the cutter returned too few crops".to_owned())
        });
        for (cut, job) in cuts.iter_mut().zip(jobs) {
            if job.scale != 1 {
                *cut = Err("this cutter cannot enlarge".to_owned());
            } else if job.mark.is_some() {
                *cut = Err("this cutter cannot mark".to_owned());
            }
        }
        cuts
    }
}

/// The real cutter: `ImageIO` decode, `CoreGraphics` crop, PNG encode.
#[derive(Debug, Clone, Copy, Default)]
pub struct ImageIoCutter;

impl Cutter for ImageIoCutter {
    fn cut(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        objc2::rc::autoreleasepool(|_| match DecodedImage::decode(image) {
            Ok(decoded) => rects
                .iter()
                .map(|&r| decoded.crop_png(r).map_err(|e| e.to_string()))
                .collect(),
            Err(e) => rects.iter().map(|_| Err(e.to_string())).collect(),
        })
    }

    fn cut_gray(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<GrayImage, String>> {
        objc2::rc::autoreleasepool(|_| match DecodedImage::decode(image) {
            Ok(decoded) => rects
                .iter()
                .map(|&r| decoded.crop_gray(r).map_err(|e| e.to_string()))
                .collect(),
            Err(e) => rects.iter().map(|_| Err(e.to_string())).collect(),
        })
    }

    fn page_header(&self, image: &[u8]) -> Result<Option<ImageHeader>, String> {
        ImageHeader::read(image)
            .map(Some)
            .map_err(|e| e.to_string())
    }

    fn reshape_page(
        &self,
        image: &[u8],
        decide: &mut dyn FnMut(&RgbaImage) -> Option<PageShape>,
    ) -> Result<Option<Vec<u8>>, String> {
        objc2::rc::autoreleasepool(|_| {
            let rgba = DecodedImage::decode(image)
                .and_then(|decoded| decoded.rgba())
                .map_err(|e| e.to_string())?;
            let Some(shape) = decide(&rgba) else {
                return Ok(None);
            };
            // A shape that only scales keeps the page's own raster: no second
            // copy of it.
            let kept = if shape.keeps_all_of(rgba.width(), rgba.height()) {
                rgba
            } else {
                let gathered = rgba
                    .gather(&shape.rows, &shape.cols)
                    .ok_or_else(|| "the kept rows and columns do not fit the page".to_owned())?;
                drop(rgba);
                gathered
            };
            kept.into_png_scaled(shape.width, shape.height)
                .map(Some)
                .map_err(|e| e.to_string())
        })
    }

    fn cut_scaled(&self, image: &[u8], jobs: &[ScaledRect]) -> Vec<Result<Vec<u8>, String>> {
        objc2::rc::autoreleasepool(|_| match DecodedImage::decode(image) {
            Ok(decoded) => jobs
                .iter()
                .map(|j| {
                    decoded
                        .crop_png_marked(j.rect, j.scale, j.mark)
                        .map_err(|e| e.to_string())
                })
                .collect(),
            Err(e) => jobs.iter().map(|_| Err(e.to_string())).collect(),
        })
    }
}

#[cfg(test)]
mod tests;
