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
//! the page's JPEG as the run was given it, at full resolution, never from a
//! downscaled copy.
//! A cutter that is asked for a page's rectangles in one call cannot decode the
//! page per block. Tests pass a fake cutter.
//!
//! [`Cutter::reshape_page`] is the same decode for a whole page: it lets the
//! caller look at the page's colour pixels, then keeps the rows and columns
//! that the caller chose and scales them to an exact size (the page input
//! policy of `engine:ovis`, [`crate::pipeline::compact`]); a shape that only
//! scales does not copy the page. [`Cutter::page_header`] gives the page's
//! size without a decode, so the caller can reserve the memory first.
//! [`Cutter::shown_page`] encodes the whole page as shown, for a page reader
//! of a page that is not shown as its file stores it.
//!
//! Every rectangle is in the page as shown: the decode applies the file's
//! orientation tag ([`crate::orient`]), as Vision does, so a page that was
//! turned (its bytes carry the turn in their tag) is cut, masked and reshaped
//! upright.
//!
//! A block's rectangle takes in text of its neighbours (a column next door, a
//! line the margin reaches, the lines of a block nested in an L-shaped one).
//! [`block_masks`] (the [`mask`] module) says which parts of each rectangle
//! are other blocks' lines and not the block's own, and
//! [`Cutter::cut_masked`] paints those over with the paper colour around
//! them, so the crop keeps its size and shows little of its neighbours.
//! Whatever might be the block's own ink is left alone, so neighbour text
//! close to the block's own can stay. A crop that no painted run touches is
//! cut exactly as by [`Cutter::cut`]; so is a crop of a page whose sample
//! format could not be kept (anything but 8-bit grey or RGB without alpha).
//! The dispute tiebreaker's crops ([`Cutter::cut_scaled`]) are not masked;
//! a line that another line crowds has that line's boxes faded instead
//! ([`Cutter::cut_scaled_dimmed`]).
//!
//! [`strips`] cuts a block's rectangle into full-width strips of a few text
//! lines for the readers that ask for them ([`crate::reader::StripPolicy`]).
//! It is pure code on the block's own pixels, unpainted, which come from
//! [`Cutter::cut_gray`]; each strip is then cut with its block's mask,
//! painted on the whole block (its [`MaskedRect::frame`]).

use crate::imageio::{
    CropPixels, DecodedImage, GrayImage, ImageHeader, Mark, PageShape, PixelRect, RgbaImage,
};
use crate::layout::{self, Layout};
use crate::vision;

pub mod mask;
pub mod strips;

pub use mask::{Run, block_masks};

/// The default crop margin, as a multiple of the page's median line height.
pub const DEFAULT_MARGIN_FACTOR: f64 = 0.5;

/// The largest lossless PNG of a whole page sent to a page reader
/// ([`Cutter::shown_page`]): half the local engines' limit on one image
/// ([`crate::reader::engine::MAX_ITEM_BYTES`]), so a page reader gets a file
/// of about the size a scanned JPEG has.
pub const MAX_SHOWN_PNG: usize = 32 << 20;

/// The JPEG quality of a whole page whose PNG would be over
/// [`MAX_SHOWN_PNG`].
pub const SHOWN_JPEG_QUALITY: f64 = 0.95;

/// The largest page [`Cutter::paint_page`] paints, in bytes of its pixels at
/// their own size (4 a colour pixel, 1 a grey one): a 600 dpi legal page in
/// colour (5100 x 8400 x 4 bytes, 171 MB) fits. The caller reserves the
/// painter's working memory from its budget before the page is decoded.
pub const MAX_PAINT_PAGE_BYTES: u64 = 256 << 20;

/// A whole page with runs painted out ([`Cutter::paint_page`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaintedPage {
    /// The page as shown, painted, encoded as [`Cutter::shown_page`] encodes
    /// a page: a lossless PNG, or a JPEG at [`SHOWN_JPEG_QUALITY`] when the
    /// PNG would be over [`MAX_SHOWN_PNG`].
    pub bytes: Vec<u8>,
    /// The runs that were painted, sorted, in page pixels: those of the
    /// mask whose region had a reliable paper colour ([`mask::paint`]).
    pub painted: Vec<Run>,
}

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

/// One crop to cut with parts of it painted out: a rectangle, the rectangle
/// the mask is painted on (`frame`: the block's whole crop), and the runs of
/// the page ([`block_masks`]) to paint. The paper colour of a painted region
/// is taken from the frame's pixels, so a strip of a block is exactly those
/// rows of the painted block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskedRect<'a> {
    /// The rectangle to cut, in the page's pixels.
    pub rect: PixelRect,
    /// The rectangle the mask is painted on, in the page's pixels; it holds
    /// `rect`. A frame that does not, or that is not inside the page, is
    /// taken to be `rect`.
    pub frame: PixelRect,
    /// The runs to paint, sorted by row, in the page's pixels.
    pub mask: &'a [Run],
}

impl<'a> MaskedRect<'a> {
    /// A whole crop: `rect` painted on itself.
    #[must_use]
    pub fn whole(rect: PixelRect, mask: &'a [Run]) -> Self {
        Self {
            rect,
            frame: rect,
            mask,
        }
    }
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

    /// Like [`cut`](Self::cut), with the parts of each crop that are other
    /// blocks' lines painted out ([`mask`]) where that can be done safely; a
    /// crop that no painted run touches is cut exactly as `cut` does. The
    /// default cannot paint, and cuts the plain crops: the block is then read
    /// with its neighbours' text in view.
    fn cut_masked(&self, image: &[u8], jobs: &[MaskedRect<'_>]) -> Vec<Result<Vec<u8>, String>> {
        let rects: Vec<PixelRect> = jobs.iter().map(|j| j.rect).collect();
        self.cut(image, &rects)
    }

    /// The whole page `image` as shown (its orientation tag applied), as one
    /// encoded file for a page reader: what a page reader is sent for a page
    /// whose file is not shown as stored or that was turned
    /// ([`crate::orient`]). The real cutter sends a lossless PNG, or a JPEG
    /// at quality [`SHOWN_JPEG_QUALITY`] when the PNG would be over
    /// [`MAX_SHOWN_PNG`]. The default cannot, and fails: those page readers'
    /// calls on such a page fail, and the page keeps Vision's text and the
    /// other readings.
    ///
    /// # Errors
    /// Why the page could not be decoded or encoded.
    fn shown_page(&self, image: &[u8]) -> Result<Vec<u8>, String> {
        let _ = image;
        Err("this cutter cannot make the page as shown".to_owned())
    }

    /// The whole page `image` as shown, with the runs of `mask` (page
    /// pixels, sorted by row) painted out with the paper colour around them
    /// ([`mask::paint`] on the whole page as one frame), and the runs that
    /// were painted. The real cutter refuses a page whose pixels cannot be
    /// edited ([`crate::imageio::DecodedImage::paint_channels`]) or are over
    /// [`MAX_PAINT_PAGE_BYTES`]; it never returns an unpainted page as
    /// painted. The default cannot paint, and fails.
    ///
    /// # Errors
    /// Why the page could not be decoded, painted or encoded.
    fn paint_page(&self, image: &[u8], mask: &[Run]) -> Result<PaintedPage, String> {
        let _ = (image, mask);
        Err("this cutter cannot paint pages".to_owned())
    }

    /// The size (as shown) and orientation tag of the encoded page `image`,
    /// read from its header without decoding it: what the page input policy
    /// needs to bound the memory of a reshape. `Ok(None)` (the default) if
    /// this cutter does not say; the page is then reshaped without a
    /// reservation.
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
    /// is then sent as it is.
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
    /// No neighbour mask is painted on these: the tiebreaker keeps other
    /// lines out of its pictures by how it pads them. The default cuts
    /// unscaled crops through [`cut`](Self::cut) and refuses any enlargement,
    /// for a cutter that cannot scale.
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

    /// Like [`cut_scaled`](Self::cut_scaled), with the rectangles
    /// `dims[i]` (page pixels) of job `i` faded to light grey
    /// ([`DecodedImage::crop_png_marked_dimmed`]): the tiebreaker's picture
    /// of a line that another line crowds. The default cannot fade: a job
    /// with something to fade fails (it is never cut unfaded), the others
    /// are cut by `cut_scaled`.
    fn cut_scaled_dimmed(
        &self,
        image: &[u8],
        jobs: &[ScaledRect],
        dims: &[&[PixelRect]],
    ) -> Vec<Result<Vec<u8>, String>> {
        let mut cuts = self.cut_scaled(image, jobs);
        cuts.resize_with(jobs.len(), || {
            Err("the cutter returned too few crops".to_owned())
        });
        for (k, cut) in cuts.iter_mut().enumerate() {
            if dims.get(k).is_some_and(|d| !d.is_empty()) {
                *cut = Err("this cutter cannot fade".to_owned());
            }
        }
        cuts
    }
}

/// Whether `outer` holds `inner`.
fn holds(outer: PixelRect, inner: PixelRect) -> bool {
    inner.x >= outer.x
        && inner.y >= outer.y
        && u64::from(inner.x) + u64::from(inner.width)
            <= u64::from(outer.x) + u64::from(outer.width)
        && u64::from(inner.y) + u64::from(inner.height)
            <= u64::from(outer.y) + u64::from(outer.height)
}

/// One painted frame: which frame and mask, its pixels (`None` if it could
/// not be painted) and the runs that were painted.
struct Painted<'a> {
    frame: PixelRect,
    mask: &'a [Run],
    pixels: Option<CropPixels>,
    runs: Vec<Run>,
}

/// Cuts the masked crops of one decoded page. The strips of a block come one
/// after another with the same frame and mask, so the frame is painted once
/// for all of them.
struct MaskedCutter<'d, 'a> {
    decoded: &'d DecodedImage,
    last: Option<Painted<'a>>,
}

impl<'a> MaskedCutter<'_, 'a> {
    /// One masked crop as a PNG. A crop that no painted run touches is the
    /// plain crop, byte for byte; so is a crop whose frame cannot be painted
    /// (its page format cannot be kept, it is over [`mask::MAX_BYTES`], or
    /// its pixels cannot be had): a mask is best effort.
    fn cut(&mut self, job: MaskedRect<'a>) -> Result<Vec<u8>, String> {
        let decoded = self.decoded;
        let plain = || decoded.crop_png(job.rect).map_err(|e| e.to_string());
        // A rectangle outside the page is the plain cut's error, before any
        // arithmetic on it.
        if !decoded.contains(job.rect) || !mask::touches(job.mask, job.rect) {
            return plain();
        }
        let frame = if decoded.contains(job.frame) && holds(job.frame, job.rect) {
            job.frame
        } else {
            job.rect
        };
        let same = |p: &Painted<'_>| {
            p.frame == frame
                && p.mask.len() == job.mask.len()
                && std::ptr::eq(p.mask.as_ptr(), job.mask.as_ptr())
        };
        if !self.last.as_ref().is_some_and(same) {
            self.last = None;
            self.last = Some(paint_frame(decoded, frame, job.mask));
        }
        let Some(painted) = self.last.as_ref() else {
            return plain();
        };
        match &painted.pixels {
            Some(pixels) if mask::touches(&painted.runs, job.rect) => {
                pixels.png_of(job.rect).or_else(|_| plain())
            }
            _ => plain(),
        }
    }
}

/// `frame` of the page with `mask` painted on it, if the page's format can
/// be kept and the frame's pixels are within [`mask::MAX_BYTES`].
fn paint_frame<'a>(decoded: &DecodedImage, frame: PixelRect, mask: &'a [Run]) -> Painted<'a> {
    let unpainted = Painted {
        frame,
        mask,
        pixels: None,
        runs: Vec::new(),
    };
    let Some(channels) = decoded.paint_channels() else {
        return unpainted;
    };
    let bytes = (u64::from(frame.width) * u64::from(frame.height)).checked_mul(channels as u64);
    if bytes.is_none_or(|b| b > mask::MAX_BYTES) {
        return unpainted;
    }
    let Ok(mut pixels) = decoded.crop_pixels(frame) else {
        return unpainted;
    };
    let runs = mask::paint(pixels.pixels_mut(), channels, frame, mask);
    Painted {
        frame,
        mask,
        pixels: Some(pixels),
        runs,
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

    fn cut_masked(&self, image: &[u8], jobs: &[MaskedRect<'_>]) -> Vec<Result<Vec<u8>, String>> {
        objc2::rc::autoreleasepool(|_| match DecodedImage::decode(image) {
            Ok(decoded) => {
                let mut cutter = MaskedCutter {
                    decoded: &decoded,
                    last: None,
                };
                jobs.iter().map(|&j| cutter.cut(j)).collect()
            }
            Err(e) => jobs.iter().map(|_| Err(e.to_string())).collect(),
        })
    }

    fn page_header(&self, image: &[u8]) -> Result<Option<ImageHeader>, String> {
        ImageHeader::read(image)
            .map(Some)
            .map_err(|e| e.to_string())
    }

    fn shown_page(&self, image: &[u8]) -> Result<Vec<u8>, String> {
        objc2::rc::autoreleasepool(|_| {
            let decoded = DecodedImage::decode(image).map_err(|e| e.to_string())?;
            let png = decoded.png().map_err(|e| e.to_string())?;
            if png.len() <= MAX_SHOWN_PNG {
                return Ok(png);
            }
            drop(png);
            decoded.jpeg(SHOWN_JPEG_QUALITY).map_err(|e| e.to_string())
        })
    }

    fn paint_page(&self, image: &[u8], mask: &[Run]) -> Result<PaintedPage, String> {
        objc2::rc::autoreleasepool(|_| {
            let decoded = DecodedImage::decode(image).map_err(|e| e.to_string())?;
            let channels = decoded
                .paint_channels()
                .ok_or_else(|| "its pixel format cannot be painted".to_owned())?;
            let whole = PixelRect {
                x: 0,
                y: 0,
                width: decoded.width(),
                height: decoded.height(),
            };
            let bytes =
                (u64::from(whole.width) * u64::from(whole.height)).checked_mul(channels as u64);
            if bytes.is_none_or(|b| b > MAX_PAINT_PAGE_BYTES) {
                return Err(format!(
                    "it is over the painter's limit of {} MiB of pixels",
                    MAX_PAINT_PAGE_BYTES >> 20
                ));
            }
            let mut pixels = decoded.crop_pixels(whole).map_err(|e| e.to_string())?;
            // The decoded page goes before the painted one is encoded.
            drop(decoded);
            let painted = mask::paint(pixels.pixels_mut(), channels, whole, mask);
            let png = pixels.png().map_err(|e| e.to_string())?;
            let bytes = if png.len() <= MAX_SHOWN_PNG {
                png
            } else {
                drop(png);
                pixels.jpeg(SHOWN_JPEG_QUALITY).map_err(|e| e.to_string())?
            };
            Ok(PaintedPage { bytes, painted })
        })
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

    fn cut_scaled_dimmed(
        &self,
        image: &[u8],
        jobs: &[ScaledRect],
        dims: &[&[PixelRect]],
    ) -> Vec<Result<Vec<u8>, String>> {
        objc2::rc::autoreleasepool(|_| match DecodedImage::decode(image) {
            Ok(decoded) => jobs
                .iter()
                .enumerate()
                .map(|(k, j)| {
                    decoded
                        .crop_png_marked_dimmed(
                            j.rect,
                            j.scale,
                            j.mark,
                            dims.get(k).copied().unwrap_or_default(),
                        )
                        .map_err(|e| e.to_string())
                })
                .collect(),
            Err(e) => jobs.iter().map(|_| Err(e.to_string())).collect(),
        })
    }
}

#[cfg(test)]
mod tests;
