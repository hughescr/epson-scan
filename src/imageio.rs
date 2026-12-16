//! Decode a page image once and cut lossless crops from it (`ImageIO` and
//! `CoreGraphics` through the `objc2` crates; macOS only).
//!
//! [`DecodedImage::decode`] decodes the scanner's JPEG to pixels one time, at
//! full resolution (`kCGImageSourceShouldCacheImmediately`, so the decode
//! happens there and not inside the first crop). The pixels are the page as
//! shown: a file whose EXIF orientation tag is not 1 is decoded and its
//! pixels permuted into the shown order ([`crate::orient`]), so every
//! rectangle below is in the same space as Vision's boxes. [`DecodedImage::crop_png`]
//! then cuts any rectangle out of those pixels (`CGImageCreateWithImageInRect`
//! shares the decoded pixels; no copy of the page) and encodes it as PNG,
//! which is lossless: a reader sees the scan's own pixels, not a second round
//! of JPEG coding. One decode serves every crop of the page, so a caller that
//! needs many crops decodes once and loops.
//!
//! [`DecodedImage::crop_png_marked`] is the same cut with one more thing: a
//! [`Mark`], the columns of the word in question, becomes a solid black bar in
//! a white band that is *added* under the crop ([`MARK_BAND`] rows: [`MARK_GAP`]
//! white, [`MARK_BAR`] black, the rest white). The canvas grows; no scanned
//! pixel is drawn over, so the part above the band is the plain crop exactly.
//! It is drawn in the same call that cuts, so a page is still decoded once.
//!
//! [`DecodedImage::rgba`] copies the whole page as 8-bit colour
//! ([`RgbaImage`]), for the page input policy of `engine:ovis`
//! ([`crate::pipeline::compact`]): the policy measures its colour pixels
//! ([`RgbaImage::pixels`]), [`RgbaImage::gather`] keeps the rows and
//! columns the policy chose ([`PageShape`]), and
//! [`RgbaImage::into_png_scaled`] scales them to the exact size and encodes a
//! PNG. A [`RgbaImage`] is plain bytes and is `Send`. [`ImageHeader::read`]
//! gives a page's size and orientation without decoding it, so that the
//! caller can bound the memory the reshaping takes first.
//!
//! A [`DecodedImage`] holds `CoreGraphics` objects and stays on the thread
//! that made it (it is not `Send`). The calls create autoreleased Objective-C
//! objects; the caller wraps a batch in an `autoreleasepool`, as
//! [`crate::pipeline::crop::ImageIoCutter`] does.
//!
//! This file is the only place in the crate, besides `vision/objc.rs`, that
//! calls `unsafe` functions; each call has a `// SAFETY:` comment.

#![allow(unsafe_code)]

use std::fmt;
use std::ops::Range;

use objc2_core_foundation::{
    CFBoolean, CFData, CFDictionary, CFMutableData, CFNumber, CFRetained, CFString, CFType,
    CGPoint, CGRect, CGSize,
};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGBitmapContextCreateImage, CGBitmapContextGetBytesPerRow,
    CGBitmapContextGetData, CGBitmapInfo, CGColorRenderingIntent, CGColorSpace, CGColorSpaceModel,
    CGContext, CGDataProvider, CGImage, CGImageAlphaInfo, CGInterpolationQuality, CGPDFBox,
    CGPDFDocument, CGPDFPage,
};
use objc2_image_io::{
    CGImageDestination, CGImageSource, kCGImageDestinationLossyCompressionQuality,
    kCGImageSourceShouldCache, kCGImageSourceShouldCacheImmediately,
};

use crate::orient::Orientation;

/// A rectangle of whole pixels, origin at the image's top-left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelRect {
    /// Left edge.
    pub x: u32,
    /// Top edge.
    pub y: u32,
    /// Width, at least 1.
    pub width: u32,
    /// Height, at least 1.
    pub height: u32,
}

/// Why an image could not be decoded or cut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageError {
    /// There were no bytes.
    Empty,
    /// `ImageIO` could not open or decode the bytes as an image.
    Undecodable,
    /// The rectangle has no area or reaches outside the image.
    BadRect(PixelRect),
    /// `CoreGraphics` could not cut or encode the crop.
    Encode,
    /// The mark has no width or is not inside the crop's columns.
    BadMark(Mark),
    /// The enlargement factor is 0, above [`MAX_SCALE`], or would make the
    /// image larger than [`MAX_SCALED_SIDE`] pixels on a side.
    BadScale(u32),
}

/// The largest enlargement factor [`DecodedImage::crop_png_scaled`] takes.
pub const MAX_SCALE: u32 = 8;

/// The height, in output pixels, of the white band that
/// [`DecodedImage::crop_png_marked`] adds under a crop that carries a [`Mark`].
pub const MARK_BAND: u32 = 24;

/// White rows between the crop and the black bar, in output pixels.
pub const MARK_GAP: u32 = 6;

/// The height of the black bar, in output pixels.
pub const MARK_BAR: u32 = 8;

/// The opacity of the white that
/// [`DecodedImage::crop_png_marked_dimmed`] lays over a faded part of a
/// crop: black ink there becomes grey level 0.8 (204 of 255), paper stays
/// paper.
pub const DIM_ALPHA: f64 = 0.8;

/// A horizontal extent of the page, in whole page pixels, that
/// [`DecodedImage::crop_png_marked`] marks with a black bar under the crop:
/// the target word of a dispute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    /// Left edge, in page pixels (the same coordinates as the [`PixelRect`]).
    pub x: u32,
    /// Width, at least 1.
    pub width: u32,
}

/// The longest side, in pixels, of an enlarged crop.
pub const MAX_SCALED_SIDE: u32 = 16_384;

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("empty image input"),
            Self::Undecodable => f.write_str("bytes are not a decodable image"),
            Self::BadRect(r) => write!(
                f,
                "crop {}x{} at ({}, {}) is empty or outside the image",
                r.width, r.height, r.x, r.y
            ),
            Self::Encode => f.write_str("the crop could not be cut and encoded"),
            Self::BadMark(m) => write!(
                f,
                "the mark of {} columns at {} is empty or not inside the crop",
                m.width, m.x
            ),
            Self::BadScale(factor) => write!(
                f,
                "enlargement by {factor} is not allowed (1 to {MAX_SCALE}, at most {MAX_SCALED_SIDE} pixels a side)"
            ),
        }
    }
}

impl std::error::Error for ImageError {}

/// A grayscale image: 8 bits a pixel, row by row from the top, 255 white.
/// Built by [`DecodedImage::thumbnail_gray`], or by hand in tests of code
/// that only needs pixels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrayImage {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl GrayImage {
    /// An image of `width` x `height` pixels, or `None` if either is 0 or
    /// `pixels` does not hold exactly `width * height` bytes.
    #[must_use]
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Option<Self> {
        let want = u64::from(width) * u64::from(height);
        (width > 0 && height > 0 && u64::try_from(pixels.len()).ok() == Some(want)).then_some(
            Self {
                width,
                height,
                pixels,
            },
        )
    }

    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The pixels, `width * height` bytes, row by row from the top.
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// The image as an 8-bit grey PNG file (lossless): the crops that the
    /// second Vision pass of [`crate::missed`] reads.
    ///
    /// # Errors
    /// [`ImageError::Encode`] if `CoreGraphics` fails.
    pub fn png(&self) -> Result<Vec<u8>, ImageError> {
        let columns = usize::try_from(self.width).map_err(|_| ImageError::Encode)?;
        let rows = usize::try_from(self.height).map_err(|_| ImageError::Encode)?;
        let mut pixels = self.pixels.clone();
        let space = CGColorSpace::new_device_gray().ok_or(ImageError::Encode)?;
        // SAFETY: `pixels` holds `columns * rows` bytes (checked by
        // `GrayImage::new`), 8 bits of one gray component per pixel and
        // `columns` bytes a row, as passed; the context and the image made
        // from it are the only users of the buffer, which is neither moved
        // nor changed until the PNG is encoded; the bitmap info is
        // `kCGImageAlphaNone`, which DeviceGray at 8 bits supports.
        let context = unsafe {
            CGBitmapContextCreate(
                pixels.as_mut_ptr().cast(),
                columns,
                rows,
                8,
                columns,
                Some(&space),
                CGImageAlphaInfo::None.0,
            )
        }
        .ok_or(ImageError::Encode)?;
        let image = CGBitmapContextCreateImage(Some(&context)).ok_or(ImageError::Encode)?;
        drop(context);
        let png = encode_png(&image);
        drop(image);
        drop(pixels);
        png
    }
}

/// A crop's pixels at its own size, in the page's own colour space and
/// sample format, for code that paints on them before the crop is encoded
/// ([`crate::pipeline::crop`] paints out the lines of other blocks). Made by
/// [`DecodedImage::crop_pixels`] for a page that
/// [`DecodedImage::paint_channels`] says can be painted.
pub struct CropPixels {
    rect: PixelRect,
    channels: usize,
    pixels: Vec<u8>,
    space: CFRetained<CGColorSpace>,
}

impl CropPixels {
    /// The page rectangle the pixels are of.
    #[must_use]
    pub fn rect(&self) -> PixelRect {
        self.rect
    }

    /// Bytes a pixel: 1 (grey) or 4 (red, green, blue, one byte that is not
    /// colour).
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The pixels, `width * height * channels` bytes, row by row from the
    /// top.
    pub fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.pixels
    }

    /// The pixels of `part` (page pixels, inside [`rect`](Self::rect)) as a
    /// PNG file, in the colour space and sample format of the page: 8-bit
    /// grey, or 8-bit colour with no alpha.
    ///
    /// # Errors
    /// [`ImageError::BadRect`] if `part` is empty or not inside the crop,
    /// [`ImageError::Encode`] if `CoreGraphics` fails.
    pub fn png_of(&self, part: PixelRect) -> Result<Vec<u8>, ImageError> {
        let copy = self.part(part)?;
        encode_pixels(&copy, part, self.channels, &self.space, "public.png", None)
    }

    /// All the pixels as a PNG file, encoded from the buffer itself (no
    /// copy of it is made), as [`png_of`](Self::png_of) encodes a part.
    ///
    /// # Errors
    /// [`ImageError::Encode`] if `CoreGraphics` fails.
    pub fn png(&mut self) -> Result<Vec<u8>, ImageError> {
        let rect = self.rect;
        encode_pixels(
            &self.pixels,
            rect,
            self.channels,
            &self.space,
            "public.png",
            None,
        )
    }

    /// All the pixels as a JPEG file at `quality` (0 to 1), with no
    /// orientation tag, in the colour space of the page, encoded from the
    /// buffer itself.
    ///
    /// # Errors
    /// [`ImageError::Encode`] if `CoreGraphics` fails.
    pub fn jpeg(&mut self, quality: f64) -> Result<Vec<u8>, ImageError> {
        let rect = self.rect;
        encode_pixels(
            &self.pixels,
            rect,
            self.channels,
            &self.space,
            "public.jpeg",
            Some(quality),
        )
    }

    /// The rows of `part` (inside the crop), copied into a buffer of their
    /// own (a strip of a block is a few rows of it).
    fn part(&self, part: PixelRect) -> Result<Vec<u8>, ImageError> {
        let inside = part.width > 0
            && part.height > 0
            && part.x >= self.rect.x
            && part.y >= self.rect.y
            && u64::from(part.x) + u64::from(part.width)
                <= u64::from(self.rect.x) + u64::from(self.rect.width)
            && u64::from(part.y) + u64::from(part.height)
                <= u64::from(self.rect.y) + u64::from(self.rect.height);
        if !inside {
            return Err(ImageError::BadRect(part));
        }
        let stride = self.rect.width as usize * self.channels;
        let row_bytes = part.width as usize * self.channels;
        let left = (part.x - self.rect.x) as usize * self.channels;
        let top = (part.y - self.rect.y) as usize;
        let mut pixels = Vec::with_capacity(row_bytes * part.height as usize);
        for row in self.pixels[top * stride..]
            .chunks_exact(stride)
            .take(part.height as usize)
        {
            pixels.extend_from_slice(&row[left..left + row_bytes]);
        }
        Ok(pixels)
    }
}

/// `pixels` (`width` x `height`, `channels` bytes a pixel: 1 for device
/// grey, 4 for device RGB with an unused fourth byte; rows with no padding)
/// encoded as a JPEG file at `quality` (0 to 1), with no orientation tag:
/// the re-encoded page pictures of a PDF ([`crate::pageimage`]). The buffer
/// is read where it is, for the call.
///
/// # Errors
/// [`ImageError::Encode`] if the size does not match the buffer, `channels`
/// is not 1 or 4, or `CoreGraphics` fails.
pub fn jpeg_of_pixels(
    pixels: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    quality: f64,
) -> Result<Vec<u8>, ImageError> {
    let space = match channels {
        1 => CGColorSpace::new_device_gray(),
        4 => CGColorSpace::new_device_rgb(),
        _ => None,
    }
    .ok_or(ImageError::Encode)?;
    let rect = PixelRect {
        x: 0,
        y: 0,
        width,
        height,
    };
    encode_pixels(pixels, rect, channels, &space, "public.jpeg", Some(quality))
}

/// [`jpeg_of_pixels`], as a JPEG 2000 file (`ImageIO` writes the JP2
/// format: signature, file type and header boxes with an enumerated colour
/// specification, sRGB or greyscale, then the codestream). The quality, 0
/// to 1, sets the size more than the fidelity: about 0.37 times it in bytes
/// a pixel.
///
/// # Errors
/// As [`jpeg_of_pixels`].
pub fn jpx_of_pixels(
    pixels: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    quality: f64,
) -> Result<Vec<u8>, ImageError> {
    let space = match channels {
        1 => CGColorSpace::new_device_gray(),
        4 => CGColorSpace::new_device_rgb(),
        _ => None,
    }
    .ok_or(ImageError::Encode)?;
    let rect = PixelRect {
        x: 0,
        y: 0,
        width,
        height,
    };
    encode_pixels(
        pixels,
        rect,
        channels,
        &space,
        "public.jpeg-2000",
        Some(quality),
    )
}

/// `pixels` (exactly `rect`'s pixels, `channels` bytes each, rows with no
/// padding, in `space`) encoded as one file of type `uti` at `quality`,
/// read where they are (no copy is made).
fn encode_pixels(
    pixels: &[u8],
    rect: PixelRect,
    channels: usize,
    space: &CGColorSpace,
    uti: &'static str,
    quality: Option<f64>,
) -> Result<Vec<u8>, ImageError> {
    let columns = rect.width as usize;
    let rows = rect.height as usize;
    let row_bytes = columns * channels;
    if pixels.len() != row_bytes * rows || !matches!(channels, 1 | 4) {
        return Err(ImageError::Encode);
    }
    let info = if channels == 1 {
        CGImageAlphaInfo::None
    } else {
        CGImageAlphaInfo::NoneSkipLast
    };
    // SAFETY: `pixels` is a live buffer of `pixels.len()` bytes for the
    // whole call; the provider made over it (with no release callback: the
    // bytes are borrowed, not owned) and the image made from the provider
    // are both dropped before this function returns, and `encode` has
    // written the whole file before it returns, so nothing reads the bytes
    // after the borrow ends; `CoreGraphics` only reads through a data
    // provider, so the shared borrow is not written through.
    let provider = unsafe {
        CGDataProvider::with_data(
            std::ptr::null_mut(),
            pixels.as_ptr().cast(),
            pixels.len(),
            None,
        )
    }
    .ok_or(ImageError::Encode)?;
    // SAFETY: no decode array (a null pointer is allowed); the provider
    // holds `rows * row_bytes` bytes (checked above), 8 bits per component,
    // `channels` components a pixel (the fourth of four skipped), in an
    // 8-bit gray or RGB space that supports that bitmap info.
    let image = unsafe {
        CGImage::new(
            columns,
            rows,
            8,
            8 * channels,
            row_bytes,
            Some(space),
            CGBitmapInfo(info.0),
            Some(&provider),
            std::ptr::null(),
            false,
            CGColorRenderingIntent::RenderingIntentDefault,
        )
    }
    .ok_or(ImageError::Encode)?;
    let encoded = encode(&image, uti, quality);
    drop(image);
    drop(provider);
    encoded
}

/// Page `index` (from 0) of the PDF file `pdf`, drawn by `CoreGraphics`'
/// PDF renderer (the one under `PDFKit`, Preview and Quick Look) on white at
/// `scale` pixels a point, with high-quality image interpolation, as 8-bit
/// colour in sRGB: colour-managed as a viewer draws into its window, so
/// `DeviceGray` and `DeviceRGB` images go through the profiles `CoreGraphics`
/// gives them (Generic Gray Gamma 2.2 and sRGB), as do JPEG 2000 files'
/// colour specifications. For checking that a written page draws as the page
/// picture encoder assumes ([`crate::pageimage`]).
///
/// # Errors
/// [`ImageError::Undecodable`] if the bytes are not a PDF with that page,
/// [`ImageError::BadScale`] if the drawing would be empty or larger than
/// [`MAX_SCALED_SIDE`] on a side, [`ImageError::Encode`] if `CoreGraphics`
/// fails.
pub fn render_pdf_page(pdf: &[u8], index: usize, scale: f64) -> Result<RgbaImage, ImageError> {
    let data = CFData::from_bytes(pdf);
    let provider = CGDataProvider::with_cf_data(Some(&data)).ok_or(ImageError::Undecodable)?;
    let document = CGPDFDocument::with_provider(Some(&provider)).ok_or(ImageError::Undecodable)?;
    let page = CGPDFDocument::page(Some(&document), index + 1).ok_or(ImageError::Undecodable)?;
    let media = CGPDFPage::box_rect(Some(&page), CGPDFBox::MediaBox);
    let side = |points: f64| -> Result<u32, ImageError> {
        let pixels = (points * scale).round();
        if !(pixels >= 1.0 && pixels <= f64::from(MAX_SCALED_SIDE)) {
            return Err(ImageError::BadScale(0));
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let p = pixels as u32;
        Ok(p)
    };
    let (width, height) = (side(media.size.width)?, side(media.size.height)?);
    let (columns, rows) = (width as usize, height as usize);
    let mut pixels = vec![255_u8; columns * rows * 4];
    // SAFETY: the documented `CoreGraphics` constant, a live `CFString`.
    let space = CGColorSpace::with_name(Some(unsafe { objc2_core_graphics::kCGColorSpaceSRGB }))
        .ok_or(ImageError::Encode)?;
    // SAFETY: `pixels` holds `columns * rows * 4` bytes, 8 bits of three
    // colour components and one skipped byte per pixel and `columns * 4`
    // bytes a row, as passed; the context is the only user of the buffer,
    // which is neither moved nor read until the context is dropped below;
    // `kCGImageAlphaNoneSkipLast` is a format an 8-bit RGB space supports.
    let context = unsafe {
        CGBitmapContextCreate(
            pixels.as_mut_ptr().cast(),
            columns,
            rows,
            8,
            columns * 4,
            Some(&space),
            CGImageAlphaInfo::NoneSkipLast.0,
        )
    }
    .ok_or(ImageError::Encode)?;
    CGContext::set_rgb_fill_color(Some(&context), 1.0, 1.0, 1.0, 1.0);
    CGContext::fill_rect(
        Some(&context),
        CGRect::new(
            CGPoint::new(0.0, 0.0),
            CGSize::new(f64::from(width), f64::from(height)),
        ),
    );
    CGContext::set_interpolation_quality(Some(&context), CGInterpolationQuality::High);
    CGContext::scale_ctm(Some(&context), scale, scale);
    CGContext::translate_ctm(Some(&context), -media.origin.x, -media.origin.y);
    CGContext::draw_pdf_page(Some(&context), Some(&page));
    drop(context);
    RgbaImage::new(width, height, pixels).ok_or(ImageError::Encode)
}

/// How a page is reshaped for a reader ([`crate::pipeline::compact`]): the
/// rows and columns of the page that are kept, as ranges in the page's own
/// pixels (in order, not overlapping), and the size the kept pixels are
/// scaled to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageShape {
    /// The kept rows, top to bottom.
    pub rows: Vec<Range<u32>>,
    /// The kept columns, left to right.
    pub cols: Vec<Range<u32>>,
    /// The width of the result in pixels.
    pub width: u32,
    /// The height of the result in pixels.
    pub height: u32,
}

impl PageShape {
    /// Whether the shape keeps every row and column of an image of `width` x
    /// `height` (it only scales).
    #[must_use]
    pub fn keeps_all_of(&self, width: u32, height: u32) -> bool {
        matches!(self.rows.as_slice(), [rows] if *rows == (0..height))
            && matches!(self.cols.as_slice(), [cols] if *cols == (0..width))
    }
}

/// What an image's header says, read without decoding the pixels: its size
/// as shown and its orientation tag, for the page input policy
/// ([`crate::pipeline::compact`]), which must know how much memory a page
/// takes before it decodes the page, and for the orientation step
/// ([`crate::orient`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageHeader {
    /// Width in pixels as shown: the stored height for an orientation tag
    /// that exchanges the axes (5 to 8), else the stored width. This is the
    /// width [`DecodedImage::decode`] gives and Vision reads.
    pub width: u32,
    /// Height in pixels as shown.
    pub height: u32,
    /// The orientation tag (EXIF: 1 is upright, 2 to 8 are mirrored or
    /// turned), if the image has one.
    pub orientation: Option<u32>,
}

impl ImageHeader {
    /// The header of the first image in `bytes` (JPEG, PNG, ...).
    ///
    /// # Errors
    /// [`ImageError::Empty`] for no bytes, [`ImageError::Undecodable`] if
    /// `ImageIO` cannot open them or finds no size in them.
    pub fn read(bytes: &[u8]) -> Result<Self, ImageError> {
        if bytes.is_empty() {
            return Err(ImageError::Empty);
        }
        // SAFETY: `options` is `None`; the data ref is a live `CFData` we just
        // made, and the source retains what it needs from it.
        let source = unsafe { CGImageSource::with_data(&CFData::from_bytes(bytes), None) }
            .ok_or(ImageError::Undecodable)?;
        // SAFETY: index 0 of a live source; `options` is `None`.
        let properties =
            unsafe { source.properties_at_index(0, None) }.ok_or(ImageError::Undecodable)?;
        let side = |name: &str| {
            number(&properties, name)
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
        };
        let orientation = number(&properties, "Orientation").and_then(|n| u32::try_from(n).ok());
        let (width, height) = orientation
            .and_then(Orientation::from_tag)
            .unwrap_or_default()
            .shown_size(
                side("PixelWidth").ok_or(ImageError::Undecodable)?,
                side("PixelHeight").ok_or(ImageError::Undecodable)?,
            );
        Ok(Self {
            width,
            height,
            orientation,
        })
    }

    /// The bytes [`DecodedImage::rgba`] and the work after it take for a page
    /// of this size: the page as 8-bit colour, and a second raster of at most
    /// that size (the kept rows and columns, or the scaled page). Saturates.
    #[must_use]
    pub fn working_bytes(&self) -> u64 {
        u64::from(self.width)
            .saturating_mul(u64::from(self.height))
            .saturating_mul(4 * 2)
    }
}

/// The integer `ImageIO` gives for the property `name` (the string value of a
/// `kCGImageProperty...` key) in `properties`, if there is one.
fn number(properties: &CFDictionary, name: &str) -> Option<i64> {
    let key = CFString::from_str(name);
    // SAFETY: the key is a live `CFString`, the type `ImageIO`'s property
    // dictionaries are keyed by.
    let raw = unsafe { properties.value(std::ptr::from_ref::<CFString>(&key).cast()) };
    // SAFETY: a value that is present is a live CoreFoundation object owned
    // by the dictionary, which `properties` keeps alive for as long as the
    // reference is used here; a missing one is null, which `as_ref` maps to
    // `None`.
    let value: &CFType = unsafe { raw.cast::<CFType>().as_ref() }?;
    value.downcast_ref::<CFNumber>()?.as_i64()
}

/// `ImageIO`'s option key that chooses its hardware-accelerated decoder.
/// It is not in the public headers; `ImageIO` exports it under this name and
/// takes the name as its value.
const USE_HARDWARE_ACCELERATION: &str = "kCGImageSourceUseHardwareAcceleration";

/// The options [`DecodedImage::decode`] creates its image with. An upright
/// image (`up`) is decoded at once into `ImageIO`'s cache; a tagged one is
/// decoded straight into the buffer it is turned from. Either is decoded in
/// software ([`USE_HARDWARE_ACCELERATION`] false): where the hardware
/// decoder is available `ImageIO` uses it by default, and it gives other
/// pixels for the same JPEG than the software decoder, which is what a
/// process without it (a sandboxed one) gets. Every measurement of a page,
/// the blank decision's dropping of sides among them, must be the same for
/// the same file, so the decoder is not left to what the process can reach.
/// The option holds only on a source whose properties have not been read.
fn decode_options(up: bool) -> CFRetained<CFDictionary<CFString, CFBoolean>> {
    // SAFETY: the keys are the documented `ImageIO` constants, live
    // `CFString`s.
    let cache = unsafe {
        if up {
            kCGImageSourceShouldCacheImmediately
        } else {
            kCGImageSourceShouldCache
        }
    };
    let hardware = CFString::from_static_str(USE_HARDWARE_ACCELERATION);
    CFDictionary::from_slices(
        &[cache, &hardware],
        &[CFBoolean::new(up), CFBoolean::new(false)],
    )
}

/// A colour image: 8-bit red, green, blue and an unused fourth byte per
/// pixel, row by row from the top. This is the layout `CoreGraphics` draws
/// RGB into (`kCGImageAlphaNoneSkipLast`); the fourth byte is not an alpha.
/// Made by [`DecodedImage::rgba`], or by hand in tests of code that only
/// needs pixels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaImage {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl RgbaImage {
    /// An image of `width` x `height` pixels, or `None` if either is 0 or
    /// `pixels` does not hold exactly `width * height * 4` bytes.
    #[must_use]
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Option<Self> {
        let want = u64::from(width) * u64::from(height) * 4;
        (width > 0 && height > 0 && u64::try_from(pixels.len()).ok() == Some(want)).then_some(
            Self {
                width,
                height,
                pixels,
            },
        )
    }

    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The pixels, `width * height * 4` bytes, row by row from the top.
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// The pixels to change in place (the size stays).
    pub fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.pixels
    }

    /// The pixels, given up.
    #[must_use]
    pub fn into_pixels(self) -> Vec<u8> {
        self.pixels
    }

    /// The brightness of every pixel, `(299 r + 587 g + 114 b) / 1000`
    /// (integer arithmetic, rounded down).
    #[must_use]
    pub fn luminance(&self) -> GrayImage {
        let pixels = self
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| {
                let sum = u32::from(p[0]) * 299 + u32::from(p[1]) * 587 + u32::from(p[2]) * 114;
                // At most 255 * 1000 / 1000.
                u8::try_from(sum / 1000).unwrap_or(u8::MAX)
            })
            .collect();
        GrayImage {
            width: self.width,
            height: self.height,
            pixels,
        }
    }

    /// The image of the pixels in `rows` x `cols` (each range of the image's
    /// own rows and columns, in order), or `None` if a range is empty, runs
    /// past the image, or comes before the end of the one before it, or if
    /// nothing is left.
    #[must_use]
    pub fn gather(&self, rows: &[Range<u32>], cols: &[Range<u32>]) -> Option<Self> {
        let well_formed = |ranges: &[Range<u32>], limit: u32| {
            let mut at = 0;
            ranges.iter().all(|r| {
                let ok = r.start >= at && r.end > r.start && r.end <= limit;
                at = r.end;
                ok
            })
        };
        if !well_formed(rows, self.height) || !well_formed(cols, self.width) {
            return None;
        }
        let count = |ranges: &[Range<u32>]| ranges.iter().map(|r| r.end - r.start).sum::<u32>();
        let (width, height) = (count(cols), count(rows));
        let stride = usize::try_from(self.width).ok()? * 4;
        let mut pixels = Vec::with_capacity(
            usize::try_from(width)
                .ok()?
                .checked_mul(usize::try_from(height).ok()?)?
                .checked_mul(4)?,
        );
        for row in rows {
            for y in row.clone() {
                let line = &self.pixels[usize::try_from(y).ok()? * stride..][..stride];
                for col in cols {
                    pixels.extend_from_slice(
                        &line[usize::try_from(col.start).ok()? * 4
                            ..usize::try_from(col.end).ok()? * 4],
                    );
                }
            }
        }
        Self::new(width, height, pixels)
    }

    /// The image scaled to `width` x `height` pixels (`CoreGraphics`,
    /// `kCGInterpolationHigh`; no scaling at the image's own size), as a PNG
    /// file. Consumes the image: its pixels are lent to `CoreGraphics` for
    /// the call.
    ///
    /// # Errors
    /// [`ImageError::BadScale`] if a side is 0 or above [`MAX_SCALED_SIDE`],
    /// [`ImageError::Encode`] if `CoreGraphics` fails.
    pub fn into_png_scaled(mut self, width: u32, height: u32) -> Result<Vec<u8>, ImageError> {
        for side in [width, height] {
            if side == 0 || side > MAX_SCALED_SIDE {
                return Err(ImageError::BadScale(side));
            }
        }
        let columns = usize::try_from(self.width).map_err(|_| ImageError::Encode)?;
        let rows = usize::try_from(self.height).map_err(|_| ImageError::Encode)?;
        let space = CGColorSpace::new_device_rgb().ok_or(ImageError::Encode)?;
        // SAFETY: `pixels` holds `columns * rows * 4` bytes (checked by
        // `RgbaImage::new`), 8 bits of three colour components and one
        // skipped byte per pixel and `columns * 4` bytes a row, as passed;
        // `self` owns the buffer and is alive until the end of the
        // function, after the context and the images made from it are
        // dropped; the bitmap info is `kCGImageAlphaNoneSkipLast`, which
        // DeviceRGB at 8 bits supports.
        let context = unsafe {
            CGBitmapContextCreate(
                self.pixels.as_mut_ptr().cast(),
                columns,
                rows,
                8,
                columns * 4,
                Some(&space),
                CGImageAlphaInfo::NoneSkipLast.0,
            )
        }
        .ok_or(ImageError::Encode)?;
        let source = CGBitmapContextCreateImage(Some(&context)).ok_or(ImageError::Encode)?;
        if (width, height) == (self.width, self.height) {
            return encode_png(&source);
        }
        let target_columns = usize::try_from(width).map_err(|_| ImageError::Encode)?;
        let target_rows = usize::try_from(height).map_err(|_| ImageError::Encode)?;
        // SAFETY: `data` is null, so CoreGraphics allocates and owns the
        // pixels; the size is at least 1 x 1 and the sides are bounded by
        // `MAX_SCALED_SIDE`; 8 bits per component and four bytes a pixel, so
        // `width * 4` bytes a row; the bitmap info is
        // `kCGImageAlphaNoneSkipLast`, which DeviceRGB at 8 bits supports.
        let scaled_context = unsafe {
            CGBitmapContextCreate(
                std::ptr::null_mut(),
                target_columns,
                target_rows,
                8,
                target_columns * 4,
                Some(&space),
                CGImageAlphaInfo::NoneSkipLast.0,
            )
        }
        .ok_or(ImageError::Encode)?;
        CGContext::set_interpolation_quality(Some(&scaled_context), CGInterpolationQuality::High);
        let target = CGRect::new(
            CGPoint::new(0.0, 0.0),
            CGSize::new(f64::from(width), f64::from(height)),
        );
        CGContext::draw_image(Some(&scaled_context), target, Some(&source));
        let scaled = CGBitmapContextCreateImage(Some(&scaled_context)).ok_or(ImageError::Encode)?;
        encode_png(&scaled)
    }
}

/// One decoded page image.
pub struct DecodedImage {
    image: CFRetained<CGImage>,
    width: u32,
    height: u32,
}

impl DecodedImage {
    /// Decode the first image in `bytes` (JPEG, PNG, ...) completely, as it
    /// is shown: an orientation tag other than 1 is applied to the pixels
    /// ([`crate::orient`]), so the image is the upright pixel buffer that
    /// Vision's boxes refer to. An image with no tag, or tag 1, is decoded
    /// as stored. A tagged image is decoded into a buffer of its own and
    /// moved into a second one in its shown order (an exact permutation of
    /// the pixels), the first freed before the image is made from the
    /// second: the turn holds two full-size buffers at most. Its pixels keep
    /// the image's own colour space and 8-bit grey or colour format where
    /// the image has one of those ([`paint_channels`](Self::paint_channels)),
    /// and are converted to 8-bit device RGB otherwise. The decoder is
    /// `ImageIO`'s software one in every process ([`decode_options`]), so
    /// the same bytes give the same pixels.
    ///
    /// # Errors
    /// [`ImageError::Empty`] for no bytes, [`ImageError::Undecodable`] if
    /// `ImageIO` cannot open or decode them or the image has no pixels,
    /// [`ImageError::Encode`] if the turned buffer cannot be made.
    pub fn decode(bytes: &[u8]) -> Result<Self, ImageError> {
        if bytes.is_empty() {
            return Err(ImageError::Empty);
        }
        let data = CFData::from_bytes(bytes);
        // The orientation is read from a source of its own: a source whose
        // properties were read before its image was made decodes with the
        // hardware decoder whatever the image's options say.
        // SAFETY: `options` is `None`; the data ref is a live `CFData` we just
        // made, and the source retains what it needs from it.
        let header =
            unsafe { CGImageSource::with_data(&data, None) }.ok_or(ImageError::Undecodable)?;
        // SAFETY: index 0 of a live source; `options` is `None`.
        let orientation = unsafe { header.properties_at_index(0, None) }
            .and_then(|p| number(&p, "Orientation"))
            .and_then(|n| u32::try_from(n).ok())
            .and_then(Orientation::from_tag)
            .unwrap_or_default();
        drop(header);
        // SAFETY: as for `header`.
        let source =
            unsafe { CGImageSource::with_data(&data, None) }.ok_or(ImageError::Undecodable)?;
        let options = decode_options(orientation.is_up());
        // SAFETY: index 0 of a live source; `options` is a dictionary of the
        // documented key and value types (generics erased to what the
        // function takes).
        let image = unsafe { source.image_at_index(0, Some(options.as_opaque())) }
            .ok_or(ImageError::Undecodable)?;
        let image = if orientation.is_up() {
            image
        } else {
            shown(&image, orientation)?
        };
        let width =
            u32::try_from(CGImage::width(Some(&image))).map_err(|_| ImageError::Undecodable)?;
        let height =
            u32::try_from(CGImage::height(Some(&image))).map_err(|_| ImageError::Undecodable)?;
        if width == 0 || height == 0 {
            return Err(ImageError::Undecodable);
        }
        Ok(Self {
            image,
            width,
            height,
        })
    }

    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The pixels of `rect`, enlarged by the whole number `factor` and
    /// converted to 8-bit grayscale, as a PNG file. The enlargement
    /// interpolates smoothly (`kCGInterpolationHigh`), so a flat region keeps
    /// its level and edges stay crisp; nothing is sharpened or thresholded.
    /// This is the picture the dispute tiebreaker is shown: cost to a model
    /// depends on pixel count, not on colour, and the decision is about
    /// glyph shapes.
    ///
    /// # Errors
    /// [`ImageError::BadRect`] if the rectangle has no area or is not wholly
    /// inside the image, [`ImageError::BadScale`] if `factor` is 0, above
    /// [`MAX_SCALE`], or makes a side longer than [`MAX_SCALED_SIDE`],
    /// [`ImageError::Encode`] if `CoreGraphics` fails.
    pub fn crop_png_scaled(&self, rect: PixelRect, factor: u32) -> Result<Vec<u8>, ImageError> {
        self.crop_png_marked(rect, factor, None)
    }

    /// [`crop_png_scaled`](Self::crop_png_scaled) with a marked word: given a
    /// [`Mark`], the picture gets a white band of [`MARK_BAND`] rows added
    /// *under* it, with a solid black bar [`MARK_BAR`] rows high, [`MARK_GAP`]
    /// rows below the crop and as wide as the mark (its columns times
    /// `factor`). The canvas is extended; nothing is drawn over a scanned
    /// pixel, so the part above the band is exactly the unmarked picture.
    /// Without a mark this is `crop_png_scaled`.
    ///
    /// # Errors
    /// As [`crop_png_scaled`](Self::crop_png_scaled), where the band counts
    /// towards [`MAX_SCALED_SIDE`]; [`ImageError::BadMark`] if the mark has no
    /// width or reaches outside the columns of `rect`.
    pub fn crop_png_marked(
        &self,
        rect: PixelRect,
        factor: u32,
        mark: Option<Mark>,
    ) -> Result<Vec<u8>, ImageError> {
        self.crop_png_marked_dimmed(rect, factor, mark, &[])
    }

    /// [`crop_png_marked`](Self::crop_png_marked) with parts of the picture
    /// faded: the union of the rectangles of `dim` (page pixels; the parts
    /// inside `rect`, overlapping or not) is covered once with white at
    /// [`DIM_ALPHA`] after the crop is drawn, so ink there turns light grey,
    /// all of it alike, and paper stays paper. The dispute tiebreaker fades
    /// the other lines that crowd a line's picture
    /// ([`crate::tiebreak::geometry`]). Fading is presentation, not
    /// redaction: the faded ink is still in the picture. Nothing outside the
    /// rectangles changes; with no rectangle this is `crop_png_marked`,
    /// pixel for pixel.
    ///
    /// # Errors
    /// As [`crop_png_marked`](Self::crop_png_marked).
    pub fn crop_png_marked_dimmed(
        &self,
        rect: PixelRect,
        factor: u32,
        mark: Option<Mark>,
        dim: &[PixelRect],
    ) -> Result<Vec<u8>, ImageError> {
        let band = if mark.is_some() { MARK_BAND } else { 0 };
        let side = |len: u32, extra: u32| {
            len.checked_mul(factor)
                .and_then(|s| s.checked_add(extra))
                .filter(|&s| (1..=MAX_SCALE).contains(&factor) && s <= MAX_SCALED_SIDE)
        };
        let source = self.crop(rect)?;
        if let Some(m) = mark {
            let inside = m.width > 0
                && m.x >= rect.x
                && m.x
                    .checked_add(m.width)
                    .is_some_and(|r| r <= rect.x + rect.width);
            if !inside {
                return Err(ImageError::BadMark(m));
            }
        }
        let (Some(width), Some(picture), Some(height)) = (
            side(rect.width, 0),
            side(rect.height, 0),
            side(rect.height, band),
        ) else {
            return Err(ImageError::BadScale(factor));
        };
        let space = CGColorSpace::new_device_gray().ok_or(ImageError::Encode)?;
        // SAFETY: `data` is null, so CoreGraphics allocates and owns the
        // pixels; the size is at least 1 x 1 and the sides are bounded by
        // `MAX_SCALED_SIDE`; 8 bits per component, one gray component, so
        // `width` bytes a row; the bitmap info is `kCGImageAlphaNone`, which
        // DeviceGray at 8 bits supports.
        let context = unsafe {
            CGBitmapContextCreate(
                std::ptr::null_mut(),
                usize::try_from(width).map_err(|_| ImageError::Encode)?,
                usize::try_from(height).map_err(|_| ImageError::Encode)?,
                8,
                usize::try_from(width).map_err(|_| ImageError::Encode)?,
                Some(&space),
                CGImageAlphaInfo::None.0,
            )
        }
        .ok_or(ImageError::Encode)?;
        CGContext::set_interpolation_quality(Some(&context), CGInterpolationQuality::High);
        // CoreGraphics counts rows from the bottom: the band is the lowest
        // `band` rows and the picture sits on top of it.
        let target = CGRect::new(
            CGPoint::new(0.0, f64::from(band)),
            CGSize::new(f64::from(width), f64::from(picture)),
        );
        if let Some(m) = mark {
            // A new bitmap is black: make the band white, then the bar black,
            // before the picture is drawn above both. Both are whole-pixel
            // rectangles, so they are crisp without anti-aliasing.
            CGContext::set_should_antialias(Some(&context), false);
            CGContext::set_gray_fill_color(Some(&context), 1.0, 1.0);
            CGContext::fill_rect(
                Some(&context),
                CGRect::new(
                    CGPoint::new(0.0, 0.0),
                    CGSize::new(f64::from(width), f64::from(band)),
                ),
            );
            CGContext::set_gray_fill_color(Some(&context), 0.0, 1.0);
            CGContext::fill_rect(
                Some(&context),
                CGRect::new(
                    CGPoint::new(
                        f64::from((m.x - rect.x) * factor),
                        f64::from(band - MARK_GAP - MARK_BAR),
                    ),
                    CGSize::new(f64::from(m.width * factor), f64::from(MARK_BAR)),
                ),
            );
            CGContext::set_should_antialias(Some(&context), true);
        }
        CGContext::draw_image(Some(&context), target, Some(&source));
        let faded = faded_rects(rect, factor, band, dim);
        if !faded.is_empty() {
            CGContext::set_should_antialias(Some(&context), false);
            CGContext::set_gray_fill_color(Some(&context), 1.0, DIM_ALPHA);
            for r in faded {
                CGContext::fill_rect(Some(&context), r);
            }
        }
        let scaled = CGBitmapContextCreateImage(Some(&context)).ok_or(ImageError::Encode)?;
        encode_png(&scaled)
    }

    /// The whole page as 8-bit grayscale, scaled down (never up) so that its
    /// longer side is at most `max_side` pixels, keeping the aspect ratio
    /// (each side at least 1 pixel). `CoreGraphics` converts the colour and
    /// averages the pixels it merges (`kCGInterpolationHigh`), so speckle
    /// and paper texture are smoothed while a stroke keeps its darkness in
    /// proportion to its width. This is what blank-side detection looks at;
    /// nothing is sharpened or thresholded.
    ///
    /// # Errors
    /// [`ImageError::BadScale`] if `max_side` is 0 or above
    /// [`MAX_SCALED_SIDE`], [`ImageError::Encode`] if `CoreGraphics` fails.
    pub fn thumbnail_gray(&self, max_side: u32) -> Result<GrayImage, ImageError> {
        if max_side == 0 || max_side > MAX_SCALED_SIDE {
            return Err(ImageError::BadScale(max_side));
        }
        let longer = self.width.max(self.height);
        // Never enlarge: a page already within the bound keeps its size.
        let scaled = |len: u32| -> u32 {
            if longer <= max_side {
                len
            } else {
                let exact = f64::from(len) * f64::from(max_side) / f64::from(longer);
                // Rounded to a whole pixel count between 1 and `max_side`.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let pixels = exact.round() as u32;
                pixels.clamp(1, max_side)
            }
        };
        let (width, height) = (scaled(self.width), scaled(self.height));
        let columns = usize::try_from(width).map_err(|_| ImageError::Encode)?;
        let rows = usize::try_from(height).map_err(|_| ImageError::Encode)?;
        let mut pixels = vec![0_u8; columns * rows];
        let space = CGColorSpace::new_device_gray().ok_or(ImageError::Encode)?;
        // SAFETY: `pixels` holds `columns * rows` bytes, 8 bits of one gray
        // component per pixel and `columns` bytes a row, as passed; the
        // context is the only user of the buffer and is dropped (end of the
        // block) before `pixels` is read or moved; the bitmap info is
        // `kCGImageAlphaNone`, which DeviceGray at 8 bits supports.
        let context = unsafe {
            CGBitmapContextCreate(
                pixels.as_mut_ptr().cast(),
                columns,
                rows,
                8,
                columns,
                Some(&space),
                CGImageAlphaInfo::None.0,
            )
        }
        .ok_or(ImageError::Encode)?;
        CGContext::set_interpolation_quality(Some(&context), CGInterpolationQuality::High);
        let target = CGRect::new(
            CGPoint::new(0.0, 0.0),
            CGSize::new(f64::from(width), f64::from(height)),
        );
        CGContext::draw_image(Some(&context), target, Some(&self.image));
        drop(context);
        GrayImage::new(width, height, pixels).ok_or(ImageError::Encode)
    }

    /// The whole page at its own size as 8-bit colour ([`RgbaImage`]), for
    /// the page reshaper ([`crate::pipeline::compact`]). Pixels with no
    /// opacity of their own (a PNG with transparency) come out white;
    /// `CoreGraphics` converts the colour space.
    ///
    /// # Errors
    /// [`ImageError::Encode`] if the pixel buffer cannot be made or
    /// `CoreGraphics` fails.
    pub fn rgba(&self) -> Result<RgbaImage, ImageError> {
        let columns = usize::try_from(self.width).map_err(|_| ImageError::Encode)?;
        let rows = usize::try_from(self.height).map_err(|_| ImageError::Encode)?;
        let bytes = columns
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(4))
            .ok_or(ImageError::Encode)?;
        let mut pixels = vec![u8::MAX; bytes];
        let space = CGColorSpace::new_device_rgb().ok_or(ImageError::Encode)?;
        // SAFETY: `pixels` holds `columns * rows * 4` bytes, 8 bits of three
        // colour components and one skipped byte per pixel and `columns * 4`
        // bytes a row, as passed; the context is the only user of the buffer
        // and is dropped (end of the block) before `pixels` is read or
        // moved; the bitmap info is `kCGImageAlphaNoneSkipLast`, which
        // DeviceRGB at 8 bits supports.
        let context = unsafe {
            CGBitmapContextCreate(
                pixels.as_mut_ptr().cast(),
                columns,
                rows,
                8,
                columns * 4,
                Some(&space),
                CGImageAlphaInfo::NoneSkipLast.0,
            )
        }
        .ok_or(ImageError::Encode)?;
        let target = CGRect::new(
            CGPoint::new(0.0, 0.0),
            CGSize::new(f64::from(self.width), f64::from(self.height)),
        );
        CGContext::draw_image(Some(&context), target, Some(&self.image));
        drop(context);
        RgbaImage::new(self.width, self.height, pixels).ok_or(ImageError::Encode)
    }

    /// The pixels of `rect` at their own size (no scaling) as 8-bit
    /// grayscale, for code that looks at the ink in a crop (the strip cutter,
    /// [`crate::pipeline::crop::strips`]). `CoreGraphics` converts the colour;
    /// nothing is sharpened or thresholded.
    ///
    /// # Errors
    /// [`ImageError::BadRect`] if the rectangle has no area or is not wholly
    /// inside the image, [`ImageError::Encode`] if `CoreGraphics` fails.
    pub fn crop_gray(&self, rect: PixelRect) -> Result<GrayImage, ImageError> {
        let crop = self.crop(rect)?;
        let columns = usize::try_from(rect.width).map_err(|_| ImageError::Encode)?;
        let rows = usize::try_from(rect.height).map_err(|_| ImageError::Encode)?;
        let mut pixels = vec![0_u8; columns * rows];
        let space = CGColorSpace::new_device_gray().ok_or(ImageError::Encode)?;
        // SAFETY: `pixels` holds `columns * rows` bytes, 8 bits of one gray
        // component per pixel and `columns` bytes a row, as passed; the
        // context is the only user of the buffer and is dropped (end of the
        // block) before `pixels` is read or moved; the bitmap info is
        // `kCGImageAlphaNone`, which DeviceGray at 8 bits supports.
        let context = unsafe {
            CGBitmapContextCreate(
                pixels.as_mut_ptr().cast(),
                columns,
                rows,
                8,
                columns,
                Some(&space),
                CGImageAlphaInfo::None.0,
            )
        }
        .ok_or(ImageError::Encode)?;
        let target = CGRect::new(
            CGPoint::new(0.0, 0.0),
            CGSize::new(f64::from(rect.width), f64::from(rect.height)),
        );
        CGContext::draw_image(Some(&context), target, Some(&crop));
        drop(context);
        GrayImage::new(rect.width, rect.height, pixels).ok_or(ImageError::Encode)
    }

    /// The pixels of `rect` as a PNG file.
    ///
    /// # Errors
    /// [`ImageError::BadRect`] if the rectangle has no area or is not wholly
    /// inside the image, [`ImageError::Encode`] if `CoreGraphics` fails.
    pub fn crop_png(&self, rect: PixelRect) -> Result<Vec<u8>, ImageError> {
        let crop = self.crop(rect)?;
        encode_png(&crop)
    }

    /// Whether `rect` has an area and lies wholly inside the image.
    #[must_use]
    pub fn contains(&self, rect: PixelRect) -> bool {
        rect.width > 0
            && rect.height > 0
            && u64::from(rect.x) + u64::from(rect.width) <= u64::from(self.width)
            && u64::from(rect.y) + u64::from(rect.height) <= u64::from(self.height)
    }

    /// The bytes a pixel of [`crop_pixels`](Self::crop_pixels) takes (1 for
    /// grey, 4 for colour), or `None` if the page's pixels cannot be edited
    /// and encoded again as they are: only 8-bit grey and 8-bit RGB with no
    /// alpha can. A page with alpha, 16-bit samples, a palette, or another
    /// colour model (CMYK, Lab) is not painted, so its crops keep their own
    /// representation.
    #[must_use]
    pub fn paint_channels(&self) -> Option<usize> {
        paint_channels(&self.image)
    }

    /// The whole image as a PNG file, in its own colour space and sample
    /// format: what a page reader is sent for a page whose file is not shown
    /// as stored (its orientation is applied here; a reader might not apply
    /// it).
    ///
    /// # Errors
    /// [`ImageError::Encode`] if `CoreGraphics` fails.
    pub fn png(&self) -> Result<Vec<u8>, ImageError> {
        encode_png(&self.image)
    }

    /// The whole image as a JPEG file at `quality` (0 to 1), with no
    /// orientation tag: for a page whose lossless [`png`](Self::png) is too
    /// large for a reader.
    ///
    /// # Errors
    /// [`ImageError::Encode`] if `CoreGraphics` fails.
    pub fn jpeg(&self, quality: f64) -> Result<Vec<u8>, ImageError> {
        encode(&self.image, "public.jpeg", Some(quality))
    }

    /// The pixels of `rect` at their own size, in the page's own colour
    /// space, as 8-bit grey or 8-bit colour (whichever the page is), for code
    /// that edits them. The page's pixels are copied, not converted.
    ///
    /// # Errors
    /// [`ImageError::BadRect`] if the rectangle has no area or is not wholly
    /// inside the image, [`ImageError::Encode`] if the page cannot be painted
    /// ([`paint_channels`](Self::paint_channels)), the pixel buffer cannot be
    /// made or `CoreGraphics` fails.
    pub fn crop_pixels(&self, rect: PixelRect) -> Result<CropPixels, ImageError> {
        let crop = self.crop(rect)?;
        let channels = self.paint_channels().ok_or(ImageError::Encode)?;
        let space = CGImage::color_space(Some(&crop)).ok_or(ImageError::Encode)?;
        let columns = usize::try_from(rect.width).map_err(|_| ImageError::Encode)?;
        let rows = usize::try_from(rect.height).map_err(|_| ImageError::Encode)?;
        let bytes = columns
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(channels))
            .ok_or(ImageError::Encode)?;
        let mut pixels = vec![u8::MAX; bytes];
        let info = if channels == 1 {
            CGImageAlphaInfo::None
        } else {
            CGImageAlphaInfo::NoneSkipLast
        };
        // SAFETY: `pixels` holds `columns * rows * channels` bytes, 8 bits
        // per component and `columns * channels` bytes a row, as passed; the
        // context is the only user of the buffer and is dropped (end of the
        // block) before `pixels` is read or moved; the bitmap info is one
        // that an 8-bit gray or RGB space supports.
        let context = unsafe {
            CGBitmapContextCreate(
                pixels.as_mut_ptr().cast(),
                columns,
                rows,
                8,
                columns * channels,
                Some(&space),
                info.0,
            )
        }
        .ok_or(ImageError::Encode)?;
        let target = CGRect::new(
            CGPoint::new(0.0, 0.0),
            CGSize::new(f64::from(rect.width), f64::from(rect.height)),
        );
        CGContext::draw_image(Some(&context), target, Some(&crop));
        drop(context);
        Ok(CropPixels {
            rect,
            channels,
            pixels,
            space,
        })
    }

    /// The pixels of `rect`, sharing the decoded image's memory.
    fn crop(&self, rect: PixelRect) -> Result<CFRetained<CGImage>, ImageError> {
        if !self.contains(rect) {
            return Err(ImageError::BadRect(rect));
        }
        let area = CGRect::new(
            CGPoint::new(f64::from(rect.x), f64::from(rect.y)),
            CGSize::new(f64::from(rect.width), f64::from(rect.height)),
        );
        CGImage::with_image_in_rect(Some(&self.image), area).ok_or(ImageError::Encode)
    }
}

/// The bytes a pixel of `image` takes when it is copied in its own colour
/// space (1 for 8-bit grey, 4 for 8-bit RGB with no alpha), or `None` for
/// any other format (see [`DecodedImage::paint_channels`]).
fn paint_channels(image: &CGImage) -> Option<usize> {
    let image = Some(image);
    if CGImage::is_mask(image) || CGImage::bits_per_component(image) != 8 {
        return None;
    }
    let alpha = CGImage::alpha_info(image);
    let opaque = alpha == CGImageAlphaInfo::None
        || alpha == CGImageAlphaInfo::NoneSkipLast
        || alpha == CGImageAlphaInfo::NoneSkipFirst;
    if !opaque {
        return None;
    }
    let space = CGImage::color_space(image)?;
    let components = CGColorSpace::number_of_components(Some(&space));
    match CGColorSpace::model(Some(&space)) {
        CGColorSpaceModel::Monochrome if components == 1 => Some(1),
        CGColorSpaceModel::RGB if components == 3 => Some(4),
        _ => None,
    }
}

/// A bitmap context of `width` x `height` pixels of `channels` bytes whose
/// pixels `CoreGraphics` allocates and owns, with exactly
/// `width * channels` bytes a row.
fn bitmap(
    width: usize,
    height: usize,
    channels: usize,
    space: &CGColorSpace,
) -> Result<CFRetained<CGContext>, ImageError> {
    let info = if channels == 1 {
        CGImageAlphaInfo::None
    } else {
        CGImageAlphaInfo::NoneSkipLast
    };
    let row = width.checked_mul(channels).ok_or(ImageError::Encode)?;
    // SAFETY: `data` is null, so CoreGraphics allocates and owns the pixels;
    // the size is at least 1 x 1 (the caller's image has pixels); 8 bits per
    // component and `row` bytes a row for 1 (grey) or 4 (RGB and one skipped
    // byte) bytes a pixel; the bitmap info is one that an 8-bit grey or RGB
    // space supports.
    let context = unsafe {
        CGBitmapContextCreate(
            std::ptr::null_mut(),
            width,
            height,
            8,
            row,
            Some(space),
            info.0,
        )
    }
    .ok_or(ImageError::Encode)?;
    if CGBitmapContextGetBytesPerRow(Some(&context)) != row
        || CGBitmapContextGetData(Some(&context)).is_null()
    {
        return Err(ImageError::Encode);
    }
    Ok(context)
}

/// `stored`, a decoded image as its file stores it, as `orientation` shows
/// it ([`Orientation::display`]): drawn once into a bitmap of its own colour
/// space and format (8-bit device RGB if it has neither of the two that can
/// be kept), its pixels permuted into a second bitmap of the shown size, the
/// first freed, and the image made from the second.
fn shown(stored: &CGImage, orientation: Orientation) -> Result<CFRetained<CGImage>, ImageError> {
    let width = CGImage::width(Some(stored));
    let height = CGImage::height(Some(stored));
    if width == 0 || height == 0 {
        return Err(ImageError::Undecodable);
    }
    let (channels, space) = match paint_channels(stored) {
        Some(channels) => (
            channels,
            CGImage::color_space(Some(stored)).ok_or(ImageError::Encode)?,
        ),
        None => (4, CGColorSpace::new_device_rgb().ok_or(ImageError::Encode)?),
    };
    let from = bitmap(width, height, channels, &space)?;
    let to = if orientation.swaps_axes() {
        bitmap(height, width, channels, &space)?
    } else {
        bitmap(width, height, channels, &space)?
    };
    // Drawing decodes the stored image into `from` (it was made without
    // ImageIO's cache).
    let side = |n: usize| {
        u32::try_from(n)
            .map(f64::from)
            .map_err(|_| ImageError::Encode)
    };
    let whole = CGRect::new(
        CGPoint::new(0.0, 0.0),
        CGSize::new(side(width)?, side(height)?),
    );
    CGContext::draw_image(Some(&from), whole, Some(stored));
    let bytes = width * height * channels;
    // SAFETY: `bitmap` checked that each context owns a non-null buffer of
    // exactly `width * channels` bytes a row for its rows, `width * height
    // * channels` bytes in all for both (the shown size has the same pixel
    // count); the two buffers are distinct allocations; neither context is
    // drawn into, read or dropped while the slices live (they end with this
    // block).
    unsafe {
        let source = std::slice::from_raw_parts(
            CGBitmapContextGetData(Some(&from))
                .cast::<u8>()
                .cast_const(),
            bytes,
        );
        let target =
            std::slice::from_raw_parts_mut(CGBitmapContextGetData(Some(&to)).cast::<u8>(), bytes);
        if channels == 1 {
            let (source, _) = source.as_chunks::<1>();
            let (target, _) = target.as_chunks_mut::<1>();
            orientation.display_into(source, width, height, target);
        } else {
            let (source, _) = source.as_chunks::<4>();
            let (target, _) = target.as_chunks_mut::<4>();
            orientation.display_into(source, width, height, target);
        }
    }
    drop(from);
    // The context's pixels become the image's (copied only if the context
    // were drawn into again, which it is not: it is dropped here).
    let image = CGBitmapContextCreateImage(Some(&to)).ok_or(ImageError::Encode);
    drop(to);
    image
}

/// The faded part of a crop of `rect` enlarged `factor` times over a band of
/// `band` rows: the union of the parts of `dim` (page pixels) inside `rect`,
/// as rectangles that do not overlap ([`disjoint_union`]), in `CoreGraphics`
/// units (rows counted from the bottom). Every faded pixel is covered once,
/// so all fade alike.
fn faded_rects(rect: PixelRect, factor: u32, band: u32, dim: &[PixelRect]) -> Vec<CGRect> {
    let right = u64::from(rect.x) + u64::from(rect.width);
    let bottom = u64::from(rect.y) + u64::from(rect.height);
    // The parts of the rectangles inside the crop, in crop pixels.
    let inside: Vec<[u64; 4]> = dim
        .iter()
        .filter_map(|d| {
            let x0 = u64::from(d.x.max(rect.x));
            let y0 = u64::from(d.y.max(rect.y));
            let x1 = (u64::from(d.x) + u64::from(d.width)).min(right);
            let y1 = (u64::from(d.y) + u64::from(d.height)).min(bottom);
            (x0 < x1 && y0 < y1).then(|| {
                let (x, y) = (u64::from(rect.x), u64::from(rect.y));
                [x0 - x, y0 - y, x1 - x, y1 - y]
            })
        })
        .collect();
    disjoint_union(&inside)
        .into_iter()
        .map(|[left, top, x1, y1]| {
            // Whole crop pixels times the factor: exact in f64.
            #[allow(clippy::cast_precision_loss)]
            let at = |v: u64| (v * u64::from(factor)) as f64;
            let (w, h) = (x1 - left, y1 - top);
            // CoreGraphics counts rows from the bottom, band below.
            let from_bottom = u64::from(rect.height) - top - h;
            CGRect::new(
                CGPoint::new(at(left), at(from_bottom) + f64::from(band)),
                CGSize::new(at(w), at(h)),
            )
        })
        .collect()
}

/// The union of `rects` (`[left, top, right, bottom]`, each non-empty) as
/// rectangles that do not overlap: the edges of the rectangles cut the
/// plane into a grid, the cells that any rectangle covers are found with one
/// two-dimensional prefix sum, and each row of the grid gives one rectangle
/// per run of covered cells. Linear in the grid's cells (the grid has at
/// most twice as many columns and rows as there are rectangles) and in the
/// rectangles.
pub(crate) fn disjoint_union(rects: &[[u64; 4]]) -> Vec<[u64; 4]> {
    let mut xs: Vec<u64> = rects.iter().flat_map(|r| [r[0], r[2]]).collect();
    let mut ys: Vec<u64> = rects.iter().flat_map(|r| [r[1], r[3]]).collect();
    for edges in [&mut xs, &mut ys] {
        edges.sort_unstable();
        edges.dedup();
    }
    if xs.len() < 2 || ys.len() < 2 {
        return Vec::new();
    }
    let (columns, rows) = (xs.len(), ys.len());
    // Coverage changes at the grid's corners, summed into cells below.
    let mut cover = vec![0_i64; columns * rows];
    let at = |edges: &[u64], v: u64| edges.binary_search(&v).unwrap_or(0);
    for r in rects {
        let (x0, x1) = (at(&xs, r[0]), at(&xs, r[2]));
        let (y0, y1) = (at(&ys, r[1]), at(&ys, r[3]));
        cover[y0 * columns + x0] += 1;
        cover[y0 * columns + x1] -= 1;
        cover[y1 * columns + x0] -= 1;
        cover[y1 * columns + x1] += 1;
    }
    for y in 0..rows {
        for x in 0..columns {
            let left = if x > 0 { cover[y * columns + x - 1] } else { 0 };
            let up = if y > 0 {
                cover[(y - 1) * columns + x]
            } else {
                0
            };
            let corner = if x > 0 && y > 0 {
                cover[(y - 1) * columns + x - 1]
            } else {
                0
            };
            cover[y * columns + x] += left + up - corner;
        }
    }
    let mut out = Vec::new();
    for y in 0..rows - 1 {
        let mut x = 0;
        while x < columns - 1 {
            if cover[y * columns + x] <= 0 {
                x += 1;
                continue;
            }
            let start = x;
            while x < columns - 1 && cover[y * columns + x] > 0 {
                x += 1;
            }
            out.push([xs[start], ys[y], xs[x], ys[y + 1]]);
        }
    }
    out
}

/// `image` encoded as a PNG file.
fn encode_png(image: &CGImage) -> Result<Vec<u8>, ImageError> {
    encode(image, "public.png", None)
}

/// `image` encoded as one file of type `uti` (a uniform type identifier),
/// at `quality` (0 to 1) for a lossy type.
fn encode(image: &CGImage, uti: &'static str, quality: Option<f64>) -> Result<Vec<u8>, ImageError> {
    let data = CFMutableData::new(None, 0).ok_or(ImageError::Encode)?;
    // SAFETY: `data` is a live `CFMutableData` that the destination
    // appends to; one image, `options` `None`.
    let destination =
        unsafe { CGImageDestination::with_data(&data, &CFString::from_static_str(uti), 1, None) }
            .ok_or(ImageError::Encode)?;
    let properties: Option<CFRetained<CFDictionary<CFString, CFNumber>>> = quality.map(|q| {
        // SAFETY: the documented `ImageIO` key, a live `CFString`.
        let key = unsafe { kCGImageDestinationLossyCompressionQuality };
        CFDictionary::from_slices(&[key], &[&*CFNumber::new_f64(q)])
    });
    // SAFETY: `image` is live; `properties` is `None` or a dictionary of the
    // documented key and value type (generics erased to what the function
    // takes).
    unsafe { destination.add_image(image, properties.as_deref().map(CFDictionary::as_opaque)) };
    // SAFETY: the destination has its one image and is finalised once.
    if !unsafe { destination.finalize() } {
        return Err(ImageError::Encode);
    }
    Ok(data.to_vec())
}

#[cfg(test)]
mod decode_tests {
    use super::*;

    #[test]
    fn a_page_is_decoded_in_software_whatever_its_orientation() {
        let hardware = CFString::from_static_str(USE_HARDWARE_ACCELERATION);
        for up in [true, false] {
            let options = decode_options(up);
            // SAFETY: the documented `ImageIO` constants, live `CFString`s.
            let cache = unsafe {
                if up {
                    kCGImageSourceShouldCacheImmediately
                } else {
                    kCGImageSourceShouldCache
                }
            };
            assert_eq!(options.len(), 2);
            assert_eq!(options.get(&hardware).map(|v| v.as_bool()), Some(false));
            assert_eq!(options.get(cache).map(|v| v.as_bool()), Some(up));
        }
    }

    /// A page decodes to the software decoder's pixels. Where `ImageIO`'s
    /// hardware decoder can be reached (a test run outside a sandbox), it
    /// gives other pixels for this JPEG, and the test fails if the page
    /// were decoded with it; in a sandbox both are the software decoder.
    #[test]
    fn a_jpeg_decodes_to_the_software_decoders_pixels() {
        // A Letter page at 300 dpi: `ImageIO` picks its decoder by the
        // image as well as by the options.
        let (width, height) = (2550_u32, 3300_u32);
        let mut seed = 1_u32;
        let mut pixels = Vec::new();
        for y in 0..height {
            for x in 0..width {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let noise = u8::try_from((seed >> 16) & 31).unwrap();
                let ink = if (x / 7 + y / 11) % 5 == 0 { 120 } else { 0 };
                let v = 200_u8.saturating_sub(noise).saturating_sub(ink);
                pixels.extend_from_slice(&[v, v.saturating_add(10), v, u8::MAX]);
            }
        }
        let jpeg = jpeg_of_pixels(&pixels, width, height, 4, 0.5).unwrap();
        objc2::rc::autoreleasepool(|_| {
            // SAFETY: `options` is `None`; a live `CFData` made here.
            let source =
                unsafe { CGImageSource::with_data(&CFData::from_bytes(&jpeg), None) }.unwrap();
            let hardware = CFString::from_static_str("kCGImageSourceUseHardwareAcceleration");
            // SAFETY: the documented `ImageIO` constant, a live `CFString`.
            let cache = unsafe { kCGImageSourceShouldCacheImmediately };
            let options: CFRetained<CFDictionary<CFString, CFBoolean>> = CFDictionary::from_slices(
                &[cache, &hardware],
                &[CFBoolean::new(true), CFBoolean::new(false)],
            );
            // SAFETY: index 0 of a live source; `options` maps documented
            // key types to booleans.
            let image = unsafe { source.image_at_index(0, Some(options.as_opaque())) }.unwrap();
            let software = DecodedImage {
                image,
                width,
                height,
            }
            .rgba()
            .unwrap();
            let decoded = DecodedImage::decode(&jpeg).unwrap().rgba().unwrap();
            assert!(decoded == software, "the page was not decoded in software");
        });
    }
}

#[cfg(test)]
mod disjoint_union_tests {
    use super::disjoint_union;

    /// The cells `rects` cover, each once, in a `side` x `side` grid.
    fn cover(rects: &[[u64; 4]], side: u64) -> Vec<u32> {
        let mut cells = vec![0; usize::try_from(side * side).unwrap()];
        for r in rects {
            for y in r[1]..r[3] {
                for x in r[0]..r[2] {
                    cells[usize::try_from(y * side + x).unwrap()] += 1;
                }
            }
        }
        cells
    }

    #[test]
    fn the_union_covers_every_cell_of_the_rectangles_exactly_once() {
        let cases: [&[[u64; 4]]; 5] = [
            &[],
            &[[2, 2, 10, 10]],
            &[[2, 2, 10, 10], [4, 4, 12, 12]],
            &[[0, 0, 5, 5], [0, 0, 5, 5], [5, 0, 9, 5], [1, 1, 3, 12]],
            &[[3, 3, 3, 9], [1, 1, 15, 2], [7, 0, 8, 16], [2, 6, 14, 7]],
        ];
        for rects in cases {
            let union = disjoint_union(rects);
            let want: Vec<u32> = cover(rects, 16).iter().map(|&n| n.min(1)).collect();
            assert_eq!(cover(&union, 16), want, "{rects:?}");
            assert!(
                union.iter().all(|r| r[0] < r[2] && r[1] < r[3]),
                "{union:?}"
            );
        }
    }
}
