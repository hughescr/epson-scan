//! PDF page rendering and image encoding through `CoreGraphics` and `ImageIO`
//! (the `objc2` crates; macOS only).
//!
//! [`Pdf::open`] opens a file read-only by URL (`CGPDFDocumentCreateWithURL`;
//! the file is not copied into memory), [`Pdf::render`] draws one page into an
//! 8-bit bitmap at a chosen scale, upright (the page's `/Rotate` applied) and
//! cut to its crop box, on a white background. [`Raster::jpeg`] and
//! [`Raster::png`] encode a raster with `ImageIO`.
//!
//! This is the only file of the crate that calls `unsafe` functions; each call
//! has a `// SAFETY:` comment. A [`Pdf`] holds a `CoreGraphics` document and is
//! used on the thread that opened it.

#![allow(unsafe_code)]

use std::path::Path;

use objc2_core_foundation::{
    CFData, CFDictionary, CFMutableData, CFNumber, CFRetained, CFString, CFURL, CGAffineTransform, CGPoint, CGRect, CGSize,
};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGBitmapContextCreateImage, CGColorSpace, CGColorSpaceModel, CGContext, CGImage, CGImageAlphaInfo,
    CGInterpolationQuality, CGPDFBox, CGPDFDocument, CGPDFPage,
};
use objc2_image_io::{CGImageDestination, CGImageSource, kCGImageDestinationLossyCompressionQuality};

/// Longest side of a rendered page, in pixels: a poster-sized page is drawn smaller rather than
/// allocating gigabytes.
pub const MAX_SIDE: u32 = 12_000;

/// An 8-bit raster, rows top to bottom: one byte a pixel (gray) or four (red, green, blue, unused).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Raster {
    pub width: u32,
    pub height: u32,
    pub gray: bool,
    pub pixels: Vec<u8>,
}

impl Raster {
    pub fn channels(&self) -> usize {
        if self.gray { 1 } else { 4 }
    }

    /// Luminance of every pixel, 0 black to 255 white.
    pub fn luma(&self) -> Vec<u8> {
        if self.gray {
            return self.pixels.clone();
        }
        let (px, _) = self.pixels.as_chunks::<4>();
        px.iter().map(|p| ((u32::from(p[0]) * 299 + u32::from(p[1]) * 587 + u32::from(p[2]) * 114) / 1000) as u8).collect()
    }

    fn image(&mut self) -> Option<CFRetained<CGImage>> {
        let columns = self.width as usize;
        let rows = self.height as usize;
        if columns == 0 || rows == 0 || self.pixels.len() != columns * rows * self.channels() {
            return None;
        }
        let ch = self.channels();
        let (space, info) = if self.gray {
            (CGColorSpace::new_device_gray()?, CGImageAlphaInfo::None.0)
        } else {
            (CGColorSpace::new_device_rgb()?, CGImageAlphaInfo::NoneSkipLast.0)
        };
        // SAFETY: `pixels` holds `columns * rows * ch` bytes (checked above), 8 bits a component and
        // `columns * ch` bytes a row, as passed; the buffer belongs to `self`, which outlives the
        // context (dropped at the end of this function; the image made from it is a copy); the bitmap
        // info is `None` for DeviceGray and `NoneSkipLast` for DeviceRGB, both supported at 8 bits.
        let context = unsafe {
            CGBitmapContextCreate(self.pixels.as_mut_ptr().cast(), columns, rows, 8, columns * ch, Some(&space), info)
        }?;
        CGBitmapContextCreateImage(Some(&context))
    }

    /// The raster as a JPEG file at `quality` (0 to 1).
    pub fn jpeg(&mut self, quality: f64) -> Option<Vec<u8>> {
        let image = self.image()?;
        // SAFETY: the key is the documented ImageIO constant, a live `CFString`.
        let key: &CFString = unsafe { kCGImageDestinationLossyCompressionQuality };
        let value = CFNumber::new_cgfloat(quality.clamp(0.0, 1.0));
        let props: CFRetained<CFDictionary<CFString, CFNumber>> = CFDictionary::from_slices(&[key], &[&*value]);
        encode(&image, "public.jpeg", Some(props.as_opaque()))
    }

    /// The raster as a PNG file (lossless).
    pub fn png(&mut self) -> Option<Vec<u8>> {
        let image = self.image()?;
        encode(&image, "public.png", None)
    }
}

fn encode(image: &CGImage, uti: &'static str, props: Option<&CFDictionary>) -> Option<Vec<u8>> {
    let data = CFMutableData::new(None, 0)?;
    // SAFETY: `data` is a live `CFMutableData` the destination appends to; one image; options `None`.
    let dest = unsafe { CGImageDestination::with_data(&data, &CFString::from_static_str(uti), 1, None) }?;
    // SAFETY: `image` is live; `props` is `None` or a dictionary of documented destination keys.
    unsafe { dest.add_image(image, props) };
    // SAFETY: the destination holds its one image and is finalised once.
    if !unsafe { dest.finalize() } {
        return None;
    }
    Some(data.to_vec())
}

/// Decode the first image in `bytes` (JPEG, JPEG 2000, TIFF, PNG) at its own pixel size, without
/// colour conversion: the pixels are drawn into a bitmap of the image's own colour space, so the
/// values are the decoder's. Gray (one component) or RGB images only; `None` for anything else
/// (CMYK, Lab, indexed) or when `ImageIO` cannot decode the bytes.
pub fn decode_native(bytes: &[u8]) -> Option<Raster> {
    if bytes.is_empty() {
        return None;
    }
    // SAFETY: `options` is `None`; the data is a live `CFData` the source retains as needed.
    let source = unsafe { CGImageSource::with_data(&CFData::from_bytes(bytes), None) }?;
    // SAFETY: index 0 of a live source; `options` is `None`.
    let image = unsafe { source.image_at_index(0, None) }?;
    let width = CGImage::width(Some(&image));
    let height = CGImage::height(Some(&image));
    if width == 0 || height == 0 || width > 100_000 || height > 100_000 {
        return None;
    }
    let space = CGImage::color_space(Some(&image))?;
    let model = CGColorSpace::model(Some(&space));
    let gray = if model == CGColorSpaceModel::Monochrome {
        true
    } else if model == CGColorSpaceModel::RGB {
        false
    } else {
        return None;
    };
    let ch = if gray { 1 } else { 4 };
    let info = if gray { CGImageAlphaInfo::None.0 } else { CGImageAlphaInfo::NoneSkipLast.0 };
    let mut pixels = vec![u8::MAX; width * height * ch];
    {
        // SAFETY: `pixels` holds `width * height * ch` bytes, 8 bits a component and `width * ch`
        // bytes a row, as passed; the context is the only user of the buffer and is dropped at the end
        // of this block; the colour space is the image's own, gray or RGB, with a bitmap info those
        // support at 8 bits.
        let ctx = unsafe { CGBitmapContextCreate(pixels.as_mut_ptr().cast(), width, height, 8, width * ch, Some(&space), info) }?;
        CGContext::set_interpolation_quality(Some(&ctx), CGInterpolationQuality::None);
        let target = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(width as f64, height as f64));
        CGContext::draw_image(Some(&ctx), target, Some(&image));
    }
    Some(Raster { width: width as u32, height: height as u32, gray, pixels })
}

/// An open PDF.
pub struct Pdf {
    doc: CFRetained<CGPDFDocument>,
}

/// A page's crop box size in points once its rotation is applied, and the rotation (0, 90, 180, 270).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PageGeom {
    pub w_pt: f64,
    pub h_pt: f64,
    pub rotate: i32,
}

impl Pdf {
    /// Open `path` read-only. `None` when it is not a PDF `CoreGraphics` can read or needs a password.
    pub fn open(path: &Path) -> Option<Pdf> {
        let url = CFURL::from_file_path(path)?;
        let doc = CGPDFDocument::with_url(Some(&url))?;
        if CGPDFDocument::is_encrypted(Some(&doc)) && !CGPDFDocument::is_unlocked(Some(&doc)) {
            return None;
        }
        Some(Pdf { doc })
    }

    pub fn page_count(&self) -> usize {
        CGPDFDocument::number_of_pages(Some(&self.doc))
    }

    fn page(&self, n: usize) -> Option<(CFRetained<CGPDFPage>, CGRect, i32)> {
        if n == 0 || n > self.page_count() {
            return None;
        }
        let page = CGPDFDocument::page(Some(&self.doc), n)?;
        let rect = CGPDFPage::box_rect(Some(&page), CGPDFBox::CropBox);
        let rotate = CGPDFPage::rotation_angle(Some(&page)).rem_euclid(360) / 90 * 90;
        if !(rect.size.width > 0.0 && rect.size.height > 0.0) {
            return None;
        }
        Some((page, rect, rotate))
    }

    /// Page `n` (from 1): upright size in points and rotation.
    pub fn geom(&self, n: usize) -> Option<PageGeom> {
        let (_, rect, rotate) = self.page(n)?;
        let (w, h) = (rect.size.width, rect.size.height);
        let (w_pt, h_pt) = if rotate % 180 == 90 { (h, w) } else { (w, h) };
        Some(PageGeom { w_pt, h_pt, rotate })
    }

    /// Draw page `n` (from 1) upright at `px_per_pt` pixels per point (150 dpi is 150/72), gray or
    /// colour. The longest side is capped at [`MAX_SIDE`].
    pub fn render(&self, n: usize, px_per_pt: f64, gray: bool) -> Option<Raster> {
        let (page, rect, rotate) = self.page(n)?;
        let (w, h) = (rect.size.width, rect.size.height);
        let (ow, oh) = if rotate % 180 == 90 { (h, w) } else { (w, h) };
        let mut scale = px_per_pt.max(1e-3);
        let longest = ow.max(oh) * scale;
        if longest > f64::from(MAX_SIDE) {
            scale *= f64::from(MAX_SIDE) / longest;
        }
        let pw = ((ow * scale).round() as u32).max(1);
        let ph = ((oh * scale).round() as u32).max(1);
        let ch = if gray { 1 } else { 4 };
        let mut pixels = vec![u8::MAX; pw as usize * ph as usize * ch];
        let (space, info) = if gray {
            (CGColorSpace::new_device_gray()?, CGImageAlphaInfo::None.0)
        } else {
            (CGColorSpace::new_device_rgb()?, CGImageAlphaInfo::NoneSkipLast.0)
        };
        {
            // SAFETY: `pixels` holds `pw * ph * ch` bytes, 8 bits a component and `pw * ch` bytes a
            // row, as passed; the context is the only user of the buffer and is dropped at the end of
            // this block, before `pixels` is moved; the bitmap info suits the colour space at 8 bits.
            let ctx = unsafe {
                CGBitmapContextCreate(
                    pixels.as_mut_ptr().cast(),
                    pw as usize,
                    ph as usize,
                    8,
                    pw as usize * ch,
                    Some(&space),
                    info,
                )
            }?;
            let c = Some(&*ctx);
            CGContext::set_interpolation_quality(c, CGInterpolationQuality::High);
            CGContext::scale_ctm(c, f64::from(pw) / ow, f64::from(ph) / oh);
            // Page space (after moving the crop box to the origin) to upright display space.
            let t = match rotate {
                90 => CGAffineTransform { a: 0.0, b: -1.0, c: 1.0, d: 0.0, tx: 0.0, ty: w },
                180 => CGAffineTransform { a: -1.0, b: 0.0, c: 0.0, d: -1.0, tx: w, ty: h },
                270 => CGAffineTransform { a: 0.0, b: 1.0, c: -1.0, d: 0.0, tx: h, ty: 0.0 },
                _ => CGAffineTransform { a: 1.0, b: 0.0, c: 0.0, d: 1.0, tx: 0.0, ty: 0.0 },
            };
            CGContext::concat_ctm(c, t);
            CGContext::translate_ctm(c, -rect.origin.x, -rect.origin.y);
            CGContext::clip_to_rect(c, rect);
            CGContext::draw_pdf_page(c, Some(&page));
        }
        Some(Raster { width: pw, height: ph, gray, pixels })
    }
}
