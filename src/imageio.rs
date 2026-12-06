//! Decode a page image once and cut lossless crops from it (`ImageIO` and
//! `CoreGraphics` through the `objc2` crates; macOS only).
//!
//! [`DecodedImage::decode`] decodes the scanner's JPEG to pixels one time, at
//! full resolution (`kCGImageSourceShouldCacheImmediately`, so the decode
//! happens there and not inside the first crop). [`DecodedImage::crop_png`]
//! then cuts any rectangle out of those pixels (`CGImageCreateWithImageInRect`
//! shares the decoded pixels; no copy of the page) and encodes it as PNG,
//! which is lossless: a reader sees the scan's own pixels, not a second round
//! of JPEG coding. One decode serves every crop of the page, so a caller that
//! needs many crops decodes once and loops.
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

use objc2_core_foundation::{
    CFBoolean, CFData, CFDictionary, CFMutableData, CFRetained, CFString, CGPoint, CGRect, CGSize,
    kCFBooleanTrue,
};
use objc2_core_graphics::CGImage;
use objc2_image_io::{CGImageDestination, CGImageSource, kCGImageSourceShouldCacheImmediately};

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
}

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
        }
    }
}

impl std::error::Error for ImageError {}

/// One decoded page image.
pub struct DecodedImage {
    image: CFRetained<CGImage>,
    width: u32,
    height: u32,
}

impl DecodedImage {
    /// Decode the first image in `bytes` (JPEG, PNG, ...) completely.
    ///
    /// # Errors
    /// [`ImageError::Empty`] for no bytes, [`ImageError::Undecodable`] if
    /// `ImageIO` cannot open or decode them or the image has no pixels.
    pub fn decode(bytes: &[u8]) -> Result<Self, ImageError> {
        if bytes.is_empty() {
            return Err(ImageError::Empty);
        }
        // SAFETY: `options` is `None`; the data ref is a live `CFData` we just
        // made, and the source retains what it needs from it.
        let source = unsafe { CGImageSource::with_data(&CFData::from_bytes(bytes), None) }
            .ok_or(ImageError::Undecodable)?;
        // SAFETY: the key is the documented `ImageIO` constant, a live
        // `CFString`; the value a live `CFBoolean`.
        let (key, value) = unsafe { (kCGImageSourceShouldCacheImmediately, kCFBooleanTrue) };
        let value: &CFBoolean = value.ok_or(ImageError::Undecodable)?;
        let options: CFRetained<CFDictionary<CFString, CFBoolean>> =
            CFDictionary::from_slices(&[key], &[value]);
        // SAFETY: index 0 of a live source; `options` is a dictionary of the
        // documented key and value types (generics erased to what the
        // function takes).
        let image = unsafe { source.image_at_index(0, Some(options.as_opaque())) }
            .ok_or(ImageError::Undecodable)?;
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

    /// The pixels of `rect` as a PNG file.
    ///
    /// # Errors
    /// [`ImageError::BadRect`] if the rectangle has no area or is not wholly
    /// inside the image, [`ImageError::Encode`] if `CoreGraphics` fails.
    pub fn crop_png(&self, rect: PixelRect) -> Result<Vec<u8>, ImageError> {
        let inside = rect.width > 0
            && rect.height > 0
            && u64::from(rect.x) + u64::from(rect.width) <= u64::from(self.width)
            && u64::from(rect.y) + u64::from(rect.height) <= u64::from(self.height);
        if !inside {
            return Err(ImageError::BadRect(rect));
        }
        let area = CGRect::new(
            CGPoint::new(f64::from(rect.x), f64::from(rect.y)),
            CGSize::new(f64::from(rect.width), f64::from(rect.height)),
        );
        let crop =
            CGImage::with_image_in_rect(Some(&self.image), area).ok_or(ImageError::Encode)?;
        let data = CFMutableData::new(None, 0).ok_or(ImageError::Encode)?;
        // SAFETY: `data` is a live `CFMutableData` that the destination
        // appends to; one image, `options` `None`.
        let destination = unsafe {
            CGImageDestination::with_data(&data, &CFString::from_static_str("public.png"), 1, None)
        }
        .ok_or(ImageError::Encode)?;
        // SAFETY: `crop` is live; `properties` is `None`.
        unsafe { destination.add_image(&crop, None) };
        // SAFETY: the destination has its one image and is finalised once.
        if !unsafe { destination.finalize() } {
            return Err(ImageError::Encode);
        }
        Ok(data.to_vec())
    }
}
