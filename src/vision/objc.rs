//! The only file in the Vision module that calls `unsafe` Objective-C and
//! `CoreFoundation` methods. Each wrapper is as small as possible and returns
//! plain Rust values, so the rest of the module is safe code.

#![allow(unsafe_code)]

use objc2::rc::Retained;
use objc2_core_foundation::CFData;
use objc2_core_graphics::CGImage;
use objc2_foundation::NSRange;
use objc2_image_io::CGImageSource;
use objc2_vision::{VNRecognizedText, VNRectangleObservation};

use super::geometry::{NormPoint, NormRect};
use crate::imageio::ImageHeader;
use crate::orient::Orientation;

/// Pixel size of the first image in `bytes` as shown, or `None` if `ImageIO`
/// cannot open it: Vision applies the file's orientation tag and gives its
/// boxes in the shown image, so a tag that exchanges the axes (5 to 8)
/// exchanges width and height here too. `CGImageSourceCreateImageAtIndex` is
/// lazy for JPEG, so this reads the header without decoding the pixels; PNG
/// decodes eagerly here (about 0.12 s for a full page).
pub(super) fn image_size(bytes: &[u8]) -> Option<(usize, usize)> {
    // SAFETY: `options` is `None`; the data ref is a live `CFData` we just made
    // (`CGImageSource` copies what it needs from it).
    let source = unsafe { CGImageSource::with_data(&CFData::from_bytes(bytes), None) }?;
    // SAFETY: index 0 and `options` `None`; `source` is live.
    let image = unsafe { source.image_at_index(0, None) }?;
    let (width, height) = (CGImage::width(Some(&image)), CGImage::height(Some(&image)));
    let swaps = ImageHeader::read(bytes)
        .ok()
        .and_then(|h| h.orientation)
        .and_then(Orientation::from_tag)
        .is_some_and(Orientation::swaps_axes);
    Some(if swaps {
        (height, width)
    } else {
        (width, height)
    })
}

/// The word `range` (UTF-16 code units, inside the string) of `text` as a
/// rectangle observation, or `None` if Vision gives no box for it.
pub(super) fn word_observation(
    text: &VNRecognizedText,
    utf16_start: usize,
    utf16_len: usize,
) -> Option<Retained<VNRectangleObservation>> {
    // SAFETY: documented fallible message on a live `VNRecognizedText`; the
    // range lies inside the string, and a failure comes back as `Err`.
    unsafe { text.boundingBoxForRange_error(NSRange::new(utf16_start, utf16_len)) }.ok()
}

/// Axis-aligned box and corner points of an observation, in Vision's
/// normalized bottom-left-origin space. Corners are in the order
/// `[topLeft, topRight, bottomRight, bottomLeft]` of the text itself.
pub(super) fn geometry(obs: &VNRectangleObservation) -> (NormRect, [NormPoint; 4]) {
    // SAFETY: plain property getters on a live observation.
    let (bounds, corners) = unsafe {
        (
            obs.boundingBox(),
            [
                obs.topLeft(),
                obs.topRight(),
                obs.bottomRight(),
                obs.bottomLeft(),
            ],
        )
    };
    (
        NormRect {
            x: bounds.origin.x,
            y: bounds.origin.y,
            width: bounds.size.width,
            height: bounds.size.height,
        },
        corners.map(|p| NormPoint { x: p.x, y: p.y }),
    )
}
