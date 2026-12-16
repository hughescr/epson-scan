//! The one call into Apple's Accelerate framework (vImage, `Geometry.h`):
//! `vImageAffineWarpD_ARGB8888`, which resamples a four-byte-a-pixel image
//! through an affine map in one step with vImage's high-quality (Lanczos)
//! kernel, on the CPU with SIMD and several threads. No maintained binding
//! of vImage is in the dependency tree, and one function does not justify
//! one; the framework is linked here.
//!
//! This file is the only place in [`crate::geometry`] that calls an
//! `unsafe` function; the call has a `// SAFETY:` comment. The rest of the
//! module uses the safe [`affine_warp`].

#![allow(unsafe_code)]

use std::ffi::c_void;

use super::Affine;

/// `vImage_Buffer`: a pointer to the top-left pixel, the height and width
/// in pixels, and the bytes a row.
#[repr(C)]
struct Buffer {
    data: *mut c_void,
    height: usize,
    width: usize,
    row_bytes: usize,
}

/// `vImage_AffineTransform_Double`.
#[repr(C)]
struct AffineDouble {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    tx: f64,
    ty: f64,
}

/// `kvImageBackgroundColorFill`: pixels that map from outside the source
/// get the background colour.
const BACKGROUND_COLOR_FILL: u32 = 4;

/// `kvImageHighQualityResampling`: vImage's better (Lanczos 5) kernel.
const HIGH_QUALITY_RESAMPLING: u32 = 32;

/// `kvImageInvalidParameter`.
const INVALID_PARAMETER: isize = -21773;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vImageAffineWarpD_ARGB8888(
        src: *const Buffer,
        dest: *const Buffer,
        temp_buffer: *mut c_void,
        transform: *const AffineDouble,
        back_color: *const u8,
        flags: u32,
    ) -> isize;
}

/// Resample `source` (its pixels, four bytes each, rows with no padding,
/// top row first, then its width and height) through `map` into `target`
/// (likewise), with high-quality resampling; target pixels that map from
/// outside the source get `background` (in the buffers' own byte order).
/// `map` is from source to target in vImage's own convention: origin at
/// the bottom-left corner of each image, y up, `x' = a x + c y + tx`,
/// `y' = b x + d y + ty`, pixel centres at half a pixel.
///
/// # Errors
/// The `vImage_Error` (negative) if vImage fails, or -21773
/// (`kvImageInvalidParameter`) if a size does not match its buffer.
pub(super) fn affine_warp(
    (source, width, height): (&[u8], usize, usize),
    (target, target_width, target_height): (&mut [u8], usize, usize),
    map: Affine,
    background: [u8; 4],
) -> Result<(), isize> {
    let fits = |len: usize, w: usize, h: usize| {
        w > 0 && h > 0 && w.checked_mul(h).and_then(|n| n.checked_mul(4)) == Some(len)
    };
    if !fits(source.len(), width, height) || !fits(target.len(), target_width, target_height) {
        return Err(INVALID_PARAMETER);
    }
    let src = Buffer {
        data: source.as_ptr().cast_mut().cast(),
        height,
        width,
        row_bytes: width * 4,
    };
    let dest = Buffer {
        data: target.as_mut_ptr().cast(),
        height: target_height,
        width: target_width,
        row_bytes: target_width * 4,
    };
    let transform = AffineDouble {
        a: map.a,
        b: map.b,
        c: map.c,
        d: map.d,
        tx: map.tx,
        ty: map.ty,
    };
    // SAFETY: both buffers describe live, distinct allocations of exactly
    // `width * height * 4` and `target_width * target_height * 4` bytes
    // (checked above) with no row padding, borrowed for the whole call;
    // vImage only reads the source (the declaration's `const
    // vImage_Buffer *`), so the pointer made mutable for the struct is not
    // written through; the target is borrowed mutably, so nothing else
    // reads or writes it during the call; a null temporary buffer makes
    // vImage allocate its own; the transform and the four-byte background
    // live on this stack frame for the call; the flags are documented
    // values for this function.
    let status = unsafe {
        vImageAffineWarpD_ARGB8888(
            &raw const src,
            &raw const dest,
            std::ptr::null_mut(),
            &raw const transform,
            background.as_ptr(),
            BACKGROUND_COLOR_FILL | HIGH_QUALITY_RESAMPLING,
        )
    };
    if status == 0 { Ok(()) } else { Err(status) }
}
