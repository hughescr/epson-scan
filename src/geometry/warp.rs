//! Make a face's page from its whole frame in one resampling step or none:
//! a map that is a whole-pixel shift is an exact copy of rows; any other is
//! one affine warp in vImage (Accelerate) with high-quality resampling.
//! Page pixels whose centres map outside the frame (never scanned: the
//! corners a rotation exposes, a page larger than the frame) are set to the
//! paper's colour exactly after the warp (vImage's own background blends
//! into the resampling kernel near the frame's border), so the mask
//! ([`super::FaceMask::span`]) and the picture agree pixel for pixel.
//! Nothing else is painted: padding rows, backing and print are resampled
//! as they are.

// Coordinates and colour channels have the formulas' short names.
#![allow(clippy::many_single_char_names)]

use super::contain::span;
use super::vimage;
use super::{Affine, Face, GeometryError, MAX_OUTPUT_SIDE, SheetPlan, fingerprint};
use crate::imageio::RgbaImage;

/// The page of `face` from `image`, the whole frame the sheet was planned
/// with (four bytes a pixel, as [`crate::imageio::DecodedImage::rgba`]
/// gives). Never-scanned pixels get the face's paper colour
/// ([`super::FacePlan::paper_rgb`]).
///
///
/// Everything is checked before the page is allocated.
///
/// # Errors
/// [`GeometryError::NoSuchFace`] for the back of a sheet planned without
/// one, [`GeometryError::FrameMismatch`] if `image` is not the frame the
/// face was planned from (its size or its fingerprint differ),
/// [`GeometryError::BadOutput`] if the page is empty or a side is over
/// [`MAX_OUTPUT_SIDE`], [`GeometryError::BadMap`] if the map is not finite
/// and invertible, [`GeometryError::Warp`] if vImage fails.
pub fn render(image: &RgbaImage, plan: &SheetPlan, face: Face) -> Result<RgbaImage, GeometryError> {
    render_frame(image, plan, face, true)
}

/// Proof, taken before a frame is changed in place, that it was the frame
/// its face was planned from ([`planned_frame`]); [`render_edited`] takes
/// it instead of the frame's fingerprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedFrame {
    face: Face,
    frame: (u32, u32),
}

/// The proof that `image` is the frame `face` of `plan` was planned from
/// (its size and fingerprint, as [`render`] checks them), if it is.
#[must_use]
pub fn planned_frame(plan: &SheetPlan, face: Face, image: &RgbaImage) -> Option<PlannedFrame> {
    let fp = plan.face(face)?;
    ((image.width(), image.height()) == plan.frame && fingerprint(image) == fp.fingerprint)
        .then_some(PlannedFrame {
            face,
            frame: plan.frame,
        })
}

/// [`render`] of a frame whose pixels were changed in place after
/// `planned` was taken from it (the show-through removal lifts pixels of
/// the very frame the face was planned from): the same checks, except that
/// the proof stands for the fingerprint; the frame must still have its
/// size.
///
/// # Errors
/// As [`render`].
pub fn render_edited(
    image: &RgbaImage,
    plan: &SheetPlan,
    planned: PlannedFrame,
) -> Result<RgbaImage, GeometryError> {
    if (image.width(), image.height()) != planned.frame || planned.frame != plan.frame {
        return Err(GeometryError::FrameMismatch);
    }
    render_frame(image, plan, planned.face, false)
}

fn render_frame(
    image: &RgbaImage,
    plan: &SheetPlan,
    face: Face,
    check_fingerprint: bool,
) -> Result<RgbaImage, GeometryError> {
    let fp = plan.face(face).ok_or(GeometryError::NoSuchFace)?;
    let (width, height) = plan.size;
    let bad = GeometryError::BadOutput { width, height };
    if width == 0 || height == 0 || width.max(height) > MAX_OUTPUT_SIDE {
        return Err(bad);
    }
    let (fw, fh) = plan.frame;
    if (image.width(), image.height()) != (fw, fh)
        || fw.min(fh) == 0
        || fw.max(fh) > MAX_OUTPUT_SIDE
        || (check_fingerprint && fingerprint(image) != fp.fingerprint)
    {
        return Err(GeometryError::FrameMismatch);
    }
    if !fp.to_page.is_usable() {
        return Err(GeometryError::BadMap);
    }
    let (w, h) = (width as usize, height as usize);
    let len = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| bad.clone())?;
    let [r, g, b] = fp.paper_rgb;
    let colour = [r, g, b, u8::MAX];
    let to_source = fp.to_page.inverse();
    let mut out = vec![0_u8; len];
    if let Some(origin) = whole_pixel_origin(&to_source) {
        copy(image, origin, plan, &to_source, &mut out, colour);
    } else {
        let source = (
            image.pixels(),
            image.width() as usize,
            image.height() as usize,
        );
        vimage::affine_warp(
            source,
            (&mut out, w, h),
            vimage_map(&fp.to_page, image.height(), height),
            colour,
        )
        .map_err(GeometryError::Warp)?;
        // Never-scanned pixels are the fill, exactly.
        for (v, row) in (0..height).zip(out.chunks_exact_mut(w * 4)) {
            let (a, b) = span(&to_source, plan.frame, width, v);
            let (a, b) = (a as usize, b as usize);
            row[..a * 4].as_chunks_mut::<4>().0.fill(colour);
            row[b * 4..].as_chunks_mut::<4>().0.fill(colour);
        }
    }
    RgbaImage::new(width, height, out).ok_or(bad)
}

/// The frame pixel the page's top-left pixel copies, when the page-to-frame
/// map is a shift by whole pixels (an exact copy), else `None`.
fn whole_pixel_origin(to_source: &Affine) -> Option<(i64, i64)> {
    let unit = (to_source.a - 1.0).abs() < 1e-12
        && to_source.b.abs() < 1e-12
        && to_source.c.abs() < 1e-12
        && (to_source.d - 1.0).abs() < 1e-12;
    let whole_number = |v: f64| (v - v.round()).abs() < 1e-9 && v.abs() < 1e9;
    // Checked whole and in range just above.
    #[allow(clippy::cast_possible_truncation)]
    (unit && whole_number(to_source.tx) && whole_number(to_source.ty))
        .then(|| (to_source.tx.round() as i64, to_source.ty.round() as i64))
}

/// The exact copy: page pixel `(u, v)` is frame pixel `(ox + u, oy + v)`
/// where that is in the frame, else `colour`.
fn copy(
    image: &RgbaImage,
    (ox, oy): (i64, i64),
    plan: &SheetPlan,
    to_source: &Affine,
    out: &mut [u8],
    colour: [u8; 4],
) {
    let w = plan.size.0 as usize;
    let stride = image.width() as usize * 4;
    let pixels = image.pixels();
    for (v, row) in (0..plan.size.1).zip(out.chunks_exact_mut(w * 4)) {
        let (a, b) = span(to_source, plan.frame, plan.size.0, v);
        let (a, b) = (a as usize, b as usize);
        row[..a * 4].as_chunks_mut::<4>().0.fill(colour);
        row[b * 4..].as_chunks_mut::<4>().0.fill(colour);
        if a < b {
            // Inside the frame's rows and columns (the span says so).
            let (Ok(y), Ok(x)) = (
                usize::try_from(oy + i64::from(v)),
                usize::try_from(ox + i64::try_from(a).unwrap_or(i64::MAX)),
            ) else {
                continue;
            };
            let start = y * stride + x * 4;
            row[a * 4..b * 4].copy_from_slice(&pixels[start..start + (b - a) * 4]);
        }
    }
}

/// `to_page` (frame to page, y down) in vImage's convention: y up from the
/// bottom of the frame (`frame_h` rows) and of the page (`page_h` rows).
/// With frame `X = x`, `Y = H - y` and page `U = u`, `V = h - v`:
/// `U = a X - c Y + (c H + tx)`, `V = -b X + d Y + (h - d H - ty)`.
fn vimage_map(to_page: &Affine, frame_h: u32, page_h: u32) -> Affine {
    let (fh, ph) = (f64::from(frame_h), f64::from(page_h));
    let m = to_page;
    Affine {
        a: m.a,
        b: -m.b,
        c: -m.c,
        d: m.d,
        tx: m.c * fh + m.tx,
        ty: ph - m.d * fh - m.ty,
    }
}
