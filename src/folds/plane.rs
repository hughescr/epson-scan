//! A face turned so that the folds sought run along its rows, and the
//! per-section brightness profiles measured on it.

use super::Axis;
use crate::imageio::GrayImage;

/// A grey picture, 255 white, turned so that the folds of one [`Axis`] run
/// along its rows: `y` is the distance across a fold (its normal), `x` the
/// distance along it. The back of a sheet is mirrored left to right first,
/// so that a point of the sheet has the same coordinates on both faces.
#[derive(Clone, Debug)]
pub(crate) struct Plane {
    /// Columns (along a fold).
    pub w: usize,
    /// Rows (across a fold).
    pub h: usize,
    /// `w * h` levels, row by row.
    pub px: Vec<u8>,
}

impl Plane {
    /// `image` turned for `axis`, mirrored left to right first if `mirror`.
    pub fn oriented(image: &GrayImage, axis: Axis, mirror: bool) -> Self {
        let (w, h) = (image.width() as usize, image.height() as usize);
        let src = image.pixels();
        let mut flat = Vec::with_capacity(w * h);
        if mirror {
            for row in src.chunks_exact(w) {
                flat.extend(row.iter().rev());
            }
        } else {
            flat.extend_from_slice(src);
        }
        match axis {
            Axis::Across => Self { w, h, px: flat },
            Axis::Along => Self {
                w: h,
                h: w,
                px: transpose(&flat, w, h),
            },
        }
    }

    /// Row `y`.
    pub fn row(&self, y: usize) -> &[u8] {
        &self.px[y * self.w..(y + 1) * self.w]
    }
}

/// The transpose of a `w` x `h` buffer (`h` x `w`), in cache-sized tiles.
fn transpose(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    const TILE: usize = 32;
    let mut out = vec![0_u8; w * h];
    for y0 in (0..h).step_by(TILE) {
        for x0 in (0..w).step_by(TILE) {
            for y in y0..(y0 + TILE).min(h) {
                let row = &src[y * w..(y + 1) * w];
                for x in x0..(x0 + TILE).min(w) {
                    out[x * h + y] = row[x];
                }
            }
        }
    }
    out
}

/// Where a plane pixel `(x, y)` lies in the face's own image of `width` x
/// `height` pixels (the unturned, unmirrored picture), as a pixel index.
pub(crate) fn raw_index(axis: Axis, mirror: bool, (x, y): (usize, usize), width: usize) -> usize {
    // Undo the turn, then the mirror.
    let (cx, cy) = match axis {
        Axis::Across => (x, y),
        Axis::Along => (y, x),
    };
    let cx = if mirror { width - 1 - cx } else { cx };
    cy * width + cx
}

/// Brightness profiles of a plane in `sections` equal column ranges: for each
/// section and row, an upper quantile of the row's levels in the section.
/// Paper is the commonest thing on a row, so the quantile follows the
/// paper's lighting and ignores text, thin rules and crease specks.
#[derive(Clone, Debug)]
pub(crate) struct Profiles {
    /// Column ranges `start..end` of the sections.
    pub bounds: Vec<(usize, usize)>,
    /// Rows.
    pub h: usize,
    /// `bounds.len() * h` levels, section by section.
    pub level: Vec<u8>,
}

/// Every other column of a section is enough for its row quantile.
const PROFILE_STRIDE: usize = 2;

/// The quantile of a row segment the profiles take (0.75: three quarters of
/// the segment are at or under it).
pub(crate) const PROFILE_QUANTILE: f64 = 0.9;

impl Profiles {
    /// Profiles of `plane` over the column ranges `bounds`.
    pub fn measure(plane: &Plane, bounds: &[(usize, usize)]) -> Self {
        let h = plane.h;
        let mut level = vec![0_u8; bounds.len() * h];
        let mut buf: Vec<u8> =
            Vec::with_capacity(bounds.iter().map(|b| b.1 - b.0).max().unwrap_or(0));
        for y in 0..h {
            let row = plane.row(y);
            for (s, &(a, b)) in bounds.iter().enumerate() {
                buf.clear();
                buf.extend(row[a..b].iter().step_by(PROFILE_STRIDE));
                level[s * h + y] = quantile(&mut buf, PROFILE_QUANTILE);
            }
        }
        Self {
            bounds: bounds.to_vec(),
            h,
            level,
        }
    }

    /// The profile of section `s`.
    pub fn section(&self, s: usize) -> &[u8] {
        &self.level[s * self.h..(s + 1) * self.h]
    }

    /// The centre column of section `s`.
    pub fn centre(&self, s: usize) -> f64 {
        let (a, b) = self.bounds[s];
        // Exact: column counts far below 2^52.
        #[allow(clippy::cast_precision_loss)]
        let c = (a + b) as f64 / 2.0;
        c
    }
}

/// The `q` quantile of `values` (reordered in place); 0 for none.
pub(crate) fn quantile(values: &mut [u8], q: f64) -> u8 {
    if values.is_empty() {
        return 0;
    }
    // A rank inside the slice: `q` is in 0..=1.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let k = ((values.len() - 1) as f64 * q).round() as usize;
    let k = k.min(values.len() - 1);
    *values.select_nth_unstable(k).1
}

/// The median (rank `window / 2` of the sorted window) of every run of
/// `window` consecutive values: entry `i` is the median of
/// `values[i..i + window]`. A histogram slides along, so the cost does not
/// grow with the window.
pub(crate) fn sliding_median(values: &[u8], window: usize) -> Vec<u8> {
    if window == 0 || values.len() < window {
        return Vec::new();
    }
    let mut hist = [0_u32; 256];
    let mut med = 0_usize;
    let mut under = 0_u32;
    // Window sizes far below u32::MAX.
    #[allow(clippy::cast_possible_truncation)]
    let rank = (window / 2) as u32;
    let mut out = Vec::with_capacity(values.len() - window + 1);
    for (i, &v) in values.iter().enumerate() {
        let v = usize::from(v);
        hist[v] += 1;
        if v < med {
            under += 1;
        }
        if i >= window {
            let old = usize::from(values[i - window]);
            hist[old] -= 1;
            if old < med {
                under -= 1;
            }
        }
        if i + 1 >= window {
            while under > rank {
                med -= 1;
                under -= hist[med];
            }
            while under + hist[med] <= rank {
                under += hist[med];
                med += 1;
            }
            // A level index under 256.
            #[allow(clippy::cast_possible_truncation)]
            out.push(med as u8);
        }
    }
    out
}

/// The median of `values` (reordered in place); `NaN` for none.
pub(crate) fn median_f32(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return f32::NAN;
    }
    let k = values.len() / 2;
    *values.select_nth_unstable_by(k, f32::total_cmp).1
}
