//! Blank-side detection on a downscaled grayscale copy of a page side.
//!
//! The rule is **paper-relative and conservative**: a side is a blank
//! *candidate* only if, ignoring a margin band at every edge (scanner
//! shadow), the paper is light and almost no pixel is clearly darker than the
//! paper. Whenever the evidence is not plain the side is kept. Whether a
//! candidate is really dropped is decided by the caller (`scand scan`
//! confirms candidates with Vision, see [`crate::scan`]). A side whose only
//! "text" is the other side of its sheet showing through is judged by
//! [`show_through`].
//!
//! # The rule
//!
//! 1. **Interior.** The pixels more than [`Params::margin`] (a fraction of the
//!    width and of the height, at each edge, rounded to whole pixels) from the
//!    edges. An image with no interior is kept, and so is one whose interior
//!    is under 8 pixels on a side (too little to judge).
//! 2. **Paper level.** The median gray level of the interior. Paper is the
//!    commonest thing on a page, so text, a stamp or a fold does not move it.
//! 3. **Not paper.** A paper level under [`Params::min_paper_level`] is kept:
//!    a dark page, a photograph or a solid colour is not blank paper.
//! 4. **Ink.** An interior pixel is *dark* when its level is under
//!    `paper level * `[`Params::dark_ratio`]. The *dark fraction* is the dark
//!    pixels over the interior pixels.
//! 5. **Verdict.** Blank candidate when the dark fraction is under
//!    [`Params::max_dark_fraction`] (and not when it is equal or over, and
//!    never with a threshold of 0).
//!
//! # Constants, and why
//!
//! They are chosen from the geometry of a legal-size page scanned at 300 dpi
//! and shown to the detector at [`THUMB_SIDE`] pixels on the longer side (a
//! third of the scan); they are **not yet tuned on real blank sides**, which
//! `DESIGN.md` lists as an open question. Every choice leans toward keeping.
//!
//! | Constant | Value | Reason |
//! |---|---|---|
//! | [`THUMB_SIDE`] | 1400 | 100 px per inch on a 14 in page: a 2 px pencil stroke at 300 dpi still darkens a third of a thumbnail pixel, a one-pixel dust speck is averaged away |
//! | [`MARGIN`] | 0.03 | 0.26 in on the 8.5 in side, 0.42 in on the 14 in side: more than the shadow the scanner leaves along a paper edge, less than any printed footer or page number |
//! | [`MIN_PAPER_LEVEL`] | 160 | white paper scans at 235 to 250, yellowed or recycled paper at 200 to 225, grey newsprint at about 190; anything darker than 160 is not treated as paper |
//! | [`DARK_RATIO`] | 0.80 | ink must be 20 % under the paper; show-through of the other side and paper texture are 5 to 10 % |
//! | [`MAX_DARK_FRACTION`] | 0.0001 | about 110 dark thumbnail pixels on a legal page: a handful of dust specks is under it, a line of text is thousands of pixels over it, a signature or a check mark is over it |
//!
//! Known limit: a full-page photograph or tint that is light and perfectly
//! flat looks like blank paper to a gray-only rule (so does coloured paper
//! with nothing on it). The Vision confirmation does not catch it either,
//! since a photograph has no words.

use crate::imageio::GrayImage;

pub mod show_through;

/// The longer side, in pixels, of the thumbnail the detector looks at.
pub const THUMB_SIDE: u32 = 1400;

/// Width of the ignored band at each edge, as a fraction of the width (left
/// and right) and of the height (top and bottom).
pub const MARGIN: f64 = 0.03;

/// Paper lighter than this (0 black, 255 white) can be blank.
pub const MIN_PAPER_LEVEL: u8 = 160;

/// A pixel is dark when under the paper level times this.
pub const DARK_RATIO: f64 = 0.80;

/// The default `--blank-threshold`: a side with a dark fraction under this is
/// a blank candidate.
pub const MAX_DARK_FRACTION: f64 = 0.0001;

/// The most `--blank-threshold` accepts: 5 % ink is a page.
pub const MAX_THRESHOLD: f64 = 0.05;

/// The tunable constants of the rule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    /// Ignored band at each edge, as a fraction of the dimension (0 to 0.25).
    pub margin: f64,
    /// Paper level under which a side is always kept.
    pub min_paper_level: u8,
    /// Dark means under paper level times this.
    pub dark_ratio: f64,
    /// Blank candidate when the dark fraction is under this; 0 never.
    pub max_dark_fraction: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            margin: MARGIN,
            min_paper_level: MIN_PAPER_LEVEL,
            dark_ratio: DARK_RATIO,
            max_dark_fraction: MAX_DARK_FRACTION,
        }
    }
}

/// Why a side is not a blank candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KeepReason {
    /// The image is too small to have an interior.
    NoInterior,
    /// The median level is under [`Params::min_paper_level`].
    NotPaper {
        /// The median level.
        level: u8,
    },
    /// Enough interior pixels are clearly darker than the paper.
    Ink {
        /// The median level.
        level: u8,
        /// Dark pixels over interior pixels.
        dark_fraction: f64,
    },
}

/// What the detector concludes about one side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Verdict {
    /// Almost no ink: a candidate for dropping.
    Blank {
        /// The median level.
        level: u8,
        /// Dark pixels over interior pixels.
        dark_fraction: f64,
    },
    /// Keep the side.
    Keep(KeepReason),
}

impl Verdict {
    /// Whether the side is a blank candidate.
    #[must_use]
    pub fn is_blank(&self) -> bool {
        matches!(self, Verdict::Blank { .. })
    }
}

/// Judge one side. See the module documentation for the rule.
#[must_use]
pub fn assess(image: &GrayImage, params: &Params) -> Verdict {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let margin_x = margin_pixels(image.width(), params.margin);
    let margin_y = margin_pixels(image.height(), params.margin);
    let (Some(inner_w), Some(inner_h)) = (
        width.checked_sub(2 * margin_x),
        height.checked_sub(2 * margin_y),
    ) else {
        return Verdict::Keep(KeepReason::NoInterior);
    };
    if inner_w < MIN_INTERIOR_SIDE || inner_h < MIN_INTERIOR_SIDE {
        return Verdict::Keep(KeepReason::NoInterior);
    }

    // One pass over the interior builds the histogram of its levels; the
    // median and the dark count both come from it.
    let mut histogram = [0_u64; 256];
    for row in image
        .pixels()
        .chunks_exact(width)
        .skip(margin_y)
        .take(inner_h)
    {
        for &level in &row[margin_x..margin_x + inner_w] {
            histogram[usize::from(level)] += 1;
        }
    }
    let total = (inner_w as u64) * (inner_h as u64);

    let mut seen = 0_u64;
    let level = (0..=u8::MAX)
        .zip(&histogram)
        .find_map(|(level, &count)| {
            seen += count;
            (seen * 2 >= total).then_some(level)
        })
        .unwrap_or(u8::MAX);
    if level < params.min_paper_level {
        return Verdict::Keep(KeepReason::NotPaper { level });
    }

    let dark_below = f64::from(level) * params.dark_ratio;
    let dark: u64 = (0..=u8::MAX)
        .zip(&histogram)
        .filter(|&(l, _)| f64::from(l) < dark_below)
        .map(|(_, &count)| count)
        .sum();
    #[allow(clippy::cast_precision_loss)] // counts far below 2^52
    let dark_fraction = dark as f64 / total as f64;
    if params.max_dark_fraction > 0.0 && dark_fraction < params.max_dark_fraction {
        Verdict::Blank {
            level,
            dark_fraction,
        }
    } else {
        Verdict::Keep(KeepReason::Ink {
            level,
            dark_fraction,
        })
    }
}

/// The least interior side, in pixels: a thumbnail smaller than this has too
/// little to judge and is kept.
const MIN_INTERIOR_SIDE: usize = 8;

/// The margin band, in pixels, along a side of `length` pixels: the fraction
/// rounded to whole pixels; a negative or `NaN` fraction is no band.
pub(crate) fn margin_pixels(length: u32, fraction: f64) -> usize {
    if fraction.is_nan() || fraction <= 0.0 {
        return 0;
    }
    let pixels = (f64::from(length) * fraction)
        .round()
        .min(f64::from(length));
    // Lossless: a non-negative whole number no larger than `length`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let pixels = pixels as u32;
    pixels as usize
}

#[cfg(test)]
mod tests;
