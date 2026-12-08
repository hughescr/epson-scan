//! Pixel work of the second pass on a page's grey levels: the crops Vision
//! reads again (padded, and enlarged twice with a Lanczos filter) and the
//! measures of the ink and ghost gates.

use super::detect::{Area, InkMask};

/// The smallest side of a crop: a smaller crop is padded with its paper to
/// this many pixels, centred, as the experiment did.
pub const MIN_CROP_SIDE: usize = 96;

/// A page's grey levels, rows from the top, 255 white.
#[derive(Clone, Copy, Debug)]
pub struct Gray<'a> {
    pub width: usize,
    pub height: usize,
    pub pixels: &'a [u8],
}

/// A rectangle of whole pixels, `[x0, x1) x [y0, y1)`, inside the page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

impl Cut {
    /// The whole pixels of `area` grown by `margin` on every side, clipped
    /// to a page of `width` x `height`: the left and top edges rounded
    /// down, the right and bottom up. `None` if an edge or the margin is not
    /// finite, or if less than 3 pixels remain either way. The edges are
    /// clipped to the page before they become integers, so no value
    /// overflows.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn around(area: &Area, margin: f64, width: usize, height: usize) -> Option<Self> {
        if !margin.is_finite() {
            return None;
        }
        let grown = Area {
            x0: area.x0 - margin,
            y0: area.y0 - margin,
            x1: area.x1 + margin,
            y1: area.y1 + margin,
        };
        if !(grown.x1 > grown.x0 && grown.y1 > grown.y0) {
            return None;
        }
        let c = grown.clipped(width, height)?;
        // In [0, side] after clipping: the casts are exact and in range.
        let cut = Self {
            x0: c.x0.floor() as usize,
            y0: c.y0.floor() as usize,
            x1: (c.x1.ceil() as usize).min(width),
            y1: (c.y1.ceil() as usize).min(height),
        };
        (cut.x1.saturating_sub(cut.x0) > 2 && cut.y1.saturating_sub(cut.y0) > 2).then_some(cut)
    }

    /// The cut as a page area.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn area(&self) -> Area {
        Area {
            x0: self.x0 as f64,
            y0: self.y0 as f64,
            x1: self.x1 as f64,
            y1: self.y1 as f64,
        }
    }

    /// Its pixels.
    #[must_use]
    pub fn pixels(&self) -> usize {
        self.width().saturating_mul(self.height())
    }

    #[must_use]
    pub fn width(&self) -> usize {
        self.x1.saturating_sub(self.x0)
    }

    #[must_use]
    pub fn height(&self) -> usize {
        self.y1.saturating_sub(self.y0)
    }
}

/// The grey level below which a share `p` of `pixels` lies: the first level
/// whose cumulative count passes `floor(len * p)`.
#[must_use]
pub fn percentile(pixels: impl IntoIterator<Item = u8>, p: f64) -> u8 {
    let mut histogram = [0_usize; 256];
    let mut count = 0_usize;
    for v in pixels {
        histogram[usize::from(v)] += 1;
        count += 1;
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let target = (count as f64 * p) as usize;
    let mut seen = 0;
    for (level, n) in histogram.iter().enumerate() {
        seen += n;
        if seen > target {
            return u8::try_from(level).unwrap_or(u8::MAX);
        }
    }
    u8::MAX
}

/// The pixels of `cut`, row by row.
fn rows(gray: Gray<'_>, cut: Cut) -> impl Iterator<Item = u8> + '_ {
    (cut.y0..cut.y1).flat_map(move |y| {
        gray.pixels[y * gray.width + cut.x0..y * gray.width + cut.x1]
            .iter()
            .copied()
    })
}

/// A crop as Vision is sent it, and how to map its pixels back to the page:
/// page `x = x0 - pad_left + crop_x / scale`, likewise down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Crop {
    /// Width and height of the image.
    pub width: usize,
    pub height: usize,
    /// Its grey levels.
    pub pixels: Vec<u8>,
    /// The page pixels it was cut from.
    pub cut: Cut,
    /// The paper added on the left and at the top, in page pixels.
    pub pad_left: usize,
    pub pad_top: usize,
    /// The enlargement, 1 or 2.
    pub scale: usize,
}

impl Crop {
    /// The page area of a box `(x, y, width, height)` in this crop's pixels.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn to_page(&self, x: f64, y: f64, width: f64, height: f64) -> Area {
        let s = self.scale as f64;
        Area::of(
            self.cut.x0 as f64 - self.pad_left as f64 + x / s,
            self.cut.y0 as f64 - self.pad_top as f64 + y / s,
            width / s,
            height / s,
        )
    }
}

/// The plain crop of `cut`: its pixels, padded with its paper (the 80th
/// percentile of its grey levels) to at least [`MIN_CROP_SIDE`] a side,
/// centred.
#[must_use]
pub fn plain(gray: Gray<'_>, cut: Cut) -> Crop {
    let paper = percentile(rows(gray, cut), 0.8);
    let (cw, ch) = (cut.width(), cut.height());
    let (width, height) = (cw.max(MIN_CROP_SIDE), ch.max(MIN_CROP_SIDE));
    let (pad_left, pad_top) = ((width - cw) / 2, (height - ch) / 2);
    let mut pixels = vec![paper; width * height];
    for y in 0..ch {
        let from = (cut.y0 + y) * gray.width + cut.x0;
        let to = (pad_top + y) * width + pad_left;
        pixels[to..to + cw].copy_from_slice(&gray.pixels[from..from + cw]);
    }
    Crop {
        width,
        height,
        pixels,
        cut,
        pad_left,
        pad_top,
        scale: 1,
    }
}

/// The Lanczos kernel with 3 lobes.
fn lanczos3(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if x.abs() >= 3.0 {
        return 0.0;
    }
    let px = std::f64::consts::PI * x;
    3.0 * px.sin() * (px / 3.0).sin() / (px * px)
}

/// The weights of a 2x enlargement along a line of `n` samples: for output
/// sample `o`, the source taps `(index, weight)`, weights summing to 1; taps
/// past an end are clamped to it.
fn taps(n: usize) -> Vec<Vec<(usize, f64)>> {
    let last = n.saturating_sub(1);
    (0..2 * n)
        .map(|o| {
            #[allow(clippy::cast_precision_loss)]
            let centre = f64::midpoint(o as f64, 0.5) - 0.5;
            #[allow(clippy::cast_possible_truncation)]
            let base = centre.floor() as i64;
            let mut taps: Vec<(usize, f64)> = (base - 2..=base + 3)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let w = lanczos3(centre - i as f64);
                    (usize::try_from(i.max(0)).unwrap_or(0).min(last), w)
                })
                .collect();
            let sum: f64 = taps.iter().map(|t| t.1).sum();
            if sum.abs() > f64::EPSILON {
                for t in &mut taps {
                    t.1 /= sum;
                }
            }
            taps
        })
        .collect()
}

/// `crop` enlarged twice each way with a Lanczos-3 filter (separable:
/// across, then down), values rounded and clamped to 0 to 255.
#[must_use]
pub fn doubled(crop: &Crop) -> Crop {
    let (w, h) = (crop.width, crop.height);
    let across = taps(w);
    let down = taps(h);
    let mut wide = vec![0.0_f64; 2 * w * h];
    for y in 0..h {
        let row = &crop.pixels[y * w..(y + 1) * w];
        let out = &mut wide[y * 2 * w..(y + 1) * 2 * w];
        for (o, t) in out.iter_mut().zip(&across) {
            *o = t.iter().map(|&(i, k)| f64::from(row[i]) * k).sum();
        }
    }
    let mut pixels = vec![0_u8; 4 * w * h];
    for (oy, t) in down.iter().enumerate() {
        for x in 0..2 * w {
            let v: f64 = t.iter().map(|&(i, k)| wide[i * 2 * w + x] * k).sum();
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let level = v.round().clamp(0.0, 255.0) as u8;
            pixels[oy * 2 * w + x] = level;
        }
    }
    Crop {
        width: 2 * w,
        height: 2 * h,
        pixels,
        scale: 2,
        ..crop.clone()
    }
}

/// How a word's box sits on the page's ink ([`InkMask`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InkShare {
    /// Ink pixels over the box's pixels.
    pub fill: f64,
    /// Columns of the box with any ink, over its columns.
    pub columns: f64,
}

/// The ink in the whole pixels of `area` (clipped to the page); zeros for an
/// area with no pixels.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn ink_share(ink: &InkMask, area: &Area) -> InkShare {
    let Some(cut) = Cut::around(area, 0.0, ink.width(), ink.height()) else {
        return InkShare::default();
    };
    let (mut pixels, mut columns) = (0_usize, 0_usize);
    for x in cut.x0..cut.x1 {
        let n = (cut.y0..cut.y1).filter(|&y| ink.get(x, y)).count();
        pixels += n;
        columns += usize::from(n > 0);
    }
    InkShare {
        fill: pixels as f64 / (cut.width() * cut.height()) as f64,
        columns: columns as f64 / cut.width() as f64,
    }
}

/// The contrast of the print in `area`: the paper around it (the 90th
/// percentile of its grey levels, the area grown by `margin`) minus its
/// darkest ink (the 5th percentile inside it). `None` for an area with no
/// pixels.
#[must_use]
pub fn contrast(gray: Gray<'_>, area: &Area, margin: f64) -> Option<f64> {
    let inside = Cut::around(area, 0.0, gray.width, gray.height)?;
    let around = Cut::around(area, margin, gray.width, gray.height)?;
    let paper = percentile(rows(gray, around), 0.9);
    let ink = percentile(rows(gray, inside), 0.05);
    Some(f64::from(paper.saturating_sub(ink)))
}
