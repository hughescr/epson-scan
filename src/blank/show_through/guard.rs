//! The own-mark guard of the show-through check: on the page as scanned,
//! the darkness of a side must be accounted for by the other side's print
//! showing through it, as the sheet's own show-through relation predicts.
//!
//! The relation is measured per side, on the working rasters the
//! bleed-through step made of the sheet ([`crate::bleed::Raster`]): the
//! shift at which the side's confirmed show-through words matched the other
//! side ([`side_shift`]), and the strength: how many grey levels of the
//! side's darkness one grey level of the other side's print gives, after the
//! paper's blur. For each blur tried (none, or the 1 2 1 kernel once or
//! twice) the strength is the median of the side's darkness over the
//! print's on the pixels with print behind them ([`FIT_SOURCE`]); the blur
//! kept is the one whose prediction leaves the least darkness unexplained
//! (summed squares) on the pixels near print ([`NEAR_PRINT`]), the same
//! pixels for every blur. The prediction of each pixel is that strength
//! times the darkest blurred print within one working pixel of its place (a
//! registration that is off by a pixel is not a mark), and what a pixel is
//! darker than its prediction, averaged over its 3 x 3 neighbourhood, is
//! left unexplained. A coherent group of pixels left unexplained by a level
//! or more is a mark of the side's own ([`Residual::largest`]), inside the
//! area the paint changes or outside it: on bare paper the prediction is
//! nothing, so the same test sees marks there that are lighter than the
//! pixel rule's 80 % of the paper.
//!
//! The rasters are in the side's file frame, which the show-through check
//! only judges upright (no orientation tag), so the page's painted runs are
//! in the same frame.

use crate::bleed::{Raster, Verdict};
use crate::pipeline::crop::mask::Run;

/// The least darkness of the other side's print behind a pixel (grey levels
/// below its paper, after the blur) for the pixel to count in the fit of
/// the strength: the bleed-through rule's least contrast of print
/// ([`crate::bleed::Params::min_source_contrast`]).
pub const FIT_SOURCE: f32 = 60.0;

/// The fewest pixels with print behind them the strength is fitted on: with
/// fewer, the relation is not measured and the side is kept.
pub const MIN_FIT_PIXELS: usize = 400;

/// The most the strength may be: the bleed-through rule's most contrast of
/// show-through to its print ([`crate::bleed::Params::max_ratio`]); a side
/// darker than that against its print is not explained by it.
pub const MAX_STRENGTH: f32 = 0.5;

/// How many times the 1 2 1 blur is tried on the other side's print.
const BLUR_PASSES: usize = 2;

/// The least print (grey levels below the other side's paper) within one
/// working pixel of a pixel for the pixel to count in the choice of the
/// blur: near the print, where the paper's blur shows.
const NEAR_PRINT: f32 = 20.0;

/// The shift the side's confirmed show-through words matched at: the sheet's
/// shift ([`crate::bleed::sheet_shift`]) when there is one, else the median
/// of the shifts of the words removed in the end (`removed`, one per word),
/// if every one of them is within 2 working pixels of it. `None` without
/// such a word, or when they disagree.
#[must_use]
pub fn side_shift(verdicts: &[Verdict], removed: &[bool]) -> Option<(i32, i32)> {
    if let Some(shift) = crate::bleed::sheet_shift(verdicts) {
        return Some(shift);
    }
    let shifts: Vec<(i32, i32)> = verdicts
        .iter()
        .zip(removed)
        .filter(|&(v, &r)| r && v.bleed)
        .filter_map(|(v, _)| v.features.map(|f| f.shift))
        .collect();
    if shifts.is_empty() {
        return None;
    }
    let middle = |mut values: Vec<i32>| {
        values.sort_unstable();
        values[values.len() / 2]
    };
    let shift = (
        middle(shifts.iter().map(|s| s.0).collect()),
        middle(shifts.iter().map(|s| s.1).collect()),
    );
    shifts
        .iter()
        .all(|s| (s.0 - shift.0).abs() <= 2 && (s.1 - shift.1).abs() <= 2)
        .then_some(shift)
}

/// The show-through relation measured on one side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Relation {
    /// Own pixel `p` lies over the other side's mirrored pixel `p + shift`.
    pub shift: (i32, i32),
    /// Grey levels of the side's darkness per grey level of the print.
    pub strength: f32,
    /// How many times the print was blurred.
    pub blur: usize,
    /// The pixels the strength was fitted on.
    pub fitted: usize,
}

/// What the side's darkness leaves unexplained by its relation, per working
/// pixel of its interior.
pub struct Residual {
    width: usize,
    height: usize,
    /// Grey levels darker than predicted, as a 3 x 3 mean; 0 outside the
    /// interior.
    left: Vec<f32>,
    /// Per pixel: 0 outside the interior, 1 inside it and not painted, 2
    /// painted.
    region: Vec<u8>,
    /// The relation the prediction came from.
    pub relation: Relation,
}

impl std::fmt::Debug for Residual {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Residual")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("relation", &self.relation)
            .finish_non_exhaustive()
    }
}

/// The largest coherent groups of pixels left unexplained by a level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Groups {
    /// The largest group with a pixel the paint changes, in working pixels.
    pub painted: usize,
    /// The largest group with none.
    pub unpainted: usize,
}

impl Residual {
    /// The residual of `own` (the side's working raster) against `other`
    /// (the other side's, not mirrored) at `shift`, with `painted` the runs
    /// the paint changed (page pixels, the file frame) and `margin` the
    /// pixel rule's band at each edge that is not judged
    /// ([`crate::blank::Params::margin`]).
    ///
    /// # Errors
    /// Fewer than [`MIN_FIT_PIXELS`] pixels with print behind them, or an
    /// interior too small to judge: the relation cannot be measured.
    pub fn measure(
        own: &Raster,
        other: &Raster,
        shift: (i32, i32),
        painted: &[Run],
        margin: f64,
    ) -> Result<Self, String> {
        let (w, h) = (own.width(), own.height());
        let mirrored = other.mirrored();
        let (ow, oh) = (mirrored.width(), mirrored.height());
        let region = regions(w, h, own.factor(), painted, margin)?;
        let own_paper = f32::from(median(
            own.pixels()
                .iter()
                .zip(&region)
                .filter(|&(_, &r)| r > 0)
                .map(|(&v, _)| v),
        ));
        let other_paper = f32::from(median(mirrored.pixels().iter().copied()));
        // Own pixel `p` lies over the mirrored pixel `p + shift`, if that is
        // on the other side.
        let moved = |v: usize, d: i32, max: usize| {
            i64::try_from(v)
                .ok()
                .and_then(|v| usize::try_from(v + i64::from(d)).ok())
                .filter(|&s| s < max)
        };
        let mut source = vec![0.0_f32; w * h];
        for y in 0..h {
            let Some(sy) = moved(y, shift.1, oh) else {
                continue;
            };
            let row = &mirrored.pixels()[sy * ow..(sy + 1) * ow];
            for x in 0..w {
                if let Some(sx) = moved(x, shift.0, ow) {
                    source[y * w + x] = (other_paper - f32::from(row[sx])).max(0.0);
                }
            }
        }
        let darkness: Vec<f32> = own
            .pixels()
            .iter()
            .map(|&v| own_paper - f32::from(v))
            .collect();
        // The blur and strength that fit best: each blur's strength from the
        // pixels with print behind them, and the blur whose prediction
        // leaves the least darkness unexplained near the print (the same
        // pixels for every blur: those within a pixel of print).
        let near: Vec<bool> = dilate_3x3(&source, w, h)
            .iter()
            .zip(&region)
            .map(|(&s, &r)| r > 0 && s >= NEAR_PRINT)
            .collect();
        let mut best: Option<(f64, Relation, Vec<f32>)> = None;
        let mut blurred = source;
        for blur in 0..=BLUR_PASSES {
            if blur > 0 {
                blurred = blur_121(&blurred, w, h);
            }
            let Some((strength, fitted)) = fit(&darkness, &blurred, &region) else {
                continue;
            };
            let predicted = dilate_3x3(&blurred, w, h);
            let misfit: f64 = darkness
                .iter()
                .zip(&predicted)
                .zip(&near)
                .filter(|&(_, &n)| n)
                .map(|((&d, &p), _)| f64::from((d - strength * p).max(0.0)).powi(2))
                .sum();
            if best.as_ref().is_none_or(|(m, ..)| misfit < *m) {
                let relation = Relation {
                    shift,
                    strength,
                    blur,
                    fitted,
                };
                best = Some((misfit, relation, predicted));
            }
        }
        let Some((_, relation, predicted)) = best else {
            return Err(
                "too little of the other side's print to measure the show-through".to_owned(),
            );
        };
        let unexplained: Vec<f32> = darkness
            .iter()
            .zip(&predicted)
            .map(|(&d, &p)| d - relation.strength * p)
            .collect();
        let mut left = box_3x3(&unexplained, w, h);
        for (l, &r) in left.iter_mut().zip(&region) {
            if r == 0 {
                *l = 0.0;
            }
        }
        Ok(Self {
            width: w,
            height: h,
            left,
            region,
            relation,
        })
    }

    /// The largest groups of interior pixels (touching, corners included)
    /// each left unexplained by at least `level` grey levels, with a pixel
    /// the paint changes and without.
    #[must_use]
    pub fn largest(&self, level: f32) -> Groups {
        let (width, height) = (self.width, self.height);
        let mut seen: Vec<bool> = self.left.iter().map(|&l| l < level).collect();
        let mut groups = Groups::default();
        let mut stack = Vec::new();
        for start in 0..seen.len() {
            if seen[start] {
                continue;
            }
            seen[start] = true;
            stack.push(start);
            let (mut size, mut painted) = (0, false);
            while let Some(at) = stack.pop() {
                size += 1;
                painted |= self.region[at] == 2;
                let (col, row) = (at % width, at / width);
                for ny in row.saturating_sub(1)..=(row + 1).min(height - 1) {
                    for nx in col.saturating_sub(1)..=(col + 1).min(width - 1) {
                        let next = ny * width + nx;
                        if !seen[next] {
                            seen[next] = true;
                            stack.push(next);
                        }
                    }
                }
            }
            let slot = if painted {
                &mut groups.painted
            } else {
                &mut groups.unpainted
            };
            *slot = (*slot).max(size);
        }
        groups
    }
}

/// Per working pixel of a `w` x `h` raster (`factor` page pixels a side):
/// 0 in the band `margin` (a fraction of each dimension) at each edge, 2
/// where a run of `painted` (page pixels) covers part of it, else 1.
fn regions(
    w: usize,
    h: usize,
    factor: usize,
    painted: &[Run],
    margin: f64,
) -> Result<Vec<u8>, String> {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let band = |n: usize| ((n as f64) * margin.clamp(0.0, 0.25)).round() as usize;
    let (mx, my) = (band(w), band(h));
    if w < 2 * mx + 8 || h < 2 * my + 8 {
        return Err("too small to judge".to_owned());
    }
    let mut region = vec![0_u8; w * h];
    for y in my..h - my {
        region[y * w + mx..y * w + w - mx].fill(1);
    }
    let factor = factor.max(1);
    for run in painted {
        let y = run.y as usize / factor;
        if y >= h {
            continue;
        }
        let (x0, x1) = (
            run.x0 as usize / factor,
            (run.x1 as usize).div_ceil(factor).min(w),
        );
        for r in &mut region[y * w + x0.min(x1)..y * w + x1] {
            if *r == 1 {
                *r = 2;
            }
        }
    }
    Ok(region)
}

/// The strength that fits `darkness` to `print` on the interior pixels with
/// at least [`FIT_SOURCE`] of print behind them (the median of their ratios,
/// at most [`MAX_STRENGTH`]), and how many pixels it was fitted on; `None`
/// with fewer than [`MIN_FIT_PIXELS`].
fn fit(darkness: &[f32], print: &[f32], region: &[u8]) -> Option<(f32, usize)> {
    let mut ratios: Vec<f32> = darkness
        .iter()
        .zip(print)
        .zip(region)
        .filter(|&((_, &p), &r)| r > 0 && p >= FIT_SOURCE)
        .map(|((&d, &p), _)| d / p)
        .collect();
    if ratios.len() < MIN_FIT_PIXELS {
        return None;
    }
    Some((middle(&mut ratios).clamp(0.0, MAX_STRENGTH), ratios.len()))
}

/// The median of `values` (reordered).
fn middle(values: &mut [f32]) -> f32 {
    let at = values.len() / 2;
    *values.select_nth_unstable_by(at, f32::total_cmp).1
}

/// The median of grey levels (255 for none).
fn median(values: impl Iterator<Item = u8>) -> u8 {
    let mut hist = [0_usize; 256];
    let mut n = 0;
    for v in values {
        hist[usize::from(v)] += 1;
        n += 1;
    }
    let mut seen = 0;
    for (level, &count) in hist.iter().enumerate() {
        seen += count;
        if 2 * seen > n {
            return u8::try_from(level).unwrap_or(u8::MAX);
        }
    }
    u8::MAX
}

/// `grid` (`w` x `h`) blurred by the binomial kernel 1 2 1 across and down;
/// the outermost pixels are kept.
fn blur_121(grid: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut across = grid.to_vec();
    for y in 0..h {
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            across[i] = (grid[i - 1] + 2.0 * grid[i] + grid[i + 1]) / 4.0;
        }
    }
    let mut down = across.clone();
    for y in 1..h.saturating_sub(1) {
        for x in 0..w {
            let i = y * w + x;
            down[i] = (across[i - w] + 2.0 * across[i] + across[i + w]) / 4.0;
        }
    }
    down
}

/// Each pixel of `grid` (`w` x `h`) the largest within one pixel of it.
fn dilate_3x3(grid: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut across = grid.to_vec();
    for y in 0..h {
        let row = &grid[y * w..(y + 1) * w];
        for x in 0..w {
            let (a, b) = (x.saturating_sub(1), (x + 1).min(w - 1));
            across[y * w + x] = row[a..=b].iter().copied().fold(f32::MIN, f32::max);
        }
    }
    let mut out = across.clone();
    for y in 0..h {
        let (a, b) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for x in 0..w {
            out[y * w + x] = (a..=b)
                .map(|yy| across[yy * w + x])
                .fold(f32::MIN, f32::max);
        }
    }
    out
}

/// Each pixel of `grid` (`w` x `h`) the mean of the pixels within one pixel
/// of it (fewer at the edges).
fn box_3x3(grid: &[f32], w: usize, h: usize) -> Vec<f32> {
    // At most three of them: exact as a float.
    #[allow(clippy::cast_precision_loss)]
    let count = |from: usize, to: usize| (to - from + 1) as f32;
    let mut across = vec![0.0_f32; w * h];
    for y in 0..h {
        let row = &grid[y * w..(y + 1) * w];
        for x in 0..w {
            let (from, to) = (x.saturating_sub(1), (x + 1).min(w - 1));
            across[y * w + x] = row[from..=to].iter().sum::<f32>() / count(from, to);
        }
    }
    let mut out = vec![0.0_f32; w * h];
    for y in 0..h {
        let (from, to) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for x in 0..w {
            out[y * w + x] =
                (from..=to).map(|yy| across[yy * w + x]).sum::<f32>() / count(from, to);
        }
    }
    out
}

#[cfg(test)]
mod tests;
