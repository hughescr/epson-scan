//! Show-through removed from both faces of a duplex sheet: the two raw
//! scanner frames (front as scanned, back as scanned, which is the front's
//! mirror image left to right), before any straightening, give each face
//! the levels by which each pixel is lifted to take out the other face's
//! print showing through the paper ([`clean_sheet`]). Every reader reads
//! the lifted page, and the PDF's picture is made from it
//! ([`crate::pipeline::place::CleanPage`]).
//!
//! The method is the one measured on 2026-12-14 on four sets of ten real
//! sheets, whose "careful" output was approved:
//!
//! 1. **Registration** (`register`). The back is mirrored. A global shift
//!    is searched on rasters reduced 8 times (12 reduced pixels each way);
//!    then patches of 256 pixels every 128 are matched around it, coarse
//!    on rasters reduced 4 times (4 reduced pixels each way) and fine at
//!    full size with a sub-pixel parabola, in both directions pooled (the
//!    front's print against the back's ghost and the reverse), each face's
//!    own ink (over 50 levels under its paper, and 2 pixels round it)
//!    taken out of the target, a weak or ambiguous peak dropped
//!    ([`MIN_NCC`], [`MIN_SHARP`]). The shifts are fitted per axis by
//!    `a0 + a1 x + a2 y`, four rounds dropping the matches beyond three
//!    robust standard deviations (at least 0.75 pixel). Registration never
//!    refuses: without [`MIN_TILES`] inliers spanning at least half a
//!    patch stride on both axes, the global shift is the map, and
//!    without one either (a flat frame) the scanner's
//!    measured constants ([`constants`]).
//! 2. **Panels of a folded sheet.** Given the panels between folds across
//!    the feed ([`panels`]), each panel uses the matches lying wholly in
//!    it. A fit meeting the same support rule sets the panel's map;
//!    other panels and the rows between panels use the sheet's.
//! 3. **Prediction** (`transfer`). The other face's relative darkness
//!    `(paper - luma) / paper`, kept only within 2 pixels (at 300 dpi) of
//!    its own print (darker than a quarter of its paper), carried through
//!    the map and blurred at five scales ([`SIGMAS_300`]); the face's
//!    relative darkness is fitted as a sum of the five and an intercept,
//!    by least squares over its usable paper (40 pixels in from the frame,
//!    both papers over 170) away from its own ink (over a fifth of the
//!    paper, or over 8 % where no print is near, and 3 pixels round it),
//!    in three rounds (each later one away from where the last left more
//!    than six noise deviations or a third of the paper). The predicted
//!    ghost `P` is the fit less its intercept, in levels of the local
//!    paper.
//! 4. **Careful lift** ([`careful_lift`]). With `D` the pixel's darkness
//!    under its local paper: lifted by `min(1.5 P + 3, D)` only where
//!    `P >= 1` and `D <= 1.5 P + 3 + 12`. Definite print (60 levels or
//!    more), its dark rim (over 50 with two definite pixels within two
//!    pixels) and strong colour are left alone. Fainter marks within
//!    the gate can lose up to the ghost's lift.
//! 5. **No ghost without show-through** ([`Fit::plausible`]). A face whose
//!    fit is no show-through (a strength, the weights' sum, of 0 or less or
//!    over [`MAX_STRENGTH`], or any weight beyond it) is not lifted at all.
//!    Where the other face is blank, its specks and crease are all the
//!    fit has, and on the
//!    real sets it fitted strengths of -0.58 to 9.8 there and lifted the
//!    face's own print by up to 212 levels.
//!
//! The local paper level is the 80th percentile of the levels in (130,
//! 253.5) of each square of 64 pixels, the median of the 3 x 3 squares
//! round each, interpolated between square centres. Lifts apply to the
//! frame as luma levels added to each of red, green and blue.
//!
//! The five blurred planes are made a band of rows at a time for each
//! pass of the fit (`transfer`), so a sheet holds its two lumas and a few
//! working planes, not five more frames.

// Pixel counts and coordinates are far inside f64's exact range; the
// sheet's map has its one-letter coefficients.
#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

pub mod panels;
mod plane;
mod register;
mod transfer;

use std::fmt;
use std::time::Instant;

use crate::imageio::RgbaImage;

pub use panels::{PANEL_MARGIN_MM, PanelRows, panels};
pub use register::{MIN_NCC, MIN_SHARP, MIN_TILES};
pub use transfer::{Fit, MAX_STRENGTH, SIGMAS_300, careful_lift};

use plane::{Paper, dilate, mirror, par_rows, par_rows2};
use register::{Planes, Shift, affine_fit, global_shift, residual, tile_shifts};

/// Patches are this many pixels a side, every half of that.
const TILE: usize = 256;

/// A target pixel more than this many levels under its paper is own ink to
/// the matcher (with 2 pixels round it).
const OWN_INK: f32 = 50.0;

/// A source pixel more than this many levels under its paper is print to
/// the matcher's acceptance test.
const PRINT: f32 = 60.0;

/// Strong colour (over 30 % of the full range between channels) is
/// evidence of ink even where luma sees only a faint shadow. Adding the
/// same lift to all channels can clip the brightest and wash it out.
#[inline]
pub(crate) fn strong_colour([r, g, b, _]: [u8; 4]) -> bool {
    r.max(g).max(b) - r.min(g).min(b) >= 77
}

/// Where a map came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// A panel's own fit.
    Panel,
    /// The whole sheet's fit.
    Sheet,
    /// The global shift (too few matches).
    Global,
    /// The scanner's measured constants (no shift could be measured).
    Constants,
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Panel => "panel fit",
            Self::Sheet => "sheet fit",
            Self::Global => "global shift",
            Self::Constants => "scanner constants",
        })
    }
}

/// A map from a point of the mirrored back to the front:
/// `x + a0 + a1 u + a2 v`, `y + b0 + b1 u + b2 v`, with `(u, v)` the
/// point's offset from the frame's centre `(w / 2, h / 2)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Map {
    pub across: [f64; 3],
    pub along: [f64; 3],
    pub stage: Stage,
    /// Matches offered to the fit, and kept by it.
    pub tiles: usize,
    pub kept: usize,
    /// Root mean square of the kept matches' distance from the fit,
    /// pixels (`None` for a shift or the constants).
    pub residual: Option<f64>,
    centre: (f64, f64),
}

impl Map {
    /// The front's point of the mirrored back's point `(x, y)`.
    #[must_use]
    pub fn at(&self, x: f64, y: f64) -> (f64, f64) {
        let (u, v) = (x - self.centre.0, y - self.centre.1);
        let (a, b) = (&self.across, &self.along);
        (
            x + a[0] + a[1] * u + a[2] * v,
            y + b[0] + b[1] * u + b[2] * v,
        )
    }

    /// The mirrored back's point of the front's point `(x, y)` (four rounds
    /// of fixed-point iteration).
    #[must_use]
    pub fn inverse_at(&self, x: f64, y: f64) -> (f64, f64) {
        let (mut bx, mut by) = (x, y);
        for _ in 0..4 {
            let (fx, fy) = self.at(bx, by);
            bx += x - fx;
            by += y - fy;
        }
        (bx, by)
    }

    fn shift(dx: f64, dy: f64, stage: Stage, tiles: usize, centre: (f64, f64)) -> Self {
        Self {
            across: [dx, 0.0, 0.0],
            along: [dy, 0.0, 0.0],
            stage,
            tiles,
            kept: 0,
            residual: None,
            centre,
        }
    }

    /// The root mean square distance of `tiles` from this map, pixels
    /// (`None` without any).
    fn rms_of(&self, tiles: &[Shift]) -> Option<f64> {
        (!tiles.is_empty()).then(|| {
            let s: f64 = tiles
                .iter()
                .map(|t| residual(&self.across, &self.along, t, self.centre).powi(2))
                .sum();
            (s / tiles.len() as f64).sqrt()
        })
    }
}

/// The scanner's measured constants at `dpi` (the ES-C320W, 2026-12-14:
/// across the feed +1.05 pixels at 300 dpi and +9.0 at 200, scale across
/// +0.017 %, shear 0.0009 pixel a pixel; along the feed the middle of the
/// per-sheet range, -6.5 pixels at 300 dpi and -4.5 at 200). Other
/// resolutions were not measured: the 300 dpi offsets scaled.
#[must_use]
pub fn constants(dpi: f64, (w, h): (usize, usize)) -> Map {
    let (a0, b0) = if (dpi - 200.0).abs() < 0.5 {
        (9.0, -4.5)
    } else {
        (1.05 * dpi / 300.0, -6.5 * dpi / 300.0)
    };
    Map {
        across: [a0, 0.000_17, 0.0],
        along: [b0, 0.0009, 0.0],
        stage: Stage::Constants,
        tiles: 0,
        kept: 0,
        residual: None,
        centre: (w as f64 / 2.0, h as f64 / 2.0),
    }
}

/// A panel's map, and how well the sheet's map fits its matches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanelMap {
    pub rows: PanelRows,
    /// Its own fit ([`Stage::Panel`]), or the sheet's map when it has too
    /// few matches.
    pub map: Map,
    /// Its matches, and their root mean square distance from the sheet's
    /// map (pixels).
    pub tiles: usize,
    pub sheet_residual: Option<f64>,
}

/// One face's lift: per frame pixel, the luma levels it is lifted by, in
/// the face's own frame as scanned.
#[derive(Clone, Debug, Default)]
pub struct FaceLift {
    lift: Vec<u8>,
    width: usize,
    /// The fit of the other face's ghost on this one.
    pub fit: Fit,
}

impl FaceLift {
    /// Whether any pixel is lifted.
    #[must_use]
    pub fn changes(&self) -> bool {
        self.lift.iter().any(|&v| v > 0)
    }

    /// The levels pixel `i` (row by row) is lifted by.
    #[must_use]
    pub fn lift_at(&self, i: usize) -> u8 {
        self.lift.get(i).copied().unwrap_or(0)
    }

    fn fits(&self, image: &RgbaImage) -> bool {
        let w = image.width() as usize;
        w == self.width && w * image.height() as usize == self.lift.len()
    }

    /// Lift `image` (the face's frame, the same size): each pixel's red,
    /// green and blue raised by its lift (at most to 255). Returns whether
    /// a pixel changed; nothing changes when the sizes differ.
    pub fn apply(&self, image: &mut RgbaImage) -> bool {
        if !self.fits(image) || !self.changes() {
            return false;
        }
        let w = self.width;
        let lift = &self.lift;
        par_rows(image.pixels_mut(), w * 4, |y0, band| {
            let first = y0 * w;
            for (px, &up) in band.as_chunks_mut::<4>().0.iter_mut().zip(&lift[first..]) {
                for c in &mut px[..3] {
                    *c = c.saturating_add(up);
                }
            }
        });
        true
    }

    /// The luma (`(299 r + 587 g + 114 b) / 1000`, rounded down) of
    /// `image` (the face's frame) lifted as [`FaceLift::apply`] would lift
    /// it; its plain luma when the sizes differ.
    #[must_use]
    pub fn luma(&self, image: &RgbaImage) -> Vec<u8> {
        let w = image.width() as usize;
        let mut out = vec![0_u8; w * image.height() as usize];
        let fits = self.fits(image);
        let px = image.pixels();
        par_rows(&mut out, w, |y0, band| {
            let first = y0 * w;
            let src = &px[first * 4..(first + band.len()) * 4];
            for (k, (o, p)) in band.iter_mut().zip(src.as_chunks::<4>().0).enumerate() {
                let up = if fits { self.lift[first + k] } else { 0 };
                let [r, g, b] = [p[0], p[1], p[2]].map(|c| u32::from(c.saturating_add(up)));
                *o = u8::try_from((r * 299 + g * 587 + b * 114) / 1000).unwrap_or(u8::MAX);
            }
        });
        out
    }
}

/// Both faces' lifts and how they were found.
#[derive(Clone, Debug)]
pub struct Cleaning {
    pub front: FaceLift,
    pub back: FaceLift,
    /// The whole sheet's map.
    pub sheet: Map,
    /// The panels' maps (none without panels).
    pub panels: Vec<PanelMap>,
    /// Wall-clock milliseconds of the call, and of its stages: planes and
    /// registration, the front's lift, the back's.
    pub millis: f64,
    pub stage_millis: [f64; 3],
}

impl Cleaning {
    /// The lift of face `t` (0 front, 1 back).
    #[must_use]
    pub fn face(&self, t: usize) -> &FaceLift {
        if t == 0 { &self.front } else { &self.back }
    }

    /// How many panels used a map of their own.
    #[must_use]
    pub fn own_panels(&self) -> usize {
        self.panels
            .iter()
            .filter(|p| p.map.stage == Stage::Panel)
            .count()
    }
}

/// Why a sheet cannot be cleaned at all.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The faces' frames differ in size.
    SizeMismatch,
    /// The resolution is outside 100 to 1200 dpi.
    BadDpi(f64),
    /// The frame is too small to measure (under 2 inches on a side).
    TooSmall,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeMismatch => f.write_str("the two faces' frames differ in size"),
            Self::BadDpi(d) => write!(f, "resolution {d} dpi is outside 100 to 1200"),
            Self::TooSmall => f.write_str("the frame is too small to measure"),
        }
    }
}

impl std::error::Error for Error {}

/// The darkness of each pixel of a luma frame (`w` wide) under its local
/// paper level (as the cleaner measures it), rounded, 0 at or above it.
#[must_use]
pub fn darkness_under_paper(luma: &[u8], w: usize) -> Vec<u8> {
    if w == 0 || luma.is_empty() {
        return Vec::new();
    }
    let h = luma.len() / w;
    let paper = Paper::measure(luma, w, h);
    let mut out = vec![0_u8; w * h];
    par_rows(&mut out, w, |y0, band| {
        let mut p = vec![0_f32; w];
        for (dy, o) in band.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            paper.row(y, &mut p);
            for ((o, &l), &p) in o.iter_mut().zip(&luma[y * w..(y + 1) * w]).zip(&p) {
                // Rounded and clamped to 0..=255.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let d = (p - f32::from(l)).round().clamp(0.0, 255.0) as u8;
                *o = d;
            }
        }
    });
    out
}

/// Darkness under the paper, `max(paper - luma, 0)`.
fn darkness(luma: &[f32], paper: &Paper, w: usize) -> Vec<f32> {
    let mut out = vec![0_f32; luma.len()];
    par_rows(&mut out, w, |y0, band| {
        let mut p = vec![0_f32; w];
        for (dy, o) in band.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            paper.row(y, &mut p);
            for ((o, &l), &p) in o.iter_mut().zip(&luma[y * w..(y + 1) * w]).zip(&p) {
                *o = (p - l).max(0.0);
            }
        }
    });
    out
}

/// One direction's patch matches: `target` darkness with its own ink
/// (and 2 pixels round it) taken out, against `source` darkness; the
/// matches as `(x, y)` on the target with the shift to the source, and the
/// global shift.
fn direction_matches(
    target: &[f32],
    source: &[f32],
    (w, h): (usize, usize),
) -> (Vec<Shift>, Option<(isize, isize, f64)>) {
    let ink: Vec<u8> = target.iter().map(|&v| u8::from(v > OWN_INK)).collect();
    let ink = dilate(&ink, w, h, 2);
    let mut masked = target.to_vec();
    let mut usable = ink;
    par_rows2(&mut masked, &mut usable, w, |_, t, u| {
        for (t, u) in t.iter_mut().zip(u.iter_mut()) {
            if *u != 0 {
                *t = 0.0;
            }
            *u = 1 - *u;
        }
    });
    let print: Vec<u8> = source.iter().map(|&v| u8::from(v > PRINT)).collect();
    let g = global_shift(&masked, source, (w, h), 8, 12);
    let border = (w / 60).max(24);
    let shifts = g.map_or_else(Vec::new, |g| {
        tile_shifts(
            &Planes {
                target: &masked,
                source,
                usable: &usable,
                print: &print,
                size: (w, h),
            },
            (g.0, g.1),
            TILE,
            TILE / 2,
            border,
        )
    });
    (shifts, g)
}

/// Clean both faces of a sheet: `front` and `back` as scanned (the same
/// size) at `dpi`, with the panels between its folds across the feed
/// (none for one map for the whole sheet). See the module documentation.
///
/// # Errors
/// See [`Error`].
#[allow(clippy::too_many_lines)]
pub fn clean_sheet(
    front: &RgbaImage,
    back: &RgbaImage,
    dpi: f64,
    panels: &[PanelRows],
) -> Result<Cleaning, Error> {
    let started = Instant::now();
    if (front.width(), front.height()) != (back.width(), back.height()) {
        return Err(Error::SizeMismatch);
    }
    if !(100.0..=1200.0).contains(&dpi) {
        return Err(Error::BadDpi(dpi));
    }
    let (w, h) = (front.width() as usize, front.height() as usize);
    if (w as f64) < 2.0 * dpi || (h as f64) < 2.0 * dpi {
        return Err(Error::TooSmall);
    }
    // A ratio of resolutions, exactly representable at every accepted one.
    #[allow(clippy::cast_possible_truncation)]
    let scale = (dpi / 300.0) as f32;
    let centre = (w as f64 / 2.0, h as f64 / 2.0);
    // Each face's luma and paper; the back mirrored (the front's frame).
    let face = |image: &RgbaImage, mirrored: bool| {
        let luma = plane::luma(image.pixels(), w, mirrored);
        let paper = Paper::measure(&luma, w, h);
        (luma, paper)
    };
    let ((lf, pf), (lb, pb)) = std::thread::scope(|scope| {
        let job = scope.spawn(|| face(back, true));
        let f = face(front, false);
        (
            f,
            job.join().unwrap_or_else(|e| std::panic::resume_unwind(e)),
        )
    });
    // Registration: the front's print on the back's ghost, and the reverse
    // (its matches turned to the back's points).
    let (all, g1, g2) = {
        let df = darkness(&lf, &pf, w);
        let db = darkness(&lb, &pb, w);
        let (d1, g1) = direction_matches(&db, &df, (w, h));
        let (d2, g2) = direction_matches(&df, &db, (w, h));
        let all: Vec<Shift> = d1
            .into_iter()
            .chain(d2.into_iter().map(Shift::reversed))
            .collect();
        (all, g1, g2)
    };
    let sheet = match affine_fit(&all, centre) {
        Some((across, along, keep)) => {
            let kept: Vec<Shift> = all
                .iter()
                .zip(&keep)
                .filter(|(_, k)| **k)
                .map(|(s, _)| *s)
                .collect();
            let mut map = Map {
                across,
                along,
                stage: Stage::Sheet,
                tiles: all.len(),
                kept: kept.len(),
                residual: None,
                centre,
            };
            map.residual = map.rms_of(&kept);
            map
        }
        None => match (g1, g2) {
            (Some((x, y, _)), _) => {
                Map::shift(x as f64, y as f64, Stage::Global, all.len(), centre)
            }
            (None, Some((x, y, _))) => {
                Map::shift(-(x as f64), -(y as f64), Stage::Global, all.len(), centre)
            }
            (None, None) => constants(dpi, (w, h)),
        },
    };
    let half = TILE as f64 / 2.0;
    let panel_maps: Vec<PanelMap> = panels
        .iter()
        .map(|&rows| {
            let (top, bottom) = (rows.back.0 as f64, rows.back.1 as f64);
            let inside: Vec<Shift> = all
                .iter()
                .filter(|s| s.y - half >= top && s.y + half <= bottom)
                .copied()
                .collect();
            let map = affine_fit(&inside, centre).map_or(sheet, |(across, along, keep)| {
                let kept: Vec<Shift> = inside
                    .iter()
                    .zip(&keep)
                    .filter(|(_, k)| **k)
                    .map(|(s, _)| *s)
                    .collect();
                let mut map = Map {
                    across,
                    along,
                    stage: Stage::Panel,
                    tiles: inside.len(),
                    kept: kept.len(),
                    residual: None,
                    centre,
                };
                map.residual = map.rms_of(&kept);
                map
            });
            PanelMap {
                rows,
                map,
                tiles: inside.len(),
                sheet_residual: sheet.rms_of(&inside),
            }
        })
        .collect();
    drop(all);
    // The map of a row of either face: its panel's, else the sheet's.
    let map_of = |face: usize, y: usize| -> &Map {
        panel_maps
            .iter()
            .find(|p| {
                let (a, b) = p.rows.of(face);
                (a..b).contains(&y)
            })
            .map_or(&sheet, |p| &p.map)
    };
    let prepared = ms(started);
    // One direction: `target` lifted from `source`'s print. Registration
    // and fitting work on the mirrored back, colour on the raw frame.
    let lift_of = |mirrored: bool| {
        let at = Instant::now();
        let (target, paper, source, source_paper, frame) = if mirrored {
            (&lb, &pb, &lf, &pf, back)
        } else {
            (&lf, &pf, &lb, &pb, front)
        };
        let sp = source_paper.plane(w, h);
        let (warped, valid) =
            transfer::warp_source(source, &sp, target, paper, (w, h), scale, mirrored, |y| {
                map_of(usize::from(mirrored), y)
            });
        drop(sp);
        let (lift, fit) = transfer::Direction {
            target,
            paper,
            source: warped,
            valid,
            size: (w, h),
            scale,
        }
        .lift(frame, mirrored);
        (lift, fit, ms(at))
    };
    let (front_lift, front_fit, front_ms) = lift_of(false);
    let (mut back_lift, back_fit, back_ms) = lift_of(true);
    mirror(&mut back_lift, w);
    let levels = |lift: Vec<f32>| -> Vec<u8> {
        lift.iter()
            .map(|&v| {
                // Rounded and clamped to 0..=255.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let l = (v + 0.5).floor().clamp(0.0, 255.0) as u8;
                l
            })
            .collect()
    };
    Ok(Cleaning {
        front: FaceLift {
            lift: levels(front_lift),
            width: w,
            fit: front_fit,
        },
        back: FaceLift {
            lift: levels(back_lift),
            width: w,
            fit: back_fit,
        },
        sheet,
        panels: panel_maps,
        millis: ms(started),
        stage_millis: [prepared, front_ms, back_ms],
    })
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests;
