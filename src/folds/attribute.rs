//! Telling the dark pixels of a crease from the marks on a face.

use super::plane::{Plane, quantile};
use super::{Face, Fold};
use crate::blank::Params;
use crate::imageio::GrayImage;

/// The pixels `blank::assess` counts as dark on `image`, as a mask over the
/// whole image (false outside the interior), with the interior's size, its
/// dark count and its median level. Mirrors [`crate::blank::assess`] step
/// for step with the same [`Params`] (its margin, median and dark ratio;
/// the constants are read from the parameters, not copied).
pub(crate) struct DarkMask {
    pub mask: Vec<bool>,
    pub interior: u64,
    pub dark: u64,
    pub level: u8,
}

pub(crate) fn dark_mask(image: &GrayImage, params: &Params) -> Option<DarkMask> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let mx = margin_pixels(image.width(), params.margin);
    let my = margin_pixels(image.height(), params.margin);
    let iw = w.checked_sub(2 * mx)?;
    let ih = h.checked_sub(2 * my)?;
    if iw == 0 || ih == 0 {
        return None;
    }
    let mut hist = [0_u64; 256];
    for row in image.pixels().chunks_exact(w).skip(my).take(ih) {
        for &l in &row[mx..mx + iw] {
            hist[usize::from(l)] += 1;
        }
    }
    let total = (iw as u64) * (ih as u64);
    let mut seen = 0_u64;
    let level = (0..=u8::MAX)
        .zip(&hist)
        .find_map(|(l, &c)| {
            seen += c;
            (seen * 2 >= total).then_some(l)
        })
        .unwrap_or(u8::MAX);
    let below = f64::from(level) * params.dark_ratio;
    // The levels counted dark: `f64::from(l) < below`, as `assess` has it.
    let mut is_dark = [false; 256];
    for (l, d) in (0..=u8::MAX).zip(is_dark.iter_mut()) {
        *d = f64::from(l) < below;
    }
    let mut mask = vec![false; w * h];
    let mut dark = 0_u64;
    for (y, (row, out)) in image
        .pixels()
        .chunks_exact(w)
        .zip(mask.chunks_exact_mut(w))
        .enumerate()
    {
        if y < my || y >= my + ih {
            continue;
        }
        for (o, &l) in out[mx..mx + iw].iter_mut().zip(&row[mx..mx + iw]) {
            *o = is_dark[usize::from(l)];
            dark += u64::from(*o);
        }
    }
    Some(DarkMask {
        mask,
        interior: total,
        dark,
        level,
    })
}

/// [`crate::blank`]'s margin band: the fraction of `length` rounded to whole
/// pixels; a negative or `NaN` fraction is no band.
fn margin_pixels(length: u32, fraction: f64) -> usize {
    if fraction.is_nan() || fraction <= 0.0 {
        return 0;
    }
    let pixels = (f64::from(length) * fraction)
        .round()
        .min(f64::from(length));
    // Lossless: a non-negative whole number no larger than `length`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let p = pixels as usize;
    p
}

/// What a pixel of a face is to the blank rule once creases are known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelClass {
    /// Not counted as dark by the blank rule (or outside its interior).
    Plain,
    /// Dark, and not explained by a crease: counted.
    Dark,
    /// Dark, and explained by a crease's shading: not counted.
    Crease,
}

/// The dark pixels of one face split into crease and the rest.
#[derive(Debug, Clone, PartialEq)]
pub struct Attribution {
    /// Pixels in the blank rule's interior.
    pub interior: u64,
    /// The interior's median level.
    pub level: u8,
    /// Dark pixels as the blank rule counts them.
    pub dark: u64,
    /// Of these, explained by a crease.
    pub crease: u64,
    /// Dark pixels inside a crease band (explained or not).
    pub band_dark: u64,
    /// Columns along a fold where the local shading was too dark for the
    /// crease (a line along the fold): nothing there is explained.
    pub vetoed_columns: u64,
    /// Candidate crease pixels given back to the count because they touch
    /// or lie near a mark that is not crease.
    pub protected: u64,
    /// What was measured of each fold modelled on this face.
    pub measures: Vec<CreaseMeasure>,
    width: u32,
    classes: Vec<PixelClass>,
    band: Vec<bool>,
}

impl Attribution {
    /// The dark pixels still counted: the blank rule's count without the
    /// crease's.
    #[must_use]
    pub fn remaining(&self) -> u64 {
        self.dark - self.crease
    }

    /// The remaining dark pixels over the interior: what the blank rule's
    /// dark fraction would be without the creases.
    #[must_use]
    pub fn remaining_fraction(&self) -> f64 {
        // Counts far below 2^52.
        #[allow(clippy::cast_precision_loss)]
        let f = self.remaining() as f64 / self.interior.max(1) as f64;
        f
    }

    /// Every pixel's class, row by row from the top, in the face's own
    /// frame.
    #[must_use]
    pub fn classes(&self) -> &[PixelClass] {
        &self.classes
    }

    /// Whether pixel index `i` (row by row) lies inside a crease band where
    /// crease may be explained.
    #[must_use]
    pub fn in_band(&self, i: usize) -> bool {
        self.band.get(i).copied().unwrap_or(false)
    }

    /// The class of pixel `(x, y)`; `Plain` outside the image.
    #[must_use]
    pub fn class(&self, x: u32, y: u32) -> PixelClass {
        if x >= self.width {
            return PixelClass::Plain;
        }
        let i = y as usize * self.width as usize + x as usize;
        self.classes.get(i).copied().unwrap_or(PixelClass::Plain)
    }
}

/// Split the dark pixels of `image` (the face `face` of a sheet, as scanned)
/// into those a crease of `folds` explains and the rest; `other` is the
/// sheet's other face as scanned, `dpi` the resolution of both, `params`
/// the blank rule's. See the module documentation for the rule.
#[must_use]
pub fn attribute(
    image: &GrayImage,
    other: &GrayImage,
    face: Face,
    folds: &[Fold],
    dpi: f64,
    params: &Params,
) -> Attribution {
    let (front, back) = match face {
        Face::Front => (image, other),
        Face::Back => (other, image),
    };
    let models = models(front, back, folds, dpi, params);
    finish(image, face, folds, &models, dpi, params, None)
}

/// [`attribute`] for both faces of a sheet at once (the shading models of
/// each fold are built once): the front's and the back's.
#[must_use]
pub fn attribute_sheet(
    front: &GrayImage,
    back: &GrayImage,
    folds: &[Fold],
    dpi: f64,
    params: &Params,
) -> (Attribution, Attribution) {
    attribute_sheet_explained(front, back, folds, dpi, params, [None, None])
}

/// [`attribute_sheet`] where other causes are known: `explained` holds, per
/// face (front, back), the face with the pixels another cause explains
/// lifted (scanner backing white), the same
/// size as the face. A dark pixel that is not dark there is explained by
/// that cause: it is never crease, and it is no mark (it neither makes its
/// dark group a mark nor protects the crease pixels near it). Every other
/// dark pixel that is not crease is a mark, as in [`attribute`].
#[must_use]
pub fn attribute_sheet_explained(
    front: &GrayImage,
    back: &GrayImage,
    folds: &[Fold],
    dpi: f64,
    params: &Params,
    explained: [Option<&GrayImage>; 2],
) -> (Attribution, Attribution) {
    let models = models(front, back, folds, dpi, params);
    (
        finish(
            front,
            Face::Front,
            folds,
            &models,
            dpi,
            params,
            explained[0],
        ),
        finish(back, Face::Back, folds, &models, dpi, params, explained[1]),
    )
}

/// Each fold's shading models of the front and the back (`None` where a
/// face cannot be modelled, or the faces differ in size).
fn models(
    front: &GrayImage,
    back: &GrayImage,
    folds: &[Fold],
    dpi: f64,
    params: &Params,
) -> Vec<[Option<Model>; 2]> {
    let same = front.width() == back.width() && front.height() == back.height() && dpi > 0.0;
    if !same {
        return folds.iter().map(|_| [None, None]).collect();
    }
    let scale = Bands::new(dpi);
    // Each face's least level the blank rule does not count as dark.
    let light = |image: &GrayImage| -> Option<u8> {
        let dm = dark_mask(image, params)?;
        let below = (f64::from(dm.level) * params.dark_ratio).ceil();
        // A level from 0 to 255.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let least = below.clamp(0.0, 255.0) as u8;
        Some(least)
    };
    let (lf, lb) = (light(front), light(back));
    folds
        .iter()
        .map(|fold| {
            let f = Plane::oriented(front, fold.axis, false);
            let b = Plane::oriented(back, fold.axis, true);
            [
                lf.and_then(|l| Model::build(&f, Face::Front, fold, scale, l)),
                lb.and_then(|l| Model::build(&b, Face::Back, fold, scale, l)),
            ]
        })
        .collect()
}

/// One face's attribution from the folds' models.
fn finish(
    image: &GrayImage,
    face: Face,
    folds: &[Fold],
    models: &[[Option<Model>; 2]],
    dpi: f64,
    params: &Params,
    explained: Option<&GrayImage>,
) -> Attribution {
    let (w, h) = (image.width(), image.height());
    let Some(dm) = dark_mask(image, params) else {
        return Attribution {
            interior: 0,
            level: 0,
            dark: 0,
            crease: 0,
            band_dark: 0,
            vetoed_columns: 0,
            protected: 0,
            measures: Vec::new(),
            width: w,
            classes: vec![PixelClass::Plain; w as usize * h as usize],
            band: Vec::new(),
        };
    };
    let mut marks = Marks {
        candidate: vec![false; dm.mask.len()],
        band: vec![false; dm.mask.len()],
        vetoed_columns: 0,
        measures: Vec::new(),
    };
    let (mine, theirs) = match face {
        Face::Front => (0, 1),
        Face::Back => (1, 0),
    };
    for (fold, pair) in folds.iter().zip(models) {
        let Some(m_this) = &pair[mine] else {
            continue;
        };
        m_this.mark_candidates(
            pair[theirs].as_ref(),
            fold,
            face,
            &dm,
            w as usize,
            &mut marks,
        );
    }
    let Marks {
        mut candidate,
        band,
        vetoed_columns,
        measures,
    } = marks;
    // Dark pixels another cause explains: not dark once it is lifted.
    let below = f64::from(dm.level) * params.dark_ratio;
    let other = explained
        .filter(|e| e.width() == w && e.height() == h)
        .map(|e| -> Vec<bool> {
            dm.mask
                .iter()
                .zip(e.pixels())
                .map(|(&d, &l)| d && f64::from(l) >= below)
                .collect()
        });
    if let Some(other) = &other {
        for (c, &o) in candidate.iter_mut().zip(other) {
            *c &= !o;
        }
    }
    let protected = protect(
        &mut candidate,
        &dm.mask,
        other.as_deref(),
        w as usize,
        h as usize,
        dpi,
    );
    let mut crease = 0;
    let mut band_dark = 0;
    let classes = dm
        .mask
        .iter()
        .zip(&candidate)
        .zip(&band)
        .map(|((&d, &c), &b)| {
            band_dark += u64::from(d && b);
            match (d, c) {
                (true, true) => {
                    crease += 1;
                    PixelClass::Crease
                }
                (true, false) => PixelClass::Dark,
                _ => PixelClass::Plain,
            }
        })
        .collect();
    Attribution {
        interior: dm.interior,
        level: dm.level,
        dark: dm.dark,
        crease,
        band_dark,
        vetoed_columns,
        protected,
        measures,
        width: w,
        classes,
        band,
    }
}

/// What the folds of a face mark, pixel by pixel in the face's own frame.
struct Marks {
    /// Dark pixels a crease explains (before the protection of marks).
    candidate: Vec<bool>,
    /// Pixels inside a crease band at a column where crease may be
    /// explained.
    band: Vec<bool>,
    vetoed_columns: u64,
    measures: Vec<CreaseMeasure>,
}

/// Lengths of the attribution at one resolution, in pixels.
#[derive(Clone, Copy, Debug)]
struct Bands {
    per_mm: f64,
    /// Offsets from the trace sampled each side.
    reach: isize,
    /// Outer offsets taken as the plain paper beyond the crease.
    flank: isize,
    /// The widest band half-width.
    band_max: isize,
    /// Half-length along the fold of the smoothing window.
    along: usize,
    /// Slack added to each side of the measured band.
    slack: isize,
    /// How far a column's crease may lie from the fitted trace.
    shift: isize,
}

impl Bands {
    fn new(dpi: f64) -> Self {
        let per_mm = dpi / 25.4;
        // Small positive lengths.
        #[allow(clippy::cast_possible_truncation)]
        let px = |mm: f64| (mm * per_mm).round().max(1.0) as isize;
        #[allow(clippy::cast_sign_loss)]
        let along = px(ALONG_MM) as usize;
        Self {
            per_mm,
            reach: px(BAND_MAX_MM + FLANK_MM),
            flank: px(FLANK_MM),
            band_max: px(BAND_MAX_MM),
            along,
            slack: px(BAND_SLACK_MM),
            shift: px(SHIFT_MM),
        }
    }
}

/// The widest a crease band reaches from the trace, each side.
pub(crate) const BAND_MAX_MM: f64 = 3.0;
/// The plain paper beyond the band, each side, whose level the band's
/// depth is measured from.
pub(crate) const FLANK_MM: f64 = 1.5;
/// Slack added to the measured band each side (trace and registration).
pub(crate) const BAND_SLACK_MM: f64 = 0.2;
/// How far a column's crease may lie from the fitted trace (matched per
/// column, smoothed along the fold).
pub(crate) const SHIFT_MM: f64 = 1.2;
/// Matching passes that follow the crease column by column.
pub(crate) const ALIGN_PASSES: usize = 2;
/// The least depth, in levels, of the crease's mean cross-section under
/// its flank for an offset to be in the band.
pub(crate) const BAND_DEPTH: u8 = 3;
/// Half-length along the fold over which the crease's shading is smoothed.
pub(crate) const ALONG_MM: f64 = 4.0;
/// A dark pixel is crease when it is at most this many robust standard
/// deviations of the band's texture under the smoothed shading ...
pub(crate) const TEXTURE_K: f64 = 3.5;
/// ... and never more than this many levels (nor less than the floor).
pub(crate) const TEXTURE_MAX: f64 = 24.0;
/// The floor of that allowance.
pub(crate) const TEXTURE_MIN: f64 = 8.0;
/// How much darker than the whole fold's cross-section the local smoothed
/// shading may be (beyond what the other face also shows) before the
/// column is taken for a line along the fold: robust deviations ...
pub(crate) const DEVIATION_K: f64 = 4.0;
/// ... within these bounds, in levels.
pub(crate) const DEVIATION_MIN: f64 = 8.0;
/// Upper bound of the allowed deviation.
pub(crate) const DEVIATION_MAX: f64 = 20.0;
/// Each level by which the other face's crease departs from its own
/// cross-section at a column (either way) excuses this many levels of
/// departure on this face (show-through of ink reaches a quarter of it at
/// most).
pub(crate) const COUNTERPART_K: f64 = 1.5;
/// A band whose smoothed darkest level is under this share of the paper
/// beside the fold is print along the fold, not a crease's shading (the
/// deepest crease shading measured, smoothed, stays above it).
pub(crate) const PRINT_RATIO: f64 = 0.6;
/// Candidate crease pixels within this distance of a dark pixel that is not
/// crease are given back to the count.
pub(crate) const HALO_MM: f64 = 0.5;
/// A dark group longer than this is a line, not the dashes of a crease
/// (measured 1 to 5 mm), and is never explained as a whole.
pub(crate) const LINE_MM: f64 = 25.0;
/// The quantile over the fold's columns whose cross-section shows the line
/// of a crease's dashes.
pub(crate) const DASH_QUANTILE: f64 = 0.1;

/// One face's samples about a fold's trace.
struct Model {
    w: usize,
    reach: isize,
    /// Columns whose whole sample column lies in the image and in a
    /// supported section.
    allowed: Vec<bool>,
    /// The trace's row in each column.
    rows: Vec<isize>,
    /// Levels at offsets `-reach..=reach` (row `d + reach`) in each column.
    grid: Vec<u8>,
    /// The same smoothed along the fold (running median).
    smooth: Vec<u8>,
    /// The running median of the pixels the blank rule does not count as
    /// dark (255 where the window has none): where it lies further above
    /// the smoothed shading than the allowance, the dark pixels made that
    /// shading themselves (a line along the fold covering most of it, a
    /// dashed rule) and none is crease.
    unmarked: Vec<u8>,
    /// Band offsets `lo..=hi`.
    band: (isize, isize),
    /// Per column, how much darker the local smoothed shading is in the
    /// band than the cross-section (largest over the band); `NaN` where not
    /// allowed.
    deviation: Vec<f32>,
    /// Per column, whether the local smoothed band stays above the ink
    /// floor (shading of paper, not print).
    shaded: Vec<bool>,
    per_mm: f64,
    /// The lighter flank's level.
    paper: u8,
    /// The cross-section's darkest level in the band.
    typical: u8,
}

impl Model {
    /// `light`: the least level the blank rule does not count as dark on
    /// this face.
    fn build(plane: &Plane, face: Face, fold: &Fold, b: Bands, light: u8) -> Option<Self> {
        let (w, h) = (plane.w, plane.h);
        #[allow(clippy::cast_precision_loss)]
        let (wf, hf) = (w as f64, h as f64);
        let mut allowed = vec![false; w];
        let mut rows = vec![0_isize; w];
        // Samples reach `reach + shift` about a row that is itself within
        // `shift` of the trace.
        let outer = b.reach + b.shift;
        let margin = outer + b.shift;
        for x in 0..w {
            #[allow(clippy::cast_precision_loss)]
            let t = (x as f64 + 0.5) / wf;
            // Along the fold's whole extent: a section between two that
            // support it lies on the same crease (its lighting step may be
            // hidden by print); each column is judged on its own below.
            if t < fold.extent.0 || t >= fold.extent.1 {
                continue;
            }
            #[allow(clippy::cast_possible_truncation)]
            let yc = (fold.trace(face, t) * hf).floor() as isize;
            // Rows fit in isize.
            #[allow(clippy::cast_possible_wrap)]
            if yc - margin < 0 || yc + margin >= h as isize {
                continue;
            }
            allowed[x] = true;
            rows[x] = yc;
        }
        let cols: Vec<usize> = (0..w).filter(|&x| allowed[x]).collect();
        if cols.len() < 2 * b.along {
            return None;
        }
        let fitted = rows.clone();
        // Follow the crease column by column: the fitted trace is a smooth
        // curve through ten sections, the crease wanders about it by a
        // pixel or two. Each column's smoothed cross-section is matched to
        // the fold's, and the shifts are smoothed along the fold.
        for _ in 0..ALIGN_PASSES {
            let grid = sample(plane, &rows, &cols, outer);
            let smooth = running_median(&grid, &cols, w, b.along, 0);
            let profile = column_median(&grid, &cols, w);
            let shifts: Vec<isize> = cols
                .iter()
                .map(|&x| best_shift(&smooth, &profile, x, w, b.reach, b.shift))
                .collect();
            let mut buf: Vec<isize> = Vec::new();
            let (mut lo, mut hi) = (0_usize, 0_usize);
            let mut smoothed = vec![0_isize; cols.len()];
            for (k, &x) in cols.iter().enumerate() {
                while cols[lo] + b.along < x {
                    lo += 1;
                }
                while hi < cols.len() && cols[hi] <= x + b.along {
                    hi += 1;
                }
                buf.clear();
                buf.extend_from_slice(&shifts[lo..hi]);
                let mid = buf.len() / 2;
                smoothed[k] = *buf.select_nth_unstable(mid).1;
            }
            // In all, a column moves at most `shift` from the trace, so
            // every sample stays inside the margin checked above.
            for (k, &x) in cols.iter().enumerate() {
                rows[x] = (rows[x] + smoothed[k]).clamp(fitted[x] - b.shift, fitted[x] + b.shift);
            }
        }
        let grid = sample(plane, &rows, &cols, b.reach);
        let smooth = running_median(&grid, &cols, w, b.along, 0);
        let unmarked = running_median(&grid, &cols, w, b.along, light);
        let profile = column_median(&grid, &cols, w);
        // The band holds the crease's broad shading (the median
        // cross-section) and the line of its sparse dark dashes (the lower
        // decile's, which the median does not see).
        let (shading, paper) = band(&profile, b);
        let (dashes, _) = band(&column_quantile(&grid, &cols, w, DASH_QUANTILE), b);
        let band = (shading.0.min(dashes.0), shading.1.max(dashes.1));
        // The darkest point of the local smoothed cross-section against the
        // darkest point of the fold's: a comparison of depths that a trace
        // wandering by a pixel or two does not change.
        #[allow(clippy::cast_sign_loss)]
        let offsets = || (band.0 + b.reach) as usize..=(band.1 + b.reach) as usize;
        let typical = offsets().map(|di| profile[di]).min().unwrap_or(0);
        // Print floor: a smoothed band this dark is print along the fold,
        // not shading.
        // A level times a ratio under 1.
        #[allow(clippy::cast_possible_truncation)]
        let floor = (f64::from(paper) * PRINT_RATIO) as f32;
        let mut deviation = vec![f32::NAN; w];
        let mut shaded = vec![false; w];
        for &x in &cols {
            let local = offsets().map(|di| smooth[di * w + x]).min().unwrap_or(0);
            deviation[x] = f32::from(typical) - f32::from(local);
            shaded[x] = f32::from(local) >= floor;
        }
        Some(Self {
            w,
            reach: b.reach,
            allowed,
            rows,
            grid,
            smooth,
            unmarked,
            band,
            deviation,
            shaded,
            per_mm: b.per_mm,
            paper,
            typical,
        })
    }

    /// How much darker this face is at column `x`, offset `d`, than its
    /// smoothed shading at the darkest of the offsets `d - 1..=d + 1`
    /// (negative: lighter), and how much lighter the shading of the pixels
    /// not counted dark ([`Model::unmarked`]) is there than that smoothed
    /// shading (how far dark pixels pulled it). The pixel of slack follows
    /// a crease whose core falls between rows: as a slanted core steps from
    /// row to row, a fixed offset samples its centre and then its edge.
    /// `None` outside the samples.
    fn excess(&self, x: isize, d: isize) -> Option<(f32, f32)> {
        // Columns fit in isize.
        #[allow(clippy::cast_possible_wrap)]
        if x < 0 || x >= self.w as isize || d.abs() > self.reach {
            return None;
        }
        #[allow(clippy::cast_sign_loss)]
        let xu = x as usize;
        if !self.allowed[xu] {
            return None;
        }
        #[allow(clippy::cast_sign_loss)]
        let at = |d: isize| (d + self.reach) as usize * self.w + xu;
        let darkest = |plane: &[u8]| {
            (d - 1..=d + 1)
                .filter(|o| o.abs() <= self.reach)
                .map(|o| plane[at(o)])
                .min()
                .unwrap_or(0)
        };
        let (shade, unmarked) = (darkest(&self.smooth), darkest(&self.unmarked));
        Some((
            f32::from(shade) - f32::from(self.grid[at(d)]),
            f32::from(unmarked) - f32::from(shade),
        ))
    }

    /// Mark this face's crease candidates and band.
    fn mark_candidates(
        &self,
        other: Option<&Model>,
        fold: &Fold,
        face: Face,
        dm: &DarkMask,
        raw_w: usize,
        marks: &mut Marks,
    ) {
        let w = self.w;
        let cols: Vec<usize> = (0..w).filter(|&x| self.allowed[x]).collect();
        // Texture of the band about the smoothed shading.
        let mut resid: Vec<f32> = Vec::new();
        for &x in &cols {
            for d in self.band.0..=self.band.1 {
                #[allow(clippy::cast_sign_loss)]
                let i = (d + self.reach) as usize * w + x;
                resid.push(f32::from(self.smooth[i]) - f32::from(self.grid[i]));
            }
        }
        let sigma = robust_sigma(&mut resid);
        let allowance = (TEXTURE_K * sigma).clamp(TEXTURE_MIN, TEXTURE_MAX);
        // Spread of the deviation along the fold.
        let mut devs: Vec<f32> = cols.iter().map(|&x| self.deviation[x]).collect();
        let dev_sigma = robust_sigma(&mut devs);
        let dev_allow = (DEVIATION_K * dev_sigma).clamp(DEVIATION_MIN, DEVIATION_MAX);
        // Offsets are a few pixels.
        #[allow(clippy::cast_precision_loss)]
        let mm = |d: isize| d as f64 / self.per_mm;
        let vetoed_before = marks.vetoed_columns;
        let mirror = face == Face::Back;
        for &x in &cols {
            // A crease deeper here than along the rest of the fold is
            // deeper (or lighter) on the other face too; a line drawn along
            // it is not, and the other face's print is no witness.
            let theirs = other
                .and_then(|o| {
                    (o.allowed[x] && o.shaded[x]).then(|| f64::from(o.deviation[x]).abs())
                })
                .unwrap_or(0.0);
            if !self.shaded[x] || f64::from(self.deviation[x]) > dev_allow + COUNTERPART_K * theirs
            {
                marks.vetoed_columns += 1;
                continue;
            }
            // Columns fit in isize.
            #[allow(clippy::cast_possible_wrap)]
            let xi = x as isize;
            for d in self.band.0..=self.band.1 {
                #[allow(clippy::cast_sign_loss)]
                let y = (self.rows[x] + d) as usize;
                let raw = super::plane::raw_index(fold.axis, mirror, (x, y), raw_w);
                marks.band[raw] = true;
                if !dm.mask[raw] {
                    continue;
                }
                let Some((e, pulled)) = self.excess(xi, d) else {
                    continue;
                };
                // Darker than the smooth shading allows: a mark, or a dash
                // of the crease that cannot be told from one; counted. So
                // is a pixel whose shading the dark pixels themselves made
                // (the pixels not counted dark lie further above it than
                // the allowance: a line along the fold covering most of
                // it).
                if f64::from(e) <= allowance && f64::from(pulled) <= allowance {
                    marks.candidate[raw] = true;
                }
            }
        }
        marks.measures.push(CreaseMeasure {
            position: fold.position,
            band_mm: (mm(self.band.0), mm(self.band.1)),
            depth: f64::from(self.paper.saturating_sub(self.typical)),
            texture_sigma: sigma,
            allowance,
            deviation_allowance: dev_allow,
            columns: cols.len(),
            vetoed_columns: marks.vetoed_columns - vetoed_before,
        });
    }
}

/// What the attribution measured of one fold on one face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CreaseMeasure {
    /// The fold's [`Fold::position`].
    pub position: f64,
    /// The crease band, offsets from the followed crease in mm (before,
    /// after; negative is toward lower rows of the turned frame).
    pub band_mm: (f64, f64),
    /// The cross-section's deepest point under the lighter flank, levels.
    pub depth: f64,
    /// Robust standard deviation of the band's levels about the smoothed
    /// shading (paper texture and compression noise), levels.
    pub texture_sigma: f64,
    /// How much darker than the smoothed shading a pixel may be and still
    /// be crease, levels.
    pub allowance: f64,
    /// How much darker than the fold's cross-section the local shading may
    /// be without the other face's counterpart, levels.
    pub deviation_allowance: f64,
    /// Columns along the fold judged.
    pub columns: usize,
    /// Of these, vetoed (line along the fold, or print).
    pub vetoed_columns: u64,
}

/// The levels at offsets `-reach..=reach` about `rows` in the columns
/// `cols` (row `d + reach` of a `w`-wide grid).
fn sample(plane: &Plane, rows: &[isize], cols: &[usize], reach: isize) -> Vec<u8> {
    let w = plane.w;
    // Small: offsets of a few millimetres.
    #[allow(clippy::cast_sign_loss)]
    let n = (2 * reach + 1) as usize;
    let mut grid = vec![0_u8; n * w];
    for (d, out) in grid.chunks_exact_mut(w).enumerate() {
        // Small offsets.
        #[allow(clippy::cast_possible_wrap)]
        let off = d as isize - reach;
        for &x in cols {
            #[allow(clippy::cast_sign_loss)]
            let y = (rows[x] + off) as usize;
            out[x] = plane.px[y * w + x];
        }
    }
    grid
}

/// Each grid row's running median over the columns `cols` within `along` of
/// each column (columns not in `cols` are skipped), leaving out values
/// under `least` (255 where the window holds none other).
fn running_median(grid: &[u8], cols: &[usize], w: usize, along: usize, least: u8) -> Vec<u8> {
    let mut smooth = vec![0_u8; grid.len()];
    let least = usize::from(least);
    for (row, out) in grid.chunks_exact(w).zip(smooth.chunks_exact_mut(w)) {
        // A histogram of the window and its median, moved a step at a time.
        let mut hist = [0_u32; 256];
        let mut n = 0_u32;
        let (mut lo, mut hi) = (0_usize, 0_usize);
        let mut med = 0_usize;
        // Values in the window under `med`.
        let mut under = 0_u32;
        for &x in cols {
            while hi < cols.len() && cols[hi] <= x + along {
                let v = usize::from(row[cols[hi]]);
                if v >= least {
                    hist[v] += 1;
                    n += 1;
                    if v < med {
                        under += 1;
                    }
                }
                hi += 1;
            }
            while cols[lo] + along < x {
                let v = usize::from(row[cols[lo]]);
                if v >= least {
                    hist[v] -= 1;
                    n -= 1;
                    if v < med {
                        under -= 1;
                    }
                }
                lo += 1;
            }
            if n == 0 {
                out[x] = u8::MAX;
                continue;
            }
            // The median is the value at rank `n / 2` of the sorted window
            // (as [`quantile`] at 0.5 takes it): the least level with more
            // than that many values at or under it.
            let rank = n / 2;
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
            let m = med as u8;
            out[x] = m;
        }
    }
    smooth
}

/// Each grid row's median over the columns `cols`.
fn column_median(grid: &[u8], cols: &[usize], w: usize) -> Vec<u8> {
    column_quantile(grid, cols, w, 0.5)
}

/// Each grid row's `q` quantile over the columns `cols`.
fn column_quantile(grid: &[u8], cols: &[usize], w: usize, q: f64) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::with_capacity(cols.len());
    grid.chunks_exact(w)
        .map(|row| {
            buf.clear();
            buf.extend(cols.iter().map(|&x| row[x]));
            quantile(&mut buf, q)
        })
        .collect()
}

/// The shift, within `shift` rows, that best lays column `x` of a smoothed
/// grid (offsets `-(reach + shift)..`) over the cross-section `profile`
/// (same offsets): least sum of absolute differences over `-reach..=reach`.
fn best_shift(
    smooth: &[u8],
    profile: &[u8],
    x: usize,
    w: usize,
    reach: isize,
    shift: isize,
) -> isize {
    let outer = reach + shift;
    let mut best = (u32::MAX, 0_isize);
    for s in -shift..=shift {
        let mut sad = 0_u32;
        for d in -reach..=reach {
            #[allow(clippy::cast_sign_loss)]
            let a = smooth[(d + s + outer) as usize * w + x];
            #[allow(clippy::cast_sign_loss)]
            let p = profile[(d + outer) as usize];
            sad += u32::from(a.abs_diff(p));
        }
        if sad < best.0 || (sad == best.0 && s.abs() < best.1.abs()) {
            best = (sad, s);
        }
    }
    best.1
}

/// The band of a cross-section: the offsets about its darkest point, within
/// the widest band, where it lies at least [`BAND_DEPTH`] under the plain
/// paper on that side, widened by the slack; and the lighter flank's level.
fn band(profile: &[u8], b: Bands) -> ((isize, isize), u8) {
    let r = b.reach;
    #[allow(clippy::cast_sign_loss)]
    let at = |d: isize| profile[(d + r) as usize];
    #[allow(clippy::cast_sign_loss)]
    let flank = |range: std::ops::RangeInclusive<isize>| {
        let mut v: Vec<u8> = range.map(at).collect();
        quantile(&mut v, 0.5)
    };
    let before = flank(-r..=-r + b.flank - 1);
    let after = flank(r - b.flank + 1..=r);
    let core = (-b.band_max..=b.band_max)
        .min_by_key(|&d| (at(d), d.abs()))
        .unwrap_or(0);
    let deep = |d: isize| {
        let paper = if d < core { before } else { after };
        paper.saturating_sub(at(d)) >= BAND_DEPTH
    };
    let (mut lo, mut hi) = (core, core);
    while lo > -b.band_max && deep(lo - 1) {
        lo -= 1;
    }
    while hi < b.band_max && deep(hi + 1) {
        hi += 1;
    }
    (
        (
            (lo - b.slack).max(-b.band_max),
            (hi + b.slack).min(b.band_max),
        ),
        before.max(after),
    )
}

/// 1.4826 times the median absolute deviation from the median.
fn robust_sigma(v: &mut [f32]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let m = super::plane::median_f32(v);
    for x in v.iter_mut() {
        *x = (*x - m).abs();
    }
    f64::from(super::plane::median_f32(v)) * 1.4826
}

/// Give back to the count every candidate whose dark group holds a pixel
/// that is not a candidate (a stroke crossing the band, text touching it),
/// or that lies within [`HALO_MM`] of such a pixel; returns how many. A
/// dark pixel another cause explains (`other`) joins groups but is no mark.
#[allow(clippy::many_single_char_names)] // pixel coordinates
fn protect(
    candidate: &mut [bool],
    dark: &[bool],
    other: Option<&[bool]>,
    w: usize,
    h: usize,
    dpi: f64,
) -> u64 {
    let explained = |i: usize| other.is_some_and(|o| o[i]);
    let per_mm = dpi / 25.4;
    // Small positive lengths.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let halo = (HALO_MM * per_mm).round().max(1.0) as usize;
    // Small positive length.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let line = (LINE_MM * per_mm).round() as usize;
    let mut seen = vec![false; dark.len()];
    let mut stack: Vec<usize> = Vec::new();
    let mut group: Vec<usize> = Vec::new();
    let mut given_back = 0;
    let starts: Vec<usize> = (0..candidate.len()).filter(|&i| candidate[i]).collect();
    // Groups: any non-candidate member that no other cause explains, or a
    // length of a line, makes the whole group a mark.
    for &start in &starts {
        if seen[start] {
            continue;
        }
        group.clear();
        stack.clear();
        stack.push(start);
        seen[start] = true;
        let mut mark = false;
        let (mut x0, mut x1, mut y0, mut y1) = (w, 0, h, 0);
        while let Some(i) = stack.pop() {
            group.push(i);
            mark |= !candidate[i] && !explained(i);
            let (x, y) = (i % w, i / w);
            (x0, x1, y0, y1) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y));
            mark |= x1 - x0 > line || y1 - y0 > line;
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let j = ny * w + nx;
                    if dark[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        if mark {
            for &i in &group {
                if candidate[i] {
                    candidate[i] = false;
                    given_back += 1;
                }
            }
        }
    }
    // Halo: a candidate near a dark pixel that is not a candidate.
    let near: Vec<usize> = (0..candidate.len())
        .filter(|&i| candidate[i])
        .filter(|&i| {
            let (x, y) = (i % w, i / w);
            (y.saturating_sub(halo)..=(y + halo).min(h - 1)).any(|ny| {
                let row = &dark[ny * w..(ny + 1) * w];
                let cand = &candidate[ny * w..(ny + 1) * w];
                (x.saturating_sub(halo)..=(x + halo).min(w - 1))
                    .any(|nx| row[nx] && !cand[nx] && !explained(ny * w + nx))
            })
        })
        .collect();
    for i in near {
        candidate[i] = false;
        given_back += 1;
    }
    given_back
}
