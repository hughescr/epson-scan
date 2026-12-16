//! Finding folds from the lighting of both faces.
//!
//! See the module documentation of [`crate::folds`] for the rule.

use super::plane::{Plane, Profiles, median_f32, quantile, sliding_median};
use super::{Axis, FaceShading, Fold, SectionSupport};
use crate::blank;

/// Sections across the paper in which a fold's lighting is measured.
pub(crate) const SECTIONS: usize = 10;

/// Lengths of the search at one resolution, in pixels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scale {
    /// Pixels a millimetre.
    pub per_mm: f64,
    /// Rows left out on each side of a candidate line (the crease core).
    pub gap: usize,
    /// Rows of each flank whose median is compared.
    pub window: usize,
    /// The largest registration difference between the faces, along the
    /// normal.
    pub register: usize,
    /// How far a section's crease may lie from the straight line.
    pub track: usize,
    /// The least distance between two folds of one axis.
    pub separation: usize,
}

impl Scale {
    pub fn new(dpi: f64) -> Self {
        let per_mm = dpi / 25.4;
        let px = |mm: f64| -> usize {
            // Small positive lengths.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let p = (mm * per_mm).round().max(1.0) as usize;
            p
        };
        Self {
            per_mm,
            gap: px(GAP_MM),
            window: px(WINDOW_MM),
            register: px(REGISTER_MM),
            track: px(TRACK_MM),
            separation: px(SEPARATION_MM),
        }
    }
}

/// Rows of the crease core left out of the lighting comparison, each side.
pub(crate) const GAP_MM: f64 = 1.0;
/// Flank length whose median gives the paper's lighting on each side.
pub(crate) const WINDOW_MM: f64 = 3.0;
/// Registration of the two faces along the normal: within 10 scan pixels at
/// 300 dpi.
pub(crate) const REGISTER_MM: f64 = 0.85;
/// How far a section's crease may leave the best straight line (bow).
pub(crate) const TRACK_MM: f64 = 2.0;
/// Two folds of one axis lie at least this far apart.
pub(crate) const SEPARATION_MM: f64 = 15.0;
/// The steepest fold sought: 3 degrees off the axis.
pub(crate) const MAX_SLOPE: f64 = 0.0524;
/// The least lighting step, in levels, on each face for a section to support
/// a fold.
pub(crate) const MIN_STEP: f32 = 4.0;
/// The least median, over its supporting sections, of the weaker face's
/// step for a fold.
pub(crate) const MIN_FOLD_STEP: f32 = 8.0;
/// The least number of supporting sections.
pub(crate) const MIN_SUPPORT: usize = 7;
/// The least share of the usable sections that must support a fold.
pub(crate) const MIN_SUPPORT_SHARE: f64 = 0.8;
/// How far a section's crease may lie from the fitted trace and still
/// support it.
pub(crate) const FIT_TOLERANCE_MM: f64 = 0.8;
/// At most this many candidate lines are followed per axis.
pub(crate) const MAX_ATTEMPTS: usize = 48;
/// At most this many folds per axis.
pub(crate) const MAX_FOLDS: usize = 4;
/// The weaker face's step must be at least this share of the stronger's: a
/// printed band's show-through gives the other face a step of a tenth to a
/// quarter of the print face's.
pub(crate) const MIN_STEP_RATIO: f32 = 0.3;

/// Steps measured on one face: for each section and row, the median level of
/// the flank after the row minus that before, leaving out the core; `NaN`
/// where a flank is not plain paper (print, backing, the frame's end).
pub(crate) struct Steps {
    pub h: usize,
    pub step: Vec<f32>,
    /// Core level minus the mean of the two flanks (negative: a shadow).
    pub dip: Vec<f32>,
}

impl Steps {
    #[allow(clippy::many_single_char_names)] // rows, sections, gap and window
    fn measure(profiles: &Profiles, floor: f32, scale: Scale) -> Self {
        let h = profiles.h;
        let n = profiles.bounds.len();
        let mut step = vec![f32::NAN; n * h];
        let mut dip = vec![f32::NAN; n * h];
        let (g, w) = (scale.gap, scale.window);
        // Running count of rows under the floor, for the share of ink in
        // a flank.
        let mut inked = vec![0_usize; h + 1];
        for s in 0..n {
            let p = profiles.section(s);
            if h < 2 * (g + w) {
                break;
            }
            // `med[i]` is the median of `p[i..i + w]`.
            let med = sliding_median(p, w);
            for (i, &l) in p.iter().enumerate() {
                inked[i + 1] = inked[i] + usize::from(f32::from(l) < floor);
            }
            // A flank must be mostly paper: a thin rule in it is allowed
            // (the median ignores it), a printed band is not.
            let mostly_ink = |a: usize| (inked[a + w] - inked[a]) * 4 > w;
            for y in (g + w)..h - (g + w) {
                let (a0, b0) = (y + 1 - g - w, y + g);
                if mostly_ink(a0) || mostly_ink(b0) {
                    continue;
                }
                let before = f32::from(med[a0]);
                let after = f32::from(med[b0]);
                if before < floor || after < floor {
                    continue;
                }
                step[s * h + y] = after - before;
                // The core's largest departure, either way, from the straight
                // line between the two flanks' levels: a shadow (valley) or
                // a highlight (ridge) on top of the step.
                let mut extreme = 0_f32;
                for (k, &l) in p[y + 1 - g..y + g].iter().enumerate() {
                    // Small offsets.
                    #[allow(clippy::cast_precision_loss)]
                    let f = (k + 1) as f32 / (2 * g) as f32;
                    let dev = f32::from(l) - (before + (after - before) * f);
                    if dev.abs() > extreme.abs() {
                        extreme = dev;
                    }
                }
                dip[s * h + y] = extreme;
            }
        }
        Self { h, step, dip }
    }

    fn at(&self, s: usize, y: isize) -> f32 {
        usize::try_from(y)
            .ok()
            .filter(|&y| y < self.h)
            .map_or(f32::NAN, |y| self.step[s * self.h + y])
    }
}

/// Joint evidence of both faces for each section and row: the weaker face's
/// step where both step the same way and are comparable, with the back's
/// registration offset that gave it.
struct Joint {
    h: usize,
    value: Vec<f32>,
    offset: Vec<i8>,
}

impl Joint {
    #[allow(clippy::many_single_char_names)] // rows, sections and offsets
    fn measure(front: &Steps, back: &Steps, n: usize, register: usize) -> Self {
        let h = front.h;
        let mut value = vec![0_f32; n * h];
        let mut offset = vec![0_i8; n * h];
        // Small: millimetres at scan resolutions.
        #[allow(clippy::cast_possible_wrap)]
        let r = register as isize;
        for s in 0..n {
            for y in 0..h {
                let f = front.step[s * h + y];
                if f.is_nan() || f.abs() < MIN_STEP {
                    continue;
                }
                // The joint value at each registration offset.
                let joint_at = |d: isize| -> f32 {
                    // Rows fit in isize.
                    #[allow(clippy::cast_possible_wrap)]
                    let b = back.at(s, y as isize + d);
                    if b.is_nan() || b.abs() < MIN_STEP || b.signum() != f.signum() {
                        return 0.0;
                    }
                    let (lo, hi) = if f.abs() < b.abs() {
                        (f.abs(), b.abs())
                    } else {
                        (b.abs(), f.abs())
                    };
                    if lo < MIN_STEP_RATIO * hi { 0.0 } else { lo }
                };
                let best = (-r..=r).map(joint_at).fold(0_f32, f32::max);
                // A step answers alike over a plateau of offsets: take the
                // middle of the offsets within half a level of the best.
                let near: Vec<isize> = (-r..=r)
                    .filter(|&d| best > 0.0 && joint_at(d) >= best - 0.5)
                    .collect();
                let best_d = near.get(near.len() / 2).copied().unwrap_or(0);
                value[s * h + y] = best;
                // Within the registration bound, far inside i8.
                #[allow(clippy::cast_possible_truncation)]
                let d8 = best_d as i8;
                offset[s * h + y] = d8;
            }
        }
        Self { h, value, offset }
    }

    fn at(&self, s: usize, y: isize) -> f32 {
        usize::try_from(y)
            .ok()
            .filter(|&y| y < self.h)
            .map_or(0.0, |y| self.value[s * self.h + y])
    }
}

/// The folds of one axis on the turned faces (the back already mirrored).
#[allow(clippy::too_many_lines)] // one search, step by step
pub(crate) fn detect_axis(front: &Plane, back: &Plane, dpi: f64, axis: Axis) -> Vec<Fold> {
    let scale = Scale::new(dpi);
    let Some((x0, x1)) = paper_columns(front, back, scale) else {
        return Vec::new();
    };
    let bounds: Vec<(usize, usize)> = (0..SECTIONS)
        .map(|s| {
            (
                x0 + (x1 - x0) * s / SECTIONS,
                x0 + (x1 - x0) * (s + 1) / SECTIONS,
            )
        })
        .collect();
    let pf = Profiles::measure(front, &bounds);
    let pb = Profiles::measure(back, &bounds);
    let sf = Steps::measure(&pf, paper_floor(&pf), scale);
    let sb = Steps::measure(&pb, paper_floor(&pb), scale);
    let joint = Joint::measure(&sf, &sb, SECTIONS, scale.register);

    let centres: Vec<f64> = (0..SECTIONS).map(|s| pf.centre(s)).collect();
    let xc = f64::midpoint(centres[0], centres[SECTIONS - 1]);
    let half = centres[SECTIONS - 1] - xc;
    let h = front.h;

    // Every straight line (centre row, slope) scored by the number of
    // sections where both faces step within a row of it.
    // The slope steps move the end sections by one row.
    // Small: a few dozen rows.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let k_max = (MAX_SLOPE * half).ceil() as isize;
    let mut taken: Vec<(f64, f64)> = Vec::new();
    let mut folds = Vec::new();
    // Candidate lines, best first.
    let mut candidates: Vec<(usize, f32, isize, isize)> = Vec::new();
    // Rows fit in isize.
    #[allow(clippy::cast_possible_wrap)]
    let hi = h as isize;
    // The joint evidence within a row of each row, and each slope's row
    // offset in each section, computed once.
    let wide: Vec<f32> = (0..SECTIONS)
        .flat_map(|s| {
            let joint = &joint;
            (0..hi).map(move |y| {
                joint
                    .at(s, y - 1)
                    .max(joint.at(s, y))
                    .max(joint.at(s, y + 1))
            })
        })
        .collect();
    let offs: Vec<Vec<isize>> = (-k_max..=k_max)
        .map(|k| {
            #[allow(clippy::cast_precision_loss)]
            let m = k as f64 / half;
            centres
                .iter()
                // Rounded row offset of the line in this section.
                .map(|&cx| {
                    #[allow(clippy::cast_possible_truncation)]
                    let o = (m * (cx - xc)).round() as isize;
                    o
                })
                .collect()
        })
        .collect();
    for y0 in 0..hi {
        for (k, off) in (-k_max..=k_max).zip(&offs) {
            let mut count = 0;
            let mut sum = 0.0;
            for (s, &o) in off.iter().enumerate() {
                let y = y0 + o;
                if y < 0 || y >= hi {
                    continue;
                }
                #[allow(clippy::cast_sign_loss)]
                let v = wide[s * h + y as usize];
                if v >= MIN_STEP {
                    count += 1;
                    sum += v;
                }
            }
            if count >= MIN_SUPPORT {
                candidates.push((count, sum, y0, k));
            }
        }
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)));
    let mut tried: Vec<(isize, isize)> = Vec::new();
    for &(_, _, y0, k) in &candidates {
        if folds.len() >= MAX_FOLDS || tried.len() >= MAX_ATTEMPTS {
            break;
        }
        #[allow(clippy::cast_precision_loss)]
        let (y0f, m) = (y0 as f64, k as f64 / half);
        #[allow(clippy::cast_precision_loss)]
        if taken
            .iter()
            .any(|&(ty, _)| (ty - y0f).abs() < scale.separation as f64)
        {
            continue;
        }
        // A line next to one already followed ends the same way.
        if tried
            .iter()
            .any(|&(ty, tk)| (ty - y0).abs() <= 1 && (tk - k).abs() <= 1)
        {
            continue;
        }
        tried.push((y0, k));
        if let Some(fold) = refine(
            &joint,
            &sf,
            &sb,
            &centres,
            xc,
            (y0f, m),
            scale,
            axis,
            (front.w, h),
            &bounds,
        ) {
            taken.push((y0f, m));
            folds.push(fold);
        }
    }
    folds
}

/// The paper's extent along the folds: the columns whose median level is
/// paper on both faces, less a millimetre at each end; `None` if under half
/// the width.
fn paper_columns(front: &Plane, back: &Plane, scale: Scale) -> Option<(usize, usize)> {
    let w = front.w;
    let step = (front.h / 200).max(1);
    let mut col: Vec<u8> = Vec::with_capacity(front.h / step + 1);
    let mut paper = vec![true; w];
    for plane in [front, back] {
        for (x, ok) in paper.iter_mut().enumerate() {
            col.clear();
            col.extend((0..plane.h).step_by(step).map(|y| plane.px[y * w + x]));
            let m = super::plane::quantile(&mut col, 0.5);
            *ok &= m >= blank::MIN_PAPER_LEVEL;
        }
    }
    let first = paper.iter().position(|&p| p)?;
    let last = paper.iter().rposition(|&p| p)?;
    // Small positive length.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let trim = scale.per_mm.round() as usize;
    let (a, b) = (first + trim, (last + 1).saturating_sub(trim));
    (b > a && (b - a) * 2 >= w).then_some((a, b))
}

/// The level under which a flank is not plain paper: the profiles' median
/// paper level times the blank rule's dark ratio.
fn paper_floor(p: &Profiles) -> f32 {
    let mut v: Vec<u8> = p
        .level
        .iter()
        .copied()
        .filter(|&l| l >= blank::MIN_PAPER_LEVEL)
        .collect();
    let m = quantile(&mut v, 0.5);
    // A ratio near 1.
    #[allow(clippy::cast_possible_truncation)]
    let f = (f64::from(m) * blank::DARK_RATIO) as f32;
    f.max(f32::from(blank::MIN_PAPER_LEVEL))
}

/// Follow a candidate line section by section, fit the trace, and keep it if
/// enough sections support it.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names // rows, columns, slope and sections
)]
fn refine(
    joint: &Joint,
    sf: &Steps,
    sb: &Steps,
    centres: &[f64],
    xc: f64,
    (y0, m): (f64, f64),
    scale: Scale,
    axis: Axis,
    (w, h): (usize, usize),
    bounds: &[(usize, usize)],
) -> Option<Fold> {
    // Small: millimetres at scan resolutions.
    #[allow(clippy::cast_possible_wrap)]
    let track = scale.track as isize;
    // Per section: the row of the strongest joint step near the line, and
    // its strength; the step's plateau centre (a step measured with a gap
    // answers over 2 gap + 1 rows).
    let mut points: Vec<(usize, f64, f64)> = Vec::new();
    let mut offsets: Vec<f32> = Vec::new();
    let mut signs: Vec<bool> = Vec::new();
    for (s, &cx) in centres.iter().enumerate() {
        // Rows fit in isize.
        #[allow(clippy::cast_possible_truncation)]
        let yl = (y0 + m * (cx - xc)).round() as isize;
        let mut best = (0_f32, 0_isize);
        for y in yl - track..=yl + track {
            let v = joint.at(s, y);
            if v > best.0 {
                best = (v, y);
            }
        }
        if best.0 < MIN_STEP {
            continue;
        }
        signs.push(sf.at(s, best.1) > 0.0);
        // Centre of the rows within 70 % of the peak, contiguous with it.
        let thr = best.0 * 0.7;
        let (mut lo, mut hi) = (best.1, best.1);
        while joint.at(s, lo - 1) >= thr && best.1 - lo < track {
            lo -= 1;
        }
        while joint.at(s, hi + 1) >= thr && hi - best.1 < track {
            hi += 1;
        }
        #[allow(clippy::cast_sign_loss)]
        let off = isize::from(joint.offset[s * joint.h + best.1 as usize]);
        // The plateau's centre: where the lighting steps. (The crease's own
        // core, a pixel or two off it, is followed column by column when
        // its pixels are attributed.)
        #[allow(clippy::cast_precision_loss)]
        let yc = (lo + hi) as f64 / 2.0;
        points.push((s, yc, f64::from(best.0)));
        #[allow(clippy::cast_precision_loss)]
        offsets.push(off as f32);
    }
    // Sections where both faces are plain paper at the line: a section
    // covered by print on either face can neither support nor refute it.
    let usable_at: Vec<bool> = centres
        .iter()
        .enumerate()
        .map(|(s, &cx)| {
            #[allow(clippy::cast_possible_truncation)]
            let yl = (y0 + m * (cx - xc)).round() as isize;
            (yl - track..=yl + track).any(|y| !sf.at(s, y).is_nan() && !sb.at(s, y).is_nan())
        })
        .collect();
    let usable = usable_at.iter().filter(|&&u| u).count();
    if points.len() < MIN_SUPPORT {
        return None;
    }
    // Weighted quadratic fit with outlier removal.
    // A fold lights one way along its whole length: sections stepping the
    // other way do not support it.
    let rising = signs.iter().filter(|&&s| s).count() * 2 >= signs.len();
    let xs: Vec<f64> = points.iter().map(|p| centres[p.0] - xc).collect();
    let mut keep: Vec<bool> = signs.iter().map(|&s| s == rising).collect();
    let mut coef = fit(&xs, &points, &keep);
    for _ in 0..3 {
        for (i, p) in points.iter().enumerate() {
            let r = p.1 - eval(coef, xs[i]);
            keep[i] = signs[i] == rising && r.abs() <= 2.0_f64.max(scale.per_mm * FIT_TOLERANCE_MM);
        }
        coef = fit(&xs, &points, &keep);
    }
    let supported: Vec<usize> = points
        .iter()
        .zip(&keep)
        .filter(|(_, k)| **k)
        .map(|(p, _)| p.0)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    if supported.len() < MIN_SUPPORT || (supported.len() as f64) < MIN_SUPPORT_SHARE * usable as f64
    {
        return None;
    }
    // A fold runs from edge to edge of the sheet: both end sections, plain
    // margin paper on most pages, must support it unless print covers
    // them. A run of text lines and their show-through ends short of both.
    let n = centres.len();
    let end_ok = |s: usize| supported.contains(&s) || !usable_at[s];
    if !end_ok(0) || !end_ok(n - 1) {
        return None;
    }
    let (first, last) = (supported[0], supported[supported.len() - 1]);
    let mut offs: Vec<f32> = offsets
        .iter()
        .zip(&keep)
        .filter(|(_, k)| **k)
        .map(|(o, _)| *o)
        .collect();
    let offset = f64::from(median_f32(&mut offs));

    // Shading of each face at the trace, medians over the supported
    // sections.
    let shade = |st: &Steps, d: f64| -> FaceShading {
        let mut steps = Vec::new();
        let mut dips = Vec::new();
        for &s in &supported {
            #[allow(clippy::cast_possible_truncation)]
            let y = (eval(coef, centres[s] - xc) + d).round() as isize;
            let mut best = (0_f32, f32::NAN, f32::NAN);
            for yy in y - 1..=y + 1 {
                let v = st.at(s, yy);
                if !v.is_nan() && v.abs() > best.0 {
                    #[allow(clippy::cast_sign_loss)]
                    let dip = st.dip[s * st.h + yy as usize];
                    best = (v.abs(), v, dip);
                }
            }
            if !best.1.is_nan() {
                steps.push(best.1);
                dips.push(best.2);
            }
        }
        FaceShading {
            step: f64::from(median_f32(&mut steps)),
            dip: f64::from(median_f32(&mut dips)),
        }
    };
    let front = shade(sf, 0.0);
    let back = shade(sb, offset);

    let strengths: Vec<f64> = points
        .iter()
        .zip(&keep)
        .filter(|(_, k)| **k)
        .map(|(p, _)| p.2)
        .collect();
    let mut st: Vec<f32> = strengths
        .iter()
        .map(|&v| {
            // Levels.
            #[allow(clippy::cast_possible_truncation)]
            let f = v as f32;
            f
        })
        .collect();
    let median_strength = f64::from(median_f32(&mut st));
    if median_strength < f64::from(MIN_FOLD_STEP) {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let support_share = supported.len() as f64 / usable as f64;
    let confidence = support_share * (median_strength / (3.0 * f64::from(MIN_STEP))).min(1.0);

    #[allow(clippy::cast_precision_loss)]
    let (wf, hf) = (w as f64, h as f64);
    let sections = bounds
        .iter()
        .enumerate()
        .map(|(s, &(a, b))| SectionSupport {
            #[allow(clippy::cast_precision_loss)]
            start: a as f64 / wf,
            #[allow(clippy::cast_precision_loss)]
            end: b as f64 / wf,
            supported: supported.contains(&s),
        })
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let extent = (bounds[first].0 as f64 / wf, bounds[last].1 as f64 / wf);
    Some(Fold {
        axis,
        position: eval(coef, 0.0) / hf,
        slope_deg: coef[1].atan().to_degrees(),
        bow_mm: {
            // Sagitta of the trace over the extent.
            let half = (extent.1 - extent.0) * wf / 2.0;
            coef[2] * half * half / scale.per_mm
        },
        extent,
        confidence,
        support: (supported.len(), usable),
        offset_mm: offset / scale.per_mm,
        front,
        back,
        curve: [
            eval(coef, 0.0) / hf,
            coef[1] * wf / hf,
            coef[2] * wf * wf / hf,
        ],
        centre: xc / wf,
        offset: offset / hf,
        sections,
    })
}

/// Weighted least squares of `y = c0 + c1 x + c2 x^2` through the kept
/// points (a straight line with fewer than 5).
fn fit(xs: &[f64], points: &[(usize, f64, f64)], keep: &[bool]) -> [f64; 3] {
    let n_kept = keep.iter().filter(|k| **k).count();
    let quad = n_kept >= 5;
    let dim = if quad { 3 } else { 2 };
    let mut a = [[0.0_f64; 4]; 3];
    for ((&x, p), &k) in xs.iter().zip(points).zip(keep) {
        if !k {
            continue;
        }
        let wgt = p.2;
        let basis = [1.0, x, x * x];
        for i in 0..dim {
            for j in 0..dim {
                a[i][j] += wgt * basis[i] * basis[j];
            }
            a[i][3] += wgt * basis[i] * p.1;
        }
    }
    let sol = solve(&mut a, dim);
    match sol {
        Some(s) if quad => s,
        Some(s) => [s[0], s[1], 0.0],
        None => [0.0, 0.0, 0.0],
    }
}

/// Gaussian elimination of an augmented `dim` x `dim` system.
fn solve(a: &mut [[f64; 4]; 3], dim: usize) -> Option<[f64; 3]> {
    for c in 0..dim {
        let piv = (c..dim).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[piv][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, piv);
        let pivot_row = a[c];
        for (r, row) in a.iter_mut().enumerate().take(dim) {
            if r != c {
                let f = row[c] / pivot_row[c];
                for (v, p) in row.iter_mut().zip(&pivot_row).skip(c) {
                    *v -= f * p;
                }
            }
        }
    }
    let mut out = [0.0; 3];
    for (i, (o, row)) in out.iter_mut().zip(a.iter()).enumerate().take(dim) {
        *o = row[3] / row[i];
    }
    Some(out)
}

pub(crate) fn eval(c: [f64; 3], x: f64) -> f64 {
    c[0] + c[1] * x + c[2] * x * x
}
