//! Registration of the mirrored back to the front from the print on one
//! face and its faint copy on the other: a global shift on a reduced
//! raster, then patch by patch (coarse on a reduced raster, fine at full
//! size with a sub-pixel peak) in both directions, and a robust affine fit
//! of the patches' shifts.

// Pixel coordinates and counts are far inside f64's exact range.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names
)]

use super::plane::{down, par_map, pct};

/// One patch's match: at the mirrored back's point `(x, y)`, the front's
/// point is `(x + dx, y + dy)`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shift {
    pub x: f64,
    pub y: f64,
    pub dx: f64,
    pub dy: f64,
}

impl Shift {
    /// The same match seen from the other face (the target and source
    /// swapped).
    pub(super) fn reversed(self) -> Self {
        Self {
            x: self.x + self.dx,
            y: self.y + self.dy,
            dx: -self.dx,
            dy: -self.dy,
        }
    }
}

/// A patch's fine peak must reach this normalised correlation ...
pub const MIN_NCC: f64 = 0.2;
/// ... and its coarse peak must lead the best shift two reduced pixels or
/// more away by this much.
pub const MIN_SHARP: f64 = 0.05;

/// Normalised correlation of the target's `n` x `n` window at `(x0, y0)`
/// (its sums `tstats`) with the source's window shifted by `(sx, sy)`; NaN
/// when the window leaves the source or either window is flat.
#[allow(clippy::too_many_arguments)]
fn ncc_at(
    t: &[f32],
    s: &[f32],
    (w, h): (usize, usize),
    (x0, y0): (usize, usize),
    n: usize,
    (sx, sy): (isize, isize),
    (st, stt): (f64, f64),
) -> f64 {
    let cnt = (n * n) as f64;
    let sx0 = x0 as isize + sx;
    if sx0 < 0 || sx0 as usize + n > w {
        return f64::NAN;
    }
    let (mut ss, mut sss, mut sts) = (0_f64, 0_f64, 0_f64);
    for v in 0..n {
        let ty = y0 + v;
        let syy = ty as isize + sy;
        if syy < 0 || syy >= h as isize {
            return f64::NAN;
        }
        let trow = &t[ty * w + x0..ty * w + x0 + n];
        let at = syy as usize * w + sx0 as usize;
        let srow = &s[at..at + n];
        let (mut a, mut b, mut c) = (0_f32, 0_f32, 0_f32);
        for (tv, sv) in trow.iter().zip(srow) {
            a += sv;
            b += sv * sv;
            c += tv * sv;
        }
        ss += f64::from(a);
        sss += f64::from(b);
        sts += f64::from(c);
    }
    let vt = stt - st * st / cnt;
    let vs = sss - ss * ss / cnt;
    // Interpolation of a uniform paper grid can leave a few f32 ulps of
    // darkness. Compare variance per pixel: a large flat patch must not
    // acquire a match solely because it has many samples.
    let flat = cnt * 1e-8; // standard deviation of 0.0001 luma level
    if vt <= flat || vs <= flat {
        return f64::NAN;
    }
    (sts - st * ss / cnt) / (vt * vs).sqrt()
}

fn tstats(t: &[f32], w: usize, (x0, y0): (usize, usize), n: usize) -> (f64, f64) {
    let (mut a, mut b) = (0_f64, 0_f64);
    for v in 0..n {
        for &tv in &t[(y0 + v) * w + x0..(y0 + v) * w + x0 + n] {
            a += f64::from(tv);
            b += f64::from(tv) * f64::from(tv);
        }
    }
    (a, b)
}

/// The best whole shift of `s` against `t` (`w` x `h`) on rasters reduced
/// by `f`, searched `r` reduced pixels each way over the largest centred
/// square: the shift in full pixels and its correlation; `None` when no
/// shift can be measured (a flat raster).
pub(super) fn global_shift(
    t: &[f32],
    s: &[f32],
    (w, h): (usize, usize),
    f: usize,
    r: isize,
) -> Option<(isize, isize, f64)> {
    let (td, dw, dh) = down(t, w, h, f);
    let (sd, _, _) = down(s, w, h, f);
    let m = r as usize + 2;
    let n = dw.min(dh).checked_sub(2 * m).filter(|&n| n > 0)?;
    let origin = ((dw - n) / 2, (dh - n) / 2);
    let ts = tstats(&td, dw, origin, n);
    let shifts: Vec<(isize, isize)> = (-r..=r)
        .flat_map(|a| (-r..=r).map(move |b| (a, b)))
        .collect();
    let res: Vec<f64> = par_map(&shifts, |&sh| ncc_at(&td, &sd, (dw, dh), origin, n, sh, ts));
    let (i, best) = res
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    let (sx, sy) = shifts[i];
    Some((sx * f as isize, sy * f as isize, *best))
}

/// The planes one direction's patches are matched on (`w` x `h`): the
/// target's darkness with its own ink taken out, the source's darkness,
/// the target pixels left usable (1) and the source's print (1).
pub(super) struct Planes<'a> {
    pub target: &'a [f32],
    pub source: &'a [f32],
    pub usable: &'a [u8],
    pub print: &'a [u8],
    pub size: (usize, usize),
}

/// Patches of `n` pixels every `stride` pixels, `border` from the frame's
/// edges, matched around the global shift `g` (full pixels): each patch
/// whose source window holds at least 1 % print and whose target is at
/// least 60 % usable, matched coarse on a raster reduced 4 times (4
/// reduced pixels each way; the peak must lead by [`MIN_SHARP`]), then at
/// full size (4 pixels each way about the coarse peak; the peak inside
/// the search and at least [`MIN_NCC`]) with a parabola through the peak
/// and its neighbours for the fraction.
#[allow(clippy::too_many_lines)] // the measuring program's steps in order
pub(super) fn tile_shifts(
    p: &Planes,
    g: (isize, isize),
    n: usize,
    stride: usize,
    border: usize,
) -> Vec<Shift> {
    let (w, h) = p.size;
    let f = 4_usize;
    let (td, dw, dh) = down(p.target, w, h, f);
    let (sd, _, _) = down(p.source, w, h, f);
    let rc: isize = 4;
    let nc = n / f;
    let mut tiles = vec![];
    let mut y = border;
    while y + n + border <= h {
        let mut x = border;
        while x + n + border <= w {
            tiles.push((x, y));
            x += stride;
        }
        y += stride;
    }
    let out = par_map(&tiles, |&(x0, y0)| {
        // Acceptance: print in the source window, the target mostly usable.
        let (mut ink, mut usable) = (0_u32, 0_u32);
        for v in 0..n {
            let sy = (y0 + v) as isize + g.1;
            if sy < 0 || sy >= h as isize {
                continue;
            }
            let trow = &p.usable[(y0 + v) * w + x0..(y0 + v) * w + x0 + n];
            usable += trow.iter().map(|&u| u32::from(u)).sum::<u32>();
            let srow = &p.print[sy as usize * w..(sy as usize + 1) * w];
            for u in 0..n {
                let sx = (x0 + u) as isize + g.0;
                if sx >= 0 && (sx as usize) < w {
                    ink += u32::from(srow[sx as usize]);
                }
            }
        }
        let area = (n * n) as f32;
        if (ink as f32) < 0.01 * area || (usable as f32) < 0.6 * area {
            return None;
        }
        // Coarse.
        let corner = (x0 / f, y0 / f);
        let ts = tstats(&td, dw, corner, nc);
        let gx = g.0 / f as isize;
        let gy = g.1 / f as isize;
        let side = (2 * rc + 1) as usize;
        let mut grid = vec![f64::NAN; side * side];
        for a in -rc..=rc {
            for b in -rc..=rc {
                grid[((b + rc) as usize) * side + (a + rc) as usize] =
                    ncc_at(&td, &sd, (dw, dh), corner, nc, (gx + a, gy + b), ts);
            }
        }
        let (bi, bv) = grid
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|a, b| a.1.total_cmp(b.1))?;
        let ba = (bi as isize % side as isize) - rc;
        let bb = (bi as isize / side as isize) - rc;
        // Distinctness: the best at Chebyshev distance 2 or more.
        let mut second = f64::NEG_INFINITY;
        for a in -rc..=rc {
            for b in -rc..=rc {
                if (a - ba).abs().max((b - bb).abs()) >= 2 {
                    let v = grid[((b + rc) as usize) * side + (a + rc) as usize];
                    if v.is_finite() && v > second {
                        second = v;
                    }
                }
            }
        }
        if *bv - second < MIN_SHARP {
            return None;
        }
        // Fine, at full size.
        let fx = (gx + ba) * f as isize;
        let fy = (gy + bb) * f as isize;
        let tsf = tstats(p.target, w, (x0, y0), n);
        let rf: isize = 4;
        let k = (2 * rf + 1) as usize;
        let mut fg = vec![f64::NAN; k * k];
        for a in -rf..=rf {
            for b in -rf..=rf {
                fg[((b + rf) as usize) * k + (a + rf) as usize] = ncc_at(
                    p.target,
                    p.source,
                    (w, h),
                    (x0, y0),
                    n,
                    (fx + a, fy + b),
                    tsf,
                );
            }
        }
        let (fi, fv) = fg
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|a, b| a.1.total_cmp(b.1))?;
        let fa = (fi % k) as isize - rf;
        let fb = (fi / k) as isize - rf;
        if fa.abs() == rf || fb.abs() == rf || *fv < MIN_NCC {
            return None;
        }
        let at = |a: isize, b: isize| fg[((b + rf) as usize) * k + (a + rf) as usize];
        let para = |m: f64, c: f64, p: f64| {
            let den = m - 2.0 * c + p;
            if den.abs() < 1e-12 {
                0.0
            } else {
                (0.5 * (m - p) / den).clamp(-0.5, 0.5)
            }
        };
        let across = para(at(fa - 1, fb), *fv, at(fa + 1, fb));
        let along = para(at(fa, fb - 1), *fv, at(fa, fb + 1));
        Some(Shift {
            x: x0 as f64 + n as f64 / 2.0,
            y: y0 as f64 + n as f64 / 2.0,
            dx: (fx + fa) as f64 + across,
            dy: (fy + fb) as f64 + along,
        })
    });
    out.into_iter().flatten().collect()
}

/// Least squares for `y = X beta` (normal equations, a tiny ridge).
fn lsq(rows: &[[f64; 3]], y: &[f64]) -> [f64; 3] {
    let mut a = [0_f64; 9];
    let mut b = [0_f64; 3];
    for (r, &yy) in rows.iter().zip(y) {
        for i in 0..3 {
            b[i] += r[i] * yy;
            for j in 0..3 {
                a[i * 3 + j] += r[i] * r[j];
            }
        }
    }
    let x = solve(&mut a, &mut b, 3);
    [x[0], x[1], x[2]]
}

/// Gaussian elimination with partial pivoting and a tiny ridge; a
/// singular direction gets 0.
pub(super) fn solve(a: &mut [f64], b: &mut [f64], p: usize) -> Vec<f64> {
    for i in 0..p {
        a[i * p + i] += 1e-12;
    }
    for c in 0..p {
        let piv = (c..p)
            .max_by(|&i, &j| a[i * p + c].abs().total_cmp(&a[j * p + c].abs()))
            .unwrap_or(c);
        if piv != c {
            for j in 0..p {
                a.swap(c * p + j, piv * p + j);
            }
            b.swap(c, piv);
        }
        let d = a[c * p + c];
        if d.abs() < 1e-15 {
            continue;
        }
        for i in c + 1..p {
            let f = a[i * p + c] / d;
            if f == 0.0 {
                continue;
            }
            for j in c..p {
                a[i * p + j] -= f * a[c * p + j];
            }
            b[i] -= f * b[c];
        }
    }
    let mut x = vec![0_f64; p];
    for i in (0..p).rev() {
        let mut s = b[i];
        for j in i + 1..p {
            s -= a[i * p + j] * x[j];
        }
        x[i] = if a[i * p + i].abs() < 1e-15 {
            0.0
        } else {
            s / a[i * p + i]
        };
    }
    x
}

/// The least number of matches an affine fit is made from.
pub const MIN_TILES: usize = 6;

/// A robust affine fit of the matches' shifts over their positions
/// (centred at `centre`): four rounds of least squares, each dropping the
/// matches farther from the fit than three robust standard deviations of
/// the residual (at least 0.75 pixel). `None` without [`MIN_TILES`]
/// inliers spread across both axes; else `(across, along, kept)`.
pub(super) fn affine_fit(
    sh: &[Shift],
    centre: (f64, f64),
) -> Option<([f64; 3], [f64; 3], Vec<bool>)> {
    if sh.len() < MIN_TILES {
        return None;
    }
    // A single row or column cannot constrain scale along the other
    // axis. Reversing a match perturbs its centre by its shift, so demand
    // at least half a patch stride, not merely distinct coordinates.
    let supported = |keep: &[bool]| {
        let mut low = [f64::INFINITY; 2];
        let mut high = [f64::NEG_INFINITY; 2];
        let mut n = 0;
        for (s, &k) in sh.iter().zip(keep) {
            if k {
                n += 1;
                for (i, v) in [s.x, s.y].into_iter().enumerate() {
                    low[i] = low[i].min(v);
                    high[i] = high[i].max(v);
                }
            }
        }
        n >= MIN_TILES && (0..2).all(|i| high[i] - low[i] >= (super::TILE / 4) as f64)
    };
    let (cx, cy) = centre;
    let mut keep = vec![true; sh.len()];
    let design = |s: &Shift| [1.0, s.x - cx, s.y - cy];
    let (mut ax, mut by) = ([0_f64; 3], [0_f64; 3]);
    for _ in 0..4 {
        let kept = || sh.iter().zip(&keep).filter(|(_, k)| **k).map(|(s, _)| s);
        let rows: Vec<[f64; 3]> = kept().map(design).collect();
        if !supported(&keep) {
            return None;
        }
        let ys_x: Vec<f64> = kept().map(|s| s.dx).collect();
        let ys_y: Vec<f64> = kept().map(|s| s.dy).collect();
        ax = lsq(&rows, &ys_x);
        by = lsq(&rows, &ys_y);
        let res: Vec<f64> = sh.iter().map(|s| residual(&ax, &by, s, centre)).collect();
        let mut kept_res: Vec<f32> = res
            .iter()
            .zip(&keep)
            .filter(|(_, k)| **k)
            .map(|(r, _)| *r as f32)
            .collect();
        let med = f64::from(pct(&mut kept_res, 0.5));
        let thr = (med * 1.4826 * 3.0 / 0.6745_f64.max(1e-9) * 0.6745).max(0.75);
        keep = res.iter().map(|r| *r <= thr).collect();
    }
    supported(&keep).then_some((ax, by, keep))
}

/// The distance of a match from the fit `(ax, by)`, pixels.
pub(super) fn residual(ax: &[f64; 3], by: &[f64; 3], s: &Shift, (cx, cy): (f64, f64)) -> f64 {
    let (u, v) = (s.x - cx, s.y - cy);
    let px = ax[0] + ax[1] * u + ax[2] * v;
    let py = by[0] + by[1] * u + by[2] * v;
    ((s.dx - px).powi(2) + (s.dy - py).powi(2)).sqrt()
}
