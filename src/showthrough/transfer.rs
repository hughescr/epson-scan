//! One direction of a sheet: the other face's print predicts its ghost on
//! this face (warped through the registration, blurred at five scales and
//! fitted by regression away from this face's own ink), and the careful
//! lift takes the ghost out.
//!
//! The five blurred planes are never held whole: each pass makes them for
//! a band of rows at a time (with the rows the band's dilation needs), so
//! a pass holds a few rows per thread, not five frames.

// Pixel coordinates, counts and levels are far inside f32's and f64's
// exact range.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::plane::{
    Kernel, Paper, blur_rows, dilate, par_rows, par_rows2, pct, sample, sample_with, threads,
};
use super::register::solve;

/// The blurs of the other face's print, pixels at 300 dpi.
pub const SIGMAS_300: [f32; 5] = [0.75, 1.5, 3.0, 6.0, 12.0];

/// Rows a band of a pass works on at once.
const BAND: usize = 64;

/// Regression terms: the five blurs and the intercept.
const TERMS: usize = 6;

/// The careful lift (levels) of a pixel of level `v` on paper `tp` where
/// the predicted ghost is `p`: up to `1.5 p + 3`, never past the paper,
/// and only where the pixel's darkness is within `1.5 p + 3 + 12`; none
/// under a ghost of one level or on definite print.
#[must_use]
pub fn careful_lift(p: f32, v: f32, tp: f32) -> f32 {
    let d = (tp - v).max(0.0);
    if p < 1.0 || d >= super::PRINT {
        return 0.0;
    }
    let u = 1.5 * p + 3.0;
    if d <= u + 12.0 { u.min(d) } else { 0.0 }
}

/// One direction's planes, in the target's working frame: the target's
/// luma and paper, the source's relative darkness (own print only) warped
/// onto the target, and the pixels usable for the fit.
pub(super) struct Direction<'a> {
    pub target: &'a [f32],
    pub paper: &'a Paper,
    pub source: Vec<f32>,
    pub valid: Vec<u8>,
    pub size: (usize, usize),
    /// `dpi / 300`.
    pub scale: f32,
}

/// What a direction's fit and lift came to.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fit {
    /// The weights of the five blurs ([`SIGMAS_300`]) and the intercept.
    pub weights: [f64; 5],
    pub intercept: f64,
    /// Pixels in the last round of the fit.
    pub pixels: u64,
    /// Over the fitted pixels with a predicted ghost of 3 levels or more:
    /// how many, and the root mean square (levels) of their darkness
    /// before and of what the prediction leaves.
    pub ghost_pixels: u64,
    pub ghost_rms: f64,
    pub residual_rms: f64,
    /// Pixels lifted (by at least half a level) and the levels lifted.
    pub lifted: u64,
    pub levels: f64,
}

impl Fit {
    /// The strength: the weights' sum (the ghost of a wide dark area as a
    /// share of its darkness).
    #[must_use]
    pub fn k(&self) -> f64 {
        self.weights.iter().sum()
    }

    /// Whether the fit is show-through at all ([`MAX_STRENGTH`]): a
    /// strength above 0 and at most the bound, and no weight beyond it
    /// either way. Otherwise nothing of the face is lifted.
    #[must_use]
    pub fn plausible(&self) -> bool {
        let k = self.k();
        k > 0.0 && k <= MAX_STRENGTH && self.weights.iter().all(|w| w.abs() <= MAX_STRENGTH)
    }
}

/// The largest strength of show-through, and the largest weight of any
/// one blur either way. A fit beyond it is not a ghost: on the real sets
/// (2026-12-14/15, 51 sheets) every face whose other face has print fitted
/// a strength of 0.007 to 0.094 with no weight over 0.19; the faces whose
/// other face is blank fitted -0.58 to 9.8, with weights up to 13, and
/// lifted their own print by up to 212 levels.
pub const MAX_STRENGTH: f64 = 0.25;

/// Normal equations of one band.
#[derive(Clone, Copy)]
struct Normal {
    a: [f64; TERMS * TERMS],
    b: [f64; TERMS],
    n: u64,
}

impl Normal {
    const ZERO: Self = Self {
        a: [0.0; TERMS * TERMS],
        b: [0.0; TERMS],
        n: 0,
    };

    fn add(&mut self, x: &[f32; TERMS - 1], t: f32) {
        let mut row = [1.0_f64; TERMS];
        for (r, &v) in row.iter_mut().zip(x) {
            *r = f64::from(v);
        }
        let tv = f64::from(t);
        for j in 0..TERMS {
            self.b[j] += row[j] * tv;
            for k in j..TERMS {
                self.a[j * TERMS + k] += row[j] * row[k];
            }
        }
        self.n += 1;
    }

    fn merge(parts: impl Iterator<Item = Self>) -> Self {
        let mut out = Self::ZERO;
        for p in parts {
            for (o, v) in out.a.iter_mut().zip(p.a) {
                *o += v;
            }
            for (o, v) in out.b.iter_mut().zip(p.b) {
                *o += v;
            }
            out.n += p.n;
        }
        out
    }

    fn solve(&self) -> [f64; TERMS] {
        let mut a = self.a;
        for j in 0..TERMS {
            for k in 0..j {
                a[j * TERMS + k] = a[k * TERMS + j];
            }
        }
        let mut b = self.b;
        let x = solve(&mut a, &mut b, TERMS);
        std::array::from_fn(|i| x[i])
    }
}

/// The blurred planes of one band: `planes[k]` holds the rows `rows` of
/// blur `k`, one after another.
struct Blurred<'a> {
    planes: &'a [Vec<f32>],
    rows: Range<usize>,
    w: usize,
}

impl Blurred<'_> {
    fn row(&self, k: usize, y: usize) -> &[f32] {
        let at = (y - self.rows.start) * self.w;
        &self.planes[k][at..at + self.w]
    }
}

impl Direction<'_> {
    fn kernels(&self) -> Vec<Kernel> {
        SIGMAS_300
            .iter()
            .map(|s| Kernel::new(s * self.scale))
            .collect()
    }

    /// Run `f(band, blurred)` over every band of [`BAND`] rows, with the
    /// blurs `which` of the rows `halo` beyond the band each way (inside
    /// the frame), on all threads; the results in band order.
    fn bands<R: Send>(
        &self,
        kernels: &[Kernel],
        which: &[usize],
        halo: usize,
        f: impl Fn(Range<usize>, &Blurred) -> R + Sync,
    ) -> Vec<R> {
        let (w, h) = self.size;
        let count = h.div_ceil(BAND);
        let next = AtomicUsize::new(0);
        let out: Mutex<Vec<Option<R>>> = Mutex::new((0..count).map(|_| None).collect());
        std::thread::scope(|scope| {
            for _ in 0..threads().min(count) {
                scope.spawn(|| {
                    let mut tmp = Vec::new();
                    let mut planes: Vec<Vec<f32>> = vec![Vec::new(); kernels.len()];
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            break;
                        }
                        let band = i * BAND..((i + 1) * BAND).min(h);
                        let rows = band.start.saturating_sub(halo)..(band.end + halo).min(h);
                        for &k in which {
                            planes[k].resize(rows.len() * w, 0.0);
                            blur_rows(
                                &self.source,
                                (w, h),
                                &kernels[k],
                                rows.clone(),
                                &mut tmp,
                                &mut planes[k],
                            );
                        }
                        let r = f(
                            band,
                            &Blurred {
                                planes: &planes,
                                rows,
                                w,
                            },
                        );
                        if let Ok(mut slots) = out.lock() {
                            slots[i] = Some(r);
                        }
                    }
                });
            }
        });
        out.into_inner()
            .unwrap_or_default()
            .into_iter()
            .flatten()
            .collect()
    }

    /// Row `y`'s paper level and relative darkness `(p - v) / p`.
    fn target_row(&self, y: usize, paper: &mut [f32], rel: &mut [f32]) {
        let w = self.size.0;
        self.paper.row(y, paper);
        for ((r, &p), &v) in rel
            .iter_mut()
            .zip(&*paper)
            .zip(&self.target[y * w..(y + 1) * w])
        {
            *r = (p - v) / p.max(1.0);
        }
    }

    /// The prediction (relative darkness) of row `y` of `b` with `beta`.
    fn predict_row(b: &Blurred, y: usize, beta: &[f64; TERMS], out: &mut [f32]) {
        out.fill(beta[TERMS - 1] as f32);
        for (k, &weight) in beta.iter().take(TERMS - 1).enumerate() {
            let weight = weight as f32;
            for (o, &v) in out.iter_mut().zip(b.row(k, y)) {
                *o += weight * v;
            }
        }
    }

    /// The fitted pixels of the band `band` (of `b`, which holds two rows
    /// beyond it) for the round after `beta`: usable, not more than
    /// `thr` (relative) darker than predicted (nor over 0.3) within two
    /// pixels.
    fn refit_mask(
        &self,
        band: &Range<usize>,
        b: &Blurred,
        beta: &[f64; TERMS],
        thr: f32,
    ) -> Vec<u8> {
        let w = self.size.0;
        let rows = b.rows.clone();
        let mut unexplained = vec![0_u8; rows.len() * w];
        let (mut paper, mut rel, mut pred) = (vec![0_f32; w], vec![0_f32; w], vec![0_f32; w]);
        for (y, out) in rows.clone().zip(unexplained.chunks_exact_mut(w)) {
            self.target_row(y, &mut paper, &mut rel);
            Self::predict_row(b, y, beta, &mut pred);
            for ((o, &t), &p) in out.iter_mut().zip(&rel).zip(&pred) {
                *o = u8::from(t - p > thr.max(0.04) || t > 0.3);
            }
        }
        let grown = dilate(&unexplained, w, rows.len(), 2);
        let from = (band.start - rows.start) * w;
        grown[from..from + band.len() * w]
            .iter()
            .zip(&self.valid[band.start * w..band.end * w])
            .map(|(&g, &v)| v & (1 - g))
            .collect()
    }

    /// The normal equations of the band `band` over the pixels `mask`
    /// (the band's rows).
    fn accumulate(&self, band: &Range<usize>, b: &Blurred, mask: &[u8]) -> Normal {
        let w = self.size.0;
        let mut ne = Normal::ZERO;
        let (mut paper, mut rel) = (vec![0_f32; w], vec![0_f32; w]);
        for (y, m) in band.clone().zip(mask.chunks_exact(w)) {
            self.target_row(y, &mut paper, &mut rel);
            let rows: [&[f32]; TERMS - 1] = std::array::from_fn(|k| b.row(k, y));
            for (x, (&mx, &t)) in m.iter().zip(&rel).enumerate() {
                if mx != 0 {
                    ne.add(&std::array::from_fn(|k| rows[k][x]), t);
                }
            }
        }
        ne
    }

    /// A light edge of a stroke: at least two definite print pixels
    /// within the matcher's two-pixel rim. A single dark noise spike on
    /// a strong ghost need not protect its neighbours too.
    fn beside_print(&self, x: usize, y: usize, paper: f32) -> bool {
        let (w, h) = self.size;
        let mut n = 0;
        for row in y.saturating_sub(2)..(y + 3).min(h) {
            let start = row * w + x.saturating_sub(2);
            let end = row * w + (x + 3).min(w);
            for &v in &self.target[start..end] {
                if paper - v >= super::PRINT {
                    n += 1;
                    if n == 2 {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Fit the prediction and lift the ghost: per pixel of the target's
    /// working frame, the careful lift (levels), and the fit.
    #[allow(clippy::too_many_lines)]
    pub(super) fn lift(&self, frame: &super::RgbaImage, mirrored: bool) -> (Vec<f32>, Fit) {
        let (w, h) = self.size;
        let kernels = self.kernels();
        let all: Vec<usize> = (0..TERMS - 1).collect();
        // Own ink: darker than a fifth of the paper, or than 8 % where no
        // print of the other face is near; and three pixels round it.
        let ink: Vec<Vec<u8>> = self.bands(&kernels, &[3], 0, |band, b| {
            let mut out = vec![0_u8; band.len() * w];
            let (mut paper, mut rel) = (vec![0_f32; w], vec![0_f32; w]);
            for (y, o) in band.zip(out.chunks_exact_mut(w)) {
                self.target_row(y, &mut paper, &mut rel);
                for ((o, &t), &g) in o.iter_mut().zip(&rel).zip(b.row(3, y)) {
                    *o = u8::from(t > 0.2 || (t > 0.08 && g < 0.01));
                }
            }
            out
        });
        let ink = dilate(&ink.concat(), w, h, (3.0 * self.scale).round() as usize);
        let mask0: Vec<u8> = ink
            .iter()
            .zip(&self.valid)
            .map(|(&i, &v)| v & (1 - i))
            .collect();
        drop(ink);
        // Round 1, and the bare paper's noise.
        let first = self.bands(&kernels, &all, 0, |band, b| {
            let from = band.start * w;
            let mask = &mask0[from..from + band.len() * w];
            let ne = self.accumulate(&band, b, mask);
            let mut plain = Vec::new();
            let (mut paper, mut rel) = (vec![0_f32; w], vec![0_f32; w]);
            for (y, m) in band.zip(mask.chunks_exact(w)) {
                self.target_row(y, &mut paper, &mut rel);
                let (g3, g12) = (b.row(2, y), b.row(4, y));
                for x in 0..w {
                    if m[x] != 0 && g3[x] < 0.003 && g12[x] < 0.01 {
                        plain.push(rel[x] * paper[x]);
                    }
                }
            }
            (ne, plain)
        });
        let mut plain: Vec<f32> = first.iter().flat_map(|(_, p)| p.iter().copied()).collect();
        let mut beta = Normal::merge(first.into_iter().map(|(ne, _)| ne)).solve();
        drop(mask0);
        let pl_med = pct(&mut plain.clone(), 0.5);
        let mut dev: Vec<f32> = plain.iter().map(|v| (v - pl_med).abs()).collect();
        let noise_mad = 1.4826 * pct(&mut dev, 0.5);
        plain.clear();
        let thr = (6.0 * noise_mad) / 230.0;
        // Rounds 2 and 3: away from what the last round could not explain.
        let mut fitted = 0;
        let mut last = beta;
        for _ in 0..2 {
            let parts = self.bands(&kernels, &all, 2, |band, b| {
                let mask = self.refit_mask(&band, b, &beta, thr);
                self.accumulate(&band, b, &mask)
            });
            let ne = Normal::merge(parts.into_iter());
            fitted = ne.n;
            last = beta;
            beta = ne.solve();
        }
        // The prediction, and the lift; the ghost measured over the last
        // round's pixels.
        let c0 = beta[TERMS - 1] as f32;
        let plausible = Fit {
            weights: std::array::from_fn(|k| beta[k]),
            ..Fit::default()
        }
        .plausible();
        let parts = self.bands(&kernels, &all, 2, |band, b| {
            let mask = self.refit_mask(&band, b, &last, thr);
            let mut lift = vec![0_f32; band.len() * w];
            let (mut paper, mut rel, mut pred) = (vec![0_f32; w], vec![0_f32; w], vec![0_f32; w]);
            let (mut n, mut obs, mut res) = (0_u64, 0_f64, 0_f64);
            for ((y, out), m) in band
                .clone()
                .zip(lift.chunks_exact_mut(w))
                .zip(mask.chunks_exact(w))
            {
                self.target_row(y, &mut paper, &mut rel);
                Self::predict_row(b, y, &beta, &mut pred);
                let row = &self.target[y * w..(y + 1) * w];
                let rgba = &frame.pixels().as_chunks::<4>().0[y * w..(y + 1) * w];
                for x in 0..w {
                    let p = ((pred[x] - c0) * paper[x]).max(0.0);
                    if plausible {
                        let up = careful_lift(p, row[x], paper[x]);
                        let raw_x = if mirrored { w - 1 - x } else { x };
                        if up > 0.0
                            && !super::strong_colour(rgba[raw_x])
                            && (paper[x] - row[x] <= super::OWN_INK
                                || !self.beside_print(x, y, paper[x]))
                        {
                            out[x] = up;
                        }
                    }
                    if m[x] != 0 && p >= 3.0 {
                        n += 1;
                        obs += f64::from((rel[x] - c0) * paper[x]).powi(2);
                        res += f64::from((rel[x] - pred[x]) * paper[x]).powi(2);
                    }
                }
            }
            (lift, n, obs, res)
        });
        let mut lift = Vec::with_capacity(w * h);
        let (mut n, mut obs, mut res) = (0_u64, 0_f64, 0_f64);
        for (l, pn, po, pr) in parts {
            lift.extend_from_slice(&l);
            n += pn;
            obs += po;
            res += pr;
        }
        let (lifted, levels) = count(&lift, w);
        let rms = |s: f64| if n > 0 { (s / n as f64).sqrt() } else { 0.0 };
        let fit = Fit {
            weights: std::array::from_fn(|k| beta[k]),
            intercept: beta[TERMS - 1],
            pixels: fitted,
            ghost_pixels: n,
            ghost_rms: rms(obs),
            residual_rms: rms(res),
            lifted,
            levels,
        };
        (lift, fit)
    }
}

/// Pixels lifted by half a level or more, and the levels lifted.
fn count(lift: &[f32], w: usize) -> (u64, f64) {
    let mut per = vec![(0_u64, 0_f64); lift.len().div_ceil(w.max(1))];
    par_rows(&mut per, 1, |y0, band| {
        for (dy, slot) in band.iter_mut().enumerate() {
            let row = &lift[(y0 + dy) * w..((y0 + dy + 1) * w).min(lift.len())];
            for &v in row {
                if v >= 0.5 {
                    slot.0 += 1;
                    slot.1 += f64::from(v);
                }
            }
        }
    });
    per.iter().fold((0, 0.0), |(n, s), &(a, b)| (n + a, s + b))
}

/// The source's relative darkness `(p - v) / p` (at least 0) sampled at
/// each target pixel's place (one map per row), with the source's
/// paper there; then the target's usable pixels: `border` from the edges,
/// on paper (the target's and the source's over 170) and not white
/// (target under 254.5). The darkness is kept only within
/// `round(2 dpi / 300)` (at least 1) pixels of definite print (over 0.25).
#[allow(clippy::too_many_arguments)]
pub(super) fn warp_source<'a>(
    source: &[f32],
    source_paper: &[f32],
    target: &[f32],
    target_paper: &Paper,
    (w, h): (usize, usize),
    scale: f32,
    mirrored: bool,
    map_of: impl Fn(usize) -> &'a super::Map + Sync,
) -> (Vec<f32>, Vec<u8>) {
    let rel = |i: usize| {
        let (v, p) = (source[i], source_paper[i]);
        ((p - v) / p.max(1.0)).max(0.0)
    };
    let border = (40.0 * scale) as usize;
    let mut warped = vec![0_f32; w * h];
    let mut valid = vec![0_u8; w * h];
    par_rows2(&mut warped, &mut valid, w, |y0, band, flags| {
        let mut paper = vec![0_f32; w];
        for (dy, (out, ok)) in band
            .chunks_exact_mut(w)
            .zip(flags.chunks_exact_mut(w))
            .enumerate()
        {
            let y = y0 + dy;
            target_paper.row(y, &mut paper);
            let row = &target[y * w..(y + 1) * w];
            let inside = y >= border && y < h.saturating_sub(border);
            let map = map_of(y);
            for (x, (o, ok)) in out.iter_mut().zip(ok.iter_mut()).enumerate() {
                let (sx, sy) = if mirrored {
                    map.at(x as f64, y as f64)
                } else {
                    map.inverse_at(x as f64, y as f64)
                };
                let (sx, sy) = (sx as f32, sy as f32);
                *o = sample_with(rel, w, h, sx, sy);
                *ok = u8::from(
                    inside
                        && x >= border
                        && x < w.saturating_sub(border)
                        && paper[x] > 170.0
                        && sample(source_paper, w, h, sx, sy) > 170.0
                        && row[x] < 254.5,
                );
            }
        }
    });
    let core: Vec<u8> = warped.iter().map(|&v| u8::from(v > 0.25)).collect();
    let core = dilate(&core, w, h, (2.0 * scale).round().max(1.0) as usize);
    for (s, c) in warped.iter_mut().zip(core) {
        if c == 0 {
            *s = 0.0;
        }
    }
    (warped, valid)
}
