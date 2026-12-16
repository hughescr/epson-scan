//! The blank rule's thumbnail of a placed page, made straight from the
//! frame: each thumbnail pixel's centre is carried to the frame through the
//! face's map, and the frame's luma round it is weighted by a Catmull-Rom
//! cubic stretched to one thumbnail pixel (fill where a weight falls
//! outside the frame). Several versions of the frame (as scanned, and with
//! explained pixels lifted to paper) go through the same weights in one
//! pass, so their thumbnails differ only where the frames do.
//!
//! Why this kernel: on 18 real placed pages (two folded sets) the
//! thumbnail `CoreGraphics` makes for the blank rule
//! ([`crate::imageio::DecodedImage::thumbnail_gray`]) differs from a
//! Catmull-Rom downscale of the same page by 1.1 to 2.2 levels a pixel on
//! average and has nearly the same dark pixels (for instance 1265 / 1239,
//! 506 / 476, 16 / 12); an area mean differs by 1.5 to 2.7 levels.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names
)]

use crate::geometry::Affine;

/// Where a face's page comes from.
#[derive(Clone, Copy, Debug)]
pub(super) struct Page {
    /// Page point to frame point, pixel centres at `i + 0.5` on both.
    pub to_source: Affine,
    /// Page width and height.
    pub size: (u32, u32),
    /// Luma of a page pixel with no source pixel.
    pub fill: u8,
}

/// The thumbnail's size for a page: as
/// [`crate::imageio::DecodedImage::thumbnail_gray`] at `max_side`.
pub(super) fn thumb_size((w, h): (u32, u32), max_side: u32) -> (u32, u32) {
    let longer = w.max(h);
    let scaled = |len: u32| -> u32 {
        if longer <= max_side {
            len
        } else {
            let exact = f64::from(len) * f64::from(max_side) / f64::from(longer);
            (exact.round() as u32).clamp(1, max_side)
        }
    };
    (scaled(w), scaled(h))
}

/// Threads for one pass: the machine's cores, at least one.
pub(super) fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
}

/// Run `f(first_row, band)` over bands of whole rows of `out` (`width`
/// values a row), one band a thread.
pub(super) fn par_rows<T: Send>(out: &mut [T], width: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if width == 0 || out.is_empty() {
        return;
    }
    let rows = out.len() / width;
    let per = rows.div_ceil(threads().min(rows).max(1)).max(1);
    std::thread::scope(|scope| {
        for (i, band) in out.chunks_mut(per * width).enumerate() {
            let f = &f;
            scope.spawn(move || f(i * per, band));
        }
    });
}

/// The Catmull-Rom cubic (support 2).
fn catmull_rom(x: f32) -> f32 {
    let x = x.abs();
    if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

/// The frame pixels round frame point `c` (continuous, centres at
/// `i + 0.5`) along one axis of `len` pixels, and their weights for a
/// thumbnail pixel `k` frame pixels wide: the first index (may be
/// negative) and the weights, into `out`.
fn taps(c: f64, k: f64, out: &mut Vec<f32>) -> isize {
    let r = 2.0 * k.max(1.0);
    let first = (c - r - 0.5).ceil() as isize;
    let last = (c + r - 0.5).floor() as isize;
    out.clear();
    let inv = 1.0 / k.max(1.0);
    for i in first..=last {
        out.push(catmull_rom(((i as f64 + 0.5 - c) * inv) as f32));
    }
    first
}

/// The thumbnail pixels of a page of frames `w` x `h` placed by `page`,
/// `tw` x `th` of them.
pub(super) struct Sampler {
    w: usize,
    h: usize,
    sx: f64,
    sy: f64,
    to_source: Affine,
    /// Frame pixels per thumbnail pixel along each axis.
    kx: f64,
    ky: f64,
    fill: f32,
}

/// One thread's weights.
#[derive(Default)]
pub(super) struct Scratch {
    wx: Vec<f32>,
    wy: Vec<f32>,
}

impl Sampler {
    pub(super) fn new(w: usize, h: usize, page: &Page, (tw, th): (u32, u32)) -> Self {
        let sx = f64::from(page.size.0) / f64::from(tw);
        let sy = f64::from(page.size.1) / f64::from(th);
        let scale = page.to_source.scale();
        Self {
            w,
            h,
            sx,
            sy,
            to_source: page.to_source,
            kx: sx * scale,
            ky: sy * scale,
            fill: f32::from(page.fill),
        }
    }

    /// Thumbnail pixel `(tx, ty)` of every plane, into `acc` (unrounded).
    pub(super) fn at(
        &self,
        planes: &[&[u8]],
        (tx, ty): (usize, usize),
        scratch: &mut Scratch,
        acc: &mut [f32],
    ) {
        let (w, h, fill) = (self.w, self.h, self.fill);
        let p = ((tx as f64 + 0.5) * self.sx, (ty as f64 + 0.5) * self.sy);
        let (cx, cy) = self.to_source.apply(p);
        let Scratch { wx, wy } = scratch;
        let acc = &mut acc[..planes.len()];
        let x0 = taps(cx, self.kx, wx);
        let y0 = taps(cy, self.ky, wy);
        let total = wx.iter().sum::<f32>() * wy.iter().sum::<f32>();
        let inside =
            x0 >= 0 && y0 >= 0 && (x0 as usize + wx.len()) <= w && (y0 as usize + wy.len()) <= h;
        if inside {
            // The common case: rows of contiguous frame pixels.
            let (x0, y0, nx) = (x0 as usize, y0 as usize, wx.len());
            for (a, plane) in acc.iter_mut().zip(planes) {
                let mut s = 0_f32;
                for (j, &vy) in wy.iter().enumerate() {
                    let at = (y0 + j) * w + x0;
                    let d: f32 = plane[at..at + nx]
                        .iter()
                        .zip(wx.iter())
                        .map(|(&v, &k)| f32::from(v) * k)
                        .sum();
                    s += vy * d;
                }
                *a = s;
            }
        } else {
            acc.fill(0.0);
            for (j, &vy) in wy.iter().enumerate() {
                let y = y0 + j as isize;
                for (i, &vx) in wx.iter().enumerate() {
                    let x = x0 + i as isize;
                    let weight = vx * vy;
                    if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                        let at = y as usize * w + x as usize;
                        for (a, plane) in acc.iter_mut().zip(planes) {
                            *a += weight * f32::from(plane[at]);
                        }
                    } else {
                        for a in acc.iter_mut() {
                            *a += weight * fill;
                        }
                    }
                }
            }
        }
        let inv = if total.abs() > 1e-6 { 1.0 / total } else { 0.0 };
        for a in acc.iter_mut() {
            *a *= inv;
        }
    }

    /// Thumbnail pixels `points` of every plane, rounded: per point, one
    /// level a plane.
    pub(super) fn at_points(&self, planes: &[&[u8]], points: &[(usize, usize)]) -> Vec<u8> {
        let np = planes.len();
        let mut out = vec![0_u8; np * points.len()];
        if np == 0 {
            return out;
        }
        par_rows(&mut out, np, |first, band| {
            let mut scratch = Scratch::default();
            let mut acc = vec![0_f32; np];
            for (k, o) in band.chunks_exact_mut(np).enumerate() {
                self.at(planes, points[first + k], &mut scratch, &mut acc);
                for (v, &a) in o.iter_mut().zip(&acc) {
                    *v = level(a);
                }
            }
        });
        out
    }
}

/// A thumbnail value as a level.
pub(super) fn level(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// [`thumbnails`] of whole frames, unturned (the page is the frame, the map
/// the identity, `fill` outside it): the same Catmull-Rom weights, applied
/// across and then down, which is the same sum (the weights of a pixel are
/// the product of its column's and its row's) at a third of the work.
pub(super) fn thumbnails_upright(
    planes: &[&[u8]],
    w: usize,
    h: usize,
    fill: u8,
    (tw, th): (u32, u32),
) -> Vec<Vec<u8>> {
    let (twu, thu) = (tw as usize, th as usize);
    if w == 0 || h == 0 || twu == 0 || thu == 0 {
        return planes.iter().map(|_| vec![fill; twu * thu]).collect();
    }
    let fill = f32::from(fill);
    let axis = |len: usize, out: usize| -> Vec<(isize, Vec<f32>)> {
        let k = len as f64 / out as f64;
        (0..out)
            .map(|o| {
                let mut ws = Vec::new();
                let first = taps((o as f64 + 0.5) * k, k, &mut ws);
                (first, ws)
            })
            .collect()
    };
    let cols = axis(w, twu);
    let rows = axis(h, thu);
    planes
        .iter()
        .map(|plane| {
            let mut across = vec![0_f32; h * twu];
            par_rows(&mut across, twu, |y0, band| {
                for (dy, out) in band.chunks_exact_mut(twu).enumerate() {
                    let row = &plane[(y0 + dy) * w..(y0 + dy + 1) * w];
                    for (o, (first, ws)) in out.iter_mut().zip(&cols) {
                        let (mut s, mut total) = (0_f32, 0_f32);
                        for (i, &k) in ws.iter().enumerate() {
                            let x = first + i as isize;
                            let v = if x >= 0 && (x as usize) < w {
                                f32::from(row[x as usize])
                            } else {
                                fill
                            };
                            s += k * v;
                            total += k;
                        }
                        *o = if total.abs() > 1e-6 { s / total } else { 0.0 };
                    }
                }
            });
            let mut out = vec![0_u8; twu * thu];
            par_rows(&mut out, twu, |t0, band| {
                let mut acc = vec![0_f32; twu];
                for (dt, o) in band.chunks_exact_mut(twu).enumerate() {
                    let (first, ws) = &rows[t0 + dt];
                    let total: f32 = ws.iter().sum();
                    acc.fill(0.0);
                    for (j, &k) in ws.iter().enumerate() {
                        let y = first + j as isize;
                        if y >= 0 && (y as usize) < h {
                            let r = &across[y as usize * twu..(y as usize + 1) * twu];
                            for (a, &v) in acc.iter_mut().zip(r) {
                                *a += k * v;
                            }
                        } else {
                            for a in &mut acc {
                                *a += k * fill;
                            }
                        }
                    }
                    let inv = if total.abs() > 1e-6 { 1.0 / total } else { 0.0 };
                    for (v, &a) in o.iter_mut().zip(&acc) {
                        *v = level(a * inv);
                    }
                }
            });
            out
        })
        .collect()
}

/// The thumbnails (`tw` x `th`, rounded) of the pages of `planes` (each a
/// frame of `w` x `h` luma) placed by `page`.
pub(super) fn thumbnails(
    planes: &[&[u8]],
    w: usize,
    h: usize,
    page: &Page,
    (tw, th): (u32, u32),
) -> Vec<Vec<u8>> {
    let np = planes.len();
    let (twu, thu) = (tw as usize, th as usize);
    let sampler = Sampler::new(w, h, page, (tw, th));
    let mut out = vec![0_u8; np * twu * thu];
    par_rows(&mut out, np * twu, |t0, band| {
        let mut scratch = Scratch::default();
        let mut acc = vec![0_f32; np];
        for (dt, chunk) in band.chunks_exact_mut(np * twu).enumerate() {
            for tx in 0..twu {
                sampler.at(planes, (tx, t0 + dt), &mut scratch, &mut acc);
                for (p, &a) in acc.iter().enumerate() {
                    chunk[p * twu + tx] = level(a);
                }
            }
        }
    });
    (0..np)
        .map(|p| {
            let mut plane = Vec::with_capacity(twu * thu);
            for t in 0..thu {
                let at = t * np * twu + p * twu;
                plane.extend_from_slice(&out[at..at + twu]);
            }
            plane
        })
        .collect()
}
