//! Whole-plane helpers (planar `f32` and `u8`, row by row): luma, the
//! local paper level, binary dilation, box reduction, bilinear sampling,
//! percentiles, and the Gaussian blurs of a band of rows. Every inner loop
//! is a straight pass over row slices; bands of rows run on separate
//! threads.

// Plane sizes, radii and levels are far inside f32's and usize's exact
// range.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names
)]

/// Threads for one pass: the machine's cores, at least one.
pub(super) fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
}

/// `f` over `items`, split into one contiguous run a thread, the results
/// in order.
pub(super) fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    if items.is_empty() {
        return Vec::new();
    }
    let chunk = items.len().div_ceil(threads()).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|c| {
                let f = &f;
                scope.spawn(move || c.iter().map(f).collect::<Vec<R>>())
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    })
}

/// Run `f(first_row, band)` over bands of whole rows of `out` (`w` values a
/// row), one band a thread.
pub(super) fn par_rows<T: Send>(out: &mut [T], w: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if w == 0 || out.is_empty() {
        return;
    }
    let rows = out.len() / w;
    let per = rows.div_ceil(threads().min(rows).max(1)).max(1);
    std::thread::scope(|scope| {
        for (i, band) in out.chunks_mut(per * w).enumerate() {
            let f = &f;
            scope.spawn(move || f(i * per, band));
        }
    });
}

/// [`par_rows`] over two planes of the same rows at once.
pub(super) fn par_rows2<A: Send, B: Send>(
    a: &mut [A],
    b: &mut [B],
    w: usize,
    f: impl Fn(usize, &mut [A], &mut [B]) + Sync,
) {
    if w == 0 || a.is_empty() || a.len() != b.len() {
        return;
    }
    let rows = a.len() / w;
    let per = rows.div_ceil(threads().min(rows).max(1)).max(1);
    std::thread::scope(|scope| {
        for (i, (ba, bb)) in a.chunks_mut(per * w).zip(b.chunks_mut(per * w)).enumerate() {
            let f = &f;
            scope.spawn(move || f(i * per, ba, bb));
        }
    });
}

/// The luma of an RGBA frame (`0.299 r + 0.587 g + 0.114 b`, unrounded),
/// each row reversed with `mirror`.
pub(super) fn luma(rgba: &[u8], w: usize, mirror: bool) -> Vec<f32> {
    let mut out = vec![0_f32; rgba.len() / 4];
    par_rows(&mut out, w, |y0, band| {
        for (dy, row) in band.chunks_exact_mut(w).enumerate() {
            let src = &rgba[(y0 + dy) * w * 4..(y0 + dy + 1) * w * 4];
            for (o, p) in row.iter_mut().zip(src.as_chunks::<4>().0) {
                let (r, g, b) = (f32::from(p[0]), f32::from(p[1]), f32::from(p[2]));
                *o = 0.299 * r + 0.587 * g + 0.114 * b;
            }
            if mirror {
                row.reverse();
            }
        }
    });
    out
}

/// Each row of `p` (`w` wide) reversed.
pub(super) fn mirror<T: Copy + Send>(p: &mut [T], w: usize) {
    par_rows(p, w, |_, band| {
        for row in band.chunks_exact_mut(w) {
            row.reverse();
        }
    });
}

/// Side of the paper squares, pixels.
const BLOCK: usize = 64;

/// A face's local paper level: per square of [`BLOCK`] pixels the 80th
/// percentile of its levels in (130, 253.5) (with at least 200 of them;
/// otherwise the median of the squares that have them), the median of the
/// 3 x 3 squares round each, interpolated between square centres.
pub(super) struct Paper {
    grid: Vec<f32>,
    bw: usize,
    bh: usize,
}

impl Paper {
    pub(super) fn measure<T: Copy + Into<f32> + Sync>(p: &[T], w: usize, h: usize) -> Self {
        let (bw, bh) = (w.div_ceil(BLOCK), h.div_ceil(BLOCK));
        let blocks: Vec<(usize, usize)> = (0..bh)
            .flat_map(|by| (0..bw).map(move |bx| (bx, by)))
            .collect();
        let vals: Vec<f32> = par_map(&blocks, |&(bx, by)| {
            let mut v = Vec::with_capacity(BLOCK * BLOCK);
            for y in by * BLOCK..((by + 1) * BLOCK).min(h) {
                let row = &p[y * w + bx * BLOCK..y * w + ((bx + 1) * BLOCK).min(w)];
                v.extend(
                    row.iter()
                        .map(|&q| q.into())
                        .filter(|&q| q > 130.0 && q < 253.5),
                );
            }
            if v.len() < 200 {
                f32::NAN
            } else {
                pct(&mut v, 0.8)
            }
        });
        // A frame with no paper at all is white paper to this.
        let mut finite = vals.clone();
        let gm = pct(&mut finite, 0.5);
        let gm = if gm.is_finite() { gm } else { 255.0 };
        let vals: Vec<f32> = vals
            .iter()
            .map(|v| if v.is_finite() { *v } else { gm })
            .collect();
        let mut grid = vals.clone();
        let mut nb = Vec::with_capacity(9);
        for by in 0..bh {
            for bx in 0..bw {
                nb.clear();
                for y in by.saturating_sub(1)..(by + 2).min(bh) {
                    for x in bx.saturating_sub(1)..(bx + 2).min(bw) {
                        nb.push(vals[y * bw + x]);
                    }
                }
                grid[by * bw + bx] = pct(&mut nb, 0.5);
            }
        }
        Self { grid, bw, bh }
    }

    /// Row `y` of the paper level into `out` (the frame's width).
    pub(super) fn row(&self, y: usize, out: &mut [f32]) {
        let b = BLOCK as f32;
        let fy = ((y as f32 + 0.5) / b - 0.5).clamp(0.0, (self.bh - 1) as f32);
        for (x, o) in out.iter_mut().enumerate() {
            let fx = ((x as f32 + 0.5) / b - 0.5).clamp(0.0, (self.bw - 1) as f32);
            *o = sample(&self.grid, self.bw, self.bh, fx, fy);
        }
    }

    /// The whole plane (`w` x `h`).
    pub(super) fn plane(&self, w: usize, h: usize) -> Vec<f32> {
        let mut out = vec![0_f32; w * h];
        par_rows(&mut out, w, |y0, band| {
            for (dy, row) in band.chunks_exact_mut(w).enumerate() {
                self.row(y0 + dy, row);
            }
        });
        out
    }
}

/// Binary dilation of a 0/1 plane by a square of radius `r`.
pub(super) fn dilate(m: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    let mut across = vec![0_u8; w * h];
    par_rows(&mut across, w, |y0, band| {
        for (dy, o) in band.chunks_exact_mut(w).enumerate() {
            let row = &m[(y0 + dy) * w..(y0 + dy + 1) * w];
            // Distance to the last set pixel on the left, and the next on
            // the right, in one pass each.
            let mut last = usize::MAX;
            for (x, (o, &v)) in o.iter_mut().zip(row).enumerate() {
                if v != 0 {
                    last = x;
                }
                *o = u8::from(last != usize::MAX && x - last <= r);
            }
            let mut next = usize::MAX;
            for x in (0..w).rev() {
                if row[x] != 0 {
                    next = x;
                }
                if next != usize::MAX && next - x <= r {
                    o[x] = 1;
                }
            }
        }
    });
    let mut out = vec![0_u8; w * h];
    par_rows(&mut out, w, |y0, band| {
        for (dy, o) in band.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            for yy in y.saturating_sub(r)..(y + r + 1).min(h) {
                for (o, &v) in o.iter_mut().zip(&across[yy * w..(yy + 1) * w]) {
                    *o |= v;
                }
            }
        }
    });
    out
}

/// Box reduction by an integer factor (the mean of each `f` x `f` square;
/// a partial square at the right or bottom is dropped).
pub(super) fn down(p: &[f32], w: usize, h: usize, f: usize) -> (Vec<f32>, usize, usize) {
    let (dw, dh) = (w / f, h / f);
    let mut out = vec![0_f32; dw * dh];
    for y in 0..dh * f {
        let src = &p[y * w..y * w + dw * f];
        let o = &mut out[(y / f) * dw..(y / f + 1) * dw];
        for (x, v) in src.iter().enumerate() {
            o[x / f] += v;
        }
    }
    let inv = 1.0 / (f * f) as f32;
    for v in &mut out {
        *v *= inv;
    }
    (out, dw, dh)
}

/// Bilinear sample with the coordinates clamped to the plane.
#[inline]
pub(super) fn sample(p: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    sample_with(|i| p[i], w, h, x, y)
}

/// [`sample`] of the plane whose value at index `i` is `p(i)`.
#[inline]
pub(super) fn sample_with(p: impl Fn(usize) -> f32, w: usize, h: usize, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let a = p(y0 * w + x0) * (1.0 - fx) + p(y0 * w + x1) * fx;
    let b = p(y1 * w + x0) * (1.0 - fx) + p(y1 * w + x1) * fx;
    a * (1.0 - fy) + b * fy
}

/// The `q` quantile (0 to 1) of the finite values of `v` (reordered): the
/// value at rank `round((n - 1) q)`; NaN without any.
pub(super) fn pct(v: &mut Vec<f32>, q: f64) -> f32 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f32::NAN;
    }
    let i = ((v.len() - 1) as f64 * q).round() as usize;
    let (_, m, _) = v.select_nth_unstable_by(i, f32::total_cmp);
    *m
}

/// A normalised Gaussian kernel of `sigma` pixels, `3.5 sigma` (rounded
/// up) each side.
pub(super) struct Kernel {
    taps: Vec<f32>,
    radius: usize,
}

impl Kernel {
    pub(super) fn new(sigma: f32) -> Self {
        let rad = (sigma * 3.5).ceil() as isize;
        let k: Vec<f32> = (-rad..=rad)
            .map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp())
            .collect();
        let s: f32 = k.iter().sum();
        Self {
            taps: k.iter().map(|v| v / s).collect(),
            radius: rad as usize,
        }
    }
}

/// Rows `rows` of `p` (`w` x `h`) blurred by `kernel` into `out` (one row
/// of `w` values each), the plane's edges repeated; `tmp` is scratch.
/// Separable: across each needed row, then down. Every output value is
/// the taps' sum in the same order whichever rows are asked for.
pub(super) fn blur_rows(
    p: &[f32],
    (w, h): (usize, usize),
    kernel: &Kernel,
    rows: std::ops::Range<usize>,
    tmp: &mut Vec<f32>,
    out: &mut [f32],
) {
    let rad = kernel.radius;
    let k = &kernel.taps;
    let first = rows.start.saturating_sub(rad);
    let last = (rows.end + rad).min(h);
    tmp.clear();
    tmp.resize((last - first) * w, 0.0);
    for (y, o) in (first..last).zip(tmp.chunks_exact_mut(w)) {
        let row = &p[y * w..(y + 1) * w];
        blur_row(row, k, rad, o);
    }
    for (y, o) in rows.zip(out.chunks_exact_mut(w)) {
        o.fill(0.0);
        for (j, &kv) in k.iter().enumerate() {
            let yy = (y + j).saturating_sub(rad).min(h - 1);
            let src = &tmp[(yy - first) * w..(yy - first + 1) * w];
            for (o, &s) in o.iter_mut().zip(src) {
                *o += kv * s;
            }
        }
    }
}

/// One row blurred across by the taps `k` (radius `rad`), its ends
/// repeated.
fn blur_row(row: &[f32], k: &[f32], rad: usize, out: &mut [f32]) {
    let w = row.len();
    out.fill(0.0);
    // The pixels whose window lies inside the row: tap by tap over the
    // whole stretch (the same sum, in the same order, per pixel).
    let (lo, hi) = (rad.min(w), w.saturating_sub(rad).max(rad.min(w)));
    for (j, &kv) in k.iter().enumerate() {
        let src = &row[lo + j - rad..hi + j - rad];
        for (o, &s) in out[lo..hi].iter_mut().zip(src) {
            *o += kv * s;
        }
    }
    // The ends, index by index.
    for x in (0..lo).chain(hi..w) {
        let mut acc = 0_f32;
        for (j, &kv) in k.iter().enumerate() {
            let xx = (x as isize + j as isize - rad as isize).clamp(0, w as isize - 1) as usize;
            acc += kv * row[xx];
        }
        out[x] = acc;
    }
}
