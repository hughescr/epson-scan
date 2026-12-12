//! Float RGB image and the whole-buffer operations the stages are built from.
//!
//! Pixels are interleaved `f32` red, green, blue in 0..=255 (not clamped
//! until output). Every operation works on whole rows or whole planes: a
//! convolution is one pass of slice arithmetic per tap, a gain is one
//! multiply per row, a warp reads one source row (or two) per output row.

/// An RGB image, `px.len() == w * h * 3`.
#[derive(Clone, Debug)]
pub struct Image {
    pub w: usize,
    pub h: usize,
    pub px: Vec<f32>,
}

pub type Rgb = [f32; 3];

impl Image {
    pub fn new(w: usize, h: usize, fill: Rgb) -> Self {
        let mut px = Vec::with_capacity(w * h * 3);
        for _ in 0..w * h {
            px.extend_from_slice(&fill);
        }
        Self { w, h, px }
    }

    pub fn from_rgb8(w: usize, h: usize, rgb: &[u8]) -> Self {
        assert_eq!(rgb.len(), w * h * 3, "rgb buffer size");
        Self { w, h, px: rgb.iter().map(|&v| f32::from(v)).collect() }
    }

    /// Round and clamp to bytes.
    pub fn to_rgb8(&self) -> Vec<u8> {
        self.px.iter().map(|&v| (v + 0.5).clamp(0.0, 255.0) as u8).collect()
    }

    pub fn row(&self, y: usize) -> &[f32] {
        &self.px[y * self.w * 3..(y + 1) * self.w * 3]
    }

    pub fn row_mut(&mut self, y: usize) -> &mut [f32] {
        let n = self.w * 3;
        &mut self.px[y * n..(y + 1) * n]
    }

    /// Rec. 601 luma plane.
    pub fn luma(&self) -> Vec<f32> {
        self.px.chunks_exact(3).map(|p| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]).collect()
    }

    pub fn clamp(&mut self) {
        for v in &mut self.px {
            *v = v.clamp(0.0, 255.0);
        }
    }

    /// Multiply every pixel of row `y` by `gain[y]`.
    pub fn gain_rows(&mut self, gain: &[f32]) {
        let n = self.w * 3;
        for (row, &g) in self.px.chunks_exact_mut(n).zip(gain) {
            for v in row {
                *v *= g;
            }
        }
    }

    /// Multiply pixel (x, y) by `field[y * w + x]` (a smooth multiplicative field).
    pub fn mul_field(&mut self, field: &[f32]) {
        for (p, &g) in self.px.chunks_exact_mut(3).zip(field) {
            p[0] *= g;
            p[1] *= g;
            p[2] *= g;
        }
    }

    /// Blend `color` over pixel (x, y) with coverage `a` in 0..=1.
    #[inline]
    pub fn over(&mut self, x: usize, y: usize, color: Rgb, a: f32) {
        let i = (y * self.w + x) * 3;
        let p = &mut self.px[i..i + 3];
        p[0] += (color[0] - p[0]) * a;
        p[1] += (color[1] - p[1]) * a;
        p[2] += (color[2] - p[2]) * a;
    }

    /// Multiply pixel (x, y) toward `color / 255` with strength `a`: ink-like
    /// blend that keeps darker underlying content (text under a highlighter).
    #[inline]
    pub fn multiply(&mut self, x: usize, y: usize, color: Rgb, a: f32) {
        let i = (y * self.w + x) * 3;
        let p = &mut self.px[i..i + 3];
        p[0] *= 1.0 - a + a * color[0] / 255.0;
        p[1] *= 1.0 - a + a * color[1] / 255.0;
        p[2] *= 1.0 - a + a * color[2] / 255.0;
    }

    pub fn fill_rect(&mut self, x0: i64, y0: i64, x1: i64, y1: i64, color: Rgb) {
        let (x0, x1) = (x0.clamp(0, self.w as i64) as usize, x1.clamp(0, self.w as i64) as usize);
        let (y0, y1) = (y0.clamp(0, self.h as i64) as usize, y1.clamp(0, self.h as i64) as usize);
        for y in y0..y1 {
            for p in self.row_mut(y)[x0 * 3..x1 * 3].chunks_exact_mut(3) {
                p.copy_from_slice(&color);
            }
        }
    }

    /// Mirror left to right: output (x, y) is source (w-1-x, y).
    pub fn mirrored(&self) -> Image {
        let mut out = self.clone();
        for row in out.px.chunks_exact_mut(self.w * 3) {
            let mut l = 0;
            let mut r = self.w;
            while l + 1 < r {
                r -= 1;
                for c in 0..3 {
                    row.swap(l * 3 + c, r * 3 + c);
                }
                l += 1;
            }
        }
        out
    }

    /// Turn clockwise by 0, 90, 180 or 270 degrees: a pure permutation of whole pixels, no resampling.
    /// 90 and 270 swap width and height (output (x, y) is source (y, h-1-x) for 90 and (w-1-y, x) for 270).
    pub fn turned_cw(&self, deg: u16) -> Image {
        const TILE: usize = 32;
        let (w, h) = (self.w, self.h);
        let src = |x: usize, y: usize| &self.px[(y * w + x) * 3..(y * w + x) * 3 + 3];
        match deg % 360 {
            0 => self.clone(),
            180 => {
                let mut px = Vec::with_capacity(self.px.len());
                for p in self.px.chunks_exact(3).rev() {
                    px.extend_from_slice(p);
                }
                Image { w, h, px }
            }
            d @ (90 | 270) => {
                let mut out = Image { w: h, h: w, px: vec![0.0; self.px.len()] };
                // Walk the source in tiles so both the reads and the writes stay within a few cache lines.
                for ty in (0..h).step_by(TILE) {
                    for tx in (0..w).step_by(TILE) {
                        for y in ty..(ty + TILE).min(h) {
                            for x in tx..(tx + TILE).min(w) {
                                let (ox, oy) = if d == 90 { (h - 1 - y, x) } else { (y, w - 1 - x) };
                                out.px[(oy * h + ox) * 3..(oy * h + ox) * 3 + 3].copy_from_slice(src(x, y));
                            }
                        }
                    }
                }
                out
            }
            other => panic!("turn of {other} degrees is not a multiple of 90"),
        }
    }

    /// The pixels of a rectangle (clipped to the image).
    pub fn crop(&self, x0: i64, y0: i64, x1: i64, y1: i64) -> Image {
        let (x0, x1) = (x0.clamp(0, self.w as i64) as usize, x1.clamp(0, self.w as i64) as usize);
        let (y0, y1) = (y0.clamp(0, self.h as i64) as usize, y1.clamp(0, self.h as i64) as usize);
        let (w, h) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        let mut px = Vec::with_capacity(w * h * 3);
        for y in y0..y0 + h {
            px.extend_from_slice(&self.row(y)[x0 * 3..(x0 + w) * 3]);
        }
        Image { w, h, px }
    }

    /// Copy `src` into the image with its top-left corner at (x0, y0), clipped to the image.
    pub fn paste(&mut self, src: &Image, x0: i64, y0: i64) {
        for sy in 0..src.h {
            let y = y0 + sy as i64;
            if y < 0 || y >= self.h as i64 {
                continue;
            }
            let (from, to) = ((-x0).max(0) as usize, (self.w as i64 - x0).min(src.w as i64).max(0) as usize);
            if from >= to {
                continue;
            }
            let dst = (x0 + from as i64) as usize;
            self.row_mut(y as usize)[dst * 3..(dst + to - from) * 3].copy_from_slice(&src.row(sy)[from * 3..to * 3]);
        }
    }

    /// Separable convolution with a symmetric kernel (odd length), edges replicated.
    pub fn convolve(&mut self, kernel: &[f32]) {
        self.convolve_h(kernel);
        self.convolve_v(kernel);
    }

    pub fn convolve_h(&mut self, kernel: &[f32]) {
        let r = kernel.len() / 2;
        let n = self.w * 3;
        let mut pad = vec![0.0f32; n + 6 * r];
        for row in self.px.chunks_exact_mut(n) {
            for i in 0..r {
                pad[i * 3..i * 3 + 3].copy_from_slice(&row[0..3]);
                pad[(r + self.w + i) * 3..(r + self.w + i) * 3 + 3].copy_from_slice(&row[n - 3..n]);
            }
            pad[r * 3..r * 3 + n].copy_from_slice(row);
            row.fill(0.0);
            for (t, &k) in kernel.iter().enumerate() {
                let src = &pad[t * 3..t * 3 + n];
                for (o, &s) in row.iter_mut().zip(src) {
                    *o += k * s;
                }
            }
        }
    }

    pub fn convolve_v(&mut self, kernel: &[f32]) {
        let r = (kernel.len() / 2) as i64;
        let n = self.w * 3;
        let src = self.px.clone();
        for y in 0..self.h {
            let out = &mut self.px[y * n..(y + 1) * n];
            out.fill(0.0);
            for (t, &k) in kernel.iter().enumerate() {
                let sy = (y as i64 + t as i64 - r).clamp(0, self.h as i64 - 1) as usize;
                let s = &src[sy * n..(sy + 1) * n];
                for (o, &v) in out.iter_mut().zip(s) {
                    *o += k * v;
                }
            }
        }
    }

    pub fn gaussian(&mut self, sigma: f32) {
        if sigma <= 0.05 {
            return;
        }
        let k = gauss_kernel(sigma);
        self.convolve(&k);
    }

    /// Mean over a window of `len` rows centred on each row (motion blur along the feed axis).
    pub fn box_v(&mut self, len: usize) {
        if len <= 1 {
            return;
        }
        let n = self.w * 3;
        let src = self.px.clone();
        let (lo, hi) = (len as i64 / 2, len as i64 - len as i64 / 2);
        let mut sum = vec![0.0f32; n];
        for t in -lo..hi {
            let sy = t.clamp(0, self.h as i64 - 1) as usize;
            for (s, &v) in sum.iter_mut().zip(&src[sy * n..(sy + 1) * n]) {
                *s += v;
            }
        }
        let inv = 1.0 / len as f32;
        for y in 0..self.h as i64 {
            for (o, &s) in self.px[y as usize * n..(y as usize + 1) * n].iter_mut().zip(&sum) {
                *o = s * inv;
            }
            let add = (y + hi).clamp(0, self.h as i64 - 1) as usize;
            let sub = (y - lo).clamp(0, self.h as i64 - 1) as usize;
            for ((s, &a), &b) in sum.iter_mut().zip(&src[add * n..(add + 1) * n]).zip(&src[sub * n..(sub + 1) * n]) {
                *s += a - b;
            }
        }
    }

    /// 3x3 minimum (dark growth) or maximum (dark erosion) per channel, applied `passes` times.
    pub fn morph3(&mut self, grow_dark: bool, passes: usize) {
        for _ in 0..passes {
            let n = self.w * 3;
            let src = self.px.clone();
            let pick = |a: f32, b: f32| if grow_dark { a.min(b) } else { a.max(b) };
            // horizontal 3-window into tmp, then vertical 3-window
            let mut tmp = src.clone();
            for row in tmp.chunks_exact_mut(n) {
                let orig = row.to_vec();
                for i in 3..n - 3 {
                    row[i] = pick(pick(orig[i - 3], orig[i]), orig[i + 3]);
                }
            }
            for y in 0..self.h {
                let (a, b) = (y.saturating_sub(1), (y + 1).min(self.h - 1));
                let out = &mut self.px[y * n..(y + 1) * n];
                for i in 0..n {
                    out[i] = pick(pick(tmp[a * n + i], tmp[y * n + i]), tmp[b * n + i]);
                }
            }
        }
    }

    /// Area-average resample to `nw` x `nh` (downscaling).
    pub fn resample_area(&self, nw: usize, nh: usize) -> Image {
        let xs = area_weights(self.w, nw);
        let ys = area_weights(self.h, nh);
        // horizontal pass
        let mut mid = vec![0.0f32; nw * 3 * self.h];
        for (y, orow) in mid.chunks_exact_mut(nw * 3).enumerate() {
            let src = self.row(y);
            for (x, spans) in xs.iter().enumerate() {
                let mut acc = [0.0f32; 3];
                for &(sx, wgt) in spans {
                    acc[0] += src[sx * 3] * wgt;
                    acc[1] += src[sx * 3 + 1] * wgt;
                    acc[2] += src[sx * 3 + 2] * wgt;
                }
                orow[x * 3..x * 3 + 3].copy_from_slice(&acc);
            }
        }
        // vertical pass, one weighted row sum per output row
        let mut out = Image::new(nw, nh, [0.0; 3]);
        let n = nw * 3;
        for (y, spans) in ys.iter().enumerate() {
            let orow = &mut out.px[y * n..(y + 1) * n];
            for &(sy, wgt) in spans {
                for (o, &v) in orow.iter_mut().zip(&mid[sy * n..(sy + 1) * n]) {
                    *o += v * wgt;
                }
            }
        }
        out
    }
}

/// For each of `n_out` output cells: the (source index, weight) pairs covering it, weights sum to 1.
fn area_weights(n_in: usize, n_out: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = n_in as f64 / n_out as f64;
    (0..n_out)
        .map(|o| {
            let (a, b) = (o as f64 * scale, (o + 1) as f64 * scale);
            let mut v = Vec::new();
            let mut i = a.floor() as usize;
            while (i as f64) < b && i < n_in {
                let cover = (b.min((i + 1) as f64) - a.max(i as f64)).max(0.0);
                if cover > 0.0 {
                    v.push((i, (cover / scale) as f32));
                }
                i += 1;
            }
            v
        })
        .collect()
}

/// Normalised Gaussian taps, radius `ceil(3 sigma)`.
pub fn gauss_kernel(sigma: f32) -> Vec<f32> {
    let r = (sigma * 3.0).ceil().max(1.0) as i32;
    let mut k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = k.iter().sum();
    for v in &mut k {
        *v /= s;
    }
    k
}

/// Bilinear upsample of a small scalar field to `w` x `h` (cell centres aligned).
pub fn upsample_field(small: &[f32], sw: usize, sh: usize, w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    let fx: Vec<(usize, usize, f32)> = (0..w)
        .map(|x| {
            let u = ((x as f32 + 0.5) * sw as f32 / w as f32 - 0.5).clamp(0.0, sw as f32 - 1.0);
            let i = u.floor() as usize;
            (i, (i + 1).min(sw - 1), u - i as f32)
        })
        .collect();
    for y in 0..h {
        let v = ((y as f32 + 0.5) * sh as f32 / h as f32 - 0.5).clamp(0.0, sh as f32 - 1.0);
        let j = v.floor() as usize;
        let (j1, fy) = ((j + 1).min(sh - 1), v - j as f32);
        let (r0, r1) = (&small[j * sw..(j + 1) * sw], &small[j1 * sw..(j1 + 1) * sw]);
        for (o, &(i0, i1, f)) in out[y * w..(y + 1) * w].iter_mut().zip(&fx) {
            let a = r0[i0] + (r0[i1] - r0[i0]) * f;
            let b = r1[i0] + (r1[i1] - r1[i0]) * f;
            *o = a + (b - a) * fy;
        }
    }
    out
}

/// Affine map from output to source pixel coordinates: `sx = a x + b y + c`, `sy = d x + e y + f`.
#[derive(Clone, Copy, Debug)]
pub struct Affine {
    pub m: [f64; 6],
}

impl Affine {
    pub fn identity() -> Self {
        Self { m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0] }
    }

    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        (self.m[0] * x + self.m[1] * y + self.m[2], self.m[3] * x + self.m[4] * y + self.m[5])
    }

    /// `self` after `other` (apply `other` first).
    pub fn after(&self, other: &Affine) -> Affine {
        let (a, b) = (&self.m, &other.m);
        Affine {
            m: [
                a[0] * b[0] + a[1] * b[3],
                a[0] * b[1] + a[1] * b[4],
                a[0] * b[2] + a[1] * b[5] + a[2],
                a[3] * b[0] + a[4] * b[3],
                a[3] * b[1] + a[4] * b[4],
                a[3] * b[2] + a[4] * b[5] + a[5],
            ],
        }
    }

    pub fn inverse(&self) -> Affine {
        let m = &self.m;
        let det = m[0] * m[4] - m[1] * m[3];
        let (ia, ib, id, ie) = (m[4] / det, -m[1] / det, -m[3] / det, m[0] / det);
        Affine { m: [ia, ib, -(ia * m[2] + ib * m[5]), id, ie, -(id * m[2] + ie * m[5])] }
    }
}

impl Image {
    /// Warp by `out_to_src`, bilinear; samples outside the source are `bg`.
    pub fn warp_affine(&self, out_to_src: &Affine, bg: Rgb) -> Image {
        let mut out = Image::new(self.w, self.h, bg);
        let (w, h) = (self.w as i64, self.h as i64);
        let m = out_to_src.m;
        for y in 0..self.h {
            let orow = out.row_mut(y);
            let yf = y as f64 + 0.5;
            for x in 0..self.w {
                let xf = x as f64 + 0.5;
                let sx = m[0] * xf + m[1] * yf + m[2] - 0.5;
                let sy = m[3] * xf + m[4] * yf + m[5] - 0.5;
                if sx < -1.0 || sy < -1.0 || sx > w as f64 || sy > h as f64 {
                    continue;
                }
                let (x0, y0) = (sx.floor() as i64, sy.floor() as i64);
                let (fx, fy) = ((sx - x0 as f64) as f32, (sy - y0 as f64) as f32);
                if x0 >= 0 && y0 >= 0 && x0 + 1 < w && y0 + 1 < h {
                    // interior: the four neighbours are real pixels
                    let i = (y0 as usize * self.w + x0 as usize) * 3;
                    let j = i + self.w * 3;
                    for c in 0..3 {
                        let top = self.px[i + c] * (1.0 - fx) + self.px[i + 3 + c] * fx;
                        let bot = self.px[j + c] * (1.0 - fx) + self.px[j + 3 + c] * fx;
                        orow[x * 3 + c] = top * (1.0 - fy) + bot * fy;
                    }
                } else {
                    let fetch = |xx: i64, yy: i64, c: usize| -> f32 {
                        if xx < 0 || yy < 0 || xx >= w || yy >= h {
                            bg[c]
                        } else {
                            self.px[(yy as usize * self.w + xx as usize) * 3 + c]
                        }
                    };
                    for c in 0..3 {
                        let top = fetch(x0, y0, c) * (1.0 - fx) + fetch(x0 + 1, y0, c) * fx;
                        let bot = fetch(x0, y0 + 1, c) * (1.0 - fx) + fetch(x0 + 1, y0 + 1, c) * fx;
                        orow[x * 3 + c] = top * (1.0 - fy) + bot * fy;
                    }
                }
            }
        }
        out
    }

    /// Output row `y` is source row `y + disp[y]` (linear blend of two rows); rows
    /// outside the source are `bg`. Moves content along the feed axis only.
    pub fn warp_rows(&self, disp: &[f32], bg: Rgb) -> Image {
        let mut out = Image::new(self.w, self.h, bg);
        let n = self.w * 3;
        for y in 0..self.h {
            let sy = y as f32 + disp[y];
            if sy < 0.0 || sy > (self.h - 1) as f32 {
                continue;
            }
            let (a, f) = (sy.floor() as usize, sy - sy.floor());
            let b = (a + 1).min(self.h - 1);
            let (ra, rb) = (&self.px[a * n..(a + 1) * n], &self.px[b * n..(b + 1) * n]);
            for ((o, &p), &q) in out.px[y * n..(y + 1) * n].iter_mut().zip(ra).zip(rb) {
                *o = p + (q - p) * f;
            }
        }
        out
    }
}
