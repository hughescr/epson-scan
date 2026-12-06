//! Image preprocessing, bit-exact with the reference (Qwen2-VL `smart_resize`,
//! Pillow's 8-bit bicubic resample, rescale/normalise, 16x16 patches in 2x2
//! merge-block order) plus the per-grid tables the vision encoder needs.
//!
//! All pages in a job share one size, so `Grid`, the interpolated position
//! embedding and the rotary table are computed once per job.

/// Patch side in pixels.
pub const PATCH: usize = 16;
/// Spatial merge (2x2 patches become one LLM token).
pub const MERGE: usize = 2;
/// Values per patch after folding the two identical temporal frames.
pub const PATCH_DIM: usize = 3 * PATCH * PATCH;

/// Model card (ATH-MaaS/OvisOCR2) values; the bundled preprocessor_config.json
/// defaults (65536 .. 16777216) are not what the authors run.
pub const MIN_PIXELS: usize = 448 * 448;
pub const MAX_PIXELS: usize = 2880 * 2880;

/// An RGB image, 8 bits per channel, row-major HWC.
#[derive(Clone)]
pub struct Rgb8 {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Rgb8 {
    pub fn decode(bytes: &[u8]) -> Result<Rgb8, String> {
        let img = image::load_from_memory(bytes).map_err(|e| format!("decode: {e}"))?;
        let rgb = img.to_rgb8();
        Ok(Rgb8 { width: rgb.width() as usize, height: rgb.height() as usize, data: rgb.into_raw() })
    }
}

/// Patch grid of a resized image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub height: usize,
    pub width: usize,
}

impl Grid {
    pub fn for_image(h: usize, w: usize, min_pixels: usize, max_pixels: usize) -> Grid {
        let (rh, rw) = smart_resize(h, w, PATCH * MERGE, min_pixels, max_pixels);
        Grid { height: rh / PATCH, width: rw / PATCH }
    }
    pub fn pixels_h(&self) -> usize {
        self.height * PATCH
    }
    pub fn pixels_w(&self) -> usize {
        self.width * PATCH
    }
    /// Patches (ViT sequence length) per page.
    pub fn patches(&self) -> usize {
        self.height * self.width
    }
    /// LLM image tokens per page.
    pub fn tokens(&self) -> usize {
        self.patches() / (MERGE * MERGE)
    }
}

/// Python `round` (half to even) on f64, as used by smart_resize.
fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 { 2.0 * (x / 2.0).round() } else { r }
}

/// Port of HF qwen2_vl `smart_resize` (as in mlx-vlm `_smart_resize_image`).
pub fn smart_resize(h: usize, w: usize, factor: usize, min_pixels: usize, max_pixels: usize) -> (usize, usize) {
    let (hf, wf, f) = (h as f64, w as f64, factor as f64);
    let mut hb = (round_half_even(hf / f) * f) as usize;
    let mut wb = (round_half_even(wf / f) * f) as usize;
    if hb * wb > max_pixels {
        let beta = (hf * wf / max_pixels as f64).sqrt();
        hb = factor.max(((hf / beta / f).floor() * f) as usize);
        wb = factor.max(((wf / beta / f).floor() * f) as usize);
    } else if hb * wb < min_pixels {
        let beta = (min_pixels as f64 / (hf * wf)).sqrt();
        hb = ((hf * beta / f).ceil() * f) as usize;
        wb = ((wf * beta / f).ceil() * f) as usize;
    }
    (hb, wb)
}

// ---------------------------------------------------------------------------
// Pillow 8-bit resample (libImaging/Resample.c), bicubic a = -0.5.

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn bicubic(x: f64) -> f64 {
    let a = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

struct Coeffs {
    ksize: usize,
    /// (xmin, count) per output sample.
    bounds: Vec<(usize, usize)>,
    /// Fixed-point weights, `ksize` per output sample.
    k: Vec<i32>,
}

fn precompute_coeffs(in_size: usize, out_size: usize) -> Coeffs {
    let support_base = 2.0f64;
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = support_base * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut k = vec![0i32; out_size * ksize];
    let mut w = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // C `(int)` truncation toward zero, then clamping.
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
        let mut ww = 0.0;
        for (x, wx) in w.iter_mut().enumerate().take(xmax) {
            let v = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            *wx = v;
            ww += v;
        }
        for x in 0..ksize {
            let v = if x < xmax && ww != 0.0 {
                w[x] / ww
            } else if x < xmax {
                w[x]
            } else {
                0.0
            };
            let s = v * f64::from(1u32 << PRECISION_BITS);
            k[xx * ksize + x] = if v < 0.0 { (-0.5 + s) as i32 } else { (0.5 + s) as i32 };
        }
        bounds.push((xmin, xmax));
    }
    Coeffs { ksize, bounds, k }
}

#[inline]
fn clip8(v: i32) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

/// Pillow `Image.resize((w, h), BICUBIC)` for an RGB image, bit-exact.
pub fn resize_bicubic(src: &Rgb8, out_w: usize, out_h: usize) -> Rgb8 {
    let need_h = out_w != src.width;
    let need_v = out_h != src.height;
    let ch = precompute_coeffs(src.width, out_w);
    let cv = precompute_coeffs(src.height, out_h);
    let half = 1i32 << (PRECISION_BITS - 1);
    // Rows of the source the vertical pass touches.
    let y_first = cv.bounds[0].0;
    let y_last = cv.bounds[out_h - 1].0 + cv.bounds[out_h - 1].1;
    let (tmp, tmp_w, row0) = if need_h {
        let rows = y_last - y_first;
        let mut t = vec![0u8; rows * out_w * 3];
        for (ty, trow) in t.chunks_exact_mut(out_w * 3).enumerate() {
            let srow = &src.data[(ty + y_first) * src.width * 3..][..src.width * 3];
            for xx in 0..out_w {
                let (xmin, n) = ch.bounds[xx];
                let k = &ch.k[xx * ch.ksize..][..n];
                let (mut s0, mut s1, mut s2) = (half, half, half);
                for (x, &kx) in k.iter().enumerate() {
                    let p = &srow[(xmin + x) * 3..][..3];
                    s0 += i32::from(p[0]) * kx;
                    s1 += i32::from(p[1]) * kx;
                    s2 += i32::from(p[2]) * kx;
                }
                trow[xx * 3] = clip8(s0);
                trow[xx * 3 + 1] = clip8(s1);
                trow[xx * 3 + 2] = clip8(s2);
            }
        }
        (t, out_w, y_first)
    } else {
        (src.data.clone(), src.width, 0)
    };
    if !need_v {
        return Rgb8 { width: tmp_w, height: out_h, data: tmp[..out_h * tmp_w * 3].to_vec() };
    }
    let mut out = vec![0u8; out_h * out_w * 3];
    for (yy, orow) in out.chunks_exact_mut(out_w * 3).enumerate() {
        let (ymin, n) = cv.bounds[yy];
        let ymin = ymin - row0;
        let k = &cv.k[yy * cv.ksize..][..n];
        for xx in 0..out_w * 3 {
            let mut s = half;
            for (y, &ky) in k.iter().enumerate() {
                s += i32::from(tmp[(ymin + y) * tmp_w * 3 + xx]) * ky;
            }
            orow[xx] = clip8(s);
        }
    }
    Rgb8 { width: out_w, height: out_h, data: out }
}

/// Resizes to the grid and writes normalised patches, `[patches, 768]` f32,
/// patch order (block_row, block_col, sub_row, sub_col), per-patch layout
/// (channel, y, x). The reference's two identical temporal frames are folded
/// into the patch-embedding weights instead (see `vision.rs`).
pub fn patchify(img: &Rgb8, grid: Grid, out: &mut [f32]) {
    let resized =
        if img.width == grid.pixels_w() && img.height == grid.pixels_h() { img.clone() } else { resize_bicubic(img, grid.pixels_w(), grid.pixels_h()) };
    assert_eq!(out.len(), grid.patches() * PATCH_DIM);
    let w = grid.pixels_w();
    let (bh, bw) = (grid.height / MERGE, grid.width / MERGE);
    // (x / 255 - 0.5) / 0.5 in f32, matching numpy's f32 arithmetic order:
    // x * (1/255) then (v - 0.5) / 0.5.
    let rescale = 1.0_f32 / 255.0;
    let mut lut = [0f32; 256];
    for (i, v) in lut.iter_mut().enumerate() {
        *v = ((i as f32) * rescale - 0.5) / 0.5;
    }
    let mut n = 0;
    for by in 0..bh {
        for bx in 0..bw {
            for sy in 0..MERGE {
                for sx in 0..MERGE {
                    let py = (by * MERGE + sy) * PATCH;
                    let px = (bx * MERGE + sx) * PATCH;
                    let dst = &mut out[n * PATCH_DIM..][..PATCH_DIM];
                    for c in 0..3 {
                        for y in 0..PATCH {
                            let row = &resized.data[((py + y) * w + px) * 3..][..PATCH * 3];
                            for x in 0..PATCH {
                                dst[c * PATCH * PATCH + y * PATCH + x] = lut[row[x * 3 + c] as usize];
                            }
                        }
                    }
                    n += 1;
                }
            }
        }
    }
}

/// Bilinear interpolation of the learned 48x48 position table onto the grid
/// (mlx-vlm `fast_pos_embed_interpolate`), returned in merge-block patch order,
/// `[patches, dim]`. Computed in f32 (the reference does it in bf16).
pub fn interpolate_pos_embed(table: &[f32], side: usize, dim: usize, grid: Grid) -> Vec<f32> {
    let lin = |n: usize| -> Vec<f32> {
        if n == 1 {
            return vec![0.0];
        }
        (0..n).map(|i| (side - 1) as f32 * i as f32 / (n - 1) as f32).collect()
    };
    let (hs, ws) = (lin(grid.height), lin(grid.width));
    let mut out = vec![0f32; grid.patches() * dim];
    let (bh, bw) = (grid.height / MERGE, grid.width / MERGE);
    let mut n = 0;
    for by in 0..bh {
        for bx in 0..bw {
            for sy in 0..MERGE {
                for sx in 0..MERGE {
                    let (r, c) = (by * MERGE + sy, bx * MERGE + sx);
                    let (h, w) = (hs[r], ws[c]);
                    let (h0, w0) = (h as usize, w as usize);
                    let (h1, w1) = ((h0 + 1).min(side - 1), (w0 + 1).min(side - 1));
                    let (dh, dw) = (h - h0 as f32, w - w0 as f32);
                    let wts = [(1.0 - dh) * (1.0 - dw), (1.0 - dh) * dw, dh * (1.0 - dw), dh * dw];
                    let idx = [h0 * side + w0, h0 * side + w1, h1 * side + w0, h1 * side + w1];
                    let dst = &mut out[n * dim..][..dim];
                    for (wt, id) in wts.iter().zip(idx) {
                        let src = &table[id * dim..][..dim];
                        for (d, s) in dst.iter_mut().zip(src) {
                            *d += wt * s;
                        }
                    }
                    n += 1;
                }
            }
        }
    }
    out
}

/// 2D rotary angles for the ViT, `[patches, head_dim/2]`: the first half
/// uses the patch row, the second the column, each with
/// inv_freq = 10000^(-2i/(head_dim/2)).
pub fn vision_rope_angles(grid: Grid, head_dim: usize) -> Vec<f32> {
    let half = head_dim / 2; // 32
    let q = half / 2; // 16 frequencies per axis
    let inv: Vec<f32> = (0..q).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / half as f32)).collect();
    let (bh, bw) = (grid.height / MERGE, grid.width / MERGE);
    let mut out = Vec::with_capacity(grid.patches() * half);
    for by in 0..bh {
        for bx in 0..bw {
            for sy in 0..MERGE {
                for sx in 0..MERGE {
                    let (r, c) = ((by * MERGE + sy) as f32, (bx * MERGE + sx) as f32);
                    out.extend(inv.iter().map(|f| r * f));
                    out.extend(inv.iter().map(|f| c * f));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_page() {
        // 300 dpi US-letter scan at the model-card limits.
        assert_eq!(smart_resize(3328, 2545, 32, MIN_PIXELS, MAX_PIXELS), (3264, 2496));
        // Bundled preprocessor_config defaults keep it at native size.
        assert_eq!(smart_resize(3328, 2545, 32, 65536, 16_777_216), (3328, 2560));
        assert_eq!(smart_resize(360, 900, 32, MIN_PIXELS, MAX_PIXELS), (352, 896));
    }

    #[test]
    fn grid_tokens() {
        let g = Grid::for_image(3328, 2545, MIN_PIXELS, MAX_PIXELS);
        assert_eq!((g.height, g.width, g.patches(), g.tokens()), (204, 156, 31824, 7956));
    }

    #[test]
    fn bicubic_identity_and_constant() {
        let img = Rgb8 { width: 5, height: 4, data: vec![77; 60] };
        let r = resize_bicubic(&img, 3, 7);
        assert!(r.data.iter().all(|&v| v == 77));
    }
}
