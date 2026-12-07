//! Image preprocessing, bit-exact with the reference (Qwen2-VL `smart_resize`,
//! Pillow's 8-bit bicubic resample, rescale/normalise, 16x16 patches in 2x2
//! merge-block order) plus the per-grid tables the vision encoder needs.
//!
//! Pages of one patch grid share `Grid`, the interpolated position embedding
//! and the rotary table, so these are computed per grid (once for each
//! vision batch size of that grid in a job), not per page.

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

/// Longest source side accepted, checked from the image header before decoding.
pub const MAX_SOURCE_SIDE: usize = 40_000;
/// Most source pixels accepted, checked from the image header before decoding.
pub const MAX_SOURCE_PIXELS: usize = 250_000_000;
/// Largest long-to-short side ratio the model's image processor accepts.
pub const MAX_ASPECT_RATIO: f64 = 200.0;

/// Source size limits, checked from the header before any pixel buffer is
/// allocated: no zero side, no side above `MAX_SOURCE_SIDE`, at most
/// `MAX_SOURCE_PIXELS` pixels.
pub fn check_source_dims(width: usize, height: usize) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err(format!("empty image ({width}x{height})"));
    }
    if width > MAX_SOURCE_SIDE || height > MAX_SOURCE_SIDE {
        return Err(format!("image is {width}x{height} px: a side above {MAX_SOURCE_SIDE} px"));
    }
    if width.checked_mul(height).is_none_or(|n| n > MAX_SOURCE_PIXELS) {
        return Err(format!("image is {width}x{height} px: more than {MAX_SOURCE_PIXELS} pixels"));
    }
    Ok(())
}

/// A reader for `bytes` with the format guessed from its content and
/// `image`'s default limits: no side limit (`check_source_dims` decides),
/// and its 512 MiB `max_alloc`, which caps the decoders' internal buffers
/// (PNG ancillary chunks such as a compressed ICC profile). The output
/// buffer, sized by `DynamicImage::from_decoder` after `check_source_dims`
/// passed, is not subject to it.
fn reader(bytes: &[u8]) -> Result<image::ImageReader<std::io::Cursor<&[u8]>>, String> {
    image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().map_err(|e| format!("{e}"))
}

/// Image dimensions from the header only, (height, width); an error for a
/// size outside `check_source_dims`.
pub fn header_dims(bytes: &[u8]) -> Result<(usize, usize), String> {
    let (w, h) = reader(bytes)?.into_dimensions().map_err(|e| format!("{e}"))?;
    let (w, h) = (w as usize, h as usize);
    check_source_dims(w, h)?;
    Ok((h, w))
}

/// An RGB image, 8 bits per channel, row-major HWC.
#[derive(Clone)]
pub struct Rgb8 {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Rgb8 {
    /// Decode JPEG or PNG bytes to RGB8. The size is checked from the header
    /// (`check_source_dims`) before the pixel buffer is allocated; the pixels
    /// are what `image::load_from_memory` gives.
    pub fn decode(bytes: &[u8]) -> Result<Rgb8, String> {
        use image::ImageDecoder;
        let decoder = reader(bytes)?.into_decoder().map_err(|e| format!("decode: {e}"))?;
        let (w, h) = decoder.dimensions();
        check_source_dims(w as usize, h as usize)?;
        let img = image::DynamicImage::from_decoder(decoder).map_err(|e| format!("decode: {e}"))?;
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
    /// `for_image` for header dimensions that size prompts and GPU buffers:
    /// an error, before anything is allocated, for a source outside
    /// `check_source_dims`, an aspect ratio the model's processor rejects, or
    /// a grid above `max_pixels`.
    ///
    /// Aspect rule: OvisOCR2's processor (`Qwen2VLImageProcessorFast`, run in
    /// the reference as mlx-vlm 0.8.3
    /// `models/qwen3_vl/processing_qwen3_vl.py::_smart_resize_image`, a port of
    /// transformers `qwen2_vl/image_processing_qwen2_vl.py::smart_resize`)
    /// raises `ValueError` when `max(h, w) / min(h, w) > 200`. Within that
    /// ratio its `max_pixels` branch needs no one-cell floor once
    /// `max_pixels >= 200 * 32^2 = 204,800` (the card's 2880^2 included), so
    /// the result stays within `max_pixels`. Below that, and where the
    /// `min_pixels` branch rounds a strip up past a `max_pixels` close to
    /// `min_pixels` (169 x 1 at 448^2 gives 5824 x 64), the processor would
    /// overshoot; the engine rejects those instead, so a grid never exceeds
    /// `max_pixels`.
    pub fn checked(h: usize, w: usize, min_pixels: usize, max_pixels: usize) -> Result<Grid, String> {
        check_source_dims(w, h)?;
        if h.max(w) as f64 / h.min(w) as f64 > MAX_ASPECT_RATIO {
            return Err(format!("image is {w}x{h} px: aspect ratio above {MAX_ASPECT_RATIO}:1"));
        }
        let (rh, rw) = smart_resize(h, w, PATCH * MERGE, min_pixels, max_pixels);
        if rh == 0 || rw == 0 || rh.checked_mul(rw).is_none_or(|a| a > max_pixels) {
            return Err(format!("image is {w}x{h} px: resize target {rw}x{rh} is outside max_pixels {max_pixels}"));
        }
        Ok(Grid { height: rh / PATCH, width: rw / PATCH })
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

    // ------------------------------------------------ header limits and aspect

    fn crc32(bytes: &[u8]) -> u32 {
        let mut c = !0u32;
        for &b in bytes {
            c ^= u32::from(b);
            for _ in 0..8 {
                c = if c & 1 != 0 { (c >> 1) ^ 0xedb8_8320 } else { c >> 1 };
            }
        }
        !c
    }

    /// A PNG whose IHDR declares `w` x `h` 8-bit RGBA but whose IDAT holds a
    /// few bytes only: what a hostile item looks like.
    fn png_header_only(w: u32, h: u32) -> Vec<u8> {
        let mut v = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = w.to_be_bytes().to_vec();
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        for (kind, data) in [(b"IHDR", ihdr), (b"IDAT", vec![0x78, 0x9c, 0x63, 0, 0, 0, 1, 0, 1]), (b"IEND", Vec::new())] {
            v.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let start = v.len();
            v.extend_from_slice(kind);
            v.extend_from_slice(&data);
            let crc = crc32(&v[start..]);
            v.extend_from_slice(&crc.to_be_bytes());
        }
        v
    }

    /// A real, fully decodable white grey PNG of `w` x `h`.
    fn png_grey(w: u32, h: u32) -> Vec<u8> {
        let img = image::GrayImage::from_pixel(w, h, image::Luma([255]));
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    /// A baseline greyscale JPEG declaring `w` x `h` (every block "DC 0, EOB").
    fn jpeg_grey(w: u16, h: u16) -> Vec<u8> {
        let mut v = vec![0xff, 0xd8, 0xff, 0xdb, 0, 67, 0];
        v.extend_from_slice(&[1u8; 64]);
        v.extend_from_slice(&[0xff, 0xc0, 0, 11, 8]);
        v.extend_from_slice(&h.to_be_bytes());
        v.extend_from_slice(&w.to_be_bytes());
        v.extend_from_slice(&[1, 1, 0x11, 0]);
        for class in [0x00u8, 0x10] {
            v.extend_from_slice(&[0xff, 0xc4, 0, 20, class, 1]);
            v.extend_from_slice(&[0u8; 15]);
            v.push(0);
        }
        v.extend_from_slice(&[0xff, 0xda, 0, 8, 1, 1, 0x00, 0, 63, 0]);
        let blocks = usize::from(w).div_ceil(8) * usize::from(h).div_ceil(8);
        v.extend(std::iter::repeat_n(0u8, (blocks * 2).div_ceil(8)));
        v.extend_from_slice(&[0xff, 0xd9]);
        v
    }

    fn rejects<T>(r: Result<T, String>, want: &str, what: &str) {
        match r {
            Ok(_) => panic!("{what}: accepted, want an error containing {want:?}"),
            Err(e) => assert!(e.contains(want), "{what}: error {e:?} does not contain {want:?}"),
        }
    }

    #[test]
    fn source_limits_are_checked_from_the_header() {
        let side = "a side above 40000 px";
        let pixels = "more than 250000000 pixels";
        for (bytes, want, what) in [
            (png_header_only(50_000, 50_000), side, "png 50000x50000"),
            (png_header_only(16_000, 16_000), pixels, "png 16000x16000"),
            (png_grey(40_001, 1), side, "png 40001x1"),
            (jpeg_grey(40_001, 8), side, "jpeg 40001x8"),
            (jpeg_grey(16_000, 16_000), pixels, "jpeg 16000x16000"),
        ] {
            rejects(header_dims(&bytes), want, &format!("{what} dims"));
            rejects(Rgb8::decode(&bytes).map(|_| ()), want, &format!("{what} decode"));
        }
        // At the limit: a 40000 px side decodes.
        let ok = Rgb8::decode(&png_grey(40_000, 1)).unwrap();
        assert_eq!((ok.width, ok.height, ok.data.len()), (40_000, 1, 120_000));
        assert_eq!(header_dims(&jpeg_grey(40_000, 8)), Ok((8, 40_000)));
        // Grid sizing from header dimensions applies the same limits.
        rejects(Grid::checked(1, 40_001, MIN_PIXELS, MAX_PIXELS), side, "grid 40001 wide");
        rejects(Grid::checked(16_000, 16_000, MIN_PIXELS, MAX_PIXELS), pixels, "grid 16000 square");
        rejects(Grid::checked(0, 100, MIN_PIXELS, MAX_PIXELS), "empty", "grid zero side");
    }

    /// `smart_resize` as OvisOCR2's processor runs it: mlx-vlm 0.8.3
    /// `models/qwen3_vl/processing_qwen3_vl.py::_smart_resize_image`, a port
    /// of transformers' `qwen2_vl/image_processing_qwen2_vl.py::smart_resize`.
    /// Its `ValueError` (aspect ratio over 200) is `None`.
    fn processor_smart_resize(h: usize, w: usize, min_pixels: usize, max_pixels: usize) -> Option<(usize, usize)> {
        let (hf, wf, f) = (h as f64, w as f64, 32.0);
        if hf.max(wf) / hf.min(wf) > 200.0 {
            return None;
        }
        let (mut hb, mut wb) = (round_half_even(hf / f) * f, round_half_even(wf / f) * f);
        if hb * wb > max_pixels as f64 {
            let beta = (hf * wf / max_pixels as f64).sqrt();
            hb = f.max((hf / beta / f).floor() * f);
            wb = f.max((wf / beta / f).floor() * f);
        } else if hb * wb < min_pixels as f64 {
            let beta = (min_pixels as f64 / (hf * wf)).sqrt();
            hb = (hf * beta / f).ceil() * f;
            wb = (wf * beta / f).ceil() * f;
        }
        Some((hb as usize, wb as usize))
    }

    /// (short, long) sizes around the 200:1 limit, up to the 40000 px side limit.
    fn extreme_sizes() -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        for short in (1usize..=64).chain((65..=200).step_by(9)) {
            let edge = short * 200;
            for long in [edge.saturating_sub(31), edge - 1, edge, edge + 1, edge + 17, edge * 3 / 2, short * 150, short * 199] {
                if long >= short && long <= MAX_SOURCE_SIDE {
                    v.push((short, long));
                }
            }
        }
        v
    }

    /// The `max_pixels` values the server accepts at the edges of its range,
    /// the model card's and the bundled default.
    const CAPS: [usize; 8] = [200_704, 204_799, 204_800, 250_000, 1_048_576, 4_194_304, MAX_PIXELS, 16_777_216];

    #[test]
    fn aspect_rule_follows_the_processor() {
        let (mut accepted, mut rejected) = (0, 0);
        for (short, long) in extreme_sizes() {
            for (h, w) in [(short, long), (long, short)] {
                let ours = Grid::checked(h, w, MIN_PIXELS, MAX_PIXELS);
                match processor_smart_resize(h, w, MIN_PIXELS, MAX_PIXELS) {
                    Some((rh, rw)) => {
                        assert_eq!(ours, Ok(Grid { height: rh / PATCH, width: rw / PATCH }), "{w}x{h}: the processor accepts");
                        accepted += 1;
                    }
                    None => {
                        rejects(ours, "aspect ratio above 200:1", &format!("{w}x{h}"));
                        rejected += 1;
                    }
                }
            }
        }
        assert!(accepted > 500 && rejected > 300, "{accepted} accepted, {rejected} rejected");
    }

    #[test]
    fn accepted_grids_never_exceed_max_pixels() {
        let far = [(1, 40_000), (4, 40_000), (32, 40_000), (20, 39_000), (100, 20_000), (200, 40_000), (6250, 40_000), (15811, 15811)];
        let mut checked = 0;
        for (short, long) in extreme_sizes().into_iter().chain(far) {
            for (h, w) in [(short, long), (long, short)] {
                for max_pixels in CAPS {
                    if let Ok(g) = Grid::checked(h, w, MIN_PIXELS, max_pixels) {
                        let (rh, rw) = (g.pixels_h(), g.pixels_w());
                        assert!(g.height % MERGE == 0 && g.width % MERGE == 0 && g.height > 0 && g.width > 0, "{w}x{h}: {g:?}");
                        assert!(rh * rw <= max_pixels, "{w}x{h} at max_pixels {max_pixels}: grid {rw}x{rh} = {} px", rh * rw);
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 4000, "{checked} accepted grids checked");
    }

    #[test]
    fn bicubic_identity_and_constant() {
        let img = Rgb8 { width: 5, height: 4, data: vec![77; 60] };
        let r = resize_bicubic(&img, 3, 7);
        assert!(r.data.iter().all(|&v| v == 77));
    }
}
