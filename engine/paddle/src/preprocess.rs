//! Image preprocessing, bit-exact with the mlx-vlm / transformers path:
//! `smart_resize` to multiples of 28 within [min_pixels, max_pixels], Pillow
//! BICUBIC resize on 8-bit RGB (Pillow's fixed-point two-pass algorithm,
//! `libImaging/Resample.c`), x/255, (x - 0.5)/0.5, rounded to bf16, cut into
//! 14x14 patches in raster order.
//!
//! Patch layout here is [N][14][14][3] (row, column, channel) so a patch is
//! one row of the GEMM that implements the conv: the conv weight is stored
//! OHWI = [1152][14][14][3], i.e. the same K order.

use crate::num::f32_to_bf16;

pub const FACTOR: usize = 28;
pub const PATCH: usize = 14;

/// An 8-bit RGB image, rows top to bottom, 3 bytes per pixel.
#[derive(Clone)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Rgb {
    pub fn crop(&self, x: usize, y: usize, w: usize, h: usize) -> Rgb {
        let (x1, y1) = ((x + w).min(self.width), (y + h).min(self.height));
        let (w, h) = (x1 - x, y1 - y);
        let mut data = Vec::with_capacity(w * h * 3);
        for r in y..y1 {
            data.extend_from_slice(&self.data[(r * self.width + x) * 3..(r * self.width + x1) * 3]);
        }
        Rgb { width: w, height: h, data }
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct Grid {
    /// Patch rows and columns (each a multiple of 2).
    pub gh: usize,
    pub gw: usize,
}

impl Grid {
    pub fn patches(&self) -> usize {
        self.gh * self.gw
    }
    pub fn tokens(&self) -> usize {
        self.patches() / 4
    }
}

/// Python's round(): half to even.
fn py_round(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - x.signum() } else { r }
}

/// `smart_resize` from the model's image processor. Returns (height, width).
pub fn smart_resize(height: usize, width: usize, min_pixels: usize, max_pixels: usize) -> (usize, usize) {
    let f = FACTOR as f64;
    let (mut h, mut w) = (height as f64, width as f64);
    if h < f {
        w = py_round(w * f / h);
        h = f;
    }
    if w < f {
        h = py_round(h * f / w);
        w = f;
    }
    let mut hb = py_round(h / f) * f;
    let mut wb = py_round(w / f) * f;
    if hb * wb > max_pixels as f64 {
        let beta = (h * w / max_pixels as f64).sqrt();
        hb = (h / beta / f).floor() * f;
        wb = (w / beta / f).floor() * f;
    } else if hb * wb < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        hb = (h * beta / f).ceil() * f;
        wb = (w * beta / f).ceil() * f;
    }
    (hb as usize, wb as usize)
}

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Pillow `precompute_coeffs` + `normalize_coeffs_8bpc`: per output index,
/// (first input index, tap count) and fixed-point taps of width `ksize`.
fn coeffs(in_size: usize, out_size: usize) -> (Vec<(usize, usize)>, Vec<i32>, usize) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];
    let mut k = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // C casts truncate toward zero.
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
        let mut ww = 0.0;
        for (x, kx) in k.iter_mut().enumerate().take(xmax) {
            let w = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            *kx = w;
            ww += w;
        }
        for (x, kx) in k.iter().enumerate() {
            let v = if x < xmax && ww != 0.0 { kx / ww } else { 0.0 };
            let v = if x < xmax { v } else { 0.0 };
            let scaled = v * f64::from(1u32 << PRECISION_BITS);
            kk[xx * ksize + x] = if v < 0.0 { (-0.5 + scaled) as i32 } else { (0.5 + scaled) as i32 };
        }
        bounds.push((xmin, xmax));
    }
    (bounds, kk, ksize)
}

fn clip8(v: i32) -> u8 {
    if v >= (1 << PRECISION_BITS << 8) {
        255
    } else if v <= 0 {
        0
    } else {
        (v >> PRECISION_BITS) as u8
    }
}

/// Horizontal pass over `rows` source rows starting at `first`.
fn pass_h(img: &Rgb, out_w: usize, first: usize, rows: usize) -> Rgb {
    let (bh, kh, ksh) = coeffs(img.width, out_w);
    let mut data = vec![0u8; out_w * rows * 3];
    for yy in 0..rows {
        let src = &img.data[(yy + first) * img.width * 3..(yy + first + 1) * img.width * 3];
        for xx in 0..out_w {
            let (xmin, xmax) = bh[xx];
            let k = &kh[xx * ksh..xx * ksh + ksh];
            for c in 0..3 {
                let mut ss: i32 = 1 << (PRECISION_BITS - 1);
                for x in 0..xmax {
                    ss = ss.wrapping_add(i32::from(src[(x + xmin) * 3 + c]).wrapping_mul(k[x]));
                }
                data[(yy * out_w + xx) * 3 + c] = clip8(ss);
            }
        }
    }
    Rgb { width: out_w, height: rows, data }
}

/// Vertical pass; `shift` is subtracted from every source row bound.
fn pass_v(img: &Rgb, bv: &[(usize, usize)], kv: &[i32], ksv: usize, shift: usize) -> Rgb {
    let (w, out_h) = (img.width, bv.len());
    let mut data = vec![0u8; w * out_h * 3];
    for (yy, &(ymin, ymax)) in bv.iter().enumerate() {
        let ymin = ymin - shift;
        let k = &kv[yy * ksv..yy * ksv + ksv];
        for xx in 0..w {
            for c in 0..3 {
                let mut ss: i32 = 1 << (PRECISION_BITS - 1);
                for (y, &ky) in k.iter().enumerate().take(ymax) {
                    let p = img.data[((y + ymin) * w + xx) * 3 + c];
                    ss = ss.wrapping_add(i32::from(p).wrapping_mul(ky));
                }
                data[(yy * w + xx) * 3 + c] = clip8(ss);
            }
        }
    }
    Rgb { width: w, height: out_h, data }
}

/// Pillow 13 `Image.resize((w, h), Image.BICUBIC)` for an RGB image,
/// including its pass-order rule (vertical first when the height shrinks by
/// more than twice what the width shrinks; the order changes the rounding).
pub fn resize_bicubic(img: &Rgb, out_w: usize, out_h: usize) -> Rgb {
    let need_h = out_w != img.width;
    let need_v = out_h != img.height;
    let dy = img.height as i64 - out_h as i64;
    let dx = img.width as i64 - out_w as i64;
    let horizontal_first = !(dy > 0 && dy > dx * 2);
    let (bv, kv, ksv) = coeffs(img.height, out_h);
    if horizontal_first {
        let mut cur = img.clone();
        let mut shift = 0;
        if need_h {
            // Only the source rows the vertical pass reads.
            shift = bv[0].0;
            let last = bv[out_h - 1].0 + bv[out_h - 1].1;
            cur = pass_h(img, out_w, shift, last - shift);
        }
        if need_v {
            cur = pass_v(&cur, &bv, &kv, ksv, shift);
        }
        cur
    } else {
        let cur = if need_v { pass_v(img, &bv, &kv, ksv, 0) } else { img.clone() };
        if need_h { pass_h(&cur, out_w, 0, cur.height) } else { cur }
    }
}

/// bf16 bit patterns of ((v/255) - mean)/std for each byte value, computed in
/// f64 like numpy, then f32, then bf16 (mx.array(float64, dtype=bf16)).
fn norm_lut(mean: [f32; 3], std: [f32; 3]) -> [[u16; 256]; 3] {
    let mut lut = [[0u16; 256]; 3];
    for (c, row) in lut.iter_mut().enumerate() {
        for (v, out) in row.iter_mut().enumerate() {
            let x = (v as f64 / 255.0 - f64::from(mean[c])) / f64::from(std[c]);
            *out = f32_to_bf16(x as f32);
        }
    }
    lut
}

/// A preprocessed crop: bf16 patches [N][14][14][3] in raster patch order.
#[derive(Clone)]
pub struct Patches {
    pub grid: Grid,
    pub data: Vec<u16>,
}

pub fn preprocess(img: &Rgb, pre: &crate::config::Preprocess) -> Patches {
    let (h, w) = smart_resize(img.height, img.width, pre.min_pixels, pre.max_pixels);
    let r = if (w, h) == (img.width, img.height) { img.clone() } else { resize_bicubic(img, w, h) };
    let lut = norm_lut(pre.mean, pre.std);
    let grid = Grid { gh: h / PATCH, gw: w / PATCH };
    let mut data = vec![0u16; grid.patches() * PATCH * PATCH * 3];
    for gy in 0..grid.gh {
        for gx in 0..grid.gw {
            let base = (gy * grid.gw + gx) * PATCH * PATCH * 3;
            for py in 0..PATCH {
                let row = (gy * PATCH + py) * w;
                for px in 0..PATCH {
                    let s = (row + gx * PATCH + px) * 3;
                    let d = base + (py * PATCH + px) * 3;
                    for c in 0..3 {
                        data[d + c] = lut[c][usize::from(r.data[s + c])];
                    }
                }
            }
        }
    }
    Patches { grid, data }
}

/// Decode a PNG file to RGB (see `decode_png`).
pub fn load_png(path: &std::path::Path) -> Result<Rgb, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode_png(&b)
}

/// Encoded image formats `decode_image` accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Png,
    Jpeg,
    Ppm,
}

pub fn sniff(bytes: &[u8]) -> Option<Format> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(Format::Png)
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Some(Format::Jpeg)
    } else if bytes.starts_with(b"P6") {
        Some(Format::Ppm)
    } else {
        None
    }
}

/// Decode PNG, JPEG or binary PPM bytes to 8-bit RGB.
pub fn decode_image(bytes: &[u8]) -> Result<Rgb, String> {
    let img = match sniff(bytes) {
        Some(Format::Png) => decode_png(bytes)?,
        Some(Format::Jpeg) => decode_jpeg(bytes)?,
        Some(Format::Ppm) => decode_ppm(bytes)?,
        None => return Err("not a PNG, JPEG or PPM image".into()),
    };
    if img.width == 0 || img.height == 0 {
        return Err("empty image".into());
    }
    Ok(img)
}

/// Width and height from the image header, without decoding pixels.
pub fn image_dims(bytes: &[u8]) -> Result<(usize, usize), String> {
    match sniff(bytes) {
        Some(Format::Png) => {
            let rd = png::Decoder::new(std::io::Cursor::new(bytes)).read_info().map_err(|e| format!("png: {e}"))?;
            let i = rd.info();
            Ok((i.width as usize, i.height as usize))
        }
        Some(Format::Jpeg) => {
            let mut d = zune_jpeg::JpegDecoder::new(zune_core::bytestream::ZCursor::new(bytes));
            d.decode_headers().map_err(|e| format!("jpeg: {e:?}"))?;
            let i = d.info().ok_or("jpeg: no header")?;
            Ok((usize::from(i.width), usize::from(i.height)))
        }
        Some(Format::Ppm) => decode_ppm(bytes).map(|r| (r.width, r.height)),
        None => Err("not a PNG, JPEG or PPM image".into()),
    }
}

/// Baseline or progressive JPEG to RGB with zune-jpeg (grayscale is expanded
/// to RGB, as PIL's convert("RGB") does).
pub fn decode_jpeg(bytes: &[u8]) -> Result<Rgb, String> {
    use zune_core::colorspace::ColorSpace;
    let opts = zune_core::options::DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut d = zune_jpeg::JpegDecoder::new_with_options(zune_core::bytestream::ZCursor::new(bytes), opts);
    let data = d.decode().map_err(|e| format!("jpeg: {e:?}"))?;
    let i = d.info().ok_or("jpeg: no header")?;
    let (w, h) = (usize::from(i.width), usize::from(i.height));
    if data.len() != w * h * 3 {
        return Err(format!("jpeg: decoded {} bytes for {w}x{h} RGB", data.len()));
    }
    Ok(Rgb { width: w, height: h, data })
}

/// Decode an 8-bit PNG (gray, gray+alpha, RGB or RGBA, palette) to RGB.
/// Alpha is dropped, as PIL's convert("RGB") does; 16-bit samples keep their
/// high byte.
pub fn decode_png(bytes: &[u8]) -> Result<Rgb, String> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut rd = dec.read_info().map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; rd.output_buffer_size().ok_or("png too large")?];
    let info = rd.next_frame(&mut buf).map_err(|e| e.to_string())?;
    let (w, h) = (info.width as usize, info.height as usize);
    let ch = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => return Err("indexed png after EXPAND".into()),
    };
    let mut data = Vec::with_capacity(w * h * 3);
    for p in buf[..w * h * ch].chunks_exact(ch) {
        match ch {
            1 | 2 => data.extend_from_slice(&[p[0], p[0], p[0]]),
            _ => data.extend_from_slice(&p[..3]),
        }
    }
    Ok(Rgb { width: w, height: h, data })
}

/// Binary PPM (P6, maxval 255) file reader, for scratch test pages.
pub fn load_ppm(path: &std::path::Path) -> Result<Rgb, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode_ppm(&b)
}

pub fn decode_ppm(b: &[u8]) -> Result<Rgb, String> {
    let mut fields = Vec::new();
    let mut i = 0;
    while fields.len() < 4 {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < b.len() && b[i] == b'#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let s = i;
        while i < b.len() && !b[i].is_ascii_whitespace() {
            i += 1;
        }
        if s == i {
            return Err("truncated ppm header".into());
        }
        fields.push(String::from_utf8_lossy(&b[s..i]).into_owned());
    }
    i += 1;
    if fields[0] != "P6" || fields[3] != "255" {
        return Err("only P6/255 ppm supported".into());
    }
    let w: usize = fields[1].parse().map_err(|_| "ppm width")?;
    let h: usize = fields[2].parse().map_err(|_| "ppm height")?;
    let data = b.get(i..i + w * h * 3).ok_or("short ppm")?.to_vec();
    Ok(Rgb { width: w, height: h, data })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_matches_python() {
        // Values computed with the processor's smart_resize.
        assert_eq!(smart_resize(64, 124, 112896, 1003520), (252, 476));
        assert_eq!(smart_resize(3328, 2545, 112896, 1003520), (1120, 868));
        assert_eq!(smart_resize(272, 1230, 112896, 1003520), (280, 1232));
    }
}
