//! File encoding of a finished variant: colour or gray JPEG, or a 1-bit PNG.

use crate::image::Image;
use crate::jpeg::{Subsampling, encode_gray_exif, encode_rgb_exif};
use crate::stage::Output;

/// Encoded bytes, the file extension, and the format name for the manifest.
pub struct Encoded {
    pub bytes: Vec<u8>,
    pub ext: &'static str,
    pub format: &'static str,
}

pub fn encode(img: &Image, out: &Output) -> Encoded {
    let dpi = out.dpi.min(65535) as u16;
    match out.mode {
        "gray" => {
            let gray: Vec<u8> = img.luma().iter().map(|&v| (v + 0.5).clamp(0.0, 255.0) as u8).collect();
            Encoded {
                bytes: encode_gray_exif(img.w, img.h, &gray, out.quality, dpi, out.exif_orientation),
                ext: "jpg",
                format: "jpeg-gray",
            }
        }
        "bw" => Encoded { bytes: bilevel_png(img, out.threshold, out.dpi), ext: "png", format: "png-1bit" },
        _ => Encoded {
            bytes: encode_rgb_exif(img.w, img.h, &img.to_rgb8(), out.quality, Subsampling::S420, dpi, out.exif_orientation),
            ext: "jpg",
            format: "jpeg-rgb-420",
        },
    }
}

/// Plain 8-bit RGB PNG (for the clean reference pages and tests).
pub fn rgb_png(w: usize, h: usize, rgb: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut enc = png::Encoder::new(&mut buf, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    if let Ok(mut wr) = enc.write_header() {
        let _ = wr.write_image_data(rgb);
    }
    buf
}

/// 1-bit PNG, luma above `threshold` is white.
pub fn bilevel_png(img: &Image, threshold: u8, dpi: u32) -> Vec<u8> {
    let row_bytes = img.w.div_ceil(8);
    let mut bits = vec![0u8; row_bytes * img.h];
    let t = f32::from(threshold);
    for y in 0..img.h {
        let out = &mut bits[y * row_bytes..(y + 1) * row_bytes];
        for (x, p) in img.row(y).chunks_exact(3).enumerate() {
            let l = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
            if l > t {
                out[x / 8] |= 0x80 >> (x % 8);
            }
        }
    }
    let mut buf = Vec::new();
    let mut enc = png::Encoder::new(&mut buf, img.w as u32, img.h as u32);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::One);
    enc.set_compression(png::Compression::Fast);
    let ppm = (f64::from(dpi) / 0.0254).round() as u32;
    enc.set_pixel_dims(Some(png::PixelDimensions { xppu: ppm, yppu: ppm, unit: png::Unit::Meter }));
    if let Ok(mut wr) = enc.write_header() {
        let _ = wr.write_image_data(&bits);
    }
    buf
}
