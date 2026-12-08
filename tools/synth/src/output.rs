//! File encoding of a finished variant: a colour or gray JPEG, always.
//!
//! The Epson scanner delivers JPEG, and so does everything downstream (`scand` embeds the scanner's JPEG
//! as it is and rewrites its EXIF orientation tag), so a variant is never written as another format. A
//! black-and-white scan (the `colour_mode` stage in `bw`) is the page thresholded to pure black and white
//! and then coded as a gray JPEG at the variant's quality, which is what a JPEG-delivering scanner returns
//! for a bilevel page: the pixels before coding are exactly 0 and 255, and coding adds the ringing a
//! reader meets on a real one. The pixel values in the file are therefore not exactly 0 and 255.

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
        "bw" => Encoded {
            bytes: encode_gray_exif(img.w, img.h, &bilevel(img, out.threshold), out.quality, dpi, out.exif_orientation),
            ext: "jpg",
            format: "jpeg-gray-bilevel",
        },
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

/// One byte per pixel: 255 where the luma is above `threshold`, else 0.
pub fn bilevel(img: &Image, threshold: u8) -> Vec<u8> {
    let t = f32::from(threshold);
    let mut out = Vec::with_capacity(img.w * img.h);
    for y in 0..img.h {
        out.extend(img.row(y).chunks_exact(3).map(|p| if 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2] > t { 255 } else { 0 }));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stripes() -> Image {
        // 16 x 8: left half dark gray (90), right half light gray (200)
        let mut img = Image::new(16, 8, [200.0; 3]);
        for y in 0..8 {
            for p in img.row_mut(y).chunks_exact_mut(3).take(8) {
                p.fill(90.0);
            }
        }
        img
    }

    #[test]
    fn bilevel_thresholds_the_luma() {
        let img = stripes();
        let low = bilevel(&img, 128);
        assert_eq!(low.len(), 16 * 8);
        assert!(low.chunks(16).all(|r| r[..8].iter().all(|&v| v == 0) && r[8..].iter().all(|&v| v == 255)));
        assert!(bilevel(&img, 80).iter().all(|&v| v == 255), "luma 90 is above 80");
        assert!(bilevel(&img, 210).iter().all(|&v| v == 0), "luma 200 is not above 210");
    }

    #[test]
    fn a_bilevel_variant_is_a_gray_jpeg_with_its_orientation_tag() {
        let out = Output { quality: 92, mode: "bw", threshold: 128, dpi: 300, exif_orientation: Some(6) };
        let e = encode(&stripes(), &out);
        assert_eq!((e.ext, e.format), ("jpg", "jpeg-gray-bilevel"));
        assert_eq!(&e.bytes[..2], &[0xFF, 0xD8], "JPEG start of image");
        assert_eq!(&e.bytes[e.bytes.len() - 2..], &[0xFF, 0xD9], "JPEG end of image: the scanner path's completeness check");
        assert!(e.bytes.windows(6).any(|w| w == b"Exif\0\0"), "the EXIF orientation tag is kept");
    }
}
