//! Block crops through the real `ImageIO` decoder, on the synthetic fixture
//! `tests/fixtures/vision/upright.jpg` (900 x 360, black generated text on
//! white; `upright.png` is the same picture, lossless).
//!
//! The crops are PNG, which the test reads back with its own small decoder
//! (zlib from `flate2`), so the crop's pixels are checked independently of
//! `ImageIO`.
//!
//! Like the Vision tests, these follow the sandbox-skip pattern: `ImageIO`
//! may not run inside the Claude command sandbox. A probe decodes the fixture
//! first; if that fails while the sandbox's `SANDBOX_RUNTIME` variable is set,
//! the test prints a message and returns. Outside the sandbox a failed probe
//! fails the tests.

use std::fs;
use std::io::Read;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use flate2::read::ZlibDecoder;
use scand::imageio::{DecodedImage, ImageError, PixelRect};
use scand::pipeline::crop::{Cutter, ImageIoCutter, ScaledRect};

fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/tests/fixtures/vision/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"))
}

fn rect(x: u32, y: u32, width: u32, height: u32) -> PixelRect {
    PixelRect {
        x,
        y,
        width,
        height,
    }
}

/// `true` if `ImageIO` works here. When it does not, every call prints a
/// distinct `SKIPPED:` line naming the test (the thread is named after it)
/// and how many tests have been skipped so far, so that a run that proved
/// nothing cannot pass for one that did: `grep SKIPPED` finds them.
fn decoder_available() -> bool {
    static SKIPPED: AtomicUsize = AtomicUsize::new(0);
    let available = probe_decoder();
    if !available {
        let n = SKIPPED.fetch_add(1, Ordering::SeqCst) + 1;
        eprintln!(
            "SKIPPED: {} did not run: ImageIO is unavailable in this sandbox ({n} skipped so far in this binary)",
            std::thread::current().name().unwrap_or("(unnamed)")
        );
    }
    available
}

fn probe_decoder() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        let probe = DecodedImage::decode(&fixture("upright.jpg"))
            .and_then(|image| image.crop_png(rect(0, 0, 8, 8)));
        match probe {
            Ok(_) => true,
            Err(e) if std::env::var_os("SANDBOX_RUNTIME").is_some() => {
                eprintln!("SKIPPING real crop tests: ImageIO does not run in this sandbox ({e})");
                false
            }
            Err(e) => panic!("the ImageIO probe failed with an unexpected error: {e}"),
        }
    })
}

// ---- a small PNG reader -------------------------------------------------------

struct Png {
    width: usize,
    height: usize,
    channels: usize,
    /// `height` rows of `width * channels` bytes.
    pixels: Vec<u8>,
}

impl Png {
    /// The first channel (the grey level, or red) of one pixel.
    fn level(&self, x: usize, y: usize) -> u8 {
        self.pixels[(y * self.width + x) * self.channels]
    }

    fn pixel(&self, x: usize, y: usize) -> &[u8] {
        let at = (y * self.width + x) * self.channels;
        &self.pixels[at..at + self.channels]
    }
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (ia, ib, ic) = (i32::from(a), i32::from(b), i32::from(c));
    let p = ia + ib - ic;
    let (pa, pb, pc) = ((p - ia).abs(), (p - ib).abs(), (p - ic).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Decode a non-interlaced 8-bit PNG (grey, grey + alpha, RGB or RGBA).
fn read_png(bytes: &[u8]) -> Png {
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "not a PNG");
    let mut at = 8;
    let (mut width, mut height, mut channels) = (0, 0, 0);
    let mut idat = Vec::new();
    while at + 8 <= bytes.len() {
        let length = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let kind = &bytes[at + 4..at + 8];
        let body = &bytes[at + 8..at + 8 + length];
        match kind {
            b"IHDR" => {
                width = u32::from_be_bytes(body[0..4].try_into().unwrap()) as usize;
                height = u32::from_be_bytes(body[4..8].try_into().unwrap()) as usize;
                assert_eq!(body[8], 8, "8-bit samples only");
                assert_eq!(body[12], 0, "no interlacing");
                channels = match body[9] {
                    0 => 1,
                    2 => 3,
                    4 => 2,
                    6 => 4,
                    other => panic!("colour type {other} is not handled"),
                };
            }
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        at += 12 + length;
    }
    let mut raw = Vec::new();
    ZlibDecoder::new(&idat[..])
        .read_to_end(&mut raw)
        .expect("valid zlib data");
    let stride = width * channels;
    assert_eq!(raw.len(), height * (stride + 1), "decoded size");
    let mut pixels = vec![0u8; height * stride];
    for y in 0..height {
        let filter = raw[y * (stride + 1)];
        for i in 0..stride {
            let x = raw[y * (stride + 1) + 1 + i];
            let left = if i >= channels {
                pixels[y * stride + i - channels]
            } else {
                0
            };
            let up = if y > 0 {
                pixels[(y - 1) * stride + i]
            } else {
                0
            };
            let up_left = if y > 0 && i >= channels {
                pixels[(y - 1) * stride + i - channels]
            } else {
                0
            };
            pixels[y * stride + i] = match filter {
                0 => x,
                1 => x.wrapping_add(left),
                2 => x.wrapping_add(up),
                3 => x.wrapping_add(
                    u8::try_from(u16::midpoint(u16::from(left), u16::from(up))).unwrap(),
                ),
                4 => x.wrapping_add(paeth(left, up, up_left)),
                other => panic!("filter {other}"),
            };
        }
    }
    Png {
        width,
        height,
        channels,
        pixels,
    }
}

// ---- tests --------------------------------------------------------------------

#[test]
fn the_decoder_reports_the_pixel_size_of_the_page() {
    if !decoder_available() {
        return;
    }
    let image = DecodedImage::decode(&fixture("upright.jpg")).unwrap();
    assert_eq!((image.width(), image.height()), (900, 360));
}

#[test]
fn a_crop_is_a_png_of_exactly_the_requested_size() {
    if !decoder_available() {
        return;
    }
    let image = DecodedImage::decode(&fixture("upright.jpg")).unwrap();
    let bytes = image.crop_png(rect(100, 50, 200, 120)).unwrap();
    assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    let png = read_png(&bytes);
    assert_eq!((png.width, png.height), (200, 120));
}

#[test]
fn crop_pixels_are_the_page_pixels_at_full_resolution() {
    if !decoder_available() {
        return;
    }
    let image = DecodedImage::decode(&fixture("upright.jpg")).unwrap();
    // Page pixel (45, 60) is black text and (50, 60) is white paper in the
    // lossless fixture; in the crop that starts at (40, 55) they are (5, 5)
    // and (10, 5).
    let reference = read_png(&fixture("upright.png"));
    assert_eq!(reference.level(45, 60), 0);
    assert_eq!(reference.level(50, 60), 255);
    let crop = read_png(&image.crop_png(rect(40, 55, 40, 10)).unwrap());
    assert_eq!((crop.width, crop.height), (40, 10));
    assert!(crop.level(5, 5) < 40, "text pixel is {}", crop.level(5, 5));
    assert!(
        crop.level(10, 5) > 215,
        "paper pixel is {}",
        crop.level(10, 5)
    );

    // A bigger crop against the lossless picture: the JPEG differs from it
    // only by a little coding noise, so no pixel is off by much and the mean
    // difference is tiny. A downscaled source or an offset crop would fail.
    let (x0, y0) = (30usize, 40usize);
    let big = read_png(&image.crop_png(rect(30, 40, 300, 120)).unwrap());
    let (mut worst, mut total) = (0u32, 0u64);
    for y in 0..big.height {
        for x in 0..big.width {
            let d = u32::from(big.level(x, y).abs_diff(reference.level(x0 + x, y0 + y)));
            worst = worst.max(d);
            total += u64::from(d);
        }
    }
    let pixels = u64::try_from(big.width * big.height).unwrap();
    // Both counts are far below 2^52, so the float division is exact enough.
    #[allow(clippy::cast_precision_loss)]
    let mean = total as f64 / pixels as f64;
    assert!(worst <= 64, "worst pixel difference {worst}");
    assert!(mean < 2.0, "mean pixel difference {mean}");
}

#[test]
fn a_crop_equals_the_same_region_of_the_whole_page_crop() {
    if !decoder_available() {
        return;
    }
    let image = DecodedImage::decode(&fixture("upright.jpg")).unwrap();
    let whole = read_png(&image.crop_png(rect(0, 0, 900, 360)).unwrap());
    assert_eq!((whole.width, whole.height), (900, 360));
    let part = read_png(&image.crop_png(rect(37, 41, 123, 77)).unwrap());
    assert_eq!((part.width, part.height), (123, 77));
    assert_eq!(part.channels, whole.channels);
    for y in 0..part.height {
        for x in 0..part.width {
            assert_eq!(part.pixel(x, y), whole.pixel(37 + x, 41 + y), "({x}, {y})");
        }
    }
}

#[test]
fn many_crops_come_from_one_decode_and_repeat_exactly() {
    if !decoder_available() {
        return;
    }
    let image = DecodedImage::decode(&fixture("upright.jpg")).unwrap();
    let first = image.crop_png(rect(10, 10, 64, 64)).unwrap();
    let other = image.crop_png(rect(200, 100, 50, 30)).unwrap();
    let again = image.crop_png(rect(10, 10, 64, 64)).unwrap();
    assert_eq!(first, again);
    assert_ne!(first, other);
}

#[test]
fn a_rectangle_outside_the_image_or_without_area_is_an_error_not_a_panic() {
    if !decoder_available() {
        return;
    }
    let image = DecodedImage::decode(&fixture("upright.jpg")).unwrap();
    for bad in [
        rect(0, 0, 0, 10),
        rect(0, 0, 10, 0),
        rect(890, 0, 20, 10),
        rect(0, 355, 10, 10),
        rect(900, 0, 1, 1),
        rect(u32::MAX, u32::MAX, u32::MAX, u32::MAX),
    ] {
        assert!(
            matches!(image.crop_png(bad), Err(ImageError::BadRect(r)) if r == bad),
            "{bad:?}"
        );
    }
}

#[test]
fn bytes_that_are_not_an_image_do_not_decode() {
    if !decoder_available() {
        return;
    }
    for bytes in [
        &b""[..],
        b"not an image at all",
        &fixture("upright.jpg")[..40],
    ] {
        assert!(
            DecodedImage::decode(bytes).is_err(),
            "{} bytes",
            bytes.len()
        );
    }
}

#[test]
fn the_cutter_answers_every_rectangle_in_order_and_fails_each_one_alone() {
    if !decoder_available() {
        return;
    }
    let rects = [
        rect(0, 0, 100, 50),
        rect(5000, 5000, 10, 10),
        rect(100, 100, 30, 20),
    ];
    let cuts = ImageIoCutter.cut(&fixture("upright.jpg"), &rects);
    assert_eq!(cuts.len(), 3);
    let first = read_png(cuts[0].as_ref().unwrap());
    assert_eq!((first.width, first.height), (100, 50));
    assert!(cuts[1].is_err());
    let third = read_png(cuts[2].as_ref().unwrap());
    assert_eq!((third.width, third.height), (30, 20));
}

#[test]
fn the_cutter_reports_an_undecodable_page_for_every_rectangle() {
    if !decoder_available() {
        return;
    }
    let cuts = ImageIoCutter.cut(b"junk", &[rect(0, 0, 4, 4), rect(1, 1, 2, 2)]);
    assert_eq!(cuts.len(), 2);
    assert!(cuts.iter().all(Result::is_err));
    assert_eq!(ImageIoCutter.cut(b"junk", &[]).len(), 0);
}

// ---- enlarged grayscale crops (the dispute tiebreaker) --------------------------

#[test]
fn an_enlarged_crop_is_a_grayscale_png_of_the_requested_size_times_the_factor() {
    if !decoder_available() {
        return;
    }
    let image = DecodedImage::decode(&fixture("upright.jpg")).unwrap();
    for factor in [1, 2, 3, 4] {
        let bytes = image.crop_png_scaled(rect(40, 55, 60, 30), factor).unwrap();
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "{factor}");
        let png = read_png(&bytes);
        assert_eq!(png.channels, 1, "grayscale at {factor}x");
        assert_eq!(
            (png.width, png.height),
            (60 * factor as usize, 30 * factor as usize)
        );
    }
}

#[test]
fn an_enlarged_crop_keeps_the_scan_s_own_pixels_in_flat_regions() {
    if !decoder_available() {
        return;
    }
    let image = DecodedImage::decode(&fixture("upright.jpg")).unwrap();
    let area = rect(30, 40, 200, 100);
    let plain = read_png(&image.crop_png(area).unwrap());
    let big = read_png(&image.crop_png_scaled(area, 3).unwrap());
    assert_eq!((big.width, big.height), (600, 300));
    // Every source pixel whose four neighbours are equal to it sits in a flat
    // region; the middle of its 3 x 3 block must keep its level. Black text
    // and white paper must stay black and white, not turn grey.
    let (mut flat, mut off) = (0usize, 0usize);
    for y in 1..plain.height - 1 {
        for x in 1..plain.width - 1 {
            let level = plain.level(x, y);
            let neighbours = [
                plain.level(x - 1, y),
                plain.level(x + 1, y),
                plain.level(x, y - 1),
                plain.level(x, y + 1),
            ];
            if neighbours.iter().all(|&n| n.abs_diff(level) < 4) {
                flat += 1;
                if big.level(3 * x + 1, 3 * y + 1).abs_diff(level) > 12 {
                    off += 1;
                }
            }
        }
    }
    assert!(flat > 5000, "the fixture has flat regions ({flat})");
    assert!(
        off * 100 < flat,
        "{off} of {flat} flat pixels changed level"
    );
    // The text itself survives: the page has black pixels, and so does the crop.
    assert!(
        (0..big.height).any(|y| (0..big.width).any(|x| big.level(x, y) < 40)),
        "no black text pixel in the enlarged crop"
    );
}

#[test]
fn an_enlargement_that_is_zero_too_large_or_too_wide_is_an_error() {
    if !decoder_available() {
        return;
    }
    let image = DecodedImage::decode(&fixture("upright.jpg")).unwrap();
    let area = rect(0, 0, 100, 50);
    for factor in [0, scand::imageio::MAX_SCALE + 1, u32::MAX] {
        assert_eq!(
            image.crop_png_scaled(area, factor),
            Err(ImageError::BadScale(factor))
        );
    }
    assert!(matches!(
        image.crop_png_scaled(rect(890, 0, 20, 10), 2),
        Err(ImageError::BadRect(_))
    ));
    assert!(matches!(
        image.crop_png_scaled(rect(0, 0, 0, 10), 2),
        Err(ImageError::BadRect(_))
    ));
}

#[test]
fn the_cutter_enlarges_each_rectangle_by_its_own_factor_from_one_decode() {
    if !decoder_available() {
        return;
    }
    let jobs = [
        ScaledRect {
            rect: rect(0, 0, 100, 50),
            scale: 2,
        },
        ScaledRect {
            rect: rect(5000, 5000, 10, 10),
            scale: 2,
        },
        ScaledRect {
            rect: rect(100, 100, 30, 20),
            scale: 1,
        },
    ];
    let cuts = ImageIoCutter.cut_scaled(&fixture("upright.jpg"), &jobs);
    assert_eq!(cuts.len(), 3);
    let first = read_png(cuts[0].as_ref().unwrap());
    assert_eq!((first.width, first.height, first.channels), (200, 100, 1));
    assert!(cuts[1].is_err());
    let third = read_png(cuts[2].as_ref().unwrap());
    assert_eq!((third.width, third.height), (30, 20));
    let junk = ImageIoCutter.cut_scaled(b"junk", &jobs);
    assert_eq!(junk.len(), 3);
    assert!(junk.iter().all(Result::is_err));
}
