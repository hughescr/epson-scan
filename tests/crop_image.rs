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

// A list of kept rows or columns is often one range.
#![allow(clippy::single_range_in_vec_init)]

use std::fs;
use std::io::Read;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use flate2::read::ZlibDecoder;
use scand::imageio::{
    DecodedImage, ImageError, MARK_BAND, MARK_BAR, MARK_GAP, Mark, PageShape, PixelRect, RgbaImage,
};
use scand::pipeline::crop::{Cutter, ImageIoCutter, MaskedRect, Run, ScaledRect};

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
        assert!(
            std::env::var("REQUIRE_VISION").as_deref() != Ok("1"),
            "REQUIRE_VISION=1: {} needs ImageIO, which cannot run here",
            std::thread::current().name().unwrap_or("(unnamed)")
        );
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

// ---- masked crops (neighbour text painted out) --------------------------------

/// The runs of rows `rows` and columns `x0..x1`, sorted by row.
fn runs(rows: std::ops::Range<u32>, x0: u32, x1: u32) -> Vec<Run> {
    rows.map(|y| Run { y, x0, x1 }).collect()
}

#[test]
fn a_masked_crop_blanks_the_masked_ink_with_paper_and_keeps_every_other_pixel() {
    if !decoder_available() {
        return;
    }
    let page = fixture("upright.jpg");
    // Page pixel (45, 60) is black text; the crop starts at (40, 55), so the
    // text is at (5, 5) in it. Mask rows 58..63 of columns 40..50 of the page.
    let mask = runs(58..63, 40, 50);
    let rect = rect(40, 55, 60, 12);
    let plain = read_png(
        ImageIoCutter
            .cut(&page, &[rect])
            .remove(0)
            .as_ref()
            .unwrap(),
    );
    let jobs = [MaskedRect::whole(rect, &mask)];
    let masked = read_png(
        ImageIoCutter
            .cut_masked(&page, &jobs)
            .remove(0)
            .as_ref()
            .unwrap(),
    );
    assert_eq!(
        (masked.width, masked.height, masked.channels),
        (plain.width, plain.height, plain.channels),
        "same size and colour type"
    );
    assert!(plain.level(5, 5) < 40, "the page has ink there");
    let mut changed = 0;
    for y in 0..plain.height {
        for x in 0..plain.width {
            let inside = (3..8).contains(&y) && (0..10).contains(&x);
            if inside {
                assert!(
                    masked.level(x, y) > 215,
                    "masked pixel ({x}, {y}) is {}",
                    masked.level(x, y)
                );
                changed += 1;
            } else {
                assert_eq!(
                    masked.pixel(x, y),
                    plain.pixel(x, y),
                    "pixel ({x}, {y}) outside the mask changed"
                );
            }
        }
    }
    assert_eq!(changed, 50);
}

#[test]
fn a_crop_the_mask_does_not_touch_is_byte_identical_to_the_plain_crop() {
    if !decoder_available() {
        return;
    }
    let page = fixture("upright.jpg");
    let (a, b) = (rect(40, 55, 60, 12), rect(300, 150, 80, 40));
    let far = runs(250..260, 500, 600);
    let plain = ImageIoCutter.cut(&page, &[a, b]);
    let jobs = [
        MaskedRect::whole(a, &[]),
        MaskedRect::whole(b, &far),
        // A strip of a frame whose mask touches only the frame's other rows.
        MaskedRect {
            rect: rect(300, 150, 80, 40),
            frame: rect(300, 150, 400, 150),
            mask: &far,
        },
    ];
    let mut expected = plain;
    expected.push(expected[1].clone());
    assert_eq!(ImageIoCutter.cut_masked(&page, &jobs), expected);
}

#[test]
fn masked_crops_fail_each_one_alone_and_an_undecodable_page_fails_all() {
    if !decoder_available() {
        return;
    }
    let page = fixture("upright.jpg");
    let mask = runs(58..63, 40, 50);
    // The review's rectangle: its bottom edge is past `u32::MAX`, and a run
    // of the mask is in its first row.
    let far = rect(0, u32::MAX, 1, 2);
    let edge = [Run {
        y: u32::MAX,
        x0: 0,
        x1: 1,
    }];
    let jobs = [
        MaskedRect::whole(rect(5000, 5000, 10, 10), &mask),
        MaskedRect::whole(far, &edge),
        MaskedRect {
            rect: rect(40, 55, 60, 12),
            frame: far,
            mask: &mask,
        },
        MaskedRect::whole(rect(40, 55, 60, 12), &mask),
    ];
    let cuts = ImageIoCutter.cut_masked(&page, &jobs);
    assert_eq!(
        cuts[0],
        Err(ImageError::BadRect(rect(5000, 5000, 10, 10)).to_string())
    );
    assert_eq!(cuts[1], Err(ImageError::BadRect(far).to_string()));
    // A frame outside the page is the crop's own rectangle.
    assert_eq!(cuts[2], cuts[3]);
    assert!(cuts[3].is_ok());
    assert!(
        ImageIoCutter
            .cut_masked(b"junk", &jobs)
            .iter()
            .all(Result::is_err)
    );
}

// ---- masked crops of synthetic pages: exact pixels -------------------------------

/// A PNG file of `width` x `height` pixels, `depth` bits a sample, colour
/// type `colour` (0 grey, 2 RGB, 3 palette, 6 RGBA), from its unfiltered
/// rows (`samples`), with the palette `palette` if one is given.
fn png(width: u32, height: u32, depth: u8, colour: u8, samples: &[u8], palette: &[u8]) -> Vec<u8> {
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write;
    let stride = samples.len() / height as usize;
    let mut raw = Vec::with_capacity(samples.len() + height as usize);
    for row in samples.chunks_exact(stride) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut z = ZlibEncoder::new(Vec::new(), Compression::fast());
    z.write_all(&raw).unwrap();
    let idat = z.finish().unwrap();
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8], body: &[u8]| {
        out.extend_from_slice(&u32::try_from(body.len()).unwrap().to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        let mut crc = flate2::Crc::new();
        crc.update(kind);
        crc.update(body);
        out.extend_from_slice(&crc.sum().to_be_bytes());
    };
    let mut header = Vec::new();
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[depth, colour, 0, 0, 0]);
    chunk(b"IHDR", &header);
    if !palette.is_empty() {
        chunk(b"PLTE", palette);
    }
    chunk(b"IDAT", &idat);
    chunk(b"IEND", &[]);
    out
}

/// The bit depth and colour type a PNG file says it has.
fn png_format(bytes: &[u8]) -> (u8, u8) {
    assert_eq!(&bytes[12..16], b"IHDR");
    (bytes[24], bytes[25])
}

/// A grey page of `width` x `height`, paper 230, with black ink in the
/// columns `xs` of the rows `ys` for each `(xs, ys)` of `ink`.
fn grey_page(width: u32, height: u32, ink: &[(Range<u32>, Range<u32>)]) -> Vec<u8> {
    let mut pixels = vec![230_u8; (width * height) as usize];
    for (xs, ys) in ink {
        for y in ys.clone() {
            let row = (y * width) as usize;
            pixels[row + xs.start as usize..row + xs.end as usize].fill(0);
        }
    }
    pixels
}

/// The block of the strip tests: rectangle (20, 20, 200, 160) of a 300 x 200
/// grey page, its own ink at rows 30..40 and 140..150, and a neighbour's
/// word at columns 150..180 of rows 120..130, which its mask covers (rows
/// 118..132, columns 148..182).
fn striped_page() -> (Vec<u8>, PixelRect, Vec<Run>) {
    let pixels = grey_page(
        300,
        200,
        &[(30..120, 30..40), (30..120, 140..150), (150..180, 120..130)],
    );
    (
        png(300, 200, 8, 0, &pixels, &[]),
        rect(20, 20, 200, 160),
        runs(118..132, 148, 182),
    )
}

#[test]
fn a_lower_strip_is_painted_exactly_in_its_rows_of_the_painted_block() {
    if !decoder_available() {
        return;
    }
    let (page, block, mask) = striped_page();
    let (upper, lower) = (rect(20, 20, 200, 80), rect(20, 100, 200, 80));
    let jobs = [
        MaskedRect::whole(block, &mask),
        MaskedRect {
            rect: upper,
            frame: block,
            mask: &mask,
        },
        MaskedRect {
            rect: lower,
            frame: block,
            mask: &mask,
        },
    ];
    let cuts = ImageIoCutter.cut_masked(&page, &jobs);
    let plain = ImageIoCutter.cut(&page, &[block, upper, lower]);
    // The upper strip is not touched by the mask: the plain crop, exactly.
    assert_eq!(cuts[1], plain[1]);
    let whole = read_png(cuts[0].as_ref().unwrap());
    let strip = read_png(cuts[2].as_ref().unwrap());
    let plain_strip = read_png(plain[2].as_ref().unwrap());
    assert_eq!(png_format(cuts[2].as_ref().unwrap()), (8, 0));
    assert_eq!((strip.width, strip.height), (200, 80));
    // The strip starts at page row 100: the mask's rows 118..132 are its
    // rows 18..32, and its columns 148..182 are columns 128..162.
    let mut changed = 0;
    for y in 0..80 {
        for x in 0..200 {
            let painted = (18..32).contains(&y) && (128..162).contains(&x);
            if painted {
                assert_eq!(strip.level(x, y), 230, "painted ({x}, {y})");
                if plain_strip.level(x, y) != 230 {
                    changed += 1;
                }
            } else {
                assert_eq!(
                    strip.level(x, y),
                    plain_strip.level(x, y),
                    "({x}, {y}) changed"
                );
            }
            // And it is the painted block's rows 80..160.
            assert_eq!(strip.level(x, y), whole.level(x, y + 80), "({x}, {y})");
        }
    }
    assert_eq!(changed, 30 * 10, "the neighbour's word is gone");
}

#[test]
fn a_painted_crop_keeps_the_pages_grey_or_colour_format() {
    if !decoder_available() {
        return;
    }
    let (grey, block, mask) = striped_page();
    let cut = ImageIoCutter.cut_masked(&grey, &[MaskedRect::whole(block, &mask)]);
    assert_eq!(png_format(cut[0].as_ref().unwrap()), (8, 0));
    assert_ne!(cut, ImageIoCutter.cut(&grey, &[block]), "painted");
    // The same page in colour: a tinted paper and black ink.
    let pixels = grey_page(
        300,
        200,
        &[(30..120, 30..40), (30..120, 140..150), (150..180, 120..130)],
    );
    let rgb: Vec<u8> = pixels
        .iter()
        .flat_map(|&v| if v == 0 { [0, 0, 0] } else { [240, 230, 210] })
        .collect();
    let colour = png(300, 200, 8, 2, &rgb, &[]);
    let cut = ImageIoCutter.cut_masked(&colour, &[MaskedRect::whole(block, &mask)]);
    let bytes = cut[0].as_ref().unwrap();
    assert_eq!(png_format(bytes), (8, 2));
    let painted = read_png(bytes);
    // Page (160, 125) is the neighbour's ink, now the paper's tint.
    assert_eq!(painted.pixel(140, 105), [240, 230, 210]);
    assert_eq!(painted.pixel(10, 15), [0, 0, 0], "own ink kept");
}

#[test]
fn a_page_whose_format_cannot_be_kept_is_cut_plain_however_it_is_masked() {
    if !decoder_available() {
        return;
    }
    let (_, block, mask) = striped_page();
    let pixels = grey_page(
        300,
        200,
        &[(30..120, 30..40), (30..120, 140..150), (150..180, 120..130)],
    );
    // RGBA (8, 6), 16-bit grey (16, 0), and a palette (8, 3).
    let rgba: Vec<u8> = pixels.iter().flat_map(|&v| [v, v, v, 200]).collect();
    let grey16: Vec<u8> = pixels.iter().flat_map(|&v| [v, v]).collect();
    let indexed: Vec<u8> = pixels.iter().map(|&v| u8::from(v != 0)).collect();
    let pages = [
        (png(300, 200, 8, 6, &rgba, &[]), (8, 6)),
        (png(300, 200, 16, 0, &grey16, &[]), (16, 0)),
        (
            png(300, 200, 8, 3, &indexed, &[0, 0, 0, 230, 230, 230]),
            (8, 3),
        ),
    ];
    for (page, format) in pages {
        let plain = ImageIoCutter.cut(&page, &[block]);
        let cut = ImageIoCutter.cut_masked(&page, &[MaskedRect::whole(block, &mask)]);
        assert_eq!(cut, plain, "{format:?}");
        let plain_format = png_format(plain[0].as_ref().unwrap());
        // ImageIO keeps alpha and 16-bit samples in the plain crop; however
        // it writes a palette page, the masked crop is the same bytes.
        if format != (8, 3) {
            assert_eq!(plain_format, format);
        }
    }
}

#[test]
fn a_large_grey_block_is_painted_by_its_true_size_and_colour_over_the_limit_is_not() {
    if !decoder_available() {
        return;
    }
    // 5000 x 4000 pixels: 20 MB of grey, under the 64 MiB limit; as colour
    // it would take 80 MB at 4 bytes a pixel, over it.
    let (width, height) = (5000_u32, 4000_u32);
    let ink = [(100..200, 100..110), (4000..4100, 3000..3010)];
    let pixels = grey_page(width, height, &ink);
    let block = rect(0, 0, width, height);
    let mask = runs(2998..3012, 3998, 4102);
    let grey = png(width, height, 8, 0, &pixels, &[]);
    let cut = ImageIoCutter.cut_masked(&grey, &[MaskedRect::whole(block, &mask)]);
    let painted = read_png(cut[0].as_ref().unwrap());
    assert_eq!(painted.level(4050, 3005), 230, "painted");
    assert_eq!(painted.level(150, 105), 0, "own ink kept");
    let rgb: Vec<u8> = pixels.iter().flat_map(|&v| [v, v, v]).collect();
    let colour = png(width, height, 8, 2, &rgb, &[]);
    assert_eq!(
        ImageIoCutter.cut_masked(&colour, &[MaskedRect::whole(block, &mask)]),
        ImageIoCutter.cut(&colour, &[block]),
        "over the limit: the plain crop"
    );
}

/// Where the pixel shown at `(x, y)` is stored, for EXIF orientation `tag`
/// on an image stored `width` x `height` (the EXIF 2.3 table, written out
/// here independently of the crate's own).
fn stored_at(tag: u16, x: usize, y: usize, width: usize, height: usize) -> (usize, usize) {
    let (right, bottom) = (width - 1, height - 1);
    match tag {
        1 => (x, y),
        2 => (right - x, y),
        3 => (right - x, bottom - y),
        4 => (x, bottom - y),
        5 => (y, x),
        6 => (y, bottom - x),
        7 => (right - y, bottom - x),
        8 => (right - y, x),
        _ => unreachable!(),
    }
}

#[test]
fn every_orientation_tag_is_decoded_as_shown_pixel_for_pixel() {
    if !decoder_available() {
        return;
    }
    let jpeg = fixture("upright.jpg");
    let stored = DecodedImage::decode(&jpeg).unwrap().rgba().unwrap();
    let (width, height) = (900_usize, 360_usize);
    assert_eq!((stored.width(), stored.height()), (900, 360));
    for tag in 1..=8_u16 {
        let shown = DecodedImage::decode(&with_orientation(&jpeg, tag))
            .unwrap()
            .rgba()
            .unwrap();
        let (sw, sh) = if tag >= 5 {
            (height, width)
        } else {
            (width, height)
        };
        assert_eq!(
            (shown.width() as usize, shown.height() as usize),
            (sw, sh),
            "tag {tag}"
        );
        let mut wrong = 0_usize;
        for y in 0..sh {
            for x in 0..sw {
                let (sx, sy) = stored_at(tag, x, y, width, height);
                let a = &shown.pixels()[(y * sw + x) * 4..][..3];
                let b = &stored.pixels()[(sy * width + sx) * 4..][..3];
                wrong += usize::from(a != b);
            }
        }
        assert_eq!(wrong, 0, "tag {tag}: pixels not where the tag shows them");
    }
}

#[test]
fn a_turned_page_is_cut_and_masked_in_its_shown_pixels() {
    if !decoder_available() {
        return;
    }
    // Shown with tag 6, the stored block (40, 55) 60 x 12 is the shown
    // block (360 - 67, 40) 12 x 60: the same pixels, turned.
    let jpeg = fixture("upright.jpg");
    let turned = with_orientation(&jpeg, 6);
    let stored = read_png(
        ImageIoCutter.cut(&jpeg, &[rect(40, 55, 60, 12)])[0]
            .as_ref()
            .unwrap(),
    );
    let shown = read_png(
        ImageIoCutter.cut(&turned, &[rect(293, 40, 12, 60)])[0]
            .as_ref()
            .unwrap(),
    );
    assert_eq!((shown.width, shown.height), (12, 60));
    assert_eq!(shown.channels, stored.channels);
    for y in 0..60 {
        for x in 0..12 {
            let (sx, sy) = stored_at(6, x, y, 60, 12);
            assert_eq!(shown.pixel(x, y), stored.pixel(sx, sy), "shown ({x}, {y})");
        }
    }

    // A 200 x 120 grey page with one black square, stored at columns 50..60
    // of rows 30..40: shown with tag 6, at columns 80..90 of rows 50..60.
    let page = png(
        200,
        120,
        8,
        0,
        &grey_page(200, 120, &[(50..60, 30..40)]),
        &[],
    );
    let page = DecodedImage::decode(&page).unwrap().jpeg(1.0).unwrap();
    let turned = with_orientation(&page, 6);
    let block = rect(70, 40, 30, 30);
    let masked = |mask: &[Run]| {
        let cut = ImageIoCutter.cut_masked(&turned, &[MaskedRect::whole(block, mask)]);
        let crop = read_png(cut[0].as_ref().unwrap());
        let darkest = crop.pixels.iter().copied().min().unwrap();
        (crop, darkest)
    };
    let (plain, darkest) = masked(&[]);
    assert!(darkest < 40, "the square is in the crop");
    assert!(plain.level(15, 15) < 40, "at shown (85, 55)");
    // A mask in the shown pixels paints the square out.
    let (_, darkest) = masked(&runs(48..62, 78, 92));
    assert!(darkest > 200, "darkest {darkest}");
    // The same mask in the stored pixels misses it.
    let (_, darkest) = masked(&runs(28..42, 48, 62));
    assert!(darkest < 40, "darkest {darkest}");
}

// ---- faded crops (the dispute tiebreaker) ----------------------------------------

#[test]
fn overlapping_faded_rectangles_fade_once_to_the_same_grey() {
    if !decoder_available() {
        return;
    }
    // A black page; two faded rectangles that overlap, one with no area and
    // one far outside. Every faded pixel is the same grey (80 % of the way
    // to white: 204), overlap or not; the rest stays black.
    let mut pixels = vec![0; 16 * 16 * 4];
    for alpha in pixels.iter_mut().skip(3).step_by(4) {
        *alpha = 255;
    }
    let png = RgbaImage::new(16, 16, pixels)
        .unwrap()
        .into_png_scaled(16, 16)
        .unwrap();
    let image = DecodedImage::decode(&png).unwrap();
    let whole = rect(0, 0, 16, 16);
    let dims = [
        rect(2, 2, 8, 8),
        rect(4, 4, 8, 8),
        rect(2, 2, 0, 3),
        rect(u32::MAX, 0, u32::MAX, 3),
    ];
    let faded = image.crop_png_marked_dimmed(whole, 1, None, &dims).unwrap();
    let grey = DecodedImage::decode(&faded)
        .unwrap()
        .crop_gray(whole)
        .unwrap();
    let at = |x: usize, y: usize| grey.pixels()[y * 16 + x];
    assert_eq!(at(0, 0), 0, "outside every rectangle");
    assert_eq!(at(15, 15), 0, "outside every rectangle");
    for (x, y) in [(3, 3), (6, 6), (11, 11), (9, 3), (3, 9)] {
        assert!((203..=205).contains(&at(x, y)), "({x}, {y}): {}", at(x, y));
    }
    // The same pixels as one rectangle per faded part.
    let once = image
        .crop_png_marked_dimmed(whole, 1, None, &[rect(2, 2, 8, 8), rect(4, 10, 8, 2)])
        .unwrap();
    let once = DecodedImage::decode(&once)
        .unwrap()
        .crop_gray(whole)
        .unwrap();
    for (x, y) in [(3, 3), (6, 6), (11, 11)] {
        assert_eq!(
            once.pixels()[y * 16 + x] > 200,
            at(x, y) > 200,
            "({x}, {y})"
        );
    }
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
            mark: None,
        },
        ScaledRect {
            rect: rect(5000, 5000, 10, 10),
            scale: 2,
            mark: None,
        },
        ScaledRect {
            rect: rect(100, 100, 30, 20),
            scale: 1,
            mark: None,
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

// ---- the marked crop (the tiebreaker's target word) -------------------------------

#[test]
fn a_marked_crop_adds_a_white_band_with_one_black_bar_and_leaves_the_pixels_above_alone() {
    if !decoder_available() {
        return;
    }
    let image = DecodedImage::decode(&fixture("upright.jpg")).unwrap();
    let area = rect(30, 40, 200, 100);
    for factor in [1_u32, 3] {
        let f = factor as usize;
        let plain = read_png(&image.crop_png_scaled(area, factor).unwrap());
        // The word spans page columns 70..120.
        let mark = Mark { x: 70, width: 50 };
        let marked = read_png(&image.crop_png_marked(area, factor, Some(mark)).unwrap());
        let band = MARK_BAND as usize;
        assert_eq!(marked.channels, 1, "grayscale at {factor}x");
        assert_eq!(marked.width, plain.width, "{factor}x");
        assert_eq!(
            marked.height,
            plain.height + band,
            "the canvas grows by the band at {factor}x"
        );
        // Nothing drawn over scanned pixels: the part above the band is the
        // unmarked crop, pixel for pixel.
        for y in 0..plain.height {
            for x in 0..plain.width {
                assert_eq!(
                    marked.level(x, y),
                    plain.level(x, y),
                    "{factor}x ({x}, {y})"
                );
            }
        }
        // The band: white, except one black bar under the word's columns.
        let (left, right) = ((70 - 30) * f, (70 + 50 - 30) * f);
        let (bar_top, bar_bottom) = (
            plain.height + MARK_GAP as usize,
            plain.height + (MARK_GAP + MARK_BAR) as usize,
        );
        for y in plain.height..marked.height {
            for x in 0..marked.width {
                let expected = if (bar_top..bar_bottom).contains(&y) && (left..right).contains(&x) {
                    0
                } else {
                    255
                };
                assert_eq!(
                    marked.level(x, y),
                    expected,
                    "{factor}x band pixel ({x}, {y})"
                );
            }
        }
    }
}

#[test]
fn a_mark_outside_the_crop_is_an_error_and_no_mark_means_no_band() {
    if !decoder_available() {
        return;
    }
    let image = DecodedImage::decode(&fixture("upright.jpg")).unwrap();
    let area = rect(30, 40, 200, 100);
    for mark in [
        Mark { x: 10, width: 50 },
        Mark { x: 200, width: 50 },
        Mark { x: 100, width: 0 },
    ] {
        assert_eq!(
            image.crop_png_marked(area, 2, Some(mark)),
            Err(ImageError::BadMark(mark)),
            "{mark:?}"
        );
    }
    let none = read_png(&image.crop_png_marked(area, 2, None).unwrap());
    assert_eq!((none.width, none.height), (400, 200));
}

#[test]
fn a_dimmed_crop_fades_only_its_rectangles_and_leaves_the_band_and_the_rest_alone() {
    if !decoder_available() {
        return;
    }
    let image = DecodedImage::decode(&fixture("upright.jpg")).unwrap();
    let area = rect(30, 40, 200, 100);
    let mark = Some(Mark { x: 70, width: 50 });
    let factor = 2_u32;
    // Inside the crop at crop columns 120..160, rows 20..50; and one that
    // runs off the crop's right edge (page columns 220..260: clipped to
    // crop columns 190..200), rows 0..10.
    let dims = [rect(150, 60, 40, 30), rect(220, 40, 40, 10)];
    let plain = read_png(&image.crop_png_marked(area, factor, mark).unwrap());
    let faded = read_png(
        &image
            .crop_png_marked_dimmed(area, factor, mark, &dims)
            .unwrap(),
    );
    assert_eq!((faded.width, faded.height), (plain.width, plain.height));
    let inside = |x: usize, y: usize| {
        ((240..320).contains(&x) && (40..100).contains(&y))
            || ((380..400).contains(&x) && (0..20).contains(&y))
    };
    let mut changed = 0;
    for y in 0..plain.height {
        for x in 0..plain.width {
            let (was, now) = (plain.level(x, y), faded.level(x, y));
            if inside(x, y) {
                // White at 0.8 over the scan: 0.2 of the ink is left.
                let expected = 0.2 * f64::from(was) + 0.8 * 255.0;
                assert!(
                    (f64::from(now) - expected).abs() <= 2.0,
                    "({x}, {y}): {was} -> {now}, expected {expected}"
                );
                changed += usize::from(now != was);
            } else {
                assert_eq!(now, was, "({x}, {y}) outside the faded parts");
            }
        }
    }
    assert!(changed > 0, "the fixture has ink to fade there");
    // Nothing to fade: the marked crop, byte for byte.
    assert_eq!(
        image.crop_png_marked_dimmed(area, factor, mark, &[]),
        image.crop_png_marked(area, factor, mark)
    );
    // A rectangle wholly outside the crop fades nothing.
    assert_eq!(
        image.crop_png_marked_dimmed(area, factor, mark, &[rect(0, 0, 20, 20)]),
        image.crop_png_marked(area, factor, mark)
    );
}

#[test]
fn the_cutter_fades_each_job_s_own_rectangles() {
    if !decoder_available() {
        return;
    }
    let jobs = [
        ScaledRect {
            rect: rect(0, 0, 100, 50),
            scale: 2,
            mark: Some(Mark { x: 10, width: 30 }),
        },
        ScaledRect {
            rect: rect(0, 0, 100, 50),
            scale: 2,
            mark: Some(Mark { x: 10, width: 30 }),
        },
    ];
    let page = fixture("upright.jpg");
    let dims: [&[PixelRect]; 2] = [&[rect(60, 0, 40, 50)], &[]];
    let cuts = ImageIoCutter.cut_scaled_dimmed(&page, &jobs, &dims);
    let plain = ImageIoCutter.cut_scaled(&page, &jobs);
    assert_eq!(cuts[1], plain[1], "nothing to fade: the plain cut");
    let (a, b) = (
        read_png(cuts[0].as_ref().unwrap()),
        read_png(plain[0].as_ref().unwrap()),
    );
    for y in 0..100 {
        for x in 0..120 {
            assert_eq!(a.level(x, y), b.level(x, y), "({x}, {y})");
        }
        for x in 120..200 {
            assert!(a.level(x, y) >= b.level(x, y), "({x}, {y})");
            assert!(a.level(x, y) >= 200, "({x}, {y}) faded");
        }
    }
}

#[test]
fn the_cutter_marks_a_job_in_the_same_call_that_cuts_it() {
    if !decoder_available() {
        return;
    }
    let jobs = [
        ScaledRect {
            rect: rect(0, 0, 100, 50),
            scale: 2,
            mark: Some(Mark { x: 10, width: 30 }),
        },
        ScaledRect {
            rect: rect(100, 100, 30, 20),
            scale: 1,
            mark: None,
        },
    ];
    let cuts = ImageIoCutter.cut_scaled(&fixture("upright.jpg"), &jobs);
    let first = read_png(cuts[0].as_ref().unwrap());
    assert_eq!((first.width, first.height), (200, 100 + MARK_BAND as usize));
    // Bar columns 20..80 of the 2x picture, at the bar's rows.
    let row = 100 + MARK_GAP as usize;
    assert!((0..200).all(|x| (first.level(x, row) == 0) == (20..80).contains(&x)));
    let second = read_png(cuts[1].as_ref().unwrap());
    assert_eq!((second.width, second.height), (30, 20));
}

/// A white 8-bit grayscale PNG of `width` x `height` pixels, made here so that
/// the test does not depend on a large fixture file.
fn white_png(width: u32, height: u32) -> Vec<u8> {
    use std::io::Write;

    fn chunk(out: &mut Vec<u8>, kind: [u8; 4], body: &[u8]) {
        out.extend_from_slice(&u32::try_from(body.len()).unwrap().to_be_bytes());
        out.extend_from_slice(&kind);
        out.extend_from_slice(body);
        let mut crc = flate2::Crc::new();
        crc.update(&kind);
        crc.update(body);
        out.extend_from_slice(&crc.sum().to_be_bytes());
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[8, 0, 0, 0, 0]);
    chunk(&mut out, *b"IHDR", &header);
    let row = vec![255_u8; width as usize];
    let mut raw = Vec::new();
    for _ in 0..height {
        raw.push(0);
        raw.extend_from_slice(&row);
    }
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    z.write_all(&raw).unwrap();
    chunk(&mut out, *b"IDAT", &z.finish().unwrap());
    chunk(&mut out, *b"IEND", &[]);
    out
}

#[test]
fn a_wide_line_is_cut_no_wider_than_4000_px_whatever_enlargement_its_text_wants() {
    use scand::tiebreak::geometry::{MAX_SIDE, line_crop};
    use scand::vision::{Line, Page, Point, Rect, Word};

    if !decoder_available() {
        return;
    }
    let corners = |r: Rect| {
        [
            Point { x: r.x, y: r.y },
            Point {
                x: r.x + r.width,
                y: r.y,
            },
            Point {
                x: r.x + r.width,
                y: r.y + r.height,
            },
            Point {
                x: r.x,
                y: r.y + r.height,
            },
        ]
    };
    // 12 px text across 1280 px wants 4x, which would be 5120 px wide.
    let word = |text: &str, x: f64, width: f64| {
        let bounds = Rect {
            x,
            y: 24.0,
            width,
            height: 12.0,
        };
        Word {
            text: text.to_owned(),
            bounds,
            corners: corners(bounds),
        }
    };
    let bounds = Rect {
        x: 10.0,
        y: 24.0,
        width: 1280.0,
        height: 12.0,
    };
    let page = Page {
        width: 1300,
        height: 60,
        lines: vec![Line {
            text: "wide words".to_owned(),
            candidates: vec!["wide words".to_owned()],
            bounds,
            corners: corners(bounds),
            words: vec![word("wide", 10.0, 600.0), word("words", 700.0, 590.0)],
        }],
    };
    let crop = line_crop(&page, 0, 1).expect("a crop");
    let jobs = [ScaledRect {
        rect: crop.rect,
        scale: crop.scale,
        mark: Some(crop.mark),
    }];
    let cuts = ImageIoCutter.cut_scaled(&white_png(1300, 60), &jobs);
    let png = read_png(cuts[0].as_ref().expect("cut"));
    // What the model gets, measured on the PNG itself.
    assert!(png.width <= MAX_SIDE as usize, "{} px wide", png.width);
    assert!(png.height <= MAX_SIDE as usize, "{} px high", png.height);
    assert_eq!(png.width, (crop.rect.width * crop.scale) as usize);
    assert_eq!(
        png.width,
        3 * crop.rect.width as usize,
        "4x is too wide, so 3x"
    );
    assert_eq!(
        png.height,
        (crop.rect.height * crop.scale + MARK_BAND) as usize
    );
}

// ---- reshaped pages --------------------------------------------------------------

/// A 6 x 4 colour image whose pixel (x, y) is `(10 x, 10 y, 0)`.
fn gradient() -> RgbaImage {
    let mut pixels = Vec::new();
    for y in 0..4_u8 {
        for x in 0..6_u8 {
            pixels.extend_from_slice(&[10 * x, 10 * y, 0, 255]);
        }
    }
    RgbaImage::new(6, 4, pixels).unwrap()
}

#[test]
fn a_colour_image_needs_exactly_its_pixels() {
    assert!(RgbaImage::new(2, 2, vec![0; 16]).is_some());
    assert!(RgbaImage::new(2, 2, vec![0; 15]).is_none());
    assert!(RgbaImage::new(0, 2, Vec::new()).is_none());
    assert!(RgbaImage::new(2, 0, Vec::new()).is_none());
}

#[test]
fn luminance_weighs_the_colours_and_rounds_down() {
    let image = RgbaImage::new(
        4,
        1,
        vec![
            255, 255, 255, 0, // white
            0, 0, 0, 255, // black
            255, 0, 0, 0, // red: 299 * 255 / 1000 = 76
            0, 0, 255, 0, // blue: 114 * 255 / 1000 = 29
        ],
    )
    .unwrap();
    let grey = image.luminance();
    assert_eq!((grey.width(), grey.height()), (4, 1));
    assert_eq!(grey.pixels(), [255, 0, 76, 29]);
}

#[test]
fn gathering_keeps_the_ranges_in_order_and_refuses_bad_ones() {
    let image = gradient();
    let kept = image.gather(&[0..1, 3..4], &[1..3, 5..6]).unwrap();
    assert_eq!((kept.width(), kept.height()), (3, 2));
    let at = |x: usize, y: usize| &kept.pixels()[(y * 3 + x) * 4..][..3];
    assert_eq!(at(0, 0), [10, 0, 0]);
    assert_eq!(at(1, 0), [20, 0, 0]);
    assert_eq!(at(2, 0), [50, 0, 0]);
    assert_eq!(at(0, 1), [10, 30, 0]);
    assert_eq!(at(2, 1), [50, 30, 0]);
    // The whole image is the image.
    assert_eq!(image.gather(&[0..4], &[0..6]), Some(image.clone()));
    // Empty, out of order, overlapping, past the end, or nothing at all.
    for (rows, cols) in [
        (vec![1..1], vec![0..6]),
        (vec![2..3, 0..1], vec![0..6]),
        (vec![0..2, 1..3], vec![0..6]),
        (vec![0..5], vec![0..6]),
        (vec![0..4], vec![0..7]),
        (vec![], vec![0..6]),
        (vec![0..4], vec![]),
    ] {
        assert_eq!(image.gather(&rows, &cols), None, "{rows:?} {cols:?}");
    }
}

#[test]
fn a_page_is_reshaped_to_the_exact_size_that_was_asked_for() {
    if !decoder_available() {
        return;
    }
    let jpeg = fixture("upright.jpg");
    // Keep the left half of the rows and the middle of the columns, and
    // scale to a size that is neither of them.
    let shape = PageShape {
        rows: vec![0..180],
        cols: vec![100..400, 500..800],
        width: 448,
        height: 224,
    };
    let mut seen = None;
    let png = ImageIoCutter
        .reshape_page(&jpeg, &mut |grey| {
            seen = Some((grey.width(), grey.height()));
            Some(shape.clone())
        })
        .unwrap()
        .expect("a page");
    // The page's own size, as Vision would have read it.
    assert_eq!(seen, Some((900, 360)));
    let png = read_png(&png);
    assert_eq!((png.width, png.height), (448, 224));
    // The text survives the scaling.
    assert!(
        (0..png.height).any(|y| (0..png.width).any(|x| png.level(x, y) < 80)),
        "no black text pixel"
    );
    // The page itself, with nothing to do, comes back as nothing.
    assert_eq!(ImageIoCutter.reshape_page(&jpeg, &mut |_| None), Ok(None));
    // Ranges that do not fit the page are an error, not a panic.
    let bad = PageShape {
        rows: vec![0..361],
        cols: vec![0..900],
        width: 448,
        height: 448,
    };
    assert!(
        ImageIoCutter
            .reshape_page(&jpeg, &mut |_| Some(bad.clone()))
            .is_err()
    );
    assert!(
        ImageIoCutter
            .reshape_page(b"not an image", &mut |_| None)
            .is_err()
    );
}

/// `jpeg` with an EXIF segment that says `orientation`, put right after the
/// start of image marker.
fn with_orientation(jpeg: &[u8], orientation: u16) -> Vec<u8> {
    let mut segment = vec![0xFF, 0xE1, 0x00, 0x22];
    segment.extend_from_slice(b"Exif\0\0");
    // A little-endian TIFF header, then one directory entry: tag 0x0112
    // (orientation), type SHORT, count 1, the value; no next directory.
    segment.extend_from_slice(&[b'I', b'I', 0x2A, 0x00, 8, 0, 0, 0, 1, 0]);
    segment.extend_from_slice(&[0x12, 0x01, 3, 0, 1, 0, 0, 0]);
    segment.extend_from_slice(&orientation.to_le_bytes());
    segment.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    let mut out = jpeg[..2].to_vec();
    out.extend_from_slice(&segment);
    out.extend_from_slice(&jpeg[2..]);
    out
}

#[test]
fn a_header_gives_the_size_and_orientation_without_a_decode() {
    if !decoder_available() {
        return;
    }
    let jpeg = fixture("upright.jpg");
    let header = ImageIoCutter.page_header(&jpeg).unwrap().unwrap();
    assert_eq!((header.width, header.height), (900, 360));
    assert_eq!(header.orientation, None, "{header:?}");
    assert_eq!(header.working_bytes(), 900 * 360 * 8);
    // The same page tagged as turned (its size as shown), and as upright.
    let turned = ImageIoCutter
        .page_header(&with_orientation(&jpeg, 6))
        .unwrap()
        .unwrap();
    assert_eq!(turned.orientation, Some(6), "{turned:?}");
    assert_eq!((turned.width, turned.height), (360, 900));
    assert_eq!(turned.working_bytes(), 900 * 360 * 8);
    let flipped = ImageIoCutter
        .page_header(&with_orientation(&jpeg, 3))
        .unwrap()
        .unwrap();
    assert_eq!((flipped.width, flipped.height), (900, 360));
    let up = ImageIoCutter
        .page_header(&with_orientation(&jpeg, 1))
        .unwrap()
        .unwrap();
    assert_eq!(up.orientation, Some(1), "{up:?}");
    assert_eq!((up.width, up.height), (900, 360));
    // Not an image, and nothing at all.
    assert!(ImageIoCutter.page_header(b"not an image").is_err());
    assert!(ImageIoCutter.page_header(b"").is_err());
}

#[test]
fn a_shape_that_only_scales_reshapes_the_page_whole() {
    if !decoder_available() {
        return;
    }
    let jpeg = fixture("upright.jpg");
    let whole = PageShape {
        rows: vec![0..360],
        cols: vec![0..900],
        width: 448,
        height: 224,
    };
    assert!(whole.keeps_all_of(900, 360));
    assert!(!whole.keeps_all_of(900, 361));
    let png = ImageIoCutter
        .reshape_page(&jpeg, &mut |_| Some(whole.clone()))
        .unwrap()
        .expect("a page");
    let png = read_png(&png);
    assert_eq!((png.width, png.height), (448, 224));
}

#[test]
fn a_scale_that_is_zero_or_too_large_is_an_error() {
    // No decoder needed: the size is checked first.
    for side in [0, scand::imageio::MAX_SCALED_SIDE + 1] {
        assert_eq!(
            gradient().into_png_scaled(side, 4),
            Err(ImageError::BadScale(side))
        );
        assert_eq!(
            gradient().into_png_scaled(6, side),
            Err(ImageError::BadScale(side))
        );
    }
}
