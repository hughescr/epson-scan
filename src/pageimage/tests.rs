//! End-to-end tests of the page picture levels on a synthetic scanned page
//! (paper grain, black text-like words, a red stamp, a blue pen stroke,
//! JPEG'd at high quality), through `ImageIO`.

use super::*;
use crate::pdf::{Page, PdfWriter, Word};

/// Pseudo-random numbers, reproducible.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

const W: usize = 1200;
const H: usize = 1500;

/// A scanned-looking page and its text layer: paper with grain, lines of
/// words made of glyph-like strokes, a red stamp outline over some words,
/// a blue pen curve outside the text. Four bytes a pixel.
fn synthetic_page() -> (Vec<u8>, Vec<Line>) {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut px = Vec::with_capacity(W * H * 4);
    for _ in 0..W * H {
        let g = i32::try_from(rng.next() % 11).unwrap() - 5;
        let v = |base: i32| u8::try_from((base + g).clamp(0, 255)).unwrap();
        px.extend_from_slice(&[v(238), v(235), v(226), 255]);
    }
    let put = |px: &mut Vec<u8>, x: usize, y: usize, c: [u8; 3]| {
        let i = (y * W + x) * 4;
        px[i..i + 3].copy_from_slice(&c);
    };
    let mut lines = Vec::new();
    for row in 0..20 {
        let top = 120 + row * 55;
        let mut x = 100;
        let mut words = Vec::new();
        while x < 1000 {
            let len = 30 + usize::try_from(rng.next() % 90).unwrap();
            // Glyph-like strokes: verticals 3 px wide every 9 px, a bar on
            // top of every other one.
            for gx in (x..x + len).step_by(9) {
                for y in top..top + 24 {
                    for dx in 0..3 {
                        put(&mut px, gx + dx, y, [28, 28, 32]);
                    }
                }
                if (gx / 9) % 2 == 0 {
                    for dx in 0..9 {
                        for y in top..top + 3 {
                            put(&mut px, gx + dx, y, [28, 28, 32]);
                        }
                    }
                }
            }
            #[allow(clippy::cast_precision_loss)]
            words.push(Word::new(
                format!("w{row}x{x}"),
                x as f64,
                top as f64,
                (len + 2) as f64,
                24.0,
            ));
            x += len + 25;
        }
        lines.push(Line::from_boxes(words).unwrap());
    }
    // A red stamp outline, 6 px thick, over the words of rows 3 to 6.
    for y in 280..480 {
        for x in 600..900 {
            let edge = !(286..474).contains(&y) || !(606..894).contains(&x);
            if edge {
                put(&mut px, x, y, [200, 30, 40]);
            }
        }
    }
    // A blue pen curve below the text, outside every word box.
    for x in 150..700 {
        let y = pen_y(x);
        for dy in 0..4 {
            put(&mut px, x, y + dy, [35, 60, 150]);
        }
    }
    (px, lines)
}

/// The top row of the pen curve at column `x`.
fn pen_y(x: usize) -> usize {
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let y = (1350.0 + 30.0 * ((x as f64) / 40.0).sin()) as usize;
    y
}

/// The synthetic page as a high-quality JPEG, as a scanner would send it.
fn scan() -> (Vec<u8>, Vec<Line>) {
    let (px, lines) = synthetic_page();
    let jpeg = jpeg_of_pixels(
        &px,
        u32::try_from(W).unwrap(),
        u32::try_from(H).unwrap(),
        4,
        0.95,
    )
    .unwrap();
    (jpeg, lines)
}

/// The text part of a one-page PDF's content stream: from the first text
/// object to the end of the stream.
fn text_layer(pdf: &[u8]) -> Vec<u8> {
    let start = pdf.windows(3).position(|w| w == b"BT\n").unwrap();
    let end = start
        + pdf[start..]
            .windows(9)
            .position(|w| w == b"endstream")
            .unwrap();
    pdf[start..end].to_vec()
}

fn one_page_pdf(stored: &Stored, scan: &[u8], lines: &[Line]) -> Vec<u8> {
    let mut w = PdfWriter::new(Vec::new()).unwrap();
    match stored {
        Stored::Original => w.add_page(&Page {
            jpeg: scan,
            dpi: 300.0,
            lines,
        }),
        Stored::Recompressed(image) => w.add_picture_page(image, 300.0, lines),
        Stored::Layered(l) => w.add_layered_page(l, 300.0, lines),
    }
    .unwrap();
    w.finish().unwrap()
}

/// The inks of `layers`, decoded, with their colours: a stencil as it is, a
/// soft mask as the pixels that take at least half of its ink.
fn decoded_inks(layers: &Layers) -> Vec<([u8; 3], Bitmap)> {
    layers
        .inks
        .iter()
        .map(|i| {
            let cover = decode_mask(&i.mask, layers.width, layers.height).unwrap();
            (i.colour, bitmap_of(&cover, layers.width, layers.height))
        })
        .collect()
}

/// A decoded mask as a bitmap of the page: a stencil as it is, a soft mask
/// as the pixels that take at least half of the ink.
fn bitmap_of(cover: &Cover, width: u32, height: u32) -> Bitmap {
    match cover {
        Cover::Stencil(b) => b.clone(),
        Cover::Soft(c) => {
            let mut b = Bitmap::new(width, height);
            for (i, &v) in c.values.iter().enumerate() {
                if 2 * u32::from(v) >= u32::from(c.max) {
                    b.set(c.x + i % c.width, c.y + i / c.width);
                }
            }
            b
        }
    }
}

/// `layers` with each ink's mask changed by `change` (its number, and the
/// mask as one value a page pixel: 0 none of the ink, `full` all of it).
fn with_masks(layers: &Layers, change: &dyn Fn(usize, &mut [u8], u8)) -> Layers {
    let mut l = layers.clone();
    let (w, h) = (l.width as usize, l.height as usize);
    for (n, ink) in l.inks.iter_mut().enumerate() {
        let cover = decode_mask(&ink.mask, l.width, l.height).unwrap();
        let mut plane = vec![0_u8; w * h];
        let full = match &cover {
            Cover::Stencil(b) => {
                for (i, p) in plane.iter_mut().enumerate() {
                    *p = u8::from(b.get(i % w, i / w));
                }
                1
            }
            Cover::Soft(c) => {
                for (i, &v) in c.values.iter().enumerate() {
                    plane[(c.y + i / c.width) * w + c.x + i % c.width] = v;
                }
                c.max
            }
        };
        change(n, &mut plane, full);
        let changed = match &cover {
            Cover::Stencil(_) => {
                let mask: Vec<u8> = plane.iter().map(|&v| u8::from(v != 0)).collect();
                Cover::Stencil(Bitmap::from_mask(l.width, l.height, &mask))
            }
            Cover::Soft(c) => {
                let mut whole = edge::Coverage::new(0, 0, w, h, c.bits());
                whole.values = plane;
                Cover::Soft(whole)
            }
        };
        ink.mask = encode_mask(&changed);
    }
    l
}

#[test]
fn a_layered_page_is_small_faithful_and_keeps_its_text_layer_and_colours() {
    let (scan, lines) = scan();
    let params = Params::for_dpi(300.0);
    let encoded = encode_page(&scan, &lines, 300.0, Level::Layered, &params);
    assert!(encoded.fallbacks.is_empty(), "{:?}", encoded.fallbacks);
    let Stored::Layered(layers) = &encoded.stored else {
        panic!("not layered: {:?}", encoded.stored.level());
    };
    let report = encoded.report.unwrap();
    assert!(report.passes(&params.bounds), "{report}");
    assert!(report.worst_ssim >= 0.6 && report.lost == 0, "{report}");
    // Size: a tenth of the scan at most.
    assert_eq!(encoded.bytes, layers.bytes());
    assert!(
        encoded.bytes * 10 < scan.len(),
        "{} of {}",
        encoded.bytes,
        scan.len()
    );
    // The ink's colours are kept: black, red and blue inks.
    let inks = decoded_inks(layers);
    let reddish = inks.iter().any(|(c, _)| c[0] > 120 && c[1] < 90);
    let bluish = inks.iter().any(|(c, _)| c[2] > 100 && c[0] < 90);
    let dark = inks.iter().any(|(c, _)| c.iter().all(|&v| v < 90));
    assert!(reddish && bluish && dark, "{} inks", inks.len());
    // No two inks set the same pixel.
    let total: u64 = inks.iter().map(|(_, b)| b.count()).sum();
    let mut union = Bitmap::new(layers.width, layers.height);
    for (_, b) in &inks {
        for y in 0..H {
            for (u, v) in union.row_mut(y).iter_mut().zip(b.row(y)) {
                *u |= v;
            }
        }
    }
    assert_eq!(union.count(), total);
    // The pen curve outside the text boxes is in a stencil.
    let pen = (150..700).filter(|&x| union.get(x, pen_y(x) + 2)).count();
    assert!(pen > 500, "{pen} of 550 pen columns");
    // The background covers the page from the top left in whole cells.
    let (cw, ch) = layers.background_cover();
    assert!(cw >= W as u64 && ch >= H as u64);
    assert_eq!(layers.background_scale, 3);
    // The text layer is the one the scan's page has.
    let layered = one_page_pdf(&encoded.stored, &scan, &lines);
    let original = one_page_pdf(&Stored::Original, &scan, &lines);
    assert_eq!(text_layer(&layered), text_layer(&original));
    assert!(layered.len() * 8 < original.len());
    // Debug output holds sizes only.
    let shown = format!("{:?}", encoded.stored);
    assert!(shown.contains("inks") && shown.len() < 200, "{shown}");
}

/// `true` if `CoreGraphics` can draw PDFs here; otherwise a `SKIPPED:` line
/// (and a failure under `REQUIRE_VISION=1`, as for the repository's other
/// tests of Apple's frameworks).
fn pdf_renderer_available(pdf: &[u8]) -> bool {
    let available = crate::imageio::render_pdf_page(pdf, 0, 1.0).is_ok();
    if !available {
        assert!(
            std::env::var("REQUIRE_VISION").as_deref() != Ok("1"),
            "REQUIRE_VISION=1: the PDF drawing test needs CoreGraphics, which cannot run here"
        );
        eprintln!("SKIPPED: a PDF drawing test: CoreGraphics cannot draw PDFs here");
    }
    available
}

#[test]
fn a_written_layered_page_draws_as_the_guard_composes_it() {
    // A page whose sides are not whole background cells (1199 x 1498 at
    // cells of 3), so the background's last cells reach past the page.
    let (px, lines) = synthetic_page();
    let (w, h) = (W - 1, H - 2);
    let cut: Vec<u8> = (0..h)
        .flat_map(|y| px[y * W * 4..(y * W + w) * 4].iter().copied())
        .collect();
    let scan = jpeg_of_pixels(
        &cut,
        u32::try_from(w).unwrap(),
        u32::try_from(h).unwrap(),
        4,
        0.95,
    )
    .unwrap();
    for edge in [Edge::Stencil, Edge::Soft { bits: 4 }] {
        let params = Params {
            edge,
            ..Params::for_dpi(300.0)
        };
        let encoded = encode_page(&scan, &lines, 300.0, Level::Layered, &params);
        let Stored::Layered(layers) = &encoded.stored else {
            panic!("{edge:?}: not layered: {:?}", encoded.fallbacks);
        };
        assert!(!layers.inks.is_empty() && layers.background_cover().0 > w as u64);
        let pdf = one_page_pdf(&encoded.stored, &scan, &lines);
        if !pdf_renderer_available(&pdf) {
            return;
        }
        let page = PagePixels::decode(&scan).unwrap();
        let composed = render(&encoded.stored, &page).unwrap();
        let drawn = crate::imageio::render_pdf_page(&pdf, 0, 300.0 / 72.0).unwrap();
        assert_eq!(
            (drawn.width() as usize, drawn.height() as usize),
            (w, h),
            "the page is the scan's size"
        );
        // Every pixel within a few levels: a wrong matrix, a mask drawn
        // inverted (`/Decode`, `/BlackIs1`), a wrong `/Columns`, a mask of
        // the wrong size, or a background stretched over the page instead
        // of whole cells would differ by far more.
        let (mut sum, mut far) = (0.0_f64, 0_usize);
        for (a, b) in drawn
            .pixels()
            .as_chunks::<4>()
            .0
            .iter()
            .zip(composed.as_chunks::<4>().0)
        {
            for c in 0..3 {
                let d = f64::from(a[c]) - f64::from(b[c]);
                sum += d * d;
                far += usize::from(d.abs() > 48.0);
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let rmse = (sum / (w * h * 3) as f64).sqrt();
        eprintln!("{edge:?}: RMSE {rmse:.2}, {far} far");
        assert!(rmse < 4.0, "{edge:?}: RMSE {rmse:.2} levels");
        assert!(
            far * 1000 < w * h * 3,
            "{edge:?}: {far} channel values far apart"
        );
    }
}

/// A page of paper 240 with grey strokes whose edges are soft, as a scan
/// has them: across each stroke the luminance runs 240, 205, 150, 110,
/// 110, 150, 205, 240; and the word boxes around them.
fn soft_strokes() -> (PagePixels, Vec<TextBox>) {
    const PROFILE: [u8; 8] = [240, 205, 150, 110, 110, 150, 205, 240];
    let (w, h) = (240, 120);
    let mut rgbx = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            // Strokes 8 pixels wide every 20 from column 20, rows 30 to 89.
            let k = x.wrapping_sub(20) % 20;
            let v = if (30..90).contains(&y) && (20..220).contains(&x) && k < 8 {
                PROFILE[k]
            } else {
                240
            };
            rgbx.extend_from_slice(&[v, v, v, 255]);
        }
    }
    let boxes = vec![TextBox {
        x: 20.0,
        y: 30.0,
        width: 200.0,
        height: 60.0,
    }];
    (
        PagePixels {
            width: w,
            height: h,
            rgbx,
        },
        boxes,
    )
}

#[test]
fn a_soft_ink_draws_a_soft_edge_as_the_scan_has_it_and_a_stencil_does_not() {
    let (page, boxes) = soft_strokes();
    let error = |edge: Edge| -> (f64, usize) {
        let params = Params {
            edge,
            ..Params::for_dpi(300.0)
        };
        let (layers, report) = layered(&page, &boxes, 300.0, &params).unwrap();
        assert!(report.passes(&params.bounds), "{edge:?}: {report}");
        let drawn = render(&Stored::Layered(layers.clone()), &page).unwrap();
        // Over the strokes: the largest difference of luminance, and how
        // many pixels differ by more than 10 levels.
        let (mut worst, mut far) = (0.0_f64, 0);
        for y in 40..80 {
            for x in 20..220 {
                let i = 4 * (y * page.width + x);
                let d = (f64::from(drawn[i]) - f64::from(page.rgbx[i])).abs();
                worst = worst.max(d);
                far += usize::from(d > 10.0);
            }
        }
        (worst, far)
    };
    let (soft_worst, soft_far) = error(Edge::Soft { bits: 4 });
    let (stencil_worst, stencil_far) = error(Edge::Stencil);
    // A soft mask of 16 levels over a span of 130 levels: within half a
    // step (about 4 levels) and the paper's rounding.
    assert!(soft_worst <= 8.0, "soft: {soft_worst}");
    assert_eq!(soft_far, 0);
    // The stencil draws each rim pixel as ink or paper.
    assert!(stencil_worst >= 30.0, "stencil: {stencil_worst}");
    assert!(stencil_far > 1000, "stencil: {stencil_far}");
}

#[test]
fn a_soft_mask_covers_only_its_inks_rectangle() {
    let (page, boxes) = soft_strokes();
    let params = Params {
        edge: Edge::Soft { bits: 4 },
        ..Params::for_dpi(300.0)
    };
    let (layers, _) = layered(&page, &boxes, 300.0, &params).unwrap();
    assert_eq!(layers.inks.len(), 1);
    let Mask::Soft {
        bits,
        x,
        y,
        width,
        height,
        ..
    } = layers.inks[0].mask
    else {
        panic!("{:?}", layers.inks[0]);
    };
    assert_eq!(bits, 4);
    // The strokes and the rims around them: columns 20 to 218 (the last
    // stroke ends at 207 + 7), rows 30 to 89, give or take the rim.
    assert!((19..=21).contains(&x) && (29..=31).contains(&y), "{x},{y}");
    assert!(x + width <= 220 && y + height <= 91, "{width}x{height}");
    assert!(height >= 59, "{height}");
}

#[test]
fn thin_ruled_lines_under_black_text_keep_their_own_colour_whole() {
    // Black glyph-like strokes (4 px wide, every 12 px) in two lines of
    // words, each with a 3-pixel rule two pixels under it: mid-grey under
    // the first, gold under the second.
    let (w, h) = (420, 140);
    let grey = [150_u8, 150, 150];
    let gold = [200_u8, 160, 60];
    let mut rgbx = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let glyph = (10..410).contains(&x) && x % 12 < 4;
            let p = if glyph && ((20..44).contains(&y) || (80..104).contains(&y)) {
                [28, 28, 30]
            } else if (10..410).contains(&x) && (46..49).contains(&y) {
                grey
            } else if (10..410).contains(&x) && (106..109).contains(&y) {
                gold
            } else {
                [240, 238, 232]
            };
            rgbx.extend_from_slice(&[p[0], p[1], p[2], 255]);
        }
    }
    let page = PagePixels {
        width: w,
        height: h,
        rgbx,
    };
    let boxes: Vec<TextBox> = [20.0, 80.0]
        .iter()
        .flat_map(|&top| {
            (0..4).map(move |n| TextBox {
                x: 10.0 + 100.0 * f64::from(n),
                y: top,
                width: 96.0,
                height: 24.0,
            })
        })
        .collect();
    for edge in [Edge::Stencil, Edge::Soft { bits: 4 }] {
        let params = Params {
            edge,
            ..Params::for_dpi(300.0)
        };
        let (layers, report) = layered(&page, &boxes, 300.0, &params).unwrap();
        assert!(report.passes(&params.bounds), "{edge:?}: {report}");
        let drawn = render(&Stored::Layered(layers), &page).unwrap();
        // Every pixel of the middle row of each rule is drawn in the rule's
        // colour, none in the text's ink or left out.
        for (row, colour) in [(47, grey), (107, gold)] {
            for x in 10..410 {
                let i = 4 * (row * w + x);
                let d: i32 = (0..3)
                    .map(|c| (i32::from(drawn[i + c]) - i32::from(colour[c])).abs())
                    .max()
                    .unwrap();
                assert!(
                    d <= 16,
                    "{edge:?}: rule pixel ({x}, {row}) drawn {:?} for {colour:?}",
                    &drawn[i..i + 3]
                );
            }
        }
    }
}

#[test]
fn where_black_text_crosses_a_red_stamp_each_pixel_has_its_own_ink() {
    for edge in [Edge::Stencil, Edge::Soft { bits: 4 }] {
        each_pixel_has_its_own_ink(edge);
    }
}

fn each_pixel_has_its_own_ink(edge: Edge) {
    let (scan, lines) = scan();
    let params = Params {
        edge,
        ..Params::for_dpi(300.0)
    };
    let page = PagePixels::decode(&scan).unwrap();
    let (layers, _) = layered(&page, &text_boxes(&lines), 300.0, &params).unwrap();
    let inks = decoded_inks(&layers);
    // Red by hue (a soft ink's colour is its darkest pixels', so a dark
    // red is red too).
    let is_red = |c: [u8; 3]| i32::from(c[0]) - i32::from(c[1]) > 50;
    // Over the stamp's area, every clearly red pixel of the scan is drawn
    // red and every clearly black one black (the cells there hold both).
    let (mut checked, mut wrong) = (0, 0);
    for y in 280..480 {
        for x in 600..900 {
            let p = &page.rgbx[4 * (y * W + x)..4 * (y * W + x) + 3];
            let red = p[0] > 150 && p[1] < 80;
            let black = p.iter().all(|&v| v < 60);
            if !red && !black {
                continue;
            }
            let Some((colour, _)) = inks.iter().find(|(_, b)| b.get(x, y)) else {
                continue;
            };
            checked += 1;
            wrong += usize::from(is_red(*colour) != red);
        }
    }
    assert!(checked > 5000, "{edge:?}: {checked}");
    assert!(
        wrong * 200 < checked,
        "{edge:?}: {wrong} of {checked} pixels in the wrong ink"
    );
}

#[test]
fn damage_to_a_layered_page_fails_the_guard() {
    for edge in [Edge::Soft { bits: 4 }, Edge::Stencil] {
        damage_fails_the_guard(edge);
    }
}

fn damage_fails_the_guard(edge: Edge) {
    let (scan, lines) = scan();
    let params = Params {
        edge,
        ..Params::for_dpi(300.0)
    };
    let page = PagePixels::decode(&scan).unwrap();
    let boxes = text_boxes(&lines);
    let (layers, report) = layered(&page, &boxes, 300.0, &params).unwrap();
    assert!(report.passes(&params.bounds), "{edge:?}: {report}");
    let settings = guard::Settings::of(&params);
    let judge = |layers: &Layers| {
        let drawn = render(&Stored::Layered(layers.clone()), &page).unwrap();
        guard::check(&page.rgbx, &Drawing::Whole(&drawn), W, H, &boxes, &settings)
    };
    assert!(judge(&layers).passes(&params.bounds));
    // The first word of row 10 (x 100, width >= 32, top 670): deleted, and
    // shifted 4 pixels right.
    let word = (100..135, 665..700);
    let deleted = with_masks(&layers, &|_, plane, _| {
        for y in word.1.clone() {
            plane[y * W + word.0.start..y * W + word.0.end].fill(0);
        }
    });
    let r = judge(&deleted);
    assert!(!r.passes(&params.bounds), "{edge:?}: deleted: {r}");
    let shifted = with_masks(&layers, &|_, plane, _| {
        for y in word.1.clone() {
            let old: Vec<u8> = plane[y * W + word.0.start..y * W + word.0.end].to_vec();
            plane[y * W + word.0.start..y * W + word.0.end].fill(0);
            for (dx, &v) in old.iter().enumerate() {
                if v != 0 {
                    plane[y * W + word.0.start + dx + 4] = v;
                }
            }
        }
    });
    let r = judge(&shifted);
    assert!(!r.passes(&params.bounds), "{edge:?}: shifted: {r}");
    // Every mask inverted.
    let inverted = with_masks(&layers, &|_, plane, full| {
        for v in plane.iter_mut() {
            *v = full - *v;
        }
    });
    let r = judge(&inverted);
    assert!(!r.passes(&params.bounds), "{edge:?}: inverted: {r}");
    // The red ink drawn black.
    let mut recoloured = layers.clone();
    for ink in &mut recoloured.inks {
        if ink.colour[0] > 120 && ink.colour[1] < 90 {
            ink.colour = [28, 28, 32];
        }
    }
    let r = judge(&recoloured);
    assert!(!r.passes(&params.bounds), "{edge:?}: recoloured: {r}");
}

#[test]
fn a_page_scanned_in_black_and_white_is_one_stencil_dither_and_dots_included() {
    // The synthetic page in black and white, a dithered grey field and
    // one-pixel dots, stored as a grey JPEG at quality 0.6.
    let (px, lines) = synthetic_page();
    let mut grey: Vec<u8> = px
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| {
            if grey_of([p[0], p[1], p[2]]) < 150 {
                0
            } else {
                255
            }
        })
        .collect();
    for y in 1420..1480 {
        for x in 200..600 {
            grey[y * W + x] = if (x + 2 * y) % 4 == 0 { 0 } else { 255 };
        }
    }
    for x in (100..1100).step_by(37) {
        grey[1450 * W + x] = 0;
    }
    let scan = jpeg_of_pixels(
        &grey,
        u32::try_from(W).unwrap(),
        u32::try_from(H).unwrap(),
        1,
        0.6,
    )
    .unwrap();
    let params = Params::for_dpi(300.0);
    let encoded = encode_page(&scan, &lines, 300.0, Level::Layered, &params);
    let Stored::Layered(layers) = &encoded.stored else {
        panic!("not layered: {:?}", encoded.fallbacks);
    };
    assert!(layers.bitonal, "{layers:?}");
    assert_eq!(layers.inks.len(), 1);
    assert!(layers.pictures.is_empty());
    let bits = decoded_inks(layers).remove(0).1;
    // The dots and the dither are in the stencil, pixel for pixel.
    assert!((100..1100).step_by(37).all(|x| bits.get(x, 1450)));
    let dither = (1420..1480)
        .flat_map(|y| (200..600).map(move |x| (x, y)))
        .filter(|&(x, y)| bits.get(x, y) == ((x + 2 * y) % 4 == 0))
        .count();
    assert!(dither > 60 * 400 * 95 / 100, "{dither}");
    assert!(
        encoded.bytes * 4 < scan.len(),
        "{} of {}",
        encoded.bytes,
        scan.len()
    );
    // Whatever the edge asked for: the stencil is the page.
    let summary = Summary::of(std::slice::from_ref(&encoded), &[&scan], Edge::Stencil, 0.1);
    assert!(
        summary
            .to_string()
            .starts_with("page pictures: 1 layered (1 black and white), "),
        "{summary}"
    );
}

#[test]
fn recompressed_pages_are_grey_without_colour_and_colour_with_a_small_stamp() {
    let (scan, _) = scan();
    let params = Params::for_dpi(300.0);
    let page = PagePixels::decode(&scan).unwrap();
    let (jpeg, report) = recompressed(&page, &[], &params).unwrap();
    assert!(!jpeg.grey, "the red stamp and the blue pen make it colour");
    assert!(report.passes(&params.bounds), "{report}");
    assert!(jpeg.bytes.len() < scan.len());
    // The same page in grey: grey JPEG.
    let mut grey = page.rgbx.clone();
    for p in grey.as_chunks_mut::<4>().0 {
        let l = grey_of([p[0], p[1], p[2]]);
        *p = [l, l, l, 255];
    }
    let grey_page = PagePixels {
        width: page.width,
        height: page.height,
        rgbx: grey,
    };
    let (jpeg, _) = recompressed(&grey_page, &[], &params).unwrap();
    assert!(jpeg.grey);
    // A highlighter-sized patch of yellow (40 x 12 px) makes it colour.
    let mut marked = grey_page.rgbx.clone();
    for y in 700..712 {
        for x in 300..340 {
            marked[(y * W + x) * 4..(y * W + x) * 4 + 3].copy_from_slice(&[250, 240, 90]);
        }
    }
    let marked = PagePixels {
        rgbx: marked,
        ..grey_page
    };
    let (jpeg, _) = recompressed(&marked, &[], &params).unwrap();
    assert!(!jpeg.grey);
}

#[test]
#[allow(clippy::many_single_char_names)] // sizes and coordinates
fn continuous_tone_images_are_jpeg_2000_only_when_smaller_and_as_faithful() {
    // A smooth page-sized gradient: JPEG 2000 wins.
    let (w, h) = (600_u32, 400_u32);
    let smooth: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            let v = u8::try_from((x / 4 + y / 4) % 200 + 30).unwrap();
            [v, v.saturating_add(10), v / 2 + 40, 255]
        })
        .collect();
    let image = encode_image(&smooth, w, h, 4, 0.5, true).unwrap();
    assert_eq!(image.codec, Codec::Jpx, "{image:?}");
    let jpeg = encode_image(&smooth, w, h, 4, 0.5, false).unwrap();
    assert_eq!(jpeg.codec, Codec::Jpeg);
    assert!(image.bytes.len() < jpeg.bytes.len());
    // A JP2 file, which the PDF writer takes as what it claims.
    assert_eq!(&image.bytes[4..8], b"jP  ");
    assert_eq!(crate::pdf::check_image(&image).unwrap(), "/DeviceRGB");
    let mut wrong = image.clone();
    wrong.width += 1;
    assert!(crate::pdf::check_image(&wrong).is_err());
    let mut bare = image.clone();
    bare.bytes.drain(..12);
    assert!(matches!(
        crate::pdf::check_image(&bare),
        Err(crate::pdf::PdfError::InvalidJpx)
    ));
    // `ImageIO` names the space (method 1, sRGB 16) and embeds no profile;
    // a file with a profile, or the grey space for colour, is refused.
    let colr = image.bytes.windows(4).position(|w| w == b"colr").unwrap();
    assert_eq!(image.bytes[colr + 4..colr + 11], [1, 0, 0, 0, 0, 0, 16]);
    for (at, value) in [(colr + 4, 2), (colr + 10, 17)] {
        let mut other = image.clone();
        other.bytes[at] = value;
        assert!(matches!(
            crate::pdf::check_image(&other),
            Err(crate::pdf::PdfError::InvalidJpx)
        ));
    }
    // Whatever the image, the file kept is never larger than the JPEG.
    let mut rng = Rng(3);
    let noise: Vec<u8> = (0..64 * 64)
        .map(|_| u8::try_from(rng.next() % 256).unwrap())
        .collect();
    let chosen = encode_image(&noise, 64, 64, 1, 0.5, true).unwrap();
    let jpeg = encode_image(&noise, 64, 64, 1, 0.5, false).unwrap();
    assert!(chosen.bytes.len() <= jpeg.bytes.len());
    // A recompressed page in JPEG 2000 is written with `JPXDecode`.
    let image = encode_image(&smooth, w, h, 4, 0.5, true).unwrap();
    let mut writer = PdfWriter::new(Vec::new()).unwrap();
    writer.add_picture_page(&image, 300.0, &[]).unwrap();
    let pdf = writer.finish().unwrap();
    let has = |needle: &[u8]| pdf.windows(needle.len()).any(|w| w == needle);
    assert!(has(b"/Filter /JPXDecode"));
    // JPXDecode is PDF 1.5: the catalog says so (the header stays 1.4).
    assert!(has(b"/Version /1.5"));
    assert!(pdf.starts_with(b"%PDF-1.4"));
}

#[test]
fn colour_needs_enough_coloured_cells() {
    let grey = [120_u8, 120, 120].repeat(100);
    assert!(!has_colour(&grey, None, 4));
    let mut some = grey.clone();
    for cell in some.as_chunks_mut::<3>().0.iter_mut().take(3) {
        *cell = [200, 40, 40];
    }
    assert!(!has_colour(&some, None, 4), "three cells are not enough");
    some[9..12].copy_from_slice(&[40, 40, 200]);
    assert!(has_colour(&some, None, 4));
    // Cells of weight 0 do not count.
    let mut weight = vec![1_u32; 100];
    weight[..4].fill(0);
    assert!(!has_colour(&some, Some(&weight), 4));
    // Cream paper is not colour.
    assert!(!has_colour(&[241_u8, 238, 230].repeat(100), None, 4));
}

#[test]
fn a_page_that_cannot_pass_falls_back_level_by_level_and_original_is_untouched() {
    let (scan, lines) = scan();
    let mut params = Params::for_dpi(300.0);
    params.bounds.min_tile_ssim = 1.01;
    let encoded = encode_page(&scan, &lines, 300.0, Level::Layered, &params);
    assert_eq!(encoded.stored, Stored::Original);
    assert_eq!(encoded.bytes, scan.len());
    assert_eq!(encoded.fallbacks.len(), 2, "{:?}", encoded.fallbacks);
    assert!(matches!(
        encoded.fallbacks[0],
        Fallback::Guard(Level::Layered, ..)
    ));
    assert!(matches!(
        encoded.fallbacks[1],
        Fallback::Guard(Level::Recompressed, ..)
    ));
    // The messages hold the measures' names and numbers only.
    let said = encoded.fallbacks[0].to_string();
    assert!(
        said.starts_with("layered failed the fidelity check on tile structure ("),
        "{said}"
    );
    assert!(!said.contains("w0x"), "no word of the page: {said}");
    // Recompressed asked for: falls back once.
    let encoded = encode_page(&scan, &lines, 300.0, Level::Recompressed, &params);
    assert_eq!(encoded.stored, Stored::Original);
    assert_eq!(encoded.fallbacks.len(), 1);
    // Original asked for: nothing is decoded or changed.
    let encoded = encode_page(b"not an image", &lines, 300.0, Level::Original, &params);
    assert_eq!(encoded.stored, Stored::Original);
    assert!(encoded.fallbacks.is_empty());
    // An image that cannot be decoded is kept as received.
    let encoded = encode_page(b"not an image", &lines, 300.0, Level::Layered, &params);
    assert_eq!(encoded.stored, Stored::Original);
    assert!(matches!(
        encoded.fallbacks[0],
        Fallback::Failed(Level::Layered, _)
    ));
}

#[test]
fn a_picture_not_smaller_than_the_scan_keeps_the_scan() {
    // A small busy page JPEG'd hard, re-encoded at the highest quality:
    // the picture passes the guard but is larger than the scan.
    let mut rng = Rng(7);
    let px: Vec<u8> = (0..64 * 48)
        .flat_map(|_| {
            let v = u8::try_from(rng.next() % 256).unwrap();
            [v, 255 - v, v / 2, 255]
        })
        .collect();
    let scan = jpeg_of_pixels(&px, 64, 48, 4, 0.05).unwrap();
    let mut params = Params::for_dpi(300.0);
    params.recompressed_quality = 1.0;
    params.bounds.min_tile_ssim = -1.0;
    params.bounds.max_tile_tone = f32::MAX;
    params.bounds.max_tile_colour = f32::MAX;
    params.bounds.max_lost = usize::MAX;
    params.bounds.max_group_loss = f32::MAX;
    params.bounds.max_group_colour = f32::MAX;
    params.bounds.max_box_cluster = [f32::MAX; guard::BOX_KINDS];
    let encoded = encode_page(&scan, &[], 300.0, Level::Recompressed, &params);
    assert_eq!(encoded.stored, Stored::Original);
    assert_eq!(encoded.bytes, scan.len());
    assert_eq!(encoded.fallbacks, [Fallback::Larger(Level::Recompressed)]);
    assert_eq!(
        encoded.fallbacks[0].to_string(),
        "recompressed was not smaller than the scan"
    );
}

/// A job of `scans` with `lines`, nothing else.
fn job<'a>(scans: &'a [&'a [u8]], lines: &'a [&'a [Line]], workers: usize) -> Job<'a> {
    Job {
        scans,
        received: &[],
        lines,
        expected: &[],
        dpi: 300.0,
        level: Level::Layered,
        edge: Edge::default(),
        workers,
        stop: None,
        read: None,
    }
}

#[test]
fn each_edge_setting_writes_its_own_masks_and_says_so() {
    let (scan, lines) = scan();
    let scans: Vec<&[u8]> = vec![&scan];
    let all: Vec<&[Line]> = vec![&lines];
    let count = |pdf: &[u8], what: &[u8]| pdf.windows(what.len()).filter(|w| *w == what).count();
    for (edge, mask) in [
        (
            Edge::Soft { bits: 4 },
            &b"/ColorSpace /DeviceGray /BitsPerComponent 4 /Filter /FlateDecode"[..],
        ),
        (
            Edge::Soft { bits: 2 },
            b"/ColorSpace /DeviceGray /BitsPerComponent 2 /Filter /FlateDecode",
        ),
        (
            Edge::Stencil,
            b"/ImageMask true /BitsPerComponent 1 /Filter /CCITTFaxDecode",
        ),
    ] {
        let encoded = encode_pages(&Job {
            edge,
            ..job(&scans, &all, 1)
        });
        let Stored::Layered(layers) = &encoded[0].stored else {
            panic!("{edge:?}: not layered: {:?}", encoded[0].fallbacks);
        };
        assert!(!layers.bitonal);
        let inks = layers.inks.len();
        assert!(inks > 0);
        for ink in &layers.inks {
            assert_eq!(
                matches!(ink.mask, Mask::Stencil { .. }),
                edge == Edge::Stencil,
                "{edge:?}"
            );
            if let (Mask::Soft { bits, .. }, Edge::Soft { bits: asked }) = (&ink.mask, edge) {
                assert_eq!(*bits, asked);
            }
        }
        let pdf = one_page_pdf(&encoded[0].stored, &scan, &lines);
        assert_eq!(count(&pdf, mask), inks, "{edge:?}");
        // The other kinds of mask are absent.
        assert_eq!(
            count(&pdf, b"/SMask") > 0,
            edge != Edge::Stencil,
            "{edge:?}"
        );
        assert_eq!(count(&pdf, b"/ImageMask true") > 0, edge == Edge::Stencil);
        let said = Summary::of(&encoded, &scans, edge, 1.0).to_string();
        assert!(
            said.starts_with(&format!(
                "page pictures: 1 layered with {} edges, 0 recompressed, 0 kept original; ",
                edge.name()
            )),
            "{said}"
        );
    }
}

#[test]
fn pages_are_encoded_in_parallel_in_order_and_summed() {
    let (scan, lines) = scan();
    let scans: Vec<&[u8]> = vec![&scan, b"junk", &scan];
    let all: Vec<&[Line]> = vec![&lines, &lines, &lines];
    let encoded = encode_pages(&job(&scans, &all, 3));
    let levels: Vec<Level> = encoded.iter().map(|e| e.stored.level()).collect();
    assert_eq!(levels, [Level::Layered, Level::Original, Level::Layered]);
    let summary = Summary::of(&encoded, &scans, Edge::default(), 1.0);
    assert_eq!(
        (summary.layered, summary.recompressed, summary.original),
        (2, 0, 1)
    );
    assert_eq!(summary.bytes_before, 2 * scan.len() + 4);
    let said = summary.to_string();
    assert!(
        said.starts_with(
            "page pictures: 2 layered with sharp edges, 0 recompressed, 1 kept original; "
        ),
        "{said}"
    );
    assert!(said.ends_with("; fallbacks: failed 1"), "{said}");
}

#[test]
fn a_panicking_page_a_stop_and_mismatched_lists_keep_the_scans() {
    let scans: Vec<&[u8]> = vec![b"one", b"two!", b"three"];
    let lines: Vec<&[Line]> = vec![&[], &[], &[]];
    // A page whose encoder panics keeps its scan; the others are done.
    let encoded = encode_each(&job(&scans, &lines, 2), 2, &[None; 3], &|i| {
        let scan = scans[i];
        assert!(scan != b"two!", "a bug");
        Encoded::original(Vec::new(), scan.len(), 0.0)
    });
    assert_eq!(encoded.len(), 3);
    assert_eq!(encoded[1].fallbacks, [Fallback::Panicked(Level::Layered)]);
    assert_eq!(encoded[1].bytes, 4);
    assert!(encoded[0].fallbacks.is_empty() && encoded[2].fallbacks.is_empty());
    assert_eq!(
        encoded[1].fallbacks[0].to_string(),
        "layered encoder failed (a bug)"
    );
    // A run that is stopping stores every page as received.
    let stop = AtomicBool::new(true);
    let mut stopping = job(&scans, &lines, 2);
    stopping.stop = Some(&stop);
    let encoded = encode_pages(&stopping);
    assert!(
        encoded
            .iter()
            .all(|e| e.stored == Stored::Original && e.fallbacks == [Fallback::Stopped])
    );
    // Lists of different lengths: every page as received.
    let short: Vec<&[Line]> = vec![&[]];
    let encoded = encode_pages(&job(&scans, &short, 2));
    assert_eq!(encoded.len(), 3);
    assert!(encoded.iter().all(|e| e.stored == Stored::Original
        && matches!(e.fallbacks[..], [Fallback::Failed(Level::Layered, _)])));
}

#[test]
fn a_place_to_repair_off_the_page_is_clipped_or_left_out() {
    let (w, h) = (400, 300);
    let place = |x0, y0, x1, y1| Rect { x0, y0, x1, y1 };
    // Beyond the right edge, beyond the bottom, far off: nothing to repair.
    for off in [
        place(w + 20, 10, w + 60, 40),
        place(10, h + 20, 40, h + 50),
        place(usize::MAX - 5, 0, usize::MAX, 10),
    ] {
        assert_eq!(
            repaired(&[], &[off], (12, REPAIR_CELL), w, h),
            Some(Vec::new()),
            "{off:?}"
        );
    }
    // Across the right edge: clipped to the page, in whole cells.
    let across = repaired(
        &[],
        &[place(w - 10, 100, w + 30, 120)],
        (12, REPAIR_CELL),
        w,
        h,
    )
    .unwrap();
    assert_eq!(across.len(), 1);
    assert_eq!((across[0].x1, across[0].y0, across[0].y1), (w, 80, 144));
    assert!(across[0].x0 <= w - 22);
}

#[test]
fn a_page_with_no_light_pixels_is_not_black_and_white() {
    let (w, h) = (64, 64);
    let page = PagePixels {
        width: w,
        height: h,
        rgbx: [40, 40, 40, 255].repeat(w * h),
    };
    let levels = |page: &PagePixels| {
        let hist = histogram(&raster::luminance(&page.rgbx));
        two_levels(&hist, page_has_colour(page, 4))
    };
    assert_eq!(levels(&page), None);
    // With paper around the dark, it is.
    let mut page = page;
    for p in page.rgbx.as_chunks_mut::<4>().0.iter_mut().skip(w * h / 4) {
        *p = [235, 235, 235, 255];
    }
    assert_eq!(levels(&page), Some((40, 235, 137)));
}

/// `jpeg` with the size its frame header says changed to `width` x
/// `height` (the data are not touched: a header that lies).
fn with_frame_size(jpeg: &[u8], width: u16, height: u16) -> Vec<u8> {
    let mut out = jpeg.to_vec();
    let sof = out
        .windows(2)
        .position(|m| m[0] == 0xFF && matches!(m[1], 0xC0..=0xC2))
        .unwrap();
    out[sof + 5..sof + 7].copy_from_slice(&height.to_be_bytes());
    out[sof + 7..sof + 9].copy_from_slice(&width.to_be_bytes());
    out
}

#[test]
fn a_page_too_large_for_the_memory_budget_keeps_the_scan_and_the_others_are_encoded() {
    let (scan, lines) = scan();
    // 9000 x 9000 pixels: 81 megapixels, 1.6 GB of working memory.
    let huge = with_frame_size(&scan, 9000, 9000);
    let scans: Vec<&[u8]> = vec![&scan, &huge];
    let all: Vec<&[Line]> = vec![&lines, &lines];
    let encoded = encode_pages(&job(&scans, &all, 2));
    assert_eq!(encoded[0].stored.level(), Level::Layered);
    assert_eq!(encoded[1].stored, Stored::Original);
    assert_eq!(
        encoded[1].fallbacks,
        [Fallback::TooLarge(Level::Layered, 81_000_000)]
    );
    assert_eq!(encoded[1].fallbacks[0].kind(), "memory");
    assert_eq!(
        encoded[1].fallbacks[0].to_string(),
        "layered was not made: the page's 81.0 megapixels need more than the 1024 MiB the \
         encoder may use"
    );
    let said = Summary::of(&encoded, &scans, Edge::default(), 1.0).to_string();
    assert!(said.ends_with("; fallbacks: memory 1"), "{said}");
    // A page that fits is not refused whatever its size.
    assert!(fits(5100 * 6600) && !fits(81_000_000));
}

/// The words the reading check expects of the synthetic page.
fn expected_of(lines: &[Line]) -> Vec<verify::Expected> {
    lines
        .iter()
        .flat_map(|l| &l.words)
        .map(|w| verify::Expected {
            x: w.x,
            y: w.y,
            width: w.width,
            height: w.height,
            texts: vec![w.text.clone()],
        })
        .collect()
}

#[test]
#[allow(clippy::too_many_lines)] // one page through every reader in turn
fn the_reading_check_sends_a_misread_page_down_a_level_and_reads_it_again() {
    let (scan, mut lines) = scan();
    // The lines under the red stamp left out of the text layer: where the
    // stamp crosses black text, the recompressed JPEG's halved colour
    // resolution bleeds red into the strokes, which the guard rightly
    // refuses; this test needs a recompressed page that passes.
    lines.drain(3..7);
    let expected = vec![expected_of(&lines)];
    let words: Vec<verify::Word> = expected[0]
        .iter()
        .map(|e| verify::Word {
            x: e.x,
            y: e.y,
            width: e.width,
            height: e.height,
            text: e.texts[0].clone(),
        })
        .collect();
    let scans: Vec<&[u8]> = vec![&scan];
    let all: Vec<&[Line]> = vec![&lines];
    let calls = AtomicUsize::new(0);
    // Reads every drawing right.
    let right = |files: &[Vec<u8>], _: Option<&AtomicBool>| {
        calls.fetch_add(1, Ordering::SeqCst);
        files.iter().map(|_| Some(words.clone())).collect()
    };
    let mut checked = job(&scans, &all, 1);
    checked.expected = &expected;
    checked.read = Some(&right);
    let encoded = encode_pages(&checked);
    assert_eq!(encoded[0].stored.level(), Level::Layered);
    let a = encoded[0].agreement.unwrap();
    assert_eq!((a.missed, a.digits_changed), (0, 0));
    assert!(a.words > 100);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    // Reads one digit differently on a drawn (PNG) page, right on a JPEG.
    let wrong_on_png = |files: &[Vec<u8>], _: Option<&AtomicBool>| {
        files
            .iter()
            .map(|f| {
                let mut w = words.clone();
                if f.starts_with(b"\x89PNG") {
                    w[5].text.push('7');
                }
                Some(w)
            })
            .collect()
    };
    checked.read = Some(&wrong_on_png);
    let encoded = encode_pages(&checked);
    assert_eq!(
        encoded[0].stored.level(),
        Level::Recompressed,
        "{:?}",
        encoded[0].fallbacks
    );
    // First the misread word is made a picture region and the page read
    // again; still misread, it is stored recompressed.
    assert!(matches!(
        encoded[0].fallbacks[..],
        [Fallback::Vision(Level::Layered, a), Fallback::Vision(Level::Layered, b)]
            if a.digits_changed == 1 && b.digits_changed == 1
    ));
    assert!(
        encoded[0].fallbacks[0]
            .to_string()
            .starts_with("layered failed the reading check (1 of ")
    );
    assert_eq!(encoded[0].inconclusive, None);
    // Reads the same digit word differently on every picture, the
    // recompressed one too: the disagreement is Vision's, and the layered
    // page is kept.
    let wrong_everywhere = |files: &[Vec<u8>], _: Option<&AtomicBool>| {
        files
            .iter()
            .map(|_| {
                let mut w = words.clone();
                w[5].text.push('7');
                Some(w)
            })
            .collect()
    };
    checked.read = Some(&wrong_everywhere);
    let encoded = encode_pages(&checked);
    assert_eq!(
        encoded[0].stored.level(),
        Level::Layered,
        "{:?}",
        encoded[0].fallbacks
    );
    assert!(matches!(
        encoded[0].fallbacks[..],
        [
            Fallback::Vision(Level::Layered, _),
            Fallback::Vision(Level::Layered, _),
            Fallback::Vision(Level::Recompressed, b)
        ] if b.digits_changed == 1
    ));
    let why = encoded[0].inconclusive.unwrap();
    assert_eq!(
        (why.layered.digits_changed, why.recompressed.digits_changed),
        (1, 1)
    );
    assert_eq!(encoded[0].agreement, Some(why.layered));
    assert!(encoded[0].report.is_some_and(|r| r.passes(&guard::BOUNDS)));
    assert!(
        why.to_string()
            .starts_with("reading check inconclusive: the plain re-compression reads no better")
    );
    let summary = Summary::of(&encoded, &scans, Edge::default(), 1.0).to_string();
    assert!(
        summary.contains("1 layered with sharp edges (1 on an inconclusive reading check)"),
        "{summary}"
    );
    assert_eq!(encoded[0].reads_better, None);
    // Reads the layered page worse than the recompressed one, which fails
    // too: the recompressed page, never the scan.
    let worse_on_png = |files: &[Vec<u8>], _: Option<&AtomicBool>| {
        files
            .iter()
            .map(|f| {
                let mut w = words.clone();
                w[5].text.push('7');
                if f.starts_with(b"\x89PNG") {
                    w[9].text.push('7');
                }
                Some(w)
            })
            .collect()
    };
    checked.read = Some(&worse_on_png);
    let encoded = encode_pages(&checked);
    assert_eq!(
        encoded[0].stored.level(),
        Level::Recompressed,
        "{:?}",
        encoded[0].fallbacks
    );
    assert_eq!(encoded[0].inconclusive, None);
    let why = encoded[0].reads_better.unwrap();
    assert_eq!(
        (
            why.layered.map(|a| a.digits_changed),
            why.recompressed.digits_changed
        ),
        (Some(2), 1)
    );
    assert_eq!(encoded[0].agreement, Some(why.recompressed));
    assert!(encoded[0].report.is_some_and(|r| r.passes(&guard::BOUNDS)));
    assert!(matches!(
        encoded[0].fallbacks.last(),
        Some(Fallback::Vision(Level::Recompressed, _))
    ));
    assert!(
        why.to_string()
            .starts_with("reading check: both forms differ from the scan's reading; the plain re-compression reads better (layered: 2 digit words read differently")
    );
    let summary = Summary::of(&encoded, &scans, Edge::default(), 1.0).to_string();
    assert!(
        summary
            .contains("0 layered, 1 recompressed (1 on a failed reading check), 0 kept original"),
        "{summary}"
    );
    // Of two pages, cannot read the second's layered page (while it reads
    // the first's right), reads its recompressed one differently: the
    // recompressed page, with no layered reading.
    let unread_second_png = |files: &[Vec<u8>], _: Option<&AtomicBool>| {
        files
            .iter()
            .enumerate()
            .map(|(n, f)| {
                let png = f.starts_with(b"\x89PNG");
                let mut w = words.clone();
                if !png {
                    w[5].text.push('7');
                }
                (!png || n == 0).then_some(w)
            })
            .collect()
    };
    let two_scans: Vec<&[u8]> = vec![&scan, &scan];
    let two_lines: Vec<&[Line]> = vec![&lines, &lines];
    let two_expected = vec![expected[0].clone(), expected[0].clone()];
    let mut two = job(&two_scans, &two_lines, 2);
    two.expected = &two_expected;
    two.read = Some(&unread_second_png);
    let encoded = encode_pages(&two);
    assert_eq!(encoded[0].stored.level(), Level::Layered);
    assert!(encoded[0].fallbacks.is_empty());
    assert_eq!(encoded[1].stored.level(), Level::Recompressed);
    let why = encoded[1].reads_better.unwrap();
    assert_eq!(why.layered, None);
    assert!(why.to_string().contains("no layered form was read"));
    // Reads a digit word differently on the layered page and another on
    // the recompressed one: as many words each, but the recompressed page
    // reads the layered page's misread word right, so it is stored.
    let others_on_jpeg = |files: &[Vec<u8>], _: Option<&AtomicBool>| {
        files
            .iter()
            .map(|f| {
                let mut w = words.clone();
                let k = if f.starts_with(b"\x89PNG") { 5 } else { 9 };
                w[k].text.push('7');
                Some(w)
            })
            .collect()
    };
    checked.read = Some(&others_on_jpeg);
    let encoded = encode_pages(&checked);
    assert_eq!(
        encoded[0].stored.level(),
        Level::Recompressed,
        "{:?}",
        encoded[0].fallbacks
    );
    assert_eq!(encoded[0].inconclusive, None);
    let why = encoded[0].reads_better.unwrap();
    assert_eq!(
        (
            why.layered.map(|a| a.digits_changed),
            why.recompressed.digits_changed
        ),
        (Some(1), 1)
    );
    // Reads the layered page differently and cannot read the recompressed
    // one (it read the layered drawings, so it is not down): the scan.
    let unread_jpeg = |files: &[Vec<u8>], _: Option<&AtomicBool>| {
        files
            .iter()
            .map(|f| {
                f.starts_with(b"\x89PNG").then(|| {
                    let mut w = words.clone();
                    w[5].text.push('7');
                    w
                })
            })
            .collect()
    };
    checked.read = Some(&unread_jpeg);
    let encoded = encode_pages(&checked);
    assert_eq!(encoded[0].stored, Stored::Original);
    assert!(matches!(
        encoded[0].fallbacks[..],
        [
            Fallback::Vision(Level::Layered, _),
            Fallback::Vision(Level::Layered, _),
            Fallback::Unread(Level::Recompressed)
        ]
    ));
    assert!(!encoded[0].unread);
    // Reads nothing at all (Vision is down): the check stops and the
    // layered page the guard accepted stays, not read back.
    let unread = |files: &[Vec<u8>], _: Option<&AtomicBool>| files.iter().map(|_| None).collect();
    checked.read = Some(&unread);
    let encoded = encode_pages(&checked);
    assert_eq!(encoded[0].stored.level(), Level::Layered);
    assert!(encoded[0].fallbacks.is_empty());
    assert!(encoded[0].unread && encoded[0].agreement.is_none());
    let summary = Summary::of(&encoded, &scans, Edge::default(), 1.0).to_string();
    assert!(
        summary.contains("; 1 not read back (Vision read none of the drawings)"),
        "{summary}"
    );
    // A stop while reading: the page keeps its scan.
    let stop = AtomicBool::new(false);
    let stopping = |files: &[Vec<u8>], _: Option<&AtomicBool>| {
        stop.store(true, Ordering::SeqCst);
        files.iter().map(|_| None).collect()
    };
    checked.read = Some(&stopping);
    checked.stop = Some(&stop);
    let encoded = encode_pages(&checked);
    assert_eq!(encoded[0].stored, Stored::Original);
    assert_eq!(encoded[0].fallbacks, [Fallback::Stopped]);
}

#[test]
fn levels_have_names_and_parameters_scale_with_the_resolution() {
    assert_eq!(Level::default(), Level::Layered);
    for level in Level::ALL {
        assert_eq!(Level::parse(level.name()), Ok(level));
        assert_eq!(level.to_string(), level.name());
    }
    assert!(Level::parse("jbig2").is_err());
    assert_eq!(Edge::default(), Edge::Stencil);
    assert_eq!(Edge::ALL[0], Edge::default());
    assert_eq!(Params::for_dpi(300.0).edge, Edge::default());
    for (name, edge) in [
        ("soft", Edge::Soft { bits: 4 }),
        ("soft2", Edge::Soft { bits: 2 }),
        ("sharp", Edge::Stencil),
    ] {
        assert_eq!(Edge::parse(name), Ok(edge));
        assert_eq!(edge.to_string(), name);
    }
    assert_eq!(Edge::ALL.len(), 3);
    for bad in ["soft8", "stencil", "Soft", ""] {
        assert!(
            Edge::parse(bad)
                .unwrap_err()
                .contains("sharp, soft or soft2")
        );
    }
    let p300 = Params::for_dpi(300.0);
    let p600 = Params::for_dpi(600.0);
    assert_eq!(p600.threshold.radius, 2 * p300.threshold.radius);
    assert_eq!(p600.regions.cell, 2 * p300.regions.cell);
    assert_eq!(p600.halo, 2 * p300.halo);
    assert_eq!(p600.guard_window, 2 * p300.guard_window);
    assert_eq!(p600.guard_fringe, 2 * p300.guard_fringe);
    assert_eq!(p600.colour_cell, 2 * p300.colour_cell);
    assert_eq!(p600.repair_cell, 2 * p300.repair_cell);
    assert_eq!(p600.guard_sizes.tile, 2 * p300.guard_sizes.tile);
    assert_eq!(
        (p300.colour_cell, p300.repair_cell, p300.guard_sizes),
        (4, REPAIR_CELL, guard::Sizes::AT_300)
    );
    // Resolutions of the layers are in dpi, the same at any scan
    // resolution.
    assert!((p600.background_dpi - p300.background_dpi).abs() < f64::EPSILON);
    assert!(p300.background_dpi < 300.0 && p300.ink_cell_dpi <= p300.background_dpi);
    assert!(workers(0) >= 1 && workers(64) <= MAX_WORKERS);
    // Letter pages at 300 dpi: four at once; at 600 dpi: one.
    assert_eq!(threads_for(4, 2550 * 3300), 4);
    assert_eq!(threads_for(4, 5100 * 6600), 1);
    assert_eq!(threads_for(4, 0), 4);
}

/// What a pixel of [`tinted_page`] is.
const PAPER: u8 = 0;
const TEXT: u8 = 1;
const PHOTO: u8 = 5;

/// The photo of [`tinted_page`]: left, top, right, bottom.
const PHOTO_AT: Rect = Rect {
    x0: 100,
    y0: 1250,
    x1: 400,
    y1: 1450,
};

/// A page on tinted paper (`paper`, with grain and a slow texture): lines
/// of black words, the other side's text showing through between them,
/// faint pencil strokes in the margin and a photo under the text; with
/// `colour`, a yellow highlighter band over a line and a colour photo (a
/// colour page), else a grey photo (a grey page). Four bytes a pixel, the
/// text layer, and what each pixel is ([`PAPER`], [`TEXT`], [`PHOTO`],
/// anything else).
#[allow(clippy::too_many_lines)] // one page, drawn part by part
fn tinted_page(paper: [i32; 3], colour: bool) -> (Vec<u8>, Vec<Line>, Vec<u8>) {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let mut px = Vec::with_capacity(W * H * 4);
    // PAPER, TEXT, 2 show-through, 3 pencil, 4 highlighter, PHOTO.
    let mut kind = vec![PAPER; W * H];
    for y in 0..H {
        for x in 0..W {
            let g = i32::try_from(rng.next() % 11).unwrap() - 5;
            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            let t = (3.0 * ((x as f64) / 37.0).sin() * ((y as f64) / 53.0).cos()) as i32;
            let v = |base: i32| u8::try_from((base + g + t).clamp(0, 255)).unwrap();
            px.extend_from_slice(&[v(paper[0]), v(paper[1]), v(paper[2]), 255]);
        }
    }
    let mut lines = Vec::new();
    // Show-through: lighter glyph strokes between the rows, mirrored.
    for row in 0..20 {
        let top = 120 + row * 55 + 30;
        for gx in (110..990).step_by(11) {
            if (gx / 11) % 7 == 3 {
                continue;
            }
            for y in top..top + 18 {
                for dx in 0..3 {
                    let i = (y * W + gx + dx) * 4;
                    for c in 0..3 {
                        px[i + c] = px[i + c].saturating_sub(28);
                    }
                    kind[y * W + gx + dx] = 2;
                }
            }
        }
    }
    for row in 0..20 {
        let top = 120 + row * 55;
        let mut x = 100;
        let mut words = Vec::new();
        while x < 1000 {
            let len = 30 + usize::try_from(rng.next() % 90).unwrap();
            for gx in (x..x + len).step_by(9) {
                for y in top..top + 24 {
                    for dx in 0..3 {
                        let i = (y * W + gx + dx) * 4;
                        px[i..i + 3].copy_from_slice(&[28, 28, 32]);
                        kind[y * W + gx + dx] = TEXT;
                    }
                }
            }
            #[allow(clippy::cast_precision_loss)]
            words.push(Word::new(
                format!("w{row}x{x}"),
                x as f64,
                top as f64,
                (len + 2) as f64,
                24.0,
            ));
            x += len + 25;
        }
        lines.push(Line::from_boxes(words).unwrap());
    }
    // Faint pencil strokes in the margin.
    for k in 0..6 {
        let y0 = 200 + k * 180;
        for x in 1040..1160 {
            for dy in 0..2 {
                let y = y0 + (x % 23) / 4 + dy;
                let i = (y * W + x) * 4;
                for c in 0..3 {
                    px[i + c] = px[i + c].saturating_sub(32);
                }
                kind[y * W + x] = 3;
            }
        }
    }
    if colour {
        // A yellow highlighter band over row 10.
        for y in 115 + 10 * 55..150 + 10 * 55 {
            for x in 300..700 {
                let i = (y * W + x) * 4;
                let hl = [255_u32, 240, 110];
                for c in 0..3 {
                    px[i + c] = u8::try_from(u32::from(px[i + c]) * hl[c] / 255).unwrap();
                }
                if kind[y * W + x] == PAPER {
                    kind[y * W + x] = 4;
                }
            }
        }
    }
    // A photo: smooth shading with grain, mid-tones.
    let r = PHOTO_AT;
    for y in r.y0..r.y1 {
        for x in r.x0..r.x1 {
            let (dx, dy) = (
                i32::try_from(x - r.x0).unwrap(),
                i32::try_from(y - r.y0).unwrap(),
            );
            let g = i32::try_from(rng.next() % 17).unwrap() - 8;
            let p = if colour {
                [70 + dx * 2 / 5, 60 + dy / 2, 170 - dx / 3]
            } else {
                let v = 60 + dx / 3 + dy / 3;
                [v, v, v]
            };
            let i = (y * W + x) * 4;
            for c in 0..3 {
                px[i + c] = u8::try_from((p[c] + g).clamp(0, 255)).unwrap();
            }
            kind[y * W + x] = PHOTO;
        }
    }
    (px, lines, kind)
}

/// The mean red, green and blue of `image` (four bytes a pixel) over the
/// pixels `chosen`, and how many there are.
fn mean_rgb(image: &[u8], chosen: &[bool]) -> ([f64; 3], usize) {
    let mut sum = [0.0_f64; 3];
    let mut n = 0;
    for (p, _) in image
        .as_chunks::<4>()
        .0
        .iter()
        .zip(chosen)
        .filter(|(_, c)| **c)
    {
        for (s, v) in sum.iter_mut().zip(p) {
            *s += f64::from(*v);
        }
        n += 1;
    }
    #[allow(clippy::cast_precision_loss)]
    let mean = sum.map(|s| s / n.max(1) as f64);
    (mean, n)
}

/// Luminance and the blue and red differences from it.
fn tone_and_colour(p: [f64; 3]) -> [f64; 3] {
    let l = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
    [l, p[2] - l, p[0] - l]
}

#[test]
#[allow(clippy::too_many_lines)] // one page set, each region measured
fn every_region_of_a_written_layered_page_draws_the_scans_paper_tone() {
    // Warm and cool tinted paper on colour pages (the highlighter and the
    // photo), and warm paper on a grey page; each with picture regions
    // made by repair over the show-through and the margin (one small
    // enough to be a JPEG), and the photo found as a picture.
    let repair = [
        Rect {
            x0: 100,
            y0: 300,
            x1: 500,
            y1: 420,
        },
        Rect {
            x0: 600,
            y0: 700,
            x1: 1000,
            y1: 900,
        },
        Rect {
            x0: 1030,
            y0: 180,
            x1: 1180,
            y1: 600,
        },
        Rect {
            x0: 1100,
            y0: 1300,
            x1: 1110,
            y1: 1310,
        },
    ];
    let mut codecs = Vec::new();
    for (paper, colour) in [
        ([236, 232, 222], true),
        ([226, 231, 240], true),
        ([236, 232, 222], false),
    ] {
        let (px, lines, kind) = tinted_page(paper, colour);
        let (wu, hu) = (u32::try_from(W).unwrap(), u32::try_from(H).unwrap());
        let scan = jpeg_of_pixels(&px, wu, hu, 4, 0.95).unwrap();
        let page = PagePixels::decode(&scan).unwrap();
        assert_eq!(page_has_colour(&page, 4), colour);
        let boxes = text_boxes(&lines);
        // Paper with nothing within 4 pixels.
        let marked: Vec<u8> = kind.iter().map(|&k| u8::from(k != PAPER)).collect();
        let near = raster::dilate(&marked, W, H, 4);
        for edge in [Edge::Stencil, Edge::Soft { bits: 4 }] {
            let case = format!("paper {paper:?}, {edge:?}");
            let params = Params {
                edge,
                ..Params::for_dpi(300.0)
            };
            let survey = Survey::of(&page, &boxes, &params);
            let (layers, report) = layered_rounds(
                &page,
                &survey,
                &boxes,
                300.0,
                &params,
                &repair,
                REPAIR_ROUNDS,
            )
            .unwrap();
            assert!(report.passes(&params.bounds), "{case}: {report}");
            // One colour treatment for every continuous-tone image.
            for image in
                std::iter::once(&layers.background).chain(layers.pictures.iter().map(|p| &p.image))
            {
                assert_eq!(image.grey, !colour, "{case}: {image:?}");
                codecs.push(image.codec);
            }
            // The PDF writer refuses a page whose images mix the two.
            let mut mixed = layers.clone();
            let first = &mut mixed.pictures[0].image;
            let (fw, fh) = (first.width as usize, first.height as usize);
            *first =
                pixels_image(&vec![200; fw * fh * 4], None, (fw, fh), 0.5, !colour, false).unwrap();
            assert!(matches!(
                crate::pdf::check_layers(&mixed),
                Err(crate::pdf::PdfError::MixedColourSpaces)
            ));
            // Each pixel's region: 0 background, 1 the photo's picture,
            // 2 a repaired picture.
            let mut region = vec![0_u8; W * H];
            let mut found = 0;
            for p in &layers.pictures {
                let r = Rect {
                    x0: p.x as usize,
                    y0: p.y as usize,
                    x1: (p.x + p.image.width) as usize,
                    y1: (p.y + p.image.height) as usize,
                };
                let photo = r.x0 <= PHOTO_AT.x0
                    && r.x1 >= PHOTO_AT.x1
                    && r.y0 <= PHOTO_AT.y0
                    && r.y1 >= PHOTO_AT.y1;
                found += usize::from(photo);
                for y in r.y0..r.y1 {
                    region[y * W + r.x0..y * W + r.x1].fill(if photo { 1 } else { 2 });
                }
            }
            assert!(
                found == 1 && layers.pictures.len() >= 3,
                "{case}: {:?}",
                layers.pictures
            );
            let stored = Stored::Layered(layers);
            let pdf = one_page_pdf(&stored, &scan, &lines);
            if !pdf_renderer_available(&pdf) {
                return;
            }
            let composed = render(&stored, &page).unwrap();
            let drawn = crate::imageio::render_pdf_page(&pdf, 0, 300.0 / 72.0)
                .unwrap()
                .into_pixels();
            let paper_in = |r: u8| -> Vec<bool> {
                (0..W * H)
                    .map(|i| near[i] == 0 && kind[i] == PAPER && region[i] == r)
                    .collect()
            };
            let kinds = [
                ("background paper", paper_in(0)),
                ("photo picture paper", paper_in(1)),
                ("repaired picture paper", paper_in(2)),
                (
                    "ink",
                    (0..W * H)
                        .map(|i| kind[i] == TEXT && region[i] == 0)
                        .collect(),
                ),
                ("photo", (0..W * H).map(|i| kind[i] == PHOTO).collect()),
            ];
            let mut offsets = Vec::new();
            for (name, chosen) in &kinds {
                let (s, n) = mean_rgb(&page.rgbx, chosen);
                let (c, _) = mean_rgb(&composed, chosen);
                let (d, _) = mean_rgb(&drawn, chosen);
                eprintln!("{case}: {name} ({n} px): scan {s:.1?}, composed {c:.1?}, drawn {d:.1?}");
                assert!(n >= 300, "{case}: {name}: {n} pixels");
                // The viewer draws what the guard composed.
                for k in 0..3 {
                    assert!(
                        (d[k] - c[k]).abs() <= 1.5,
                        "{case}: {name}: drawn {d:?} composed {c:?}"
                    );
                }
                // And the scan's tone and colour, within the guard's bounds.
                let (ts, td) = (tone_and_colour(s), tone_and_colour(d));
                assert!(
                    (ts[0] - td[0]).abs() <= f64::from(params.bounds.max_tile_tone),
                    "{case}: {name}: tone {ts:?} drawn {td:?}"
                );
                for k in 1..3 {
                    assert!(
                        (ts[k] - td[k]).abs() <= f64::from(params.bounds.max_tile_colour),
                        "{case}: {name}: colour {ts:?} drawn {td:?}"
                    );
                }
                offsets.push([d[0] - s[0], d[1] - s[1], d[2] - s[2]]);
            }
            // The paper is drawn the same in every region: what the drawing
            // changes of the scan's paper (a grey page's tint, the coding)
            // it changes alike under the pictures and the background, so no
            // picture shows as a patch of another tone.
            for (n, offset) in offsets.iter().enumerate().take(3).skip(1) {
                for k in 0..3 {
                    assert!(
                        (offset[k] - offsets[0][k]).abs() <= 2.0,
                        "{case}: {} drawn {offset:.1?} off the scan, the background {:.1?}",
                        kinds[n].0,
                        offsets[0]
                    );
                }
            }
        }
    }
    // The pages had JPEG 2000 and JPEG images.
    assert!(
        codecs.contains(&Codec::Jpx) && codecs.contains(&Codec::Jpeg),
        "{codecs:?}"
    );
}
