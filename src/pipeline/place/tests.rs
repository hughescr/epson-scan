// Synthetic frames: pixel coordinates far inside every type.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

use std::sync::atomic::AtomicBool;

use super::{Also, Outcome, Sheet, place_sheet, place_sheets};
use crate::geometry::{Container, StandardSize};
use crate::imageio::{DecodedImage, RgbaImage, jpeg_of_pixels, render_pdf_page};
use crate::orient::Orientation;
use crate::pdf::{Page, PdfWriter};
use crate::showthrough::Stage;

/// The resolution of the synthetic frames.
pub(crate) const DPI: f64 = 150.0;
/// A Letter frame at 150 dpi.
const W: u32 = 1275;
const H: u32 = 1650;
const PLATE: [u8; 3] = [72, 82, 82];
const PAPER: [u8; 3] = [238, 238, 238];

/// A frame of the plate with a 1230 x 1600 sheet in it, turned by `tilt`
/// degrees about the frame's centre; on the front a black 30 x 30 mark
/// with its corner at (400, 500) of the paper. The back is the front's
/// frame mirrored left to right, without the mark. A JPEG, as the scanner
/// sends its frames.
pub(crate) fn frame(tilt: f64, back: bool) -> Vec<u8> {
    let (s, c) = tilt.to_radians().sin_cos();
    let (cx, cy) = (f64::from(W) / 2.0, f64::from(H) / 2.0);
    let (pw, ph) = (1230.0, 1600.0);
    let mut px = vec![0_u8; (W * H * 4) as usize];
    for y in 0..H {
        for x in 0..W {
            // The front's frame position of this pixel's centre.
            let fx = if back {
                f64::from(W - 1 - x)
            } else {
                f64::from(x)
            } + 0.5;
            let (dx, dy) = (fx - cx, f64::from(y) + 0.5 - cy);
            // Turned back into the paper's own axes, from its corner.
            let (u, v) = (c * dx + s * dy + pw / 2.0, -s * dx + c * dy + ph / 2.0);
            let colour = if !(0.0..pw).contains(&u) || !(0.0..ph).contains(&v) {
                PLATE
            } else if !back && (400.0..430.0).contains(&u) && (500.0..530.0).contains(&v) {
                [0, 0, 0]
            } else {
                PAPER
            };
            let k = ((y * W + x) * 4) as usize;
            px[k..k + 3].copy_from_slice(&colour);
            px[k + 3] = 255;
        }
    }
    jpeg_of_pixels(&px, W, H, 4, 0.9).unwrap()
}

/// A sheet like [`frame`]'s (no tilt) whose front prints text-like strokes
/// (dark grey, deterministic) and whose back, its mirror image, shows them
/// through at a tenth of their darkness: front and back frames as JPEGs.
pub(crate) fn printed_frames() -> (Vec<u8>, Vec<u8>) {
    let (pw, ph) = (1230_u32, 1600_u32);
    let (ox, oy) = ((W - pw) / 2, (H - ph) / 2);
    // Strokes: 2 to 3 pixels wide, 11 high, in words along rows.
    let mut ink = vec![0_f32; (pw * ph) as usize];
    let mut seed = 7_u64;
    let mut next = |n: u32| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 33) as u32) % n
    };
    let mut y = 80;
    while y + 20 < ph - 80 {
        let mut x = 90 + next(30);
        while x + 80 < pw - 90 {
            let end = x + 15 + next(55);
            let mut cx = x;
            while cx < end {
                let stroke = 2 + next(2);
                let tall = if next(5) == 0 { 5 } else { 0 };
                for yy in y - tall..y + 11 {
                    for xx in cx..cx + stroke {
                        ink[(yy * pw + xx) as usize] = 0.85;
                    }
                }
                cx += stroke + 1 + next(3);
            }
            x = end + 8 + next(12);
        }
        y += 24 + next(10);
    }
    // The paper spreads the ink it shows through: the ghost is blurred
    // (a 3 x 3 mean, twice).
    let mean3 = |plane: &[f32]| -> Vec<f32> {
        (0..plane.len())
            .map(|i| {
                let (x, y) = (i % pw as usize, i / pw as usize);
                let mut sum = 0.0;
                for yy in y.saturating_sub(1)..(y + 2).min(ph as usize) {
                    for xx in x.saturating_sub(1)..(x + 2).min(pw as usize) {
                        sum += plane[yy * pw as usize + xx];
                    }
                }
                sum / 9.0
            })
            .collect()
    };
    let spread = mean3(&mean3(&ink));
    let make = |back: bool| {
        let mut px = vec![0_u8; (W * H * 4) as usize];
        for y in 0..H {
            for x in 0..W {
                let fx = if back { W - 1 - x } else { x };
                let colour = if (ox..ox + pw).contains(&fx) && (oy..oy + ph).contains(&y) {
                    let at = ((y - oy) * pw + fx - ox) as usize;
                    let d = if back { 0.10 * spread[at] } else { ink[at] };
                    // The paper's grain: a few levels, deterministic.
                    let grain = ((x * 7919 + y * 104_729 + u32::from(back) * 31) % 7) as f32 - 3.0;
                    let v = (f32::from(PAPER[0]) * (1.0 - d) + grain).round() as u8;
                    [v, v, v]
                } else {
                    PLATE
                };
                let k = ((y * W + x) * 4) as usize;
                px[k..k + 3].copy_from_slice(&colour);
                px[k + 3] = 255;
            }
        }
        jpeg_of_pixels(&px, W, H, 4, 0.9).unwrap()
    };
    (make(false), make(true))
}

#[test]
fn asked_to_a_faces_cleaned_page_has_the_other_faces_show_through_removed_on_its_placed_page() {
    let (front, back) = printed_frames();
    let sheet = Sheet {
        front: &front,
        back: Some(&back),
    };
    let plain = place_sheet(sheet, DPI, StandardSize::Letter, Also::default()).unwrap();
    let also = Also {
        judge: None,
        clean: true,
    };
    let placed = place_sheet(sheet, DPI, StandardSize::Letter, also).unwrap();
    let report = placed
        .cleaning
        .as_ref()
        .expect("asked for, with a back")
        .as_ref()
        .expect("made");
    assert_eq!(report.stage, Stage::Sheet, "{report}");
    // The front has nothing behind it (its fit is no show-through, and
    // nothing of it is lifted); the back's ghost is lifted.
    assert_eq!(report.lifted[0], 0, "{report}");
    assert!(report.lifted[1] > 50_000, "{report}");
    let back = placed.back.as_ref().expect("placed");
    let cleaned = back.cleaned.as_ref().expect("the back's ghost is removed");
    assert_eq!(back.read_page(), cleaned.read.as_slice());
    let cleaned = &cleaned.read;
    // The placed pages (`page`) are those of a sheet placed without the
    // removal, and the cleaned page has their geometry.
    assert_eq!(back.page, plain.back.as_ref().expect("placed").page);
    assert_eq!(placed.front.page, plain.front.page);
    let (raw, clean) = (
        DecodedImage::decode(&back.page)
            .and_then(|d| d.rgba())
            .unwrap(),
        DecodedImage::decode(cleaned)
            .and_then(|d| d.rgba())
            .unwrap(),
    );
    assert_eq!((raw.width(), raw.height()), (clean.width(), clean.height()));
    // The ghost is gone: far fewer pixels 10 levels under the paper.
    let dark = |img: &RgbaImage| {
        img.pixels()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[0] < PAPER[0] - 10 && p[0] > 150)
            .count()
    };
    let (before, after) = (dark(&raw), dark(&clean));
    assert!(before > 20_000, "{before}");
    assert!(after * 20 < before, "{after} of {before}");
}

/// The mean absolute difference (levels, over every channel) of two JPEGs
/// of one size.
fn mean_difference(a: &[u8], b: &[u8]) -> f64 {
    let decode = |jpeg: &[u8]| DecodedImage::decode(jpeg).and_then(|d| d.rgba()).unwrap();
    let (a, b) = (decode(a), decode(b));
    assert_eq!((a.width(), a.height()), (b.width(), b.height()));
    let (mut sum, mut n) = (0.0, 0.0);
    for (p, q) in a
        .pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.pixels().as_chunks::<4>().0)
    {
        for k in 0..3 {
            sum += f64::from(p[k].abs_diff(q[k]));
            n += 1.0;
        }
    }
    sum / n
}

#[test]
fn a_cleaned_faces_picture_is_its_read_page_no_larger_than_the_scanners_jpeg() {
    // Placed and not placed: the picture stored as received is the same
    // page as the readers read (the same size, within JPEG error), no
    // larger than the side's own JPEG; it is the read page itself only
    // when that fits.
    let (front, back) = printed_frames();
    let placed = place_sheet(
        Sheet {
            front: &front,
            back: Some(&back),
        },
        DPI,
        StandardSize::Letter,
        Also {
            judge: None,
            clean: true,
        },
    )
    .unwrap();
    let on_page = placed
        .back
        .unwrap()
        .cleaned
        .expect("the back's ghost is removed");
    let (_, [none, off_page]) = super::clean_pair(&front, &back, DPI).unwrap();
    assert!(none.is_none());
    let off_page = off_page.expect("the back's ghost is removed");
    for cleaned in [on_page, off_page] {
        assert_eq!(
            cleaned.picture == cleaned.read,
            cleaned.read.len() <= back.len()
        );
        assert!(
            cleaned.picture.len() <= back.len(),
            "{} > {}",
            cleaned.picture.len(),
            back.len()
        );
        let mean = mean_difference(&cleaned.picture, &cleaned.read);
        assert!(mean < 2.0, "mean difference {mean}");
    }
}

/// A page of paper grain and print-like noise (RGBA), `w` x `h`.
fn noisy_page(w: u32, h: u32) -> Vec<u8> {
    let mut px = vec![255_u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let v = ((x * 7919 + y * 104_729) % 97) as u8;
            let ink = (x / 9 + y / 13) % 5 == 0;
            let level = if ink { 40 + v / 3 } else { 200 + v / 2 };
            let k = ((y * w + x) * 4) as usize;
            px[k..k + 3].copy_from_slice(&[level, level, level.saturating_sub(4)]);
        }
    }
    px
}

#[test]
fn a_picture_is_the_highest_quality_that_fits_the_scanners_jpeg_and_the_read_page_when_it_fits() {
    use super::{PAGE_QUALITY, PICTURE_TOP_QUALITY, picture_jpeg};
    let (w, h) = (600, 800);
    let px = noisy_page(w, h);
    let at = |quality: f64| jpeg_of_pixels(&px, w, h, 4, quality).unwrap();
    let read = at(PAGE_QUALITY);
    // The read page fits: it is the picture, no encode made.
    assert_eq!(picture_jpeg(&px, w, h, &read, read.len()).unwrap(), read);
    // A budget the quality 0.6 meets: the bisection (0.4, 0.6, then 0.7
    // and 0.65 or 0.75) keeps 0.6 or better, and never over the budget.
    const { assert!(PICTURE_TOP_QUALITY > 0.6) };
    let budget = at(0.6).len();
    assert!(at(0.7).len() > budget && budget > at(0.4).len());
    let picture = picture_jpeg(&px, w, h, &read, budget).unwrap();
    assert!(picture.len() <= budget && picture.len() >= at(0.6).len());
    // A budget nothing meets: the smallest made, the last try (0.05).
    assert_eq!(picture_jpeg(&px, w, h, &read, 100).unwrap(), at(0.05));
}

/// The centre of the black pixels (far darker than the plate).
fn dark_centre(image: &RgbaImage) -> (f64, f64) {
    let w = image.width() as usize;
    let (mut n, mut sx, mut sy) = (0.0, 0.0, 0.0);
    for (k, p) in image.pixels().as_chunks::<4>().0.iter().enumerate() {
        if p[..3].iter().all(|&c| c < 36) {
            n += 1.0;
            sx += (k % w) as f64 + 0.5;
            sy += (k / w) as f64 + 0.5;
        }
    }
    assert!(n > 0.0, "no dark pixel");
    (sx / n, sy / n)
}

#[test]
fn a_tilted_sheet_is_placed_on_an_exact_page_and_its_jpeg_lands_where_the_page_shows_it() {
    let (front, back) = (frame(1.0, false), frame(1.0, true));
    let sheet = place_sheet(
        Sheet {
            front: &front,
            back: Some(&back),
        },
        DPI,
        StandardSize::Letter,
        Also::default(),
    )
    .unwrap();
    assert!(sheet.blank.is_none(), "not asked for");
    assert!(sheet.cleaning.is_none(), "not asked for");
    let report = sheet.report;
    assert_eq!(report.class, Some(StandardSize::Letter));
    assert_eq!(report.container, Container::Paper);
    assert!((report.angle.abs() - 1.0).abs() < 0.1, "{}", report.angle);
    assert!(
        report.reduction_pct.abs() < 1e-9,
        "{}",
        report.reduction_pct
    );
    let line = report.to_string();
    assert!(line.starts_with("letter, paper, angle "), "{line}");
    assert!(
        line.contains(", reduction 0.00 %, padding rows 0/0, "),
        "{line}"
    );
    // Both faces are the exact page, and the page is what the plan says.
    let back = sheet.back.expect("the back is placed");
    for placed in [&sheet.front, &back] {
        assert_eq!((placed.placement.width, placed.placement.height), (W, H));
        let decoded = DecodedImage::decode(&placed.page).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (W, H));
    }
    // The scanner's JPEG, drawn on the page through the placement, shows
    // the mark where the rendered page has it: the text layer, in the
    // rendered page's pixels, lines up with the picture.
    let rendered = DecodedImage::decode(&sheet.front.page)
        .and_then(|d| d.rgba())
        .unwrap();
    let mut w = PdfWriter::new(Vec::new()).unwrap();
    let report = w
        .add_placed_page(
            &Page {
                jpeg: &front,
                dpi: DPI,
                lines: &[],
            },
            &sheet.front.placement,
            Orientation::Up,
        )
        .unwrap();
    assert_eq!((report.width_pt, report.height_pt), (612.0, 792.0));
    let pdf = w.finish().unwrap();
    let drawn = render_pdf_page(&pdf, 0, DPI / 72.0).unwrap();
    assert_eq!((drawn.width(), drawn.height()), (W, H));
    let (a, b) = (dark_centre(&rendered), dark_centre(&drawn));
    assert!(
        (a.0 - b.0).abs() < 1.0 && (a.1 - b.1).abs() < 1.0,
        "rendered {a:?}, drawn {b:?}"
    );
    // The mark is straightened: its centre on the page is where it is on
    // the paper, the paper centred on the page.
    let expect = (
        f64::from(W) / 2.0 - 615.0 + 415.0,
        f64::from(H) / 2.0 - 800.0 + 515.0,
    );
    assert!(
        (a.0 - expect.0).abs() < 2.0 && (a.1 - expect.1).abs() < 2.0,
        "{a:?} not {expect:?}"
    );
}

#[test]
fn a_sheet_that_cannot_be_placed_fails_alone_and_a_stop_starts_none() {
    let good = frame(0.0, false);
    let sheets = [
        Sheet {
            front: b"not a jpeg",
            back: None,
        },
        Sheet {
            front: &good,
            back: None,
        },
    ];
    let outcomes = place_sheets(&sheets, DPI, StandardSize::Letter, 2, None, Also::default());
    assert_eq!(outcomes.len(), 2);
    assert!(
        matches!(&outcomes[0], Outcome::Failed(why) if why.starts_with("front: ")),
        "{:?}",
        outcomes[0]
    );
    match &outcomes[1] {
        Outcome::Placed(sheet) => {
            assert!(sheet.back.is_none());
            assert_eq!(sheet.report.padding_rows, (0, None));
        }
        other => panic!("{other:?}"),
    }
    // A resolution the geometry refuses fails the sheet, not the run.
    let outcomes = place_sheets(
        &sheets[1..],
        100.0,
        StandardSize::Letter,
        1,
        None,
        Also::default(),
    );
    assert!(matches!(&outcomes[0], Outcome::Failed(_)), "{outcomes:?}");
    let stop = AtomicBool::new(true);
    let outcomes = place_sheets(
        &sheets,
        DPI,
        StandardSize::Letter,
        2,
        Some(&stop),
        Also::default(),
    );
    assert!(outcomes.iter().all(|o| matches!(o, Outcome::Stopped)));
}

#[test]
fn asked_to_a_placed_duplex_sheet_gets_its_joint_blank_decision_and_a_single_face_none() {
    let (front, back) = (frame(1.0, false), frame(1.0, true));
    let params = crate::sheetblank::Params::default();
    let sheets = [
        Sheet {
            front: &front,
            back: Some(&back),
        },
        Sheet {
            front: &front,
            back: None,
        },
    ];
    let also = Also {
        judge: Some(&params),
        clean: false,
    };
    let outcomes = place_sheets(&sheets, DPI, StandardSize::Letter, 2, None, also);
    let Outcome::Placed(sheet) = &outcomes[0] else {
        panic!("{:?}", outcomes[0]);
    };
    let verdict = sheet
        .blank
        .as_ref()
        .expect("asked for, with a back")
        .as_ref()
        .expect("judged");
    // The front's mark (900 pixels at 150 dpi) is ink; the back is paper.
    assert!(!verdict.front.blank, "{:?}", verdict.front);
    assert!(verdict.back.blank, "{:?}", verdict.back);
    assert_eq!(verdict.front.plain.is_blank(), verdict.front.blank);
    let Outcome::Placed(single) = &outcomes[1] else {
        panic!("{:?}", outcomes[1]);
    };
    assert!(single.blank.is_none(), "no back, no joint decision");
}

#[test]
fn asked_not_to_clean_a_sheet_with_a_ghost_has_no_cleaned_page_and_no_removal_and_a_face_alone_none()
 {
    let (front, back) = printed_frames();
    let params = crate::sheetblank::Params::default();
    let plain = place_sheet(
        Sheet {
            front: &front,
            back: Some(&back),
        },
        DPI,
        StandardSize::Letter,
        Also::default(),
    )
    .unwrap();
    // With the joint decision asked for but not the removal (as with
    // `--bleed-through keep`): the decision is made, nothing is lifted,
    // and the pages are those of a sheet placed with neither.
    let judged = place_sheet(
        Sheet {
            front: &front,
            back: Some(&back),
        },
        DPI,
        StandardSize::Letter,
        Also {
            judge: Some(&params),
            clean: false,
        },
    )
    .unwrap();
    assert!(judged.blank.as_ref().is_some_and(Result::is_ok));
    assert!(judged.cleaning.is_none());
    let back_page = judged.back.as_ref().expect("placed");
    assert!(back_page.cleaned.is_none());
    assert_eq!(back_page.read_page(), back_page.page.as_slice());
    assert_eq!(back_page.page, plain.back.as_ref().unwrap().page);
    assert_eq!(judged.front.page, plain.front.page);
    // A face with no other face has nothing to lift from, though asked.
    let alone = place_sheet(
        Sheet {
            front: &front,
            back: None,
        },
        DPI,
        StandardSize::Letter,
        Also {
            judge: Some(&params),
            clean: true,
        },
    )
    .unwrap();
    assert!(alone.cleaning.is_none() && alone.blank.is_none());
    assert!(alone.front.cleaned.is_none());
    assert_eq!(alone.front.read_page(), alone.front.page.as_slice());
}

#[test]
fn a_sheet_whose_faces_differ_in_size_is_not_placed_so_nothing_of_it_is_lifted_or_judged() {
    // A small frame for the back: the plan cannot be made for the pair, so
    // the sheet is not placed at all (the job reads its files as they are and
    // reports the removal as not made).
    let front = frame(0.0, false);
    let small = {
        let px = vec![200_u8; 400 * 300 * 4];
        jpeg_of_pixels(&px, 400, 300, 4, 0.9).unwrap()
    };
    let params = crate::sheetblank::Params::default();
    let also = Also {
        judge: Some(&params),
        clean: true,
    };
    let sheet = Sheet {
        front: &front,
        back: Some(&small),
    };
    let why = place_sheet(sheet, DPI, StandardSize::Letter, also).expect_err("not placed");
    assert!(!why.is_empty());
    // Through the pool: the sheet fails alone, its neighbour is placed.
    let good = Sheet {
        front: &front,
        back: None,
    };
    let outcomes = place_sheets(&[sheet, good], DPI, StandardSize::Letter, 2, None, also);
    assert!(
        matches!(outcomes[0], Outcome::Failed(_)),
        "{:?}",
        outcomes[0]
    );
    assert!(
        matches!(outcomes[1], Outcome::Placed(_)),
        "{:?}",
        outcomes[1]
    );
}
