// Synthetic frames: pixel coordinates far inside every type.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

use std::sync::atomic::AtomicBool;

use super::{Outcome, Sheet, place_sheet, place_sheets};
use crate::geometry::{Container, StandardSize};
use crate::imageio::{DecodedImage, RgbaImage, jpeg_of_pixels, render_pdf_page};
use crate::orient::Orientation;
use crate::pdf::{Page, PdfWriter};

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
    )
    .unwrap();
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
    let outcomes = place_sheets(&sheets, DPI, StandardSize::Letter, 2, None);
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
    let outcomes = place_sheets(&sheets[1..], 100.0, StandardSize::Letter, 1, None);
    assert!(matches!(&outcomes[0], Outcome::Failed(_)), "{outcomes:?}");
    let stop = AtomicBool::new(true);
    let outcomes = place_sheets(&sheets, DPI, StandardSize::Letter, 2, Some(&stop));
    assert!(outcomes.iter().all(|o| matches!(o, Outcome::Stopped)));
}
