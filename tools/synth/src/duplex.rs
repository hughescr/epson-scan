//! Duplex sheets with bleed-through: both sides of one sheet, each showing
//! the other side's print faint and mirrored, for measuring `scand`'s
//! bleed-through rule (`synth duplex`).
//!
//! A sheet is two clean pages (or one page and blank paper). Each side is the
//! page's own pixels (optionally faded to light grey print), times the other
//! side's print seen from behind: the other page mirrored left to right,
//! shifted by the sheet's registration offset, blurred by the paper and
//! darkened by `strength` (as the `show_through` stage does, but with the
//! sheet's real other side, the same offset seen from both faces, and the
//! faded ink where the other side is faded). Then paper tint, fibre texture,
//! sensor noise and JPEG coding, each a seeded `synth` stage. Nothing moves
//! the page, so the truth line boxes are the clean page's.
//!
//! Output, per sheet `<case>`: `<case>__front.jpg` and `<case>__back.jpg`,
//! each with `<image>.truth.json` (`{"page", "partner", "strength",
//! "offset_px", "blur_px", "faded", "truth", "line_boxes"}`; a blank side has
//! no truth lines) and `<image>.ink.png` (where the image's ink comes from:
//! 0 its own print, 128 only the other side's print, 255 neither), and one
//! `pairs.txt` listing `front back` per sheet.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde_json::json;

use crate::apply::render;
use crate::image::Image;
use crate::output::encode;
use crate::page::Page;
use crate::params::plan_stage;
use crate::rng::Rng;
use crate::stage::{Kind, Severity};

/// What a sheet's back is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Back {
    /// Another printed page.
    Printed(&'static str),
    /// Blank paper.
    Blank,
    /// Another page, its print faded to light grey.
    Faded(&'static str),
}

/// The sheets: `(case, front, back)`. Every case is made at each strength of
/// [`STRENGTHS`].
pub const SHEETS: &[(&str, &str, Back)] = &[
    ("letter_dense", "page_letter", Back::Printed("page_dense")),
    ("bank", "rd_bank_p1", Back::Printed("rd_bank_p2")),
    ("cp2000", "rd_cp2000_p1", Back::Printed("rd_cp2000_p2")),
    ("utility", "rd_utility_p1", Back::Printed("rd_utility_p2")),
    ("invoice_table", "invoice_small", Back::Printed("page_table")),
    ("5071c_lease", "rd_5071c", Back::Printed("rd_lease")),
    ("columns_ledger", "mixed_columns", Back::Printed("ledger_digits")),
    ("phone", "rd_phone_p1", Back::Printed("rd_phone_p2")),
    ("letter_blank", "page_letter", Back::Blank),
    ("5071c_blank", "rd_5071c", Back::Blank),
    ("dense_blank", "page_dense", Back::Blank),
    ("bank_blank", "rd_bank_p1", Back::Blank),
    ("invoice_blank", "rd_invoice", Back::Blank),
    ("dense_grey", "page_dense", Back::Printed("grey_text")),
    ("letter_grey", "page_letter", Back::Printed("grey_text")),
    ("bank_faded", "rd_bank_p1", Back::Faded("rd_5071c")),
    ("dense_faded", "page_dense", Back::Faded("page_letter")),
    ("cp2000_faded", "rd_cp2000_p1", Back::Faded("rd_hoa")),
];

/// The bleed-through strengths: how much of the other side's ink darkens
/// the paper (the `show_through` stage's typical to harsh range and beyond).
pub const STRENGTHS: [f64; 3] = [0.10, 0.18, 0.28];

/// The contrast left to faded print (light grey, about 180 on white paper).
const FADED: f64 = 0.3;

/// One side before the paper stages: its pixels and its page (truth).
struct Side {
    image: Image,
    page: Option<Arc<Page>>,
}

fn printed(page: &Arc<Page>, faded: bool) -> Side {
    let mut image = Image::from_rgb8(page.w, page.h, &page.rgb);
    if faded {
        let k = FADED as f32;
        for v in &mut image.px {
            *v = 255.0 - (255.0 - *v) * k;
        }
    }
    Side { image, page: Some(Arc::clone(page)) }
}

/// `own` darkened by `other` seen from behind: front pixel `(x, y)` lies over
/// back pixel `(w - 1 - x - ox, y - oy)`; for the back, `front` is false and
/// the same physical relation is applied the other way.
fn bleed(own: &Image, other: &Image, (ox, oy): (i64, i64), front: bool, blur: f32, strength: f32) -> Image {
    let mut behind = Image::new(own.w, own.h, [255.0; 3]);
    let w = own.w as i64;
    for y in 0..own.h {
        let sy = if front { y as i64 - oy } else { y as i64 + oy };
        if sy < 0 || sy >= other.h as i64 {
            continue;
        }
        let src = other.row(sy as usize);
        let row = behind.row_mut(y);
        for x in 0..own.w {
            let sx = w - 1 - x as i64 - ox;
            if sx < 0 || sx >= other.w as i64 {
                continue;
            }
            let p = &src[sx as usize * 3..sx as usize * 3 + 3];
            let l = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
            row[x * 3..x * 3 + 3].copy_from_slice(&[l, l, l]);
        }
    }
    behind.gaussian(blur);
    let mut out = own.clone();
    for (p, q) in out.px.chunks_exact_mut(3).zip(behind.px.chunks_exact(3)) {
        let g = 1.0 - strength * (255.0 - q[0]).max(0.0) / 255.0;
        for v in p.iter_mut() {
            *v *= g;
        }
    }
    out
}

/// Where each pixel's ink comes from, as an RGB PNG of grey levels: 0 where
/// the side's own clean page has ink (luma under 160, before any fading),
/// 128 where only the other side's clean page does (seen from behind, as
/// [`bleed`] places it), 255 elsewhere.
fn ink_labels(
    own: Option<&Arc<Page>>,
    other: Option<&Arc<Page>>,
    w: usize,
    h: usize,
    (ox, oy): (i64, i64),
    front: bool,
) -> Vec<u8> {
    let inked = |p: &Page, x: i64, y: i64| -> bool {
        if x < 0 || y < 0 || x >= p.w as i64 || y >= p.h as i64 {
            return false;
        }
        let i = (y as usize * p.w + x as usize) * 3;
        0.299 * f32::from(p.rgb[i]) + 0.587 * f32::from(p.rgb[i + 1]) + 0.114 * f32::from(p.rgb[i + 2]) < 160.0
    };
    let mut rgb = vec![255_u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let label = if own.is_some_and(|p| inked(p, x as i64, y as i64)) {
                0
            } else if other.is_some_and(|p| {
                let sy = if front { y as i64 - oy } else { y as i64 + oy };
                inked(p, w as i64 - 1 - x as i64 - ox, sy)
            }) {
                128
            } else {
                continue;
            };
            rgb[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[label; 3]);
        }
    }
    crate::output::rgb_png(w, h, &rgb)
}

/// Paper tint, fibre texture, sensor noise and JPEG coding on `image`;
/// returns the file and the truth record.
fn finish(image: &Image, page: Option<&Arc<Page>>, seed: u64) -> (Vec<u8>, Vec<String>, Vec<[i64; 4]>) {
    let (truth, boxes) = match page {
        Some(p) => (p.truth.clone(), p.boxes.clone()),
        None => (Vec::new(), Vec::new()),
    };
    let staged = Page {
        id: page.map_or_else(|| "blank".to_owned(), |p| p.id.clone()),
        w: image.w,
        h: image.h,
        rgb: image.to_rgb8(),
        truth: truth.clone(),
        boxes: boxes.clone(),
    };
    let specs = [
        plan_stage(Kind::Tint, Severity::Mild, seed ^ 1),
        plan_stage(Kind::FibreTexture, Severity::Typical, seed ^ 2),
        plan_stage(Kind::SensorNoise, Severity::Mild, seed ^ 3),
        plan_stage(Kind::JpegQuality, Severity::Mild, seed ^ 4),
    ];
    let r = render(&staged, &BTreeMap::new(), &specs, "dark");
    let enc = encode(&r.image, &r.out);
    let boxes = boxes.iter().map(|b| [b.x0, b.y0, b.x1, b.y1]).collect();
    (enc.bytes, truth, boxes)
}

/// Render every sheet of [`SHEETS`] at every strength into `out`. Returns
/// the number of sheets written.
///
/// # Errors
/// A page that is missing from `pages`, or a file that cannot be written.
pub fn generate(pages: &BTreeMap<String, Arc<Page>>, out: &Path, seed: u64) -> Result<usize, String> {
    fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let get = |id: &str| pages.get(id).cloned().ok_or_else(|| format!("clean page {id} is missing"));
    let mut list = String::new();
    let mut n = 0;
    for (i, &(case, front_id, back)) in SHEETS.iter().enumerate() {
        let front_page = get(front_id)?;
        for (j, &strength) in STRENGTHS.iter().enumerate() {
            let sheet_seed = seed ^ ((i as u64) << 20) ^ ((j as u64) << 8);
            let mut rng = Rng::new(sheet_seed);
            let offset = (rng.range(-25.0, 25.0).round() as i64, rng.range(-25.0, 25.0).round() as i64);
            let blur = rng.range(1.0, 2.0) as f32;
            let front = printed(&front_page, false);
            let (back, faded) = match back {
                Back::Printed(id) => (printed(&get(id)?, false), false),
                Back::Faded(id) => (printed(&get(id)?, true), true),
                Back::Blank => (Side { image: Image::new(front_page.w, front_page.h, [255.0; 3]), page: None }, false),
            };
            let s = strength as f32;
            let sides = [
                ("front", bleed(&front.image, &back.image, offset, true, blur, s), &front.page, &back.page, false),
                ("back", bleed(&back.image, &front.image, offset, false, blur, s), &back.page, &front.page, faded),
            ];
            let name = format!("{case}_s{:02}", (strength * 100.0).round() as u32);
            let mut files = Vec::new();
            for (k, (face, image, page, partner, faded)) in sides.iter().enumerate() {
                let (bytes, truth, boxes) = finish(image, page.as_ref(), sheet_seed ^ ((k as u64 + 1) << 40));
                let file = format!("{name}__{face}.jpg");
                fs::write(out.join(&file), bytes).map_err(|e| format!("{file}: {e}"))?;
                let labels = ink_labels(page.as_ref(), partner.as_ref(), image.w, image.h, offset, k == 0);
                let ink = format!("{file}.ink.png");
                fs::write(out.join(&ink), labels).map_err(|e| format!("{ink}: {e}"))?;
                let record = json!({
                    "page": page.as_ref().map(|p| p.id.clone()),
                    "partner": partner.as_ref().map(|p| p.id.clone()),
                    "strength": strength,
                    "offset_px": [offset.0, offset.1],
                    "blur_px": blur,
                    "faded": faded,
                    "truth": truth,
                    "line_boxes": boxes,
                });
                let meta = format!("{file}.truth.json");
                fs::write(out.join(&meta), serde_json::to_string_pretty(&record).unwrap_or_default())
                    .map_err(|e| format!("{meta}: {e}"))?;
                files.push(file);
            }
            list.push_str(&format!("{} {}\n", files[0], files[1]));
            n += 1;
        }
    }
    fs::write(out.join("pairs.txt"), list).map_err(|e| format!("pairs.txt: {e}"))?;
    Ok(n)
}
