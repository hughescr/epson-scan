//! Duplex sheets with bleed-through: both sides of one sheet, each showing
//! the other side's print faint and mirrored, for measuring `scand`'s
//! bleed-through rule (`synth duplex`).
//!
//! A sheet is two clean pages (or one page and blank paper, or one page and
//! blank paper with one faint mark of its own: a stamped word, or a few
//! curved pen strokes that are no text). Each side is the page's own pixels
//! (optionally faded to light grey print), times the other side's print seen
//! from behind: the other page mirrored left to right, shifted by the
//! sheet's registration offset, blurred by the paper and darkened by
//! `strength` (as the `show_through` stage does, but with the sheet's real
//! other side, the same offset seen from both faces, and the faded ink where
//! the other side is faded). Then paper tint, fibre texture, sensor noise
//! and JPEG coding, each a seeded `synth` stage. Nothing moves the page, so
//! the truth line boxes are the clean page's.
//!
//! Output, per sheet `<case>`: `<case>__front.jpg` and `<case>__back.jpg`,
//! each with `<image>.truth.json` (`{"page", "partner", "strength",
//! "offset_px", "blur_px", "faded", "marks", "truth", "line_boxes"}`; a blank
//! side has no truth lines; `marks` is `{"kind", "word", "contrast", "box",
//! "place", "over_print", "bare"}` for the mark of a marked blank back, else
//! null: `kind` `stamp` or `strokes`, `word` the stamped word (null for
//! strokes), `place` where it was asked to lie (`anywhere`, `over-print` or
//! `bare`), `over_print` the share of its ink pixels within 3 px of the
//! other side's print seen from behind, `bare` whether none of them is
//! within 12 px of it) and `<image>.ink.png` (where the image's ink comes
//! from: 0 its own print or mark, 128 only the other side's print or mark,
//! 255 neither), and one `pairs.txt` listing `front back` per sheet.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde_json::json;

use crate::apply::render;
use crate::draw::{Blend, polyline, wander};
use crate::image::Image;
use crate::output::encode;
use crate::page::Page;
use crate::params::plan_stage;
use crate::rng::Rng;
use crate::stage::{Kind, Severity};
use crate::stages::marks::{Mask, stamp_mask};

/// What a sheet's back is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Back {
    /// Another printed page.
    Printed(&'static str),
    /// Blank paper.
    Blank,
    /// Another page, its print faded to light grey.
    Faded(&'static str),
    /// Blank paper with one stamped word of its own (a framed word in block
    /// capitals, about 4 mm high), this many grey levels below the paper
    /// where its ink is full, anywhere well inside the page: faint own marks
    /// that a blank check must not take for show-through.
    Marked(u8),
    /// Blank paper with one mark of its own of this kind, this many grey
    /// levels below the paper where its ink is full, placed as asked against
    /// the other side's print seen from behind.
    Own(Mark, u8, Place),
}

/// A mark of a back's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mark {
    /// A framed stamped word, as [`Back::Marked`].
    Stamp,
    /// A few curved pen strokes, about 0.4 mm wide and 2 to 3 cm long: no
    /// text (a scribble, a tick, part of a signature).
    Strokes,
}

/// Where a mark of a back's own lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// Over the other side's print seen from behind: at least
    /// [`OVER_PRINT`] of its ink within 3 px of that print.
    OverPrint,
    /// On bare paper: none of its ink within 12 px of that print.
    Bare,
}

/// The sheets: `(case, front, back)`. Every case is made at each strength of
/// [`STRENGTHS`]. New cases go at the end: a sheet's seed is its place in
/// the list, so the earlier sheets stay as they were.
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
    ("letter_marks08", "page_letter", Back::Marked(8)),
    ("letter_marks15", "page_letter", Back::Marked(15)),
    ("letter_marks25", "page_letter", Back::Marked(25)),
    ("letter_marks40", "page_letter", Back::Marked(40)),
    ("5071c_marks08", "rd_5071c", Back::Marked(8)),
    ("5071c_marks15", "rd_5071c", Back::Marked(15)),
    ("5071c_marks25", "rd_5071c", Back::Marked(25)),
    ("5071c_marks40", "rd_5071c", Back::Marked(40)),
    ("dense_marks08", "page_dense", Back::Marked(8)),
    ("dense_marks15", "page_dense", Back::Marked(15)),
    ("dense_marks25", "page_dense", Back::Marked(25)),
    ("dense_marks40", "page_dense", Back::Marked(40)),
    ("bank_marks08", "rd_bank_p1", Back::Marked(8)),
    ("bank_marks15", "rd_bank_p1", Back::Marked(15)),
    ("bank_marks25", "rd_bank_p1", Back::Marked(25)),
    ("bank_marks40", "rd_bank_p1", Back::Marked(40)),
    ("invoice_marks08", "rd_invoice", Back::Marked(8)),
    ("invoice_marks15", "rd_invoice", Back::Marked(15)),
    ("invoice_marks25", "rd_invoice", Back::Marked(25)),
    ("invoice_marks40", "rd_invoice", Back::Marked(40)),
    ("letter_stampover08", "page_letter", Back::Own(Mark::Stamp, 8, Place::OverPrint)),
    ("letter_stampover15", "page_letter", Back::Own(Mark::Stamp, 15, Place::OverPrint)),
    ("letter_stampover25", "page_letter", Back::Own(Mark::Stamp, 25, Place::OverPrint)),
    ("letter_stampover40", "page_letter", Back::Own(Mark::Stamp, 40, Place::OverPrint)),
    ("dense_stampover08", "page_dense", Back::Own(Mark::Stamp, 8, Place::OverPrint)),
    ("dense_stampover15", "page_dense", Back::Own(Mark::Stamp, 15, Place::OverPrint)),
    ("dense_stampover25", "page_dense", Back::Own(Mark::Stamp, 25, Place::OverPrint)),
    ("dense_stampover40", "page_dense", Back::Own(Mark::Stamp, 40, Place::OverPrint)),
    ("letter_stampbare08", "page_letter", Back::Own(Mark::Stamp, 8, Place::Bare)),
    ("letter_stampbare15", "page_letter", Back::Own(Mark::Stamp, 15, Place::Bare)),
    ("letter_stampbare25", "page_letter", Back::Own(Mark::Stamp, 25, Place::Bare)),
    ("letter_stampbare40", "page_letter", Back::Own(Mark::Stamp, 40, Place::Bare)),
    ("bank_stampbare08", "rd_bank_p1", Back::Own(Mark::Stamp, 8, Place::Bare)),
    ("bank_stampbare15", "rd_bank_p1", Back::Own(Mark::Stamp, 15, Place::Bare)),
    ("bank_stampbare25", "rd_bank_p1", Back::Own(Mark::Stamp, 25, Place::Bare)),
    ("bank_stampbare40", "rd_bank_p1", Back::Own(Mark::Stamp, 40, Place::Bare)),
    ("invoice_stampbare08", "rd_invoice", Back::Own(Mark::Stamp, 8, Place::Bare)),
    ("invoice_stampbare15", "rd_invoice", Back::Own(Mark::Stamp, 15, Place::Bare)),
    ("invoice_stampbare25", "rd_invoice", Back::Own(Mark::Stamp, 25, Place::Bare)),
    ("invoice_stampbare40", "rd_invoice", Back::Own(Mark::Stamp, 40, Place::Bare)),
    ("letter_strokesover15", "page_letter", Back::Own(Mark::Strokes, 15, Place::OverPrint)),
    ("letter_strokesover25", "page_letter", Back::Own(Mark::Strokes, 25, Place::OverPrint)),
    ("letter_strokesover40", "page_letter", Back::Own(Mark::Strokes, 40, Place::OverPrint)),
    ("dense_strokesover15", "page_dense", Back::Own(Mark::Strokes, 15, Place::OverPrint)),
    ("dense_strokesover25", "page_dense", Back::Own(Mark::Strokes, 25, Place::OverPrint)),
    ("dense_strokesover40", "page_dense", Back::Own(Mark::Strokes, 40, Place::OverPrint)),
    ("5071c_strokesover15", "rd_5071c", Back::Own(Mark::Strokes, 15, Place::OverPrint)),
    ("5071c_strokesover25", "rd_5071c", Back::Own(Mark::Strokes, 25, Place::OverPrint)),
    ("5071c_strokesover40", "rd_5071c", Back::Own(Mark::Strokes, 40, Place::OverPrint)),
    ("letter_strokesbare15", "page_letter", Back::Own(Mark::Strokes, 15, Place::Bare)),
    ("letter_strokesbare25", "page_letter", Back::Own(Mark::Strokes, 25, Place::Bare)),
    ("letter_strokesbare40", "page_letter", Back::Own(Mark::Strokes, 40, Place::Bare)),
    ("bank_strokesbare15", "rd_bank_p1", Back::Own(Mark::Strokes, 15, Place::Bare)),
    ("bank_strokesbare25", "rd_bank_p1", Back::Own(Mark::Strokes, 25, Place::Bare)),
    ("bank_strokesbare40", "rd_bank_p1", Back::Own(Mark::Strokes, 40, Place::Bare)),
    ("invoice_strokesbare15", "rd_invoice", Back::Own(Mark::Strokes, 15, Place::Bare)),
    ("invoice_strokesbare25", "rd_invoice", Back::Own(Mark::Strokes, 25, Place::Bare)),
    ("invoice_strokesbare40", "rd_invoice", Back::Own(Mark::Strokes, 40, Place::Bare)),
];

/// The least share of a mark's ink pixels within 3 px of the other side's
/// print for [`Place::OverPrint`].
pub const OVER_PRINT: f64 = 0.4;

/// How many places are tried for a placed mark before the best one is
/// taken.
const PLACE_TRIES: usize = 2000;

/// The words a marked back may carry.
const STAMP_WORDS: [&str; 4] = ["PAID", "COPY", "FILED", "RECEIVED"];

/// The stamp's size: pixels per font dot (7 dots high, so 49 pixels, about
/// 4 mm at 300 dpi).
const STAMP_DOT: usize = 7;

/// The bleed-through strengths: how much of the other side's ink darkens
/// the paper (the `show_through` stage's typical to harsh range and beyond).
pub const STRENGTHS: [f64; 3] = [0.10, 0.18, 0.28];

/// The contrast left to faded print (light grey, about 180 on white paper).
const FADED: f64 = 0.3;

/// The mark of a marked back, as laid on.
struct Marked {
    kind: Mark,
    /// The stamped word; `None` for strokes.
    word: Option<&'static str>,
    contrast: u8,
    bounds: [i64; 4],
    /// Its ink pixels (at least half full).
    own: Vec<(usize, usize)>,
    /// Where it was asked to lie; `None` anywhere.
    place: Option<Place>,
    /// The share of its ink within 3 px of the other side's print, and
    /// whether none is within 12 px.
    over_print: f64,
    bare: bool,
}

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

/// A stamped word of its own on blank paper `image`: a framed word of
/// [`STAMP_WORDS`] laid on at a random place well inside the page, `contrast`
/// grey levels below the paper where its ink is full. Returns the word, its
/// box (`x0, y0, x1, y1`) and the pixels whose ink is at least half full
/// (the side's own ink, for the labels).
fn stamp(image: &mut Image, contrast: u8, rng: &mut Rng) -> (&'static str, [i64; 4], Vec<(usize, usize)>) {
    let word = *rng.pick(&STAMP_WORDS);
    let mask = stamp_mask(word, STAMP_DOT);
    let x0 = rng.range(0.15 * image.w as f64, 0.85 * image.w as f64 - mask.w as f64) as usize;
    let y0 = rng.range(0.15 * image.h as f64, 0.85 * image.h as f64 - mask.h as f64) as usize;
    let (bounds, own) = lay(image, &mask, (x0, y0), contrast);
    (word, bounds, own)
}

/// `mask` laid on `image` with its corner at `(x0, y0)`, `contrast` grey
/// levels below the paper where its ink is full. Returns its box and the
/// pixels whose ink is at least half full.
fn lay(image: &mut Image, mask: &Mask, (x0, y0): (usize, usize), contrast: u8) -> ([i64; 4], Vec<(usize, usize)>) {
    let ink = 255.0 - f32::from(contrast);
    let mut own = Vec::new();
    for y in 0..mask.h {
        for x in 0..mask.w {
            let a = mask.a[y * mask.w + x];
            if a > 0.0 {
                image.multiply(x0 + x, y0 + y, [ink; 3], a);
            }
            if a >= 0.5 {
                own.push((x0 + x, y0 + y));
            }
        }
    }
    ([x0 as i64, y0 as i64, (x0 + mask.w) as i64, (y0 + mask.h) as i64], own)
}

/// A few curved pen strokes (3 or 4, about 5 px wide, 160 to 300 px long)
/// as an alpha mask: no text.
fn strokes_mask(rng: &mut Rng) -> Mask {
    const W: usize = 420;
    const H: usize = 260;
    let mut canvas = Image::new(W, H, [255.0; 3]);
    let n = 3 + rng.below(2);
    for _ in 0..n {
        let start = (rng.range(120.0, 300.0) as f32, rng.range(80.0, 180.0) as f32);
        let heading = rng.range(0.0, 2.0 * std::f64::consts::PI) as f32;
        let length = rng.range(160.0, 300.0) as f32;
        let path = wander(rng, start, length, heading, 0.7);
        let width = rng.range(4.5, 6.0) as f32;
        polyline(&mut canvas, &path, |_| width, [0.0; 3], 1.0, Blend::Over);
    }
    let a = canvas.px.chunks_exact(3).map(|p| (1.0 - p[0] / 255.0).clamp(0.0, 1.0)).collect();
    Mask { w: W, h: H, a }
}

/// Per pixel of a `w` x `h` side, whether the other side's clean page `other`
/// has ink (luma under 160) behind it, seen from behind as [`bleed`] places
/// it (`front` as there).
fn ink_behind(other: &Page, w: usize, h: usize, (ox, oy): (i64, i64), front: bool) -> Vec<bool> {
    let mut out = vec![false; w * h];
    for y in 0..h {
        let sy = if front { y as i64 - oy } else { y as i64 + oy };
        if sy < 0 || sy >= other.h as i64 {
            continue;
        }
        for x in 0..w {
            let sx = w as i64 - 1 - x as i64 - ox;
            if sx < 0 || sx >= other.w as i64 {
                continue;
            }
            let i = (sy as usize * other.w + sx as usize) * 3;
            let l = 0.299 * f32::from(other.rgb[i]) + 0.587 * f32::from(other.rgb[i + 1]) + 0.114 * f32::from(other.rgb[i + 2]);
            out[y * w + x] = l < 160.0;
        }
    }
    out
}

/// The summed-area table of `map` (`w` x `h`), `(w + 1) x (h + 1)`.
fn summed(map: &[bool], w: usize, h: usize) -> Vec<u32> {
    let mut s = vec![0_u32; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row = 0;
        for x in 0..w {
            row += u32::from(map[y * w + x]);
            s[(y + 1) * (w + 1) + x + 1] = s[y * (w + 1) + x + 1] + row;
        }
    }
    s
}

/// Whether any pixel of `table` (a summed-area table of a `w` x `h` map) is
/// set within `r` px of `(x, y)`.
fn near(table: &[u32], w: usize, h: usize, (x, y): (usize, usize), r: usize) -> bool {
    let (x0, y0, x1, y1) = (x.saturating_sub(r), y.saturating_sub(r), (x + r + 1).min(w), (y + r + 1).min(h));
    let at = |x: usize, y: usize| table[y * (w + 1) + x];
    at(x1, y1) + at(x0, y0) > at(x0, y1) + at(x1, y0)
}

/// Of `mask`'s ink pixels (at least half full) with its corner at `(x0, y0)`
/// on a side whose other side's print behind it is `table` (summed): the
/// share within 3 px of that print, and whether none is within 12 px.
fn against_print(mask: &Mask, (x0, y0): (usize, usize), table: &[u32], w: usize, h: usize) -> (f64, bool) {
    let (mut ink, mut over, mut close) = (0_usize, 0_usize, 0_usize);
    for y in 0..mask.h {
        for x in 0..mask.w {
            if mask.a[y * mask.w + x] < 0.5 {
                continue;
            }
            let p = (x0 + x, y0 + y);
            ink += 1;
            over += usize::from(near(table, w, h, p, 3));
            close += usize::from(near(table, w, h, p, 12));
        }
    }
    (if ink == 0 { 0.0 } else { over as f64 / ink as f64 }, close == 0)
}

/// A corner for `mask` on a `w` x `h` side that lies as `place` asks against
/// the other side's print behind it (`table`, summed): the first of
/// [`PLACE_TRIES`] random corners that does, else the one that comes
/// nearest.
fn place_mask(mask: &Mask, place: Place, table: &[u32], w: usize, h: usize, rng: &mut Rng) -> (usize, usize) {
    let mut best: Option<(f64, (usize, usize))> = None;
    for _ in 0..PLACE_TRIES {
        let x0 = rng.range(0.05 * w as f64, 0.95 * w as f64 - mask.w as f64) as usize;
        let y0 = rng.range(0.05 * h as f64, 0.95 * h as f64 - mask.h as f64) as usize;
        let (share, bare) = against_print(mask, (x0, y0), table, w, h);
        let (score, ok) = match place {
            Place::OverPrint => (share, share >= OVER_PRINT),
            Place::Bare => (-share, bare),
        };
        if ok {
            return (x0, y0);
        }
        if best.is_none_or(|(b, _)| score > b) {
            best = Some((score, (x0, y0)));
        }
    }
    best.map_or((w / 4, h / 4), |(_, at)| at)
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
/// [`bleed`] places it), 255 elsewhere; 0 on `marks` (a mark of the side's
/// own); and 128 on `ghosts` (the other side's own mark seen from behind)
/// where the side has no ink of its own.
#[allow(clippy::too_many_arguments)]
fn ink_labels(
    own: Option<&Arc<Page>>,
    other: Option<&Arc<Page>>,
    marks: &[(usize, usize)],
    ghosts: &[(usize, usize)],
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
    for &(x, y) in ghosts.iter().filter(|&&(x, y)| x < w && y < h) {
        let i = (y * w + x) * 3;
        if rgb[i] == 255 {
            rgb[i..i + 3].copy_from_slice(&[128; 3]);
        }
    }
    for &(x, y) in marks.iter().filter(|&&(x, y)| x < w && y < h) {
        rgb[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[0; 3]);
    }
    crate::output::rgb_png(w, h, &rgb)
}

/// The back's mark pixels `marks` as the front sees them from behind (front
/// pixel `(x, y)` lies over back pixel `(w - 1 - x - ox, y - oy)`).
fn seen_from_front(marks: &[(usize, usize)], w: usize, h: usize, (ox, oy): (i64, i64)) -> Vec<(usize, usize)> {
    marks
        .iter()
        .filter_map(|&(bx, by)| {
            let (x, y) = (w as i64 - 1 - bx as i64 - ox, by as i64 + oy);
            (x >= 0 && y >= 0 && x < w as i64 && y < h as i64).then_some((x as usize, y as usize))
        })
        .collect()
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
            let blank = || Side { image: Image::new(front_page.w, front_page.h, [255.0; 3]), page: None };
            let mut marks: Option<Marked> = None;
            let (w, h) = (front_page.w, front_page.h);
            let behind = || summed(&ink_behind(&front_page, w, h, offset, false), w, h);
            // Its own stream: the sheet's offset and blur stay those of its
            // seed.
            let mut marks_rng = Rng::new(sheet_seed ^ 0x6d61_726b);
            let (back, faded) = match back {
                Back::Printed(id) => (printed(&get(id)?, false), false),
                Back::Faded(id) => (printed(&get(id)?, true), true),
                Back::Blank => (blank(), false),
                Back::Marked(contrast) => {
                    let mut side = blank();
                    let (word, bounds, own) = stamp(&mut side.image, contrast, &mut marks_rng);
                    let mask = stamp_mask(word, STAMP_DOT);
                    let (over_print, bare) = against_print(&mask, (bounds[0] as usize, bounds[1] as usize), &behind(), w, h);
                    marks = Some(Marked {
                        kind: Mark::Stamp,
                        word: Some(word),
                        contrast,
                        bounds,
                        own,
                        place: None,
                        over_print,
                        bare,
                    });
                    (side, false)
                }
                Back::Own(kind, contrast, place) => {
                    let mut side = blank();
                    let (word, mask) = match kind {
                        Mark::Stamp => {
                            let word = *marks_rng.pick(&STAMP_WORDS);
                            (Some(word), stamp_mask(word, STAMP_DOT))
                        }
                        Mark::Strokes => (None, strokes_mask(&mut marks_rng)),
                    };
                    let table = behind();
                    let at = place_mask(&mask, place, &table, w, h, &mut marks_rng);
                    let (over_print, bare) = against_print(&mask, at, &table, w, h);
                    let (bounds, own) = lay(&mut side.image, &mask, at, contrast);
                    marks = Some(Marked { kind, word, contrast, bounds, own, place: Some(place), over_print, bare });
                    (side, false)
                }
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
                // The mark is the back's own; the front sees it from behind.
                let own_marks = marks.as_ref().filter(|_| k == 1);
                let ghosts = match (&marks, k) {
                    (Some(m), 0) => seen_from_front(&m.own, image.w, image.h, offset),
                    _ => Vec::new(),
                };
                let labels = ink_labels(
                    page.as_ref(),
                    partner.as_ref(),
                    own_marks.map_or(&[][..], |m| &m.own[..]),
                    &ghosts,
                    image.w,
                    image.h,
                    offset,
                    k == 0,
                );
                let ink = format!("{file}.ink.png");
                fs::write(out.join(&ink), labels).map_err(|e| format!("{ink}: {e}"))?;
                let record = json!({
                    "page": page.as_ref().map(|p| p.id.clone()),
                    "partner": partner.as_ref().map(|p| p.id.clone()),
                    "strength": strength,
                    "offset_px": [offset.0, offset.1],
                    "blur_px": blur,
                    "faded": faded,
                    "marks": own_marks.map(|m| json!({
                        "kind": match m.kind { Mark::Stamp => "stamp", Mark::Strokes => "strokes" },
                        "word": m.word,
                        "contrast": m.contrast,
                        "box": m.bounds,
                        "place": match m.place {
                            None => "anywhere",
                            Some(Place::OverPrint) => "over-print",
                            Some(Place::Bare) => "bare",
                        },
                        "over_print": (m.over_print * 1000.0).round() / 1000.0,
                        "bare": m.bare,
                    })),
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
