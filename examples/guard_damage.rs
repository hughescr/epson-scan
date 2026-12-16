//! Damage a layered page on purpose and see which checks of the fidelity
//! guard catch it.
//!
//! ```text
//! guard_damage PAGE.jpg [PAGE.jpg ...]
//! ```
//!
//! Each page (a synthetic page of `tools/synth`'s or `ImageMagick`'s making;
//! the `digits` page of the measurement set has every feature below) is
//! read by Vision, stored layered, and then damaged in each of these ways,
//! where the page has the feature: a digit's counter filled; an "8" thinned
//! to a "3"; an amount's decimal point removed, its comma's tail removed
//! (a full stop left), a minus sign removed; one word deleted from the
//! stencils; one word shifted by 4
//! pixels; the red marks drawn black; a line of yellow text removed; a
//! faded receipt and a reverse-video heading blurred as a 100 dpi background
//! would draw them; on the ruled-table pages (`rules_*`) the coloured rules
//! and the mid-grey rule drawn in the text's black ink (as they would look if
//! ruled lines did not keep their own colour); every stencil inverted; the
//! background shifted by 4 pixels. For each, one tab-separated row: the
//! page, the case, the pixel guard's failing measures, and the reading
//! check's counts (Vision's words on the damaged drawing against its words
//! on the scan), and which caught it; then the words read the same only
//! near their place, the digit strings missing and extra, Vision's reading
//! of the page recompressed, and whether the encoder would keep the
//! damaged layered page on an inconclusive reading check (it passes the
//! guard, fails the reading check, and the recompressed page, passing the
//! guard, fails it too and reads no word better: such a case is said to slip
//! through), and what the encoder would store: `layered`, `recompressed`
//! (the reading check chooses between the two and never sends a page to
//! the scan) or `scan` (the recompressed page fails the guard or is not
//! read); a damaged case stored `layered` slips through. The first row of
//! each page is the undamaged drawing. `FRINGE`
//! overrides the guard's colour scale. Counts only: no word of a page is
//! printed or written.

// A measurement tool: its casts are of pixel counts and coordinates, far
// inside the target types; its loops walk pixels by coordinates.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use scand::imageio::RgbaImage;
use scand::pageimage::guard::Cover;
use scand::pageimage::guard::{self, Drawing, Settings};
use scand::pageimage::{self, Layers, PagePixels, Params, Stored, raster::Bitmap, verify};
use scand::pdf::{Line, Word};
use scand::vision;

fn lines_of(page: &vision::Page) -> Vec<Line> {
    page.lines
        .iter()
        .filter_map(|l| {
            Line::from_boxes(
                l.words
                    .iter()
                    .map(|w| {
                        Word::new(
                            w.text.clone(),
                            w.bounds.x,
                            w.bounds.y,
                            w.bounds.width,
                            w.bounds.height,
                        )
                    })
                    .collect(),
            )
        })
        .collect()
}

fn read(files: &[Vec<u8>]) -> Vec<Option<Vec<verify::Word>>> {
    verify::read_by_vision(files, None)
}

fn png(rgbx: &[u8], w: usize, h: usize) -> Vec<u8> {
    RgbaImage::new(w as u32, h as u32, rgbx.to_vec())
        .unwrap()
        .into_png_scaled(w as u32, h as u32)
        .unwrap()
}

fn lum(p: &[u8]) -> f32 {
    0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2])
}

/// The rectangle of a word box, grown a little, within the page.
fn rect_of(w: &Word, grow: f64, width: usize, height: usize) -> (usize, usize, usize, usize) {
    let c = |v: f64, m: usize| (v.max(0.0) as usize).min(m);
    (
        c(w.x - grow, width),
        c(w.y - grow, height),
        c(w.x + w.width + grow, width),
        c(w.y + w.height + grow, height),
    )
}

/// The paper's colour in a rectangle: its lightest tenth's mean.
fn paper_in(rgbx: &[u8], width: usize, r: (usize, usize, usize, usize)) -> [u8; 3] {
    let mut px: Vec<[u8; 3]> = Vec::new();
    for y in r.1..r.3 {
        for x in r.0..r.2 {
            let i = 4 * (y * width + x);
            px.push([rgbx[i], rgbx[i + 1], rgbx[i + 2]]);
        }
    }
    px.sort_by(|a, b| lum(b).total_cmp(&lum(a)));
    let n = (px.len() / 10).max(1);
    let mut s = [0_u32; 3];
    for p in &px[..n] {
        for c in 0..3 {
            s[c] += u32::from(p[c]);
        }
    }
    s.map(|v| (v / n as u32) as u8)
}

/// Fill the largest hole (light pixels enclosed by ink) inside `r` with ink.
fn fill_counter(rgbx: &mut [u8], width: usize, r: (usize, usize, usize, usize)) -> bool {
    let (rw, rh) = (r.2 - r.0, r.3 - r.1);
    let at = |x: usize, y: usize| 4 * ((r.1 + y) * width + r.0 + x);
    let ink: Vec<bool> = (0..rw * rh)
        .map(|i| lum(&rgbx[at(i % rw, i / rw)..]) < 140.0)
        .collect();
    // Label the light pixels; those touching the border are outside.
    let mut label = vec![usize::MAX; rw * rh];
    let mut sizes = Vec::new();
    let mut outside = Vec::new();
    for start in 0..rw * rh {
        if ink[start] || label[start] != usize::MAX {
            continue;
        }
        let id = sizes.len();
        let (mut size, mut border) = (0, false);
        let mut stack = vec![start];
        label[start] = id;
        while let Some(i) = stack.pop() {
            size += 1;
            let (x, y) = (i % rw, i / rw);
            border |= x == 0 || y == 0 || x + 1 == rw || y + 1 == rh;
            let mut push = |j: usize| {
                if !ink[j] && label[j] == usize::MAX {
                    label[j] = id;
                    stack.push(j);
                }
            };
            if x > 0 {
                push(i - 1);
            }
            if x + 1 < rw {
                push(i + 1);
            }
            if y > 0 {
                push(i - rw);
            }
            if y + 1 < rh {
                push(i + rw);
            }
        }
        sizes.push(size);
        outside.push(border);
    }
    let Some(best) = (0..sizes.len())
        .filter(|&k| !outside[k] && sizes[k] >= 6)
        .max_by_key(|&k| sizes[k])
    else {
        return false;
    };
    for i in 0..rw * rh {
        if label[i] == best {
            let p = at(i % rw, i / rw);
            rgbx[p..p + 3].copy_from_slice(&[30, 30, 34]);
        }
    }
    true
}

/// Blur a rectangle as a 100 dpi background draws it: 3 x 3 cell means,
/// stretched back bilinearly.
fn blur_as_background(rgbx: &mut [u8], width: usize, r: (usize, usize, usize, usize)) {
    let (rw, rh) = (r.2 - r.0, r.3 - r.1);
    let (cw, ch) = (rw.div_ceil(3), rh.div_ceil(3));
    let mut cells = vec![[0.0_f32; 3]; cw * ch];
    let mut n = vec![0.0_f32; cw * ch];
    for y in 0..rh {
        for x in 0..rw {
            let p = 4 * ((r.1 + y) * width + r.0 + x);
            let c = (y / 3) * cw + x / 3;
            for k in 0..3 {
                cells[c][k] += f32::from(rgbx[p + k]);
            }
            n[c] += 1.0;
        }
    }
    for (c, k) in cells.iter_mut().zip(&n) {
        for v in c.iter_mut() {
            *v /= k;
        }
    }
    for y in 0..rh {
        for x in 0..rw {
            let u = ((x as f32 + 0.5) / 3.0 - 0.5).max(0.0);
            let v = ((y as f32 + 0.5) / 3.0 - 0.5).max(0.0);
            let (x0, y0) = ((u as usize).min(cw - 1), (v as usize).min(ch - 1));
            let (x1, y1) = ((x0 + 1).min(cw - 1), (y0 + 1).min(ch - 1));
            let (fx, fy) = (u - x0 as f32, v - y0 as f32);
            let p = 4 * ((r.1 + y) * width + r.0 + x);
            for k in 0..3 {
                let top = cells[y0 * cw + x0][k] * (1.0 - fx) + cells[y0 * cw + x1][k] * fx;
                let bottom = cells[y1 * cw + x0][k] * (1.0 - fx) + cells[y1 * cw + x1][k] * fx;
                rgbx[p + k] = (top * (1.0 - fy) + bottom * fy).round() as u8;
            }
        }
    }
}

/// An ink's mask as one value a page pixel, to damage: for a stencil its
/// bit, for a soft mask its value.
struct Plane {
    w: usize,
    values: Vec<u8>,
    /// The value of a pixel wholly in the ink.
    full: u8,
}

impl Plane {
    fn put(&mut self, x: usize, y: usize, v: u8) {
        self.values[y * self.w + x] = v;
    }
    fn invert(&mut self) {
        let full = self.full;
        for v in &mut self.values {
            *v = full - *v;
        }
    }
}

fn plane_of(cover: &Cover, w: usize, h: usize) -> Plane {
    match cover {
        Cover::Stencil(bits) => Plane {
            w,
            values: (0..w * h)
                .map(|i| u8::from(bits.get(i % w, i / w)))
                .collect(),
            full: 1,
        },
        Cover::Soft(c) => {
            let mut values = vec![0_u8; w * h];
            for y in 0..c.height {
                let at = (c.y + y) * w + c.x;
                values[at..at + c.width].copy_from_slice(&c.values[y * c.width..(y + 1) * c.width]);
            }
            Plane {
                w,
                values,
                full: c.max,
            }
        }
    }
}

fn cover_of(plane: &Plane, like: &Cover, w: usize, h: usize) -> Cover {
    match like {
        Cover::Stencil(_) => {
            let mut bits = Bitmap::new(w as u32, h as u32);
            for (i, &v) in plane.values.iter().enumerate() {
                if v != 0 {
                    bits.set(i % w, i / w);
                }
            }
            Cover::Stencil(bits)
        }
        // The damage over the whole page (an inverted mask covers it all).
        Cover::Soft(c) => {
            let mut c = c.clone();
            c.x = 0;
            c.y = 0;
            c.width = w;
            c.height = h;
            c.values.clone_from(&plane.values);
            Cover::Soft(c)
        }
    }
}

/// The layers with every ink's mask changed by `change`.
fn with_inks(layers: &Layers, change: &dyn Fn(&mut Plane)) -> Layers {
    let mut l = layers.clone();
    let (w, h) = (l.width as usize, l.height as usize);
    for ink in &mut l.inks {
        let cover = pageimage::decode_mask(&ink.mask, l.width, l.height).unwrap();
        let mut plane = plane_of(&cover, w, h);
        change(&mut plane);
        ink.mask = pageimage::encode_mask(&cover_of(&plane, &cover, w, h));
    }
    l
}

fn clear(b: &mut Plane, x: usize, y: usize) {
    b.put(x, y, 0);
}

/// The first word whose text satisfies `want`.
fn find<'a>(lines: &'a [Line], want: &dyn Fn(&str) -> bool) -> Option<&'a Word> {
    lines.iter().flat_map(|l| &l.words).find(|w| want(&w.text))
}

/// One dark glyph of a drawing: an 8-connected group of pixels darker
/// than 150, its extent and its runs `(y, x0, x1)`, in page pixels.
struct Glyph {
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    runs: Vec<(usize, usize, usize)>,
}

/// The dark glyphs of `drawn` inside `r`.
fn glyphs(drawn: &[u8], w: usize, r: (usize, usize, usize, usize)) -> Vec<Glyph> {
    let (rw, rh) = (r.2 - r.0, r.3 - r.1);
    let dark: Vec<u8> = (0..rw * rh)
        .map(|i| u8::from(lum(&drawn[4 * ((r.1 + i / rw) * w + r.0 + i % rw)..]) < 150.0))
        .collect();
    let (runs, labels, count) = pageimage::ink::groups(&dark, rw, rh);
    let mut out: Vec<Glyph> = (0..count)
        .map(|_| Glyph {
            x0: usize::MAX,
            x1: 0,
            y0: usize::MAX,
            y1: 0,
            runs: Vec::new(),
        })
        .collect();
    for (run, &l) in runs.iter().zip(&labels) {
        let g = &mut out[l as usize];
        let (y, x0, x1) = (
            r.1 + run.y as usize,
            r.0 + run.x0 as usize,
            r.0 + run.x1 as usize,
        );
        g.x0 = g.x0.min(x0);
        g.x1 = g.x1.max(x1);
        g.y0 = g.y0.min(y);
        g.y1 = g.y1.max(y + 1);
        g.runs.push((y, x0, x1));
    }
    out
}

/// A punctuation mark of a digit word painted out of the drawing, in part
/// or whole: the first word with a character `which` takes (its index in
/// the word), and of the glyphs of its box that `shape` takes (the glyph,
/// the word box's height), the one nearest to where the character's place
/// in the word puts it; `keep` keeps the rows of it from its top for that
/// many pixels (`None`: none of it). `None` when no word or glyph fits.
fn punctuation_out(
    drawn: &[u8],
    lines: &[Line],
    (w, h): (usize, usize),
    which: &dyn Fn(&[char]) -> Option<usize>,
    shape: &dyn Fn(&Glyph, f64) -> bool,
    keep: &dyn Fn(&Glyph) -> usize,
) -> Option<Vec<u8>> {
    let word = find(lines, &|t| {
        let chars: Vec<char> = t.chars().collect();
        which(&chars).is_some()
    })?;
    let chars: Vec<char> = word.text.chars().collect();
    let k = which(&chars)?;
    let centre = word.x + word.width / chars.len() as f64 * (k as f64 + 0.5);
    let r = rect_of(word, 1.0, w, h);
    let found = glyphs(drawn, w, r);
    let g = found
        .iter()
        .filter(|g| shape(g, word.height))
        .min_by(|a, b| {
            let c = |g: &Glyph| ((g.x0 + g.x1) as f64 / 2.0 - centre).abs();
            c(a).total_cmp(&c(b))
        })?;
    let from = g.y0 + keep(g);
    let paper = paper_in(drawn, w, r);
    let mut d = drawn.to_vec();
    for &(y, x0, x1) in g.runs.iter().filter(|run| run.0 >= from) {
        for x in x0..x1 {
            d[4 * (y * w + x)..4 * (y * w + x) + 3].copy_from_slice(&paper);
        }
    }
    Some(d)
}

/// The index of the first `mark` with a digit on each side.
fn between_digits(chars: &[char], mark: char) -> Option<usize> {
    (1..chars.len().saturating_sub(1)).find(|&k| {
        chars[k] == mark && chars[k - 1].is_ascii_digit() && chars[k + 1].is_ascii_digit()
    })
}

#[allow(clippy::too_many_lines)]
fn main() -> ExitCode {
    let paths: Vec<String> = env::args().skip(1).collect();
    if paths.is_empty() {
        eprintln!("usage: guard_damage PAGE.jpg [PAGE.jpg ...]");
        return ExitCode::from(2);
    }
    let mut params = Params::for_dpi(300.0);
    if let Some(fringe) = env::var("FRINGE").ok().and_then(|v| v.parse().ok()) {
        params.guard_fringe = fringe;
    }
    let settings = Settings::of(&params);
    let scans: Vec<Vec<u8>> = paths.iter().map(|p| fs::read(p).unwrap()).collect();
    let read_scans: Vec<vision::Page> =
        vision::recognize_pages(&scans, &vision::Options::default(), 2)
            .into_iter()
            .map(Result::unwrap)
            .collect();
    let vision_pages: Vec<Vec<Line>> = read_scans.iter().map(lines_of).collect();
    println!(
        "page\tcase\tpixel_guard_fails\treading_missed\treading_digits_changed+unread\tcaught_by\tworst_ssim\tworst_share\tworst_mark_colour\tbox_clusters\tnearby\tdigit_strings_missing+extra\trecompressed_reading\tinconclusive\tstored"
    );
    for (n, path) in paths.iter().enumerate() {
        let name = Path::new(path)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let scan = PagePixels::decode(&scans[n]).unwrap();
        let (w, h) = (scan.width, scan.height);
        let lines = &vision_pages[n];
        let boxes = pageimage::text_boxes(lines);
        let expected = verify::expected_as_read(&read_scans[n]);
        let (layers, _) = pageimage::layered(&scan, &boxes, 300.0, &params).unwrap();
        let render = |l: &Layers| pageimage::render(&Stored::Layered(l.clone()), &scan).unwrap();
        let drawn = render(&layers);
        let mut cases: Vec<(&str, Vec<u8>)> = vec![("undamaged", drawn.clone())];

        // A digit's counter filled.
        if let Some(word) = find(lines, &|t| t.chars().any(|c| "0689".contains(c))) {
            let mut d = drawn.clone();
            if fill_counter(&mut d, w, rect_of(word, 2.0, w, h)) {
                cases.push(("counter filled", d));
            }
        }
        // An 8 thinned to a 3: the left part of the 8's strokes painted out.
        // The 8 is the glyph (a connected group of dark pixels of the
        // drawing in the word's box) nearest to where its place in the word
        // puts it, among those with two holes' worth of height.
        if let Some(word) = find(lines, &|t| t.contains('8')) {
            let chars: Vec<char> = word.text.chars().collect();
            let k = chars.iter().position(|&c| c == '8').unwrap();
            let cw = word.width / chars.len() as f64;
            let centre = word.x + cw * (k as f64 + 0.5);
            let r = rect_of(word, 1.0, w, h);
            let (rw, rh) = (r.2 - r.0, r.3 - r.1);
            let dark: Vec<u8> = (0..rw * rh)
                .map(|i| u8::from(lum(&drawn[4 * ((r.1 + i / rw) * w + r.0 + i % rw)..]) < 150.0))
                .collect();
            let (runs, labels, count) = pageimage::ink::groups(&dark, rw, rh);
            let mut ext = vec![(usize::MAX, 0_usize, usize::MAX, 0_usize); count];
            for (run, &l) in runs.iter().zip(&labels) {
                let e = &mut ext[l as usize];
                e.0 = e.0.min(run.x0 as usize);
                e.1 = e.1.max(run.x1 as usize);
                e.2 = e.2.min(run.y as usize);
                e.3 = e.3.max(run.y as usize + 1);
            }
            let tall = rh as f64 * 0.4;
            if let Some(g) = (0..count)
                .filter(|&g| (ext[g].3 - ext[g].2) as f64 >= tall)
                .min_by(|&a, &b| {
                    let c = |g: usize| {
                        ((r.0 + usize::midpoint(ext[g].0, ext[g].1)) as f64 - centre).abs()
                    };
                    c(a).total_cmp(&c(b))
                })
            {
                let (gx0, gx1) = (ext[g].0, ext[g].1);
                let cut = gx0 + (gx1 - gx0) * 2 / 5;
                let paper = paper_in(&drawn, w, r);
                let mut d = drawn.clone();
                for (run, &l) in runs.iter().zip(&labels) {
                    if l as usize != g {
                        continue;
                    }
                    for x in run.x0 as usize..(run.x1 as usize).min(cut) {
                        let p = 4 * ((r.1 + run.y as usize) * w + r.0 + x);
                        d[p..p + 3].copy_from_slice(&paper);
                    }
                }
                cases.push(("8 thinned to 3", d));
            }
        }
        // An amount's punctuation: its decimal point painted out; its
        // comma's tail painted out (a full stop is left); a minus sign
        // painted out.
        let small = |g: &Glyph, height: f64, tall: f64| {
            ((g.y1 - g.y0) as f64) <= tall * height && ((g.x1 - g.x0) as f64) <= 0.4 * height
        };
        let point = punctuation_out(
            &drawn,
            lines,
            (w, h),
            &|c| between_digits(c, '.'),
            &|g, height| small(g, height, 0.4),
            &|_| 0,
        );
        if let Some(d) = point {
            cases.push(("decimal point removed", d));
        }
        // The comma's dot is as high as it is wide; below it, its tail.
        let comma = punctuation_out(
            &drawn,
            lines,
            (w, h),
            &|c| between_digits(c, ','),
            &|g, height| small(g, height, 0.7) && g.y1 - g.y0 > g.x1 - g.x0,
            &|g| g.x1 - g.x0,
        );
        if let Some(d) = comma {
            cases.push(("comma tail removed (a full stop left)", d));
        }
        let minus = punctuation_out(
            &drawn,
            lines,
            (w, h),
            &|c| {
                (c.len() > 1
                    && matches!(c[0], '-' | '\u{2212}' | '\u{2013}')
                    && c[1..].iter().any(char::is_ascii_digit))
                .then_some(0)
            },
            &|g, height| {
                let (gw, gh) = ((g.x1 - g.x0) as f64, (g.y1 - g.y0) as f64);
                gw >= 1.5 * gh && gh <= 0.3 * height
            },
            &|_| 0,
        );
        if let Some(d) = minus {
            cases.push(("minus sign removed", d));
        }
        // One word deleted from the stencils, and one shifted 4 px.
        if let Some(word) = find(lines, &|t| {
            t.chars().filter(char::is_ascii_digit).count() >= 4
        })
        .or_else(|| find(lines, &|t| t.len() >= 4))
        {
            let r = rect_of(word, 2.0, w, h);
            let deleted = with_inks(&layers, &|b| {
                for y in r.1..r.3 {
                    for x in r.0..r.2 {
                        clear(b, x, y);
                    }
                }
            });
            cases.push(("word deleted from stencil", render(&deleted)));
            let shifted = with_inks(&layers, &|b| {
                let old = b.values.clone();
                for y in r.1..r.3 {
                    for x in r.0..r.2 {
                        clear(b, x, y);
                    }
                    for x in r.0..r.2 {
                        let v = old[y * w + x];
                        if v != 0 && x + 4 < w {
                            b.put(x + 4, y, v);
                        }
                    }
                }
            });
            cases.push(("word shifted 4 px", render(&shifted)));
        }
        // Red marks drawn black.
        let reddish = |p: &[u8]| i32::from(p[0]) - i32::from(p[1]) > 70 && p[0] > 120;
        if drawn
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| reddish(&p[..]))
            .count()
            > 200
        {
            let mut d = drawn.clone();
            for p in d.as_chunks_mut::<4>().0 {
                if reddish(&p[..]) {
                    *p = [30, 30, 34, 255];
                }
            }
            cases.push(("red marks drawn black", d));
        }
        // A line of yellow text removed: the words whose scan pixels are
        // yellow.
        let yellow_words: Vec<&Word> = lines
            .iter()
            .flat_map(|l| &l.words)
            .filter(|wd| {
                let r = rect_of(wd, 0.0, w, h);
                let mut yellow = 0;
                for y in r.1..r.3 {
                    for x in r.0..r.2 {
                        let p = &scan.rgbx[4 * (y * w + x)..];
                        yellow += usize::from(p[0] > 180 && p[1] > 160 && p[2] < 140);
                    }
                }
                yellow > 20
            })
            .collect();
        if !yellow_words.is_empty() {
            let mut d = drawn.clone();
            for wd in &yellow_words {
                let r = rect_of(wd, 4.0, w, h);
                let paper = paper_in(&scan.rgbx, w, r);
                for y in r.1..r.3 {
                    for x in r.0..r.2 {
                        d[4 * (y * w + x)..4 * (y * w + x) + 3].copy_from_slice(&paper);
                    }
                }
            }
            cases.push(("yellow text line removed", d));
        }
        // Faded receipt digits and a reverse-video heading as a 100 dpi
        // background draws them (the pages of the measurement set that have
        // them: places from their generator).
        if name == "digits" {
            let mut d = drawn.clone();
            blur_as_background(&mut d, w, (1490, 2040, 2160, 2590));
            cases.push(("faded receipt blurred", d));
            let mut d = drawn.clone();
            blur_as_background(&mut d, w, (280, 200, 2270, 330));
            cases.push(("reverse-video 15 pt bold heading blurred", d));
            let mut d = drawn.clone();
            blur_as_background(&mut d, w, (1500, 1700, 2270, 1790));
            cases.push(("reverse-video 9 pt line blurred", d));
        }
        // Ruled lines drawn in the text's ink, as they would look if lines
        // did not keep their own colour (the ruled-table pages,
        // `rules_*`): the pixels of long runs across the page (at least 200
        // pixels) of a coloured ink, and of a mid-grey one, painted in the
        // black of the text.
        let coloured = |p: &[u8]| {
            let (mx, mn) = (p[..3].iter().max().unwrap(), p[..3].iter().min().unwrap());
            mx - mn > 40 && lum(p) < 200.0
        };
        let mid_grey = |p: &[u8]| {
            let (mx, mn) = (p[..3].iter().max().unwrap(), p[..3].iter().min().unwrap());
            mx - mn < 20 && (100.0..170.0).contains(&lum(p))
        };
        for (what, test) in [
            (
                "coloured rules drawn in the text ink",
                &coloured as &dyn Fn(&[u8]) -> bool,
            ),
            ("grey rule drawn in the text ink", &mid_grey),
        ] {
            if !name.starts_with("rules") {
                break;
            }
            let mut d = drawn.clone();
            let mut painted = 0;
            for y in 0..h {
                let mut x = 0;
                while x < w {
                    if !test(&drawn[4 * (y * w + x)..]) {
                        x += 1;
                        continue;
                    }
                    let start = x;
                    while x < w && test(&drawn[4 * (y * w + x)..]) {
                        x += 1;
                    }
                    if x - start >= 200 {
                        for xx in start..x {
                            d[4 * (y * w + xx)..4 * (y * w + xx) + 3]
                                .copy_from_slice(&[30, 30, 34]);
                        }
                        painted += x - start;
                    }
                }
            }
            if painted > 0 {
                cases.push((what, d));
            }
        }
        // Every stencil inverted.
        let inverted = with_inks(&layers, &Plane::invert);
        if !layers.inks.is_empty() {
            cases.push(("stencil polarity inverted", render(&inverted)));
        }
        // The background shifted 4 px right and down, under the same
        // pictures and inks.
        {
            let mut bare = layers.clone();
            bare.inks.clear();
            bare.pictures.clear();
            let bg = render(&bare);
            let mut d = vec![0_u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let (sx, sy) = (x.saturating_sub(4), y.saturating_sub(4));
                    d[4 * (y * w + x)..4 * (y * w + x) + 4]
                        .copy_from_slice(&bg[4 * (sy * w + sx)..4 * (sy * w + sx) + 4]);
                }
            }
            // Pictures and inks over it, as drawn.
            let full = render(&layers);
            for i in 0..w * h {
                if full[4 * i..4 * i + 3] != bg[4 * i..4 * i + 3] {
                    d[4 * i..4 * i + 4].copy_from_slice(&full[4 * i..4 * i + 4]);
                }
            }
            cases.push(("background shifted 4 px", d));
        }

        // The page recompressed, as the encoder stores it after a layered
        // page fails the reading check: read last.
        let (rec, rec_report) = pageimage::recompressed(&scan, &boxes, &params).unwrap();
        let rec_passes = rec_report.passes(&params.bounds);
        let mut files: Vec<Vec<u8>> = cases.iter().map(|(_, d)| png(d, w, h)).collect();
        files.push(rec.bytes);
        let mut reads = read(&files);
        let rec_verdict = reads
            .pop()
            .flatten()
            .map(|wd| verify::verdict(&expected, &wd));
        let rec_agreement = rec_verdict.as_ref().map(|v| v.agreement);
        for ((case, d), words) in cases.iter().zip(reads) {
            let report = guard::check(&scan.rgbx, &Drawing::Whole(d), w, h, &boxes, &settings);
            let fails = report.failures(&params.bounds);
            let verdict = words.map(|wd| verify::verdict(&expected, &wd));
            let agreement = verdict.as_ref().map(|v| v.agreement);
            let reading_fails = agreement.is_none_or(|a| !a.passes(&params.bounds.reading));
            // The encoder keeps a layered page that passes the guard and
            // fails the reading check when its recompressed page passes the
            // guard and reads no word better.
            let inconclusive = match (&verdict, &rec_verdict) {
                (Some(a), Some(b))
                    if fails.is_empty()
                        && reading_fails
                        && rec_passes
                        && !b.agreement.passes(&params.bounds.reading) =>
                {
                    pageimage::Inconclusive::of(a, b).is_some()
                }
                _ => false,
            };
            let caught = match (*case == "undamaged", fails.is_empty(), reading_fails) {
                (true, true, false) => "passes both",
                (true, false, _) => "fails the pixel guard",
                (true, true, true) if inconclusive => "inconclusive reading: kept layered",
                (true, true, true) => "fails the reading check",
                (false, false, true) => "both",
                (false, false, false) => "pixel guard",
                (false, true, true) if inconclusive => "SLIPS THROUGH (inconclusive reading)",
                (false, true, true) => "reading check",
                (false, true, false) => "NOT CAUGHT",
            };
            // What the encoder would store: the layered page when it passes
            // both checks or on an inconclusive reading; else the
            // recompressed page when it passes the guard and is read (the
            // reading check never sends a page to the scan); else the scan.
            // (The repair of misread words is not modelled.)
            let stored = if (fails.is_empty() && !reading_fails) || inconclusive {
                "layered"
            } else if rec_passes && rec_agreement.is_some() {
                "recompressed"
            } else {
                "scan"
            };
            println!(
                "{name}\t{case}\t{}\t{}\t{}\t{caught}\t{:.3}\t{:.2}\t{:.1}\t{}\t{}\t{}\t{}\t{}\t{stored}",
                if fails.is_empty() {
                    "-".to_owned()
                } else {
                    fails.join(",")
                },
                agreement.map_or_else(
                    || "unread".to_owned(),
                    |a| format!("{}/{}", a.missed, a.words)
                ),
                agreement.map_or_else(
                    || "-".to_owned(),
                    |a| format!("{}+{}/{}", a.digits_changed, a.digits_unread, a.digits)
                ),
                report.worst_ssim,
                report.worst_group_loss,
                report.worst_group_colour,
                report
                    .worst_box_cluster
                    .iter()
                    .map(|v| format!("{v:.3}"))
                    .collect::<Vec<_>>()
                    .join("/"),
                agreement.map_or_else(|| "-".to_owned(), |a| a.nearby.to_string()),
                agreement.map_or_else(
                    || "-".to_owned(),
                    |a| format!("{}+{}", a.digit_strings_missing, a.digit_strings_extra)
                ),
                match rec_agreement {
                    Some(b) if rec_passes => format!(
                        "{}/{} {}+{}/{}",
                        b.missed, b.words, b.digits_changed, b.digits_unread, b.digits
                    ),
                    Some(_) => "fails the pixel guard".to_owned(),
                    None => "unread".to_owned(),
                },
                if inconclusive { "yes" } else { "no" },
            );
        }
    }
    ExitCode::SUCCESS
}
