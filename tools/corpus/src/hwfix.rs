//! Synthetic pages for the handwriting tests: printed pages (vector text rendered by `CoreGraphics`,
//! and the realistic pages of `tools/synth` when they exist) with pen strokes, pictures, rules,
//! barcodes and stamps drawn on top. The strokes are made by a seeded generator: smooth wandering
//! scribbles and cursive-like connected curves of varying height on baselines. Nothing here is a
//! real person's writing.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::cg::Raster;
use crate::fixtures::{Mark, docs, render_all, synth_clean, synth_page, vector_pdf};
use crate::ocr::{OcrLine, PageScan, measure};

/// Pixels per point at 150 dpi.
const S: f64 = 150.0 / 72.0;
/// Rendered page size.
pub const W: usize = 1275;
pub const H: usize = 1650;

pub const BLUE: [u8; 3] = [25, 55, 175];
pub const BLACK: [u8; 3] = [20, 20, 20];

/// A small seeded generator (xorshift).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }

    pub fn int(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next() * (hi - lo + 1) as f64) as usize % (hi - lo + 1)
    }
}

/// A page as the handwriting analysis gets it.
#[derive(Clone)]
pub struct Page {
    pub r: Raster,
    pub lines: Vec<OcrLine>,
}

/// The page as triage keeps it, with the handwriting evidence computed.
pub fn scan_of(p: &Page) -> PageScan {
    let (ink, grid, rules) = measure(&p.r);
    let hw = crate::handwriting::analyse(&p.r, &p.lines, &rules);
    PageScan { n: 1, w: p.r.width, h: p.r.height, lines: p.lines.clone(), ink, grid, rules, hw: Some(hw) }
}

pub fn feat(p: &Page) -> crate::features::PageFeat {
    crate::features::page(&scan_of(p))
}

/// Vision-like line boxes of the text marks (a little generous).
pub fn lines_of(marks: &[Mark]) -> Vec<OcrLine> {
    marks
        .iter()
        .filter_map(|m| match m {
            Mark::Text(x, y, size, t) => Some(OcrLine {
                t: t.clone(),
                b: [
                    (x * S) as f32,
                    ((792.0 - y - 0.74 * size) * S) as f32,
                    (t.len() as f64 * 0.52 * size * S) as f32,
                    (0.98 * size * S) as f32,
                ],
                a: 0.0,
                w: Vec::new(),
            }),
            _ => None,
        })
        .collect()
}

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Render a page of marks at 150 dpi, gray.
pub fn printed(marks: &[Mark]) -> Page {
    let tmp =
        std::env::temp_dir().join(format!("corpus-hw-{}-{}.pdf", std::process::id(), COUNTER.fetch_add(1, Ordering::Relaxed)));
    let r = render_all(&vector_pdf(&[marks.to_vec()]), &tmp, 150.0).remove(0);
    let _ = std::fs::remove_file(&tmp);
    Page { r, lines: lines_of(marks) }
}

pub fn blank() -> Page {
    Page { r: Raster { width: W as u32, height: H as u32, gray: true, pixels: vec![255; W * H] }, lines: Vec::new() }
}

/// The same page as an RGB raster.
pub fn colour(p: &Page) -> Page {
    let mut px = Vec::with_capacity(p.r.pixels.len() * 4);
    for &v in &p.r.pixels {
        px.extend_from_slice(&[v, v, v, 255]);
    }
    Page { r: Raster { width: p.r.width, height: p.r.height, gray: false, pixels: px }, lines: p.lines.clone() }
}

pub fn body_page() -> Page {
    printed(&docs::contract()[1])
}

pub fn table_page() -> Page {
    printed(&docs::deal()[7])
}

/// A form: title, six labelled fields with rules, and an underscore line.
pub fn form_marks() -> Vec<Mark> {
    let mut m = vec![Mark::Text(72.0, 730.0, 18.0, "APPLICATION FOR MEMBERSHIP".into())];
    let mut y = 680.0;
    for label in ["Name:", "Address:", "City, State, Zip:", "Telephone:", "Date of birth:", "Occupation:"] {
        m.push(Mark::Text(72.0, y, 11.0, label.into()));
        m.push(Mark::Rule(190.0, 540.0, y - 2.0));
        y -= 44.0;
    }
    m.push(Mark::Text(72.0, y, 11.0, "Reference: ______________________".into()));
    m.push(Mark::Text(
        72.0,
        y - 40.0,
        10.0,
        "Please print clearly. Applications are reviewed within thirty days of receipt.".into(),
    ));
    m
}

pub fn form_page() -> Page {
    printed(&form_marks())
}

/// Rows (pixels) of the field rules of [`form_marks`].
pub fn field_rows() -> Vec<f64> {
    (0..6).map(|i| (792.0 - (680.0 - 44.0 * f64::from(i) - 2.0)) * S).collect()
}

/// A signature block page: text, a signing phrase, a rule and labels; no ink for the signature.
pub fn signature_marks(with_scribble: bool) -> Vec<Mark> {
    let mut m = docs::contract().pop().unwrap_or_default();
    if !with_scribble {
        m.retain(|x| !matches!(x, Mark::Scribble(..)));
    }
    m
}

/// A realistic synthetic page scaled to about 150 dpi, with its line boxes, when the folder exists.
pub fn synth(name: &str) -> Option<Page> {
    let r = synth_page(name)?;
    let dir = synth_clean()?;
    let boxes = std::fs::read_to_string(dir.join(format!("{name}.boxes.tsv"))).ok()?;
    let txt = std::fs::read_to_string(dir.join(format!("{name}.txt"))).ok()?;
    let truth: Vec<&str> = txt.lines().collect();
    let f = W as f64 / f64::from(r.width);
    let nw = W;
    let nh = (f64::from(r.height) * f).round() as usize;
    let mut px = vec![255u8; nw * nh];
    let (sw, sh) = (r.width as usize, r.height as usize);
    for y in 0..nh {
        let (y0, y1) = ((y as f64 / f) as usize, (((y + 1) as f64 / f) as usize).max((y as f64 / f) as usize + 1).min(sh));
        for x in 0..nw {
            let (x0, x1) = ((x as f64 / f) as usize, (((x + 1) as f64 / f) as usize).max((x as f64 / f) as usize + 1).min(sw));
            let mut sum = 0u32;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    sum += u32::from(r.pixels[yy * sw + xx]);
                }
            }
            px[y * nw + x] = (sum / ((y1 - y0) * (x1 - x0)).max(1) as u32) as u8;
        }
    }
    let lines = boxes
        .lines()
        .filter_map(|l| {
            let c: Vec<f64> = l.split('\t').filter_map(|v| v.parse().ok()).collect();
            (c.len() == 5).then(|| OcrLine {
                t: truth.get(c[0] as usize).copied().unwrap_or("x").to_string(),
                b: [(c[1] * f) as f32, (c[2] * f) as f32, ((c[3] - c[1]) * f) as f32, ((c[4] - c[2]) * f) as f32],
                a: 0.0,
                w: Vec::new(),
            })
        })
        .collect();
    Some(Page { r: Raster { width: nw as u32, height: nh as u32, gray: true, pixels: px }, lines })
}

// ---- drawing ----

fn put(r: &mut Raster, x: i64, y: i64, col: [u8; 3], cov: f64) {
    let (w, h) = (r.width as i64, r.height as i64);
    if x < 0 || y < 0 || x >= w || y >= h || cov <= 0.0 {
        return;
    }
    let i = (y * w + x) as usize;
    let mix = |old: u8, v: f64| {
        let o = f64::from(old);
        if v < o { (o - cov * (o - v)).round() as u8 } else { old }
    };
    if r.gray {
        let v = f64::from(col[0]) * 0.299 + f64::from(col[1]) * 0.587 + f64::from(col[2]) * 0.114;
        r.pixels[i] = mix(r.pixels[i], v);
    } else {
        for (c, v) in col.iter().enumerate() {
            r.pixels[i * 4 + c] = mix(r.pixels[i * 4 + c], f64::from(*v));
        }
    }
}

pub fn dot(r: &mut Raster, cx: f64, cy: f64, radius: f64, col: [u8; 3]) {
    let reach = radius.ceil() as i64 + 1;
    for y in (cy as i64 - reach)..=(cy as i64 + reach) {
        for x in (cx as i64 - reach)..=(cx as i64 + reach) {
            let d = (x as f64 - cx).hypot(y as f64 - cy);
            put(r, x, y, col, (radius + 0.5 - d).clamp(0.0, 1.0));
        }
    }
}

/// A polyline drawn with a round pen.
pub fn stroke(r: &mut Raster, pts: &[(f64, f64)], width: f64, col: [u8; 3]) {
    for seg in pts.windows(2) {
        let (a, b) = (seg[0], seg[1]);
        let len = (b.0 - a.0).hypot(b.1 - a.1);
        let steps = (len / 0.6).ceil().max(1.0) as usize;
        for k in 0..=steps {
            let t = k as f64 / steps as f64;
            dot(r, a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t, width / 2.0, col);
        }
    }
}

/// A smooth curve through the control points (Catmull-Rom).
pub fn smooth(ctrl: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for i in 0..ctrl.len().saturating_sub(1) {
        let p0 = ctrl[i.saturating_sub(1)];
        let (p1, p2) = (ctrl[i], ctrl[i + 1]);
        let p3 = ctrl[(i + 2).min(ctrl.len() - 1)];
        for k in 0..8 {
            let t = f64::from(k) / 8.0;
            let f = |a: f64, b: f64, c: f64, d: f64| {
                0.5 * (2.0 * b
                    + (c - a) * t
                    + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t
                    + (3.0 * b - a - 3.0 * c + d) * t * t * t)
            };
            out.push((f(p0.0, p1.0, p2.0, p3.0), f(p0.1, p1.1, p2.1, p3.1)));
        }
    }
    if let Some(&l) = ctrl.last() {
        out.push(l);
    }
    out
}

/// A line of cursive-like writing: connected curves of varying height rising from a baseline, in
/// words, starting at `x0` and `width` wide. `lh` is the height of tall letters.
pub fn cursive_line(rng: &mut Rng, x0: f64, base: f64, width: f64, lh: f64) -> Vec<Vec<(f64, f64)>> {
    let mut words = Vec::new();
    let mut x = x0;
    while x < x0 + width {
        let letters = rng.int(3, 7);
        let mut ctrl = vec![(x, base)];
        for _ in 0..letters {
            let adv = rng.range(9.0, 15.0);
            let peak = match rng.next() {
                v if v < 0.4 => lh,
                v if v < 0.85 => 0.5 * lh,
                _ => 0.7 * lh,
            } * rng.range(0.8, 1.1);
            let drop = if rng.next() < 0.15 { 0.45 * lh } else { rng.range(-2.0, 3.0) };
            ctrl.push((x + adv * 0.3, base - peak));
            ctrl.push((x + adv * 0.65, base + drop));
            x += adv;
            ctrl.push((x, base + rng.range(-3.0, 3.0)));
        }
        words.push(smooth(&ctrl));
        x += rng.range(22.0, 34.0);
    }
    words
}

/// Smooth wandering multi-stroke scribbles inside the box.
pub fn scribble(rng: &mut Rng, x: f64, y: f64, w: f64, h: f64, strokes: usize, steps: usize) -> Vec<Vec<(f64, f64)>> {
    (0..strokes)
        .map(|_| {
            let (mut px, mut py) = (x + rng.range(0.0, w), y + rng.range(0.0, h));
            let mut th = rng.range(0.0, std::f64::consts::TAU);
            let mut pts = Vec::new();
            for _ in 0..steps {
                th += rng.range(-0.35, 0.35);
                let (nx, ny) = (px + 3.0 * th.cos(), py + 3.0 * th.sin());
                if nx < x || nx > x + w || ny < y || ny > y + h {
                    th += std::f64::consts::PI * 0.6;
                } else {
                    px = nx;
                    py = ny;
                }
                pts.push((px, py));
            }
            // Average neighbours to round off the turns.
            (0..pts.len())
                .map(|i| {
                    let lo = i.saturating_sub(3);
                    let hi = (i + 4).min(pts.len());
                    let n = (hi - lo) as f64;
                    (pts[lo..hi].iter().map(|p| p.0).sum::<f64>() / n, pts[lo..hi].iter().map(|p| p.1).sum::<f64>() / n)
                })
                .collect()
        })
        .collect()
}

pub fn draw(r: &mut Raster, strokes: &[Vec<(f64, f64)>], width: f64, col: [u8; 3]) {
    for s in strokes {
        stroke(r, s, width, col);
    }
}

/// Short words in the left margin (the text starts at 150 px).
pub fn margin_notes(r: &mut Raster, rng: &mut Rng, kind: Strokes, col: [u8; 3]) {
    match kind {
        Strokes::Cursive => {
            for base in [420.0, 520.0] {
                let s = cursive_line(rng, 18.0, base, 90.0, 30.0);
                draw(r, &s, 3.0, col);
            }
        }
        Strokes::Scribble => {
            let s = scribble(rng, 20.0, 380.0, 100.0, 90.0, 3, 160);
            draw(r, &s, 3.0, col);
        }
    }
}

/// Writing on each field rule of the form, over the line.
pub fn field_entries(r: &mut Raster, rng: &mut Rng, kind: Strokes, col: [u8; 3]) {
    for row in field_rows() {
        match kind {
            Strokes::Cursive => {
                let s = cursive_line(rng, 420.0, row - 4.0, 200.0, 28.0);
                draw(r, &s, 3.0, col);
            }
            Strokes::Scribble => {
                let s = scribble(rng, 420.0, row - 34.0, 220.0, 44.0, 2, 90);
                draw(r, &s, 3.0, col);
            }
        }
    }
}

/// A page full of writing: lines of cursive, or scribbles, from margin to margin.
pub fn fill_page(r: &mut Raster, rng: &mut Rng, kind: Strokes, col: [u8; 3]) {
    match kind {
        Strokes::Cursive => {
            let mut base = 180.0;
            while base < 1560.0 {
                let s = cursive_line(rng, 140.0, base, 960.0, 32.0);
                draw(r, &s, 3.0, col);
                base += rng.range(52.0, 64.0);
            }
        }
        Strokes::Scribble => {
            let s = scribble(rng, 120.0, 150.0, 1040.0, 1350.0, 40, 400);
            draw(r, &s, 3.0, col);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strokes {
    Cursive,
    Scribble,
}

/// The raster turned by `deg` degrees about its centre (bilinear), white where nothing comes from.
pub fn rotate(r: &Raster, deg: f64) -> Raster {
    assert!(r.gray);
    let (w, h) = (r.width as usize, r.height as usize);
    let (s, c) = deg.to_radians().sin_cos();
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    let mut px = vec![255u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = (x as f64 - cx, y as f64 - cy);
            let (sx, sy) = (cx + c * dx + s * dy, cy - s * dx + c * dy);
            if sx < 0.0 || sy < 0.0 || sx >= (w - 1) as f64 || sy >= (h - 1) as f64 {
                continue;
            }
            let (x0, y0) = (sx as usize, sy as usize);
            let (fx, fy) = (sx - x0 as f64, sy - y0 as f64);
            let g = |xx: usize, yy: usize| f64::from(r.pixels[yy * w + xx]);
            let v = g(x0, y0) * (1.0 - fx) * (1.0 - fy)
                + g(x0 + 1, y0) * fx * (1.0 - fy)
                + g(x0, y0 + 1) * (1.0 - fx) * fy
                + g(x0 + 1, y0 + 1) * fx * fy;
            px[y * w + x] = v.round() as u8;
        }
    }
    Raster { width: r.width, height: r.height, gray: true, pixels: px }
}

/// Scanner dust: dark specks of one to three pixels.
pub fn specks(r: &mut Raster, rng: &mut Rng, n: usize) {
    let w = r.width as usize;
    let h = r.height as usize;
    for _ in 0..n {
        let (x, y) = (rng.int(2, w - 4), rng.int(2, h - 4));
        let size = rng.int(1, 3);
        for yy in y..y + size {
            for xx in x..x + size {
                r.pixels[yy * w + xx] = 40;
            }
        }
    }
}

/// Print-style handwriting inside a recognised line: separate small letters off a wobbling
/// baseline. Returns the line's box as Vision would give it.
pub fn printed_hand_line(r: &mut Raster, rng: &mut Rng, x0: f64, base: f64, letters: usize, col: [u8; 3]) -> OcrLine {
    let mut x = x0;
    for _ in 0..letters {
        let b = base + rng.range(-6.0, 6.0);
        let hgt = rng.range(14.0, 26.0);
        match rng.int(0, 2) {
            0 => {
                let ctrl: Vec<(f64, f64)> = (0..9)
                    .map(|k| {
                        let t = f64::from(k) / 8.0 * std::f64::consts::TAU;
                        (x + 7.0 + 7.0 * t.cos(), b - hgt / 2.0 + hgt / 2.0 * t.sin())
                    })
                    .collect();
                stroke(r, &ctrl, 2.6, col);
            }
            1 => stroke(r, &[(x + 4.0, b - hgt), (x + 5.0, b)], 2.6, col),
            _ => stroke(r, &smooth(&[(x, b - hgt), (x + 6.0, b), (x + 12.0, b - hgt)]), 2.6, col),
        }
        x += rng.range(15.0, 22.0);
    }
    OcrLine { t: "x".repeat(letters), b: [x0 as f32, (base - 30.0) as f32, (x - x0) as f32, 40.0], a: 0.0, w: Vec::new() }
}

// ---- things that are not handwriting ----

/// A photo-like textured rectangle (blocks of random gray).
pub fn photo(r: &mut Raster, rng: &mut Rng, x: usize, y: usize, w: usize, h: usize) {
    let cell = 5;
    let mut vals = vec![0u8; (w / cell + 1) * (h / cell + 1)];
    for v in &mut vals {
        *v = rng.range(30.0, 235.0) as u8;
    }
    let stride = w / cell + 1;
    for yy in 0..h {
        for xx in 0..w {
            let v = vals[(yy / cell) * stride + xx / cell];
            r.pixels[(y + yy) * r.width as usize + x + xx] = v;
        }
    }
}

/// A solid logo-like shape: a disc with a bar.
pub fn logo(r: &mut Raster, cx: f64, cy: f64, radius: f64) {
    let w = r.width as usize;
    for y in (cy - radius) as usize..=(cy + radius) as usize {
        for x in (cx - radius) as usize..=(cx + radius + 3.0 * radius) as usize {
            let in_disc = (x as f64 - cx).hypot(y as f64 - cy) <= radius;
            let in_bar = x as f64 > cx + radius * 1.2 && (y as f64 - cy).abs() < radius * 0.35;
            if in_disc || in_bar {
                r.pixels[y * w + x] = 25;
            }
        }
    }
}

/// A barcode: vertical bars of random width.
pub fn barcode(r: &mut Raster, rng: &mut Rng, x: usize, y: usize, h: usize, bars: usize) {
    let w = r.width as usize;
    let mut cx = x;
    for _ in 0..bars {
        let bw = rng.int(1, 4);
        for yy in y..y + h {
            r.pixels[yy * w + cx..yy * w + cx + bw].fill(15);
        }
        cx += bw + rng.int(1, 4);
    }
}

/// Ruled table lines: `rows` by `cols` cells.
pub fn grid(r: &mut Raster, x: usize, y: usize, cw: usize, ch: usize, cols: usize, rows: usize) {
    let w = r.width as usize;
    for k in 0..=rows {
        for xx in x..=x + cw * cols {
            r.pixels[(y + k * ch) * w + xx] = 20;
            r.pixels[(y + k * ch + 1) * w + xx] = 20;
        }
    }
    for k in 0..=cols {
        for yy in y..=y + ch * rows {
            r.pixels[yy * w + x + k * cw] = 20;
            r.pixels[yy * w + x + k * cw + 1] = 20;
        }
    }
}

/// A rectangular border of the given thickness.
pub fn border(r: &mut Raster, x: usize, y: usize, w: usize, h: usize, t: usize) {
    let rw = r.width as usize;
    for yy in y..y + h {
        for xx in x..x + w {
            if yy < y + t || yy >= y + h - t || xx < x + t || xx >= x + w - t {
                r.pixels[yy * rw + xx] = 30;
            }
        }
    }
}
