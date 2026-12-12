//! Ink and print quality: fading, bleed, broken strokes, speckle, impulse
//! noise, thermal and dot-matrix output, halftone panels behind text.

use serde_json::{Value, json};

use crate::draw::{Blend, disc};
use crate::image::Image;
use crate::rng::Rng;
use crate::stage::{Ctx, StageSpec, Touch};

/// Paper level the clean pages are printed on (the rendering paper is about this).
const PAPER: [f32; 3] = [251.0, 250.0, 245.0];

pub fn fade(spec: &StageSpec, img: &mut Image) -> Value {
    let k = spec.f("contrast") as f32;
    for p in img.px.chunks_exact_mut(3) {
        for (c, v) in p.iter_mut().enumerate() {
            if *v < PAPER[c] {
                *v = PAPER[c] - (PAPER[c] - *v) * k;
            }
        }
    }
    json!({})
}

pub fn ink_bleed(spec: &StageSpec, img: &mut Image) -> Value {
    let orig = img.px.clone();
    img.morph3(true, spec.i("passes") as usize);
    let b = spec.f("blend") as f32;
    for (o, &s) in img.px.iter_mut().zip(&orig) {
        *o = s + (*o - s) * b;
    }
    json!({})
}

/// Photocopy-of-a-photocopy: soften, then a steep tone curve drops thin strokes to paper.
pub fn broken_strokes(spec: &StageSpec, img: &mut Image) -> Value {
    img.gaussian(spec.f("sigma_px") as f32);
    let (bp, wp) = (spec.f("black_point") as f32, spec.f("white_point") as f32);
    let scale = 255.0 / (wp - bp);
    for v in &mut img.px {
        *v = ((*v - bp) * scale).clamp(0.0, 255.0);
    }
    json!({})
}

pub fn toner_speckle(spec: &StageSpec, img: &mut Image) -> Value {
    let mut rng = Rng::new(spec.seed);
    let n = (spec.f("per_mpx") * (img.w * img.h) as f64 / 1e6) as usize;
    let rad = spec.f("radius_px");
    for _ in 0..n {
        let (x, y) = (rng.range(0.0, img.w as f64) as f32, rng.range(0.0, img.h as f64) as f32);
        let r = (rad * rng.range(0.5, 1.0)) as f32;
        let dark = 40.0 + rng.f32() * 50.0;
        let a = 0.55 + rng.f32() * 0.45;
        disc(img, x, y, r, [dark; 3], Blend::Over, |rho| ((1.0 - rho) * r * 1.6 + 0.2).clamp(0.0, 1.0) * a);
    }
    json!({ "specks": n })
}

/// Isolated black and white pixels, placed by geometric gaps so cost follows the count, not the area.
pub fn salt_pepper(spec: &StageSpec, img: &mut Image) -> Value {
    let mut rng = Rng::new(spec.seed);
    let p = spec.f("density");
    let total = img.w * img.h;
    let ln_q = (1.0 - p).ln();
    let (mut i, mut hits) = (0usize, 0usize);
    loop {
        let gap = (rng.f64().max(1e-12).ln() / ln_q).floor() as usize;
        i = i.saturating_add(gap);
        if i >= total {
            break;
        }
        let v = if rng.chance(0.5) { 0.0 } else { 255.0 };
        img.px[i * 3..i * 3 + 3].fill(v);
        hits += 1;
        i += 1;
    }
    json!({ "pixels": hits })
}

/// Thermal printing: brown-black ink that has faded, in uneven horizontal bands.
pub fn thermal_fade(spec: &StageSpec, img: &mut Image) -> Value {
    let mut rng = Rng::new(spec.seed);
    let k = spec.f("contrast") as f32;
    let loss = spec.f("band_loss") as f32;
    let h = img.h;
    let mut band = vec![0.0f32; h];
    for _ in 0..spec.i("bands") {
        let (c, half) = (rng.range(0.0, h as f64), rng.range(15.0, 90.0));
        let amp = (rng.f64() as f32) * loss;
        for (y, b) in band.iter_mut().enumerate() {
            let t = (y as f64 - c) / half;
            *b += amp * (-t * t).exp() as f32;
        }
    }
    let ink = [62.0f32, 50.0, 52.0];
    for y in 0..h {
        let jitter = 1.0 + (rng.f32() - 0.5) * 0.06;
        let kr = (k * (1.0 - band[y].min(0.9)) * jitter).clamp(0.05, 1.0);
        for p in img.row_mut(y).chunks_exact_mut(3) {
            let luma = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
            let d = ((PAPER[1] - luma) / PAPER[1]).clamp(0.0, 1.0) * kr;
            for c in 0..3 {
                p[c] = PAPER[c] - d * (PAPER[c] - ink[c]);
            }
        }
    }
    json!({})
}

/// Dot-matrix print: the page is re-rendered as ink dots on a staggered grid.
pub fn dot_matrix(spec: &StageSpec, img: &mut Image) -> Value {
    let p = spec.i("pitch_px") as usize;
    let fill = spec.f("dot_fill") as f32;
    let (w, h) = (img.w, img.h);
    let (cw, ch) = (w.div_ceil(p), h.div_ceil(p));
    // mean darkness per grid cell, one pass over the rows
    let mut dark = vec![0.0f32; cw * ch];
    for y in 0..h {
        let row = &mut dark[(y / p) * cw..(y / p + 1) * cw];
        for (x, px) in img.row(y).chunks_exact(3).enumerate() {
            row[x / p] += 255.0 - (0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2]);
        }
    }
    let norm = 1.0 / (255.0 * (p * p) as f32);
    let mut out = Image::new(w, h, PAPER);
    let ink = [38.0f32, 38.0, 44.0];
    let mut dots = 0usize;
    for cy in 0..ch {
        for cx in 0..cw {
            let d = (dark[cy * cw + cx] * norm).min(1.0);
            if d < 0.10 {
                continue;
            }
            let stagger = if cy % 2 == 1 { p as f32 * 0.5 } else { 0.0 };
            let (x, y) = ((cx * p) as f32 + p as f32 * 0.5 + stagger, (cy * p) as f32 + p as f32 * 0.5);
            let r = p as f32 * 0.5 * fill.max(0.4) * (0.55 + 0.9 * d.sqrt());
            disc(&mut out, x, y, r, ink, Blend::Over, |rho| ((1.0 - rho) * r + 0.5).clamp(0.0, 1.0));
            dots += 1;
        }
    }
    *img = out;
    json!({ "dots": dots })
}

/// Grey halftone panels behind runs of text lines (shaded table bands, form fields).
pub fn halftone_bg(spec: &StageSpec, img: &mut Image, ctx: &mut Ctx) -> Value {
    let mut rng = Rng::new(spec.seed);
    let n = spec.i("panels") as usize;
    let period = spec.f("period_px");
    let dark = spec.f("darkness");
    let rho = (dark / std::f64::consts::PI).sqrt();
    let lines = ctx.page.boxes.len();
    let mut panels = Vec::new();
    for _ in 0..n {
        let run = (2 + rng.below(4)).min(lines);
        let first = rng.below(lines - run + 1);
        let mut r = ctx.page.boxes[first];
        for b in &ctx.page.boxes[first..first + run] {
            r = r.union(b);
        }
        let r = r.inflate(14);
        let (x0, x1) = (r.x0.max(0) as usize, (r.x1 as usize).min(img.w));
        let (y0, y1) = (r.y0.max(0) as usize, (r.y1 as usize).min(img.h));
        let inv = std::f64::consts::FRAC_1_SQRT_2 / period;
        for y in y0..y1 {
            for (xi, p) in img.row_mut(y)[x0 * 3..x1 * 3].chunks_exact_mut(3).enumerate() {
                let x = x0 + xi;
                let (u, v) = ((x + y) as f64 * inv, (x as f64 - y as f64) * inv);
                let (fu, fv) = (u - u.floor() - 0.5, v - v.floor() - 0.5);
                let d = fu.hypot(fv);
                let cov = ((rho + 0.06 - d) / 0.12).clamp(0.0, 1.0) as f32;
                let g = 1.0 - 0.72 * cov;
                p[0] *= g;
                p[1] *= g;
                p[2] *= g;
            }
        }
        ctx.touch_rect("halftone_bg", Touch::Overlapped, &r);
        panels.push(json!({ "x0": r.x0, "y0": r.y0, "x1": r.x1, "y1": r.y1 }));
    }
    json!({ "panels": panels })
}
