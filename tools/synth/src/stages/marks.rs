//! Marks over and beside text: highlighter, pen underline and strike,
//! rubber stamp, margin scribbles. Every mark that meets a truth line is
//! recorded as `overlapped` (the text is still there but a reader may be
//! thrown); stamp wording that is not in the truth goes to `inserted`.

use std::f64::consts::PI;

use serde_json::{Value, json};

use crate::draw::{Blend, polyline, wander};
use crate::image::Image;
use crate::page::Rect;
use crate::rng::Rng;
use crate::stage::{Ctx, StageSpec, Touch};

const BLUE_PEN: [f32; 3] = [28.0, 48.0, 160.0];
const BLACK_PEN: [f32; 3] = [26.0, 26.0, 30.0];
const RED_PEN: [f32; 3] = [185.0, 28.0, 36.0];

/// Distinct random line indices, optionally restricted by `ok`.
fn choose_lines(rng: &mut Rng, ctx: &Ctx, n: usize, ok: impl Fn(usize) -> bool) -> Vec<usize> {
    let mut pool: Vec<usize> = (0..ctx.page.boxes.len()).filter(|&i| ok(i)).collect();
    let mut out = Vec::new();
    while out.len() < n && !pool.is_empty() {
        out.push(pool.swap_remove(rng.below(pool.len())));
    }
    out.sort_unstable();
    out
}

pub fn highlighter(spec: &StageSpec, img: &mut Image, ctx: &mut Ctx) -> Value {
    let mut rng = Rng::new(spec.seed);
    let n = spec.i("lines") as usize;
    let (strength, coverage) = (spec.f("strength") as f32, spec.f("coverage"));
    let palette = [[255.0f32, 238.0, 60.0], [150.0, 255.0, 120.0], [255.0, 150.0, 205.0], [255.0, 190.0, 70.0]];
    let colour = *rng.pick(&palette);
    let picked = choose_lines(&mut rng, ctx, n, |_| true);
    let mut marks = Vec::new();
    for &i in &picked {
        let b = ctx.page.boxes[i];
        let (bw, bh) = (b.width() as f64, b.height() as f64);
        let span = (bw * coverage).max(40.0).min(bw);
        let x0 = b.x0 as f64 - 5.0 + rng.range(0.0, bw - span);
        let (x1, y0, y1) = (x0 + span + 10.0, b.y0 as f64 - 0.12 * bh, b.y1 as f64 + 0.12 * bh);
        let (wob, ph) = (rng.range(0.5, 2.5), rng.range(0.0, 2.0 * PI));
        for y in (y0.floor().max(0.0) as usize)..(y1.ceil().min(img.h as f64) as usize) {
            for x in (x0.floor().max(0.0) as usize)..(x1.ceil().min(img.w as f64) as usize) {
                let off = wob * (x as f64 * 0.01 + ph).sin();
                let vy = y as f64 + off;
                let edge_y = ((vy - y0).min(y1 - vy) / 2.5).clamp(0.0, 1.0);
                let edge_x = ((x as f64 - x0).min(x1 - x as f64) / 3.0).clamp(0.0, 1.0);
                let a = strength * (edge_y * edge_x) as f32;
                if a > 0.0 {
                    img.multiply(x, y, colour, a);
                }
            }
        }
        let r = Rect { x0: x0 as i64, y0: y0 as i64, x1: x1 as i64, y1: y1 as i64 };
        ctx.touch_rect("highlighter", Touch::Overlapped, &r);
        marks.push(json!({ "line": i, "x0": r.x0, "x1": r.x1 }));
    }
    json!({ "colour": colour, "marks": marks })
}

pub fn pen_marks(spec: &StageSpec, img: &mut Image, ctx: &mut Ctx) -> Value {
    let mut rng = Rng::new(spec.seed);
    let width = spec.f("width_px") as f32;
    let pen = *rng.pick(&[BLUE_PEN, BLACK_PEN, RED_PEN]);
    let alpha = 0.85 + 0.1 * rng.f32();
    let no_digits = |i: usize| !ctx.page.truth[i].bytes().any(|b| b.is_ascii_digit());
    let under = choose_lines(&mut rng, ctx, spec.i("underlines") as usize, |_| true);
    let strike_pool: Vec<usize> = (0..ctx.page.boxes.len()).filter(|&i| no_digits(i)).collect();
    let n_strike = (spec.i("strikes") as usize).min(strike_pool.len());
    let mut sp = strike_pool;
    let mut strikes = Vec::new();
    while strikes.len() < n_strike {
        strikes.push(sp.swap_remove(rng.below(sp.len())));
    }
    strikes.sort_unstable();
    let path_for = |rng: &mut Rng, x0: f32, x1: f32, y: f32, jitter: f32| -> Vec<(f32, f32)> {
        let n = ((x1 - x0) / 30.0).ceil().max(2.0) as usize;
        let pts: Vec<(f32, f32)> =
            (0..=n).map(|k| (x0 + (x1 - x0) * k as f32 / n as f32, y + (rng.f32() - 0.5) * jitter)).collect();
        crate::draw::smooth_path(&pts, 5)
    };
    let mut drawn = Vec::new();
    for &i in &under {
        let b = ctx.page.boxes[i];
        let frac = rng.range(0.4, 1.0) as f32;
        let x0 = b.x0 as f32 - 8.0;
        let x1 = x0 + 8.0 + frac * b.width() as f32;
        // below the ink box, not through it
        let y = b.y1 as f32 + 4.0 + width * 0.5;
        let pts = path_for(&mut rng, x0, x1, y, 2.5);
        polyline(img, &pts, |_| width, pen, alpha, Blend::Over);
        // an underline that runs into the next line is a mark on that line too
        for j in ctx.poly_hits(&pts, f64::from(width)).into_iter().filter(|&j| j != i) {
            ctx.note("pen_marks", Touch::Overlapped, j);
        }
        drawn.push(json!({ "underline": i }));
    }
    for &i in &strikes {
        let b = ctx.page.boxes[i];
        let (a, c) = (rng.range(0.0, 0.4) as f32, rng.range(0.5, 1.0) as f32);
        let (x0, x1) = (b.x0 as f32 + a * b.width() as f32, b.x0 as f32 + c * b.width() as f32);
        let y = (b.y0 + b.y1) as f32 * 0.5 + 1.0;
        let pts = path_for(&mut rng, x0, x1, y, 3.0);
        polyline(img, &pts, |_| width, pen, alpha, Blend::Over);
        ctx.note("pen_marks", Touch::Overlapped, i);
        drawn.push(json!({ "strike": i }));
    }
    json!({ "pen": pen, "marks": drawn })
}

/// 5x7 capital letters, one byte per row, bit 4 is the left column.
fn glyph(c: char) -> [u8; 7] {
    match c {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        _ => [0; 7],
    }
}

/// Alpha mask of a framed stamp word, `g` pixels per font dot.
pub(crate) struct Mask {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) a: Vec<f32>,
}

pub(crate) fn stamp_mask(text: &str, g: usize) -> Mask {
    let n = text.chars().count();
    let pad = 3 * g;
    let (tw, th) = (n * 6 * g - g, 7 * g);
    let (w, h) = (tw + 2 * pad + 2 * g, th + 2 * pad + 2 * g);
    let mut a = vec![0.0f32; w * h];
    // frame: outer line of 0.8 g, inner hairline
    let t = (g as f32 * 0.8).max(2.0) as usize;
    for y in 0..h {
        for x in 0..w {
            let edge = x.min(w - 1 - x).min(y.min(h - 1 - y));
            if edge < t || (edge >= t + g && edge < t + g + (g / 3).max(1)) {
                a[y * w + x] = 1.0;
            }
        }
    }
    for (ci, c) in text.chars().enumerate() {
        let rows = glyph(c);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if bits >> (4 - rx) & 1 == 1 {
                    let (x0, y0) = (g + pad + ci * 6 * g + rx * g, g + pad + ry * g);
                    for y in y0..y0 + g {
                        for x in x0..x0 + g {
                            a[y * w + x] = 1.0;
                        }
                    }
                }
            }
        }
    }
    // soften the dot edges
    let mut b = a.clone();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            b[i] = 0.5 * a[i] + 0.125 * (a[i - 1] + a[i + 1] + a[i - w] + a[i + w]);
        }
    }
    Mask { w, h, a: b }
}

pub fn rubber_stamp(spec: &StageSpec, img: &mut Image, ctx: &mut Ctx) -> Value {
    let mut rng = Rng::new(spec.seed);
    let words = ["PAID", "RECEIVED", "COPY", "APPROVED", "FILED", "PAID IN FULL"];
    let text = *rng.pick(&words);
    let g = (9.0 * spec.f("scale")).round().max(4.0) as usize;
    let mask = stamp_mask(text, g);
    let ang = rng.range(4.0, 14.0) * rng.sign() * PI / 180.0;
    let (ca, sa) = (ang.cos(), ang.sin());
    let (hw, hh) = (mask.w as f64 / 2.0, mask.h as f64 / 2.0);
    let (bw, bh) = (hw * ca.abs() + hh * sa.abs(), hw * sa.abs() + hh * ca.abs());
    let colour = *rng.pick(&[[196.0f32, 38.0, 48.0], [38.0, 58.0, 168.0], [112.0, 52.0, 150.0]]);
    let opacity = spec.f("opacity") as f32;
    // mild: clear paper; typical: two lines or so touched; harsh: the stamp lands on text
    let target = [0usize, 2, 5][spec.severity.index()];
    let mut best: Option<(usize, f64, f64)> = None;
    for _ in 0..500 {
        let cx = rng.range(bw + 5.0, img.w as f64 - bw - 5.0);
        let cy = rng.range(bh + 5.0, img.h as f64 - bh - 5.0);
        let r = Rect { x0: (cx - bw) as i64, y0: (cy - bh) as i64, x1: (cx + bw) as i64, y1: (cy + bh) as i64 };
        let hits = ctx.page.boxes.iter().filter(|b| b.intersects(&r)).count();
        let score = hits.abs_diff(target);
        if best.is_none_or(|(s, ..)| score < s) {
            best = Some((score, cx, cy));
        }
        if score == 0 {
            break;
        }
    }
    let (_, cx, cy) = best.unwrap_or((0, img.w as f64 / 2.0, img.h as f64 / 2.0));
    let mut hit_lines = vec![false; ctx.page.boxes.len()];
    let (x0, x1) = ((cx - bw).floor().max(0.0) as usize, (cx + bw).ceil().min(img.w as f64) as usize);
    let (y0, y1) = ((cy - bh).floor().max(0.0) as usize, (cy + bh).ceil().min(img.h as f64) as usize);
    for y in y0..y1 {
        for x in x0..x1 {
            let (dx, dy) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
            // back to stamp coordinates
            let (u, v) = (dx * ca + dy * sa + hw, -dx * sa + dy * ca + hh);
            if u < 0.0 || v < 0.0 || u >= mask.w as f64 - 1.0 || v >= mask.h as f64 - 1.0 {
                continue;
            }
            let (iu, iv) = (u as usize, v as usize);
            let (fu, fv) = ((u - iu as f64) as f32, (v - iv as f64) as f32);
            let at = |xx: usize, yy: usize| mask.a[yy * mask.w + xx];
            let m = (at(iu, iv) * (1.0 - fu) + at(iu + 1, iv) * fu) * (1.0 - fv)
                + (at(iu, iv + 1) * (1.0 - fu) + at(iu + 1, iv + 1) * fu) * fv;
            if m <= 0.02 {
                continue;
            }
            // uneven ink: speckled dropouts and light patches
            let ink = if rng.chance(0.06) { 0.25 } else { 0.8 + 0.2 * rng.f32() };
            let a = m * opacity * ink;
            img.multiply(x, y, colour, a);
            if a > 0.2 {
                for (i, b) in ctx.page.boxes.iter().enumerate() {
                    if (x as i64) >= b.x0 && (x as i64) < b.x1 && (y as i64) >= b.y0 && (y as i64) < b.y1 {
                        hit_lines[i] = true;
                    }
                }
            }
        }
    }
    let hits: Vec<usize> = hit_lines.iter().enumerate().filter(|(_, h)| **h).map(|(i, _)| i).collect();
    for &i in &hits {
        ctx.note("rubber_stamp", Touch::Overlapped, i);
    }
    ctx.inserted.push(text.to_string());
    json!({ "text": text, "centre": [cx.round(), cy.round()], "angle_deg": (ang * 180.0 / PI * 10.0).round() / 10.0, "lines_overlapped": hits })
}

pub fn scribble(spec: &StageSpec, img: &mut Image, ctx: &mut Ctx) -> Value {
    let mut rng = Rng::new(spec.seed);
    let (n, len, width) = (spec.i("strokes") as usize, spec.f("length_px") as f32, spec.f("width_px") as f32);
    let pen = *rng.pick(&[BLUE_PEN, BLACK_PEN]);
    let tb = ctx.page.text_bounds();
    let (w, h) = (img.w as i64, img.h as i64);
    // margin bands outside the text block: (x0, y0, x1, y1)
    let mut zones: Vec<Rect> = Vec::new();
    for z in [
        Rect { x0: 12, y0: 12, x1: tb.x0 - 25, y1: h - 12 },
        Rect { x0: tb.x1 + 25, y0: 12, x1: w - 12, y1: h - 12 },
        Rect { x0: 12, y0: 12, x1: w - 12, y1: tb.y0 - 25 },
        Rect { x0: 12, y0: tb.y1 + 25, x1: w - 12, y1: h - 12 },
    ] {
        if z.width() >= 70 && z.height() >= 70 {
            zones.push(z);
        }
    }
    let mut overlapping = 0;
    let mut drawn = 0;
    for _ in 0..n {
        let mut path = Vec::new();
        for attempt in 0..30 {
            let z = if zones.is_empty() { Rect { x0: 12, y0: 12, x1: w - 12, y1: h - 12 } } else { *rng.pick(&zones) };
            let start = (rng.range(z.x0 as f64, z.x1 as f64) as f32, rng.range(z.y0 as f64, z.y1 as f64) as f32);
            let heading = rng.range(0.0, 2.0 * PI) as f32;
            let l = len * (1.0 - 0.5 * attempt as f32 / 30.0);
            let used = l * rng.range(0.6, 1.0) as f32;
            path = wander(&mut rng, start, used, heading, 0.9);
            if ctx.poly_hits(&path, f64::from(width)).is_empty() {
                break;
            }
        }
        let wv: Vec<f32> = (0..path.len()).map(|i| width * (0.8 + 0.4 * ((i as f32) * 0.37).sin().abs())).collect();
        polyline(img, &path, |i| wv[i], pen, 0.88, Blend::Over);
        if !ctx.poly_hits(&path, f64::from(width)).is_empty() {
            overlapping += 1;
            ctx.touch_poly("scribble", Touch::Overlapped, &path, f64::from(width));
        }
        drawn += 1;
    }
    json!({ "strokes": drawn, "strokes_touching_text": overlapping })
}
