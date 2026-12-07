//! Paper: tint, fibres, show-through, stains, folds, wrinkles, punch holes,
//! staples, dog-ears and torn corners. Placement avoids truth lines unless
//! the stage is meant to damage them; damage is recorded in the context.

use std::f64::consts::PI;

use serde_json::{Value, json};

use crate::draw::{Blend, disc, polyline, segment, wander};
use crate::image::{Image, Rgb, upsample_field};
use crate::page::Rect;
use crate::rng::Rng;
use crate::stage::{Ctx, GeoOp, StageSpec, Touch};

const PAPER_WHITE: Rgb = [251.0, 250.0, 245.0];

pub fn tint(spec: &StageSpec, img: &mut Image) -> Value {
    let s = spec.f("strength") as f32;
    // warm yellowed paper: blue falls most, green a little
    let target = [0.93f32, 0.84, 0.60];
    let g: Vec<f32> = target.iter().map(|t| 1.0 + (t - 1.0) * s).collect();
    for p in img.px.chunks_exact_mut(3) {
        p[0] *= g[0];
        p[1] *= g[1];
        p[2] *= g[2];
    }
    json!({ "gain_rgb": g })
}

pub fn fibre_texture(spec: &StageSpec, img: &mut Image) -> Value {
    let mut rng = Rng::new(spec.seed);
    let (a, w, h) = (spec.f("amplitude") as f32, img.w, img.h);
    // blotchy low-frequency mottling
    let (sw, sh) = (w / 10 + 2, h / 10 + 2);
    let small: Vec<f32> = (0..sw * sh).map(|_| rng.gauss() * a * 0.7).collect();
    let mottle = upsample_field(&small, sw, sh, w, h);
    for (p, &m) in img.px.chunks_exact_mut(3).zip(&mottle) {
        let n = rng.gauss() * a * 0.25;
        for c in p {
            *c += m + n;
        }
    }
    // short light and dark fibres
    let count = (spec.f("fibres_per_mpx") * (w * h) as f64 / 1e6) as usize;
    for _ in 0..count {
        let (x, y) = (rng.range(0.0, w as f64) as f32, rng.range(0.0, h as f64) as f32);
        let (len, ang) = (rng.range(10.0, 50.0) as f32, rng.range(0.0, 2.0 * PI) as f32);
        let curl = (rng.f32() - 0.5) * 0.8;
        let mid = (x + (ang + curl).cos() * len * 0.5, y + (ang + curl).sin() * len * 0.5);
        let end = (x + ang.cos() * len, y + ang.sin() * len);
        let v = a * (0.5 + rng.f32()) * if rng.chance(0.5) { 1.0 } else { -1.0 };
        polyline(img, &[(x, y), mid, end], |_| 1.2, [v, 0.0, 0.0], 1.0, Blend::Add);
    }
    json!({ "fibres": count })
}

pub fn show_through(spec: &StageSpec, img: &mut Image, ctx: &mut Ctx) -> Value {
    let mut rng = Rng::new(spec.seed);
    let others: Vec<&String> = ctx.pages.keys().filter(|k| **k != ctx.page.id).collect();
    let other = if others.is_empty() { ctx.page.id.clone() } else { (*rng.pick(&others)).clone() };
    let op = &ctx.pages[&other];
    // Back side: the other page seen from behind, so mirrored left to right.
    let (ow, oh) = (op.w, op.h);
    let mut back = Image::new(img.w, img.h, [255.0; 3]);
    let off = spec.f("offset_px");
    let (dx, dy) = ((rng.sign() * rng.range(off * 0.3, off)) as i64, (rng.sign() * rng.range(off * 0.3, off)) as i64);
    for y in 0..img.h {
        let sy = (y as i64 - dy).clamp(0, oh as i64 - 1) as usize;
        let src = &op.rgb[sy * ow * 3..(sy + 1) * ow * 3];
        let row = back.row_mut(y);
        for x in 0..img.w {
            let sx = (img.w as i64 - 1 - x as i64 - dx).clamp(0, ow as i64 - 1) as usize;
            let l = 0.299 * f32::from(src[sx * 3]) + 0.587 * f32::from(src[sx * 3 + 1]) + 0.114 * f32::from(src[sx * 3 + 2]);
            row[x * 3] = l;
            row[x * 3 + 1] = l;
            row[x * 3 + 2] = l;
        }
    }
    back.gaussian(spec.f("blur_px") as f32);
    let s = spec.f("strength") as f32;
    for (p, q) in img.px.chunks_exact_mut(3).zip(back.px.chunks_exact(3)) {
        let dark = (255.0 - q[0]).max(0.0) / 255.0;
        let g = 1.0 - s * dark;
        p[0] *= g;
        p[1] *= g;
        p[2] *= g;
    }
    json!({ "other_page": other, "offset_px": [dx, dy] })
}

/// Coffee-ring stain: irregular edge, a pale body and a darker rim.
fn blotch(img: &mut Image, cx: f32, cy: f32, radius: f32, opacity: f32, rng: &mut Rng) {
    let (p1, p2, p3) = (rng.f32() * std::f32::consts::TAU, rng.f32() * std::f32::consts::TAU, rng.f32() * std::f32::consts::TAU);
    let (a1, a2) = (0.12 + rng.f32() * 0.1, 0.06 + rng.f32() * 0.08);
    let colour = [150.0, 105.0, 55.0];
    let reach = radius * 1.4;
    let x0 = ((cx - reach).floor().max(0.0)) as usize;
    let x1 = ((cx + reach).ceil().min(img.w as f32 - 1.0)).max(0.0) as usize;
    let y0 = ((cy - reach).floor().max(0.0)) as usize;
    let y1 = ((cy + reach).ceil().min(img.h as f32 - 1.0)).max(0.0) as usize;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let (dx, dy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
            let th = dy.atan2(dx);
            let edge = radius * (1.0 + a1 * (3.0 * th + p1).sin() + a2 * (5.0 * th + p2).sin() + 0.04 * (9.0 * th + p3).sin());
            let rho = (dx * dx + dy * dy).sqrt() / edge;
            if rho >= 1.15 {
                continue;
            }
            let body = (1.0 - rho).clamp(0.0, 1.0).sqrt() * 0.5;
            let rim = (-((rho - 0.93) / 0.07).powi(2)).exp();
            let a = opacity * (0.35 + 0.45 * body + 0.9 * rim) * (1.15 - rho).clamp(0.0, 1.0).min(1.0);
            img.multiply(x, y, colour, a.clamp(0.0, 0.95));
        }
    }
}

pub fn stains(spec: &StageSpec, img: &mut Image, ctx: &mut Ctx) -> Value {
    let mut rng = Rng::new(spec.seed);
    let n = spec.i("count") as usize;
    let opacity = spec.f("opacity") as f32;
    let (w, h) = (img.w as f64, img.h as f64);
    let mut placed = Vec::new();
    for i in 0..n {
        let mut r = spec.f("radius_px") * rng.range(0.8, 1.15);
        let over = spec.b("over_text") && i == 0;
        let (mut cx, mut cy) = (0.0, 0.0);
        let mut free = false;
        if over {
            let b = ctx.page.boxes[rng.below(ctx.page.boxes.len())];
            cx = (b.x0 + b.x1) as f64 / 2.0 + rng.range(-0.2, 0.2) * b.width() as f64;
            cy = (b.y0 + b.y1) as f64 / 2.0;
            r = r.min(180.0);
        } else {
            'search: for _shrink in 0..8 {
                for _ in 0..200 {
                    cx = rng.range(r, w - r);
                    cy = rng.range(r, h - r);
                    let rect = Rect {
                        x0: (cx - r * 1.3) as i64,
                        y0: (cy - r * 1.3) as i64,
                        x1: (cx + r * 1.3) as i64,
                        y1: (cy + r * 1.3) as i64,
                    };
                    if ctx.is_free(&rect, 8) {
                        free = true;
                        break 'search;
                    }
                }
                r *= 0.8;
            }
        }
        blotch(img, cx as f32, cy as f32, r as f32, opacity, &mut rng);
        if over || !free {
            // The body of the stain covers text here.
            ctx.touch_disc("stains", Touch::Damaged, cx, cy, r * 1.1);
        }
        placed.push(json!({ "x": cx.round(), "y": cy.round(), "radius_px": r.round(), "over_text": over || !free }));
    }
    json!({ "stains": placed })
}

/// Best centre for a fold or crease near `nominal` along one axis: the position
/// with the widest clear band between truth lines, within `range`.
fn gap_position(ctx: &Ctx, nominal: f64, range: f64, vertical_axis: bool, half: f64) -> f64 {
    let need = half * 2.0 + 4.0;
    // (position, clear distance to the nearest truth line along the axis)
    let mut scan: Vec<(f64, f64)> = Vec::new();
    let mut p = nominal - range;
    while p <= nominal + range {
        let d = ctx
            .page
            .boxes
            .iter()
            .map(|b| {
                let (lo, hi) = if vertical_axis { (b.y0 as f64, b.y1 as f64) } else { (b.x0 as f64, b.x1 as f64) };
                if p < lo {
                    lo - p
                } else if p > hi {
                    p - hi
                } else {
                    0.0
                }
            })
            .fold(f64::MAX, f64::min);
        scan.push((p, d));
        p += 4.0;
    }
    let roomy = scan.iter().filter(|c| c.1 >= need).min_by(|a, b| (a.0 - nominal).abs().total_cmp(&(b.0 - nominal).abs()));
    match roomy {
        Some(c) => c.0,
        None => scan.iter().max_by(|a, b| a.1.total_cmp(&b.1)).map_or(nominal, |c| c.0),
    }
}

pub fn fold_crease(spec: &StageSpec, img: &mut Image, ctx: &mut Ctx) -> Value {
    let mut rng = Rng::new(spec.seed);
    let (nh, nv) = (spec.i("horizontal") as usize, spec.i("vertical") as usize);
    let (dark, wd, dist) = (spec.f("darkness"), spec.f("width_px"), spec.f("distortion_px"));
    let sigma = wd / 2.5;
    let mut ys = Vec::new();
    let mut gain = vec![1.0f32; img.h];
    let mut disp = vec![0.0f32; img.h];
    for k in 0..nh {
        let nominal = img.h as f64 * (k + 1) as f64 / (nh + 1) as f64 + rng.range(-30.0, 30.0);
        let y0 = gap_position(ctx, nominal, 140.0, true, wd);
        ys.push(y0.round());
        for y in 0..img.h {
            let t = y as f64 - y0;
            let shade = (-(t * t) / (2.0 * sigma * sigma)).exp();
            let lt = t - 1.8 * sigma;
            let light = (-(lt * lt) / (2.0 * sigma * sigma)).exp();
            gain[y] *= (1.0 - dark * shade + 0.35 * dark * light) as f32;
            // pinch: rows near the crease are drawn toward it
            disp[y] += (dist * (t / (2.5 * sigma)) * (-(t * t) / (2.0 * (2.5 * sigma).powi(2))).exp()) as f32;
        }
    }
    let warped = img.warp_rows(&disp, PAPER_WHITE);
    *img = warped;
    ctx.geo.push(GeoOp::Rows(disp));
    img.gain_rows(&gain);
    let mut xs = Vec::new();
    for _ in 0..nv {
        let x0 = gap_position(ctx, img.w as f64 * rng.range(0.4, 0.6), 160.0, false, wd);
        xs.push(x0.round());
        let col: Vec<f32> = (0..img.w)
            .map(|x| {
                let t = x as f64 - x0;
                let shade = (-(t * t) / (2.0 * sigma * sigma)).exp();
                let lt = t - 1.8 * sigma;
                let light = (-(lt * lt) / (2.0 * sigma * sigma)).exp();
                (1.0 - dark * shade + 0.35 * dark * light) as f32
            })
            .collect();
        for y in 0..img.h {
            for (px, &g) in img.row_mut(y).chunks_exact_mut(3).zip(&col) {
                px[0] *= g;
                px[1] *= g;
                px[2] *= g;
            }
        }
    }
    json!({ "horizontal_y": ys, "vertical_x": xs })
}

pub fn wrinkles(spec: &StageSpec, img: &mut Image) -> Value {
    let mut rng = Rng::new(spec.seed);
    let (n, amp, len) = (spec.i("count") as usize, spec.f("amplitude") as f32, spec.f("length_px") as f32);
    for _ in 0..n {
        let start = (rng.range(0.0, img.w as f64) as f32, rng.range(0.0, img.h as f64) as f32);
        let heading = rng.range(0.0, 2.0 * PI) as f32;
        let used = len * rng.range(0.5, 1.0) as f32;
        let path = wander(&mut rng, start, used, heading, 0.25);
        let width = 2.0 + rng.f32() * 3.0;
        // a shaded line with a bright shoulder beside it, as a ridge in the paper catches light
        polyline(img, &path, |_| width, [-amp, 0.0, 0.0], 1.0, Blend::Add);
        let off: Vec<(f32, f32)> = path.iter().map(|p| (p.0 + 3.0, p.1 + 3.0)).collect();
        polyline(img, &off, |_| width * 0.8, [amp * 0.6, 0.0, 0.0], 1.0, Blend::Add);
    }
    json!({ "wrinkles": n })
}

pub fn punch_holes(spec: &StageSpec, img: &mut Image, ctx: &mut Ctx) -> Value {
    let mut rng = Rng::new(spec.seed);
    let n = spec.i("count") as usize;
    let r = spec.f("radius_px");
    let mid = img.h as f64 / 2.0;
    let ys: Vec<f64> = if n == 2 { vec![mid - 472.0, mid + 472.0] } else { vec![mid - 1275.0, mid, mid + 1275.0] };
    let side_left = rng.chance(0.85);
    let mut holes = Vec::new();
    for y in ys {
        let cy = y + rng.range(-14.0, 14.0);
        let mut cx = rng.range(105.0, 135.0).max(r + 12.0);
        let rect = |cx: f64| Rect { x0: (cx - r) as i64, y0: (cy - r) as i64, x1: (cx + r) as i64, y1: (cy + r) as i64 };
        let mut tries = 0;
        while !ctx.is_free(&rect(cx), 10) && cx > r + 8.0 && tries < 40 {
            cx -= 4.0;
            tries += 1;
        }
        let hit = !ctx.is_free(&rect(cx), 0);
        let cxp = if side_left { cx } else { img.w as f64 - cx };
        let bg = ctx.bg;
        // the platen shows through; a soft inner edge as the paper thickness shadows the rim
        disc(img, cxp as f32, cy as f32, r as f32, bg, Blend::Over, |rho| ((1.0 - rho) * r as f32 + 0.5).clamp(0.0, 1.0));
        disc(img, cxp as f32, cy as f32, r as f32 + 3.0, [0.0; 3], Blend::Over, |rho| {
            let d = rho * (r as f32 + 3.0) - r as f32;
            if d > 0.0 { (0.18 * (1.0 - d / 3.0)).max(0.0) } else { 0.0 }
        });
        if hit {
            ctx.touch_disc("punch_holes", Touch::Damaged, cxp, cy, r);
        }
        holes.push(json!({ "x": cxp.round(), "y": cy.round(), "overlaps_text": hit }));
    }
    json!({ "holes": holes, "side": if side_left { "left" } else { "right" } })
}

/// Map corner-local coordinates (u to the right of the corner, v down from it) to image coordinates.
fn corner_xy(corner: usize, w: usize, h: usize, u: usize, v: usize) -> (usize, usize) {
    let x = if corner & 1 == 0 { u } else { w - 1 - u };
    let y = if corner & 2 == 0 { v } else { h - 1 - v };
    (x, y)
}

fn corner_rect(corner: usize, w: usize, h: usize, s: f64) -> Rect {
    let s = s as i64;
    let (x0, x1) = if corner & 1 == 0 { (0, s) } else { (w as i64 - s, w as i64) };
    let (y0, y1) = if corner & 2 == 0 { (0, s) } else { (h as i64 - s, h as i64) };
    Rect { x0, y0, x1, y1 }
}

/// Pick a corner and size so the corner square is free of text; `(corner, size, hit_text)`.
fn pick_corner(ctx: &Ctx, rng: &mut Rng, w: usize, h: usize, size: f64) -> (usize, f64, bool) {
    let mut order = [0usize, 1, 2, 3];
    for i in (1..4).rev() {
        order.swap(i, rng.below(i + 1));
    }
    for s in [1.0, 0.8, 0.64, 0.5, 0.4] {
        for &c in &order {
            if ctx.is_free(&corner_rect(c, w, h, size * s), 6) {
                return (c, size * s, false);
            }
        }
    }
    (order[0], size * 0.4, true)
}

pub fn dog_ear(spec: &StageSpec, img: &mut Image, ctx: &mut Ctx) -> Value {
    let mut rng = Rng::new(spec.seed);
    let (w, h) = (img.w, img.h);
    let (corner, s, hit) = pick_corner(ctx, &mut rng, w, h, spec.f("size_px"));
    let si = s as usize;
    let bg = ctx.bg;
    // flap: the folded-over triangle (reflection of the lost corner across the fold line)
    let back = [PAPER_WHITE[0] * 0.97, PAPER_WHITE[1] * 0.96, PAPER_WHITE[2] * 0.93];
    for v in 0..si.min(h) {
        for u in 0..(2 * si).min(w) {
            let (x, y) = corner_xy(corner, w, h, u, v);
            let sum = (u + v) as f64;
            if sum < s {
                let a = (s - sum).min(1.0) as f32;
                img.over(x, y, bg, a);
            } else if u < si && sum < 2.0 * s {
                // flap body, darker next to the fold
                let near = ((sum - s) / (0.35 * s)).min(1.0) as f32;
                let shade = 0.82 + 0.18 * near;
                let c = [back[0] * shade, back[1] * shade, back[2] * shade];
                img.over(x, y, c, 1.0);
            }
        }
    }
    if hit {
        let r = corner_rect(corner, w, h, s);
        ctx.touch_rect("dog_ear", Touch::Damaged, &r);
    }
    json!({ "corner": corner, "size_px": s.round(), "overlaps_text": hit })
}

pub fn torn_corner(spec: &StageSpec, img: &mut Image, ctx: &mut Ctx) -> Value {
    let mut rng = Rng::new(spec.seed);
    let (w, h) = (img.w, img.h);
    let (corner, s, hit) = pick_corner(ctx, &mut rng, w, h, spec.f("size_px"));
    let rough = spec.f("roughness_px");
    let si = s as usize;
    let bg = ctx.bg;
    // jagged boundary: u + v = s + wander(v)
    let mut off = vec![0.0f64; si + 1];
    let mut wv = 0.0;
    for o in off.iter_mut() {
        wv = (wv + rng.range(-1.0, 1.0) * rough * 0.35).clamp(-rough, rough);
        *o = wv;
    }
    for v in 0..si.min(h) {
        let edge = s - v as f64 + off[v];
        let n = edge.max(0.0).ceil() as usize + 2;
        for u in 0..n.min(w) {
            let (x, y) = corner_xy(corner, w, h, u, v);
            let d = edge - u as f64;
            if d >= 1.0 {
                img.over(x, y, bg, 1.0);
            } else if d > -2.5 {
                // torn fibres: a pale fuzzy edge on the paper side
                let a = (d + 0.5).clamp(0.0, 1.0) as f32;
                img.over(x, y, bg, a);
                if d < 0.0 {
                    img.over(x, y, [255.0, 253.0, 248.0], (0.5 * (1.0 + d / 2.5)) as f32);
                }
            }
        }
    }
    if hit {
        let r = corner_rect(corner, w, h, s);
        ctx.touch_rect("torn_corner", Touch::Damaged, &r);
    }
    json!({ "corner": corner, "size_px": s.round(), "overlaps_text": hit })
}

pub fn staples(spec: &StageSpec, img: &mut Image, ctx: &mut Ctx) -> Value {
    let mut rng = Rng::new(spec.seed);
    let kind = spec.s("type").to_string();
    let len = spec.f("length_px") as f32;
    let (w, h) = (img.w, img.h);
    let (corner, s, hit) = pick_corner(ctx, &mut rng, w, h, 190.0);
    let sign_x = if corner & 1 == 0 { 1.0 } else { -1.0 };
    let sign_y = if corner & 2 == 0 { 1.0 } else { -1.0 };
    let at = |u: f32, v: f32| -> (f32, f32) {
        (if sign_x > 0.0 { u } else { w as f32 - u }, if sign_y > 0.0 { v } else { h as f32 - v })
    };
    let (u0, v0) = (rng.range(50.0, 90.0) as f32, rng.range(50.0, 90.0) as f32);
    let ang = (rng.range(-0.75, -0.45)) as f32 * sign_x as f32 * sign_y as f32;
    let (ca, sa) = (ang.cos(), ang.sin());
    let count = if kind == "staple_rust" { 2 } else { 1 };
    for k in 0..count {
        let (cu, cv) = (u0 + k as f32 * 38.0, v0 + k as f32 * 44.0);
        let (p0, p1) = (at(cu - ca * len * 0.5, cv - sa * len * 0.5), at(cu + ca * len * 0.5, cv + sa * len * 0.5));
        if kind == "holes" {
            // the staple was pulled: two small punctures and a shadow
            for p in [p0, p1] {
                disc(img, p.0, p.1, 3.4, [20.0; 3], Blend::Over, |rho| (1.0 - rho * 0.6).clamp(0.0, 1.0));
            }
            continue;
        }
        // soft shadow, steel bar with a bright edge
        segment(img, (p0.0 + 2.0, p0.1 + 3.0), (p1.0 + 2.0, p1.1 + 3.0), 5.0, [0.0; 3], 0.25, Blend::Over);
        segment(img, p0, p1, 4.2, [88.0, 90.0, 96.0], 1.0, Blend::Over);
        segment(img, (p0.0 - 0.8, p0.1 - 0.8), (p1.0 - 0.8, p1.1 - 0.8), 1.2, [190.0, 192.0, 198.0], 0.8, Blend::Over);
        for p in [p0, p1] {
            segment(img, p, (p.0 + 3.0 * sa, p.1 - 3.0 * ca), 3.0, [60.0, 62.0, 66.0], 1.0, Blend::Over);
        }
        if kind == "staple_rust" {
            let mid = at(cu, cv);
            let mut r2 = Rng::new(spec.seed ^ 77);
            disc(img, mid.0, mid.1, 34.0, [150.0, 80.0, 30.0], Blend::Multiply, |rho| {
                (0.45 * (1.0 - rho).max(0.0) * (0.7 + 0.3 * r2.f32())).max(0.0)
            });
        }
    }
    if hit {
        let r = corner_rect(corner, w, h, 190.0);
        ctx.touch_rect("staples", Touch::Damaged, &r);
    }
    json!({ "corner": corner, "type": kind, "overlaps_text": hit, "size_px": s.round() })
}
