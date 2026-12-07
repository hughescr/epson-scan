//! Feed geometry: skew, page-wide scale error, feed-speed jitter, translation/crop.
//! Uncovered area shows the scanner platen (`ctx.bg`).

use std::f64::consts::PI;

use serde_json::{Value, json};

use crate::image::{Affine, Image};
use crate::rng::Rng;
use crate::stage::{Ctx, GeoOp, StageSpec};

/// Run `fwd` (source to output) on the image and remember it for line-box tracking.
fn apply_affine(img: &Image, fwd: &Affine, ctx: &mut Ctx) -> Image {
    let out = img.warp_affine(&fwd.inverse(), ctx.bg);
    ctx.geo.push(GeoOp::Affine(fwd.m));
    out
}

pub fn skew(spec: &StageSpec, img: &Image, ctx: &mut Ctx) -> (Image, Value) {
    let a = spec.f("angle_deg") * PI / 180.0;
    let (cx, cy) = (img.w as f64 / 2.0, img.h as f64 / 2.0);
    let (c, s) = (a.cos(), a.sin());
    // p' = centre + R (p - centre)
    let fwd = Affine { m: [c, -s, cx - c * cx + s * cy, s, c, cy - s * cx - c * cy] };
    (apply_affine(img, &fwd, ctx), json!({ "angle_deg": spec.f("angle_deg") }))
}

pub fn scale_error(spec: &StageSpec, img: &Image, ctx: &mut Ctx) -> (Image, Value) {
    let (sx, sy) = (1.0 + spec.f("sx"), 1.0 + spec.f("sy"));
    let (cx, cy) = (img.w as f64 / 2.0, img.h as f64 / 2.0);
    let fwd = Affine { m: [sx, 0.0, cx * (1.0 - sx), 0.0, sy, cy * (1.0 - sy)] };
    (apply_affine(img, &fwd, ctx), json!({ "scale_x": sx, "scale_y": sy }))
}

pub fn feed_jitter(spec: &StageSpec, img: &Image, ctx: &mut Ctx) -> (Image, Value) {
    let mut rng = Rng::new(spec.seed);
    let s = spec.f("max_stretch");
    let l1 = spec.f("wavelength_px");
    let l2 = l1 * rng.range(0.35, 0.55);
    let (p1, p2) = (rng.range(0.0, 2.0 * PI), rng.range(0.0, 2.0 * PI));
    let (a1, a2) = (0.7 * s * l1 / (2.0 * PI), 0.3 * s * l2 / (2.0 * PI));
    let disp: Vec<f32> = (0..img.h)
        .map(|y| {
            let y = y as f64;
            (a1 * (2.0 * PI * y / l1 + p1).sin() + a2 * (2.0 * PI * y / l2 + p2).sin()) as f32
        })
        .collect();
    let peak = disp.iter().fold(0.0f32, |m, d| m.max(d.abs()));
    let out = img.warp_rows(&disp, ctx.bg);
    ctx.geo.push(GeoOp::Rows(disp));
    (out, json!({ "wavelength2_px": l2, "peak_shift_px": f64::from(peak) }))
}

pub fn translate_crop(spec: &StageSpec, img: &Image, ctx: &mut Ctx) -> (Image, Value) {
    let (mut dx, mut dy) = (spec.f("dx_px"), spec.f("dy_px"));
    let mut clamped = false;
    if !spec.b("allow_cut") {
        // Keep every truth line on the page: limit the shift to the free margin on the side it moves toward.
        let b = ctx.page.text_bounds();
        let b = ctx.forward_rect(&b);
        let (w, h) = (img.w as f64, img.h as f64);
        let room = |toward_positive: bool, lo: i64, hi: i64, size: f64| -> f64 {
            let r = if toward_positive { size - hi as f64 } else { lo as f64 };
            (r - 6.0).max(0.0)
        };
        let (ox, oy) = (dx, dy);
        dx = dx.signum() * dx.abs().min(room(dx > 0.0, b.x0, b.x1, w));
        dy = dy.signum() * dy.abs().min(room(dy > 0.0, b.y0, b.y1, h));
        clamped = ox != dx || oy != dy;
    }
    let fwd = Affine { m: [1.0, 0.0, dx, 0.0, 1.0, dy] };
    (apply_affine(img, &fwd, ctx), json!({ "dx_px": dx, "dy_px": dy, "clamped_to_margin": clamped }))
}
