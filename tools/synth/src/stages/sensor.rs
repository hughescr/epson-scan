//! Sensor and optics: defocus, motion blur along the feed axis, noise,
//! dust streaks, banding, edge shadow, uneven illumination.
//! The feed axis is vertical: streaks run along it, motion blur and banding act on rows.

use std::f64::consts::PI;

use serde_json::{Value, json};

use crate::image::Image;
use crate::rng::Rng;
use crate::stage::StageSpec;

pub fn defocus(spec: &StageSpec, img: &mut Image) -> Value {
    img.gaussian(spec.f("sigma_px") as f32);
    json!({})
}

pub fn motion_blur(spec: &StageSpec, img: &mut Image) -> Value {
    img.box_v(spec.i("length_px") as usize);
    json!({})
}

pub fn sensor_noise(spec: &StageSpec, img: &mut Image) -> Value {
    let mut rng = Rng::new(spec.seed);
    let sigma = spec.f("sigma") as f32;
    let gray = spec.s("mode") == "gray";
    for px in img.px.chunks_exact_mut(3) {
        if gray {
            let n = rng.gauss() * sigma;
            px[0] += n;
            px[1] += n;
            px[2] += n;
        } else {
            px[0] += rng.gauss() * sigma;
            px[1] += rng.gauss() * sigma;
            px[2] += rng.gauss() * sigma;
        }
    }
    json!({})
}

/// Thin full-height lines along the feed direction: dust or scratches on the sensor glass.
pub fn streaks(spec: &StageSpec, img: &mut Image) -> Value {
    let mut rng = Rng::new(spec.seed);
    let n = spec.i("count") as usize;
    let (w, h) = (img.w, img.h);
    struct Streak {
        x: f64,
        drift: f64,
        width: f32,
        amp: f32,
        phase: f64,
    }
    let list: Vec<Streak> = (0..n)
        .map(|_| {
            let dark = rng.chance(0.7);
            let amp = spec.f("strength") as f32 * rng.range(0.6, 1.0) as f32;
            Streak {
                x: rng.range(8.0, w as f64 - 8.0),
                drift: rng.range(-1.5, 1.5),
                width: (spec.f("width_px") * rng.range(0.7, 1.2)) as f32,
                amp: if dark { -amp } else { amp * 0.6 },
                phase: rng.range(0.0, 2.0 * PI),
            }
        })
        .collect();
    for y in 0..h {
        let t = y as f64 / h as f64;
        let row = img.row_mut(y);
        for s in &list {
            // slow wobble plus a slight lean over the page height
            let xc = s.x + s.drift * (t * 2.0 - 1.0) + 0.4 * (t * 9.0 + s.phase).sin();
            let flicker = 0.85 + 0.15 * (t * 37.0 + s.phase).sin() as f32;
            let half = s.width * 0.5 + 0.5;
            let x0 = ((xc - f64::from(half)).floor().max(0.0)) as usize;
            let x1 = ((xc + f64::from(half)).ceil().min(w as f64 - 1.0)) as usize;
            for x in x0..=x1 {
                let d = (x as f64 + 0.5 - xc).abs() as f32;
                let cov = (s.width * 0.5 + 0.5 - d).clamp(0.0, 1.0);
                for c in 0..3 {
                    row[x * 3 + c] += s.amp * cov * flicker;
                }
            }
        }
    }
    json!({ "columns": list.iter().map(|s| s.x.round()).collect::<Vec<_>>(), "dark": list.iter().filter(|s| s.amp < 0.0).count() })
}

/// Row-wise gain bands (lamp or drive-speed ripple along the feed axis).
pub fn banding(spec: &StageSpec, img: &mut Image) -> Value {
    let mut rng = Rng::new(spec.seed);
    let a = spec.f("amplitude");
    let period = spec.f("period_px");
    let phase = rng.range(0.0, 2.0 * PI);
    // random per-band level, linearly interpolated, so bands are uneven
    let nb = (img.h as f64 / (period * 0.5)).ceil() as usize + 2;
    let levels: Vec<f64> = (0..nb).map(|_| rng.range(-1.0, 1.0)).collect();
    let gain: Vec<f32> = (0..img.h)
        .map(|y| {
            let u = y as f64 / (period * 0.5);
            let (i, f) = (u.floor() as usize, u - u.floor());
            let noise = levels[i] * (1.0 - f) + levels[i + 1] * f;
            (1.0 + a * (0.6 * (2.0 * PI * y as f64 / period + phase).sin() + 0.4 * noise)) as f32
        })
        .collect();
    img.gain_rows(&gain);
    json!({ "period_px": period })
}

pub fn edge_shadow(spec: &StageSpec, img: &mut Image) -> Value {
    let mut rng = Rng::new(spec.seed);
    let (wd, st) = (spec.f("width_px") as f32, spec.f("strength") as f32);
    // which sides darken: left and right always lean on the feed rollers; top and bottom by chance
    let sides = [rng.chance(0.9), rng.chance(0.9), rng.chance(0.5), rng.chance(0.5)];
    let fall = |d: f32| -> f32 {
        let t = (1.0 - d / wd).max(0.0);
        t * t
    };
    let sx: Vec<f32> = (0..img.w)
        .map(|x| {
            let (l, r) = (x as f32 + 0.5, (img.w - x) as f32 - 0.5);
            st * (if sides[0] { fall(l) } else { 0.0 } + if sides[1] { fall(r) } else { 0.0 })
        })
        .collect();
    let sy: Vec<f32> = (0..img.h)
        .map(|y| {
            let (t, b) = (y as f32 + 0.5, (img.h - y) as f32 - 0.5);
            st * (if sides[2] { fall(t) } else { 0.0 } + if sides[3] { fall(b) } else { 0.0 })
        })
        .collect();
    for y in 0..img.h {
        let row = img.row_mut(y);
        for (x, px) in row.chunks_exact_mut(3).enumerate() {
            let g = (1.0 - sx[x] - sy[y]).max(0.1);
            px[0] *= g;
            px[1] *= g;
            px[2] *= g;
        }
    }
    json!({ "sides_left_right_top_bottom": sides })
}

/// Smooth multiplicative field: lamp falloff along the sensor, uneven pressure along the feed.
pub fn uneven_illumination(spec: &StageSpec, img: &mut Image) -> Value {
    let mut rng = Rng::new(spec.seed);
    let a = spec.f("amplitude") as f32;
    let wave = |rng: &mut Rng| -> (f64, f64, f64, f64) {
        (rng.range(0.3, 1.1), rng.range(0.0, 2.0 * PI), rng.range(0.3, 1.1), rng.range(0.0, 2.0 * PI))
    };
    let (fx1, px1, fx2, px2) = wave(&mut rng);
    let (fy1, py1, fy2, py2) = wave(&mut rng);
    let ux: Vec<f32> = (0..img.w)
        .map(|x| {
            let t = x as f64 / img.w as f64;
            (0.6 * (2.0 * PI * fx1 * t + px1).sin() + 0.4 * (2.0 * PI * fx2 * t + px2).sin()) as f32
        })
        .collect();
    let vy: Vec<f32> = (0..img.h)
        .map(|y| {
            let t = y as f64 / img.h as f64;
            (0.6 * (2.0 * PI * fy1 * t + py1).sin() + 0.4 * (2.0 * PI * fy2 * t + py2).sin()) as f32
        })
        .collect();
    for y in 0..img.h {
        let v = vy[y];
        let row = img.row_mut(y);
        for (x, px) in row.chunks_exact_mut(3).enumerate() {
            // never brighter than the paper: the field only darkens, as shading does
            let g = 1.0 + a * (0.5 * ux[x] + 0.3 * v + 0.2 * ux[x] * v) * 0.5 - a * 0.5;
            px[0] *= g;
            px[1] *= g;
            px[2] *= g;
        }
    }
    json!({})
}
