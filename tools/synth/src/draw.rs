//! Small rasterisation helpers (anti-aliased strokes and discs) used by the
//! mark, paper and sensor stages. Each call touches only the bounding box of
//! its shape, row by row.

use crate::image::{Image, Rgb};
use crate::rng::Rng;

#[derive(Clone, Copy, Debug)]
pub enum Blend {
    /// Paint `color` over the pixel.
    Over,
    /// Multiply toward `color` (ink laid on paper: darker content stays dark).
    Multiply,
    /// Add `color[0]` to every channel (shading, streaks); `a` scales it.
    Add,
}

#[inline]
fn put(img: &mut Image, x: usize, y: usize, color: Rgb, a: f32, blend: Blend) {
    match blend {
        Blend::Over => img.over(x, y, color, a),
        Blend::Multiply => img.multiply(x, y, color, a),
        Blend::Add => {
            let i = (y * img.w + x) * 3;
            for c in 0..3 {
                img.px[i + c] += color[0] * a;
            }
        }
    }
}

/// Anti-aliased segment of the given stroke width with round ends.
pub fn segment(img: &mut Image, p0: (f32, f32), p1: (f32, f32), width: f32, color: Rgb, alpha: f32, blend: Blend) {
    let r = width * 0.5 + 1.0;
    let x0 = ((p0.0.min(p1.0) - r).floor().max(0.0)) as usize;
    let x1 = ((p0.0.max(p1.0) + r).ceil().min(img.w as f32 - 1.0)).max(0.0) as usize;
    let y0 = ((p0.1.min(p1.1) - r).floor().max(0.0)) as usize;
    let y1 = ((p0.1.max(p1.1) + r).ceil().min(img.h as f32 - 1.0)).max(0.0) as usize;
    let (dx, dy) = (p1.0 - p0.0, p1.1 - p0.1);
    let len2 = (dx * dx + dy * dy).max(1e-6);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let (px, py) = (x as f32 + 0.5 - p0.0, y as f32 + 0.5 - p0.1);
            let t = ((px * dx + py * dy) / len2).clamp(0.0, 1.0);
            let (ex, ey) = (px - t * dx, py - t * dy);
            let d = (ex * ex + ey * ey).sqrt();
            let cov = (width * 0.5 + 0.5 - d).clamp(0.0, 1.0);
            if cov > 0.0 {
                put(img, x, y, color, cov * alpha, blend);
            }
        }
    }
}

/// Polyline as consecutive segments; `width_at(i)` gives the width at vertex i.
pub fn polyline(img: &mut Image, pts: &[(f32, f32)], width: impl Fn(usize) -> f32, color: Rgb, alpha: f32, blend: Blend) {
    for i in 1..pts.len() {
        segment(img, pts[i - 1], pts[i], 0.5 * (width(i - 1) + width(i)), color, alpha, blend);
    }
}

/// Disc whose coverage is `f(distance / radius)` (0 outside radius).
pub fn disc(img: &mut Image, cx: f32, cy: f32, radius: f32, color: Rgb, blend: Blend, mut f: impl FnMut(f32) -> f32) {
    let x0 = ((cx - radius - 1.0).floor().max(0.0)) as usize;
    let x1 = ((cx + radius + 1.0).ceil().min(img.w as f32 - 1.0)).max(0.0) as usize;
    let y0 = ((cy - radius - 1.0).floor().max(0.0)) as usize;
    let y1 = ((cy + radius + 1.0).ceil().min(img.h as f32 - 1.0)).max(0.0) as usize;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let (dx, dy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
            let d = (dx * dx + dy * dy).sqrt();
            if d <= radius + 1.0 {
                let a = f(d / radius);
                if a > 0.0 {
                    put(img, x, y, color, a.min(1.0), blend);
                }
            }
        }
    }
}

/// Catmull-Rom curve through `pts`, `steps` samples per span.
pub fn smooth_path(pts: &[(f32, f32)], steps: usize) -> Vec<(f32, f32)> {
    let n = pts.len();
    let mut out = Vec::with_capacity(n * steps);
    for i in 0..n.saturating_sub(1) {
        let p0 = pts[i.saturating_sub(1)];
        let (p1, p2) = (pts[i], pts[i + 1]);
        let p3 = pts[(i + 2).min(n - 1)];
        for s in 0..steps {
            let t = s as f32 / steps as f32;
            let (t2, t3) = (t * t, t * t * t);
            let f = |a: f32, b: f32, c: f32, d: f32| {
                0.5 * (2.0 * b + (-a + c) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2 + (-a + 3.0 * b - 3.0 * c + d) * t3)
            };
            out.push((f(p0.0, p1.0, p2.0, p3.0), f(p0.1, p1.1, p2.1, p3.1)));
        }
    }
    if let Some(&l) = pts.last() {
        out.push(l);
    }
    out
}

/// A random hand-drawn-looking stroke: a smooth wandering path from `start`.
pub fn wander(rng: &mut Rng, start: (f32, f32), length: f32, heading: f32, wobble: f32) -> Vec<(f32, f32)> {
    let n = (length / 40.0).ceil().max(3.0) as usize;
    let mut pts = vec![start];
    let (mut x, mut y, mut a) = (start.0, start.1, heading);
    for _ in 0..n {
        a += (rng.f32() - 0.5) * 2.0 * wobble;
        x += a.cos() * length / n as f32;
        y += a.sin() * length / n as f32;
        pts.push((x, y));
    }
    smooth_path(&pts, 6)
}
