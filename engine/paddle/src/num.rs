//! bf16 helpers (bit-level, round-to-nearest-even like Metal and MLX).

pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

pub fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    let round = 0x7fff + ((u >> 16) & 1);
    (u.wrapping_add(round) >> 16) as u16
}

pub fn round_bf16(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}

/// Max absolute and max relative (to the reference's max magnitude) error.
pub fn compare(got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let mut max_abs = 0f32;
    let mut scale = 0f32;
    for (g, w) in got.iter().zip(want) {
        max_abs = max_abs.max((g - w).abs());
        scale = scale.max(w.abs());
    }
    (max_abs, if scale > 0.0 { max_abs / scale } else { max_abs })
}

/// Relative RMS error ||g-w|| / ||w||, minimum and mean per-row cosine similarity.
pub fn rel_rms_cos(got: &[f32], want: &[f32], width: usize) -> (f32, f32, f32) {
    let (mut num, mut den) = (0f64, 0f64);
    let mut min_cos = 1f64;
    let (mut sum_cos, mut rows) = (0f64, 0usize);
    for (g, w) in got.chunks_exact(width).zip(want.chunks_exact(width)) {
        let (mut gw, mut gg, mut ww) = (0f64, 0f64, 0f64);
        for (a, b) in g.iter().zip(w) {
            let (a, b) = (f64::from(*a), f64::from(*b));
            num += (a - b) * (a - b);
            den += b * b;
            gw += a * b;
            gg += a * a;
            ww += b * b;
        }
        if gg > 0.0 && ww > 0.0 {
            let c = gw / (gg.sqrt() * ww.sqrt());
            min_cos = min_cos.min(c);
            sum_cos += c;
            rows += 1;
        }
    }
    ((num / den.max(1e-30)).sqrt() as f32, min_cos as f32, (sum_cos / rows.max(1) as f64) as f32)
}

/// Mean absolute error.
pub fn mean_abs(got: &[f32], want: &[f32]) -> f32 {
    let s: f64 = got.iter().zip(want).map(|(g, w)| f64::from((g - w).abs())).sum();
    (s / got.len().max(1) as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_round_trip_and_rne() {
        for v in [0.0f32, 1.0, -2.5, 3.140625, 1e-3, 65504.0] {
            assert_eq!(round_bf16(round_bf16(v)), round_bf16(v));
        }
        // 1 + 2^-8 is a tie between 1 and 1 + 2^-7: rounds to even (1.0).
        assert_eq!(round_bf16(1.0 + 1.0 / 256.0), 1.0);
        assert_eq!(round_bf16(1.0 + 3.0 / 256.0), 1.0 + 4.0 / 256.0);
    }
}
