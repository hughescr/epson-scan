//! Parameter ranges per stage and severity, and the seeded draw of a spec
//! from them. The table is the single place the ranges live: the planner
//! draws from it and `synth stages` prints it.

use serde_json::{Map, Value, json};

use crate::rng::{Rng, derive};
use crate::stage::{Kind, Severity, StageSpec};

#[derive(Clone, Copy, Debug)]
pub enum Fmt {
    /// Uniform in the range.
    Float,
    /// Uniform in the range, rounded to an integer.
    Int,
    /// Uniform in the range, then a random sign.
    Signed,
}

pub type Row = (&'static str, Fmt, [(f64, f64); 3]);

const fn r(lo: f64, hi: f64) -> (f64, f64) {
    (lo, hi)
}

/// Numeric parameters of a stage: name, how drawn, (mild, typical, harsh) ranges, units in the doc of each stage.
pub fn table(kind: Kind) -> Vec<Row> {
    use Fmt::{Float, Int, Signed};
    match kind {
        // geometry
        Kind::Skew => vec![("angle_deg", Signed, [r(0.3, 0.8), r(0.8, 1.8), r(1.8, 3.0)])],
        Kind::TranslateCrop => vec![
            ("dx_px", Signed, [r(8.0, 25.0), r(25.0, 60.0), r(60.0, 120.0)]),
            ("dy_px", Signed, [r(8.0, 25.0), r(25.0, 60.0), r(60.0, 120.0)]),
        ],
        Kind::FeedJitter => vec![
            ("max_stretch", Float, [r(0.003, 0.008), r(0.008, 0.018), r(0.018, 0.035)]),
            ("wavelength_px", Float, [r(700.0, 1500.0), r(500.0, 1200.0), r(400.0, 900.0)]),
        ],
        Kind::ScaleError => vec![
            ("sx", Signed, [r(0.002, 0.005), r(0.005, 0.012), r(0.012, 0.025)]),
            ("sy", Signed, [r(0.002, 0.005), r(0.005, 0.012), r(0.012, 0.025)]),
        ],
        // sensor and optics
        Kind::Defocus => vec![("sigma_px", Float, [r(0.6, 0.9), r(0.9, 1.4), r(1.4, 2.2)])],
        Kind::MotionBlur => vec![("length_px", Int, [r(2.0, 3.0), r(4.0, 6.0), r(7.0, 11.0)])],
        Kind::SensorNoise => vec![("sigma", Float, [r(2.0, 4.0), r(4.0, 8.0), r(8.0, 16.0)])],
        Kind::Streaks => vec![
            ("count", Int, [r(1.0, 2.0), r(3.0, 6.0), r(7.0, 14.0)]),
            ("width_px", Float, [r(1.0, 2.0), r(1.0, 3.0), r(2.0, 4.0)]),
            ("strength", Float, [r(25.0, 60.0), r(40.0, 100.0), r(80.0, 180.0)]),
        ],
        Kind::Banding => vec![
            ("amplitude", Float, [r(0.01, 0.02), r(0.02, 0.05), r(0.05, 0.10)]),
            ("period_px", Float, [r(60.0, 120.0), r(30.0, 90.0), r(20.0, 60.0)]),
        ],
        Kind::EdgeShadow => vec![
            ("width_px", Float, [r(25.0, 45.0), r(45.0, 90.0), r(90.0, 170.0)]),
            ("strength", Float, [r(0.08, 0.15), r(0.15, 0.30), r(0.30, 0.50)]),
        ],
        Kind::UnevenIllumination => vec![("amplitude", Float, [r(0.03, 0.06), r(0.06, 0.12), r(0.12, 0.22)])],
        // paper
        Kind::Tint => vec![("strength", Float, [r(0.15, 0.30), r(0.35, 0.60), r(0.65, 0.95)])],
        Kind::FibreTexture => vec![
            ("amplitude", Float, [r(2.0, 3.0), r(4.0, 7.0), r(8.0, 14.0)]),
            ("fibres_per_mpx", Float, [r(150.0, 300.0), r(300.0, 600.0), r(600.0, 1200.0)]),
        ],
        Kind::ShowThrough => vec![
            ("strength", Float, [r(0.04, 0.07), r(0.07, 0.14), r(0.14, 0.25)]),
            ("blur_px", Float, [r(1.0, 1.6), r(1.0, 1.6), r(1.0, 1.6)]),
            ("offset_px", Float, [r(2.0, 12.0), r(2.0, 12.0), r(2.0, 12.0)]),
        ],
        Kind::FoldCrease => vec![
            ("horizontal", Int, [r(1.0, 1.0), r(2.0, 2.0), r(2.0, 2.0)]),
            ("vertical", Int, [r(0.0, 0.0), r(0.0, 0.0), r(1.0, 1.0)]),
            ("darkness", Float, [r(0.06, 0.10), r(0.10, 0.20), r(0.20, 0.35)]),
            ("width_px", Float, [r(3.0, 5.0), r(4.0, 7.0), r(6.0, 10.0)]),
            ("distortion_px", Float, [r(0.5, 1.5), r(1.5, 3.0), r(3.0, 6.0)]),
        ],
        Kind::Wrinkles => vec![
            ("count", Int, [r(3.0, 5.0), r(6.0, 12.0), r(14.0, 24.0)]),
            ("amplitude", Float, [r(6.0, 10.0), r(10.0, 20.0), r(20.0, 35.0)]),
            ("length_px", Float, [r(250.0, 600.0), r(300.0, 900.0), r(400.0, 1200.0)]),
        ],
        Kind::PunchHoles => vec![
            ("count", Int, [r(2.0, 2.0), r(3.0, 3.0), r(3.0, 3.0)]),
            ("radius_px", Float, [r(30.0, 34.0), r(34.0, 40.0), r(40.0, 50.0)]),
        ],
        Kind::Staples => vec![("length_px", Float, [r(26.0, 32.0), r(28.0, 34.0), r(30.0, 38.0)])],
        Kind::DogEar => vec![("size_px", Float, [r(40.0, 70.0), r(80.0, 140.0), r(150.0, 230.0)])],
        Kind::TornCorner => vec![
            ("size_px", Float, [r(40.0, 70.0), r(80.0, 140.0), r(150.0, 220.0)]),
            ("roughness_px", Float, [r(3.0, 6.0), r(6.0, 12.0), r(12.0, 22.0)]),
        ],
        Kind::Stains => vec![
            ("count", Int, [r(1.0, 1.0), r(2.0, 2.0), r(3.0, 3.0)]),
            ("radius_px", Float, [r(40.0, 70.0), r(70.0, 140.0), r(140.0, 260.0)]),
            ("opacity", Float, [r(0.15, 0.30), r(0.25, 0.45), r(0.40, 0.70)]),
        ],
        // ink and print
        Kind::Fade => vec![("contrast", Float, [r(0.75, 0.90), r(0.50, 0.70), r(0.28, 0.42)])],
        Kind::InkBleed => vec![
            ("passes", Int, [r(1.0, 1.0), r(1.0, 1.0), r(2.0, 2.0)]),
            ("blend", Float, [r(0.35, 0.50), r(0.70, 0.90), r(1.0, 1.0)]),
        ],
        Kind::BrokenStrokes => vec![
            ("sigma_px", Float, [r(0.6, 0.8), r(0.8, 1.0), r(1.0, 1.3)]),
            ("black_point", Float, [r(50.0, 60.0), r(70.0, 80.0), r(90.0, 100.0)]),
            ("white_point", Float, [r(215.0, 225.0), r(185.0, 200.0), r(160.0, 175.0)]),
        ],
        Kind::TonerSpeckle => vec![
            ("per_mpx", Float, [r(15.0, 30.0), r(60.0, 120.0), r(200.0, 400.0)]),
            ("radius_px", Float, [r(0.6, 1.0), r(0.6, 1.4), r(0.8, 2.0)]),
        ],
        Kind::SaltPepper => vec![("density", Float, [r(0.0003, 0.0008), r(0.001, 0.003), r(0.004, 0.008)])],
        Kind::ThermalFade => vec![
            ("contrast", Float, [r(0.85, 0.95), r(0.60, 0.80), r(0.40, 0.60)]),
            ("bands", Int, [r(3.0, 5.0), r(6.0, 12.0), r(12.0, 24.0)]),
            ("band_loss", Float, [r(0.10, 0.20), r(0.20, 0.40), r(0.40, 0.60)]),
        ],
        Kind::DotMatrix => vec![
            ("pitch_px", Int, [r(3.0, 3.0), r(4.0, 4.0), r(5.0, 5.0)]),
            ("dot_fill", Float, [r(0.60, 0.70), r(0.55, 0.65), r(0.50, 0.60)]),
        ],
        Kind::HalftoneBg => vec![
            ("panels", Int, [r(1.0, 1.0), r(2.0, 2.0), r(3.0, 3.0)]),
            ("darkness", Float, [r(0.05, 0.08), r(0.10, 0.16), r(0.18, 0.28)]),
            ("period_px", Float, [r(6.0, 8.0), r(7.0, 10.0), r(8.0, 12.0)]),
        ],
        // marks over text
        Kind::Highlighter => vec![
            ("lines", Int, [r(1.0, 1.0), r(2.0, 3.0), r(4.0, 6.0)]),
            ("strength", Float, [r(0.55, 0.75), r(0.70, 0.90), r(0.85, 1.0)]),
            ("coverage", Float, [r(0.35, 0.60), r(0.50, 0.90), r(0.80, 1.0)]),
        ],
        Kind::PenMarks => vec![
            ("underlines", Int, [r(1.0, 2.0), r(2.0, 4.0), r(4.0, 8.0)]),
            ("strikes", Int, [r(0.0, 0.0), r(1.0, 1.0), r(2.0, 3.0)]),
            ("width_px", Float, [r(3.0, 4.0), r(3.0, 5.0), r(4.0, 7.0)]),
        ],
        Kind::RubberStamp => vec![
            ("scale", Float, [r(0.8, 1.0), r(1.0, 1.4), r(1.3, 1.8)]),
            ("opacity", Float, [r(0.55, 0.70), r(0.70, 0.85), r(0.85, 1.0)]),
        ],
        Kind::Scribble => vec![
            ("strokes", Int, [r(1.0, 2.0), r(3.0, 5.0), r(6.0, 10.0)]),
            ("length_px", Float, [r(150.0, 350.0), r(250.0, 500.0), r(400.0, 800.0)]),
            ("width_px", Float, [r(2.0, 3.0), r(2.0, 4.0), r(3.0, 5.0)]),
        ],
        // encoding
        Kind::ResampleDpi => vec![("dpi", Int, [r(200.0, 200.0), r(150.0, 150.0), r(100.0, 100.0)])],
        Kind::ColourMode => vec![("threshold", Int, [r(0.0, 0.0), r(165.0, 165.0), r(105.0, 105.0)])],
        Kind::JpegQuality => vec![("quality", Int, [r(85.0, 85.0), r(60.0, 60.0), r(30.0, 30.0)])],
        // orientation: no severity, nothing drawn (see `plan_orient_stage`)
        Kind::RotateBlock | Kind::Turn90 | Kind::Turn180 | Kind::Turn270 | Kind::ExifOrientation => Vec::new(),
    }
}

/// An orientation stage: no severity and no drawn range. `turn_cw` is the clockwise turn of a `rotate_block`
/// (90 or 270), `tag` the EXIF value of an `exif_orientation` (1..=8).
pub fn plan_orient_stage(kind: Kind, seed: u64, param: Option<u16>) -> StageSpec {
    let mut params = Map::new();
    match kind {
        Kind::RotateBlock => {
            params.insert("turn_cw".into(), json!(param.expect("rotate_block needs turn_cw")));
        }
        Kind::ExifOrientation => {
            params.insert("tag".into(), json!(param.expect("exif_orientation needs tag")));
        }
        _ => {}
    }
    StageSpec { kind, severity: Severity::Typical, seed, params }
}

/// Draw a spec: every table row from its range for `severity`, plus the non-numeric choices.
pub fn plan_stage(kind: Kind, severity: Severity, seed: u64) -> StageSpec {
    let mut rng = Rng::new(derive(seed, "params"));
    let mut params = Map::new();
    for &(name, fmt, ranges) in &table(kind) {
        let (lo, hi) = ranges[severity.index()];
        let v = rng.range(lo, hi);
        let v = match fmt {
            Fmt::Float => json!(round4(v)),
            Fmt::Int => json!(v.round() as i64),
            Fmt::Signed => json!(round4(v * rng.sign())),
        };
        params.insert(name.to_string(), v);
    }
    match kind {
        Kind::SensorNoise => {
            params.insert("mode".into(), json!(if rng.chance(0.5) { "gray" } else { "per_channel" }));
        }
        Kind::TranslateCrop => {
            params.insert("allow_cut".into(), json!(false));
        }
        Kind::Stains => {
            // The harshest setting lets the first stain land on text, to exercise damage recording.
            params.insert("over_text".into(), json!(severity == Severity::Harsh));
        }
        Kind::Staples => {
            let t = ["holes", "staple", "staple_rust"][severity.index()];
            params.insert("type".into(), json!(t));
        }
        Kind::ColourMode => {
            let m = if severity == Severity::Mild { "gray" } else { "bw" };
            params.insert("mode".into(), json!(m));
        }
        _ => {}
    }
    StageSpec { kind, severity, seed, params }
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

/// Non-numeric parameters worth listing next to the table.
pub fn extra_notes(kind: Kind) -> &'static str {
    match kind {
        Kind::SensorNoise => "mode: gray | per_channel (random)",
        Kind::TranslateCrop => "allow_cut=false: shift is clamped so no truth line leaves the page",
        Kind::Stains => "over_text=true only at harsh (first stain lands on text; lines recorded damaged)",
        Kind::Staples => "type: holes (mild) | staple (typical) | staple_rust (harsh)",
        Kind::ColourMode => "mode: gray (mild) | bw (typical, harsh), threshold on luma",
        Kind::RotateBlock => "orientation stage, no severity: turn_cw 90 | 270 turns one block of lines in place",
        Kind::Turn90 | Kind::Turn180 | Kind::Turn270 => "orientation stage, no severity: the whole page turned clockwise",
        Kind::ExifOrientation => {
            "orientation stage, no severity: tag 1..8, stored pixels = upright page under the inverse of the tag"
        }
        _ => "",
    }
}

/// JSON of the table, for `synth stages --json`.
pub fn table_json() -> Value {
    let mut o = Map::new();
    for &k in Kind::EVERY {
        let rows: Vec<Value> = table(k)
            .iter()
            .map(|&(n, f, rg)| {
                json!({ "param": n, "draw": format!("{f:?}"), "mild": [rg[0].0, rg[0].1], "typical": [rg[1].0, rg[1].1], "harsh": [rg[2].0, rg[2].1] })
            })
            .collect();
        o.insert(k.name().to_string(), json!({ "group": k.group().name(), "params": rows, "notes": extra_notes(k) }));
    }
    Value::Object(o)
}
