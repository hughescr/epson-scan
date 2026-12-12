//! Stage vocabulary: kinds, severities, specs (what a manifest records) and
//! the context a stage runs in.
//!
//! A [`StageSpec`] is the whole truth about one stage: kind, severity label,
//! seed and the drawn parameters. [`crate::apply::render`] is a pure function of
//! (spec, image, page, scanner background), so a manifest replays exactly.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{Map, Value, json};

use crate::image::Rgb;
use crate::page::{Page, Rect};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Severity {
    Mild,
    Typical,
    Harsh,
}

impl Severity {
    pub const ALL: [Severity; 3] = [Severity::Mild, Severity::Typical, Severity::Harsh];

    pub fn name(self) -> &'static str {
        match self {
            Severity::Mild => "mild",
            Severity::Typical => "typical",
            Severity::Harsh => "harsh",
        }
    }

    pub fn from_name(s: &str) -> Option<Severity> {
        Severity::ALL.into_iter().find(|v| v.name() == s)
    }

    pub fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Group {
    Ink,
    Marks,
    Paper,
    Geometry,
    Sensor,
    Encoding,
    /// Turned pages: whole-page turns, a turned block, the stored orientation under an EXIF tag.
    Orientation,
}

impl Group {
    pub fn name(self) -> &'static str {
        match self {
            Group::Ink => "ink",
            Group::Marks => "marks",
            Group::Paper => "paper",
            Group::Geometry => "geometry",
            Group::Sensor => "sensor",
            Group::Encoding => "encoding",
            Group::Orientation => "orientation",
        }
    }
}

/// The stage kinds in two lists: the defect stages (`Kind::ALL`: single-defect variants at three severities, the
/// pool of the random mixes) and the orientation stages (`Kind::ORIENTATION`: their own variant types, never part
/// of a mix). Adding a defect stage changes every seeded draw that walks `ALL`; orientation stages touch none.
macro_rules! kinds {
    ($($v:ident = $name:literal, $group:ident, $rank:literal;)* @ $($ov:ident = $oname:literal, $ogroup:ident, $orank:literal;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum Kind { $($v,)* $($ov),* }
        impl Kind {
            /// The defect stages, in the order the set enumerates them.
            pub const ALL: &'static [Kind] = &[$(Kind::$v),*];
            /// The orientation stages.
            pub const ORIENTATION: &'static [Kind] = &[$(Kind::$ov),*];
            /// Every stage kind.
            pub const EVERY: &'static [Kind] = &[$(Kind::$v,)* $(Kind::$ov),*];
            pub fn name(self) -> &'static str { match self { $(Kind::$v => $name,)* $(Kind::$ov => $oname),* } }
            pub fn group(self) -> Group { match self { $(Kind::$v => Group::$group,)* $(Kind::$ov => Group::$ogroup),* } }
            /// Position in the physical order a page goes through: print, marks, paper, feed, sensor, file.
            pub fn rank(self) -> u32 { match self { $(Kind::$v => $rank,)* $(Kind::$ov => $orank),* } }
            pub fn from_name(s: &str) -> Option<Kind> {
                match s { $($name => Some(Kind::$v),)* $($oname => Some(Kind::$ov),)* _ => None }
            }
        }
    };
}

kinds! {
    Fade = "fade", Ink, 10;
    InkBleed = "ink_bleed", Ink, 11;
    BrokenStrokes = "broken_strokes", Ink, 12;
    ThermalFade = "thermal_fade", Ink, 13;
    DotMatrix = "dot_matrix", Ink, 14;
    HalftoneBg = "halftone_bg", Ink, 15;
    TonerSpeckle = "toner_speckle", Ink, 16;
    SaltPepper = "salt_pepper", Ink, 17;
    Highlighter = "highlighter", Marks, 20;
    PenMarks = "pen_marks", Marks, 21;
    RubberStamp = "rubber_stamp", Marks, 22;
    Scribble = "scribble", Marks, 23;
    Tint = "tint", Paper, 30;
    FibreTexture = "fibre_texture", Paper, 31;
    ShowThrough = "show_through", Paper, 32;
    Stains = "stains", Paper, 33;
    FoldCrease = "fold_crease", Paper, 34;
    Wrinkles = "wrinkles", Paper, 35;
    PunchHoles = "punch_holes", Paper, 36;
    Staples = "staples", Paper, 37;
    DogEar = "dog_ear", Paper, 38;
    TornCorner = "torn_corner", Paper, 39;
    Skew = "skew", Geometry, 40;
    ScaleError = "scale_error", Geometry, 41;
    FeedJitter = "feed_jitter", Geometry, 42;
    TranslateCrop = "translate_crop", Geometry, 43;
    Defocus = "defocus", Sensor, 50;
    MotionBlur = "motion_blur", Sensor, 51;
    UnevenIllumination = "uneven_illumination", Sensor, 52;
    EdgeShadow = "edge_shadow", Sensor, 53;
    Banding = "banding", Sensor, 54;
    Streaks = "streaks", Sensor, 55;
    SensorNoise = "sensor_noise", Sensor, 56;
    ResampleDpi = "resample_dpi", Encoding, 60;
    ColourMode = "colour_mode", Encoding, 61;
    JpegQuality = "jpeg_quality", Encoding, 62;
    @
    // A block of the printed page is turned in place: part of the document, before anything else happens to it.
    RotateBlock = "rotate_block", Orientation, 5;
    // A page fed turned reaches the sensor turned: after the feed geometry, before the sensor.
    Turn90 = "turn_90", Orientation, 44;
    Turn180 = "turn_180", Orientation, 44;
    Turn270 = "turn_270", Orientation, 44;
    ExifOrientation = "exif_orientation", Orientation, 44;
}

/// One stage as recorded in a manifest.
#[derive(Clone, Debug)]
pub struct StageSpec {
    pub kind: Kind,
    /// The severity the parameters were drawn from (a label; `params` is what counts).
    pub severity: Severity,
    pub seed: u64,
    pub params: Map<String, Value>,
}

impl StageSpec {
    /// Orientation stages have no severity: their manifests say `null`.
    pub fn to_json(&self) -> Value {
        let severity = (self.kind.group() != Group::Orientation).then(|| self.severity.name());
        json!({ "stage": self.kind.name(), "group": self.kind.group().name(), "severity": severity,
                "seed": self.seed.to_string(), "params": Value::Object(self.params.clone()) })
    }

    pub fn from_json(v: &Value) -> Result<StageSpec, String> {
        let name = v["stage"].as_str().ok_or("stage name")?;
        let kind = Kind::from_name(name).ok_or_else(|| format!("unknown stage {name}"))?;
        let severity = if kind.group() == Group::Orientation {
            Severity::Typical
        } else {
            Severity::from_name(v["severity"].as_str().ok_or("severity")?).ok_or("bad severity")?
        };
        let seed = v["seed"].as_str().ok_or("seed")?.parse::<u64>().map_err(|e| e.to_string())?;
        let params = v["params"].as_object().ok_or("params")?.clone();
        Ok(StageSpec { kind, severity, seed, params })
    }

    pub fn f(&self, key: &str) -> f64 {
        self.params.get(key).and_then(Value::as_f64).unwrap_or_else(|| panic!("{}: missing number {key}", self.kind.name()))
    }

    pub fn i(&self, key: &str) -> i64 {
        self.params.get(key).and_then(Value::as_i64).unwrap_or_else(|| panic!("{}: missing integer {key}", self.kind.name()))
    }

    pub fn s(&self, key: &str) -> &str {
        self.params.get(key).and_then(Value::as_str).unwrap_or_else(|| panic!("{}: missing text {key}", self.kind.name()))
    }

    pub fn b(&self, key: &str) -> bool {
        self.params.get(key).and_then(Value::as_bool).unwrap_or_else(|| panic!("{}: missing flag {key}", self.kind.name()))
    }
}

/// How a content-affecting stage touched a truth line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Touch {
    /// Pixels of the line are lost or covered (cropped away, stained over, punched): drop the line from scoring.
    Damaged,
    /// A mark crosses or sits on the line but the text is still there (highlighter, pen, stamp edge, halftone panel).
    Overlapped,
}

/// Scanner platen colours seen at page edges and through holes.
pub fn background(name: &str) -> Rgb {
    match name {
        "white" => [240.0, 241.0, 243.0],
        _ => [30.0, 30.0, 32.0],
    }
}

/// A geometry step the page went through, kept to follow line boxes into the output.
#[derive(Clone, Debug)]
pub enum GeoOp {
    /// Source-to-output map (row-major 2x3) from the source side of `Affine::inverse`.
    Affine([f64; 6]),
    /// Output row `y` reads source row `y + disp[y]`.
    Rows(Vec<f32>),
    /// Uniform resample by this factor.
    Scale(f64),
}

/// Output file settings that the encoding stages change.
#[derive(Clone, Debug)]
pub struct Output {
    pub quality: u8,
    /// "colour", "gray" or "bw".
    pub mode: &'static str,
    pub threshold: u8,
    pub dpi: u32,
    /// EXIF orientation tag to write into the JPEG (APP1), if any.
    pub exif_orientation: Option<u8>,
}

impl Default for Output {
    fn default() -> Self {
        Self { quality: 92, mode: "colour", threshold: 0, dpi: 300, exif_orientation: None }
    }
}

/// A block of consecutive truth lines turned in place on an otherwise upright page.
#[derive(Clone, Debug)]
pub struct RotatedBlock {
    /// Truth line indices, ascending.
    pub lines: Vec<usize>,
    /// Clockwise degrees the block was turned (90 or 270).
    pub turn_cw: u16,
    /// The block's area on the clean page (blanked) and where its turned image went, both in page pixels.
    pub from: Rect,
    pub to: Rect,
}

/// Everything a stage can read or record besides the pixels.
pub struct Ctx<'a> {
    pub page: &'a Page,
    pub pages: &'a BTreeMap<String, Arc<Page>>,
    /// Platen colour at page edges and in holes.
    pub bg: Rgb,
    pub geo: Vec<GeoOp>,
    pub damaged: BTreeMap<usize, Vec<String>>,
    pub overlapped: BTreeMap<usize, Vec<String>>,
    /// Text a stage added that is not in the truth (stamp wording).
    pub inserted: Vec<String>,
    pub out: Output,
    /// Truth lines a stage moved: their box on the page after that stage (clean-page frame, before later geometry).
    pub moved: BTreeMap<usize, Rect>,
    pub rotated: Option<RotatedBlock>,
}

impl<'a> Ctx<'a> {
    pub fn new(page: &'a Page, pages: &'a BTreeMap<String, Arc<Page>>, bg: Rgb) -> Self {
        Self {
            page,
            pages,
            bg,
            geo: Vec::new(),
            damaged: BTreeMap::new(),
            overlapped: BTreeMap::new(),
            inserted: Vec::new(),
            out: Output::default(),
            moved: BTreeMap::new(),
            rotated: None,
        }
    }

    /// True if no truth line lies within `margin` pixels of `r` (in clean-page coordinates).
    pub fn is_free(&self, r: &Rect, margin: i64) -> bool {
        let q = r.inflate(margin);
        !self.page.boxes.iter().any(|b| b.intersects(&q))
    }

    /// Record every truth line whose box meets `r`.
    pub fn touch_rect(&mut self, stage: &str, how: Touch, r: &Rect) {
        for (i, b) in self.page.boxes.iter().enumerate() {
            if b.intersects(r) {
                self.note(stage, how, i);
            }
        }
    }

    /// Record every truth line whose box meets the disc.
    pub fn touch_disc(&mut self, stage: &str, how: Touch, cx: f64, cy: f64, radius: f64) {
        for (i, b) in self.page.boxes.iter().enumerate() {
            let nx = cx.clamp(b.x0 as f64, b.x1 as f64);
            let ny = cy.clamp(b.y0 as f64, b.y1 as f64);
            if (nx - cx).hypot(ny - cy) <= radius {
                self.note(stage, how, i);
            }
        }
    }

    /// Record every truth line whose box the polyline (stroke width `width`) crosses.
    pub fn touch_poly(&mut self, stage: &str, how: Touch, pts: &[(f32, f32)], width: f64) {
        for i in self.poly_hits(pts, width) {
            self.note(stage, how, i);
        }
    }

    /// Indices of the truth lines a polyline of stroke width `width` crosses.
    pub fn poly_hits(&self, pts: &[(f32, f32)], width: f64) -> Vec<usize> {
        let pad = (width / 2.0).ceil() as i64;
        self.page
            .boxes
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                let r = b.inflate(pad);
                pts.windows(2).any(|s| seg_hits_rect(s[0], s[1], &r))
            })
            .map(|(i, _)| i)
            .collect()
    }

    pub fn note(&mut self, stage: &str, how: Touch, line: usize) {
        let m = match how {
            Touch::Damaged => &mut self.damaged,
            Touch::Overlapped => &mut self.overlapped,
        };
        let v = m.entry(line).or_default();
        if !v.iter().any(|s| s == stage) {
            v.push(stage.to_string());
        }
    }

    /// Forward-map a point from clean-page coordinates to the current image through the geometry steps so far.
    pub fn forward(&self, mut p: (f64, f64)) -> (f64, f64) {
        for op in &self.geo {
            p = match op {
                GeoOp::Affine(m) => (m[0] * p.0 + m[1] * p.1 + m[2], m[3] * p.0 + m[4] * p.1 + m[5]),
                GeoOp::Rows(d) => {
                    // output row y reads source row y + d[y]; invert for the source row p.1
                    let mut y = p.1;
                    for _ in 0..4 {
                        let i = y.round().clamp(0.0, (d.len() - 1) as f64) as usize;
                        y = p.1 - f64::from(d[i]);
                    }
                    (p.0, y)
                }
                GeoOp::Scale(s) => (p.0 * s, p.1 * s),
            };
        }
        p
    }

    /// Bounding box of a clean-page rectangle in the current image.
    pub fn forward_rect(&self, b: &Rect) -> Rect {
        let pts = [(b.x0, b.y0), (b.x1, b.y0), (b.x0, b.y1), (b.x1, b.y1)].map(|(x, y)| self.forward((x as f64, y as f64)));
        let min_x = pts.iter().map(|p| p.0).fold(f64::MAX, f64::min);
        let max_x = pts.iter().map(|p| p.0).fold(f64::MIN, f64::max);
        let min_y = pts.iter().map(|p| p.1).fold(f64::MAX, f64::min);
        let max_y = pts.iter().map(|p| p.1).fold(f64::MIN, f64::max);
        Rect { x0: min_x.floor() as i64, y0: min_y.floor() as i64, x1: max_x.ceil() as i64, y1: max_y.ceil() as i64 }
    }
}

fn seg_hits_rect(a: (f32, f32), b: (f32, f32), r: &Rect) -> bool {
    // Liang-Barsky clip of the segment against the rectangle.
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    for (p, q) in [(-dx, a.0 - r.x0 as f32), (dx, r.x1 as f32 - a.0), (-dy, a.1 - r.y0 as f32), (dy, r.y1 as f32 - a.1)] {
        if p == 0.0 {
            if q < 0.0 {
                return false;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
        }
    }
    t0 <= t1
}
