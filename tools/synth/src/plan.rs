//! Set design: which variants exist for each clean page.
//!
//! - `clean`: no stage (encoded like every variant, so the file path is the same).
//! - `single`: one stage at one severity, every stage kind, three severities.
//! - `mix`: several mild or typical stages together, as a real scan has them.

use serde_json::{Value, json};

use crate::params::plan_stage;
use crate::rng::{Rng, derive};
use crate::stage::{Kind, Severity, StageSpec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Clean,
    Single,
    Mix,
}

impl Family {
    pub fn name(self) -> &'static str {
        match self {
            Family::Clean => "clean",
            Family::Single => "single",
            Family::Mix => "mix",
        }
    }
}

/// One variant to render.
#[derive(Clone, Debug)]
pub struct VariantPlan {
    pub id: String,
    pub page: String,
    pub family: Family,
    /// Stage name for single-defect variants, recipe name for mixes.
    pub label: String,
    /// Severity of a single-defect variant.
    pub severity: Option<Severity>,
    pub bg: &'static str,
    pub seed: u64,
    pub stages: Vec<StageSpec>,
}

use Kind::*;
use Severity::{Mild as M, Typical as T};

/// Named realistic mixes: (name, stages with severity).
pub const RECIPES: &[(&str, &[(Kind, Severity)])] = &[
    (
        "office_adf",
        &[(Skew, T), (TranslateCrop, M), (SensorNoise, M), (Streaks, M), (Tint, M), (ShowThrough, M), (JpegQuality, M)],
    ),
    (
        "aged_paper",
        &[
            (Tint, T),
            (FibreTexture, T),
            (FoldCrease, T),
            (Stains, M),
            (Fade, T),
            (UnevenIllumination, M),
            (EdgeShadow, M),
            (Skew, M),
            (SensorNoise, M),
            (ResampleDpi, M),
        ],
    ),
    (
        "photocopy",
        &[
            (BrokenStrokes, M),
            (TonerSpeckle, T),
            (SaltPepper, M),
            (Streaks, T),
            (UnevenIllumination, T),
            (Skew, M),
            (HalftoneBg, M),
            (ColourMode, M),
            (JpegQuality, T),
        ],
    ),
    (
        "annotated",
        &[
            (Highlighter, T),
            (PenMarks, T),
            (Scribble, M),
            (RubberStamp, M),
            (PunchHoles, T),
            (Skew, M),
            (TranslateCrop, M),
            (SensorNoise, M),
            (JpegQuality, M),
        ],
    ),
    (
        "thermal_receipt",
        &[
            (ThermalFade, T),
            (MotionBlur, M),
            (Banding, T),
            (Defocus, M),
            (FeedJitter, T),
            (Skew, T),
            (Streaks, M),
            (ResampleDpi, T),
            (ColourMode, M),
        ],
    ),
    (
        "stapled_bundle",
        &[
            (Staples, T),
            (DogEar, M),
            (Wrinkles, M),
            (Tint, M),
            (ShowThrough, T),
            (Skew, T),
            (ScaleError, M),
            (FeedJitter, M),
            (SensorNoise, M),
            (Defocus, M),
            (JpegQuality, M),
        ],
    ),
    (
        "dot_matrix_listing",
        &[
            (DotMatrix, M),
            (Tint, M),
            (FibreTexture, M),
            (EdgeShadow, M),
            (Skew, M),
            (Streaks, M),
            (SensorNoise, M),
            (ResampleDpi, M),
        ],
    ),
];

/// How many randomly assembled mixes each page gets besides the named recipes.
pub const RANDOM_MIXES: usize = 2;

pub struct Filter {
    pub families: Vec<Family>,
    pub stages: Vec<Kind>,
    pub severities: Vec<Severity>,
}

impl Default for Filter {
    fn default() -> Self {
        Self {
            families: vec![Family::Clean, Family::Single, Family::Mix],
            stages: Kind::ALL.to_vec(),
            severities: Severity::ALL.to_vec(),
        }
    }
}

fn pick_bg(seed: u64) -> &'static str {
    if Rng::new(derive(seed, "bg")).chance(0.5) { "dark" } else { "white" }
}

fn build(
    page: &str,
    id: String,
    family: Family,
    label: &str,
    severity: Option<Severity>,
    master: u64,
    picks: &[(Kind, Severity)],
) -> VariantPlan {
    let seed = derive(master, &id);
    let stages =
        picks.iter().enumerate().map(|(i, &(k, s))| plan_stage(k, s, derive(seed, &format!("{i}:{}", k.name())))).collect();
    VariantPlan { id, page: page.to_string(), family, label: label.to_string(), severity, bg: pick_bg(seed), seed, stages }
}

/// Every variant of the set for the given pages (ids sorted), filtered.
pub fn plan_set(pages: &[String], master: u64, filter: &Filter) -> Vec<VariantPlan> {
    let mut out = Vec::new();
    for page in pages {
        if filter.families.contains(&Family::Clean) {
            out.push(build(page, format!("{page}__clean"), Family::Clean, "clean", None, master, &[]));
        }
        if filter.families.contains(&Family::Single) {
            for &k in Kind::ALL.iter().filter(|k| filter.stages.contains(k)) {
                for &s in Severity::ALL.iter().filter(|s| filter.severities.contains(s)) {
                    out.push(build(
                        page,
                        format!("{page}__{}-{}", k.name(), s.name()),
                        Family::Single,
                        k.name(),
                        Some(s),
                        master,
                        &[(k, s)],
                    ));
                }
            }
        }
        if filter.families.contains(&Family::Mix) {
            for (n, (name, picks)) in RECIPES.iter().enumerate() {
                out.push(build(page, format!("{page}__mix{}-{name}", n + 1), Family::Mix, name, None, master, picks));
            }
            for r in 0..RANDOM_MIXES {
                let id = format!("{page}__mix{}-random{}", RECIPES.len() + r + 1, r + 1);
                let mut rng = Rng::new(derive(derive(master, &id), "recipe"));
                out.push(build(page, id, Family::Mix, "random", None, master, &random_recipe(&mut rng)));
            }
        }
    }
    out
}

/// Five to seven distinct stages, mostly mild, never both bleed and erosion, at most one file-format stage of each kind.
fn random_recipe(rng: &mut Rng) -> Vec<(Kind, Severity)> {
    let mut pool: Vec<Kind> = Kind::ALL.to_vec();
    let n = 5 + rng.below(3);
    let mut picks: Vec<(Kind, Severity)> = Vec::new();
    while picks.len() < n && !pool.is_empty() {
        let k = pool.swap_remove(rng.below(pool.len()));
        let conflict = (k == InkBleed && picks.iter().any(|p| p.0 == BrokenStrokes))
            || (k == BrokenStrokes && picks.iter().any(|p| p.0 == InkBleed));
        if conflict {
            continue;
        }
        let s = if rng.chance(0.3) { T } else { M };
        picks.push((k, s));
    }
    picks
}

/// Short JSON summary of a plan, for the index.
pub fn summary(v: &VariantPlan) -> Value {
    json!({ "variant": v.id, "page": v.page, "family": v.family.name(), "label": v.label,
            "severity": v.severity.map(Severity::name), "stages": v.stages.iter().map(|s| s.kind.name()).collect::<Vec<_>>() })
}
