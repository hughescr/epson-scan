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

/// What kind of variant a page gets, independent of the page: the part of a variant id after `<page>__`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VariantType {
    Clean,
    /// One stage at one severity.
    Single(Kind, Severity),
    /// Mix number `n` (0-based): the named recipes first, then the seeded random ones.
    Mix(usize),
}

impl VariantType {
    pub fn family(self) -> Family {
        match self {
            VariantType::Clean => Family::Clean,
            VariantType::Single(..) => Family::Single,
            VariantType::Mix(_) => Family::Mix,
        }
    }

    /// Stage name for a single-defect variant, recipe name for a mix (`random` for the random ones).
    pub fn label(self) -> &'static str {
        match self {
            VariantType::Clean => "clean",
            VariantType::Single(k, _) => k.name(),
            VariantType::Mix(n) => RECIPES.get(n).map_or("random", |r| r.0),
        }
    }

    pub fn severity(self) -> Option<Severity> {
        match self {
            VariantType::Single(_, s) => Some(s),
            _ => None,
        }
    }

    /// The id suffix: `clean`, `<stage>-<severity>`, `mix<N>-<recipe>` or `mix<N>-random<R>`.
    pub fn key(self) -> String {
        match self {
            VariantType::Clean => "clean".to_string(),
            VariantType::Single(k, s) => format!("{}-{}", k.name(), s.name()),
            VariantType::Mix(n) if n < RECIPES.len() => format!("mix{}-{}", n + 1, RECIPES[n].0),
            VariantType::Mix(n) => format!("mix{}-random{}", n + 1, n + 1 - RECIPES.len()),
        }
    }

    pub fn from_key(key: &str) -> Option<VariantType> {
        if key == "clean" {
            return Some(VariantType::Clean);
        }
        Self::non_clean().into_iter().find(|t| t.key() == key)
    }

    /// Every variant type except `clean`, in the order of a page's variants: 36 stages x 3 severities, then the mixes.
    pub fn non_clean() -> Vec<VariantType> {
        let singles = Kind::ALL.iter().flat_map(|&k| Severity::ALL.map(|s| VariantType::Single(k, s)));
        singles.chain((0..RECIPES.len() + RANDOM_MIXES).map(VariantType::Mix)).collect()
    }
}

impl Filter {
    pub fn admits(&self, t: VariantType) -> bool {
        self.families.contains(&t.family())
            && match t {
                VariantType::Single(k, s) => self.stages.contains(&k) && self.severities.contains(&s),
                _ => true,
            }
    }
}

/// The plan of one variant: pure in (page, type, master seed), so the same variant has the same id, seed
/// and pixels whichever set it is generated for.
pub fn plan_variant(page: &str, t: VariantType, master: u64) -> VariantPlan {
    let id = format!("{page}__{}", t.key());
    match t {
        VariantType::Clean => build(page, id, Family::Clean, "clean", None, master, &[]),
        VariantType::Single(k, s) => build(page, id, Family::Single, k.name(), Some(s), master, &[(k, s)]),
        VariantType::Mix(n) if n < RECIPES.len() => build(page, id, Family::Mix, RECIPES[n].0, None, master, RECIPES[n].1),
        VariantType::Mix(_) => {
            let mut rng = Rng::new(derive(derive(master, &id), "recipe"));
            let picks = random_recipe(&mut rng);
            build(page, id, Family::Mix, "random", None, master, &picks)
        }
    }
}

/// Every variant of the set for the given pages (ids sorted), filtered.
pub fn plan_set(pages: &[String], master: u64, filter: &Filter) -> Vec<VariantPlan> {
    let types: Vec<VariantType> =
        std::iter::once(VariantType::Clean).chain(VariantType::non_clean()).filter(|&t| filter.admits(t)).collect();
    pages.iter().flat_map(|page| types.iter().map(move |&t| plan_variant(page, t, master))).collect()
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
