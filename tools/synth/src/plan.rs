//! Set design: which variants exist for each clean page.
//!
//! - `clean`: no stage (encoded like every variant, so the file path is the same).
//! - `single`: one stage at one severity, every defect stage ([`Kind::ALL`]), three severities.
//! - `mix`: several mild or typical stages together, as a real scan has them.
//! - `orientation`: turned pages, with no severity: the page turned 90, 180 and 270 degrees clockwise; one block
//!   turned in place (`mixed90`, `mixed270`, only on pages that have a block that fits); and, on the pages
//!   [`EXIF_PAGES`], the page stored under each of the eight EXIF orientation tags. They are a family of their
//!   own that no mix draws from, so no defect variant, seed or pixel depends on them.

use serde_json::{Value, json};

use crate::orient::{EXIF, EXIF_PAGES};
use crate::params::{plan_orient_stage, plan_stage};
use crate::rng::{Rng, derive};
use crate::stage::{Kind, Severity, StageSpec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Clean,
    Single,
    Mix,
    Orientation,
}

impl Family {
    pub const ALL: [Family; 4] = [Family::Clean, Family::Single, Family::Mix, Family::Orientation];

    pub fn name(self) -> &'static str {
        match self {
            Family::Clean => "clean",
            Family::Single => "single",
            Family::Mix => "mix",
            Family::Orientation => "orientation",
        }
    }
}

/// A variant of the orientation family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Orient {
    /// The whole page turned this many degrees clockwise (90, 180, 270).
    Turn(u16),
    /// One block of lines turned this many degrees clockwise in place (90, 270).
    Mixed(u16),
    /// The page stored for this EXIF Orientation tag (1..=8), tag written to the JPEG.
    Exif(u8),
}

impl Orient {
    /// Every orientation variant type, in the order of a page's variants.
    pub fn all() -> Vec<Orient> {
        [90, 180, 270]
            .into_iter()
            .map(Orient::Turn)
            .chain([90, 270].into_iter().map(Orient::Mixed))
            .chain(EXIF.iter().map(|t| Orient::Exif(t.tag)))
            .collect()
    }

    /// The stage that makes the variant.
    pub fn kind(self) -> Kind {
        match self {
            Orient::Turn(90) => Kind::Turn90,
            Orient::Turn(180) => Kind::Turn180,
            Orient::Turn(_) => Kind::Turn270,
            Orient::Mixed(_) => Kind::RotateBlock,
            Orient::Exif(_) => Kind::ExifOrientation,
        }
    }

    pub fn key(self) -> String {
        match self {
            Orient::Turn(d) => format!("turn{d}"),
            Orient::Mixed(d) => format!("mixed{d}"),
            Orient::Exif(t) => format!("exif{t}"),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Orient::Turn(90) => "turn_90",
            Orient::Turn(180) => "turn_180",
            Orient::Turn(_) => "turn_270",
            Orient::Mixed(_) => "mixed_block",
            Orient::Exif(_) => "exif_orientation",
        }
    }

    /// The parameter of the stage: `turn_cw` of a mixed variant, `tag` of an EXIF one.
    fn param(self) -> Option<u16> {
        match self {
            Orient::Turn(_) => None,
            Orient::Mixed(d) => Some(d),
            Orient::Exif(t) => Some(u16::from(t)),
        }
    }
}

/// One variant to render.
#[derive(Clone, Debug)]
pub struct VariantPlan {
    pub id: String,
    pub page: String,
    pub family: Family,
    pub ty: VariantType,
    /// Stage name for single-defect variants, recipe name for mixes, stage name or `mixed_block` for orientation variants.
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
    /// Which stages the single-defect and orientation variants may use (clean pages and mixes ignore it).
    pub stages: Vec<Kind>,
    pub severities: Vec<Severity>,
}

impl Default for Filter {
    fn default() -> Self {
        Self { families: Family::ALL.to_vec(), stages: Kind::EVERY.to_vec(), severities: Severity::ALL.to_vec() }
    }
}

fn pick_bg(seed: u64) -> &'static str {
    if Rng::new(derive(seed, "bg")).chance(0.5) { "dark" } else { "white" }
}

/// A plan whose stages `stages` draws from the variant seed.
fn build(
    page: &str,
    id: String,
    ty: VariantType,
    label: &str,
    severity: Option<Severity>,
    master: u64,
    stages: impl FnOnce(u64) -> Vec<StageSpec>,
) -> VariantPlan {
    let seed = derive(master, &id);
    let stages = stages(seed);
    VariantPlan {
        id,
        page: page.to_string(),
        family: ty.family(),
        ty,
        label: label.to_string(),
        severity,
        bg: pick_bg(seed),
        seed,
        stages,
    }
}

/// Seed of stage `i` of a variant seeded `seed`: from its position and name.
fn stage_seed(seed: u64, i: usize, k: Kind) -> u64 {
    derive(seed, &format!("{i}:{}", k.name()))
}

/// The stages of `picks`, each drawn at its severity.
fn picked(picks: &[(Kind, Severity)]) -> impl FnOnce(u64) -> Vec<StageSpec> + '_ {
    move |seed| picks.iter().enumerate().map(|(i, &(k, s))| plan_stage(k, s, stage_seed(seed, i, k))).collect()
}

/// What kind of variant a page gets, independent of the page: the part of a variant id after `<page>__`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VariantType {
    Clean,
    /// One stage at one severity.
    Single(Kind, Severity),
    /// Mix number `n` (0-based): the named recipes first, then the seeded random ones.
    Mix(usize),
    /// A turned page, no severity.
    Orient(Orient),
}

impl VariantType {
    pub fn family(self) -> Family {
        match self {
            VariantType::Clean => Family::Clean,
            VariantType::Single(..) => Family::Single,
            VariantType::Mix(_) => Family::Mix,
            VariantType::Orient(_) => Family::Orientation,
        }
    }

    /// Stage name for a single-defect variant, recipe name for a mix (`random` for the random ones), stage name
    /// (`mixed_block` for a turned block) for an orientation variant.
    pub fn label(self) -> &'static str {
        match self {
            VariantType::Clean => "clean",
            VariantType::Single(k, _) => k.name(),
            VariantType::Mix(n) => RECIPES.get(n).map_or("random", |r| r.0),
            VariantType::Orient(o) => o.label(),
        }
    }

    pub fn severity(self) -> Option<Severity> {
        match self {
            VariantType::Single(_, s) => Some(s),
            _ => None,
        }
    }

    /// The id suffix: `clean`, `<stage>-<severity>`, `mix<N>-<recipe>`, `mix<N>-random<R>`, `turn<D>`, `mixed<D>`
    /// or `exif<N>`.
    pub fn key(self) -> String {
        match self {
            VariantType::Clean => "clean".to_string(),
            VariantType::Single(k, s) => format!("{}-{}", k.name(), s.name()),
            VariantType::Mix(n) if n < RECIPES.len() => format!("mix{}-{}", n + 1, RECIPES[n].0),
            VariantType::Mix(n) => format!("mix{}-random{}", n + 1, n + 1 - RECIPES.len()),
            VariantType::Orient(o) => o.key(),
        }
    }

    pub fn from_key(key: &str) -> Option<VariantType> {
        if key == "clean" {
            return Some(VariantType::Clean);
        }
        Self::non_clean().into_iter().find(|t| t.key() == key)
    }

    /// Every variant type except `clean`, in the order of a page's variants: 36 stages x 3 severities, the mixes,
    /// then the orientation types. Not every page has all of them: see [`VariantType::exists_for`].
    pub fn non_clean() -> Vec<VariantType> {
        let singles = Kind::ALL.iter().flat_map(|&k| Severity::ALL.map(|s| VariantType::Single(k, s)));
        let mixes = (0..RECIPES.len() + RANDOM_MIXES).map(VariantType::Mix);
        singles.chain(mixes).chain(Orient::all().into_iter().map(VariantType::Orient)).collect()
    }

    /// Whether the page has this variant. Every type exists for every page except the EXIF ones (only on
    /// [`EXIF_PAGES`]) and the mixed ones (only where `has_block` says the page has a block that can be turned
    /// in place, see [`crate::orient::placements`]).
    pub fn exists_for(self, page: &str, has_block: &dyn Fn(&str) -> bool) -> bool {
        match self {
            VariantType::Orient(Orient::Exif(_)) => EXIF_PAGES.contains(&page),
            VariantType::Orient(Orient::Mixed(_)) => has_block(page),
            _ => true,
        }
    }
}

impl Filter {
    pub fn admits(&self, t: VariantType) -> bool {
        self.families.contains(&t.family())
            && match t {
                VariantType::Single(k, s) => self.stages.contains(&k) && self.severities.contains(&s),
                VariantType::Orient(o) => self.stages.contains(&o.kind()),
                _ => true,
            }
    }
}

/// The plan of one variant: pure in (page, type, master seed), so the same variant has the same id, seed
/// and pixels whichever set it is generated for.
pub fn plan_variant(page: &str, t: VariantType, master: u64) -> VariantPlan {
    let id = format!("{page}__{}", t.key());
    match t {
        VariantType::Clean => build(page, id, t, "clean", None, master, picked(&[])),
        VariantType::Single(k, s) => build(page, id, t, k.name(), Some(s), master, picked(&[(k, s)])),
        VariantType::Mix(n) if n < RECIPES.len() => build(page, id, t, RECIPES[n].0, None, master, picked(RECIPES[n].1)),
        VariantType::Mix(_) => {
            let mut rng = Rng::new(derive(derive(master, &id), "recipe"));
            let picks = random_recipe(&mut rng);
            build(page, id, t, "random", None, master, picked(&picks))
        }
        VariantType::Orient(o) => {
            let stages = move |seed| vec![plan_orient_stage(o.kind(), stage_seed(seed, 0, o.kind()), o.param())];
            build(page, id, t, o.label(), None, master, stages)
        }
    }
}

/// Every variant of the set for the given pages (ids sorted), filtered. `has_block` says which pages have a block
/// that can be turned in place (the mixed variants exist only there; see [`crate::orient::has_block`]).
pub fn plan_set(pages: &[String], master: u64, filter: &Filter, has_block: &dyn Fn(&str) -> bool) -> Vec<VariantPlan> {
    let types: Vec<VariantType> =
        std::iter::once(VariantType::Clean).chain(VariantType::non_clean()).filter(|&t| filter.admits(t)).collect();
    pages
        .iter()
        .flat_map(|page| types.iter().filter(move |t| t.exists_for(page, has_block)).map(move |&t| plan_variant(page, t, master)))
        .collect()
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
