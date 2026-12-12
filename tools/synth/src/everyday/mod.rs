//! The "everyday" subset: a named, deterministic selection of about 330 variants of the full set, for
//! routine accuracy checks. The full set (every page x 118 defect variants, plus the orientation family)
//! stays as the infrequent checkpoint.
//!
//! The subset is a *selection*, not a new generation: a variant is identified by `(page, variant type)`
//! and has the same id, seed and pixels as in the full set ([`crate::plan::plan_variant`]).
//!
//! Shape (with no emphasis file): every page appears clean once; every one of the 130 non-clean variant
//! types (117 defect types, 3 turns, 2 mixed-orientation types, 8 EXIF types) appears [`COPIES`] times, on
//! pages of different documents; every page gets at least [`MIN_PER_PAGE`] degraded variants and the
//! per-page counts differ by at most one. `emphasis.txt` raises the copies of single types that
//! measurements showed to hurt readers; no type ever has fewer than [`COPIES`]. The pinned types (the EXIF ones, see [`Rule::pinned`]) fit only
//! the pages in [`EXIF_PAGES`]: they are spread evenly over those pages and are left out of the per-page
//! balance.
//!
//! Which page carries which type is stored in a committed table (`everyday/table.tsv`) that is the
//! source of truth. [`assign::update`] builds the table from nothing and extends it when pages or
//! emphasis change, moving as few entries as the rules allow. The data the rules read lives beside the
//! table: `pages.tsv` (page, document, suitability tags: `small_print`, `listing`, `receipt`, `block`
//! for a page with room to turn a block of lines in place, `exif` for the EXIF pages), `stages.tsv` (per
//! stage, mix or orientation type: which page tags it needs, wants or avoids, and whether it is pinned)
//! and `emphasis.txt` (variant types that get more than [`COPIES`] copies).

pub mod assign;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::docs;
use crate::orient::EXIF_PAGES;
use crate::plan::VariantType;
use crate::stage::{Kind, Severity};

/// How many pages carry each variant type, and the fewest any type gets (`emphasis.txt` can only raise it).
pub const COPIES: usize = 2;
/// The most copies `emphasis.txt` may ask for: every one must be on a page of its own document, and a
/// type that wants a tag (see [`Rule::wants`]) or needs one has far fewer pages to choose from.
pub const MAX_COPIES: usize = 6;
/// Fewest degraded variants any page gets.
pub const MIN_PER_PAGE: usize = 2;
/// Seed of the assignment's tie-breaking hash when there is no table yet.
pub const DEFAULT_SEED: u64 = 20_241_207;

/// One entry of the subset: this page carries this variant type.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Pick {
    pub page: String,
    pub ty: VariantType,
}

/// A clean page as the assignment sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageInfo {
    pub id: String,
    /// Pages of one document never carry the same variant type (a trap twin shares its base page's document).
    pub doc: String,
    /// Suitability tags (`small_print`, `listing`, `receipt`, ...).
    pub tags: BTreeSet<String>,
}

impl PageInfo {
    pub fn new(id: &str, doc: &str, tags: &[&str]) -> PageInfo {
        PageInfo { id: id.to_string(), doc: doc.to_string(), tags: tags.iter().map(|t| (*t).to_string()).collect() }
    }

    pub fn realistic(&self) -> bool {
        docs::is_realistic(&self.id)
    }

    /// The base page of a trap twin.
    pub fn twin_of(&self) -> Option<String> {
        (self.realistic() && self.id.contains("_trap")).then(|| docs::base_of(&self.id))
    }

    fn has_any(&self, tags: &[String]) -> bool {
        tags.iter().any(|t| self.tags.contains(t))
    }
}

/// What a variant type needs from its pages, by tag. Empty lists impose nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rule {
    /// Every copy goes on a page with at least one of these tags.
    pub needs: Vec<String>,
    /// At least one copy goes on a page with one of these tags.
    pub wants: Vec<String>,
    /// No copy goes on a page with any of these tags.
    pub avoids: Vec<String>,
    /// The type can only go on a few pages (its `needs` tag is rare), so its entries do not count toward the
    /// per-page balance: those pages carry them in addition to their share of the others.
    pub pinned: bool,
}

#[derive(Clone, Debug)]
pub struct Design {
    pub pages: Vec<PageInfo>,
    pub rules: BTreeMap<VariantType, Rule>,
    /// Variant types that carry more than [`COPIES`] copies, with their number of copies.
    pub emphasis: BTreeMap<VariantType, usize>,
    pub seed: u64,
}

fn rows(text: &str) -> impl Iterator<Item = (usize, Vec<&str>)> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
        .map(|(n, l)| (n + 1, l.split('\t').map(str::trim).collect()))
}

fn tag_list(s: &str) -> Vec<String> {
    s.split(',').map(str::trim).filter(|t| !t.is_empty() && *t != "-").map(str::to_string).collect()
}

/// `pages.tsv`: `page<TAB>document<TAB>tags` (comma separated, `-` for none).
pub fn parse_pages(text: &str) -> Result<Vec<PageInfo>, String> {
    let mut out: Vec<PageInfo> = Vec::new();
    for (n, f) in rows(text) {
        if f.len() != 3 {
            return Err(format!("pages.tsv:{n}: expected `page<TAB>document<TAB>tags`"));
        }
        if out.iter().any(|p| p.id == f[0]) {
            return Err(format!("pages.tsv:{n}: page {} listed twice", f[0]));
        }
        out.push(PageInfo { id: f[0].to_string(), doc: f[1].to_string(), tags: tag_list(f[2]).into_iter().collect() });
    }
    Ok(out)
}

/// `stages.tsv`: `key<TAB>needs<TAB>wants<TAB>avoids[<TAB>pinned]`; the key is a stage name (all three
/// severities), `mix:<recipe>` (`mix:random` for both random mixes) or the key of one orientation variant type
/// (`turn90`, `mixed270`, `exif5`). The optional fifth column is `pinned` (see [`Rule::pinned`]).
pub fn parse_rules(text: &str) -> Result<BTreeMap<VariantType, Rule>, String> {
    let mut out = BTreeMap::new();
    for (n, f) in rows(text) {
        if f.len() != 4 && !(f.len() == 5 && f[4] == "pinned") {
            return Err(format!("stages.tsv:{n}: expected `key<TAB>needs<TAB>wants<TAB>avoids[<TAB>pinned]`"));
        }
        let rule = Rule { needs: tag_list(f[1]), wants: tag_list(f[2]), avoids: tag_list(f[3]), pinned: f.len() == 5 };
        let types: Vec<VariantType> = if let Some(name) = f[0].strip_prefix("mix:") {
            VariantType::non_clean().into_iter().filter(|t| matches!(t, VariantType::Mix(_)) && t.label() == name).collect()
        } else if let Some(t @ VariantType::Orient(_)) = VariantType::from_key(f[0]) {
            vec![t]
        } else {
            let k = Kind::ALL
                .iter()
                .copied()
                .find(|k| k.name() == f[0])
                .ok_or_else(|| format!("stages.tsv:{n}: unknown stage, mix or orientation key `{}`", f[0]))?;
            Severity::ALL.iter().map(|&s| VariantType::Single(k, s)).collect()
        };
        if types.is_empty() {
            return Err(format!("stages.tsv:{n}: no mix named `{}`", f[0]));
        }
        for t in types {
            if out.insert(t, rule.clone()).is_some() {
                return Err(format!("stages.tsv:{n}: `{}` listed twice", f[0]));
            }
        }
    }
    Ok(out)
}

/// `emphasis.txt`: `variant type key<TAB>copies` per line (`dot_matrix-harsh`, `mix7-stapled_bundle`), `#` comments.
/// The copies are at least [`COPIES`] (a type is never thinned below the subset's coverage rule) and at most one
/// per page, `MAX_COPIES`; a type listed with exactly [`COPIES`] is allowed and means the default.
pub fn parse_emphasis(text: &str) -> Result<BTreeMap<VariantType, usize>, String> {
    let mut out = BTreeMap::new();
    for (n, f) in rows(text) {
        if f.len() != 2 {
            return Err(format!("emphasis.txt:{n}: expected `variant type<TAB>copies`"));
        }
        let ty = VariantType::from_key(f[0]).filter(|t| *t != VariantType::Clean).ok_or_else(|| {
            format!("emphasis.txt:{n}: unknown variant type `{}` (like dot_matrix-harsh or mix7-stapled_bundle)", f[0])
        })?;
        let copies: usize = f[1].parse().map_err(|_| format!("emphasis.txt:{n}: `{}` is not a number of copies", f[1]))?;
        if !(COPIES..=MAX_COPIES).contains(&copies) {
            return Err(format!(
                "emphasis.txt:{n}: {} copies of {}: between {COPIES} and {MAX_COPIES} are allowed",
                copies, f[0]
            ));
        }
        if out.insert(ty, copies).is_some() {
            return Err(format!("emphasis.txt:{n}: `{}` listed twice", f[0]));
        }
    }
    Ok(out)
}

/// `table.tsv`: `# seed N` header, then `page<TAB>variant type key` per entry.
pub fn parse_table(text: &str) -> Result<(u64, Vec<Pick>), String> {
    let seed = text
        .lines()
        .find_map(|l| l.strip_prefix("# seed "))
        .map_or(Ok(DEFAULT_SEED), |s| s.trim().parse::<u64>().map_err(|e| format!("table.tsv: seed: {e}")))?;
    let mut picks = Vec::new();
    for (n, f) in rows(text) {
        if f.len() != 2 {
            return Err(format!("table.tsv:{n}: expected `page<TAB>variant type`"));
        }
        let ty = VariantType::from_key(f[1]).filter(|t| *t != VariantType::Clean);
        picks.push(Pick {
            page: f[0].to_string(),
            ty: ty.ok_or_else(|| format!("table.tsv:{n}: unknown variant type `{}`", f[1]))?,
        });
    }
    Ok((seed, picks))
}

pub fn format_table(seed: u64, picks: &[Pick]) -> String {
    let mut sorted = picks.to_vec();
    sorted.sort();
    let mut out = format!(
        "# synth everyday table: which page carries which variant type. Source of truth for `synth generate --set everyday`.\n\
         # Extend with `synth everyday --update` after changing pages.tsv, stages.tsv or emphasis.txt; do not edit by hand.\n\
         # seed {seed}\n"
    );
    for p in &sorted {
        out.push_str(&format!("{}\t{}\n", p.page, p.ty.key()));
    }
    out
}

/// What the subset looks like, for `synth everyday` and the report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Summary {
    pub images: usize,
    pub pages: usize,
    /// Entries per page, not counting the pinned ones.
    pub degraded_min: usize,
    pub degraded_max: usize,
    /// Entries of pinned types (they sit on top of the per-page counts).
    pub pinned: usize,
    pub stress_images: usize,
    pub realistic_images: usize,
    pub twin_pages: usize,
    pub twin_variants: usize,
    /// Variant types whose copies span stress and realistic pages.
    pub cross_family_types: usize,
    pub types: usize,
}

impl Summary {
    pub fn lines(&self) -> Vec<String> {
        vec![
            format!(
                "{} images on {} pages ({} stress, {} realistic)",
                self.images, self.pages, self.stress_images, self.realistic_images
            ),
            format!(
                "degraded variants per page: min {}, max {} (not counting {} pinned entries)",
                self.degraded_min, self.degraded_max, self.pinned
            ),
            format!("{} variants on the {} trap-twin pages", self.twin_variants, self.twin_pages),
            format!("{} of {} variant types have a stress and a realistic page", self.cross_family_types, self.types),
        ]
    }
}

impl Design {
    /// Read the design and the table from `dir` (`pages.tsv`, `stages.tsv`, `emphasis.txt`, `table.tsv`); a
    /// missing table is an empty one.
    pub fn load(dir: &Path) -> Result<(Design, Vec<Pick>), String> {
        let read = |f: &str| fs::read_to_string(dir.join(f)).map_err(|e| format!("{}: {e}", dir.join(f).display()));
        let table = fs::read_to_string(dir.join("table.tsv")).unwrap_or_default();
        let (seed, picks) = parse_table(&table)?;
        let d = Design {
            pages: parse_pages(&read("pages.tsv")?)?,
            rules: parse_rules(&read("stages.tsv")?)?,
            emphasis: parse_emphasis(&read("emphasis.txt")?)?,
            seed,
        };
        Ok((d, picks))
    }

    pub fn page(&self, id: &str) -> Option<&PageInfo> {
        self.pages.iter().find(|p| p.id == id)
    }

    /// Pages carrying the type: [`COPIES`], or what `emphasis.txt` asks for.
    pub fn demand(&self, t: VariantType) -> usize {
        match t {
            VariantType::Clean => 0,
            _ => self.emphasis.get(&t).copied().unwrap_or(COPIES).max(COPIES),
        }
    }

    /// Variant types with a demand, in the order of the full set.
    pub fn types(&self) -> Vec<VariantType> {
        VariantType::non_clean().into_iter().filter(|&t| self.demand(t) > 0).collect()
    }

    /// Whether the type's entries stay out of the per-page balance (see [`Rule::pinned`]).
    pub fn pinned(&self, t: VariantType) -> bool {
        self.rules.get(&t).is_some_and(|r| r.pinned)
    }

    /// Whether a page is a suitable place for the type, ignoring what else the type already has.
    pub fn suits(&self, page: &PageInfo, t: VariantType) -> bool {
        self.rules.get(&t).is_none_or(|r| (r.needs.is_empty() || page.has_any(&r.needs)) && !page.has_any(&r.avoids))
    }

    /// Whether the copies on these pages satisfy the type's `wants` (vacuous without any).
    pub fn wants_met(&self, t: VariantType, pages: &[&PageInfo]) -> bool {
        self.rules.get(&t).is_none_or(|r| r.wants.is_empty() || pages.iter().any(|p| p.has_any(&r.wants)))
    }

    /// Every way the picks break the design rules; empty when the table is valid for this page list.
    pub fn violations(&self, picks: &[Pick]) -> Vec<String> {
        let mut v = Vec::new();
        let tags: BTreeSet<&String> = self.pages.iter().flat_map(|p| &p.tags).collect();
        for (t, r) in &self.rules {
            if let Some(bad) = r.needs.iter().chain(&r.wants).chain(&r.avoids).find(|x| !tags.contains(x)) {
                v.push(format!("rule for {} names tag `{bad}` that no page carries", t.label()));
            }
        }
        let mut by_type: BTreeMap<VariantType, Vec<&PageInfo>> = BTreeMap::new();
        let mut load: BTreeMap<&str, usize> = self.pages.iter().map(|p| (p.id.as_str(), 0)).collect();
        let mut seen = BTreeSet::new();
        for p in picks {
            let Some(page) = self.page(&p.page) else {
                v.push(format!("{}: page {} is not in pages.tsv", p.ty.key(), p.page));
                continue;
            };
            if !seen.insert(p) {
                v.push(format!("{} listed twice for {}", p.ty.key(), p.page));
            }
            if self.demand(p.ty) == 0 {
                v.push(format!("{} on {}: this type is not part of the subset", p.ty.key(), p.page));
            }
            if !self.suits(page, p.ty) {
                v.push(format!("{} on {}: page tags {:?} do not suit it", p.ty.key(), p.page, page.tags));
            }
            by_type.entry(p.ty).or_default().push(page);
            if !self.pinned(p.ty) {
                *load.entry(page.id.as_str()).or_default() += 1;
            }
        }
        for t in self.types() {
            let on = by_type.get(&t).map_or(&[][..], Vec::as_slice);
            if on.len() != self.demand(t) {
                v.push(format!("{}: {} pages, expected {}", t.key(), on.len(), self.demand(t)));
            }
            let docs: BTreeSet<&str> = on.iter().map(|p| p.doc.as_str()).collect();
            if docs.len() != on.len() {
                v.push(format!("{}: two pages of one document", t.key()));
            }
            for (i, a) in on.iter().enumerate() {
                if on[i + 1..].iter().any(|b| a.twin_of().as_deref() == Some(&b.id) || b.twin_of().as_deref() == Some(&a.id)) {
                    v.push(format!("{}: a base page and its trap twin", t.key()));
                }
            }
            if !self.wants_met(t, on) {
                v.push(format!("{}: no copy on a page with one of the wanted tags", t.key()));
            }
        }
        for (page, n) in &load {
            if *n < MIN_PER_PAGE {
                v.push(format!("{page}: {n} degraded variants, at least {MIN_PER_PAGE} wanted"));
            }
        }
        let (lo, hi) = (load.values().min().copied().unwrap_or(0), load.values().max().copied().unwrap_or(0));
        if hi > lo + 1 {
            v.push(format!("degraded variants per page range from {lo} to {hi}"));
        }
        v
    }

    /// Where the page tags `exif` and `block` disagree with the code that decides which pages have EXIF and mixed
    /// variants: `exif` must be on exactly [`EXIF_PAGES`], `block` on exactly the pages that
    /// [`crate::orient::has_block`] accepts. `blocks` maps the pages whose images are at hand to that answer (a
    /// page missing from it, or `None`, is not checked for `block`).
    pub fn tag_problems(&self, blocks: Option<&BTreeMap<String, bool>>) -> Vec<String> {
        let mut v = Vec::new();
        for p in &self.pages {
            let has_exif = p.tags.contains("exif");
            if has_exif != EXIF_PAGES.contains(&p.id.as_str()) {
                v.push(format!(
                    "{}: tag `exif` {} but EXIF_PAGES says otherwise",
                    p.id,
                    if has_exif { "set" } else { "missing" }
                ));
            }
            if let Some(&fits) = blocks.and_then(|b| b.get(&p.id))
                && p.tags.contains("block") != fits
            {
                let state = if fits { "has a block that fits but lacks" } else { "has no block that fits but carries" };
                v.push(format!("{}: {state} the tag `block`", p.id));
            }
        }
        for id in EXIF_PAGES {
            if self.page(id).is_none() {
                v.push(format!("{id}: an EXIF page that is not in pages.tsv"));
            }
        }
        v
    }

    /// Everything the subset generates: the picks plus one clean variant per page, in the order of the full set.
    pub fn selection(&self, picks: &[Pick]) -> Vec<Pick> {
        let mut out: Vec<Pick> =
            self.pages.iter().map(|p| Pick { page: p.id.clone(), ty: VariantType::Clean }).chain(picks.iter().cloned()).collect();
        out.sort();
        out
    }

    pub fn summary(&self, picks: &[Pick]) -> Summary {
        let mut load: BTreeMap<&str, usize> = self.pages.iter().map(|p| (p.id.as_str(), 0)).collect();
        let mut families: BTreeMap<VariantType, BTreeSet<bool>> = BTreeMap::new();
        let (mut twin_variants, mut stress, mut pinned) = (0, 0, 0);
        for p in picks {
            if self.pinned(p.ty) {
                pinned += 1;
            } else {
                *load.entry(p.page.as_str()).or_default() += 1;
            }
            let page = self.page(&p.page);
            families.entry(p.ty).or_default().insert(page.is_some_and(PageInfo::realistic));
            twin_variants += usize::from(page.is_some_and(|x| x.twin_of().is_some()));
            stress += usize::from(page.is_some_and(|x| !x.realistic()));
        }
        let stress_pages = self.pages.iter().filter(|p| !p.realistic()).count();
        Summary {
            images: picks.len() + self.pages.len(),
            pages: self.pages.len(),
            degraded_min: load.values().min().copied().unwrap_or(0),
            degraded_max: load.values().max().copied().unwrap_or(0),
            pinned,
            stress_images: stress + stress_pages,
            realistic_images: picks.len() - stress + self.pages.len() - stress_pages,
            twin_pages: self.pages.iter().filter(|p| p.twin_of().is_some()).count(),
            twin_variants,
            cross_family_types: families.values().filter(|f| f.len() == 2).count(),
            types: self.types().len(),
        }
    }

    /// Why a pick is in the subset, from the page tags and the type's rule.
    pub fn explain(&self, pick: &Pick, picks: &[Pick]) -> String {
        let Some(page) = self.page(&pick.page) else { return "page not in pages.tsv".to_string() };
        if pick.ty == VariantType::Clean {
            return "every page appears clean once".to_string();
        }
        let mut why = Vec::new();
        if let Some(r) = self.rules.get(&pick.ty) {
            let have = |tags: &[String]| tags.iter().filter(|t| page.tags.contains(*t)).cloned().collect::<Vec<_>>().join("/");
            if !r.needs.is_empty() {
                why.push(format!("needs {} (page is {})", r.needs.join("/"), have(&r.needs)));
            }
            if !r.wants.is_empty() {
                let h = have(&r.wants);
                why.push(if h.is_empty() {
                    format!("wants {}: the other copy has it", r.wants.join("/"))
                } else {
                    format!("wants {}: page is {h}", r.wants.join("/"))
                });
            }
        }
        if self.demand(pick.ty) > COPIES {
            why.push(format!("emphasis: {} copies", self.demand(pick.ty)));
        }
        let others: Vec<&Pick> = picks.iter().filter(|o| o.ty == pick.ty && o.page != pick.page).collect();
        if !others.is_empty() {
            let names: Vec<String> = others
                .iter()
                .map(|o| {
                    let fam = self.page(&o.page).map_or("?", |x| if x.realistic() { "realistic" } else { "stress" });
                    format!("{} ({fam})", o.page)
                })
                .collect();
            why.push(format!("also on {}", names.join(", ")));
        }
        if let Some(base) = page.twin_of() {
            why.push(format!("trap twin of {base}"));
        }
        if why.is_empty() { "fills the page quota".to_string() } else { why.join("; ") }
    }
}
