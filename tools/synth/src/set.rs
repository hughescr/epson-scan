//! Renders a planned set to disk: one image and one manifest per variant,
//! variants in parallel (one per worker thread, nothing parallel inside).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use serde_json::{Value, json};

use crate::apply::{Rendered, render};
use crate::everyday::Pick;
use crate::orient::{exif_tag, has_block};
use crate::output::{Encoded, encode};
use crate::page::{self, Page, PageFamily};
use crate::plan::{Filter, Orient, VariantPlan, VariantType, plan_set, plan_variant};
use crate::stage::StageSpec;
use crate::trap::Trap;

pub struct GenOptions {
    pub clean_dir: PathBuf,
    pub out_dir: PathBuf,
    pub seed: u64,
    pub jobs: usize,
    pub pages: Option<Vec<String>>,
    /// Which clean pages to use when `pages` is not given.
    pub family: PageFamily,
    pub filter: Filter,
    /// A selection of the full set (the everyday subset) instead of every variant of `pages`: each entry is
    /// planned exactly as in the full set. `pages`, `family` and `filter` then narrow the selection.
    pub picks: Option<Vec<Pick>>,
}

pub struct GenReport {
    pub variants: usize,
    pub pages: usize,
    pub bytes: u64,
    pub seconds: f64,
}

/// The manifest of one rendered variant.
pub fn manifest(plan: &VariantPlan, page: &Page, r: &Rendered, enc: &Encoded, file: &str, seed: u64) -> Value {
    // stages in the order they ran, with what each realised
    let ordered = crate::apply::canonical_order(&plan.stages);
    let stages: Vec<Value> = ordered
        .iter()
        .zip(&r.applied)
        .map(|(s, a)| {
            let mut v = s.to_json();
            v["result"] = a["result"].clone();
            v
        })
        .collect();
    let lines = |m: &BTreeMap<usize, Vec<String>>| -> Vec<Value> {
        m.iter().map(|(i, by)| json!({ "line": i, "by": by, "text": page.truth[*i] })).collect()
    };
    let mut m = json!({
        "variant": plan.id,
        "page": plan.page,
        "family": plan.family.name(),
        "label": plan.label,
        "severity": plan.severity.map(|s| s.name()),
        "seed": plan.seed.to_string(),
        "master_seed": seed.to_string(),
        "scanner_background": plan.bg,
        "stages": stages,
        "image": { "file": file, "format": enc.format, "width": r.image.w, "height": r.image.h, "dpi": r.out.dpi,
                    "jpeg_quality": r.out.quality, "mode": r.out.mode, "bytes": enc.bytes.len() },
        "truth": { "file": format!("clean/{}.txt", page.id), "lines": page.truth.len() },
        "damaged_lines": lines(&r.damaged),
        "scoring_exclude_lines": r.damaged.keys().collect::<Vec<_>>(),
        "overlapped_lines": lines(&r.overlapped),
        "inserted_text": r.inserted,
        "line_boxes": r.line_boxes.iter().map(|b| [b.x0, b.y0, b.x1, b.y1]).collect::<Vec<_>>(),
    });
    // Only the orientation family has this field: every other manifest is unchanged.
    if let VariantType::Orient(o) = plan.ty {
        m["orientation"] = orientation_json(o, r);
    }
    m
}

/// The `orientation` object of an orientation variant's manifest. Angles are clockwise degrees.
///
/// - `stored_turn_cw`, `mirrored`: the stored pixels are the upright page mirrored left to right if `mirrored`, then
///   turned `stored_turn_cw`.
/// - `exif_orientation`: the tag in the JPEG, or null.
/// - `displayed_turn_cw`: how turned the page looks in a viewer that honours the tag (every EXIF variant: 0).
/// - `upright_fix_cw`: the clockwise turn that brings the displayed page upright.
/// - mixed variants add `rotated_lines` (truth line numbers, as in `damaged_lines`), `rotated_turn_cw`,
///   `rotated_upright_fix_cw` and the block's area before (`rotated_from`) and after (`rotated_to`), `[x0, y0, x1, y1]`
///   in stored pixels. The page itself is upright: `upright_fix_cw` is 0.
fn orientation_json(o: Orient, r: &Rendered) -> Value {
    let fix = |d: u16| (360 - d % 360) % 360;
    match o {
        Orient::Turn(d) => json!({ "kind": "turn", "stored_turn_cw": d, "mirrored": false, "exif_orientation": null,
            "displayed_turn_cw": d, "upright_fix_cw": fix(d) }),
        Orient::Exif(tag) => {
            let t = exif_tag(tag).expect("planned EXIF tags are 1..=8");
            json!({ "kind": "exif", "stored_turn_cw": t.stored_turn_cw, "mirrored": t.mirrored, "exif_orientation": tag,
                "exif_meaning": t.meaning, "displayed_turn_cw": 0, "upright_fix_cw": 0 })
        }
        Orient::Mixed(_) => {
            let b = r.rotated.as_ref();
            let rect = |x: Option<&crate::page::Rect>| x.map(|b| [b.x0, b.y0, b.x1, b.y1]);
            json!({ "kind": "mixed", "stored_turn_cw": 0, "mirrored": false, "exif_orientation": null,
                "displayed_turn_cw": 0, "upright_fix_cw": 0,
                "rotated_lines": b.map(|b| b.lines.clone()), "rotated_turn_cw": b.map(|b| b.turn_cw),
                "rotated_upright_fix_cw": b.map(|b| fix(b.turn_cw)),
                "rotated_from": rect(b.map(|b| &b.from)), "rotated_to": rect(b.map(|b| &b.to)) })
        }
    }
}

type Pages = BTreeMap<String, Arc<Page>>;

/// The pages a variant of `id` may draw on (show-through shows another page from behind): only pages of
/// its own family, so adding realistic pages to a clean directory leaves every stress variant unchanged.
pub fn same_family(all: &Pages, id: &str) -> Pages {
    let own = crate::docs::is_realistic(id);
    all.iter().filter(|(k, _)| crate::docs::is_realistic(k) == own).map(|(k, v)| (k.clone(), Arc::clone(v))).collect()
}

fn write_variant(
    plan: &VariantPlan,
    page: &Page,
    pages: &Pages,
    traps: &BTreeMap<String, Trap>,
    opts: &GenOptions,
) -> Result<(Value, u64), String> {
    let r = render(page, pages, &plan.stages, plan.bg);
    let enc = encode(&r.image, &r.out);
    let dir = opts.out_dir.join("variants").join(&plan.page);
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let file = format!("{}.{}", plan.id, enc.ext);
    fs::write(dir.join(&file), &enc.bytes).map_err(|e| format!("{file}: {e}"))?;
    let rel = format!("variants/{}/{file}", plan.page);
    let mut m = manifest(plan, page, &r, &enc, &rel, opts.seed);
    // Only twin pages of the realistic family have a trap; every other manifest is unchanged.
    if let Some(t) = traps.get(&page.id) {
        m["trap"] = t.to_json();
    }
    let text = serde_json::to_string_pretty(&m).map_err(|e| e.to_string())?;
    fs::write(dir.join(format!("{}.json", plan.id)), text).map_err(|e| e.to_string())?;
    let index = json!({ "variant": plan.id, "page": plan.page, "family": plan.family.name(), "label": plan.label,
        "severity": plan.severity.map(|s| s.name()), "image": rel, "manifest": format!("variants/{}/{}.json", plan.page, plan.id),
        "damaged": r.damaged.len(), "overlapped": r.overlapped.len() });
    Ok((index, enc.bytes.len() as u64))
}

/// The pages among `ids` that have a block which can be turned in place (they get mixed variants).
pub fn block_pages(all: &Pages, ids: &[String], jobs: usize) -> Result<BTreeSet<String>, String> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(jobs.max(1)).build().map_err(|e| e.to_string())?;
    Ok(pool.install(|| {
        use rayon::prelude::*;
        ids.par_iter().filter(|id| all.get(*id).is_some_and(|p| has_block(p))).cloned().collect()
    }))
}

pub fn generate(opts: &GenOptions) -> Result<GenReport, String> {
    let t0 = Instant::now();
    let all = page::load_all(&opts.clean_dir)?;
    let ids: Vec<String> = match (&opts.pages, &opts.picks) {
        (Some(p), _) => {
            for id in p {
                if !all.contains_key(id) {
                    return Err(format!("no clean page `{id}` in {}", opts.clean_dir.display()));
                }
            }
            p.clone()
        }
        (None, Some(picks)) => {
            let wanted: std::collections::BTreeSet<&String> = picks.iter().map(|p| &p.page).collect();
            if let Some(missing) = wanted.iter().find(|id| !all.contains_key(**id)) {
                return Err(format!(
                    "no clean page `{missing}` in {} (run `synth pages --clean` there)",
                    opts.clean_dir.display()
                ));
            }
            wanted.into_iter().filter(|id| opts.family.contains(id)).cloned().collect()
        }
        (None, None) => all.keys().filter(|id| opts.family.contains(id)).cloned().collect(),
    };
    if ids.is_empty() {
        return Err(format!("no clean pages of the requested family in {}", opts.clean_dir.display()));
    }
    // Mixed variants need a block that fits: find the pages that have one, only when a mixed variant is wanted.
    let mixed = |t: VariantType| matches!(t, VariantType::Orient(Orient::Mixed(_)));
    let wants_mixed = match &opts.picks {
        Some(picks) => picks.iter().any(|p| mixed(p.ty) && ids.contains(&p.page) && opts.filter.admits(p.ty)),
        None => VariantType::non_clean().into_iter().any(|t| mixed(t) && opts.filter.admits(t)),
    };
    let blocks = if wants_mixed { block_pages(&all, &ids, opts.jobs)? } else { BTreeSet::new() };
    let plans: Vec<VariantPlan> = match &opts.picks {
        Some(picks) => picks
            .iter()
            .filter(|p| ids.contains(&p.page) && opts.filter.admits(p.ty))
            .map(|p| plan_variant(&p.page, p.ty, opts.seed))
            .collect(),
        None => plan_set(&ids, opts.seed, &opts.filter, &|page| blocks.contains(page)),
    };
    if let Some(bad) = plans.iter().find(|p| mixed(p.ty) && !blocks.contains(&p.page)) {
        return Err(format!("{}: page {} has no block that can be turned in place", bad.id, bad.page));
    }
    let (stress, realistic) = (same_family(&all, ""), same_family(&all, crate::docs::PREFIX));
    let mut traps = BTreeMap::new();
    for id in ids.iter().filter(|id| crate::docs::is_realistic(id)) {
        if let Some(t) = crate::trap::load(&opts.clean_dir, id)? {
            traps.insert(id.clone(), t);
        }
    }
    fs::create_dir_all(&opts.out_dir).map_err(|e| e.to_string())?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(opts.jobs.max(1)).build().map_err(|e| e.to_string())?;
    let done = AtomicUsize::new(0);
    let total = plans.len();
    let results: Vec<Result<(Value, u64), String>> = pool.install(|| {
        use rayon::prelude::*;
        plans
            .par_iter()
            .map(|p| {
                let own = if crate::docs::is_realistic(&p.page) { &realistic } else { &stress };
                let r = write_variant(p, &all[&p.page], own, &traps, opts);
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_multiple_of(100) || n == total {
                    eprintln!("{n}/{total} variants");
                }
                r
            })
            .collect()
    });
    let mut index = Vec::new();
    let mut bytes = 0;
    for r in results {
        let (v, b) = r?;
        index.push(v);
        bytes += b;
    }
    let set = if opts.picks.is_some() { "everyday" } else { "full" };
    let doc = json!({ "tool": "synth", "set": set, "master_seed": opts.seed.to_string(), "pages": ids, "variants": index });
    fs::write(opts.out_dir.join("index.json"), serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    Ok(GenReport { variants: plans.len(), pages: ids.len(), bytes, seconds: t0.elapsed().as_secs_f64() })
}

/// Rebuild a variant's pixels from its manifest alone (no planner, no seeds beyond those recorded).
pub fn replay(manifest_path: &Path, clean_dir: &Path) -> Result<(Rendered, Encoded), String> {
    let text = fs::read_to_string(manifest_path).map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    let m: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let page_id = m["page"].as_str().ok_or("page")?;
    let bg = if m["scanner_background"].as_str() == Some("white") { "white" } else { "dark" };
    let specs: Vec<StageSpec> =
        m["stages"].as_array().ok_or("stages")?.iter().map(StageSpec::from_json).collect::<Result<_, _>>()?;
    let pages = same_family(&page::load_all(clean_dir)?, page_id);
    let page = pages.get(page_id).ok_or_else(|| format!("no clean page {page_id}"))?;
    let r = render(page, &pages, &specs, bg);
    let enc = encode(&r.image, &r.out);
    Ok((r, enc))
}
