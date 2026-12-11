//! `synth`: render the clean pages, generate the degraded set, score readings.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

use serde_json::Value;

use synth::docs;
use synth::everyday::{self, Design, Pick};
use synth::page::PageFamily;
use synth::plan::{Family, Filter, VariantType};
use synth::score_set::{Readings, check_names, collect};
use synth::set::{GenOptions, block_pages, generate, replay};
use synth::stage::{Kind, Severity};
use synth::{check, duplex, page, params, report};

const USAGE: &str = "synth: synthetic OCR test set (see tools/synth in the repository README)

USAGE
  synth pages    [--clean DIR] [--family stress|realistic|all] [--pages a,b] [--jobs N]
                                                     render the clean pages (stress: zsh + ImageMagick;
                                                     realistic: the built-in document generators + ImageMagick)
  synth docs     [--json]                            list the realistic documents, their pages and trap twins
  synth generate [--set full|everyday] [--clean DIR] [--out DIR] [--seed N] [--jobs N]
                 [--family stress|realistic|all] [--pages a,b] [--stages a,b] [--severities mild,typical,harsh]
                 [--families clean,single,mix,orientation] [--everyday DIR]
                                                     --set everyday renders the committed everyday subset
                                                     (about 360 images; same ids, seeds and pixels as in the full set)
  synth plan     [--set everyday|full] [--clean DIR] [--everyday DIR]
                                                     list the variants of a set with the reason each is there
  synth everyday [--update] [--everyday DIR]         summarise the everyday table and check it against the pages and
                                                     rules; --update rewrites it after pages.tsv, stages.tsv or
                                                     emphasis.txt changed (keeps every entry that is still valid)
  synth duplex   [--clean DIR] [--out DIR] [--seed N]
                                                     duplex sheets with bleed-through both ways (and blank, faded or
                                                     faintly marked blank backs: stamps and pen strokes, over the
                                                     other side's print or on bare paper) for scand's bleed-through
                                                     rule and blank check; default --out out-duplex
  synth stages   [--json]                            stage list with parameter ranges per severity
  synth check-pages [--clean DIR]                    do the line boxes cover the ink
  synth replay MANIFEST [--clean DIR] --to FILE      rebuild a variant's image from its manifest alone
  synth score    --set DIR --readings [NAME=]DIR [--readings [NAME=]DIR ...] [--common] [--long FILE]
                 [--subset everyday] [--everyday DIR]
                                                     score DIR/<variant>.txt readings against the truth: markup
                                                     (Markdown, HTML tables) is stripped from truth and reading, the
                                                     lines each manifest marks damaged are left out and not charged
                                                     if read, inserted (stamp) words are removed where that lowers
                                                     the error. Prints the long table (or writes it to FILE) and
                                                     summaries by group, stage x severity and mix, with word, bag
                                                     (order-free), digit-string, star-run, runaway and noread
                                                     figures per reading set; --common keeps only the variants every
                                                     reading set has; --subset everyday scores only the everyday
                                                     variants

Defaults: --clean out/clean, --out out (both under tools/synth), --seed 20241207, --jobs 6, --family all,
--set full. With --set everyday: --out out-everyday and --clean out-everyday/clean (render them with
`synth pages --clean out-everyday/clean`). --everyday DIR: the everyday data directory (default tools/synth/everyday).
--family picks pages by id: the realistic documents are the ids that start with `rd_`, every other page is stress.";

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

struct Args {
    rest: Vec<String>,
}

impl Args {
    fn flag(&mut self, name: &str) -> bool {
        match self.rest.iter().position(|a| a == name) {
            Some(i) => {
                self.rest.remove(i);
                true
            }
            None => false,
        }
    }

    fn value(&mut self, name: &str) -> Result<Option<String>, String> {
        match self.rest.iter().position(|a| a == name) {
            Some(i) => {
                if i + 1 >= self.rest.len() {
                    return Err(format!("{name} needs a value"));
                }
                let v = self.rest.remove(i + 1);
                self.rest.remove(i);
                Ok(Some(v))
            }
            None => Ok(None),
        }
    }

    fn list<T>(&mut self, name: &str, parse: impl Fn(&str) -> Option<T>) -> Result<Option<Vec<T>>, String> {
        match self.value(name)? {
            None => Ok(None),
            Some(v) => v
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| parse(s).ok_or_else(|| format!("{name}: unknown `{s}`")))
                .collect::<Result<Vec<_>, _>>()
                .map(Some),
        }
    }

    fn done(&self) -> Result<(), String> {
        if self.rest.is_empty() { Ok(()) } else { Err(format!("unexpected arguments: {}", self.rest.join(" "))) }
    }
}

fn family_from(s: &str) -> Option<Family> {
    Family::ALL.into_iter().find(|f| f.name() == s)
}

fn parse_family(a: &mut Args) -> Result<PageFamily, String> {
    match a.value("--family")? {
        None => Ok(PageFamily::All),
        Some(s) => PageFamily::from_name(&s).ok_or_else(|| format!("--family: `{s}` is not stress, realistic or all")),
    }
}

/// Stress pages come from `pages/render.zsh`, realistic ones from the document generators.
fn render_pages(clean: &std::path::Path, family: PageFamily, only: Option<&[String]>, jobs: usize) -> Result<(), String> {
    let wanted = |id: &str| family.contains(id) && only.is_none_or(|o| o.iter().any(|x| x == id));
    let realistic: Vec<_> = docs::all_pages().into_iter().filter(|p| wanted(&p.id)).collect();
    let stress_args: Vec<String> =
        only.map_or_else(Vec::new, |o| o.iter().filter(|id| wanted(id) && !docs::is_realistic(id)).cloned().collect());
    if let Some(o) = only {
        let known: Vec<String> = docs::all_pages().into_iter().map(|p| p.id).collect();
        if let Some(bad) = o.iter().find(|id| docs::is_realistic(id) && !known.contains(id)) {
            return Err(format!("--pages: no realistic page `{bad}` (see `synth docs`)"));
        }
    }
    // Stress pages: every page when no --pages, else the named stress pages (none named means none to draw).
    let draw_stress = family != PageFamily::Realistic && (only.is_none() || !stress_args.is_empty());
    if draw_stress {
        let script = crate_dir().join("pages/render.zsh");
        let st = Command::new("zsh").arg(&script).arg(clean).args(&stress_args).status().map_err(|e| format!("zsh: {e}"))?;
        if !st.success() {
            return Err(format!("{} failed", script.display()));
        }
    }
    if !realistic.is_empty() {
        docs::render::render_all(&realistic, clean, jobs)?;
        println!("{} realistic pages -> {}", realistic.len(), clean.display());
    }
    Ok(())
}

fn list_docs(json: bool) -> Result<(), String> {
    let mut rows = Vec::new();
    for d in docs::registry() {
        let base = docs::build(&d, false);
        let twin = if d.has_twin { docs::build(&d, true) } else { Vec::new() };
        rows.push((d.name, d.kind, base, twin));
    }
    if json {
        let v: Vec<Value> = rows
            .iter()
            .map(|(n, k, b, t)| {
                serde_json::json!({ "document": n, "type": k, "pages": b.iter().map(|p| &p.id).collect::<Vec<_>>(),
                    "twin_pages": t.iter().map(|p| &p.id).collect::<Vec<_>>(),
                    "traps": t.iter().filter_map(|p| p.trap.as_ref().map(|x| x.to_json())).collect::<Vec<_>>() })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&v).map_err(|e| e.to_string())?);
        return Ok(());
    }
    println!("document\ttype\tpages\ttwin\ttrap");
    for (n, k, b, t) in &rows {
        let trap = t
            .iter()
            .filter_map(|p| p.trap.as_ref())
            .map(|x| format!("{}: {} printed {} expected {}", x.kind, x.field, x.printed, x.expected))
            .collect::<Vec<_>>()
            .join("; ");
        println!("{n}\t{k}\t{}\t{}\t{trap}", b.len(), if t.is_empty() { "-" } else { "yes" });
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SetName {
    Full,
    Everyday,
}

fn parse_set(a: &mut Args, default: SetName) -> Result<SetName, String> {
    match a.value("--set")?.as_deref() {
        None => Ok(default),
        Some("full") => Ok(SetName::Full),
        Some("everyday") => Ok(SetName::Everyday),
        Some(other) => Err(format!("--set: `{other}` is not full or everyday")),
    }
}

/// The everyday design and its table, which must fit the current pages and rules.
fn load_everyday(dir: &std::path::Path) -> Result<(Design, Vec<Pick>), String> {
    let (design, picks) = Design::load(dir)?;
    let bad = design.violations(&picks);
    if bad.is_empty() {
        return Ok((design, picks));
    }
    Err(format!(
        "{}/table.tsv does not fit pages.tsv, stages.tsv and emphasis.txt ({} problems, first: {}); run `synth everyday --update`",
        dir.display(),
        bad.len(),
        bad[0]
    ))
}

fn variant_id(p: &Pick) -> String {
    format!("{}__{}", p.page, p.ty.key())
}

fn plan_cmd(set: SetName, clean: &std::path::Path, dir: &std::path::Path) -> Result<(), String> {
    println!("page\tvariant\ttype\tpage_family\twhy");
    let page_family = |id: &str| if docs::is_realistic(id) { "realistic" } else { "stress" };
    match set {
        SetName::Everyday => {
            let (design, picks) = load_everyday(dir)?;
            for p in design.selection(&picks) {
                println!(
                    "{}\t{}\t{}\t{}\t{}",
                    p.page,
                    variant_id(&p),
                    p.ty.key(),
                    page_family(&p.page),
                    design.explain(&p, &picks)
                );
            }
            for l in design.summary(&picks).lines() {
                eprintln!("{l}");
            }
        }
        SetName::Full => {
            // Mixed variants exist only on pages that have a block to turn: that needs the page images.
            let ids = page::list_ids(clean)?;
            let blocks = block_pages(&page::load_all(clean)?, &ids, 6)?;
            for page in &ids {
                for t in std::iter::once(VariantType::Clean).chain(VariantType::non_clean()) {
                    if t.exists_for(page, &|p| blocks.contains(p)) {
                        println!("{page}\t{page}__{}\t{}\t{}\tfull set", t.key(), t.key(), page_family(page));
                    }
                }
            }
        }
    }
    Ok(())
}

/// `synth everyday [--clean DIR]`: with the clean pages at hand, the `block` tags are checked against the pages.
fn everyday_cmd(update: bool, dir: &std::path::Path, clean: Option<&std::path::Path>) -> Result<(), String> {
    let (design, prev) = Design::load(dir)?;
    let blocks = match clean {
        Some(c) => {
            let all = page::load_all(c)?;
            let ids: Vec<String> = design.pages.iter().map(|p| p.id.clone()).filter(|id| all.contains_key(id)).collect();
            let fit = block_pages(&all, &ids, 6)?;
            Some(ids.into_iter().map(|id| (id.clone(), fit.contains(&id))).collect::<BTreeMap<String, bool>>())
        }
        None => None,
    };
    let bad = design.tag_problems(blocks.as_ref());
    if !bad.is_empty() {
        for b in &bad {
            eprintln!("{b}");
        }
        return Err(format!("{} page tags disagree with the pages; fix pages.tsv", bad.len()));
    }
    let picks = if update {
        let next = everyday::assign::update(&design, &prev)?;
        let kept = next.iter().filter(|p| prev.contains(p)).count();
        fs::write(dir.join("table.tsv"), everyday::format_table(design.seed, &next)).map_err(|e| e.to_string())?;
        println!("table.tsv: {} entries, {kept} kept, {} new, {} dropped", next.len(), next.len() - kept, prev.len() - kept);
        next
    } else {
        let bad = design.violations(&prev);
        if !bad.is_empty() {
            for b in &bad {
                eprintln!("{b}");
            }
            return Err(format!("{} problems; run `synth everyday --update`", bad.len()));
        }
        prev
    };
    for l in design.summary(&picks).lines() {
        println!("{l}");
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let mut argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.is_empty() || argv[0] == "-h" || argv[0] == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    let cmd = argv.remove(0);
    let mut a = Args { rest: argv };
    let clean_arg = a.value("--clean")?.map(PathBuf::from);
    let clean = clean_arg.clone().unwrap_or_else(|| crate_dir().join("out/clean"));
    let everyday_dir = a.value("--everyday")?.map_or_else(|| crate_dir().join("everyday"), PathBuf::from);
    match cmd.as_str() {
        "pages" => {
            let family = parse_family(&mut a)?;
            let jobs = a.value("--jobs")?.map_or(Ok(6), |s| s.parse::<usize>().map_err(|e| format!("--jobs: {e}")))?;
            let only = a.list("--pages", |s| Some(s.to_string()))?;
            a.done()?;
            render_pages(&clean, family, only.as_deref(), jobs)
        }
        "docs" => {
            let json = a.flag("--json");
            a.done()?;
            list_docs(json)
        }
        "generate" => {
            let set = parse_set(&mut a, SetName::Full)?;
            let out_default = if set == SetName::Everyday { "out-everyday" } else { "out" };
            let out_dir = a.value("--out")?.map_or_else(|| crate_dir().join(out_default), PathBuf::from);
            let clean = clean_arg.unwrap_or_else(|| if set == SetName::Everyday { out_dir.join("clean") } else { clean });
            let seed = a.value("--seed")?.map_or(Ok(20_241_207), |s| s.parse::<u64>().map_err(|e| format!("--seed: {e}")))?;
            let jobs = a.value("--jobs")?.map_or(Ok(6), |s| s.parse::<usize>().map_err(|e| format!("--jobs: {e}")))?;
            let pages = a.list("--pages", |s| Some(s.to_string()))?;
            let family = parse_family(&mut a)?;
            let mut filter = Filter::default();
            if let Some(v) = a.list("--stages", Kind::from_name)? {
                filter.stages = v;
            }
            if let Some(v) = a.list("--severities", Severity::from_name)? {
                filter.severities = v;
            }
            if let Some(v) = a.list("--families", family_from)? {
                filter.families = v;
            }
            a.done()?;
            let picks = match set {
                SetName::Full => None,
                SetName::Everyday => {
                    let (design, picks) = load_everyday(&everyday_dir)?;
                    Some(design.selection(&picks))
                }
            };
            let r =
                generate(&GenOptions { clean_dir: clean, out_dir: out_dir.clone(), seed, jobs, pages, family, filter, picks })?;
            println!(
                "{} variants from {} pages, {:.1} MB, {:.1} s -> {}",
                r.variants,
                r.pages,
                r.bytes as f64 / 1e6,
                r.seconds,
                out_dir.display()
            );
            Ok(())
        }
        "duplex" => {
            let out_dir = a.value("--out")?.map_or_else(|| crate_dir().join("out-duplex"), PathBuf::from);
            let seed = a.value("--seed")?.map_or(Ok(20_241_207), |s| s.parse::<u64>().map_err(|e| format!("--seed: {e}")))?;
            a.done()?;
            let pages = page::load_all(&clean)?;
            let n = duplex::generate(&pages, &out_dir, seed)?;
            println!("{n} sheets ({} images) -> {}", 2 * n, out_dir.display());
            Ok(())
        }
        "stages" => {
            let json = a.flag("--json");
            a.done()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&params::table_json()).map_err(|e| e.to_string())?);
                return Ok(());
            }
            println!("stage (group): parameter  mild | typical | harsh");
            for &k in Kind::EVERY {
                println!("{} ({})", k.name(), k.group().name());
                for &(n, _, r) in &params::table(k) {
                    let f = |x: (f64, f64)| if x.0 == x.1 { format!("{}", x.0) } else { format!("{}..{}", x.0, x.1) };
                    println!("  {n}: {} | {} | {}", f(r[0]), f(r[1]), f(r[2]));
                }
                let notes = params::extra_notes(k);
                if !notes.is_empty() {
                    println!("  ({notes})");
                }
            }
            Ok(())
        }
        "check-pages" => {
            a.done()?;
            let pages = page::load_all(&clean)?;
            println!("page\tlines\tink_px\tink_outside_boxes\toutside_pct\tempty_boxes");
            for p in pages.values() {
                let c = check::ink_in_boxes(p);
                println!(
                    "{}\t{}\t{}\t{}\t{:.2}\t{}",
                    p.id,
                    p.truth.len(),
                    c.ink_pixels,
                    c.outside,
                    100.0 * c.outside as f64 / c.ink_pixels.max(1) as f64,
                    c.empty_boxes
                );
            }
            Ok(())
        }
        "replay" => {
            let to = a.value("--to")?.ok_or("--to FILE is required")?;
            if a.rest.len() != 1 {
                return Err("replay takes one MANIFEST".into());
            }
            let (_, enc) = replay(&PathBuf::from(&a.rest[0]), &clean)?;
            fs::write(&to, &enc.bytes).map_err(|e| format!("{to}: {e}"))?;
            println!("{} bytes ({}) -> {to}", enc.bytes.len(), enc.format);
            Ok(())
        }
        "plan" => {
            let set = parse_set(&mut a, SetName::Everyday)?;
            a.done()?;
            plan_cmd(set, &clean, &everyday_dir)
        }
        "everyday" => {
            let update = a.flag("--update");
            a.done()?;
            everyday_cmd(update, &everyday_dir, clean_arg.as_deref())
        }
        "score" => {
            let set = PathBuf::from(a.value("--set")?.ok_or("--set DIR is required")?);
            let mut readings = Vec::new();
            while let Some(v) = a.value("--readings")? {
                readings.push(Readings::parse(&v));
            }
            if readings.is_empty() {
                return Err("--readings [NAME=]DIR is required (repeat it to compare several)".into());
            }
            check_names(&readings)?;
            let common = a.flag("--common");
            let long = a.value("--long")?;
            let only: Option<BTreeSet<String>> = match a.value("--subset")?.as_deref() {
                None | Some("full") => None,
                Some("everyday") => {
                    let (design, picks) = load_everyday(&everyday_dir)?;
                    Some(design.selection(&picks).iter().map(variant_id).collect())
                }
                Some(other) => return Err(format!("--subset: `{other}` is not full or everyday")),
            };
            a.done()?;
            score_cmd(&set, &readings, only.as_ref(), common, long.as_deref())
        }
        other => Err(format!("unknown command `{other}`\n\n{USAGE}")),
    }
}

/// Score every reading directory against the set and print the long table and the summary tables.
/// Overlapped lines are always scored; only damaged lines are left out of the truth.
/// `only`, when given, restricts the scored variants to those ids; `common` keeps the variants that every
/// reading directory has; the long table goes to the file `long`, or to stdout before the summary.
fn score_cmd(
    set: &std::path::Path,
    readings: &[Readings],
    only: Option<&BTreeSet<String>>,
    common: bool,
    long: Option<&str>,
) -> Result<(), String> {
    let mut rows = collect(set, readings, only)?;
    if common {
        report::common(&mut rows, readings.len());
    }
    let names = report::cfg_names(&rows);
    let table = report::long_tsv(&rows);
    match long {
        Some(path) if path != "-" => fs::write(path, &table).map_err(|e| format!("{path}: {e}"))?,
        _ => println!("{table}"),
    }
    print!("{}", report::summary(&rows, &names));
    print!("{}", report::trap_sections(&rows, &names));
    let unread = rows.iter().filter(|r| r.noread).count();
    if unread > 0 {
        eprintln!("{unread} (reading set, variant) pairs had no reading file: counted as noread, left out of the rates");
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("synth: {e}");
            ExitCode::FAILURE
        }
    }
}
