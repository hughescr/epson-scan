//! `panel pilot|collect|status|report` (see README.md, "Reader panel").

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use panel::collect::{HostedOptions, PngPreparer, run_hosted, watch_codex_quota};
use panel::hosted::{CliReader, TileReader};
use panel::local::{LocalOptions, OVIS, PADDLE, VISION, run_local};
use panel::manifest::{self, Page};
use panel::report::{self, READERS};
use panel::store::Store;
use panel::tiles::Limits;

const USAGE: &str = "usage: panel pilot   [--selected DIR] [--root DIR] [--count N]
       panel collect [--selected DIR] [--root DIR] [--pages FILE] [--readers LIST] [--retry-failed] [--upright]
                     [--workers N] [--attempts N] [--timeout SECS] [--engine-dir DIR] [--quota-stop PCT]
       panel status  [--selected DIR] [--root DIR] [--pages FILE] [--upright]
       panel report  [--selected DIR] [--root DIR] [--pages FILE] [--upright]
       panel orient  [--selected DIR] [--root DIR] [--pages FILE]
       panel consensus [--selected DIR] [--root DIR] [--pages FILE] [--selection FILE] [--explain]
       panel review  [--selected DIR] [--root DIR] [--counts N] [--amounts N] [--sample N] [--audit N] [--audit-other N]
                     [--seed N] [--full] [--rulings FILE] [--out FILE]
       panel locate-check [--selected DIR] [--root DIR]
       panel apply-rulings [--root DIR] [--rulings FILE]
       panel estimate [--root DIR] [--rulings FILE]
       panel rulings-report [--root DIR] [--rulings FILE]
       panel accept  --bucket KEY [--root DIR] [--rulings FILE]
       panel score   --reading DIR [--geometry] [--selected DIR] [--root DIR]
       panel orderfree --reader NAME=DIR [--reader NAME=DIR ...] [--union NAME,NAME ...] [--root DIR] [--out FILE]
       panel diag|diag-design|diag-orderfree --run DIR [--dpi N] [--root DIR] [--out FILE]
       panel diag-missed --run DIR [--extra NAME ...] [--txt NAME ...] [--cands NAME] [--dpi N] [--root DIR] [--out FILE] [--per-page FILE]
       panel paired  --pages FILE --reader BASE=DIR --reader NAME=DIR [--reader NAME=DIR ...] [--root DIR] [--out FILE] [--per-page FILE]
       panel glyph   --pages FILE --run JPGDIR [--out FILE]
       panel periodic --run TOKENSDIR [--out FILE] [--per-page FILE]
       panel detect  --run TOKENSDIR --tokenizer TOKENIZER_JSON [--out FILE] [--per-page FILE]
       panel draft   --pages FILE --run SCANDRUN --tokenizer TOKENIZER_JSON [--tokens TOKENSDIR] [--exclude FILE]
                     [--by-family] [--costs FILE] [--out FILE] [--per-page FILE] [--dump-drafts DIR [--dump-hints DIR]]
LIST: comma-separated reader names (vision,paddle,ovis,haiku,sonnet,opus,luna,terra,sol), or local, hosted, all
--upright: the upright copies of the pages `orient` found turned, in their own store (ROOT/upright)";

/// Hosted readers: name, CLI model alias, goes to OpenAI.
const HOSTED: [(&str, &str, bool); 6] = [
    ("haiku", "haiku", false),
    ("sonnet", "sonnet", false),
    ("opus", "opus", false),
    ("luna", "luna", true),
    ("terra", "terra", true),
    ("sol", "sol", true),
];

const PROXY_HEALTH: &str = "http://127.0.0.1:8317/healthz";

#[allow(clippy::struct_excessive_bools, reason = "one field per command-line switch")]
struct Args {
    command: String,
    selected: PathBuf,
    root: PathBuf,
    pages: Option<PathBuf>,
    readers: Vec<String>,
    retry_failed: bool,
    workers: usize,
    attempts: u32,
    timeout: Duration,
    engine_dir: PathBuf,
    quota_stop: f64,
    count: usize,
    upright: bool,
    selection: PathBuf,
    review: panel::review::ReviewOptions,
    rulings: Option<PathBuf>,
    out: Option<PathBuf>,
    reading: Option<PathBuf>,
    explain: bool,
    bucket: Option<String>,
    geometry: bool,
    run: Option<PathBuf>,
    dpi: Option<String>,
    named: Vec<(String, PathBuf)>,
    unions: Vec<Vec<String>>,
    extra: Vec<String>,
    txt: Vec<String>,
    cands: Option<String>,
    per_page: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
    tokens: Option<PathBuf>,
    exclude: Option<PathBuf>,
    by_family: bool,
    costs: Option<PathBuf>,
    dump_drafts: Option<PathBuf>,
    dump_hints: Option<PathBuf>,
}

fn parse() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let command = it.next().ok_or(USAGE)?;
    let mut a = Args {
        command,
        selected: PathBuf::from("private/corpus/selected"),
        root: PathBuf::from("private/corpus/panel"),
        pages: None,
        readers: READERS.iter().map(|r| (*r).to_owned()).collect(),
        retry_failed: false,
        workers: 4,
        attempts: 2,
        timeout: Duration::from_secs(300),
        engine_dir: PathBuf::from("tools/panel/target/engines"),
        quota_stop: 95.0,
        count: 12,
        upright: false,
        selection: PathBuf::from("private/corpus/selection.json"),
        review: panel::review::ReviewOptions::default(),
        rulings: None,
        out: None,
        reading: None,
        explain: false,
        bucket: None,
        geometry: false,
        run: None,
        dpi: None,
        named: Vec::new(),
        unions: Vec::new(),
        extra: Vec::new(),
        txt: Vec::new(),
        cands: None,
        per_page: None,
        tokenizer: None,
        tokens: None,
        exclude: None,
        by_family: false,
        costs: None,
        dump_drafts: None,
        dump_hints: None,
    };
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--selected" => a.selected = PathBuf::from(val()?),
            "--root" => a.root = PathBuf::from(val()?),
            "--pages" => a.pages = Some(PathBuf::from(val()?)),
            "--readers" => {
                let list = val()?;
                let mut out = Vec::new();
                for name in list.split(',').map(str::trim) {
                    match name {
                        "all" => out.extend(READERS.iter().map(|r| (*r).to_owned())),
                        "local" => out.extend([VISION, PADDLE, OVIS].map(str::to_owned)),
                        "hosted" => out.extend(HOSTED.iter().map(|h| h.0.to_owned())),
                        n if READERS.contains(&n) => out.push(n.to_owned()),
                        n => return Err(format!("unknown reader {n:?}")),
                    }
                }
                out.dedup();
                a.readers = out;
            }
            "--retry-failed" => a.retry_failed = true,
            "--workers" => a.workers = val()?.parse().ok().filter(|n| (1..=16).contains(n)).ok_or("--workers needs 1 to 16")?,
            "--attempts" => a.attempts = val()?.parse().ok().filter(|n| (1..=5).contains(n)).ok_or("--attempts needs 1 to 5")?,
            "--timeout" => {
                a.timeout = Duration::from_secs(
                    val()?.parse().ok().filter(|n| (5..=1800).contains(n)).ok_or("--timeout needs 5 to 1800")?,
                );
            }
            "--engine-dir" => a.engine_dir = PathBuf::from(val()?),
            "--quota-stop" => {
                a.quota_stop =
                    val()?.parse().ok().filter(|v: &f64| (1.0..=100.0).contains(v)).ok_or("--quota-stop needs 1 to 100")?;
            }
            "--count" => a.count = val()?.parse().ok().filter(|n| *n >= 1).ok_or("--count needs a positive number")?,
            "--upright" => a.upright = true,
            "--selection" => a.selection = PathBuf::from(val()?),
            "--sample" => a.review.sample = val()?.parse().ok().ok_or("--sample needs a number")?,
            "--amounts" => a.review.amounts = val()?.parse().ok().ok_or("--amounts needs a number")?,
            "--counts" => a.review.counts = val()?.parse().ok().ok_or("--counts needs a number")?,
            "--audit" => a.review.audit = val()?.parse().ok().ok_or("--audit needs a number")?,
            "--audit-other" => a.review.audit_other = val()?.parse().ok().ok_or("--audit-other needs a number")?,
            "--bucket" => a.bucket = Some(val()?),
            "--geometry" => a.geometry = true,
            "--seed" => a.review.seed = val()?.parse().ok().ok_or("--seed needs a number")?,
            "--full" => a.review.full = true,
            "--explain" => a.explain = true,
            "--rulings" => a.rulings = Some(PathBuf::from(val()?)),
            "--out" => a.out = Some(PathBuf::from(val()?)),
            "--reading" => a.reading = Some(PathBuf::from(val()?)),
            "--run" => a.run = Some(PathBuf::from(val()?)),
            "--dpi" => a.dpi = Some(val()?),
            "--reader" => {
                let v = val()?;
                let (name, dir) =
                    v.split_once('=').filter(|(n, d)| !n.is_empty() && !d.is_empty()).ok_or("--reader needs NAME=DIR")?;
                if name.contains(['/', '|', '+', ',']) {
                    return Err("a --reader name holds none of / | + ,".into());
                }
                a.named.push((name.to_owned(), PathBuf::from(dir)));
            }
            "--union" => a.unions.push(val()?.split(',').map(str::to_owned).collect()),
            "--extra" => {
                let name = val()?;
                if name.is_empty() || name.contains(['/', '|', '+', ',', '.']) {
                    return Err("an --extra name is a folder name under RUN/missed (none of / | + , .)".into());
                }
                a.extra.push(name);
            }
            "--txt" => {
                let name = val()?;
                if name.is_empty() || name.contains(['/', '|', '+', ',', '.']) {
                    return Err("a --txt name is a folder name under RUN/missed (none of / | + , .)".into());
                }
                a.txt.push(name);
            }
            "--cands" => a.cands = Some(val()?),
            "--per-page" => a.per_page = Some(PathBuf::from(val()?)),
            "--tokenizer" => a.tokenizer = Some(PathBuf::from(val()?)),
            "--tokens" => a.tokens = Some(PathBuf::from(val()?)),
            "--exclude" => a.exclude = Some(PathBuf::from(val()?)),
            "--by-family" => a.by_family = true,
            "--costs" => a.costs = Some(PathBuf::from(val()?)),
            "--dump-drafts" => a.dump_drafts = Some(PathBuf::from(val()?)),
            "--dump-hints" => a.dump_hints = Some(PathBuf::from(val()?)),
            _ => return Err(format!("unknown option {flag}\n{USAGE}")),
        }
    }
    Ok(a)
}

/// The manifest's pages, or those listed (one id per line) in `--pages`, in
/// manifest order.
fn pages(a: &Args) -> Result<Vec<Page>, String> {
    let all = listed_pages(a)?;
    if !a.upright {
        return Ok(all);
    }
    let turns = panel::upright::load(&a.root);
    if turns.is_empty() {
        return Err("no orientation.tsv: run `panel orient` first".into());
    }
    Ok(panel::upright::upright_pages(&all, &turns, &a.root))
}

/// The store a command works on: the panel's, or with `--upright` the store of
/// the upright copies.
fn store_root(a: &Args) -> PathBuf {
    if a.upright { a.root.join("upright") } else { a.root.clone() }
}

fn listed_pages(a: &Args) -> Result<Vec<Page>, String> {
    let all = manifest::load(&a.selected.join("manifest.tsv"))?;
    let Some(file) = &a.pages else { return Ok(all) };
    let text = std::fs::read_to_string(file).map_err(|e| format!("cannot read {}: {e}", file.display()))?;
    let wanted: std::collections::HashSet<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let chosen: Vec<Page> = all.into_iter().filter(|p| wanted.contains(p.id.as_str())).collect();
    if chosen.len() != wanted.len() {
        return Err(format!("{} of the {} listed pages are not in the manifest", wanted.len() - chosen.len(), wanted.len()));
    }
    Ok(chosen)
}

fn collect(a: &Args, pages: &[Page], store: &Store) -> Result<(), String> {
    let started = Instant::now();
    let local: Vec<&str> = [VISION, PADDLE, OVIS].into_iter().filter(|r| a.readers.iter().any(|x| x == r)).collect();
    let hosted: Vec<(&str, &str, bool)> = HOSTED.into_iter().filter(|h| a.readers.iter().any(|x| x == h.0)).collect();
    if !local.is_empty() {
        // Every local reader starts from Vision's reading. scand's Vision self-check first: a
        // damaged model for this executable is repaired by removing its model cache and
        // restarting this command; one that stays damaged stops the run (exit status 7)
        // before any reading is stored.
        if let Err(damaged) = scand::vision::health::startup(&mut std::io::stderr()) {
            eprintln!("panel: {damaged}");
            std::process::exit(i32::from(scand::vision::health::EXIT_MODEL_DAMAGED));
        }
        // scand takes only an absolute engine folder.
        let engine_dir = a.engine_dir.canonicalize().map_err(|e| format!("engine folder {}: {e}", a.engine_dir.display()))?;
        let opts = LocalOptions { retry_failed: a.retry_failed, engine_dir, timeout: a.timeout, chunk: 8 };
        let tally = run_local(pages, &local, store, &opts)?;
        eprintln!("panel: local readers done in {:.0} s: {tally:?}", started.elapsed().as_secs_f64());
    }
    if !hosted.is_empty() {
        let base = std::env::var("ANTHROPIC_BASE_URL").unwrap_or_default();
        if !base.starts_with("http://127.0.0.1:") && !base.starts_with("http://localhost:") {
            return Err("ANTHROPIC_BASE_URL is not the local proxy: the OpenAI readers are reached through it".into());
        }
        let program: OsString = std::env::var_os("PANEL_CLAUDE_BIN").filter(|v| !v.is_empty()).unwrap_or_else(|| "claude".into());
        let readers: Vec<Arc<dyn TileReader>> = hosted
            .iter()
            .map(|&(name, model, openai)| {
                Arc::new(CliReader::new(name, model, program.clone(), a.timeout, openai)) as Arc<dyn TileReader>
            })
            .collect();
        let opts =
            HostedOptions { retry_failed: a.retry_failed, workers: a.workers, attempts: a.attempts, ..HostedOptions::default() };
        let stop = AtomicBool::new(false);
        let end = AtomicBool::new(false);
        let watch = hosted.iter().any(|h| h.2);
        let t0 = Instant::now();
        let tally = std::thread::scope(|s| {
            if watch {
                s.spawn(|| watch_codex_quota(PROXY_HEALTH, a.quota_stop, Duration::from_secs(60), &stop, &end));
            }
            let r = run_hosted(pages, &readers, &PngPreparer { limits: Limits::default() }, store, &opts, &stop);
            end.store(true, Ordering::Relaxed);
            r
        })?;
        eprintln!("panel: hosted readers done in {:.0} s: {tally:?}", t0.elapsed().as_secs_f64());
        if stop.load(Ordering::Relaxed) {
            eprintln!("panel: the OpenAI readers stopped at the quota limit; their remaining pages are pending");
        }
    }
    println!("{}", report::status_table(&store.records()?, pages));
    Ok(())
}

/// Write `text` to `path`, readable by the owner only.
fn write_private(path: &std::path::Path, text: &str) -> Result<(), String> {
    panel::store::write_private(path, text.as_bytes())
}

fn run() -> Result<(), String> {
    let a = parse()?;
    match a.command.as_str() {
        "pilot" => {
            let all = manifest::load(&a.selected.join("manifest.tsv"))?;
            let chosen = panel::pilot::select(&all, a.count);
            let store = Store::open(&a.root)?;
            let path = store.root().join("pilot.txt");
            let list: String = chosen.iter().flat_map(|p| [p.id.as_str(), "\n"]).collect();
            write_private(&path, &list)?;
            println!("{} pilot pages written to {}", chosen.len(), path.display());
            for p in &chosen {
                println!(
                    "  kind {:<22} dpi {:<8} hw {:<16} colour {:<8} capture {:<8} {}x{}",
                    p.kind,
                    p.dpi_band(),
                    p.handwriting,
                    p.colour,
                    p.capture,
                    p.width,
                    p.height
                );
            }
            Ok(())
        }
        "collect" => {
            let pages = pages(&a)?;
            let store = Store::open(&store_root(&a))?;
            collect(&a, &pages, &store)
        }
        "status" => {
            let pages = pages(&a)?;
            let store = Store::open(&store_root(&a))?;
            println!("{}", report::status_table(&store.records()?, &pages));
            Ok(())
        }
        "orient" => {
            let pages = listed_pages(&a)?;
            let t0 = Instant::now();
            let rows = panel::upright::run(&pages, &a.root, 8)?;
            let mut classes: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
            for r in &rows {
                *classes.entry(format!("{} ({})", r.class(), r.action)).or_default() += 1;
            }
            println!("orientation of {} pages in {:.0} s:", rows.len(), t0.elapsed().as_secs_f64());
            for (k, v) in classes {
                println!("  {k:<28} {v}");
            }
            Ok(())
        }
        "consensus" => {
            let pages = listed_pages(&a)?;
            // `--explain` writes nothing: the stores are opened for reading.
            let open = |p: &std::path::Path| if a.explain { Store::open_existing(p) } else { Store::open(p) };
            let store = open(&a.root)?;
            let up_root = a.root.join("upright");
            let upright = if up_root.join("runs.jsonl").is_file() { Some(open(&up_root)?) } else { None };
            let selection = a.selection.is_file().then_some(a.selection.as_path());
            let run = panel::reference::Run { root: &a.root, pages: &pages, store: &store, upright: upright.as_ref(), selection };
            if a.explain {
                println!("{}", panel::reference::explain(&run)?);
                return Ok(());
            }
            let text = panel::reference::build(&run)?;
            println!("{text}");
            eprintln!("panel: reference written under {}", a.root.join("reference").display());
            Ok(())
        }
        "review" => {
            let pages = listed_pages(&a)?;
            let refdir = a.root.join("reference");
            let lookup = panel::review::image_lookup(&refdir, &a.root, &pages)?;
            let geo = panel::review::geometry_lookup(&refdir, &a.root, &pages)?;
            let mut opts = a.review.clone();
            if let Some(file) = &a.rulings {
                opts.prior = Some(panel::review::read_prior(&refdir, file)?);
            }
            let t0 = Instant::now();
            let built = panel::review::build(&refdir, &lookup, &geo, &opts)?;
            let path = a.out.clone().unwrap_or_else(|| a.root.join("review").join("review.html"));
            let frame = panel::review::write(&path, &built)?;
            let generation = panel::reference::load_generation(&refdir)?;
            let algorithm = panel::review::load_algorithm(&refdir).unwrap_or_else(|| "not recorded".into());
            println!(
                "review page: {} items on {} pages (sample seed {}, review {}); {:.1} MB, {:.0} s",
                built.items,
                built.pages,
                a.review.seed,
                built.frame.as_ref().map_or_else(String::new, panel::review::Frame::review_id),
                built.html.len() as f64 / 1e6,
                t0.elapsed().as_secs_f64()
            );
            println!(
                "  drawn from the reference as stored: generation {}, built by {algorithm} (this program's consensus is {})",
                &generation[..16],
                panel::consensus::ALGO_VERSION
            );
            println!("  frame: {frame}");
            #[allow(clippy::items_after_statements)]
            type L = panel::review::locate::Class;
            let n = |c: L| built.classes.get(&c).copied().unwrap_or(0);
            println!(
                "  location: 1 exact {} + word found {}, 2 on a located line {}, 3 between located words {}, \
                 4 no reliable location {} + cannot be located {}",
                n(L::Exact),
                n(L::Found),
                n(L::Line),
                n(L::Region),
                n(L::Unplaced),
                n(L::Whole)
            );
            let doubts: Vec<String> = built.doubts.iter().map(|(d, n)| format!("{d} {n}")).collect();
            let a = built.region_apart;
            println!(
                "  no reliable location, why: {}; class 3 between two anchors, how far apart (centres, line heights): \
                 <1 {}, <2 {}, <5 {}, <10 {}, <25 {}, more {}",
                if doubts.is_empty() { "none".to_owned() } else { doubts.join(", ") },
                a[0],
                a[1],
                a[2],
                a[3],
                a[4],
                a[5]
            );
            if opts.prior.is_some() {
                let p = |c: L| built.prior_place.get(&c).copied().unwrap_or(0);
                println!(
                    "  prior rulings: {} attached, {} stale (candidates differ), {} for no item (kept in the export); \
                     marked wrong place: {} now exact, {} found, {} line, {} region, {} no reliable location, {} cannot be \
                     located; {} shown at another place now, re-queued first",
                    built.prior_attached,
                    built.prior_stale,
                    built.prior_outside,
                    p(L::Exact),
                    p(L::Found),
                    p(L::Line),
                    p(L::Region),
                    p(L::Unplaced),
                    p(L::Whole),
                    built.requeued
                );
                println!(
                    "  asked again since scheme {}: {} earlier rulings reopened; {} superseded rulings of the file kept in the export",
                    panel::review::REASK_SCHEME,
                    built.reopened,
                    built.superseded
                );
            }
            let s = built.signals;
            println!(
                "  tabular items by signal: rebuilt-row support {}, line order uncertain {}, line is a rebuilt row {}, grid of aligned cells {}",
                s[0], s[1], s[2], s[3]
            );
            let g = built.groups;
            println!(
                "  queue: re-queued {}, asked again {}, audit {}, dispute {}, no location (class 4) {}",
                g[0], g[1], g[2], g[3], g[4]
            );
            println!(
                "  {:<28} {:>6} {:>6} {:>6} {:>6} {:>6} {:>8} {:>6} {:>6} {:>6}",
                "bucket, drawn items", "drawn", "frag.", "table", "row", "header", "reopened", "kept", "done", "open"
            );
            let mut sum = panel::review::ItemCounts::default();
            for (k, c) in &built.items_by_bucket {
                println!(
                    "  {:<28} {:>6} {:>6} {:>6} {:>6} {:>6} {:>8} {:>6} {:>6} {:>6}",
                    k.label(),
                    c.drawn,
                    c.fragments,
                    c.tabular,
                    c.rows,
                    c.headers,
                    c.reopened,
                    c.kept,
                    c.done,
                    c.open
                );
                sum.drawn += c.drawn;
                sum.fragments += c.fragments;
                sum.tabular += c.tabular;
                sum.rows += c.rows;
                sum.headers += c.headers;
                sum.reopened += c.reopened;
                sum.kept += c.kept;
                sum.done += c.done;
                sum.open += c.open;
            }
            println!(
                "  {:<28} {:>6} {:>6} {:>6} {:>6} {:>6} {:>8} {:>6} {:>6} {:>6}",
                "all", sum.drawn, sum.fragments, sum.tabular, sum.rows, sum.headers, sum.reopened, sum.kept, sum.done, sum.open
            );
            println!(
                "  as the page opens: {} items counted, {} done, {} open in the queue; set aside: {} with no reliable location \
                 and no answer (left out of the queue and the counts, no ruling recorded; a box on the page brings them back)",
                built.items - built.set_aside,
                sum.done,
                sum.open - built.set_aside,
                built.set_aside
            );
            if let Some(s) = built.scaling {
                println!(
                    "  crops at {:.0} dpi (whole pages {:.0} dpi, never below {:.0}), JPEG quality {:.2}",
                    s.crop_dpi,
                    s.whole_dpi,
                    panel::review::MIN_DPI,
                    s.quality
                );
            }
            println!(
                "  {:<28} {:>7} {:>7} {:>6}  what the sample can tell (one-sided 95 %, finite population)",
                "bucket, in review order", "exist", "shown", "pages"
            );
            for (k, exist, shown, p) in &built.buckets {
                println!("  {:<28} {exist:>7} {shown:>7} {p:>6}  {}", k.label(), panel::review::sample_power(*shown, *exist));
            }
            if built.html.len() > panel::review::PAGE_BUDGET {
                println!(
                    "note: the page is larger than {} MB even at the lowest scaling; smaller samples keep it lighter",
                    panel::review::PAGE_BUDGET / 1_000_000
                );
            }
            println!("open it with: open {}", path.display());
            Ok(())
        }
        "locate-check" => {
            let pages = listed_pages(&a)?;
            let refdir = a.root.join("reference");
            let geo = panel::review::geometry_lookup(&refdir, &a.root, &pages)?;
            print!("{}", panel::review::locate_check(&refdir, &geo)?.table());
            let outlines = panel::review::shown_check(&refdir, &geo)?;
            print!("{}", outlines.table());
            print!("{}", panel::review::fragment_check(&refdir)?.table());
            // The readings, read only: the rows the consensus rebuilt.
            let store = Store::open_existing(&a.root)?;
            let up_root = a.root.join("upright");
            let upright = if up_root.join("runs.jsonl").is_file() { Some(Store::open_existing(&up_root)?) } else { None };
            print!("{}", panel::review::table_check(&a.root, &pages, &store, upright.as_ref())?.table());
            match outlines.violations() {
                0 => Ok(()),
                n => Err(format!("{n} items claim a place with no outline in view (see the outline check)")),
            }
        }
        "accept" => {
            let refdir = a.root.join("reference");
            let file = a.rulings.clone().unwrap_or_else(|| a.root.join("review").join("rulings.json"));
            let key = a.bucket.clone().ok_or("accept needs --bucket KEY")?;
            let r = panel::review::accept(&refdir, &file, &key)?;
            println!("bucket {key}: {} tokens accepted by sample on {} pages; {} already ruled kept", r.tokens, r.pages, r.ruled);
            Ok(())
        }
        "apply-rulings" => {
            let refdir = a.root.join("reference");
            let file = a.rulings.clone().unwrap_or_else(|| a.root.join("review").join("rulings.json"));
            let r = panel::review::apply_rulings(&refdir, &file)?;
            println!(
                "rulings applied {} (of them from an earlier reference {}), already applied {}, skipped {}, wrong place shown {}, stale {}, pages changed {}",
                r.applied, r.rebound, r.unchanged, r.skipped, r.wrong_place, r.stale, r.pages
            );
            Ok(())
        }
        "rulings-report" => {
            let refdir = a.root.join("reference");
            let file = a.rulings.clone().unwrap_or_else(|| a.root.join("review").join("rulings.json"));
            print!("{}", panel::review::rulings_report(&refdir, &file)?.table());
            Ok(())
        }
        "estimate" => {
            let refdir = a.root.join("reference");
            let file = a.rulings.clone().unwrap_or_else(|| a.root.join("review").join("rulings.json"));
            print!("{}", panel::review::estimate(&refdir, &file)?.table());
            Ok(())
        }
        "score" => {
            let dir = a.reading.clone().ok_or("score needs --reading DIR")?;
            let evidence = if a.geometry {
                // The panel's readings, read only: the row evidence per page.
                let pages = listed_pages(&a)?;
                let store = Store::open_existing(&a.root)?;
                let up_root = a.root.join("upright");
                let upright = if up_root.join("runs.jsonl").is_file() { Some(Store::open_existing(&up_root)?) } else { None };
                let turns = panel::upright::load(&a.root);
                let (inputs, _, _) = panel::reference::load_inputs(&store, upright.as_ref(), &pages, &turns, &a.root)?;
                Some(
                    inputs
                        .iter()
                        .map(|i| {
                            let ev = panel::rows::Bigrams::of(
                                i.readings.iter().enumerate().filter_map(|(r, rd)| rd.as_ref().map(|rd| (r, rd))),
                            );
                            (i.page.id.clone(), ev)
                        })
                        .collect::<std::collections::HashMap<_, _>>(),
                )
            } else {
                None
            };
            println!("{}", panel::score::score_dir(&a.root.join("reference"), &dir, evidence.as_ref())?);
            Ok(())
        }
        "orderfree" => {
            if a.named.is_empty() {
                return Err("orderfree needs at least one --reader NAME=DIR".into());
            }
            let table = panel::orderfree::run_dirs(&a.root.join("reference"), &a.named, &a.unions)?;
            match &a.out {
                Some(path) => write_private(path, &table)?,
                None => print!("{table}"),
            }
            Ok(())
        }
        "diag" | "diag-design" | "diag-orderfree" => {
            let run =
                a.run.clone().ok_or("diag needs --run DIR (a folder with dpi.tsv, jpg/, diag/dump and the recorded runs)")?;
            let replay = match a.command.as_str() {
                "diag-design" => panel::diag::run_design,
                "diag-orderfree" => panel::diag::run_orderfree,
                _ => panel::diag::run,
            };
            let table = replay(&a.root, &run, a.dpi.as_deref())?;
            match &a.out {
                Some(path) => write_private(path, &table)?,
                None => print!("{table}"),
            }
            Ok(())
        }
        "paired" => {
            let pages = a.pages.clone().ok_or("paired needs --pages FILE (page_id<TAB>group)")?;
            let (table, rows) = panel::paired::run(&a.root.join("reference"), &pages, &a.named, a.per_page.is_some())?;
            if let Some(path) = &a.per_page {
                write_private(path, &rows)?;
            }
            match &a.out {
                Some(path) => write_private(path, &table)?,
                None => print!("{table}"),
            }
            Ok(())
        }
        "glyph" => {
            let pages = a.pages.clone().ok_or("glyph needs --pages FILE (page_id<TAB>group)")?;
            let jpg = a.run.clone().ok_or("glyph needs --run JPGDIR")?;
            if !scand::vision::health::check().usable() {
                return Err("glyph needs a healthy Vision model".into());
            }
            let table = panel::glyph::run(&pages, &jpg)?;
            match &a.out {
                Some(path) => write_private(path, &table)?,
                None => print!("{table}"),
            }
            Ok(())
        }
        "periodic" => {
            let dir = a.run.clone().ok_or("periodic needs --run DIR (ovis-read --out's folder)")?;
            let (table, rows) = panel::periodic::run(&dir, a.per_page.is_some())?;
            if let Some(path) = &a.per_page {
                write_private(path, &rows)?;
            }
            match &a.out {
                Some(path) => write_private(path, &table)?,
                None => print!("{table}"),
            }
            Ok(())
        }
        "detect" => {
            let dir = a.run.clone().ok_or("detect needs --run DIR (ovis-read --out's folder)")?;
            let tokenizer = a.tokenizer.clone().ok_or("detect needs --tokenizer FILE (the model's tokenizer.json)")?;
            let (table, rows) = panel::detect::run(&dir, &tokenizer)?;
            if let Some(path) = &a.per_page {
                write_private(path, &rows)?;
            }
            match &a.out {
                Some(path) => write_private(path, &table)?,
                None => print!("{table}"),
            }
            Ok(())
        }
        "draft" => {
            let o = panel::draft::Options {
                pages: a.pages.clone().ok_or("draft needs --pages FILE (page_id<TAB>group, as the run read them)")?,
                run: a.run.clone().ok_or("draft needs --run DIR (a scand run folder with json/, logs/ and rd/)")?,
                tokens: a.tokens.clone(),
                tokenizer: a.tokenizer.clone().ok_or("draft needs --tokenizer FILE (the model's tokenizer.json)")?,
                exclude: a.exclude.clone(),
                by_family: a.by_family,
                costs: a.costs.clone(),
            };
            if let Some(dir) = &a.dump_drafts {
                print!("{}", panel::draft::dump_drafts(&o, dir, a.dump_hints.as_deref())?);
                return Ok(());
            }
            if a.dump_hints.is_some() {
                return Err("--dump-hints goes with --dump-drafts".into());
            }
            let (table, rows) = panel::draft::run(&o)?;
            if let Some(path) = &a.per_page {
                write_private(path, &rows)?;
            }
            match &a.out {
                Some(path) => write_private(path, &table)?,
                None => print!("{table}"),
            }
            Ok(())
        }
        "diag-missed" => {
            let run = a
                .run
                .clone()
                .ok_or("diag-missed needs --run DIR (a folder with dpi.tsv, jpg/, diag/dump and the recorded runs)")?;
            let recorded = panel::diag::Recorded { extra: a.extra.clone(), txt: a.txt.clone(), cands: a.cands.clone() };
            let (table, per_page) = panel::diag::run_missed(&a.root, &run, a.dpi.as_deref(), &recorded)?;
            if let Some(path) = &a.per_page {
                write_private(path, &per_page)?;
            }
            match &a.out {
                Some(path) => write_private(path, &table)?,
                None => print!("{table}"),
            }
            Ok(())
        }
        "report" => {
            let pages = pages(&a)?;
            let store = Store::open(&store_root(&a))?;
            let t0 = Instant::now();
            let computed = report::compute(&store, &pages)?;
            let mut text = report::status_table(&store.records()?, &pages);
            text.push('\n');
            text.push_str(&report::agreement_report(&computed));
            let suffix =
                a.pages.as_ref().and_then(|p| p.file_stem()).map(|s| format!("-{}", s.to_string_lossy())).unwrap_or_default();
            let (txt, tsv) =
                (store.root().join(format!("agreement{suffix}.txt")), store.root().join(format!("agreement-pages{suffix}.tsv")));
            write_private(&txt, &text)?;
            write_private(&tsv, &report::pages_tsv(&computed))?;
            println!("{text}");
            eprintln!("panel: report written to {} and {} in {:.1} s", txt.display(), tsv.display(), t0.elapsed().as_secs_f64());
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("panel: {e}");
            ExitCode::FAILURE
        }
    }
}
