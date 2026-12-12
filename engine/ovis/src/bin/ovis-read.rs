//! Reads page images to text with the engine and prints per-phase timings.
//!
//! Usage: ovis-read [--pages N] [--runs R] [--warmup W] [--batch B] [--rows R]
//!                  [--kv-budget-mib M] [--max-pixels P] [--max-tokens T] [--repeat-span S]
//!                  [--raw] [--out DIR] [--ref REFDUMP_DIR] [--truth] [--vision-f32] IMAGE...
//!
//! `--repeat-span S` sets the runaway guard (`ReadOptions::repeat_span`; 0: off).
//! `--out DIR` writes each image's text to `DIR/<stem>.md` and its output
//! token ids (space-separated, the stop token included) to `DIR/<stem>.tokens`.
//! `--vision-f32` runs the vision encoder at reference precision (about 3x
//! slower) instead of the default f16-operand path.
//! `--spec-drafts FILE` (developer option, off by default) decodes in
//! speculative verify rounds, replaying the proposals of FILE (`panel draft
//! --dump-drafts`, format in `ovis_engine::spec`) for each image whose file
//! stem is a page id there; the tokens are the same as without it.
//! `--spec-live` decodes in verify rounds with proposals drafted while the
//! pages decode (`ReadOptions::live`, as `ovis-serve` does for a request
//! that asks for `spec`), each page's hint read from `DIR/<file stem>.txt`
//! with `--hints DIR` (`panel draft --dump-hints`; no file: no hint). With
//! `--rows P` it decodes P pages together. Each run prints one `run` line
//! (decode GPU and wall seconds, output tokens, steps) and, with either
//! option, the verify rounds' tokens-per-round and rows-per-round counts.
//!
//! Pages cycle through the given images until there are N (default: one
//! per image). The first W runs (default 1) are warm-up; timings are the
//! minimum over the R measured runs (default 1). Repeats of the same image must produce the
//! same text whatever their position in the job (checked and reported).
//! `--ref` compares each image's raw text with `<dir>/<image_ext>/text.md`
//! (an mlx-vlm reference dump). `--truth` scores each image's text against
//! the ground truth `<image stem>.txt` next to the image (word errors).
//!
//! Profiling (see `ovis_engine::profile`): env `OVIS_PROFILE=cb` records the
//! command-buffer timeline, any other value (except `0`/`off`) also times
//! every dispatch; the report covers the measured runs (warm-up excluded).
//! `OVIS_PROFILE_TRACE=FILE` writes the timeline as CSV. A digest of every
//! page's output tokens is printed per run so profiled and unprofiled runs
//! can be compared.

use std::collections::HashMap;
use std::path::Path;

use ovis_engine::{Engine, PageText, ReadOptions, Timings, profile};

const USAGE: &str = "usage: ovis-read [--pages N] [--runs R] [--warmup W] [--batch B] [--rows R] [--kv-budget-mib M] [--max-pixels P] [--max-tokens T] [--repeat-span S] [--raw] [--out DIR] [--ref DIR] [--truth] [--vision-f32] [--spec-drafts FILE | --spec-live [--hints DIR]] IMAGE...";

struct Args {
    pages: Option<usize>,
    runs: usize,
    warmup: usize,
    opts: ReadOptions,
    out: Option<String>,
    refdir: Option<String>,
    truth: bool,
    vision_f32: bool,
    spec_drafts: Option<String>,
    spec_live: bool,
    hints: Option<String>,
    images: Vec<String>,
}

fn num(v: Option<String>) -> Result<usize, String> {
    v.ok_or(USAGE)?.parse().map_err(|e| format!("{e}"))
}

fn parse() -> Result<Args, String> {
    let mut a = Args {
        pages: None,
        runs: 1,
        warmup: 1,
        opts: ReadOptions::default(),
        out: None,
        refdir: None,
        truth: false,
        vision_f32: false,
        spec_drafts: None,
        spec_live: false,
        hints: None,
        images: vec![],
    };
    let mut it = std::env::args().skip(1);
    while let Some(s) = it.next() {
        match s.as_str() {
            "--pages" => a.pages = Some(num(it.next())?),
            "--runs" => a.runs = num(it.next())?.max(1),
            "--warmup" => a.warmup = num(it.next())?,
            "--batch" => a.opts.batch = num(it.next())?,
            "--rows" => a.opts.decode_rows = num(it.next())?,
            "--kv-budget-mib" => a.opts.kv_budget = num(it.next())?.checked_mul(1 << 20).ok_or(USAGE)?,
            "--max-pixels" => a.opts.max_pixels = num(it.next())?,
            "--max-tokens" => a.opts.max_tokens = num(it.next())?,
            "--repeat-span" => a.opts.repeat_span = num(it.next())?,
            "--raw" => a.opts.postprocess = false,
            "--out" => a.out = Some(it.next().ok_or(USAGE)?),
            "--ref" => a.refdir = Some(it.next().ok_or(USAGE)?),
            "--truth" => a.truth = true,
            "--vision-f32" => a.vision_f32 = true,
            "--spec-drafts" => a.spec_drafts = Some(it.next().ok_or(USAGE)?),
            "--spec-live" => a.spec_live = true,
            "--hints" => a.hints = Some(it.next().ok_or(USAGE)?),
            "-h" | "--help" => return Err(USAGE.into()),
            _ => a.images.push(s),
        }
    }
    if a.images.is_empty() || (a.spec_live && a.spec_drafts.is_some()) || (a.hints.is_some() && !a.spec_live) {
        return Err(USAGE.into());
    }
    Ok(a)
}

fn stem(p: &str) -> String {
    Path::new(p).file_name().map(|s| s.to_string_lossy().replace('.', "_")).unwrap_or_default()
}

/// FNV-1a over every page's output tokens (errors hash as a marker).
fn token_digest(res: &[Result<PageText, ovis_engine::Error>]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |v: u64| {
        for b in v.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    for r in res {
        match r {
            Ok(p) => {
                eat(p.tokens.len() as u64);
                p.tokens.iter().for_each(|&t| eat(t as u64));
            }
            Err(_) => eat(u64::MAX),
        }
    }
    h
}

/// min / median / max of `v` divided by `per`.
fn mmm(v: &[f64], per: f64) -> (f64, f64, f64) {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    let med = if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) };
    (s[0] / per, med / per, s[n - 1] / per)
}

fn main() -> Result<(), String> {
    let mut args = parse()?;
    let t = std::time::Instant::now();
    let mut eng = Engine::load(&ovis_engine::default_model_dir()).map_err(|e| e.to_string())?;
    if args.vision_f32 {
        eng.model.vision.precision = ovis_engine::vision::Precision::F32;
    }
    let load_s = t.elapsed().as_secs_f64();
    let files: Vec<Vec<u8>> = args.images.iter().map(|p| std::fs::read(p).map_err(|e| format!("{p}: {e}"))).collect::<Result<_, _>>()?;
    let n = args.pages.unwrap_or(files.len());
    let pages: Vec<&[u8]> = (0..n).map(|i| files[i % files.len()].as_slice()).collect();
    if let Some(path) = &args.spec_drafts {
        let f = ovis_engine::spec::load(Path::new(path))?;
        let id = |p: &str| Path::new(p).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let per: Vec<_> = (0..n).map(|i| f.pages.get(&id(&args.images[i % files.len()])).cloned()).collect();
        println!("verify rounds: k {} ({}), proposals for {} of {n} pages", f.k, f.drafter, per.iter().filter(|p| p.is_some()).count());
        args.opts.spec = Some(ovis_engine::spec::Replay { k: f.k, pages: per });
    }
    if args.spec_live {
        let id = |p: &str| Path::new(p).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let hint =
            |i: usize| args.hints.as_ref().and_then(|d| std::fs::read_to_string(Path::new(d).join(format!("{}.txt", id(&args.images[i % files.len()])))).ok());
        let hints: Vec<Option<String>> = (0..n).map(hint).collect();
        let live = ovis_engine::spec::Live { hints, ..ovis_engine::spec::Live::default() };
        let t = std::time::Instant::now();
        let tok = eng.tokenizer().map(|_| t.elapsed().as_secs_f64());
        println!("verify rounds: k {} live, at most {} pages; {live:?}; tokenizer {tok:?} s", live.k, live.max_pages);
        args.opts.live = Some(live);
    }
    println!(
        "device {} | load {load_s:.3}s | {n} pages | max_pixels {} | batch {} | decode rows {} | max_tokens {}",
        eng.model.gpu.device_name(),
        args.opts.max_pixels,
        args.opts.batch,
        args.opts.decode_rows,
        args.opts.max_tokens
    );
    let mut best: Option<Timings> = None;
    let mut all: Vec<Timings> = Vec::new();
    let mut digests: Vec<u64> = Vec::new();
    let level = eng.model.gpu.profile_level();
    let trace_path = std::env::var("OVIS_PROFILE_TRACE").ok().filter(|_| level.is_some());
    let mut prof_runs: Vec<profile::Summary> = Vec::new();
    let mut trace = String::from(profile::TRACE_HEADER);
    trace.push('\n');
    let mut last = Vec::new();
    // Profile records of anything before the first run (engine load).
    let _ = eng.model.gpu.take_profile();
    for run in 0..args.warmup + args.runs {
        let (res, tm) = eng.read_pages_timed(&pages, &args.opts);
        digests.push(token_digest(&res));
        let d = &tm.decode;
        println!(
            "run {run}{}: decode gpu {:.3} s wall {:.3} s | output tokens {} | steps {} | row-steps {} | bank copies {:.4} s",
            if run < args.warmup { " (warm-up)" } else { "" },
            tm.decode_gpu,
            tm.decode_wall,
            tm.out_tokens,
            tm.decode_steps,
            d.row_steps,
            d.copy_s
        );
        if args.opts.spec.is_some() || args.opts.live.is_some() {
            let rounds: usize = d.round_tokens.iter().sum();
            let tokens: usize = d.round_tokens.iter().enumerate().map(|(t, &c)| if t == 0 { 8 * c } else { t * c }).sum();
            let fmt = |v: &[usize], skip: usize| v.iter().enumerate().skip(skip).map(|(i, c)| format!("{i}:{c}")).collect::<Vec<_>>().join(" ");
            println!(
                "  page-rounds {rounds}, {:.3} tokens per page-round (8+: {}); proposed {} accepted {}; tokens per page-round {}; rows per round {}",
                tokens as f64 / rounds.max(1) as f64,
                d.round_tokens[0],
                d.drafted,
                d.accepted,
                fmt(&d.round_tokens, 1),
                fmt(&d.round_rows, 1)
            );
        }
        if let Some(rec) = eng.model.gpu.take_profile()
            && run >= args.warmup
        {
            prof_runs.push(rec.summarize());
            if trace_path.is_some() {
                trace += &rec.trace_csv(run - args.warmup);
            }
        }
        if run >= args.warmup {
            all.push(tm);
            best = Some(match best {
                None => tm,
                Some(b) => Timings {
                    cpu_prep: b.cpu_prep.min(tm.cpu_prep),
                    prep_wait: b.prep_wait.min(tm.prep_wait),
                    vision: b.vision.min(tm.vision),
                    embed: b.embed.min(tm.embed),
                    prefill: b.prefill.min(tm.prefill),
                    decode_gpu: b.decode_gpu.min(tm.decode_gpu),
                    decode_wall: b.decode_wall.min(tm.decode_wall),
                    detok: b.detok.min(tm.detok),
                    total: b.total.min(tm.total),
                    ..b
                },
            });
        }
        last = res;
    }
    let b = best.expect("at least one run");
    let per = |x: f64| x / n as f64;
    println!("\n{:34} {:>10} {:>12}   (min over {} runs; then s / page min / median / max)", "phase", "job s", "s / page", args.runs);
    let col = |f: &dyn Fn(&Timings) -> f64| all.iter().map(f).collect::<Vec<f64>>();
    for (name, v, runs) in [
        ("CPU decode+resize+patchify", b.cpu_prep, col(&|t| t.cpu_prep)),
        ("  of which not overlapped", b.prep_wait, col(&|t| t.prep_wait)),
        ("vision encoder (GPU)", b.vision, col(&|t| t.vision)),
        ("embedding (GPU)", b.embed, col(&|t| t.embed)),
        ("text prefill (GPU)", b.prefill, col(&|t| t.prefill)),
        ("decode (GPU)", b.decode_gpu, col(&|t| t.decode_gpu)),
        ("decode (wall)", b.decode_wall, col(&|t| t.decode_wall)),
        ("detokenise + clean-up (CPU)", b.detok, col(&|t| t.detok)),
        ("total (wall)", b.total, col(&|t| t.total)),
    ] {
        let (lo, med, hi) = mmm(&runs, n as f64);
        println!("{name:34} {v:10.3} {:12.4}   {lo:.4} / {med:.4} / {hi:.4}", per(v));
    }
    println!("token digest {:016x} (all runs equal: {})", digests[0], digests.iter().all(|&d| d == digests[0]));
    if let Some(level) = level {
        println!("\n{}", profile::report(&prof_runs, n as f64, level));
        if let Some(p) = &trace_path {
            std::fs::write(p, &trace).map_err(|e| format!("{p}: {e}"))?;
        }
    }
    println!(
        "output tokens {} | decode steps {} on {} row(s) | {:.0} tok/s aggregate decode",
        b.out_tokens,
        b.decode_steps,
        b.rows,
        b.out_tokens.saturating_sub(n) as f64 / b.decode_wall.max(1e-9)
    );
    // Per-image results and cross-position determinism.
    let mut first_text: HashMap<usize, String> = HashMap::new();
    let mut mismatches = 0;
    for (i, r) in last.iter().enumerate() {
        let img = i % files.len();
        match r {
            Ok(p) => {
                if let Some(t0) = first_text.get(&img) {
                    if *t0 != p.text {
                        mismatches += 1;
                        println!("page {i} ({}): text differs from the same image at an earlier position", args.images[img]);
                    }
                    continue;
                }
                first_text.insert(img, p.text.clone());
                let mut line = format!("{:28} {} tokens, stopped {}, {} chars", stem(&args.images[img]), p.tokens.len(), p.stopped, p.text.chars().count());
                if let Some(dir) = &args.refdir {
                    let rp = Path::new(dir).join(stem(&args.images[img])).join("text.md");
                    match std::fs::read_to_string(&rp) {
                        Ok(want) => line += &format!(", raw identical to reference: {}", want == p.raw),
                        Err(_) => line += ", (no reference)",
                    }
                }
                if args.truth {
                    let tp = Path::new(&args.images[img]).with_extension("txt");
                    match std::fs::read_to_string(&tp) {
                        Ok(truth) => {
                            let e = ovis_engine::score::word_errors(&truth, &p.text);
                            line += &format!(", word errors {}/{} ({:.2}%)", e.errors(), e.ref_words, 100.0 * e.rate());
                        }
                        Err(_) => line += ", (no ground truth)",
                    }
                }
                println!("{line}");
                if let Some(dir) = &args.out {
                    let path = Path::new(dir).join(format!("{}.md", stem(&args.images[img])));
                    std::fs::write(&path, &p.text).map_err(|e| format!("{}: {e}", path.display()))?;
                    let ids: Vec<String> = p.tokens.iter().map(i32::to_string).collect();
                    let path = Path::new(dir).join(format!("{}.tokens", stem(&args.images[img])));
                    std::fs::write(&path, ids.join(" ") + "\n").map_err(|e| format!("{}: {e}", path.display()))?;
                }
            }
            Err(e) => println!("page {i} ({}): error {e}", args.images[img]),
        }
    }
    if n > files.len() {
        println!("repeated pages identical to their first occurrence: {}", if mismatches == 0 { "yes" } else { "NO" });
    }
    Ok(())
}
