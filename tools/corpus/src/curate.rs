//! The curation commands, run on the survey's output folder:
//!
//! ```text
//! corpus triage          --dir DIR [--threads N<=6] [--cap N] [--dpi N] [--limit N] [--include-repos]
//! corpus sample          --dir DIR [--rules FILE] [--target-pages N] [--per-stratum N] [--seed N] [--include-repos]
//!                        [--hw-per-grade N] [--hw-candidates N]
//! corpus gallery         --dir DIR [--threads N<=6]
//! corpus apply-selection --dir DIR (SELECTION.json | --approve-proposal SAMPLE.json)
//! ```
//!
//! Progress and summaries print counts only, never names or text.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use crate::lists::{ListFilter, read_docs};
use crate::triage::{Reader, TriageConfig, VisionReader, triage_all};

pub const COMMANDS: [&str; 4] = ["triage", "sample", "gallery", "apply-selection"];

const USAGE: &str = "usage:\n  corpus triage --dir DIR [--threads N<=6] [--cap N] [--dpi N] [--limit N] [--include-repos]\n  \
                     corpus sample --dir DIR [--rules FILE] [--target-pages N] [--per-stratum N] [--seed N] [--include-repos]\n          \
                     [--hw-per-grade N] [--hw-candidates N]\n  \
                     corpus gallery --dir DIR [--threads N<=6]\n  \
                     corpus apply-selection --dir DIR (SELECTION.json | --approve-proposal SAMPLE.json)";

#[derive(Debug, Default)]
struct Opts {
    dir: Option<PathBuf>,
    threads: Option<usize>,
    cap: Option<usize>,
    dpi: Option<f64>,
    limit: Option<usize>,
    include_repos: bool,
    rules: Option<PathBuf>,
    target_pages: Option<usize>,
    per_stratum: Option<usize>,
    seed: Option<u64>,
    hw_per_grade: Option<usize>,
    hw_candidates: Option<usize>,
    approve_proposal: Option<PathBuf>,
    positional: Vec<String>,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "--dir" => o.dir = Some(PathBuf::from(val()?)),
            "--threads" => o.threads = Some(val()?.parse().map_err(|_| "bad --threads")?),
            "--cap" => o.cap = Some(val()?.parse().map_err(|_| "bad --cap")?),
            "--dpi" => o.dpi = Some(val()?.parse().map_err(|_| "bad --dpi")?),
            "--limit" => o.limit = Some(val()?.parse().map_err(|_| "bad --limit")?),
            "--include-repos" => o.include_repos = true,
            "--approve-proposal" => o.approve_proposal = Some(PathBuf::from(val()?)),
            "--rules" => o.rules = Some(PathBuf::from(val()?)),
            "--target-pages" => o.target_pages = Some(val()?.parse().map_err(|_| "bad --target-pages")?),
            "--per-stratum" => o.per_stratum = Some(val()?.parse().map_err(|_| "bad --per-stratum")?),
            "--seed" => o.seed = Some(val()?.parse().map_err(|_| "bad --seed")?),
            "--hw-per-grade" => o.hw_per_grade = Some(val()?.parse().map_err(|_| "bad --hw-per-grade")?),
            "--hw-candidates" => o.hw_candidates = Some(val()?.parse().map_err(|_| "bad --hw-candidates")?),
            s if s.starts_with("--") => return Err(format!("unknown argument {s}")),
            s => o.positional.push(s.to_string()),
        }
    }
    Ok(o)
}

pub fn main(cmd: &str, args: &[String]) -> ExitCode {
    let o = match parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("corpus {cmd}: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let Some(dir) = o.dir.clone() else {
        eprintln!("corpus {cmd}: --dir DIR is required\n{USAGE}");
        return ExitCode::from(2);
    };
    // scand's Vision self-check before triage reads anything: a damaged model for this
    // executable is repaired by removing its model cache and restarting this command; one
    // that stays damaged stops the run with exit status 7.
    if cmd == "triage" {
        let mut err = std::io::stderr();
        if let Err(damaged) = scand::vision::health::startup(&mut err) {
            eprintln!("corpus {cmd}: {damaged}");
            return ExitCode::from(scand::vision::health::EXIT_MODEL_DAMAGED);
        }
    }
    let r = match cmd {
        "triage" => triage(&dir, &o),
        "sample" => crate::sample::run_cli(
            &dir,
            o.rules.as_deref(),
            o.target_pages,
            o.per_stratum,
            o.seed,
            o.include_repos,
            (o.hw_per_grade, o.hw_candidates),
        ),
        "gallery" => crate::gallery::run_cli(&dir, o.threads.unwrap_or(6)),
        "apply-selection" => match (&o.approve_proposal, o.positional.first()) {
            (Some(_), Some(_)) => Err("apply-selection takes a selection file or --approve-proposal, not both".into()),
            (Some(sample), None) => crate::apply::run_proposal_cli(&dir, sample),
            (None, Some(sel)) => crate::apply::run_cli(&dir, Path::new(sel)),
            (None, None) => Err("apply-selection needs the selection file or --approve-proposal SAMPLE.json".into()),
        },
        _ => Err(format!("unknown command {cmd}")),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("corpus {cmd}: {e}");
            ExitCode::FAILURE
        }
    }
}

fn triage(dir: &Path, o: &Opts) -> Result<(), String> {
    let started = Instant::now();
    let (mut docs, ls) =
        read_docs(dir, ListFilter { include_repos: o.include_repos }).map_err(|e| format!("reading the lists: {e}"))?;
    if let Some(n) = o.limit {
        docs.truncate(n);
    }
    let mut cfg = TriageConfig::new(dir);
    if let Some(t) = o.threads {
        cfg.threads = t.clamp(1, 6);
    }
    if let Some(c) = o.cap {
        cfg.cap = c.max(13);
    }
    if let Some(d) = o.dpi {
        cfg.dpi = d.clamp(50.0, 400.0);
    }
    let planned: usize = docs
        .iter()
        .map(|d| crate::lists::triage_pages(&d.scan_pages.iter().map(|p| p.n).collect::<Vec<_>>(), cfg.cap).0.len())
        .sum();
    eprintln!(
        "triage: {} documents ({} rows; left out {} duplicate copies, {} in development checkouts, {} marked n, {} without page detail), {} pages planned",
        docs.len(),
        ls.rows,
        ls.duplicates,
        ls.repos,
        ls.marked_no,
        ls.no_scan_detail,
        planned
    );
    let total = docs.len();
    let make: &(dyn Fn() -> Box<dyn Reader> + Sync) = &|| Box::new(VisionReader::new());
    let progress = |st: &crate::triage::TriageStats, done: usize| {
        if done.is_multiple_of(10) || done == total {
            let failed: usize = st.failures.values().sum();
            eprintln!(
                "  {done}/{total} documents, {} pages read now, {} from cache, {} pages measured for handwriting, {failed} failures, {:.0}s",
                st.pages_read_now,
                st.pages_cached,
                st.hw_now,
                started.elapsed().as_secs_f32()
            );
        }
    };
    let st = triage_all(&cfg, &docs, make, &progress).map_err(|e| format!("writing the cache: {e}"))?;
    println!(
        "triage done: {} documents, {} pages read now, {} from cache, {} pages measured for handwriting now ({} still without), failures {:?}, wall time {:.1}s",
        st.docs,
        st.pages_read_now,
        st.pages_cached,
        st.hw_now,
        st.hw_missing,
        st.failures,
        started.elapsed().as_secs_f32()
    );
    Ok(())
}
