//! `corpus --out DIR [--home DIR] [--exclude DIR]... [--threads N] [--limit N]
//!         [--materialize [--fetch-concurrency N] [--fetch-timeout SECS] [--fetch-timeout-per-mib SECS]
//!          [--max-downloads N] [--materialize-only]]`
//!
//! `corpus triage|sample|gallery|apply-selection ...`: the curation steps (see `corpus::curate`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use corpus::discover::{Roots, find_pdfs};
use corpus::fetch::{FetchConfig, Progress, Provider, ReadProvider, apply_failures, materialize};
use corpus::images::scanner_images;
use corpus::report::write_all;
use corpus::run::{Limits, run_all};

struct Args {
    out: PathBuf,
    home: PathBuf,
    exclude: Vec<PathBuf>,
    threads: usize,
    limit: Option<usize>,
    materialize: bool,
    materialize_only: bool,
    max_downloads: Option<usize>,
    fetch: FetchConfig,
}

const USAGE: &str = "usage: corpus --out DIR [--home DIR] [--exclude DIR]... [--threads N<=6] [--limit N]\n\
                     \x20      [--materialize [--fetch-concurrency N<=16] [--fetch-timeout SECS] [--fetch-timeout-per-mib SECS]\n\
                     \x20       [--max-downloads N] [--materialize-only]]";

fn parse() -> Result<Args, String> {
    let mut a = Args {
        out: PathBuf::new(),
        home: std::env::var_os("HOME").map(PathBuf::from).ok_or("HOME is not set")?,
        exclude: Vec::new(),
        threads: 6,
        limit: None,
        materialize: false,
        materialize_only: false,
        max_downloads: None,
        fetch: FetchConfig::default(),
    };
    let mut fetch_flag = false;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        let secs = |s: String| s.parse::<f64>().ok().filter(|v| *v >= 0.0 && v.is_finite()).map(Duration::from_secs_f64);
        match flag.as_str() {
            "--out" => a.out = PathBuf::from(val()?),
            "--home" => a.home = PathBuf::from(val()?),
            "--exclude" => a.exclude.push(PathBuf::from(val()?)),
            "--threads" => a.threads = val()?.parse().map_err(|_| "bad --threads")?,
            "--limit" => a.limit = Some(val()?.parse().map_err(|_| "bad --limit")?),
            "--materialize" => a.materialize = true,
            "--materialize-only" => a.materialize_only = true,
            "--fetch-concurrency" => {
                fetch_flag = true;
                a.fetch.concurrency = val()?.parse().map_err(|_| "bad --fetch-concurrency")?;
            }
            "--fetch-timeout" => {
                fetch_flag = true;
                a.fetch.base_timeout = secs(val()?).ok_or("bad --fetch-timeout")?;
            }
            "--fetch-timeout-per-mib" => {
                fetch_flag = true;
                a.fetch.per_mib = secs(val()?).ok_or("bad --fetch-timeout-per-mib")?;
            }
            "--max-downloads" => {
                fetch_flag = true;
                a.max_downloads = Some(val()?.parse().map_err(|_| "bad --max-downloads")?);
            }
            _ => return Err(format!("unknown argument {flag}")),
        }
    }
    if a.out.as_os_str().is_empty() {
        return Err("--out DIR is required".into());
    }
    if (fetch_flag || a.materialize_only) && !a.materialize {
        return Err("the --fetch-*, --max-downloads and --materialize-only flags need --materialize".into());
    }
    a.threads = a.threads.clamp(1, 6);
    a.fetch.concurrency = a.fetch.concurrency.clamp(1, 16);
    Ok(a)
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

fn main() -> ExitCode {
    let mut argv = std::env::args().skip(1);
    if let Some(cmd) = argv.next()
        && corpus::curate::COMMANDS.contains(&cmd.as_str())
    {
        return corpus::curate::main(&cmd, &argv.collect::<Vec<_>>());
    }
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("corpus: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    // A parser panic message can quote bytes of the document; the run catches panics per file.
    std::panic::set_hook(Box::new(|_| {}));
    let started = Instant::now();
    let roots = Roots { home: args.home, exclude: args.exclude };
    let mut files = find_pdfs(&roots);
    files.sort_by(|a, b| a.path.cmp(&b.path));
    if let Some(n) = args.limit {
        files.truncate(n);
    }
    eprintln!("found {} PDFs in {:.1}s", files.len(), started.elapsed().as_secs_f32());

    let mut fetched = None;
    if args.materialize {
        let provider: Arc<dyn Provider> = Arc::new(ReadProvider);
        let report = |p: &Progress| {
            eprintln!(
                "  pass {}: {}/{} files, {} failed, {:.2} GiB, concurrency {}, {:.0}s",
                p.pass,
                p.done,
                p.total,
                p.failed,
                gib(p.bytes),
                p.concurrency,
                p.elapsed.as_secs_f32()
            );
        };
        let summary = materialize(&mut files, args.max_downloads, &provider, &args.fetch, &report);
        let left = files.iter().filter(|f| f.not_downloaded).count();
        print!("{}", summary.render());
        println!("  still placeholders after this run: {left}");
        if args.materialize_only {
            println!("wall time: {:.1}s", started.elapsed().as_secs_f32());
            return ExitCode::SUCCESS;
        }
        fetched = Some(summary);
    }

    let limits = Limits { threads: args.threads, ..Limits::default() };
    let mut results =
        run_all(files, limits, &|done, total| eprintln!("  analysed {done}/{total} ({:.0}s)", started.elapsed().as_secs_f32()));
    if let Some(f) = &fetched {
        apply_failures(&mut results, &f.failures);
    }
    let images = scanner_images(&roots);
    match write_all(&results, &roots, &images, fetched.as_ref(), &args.out) {
        Ok(summary) => {
            println!("{summary}");
            println!("wall time: {:.1}s", started.elapsed().as_secs_f32());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("corpus: writing results failed: {e}");
            ExitCode::FAILURE
        }
    }
}
