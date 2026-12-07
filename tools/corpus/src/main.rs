//! `corpus --out DIR [--home DIR] [--exclude DIR]... [--threads N] [--limit N]`

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use corpus::discover::{Roots, find_pdfs};
use corpus::images::scanner_images;
use corpus::report::write_all;
use corpus::run::{Limits, run_all};

struct Args {
    out: PathBuf,
    home: PathBuf,
    exclude: Vec<PathBuf>,
    threads: usize,
    limit: Option<usize>,
}

fn parse() -> Result<Args, String> {
    let mut a = Args {
        out: PathBuf::new(),
        home: std::env::var_os("HOME").map(PathBuf::from).ok_or("HOME is not set")?,
        exclude: Vec::new(),
        threads: 6,
        limit: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--out" => a.out = PathBuf::from(val()?),
            "--home" => a.home = PathBuf::from(val()?),
            "--exclude" => a.exclude.push(PathBuf::from(val()?)),
            "--threads" => a.threads = val()?.parse().map_err(|_| "bad --threads")?,
            "--limit" => a.limit = Some(val()?.parse().map_err(|_| "bad --limit")?),
            _ => return Err(format!("unknown argument {flag}")),
        }
    }
    if a.out.as_os_str().is_empty() {
        return Err("--out DIR is required".into());
    }
    a.threads = a.threads.clamp(1, 6);
    Ok(a)
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("corpus: {e}\nusage: corpus --out DIR [--home DIR] [--exclude DIR]... [--threads N<=6] [--limit N]");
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
    let limits = Limits { threads: args.threads, ..Limits::default() };
    let results =
        run_all(files, limits, &|done, total| eprintln!("  analysed {done}/{total} ({:.0}s)", started.elapsed().as_secs_f32()));
    let images = scanner_images(&roots);
    match write_all(&results, &roots, &images, &args.out) {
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
