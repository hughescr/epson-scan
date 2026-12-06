//! `scand process`: JPEG page images in, one corrected searchable PDF out.
//!
//! ```text
//! scand process --out FILE.pdf [--reader SPEC]... [--workers N] [--dpi N]
//!               [--expected FILE.json] PAGE.jpg...
//! ```
//!
//! See [`pipeline`](crate::pipeline) for what a run does and
//! [`reader`](crate::reader) for the reader specs. With no `--reader` the PDF
//! holds Vision's uncorrected text, in block order. A per-page summary goes to
//! stderr. The PDF is written to `FILE.pdf.part` and renamed when complete, so
//! a failed run leaves no partial output; nothing is written if any page
//! cannot be read or recognized.
//!
//! `--expected` also writes the JSON that `tools/pdf-text-check.swift` takes
//! as its second argument.
//!
//! Exit status: 0 on success, 1 if the run failed, 2 on a usage error.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::{
    DEFAULT_DPI, DEFAULT_WORKERS, Options, PreparedPage, expected_json, prepare, write_pdf,
};
use crate::reader::{Reader, from_spec};
use crate::vision;

const USAGE: &str = "usage: scand process --out FILE.pdf [--reader SPEC]... [--workers N] [--dpi N] [--expected FILE.json] [--dump-readings DIR] PAGE.jpg...\n  \
SPEC is claude:<model>, openai:<base-url>#<model> or lmstudio:<model>,\n  \
optionally prefixed page= (one call per page image) or block= (one call per\n  \
layout block crop); a model with paddleocr in its id reads blocks, any other pages";

/// A parsed command line.
pub struct Args {
    /// The PDF to write.
    pub out: PathBuf,
    /// The readers, in the order given.
    pub readers: Vec<Box<dyn Reader>>,
    /// The page images, in page order.
    pub pages: Vec<PathBuf>,
    /// Reader calls in flight at once.
    pub workers: usize,
    /// Scan resolution of the images.
    pub dpi: f64,
    /// Where to write the checker's JSON, if asked.
    pub expected: Option<PathBuf>,
    /// Where to write every reader's raw text, if asked.
    pub dump_readings: Option<PathBuf>,
}

/// The value after an option.
fn next_value<'a>(
    rest: &mut std::slice::Iter<'a, OsString>,
    name: &str,
) -> Result<&'a OsString, String> {
    rest.next().ok_or_else(|| format!("{name} needs a value"))
}

/// Parse the arguments after `process`.
///
/// # Errors
/// A message naming the offending option or value.
pub fn parse_args(args: &[OsString]) -> Result<Args, String> {
    let mut out = None;
    let mut readers = Vec::new();
    let mut pages = Vec::new();
    let mut workers = DEFAULT_WORKERS;
    let mut dpi = DEFAULT_DPI;
    let mut expected = None;
    let mut dump_readings = None;

    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let text = arg.to_string_lossy();
        match &*text {
            "--out" => out = Some(PathBuf::from(next_value(&mut rest, "--out")?)),
            "--reader" => {
                let spec = next_value(&mut rest, "--reader")?
                    .to_string_lossy()
                    .into_owned();
                readers.push(from_spec(&spec).map_err(|e| format!("--reader: {e}"))?);
            }
            "--workers" => {
                let n = next_value(&mut rest, "--workers")?
                    .to_string_lossy()
                    .into_owned();
                workers = n.parse::<usize>().ok().filter(|&n| n >= 1).ok_or_else(|| {
                    format!("--workers needs a whole number of at least 1, got {n:?}")
                })?;
            }
            "--dpi" => {
                let n = next_value(&mut rest, "--dpi")?
                    .to_string_lossy()
                    .into_owned();
                dpi = n
                    .parse::<f64>()
                    .ok()
                    .filter(|d| d.is_finite() && *d > 0.0)
                    .ok_or_else(|| format!("--dpi needs a positive number, got {n:?}"))?;
            }
            "--expected" => expected = Some(PathBuf::from(next_value(&mut rest, "--expected")?)),
            "--dump-readings" => {
                dump_readings = Some(PathBuf::from(next_value(&mut rest, "--dump-readings")?));
            }
            "--" => {
                pages.extend(rest.by_ref().map(PathBuf::from));
            }
            option if option.starts_with("--") => {
                return Err(format!("unknown option {option}"));
            }
            _ => pages.push(PathBuf::from(arg)),
        }
    }
    let out = out.ok_or("--out FILE.pdf is required")?;
    if pages.is_empty() {
        return Err("no page images given".to_owned());
    }
    Ok(Args {
        out,
        readers,
        pages,
        workers,
        dpi,
        expected,
        dump_readings,
    })
}

/// Run `scand process` with the arguments after `process`, reporting on `err`.
/// Returns the exit status.
pub fn run(args: &[OsString], err: &mut dyn Write) -> u8 {
    let parsed = match parse_args(args) {
        Ok(parsed) => parsed,
        Err(message) => {
            let _ = writeln!(err, "scand process: {message}\n{USAGE}");
            return 2;
        }
    };
    match process(&parsed, err) {
        Ok(()) => 0,
        Err(message) => {
            let _ = writeln!(err, "scand process: {message}");
            1
        }
    }
}

fn process(args: &Args, err: &mut dyn Write) -> Result<(), String> {
    let started = Instant::now();
    let images: Vec<Vec<u8>> = args
        .pages
        .iter()
        .map(|p| fs::read(p).map_err(|e| format!("{}: {e}", p.display())))
        .collect::<Result<_, _>>()?;
    let options = Options {
        workers: args.workers,
        dpi: args.dpi,
        ..Options::default()
    };
    let pages = prepare(
        &images,
        || {
            vision::recognize_pages(
                &images,
                &vision::Options::default(),
                vision::DEFAULT_WORKERS,
            )
        },
        &args.readers,
        &options,
    )
    .map_err(|e| e.to_string())?;

    for (path, page) in args.pages.iter().zip(&pages) {
        let _ = writeln!(err, "{}: {}", path.display(), page.summary);
    }

    if let Some(dir) = &args.dump_readings {
        dump_readings(dir, &pages)?;
    }

    let part = part_path(&args.out);
    let written = write_file(&part, &images, &pages, args.dpi);
    let reports = match written {
        Ok(reports) => reports,
        Err(message) => {
            let _ = fs::remove_file(&part);
            return Err(message);
        }
    };
    fs::rename(&part, &args.out).map_err(|e| {
        let _ = fs::remove_file(&part);
        format!("{}: {e}", args.out.display())
    })?;
    if let Some(path) = &args.expected {
        let doc = expected_json(&pages, &reports, args.dpi);
        let bytes = serde_json::to_vec_pretty(&doc).map_err(|e| e.to_string())?;
        fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let _ = writeln!(
        err,
        "{}: {} pages in {:.1} s",
        args.out.display(),
        pages.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Write each successful reading's raw text to `DIR/page-N-READER.txt` for a
/// whole-page reading, and to `DIR/page-N-READER-block-K.txt` for the reading
/// of layout block `K` (`N` from 1, `K` the block's position in layout order
/// from 0, as in the summary; characters of the reader's label other than
/// letters, digits, `-` and `.` become `_`), creating `DIR` if needed.
///
/// # Errors
/// A message naming the path that could not be written.
pub fn dump_readings(dir: &Path, pages: &[PreparedPage]) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for (n, page) in pages.iter().enumerate() {
        for outcome in &page.readings {
            let Ok(text) = &outcome.result else { continue };
            let label: String = outcome
                .reader
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '.' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            let name = match outcome.block {
                Some(block) => format!("page-{}-{label}-block-{block}.txt", n + 1),
                None => format!("page-{}-{label}.txt", n + 1),
            };
            let path = dir.join(name);
            fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        }
    }
    Ok(())
}

/// `FILE.pdf` becomes `FILE.pdf.part`.
fn part_path(out: &Path) -> PathBuf {
    let mut name = out.as_os_str().to_owned();
    name.push(".part");
    PathBuf::from(name)
}

fn write_file(
    path: &Path,
    images: &[Vec<u8>],
    pages: &[PreparedPage],
    dpi: f64,
) -> Result<Vec<crate::pdf::PageReport>, String> {
    let file = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (mut sink, reports) =
        write_pdf(BufWriter::new(file), images, pages, dpi).map_err(|e| e.to_string())?;
    sink.flush()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(reports)
}

#[cfg(test)]
mod tests;
