//! Place scanned sheets on their pages, for a person to inspect the result
//! ([`scand::geometry`], the rule the job's page geometry step runs,
//! [`scand::pipeline::place`]).
//!
//! ```text
//! page_geometry --input DIR --out DIR [--dpi 300] [--force] [--measure]
//! ```
//!
//! `DIR` holds a job's `side-NNNN.jpg` files as the scanner sent them (deskew
//! and crop off): an odd number is a front, the next even number the back of
//! the same sheet. Two files with the same number (`side-1.jpg` and
//! `side-0001.jpg`) are refused before anything is written. Each sheet is
//! planned with both faces ([`scand::geometry::plan_sheet`]; a side without
//! its partner alone) and each face rendered ([`scand::geometry::render`]).
//! Into the output directory, which must be empty unless `--force`:
//!
//! - `side-NNNN-out.jpg`: the page, JPEG quality 95 (not with `--measure`,
//!   which only plans and reports);
//! - `report.tsv`: one line per side, numbers only. `class` is the page's
//!   standard size (`none` for a natural page); `container` what the page
//!   contains (`paper`, `frame` after a failed check, `natural`) and
//!   `fallback` whether it is not the paper; `angle_deg` the face's own
//!   angle; `scale` page pixels per frame pixel and `reduction_pct` the
//!   reduction, `100 (1 - scale)`; `padding_rows` the scanner's padding
//!   rows at this face's frame end and `transition_px` the pixels of the
//!   backing blending into them, both left out of the containment;
//!   `refused_bright_px` and `refused_window_px` what failed the paper's
//!   check, for both faces (`-` if it passed); `outside_px`,
//!   `bright_outside_px`, `not_backing_px` and `window_px` what of the
//!   frame, apart from the padding, lands outside the final page (all of
//!   it, paper-bright, not positively backing, the most of that in one
//!   stretch of a border); `backing_mm2` and `backing_pct` the page area
//!   the analysis mask marks as backing; `fill_pct` the page share with no
//!   source pixel; `ms_plan` the sheet's planning (both faces),
//!   `ms_render` and `ms_encode` this face's.
//!
//! On standard output: the report's path and one summary line (sides,
//! standard pages, fallbacks and each container's count, the reduction's
//! median, 90th percentile and largest, padding rows, transition pixels,
//! what landed outside,
//! the median milliseconds a side).
//!
//! Prints only paths and numbers: nothing of what a page says is read,
//! printed or written outside the pictures.

// A measurement tool: its casts are of pixel counts, far inside the target
// types; the report line is one long format.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use scand::geometry::{self, Container, Face, SheetPlan, plan_sheet, render};
use scand::imageio::{DecodedImage, RgbaImage, jpeg_of_pixels};

struct Args {
    input: PathBuf,
    out: PathBuf,
    dpi: f64,
    force: bool,
    measure: bool,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let (mut input, mut out, mut dpi, mut force, mut measure) = (None, None, 300.0, false, false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--input" => input = Some(PathBuf::from(it.next().ok_or("--input needs a directory")?)),
            "--out" => out = Some(PathBuf::from(it.next().ok_or("--out needs a directory")?)),
            "--dpi" => {
                dpi = it
                    .next()
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|d| (geometry::MIN_DPI..=geometry::MAX_DPI).contains(d))
                    .ok_or("--dpi needs a number from 150 to 1200")?;
            }
            "--force" => force = true,
            "--measure" => measure = true,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Args {
        input: input.ok_or("--input DIR is required")?,
        out: out.ok_or("--out DIR is required")?,
        dpi,
        force,
        measure,
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse(&args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!(
                "page_geometry: {e}\nusage: page_geometry --input DIR --out DIR [--dpi 300] [--force] [--measure]"
            );
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("page_geometry: {e}");
            ExitCode::FAILURE
        }
    }
}

/// The side files of `dir`, by number; two files with the same number are
/// an error (they would write the same outputs).
fn sides(dir: &Path) -> Result<Vec<(u32, PathBuf)>, String> {
    let mut out: BTreeMap<u32, PathBuf> = BTreeMap::new();
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| format!("{}: {e}", dir.display()))?.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if let Some(n) = name
            .strip_prefix("side-")
            .and_then(|n| n.strip_suffix(".jpg"))
            .and_then(|n| n.parse::<u32>().ok())
            && let Some(other) = out.insert(n, path.clone())
        {
            return Err(format!(
                "{} and {} are both side {n}",
                other.display(),
                path.display()
            ));
        }
    }
    Ok(out.into_iter().collect())
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

fn decode(path: &Path) -> Result<RgbaImage, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    objc2::rc::autoreleasepool(|_| DecodedImage::decode(&bytes).and_then(|d| d.rgba()))
        .map_err(|e| format!("{}: {e}", path.display()))
}

const HEADER: &str = "side\trole\tframe_w\tframe_h\tdpi\tclass\tcontainer\tfallback\tangle_deg\tscale\t\
reduction_pct\tout_w\tout_h\tpadding_rows\ttransition_px\trefused_bright_px\trefused_window_px\toutside_px\t\
bright_outside_px\tnot_backing_px\twindow_px\tbacking_mm2\tbacking_pct\tfill_pct\tms_plan\t\
ms_render\tms_encode\n";

/// What the summary line counts, per side.
#[derive(Default)]
struct Totals {
    sides: usize,
    snapped: usize,
    containers: BTreeMap<&'static str, usize>,
    padding_rows: u64,
    transition_px: u64,
    bright_outside: u64,
    not_backing_outside: u64,
    reductions: Vec<f64>,
    ms_side: Vec<f64>,
}

/// The median of `v` (sorted here): the middle value, or the midpoint of
/// the two middle values of an even count; NaN if empty.
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        f64::NAN
    } else {
        f64::midpoint(v[(n - 1) / 2], v[n / 2])
    }
}

/// The nearest-rank `p`-th percentile of `v` (sorted here); NaN if empty.
fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    let rank = (p / 100.0 * v.len() as f64).ceil() as usize;
    v.get(rank.max(1) - 1).copied().unwrap_or(f64::NAN)
}

fn run(args: &Args) -> Result<(), String> {
    let found = sides(&args.input)?;
    if found.is_empty() {
        return Err(format!("{}: no side-NNNN.jpg", args.input.display()));
    }
    if args.out.exists() {
        let empty = fs::read_dir(&args.out)
            .map_err(|e| format!("{}: {e}", args.out.display()))?
            .next()
            .is_none();
        if !empty && !args.force {
            return Err(format!("{}: not empty (use --force)", args.out.display()));
        }
    }
    fs::create_dir_all(&args.out).map_err(|e| format!("{}: {e}", args.out.display()))?;
    let mut report = String::from(HEADER);
    let mut totals = Totals::default();
    let mut k = 0;
    while k < found.len() {
        let (n, path) = &found[k];
        // The back's number; none after the largest number.
        let partner = n.checked_add(1);
        let paired =
            n % 2 == 1 && partner.is_some_and(|p| found.get(k + 1).is_some_and(|(m, _)| *m == p));
        let front = decode(path)?;
        let back = if paired {
            Some(decode(&found[k + 1].1)?)
        } else {
            None
        };
        let start = Instant::now();
        let plan = plan_sheet(&front, back.as_ref(), args.dpi, None)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let ms_plan = ms(start);
        let mut faces = vec![(Face::Front, *n, &front)];
        if let (Some(number), Some(image)) = (partner, back.as_ref()) {
            faces.push((Face::Back, number, image));
        }
        let count = faces.len();
        for (face, number, image) in faces {
            let role = match (face, paired) {
                (_, false) => "alone",
                (Face::Front, true) => "front",
                (Face::Back, true) => "back",
            };
            let (line, ms_render) = write_side(number, role, image, &plan, face, ms_plan, args)?;
            report.push_str(&line);
            let fp = plan.face(face).ok_or("no such face")?;
            totals.sides += 1;
            totals.snapped += usize::from(plan.class().is_some());
            *totals
                .containers
                .entry(plan.container().name())
                .or_default() += 1;
            totals.padding_rows += u64::from(fp.padding_rows());
            totals.transition_px += fp.transition_pixels();
            totals.bright_outside += fp.outside().paper_bright;
            totals.not_backing_outside += fp.outside().not_backing;
            totals.reductions.push(100.0 * (1.0 - plan.scale()));
            totals.ms_side.push(ms_plan / count as f64 + ms_render);
        }
        k += count;
    }
    let path = args.out.join("report.tsv");
    fs::write(&path, report).map_err(|e| format!("{}: {e}", path.display()))?;
    println!("{}", path.display());
    let fallbacks = totals.sides - totals.containers.get("paper").copied().unwrap_or(0);
    let containers: Vec<String> = totals
        .containers
        .iter()
        .map(|(name, n)| format!("{name} {n}"))
        .collect();
    println!(
        "sides {} snapped {} fallbacks {} ({}) reduction_pct median {:.3} p90 {:.3} max {:.3} padding_rows {} transition_px {} bright_outside {} not_backing_outside {} median_ms_per_side {:.1}",
        totals.sides,
        totals.snapped,
        fallbacks,
        containers.join(", "),
        median(&mut totals.reductions),
        percentile(&mut totals.reductions, 90.0),
        percentile(&mut totals.reductions, 100.0),
        totals.padding_rows,
        totals.transition_px,
        totals.bright_outside,
        totals.not_backing_outside,
        median(&mut totals.ms_side),
    );
    Ok(())
}

/// Render (unless measuring) and write one face; its report line and the
/// render's milliseconds.
fn write_side(
    number: u32,
    role: &str,
    image: &RgbaImage,
    plan: &SheetPlan,
    face: Face,
    ms_plan: f64,
    args: &Args,
) -> Result<(String, f64), String> {
    let fp = plan.face(face).ok_or("no such face")?;
    let (mut ms_render, mut ms_encode) = (0.0, 0.0);
    if !args.measure {
        let start = Instant::now();
        let page = render(image, plan, face).map_err(|e| format!("side {number}: {e}"))?;
        ms_render = ms(start);
        let start = Instant::now();
        let jpeg = objc2::rc::autoreleasepool(|_| {
            jpeg_of_pixels(page.pixels(), page.width(), page.height(), 4, 0.95)
        })
        .map_err(|e| e.to_string())?;
        ms_encode = ms(start);
        let path = args.out.join(format!("side-{number:04}-out.jpg"));
        fs::write(&path, jpeg).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let (backing, unscanned) = fp.mask().counts();
    let (size, frame) = (plan.size(), plan.frame());
    let area = f64::from(size.0) * f64::from(size.1);
    let mm_per_px = geometry::MM_PER_INCH / plan.dpi();
    let angle = match face {
        Face::Front => plan.angle(),
        Face::Back => -plan.angle(),
    };
    let o = fp.outside();
    let refused = |f: fn(&geometry::Outside) -> u64| {
        plan.refused()
            .map_or_else(|| "-".to_owned(), |r| f(&r).to_string())
    };
    let mut line = String::new();
    let _ = writeln!(
        line,
        "{number}\t{role}\t{}\t{}\t{}\t{}\t{}\t{}\t{angle:.3}\t{:.5}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{:.3}\t{:.3}\t{ms_plan:.2}\t{ms_render:.2}\t{ms_encode:.2}",
        frame.0,
        frame.1,
        plan.dpi(),
        plan.class().map_or("none", geometry::StandardSize::name),
        plan.container().name(),
        if plan.container() == Container::Paper {
            "no"
        } else {
            "yes"
        },
        plan.scale(),
        100.0 * (1.0 - plan.scale()),
        size.0,
        size.1,
        fp.padding_rows(),
        fp.transition_pixels(),
        refused(|r| r.paper_bright),
        refused(|r| r.window),
        o.pixels,
        o.paper_bright,
        o.not_backing,
        o.window,
        backing as f64 * mm_per_px * mm_per_px,
        100.0 * backing as f64 / area,
        100.0 * unscanned as f64 / area,
    );
    Ok((line, ms_render))
}
