//! Run the joint blank decision ([`scand::sheetblank::judge_sheet`]) on a
//! folder of raw scanner frames and report it, numbers only.
//!
//! ```text
//! sheetblank --input DIR [--dpi 300] [--set NAME] [--blank 4,6,10] [--overlays DIR] [--groups] [--as-scanned] [--no-panels] [--kernels]
//! ```
//!
//! `DIR` holds `side-NNNN.jpg` frames as the scanner sent them (deskew and
//! crop off): an odd number is a front, the next even number the back of the
//! same sheet. Every sheet is placed ([`scand::geometry::plan_sheet`]) and
//! judged on its placed pages with show-through removed
//! ([`scand::sheetblank::judge_and_clean`]; `--as-scanned`: as scanned;
//! `--no-panels`: the removal with one map for the whole sheet). Per sheet
//! one `SHEET` line (the folds, where the removal's map came from, the
//! milliseconds of the decision, best of three runs, and its stages), per
//! side one `SIDE` line:
//!
//! - `counted`, `backing` (of which `edge`: centre on paper, the backing
//!   mixed into the cell), `crease`, `remainder` (of which `returned`:
//!   crease and backing edge explained, given back by the whole-mark rule),
//!   `limit`, `stroke_mm` (the longest strong group of the remainder,
//!   [`scand::sheetblank::STROKE_MM`] or more keeps the side), `verdict`:
//!   the decision's breakdown in thumbnail pixels;
//! - `own_plain`: [`scand::blank::assess`] on the same thumbnail, nothing
//!   explained, and `scanned`: on the page as scanned;
//! - `cg_dark`, `cg`: [`scand::blank::assess`] on the production thumbnail
//!   ([`scand::imageio::DecodedImage::thumbnail_gray`]) of the judged page
//!   rendered by [`scand::geometry::render_edited`], through a lossless
//!   PNG.
//!
//! A `TIME` line gives the median and largest milliseconds of the decision
//! and the medians of its stages. `--blank` names the sides known to be
//! blank: a `TRUTH` line then gives the wrong verdicts, the smallest
//! remainder among the other sides and the largest among the blank ones.
//! `--groups` adds, for every side whose
//! remainder is under 5000, its remainder's 8-connected groups (`GROUPS`:
//! how many, and the pixels in groups of 1, 2 to 4, 5 to 19 and 20 or
//! more; a `GROUP` line for each of the ten largest: pixels, the box's
//! top-left corner as fractions of the page, its size in pixels).
//! `--overlays DIR` writes `DIR/side-NNNN.png`, the thumbnail dimmed with
//! every counted pixel coloured by its cause (blue backing, orange crease,
//! red remainder). The pictures show the documents: write them only to a
//! private folder. `--kernels` only compares, per
//! side, the production thumbnail of the rendered page with resampling
//! kernels applied to the same page (`KERNEL` lines: dark pixels / mean
//! absolute difference / mean difference for each kernel), the evidence
//! for the decision's own thumbnail.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::type_complexity,
    clippy::struct_excessive_bools
)]

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use scand::blank::{self, THUMB_SIDE, Verdict};
use scand::geometry::{Face, plan_sheet, planned_frame, render, render_edited};
use scand::imageio::{DecodedImage, RgbaImage};
use scand::sheetblank::{self, Cause, FaceVerdict, Params};
use scand::showthrough::{self, Cleaning};

struct Args {
    input: PathBuf,
    dpi: f64,
    set: String,
    blank: BTreeSet<u32>,
    overlays: Option<PathBuf>,
    clean: bool,
    panels: bool,
    kernels: bool,
    groups: bool,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut out = Args {
        input: PathBuf::new(),
        dpi: 300.0,
        set: String::from("set"),
        blank: BTreeSet::new(),
        overlays: None,
        clean: true,
        panels: true,
        kernels: false,
        groups: false,
    };
    let mut have_input = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--input" => {
                out.input = PathBuf::from(it.next().ok_or("--input needs a folder")?);
                have_input = true;
            }
            "--dpi" => {
                out.dpi = it
                    .next()
                    .ok_or("--dpi needs a number")?
                    .parse()
                    .map_err(|_| "--dpi needs a number")?;
            }
            "--set" => out.set.clone_from(it.next().ok_or("--set needs a name")?),
            "--blank" => {
                for n in it.next().ok_or("--blank needs side numbers")?.split(',') {
                    out.blank
                        .insert(n.trim().parse().map_err(|_| "--blank needs side numbers")?);
                }
            }
            "--overlays" => {
                out.overlays = Some(PathBuf::from(it.next().ok_or("--overlays needs a folder")?));
            }
            "--as-scanned" => out.clean = false,
            "--no-panels" => out.panels = false,
            "--kernels" => out.kernels = true,
            "--groups" => out.groups = true,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if !have_input {
        return Err("usage: sheetblank --input DIR [--dpi 300] [--set NAME] [--blank 4,6,10] [--overlays DIR] [--groups] [--as-scanned] [--no-panels] [--kernels]".into());
    }
    Ok(out)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse(&args).and_then(|a| run(&a)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("sheetblank: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `side-NNNN.jpg` files by number.
fn sides(dir: &Path) -> Result<Vec<(u32, PathBuf)>, String> {
    let mut found = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if let Some(n) = name
            .strip_prefix("side-")
            .and_then(|r| r.strip_suffix(".jpg"))
            .and_then(|n| n.parse::<u32>().ok())
        {
            found.push((n, path));
        }
    }
    found.sort();
    Ok(found)
}

fn decode(path: &Path) -> Result<RgbaImage, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    DecodedImage::decode(&bytes)
        .and_then(|d| d.rgba())
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// The production rule on a rendered page: dark pixels and verdict of
/// [`blank::assess`] on [`DecodedImage::thumbnail_gray`], through a PNG.
fn production(page: &RgbaImage) -> Result<(u64, bool), String> {
    let png = page
        .clone()
        .into_png_scaled(page.width(), page.height())
        .map_err(|e| e.to_string())?;
    let thumb = DecodedImage::decode(&png)
        .and_then(|d| d.thumbnail_gray(THUMB_SIDE))
        .map_err(|e| e.to_string())?;
    let verdict = blank::assess(&thumb, &blank::Params::default());
    let m = |len: u32| u64::from(len) - 2 * blank_margin(len);
    let interior = m(thumb.width()) * m(thumb.height());
    let dark = match verdict {
        Verdict::Blank { dark_fraction, .. }
        | Verdict::Keep(blank::KeepReason::Ink { dark_fraction, .. }) => {
            (dark_fraction * interior as f64).round() as u64
        }
        Verdict::Keep(_) => u64::MAX,
    };
    Ok((dark, verdict.is_blank()))
}

fn blank_margin(len: u32) -> u64 {
    (f64::from(len) * blank::MARGIN).round() as u64
}

fn plain(v: &Verdict) -> &'static str {
    match v {
        Verdict::Blank { .. } => "blank",
        Verdict::Keep(blank::KeepReason::Ink { .. }) => "keep",
        Verdict::Keep(blank::KeepReason::NotPaper { .. }) => "not-paper",
        Verdict::Keep(blank::KeepReason::NoInterior) => "no-interior",
    }
}

fn write_overlay(dir: &Path, number: u32, v: &FaceVerdict) -> Result<(), String> {
    let d = v.detail.as_ref().ok_or("no detail")?;
    let px: Vec<u8> = d
        .thumbnail
        .pixels()
        .iter()
        .zip(&d.causes)
        .flat_map(|(&g, c)| {
            let dim = 128 + g / 2;
            match c {
                Cause::Plain => [dim, dim, dim, 255],
                Cause::Backing => [0, 90, 255, 255],
                Cause::Crease => [255, 150, 0, 255],
                Cause::Remainder => [230, 0, 0, 255],
            }
        })
        .collect();
    let (w, h) = (d.thumbnail.width(), d.thumbnail.height());
    let image = RgbaImage::new(w, h, px).ok_or("overlay size")?;
    let png = image.into_png_scaled(w, h).map_err(|e| e.to_string())?;
    let path = dir.join(format!("side-{number:04}.png"));
    fs::write(&path, png).map_err(|e| format!("{}: {e}", path.display()))
}

/// The 8-connected groups of a side's remainder pixels, largest first:
/// `GROUPS` (how many, and how many pixels in groups of 1, 2 to 4, 5 to 19
/// and 20 or more) and a `GROUP` line for each of the ten largest (pixels,
/// box's left and top as fractions of the page, its width and height in
/// thumbnail pixels).
fn print_groups(set: &str, number: u32, v: &FaceVerdict) {
    let Some(d) = v.detail.as_ref() else {
        return;
    };
    let (w, h) = (d.thumbnail.width() as usize, d.thumbnail.height() as usize);
    let rem = |i: usize| d.causes[i] == Cause::Remainder;
    let mut seen = vec![false; w * h];
    let mut found: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    for start in 0..w * h {
        if seen[start] || !rem(start) {
            continue;
        }
        seen[start] = true;
        let mut stack = vec![start];
        let (mut n, mut x0, mut x1, mut y0, mut y1) = (0, w, 0, h, 0);
        while let Some(i) = stack.pop() {
            n += 1;
            let (x, y) = (i % w, i / w);
            (x0, x1, y0, y1) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y));
            for ny in y.saturating_sub(1)..(y + 2).min(h) {
                for nx in x.saturating_sub(1)..(x + 2).min(w) {
                    let j = ny * w + nx;
                    if !seen[j] && rem(j) {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        found.push((n, x0, y0, x1 - x0 + 1, y1 - y0 + 1));
    }
    found.sort_by_key(|g| std::cmp::Reverse(g.0));
    let mut sizes = [0_usize; 4];
    for g in &found {
        let k = match g.0 {
            1 => 0,
            2..=4 => 1,
            5..=19 => 2,
            _ => 3,
        };
        sizes[k] += g.0;
    }
    println!(
        "GROUPS\t{set}\t{number}\tgroups={}\tpx_in_1={}\t2-4={}\t5-19={}\t20+={}",
        found.len(),
        sizes[0],
        sizes[1],
        sizes[2],
        sizes[3]
    );
    for g in found.iter().take(10) {
        println!(
            "GROUP\t{set}\t{number}\tpx={}\tat={:.3},{:.3}\tsize={}x{}",
            g.0,
            g.1 as f64 / w as f64,
            g.2 as f64 / h as f64,
            g.3,
            g.4
        );
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

/// Separable resampling of `plane` (`w` x `h`) to `tw` x `th` with the
/// kernel `k` (of the distance in output pixels), weights normalised.
fn resample(
    plane: &[u8],
    w: usize,
    h: usize,
    tw: usize,
    th: usize,
    k: &dyn Fn(f64) -> f64,
    support: f64,
) -> Vec<f64> {
    let weights = |len: usize, out: usize| -> Vec<(usize, Vec<f64>)> {
        let s = len as f64 / out as f64;
        (0..out)
            .map(|o| {
                let c = (o as f64 + 0.5) * s;
                let lo = ((c - support * s).floor().max(0.0)) as usize;
                let hi = ((c + support * s).ceil() as usize).min(len);
                let mut ws: Vec<f64> = (lo..hi).map(|i| k((i as f64 + 0.5 - c) / s)).collect();
                let sum: f64 = ws.iter().sum();
                for v in &mut ws {
                    *v /= sum;
                }
                (lo, ws)
            })
            .collect()
    };
    let cols = weights(w, tw);
    let rows = weights(h, th);
    let mut across = vec![0_f64; tw * h];
    for y in 0..h {
        for (x, (lo, ws)) in cols.iter().enumerate() {
            across[y * tw + x] = ws
                .iter()
                .enumerate()
                .map(|(i, &c)| c * f64::from(plane[y * w + lo + i]))
                .sum();
        }
    }
    let mut out = vec![0_f64; tw * th];
    for (y, (lo, ws)) in rows.iter().enumerate() {
        for x in 0..tw {
            out[y * tw + x] = ws
                .iter()
                .enumerate()
                .map(|(i, &c)| c * across[(lo + i) * tw + x])
                .sum();
        }
    }
    out
}

/// Compare kernels against the production thumbnail on rendered pages.
fn kernels(args: &Args, found: &[(u32, PathBuf)]) -> Result<(), String> {
    let sinc = |x: f64| {
        if x.abs() < 1e-9 {
            1.0
        } else {
            (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
        }
    };
    let cubic = |b: f64, c: f64| {
        move |x: f64| {
            let x = x.abs();
            if x < 1.0 {
                ((12.0 - 9.0 * b - 6.0 * c) * x * x * x
                    + (-18.0 + 12.0 * b + 6.0 * c) * x * x
                    + (6.0 - 2.0 * b))
                    / 6.0
            } else if x < 2.0 {
                ((-b - 6.0 * c) * x * x * x
                    + (6.0 * b + 30.0 * c) * x * x
                    + (-12.0 * b - 48.0 * c) * x
                    + (8.0 * b + 24.0 * c))
                    / 6.0
            } else {
                0.0
            }
        }
    };
    let box_k = |x: f64| if x.abs() <= 0.5 { 1.0 } else { 0.0 };
    let tent = |x: f64| (1.0 - x.abs()).max(0.0);
    let lanczos = move |a: f64| {
        move |x: f64| {
            if x.abs() < a {
                sinc(x) * sinc(x / a)
            } else {
                0.0
            }
        }
    };
    let l2 = lanczos(2.0);
    let l3 = lanczos(3.0);
    let cr = cubic(0.0, 0.5);
    let mitchell = cubic(1.0 / 3.0, 1.0 / 3.0);
    let ks: Vec<(&str, &dyn Fn(f64) -> f64, f64)> = vec![
        ("box", &box_k, 0.5),
        ("tent", &tent, 1.0),
        ("mitchell", &mitchell, 2.0),
        ("catmull", &cr, 2.0),
        ("lanczos2", &l2, 2.0),
        ("lanczos3", &l3, 3.0),
    ];
    let mut k = 0;
    while k + 1 < found.len() {
        let (n, path) = &found[k];
        if n % 2 == 0 || found[k + 1].0 != n + 1 {
            k += 1;
            continue;
        }
        let front = decode(path)?;
        let back = decode(&found[k + 1].1)?;
        let plan = plan_sheet(&front, Some(&back), args.dpi, None).map_err(|e| e.to_string())?;
        for (face, number, image) in [(Face::Front, *n, &front), (Face::Back, n + 1, &back)] {
            let page = render(image, &plan, face).map_err(|e| e.to_string())?;
            let png = page
                .clone()
                .into_png_scaled(page.width(), page.height())
                .map_err(|e| e.to_string())?;
            let cg = DecodedImage::decode(&png)
                .and_then(|d| d.thumbnail_gray(THUMB_SIDE))
                .map_err(|e| e.to_string())?;
            let luma = page.luminance();
            let (w, h) = (luma.width() as usize, luma.height() as usize);
            let (tw, th) = (cg.width() as usize, cg.height() as usize);
            let (Verdict::Blank { level, .. }
            | Verdict::Keep(blank::KeepReason::Ink { level, .. })) =
                blank::assess(&cg, &blank::Params::default())
            else {
                continue;
            };
            let below = f64::from(level) * blank::DARK_RATIO;
            let (mx, my) = (
                blank_margin(cg.width()) as usize,
                blank_margin(cg.height()) as usize,
            );
            let count = |v: &dyn Fn(usize) -> f64| {
                let mut c = 0;
                for y in my..th - my {
                    for x in mx..tw - mx {
                        if v(y * tw + x) < below {
                            c += 1;
                        }
                    }
                }
                c
            };
            let cg_px = cg.pixels();
            let cg_dark = count(&|i| f64::from(cg_px[i]));
            let mut line = format!("KERNEL\t{}\t{number}\tcg_dark={cg_dark}", args.set);
            for (name, kern, support) in &ks {
                let t = resample(luma.pixels(), w, h, tw, th, kern, *support);
                let rounded: Vec<f64> = t.iter().map(|v| v.round().clamp(0.0, 255.0)).collect();
                let mad = rounded
                    .iter()
                    .zip(cg_px)
                    .map(|(a, &b)| (a - f64::from(b)).abs())
                    .sum::<f64>()
                    / rounded.len() as f64;
                let bias = rounded
                    .iter()
                    .zip(cg_px)
                    .map(|(a, &b)| a - f64::from(b))
                    .sum::<f64>()
                    / rounded.len() as f64;
                let dark = count(&|i| rounded[i]);
                let _ = write!(line, "\t{name}={dark}/{mad:.2}/{bias:+.2}");
            }
            println!("{line}");
        }
        k += 2;
    }
    Ok(())
}

fn run(args: &Args) -> Result<(), String> {
    let found = sides(&args.input)?;
    if args.kernels {
        return kernels(args, &found);
    }
    if let Some(dir) = &args.overlays {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let params = Params {
        detail: args.overlays.is_some() || args.groups,
        ..Params::default()
    };
    let quiet = Params {
        detail: false,
        ..params
    };
    let (mut times, mut stages) = (Vec::new(), [(); 4].map(|()| Vec::new()));
    let mut wrong = Vec::new();
    let mut least_content: Option<(u64, u32)> = None;
    let mut most_blank: Option<(u64, u32)> = None;
    let mut k = 0;
    while k + 1 < found.len() {
        let (n, path) = &found[k];
        if n % 2 == 0 || found[k + 1].0 != n + 1 {
            k += 1;
            continue;
        }
        let mut front = decode(path)?;
        let mut back = decode(&found[k + 1].1)?;
        // With `--no-panels` the frames are cleaned here with one map and
        // judged (and planned) as they are.
        let mut cleaning: Option<Cleaning> = None;
        if args.clean && !args.panels {
            let c = showthrough::clean_sheet(&front, &back, args.dpi, &[])
                .map_err(|e| e.to_string())?;
            c.front.apply(&mut front);
            c.back.apply(&mut back);
            cleaning = Some(c);
        }
        let plan = plan_sheet(&front, Some(&back), args.dpi, None).map_err(|e| e.to_string())?;
        let judge_clean = args.clean && args.panels;
        let judge = |p: &Params| {
            sheetblank::judge_and_clean(&front, &back, args.dpi, Some(&plan), p, judge_clean)
                .map_err(|e| e.to_string())
        };
        let (verdict, made) = judge(&params)?;
        if made.is_some() {
            cleaning = made;
        }
        // Timing without the detail, best of three runs.
        let mut best: Option<sheetblank::SheetVerdict> = None;
        for _ in 0..3 {
            let (t, _) = judge(&quiet)?;
            if best.as_ref().is_none_or(|b| t.millis < b.millis) {
                best = Some(t);
            }
        }
        let timed = best.ok_or("no timing")?;
        times.push(timed.millis);
        for (s, &v) in stages.iter_mut().zip(&timed.stage_millis) {
            s.push(v);
        }
        let map = cleaning.as_ref().map_or_else(
            || "as scanned".to_owned(),
            |c| {
                format!(
                    "{} ({} of {} matches, residual {}), panels {}/{}",
                    c.sheet.stage,
                    c.sheet.kept,
                    c.sheet.tiles,
                    c.sheet
                        .residual
                        .map_or_else(|| "-".to_owned(), |r| format!("{r:.2}")),
                    c.own_panels(),
                    c.panels.len()
                )
            },
        );
        println!(
            "SHEET\t{}\t{}\tfolds={}\tremoval={map}\tms={:.1}\tstages_ms={:.1}/{:.1}/{:.1}/{:.1}",
            args.set,
            n.div_ceil(2),
            verdict.folds,
            timed.millis,
            timed.stage_millis[0],
            timed.stage_millis[1],
            timed.stage_millis[2],
            timed.stage_millis[3],
        );
        for (face, number, image) in [(Face::Front, *n, &front), (Face::Back, n + 1, &back)] {
            let v = verdict.face(face);
            let t = usize::from(face == Face::Back);
            let stroke = verdict.stroke_mm[t];
            // The judged page: lifted where the decision cleaned it.
            let page = match cleaning.as_ref().filter(|_| judge_clean) {
                Some(c) => {
                    let mut frame = image.clone();
                    let proof = planned_frame(&plan, face, &frame).ok_or("not planned")?;
                    c.face(t).apply(&mut frame);
                    render_edited(&frame, &plan, proof).map_err(|e| e.to_string())?
                }
                None => render(image, &plan, face).map_err(|e| e.to_string())?,
            };
            let (cg_dark, cg_blank) = production(&page)?;
            let mut line = String::new();
            let _ = write!(
                line,
                "SIDE\t{}\t{}\tcounted={}\tbacking={}\tedge={}\tcrease={}\tremainder={}\treturned={}/{}\tlimit={:.1}\tstroke_mm={:.1}\tverdict={}\town_plain={}\tscanned={}\tcg_dark={}\tcg={}",
                args.set,
                number,
                v.counted,
                v.backing,
                v.backing_edge,
                v.crease,
                v.remainder,
                v.crease_returned,
                v.edge_returned,
                v.limit,
                stroke,
                if v.blank { "blank" } else { "keep" },
                plain(&v.plain),
                v.scanned.as_ref().map_or("-", plain),
                cg_dark,
                if cg_blank { "blank" } else { "keep" },
            );
            if !args.blank.is_empty() {
                let truth = args.blank.contains(&number);
                if truth != v.blank {
                    wrong.push(number);
                }
                if !truth && least_content.is_none_or(|(r, _)| v.remainder < r) {
                    least_content = Some((v.remainder, number));
                }
                if truth && most_blank.is_none_or(|(r, _)| v.remainder > r) {
                    most_blank = Some((v.remainder, number));
                }
                let _ = write!(line, "\ttruth={}", if truth { "blank" } else { "content" });
            }
            println!("{line}");
            if let Some(dir) = &args.overlays {
                write_overlay(dir, number, v)?;
            }
            if args.groups && v.remainder < 5000 {
                print_groups(&args.set, number, v);
            }
        }
        k += 2;
    }
    if !times.is_empty() {
        let max = times.iter().copied().fold(f64::NAN, f64::max);
        let med: Vec<f64> = stages.iter_mut().map(|s| median(s)).collect();
        println!(
            "TIME\t{}\tsheets={}\tmedian_ms={:.1}\tmax_ms={:.1}\tstage_medians_ms={:.1}/{:.1}/{:.1}/{:.1}",
            args.set,
            times.len(),
            median(&mut times),
            max,
            med[0],
            med[1],
            med[2],
            med[3]
        );
    }
    if !args.blank.is_empty() {
        println!(
            "TRUTH\t{}\twrong={:?}\tleast_content_remainder={}\tmost_blank_remainder={}",
            args.set,
            wrong,
            least_content.map_or("-".into(), |(r, n)| format!("{r} (side {n})")),
            most_blank.map_or("-".into(), |(r, n)| format!("{r} (side {n})"))
        );
    }
    Ok(())
}
