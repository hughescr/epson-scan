//! Run the show-through removal ([`scand::showthrough::clean_sheet`]) on a
//! folder of raw scanner frames and report what it did, numbers only.
//!
//! ```text
//! showthrough --input DIR [--dpi 300] [--set NAME] [--no-panels] [--dark]
//!             [--reference DIR] [--pictures DIR --sides 3,18]
//! ```
//!
//! `DIR` holds `side-NNNN.jpg` frames as the scanner sent them (deskew and
//! crop off): an odd number is a front, the next even number the back of the
//! same sheet. Per sheet:
//!
//! - `SHEET`: where the sheet's map came from, the matches offered and
//!   kept, their residual (pixels), the map's six terms, the milliseconds
//!   of the call and its stages;
//! - `PANEL` (one per panel between folds across the feed, found as the
//!   joint decision finds them, unless `--no-panels`): its rows, its
//!   matches, where its map came from, its own fit's residual and the
//!   sheet map's residual over its matches;
//! - `FACE` (front, back): the ghost's strength (the five weights' sum),
//!   the weights, the fitted pixels, the ghost pixels (predicted 3 levels
//!   or more) and the root mean square of their darkness before and of
//!   what the prediction leaves, the pixels and levels lifted, and the
//!   leftover: over the pixels whose place on the other face (the sheet's
//!   map) is print (25 % under its paper) and that are not own ink (under
//!   20 % of the paper), the mean darkness before and after and the pixels
//!   still 12 levels or more under the paper.
//!
//! With `--dark`, `DARK` per side: the blank rule's dark pixels on the
//! production thumbnail of the whole frame's luma as scanned and cleaned,
//! and of them those over the other face's print (the cell's centre
//! carried through the sheet's map lies within 3 pixels at 300 dpi of a
//! pixel 25 % under that face's paper): what the removal leaves for the
//! blank rule, and whether it is ghost.
//!
//! With `--reference DIR` (`side-NNNN-cG.png`, the measuring program's
//! careful output of 2026-12-14): `FIDELITY` per side, the cleaned luma
//! (`round(luma + lift)`, luma `0.299 r + 0.587 g + 0.114 b`) against the
//! reference: largest and mean difference, pixels differing at all and by
//! more than one level.
//!
//! With `--pictures DIR`, for the sides named by `--sides`:
//! `side-NNNN-1-before.png` (luma as scanned), `-2-after.png` (cleaned) and
//! `-3-removed-x8.png` (`255 - 8 (after - before)`). They show the
//! documents: write them only to a private folder.
//!
//! Prints only numbers and the folder's name: nothing a page says.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::many_single_char_names
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use scand::blank;
use scand::imageio::{DecodedImage, GrayImage, RgbaImage};
use scand::sheetblank::panels_of;
use scand::showthrough::{self, Cleaning, Map, darkness_under_paper};

struct Args {
    input: PathBuf,
    dpi: f64,
    set: String,
    panels: bool,
    reference: Option<PathBuf>,
    pictures: Option<PathBuf>,
    sides: Vec<u32>,
    dark: bool,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut out = Args {
        input: PathBuf::new(),
        dpi: 300.0,
        set: String::from("set"),
        panels: true,
        reference: None,
        pictures: None,
        sides: Vec::new(),
        dark: false,
    };
    let mut have_input = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--input" => {
                out.input = PathBuf::from(value()?);
                have_input = true;
            }
            "--dpi" => out.dpi = value()?.parse().map_err(|_| "--dpi needs a number")?,
            "--set" => out.set.clone_from(value()?),
            "--no-panels" => out.panels = false,
            "--dark" => out.dark = true,
            "--reference" => out.reference = Some(PathBuf::from(value()?)),
            "--pictures" => out.pictures = Some(PathBuf::from(value()?)),
            "--sides" => {
                out.sides = value()?
                    .split(',')
                    .map(|s| s.trim().parse::<u32>().map_err(|_| "--sides needs numbers"))
                    .collect::<Result<_, _>>()?;
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if !have_input {
        return Err(
            "usage: showthrough --input DIR [--dpi 300] [--set NAME] [--no-panels] [--dark] \
             [--reference DIR] [--pictures DIR --sides 3,18]"
                .into(),
        );
    }
    Ok(out)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse(&args).and_then(|a| run(&a)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("showthrough: {e}");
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
        .map_err(|e| e.to_string())
}

/// The unrounded luma the cleaner measures, `0.299 r + 0.587 g + 0.114 b`.
fn luma_f(image: &RgbaImage) -> Vec<f32> {
    image
        .pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]))
        .collect()
}

fn level(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

fn png(path: &Path, px: Vec<u8>, (w, h): (u32, u32)) -> Result<(), String> {
    let img = GrayImage::new(w, h, px).ok_or("bad picture size")?;
    fs::write(path, img.png().map_err(|e| e.to_string())?)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// The leftover ghost on face `t` (0 front, 1 back) of a sheet: over the
/// pixels whose place on the other face (through `map`) is print and that
/// are not own ink, the mean darkness before and after and the pixels
/// still 12 levels or more under the paper; and over the whole frame (40
/// pixels in from its edges), the pixels 12 levels or more under the paper
/// before and after.
fn leftover(
    before: [&[u8]; 2],
    after: &[u8],
    t: usize,
    map: &Map,
    (w, h): (usize, usize),
) -> (u64, f64, f64, u64, [u64; 2]) {
    let dark_before = darkness_under_paper(before[t], w);
    let dark_after = darkness_under_paper(after, w);
    let other = darkness_under_paper(before[1 - t], w);
    let (mut n, mut sb, mut sa, mut left) = (0_u64, 0_f64, 0_f64, 0_u64);
    let mut visible = [0_u64; 2];
    for y in 40..h.saturating_sub(40) {
        for x in 40..w.saturating_sub(40) {
            let i = y * w + x;
            visible[0] += u64::from(dark_before[i] >= 12);
            visible[1] += u64::from(dark_after[i] >= 12);
        }
    }
    for y in 0..h {
        for x in 0..w {
            // Mirrored-back coordinates: the front at (x, y) is the
            // mirrored back's (x, y) and the back as scanned's (w-1-x, y).
            let (sx, sy) = if t == 0 {
                let (bx, by) = map.inverse_at(x as f64, y as f64);
                (w as f64 - 1.0 - bx, by)
            } else {
                map.at((w - 1 - x) as f64, y as f64)
            };
            let (sx, sy) = (sx.round(), sy.round());
            if sx < 0.0 || sy < 0.0 || sx >= w as f64 || sy >= h as f64 {
                continue;
            }
            let o = other[sy as usize * w + sx as usize];
            let i = y * w + x;
            let paper = f64::from(before[t][i]) + f64::from(dark_before[i]);
            if f64::from(o) <= 0.25 * paper || f64::from(dark_before[i]) >= 0.2 * paper {
                continue;
            }
            n += 1;
            sb += f64::from(dark_before[i]);
            sa += f64::from(dark_after[i]);
            if dark_after[i] >= 12 {
                left += 1;
            }
        }
    }
    let mean = |s: f64| if n > 0 { s / n as f64 } else { 0.0 };
    (n, mean(sb), mean(sa), left, visible)
}

/// The blank rule's dark pixels on the production thumbnail of a face's
/// luma `px` (`w` x `h`, through a lossless PNG), and how many of them lie
/// over the other face's print: the cell's centre carried to the other
/// face through `map` (as in [`leftover`]) is within `reach` pixels of a
/// pixel 25 % or more under that face's paper (`other_dark`, `other`).
fn dark_cells(
    px: &[u8],
    (w, h): (usize, usize),
    t: usize,
    map: &Map,
    (other, other_dark): (&[u8], &[u8]),
    reach: usize,
) -> Result<(u64, u64), String> {
    let png = GrayImage::new(w as u32, h as u32, px.to_vec())
        .ok_or("size")?
        .png()
        .map_err(|e| e.to_string())?;
    let thumb = DecodedImage::decode(&png)
        .and_then(|d| d.thumbnail_gray(blank::THUMB_SIDE))
        .map_err(|e| e.to_string())?;
    let (blank::Verdict::Blank { level, .. }
    | blank::Verdict::Keep(blank::KeepReason::Ink { level, .. })) =
        blank::assess(&thumb, &blank::Params::default())
    else {
        return Ok((0, 0));
    };
    let (tw, th) = (thumb.width() as usize, thumb.height() as usize);
    let margin = |len: usize| (len as f64 * blank::MARGIN).round() as usize;
    let (mx, my) = (margin(tw), margin(th));
    let below = f64::from(level) * blank::DARK_RATIO;
    let tp = thumb.pixels();
    let (mut n, mut behind) = (0_u64, 0_u64);
    for ty in my..th - my {
        for tx in mx..tw - mx {
            if f64::from(tp[ty * tw + tx]) >= below {
                continue;
            }
            n += 1;
            let fx = (tx as f64 + 0.5) * w as f64 / tw as f64;
            let fy = (ty as f64 + 0.5) * h as f64 / th as f64;
            let (sx, sy) = if t == 0 {
                let (bx, by) = map.inverse_at(fx, fy);
                (w as f64 - 1.0 - bx, by)
            } else {
                map.at(w as f64 - 1.0 - fx, fy)
            };
            let (cx, cy) = (sx.round() as isize, sy.round() as isize);
            let r = reach as isize;
            let hit = (cy - r..=cy + r).any(|y| {
                (cx - r..=cx + r).any(|x| {
                    x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && {
                        let i = y as usize * w + x as usize;
                        let paper = f64::from(other[i]) + f64::from(other_dark[i]);
                        f64::from(other_dark[i]) > 0.25 * paper
                    }
                })
            });
            behind += u64::from(hit);
        }
    }
    Ok((n, behind))
}

fn map_terms(m: &Map) -> String {
    format!(
        "a {:+.3} {:+.6} {:+.6} b {:+.3} {:+.6} {:+.6}",
        m.across[0], m.across[1], m.across[2], m.along[0], m.along[1], m.along[2]
    )
}

fn residual(r: Option<f64>) -> String {
    r.map_or_else(|| "-".to_owned(), |v| format!("{v:.3}"))
}

fn run(args: &Args) -> Result<(), String> {
    let files = sides(&args.input)?;
    if let Some(dir) = &args.pictures {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    for pair in files.chunks(2) {
        let [(fnum, fpath), (bnum, bpath)] = pair else {
            continue;
        };
        if *bnum != fnum + 1 {
            continue;
        }
        let frames = [decode(fpath)?, decode(bpath)?];
        let (w, h) = (frames[0].width() as usize, frames[0].height() as usize);
        let panels = if args.panels {
            panels_of(&frames[0], &frames[1], args.dpi)
        } else {
            Vec::new()
        };
        let c: Cleaning = showthrough::clean_sheet(&frames[0], &frames[1], args.dpi, &panels)
            .map_err(|e| e.to_string())?;
        println!(
            "SHEET {} {fnum}-{bnum} {} tiles {} kept {} residual {} {} ms {:.0} stages {:.0}/{:.0}/{:.0}",
            args.set,
            c.sheet.stage,
            c.sheet.tiles,
            c.sheet.kept,
            residual(c.sheet.residual),
            map_terms(&c.sheet),
            c.millis,
            c.stage_millis[0],
            c.stage_millis[1],
            c.stage_millis[2],
        );
        for p in &c.panels {
            println!(
                "PANEL {} {fnum}-{bnum} front {}..{} back {}..{} tiles {} {} own-residual {} \
                 sheet-residual {} {}",
                args.set,
                p.rows.front.0,
                p.rows.front.1,
                p.rows.back.0,
                p.rows.back.1,
                p.tiles,
                p.map.stage,
                residual(p.map.residual),
                residual(p.sheet_residual),
                map_terms(&p.map),
            );
        }
        let lumas = [luma_f(&frames[0]), luma_f(&frames[1])];
        let before: [Vec<u8>; 2] = [0, 1].map(|t| lumas[t].iter().map(|&v| level(v)).collect());
        for (t, number) in [(0, *fnum), (1, *bnum)] {
            let face = c.face(t);
            let after: Vec<u8> = lumas[t]
                .iter()
                .enumerate()
                .map(|(i, &v)| level(v + f32::from(face.lift_at(i))))
                .collect();
            let (n, mb, ma, left, visible) =
                leftover([&before[0], &before[1]], &after, t, &c.sheet, (w, h));
            let f = &face.fit;
            println!(
                "FACE {} {number:04} k {:.4} weights {:+.4} {:+.4} {:+.4} {:+.4} {:+.4} \
                 intercept {:+.4} fitted {} ghost-px {} ghost-rms {:.2} residual-rms {:.2} \
                 lifted {} levels {:.0} leftover px {n} mean {mb:.2} -> {ma:.2} still>=12 {left} \
                 visible>=12 {} -> {}",
                args.set,
                f.k(),
                f.weights[0],
                f.weights[1],
                f.weights[2],
                f.weights[3],
                f.weights[4],
                f.intercept,
                f.pixels,
                f.ghost_pixels,
                f.ghost_rms,
                f.residual_rms,
                f.lifted,
                f.levels,
                visible[0],
                visible[1],
            );
            if args.dark {
                let other_dark = darkness_under_paper(&before[1 - t], w);
                let reach = (3.0 * args.dpi / 300.0).ceil() as usize;
                let other = (before[1 - t].as_slice(), other_dark.as_slice());
                let (nb, bb) = dark_cells(&before[t], (w, h), t, &c.sheet, other, reach)?;
                let (na, ba) = dark_cells(&after, (w, h), t, &c.sheet, other, reach)?;
                println!(
                    "DARK {} {number:04} before {nb} (over print {bb}) after {na} (over print {ba})",
                    args.set
                );
            }
            if let Some(dir) = &args.reference {
                let path = dir.join(format!("side-{number:04}-cG.png"));
                let reference = decode(&path)?;
                let (mut most, mut sum, mut any, mut over1) = (0_u8, 0_u64, 0_u64, 0_u64);
                for (a, r) in after.iter().zip(reference.pixels().as_chunks::<4>().0) {
                    let d = a.abs_diff(r[0]);
                    most = most.max(d);
                    sum += u64::from(d);
                    any += u64::from(d > 0);
                    over1 += u64::from(d > 1);
                }
                println!(
                    "FIDELITY {} {number:04} max {most} mean {:.6} differing {any} over-1 {over1} of {}",
                    args.set,
                    sum as f64 / after.len() as f64,
                    after.len()
                );
            }
            if let Some(dir) = args
                .pictures
                .as_ref()
                .filter(|_| args.sides.contains(&number))
            {
                let stem = format!("side-{number:04}");
                let removed: Vec<u8> = after
                    .iter()
                    .zip(&before[t])
                    .map(|(&a, &b)| {
                        let d = i32::from(a) - i32::from(b);
                        (255 - 8 * d).clamp(0, 255) as u8
                    })
                    .collect();
                let size = (w as u32, h as u32);
                png(
                    &dir.join(format!("{stem}-1-before.png")),
                    before[t].clone(),
                    size,
                )?;
                png(&dir.join(format!("{stem}-2-after.png")), after, size)?;
                png(&dir.join(format!("{stem}-3-removed-x8.png")), removed, size)?;
            }
        }
    }
    Ok(())
}
