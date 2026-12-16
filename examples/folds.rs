//! Folds of duplex sheets and the blank rule's dark pixels they explain
//! ([`scand::folds`]), for a person to check the rule on real scans.
//!
//! ```text
//! folds DIR [--out DIR] [--sheet N] [--dpi 300] [--negative] [--inject [--ghost 0.3]]
//! ```
//!
//! `DIR` holds a job's `side-NNNN.jpg` files as the scanner sent them (deskew
//! and crop off): an odd number is a front, the next even number the back of
//! the same sheet. Each side is made into the blank rule's thumbnail
//! ([`scand::blank::THUMB_SIDE`]) and the sheet's folds are found on the two
//! thumbnails. Printed per sheet: the time to detect and to attribute, each
//! fold (axis, position as a fraction of the length, slope, bow, extent,
//! confidence, supporting sections, registration, each face's step and
//! relief); per side: the blank rule's dark count, the crease pixels, what
//! remains and the limit, and what the remaining pixels lie in (a crease
//! band; a broad dark area such as scanner backing or a bent corner; over
//! the other face's ink, i.e. show-through; within 3 mm of a fold; the
//! rest); per side and fold, what the attribution measured.
//!
//! - `--out DIR`: an overlay per side, `side-NNNN.png`: the thumbnail with
//!   counted dark pixels red, crease pixels green, the crease band tinted,
//!   and each fold's trace drawn in blue 12 pixels above it.
//! - `--negative`: instead, the sheets cut into fold-free bands (between and
//!   beside the folds found, at least 12 mm from each, at least 50 mm
//!   tall), and the folds found in those: each one is a false fold.
//! - `--inject`: instead, marks drawn on every low-ink side (at most 2000
//!   dark pixels) over each of its folds across the feed (lines along the
//!   fold, a full-width rule, strokes crossing it, a tick, a signature-like
//!   curve, a dash, a dot, printed dashed and dotted lines on the crease's
//!   core) at 25 to 140 levels, each with its ghost on the other face
//!   (`--ghost`, the share of the strength, 0.3 by default, carried from
//!   one face's crease core to the other's), and how many of their dark
//!   pixels the rule took for crease, and whether any marked side fell
//!   under the limit because of it.
//!
//! Prints only paths and numbers: nothing of what a page says.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use scand::blank::Params;
use scand::folds::{self, Face, Fold, PixelClass};
use scand::imageio::{DecodedImage, GrayImage, ImageHeader, RgbaImage};

fn thumb(p: &Path) -> Option<GrayImage> {
    let bytes = fs::read(p).ok()?;
    let img = DecodedImage::decode(&bytes).ok()?;
    img.thumbnail_gray(scand::blank::THUMB_SIDE).ok()
}

fn overlay(img: &GrayImage, at: &folds::Attribution, fl: &[Fold], face: Face, out: &Path) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut px = Vec::with_capacity(w * h * 4);
    for (i, &l) in img.pixels().iter().enumerate() {
        let c = match at.classes()[i] {
            PixelClass::Plain if at.in_band(i) => [l, l, l / 2 + 64],
            PixelClass::Plain => [l, l, l],
            PixelClass::Dark => [255, 0, 0],
            PixelClass::Crease => [0, 200, 0],
        };
        px.extend_from_slice(&[c[0], c[1], c[2], 255]);
    }
    for f in fl {
        let (len, across) = match f.axis {
            folds::Axis::Across => (w, h),
            folds::Axis::Along => (h, w),
        };
        for k in (0..len).step_by(3) {
            let t = (k as f64 + 0.5) / len as f64;
            let u = (f.trace(face, t) * across as f64).floor() as usize;
            let (x, y) = match f.axis {
                folds::Axis::Across => {
                    let x = if face == Face::Back { w - 1 - k } else { k };
                    (x, u.saturating_sub(12))
                }
                folds::Axis::Along => (u.saturating_sub(12), k),
            };
            if x < w && y < h {
                let i = (y * w + x) * 4;
                px[i..i + 3].copy_from_slice(&[0, 0, 255]);
            }
        }
    }
    let rgba = RgbaImage::new(w as u32, h as u32, px).unwrap();
    fs::write(out, rgba.into_png_scaled(w as u32, h as u32).unwrap()).unwrap();
}

/// What the remaining dark pixels of a face are made of, in order of
/// precedence: in a crease band (crease left counted), in a broad dark area
/// (scanner backing at the frame's edges, a bent corner), over the other
/// face's ink (show-through), within 3 mm of a fold, the rest.
fn breakdown(
    img: &GrayImage,
    other: &GrayImage,
    at: &folds::Attribution,
    other_level: u8,
    fl: &[Fold],
    face: Face,
    dpi: f64,
) -> [u64; 5] {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let px = img.pixels();
    let op = other.pixels();
    let below = f64::from(at.level) * 0.8;
    let obelow = f64::from(other_level) * 0.8;
    let near = (3.0 * dpi / 25.4).round() as isize;
    let mut out = [0_u64; 5];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if at.classes()[i] != PixelClass::Dark {
                continue;
            }
            if at.in_band(i) {
                out[0] += 1;
                continue;
            }
            // Broad: most of the 9 x 9 neighbourhood dark.
            let mut n_dark = 0;
            let mut n = 0;
            for yy in y.saturating_sub(4)..=(y + 4).min(h - 1) {
                for xx in x.saturating_sub(4)..=(x + 4).min(w - 1) {
                    n += 1;
                    n_dark += usize::from(f64::from(px[yy * w + xx]) < below);
                }
            }
            if n_dark * 10 >= n * 6 {
                out[1] += 1;
                continue;
            }
            // Show-through: the other face is ink near the mirrored place.
            let mx = w - 1 - x;
            let mut show = false;
            'o: for yy in y.saturating_sub(4)..=(y + 4).min(h - 1) {
                for xx in mx.saturating_sub(3)..=(mx + 3).min(w - 1) {
                    if f64::from(op[yy * w + xx]) < obelow {
                        show = true;
                        break 'o;
                    }
                }
            }
            if show {
                out[2] += 1;
                continue;
            }
            let close = fl.iter().any(|f| {
                let (t, u, len) = match f.axis {
                    folds::Axis::Across => {
                        let xm = if face == Face::Back { w - 1 - x } else { x };
                        ((xm as f64 + 0.5) / w as f64, y as isize, h)
                    }
                    folds::Axis::Along => ((y as f64 + 0.5) / h as f64, x as isize, w),
                };
                let c = (f.trace(face, t) * len as f64) as isize;
                (u - c).abs() <= near
            });
            out[if close { 3 } else { 4 }] += 1;
        }
    }
    out
}

/// A copy of rows `y0..y1` of `img`.
fn rows(img: &GrayImage, y0: usize, y1: usize) -> GrayImage {
    let w = img.width() as usize;
    GrayImage::new(
        img.width(),
        (y1 - y0) as u32,
        img.pixels()[y0 * w..y1 * w].to_vec(),
    )
    .unwrap()
}

/// Detection on fold-free bands of real sheets: between and beside the
/// folds found on the whole sheet, at least 12 mm from each, at least 50 mm
/// tall. Returns (bands, folds found in them).
fn negative(f: &GrayImage, b: &GrayImage, fl: &[Fold], dpi: f64) -> (usize, usize) {
    let h = f.height() as usize;
    let per_mm = dpi / 25.4;
    let keep = (12.0 * per_mm) as usize;
    let mut cuts: Vec<usize> = fl
        .iter()
        .filter(|x| x.axis == folds::Axis::Across)
        .map(|x| (x.position * h as f64) as usize)
        .collect();
    cuts.sort_unstable();
    let mut edges = vec![0_usize];
    for c in cuts {
        edges.push(c.saturating_sub(keep));
        edges.push((c + keep).min(h));
    }
    edges.push(h);
    let (mut bands, mut found) = (0, 0);
    for &[y0, y1] in edges.as_chunks::<2>().0 {
        if y1 <= y0 || ((y1 - y0) as f64) < 50.0 * per_mm {
            continue;
        }
        bands += 1;
        found += folds::detect(&rows(f, y0, y1), &rows(b, y0, y1), dpi).len();
    }
    (bands, found)
}

/// A mark drawn for the injection test: a polyline (in pixels of the face's
/// own frame) darkened by a strength, `width` pixels wide.
struct Mark {
    name: &'static str,
    lines: Vec<Vec<(f64, f64)>>,
    width: f64,
}

/// The row of the crease core at column `x` of `face`: the darkest
/// 9-column mean within 8 pixels of the fold's trace.
fn core_row(img: &GrayImage, fold: &Fold, face: Face, x: usize) -> f64 {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let xm = if face == Face::Back { w - 1 - x } else { x };
    let t = (xm as f64 + 0.5) / w as f64;
    let y0 = (fold.trace(face, t) * h as f64) as isize;
    let px = img.pixels();
    let mut best = (u32::MAX, y0);
    for y in (y0 - 8).max(0)..(y0 + 9).min(h as isize) {
        let mut s = 0;
        for xx in x.saturating_sub(4)..(x + 5).min(w) {
            s += u32::from(px[y as usize * w + xx]);
        }
        if s < best.0 {
            best = (s, y);
        }
    }
    best.1 as f64
}

fn marks(img: &GrayImage, fold: &Fold, face: Face, dpi: f64) -> Vec<Mark> {
    let w = img.width() as usize;
    let mm = dpi / 25.4;
    let along = |x0: f64, len_mm: f64, dy: f64| -> Vec<(f64, f64)> {
        let x1 = (x0 + len_mm * mm).min(w as f64 - 2.0);
        (x0 as usize..x1 as usize)
            .map(|x| (x as f64, core_row(img, fold, face, x) + dy))
            .collect()
    };
    let at = |fx: f64| -> (f64, f64) {
        let x = fx * w as f64;
        (x, core_row(img, fold, face, x as usize))
    };
    let (cx, cy) = at(0.3);
    let (dx, dy) = at(0.6);
    let (tx, ty) = at(0.45);
    let (ox, oy) = at(0.65);
    let sig: Vec<(f64, f64)> = (0..(50.0 * mm) as usize)
        .map(|i| {
            let x = 0.15 * w as f64 + i as f64;
            (
                x,
                core_row(img, fold, face, x as usize)
                    + 1.5 * mm * (i as f64 / (6.0 * mm) * std::f64::consts::TAU).sin(),
            )
        })
        .collect();
    let d30 = 30_f64.to_radians();
    let dashed =
        |x0: f64, len: f64, on: f64, off: f64| dashed_on(img, fold, face, dpi, (x0, len, on, off));
    vec![
        Mark {
            name: "along-40mm-1px",
            lines: vec![along(0.25 * w as f64, 40.0, 0.0)],
            width: 1.0,
        },
        Mark {
            name: "along-40mm-2px",
            lines: vec![along(0.25 * w as f64, 40.0, 0.0)],
            width: 2.0,
        },
        Mark {
            name: "along-40mm-1px+1mm",
            lines: vec![along(0.25 * w as f64, 40.0, mm)],
            width: 1.0,
        },
        Mark {
            name: "rule-full-2px",
            lines: vec![along(0.05 * w as f64, 1000.0, 0.0)],
            width: 2.0,
        },
        Mark {
            name: "cross-20mm",
            lines: vec![vec![(cx, cy - 10.0 * mm), (cx, cy + 10.0 * mm)]],
            width: 1.0,
        },
        Mark {
            name: "diag30-25mm",
            lines: vec![vec![
                (dx - 12.5 * mm * d30.cos(), dy - 12.5 * mm * d30.sin()),
                (dx + 12.5 * mm * d30.cos(), dy + 12.5 * mm * d30.sin()),
            ]],
            width: 1.0,
        },
        Mark {
            name: "tick",
            lines: vec![vec![
                (tx - 2.0 * mm, ty - mm),
                (tx, ty + mm),
                (tx + 4.0 * mm, ty - 3.0 * mm),
            ]],
            width: 1.0,
        },
        Mark {
            name: "signature-50mm",
            lines: vec![sig],
            width: 1.0,
        },
        Mark {
            name: "dash-3mm",
            lines: vec![along(0.8 * w as f64, 3.0, 0.0)],
            width: 1.0,
        },
        Mark {
            name: "dot-2px",
            lines: vec![vec![(ox, oy), (ox + 1.0, oy)]],
            width: 2.0,
        },
        // A printed dashed or dotted line lying on the crease's core: every
        // dash is a group of its own, so no length rule sees the line.
        Mark {
            name: "dashed-60mm-1on1off",
            lines: dashed(0.2 * w as f64, 60.0, 1.0, 1.0),
            width: 1.0,
        },
        Mark {
            name: "dashed-60mm-2on1off",
            lines: dashed(0.2 * w as f64, 60.0, 2.0, 1.0),
            width: 1.0,
        },
        Mark {
            name: "dotted-60mm-1mm",
            lines: dashed(0.2 * w as f64, 60.0, 0.3, 0.7),
            width: 1.0,
        },
    ]
}

/// A dashed line along the crease's core of `face` from column `x0` over
/// `len_mm`, dashes `on_mm` long with `off_mm` gaps.
fn dashed_on(
    img: &GrayImage,
    fold: &Fold,
    face: Face,
    dpi: f64,
    (x0, len_mm, on_mm, off_mm): (f64, f64, f64, f64),
) -> Vec<Vec<(f64, f64)>> {
    let w = img.width() as usize;
    let mm = dpi / 25.4;
    let end = (x0 + len_mm * mm).min(w as f64 - 2.0);
    let mut out = Vec::new();
    let mut x = x0;
    while x < end {
        let x1 = (x + on_mm * mm).min(end).max(x + 1.0);
        let line: Vec<(f64, f64)> = (x as usize..x1 as usize)
            .map(|c| (c as f64, core_row(img, fold, face, c)))
            .collect();
        if !line.is_empty() {
            out.push(line);
        }
        x += (on_mm + off_mm) * mm;
    }
    out
}

/// `img` with `mark` darkened by `strength` levels, and the mask of the
/// changed pixels.
fn draw(img: &GrayImage, mark: &Mark, strength: u8) -> (GrayImage, Vec<bool>) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut mask = vec![false; w * h];
    let r = mark.width / 2.0;
    for line in &mark.lines {
        for seg in line.windows(2) {
            let ((x0, y0), (x1, y1)) = (seg[0], seg[1]);
            let n = ((x1 - x0).hypot(y1 - y0) * 4.0).ceil().max(1.0) as usize;
            for i in 0..=n {
                let f = i as f64 / n as f64;
                let (x, y) = (x0 + (x1 - x0) * f, y0 + (y1 - y0) * f);
                for yy in (y - r).round() as isize..=(y + r - 0.01).round() as isize {
                    for xx in (x - r).round() as isize..=(x + r - 0.01).round() as isize {
                        if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                            mask[yy as usize * w + xx as usize] = true;
                        }
                    }
                }
            }
        }
        if line.len() == 1 {
            let (x, y) = line[0];
            mask[y as usize * w + x as usize] = true;
        }
    }
    let px: Vec<u8> = img
        .pixels()
        .iter()
        .zip(&mask)
        .map(|(&l, &m)| if m { l.saturating_sub(strength) } else { l })
        .collect();
    (GrayImage::new(img.width(), img.height(), px).unwrap(), mask)
}

/// Injection results: per mark name and strength, (trials, dark mark
/// pixels, of these attributed to a crease, trials with any attributed).
type Tally = std::collections::BTreeMap<(String, u8), (u64, u64, u64, u64, u64)>;

/// `other` (the sheet's other face) with the ghost of a mark drawn on
/// `face` (`mask`, `strength` levels): the mark's pixels darkened by
/// `share` of the strength at the mirrored place, carried across the fold
/// from one face's core to the other's (registration at the fold).
fn ghost(
    other: &GrayImage,
    img: &GrayImage,
    fold: &Fold,
    face: Face,
    mask: &[bool],
    strength: u8,
    share: f64,
) -> GrayImage {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let oface = match face {
        Face::Front => Face::Back,
        Face::Back => Face::Front,
    };
    let mut px = other.pixels().to_vec();
    let amount = (f64::from(strength) * share).round() as u8;
    let mut shift = vec![None; w];
    for (i, _) in mask.iter().enumerate().filter(|(_, m)| **m) {
        let (x, y) = (i % w, i / w);
        let ox = w - 1 - x;
        let dy = *shift[x].get_or_insert_with(|| {
            (core_row(other, fold, oface, ox) - core_row(img, fold, face, x)).round() as isize
        });
        let oy = y as isize + dy;
        if oy >= 0 && (oy as usize) < h {
            let j = oy as usize * w + ox;
            px[j] = px[j].saturating_sub(amount);
        }
    }
    GrayImage::new(other.width(), other.height(), px).unwrap()
}

fn inject(
    f: &GrayImage,
    b: &GrayImage,
    fl: &[Fold],
    dpi: f64,
    params: &Params,
    share: f64,
    tally: &mut Tally,
) {
    for (face, img, other) in [(Face::Front, f, b), (Face::Back, b, f)] {
        let base = folds::attribute(img, other, face, fl, dpi, params);
        // Only low-ink sides: what a mark would decide.
        if base.dark > 2000 {
            continue;
        }
        for fold in fl {
            if fold.axis != folds::Axis::Across {
                continue;
            }
            for mark in marks(img, fold, face, dpi) {
                for strength in [25_u8, 40, 60, 100, 140] {
                    let (marked, mask) = draw(img, &mark, strength);
                    let shown = ghost(other, img, fold, face, &mask, strength, share);
                    let other = &shown;
                    let (fm, bm) = match face {
                        Face::Front => (&marked, other),
                        Face::Back => (other, &marked),
                    };
                    let found = folds::detect(fm, bm, dpi);
                    let at = folds::attribute(&marked, other, face, &found, dpi, params);
                    let mut dark = 0;
                    let mut lost = 0;
                    for (i, &m) in mask.iter().enumerate() {
                        if !m {
                            continue;
                        }
                        match at.classes()[i] {
                            PixelClass::Dark => dark += 1,
                            PixelClass::Crease => {
                                dark += 1;
                                lost += 1;
                            }
                            PixelClass::Plain => {}
                        }
                    }
                    let e = tally.entry((mark.name.to_string(), strength)).or_default();
                    e.0 += 1;
                    e.1 += dark;
                    e.2 += lost;
                    e.3 += u64::from(lost > 0);
                    // The marked side under the limit only because mark
                    // pixels were taken for crease: a side lost to the rule.
                    let limit = at.interior as f64 * params.max_dark_fraction;
                    let under = (at.remaining() as f64) < limit;
                    e.4 += u64::from(under && ((at.remaining() + lost) as f64) >= limit);
                }
            }
        }
    }
}

struct Args {
    dir: PathBuf,
    out: Option<PathBuf>,
    only: Option<u32>,
    scan_dpi: f64,
    neg: bool,
    inj: bool,
    ghost: f64,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut it = args.iter();
    let dir = PathBuf::from(
        it.next()
            .ok_or("a directory of side-NNNN.jpg files is needed")?,
    );
    let mut a = Args {
        dir,
        out: None,
        only: None,
        scan_dpi: 300.0,
        neg: false,
        inj: false,
        ghost: 0.3,
    };
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" => a.out = Some(PathBuf::from(it.next().ok_or("--out needs a directory")?)),
            "--sheet" => {
                let v = it.next().ok_or("--sheet needs a front side number")?;
                a.only = Some(v.parse().map_err(|_| format!("bad --sheet {v}"))?);
            }
            "--dpi" => {
                let v = it.next().ok_or("--dpi needs a number")?;
                a.scan_dpi = v.parse().map_err(|_| format!("bad --dpi {v}"))?;
            }
            "--negative" => a.neg = true,
            "--inject" => a.inj = true,
            "--ghost" => {
                let v = it.next().ok_or("--ghost needs a share")?;
                a.ghost = v.parse().map_err(|_| format!("bad --ghost {v}"))?;
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(a)
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse(&argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("folds: {e}");
            eprintln!(
                "usage: folds DIR [--out DIR] [--sheet N] [--dpi 300] [--negative] [--inject [--ghost 0.3]]"
            );
            return ExitCode::FAILURE;
        }
    };
    let Args {
        dir,
        out,
        only,
        scan_dpi,
        neg,
        inj,
        ghost: ghost_share,
    } = args;
    if let Some(o) = &out
        && let Err(e) = fs::create_dir_all(o)
    {
        eprintln!("folds: {}: {e}", o.display());
        return ExitCode::FAILURE;
    }
    let params = Params::default();
    let mut tally = Tally::new();
    let (mut bands, mut false_folds) = (0, 0);
    for n in (1..=40).step_by(2) {
        if only.is_some_and(|o| o != n) {
            continue;
        }
        let (Some(f), Some(b)) = (
            thumb(&dir.join(format!("side-{n:04}.jpg"))),
            thumb(&dir.join(format!("side-{:04}.jpg", n + 1))),
        ) else {
            continue;
        };
        // The thumbnail's resolution: the scan's, scaled as the thumbnail
        // was (the longer side to THUMB_SIDE).
        let dpi = match (fs::read(dir.join(format!("side-{n:04}.jpg"))).ok())
            .and_then(|b| ImageHeader::read(&b).ok())
        {
            Some(hd) => {
                scan_dpi * f64::from(f.width().max(f.height())) / f64::from(hd.width.max(hd.height))
            }
            None => continue,
        };
        if neg || inj {
            let fl = folds::detect(&f, &b, dpi);
            if neg {
                let (bd, ff) = negative(&f, &b, &fl, dpi);
                bands += bd;
                false_folds += ff;
            }
            if inj {
                inject(&f, &b, &fl, dpi, &params, ghost_share, &mut tally);
            }
            continue;
        }
        let t = Instant::now();
        let fl = folds::detect(&f, &b, dpi);
        let ms_d = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let (af, ab) = folds::attribute_sheet(&f, &b, &fl, dpi, &params);
        let ms_a = t.elapsed().as_secs_f64() * 1000.0;
        println!(
            "sheet {n}/{} detect {ms_d:.1} ms attribute {ms_a:.1} ms: {} folds",
            n + 1,
            fl.len()
        );
        for x in &fl {
            println!(
                "  {:?} pos {:.4} slope {:.2} deg bow {:.2} mm ext {:.2}-{:.2} conf {:.2} sup {}/{} off {:.2} mm front step {:.1} dip {:.1} {:?} back step {:.1} dip {:.1} {:?}",
                x.axis,
                x.position,
                x.slope_deg,
                x.bow_mm,
                x.extent.0,
                x.extent.1,
                x.confidence,
                x.support.0,
                x.support.1,
                x.offset_mm,
                x.front.step,
                x.front.dip,
                x.front.relief(),
                x.back.step,
                x.back.dip,
                x.back.relief()
            );
        }
        for (side, at, img, face, other, oat) in [
            (n, &af, &f, Face::Front, &b, &ab),
            (n + 1, &ab, &b, Face::Back, &f, &af),
        ] {
            let bd = breakdown(img, other, at, oat.level, &fl, face, dpi);
            println!(
                "  side {side}: dark {} crease {} remaining {} (limit {:.0}) band dark {} vetoed cols {} protected {} | rem: band {} broad {} show {} nearfold {} other {}",
                at.dark,
                at.crease,
                at.remaining(),
                at.interior as f64 * params.max_dark_fraction,
                at.band_dark,
                at.vetoed_columns,
                at.protected,
                bd[0],
                bd[1],
                bd[2],
                bd[3],
                bd[4]
            );
            for m in &at.measures {
                println!(
                    "    fold {:.3}: band {:+.2}..{:+.2} mm depth {:.0} texture sigma {:.1} allowance {:.1} deviation allowance {:.1} vetoed {}/{}",
                    m.position,
                    m.band_mm.0,
                    m.band_mm.1,
                    m.depth,
                    m.texture_sigma,
                    m.allowance,
                    m.deviation_allowance,
                    m.vetoed_columns,
                    m.columns
                );
            }
            if let Some(o) = &out {
                overlay(img, at, &fl, face, &o.join(format!("side-{side:04}.png")));
            }
        }
    }
    if neg {
        println!("negative: {bands} fold-free bands, {false_folds} folds found in them");
    }
    if inj {
        for ((name, s), (trials, dark, lost, any, blank)) in &tally {
            println!(
                "inject {name:20} strength {s:3}: trials {trials:3} dark mark px {dark:6} attributed {lost:4} trials with any attributed {any} marked side under limit by attribution {blank}"
            );
        }
    }
    ExitCode::SUCCESS
}
