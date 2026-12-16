//! Show-through removal for the readers ([`scand::showthrough`], as the
//! joint decision makes it, [`scand::sheetblank::judge_and_clean`]) on a
//! folder of raw scanner frames, judged by Apple Vision: numbers only.
//!
//! ```text
//! clean_readers --input DIR [--dpi 300] [--set NAME] [--blank 3,18] [--out DIR] [--pages] [--no-vision]
//! ```
//!
//! `DIR` holds `side-NNNN.jpg` frames as the scanner sent them (deskew and
//! crop off): an odd number is a front, the next even number the back of the
//! same sheet. Each sheet is planned and placed on a Letter page as the job
//! places it ([`scand::geometry::plan_sheet`], [`scand::geometry::render`]),
//! each face as scanned and with its show-through removed
//! ([`scand::geometry::render_edited`] of the lifted frame), both encoded as
//! the job's working page (JPEG at 0.95). Per side, one `SIDE` line:
//!
//! - Vision's words on the page as scanned and cleaned (`--blank` names the
//!   true blank sides: they are marked `blank`);
//! - the words lost (on the page as scanned, with no word of the same text
//!   at the same place on the cleaned page) and gained; of the lost, those
//!   whose box, carried to the other face's page through the scanner's
//!   mirror, meets a word Vision read there (`ghost`), and the others
//!   (`other`: possible damage, each to be inspected);
//! - the removal's counts (pixels and levels lifted, the ghost's
//!   strength) and the joint decision on the page judged (blank or not,
//!   counted pixels and remainder);
//! - the damage check: pixels at least [`OWN_INK`] of the paper level
//!   under it (own ink) that differ from the scan, on the frame, on the
//!   rendered page and on the decoded JPEG (with the largest difference).
//!
//! Per sheet a `SHEET` line: where its map came from and the milliseconds
//! of the joint decision alone, of the decision with the removal, of the
//! removal itself and of lifting, rendering and encoding the cleaned
//! pages. With `--out DIR`, the lost words not matched to a ghost and the
//! gained words are cut (as scanned and cleaned) into `DIR`, and with
//! `--pages` also each face's page as scanned and cleaned: they show the
//! documents, so write them only to a private folder.
//!
//! Prints only numbers and the folder's name: nothing a page says.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use scand::geometry::{
    Affine, Face, SheetPlan, StandardSize, plan_sheet, planned_frame, render, render_edited,
};
use scand::imageio::{DecodedImage, RgbaImage, jpeg_of_pixels};
use scand::sheetblank::{self, FaceVerdict, judge_and_clean, judge_sheet};
use scand::showthrough::FaceLift;
use scand::vision::{self, Page};

/// A pixel this share of its paper level under it is own ink to the
/// damage check.
const OWN_INK: f64 = 0.30;

struct Args {
    input: PathBuf,
    dpi: f64,
    set: String,
    blank: Vec<u32>,
    out: Option<PathBuf>,
    vision: bool,
    pages: bool,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut out = Args {
        input: PathBuf::new(),
        dpi: 300.0,
        set: String::from("set"),
        blank: Vec::new(),
        out: None,
        vision: true,
        pages: false,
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
            "--blank" => {
                out.blank = value()?
                    .split(',')
                    .map(|s| s.trim().parse::<u32>().map_err(|_| "--blank needs numbers"))
                    .collect::<Result<_, _>>()?;
            }
            "--out" => out.out = Some(PathBuf::from(value()?)),
            "--no-vision" => out.vision = false,
            "--pages" => out.pages = true,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if !have_input {
        return Err("usage: clean_readers --input DIR [--dpi 300] [--set NAME] \
                    [--blank 3,18] [--out DIR] [--pages] [--no-vision]"
            .into());
    }
    Ok(out)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse(&args).and_then(|a| run(&a)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("clean_readers: {e}");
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

fn decode(bytes: &[u8]) -> Result<RgbaImage, String> {
    DecodedImage::decode(bytes)
        .and_then(|d| d.rgba())
        .map_err(|e| e.to_string())
}

fn jpeg(image: &RgbaImage) -> Result<Vec<u8>, String> {
    jpeg_of_pixels(image.pixels(), image.width(), image.height(), 4, 0.95)
        .map_err(|e| e.to_string())
}

fn luma(p: &[u8]) -> u32 {
    (u32::from(p[0]) * 299 + u32::from(p[1]) * 587 + u32::from(p[2]) * 114) / 1000
}

/// The local paper level of every pixel of `image`, measured here on its
/// own (not the cleaner's measure): the 80th percentile of the levels 130
/// to 253 in squares of 64 pixels (a square with fewer than 60 % of its
/// pixels there takes the image's median), interpolated between square
/// centres; and the median of the squares.
fn local_paper(image: &RgbaImage) -> (Vec<f32>, f32) {
    const BS: usize = 64;
    let (w, h) = (image.width() as usize, image.height() as usize);
    let px = image.pixels();
    let (bw, bh) = (w.div_ceil(BS), h.div_ceil(BS));
    let mut level = vec![f32::NAN; bw * bh];
    for by in 0..bh {
        for bx in 0..bw {
            let mut hist = [0_u32; 256];
            let mut area = 0;
            for y in by * BS..((by + 1) * BS).min(h) {
                for x in bx * BS..((bx + 1) * BS).min(w) {
                    hist[luma(&px[(y * w + x) * 4..]) as usize] += 1;
                    area += 1;
                }
            }
            let count: u32 = hist[130..=253].iter().sum();
            if f64::from(count) >= 0.6 * f64::from(area) {
                let want = (f64::from(count) * 0.8).ceil() as u32;
                let mut seen = 0;
                for (v, &c) in hist.iter().enumerate().skip(130).take(124) {
                    seen += c;
                    if seen >= want {
                        level[by * bw + bx] = v as f32;
                        break;
                    }
                }
            }
        }
    }
    let mut known: Vec<f32> = level.iter().copied().filter(|v| v.is_finite()).collect();
    known.sort_by(f32::total_cmp);
    let median = known.get(known.len() / 2).copied().unwrap_or(255.0);
    for v in &mut level {
        if !v.is_finite() {
            *v = median;
        }
    }
    let mut out = vec![0_f32; w * h];
    for y in 0..h {
        let fy = ((y as f32 + 0.5) / BS as f32 - 0.5).clamp(0.0, (bh - 1) as f32);
        let (y0, wy) = (fy.floor() as usize, fy - fy.floor());
        let y1 = (y0 + 1).min(bh - 1);
        for x in 0..w {
            let fx = ((x as f32 + 0.5) / BS as f32 - 0.5).clamp(0.0, (bw - 1) as f32);
            let (x0, wx) = (fx.floor() as usize, fx - fx.floor());
            let x1 = (x0 + 1).min(bw - 1);
            let top = level[y0 * bw + x0] * (1.0 - wx) + level[y0 * bw + x1] * wx;
            let bottom = level[y1 * bw + x0] * (1.0 - wx) + level[y1 * bw + x1] * wx;
            out[y * w + x] = top * (1.0 - wy) + bottom * wy;
        }
    }
    (out, median)
}

/// Own-ink pixels of `before` (darker than [`OWN_INK`] of the paper
/// level under their local paper, [`local_paper`]) whose luma differs in
/// `after` by more than `tolerance` levels, the largest such difference,
/// and the most levels such a pixel is beyond the cap.
fn damage(before: &RgbaImage, after: &RgbaImage, tolerance: u32) -> (u64, u32, u32) {
    let (paper, median) = local_paper(before);
    let cap = (OWN_INK * f64::from(median)).round() as f32;
    let (mut n, mut most, mut beyond) = (0, 0, 0);
    for ((a, b), &p) in before
        .pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(after.pixels().as_chunks::<4>().0)
        .zip(&paper)
    {
        let dark = p - luma(a) as f32;
        let diff = luma(a).abs_diff(luma(b));
        if dark > cap && diff > tolerance {
            n += 1;
            beyond = beyond.max((dark - cap).ceil() as u32);
            most = most.max(diff);
        }
    }
    (n, most, beyond)
}

/// Pixels of `b` (a word box, page pixels) whose luma differs between
/// `before` and `after`, and the largest difference.
fn changed_in(before: &RgbaImage, after: &RgbaImage, b: Box4) -> (u64, u32) {
    let w = before.width() as usize;
    let (x0, y0) = (b.0.max(0.0) as usize, b.1.max(0.0) as usize);
    let x1 = (b.2.max(0.0) as usize).min(w);
    let y1 = (b.3.max(0.0) as usize).min(before.height() as usize);
    let (mut n, mut most) = (0, 0);
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 4;
            let d = luma(&before.pixels()[i..]).abs_diff(luma(&after.pixels()[i..]));
            if d > 0 {
                n += 1;
                most = most.max(d);
            }
        }
    }
    (n, most)
}

/// One face of one sheet.
struct Side {
    number: u32,
    raw_page: Vec<u8>,
    clean_page: Vec<u8>,
    raw_pixels: RgbaImage,
    clean_pixels: RgbaImage,
    counts: FaceLift,
    verdict: FaceVerdict,
    damage: [(u64, u32, u32); 3],
}

/// A word box: `(x0, y0, x1, y1)`.
type Box4 = (f64, f64, f64, f64);

fn words(page: &Page) -> Vec<(String, Box4)> {
    page.lines
        .iter()
        .flat_map(|l| l.words.iter())
        .map(|w| {
            let b = w.bounds;
            (w.text.clone(), (b.x, b.y, b.x + b.width, b.y + b.height))
        })
        .collect()
}

fn overlap(a: Box4, b: Box4) -> f64 {
    let w = (a.2.min(b.2) - a.0.max(b.0)).max(0.0);
    let h = (a.3.min(b.3) - a.1.max(b.1)).max(0.0);
    w * h
}

fn area(a: Box4) -> f64 {
    (a.2 - a.0).max(0.0) * (a.3 - a.1).max(0.0)
}

/// Whether a word of `list` has `text` and overlaps `b` by half of the
/// smaller box.
fn found(list: &[(String, Box4)], text: &str, b: Box4) -> bool {
    list.iter()
        .any(|(t, c)| t == text && overlap(b, *c) >= 0.5 * area(b).min(area(*c)))
}

/// `b` on face `from`'s page carried to face `to`'s page through the
/// scanner's mirror (frame column `x` behind column `w - 1 - x`).
fn carried(b: Box4, plan: &SheetPlan, from: Face, to: Face, w: f64) -> Option<Box4> {
    let from_page: Affine = plan.face(from)?.to_page();
    let to_page: Affine = plan.face(to)?.to_page();
    let back = from_page.inverse();
    let pts = [(b.0, b.1), (b.2, b.1), (b.2, b.3), (b.0, b.3)].map(|p| {
        let (x, y) = back.apply(p);
        to_page.apply((w - 1.0 - x, y))
    });
    let xs = pts.map(|p| p.0);
    let ys = pts.map(|p| p.1);
    Some((
        xs.iter().copied().fold(f64::INFINITY, f64::min),
        ys.iter().copied().fold(f64::INFINITY, f64::min),
        xs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ys.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    ))
}

/// Cut `b` (grown by 12 pixels) out of `image` and write it as a JPEG.
fn cut(image: &RgbaImage, b: Box4, path: &Path) -> Result<(), String> {
    let (w, h) = (f64::from(image.width()), f64::from(image.height()));
    let x0 = (b.0 - 12.0).clamp(0.0, w - 1.0) as u32;
    let y0 = (b.1 - 12.0).clamp(0.0, h - 1.0) as u32;
    let x1 = (b.2 + 12.0).clamp(f64::from(x0) + 1.0, w) as u32;
    let y1 = (b.3 + 12.0).clamp(f64::from(y0) + 1.0, h) as u32;
    let stride = image.width() as usize * 4;
    let mut px = Vec::new();
    for y in y0..y1 {
        let s = y as usize * stride + x0 as usize * 4;
        px.extend_from_slice(&image.pixels()[s..s + (x1 - x0) as usize * 4]);
    }
    let bytes = jpeg_of_pixels(&px, x1 - x0, y1 - y0, 4, 0.95).map_err(|e| e.to_string())?;
    fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn run(args: &Args) -> Result<(), String> {
    let files = sides(&args.input)?;
    if let Some(dir) = &args.out {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let mut times: [Vec<f64>; 4] = Default::default();
    let mut totals = [0_u64; 8];
    for pair in files.chunks(2) {
        let [(fnum, fpath), (bnum, bpath)] = pair else {
            continue;
        };
        if *bnum != fnum + 1 {
            continue;
        }
        let fbytes = fs::read(fpath).map_err(|e| e.to_string())?;
        let bbytes = fs::read(bpath).map_err(|e| e.to_string())?;
        let mut frames = [decode(&fbytes)?, decode(&bbytes)?];
        let plan = plan_sheet(
            &frames[0],
            Some(&frames[1]),
            args.dpi,
            Some(StandardSize::Letter),
        )
        .map_err(|e| e.to_string())?;
        let faces = [Face::Front, Face::Back];
        let raw: Vec<RgbaImage> = faces
            .iter()
            .zip(&frames)
            .map(|(&f, img)| render(img, &plan, f).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;
        let params = sheetblank::Params::default();
        let at = Instant::now();
        judge_sheet(&frames[0], &frames[1], args.dpi, Some(&plan), &params)
            .map_err(|e| e.to_string())?;
        let judge_ms = at.elapsed().as_secs_f64() * 1000.0;
        let at = Instant::now();
        let (verdict, cleaning) =
            judge_and_clean(&frames[0], &frames[1], args.dpi, Some(&plan), &params, true)
                .map_err(|e| e.to_string())?;
        let both_ms = at.elapsed().as_secs_f64() * 1000.0;
        let cleaning = cleaning.ok_or("no cleaning")?;
        let raw_frames = frames.clone();
        let at = Instant::now();
        let mut cleaned = Vec::new();
        for (k, &face) in faces.iter().enumerate() {
            let proof = planned_frame(&plan, face, &frames[k]).ok_or("not planned")?;
            let fc = cleaning.face(k);
            let page = if fc.apply(&mut frames[k]) {
                render_edited(&frames[k], &plan, proof).map_err(|e| e.to_string())?
            } else {
                raw[k].clone()
            };
            let bytes = jpeg(&page)?;
            cleaned.push((page, bytes));
        }
        let post_ms = at.elapsed().as_secs_f64() * 1000.0;
        times[0].push(judge_ms);
        times[1].push(both_ms);
        times[2].push(cleaning.millis);
        times[3].push(post_ms);
        println!(
            "SHEET {} {}-{} map {} ({} of {} matches, residual {}) panels {}/{} judge \
             {judge_ms:.0} ms judge+clean {both_ms:.0} ms clean {:.0} ms lift+render+encode \
             {post_ms:.0} ms blank {}/{}",
            args.set,
            fnum,
            bnum,
            cleaning.sheet.stage,
            cleaning.sheet.kept,
            cleaning.sheet.tiles,
            cleaning
                .sheet
                .residual
                .map_or_else(|| "-".to_owned(), |r| format!("{r:.2}")),
            cleaning.own_panels(),
            cleaning.panels.len(),
            cleaning.millis,
            verdict.front.blank,
            verdict.back.blank,
        );
        let mut sheet: Vec<Side> = Vec::new();
        for (k, (page, bytes)) in cleaned.into_iter().enumerate() {
            let fc = cleaning.face(k).clone();
            let raw_bytes = jpeg(&raw[k])?;
            let decoded = [decode(&raw_bytes)?, decode(&bytes)?];
            sheet.push(Side {
                number: if k == 0 { *fnum } else { *bnum },
                damage: [
                    damage(&raw_frames[k], &frames[k], 0),
                    damage(&raw[k], &page, 2),
                    damage(&decoded[0], &decoded[1], 2),
                ],
                raw_page: raw_bytes,
                clean_page: bytes,
                raw_pixels: raw[k].clone(),
                clean_pixels: page,
                counts: fc,
                verdict: if k == 0 {
                    verdict.front.clone()
                } else {
                    verdict.back.clone()
                },
            });
        }
        let pages: Vec<Option<Page>> = if args.vision {
            let images: Vec<&[u8]> = sheet
                .iter()
                .flat_map(|s| [s.raw_page.as_slice(), s.clean_page.as_slice()])
                .collect();
            vision::recognize_pages(&images, &vision::Options::default(), 4)
                .into_iter()
                .map(|r| {
                    r.map_err(|e| eprintln!("clean_readers: Vision failed: {e}"))
                        .ok()
                })
                .collect()
        } else {
            vec![None; 4]
        };
        let w = f64::from(frames[0].width());
        for (k, s) in sheet.iter().enumerate() {
            let c = &s.counts;
            let same = s.raw_page == s.clean_page;
            if let Some(dir) = args.out.as_ref().filter(|_| args.pages) {
                let stem = format!("{}-{:04}", args.set, s.number);
                fs::write(dir.join(format!("{stem}-page-raw.jpg")), &s.raw_page)
                    .map_err(|e| e.to_string())?;
                fs::write(dir.join(format!("{stem}-page-clean.jpg")), &s.clean_page)
                    .map_err(|e| e.to_string())?;
            }
            let v = &s.verdict;
            let mut line = format!(
                "SIDE {} {:04}{}{} lifted {} levels {:.0} k {:.3} decision {} counted {} \
                 backing {} crease {} remainder {} limit {:.0} damage frame {}/{}/+{} page \
                 {}/{}/+{} jpeg {}/{}/+{}",
                args.set,
                s.number,
                if args.blank.contains(&s.number) {
                    " blank"
                } else {
                    ""
                },
                if same { " unchanged" } else { "" },
                c.fit.lifted,
                c.fit.levels,
                c.fit.k(),
                if v.blank { "blank" } else { "kept" },
                v.counted,
                v.backing,
                v.crease,
                v.remainder,
                v.limit,
                s.damage[0].0,
                s.damage[0].1,
                s.damage[0].2,
                s.damage[1].0,
                s.damage[1].1,
                s.damage[1].2,
                s.damage[2].0,
                s.damage[2].1,
                s.damage[2].2,
            );
            totals[0] += s.damage[0].0;
            if let (Some(rawp), Some(cleanp), Some(other)) =
                (&pages[2 * k], &pages[2 * k + 1], &pages[2 * (1 - k)])
            {
                let (rw, cw, ow) = (words(rawp), words(cleanp), words(other));
                let lost: Vec<&(String, Box4)> =
                    rw.iter().filter(|(t, b)| !found(&cw, t, *b)).collect();
                let gained_words: Vec<&(String, Box4)> =
                    cw.iter().filter(|(t, b)| !found(&rw, t, *b)).collect();
                let gained = gained_words.len();
                if let Some(dir) = &args.out {
                    for (n, (_, b)) in gained_words.iter().enumerate() {
                        let stem = format!("{}-{:04}-gained-{n}", args.set, s.number);
                        cut(&s.raw_pixels, *b, &dir.join(format!("{stem}-raw.jpg")))?;
                        cut(&s.clean_pixels, *b, &dir.join(format!("{stem}-clean.jpg")))?;
                    }
                }
                let (from, to) = (faces[k], faces[1 - k]);
                let mut ghost = 0;
                let mut others = Vec::new();
                for (t, b) in &lost {
                    let hit = carried(*b, &plan, from, to, w).is_some_and(|m| {
                        let grown = (m.0 - 15.0, m.1 - 15.0, m.2 + 15.0, m.3 + 15.0);
                        ow.iter()
                            .any(|(_, o)| overlap(grown, *o) >= 0.3 * area(m).min(area(*o)))
                    });
                    if hit {
                        ghost += 1;
                    } else {
                        others.push((t.len(), *b));
                    }
                }
                let _ = write!(
                    line,
                    " words {} -> {} lost {} (ghost {} other {}) gained {}",
                    rw.len(),
                    cw.len(),
                    lost.len(),
                    ghost,
                    others.len(),
                    gained
                );
                totals[1] += rw.len() as u64;
                totals[2] += cw.len() as u64;
                totals[3] += ghost;
                totals[4] += others.len() as u64;
                totals[5] += gained as u64;
                for (n, (chars, b)) in others.iter().enumerate() {
                    let (changed, most) = changed_in(&s.raw_pixels, &s.clean_pixels, *b);
                    let _ = write!(
                        line,
                        " [other {n}: {chars} chars at {:.0},{:.0} {:.0}x{:.0}, \
                         {changed} px changed, at most {most}]",
                        b.0,
                        b.1,
                        b.2 - b.0,
                        b.3 - b.1
                    );
                    if let Some(dir) = &args.out {
                        let stem = format!("{}-{:04}-other-{n}", args.set, s.number);
                        cut(&s.raw_pixels, *b, &dir.join(format!("{stem}-raw.jpg")))?;
                        cut(&s.clean_pixels, *b, &dir.join(format!("{stem}-clean.jpg")))?;
                    }
                }
            }
            println!("{line}");
        }
    }
    let [mut j, mut b, mut c, mut p] = times;
    println!(
        "TOTAL {} frame-damage {} words {} -> {} ghost-lost {} other-lost {} gained {} \
         median ms: judge {:.0} judge+clean {:.0} clean {:.0} lift+render+encode {:.0}",
        args.set,
        totals[0],
        totals[1],
        totals[2],
        totals[3],
        totals[4],
        totals[5],
        median(&mut j),
        median(&mut b),
        median(&mut c),
        median(&mut p),
    );
    Ok(())
}
