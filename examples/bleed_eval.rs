//! Measurement driver for the bleed-through step ([`scand::bleed`],
//! [`scand::pipeline::sheets`]).
//!
//! ```text
//! bleed_eval [--dpi N] [--truth] [--no-paint] [--features FILE.tsv]
//!            FRONT.jpg BACK.jpg [FRONT.jpg BACK.jpg ...]
//! ```
//!
//! Reads every image with Vision once, then clears each sheet exactly as a
//! run does ([`sheets::clear_sheet`]: the same size and resolution gates,
//! the same rule, the same paint with the real cutter, the same check that
//! every removed word's place was painted) and prints, per side, counts
//! only: Vision's words, the words judged bleed-through, the words removed,
//! and the time taken. Nothing read from a page is printed, so it may be run
//! on private scans. `--no-paint` clears as a run with no reader does
//! (nothing painted).
//!
//! With `--truth`, each image has an `IMAGE.ink.png` beside it (written by
//! `synth duplex`: per pixel 0 where the side's own print is, 128 where only
//! the other side's is, 255 elsewhere). Each Vision word is labelled by the
//! ink in its box: `mixed` if it holds at least 8 pixels of its own print
//! and at least 8 of the other side's, `real` if it holds at least 8 of its
//! own print, `bleed` if at least 8 of the other side's, else `noise`. A
//! removed `real` or `mixed` word is a real loss. The table gives each class
//! in total, removed and left. Two outcome measures follow: page survival
//! (the sides the blank check of `scand scan` would drop, with
//! `--blank-check ocr`: a pixel-rule candidate on which Vision found no
//! words; and how many of those hold print of their own) and the readers'
//! view after the paint (the side's own print pixels that were painted, and
//! the `real` and `mixed` words that lost any of them; the other side's
//! show-through pixels that were painted, of all of them).
//!
//! `--features FILE` writes one row per judged word: its label and the
//! rule's measurements (no text, no boxes).
//!
//! `BLEED_NCC`, `BLEED_PEAK`, `BLEED_RATIO`, `BLEED_SOURCE`, `BLEED_SEARCH`,
//! `BLEED_MARGIN`, `BLEED_REST`, `BLEED_BLOB_LEVEL` and `BLEED_BLOB`
//! override the rule's thresholds.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use scand::blank;
use scand::bleed::Params;
use scand::imageio::{DecodedImage, PixelRect};
use scand::layout;
use scand::orient::Turn;
use scand::pipeline::crop::{ImageIoCutter, Run};
use scand::pipeline::sheets::{self, SideInput};
use scand::vision;

fn param(name: &str, default: f64) -> f64 {
    env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Whether the blank check's pixel rule makes the image a blank candidate,
/// as `scand scan` judges it (default threshold).
fn blank_candidate(bytes: &[u8]) -> Result<bool, String> {
    let image = DecodedImage::decode(bytes).map_err(|e| e.to_string())?;
    let thumb = image
        .thumbnail_gray(blank::THUMB_SIDE)
        .map_err(|e| e.to_string())?;
    Ok(blank::assess(&thumb, &blank::Params::default()).is_blank())
}

/// The ink labels of an image (`IMAGE.ink.png`: 0 own print, 128 the other
/// side's, 255 none).
struct Ink {
    px: Vec<u8>,
    width: usize,
    height: usize,
}

impl Ink {
    fn read(path: &Path) -> Result<Self, String> {
        let mut name = path.as_os_str().to_owned();
        name.push(".ink.png");
        let name = PathBuf::from(name);
        let bytes = fs::read(&name).map_err(|e| format!("{}: {e}", name.display()))?;
        let decoded = DecodedImage::decode(&bytes).map_err(|e| e.to_string())?;
        let (w, h) = (decoded.width(), decoded.height());
        let gray = decoded
            .crop_gray(PixelRect {
                x: 0,
                y: 0,
                width: w,
                height: h,
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            px: gray.pixels().to_vec(),
            width: w as usize,
            height: h as usize,
        })
    }

    fn own(v: u8) -> bool {
        v < 64
    }

    fn other(v: u8) -> bool {
        (64..192).contains(&v)
    }

    /// The box of `w`, clipped, as pixel ranges.
    fn rows_cols(&self, w: &vision::Word) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let clip = |v: f64, max: usize| (v.max(0.0) as usize).min(max);
        (
            clip(w.bounds.y, self.height)..clip(w.bounds.y + w.bounds.height, self.height),
            clip(w.bounds.x, self.width)..clip(w.bounds.right(), self.width),
        )
    }

    /// The word's own-print and other-side pixels.
    fn count(&self, w: &vision::Word) -> (usize, usize) {
        let (rows, cols) = self.rows_cols(w);
        let (mut own, mut other) = (0, 0);
        for y in rows {
            for &v in &self.px[y * self.width + cols.start..y * self.width + cols.end] {
                own += usize::from(Self::own(v));
                other += usize::from(Self::other(v));
            }
        }
        (own, other)
    }

    /// The class of a word from its pixels.
    fn label(&self, w: &vision::Word) -> usize {
        match self.count(w) {
            (own, other) if own >= 8 && other >= 8 => MIXED,
            (own, _) if own >= 8 => REAL,
            (_, other) if other >= 8 => BLEED,
            _ => NOISE,
        }
    }

    /// The word's own-print pixels that `painted` (sorted runs) covers.
    fn own_painted(&self, w: &vision::Word, painted: &[Run]) -> usize {
        let (rows, cols) = self.rows_cols(w);
        let mut n = 0;
        for y in rows {
            let y32 = u32::try_from(y).unwrap_or(u32::MAX);
            let from = painted.partition_point(|r| r.y < y32);
            for r in painted[from..].iter().take_while(|r| r.y == y32) {
                let (x0, x1) = (
                    (r.x0 as usize).max(cols.start),
                    (r.x1 as usize).min(cols.end),
                );
                if x0 < x1 {
                    n += self.px[y * self.width + x0..y * self.width + x1]
                        .iter()
                        .filter(|&&v| Self::own(v))
                        .count();
                }
            }
        }
        n
    }

    /// The own-print and other-side pixels of the whole side, and those of
    /// them that `painted` covers.
    fn painted_totals(&self, painted: &[Run]) -> [usize; 4] {
        let mut t = [0; 4];
        for &v in &self.px {
            t[0] += usize::from(Self::own(v));
            t[2] += usize::from(Self::other(v));
        }
        for r in painted {
            let y = r.y as usize;
            if y >= self.height {
                continue;
            }
            let (x0, x1) = (
                (r.x0 as usize).min(self.width),
                (r.x1 as usize).min(self.width),
            );
            for &v in &self.px[y * self.width + x0..y * self.width + x1] {
                t[1] += usize::from(Self::own(v));
                t[3] += usize::from(Self::other(v));
            }
        }
        t
    }
}

const REAL: usize = 0;
const MIXED: usize = 1;
const BLEED: usize = 2;
const NOISE: usize = 3;
const CLASSES: [&str; 4] = ["real", "mixed", "bleed", "noise"];

#[allow(clippy::too_many_lines)]
fn main() -> ExitCode {
    let mut args: Vec<String> = env::args().skip(1).collect();
    let mut take = |flag: &str| -> Option<String> {
        let i = args.iter().position(|a| a == flag)?;
        args.remove(i);
        (i < args.len()).then(|| args.remove(i))
    };
    let dpi: f64 = take("--dpi").and_then(|v| v.parse().ok()).unwrap_or(300.0);
    let features = take("--features").map(PathBuf::from);
    let mut switch = |flag: &str| match args.iter().position(|a| a == flag) {
        Some(i) => {
            args.remove(i);
            true
        }
        None => false,
    };
    let with_truth = switch("--truth");
    let paint = !switch("--no-paint");
    if args.is_empty() || !args.len().is_multiple_of(2) {
        eprintln!(
            "usage: bleed_eval [--dpi N] [--truth] [--no-paint] [--features FILE] FRONT BACK ..."
        );
        return ExitCode::from(2);
    }
    let defaults = Params::default();
    let params = Params {
        min_ncc: param("BLEED_NCC", defaults.min_ncc),
        min_peak: param("BLEED_PEAK", defaults.min_peak),
        max_ratio: param("BLEED_RATIO", defaults.max_ratio),
        min_source_contrast: param("BLEED_SOURCE", defaults.min_source_contrast),
        search: param("BLEED_SEARCH", defaults.search),
        margin: param("BLEED_MARGIN", defaults.margin),
        max_rest: param("BLEED_REST", defaults.max_rest),
        blob_level: param("BLEED_BLOB_LEVEL", defaults.blob_level),
        max_blob: env::var("BLEED_BLOB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(defaults.max_blob),
    };
    let paths: Vec<PathBuf> = args.iter().map(PathBuf::from).collect();
    let images: Vec<Vec<u8>> = match paths.iter().map(fs::read).collect() {
        Ok(images) => images,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let read_at = Instant::now();
    let pages = vision::recognize_pages(
        &images,
        &vision::Options::default(),
        vision::DEFAULT_WORKERS,
    );
    eprintln!(
        "vision: {} images in {:.2} s",
        images.len(),
        read_at.elapsed().as_secs_f64()
    );
    let mut tsv = features.map(|p| fs::File::create(p).expect("features file"));
    if let Some(f) = tsv.as_mut() {
        let _ = writeln!(
            f,
            "pair\tside\tlabel\tbleed\tremoved\tncc\tsidelobe\town\tsource\trest\tblob\tdx\tdy\theight\townpx\totherpx"
        );
    }
    let layout = layout::Options::default();
    let settings = sheets::Settings {
        cutter: &ImageIoCutter,
        dpi,
        layout: &layout,
        params,
        paint,
    };
    // Per class: total, removed.
    let mut table = [[0_usize; 2]; 4];
    let (mut words_all, mut judged_all, mut removed_all, mut kept_unpainted) = (0, 0, 0, 0);
    let (mut sides_dropped, mut dropped_with_print, mut skipped_sides) = (0, 0, 0);
    let mut paint_totals = [0_usize; 4];
    let (mut real_touched, mut real_words) = (0, 0);
    let mut lost_own_max = 0;
    for pair in 0..paths.len() / 2 {
        let (a, b) = (2 * pair, 2 * pair + 1);
        let page = |i: usize| {
            let page = pages[i].as_ref().ok();
            if page.is_none() {
                eprintln!("{}: vision failed", paths[i].display());
            }
            page
        };
        let (Some(front), Some(back)) = (page(a), page(b)) else {
            continue;
        };
        let input = |i: usize, p| SideInput {
            file: &images[i],
            shown: &images[i],
            page: p,
            turn: Turn::None,
        };
        let cleared_at = Instant::now();
        let results = sheets::clear_sheet([input(a, front), input(b, back)], &settings);
        let elapsed = cleared_at.elapsed();
        for (side, (result, own)) in results.iter().zip([a, b]).enumerate() {
            let vision = if side == 0 { front } else { back };
            let words: Vec<&vision::Word> = vision.lines.iter().flat_map(|l| &l.words).collect();
            let report = &result.report;
            words_all += words.len();
            judged_all += report.judged;
            removed_all += report.removed_words;
            kept_unpainted += report.kept_unpainted;
            skipped_sides += usize::from(report.skipped.is_some());
            let mut line = format!(
                "pair {pair} side {}: words {}, judged {}, removed {}",
                side + 1,
                words.len(),
                report.judged,
                report.removed_words
            );
            if report.skipped.is_some() {
                line.push_str(", skipped");
            }
            let candidate = blank_candidate(&images[own]).unwrap_or(false);
            let dropped = candidate && words.is_empty();
            sides_dropped += usize::from(dropped);
            if with_truth {
                let ink = match Ink::read(&paths[own]) {
                    Ok(l) => l,
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::FAILURE;
                    }
                };
                let painted = result.painted.as_ref().map_or(&[][..], |p| &p.painted[..]);
                let mut c = [[0_usize; 2]; 4];
                for (k, w) in words.iter().enumerate() {
                    let label = ink.label(w);
                    let removed = result.removed.get(k).copied().unwrap_or(false);
                    c[label][0] += 1;
                    c[label][1] += usize::from(removed);
                    let (own_px, other_px) = ink.count(w);
                    if removed && (label == REAL || label == MIXED) {
                        lost_own_max = lost_own_max.max(own_px);
                    }
                    if label == REAL || label == MIXED {
                        real_words += 1;
                        if !removed && ink.own_painted(w, painted) > 0 {
                            real_touched += 1;
                        }
                    }
                    if let (Some(f), Some(feat)) = (
                        tsv.as_mut(),
                        result.verdicts.get(k).and_then(|v| v.features),
                    ) {
                        let _ = writeln!(
                            f,
                            "{pair}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.0}\t{:.0}\t{:.0}\t{}\t{}\t{}\t{:.1}\t{own_px}\t{other_px}",
                            side + 1,
                            CLASSES[label],
                            u8::from(result.verdicts[k].bleed),
                            u8::from(removed),
                            feat.ncc,
                            feat.side,
                            feat.own,
                            feat.source,
                            feat.rest,
                            feat.blob,
                            feat.shift.0,
                            feat.shift.1,
                            w.bounds.height
                        );
                    }
                }
                let totals = ink.painted_totals(painted);
                for (t, v) in paint_totals.iter_mut().zip(totals) {
                    *t += v;
                }
                if dropped && totals[0] > 0 {
                    dropped_with_print += 1;
                }
                for (row, add) in table.iter_mut().zip(c) {
                    row[0] += add[0];
                    row[1] += add[1];
                }
                for (name, k) in CLASSES.iter().zip(c) {
                    let _ = write!(line, "; {name} {}/{}", k[1], k[0]);
                }
                let _ = write!(
                    line,
                    "; painted own px {}, other px {} of {}",
                    totals[1], totals[3], totals[2]
                );
            }
            if dropped {
                line.push_str("; blank check drops it");
            }
            let _ = std::io::stdout().write_all(
                format!("{line}; {:.0} ms (sheet)\n", elapsed.as_secs_f64() * 1000.0).as_bytes(),
            );
        }
    }
    println!(
        "total: words {words_all}, judged {judged_all}, removed {removed_all}, \
         kept unpainted {kept_unpainted}, sides skipped {skipped_sides}"
    );
    println!(
        "page survival: sides the blank check drops {sides_dropped}, with print of their own {dropped_with_print}"
    );
    if with_truth {
        println!("| class | total | removed | left |");
        println!("|---|---|---|---|");
        for (name, row) in CLASSES.iter().zip(table) {
            println!("| {name} | {} | {} | {} |", row[0], row[1], row[0] - row[1]);
        }
        println!(
            "real losses (removed real or mixed): {} (most own-print pixels in one: {lost_own_max})",
            table[REAL][1] + table[MIXED][1]
        );
        println!(
            "paint: own print pixels painted {} of {}; real or mixed words kept that lost own pixels to it: {real_touched} of {real_words}; other-side pixels painted {} of {}",
            paint_totals[1], paint_totals[0], paint_totals[3], paint_totals[2]
        );
    }
    ExitCode::SUCCESS
}
