//! Measure the page picture levels of `--pdf-images` on page images.
//!
//! ```text
//! pdf_images OUTDIR PAGE.jpg [PAGE.jpg ...]
//! ```
//!
//! Reads each page with Vision (its words are the text boxes, as in a run;
//! they are kept in memory and never written), stores it at each level
//! without the fallbacks, draws the stored picture back
//! ([`scand::pageimage::render`]) and prints one tab-separated row per page
//! and level: bytes, seconds, picture regions and inks, whether the guard
//! passes it and which measures fail, the guard's measures, and with
//! `VISION=1` the reading check ([`scand::pageimage::verify`]: Vision's words
//! on the drawing against its words on the scan, counts only) and its
//! seconds. When `PAGE.ink.png` exists beside a page (the clean ink layer of
//! a synthetic page, the same size), the row also has the contrast of the
//! dark ink, the faint grey marks and the coloured marks of that layer, on
//! the scan and on the drawing. Writes `OUTDIR/LEVEL.pdf` (all pages), and
//! with `RENDER=1` each drawing as `OUTDIR/NAME.LEVEL.png`.
//!
//! With `PIPELINE=1` it runs the encoder as a run does
//! ([`scand::pageimage::encode_pages`], with the fallbacks and, unless
//! `READ=0`, the reading check) at the first of `LEVELS`, and prints one row
//! per page: the level stored, bytes, seconds, and each fallback's reason
//! (numbers only), then the run's summary line.
//!
//! Environment overrides of [`scand::pageimage::Params`]: `BG_DPI`, `BG_Q`,
//! `INK_DPI`, `PIC_Q`, `INKS` (the most ink colours), `MERGE` (ink colours
//! closer than this are one), `RQ`, `HALO`, `K`, `RADIUS`, `FRINGE` (the guard's
//! colour scale; not in `PIPELINE` mode), `OUTSIDE` (a contrast, or
//! `none`), `JPX=0` (JPEG only; not in `PIPELINE` mode), `EDGE` (a
//! `--pdf-edges` setting, `sharp`, `soft` or `soft2`, or `soft8`; in
//! `PIPELINE` mode too). `WORKERS` (`PIPELINE` mode: reader calls in flight,
//! 4 by default). `LEVELS` (default `layered,recompressed,original`).
//! `REPORT=1` adds a last column, the guard's measures in full (every
//! number as stored, for comparing two builds bit for bit).

// A measurement tool: its casts are of pixel counts, coordinates and
// environment numbers, all far inside the target types.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use scand::imageio::RgbaImage;
use scand::pageimage::{self, Level, PagePixels, Params, Stored, guard::Report, verify};
use scand::pdf::{Line, Page, PdfWriter, Word};
use scand::vision;

fn var(name: &str) -> Option<String> {
    env::var(name).ok().filter(|v| !v.is_empty())
}

fn params(dpi: f64) -> Params {
    let mut p = Params::for_dpi(dpi);
    let num = |name: &str| var(name).and_then(|v| v.parse::<f64>().ok());
    if let Some(v) = num("BG_DPI") {
        p.background_dpi = v;
    }
    if let Some(v) = num("BG_Q") {
        p.background_quality = v;
    }
    if let Some(v) = num("INK_DPI") {
        p.ink_cell_dpi = v;
    }
    if let Some(v) = num("PIC_Q") {
        p.picture_quality = v;
    }
    if let Some(v) = num("INKS") {
        p.ink_colours = v as usize;
    }
    if let Some(v) = num("MERGE") {
        p.ink_merge = v as f32;
    }
    if let Some(v) = num("RQ") {
        p.recompressed_quality = v;
    }
    if let Some(v) = num("HALO") {
        p.halo = v as usize;
    }
    if let Some(v) = num("K") {
        p.threshold.k = v as f32;
    }
    if let Some(v) = num("RADIUS") {
        p.threshold.radius = v as usize;
    }
    if let Some(v) = num("FRINGE") {
        p.guard_fringe = v as usize;
    }
    match var("OUTSIDE").as_deref() {
        Some("none") => p.threshold.outside_contrast = None,
        Some(v) => p.threshold.outside_contrast = v.parse().ok(),
        None => {}
    }
    if var("JPX").as_deref() == Some("0") {
        p.jpx = false;
    }
    p.edge = edge();
    p
}

/// `EDGE`: a `--pdf-edges` setting, or `soft8`; the default without it.
fn edge() -> pageimage::Edge {
    match var("EDGE").as_deref() {
        None => pageimage::Edge::default(),
        Some("soft8") => pageimage::Edge::Soft { bits: 8 },
        Some(name) => pageimage::Edge::parse(name).unwrap(),
    }
}

/// The text layer of a Vision page, one line per Vision line.
fn lines_of(page: &vision::Page) -> Vec<Line> {
    page.lines
        .iter()
        .filter_map(|l| {
            let words = l
                .words
                .iter()
                .map(|w| {
                    Word::new(
                        w.text.clone(),
                        w.bounds.x,
                        w.bounds.y,
                        w.bounds.width,
                        w.bounds.height,
                    )
                })
                .collect();
            Line::from_boxes(words)
        })
        .collect()
}

/// Vision's reading of each page (kept in memory only).
fn vision_pages(scans: &[Vec<u8>]) -> Vec<vision::Page> {
    let t = Instant::now();
    let read = vision::recognize_pages(scans, &vision::Options::default(), 2);
    eprintln!("vision on the scans: {:.1} s", t.elapsed().as_secs_f64());
    read.into_iter().map(|page| page.expect("vision")).collect()
}

/// Mean luminance and colourfulness of the drawing and the scan over the
/// pixels of the truth layer in a class.
struct Class {
    n: u64,
    scan_lum: f64,
    drawn_lum: f64,
    scan_colour: f64,
    drawn_colour: f64,
}

impl Class {
    fn new() -> Self {
        Self {
            n: 0,
            scan_lum: 0.0,
            drawn_lum: 0.0,
            scan_colour: 0.0,
            drawn_colour: 0.0,
        }
    }
    fn add(&mut self, scan: &[u8], drawn: &[u8]) {
        let lum =
            |p: &[u8]| 0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2]);
        let colour =
            |p: &[u8]| f64::from(*p[..3].iter().max().unwrap() - *p[..3].iter().min().unwrap());
        self.n += 1;
        self.scan_lum += lum(scan);
        self.drawn_lum += lum(drawn);
        self.scan_colour += colour(scan);
        self.drawn_colour += colour(drawn);
    }
    /// "contrast scan/drawn" against `paper`, or colourfulness for colour.
    fn show(&self, paper: f64, colour: bool) -> String {
        if self.n == 0 {
            return "-".to_owned();
        }
        let n = self.n as f64;
        if colour {
            format!("{:.0}/{:.0}", self.scan_colour / n, self.drawn_colour / n)
        } else {
            format!(
                "{:.0}/{:.0}",
                paper - self.scan_lum / n,
                paper - self.drawn_lum / n
            )
        }
    }
}

fn truth_classes(
    truth: &PagePixels,
    scan: &PagePixels,
    drawn: &[u8],
    boxes: &[pageimage::TextBox],
) -> String {
    let mut dark = Class::new();
    let mut other = Class::new();
    let mut faint = Class::new();
    let mut in_box = vec![0_u8; truth.width * truth.height];
    for b in boxes {
        let (x0, x1) = (
            b.x.max(0.0) as usize,
            ((b.x + b.width) as usize).min(truth.width),
        );
        let (y0, y1) = (
            b.y.max(0.0) as usize,
            ((b.y + b.height) as usize).min(truth.height),
        );
        for y in y0..y1 {
            in_box[y * truth.width + x0..y * truth.width + x1.max(x0)].fill(1);
        }
    }
    let mut coloured = Class::new();
    let mut paper_sum = 0.0_f64;
    let mut paper_n = 0.0_f64;
    // Faint marks are pale pixels of the truth with nothing dark near them
    // (the pale rim of a dark stroke is not a faint mark).
    let darkish: Vec<u8> = truth
        .rgbx
        .as_chunks::<4>()
        .0
        .iter()
        .map(|t| {
            u8::from(
                0.299 * f64::from(t[0]) + 0.587 * f64::from(t[1]) + 0.114 * f64::from(t[2]) < 190.0,
            )
        })
        .collect();
    let near_dark = pageimage::raster::dilate(&darkish, truth.width, truth.height, 4);
    for (i, t) in truth.rgbx.as_chunks::<4>().0.iter().enumerate() {
        let lum = 0.299 * f64::from(t[0]) + 0.587 * f64::from(t[1]) + 0.114 * f64::from(t[2]);
        let chroma = t[..3].iter().max().unwrap() - t[..3].iter().min().unwrap();
        let s = &scan.rgbx[4 * i..4 * i + 4];
        let d = &drawn[4 * i..4 * i + 4];
        if t[0] == 255 && t[1] == 255 && t[2] == 255 {
            if i % 97 == 0 {
                paper_sum +=
                    0.299 * f64::from(s[0]) + 0.587 * f64::from(s[1]) + 0.114 * f64::from(s[2]);
                paper_n += 1.0;
            }
            continue;
        }
        if chroma > 40 {
            coloured.add(s, d);
        } else if lum < 128.0 && in_box[i] != 0 {
            dark.add(s, d);
        } else if lum < 128.0 {
            other.add(s, d);
        } else if (200.0..=250.0).contains(&lum) && chroma < 12 && near_dark[i] == 0 {
            faint.add(s, d);
        }
    }
    let paper = paper_sum / paper_n.max(1.0);
    format!(
        "{}\t{}\t{}\t{}",
        dark.show(paper, false),
        other.show(paper, false),
        faint.show(paper, false),
        coloured.show(paper, true)
    )
}

fn pipeline(
    scans: &[Vec<u8>],
    names: &[String],
    pages: &[Vec<Line>],
    read: &[vision::Page],
    level: Level,
) {
    let refs: Vec<&[u8]> = scans.iter().map(Vec::as_slice).collect();
    let lines: Vec<&[Line]> = pages.iter().map(Vec::as_slice).collect();
    let expected: Vec<Vec<verify::Expected>> = read.iter().map(verify::expected_as_read).collect();
    let with_read = var("READ").as_deref() != Some("0");
    let t = Instant::now();
    let encoded = pageimage::encode_pages(&pageimage::Job {
        scans: &refs,
        received: &[],
        lines: &lines,
        expected: &expected,
        dpi: 300.0,
        level,
        edge: edge(),
        workers: pageimage::workers(var("WORKERS").and_then(|v| v.parse().ok()).unwrap_or(4)),
        stop: None,
        read: with_read.then_some(&verify::read_by_vision),
    });
    let secs = t.elapsed().as_secs_f64();
    println!("page\tstored\tbytes\tseconds\treading\tfallbacks");
    for (name, e) in names.iter().zip(&encoded) {
        let mut fallbacks: Vec<String> = e.fallbacks.iter().map(ToString::to_string).collect();
        if let Some(why) = &e.inconclusive {
            fallbacks.push(why.to_string());
        }
        if let Some(why) = &e.reads_better {
            fallbacks.push(why.to_string());
        }
        println!(
            "{name}\t{}\t{}\t{:.2}\t{}\t{}",
            e.stored.level(),
            e.bytes,
            e.seconds,
            e.agreement.map_or_else(
                || "-".to_owned(),
                |a| format!(
                    "{}/{} {}+{}/{} near {}",
                    a.missed, a.words, a.digits_changed, a.digits_unread, a.digits, a.nearby
                )
            ),
            fallbacks.join(" | ")
        );
    }
    println!("{}", pageimage::Summary::of(&encoded, &refs, edge(), secs));
}

#[allow(clippy::too_many_lines)] // one measuring loop and its table
fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: pdf_images OUTDIR PAGE.jpg [PAGE.jpg ...]");
        return ExitCode::from(2);
    }
    let out = PathBuf::from(&args[0]);
    fs::create_dir_all(&out).unwrap();
    let paths: Vec<&String> = args[1..].iter().collect();
    let dpi = 300.0;
    let params = params(dpi);
    let levels: Vec<Level> = var("LEVELS")
        .unwrap_or_else(|| "layered,recompressed,original".to_owned())
        .split(',')
        .map(|l| Level::parse(l).unwrap())
        .collect();
    let with_vision = var("VISION").is_some();
    let render_png = var("RENDER").is_some();

    let scans: Vec<Vec<u8>> = paths.iter().map(|p| fs::read(p).unwrap()).collect();
    let names: Vec<String> = paths
        .iter()
        .map(|p| {
            Path::new(p)
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    let read = vision_pages(&scans);
    let pages: Vec<Vec<Line>> = read.iter().map(lines_of).collect();
    if var("PIPELINE").is_some() {
        pipeline(&scans, &names, &pages, &read, levels[0]);
        return ExitCode::SUCCESS;
    }

    println!(
        "page\tlevel\tbytes\tseconds\tpictures\tinks\tpasses\tfailing\tmean_ssim\tworst_ssim\ttone\tcolour\tgroups\tlost\tadded\tshare\tgroup_colour\tbox_clusters\twords\tmissed\tdigits\tdigits_changed+unread\tread_s\ttext_ink\tother_ink\tfaint\tcoloured"
    );
    let mut stored_all: Vec<Vec<Stored>> = vec![Vec::new(); levels.len()];
    for (n, path) in paths.iter().enumerate() {
        let name = &names[n];
        let scan = PagePixels::decode(&scans[n]).unwrap();
        let lines = &pages[n];
        let boxes = pageimage::text_boxes(lines);
        let truth_path = Path::new(path).with_extension("ink.png");
        let truth = (truth_path.exists() && !name.starts_with("skew"))
            .then(|| PagePixels::decode(&fs::read(&truth_path).unwrap()).ok())
            .flatten()
            .filter(|t| t.width == scan.width && t.height == scan.height);
        for (li, &level) in levels.iter().enumerate() {
            let t = Instant::now();
            let (stored, report) = store(level, &scan, &boxes, &params, name);
            let secs = t.elapsed().as_secs_f64();
            let bytes = stored.bytes(&scans[n]);
            let drawn = pageimage::render(&stored, &scan).unwrap();
            let report = report.unwrap_or_else(|| {
                pageimage::guard::check(
                    &scan.rgbx,
                    &pageimage::guard::Drawing::Whole(&drawn),
                    scan.width,
                    scan.height,
                    &boxes,
                    &pageimage::guard::Settings::of(&params),
                )
            });
            let png = (render_png || with_vision).then(|| png_of(&scan, &drawn));
            if let (Some(png), true) = (&png, render_png) {
                fs::write(out.join(format!("{name}.{level}.png")), png).unwrap();
            }
            let reading = match (&png, with_vision) {
                (Some(png), true) => {
                    let t = Instant::now();
                    let drawn = verify::read_by_vision(std::slice::from_ref(png), None).remove(0);
                    let secs = t.elapsed().as_secs_f64();
                    match drawn {
                        Some(words) => {
                            let a = verify::compare(&verify::expected_as_read(&read[n]), &words);
                            format!(
                                "{}\t{}\t{}\t{}+{}\t{secs:.2}",
                                a.words, a.missed, a.digits, a.digits_changed, a.digits_unread
                            )
                        }
                        None => "unread\t-\t-\t-\t-".to_owned(),
                    }
                }
                _ => "-\t-\t-\t-\t-".to_owned(),
            };
            let truth_cols = truth.as_ref().map_or_else(
                || "-\t-\t-\t-".to_owned(),
                |t| truth_classes(t, &scan, &drawn, &boxes),
            );
            let (pictures, inks) = match &stored {
                Stored::Layered(l) => (l.pictures.len(), l.inks.len()),
                _ => (0, 0),
            };
            let full = if var("REPORT").is_some() {
                format!("\t{report:?}")
            } else {
                String::new()
            };
            println!(
                "{name}\t{level}\t{bytes}\t{secs:.2}\t{pictures}\t{inks}\t{}\t{}\t{:.3}\t{:.3}\t{:.1}\t{:.1}\t{}\t{}\t{}\t{:.2}\t{:.1}\t{:?}\t{reading}\t{truth_cols}{full}",
                report.passes(&params.bounds),
                report.failures(&params.bounds).join(","),
                report.mean_ssim,
                report.worst_ssim,
                report.worst_tone,
                report.worst_colour,
                report.ink_groups,
                report.lost,
                report.added,
                report.worst_group_loss,
                report.worst_group_colour,
                report.worst_box_cluster,
            );
            stored_all[li].push(stored);
        }
    }
    for (li, level) in levels.iter().enumerate() {
        let path = out.join(format!("{level}.pdf"));
        write_pdf(&path, &stored_all[li], &scans, &pages, dpi);
        eprintln!("{level}: {} bytes", fs::metadata(&path).unwrap().len());
    }
    ExitCode::SUCCESS
}

/// A drawing of `scan`'s size as a PNG file.
fn png_of(scan: &PagePixels, drawn: &[u8]) -> Vec<u8> {
    let (w, h) = (scan.width as u32, scan.height as u32);
    RgbaImage::new(w, h, drawn.to_vec())
        .unwrap()
        .into_png_scaled(w, h)
        .unwrap()
}

/// The page stored at `level` without the guard's fallbacks, and the
/// guard's measures where the level made a picture.
fn store(
    level: Level,
    scan: &PagePixels,
    boxes: &[pageimage::TextBox],
    params: &Params,
    name: &str,
) -> (Stored, Option<Report>) {
    match level {
        Level::Layered => match pageimage::layered(scan, boxes, 300.0, params) {
            Ok((l, r)) => (Stored::Layered(l), Some(r)),
            Err(e) => {
                eprintln!("{name}: layered: {e}");
                (Stored::Original, None)
            }
        },
        Level::Recompressed => match pageimage::recompressed(scan, boxes, params) {
            Ok((j, r)) => (Stored::Recompressed(j), Some(r)),
            Err(e) => {
                eprintln!("{name}: recompressed: {e}");
                (Stored::Original, None)
            }
        },
        Level::Original => (Stored::Original, None),
    }
}

/// A PDF of the pages as stored, with their text layers.
fn write_pdf(path: &Path, stored: &[Stored], scans: &[Vec<u8>], lines: &[Vec<Line>], dpi: f64) {
    // As a run writes it: compressed content unless every page is a scan
    // as received.
    let compress = stored.iter().any(|s| *s != Stored::Original);
    let mut w = PdfWriter::new(fs::File::create(path).unwrap())
        .unwrap()
        .with_compressed_content(compress);
    for (n, stored) in stored.iter().enumerate() {
        match stored {
            Stored::Original => w
                .add_page(&Page {
                    jpeg: &scans[n],
                    dpi,
                    lines: &lines[n],
                })
                .unwrap(),
            Stored::Recompressed(image) => w.add_picture_page(image, dpi, &lines[n]).unwrap(),
            Stored::Layered(l) => w.add_layered_page(l, dpi, &lines[n]).unwrap(),
        };
    }
    w.finish().unwrap();
}
