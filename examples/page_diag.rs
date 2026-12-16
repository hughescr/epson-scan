//! Why the checks of the layered page encoder reject a page: a diagnosis of
//! one page, for pages whose content only their owner may see.
//!
//! ```text
//! page_diag --dpi N --out DIR [--full] [--encode] [--edges sharp|soft|soft2] PAGE.jpg
//! ```
//!
//! Reads the page with Vision as `scand process` does (orientation, then the
//! page pipeline's text layer, Vision's words only), encodes it ONCE as
//! `layered` with no round of repair and no fallback (the black-and-white
//! form where the guard passes it; the three layers otherwise), draws it back
//! as the guard does and runs both checks, for reporting only. `--edges`
//! sets the ink edges (`--pdf-edges`; the default without it). Writes into
//! `DIR`:
//!
//! - `summary.txt`: the page, the form and size, every measure of the
//!   fidelity guard with its bound, the two colour measures also taken pixel by
//!   pixel on the scan as it is (`fringe` 0, its colour fringes left in),
//!   the failing measures (the names of the fallback line), the
//!   reading check's counts (words read the same at their place and only
//!   near it, digit words read differently and not read, the digit strings
//!   of the scan missing from the drawing and those of the drawing not on
//!   the scan, words whose reading on the drawing turned upside down is the
//!   scan's), and a baseline of Vision's own instability: the same counts
//!   for Vision's reading of the scan decoded and saved as PNG, and of the
//!   scan re-encoded as JPEG at 0.9;
//! - `guard.tsv`: one row for each failing item of the pixel guard;
//! - `reading.tsv`: one row for each word not read the same (with whether
//!   its reading turned upside down is the scan's);
//! - `guard-NN.png`, `reading-NN.png`: crops (scan, composed page and their
//!   difference, 4 x the difference's size, side by side, a magenta bar
//!   between);
//! - with `--full`, `scan.png` and `composed.png`;
//! - with `--encode`, the page also as a run stores it
//!   ([`scand::pageimage::encode_pages`]: layered with its rounds of repair,
//!   the fallbacks and the reading check), written into a one-page PDF (no
//!   text layer) that `CoreGraphics` draws back as a viewer does:
//!   `scan.png`, `composed.png` (the stored page as the guard composes it;
//!   this one, not the single pass's), `rendered.png` (the PDF drawn), and
//!   `regions.tsv`, the mean red, green and blue of the paper (pixels with
//!   nothing darker than the paper by 12 within 4 pixels) in each kind of
//!   region (the background, picture regions the single pass found,
//!   picture regions made or grown by repair) and of the ink outside the
//!   pictures, on the scan, the composed page and the rendered page; the
//!   same table and the stored form end `summary.txt`.
//!
//! Numbers and pictures only: the words are used to count and compare and
//! are never written, printed or logged. Standard output is `summary.txt`
//! and the two files' row counts. `FRINGE=N` sets the guard's colour scale
//! ([`scand::pageimage::Params::guard_fringe`]).

// A diagnostic tool: its casts are of pixel counts and coordinates.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use scand::imageio::{RgbaImage, jpeg_of_pixels};
use scand::orient;
use scand::pageimage::regions::Rect;
use scand::pageimage::verify::{self, Agreement, Reading};
use scand::pageimage::{self, Codec, Edge, Level, PagePixels, Params, Stored, guard};
use scand::pdf::{Line, Page, PdfWriter};
use scand::pipeline;
use scand::vision;

/// Pixels of the scan around a crop's item.
const MARGIN: usize = 30;
/// The most guard crops, and reading crops.
const GUARD_CROPS: usize = 12;
const READING_CROPS: usize = 16;
/// The widest panel of a crop, in output pixels (the enlargement drops from
/// 4 to 1 for a larger item).
const PANEL_MAX: usize = 1200;
const BAR: usize = 8;

struct Args {
    dpi: f64,
    out: PathBuf,
    full: bool,
    encode: bool,
    edge: Edge,
    page: PathBuf,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let (mut dpi, mut out, mut full, mut page) = (None, None, false, None);
    let (mut encode, mut edge) = (false, Edge::default());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--dpi" => {
                dpi = Some(
                    it.next()
                        .and_then(|v| v.parse::<f64>().ok())
                        .filter(|d| d.is_finite() && *d > 0.0)
                        .ok_or("--dpi needs a positive number")?,
                );
            }
            "--out" => out = Some(PathBuf::from(it.next().ok_or("--out needs a directory")?)),
            "--full" => full = true,
            "--encode" => encode = true,
            "--edges" => {
                edge = Edge::parse(it.next().ok_or("--edges needs a setting")?)
                    .map_err(|e| format!("--edges {e}"))?;
            }
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            other => {
                if page.replace(PathBuf::from(other)).is_some() {
                    return Err("one page only".to_owned());
                }
            }
        }
    }
    Ok(Args {
        dpi: dpi.ok_or("--dpi N is required")?,
        out: out.ok_or("--out DIR is required")?,
        full,
        encode,
        edge,
        page: page.ok_or("a page file is required")?,
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse(&args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!(
                "page_diag: {e}\nusage: page_diag --dpi N --out DIR [--full] [--encode] \
                 [--edges sharp|soft|soft2] PAGE.jpg"
            );
            return ExitCode::from(2);
        }
    };
    // The Vision self-check, as every program that reads with Vision does
    // it: a damaged model is repaired by removing this program's own model
    // cache and starting again with the same arguments.
    if let Err(damaged) = vision::health::startup(&mut io::stderr()) {
        eprintln!("page_diag: {damaged}");
        return ExitCode::from(7);
    }
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("page_diag: {e}");
            ExitCode::FAILURE
        }
    }
}

/// One reading of the page to compare with the scan's.
struct Reread {
    name: &'static str,
    words: Option<Vec<verify::Word>>,
}

impl Reread {
    fn agreement(&self, expected: &[verify::Expected]) -> Option<Agreement> {
        self.words.as_ref().map(|w| verify::compare(expected, w))
    }

    fn readings(&self, expected: &[verify::Expected]) -> Option<Vec<Reading>> {
        self.words.as_ref().map(|w| verify::readings(expected, w))
    }
}

fn counts(a: Option<Agreement>, bounds: &verify::Bounds) -> String {
    match a {
        Some(a) => format!(
            "words {}; read the same at their place {}, only near it {}; not read the same {}; \
             digit words {}; digit words read differently {}; digit words not read {}; digit \
             strings of the scan missing from the page {}, of the page not on the scan {}; \
             reading check {}",
            a.words,
            a.words - a.missed - a.nearby,
            a.nearby,
            a.missed,
            a.digits,
            a.digits_changed,
            a.digits_unread,
            a.digit_strings_missing,
            a.digit_strings_extra,
            if a.passes(bounds) { "passes" } else { "fails" }
        ),
        None => "Vision could not read it".to_owned(),
    }
}

fn png_of(rgbx: Vec<u8>, width: usize, height: usize) -> Result<Vec<u8>, String> {
    let (w, h) = (
        u32::try_from(width).map_err(|_| "page too wide")?,
        u32::try_from(height).map_err(|_| "page too tall")?,
    );
    RgbaImage::new(w, h, rgbx)
        .ok_or_else(|| "image size".to_owned())?
        .into_png_scaled(w, h)
        .map_err(|e| e.to_string())
}

fn has_digit(text: &str) -> bool {
    text.chars().any(|c| c.is_ascii_digit())
}

/// The edit distance of two strings, in characters.
fn distance(a: &[char], b: &[char]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, &ca) in a.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let up = row[j + 1];
            row[j + 1] = (diagonal + usize::from(ca != cb))
                .min(up + 1)
                .min(row[j] + 1);
            diagonal = up;
        }
    }
    row[b.len()]
}

/// What the scan and the drawing hold in one rectangle.
struct Stats {
    /// Pixels that differ from the rectangle's commonest level by 40 or
    /// more (the ink), and the means over them.
    ink: usize,
    scan_rgb: [f64; 3],
    drawn_rgb: [f64; 3],
    scan_lum: f64,
    drawn_lum: f64,
    /// The larger of the means of |Cb - 128| and |Cr - 128| over every
    /// pixel of the rectangle.
    scan_chroma: f64,
    drawn_chroma: f64,
}

fn lum(p: &[u8]) -> f64 {
    0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2])
}

/// Cb - 128 and Cr - 128 of a pixel (JPEG's).
fn chroma(p: &[u8]) -> (f64, f64) {
    let (r, g, b) = (f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
    (
        -0.168_736 * r - 0.331_264 * g + 0.5 * b,
        0.5 * r - 0.418_688 * g - 0.081_312 * b,
    )
}

#[allow(clippy::many_single_char_names)] // pixel coordinates and the two images' pixels
fn stats(scan: &[u8], drawn: &[u8], width: usize, height: usize, r: Rect) -> Stats {
    let (x1, y1) = (r.x1.min(width), r.y1.min(height));
    let mut hist = [0_u32; 32];
    for y in r.y0..y1 {
        for x in r.x0..x1 {
            hist[(lum(&scan[(y * width + x) * 4..]) / 8.0) as usize % 32] += 1;
        }
    }
    let common = hist
        .iter()
        .enumerate()
        .max_by_key(|&(_, &n)| n)
        .map_or(0, |(i, _)| i);
    let level = common as f64 * 8.0 + 4.0;
    let (mut ink, mut n) = (0_usize, 0_usize);
    let mut sums = [[0.0_f64; 3]; 2];
    let mut lums = [0.0_f64; 2];
    let mut cs = [[0.0_f64; 2]; 2];
    for y in r.y0..y1 {
        for x in r.x0..x1 {
            let i = (y * width + x) * 4;
            let (s, d) = (&scan[i..i + 3], &drawn[i..i + 3]);
            n += 1;
            for (k, p) in [s, d].into_iter().enumerate() {
                let (cb, cr) = chroma(p);
                cs[k][0] += cb;
                cs[k][1] += cr;
            }
            if (lum(s) - level).abs() >= 40.0 {
                ink += 1;
                for (k, p) in [s, d].into_iter().enumerate() {
                    for (c, v) in sums[k].iter_mut().zip(p) {
                        *c += f64::from(*v);
                    }
                    lums[k] += lum(p);
                }
            }
        }
    }
    // No ink found (a faint item): the means of every pixel instead.
    if ink == 0 && n > 0 {
        for y in r.y0..y1 {
            for x in r.x0..x1 {
                let i = (y * width + x) * 4;
                for (k, p) in [&scan[i..i + 3], &drawn[i..i + 3]].into_iter().enumerate() {
                    for (c, v) in sums[k].iter_mut().zip(p) {
                        *c += f64::from(*v);
                    }
                    lums[k] += lum(p);
                }
            }
        }
    }
    let m = if ink > 0 { ink } else { n }.max(1) as f64;
    let all = n.max(1) as f64;
    Stats {
        ink,
        scan_rgb: sums[0].map(|v| v / m),
        drawn_rgb: sums[1].map(|v| v / m),
        scan_lum: lums[0] / m,
        drawn_lum: lums[1] / m,
        scan_chroma: (cs[0][0] / all).abs().max((cs[0][1] / all).abs()),
        drawn_chroma: (cs[1][0] / all).abs().max((cs[1][1] / all).abs()),
    }
}

/// A crop around `r` (plus [`MARGIN`]): the scan, the drawing and their
/// absolute difference amplified 4 x, enlarged by nearest neighbour, side by
/// side with a magenta bar between.
fn crop(
    scan: &[u8],
    drawn: &[u8],
    width: usize,
    height: usize,
    r: Rect,
) -> Result<Vec<u8>, String> {
    let (x0, y0) = (r.x0.saturating_sub(MARGIN), r.y0.saturating_sub(MARGIN));
    let (x1, y1) = ((r.x1 + MARGIN).min(width), (r.y1 + MARGIN).min(height));
    let (cw, ch) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    if cw == 0 || ch == 0 {
        return Err("empty crop".to_owned());
    }
    let factor = (PANEL_MAX / cw.max(ch)).clamp(1, 4);
    let (pw, ph) = (cw * factor, ch * factor);
    let total = 3 * pw + 2 * BAR;
    let mut out = vec![255_u8; total * ph * 4];
    for y in 0..ph {
        let sy = y0 + y / factor;
        for panel in 0..3 {
            let base = panel * (pw + BAR);
            for x in 0..pw {
                let i = (sy * width + x0 + x / factor) * 4;
                let o = (y * total + base + x) * 4;
                for c in 0..3 {
                    out[o + c] = match panel {
                        0 => scan[i + c],
                        1 => drawn[i + c],
                        _ => scan[i + c].abs_diff(drawn[i + c]).saturating_mul(4),
                    };
                }
            }
            if panel < 2 {
                for x in 0..BAR {
                    let o = (y * total + base + pw + x) * 4;
                    out[o..o + 4].copy_from_slice(&[255, 0, 255, 255]);
                }
            }
        }
    }
    png_of(out, total, ph)
}

/// A word the reading check counts as not read the same.
struct Miss {
    index: usize,
    digit: bool,
    changed: bool,
    scan_chars: usize,
    read_chars: usize,
    distance: usize,
    /// What is read at its place, turned upside down ([`upside_down`]),
    /// is its text but for a character at most: Vision read the word (on
    /// the scan or on the drawing) as text turned 180 degrees.
    upside: bool,
}

/// `text` as it reads turned 180 degrees, as far as digits go: the
/// characters in reverse order, each as its glyph turned over reads (6 and
/// 9; 7 and L; 3 and E; 4 and h; 0 1 2 5 8 / . - read as themselves or
/// their [`verify::fold`] look-alikes O I Z S B).
fn upside_down(text: &str) -> String {
    text.chars()
        .rev()
        .map(|c| match c {
            '6' => '9',
            '9' => '6',
            '7' => 'L',
            'L' => '7',
            '3' => 'E',
            'E' => '3',
            '4' => 'h',
            'h' => '4',
            '\'' => ',',
            other => other,
        })
        .collect()
}

fn rect_cols(r: Rect) -> String {
    format!("{}\t{}\t{}\t{}", r.x0, r.y0, r.width(), r.height())
}

/// Write `bytes` to `dir/name`.
fn write(dir: &Path, name: &str, bytes: &[u8]) -> Result<(), String> {
    fs::write(dir.join(name), bytes).map_err(|e| format!("{name}: {e}"))
}

/// Remove the crops of an earlier run in `dir` (files this tool names).
fn clear_crops(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let ours = (name.starts_with("guard-") || name.starts_with("reading-"))
            && Path::new(&name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
            && name.len() <= "reading-00.png".len() + 1;
        if ours {
            let _ = fs::remove_file(e.path());
        }
    }
}

#[allow(clippy::too_many_lines)] // one diagnosis, top to bottom
fn run(args: &Args) -> Result<(), String> {
    let jpeg = fs::read(&args.page).map_err(|e| format!("{}: {e}", args.page.display()))?;

    // Vision reads the scan as `scand process` does: oriented upright, then
    // the page pipeline (Vision's own words, no other reader).
    let recognize = |images: &[Vec<u8>]| {
        vision::recognize_pages(images, &vision::Options::default(), vision::DEFAULT_WORKERS)
    };
    let recognition = orient::recognize_upright(
        std::slice::from_ref(&jpeg),
        orient::Setting::default(),
        &recognize,
    );
    let turned = recognition.turned.first().cloned().flatten();
    let read = recognition
        .pages
        .into_iter()
        .next()
        .ok_or("Vision gave no page")?
        .map_err(|e| format!("Vision could not read the page: {e}"))?;
    let scan_bytes: Vec<u8> = turned.map_or(jpeg, |t| (*t).clone());
    let options = pipeline::Options {
        dpi: args.dpi,
        ..pipeline::Options::default()
    };
    let prepared = pipeline::prepare_page(&read, &[], &[], &options);
    drop(read);
    let expected = prepared.expected_words();
    let boxes = pageimage::text_boxes(&prepared.lines);

    // The encoding: once, no repair, no fallback.
    let scan = PagePixels::decode(&scan_bytes).map_err(|e| format!("decode: {e}"))?;
    let (w, h) = (scan.width, scan.height);
    let mut params = Params::for_dpi(args.dpi);
    params.edge = args.edge;
    if let Some(fringe) = std::env::var("FRINGE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        params.guard_fringe = fringe;
    }
    let (layers, encoder_report) =
        objc2::rc::autoreleasepool(|_| pageimage::layered_once(&scan, &boxes, args.dpi, &params))?;
    let (composed, report, items) =
        objc2::rc::autoreleasepool(|_| pageimage::diagnose(&scan, &boxes, &layers, &params))?;
    let bounds = &params.bounds;
    // The colour measures pixel by pixel (`fringe` 0), for comparison with
    // the guard's, taken at the scale of a stroke.
    let pixel_scale = guard::check(
        &scan.rgbx,
        &guard::Drawing::Whole(&composed),
        w,
        h,
        &boxes,
        &guard::Settings {
            fringe: 0,
            ..guard::Settings::of(&params)
        },
    );

    // Vision on the drawing and on the two copies of the scan.
    let (wu, hu) = (
        u32::try_from(w).map_err(|_| "page too wide")?,
        u32::try_from(h).map_err(|_| "page too tall")?,
    );
    let drawn_png = png_of(composed.clone(), w, h)?;
    let scan_png = png_of(scan.rgbx.clone(), w, h)?;
    let scan_jpeg = jpeg_of_pixels(&scan.rgbx, wu, hu, 4, 0.9).map_err(|e| format!("jpeg: {e}"))?;
    let files = vec![drawn_png, scan_png, scan_jpeg];
    let mut reads = verify::read_by_vision(&files, None).into_iter();
    drop(files);
    let mut next = |name| Reread {
        name,
        words: reads.next().flatten(),
    };
    let drawing = next("the drawn page");
    let png = next("the scan decoded and saved as PNG");
    let jpeg90 = next("the scan re-encoded as JPEG at quality 0.9");

    // The page as the encoder sees it: grey or colour.
    let scan_colour = pageimage::page_has_colour(&scan, params.colour_cell);
    let detected = if scan_colour { "colour" } else { "grey" };
    let background = if layers.background.grey {
        "grey"
    } else {
        "colour"
    };

    fs::create_dir_all(&args.out).map_err(|e| format!("{}: {e}", args.out.display()))?;
    clear_crops(&args.out);

    // guard.tsv and its crops.
    let mut ranked: Vec<&guard::Item> = items.iter().collect();
    ranked.sort_by(|a, b| b.excess().total_cmp(&a.excess()));
    let mut guard_tsv = String::from(
        "kind\tx\ty\twidth\theight\tvalue\tbound\texcess\tplace_x\tplace_y\tplace_width\t\
         place_height\tink_pixels\tscan_r\tscan_g\tscan_b\tcomposed_r\tcomposed_g\tcomposed_b\t\
         scan_lum\tcomposed_lum\tscan_detected\tbackground_image\tscan_chroma\tcomposed_chroma\t\
         crop\n",
    );
    let mut cropped: Vec<Rect> = Vec::new();
    for item in &ranked {
        let s = stats(&scan.rgbx, &composed, w, h, item.area);
        let name = if let Some(n) = cropped.iter().position(|r| *r == item.area) {
            Some(n + 1)
        } else if cropped.len() < GUARD_CROPS {
            cropped.push(item.area);
            let n = cropped.len();
            write(
                &args.out,
                &format!("guard-{n:02}.png"),
                &crop(&scan.rgbx, &composed, w, h, item.area)?,
            )?;
            Some(n)
        } else {
            None
        };
        let _ = writeln!(
            guard_tsv,
            "{}\t{}\t{:.4}\t{:.4}\t{:.2}\t{}\t{}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{}\t{}\t{:.1}\t{:.1}\t{}",
            item.kind,
            rect_cols(item.area),
            item.value,
            item.bound,
            item.excess(),
            rect_cols(item.place),
            s.ink,
            s.scan_rgb[0],
            s.scan_rgb[1],
            s.scan_rgb[2],
            s.drawn_rgb[0],
            s.drawn_rgb[1],
            s.drawn_rgb[2],
            s.scan_lum,
            s.drawn_lum,
            detected,
            background,
            s.scan_chroma,
            s.drawn_chroma,
            name.map_or(String::new(), |n| format!("guard-{n:02}.png")),
        );
    }
    write(&args.out, "guard.tsv", guard_tsv.as_bytes())?;

    // reading.tsv and its crops.
    let drawing_readings = drawing.readings(&expected);
    let png_readings = png.readings(&expected);
    let jpeg_readings = jpeg90.readings(&expected);
    let outcome = |r: Option<&Vec<Reading>>, i: usize| match r.map(|r| r[i]) {
        Some(Reading::Same) => "same",
        Some(Reading::Nearby) => "same, near its place",
        Some(Reading::Changed) => "read differently",
        Some(Reading::Unread) => "not read",
        None => "Vision could not read it",
    };
    let mut misses: Vec<Miss> = Vec::new();
    if let (Some(rs), Some(words)) = (&drawing_readings, &drawing.words) {
        for (i, (e, r)) in expected.iter().zip(rs).enumerate() {
            if r.is_same() {
                continue;
            }
            let here: Vec<char> = verify::read_here(e, words).chars().collect();
            let (scan_chars, dist) = e
                .texts
                .iter()
                .map(|t| {
                    let t: Vec<char> = t.chars().collect();
                    (t.len(), distance(&t, &here))
                })
                .min_by_key(|&(_, d)| d)
                .unwrap_or((0, here.len()));
            let turned: Vec<char> = verify::fold(&upside_down(&here.iter().collect::<String>()))
                .chars()
                .collect();
            let upside = !here.is_empty()
                && e.texts.iter().any(|t| {
                    let t: Vec<char> = verify::fold(t).chars().collect();
                    t.len() >= 3 && distance(&t, &turned) <= 1
                });
            misses.push(Miss {
                index: i,
                digit: e.texts.iter().any(|t| has_digit(t)),
                changed: *r == Reading::Changed,
                scan_chars,
                read_chars: here.len(),
                distance: dist,
                upside,
            });
        }
    }
    misses.sort_by(|a, b| {
        b.digit
            .cmp(&a.digit)
            .then(b.distance.cmp(&a.distance))
            .then(a.index.cmp(&b.index))
    });
    let mut reading_tsv = String::from(
        "x\ty\twidth\theight\tdigits\toutcome\tscan_chars\tread_chars\tedit_distance\t\
         upside_down\tpng_reading\tjpeg90_reading\tcrop\n",
    );
    for (n, m) in misses.iter().enumerate() {
        let e = &expected[m.index];
        let crop_name = (n < READING_CROPS).then(|| format!("reading-{:02}.png", n + 1));
        if let Some(name) = &crop_name {
            let r = Rect {
                x0: e.x.max(0.0) as usize,
                y0: e.y.max(0.0) as usize,
                x1: ((e.x + e.width).max(0.0) as usize).min(w),
                y1: ((e.y + e.height).max(0.0) as usize).min(h),
            };
            write(&args.out, name, &crop(&scan.rgbx, &composed, w, h, r)?)?;
        }
        let _ = writeln!(
            reading_tsv,
            "{:.0}\t{:.0}\t{:.0}\t{:.0}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            e.x,
            e.y,
            e.width,
            e.height,
            if m.digit { "yes" } else { "no" },
            if m.changed {
                "read differently"
            } else {
                "not read"
            },
            m.scan_chars,
            m.read_chars,
            m.distance,
            if m.upside { "yes" } else { "no" },
            outcome(png_readings.as_ref(), m.index),
            outcome(jpeg_readings.as_ref(), m.index),
            crop_name.unwrap_or_default(),
        );
    }
    write(&args.out, "reading.tsv", reading_tsv.as_bytes())?;

    if args.full {
        write(&args.out, "scan.png", &png_of(scan.rgbx.clone(), w, h)?)?;
        write(&args.out, "composed.png", &png_of(composed.clone(), w, h)?)?;
    }

    // summary.txt
    let mut s = String::new();
    let _ = writeln!(s, "page: {w} x {h} pixels at {} dpi", args.dpi);
    let form = if layers.bitonal {
        "black and white (one stencil on a flat background; the guard passed it)".to_owned()
    } else {
        format!(
            "three-layer (background {}x{} cells of {} px, {}; {} picture regions; {} inks)",
            layers.background.width,
            layers.background.height,
            layers.background_scale,
            background,
            layers.pictures.len(),
            layers.inks.len()
        )
    };
    let _ = writeln!(s, "form: {form}");
    let _ = writeln!(
        s,
        "bytes: {} (scan {}; background {}, pictures {}, inks {})",
        layers.bytes(),
        scan_bytes.len(),
        layers.background.bytes.len(),
        layers
            .pictures
            .iter()
            .map(|p| p.image.bytes.len())
            .sum::<usize>(),
        layers.inks.iter().map(|i| i.mask.len()).sum::<usize>(),
    );
    let _ = writeln!(
        s,
        "scan detected by the encoder as: {detected}; its background image is {background}"
    );
    let _ = writeln!(
        s,
        "text layer: {} words checked by the reading check, {} word boxes checked by the guard",
        expected.len(),
        report.boxes
    );
    let _ = writeln!(
        s,
        "guard: {} ({} marks of the scan checked; mean tile SSIM {:.3})",
        if report.passes(bounds) {
            "passes"
        } else {
            "fails"
        },
        report.ink_groups,
        report.mean_ssim
    );
    let _ = writeln!(s, "  measure\tvalue\tbound\tverdict");
    let measure = |name: &str, value: String, bound: String, bad: bool| {
        format!(
            "  {name}\t{value}\t{bound}\t{}",
            if bad { "OUTSIDE" } else { "ok" }
        )
    };
    let lines = [
        measure(
            "tile structure (worst tile SSIM)",
            format!("{:.3}", report.worst_ssim),
            format!(">= {}", bounds.min_tile_ssim),
            report.worst_ssim < bounds.min_tile_ssim,
        ),
        measure(
            "tile tone",
            format!("{:.2}", report.worst_tone),
            format!("<= {}", bounds.max_tile_tone),
            report.worst_tone > bounds.max_tile_tone,
        ),
        measure(
            "tile colour",
            format!("{:.2}", report.worst_colour),
            format!("<= {}", bounds.max_tile_colour),
            report.worst_colour > bounds.max_tile_colour,
        ),
        measure(
            "marks lost (count)",
            report.lost.to_string(),
            format!("<= {}", bounds.max_lost),
            report.lost > bounds.max_lost,
        ),
        measure(
            "marks added (count)",
            report.added.to_string(),
            format!("<= {}", bounds.max_lost),
            report.added > bounds.max_lost,
        ),
        measure(
            "marks thinned or thickened (worst share)",
            format!("{:.3}", report.worst_group_loss),
            format!("<= {}", bounds.max_group_loss),
            report.worst_group_loss > bounds.max_group_loss,
        ),
        measure(
            "mark colour",
            format!("{:.2}", report.worst_group_colour),
            format!("<= {}", bounds.max_group_colour),
            report.worst_group_colour > bounds.max_group_colour,
        ),
    ];
    for l in lines {
        let _ = writeln!(s, "{l}");
    }
    for (k, name) in guard::BOX_KIND_NAMES.iter().enumerate() {
        let _ = writeln!(
            s,
            "{}",
            measure(
                &format!("{name} (word box, largest group in squared word heights)"),
                format!("{:.4}", report.worst_box_cluster[k]),
                format!("<= {}", bounds.max_box_cluster[k]),
                report.worst_box_cluster[k] > bounds.max_box_cluster[k],
            )
        );
    }
    let _ = writeln!(
        s,
        "  colour measures with the scan's red and blue moved onto its green (by at most {} px) \
         and word boxes' colour as means over {} px squares: word box {:.4}, mark {:.2}; as \
         the scan has it, pixel by pixel: word box {:.4}, mark {:.2}",
        params.guard_fringe,
        2 * params.guard_fringe + 1,
        report.worst_box_cluster[guard::BOX_KINDS - 1],
        report.worst_group_colour,
        pixel_scale.worst_box_cluster[guard::BOX_KINDS - 1],
        pixel_scale.worst_group_colour,
    );
    let failing = report.failures(bounds);
    let _ = writeln!(
        s,
        "failing measures: {}",
        if failing.is_empty() {
            "none".to_owned()
        } else {
            failing.join(", ")
        }
    );
    let _ = writeln!(
        s,
        "guard items outside their bounds: {} ({} distinct areas)",
        items.len(),
        {
            let mut distinct: Vec<Rect> = Vec::new();
            for i in &items {
                if !distinct.contains(&i.area) {
                    distinct.push(i.area);
                }
            }
            distinct.len()
        }
    );
    let _ = writeln!(
        s,
        "guard run again on the composed page equals the encoder's: {}",
        if report == encoder_report {
            "yes"
        } else {
            "NO"
        }
    );
    let reading_bounds = &bounds.reading;
    let _ = writeln!(
        s,
        "reading check on {}: {}",
        drawing.name,
        counts(drawing.agreement(&expected), reading_bounds)
    );
    let _ = writeln!(
        s,
        "  words not read the same whose reading on the drawn page, turned upside down, is the \
         scan's but for a character at most (Vision read one of them as text turned 180 \
         degrees): {} ({} with digits)",
        misses.iter().filter(|m| m.upside).count(),
        misses.iter().filter(|m| m.upside && m.digit).count()
    );
    let _ = writeln!(
        s,
        "  bounds: digit words read differently <= {}; words missed <= {} or <= {} of the words",
        reading_bounds.max_digits_changed,
        reading_bounds.max_missed_free,
        reading_bounds.max_missed_share
    );
    let _ = writeln!(s, "baseline (Vision against itself; same matching rule):");
    for r in [&png, &jpeg90] {
        let _ = writeln!(
            s,
            "  Vision on {}: {}",
            r.name,
            counts(r.agreement(&expected), reading_bounds)
        );
    }
    if args.encode {
        // The single pass's pictures: the ones the page has without repair.
        let found: Vec<Rect> = layers.pictures.iter().map(picture_rect).collect();
        drop(layers);
        let stored = encode_as_a_run(args, &scan_bytes, &prepared.lines, &expected, &mut s)?;
        rendered_regions(args, &scan, &scan_bytes, &stored, &found, &mut s)?;
    }
    write(&args.out, "summary.txt", s.as_bytes())?;

    print!("{s}");
    println!("guard.tsv: {} rows", ranked.len());
    println!("reading.tsv: {} rows", misses.len());
    Ok(())
}

/// The kinds of pixel of `regions.tsv`.
const KINDS: [&str; 4] = [
    "background paper",
    "found picture paper",
    "repair picture paper",
    "ink outside pictures",
];

/// A picture region's rectangle in page pixels.
fn picture_rect(p: &pageimage::Picture) -> Rect {
    Rect {
        x0: p.x as usize,
        y0: p.y as usize,
        x1: (p.x + p.image.width) as usize,
        y1: (p.y + p.image.height) as usize,
    }
}

/// The page stored as a run stores it (layered, repair, fallbacks, the
/// reading check), described at the end of `s`.
fn encode_as_a_run(
    args: &Args,
    scan_bytes: &[u8],
    lines: &[Line],
    expected: &[verify::Expected],
    s: &mut String,
) -> Result<Stored, String> {
    let scans = [scan_bytes];
    let page_lines = [lines];
    let expected = [expected.to_vec()];
    let encoded = pageimage::encode_pages(&pageimage::Job {
        scans: &scans,
        received: &[],
        lines: &page_lines,
        expected: &expected,
        dpi: args.dpi,
        level: Level::Layered,
        edge: args.edge,
        workers: 1,
        stop: None,
        read: Some(&verify::read_by_vision),
    })
    .pop()
    .ok_or("the encoder gave no page")?;
    let _ = writeln!(s, "as a run stores it (edges {}):", args.edge);
    let form = match &encoded.stored {
        Stored::Original => "the scan as received".to_owned(),
        Stored::Recompressed(image) => format!("recompressed ({image:?})"),
        Stored::Layered(l) => {
            let images: Vec<&pageimage::Image> = std::iter::once(&l.background)
                .chain(l.pictures.iter().map(|p| &p.image))
                .collect();
            let count =
                |f: &dyn Fn(&pageimage::Image) -> bool| images.iter().filter(|i| f(i)).count();
            format!(
                "layered: {} picture regions, {} inks; continuous-tone images {} ({} JPEG 2000, {} \
                 JPEG; {} grey, {} colour)",
                l.pictures.len(),
                l.inks.len(),
                images.len(),
                count(&|i| i.codec == Codec::Jpx),
                count(&|i| i.codec == Codec::Jpeg),
                count(&|i| i.grey),
                count(&|i| !i.grey),
            )
        }
    };
    let _ = writeln!(s, "  stored: {form}; {} bytes", encoded.bytes);
    for f in &encoded.fallbacks {
        let _ = writeln!(s, "  fallback: {f}");
    }
    if let Some(why) = &encoded.inconclusive {
        let _ = writeln!(s, "  {why}");
    }
    if let Some(why) = &encoded.reads_better {
        let _ = writeln!(s, "  {why}");
    }
    if let Some(a) = encoded.agreement {
        let _ = writeln!(s, "  reading check of the stored page: {a}");
    }
    Ok(encoded.stored)
}

/// The paper's luminance: the most common level at or above the median.
fn paper_level(lum: &[u8]) -> u8 {
    let mut hist = [0_usize; 256];
    for &v in lum {
        hist[usize::from(v)] += 1;
    }
    let (mut seen, mut median) = (0, 255);
    for (v, &n) in hist.iter().enumerate() {
        seen += n;
        if seen > lum.len() / 2 {
            median = v;
            break;
        }
    }
    let best = (median..256).max_by_key(|&v| hist[v]).unwrap_or(median);
    u8::try_from(best).unwrap_or(u8::MAX)
}

/// `stored` written into a one-page PDF (no text layer) and drawn back by
/// `CoreGraphics`; `scan.png`, `composed.png`, `rendered.png` and
/// `regions.tsv` written, the table also at the end of `summary`.
#[allow(clippy::too_many_lines)] // one table, region by region
fn rendered_regions(
    args: &Args,
    scan: &PagePixels,
    scan_bytes: &[u8],
    stored: &Stored,
    found: &[Rect],
    summary: &mut String,
) -> Result<(), String> {
    let (w, h) = (scan.width, scan.height);
    let mut writer = PdfWriter::new(Vec::new())
        .map_err(|e| e.to_string())?
        .with_compressed_content(*stored != Stored::Original);
    match stored {
        Stored::Original => writer.add_page(&Page {
            jpeg: scan_bytes,
            dpi: args.dpi,
            lines: &[],
        }),
        Stored::Recompressed(image) => writer.add_picture_page(image, args.dpi, &[]),
        Stored::Layered(l) => writer.add_layered_page(l, args.dpi, &[]),
    }
    .map_err(|e| format!("pdf: {e}"))?;
    let pdf = writer.finish().map_err(|e| format!("pdf: {e}"))?;
    let started = Instant::now();
    let rendered =
        objc2::rc::autoreleasepool(|_| scand::imageio::render_pdf_page(&pdf, 0, args.dpi / 72.0))
            .map_err(|e| format!("rendering the PDF: {e}"))?;
    let render_seconds = started.elapsed().as_secs_f64();
    drop(pdf);
    if (rendered.width() as usize, rendered.height() as usize) != (w, h) {
        return Err(format!(
            "the rendered page is {} x {}, the scan {w} x {h}",
            rendered.width(),
            rendered.height()
        ));
    }
    let rendered = rendered.into_pixels();
    let composed = pageimage::render(stored, scan)?;

    // Each pixel's region: 0 background, 1 a picture the single pass
    // found, 2 a picture made or grown by repair.
    let mut region = vec![0_u8; w * h];
    if let Stored::Layered(l) = stored {
        for r in l.pictures.iter().map(picture_rect) {
            let kind = if found.contains(&r) { 1 } else { 2 };
            for y in r.y0..r.y1.min(h) {
                region[y * w + r.x0..y * w + r.x1.min(w)].fill(kind);
            }
        }
    }
    let lum = pageimage::raster::luminance(&scan.rgbx);
    let paper = paper_level(&lum);
    let darker: Vec<u8> = lum
        .iter()
        .map(|&v| u8::from(u16::from(v) + 12 < u16::from(paper)))
        .collect();
    let near = pageimage::raster::dilate(&darker, w, h, 4);
    drop(darker);
    let ink_level = paper / 2;
    // One pass: each pixel's kind (the paper of a region, 0 to 2, or ink
    // outside the pictures, 3), and the sums of the three images over each.
    let mut sums = [[[0.0_f64; 3]; 3]; 4];
    let mut counts = [0_usize; 4];
    for i in 0..w * h {
        let kind = if near[i] == 0 {
            usize::from(region[i])
        } else if lum[i] < ink_level && region[i] == 0 {
            3
        } else {
            continue;
        };
        counts[kind] += 1;
        for (k, image) in [&scan.rgbx, &composed, &rendered].into_iter().enumerate() {
            for c in 0..3 {
                sums[kind][k][c] += f64::from(image[4 * i + c]);
            }
        }
    }
    drop((near, region, lum));
    let mut tsv = String::from(
        "region\tpixels\tscan_r\tscan_g\tscan_b\tcomposed_r\tcomposed_g\tcomposed_b\trendered_r\t\
         rendered_g\trendered_b\trendered_minus_scan_r\trendered_minus_scan_g\t\
         rendered_minus_scan_b\n",
    );
    let _ = writeln!(
        summary,
        "mean paper colour by region (paper level {paper}; scan, composed, rendered by CoreGraphics \
         in {render_seconds:.2} s; rendered less scan):"
    );
    for ((name, sum), n) in KINDS.iter().zip(&sums).zip(counts) {
        let m = sum.map(|v| v.map(|x| x / n.max(1) as f64));
        let diff = [0, 1, 2].map(|c| m[2][c] - m[0][c]);
        let _ = writeln!(
            tsv,
            "{name}\t{n}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:+.1}\t{:+.1}\t{:+.1}",
            m[0][0],
            m[0][1],
            m[0][2],
            m[1][0],
            m[1][1],
            m[1][2],
            m[2][0],
            m[2][1],
            m[2][2],
            diff[0],
            diff[1],
            diff[2]
        );
        let _ = writeln!(
            summary,
            "  {name} ({n} px): scan {:.1} {:.1} {:.1}; composed {:.1} {:.1} {:.1}; rendered {:.1} \
             {:.1} {:.1}; rendered less scan {:+.1} {:+.1} {:+.1}",
            m[0][0],
            m[0][1],
            m[0][2],
            m[1][0],
            m[1][1],
            m[1][2],
            m[2][0],
            m[2][1],
            m[2][2],
            diff[0],
            diff[1],
            diff[2]
        );
    }
    write(&args.out, "regions.tsv", tsv.as_bytes())?;
    write(&args.out, "scan.png", &png_of(scan.rgbx.clone(), w, h)?)?;
    write(&args.out, "composed.png", &png_of(composed, w, h)?)?;
    write(&args.out, "rendered.png", &png_of(rendered, w, h)?)?;
    Ok(())
}
