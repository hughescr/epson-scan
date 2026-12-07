//! `corpus gallery`: one self-contained HTML page under `gallery/` in the survey folder, with JPEG
//! thumbnails written beside it (`gallery/img/`), for reviewing the proposed sample by eye. No
//! external resources; it works from `file://`. The page's script and style are
//! `src/gallery/app.js` and `src/gallery/style.css`, built into the program.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use serde::Serialize;

use crate::cg::Pdf;
use crate::sample::{DocInfo, SampleFile};

const APP_JS: &str = include_str!("gallery/app.js");
const STYLE_CSS: &str = include_str!("gallery/style.css");

/// Thumbnail width of a proposed page, pixels.
pub const THUMB_W: u32 = 500;
/// Thumbnail width in the strip of other pages and the candidate lists.
pub const SMALL_W: u32 = 220;
/// Click-to-zoom width.
pub const ZOOM_W: u32 = 1400;

/// The images one page needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Size {
    Thumb,
    Small,
    Zoom,
}

impl Size {
    fn suffix(self) -> &'static str {
        match self {
            Size::Thumb => "t",
            Size::Small => "s",
            Size::Zoom => "z",
        }
    }

    fn width(self) -> u32 {
        match self {
            Size::Thumb => THUMB_W,
            Size::Small => SMALL_W,
            Size::Zoom => ZOOM_W,
        }
    }

    fn quality(self) -> f64 {
        match self {
            Size::Zoom => 0.72,
            _ => 0.8,
        }
    }
}

pub fn image_name(id: &str, n: u32, size: Size) -> String {
    format!("{id}-p{n}-{}.jpg", size.suffix())
}

/// A document as the page's script sees it.
#[derive(Serialize)]
struct GDoc<'a> {
    id: &'a str,
    sha256: &'a str,
    path: String,
    name: String,
    folder: String,
    folder_group: &'a str,
    year: &'a str,
    pages: u32,
    scan_pages: u32,
    sampling: &'a str,
    kind: &'a str,
    score: f64,
    second: &'a str,
    second_score: f64,
    low: bool,
    stratum: &'a str,
    capture: &'a str,
    dpi: &'a str,
    colour: &'a str,
    family: &'a str,
    proposed: bool,
    picks: &'a [crate::sample::Pick],
    /// Other triaged pages: number and roles.
    strip: Vec<(u32, Vec<String>)>,
}

#[derive(Serialize)]
struct GData<'a> {
    key: String,
    seed: u64,
    kinds: &'a [String],
    docs: Vec<GDoc<'a>>,
    candidates: &'a std::collections::BTreeMap<String, Vec<String>>,
}

fn gdoc(d: &DocInfo) -> GDoc<'_> {
    let picked: Vec<u32> = d.picks.iter().map(|p| p.n).collect();
    GDoc {
        id: &d.id,
        sha256: &d.sha256,
        path: d.path.to_string_lossy().into_owned(),
        name: d.path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        folder: d.path.parent().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        folder_group: &d.folder_group,
        year: &d.year,
        pages: d.pages,
        scan_pages: d.scan_pages,
        sampling: &d.sampling,
        kind: &d.kind.kind,
        score: d.kind.score,
        second: &d.kind.second,
        second_score: d.kind.second_score,
        low: d.kind.low_confidence,
        stratum: &d.stratum,
        capture: &d.capture,
        dpi: &d.dpi_band,
        colour: &d.colour,
        family: &d.family,
        proposed: d.proposed,
        picks: &d.picks,
        strip: d.page_roles.iter().filter(|p| !picked.contains(&p.n)).map(|p| (p.n, p.roles.clone())).collect(),
    }
}

/// The documents the gallery shows: proposed ones, then the listed candidates.
pub fn shown(s: &SampleFile) -> Vec<&DocInfo> {
    let mut v: Vec<&DocInfo> = s.docs.iter().filter(|d| d.proposed).collect();
    for ids in s.candidates.values() {
        for id in ids {
            if let Some(d) = s.docs.iter().find(|d| &d.id == id && !d.proposed) {
                v.push(d);
            }
        }
    }
    v
}

/// The images each shown document needs: (page, size).
pub fn wanted(d: &DocInfo) -> Vec<(u32, Size)> {
    let mut v = Vec::new();
    for p in &d.picks {
        v.push((p.n, if d.proposed { Size::Thumb } else { Size::Small }));
        v.push((p.n, Size::Zoom));
    }
    if d.proposed {
        for p in &d.page_roles {
            if !d.picks.iter().any(|q| q.n == p.n) {
                v.push((p.n, Size::Small));
                v.push((p.n, Size::Zoom));
            }
        }
    }
    v
}

/// Escape JSON for an inline `<script>` block.
fn script_json(v: &impl Serialize) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| "{}".into()).replace("</", "<\\/").replace("<!--", "<\\!--")
}

/// The page itself.
pub fn html(s: &SampleFile) -> String {
    let docs: Vec<GDoc> = shown(s).into_iter().map(gdoc).collect();
    let key = {
        let ids: String = docs.iter().map(|d| d.id).collect();
        crate::run::sha256_hex(format!("{}:{ids}", s.seed).as_bytes()).get(..12).unwrap_or("").to_string()
    };
    let data = GData { key, seed: s.seed, kinds: &s.kinds, docs, candidates: &s.candidates };
    let mut h = String::new();
    let _ = write!(
        h,
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <title>OCR corpus sample review</title>\n<style>\n{STYLE_CSS}\n</style></head>\n<body>\n\
         <header id=\"bar\"></header>\n<main id=\"main\"></main>\n<section id=\"short\"></section>\n\
         <div id=\"zoom\" hidden><img alt=\"\"><p></p></div>\n\
         <script type=\"application/json\" id=\"data\">{}</script>\n<script>\n{APP_JS}\n</script>\n</body></html>\n",
        script_json(&data)
    );
    h
}

/// Render the images a set of documents needs into `img_dir`, skipping those already there.
/// Returns (written, failed) counts.
pub fn render_images(docs: &[&DocInfo], img_dir: &Path, threads: usize) -> (usize, usize) {
    let _ = fs::create_dir_all(img_dir);
    let queue: Mutex<VecDeque<&DocInfo>> = Mutex::new(docs.iter().copied().collect());
    let written = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    thread::scope(|sc| {
        for _ in 0..threads.clamp(1, 6) {
            sc.spawn(|| {
                loop {
                    let next = queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).pop_front();
                    let Some(d) = next else { break };
                    let todo: Vec<(u32, Size, PathBuf)> = wanted(d)
                        .into_iter()
                        .map(|(n, s)| (n, s, img_dir.join(image_name(&d.id, n, s))))
                        .filter(|(_, _, p)| !p.exists())
                        .collect();
                    if todo.is_empty() {
                        continue;
                    }
                    let Some(pdf) = Pdf::open(&d.path) else {
                        failed.fetch_add(todo.len(), Ordering::Relaxed);
                        continue;
                    };
                    for (n, size, path) in todo {
                        let ok = pdf
                            .geom(n as usize)
                            .and_then(|g| pdf.render(n as usize, f64::from(size.width()) / g.w_pt, false))
                            .and_then(|mut r| r.jpeg(size.quality()))
                            .is_some_and(|bytes| fs::write(&path, bytes).is_ok());
                        if ok {
                            written.fetch_add(1, Ordering::Relaxed);
                        } else {
                            failed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });
    (written.into_inner(), failed.into_inner())
}

/// Write the gallery for `s` into `out` (`index.html` and `img/`). Returns a summary line.
pub fn write_gallery(s: &SampleFile, out: &Path, threads: usize) -> Result<String, String> {
    fs::create_dir_all(out.join("img")).map_err(|e| format!("creating the gallery folder: {e}"))?;
    let docs = shown(s);
    let (written, failed) = render_images(&docs, &out.join("img"), threads);
    fs::write(out.join("index.html"), html(s)).map_err(|e| format!("writing the gallery: {e}"))?;
    let proposed = docs.iter().filter(|d| d.proposed).count();
    Ok(format!(
        "gallery: {} documents ({proposed} proposed, {} candidates), {written} images written, {failed} failed",
        docs.len(),
        docs.len() - proposed
    ))
}

/// Total bytes of the files below `dir`.
pub fn dir_size(dir: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(dir) else { return 0 };
    rd.flatten()
        .map(|e| {
            let p = e.path();
            if p.is_dir() { dir_size(&p) } else { e.metadata().map_or(0, |m| m.len()) }
        })
        .sum()
}

pub fn run_cli(dir: &Path, threads: usize) -> Result<(), String> {
    let bytes = fs::read(dir.join("sample.json")).map_err(|e| format!("reading sample.json (run corpus sample first): {e}"))?;
    let s: SampleFile = serde_json::from_slice(&bytes).map_err(|e| format!("sample.json: {e}"))?;
    let out = dir.join("gallery");
    let line = write_gallery(&s, &out, threads)?;
    println!("{line}");
    println!("gallery size: {:.1} MiB", dir_size(&out) as f64 / (1024.0 * 1024.0));
    Ok(())
}
