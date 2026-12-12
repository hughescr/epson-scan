//! Draws a [`PageSpec`] with ImageMagick: one batched call measures every text item's ink box, one call draws
//! the page. Writes `<id>.png`, `<id>.txt`, `<id>.boxes.tsv` (the files `synth` loads) and `<id>.meta.json`.

use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::json;

use super::canvas::{Align, H, Item, PX_PER_PT, PageSpec, W};
use crate::page::Rect;

const PAPER: &str = "#fbfaf5";

fn geometry(it: &Item, y: i32) -> (&'static str, String) {
    match it.align {
        Align::L => ("NorthWest", format!("{:+}{:+}", it.x, y)),
        Align::R => ("NorthEast", format!("{:+}{:+}", W - it.x, y)),
        Align::C => ("North", format!("{:+}{:+}", it.x - W / 2, y)),
    }
}

fn text_ops(it: &Item, y: i32) -> Vec<OsString> {
    let (g, geo) = geometry(it, y);
    let mut v: Vec<OsString> = Vec::new();
    for a in [
        "-fill",
        &it.st.color(),
        "-font",
        &it.st.f.path(),
        "-pointsize",
        &format!("{}", it.st.pt),
        "-gravity",
        g,
        "-annotate",
        &geo,
        &it.text.replace('%', "%%"),
    ] {
        v.push(a.into());
    }
    v
}

/// Ink box of every item, page pixels.
fn measure(spec: &PageSpec) -> Result<Vec<Rect>, String> {
    let mut args: Vec<OsString> = vec!["-limit".into(), "thread".into(), "1".into(), "-density".into(), "300".into()];
    for it in &spec.items {
        let h = (it.st.pt * PX_PER_PT * 1.8) as i32 + 24;
        for a in ["-size", &format!("{W}x{h}"), "xc:white", "-stroke", "none"] {
            args.push(a.into());
        }
        args.extend(text_ops(it, 0));
        for a in ["-format", "%@\\n", "-write", "info:-", "+delete"] {
            args.push(a.into());
        }
    }
    args.push("null:".into());
    let out = Command::new("magick").args(&args).output().map_err(|e| format!("magick: {e}"))?;
    if !out.status.success() {
        return Err(format!("magick measure failed: {}", String::from_utf8_lossy(&out.stderr)));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let boxes: Vec<Rect> = text
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| parse_box(l).ok_or_else(|| format!("bad ink box `{l}`")))
        .collect::<Result<_, _>>()?;
    if boxes.len() != spec.items.len() {
        return Err(format!("{}: measured {} boxes for {} items", spec.id, boxes.len(), spec.items.len()));
    }
    Ok(boxes
        .iter()
        .zip(&spec.items)
        .map(|(b, it)| Rect { x0: b.x0, y0: b.y0 + i64::from(it.y), x1: b.x1, y1: b.y1 + i64::from(it.y) })
        .collect())
}

/// `WxH+X+Y` (offsets may be negative) to a rectangle.
fn parse_box(s: &str) -> Option<Rect> {
    let (wh, _) = s.split_once(['+', '-'])?;
    let off = &s[wh.len()..];
    let (w, h) = wh.split_once('x')?;
    let (w, h): (i64, i64) = (w.parse().ok()?, h.parse().ok()?);
    // offsets: two signed numbers
    let mut nums = Vec::new();
    let mut cur = String::new();
    for ch in off.chars() {
        if (ch == '+' || ch == '-') && !cur.is_empty() {
            nums.push(cur.parse::<i64>().ok()?);
            cur.clear();
        }
        cur.push(ch);
    }
    nums.push(cur.parse::<i64>().ok()?);
    if nums.len() != 2 {
        return None;
    }
    Some(Rect { x0: nums[0], y0: nums[1], x1: nums[0] + w, y1: nums[1] + h })
}

pub fn render(spec: &PageSpec, out: &Path) -> Result<(), String> {
    fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let boxes = measure(spec)?;
    for (b, it) in boxes.iter().zip(&spec.items) {
        if b.x0 < 10 || b.x1 > i64::from(W) - 10 || b.y1 > i64::from(H) - 10 {
            return Err(format!("{}: text leaves the page: {:?} at {:?}", spec.id, it.text, b));
        }
    }
    let mut args: Vec<OsString> = vec!["-limit".into(), "thread".into(), "1".into()];
    for a in ["-size", &format!("{W}x{H}"), &format!("xc:{PAPER}"), "-density", "300", "-stroke", "none"] {
        args.push(a.into());
    }
    for s in &spec.shapes {
        args.push("-fill".into());
        args.push(format!("#{:02x}{:02x}{:02x}", s.rgb[0], s.rgb[1], s.rgb[2]).into());
        args.push("-draw".into());
        args.push(format!("rectangle {},{} {},{}", s.x0, s.y0, s.x1, s.y1).into());
    }
    for it in &spec.items {
        args.extend(text_ops(it, it.y));
    }
    for a in [
        "-units",
        "PixelsPerInch",
        "-density",
        "300",
        "-define",
        "png:compression-level=6",
        "-define",
        "png:exclude-chunk=date,time",
    ] {
        args.push(a.into());
    }
    args.push(format!("PNG24:{}", out.join(format!("{}.png", spec.id)).display()).into());
    let st = Command::new("magick").args(&args).output().map_err(|e| format!("magick: {e}"))?;
    if !st.status.success() {
        return Err(format!("{}: magick failed: {}", spec.id, String::from_utf8_lossy(&st.stderr)));
    }
    let truth = spec.truth();
    let mut tsv = String::new();
    for (i, row) in spec.rows.iter().enumerate() {
        let b = row.iter().map(|&k| boxes[k]).reduce(|a, b| a.union(&b)).ok_or("empty row")?;
        tsv.push_str(&format!("{i}\t{}\t{}\t{}\t{}\n", b.x0, b.y0, b.x1, b.y1));
    }
    let w = |ext: &str, s: String| {
        fs::write(out.join(format!("{}.{ext}", spec.id)), s).map_err(|e| format!("{}.{ext}: {e}", spec.id))
    };
    w("txt", truth.join("\n") + "\n")?;
    w("boxes.tsv", tsv)?;
    let meta = json!({
        "id": spec.id, "family": "realistic", "document": spec.doc, "type": spec.doc_type,
        "twin_of": spec.trap.as_ref().map(|_| super::base_of(&spec.id)),
        "page": spec.page, "pages": spec.pages, "truth_lines": truth.len(),
        "trap": spec.trap.as_ref().map(crate::trap::Trap::to_json),
    });
    w("meta.json", serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())? + "\n")?;
    Ok(())
}

/// Render pages in parallel (`jobs` threads; each ImageMagick call is single-threaded).
pub fn render_all(pages: &[PageSpec], out: &Path, jobs: usize) -> Result<(), String> {
    use rayon::prelude::*;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(jobs.max(1)).build().map_err(|e| e.to_string())?;
    let results: Vec<Result<(), String>> = pool.install(|| pages.par_iter().map(|p| render(p, out)).collect());
    results.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ink_box_parsing() {
        let r = parse_box("73x24+102+10").unwrap();
        assert_eq!((r.x0, r.y0, r.x1, r.y1), (102, 10, 175, 34));
        let r = parse_box("10x10-3+4").unwrap();
        assert_eq!((r.x0, r.y0), (-3, 4));
        assert!(parse_box("nonsense").is_none());
    }
}
