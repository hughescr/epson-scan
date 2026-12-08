//! Apple Vision's lines and words with their boxes, kept per page for the
//! orientation step and for locating reference tokens on the page.
//!
//! `private/corpus/panel/vision/<page_id>.json` holds the page as scanned and
//! `<page_id>.upright.json` the page turned upright (pages detected as turned
//! only). Files are owner-only; they hold page text, so nothing here is
//! printed.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use scand::layout;
use scand::vision::{self, Line, Point, Rect, Word};

use crate::reading::{Reading, Tok, nfc};

fn rect_json(r: &Rect) -> Value {
    json!([r.x, r.y, r.width, r.height])
}

fn rect_of(v: &Value) -> Option<Rect> {
    let a = v.as_array()?;
    let n = |i: usize| a.get(i).and_then(Value::as_f64);
    Some(Rect { x: n(0)?, y: n(1)?, width: n(2)?, height: n(3)? })
}

/// A page as JSON, with the SHA-256 of the image it was read from.
pub fn to_json_bound(p: &vision::Page, image_sha256: &str) -> Value {
    let mut v = to_json(p);
    v["image_sha256"] = json!(image_sha256);
    v
}

/// A page as JSON.
pub fn to_json(p: &vision::Page) -> Value {
    let lines: Vec<Value> = p
        .lines
        .iter()
        .map(|l| {
            json!({
                "text": l.text,
                "bounds": rect_json(&l.bounds),
                "corners": l.corners.iter().map(|c| json!([c.x, c.y])).collect::<Vec<_>>(),
                "words": l.words.iter().map(|w| json!({"text": w.text, "bounds": rect_json(&w.bounds)})).collect::<Vec<_>>(),
            })
        })
        .collect();
    json!({"width": p.width, "height": p.height, "lines": lines})
}

/// A page from [`to_json`]'s form.
pub fn from_json(v: &Value) -> Option<vision::Page> {
    let mut lines = Vec::new();
    for l in v.get("lines")?.as_array()? {
        let text = l.get("text")?.as_str()?.to_owned();
        let bounds = rect_of(l.get("bounds")?)?;
        let cs = l.get("corners")?.as_array()?;
        let pt = |i: usize| -> Option<Point> {
            let c = cs.get(i)?.as_array()?;
            Some(Point { x: c.first()?.as_f64()?, y: c.get(1)?.as_f64()? })
        };
        let corners = [pt(0)?, pt(1)?, pt(2)?, pt(3)?];
        let mut words = Vec::new();
        for w in l.get("words")?.as_array()? {
            let wb = rect_of(w.get("bounds")?)?;
            words.push(Word { text: w.get("text")?.as_str()?.to_owned(), bounds: wb, corners });
        }
        lines.push(Line { candidates: vec![text.clone()], text, bounds, corners, words });
    }
    Some(vision::Page {
        width: u32::try_from(v.get("width")?.as_u64()?).ok()?,
        height: u32::try_from(v.get("height")?.as_u64()?).ok()?,
        lines,
    })
}

/// Where a page's geometry is kept.
pub fn path(root: &Path, page: &str, upright: bool) -> PathBuf {
    root.join("vision").join(if upright { format!("{page}.upright.json") } else { format!("{page}.json") })
}

pub fn load(root: &Path, page: &str, upright: bool) -> Option<vision::Page> {
    let text = std::fs::read_to_string(path(root, page, upright)).ok()?;
    from_json(&serde_json::from_str(&text).ok()?)
}

/// The geometry of a page if it was read from `image` (whose SHA-256 is
/// `image_sha256`): its recorded fingerprint matches, or, for a file written
/// before fingerprints were kept, it is not older than the image file.
pub fn load_bound(root: &Path, page: &str, upright: bool, image: &Path, image_sha256: &str) -> Option<vision::Page> {
    let p = path(root, page, upright);
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&p).ok()?).ok()?;
    let bound = if let Some(h) = v.get("image_sha256").and_then(Value::as_str) {
        h == image_sha256
    } else {
        let mtime = |q: &Path| std::fs::metadata(q).and_then(|m| m.modified()).ok();
        matches!((mtime(&p), mtime(image)), (Some(g), Some(i)) if g >= i)
    };
    if bound { from_json(&v) } else { None }
}

/// Vision's words in its reading order (scand's layout step, as the `vision`
/// reader writes them), each with its own box and its line's box.
#[derive(Debug, Clone, Default)]
pub struct Boxed {
    pub reading: Reading,
    pub word: Vec<Rect>,
    pub line: Vec<Rect>,
}

impl Boxed {
    /// Each reading line's box (x, y, width, height).
    pub fn line_boxes(&self) -> Vec<crate::consensus::LineBox> {
        self.reading
            .lines
            .iter()
            .map(|l| {
                let r = &self.line[l.start];
                [r.x, r.y, r.width, r.height]
            })
            .collect()
    }
}

pub fn boxed(page: &vision::Page) -> Boxed {
    let lay = layout::group_page(page, &layout::Options::default());
    let mut out = Boxed::default();
    for b in &lay.blocks {
        for l in b.lines.iter().filter_map(|&i| page.lines.get(i)) {
            let start = out.reading.toks.len();
            if l.words.is_empty() {
                for w in l.text.split_whitespace() {
                    out.reading.toks.push(Tok { text: nfc(w), hw: false, unreadable: false });
                    out.word.push(l.bounds);
                    out.line.push(l.bounds);
                }
            } else {
                for w in &l.words {
                    out.reading.toks.push(Tok { text: nfc(&w.text), hw: false, unreadable: false });
                    out.word.push(w.bounds);
                    out.line.push(l.bounds);
                }
            }
            if out.reading.toks.len() > start {
                out.reading.lines.push(start..out.reading.toks.len());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(text: &str, y: f64) -> Line {
        let bounds = Rect { x: 10.0, y, width: 200.0, height: 20.0 };
        let corners =
            [Point { x: 10.0, y }, Point { x: 210.0, y }, Point { x: 210.0, y: y + 20.0 }, Point { x: 10.0, y: y + 20.0 }];
        let words = text
            .split_whitespace()
            .enumerate()
            .map(|(i, w)| Word {
                text: w.into(),
                bounds: Rect { x: 10.0 + 60.0 * i as f64, y, width: 50.0, height: 20.0 },
                corners,
            })
            .collect();
        Line { text: text.into(), candidates: vec![text.into()], bounds, corners, words }
    }

    #[test]
    fn json_round_trip_and_boxed_tokens() {
        let page = vision::Page { width: 300, height: 400, lines: vec![line("Hello there", 10.0), line("Total 5", 50.0)] };
        let back = from_json(&to_json(&page)).unwrap();
        assert_eq!(back.lines.len(), 2);
        assert_eq!(back.lines[1].words[1].text, "5");
        assert_eq!(back.lines[0].corners, page.lines[0].corners);
        let b = boxed(&back);
        assert_eq!(b.reading.texts(), ["Hello", "there", "Total", "5"]);
        assert_eq!(b.word[3].x, 70.0);
        assert_eq!(b.line[3].y, 50.0);
    }

    #[test]
    fn geometry_is_bound_to_its_image() {
        let root = crate::testutil::temp_root("geo-bound");
        let page = vision::Page { width: 300, height: 400, lines: vec![line("Hello there", 10.0)] };
        let image = root.join("img.png");
        crate::store::write_private(&image, b"image bytes").unwrap();
        crate::store::write_private(&path(&root, "p", false), to_json_bound(&page, "aa").to_string().as_bytes()).unwrap();
        assert!(load_bound(&root, "p", false, &image, "aa").is_some());
        assert!(load_bound(&root, "p", false, &image, "bb").is_none());
        let _ = std::fs::remove_dir_all(&root);
    }
}
