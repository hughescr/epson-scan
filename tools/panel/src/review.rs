//! `panel review`: one self-contained local HTML page listing only the
//! tokens that need a human, and `panel apply-rulings`, which merges the
//! exported `rulings.json` into the reference.
//!
//! # Items and order
//!
//! Every count and disputed token, up to `--max-items`, in priority order:
//! count differences in digit tokens, disputed digit tokens, count
//! differences in words, disputed words, disputed punctuation, count
//! differences in punctuation; digit tokens by consequence (amounts, dates,
//! identifiers, other), words with digits before capitalised words before
//! others. Then a sample of `--singles` single tokens (chosen by a hash of page
//! and token, so the sample is stable). The chosen items are grouped by page
//! (pages ordered by their most urgent item; items in reading order), so the
//! context of one carries to the next. Items past the budget are not shown
//! and the first screen says how many.
//!
//! # A crop per item
//!
//! The token is located by Apple Vision's word boxes aligned to the
//! reference ([`crate::reference::locate`]). The crop is the token's line
//! with a line's height above and below, at most [`CROP_MAX_W`] px wide
//! around the token, a box drawn over the token. With no box, the crop spans
//! the lines of the nearest located tokens before and after it ("located
//! from neighbouring words"), or failing that the whole page, and the page
//! says so. Crops are greyscale JPEGs inside the page; identical crops are
//! stored once.
//!
//! # The page
//!
//! No network and no external resource (a Content-Security-Policy forbids
//! them); owner-only file in an owner-only folder. Keys 1–9 choose a reading,
//! 0 "none of these" (type the text), u unreadable, s skip; arrows or j/k move,
//! n jumps to the next item without a ruling. Progress is kept in the
//! browser's `localStorage`; Export writes `rulings.json`, Import reads one.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use scand::imageio::{DecodedImage, PixelRect};
use serde_json::{Value, json};

use crate::consensus::text_of;
use crate::manifest::Page;
use crate::reference::{load_summary, load_tokens, par_map};
use crate::store::write_private;
use crate::upright;

const TEMPLATE: &str = include_str!("review.html");

/// The widest crop, in page pixels.
pub const CROP_MAX_W: f64 = 1400.0;
/// Seconds an item is assumed to take, for the workload estimate.
pub const SECONDS_PER_ITEM: u32 = 6;

/// Settings of `panel review`.
#[derive(Debug, Clone)]
pub struct ReviewOptions {
    pub max_items: usize,
    pub singles: usize,
}

impl Default for ReviewOptions {
    fn default() -> Self {
        Self { max_items: 1500, singles: 150 }
    }
}

/// A candidate's stable key in a rulings file.
fn cand_key(c: &Value) -> String {
    match c.get("val").and_then(Value::as_str) {
        Some("nothing") => "nothing".into(),
        Some("unreadable") => "unreadable".into(),
        _ => format!("t:{}", c.get("text").and_then(Value::as_str).unwrap_or("")),
    }
}

fn token_display(v: &Value) -> Option<String> {
    v.get("text")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| v.get("cands")?.as_array()?.iter().find_map(|c| c.get("text").and_then(Value::as_str)).map(str::to_owned))
}

fn is_amount(t: &str) -> bool {
    let b = t.trim_end_matches(['.', ',', ')', ';', ':']).as_bytes();
    t.contains('$') || (b.len() >= 3 && b[b.len() - 3] == b'.' && b[b.len() - 2..].iter().all(u8::is_ascii_digit))
}

fn is_date(t: &str) -> bool {
    let parts: Vec<&str> = t.trim_matches(|c: char| !c.is_ascii_digit()).split(['/', '-', '.']).collect();
    parts.len() >= 2
        && parts.len() <= 3
        && parts.iter().all(|p| !p.is_empty() && p.len() <= 4 && p.bytes().all(|b| b.is_ascii_digit()))
        && (t.contains('/') || t.contains('-'))
}

/// `(bucket, rank)`: lower is more urgent.
pub fn priority(class: &str, kind: &str, text: &str) -> (u8, u8) {
    let digits = text.chars().filter(char::is_ascii_digit).count();
    let bucket = match (class, kind) {
        ("count", "digits") => 0,
        ("disputed", "digits") => 1,
        ("count", "word") => 2,
        ("disputed", "word") => 3,
        ("disputed", _) => 4,
        ("count", _) => 5,
        _ => 6,
    };
    let rank = if kind == "digits" {
        if is_amount(text) {
            0
        } else if is_date(text) {
            1
        } else if digits >= 4 {
            2
        } else {
            3
        }
    } else if digits > 0 {
        0
    } else if text.chars().next().is_some_and(char::is_uppercase) {
        1
    } else {
        2
    };
    (bucket, rank)
}

/// The item's reason in words, from [`priority`].
pub fn why(class: &str, kind: &str, text: &str) -> String {
    let (b, r) = priority(class, kind, text);
    let what = match b {
        0 | 2 | 5 => "count difference",
        6 => "single reader",
        _ => "readers disagree",
    };
    let detail = match (kind, r) {
        ("digits", 0) => "amount",
        ("digits", 1) => "date",
        ("digits", 2) => "identifier",
        ("digits", _) => "number",
        ("word", 0) => "word with digits",
        ("word", 1) => "capitalised word",
        ("word", _) => "word",
        _ => "punctuation",
    };
    format!("{what}; {detail}")
}

fn fnv(h: &mut u64, s: &str) {
    for b in s.bytes().chain([0xff]) {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0100_0000_01b3);
    }
}

#[derive(Debug, Clone)]
struct Pick {
    page: String,
    col: usize,
    prio: (u8, u8),
}

/// The context of token `col`: its reference line, split around it.
fn context(tokens: &[Value], col: usize) -> (String, String, String) {
    let starts = |t: &Value| t.get("line_start").and_then(Value::as_bool).unwrap_or(false);
    let mut a = col;
    while a > 0 && !starts(&tokens[a]) {
        a -= 1;
    }
    let mut b = col + 1;
    while b < tokens.len() && !starts(&tokens[b]) {
        b += 1;
    }
    let side = |r: std::ops::Range<usize>| {
        let s = text_of(r.map(|i| {
            let t = &tokens[i];
            let in_text = t.get("in_text").and_then(Value::as_bool).unwrap_or(false);
            (false, in_text.then(|| t.get("text").and_then(Value::as_str).unwrap_or("")))
        }));
        s.trim_end().to_owned()
    };
    let before = side(a..col);
    let after = side(col + 1..b);
    (
        if before.is_empty() { String::new() } else { format!("{before} ") },
        token_display(&tokens[col]).unwrap_or_default(),
        if after.is_empty() { String::new() } else { format!(" {after}") },
    )
}

fn rect_of(v: &Value) -> Option<[f64; 4]> {
    let a = v.as_array()?;
    Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?, a.get(3)?.as_f64()?])
}

/// The crop rectangle for token `col` (page pixels), the token's box in it,
/// and a note when it is not exact.
fn crop_for(tokens: &[Value], col: usize, w: u32, h: u32) -> (PixelRect, Option<[f64; 4]>, Option<&'static str>) {
    let (wf, hf) = (f64::from(w), f64::from(h));
    let clip = |x0: f64, y0: f64, x1: f64, y1: f64| {
        let x0 = x0.clamp(0.0, wf - 1.0).floor();
        let y0 = y0.clamp(0.0, hf - 1.0).floor();
        let x1 = x1.clamp(x0 + 1.0, wf).ceil();
        let y1 = y1.clamp(y0 + 1.0, hf).ceil();
        PixelRect { x: x0 as u32, y: y0 as u32, width: (x1 - x0) as u32, height: (y1 - y0) as u32 }
    };
    let band = |line: [f64; 4], centre: f64| {
        let lh = line[3].max(12.0);
        let (mut x0, mut x1) = (line[0] - lh, line[0] + line[2] + lh);
        if x1 - x0 > CROP_MAX_W {
            x0 = (centre - CROP_MAX_W / 2.0).max(0.0);
            x1 = x0 + CROP_MAX_W;
        }
        clip(x0, line[1] - lh * 1.2, x1, line[1] + line[3] + lh * 1.2)
    };
    let t = &tokens[col];
    if let (Some(word), Some(line)) = (t.get("box").and_then(rect_of), t.get("line_box").and_then(rect_of)) {
        let r = band(line, word[0] + word[2] / 2.0);
        let mark = [word[0] - f64::from(r.x), word[1] - f64::from(r.y), word[2], word[3]];
        return (r, Some(mark), None);
    }
    let line_box = |i: usize| tokens.get(i)?.get("line_box").and_then(rect_of);
    let before = (col.saturating_sub(30)..col).rev().find_map(line_box);
    let after = (col + 1..col + 31).find_map(line_box);
    match (before, after) {
        (Some(a), Some(b)) if (b[1] + b[3] - a[1]).abs() < hf * 0.25 => {
            let line = [
                a[0].min(b[0]),
                a[1].min(b[1]),
                (a[0] + a[2]).max(b[0] + b[2]) - a[0].min(b[0]),
                (a[1] + a[3]).max(b[1] + b[3]) - a[1].min(b[1]),
            ];
            (
                band(line, line[0] + line[2] / 2.0),
                None,
                Some("located from neighbouring words (no box for this token): look between them"),
            )
        }
        (Some(l), _) | (None, Some(l)) => {
            (band(l, l[0] + l[2] / 2.0), None, Some("located from the nearest word (no box for this token): look near this line"))
        }
        (None, None) => (clip(0.0, 0.0, wf, hf), None, Some("no location found: the whole page")),
    }
}

/// Encode a crop as a greyscale JPEG data URL; a whole page is scaled down.
fn crop_jpeg(img: &DecodedImage, r: PixelRect) -> Result<(String, u32, u32), String> {
    let png = img.crop_png_scaled(r, 1).map_err(|e| e.to_string())?;
    let crop = DecodedImage::decode(&png).map_err(|e| e.to_string())?;
    let (cw, ch) = (crop.width(), crop.height());
    let (bytes, w, h) = if cw > 1600 {
        // A whole page: half size is enough to find the place.
        let scale = 1600.0 / f64::from(cw);
        let (sw, sh) = ((f64::from(cw) * scale).round() as u32, (f64::from(ch) * scale).round() as u32);
        let small = crop.rgba().map_err(|e| e.to_string())?.into_png_scaled(sw, sh).map_err(|e| e.to_string())?;
        (DecodedImage::decode(&small).map_err(|e| e.to_string())?.jpeg(0.6).map_err(|e| e.to_string())?, sw, sh)
    } else {
        (crop.jpeg(0.7).map_err(|e| e.to_string())?, cw, ch)
    };
    Ok((format!("data:image/jpeg;base64,{}", STANDARD.encode(bytes)), w, h))
}

/// One page's items, its crops (id, image), and how its items were located
/// (exact, from neighbours, whole page).
type PageOut = Result<(Vec<Value>, Vec<(String, Value)>, [usize; 3]), String>;

/// What `build` made.
#[derive(Debug, Clone, Default)]
pub struct Built {
    pub html: String,
    pub items: usize,
    pub pages: usize,
    /// Count and disputed tokens in all, and those shown.
    pub needing: usize,
    pub shown_needing: usize,
    pub singles_total: usize,
    pub singles_shown: usize,
    /// Items by group label: (items, pages).
    pub groups: Vec<(String, usize, usize)>,
    /// Items by how they were located.
    pub exact: usize,
    pub approx: usize,
    pub whole: usize,
}

/// Build the page from the reference under `refdir`; `image_of` gives each
/// page's image (the one its token boxes refer to).
pub fn build(refdir: &Path, image_of: &(dyn Fn(&str) -> Option<PathBuf> + Sync), opts: &ReviewOptions) -> Result<Built, String> {
    let summary = load_summary(refdir)?;
    let ids: Vec<String> = summary.iter().filter_map(|r| r.get("page_id").cloned()).collect();
    let all_tokens: Vec<Result<Vec<Value>, String>> = ids.iter().map(|id| load_tokens(refdir, id)).collect();
    let mut tokens: HashMap<&str, Vec<Value>> = HashMap::new();
    for (id, t) in ids.iter().zip(all_tokens) {
        tokens.insert(id, t?);
    }
    let mut needing: Vec<Pick> = Vec::new();
    let mut singles: Vec<(u64, Pick)> = Vec::new();
    for id in &ids {
        for (col, t) in tokens[id.as_str()].iter().enumerate() {
            let class = t.get("class").and_then(Value::as_str).unwrap_or("");
            let kind = t.get("kind").and_then(Value::as_str).unwrap_or("word");
            let text = token_display(t).unwrap_or_default();
            match class {
                "count" | "disputed" => needing.push(Pick { page: id.clone(), col, prio: priority(class, kind, &text) }),
                "single" => {
                    let mut h = 0xcbf2_9ce4_8422_2325;
                    fnv(&mut h, id);
                    fnv(&mut h, &col.to_string());
                    singles.push((h, Pick { page: id.clone(), col, prio: (6, 0) }));
                }
                _ => {}
            }
        }
    }
    needing.sort_by(|a, b| (a.prio, &a.page, a.col).cmp(&(b.prio, &b.page, b.col)));
    let needing_total = needing.len();
    needing.truncate(opts.max_items);
    singles.sort_by_key(|(h, p)| (*h, p.page.clone(), p.col));
    let singles_total = singles.len();
    let mut picks: Vec<Pick> = needing;
    let shown_needing = picks.len();
    picks.extend(singles.into_iter().take(opts.singles).map(|(_, p)| p));
    // Group by page: pages by their most urgent item.
    let mut by_page: BTreeMap<String, Vec<Pick>> = BTreeMap::new();
    for p in picks {
        by_page.entry(p.page.clone()).or_default().push(p);
    }
    let mut pages: Vec<(String, Vec<Pick>)> = by_page.into_iter().collect();
    pages.sort_by(|a, b| {
        let m = |v: &Vec<Pick>| v.iter().map(|p| p.prio).min().unwrap_or((9, 9));
        (m(&a.1), &a.0).cmp(&(m(&b.1), &b.0))
    });
    for (_, v) in &mut pages {
        v.sort_by_key(|p| p.col);
    }
    // Crops, page by page on all cores.
    let made: Vec<PageOut> = par_map(&pages, |(id, picks), _| {
        let toks = &tokens[id.as_str()];
        let img = image_of(id).and_then(|p| std::fs::read(p).ok()).and_then(|b| DecodedImage::decode(&b).ok());
        let mut items = Vec::new();
        let mut images: Vec<(String, Value)> = Vec::new();
        let mut seen: HashMap<(u32, u32, u32, u32), String> = HashMap::new();
        let mut how = [0_usize; 3];
        for p in picks {
            let t = &toks[p.col];
            let class = t.get("class").and_then(Value::as_str).unwrap_or("");
            let kind = t.get("kind").and_then(Value::as_str).unwrap_or("word");
            let text = token_display(t).unwrap_or_default();
            let (before, token, after) = context(toks, p.col);
            let (mut img_id, mut mark) = (Value::Null, Value::Null);
            let where_;
            if let Some(img) = &img {
                let (r, m, note) = crop_for(toks, p.col, img.width(), img.height());
                how[match note {
                    None => 0,
                    Some(n) if n.starts_with("no location") => 2,
                    Some(_) => 1,
                }] += 1;
                let key = (r.x, r.y, r.width, r.height);
                let iid = if let Some(k) = seen.get(&key) {
                    k.clone()
                } else {
                    let (src, w, h) = crop_jpeg(img, r)?;
                    let k = format!("{id}/{}", seen.len());
                    images.push((k.clone(), json!({"src": src, "w": w, "h": h})));
                    seen.insert(key, k.clone());
                    k
                };
                img_id = json!(iid);
                if let Some(m) = m {
                    mark = json!(m.map(f64::round));
                }
                where_ = note.map_or(Value::Null, |n| json!(n));
            } else {
                how[2] += 1;
                where_ = json!("the page image could not be read: no crop");
            }
            let cands: Vec<Value> = t
                .get("cands")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .map(|c| {
                            let label = match c.get("val").and_then(Value::as_str) {
                                Some("nothing") => "(nothing: the word is not there)".to_owned(),
                                Some("unreadable") => "[?] (marked unreadable)".to_owned(),
                                _ => c.get("text").and_then(Value::as_str).unwrap_or("").to_owned(),
                            };
                            json!({"key": cand_key(c), "text": c.get("text"), "label": label, "readers": c.get("readers")})
                        })
                        .collect()
                })
                .unwrap_or_default();
            items.push(json!({
                "id": format!("{id}#{}", p.col),
                "col": p.col,
                "class": class,
                "kind": kind,
                "why": why(class, kind, &text),
                "img": img_id,
                "mark": mark,
                "where": where_,
                "context_before": before,
                "context_token": token,
                "context_after": after,
                "cands": cands,
            }));
        }
        Ok((items, images, how))
    });
    let mut data_pages = Vec::new();
    let mut images = serde_json::Map::new();
    let mut out = Built { pages: pages.len(), needing: needing_total, shown_needing, singles_total, ..Built::default() };
    let mut review_hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut groups: BTreeMap<String, (usize, std::collections::BTreeSet<String>)> = BTreeMap::new();
    for ((id, picks), m) in pages.iter().zip(made) {
        let (items, imgs, how) = m?;
        out.exact += how[0];
        out.approx += how[1];
        out.whole += how[2];
        for it in &items {
            fnv(&mut review_hash, it["id"].as_str().unwrap_or(""));
            for c in it["cands"].as_array().into_iter().flatten() {
                fnv(&mut review_hash, c["key"].as_str().unwrap_or(""));
            }
        }
        for (p, it) in picks.iter().zip(&items) {
            let label = match p.prio.0 {
                0 => "count difference, digits",
                1 => "disputed, digits",
                2 => "count difference, words",
                3 => "disputed, words",
                4 => "disputed, punctuation",
                5 => "count difference, punctuation",
                _ => "single reader (sample)",
            };
            let g = groups.entry(format!("{}{label}", p.prio.0)).or_default();
            g.0 += 1;
            g.1.insert(id.clone());
            let _ = it;
        }
        out.items += items.len();
        for (k, v) in imgs {
            images.insert(k, v);
        }
        data_pages.push(json!({"page": id, "items": items}));
    }
    out.groups = groups.into_iter().map(|(k, (n, p))| (k[1..].to_owned(), n, p.len())).collect();
    out.singles_shown = out.items - out.shown_needing;
    let mut notes = Vec::new();
    if needing_total > shown_needing {
        notes.push(format!(
            "Budget: {shown_needing} of the {needing_total} count and disputed tokens are shown (the most urgent first); the other {} wait for a later round.",
            needing_total - shown_needing
        ));
    }
    notes.push(format!(
        "Single-reader tokens: a sample of {} of {singles_total}; they are not in the reference text unless you rule them in.",
        out.singles_shown
    ));
    if out.approx + out.whole > 0 {
        notes.push(format!("{} items have no word box of their own: their crops are located from neighbouring words or show the whole page, and say so.", out.approx + out.whole));
    }
    let data = json!({
        "review_id": format!("{review_hash:016x}"),
        "workload": {
            "seconds_per_item": SECONDS_PER_ITEM,
            "groups": out.groups.iter().map(|(l, n, p)| json!({"label": l, "items": n, "pages": p})).collect::<Vec<_>>(),
            "notes": notes,
        },
        "pages": data_pages,
        "images": images,
    });
    let text = data.to_string().replace("</", "<\\/");
    out.html = TEMPLATE.replace("/*DATA*/", &text);
    Ok(out)
}

/// The image a page's boxes refer to: the upright copy if the reference
/// located it there, else the page as scanned.
pub fn image_lookup(refdir: &Path, root: &Path, pages: &[Page]) -> Result<impl Fn(&str) -> Option<PathBuf>, String> {
    let summary = load_summary(refdir)?;
    let upright_ids: std::collections::HashSet<String> = summary
        .iter()
        .filter(|r| r.get("image").map(String::as_str) == Some("upright"))
        .filter_map(|r| r.get("page_id").cloned())
        .collect();
    let png: HashMap<String, PathBuf> = pages.iter().map(|p| (p.id.clone(), p.png.clone())).collect();
    let root = root.to_owned();
    Ok(move |id: &str| if upright_ids.contains(id) { Some(upright::image_path(&root, id)) } else { png.get(id).cloned() })
}

/// Write the page owner-only.
pub fn write(path: &Path, html: &str) -> Result<(), String> {
    write_private(path, html.as_bytes())
}

// ---------------------------------------------------------------- rulings

/// What applying rulings did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Applied {
    pub applied: usize,
    pub skipped: usize,
    /// Rulings whose token no longer has the same candidates (the reference
    /// was rebuilt since), or that name a missing page or token.
    pub stale: usize,
    pub pages: usize,
}

/// Merge `rulings.json` into the reference under `refdir`: a ruled token
/// gets class `ruled` (a text, or not in the text for "nothing") or
/// `ruled_unreadable`, keeps its candidates and records its class before; the
/// page's text and the summary's counts are rewritten.
pub fn apply_rulings(refdir: &Path, rulings: &Path) -> Result<Applied, String> {
    let text = std::fs::read_to_string(rulings).map_err(|e| format!("cannot read {}: {e}", rulings.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", rulings.display()))?;
    if v.get("format").and_then(Value::as_str) != Some("panel-rulings/1") {
        return Err("not a panel rulings file (format panel-rulings/1)".into());
    }
    let mut by_page: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
    for r in v.get("rulings").and_then(Value::as_array).into_iter().flatten() {
        if let Some(p) = r.get("page").and_then(Value::as_str) {
            by_page.entry(p.to_owned()).or_default().push(r);
        }
    }
    let mut out = Applied::default();
    let mut counts: HashMap<String, BTreeMap<&'static str, u64>> = HashMap::new();
    for (page, list) in &by_page {
        if page.contains(['/', '\\']) || page.starts_with('.') {
            out.stale += list.len();
            continue;
        }
        let Ok(mut toks) = load_tokens(refdir, page) else {
            out.stale += list.len();
            continue;
        };
        let mut changed = false;
        for r in list {
            let Some(col) = r.get("col").and_then(Value::as_u64).map(|c| c as usize) else {
                out.stale += 1;
                continue;
            };
            let Some(t) = toks.get_mut(col) else {
                out.stale += 1;
                continue;
            };
            let keys: Vec<String> =
                t.get("cands").and_then(Value::as_array).map(|a| a.iter().map(cand_key).collect()).unwrap_or_default();
            let given: Vec<String> = r
                .get("cands")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|c| c.as_str().map(str::to_owned)).collect())
                .unwrap_or_default();
            if keys != given {
                out.stale += 1;
                continue;
            }
            let action = r.get("action").and_then(Value::as_str).unwrap_or("");
            let before = t.get("class_before").cloned().unwrap_or_else(|| t.get("class").cloned().unwrap_or(Value::Null));
            let (class, text) = match action {
                "choose" => match r.get("choice").and_then(Value::as_str) {
                    Some("nothing") => ("ruled", None),
                    Some("unreadable") => ("ruled_unreadable", Some(crate::prompt::UNREADABLE.to_owned())),
                    Some(k) if keys.iter().any(|x| x == k) => ("ruled", k.strip_prefix("t:").map(str::to_owned)),
                    _ => {
                        out.stale += 1;
                        continue;
                    }
                },
                "other" => {
                    let Some(s) = r.get("text").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
                        out.stale += 1;
                        continue;
                    };
                    ("ruled", Some(s.to_owned()))
                }
                "unreadable" => ("ruled_unreadable", Some(crate::prompt::UNREADABLE.to_owned())),
                _ => {
                    out.skipped += 1;
                    continue;
                }
            };
            t["class_before"] = before;
            t["class"] = json!(class);
            t["in_text"] = json!(text.is_some());
            t["text"] = json!(text);
            t["ruling"] = json!(action);
            out.applied += 1;
            changed = true;
        }
        if changed {
            out.pages += 1;
            let mut lines = String::new();
            for t in &toks {
                lines.push_str(&t.to_string());
                lines.push('\n');
            }
            write_private(&refdir.join(format!("{page}.tokens.jsonl")), lines.as_bytes())?;
            let text = text_of(toks.iter().map(|t| {
                let in_text = t.get("in_text").and_then(Value::as_bool).unwrap_or(false);
                (
                    t.get("line_start").and_then(Value::as_bool).unwrap_or(false),
                    in_text.then(|| t.get("text").and_then(Value::as_str)).flatten(),
                )
            }));
            write_private(&refdir.join(format!("{page}.txt")), text.as_bytes())?;
            counts.insert(page.clone(), recount(&toks));
        }
    }
    if !counts.is_empty() {
        rewrite_summary(refdir, &counts)?;
    }
    Ok(out)
}

/// Class counts of a page's token lines, keyed by the summary's columns.
pub fn recount(toks: &[Value]) -> BTreeMap<&'static str, u64> {
    let mut c: BTreeMap<&'static str, u64> = BTreeMap::new();
    for t in toks {
        let class = t.get("class").and_then(Value::as_str).unwrap_or("");
        let digits = t.get("kind").and_then(Value::as_str) == Some("digits");
        let col: Option<&'static str> = match class {
            "settled" => Some("settled"),
            "probable" => Some("probable"),
            "count" => Some("count"),
            "disputed" => Some("disputed"),
            "single" => Some("single"),
            "minority" => Some("minority"),
            "ruled" | "ruled_unreadable" => Some("ruled"),
            _ => None,
        };
        if let Some(col) = col {
            *c.entry(col).or_default() += 1;
            if digits && let Some(d) = ["settled", "probable", "count", "disputed"].iter().find(|x| **x == col) {
                *c.entry(match *d {
                    "settled" => "digits_settled",
                    "probable" => "digits_probable",
                    "count" => "digits_count",
                    _ => "digits_disputed",
                })
                .or_default() += 1;
            }
        }
        if t.get("in_text").and_then(Value::as_bool).unwrap_or(false) {
            *c.entry("tokens").or_default() += 1;
        }
    }
    c
}

fn rewrite_summary(refdir: &Path, counts: &HashMap<String, BTreeMap<&'static str, u64>>) -> Result<(), String> {
    let path = refdir.join("summary.tsv");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
    let recounted = [
        "tokens",
        "settled",
        "probable",
        "count",
        "disputed",
        "single",
        "minority",
        "ruled",
        "digits_settled",
        "digits_probable",
        "digits_count",
        "digits_disputed",
    ];
    let mut out = header.join("\t");
    out.push('\n');
    for l in lines.filter(|l| !l.is_empty()) {
        let mut cells: Vec<String> = l.split('\t').map(str::to_owned).collect();
        if let Some(c) = cells.first().and_then(|id| counts.get(id)) {
            for (i, h) in header.iter().enumerate() {
                if recounted.contains(h) && i < cells.len() {
                    cells[i] = c.get(h).copied().unwrap_or(0).to_string();
                }
            }
        }
        let _ = writeln!(out, "{}", cells.join("\t"));
    }
    write_private(&path, out.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn priorities_put_digits_and_consequence_first() {
        assert!(priority("count", "digits", "1000") < priority("disputed", "digits", "$12.50"));
        assert_eq!(priority("disputed", "digits", "$12.50"), (1, 0));
        assert_eq!(priority("disputed", "digits", "12/31/2025"), (1, 1));
        assert_eq!(priority("disputed", "digits", "4417123"), (1, 2));
        assert_eq!(priority("disputed", "word", "Smith"), (3, 1));
        assert_eq!(priority("disputed", "word", "B-1"), (3, 0));
        assert_eq!(priority("count", "punct", "...."), (5, 2));
        assert!(is_amount("1,204.00") && !is_amount("2025"));
        assert!(is_date("1/2/25") && !is_date("1.50"));
    }

    #[test]
    fn crops_follow_boxes_neighbours_or_the_page() {
        let toks: Vec<Value> = vec![
            json!({"box": [100, 200, 50, 20], "line_box": [90, 200, 3000, 20]}),
            json!({"box": null, "line_box": null}),
            json!({"box": [300, 200, 50, 20], "line_box": [90, 200, 600, 20]}),
        ];
        let (r, mark, note) = crop_for(&toks, 0, 2550, 3300);
        assert_eq!(r.width, 1400);
        assert!(mark.is_some() && note.is_none());
        let m = mark.unwrap();
        assert_eq!((m[0] + f64::from(r.x), m[1] + f64::from(r.y)), (100.0, 200.0));
        let (_, mark, note) = crop_for(&toks, 1, 2550, 3300);
        assert!(mark.is_none() && note.unwrap().contains("neighbouring"));
        let lone = vec![json!({"box": null})];
        let (r, _, note) = crop_for(&lone, 0, 2550, 3300);
        assert_eq!((r.width, r.height), (2550, 3300));
        assert!(note.unwrap().contains("whole page"));
    }

    #[test]
    fn context_splits_the_line_around_the_token() {
        let toks = vec![
            json!({"text": "Pay", "in_text": true, "line_start": true}),
            json!({"text": "100", "in_text": true, "line_start": false}),
            json!({"text": null, "in_text": false, "line_start": false, "cands": [{"text": "xx"}]}),
            json!({"text": "now", "in_text": true, "line_start": false}),
            json!({"text": "Next", "in_text": true, "line_start": true}),
        ];
        assert_eq!(context(&toks, 1), ("Pay ".into(), "100".into(), " now".into()));
        assert_eq!(context(&toks, 2), ("Pay 100 ".into(), "xx".into(), " now".into()));
    }
}
