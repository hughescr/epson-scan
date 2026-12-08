//! `panel review`: one self-contained local HTML page listing the tokens
//! that need a human, and `panel apply-rulings`, which merges the exported
//! `rulings.json` into the reference.
//!
//! # Buckets and order
//!
//! Every token that needs a ruling (count, disputed, boundary) falls in one
//! bucket ([`bucket`]), shown in this order:
//!
//! 1. digit tokens: amounts, dates, identifiers (four or more digits), other
//!    numbers; then count differences in words and punctuation. All of them.
//! 2. words, punctuation, boundary (the readers agree on the characters and
//!    differ in token boundaries) and presence (one text against "nothing" or
//!    `[?]`, or a presence conflict): a random sample of `--sample` items
//!    each (150 by default).
//! 3. single-reader tokens: a random sample of `--singles` (150).
//!
//! The samples are drawn with a seeded generator (`--seed`, stated on the
//! first screen, so a sample can be drawn again); the first screen gives,
//! per bucket, how many items exist and how many are shown. Within a bucket
//! items are grouped by page, in reading order.
//!
//! # A crop per item
//!
//! The token is located by Apple Vision's word boxes placed on the reference
//! ([`crate::reference::locate`]). The crop is the token's line with a
//! line's height above and below, at most [`CROP_MAX_W`] px wide around the
//! token, a box drawn over the token. With no box, the crop spans the lines of
//! the nearest located tokens before and after it ("located from neighbouring
//! words"), or failing that the whole page, and the page says so. Crops are
//! greyscale JPEGs inside the page; identical crops are stored once.
//!
//! # The page
//!
//! No network and no external resource: a Content-Security-Policy allows
//! only the page's own script and style (by their SHA-256), `data:` images,
//! no `<base>` and no form submission. The items are embedded as JSON with
//! every `<`, `>`, `&`, U+2028 and U+2029 escaped, so no page text can end
//! the data block. Owner-only file in an owner-only folder. Keys 1–9 choose a
//! reading, 0 "none of these" (type the text), u unreadable, s skip; arrows or
//! j/k move, n jumps to the next item without a ruling.
//!
//! Progress (the rulings so far and the position) is kept in the browser's
//! `localStorage` under a key bound to the reference's generation and to the
//! review's items, so a page built from another reference never resumes it;
//! "Clear progress" deletes it (and older review progress). Export offers
//! `rulings.json` as a download (the browser saves it with its usual
//! permissions, normally readable by other local users: move it next to the
//! review page, which is owner-only) and shows it in a text box. Import reads
//! one back.
//!
//! # Rulings
//!
//! A ruling names the page, the token's signature and occurrence count
//! (`sig`, `sig_n`, see [`crate::reference`]), its candidates, and the action.
//! It applies to the token with that signature and the same candidates. If
//! the reference was rebuilt since (another generation id), it applies only
//! when the signature was unique on its page both then and now (`sig_n` 1);
//! otherwise it is stale. `panel apply-rulings` checks the whole file first
//! (types, sizes, known keys, a choice among the candidates, no conflicting
//! duplicates) and writes nothing if anything is wrong; it then writes every
//! changed page file and the summary together (staged, then renamed into
//! place). Applying the same file again changes nothing.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use scand::imageio::{DecodedImage, PixelRect};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::consensus::text_of;
use crate::manifest::Page;
use crate::reference::{load_generation, load_summary, load_tokens, par_map};
use crate::store::{stage_private, write_private};
use crate::upright;

const TEMPLATE: &str = include_str!("review.html");

/// The rulings file format.
pub const FORMAT: &str = "panel-rulings/2";

/// The widest crop, in page pixels.
pub const CROP_MAX_W: f64 = 1400.0;
/// Seconds an item is assumed to take, for the workload estimate.
pub const SECONDS_PER_ITEM: u32 = 6;

/// Settings of `panel review`.
#[derive(Debug, Clone)]
pub struct ReviewOptions {
    /// Items shown per sampled bucket (words, punctuation, boundary,
    /// presence).
    pub sample: usize,
    /// Single-reader items shown.
    pub singles: usize,
    /// The seed of the samples.
    pub seed: u64,
}

impl Default for ReviewOptions {
    fn default() -> Self {
        Self { sample: 150, singles: 150, seed: 1 }
    }
}

/// A review bucket, in review order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Bucket {
    Amounts,
    Dates,
    Identifiers,
    Numbers,
    Counts,
    Words,
    Punctuation,
    Boundary,
    Presence,
    Single,
}

impl Bucket {
    pub const ALL: [Self; 10] = [
        Self::Amounts,
        Self::Dates,
        Self::Identifiers,
        Self::Numbers,
        Self::Counts,
        Self::Words,
        Self::Punctuation,
        Self::Boundary,
        Self::Presence,
        Self::Single,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Amounts => "digits: amounts",
            Self::Dates => "digits: dates",
            Self::Identifiers => "digits: identifiers",
            Self::Numbers => "digits: other numbers",
            Self::Counts => "count differences",
            Self::Words => "words (sample)",
            Self::Punctuation => "punctuation (sample)",
            Self::Boundary => "word boundaries (sample)",
            Self::Presence => "presence (sample)",
            Self::Single => "single reader (sample)",
        }
    }

    /// Whether every item of the bucket is shown.
    pub fn in_full(self) -> bool {
        matches!(self, Self::Amounts | Self::Dates | Self::Identifiers | Self::Numbers | Self::Counts)
    }
}

/// The bucket of a token (`None`: it needs no review); `presence` is the
/// token's presence flag ([`crate::reference::is_presence`]).
pub fn bucket(class: &str, kind: &str, text: &str, presence: bool) -> Option<Bucket> {
    match class {
        "single" => return Some(Bucket::Single),
        "count" | "disputed" | "boundary" => {}
        _ => return None,
    }
    if kind == "digits" {
        let digits = text.chars().filter(char::is_ascii_digit).count();
        return Some(if is_amount(text) {
            Bucket::Amounts
        } else if is_date(text) {
            Bucket::Dates
        } else if digits >= 4 {
            Bucket::Identifiers
        } else {
            Bucket::Numbers
        });
    }
    Some(match class {
        "count" => Bucket::Counts,
        "boundary" => Bucket::Boundary,
        _ if presence => Bucket::Presence,
        _ if kind == "punct" => Bucket::Punctuation,
        _ => Bucket::Words,
    })
}

/// A candidate's stable key in a rulings file.
fn cand_key(c: &Value) -> String {
    match c.get("val").and_then(Value::as_str) {
        Some("nothing") => "nothing".into(),
        Some("unreadable") => "unreadable".into(),
        _ => format!("t:{}", c.get("text").and_then(Value::as_str).unwrap_or("")),
    }
}

fn cand_keys(t: &Value) -> Vec<String> {
    t.get("cands").and_then(Value::as_array).map(|a| a.iter().map(cand_key).collect()).unwrap_or_default()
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

fn bucket_of_json(t: &Value) -> Option<Bucket> {
    let class = t.get("class").and_then(Value::as_str).unwrap_or("");
    let kind = t.get("kind").and_then(Value::as_str).unwrap_or("word");
    let presence = t.get("presence").and_then(Value::as_bool).unwrap_or(false);
    bucket(class, kind, &token_display(t).unwrap_or_default(), presence)
}

/// The next number of a splitmix64 sequence.
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// `n` of `items` drawn at random (a partial Fisher–Yates shuffle seeded by
/// `seed`), all of them if there are no more than `n`.
pub fn sample<T>(mut items: Vec<T>, n: usize, seed: u64) -> Vec<T> {
    let mut state = seed;
    let len = items.len();
    for i in 0..n.min(len) {
        let j = i + (splitmix(&mut state) % (len - i) as u64) as usize;
        items.swap(i, j);
    }
    items.truncate(n);
    items
}

#[derive(Debug, Clone)]
struct Pick {
    page: String,
    col: usize,
    bucket: Bucket,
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

/// JSON for a `<script type="application/json">` block: every `<`, `>`,
/// `&`, U+2028 and U+2029 escaped (they occur only inside strings, where the
/// escapes mean the same), so no text can close the block or start markup.
pub fn embed_json(v: &Value) -> String {
    let s = v.to_string();
    let mut out = String::with_capacity(s.len() + 64);
    for c in s.chars() {
        match c {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c => out.push(c),
        }
    }
    out
}

/// The CSP source of the element between `open` and `close` in `html`:
/// `'sha256-…'` of its text.
fn inline_hash(html: &str, open: &str, close: &str) -> String {
    let start = html.find(open).map_or(0, |i| i + open.len());
    let end = html[start..].find(close).map_or(html.len(), |i| start + i);
    format!("'sha256-{}'", STANDARD.encode(Sha256::digest(&html.as_bytes()[start..end])))
}

const DATA_TAG: &str = "<script id=\"data\" type=\"application/json\">/*DATA*/</script>";

/// The page from the template and the embedded data.
pub fn render(data: &Value) -> String {
    let script = inline_hash(TEMPLATE, "<script>", "</script>");
    let style = inline_hash(TEMPLATE, "<style>", "</style>");
    let csp =
        format!("default-src 'none'; img-src data:; style-src {style}; script-src {script}; base-uri 'none'; form-action 'none'");
    let html = TEMPLATE.replacen("/*CSP*/", &csp, 1);
    html.replacen(DATA_TAG, &format!("<script id=\"data\" type=\"application/json\">{}</script>", embed_json(data)), 1)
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
    /// Per bucket in [`Bucket::ALL`] order: items that exist, items shown,
    /// pages shown.
    pub buckets: Vec<(Bucket, usize, usize, usize)>,
    /// Items by how they were located.
    pub exact: usize,
    pub approx: usize,
    pub whole: usize,
}

/// Build the page from the reference under `refdir`; `image_of` gives each
/// page's image (the one its token boxes refer to).
pub fn build(refdir: &Path, image_of: &(dyn Fn(&str) -> Option<PathBuf> + Sync), opts: &ReviewOptions) -> Result<Built, String> {
    let generation = load_generation(refdir)?;
    let summary = load_summary(refdir)?;
    let ids: Vec<String> = summary.iter().filter_map(|r| r.get("page_id").cloned()).collect();
    let all_tokens: Vec<Result<Vec<Value>, String>> = par_map(&ids, |id, _| load_tokens(refdir, id));
    let mut tokens: HashMap<&str, Vec<Value>> = HashMap::new();
    for (id, t) in ids.iter().zip(all_tokens) {
        tokens.insert(id, t?);
    }
    let mut by_bucket: BTreeMap<Bucket, Vec<Pick>> = BTreeMap::new();
    for id in &ids {
        for (col, t) in tokens[id.as_str()].iter().enumerate() {
            if let Some(b) = bucket_of_json(t) {
                by_bucket.entry(b).or_default().push(Pick { page: id.clone(), col, bucket: b });
            }
        }
    }
    // Choose: whole buckets, or a seeded sample of each.
    let mut picks: Vec<Pick> = Vec::new();
    let mut exist: BTreeMap<Bucket, usize> = BTreeMap::new();
    for (k, list) in by_bucket {
        exist.insert(k, list.len());
        let n = if k.in_full() {
            list.len()
        } else if k == Bucket::Single {
            opts.singles
        } else {
            opts.sample
        };
        let mut chosen = sample(list, n, opts.seed ^ (k as u64 + 1).wrapping_mul(0x2545_f491_4f6c_dd1d));
        chosen.sort_by(|a, b| (&a.page, a.col).cmp(&(&b.page, b.col)));
        picks.extend(chosen);
    }
    // Crops, page by page on all cores.
    let mut by_page: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, p) in picks.iter().enumerate() {
        by_page.entry(p.page.clone()).or_default().push(i);
    }
    let pages: Vec<(String, Vec<usize>)> = by_page.into_iter().collect();
    let made: Vec<PageOut> = par_map(&pages, |(id, idx), _| {
        let toks = &tokens[id.as_str()];
        let img = image_of(id).and_then(|p| std::fs::read(p).ok()).and_then(|b| DecodedImage::decode(&b).ok());
        let mut items = Vec::new();
        let mut images: Vec<(String, Value)> = Vec::new();
        let mut seen: HashMap<(u32, u32, u32, u32), String> = HashMap::new();
        let mut how = [0_usize; 3];
        for &i in idx {
            let p = &picks[i];
            let t = &toks[p.col];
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
                    let k = format!("{}/{}", t.get("sig").and_then(Value::as_str).unwrap_or(""), seen.len());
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
                            json!({"key": cand_key(c), "label": label, "readers": c.get("readers")})
                        })
                        .collect()
                })
                .unwrap_or_default();
            items.push((
                i,
                json!({
                    "id": t.get("sig"),
                    "page": id,
                    "sig": t.get("sig"),
                    "sig_n": t.get("sig_n"),
                    "bucket": p.bucket.label(),
                    "class": t.get("class"),
                    "kind": t.get("kind"),
                    "img": img_id,
                    "mark": mark,
                    "where": where_,
                    "context_before": before,
                    "context_token": token,
                    "context_after": after,
                    "cands": cands,
                }),
            ));
        }
        Ok((items.into_iter().map(|(i, v)| json!({"at": i, "item": v})).collect(), images, how))
    });
    let mut out = Built { pages: pages.len(), ..Built::default() };
    let mut flat: Vec<(usize, Value)> = Vec::with_capacity(picks.len());
    let mut images = serde_json::Map::new();
    for m in made {
        let (items, imgs, how) = m?;
        out.exact += how[0];
        out.approx += how[1];
        out.whole += how[2];
        for v in items {
            flat.push((v["at"].as_u64().unwrap_or(0) as usize, v["item"].clone()));
        }
        for (k, v) in imgs {
            images.insert(k, v);
        }
    }
    flat.sort_by_key(|(i, _)| *i);
    let items: Vec<Value> = flat.into_iter().map(|(_, v)| v).collect();
    out.items = items.len();
    let mut review = Sha256::new();
    for it in &items {
        review.update(it["sig"].as_str().unwrap_or("").as_bytes());
        review.update([0]);
    }
    let review_id = crate::hash::hex(&review.finalize()[..8]);
    for k in Bucket::ALL {
        let shown: Vec<&Pick> = picks.iter().filter(|p| p.bucket == k).collect();
        let pages: HashSet<&str> = shown.iter().map(|p| p.page.as_str()).collect();
        out.buckets.push((k, exist.get(&k).copied().unwrap_or(0), shown.len(), pages.len()));
    }
    let mut notes = vec![format!(
        "Digit and count-difference items are shown in full. The other buckets are random samples (seed {}): up to {} items each for words, punctuation, word boundaries and presence, and {} single-reader items; run panel review --seed N for another sample.",
        opts.seed, opts.sample, opts.singles
    )];
    notes.push("Single-reader tokens are not in the reference text unless you rule them in.".to_owned());
    if out.approx + out.whole > 0 {
        notes.push(format!(
            "{} items have no word box of their own: their crops are located from neighbouring words or show the whole page, and say so.",
            out.approx + out.whole
        ));
    }
    let data = json!({
        "generation": generation,
        "review_id": review_id,
        "format": FORMAT,
        "workload": {
            "seconds_per_item": SECONDS_PER_ITEM,
            "seed": opts.seed,
            "buckets": out.buckets.iter().map(|(k, e, s, p)| json!({"label": k.label(), "exist": e, "shown": s, "pages": p})).collect::<Vec<_>>(),
            "notes": notes,
        },
        "pages": out.pages,
        "items": items,
        "images": images,
    });
    out.html = render(&data);
    Ok(out)
}

/// The image a page's boxes refer to: the upright copy if the reference
/// located it there, else the page as scanned.
pub fn image_lookup(refdir: &Path, root: &Path, pages: &[Page]) -> Result<impl Fn(&str) -> Option<PathBuf>, String> {
    let summary = load_summary(refdir)?;
    let upright_ids: HashSet<String> = summary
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

/// The largest rulings file read, in bytes.
pub const MAX_FILE: u64 = 64 << 20;
/// The most rulings in a file.
pub const MAX_RULINGS: usize = 1_000_000;
/// The most candidates of a ruling, and the longest key or text, in bytes.
pub const MAX_CANDS: usize = 64;
pub const MAX_TEXT: usize = 4096;

/// What a ruling does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// A candidate, by key.
    Choose(String),
    /// A text typed by the human.
    Other(String),
    Unreadable,
    Skip,
}

/// One checked ruling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ruling {
    pub page: String,
    pub sig: String,
    pub sig_n: usize,
    /// Candidate keys, sorted.
    pub cands: Vec<String>,
    pub action: Action,
}

/// A checked rulings file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rulings {
    pub generation: String,
    pub rulings: Vec<Ruling>,
}

fn plain_text(s: &str, what: &str, max: usize) -> Result<(), String> {
    if s.len() > max {
        return Err(format!("{what} is longer than {max} bytes"));
    }
    if s.chars().any(char::is_control) {
        return Err(format!("{what} holds a control character"));
    }
    Ok(())
}

fn hex_of(v: Option<&Value>, what: &str, len: usize) -> Result<String, String> {
    let s = v.and_then(Value::as_str).ok_or_else(|| format!("{what} is missing or not a string"))?;
    if s.len() != len || !s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) {
        return Err(format!("{what} is not {len} lower-case hex digits"));
    }
    Ok(s.to_owned())
}

fn only_keys(v: &serde_json::Map<String, Value>, allowed: &[&str], what: &str) -> Result<(), String> {
    match v.keys().find(|k| !allowed.contains(&k.as_str())) {
        Some(k) => Err(format!("{what}: unknown key {k:?}")),
        None => Ok(()),
    }
}

/// Check a rulings file's JSON in full (see the module docs).
pub fn parse_rulings(v: &Value) -> Result<Rulings, String> {
    let top = v.as_object().ok_or("the rulings file is not a JSON object")?;
    only_keys(top, &["format", "generation", "review_id", "rulings"], "the rulings file")?;
    if top.get("format").and_then(Value::as_str) != Some(FORMAT) {
        return Err(format!("not a panel rulings file (format {FORMAT})"));
    }
    let generation = hex_of(top.get("generation"), "generation", 64)?;
    let list = top.get("rulings").and_then(Value::as_array).ok_or("rulings is missing or not a list")?;
    if list.len() > MAX_RULINGS {
        return Err(format!("more than {MAX_RULINGS} rulings"));
    }
    let mut out: Vec<Ruling> = Vec::with_capacity(list.len());
    let mut seen: HashMap<(String, String), usize> = HashMap::new();
    for (n, r) in list.iter().enumerate() {
        let what = format!("ruling {}", n + 1);
        let o = r.as_object().ok_or_else(|| format!("{what} is not an object"))?;
        only_keys(o, &["page", "sig", "sig_n", "cands", "action", "choice", "text"], &what)?;
        let page = o.get("page").and_then(Value::as_str).ok_or_else(|| format!("{what}: page is missing or not a string"))?;
        plain_text(page, &format!("{what}: page"), 512)?;
        if page.is_empty() || page.contains(['/', '\\']) || page.starts_with('.') {
            return Err(format!("{what}: not a page id"));
        }
        let sig = hex_of(o.get("sig"), &format!("{what}: sig"), 32)?;
        let sig_n = o
            .get("sig_n")
            .and_then(Value::as_u64)
            .filter(|n| (1..=1_000_000).contains(n))
            .ok_or_else(|| format!("{what}: sig_n is missing or not a count"))? as usize;
        let cands_v =
            o.get("cands").and_then(Value::as_array).ok_or_else(|| format!("{what}: cands is missing or not a list"))?;
        if cands_v.is_empty() || cands_v.len() > MAX_CANDS {
            return Err(format!("{what}: 1 to {MAX_CANDS} candidates expected"));
        }
        let mut cands = Vec::with_capacity(cands_v.len());
        for c in cands_v {
            let c = c.as_str().ok_or_else(|| format!("{what}: a candidate is not a string"))?;
            plain_text(c, &format!("{what}: a candidate"), MAX_TEXT)?;
            if !(c == "nothing" || c == "unreadable" || c.starts_with("t:")) {
                return Err(format!("{what}: a candidate key is not nothing, unreadable or t:<text>"));
            }
            cands.push(c.to_owned());
        }
        cands.sort();
        if cands.windows(2).any(|w| w[0] == w[1]) {
            return Err(format!("{what}: a candidate is listed twice"));
        }
        let text = o.get("text");
        let choice = o.get("choice");
        let action = match o.get("action").and_then(Value::as_str) {
            Some("choose") => {
                let k = choice.and_then(Value::as_str).ok_or_else(|| format!("{what}: choose needs a choice"))?;
                if !cands.iter().any(|c| c == k) {
                    return Err(format!("{what}: the choice is not one of its candidates"));
                }
                Action::Choose(k.to_owned())
            }
            Some("other") => {
                let t = text.and_then(Value::as_str).map(str::trim).filter(|t| !t.is_empty());
                let t = t.ok_or_else(|| format!("{what}: other needs a text"))?;
                plain_text(t, &format!("{what}: text"), MAX_TEXT)?;
                Action::Other(t.to_owned())
            }
            Some("unreadable") => Action::Unreadable,
            Some("skip") => Action::Skip,
            _ => return Err(format!("{what}: action is not choose, other, unreadable or skip")),
        };
        if !matches!(action, Action::Choose(_)) && choice.is_some_and(|c| !c.is_null()) {
            return Err(format!("{what}: a choice without the choose action"));
        }
        if !matches!(action, Action::Other(_)) && text.is_some_and(|t| !t.is_null()) {
            return Err(format!("{what}: a text without the other action"));
        }
        let ruling = Ruling { page: page.to_owned(), sig, sig_n, cands, action };
        match seen.get(&(ruling.page.clone(), ruling.sig.clone())) {
            Some(&k) if out[k] == ruling => {}
            Some(_) => return Err(format!("{what}: another ruling for the same token says otherwise")),
            None => {
                seen.insert((ruling.page.clone(), ruling.sig.clone()), out.len());
                out.push(ruling);
            }
        }
    }
    Ok(Rulings { generation, rulings: out })
}

/// What applying rulings did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Applied {
    /// Rulings that changed a token.
    pub applied: usize,
    /// Rulings the token already carried.
    pub unchanged: usize,
    pub skipped: usize,
    /// Rulings whose token is not found with the same candidates, or not
    /// uniquely after a rebuild, or whose page is missing.
    pub stale: usize,
    /// Rulings from another generation applied to a token that was unique on
    /// its page then and now.
    pub rebound: usize,
    pub pages: usize,
}

/// The class, text and ruling a token gets from an action.
fn outcome(a: &Action) -> Option<(&'static str, Option<String>, &'static str)> {
    match a {
        Action::Choose(k) if k == "nothing" => Some(("ruled", None, "choose")),
        Action::Choose(k) if k == "unreadable" => {
            Some(("ruled_unreadable", Some(crate::prompt::UNREADABLE.to_owned()), "choose"))
        }
        Action::Choose(k) => Some(("ruled", k.strip_prefix("t:").map(str::to_owned), "choose")),
        Action::Other(t) => Some(("ruled", Some(t.clone()), "other")),
        Action::Unreadable => Some(("ruled_unreadable", Some(crate::prompt::UNREADABLE.to_owned()), "unreadable")),
        Action::Skip => None,
    }
}

/// Merge `rulings.json` into the reference under `refdir`: a ruled token
/// gets class `ruled` (a text, or not in the text for "nothing") or
/// `ruled_unreadable`, keeps its candidates and records its class before; the
/// changed pages' texts and the summary's counts are rewritten, all staged
/// and then renamed into place. Nothing is written when the file fails its
/// checks or nothing changes.
pub fn apply_rulings(refdir: &Path, rulings: &Path) -> Result<Applied, String> {
    let size = std::fs::metadata(rulings).map_err(|e| format!("cannot read {}: {e}", rulings.display()))?.len();
    if size > MAX_FILE {
        return Err(format!("{} is larger than {MAX_FILE} bytes", rulings.display()));
    }
    let text = std::fs::read_to_string(rulings).map_err(|e| format!("cannot read {}: {e}", rulings.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", rulings.display()))?;
    let file = parse_rulings(&v).map_err(|e| format!("{}: {e}; nothing applied", rulings.display()))?;
    let current = load_generation(refdir)?;
    let same_generation = file.generation == current;
    let mut by_page: BTreeMap<&str, Vec<&Ruling>> = BTreeMap::new();
    for r in &file.rulings {
        by_page.entry(&r.page).or_default().push(r);
    }
    let mut out = Applied::default();
    let mut counts: HashMap<String, BTreeMap<&'static str, u64>> = HashMap::new();
    let mut writes: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    for (page, list) in &by_page {
        let Ok(mut toks) = load_tokens(refdir, page) else {
            out.stale += list.len();
            continue;
        };
        let mut changed = false;
        for r in list {
            if r.action == Action::Skip {
                out.skipped += 1;
                continue;
            }
            let found: Vec<usize> =
                (0..toks.len()).filter(|&i| toks[i].get("sig").and_then(Value::as_str) == Some(r.sig.as_str())).collect();
            let [i] = found[..] else {
                out.stale += 1;
                continue;
            };
            let mut keys = cand_keys(&toks[i]);
            keys.sort();
            let sig_n = toks[i].get("sig_n").and_then(Value::as_u64).unwrap_or(0) as usize;
            if keys != r.cands || (!same_generation && (r.sig_n != 1 || sig_n != 1)) {
                out.stale += 1;
                continue;
            }
            let Some((class, text, ruling)) = outcome(&r.action) else { continue };
            let t = &mut toks[i];
            let now = (
                t.get("class").and_then(Value::as_str),
                t.get("text").and_then(Value::as_str),
                t.get("ruling").and_then(Value::as_str),
            );
            if now == (Some(class), text.as_deref(), Some(ruling)) {
                out.unchanged += 1;
                continue;
            }
            let before = t.get("class_before").cloned().unwrap_or_else(|| t.get("class").cloned().unwrap_or(Value::Null));
            t["class_before"] = before;
            t["class"] = json!(class);
            t["in_text"] = json!(text.is_some());
            t["text"] = json!(text);
            t["ruling"] = json!(ruling);
            out.applied += 1;
            out.rebound += usize::from(!same_generation);
            changed = true;
        }
        if changed {
            out.pages += 1;
            let mut lines = String::new();
            for t in &toks {
                lines.push_str(&t.to_string());
                lines.push('\n');
            }
            writes.push((refdir.join(format!("{page}.tokens.jsonl")), lines.into_bytes()));
            let text = text_of(toks.iter().map(|t| {
                let in_text = t.get("in_text").and_then(Value::as_bool).unwrap_or(false);
                (
                    t.get("line_start").and_then(Value::as_bool).unwrap_or(false),
                    in_text.then(|| t.get("text").and_then(Value::as_str)).flatten(),
                )
            }));
            writes.push((refdir.join(format!("{page}.txt")), text.into_bytes()));
            counts.insert((*page).to_owned(), recount(&toks));
        }
    }
    if writes.is_empty() {
        return Ok(out);
    }
    writes.push((refdir.join("summary.tsv"), rewrite_summary(refdir, &counts)?.into_bytes()));
    commit(&writes)?;
    Ok(out)
}

/// Stage every file, then rename them all into place; on a staging error
/// nothing is renamed.
fn commit(writes: &[(PathBuf, Vec<u8>)]) -> Result<(), String> {
    let mut staged: Vec<(PathBuf, &Path)> = Vec::with_capacity(writes.len());
    for (path, bytes) in writes {
        match stage_private(path, bytes) {
            Ok(tmp) => staged.push((tmp, path)),
            Err(e) => {
                for (tmp, _) in &staged {
                    let _ = std::fs::remove_file(tmp);
                }
                return Err(e);
            }
        }
    }
    for (k, (tmp, path)) in staged.iter().enumerate() {
        if let Err(e) = std::fs::rename(tmp, path) {
            for (tmp, _) in &staged[k..] {
                let _ = std::fs::remove_file(tmp);
            }
            return Err(format!("cannot write {}: {e} ({k} of {} files already replaced)", path.display(), staged.len()));
        }
    }
    Ok(())
}

/// The summary's per-page count columns.
pub const RECOUNTED: [&str; 13] = [
    "tokens",
    "settled",
    "probable",
    "count",
    "disputed",
    "boundary",
    "single",
    "ruled",
    "digits_settled",
    "digits_probable",
    "digits_count",
    "digits_disputed",
    "digits_boundary",
];

/// Class counts of a page's token lines, keyed by the summary's columns.
pub fn recount(toks: &[Value]) -> BTreeMap<&'static str, u64> {
    let mut c: BTreeMap<&'static str, u64> = BTreeMap::new();
    for t in toks {
        let class = t.get("class").and_then(Value::as_str).unwrap_or("");
        let digits = t.get("kind").and_then(Value::as_str) == Some("digits");
        let col = match class {
            "ruled" | "ruled_unreadable" => Some("ruled"),
            c => RECOUNTED[1..7].iter().copied().find(|x| *x == c),
        };
        if let Some(col) = col {
            *c.entry(col).or_default() += 1;
            if digits && let Some(d) = RECOUNTED[8..].iter().copied().find(|x| x.strip_prefix("digits_") == Some(col)) {
                *c.entry(d).or_default() += 1;
            }
        }
        if t.get("in_text").and_then(Value::as_bool).unwrap_or(false) {
            *c.entry("tokens").or_default() += 1;
        }
    }
    c
}

fn rewrite_summary(refdir: &Path, counts: &HashMap<String, BTreeMap<&'static str, u64>>) -> Result<String, String> {
    let path = refdir.join("summary.tsv");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
    let mut out = header.join("\t");
    out.push('\n');
    for l in lines.filter(|l| !l.is_empty()) {
        let mut cells: Vec<String> = l.split('\t').map(str::to_owned).collect();
        if let Some(c) = cells.first().and_then(|id| counts.get(id)) {
            for (i, h) in header.iter().enumerate() {
                if RECOUNTED.contains(h) && i < cells.len() {
                    cells[i] = c.get(h).copied().unwrap_or(0).to_string();
                }
            }
        }
        let _ = writeln!(out, "{}", cells.join("\t"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_put_digits_and_counts_first() {
        assert_eq!(bucket("disputed", "digits", "$12.50", false), Some(Bucket::Amounts));
        assert_eq!(bucket("count", "digits", "12/31/2025", false), Some(Bucket::Dates));
        assert_eq!(bucket("disputed", "digits", "4417123", true), Some(Bucket::Identifiers));
        assert_eq!(bucket("disputed", "digits", "12", false), Some(Bucket::Numbers));
        assert_eq!(bucket("count", "punct", "....", false), Some(Bucket::Counts));
        assert_eq!(bucket("boundary", "word", "cannot", false), Some(Bucket::Boundary));
        assert_eq!(bucket("disputed", "word", "fee", true), Some(Bucket::Presence));
        assert_eq!(bucket("disputed", "punct", ";", false), Some(Bucket::Punctuation));
        assert_eq!(bucket("disputed", "word", "Smith", false), Some(Bucket::Words));
        assert_eq!(bucket("single", "word", "x", false), Some(Bucket::Single));
        assert_eq!(bucket("settled", "digits", "1", false), None);
        assert!(Bucket::ALL.windows(2).all(|w| w[0] < w[1]));
        assert!(is_amount("1,204.00") && !is_amount("2025"));
        assert!(is_date("1/2/25") && !is_date("1.50"));
    }

    #[test]
    fn samples_are_seeded_and_bounded() {
        let v: Vec<u32> = (0..1000).collect();
        let a = sample(v.clone(), 150, 7);
        assert_eq!(a.len(), 150);
        assert_eq!(a, sample(v.clone(), 150, 7));
        assert_ne!(a, sample(v.clone(), 150, 8));
        let mut d = a.clone();
        d.sort_unstable();
        d.dedup();
        assert_eq!(d.len(), 150);
        assert_eq!(sample(vec![1, 2], 150, 7).len(), 2);
    }

    #[test]
    fn embedded_json_cannot_end_its_block() {
        let hostile = "</script><script>x()</script><!-- \u{2028}\u{2029} & >";
        let v = json!({"t": hostile});
        let e = embed_json(&v);
        assert!(!e.contains('<') && !e.contains('>') && !e.contains('&'));
        assert!(!e.contains('\u{2028}') && !e.contains('\u{2029}'));
        let back: Value = serde_json::from_str(&e).unwrap();
        assert_eq!(back["t"], hostile);
        let html = render(&v);
        assert_eq!(html.matches("</script>").count(), 2);
        assert!(!html.contains("unsafe-inline"));
        assert!(html.contains("base-uri 'none'; form-action 'none'"));
        // The script's hash is of the script as served.
        let script = inline_hash(&html, "<script>", "</script>");
        assert!(html.contains(&format!("script-src {script}")));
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

    fn file(rulings: &Value) -> Value {
        json!({"format": FORMAT, "generation": "a".repeat(64), "rulings": rulings})
    }

    fn one(action: &str) -> Value {
        json!({"page": "p", "sig": "b".repeat(32), "sig_n": 1, "cands": ["t:x", "nothing"], "action": action})
    }

    #[test]
    fn malformed_rulings_are_refused_whole() {
        let mut choose = one("choose");
        choose["choice"] = json!("t:x");
        assert_eq!(parse_rulings(&file(&json!([choose.clone(), choose.clone()]))).unwrap().rulings.len(), 1);
        let mut other = choose.clone();
        other["choice"] = json!("nothing");
        assert!(parse_rulings(&file(&json!([choose.clone(), other]))).unwrap_err().contains("says otherwise"));
        // "nothing" when it was not offered.
        let mut no_nothing = choose.clone();
        no_nothing["cands"] = json!(["t:x", "t:y"]);
        no_nothing["choice"] = json!("nothing");
        assert!(parse_rulings(&file(&json!([no_nothing]))).is_err());
        for bad in [
            json!({"page": "p"}),
            json!(1),
            {
                let mut x = choose.clone();
                x["col"] = json!(3);
                x
            },
            {
                let mut x = choose.clone();
                x["cands"] = json!([1]);
                x
            },
            {
                let mut x = choose.clone();
                x["page"] = json!("../etc");
                x
            },
            {
                let mut x = choose.clone();
                x["sig"] = json!("zz");
                x
            },
            {
                let mut x = one("other");
                x["text"] = json!("   ");
                x
            },
            {
                let mut x = one("skip");
                x["choice"] = json!("t:x");
                x
            },
            {
                let mut x = choose.clone();
                x["cands"] = json!(["t:x", "t:x"]);
                x
            },
        ] {
            assert!(parse_rulings(&file(&json!([choose.clone(), bad.clone()]))).is_err(), "{bad}");
        }
        assert!(parse_rulings(&json!({"format": "panel-rulings/1", "rulings": []})).is_err());
        assert!(parse_rulings(&json!({"format": FORMAT, "generation": "a".repeat(64), "rulings": {}})).is_err());
    }

    /// A reference folder of one page "p": token 0 unique, tokens 1 and 2 two
    /// occurrences of one signature base.
    fn reference(tag: &str, generation: &str) -> PathBuf {
        let dir = crate::testutil::temp_root(tag);
        let tok = |sig: char, n: usize, text: &str| {
            json!({"sig": sig.to_string().repeat(32), "sig_n": n, "class": "disputed", "kind": "word", "text": text,
                   "in_text": true, "line_start": false,
                   "cands": [{"val": "text", "text": text, "readers": ["vision"]}, {"val": "nothing", "text": null, "readers": ["opus"]}]})
        };
        let lines = [tok('a', 1, "one"), tok('b', 2, "two"), tok('c', 2, "two")].map(|t| t.to_string()).join("\n");
        write_private(&dir.join("p.tokens.jsonl"), lines.as_bytes()).unwrap();
        write_private(&dir.join("p.txt"), b"one two two\n").unwrap();
        write_private(&dir.join("summary.tsv"), b"page_id\ttokens\tdisputed\truled\np\t3\t3\t0\n").unwrap();
        write_private(&dir.join("generation.json"), json!({"generation": generation}).to_string().as_bytes()).unwrap();
        dir
    }

    fn rule(gen_id: &str, sig: char, n: usize, cands: &[&str]) -> Value {
        json!({"format": FORMAT, "generation": gen_id, "rulings": [
            {"page": "p", "sig": sig.to_string().repeat(32), "sig_n": n, "cands": cands, "action": "choose", "choice": "nothing"}
        ]})
    }

    fn apply(dir: &Path, v: &Value) -> Result<Applied, String> {
        let f = dir.join("rulings.json");
        std::fs::write(&f, v.to_string()).unwrap();
        apply_rulings(dir, &f)
    }

    #[test]
    fn rulings_bind_to_occurrences_not_columns() {
        let (now, then) = ("e".repeat(64), "f".repeat(64));
        let dir = reference("rulings-bind", &now);
        // Candidate order does not matter.
        let a = apply(&dir, &rule(&now, 'b', 2, &["t:two", "nothing"])).unwrap();
        assert_eq!((a.applied, a.stale, a.rebound), (1, 0, 0));
        let toks = load_tokens(&dir, "p").unwrap();
        assert_eq!((toks[1]["class"].as_str(), toks[2]["class"].as_str()), (Some("ruled"), Some("disputed")));
        assert_eq!(std::fs::read_to_string(dir.join("p.txt")).unwrap(), "one two\n");
        // Again: nothing changes, nothing is written.
        let before = std::fs::metadata(dir.join("p.tokens.jsonl")).unwrap().modified().unwrap();
        let a = apply(&dir, &rule(&now, 'b', 2, &["nothing", "t:two"])).unwrap();
        assert_eq!((a.applied, a.unchanged, a.pages), (0, 1, 0));
        assert_eq!(std::fs::metadata(dir.join("p.tokens.jsonl")).unwrap().modified().unwrap(), before);
        // From another generation: a repeated occurrence is stale, a unique
        // one is rebound.
        let a = apply(&dir, &rule(&then, 'c', 2, &["t:two", "nothing"])).unwrap();
        assert_eq!((a.applied, a.stale), (0, 1));
        let a = apply(&dir, &rule(&then, 'a', 1, &["t:one", "nothing"])).unwrap();
        assert_eq!((a.applied, a.rebound, a.stale), (1, 1, 0));
        // Other candidates: stale.
        let a = apply(&dir, &rule(&now, 'c', 2, &["t:too", "nothing"])).unwrap();
        assert_eq!((a.applied, a.stale), (0, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_failing_file_or_write_changes_nothing() {
        let now = "e".repeat(64);
        let dir = reference("rulings-fail", &now);
        let tokens = std::fs::read(dir.join("p.tokens.jsonl")).unwrap();
        // One bad ruling among good ones: refused whole.
        let mut v = rule(&now, 'a', 1, &["t:one", "nothing"]);
        v["rulings"].as_array_mut().unwrap().push(json!({"page": "p", "sig": "b".repeat(32), "sig_n": 2,
            "cands": ["t:two", "nothing"], "action": "choose", "choice": "t:other"}));
        assert!(apply(&dir, &v).unwrap_err().contains("nothing applied"));
        assert_eq!(std::fs::read(dir.join("p.tokens.jsonl")).unwrap(), tokens);
        // The summary cannot be read: no page file is replaced either.
        std::fs::remove_file(dir.join("summary.tsv")).unwrap();
        assert!(apply(&dir, &rule(&now, 'a', 1, &["t:one", "nothing"])).is_err());
        assert_eq!(std::fs::read(dir.join("p.tokens.jsonl")).unwrap(), tokens);
        let leftovers = std::fs::read_dir(&dir)
            .unwrap()
            .filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().ends_with(".part"))
            .count();
        assert_eq!(leftovers, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
