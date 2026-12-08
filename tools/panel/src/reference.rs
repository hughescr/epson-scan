//! `panel consensus`: the reference of every page, its files and the
//! aggregate report (see [`crate::consensus`] for the method).
//!
//! # Inputs
//!
//! The latest usable reading of each reader. For a page that the orientation
//! step classified as turned, a reader's reading of the upright copy
//! (`upright/` store) is used when it is bound to that copy (its run record
//! holds the copy's SHA-256, or, for a record written before fingerprints
//! were kept, it is not older than the copy) and can be tokenised; otherwise
//! the reader's reading of the page as scanned. A reading whose record holds
//! the SHA-256 of another image than the page's is not used. Apple Vision's
//! line boxes are used to place Vision's reading only when the geometry file
//! is bound to the image ([`geometry::load_bound`]) and its words are exactly
//! Vision's reading.
//!
//! # Weights, cross-fitted
//!
//! An unweighted run measures each reader's agreement with unanimous others
//! per page ([`Reliability`]). Pages are split into [`FOLDS`] folds by a hash
//! of their document id, and a page is judged with weights
//! ([`Weights::from_reliability`]) measured on the other folds only: no page
//! contributes to the weights that judge it, and the pages of one document
//! are in one fold.
//!
//! # Leave-one-out
//!
//! For each reader, the whole procedure without that reader: unweighted run,
//! cross-fitted weights, weighted run, handwriting label; the reader's reading
//! is then scored ([`score`]) against that consensus of the other eight. The
//! report calls this agreement with the consensus of the other eight, not
//! accuracy.
//!
//! # Outputs
//!
//! Under `reference/` (owner-only), written to a staging folder and swapped in
//! whole: `<page_id>.txt`, `<page_id>.tokens.jsonl`, `summary.tsv`,
//! `handwriting.tsv`, `report.txt` (counts only), `generation.json` (the
//! reference's generation id: a hash of [`ALGO_VERSION`], the fold count, and
//! every page's id, readings, image fingerprints and geometry used). A page
//! that could not be aligned has no files; the report counts such pages.
//! `report.txt` and `handwriting.tsv` describe the consensus as built:
//! `panel apply-rulings` updates the page files and `summary.tsv` only.
//!
//! Each token line carries a *signature*: a hash of the page id, the sorted
//! candidates, the four reference words before and after it and its box
//! (`sig` adds its ordinal among the page's tokens with the same hash, `sig_n`
//! is how many there are). Rulings are bound to signatures, not to column
//! numbers ([`crate::review`]).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use scand::correct::Aligner;
use scand::vision::Rect;
use serde_json::{Value, json};

use crate::agree;
use crate::consensus::{
    self, ALGO_VERSION, Class, FAMILIES, FAMILY_OF, Kind, LineBox, N, Options, PageConsensus, Reliability, Seq, Slot, Token, Val,
    Weights, winner_text,
};
use crate::geometry;
use crate::hand::{self, PageHw};
use crate::hash::{Fields, file_sha256};
use crate::manifest::Page;
use crate::reading::Reading;
use crate::report::READERS;
use crate::score::{self, Score};
use crate::store::{Record, Store, private_dir, random_suffix, write_private};
use crate::upright::{self, PageTurn};

/// Folds of the cross-fitted weights.
pub const FOLDS: usize = 5;

/// One page's inputs.
#[derive(Debug, Clone)]
pub struct PageInput {
    pub page: Page,
    pub readings: [Option<Reading>; N],
    /// The raw text of each reading used (for the generation id).
    pub raw: [Option<String>; N],
    /// The reading is of the upright copy.
    pub upright_used: [bool; N],
    /// The orientation class (`upright`, `90`, `180`, `270`, `unclear`, or
    /// `unknown` before `panel orient` has run).
    pub orientation: String,
    pub turned: bool,
}

impl PageInput {
    pub fn refs(&self) -> [Option<&Reading>; N] {
        std::array::from_fn(|r| self.readings[r].as_ref())
    }

    /// The readings without reader `r`.
    pub fn refs_without(&self, r: usize) -> [Option<&Reading>; N] {
        let mut x = self.refs();
        x[r] = None;
        x
    }

    pub fn usable(&self) -> usize {
        self.readings.iter().filter(|r| r.is_some()).count()
    }
}

fn mtime_secs(p: &Path) -> Option<u64> {
    let t = std::fs::metadata(p).and_then(|m| m.modified()).ok()?;
    t.duration_since(std::time::UNIX_EPOCH).ok().map(|d| d.as_secs())
}

/// Whether a run record is bound to the image `image` (SHA-256 `sha`): its
/// recorded fingerprint matches; a record without one is bound when
/// `legacy_ok` says so.
fn bound(rec: &Record, sha: impl FnOnce() -> Option<String>, legacy_ok: impl FnOnce(&Record) -> bool) -> bool {
    match &rec.image_sha256 {
        Some(h) => sha().is_some_and(|s| &s == h),
        None => legacy_ok(rec),
    }
}

fn usable_raw<'a>(
    store: &Store,
    latest: &'a HashMap<(String, String), Record>,
    page: &str,
    reader: &str,
) -> Option<(String, &'a Record)> {
    let rec = latest.get(&(page.to_owned(), reader.to_owned()))?;
    if !rec.status.usable() {
        return None;
    }
    Some((store.read_reading(reader, page)?, rec))
}

/// Load every page's inputs; `upright` is the store of the upright copies
/// (used for turned pages only) and `root` the panel folder. Returns the
/// inputs, the readings that could not be tokenised, and the readings not
/// used because they were bound to another image.
pub fn load_inputs(
    store: &Store,
    upright: Option<&Store>,
    pages: &[Page],
    turns: &HashMap<String, PageTurn, impl std::hash::BuildHasher + Sync>,
    root: &Path,
) -> Result<(Vec<PageInput>, usize, usize), String> {
    let latest = store.latest()?;
    let up_latest = match upright {
        Some(u) => u.latest()?,
        None => HashMap::new(),
    };
    let loaded: Vec<(PageInput, usize, usize)> = par_map(pages, |p, _| {
        let turn = turns.get(&p.id);
        let turned = turn.is_some_and(PageTurn::turned);
        let up_image = upright::image_path(root, &p.id);
        let up_sha = std::cell::OnceCell::new();
        let page_sha = std::cell::OnceCell::new();
        let up_mtime = mtime_secs(&up_image);
        let mut readings: [Option<Reading>; N] = Default::default();
        let mut raw: [Option<String>; N] = Default::default();
        let mut upright_used = [false; N];
        let (mut bad, mut unbound) = (0, 0);
        for (r, name) in READERS.iter().enumerate() {
            if turned
                && let Some(u) = upright
                && let Some((text, rec)) = usable_raw(u, &up_latest, &p.id, name)
            {
                let ok = bound(
                    rec,
                    || up_sha.get_or_init(|| file_sha256(&up_image)).clone(),
                    |rec| up_mtime.is_some_and(|m| rec.ts >= m),
                );
                // Unbound or untokenisable: the reading of the page as
                // scanned stands in.
                match (ok, Reading::parse(&text)) {
                    (true, Ok(rd)) => {
                        readings[r] = Some(rd);
                        raw[r] = Some(text);
                        upright_used[r] = true;
                        continue;
                    }
                    (true, Err(_)) => bad += 1,
                    (false, _) => unbound += 1,
                }
            }
            let Some((text, rec)) = usable_raw(store, &latest, &p.id, name) else { continue };
            if !bound(rec, || page_sha.get_or_init(|| file_sha256(&p.png)).clone(), |_| true) {
                unbound += 1;
                continue;
            }
            match Reading::parse(&text) {
                Ok(rd) => {
                    readings[r] = Some(rd);
                    raw[r] = Some(text);
                }
                Err(_) => bad += 1,
            }
        }
        let input = PageInput {
            page: p.clone(),
            readings,
            raw,
            upright_used,
            orientation: turn.map_or_else(|| "unknown".to_owned(), PageTurn::class),
            turned,
        };
        (input, bad, unbound)
    });
    let bad = loaded.iter().map(|l| l.1).sum();
    let unbound = loaded.iter().map(|l| l.2).sum();
    Ok((loaded.into_iter().map(|l| l.0).collect(), bad, unbound))
}

/// `f` over `items` on all cores, each thread with its own aligner; results
/// in the order of `items`.
pub fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T, &mut Aligner) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get).min(items.len().max(1));
    let mut done: Vec<(usize, R)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut al = Aligner::new();
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(i) else { break };
                        mine.push((i, f(item, &mut al)));
                    }
                    mine
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("a consensus worker panicked")).collect()
    });
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, r)| r).collect()
}

/// A page's geometry, as used.
#[derive(Debug, Clone, Default)]
pub struct PageGeo {
    /// Vision's line boxes, when they are exactly Vision's reading.
    pub vision_lines: Option<Vec<LineBox>>,
    /// Vision's words with boxes on the image the tokens are located on.
    pub boxed: Option<geometry::Boxed>,
    /// `upright` or `original`: the image the boxes (and crops) refer to.
    pub image: &'static str,
    /// The SHA-256 of that image.
    pub image_sha256: Option<String>,
}

impl PageGeo {
    /// The geometry argument of [`consensus::page_geo`], without reader
    /// `without` (if any).
    pub fn arg(&self, without: Option<usize>) -> [Option<&[LineBox]>; N] {
        let mut g: [Option<&[LineBox]>; N] = [None; N];
        if without != Some(consensus::VISION) {
            g[consensus::VISION] = self.vision_lines.as_deref();
        }
        g
    }
}

/// Which image a page's tokens are located on (and the review page shows).
pub fn image_of(inp: &PageInput, root: &Path) -> (&'static str, PathBuf) {
    if inp.turned && upright::image_path(root, &inp.page.id).is_file() {
        ("upright", upright::image_path(root, &inp.page.id))
    } else {
        ("original", inp.page.png.clone())
    }
}

/// The page's geometry, bound to its images.
pub fn page_geometry(inp: &PageInput, root: &Path) -> PageGeo {
    let (image, path) = image_of(inp, root);
    let sha = file_sha256(&path);
    let boxed = sha
        .as_deref()
        .and_then(|s| geometry::load_bound(root, &inp.page.id, image == "upright", &path, s))
        .map(|g| geometry::boxed(&g));
    // Vision's own reading: of the upright copy or of the page as scanned.
    let vision_lines = inp.readings[consensus::VISION].as_ref().and_then(|vr| {
        let up = inp.upright_used[consensus::VISION];
        let b = if up == (image == "upright") {
            boxed.clone()?
        } else {
            let p = if up { upright::image_path(root, &inp.page.id) } else { inp.page.png.clone() };
            let s = file_sha256(&p)?;
            geometry::boxed(&geometry::load_bound(root, &inp.page.id, up, &p, &s)?)
        };
        (b.reading.texts() == vr.texts() && b.reading.lines == vr.lines).then(|| b.line_boxes())
    });
    PageGeo { vision_lines, boxed, image, image_sha256: sha }
}

/// The fold of a page: a hash of its document id (its page id if it has
/// none).
pub fn fold_of(p: &Page) -> usize {
    let key = if p.doc_id.is_empty() { &p.id } else { &p.doc_id };
    let mut f = Fields::new();
    f.add_str("fold").add_str(key);
    let h = f.hex();
    (u64::from_str_radix(&h[..15], 16).unwrap_or(0) % FOLDS as u64) as usize
}

/// Per fold, weights from the reliability of the pages of the other folds.
pub fn fold_weights(rel_pages: &[Reliability], folds: &[usize]) -> [Weights; FOLDS] {
    std::array::from_fn(|f| {
        let mut r = Reliability::default();
        for (rp, _) in rel_pages.iter().zip(folds).filter(|(_, x)| **x != f) {
            r.add(rp);
        }
        Weights::from_reliability(&r)
    })
}

fn reliability_of(pc: &PageConsensus) -> Reliability {
    let mut r = Reliability::default();
    r.observe(&pc.tokens);
    r
}

/// The whole cross-fitted procedure on all pages, without reader `without`
/// if given: the unweighted run's reliability per page, the fold weights and
/// the weighted results.
pub fn cross_fitted(
    inputs: &[PageInput],
    geo: &[PageGeo],
    folds: &[usize],
    without: Option<usize>,
) -> (Vec<Reliability>, [Weights; FOLDS], Vec<PageConsensus>) {
    let idx: Vec<usize> = (0..inputs.len()).collect();
    let refs = |i: usize| without.map_or_else(|| inputs[i].refs(), |r| inputs[i].refs_without(r));
    let plain = par_map(&idx, |&i, al| consensus::page_geo(&refs(i), &geo[i].arg(without), &Options::default(), al));
    let rel_pages: Vec<Reliability> = plain.iter().map(reliability_of).collect();
    let fw = fold_weights(&rel_pages, folds);
    let results = par_map(&idx, |&i, al| {
        let opts = Options { weights: fw[folds[i]], ..Options::default() };
        consensus::page_geo(&refs(i), &geo[i].arg(without), &opts, al)
    });
    (rel_pages, fw, results)
}

/// The text a token is located and scored by.
pub fn token_text(t: &Token) -> Option<&str> {
    match &t.winner {
        Val::Text(s) => Some(s),
        Val::Unreadable => Some(winner_text(&t.winner)),
        Val::Nothing => t.best_text(),
    }
}

/// Each token's word box and line box from Vision's words, placed on the
/// tokens as a reading is placed on a backbone (re-ordered lines only on
/// evidence; joins and ambiguous lines locate nothing).
pub fn locate(al: &mut Aligner, pc: &PageConsensus, boxed: &geometry::Boxed) -> Vec<Option<(Rect, Rect)>> {
    let mut out = vec![None; pc.tokens.len()];
    let idx: Vec<usize> = (0..pc.tokens.len()).filter(|&i| token_text(&pc.tokens[i]).is_some()).collect();
    let seq = Seq::from_words(idx.iter().map(|&i| (token_text(&pc.tokens[i]).unwrap_or(""), pc.tokens[i].starts_line)));
    let geo = boxed.line_boxes();
    let Some(p) = consensus::place(al, &seq, &boxed.reading, true, false, Some(&geo)) else { return out };
    for (k, &i) in idx.iter().enumerate() {
        if let Slot::Tok(j) = p.at[k]
            && !p.amb(j)
        {
            out[i] = Some((boxed.word[j], boxed.line[j]));
        }
    }
    out
}

fn rect_json(r: &Rect) -> Value {
    json!([r.x.round(), r.y.round(), r.width.round(), r.height.round()])
}

fn readers_where(t: &Token, f: impl Fn(&consensus::Vote) -> bool) -> Vec<&'static str> {
    (0..N).filter(|&r| t.votes[r].as_ref().is_some_and(&f)).map(|r| READERS[r]).collect()
}

/// A candidate's stable key: `nothing`, `unreadable` or `t:` and the text.
pub fn val_key(v: &Val) -> String {
    match v {
        Val::Nothing => "nothing".into(),
        Val::Unreadable => "unreadable".into(),
        Val::Text(t) => format!("t:{t}"),
    }
}

/// Whether a review token is about presence: one text against "nothing" or
/// `[?]`, or a presence conflict.
pub fn is_presence(t: &Token) -> bool {
    let mut texts: Vec<&str> = t.votes.iter().flatten().filter(|v| !v.omitted).filter_map(|v| v.val.text()).collect();
    texts.sort_unstable();
    texts.dedup();
    t.presence_conflict || texts.len() <= 1
}

/// Each token's signature `(sig, sig_n)` (see the module docs).
pub fn signatures(page: &str, pc: &PageConsensus, located: &[Option<(Rect, Rect)>]) -> Vec<(String, usize)> {
    let in_text: Vec<usize> = (0..pc.tokens.len()).filter(|&i| pc.tokens[i].in_text()).collect();
    let bases: Vec<String> = pc
        .tokens
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let mut f = Fields::new();
            f.add_str("token").add_str(page);
            let mut keys: Vec<String> = t.candidates().iter().map(|(v, _)| val_key(v)).collect();
            keys.sort();
            f.add_str(&keys.len().to_string());
            for k in &keys {
                f.add_str(k);
            }
            let at = in_text.partition_point(|&j| j < i);
            let after = in_text.partition_point(|&j| j <= i);
            for &j in &in_text[at.saturating_sub(4)..at] {
                f.add_str(winner_text(&pc.tokens[j].winner));
            }
            f.add_str("|");
            for &j in &in_text[after..(after + 4).min(in_text.len())] {
                f.add_str(winner_text(&pc.tokens[j].winner));
            }
            f.add_str(&located.get(i).copied().flatten().map_or_else(|| "-".to_owned(), |(w, _)| rect_json(&w).to_string()));
            f.hex32()
        })
        .collect();
    let mut total: HashMap<&str, usize> = HashMap::new();
    for b in &bases {
        *total.entry(b).or_default() += 1;
    }
    let mut seen: HashMap<&str, usize> = HashMap::new();
    bases
        .iter()
        .map(|b| {
            let n = seen.entry(b).or_default();
            let mut f = Fields::new();
            f.add_str(b).add_str(&n.to_string());
            *n += 1;
            (f.hex32(), total[b.as_str()])
        })
        .collect()
}

/// One `tokens.jsonl` line.
pub fn token_json(i: usize, t: &Token, located: Option<&(Rect, Rect)>, sig: &(String, usize)) -> Value {
    let cands: Vec<Value> = t
        .candidates()
        .iter()
        .map(|(v, rs)| {
            json!({
                "val": match v { Val::Text(_) => "text", Val::Nothing => "nothing", Val::Unreadable => "unreadable" },
                "text": v.text(),
                "readers": rs.iter().map(|&r| READERS[r]).collect::<Vec<_>>(),
            })
        })
        .collect();
    json!({
        "col": i,
        "sig": sig.0,
        "sig_n": sig.1,
        "text": t.in_text().then(|| winner_text(&t.winner)),
        "in_text": t.in_text(),
        "winner": match &t.winner { Val::Text(_) => "text", Val::Nothing => "nothing", Val::Unreadable => "unreadable" },
        "class": t.class.as_str(),
        "kind": t.kind.as_str(),
        "presence": is_presence(t),
        "line_start": t.starts_line,
        "share": (t.share * 1000.0).round() / 1000.0,
        "cands": cands,
        "omitted": readers_where(t, |v| v.omitted),
        "joined": readers_where(t, |v| v.join && !v.omitted),
        "ambiguous": readers_where(t, |v| v.ambiguous && !v.omitted),
        "missing": (0..N).filter(|&r| t.votes[r].is_none()).map(|r| READERS[r]).collect::<Vec<_>>(),
        "hw": readers_where(t, |v| v.hw && !v.omitted),
        "box": located.map(|(w, _)| rect_json(w)),
        "line_box": located.map(|(_, l)| rect_json(l)),
    })
}

/// Token counts of a set of pages: per kind, per class; per kind, in the
/// reference text; per kind, review tokens whose winner is "nothing".
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts {
    pub classes: [[u64; 6]; 3],
    pub in_text: [u64; 3],
    pub review_nothing: [u64; 3],
}

impl Counts {
    pub fn of(tokens: &[Token]) -> Self {
        let mut c = Self::default();
        for t in tokens {
            let k = t.kind.index();
            c.classes[k][t.class.index()] += 1;
            c.in_text[k] += u64::from(t.in_text());
            c.review_nothing[k] += u64::from(t.class.needs_ruling() && !t.in_text());
        }
        c
    }

    pub fn add(&mut self, o: &Self) {
        for k in 0..3 {
            for x in 0..6 {
                self.classes[k][x] += o.classes[k][x];
            }
            self.in_text[k] += o.in_text[k];
            self.review_nothing[k] += o.review_nothing[k];
        }
    }

    /// Per class, all kinds.
    pub fn all(&self) -> [u64; 6] {
        std::array::from_fn(|x| (0..3).map(|k| self.classes[k][x]).sum())
    }

    pub fn in_text_all(&self) -> u64 {
        self.in_text.iter().sum()
    }
}

/// Class counts per kind ([`Kind::ALL`] by [`Class::ALL`]).
pub fn class_counts(tokens: &[Token]) -> [[u64; 6]; 3] {
    Counts::of(tokens).classes
}

fn pct(n: u64, d: u64) -> String {
    if d == 0 { "-".into() } else { format!("{:.1}", n as f64 * 100.0 / d as f64) }
}

fn opt_pct(r: Option<f64>) -> String {
    r.map_or_else(|| "-".into(), |v| format!("{:.1}", v * 100.0))
}

/// A page's token boxes (word, line).
type Located = Vec<Option<(Rect, Rect)>>;

/// Settings of `panel consensus`.
pub struct Run<'a> {
    pub root: &'a Path,
    pub pages: &'a [Page],
    pub store: &'a Store,
    pub upright: Option<&'a Store>,
    pub selection: Option<&'a Path>,
}

/// One group's sums for the report.
#[derive(Default, Clone)]
struct Group {
    pages: u64,
    counts: Counts,
}

impl Group {
    fn add(&mut self, c: &Counts) {
        self.pages += 1;
        self.counts.add(c);
    }

    fn line(&self, label: &str) -> String {
        let all = self.counts.all();
        let text = self.counts.in_text_all();
        let d = &self.counts.classes[Kind::Digits.index()];
        let dtext = self.counts.in_text[Kind::Digits.index()];
        let review = |c: &[u64; 6]| c[Class::Count.index()] + c[Class::Disputed.index()] + c[Class::Boundary.index()];
        format!(
            "{label:<24} {:>5} {:>8} {:>6} {:>6} {:>6} {:>8} {:>8} {:>7} | {:>7} {:>6} {:>6} {:>7}",
            self.pages,
            text,
            pct(all[Class::Settled.index()], text),
            pct(all[Class::Probable.index()], text),
            all[Class::Count.index()],
            all[Class::Disputed.index()],
            all[Class::Boundary.index()],
            all[Class::Single.index()],
            dtext,
            pct(d[Class::Settled.index()], dtext),
            pct(d[Class::Probable.index()], dtext),
            review(d),
        )
    }
}

const GROUP_HEADER: &str =
    "                         pages  in-text set%   prob%  count disputed boundary  single |  digits  set%  prob%  review";

/// No-majority columns (fewer than half the readers plus one share the top
/// value) and columns, of a set of results.
fn no_majority(results: &[PageConsensus]) -> (u64, u64) {
    let mut cols = 0;
    let mut none = 0;
    for pc in results {
        for t in &pc.tokens {
            let voters = t.votes.iter().flatten().count();
            cols += 1;
            none += u64::from(t.top < voters / 2 + 1);
        }
    }
    (none, cols)
}

/// The generation id of a set of inputs (see the module docs).
pub fn generation(inputs: &[PageInput], geo: &[PageGeo]) -> String {
    let mut f = Fields::new();
    f.add_str(ALGO_VERSION).add_str(&FOLDS.to_string());
    for (inp, g) in inputs.iter().zip(geo) {
        f.add_str(&inp.page.id).add_str(&inp.page.doc_id);
        for r in 0..N {
            f.add_str(inp.raw[r].as_deref().unwrap_or("\u{0}none")).add_str(if inp.upright_used[r] { "u" } else { "o" });
        }
        f.add_str(g.image).add_str(g.image_sha256.as_deref().unwrap_or("-"));
        let lines = g.vision_lines.as_ref().map_or_else(|| "-".to_owned(), |l| format!("{l:?}"));
        f.add_str(&lines);
        let words = g.boxed.as_ref().map_or_else(|| "-".to_owned(), |b| format!("{:?}{:?}", b.reading.texts(), b.word));
        f.add_str(&words);
    }
    f.hex()
}

/// The generation id written by the last `panel consensus` under `refdir`.
pub fn load_generation(refdir: &Path) -> Result<String, String> {
    let path = refdir.join("generation.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    v.get("generation").and_then(Value::as_str).map(str::to_owned).ok_or_else(|| format!("{}: no generation", path.display()))
}

/// Move the staging folder `stage` into place as `refdir`, removing the old
/// reference.
fn swap_in(stage: &Path, refdir: &Path) -> Result<(), String> {
    let parent = refdir.parent().ok_or("the reference has no parent folder")?;
    let old = parent.join(format!(".reference.old-{}", random_suffix()));
    let had = std::fs::symlink_metadata(refdir).is_ok();
    if had {
        std::fs::rename(refdir, &old).map_err(|e| format!("cannot move the old reference aside: {e}"))?;
    }
    if let Err(e) = std::fs::rename(stage, refdir) {
        if had {
            let _ = std::fs::rename(&old, refdir);
        }
        return Err(format!("cannot move the new reference into place: {e}"));
    }
    if had {
        std::fs::remove_dir_all(&old).map_err(|e| format!("cannot remove the old reference: {e}"))?;
    }
    Ok(())
}

/// A page's results for writing: the consensus, its boxes, signatures,
/// handwriting and geometry.
struct Built<'a> {
    inp: &'a PageInput,
    pc: &'a PageConsensus,
    loc: Located,
    sigs: Vec<(String, usize)>,
    hw: PageHw,
    geo: &'a PageGeo,
}

/// The whole `panel consensus` step: writes `reference/` and returns the
/// report text.
pub fn build(run_: &Run<'_>) -> Result<String, String> {
    let t0 = std::time::Instant::now();
    let turns = upright::load(run_.root);
    let (inputs, bad, unbound) = load_inputs(run_.store, run_.upright, run_.pages, &turns, run_.root)?;
    let inputs: Vec<PageInput> = inputs.into_iter().filter(|i| i.usable() >= 1).collect();
    let (scanned, _, _) = load_inputs(run_.store, None, run_.pages, &turns, run_.root)?;
    let scanned: Vec<PageInput> = scanned.into_iter().filter(|i| i.usable() >= 2).collect();
    let geo: Vec<PageGeo> = par_map(&inputs, |inp, _| page_geometry(inp, run_.root));
    let folds: Vec<usize> = inputs.iter().map(|i| fold_of(&i.page)).collect();
    let gen_id = generation(&inputs, &geo);
    eprintln!("panel: {} pages loaded ({:.1} s)", inputs.len(), t0.elapsed().as_secs_f64());

    // Order artefacts, on the readings as scanned (the agreement report's input).
    let old = par_map(&scanned, |inp, al| {
        let toks: Vec<Option<Vec<String>>> =
            inp.readings.iter().map(|r| r.as_ref().map(|r| r.toks.iter().map(|t| t.text.clone()).collect())).collect();
        agree::page(&toks, al)
    });
    let (old_none, old_cols) = old.iter().fold((0, 0), |a, p| (a.0 + p.all.no_majority, a.1 + p.all.columns));
    let fixed = Options { reorder: false, omissions: false, ..Options::default() };
    let measure = |o: Options| no_majority(&par_map(&scanned, |inp, al| consensus::page(&inp.refs(), &o, al)));
    let (a_none, a_cols) = measure(fixed);
    let (b_none, b_cols) = measure(Options { reorder: true, ..fixed });
    eprintln!("panel: order measures done ({:.1} s)", t0.elapsed().as_secs_f64());

    let (rel_pages, fw, results) = cross_fitted(&inputs, &geo, &folds, None);
    let mut rel = Reliability::default();
    for r in &rel_pages {
        rel.add(r);
    }
    let all_weights = Weights::from_reliability(&rel);
    eprintln!("panel: cross-fitted consensus done ({:.1} s)", t0.elapsed().as_secs_f64());

    // Locate, label and write (aligned pages only).
    let keep: Vec<usize> = (0..inputs.len()).filter(|&i| !results[i].unaligned).collect();
    let unaligned = inputs.len() - keep.len();
    let built: Vec<Built<'_>> = par_map(&keep, |&i, al| {
        let (inp, pc, g) = (&inputs[i], &results[i], &geo[i]);
        let loc = g.boxed.as_ref().map_or_else(|| vec![None; pc.tokens.len()], |b| locate(al, pc, b));
        let sigs = signatures(&inp.page.id, pc, &loc);
        Built { inp, pc, loc, sigs, hw: hand::page(pc, &inp.refs()), geo: g }
    });
    let refdir = run_.root.join("reference");
    let stage = run_.root.join(format!(".reference.staging-{}", random_suffix()));
    private_dir(&stage)?;
    let written = write_pages(&stage, &built);
    if let Err(e) = written {
        let _ = std::fs::remove_dir_all(&stage);
        return Err(e);
    }
    eprintln!("panel: reference files staged ({:.1} s)", t0.elapsed().as_secs_f64());

    // Leave-one-out: the whole procedure without each reader in turn.
    let loo: Vec<Vec<Option<(Score, &'static str)>>> = (0..N)
        .map(|r| {
            let (_, _, res) = cross_fitted(&inputs, &geo, &folds, Some(r));
            let idx: Vec<usize> = (0..inputs.len()).collect();
            par_map(&idx, |&i, al| {
                let own = inputs[i].readings[r].as_ref()?;
                let pc = &res[i];
                if pc.unaligned || pc.tokens.is_empty() {
                    return None;
                }
                let label = hand::page(pc, &inputs[i].refs_without(r)).label;
                Some((score::page(al, &score::ref_toks(pc), Some(own)), label))
            })
        })
        .collect();
    eprintln!("panel: leave-one-out done ({:.1} s)", t0.elapsed().as_secs_f64());

    // Turned pages, before and after, on matched cohorts: the same pages and,
    // per page, the same readers (those with a reading of the upright copy
    // and of the page as scanned), at least two of them.
    let scanned_by_id: HashMap<&str, &PageInput> = scanned.iter().map(|i| (i.page.id.as_str(), i)).collect();
    let mut before_inputs = Vec::new();
    let mut after_inputs = Vec::new();
    for inp in inputs.iter().filter(|i| i.turned) {
        let Some(sc) = scanned_by_id.get(inp.page.id.as_str()) else { continue };
        let both: Vec<usize> = (0..N).filter(|&r| inp.upright_used[r] && sc.readings[r].is_some()).collect();
        if both.len() < 2 {
            continue;
        }
        let pick = |src: &PageInput| {
            let mut x = src.clone();
            for r in 0..N {
                if !both.contains(&r) {
                    x.readings[r] = None;
                }
            }
            x
        };
        before_inputs.push(pick(sc));
        after_inputs.push(pick(inp));
    }
    let opts_all = Options { weights: all_weights, ..Options::default() };
    let before = (par_map(&before_inputs, |i, al| consensus::page(&i.refs(), &opts_all, al)), agree_of(&before_inputs));
    let after = (par_map(&after_inputs, |i, al| consensus::page(&i.refs(), &opts_all, al)), agree_of(&after_inputs));

    let mut s = String::new();
    let _ = writeln!(s, "Reference consensus of the nine readers (counts and rates only; no page text)\n");
    let _ = writeln!(
        s,
        "Method ({ALGO_VERSION}; generation {}): backbone = the usable hosted reading with the highest mean pairwise\n\
         agreement; two passes, a pass-1 presence conflict stays attached in pass 2; each reading placed in its own order\n\
         or with its lines re-ordered on evidence only (unique anchor words, Vision's line boxes); lines without evidence\n\
         that sit out of order are ambiguous and cannot settle a column; merges, splits and line-end hyphens are joins\n\
         (correspondence only: each vote keeps its own text); omission = whole lines inside a run of 'nothing' that\n\
         readers of >= 2 other presence families have, >= {} lines and >= {} words; weights = log-odds of agreement with\n\
         unanimous others (>= {} others, >= 2 families), per token kind, clamped {}..{}, cross-fitted over {} folds by\n\
         document; a family's weight in a column is capped at the others' total.\n\
         Classes: settled = >= 2 character families for, none against, >= 2 presence families with a word, none with\n\
         'nothing', capped share >= {:.2}, no [?]; probable = >= 2 families for, <= 1 against (characters and presence),\n\
         share > 0.5, <= 1 [?]; neither with an ambiguous dissent or a carried presence conflict; count = a count-only\n\
         variant; boundary = readers agree on the characters, differ in token boundaries; disputed = the rest, and\n\
         'nothing' winning against >= 2 readers' words; single = 'nothing' winning against one reader's word.\n\
         Families: {} (for presence PaddleOCR-VL counts as Apple Vision, and its 'nothing' where Vision has nothing is\n\
         not a vote).\n",
        &gen_id[..16],
        consensus::OMIT_LINES,
        consensus::OMIT_RUN,
        consensus::RELIABILITY_MIN_OTHERS,
        consensus::MIN_WEIGHT,
        consensus::MAX_WEIGHT,
        FOLDS,
        consensus::SETTLED_SHARE,
        FAMILIES.join(", "),
    );
    let upright_readings: usize = inputs.iter().map(|i| i.upright_used.iter().filter(|u| **u).count()).sum();
    let empty: usize = results.iter().map(|p| p.empty.iter().filter(|e| **e).count()).sum();
    let _ = writeln!(
        s,
        "pages {} with at least one usable reading; unaligned (no reference written, excluded below) {unaligned};\n\
         readings used {}; of the upright copies {upright_readings}; empty (not voters) {empty}; untokenisable {bad};\n\
         bound to another image (not used) {unbound}; pages with Vision boxes for locating {}; Vision placed by its boxes\n\
         on {} pages; built in {:.0} s\n",
        inputs.len(),
        inputs.iter().map(PageInput::usable).sum::<usize>(),
        built.iter().filter(|b| b.geo.boxed.is_some()).count(),
        keep.iter().filter(|&&i| geo[i].vision_lines.is_some()).count(),
        t0.elapsed().as_secs_f64(),
    );

    // Classes.
    let mut total = Group::default();
    let mut groups: BTreeMap<(&str, String), Group> = BTreeMap::new();
    for b in &built {
        let c = Counts::of(&b.pc.tokens);
        total.add(&c);
        for (dim, v) in [
            ("panel handwriting", b.hw.label.to_owned()),
            ("manifest handwriting", b.inp.page.handwriting.clone()),
            ("dpi", b.inp.page.dpi_band().to_owned()),
            ("orientation", b.inp.orientation.clone()),
            ("kind", b.inp.page.kind.clone()),
        ] {
            groups.entry((dim, v)).or_default().add(&c);
        }
    }
    let all = total.counts.all();
    let _ = writeln!(
        s,
        "Tokens per class. in-text = tokens whose winner is a text or [?] (in the reference text); review tokens whose\n\
         winner is 'nothing' are not in the text and are counted apart:"
    );
    let _ = writeln!(
        s,
        "{:<10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} | {:>9} {:>14}",
        "", "settled", "probable", "count", "disputed", "boundary", "single", "in-text", "review-nothing"
    );
    let rows = [("all", all, total.counts.in_text_all(), total.counts.review_nothing.iter().sum::<u64>())].into_iter().chain(
        Kind::ALL.iter().map(|k| {
            (k.as_str(), total.counts.classes[k.index()], total.counts.in_text[k.index()], total.counts.review_nothing[k.index()])
        }),
    );
    for (label, row, text, rn) in rows {
        let _ = writeln!(
            s,
            "{label:<10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} | {:>9} {:>14}",
            row[0], row[1], row[2], row[3], row[4], row[5], text, rn
        );
    }
    let mut last = "";
    for ((dim, v), g) in &groups {
        if *dim != last {
            let _ = writeln!(s, "\nBy {dim} (set% and prob% of in-text tokens):\n{GROUP_HEADER}");
            last = dim;
        }
        let _ = writeln!(s, "{}", g.line(v));
    }
    let _ = writeln!(s, "\n{}", total.line("all"));

    let _ = writeln!(
        s,
        "\nOrder artefacts (pages as scanned with >= 2 readings; a column has no majority when fewer than half its voters + 1\n\
         share its top value). The three runs make different columns, so the last line is a difference of totals, not a\n\
         count of positions changed:\n\
         \x20 panel report, one in-order centre-star alignment:          columns {old_cols:>7}  no majority {old_none:>6}\n\
         \x20 this engine, readings in their own order (no omissions):   columns {a_cols:>7}  no majority {a_none:>6}\n\
         \x20 this engine, lines re-ordered on evidence:                 columns {b_cols:>7}  no majority {b_none:>6}\n\
         \x20 => difference of no-majority totals, own order minus re-ordered: {}",
        i128::from(a_none) - i128::from(b_none)
    );

    let _ = writeln!(
        s,
        "\nPer reader (aligned pages): pages used, empty readings, placed with re-ordered lines, tokens in ambiguous lines,\n\
         omissions (backbone words, pages), too large:"
    );
    for (r, name) in READERS.iter().enumerate() {
        let used = built.iter().filter(|b| b.pc.usable[r]).count();
        let empty = built.iter().filter(|b| b.pc.empty[r]).count();
        let re = built.iter().filter(|b| b.pc.reordered[r]).count();
        let amb: usize = built.iter().map(|b| b.pc.ambiguous[r]).sum();
        let om: usize = built.iter().map(|b| b.pc.omitted[r]).sum();
        let om_pages = built.iter().filter(|b| b.pc.omitted[r] > 0).count();
        let big = built.iter().filter(|b| b.pc.too_large[r]).count();
        let _ = writeln!(
            s,
            "  {name:<8} {used:>4} pages, empty {empty:>3}, re-ordered {re:>4}, ambiguous {amb:>6}, omissions {om:>6} words on {om_pages:>3} pages, too large {big}"
        );
    }

    let _ = writeln!(
        s,
        "\nReliability (unweighted run, all pages): agreement with unanimous others, and the weight it would give, per token\n\
         kind. Each page is judged with weights from the other {} folds only (fold weights differ from these):",
        FOLDS - 1
    );
    let _ = writeln!(
        s,
        "{:<8} {:<13} {:>8} {:>7} {:>7}   {:>8} {:>7} {:>7}   {:>8} {:>7} {:>7}",
        "reader", "family", "dig seen", "agree%", "weight", "wrd seen", "agree%", "weight", "pun seen", "agree%", "weight"
    );
    for r in 0..N {
        let mut line = format!("{:<8} {:<13}", READERS[r], FAMILIES[FAMILY_OF[r]]);
        for k in Kind::ALL {
            let _ = write!(
                line,
                " {:>8} {:>7} {:>7.2}  ",
                rel.seen[r][k.index()],
                pct(rel.agree[r][k.index()], rel.seen[r][k.index()]),
                all_weights.of(r, k)
            );
        }
        let _ = writeln!(s, "{}", line.trim_end());
    }
    let spread: Vec<String> = (0..N)
        .map(|r| {
            let ws: Vec<f64> = fw.iter().map(|w| w.of(r, Kind::Digits)).collect();
            let (lo, hi) = ws.iter().fold((f64::MAX, f64::MIN), |(a, b), w| (a.min(*w), b.max(*w)));
            format!("{} {lo:.2}..{hi:.2}", READERS[r])
        })
        .collect();
    let _ = writeln!(s, "  digit weight range over the folds: {}", spread.join(", "));
    // Reliability by page class (all kinds), from the unweighted run.
    for (dim, key) in [("panel handwriting label", 0), ("dpi band", 1)] {
        let mut by: BTreeMap<String, Reliability> = BTreeMap::new();
        for b in &built {
            let i = inputs.iter().position(|x| std::ptr::eq(x, b.inp)).unwrap_or(0);
            let v = if key == 0 { b.hw.label.to_owned() } else { b.inp.page.dpi_band().to_owned() };
            by.entry(v).or_default().add(&rel_pages[i]);
        }
        let _ = writeln!(s, "\nReliability by {dim} (agree% with unanimous others, all kinds):");
        let _ = writeln!(s, "{:<10} {}", "", READERS.map(|r| format!("{r:>8}")).join(""));
        for (v, rr) in &by {
            let cells = (0..N)
                .map(|r| format!("{:>8}", pct(rr.agree[r].iter().sum(), rr.seen[r].iter().sum())))
                .collect::<Vec<_>>()
                .concat();
            let _ = writeln!(s, "{v:<10} {cells}");
        }
    }

    let _ = writeln!(
        s,
        "\nLeave-one-out: agreement of each reader with the consensus of the other eight (the whole procedure rerun without\n\
         it: weights, backbone, alignment, votes, handwriting label). agr% = the reader's word equals the consensus token,\n\
         over that consensus's settled + probable tokens; not accuracy against ground truth:"
    );
    let _ = writeln!(
        s,
        "{:<8} {:>5} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8} {:>8}",
        "reader", "pages", "truth", "agr%", "digit%", "word%", "punct%", "wrong", "missed", "extra", "rev=win", "rev=oth"
    );
    for (r, scores) in loo.iter().enumerate() {
        let mut t = Score::default();
        for (sc, _) in scores.iter().flatten() {
            t.add(sc);
        }
        let _ = writeln!(
            s,
            "{:<8} {:>5} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8} {:>8}",
            READERS[r],
            t.pages,
            t.truth_all(),
            opt_pct(t.accuracy(None)),
            opt_pct(t.accuracy(Some(Kind::Digits))),
            opt_pct(t.accuracy(Some(Kind::Word))),
            opt_pct(t.accuracy(Some(Kind::Punct))),
            t.wrong.iter().sum::<u64>(),
            t.missed.iter().sum::<u64>(),
            t.extra,
            t.review_winner,
            t.review_other,
        );
    }
    for (dim, key) in [("handwriting label of the other eight's consensus", 0), ("dpi band", 1)] {
        let _ = writeln!(s, "\nLeave-one-out agr% by {dim}:");
        let _ = writeln!(s, "{:<10} {}", "", READERS.map(|r| format!("{r:>8}")).join(""));
        let value = |i: usize, label: &str| if key == 0 { label.to_owned() } else { inputs[i].page.dpi_band().to_owned() };
        let mut values: Vec<String> = loo
            .iter()
            .flat_map(|scores| scores.iter().enumerate().filter_map(|(i, x)| x.as_ref().map(|(_, l)| value(i, l))))
            .collect();
        values.sort();
        values.dedup();
        for v in values {
            let cells = loo
                .iter()
                .map(|scores| {
                    let mut t = Score::default();
                    for (i, x) in scores.iter().enumerate() {
                        if let Some((sc, l)) = x
                            && value(i, l) == v
                        {
                            t.add(sc);
                        }
                    }
                    format!("{:>8}", opt_pct(t.accuracy(None)))
                })
                .collect::<Vec<_>>()
                .concat();
            let _ = writeln!(s, "{v:<10} {cells}");
        }
    }

    // Handwriting.
    let _ = writeln!(
        s,
        "\nHandwriting by the panel (a token is handwritten when >= {} hosted readers, and >= half of those voting, marked it):",
        hand::HW_MIN_MARKS
    );
    let mut labels: BTreeMap<&str, usize> = BTreeMap::new();
    for b in &built {
        *labels.entry(b.hw.label).or_default() += 1;
    }
    let _ = writeln!(s, "  page labels: {}", labels.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "));
    for (r, name) in READERS.iter().enumerate().skip(3) {
        let pages_marking = built.iter().filter(|b| b.hw.marked[r] > 0).count();
        let tokens: usize = built.iter().map(|b| b.hw.marked[r]).sum();
        let _ = writeln!(s, "  {name:<8} marked handwriting on {pages_marking:>3} pages, {tokens:>6} tokens");
    }
    let mut hw_classes = [0_u64; 6];
    let mut hw_total = 0;
    for b in &built {
        for (x, n) in b.hw.classes.iter().enumerate() {
            hw_classes[x] += *n as u64;
        }
        hw_total += b.hw.hw_tokens as u64;
    }
    let _ = writeln!(
        s,
        "  handwritten tokens {hw_total}: settled {}%, probable {}%, count {}, disputed {}, boundary {} (all in-text tokens: settled {}%, probable {}%)",
        pct(hw_classes[Class::Settled.index()], hw_total),
        pct(hw_classes[Class::Probable.index()], hw_total),
        hw_classes[Class::Count.index()],
        hw_classes[Class::Disputed.index()],
        hw_classes[Class::Boundary.index()],
        pct(all[Class::Settled.index()], total.counts.in_text_all()),
        pct(all[Class::Probable.index()], total.counts.in_text_all()),
    );
    let grades = ["none", "annotated", "filled_form", "handwritten_page"];
    let labels3 = ["none", "some", "mostly"];
    let pairs: Vec<(String, String)> = built.iter().map(|b| (b.hw.label.to_owned(), b.inp.page.handwriting.clone())).collect();
    let _ = writeln!(
        s,
        "\n{}",
        hand::confusion("Panel label (rows) by manifest detector grade (columns), pages:", &labels3, &grades, &pairs)
    );
    if let Some(sel) = run_.selection {
        match hand::rulings(sel, run_.pages) {
            Ok((map, total_rulings)) => {
                let mut ruled: Vec<(String, String)> = Vec::new();
                let mut proposed: Vec<(String, String)> = Vec::new();
                for b in &built {
                    if let Some((p, c)) = map.get(&b.inp.page.id) {
                        ruled.push((b.hw.label.to_owned(), c.clone()));
                        proposed.push((b.hw.label.to_owned(), p.clone()));
                    }
                }
                let _ = writeln!(
                    s,
                    "Manual handwriting rulings: {total_rulings} in all, {} on selected pages with a reference.",
                    ruled.len()
                );
                let _ = writeln!(
                    s,
                    "{}",
                    hand::confusion(
                        "Panel label (rows) by the user's corrected grade (columns), pages:",
                        &labels3,
                        &grades,
                        &ruled
                    )
                );
                let _ = writeln!(
                    s,
                    "{}",
                    hand::confusion(
                        "Panel label (rows) by the grade proposed before the ruling (columns), pages:",
                        &labels3,
                        &grades,
                        &proposed
                    )
                );
            }
            Err(e) => {
                let _ = writeln!(s, "Manual handwriting rulings: not read ({e})");
            }
        }
    }

    // Orientation.
    let mut by_class: BTreeMap<&str, usize> = BTreeMap::new();
    for i in &inputs {
        *by_class.entry(i.orientation.as_str()).or_default() += 1;
    }
    let _ = writeln!(
        s,
        "Orientation (scand's detector on Apple Vision's lines): {}",
        by_class.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", ")
    );
    let mut actions: BTreeMap<&str, usize> = BTreeMap::new();
    for t in turns.values() {
        *actions.entry(t.action.as_str()).or_default() += 1;
    }
    let _ = writeln!(s, "  detector actions: {}", actions.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "));
    let pending: [usize; N] = std::array::from_fn(|r| inputs.iter().filter(|i| i.turned && !i.upright_used[r]).count());
    let _ = writeln!(
        s,
        "  turned pages {}; readers still on the page as scanned there: {}",
        inputs.iter().filter(|i| i.turned).count(),
        (0..N).filter(|&r| pending[r] > 0).map(|r| format!("{} {}", READERS[r], pending[r])).collect::<Vec<_>>().join(", ")
    );
    let pairs_n: usize = before_inputs.iter().map(PageInput::usable).sum();
    let _ = writeln!(
        s,
        "  turned pages before (as scanned) and after (upright copies), matched: {} pages, the same {pairs_n} page-reader\n\
         \x20 pairs on both sides (readers with both readings), all-page weights:",
        before_inputs.len()
    );
    for (label, (res, ag)) in [("before", &before), ("after", &after)] {
        let mut g = Group::default();
        for pc in res {
            g.add(&Counts::of(&pc.tokens));
        }
        let _ = writeln!(
            s,
            "  {label:<7} panel report: columns {}, >=7 agree {}%, >=5 agree {}%, no majority {}",
            ag.columns,
            pct(ag.ge7, ag.columns),
            pct(ag.ge5, ag.columns),
            ag.no_majority
        );
        let _ = writeln!(s, "{}", g.line(&format!("  {label} classes")));
    }

    // Review workload by bucket.
    let mut buckets = [0_usize; crate::review::Bucket::ALL.len()];
    let mut review_pages = 0;
    for b in &built {
        let mut any = false;
        for t in &b.pc.tokens {
            let text = token_text(t).unwrap_or("");
            if let Some(k) = crate::review::bucket(t.class.as_str(), t.kind.as_str(), text, is_presence(t)) {
                buckets[k as usize] += 1;
                any |= k != crate::review::Bucket::Single;
            }
        }
        review_pages += usize::from(any);
    }
    let _ = writeln!(
        s,
        "\nReview workload: {} tokens need a ruling on {review_pages} pages, {} single tokens. By review bucket (all exist;\n\
         `panel review` shows digit and count buckets in full and samples the others):",
        buckets[..buckets.len() - 1].iter().sum::<usize>(),
        buckets[buckets.len() - 1]
    );
    for (k, n) in crate::review::Bucket::ALL.iter().zip(buckets) {
        let _ = writeln!(s, "  {:<28} {n:>7}", k.label());
    }
    write_private(&stage.join("report.txt"), s.as_bytes())?;
    let gen_json = json!({
        "generation": gen_id,
        "algorithm": ALGO_VERSION,
        "folds": FOLDS,
        "pages": built.len(),
        "unaligned": unaligned,
    });
    write_private(&stage.join("generation.json"), gen_json.to_string().as_bytes())?;
    swap_in(&stage, &refdir)?;
    Ok(s)
}

/// Write every page's files, `summary.tsv` and `handwriting.tsv` under
/// `dir`.
fn write_pages(dir: &Path, built: &[Built<'_>]) -> Result<(), String> {
    let mut summary = String::from(
        "page_id\tkind\thw_grade\tdpi_band\torientation\timage\thw_label\treaders\tbackbone\ttokens\tsettled\tprobable\tcount\tdisputed\tboundary\tsingle\truled\tdigits_settled\tdigits_probable\tdigits_count\tdigits_disputed\tdigits_boundary\tomitted\treordered\tambiguous\tlocated\n",
    );
    let mut hw_tsv = String::from(
        "page_id\tlabel\thw_tokens\ttext_tokens\tshare\treaders_marking\thosted_usable\tmanifest_grade\thw_settled\thw_probable\thw_count\thw_disputed\thw_boundary\n",
    );
    let written: Vec<Result<(), String>> = par_map(built, |b, _| {
        let id = &b.inp.page.id;
        write_private(&dir.join(format!("{id}.txt")), b.pc.text().as_bytes())?;
        let mut lines = String::new();
        for (i, t) in b.pc.tokens.iter().enumerate() {
            lines.push_str(&token_json(i, t, b.loc[i].as_ref(), &b.sigs[i]).to_string());
            lines.push('\n');
        }
        write_private(&dir.join(format!("{id}.tokens.jsonl")), lines.as_bytes())
    });
    written.into_iter().collect::<Result<Vec<()>, String>>()?;
    for b in built {
        let (inp, pc, hw) = (b.inp, b.pc, &b.hw);
        let id = &inp.page.id;
        let c = Counts::of(&pc.tokens);
        let all = c.all();
        let d = c.classes[Kind::Digits.index()];
        let used: Vec<&str> = (0..N).filter(|&r| pc.usable[r]).map(|r| READERS[r]).collect();
        let reordered: Vec<&str> = (0..N).filter(|&r| pc.reordered[r]).map(|r| READERS[r]).collect();
        let located_n = b.loc.iter().filter(|l| l.is_some()).count();
        let _ = writeln!(
            summary,
            "{id}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t0\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            inp.page.kind,
            inp.page.handwriting,
            inp.page.dpi_band(),
            inp.orientation,
            b.geo.image,
            hw.label,
            used.join(","),
            pc.backbone.map_or("-", |x| READERS[x]),
            c.in_text_all(),
            all[0],
            all[1],
            all[2],
            all[3],
            all[4],
            all[5],
            d[0],
            d[1],
            d[2],
            d[3],
            d[4],
            pc.omitted.iter().sum::<usize>(),
            if reordered.is_empty() { "-".to_owned() } else { reordered.join(",") },
            pc.ambiguous.iter().sum::<usize>(),
            if b.geo.boxed.is_some() { located_n.to_string() } else { "-".into() },
        );
        let _ = writeln!(
            hw_tsv,
            "{id}\t{}\t{}\t{}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            hw.label,
            hw.hw_tokens,
            hw.text_tokens,
            if hw.text_tokens == 0 { 0.0 } else { hw.hw_tokens as f64 / hw.text_tokens as f64 },
            hw.readers_marking,
            hw.hosted,
            inp.page.handwriting,
            hw.classes[Class::Settled.index()],
            hw.classes[Class::Probable.index()],
            hw.classes[Class::Count.index()],
            hw.classes[Class::Disputed.index()],
            hw.classes[Class::Boundary.index()],
        );
    }
    write_private(&dir.join("summary.tsv"), summary.as_bytes())?;
    write_private(&dir.join("handwriting.tsv"), hw_tsv.as_bytes())
}

fn agree_of(inputs: &[PageInput]) -> agree::Columns {
    let per = par_map(inputs, |inp, al| {
        let toks: Vec<Option<Vec<String>>> =
            inp.readings.iter().map(|r| r.as_ref().map(|r| r.toks.iter().map(|t| t.text.clone()).collect())).collect();
        agree::page(&toks, al).all
    });
    let mut c = agree::Columns::default();
    for p in &per {
        c.add(p);
    }
    c
}

/// The summary rows by page id (header-named cells).
pub fn load_summary(refdir: &Path) -> Result<Vec<HashMap<String, String>>, String> {
    let path = refdir.join("summary.tsv");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
    Ok(lines
        .filter(|l| !l.is_empty())
        .map(|l| header.iter().zip(l.split('\t')).map(|(h, v)| ((*h).to_owned(), v.to_owned())).collect())
        .collect())
}

/// The token lines of a page's `tokens.jsonl`.
pub fn load_tokens(refdir: &Path, page: &str) -> Result<Vec<Value>, String> {
    let path = refdir.join(format!("{page}.tokens.jsonl"));
    let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    text.lines()
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str(l).map_err(|e| format!("{}: {e}", path.display())))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pc_of(texts: [&str; N]) -> PageConsensus {
        let rds: [Option<Reading>; N] = std::array::from_fn(|r| Some(Reading::parse(texts[r]).unwrap()));
        let refs: [Option<&Reading>; N] = std::array::from_fn(|r| rds[r].as_ref());
        consensus::page(&refs, &Options::default(), &mut Aligner::new())
    }

    #[test]
    fn token_json_has_support_signature_and_no_box_without_geometry() {
        let mut x = ["a 10"; N];
        x[0] = "a 1O";
        let pc = pc_of(x);
        let sigs = signatures("p", &pc, &vec![None; pc.tokens.len()]);
        let v = token_json(1, &pc.tokens[1], None, &sigs[1]);
        assert_eq!(v["text"], "10");
        assert_eq!(v["class"], "probable");
        assert_eq!(v["cands"][0]["readers"].as_array().unwrap().len(), 8);
        assert_eq!(v["cands"][1]["readers"][0], "vision");
        assert!(v["box"].is_null());
        assert_eq!(v["sig"].as_str().unwrap().len(), 32);
        assert_eq!(v["sig_n"], 1);
        let c = Counts::of(&pc.tokens);
        assert_eq!(c.classes[Kind::Digits.index()][Class::Probable.index()], 1);
        assert_eq!(c.in_text_all(), 2);
    }

    #[test]
    fn repeated_tokens_have_distinct_signatures_and_a_shared_count() {
        // The same row twice: the two "x" columns share context, so their
        // signatures differ only by ordinal and both have sig_n 2.
        let pc = pc_of(["q x q x q"; N]);
        let sigs = signatures("p", &pc, &vec![None; pc.tokens.len()]);
        assert_ne!(sigs[1].0, sigs[3].0);
        assert_eq!(sigs.iter().map(|s| s.1).collect::<Vec<_>>(), [1, 1, 1, 1, 1]);
        let pc = pc_of(["a b c d e x f g h i j k l m n x o p q r s t u v w"; N]);
        let sigs = signatures("p", &pc, &vec![None; pc.tokens.len()]);
        assert_eq!((sigs[5].1, sigs[15].1), (1, 1));
        let same = pc_of(["k k k k k k k k k k k k"; N]);
        let sigs = signatures("p", &same, &vec![None; same.tokens.len()]);
        assert!(sigs[4..8].iter().all(|s| s.1 == 4));
    }

    #[test]
    fn counts_keep_nothing_winners_out_of_the_text() {
        // "fee" read by Vision and one Claude reader: 'nothing' wins and the
        // token is disputed, not in the text.
        let mut x = ["pay now"; N];
        x[0] = "pay fee now";
        x[3] = "pay fee now";
        let pc = pc_of(x);
        let c = Counts::of(&pc.tokens);
        assert_eq!(c.all()[Class::Disputed.index()], 1);
        assert_eq!((c.in_text_all(), c.review_nothing[Kind::Word.index()]), (2, 1));
    }

    #[test]
    fn upright_readings_are_used_only_when_bound_and_readable() {
        use crate::hash::sha256_hex;
        use crate::store::Status;
        let root = crate::testutil::temp_root("bind-inputs");
        let png = root.join("sel").join("t.png");
        write_private(&png, b"page bytes").unwrap();
        write_private(&upright::image_path(&root, "t"), b"upright bytes").unwrap();
        let page = Page { id: "t".into(), png: png.clone(), ..Page::default() };
        let turn = PageTurn {
            page: "t".into(),
            action: "turned".into(),
            turn: 90,
            confidence: 0.9,
            characters: 100,
            sha256: None,
            upright_sha256: None,
        };
        let turns: HashMap<String, PageTurn> = [("t".to_owned(), turn)].into_iter().collect();
        let store = Store::open(&root).unwrap();
        let up = Store::open(&root.join("upright")).unwrap();
        let put = |s: &Store, reader: &str, text: &str, sha: Option<String>| {
            s.write_reading(reader, "t", text).unwrap();
            s.append(&Record {
                page: "t".into(),
                reader: reader.into(),
                model: String::new(),
                prep: String::new(),
                requests: 1,
                duration_ms: 1,
                out_chars: 1,
                out_words: 1,
                status: Status::Ok,
                error_class: None,
                usage: None,
                image_sha256: sha,
                ts: 0,
            })
            .unwrap();
        };
        for r in ["vision", "haiku", "sonnet", "opus"] {
            put(&store, r, "as scanned", None);
        }
        // Bound to the upright copy: used.
        put(&up, "vision", "upright text", Some(sha256_hex(b"upright bytes")));
        // Bound to another image: the reading as scanned stands in.
        put(&up, "haiku", "upright text", Some(sha256_hex(b"an older copy")));
        // Bound, but cannot be tokenised: the reading as scanned stands in.
        put(&up, "sonnet", &"x".repeat(1 << 21), Some(sha256_hex(b"upright bytes")));
        // A reading of the page recorded against another image: not used.
        put(&store, "opus", "as scanned", Some(sha256_hex(b"other page")));
        let (inputs, bad, unbound) = load_inputs(&store, Some(&up), &[page], &turns, &root).unwrap();
        let i = &inputs[0];
        assert_eq!(i.upright_used[..6], [true, false, false, false, false, false]);
        let text = |r: usize| i.readings[r].as_ref().map(|x| x.texts().join(" "));
        assert_eq!(text(0).as_deref(), Some("upright text"));
        assert_eq!((text(3).as_deref(), text(4).as_deref()), (Some("as scanned"), Some("as scanned")));
        assert!(i.readings[5].is_none());
        assert_eq!((bad, unbound), (1, 2));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn leave_one_out_does_not_see_the_held_out_reader() {
        let input = |id: &str, texts: [&str; N]| PageInput {
            page: Page { id: id.into(), doc_id: id.into(), ..Page::default() },
            readings: std::array::from_fn(|r| Some(Reading::parse(texts[r]).unwrap())),
            raw: Default::default(),
            upright_used: [false; N],
            orientation: "upright".into(),
            turned: false,
        };
        let base = ["Total 10 due now\nnext line here"; N];
        let mut odd = base;
        odd[2] = "Total 1O due now";
        let pages = |held: &str| {
            let mut a = base;
            a[4] = held;
            vec![input("d1", a), input("d2", odd), input("d3", base), input("d4", a)]
        };
        let one = pages("Total 10 due now\nnext line here");
        let two = pages("Something else entirely\nwith other words 99");
        let geo = vec![PageGeo::default(); 4];
        let folds: Vec<usize> = one.iter().map(|i| fold_of(&i.page)).collect();
        let (rel_a, w_a, res_a) = cross_fitted(&one, &geo, &folds, Some(4));
        let (rel_b, w_b, res_b) = cross_fitted(&two, &geo, &folds, Some(4));
        assert_eq!(res_a, res_b);
        assert_eq!(w_a, w_b);
        assert_eq!(rel_a.iter().map(|r| r.seen).collect::<Vec<_>>(), rel_b.iter().map(|r| r.seen).collect::<Vec<_>>());
        // And it does change the full run.
        let (_, _, full_a) = cross_fitted(&one, &geo, &folds, None);
        let (_, _, full_b) = cross_fitted(&two, &geo, &folds, None);
        assert_ne!(full_a, full_b);
    }

    #[test]
    fn folds_follow_documents() {
        let page = |id: &str, doc: &str| Page { id: id.into(), doc_id: doc.into(), ..Page::default() };
        assert_eq!(fold_of(&page("a-p1", "a")), fold_of(&page("a-p2", "a")));
        let folds: std::collections::HashSet<usize> = (0..50).map(|i| fold_of(&page("x", &format!("d{i}")))).collect();
        assert_eq!(folds.len(), FOLDS);
    }

    #[test]
    fn a_page_never_weighs_itself() {
        // Reader 0 disagrees on every token of page 0 only; fold weights for
        // page 0's fold do not see it.
        let mut x = ["a 1 b 2 c 3"; N];
        x[0] = "z 9 y 8 x 7";
        let bad = pc_of(x);
        let good = pc_of(["a 1 b 2 c 3"; N]);
        let rel = [reliability_of(&bad), reliability_of(&good)];
        let fw = fold_weights(&rel, &[0, 1]);
        assert!(fw[0].of(0, Kind::Digits) > fw[1].of(0, Kind::Digits));
        assert!((fw[0].of(0, Kind::Digits) - Weights::from_reliability(&rel[1]).of(0, Kind::Digits)).abs() < 1e-12);
    }

    #[test]
    fn locate_maps_tokens_to_vision_words() {
        use scand::vision::{Line, Point, Word};
        let rect = |x: f64, y: f64| Rect { x, y, width: 40.0, height: 10.0 };
        let corners = [Point { x: 0.0, y: 0.0 }; 4];
        let line = |ws: &[(&str, f64)], y: f64| Line {
            text: ws.iter().map(|w| w.0).collect::<Vec<_>>().join(" "),
            candidates: vec![],
            bounds: Rect { x: 0.0, y, width: 300.0, height: 10.0 },
            corners,
            words: ws.iter().map(|(t, x)| Word { text: (*t).into(), bounds: rect(*x, y), corners }).collect(),
        };
        let page = scand::vision::Page { width: 400, height: 100, lines: vec![line(&[("Total", 0.0), ("$5", 50.0)], 20.0)] };
        let pc = pc_of(["Total $5"; N]);
        let loc = locate(&mut Aligner::new(), &pc, &geometry::boxed(&page));
        assert_eq!(loc[1].unwrap().0.x, 50.0);
        assert_eq!(loc[1].unwrap().1.width, 300.0);
    }

    #[test]
    fn crops_of_repeated_rows_follow_the_page_not_the_values() {
        use scand::vision::{Line, Point, Word};
        // The reference has rows "charge 20" then "charge 10"; Vision's
        // boxes list them the other way round. The values are located on
        // their own words, never swapped.
        let corners = [Point { x: 0.0, y: 0.0 }; 4];
        let line = |a: &str, b: &str, y: f64| Line {
            text: format!("{a} {b}"),
            candidates: vec![],
            bounds: Rect { x: 0.0, y, width: 300.0, height: 10.0 },
            corners,
            words: vec![
                Word { text: a.into(), bounds: Rect { x: 0.0, y, width: 40.0, height: 10.0 }, corners },
                Word { text: b.into(), bounds: Rect { x: 100.0, y, width: 40.0, height: 10.0 }, corners },
            ],
        };
        let page =
            scand::vision::Page { width: 400, height: 100, lines: vec![line("charge", "10", 20.0), line("charge", "20", 60.0)] };
        let pc = pc_of(["charge 20\ncharge 10"; N]);
        let loc = locate(&mut Aligner::new(), &pc, &geometry::boxed(&page));
        let y_of = |text: &str| {
            let i = pc.tokens.iter().position(|t| t.best_text() == Some(text)).unwrap();
            loc[i].map(|l| l.0.y)
        };
        // Either located on its own word or not located at all.
        assert!(matches!(y_of("20"), Some(60.0) | None), "{:?}", y_of("20"));
        assert!(matches!(y_of("10"), Some(20.0) | None), "{:?}", y_of("10"));
    }
}
