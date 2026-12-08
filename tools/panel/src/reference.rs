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
//! Vision's and PaddleOCR-VL's readings are rebuilt into geometric rows
//! junction by junction where readers of two families confirm it ([`rows`]);
//! the evidence is recomputed without the held-out reader in leave-one-out
//! runs. Vision's boxes then follow its rows. PaddleOCR-VL gets Vision's line
//! boxes only where its stored reading splits back into Vision's layout
//! blocks and a line matches one Vision line uniquely
//! ([`rows::paddle_lines`]); with Vision held out, PaddleOCR-VL is used as
//! stored (its boxes would come from Vision's text).
//!
//! `panel consensus --explain` writes nothing (the stores are opened for
//! reading only): it prints, per class and kind,
//! the reasons tokens did not settle ([`consensus::why`]), and each rule's
//! effect, measured by rerunning the cross-fitted consensus with the rule off
//! ([`consensus::Rules`]), one at a time and cumulatively.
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
//! accuracy. Vision and PaddleOCR-VL are scored twice: their readings as
//! stored, and as the consensus places them (in rows where rebuilt). The
//! second is conditional on the other readers' row evidence, and the report
//! labels it so (`rows*`).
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
//! candidates, the four reference words before and after it and its precise
//! box if it has one (`sig` adds its ordinal among the page's tokens with the
//! same hash, `sig_n` is how many there are). Rulings are bound to
//! signatures, not to column numbers ([`crate::review`]).
//!
//! Each token line also carries its location on the page ([`locate`]):
//! `loc` (`precise`, `approx` or `unknown`), `box` (its own word box,
//! precise only), `region` (its Vision line, or for an approximate token the
//! region its precise neighbours put it in), `crop` (its row and two text
//! lines above and below, [`context_crop`]) and `repeated` (its text occurs
//! more than once on the page).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use scand::correct::Aligner;
use scand::vision::Rect;
use serde_json::{Value, json};

use crate::agree;
use crate::consensus::{
    self, ALGO_VERSION, Class, FAMILIES, FAMILY_OF, Kind, LineBox, N, Options, PageConsensus, Reliability, Rules, Seq, Slot,
    Token, Val, Weights, winner_text,
};
use crate::geometry;
use crate::hand::{self, PageHw};
use crate::hash::{Fields, file_sha256};
use crate::manifest::Page;
use crate::reading::Reading;
use crate::report::READERS;
use crate::review::Bucket;
use crate::rows;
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
    /// Per reader (Vision, PaddleOCR-VL): each reading line's layout block
    /// and box, for the geometric rows ([`rows`]).
    pub line_geo: [Option<Vec<rows::LineGeo>>; N],
    /// PaddleOCR-VL's reading split into the page's blocks; and its lines
    /// with a box.
    pub paddle_mapped: bool,
    pub paddle_boxed_lines: usize,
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
    // The geometry of the image a reader read (Vision's own reading, or
    // PaddleOCR-VL's crops: of the upright copy or of the page as scanned).
    let page_of = |up: bool| -> Option<scand::vision::Page> {
        let p = if up { upright::image_path(root, &inp.page.id) } else { inp.page.png.clone() };
        let s = if up == (image == "upright") { sha.clone()? } else { file_sha256(&p)? };
        geometry::load_bound(root, &inp.page.id, up, &p, &s)
    };
    let vision_boxed = inp.readings[consensus::VISION].as_ref().and_then(|vr| {
        let up = inp.upright_used[consensus::VISION];
        let b = if up == (image == "upright") { boxed.clone()? } else { geometry::boxed(&page_of(up)?) };
        (b.reading.texts() == vr.texts() && b.reading.lines == vr.lines).then_some(b)
    });
    let mut line_geo: [Option<Vec<rows::LineGeo>>; N] = Default::default();
    line_geo[consensus::VISION] = vision_boxed.as_ref().map(geometry::Boxed::line_geo);
    let paddle = match (&inp.readings[consensus::PADDLE], &inp.raw[consensus::PADDLE]) {
        (Some(rd), Some(raw)) => page_of(inp.upright_used[consensus::PADDLE]).and_then(|p| rows::paddle_lines(raw, rd, &p)),
        _ => None,
    };
    let paddle_mapped = paddle.is_some();
    let paddle_boxed_lines = paddle.as_ref().map_or(0, |g| g.iter().filter(|x| x.bbox.is_some()).count());
    line_geo[consensus::PADDLE] = paddle;
    PageGeo {
        vision_lines: vision_boxed.as_ref().map(geometry::Boxed::line_boxes),
        boxed,
        image,
        image_sha256: sha,
        line_geo,
        paddle_mapped,
        paddle_boxed_lines,
    }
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
pub fn cross_fitted(inputs: &[PageInput], geo: &[PageGeo], folds: &[usize], without: Option<usize>, rules: Rules) -> Fitted {
    let idx: Vec<usize> = (0..inputs.len()).collect();
    let lin: Vec<Linear> = par_map(&idx, |&i, _| linear_inputs(&inputs[i], &geo[i], without, rules.rows));
    let plain_opts = Options { rules, ..Options::default() };
    let plain = par_map(&idx, |&i, al| consensus::page_geo(&lin[i].refs(), &lin[i].geo(), &plain_opts, al));
    let rel_pages: Vec<Reliability> = plain.iter().map(reliability_of).collect();
    let fw = fold_weights(&rel_pages, folds);
    let results = par_map(&idx, |&i, al| {
        let opts = Options { weights: fw[folds[i]], rules, ..Options::default() };
        consensus::page_geo(&lin[i].refs(), &lin[i].geo(), &opts, al)
    });
    Fitted { rel_pages, weights: fw, results, linear: lin }
}

/// What [`cross_fitted`] gives: the unweighted run's reliability per page,
/// the fold weights, the weighted results and the readings as placed.
#[derive(Debug, Clone)]
pub struct Fitted {
    pub rel_pages: Vec<Reliability>,
    pub weights: [Weights; FOLDS],
    pub results: Vec<PageConsensus>,
    pub linear: Vec<Linear>,
}

/// A page's readings as the consensus takes them: Vision's and
/// PaddleOCR-VL's rebuilt into geometric rows where that applies
/// ([`crate::rows`]), with the line boxes that place them.
#[derive(Debug, Clone, Default)]
pub struct Linear {
    pub readings: [Option<Reading>; N],
    pub boxes: [Option<Vec<LineBox>>; N],
    /// Per reader: rebuilt into rows (one band or more).
    pub rebuilt: [bool; N],
    /// Vision's rebuilt order: per new word its index in Vision's reading,
    /// and the new lines.
    pub vision_order: Option<(Vec<usize>, Vec<std::ops::Range<usize>>)>,
    pub stats: [rows::Stats; 2],
}

impl Linear {
    pub fn refs(&self) -> [Option<&Reading>; N] {
        std::array::from_fn(|r| self.readings[r].as_ref())
    }

    pub fn geo(&self) -> [Option<&[LineBox]>; N] {
        std::array::from_fn(|r| self.boxes[r].as_deref())
    }
}

/// The readings of a page without reader `without`, Vision's and
/// PaddleOCR-VL's in geometric rows when `rows` is on (the evidence for rows
/// is the other readers' lines, the held-out reader's excluded). PaddleOCR-VL's
/// line boxes come from matching its lines to Vision's text, so without
/// Vision it is used as stored.
pub fn linear_inputs(inp: &PageInput, geo: &PageGeo, without: Option<usize>, rows_on: bool) -> Linear {
    let mut out = Linear::default();
    for r in 0..N {
        if Some(r) != without {
            out.readings[r].clone_from(&inp.readings[r]);
        }
    }
    if without != Some(consensus::VISION) {
        out.boxes[consensus::VISION].clone_from(&geo.vision_lines);
    }
    if !rows_on {
        return out;
    }
    let evidence = rows::Bigrams::of((0..N).filter_map(|r| out.readings[r].as_ref().map(|rd| (r, rd))));
    for (k, r) in [consensus::VISION, consensus::PADDLE].into_iter().enumerate() {
        if r == consensus::PADDLE && without == Some(consensus::VISION) {
            continue;
        }
        let (Some(rd), Some(lines)) = (out.readings[r].as_ref(), geo.line_geo[r].as_ref()) else { continue };
        let lin = rows::linearise(rd, lines, &evidence);
        out.stats[k].add(&lin.stats);
        out.rebuilt[r] = lin.stats.rebuilt > 0;
        if r == consensus::VISION && out.rebuilt[r] {
            out.vision_order = Some((lin.order, lin.reading.lines.clone()));
        }
        out.boxes[r] = Some(lin.boxes);
        out.readings[r] = Some(lin.reading);
    }
    out
}

/// Vision's boxed words for locating: in the consensus's rows when Vision's
/// reading was rebuilt and is of the image the tokens are located on.
pub fn locating(inp: &PageInput, g: &PageGeo, lin: &Linear, b: &geometry::Boxed) -> geometry::Boxed {
    match &lin.vision_order {
        Some((order, lines))
            if inp.upright_used[consensus::VISION] == (g.image == "upright") && order.len() == b.reading.len() =>
        {
            b.reordered(order, lines)
        }
        _ => b.clone(),
    }
}

/// The text a token is located and scored by.
pub fn token_text(t: &Token) -> Option<&str> {
    match &t.winner {
        Val::Text(s) => Some(s),
        Val::Unreadable => Some(winner_text(&t.winner)),
        Val::Nothing => t.best_text(),
    }
}

/// How a token was located on the page ([`locate`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precision {
    /// On its own Vision word, confirmed by its neighbours.
    Precise,
    /// In the region its nearest precisely located neighbours of the same
    /// reference line put it.
    Approx,
    /// Not located: the whole page.
    #[default]
    Unknown,
}

impl Precision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Precise => "precise",
            Self::Approx => "approx",
            Self::Unknown => "unknown",
        }
    }
}

/// Where a token is on the page ([`locate`]).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Location {
    pub how: Precision,
    /// Precise only: the token's own word box.
    pub word: Option<Rect>,
    /// Precise: the token's Vision line; approximate: the region its
    /// neighbours put it in (one rectangle, or the lines of the two
    /// neighbours).
    pub region: Vec<Rect>,
    /// What a crop shows ([`context_crop`]); `None`: the whole page.
    pub crop: Option<Rect>,
    /// The token's text occurs more than once on the page (in the reference
    /// or in Vision's words).
    pub repeated: bool,
}

/// Counts of how a page's tokens were located, for the report.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LocStats {
    /// Tokens with a text to locate.
    pub tokens: usize,
    /// Paired with a Vision word by the alignment (equal or substituted).
    pub aligned: usize,
    /// Of those, what the placement alone would have boxed (a word of
    /// Vision's own, its line neither ambiguous nor moved).
    pub aligned_plain: usize,
    pub precise: usize,
    pub precise_repeated: usize,
    pub approx: usize,
    pub unknown: usize,
}

impl LocStats {
    pub fn add(&mut self, o: &Self) {
        self.tokens += o.tokens;
        self.aligned += o.aligned;
        self.aligned_plain += o.aligned_plain;
        self.precise += o.precise;
        self.precise_repeated += o.precise_repeated;
        self.approx += o.approx;
        self.unknown += o.unknown;
    }

    pub fn of(loc: &[Location], aligned: usize, aligned_plain: usize, tokens: usize) -> Self {
        let n = |h: Precision| loc.iter().filter(|l| l.how == h).count();
        Self {
            tokens,
            aligned,
            aligned_plain,
            precise: n(Precision::Precise),
            precise_repeated: loc.iter().filter(|l| l.how == Precision::Precise && l.repeated).count(),
            approx: n(Precision::Approx),
            unknown: tokens.saturating_sub(n(Precision::Precise) + n(Precision::Approx)),
        }
    }
}

/// The positions of a pattern (`None`: any one word) in `seq`, found
/// through `index` (each text's positions in `seq`).
fn occurrences(seq: &[&str], index: &HashMap<&str, Vec<usize>>, pattern: &[Option<&str>]) -> usize {
    // Anchor on the rarest fixed word of the pattern.
    let Some((at, list)) = pattern
        .iter()
        .enumerate()
        .filter_map(|(o, w)| w.map(|w| (o, index.get(w).map_or(&[][..], Vec::as_slice))))
        .min_by_key(|(_, l)| l.len())
    else {
        return 0;
    };
    list.iter()
        .filter(|&&p| {
            p >= at
                && p - at + pattern.len() <= seq.len()
                && pattern.iter().enumerate().all(|(o, w)| w.is_none_or(|w| seq[p - at + o] == w))
        })
        .count()
}

fn index_of<'a>(seq: &[&'a str]) -> HashMap<&'a str, Vec<usize>> {
    let mut m: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, w) in seq.iter().enumerate() {
        m.entry(*w).or_default().push(i);
    }
    m
}

fn union(a: &Rect, b: &Rect) -> Rect {
    let (x0, y0) = (a.x.min(b.x), a.y.min(b.y));
    let (x1, y1) = ((a.x + a.width).max(b.x + b.width), (a.y + a.height).max(b.y + b.height));
    Rect { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }
}

/// Text lines shown above and below a token's line in its crop.
pub const CONTEXT_LINES: usize = 2;

/// The crop for a located region: the whole rows of Vision lines that share
/// a row with it (full width), and the [`CONTEXT_LINES`] nearest rows of
/// lines above and below that overlap it horizontally (within twelve line
/// heights), with a margin. `lines`: every Vision line box of the page.
pub fn context_crop(lines: &[Rect], region: &[Rect]) -> Option<Rect> {
    let first = region.first()?;
    let lh = region.iter().map(|r| r.height).fold(0.0_f64, f64::max).max(8.0);
    let as_box = |r: &Rect| [r.x, r.y, r.width, r.height];
    // Lines far taller than the token's (vertical text, a logo) are no
    // reference for rows.
    let usable: Vec<&Rect> = lines.iter().filter(|l| l.height <= 4.0 * lh).collect();
    let mut row = region.iter().skip(1).fold(*first, |a, r| union(&a, r));
    let in_row: Vec<bool> = usable.iter().map(|l| region.iter().any(|r| consensus::same_row(&as_box(l), &as_box(r)))).collect();
    for (l, _) in usable.iter().zip(&in_row).filter(|(_, r)| **r) {
        row = union(&row, l);
    }
    let overlaps_x = |l: &Rect| l.x < row.x + row.width && l.x + l.width > row.x;
    let mut out = row;
    for above in [true, false] {
        let mut near: Vec<&Rect> = usable
            .iter()
            .zip(&in_row)
            .filter(|(l, r)| !**r && overlaps_x(l))
            .map(|(l, _)| *l)
            .filter(|l| {
                let c = l.y + l.height / 2.0;
                if above {
                    c < row.y && row.y - c <= 12.0 * lh
                } else {
                    c > row.y + row.height && c - (row.y + row.height) <= 12.0 * lh
                }
            })
            .collect();
        // Nearest first.
        near.sort_by(|a, b| if above { (b.y + b.height).total_cmp(&(a.y + a.height)) } else { a.y.total_cmp(&b.y) });
        let mut rows: Vec<&Rect> = Vec::new();
        let mut taken = 0;
        for l in near {
            if rows.last().is_none_or(|r| !consensus::same_row(&as_box(r), &as_box(l))) {
                if taken == CONTEXT_LINES {
                    break;
                }
                taken += 1;
            }
            rows.push(l);
            out = union(&out, l);
        }
        // Too few lines that side: a margin of the lines that are missing.
        let missing = (CONTEXT_LINES - taken) as f64 * 1.6 * lh;
        if above {
            let y0 = out.y - missing;
            out = Rect { y: y0, height: out.y + out.height - y0, ..out };
        } else {
            out.height += missing;
        }
    }
    let m = 0.6 * lh;
    Some(Rect { x: out.x - m, y: out.y - m, width: out.width + 2.0 * m, height: out.height + 2.0 * m })
}

/// Locate each token on the page by Apple Vision's words.
///
/// The reference's tokens (those with a text) are the backbone Vision's
/// words are placed on, as a reading is placed ([`consensus::place`]), once
/// with Vision's lines in its own order and once in row order
/// (`by_rows`: a table whose cells Vision reads as lines of their own,
/// column by column, aligns there). An alignment minimises edits over the
/// whole page: it pairs a token with *some* Vision word (equal or
/// substituted), and with repeated text (form blanks, repeated labels and
/// values, near-identical lines) the word it picks may be another
/// occurrence. So a pairing is only a candidate. It is *precise* only when
/// the token's neighbours confirm it (`confirm`):
///
/// - the reference tokens next to it on its reference line (tokens whose
///   winner is "nothing" and that no Vision word was paired with are passed
///   over) are paired with the Vision words next to its word in row order
///   (`row_order`), in the same order, with the same text, on the same
///   Vision line or on a Vision line sharing its row; the immediate
///   neighbour on each side that has one must confirm (the run is followed
///   outwards);
/// - a link across a Vision line boundary is weaker (the next line in row
///   order may be another column): the token's word must be on its
///   neighbour's own line when it is confirmed from one side only or is a
///   substitution, and a token whose text occurs more than once on the page
///   needs two confirming neighbours on its own Vision line;
/// - a substitution must be nearer (in edit distance) to the token's text
///   than to any other text of the line (else it may be a neighbour's word,
///   the line shifted where Vision missed the token);
/// - the token beyond each end of the run must not have a text of the run
///   (the run could slide along repeated values), and a run with two equal
///   texts side by side must be closed at both ends (the line ends, or the
///   token beyond is paired with the next word on that row);
/// - the confirmed run must occur exactly once among Vision's words in row
///   order (and at most once in Vision's own order) and exactly once in the
///   reference, the token's place holding its text if Vision read that text
///   there and any word if not.
///
/// A word confirmed in one alignment and not in the other is kept; two
/// different words confirmed for one token cancel out. The pairing must be
/// a word of Vision's own (no join). Whether the placement moved the word's
/// line or found it ambiguous does not matter: those flags are about the
/// order of whole lines, and the confirmation is about this word. What is
/// trusted is that Vision's word boxes hold Vision's word texts.
///
/// A token not precise is *approximate* when a precise token of its own
/// reference line lies before or after it: its region runs from the nearest
/// precise word before it to the nearest after it (when both are on one row
/// in that order); else from the word before it to the page's right edge
/// and from the page's left edge to the word after it, on those words'
/// lines (Vision may not have read the rest of a line). Otherwise it is
/// *unknown* (the whole page). Each location carries its crop
/// ([`context_crop`]).
///
/// Returns the locations, and how many tokens the alignment paired with a
/// word and how many of those the placement alone would have boxed.
pub fn locate(al: &mut Aligner, pc: &PageConsensus, boxed: &geometry::Boxed) -> (Vec<Location>, usize, usize) {
    let mut out = vec![Location::default(); pc.tokens.len()];
    let idx: Vec<usize> = (0..pc.tokens.len()).filter(|&i| token_text(&pc.tokens[i]).is_some()).collect();
    let seq = Seq::from_words(idx.iter().map(|&i| (token_text(&pc.tokens[i]).unwrap_or(""), pc.tokens[i].starts_line)));
    let how = consensus::Placing { hyphens: false, ..consensus::Placing::default() };
    // Per token with a text, the Vision word an alignment paired it with
    // (equal or substituted; a join is none).
    let pair = |al: &mut Aligner, b: &geometry::Boxed| {
        let p = consensus::place(al, &seq, &b.reading, &how, Some(&b.line_boxes()))?;
        let m: Vec<Option<usize>> = (0..idx.len()).map(|k| if let Slot::Tok(j) = p.at[k] { Some(j) } else { None }).collect();
        let plain = m.iter().flatten().filter(|&&j| !p.amb(j) && !p.moved(j)).count();
        Some((m, plain))
    };
    let Some((m, aligned_plain)) = pair(al, boxed) else { return (out, 0, 0) };
    let nothing: Vec<bool> = idx.iter().map(|&i| matches!(pc.tokens[i].winner, Val::Nothing)).collect();
    let aligned = m.iter().flatten().count();
    let mut precise = confirm(&seq, &nothing, &m, boxed);
    // Again with Vision's lines in row order: a table whose cells Vision
    // reads as lines of their own, column by column, aligns there. A word
    // confirmed in one alignment and not the other is kept; two different
    // words confirmed for one token cancel out.
    let rows = by_rows(boxed);
    if let Some((m2, _)) = pair(al, &rows) {
        let at: HashMap<usize, usize> = boxed.orig.iter().enumerate().map(|(j, &o)| (o, j)).collect();
        let second = confirm(&seq, &nothing, &m2, &rows);
        for (p, q) in precise.iter_mut().zip(second) {
            let q = q.and_then(|j2| at.get(&rows.orig[j2]).copied());
            *p = match (*p, q) {
                (Some(a), Some(b)) if a != b => None,
                (a, b) => a.or(b),
            };
        }
    }
    for (k, l) in finish(&seq, &nothing, &precise, boxed).into_iter().enumerate() {
        out[idx[k]] = l;
    }
    (out, aligned, aligned_plain)
}

/// Vision's words in row order (indices into `boxed`'s words) and each
/// word's position in it: Vision's lines grouped into rows top to bottom (a
/// line joins the row whose first line it shares a row with), a row's lines
/// left to right, each line's words in Vision's own order.
pub(crate) fn row_order(boxed: &geometry::Boxed) -> (Vec<usize>, Vec<usize>) {
    let n_src = boxed.src.iter().max().map_or(0, |m| m + 1);
    let mut words: Vec<Vec<usize>> = vec![Vec::new(); n_src];
    let mut bbox: Vec<Option<Rect>> = vec![None; n_src];
    for (j, &s) in boxed.src.iter().enumerate() {
        words[s].push(j);
        bbox[s] = Some(boxed.src_box[j]);
    }
    let mut lines: Vec<(usize, Rect)> = bbox.iter().enumerate().filter_map(|(s, b)| b.map(|b| (s, b))).collect();
    lines.sort_by(|a, b| (a.1.y + a.1.height / 2.0).total_cmp(&(b.1.y + b.1.height / 2.0)));
    let as_box = |r: &Rect| [r.x, r.y, r.width, r.height];
    let mut rows: Vec<Vec<(usize, Rect)>> = Vec::new();
    for l in lines {
        match rows.last_mut() {
            Some(row) if consensus::same_row(&as_box(&row[0].1), &as_box(&l.1)) => row.push(l),
            _ => rows.push(vec![l]),
        }
    }
    let mut order = Vec::with_capacity(boxed.src.len());
    for mut row in rows {
        row.sort_by(|a, b| a.1.x.total_cmp(&b.1.x));
        for (s, _) in row {
            let mut w = std::mem::take(&mut words[s]);
            w.sort_by_key(|&j| boxed.orig[j]);
            order.extend(w);
        }
    }
    let mut pos = vec![0; boxed.src.len()];
    for (p, &j) in order.iter().enumerate() {
        pos[j] = p;
    }
    (order, pos)
}

/// The Levenshtein distance between two texts, in characters.
fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let next = (diag + usize::from(ca != cb)).min(row[j] + 1).min(row[j + 1] + 1);
            diag = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[b.len()]
}

/// The same words with Vision's lines in row order ([`row_order`]), each
/// Vision line a line of its own.
fn by_rows(boxed: &geometry::Boxed) -> geometry::Boxed {
    let (order, _) = row_order(boxed);
    let mut out = geometry::Boxed { page: boxed.page, ..geometry::Boxed::default() };
    let mut start = 0;
    for (i, &j) in order.iter().enumerate() {
        if i > 0 && boxed.src[j] != boxed.src[order[i - 1]] {
            out.reading.lines.push(start..i);
            start = i;
        }
        let mut t = boxed.reading.toks[j].clone();
        t.rebuilt = false;
        out.reading.toks.push(t);
        out.word.push(boxed.word[j]);
        out.line.push(boxed.src_box[j]);
        out.orig.push(boxed.orig[j]);
        out.src.push(boxed.src[j]);
        out.src_box.push(boxed.src_box[j]);
    }
    if !order.is_empty() {
        out.reading.lines.push(start..order.len());
    }
    out.block = vec![0; out.reading.lines.len()];
    out
}

/// [`locate`] given one alignment: `seq` the reference's words, `nothing`
/// per word whether its winner is "nothing", `m` the Vision word each was
/// paired with.
pub fn locate_paired(seq: &Seq, nothing: &[bool], m: &[Option<usize>], boxed: &geometry::Boxed) -> Vec<Location> {
    finish(seq, nothing, &confirm(seq, nothing, m, boxed), boxed)
}

/// Per reference word, the Vision word its neighbours confirm (see
/// [`locate`]) for the alignment `m`.
fn confirm(seq: &Seq, nothing: &[bool], m: &[Option<usize>], boxed: &geometry::Boxed) -> Vec<Option<usize>> {
    let n = seq.len();
    let mut out = vec![None; n];
    let vtext: Vec<&str> = boxed.reading.toks.iter().map(|t| t.text.as_str()).collect();
    // Vision's words in its own order, and the reference's words that are
    // not passed over, for the uniqueness of a confirmed run.
    let mut vorig: Vec<&str> = vec![""; vtext.len()];
    for (j, &o) in boxed.orig.iter().enumerate() {
        if let Some(s) = vorig.get_mut(o) {
            *s = vtext[j];
        }
    }
    let vindex = index_of(&vorig);
    // Vision's words in row order: its lines grouped into rows (top to
    // bottom), the lines of a row left to right, each line's words in order.
    // A table row that Vision reads as one line per cell (in any order of
    // lines) is contiguous here.
    let (vrow, vrow_pos) = row_order(boxed);
    let vrow_text: Vec<&str> = vrow.iter().map(|&j| vtext[j]).collect();
    let vrow_index = index_of(&vrow_text);
    let skip = |k: usize| nothing[k] && m[k].is_none();
    let kept: Vec<usize> = (0..n).filter(|&k| !skip(k)).collect();
    let rpos: HashMap<usize, usize> = kept.iter().enumerate().map(|(a, &k)| (k, a)).collect();
    let rseq: Vec<&str> = kept.iter().map(|&k| seq.texts[k].as_str()).collect();
    let rindex = index_of(&rseq);
    let count = |ix: &HashMap<&str, Vec<usize>>, w: &str| ix.get(w).map_or(0, Vec::len);
    let same_row = |a: usize, b: usize| {
        let (la, lb) = (boxed.src_box[a], boxed.src_box[b]);
        consensus::same_row(&[la.x, la.y, la.width, la.height], &[lb.x, lb.y, lb.width, lb.height])
    };
    for k in 0..n {
        let text = seq.texts[k].as_str();
        let Some(j) = m[k] else { continue };
        let repeated = count(&rindex, text) > 1 || count(&vindex, text) > 1 || count(&vindex, vtext[j]) > 1;
        // Follow the confirmed run outwards on each side: (neighbour exists,
        // confirmed words in order from the token).
        // Per side: whether a neighbour exists, the confirmed run, whether
        // its first link crosses a Vision line boundary, and how many of its
        // links stay on the token's own Vision line.
        let side = |step: isize| -> (bool, Vec<usize>, bool, usize, usize) {
            let mut run = Vec::new();
            let (mut at, mut pj) = (k as isize, j);
            let (mut exists, mut crossed, mut same) = (false, false, 0);
            loop {
                at += step;
                if at < 0 || at as usize >= n || seq.line[at as usize] != seq.line[k] {
                    break;
                }
                let a = at as usize;
                if skip(a) {
                    continue;
                }
                exists = true;
                // The next word in row order, on the same Vision line or on
                // a line sharing its row.
                let ok = m[a].is_some_and(|ja| {
                    vrow_pos[ja] as isize == vrow_pos[pj] as isize + step
                        && vtext[ja] == seq.texts[a]
                        && (boxed.src[ja] == boxed.src[pj] || same_row(pj, ja))
                });
                if !ok {
                    break;
                }
                let ja = m[a].unwrap_or(pj);
                if run.is_empty() {
                    crossed = boxed.src[ja] != boxed.src[j];
                }
                same += usize::from(boxed.src[ja] == boxed.src[j]);
                pj = ja;
                run.push(a);
            }
            (exists, run, crossed, same, pj)
        };
        let (has_l, left, cross_l, same_l, last_l) = side(-1);
        let (has_r, right, cross_r, same_r, last_r) = side(1);
        if !(has_l || has_r) || (has_l && left.is_empty()) || (has_r && right.is_empty()) {
            continue;
        }
        // A link across a Vision line boundary is weaker evidence: the next
        // line in row order may be another column, and a word Vision missed
        // there leaves another occurrence (or another word) next in line.
        // So the token's word must be on its neighbour's own Vision line when
        // it is confirmed from one side only (the end of its reference line)
        // or is a substitution, and a repeated text needs two confirming
        // neighbours on its own Vision line.
        let centre = (vtext[j] == text).then_some(text);
        if ((left.is_empty() || centre.is_none()) && cross_r) || ((right.is_empty() || centre.is_none()) && cross_l) {
            continue;
        }
        if repeated && same_l + same_r < 2 {
            continue;
        }
        // A run that stops before its reference line ends, next to a token
        // with a text of the run, could slide by one along a row of repeated
        // values where Vision missed one of them: it does not pin the token.
        let run_texts: Vec<&str> = left.iter().chain(&right).map(|&a| seq.texts[a].as_str()).chain([text, vtext[j]]).collect();
        let beyond = |run: &[usize], step: isize| {
            let mut at = run.last().copied().unwrap_or(k) as isize;
            loop {
                at += step;
                if at < 0 || at as usize >= n || seq.line[at as usize] != seq.line[k] {
                    return None;
                }
                if !skip(at as usize) {
                    return Some(at as usize);
                }
            }
        };
        let (out_l, out_r) = (beyond(&left, -1), beyond(&right, 1));
        if [out_l, out_r].into_iter().flatten().any(|a| run_texts.contains(&seq.texts[a].as_str())) {
            continue;
        }
        // A run with two equal texts side by side (`___ ___ ___`) can sit
        // one word off inside itself, a missed word made up by a misread one:
        // each end must then be closed, the line ending there or the token
        // beyond paired with the next word in row order.
        let texts: Vec<&str> =
            left.iter().rev().chain(std::iter::once(&k)).chain(&right).map(|&a| seq.texts[a].as_str()).collect();
        if texts.windows(2).any(|w| w[0] == w[1]) {
            let closed = |out: Option<usize>, last: usize, step: isize| {
                out.is_none_or(|b| {
                    m[b].is_some_and(|jb| {
                        vrow_pos[jb] as isize == vrow_pos[last] as isize + step
                            && (boxed.src[jb] == boxed.src[last] || same_row(jb, last))
                    })
                })
            };
            if !closed(out_l, last_l, -1) || !closed(out_r, last_r, 1) {
                continue;
            }
        } // The confirmed run must be unique in Vision's words (once in row
        // order, at most once in Vision's own order) and in the reference.
        // The token's own place holds its text when Vision read that text
        // there, else any word: a substitution may be another occurrence
        // read differently, or one Vision did not read at all.
        // A substitution whose Vision word is as close to another token of
        // the line as to this one may be that token's word, the line shifted
        // by one where Vision missed this token (values repeated along a
        // row): a misread of this token must be nearer this token's text.
        if centre.is_none() {
            let same_line = |a: &usize| seq.line[*a] == seq.line[k];
            let before = (0..k).rev().take_while(same_line);
            let after = (k + 1..n).take_while(same_line);
            let own = edit_distance(vtext[j], text);
            if before.chain(after).any(|a| edit_distance(vtext[j], &seq.texts[a]) <= own) {
                continue;
            }
        }
        let vpat: Vec<Option<&str>> = left
            .iter()
            .rev()
            .map(|&a| Some(seq.texts[a].as_str()))
            .chain(std::iter::once(centre))
            .chain(right.iter().map(|&a| Some(seq.texts[a].as_str())))
            .collect();
        if occurrences(&vrow_text, &vrow_index, &vpat) != 1 || occurrences(&vorig, &vindex, &vpat) > 1 {
            continue;
        }
        // In the reference the run may have passed over tokens: match it as
        // it stands among the tokens kept (all of the run's are).
        let (lo, hi) = (left.last().copied().unwrap_or(k), right.last().copied().unwrap_or(k));
        let rpat: Vec<Option<&str>> =
            (rpos[&lo]..=rpos[&hi]).map(|a| if kept[a] == k { centre } else { Some(rseq[a]) }).collect();
        if occurrences(&rseq, &rindex, &rpat) != 1 {
            continue;
        }
        out[k] = Some(j);
    }
    out
}

/// The locations given each reference word's confirmed Vision word
/// (`precise`): precise, else approximate from the nearest precise words of
/// its line, else unknown; each with its crop.
fn finish(seq: &Seq, nothing: &[bool], precise: &[Option<usize>], boxed: &geometry::Boxed) -> Vec<Location> {
    let n = seq.len();
    let mut out = vec![Location::default(); n];
    let vtext: Vec<&str> = boxed.reading.toks.iter().map(|t| t.text.as_str()).collect();
    let vindex = index_of(&vtext);
    let rtext: Vec<&str> = (0..n).filter(|&k| !nothing[k]).map(|k| seq.texts[k].as_str()).collect();
    let rindex = index_of(&rtext);
    let count = |ix: &HashMap<&str, Vec<usize>>, w: &str| ix.get(w).map_or(0, Vec::len);
    for k in 0..n {
        let text = seq.texts[k].as_str();
        out[k].repeated = count(&rindex, text) > 1 || count(&vindex, text) > 1;
        if let Some(j) = precise[k] {
            let o = &mut out[k];
            o.how = Precision::Precise;
            o.word = Some(boxed.word[j]);
            o.region = vec![boxed.src_box[j]];
        }
    }
    let m = precise;
    // Approximate: between the nearest precise tokens of the same line.
    for k in (0..n).filter(|&k| precise[k].is_none()) {
        let near = |step: isize| -> Option<usize> {
            let mut at = k as isize;
            loop {
                at += step;
                if at < 0 || at as usize >= n || seq.line[at as usize] != seq.line[k] {
                    return None;
                }
                if precise[at as usize].is_some() {
                    return Some(at as usize);
                }
            }
        };
        let (l, r) = (near(-1).and_then(|a| m[a]), near(1).and_then(|a| m[a]));
        // The token is somewhere after the left neighbour's word (to the
        // page's edge: Vision may not have read the rest of the line) and
        // before the right one's.
        let right_edge = |a: usize| boxed.page[0].max(boxed.src_box[a].x + boxed.src_box[a].width);
        let after = |a: usize| {
            let (w, line) = (boxed.word[a], boxed.src_box[a]);
            Rect { x: w.x, y: line.y, width: (right_edge(a) - w.x).max(1.0), height: line.height }
        };
        let before = |b: usize| {
            let (w, line) = (boxed.word[b], boxed.src_box[b]);
            let x0 = line.x.min(0.0);
            Rect { x: x0, y: line.y, width: (w.x + w.width - x0).max(1.0), height: line.height }
        };
        let row = |a: usize, b: usize| {
            let (la, lb) = (boxed.src_box[a], boxed.src_box[b]);
            consensus::same_row(&[la.x, la.y, la.width, la.height], &[lb.x, lb.y, lb.width, lb.height])
        };
        let region = match (l, r) {
            (Some(a), Some(b))
                if (boxed.src[a] == boxed.src[b] && boxed.orig[a] < boxed.orig[b])
                    || (boxed.src[a] != boxed.src[b] && row(a, b) && boxed.word[a].x < boxed.word[b].x) =>
            {
                let (wa, wb) = (boxed.word[a], boxed.word[b]);
                let y = union(&boxed.src_box[a], &boxed.src_box[b]);
                vec![Rect { x: wa.x, y: y.y, width: (wb.x + wb.width - wa.x).max(1.0), height: y.height }]
            }
            (Some(a), Some(b)) => vec![after(a), before(b)],
            (Some(a), None) => vec![after(a)],
            (None, Some(b)) => vec![before(b)],
            (None, None) => continue,
        };
        let o = &mut out[k];
        o.how = Precision::Approx;
        o.region = region;
    }
    // Crops from every Vision line of the page.
    let mut lines: Vec<Rect> = Vec::new();
    let mut seen_src: Vec<bool> = vec![false; boxed.src.iter().max().map_or(0, |m| m + 1)];
    for (j, &s) in boxed.src.iter().enumerate() {
        if !seen_src[s] {
            seen_src[s] = true;
            lines.push(boxed.src_box[j]);
        }
    }
    for o in &mut out {
        o.crop = context_crop(&lines, &o.region);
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
pub fn signatures(page: &str, pc: &PageConsensus, located: &[Location]) -> Vec<(String, usize)> {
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
            f.add_str(&located.get(i).and_then(|l| l.word).map_or_else(|| "-".to_owned(), |w| rect_json(&w).to_string()));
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

/// One `tokens.jsonl` line. `loc`: how the token was located (`unknown`
/// without Vision's boxes); `box` is the token's own word box (precise
/// only), `region` the token's line (precise) or the region its neighbours
/// put it in (approximate), `crop` what a crop shows ([`context_crop`]),
/// `repeated` whether its text occurs more than once on the page.
pub fn token_json(i: usize, t: &Token, located: Option<&Location>, sig: &(String, usize)) -> Value {
    let loc = located.cloned().unwrap_or_default();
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
        "win_kind": t.win_kind.as_str(),
        "order_uncertain": t.order_uncertain,
        "exact_support": t.exact_support,
        "rebuilt_support": t.rebuilt_support,
        "bucket": crate::review::bucket_of(t).map(crate::review::Bucket::key),
        "win_key": crate::review::win_key(t),
        "why": t.why,
        "presence": is_presence(t),
        "line_start": t.starts_line,
        "share": (t.share * 1000.0).round() / 1000.0,
        "cands": cands,
        "omitted": readers_where(t, |v| v.omitted),
        "joined": readers_where(t, |v| v.join && !v.omitted),
        "ambiguous": readers_where(t, |v| v.ambiguous && !v.omitted),
        "missing": (0..N).filter(|&r| t.votes[r].is_none()).map(|r| READERS[r]).collect::<Vec<_>>(),
        "hw": readers_where(t, |v| v.hw && !v.omitted),
        "loc": loc.how.as_str(),
        "box": loc.word.as_ref().map(rect_json),
        "region": loc.region.iter().map(rect_json).collect::<Vec<_>>(),
        "crop": loc.crop.as_ref().map(rect_json),
        "repeated": loc.repeated,
    })
}

/// Token counts of a set of pages: per kind, per class; per kind, in the
/// reference text; per kind, review tokens whose winner is "nothing".
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts {
    pub classes: [[u64; NC]; 3],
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
            for x in 0..NC {
                self.classes[k][x] += o.classes[k][x];
            }
            self.in_text[k] += o.in_text[k];
            self.review_nothing[k] += o.review_nothing[k];
        }
    }

    /// Per class, all kinds.
    pub fn all(&self) -> [u64; NC] {
        std::array::from_fn(|x| (0..3).map(|k| self.classes[k][x]).sum())
    }

    pub fn in_text_all(&self) -> u64 {
        self.in_text.iter().sum()
    }
}

/// How many classes there are.
pub const NC: usize = Class::ALL.len();

/// Class counts per kind ([`Kind::ALL`] by [`Class::ALL`]).
pub fn class_counts(tokens: &[Token]) -> [[u64; NC]; 3] {
    Counts::of(tokens).classes
}

fn pct(n: u64, d: u64) -> String {
    if d == 0 { "-".into() } else { format!("{:.1}", n as f64 * 100.0 / d as f64) }
}

fn opt_pct(r: Option<f64>) -> String {
    r.map_or_else(|| "-".into(), |v| format!("{:.1}", v * 100.0))
}

/// A page's token locations.
type Located = Vec<Location>;

/// A page's leave-one-out scores (as stored; as placed, for Vision and
/// PaddleOCR-VL) and its handwriting label.
type LooPage = Option<(Score, Option<Score>, &'static str)>;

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
        let review = |c: &[u64; NC]| c[Class::Count.index()] + c[Class::Disputed.index()] + c[Class::Boundary.index()];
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
        f.add_str(&format!("{:?}", g.line_geo));
    }
    f.hex()
}

/// Tokens not settled, per class and the winner's kind: how many have each
/// blocking reason ([`consensus::why`]), and how many have it as their only
/// reason.
fn reasons_table(tokens: impl Iterator<Item = (Class, Kind, u16)>) -> String {
    /// Tokens, with each reason, with it as their only reason.
    type Row = (u64, Vec<u64>, Vec<u64>);
    let nr = consensus::why::ALL.len();
    let mut any: BTreeMap<(usize, usize), Row> = BTreeMap::new();
    for (class, kind, why) in tokens {
        if matches!(class, Class::Settled | Class::Filler) {
            continue;
        }
        let e = any.entry((class.index(), kind.index())).or_insert_with(|| (0, vec![0; nr], vec![0; nr]));
        e.0 += 1;
        for (b, (bit, _)) in consensus::why::ALL.iter().enumerate() {
            if why & bit != 0 {
                e.1[b] += 1;
                if why == *bit {
                    e.2[b] += 1;
                }
            }
        }
    }
    let mut s = String::new();
    let _ = writeln!(
        s,
        "Blocking reasons of tokens not settled, by class and the winner's kind: tokens with the reason (and with it as\n\
         their only reason). A token has every reason that applies:"
    );
    let _ = write!(s, "{:<10} {:<7} {:>7}", "class", "kind", "tokens");
    for k in 0..nr {
        let _ = write!(s, " | {k}");
    }
    let _ = writeln!(s);
    for ((c, k), (n, with, only)) in &any {
        let _ = write!(s, "{:<10} {:<7} {:>7}", Class::ALL[*c].as_str(), Kind::ALL[*k].as_str(), n);
        for b in 0..nr {
            let _ = write!(s, " | {} ({})", with[b], only[b]);
        }
        let _ = writeln!(s);
    }
    let legend: Vec<String> = consensus::why::ALL.iter().enumerate().map(|(k, (_, l))| format!("{k} = {l}")).collect();
    let _ = writeln!(s, "  reasons: {}", legend.join("; "));
    s
}

/// Where readers' "nothing" keeps a text winner from settling: per reader,
/// its "nothing" votes (not set aside) in columns whose winner is a text and
/// that a presence family's "nothing" blocks, split by the length of the
/// reader's run of such votes over consecutive columns (1, 2-5, 6 or more:
/// a long run is a region the reader dropped, not a word it judged absent),
/// and how many of those columns the reader's "nothing" alone blocks (no
/// other reader votes "nothing" there).
fn absence_table(results: &[PageConsensus]) -> String {
    let mut runs = [[0_u64; 3]; N];
    let mut alone = [0_u64; N];
    for pc in results.iter().filter(|p| !p.unaligned) {
        let blocked = |t: &Token| t.why & consensus::why::ABSENT != 0 && matches!(t.winner, Val::Text(_));
        // Only votes that counted ([`Token::effective`]): not set aside, not
        // PaddleOCR-VL's shadow of Vision's "nothing", not ambiguous.
        let says_nothing =
            |t: &Token, r: usize| t.effective & (1 << r) != 0 && t.votes[r].as_ref().is_some_and(|v| v.val == Val::Nothing);
        for r in 0..N {
            let absent = |t: &Token| says_nothing(t, r);
            let mut k = 0;
            while k < pc.tokens.len() {
                if !(blocked(&pc.tokens[k]) && absent(&pc.tokens[k])) {
                    k += 1;
                    continue;
                }
                let start = k;
                while k < pc.tokens.len() && absent(&pc.tokens[k]) && matches!(pc.tokens[k].winner, Val::Text(_)) {
                    k += 1;
                }
                let n = pc.tokens[start..k].iter().filter(|t| blocked(t)).count() as u64;
                runs[r][match k - start {
                    1 => 0,
                    2..=5 => 1,
                    _ => 2,
                }] += n;
                for t in &pc.tokens[start..k] {
                    let others = (0..N).filter(|&o| o != r).any(|o| says_nothing(t, o));
                    alone[r] += u64::from(blocked(t) && !others);
                }
            }
        }
    }
    let mut s = String::new();
    let _ = writeln!(
        s,
        "Absences: per reader, its 'nothing' votes in columns a presence family's 'nothing' keeps from settling (text\n\
         winner), by the length of the reader's run of 'nothing' over text columns; and columns where it is the only\n\
         reader with 'nothing':"
    );
    let _ = writeln!(s, "{:<8} {:>8} {:>8} {:>8} {:>8}", "reader", "run 1", "run 2-5", "run 6+", "alone");
    for r in 0..N {
        let _ = writeln!(s, "{:<8} {:>8} {:>8} {:>8} {:>8}", READERS[r], runs[r][0], runs[r][1], runs[r][2], alone[r]);
    }
    s
}

/// Settled + probable, review (count, disputed, boundary) and single tokens
/// of a set of results: all kinds, and digits (by column kind).
fn summary_counts(results: &[PageConsensus]) -> ([u64; 3], [u64; 3]) {
    let mut c = Counts::default();
    for pc in results.iter().filter(|p| !p.unaligned) {
        c.add(&Counts::of(&pc.tokens));
    }
    let sum = |row: &[u64; NC]| {
        [
            row[Class::Settled.index()] + row[Class::Probable.index()],
            row[Class::Count.index()] + row[Class::Disputed.index()] + row[Class::Boundary.index()],
            row[Class::Single.index()],
        ]
    };
    (sum(&c.all()), sum(&c.classes[Kind::Digits.index()]))
}

/// `panel consensus --explain`: what blocks tokens from settling, and each
/// rule's effect, measured by rerunning the cross-fitted consensus with the
/// rule off (one at a time, then cumulatively in [`Rules::NAMES`] order).
/// Counts only; writes nothing.
pub fn explain(run_: &Run<'_>) -> Result<String, String> {
    let t0 = std::time::Instant::now();
    let turns = upright::load(run_.root);
    let (inputs, _, _) = load_inputs(run_.store, run_.upright, run_.pages, &turns, run_.root)?;
    let inputs: Vec<PageInput> = inputs.into_iter().filter(|i| i.usable() >= 1).collect();
    let geo: Vec<PageGeo> = par_map(&inputs, |inp, _| page_geometry(inp, run_.root));
    let folds: Vec<usize> = inputs.iter().map(|i| fold_of(&i.page)).collect();
    let base = cross_fitted(&inputs, &geo, &folds, None, Rules::default());
    let mut s = String::new();
    let _ = writeln!(s, "Consensus diagnostics ({ALGO_VERSION}; counts only; no page text)\n");
    let toks = || base.results.iter().filter(|p| !p.unaligned).flat_map(|p| p.tokens.iter());
    let _ = writeln!(s, "{}", reasons_table(toks().map(|t| (t.class, t.win_kind, t.why))));
    let _ = writeln!(s, "By column kind (a column is digits when any candidate is):");
    let _ = writeln!(s, "{}", reasons_table(toks().map(|t| (t.class, t.kind, t.why))));
    let order_uncertain = toks().filter(|t| t.order_uncertain).count();
    let ou_truth = toks().filter(|t| t.order_uncertain && t.class.is_truth()).count();
    let _ = writeln!(s, "order_uncertain tokens {order_uncertain} (settled or probable {ou_truth})\n");
    let mut rs = [rows::Stats::default(); 2];
    for l in &base.linear {
        rs[0].add(&l.stats[0]);
        rs[1].add(&l.stats[1]);
    }
    for (name, st) in ["vision", "paddle"].iter().zip(&rs) {
        let _ = writeln!(
            s,
            "rows {name}: readings {} rebuilt {}; bands {} rejected {} with a joined junction {}; junctions {} joined {}; lines {} -> {}",
            st.readings, st.rebuilt, st.bands, st.rejected, st.row_bands, st.junctions, st.confirmed, st.lines_in, st.lines_out
        );
    }
    let mapped = geo.iter().filter(|g| g.paddle_mapped).count();
    let with_paddle = inputs.iter().filter(|i| i.readings[consensus::PADDLE].is_some()).count();
    let boxed_lines: usize = geo.iter().map(|g| g.paddle_boxed_lines).sum();
    let paddle_lines: usize = inputs.iter().filter_map(|i| i.readings[consensus::PADDLE].as_ref()).map(|r| r.lines.len()).sum();
    let _ = writeln!(
        s,
        "paddle mapped to Vision's blocks on {mapped} of {with_paddle} pages; lines with a box {boxed_lines} of {paddle_lines}\n"
    );
    let _ = writeln!(s, "{}", absence_table(&base.results));
    let (b_all, b_dig) = summary_counts(&base.results);
    let _ = writeln!(
        s,
        "Rule effects: totals with the rule(s) off, and the change from all rules on (truth = settled + probable;\n\
         review = count + disputed + boundary). Columns differ between runs, so these are differences of totals.\n\
         all on: truth {} review {} single {} | digits truth {} review {} single {}",
        b_all[0], b_all[1], b_all[2], b_dig[0], b_dig[1], b_dig[2]
    );
    let _ = writeln!(
        s,
        "{:<6} {:<46} {:>8} {:>8} {:>8} {:>8} | {:>8} {:>8} {:>8} {:>8}",
        "off", "rule", "truth", "d truth", "review", "d review", "dig tru", "d dig t", "dig rev", "d dig r"
    );
    let line = |s: &mut String, key: &str, label: &str, f: &Fitted| {
        let (a, d) = summary_counts(&f.results);
        let dl = |x: u64, y: u64| i128::from(x) - i128::from(y);
        let _ = writeln!(
            s,
            "{key:<6} {label:<46} {:>8} {:>+8} {:>8} {:>+8} | {:>8} {:>+8} {:>8} {:>+8}",
            a[0],
            dl(a[0], b_all[0]),
            a[1],
            dl(a[1], b_all[1]),
            d[0],
            dl(d[0], b_dig[0]),
            d[1],
            dl(d[1], b_dig[1])
        );
    };
    for (i, (key, label)) in Rules::NAMES.iter().enumerate() {
        let f = cross_fitted(&inputs, &geo, &folds, None, Rules::default().with(i, false));
        line(&mut s, key, label, &f);
        eprintln!("panel: rule {key} off done ({:.0} s)", t0.elapsed().as_secs_f64());
    }
    let _ = writeln!(s, "cumulative (rules off from the first to this one):");
    let mut rules = Rules::default();
    let mut keys = String::new();
    for (i, (key, label)) in Rules::NAMES.iter().enumerate() {
        rules = rules.with(i, false);
        keys.push_str(key);
        let f = cross_fitted(&inputs, &geo, &folds, None, rules);
        line(&mut s, &keys, label, &f);
        eprintln!("panel: rules {keys} off done ({:.0} s)", t0.elapsed().as_secs_f64());
    }
    let _ = writeln!(s, "\n{} pages; {:.0} s", inputs.len(), t0.elapsed().as_secs_f64());
    Ok(s)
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
    loc_stats: LocStats,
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

    let fitted = cross_fitted(&inputs, &geo, &folds, None, Rules::default());
    let (rel_pages, fw, results) = (&fitted.rel_pages, fitted.weights, &fitted.results);
    let mut rel = Reliability::default();
    for r in rel_pages {
        rel.add(r);
    }
    let all_weights = Weights::from_reliability(&rel);
    eprintln!("panel: cross-fitted consensus done ({:.1} s)", t0.elapsed().as_secs_f64());

    // Locate, label and write (aligned pages only).
    let keep: Vec<usize> = (0..inputs.len()).filter(|&i| !results[i].unaligned).collect();
    let unaligned = inputs.len() - keep.len();
    let built: Vec<Built<'_>> = par_map(&keep, |&i, al| {
        let (inp, pc, g) = (&inputs[i], &results[i], &geo[i]);
        let (loc, aligned, plain) = g.boxed.as_ref().map_or_else(
            || (vec![Location::default(); pc.tokens.len()], 0, 0),
            |b| locate(al, pc, &locating(inp, g, &fitted.linear[i], b)),
        );
        let with_text = pc.tokens.iter().filter(|t| token_text(t).is_some()).count();
        let loc_stats = LocStats::of(&loc, aligned, plain, with_text);
        let sigs = signatures(&inp.page.id, pc, &loc);
        Built { inp, pc, loc, loc_stats, sigs, hw: hand::page(pc, &inp.refs()), geo: g }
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
    // Vision and PaddleOCR-VL are scored as stored and in the rows the
    // consensus places them in (rebuilt with the evidence of the other eight).
    let loo: Vec<Vec<LooPage>> = (0..N)
        .map(|r| {
            let f = cross_fitted(&inputs, &geo, &folds, Some(r), Rules::default());
            let idx: Vec<usize> = (0..inputs.len()).collect();
            par_map(&idx, |&i, al| {
                let own = inputs[i].readings[r].as_ref()?;
                let pc = &f.results[i];
                if pc.unaligned || pc.tokens.is_empty() {
                    return None;
                }
                let label = hand::page(pc, &inputs[i].refs_without(r)).label;
                let refs = score::ref_toks(pc);
                let as_placed = (r == consensus::VISION || r == consensus::PADDLE).then(|| {
                    let lin = linear_inputs(&inputs[i], &geo[i], None, true);
                    let placed = lin.readings[r].as_ref().unwrap_or(own);
                    score::page(al, &refs, Some(placed))
                });
                Some((score::page(al, &refs, Some(own)), as_placed, label))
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
         agreement; two passes, a pass-1 presence conflict stays attached in pass 2; Vision's and PaddleOCR-VL's readings\n\
         rebuilt into geometric rows junction by junction, a junction joined only where readers of >= {} families\n\
         (OvisOCR2, Claude, OpenAI) confirm it and the boxes form consistent rows; each reading placed in its own order\n\
         or with its lines re-ordered on evidence only (unique exact lines of >= {} tokens, pinned in the alignment;\n\
         unique anchor words; Vision's line boxes; in pass 2 never the reader's own unsupported words); a moved or\n\
         rebuilt line's votes support content, its order is flagged (order_uncertain); lines without evidence that sit\n\
         out of order, and rebuilt lines without evidence, are ambiguous: no support, cannot settle a column; merges,\n\
         splits and line-end hyphens are joins\n\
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
        rows::CONFIRM_FAMILIES,
        consensus::EXACT_MIN_TOKENS,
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
         winner is 'nothing' are not in the text and are counted apart; filler = fill runs (form blanks, leader dots,\n\
         rules: three or more dots, underscores, dashes, =, ~ or box-drawing characters, alone or split out of a\n\
         word), kept in the text, never truth, never reviewed:"
    );
    let _ = writeln!(
        s,
        "{:<10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} | {:>9} {:>14}",
        "", "settled", "probable", "count", "disputed", "boundary", "single", "filler", "in-text", "review-nothing"
    );
    let rows = [("all", all, total.counts.in_text_all(), total.counts.review_nothing.iter().sum::<u64>())].into_iter().chain(
        Kind::ALL.iter().map(|k| {
            (k.as_str(), total.counts.classes[k.index()], total.counts.in_text[k.index()], total.counts.review_nothing[k.index()])
        }),
    );
    for (label, row, text, rn) in rows {
        let _ = writeln!(
            s,
            "{label:<10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} | {:>9} {:>14}",
            row[0], row[1], row[2], row[3], row[4], row[5], row[6], text, rn
        );
    }
    let filler_in_text: usize =
        built.iter().flat_map(|b| &b.pc.tokens).filter(|t| t.class == Class::Filler && t.in_text()).count();
    let _ = writeln!(s, "filler tokens {} (in the text {filler_in_text})", all[Class::Filler.index()]);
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
         over that consensus's settled + probable tokens; not accuracy against ground truth. Vision and PaddleOCR-VL\n\
         also as placed (`rows*`): in the geometric rows the consensus rebuilds them into. Those rows are joined only\n\
         where OvisOCR2, Claude and OpenAI readers confirm them, so a `rows*` line is conditional on the other readers'\n\
         row evidence and is not an independent measure of the reader:"
    );
    let _ = writeln!(
        s,
        "{:<12} {:>5} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8} {:>8}",
        "reader", "pages", "truth", "agr%", "digit%", "word%", "punct%", "wrong", "missed", "extra", "rev=win", "rev=oth"
    );
    let loo_line = |s: &mut String, label: &str, t: &Score| {
        let _ = writeln!(
            s,
            "{:<12} {:>5} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8} {:>8}",
            label,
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
    };
    for (r, scores) in loo.iter().enumerate() {
        let mut t = Score::default();
        let mut placed = Score::default();
        for (sc, pl, _) in scores.iter().flatten() {
            t.add(sc);
            if let Some(p) = pl {
                placed.add(p);
            }
        }
        loo_line(&mut s, READERS[r], &t);
        if placed.pages > 0 {
            loo_line(&mut s, &format!("{} rows*", READERS[r]), &placed);
        }
    }
    for (dim, key) in [("handwriting label of the other eight's consensus", 0), ("dpi band", 1)] {
        let _ = writeln!(s, "\nLeave-one-out agr% by {dim}:");
        let _ = writeln!(s, "{:<10} {}", "", READERS.map(|r| format!("{r:>8}")).join(""));
        let value = |i: usize, label: &str| if key == 0 { label.to_owned() } else { inputs[i].page.dpi_band().to_owned() };
        let mut values: Vec<String> = loo
            .iter()
            .flat_map(|scores| scores.iter().enumerate().filter_map(|(i, x)| x.as_ref().map(|(_, _, l)| value(i, l))))
            .collect();
        values.sort();
        values.dedup();
        for v in values {
            let cells = loo
                .iter()
                .map(|scores| {
                    let mut t = Score::default();
                    for (i, x) in scores.iter().enumerate() {
                        if let Some((sc, _, l)) = x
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
    let mut hw_classes = [0_u64; NC];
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

    // Review workload by bucket (dispute buckets and audit strata).
    let mut buckets = [0_usize; Bucket::ALL.len()];
    let mut review_pages = 0;
    for b in &built {
        let mut any = false;
        for t in &b.pc.tokens {
            if let Some(k) = crate::review::bucket_of(t) {
                buckets[k as usize] += 1;
                any |= !k.is_audit() && k != Bucket::Single;
            }
        }
        review_pages += usize::from(any);
    }
    let dispute = |k: &Bucket| !k.is_audit() && *k != Bucket::Single;
    let _ = writeln!(
        s,
        "\nReview workload: {} tokens need a ruling on {review_pages} pages, {} single tokens. By bucket (dispute buckets by\n\
         the winner's kind; audit strata of the truth tokens in the text); all that exist, `panel review` shows a bounded\n\
         sample (see its first screen):",
        Bucket::ALL.iter().zip(buckets).filter(|(k, _)| dispute(k)).map(|(_, n)| n).sum::<usize>(),
        buckets[Bucket::Single as usize]
    );
    for (k, n) in Bucket::ALL.iter().zip(buckets) {
        let _ = writeln!(s, "  {:<28} {n:>7}", k.label());
    }
    let toks = || built.iter().flat_map(|b| b.pc.tokens.iter());
    let _ = writeln!(s, "\n{}", reasons_table(toks().map(|t| (t.class, t.win_kind, t.why))));
    let _ = writeln!(s, "{}", absence_table(results));
    let ou = toks().filter(|t| t.order_uncertain).count();
    let ou_truth = toks().filter(|t| t.order_uncertain && t.class.is_truth()).count();
    let _ = writeln!(
        s,
        "Order uncertain (a voter's line was placed away from its own order and fewer than two character families\n\
         read the winner in their own order: the content is voted, its place follows the backbone): {ou} tokens, of\n\
         them settled or probable {ou_truth}."
    );
    let mut rs = [rows::Stats::default(); 2];
    for &i in &keep {
        rs[0].add(&fitted.linear[i].stats[0]);
        rs[1].add(&fitted.linear[i].stats[1]);
    }
    for (name, st) in ["Vision", "PaddleOCR-VL"].iter().zip(&rs) {
        let _ = writeln!(
            s,
            "Rows, {name}: readings {} of them rebuilt {}; bands {} of them rejected by their geometry {}, with a joined\n\
             \x20 junction {}; junctions {} joined {}; lines {} -> {}",
            st.readings, st.rebuilt, st.bands, st.rejected, st.row_bands, st.junctions, st.confirmed, st.lines_in, st.lines_out
        );
    }
    let with_paddle = keep.iter().filter(|&&i| inputs[i].readings[consensus::PADDLE].is_some()).count();
    let mapped = keep.iter().filter(|&&i| geo[i].paddle_mapped).count();
    let boxed_lines: usize = keep.iter().map(|&i| geo[i].paddle_boxed_lines).sum();
    let paddle_lines: usize =
        keep.iter().filter_map(|&i| inputs[i].readings[consensus::PADDLE].as_ref()).map(|r| r.lines.len()).sum();
    let _ = writeln!(
        s,
        "PaddleOCR-VL split back into Vision's blocks on {mapped} of {with_paddle} pages; lines with Vision's box\n\
         \x20 {boxed_lines} of {paddle_lines}."
    );
    let mut ls = LocStats::default();
    for b in &built {
        ls.add(&b.loc_stats);
    }
    let _ = writeln!(
        s,
        "Location on the page (tokens with a text, on pages with Vision's boxes counted, others unknown): {} tokens; the\n\
         \x20 alignment in Vision's order paired {} with a Vision word ({} of them in lines neither ambiguous nor moved,\n\
         \x20 which the earlier rule boxed); precise (confirmed by neighbours on its row, the run unique, either\n\
         \x20 alignment) {} (on a repeated text {}); approximate (from precise\n\
         \x20 neighbours of the same line) {}; unknown (whole page) {}",
        ls.tokens, ls.aligned, ls.aligned_plain, ls.precise, ls.precise_repeated, ls.approx, ls.unknown
    );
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
        "page_id\tkind\thw_grade\tdpi_band\torientation\timage\thw_label\treaders\tbackbone\ttokens\tsettled\tprobable\tcount\tdisputed\tboundary\tsingle\tfiller\truled\taccepted\tdigits_settled\tdigits_probable\tdigits_count\tdigits_disputed\tdigits_boundary\tomitted\treordered\tambiguous\tlocated\tapprox\n",
    );
    let mut hw_tsv = String::from(
        "page_id\tlabel\thw_tokens\ttext_tokens\tshare\treaders_marking\thosted_usable\tmanifest_grade\thw_settled\thw_probable\thw_count\thw_disputed\thw_boundary\n",
    );
    let written: Vec<Result<(), String>> = par_map(built, |b, _| {
        let id = &b.inp.page.id;
        write_private(&dir.join(format!("{id}.txt")), b.pc.text().as_bytes())?;
        let mut lines = String::new();
        for (i, t) in b.pc.tokens.iter().enumerate() {
            lines.push_str(&token_json(i, t, b.loc.get(i), &b.sigs[i]).to_string());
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
        let boxed = |n: usize| if b.geo.boxed.is_some() { n.to_string() } else { "-".into() };
        let _ = writeln!(
            summary,
            "{id}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t0\t0\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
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
            all[6],
            d[0],
            d[1],
            d[2],
            d[3],
            d[4],
            pc.omitted.iter().sum::<usize>(),
            if reordered.is_empty() { "-".to_owned() } else { reordered.join(",") },
            pc.ambiguous.iter().sum::<usize>(),
            boxed(b.loc_stats.precise),
            boxed(b.loc_stats.approx),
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
        let sigs = signatures("p", &pc, &vec![Location::default(); pc.tokens.len()]);
        let v = token_json(1, &pc.tokens[1], None, &sigs[1]);
        assert_eq!(v["text"], "10");
        assert_eq!(v["class"], "probable");
        assert_eq!(v["cands"][0]["readers"].as_array().unwrap().len(), 8);
        assert_eq!(v["cands"][1]["readers"][0], "vision");
        assert!(v["box"].is_null() && v["crop"].is_null());
        assert_eq!(v["loc"], "unknown");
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
        let none = |pc: &PageConsensus| vec![Location::default(); pc.tokens.len()];
        let pc = pc_of(["q x q x q"; N]);
        let sigs = signatures("p", &pc, &none(&pc));
        assert_ne!(sigs[1].0, sigs[3].0);
        assert_eq!(sigs.iter().map(|s| s.1).collect::<Vec<_>>(), [1, 1, 1, 1, 1]);
        let pc = pc_of(["a b c d e x f g h i j k l m n x o p q r s t u v w"; N]);
        let sigs = signatures("p", &pc, &none(&pc));
        assert_eq!((sigs[5].1, sigs[15].1), (1, 1));
        let same = pc_of(["k k k k k k k k k k k k"; N]);
        let sigs = signatures("p", &same, &none(&same));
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
        let a = cross_fitted(&one, &geo, &folds, Some(4), Rules::default());
        let b = cross_fitted(&two, &geo, &folds, Some(4), Rules::default());
        assert_eq!(a.results, b.results);
        assert_eq!(a.weights, b.weights);
        let seen = |f: &Fitted| f.rel_pages.iter().map(|r| r.seen).collect::<Vec<_>>();
        assert_eq!(seen(&a), seen(&b));
        // And it does change the full run.
        let full_a = cross_fitted(&one, &geo, &folds, None, Rules::default());
        let full_b = cross_fitted(&two, &geo, &folds, None, Rules::default());
        assert_ne!(full_a.results, full_b.results);
    }

    #[test]
    fn rows_evidence_does_not_see_the_held_out_reader() {
        // Vision reads a two-column table down its columns; only readers 3
        // (Claude) and 6 (OpenAI) read it across. Without reader 6, one
        // family is not enough evidence, so Vision stays in block order.
        let mut texts = ["a1 b1\na2 b2"; N];
        texts[consensus::VISION] = "a1\na2\nb1\nb2";
        texts[consensus::PADDLE] = "a1\na2\nb1\nb2";
        for r in [2, 4, 5, 7, 8] {
            texts[r] = "a1\na2\nb1\nb2";
        }
        let inp = PageInput {
            page: Page { id: "p".into(), doc_id: "p".into(), ..Page::default() },
            readings: std::array::from_fn(|r| Some(Reading::parse(texts[r]).unwrap())),
            raw: Default::default(),
            upright_used: [false; N],
            orientation: "upright".into(),
            turned: false,
        };
        let g = |block: usize, x: f64, y: f64| rows::LineGeo { block, bbox: Some([x, y, 50.0, 10.0]) };
        let mut geo = PageGeo::default();
        geo.line_geo[consensus::VISION] = Some(vec![g(0, 0.0, 0.0), g(0, 0.0, 20.0), g(1, 300.0, 0.0), g(1, 300.0, 20.0)]);
        let all = linear_inputs(&inp, &geo, None, true);
        assert!(all.rebuilt[consensus::VISION]);
        assert_eq!(all.readings[consensus::VISION].as_ref().unwrap().texts(), ["a1", "b1", "a2", "b2"]);
        let held = linear_inputs(&inp, &geo, Some(6), true);
        assert!(!held.rebuilt[consensus::VISION]);
        assert!(held.readings[6].is_none());
        // Off, nothing is rebuilt.
        assert!(!linear_inputs(&inp, &geo, None, false).rebuilt[consensus::VISION]);
    }

    #[test]
    fn paddle_is_used_as_stored_when_vision_is_held_out() {
        // Regression (review probe, geometry): PaddleOCR-VL's line boxes come
        // from matching its lines to Vision's text, so with Vision held out
        // its reading and its placement must not depend on Vision at all.
        let mut texts = ["a1 b1\na2 b2"; N];
        texts[consensus::PADDLE] = "a1\na2\nb1\nb2";
        let inp = PageInput {
            page: Page { id: "p".into(), doc_id: "p".into(), ..Page::default() },
            readings: std::array::from_fn(|r| Some(Reading::parse(texts[r]).unwrap())),
            raw: Default::default(),
            upright_used: [false; N],
            orientation: "upright".into(),
            turned: false,
        };
        let g = |block: usize, x: f64, y: f64| rows::LineGeo { block, bbox: Some([x, y, 50.0, 10.0]) };
        let mut geo = PageGeo::default();
        geo.line_geo[consensus::PADDLE] = Some(vec![g(0, 0.0, 0.0), g(0, 0.0, 20.0), g(1, 300.0, 0.0), g(1, 300.0, 20.0)]);
        let with = linear_inputs(&inp, &geo, None, true);
        assert!(with.rebuilt[consensus::PADDLE] && with.boxes[consensus::PADDLE].is_some());
        let held = linear_inputs(&inp, &geo, Some(consensus::VISION), true);
        assert!(!held.rebuilt[consensus::PADDLE] && held.boxes[consensus::PADDLE].is_none());
        assert_eq!(held.readings[consensus::PADDLE], inp.readings[consensus::PADDLE]);
        // Whatever Vision's geometry held, the held-out result is the same.
        let mut other = geo.clone();
        other.line_geo[consensus::PADDLE] = Some(vec![g(0, 0.0, 0.0), g(1, 300.0, 0.0), g(0, 0.0, 20.0), g(1, 300.0, 20.0)]);
        let a = cross_fitted(std::slice::from_ref(&inp), &[geo], &[0], Some(consensus::VISION), Rules::default());
        let b = cross_fitted(std::slice::from_ref(&inp), &[other], &[0], Some(consensus::VISION), Rules::default());
        assert_eq!(a.results[0].text(), b.results[0].text());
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
}

#[cfg(test)]
mod locate_tests;
