//! `panel draft`: would lookup-drafted speculative decoding speed up the Ovis
//! reader? Simulated offline on Ovis's own greedy tokens.
//!
//! Each round a drafter proposes up to `k` tokens from what is known before
//! the round (Ovis's tokens so far, and free text: Apple Vision's words of the
//! same page, Paddle's block texts); the engine would verify them in one step
//! of `k + 1` rows and keep the longest prefix equal to Ovis's own greedy
//! tokens plus the one token the verify step yields. Greedy output is
//! deterministic, so the accepted counts are exact ([`sim`]); only the cost is
//! modelled (the engine's measured step time per row count, [`sim::step_ms`]).
//!
//! Inputs, per page of `--pages` (`page_id<TAB>group`, as a scand run read them):
//!
//! - Ovis's tokens: `--tokens DIR` (`ovis-read --out`'s `<id>.tokens` or
//!   `<id>_jpg.tokens`, the stop token last), else re-tokenized from the run's
//!   raw Ovis reading `RUN/rd/ovis/<id>.txt` with the model's tokenizer
//!   ([`bpe`]), a stop token added; a reading on which the engine's runaway
//!   guard (span 2048) would fire is then a runaway.
//! - Vision's words: the run's final words (`RUN/json/<group>.json`) without
//!   the words the missed-words stage added and with each replacement of
//!   `RUN/logs/<group>.err` undone (its old text is Vision's), in the run's
//!   line order.
//! - Paddle's block texts: `RUN/rd/paddle/<id>.txt`, if present.
//!
//! Runaways (not stopped, or listed in `--exclude`) are kept out of the
//! headline numbers and reported apart. Only counts are written; `--per-page`
//! adds one row per page with its id, and `--by-family` a table by the part of
//! the id before `__` (synthetic pages only: their ids are family and variant).
//!
//! `--costs FILE` replaces the built-in step points with a measured table
//! ([`cost`]: plain steps, verify rounds by pages and rows, the host gap per
//! round and the extra dispatches per drafted position) in every speed-up of
//! the report (a page count the table does not cover prints `-`), and adds a
//! section on [`FOCUS`] at k = 2, 3, 4 with the share of each cost part.
//!
//! `--dump-drafts DIR` writes no report: for [`FOCUS`] at k = 2, 3, 4 it
//! dumps the draft for every position of every page (runaways included) to
//! `DIR/drafts-k<k>.txt`, which `ovis-read --spec-drafts` replays in the
//! engine's verify rounds ([`dump_drafts`]). It also runs the engine's own
//! drafter (`lookup_draft::live::Page`, what `ovis-serve` runs while it
//! decodes) round by round on every page and counts the round starts where
//! its proposal differs from the dump (none expected). `--dump-hints DIR`
//! with it writes each page's hint text, as the engine's drafter takes it,
//! to `DIR/<page id>.txt` (a private folder; page text), for `ovis-read
//! --spec-live --hints DIR`.
//!
//! The drafters are the `lookup-draft` crate's (`engine/lookup-draft`),
//! shared with the Ovis engine.

pub mod cost;
pub mod sim;

pub use lookup_draft::bpe;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use bpe::{Bpe, Cache};
use cost::Measured;
use sim::{
    CharSource, Cost, Kind, PageRun, Pick, Points, Policy, Prepared, Sources, Stats, TokSource, batch_cost, break_even, lcp,
    simulate,
};

use crate::detect::table_flags;
use crate::paired::{Repl, json_pages, parse_summaries};
use crate::periodic::{STOP, fires_at};

/// Fixed draft lengths simulated.
pub const KS: [usize; 5] = [3, 4, 7, 8, 15];
/// Pages decoded together.
pub const PS: [usize; 4] = [1, 2, 4, 8];
/// The engine's runaway guard span.
const GUARD_SPAN: usize = 2048;
/// The drafter and draft lengths of the measured-cost section (`--costs`).
pub const FOCUS: &str = "combined c=4 m=2 no-markup";
pub const FOCUS_KS: [usize; 3] = [2, 3, 4];

/// Token sources of a page: Vision's words by line, on one line, each word
/// alone; Paddle's text.
pub const VIS_LINES: usize = 0;
pub const VIS_ONELINE: usize = 1;
pub const VIS_BARE: usize = 2;
pub const PADDLE_TOK: usize = 3;
/// Text sources of a page: Vision's words, Paddle's text.
pub const VIS_TEXT: usize = 0;
pub const PADDLE_TEXT: usize = 1;

/// Token classes.
const CONTENT: u8 = 0;
const MARKUP: u8 = 1;
const SPACE: u8 = 2;
const SPECIAL: u8 = 3;

#[derive(Debug, Clone)]
pub struct Options {
    pub pages: PathBuf,
    pub run: PathBuf,
    pub tokens: Option<PathBuf>,
    pub tokenizer: PathBuf,
    pub exclude: Option<PathBuf>,
    pub by_family: bool,
    /// A measured cost table ([`cost`]) instead of the built-in step points.
    pub costs: Option<PathBuf>,
}

/// One page, ready to simulate. Page text: its [`Debug`] form shows only
/// its id and counts.
#[derive(Clone, Default)]
pub struct Page {
    pub id: String,
    pub prepared: Prepared,
    /// Vision's lines joined with newlines: the text source [`VIS_TEXT`],
    /// and the engine drafter's hint.
    pub hint: String,
    pub runaway: bool,
    pub vision: bool,
    pub paddle: bool,
    pub class: Vec<u8>,
    /// Tokens mode: of the engine's tokens (stop excluded), how many the
    /// re-encoding of their decoded text also has (same byte span), and how many.
    pub retok: Option<(usize, usize)>,
    /// Tokens mode: the decoded ids equal the run's raw Ovis reading.
    pub dump: Option<bool>,
}

impl std::fmt::Debug for Page {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Page {{ id: {:?}, prepared: {:?}, hint: {} bytes, runaway: {}, vision: {}, paddle: {}, retok: {:?}, dump: {:?} }}",
            self.id,
            self.prepared,
            self.hint.len(),
            self.runaway,
            self.vision,
            self.paddle,
            self.retok,
            self.dump
        )
    }
}

impl Page {
    fn family(&self) -> &str {
        self.id.split_once("__").map_or(self.id.as_str(), |(f, _)| f)
    }
}

/// Vision's words by line: the run's final words without the added ones,
/// each replacement undone (`repls` number the words that were not added).
pub fn vision_lines(lines: &[Vec<(String, bool)>], repls: &[Repl]) -> Vec<String> {
    let old: HashMap<usize, &str> = repls.iter().map(|r| (r.word, r.old.as_str())).collect();
    let mut n = 0;
    let mut out = Vec::new();
    for line in lines {
        let mut words: Vec<&str> = Vec::new();
        for (text, added) in line {
            if *added {
                continue;
            }
            words.push(old.get(&n).copied().unwrap_or(text.as_str()));
            n += 1;
        }
        if !words.is_empty() {
            out.push(words.join(" "));
        }
    }
    out
}

/// Per token: content, markup (only HTML tag bytes and whitespace), whitespace, or special.
pub fn classes(bpe: &Bpe, t: &[u32]) -> Vec<u8> {
    let text = bpe.decode(t);
    let mut mask = vec![false; text.len()];
    let mut i = 0;
    while i < text.len() {
        if text[i] == b'<'
            && text.get(i + 1).is_some_and(|&b| b.is_ascii_alphabetic() || b == b'/' || b == b'!')
            && let Some(e) = text[i..].iter().position(|&b| b == b'>')
        {
            mask[i..=i + e].fill(true);
            i += e + 1;
            continue;
        }
        i += 1;
    }
    let ws = |b: u8| matches!(b, b' ' | b'\n' | b'\t' | b'\r');
    let mut off = 0;
    t.iter()
        .map(|&id| {
            let b = bpe.token(id);
            let r = off..off + b.len();
            off += b.len();
            if STOP.contains(&i64::from(id)) {
                SPECIAL
            } else if b.iter().all(|&x| ws(x)) {
                SPACE
            } else if r.clone().all(|j| mask[j] || ws(text[j])) {
                MARKUP
            } else {
                CONTENT
            }
        })
        .collect()
}

/// Per token: does it end inside an HTML table?
pub fn in_table(bpe: &Bpe, t: &[u32]) -> Vec<bool> {
    let mut text = Vec::new();
    let mut ends = Vec::with_capacity(t.len());
    for &id in t {
        text.extend_from_slice(bpe.token(id));
        ends.push(text.len());
    }
    table_flags(&text, &ends)
}

/// Of the tokens `a`, how many `b` (the same bytes, tokenized otherwise) also
/// has with the same byte span; and how many `a` has.
pub fn span_agreement(bpe: &Bpe, a: &[u32], b: &[u32]) -> (usize, usize) {
    let spans = |t: &[u32]| {
        let mut off = 0;
        t.iter()
            .map(|&id| {
                let s = (off, off + bpe.token(id).len());
                off = s.1;
                s
            })
            .collect::<Vec<_>>()
    };
    let theirs: HashSet<(usize, usize)> = spans(b).into_iter().collect();
    (spans(a).iter().filter(|s| theirs.contains(s)).count(), a.len())
}

fn read_tokens(dir: &Path, id: &str) -> Option<Vec<u32>> {
    let text = std::fs::read_to_string(dir.join(format!("{id}.tokens")))
        .or_else(|_| std::fs::read_to_string(dir.join(format!("{id}_jpg.tokens"))))
        .ok()?;
    Some(text.split_whitespace().filter_map(|x| x.parse().ok()).collect())
}

/// The pages and groups of `--pages`, groups in first-seen order.
fn read_pages(path: &Path) -> Result<Vec<(String, Vec<String>)>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("--pages: {e}"))?;
    let mut groups: Vec<(String, Vec<String>)> = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (id, g) = line.split_once('\t').ok_or("--pages: a line without page_id<TAB>group")?;
        match groups.iter_mut().find(|(name, _)| name == g) {
            Some((_, ids)) => ids.push(id.to_owned()),
            None => groups.push((g.to_owned(), vec![id.to_owned()])),
        }
    }
    Ok(groups)
}

/// Loads and prepares every page (in parallel).
fn load(o: &Options, bpe: &Bpe) -> Result<(Vec<Page>, usize), String> {
    let groups = read_pages(&o.pages)?;
    let exclude: HashSet<String> = match &o.exclude {
        Some(p) => std::fs::read_to_string(p)
            .map_err(|e| format!("--exclude: {e}"))?
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect(),
        None => HashSet::new(),
    };
    // Vision's lines per page id.
    let mut jobs: Vec<(String, Option<Vec<String>>)> = Vec::new();
    for (g, ids) in &groups {
        let pages = std::fs::read_to_string(o.run.join("json").join(format!("{g}.json")))
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .map(|v| json_pages(&v));
        let repls =
            std::fs::read_to_string(o.run.join("logs").join(format!("{g}.err"))).map(|t| parse_summaries(&t)).unwrap_or_default();
        for (n, id) in ids.iter().enumerate() {
            let lines = pages.as_ref().and_then(|p| p.get(n)).map(|l| vision_lines(l, repls.get(n).map_or(&[], Vec::as_slice)));
            jobs.push((id.clone(), lines));
        }
    }
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let mut slots: Vec<Option<Option<Page>>> = (0..jobs.len()).map(|_| None).collect();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut cache = Cache::new();
                    let mut mine = Vec::new();
                    loop {
                        let j = next.fetch_add(1, Ordering::Relaxed);
                        if j >= jobs.len() {
                            break;
                        }
                        let (id, lines) = &jobs[j];
                        mine.push((j, prepare(o, bpe, &mut cache, id, lines.as_deref(), exclude.contains(id))));
                    }
                    mine
                })
            })
            .collect();
        for h in handles {
            for (j, p) in h.join().unwrap_or_default() {
                slots[j] = Some(p);
            }
        }
    });
    let missing = slots.iter().filter(|p| !matches!(p, Some(Some(_)))).count();
    Ok((slots.into_iter().flatten().flatten().collect(), missing))
}

/// One page: Ovis's tokens and the drafters' sources. `None` without an Ovis reading.
fn prepare(o: &Options, bpe: &Bpe, cache: &mut Cache, id: &str, lines: Option<&[String]>, excluded: bool) -> Option<Page> {
    let stop = STOP[0] as u32;
    let dump = std::fs::read(o.run.join("rd").join("ovis").join(format!("{id}.txt"))).ok();
    let (t, runaway, retok, dump_eq) = if let Some(dir) = &o.tokens {
        let t = read_tokens(dir, id)?;
        let stopped = t.last().is_some_and(|&x| STOP.contains(&i64::from(x)));
        let body_len = t.len() - usize::from(stopped);
        let decoded = bpe.decode(&t[..body_len]);
        let retok = std::str::from_utf8(&decoded).ok().map(|s| span_agreement(bpe, &t[..body_len], &bpe.encode(s, cache)));
        let dump_eq = dump.as_ref().map(|d| *d == decoded);
        (t, !stopped || excluded, retok, dump_eq)
    } else {
        let raw = String::from_utf8_lossy(dump.as_ref()?).into_owned();
        let mut t = bpe.encode(&raw, cache);
        let wide: Vec<i64> = t.iter().map(|&x| i64::from(x)).collect();
        let runaway = fires_at(&wide, GUARD_SPAN).is_some();
        if !runaway {
            t.push(stop);
        }
        (t, runaway || excluded, None, None)
    };
    let vis_lines: Vec<String> = lines.map(<[String]>::to_vec).unwrap_or_default();
    let paddle = std::fs::read_to_string(o.run.join("rd").join("paddle").join(format!("{id}.txt"))).ok();
    let joined = vis_lines.join("\n");
    let bare: Vec<u32> = vis_lines.iter().flat_map(|l| l.split(' ')).flat_map(|w| bpe.encode(w, cache)).collect();
    let toks = vec![
        TokSource::new(bpe.encode(&joined, cache)),
        TokSource::new(bpe.encode(&vis_lines.join(" "), cache)),
        TokSource::new(bare),
        TokSource::new(paddle.as_deref().map(|p| bpe.encode(p, cache)).unwrap_or_default()),
    ];
    let chars = vec![CharSource::new(joined.as_bytes()), CharSource::new(paddle.as_deref().unwrap_or("").as_bytes())];
    let class = classes(bpe, &t);
    let table = in_table(bpe, &t);
    Some(Page {
        id: id.to_owned(),
        prepared: Prepared { t, in_table: table, src: Sources { toks, chars } },
        hint: joined,
        runaway,
        vision: !vis_lines.is_empty(),
        paddle: paddle.is_some(),
        class,
        retok,
        dump: dump_eq,
    })
}

/// Runs one drafter and policy over `pages` on every core.
fn run_pages(pages: &[&Page], kind: &Kind, policy: Policy, bpe: &Bpe, caches: &[Mutex<Cache>]) -> Vec<PageRun> {
    let next = AtomicUsize::new(0);
    let mut out: Vec<PageRun> = (0..pages.len()).map(|_| PageRun::default()).collect();
    std::thread::scope(|s| {
        let handles: Vec<_> = caches
            .iter()
            .map(|cache| {
                s.spawn(|| {
                    let mut cache = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    let mut mine = Vec::new();
                    loop {
                        let j = next.fetch_add(1, Ordering::Relaxed);
                        if j >= pages.len() {
                            break;
                        }
                        mine.push((j, simulate(&pages[j].prepared, kind, policy, bpe, &mut cache)));
                    }
                    mine
                })
            })
            .collect();
        for h in handles {
            for (j, r) in h.join().unwrap_or_default() {
                out[j] = r;
            }
        }
    });
    out
}

/// One page dumped: its simulated rounds, its draft per position, and the
/// engine drafter's round starts and how many of them differ.
type Dumped = (PageRun, Vec<Vec<u32>>, (usize, usize));

/// `--dump-drafts DIR`: for [`FOCUS`] at each k of [`FOCUS_KS`], the draft
/// for every position of every page (runaways included), as
/// `DIR/drafts-k<k>.txt` in the engine's replay format (`ovis-read
/// --spec-drafts`; `engine/ovis/src/spec.rs`): `ovis-drafts 1`, `k K`,
/// `drafter NAME`, then per page `page ID TOKENS` and one line `N ID...` per
/// position `N` (output tokens so far) that has a draft. With `hints`, each
/// page's hint text to `HINTS/<page id>.txt`. A page id that is not a plain
/// file name ([`dump_id`]) fails the dump before anything is written.
/// Returns a summary, with the
/// round starts where the engine's drafter ([`live_mismatches`]) differs
/// from the dump.
pub fn dump_drafts(o: &Options, dir: &Path, hints: Option<&Path>) -> Result<String, String> {
    let bpe = Bpe::load(&o.tokenizer).map_err(|e| format!("--tokenizer: {e}"))?;
    let (pages, missing) = load(o, &bpe)?;
    let kind = drafters(false).into_iter().find(|(n, _)| n == FOCUS).ok_or("the focus drafter")?.1;
    debug_assert_eq!(FOCUS, lookup_draft::live::NAME);
    debug_assert_eq!(kind, lookup_draft::live::kind());
    // Page ids name the hint files and the drafts files' `page` lines:
    // every one must be a plain file name without spaces before anything
    // is written.
    for p in &pages {
        dump_id(&p.id)?;
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if let Some(hdir) = hints {
        crate::store::private_dir(hdir)?;
        for p in &pages {
            crate::store::write_private_in(hdir, &format!("{}.txt", p.id), p.hint.as_bytes())?;
        }
    }
    let threads = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let mut out = format!("panel draft --dump-drafts: {FOCUS}, {} pages ({missing} listed without tokens)\n", pages.len());
    for k in FOCUS_KS {
        let next = AtomicUsize::new(0);
        let mut done: Vec<Option<Dumped>> = (0..pages.len()).map(|_| None).collect();
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .map(|_| {
                    s.spawn(|| {
                        let mut cache = Cache::new();
                        let mut mine = Vec::new();
                        loop {
                            let j = next.fetch_add(1, Ordering::Relaxed);
                            if j >= pages.len() {
                                break;
                            }
                            let mut every = Vec::new();
                            let run = sim::simulate_dump(
                                &pages[j].prepared,
                                &kind,
                                Policy::Fixed(k),
                                &bpe,
                                &mut cache,
                                Some(&mut every),
                            );
                            let live = live_mismatches(&bpe, &mut cache, &pages[j].hint, &pages[j].prepared.t, &every, k);
                            mine.push((j, (run, every, live)));
                        }
                        mine
                    })
                })
                .collect();
            for h in handles {
                for (j, r) in h.join().unwrap_or_default() {
                    done[j] = Some(r);
                }
            }
        });
        let mut text = format!("ovis-drafts 1\nk {k}\ndrafter {FOCUS}\n");
        let (mut stats, mut loops, mut lines) = (Stats::default(), Stats::default(), 0usize);
        let (mut starts, mut differ) = (0, 0);
        for (p, r) in pages.iter().zip(&done) {
            let (run, every, (s, d)) = r.as_ref().ok_or("a page was not simulated")?;
            starts += s;
            differ += d;
            writeln!(text, "page {} {}", p.id, p.prepared.t.len()).ok();
            for (n, d) in every.iter().enumerate().filter(|(_, d)| !d.is_empty()) {
                write!(text, "{n}").ok();
                for t in d {
                    write!(text, " {t}").ok();
                }
                text.push('\n');
                lines += 1;
            }
            if p.runaway { loops.add(&run.stats) } else { stats.add(&run.stats) }
        }
        let path = dir.join(format!("drafts-k{k}.txt"));
        std::fs::write(&path, &text).map_err(|e| format!("{}: {e}", path.display()))?;
        writeln!(
            out,
            "k={k}: {} ({lines} positions with a draft); headline {:.3} tokens/round over {} rounds, runaways {:.3} over {}; \
             engine drafter: {differ} of {starts} round starts differ",
            path.display(),
            stats.tpr(),
            stats.rounds,
            loops.tpr(),
            loops.rounds
        )
        .ok();
    }
    Ok(out)
}

/// A page id `--dump-drafts` and `--dump-hints` take: one plain file name
/// ([`crate::store::file_name`]: not absolute, no `/`, not `.` or `..`)
/// without whitespace or control characters (a drafts file's `page ID
/// TOKENS` line splits on spaces).
fn dump_id(id: &str) -> Result<&str, String> {
    crate::store::file_name(id)?;
    if id.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(format!("page id {id:?} holds whitespace or control characters"));
    }
    Ok(id)
}

/// The engine's drafter ([`lookup_draft::live::Page`] with `hint`) run as
/// the engine runs it on Ovis's tokens `t` at draft length `k`: a round at
/// each round start, the accepted tokens plus one emitted. Returns the round
/// starts and how many of them proposed other than `every` (the dump).
pub fn live_mismatches(bpe: &Bpe, cache: &mut Cache, hint: &str, t: &[u32], every: &[Vec<u32>], k: usize) -> (usize, usize) {
    let mut page = lookup_draft::live::Page::new(Some(Arc::new(lookup_draft::live::Hint::new(hint))));
    let out: Vec<i32> = t.iter().map(|&x| i32::try_from(x).unwrap_or(i32::MAX)).collect();
    let (mut i, mut starts, mut differ) = (0, 0, 0);
    while i < t.len() {
        let d = page.propose(bpe, cache, &out[..i], k);
        let a = lcp(d, &t[i..]);
        differ += usize::from(every.get(i).map_or(!d.is_empty(), |e| e.as_slice() != d));
        let fed = d.len();
        page.commit(bpe, fed, a);
        starts += 1;
        i += (a + 1).min(t.len() - i);
    }
    (starts, differ)
}

/// The drafters simulated.
pub fn drafters(paddle: bool) -> Vec<(String, Kind)> {
    let mut v: Vec<(String, Kind)> = Vec::new();
    for m in [1, 2, 3, 4, 6] {
        v.push((format!("vision-tok lines m={m}"), Kind::Tok { src: VIS_LINES, m, pick: Pick::Longest }));
    }
    v.push(("vision-tok lines m=2 cursor".into(), Kind::Tok { src: VIS_LINES, m: 2, pick: Pick::Cursor }));
    v.push(("vision-tok oneline m=2".into(), Kind::Tok { src: VIS_ONELINE, m: 2, pick: Pick::Longest }));
    v.push(("vision-tok bare m=2".into(), Kind::Tok { src: VIS_BARE, m: 2, pick: Pick::Longest }));
    for c in [4, 8, 12] {
        v.push((format!("vision-char c={c}"), Kind::Char { src: VIS_TEXT, c, pick: Pick::Cursor }));
    }
    v.push(("vision-char c=8 longest".into(), Kind::Char { src: VIS_TEXT, c: 8, pick: Pick::Longest }));
    for m in [2, 4, 8] {
        v.push((format!("self m={m}"), Kind::Own { m }));
    }
    if paddle {
        v.push(("paddle-tok m=2".into(), Kind::Tok { src: PADDLE_TOK, m: 2, pick: Pick::Longest }));
        v.push(("paddle-char c=8".into(), Kind::Char { src: PADDLE_TEXT, c: 8, pick: Pick::Cursor }));
    }
    for (c, m, markup) in [(8, 2, true), (8, 4, true), (8, 2, false), (4, 2, false), (12, 2, false)] {
        let tag = if markup { "" } else { " no-markup" };
        v.push((format!("combined c={c} m={m}{tag}"), Kind::Combined { srcs: vec![VIS_TEXT], c, m, markup, tok: None }));
    }
    v.push((
        "combined+tok c=4 m=2 no-markup".into(),
        Kind::Combined { srcs: vec![VIS_TEXT], c: 4, m: 2, markup: false, tok: Some(VIS_LINES) },
    ));
    if paddle {
        for markup in [true, false] {
            let tag = if markup { "" } else { " no-markup" };
            v.push((
                format!("combined+paddle c=8 m=2{tag}"),
                Kind::Combined { srcs: vec![VIS_TEXT, PADDLE_TEXT], c: 8, m: 2, markup, tok: None },
            ));
        }
        v.push((
            "combined+paddle c=4 m=2 no-markup".into(),
            Kind::Combined { srcs: vec![VIS_TEXT, PADDLE_TEXT], c: 4, m: 2, markup: false, tok: None },
        ));
    }
    v.push(("oracle-vision lines".into(), Kind::Oracle { srcs: vec![VIS_LINES], own: false }));
    v.push(("oracle-vision oneline".into(), Kind::Oracle { srcs: vec![VIS_ONELINE], own: false }));
    v.push(("oracle-self".into(), Kind::Oracle { srcs: Vec::new(), own: true }));
    v.push(("oracle-vision+self".into(), Kind::Oracle { srcs: vec![VIS_LINES, VIS_ONELINE, VIS_BARE], own: true }));
    if paddle {
        v.push((
            "oracle-all (vis+paddle+self)".into(),
            Kind::Oracle { srcs: vec![VIS_LINES, VIS_ONELINE, VIS_BARE, PADDLE_TOK], own: true },
        ));
    }
    v
}

/// One drafter and policy over a page set.
#[derive(Debug, Clone)]
struct Eval {
    name: String,
    oracle: bool,
    policy: Policy,
    stats: Stats,
    /// Speed-up per [`PS`]: every row drafts `k` (fixed policies only) ...
    uniform: Option<[f64; 4]>,
    /// ... or each row `1 + its draft`.
    ragged: [f64; 4],
}

fn speedups(rows: &[Vec<u16>], plain: &[f64; 4], cost: &dyn Cost) -> [f64; 4] {
    let mut out = [0.0; 4];
    for (j, &p) in PS.iter().enumerate() {
        out[j] = plain[j] / batch_cost(rows, p, cost, true);
    }
    out
}

/// Each page's rounds as rows: the drafted tokens plus one.
fn ragged_rows(runs: &[PageRun]) -> Vec<Vec<u16>> {
    runs.iter().map(|r| r.drafts.iter().map(|&d| u16::from(d) + 1).collect()).collect()
}

fn evaluate(name: &str, oracle: bool, policy: Policy, runs: &[PageRun], plain: &[f64; 4], cost: &dyn Cost) -> Eval {
    let mut stats = Stats::default();
    for r in runs {
        stats.add(&r.stats);
    }
    let uniform = match policy {
        Policy::Fixed(k) => {
            let rows: Vec<Vec<u16>> = runs.iter().map(|r| vec![k as u16 + 1; r.drafts.len()]).collect();
            Some(speedups(&rows, plain, cost))
        }
        _ => None,
    };
    Eval { name: name.to_owned(), oracle, policy, stats, uniform, ragged: speedups(&ragged_rows(runs), plain, cost) }
}

fn plain_costs(pages: &[&Page], cost: &dyn Cost) -> [f64; 4] {
    let rows: Vec<Vec<u16>> = pages.iter().map(|p| vec![1; p.prepared.t.len()]).collect();
    let mut out = [0.0; 4];
    for (j, &p) in PS.iter().enumerate() {
        out[j] = batch_cost(&rows, p, cost, false);
    }
    out
}

/// A speed-up or ratio for a table: `-` when the cost model cannot give it.
fn num(x: f64, prec: usize) -> String {
    if x.is_finite() { format!("{x:.prec$}") } else { "-".to_owned() }
}

/// The best of `evals` by `key` (finite values only).
fn best_by<'a>(evals: &[&'a Eval], key: impl Fn(&Eval) -> f64) -> Option<&'a Eval> {
    evals.iter().copied().filter(|e| key(e).is_finite()).max_by(|a, b| key(a).total_cmp(&key(b)))
}

fn pct(a: u64, b: u64) -> f64 {
    if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 }
}

fn ratio(a: u64, b: u64) -> f64 {
    if b == 0 { 0.0 } else { a as f64 / b as f64 }
}

/// Everything: the report and the per-page rows.
pub fn run(o: &Options) -> Result<(String, String), String> {
    let t0 = std::time::Instant::now();
    let bpe = Bpe::load(&o.tokenizer).map_err(|e| format!("--tokenizer: {e}"))?;
    let (pages, missing) = load(o, &bpe)?;
    let threads = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let caches: Vec<Mutex<Cache>> = (0..threads).map(|_| Mutex::new(Cache::new())).collect();
    let head: Vec<&Page> = pages.iter().filter(|p| !p.runaway).collect();
    let loops: Vec<&Page> = pages.iter().filter(|p| p.runaway).collect();
    let any_paddle = head.iter().any(|p| p.paddle);
    let mut out = String::new();
    writeln!(out, "panel draft: lookup-drafted speculative decoding, simulated on Ovis's own greedy tokens\n").ok();
    data_section(&mut out, o, &pages, &head, missing);
    boundary_section(&mut out, &head);
    let measured = o.costs.as_deref().map(Measured::load).transpose()?;
    let cost: &dyn Cost = match &measured {
        Some(m) => m,
        None => &Points,
    };
    let plain = plain_costs(&head, cost);
    match &measured {
        None => {
            writeln!(out, "Cost model: step(R) ms = linear between").ok();
            for (r, c) in sim::STEP_POINTS {
                write!(out, " {r}:{c}").ok();
            }
            writeln!(out, " rows, 16.64*R/16 above 16. Plain decoding: step(P) per token per P pages (continuous batching:").ok();
        }
        Some(m) => cost_section(&mut out, o, m),
    }
    writeln!(
        out,
        "a finished page's slot takes the next page at once). Speed-up = plain ms / speculative ms over the same pages."
    )
    .ok();
    writeln!(out, "Uniform: every page drafts k rows every round (k+1 rows per page, as specified); ragged: a page drafts only")
        .ok();
    writeln!(out, "what its drafter proposed that round (1 row when nothing).\n").ok();
    writeln!(out, "Break-even tokens per round (uniform) = step(P*(k+1)) / step(P):").ok();
    write!(out, "{:>4}", "P").ok();
    for k in KS {
        write!(out, " {:>7}", format!("k={k}")).ok();
    }
    writeln!(out).ok();
    for p in PS {
        write!(out, "{p:>4}").ok();
        for k in KS {
            write!(out, " {:>7}", num(break_even(cost, p, k), 2)).ok();
        }
        writeln!(out).ok();
    }
    writeln!(out).ok();

    let list = drafters(any_paddle);
    let mut evals: Vec<Eval> = Vec::new();
    for (name, kind) in &list {
        let oracle = matches!(kind, Kind::Oracle { .. });
        for k in KS {
            let runs = run_pages(&head, kind, Policy::Fixed(k), &bpe, &caches);
            evals.push(evaluate(name, oracle, Policy::Fixed(k), &runs, &plain, cost));
        }
        if !oracle {
            for policy in [Policy::Linear, Policy::Double, Policy::Tiers, Policy::Gated, Policy::Streak] {
                let runs = run_pages(&head, kind, policy, &bpe, &caches);
                evals.push(evaluate(name, oracle, policy, &runs, &plain, cost));
            }
        }
    }
    acceptance_table(&mut out, &evals);
    speedup_table(&mut out, &evals);
    best_k_table(&mut out, &evals, &list);
    adaptive_table(&mut out, &evals);

    // The best practical drafter and policy: highest ragged speed-up at one
    // page; at two pages too. A page count the cost model cannot cost has
    // no best (`-`).
    let practical: Vec<&Eval> = evals.iter().filter(|e| !e.oracle).collect();
    let best1 = best_by(&practical, |e| e.ragged[0]);
    let best2 = best_by(&practical, |e| e.ragged[1]);
    let line1 = best1.map_or_else(
        || "- (the cost model cannot cost 1 page)".to_owned(),
        |b| {
            format!(
                "{} {}: {:.2} tokens/round, speed-up P=1 {}, P=2 {}, P=4 {}, P=8 {}",
                b.name,
                b.policy.name(),
                b.stats.tpr(),
                num(b.ragged[0], 3),
                num(b.ragged[1], 3),
                num(b.ragged[2], 3),
                num(b.ragged[3], 3)
            )
        },
    );
    writeln!(out, "Best practical drafter at P=1 (ragged): {line1}").ok();
    let line2 = best2.map_or_else(
        || "- (the cost model cannot cost 2 pages)".to_owned(),
        |b| {
            format!(
                "{} {}: speed-up P=1 {}, P=2 {}, P=4 {}, P=8 {}",
                b.name,
                b.policy.name(),
                num(b.ragged[0], 3),
                num(b.ragged[1], 3),
                num(b.ragged[2], 3),
                num(b.ragged[3], 3)
            )
        },
    );
    writeln!(out, "Best practical drafter at P=2 (ragged): {line2}\n").ok();
    // The drafter of the sections below: the best at the fewest pages the
    // cost model covers, else (no page count costed) the most tokens per round.
    let best = (0..PS.len())
        .find_map(|j| best_by(&practical, |e| e.ragged[j]))
        .or_else(|| best_by(&practical, |e| e.stats.tpr()))
        .cloned()
        .ok_or("no drafter")?;
    let kind = &list.iter().find(|(n, _)| *n == best.name).ok_or("best drafter")?.1;
    let runs = run_pages(&head, kind, best.policy, &bpe, &caches);
    if o.by_family {
        family_table(&mut out, &head, &runs, &best, cost);
    }
    if let Some(m) = &measured {
        let fkind = &list.iter().find(|(n, _)| n == FOCUS).ok_or("the focus drafter is not simulated")?.1;
        focus_section(&mut out, &head, &plain, m, |k| run_pages(&head, fkind, Policy::Fixed(k), &bpe, &caches));
    }
    // One page alone: a page's plain cost and its rounds' cost.
    let page_speedup = |p: &Page, r: &PageRun| {
        let plain1 = p.prepared.t.len() as f64 * cost.step(1, 1, 1, false);
        let spec: f64 = r.drafts.iter().map(|&d| cost.step(1, usize::from(d) + 1, usize::from(d) + 1, true)).sum();
        plain1 / spec
    };
    let mut rows = String::from("page\ttokens\trunaway\trounds\ttokens_per_round\tspeedup_p1\n");
    for (p, r) in head.iter().zip(&runs) {
        writeln!(
            rows,
            "{}\t{}\tfalse\t{}\t{:.3}\t{}",
            p.id,
            p.prepared.t.len(),
            r.stats.rounds,
            r.stats.tpr(),
            num(page_speedup(p, r), 3)
        )
        .ok();
    }
    if !loops.is_empty() {
        let lplain = plain_costs(&loops, cost);
        let lruns = run_pages(&loops, kind, best.policy, &bpe, &caches);
        let e = evaluate(&best.name, false, best.policy, &lruns, &lplain, cost);
        let tokens: usize = loops.iter().map(|p| p.prepared.t.len()).sum();
        writeln!(
            out,
            "Runaway pages ({}, {} tokens), apart, under the same drafter: {:.2} tokens/round, speed-up P=1 {}, P=2 {}",
            loops.len(),
            tokens,
            e.stats.tpr(),
            num(e.ragged[0], 3),
            num(e.ragged[1], 3)
        )
        .ok();
        let own = Kind::Own { m: 4 };
        let oruns = run_pages(&loops, &own, Policy::Linear, &bpe, &caches);
        let oe = evaluate("self m=4", false, Policy::Linear, &oruns, &lplain, cost);
        writeln!(
            out,
            "  and under self m=4 adapt k=L: {:.2} tokens/round, speed-up P=1 {}, P=2 {}\n",
            oe.stats.tpr(),
            num(oe.ragged[0], 3),
            num(oe.ragged[1], 3)
        )
        .ok();
        for (p, r) in loops.iter().zip(&lruns) {
            writeln!(
                rows,
                "{}\t{}\ttrue\t{}\t{:.3}\t{}",
                p.id,
                p.prepared.t.len(),
                r.stats.rounds,
                r.stats.tpr(),
                num(page_speedup(p, r), 3)
            )
            .ok();
        }
    }
    writeln!(out, "({} simulations in {:.1} s on {threads} threads)", evals.len() + 2, t0.elapsed().as_secs_f64()).ok();
    Ok((out, rows))
}

fn data_section(out: &mut String, o: &Options, pages: &[Page], head: &[&Page], missing: usize) {
    let runaway = pages.len() - head.len();
    let no_vision = head.iter().filter(|p| !p.vision).count();
    let no_paddle = head.iter().filter(|p| !p.paddle).count();
    writeln!(
        out,
        "Pages: {} with an Ovis reading ({} listed without one); {} headline, {} runaway (apart); headline pages without Vision words {}, without Paddle text {}.",
        pages.len(),
        missing,
        head.len(),
        runaway,
        no_vision,
        no_paddle
    )
    .ok();
    let mut counts = [0_u64; 4];
    let mut table = 0_u64;
    let mut total = 0_u64;
    for p in head {
        for (&c, &t) in p.class.iter().zip(&p.prepared.in_table) {
            counts[c as usize] += 1;
            table += u64::from(t);
            total += 1;
        }
    }
    writeln!(
        out,
        "Headline tokens: {total}; content {:.1}%, markup {:.1}%, whitespace {:.1}%, stop {:.1}%; inside a table {:.1}%.",
        pct(counts[0], total),
        pct(counts[1], total),
        pct(counts[2], total),
        pct(counts[3], total),
        pct(table, total)
    )
    .ok();
    if o.tokens.is_some() {
        let checked = pages.iter().filter(|p| p.retok.is_some()).count();
        let equal = pages.iter().filter(|p| p.retok.is_some_and(|(a, n)| a == n)).count();
        let (same, all) = pages.iter().filter_map(|p| p.retok).fold((0, 0), |(s, n), (a, b)| (s + a, n + b));
        let dumps = pages.iter().filter(|p| p.dump.is_some()).count();
        let dump_eq = pages.iter().filter(|p| p.dump == Some(true)).count();
        writeln!(
            out,
            "Token ids from ovis-read --out. Re-tokenizing the decoded ids gives the same ids on {equal} of {checked} pages; {:.2}% of the",
            pct(same as u64, all as u64)
        )
        .ok();
        writeln!(out, "engine's tokens are also tokens of the canonical re-tokenization (the rest: Ovis spells words in non-canonical pieces);").ok();
        writeln!(out, "the decoded ids equal the run's raw Ovis reading on {dump_eq} of {dumps} pages that have one.").ok();
    } else {
        writeln!(
            out,
            "Token ids re-tokenized from the run's raw Ovis readings (approximate: the engine's own ids were not saved); a stop token added; runaway = the guard (span {GUARD_SPAN}) fires."
        )
        .ok();
    }
    writeln!(out).ok();
}

/// How far Vision's tokens hold Ovis's content tokens at all (the token-boundary problem).
fn boundary_section(out: &mut String, head: &[&Page]) {
    writeln!(out, "Token boundaries: share of Ovis's content tokens whose id occurs anywhere in the page's source tokens").ok();
    writeln!(out, "{:<16} {:>8} {:>8} {:>8}", "source", "all", "table", "prose").ok();
    for (name, src) in
        [("vision lines", VIS_LINES), ("vision oneline", VIS_ONELINE), ("vision bare", VIS_BARE), ("paddle", PADDLE_TOK)]
    {
        let mut hit = [[0_u64; 2]; 2];
        for p in head {
            let set: HashSet<u32> = p.prepared.src.toks[src].toks.iter().copied().collect();
            for ((&t, &c), &tab) in p.prepared.t.iter().zip(&p.class).zip(&p.prepared.in_table) {
                if c == CONTENT {
                    let r = usize::from(tab);
                    hit[r][1] += 1;
                    hit[r][0] += u64::from(set.contains(&t));
                }
            }
        }
        writeln!(
            out,
            "{name:<16} {:>7.1}% {:>7.1}% {:>7.1}%",
            pct(hit[0][0] + hit[1][0], hit[0][1] + hit[1][1]),
            pct(hit[1][0], hit[1][1]),
            pct(hit[0][0], hit[0][1])
        )
        .ok();
    }
    writeln!(out).ok();
}

fn acceptance_table(out: &mut String, evals: &[Eval]) {
    writeln!(out, "Acceptance, fixed k (headline pages). tok/rnd = tokens emitted per round (a+1); a = accepted draft tokens;")
        .ok();
    writeln!(out, "no-draft = rounds without a proposal; table/prose = tok/rnd of rounds starting inside / outside a <table>;")
        .ok();
    writeln!(out, "miss = text continuations whose re-tokenization had no token boundary where Ovis's tokens end (% of rounds).")
        .ok();
    writeln!(
        out,
        "{:<30} {:>3} {:>7} {:>6} {:>6} {:>6} {:>6} {:>8} {:>6} {:>6} {:>6} {:>6}",
        "drafter", "k", "tok/rnd", "a=0", "1-2", "3-7", "8+", "no-draft", "table", "prose", "miss", "fused"
    )
    .ok();
    for e in evals.iter().filter(|e| matches!(e.policy, Policy::Fixed(_))) {
        let s = &e.stats;
        let Policy::Fixed(k) = e.policy else { continue };
        writeln!(
            out,
            "{:<30} {:>3} {:>7.3} {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}% {:>7.1}% {:>6.2} {:>6.2} {:>5.1}% {:>5.1}%",
            e.name,
            k,
            s.tpr(),
            pct(s.hist[0], s.rounds),
            pct(s.hist[1], s.rounds),
            pct(s.hist[2], s.rounds),
            pct(s.hist[3], s.rounds),
            pct(s.no_prop, s.rounds),
            ratio(s.region[1][1], s.region[1][0]),
            ratio(s.region[0][1], s.region[0][0]),
            pct(s.boundary_miss, s.rounds),
            pct(s.fused, s.rounds)
        )
        .ok();
    }
    writeln!(out).ok();
}

fn speedup_table(out: &mut String, evals: &[Eval]) {
    writeln!(out, "Projected decode speed-up, fixed k (headline pages):").ok();
    write!(out, "{:<30} {:>3}", "drafter", "k").ok();
    for p in PS {
        write!(out, " {:>7}", format!("uni P={p}")).ok();
    }
    for p in PS {
        write!(out, " {:>7}", format!("rag P={p}")).ok();
    }
    writeln!(out).ok();
    for e in evals.iter().filter(|e| matches!(e.policy, Policy::Fixed(_))) {
        let Policy::Fixed(k) = e.policy else { continue };
        write!(out, "{:<30} {:>3}", e.name, k).ok();
        for v in e.uniform.unwrap_or_default() {
            write!(out, " {:>7}", num(v, 3)).ok();
        }
        for v in e.ragged {
            write!(out, " {:>7}", num(v, 3)).ok();
        }
        writeln!(out).ok();
    }
    writeln!(out).ok();
}

fn best_k_table(out: &mut String, evals: &[Eval], list: &[(String, Kind)]) {
    writeln!(out, "Best fixed k per P (speed-up @ k), uniform | ragged:").ok();
    write!(out, "{:<30}", "drafter").ok();
    for p in PS {
        write!(out, " {:>13}", format!("uni P={p}")).ok();
    }
    for p in PS {
        write!(out, " {:>13}", format!("rag P={p}")).ok();
    }
    writeln!(out).ok();
    for (name, _) in list {
        let mine: Vec<&Eval> = evals.iter().filter(|e| e.name == *name && matches!(e.policy, Policy::Fixed(_))).collect();
        write!(out, "{name:<30}").ok();
        for j in 0..PS.len() {
            match best_by(&mine, |e| e.uniform.unwrap_or_default()[j]) {
                Some(b) => {
                    let Policy::Fixed(k) = b.policy else { continue };
                    write!(out, " {:>13}", format!("{:.3} @{k}", b.uniform.unwrap_or_default()[j])).ok();
                }
                None => {
                    write!(out, " {:>13}", "-").ok();
                }
            }
        }
        for j in 0..PS.len() {
            match best_by(&mine, |e| e.ragged[j]) {
                Some(b) => {
                    let Policy::Fixed(k) = b.policy else { continue };
                    write!(out, " {:>13}", format!("{:.3} @{k}", b.ragged[j])).ok();
                }
                None => {
                    write!(out, " {:>13}", "-").ok();
                }
            }
        }
        writeln!(out).ok();
    }
    writeln!(out).ok();
}

fn adaptive_table(out: &mut String, evals: &[Eval]) {
    writeln!(
        out,
        "Adaptive draft length from the current match length L (tokens; text lookups: matched bytes / 4), ragged rows:"
    )
    .ok();
    writeln!(
        out,
        "{:<30} {:<15} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "drafter", "policy", "tok/rnd", "drafted", "no-dr", "P=1", "P=2", "P=4", "P=8"
    )
    .ok();
    for e in evals.iter().filter(|e| !matches!(e.policy, Policy::Fixed(_))) {
        let s = &e.stats;
        writeln!(
            out,
            "{:<30} {:<15} {:>7.3} {:>7.2} {:>6.1}% {:>7} {:>7} {:>7} {:>7}",
            e.name,
            e.policy.name(),
            s.tpr(),
            ratio(s.draft_tokens, s.rounds),
            pct(s.no_prop, s.rounds),
            num(e.ragged[0], 3),
            num(e.ragged[1], 3),
            num(e.ragged[2], 3),
            num(e.ragged[3], 3)
        )
        .ok();
    }
    writeln!(out, "(drafted = mean draft tokens per round)\n").ok();
}

fn family_table(out: &mut String, head: &[&Page], runs: &[PageRun], best: &Eval, cost: &dyn Cost) {
    writeln!(out, "By family, {} {} (ragged):", best.name, best.policy.name()).ok();
    writeln!(out, "{:<22} {:>5} {:>8} {:>7} {:>7} {:>7} {:>7}", "family", "pages", "tokens", "table%", "tok/rnd", "P=1", "P=2")
        .ok();
    let mut fams: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (j, p) in head.iter().enumerate() {
        fams.entry(p.family()).or_default().push(j);
    }
    for (fam, idx) in fams {
        let pages: Vec<&Page> = idx.iter().map(|&j| head[j]).collect();
        let plain = plain_costs(&pages, cost);
        let mine: Vec<PageRun> = idx.iter().map(|&j| runs[j].clone()).collect();
        let e = evaluate(fam, false, best.policy, &mine, &plain, cost);
        let tokens: usize = pages.iter().map(|p| p.prepared.t.len()).sum();
        let table: usize = pages.iter().map(|p| p.prepared.in_table.iter().filter(|&&t| t).count()).sum();
        writeln!(
            out,
            "{fam:<22} {:>5} {tokens:>8} {:>6.1}% {:>7.3} {:>7} {:>7}",
            pages.len(),
            pct(table as u64, tokens as u64),
            e.stats.tpr(),
            num(e.ragged[0], 3),
            num(e.ragged[1], 3)
        )
        .ok();
    }
    writeln!(out).ok();
}

/// The measured cost table, as the report's cost model paragraph.
fn cost_section(out: &mut String, o: &Options, m: &Measured) {
    let path = o.costs.as_deref().map_or_else(String::new, |p| p.display().to_string());
    writeln!(out, "Cost model: measured table {path}; ms.").ok();
    write!(out, "  plain step (rows = pages):").ok();
    for (r, c) in &m.plain {
        write!(out, " {r}:{c:.2}").ok();
    }
    writeln!(out).ok();
    for (p, pts) in &m.round {
        write!(out, "  verify round, {p} page(s), by rows in all:").ok();
        for (r, c) in pts {
            write!(out, " {r}:{c:.2}").ok();
        }
        writeln!(out).ok();
    }
    write!(out, "  + host gap per verify round, by pages:").ok();
    for (p, g) in &m.gap {
        write!(out, " {p}:{g:.3}").ok();
    }
    writeln!(out).ok();
    for (p, pts) in &m.extra {
        write!(out, "  + extra per verify round, {p} page(s), by the widest page's draft tokens:").ok();
        for (d, c) in pts {
            write!(out, " {d}:{c:.3}").ok();
        }
        writeln!(out).ok();
    }
    writeln!(out, "Linear between listed rows, the last segment past them; page counts not covered: '-'. Plain decoding:").ok();
    writeln!(out, "the plain step of P rows per token per P pages, every speculative round a verify round (continuous batching:")
        .ok();
}

/// [`FOCUS`] at [`FOCUS_KS`] under the measured table: tokens per round,
/// rows per round, speed-ups, and what the gap and the extra dispatches cost.
fn focus_section(out: &mut String, head: &[&Page], plain: &[f64; 4], m: &Measured, sim: impl Fn(usize) -> Vec<PageRun>) {
    writeln!(out, "Measured costs, {FOCUS}, fixed k, ragged rows (a page drafts what it proposes) and uniform (k every round):")
        .ok();
    writeln!(out, "gpu = verify rounds' GPU time only; +gap = and the host gap; full = and the extra dispatches as well.").ok();
    writeln!(
        out,
        "{:>2} {:>7} {:>8} {:>4} {:>7} {:>7} {:>7} {:>7} {:>8} {:>8} {:>7}",
        "k", "tok/rnd", "rows/rnd", "P", "gpu", "+gap", "full", "uniform", "gap ms%", "extra%", ">rows%"
    )
    .ok();
    let tokens: usize = head.iter().map(|p| p.prepared.t.len()).sum();
    for k in FOCUS_KS {
        let runs = sim(k);
        let mut stats = Stats::default();
        for r in &runs {
            stats.add(&r.stats);
        }
        let rows = ragged_rows(&runs);
        let nrows: u64 = rows.iter().flatten().map(|&r| u64::from(r)).sum();
        let uni: Vec<Vec<u16>> = runs.iter().map(|r| vec![k as u16 + 1; r.drafts.len()]).collect();
        for (j, &p) in PS.iter().enumerate() {
            let part = |gap: bool, extra: bool, rows: &[Vec<u16>]| {
                let mm = m.parts(gap, extra);
                let c = batch_cost(rows, p, &mm, true);
                (c, mm.beyond())
            };
            let (gpu, _) = part(false, false, &rows);
            let (with_gap, _) = part(true, false, &rows);
            let (full, (rounds, beyond)) = part(true, true, &rows);
            if !full.is_finite() {
                continue;
            }
            let (ufull, _) = part(true, true, &uni);
            writeln!(
                out,
                "{k:>2} {:>7.3} {:>8.2} {p:>4} {:>7} {:>7} {:>7} {:>7} {:>7.1}% {:>7.1}% {:>6.1}%",
                stats.tpr(),
                ratio(nrows, stats.rounds),
                num(plain[j] / gpu, 3),
                num(plain[j] / with_gap, 3),
                num(plain[j] / full, 3),
                num(plain[j] / ufull, 3),
                100.0 * (with_gap - gpu) / full,
                100.0 * (full - with_gap) / full,
                pct(beyond, rounds)
            )
            .ok();
        }
    }
    writeln!(
        out,
        "(headline pages, {tokens} tokens; gap ms% and extra% = share of the full speculative time; >rows% = verify rounds past"
    )
    .ok();
    writeln!(out, "the table's largest row count for their page count, costed on the last segment)\n").ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_words_skip_added_words_and_undo_replacements() {
        let lines = vec![
            vec![("Total".to_owned(), false), ("6.3%".to_owned(), false)],
            vec![("added".to_owned(), true)],
            vec![("x".to_owned(), true), ("due".to_owned(), false)],
        ];
        let repls = vec![Repl { word: 1, old: "6.5%".into(), new: "6.3%".into() }];
        assert_eq!(vision_lines(&lines, &repls), vec!["Total 6.5%".to_owned(), "due".to_owned()]);
    }

    const VOCAB: &str = r#"{"model":{"vocab":{"<":0,"t":1,">":2,"a":3,"Ġ":4,"/":5,"ab":6,"Ċ":7},"merges":[["a","b"]]},
        "added_tokens":[{"id":248046,"content":"<|im_end|>"}]}"#;

    #[test]
    fn tokens_are_classed_as_content_markup_space_or_special() {
        let bpe = Bpe::from_json(VOCAB).expect("vocab");
        // "<t>ab </t>\n" then the stop token.
        let t = [0, 1, 2, 6, 4, 0, 5, 1, 2, 7, 248_046];
        assert_eq!(classes(&bpe, &t), vec![1, 1, 1, 0, 2, 1, 1, 1, 1, 2, 3]);
    }

    /// `--dump-drafts` / `--dump-hints`: a page id that is absolute, climbs
    /// out with `..`, or holds a space fails the dump before anything is
    /// written (no file outside the folders, no folder made or chmodded); plain ids are
    /// written inside them.
    #[test]
    fn dumps_refuse_page_ids_that_are_not_plain_file_names() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("panel-draft-dump-{}", std::process::id()));
        let ovis = dir.join("run/rd/ovis");
        std::fs::create_dir_all(&ovis).expect("temp dir");
        std::fs::write(dir.join("tokenizer.json"), VOCAB).expect("tokenizer");
        // Readings the page ids reach: `run/rd/evil.txt` through `..`, an absolute path.
        std::fs::write(dir.join("run/rd/evil.txt"), "ab\n").expect("evil");
        let abs = ovis.join("abs");
        std::fs::write(ovis.join("abs.txt"), "ab\n").expect("abs");
        std::fs::write(ovis.join("a b.txt"), "ab\n").expect("space");
        std::fs::write(ovis.join("p1.txt"), "ab ab\n").expect("p1");
        std::fs::create_dir_all(dir.join("run/rd/outside")).expect("outside readings");
        std::fs::write(dir.join("run/rd/outside/x.txt"), "ab\n").expect("x");
        // A folder outside the hints folder whose permissions must not change.
        let outside = dir.join("outside");
        std::fs::create_dir_all(&outside).expect("outside");
        std::fs::set_permissions(&outside, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        let opts = |pages: &str| {
            std::fs::write(dir.join("pages.tsv"), pages).expect("pages");
            Options {
                pages: dir.join("pages.tsv"),
                run: dir.join("run"),
                tokens: None,
                tokenizer: dir.join("tokenizer.json"),
                exclude: None,
                by_family: false,
                costs: None,
            }
        };
        let (out, hints) = (dir.join("drafts"), dir.join("hints"));
        for bad in ["../evil".to_owned(), abs.display().to_string(), "a b".to_owned(), "../outside/x".to_owned()] {
            let err = dump_drafts(&opts(&format!("p1\tg\n{bad}\tg\n")), &out, Some(&hints)).expect_err(&bad);
            assert!(err.contains("plain file name") || err.contains("whitespace"), "{bad}: {err}");
            assert!(!out.exists() && !hints.exists(), "{bad}: nothing written");
            // Where the hints would have gone: `hints/../evil.txt`, the absolute
            // id's own reading, `hints/../outside/x.txt`.
            assert!(!dir.join("evil.txt").exists() && !outside.join("x.txt").exists(), "{bad}");
            assert_eq!(std::fs::read_to_string(ovis.join("abs.txt")).expect("abs"), "ab\n", "{bad}");
            let mode = std::fs::metadata(&outside).expect("outside").permissions().mode() & 0o777;
            assert_eq!(mode, 0o755, "{bad}: a folder outside left as it was");
        }
        let summary = dump_drafts(&opts("p1\tg\n"), &out, Some(&hints)).expect("a plain id");
        assert!(summary.contains("1 pages"), "{summary}");
        assert!(hints.join("p1.txt").is_file() && out.join("drafts-k3.txt").is_file());
        assert_eq!(std::fs::read_dir(&hints).expect("hints").count(), 1, "one hint file, in the hints folder");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn plain_file_names_are_single_normal_components() {
        for ok in ["p1", "a.txt", "...", "fam__page_01", "x:y"] {
            assert_eq!(crate::store::file_name(ok), Ok(ok));
        }
        for bad in ["", ".", "..", "/", "/etc/x", "a/b", "../a", "a/", "./a", "a\0b"] {
            assert!(crate::store::file_name(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn pages_never_show_their_text() {
        let bpe = Bpe::from_json(VOCAB).expect("vocab");
        let mut cache = Cache::new();
        let secret = "abab confidential";
        let t = bpe.encode(secret, &mut cache);
        let page = Page {
            id: "p1".into(),
            prepared: Prepared {
                t: t.clone(),
                in_table: vec![false; t.len()],
                src: Sources { toks: vec![TokSource::new(t.clone())], chars: vec![CharSource::new(secret.as_bytes())] },
            },
            hint: secret.into(),
            ..Page::default()
        };
        let shown = format!("{page:?}");
        assert!(!shown.contains("confidential") && !shown.contains("abab"), "{shown}");
        assert!(shown.contains(&format!("hint: {} bytes", secret.len())), "{shown}");
    }

    /// The whole report on two small pages with a measured cost table that
    /// covers some page counts only: it prints what it can cost and `-` for
    /// the rest, and does not fail.
    #[test]
    fn report_prints_dashes_for_page_counts_the_cost_table_does_not_cover() {
        let dir = std::env::temp_dir().join(format!("panel-draft-report-{}", std::process::id()));
        let ovis = dir.join("run/rd/ovis");
        std::fs::create_dir_all(&ovis).expect("temp dir");
        std::fs::write(dir.join("tokenizer.json"), VOCAB).expect("tokenizer");
        std::fs::write(dir.join("pages.tsv"), "p1\tg\np2\tg\n").expect("pages");
        // Pages of very different lengths: under any drafter, two pages decoding
        // together leave the longer one alone for its last rounds.
        std::fs::write(ovis.join("p1.txt"), "ab\n").expect("p1");
        std::fs::write(ovis.join("p2.txt"), "<t>ab</t>\n".repeat(4) + &"ab ab ab ab ab\n".repeat(20)).expect("p2");
        let opts = |costs: &str| {
            std::fs::write(dir.join("costs.txt"), costs).expect("costs");
            Options {
                pages: dir.join("pages.tsv"),
                run: dir.join("run"),
                tokens: None,
                tokenizer: dir.join("tokenizer.json"),
                exclude: None,
                by_family: true,
                costs: Some(dir.join("costs.txt")),
            }
        };
        let line = |report: &str, p: usize| -> String {
            let head = format!("Best practical drafter at P={p} (ragged): ");
            report
                .lines()
                .find_map(|l| l.strip_prefix(head.as_str()))
                .unwrap_or_else(|| panic!("no P={p} line:\n{report}"))
                .to_owned()
        };
        // One page only: P = 1 is costed, P = 2 is not.
        let (report, rows) =
            run(&opts("plain 1 5\nplain 2 6\nround 1 1 5.5\nround 1 3 7.5\ngap 1 0.2\n")).expect("report with 1-page rounds");
        assert!(!line(&report, 1).starts_with('-'), "P=1 costed:\n{report}");
        assert!(line(&report, 1).contains("P=2 -"), "P=2 not costed in the P=1 line:\n{report}");
        assert!(line(&report, 2).starts_with("- "), "P=2 line:\n{report}");
        assert!(
            rows.lines().skip(1).all(|r| r.rsplit('\t').next().is_some_and(|s| s.parse::<f64>().is_ok())),
            "page speed-ups at P=1:\n{rows}"
        );
        // Two pages only: a batch's last page runs alone, so nothing is costed.
        let (report, rows) = run(&opts("plain 1 5\nplain 2 6\nround 2 2 6.5\nround 2 6 9\n")).expect("report with 2-page rounds");
        assert!(line(&report, 1).starts_with("- ") && line(&report, 2).starts_with("- "), "no page count costed:\n{report}");
        assert!(rows.lines().skip(1).all(|r| r.ends_with("\t-")), "page speed-ups at P=1 not costed:\n{rows}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
