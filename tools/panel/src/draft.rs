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

pub mod bpe;
pub mod sim;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use bpe::{Bpe, Cache};
use sim::{CharSource, Kind, PageRun, Pick, Policy, Prepared, Stats, TokSource, batch_cost, break_even, simulate, step_ms};

use crate::detect::table_flags;
use crate::paired::{Repl, json_pages, parse_summaries};
use crate::periodic::{STOP, fires_at};

/// Fixed draft lengths simulated.
pub const KS: [usize; 5] = [3, 4, 7, 8, 15];
/// Pages decoded together.
pub const PS: [usize; 4] = [1, 2, 4, 8];
/// The engine's runaway guard span.
const GUARD_SPAN: usize = 2048;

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
}

/// One page, ready to simulate.
#[derive(Debug, Clone, Default)]
pub struct Page {
    pub id: String,
    pub prepared: Prepared,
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
        prepared: Prepared { t, in_table: table, toks, chars },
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

fn speedups(rows: &[Vec<u16>], plain: &[f64; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    for (j, &p) in PS.iter().enumerate() {
        out[j] = plain[j] / batch_cost(rows, p);
    }
    out
}

fn evaluate(name: &str, oracle: bool, policy: Policy, runs: &[PageRun], plain: &[f64; 4]) -> Eval {
    let mut stats = Stats::default();
    for r in runs {
        stats.add(&r.stats);
    }
    let ragged_rows: Vec<Vec<u16>> = runs.iter().map(|r| r.drafts.iter().map(|&d| u16::from(d) + 1).collect()).collect();
    let uniform = match policy {
        Policy::Fixed(k) => {
            let rows: Vec<Vec<u16>> = runs.iter().map(|r| vec![k as u16 + 1; r.drafts.len()]).collect();
            Some(speedups(&rows, plain))
        }
        _ => None,
    };
    Eval { name: name.to_owned(), oracle, policy, stats, uniform, ragged: speedups(&ragged_rows, plain) }
}

fn plain_costs(pages: &[&Page]) -> [f64; 4] {
    let rows: Vec<Vec<u16>> = pages.iter().map(|p| vec![1; p.prepared.t.len()]).collect();
    let mut out = [0.0; 4];
    for (j, &p) in PS.iter().enumerate() {
        out[j] = batch_cost(&rows, p);
    }
    out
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
    let bpe = Bpe::load(&o.tokenizer)?;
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
    let plain = plain_costs(&head);
    writeln!(out, "Cost model: step(R) ms = linear between").ok();
    for (r, c) in sim::STEP_POINTS {
        write!(out, " {r}:{c}").ok();
    }
    writeln!(out, " rows, 16.64*R/16 above 16. Plain decoding: step(P) per token per P pages (continuous batching:").ok();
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
            write!(out, " {:>7.2}", break_even(p, k)).ok();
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
            evals.push(evaluate(name, oracle, Policy::Fixed(k), &runs, &plain));
        }
        if !oracle {
            for policy in [Policy::Linear, Policy::Double, Policy::Tiers, Policy::Gated, Policy::Streak] {
                let runs = run_pages(&head, kind, policy, &bpe, &caches);
                evals.push(evaluate(name, oracle, policy, &runs, &plain));
            }
        }
    }
    acceptance_table(&mut out, &evals);
    speedup_table(&mut out, &evals);
    best_k_table(&mut out, &evals, &list);
    adaptive_table(&mut out, &evals);

    // The best practical drafter and policy: highest ragged speed-up at one page.
    let best =
        evals.iter().filter(|e| !e.oracle).max_by(|a, b| a.ragged[0].total_cmp(&b.ragged[0])).cloned().ok_or("no drafter")?;
    let best2 =
        evals.iter().filter(|e| !e.oracle).max_by(|a, b| a.ragged[1].total_cmp(&b.ragged[1])).cloned().ok_or("no drafter")?;
    let kind = &list.iter().find(|(n, _)| *n == best.name).ok_or("best drafter")?.1;
    writeln!(
        out,
        "Best practical drafter at P=1 (ragged): {} {}: {:.2} tokens/round, speed-up P=1 {:.3}, P=2 {:.3}, P=4 {:.3}, P=8 {:.3}",
        best.name,
        best.policy.name(),
        best.stats.tpr(),
        best.ragged[0],
        best.ragged[1],
        best.ragged[2],
        best.ragged[3]
    )
    .ok();
    writeln!(
        out,
        "Best practical drafter at P=2 (ragged): {} {}: speed-up P=1 {:.3}, P=2 {:.3}, P=4 {:.3}, P=8 {:.3}\n",
        best2.name,
        best2.policy.name(),
        best2.ragged[0],
        best2.ragged[1],
        best2.ragged[2],
        best2.ragged[3]
    )
    .ok();
    let runs = run_pages(&head, kind, best.policy, &bpe, &caches);
    if o.by_family {
        family_table(&mut out, &head, &runs, &best);
    }
    let mut rows = String::from("page\ttokens\trunaway\trounds\ttokens_per_round\tspeedup_p1\n");
    for (p, r) in head.iter().zip(&runs) {
        let plain1 = p.prepared.t.len() as f64 * step_ms(1.0);
        let spec: f64 = r.drafts.iter().map(|&d| step_ms(f64::from(d) + 1.0)).sum();
        writeln!(rows, "{}\t{}\tfalse\t{}\t{:.3}\t{:.3}", p.id, p.prepared.t.len(), r.stats.rounds, r.stats.tpr(), plain1 / spec)
            .ok();
    }
    if !loops.is_empty() {
        let lplain = plain_costs(&loops);
        let lruns = run_pages(&loops, kind, best.policy, &bpe, &caches);
        let e = evaluate(&best.name, false, best.policy, &lruns, &lplain);
        let tokens: usize = loops.iter().map(|p| p.prepared.t.len()).sum();
        writeln!(
            out,
            "Runaway pages ({}, {} tokens), apart, under the same drafter: {:.2} tokens/round, speed-up P=1 {:.3}, P=2 {:.3}",
            loops.len(),
            tokens,
            e.stats.tpr(),
            e.ragged[0],
            e.ragged[1]
        )
        .ok();
        let own = Kind::Own { m: 4 };
        let oruns = run_pages(&loops, &own, Policy::Linear, &bpe, &caches);
        let oe = evaluate("self m=4", false, Policy::Linear, &oruns, &lplain);
        writeln!(
            out,
            "  and under self m=4 adapt k=L: {:.2} tokens/round, speed-up P=1 {:.3}, P=2 {:.3}\n",
            oe.stats.tpr(),
            oe.ragged[0],
            oe.ragged[1]
        )
        .ok();
        for (p, r) in loops.iter().zip(&lruns) {
            let plain1 = p.prepared.t.len() as f64 * step_ms(1.0);
            let spec: f64 = r.drafts.iter().map(|&d| step_ms(f64::from(d) + 1.0)).sum();
            writeln!(
                rows,
                "{}\t{}\ttrue\t{}\t{:.3}\t{:.3}",
                p.id,
                p.prepared.t.len(),
                r.stats.rounds,
                r.stats.tpr(),
                plain1 / spec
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
            let set: HashSet<u32> = p.prepared.toks[src].toks.iter().copied().collect();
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
            write!(out, " {v:>7.3}").ok();
        }
        for v in e.ragged {
            write!(out, " {v:>7.3}").ok();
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
            let b = mine.iter().max_by(|a, b| a.uniform.unwrap_or_default()[j].total_cmp(&b.uniform.unwrap_or_default()[j]));
            if let Some(b) = b {
                let Policy::Fixed(k) = b.policy else { continue };
                write!(out, " {:>13}", format!("{:.3} @{k}", b.uniform.unwrap_or_default()[j])).ok();
            }
        }
        for j in 0..PS.len() {
            if let Some(b) = mine.iter().max_by(|a, b| a.ragged[j].total_cmp(&b.ragged[j])) {
                let Policy::Fixed(k) = b.policy else { continue };
                write!(out, " {:>13}", format!("{:.3} @{k}", b.ragged[j])).ok();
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
            "{:<30} {:<15} {:>7.3} {:>7.2} {:>6.1}% {:>7.3} {:>7.3} {:>7.3} {:>7.3}",
            e.name,
            e.policy.name(),
            s.tpr(),
            ratio(s.draft_tokens, s.rounds),
            pct(s.no_prop, s.rounds),
            e.ragged[0],
            e.ragged[1],
            e.ragged[2],
            e.ragged[3]
        )
        .ok();
    }
    writeln!(out, "(drafted = mean draft tokens per round)\n").ok();
}

fn family_table(out: &mut String, head: &[&Page], runs: &[PageRun], best: &Eval) {
    writeln!(out, "By family, {} {} (ragged):", best.name, best.policy.name()).ok();
    writeln!(out, "{:<22} {:>5} {:>8} {:>7} {:>7} {:>7} {:>7}", "family", "pages", "tokens", "table%", "tok/rnd", "P=1", "P=2")
        .ok();
    let mut fams: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (j, p) in head.iter().enumerate() {
        fams.entry(p.family()).or_default().push(j);
    }
    for (fam, idx) in fams {
        let pages: Vec<&Page> = idx.iter().map(|&j| head[j]).collect();
        let plain = plain_costs(&pages);
        let mine: Vec<PageRun> = idx.iter().map(|&j| runs[j].clone()).collect();
        let e = evaluate(fam, false, best.policy, &mine, &plain);
        let tokens: usize = pages.iter().map(|p| p.prepared.t.len()).sum();
        let table: usize = pages.iter().map(|p| p.prepared.in_table.iter().filter(|&&t| t).count()).sum();
        writeln!(
            out,
            "{fam:<22} {:>5} {tokens:>8} {:>6.1}% {:>7.3} {:>7.3} {:>7.3}",
            pages.len(),
            pct(table as u64, tokens as u64),
            e.stats.tpr(),
            e.ragged[0],
            e.ragged[1]
        )
        .ok();
    }
    writeln!(out).ok();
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
}
