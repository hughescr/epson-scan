//! `panel consensus`: the reference of every page, its files and the
//! aggregate report (see [`crate::consensus`] for the method).
//!
//! Inputs are the latest usable reading of each reader. For a page that the
//! orientation step classified as turned, a reader's reading of the upright
//! copy (`upright/` store) is used when there is one, else its reading of the
//! page as scanned.
//!
//! Weights: one unweighted run over all pages measures each reader's
//! agreement, per token kind, with the other voters where those are unanimous
//! ([`Reliability`]); the final run weighs votes by the log-odds of that
//! ([`Weights::from_reliability`]).
//!
//! Outputs under `reference/` (owner-only): `<page_id>.txt`,
//! `<page_id>.tokens.jsonl`, `summary.tsv`, `handwriting.tsv`, `report.txt`
//! (counts only).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use scand::correct::Aligner;
use scand::vision::Rect;
use serde_json::{Value, json};

use crate::agree;
use crate::consensus::{
    self, Class, FAMILIES, FAMILY_OF, Kind, N, Options, PageConsensus, Reliability, Slot, Token, Val, Weights, winner_text,
};
use crate::geometry;
use crate::hand::{self, PageHw};
use crate::manifest::Page;
use crate::reading::Reading;
use crate::report::READERS;
use crate::score::{self, Score};
use crate::store::{Record, Store, write_private};
use crate::upright::{self, PageTurn};

/// One page's inputs.
#[derive(Debug, Clone)]
pub struct PageInput {
    pub page: Page,
    pub readings: [Option<Reading>; N],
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

    pub fn usable(&self) -> usize {
        self.readings.iter().filter(|r| r.is_some()).count()
    }
}

fn usable_raw(store: &Store, latest: &HashMap<(String, String), Record>, page: &str, reader: &str) -> Option<String> {
    let rec = latest.get(&(page.to_owned(), reader.to_owned()))?;
    if !rec.status.usable() {
        return None;
    }
    store.read_reading(reader, page)
}

/// Load every page's inputs; `upright` is the store of the upright copies
/// (used for turned pages only). Returns the inputs and the readings that
/// could not be tokenised.
pub fn load_inputs(
    store: &Store,
    upright: Option<&Store>,
    pages: &[Page],
    turns: &HashMap<String, PageTurn, impl std::hash::BuildHasher>,
) -> Result<(Vec<PageInput>, usize), String> {
    let latest = store.latest()?;
    let up_latest = match upright {
        Some(u) => u.latest()?,
        None => HashMap::new(),
    };
    let mut bad = 0;
    let mut out = Vec::with_capacity(pages.len());
    for p in pages {
        let turn = turns.get(&p.id);
        let turned = turn.is_some_and(PageTurn::turned);
        let mut readings: [Option<Reading>; N] = Default::default();
        let mut upright_used = [false; N];
        for (r, name) in READERS.iter().enumerate() {
            let mut raw = None;
            if turned && let Some(u) = upright {
                raw = usable_raw(u, &up_latest, &p.id, name);
                upright_used[r] = raw.is_some();
            }
            if raw.is_none() {
                raw = usable_raw(store, &latest, &p.id, name);
            }
            let Some(raw) = raw else { continue };
            if let Ok(rd) = Reading::parse(&raw) {
                readings[r] = Some(rd);
            } else {
                bad += 1;
                upright_used[r] = false;
            }
        }
        out.push(PageInput {
            page: p.clone(),
            readings,
            upright_used,
            orientation: turn.map_or_else(|| "unknown".to_owned(), PageTurn::class),
            turned,
        });
    }
    Ok((out, bad))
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

/// Run the consensus over all pages.
pub fn run(inputs: &[PageInput], opts: &Options) -> Vec<PageConsensus> {
    par_map(inputs, |inp, al| consensus::page(&inp.refs(), opts, al))
}

/// Weights from an unweighted run; also returns that run's reliability, in
/// all and per page.
pub fn estimate_weights(inputs: &[PageInput]) -> (Weights, Reliability, Vec<Reliability>, Vec<PageConsensus>) {
    let plain = run(inputs, &Options::default());
    let per_page: Vec<Reliability> = plain
        .iter()
        .map(|pc| {
            let mut r = Reliability::default();
            r.observe(&pc.tokens);
            r
        })
        .collect();
    let mut all = Reliability::default();
    for r in &per_page {
        all.add(r);
    }
    (Weights::from_reliability(&all), all, per_page, plain)
}

/// The text a token is located and scored by.
pub fn token_text(t: &Token) -> Option<&str> {
    match &t.winner {
        Val::Text(s) => Some(s),
        Val::Unreadable => Some(winner_text(&t.winner)),
        Val::Nothing => t.best_text(),
    }
}

/// Each token's word box and line box from Vision's words, aligned to the
/// tokens as a reading is placed on a backbone.
pub fn locate(al: &mut Aligner, pc: &PageConsensus, boxed: &geometry::Boxed) -> Vec<Option<(Rect, Rect)>> {
    let mut out = vec![None; pc.tokens.len()];
    let idx: Vec<usize> = (0..pc.tokens.len()).filter(|&i| token_text(&pc.tokens[i]).is_some()).collect();
    let seq: Vec<&str> = idx.iter().filter_map(|&i| token_text(&pc.tokens[i])).collect();
    let Some(p) = consensus::place(al, &seq, &boxed.reading, true, true) else { return out };
    for (k, &i) in idx.iter().enumerate() {
        if let Slot::Tok(j) | Slot::Equal(j) = p.at[k] {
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

/// One `tokens.jsonl` line.
pub fn token_json(i: usize, t: &Token, located: Option<&(Rect, Rect)>) -> Value {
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
        "text": t.in_text().then(|| winner_text(&t.winner)),
        "in_text": t.in_text(),
        "class": t.class.as_str(),
        "kind": t.kind.as_str(),
        "line_start": t.starts_line,
        "share": (t.share * 1000.0).round() / 1000.0,
        "cands": cands,
        "omitted": readers_where(t, |v| v.omitted),
        "missing": (0..N).filter(|&r| t.votes[r].is_none()).map(|r| READERS[r]).collect::<Vec<_>>(),
        "hw": readers_where(t, |v| v.hw && !v.omitted),
        "box": located.map(|(w, _)| rect_json(w)),
        "line_box": located.map(|(_, l)| rect_json(l)),
    })
}

/// Class counts per kind ([`Kind::ALL`] by [`Class::ALL`]).
pub fn class_counts(tokens: &[Token]) -> [[u64; 6]; 3] {
    let mut c = [[0; 6]; 3];
    for t in tokens {
        c[t.kind.index()][class_index(t.class)] += 1;
    }
    c
}

pub fn class_index(c: Class) -> usize {
    Class::ALL.iter().position(|x| *x == c).unwrap_or(0)
}

fn pct(n: u64, d: u64) -> String {
    if d == 0 { "-".into() } else { format!("{:.1}", n as f64 * 100.0 / d as f64) }
}

fn opt_pct(r: Option<f64>) -> String {
    r.map_or_else(|| "-".into(), |v| format!("{:.1}", v * 100.0))
}

/// Which image and geometry a page's tokens are located on.
pub fn image_of(inp: &PageInput, root: &Path) -> (&'static str, PathBuf) {
    if inp.turned && upright::image_path(root, &inp.page.id).is_file() {
        ("upright", upright::image_path(root, &inp.page.id))
    } else {
        ("original", inp.page.png.clone())
    }
}

/// A page's token boxes (word, line), the image they refer to, and whether
/// the page had Vision geometry.
type Located = (Vec<Option<(Rect, Rect)>>, &'static str, bool);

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
    classes: [[u64; 6]; 3],
}

impl Group {
    fn add(&mut self, c: &[[u64; 6]; 3]) {
        self.pages += 1;
        for (mine, theirs) in self.classes.iter_mut().zip(c) {
            for (a, b) in mine.iter_mut().zip(theirs) {
                *a += b;
            }
        }
    }

    fn line(&self, label: &str) -> String {
        let all: [u64; 6] = std::array::from_fn(|x| (0..3).map(|k| self.classes[k][x]).sum());
        let text: u64 = all[..4].iter().sum();
        let d = &self.classes[Kind::Digits.index()];
        let dtext: u64 = d[..4].iter().sum();
        format!(
            "{label:<24} {:>5} {:>8} {:>6} {:>6} {:>6} {:>7} {:>7} {:>7} | {:>7} {:>6} {:>6} {:>7}",
            self.pages,
            text,
            pct(all[0], text),
            pct(all[1], text),
            all[2],
            all[3],
            all[4],
            all[5],
            dtext,
            pct(d[0], dtext),
            pct(d[1], dtext),
            d[2] + d[3],
        )
    }
}

const GROUP_HEADER: &str =
    "                         pages  in-text set%   prob%  count disputed  single minority |  digits  set%  prob% cnt+dis";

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

/// The whole `panel consensus` step. Returns the report text.
pub fn build(run_: &Run<'_>) -> Result<String, String> {
    let t0 = std::time::Instant::now();
    let turns = upright::load(run_.root);
    let (inputs, bad) = load_inputs(run_.store, run_.upright, run_.pages, &turns)?;
    let inputs: Vec<PageInput> = inputs.into_iter().filter(|i| i.usable() >= 1).collect();
    let (scanned, _) = load_inputs(run_.store, None, run_.pages, &turns)?;
    let scanned: Vec<PageInput> = scanned.into_iter().filter(|i| i.usable() >= 2).collect();
    eprintln!("panel: {} pages loaded ({:.1} s)", inputs.len(), t0.elapsed().as_secs_f64());

    // Order artefacts, on the readings as scanned (the agreement report's input).
    let old = par_map(&scanned, |inp, al| {
        let toks: Vec<Option<Vec<String>>> =
            inp.readings.iter().map(|r| r.as_ref().map(|r| r.toks.iter().map(|t| t.text.clone()).collect())).collect();
        agree::page(&toks, al)
    });
    let (old_none, old_cols) = old.iter().fold((0, 0), |a, p| (a.0 + p.all.no_majority, a.1 + p.all.columns));
    let fixed = Options { reorder: false, omissions: false, ..Options::default() };
    let (a_none, a_cols) = no_majority(&run(&scanned, &fixed));
    let (b_none, b_cols) = no_majority(&run(&scanned, &Options { reorder: true, ..fixed }));
    eprintln!("panel: order measures done ({:.1} s)", t0.elapsed().as_secs_f64());

    let (weights, rel, rel_pages, plain) = estimate_weights(&inputs);
    let opts = Options { weights, ..Options::default() };
    let results = run(&inputs, &opts);
    eprintln!("panel: weighted consensus done ({:.1} s)", t0.elapsed().as_secs_f64());

    // Locate, label and write.
    let refdir = run_.root.join("reference");
    let hws: Vec<PageHw> = inputs.iter().zip(&results).map(|(i, pc)| hand::page(pc, &i.refs())).collect();
    let order: Vec<usize> = (0..inputs.len()).collect();
    let located: Vec<Located> = par_map(&order, |&i, al| {
        let inp = &inputs[i];
        let (image, _) = image_of(inp, run_.root);
        let geo = geometry::load(run_.root, &inp.page.id, image == "upright");
        match geo {
            Some(g) => (locate(al, &results[i], &geometry::boxed(&g)), image, true),
            None => (vec![None; results[i].tokens.len()], image, false),
        }
    });
    let mut summary = String::from(
        "page_id\tkind\thw_grade\tdpi_band\torientation\timage\thw_label\treaders\tbackbone\ttokens\tsettled\tprobable\tcount\tdisputed\tsingle\tminority\truled\tdigits_settled\tdigits_probable\tdigits_count\tdigits_disputed\tomitted\treordered\tlocated\n",
    );
    let mut hw_tsv = String::from(
        "page_id\tlabel\thw_tokens\ttext_tokens\tshare\treaders_marking\thosted_usable\tmanifest_grade\thw_settled\thw_probable\thw_count\thw_disputed\n",
    );
    for ((inp, pc), ((loc, image, has_geo), hw)) in inputs.iter().zip(&results).zip(located.iter().zip(&hws)) {
        let id = &inp.page.id;
        write_private(&refdir.join(format!("{id}.txt")), pc.text().as_bytes())?;
        let mut lines = String::new();
        for (i, t) in pc.tokens.iter().enumerate() {
            lines.push_str(&token_json(i, t, loc[i].as_ref()).to_string());
            lines.push('\n');
        }
        write_private(&refdir.join(format!("{id}.tokens.jsonl")), lines.as_bytes())?;
        let c = class_counts(&pc.tokens);
        let all: [u64; 6] = std::array::from_fn(|x| (0..3).map(|k| c[k][x]).sum());
        let d = c[Kind::Digits.index()];
        let used: Vec<&str> = (0..N).filter(|&r| pc.usable[r]).map(|r| READERS[r]).collect();
        let reordered: Vec<&str> = (0..N).filter(|&r| pc.reordered[r]).map(|r| READERS[r]).collect();
        let located_n = loc.iter().filter(|l| l.is_some()).count();
        let _ = writeln!(
            summary,
            "{id}\t{}\t{}\t{}\t{}\t{image}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t0\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            inp.page.kind,
            inp.page.handwriting,
            inp.page.dpi_band(),
            inp.orientation,
            hw.label,
            used.join(","),
            pc.backbone.map_or("-", |b| READERS[b]),
            pc.tokens.iter().filter(|t| t.in_text()).count(),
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
            pc.omitted.iter().sum::<usize>(),
            if reordered.is_empty() { "-".to_owned() } else { reordered.join(",") },
            if *has_geo { located_n.to_string() } else { "-".into() },
        );
        let _ = writeln!(
            hw_tsv,
            "{id}\t{}\t{}\t{}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            hw.label,
            hw.hw_tokens,
            hw.text_tokens,
            if hw.text_tokens == 0 { 0.0 } else { hw.hw_tokens as f64 / hw.text_tokens as f64 },
            hw.readers_marking,
            hw.hosted,
            inp.page.handwriting,
            hw.classes[0],
            hw.classes[1],
            hw.classes[2],
            hw.classes[3],
        );
    }
    write_private(&refdir.join("summary.tsv"), summary.as_bytes())?;
    write_private(&refdir.join("handwriting.tsv"), hw_tsv.as_bytes())?;
    eprintln!("panel: reference files written ({:.1} s)", t0.elapsed().as_secs_f64());

    // Leave-one-out: each reader against the consensus of the other eight.
    let loo: Vec<Vec<Score>> = (0..N)
        .map(|r| {
            par_map(&inputs, |inp, al| {
                let mut refs = inp.refs();
                let Some(own) = refs[r].take() else { return Score::default() };
                let pc = consensus::page(&refs, &opts, al);
                score::page(al, &score::ref_toks(&pc), Some(own))
            })
        })
        .collect();
    eprintln!("panel: leave-one-out done ({:.1} s)", t0.elapsed().as_secs_f64());

    // Turned pages, before and after.
    let turned_ids: Vec<&str> =
        inputs.iter().filter(|i| i.turned && i.upright_used.iter().any(|u| *u)).map(|i| i.page.id.as_str()).collect();
    let before_inputs: Vec<PageInput> = scanned.iter().filter(|i| turned_ids.contains(&i.page.id.as_str())).cloned().collect();
    let after_inputs: Vec<PageInput> = inputs.iter().filter(|i| turned_ids.contains(&i.page.id.as_str())).cloned().collect();
    let before = (run(&before_inputs, &opts), agree_of(&before_inputs));
    let after = (run(&after_inputs, &opts), agree_of(&after_inputs));

    let mut s = String::new();
    let _ = writeln!(s, "Reference consensus of the nine readers (counts and rates only; no page text)\n");
    let _ = writeln!(
        s,
        "Method: backbone = hosted reading with the highest mean order-tolerant agreement; two passes; each reading placed\n\
         in its own order or with its lines re-ordered (whichever matches more); merges/splits and line-end hyphens are\n\
         alignment; omissions = a missed whole line of >= {} words or a run of >= {} backbone words; weights = log-odds of\n\
         each reader's agreement with unanimous others (>= {} others, >= 2 families), per token kind, clamped {}..{}.\n\
         Classes: settled = >= 2 families for, none against, weighted share >= {:.2}, no [?]; probable = >= 2 families for,\n\
         <= 1 against, share > 0.5, <= 1 [?]; count = a count-only variant (digits/punctuation, or a word variant with readers\n\
         of >= 2 families); disputed = the rest with a text or [?] winner, or 'nothing' winning against words of >= 2 families\n\
         holding >= {:.0}% of the weight; single = one reader's word only; minority = other words outvoted by 'nothing'.\n\
         Families: {} (PaddleOCR-VL's 'nothing' counts as Apple Vision's: it reads only Vision's blocks).\n",
        consensus::OMIT_LINE_MIN,
        consensus::OMIT_RUN,
        consensus::RELIABILITY_MIN_OTHERS,
        consensus::MIN_WEIGHT,
        consensus::MAX_WEIGHT,
        consensus::SETTLED_SHARE,
        consensus::PRESENCE_SHARE * 100.0,
        FAMILIES.join(", "),
    );
    let upright_readings: usize = inputs.iter().map(|i| i.upright_used.iter().filter(|u| **u).count()).sum();
    let _ = writeln!(
        s,
        "pages {} (with at least one usable reading); readings used {}; of the upright copies {}; untokenisable {}; pages with Vision geometry {}; built in {:.0} s\n",
        inputs.len(),
        inputs.iter().map(PageInput::usable).sum::<usize>(),
        upright_readings,
        bad,
        located.iter().filter(|l| l.2).count(),
        t0.elapsed().as_secs_f64(),
    );

    // Classes.
    let mut total = Group::default();
    let mut groups: BTreeMap<(&str, String), Group> = BTreeMap::new();
    for ((inp, pc), hw) in inputs.iter().zip(&results).zip(&hws) {
        let c = class_counts(&pc.tokens);
        total.add(&c);
        for (dim, v) in [
            ("panel handwriting", hw.label.to_owned()),
            ("manifest handwriting", inp.page.handwriting.clone()),
            ("dpi", inp.page.dpi_band().to_owned()),
            ("orientation", inp.orientation.clone()),
            ("kind", inp.page.kind.clone()),
        ] {
            groups.entry((dim, v)).or_default().add(&c);
        }
    }
    let all: [u64; 6] = std::array::from_fn(|x| (0..3).map(|k| total.classes[k][x]).sum());
    let _ = writeln!(s, "Tokens per class (in-text = settled + probable + count + disputed):");
    let _ = writeln!(
        s,
        "{:<10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "", "settled", "probable", "count", "disputed", "single", "minority"
    );
    for (label, row) in [("all", all)].into_iter().chain(Kind::ALL.iter().map(|k| (k.as_str(), total.classes[k.index()]))) {
        let _ = writeln!(s, "{label:<10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}", row[0], row[1], row[2], row[3], row[4], row[5]);
    }
    let mut last = "";
    for ((dim, v), g) in &groups {
        if *dim != last {
            let _ = writeln!(s, "\nBy {dim}:\n{GROUP_HEADER}");
            last = dim;
        }
        let _ = writeln!(s, "{}", g.line(v));
    }
    let _ = writeln!(s, "\n{}", total.line("all"));

    let _ = writeln!(
        s,
        "\nOrder artefacts (pages as scanned with >= 2 readings; a column has no majority when fewer than half the usable readers + 1 share its top value):\n\
         \x20 panel report, one in-order centre-star alignment:          columns {old_cols:>7}  no majority {old_none:>6}\n\
         \x20 this engine, readings in their own order (no omissions):   columns {a_cols:>7}  no majority {a_none:>6}\n\
         \x20 this engine, lines re-ordered when that matches more:       columns {b_cols:>7}  no majority {b_none:>6}\n\
         \x20 => no-majority positions removed by order handling alone: {}",
        a_none.saturating_sub(b_none)
    );

    let _ = writeln!(
        s,
        "\nPer reader: pages used, placed with re-ordered lines (last pass), omissions (backbone words, pages), too large:"
    );
    for (r, name) in READERS.iter().enumerate() {
        let used = results.iter().filter(|p| p.usable[r]).count();
        let re = results.iter().filter(|p| p.reordered[r]).count();
        let om: usize = results.iter().map(|p| p.omitted[r]).sum();
        let om_pages = results.iter().filter(|p| p.omitted[r] > 0).count();
        let big = results.iter().filter(|p| p.too_large[r]).count();
        let _ = writeln!(
            s,
            "  {name:<8} {used:>4} pages, re-ordered {re:>4}, omissions {om:>6} words on {om_pages:>3} pages, too large {big}"
        );
    }

    let _ =
        writeln!(s, "\nReliability (unweighted run): agreement with unanimous others, and the weight it gives, per token kind:");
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
                weights.of(r, k)
            );
        }
        let _ = writeln!(s, "{}", line.trim_end());
    }
    // Reliability by page class (all kinds), from the unweighted run.
    let plain_hw: Vec<&'static str> = inputs.iter().zip(&plain).map(|(i, pc)| hand::page(pc, &i.refs()).label).collect();
    for (dim, key) in [("panel handwriting label", 0), ("dpi band", 1)] {
        let mut by: BTreeMap<String, Reliability> = BTreeMap::new();
        for (i, (inp, rp)) in inputs.iter().zip(&rel_pages).enumerate() {
            let v = if key == 0 { plain_hw[i].to_owned() } else { inp.page.dpi_band().to_owned() };
            by.entry(v).or_default().add(rp);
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

    let _ =
        writeln!(s, "\nLeave-one-out: each reader scored against the consensus of the other eight (truth = settled + probable):");
    let _ = writeln!(
        s,
        "{:<8} {:>5} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8} {:>8}",
        "reader", "pages", "truth", "acc%", "digit%", "word%", "punct%", "wrong", "missed", "extra", "rev=win", "rev=oth"
    );
    for (r, scores) in loo.iter().enumerate() {
        let mut t = Score::default();
        for sc in scores {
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
    for (dim, key) in [("panel handwriting label", 0), ("dpi band", 1)] {
        let _ = writeln!(s, "\nLeave-one-out accuracy% by {dim}:");
        let _ = writeln!(s, "{:<10} {}", "", READERS.map(|r| format!("{r:>8}")).join(""));
        let mut values: Vec<String> = inputs
            .iter()
            .zip(&hws)
            .map(|(i, h)| if key == 0 { h.label.to_owned() } else { i.page.dpi_band().to_owned() })
            .collect();
        values.sort();
        values.dedup();
        for v in values {
            let cells = loo
                .iter()
                .map(|scores| {
                    let mut t = Score::default();
                    for (i, sc) in scores.iter().enumerate() {
                        let pv = if key == 0 { hws[i].label.to_owned() } else { inputs[i].page.dpi_band().to_owned() };
                        if pv == v {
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
    for h in &hws {
        *labels.entry(h.label).or_default() += 1;
    }
    let _ = writeln!(s, "  page labels: {}", labels.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "));
    for (r, name) in READERS.iter().enumerate().skip(3) {
        let pages_marking = hws.iter().filter(|h| h.marked[r] > 0).count();
        let tokens: usize = hws.iter().map(|h| h.marked[r]).sum();
        let _ = writeln!(s, "  {name:<8} marked handwriting on {pages_marking:>3} pages, {tokens:>6} tokens");
    }
    let mut hw_classes = [0_u64; 6];
    let mut hw_total = 0;
    for h in &hws {
        for (x, n) in h.classes.iter().enumerate() {
            hw_classes[x] += *n as u64;
        }
        hw_total += h.hw_tokens as u64;
    }
    let _ = writeln!(
        s,
        "  handwritten tokens {hw_total}: settled {}%, probable {}%, count {}, disputed {} (all tokens: settled {}%, probable {}%)",
        pct(hw_classes[0], hw_total),
        pct(hw_classes[1], hw_total),
        hw_classes[2],
        hw_classes[3],
        pct(all[0], all[..4].iter().sum()),
        pct(all[1], all[..4].iter().sum()),
    );
    let grades = ["none", "annotated", "filled_form", "handwritten_page"];
    let labels3 = ["none", "some", "mostly"];
    let pairs: Vec<(String, String)> =
        inputs.iter().zip(&hws).map(|(i, h)| (h.label.to_owned(), i.page.handwriting.clone())).collect();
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
                for (i, h) in inputs.iter().zip(&hws) {
                    if let Some((p, c)) = map.get(&i.page.id) {
                        ruled.push((h.label.to_owned(), c.clone()));
                        proposed.push((h.label.to_owned(), p.clone()));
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
        "  turned pages with upright readings: {}; readers still on the page as scanned there: {}",
        turned_ids.len(),
        (0..N).filter(|&r| pending[r] > 0).map(|r| format!("{} {}", READERS[r], pending[r])).collect::<Vec<_>>().join(", ")
    );
    let _ = writeln!(s, "  turned pages before (as scanned) and after (upright copies where read):");
    for (label, (res, ag)) in [("before", &before), ("after", &after)] {
        let mut g = Group::default();
        for pc in res {
            g.add(&class_counts(&pc.tokens));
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

    // Review workload.
    let mut review_items = 0;
    let mut review_digits = 0;
    let mut review_pages = 0;
    let mut singles = 0;
    for pc in &results {
        let n = pc.tokens.iter().filter(|t| t.class.needs_ruling()).count();
        review_items += n;
        review_digits += pc.tokens.iter().filter(|t| t.class.needs_ruling() && t.kind == Kind::Digits).count();
        review_pages += usize::from(n > 0);
        singles += pc.tokens.iter().filter(|t| t.class == Class::Single).count();
    }
    let _ = writeln!(
        s,
        "\nReview workload: {review_items} count/disputed tokens ({review_digits} digits) on {review_pages} pages; {singles} single tokens."
    );
    // What the count/disputed tokens are: the review page's buckets (class,
    // kind, detail) by the nature of the disagreement.
    let natures = ["content", "punctuation/case only", "presence"];
    let mut by: Vec<((u8, u8), String, [usize; 3])> = Vec::new();
    for t in results.iter().flat_map(|pc| &pc.tokens).filter(|t| t.class.needs_ruling()) {
        let text = t.best_text().unwrap_or("");
        let prio = crate::review::priority(t.class.as_str(), t.kind.as_str(), text);
        let label = crate::review::why(t.class.as_str(), t.kind.as_str(), text);
        let n = natures.iter().position(|n| *n == nature(t)).unwrap_or(0);
        let i = by.iter().position(|e| e.1 == label).unwrap_or_else(|| {
            by.push((prio, label, [0; 3]));
            by.len() - 1
        });
        by[i].0 = by[i].0.min(prio);
        by[i].2[n] += 1;
    }
    by.sort_by_key(|e| e.0);
    let _ = writeln!(
        s,
        "  by review order (content = texts differ in letters or digits; punctuation/case only; presence = one text, \
         against 'nothing' or [?]):"
    );
    let _ = writeln!(s, "  {:<40} {:>8} {:>8} {:>8} {:>8}", "", "content", "punc/cas", "presence", "all");
    for (_, label, c) in &by {
        let _ = writeln!(s, "  {label:<40} {:>8} {:>8} {:>8} {:>8}", c[0], c[1], c[2], c.iter().sum::<usize>());
    }
    Ok(s)
}

/// The nature of a token's disagreement: `presence` (one text, against
/// "nothing" or `[?]`), `punctuation/case only` (the texts differ only in
/// characters other than letters and digits, or in case) or `content`.
fn nature(t: &Token) -> &'static str {
    let mut texts: Vec<&str> = t.votes.iter().flatten().filter(|v| !v.omitted).filter_map(|v| v.val.text()).collect();
    texts.sort_unstable();
    texts.dedup();
    if texts.len() <= 1 {
        return "presence";
    }
    let norm = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect::<String>();
    let first = norm(texts[0]);
    if texts.iter().all(|x| norm(x) == first) { "punctuation/case only" } else { "content" }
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

    #[test]
    fn token_json_has_support_and_no_box_without_geometry() {
        let rds: [Option<Reading>; N] =
            std::array::from_fn(|r| Some(Reading::parse(if r == 0 { "a 1O" } else { "a 10" }).unwrap()));
        let refs: [Option<&Reading>; N] = std::array::from_fn(|r| rds[r].as_ref());
        let pc = consensus::page(&refs, &Options::default(), &mut Aligner::new());
        let v = token_json(1, &pc.tokens[1], None);
        assert_eq!(v["text"], "10");
        assert_eq!(v["class"], "probable");
        assert_eq!(v["cands"][0]["readers"].as_array().unwrap().len(), 8);
        assert_eq!(v["cands"][1]["readers"][0], "vision");
        assert!(v["box"].is_null());
        let c = class_counts(&pc.tokens);
        assert_eq!(c[Kind::Digits.index()][class_index(Class::Probable)], 1);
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
        let rds: [Option<Reading>; N] = std::array::from_fn(|_| Some(Reading::parse("Total $5").unwrap()));
        let refs: [Option<&Reading>; N] = std::array::from_fn(|r| rds[r].as_ref());
        let pc = consensus::page(&refs, &Options::default(), &mut Aligner::new());
        let loc = locate(&mut Aligner::new(), &pc, &geometry::boxed(&page));
        assert_eq!(loc[1].unwrap().0.x, 50.0);
        assert_eq!(loc[1].unwrap().1.width, 300.0);
    }
}
