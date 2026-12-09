//! `panel paired`: what changes, token by token, between a base run and other
//! runs of the same pages, against the reference.
//!
//! Each run is either a folder of `scand process` runs (`json/<group>.json`
//! from `--expected` and `logs/<group>.err` from a run with `--show-text`) or a
//! folder of `<page_id>.txt` readings (no replacements then). The pages and
//! their groups come from `--pages` (`page_id<TAB>group`, in the order each
//! group's run read them).
//!
//! Per truth token of the reference, each run's reading is placed with
//! [`page_detail`] (the placement `panel score` uses): the token is right if
//! the reading has its text there ([`Verdict::is_correct`]), else wrong
//! (another text or nothing). A token's change from the base to a run is
//! right->wrong, wrong->right, both right, or both wrong (then with the same
//! text or a different one; a missing token has no text). Order-free
//! presence ([`page_free`]) is paired the same way. Counts are per class: all
//! truth tokens, digits (digits and no letter, [`Kind::Digits`]) and
//! digit-bearing (any digit).
//!
//! A replacement (`replaced word N: OLD -> NEW (readers)` in a run's summary)
//! is judged on the reading of the run's final words: right if every token of
//! its word is placed on a truth token of the same text, else wrong; and
//! whether Vision's word was right there (the replacement broke it). A
//! replacement is new if the base run has none with the same page, old and new
//! text, and lost if the base had it and the run does not.
//!
//! Only counts are written; `--per-page` adds one row per page with its id
//! (for the synthetic pages, whose ids are their family and variant).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::ops::Range;
use std::path::{Path, PathBuf};

use scand::correct::Aligner;
use serde_json::Value;

use crate::consensus::Kind;
use crate::orderfree::page_free;
use crate::reading::{Reading, Tok, nfc, split_fill};
use crate::reference;
use crate::score::{RefTok, Role, Seen, page_detail, ref_tok_of_json, verdict};

/// The classes of truth tokens counted.
pub const CLASSES: [&str; 3] = ["all", "digit", "hasdigit"];

/// Whether `text` holds a digit.
fn has_digit(text: &str) -> bool {
    text.chars().any(char::is_numeric)
}

/// The classes a reference token is in (indices into [`CLASSES`]).
fn classes_of(t: &RefTok) -> Vec<usize> {
    let mut out = vec![0];
    if t.kind == Kind::Digits {
        out.push(1);
    }
    if t.text.as_deref().is_some_and(has_digit) {
        out.push(2);
    }
    out
}

/// One replacement of a run's summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Repl {
    /// The word's number among the page's words that were not added.
    pub word: usize,
    pub old: String,
    pub new: String,
}

/// What a run has for one page: its final words by line (with whether each
/// was added by the missed-words stage), and its replacements; or a raw
/// reading (a reader's text as it came), read with [`Reading::parse`] as
/// `panel orderfree` reads it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunPage {
    pub lines: Vec<Vec<(String, bool)>>,
    pub replaced: Vec<Repl>,
    pub raw: Option<String>,
}

impl RunPage {
    /// The page's reading: the raw reading parsed (no words to map; an
    /// unparsable reading is empty), else the final words.
    fn built(&self) -> Built {
        match &self.raw {
            Some(raw) => Built { reading: Reading::parse(raw).unwrap_or_default(), kept: Vec::new() },
            None => build(&self.lines),
        }
    }
}

/// A reading of a run's final words, with each word's tokens and, for the
/// words that were not added, their number.
#[derive(Debug, Clone, Default)]
pub struct Built {
    pub reading: Reading,
    /// Per word not added, in order: its token range in `reading`.
    pub kept: Vec<Range<usize>>,
}

/// The reading of `lines` (fill runs split out as [`Reading::from_lines`]
/// does), keeping each word's tokens.
pub fn build(lines: &[Vec<(String, bool)>]) -> Built {
    let mut out = Built::default();
    for line in lines {
        let words: Vec<String> = line.iter().map(|(w, _)| nfc(w)).collect();
        let start = out.reading.toks.len();
        // Per word: its first and one-past-last token, if it has any.
        let mut per_word: Vec<Option<(usize, usize)>> = vec![None; words.len()];
        for (text, from) in split_fill(&words) {
            let k = out.reading.toks.len();
            out.reading.toks.push(Tok::plain(&text));
            for w in from {
                let r = &mut per_word[w];
                *r = Some(r.map_or((k, k + 1), |(a, b)| (a.min(k), b.max(k + 1))));
            }
        }
        for ((_, added), r) in line.iter().zip(per_word) {
            if !*added {
                out.kept.push(r.map_or(start..start, |(a, b)| a..b));
            }
        }
        if out.reading.toks.len() > start {
            out.reading.lines.push(start..out.reading.toks.len());
        }
    }
    out
}

/// One page of one run, placed on the reference.
#[derive(Debug, Clone, Default)]
pub struct Eval {
    /// Per reference token: right, and the text the reading has there.
    pub right: Vec<bool>,
    pub said: Vec<Option<String>>,
    /// Per reference token: present order-free.
    pub present: Vec<bool>,
    /// Per reading token: the reference token it was placed on as a word of
    /// its own, if any.
    pub on_ref: Vec<Option<usize>>,
}

/// Place `reading` on `refs`.
pub fn eval(al: &mut Aligner, refs: &[RefTok], reading: Option<&Reading>) -> Eval {
    let (_, seen) = page_detail(al, refs, reading, None);
    let (_, present) = page_free(refs, reading);
    let mut out = Eval { present, ..Eval::default() };
    let empty = Reading::default();
    let c = reading.unwrap_or(&empty);
    out.on_ref = vec![None; c.len()];
    for (i, (t, s)) in refs.iter().zip(&seen).enumerate() {
        out.right.push(verdict(t, s, c).is_correct());
        out.said.push(match s {
            Seen::Nothing => None,
            Seen::Word { cand, .. } => {
                out.on_ref[*cand] = Some(i);
                Some(c.toks[*cand].text.clone())
            }
            Seen::Join { cands, .. } => Some(cands.iter().map(|&k| c.toks[k].text.as_str()).collect::<String>()),
        });
    }
    out
}

/// Paired counts of one class: `[rr, rw, wr, ww_same, ww_diff]` ordered and
/// `[pp, pa, ap, aa]` order-free.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Pair {
    pub ord: [u64; 5],
    pub free: [u64; 4],
}

impl Pair {
    fn add(&mut self, o: &Self) {
        for i in 0..5 {
            self.ord[i] += o.ord[i];
        }
        for i in 0..4 {
            self.free[i] += o.free[i];
        }
    }

    pub fn truth(&self) -> u64 {
        self.ord.iter().sum()
    }
}

/// The paired counts of `base` and `run` on `refs`, per class of
/// [`CLASSES`]; truth tokens only.
pub fn pair(refs: &[RefTok], base: &Eval, run: &Eval) -> [Pair; 3] {
    let mut out = [Pair::default(); 3];
    for (i, t) in refs.iter().enumerate() {
        if t.role != Role::Truth || t.text.is_none() {
            continue;
        }
        let o = match (base.right[i], run.right[i]) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) if base.said[i] == run.said[i] => 3,
            (false, false) => 4,
        };
        let f = match (base.present[i], run.present[i]) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        };
        for c in classes_of(t) {
            out[c].ord[o] += 1;
            out[c].free[f] += 1;
        }
    }
    out
}

/// How a replacement came out against the reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Judged {
    pub right: bool,
    /// Vision's word was the reference's text there.
    pub broke: bool,
    /// The word holds a digit (old or new text).
    pub digit: bool,
}

/// Judge `r` on a run's `built` reading placed as `ev` on `refs`.
pub fn judge(r: &Repl, built: &Built, ev: &Eval, refs: &[RefTok]) -> Judged {
    let digit = has_digit(&r.old) || has_digit(&r.new);
    let Some(range) = built.kept.get(r.word).filter(|x| !x.is_empty()) else {
        return Judged { right: false, broke: false, digit };
    };
    let placed: Vec<Option<usize>> = range.clone().map(|k| ev.on_ref.get(k).copied().flatten()).collect();
    let right = placed.iter().all(|p| p.is_some_and(|i| refs[i].role == Role::Truth && ev.right[i]));
    let broke = !right
        && placed.len() == 1
        && placed[0].is_some_and(|i| refs[i].role == Role::Truth && refs[i].text.as_deref() == Some(r.old.as_str()));
    Judged { right, broke, digit }
}

/// Replacement counts: `[all, digit]` x `[n, right, wrong, broke]`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Repls(pub [[u64; 4]; 2]);

impl Repls {
    fn put(&mut self, j: Judged) {
        for d in [false, true] {
            if d && !j.digit {
                continue;
            }
            let row = &mut self.0[usize::from(d)];
            row[0] += 1;
            row[if j.right { 1 } else { 2 }] += 1;
            row[3] += u64::from(j.broke);
        }
    }

    fn add(&mut self, o: &Self) {
        for d in 0..2 {
            for k in 0..4 {
                self.0[d][k] += o.0[d][k];
            }
        }
    }
}

/// Parse the replacements of each page summary of a `scand process` stderr,
/// in page order. A summary starts on a line that does not start with a space
/// and has `: N words in`.
pub fn parse_summaries(err: &str) -> Vec<Vec<Repl>> {
    let mut out: Vec<Vec<Repl>> = Vec::new();
    for line in err.lines() {
        if !line.starts_with(' ') && is_summary_head(line) {
            out.push(Vec::new());
            continue;
        }
        let Some(rest) = line.strip_prefix("  replaced word ") else { continue };
        let Some((n, rest)) = rest.split_once(": ") else { continue };
        let Ok(word) = n.parse::<usize>() else { continue };
        // OLD -> NEW (readers): the readers are the last parenthesis.
        let Some(open) = rest.rfind(" (") else { continue };
        let Some((old, new)) = rest[..open].split_once(" -> ") else { continue };
        if let Some(page) = out.last_mut() {
            page.push(Repl { word, old: old.to_owned(), new: new.to_owned() });
        }
    }
    out
}

fn is_summary_head(line: &str) -> bool {
    let Some(pos) = line.rfind(": ") else { return false };
    let tail = &line[pos + 2..];
    let mut it = tail.split(' ');
    matches!((it.next().map(|n| n.parse::<u64>().is_ok()), it.next(), it.next()), (Some(true), Some("words"), Some("in")))
}

/// The final words of each page of an `--expected` JSON, by line.
pub fn json_pages(v: &Value) -> Vec<Vec<Vec<(String, bool)>>> {
    let words = |l: &Value| -> Vec<(String, bool)> {
        l.get("words")
            .and_then(Value::as_array)
            .map(|ws| {
                ws.iter()
                    .map(|w| {
                        (
                            w.get("text").and_then(Value::as_str).unwrap_or("").to_owned(),
                            w.get("added").and_then(Value::as_bool).unwrap_or(false),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    v.get("pages")
        .and_then(Value::as_array)
        .map(|ps| {
            ps.iter()
                .map(|p| p.get("lines").and_then(Value::as_array).map(|ls| ls.iter().map(words).collect()).unwrap_or_default())
                .collect()
        })
        .unwrap_or_default()
}

/// The pages of a run: per page id, its final words and replacements; `None`
/// for a page whose group's run left no JSON. A folder without `json/` is a
/// folder of `<page_id>.txt` readings.
fn load_run(dir: &Path, groups: &[(String, Vec<String>)]) -> HashMap<String, Option<RunPage>> {
    let mut out = HashMap::new();
    let json_dir = dir.join("json");
    if !json_dir.is_dir() {
        for (_, ids) in groups {
            for id in ids {
                let page = std::fs::read_to_string(dir.join(format!("{id}.txt")))
                    .ok()
                    .map(|t| RunPage { raw: Some(t), ..RunPage::default() });
                out.insert(id.clone(), page);
            }
        }
        return out;
    }
    for (g, ids) in groups {
        let pages = std::fs::read_to_string(json_dir.join(format!("{g}.json")))
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .map(|v| json_pages(&v));
        let repls =
            std::fs::read_to_string(dir.join("logs").join(format!("{g}.err"))).map(|t| parse_summaries(&t)).unwrap_or_default();
        for (n, id) in ids.iter().enumerate() {
            let page = pages.as_ref().and_then(|p| p.get(n)).map(|lines| RunPage {
                lines: lines.clone(),
                replaced: repls.get(n).cloned().unwrap_or_default(),
                raw: None,
            });
            out.insert(id.clone(), page);
        }
    }
    out
}

/// The counts of one run against the base.
#[derive(Debug, Clone, Default)]
pub struct Against {
    pub pairs: [Pair; 3],
    /// Right per class in the base and in the run.
    pub base_right: [u64; 3],
    pub run_right: [u64; 3],
    pub base_present: [u64; 3],
    pub run_present: [u64; 3],
    pub repl_base: Repls,
    pub repl_run: Repls,
    /// Replacements of the run that the base did not make, judged; and the
    /// base's that the run did not make.
    pub repl_new: Repls,
    pub repl_lost: Repls,
    pub pages: u64,
    pub missing: u64,
}

impl Against {
    fn add(&mut self, o: &Self) {
        for c in 0..3 {
            self.pairs[c].add(&o.pairs[c]);
            self.base_right[c] += o.base_right[c];
            self.run_right[c] += o.run_right[c];
            self.base_present[c] += o.base_present[c];
            self.run_present[c] += o.run_present[c];
        }
        self.repl_base.add(&o.repl_base);
        self.repl_run.add(&o.repl_run);
        self.repl_new.add(&o.repl_new);
        self.repl_lost.add(&o.repl_lost);
        self.pages += o.pages;
        self.missing += o.missing;
    }
}

/// The key a replacement is matched by across runs.
fn key(r: &Repl) -> (&str, &str) {
    (r.old.as_str(), r.new.as_str())
}

/// One page compared: `base` and `run` placed on `refs`.
pub fn compare_page(al: &mut Aligner, refs: &[RefTok], base: Option<&RunPage>, run: Option<&RunPage>) -> Against {
    let mut a = Against { pages: 1, ..Against::default() };
    if base.is_none() || run.is_none() {
        a.missing = 1;
    }
    let bb = base.map(RunPage::built);
    let rb = run.map(RunPage::built);
    let be = eval(al, refs, bb.as_ref().map(|b| &b.reading));
    let re = eval(al, refs, rb.as_ref().map(|b| &b.reading));
    a.pairs = pair(refs, &be, &re);
    for (i, t) in refs.iter().enumerate() {
        if t.role != Role::Truth || t.text.is_none() {
            continue;
        }
        for c in classes_of(t) {
            a.base_right[c] += u64::from(be.right[i]);
            a.run_right[c] += u64::from(re.right[i]);
            a.base_present[c] += u64::from(be.present[i]);
            a.run_present[c] += u64::from(re.present[i]);
        }
    }
    let empty = Vec::new();
    let base_r = base.map_or(&empty, |p| &p.replaced);
    let run_r = run.map_or(&empty, |p| &p.replaced);
    // Multisets of keys, so a repeated replacement is matched once per copy.
    let count = |rs: &[Repl]| {
        let mut m: HashMap<(String, String), usize> = HashMap::new();
        for r in rs {
            *m.entry((r.old.clone(), r.new.clone())).or_default() += 1;
        }
        m
    };
    let (mut in_base, mut in_run) = (count(base_r), count(run_r));
    if let Some(b) = &bb {
        for r in base_r {
            let j = judge(r, b, &be, refs);
            a.repl_base.put(j);
            let k = key(r);
            match in_run.get_mut(&(k.0.to_owned(), k.1.to_owned())) {
                Some(n) if *n > 0 => *n -= 1,
                _ => a.repl_lost.put(j),
            }
        }
    }
    if let Some(b) = &rb {
        for r in run_r {
            let j = judge(r, b, &re, refs);
            a.repl_run.put(j);
            let k = key(r);
            match in_base.get_mut(&(k.0.to_owned(), k.1.to_owned())) {
                Some(n) if *n > 0 => *n -= 1,
                _ => a.repl_new.put(j),
            }
        }
    }
    a
}

/// The family and the variant of a synthetic page id (`family__variant-severity`).
fn family_variant(id: &str) -> (&str, &str) {
    let (family, rest) = id.split_once("__").unwrap_or((id, ""));
    (family, rest.split('-').next().unwrap_or(""))
}

/// Compare every run with the first over the pages of `pages_tsv`; the table,
/// and the per-page rows (TSV with the page id) if asked for.
pub fn run(refdir: &Path, pages_tsv: &Path, runs: &[(String, PathBuf)], per_page: bool) -> Result<(String, String), String> {
    if runs.len() < 2 {
        return Err("paired needs a base and at least one more --reader NAME=DIR".into());
    }
    let list = std::fs::read_to_string(pages_tsv).map_err(|e| format!("--pages: {e}"))?;
    let mut groups: Vec<(String, Vec<String>)> = Vec::new();
    for l in list.lines().filter(|l| !l.is_empty()) {
        let mut c = l.split('\t');
        let (Some(id), Some(g)) = (c.next(), c.next()) else { continue };
        match groups.iter_mut().find(|(x, _)| x == g) {
            Some((_, ids)) => ids.push(id.to_owned()),
            None => groups.push((g.to_owned(), vec![id.to_owned()])),
        }
    }
    let ids: Vec<String> = groups.iter().flat_map(|(_, ids)| ids.clone()).collect();
    let loaded: Vec<HashMap<String, Option<RunPage>>> = runs.iter().map(|(_, d)| load_run(d, &groups)).collect();
    let refs: Vec<Vec<RefTok>> = ids
        .iter()
        .map(|id| Ok(reference::load_tokens(refdir, id)?.iter().flat_map(ref_tok_of_json).collect()))
        .collect::<Result<_, String>>()?;
    let jobs: Vec<usize> = (0..ids.len()).collect();
    let per: Vec<Vec<Against>> = reference::par_map(&jobs, |&p, al| {
        let base = loaded[0].get(&ids[p]).and_then(Option::as_ref);
        (1..runs.len()).map(|r| compare_page(al, &refs[p], base, loaded[r].get(&ids[p]).and_then(Option::as_ref))).collect()
    });
    let mut totals: Vec<Against> = vec![Against::default(); runs.len() - 1];
    let mut rows = String::new();
    if per_page {
        rows.push_str("page\tfamily\tvariant\trun\tdigit_truth\tdigit_rw\tdigit_wr\tdigit_wwd\tall_truth\tall_rw\tall_wr\tall_wwd\trepl_new_wrong\trepl_lost_right\n");
    }
    for (p, page) in per.iter().enumerate() {
        for (r, a) in page.iter().enumerate() {
            totals[r].add(a);
            if per_page {
                let (f, v) = family_variant(&ids[p]);
                let (d, all) = (&a.pairs[1], &a.pairs[0]);
                let _ = writeln!(
                    rows,
                    "{}\t{f}\t{v}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    ids[p],
                    runs[r + 1].0,
                    d.truth(),
                    d.ord[1],
                    d.ord[2],
                    d.ord[4],
                    all.truth(),
                    all.ord[1],
                    all.ord[2],
                    all.ord[4],
                    a.repl_new.0[0][2],
                    a.repl_lost.0[0][1]
                );
            }
        }
    }
    Ok((render(&runs[0].0, &runs[1..].iter().map(|r| r.0.clone()).collect::<Vec<_>>(), &totals), rows))
}

const DEFINITIONS: &str = "Paired changes from the base run, per truth token of the reference (ordered placement as `panel score`):
rw = right in the base, wrong in the run; wr = wrong -> right; wws/wwd = wrong in both, same / different text; rr = right in both.
Order-free: pa = present in the base, absent in the run; ap = absent -> present.
Classes: all truth tokens; digit = digits and no letter; hasdigit = any digit.
Replacements (from --show-text summaries): right = every token of the word is on a truth token of its text; broke = Vision's word was the truth there.
new = the run made it and the base did not (same page, old and new text); lost = the base made it and the run did not.
";

/// The report.
pub fn render(base: &str, names: &[String], totals: &[Against]) -> String {
    let mut out = format!("{DEFINITIONS}base: {base}\n\n");
    let _ = writeln!(
        out,
        "{:<14} {:<9} {:>7} {:>8} {:>8} {:>6} {:>6} {:>6} {:>6} {:>6} {:>8} {:>8} {:>6} {:>6}",
        "run", "class", "truth", "base_ok", "run_ok", "rw", "wr", "wws", "wwd", "rr", "base_pr", "run_pr", "pa", "ap"
    );
    for (n, a) in names.iter().zip(totals) {
        for (c, class) in CLASSES.iter().enumerate() {
            let p = &a.pairs[c];
            let _ = writeln!(
                out,
                "{:<14} {:<9} {:>7} {:>8} {:>8} {:>6} {:>6} {:>6} {:>6} {:>6} {:>8} {:>8} {:>6} {:>6}",
                n,
                class,
                p.truth(),
                a.base_right[c],
                a.run_right[c],
                p.ord[1],
                p.ord[2],
                p.ord[3],
                p.ord[4],
                p.ord[0],
                a.base_present[c],
                a.run_present[c],
                p.free[1],
                p.free[2]
            );
        }
    }
    out.push_str("\nreplacements: n / right / wrong / broke (all words; words with a digit)\n");
    let _ = writeln!(out, "{:<14} {:<6} {:>22} {:>22}", "run", "set", "all", "digit");
    let fmt = |r: &[u64; 4]| format!("{}/{}/{}/{}", r[0], r[1], r[2], r[3]);
    for (n, a) in names.iter().zip(totals) {
        for (set, r) in [("base", &a.repl_base), ("run", &a.repl_run), ("new", &a.repl_new), ("lost", &a.repl_lost)] {
            let _ = writeln!(out, "{:<14} {:<6} {:>22} {:>22}", n, set, fmt(&r.0[0]), fmt(&r.0[1]));
        }
    }
    let mut pages: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    for (n, a) in names.iter().zip(totals) {
        pages.insert(n, (a.pages, a.missing));
    }
    out.push_str("\npages (and pages a run or the base has no reading of):");
    for (n, (p, m)) in pages {
        let _ = write!(out, " {n} {p} ({m})");
    }
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn truth(text: &str) -> Vec<RefTok> {
        let mut out = Vec::new();
        for l in text.lines() {
            for (k, w) in l.split_whitespace().enumerate() {
                out.push(RefTok {
                    role: Role::Truth,
                    text: Some(w.into()),
                    winner: Some(w.into()),
                    others: vec![],
                    kind: Kind::of(w),
                    starts_line: k == 0,
                });
            }
        }
        out
    }

    fn page(text: &str) -> RunPage {
        RunPage {
            lines: text.lines().map(|l| l.split_whitespace().map(|w| (w.to_owned(), false)).collect()).collect(),
            ..RunPage::default()
        }
    }

    #[test]
    fn a_raw_reading_is_sanitised_as_orderfree_reads_it() {
        let refs = truth("Total 120.50");
        let raw = RunPage { raw: Some("| **Total** | 120.50 |".into()), ..RunPage::default() };
        let a = compare_page(&mut Aligner::new(), &refs, Some(&raw), Some(&page("Total 120.50")));
        assert_eq!(a.base_present[0], 2, "the table markup and emphasis are not tokens");
        assert_eq!(a.pairs[0].free, [2, 0, 0, 0]);
    }

    #[test]
    fn transitions_are_counted_per_class() {
        let refs = truth("Total 120.50 due\nAcct A12 ok");
        let base = page("Total 120.50 dve\nAcct A12 ok");
        let run = page("Total 128.50 due\nAcct A17 ok");
        let a = compare_page(&mut Aligner::new(), &refs, Some(&base), Some(&run));
        // all: due wrong->right; 120.50 right->wrong; A12 right->wrong.
        assert_eq!(a.pairs[0].ord, [3, 2, 1, 0, 0]);
        // digit (digits and no letter): 120.50 only.
        assert_eq!(a.pairs[1].ord, [0, 1, 0, 0, 0]);
        // hasdigit: 120.50 and A12.
        assert_eq!(a.pairs[2].ord, [0, 2, 0, 0, 0]);
        assert_eq!((a.base_right[0], a.run_right[0]), (5, 4));
    }

    #[test]
    fn both_wrong_is_split_by_text() {
        let refs = truth("a 100 b 200");
        let base = page("a 10O b 2O0");
        let run = page("a 10O b 20O");
        let a = compare_page(&mut Aligner::new(), &refs, Some(&base), Some(&run));
        assert_eq!(a.pairs[1].ord, [0, 0, 0, 1, 1]);
    }

    #[test]
    fn a_missing_run_page_makes_its_tokens_wrong() {
        let refs = truth("x 5");
        let a = compare_page(&mut Aligner::new(), &refs, Some(&page("x 5")), None);
        assert_eq!(a.pairs[0].ord, [0, 2, 0, 0, 0]);
        assert_eq!(a.missing, 1);
    }

    #[test]
    fn summaries_give_replacements_per_page() {
        let err = [
            "orientation: 2 upright, 0 turned",
            "/x/a.jpg: 4 words in 1 lines, 1 blocks; 1 replaced, 0 disputed; 0 regroups and 0 insertions (not applied)",
            "  replaced word 2: 6.5% -> 6.3% (engine:paddle, engine:ovis)",
            "  reader engine:ovis (page): calls 1, failed 0, discarded 0, re-ordered 0, wall 1.00s",
            "/x/b.jpg: 0 words in 0 lines, 0 blocks; 0 replaced, 0 disputed; 0 regroups and 0 insertions (not applied)",
            "/x/c.jpg: 2 words in 1 lines, 1 blocks; 1 replaced, 0 disputed; 0 regroups and 0 insertions (not applied)",
            "  replaced word 0: a (b) -> c (engine:paddle)",
        ]
        .join("\n");
        let p = parse_summaries(&err);
        assert_eq!(p.len(), 3);
        assert_eq!(p[0], vec![Repl { word: 2, old: "6.5%".into(), new: "6.3%".into() }]);
        assert_eq!(p[1], Vec::new());
        assert_eq!(p[2], vec![Repl { word: 0, old: "a (b)".into(), new: "c".into() }]);
    }

    #[test]
    fn words_map_to_tokens_with_added_words_skipped() {
        let lines = vec![
            vec![("Contents.....1".to_owned(), false), ("new".to_owned(), true), ("x".to_owned(), false)],
            vec![("y".to_owned(), false)],
        ];
        let b = build(&lines);
        assert_eq!(b.reading.texts(), ["Contents", ".....", "1", "new", "x", "y"]);
        assert_eq!(b.kept, vec![0..3, 4..5, 5..6]);
    }

    #[test]
    fn replacements_are_judged_and_paired() {
        let refs = truth("Rate 6.3% and 7.1%");
        let mut base = page("Rate 6.3% and 7.1%");
        base.replaced = vec![Repl { word: 1, old: "6.5%".into(), new: "6.3%".into() }];
        let mut run = page("Rate 6.3% and 7.7%");
        run.replaced = vec![
            Repl { word: 1, old: "6.5%".into(), new: "6.3%".into() },
            Repl { word: 3, old: "7.1%".into(), new: "7.7%".into() },
        ];
        let a = compare_page(&mut Aligner::new(), &refs, Some(&base), Some(&run));
        // The base's one replacement is right; the run's second is wrong and broke Vision's right word.
        assert_eq!(a.repl_base.0[0], [1, 1, 0, 0]);
        assert_eq!(a.repl_run.0[0], [2, 1, 1, 1]);
        assert_eq!(a.repl_new.0[1], [1, 0, 1, 1]);
        assert_eq!(a.repl_lost.0[0], [0, 0, 0, 0]);
    }

    #[test]
    fn ids_give_family_and_variant() {
        assert_eq!(family_variant("rd_w2__motion_blur-mild"), ("rd_w2", "motion_blur"));
        assert_eq!(family_variant("blank_footer__clean"), ("blank_footer", "clean"));
    }
}
