//! `panel diag-missed`: where the words Vision misses are, and how much of
//! them scand's `--recover-missed` stage could get back, as counts.
//!
//! Every count is an order-free count ([`crate::orderfree`]: a reference
//! token is present if an equal unused reading token is on the page) with the
//! ordered score ([`crate::score`]) beside it; digits are the tokens with a
//! digit and no letter, other is every other token (words and punctuation).
//! Nothing here holds a page's text: the output is counts by page class and,
//! per page, a row with no page id.
//!
//! Per page the readings are those of [`super::free`] (`vision`, `pipeline`,
//! `ovis`, `paddle`, the recorded `default-run` and `recover-run`) and every
//! run asked for with `--extra NAME` (`RUN/missed/NAME/json/DPI.json`). From
//! them:
//!
//! - **vabs**: the truth tokens Vision lacks (`vabs/total`), and of those the
//!   ones Ovis has (alone), Paddle has (alone), both have, and nobody of the
//!   three local readers has (`vabs/nobody`: unreachable by any local reader);
//!   which of the other readings have them (`vabs/fixed/NAME`);
//! - **sets**: with `--cands NAME` (a run made with `--show-text`, whose
//!   `--expected` JSON holds every candidate of the stage with its text and
//!   gate), the candidates added to the default run's reading by sets (a
//!   gate's rejections, the words the cap would drop at one and at twice its
//!   limit, the rejected-for-witness words an Ovis or Paddle word equal to
//!   them could confirm): each set's present and unmatched counts, to be read
//!   against `set/base`. The sets are appended as lines of their own, one
//!   word each, so their reading order is not the page's: only the order-free
//!   count is meaningful for them.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use scand::correct::Aligner;
use scand::missed::{Gate, page_cap};

use super::{Cand, PageJob, Tally, flatten_lines, reading_of, replay};
use crate::consensus::Kind;
use crate::orderfree::{PageResult, page_free, read_page};
use crate::reading::{Reading, Tok};
use crate::score::Role;

/// `v` as (digits, other).
fn split(v: [u64; 3]) -> (u64, u64) {
    (v[0], v[1] + v[2])
}

fn bump(t: &mut Tally, key: &str, kind: Kind, n: u64) {
    t.add(key, kind, n);
}

fn put3(t: &mut Tally, key: &str, v: [u64; 3]) {
    for k in Kind::ALL {
        bump(t, key, k, v[k.index()]);
    }
}

fn one(t: &mut Tally, key: &str) {
    bump(t, key, Kind::Digits, 1);
}

/// The surplus of `have` over `base`: for each text, how many more times
/// `have` holds it than `base` does.
fn surplus(have: &[&str], base: &[&str]) -> HashMap<String, usize> {
    let mut out: HashMap<String, usize> = HashMap::new();
    for t in have {
        *out.entry((*t).to_owned()).or_default() += 1;
    }
    for t in base {
        if let Some(n) = out.get_mut(*t) {
            *n = n.saturating_sub(1);
        }
    }
    out.retain(|_, n| *n > 0);
    out
}

/// Use one of `text` from `avail`, if any is left.
fn take(avail: &mut HashMap<String, usize>, text: &str) -> bool {
    match avail.get_mut(text) {
        Some(n) if *n > 0 => {
            *n -= 1;
            true
        }
        _ => false,
    }
}

/// Which of the candidates that `keep` selects survive a cap of `cap` words,
/// as scand's `finish` keeps them: the strongest contrast first (no contrast
/// counts as the strongest), ties by position.
fn capped(cands: &[Cand], keep: &dyn Fn(usize, &Cand) -> bool, cap: usize) -> Vec<bool> {
    let mut idx: Vec<usize> = (0..cands.len()).filter(|&i| keep(i, &cands[i])).collect();
    if idx.len() > cap {
        let strength = |i: usize| cands[i].contrast.unwrap_or(f64::INFINITY);
        idx.sort_by(|&a, &b| strength(b).total_cmp(&strength(a)).then(a.cmp(&b)));
        idx.truncate(cap);
    }
    let mut out = vec![false; cands.len()];
    for i in idx {
        out[i] = true;
    }
    out
}

/// `base` with each of `words` appended as a line of its own.
fn with_lines(base: &Reading, words: &[&str]) -> Reading {
    let mut r = base.clone();
    for w in words {
        let at = r.toks.len();
        r.toks.push(Tok::plain(w));
        r.lines.push(at..at + 1);
    }
    r
}

/// The texts of a reading.
fn texts(r: &Reading) -> Vec<&str> {
    r.toks.iter().map(|t| t.text.as_str()).collect()
}

/// A page's candidate sets: name and member indices into the candidates.
fn candidate_sets(cands: &[Cand], pass1: usize, ovis: &[&str], paddle: &[&str], base: &[&str]) -> Vec<(String, Vec<usize>)> {
    let mut sets: Vec<(String, Vec<usize>)> = Vec::new();
    let by = |f: &dyn Fn(usize, &Cand) -> bool| -> Vec<usize> { (0..cands.len()).filter(|&i| f(i, &cands[i])).collect() };
    for g in Gate::ALL {
        let name = g.name();
        sets.push((format!("gate/{name}"), by(&|_, c| c.gate.as_deref() == Some(name))));
    }
    let added = |_: usize, c: &Cand| c.gate.is_none();
    sets.push(("gate/none".into(), by(&added)));
    let cap1 = page_cap(pass1);
    for (label, cap) in [("cap1", cap1), ("cap2", cap1.saturating_mul(2))] {
        let kept = capped(cands, &added, cap);
        sets.push((format!("{label}/added"), by(&|i, _| kept[i])));
        sets.push((format!("{label}/capped"), by(&|i, c| c.gate.is_none() && !kept[i])));
        sets.push((format!("{label}/capped/risky"), by(&|i, c| c.gate.is_none() && !kept[i] && c.risky)));
        sets.push((format!("{label}/capped/plain"), by(&|i, c| c.gate.is_none() && !kept[i] && !c.risky)));
    }
    // The witness's rejections, and which of them a word of Ovis or of Paddle
    // equal to them could confirm: any equal word on the page, or one more
    // than the default run holds (each used once).
    let witness = by(&|_, c| c.gate.as_deref() == Some("witness"));
    let member = |avail: &mut HashMap<String, usize>, i: usize| take(avail, &cands[i].text);
    let (mut sur_o, mut sur_p, mut sur_o2, mut sur_p2) =
        (surplus(ovis, base), surplus(paddle, base), surplus(ovis, base), surplus(paddle, base));
    let (mut o_sur, mut p_sur, mut e_sur, mut o_any, mut p_any, mut neither) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &i in &witness {
        let text = cands[i].text.as_str();
        let (in_o, in_p) = (ovis.contains(&text), paddle.contains(&text));
        if in_o {
            o_any.push(i);
        }
        if in_p {
            p_any.push(i);
        }
        if !in_o && !in_p {
            neither.push(i);
        }
        let by_o = member(&mut sur_o, i);
        let by_p = member(&mut sur_p, i);
        if by_o {
            o_sur.push(i);
        }
        if by_p {
            p_sur.push(i);
        }
        if member(&mut sur_o2, i) || member(&mut sur_p2, i) {
            e_sur.push(i);
        }
    }
    for (label, set) in [
        ("wit/all", &witness),
        ("wit/ovis_any", &o_any),
        ("wit/ovis_surplus", &o_sur),
        ("wit/paddle_any", &p_any),
        ("wit/paddle_surplus", &p_sur),
        ("wit/either_surplus", &e_sur),
        ("wit/neither", &neither),
    ] {
        sets.push((label.to_owned(), set.clone()));
    }
    // The relaxed rule with the cap on top: the words added in all, and the
    // new ones among them.
    for (label, set) in [("wit_ovis", &o_sur), ("wit_either", &e_sur)] {
        let allowed = |i: usize, c: &Cand| c.gate.is_none() || set.contains(&i);
        let unlimited = by(&allowed);
        sets.push((format!("{label}+unl/all"), unlimited));
        for (cap_label, cap) in [("cap1", cap1), ("cap2", cap1.saturating_mul(2))] {
            let kept = capped(cands, &allowed, cap);
            sets.push((format!("{label}+{cap_label}/all"), by(&|i, _| kept[i])));
            sets.push((format!("{label}+{cap_label}/new"), by(&|i, _| kept[i] && set.contains(&i))));
        }
    }
    sets
}

/// All counts of one page, under `ID|key` (ID is the page's id: the output
/// drops it before anything is printed).
pub fn analyse(al: &mut Aligner, job: &PageJob) -> Tally {
    let refs = &job.refs;
    let dump = &job.dump;
    let mut page = Tally::default();
    let mut readings: Vec<(String, Option<Reading>)> = Vec::new();
    let mut pass1 = 0;
    if let Some(vpage) = &job.vision {
        let rep = replay(vpage, dump);
        pass1 = rep.words.len();
        readings.push(("vision".into(), Some(reading_of(&rep.words, &rep.lines).0)));
        readings.push(("pipeline".into(), Some(reading_of(&rep.final_text, &rep.lines).0)));
        page.add(format!("state:{}", rep.ovis_page_state()), Kind::Digits, 1);
    } else {
        readings.push(("vision".into(), None));
        readings.push(("pipeline".into(), None));
        page.add("state:no Vision result", Kind::Digits, 1);
    }
    let ovis = dump.ovis.as_deref().and_then(|s| Reading::parse(s).ok());
    let pad: Vec<Reading> = dump.paddle.values().filter_map(|s| Reading::parse(s).ok()).collect();
    let paddle = (!dump.paddle.is_empty()).then(|| {
        let mut all = Reading::default();
        for r in &pad {
            let at = all.toks.len();
            all.toks.extend(r.toks.iter().cloned());
            all.lines.extend(r.lines.iter().map(|l| l.start + at..l.end + at));
        }
        all
    });
    readings.push(("ovis".into(), ovis.clone()));
    readings.push(("paddle".into(), paddle.clone()));
    let default_run = job.rec_a.as_ref().map(|lines| Reading::parse(&lines.join("\n")).unwrap_or_default());
    readings.push(("default-run".into(), default_run.clone()));
    let mut added: Vec<(String, Vec<String>)> = Vec::new();
    if let Some(lines) = &job.rec_b {
        let (flat, ranges) = flatten_lines(lines);
        let words: Vec<String> = flat.iter().map(|(w, _)| w.clone()).collect();
        readings.push(("recover-run".into(), Some(reading_of(&words, &ranges).0)));
        added.push(("recover-run".into(), flat.iter().filter(|(_, a)| *a).map(|(w, _)| w.clone()).collect()));
    } else {
        readings.push(("recover-run".into(), None));
    }
    for (name, lines) in &job.extra {
        match lines {
            Some(lines) => {
                let (flat, ranges) = flatten_lines(lines);
                let words: Vec<String> = flat.iter().map(|(w, _)| w.clone()).collect();
                readings.push((name.clone(), Some(reading_of(&words, &ranges).0)));
                added.push((name.clone(), flat.iter().filter(|(_, a)| *a).map(|(w, _)| w.clone()).collect()));
            }
            None => readings.push((name.clone(), None)),
        }
    }
    let results: Vec<(&str, PageResult)> =
        readings.iter().map(|(n, rd)| (n.as_str(), read_page(al, refs, rd.as_ref()))).collect();
    let result = |name: &str| results.iter().find(|(n, _)| *n == name).map(|(_, r)| r);

    let mut truth = [0_u64; 3];
    for t in refs.iter().filter(|t| t.role == Role::Truth) {
        truth[t.kind.index()] += 1;
    }
    put3(&mut page, "truth", truth);
    page.add("dpi", Kind::Digits, job.dpi);
    one(&mut page, "pages");
    for (n, r) in &results {
        put3(&mut page, &format!("r/{n}/present"), r.free.present);
        put3(&mut page, &format!("r/{n}/correct"), r.score.correct);
        put3(&mut page, &format!("r/{n}/unm"), r.free.unmatched);
        put3(&mut page, &format!("r/{n}/words"), r.free.words);
        if r.free.no_reading == 0 {
            one(&mut page, &format!("r/{n}/read"));
        }
    }
    for (n, words) in &added {
        for w in words {
            bump(&mut page, &format!("r/{n}/added"), Kind::of(w), 1);
        }
    }

    // Vision's absent tokens: who has them.
    if let (Some(v), Some(o), Some(d)) = (result("vision"), result("ovis"), result("paddle")) {
        let nobody: Vec<usize> =
            (0..refs.len()).filter(|&i| refs[i].role == Role::Truth && !v.present[i] && !o.present[i] && !d.present[i]).collect();
        for (i, t) in refs.iter().enumerate().filter(|(i, t)| t.role == Role::Truth && !v.present[*i]) {
            let k = t.kind;
            bump(&mut page, "vabs/total", k, 1);
            let key = match (o.present[i], d.present[i]) {
                (true, true) => "vabs/both",
                (true, false) => "vabs/ovis_only",
                (false, true) => "vabs/paddle_only",
                (false, false) => "vabs/nobody",
            };
            bump(&mut page, key, k, 1);
            for (n, r) in &results {
                if !matches!(*n, "vision" | "ovis" | "paddle") && r.present[i] {
                    bump(&mut page, &format!("vabs/fixed/{n}"), k, 1);
                }
            }
        }
        if let Some(cands) = &job.cands {
            let mut bag: HashMap<&str, usize> = HashMap::new();
            for c in cands {
                *bag.entry(c.text.as_str()).or_default() += 1;
            }
            for &i in &nobody {
                let text = refs[i].text.as_deref().unwrap_or("");
                if let Some(n) = bag.get_mut(text).filter(|n| **n > 0) {
                    *n -= 1;
                    bump(&mut page, "vabs/nobody_candidate", refs[i].kind, 1);
                }
            }
        }
    }

    // The candidate sets against the default run.
    if let (Some(cands), Some(base)) = (&job.cands, &default_run) {
        one(&mut page, "cpages");
        let (f0, _) = page_free(refs, Some(base));
        put3(&mut page, "set/base/present", f0.present);
        put3(&mut page, "set/base/unm", f0.unmatched);
        let base_texts = texts(base);
        let o_texts = ovis.as_ref().map(texts).unwrap_or_default();
        let p_texts = paddle.as_ref().map(texts).unwrap_or_default();
        for (name, members) in candidate_sets(cands, pass1, &o_texts, &p_texts, &base_texts) {
            let words: Vec<&str> = members.iter().map(|&i| cands[i].text.as_str()).collect();
            let (f, _) = if words.is_empty() { (f0, Vec::new()) } else { page_free(refs, Some(&with_lines(base, &words))) };
            for w in &words {
                bump(&mut page, &format!("set/{name}/n"), Kind::of(w), 1);
            }
            put3(&mut page, &format!("set/{name}/present"), f.present);
            put3(&mut page, &format!("set/{name}/unm"), f.unmatched);
        }
        // How many of the default run's absent tokens any candidate holds.
        let (_, present) = page_free(refs, Some(base));
        let mut bag: HashMap<&str, usize> = HashMap::new();
        for c in cands {
            *bag.entry(c.text.as_str()).or_default() += 1;
        }
        for (_, t) in refs.iter().enumerate().filter(|(i, t)| t.role == Role::Truth && !present[*i]) {
            bump(&mut page, "aabs/total", t.kind, 1);
            let text = t.text.as_deref().unwrap_or("");
            if let Some(n) = bag.get_mut(text).filter(|n| **n > 0) {
                *n -= 1;
                bump(&mut page, "aabs/candidate", t.kind, 1);
            }
        }
    }
    Tally(page.0.into_iter().map(|(k, v)| (format!("{}|{k}", job.id), v)).collect())
}

// ---- the tables ------------------------------------------------------------------------------

/// One page's counts.
#[derive(Debug, Default, Clone)]
pub struct PageRow {
    pub class: HashMap<String, String>,
    pub state: String,
    pub dpi: u64,
    pub m: BTreeMap<String, [u64; 3]>,
}

impl PageRow {
    fn get(&self, key: &str) -> [u64; 3] {
        self.m.get(key).copied().unwrap_or_default()
    }
}

/// The effective-dpi band of the same edges as the recorded-dpi band.
fn eff_band(dpi: u64) -> &'static str {
    match dpi {
        0..=100 => "<=100",
        101..=200 => "101-200",
        201..=300 => "201-300",
        _ => ">300",
    }
}

/// The pages of a run's tally, in the summary's order (a summary page the run
/// did not score is left out).
pub fn rows_of(total: &Tally, summary: &[HashMap<String, String>]) -> Vec<PageRow> {
    let mut by_id: HashMap<&str, PageRow> = HashMap::new();
    for (k, v) in &total.0 {
        let Some((id, key)) = k.split_once('|') else { continue };
        let row = by_id.entry(id).or_default();
        if let Some(state) = key.strip_prefix("state:") {
            state.clone_into(&mut row.state);
        } else if key == "dpi" {
            row.dpi = v[0];
        } else {
            row.m.insert(key.to_owned(), *v);
        }
    }
    summary
        .iter()
        .filter_map(|c| {
            let mut row = by_id.remove(c.get("page_id")?.as_str())?;
            row.class.clone_from(c);
            row.class.insert("dpi_eff".into(), eff_band(row.dpi).into());
            row.class.insert("ovis_state".into(), row.state.clone());
            Some(row)
        })
        .collect()
}

/// How many of the pages, taken from the one with the most down, hold `share`
/// of the total of `counts`.
pub fn pages_to_cover(counts: &[u64], share: f64) -> usize {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return 0;
    }
    let mut sorted = counts.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let need = share * total as f64;
    let mut sum = 0_u64;
    for (n, c) in sorted.iter().enumerate() {
        sum += c;
        if sum as f64 >= need {
            return n + 1;
        }
    }
    sorted.len()
}

fn pct(n: u64, d: u64) -> String {
    if d == 0 { "-".into() } else { format!("{:.1}", 100.0 * n as f64 / d as f64) }
}

fn sum(rows: &[&PageRow], key: &str) -> (u64, u64) {
    rows.iter().fold((0, 0), |(d, o), r| {
        let (a, b) = split(r.get(key));
        (d + a, o + b)
    })
}

fn diff(a: (u64, u64), b: (u64, u64)) -> (i64, i64) {
    (a.0 as i64 - b.0 as i64, a.1 as i64 - b.1 as i64)
}

fn ratio(gain: i64, false_adds: i64) -> String {
    if false_adds <= 0 {
        if gain > 0 { "inf".into() } else { "-".into() }
    } else {
        format!("{:.2}", gain as f64 / false_adds as f64)
    }
}

/// A table: left-aligned first column, the rest right-aligned.
fn table(head: &[&str], rows: &[Vec<String>]) -> String {
    let mut w: Vec<usize> = head.iter().map(|h| h.len()).collect();
    for r in rows {
        for (i, c) in r.iter().enumerate() {
            w[i] = w[i].max(c.chars().count());
        }
    }
    let line = |cells: Vec<&str>| {
        let mut s = String::new();
        for (i, c) in cells.iter().enumerate() {
            if i == 0 {
                let _ = write!(s, "{c:<width$}", width = w[0]);
            } else {
                let _ = write!(s, "  {c:>width$}", width = w[i]);
            }
        }
        s.push('\n');
        s
    };
    let mut out = line(head.to_vec());
    for r in rows {
        out.push_str(&line(r.iter().map(String::as_str).collect()));
    }
    out
}

const DIMS: [&str; 9] = ["dpi_band", "dpi_eff", "hw_grade", "hw_label", "orientation", "kind", "variant", "ovis_state", "all"];

/// The class dimensions that some page has a value for (a summary without
/// `hw_grade`, say, has none to tabulate by).
fn dims_of(rows: &[PageRow]) -> Vec<&'static str> {
    DIMS.iter().copied().filter(|d| *d == "all" || rows.iter().any(|r| r.class.get(*d).is_some_and(|v| !v.is_empty()))).collect()
}

fn groups<'a>(rows: &'a [PageRow], dim: &str) -> BTreeMap<String, Vec<&'a PageRow>> {
    let mut out: BTreeMap<String, Vec<&PageRow>> = BTreeMap::new();
    for r in rows {
        let v = if dim == "all" { "all".to_owned() } else { r.class.get(dim).cloned().unwrap_or_default() };
        out.entry(v).or_default().push(r);
    }
    out
}

fn pair(p: (u64, u64)) -> String {
    format!("{}/{}", p.0, p.1)
}

fn pct_pair(n: (u64, u64), d: (u64, u64)) -> String {
    format!("{}/{}", pct(n.0, d.0), pct(n.1, d.1))
}

/// Q1: Vision's absent tokens by page class and who has them.
fn absent_tables(rows: &[PageRow]) -> String {
    let head = [
        "class",
        "pages",
        "truth d/o",
        "vision free% d/o",
        "vision ord% d/o",
        "absent d/o",
        "ovis has d/o",
        "paddle has d/o",
        "nobody d/o",
        "fixed by default d/o",
    ];
    let mut out = String::new();
    for dim in dims_of(rows) {
        let _ = writeln!(out, "by {dim}:");
        let mut table_rows = Vec::new();
        for (name, rs) in groups(rows, dim) {
            let truth = sum(&rs, "truth");
            let (pres, corr) = (sum(&rs, "r/vision/present"), sum(&rs, "r/vision/correct"));
            let absent = sum(&rs, "vabs/total");
            let (oo, pp, both, nobody) =
                (sum(&rs, "vabs/ovis_only"), sum(&rs, "vabs/paddle_only"), sum(&rs, "vabs/both"), sum(&rs, "vabs/nobody"));
            let fixed = sum(&rs, "vabs/fixed/default-run");
            table_rows.push(vec![
                name,
                rs.len().to_string(),
                pair(truth),
                pct_pair(pres, truth),
                pct_pair(corr, truth),
                pair(absent),
                pair((oo.0 + both.0, oo.1 + both.1)),
                pair((pp.0 + both.0, pp.1 + both.1)),
                pair(nobody),
                pair(fixed),
            ]);
        }
        out.push_str(&table(&head, &table_rows));
        out.push('\n');
    }
    out
}

/// Q1: how many pages hold a share of the absent tokens.
fn concentration(rows: &[PageRow]) -> String {
    let mut out =
        String::from("concentration: pages needed (most absent tokens first) to hold a share of Vision's absent tokens\n");
    let head = ["tokens", "total", "50%", "80%", "95%", "top 10 pages", "pages with none"];
    let mut table_rows = Vec::new();
    let sel = |f: &dyn Fn((u64, u64)) -> u64| -> Vec<u64> { rows.iter().map(|r| f(split(r.get("vabs/total")))).collect() };
    let nobody = |f: &dyn Fn((u64, u64)) -> u64| -> Vec<u64> { rows.iter().map(|r| f(split(r.get("vabs/nobody")))).collect() };
    for (name, counts) in [
        ("all absent", sel(&|p| p.0 + p.1)),
        ("digit absent", sel(&|p| p.0)),
        ("other absent", sel(&|p| p.1)),
        ("nobody has (all)", nobody(&|p| p.0 + p.1)),
    ] {
        let total: u64 = counts.iter().sum();
        let mut sorted = counts.clone();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        let top10: u64 = sorted.iter().take(10).sum();
        table_rows.push(vec![
            name.to_owned(),
            total.to_string(),
            pages_to_cover(&counts, 0.5).to_string(),
            pages_to_cover(&counts, 0.8).to_string(),
            pages_to_cover(&counts, 0.95).to_string(),
            format!("{top10} ({}%)", pct(top10, total)),
            counts.iter().filter(|c| **c == 0).count().to_string(),
        ]);
    }
    out.push_str(&table(&head, &table_rows));
    let _ = writeln!(out, "pages: {}", rows.len());
    out
}

/// Q3: the runs' gains over the default run, by class.
fn run_tables(rows: &[PageRow], runs: &[String]) -> String {
    let head =
        ["class", "pages", "words added d/o", "gain d/o", "unmatched added d/o", "ordered correct d/o", "gain per false d/o"];
    let mut out = String::new();
    for run in runs {
        let _ = writeln!(out, "run {run}: against the default run (order-free tokens present, unmatched reading tokens)");
        for dim in dims_of(rows) {
            let _ = writeln!(out, "by {dim}:");
            let mut table_rows = Vec::new();
            for (name, rs) in groups(rows, dim) {
                let g = diff(sum(&rs, &format!("r/{run}/present")), sum(&rs, "r/default-run/present"));
                let u = diff(sum(&rs, &format!("r/{run}/unm")), sum(&rs, "r/default-run/unm"));
                let c = diff(sum(&rs, &format!("r/{run}/correct")), sum(&rs, "r/default-run/correct"));
                table_rows.push(vec![
                    name,
                    rs.len().to_string(),
                    pair(sum(&rs, &format!("r/{run}/added"))),
                    format!("{}/{}", g.0, g.1),
                    format!("{}/{}", u.0, u.1),
                    format!("{}/{}", c.0, c.1),
                    format!("{}/{}", ratio(g.0, u.0), ratio(g.1, u.1)),
                ]);
            }
            out.push_str(&table(&head, &table_rows));
        }
        out.push('\n');
    }
    out
}

/// Q3, Q4: the candidate sets against the default run.
fn set_tables(rows: &[PageRow]) -> String {
    let with: Vec<&PageRow> = rows.iter().filter(|r| r.m.contains_key("set/base/present")).collect();
    if with.is_empty() {
        return String::new();
    }
    let mut names: Vec<String> = with
        .iter()
        .flat_map(|r| r.m.keys())
        .filter_map(|k| k.strip_prefix("set/").and_then(|k| k.strip_suffix("/present")))
        .filter(|k| *k != "base")
        .map(str::to_owned)
        .collect();
    names.sort();
    names.dedup();
    let base_p = sum(&with, "set/base/present");
    let base_u = sum(&with, "set/base/unm");
    let mut out = format!("candidate sets added to the default run's reading ({} pages with candidates)\n", with.len());
    let head = ["set", "words d/o", "gain d/o", "unmatched added d/o", "gain per false d/o"];
    let mut table_rows = Vec::new();
    for n in &names {
        let g = diff(sum(&with, &format!("set/{n}/present")), base_p);
        let u = diff(sum(&with, &format!("set/{n}/unm")), base_u);
        table_rows.push(vec![
            n.clone(),
            pair(sum(&with, &format!("set/{n}/n"))),
            format!("{}/{}", g.0, g.1),
            format!("{}/{}", u.0, u.1),
            format!("{}/{}", ratio(g.0, u.0), ratio(g.1, u.1)),
        ]);
    }
    out.push_str(&table(&head, &table_rows));
    let _ = writeln!(
        out,
        "default run, those pages: present {} unmatched {}; truth tokens absent from it {}; of those a candidate (any gate) has {}; \
         absent from Vision, Ovis and Paddle {}, of those a candidate has {}",
        pair(base_p),
        pair(base_u),
        pair(sum(&with, "aabs/total")),
        pair(sum(&with, "aabs/candidate")),
        pair(sum(&with, "vabs/nobody")),
        pair(sum(&with, "vabs/nobody_candidate"))
    );
    out
}

/// The sets by page class, for the sets that matter.
fn set_by_class(rows: &[PageRow], sets: &[&str]) -> String {
    let with: Vec<&PageRow> = rows.iter().filter(|r| r.m.contains_key("set/base/present")).collect();
    let head = ["class", "pages", "words d/o", "gain d/o", "unmatched added d/o", "gain per false d/o"];
    let mut out = String::new();
    for set in sets {
        let _ = writeln!(out, "set {set}, by class:");
        for dim in ["dpi_band", "hw_grade", "ovis_state", "variant"].into_iter().filter(|d| dims_of(rows).contains(d)) {
            let _ = writeln!(out, "by {dim}:");
            let mut table_rows = Vec::new();
            let mut by: BTreeMap<String, Vec<&PageRow>> = BTreeMap::new();
            for r in &with {
                by.entry(r.class.get(dim).cloned().unwrap_or_default()).or_default().push(r);
            }
            for (name, rs) in by {
                let g = diff(sum(&rs, &format!("set/{set}/present")), sum(&rs, "set/base/present"));
                let u = diff(sum(&rs, &format!("set/{set}/unm")), sum(&rs, "set/base/unm"));
                table_rows.push(vec![
                    name,
                    rs.len().to_string(),
                    pair(sum(&rs, &format!("set/{set}/n"))),
                    format!("{}/{}", g.0, g.1),
                    format!("{}/{}", u.0, u.1),
                    format!("{}/{}", ratio(g.0, u.0), ratio(g.1, u.1)),
                ]);
            }
            out.push_str(&table(&head, &table_rows));
        }
        out.push('\n');
    }
    out
}

/// Every reading's totals.
fn reader_table(rows: &[PageRow], readers: &[String]) -> String {
    let all: Vec<&PageRow> = rows.iter().collect();
    let head = [
        "reading",
        "pages read",
        "truth d/o",
        "present d/o",
        "free% d/o",
        "ordered d/o",
        "ord% d/o",
        "unmatched d/o",
        "added d/o",
    ];
    let truth = sum(&all, "truth");
    let table_rows: Vec<Vec<String>> = readers
        .iter()
        .map(|n| {
            let (p, c, u) =
                (sum(&all, &format!("r/{n}/present")), sum(&all, &format!("r/{n}/correct")), sum(&all, &format!("r/{n}/unm")));
            vec![
                n.clone(),
                sum(&all, &format!("r/{n}/read")).0.to_string(),
                pair(truth),
                pair(p),
                pct_pair(p, truth),
                pair(c),
                pct_pair(c, truth),
                pair(u),
                pair(sum(&all, &format!("r/{n}/added"))),
            ]
        })
        .collect();
    table(&head, &table_rows)
}

/// The report of a run's counts (tables), and its per-page counts as TSV (no
/// page id; the rows are in the summary's order).
pub fn render_run(total: &Tally, summary: &[HashMap<String, String>], extra: &[String]) -> (String, String) {
    let rows = rows_of(total, summary);
    let mut readers: Vec<String> =
        ["vision", "pipeline", "ovis", "paddle", "default-run", "recover-run"].iter().map(|s| (*s).to_owned()).collect();
    readers.extend(extra.iter().cloned());
    let mut runs = vec!["recover-run".to_owned()];
    runs.extend(extra.iter().cloned());
    let mut out = String::from(
        "order-free counts (a reference token is present if an equal unused reading token is on the page) with the ordered score beside it;\n\
         d/o = digit tokens (digits, no letter) / other tokens (words and punctuation); the reference is the panel's (truth tokens only).\n\
         vabs = truth tokens absent from Vision; nobody = absent from Vision, Ovis and Paddle.\n\n",
    );
    out.push_str("readings, all pages\n");
    out.push_str(&reader_table(&rows, &readers));
    out.push('\n');
    out.push_str(&concentration(&rows));
    out.push('\n');
    out.push_str(&absent_tables(&rows));
    out.push_str(&run_tables(&rows, &runs));
    out.push_str(&set_tables(&rows));
    out.push('\n');
    out.push_str(&set_by_class(&rows, &["cap1/capped", "wit/ovis_surplus", "wit/either_surplus"]));

    let mut keys: Vec<&String> = rows.iter().flat_map(|r| r.m.keys()).collect();
    keys.sort();
    keys.dedup();
    let mut tsv = String::from("ord\tdpi_band\tdpi_eff\thw_grade\thw_label\torientation\tkind\tovis_state\tdpi");
    for k in &keys {
        let _ = write!(tsv, "\t{k}.d\t{k}.o");
    }
    tsv.push('\n');
    for (n, r) in rows.iter().enumerate() {
        let c = |d: &str| r.class.get(d).map_or("", String::as_str);
        let _ = write!(
            tsv,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            n + 1,
            c("dpi_band"),
            c("dpi_eff"),
            c("hw_grade"),
            c("hw_label"),
            c("orientation"),
            c("kind"),
            r.state,
            r.dpi
        );
        for k in &keys {
            let (d, o) = split(r.get(k));
            let _ = write!(tsv, "\t{d}\t{o}");
        }
        tsv.push('\n');
    }
    (out, tsv)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(text: &str, gate: Option<&str>, risky: bool, contrast: Option<f64>) -> Cand {
        Cand { text: text.into(), gate: gate.map(str::to_owned), risky, witnessed: false, contrast }
    }

    #[test]
    fn the_surplus_is_what_one_reading_holds_beyond_another() {
        let s = surplus(&["a", "a", "b", "c"], &["a", "c", "c"]);
        assert_eq!(s.get("a"), Some(&1));
        assert_eq!(s.get("b"), Some(&1));
        assert_eq!(s.get("c"), None);
        let mut s = s;
        assert!(take(&mut s, "a"));
        assert!(!take(&mut s, "a"), "each is used once");
        assert!(!take(&mut s, "zz"));
    }

    #[test]
    fn the_cap_keeps_the_strongest_as_scand_does() {
        let cands = vec![
            cand("a", None, false, Some(0.7)),
            cand("b", None, false, Some(0.9)),
            cand("c", Some("ink"), false, Some(5.0)),
            cand("d", None, false, None),
            cand("e", None, false, Some(0.9)),
        ];
        let none = |_: usize, c: &Cand| c.gate.is_none();
        // No contrast is the strongest; ties go to the earlier word; a gated word is not in it.
        assert_eq!(capped(&cands, &none, 2), [false, true, false, true, false]);
        assert_eq!(capped(&cands, &none, 3), [false, true, false, true, true]);
        assert_eq!(capped(&cands, &none, 99), [true, true, false, true, true]);
        assert_eq!(capped(&cands, &none, 0), [false; 5]);
    }

    #[test]
    fn the_sets_follow_the_gates_the_cap_and_the_witness() {
        let cands = vec![
            cand("10", Some("witness"), true, Some(1.0)),
            cand("11", Some("witness"), true, Some(1.0)),
            cand("12", Some("witness"), true, Some(1.0)),
            cand("word", None, false, Some(0.8)),
            cand("more", None, false, Some(0.7)),
            cand("last", Some("ink"), false, Some(0.9)),
        ];
        // Ovis holds 10 once more than the page's text does, and 11 as the page does.
        let sets: HashMap<String, Vec<usize>> =
            candidate_sets(&cands, 1, &["10", "11", "x"], &["12"], &["11"]).into_iter().collect();
        assert_eq!(sets["gate/witness"], [0, 1, 2]);
        assert_eq!(sets["gate/ink"], [5]);
        assert_eq!(sets["gate/none"], [3, 4]);
        assert_eq!(sets["wit/ovis_any"], [0, 1]);
        assert_eq!(sets["wit/ovis_surplus"], [0]);
        assert_eq!(sets["wit/paddle_surplus"], [2]);
        assert_eq!(sets["wit/either_surplus"], [0, 2]);
        assert_eq!(sets["wit/neither"], Vec::<usize>::new());
        // A page of one word has the floor of 24 words for a cap: nothing is capped.
        assert_eq!(sets["cap1/capped"], Vec::<usize>::new());
        assert_eq!(sets["cap1/added"], [3, 4]);
        // The relaxed witness adds its word; the strongest contrast keeps its place.
        assert_eq!(sets["wit_ovis+unl/all"], [0, 3, 4]);
        assert_eq!(sets["wit_ovis+cap1/new"], [0]);
    }

    #[test]
    fn a_small_cap_drops_the_faintest_words_into_the_capped_sets() {
        let cands: Vec<Cand> =
            (0..30).map(|i| cand(&format!("w{i}"), None, i % 2 == 0, Some(1.0 - f64::from(i) / 100.0))).collect();
        let sets: HashMap<String, Vec<usize>> = candidate_sets(&cands, 10, &[], &[], &[]).into_iter().collect();
        // The floor is 24: the six faintest (the last indices) go.
        assert_eq!(sets["cap1/capped"], (24..30).collect::<Vec<_>>());
        assert_eq!(sets["cap1/capped/risky"], [24, 26, 28]);
        assert_eq!(sets["cap1/capped/plain"], [25, 27, 29]);
        assert_eq!(sets["cap2/capped"], Vec::<usize>::new());
    }

    #[test]
    fn pages_hold_shares_of_the_total() {
        assert_eq!(pages_to_cover(&[], 0.5), 0);
        assert_eq!(pages_to_cover(&[0, 0], 0.5), 0);
        assert_eq!(pages_to_cover(&[1, 1, 1, 1], 0.5), 2);
        assert_eq!(pages_to_cover(&[50, 30, 10, 5, 5], 0.5), 1);
        assert_eq!(pages_to_cover(&[50, 30, 10, 5, 5], 0.8), 2);
        assert_eq!(pages_to_cover(&[50, 30, 10, 5, 5], 0.95), 4);
        assert_eq!(pages_to_cover(&[5, 50, 5, 10, 30], 1.0), 5);
    }

    #[test]
    fn the_rows_join_the_summary_and_the_output_holds_no_page_id() {
        let mut t = Tally::default();
        t.add("secret-page|truth", Kind::Digits, 3);
        t.add("secret-page|truth", Kind::Word, 7);
        t.add("secret-page|vabs/total", Kind::Word, 2);
        t.add("secret-page|vabs/nobody", Kind::Word, 1);
        t.add("secret-page|r/vision/present", Kind::Word, 5);
        t.add("secret-page|state:class A", Kind::Digits, 1);
        t.add("secret-page|dpi", Kind::Digits, 400);
        let summary: Vec<HashMap<String, String>> = vec![
            [("page_id", "secret-page"), ("dpi_band", ">300"), ("kind", "invoice")]
                .iter()
                .map(|(a, b)| ((*a).to_owned(), (*b).to_owned()))
                .collect(),
            [("page_id", "absent-page"), ("dpi_band", "<=100")].iter().map(|(a, b)| ((*a).to_owned(), (*b).to_owned())).collect(),
        ];
        let rows = rows_of(&t, &summary);
        assert_eq!(rows.len(), 1, "a summary page the run did not score is left out");
        assert_eq!(rows[0].class["dpi_eff"], ">300");
        assert_eq!(rows[0].state, "class A");
        let (text, tsv) = render_run(&t, &summary, &[]);
        assert!(!text.contains("secret-page") && !tsv.contains("secret-page"));
        assert!(text.contains("by dpi_band:") && text.contains(">300"));
        let mut lines = tsv.lines();
        let header: Vec<&str> = lines.next().unwrap().split('\t').collect();
        let row: Vec<&str> = lines.next().unwrap().split('\t').collect();
        assert_eq!(header.len(), row.len());
        let at = header.iter().position(|h| *h == "vabs/total.o").unwrap();
        assert_eq!(row[at], "2");
        let at = header.iter().position(|h| *h == "truth.d").unwrap();
        assert_eq!(row[at], "3");
    }

    #[test]
    fn a_set_is_appended_one_word_a_line() {
        let base = Reading::from_lines(&["a b", "c"]);
        let r = with_lines(&base, &["x", "y"]);
        assert_eq!(texts(&r), ["a", "b", "c", "x", "y"]);
        assert_eq!(r.lines, [0..2, 2..3, 3..4, 4..5]);
    }
}
