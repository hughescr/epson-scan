//! `panel diag-design`: counterfactuals on the same inputs as `panel diag`.
//!
//! `base` is the replay, in Vision layout order. `fixed` and `broken` are
//! paired truth-token changes against that baseline, not the net change on
//! each page. All rules abstain when the Ovis call is missing. `page-swap`
//! uses its text without boxes as a negative control. The `reflow` variants
//! change only line membership/order; `two` and `solo` variants change only
//! text, at existing boxes. These are alternative experiments, not stages
//! whose gains can be added. The only joint experiment is `reflow+two`.
//!
//! `edit` counts changed boxes by the *proposed* kind, judged on the frozen
//! baseline placement (including `neither` and `unscored`). `junction` checks
//! newly joined fragments against unique words, independently of placement.
//! `order/permutation` and `order/boundaries` isolate the two operations in
//! the real text layer. No reference text or order is used to choose edits or
//! permutations. All outputs are counters; no text, image, or identifier.
use std::collections::{HashMap, HashSet};

use scand::correct::{self, Aligner, Class, Vote};
use scand::pipeline::{self, Applied};
use scand::{layout, vision};

use crate::consensus::Kind;
use crate::reading::Reading;
use crate::score::{RefTok, Role, Seen, Verdict, page_detail};

use super::{PageJob, Replay, Tally, Who, holds, reading_of, replay, verdicts};

/// Two exact, informative flanks with one slot between them. Index before matching:
/// either ambiguity (including duplicate rows) makes the slot ineligible. Row edges
/// use two neighbours on the other side and must be edges in *both* readings.
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
enum Context<'a> {
    Inner(&'a str, &'a str),
    First(&'a str, &'a str),
    Last(&'a str, &'a str),
}

fn contexts<'a>(words: &'a [String], rows: &[Vec<usize>]) -> HashMap<Context<'a>, Option<usize>> {
    let mut out = HashMap::new();
    for row in rows {
        for (k, w) in row.iter().copied().enumerate() {
            if row.len() < 3 {
                continue;
            }
            let (a, b, make): (_, _, fn(&'a str, &'a str) -> Context<'a>) = if k == 0 {
                (1, 2, Context::First)
            } else if k + 1 == row.len() {
                (k - 2, k - 1, Context::Last)
            } else {
                (k - 1, k + 1, Context::Inner)
            };
            let (a, b) = (&words[row[a]], &words[row[b]]);
            if a == b || ![a, b].iter().all(|s| s.chars().any(char::is_alphanumeric)) {
                continue;
            }
            out.entry(make(a, b)).and_modify(|slot| *slot = None).or_insert(Some(w));
        }
    }
    out
}

/// Alternative hypotheses for the printed rows. A long line is never split to
/// make a proposed text fit. No reference, reader, or learned ordering is used.
fn physical_rows(rep: &Replay, page: &vision::Page) -> Vec<Vec<usize>> {
    let Some(layer) = &rep.prepared.text else { return vec![] };
    let mut lines: Vec<_> = rep
        .lines
        .iter()
        .filter(|r| !r.is_empty())
        .filter_map(|r| {
            let box_ = page.lines.get(layer.locate(r.start)?.line)?.bounds;
            Some((box_.y + box_.height / 2.0, box_.height, box_.x, r))
        })
        .collect();
    lines.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rows = Vec::new();
    let mut rest = lines.as_mut_slice();
    while let Some(&(y, height, _, _)) = rest.first() {
        let n = 1 + rest[1..].iter().take_while(|l| (l.0 - y).abs() <= 0.4 * height.min(l.1)).count();
        let (row, tail) = rest.split_at_mut(n);
        row.sort_by(|a, b| a.2.total_cmp(&b.2));
        rows.push(row.iter().flat_map(|l| l.3.clone()).collect());
        rest = tail;
    }
    rows
}

/// Use a proposal only if neither another hypothesis nor another Vision box
/// competes for either endpoint. Equal strings in different cells are not interchangeable.
fn local_map(words: &[String], layouts: &[Vec<Vec<usize>>], reader: &Reading) -> Vec<Option<usize>> {
    let other: Vec<_> = reader.toks.iter().map(|t| t.text.clone()).collect();
    let rows: Vec<_> = reader.lines.iter().map(|r| r.clone().collect()).collect();
    let idx = contexts(&other, &rows);
    let mut pairs = HashSet::new();
    for layout in layouts {
        for (context, slot) in contexts(words, layout) {
            if let (Some(v), Some(&Some(h))) = (slot, idx.get(&context)) {
                pairs.insert((v, h));
            }
        }
    }
    let mut nv = vec![0; words.len()];
    let mut nh = vec![0; other.len()];
    for &(v, h) in &pairs {
        nv[v] += 1;
        nh[h] += 1;
    }
    let mut out = vec![None; words.len()];
    for (v, h) in pairs {
        if nv[v] == 1 && nh[h] == 1 {
            out[v] = Some(h);
        }
    }
    out
}

fn paired(name: &str, refs: &[RefTok], before: &[Option<Verdict>], after: &[Option<Verdict>], t: &mut Tally) {
    for (i, r) in refs.iter().enumerate() {
        if let (Some(a), Some(b)) = (before[i], after[i])
            && a.is_correct() != b.is_correct()
        {
            t.add(format!("{name}/{}", if b.is_correct() { "fixed" } else { "broken" }), r.kind, 1);
        }
    }
}

/// Evaluate only *new* within-row junctions. Unique exact words in both tapes
/// locate the endpoints without a sequence alignment; uncertain or repeated
/// endpoints remain unscored. A single score gain cannot justify joining two
/// different printed lines in the PDF.
fn junctions(name: &str, refs: &[RefTok], rep: &Replay, rows: &[Vec<usize>], tally: &mut Tally) {
    let mut reference = HashMap::new();
    let mut line = 0;
    for (i, r) in refs.iter().enumerate() {
        line += usize::from(r.starts_line);
        if let Some(word) = r.text.as_deref() {
            reference.entry(word).and_modify(|p| *p = None).or_insert((r.role == Role::Truth).then_some((line, i)));
        }
    }
    let mut counts = HashMap::new();
    for w in &rep.final_text {
        *counts.entry(w.as_str()).or_insert(0usize) += 1;
    }
    let location = |i: usize| {
        let word = rep.final_text[i].as_str();
        (counts.get(word) == Some(&1)).then(|| reference.get(word).copied().flatten()).flatten()
    };
    let mut source = vec![0; rep.words.len()];
    for (line, r) in rep.lines.iter().enumerate() {
        source[r.clone()].fill(line);
    }
    for pair in rows.iter().flat_map(|r| r.windows(2)).filter(|p| source[p[0]] != source[p[1]]) {
        let outcome = match (location(pair[0]), location(pair[1])) {
            (Some((a, i)), Some((b, j))) if a == b && i + 1 == j => "consecutive",
            (Some((a, i)), Some((b, j))) if a == b && i < j => "same line gap",
            (Some(_), Some(_)) => "different line or reversed",
            _ => "unknown",
        };
        tally.add(format!("junction/{name}/{outcome}"), Kind::of(&rep.final_text[pair[1]]), 1);
    }
}

/// Score the actual TextLayer permutation and, independently, that permutation
/// with the original fragment boundaries restored. Tag the words with IDs so
/// two identical cell values cannot conceal a move or a drop.
fn order_probe(al: &mut Aligner, rep: &Replay, job: &PageJob, page: &vision::Page, baseline: &[Option<Verdict>], t: &mut Tally) {
    let ids = (0..rep.words.len()).map(|i| i.to_string()).collect();
    let tagged = pipeline::TextLayer::new(page.clone(), layout::group_page(page, &layout::Options::default()), ids);
    let pdf: Vec<Vec<usize>> =
        tagged.lines().iter().map(|l| l.words.iter().map(|w| w.text.parse().expect("ordinal")).collect()).collect();
    junctions("pdf", &job.refs, rep, &pdf, t);
    let mut source_line = vec![0; rep.words.len()];
    for (l, r) in rep.lines.iter().enumerate() {
        source_line[r.clone()].fill(l);
    }
    let seq: Vec<usize> = pdf.iter().flatten().copied().collect();
    let mut sorted = seq.clone();
    sorted.sort_unstable();
    let permuted = !seq.iter().copied().eq(0..rep.words.len());
    let complete = sorted.iter().copied().eq(0..rep.words.len());
    t.add("order/complete permutation pages", Kind::Word, u64::from(complete));
    t.add("order/flat order changed pages", Kind::Word, u64::from(permuted));
    let texts: Vec<_> = seq.iter().map(|&i| rep.final_text[i].clone()).collect();
    let mut at = 0;
    let mut fragments = Vec::new();
    let mut rows = Vec::new();
    for row in &pdf {
        rows.push(at..at + row.len());
        for frag in row.chunk_by(|a, b| source_line[*a] == source_line[*b]) {
            fragments.push(at..at + frag.len());
            at += frag.len();
        }
    }
    let (r, _) = reading_of(&texts, &fragments);
    let (_, s) = page_detail(al, &job.refs, Some(&r), None);
    let frag = verdicts(&job.refs, &s, &r);
    paired("order/permutation", &job.refs, baseline, &frag, t);
    let (r, _) = reading_of(&texts, &rows);
    let (sc, s) = page_detail(al, &job.refs, Some(&r), None);
    t.score("order/pdf", &sc);
    let actual = verdicts(&job.refs, &s, &r);
    paired("order/boundaries", &job.refs, &frag, &actual, t);
    paired("order/total", &job.refs, baseline, &actual, t);
    if let Some(rec) = &job.rec_a {
        let rd = Reading::parse(&rec.join("\n")).unwrap_or_default();
        let (_, seen) = page_detail(al, &job.refs, Some(&rd), None);
        paired("order/pdf-to-recorded", &job.refs, &actual, &verdicts(&job.refs, &seen, &rd), t);
    }
    // Independent order check: only adjacencies of two different, unique, exact
    // words that are consecutive on the same truth line. No DP placement at all.
    let unique = |words: &[&str]| {
        let mut m = HashMap::new();
        for s in words {
            *m.entry(s.to_string()).or_insert(0) += 1;
        }
        m
    };
    let texts: Vec<_> = rep.final_text.iter().map(String::as_str).collect();
    let vc = unique(&texts);
    let rc = unique(&job.refs.iter().filter_map(|r| r.text.as_deref()).collect::<Vec<_>>());
    let mut pdf_pos = vec![None; texts.len()];
    for (j, &i) in seq.iter().enumerate() {
        pdf_pos[i] = Some(j);
    }
    let vi: HashMap<_, _> = texts.iter().enumerate().map(|(i, &s)| (s, i)).collect();
    for pair in job.refs.windows(2) {
        if pair[1].starts_line || pair.iter().any(|r| r.role != Role::Truth) {
            continue;
        }
        let (Some(a), Some(b)) = (pair[0].text.as_deref(), pair[1].text.as_deref()) else { continue };
        if [a, b].iter().any(|s| rc.get(*s) != Some(&1) || vc.get(*s) != Some(&1)) {
            continue;
        }
        let (i, j) = (vi[a], vi[b]);
        let (Some(p), Some(q)) = (pdf_pos[i], pdf_pos[j]) else { continue };
        let key = match (i + 1 == j, p + 1 == q) {
            (true, false) => "lost",
            (false, true) => "gained",
            _ => "unchanged",
        };
        t.add(format!("order/unique adjacency {key}"), pair[1].kind, 1);
    }
}

/// Number of distinct within-line bigrams shared with the reader. Repeating a
/// convenient pair in a hallucinated table cannot increase the count.
fn support(words: &[String], rows: &[Vec<usize>], evidence: &HashSet<(&str, &str)>) -> usize {
    rows.iter()
        .flat_map(|row| row.windows(2))
        .map(|p| (words[p[0]].as_str(), words[p[1]].as_str()))
        .filter(|pair| evidence.contains(pair))
        .collect::<HashSet<_>>()
        .len()
}

fn row_reading(words: &[String], rows: &[Vec<usize>]) -> Reading {
    let mut ordered = Vec::with_capacity(words.len());
    let mut ranges = Vec::with_capacity(rows.len());
    for row in rows {
        let start = ordered.len();
        ordered.extend(row.iter().map(|&i| words[i].clone()));
        ranges.push(start..ordered.len());
    }
    reading_of(&ordered, &ranges).0
}

/// Join only whole Vision fragments whose physical row occurs uniquely as an
/// *entire* Ovis line. Keep all other fragments as-is. The earliest original
/// fragment owns the joint row; this need not be its leftmost fragment.
fn exact_rows(words: &[String], original: &[Vec<usize>], physical: &[Vec<usize>], ovis: &Reading) -> Vec<Vec<usize>> {
    let mut observed = HashMap::new();
    for row in &ovis.lines {
        let key: Vec<_> = ovis.toks[row.clone()].iter().map(|t| t.text.as_str()).collect();
        *observed.entry(key).or_insert(0usize) += 1;
    }
    let mut candidates = HashMap::new();
    for row in physical.iter().filter(|row| row.len() >= 3) {
        let key: Vec<_> = row.iter().map(|&i| words[i].as_str()).collect();
        if observed.get(&key) == Some(&1) {
            candidates.entry(key).and_modify(|p| *p = None).or_insert(Some(row));
        }
    }
    let mut joined = vec![None; words.len()];
    for row in candidates.values().flatten() {
        let owner = row.iter().copied().min();
        for &i in *row {
            joined[i] = Some((owner == Some(i), *row));
        }
    }
    original
        .iter()
        .filter_map(|line| {
            let first = *line.first()?;
            match joined[first] {
                None => Some(line.clone()),
                Some((true, row)) => Some(row.clone()),
                Some(_) => None,
            }
        })
        .collect()
}

/// Never move a fragment across an unverified line. Partition source order
/// into the smallest intervals closed under membership of a physical row.
/// Reflow an interval only if its entire physical tape is a consecutive run
/// of unique, verbatim Ovis lines. Otherwise keep its original lines intact.
fn closed_rows(words: &[String], original: &[Vec<usize>], physical: &[Vec<usize>], ovis: &Reading) -> Vec<Vec<usize>> {
    if physical.iter().map(Vec::len).sum::<usize>() != words.len() {
        return original.to_vec();
    }
    let mut by_text = HashMap::new();
    for (i, line) in ovis.lines.iter().enumerate() {
        let key: Vec<_> = ovis.toks[line.clone()].iter().map(|t| t.text.as_str()).collect();
        by_text.entry(key).and_modify(|slot| *slot = None).or_insert(Some(i));
    }
    let mut intervals = Vec::new();
    let mut matches = Vec::new();
    let mut uses = vec![0; ovis.lines.len()];
    for (i, row) in physical.iter().enumerate() {
        let key: Vec<_> = row.iter().map(|&w| words[w].as_str()).collect();
        let id = by_text.get(&key).copied().flatten().filter(|_| row.len() >= 3);
        if let Some(id) = id {
            uses[id] += 1;
        }
        matches.push(id);
        if let (Some(&lo), Some(&hi)) = (row.iter().min(), row.iter().max()) {
            intervals.push((lo, hi, i));
        }
    }
    intervals.sort_unstable();
    let mut out = Vec::new();
    let mut start = 0;
    while start < intervals.len() {
        let mut end = start + 1;
        let mut hi = intervals[start].1;
        while end < intervals.len() && intervals[end].0 <= hi {
            hi = hi.max(intervals[end].1);
            end += 1;
        }
        let mut rows: Vec<_> = intervals[start..end].iter().map(|r| r.2).collect();
        rows.sort_unstable();
        let first = matches[rows[0]];
        let verified = first.is_some_and(|f| {
            rows.iter().enumerate().all(|(k, &r)| r == rows[0] + k && matches[r] == Some(f + k) && uses[f + k] == 1)
        });
        if verified {
            out.extend(rows.iter().map(|&r| physical[r].clone()));
        } else {
            let lo = intervals[start].0;
            let line = original.partition_point(|r| r.last().is_none_or(|&w| w < lo));
            out.extend(original[line..].iter().take_while(|r| r.first().is_some_and(|&w| w <= hi)).cloned());
        }
        start = end;
    }
    out
}

/// Negative control (trust Ovis completely) and constructive control (use it
/// for order only; export exactly the same Vision words). Neither sees truth.
fn order_control(
    al: &mut Aligner,
    job: &PageJob,
    rep: &Replay,
    layouts: &[Vec<Vec<usize>>; 2],
    o: &Reading,
    baseline: &[Option<Verdict>],
    t: &mut Tally,
) -> bool {
    let (_, seen) = page_detail(al, &job.refs, Some(o), None);
    let ov = verdicts(&job.refs, &seen, o);
    paired("page-swap", &job.refs, baseline, &ov, t);
    // A wrong or missing truth token need not be a transcription error: bound
    // how many Ovis wins can be accounted for by leftover exact occurrences.
    let mut bag: HashMap<&str, usize> = HashMap::new();
    let base = reading_of(&rep.final_text, &rep.lines).0;
    for tok in &base.toks {
        *bag.entry(&tok.text).or_default() += 1;
    }
    for (r, v) in job.refs.iter().zip(baseline) {
        if v.is_some_and(Verdict::is_correct)
            && let Some(n) = r.text.as_deref().and_then(|s| bag.get_mut(s))
        {
            *n = n.saturating_sub(1);
        }
    }
    for (i, r) in job.refs.iter().enumerate() {
        if baseline[i].is_some_and(|v| !v.is_correct())
            && holds(&ov, i)
            && let Some(n) = r.text.as_deref().and_then(|s| bag.get_mut(s))
            && *n > 0
        {
            *n -= 1;
            t.add("page-swap/fixed with spare exact baseline occurrence", r.kind, 1);
        }
    }
    let evidence: HashSet<_> =
        o.lines.iter().flat_map(|r| o.toks[r.clone()].windows(2)).map(|w| (w[0].text.as_str(), w[1].text.as_str())).collect();
    let closed = closed_rows(&rep.words, &layouts[0], &layouts[1], o);
    if closed != layouts[0] {
        let r = row_reading(&rep.final_text, &closed);
        let (_, s) = page_detail(al, &job.refs, Some(&r), None);
        paired("reflow-closed", &job.refs, baseline, &verdicts(&job.refs, &s, &r), t);
        t.add("reflow-closed/pages", Kind::Word, 1);
        junctions("closed", &job.refs, rep, &closed, t);
    }
    let exact = exact_rows(&rep.words, &layouts[0], &layouts[1], o);
    if exact != layouts[0] {
        let r = row_reading(&rep.final_text, &exact);
        let (_, s) = page_detail(al, &job.refs, Some(&r), None);
        paired("reflow-exact", &job.refs, baseline, &verdicts(&job.refs, &s, &r), t);
        t.add("reflow-exact/pages", Kind::Word, 1);
        junctions("exact", &job.refs, rep, &exact, t);
    }
    let natural = support(&rep.words, &layouts[0], &evidence);
    let physical = support(&rep.words, &layouts[1], &evidence);
    if physical < natural + 3 {
        return false;
    }
    t.add("reflow/pages", Kind::Word, 1);
    let rd = row_reading(&rep.final_text, &layouts[1]);
    let (_, seen) = page_detail(al, &job.refs, Some(&rd), None);
    let after = verdicts(&job.refs, &seen, &rd);
    paired("reflow", &job.refs, baseline, &after, t);
    junctions("reflow", &job.refs, rep, &layouts[1], t);
    let ow = o.texts();
    let count_matches = |al: &mut Aligner, words: &[&str]| {
        al.align(words, &ow).ok().map(|ops| ops.iter().filter(|op| matches!(op, correct::Op::Same { .. })).count())
    };
    let raw = reading_of(&rep.words, &rep.lines).0;
    let row = row_reading(&rep.words, &layouts[1]);
    let total = raw.len().max(o.len()).max(row.len());
    if let (Some(old), Some(new)) = (count_matches(al, &raw.texts()), count_matches(al, &row.texts()))
        && new * 100 >= total * 85
        && new * 100 >= old * 100 + total * 15
    {
        paired("reflow-guarded", &job.refs, baseline, &after, t);
        t.add("reflow-guarded/pages", Kind::Word, 1);
        junctions("guarded", &job.refs, rep, &layouts[1], t);
    }
    paired(&format!("state/{}/reflow", rep.ovis_page_state()), &job.refs, baseline, &after, t);
    true
}

pub(super) fn analyse(al: &mut Aligner, job: &PageJob) -> Tally {
    let mut t = Tally::default();
    let Some(page) = &job.vision else {
        t.add("skipped/no vision", Kind::Word, 1);
        return t;
    };
    let rep = replay(page, &job.dump);
    let (rd, map) = reading_of(&rep.final_text, &rep.lines);
    let (sc, seen) = page_detail(al, &job.refs, Some(&rd), None);
    let baseline = verdicts(&job.refs, &seen, &rd);
    t.score("base", &sc);
    order_probe(al, &rep, job, page, &baseline, &mut t);
    let state = rep.ovis_page_state();
    t.add(format!("state/{state}/pages"), Kind::Word, 1);
    if let Some(rec) = &job.rec_check {
        let mut a: Vec<_> = rep.final_text.iter().collect();
        let mut b: Vec<_> = rec.iter().collect();
        a.sort_unstable();
        b.sort_unstable();
        t.add("check/recorded bag equal", Kind::Word, u64::from(a == b));
    }
    let Some(o) = job.dump.ovis.as_deref().and_then(|s| Reading::parse(s).ok()) else { return t };
    if !correct::fits(rep.words.len(), o.len()) {
        return t;
    }
    let original = rep.lines.iter().filter(|r| !r.is_empty()).map(|r| r.clone().collect()).collect();
    let physical = physical_rows(&rep, page);
    let layouts = [original, physical];
    let reflow = order_control(al, job, &rep, &layouts, &o, &baseline, &mut t);
    let local = local_map(&rep.words, &layouts, &o);
    let mut strict = rep.final_text.clone();
    let mut similar = strict.clone();
    let mut solo = strict.clone();
    let mut gross = strict.clone();
    let mut direct = vec![None; rep.words.len()];
    let mut occurrences = vec![0; rep.words.len()];
    for r in &map {
        for w in r.clone() {
            occurrences[w] += 1;
        }
    }
    for (i, s) in seen.iter().enumerate() {
        if job.refs[i].role == Role::Truth
            && let Seen::Word { cand, .. } = s
            && map[*cand].len() == 1
        {
            let w = map[*cand].start;
            if occurrences[w] == 1 {
                direct[w] = Some(i);
            }
        }
    }
    if let Some(out) = &rep.outcome
        && let Some(idx) = rep.calls.iter().find(|c| c.who == Who::Ovis).and_then(|c| c.reading)
        && let Some(b) = out.reordered.iter().find(|b| b.in_order.reading == idx)
    {
        for (k, n) in
            [("original differences", b.in_order.differing), ("permuted differences", b.differing), ("denominator", b.total)]
        {
            t.add(format!("B/{k}"), Kind::Word, n as u64);
        }
    }
    // Inversions of pairs of exact context-matched (not disputed) words certify
    // a real permutation of locally consistent fragments, without the reference.
    let anchors: Vec<_> = local.iter().enumerate().filter_map(|(v, h)| h.filter(|&h| rep.words[v] == o.toks[h].text)).collect();
    t.add(format!("state/{state}/inverted anchor pages"), Kind::Word, u64::from(anchors.windows(2).any(|w| w[0] > w[1])));
    let paddle: HashSet<_> = rep.calls.iter().filter(|c| c.who == Who::Paddle).filter_map(|c| c.reading).collect();
    for (v, h) in local.into_iter().enumerate() {
        let Some(h) = h else { continue };
        let new = &o.toks[h].text;
        let old = &rep.words[v];
        if old == new
            || rep.final_text[v] != *old
            || (o.toks[h].hw || o.toks[h].unreadable)
            || matches!(rep.applied[v], Applied::CountDispute)
            || correct::differ_in_count(old, new)
        {
            continue;
        }
        let vote = rep.outcome.as_ref().and_then(|out| out.votes_for(v).iter().find(|vote| paddle.contains(&vote.reading)));
        let agrees = vote.is_some_and(|v| {
            v.class == Class::InOrder && !v.moved && !v.beside_insertion && matches!(&v.vote,Vote::Different(s) if s==new)
        });
        if agrees {
            strict[v].clone_from(new);
            if correct::is_similar(old, new) {
                similar[v].clone_from(new);
            }
        }
        let veto = vote.is_some_and(|v| matches!(v.vote, Vote::Same) || matches!(&v.vote,Vote::Different(s) if s!=new));
        if !agrees && veto {
            continue;
        }
        solo[v].clone_from(new);
        let gross_digit = matches!(Kind::of(new), Kind::Digits) && !old.chars().any(char::is_numeric);
        if agrees || gross_digit {
            gross[v].clone_from(new);
        }
        let label = if agrees {
            "two"
        } else if gross_digit {
            "solo-gross"
        } else {
            "solo-other"
        };
        let key = match direct[v] {
            Some(i) if job.refs[i].text.as_ref() == Some(new) => "right",
            Some(i) if job.refs[i].text.as_ref() == Some(old) => "broke",
            Some(_) => "neither",
            None => "unscored",
        };
        t.add(format!("edit/{label}/{key}"), Kind::of(new), 1);
        if agrees && correct::is_similar(old, new) {
            t.add(format!("edit/two-similar/{key}"), Kind::of(new), 1);
        }
    }
    let combined = if reflow { row_reading(&strict, &layouts[1]) } else { reading_of(&strict, &rep.lines).0 };
    let (_, seen) = page_detail(al, &job.refs, Some(&combined), None);
    paired("reflow+two", &job.refs, &baseline, &verdicts(&job.refs, &seen, &combined), &mut t);
    for (name, words) in [("two-similar", similar), ("two", strict), ("two+gross", gross), ("two+solo", solo)] {
        if words == rep.final_text {
            continue;
        }
        let (rd, _) = reading_of(&words, &rep.lines);
        let (_, s) = page_detail(al, &job.refs, Some(&rd), None);
        let after = verdicts(&job.refs, &s, &rd);
        paired(name, &job.refs, &baseline, &after, &mut t);
        paired(&format!("state/{state}/{name}"), &job.refs, &baseline, &after, &mut t);
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_reordered_lines_but_not_repeated_contexts() {
        let v = "rate x total\nleft y right\nleft z right";
        let o = Reading::parse("left one right\nleft two right\nrate 89 total").unwrap();
        let words: Vec<_> = v.split_whitespace().map(String::from).collect();
        let layout = vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]];
        let m = local_map(&words, &[layout], &o);
        assert_eq!((m[1], m[4], m[7]), (Some(7), None, None));
    }
    #[test]
    fn closed_zone_requires_every_crossed_line_and_reader_order() {
        let words: Vec<_> = "north subtotal south subtotal 100 200 next".split_whitespace().map(String::from).collect();
        let src = vec![vec![0, 1], vec![2, 3], vec![4], vec![5], vec![6]];
        let phys = vec![vec![0, 1, 4], vec![2, 3, 5], vec![6]];
        let check = |o: &str| closed_rows(&words, &src, &phys, &Reading::parse(o).unwrap());
        assert_eq!(check("north subtotal 100\nsouth subtotal 200"), phys);
        assert_eq!(check("north subtotal 100\nsouth subtotal 300"), src);
        assert_eq!(check("south subtotal 200\nnorth subtotal 100"), src);
        assert_eq!(check("north subtotal 100\nextra row\nsouth subtotal 200"), src);
    }

    #[test]
    fn exact_reflow_retains_unmatched_lines_and_duplicate_values() {
        let words: Vec<_> = "A B C end 2 2 3".split_whitespace().map(String::from).collect();
        let source = vec![vec![0, 1], vec![2, 3], vec![4], vec![5, 6]];
        let rows = vec![vec![0, 1, 4], vec![2, 3, 5, 6]];
        assert_eq!(
            exact_rows(&words, &source, &rows, &Reading::parse("A B 2\nC 1").unwrap()),
            [vec![0, 1, 4], vec![2, 3], vec![5, 6]]
        );
        assert_eq!(exact_rows(&words, &source, &rows, &Reading::parse("A B 2\nA B 2").unwrap()), source);
    }

    #[test]
    fn boundary_and_content_changes_are_counted_per_truth_token_not_net() {
        let refs: Vec<_> = ["2", "10"]
            .into_iter()
            .map(|s| RefTok {
                role: Role::Truth,
                text: Some(s.into()),
                winner: None,
                others: vec![],
                kind: Kind::Digits,
                starts_line: false,
            })
            .collect();
        let a = [Some(Verdict::Correct), Some(Verdict::Missed)];
        let b = [Some(Verdict::Wrong), Some(Verdict::Joined)];
        let mut tally = Tally::default();
        paired("trial", &refs, &a, &b, &mut tally);
        assert_eq!(tally.0["trial/fixed"], [1, 0, 0]);
        assert_eq!(tally.0["trial/broken"], [1, 0, 0]);
    }

    #[test]
    fn competing_boxes_cannot_claim_one_reader_token() {
        let words: Vec<_> = "alpha 1 bravo alpha 2 bravo".split_whitespace().map(String::from).collect();
        let o = Reading::parse("alpha 9 bravo").unwrap();
        let m = local_map(&words, &[vec![vec![0, 1, 2]], vec![vec![3, 4, 5]]], &o);
        assert!(m.iter().all(Option::is_none));
    }
}
