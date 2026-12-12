//! Scoring any reading against the reference.
//!
//! The candidate's order of lines is decided once, on the whole reference
//! (every token with a text, the reference's lines intact): the candidate is
//! placed as a panel reading is placed on a backbone ([`consensus::place`]: in
//! its own order or with its lines re-ordered on evidence, whichever matches
//! more), and its lines are taken in that order. The words are then placed
//! in that fixed order (merges, splits and line-end hyphens are joins), in
//! two steps so that a word cannot be taken from a truth token by a token
//! next to it that is not truth:
//!
//! 1. on the truth tokens only;
//! 2. the candidate's words left over, on the other tokens with a text.
//!
//! Both steps keep the reference's line boundaries (a line that starts with a
//! review token still ends where it ends).
//!
//! Placement tolerates order only as far as the evidence goes. A candidate
//! that reads a table in column blocks (as Apple Vision's layout does) is
//! scored by this order-tolerant token placement: a cell whose line cannot
//! be put in its row is wrong or missed although the candidate read it. The
//! score counts such tokens apart, per page, as *order-limited*: truth tokens
//! wrong or missed whose text is among the candidate's words placed nowhere.
//! With `--geometry` (`<page_id>.json` in Apple Vision's form next to each
//! reading), the candidate is taken in scand's layout order, rebuilt into
//! geometric rows where the panel's readers confirm a junction
//! ([`crate::rows`]), and placed with its line boxes, as the consensus places
//! Vision.
//!
//! A reference token whose text holds several words (a split, or a human
//! ruling such as `one two`) counts as one token per word. Per reference
//! token:
//!
//! - **truth** (settled, probable, or ruled to a text): *correct* if the
//!   candidate's word there is the same text, or a join of the same
//!   characters (counted apart as *joined*), *wrong* if it is another text
//!   or `[?]`, *missed* if it has none;
//! - **review** (count, boundary, disputed, not yet ruled): reported apart,
//!   against the panel's real winner: the candidate's word matches the
//!   winner (for a "nothing" winner: the candidate has no word there),
//!   another reader's candidate, none of them, or is missing;
//! - **absent** (single, or ruled absent): a candidate word there is counted
//!   as *on absent*;
//! - **unreadable** (ruled unreadable): not scored;
//! - **filler** (a fill run: form blank, leader dots, a rule): placed with
//!   the review tokens (the candidate's blank there is not extra), not scored.
//!
//! Candidate words placed on no token are *extra*.

use scand::correct::Aligner;
use serde_json::Value;

use crate::consensus::{self, Class, Kind, PageConsensus, Placed, Seq, Slot, Val, winner_text};
use crate::reading::Reading;

/// What a reference token is for scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Truth,
    Review,
    Absent,
    Unreadable,
    /// A fill run ([`consensus::is_filler`]): it takes the candidate's word
    /// there (so a blank read is not extra) and is not scored.
    Filler,
}

/// One reference token, as scoring sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct RefTok {
    pub role: Role,
    /// The text the candidate is placed on (the winner, a ruling's text, or
    /// for a "nothing" winner the best-supported text); `None`: no text.
    pub text: Option<String>,
    /// The panel's winner: a text, or `None` when "nothing" won.
    pub winner: Option<String>,
    /// Other readers' texts (review tokens).
    pub others: Vec<String>,
    pub kind: Kind,
    pub starts_line: bool,
}

/// One token per word of a token whose text holds several.
fn expand(t: RefTok) -> Vec<RefTok> {
    let Some(text) = t.text.as_deref().filter(|s| s.split_whitespace().nth(1).is_some()) else { return vec![t] };
    let whole_winner = t.winner.as_deref() == Some(text);
    text.split_whitespace()
        .enumerate()
        .map(|(k, w)| RefTok {
            role: t.role,
            text: Some(w.to_owned()),
            winner: if whole_winner { Some(w.to_owned()) } else { t.winner.clone() },
            others: Vec::new(),
            kind: Kind::of(w),
            starts_line: t.starts_line && k == 0,
        })
        .collect()
}

/// The scoring view of a consensus result.
pub fn ref_toks(pc: &PageConsensus) -> Vec<RefTok> {
    pc.tokens
        .iter()
        .flat_map(|t| {
            let role = if t.class.is_truth() {
                Role::Truth
            } else if t.class == Class::Filler {
                Role::Filler
            } else if t.class.needs_ruling() {
                Role::Review
            } else {
                Role::Absent
            };
            let winner = match &t.winner {
                Val::Text(s) => Some(s.clone()),
                Val::Unreadable => Some(winner_text(&t.winner).to_owned()),
                Val::Nothing => None,
            };
            let text = winner.clone().or_else(|| t.best_text().map(str::to_owned));
            let others = t
                .candidates()
                .into_iter()
                .filter_map(|(v, _)| v.text().map(str::to_owned))
                .filter(|x| Some(x) != text.as_ref())
                .collect();
            expand(RefTok { role, text, winner, others, kind: t.kind, starts_line: t.starts_line })
        })
        .collect()
}

/// The scoring view of a `<page>.tokens.jsonl` line (several for a text of
/// several words).
pub fn ref_tok_of_json(v: &Value) -> Vec<RefTok> {
    let Some(class) = v.get("class").and_then(Value::as_str) else { return Vec::new() };
    let in_text = v.get("in_text").and_then(Value::as_bool).unwrap_or(false);
    let text = v.get("text").and_then(Value::as_str).filter(|_| in_text).map(str::to_owned);
    let role = match class {
        "ruled" | "accepted_by_sample" if in_text => Role::Truth,
        "ruled" | "accepted_by_sample" => Role::Absent,
        "ruled_unreadable" => Role::Unreadable,
        c => match Class::parse(c) {
            Some(Class::Filler) => Role::Filler,
            Some(c) if c.is_truth() => Role::Truth,
            Some(c) if c.needs_ruling() => Role::Review,
            Some(_) => Role::Absent,
            None => return Vec::new(),
        },
    };
    let cands: Vec<String> = v
        .get("cands")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|c| c.get("text").and_then(Value::as_str).map(str::to_owned)).collect())
        .unwrap_or_default();
    let winner = text.clone();
    let text = text.or_else(|| cands.first().cloned());
    let others = cands.into_iter().filter(|c| Some(c) != text.as_ref()).collect();
    let kind = match v.get("kind").and_then(Value::as_str) {
        Some("digits") => Kind::Digits,
        Some("punct") => Kind::Punct,
        _ => Kind::Word,
    };
    let starts_line = v.get("line_start").and_then(Value::as_bool).unwrap_or(false);
    expand(RefTok { role, text, winner, others, kind, starts_line })
}

/// Counts of one scored page (or many, added).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Score {
    /// Truth tokens per kind, and of those correct, wrong, missed.
    pub truth: [u64; 3],
    pub correct: [u64; 3],
    pub wrong: [u64; 3],
    pub missed: [u64; 3],
    /// Correct truth tokens matched through a join (merge, split, hyphen).
    pub joined: u64,
    /// Review tokens: total; the candidate matches the winner; another
    /// candidate; neither; has no word (where the winner is a text).
    pub review: u64,
    pub review_winner: u64,
    pub review_other: u64,
    pub review_neither: u64,
    pub review_missing: u64,
    /// Candidate words on absent tokens, and on no token.
    pub on_absent: u64,
    pub extra: u64,
    /// Candidate words in all.
    pub words: u64,
    /// Truth tokens wrong or missed whose text is among the candidate's
    /// words placed nowhere (see the module docs).
    pub order_limited: u64,
    pub pages: u64,
    /// Pages with no candidate reading (their truth tokens count as missed).
    pub no_reading: u64,
}

impl Score {
    pub fn add(&mut self, o: &Self) {
        for k in 0..3 {
            self.truth[k] += o.truth[k];
            self.correct[k] += o.correct[k];
            self.wrong[k] += o.wrong[k];
            self.missed[k] += o.missed[k];
        }
        self.joined += o.joined;
        self.review += o.review;
        self.review_winner += o.review_winner;
        self.review_other += o.review_other;
        self.review_neither += o.review_neither;
        self.review_missing += o.review_missing;
        self.on_absent += o.on_absent;
        self.extra += o.extra;
        self.words += o.words;
        self.order_limited += o.order_limited;
        self.pages += o.pages;
        self.no_reading += o.no_reading;
    }

    pub fn truth_all(&self) -> u64 {
        self.truth.iter().sum()
    }

    pub fn correct_all(&self) -> u64 {
        self.correct.iter().sum()
    }

    /// Correct over truth, all kinds or one.
    pub fn accuracy(&self, kind: Option<Kind>) -> Option<f64> {
        let (c, t) = match kind {
            None => (self.correct_all(), self.truth_all()),
            Some(k) => (self.correct[k.index()], self.truth[k.index()]),
        };
        (t > 0).then(|| c as f64 / t as f64)
    }
}

/// What the candidate has at a token: nothing, its word (unreadable or not,
/// the text), or a join of the same characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Said<'a> {
    None,
    Word { unreadable: bool, text: &'a str },
    Join { unreadable: bool },
}

fn said_at<'a>(c: &'a Reading, p: &'a Placed, slot: Slot, map: &[usize]) -> Said<'a> {
    match slot {
        Slot::Gap => Said::None,
        Slot::Tok(i) => {
            let t = &c.toks[map[i]];
            Said::Word { unreadable: t.unreadable, text: &t.text }
        }
        Slot::Join(j) | Slot::Cont(j) => Said::Join { unreadable: p.joins[j].words.iter().any(|&i| c.toks[map[i]].unreadable) },
    }
}

/// What the candidate has at one reference token, with the candidate's own
/// token numbers (positions in the reading as given, not in the order the
/// placement took it in).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Seen {
    /// No word of the candidate.
    Nothing,
    /// The candidate's token `cand`.
    Word { cand: usize, unreadable: bool },
    /// A join (merge, split, line-end hyphen) of these tokens, in order.
    Join { cands: Vec<usize>, unreadable: bool },
}

/// What a truth token came to (the cases of [`page_detail`]'s counts).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Correct,
    /// Correct through a join.
    Joined,
    Wrong,
    Missed,
}

impl Verdict {
    pub fn is_correct(self) -> bool {
        matches!(self, Self::Correct | Self::Joined)
    }
}

/// How a truth token `t` scored given what the candidate `c` has there; the
/// rule of [`page_detail`]'s counts.
pub fn verdict(t: &RefTok, seen: &Seen, c: &Reading) -> Verdict {
    match seen {
        Seen::Nothing => Verdict::Missed,
        Seen::Word { cand, unreadable: false } if Some(c.toks[*cand].text.as_str()) == t.text.as_deref() => Verdict::Correct,
        Seen::Join { unreadable: false, .. } => Verdict::Joined,
        _ => Verdict::Wrong,
    }
}

fn seen_at(c: &Reading, p: &Placed, slot: Slot, map: &[usize], order: &[usize]) -> Seen {
    match slot {
        Slot::Gap => Seen::Nothing,
        Slot::Tok(i) => Seen::Word { cand: order[map[i]], unreadable: c.toks[map[i]].unreadable },
        Slot::Join(j) | Slot::Cont(j) => Seen::Join {
            cands: p.joins[j].words.iter().map(|&w| order[map[w]]).collect(),
            unreadable: p.joins[j].words.iter().any(|&i| c.toks[map[i]].unreadable),
        },
    }
}

/// Each reference token's line: a new line where a token starts one.
pub(crate) fn line_ids(refs: &[RefTok]) -> Vec<usize> {
    let mut k = 0;
    refs.iter()
        .enumerate()
        .map(|(i, t)| {
            k += usize::from(i > 0 && t.starts_line);
            k
        })
        .collect()
}

/// The backbone of the tokens `idx` of `refs`, its lines those of the
/// reference (`line`), whichever tokens are left out.
fn seq_of(refs: &[RefTok], idx: &[usize], line: &[usize]) -> Seq {
    Seq::from_words(
        idx.iter().enumerate().map(|(k, &i)| (refs[i].text.as_deref().unwrap_or(""), k == 0 || line[i] != line[idx[k - 1]])),
    )
}

/// Place `words` of `c` (indices, increasing) on the tokens `idx` of `refs`
/// in the candidate's order: per token its slot, the placement, and the
/// words of `c` placed.
fn place_on(
    al: &mut Aligner,
    refs: &[RefTok],
    idx: &[usize],
    line: &[usize],
    c: &Reading,
    words: &[usize],
) -> (Vec<Slot>, Option<Placed>, Vec<usize>) {
    let mut slots = vec![Slot::Gap; idx.len()];
    if idx.is_empty() || words.is_empty() {
        return (slots, None, Vec::new());
    }
    let seq = seq_of(refs, idx, line);
    let sub = c.subset(words);
    let fixed = consensus::Placing { reorder: false, ..consensus::Placing::default() };
    let Some(p) = consensus::place(al, &seq, &sub, &fixed, None) else {
        return (slots, None, Vec::new());
    };
    slots.clone_from(&p.at);
    let used = p.placed_words().into_iter().map(|i| words[i]).collect();
    (slots, Some(p), used)
}

/// Score one page; `cand` is `None` when there is no candidate reading.
pub fn page(al: &mut Aligner, refs: &[RefTok], cand: Option<&Reading>) -> Score {
    page_geo(al, refs, cand, None)
}

/// [`page`] with the candidate's line boxes (one per line), which place its
/// lines as Vision's boxes place Vision's.
pub fn page_geo(al: &mut Aligner, refs: &[RefTok], cand: Option<&Reading>, geo: Option<&[consensus::LineBox]>) -> Score {
    page_detail(al, refs, cand, geo).0
}

/// [`page_geo`] and, per reference token, what the candidate has there
/// ([`Seen`]); the same placement, so the counts are the same.
pub fn page_detail(
    al: &mut Aligner,
    refs: &[RefTok],
    cand: Option<&Reading>,
    geo: Option<&[consensus::LineBox]>,
) -> (Score, Vec<Seen>) {
    let mut s = Score { pages: 1, ..Score::default() };
    let mut seen = vec![Seen::Nothing; refs.len()];
    let Some(c0) = cand else {
        s.no_reading = 1;
        for t in refs.iter().filter(|t| t.role == Role::Truth) {
            s.truth[t.kind.index()] += 1;
            s.missed[t.kind.index()] += 1;
        }
        s.review = refs.iter().filter(|t| t.role == Role::Review).count() as u64;
        s.review_missing = refs.iter().filter(|t| t.role == Role::Review && t.winner.is_some()).count() as u64;
        s.review_winner = s.review - s.review_missing;
        return (s, seen);
    };
    s.words = c0.len() as u64;
    let line = line_ids(refs);
    // The candidate's order of lines, decided on the whole reference.
    let with_text: Vec<usize> = (0..refs.len()).filter(|&i| refs[i].text.is_some()).collect();
    let order: Vec<usize> = match consensus::place(al, &seq_of(refs, &with_text, &line), c0, &consensus::Placing::default(), geo)
    {
        Some(p) if p.reordered && p.order.len() == c0.len() => p.order,
        _ => (0..c0.len()).collect(),
    };
    let c = &c0.subset(&order);
    let all: Vec<usize> = (0..c.len()).collect();
    // 1. Truth first.
    let truth: Vec<usize> = (0..refs.len()).filter(|&i| refs[i].role == Role::Truth && refs[i].text.is_some()).collect();
    let (slots1, p1, used1) = place_on(al, refs, &truth, &line, c, &all);
    // 2. The rest, on the words left over.
    let left: Vec<usize> = all.iter().copied().filter(|i| used1.binary_search(i).is_err()).collect();
    let rest: Vec<usize> = (0..refs.len()).filter(|&i| refs[i].role != Role::Truth && refs[i].text.is_some()).collect();
    let (slots2, p2, used2) = place_on(al, refs, &rest, &line, c, &left);
    s.extra = (left.len() - used2.len()) as u64;
    let mut unplaced: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for &i in left.iter().filter(|i| used2.binary_search(i).is_err()) {
        *unplaced.entry(c.toks[i].text.as_str()).or_default() += 1;
    }
    let mut said: Vec<Said<'_>> = vec![Said::None; refs.len()];
    if let Some(p) = &p1 {
        for (k, &i) in truth.iter().enumerate() {
            said[i] = said_at(c, p, slots1[k], &all);
            seen[i] = seen_at(c, p, slots1[k], &all, &order);
        }
    }
    if let Some(p) = &p2 {
        for (k, &i) in rest.iter().enumerate() {
            said[i] = said_at(c, p, slots2[k], &left);
            seen[i] = seen_at(c, p, slots2[k], &left, &order);
        }
    }
    for (t, said) in refs.iter().zip(said) {
        let k = t.kind.index();
        match t.role {
            Role::Truth => {
                s.truth[k] += 1;
                let right = match said {
                    Said::None => {
                        s.missed[k] += 1;
                        false
                    }
                    Said::Word { unreadable: false, text } if Some(text) == t.text.as_deref() => {
                        s.correct[k] += 1;
                        true
                    }
                    Said::Join { unreadable: false } => {
                        s.correct[k] += 1;
                        s.joined += 1;
                        true
                    }
                    _ => {
                        s.wrong[k] += 1;
                        false
                    }
                };
                if let Some(n) = t.text.as_deref().and_then(|x| unplaced.get_mut(x)).filter(|n| !right && **n > 0) {
                    *n -= 1;
                    s.order_limited += 1;
                }
            }
            Role::Review => {
                s.review += 1;
                match (said, t.winner.as_deref()) {
                    (Said::None, Some(_)) => s.review_missing += 1,
                    (Said::None, None) | (Said::Join { unreadable: false }, Some(_)) => s.review_winner += 1,
                    (Said::Word { unreadable: false, text }, Some(w)) if text == w => s.review_winner += 1,
                    (Said::Word { unreadable: false, text }, _)
                        if t.others.iter().any(|o| o == text) || t.text.as_deref() == Some(text) =>
                    {
                        s.review_other += 1;
                    }
                    _ => s.review_neither += 1,
                }
            }
            Role::Absent => s.on_absent += u64::from(said != Said::None),
            Role::Unreadable | Role::Filler => {}
        }
    }
    (s, seen)
}

/// A candidate page in Apple Vision's form (`<page_id>.json`), rebuilt into
/// geometric rows on `evidence`: the reading and its line boxes.
pub fn geometric_candidate(page: &scand::vision::Page, evidence: &crate::rows::Bigrams) -> (Reading, Vec<consensus::LineBox>) {
    let boxed = crate::geometry::boxed(page);
    let lin = crate::rows::linearise(&boxed.reading, &boxed.line_geo(), evidence);
    (lin.reading, lin.boxes)
}

/// Score `<page_id>.txt` files in `dir` against the reference under
/// `refdir`, over the pages of its summary; a table by page class (counts and
/// rates only). With `evidence` (per page, the panel readers' line pairs),
/// the candidates are `<page_id>.json` files in Apple Vision's form, rebuilt
/// into rows ([`geometric_candidate`]).
#[allow(clippy::implicit_hasher, reason = "a hasher parameter would leave `None` without a type at every call")]
pub fn score_dir(
    refdir: &std::path::Path,
    dir: &std::path::Path,
    evidence: Option<&std::collections::HashMap<String, crate::rows::Bigrams>>,
) -> Result<String, String> {
    use std::collections::BTreeMap;
    use std::fmt::Write as _;
    let summary = crate::reference::load_summary(refdir)?;
    let pages: Vec<(std::collections::HashMap<String, String>, Vec<RefTok>)> = summary
        .into_iter()
        .map(|row| {
            let id = row.get("page_id").cloned().unwrap_or_default();
            let toks = crate::reference::load_tokens(refdir, &id)?.iter().flat_map(ref_tok_of_json).collect();
            Ok((row, toks))
        })
        .collect::<Result<_, String>>()?;
    let mut unparsed = 0;
    let none = crate::rows::Bigrams::default();
    let scores: Vec<(Score, bool)> = crate::reference::par_map(&pages, |(row, refs), al| {
        let id = row.get("page_id").map_or("", String::as_str);
        if let Some(ev) = evidence {
            let vpage = std::fs::read_to_string(dir.join(format!("{id}.json")))
                .ok()
                .map(|t| serde_json::from_str::<Value>(&t).ok().and_then(|v| crate::geometry::from_json(&v)));
            return match vpage {
                Some(Some(p)) => {
                    let (r, boxes) = geometric_candidate(&p, ev.get(id).unwrap_or(&none));
                    (page_geo(al, refs, Some(&r), Some(&boxes)), false)
                }
                Some(None) => (page(al, refs, None), true),
                None => (page(al, refs, None), false),
            };
        }
        let cand = std::fs::read_to_string(dir.join(format!("{id}.txt"))).ok().map(|t| Reading::parse(&t));
        match cand {
            Some(Ok(r)) => (page(al, refs, Some(&r)), false),
            Some(Err(_)) => (page(al, refs, None), true),
            None => (page(al, refs, None), false),
        }
    });
    let mut total = Score::default();
    let mut groups: BTreeMap<(&str, String), Score> = BTreeMap::new();
    let mut order_pages = 0;
    for ((row, _), (sc, bad)) in pages.iter().zip(&scores) {
        unparsed += usize::from(*bad);
        order_pages += usize::from(sc.order_limited > 0);
        total.add(sc);
        for dim in ["hw_label", "dpi_band", "orientation", "kind", "hw_grade"] {
            groups.entry((dim, row.get(dim).cloned().unwrap_or_default())).or_default().add(sc);
        }
    }
    let line = |label: &str, t: &Score| {
        format!(
            "{label:<26} {:>5} {:>5} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
            t.pages,
            t.no_reading,
            t.truth_all(),
            opt_pct(t.accuracy(None)),
            opt_pct(t.accuracy(Some(Kind::Digits))),
            opt_pct(t.accuracy(Some(Kind::Word))),
            opt_pct(t.accuracy(Some(Kind::Punct))),
            t.wrong.iter().sum::<u64>(),
            t.missed.iter().sum::<u64>(),
            t.order_limited,
            t.extra,
            t.on_absent,
            t.review,
            t.review_winner,
        )
    };
    let header = format!(
        "{:<26} {:>5} {:>5} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "",
        "pages",
        "no rd",
        "truth",
        "acc%",
        "digit%",
        "word%",
        "punct%",
        "wrong",
        "missed",
        "ord-lim",
        "extra",
        "on-abs",
        "review",
        "rev=win"
    );
    let mut s = format!(
        "Score of {} against the reference (truth = settled + probable + ruled + accepted tokens; review tokens apart)\n\
         pages without a reading count every truth token as missed; readings that could not be parsed: {unparsed}\n\
         correct through a join (merge, split, line-end hyphen): {}\n\
         placement is order-tolerant token placement: ord-lim = truth tokens wrong or missed whose text the candidate\n\
         has among its words placed nowhere (an order the placement could not follow); pages with such tokens {order_pages}\n\
         {}\n{header}\n{}\n",
        dir.display(),
        total.joined,
        if evidence.is_some() { "candidates from Apple Vision's form, rebuilt into geometric rows (--geometry)\n" } else { "" },
        line("all", &total)
    );
    let mut last = "";
    for ((dim, v), t) in &groups {
        if *dim != last {
            let _ = writeln!(s, "\nby {dim}:");
            last = dim;
        }
        let _ = writeln!(s, "{}", line(v, t));
    }
    let _ = writeln!(
        s,
        "\nreview tokens: {} (candidate matches the panel's winner {}, another reader {}, neither {}, has no word {})",
        total.review, total.review_winner, total.review_other, total.review_neither, total.review_missing
    );
    Ok(s)
}

fn opt_pct(r: Option<f64>) -> String {
    r.map_or_else(|| "-".into(), |v| format!("{:.1}", v * 100.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rt(text: &str, role: Role) -> RefTok {
        RefTok {
            role,
            text: Some(text.into()),
            winner: Some(text.into()),
            others: vec![],
            kind: Kind::of(text),
            starts_line: false,
        }
    }

    #[test]
    fn arithmetic_of_a_scored_page() {
        let mut refs = vec![
            rt("Pay", Role::Truth),
            rt("100", Role::Truth),
            rt("to", Role::Truth),
            rt("Smith", Role::Review),
            rt("ghost", Role::Absent),
            rt("now", Role::Truth),
        ];
        refs[3].others = vec!["Srnith".into()];
        // Truth is placed first: without "to", a neighbouring word stands
        // in its place (a wrong word there).
        let cand = Reading::parse("Pay 1OO Srnith ghost now extra").unwrap();
        let s = page(&mut Aligner::new(), &refs, Some(&cand));
        assert_eq!(s.truth, [1, 3, 0]);
        assert_eq!(s.correct, [0, 2, 0]);
        assert_eq!(s.wrong, [1, 1, 0]);
        assert_eq!(s.missed, [0, 0, 0]);
        assert_eq!(s.review, 1);
        // Six words: four on the truth tokens' places, the other two on the
        // review and absent tokens, or extra.
        assert_eq!(s.on_absent + s.extra + s.review_other, 2);
        assert_eq!(s.accuracy(None), Some(0.5));
        // With "to" read, the review word is its own.
        let cand = Reading::parse("Pay 1OO to Srnith ghost now extra").unwrap();
        let s = page(&mut Aligner::new(), &refs, Some(&cand));
        assert_eq!((s.correct, s.wrong, s.missed), ([0, 3, 0], [1, 0, 0], [0, 0, 0]));
        assert_eq!((s.review, s.review_other, s.review_winner), (1, 1, 0));
        let none = page(&mut Aligner::new(), &refs, None);
        assert_eq!((none.no_reading, none.missed, none.review_missing), (1, [1, 3, 0], 1));
    }

    #[test]
    fn the_detail_names_the_candidate_word_at_each_token() {
        // "100" is read as "1OO" (wrong), and "to" is not read at all.
        let refs = vec![rt("Pay", Role::Truth), rt("100", Role::Truth), rt("to", Role::Truth)];
        let cand = Reading::parse("Pay 1OO").unwrap();
        let (s, seen) = page_detail(&mut Aligner::new(), &refs, Some(&cand), None);
        assert_eq!(s, page(&mut Aligner::new(), &refs, Some(&cand)));
        let verdicts: Vec<Verdict> = refs.iter().zip(&seen).map(|(t, x)| verdict(t, x, &cand)).collect();
        assert_eq!(verdicts, [Verdict::Correct, Verdict::Wrong, Verdict::Missed]);
        assert_eq!(seen[0], Seen::Word { cand: 0, unreadable: false });
        assert_eq!(seen[1], Seen::Word { cand: 1, unreadable: false });
        assert_eq!(seen[2], Seen::Nothing);
        assert!(!verdicts[1].is_correct() && !verdicts[2].is_correct());
        // A split word is a join of the candidate's tokens.
        let refs = vec![rt("Jan", Role::Truth), rt("10,507", Role::Truth)];
        let cand = Reading::parse("Jan 10, 507").unwrap();
        let (_, seen) = page_detail(&mut Aligner::new(), &refs, Some(&cand), None);
        assert_eq!(seen[1], Seen::Join { cands: vec![1, 2], unreadable: false });
        assert_eq!(verdict(&refs[1], &seen[1], &cand), Verdict::Joined);
        assert!(Verdict::Joined.is_correct());
        // Candidate words keep their own numbers when their lines are placed
        // in another order.
        let refs: Vec<RefTok> = ["Date", "Amount", "Jan"].iter().map(|t| rt(t, Role::Truth)).collect();
        let cand = Reading::parse("Jan\nDate\nAmount").unwrap();
        let (_, seen) = page_detail(&mut Aligner::new(), &refs, Some(&cand), None);
        let numbers: Vec<usize> = seen
            .iter()
            .map(|x| match x {
                Seen::Word { cand, .. } => *cand,
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(numbers, [1, 2, 0]);
    }

    #[test]
    fn order_merges_and_hyphens_do_not_cost() {
        let refs: Vec<RefTok> = ["Date", "Amount", "Jan", "10,507", "information"].iter().map(|t| rt(t, Role::Truth)).collect();
        // Lines in another order (each placed by its label), a split and a
        // line-end hyphen.
        let cand = Reading::parse("Jan 10, 507 infor-\nmation\nDate\nAmount").unwrap();
        let s = page(&mut Aligner::new(), &refs, Some(&cand));
        assert_eq!(s.correct_all(), 5, "{s:?}");
        assert_eq!(s.joined, 2);
        assert_eq!(s.extra, 0);
    }

    #[test]
    fn a_word_is_not_taken_from_truth_by_a_token_next_to_it() {
        let refs = [rt("X", Role::Truth), rt("X", Role::Absent)];
        let s = page(&mut Aligner::new(), &refs, Some(&Reading::parse("X").unwrap()));
        assert_eq!((s.correct_all(), s.on_absent, s.extra), (1, 0, 0));
    }

    #[test]
    fn a_ruling_of_several_words_scores_per_word() {
        let v: Value =
            serde_json::from_str(r#"{"class":"ruled","text":"one two","in_text":true,"kind":"word","cands":[{"text":"alpha"}]}"#)
                .unwrap();
        let refs = ref_tok_of_json(&v);
        assert_eq!(refs.len(), 2);
        let s = page(&mut Aligner::new(), &refs, Some(&Reading::parse("one two").unwrap()));
        assert_eq!((s.truth_all(), s.correct_all()), (2, 2));
    }

    #[test]
    fn filler_is_never_truth() {
        let v: Value =
            serde_json::from_str(r#"{"class":"filler","text":"______","in_text":true,"kind":"punct","cands":[]}"#).unwrap();
        let refs = ref_tok_of_json(&v);
        assert!(refs.iter().all(|r| r.role == Role::Filler));
        let mut all = vec![rt("Name", Role::Truth)];
        all.extend(refs);
        all.push(rt("here", Role::Truth));
        // A reading with another length of blank, or none, loses nothing.
        for reading in ["Name ___ here", "Name here", "Name ______ here"] {
            let s = page(&mut Aligner::new(), &all, Some(&Reading::parse(reading).unwrap()));
            assert_eq!((s.truth_all(), s.correct_all(), s.review), (2, 2, 0), "{reading}");
        }
    }

    #[test]
    fn a_nothing_winner_is_scored_as_nothing() {
        // "nothing" won a disputed column: a candidate without a word there
        // agrees with the winner, one with a word agrees with a reader.
        let v: Value = serde_json::from_str(
            r#"{"class":"disputed","text":null,"in_text":false,"kind":"word","cands":[{"val":"nothing","text":null},{"val":"text","text":"fee"}]}"#,
        )
        .unwrap();
        let mut refs = vec![rt("pay", Role::Truth)];
        refs.extend(ref_tok_of_json(&v));
        refs.push(rt("now", Role::Truth));
        let silent = page(&mut Aligner::new(), &refs, Some(&Reading::parse("pay now").unwrap()));
        assert_eq!((silent.review, silent.review_winner, silent.review_missing), (1, 1, 0));
        let spoke = page(&mut Aligner::new(), &refs, Some(&Reading::parse("pay fee now").unwrap()));
        assert_eq!((spoke.review_winner, spoke.review_other), (0, 1));
    }

    fn lines(text: &str) -> Vec<RefTok> {
        let mut out = Vec::new();
        for l in text.lines() {
            for (k, w) in l.split_whitespace().enumerate() {
                out.push(RefTok { starts_line: k == 0, ..rt(w, Role::Truth) });
            }
        }
        out
    }

    #[test]
    fn a_tokens_role_does_not_change_how_the_others_score() {
        // Regression (review probe "partial truth"): the candidate's lines are
        // matched on the whole reference before the roles split it, so making
        // one token a review token (the first of a line among them) leaves the
        // other tokens' scores as they were. (A candidate that lacks a word
        // is another matter: truth tokens are placed first, so a truth token
        // may take a word that a review token would otherwise have had.)
        for truth in ["charge 10\ncharge 20", "charge 10 due\ncharge 20 due"] {
            let refs = lines(truth);
            let swapped: String = truth.lines().rev().collect::<Vec<_>>().join("\n");
            let column = truth.split_whitespace().collect::<Vec<_>>().join("\n");
            for cand in [truth.to_owned(), swapped, column] {
                let c = Reading::parse(&cand).unwrap();
                let all = page(&mut Aligner::new(), &refs, Some(&c));
                for k in 0..refs.len() {
                    let mut partial = refs.clone();
                    partial[k].role = Role::Review;
                    let s = page(&mut Aligner::new(), &partial, Some(&c));
                    assert_eq!(
                        all.correct_all() - s.correct_all(),
                        s.review_winner,
                        "{truth:?} {cand:?} review at {k}: {all:?} {s:?}"
                    );
                }
            }
        }
        // Lines of three tokens in the other order are matched in full.
        let refs = lines("charge 10 due\ncharge 20 due");
        let s = page(&mut Aligner::new(), &refs, Some(&Reading::parse("charge 20 due\ncharge 10 due").unwrap()));
        assert_eq!((s.correct_all(), s.order_limited), (6, 0));
    }

    #[test]
    fn order_limited_counts_truth_whose_word_was_placed_nowhere() {
        // The candidate has "20" but on a line the placement cannot follow:
        // the truth token is missed, and its word is in the candidate.
        let refs = lines("alpha 10\nbeta gamma\ndelta 20");
        let s = page(&mut Aligner::new(), &refs, Some(&Reading::parse("alpha 10\nbeta gamma 20\ndelta").unwrap()));
        assert!(s.correct_all() < 6);
        assert!(s.order_limited <= s.missed.iter().sum::<u64>() + s.wrong.iter().sum::<u64>());
        let right = page(&mut Aligner::new(), &refs, Some(&Reading::parse("alpha 10\nbeta gamma\ndelta 20").unwrap()));
        assert_eq!((right.correct_all(), right.order_limited), (6, 0));
    }

    #[test]
    fn geometry_lets_a_column_reading_score_as_rows() {
        // Regression (review probe "geometry-free scoring"): a candidate that
        // read a table down its columns scores on its words only when its
        // boxes rebuild the rows; with `--geometry` it does.
        let refs = lines("regular 10\novertime 20\nholiday 30");
        let col = Reading::parse("regular\novertime\nholiday\n10\n20\n30").unwrap();
        let g: Vec<crate::rows::LineGeo> = (0..6)
            .map(|i| crate::rows::LineGeo {
                block: i / 3,
                bbox: Some([10.0 + 65.0 * (i / 3) as f64, 10.0 + 15.0 * (i % 3) as f64, 30.0, 8.0]),
            })
            .collect();
        let rows_of = Reading::parse("regular 10\novertime 20\nholiday 30").unwrap();
        let ev = crate::rows::Bigrams::of([(2, &rows_of), (3, &rows_of)].into_iter());
        let free = page(&mut Aligner::new(), &refs, Some(&col));
        let lin = crate::rows::linearise(&col, &g, &ev);
        let geo = page_geo(&mut Aligner::new(), &refs, Some(&lin.reading), Some(&lin.boxes));
        assert_eq!(geo.correct_all(), 6, "{geo:?}");
        assert!(free.correct_all() <= geo.correct_all());
    }

    #[test]
    fn json_tokens_map_to_roles() {
        let v: Value = serde_json::from_str(
            r#"{"class":"ruled","text":"x","in_text":true,"kind":"word","cands":[{"text":"x"},{"text":"y"}]}"#,
        )
        .unwrap();
        let t = &ref_tok_of_json(&v)[0];
        assert_eq!((t.role, t.text.as_deref(), t.others.clone()), (Role::Truth, Some("x"), vec!["y".to_owned()]));
        let a: Value = serde_json::from_str(r#"{"class":"single","text":null,"in_text":false,"cands":[{"text":"z"}]}"#).unwrap();
        assert_eq!(ref_tok_of_json(&a)[0].text.as_deref(), Some("z"));
    }
}
