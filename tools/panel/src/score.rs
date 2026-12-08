//! Scoring any reading against the reference.
//!
//! The candidate reading is placed on the reference as a panel reading is
//! placed on a backbone ([`consensus::place`]: in its own order or with its
//! lines re-ordered on evidence, whichever matches more; merges, splits and
//! line-end hyphens are joins), in two steps so that a word cannot be taken
//! from a truth token by a token next to it that is not truth:
//!
//! 1. on the truth tokens only;
//! 2. the candidate's words left over, on the other tokens with a text.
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
//! - **unreadable** (ruled unreadable): not scored.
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
        "ruled" if in_text => Role::Truth,
        "ruled" => Role::Absent,
        "ruled_unreadable" => Role::Unreadable,
        c => match Class::parse(c) {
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

/// Place `words` of `c` (indices, increasing) on the tokens `idx` of `refs`:
/// per token its slot, the placement, and the words of `c` placed.
fn place_on(
    al: &mut Aligner,
    refs: &[RefTok],
    idx: &[usize],
    c: &Reading,
    words: &[usize],
) -> (Vec<Slot>, Option<Placed>, Vec<usize>) {
    let mut slots = vec![Slot::Gap; idx.len()];
    if idx.is_empty() || words.is_empty() {
        return (slots, None, Vec::new());
    }
    let seq = Seq::from_words(idx.iter().map(|&i| (refs[i].text.as_deref().unwrap_or(""), refs[i].starts_line)));
    let sub = c.subset(words);
    let Some(p) = consensus::place(al, &seq, &sub, true, true, None) else { return (slots, None, Vec::new()) };
    slots.clone_from(&p.at);
    let used = p.placed_words().into_iter().map(|i| words[i]).collect();
    (slots, Some(p), used)
}

/// Score one page; `cand` is `None` when there is no candidate reading.
pub fn page(al: &mut Aligner, refs: &[RefTok], cand: Option<&Reading>) -> Score {
    let mut s = Score { pages: 1, ..Score::default() };
    let Some(c) = cand else {
        s.no_reading = 1;
        for t in refs.iter().filter(|t| t.role == Role::Truth) {
            s.truth[t.kind.index()] += 1;
            s.missed[t.kind.index()] += 1;
        }
        s.review = refs.iter().filter(|t| t.role == Role::Review).count() as u64;
        s.review_missing = refs.iter().filter(|t| t.role == Role::Review && t.winner.is_some()).count() as u64;
        s.review_winner = s.review - s.review_missing;
        return s;
    };
    s.words = c.len() as u64;
    let all: Vec<usize> = (0..c.len()).collect();
    // 1. Truth first.
    let truth: Vec<usize> = (0..refs.len()).filter(|&i| refs[i].role == Role::Truth && refs[i].text.is_some()).collect();
    let (slots1, p1, used1) = place_on(al, refs, &truth, c, &all);
    // 2. The rest, on the words left over.
    let left: Vec<usize> = all.iter().copied().filter(|i| used1.binary_search(i).is_err()).collect();
    let rest: Vec<usize> = (0..refs.len()).filter(|&i| refs[i].role != Role::Truth && refs[i].text.is_some()).collect();
    let (slots2, p2, used2) = place_on(al, refs, &rest, c, &left);
    s.extra = (left.len() - used2.len()) as u64;
    let mut said: Vec<Said<'_>> = vec![Said::None; refs.len()];
    if let Some(p) = &p1 {
        for (k, &i) in truth.iter().enumerate() {
            said[i] = said_at(c, p, slots1[k], &all);
        }
    }
    if let Some(p) = &p2 {
        for (k, &i) in rest.iter().enumerate() {
            said[i] = said_at(c, p, slots2[k], &left);
        }
    }
    for (t, said) in refs.iter().zip(said) {
        let k = t.kind.index();
        match t.role {
            Role::Truth => {
                s.truth[k] += 1;
                match said {
                    Said::None => s.missed[k] += 1,
                    Said::Word { unreadable: false, text } if Some(text) == t.text.as_deref() => s.correct[k] += 1,
                    Said::Join { unreadable: false } => {
                        s.correct[k] += 1;
                        s.joined += 1;
                    }
                    _ => s.wrong[k] += 1,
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
            Role::Unreadable => {}
        }
    }
    s
}

/// Score `<page_id>.txt` files in `dir` against the reference under
/// `refdir`, over the pages of its summary; a table by page class (counts and
/// rates only).
pub fn score_dir(refdir: &std::path::Path, dir: &std::path::Path) -> Result<String, String> {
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
    let scores: Vec<(Score, bool)> = crate::reference::par_map(&pages, |(row, refs), al| {
        let id = row.get("page_id").map_or("", String::as_str);
        let cand = std::fs::read_to_string(dir.join(format!("{id}.txt"))).ok().map(|t| Reading::parse(&t));
        match cand {
            Some(Ok(r)) => (page(al, refs, Some(&r)), false),
            Some(Err(_)) => (page(al, refs, None), true),
            None => (page(al, refs, None), false),
        }
    });
    let mut total = Score::default();
    let mut groups: BTreeMap<(&str, String), Score> = BTreeMap::new();
    for ((row, _), (sc, bad)) in pages.iter().zip(&scores) {
        unparsed += usize::from(*bad);
        total.add(sc);
        for dim in ["hw_label", "dpi_band", "orientation", "kind", "hw_grade"] {
            groups.entry((dim, row.get(dim).cloned().unwrap_or_default())).or_default().add(sc);
        }
    }
    let line = |label: &str, t: &Score| {
        format!(
            "{label:<26} {:>5} {:>5} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
            t.pages,
            t.no_reading,
            t.truth_all(),
            opt_pct(t.accuracy(None)),
            opt_pct(t.accuracy(Some(Kind::Digits))),
            opt_pct(t.accuracy(Some(Kind::Word))),
            opt_pct(t.accuracy(Some(Kind::Punct))),
            t.wrong.iter().sum::<u64>(),
            t.missed.iter().sum::<u64>(),
            t.extra,
            t.on_absent,
            t.review,
            t.review_winner,
        )
    };
    let header = format!(
        "{:<26} {:>5} {:>5} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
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
        "extra",
        "on-abs",
        "review",
        "rev=win"
    );
    let mut s = format!(
        "Score of {} against the reference (truth = settled + probable + ruled tokens; review tokens apart)\n\
         pages without a reading count every truth token as missed; readings that could not be parsed: {unparsed}\n\
         correct through a join (merge, split, line-end hyphen): {}\n\n{header}\n{}\n",
        dir.display(),
        total.joined,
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
