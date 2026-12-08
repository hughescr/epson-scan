//! Scoring any reading against the reference.
//!
//! The candidate reading is placed on the reference exactly as a panel
//! reading is placed on a backbone ([`consensus::place`]: in its own order or
//! with its lines re-ordered, whichever matches more; merges, splits and
//! line-end hyphens are alignment). Then, per reference token:
//!
//! - **truth** (settled, probable, or ruled to a text): *correct* if the
//!   candidate's word there is the same text (or the same characters merged,
//!   split or hyphen-joined), *wrong* if it is another text or `[?]`,
//!   *missed* if it has none;
//! - **review** (count, disputed, not yet ruled): reported apart: the
//!   candidate's word matches the panel's winner, another reader's candidate,
//!   none of them, or is missing;
//! - **absent** (single, minority, or ruled absent): a candidate word there is
//!   counted as *on absent*;
//! - **unreadable** (ruled unreadable): not scored.
//!
//! Candidate words placed between reference tokens are *extra*.

use scand::correct::Aligner;
use serde_json::Value;

use crate::consensus::{self, Class, Kind, PageConsensus, Slot, Val, winner_text};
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
    /// The text the candidate is compared with (the winner, a ruling's text,
    /// or for an absent token the best-supported text); `None`: no text.
    pub text: Option<String>,
    /// Other readers' texts (review tokens).
    pub others: Vec<String>,
    pub kind: Kind,
    pub starts_line: bool,
}

/// The scoring view of a consensus result.
pub fn ref_toks(pc: &PageConsensus) -> Vec<RefTok> {
    pc.tokens
        .iter()
        .map(|t| {
            let role = if t.class.is_truth() {
                Role::Truth
            } else if t.class.needs_ruling() {
                Role::Review
            } else {
                Role::Absent
            };
            let text = match (&t.winner, role) {
                (Val::Text(s), _) => Some(s.clone()),
                (Val::Unreadable, _) => Some(winner_text(&t.winner).to_owned()),
                (Val::Nothing, _) => t.best_text().map(str::to_owned),
            };
            let others = t
                .candidates()
                .into_iter()
                .filter_map(|(v, _)| v.text().map(str::to_owned))
                .filter(|x| Some(x) != text.as_ref())
                .collect();
            RefTok { role, text, others, kind: t.kind, starts_line: t.starts_line }
        })
        .collect()
}

/// The scoring view of a `<page>.tokens.jsonl` line.
pub fn ref_tok_of_json(v: &Value) -> Option<RefTok> {
    let class = v.get("class")?.as_str()?;
    let text = v.get("text").and_then(Value::as_str).map(str::to_owned);
    let in_text = v.get("in_text").and_then(Value::as_bool).unwrap_or(false);
    let role = match class {
        "ruled" if in_text => Role::Truth,
        "ruled" => Role::Absent,
        "ruled_unreadable" => Role::Unreadable,
        c => match Class::parse(c)? {
            c if c.is_truth() => Role::Truth,
            c if c.needs_ruling() => Role::Review,
            _ => Role::Absent,
        },
    };
    let cands: Vec<String> = v
        .get("cands")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|c| c.get("text").and_then(Value::as_str).map(str::to_owned)).collect())
        .unwrap_or_default();
    let text = if role == Role::Absent && text.is_none() { cands.first().cloned() } else { text };
    let others = cands.into_iter().filter(|c| Some(c) != text.as_ref()).collect();
    let kind = match v.get("kind").and_then(Value::as_str) {
        Some("digits") => Kind::Digits,
        Some("punct") => Kind::Punct,
        _ => Kind::Word,
    };
    Some(RefTok { role, text, others, kind, starts_line: v.get("line_start").and_then(Value::as_bool).unwrap_or(false) })
}

/// Counts of one scored page (or many, added).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Score {
    /// Truth tokens per kind, and of those correct, wrong, missed.
    pub truth: [u64; 3],
    pub correct: [u64; 3],
    pub wrong: [u64; 3],
    pub missed: [u64; 3],
    /// Review tokens: total; the candidate matches the winner; another
    /// candidate; neither; has no word.
    pub review: u64,
    pub review_winner: u64,
    pub review_other: u64,
    pub review_neither: u64,
    pub review_missing: u64,
    /// Candidate words on absent tokens, and between reference tokens.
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

/// Score one page; `cand` is `None` when there is no candidate reading.
pub fn page(al: &mut Aligner, refs: &[RefTok], cand: Option<&Reading>) -> Score {
    let mut s = Score { pages: 1, ..Score::default() };
    let idx: Vec<usize> = (0..refs.len()).filter(|&i| refs[i].text.is_some()).collect();
    let seq: Vec<&str> = idx.iter().filter_map(|&i| refs[i].text.as_deref()).collect();
    let placed = cand.and_then(|c| consensus::place(al, &seq, c, true, true));
    let Some(c) = cand else {
        s.no_reading = 1;
        for t in refs.iter().filter(|t| t.role == Role::Truth) {
            s.truth[t.kind.index()] += 1;
            s.missed[t.kind.index()] += 1;
        }
        s.review = refs.iter().filter(|t| t.role == Role::Review).count() as u64;
        s.review_missing = s.review;
        return s;
    };
    s.words = c.len() as u64;
    let mut slot_of = vec![Slot::Gap; refs.len()];
    if let Some(p) = &placed {
        for (k, &i) in idx.iter().enumerate() {
            slot_of[i] = p.at[k];
        }
        s.extra = p.gaps.iter().map(|g| g.len() as u64).sum();
    } else {
        s.extra = c.len() as u64;
    }
    for (t, slot) in refs.iter().zip(&slot_of) {
        let said: Option<(bool, &str)> = match *slot {
            Slot::Gap => None,
            Slot::Tok(i) => Some((c.toks[i].unreadable, c.toks[i].text.as_str())),
            Slot::Equal(i) => Some((c.toks[i].unreadable, t.text.as_deref().unwrap_or(""))),
        };
        let k = t.kind.index();
        match t.role {
            Role::Truth => {
                s.truth[k] += 1;
                match said {
                    None => s.missed[k] += 1,
                    Some((false, x)) if Some(x) == t.text.as_deref() => s.correct[k] += 1,
                    Some(_) => s.wrong[k] += 1,
                }
            }
            Role::Review => {
                s.review += 1;
                match said {
                    None => s.review_missing += 1,
                    Some((false, x)) if Some(x) == t.text.as_deref() => s.review_winner += 1,
                    Some((false, x)) if t.others.iter().any(|o| o == x) => s.review_other += 1,
                    Some(_) => s.review_neither += 1,
                }
            }
            Role::Absent => s.on_absent += u64::from(said.is_some()),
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
            let toks = crate::reference::load_tokens(refdir, &id)?.iter().filter_map(ref_tok_of_json).collect();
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
         pages without a reading count every truth token as missed; readings that could not be parsed: {unparsed}\n\n{header}\n{}\n",
        dir.display(),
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
        RefTok { role, text: Some(text.into()), others: vec![], kind: Kind::of(text), starts_line: false }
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
        let cand = Reading::parse("Pay 1OO Srnith ghost now extra").unwrap();
        let s = page(&mut Aligner::new(), &refs, Some(&cand));
        assert_eq!(s.truth, [1, 3, 0]);
        assert_eq!(s.correct, [0, 2, 0]);
        assert_eq!(s.wrong, [1, 0, 0]);
        assert_eq!(s.missed, [0, 1, 0]);
        assert_eq!((s.review, s.review_other, s.review_winner), (1, 1, 0));
        assert_eq!(s.on_absent, 1);
        assert_eq!(s.extra, 1);
        assert_eq!(s.accuracy(None), Some(0.5));
        let none = page(&mut Aligner::new(), &refs, None);
        assert_eq!((none.no_reading, none.missed, none.review_missing), (1, [1, 3, 0], 1));
    }

    #[test]
    fn order_merges_and_hyphens_do_not_cost() {
        let refs: Vec<RefTok> = ["Date", "Amount", "Jan", "10,507", "information"].iter().map(|t| rt(t, Role::Truth)).collect();
        let cand = Reading::parse("Date\nJan\nAmount\n10, 507 infor-\nmation").unwrap();
        let s = page(&mut Aligner::new(), &refs, Some(&cand));
        assert_eq!(s.correct_all(), 5, "{s:?}");
        assert_eq!(s.extra, 0);
    }

    #[test]
    fn json_tokens_map_to_roles() {
        let v: Value = serde_json::from_str(
            r#"{"class":"ruled","text":"x","in_text":true,"kind":"word","cands":[{"text":"x"},{"text":"y"}]}"#,
        )
        .unwrap();
        let t = ref_tok_of_json(&v).unwrap();
        assert_eq!((t.role, t.text.as_deref(), t.others.clone()), (Role::Truth, Some("x"), vec!["y".to_owned()]));
        let a: Value = serde_json::from_str(r#"{"class":"single","text":null,"in_text":false,"cands":[{"text":"z"}]}"#).unwrap();
        assert_eq!(ref_tok_of_json(&a).unwrap().text.as_deref(), Some("z"));
    }
}
