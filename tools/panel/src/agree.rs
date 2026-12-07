//! How far the readers agree, word by word, without any reference text.
//!
//! # Tokens
//!
//! A reading is cleaned by scand's [`sanitise`] (the markup the OCR models
//! emit: HTML tables, Markdown images, code fences, bold markers; nothing that
//! could be printed), the handwriting markers `<hw>` and `</hw>` are removed
//! (the words inside stay), and the rest is split on whitespace. Case and
//! punctuation are kept: `Total` and `total`, `100` and `100.` differ. The
//! unreadable marker `[?]` is a token like any other.
//!
//! # Pairwise measures
//!
//! For two readings `A` and `B` (both over the same page):
//!
//! - **order-tolerant**: the multiset overlap, `2 * sum(min(count_A(w),
//!   count_B(w))) / (|A| + |B|)`; word order does not matter.
//! - **order-sensitive**: scand's word aligner ([`Aligner`]: edit distance
//!   over words, with merges and splits of up to three words that have the
//!   same characters) pairs the words in order; a pair of equal words counts
//!   one word on each side, a merge or split counts its words on each side;
//!   the measure is the words counted over `|A| + |B|`.
//!
//! Totals are summed over pages before dividing (word-weighted).
//!
//! # Word positions and the majority
//!
//! Per page, the readings are put in columns around a pivot, the reading with
//! the highest mean order-sensitive agreement with the others (a centre-star
//! alignment). Every other reading is aligned to the pivot: each pivot word is
//! a column, and the other reading's word paired with it (or nothing, for a
//! pivot word it lacks; the pivot's own word for a merge or split, which has
//! the same characters) is its vote there. Words a reading has between two
//! pivot words are put in extra columns in that gap, matched across readers
//! by their position in the gap; the pivot votes "nothing" there. A column's
//! votes are the readers' texts (or "nothing", which is a value like any
//! other). The column's top count is the number of readers that share its
//! most common value; the majority, if any, is a value held by more than half
//! of the readers with a usable reading of that page.
//!
//! A column is *numeric* when its most common value is a token with a digit and
//! no letter (amounts, dates, account numbers).

use std::collections::HashMap;

use scand::correct::{Aligner, Op};
use scand::reader::sanitise::sanitise;

use crate::prompt::{HW_CLOSE, HW_OPEN};

/// The words of a raw reading (see the module docs).
pub fn tokens(raw: &str) -> Result<Vec<String>, String> {
    let clean = sanitise(raw).map_err(|e| e.to_string())?;
    Ok(clean.replace(HW_OPEN, " ").replace(HW_CLOSE, " ").split_whitespace().map(str::to_owned).collect())
}

/// A token with an ASCII digit and no letter.
pub fn is_numeric(token: &str) -> bool {
    token.chars().any(|c| c.is_ascii_digit()) && !token.chars().any(char::is_alphabetic)
}

/// `2 * sum(min(count_A(w), count_B(w)))`.
pub fn bag_matched<S: AsRef<str>>(a: &[S], b: &[S]) -> u64 {
    let mut counts: HashMap<&str, i64> = HashMap::new();
    for w in a {
        *counts.entry(w.as_ref()).or_default() += 1;
    }
    let mut matched = 0;
    for w in b {
        if let Some(c) = counts.get_mut(w.as_ref())
            && *c > 0
        {
            *c -= 1;
            matched += 2;
        }
    }
    matched
}

/// Words matched in order on both sides, or `None` if the alignment table
/// would be too large.
pub fn ordered_matched<S: AsRef<str>>(aligner: &mut Aligner, a: &[S], b: &[S]) -> Option<u64> {
    let ops = aligner.align(a, b).ok()?;
    Some(
        ops.iter()
            .map(|op| match op {
                Op::Same { .. } => 2,
                Op::Merge { v, .. } => v.len() as u64 + 1,
                Op::Split { h, .. } => h.len() as u64 + 1,
                _ => 0,
            })
            .sum(),
    )
}

/// The sums behind one pairwise measure.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PairSums {
    /// Words matched regardless of order (both sides).
    pub tolerant: u64,
    /// Words matched in order (both sides).
    pub sensitive: u64,
    /// `|A| + |B|`.
    pub words: u64,
    /// Pages counted.
    pub pages: u64,
}

impl PairSums {
    pub fn add(&mut self, o: &Self) {
        self.tolerant += o.tolerant;
        self.sensitive += o.sensitive;
        self.words += o.words;
        self.pages += o.pages;
    }

    pub fn tolerant_rate(&self) -> Option<f64> {
        (self.words > 0).then(|| self.tolerant as f64 / self.words as f64)
    }

    pub fn sensitive_rate(&self) -> Option<f64> {
        (self.words > 0).then(|| self.sensitive as f64 / self.words as f64)
    }
}

/// Column counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Columns {
    pub columns: u64,
    pub ge7: u64,
    pub ge5: u64,
    pub no_majority: u64,
}

impl Columns {
    pub fn add(&mut self, o: &Self) {
        self.columns += o.columns;
        self.ge7 += o.ge7;
        self.ge5 += o.ge5;
        self.no_majority += o.no_majority;
    }
}

/// One reader against the per-column majority.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VsMajority {
    /// Columns with a majority where the reader had a usable reading.
    pub columns: u64,
    /// Of those, columns where the reader's vote is the majority's.
    pub agree: u64,
    pub numeric_columns: u64,
    pub numeric_agree: u64,
}

impl VsMajority {
    pub fn add(&mut self, o: &Self) {
        self.columns += o.columns;
        self.agree += o.agree;
        self.numeric_columns += o.numeric_columns;
        self.numeric_agree += o.numeric_agree;
    }
}

/// The agreement of one page.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PageAgreement {
    /// How many readers had a usable reading.
    pub usable: usize,
    /// `pairs[i * n + j]` for `i < j`, both usable.
    pub pairs: Vec<Option<PairSums>>,
    pub all: Columns,
    pub numeric: Columns,
    pub vs_majority: Vec<VsMajority>,
    /// Pairs whose order-sensitive alignment was too large (counted
    /// order-tolerant only).
    pub too_large: u64,
}

/// Agreement of the readings of one page; `None` is a reader with no usable
/// reading. `n` readers in all.
pub fn page(readings: &[Option<Vec<String>>], aligner: &mut Aligner) -> PageAgreement {
    let n = readings.len();
    let mut out = PageAgreement { pairs: vec![None; n * n], vs_majority: vec![VsMajority::default(); n], ..Default::default() };
    let usable: Vec<usize> = (0..n).filter(|&i| readings[i].is_some()).collect();
    out.usable = usable.len();
    let mut mean_num = vec![0_u64; n];
    let mut mean_den = vec![0_u64; n];
    for (x, &i) in usable.iter().enumerate() {
        for &j in &usable[x + 1..] {
            let (a, b) = (readings[i].as_deref().unwrap_or(&[]), readings[j].as_deref().unwrap_or(&[]));
            let words = (a.len() + b.len()) as u64;
            if words == 0 {
                continue;
            }
            let sensitive = ordered_matched(aligner, a, b);
            if sensitive.is_none() {
                out.too_large += 1;
            }
            let sums = PairSums { tolerant: bag_matched(a, b), sensitive: sensitive.unwrap_or(0), words, pages: 1 };
            if let Some(s) = sensitive {
                for k in [i, j] {
                    mean_num[k] += s;
                    mean_den[k] += words;
                }
            }
            out.pairs[i * n + j] = Some(sums);
        }
    }
    if usable.is_empty() || usable.iter().all(|&i| readings[i].as_ref().is_none_or(Vec::is_empty)) {
        return out;
    }
    let pivot = *usable
        .iter()
        .max_by(|&&a, &&b| {
            let rate = |k: usize| if mean_den[k] == 0 { 0.0 } else { mean_num[k] as f64 / mean_den[k] as f64 };
            rate(a).total_cmp(&rate(b)).then_with(|| b.cmp(&a))
        })
        .unwrap_or(&usable[0]);
    let pv = readings[pivot].as_deref().unwrap_or(&[]);
    // votes[col][reader]; gaps[g][reader] = words inserted before pivot word g.
    let mut votes: Vec<Vec<Option<&str>>> =
        pv.iter().map(|w| (0..n).map(|r| (r == pivot).then_some(w.as_str())).collect()).collect();
    let mut gaps: Vec<Vec<Vec<&str>>> = vec![vec![Vec::new(); n]; pv.len() + 1];
    for &r in usable.iter().filter(|&&r| r != pivot) {
        let other = readings[r].as_deref().unwrap_or(&[]);
        let Ok(ops) = aligner.align(pv, other) else {
            // Too large: the reader votes "nothing" everywhere on this page.
            continue;
        };
        let mut next = 0;
        for op in ops {
            match op {
                Op::Same { v, h } | Op::Sub { v, h } => {
                    votes[*v][r] = Some(other[*h].as_str());
                    next = v + 1;
                }
                Op::DelV { v } => next = v + 1,
                Op::InsH { h } => gaps[next][r].push(other[*h].as_str()),
                Op::Merge { v, .. } => {
                    for k in v.clone() {
                        votes[k][r] = Some(pv[k].as_str());
                    }
                    next = v.end;
                }
                Op::Split { v, .. } => {
                    votes[*v][r] = Some(pv[*v].as_str());
                    next = v + 1;
                }
            }
        }
    }
    for gap in &gaps {
        let slots = gap.iter().map(Vec::len).max().unwrap_or(0);
        for j in 0..slots {
            votes.push((0..n).map(|r| gap[r].get(j).copied()).collect());
        }
    }
    let majority_needed = usable.len() / 2 + 1;
    for col in &votes {
        let mut tally: Vec<(Option<&str>, usize)> = Vec::new();
        for &r in &usable {
            match tally.iter_mut().find(|(v, _)| *v == col[r]) {
                Some(t) => t.1 += 1,
                None => tally.push((col[r], 1)),
            }
        }
        let (top_value, top) = tally.iter().copied().max_by_key(|&(_, c)| c).unwrap_or((None, 0));
        let numeric = top_value.is_some_and(is_numeric);
        let counts = Columns {
            columns: 1,
            ge7: u64::from(top >= 7),
            ge5: u64::from(top >= 5),
            no_majority: u64::from(top < majority_needed),
        };
        out.all.add(&counts);
        if numeric {
            out.numeric.add(&counts);
        }
        if top >= majority_needed {
            for &r in &usable {
                let agree = u64::from(col[r] == top_value);
                let m = &mut out.vs_majority[r];
                m.columns += 1;
                m.agree += agree;
                if numeric {
                    m.numeric_columns += 1;
                    m.numeric_agree += agree;
                }
            }
        }
    }
    out
}

/// Sums over many pages.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Totals {
    pub pages: u64,
    /// Pages where every reader had a usable reading.
    pub pages_full: u64,
    pub pairs: Vec<PairSums>,
    pub all: Columns,
    pub numeric: Columns,
    pub vs_majority: Vec<VsMajority>,
    pub too_large: u64,
}

impl Totals {
    pub fn new(n: usize) -> Self {
        Self { pairs: vec![PairSums::default(); n * n], vs_majority: vec![VsMajority::default(); n], ..Default::default() }
    }

    pub fn add(&mut self, p: &PageAgreement, n: usize) {
        self.pages += 1;
        self.pages_full += u64::from(p.usable == n);
        for (t, s) in self.pairs.iter_mut().zip(&p.pairs) {
            if let Some(s) = s {
                t.add(s);
            }
        }
        self.all.add(&p.all);
        self.numeric.add(&p.numeric);
        for (t, m) in self.vs_majority.iter_mut().zip(&p.vs_majority) {
            t.add(m);
        }
        self.too_large += p.too_large;
    }

    /// All pairs together.
    pub fn all_pairs(&self) -> PairSums {
        let mut s = PairSums::default();
        for p in &self.pairs {
            s.add(p);
        }
        s
    }

    /// The pairs that include reader `r`, together.
    pub fn pairs_of(&self, r: usize, n: usize) -> PairSums {
        let mut s = PairSums::default();
        for o in (0..n).filter(|&o| o != r) {
            let (i, j) = (r.min(o), r.max(o));
            s.add(&self.pairs[i * n + j]);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn tokens_drop_markup_and_hand_markers_and_keep_case_and_punctuation() {
        let raw = "**Total** due: <hw>$12.50</hw>\n<table><tr><td>A</td><td>b</td></tr></table>\n[?] ok.";
        assert_eq!(tokens(raw).unwrap(), t("Total due: $12.50 A b [?] ok."));
    }

    #[test]
    fn numeric_tokens() {
        assert!(is_numeric("12/31/2025"));
        assert!(is_numeric("$1,204.00"));
        assert!(!is_numeric("B-1"));
        assert!(!is_numeric("total"));
    }

    #[test]
    fn pairwise_measures() {
        let mut al = Aligner::new();
        let a = t("a b c d");
        let b = t("b a c d");
        assert_eq!(bag_matched(&a, &b), 8);
        // In order: the aligner pays the swap as two substitutions (a tie with
        // a delete and an insert, which it breaks towards pairs): c d match.
        assert_eq!(ordered_matched(&mut al, &a, &b), Some(4));
        // A word missing on one side costs only that word.
        assert_eq!(ordered_matched(&mut al, &a, &t("a c d")), Some(6));
        // A merge counts its words on both sides.
        assert_eq!(ordered_matched(&mut al, &t("New York city"), &t("NewYork city")), Some(3 + 2));
        assert_eq!(bag_matched(&t("x x y"), &t("x y y")), 4);
    }

    #[test]
    fn columns_votes_and_majority() {
        let mut al = Aligner::new();
        // Nine readers: seven read "Pay 100 now", one "Pay 1OO now", one "Pay 100".
        let mut r: Vec<Option<Vec<String>>> = (0..7).map(|_| Some(t("Pay 100 now"))).collect();
        r.push(Some(t("Pay 1OO now")));
        r.push(Some(t("Pay 100")));
        let p = page(&r, &mut al);
        assert_eq!(p.usable, 9);
        assert_eq!(p.all, Columns { columns: 3, ge7: 3, ge5: 3, no_majority: 0 });
        // "100" is the numeric column.
        assert_eq!(p.numeric.columns, 1);
        assert_eq!(p.vs_majority[7], VsMajority { columns: 3, agree: 2, numeric_columns: 1, numeric_agree: 0 });
        assert_eq!(p.vs_majority[8].agree, 2);
        assert_eq!(p.vs_majority[0].agree, 3);
    }

    #[test]
    fn insertions_become_columns_and_split_votes_have_no_majority() {
        let mut al = Aligner::new();
        // Four readers: two insert "extra" after "a"; the votes on "b" split 2/1/1.
        let r = vec![Some(t("a b c")), Some(t("a b c")), Some(t("a extra x c")), Some(t("a extra y c"))];
        let p = page(&r, &mut al);
        // Columns a, b, c and one insertion column.
        assert_eq!(p.all.columns, 4);
        // a and c: 4 of 4 agree; b: 2 of 4 (b, b, x, y); extra: 2 of 4 (nothing, nothing, extra, extra).
        assert_eq!(p.all.no_majority, 2);
        assert_eq!(p.all.ge5, 0);
    }

    #[test]
    fn unusable_readers_do_not_vote_and_empty_readings_vote_nothing() {
        let mut al = Aligner::new();
        let r = vec![Some(t("one two")), None, Some(Vec::new()), Some(t("one two"))];
        let p = page(&r, &mut al);
        assert_eq!(p.usable, 3);
        assert_eq!(p.all, Columns { columns: 2, ge7: 0, ge5: 0, no_majority: 0 });
        assert_eq!(p.vs_majority[1], VsMajority::default());
        assert_eq!(p.vs_majority[2], VsMajority { columns: 2, agree: 0, numeric_columns: 0, numeric_agree: 0 });
        let mut tot = Totals::new(4);
        tot.add(&p, 4);
        assert_eq!(tot.pages_full, 0);
        // Pairs (0,2) and (2,3): 2 words each, nothing matched; (0,3): all matched.
        let all = tot.all_pairs();
        assert_eq!((all.tolerant, all.words), (4, 8));
        assert_eq!(tot.pairs_of(0, 4).tolerant_rate(), Some(4.0 / 6.0));
    }
}
