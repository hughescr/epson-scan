//! A "best known" reference text per page from the nine readings, with a
//! confidence class for every token. Pure logic: no I/O.
//!
//! # Backbone and passes
//!
//! Per page, the *backbone* is the hosted reading with the highest mean
//! order-tolerant agreement (multiset overlap, [`bag_matched`]) with the other
//! usable readings (any usable reading if no hosted one is). Pass 1 places every
//! other reading on the backbone (below), makes columns and votes; the
//! columns whose winner is a text (or "unreadable") make the pass-1 consensus
//! sequence, which keeps the backbone's order and adds what a majority had
//! that the backbone lacked. Pass 2 places *every* reading, the backbone's
//! own included, on that sequence and votes again; its columns are the result.
//! The reference order is the backbone's order of lines.
//!
//! # Placing a reading (order freedom)
//!
//! A reading is aligned to the backbone with scand's word aligner
//! ([`Aligner::align`]: edit distance over words, merges and splits of up to
//! three words with the same characters) twice:
//!
//! 1. in its own order;
//! 2. with its lines re-ordered: each of its lines (longest first) is found in
//!    the backbone with [`Aligner::anchor`] (free ends, only equal or similar
//!    words paired, a backbone word paired by one line only), a line not found
//!    stays after the line before it, the lines are sorted by where they were
//!    found, and the reading is aligned end to end in that order.
//!
//! The placement with more words matched wins (a tie keeps the reading's own
//! order). A re-ordered reading votes like any other: this is offline
//! consensus, not scand's replacement rule. A reading too large to align is
//! treated as missing on that page.
//!
//! What is alignment and not disagreement: a merge or split of words with the
//! same characters (`10,507` / `10, 507`); a word hyphenated at a line end on
//! one side and whole on the other (`informa-` `tion` / `information`: the
//! first part ends in a letter and `-`, the second starts with a lower-case
//! letter, and the join without the hyphen is the other side's word). Both
//! vote "equal to the backbone".
//!
//! # Columns
//!
//! Every backbone word is a column; each usable reader's vote there is its
//! paired word, "nothing" if it has none, or "unreadable" for a `[?]` token.
//! Words a reading has between two backbone words are placed in extra columns
//! of that gap: the longest such run in the gap is the gap's own backbone,
//! and the other readers' runs are aligned to it in order (their leftover
//! words get columns of their own).
//!
//! # Omissions
//!
//! A run of a reader's "nothing" votes on consecutive backbone words that
//! covers a whole backbone line of at least [`OMIT_LINE_MIN`] words, or at
//! least [`OMIT_RUN`] backbone words, is that reader's *omission* (it skipped
//! a line, a block, a table): its votes there are set aside, not counted as
//! dissent, and counted per reader.
//!
//! # Votes, weights and classes
//!
//! Each vote weighs [`Weights`] for its reader and the column's token kind
//! ([`Kind`]: digits, word, punctuation, from the most common text). The
//! *winner* has the largest weighted support (ties: more families, then more
//! readers, then the earlier reader). The five families are Apple Vision,
//! PaddleOCR-VL, OvisOCR2, Claude (three readers) and OpenAI (three readers);
//! a family's vote is its members' weighted plurality (a tie is no vote).
//! PaddleOCR-VL reads only the crops of Vision's layout blocks, so it cannot
//! see text that Vision did not find: its "nothing" vote is counted in the
//! Apple Vision family ([`vote_family`]), its texts in its own.
//!
//! - **settled**: the winner is a text; at least two families vote for it and
//!   none against; it holds at least [`SETTLED_SHARE`] of the weighted votes;
//!   no reader marked it unreadable.
//! - **probable**: a text winner with at least two families for it, at most
//!   one against, more than half the weighted votes, at most one `[?]`.
//! - **count**: the winner and another reader's text differ only in how many
//!   times a character repeats ([`differ_in_count`]), for a digit or
//!   punctuation token, or for a word when that other text has readers of two
//!   or more families. Agreement is no evidence about a count.
//! - **disputed**: any other text winner (no cross-family majority, two or
//!   more families against, two or more `[?]`), an "unreadable" winner, or a
//!   column whose winner is "nothing" while readers of two or more families
//!   with at least [`PRESENCE_SHARE`] of the weight have a word there.
//! - **single**: only one reader has a word there (a possible hallucination,
//!   or the only reader who saw it). Not in the reference text.
//! - **minority**: "nothing" wins against words of several readers without a
//!   presence dispute. Not in the reference text.
//!
//! Settled and probable tokens are the reference's truth; count and disputed
//! ones go to the human; single ones are sampled for the human.

use std::cmp::Reverse;

use scand::correct::{Aligner, Op, differ_in_count};

use crate::agree::bag_matched;
use crate::reading::Reading;

/// The nine readers, in report order (the same as [`crate::report::READERS`]).
pub const N: usize = 9;

/// Family names, and each reader's family.
pub const FAMILIES: [&str; 5] = ["Apple Vision", "PaddleOCR-VL", "OvisOCR2", "Claude", "OpenAI"];
pub const FAMILY_OF: [usize; N] = [0, 1, 2, 3, 3, 3, 4, 4, 4];

/// The family a vote counts in: a reader's own, except that PaddleOCR-VL's
/// "nothing" is Apple Vision's (Paddle reads only Vision's layout blocks, so
/// what Vision missed, Paddle misses too).
pub fn vote_family(r: usize, v: &Val) -> usize {
    if r == 1 && *v == Val::Nothing { FAMILY_OF[0] } else { FAMILY_OF[r] }
}

/// Whether reader `r` is one of the six hosted readers.
pub fn is_hosted(r: usize) -> bool {
    r >= 3
}

/// A backbone run of "nothing" votes this long is an omission.
pub const OMIT_RUN: usize = 6;
/// A whole backbone line this long (or longer) missed is an omission.
pub const OMIT_LINE_MIN: usize = 2;
/// The weighted share a settled token's winner needs.
pub const SETTLED_SHARE: f64 = 2.0 / 3.0;
/// The weighted share of words that makes "nothing" a presence dispute.
pub const PRESENCE_SHARE: f64 = 0.4;

/// What a token is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// A digit and no letter (amounts, dates, account numbers).
    Digits,
    /// At least one letter.
    Word,
    /// Neither.
    Punct,
}

impl Kind {
    pub const ALL: [Self; 3] = [Self::Digits, Self::Word, Self::Punct];

    pub fn of(text: &str) -> Self {
        if text.chars().any(char::is_alphabetic) {
            Self::Word
        } else if text.chars().any(|c| c.is_ascii_digit()) {
            Self::Digits
        } else {
            Self::Punct
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Digits => "digits",
            Self::Word => "word",
            Self::Punct => "punct",
        }
    }
}

/// A reader's value at a column.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Val {
    Nothing,
    Unreadable,
    Text(String),
}

impl Val {
    pub fn text(&self) -> Option<&str> {
        match self {
            Self::Text(t) => Some(t),
            _ => None,
        }
    }
}

/// One reader's vote at a column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vote {
    pub val: Val,
    /// The reader marked the word handwritten.
    pub hw: bool,
    /// Part of the reader's omission: set aside.
    pub omitted: bool,
}

/// A token's confidence class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Class {
    Settled,
    Probable,
    Count,
    Disputed,
    Single,
    Minority,
}

impl Class {
    pub const ALL: [Self; 6] = [Self::Settled, Self::Probable, Self::Count, Self::Disputed, Self::Single, Self::Minority];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Settled => "settled",
            Self::Probable => "probable",
            Self::Count => "count",
            Self::Disputed => "disputed",
            Self::Single => "single",
            Self::Minority => "minority",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.as_str() == s)
    }

    /// Whether the class is reference truth.
    pub fn is_truth(self) -> bool {
        matches!(self, Self::Settled | Self::Probable)
    }

    /// Whether every token of the class goes to the human.
    pub fn needs_ruling(self) -> bool {
        matches!(self, Self::Count | Self::Disputed)
    }
}

/// Vote weights per reader and token kind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weights(pub [[f64; 3]; N]);

impl Default for Weights {
    fn default() -> Self {
        Self([[1.0; 3]; N])
    }
}

impl Weights {
    pub fn of(&self, reader: usize, kind: Kind) -> f64 {
        self.0[reader][kind.index()]
    }

    /// Log-odds weights from measured reliability: `p = (agree + 9) / (seen +
    /// 10)` (a prior of 90 % worth ten observations, so a reader with few
    /// observations of a kind is neither trusted nor ignored), weight
    /// `ln(p / (1 - p))`, kept within [`MIN_WEIGHT`] and [`MAX_WEIGHT`].
    pub fn from_reliability(rel: &Reliability) -> Self {
        let mut w = [[1.0; 3]; N];
        for (r, row) in w.iter_mut().enumerate() {
            for (k, cell) in row.iter_mut().enumerate() {
                let p = (rel.agree[r][k] as f64 + 9.0) / (rel.seen[r][k] as f64 + 10.0);
                *cell = (p / (1.0 - p)).ln().clamp(MIN_WEIGHT, MAX_WEIGHT);
            }
        }
        Self(w)
    }
}

/// The least and most a vote weighs.
pub const MIN_WEIGHT: f64 = 0.05;
pub const MAX_WEIGHT: f64 = 6.0;

/// How a page is put together.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Try each reading with its lines re-ordered.
    pub reorder: bool,
    /// Set whole-line and long omissions aside.
    pub omissions: bool,
    /// Treat line-end hyphenation as alignment.
    pub hyphens: bool,
    /// 1 or 2 (see the module docs).
    pub passes: usize,
    pub weights: Weights,
}

impl Default for Options {
    fn default() -> Self {
        Self { reorder: true, omissions: true, hyphens: true, passes: 2, weights: Weights::default() }
    }
}

/// One column of the result.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// Per reader; `None`: no usable (or alignable) reading.
    pub votes: [Option<Vote>; N],
    /// The first token of a line of the reference order.
    pub starts_line: bool,
    pub winner: Val,
    pub class: Class,
    pub kind: Kind,
    /// The winner's share of the weighted votes.
    pub share: f64,
    /// How many readers (omissions included) share the most common value.
    pub top: usize,
}

impl Token {
    /// Whether the token is part of the reference text (a text or
    /// "unreadable" winner).
    pub fn in_text(&self) -> bool {
        !matches!(self.winner, Val::Nothing)
    }

    /// The distinct values with their readers (omitted votes left out), most
    /// readers first, ties in first-reader order.
    pub fn candidates(&self) -> Vec<(Val, Vec<usize>)> {
        let mut out: Vec<(Val, Vec<usize>)> = Vec::new();
        for (r, v) in self.votes.iter().enumerate() {
            let Some(v) = v.as_ref().filter(|v| !v.omitted) else { continue };
            match out.iter_mut().find(|(val, _)| *val == v.val) {
                Some(e) => e.1.push(r),
                None => out.push((v.val.clone(), vec![r])),
            }
        }
        out.sort_by_key(|(_, rs)| (Reverse(rs.len()), rs[0]));
        out
    }

    /// The text the column stands for when it has one: the winner's, or for a
    /// "nothing" winner the best-supported text.
    pub fn best_text(&self) -> Option<&str> {
        if let Val::Text(t) = &self.winner {
            return Some(t);
        }
        let mut best: Option<(&str, usize)> = None;
        for v in self.votes.iter().flatten().filter(|v| !v.omitted) {
            if let Val::Text(t) = &v.val {
                let n = self.votes.iter().flatten().filter(|o| !o.omitted && o.val == v.val).count();
                if best.is_none_or(|(_, b)| n > b) {
                    best = Some((t, n));
                }
            }
        }
        best.map(|(t, _)| t)
    }

    /// How many voters (omissions left out) marked the word handwritten, and
    /// how many hosted readers voted.
    pub fn hw_votes(&self) -> (usize, usize) {
        let mut marked = 0;
        let mut hosted = 0;
        for (r, v) in self.votes.iter().enumerate() {
            if let Some(v) = v.as_ref().filter(|v| !v.omitted && is_hosted(r)) {
                hosted += 1;
                marked += usize::from(v.hw);
            }
        }
        (marked, hosted)
    }
}

/// A page's result.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PageConsensus {
    pub tokens: Vec<Token>,
    pub usable: [bool; N],
    /// The pass-1 backbone reader.
    pub backbone: Option<usize>,
    /// Readers placed with their lines re-ordered in the last pass.
    pub reordered: [bool; N],
    /// Backbone tokens set aside as each reader's omissions in the last pass.
    pub omitted: [usize; N],
    /// Readers too large to align (treated as missing).
    pub too_large: [bool; N],
}

impl PageConsensus {
    /// The reference text: in-text tokens, `[?]` for an unreadable winner,
    /// lines as the reference order breaks them.
    pub fn text(&self) -> String {
        text_of(self.tokens.iter().map(|t| (t.starts_line, t.in_text().then(|| winner_text(&t.winner)))))
    }
}

/// The text a winner stands for in the reference.
pub fn winner_text(v: &Val) -> &str {
    match v {
        Val::Text(t) => t,
        Val::Unreadable => crate::prompt::UNREADABLE,
        Val::Nothing => "",
    }
}

/// Join tokens (`starts_line`, text if in the text) into lines; a line break
/// of a token not in the text carries to the next one that is.
pub fn text_of<'a>(tokens: impl Iterator<Item = (bool, Option<&'a str>)>) -> String {
    let mut s = String::new();
    let mut pending = false;
    for (starts, text) in tokens {
        pending |= starts;
        let Some(t) = text else { continue };
        if !s.is_empty() {
            s.push(if pending { '\n' } else { ' ' });
        }
        s.push_str(t);
        pending = false;
    }
    if !s.is_empty() {
        s.push('\n');
    }
    s
}

// ---------------------------------------------------------------- placing

/// Where one reading's words went on a backbone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Slot {
    /// No word of the reading.
    Gap,
    /// The reading's word `i` (equal or substituted).
    Tok(usize),
    /// Equal to the backbone word through a merge, a split or a line-end
    /// hyphen; `i` is the reading's word that holds it.
    Equal(usize),
}

/// A reading placed on a backbone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placed {
    /// Per backbone word.
    pub at: Vec<Slot>,
    /// Per gap (before backbone word `g`; the last is after the end): the
    /// reading's words there, in placed order.
    pub gaps: Vec<Vec<usize>>,
    pub reordered: bool,
    /// Backbone words matched (equal, merged, split or hyphen-joined).
    pub matched: usize,
}

/// `a` and `c` as one word when `a` is the first part of a word hyphenated at
/// a line end: `a` ends in a letter and `-`, `c` starts with a lower-case
/// letter.
pub fn hyphen_join(a: &str, c: &str) -> Option<String> {
    let stem = a.strip_suffix('-')?;
    if !stem.chars().last()?.is_alphabetic() || !c.chars().next()?.is_lowercase() {
        return None;
    }
    Some(format!("{stem}{c}"))
}

fn convert<B: AsRef<str>>(ops: &[Op], b: &[B], h: &[&str], perm: &[usize], hyphens: bool) -> Placed {
    let mut at = vec![Slot::Gap; b.len()];
    let mut gaps = vec![Vec::new(); b.len() + 1];
    let mut matched = 0;
    let mut next = 0;
    let joins = |x: &str, y: &str, whole: &str| hyphen_join(x, y).is_some_and(|j| j == whole);
    let mut i = 0;
    while i < ops.len() {
        if hyphens && let Some(pair) = ops.get(i + 1) {
            match (&ops[i], pair) {
                (Op::Sub { v, h: x }, Op::DelV { v: v2 }) | (Op::DelV { v: v2 }, Op::Sub { v, h: x })
                    if v + 1 == *v2 || *v2 + 1 == *v =>
                {
                    let first = (*v).min(*v2);
                    if joins(b[first].as_ref(), b[first + 1].as_ref(), h[*x]) {
                        at[first] = Slot::Equal(perm[*x]);
                        at[first + 1] = Slot::Equal(perm[*x]);
                        matched += 2;
                        next = first + 2;
                        i += 2;
                        continue;
                    }
                }
                (Op::Sub { v, h: x }, Op::InsH { h: x2 }) | (Op::InsH { h: x2 }, Op::Sub { v, h: x })
                    if x + 1 == *x2 || *x2 + 1 == *x =>
                {
                    let first = (*x).min(*x2);
                    if joins(h[first], h[first + 1], b[*v].as_ref()) {
                        at[*v] = Slot::Equal(perm[first]);
                        matched += 1;
                        next = v + 1;
                        i += 2;
                        continue;
                    }
                }
                _ => {}
            }
        }
        match &ops[i] {
            Op::Same { v, h } => {
                at[*v] = Slot::Tok(perm[*h]);
                matched += 1;
                next = v + 1;
            }
            Op::Sub { v, h } => {
                at[*v] = Slot::Tok(perm[*h]);
                next = v + 1;
            }
            Op::DelV { v } => next = v + 1,
            Op::InsH { h } => gaps[next].push(perm[*h]),
            Op::Merge { v, h } => {
                for k in v.clone() {
                    at[k] = Slot::Equal(perm[*h]);
                }
                matched += v.len();
                next = v.end;
            }
            Op::Split { v, h } => {
                at[*v] = Slot::Equal(perm[h.start]);
                matched += 1;
                next = v + 1;
            }
        }
        i += 1;
    }
    Placed { at, gaps, reordered: false, matched }
}

/// The reading's words in the order of its lines as found in the backbone,
/// or `None` if that is the reading's own order (or a table is too large).
fn line_order<B: AsRef<str>>(al: &mut Aligner, b: &[B], r: &Reading) -> Option<Vec<usize>> {
    let rt = r.texts();
    let n = r.lines.len();
    let mut by_size: Vec<usize> = (0..n).collect();
    by_size.sort_by_key(|&l| (Reverse(r.lines[l].len()), l));
    let mut claimed = vec![false; b.len()];
    let mut pos: Vec<Option<usize>> = vec![None; n];
    for &l in &by_size {
        let spans = al.anchor(&rt, std::slice::from_ref(&r.lines[l]), b, &mut claimed).ok()?;
        pos[l] = spans.first().cloned().flatten().map(|s| s.start);
    }
    let mut last = 0;
    let keys: Vec<(usize, usize)> = (0..n)
        .map(|l| {
            if let Some(p) = pos[l] {
                last = p;
            }
            (last, l)
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&l| keys[l]);
    if order.iter().enumerate().all(|(i, &l)| i == l) {
        return None;
    }
    Some(order.iter().flat_map(|&l| r.lines[l].clone()).collect())
}

/// Place reading `r` on backbone `b` (see the module docs); `None` if even
/// the in-order alignment is too large.
pub fn place<B: AsRef<str>>(al: &mut Aligner, b: &[B], r: &Reading, reorder: bool, hyphens: bool) -> Option<Placed> {
    let rt = r.texts();
    let ident: Vec<usize> = (0..r.len()).collect();
    let ops = al.align(b, &rt).ok()?.to_vec();
    let in_order = convert(&ops, b, &rt, &ident, hyphens);
    if !reorder || r.lines.len() < 2 || b.is_empty() {
        return Some(in_order);
    }
    let Some(perm) = line_order(al, b, r) else { return Some(in_order) };
    let pt: Vec<&str> = perm.iter().map(|&i| rt[i]).collect();
    let Ok(ops) = al.align(b, &pt) else { return Some(in_order) };
    let ops = ops.to_vec();
    let mut re = convert(&ops, b, &pt, &perm, hyphens);
    if re.matched > in_order.matched {
        re.reordered = true;
        Some(re)
    } else {
        Some(in_order)
    }
}

// ---------------------------------------------------------------- columns

#[derive(Debug, Clone)]
struct Col {
    votes: [Option<Vote>; N],
    starts_line: bool,
    /// The backbone line of a backbone word; `None` for a gap column.
    bline: Option<usize>,
}

fn val_of(r: &Reading, i: usize) -> Vote {
    let t = &r.toks[i];
    Vote { val: if t.unreadable { Val::Unreadable } else { Val::Text(t.text.clone()) }, hw: t.hw, omitted: false }
}

fn nothing() -> Vote {
    Vote { val: Val::Nothing, hw: false, omitted: false }
}

/// A backbone: words and, per word, its line.
struct Seq {
    texts: Vec<String>,
    line: Vec<usize>,
}

impl Seq {
    fn of_reading(r: &Reading) -> Self {
        let mut line = vec![0; r.len()];
        for (k, l) in r.lines.iter().enumerate() {
            for i in l.clone() {
                line[i] = k;
            }
        }
        Self { texts: r.toks.iter().map(|t| t.text.clone()).collect(), line }
    }

    fn starts_line(&self, v: usize) -> bool {
        v == 0 || self.line[v] != self.line[v - 1]
    }
}

fn columns(al: &mut Aligner, b: &Seq, readings: &[Option<&Reading>; N], placed: &[Option<Placed>; N]) -> Vec<Col> {
    let alive = |r: usize| readings[r].is_some() && placed[r].is_some();
    let empty_votes = || -> [Option<Vote>; N] { std::array::from_fn(|r| alive(r).then(nothing)) };
    let mut cols = Vec::with_capacity(b.texts.len() + 8);
    for g in 0..=b.texts.len() {
        gap_columns(al, g, readings, placed, &mut cols, &empty_votes);
        if g == b.texts.len() {
            break;
        }
        let votes: [Option<Vote>; N] = std::array::from_fn(|r| {
            let (Some(rd), Some(p)) = (readings[r], placed[r].as_ref()) else { return None };
            Some(match p.at[g] {
                Slot::Gap => nothing(),
                Slot::Tok(i) => val_of(rd, i),
                Slot::Equal(i) => {
                    let t = &rd.toks[i];
                    Vote {
                        val: if t.unreadable { Val::Unreadable } else { Val::Text(b.texts[g].clone()) },
                        hw: t.hw,
                        omitted: false,
                    }
                }
            })
        });
        cols.push(Col { votes, starts_line: b.starts_line(g), bline: Some(b.line[g]) });
    }
    cols
}

fn gap_columns(
    al: &mut Aligner,
    g: usize,
    readings: &[Option<&Reading>; N],
    placed: &[Option<Placed>; N],
    cols: &mut Vec<Col>,
    empty_votes: &dyn Fn() -> [Option<Vote>; N],
) {
    let seqs: [&[usize]; N] =
        std::array::from_fn(|r| placed[r].as_ref().filter(|_| readings[r].is_some()).map_or(&[][..], |p| &p.gaps[g][..]));
    let Some(gr) = (0..N).filter(|&r| !seqs[r].is_empty()).max_by_key(|&r| (seqs[r].len(), Reverse(r))) else { return };
    let Some(grd) = readings[gr] else { return };
    let base = cols.len();
    for &i in seqs[gr] {
        let mut votes = empty_votes();
        votes[gr] = Some(val_of(grd, i));
        cols.push(Col { votes, starts_line: grd.starts_line(i), bline: None });
    }
    let gtexts: Vec<&str> = seqs[gr].iter().map(|&i| grd.toks[i].text.as_str()).collect();
    let mut extra: Vec<(usize, usize, Col)> = Vec::new();
    for r in (0..N).filter(|&r| r != gr && !seqs[r].is_empty()) {
        let Some(rd) = readings[r] else { continue };
        let rtexts: Vec<&str> = seqs[r].iter().map(|&i| rd.toks[i].text.as_str()).collect();
        let ops = match al.align(&gtexts, &rtexts) {
            Ok(ops) => ops.to_vec(),
            Err(_) => (0..rtexts.len().min(gtexts.len())).map(|k| Op::Sub { v: k, h: k }).collect(),
        };
        let mut next = 0;
        for op in ops {
            match op {
                Op::Same { v, h } | Op::Sub { v, h } => {
                    cols[base + v].votes[r] = Some(val_of(rd, seqs[r][h]));
                    next = v + 1;
                }
                Op::Merge { v, h } => {
                    for k in v.clone() {
                        let mut vote = val_of(rd, seqs[r][h]);
                        if vote.val != Val::Unreadable {
                            vote.val = Val::Text(gtexts[k].to_owned());
                        }
                        cols[base + k].votes[r] = Some(vote);
                    }
                    next = v.end;
                }
                Op::Split { v, h } => {
                    let mut vote = val_of(rd, seqs[r][h.start]);
                    if vote.val != Val::Unreadable {
                        vote.val = Val::Text(gtexts[v].to_owned());
                    }
                    cols[base + v].votes[r] = Some(vote);
                    next = v + 1;
                }
                Op::DelV { v } => next = v + 1,
                Op::InsH { h } => {
                    let mut votes = empty_votes();
                    votes[r] = Some(val_of(rd, seqs[r][h]));
                    extra.push((next, r, Col { votes, starts_line: rd.starts_line(seqs[r][h]), bline: None }));
                }
            }
        }
        let _ = &mut next;
    }
    if extra.is_empty() {
        return;
    }
    // Leftover words go after the gap column they follow (stable by reader).
    extra.sort_by_key(|(after, r, _)| (*after, *r));
    let mut tail: Vec<Col> = cols.split_off(base);
    let mut extra = extra.into_iter().peekable();
    for (k, col) in tail.drain(..).enumerate() {
        while let Some((_, _, c)) = extra.next_if(|(after, _, _)| *after <= k) {
            cols.push(c);
        }
        cols.push(col);
    }
    cols.extend(extra.map(|(_, _, c)| c));
}

/// Set aside each reader's omissions (see the module docs); returns the
/// backbone words set aside per reader.
fn mark_omissions(cols: &mut [Col]) -> [usize; N] {
    let mut line_len: Vec<usize> = Vec::new();
    for c in cols.iter() {
        if let Some(l) = c.bline {
            if line_len.len() <= l {
                line_len.resize(l + 1, 0);
            }
            line_len[l] += 1;
        }
    }
    let mut out = [0; N];
    let is_nothing = |c: &Col, r: usize| matches!(&c.votes[r], Some(v) if v.val == Val::Nothing);
    for (r, total) in out.iter_mut().enumerate() {
        let mut i = 0;
        while i < cols.len() {
            if !(cols[i].bline.is_some() && is_nothing(&cols[i], r)) {
                i += 1;
                continue;
            }
            let mut j = i;
            let mut words = 0;
            let mut in_run: Vec<(usize, usize)> = Vec::new();
            while j < cols.len() && is_nothing(&cols[j], r) {
                if let Some(l) = cols[j].bline {
                    words += 1;
                    match in_run.last_mut() {
                        Some((line, n)) if *line == l => *n += 1,
                        _ => in_run.push((l, 1)),
                    }
                }
                j += 1;
            }
            let whole_line = in_run.iter().any(|&(l, n)| n == line_len[l] && n >= OMIT_LINE_MIN);
            if words >= OMIT_RUN || whole_line {
                for c in &mut cols[i..j] {
                    if let Some(v) = c.votes[r].as_mut() {
                        v.omitted = true;
                    }
                }
                *total += words;
            }
            i = j;
        }
    }
    out
}

// ---------------------------------------------------------------- deciding

struct Tally {
    val: Val,
    score: f64,
    count: usize,
    families: u8,
}

fn family_count(mask: u8) -> usize {
    mask.count_ones() as usize
}

/// Decide one column (see the module docs).
fn decide(col: &Col, w: &Weights) -> Token {
    let mut all: Vec<(&Val, usize)> = Vec::new();
    for v in col.votes.iter().flatten() {
        match all.iter_mut().find(|(x, _)| **x == v.val) {
            Some(e) => e.1 += 1,
            None => all.push((&v.val, 1)),
        }
    }
    let top = all.iter().map(|e| e.1).max().unwrap_or(0);
    let voters: Vec<(usize, &Val)> =
        (0..N).filter_map(|r| col.votes[r].as_ref().filter(|v| !v.omitted).map(|v| (r, &v.val))).collect();
    // The kind: of the most common text.
    let mut texts: Vec<(&str, usize)> = Vec::new();
    for (_, v) in &voters {
        if let Val::Text(t) = v {
            match texts.iter_mut().find(|(x, _)| x == t) {
                Some(e) => e.1 += 1,
                None => texts.push((t, 1)),
            }
        }
    }
    let kind = texts.iter().max_by_key(|(_, n)| *n).map_or(Kind::Word, |(t, _)| Kind::of(t));
    let mut tally: Vec<Tally> = Vec::new();
    for &(r, v) in &voters {
        let wt = w.of(r, kind);
        match tally.iter_mut().find(|t| t.val == *v) {
            Some(t) => {
                t.score += wt;
                t.count += 1;
                t.families |= 1 << vote_family(r, v);
            }
            None => tally.push(Tally { val: v.clone(), score: wt, count: 1, families: 1 << vote_family(r, v) }),
        }
    }
    let total: f64 = tally.iter().map(|t| t.score).sum();
    let mut token = Token {
        votes: col.votes.clone(),
        starts_line: col.starts_line,
        winner: Val::Nothing,
        class: Class::Minority,
        kind,
        share: 0.0,
        top,
    };
    let Some(best) = tally.iter().reduce(|a, b| {
        let order = b
            .score
            .total_cmp(&a.score)
            .then_with(|| (family_count(b.families), b.count).cmp(&(family_count(a.families), a.count)));
        if order.is_gt() { b } else { a }
    }) else {
        return token;
    };
    token.winner = best.val.clone();
    token.share = if total > 0.0 { best.score / total } else { 0.0 };
    // Family votes: each family's weighted plurality, a tie being no vote.
    let mut fam_for = 0;
    let mut fam_against = 0;
    for f in 0..FAMILIES.len() {
        let mut fv: Vec<(&Val, f64)> = Vec::new();
        for &(r, v) in voters.iter().filter(|(r, v)| vote_family(*r, v) == f) {
            match fv.iter_mut().find(|(x, _)| *x == v) {
                Some(e) => e.1 += w.of(r, kind),
                None => fv.push((v, w.of(r, kind))),
            }
        }
        fv.sort_by(|a, b| b.1.total_cmp(&a.1));
        match fv.as_slice() {
            [] => {}
            [(_, a), (_, b), ..] if a.total_cmp(b).is_eq() => {}
            [(v, _), ..] => {
                if **v == best.val {
                    fam_for += 1;
                } else {
                    fam_against += 1;
                }
            }
        }
    }
    let unreadable = voters.iter().filter(|(_, v)| **v == Val::Unreadable).count();
    token.class = match &best.val {
        Val::Nothing => {
            let words: Vec<&Tally> = tally.iter().filter(|t| t.val != Val::Nothing).collect();
            let readers: usize = words.iter().map(|t| t.count).sum();
            let families = family_count(words.iter().fold(0, |m, t| m | t.families));
            let score: f64 = words.iter().map(|t| t.score).sum();
            if readers == 1 {
                Class::Single
            } else if families >= 2 && total > 0.0 && score / total >= PRESENCE_SHARE {
                Class::Disputed
            } else {
                Class::Minority
            }
        }
        Val::Unreadable => Class::Disputed,
        Val::Text(win) => {
            let count = tally.iter().any(|t| {
                t.val.text().is_some_and(|x| differ_in_count(win, x)) && (kind != Kind::Word || family_count(t.families) >= 2)
            });
            if count {
                Class::Count
            } else if fam_for >= 2 && fam_against == 0 && token.share >= SETTLED_SHARE && unreadable == 0 {
                Class::Settled
            } else if fam_for >= 2 && fam_against <= 1 && token.share > 0.5 && unreadable <= 1 {
                Class::Probable
            } else {
                Class::Disputed
            }
        }
    };
    token
}

// ---------------------------------------------------------------- a page

/// The usable reader whose reading agrees most, order-tolerantly, with the
/// others: hosted readers first.
fn choose_backbone(readings: &[Option<&Reading>; N]) -> Option<usize> {
    let usable: Vec<usize> = (0..N).filter(|&r| readings[r].is_some_and(|x| !x.is_empty())).collect();
    let pool: Vec<usize> = if usable.iter().any(|&r| is_hosted(r)) {
        usable.iter().copied().filter(|&r| is_hosted(r)).collect()
    } else {
        usable.clone()
    };
    let texts: Vec<Option<Vec<&str>>> = readings.iter().map(|r| r.map(Reading::texts)).collect();
    let rate = |a: usize| -> f64 {
        let ta = texts[a].as_deref().unwrap_or(&[]);
        let (mut num, mut den) = (0_u64, 0_u64);
        for &o in usable.iter().filter(|&&o| o != a) {
            let tb = texts[o].as_deref().unwrap_or(&[]);
            num += bag_matched(ta, tb);
            den += (ta.len() + tb.len()) as u64;
        }
        if den == 0 { 0.0 } else { num as f64 / den as f64 }
    };
    pool.into_iter().map(|r| (r, rate(r))).reduce(|a, b| if b.1.total_cmp(&a.1).is_gt() { b } else { a }).map(|(r, _)| r)
}

fn identity(r: &Reading) -> Placed {
    Placed { at: (0..r.len()).map(Slot::Tok).collect(), gaps: vec![Vec::new(); r.len() + 1], reordered: false, matched: r.len() }
}

/// The consensus of one page. `readings[r]` is `None` for a reader with no
/// usable reading.
pub fn page(readings: &[Option<&Reading>; N], opts: &Options, al: &mut Aligner) -> PageConsensus {
    let mut out = PageConsensus { usable: std::array::from_fn(|r| readings[r].is_some()), ..Default::default() };
    let Some(bb) = choose_backbone(readings) else {
        return out;
    };
    out.backbone = Some(bb);
    let Some(bread) = readings[bb] else { return out };
    let mut seq = Seq::of_reading(bread);
    let mut placed: [Option<Placed>; N] = std::array::from_fn(|_| None);
    for pass in 1..=opts.passes.max(1) {
        for r in 0..N {
            let Some(rd) = readings[r] else { continue };
            placed[r] =
                if pass == 1 && r == bb { Some(identity(rd)) } else { place(al, &seq.texts, rd, opts.reorder, opts.hyphens) };
        }
        let mut cols = columns(al, &seq, readings, &placed);
        let omitted = if opts.omissions { mark_omissions(&mut cols) } else { [0; N] };
        let tokens: Vec<Token> = cols.iter().map(|c| decide(c, &opts.weights)).collect();
        if pass == opts.passes.max(1) {
            out.tokens = tokens;
            out.omitted = omitted;
            out.reordered = std::array::from_fn(|r| placed[r].as_ref().is_some_and(|p| p.reordered));
            out.too_large = std::array::from_fn(|r| readings[r].is_some() && placed[r].is_none());
            break;
        }
        // The next backbone: this pass's in-text tokens, lines carried.
        let mut texts = Vec::new();
        let mut line = Vec::new();
        let mut k = 0;
        let mut pending = false;
        for t in &tokens {
            pending |= t.starts_line;
            if !t.in_text() {
                continue;
            }
            if pending && !texts.is_empty() {
                k += 1;
            }
            pending = false;
            texts.push(winner_text(&t.winner).to_owned());
            line.push(k);
        }
        if texts.is_empty() {
            out.tokens = tokens;
            out.omitted = omitted;
            break;
        }
        seq = Seq { texts, line };
    }
    out
}

// ---------------------------------------------------------------- reliability

/// Per reader and token kind: columns where at least [`RELIABILITY_MIN_OTHERS`]
/// other voters of two or more families were unanimous (`seen`), and how many
/// of those the reader matched (`agree`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Reliability {
    pub seen: [[u64; 3]; N],
    pub agree: [[u64; 3]; N],
}

/// The fewest other voters whose unanimity counts.
pub const RELIABILITY_MIN_OTHERS: usize = 4;

impl Reliability {
    pub fn add(&mut self, o: &Self) {
        for r in 0..N {
            for k in 0..3 {
                self.seen[r][k] += o.seen[r][k];
                self.agree[r][k] += o.agree[r][k];
            }
        }
    }

    /// Observe a page's tokens.
    pub fn observe(&mut self, tokens: &[Token]) {
        for t in tokens {
            let voters: Vec<(usize, &Val)> =
                (0..N).filter_map(|r| t.votes[r].as_ref().filter(|v| !v.omitted).map(|v| (r, &v.val))).collect();
            for &(r, mine) in &voters {
                let others: Vec<&(usize, &Val)> = voters.iter().filter(|(o, _)| *o != r).collect();
                if others.len() < RELIABILITY_MIN_OTHERS {
                    continue;
                }
                let first = others[0].1;
                if others.iter().any(|(_, v)| *v != first) {
                    continue;
                }
                let fams = others.iter().fold(0_u8, |m, (o, v)| m | (1 << vote_family(*o, v)));
                if family_count(fams) < 2 {
                    continue;
                }
                let kind = first.text().or_else(|| mine.text()).map_or(Kind::Punct, Kind::of).index();
                self.seen[r][kind] += 1;
                self.agree[r][kind] += u64::from(mine == first);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rd(text: &str) -> Reading {
        Reading::parse(text).unwrap()
    }

    fn run(texts: [Option<&str>; N]) -> PageConsensus {
        let readings: [Option<Reading>; N] = std::array::from_fn(|r| texts[r].map(rd));
        let refs: [Option<&Reading>; N] = std::array::from_fn(|r| readings[r].as_ref());
        page(&refs, &Options::default(), &mut Aligner::new())
    }

    fn classes(p: &PageConsensus) -> Vec<(&str, Class)> {
        p.tokens.iter().map(|t| (t.best_text().unwrap_or("-"), t.class)).collect()
    }

    #[test]
    fn kinds() {
        assert_eq!(Kind::of("$1,204.00"), Kind::Digits);
        assert_eq!(Kind::of("B-1"), Kind::Word);
        assert_eq!(Kind::of("--"), Kind::Punct);
    }

    #[test]
    fn unanimous_page_is_settled_and_text_keeps_lines() {
        let t = "Invoice 42\nTotal $10.00";
        let p = run([Some(t); N]);
        assert!(p.tokens.iter().all(|t| t.class == Class::Settled));
        assert_eq!(p.text(), "Invoice 42\nTotal $10.00\n");
    }

    #[test]
    fn one_family_dissenting_is_probable_two_is_disputed() {
        // Vision says 1O0 where the rest say 100: one family against.
        let mut x = [Some("Pay 100 now"); N];
        x[0] = Some("Pay 1O0 now");
        let p = run(x);
        assert_eq!(classes(&p), [("Pay", Class::Settled), ("100", Class::Probable), ("now", Class::Settled)]);
        // Vision and Paddle both say 1O0: two families against.
        x[1] = Some("Pay 1O0 now");
        let p = run(x);
        assert_eq!(p.tokens[1].class, Class::Disputed);
        assert_eq!(p.tokens[1].winner, Val::Text("100".into()));
        // Vision and Paddle both lack it: Paddle reads only Vision's blocks,
        // so that is one family against.
        x[0] = Some("Pay now");
        x[1] = Some("Pay now");
        let p = run(x);
        assert_eq!(classes(&p), [("Pay", Class::Settled), ("100", Class::Probable), ("now", Class::Settled)]);
        // Vision and Ovis lack it: two families.
        x[1] = Some("Pay 100 now");
        x[2] = Some("Pay now");
        assert_eq!(run(x).tokens[1].class, Class::Disputed);
    }

    #[test]
    fn a_family_alone_cannot_settle() {
        // Only the three Claude readers have a reading.
        let x = [None, None, None, Some("a b"), Some("a b"), Some("a b"), None, None, None];
        let p = run(x);
        assert!(p.tokens.iter().all(|t| t.class == Class::Disputed));
    }

    #[test]
    fn reordered_blocks_still_agree() {
        // The hosted readers go row by row; Vision, Paddle and Ovis list the
        // columns as blocks.
        let rows = "Date Amount\nJan 10.00\nFeb 20.00\nMar 30.00";
        let cols = "Date\nJan\nFeb\nMar\nAmount\n10.00\n20.00\n30.00";
        let x = [Some(cols), Some(cols), Some(cols), Some(rows), Some(rows), Some(rows), Some(rows), Some(rows), Some(rows)];
        let p = run(x);
        assert!(p.reordered[0] && p.reordered[1] && p.reordered[2]);
        assert!(p.tokens.iter().all(|t| t.class == Class::Settled), "{:?}", classes(&p));
        assert_eq!(p.text(), format!("{rows}\n"));
        // Without the re-ordering, the same page has columns with no majority.
        let readings: [Option<Reading>; N] = std::array::from_fn(|r| x[r].map(rd));
        let refs: [Option<&Reading>; N] = std::array::from_fn(|r| readings[r].as_ref());
        let fixed = page(&refs, &Options { reorder: false, ..Options::default() }, &mut Aligner::new());
        assert!(fixed.tokens.iter().any(|t| t.class != Class::Settled));
    }

    #[test]
    fn splits_merges_and_hyphens_are_alignment() {
        let a = "Balance 10,507 is the infor-\nmation here";
        let b = "Balance 10, 507 is the information\nhere";
        let x = [Some(b), Some(a), Some(a), Some(a), Some(a), Some(b), Some(a), Some(b), Some(a)];
        let p = run(x);
        assert!(p.tokens.iter().all(|t| t.class == Class::Settled), "{:?}", classes(&p));
    }

    #[test]
    fn count_differences_are_their_own_class() {
        let mut x = [Some("Ref ***-**-5336 ok"); N];
        x[4] = Some("Ref ***-***-5336 ok");
        let p = run(x);
        assert_eq!(p.tokens[1].class, Class::Count);
        assert_eq!(p.tokens[0].class, Class::Settled);
    }

    #[test]
    fn markers_are_annotations_and_unreadable_counts() {
        let mut x = [Some("Signed <hw>Smith</hw> today"); N];
        x[0] = Some("Signed Srnith today");
        x[3] = Some("Signed [?] today");
        let p = run(x);
        assert_eq!(p.tokens[1].winner, Val::Text("Smith".into()));
        assert_eq!(p.tokens[1].class, Class::Probable);
        let (marked, hosted) = p.tokens[1].hw_votes();
        assert_eq!((marked, hosted), (5, 6));
        x[4] = Some("Signed [?] today");
        assert_eq!(run(x).tokens[1].class, Class::Disputed);
    }

    #[test]
    fn a_skipped_block_is_an_omission_not_a_dispute() {
        let full = "Header line here\nrow one a b c\nrow two d e f\nFooter";
        let skipped = "Header line here\nFooter";
        let mut x = [Some(full); N];
        x[5] = Some(skipped);
        x[2] = Some(skipped);
        let p = run(x);
        assert_eq!(p.omitted[5], 10);
        assert_eq!(p.omitted[2], 10);
        assert!(p.tokens.iter().all(|t| t.class == Class::Settled), "{:?}", classes(&p));
        // A single missing word is dissent, not an omission.
        let mut y = [Some("a b c d"); N];
        y[0] = Some("a c d");
        let q = run(y);
        assert_eq!(q.omitted[0], 0);
        assert_eq!(q.tokens[1].class, Class::Probable);
    }

    #[test]
    fn a_hallucinated_line_is_single_and_not_in_the_text() {
        let mut x = [Some("one two\nthree four"); N];
        x[7] = Some("one two\nInvented words\nthree four");
        let p = run(x);
        let singles: Vec<&str> = p.tokens.iter().filter(|t| t.class == Class::Single).filter_map(Token::best_text).collect();
        assert_eq!(singles, ["Invented", "words"]);
        assert_eq!(p.text(), "one two\nthree four\n");
    }

    #[test]
    fn missing_readers_do_not_count_against_a_page() {
        let mut x = [Some("alpha beta"); N];
        x[1] = None;
        x[8] = None;
        let p = run(x);
        assert!(p.tokens.iter().all(|t| t.class == Class::Settled));
        assert!(!p.usable[1] && !p.usable[8]);
    }

    #[test]
    fn weights_change_the_winner() {
        // Four readers say "x", five say "y"; the four weigh far more.
        let x = [Some("x"), Some("x"), Some("x"), Some("x"), Some("y"), Some("y"), Some("y"), Some("y"), Some("y")];
        let readings: [Option<Reading>; N] = std::array::from_fn(|r| x[r].map(rd));
        let refs: [Option<&Reading>; N] = std::array::from_fn(|r| readings[r].as_ref());
        let mut w = Weights::default();
        for r in 0..4 {
            w.0[r] = [5.0; 3];
        }
        let p = page(&refs, &Options { weights: w, ..Options::default() }, &mut Aligner::new());
        assert_eq!(p.tokens[0].winner, Val::Text("x".into()));
        let q = page(&refs, &Options::default(), &mut Aligner::new());
        assert_eq!(q.tokens[0].winner, Val::Text("y".into()));
    }

    #[test]
    fn reliability_counts_unanimous_others_and_gives_log_odds() {
        let mut x = [Some("a 1 ."); N];
        x[0] = Some("a 7 .");
        let p = run(x);
        let mut rel = Reliability::default();
        rel.observe(&p.tokens);
        assert_eq!(rel.seen[0], [1, 1, 1]);
        assert_eq!(rel.agree[0], [0, 1, 1]);
        // For any other reader, the digit column's others are not unanimous.
        assert_eq!((rel.seen[4], rel.agree[4]), ([0, 1, 1], [0, 1, 1]));
        let w = Weights::from_reliability(&rel);
        // Unseen: the prior, ln(0.9 / 0.1); one miss in one: ln(9 / 2).
        assert!((w.of(4, Kind::Digits) - 9.0_f64.ln()).abs() < 1e-9);
        assert!((w.of(0, Kind::Digits) - 4.5_f64.ln()).abs() < 1e-9);
    }

    #[test]
    fn text_of_carries_line_breaks_over_dropped_tokens() {
        let s = text_of([(true, Some("a")), (true, None), (false, Some("b")), (false, Some("c"))].into_iter());
        assert_eq!(s, "a\nb c\n");
    }
}
