//! A "best known" reference text per page from the nine readings, with a
//! confidence class for every token. Pure logic: no I/O.
//!
//! The governing rule: a token is truth (`settled` or `probable`) only on
//! evidence that does not depend on a choice the algorithm made in its
//! favour. Where the evidence is unclear the token goes to review
//! (`disputed`, `count`, `boundary`), never silently into the truth and never
//! silently out of the text.
//!
//! # Backbone and passes
//!
//! Per page, the *backbone* is the usable hosted reading (any usable reading
//! if no hosted one is) with the highest mean pairwise agreement with the
//! others (multiset overlap, [`bag_matched`], as a share of the two lengths).
//! Pass 1 places every other reading on the backbone (below), makes columns
//! and votes; the columns whose winner is a text (or "unreadable") make the
//! pass-1 consensus sequence, in the backbone's order of lines. Pass 2 places
//! *every* reading, the backbone's own included, on that sequence and votes
//! again; its columns are the result. A presence conflict found in pass 1
//! (below) stays attached to its word through pass 2: that word is never
//! better than `disputed`. If pass 2 cannot place a reader that pass 1 placed,
//! the pass-1 result stands.
//!
//! An empty reading (no token) is not a voter. A page whose readers (two or
//! more) cannot be placed except the backbone is *unaligned*: it has no
//! reference, and the report counts it.
//!
//! # Aligning
//!
//! scand's word aligner ([`Aligner::align`]: edit distance over words, merges
//! and splits of up to three words with the same characters), with an exact
//! equality fast path. A pair of sequences too large for one table (16
//! million cells, or [`WORK_BUDGET`] character pairs) is cut at words that
//! occur exactly once in each, in an order both keep (the longest increasing
//! chain), and each segment is aligned in one table; a reading with a segment
//! still too large is not placed on that page (reported as too large).
//!
//! # Placing a reading (order freedom)
//!
//! A reading is aligned to the backbone twice, in its own order and with its
//! lines re-ordered, and the placement that matches more backbone words
//! holding a letter wins (a tie keeps its own order; digits and punctuation do
//! not choose a placement). Re-ordering moves a line only on evidence other
//! than the tokens it might be voting on:
//!
//! - a line holding an *anchor word* (letters, two or more characters, that
//!   occurs exactly once in the reading and exactly once in the backbone) goes
//!   where that word is in the backbone;
//! - with line geometry (Apple Vision's boxes), a line without an anchor word
//!   goes next to an anchored line of the same row (vertical overlap of at
//!   least half the smaller height): after its left neighbour, else before its
//!   right one;
//! - any other line stays after the line before it in the reader's order.
//!
//! A line without such evidence whose words, found in the backbone
//! ([`Aligner::anchor`]), sit out of the reader's own order relative to its
//! neighbours is *ambiguous* (repeated labels, repeated values): its votes are
//! flagged. An ambiguous vote is no support (it is where it is because of its
//! own value): a column with one is never `settled`, its families and
//! presence are counted without it, and where it differs from the winner the
//! column is `disputed` at best. Scoring and crop location place readings the
//! same way.
//!
//! # Joins are correspondence, not agreement
//!
//! A merge or split of the same characters (`10,507` / `10, 507`,
//! `cannot` / `can not`) and a word hyphenated at a genuine line end of the
//! reading that has the hyphen (`infor-` at the end of a line, `mation` at the
//! start of the next) only say which columns correspond. The reader's vote
//! keeps its own text and token boundaries: one token covering several
//! backbone words votes its text at the first and "nothing" at the others (a
//! *continuation*); several tokens covering one backbone word vote their texts
//! joined by a space; a line-end hyphen join votes the two parts as one word
//! with the hyphen (`infor-mation`). These are disagreements and are voted as
//! such. A hyphen that is not at a line end is no join at all.
//!
//! # Columns
//!
//! Every backbone word is a column; each usable reader's vote there is its
//! paired word, "nothing" if it has none, or "unreadable" for a `[?]` token.
//! Words a reading has between two backbone words are placed in extra columns
//! of that gap: the longest such run in the gap is the gap's own backbone, and
//! the other readers' runs are aligned to it in order (their leftover words
//! get columns of their own; a run that cannot be aligned gets columns of its
//! own, never made-up pairings).
//!
//! # Omissions
//!
//! A reader's "nothing" is a vote that the word is not there, except over a
//! region the reader evidently skipped: within one run of its "nothing" votes
//! on consecutive backbone words, the whole backbone lines whose every word
//! has words from readers of two or more presence families other than this
//! reader; if there are at least [`OMIT_LINES`] such lines of at least
//! [`OMIT_RUN`] words in all, the reader's votes on those lines (and only
//! those) are set aside as its *omission*. A single missing line is a vote.
//!
//! # Votes, weights, families and classes
//!
//! Each vote weighs [`Weights`] for its reader and the column's token kind
//! ([`Kind`]: digits if any candidate is digits, else word if any has a
//! letter, else punctuation). Families: Apple Vision, PaddleOCR-VL, OvisOCR2,
//! Claude (three readers), OpenAI (three readers). For *characters* each is
//! its own family; for *presence* (is a word there at all) PaddleOCR-VL counts
//! in Apple Vision's family: it reads only the crops of Vision's layout
//! blocks. PaddleOCR-VL's "nothing" where Vision also has nothing is not a
//! vote at all (it follows from Vision's layout). No family carries the
//! weighted share alone: a family whose weight in a column exceeds all the
//! others' together is scaled down to equal them. The *winner* has the largest
//! capped weight (ties: more families, then more readers, then the earlier
//! reader). A family's vote is its members' weighted plurality (a tie is no
//! vote); a presence family's vote is the plurality of "a word" and
//! "nothing".
//!
//! - **settled**: a text winner; at least two character families for it and
//!   none against; at least two presence families with a word and none with
//!   "nothing"; at least [`SETTLED_SHARE`] of the capped weight; no `[?]`; no
//!   ambiguous vote; no presence conflict carried from pass 1.
//! - **probable**: a text winner with at least two character families for it
//!   and at most one against; at least two presence families with a word and
//!   at most one with "nothing"; more than half the capped weight; at most
//!   one `[?]`; no ambiguous dissent; no carried presence conflict.
//! - **count**: the winner and another reader's text differ only in how many
//!   times a character repeats ([`differ_in_count`]), for a digit or
//!   punctuation token, or for a word when that other text has readers of two
//!   or more families. Agreement is no evidence about a count.
//! - **boundary**: what would be `disputed`, where every vote is either a
//!   join (merge, split, line-end hyphen) or the backbone word itself: the
//!   readers agree on the characters and differ in token boundaries.
//! - **disputed**: any other column with a text or `[?]` winner, and any
//!   column where "nothing" wins against words of two or more readers.
//! - **single**: "nothing" wins against one reader's word (a possible
//!   hallucination, or the only reader who saw it). Not in the reference text.
//!
//! A *presence conflict*: words and "nothing" in one column, with "nothing"
//! from two or more presence families, or "nothing" winning against two or
//! more readers' words. Settled and probable tokens are the reference's
//! truth; count, boundary and disputed ones go to the human; single ones are
//! sampled for the human.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::ops::Range;

use scand::correct::{Aligner, Op, differ_in_count, fits};

use crate::agree::bag_matched;
use crate::reading::Reading;

/// The version of the method, part of the reference's generation id.
pub const ALGO_VERSION: &str = "panel-consensus/2";

/// The nine readers, in report order (the same as [`crate::report::READERS`]).
pub const N: usize = 9;

/// Family names, and each reader's family (for characters).
pub const FAMILIES: [&str; 5] = ["Apple Vision", "PaddleOCR-VL", "OvisOCR2", "Claude", "OpenAI"];
pub const FAMILY_OF: [usize; N] = [0, 1, 2, 3, 3, 3, 4, 4, 4];
/// Each reader's family for presence: PaddleOCR-VL shares Apple Vision's.
pub const PRESENCE_FAMILY_OF: [usize; N] = [0, 0, 2, 3, 3, 3, 4, 4, 4];
/// Apple Vision and PaddleOCR-VL, by index.
pub const VISION: usize = 0;
pub const PADDLE: usize = 1;

/// Whether reader `r` is one of the six hosted readers.
pub fn is_hosted(r: usize) -> bool {
    r >= 3
}

/// The fewest backbone words an omission covers.
pub const OMIT_RUN: usize = 6;
/// The fewest whole backbone lines an omission covers.
pub const OMIT_LINES: usize = 2;
/// The weighted share a settled token's winner needs.
pub const SETTLED_SHARE: f64 = 2.0 / 3.0;
/// The most character pairs one alignment table may compare (the aligner
/// compares the characters of every pair of words it weighs).
pub const WORK_BUDGET: u128 = 2_000_000_000;

/// What a token is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// A digit (any Unicode number, full-width included) and no letter.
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
        } else if text.chars().any(char::is_numeric) {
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
#[expect(clippy::struct_excessive_bools, reason = "four independent facts about one vote, each read on its own")]
pub struct Vote {
    pub val: Val,
    /// The reader marked the word handwritten.
    pub hw: bool,
    /// Part of the reader's omission: set aside.
    pub omitted: bool,
    /// From a merge, split or line-end hyphen join (same characters as the
    /// backbone words it covers, token boundaries aside).
    pub join: bool,
    /// From a line whose place the re-ordering could not establish from
    /// independent evidence (see the module docs).
    pub ambiguous: bool,
}

impl Vote {
    fn plain(val: Val, hw: bool) -> Self {
        Self { val, hw, omitted: false, join: false, ambiguous: false }
    }
}

/// A token's confidence class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Class {
    Settled,
    Probable,
    Count,
    Disputed,
    Boundary,
    Single,
}

impl Class {
    pub const ALL: [Self; 6] = [Self::Settled, Self::Probable, Self::Count, Self::Disputed, Self::Boundary, Self::Single];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Settled => "settled",
            Self::Probable => "probable",
            Self::Count => "count",
            Self::Disputed => "disputed",
            Self::Boundary => "boundary",
            Self::Single => "single",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.as_str() == s)
    }

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|c| *c == self).unwrap_or(0)
    }

    /// Whether the class is reference truth.
    pub fn is_truth(self) -> bool {
        matches!(self, Self::Settled | Self::Probable)
    }

    /// Whether every token of the class goes to the human.
    pub fn needs_ruling(self) -> bool {
        matches!(self, Self::Count | Self::Disputed | Self::Boundary)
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
    /// Set evident skipped regions aside (see the module docs).
    pub omissions: bool,
    /// Treat a word hyphenated at a line end as a join.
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

/// A line's box on the page: x, y, width, height (pixels).
pub type LineBox = [f64; 4];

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
    /// The winner's share of the capped weighted votes.
    pub share: f64,
    /// How many readers (omissions included) share the most common value.
    pub top: usize,
    /// Words against "nothing" (see the module docs).
    pub presence_conflict: bool,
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
    /// Readers with a non-empty reading.
    pub usable: [bool; N],
    /// Readers whose reading had no token (not voters).
    pub empty: [bool; N],
    /// The pass-1 backbone reader.
    pub backbone: Option<usize>,
    /// Readers placed with their lines re-ordered in the last pass.
    pub reordered: [bool; N],
    /// Readers' tokens in ambiguous lines (see the module docs).
    pub ambiguous: [usize; N],
    /// Backbone tokens set aside as each reader's omissions in the last pass.
    pub omitted: [usize; N],
    /// Readers too large to align (not voters on this page).
    pub too_large: [bool; N],
    /// Two or more usable readers, but none could be placed on the
    /// backbone: the page has no reference.
    pub unaligned: bool,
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

// ---------------------------------------------------------------- aligning

fn chars_of<S: AsRef<str>>(w: &[S]) -> u128 {
    w.iter().map(|s| s.as_ref().chars().count() as u128).sum::<u128>().max(1)
}

/// Whether one aligner table may take `a` by `b`.
pub fn fits_whole<A: AsRef<str>, B: AsRef<str>>(a: &[A], b: &[B]) -> bool {
    fits(a.len(), b.len()) && chars_of(a) * chars_of(b) <= WORK_BUDGET
}

fn shift(op: &Op, da: usize, db: usize) -> Op {
    match op {
        Op::Same { v, h } => Op::Same { v: v + da, h: h + db },
        Op::Sub { v, h } => Op::Sub { v: v + da, h: h + db },
        Op::DelV { v } => Op::DelV { v: v + da },
        Op::InsH { h } => Op::InsH { h: h + db },
        Op::Merge { v, h } => Op::Merge { v: v.start + da..v.end + da, h: h + db },
        Op::Split { v, h } => Op::Split { v: v + da, h: h.start + db..h.end + db },
    }
}

/// Words that occur exactly once in `a` and once in `b`, as `(index in a,
/// index in b)`, in the longest chain whose `b` indices increase with `a`.
fn unique_chain<A: AsRef<str>, B: AsRef<str>>(a: &[A], b: &[B]) -> Vec<(usize, usize)> {
    let mut ca: HashMap<&str, (usize, usize)> = HashMap::new();
    for (i, w) in a.iter().enumerate() {
        ca.entry(w.as_ref()).or_insert((0, i)).0 += 1;
    }
    let mut cb: HashMap<&str, (usize, usize)> = HashMap::new();
    for (i, w) in b.iter().enumerate() {
        cb.entry(w.as_ref()).or_insert((0, i)).0 += 1;
    }
    let mut pairs: Vec<(usize, usize)> = ca
        .iter()
        .filter(|(_, (n, _))| *n == 1)
        .filter_map(|(w, (_, ia))| cb.get(w).filter(|(n, _)| *n == 1).map(|(_, ib)| (*ia, *ib)))
        .collect();
    pairs.sort_unstable();
    // Longest strictly increasing subsequence of the b indices.
    let mut tails: Vec<usize> = Vec::new();
    let mut prev: Vec<Option<usize>> = vec![None; pairs.len()];
    for (k, &(_, ib)) in pairs.iter().enumerate() {
        let pos = tails.partition_point(|&t| pairs[t].1 < ib);
        if pos > 0 {
            prev[k] = Some(tails[pos - 1]);
        }
        if pos == tails.len() {
            tails.push(k);
        } else {
            tails[pos] = k;
        }
    }
    let mut chain = Vec::with_capacity(tails.len());
    let mut at = tails.last().copied();
    while let Some(k) = at {
        chain.push(pairs[k]);
        at = prev[k];
    }
    chain.reverse();
    chain
}

/// Align reading words `b` to backbone words `a` (see the module docs);
/// `None` if a segment is too large.
pub fn align_ops<A: AsRef<str>, B: AsRef<str>>(al: &mut Aligner, a: &[A], b: &[B]) -> Option<Vec<Op>> {
    if a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.as_ref() == y.as_ref()) {
        return Some((0..a.len()).map(|i| Op::Same { v: i, h: i }).collect());
    }
    if fits_whole(a, b) {
        return al.align(a, b).ok().map(<[Op]>::to_vec);
    }
    let mut ops = Vec::with_capacity(a.len().max(b.len()));
    let (mut pa, mut pb) = (0, 0);
    for (ia, ib) in unique_chain(a, b).into_iter().chain(std::iter::once((a.len(), b.len()))) {
        let (sa, sb) = (&a[pa..ia], &b[pb..ib]);
        if sa.is_empty() {
            ops.extend((pb..ib).map(|h| Op::InsH { h }));
        } else if sb.is_empty() {
            ops.extend((pa..ia).map(|v| Op::DelV { v }));
        } else {
            if !fits_whole(sa, sb) {
                return None;
            }
            let seg = al.align(sa, sb).ok()?;
            ops.extend(seg.iter().map(|op| shift(op, pa, pb)));
        }
        if ia < a.len() {
            ops.push(Op::Same { v: ia, h: ib });
        }
        pa = ia + 1;
        pb = ib + 1;
    }
    Some(ops)
}

// ---------------------------------------------------------------- placing

/// A backbone: words and, per word, its line.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Seq {
    pub texts: Vec<String>,
    pub line: Vec<usize>,
}

impl Seq {
    pub fn of_reading(r: &Reading) -> Self {
        Self { texts: r.toks.iter().map(|t| t.text.clone()).collect(), line: r.line_of() }
    }

    /// From words and whether each starts a line.
    pub fn from_words<S: AsRef<str>>(words: impl Iterator<Item = (S, bool)>) -> Self {
        let mut out = Self::default();
        let mut k = 0;
        for (w, starts) in words {
            if starts && !out.texts.is_empty() {
                k += 1;
            }
            out.texts.push(w.as_ref().to_owned());
            out.line.push(k);
        }
        out
    }

    pub fn len(&self) -> usize {
        self.texts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.texts.is_empty()
    }

    pub fn starts_line(&self, v: usize) -> bool {
        v == 0 || self.line[v] != self.line[v - 1]
    }
}

/// Where one reading's words went on a backbone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Slot {
    /// No word of the reading.
    Gap,
    /// The reading's word `i` (equal or substituted).
    Tok(usize),
    /// The first backbone word of join `j` ([`Placed::joins`]).
    Join(usize),
    /// A later backbone word of join `j`: the reading's word for it is part of
    /// the join's text.
    Cont(usize),
}

/// A merge, split or line-end hyphen join: reading words and the backbone
/// words they cover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinSpan {
    /// The reading's words.
    pub words: Vec<usize>,
    /// The backbone words covered.
    pub cols: Range<usize>,
    /// The reader's own text for the span (see the module docs).
    pub text: String,
}

/// A reading placed on a backbone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placed {
    /// Per backbone word.
    pub at: Vec<Slot>,
    /// Per gap (before backbone word `g`; the last is after the end): the
    /// reading's words there, in placed order.
    pub gaps: Vec<Vec<usize>>,
    pub joins: Vec<JoinSpan>,
    pub reordered: bool,
    /// Backbone words holding a letter that were matched (equal or joined).
    pub matched: usize,
    /// Per reading word: in an ambiguous line (empty: none is).
    pub ambiguous: Vec<bool>,
}

impl Placed {
    fn new(n: usize) -> Self {
        Self {
            at: vec![Slot::Gap; n],
            gaps: vec![Vec::new(); n + 1],
            joins: Vec::new(),
            reordered: false,
            matched: 0,
            ambiguous: Vec::new(),
        }
    }

    fn join(&mut self, words: Vec<usize>, cols: Range<usize>, text: String) {
        let j = self.joins.len();
        for (k, c) in cols.clone().enumerate() {
            self.at[c] = if k == 0 { Slot::Join(j) } else { Slot::Cont(j) };
        }
        self.joins.push(JoinSpan { words, cols, text });
    }

    /// Whether reading word `i` is in an ambiguous line.
    pub fn amb(&self, i: usize) -> bool {
        self.ambiguous.get(i).copied().unwrap_or(false)
    }

    /// The reading's word a slot holds (the first word of a join).
    pub fn word_at(&self, s: Slot) -> Option<usize> {
        match s {
            Slot::Gap => None,
            Slot::Tok(i) => Some(i),
            Slot::Join(j) | Slot::Cont(j) => self.joins[j].words.first().copied(),
        }
    }

    /// The reading's words placed on backbone words (pairs and joins).
    pub fn placed_words(&self) -> Vec<usize> {
        let mut out: Vec<usize> = self.at.iter().filter_map(|s| if let Slot::Tok(i) = s { Some(*i) } else { None }).collect();
        out.extend(self.joins.iter().flat_map(|j| j.words.iter().copied()));
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// `a` and `c` as one word when `a` is the first part of a word hyphenated:
/// `a` ends in a letter and `-`, `c` starts with a lower-case letter.
pub fn hyphen_join(a: &str, c: &str) -> Option<String> {
    let stem = a.strip_suffix('-')?;
    if !stem.chars().last()?.is_alphabetic() || !c.chars().next()?.is_lowercase() {
        return None;
    }
    Some(format!("{stem}{c}"))
}

fn lettered(t: &str) -> bool {
    t.chars().any(char::is_alphabetic)
}

/// Placement of ops (backbone `b`, reading words `h` in the order `perm` of
/// reading `rd`).
fn convert(ops: &[Op], b: &Seq, h: &[&str], perm: &[usize], rd: &Reading, hyphens: bool) -> Placed {
    let mut p = Placed::new(b.len());
    let mut next = 0;
    let mut i = 0;
    while i < ops.len() {
        if hyphens && let Some(pair) = ops.get(i + 1) {
            match (&ops[i], pair) {
                // The backbone has the line-end hyphen; the reading one word.
                (Op::Sub { v, h: x }, Op::DelV { v: v2 }) | (Op::DelV { v: v2 }, Op::Sub { v, h: x })
                    if v + 1 == *v2 || *v2 + 1 == *v =>
                {
                    let first = (*v).min(*v2);
                    if b.starts_line(first + 1) && hyphen_join(&b.texts[first], &b.texts[first + 1]).is_some_and(|j| j == h[*x]) {
                        p.join(vec![perm[*x]], first..first + 2, h[*x].to_owned());
                        p.matched += usize::from(lettered(&b.texts[first])) + usize::from(lettered(&b.texts[first + 1]));
                        next = first + 2;
                        i += 2;
                        continue;
                    }
                }
                // The reading has the line-end hyphen; the backbone one word.
                (Op::Sub { v, h: x }, Op::InsH { h: x2 }) | (Op::InsH { h: x2 }, Op::Sub { v, h: x })
                    if x + 1 == *x2 || *x2 + 1 == *x =>
                {
                    let first = (*x).min(*x2);
                    let (a, c) = (perm[first], perm[first + 1]);
                    if c == a + 1 && rd.starts_line(c) && hyphen_join(h[first], h[first + 1]).is_some_and(|j| j == b.texts[*v]) {
                        p.join(vec![a, c], *v..*v + 1, format!("{}{}", h[first], h[first + 1]));
                        p.matched += usize::from(lettered(&b.texts[*v]));
                        next = v + 1;
                        i += 2;
                        continue;
                    }
                }
                _ => {}
            }
        }
        match &ops[i] {
            Op::Same { v, h: x } => {
                p.at[*v] = Slot::Tok(perm[*x]);
                p.matched += usize::from(lettered(&b.texts[*v]));
                next = v + 1;
            }
            Op::Sub { v, h: x } => {
                p.at[*v] = Slot::Tok(perm[*x]);
                next = v + 1;
            }
            Op::DelV { v } => next = v + 1,
            Op::InsH { h: x } => p.gaps[next].push(perm[*x]),
            Op::Merge { v, h: x } => {
                p.matched += v.clone().filter(|&c| lettered(&b.texts[c])).count();
                p.join(vec![perm[*x]], v.clone(), h[*x].to_owned());
                next = v.end;
            }
            Op::Split { v, h: xs } => {
                p.matched += usize::from(lettered(&b.texts[*v]));
                let text = xs.clone().map(|x| h[x]).collect::<Vec<_>>().join(" ");
                p.join(xs.clone().map(|x| perm[x]).collect(), *v..*v + 1, text);
                next = v + 1;
            }
        }
        i += 1;
    }
    p
}

/// Whether `t` may anchor a line: letters, two or more characters, no `[?]`.
fn anchor_word(t: &str) -> bool {
    t.chars().count() >= 2 && lettered(t) && !t.contains(crate::prompt::UNREADABLE)
}

/// Whether two line boxes share a row (vertical overlap of at least half the
/// smaller height).
fn same_row(a: &LineBox, b: &LineBox) -> bool {
    let overlap = (a[1] + a[3]).min(b[1] + b[3]) - a[1].max(b[1]);
    overlap > 0.0 && overlap >= 0.5 * a[3].min(b[3]).max(1.0)
}

/// A reading's lines re-ordered on evidence (see the module docs).
struct LineOrder {
    /// The reading's words in the new order.
    perm: Vec<usize>,
    moved: bool,
    /// Per reading word: in an ambiguous line.
    ambiguous: Vec<bool>,
}

fn line_order(al: &mut Aligner, b: &Seq, r: &Reading, geo: Option<&[LineBox]>) -> Option<LineOrder> {
    let n = r.lines.len();
    let rt = r.texts();
    if n < 2 || b.is_empty() || chars_of(&rt) * chars_of(&b.texts) > WORK_BUDGET {
        return None;
    }
    // Where each line's words are found in the backbone (for the ambiguity
    // test only: never to place a line).
    let mut by_size: Vec<usize> = (0..n).collect();
    by_size.sort_by_key(|&l| (Reverse(r.lines[l].len()), l));
    let mut claimed = vec![false; b.len()];
    let mut found: Vec<Option<usize>> = vec![None; n];
    for &l in &by_size {
        let spans = al.anchor(&rt, std::slice::from_ref(&r.lines[l]), &b.texts, &mut claimed).ok()?;
        found[l] = spans.first().cloned().flatten().map(|s| s.start);
    }
    // Anchor words.
    let mut in_b: HashMap<&str, (usize, usize)> = HashMap::new();
    for (i, t) in b.texts.iter().enumerate() {
        in_b.entry(t.as_str()).or_insert((0, i)).0 += 1;
    }
    let mut in_r: HashMap<&str, usize> = HashMap::new();
    for t in &rt {
        *in_r.entry(t).or_default() += 1;
    }
    let anchored: Vec<Option<usize>> = (0..n)
        .map(|l| {
            r.lines[l].clone().enumerate().find_map(|(k, i)| {
                let t = rt[i];
                let e = in_b.get(t).filter(|e| e.0 == 1)?;
                (anchor_word(t) && in_r.get(t) == Some(&1)).then(|| e.1.saturating_sub(k))
            })
        })
        .collect();
    // Keys: (backbone position, tier, own index); tier 0 before an anchored
    // line of the same position, 1 the anchored line, 2 after it.
    let mut key: Vec<Option<(usize, u8)>> = anchored.iter().map(|a| a.map(|p| (p, 1))).collect();
    let mut by_geo = vec![false; n];
    if let Some(g) = geo.filter(|g| g.len() == n) {
        for l in 0..n {
            if key[l].is_some() {
                continue;
            }
            let row: Vec<usize> = (0..n).filter(|&m| anchored[m].is_some() && same_row(&g[l], &g[m])).collect();
            let tol = 0.25 * g[l][3];
            let left = row
                .iter()
                .copied()
                .filter(|&m| g[m][0] + g[m][2] <= g[l][0] + tol)
                .max_by(|&a, &c| (g[a][0] + g[a][2]).total_cmp(&(g[c][0] + g[c][2])));
            let right = row.iter().copied().filter(|&m| g[m][0] >= g[l][0]).min_by(|&a, &c| g[a][0].total_cmp(&g[c][0]));
            if let Some(m) = left {
                key[l] = anchored[m].map(|p| (p, 2));
            } else if let Some(m) = right {
                key[l] = anchored[m].map(|p| (p, 0));
            }
            by_geo[l] = key[l].is_some();
        }
    }
    let mut last = 0;
    let keys: Vec<(usize, u8, usize)> = (0..n)
        .map(|l| {
            let (p, t) = key[l].unwrap_or((last, 2));
            last = p;
            (p, t, l)
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&l| keys[l]);
    let moved = order.iter().enumerate().any(|(i, &l)| i != l);
    // Ambiguous: no evidence, and found out of the reader's own order.
    let seen: Vec<usize> = (0..n).filter(|&l| found[l].is_some()).collect();
    let mut ambiguous = vec![false; r.len()];
    for (k, &l) in seen.iter().enumerate() {
        if anchored[l].is_some() || by_geo[l] {
            continue;
        }
        let p = found[l].unwrap_or(0);
        let before = k > 0 && found[seen[k - 1]].is_some_and(|q| q > p);
        let after = seen.get(k + 1).is_some_and(|&m| found[m].is_some_and(|q| q < p));
        if before || after {
            for i in r.lines[l].clone() {
                ambiguous[i] = true;
            }
        }
    }
    Some(LineOrder { perm: order.iter().flat_map(|&l| r.lines[l].clone()).collect(), moved, ambiguous })
}

/// Place reading `r` on backbone `b` (see the module docs); `geo`: the
/// reading's line boxes, when known. `None` if even the in-order alignment
/// is too large.
pub fn place(al: &mut Aligner, b: &Seq, r: &Reading, reorder: bool, hyphens: bool, geo: Option<&[LineBox]>) -> Option<Placed> {
    let rt = r.texts();
    let ident: Vec<usize> = (0..r.len()).collect();
    let ops = align_ops(al, &b.texts, &rt)?;
    let mut in_order = convert(&ops, b, &rt, &ident, r, hyphens);
    if !reorder || r.lines.len() < 2 || b.is_empty() {
        return Some(in_order);
    }
    let Some(lo) = line_order(al, b, r, geo) else { return Some(in_order) };
    if lo.ambiguous.iter().any(|a| *a) {
        in_order.ambiguous.clone_from(&lo.ambiguous);
    }
    if !lo.moved {
        return Some(in_order);
    }
    let pt: Vec<&str> = lo.perm.iter().map(|&i| rt[i]).collect();
    let Some(ops) = align_ops(al, &b.texts, &pt) else { return Some(in_order) };
    let mut re = convert(&ops, b, &pt, &lo.perm, r, hyphens);
    re.ambiguous.clone_from(&in_order.ambiguous);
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
    /// The backbone word (or the gap's own backbone word).
    seq_text: Option<String>,
    /// A presence conflict carried from pass 1.
    carried: bool,
}

fn val_of(rd: &Reading, i: usize) -> Val {
    let t = &rd.toks[i];
    if t.unreadable { Val::Unreadable } else { Val::Text(t.text.clone()) }
}

fn tok_vote(rd: &Reading, p: &Placed, i: usize) -> Vote {
    Vote { ambiguous: p.amb(i), ..Vote::plain(val_of(rd, i), rd.toks[i].hw) }
}

/// A join's vote: its text at the first word, "nothing" at the others.
fn join_vote(rd: &Reading, p: &Placed, words: &[usize], text: &str, lead: bool) -> Vote {
    let val = if !lead {
        Val::Nothing
    } else if words.iter().any(|&i| rd.toks[i].unreadable) {
        Val::Unreadable
    } else {
        Val::Text(text.to_owned())
    };
    Vote {
        val,
        hw: lead && words.iter().any(|&i| rd.toks[i].hw),
        omitted: false,
        join: true,
        ambiguous: words.iter().any(|&i| p.amb(i)),
    }
}

fn nothing() -> Vote {
    Vote::plain(Val::Nothing, false)
}

fn columns(al: &mut Aligner, b: &Seq, readings: &[Option<&Reading>; N], placed: &[Option<Placed>; N]) -> Vec<Col> {
    let alive = |r: usize| readings[r].is_some() && placed[r].is_some();
    let empty_votes = || -> [Option<Vote>; N] { std::array::from_fn(|r| alive(r).then(nothing)) };
    let mut cols = Vec::with_capacity(b.len() + 8);
    for g in 0..=b.len() {
        gap_columns(al, g, readings, placed, &mut cols, &empty_votes);
        if g == b.len() {
            break;
        }
        let votes: [Option<Vote>; N] = std::array::from_fn(|r| {
            let (Some(rd), Some(p)) = (readings[r], placed[r].as_ref()) else { return None };
            Some(match p.at[g] {
                Slot::Gap => nothing(),
                Slot::Tok(i) => tok_vote(rd, p, i),
                Slot::Join(j) => join_vote(rd, p, &p.joins[j].words, &p.joins[j].text, true),
                Slot::Cont(j) => join_vote(rd, p, &p.joins[j].words, &p.joins[j].text, false),
            })
        });
        cols.push(Col {
            votes,
            starts_line: b.starts_line(g),
            bline: Some(b.line[g]),
            seq_text: Some(b.texts[g].clone()),
            carried: false,
        });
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
    let (Some(grd), Some(gp)) = (readings[gr], placed[gr].as_ref()) else { return };
    let base = cols.len();
    for &i in seqs[gr] {
        let mut votes = empty_votes();
        votes[gr] = Some(tok_vote(grd, gp, i));
        cols.push(Col {
            votes,
            starts_line: grd.starts_line(i),
            bline: None,
            seq_text: Some(grd.toks[i].text.clone()),
            carried: false,
        });
    }
    let gtexts: Vec<&str> = seqs[gr].iter().map(|&i| grd.toks[i].text.as_str()).collect();
    let mut extra: Vec<(usize, usize, Col)> = Vec::new();
    for r in (0..N).filter(|&r| r != gr && !seqs[r].is_empty()) {
        let (Some(rd), Some(p)) = (readings[r], placed[r].as_ref()) else { continue };
        let rtexts: Vec<&str> = seqs[r].iter().map(|&i| rd.toks[i].text.as_str()).collect();
        // A run that cannot be aligned gets columns of its own.
        let ops = align_ops(al, &gtexts, &rtexts).unwrap_or_else(|| (0..rtexts.len()).map(|h| Op::InsH { h }).collect());
        let mut next = 0;
        for op in ops {
            match op {
                Op::Same { v, h } | Op::Sub { v, h } => {
                    cols[base + v].votes[r] = Some(tok_vote(rd, p, seqs[r][h]));
                    next = v + 1;
                }
                Op::Merge { v, h } => {
                    let words = [seqs[r][h]];
                    for k in v.clone() {
                        cols[base + k].votes[r] = Some(join_vote(rd, p, &words, rtexts[h], k == v.start));
                    }
                    next = v.end;
                }
                Op::Split { v, h } => {
                    let words: Vec<usize> = h.clone().map(|x| seqs[r][x]).collect();
                    let text = h.clone().map(|x| rtexts[x]).collect::<Vec<_>>().join(" ");
                    cols[base + v].votes[r] = Some(join_vote(rd, p, &words, &text, true));
                    next = v + 1;
                }
                Op::DelV { v } => next = v + 1,
                Op::InsH { h } => {
                    let mut votes = empty_votes();
                    votes[r] = Some(tok_vote(rd, p, seqs[r][h]));
                    extra.push((
                        next,
                        r,
                        Col { votes, starts_line: rd.starts_line(seqs[r][h]), bline: None, seq_text: None, carried: false },
                    ));
                }
            }
        }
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

/// Whether reader `r` votes a plain "nothing" (not a join's continuation).
fn absent(c: &Col, r: usize) -> bool {
    matches!(&c.votes[r], Some(v) if v.val == Val::Nothing && !v.join)
}

/// Presence families other than `r` with a word in the column.
fn present_families(c: &Col, r: usize) -> usize {
    let mut mask = 0_u8;
    for (o, v) in c.votes.iter().enumerate() {
        if o != r && v.as_ref().is_some_and(|v| v.val != Val::Nothing) {
            mask |= 1 << PRESENCE_FAMILY_OF[o];
        }
    }
    mask.count_ones() as usize
}

/// Set aside each reader's evident omissions (see the module docs); returns
/// the backbone words set aside per reader.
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
    for (r, total) in out.iter_mut().enumerate() {
        let mut i = 0;
        while i < cols.len() {
            if !(cols[i].bline.is_some() && absent(&cols[i], r)) {
                i += 1;
                continue;
            }
            let mut j = i;
            while j < cols.len() && absent(&cols[j], r) {
                j += 1;
            }
            // Whole backbone lines inside the run whose every word other
            // readers of two or more presence families have.
            let mut per_line: Vec<(usize, usize, bool)> = Vec::new();
            for c in &cols[i..j] {
                let Some(l) = c.bline else { continue };
                let corroborated = present_families(c, r) >= 2;
                match per_line.last_mut() {
                    Some((line, n, ok)) if *line == l => {
                        *n += 1;
                        *ok &= corroborated;
                    }
                    _ => per_line.push((l, 1, corroborated)),
                }
            }
            let lines: Vec<usize> = per_line.iter().filter(|&&(l, n, ok)| ok && n == line_len[l]).map(|&(l, _, _)| l).collect();
            let words: usize = lines.iter().map(|&l| line_len[l]).sum();
            if lines.len() >= OMIT_LINES && words >= OMIT_RUN {
                for c in &mut cols[i..j] {
                    if c.bline.is_some_and(|l| lines.contains(&l))
                        && let Some(v) = c.votes[r].as_mut()
                    {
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
    raw: f64,
    count: usize,
    families: u8,
    first: usize,
}

fn family_count(mask: u8) -> usize {
    mask.count_ones() as usize
}

/// The column's kind: digits if any candidate is, else word if any is, else
/// punctuation (a column of no text: word).
fn column_kind<'a>(texts: impl Iterator<Item = &'a str>) -> Kind {
    let mut kinds = [false; 3];
    for t in texts {
        kinds[Kind::of(t).index()] = true;
    }
    Kind::ALL.into_iter().find(|k| kinds[k.index()]).unwrap_or(Kind::Word)
}

/// The weighted plurality per family of `key(vote)` among `voters`: `(for,
/// against)` the families whose plurality is `win(key)`; a tie is no vote.
fn family_votes<'a, K: PartialEq + Copy>(
    voters: &[(usize, &'a Vote, f64)],
    family: &[usize; N],
    key: impl Fn(&'a Vote) -> K,
    win: K,
) -> (usize, usize) {
    let (mut fam_for, mut fam_against) = (0, 0);
    for f in 0..FAMILIES.len() {
        let mut fv: Vec<(K, f64)> = Vec::new();
        for &(_, v, w) in voters.iter().filter(|(r, _, _)| family[*r] == f) {
            let k = key(v);
            match fv.iter_mut().find(|(x, _)| *x == k) {
                Some(e) => e.1 += w,
                None => fv.push((k, w)),
            }
        }
        fv.sort_by(|a, b| b.1.total_cmp(&a.1));
        match fv.as_slice() {
            [] => {}
            [(_, a), (_, b), ..] if a.total_cmp(b).is_eq() => {}
            [(k, _), ..] => {
                if *k == win {
                    fam_for += 1;
                } else {
                    fam_against += 1;
                }
            }
        }
    }
    (fam_for, fam_against)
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
    let mut token = Token {
        votes: col.votes.clone(),
        starts_line: col.starts_line,
        winner: Val::Nothing,
        class: Class::Single,
        kind: Kind::Word,
        share: 0.0,
        top,
        presence_conflict: false,
    };
    let vision_nothing = col.votes[VISION].as_ref().is_some_and(|v| !v.omitted && v.val == Val::Nothing);
    // Voters: omissions aside, and PaddleOCR-VL's "nothing" where Vision has
    // nothing too (it follows from Vision's layout).
    let voters0: Vec<(usize, &Vote)> = (0..N)
        .filter_map(|r| col.votes[r].as_ref().filter(|v| !v.omitted).map(|v| (r, v)))
        .filter(|(r, v)| !(*r == PADDLE && vision_nothing && v.val == Val::Nothing && !v.join))
        .collect();
    let kind = column_kind(voters0.iter().filter_map(|(_, v)| v.val.text()));
    token.kind = kind;
    let voters: Vec<(usize, &Vote, f64)> = voters0.iter().map(|&(r, v)| (r, v, w.of(r, kind))).collect();
    // No family carries the share alone.
    let mut fam_total = [0.0_f64; 5];
    for &(r, _, wt) in &voters {
        fam_total[FAMILY_OF[r]] += wt;
    }
    let sum: f64 = fam_total.iter().sum();
    let scale: [f64; 5] = std::array::from_fn(|f| {
        let others = sum - fam_total[f];
        if fam_total[f] > others && fam_total[f] > 0.0 { others / fam_total[f] } else { 1.0 }
    });
    let mut tally: Vec<Tally> = Vec::new();
    for &(r, v, wt) in &voters {
        let capped = wt * scale[FAMILY_OF[r]];
        match tally.iter_mut().find(|t| t.val == v.val) {
            Some(t) => {
                t.score += capped;
                t.raw += wt;
                t.count += 1;
                t.families |= 1 << FAMILY_OF[r];
            }
            None => {
                tally.push(Tally { val: v.val.clone(), score: capped, raw: wt, count: 1, families: 1 << FAMILY_OF[r], first: r });
            }
        }
    }
    let total: f64 = tally.iter().map(|t| t.score).sum();
    let Some(best) = tally.iter().reduce(|a, b| {
        let order = b
            .score
            .total_cmp(&a.score)
            .then_with(|| (family_count(b.families), b.count).cmp(&(family_count(a.families), a.count)))
            .then_with(|| b.raw.total_cmp(&a.raw))
            .then_with(|| a.first.cmp(&b.first));
        if order.is_gt() { b } else { a }
    }) else {
        return token;
    };
    token.winner = best.val.clone();
    token.share = if total > 0.0 { best.score / total } else { 0.0 };
    // An ambiguous vote is placed by its own value, not by evidence: it is no
    // support, and its column cannot settle.
    let firm: Vec<(usize, &Vote, f64)> = voters.iter().copied().filter(|(_, v, _)| !v.ambiguous).collect();
    let any_ambiguous = firm.len() < voters.len();
    let (fam_for, fam_against) = family_votes(&firm, &FAMILY_OF, |v| &v.val, &best.val);
    let (pres_for, pres_against) = family_votes(&firm, &PRESENCE_FAMILY_OF, |v| v.val != Val::Nothing, true);
    let unreadable = voters.iter().filter(|(_, v, _)| v.val == Val::Unreadable).count();
    let with_word = voters.iter().filter(|(_, v, _)| v.val != Val::Nothing).count();
    let plain_nothing = voters.iter().any(|(_, v, _)| v.val == Val::Nothing && !v.join);
    let ambiguous_dissent = voters.iter().any(|(_, v, _)| v.ambiguous && v.val != best.val);
    token.presence_conflict =
        plain_nothing && with_word > 0 && (pres_against >= 2 || (best.val == Val::Nothing && with_word >= 2));
    let clean = !ambiguous_dissent && !col.carried;
    let mut class = match &best.val {
        Val::Nothing => {
            if with_word <= 1 {
                Class::Single
            } else {
                Class::Disputed
            }
        }
        Val::Unreadable => Class::Disputed,
        Val::Text(win) => {
            let count = tally.iter().any(|t| {
                t.val.text().is_some_and(|x| differ_in_count(win, x)) && (kind != Kind::Word || family_count(t.families) >= 2)
            });
            if count {
                Class::Count
            } else if clean
                && !any_ambiguous
                && fam_for >= 2
                && fam_against == 0
                && pres_for >= 2
                && pres_against == 0
                && token.share >= SETTLED_SHARE
                && unreadable == 0
            {
                Class::Settled
            } else if clean
                && fam_for >= 2
                && fam_against <= 1
                && pres_for >= 2
                && pres_against <= 1
                && token.share > 0.5
                && unreadable <= 1
            {
                Class::Probable
            } else {
                Class::Disputed
            }
        }
    };
    // Token boundaries only: every vote a join or the backbone word itself.
    if matches!(class, Class::Disputed | Class::Single)
        && unreadable == 0
        && voters.iter().any(|(_, v, _)| v.join)
        && voters.iter().all(|(_, v, _)| v.join || col.seq_text.as_deref().is_some_and(|s| v.val.text() == Some(s)))
    {
        class = Class::Boundary;
    }
    token.class = class;
    token
}

// ---------------------------------------------------------------- a page

/// The usable reader whose reading has the highest mean pairwise agreement
/// with the others: hosted readers first.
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
        let others: Vec<f64> = usable
            .iter()
            .filter(|&&o| o != a)
            .map(|&o| {
                let tb = texts[o].as_deref().unwrap_or(&[]);
                2.0 * bag_matched(ta, tb) as f64 / (ta.len() + tb.len()).max(1) as f64
            })
            .collect();
        if others.is_empty() { 0.0 } else { others.iter().sum::<f64>() / others.len() as f64 }
    };
    pool.into_iter().map(|r| (r, rate(r))).reduce(|a, b| if b.1.total_cmp(&a.1).is_gt() { b } else { a }).map(|(r, _)| r)
}

fn identity(r: &Reading) -> Placed {
    let mut p = Placed::new(r.len());
    p.at = (0..r.len()).map(Slot::Tok).collect();
    p.matched = r.toks.iter().filter(|t| lettered(&t.text)).count();
    p
}

/// The consensus of one page. `readings[r]` is `None` for a reader with no
/// usable reading.
pub fn page(readings: &[Option<&Reading>; N], opts: &Options, al: &mut Aligner) -> PageConsensus {
    page_geo(readings, &[None; N], opts, al)
}

/// [`page`] with each reader's line boxes where known (Apple Vision's).
pub fn page_geo(
    readings: &[Option<&Reading>; N],
    geo: &[Option<&[LineBox]>; N],
    opts: &Options,
    al: &mut Aligner,
) -> PageConsensus {
    let given = readings;
    let readings: [Option<&Reading>; N] = std::array::from_fn(|r| given[r].filter(|x| !x.is_empty()));
    let mut out = PageConsensus {
        usable: std::array::from_fn(|r| readings[r].is_some()),
        empty: std::array::from_fn(|r| given[r].is_some_and(Reading::is_empty)),
        ..Default::default()
    };
    let Some(bb) = choose_backbone(&readings) else {
        return out;
    };
    out.backbone = Some(bb);
    let Some(bread) = readings[bb] else { return out };
    let mut seq = Seq::of_reading(bread);
    let mut carry: Vec<bool> = vec![false; seq.len()];
    let mut placed: [Option<Placed>; N] = std::array::from_fn(|_| None);
    let passes = opts.passes.max(1);
    for pass in 1..=passes {
        let mut now: [Option<Placed>; N] = std::array::from_fn(|_| None);
        for r in 0..N {
            let Some(rd) = readings[r] else { continue };
            now[r] =
                if pass == 1 && r == bb { Some(identity(rd)) } else { place(al, &seq, rd, opts.reorder, opts.hyphens, geo[r]) };
        }
        if pass > 1 && (0..N).any(|r| placed[r].is_some() && now[r].is_none()) {
            // Pass 2 lost a reader that pass 1 placed: pass 1 stands.
            break;
        }
        placed = now;
        let mut cols = columns(al, &seq, &readings, &placed);
        let mut k = 0;
        for c in &mut cols {
            if c.bline.is_some() {
                c.carried = carry.get(k).copied().unwrap_or(false);
                k += 1;
            }
        }
        let omitted = if opts.omissions { mark_omissions(&mut cols) } else { [0; N] };
        let tokens: Vec<Token> = cols.iter().map(|c| decide(c, &opts.weights)).collect();
        out.tokens = tokens;
        out.omitted = omitted;
        out.reordered = std::array::from_fn(|r| placed[r].as_ref().is_some_and(|p| p.reordered));
        out.ambiguous = std::array::from_fn(|r| placed[r].as_ref().map_or(0, |p| p.ambiguous.iter().filter(|a| **a).count()));
        out.too_large = std::array::from_fn(|r| readings[r].is_some() && placed[r].is_none());
        if pass == passes {
            break;
        }
        // The next backbone: this pass's in-text tokens, lines carried, and
        // each word's presence conflict with it.
        let kept: Vec<(usize, &Token)> = out.tokens.iter().enumerate().filter(|(_, t)| t.in_text()).collect();
        if kept.is_empty() {
            break;
        }
        let mut pending = false;
        let mut words = Vec::with_capacity(kept.len());
        let mut next_carry = Vec::with_capacity(kept.len());
        let mut ki = 0;
        for (i, t) in out.tokens.iter().enumerate() {
            pending |= t.starts_line;
            if ki < kept.len() && kept[ki].0 == i {
                words.push((winner_text(&t.winner).to_owned(), pending));
                next_carry.push(t.presence_conflict || cols[i].carried);
                pending = false;
                ki += 1;
            }
        }
        seq = Seq::from_words(words.into_iter());
        carry = next_carry;
    }
    let usable_n = out.usable.iter().filter(|u| **u).count();
    let placed_n = (0..N).filter(|&r| placed[r].is_some()).count();
    if usable_n >= 2 && placed_n < 2 {
        out.unaligned = true;
        out.tokens.clear();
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
                let fams = others.iter().fold(0_u8, |m, (o, _)| m | (1 << FAMILY_OF[*o]));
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
mod tests;
