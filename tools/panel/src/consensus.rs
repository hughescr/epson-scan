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
//! lines re-ordered. The placement that matches more backbone words holding a
//! letter wins; with as many, the one that matches more words of any kind (a
//! tie keeps its own order). Re-ordering moves a line only on evidence:
//!
//! - an *exact line*: a reading line of at least [`EXACT_MIN_TOKENS`] tokens
//!   (no `[?]`, not rebuilt from rows) equal, token for token, to a backbone
//!   line, where that token sequence occurs exactly once in the reading and
//!   exactly once in the backbone, goes there. Repeated lines (on either
//!   side, whatever the counts) are never paired by content. The pairing is
//!   a hard constraint of the final alignment: the line's tokens are paired
//!   with that backbone line's, and only the stretches between such lines
//!   are aligned freely;
//! - a line holding an *anchor word* (letters, two or more characters, that
//!   occurs exactly once in the reading and exactly once in the backbone) goes
//!   where that word is in the backbone;
//! - with line geometry (Apple Vision's boxes), a line without either goes
//!   next to a keyed line of the same row (vertical overlap of at least half
//!   the smaller height): after its left neighbour, else before its right
//!   one;
//! - any other line stays after the line before it in the reader's order.
//!
//! In pass 2 the backbone is the pass-1 consensus, which holds the readers'
//! own words: a backbone word whose only support was reader R's own vote is
//! never R's anchor word, nor part of R's exact line (placement provenance).
//!
//! A line without such evidence whose words, found in the backbone
//! ([`Aligner::anchor`]), sit out of the reader's own order relative to its
//! neighbours, or (re-ordered) outside the stretch of the backbone between
//! the keyed line before it and the next keyed line, is *ambiguous* (repeated
//! labels, repeated values): its votes are flagged. A line rebuilt from
//! geometric rows ([`crate::rows`]) without an anchor word or geometry key
//! of its own is ambiguous too: its order and the composition of its row
//! came from other readers. An ambiguous vote is placed by its own content,
//! so it is no support: it is left out of the weights, the share, the winner
//! (unless every vote is ambiguous), the families and presence; a column with
//! one is never `settled`, and where it differs from the winner the column is
//! `disputed` at best. Scoring and crop location place readings the same way.
//!
//! # What the reference claims: content, and order apart
//!
//! A vote from a line placed away from its reader's own order (moved past a
//! line before it), or from a rebuilt row (its order is other readers'),
//! supports the *content* (this text is on the page, in this line) and says
//! nothing about the line's *order*: its column is flagged `order_uncertain`
//! unless two or more character families read the winner in their own order
//! of lines, neither moved nor rebuilt. The reference's lines follow the
//! backbone's order. So a settled token claims its text and its line's words;
//! with `order_uncertain`, not where its line falls among the others. Two
//! rows of three or more tokens that readers give in opposite orders are both
//! settled as content, each flagged; shorter rows, repeated rows and rows
//! whose words match the backbone's rows only in part are placed by their
//! values and stay ambiguous.
//!
//! Each token records whether its winning support includes a vote from an
//! exact line (`exact_support`) or from a rebuilt row (`rebuilt_support`):
//! the review page audits a sample of each.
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
//! own, never made-up pairings). Extra words inside a backbone line never
//! start a line of the reference.
//!
//! # Rules
//!
//! Every rule that keeps a token from settling can be switched off
//! ([`Rules`]) to measure its effect (`panel consensus --explain`); the
//! reference is always built with all of them on. Each token not settled
//! records why ([`why`]).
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
//!   times a character repeats ([`counts_differ`]), for a digit or
//!   punctuation token, or for a word when that other text has readers of two
//!   or more families. Agreement is no evidence about a count.
//! - **boundary**: what would be `disputed`, where every vote is either a
//!   join (merge, split, line-end hyphen) or the backbone word itself: the
//!   readers agree on the characters and differ in token boundaries.
//! - **disputed**: any other column with a text or `[?]` winner, and any
//!   column where "nothing" wins against words of two or more readers.
//! - **single**: "nothing" wins against one reader's word (a possible
//!   hallucination, or the only reader who saw it). Not in the reference text.
//! - **filler**: every text read in the column is a fill run ([`is_filler`]:
//!   three or more dots, leaders, underscores, dashes, `=`, `~` or
//!   box-drawing characters, the same or mixed: form blanks, leader dots,
//!   rules, an ellipsis) and the winner is a text or "nothing". In the text
//!   when a text wins; never truth, never reviewed or audited (so never a
//!   count difference), and left out of the reliability that sets the
//!   weights. Bullets (`•` `●` `∙`, which mask digits), star masks, `#`,
//!   `x`/`X` and anything with a digit or letter are not fill runs. A fill
//!   run glued to a word is a token of its own ([`crate::reading`]), so
//!   `Contents.........1` is the tokens `Contents`, the filler `.........`
//!   and `1`, each a column of its own, and no reader's dot count is ever a
//!   count difference: two texts that differ only in a fill run's length do
//!   not [count as differing](counts_differ).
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
pub const ALGO_VERSION: &str = "panel-consensus/7";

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
#[expect(clippy::struct_excessive_bools, reason = "independent facts about one vote, each read on its own")]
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
    /// From a line the re-ordering put in another order, relative to a line
    /// of other text, than the reader's own (see the module docs).
    pub moved: bool,
    /// From a line paired with a backbone line by its exact content.
    pub exact: bool,
    /// From a line rebuilt from geometric rows ([`crate::rows`]).
    pub rebuilt: bool,
}

impl Vote {
    fn plain(val: Val, hw: bool) -> Self {
        Self { val, hw, omitted: false, join: false, ambiguous: false, moved: false, exact: false, rebuilt: false }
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
    /// A fill run (form blank, leader dots, a rule; [`is_filler`]): kept in
    /// the text when a text wins, never truth, never reviewed.
    Filler,
}

impl Class {
    pub const ALL: [Self; 7] =
        [Self::Settled, Self::Probable, Self::Count, Self::Disputed, Self::Boundary, Self::Single, Self::Filler];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Settled => "settled",
            Self::Probable => "probable",
            Self::Count => "count",
            Self::Disputed => "disputed",
            Self::Boundary => "boundary",
            Self::Single => "single",
            Self::Filler => "filler",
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

/// The method's rules that a measurement can switch off one at a time
/// (`panel consensus --explain`); every one is on in the method. Switched
/// off, a rule falls back to what the method did before it (or to nothing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(clippy::struct_excessive_bools, reason = "independent switches, each measured on its own")]
pub struct Rules {
    /// Votes from ambiguous lines are no support, and a column with one
    /// cannot settle. Off: they count like any vote.
    pub ambiguous: bool,
    /// A family's weight in a column is capped at the others' total.
    pub family_cap: bool,
    /// Vision and PaddleOCR-VL are one presence family, and PaddleOCR-VL's
    /// "nothing" where Vision has nothing is no vote. Off: PaddleOCR-VL's
    /// "nothing" counts in Vision's family, its words in its own.
    pub shared_presence: bool,
    /// An omission is whole corroborated lines ([`OMIT_LINES`],
    /// [`OMIT_RUN`]). Off: any run of "nothing" that covers a whole line of
    /// two or more words, or [`OMIT_RUN`] words, is set aside.
    pub line_omissions: bool,
    /// A merge, split or line-end hyphen keeps the reader's own text. Off: it
    /// votes the backbone's words.
    pub join_text: bool,
    /// A column is digits when any candidate is. Off: the kind of its most
    /// common text.
    pub any_digits: bool,
    /// "Nothing" winning against two or more readers' words is disputed.
    /// Off: only when readers of two or more families with at least 0.4 of
    /// the weight have a word (otherwise not reviewed).
    pub nothing_review: bool,
    /// A pass-1 presence conflict stays attached in pass 2.
    pub carry: bool,
    /// A reading line of [`EXACT_MIN_TOKENS`] or more tokens equal to a
    /// backbone line, both unique, is pinned there (content, not order).
    pub exact_lines: bool,
    /// Vision's and PaddleOCR-VL's readings are rebuilt into geometric rows
    /// where other readers confirm a junction ([`crate::rows`]); used by
    /// [`crate::reference`], not here.
    pub rows: bool,
}

impl Default for Rules {
    fn default() -> Self {
        Self {
            ambiguous: true,
            family_cap: true,
            shared_presence: true,
            line_omissions: true,
            join_text: true,
            any_digits: true,
            nothing_review: true,
            carry: true,
            exact_lines: true,
            rows: true,
        }
    }
}

impl Rules {
    /// Each rule's key and what it is, in [`Rules::get`] order.
    pub const NAMES: [(&'static str, &'static str); 10] = [
        ("a", "ambiguous lines: no support, block settled"),
        ("b", "family weight cap"),
        ("c", "Vision + Paddle one presence family"),
        ("d", "omissions only of whole corroborated lines"),
        ("e", "joins keep their own text"),
        ("f", "kind digits if any candidate is"),
        ("g", "'nothing' against >= 2 readers is reviewed"),
        ("h", "pass-1 presence conflict carried"),
        ("x", "unique exact lines (>= 3 tokens) pinned as content"),
        ("r", "Vision/Paddle geometric rows"),
    ];

    pub fn get(&self, i: usize) -> bool {
        match i {
            0 => self.ambiguous,
            1 => self.family_cap,
            2 => self.shared_presence,
            3 => self.line_omissions,
            4 => self.join_text,
            5 => self.any_digits,
            6 => self.nothing_review,
            7 => self.carry,
            8 => self.exact_lines,
            _ => self.rows,
        }
    }

    #[must_use]
    pub fn with(mut self, i: usize, on: bool) -> Self {
        let f = match i {
            0 => &mut self.ambiguous,
            1 => &mut self.family_cap,
            2 => &mut self.shared_presence,
            3 => &mut self.line_omissions,
            4 => &mut self.join_text,
            5 => &mut self.any_digits,
            6 => &mut self.nothing_review,
            7 => &mut self.carry,
            8 => &mut self.exact_lines,
            _ => &mut self.rows,
        };
        *f = on;
        self
    }
}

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
    pub rules: Rules,
}

impl Default for Options {
    fn default() -> Self {
        Self { reorder: true, omissions: true, hyphens: true, passes: 2, weights: Weights::default(), rules: Rules::default() }
    }
}

impl Options {
    /// How readings are placed under these options.
    pub fn placing(&self) -> Placing {
        Placing { reorder: self.reorder, hyphens: self.hyphens, exact_lines: self.rules.exact_lines, own: None }
    }
}

/// How one reading is placed on a backbone ([`place`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placing {
    /// Try the reading with its lines re-ordered.
    pub reorder: bool,
    /// Treat a word hyphenated at a line end as a join.
    pub hyphens: bool,
    /// Exact lines are evidence ([`Rules::exact_lines`]).
    pub exact_lines: bool,
    /// The reader placed: a backbone word supported by this reader alone
    /// ([`Seq::support`]) is not its evidence.
    pub own: Option<usize>,
}

impl Default for Placing {
    fn default() -> Self {
        Self { reorder: true, hyphens: true, exact_lines: true, own: None }
    }
}

/// The fewest tokens of a line placed by its exact content.
pub const EXACT_MIN_TOKENS: usize = 3;

/// Whether token `t` is a fill run and nothing else (scand's one definition,
/// [`scand::correct::fill::is_fill`]): three or more dots, leaders,
/// underscores, dashes, `=`, `~` or box-drawing characters, the same or
/// mixed, single spaces allowed between them. Star masks (`***-**-1234`),
/// `#`, `x`/`X` and anything with a digit or letter are not. A fill run
/// glued to a word is a token of its own ([`crate::reading::split_fill`]).
pub fn is_filler(t: &str) -> bool {
    scand::correct::fill::is_fill(t)
}

/// The panel's count relation: `a` and `b` [differ in count](differ_in_count)
/// and are not [equal modulo fill](equal_modulo_fill), so a fill run's
/// length is never a count difference.
pub fn counts_differ(a: &str, b: &str) -> bool {
    differ_in_count(a, b) && !equal_modulo_fill(a, b)
}

/// Whether `a` and `b` are equal modulo fill: after trimming, they are the
/// same characters except where one of them has a fill run
/// ([`scand::correct::fill::runs`]), which stands for any fill characters
/// and spaces (none included) at that place in the other: `Contents.....1`
/// and `Contents..1`, `wait...` and `wait`, `a...b` and `ab`, `Name:______`
/// and `Name: ___`. Texts with no fill run are equal modulo fill only when
/// equal. Looser than the correction's rule
/// ([`scand::correct::fill::differ_only_in_fill`]); the panel uses it only
/// to keep a fill run's length out of its count class. Allocates only when a
/// text holds a fill character.
pub fn equal_modulo_fill(a: &str, b: &str) -> bool {
    use scand::correct::fill::is_fill_char;
    let (a, b) = (a.trim(), b.trim());
    if a == b {
        return true;
    }
    if !a.chars().any(is_fill_char) && !b.chars().any(is_fill_char) {
        return false;
    }
    let (left, right) = (fill_skeleton(a), fill_skeleton(b));
    if !left.iter().chain(&right).any(Option::is_none) {
        return false;
    }
    // A fill run (`None`) on either side takes every fill character, space
    // and fill run at that place on both.
    let absorbs = |item: &Option<char>| item.is_none_or(|c| is_fill_char(c) || c.is_whitespace());
    let (mut at_left, mut at_right) = (0, 0);
    loop {
        if left.get(at_left) == Some(&None) || right.get(at_right) == Some(&None) {
            while left.get(at_left).is_some_and(absorbs) {
                at_left += 1;
            }
            while right.get(at_right).is_some_and(absorbs) {
                at_right += 1;
            }
            continue;
        }
        match (left.get(at_left), right.get(at_right)) {
            (None, None) => return true,
            (Some(l), Some(r)) if l == r => {
                at_left += 1;
                at_right += 1;
            }
            _ => return false,
        }
    }
}

/// `text`'s characters with each fill run as one `None`.
fn fill_skeleton(text: &str) -> Vec<Option<char>> {
    let runs = scand::correct::fill::runs(text);
    let mut out = Vec::with_capacity(text.len());
    let mut next = runs.iter().peekable();
    for (at, c) in text.char_indices() {
        while next.next_if(|r| r.end <= at).is_some() {}
        match next.peek() {
            Some(r) if r.start == at => out.push(None),
            Some(r) if r.start < at => {}
            _ => out.push(Some(c)),
        }
    }
    out
}

/// Why a token is not `settled` ([`Token::why`]), one bit each.
pub mod why {
    /// A count-only variant (class `count`).
    pub const COUNT: u16 = 1;
    /// Fewer than two character families for the winner.
    pub const FAMILIES: u16 = 1 << 1;
    /// A character family against the winner.
    pub const AGAINST: u16 = 1 << 2;
    /// Fewer than two presence families with a word.
    pub const PRESENCE: u16 = 1 << 3;
    /// A presence family votes "nothing".
    pub const ABSENT: u16 = 1 << 4;
    /// The winner's capped share is below [`super::SETTLED_SHARE`].
    pub const SHARE: u16 = 1 << 5;
    /// A `[?]` vote.
    pub const UNREADABLE: u16 = 1 << 6;
    /// An ambiguous vote.
    pub const AMBIGUOUS: u16 = 1 << 7;
    /// A presence conflict carried from pass 1.
    pub const CARRIED: u16 = 1 << 8;
    /// "Nothing" or `[?]` won.
    pub const NOTHING: u16 = 1 << 9;

    /// Every reason with its label, in bit order.
    pub const ALL: [(u16, &str); 10] = [
        (COUNT, "count variant"),
        (FAMILIES, "< 2 char families for"),
        (AGAINST, "char family against"),
        (PRESENCE, "< 2 presence families"),
        (ABSENT, "presence family 'nothing'"),
        (SHARE, "share < 2/3"),
        (UNREADABLE, "[?] vote"),
        (AMBIGUOUS, "ambiguous vote"),
        (CARRIED, "carried pass-1 conflict"),
        (NOTHING, "'nothing'/[?] won"),
    ];
}

/// A line's box on the page: x, y, width, height (pixels).
pub type LineBox = [f64; 4];

/// One column of the result.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::struct_excessive_bools, reason = "independent flags of one column, written to the token line one by one")]
pub struct Token {
    /// Per reader; `None`: no usable (or alignable) reading.
    pub votes: [Option<Vote>; N],
    /// The first token of a line of the reference order.
    pub starts_line: bool,
    pub winner: Val,
    pub class: Class,
    /// The column's kind: digits if any candidate is (it chooses the weights
    /// and the count rule).
    pub kind: Kind,
    /// The kind of the winner's text (for a "nothing" or `[?]` winner, of the
    /// best-supported text): the review buckets go by it.
    pub win_kind: Kind,
    /// The winner's share of the capped weighted votes.
    pub share: f64,
    /// How many readers (omissions included) share the most common value.
    pub top: usize,
    /// Words against "nothing" (see the module docs).
    pub presence_conflict: bool,
    /// A voter's line is in another order than the reference's, relative to a
    /// line of other text: the content is voted on, its order is not known.
    pub order_uncertain: bool,
    /// Why the token is not settled ([`why`] bits; 0 for a settled token).
    pub why: u16,
    /// Readers whose votes counted (bit per reader): not set aside, not
    /// PaddleOCR-VL's shadow of Vision's "nothing", not ambiguous.
    pub effective: u16,
    /// Of those, the readers that voted the winner.
    pub support: u16,
    /// The winner's support includes a vote from an exact line.
    pub exact_support: bool,
    /// The winner's support includes a vote from a rebuilt row.
    pub rebuilt_support: bool,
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
    /// Per word, the readers whose votes made it (bit per reader; pass 2's
    /// backbone is the pass-1 consensus); empty: one reader's own reading.
    pub support: Vec<u16>,
}

impl Seq {
    pub fn of_reading(r: &Reading) -> Self {
        Self { texts: r.toks.iter().map(|t| t.text.clone()).collect(), line: r.line_of(), support: Vec::new() }
    }

    /// Whether the backbone words `range` may place reader `own`'s line:
    /// each was made by at least one reader other than `own`.
    fn evidence_for(&self, range: Range<usize>, own: Option<usize>) -> bool {
        let Some(r) = own.filter(|_| !self.support.is_empty()) else { return true };
        range.into_iter().all(|v| self.support.get(v).is_some_and(|m| m & !(1_u16 << r) != 0))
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
    /// Backbone words of any kind that were matched (equal or joined).
    pub matched_all: usize,
    /// Per reading word: in an ambiguous line (empty: none is).
    pub ambiguous: Vec<bool>,
    /// Per reading word: in a line moved out of the reader's order (empty:
    /// none is).
    pub shifted: Vec<bool>,
    /// Per reading word: in a line pinned to a backbone line by its exact
    /// content (empty: none is).
    pub exact: Vec<bool>,
    /// The reading's words in the order placed (empty: its own order).
    pub order: Vec<usize>,
}

impl Placed {
    fn new(n: usize) -> Self {
        Self {
            at: vec![Slot::Gap; n],
            gaps: vec![Vec::new(); n + 1],
            joins: Vec::new(),
            reordered: false,
            matched: 0,
            matched_all: 0,
            ambiguous: Vec::new(),
            shifted: Vec::new(),
            exact: Vec::new(),
            order: Vec::new(),
        }
    }

    /// Whether reading word `i` is in a line moved out of the reader's order.
    pub fn moved(&self, i: usize) -> bool {
        self.shifted.get(i).copied().unwrap_or(false)
    }

    /// Whether reading word `i` is in a line pinned by its exact content.
    pub fn pinned(&self, i: usize) -> bool {
        self.exact.get(i).copied().unwrap_or(false)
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
                        p.matched_all += 2;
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
                        p.matched_all += 1;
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
                p.matched_all += 1;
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
                p.matched_all += v.len();
                p.join(vec![perm[*x]], v.clone(), h[*x].to_owned());
                next = v.end;
            }
            Op::Split { v, h: xs } => {
                p.matched += usize::from(lettered(&b.texts[*v]));
                p.matched_all += 1;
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
pub fn same_row(a: &LineBox, b: &LineBox) -> bool {
    let overlap = (a[1] + a[3]).min(b[1] + b[3]) - a[1].max(b[1]);
    overlap > 0.0 && overlap >= 0.5 * a[3].min(b[3]).max(1.0)
}

/// A reading's lines re-ordered on evidence (see the module docs).
struct LineOrder {
    /// The reading's words in the new order.
    perm: Vec<usize>,
    moved: bool,
    /// Per reading word: in an ambiguous line, for the placement in the
    /// reader's own order (letter anchors and geometry are the evidence) and
    /// for the re-ordered one (exact lines too).
    ambiguous_own: Vec<bool>,
    ambiguous_re: Vec<bool>,
    /// Per reading word: its line is out of the reader's order in `perm`.
    shifted: Vec<bool>,
    /// Per reading word: in an exact line.
    exact: Vec<bool>,
    /// The exact lines in `perm` order: (backbone start, start in `perm`,
    /// length); increasing in both.
    pins: Vec<(usize, usize, usize)>,
}

/// Each backbone line's word range.
pub fn line_ranges(b: &Seq) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    for v in 0..b.len() {
        if b.starts_line(v) {
            out.push(v..v + 1);
        } else if let Some(l) = out.last_mut() {
            l.end = v + 1;
        }
    }
    out
}

/// Per reading line, the first backbone word of the backbone line it is
/// pinned to by its exact content: a line of [`EXACT_MIN_TOKENS`] or more
/// tokens, no `[?]`, not rebuilt from rows, whose token sequence occurs
/// exactly once among the reading's lines and exactly once among the
/// backbone's, and whose backbone words may place this reader
/// ([`Seq::evidence_for`]).
fn exact_lines(b: &Seq, r: &Reading, own: Option<usize>) -> Vec<Option<usize>> {
    let mut in_b: HashMap<Vec<&str>, (usize, usize)> = HashMap::new();
    for l in line_ranges(b).into_iter().filter(|l| l.len() >= EXACT_MIN_TOKENS) {
        in_b.entry(b.texts[l.clone()].iter().map(String::as_str).collect()).or_insert((0, l.start)).0 += 1;
    }
    let key = |l: &Range<usize>| -> Vec<&str> { r.toks[l.clone()].iter().map(|t| t.text.as_str()).collect() };
    let mut in_r: HashMap<Vec<&str>, usize> = HashMap::new();
    for l in r.lines.iter().filter(|l| l.len() >= EXACT_MIN_TOKENS) {
        *in_r.entry(key(l)).or_default() += 1;
    }
    r.lines
        .iter()
        .map(|l| {
            if l.len() < EXACT_MIN_TOKENS || r.toks[l.clone()].iter().any(|t| t.unreadable || t.rebuilt) {
                return None;
            }
            let k = key(l);
            if in_r.get(&k) != Some(&1) {
                return None;
            }
            let &(n, start) = in_b.get(&k)?;
            (n == 1 && b.evidence_for(start..start + l.len(), own)).then_some(start)
        })
        .collect()
}

/// Per reading line, where its anchor word puts it: the backbone position of
/// the line's first word if the anchor (letters, two or more characters,
/// found exactly once in the reading and once in the backbone, the backbone
/// word may place this reader) is where it is in the backbone.
fn anchored_lines(b: &Seq, r: &Reading, own: Option<usize>) -> Vec<Option<usize>> {
    let mut in_b: HashMap<&str, (usize, usize)> = HashMap::new();
    for (i, t) in b.texts.iter().enumerate() {
        in_b.entry(t.as_str()).or_insert((0, i)).0 += 1;
    }
    let mut in_r: HashMap<&str, usize> = HashMap::new();
    for t in &r.toks {
        *in_r.entry(t.text.as_str()).or_default() += 1;
    }
    r.lines
        .iter()
        .map(|l| {
            l.clone().enumerate().find_map(|(k, i)| {
                let t = r.toks[i].text.as_str();
                let e = in_b.get(t).filter(|e| e.0 == 1)?;
                (anchor_word(t) && in_r.get(t) == Some(&1) && b.evidence_for(e.1..e.1 + 1, own)).then(|| e.1.saturating_sub(k))
            })
        })
        .collect()
}

/// Per reading line: rebuilt from geometric rows ([`crate::rows`]).
fn rebuilt_lines(r: &Reading) -> Vec<bool> {
    r.lines.iter().map(|l| r.toks[l.clone()].iter().any(|t| t.rebuilt)).collect()
}

/// Per reading word: in a rebuilt line without evidence of its own.
fn unplaced_rebuilt(r: &Reading, evidence: &[bool]) -> Vec<bool> {
    let rebuilt = rebuilt_lines(r);
    let mut out = vec![false; r.len()];
    for (l, range) in r.lines.iter().enumerate() {
        if rebuilt[l] && !evidence.get(l).copied().unwrap_or(false) {
            for i in range.clone() {
                out[i] = true;
            }
        }
    }
    out
}

/// Per line of `order` (lines in their new order): whether a line before it
/// came after it in the reader's order, or one after it came before.
fn inversions(order: &[usize]) -> Vec<bool> {
    let n = order.len();
    let mut out = vec![false; n];
    let mut max_before: Option<usize> = None;
    for (p, &o) in order.iter().enumerate() {
        out[p] |= max_before.is_some_and(|m| m > o);
        max_before = Some(max_before.map_or(o, |m| m.max(o)));
    }
    let mut min_after: Option<usize> = None;
    for (p, &o) in order.iter().enumerate().rev() {
        out[p] |= min_after.is_some_and(|m| m < o);
        min_after = Some(min_after.map_or(o, |m| m.min(o)));
    }
    out
}

/// Lines without a key placed next to a keyed line of the same row (Vision's
/// boxes): tier 2 after its left neighbour, else tier 0 before its right one.
/// Returns which lines were placed so.
fn geo_keys(key: &mut [Option<(usize, u8)>], keyed: &[bool], g: &[LineBox]) -> Vec<bool> {
    let n = key.len();
    let mut by_geo = vec![false; n];
    for l in 0..n {
        if key[l].is_some() {
            continue;
        }
        let row: Vec<usize> = (0..n).filter(|&m| keyed[m] && same_row(&g[l], &g[m])).collect();
        let tol = 0.25 * g[l][3];
        let left = row
            .iter()
            .copied()
            .filter(|&m| g[m][0] + g[m][2] <= g[l][0] + tol)
            .max_by(|&a, &c| (g[a][0] + g[a][2]).total_cmp(&(g[c][0] + g[c][2])));
        let right = row.iter().copied().filter(|&m| g[m][0] >= g[l][0]).min_by(|&a, &c| g[a][0].total_cmp(&g[c][0]));
        if let Some(m) = left {
            key[l] = key[m].map(|(p, _)| (p, 2));
        } else if let Some(m) = right {
            key[l] = key[m].map(|(p, _)| (p, 0));
        }
        by_geo[l] = key[l].is_some();
    }
    by_geo
}

/// Per reading word: its line has no evidence and is found out of the
/// reader's own order relative to its neighbours, or is a rebuilt line
/// without evidence (see the module docs).
fn ambiguous_words(r: &Reading, found: &[Option<usize>], evidence: &[bool]) -> Vec<bool> {
    let seen: Vec<usize> = (0..found.len()).filter(|&l| found[l].is_some()).collect();
    let mut ambiguous = unplaced_rebuilt(r, evidence);
    for (k, &l) in seen.iter().enumerate() {
        if evidence[l] {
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
    ambiguous
}

fn line_order(al: &mut Aligner, b: &Seq, r: &Reading, geo: Option<&[LineBox]>, how: Placing) -> Option<LineOrder> {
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
    let anchored = anchored_lines(b, r, how.own);
    let exact = if how.exact_lines { exact_lines(b, r, how.own) } else { vec![None; n] };
    // Keys: (backbone position, tier, own index); tier 0 before a keyed line
    // of the same position, 1 the keyed line, 2 after it. In the reader's
    // own order only letter anchors and geometry count as evidence of place.
    let mut key_own: Vec<Option<(usize, u8)>> = anchored.iter().map(|a| a.map(|p| (p, 1))).collect();
    let mut key: Vec<Option<(usize, u8)>> = (0..n).map(|l| exact[l].or(anchored[l]).map(|p| (p, 1))).collect();
    let (by_geo_own, by_geo) = match geo.filter(|g| g.len() == n) {
        Some(g) => {
            let keyed_own: Vec<bool> = key_own.iter().map(Option::is_some).collect();
            let keyed: Vec<bool> = key.iter().map(Option::is_some).collect();
            (geo_keys(&mut key_own, &keyed_own, g), geo_keys(&mut key, &keyed, g))
        }
        None => (vec![false; n], vec![false; n]),
    };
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
    let mut shifted = vec![false; r.len()];
    for (p, inv) in inversions(&order).into_iter().enumerate() {
        if inv {
            for i in r.lines[order[p]].clone() {
                shifted[i] = true;
            }
        }
    }
    // Ambiguous: no evidence, and found out of the reader's own order.
    let ev_own: Vec<bool> = (0..n).map(|l| anchored[l].is_some() || by_geo_own[l]).collect();
    let ev_re: Vec<bool> = (0..n).map(|l| exact[l].is_some() || anchored[l].is_some() || by_geo[l]).collect();
    let mut ambiguous_re = ambiguous_words(r, &found, &ev_re);
    // Re-ordered, a line without evidence sits between the keyed line it
    // follows (position `P`) and the next keyed line (position `Q`); if its
    // words are found outside that stretch of the backbone, what the aligner
    // pairs it with there is chosen by its values. (Part of the exact-line
    // rule: off with it, as the method was before it.)
    let mut next_key = b.len();
    for &l in order.iter().rev().filter(|_| how.exact_lines) {
        if let Some((p, _)) = key[l] {
            next_key = p;
        } else if found[l].is_some_and(|f| f < keys[l].0 || f > next_key) {
            for i in r.lines[l].clone() {
                ambiguous_re[i] = true;
            }
        }
    }
    let mut exact_words = vec![false; r.len()];
    let mut pins = Vec::new();
    let mut at = 0;
    for &l in &order {
        if let Some(p) = exact[l] {
            pins.push((p, at, r.lines[l].len()));
            for i in r.lines[l].clone() {
                exact_words[i] = true;
            }
        }
        at += r.lines[l].len();
    }
    Some(LineOrder {
        perm: order.iter().flat_map(|&l| r.lines[l].clone()).collect(),
        moved,
        ambiguous_own: ambiguous_words(r, &found, &ev_own),
        ambiguous_re,
        shifted,
        exact: exact_words,
        pins,
    })
}

/// [`align_ops`] with `pins` (backbone start, reading start, length; a
/// chain increasing in both) as hard constraints: each pinned stretch is
/// paired word for word, and only the stretches between pins are aligned.
/// `None` if a stretch is too large or the pins are not a chain.
fn align_pinned<A: AsRef<str>, B: AsRef<str>>(
    al: &mut Aligner,
    a: &[A],
    b: &[B],
    pins: &[(usize, usize, usize)],
) -> Option<Vec<Op>> {
    let mut ops = Vec::with_capacity(a.len().max(b.len()));
    let (mut pa, mut pb) = (0, 0);
    for &(sa, sb, len) in pins.iter().chain(std::iter::once(&(a.len(), b.len(), 0))) {
        if sa < pa || sb < pb || sa + len > a.len() || sb + len > b.len() {
            return None;
        }
        if sa == pa {
            ops.extend((pb..sb).map(|h| Op::InsH { h }));
        } else if sb == pb {
            ops.extend((pa..sa).map(|v| Op::DelV { v }));
        } else {
            let seg = align_ops(al, &a[pa..sa], &b[pb..sb])?;
            ops.extend(seg.iter().map(|op| shift(op, pa, pb)));
        }
        ops.extend((0..len).map(|k| Op::Same { v: sa + k, h: sb + k }));
        pa = sa + len;
        pb = sb + len;
    }
    Some(ops)
}

/// Place reading `r` on backbone `b` (see the module docs); `geo`: the
/// reading's line boxes, when known. `None` if even the in-order alignment
/// is too large.
pub fn place(al: &mut Aligner, b: &Seq, r: &Reading, how: &Placing, geo: Option<&[LineBox]>) -> Option<Placed> {
    let rt = r.texts();
    let ident: Vec<usize> = (0..r.len()).collect();
    let ops = align_ops(al, &b.texts, &rt)?;
    let mut in_order = convert(&ops, b, &rt, &ident, r, how.hyphens);
    let lo = if how.reorder && r.lines.len() >= 2 && !b.is_empty() { line_order(al, b, r, geo, *how) } else { None };
    let Some(lo) = lo else {
        // No re-ordering looked at: a rebuilt line still needs an anchor word
        // of its own.
        let ev: Vec<bool> = anchored_lines(b, r, how.own).iter().map(Option::is_some).collect();
        let amb = unplaced_rebuilt(r, &ev);
        if amb.iter().any(|a| *a) {
            in_order.ambiguous = amb;
        }
        return Some(in_order);
    };
    if lo.ambiguous_own.iter().any(|a| *a) {
        in_order.ambiguous.clone_from(&lo.ambiguous_own);
    }
    if !lo.moved {
        return Some(in_order);
    }
    let pt: Vec<&str> = lo.perm.iter().map(|&i| rt[i]).collect();
    let ops = if lo.pins.is_empty() { align_ops(al, &b.texts, &pt) } else { align_pinned(al, &b.texts, &pt, &lo.pins) };
    let Some(ops) = ops else { return Some(in_order) };
    let mut re = convert(&ops, b, &pt, &lo.perm, r, how.hyphens);
    // Letters choose; with as many letters matched, the placement matching
    // more words of any kind (moved only on evidence) does (with exact lines
    // as evidence; without them, letters alone).
    let all = |p: &Placed| if how.exact_lines { p.matched_all } else { 0 };
    if (re.matched, all(&re)) > (in_order.matched, all(&in_order)) {
        re.reordered = true;
        re.order = lo.perm;
        if lo.ambiguous_re.iter().any(|a| *a) {
            re.ambiguous = lo.ambiguous_re;
        }
        if lo.shifted.iter().any(|a| *a) {
            re.shifted = lo.shifted;
        }
        if lo.exact.iter().any(|a| *a) {
            re.exact = lo.exact;
        }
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
    Vote {
        ambiguous: p.amb(i),
        moved: p.moved(i),
        exact: p.pinned(i),
        rebuilt: rd.toks[i].rebuilt,
        ..Vote::plain(val_of(rd, i), rd.toks[i].hw)
    }
}

/// A join's vote: its text at the first word, "nothing" at the others; with
/// `backbone` (the join-text rule off) the backbone's word at every word.
fn join_vote(rd: &Reading, p: &Placed, words: &[usize], text: &str, lead: bool, backbone: Option<&str>) -> Vote {
    let val = if words.iter().any(|&i| rd.toks[i].unreadable) && (lead || backbone.is_some()) {
        Val::Unreadable
    } else if let Some(b) = backbone {
        Val::Text(b.to_owned())
    } else if !lead {
        Val::Nothing
    } else {
        Val::Text(text.to_owned())
    };
    Vote {
        val,
        hw: lead && words.iter().any(|&i| rd.toks[i].hw),
        omitted: false,
        join: true,
        ambiguous: words.iter().any(|&i| p.amb(i)),
        moved: words.iter().any(|&i| p.moved(i)),
        exact: words.iter().any(|&i| p.pinned(i)),
        rebuilt: words.iter().any(|&i| rd.toks[i].rebuilt),
    }
}

fn nothing() -> Vote {
    Vote::plain(Val::Nothing, false)
}

fn columns(
    al: &mut Aligner,
    b: &Seq,
    readings: &[Option<&Reading>; N],
    placed: &[Option<Placed>; N],
    join_text: bool,
) -> Vec<Col> {
    let mut cols = Vec::with_capacity(b.len() + 8);
    for g in 0..=b.len() {
        // Words between two backbone lines may start lines; words inside a
        // backbone line never split it.
        let boundary = g == b.len() || b.starts_line(g);
        gap_columns(al, g, readings, placed, &mut cols, join_text, boundary);
        if g == b.len() {
            break;
        }
        let own = (!join_text).then(|| b.texts[g].as_str());
        let votes: [Option<Vote>; N] = std::array::from_fn(|r| {
            let (Some(rd), Some(p)) = (readings[r], placed[r].as_ref()) else { return None };
            Some(match p.at[g] {
                Slot::Gap => nothing(),
                Slot::Tok(i) => tok_vote(rd, p, i),
                Slot::Join(j) => join_vote(rd, p, &p.joins[j].words, &p.joins[j].text, true, own),
                Slot::Cont(j) => join_vote(rd, p, &p.joins[j].words, &p.joins[j].text, false, own),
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
    join_text: bool,
    boundary: bool,
) {
    let empty_votes =
        || -> [Option<Vote>; N] { std::array::from_fn(|r| (readings[r].is_some() && placed[r].is_some()).then(nothing)) };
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
            starts_line: boundary && grd.starts_line(i),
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
                        let own = (!join_text).then_some(gtexts[k]);
                        cols[base + k].votes[r] = Some(join_vote(rd, p, &words, rtexts[h], k == v.start, own));
                    }
                    next = v.end;
                }
                Op::Split { v, h } => {
                    let words: Vec<usize> = h.clone().map(|x| seqs[r][x]).collect();
                    let text = h.clone().map(|x| rtexts[x]).collect::<Vec<_>>().join(" ");
                    let own = (!join_text).then_some(gtexts[v]);
                    cols[base + v].votes[r] = Some(join_vote(rd, p, &words, &text, true, own));
                    next = v + 1;
                }
                Op::DelV { v } => next = v + 1,
                Op::InsH { h } => {
                    let mut votes = empty_votes();
                    votes[r] = Some(tok_vote(rd, p, seqs[r][h]));
                    extra.push((
                        next,
                        r,
                        Col {
                            votes,
                            starts_line: boundary && rd.starts_line(seqs[r][h]),
                            bline: None,
                            seq_text: None,
                            carried: false,
                        },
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
/// the backbone words set aside per reader. `whole_lines` off: the earlier
/// rule ([`Rules::line_omissions`]).
fn mark_omissions(cols: &mut [Col], whole_lines: bool) -> [usize; N] {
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
            if !whole_lines {
                // The earlier rule: a run of OMIT_RUN backbone words, or one
                // covering a whole backbone line of two or more words.
                let run: Vec<usize> = cols[i..j].iter().filter_map(|c| c.bline).collect();
                let whole = run.iter().any(|&l| line_len[l] >= 2 && run.iter().filter(|&&x| x == l).count() == line_len[l]);
                if run.len() >= OMIT_RUN || whole {
                    for c in &mut cols[i..j] {
                        if let Some(v) = c.votes[r].as_mut() {
                            v.omitted = true;
                        }
                    }
                    *total += run.len();
                }
                i = j;
                continue;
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
    family: impl Fn(usize, &Vote) -> usize,
    key: impl Fn(&'a Vote) -> K,
    win: K,
) -> (usize, usize) {
    let (mut fam_for, mut fam_against) = (0, 0);
    for f in 0..FAMILIES.len() {
        let mut fv: Vec<(K, f64)> = Vec::new();
        for &(_, v, w) in voters.iter().filter(|(r, v, _)| family(*r, v) == f) {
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
fn decide(col: &Col, w: &Weights, rules: &Rules) -> Token {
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
        win_kind: Kind::Word,
        share: 0.0,
        top,
        presence_conflict: false,
        order_uncertain: false,
        why: why::NOTHING,
        effective: 0,
        support: 0,
        exact_support: false,
        rebuilt_support: false,
    };
    let vision_nothing = col.votes[VISION].as_ref().is_some_and(|v| !v.omitted && v.val == Val::Nothing);
    // Voters: omissions aside, and PaddleOCR-VL's "nothing" where Vision has
    // nothing too (it follows from Vision's layout).
    let voters0: Vec<(usize, &Vote)> = (0..N)
        .filter_map(|r| col.votes[r].as_ref().filter(|v| !v.omitted).map(|v| (r, v)))
        .filter(|(r, v)| !(rules.shared_presence && *r == PADDLE && vision_nothing && v.val == Val::Nothing && !v.join))
        .collect();
    let kind = if rules.any_digits {
        column_kind(voters0.iter().filter_map(|(_, v)| v.val.text()))
    } else {
        majority_kind(voters0.iter().filter_map(|(_, v)| v.val.text()))
    };
    token.kind = kind;
    let voters: Vec<(usize, &Vote, f64)> = voters0.iter().map(|&(r, v)| (r, v, w.of(r, kind))).collect();
    // An ambiguous vote is placed by its own content, not by evidence: it is
    // no support, so it is left out of the weights, the share and the
    // families. Only when every vote is ambiguous do they choose the winner
    // (the column cannot then be better than disputed).
    let amb = |v: &Vote| rules.ambiguous && v.ambiguous;
    let firm: Vec<(usize, &Vote, f64)> = voters.iter().copied().filter(|(_, v, _)| !amb(v)).collect();
    let basis: &[(usize, &Vote, f64)] = if firm.is_empty() { &voters } else { &firm };
    // No family carries the share alone.
    let mut fam_total = [0.0_f64; 5];
    for &(r, _, wt) in basis {
        fam_total[FAMILY_OF[r]] += wt;
    }
    let sum: f64 = fam_total.iter().sum();
    let scale: [f64; 5] = std::array::from_fn(|f| {
        let others = sum - fam_total[f];
        if rules.family_cap && fam_total[f] > others && fam_total[f] > 0.0 { others / fam_total[f] } else { 1.0 }
    });
    let mut tally: Vec<Tally> = Vec::new();
    for &(r, v, wt) in basis {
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
    token.win_kind = match &best.val {
        Val::Text(t) => Kind::of(t),
        _ => token.best_text().map_or(Kind::Word, Kind::of),
    };
    let any_ambiguous = voters.iter().any(|(_, v, _)| amb(v));
    for &(r, v, _) in &firm {
        token.effective |= 1 << r;
        if v.val == best.val {
            token.support |= 1 << r;
            token.exact_support |= v.exact;
            token.rebuilt_support |= v.rebuilt;
        }
    }
    let (fam_for, fam_against) = family_votes(&firm, |r, _| FAMILY_OF[r], |v| &v.val, &best.val);
    // The order is confirmed when two or more character families read the
    // winner in their own order of lines; otherwise, where a voter's line
    // was moved or rebuilt from rows (its order is other readers'), the
    // token's content is voted and its place is not.
    let own_order = |v: &Vote| !v.moved && !v.rebuilt;
    let in_order: Vec<(usize, &Vote, f64)> = firm.iter().copied().filter(|(_, v, _)| own_order(v)).collect();
    let (fam_in_order, _) = family_votes(&in_order, |r, _| FAMILY_OF[r], |v| &v.val, &best.val);
    token.order_uncertain = voters.iter().any(|(_, v, _)| !own_order(v)) && fam_in_order < 2;
    let pres_family = |r: usize, v: &Vote| {
        if rules.shared_presence {
            PRESENCE_FAMILY_OF[r]
        } else if r == PADDLE && v.val == Val::Nothing {
            FAMILY_OF[VISION]
        } else {
            FAMILY_OF[r]
        }
    };
    let (pres_for, pres_against) = family_votes(&firm, pres_family, |v| v.val != Val::Nothing, true);
    let unreadable = voters.iter().filter(|(_, v, _)| v.val == Val::Unreadable).count();
    let with_word = voters.iter().filter(|(_, v, _)| v.val != Val::Nothing).count();
    let plain_nothing = voters.iter().any(|(_, v, _)| v.val == Val::Nothing && !v.join);
    let ambiguous_dissent = voters.iter().any(|(_, v, _)| amb(v) && v.val != best.val);
    token.presence_conflict =
        plain_nothing && with_word > 0 && (pres_against >= 2 || (best.val == Val::Nothing && with_word >= 2));
    let carried = rules.carry && col.carried;
    let clean = !ambiguous_dissent && !carried;
    let mut reasons = 0;
    for (on, bit) in [
        (fam_for < 2, why::FAMILIES),
        (fam_against > 0, why::AGAINST),
        (pres_for < 2, why::PRESENCE),
        (pres_against > 0, why::ABSENT),
        (token.share < SETTLED_SHARE, why::SHARE),
        (unreadable > 0, why::UNREADABLE),
        (any_ambiguous || ambiguous_dissent, why::AMBIGUOUS),
        (carried, why::CARRIED),
    ] {
        if on {
            reasons |= bit;
        }
    }
    let mut class = match &best.val {
        Val::Nothing => {
            reasons |= why::NOTHING;
            // The earlier rule: reviewed only when readers of two or more
            // families with 0.4 of the weight have a word.
            let word_score: f64 = tally.iter().filter(|t| t.val != Val::Nothing).map(|t| t.score).sum();
            let word_fams = tally.iter().filter(|t| t.val != Val::Nothing).fold(0_u8, |m, t| m | t.families);
            let earlier = family_count(word_fams) >= 2 && total > 0.0 && word_score / total >= 0.4;
            if with_word <= 1 || !(rules.nothing_review || earlier) { Class::Single } else { Class::Disputed }
        }
        Val::Unreadable => {
            reasons |= why::NOTHING;
            Class::Disputed
        }
        Val::Text(win) => {
            let count = tally.iter().any(|t| {
                t.val.text().is_some_and(|x| counts_differ(win, x)) && (kind != Kind::Word || family_count(t.families) >= 2)
            });
            if count {
                reasons |= why::COUNT;
            }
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
    // A fill run is no evidence of anything and its length is arbitrary
    // (form blanks, leader dots, rules): every text read there a fill run,
    // and the winner a text or "nothing". Never truth, never reviewed (and so
    // never a count difference).
    let mut texts = voters0.iter().filter_map(|(_, v)| v.val.text()).peekable();
    if best.val != Val::Unreadable && texts.peek().is_some() && texts.all(is_filler) {
        class = Class::Filler;
    }
    token.class = class;
    token.why = if matches!(class, Class::Settled | Class::Filler) { 0 } else { reasons };
    token
}

/// The kind of the most common text (ties: the first; none: word).
fn majority_kind<'a>(texts: impl Iterator<Item = &'a str>) -> Kind {
    let mut seen: Vec<(&str, usize)> = Vec::new();
    for t in texts {
        match seen.iter_mut().find(|(x, _)| *x == t) {
            Some(e) => e.1 += 1,
            None => seen.push((t, 1)),
        }
    }
    seen.iter().copied().reduce(|a, b| if b.1 > a.1 { b } else { a }).map_or(Kind::Word, |(t, _)| Kind::of(t))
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
            now[r] = if pass == 1 && r == bb {
                Some(identity(rd))
            } else {
                place(al, &seq, rd, &Placing { own: Some(r), ..opts.placing() }, geo[r])
            };
        }
        if pass > 1 && (0..N).any(|r| placed[r].is_some() && now[r].is_none()) {
            // Pass 2 lost a reader that pass 1 placed: pass 1 stands.
            break;
        }
        placed = now;
        let mut cols = columns(al, &seq, &readings, &placed, opts.rules.join_text);
        let mut k = 0;
        for c in &mut cols {
            if c.bline.is_some() {
                c.carried = carry.get(k).copied().unwrap_or(false);
                k += 1;
            }
        }
        let omitted = if opts.omissions { mark_omissions(&mut cols, opts.rules.line_omissions) } else { [0; N] };
        let tokens: Vec<Token> = cols.iter().map(|c| decide(c, &opts.weights, &opts.rules)).collect();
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
        let mut support = Vec::with_capacity(kept.len());
        let mut ki = 0;
        for (i, t) in out.tokens.iter().enumerate() {
            pending |= t.starts_line;
            if ki < kept.len() && kept[ki].0 == i {
                words.push((winner_text(&t.winner).to_owned(), pending));
                next_carry.push(t.presence_conflict || cols[i].carried);
                support.push(t.support);
                pending = false;
                ki += 1;
            }
        }
        seq = Seq::from_words(words.into_iter());
        seq.support = support;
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
        // A fill run's length says nothing about a reader.
        for t in tokens.iter().filter(|t| t.class != Class::Filler) {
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
