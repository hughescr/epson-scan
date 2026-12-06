//! Word-level alignment of a model reading against a span of Vision words.
//!
//! A port of the prototype's `align.ts` (`alignWords`, `charDistance`,
//! `lineChangeRatio`, `tokens`), extended with merge and split operations.
//!
//! # Cost model
//!
//! Classic edit distance over word sequences, where Vision's words are the
//! rows and the reading's words the columns:
//!
//! | move | cost |
//! |---|---|
//! | equal words | 0 |
//! | delete a Vision word, or insert a reading word | 2 |
//! | substitute different words | `1 + char_distance(a, b) / max(len a, len b, 1)` |
//!
//! A substitution therefore costs between 1 and 2, always less than the 4 of
//! a delete plus an insert, and the more alike two words are the cheaper the
//! substitution: "B-l" pairs with "B-1" (cost 1.33) rather than becoming a
//! deletion and an insertion. Lengths and distances count `char`s (the
//! prototype counted UTF-16 units, which only differs outside the Basic
//! Multilingual Plane). Words are compared after trimming surrounding
//! whitespace; nothing else is folded.
//!
//! When costs tie, the traceback prefers a pair (equal or substituted), then
//! a Vision deletion, then a reading insertion, exactly as the prototype did.

use super::CorrectError;
use std::ops::Range;

/// Cost of deleting a Vision word or inserting a reading word.
const GAP_COST: f64 = 2.0;
/// The most words joined into one (or split from one) by a regroup.
const MAX_REGROUP: usize = 3;
/// Refuse alignments whose table would have more cells than this (about
/// 9 bytes a cell), so hostile or buggy input cannot exhaust memory.
const MAX_CELLS: usize = 16_000_000;

/// The cells of the cost table for `vision_words` by `reading_words` words,
/// or `None` if that is over the limit.
fn table_cells(vision_words: usize, reading_words: usize) -> Option<usize> {
    vision_words
        .checked_add(1)
        .and_then(|a| reading_words.checked_add(1).and_then(|b| a.checked_mul(b)))
        .filter(|&c| c <= MAX_CELLS)
}

/// Whether [`Aligner::align`] accepts a Vision span of `vision_words` words
/// against a reading of `reading_words` words, or refuses it as too large.
/// A caller can use this to set aside one reading that is too large before
/// [`correct`](crate::correct::correct), which fails as a whole for any
/// reading that is.
#[must_use]
pub fn fits(vision_words: usize, reading_words: usize) -> bool {
    table_cells(vision_words, reading_words).is_some()
}

/// One step of an alignment. Indices are positions in the Vision span and in
/// the reading's words, both counted from 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    /// Vision word `v` equals reading word `h`.
    Same { v: usize, h: usize },
    /// Same slot, different text: a vote for a different word.
    Sub { v: usize, h: usize },
    /// A Vision word with no reading counterpart.
    DelV { v: usize },
    /// A reading word with no Vision counterpart.
    InsH { h: usize },
    /// The reading joins the Vision words `v` into its one word `h`; the
    /// characters are identical, only the spacing differs.
    Merge { v: Range<usize>, h: usize },
    /// The reading splits Vision word `v` into the words `h`; the characters
    /// are identical, only the spacing differs.
    Split { v: usize, h: Range<usize> },
}

/// Split on any Unicode whitespace, dropping empties.
#[must_use]
pub fn tokens(s: &str) -> Vec<&str> {
    s.split_whitespace().collect()
}

/// Levenshtein distance between two strings, in `char`s.
#[must_use]
pub fn char_distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    char_distance_chars(&a, &b, &mut Vec::new())
}

/// Fraction of characters that differ between two texts, from 0 to 1.
///
/// Kept from the prototype as a measuring utility. The guardrail in
/// [`correct`](super::correct) works on words instead.
#[must_use]
pub fn line_change_ratio(a: &str, b: &str) -> f64 {
    let longest = a.chars().count().max(b.chars().count()).max(1);
    ratio(char_distance(a, b), longest)
}

#[allow(clippy::cast_precision_loss)] // word and char counts are far below 2^52
fn to_f64(n: usize) -> f64 {
    n as f64
}

/// `num / den` as a float; `den` must not be 0.
pub(super) fn ratio(num: usize, den: usize) -> f64 {
    to_f64(num) / to_f64(den)
}

/// Levenshtein over char slices with a caller-owned row buffer.
fn char_distance_chars(a: &[char], b: &[char], row: &mut Vec<usize>) -> usize {
    row.clear();
    row.extend(0..=b.len());
    for (i, ca) in a.iter().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let above = row[j + 1];
            row[j + 1] = (above + 1)
                .min(row[j] + 1)
                .min(diag + usize::from(ca != cb));
            diag = above;
        }
    }
    row[b.len()]
}

/// Words flattened into one `char` arena so that comparing, measuring and
/// joining words never allocates per word.
#[derive(Debug, Default)]
struct Arena {
    chars: Vec<char>,
    /// `offsets[i]..offsets[i + 1]` is word `i`; always one more than words.
    offsets: Vec<usize>,
}

impl Arena {
    fn fill<S: AsRef<str>>(&mut self, words: &[S]) {
        self.chars.clear();
        self.offsets.clear();
        self.offsets.push(0);
        for w in words {
            self.chars.extend(w.as_ref().trim().chars());
            self.offsets.push(self.chars.len());
        }
    }

    fn word(&self, i: usize) -> &[char] {
        &self.chars[self.offsets[i]..self.offsets[i + 1]]
    }

    /// Words `from..to` as one run of characters. The arena is contiguous, so
    /// this is the concatenation of the (trimmed) words.
    fn joined(&self, from: usize, to: usize) -> &[char] {
        &self.chars[self.offsets[from]..self.offsets[to]]
    }
}

/// Cost of a merge or split of `k` words: 1.5 for two, 2 for three. Always
/// below the cheapest edit-based alternative (a substitution plus a gap, at
/// least 3), and above any run of equal words.
fn regroup_cost(k: usize) -> f64 {
    1.0 + 0.5 * to_f64(k - 1)
}

// Back-pointer codes: how a table cell was reached. The merge and split codes
// are indexed by the word count k (2 or 3); keep in step with MAX_REGROUP.
const _: () = assert!(MAX_REGROUP == 3);
const DIAG: u8 = 0;
const DEL: u8 = 1;
const INS: u8 = 2;
const MERGE: [u8; MAX_REGROUP + 1] = [0, 0, 3, 4];
const SPLIT: [u8; MAX_REGROUP + 1] = [0, 0, 5, 6];

/// The word count of a merge or split code.
fn regroup_words(code: u8) -> usize {
    match code {
        3 | 5 => 2,
        _ => 3,
    }
}

/// An aligner owning every buffer it needs, so aligning many readings (or
/// many windows of one page) allocates only when a table must grow.
#[derive(Debug, Default)]
pub struct Aligner {
    vision: Arena,
    reading: Arena,
    /// `(nv + 1) * (nh + 1)` costs, row-major by Vision word.
    cost: Vec<f64>,
    /// How each cell was reached.
    back: Vec<u8>,
    /// Row buffer for the character-level distance.
    row: Vec<usize>,
    ops: Vec<Op>,
}

impl Aligner {
    /// An aligner with empty buffers.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Cells the cost table can hold without growing.
    #[must_use]
    pub fn buffer_capacity(&self) -> usize {
        self.cost.capacity()
    }

    /// Align `reading` against all of `vision`, end to end. Returns the ops in
    /// order; every Vision word and every reading word appears in exactly one.
    /// The slice is valid until the next call.
    ///
    /// # Errors
    /// [`CorrectError::TooLarge`] if the cost table would exceed 16 million
    /// cells.
    pub fn align<A: AsRef<str>, B: AsRef<str>>(
        &mut self,
        vision: &[A],
        reading: &[B],
    ) -> Result<&[Op], CorrectError> {
        let (nv, nh) = (vision.len(), reading.len());
        let cells = table_cells(nv, nh).ok_or(CorrectError::TooLarge {
            cells: nv.saturating_add(1).saturating_mul(nh.saturating_add(1)),
        })?;
        self.vision.fill(vision);
        self.reading.fill(reading);
        self.fill_table(nv, nh, cells);
        self.trace(nv, nh);
        Ok(&self.ops)
    }

    /// Fill the cost and back-pointer tables for `nv` by `nh` words.
    fn fill_table(&mut self, nv: usize, nh: usize, cells: usize) {
        let Self {
            vision: va,
            reading: ha,
            cost,
            back,
            row,
            ..
        } = self;
        let width = nh + 1;
        cost.clear();
        cost.resize(cells, 0.0);
        back.clear();
        back.resize(cells, DIAG);
        for i in 1..=nv {
            cost[i * width] = to_f64(i) * GAP_COST;
            back[i * width] = DEL;
        }
        for j in 1..=nh {
            cost[j] = to_f64(j) * GAP_COST;
            back[j] = INS;
        }
        for i in 1..=nv {
            for j in 1..=nh {
                let here = i * width + j;
                let (a, b) = (va.word(i - 1), ha.word(j - 1));
                let sub = if a == b {
                    0.0
                } else {
                    let longest = a.len().max(b.len()).max(1);
                    1.0 + ratio(char_distance_chars(a, b, row), longest)
                };
                let mut best = cost[here - width - 1] + sub;
                let mut how = DIAG;
                let del = cost[here - width] + GAP_COST;
                if del < best {
                    best = del;
                    how = DEL;
                }
                let ins = cost[here - 1] + GAP_COST;
                if ins < best {
                    best = ins;
                    how = INS;
                }
                // Merge: the last k Vision words are the reading's word.
                for k in 2..=MAX_REGROUP.min(i) {
                    if va.joined(i - k, i) == b {
                        let join = cost[here - k * width - 1] + regroup_cost(k);
                        if join < best {
                            best = join;
                            how = MERGE[k];
                        }
                    }
                }
                // Split: the last k reading words are the Vision word.
                for k in 2..=MAX_REGROUP.min(j) {
                    if ha.joined(j - k, j) == a {
                        let split = cost[here - width - k] + regroup_cost(k);
                        if split < best {
                            best = split;
                            how = SPLIT[k];
                        }
                    }
                }
                cost[here] = best;
                back[here] = how;
            }
        }
    }

    /// Walk the back-pointers from the last cell into `self.ops`.
    fn trace(&mut self, nv: usize, nh: usize) {
        let Self {
            vision: va,
            reading: ha,
            back,
            ops,
            ..
        } = self;
        let width = nh + 1;
        ops.clear();
        let (mut i, mut j) = (nv, nh);
        while i > 0 || j > 0 {
            match back[i * width + j] {
                DIAG => {
                    let same = va.word(i - 1) == ha.word(j - 1);
                    let (v, h) = (i - 1, j - 1);
                    ops.push(if same {
                        Op::Same { v, h }
                    } else {
                        Op::Sub { v, h }
                    });
                    i -= 1;
                    j -= 1;
                }
                DEL => {
                    ops.push(Op::DelV { v: i - 1 });
                    i -= 1;
                }
                INS => {
                    ops.push(Op::InsH { h: j - 1 });
                    j -= 1;
                }
                code if code >= SPLIT[2] => {
                    let k = regroup_words(code);
                    ops.push(Op::Split {
                        v: i - 1,
                        h: j - k..j,
                    });
                    i -= 1;
                    j -= k;
                }
                code => {
                    let k = regroup_words(code);
                    ops.push(Op::Merge {
                        v: i - k..i,
                        h: j - 1,
                    });
                    i -= k;
                    j -= 1;
                }
            }
        }
        ops.reverse();
    }
}
