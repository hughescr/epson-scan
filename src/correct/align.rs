//! Word-level alignment of a model reading against a span of Vision words.
//!
//! A port of the prototype's `align.ts` (`alignWords`, `charDistance`,
//! `lineChangeRatio`, `tokens`), extended with merge and split operations,
//! [`Aligner::align_lines`], which aligns against Vision lines taken in an
//! order other than Vision's, and [`Aligner::anchor`], which finds where one
//! block of Vision lines sits in a reading.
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

/// [`table_cells`], or the error for a table that is too large.
fn cells_for(vision_words: usize, reading_words: usize) -> Result<usize, CorrectError> {
    table_cells(vision_words, reading_words).ok_or(CorrectError::TooLarge {
        cells: vision_words
            .saturating_add(1)
            .saturating_mul(reading_words.saturating_add(1)),
    })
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

/// Whether `b` is similar enough to `a` to stand for it: the character edit
/// distance of the two, after trimming surrounding whitespace and comparing
/// case-sensitively, divided by the length (in characters) of the longer, is
/// at most 0.5. Symmetric. Two empty words are similar; an empty and a
/// non-empty word are not.
///
/// A one-character word that changes at all is wholly different (1 / 1), so
/// a single-character change such as `l` for `1` is never similar.
#[must_use]
pub fn is_similar(a: &str, b: &str) -> bool {
    let (a, b) = (a.trim(), b.trim());
    let longer = a.chars().count().max(b.chars().count());
    // distance / longer <= 1 / 2, without a float.
    char_distance(a, b) * 2 <= longer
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
    fn clear(&mut self) {
        self.chars.clear();
        self.offsets.clear();
        self.offsets.push(0);
    }

    fn push(&mut self, word: &str) {
        self.chars.extend(word.trim().chars());
        self.offsets.push(self.chars.len());
    }

    fn fill<S: AsRef<str>>(&mut self, words: &[S]) {
        self.clear();
        for w in words {
            self.push(w.as_ref());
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
    /// For [`Aligner::align_lines`] and [`Aligner::anchor`]: the line of each
    /// Vision word loaded, so that a merge joins words of one line only.
    /// Empty for [`Aligner::align`], whose merges may cross lines.
    line_of: Vec<usize>,
    /// [`Aligner::anchor`]: `true` at a word position `i` (0 to block words)
    /// where one line of the block ends and another follows.
    between_lines: Vec<bool>,
    /// [`Aligner::anchor`]: each line's span in the reading.
    spans: Vec<Option<Range<usize>>>,
}

/// Add reading words `words` to `span`, which becomes the smallest range
/// holding both.
fn widen(span: &mut Option<Range<usize>>, words: Range<usize>) {
    *span = Some(match span.take() {
        None => words,
        Some(s) => s.start.min(words.start)..s.end.max(words.end),
    });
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
        let cells = cells_for(nv, nh)?;
        self.vision.fill(vision);
        self.line_of.clear();
        self.reading.fill(reading);
        self.fill_table(nv, nh, cells);
        self.trace(nv, nh);
        Ok(&self.ops)
    }

    /// Align `reading` end to end against the Vision lines `lines` (ranges of
    /// `vision`) taken as one sequence in the order given, which need not be
    /// their order in `vision`. As [`Aligner::align`], with the same costs,
    /// except that a merge joins words of one line only. Vision positions in
    /// the ops count along that sequence: the first word of `lines[0]` is 0.
    /// A line reaching past the end of `vision` counts only its words inside.
    ///
    /// # Errors
    /// [`CorrectError::TooLarge`] if the cost table would exceed 16 million
    /// cells. It is checked before anything is copied.
    pub fn align_lines<A: AsRef<str>, B: AsRef<str>>(
        &mut self,
        vision: &[A],
        lines: &[Range<usize>],
        reading: &[B],
    ) -> Result<&[Op], CorrectError> {
        let line_words =
            |l: &Range<usize>| vision.get(l.start.min(vision.len())..l.end.min(vision.len()));
        let nv = lines.iter().fold(0_usize, |n, l| {
            n.saturating_add(line_words(l).map_or(0, <[A]>::len))
        });
        let nh = reading.len();
        let cells = cells_for(nv, nh)?;
        self.vision.clear();
        self.line_of.clear();
        for (k, line) in lines.iter().enumerate() {
            for w in line_words(line).unwrap_or(&[]) {
                self.vision.push(w.as_ref());
                self.line_of.push(k);
            }
        }
        self.reading.fill(reading);
        self.fill_table(nv, nh, cells);
        self.trace(nv, nh);
        Ok(&self.ops)
    }

    /// Whether Vision word `v` and reading word `h` of the last alignment
    /// ([`Aligner::align`] or [`Aligner::align_lines`]; positions as in its
    /// ops) are [`is_similar`]. Uses the aligner's buffers.
    ///
    /// # Panics
    /// If `v` or `h` is not a word of the last alignment.
    #[must_use]
    pub fn similar(&mut self, v: usize, h: usize) -> bool {
        let (a, b) = (self.vision.word(v), self.reading.word(h));
        let longer = a.len().max(b.len());
        // The distance is at least the difference in length.
        if (longer - a.len().min(b.len())) * 2 > longer {
            return false;
        }
        char_distance_chars(a, b, &mut self.row) * 2 <= longer
    }

    /// Find where one block of Vision lines sits in `reading`, which may also
    /// hold other blocks' words, in any order around and between this
    /// block's lines. The result is a guide to the order in which the reading
    /// takes the lines, not an alignment to vote from.
    ///
    /// `lines` are ranges of `vision` (the part of a range past its end
    /// counts as empty), the block's lines in order; their words are aligned
    /// to the reading as one sequence with the costs of [`Aligner::align`],
    /// except that:
    ///
    /// - reading words before the block's first paired word, and after its
    ///   last, cost nothing (the block may start and end anywhere);
    /// - between two of the block's lines, any number of reading words may be
    ///   passed over for nothing (in a reading that goes across a table row
    ///   by row, one column's cells are separated by the other columns');
    /// - two different words pair only if they are [`is_similar`];
    /// - a reading word with `claimed[h]` set (taken by an earlier block)
    ///   cannot be paired, equal or substituted, nor be part of a merge or a
    ///   split; a word beyond `claimed`'s end counts as unclaimed;
    /// - a merge joins words of one line only.
    ///
    /// Where several ends cost the same, the leftmost wins. Every reading
    /// word the block pairs is marked in `claimed`. Returns, for each of
    /// `lines`, the smallest range of reading words holding every word paired
    /// with that line (`None` if it paired none). The slice is valid until
    /// the next call.
    ///
    /// # Errors
    /// [`CorrectError::TooLarge`] if the block's words by the reading's words
    /// exceed the 16 million cell limit. It is checked before anything is
    /// copied.
    pub fn anchor<A: AsRef<str>, B: AsRef<str>>(
        &mut self,
        vision: &[A],
        lines: &[Range<usize>],
        reading: &[B],
        claimed: &mut [bool],
    ) -> Result<&[Option<Range<usize>>], CorrectError> {
        let line_words =
            |l: &Range<usize>| vision.get(l.start.min(vision.len())..l.end.min(vision.len()));
        let nv = lines.iter().fold(0_usize, |n, l| {
            n.saturating_add(line_words(l).map_or(0, <[A]>::len))
        });
        let nh = reading.len();
        let cells = cells_for(nv, nh)?;
        self.vision.clear();
        self.line_of.clear();
        self.between_lines.clear();
        self.between_lines.push(false);
        for (k, line) in lines.iter().enumerate() {
            for w in line_words(line).unwrap_or(&[]) {
                self.vision.push(w.as_ref());
                self.line_of.push(k);
                self.between_lines.push(false);
            }
            if let Some(end) = self.between_lines.last_mut() {
                *end = true;
            }
        }
        // Only boundaries inside the block: the start is free anyway, and
        // reading words after the block's end are not part of it.
        self.between_lines[0] = false;
        if let Some(end) = self.between_lines.last_mut() {
            *end = false;
        }
        self.reading.fill(reading);
        self.fill_anchor(nv, nh, cells, claimed);
        let width = nh + 1;
        let last_row = &self.cost[nv * width..(nv + 1) * width];
        let mut end = 0;
        for (j, &c) in last_row.iter().enumerate() {
            if c < last_row[end] {
                end = j;
            }
        }
        self.trace_anchor(nv, nh, end, lines.len(), claimed);
        Ok(&self.spans)
    }

    /// [`Aligner::fill_table`] for [`Aligner::anchor`].
    fn fill_anchor(&mut self, nv: usize, nh: usize, cells: usize, claimed: &[bool]) {
        let Self {
            vision: va,
            reading: ha,
            cost,
            back,
            row,
            line_of,
            between_lines,
            ..
        } = self;
        let width = nh + 1;
        let taken = |j: usize| claimed.get(j).copied().unwrap_or(false);
        cost.clear();
        cost.resize(cells, 0.0);
        back.clear();
        back.resize(cells, DIAG);
        // Row 0 costs nothing: the block may start anywhere in the reading.
        back[1..width].fill(INS);
        for i in 1..=nv {
            cost[i * width] = to_f64(i) * GAP_COST;
            back[i * width] = DEL;
        }
        for i in 1..=nv {
            let a = va.word(i - 1);
            let skip = if between_lines[i] { 0.0 } else { GAP_COST };
            for j in 1..=nh {
                let here = i * width + j;
                let free = !taken(j - 1);
                let b = ha.word(j - 1);
                let mut best = f64::INFINITY;
                let mut how = DIAG;
                // Only words alike (equal, or similar as `is_similar` says)
                // pair: an unlike word next to the block says nothing about
                // where it is.
                if free {
                    if a == b {
                        best = cost[here - width - 1];
                    } else {
                        let longest = a.len().max(b.len());
                        let distance = char_distance_chars(a, b, row);
                        if distance * 2 <= longest {
                            best = cost[here - width - 1] + 1.0 + ratio(distance, longest);
                        }
                    }
                }
                let del = cost[here - width] + GAP_COST;
                if del < best {
                    best = del;
                    how = DEL;
                }
                let ins = cost[here - 1] + skip;
                if ins < best {
                    best = ins;
                    how = INS;
                }
                if free {
                    // Merge: the last k Vision words, all of one line.
                    for k in 2..=MAX_REGROUP.min(i) {
                        if line_of[i - k] == line_of[i - 1] && va.joined(i - k, i) == b {
                            let join = cost[here - k * width - 1] + regroup_cost(k);
                            if join < best {
                                best = join;
                                how = MERGE[k];
                            }
                        }
                    }
                }
                // Split: the last k reading words, none claimed.
                for k in 2..=MAX_REGROUP.min(j) {
                    if (j - k..j).all(|h| !taken(h)) && ha.joined(j - k, j) == a {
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

    /// Walk [`Aligner::anchor`]'s back-pointers from `(nv, end)` to row 0,
    /// claiming paired reading words and widening each line's span.
    fn trace_anchor(
        &mut self,
        nv: usize,
        nh: usize,
        end: usize,
        line_count: usize,
        claimed: &mut [bool],
    ) {
        let Self {
            back,
            line_of,
            spans,
            ..
        } = self;
        let width = nh + 1;
        spans.clear();
        spans.resize(line_count, None);
        let mut pair = |v: usize, words: Range<usize>| {
            for h in words.clone() {
                if let Some(c) = claimed.get_mut(h) {
                    *c = true;
                }
            }
            widen(&mut spans[line_of[v]], words);
        };
        let (mut i, mut j) = (nv, end);
        while i > 0 {
            match back[i * width + j] {
                DIAG => {
                    pair(i - 1, j - 1..j);
                    i -= 1;
                    j -= 1;
                }
                DEL => i -= 1,
                INS => j -= 1,
                code if code >= SPLIT[2] => {
                    let k = regroup_words(code);
                    pair(i - 1, j - k..j);
                    i -= 1;
                    j -= k;
                }
                code => {
                    let k = regroup_words(code);
                    pair(i - 1, j - 1..j);
                    i -= k;
                    j -= 1;
                }
            }
        }
    }

    /// Fill the cost and back-pointer tables for `nv` by `nh` words.
    fn fill_table(&mut self, nv: usize, nh: usize, cells: usize) {
        let Self {
            vision: va,
            reading: ha,
            cost,
            back,
            row,
            line_of,
            ..
        } = self;
        // Merges may join words of different lines only when no lines were
        // given (Vision's own order).
        let one_line = |from: usize, to: usize| line_of.is_empty() || line_of[from] == line_of[to];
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
                    if one_line(i - k, i - 1) && va.joined(i - k, i) == b {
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
