//! Text-correction core: merge language-model readings into Vision's words.
//!
//! Apple Vision reads a scanned page into words with exact positions but
//! sometimes wrong characters ("B-l" for "B-1"). Language-model readers read
//! images of the page (cleaned of show-through) and return plain text with no
//! positions: `engine:ovis` reads the whole page, `engine:paddle` a crop of
//! each layout block. A reading does not depend on Vision's text:
//! `engine:paddle` never sees it, and `engine:ovis` receives it at most as a
//! hint for speculative decoding, which does not change its output. A word's
//! text can change only when two or more such readings agree on it. This
//! module merges those readings: positions always come from Vision, and a
//! word's text changes only where the evidence supports it.
//!
//! It is pure logic: no I/O, no model calls, no clocks. One call to
//! [`correct_with_layout`] (or [`correct`], which knows no lines) takes a
//! page's Vision words, its lines and blocks, and all readings, and returns
//! every decision.
//!
//! # Pipeline
//!
//! 1. **Align.** Each [`Reading`] is word-aligned against the span of Vision
//!    words it covers, in Vision's order ([`Aligner`]; cost model in the
//!    [`Aligner`] docs). The alignment is by word sequence, so the reading's
//!    line breaks are irrelevant; [`Reading::new`] splits on any whitespace.
//! 2. **Guardrail.** A reading that differs from Vision in more than
//!    [`Params::max_change_fraction`] of its words (and in more than
//!    [`Params::min_changed_words`] words) fails. A reading that
//!    passes is *class A* ([`Class::InOrder`]). One that fails is looked at
//!    once more in its own order of Vision's lines (see Classes); if it
//!    passes there it is *class B* ([`Class::Reordered`], listed in
//!    [`Outcome::reordered`]), else it is discarded ([`Outcome::discarded`])
//!    and casts no votes.
//! 3. **Votes.** Each Vision word collects at most one [`WordVote`] per
//!    surviving reading that covers it: the same text, a different text, or
//!    missing, tagged with the reading's class.
//! 4. **Decision.** Each Vision word gets a [`Decision`]: keep, replace, or
//!    dispute. Only class-A votes can make a replacement: exactly one
//!    distinct different text with two or more class-A votes, two of them
//!    neither *moved* nor *beside an insertion* (see Decision rules), no
//!    `Same` vote of either class, and no two of the word's texts differing
//!    only in a count of repeated characters ([`count`]). Reading words that
//!    no Vision word matches in a class-A alignment are listed in
//!    [`Outcome::insertions`] and are never placed.
//!
//! # Anchoring a partial reading to Vision's words
//!
//! A reading of a crop (a layout block) covers only part of the page, so it is
//! aligned against only the matching part of Vision's words. The caller knows
//! which Vision words fall inside the crop's image area (the words are
//! numbered in Vision's own order) and passes that range as the reading's
//! `span`. The alignment is anchored at both ends of the span: the reading's
//! first word is expected at or near the span's first word, its last near the
//! span's last. Choose the span from words wholly inside the crop, and give
//! both Vision and the model the same reading order; words the crop cuts in
//! half show up as `Missing` votes or insertions and push the reading toward
//! the guardrail. A reading of the whole page uses `0..vision.len()`. Words
//! outside every reading's span get no votes and are kept.
//!
//! Alignment is by word order, so a reading that interleaves two columns of
//! text that Vision lists one after the other fails the guardrail in
//! Vision's order. It can still be kept as class B, which confirms and
//! disputes but never replaces; reading per-column spans keeps it class A.
//!
//! # Classes
//!
//! A model and Vision may list the same text in different orders: Vision's
//! blocks of a table can be its columns while the model reads it row by row,
//! and a block of values can come before the block of labels the model reads
//! as "label: value" lines. Such a reading fails the guardrail in Vision's
//! order, however accurate it is.
//!
//! **Class A** is every reading that passes in Vision's order. It is aligned,
//! counted and voted exactly as if no other class existed; nothing below
//! looks at it again.
//!
//! **Class B** is tried only for a reading that fails in Vision's order, has
//! words, and whose span is whole Vision lines, two or more, in more than one
//! block (within one block the lines are found in the block's order, so the
//! order cannot change and no search is made):
//!
//! 1. *Order.* Each block the span covers (cut to the span; largest first by
//!    words, ties in Vision's order) is found in the reading
//!    ([`Aligner::anchor`]): the block's lines in their order, with reading
//!    words before, after and between its lines passed over for nothing,
//!    only equal or [`is_similar`] words paired, and no reading word paired
//!    by two blocks. A line found takes the position of its first paired
//!    reading word; a line not found stays next to its neighbour in the
//!    block; a block with no line found stays after the block before it. The
//!    lines sorted by position are the reading's order of them. If that is
//!    Vision's order, the reading is discarded.
//! 2. *Guardrail.* The reading is aligned end to end against the lines in
//!    that order ([`Aligner::align_lines`]: the same costs; a merge joins
//!    words of one line only), and the same guardrail is applied with the
//!    same thresholds, every reading word counted (a bare `#` marker
//!    included). A reading that fails is discarded.
//! 3. *Votes.* A class-B reading's words were placed by their text alone,
//!    so its votes are limited:
//!    - a pair of equal words, a merge or a split votes `Same`;
//!    - a substitution of reading word `x` for Vision word `v` votes for `x`
//!      only if `x` is not made only of `#`, the two are [`is_similar`], no
//!      Vision word of the span has `x`'s text, and no reading word has `v`'s
//!      text; otherwise it casts no vote;
//!    - a Vision word with no counterpart casts no vote (never `Missing`),
//!      and a reading word with no counterpart is not listed as an
//!      insertion (insertions are only counted, never placed, so leaving
//!      them out changes no text).
//!
//! In the decision, a class-B `Same` vote is a reader agreeing with Vision,
//! exactly like a class-A one: it stops a replacement and makes the word a
//! dispute if any vote differs. A class-B different text never counts
//! toward a replacement: it can only make a dispute or add a candidate to
//! one. So the replacements are always a subset of those the class-A
//! readings alone make, with the same texts; class B can only turn a
//! replacement or a keep into a dispute.
//!
//! Limits: the lines of one block are taken to be in the block's order in
//! the reading; a Vision line is never cut; blocks are found one at a time,
//! so with repeated or similar text the order found can be worse than the
//! best one and the reading is then discarded or casts fewer votes.
//!
//! What the class rule guarantees, and what it does not:
//!
//! - It is about automatic replacement, the decisions of this module and
//!   [`pipeline::decide_word`](crate::pipeline::decide_word) before the
//!   tiebreaker. A re-ordered reading's text can reach the PDF only if the
//!   tiebreaker, looking at the image, picks it. Re-ordered readings can
//!   therefore cause extra tiebreaker requests (pictures of the word's line
//!   sent to the configured tiebreaker tier).
//! - A re-ordered reading's pairing is a text alignment, not confirmation of
//!   the printed cell: its `Same` can veto a valid fix (the same text in
//!   another cell still counts as agreeing with Vision's word), and its
//!   dispute can name a neighbouring cell.
//! - A reading of another page, or one with substituted text, can pass the
//!   second try when it shares most of its words; it can then stop a
//!   replacement or raise disputes, never change a word before the
//!   tiebreaker.
//! - A short reading can pass in Vision's order as class A: the guardrail
//!   fails a reading only if more than [`Params::min_changed_words`] words
//!   differ, so two substitutions in a short interleaved reading meet the
//!   count floor whatever their share, and they vote as class A (as can a
//!   few in a long reading, within the fraction). Two such readings of a
//!   small table read row by row "agree" on each other's cells; the moved
//!   rule (Decision rules) keeps those texts from replacing, except where
//!   Vision misread two or more of the cells involved.
//!
//! # Comparison rules
//!
//! Two words are the same if they are equal as strings after trimming
//! surrounding whitespace. Nothing else is folded: case, punctuation, dashes,
//! quotes, and look-alike characters (`l`, `1`, `I`; `O`, `0`) all count as
//! differences, because catching them is what this module is for. No Unicode
//! normalization (NFC) is applied, since that needs a dependency. The one
//! spacing tolerance beyond surrounding whitespace is a *regroup*: if a
//! reading joins consecutive Vision words into one word, or splits one Vision
//! word into several, with exactly the same characters, that counts as the
//! same text for every word involved (and is listed in [`Outcome::regroups`]).
//!
//! **Fill-equal is `Same`.** Leader dots, the underscores of a blank and
//! ruled lines are *fill runs*, and nobody can or should count their
//! characters. A reading's word that the alignment pairs with a Vision word
//! as a substitution, and that [differs from it only in
//! fill](fill::differ_only_in_fill) (`Total.....100` against `Total...100`,
//! `........` against `...`, `wait...` against `wait…`), votes `Same`, in
//! both classes. That is the only use of fill: the alignment, the
//! guardrail's counts, insertions, regroups, moved texts and the count rule
//! see the words as they are, and Vision's text is kept. The definition is
//! strict: both words have fill runs (three or more dots, underscores,
//! dashes or rules, `=`, `~`; never bullets, stars, `#` or `x`), at the same
//! places among byte-identical other text, of the same family. A run
//! against none (`wait...` against `wait`), two dots against a run, a full
//! stop or minus sign beside a run (`end.____` against `end____`), dots
//! against underscores and dashes between letters or digits (`A---B`) are
//! differences as any other. A reader that cuts a leader into words of its
//! own (`Title` `.....` `12` against Vision's `Title.....12`), or leaves it
//! out, is aligned as any reading is: that can leave a dispute, never a
//! replacement the rule makes.
//!
//! # Guardrail
//!
//! The fraction is `(substitutions + deletions + insertions) / max(Vision
//! words, reading words)` over the span, each counting one; regroups do not
//! count. A reading with no words over a span that has some always fails.
//! Otherwise a reading fails when the fraction is strictly greater than the
//! threshold (default 30 %) **and** more than [`Params::min_changed_words`]
//! (default 2) words differ: one good fix in a three-word heading is 33 %, and
//! the percentage alone would throw it away. Vision's per-line confidence is
//! not an input here: it does not predict misreads.
//!
//! The threshold applies to the whole reading, so very short spans make it
//! coarse: one fix in a three-word span is 33 %. Pass spans of at least a few
//! lines.
//!
//! # Decision rules
//!
//! For each Vision word, over the votes of the surviving readings:
//!
//! - **Keep**: no reading votes on it, or every vote is `Same`.
//! - **Replace**: no class-B reading votes `Same`, and among the class-A
//!   votes none is `Same` and exactly one different text is voted for by two
//!   or more readings (the readings are assumed to be independent requests).
//!   A lone dissenting vote for a third text does not prevent this, nor does
//!   any class-B vote other than `Same`; two texts each with two or more
//!   class-A votes is a dispute. Two or more of the text's votes must also
//!   be neither moved nor beside an insertion.
//! - **Moved text**: a class-A reading may take the cells of a small table
//!   in another order and still pass the guardrail, and two such readings
//!   then agree on a neighbouring cell's text (Vision `100 / 110 | 120 /
//!   130` by columns, both readers `100 120 110 130` by rows). A reading's
//!   different text for Vision word `v` is *moved* ([`WordVote::moved`]) if
//!   it is, or [differs only in a count](differ_in_count) from, the text of
//!   another Vision word `u` of the reading's span that this reading does
//!   not vote `Same` on (taken from `u`'s place), or if a word of this
//!   reading that is paired with another Vision word as a different text,
//!   or with none (an insertion), is, or differs only in a count from, `v`'s
//!   Vision text (`v`'s text displaced). A moved
//!   vote is a vote like any other in a dispute, but does not count toward
//!   the two a replacement needs, so the swapped cells above are disputes.
//!   A fix whose text the reading also reads in that text's own place is
//!   not moved (Vision `100 / 1O0`, readers `100 100`, replaces). A
//!   one-word span has no other word to take a text from, but its reading
//!   is still moved when the reading also has an insertion that is (or
//!   differs only in a count from) the word's own Vision text. Limits:
//!   - texts are matched exactly or by a count only, so a cell taken from
//!     a word Vision misread, whose own text Vision also misread, is not
//!     seen (`11O0` and `12O0` swapped as `1200` and `1100`);
//!   - a swap that also moves a word boundary or changes punctuation is
//!     not seen: Vision `11000 | 12 000` read as `12000 11 000` pairs texts
//!     that are no Vision word's, and Vision `110.00 | 120.00` read as
//!     `120,00 110,00` pairs texts that differ from Vision's in more than a
//!     count;
//!   - a correct fix is held back where its text is also another word of
//!     the span that the reading misread or left out: repeated values and
//!     repeated headers can hold a valid fix back, which then goes to the
//!     tiebreaker as a dispute.
//! - **Beside an insertion**: a reader that splits a printed word in two can
//!   slip a count across the split, and the alignment then pairs one piece
//!   with Vision's word and leaves the other unpaired (Vision `$1,000`, two
//!   readers `$1, 0000`: `0000` is paired with `$1,000` and `$1,` is an
//!   insertion; no count rule sees it, since `0000` and `$1,000` do not
//!   differ in a count). A class-A different text whose reading word has an
//!   insertion right before or after it in the reading is *beside an
//!   insertion* ([`WordVote::beside_insertion`]): like a moved vote, it
//!   disputes and its text stays a candidate, but it does not count toward
//!   the two a replacement needs. An insertion elsewhere in the reading (a
//!   word Vision missed two words away) changes nothing. Limits: a band
//!   reading that also reads a word past its span has that word as an
//!   insertion, so a fix of the span's first or last word in that reading
//!   does not count; and a reader that splits a word without slipping is
//!   held back the same way.
//! - **Count dispute**: if any two of Vision's text and the different texts
//!   voted (of either class) [`differ_in_count`] (`***-**-5336` and
//!   `***-***-5336`, `1000` and `10000`), the word is a dispute whatever the
//!   agreement: readers miscount runs of one character, and two can agree on
//!   the same wrong count. [`Decision::is_count_dispute`] tells such a
//!   dispute apart; the tiebreaker is asked to count.
//! - **Dispute**: anything else where a reading differs: one reading differs
//!   and another agrees, readings differ from each other, only one reading
//!   votes on the word and it differs, or the only readings that agree on a
//!   text are class B. A reading that omits the word votes
//!   `Missing`; that is a difference but never the text of a replacement, so
//!   even unanimous omissions are disputes. A dispute lists its
//!   [`Candidate`]s with their [`Source`]s: Vision's text first (supported
//!   also by every reading that agreed with it), then each different text and
//!   the missing option in order of first appearance, so that a later step
//!   can ask the model about just that word.
//!
//! # Buffers
//!
//! The aligner's edit-distance table, back-pointers, and character arenas are
//! owned by one [`Aligner`] and reused across readings (and across calls if
//! the caller keeps one; [`correct`] makes one per call). The table is
//! `(span words + 1) * (reading words + 1)` cells; larger than 16 million
//! cells is refused with [`CorrectError::TooLarge`], checked before anything
//! is copied ([`fits`] tells beforehand).
//!
//! A class-B attempt, made only for a reading that fails in Vision's order,
//! fills one table per block of the span (`(block words + 1) * (reading
//! words + 1)` cells each) and one more of the end-to-end size, so a reading
//! costs at most three end-to-end tables plus one row of the table per
//! block; no table of it is larger than the end-to-end one, so it cannot be
//! refused where the alignment in Vision's order was not. Casting its votes
//! sorts the span's and the reading's words once by text and looks each
//! substitution up by binary search. Finding a class-A reading's moved
//! texts, done only for a reading with a substitution, sorts the span's
//! words and the reading's different texts once each, by collapsed text,
//! in buffers reused across readings, summarises each run of equal
//! collapsed texts once, and looks each different text up by one binary
//! search in each: `O((s + p) log(s + p))` text comparisons for `s` span
//! words and `p` substitutions and insertions, however often a text
//! repeats (a column of equal values included). The same pass marks the
//! substitutions beside an insertion in time linear in the reading, in two
//! more reused buffers.
//!
//! ```
//! use scand::correct::{correct, Decision, Params, Reading};
//!
//! let vision: Vec<&str> = "Complete Template B-l to support the changes you made"
//!     .split(' ')
//!     .collect();
//! let whole = Reading::new("whole page", "Complete Template B-1 to\nsupport the changes you made", 0..9);
//! let band = Reading::new("band", "Template B-1 to support\nthe changes you", 1..8);
//! let outcome = correct(&vision, &[whole, band], &Params::default()).unwrap();
//! assert_eq!(
//!     outcome.decisions[2],
//!     Decision::Replace { text: "B-1".into(), readings: vec![0, 1] }
//! );
//! assert_eq!(outcome.decisions[0], Decision::Keep);
//! ```

use std::error::Error;
use std::fmt;
use std::ops::Range;

mod align;
pub mod count;
pub mod fill;
mod order;

pub use align::{Aligner, Op, char_distance, fits, is_similar, line_change_ratio, tokens};
pub use count::{differ_in_count, has_count_difference};

/// Tunable parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// A reading that differs from Vision in strictly more than this fraction
    /// of its words, **and** in more than [`min_changed_words`] words, is
    /// discarded. From 0 to 1; default 0.30.
    ///
    /// [`min_changed_words`]: Params::min_changed_words
    pub max_change_fraction: f64,
    /// A reading is discarded only if more than this many words differ (a
    /// substitution, a deletion or an insertion each count one), however
    /// large the fraction: in a heading of three words one good correction
    /// is 33 %, and the percentage alone would throw it away. Default 2; 0
    /// is the fraction alone. A reading with no words over a span that has
    /// some is always discarded.
    pub min_changed_words: usize,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            max_change_fraction: 0.30,
            min_changed_words: 2,
        }
    }
}

/// One model reading of part (or all) of a page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reading {
    source: String,
    words: Vec<String>,
    span: Range<usize>,
}

impl Reading {
    /// A reading from the model's plain text.
    ///
    /// `source` labels the request for reports (for example a reader's name,
    /// or its name and a block number). `text` is split into words on any
    /// whitespace, so its line breaks do not matter. `span` is the range of
    /// Vision word indices the reading covers (see the module docs on
    /// anchoring).
    #[must_use]
    pub fn new(source: impl Into<String>, text: &str, span: Range<usize>) -> Self {
        Self {
            source: source.into(),
            words: text.split_whitespace().map(str::to_owned).collect(),
            span,
        }
    }

    /// The label given to [`Reading::new`].
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The reading's words, in order.
    #[must_use]
    pub fn words(&self) -> &[String] {
        &self.words
    }

    /// The Vision word indices this reading covers.
    #[must_use]
    pub fn span(&self) -> Range<usize> {
        self.span.clone()
    }
}

/// What one reading says about one Vision word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Vote {
    /// The reading has the same text, or a text that [differs from it only
    /// in fill](fill::differ_only_in_fill) (module docs, "Comparison
    /// rules").
    Same,
    /// The reading has this other text in the word's place.
    Different(String),
    /// The reading has nothing in the word's place.
    Missing,
}

/// How a reading's votes were placed (see the module docs, "Classes").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// Class A: aligned in Vision's order and kept by the guardrail. Its
    /// votes can make a replacement.
    InOrder,
    /// Class B: failed the guardrail in Vision's order, kept in its own order
    /// of Vision's lines. Its words were placed by their text alone: a `Same`
    /// vote stops a replacement, a different text can only be disputed, and
    /// it never makes a replacement.
    Reordered,
}

/// One reading's vote on a word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordVote {
    /// Index into the `readings` slice passed to [`correct`].
    pub reading: usize,
    /// What it said.
    pub vote: Vote,
    /// The class of the reading that cast it.
    pub class: Class,
    /// A *moved* text (module docs, "Decision rules"): a class-A
    /// [`Vote::Different`] where the reading may have read the words of its
    /// span in another order (cells of a table read row by row). It is
    /// moved if its text is, or [differs only in a count](differ_in_count)
    /// from, the text of another Vision word of the span that this reading
    /// does not vote `Same` on (*taken* from that word's place), or if a
    /// word of this reading paired with another Vision word as a different
    /// text, or an insertion, is, or differs only in a count from, this
    /// word's Vision text (Vision's word *displaced* to another place). A
    /// moved vote can dispute but never
    /// supports a replacement. Always `false` for other votes.
    pub moved: bool,
    /// A class-A [`Vote::Different`] whose reading word has an insertion (a
    /// word of the reading paired with no Vision word) right before or
    /// after it in the reading: the reader may have split the printed word
    /// and slipped a count across the split (`$1,000` read as `$1, 0000`,
    /// the `0000` paired with `$1,000`). Like a moved vote, it can dispute
    /// but never supports a replacement (module docs, "Decision rules").
    /// Always `false` for other votes.
    pub beside_insertion: bool,
}

/// Who supports a [`Candidate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// Apple Vision's own text.
    Vision,
    /// The reading at this index of the `readings` slice.
    Reading(usize),
}

/// One candidate text for a disputed word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    /// The text, or `None` for "nothing is printed here".
    pub text: Option<String>,
    /// Who says so, in order.
    pub sources: Vec<Source>,
}

/// What to do with one Vision word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// Keep Vision's text.
    Keep,
    /// Replace Vision's text; the position stays Vision's.
    Replace {
        /// The new text.
        text: String,
        /// The readings that agreed on it.
        readings: Vec<usize>,
    },
    /// The evidence conflicts; ask about this word. Candidates are listed with
    /// Vision's text first.
    Dispute {
        /// All candidate texts with their supporters.
        candidates: Vec<Candidate>,
    },
}

impl Decision {
    /// Whether this is a *count dispute*: a dispute two of whose candidate
    /// texts [`differ_in_count`] (Vision's text is the first candidate). The
    /// readers may have miscounted a run of one character, so the word is
    /// never replaced automatically ([`count`]).
    #[must_use]
    pub fn is_count_dispute(&self) -> bool {
        match self {
            Self::Dispute { candidates } => {
                has_count_difference(candidates.iter().filter_map(|c| c.text.as_deref()))
            }
            Self::Keep | Self::Replace { .. } => false,
        }
    }
}

/// A reading word that no Vision word matches. It has no position, so it is
/// reported and never placed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Insertion {
    /// Index into the `readings` slice.
    pub reading: usize,
    /// Index of the word in that reading's words.
    pub word: usize,
    /// The word.
    pub text: String,
    /// The Vision word just before it in the alignment, as context only (for
    /// example to check Vision's alternates there); `None` at the start.
    pub after_vision: Option<usize>,
}

/// A reading dropped by the guardrail.
#[derive(Debug, Clone, PartialEq)]
pub struct Discarded {
    /// Index into the `readings` slice.
    pub reading: usize,
    /// Words that differed (substituted, omitted, or inserted).
    pub differing: usize,
    /// The denominator: the larger of the span's and the reading's word counts.
    pub total: usize,
    /// `differing / total`.
    pub fraction: f64,
}

/// A reading that failed the guardrail in Vision's order and was kept as a
/// class-B reading ([`Class::Reordered`]): it confirms and disputes words and
/// never makes a replacement.
#[derive(Debug, Clone, PartialEq)]
pub struct Reordered {
    /// The guardrail's counts in Vision's order, which failed.
    pub in_order: Discarded,
    /// Words that differed in the reading's own order of Vision's lines.
    pub differing: usize,
    /// The denominator, as for [`Discarded::total`].
    pub total: usize,
    /// `differing / total`.
    pub fraction: f64,
}

/// A merge or split that counted as the same text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Regroup {
    /// Index into the `readings` slice.
    pub reading: usize,
    /// The Vision word indices involved.
    pub vision: Range<usize>,
    /// The reading's word indices involved.
    pub words: Range<usize>,
}

/// Everything [`correct`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// One decision per Vision word, in Vision's order.
    pub decisions: Vec<Decision>,
    /// Reading words with no Vision word, from surviving readings.
    pub insertions: Vec<Insertion>,
    /// Readings dropped by the guardrail, in Vision's order and in their own
    /// order of the lines.
    pub discarded: Vec<Discarded>,
    /// Readings kept as class B ([`Class::Reordered`]).
    pub reordered: Vec<Reordered>,
    /// Merges and splits that counted as the same text, from class-A
    /// readings.
    pub regroups: Vec<Regroup>,
    /// All votes, ordered by (word, reading).
    votes: Vec<WordVote>,
    /// `votes[offsets[w]..offsets[w + 1]]` are word `w`'s votes.
    offsets: Vec<usize>,
}

impl Outcome {
    /// The votes on one Vision word, at most one per surviving reading that
    /// covers it, in reading order. Empty for a word no reading covers or
    /// one that does not exist.
    #[must_use]
    pub fn votes_for(&self, word: usize) -> &[WordVote] {
        let (Some(next), Some(&from)) = (word.checked_add(1), self.offsets.get(word)) else {
            return &[];
        };
        match self.offsets.get(next) {
            Some(&to) => self.votes.get(from..to).unwrap_or(&[]),
            None => &[],
        }
    }
}

/// Why [`correct`] could not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorrectError {
    /// `max_change_fraction` is not a number from 0 to 1.
    BadThreshold,
    /// A reading's span is reversed or reaches past the Vision words.
    BadSpan {
        /// Index into the `readings` slice.
        reading: usize,
        /// The span given.
        span: Range<usize>,
        /// How many Vision words there are.
        vision_len: usize,
    },
    /// The lines do not cover the Vision words in order, or the blocks do
    /// not cover the lines in order.
    BadLayout,
    /// An alignment table would be too large.
    TooLarge {
        /// The cells it would have needed.
        cells: usize,
    },
}

impl fmt::Display for CorrectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadThreshold => {
                write!(f, "guardrail threshold must be a number from 0 to 1")
            }
            Self::BadSpan {
                reading,
                span,
                vision_len,
            } => write!(
                f,
                "reading {reading} covers words {}..{}, outside the {vision_len} Vision words",
                span.start, span.end
            ),
            Self::BadLayout => write!(
                f,
                "the lines do not cover the Vision words in order, or the blocks the lines"
            ),
            Self::TooLarge { cells } => {
                write!(f, "alignment table of {cells} cells is too large")
            }
        }
    }
}

impl Error for CorrectError {}

/// Merge all readings of one page into per-word decisions, with no knowledge
/// of Vision's lines: every reading is aligned in Vision's order only (class
/// A), and one that fails the guardrail is discarded.
/// [`correct_with_layout`] with the whole page as one line.
///
/// # Errors
/// As [`correct_with_layout`]; never [`CorrectError::BadLayout`].
pub fn correct<S: AsRef<str>>(
    vision: &[S],
    readings: &[Reading],
    params: &Params,
) -> Result<Outcome, CorrectError> {
    let (line, block) = (0..vision.len(), 0..1);
    correct_with_layout(
        vision,
        std::slice::from_ref(&line),
        std::slice::from_ref(&block),
        readings,
        params,
    )
}

/// Merge all readings of one page into per-word decisions.
///
/// `vision` is the page's Vision words in Vision's order; each reading's
/// `span` indexes into it. `lines` gives the word range of each Vision line
/// (in order, together covering every word once) and `blocks` each layout
/// block as a range of those lines (in order, together covering every line
/// once); they are used only to look for a class-B order of a reading that
/// fails the guardrail in Vision's order (module docs, "Classes"). Readings
/// are independent of each other; their order in `readings` is only used to
/// name them in the outcome.
///
/// # Errors
/// [`CorrectError::BadThreshold`] for a threshold outside 0 to 1 (or NaN),
/// [`CorrectError::BadSpan`] for a reading whose span is reversed or past the
/// end of `vision`, [`CorrectError::BadLayout`] for lines or blocks that do
/// not cover the words or lines in order, and [`CorrectError::TooLarge`] if
/// an alignment table would exceed 16 million cells.
pub fn correct_with_layout<S: AsRef<str>>(
    vision: &[S],
    lines: &[Range<usize>],
    blocks: &[Range<usize>],
    readings: &[Reading],
    params: &Params,
) -> Result<Outcome, CorrectError> {
    correct_by_rules(vision, lines, blocks, readings, params, true)
}

/// [`correct_with_layout`] without the fill-equal rule (module docs,
/// "Comparison rules"): every substitution votes its different text. For the
/// differential test, which holds the rule to be the only difference.
#[cfg(test)]
pub(crate) fn correct_without_fill_rule<S: AsRef<str>>(
    vision: &[S],
    lines: &[Range<usize>],
    blocks: &[Range<usize>],
    readings: &[Reading],
    params: &Params,
) -> Result<Outcome, CorrectError> {
    correct_by_rules(vision, lines, blocks, readings, params, false)
}

/// [`correct_with_layout`]; `fill_same`: a substitution that [differs only
/// in fill](fill::differ_only_in_fill) votes `Same` (off only in the
/// differential test).
fn correct_by_rules<S: AsRef<str>>(
    vision: &[S],
    lines: &[Range<usize>],
    blocks: &[Range<usize>],
    readings: &[Reading],
    params: &Params,
    fill_same: bool,
) -> Result<Outcome, CorrectError> {
    if !(0.0..=1.0).contains(&params.max_change_fraction) {
        return Err(CorrectError::BadThreshold);
    }
    for (reading, r) in readings.iter().enumerate() {
        if r.span.start > r.span.end || r.span.end > vision.len() {
            return Err(CorrectError::BadSpan {
                reading,
                span: r.span.clone(),
                vision_len: vision.len(),
            });
        }
    }
    if !order::tiles(lines, vision.len()) || !order::tiles(blocks, lines.len()) {
        return Err(CorrectError::BadLayout);
    }
    let page = order::Page {
        vision,
        lines,
        blocks,
    };

    let mut aligner = Aligner::new();
    let mut work = order::Work::default();
    let mut moved = Moved::default();
    let mut flat: Vec<(usize, WordVote)> = Vec::new();
    let mut insertions = Vec::new();
    let mut discarded = Vec::new();
    let mut reordered = Vec::new();
    let mut regroups = Vec::new();

    for (reading, r) in readings.iter().enumerate() {
        let ops = aligner.align(&vision[r.span.clone()], &r.words)?;

        let (differing, total) = difference(ops, r.span.len(), r.words.len());
        let fraction = align::ratio(differing, total.max(1));
        // Both limits must be exceeded. A reading with no words over a span
        // that has some never passes, however short the span: it says
        // nothing, and the count would otherwise let it through.
        if (r.words.is_empty() && !r.span.is_empty()) || !within(differing, total, params) {
            let in_order = Discarded {
                reading,
                differing,
                total,
                fraction,
            };
            // Class B: only for a reading that fails in Vision's order.
            match work.reorder(&mut aligner, &page, r, params)? {
                Some((differing, total)) => {
                    work.cast(&mut aligner, &page, r, reading, fill_same, &mut flat);
                    reordered.push(Reordered {
                        in_order,
                        differing,
                        total,
                        fraction: align::ratio(differing, total.max(1)),
                    });
                }
                None => discarded.push(in_order),
            }
            continue;
        }
        let first = flat.len();
        cast_in_order(
            ops,
            &vision[r.span.clone()],
            r,
            reading,
            fill_same,
            &mut flat,
            &mut insertions,
            &mut regroups,
        );
        moved.mark(
            &vision[r.span.clone()],
            r.span.start,
            ops,
            &r.words,
            &mut flat[first..],
        );
    }

    // Stable, so each word's votes stay in reading order.
    flat.sort_by_key(|(word, _)| *word);
    let mut offsets = vec![0; vision.len() + 1];
    for (word, _) in &flat {
        offsets[word + 1] += 1;
    }
    for i in 0..vision.len() {
        offsets[i + 1] += offsets[i];
    }
    let votes: Vec<WordVote> = flat.into_iter().map(|(_, v)| v).collect();

    let decisions = vision
        .iter()
        .enumerate()
        .map(|(i, word)| decide(word.as_ref(), &votes[offsets[i]..offsets[i + 1]]))
        .collect();

    Ok(Outcome {
        decisions,
        insertions,
        discarded,
        reordered,
        regroups,
        votes,
        offsets,
    })
}

/// Cast the votes of class-A reading `r` (index `reading`) from its alignment
/// in Vision's order over the Vision words `span`, and list its insertions
/// and regroups. With `fill_same`, a substitution that [differs only in
/// fill](fill::differ_only_in_fill) from its Vision word votes `Same`.
#[allow(clippy::too_many_arguments)] // the reading, its alignment and the outputs
fn cast_in_order<S: AsRef<str>>(
    ops: &[Op],
    span: &[S],
    r: &Reading,
    reading: usize,
    fill_same: bool,
    flat: &mut Vec<(usize, WordVote)>,
    insertions: &mut Vec<Insertion>,
    regroups: &mut Vec<Regroup>,
) {
    let base = r.span.start;
    let mut vote = |word: usize, vote: Vote| {
        flat.push((
            base + word,
            WordVote {
                reading,
                vote,
                class: Class::InOrder,
                moved: false,
                beside_insertion: false,
            },
        ));
    };
    let mut previous = None;
    for op in ops {
        match op {
            Op::Same { v, .. } => vote(*v, Vote::Same),
            Op::Sub { v, h } => {
                let text = &r.words[*h];
                if fill_same && fill::differ_only_in_fill(span[*v].as_ref(), text) {
                    vote(*v, Vote::Same);
                } else {
                    vote(*v, Vote::Different(text.clone()));
                }
            }
            Op::DelV { v } => vote(*v, Vote::Missing),
            Op::InsH { h } => insertions.push(Insertion {
                reading,
                word: *h,
                text: r.words[*h].clone(),
                after_vision: previous,
            }),
            Op::Merge { v, h } => {
                v.clone().for_each(|w| vote(w, Vote::Same));
                regroups.push(Regroup {
                    reading,
                    vision: base + v.start..base + v.end,
                    words: *h..*h + 1,
                });
            }
            Op::Split { v, h } => {
                vote(*v, Vote::Same);
                regroups.push(Regroup {
                    reading,
                    vision: base + v..base + v + 1,
                    words: h.clone(),
                });
            }
        }
        if let Some(last) = last_vision_word(op) {
            previous = Some(base + last);
        }
    }
}

/// Reused buffers for finding a class-A reading's moved texts
/// ([`WordVote::moved`]) and its substitutions beside an insertion
/// ([`WordVote::beside_insertion`]).
#[derive(Default)]
struct Moved {
    /// Per word of the span: whether the reading votes `Same` on it (a merge
    /// or a split included).
    same: Vec<bool>,
    /// The span's word indices, sorted by collapsed text
    /// ([`count::cmp_collapsed`]); empty if the reading has no substitution.
    order: Vec<usize>,
    /// Per position of `order` that starts a run of equal collapsed texts:
    /// how many words of the run the reading does not vote `Same` on (0, 1,
    /// or 2 for two or more), and the first of them.
    open: Vec<(u8, usize)>,
    /// The reading's words that are not read as the same text as a Vision
    /// word, as (reading word, the span word it is paired with, or
    /// `usize::MAX` for an insertion), sorted by the reading word's
    /// collapsed text.
    placed: Vec<(usize, usize)>,
    /// Per position of `placed` that starts a run of equal collapsed texts:
    /// the run's first place, and whether another place in the run differs
    /// from it.
    places: Vec<(usize, bool)>,
    /// Per reading word: whether it is an insertion.
    inserted: Vec<bool>,
    /// Per span word: whether the reading word substituted for it has an
    /// insertion right before or after it ([`WordVote::beside_insertion`]).
    beside: Vec<bool>,
    /// The flag computed for each vote, before it is set.
    flags: Vec<bool>,
}

impl Moved {
    /// Set [`WordVote::moved`] and [`WordVote::beside_insertion`] on `votes`,
    /// the votes just cast by one class-A reading with words `words` over
    /// the Vision words `span` (starting at word `base`) from its alignment
    /// `ops`. Sorts the span's words and the
    /// reading's unmatched words once each, summarises each run of equal
    /// collapsed texts once, and looks each different text up by one binary
    /// search in each: `O((s + p) log(s + p))` comparisons of collapsed
    /// texts for `s` span words and `p` substitutions and insertions,
    /// however often a text repeats. Allocates nothing once the buffers have
    /// grown.
    fn mark<S: AsRef<str>>(
        &mut self,
        span: &[S],
        base: usize,
        ops: &[Op],
        words: &[String],
        votes: &mut [(usize, WordVote)],
    ) {
        self.same.clear();
        self.same.resize(span.len(), false);
        self.order.clear();
        self.placed.clear();
        let mut substituted = false;
        for op in ops {
            match op {
                Op::Same { v, .. } | Op::Split { v, .. } => self.same[*v] = true,
                Op::Merge { v, .. } => self.same[v.clone()].fill(true),
                Op::Sub { v, h } => {
                    substituted = true;
                    self.placed.push((*h, *v));
                }
                Op::InsH { h } => self.placed.push((*h, usize::MAX)),
                Op::DelV { .. } => {}
            }
        }
        if !substituted {
            return;
        }
        // Beside an insertion: per span word, whether the reading word
        // substituted for it has an insertion right before or after it.
        self.inserted.clear();
        self.inserted.resize(words.len(), false);
        for &(h, at) in &self.placed {
            if at == usize::MAX {
                self.inserted[h] = true;
            }
        }
        self.beside.clear();
        self.beside.resize(span.len(), false);
        for &(h, at) in &self.placed {
            if at != usize::MAX {
                let before = h.checked_sub(1).is_some_and(|g| self.inserted[g]);
                let after = self.inserted.get(h + 1).copied().unwrap_or(false);
                self.beside[at] = before || after;
            }
        }
        self.order.extend(0..span.len());
        // Unstable: only which words share a collapsed text matters.
        self.order
            .sort_unstable_by(|&a, &b| count::cmp_collapsed(span[a].as_ref(), span[b].as_ref()));
        self.placed
            .sort_unstable_by(|a, b| count::cmp_collapsed(&words[a.0], &words[b.0]));
        // Each run of equal collapsed texts, summarised at its start.
        self.open.clear();
        self.open.resize(self.order.len(), (0, 0));
        let mut start = 0;
        for (i, &u) in self.order.iter().enumerate() {
            if i > 0
                && count::cmp_collapsed(span[self.order[start]].as_ref(), span[u].as_ref()).is_ne()
            {
                start = i;
            }
            if !self.same[u] {
                let (open, first) = &mut self.open[start];
                if *open == 0 {
                    *first = u;
                }
                *open = (*open + 1).min(2);
            }
        }
        self.places.clear();
        self.places.resize(self.placed.len(), (0, false));
        let mut start = 0;
        for (i, &(h, at)) in self.placed.iter().enumerate() {
            if i == 0 || count::cmp_collapsed(&words[self.placed[start].0], &words[h]).is_ne() {
                start = i;
                self.places[start] = (at, false);
            } else if at != self.places[start].0 {
                self.places[start].1 = true;
            }
        }
        self.flags.clear();
        for (word, vote) in votes.iter() {
            let Vote::Different(text) = &vote.vote else {
                self.flags.push(false);
                continue;
            };
            let v = word - base;
            // Taken: another word of the span that this reading does not
            // read in its own place has this text.
            let key = |u: usize| count::cmp_collapsed(span[u].as_ref(), text);
            let from = self.order.partition_point(|&u| key(u).is_lt());
            let taken = self.order.get(from).is_some_and(|&u| key(u).is_eq()) && {
                let (open, first) = self.open[from];
                open >= 2 || (open == 1 && first != v)
            };
            // Displaced: this reading has Vision's text of this word in
            // another word's place, or where no Vision word is.
            let own = span[v].as_ref();
            let key = |h: usize| count::cmp_collapsed(&words[h], own);
            let from = self.placed.partition_point(|&(h, _)| key(h).is_lt());
            let displaced = self.placed.get(from).is_some_and(|&(h, _)| key(h).is_eq()) && {
                let (first, other) = self.places[from];
                other || first != v
            };
            self.flags.push(taken || displaced);
        }
        for ((word, vote), &moved) in votes.iter_mut().zip(&self.flags) {
            vote.moved = moved;
            vote.beside_insertion =
                matches!(vote.vote, Vote::Different(_)) && self.beside[*word - base];
        }
    }
}

/// Whether the guardrail keeps a reading with `differing` of `total` words
/// differing: it drops one only when both limits are exceeded.
fn within(differing: usize, total: usize, params: &Params) -> bool {
    !(align::ratio(differing, total.max(1)) > params.max_change_fraction
        && differing > params.min_changed_words)
}

/// Words that differ and the denominator, for the guardrail.
fn difference(ops: &[Op], vision_words: usize, reading_words: usize) -> (usize, usize) {
    let differing = ops
        .iter()
        .filter(|op| matches!(op, Op::Sub { .. } | Op::DelV { .. } | Op::InsH { .. }))
        .count();
    (differing, vision_words.max(reading_words))
}

/// The last Vision word an op involves, if any.
fn last_vision_word(op: &Op) -> Option<usize> {
    match op {
        Op::Same { v, .. } | Op::Sub { v, .. } | Op::DelV { v } | Op::Split { v, .. } => Some(*v),
        Op::Merge { v, .. } => v.end.checked_sub(1),
        Op::InsH { .. } => None,
    }
}

/// Apply the decision rules to one word's votes.
///
/// The replacement rule looks at class-A votes only, and only when no class-B
/// reading votes `Same`; with no class-B vote this is the rule over all
/// votes. Every other case is decided over all votes.
fn decide(vision_text: &str, votes: &[WordVote]) -> Decision {
    if votes.iter().all(|v| v.vote == Vote::Same) {
        return Decision::Keep;
    }
    let reordered_same = votes
        .iter()
        .any(|v| v.class == Class::Reordered && v.vote == Vote::Same);
    if !reordered_same
        && !count_dispute(vision_text, votes)
        && let Some(replace) = replacement(votes)
    {
        return replace;
    }
    dispute(vision_text, votes)
}

/// Whether two of Vision's text and the texts the votes give (of either
/// class) [`differ_in_count`]: the word is then never replaced.
fn count_dispute(vision_text: &str, votes: &[WordVote]) -> bool {
    has_count_difference(
        std::iter::once(vision_text).chain(votes.iter().filter_map(|v| match &v.vote {
            Vote::Different(text) => Some(text.as_str()),
            Vote::Same | Vote::Missing => None,
        })),
    )
}

/// The replacement the class-A votes make, if any: none of them is `Same`,
/// exactly one different text has two or more of them, and two or more of
/// that text's votes are neither [moved](WordVote::moved) nor [beside an
/// insertion](WordVote::beside_insertion). The readings named are all of
/// the text's class-A supporters, flagged or not.
fn replacement(votes: &[WordVote]) -> Option<Decision> {
    let in_order = || votes.iter().filter(|v| v.class == Class::InOrder);
    if in_order().any(|v| v.vote == Vote::Same) {
        return None;
    }
    let others = others_of(in_order());
    let mut agreed = others
        .iter()
        .filter(|c| c.text.is_some() && c.sources.len() >= 2);
    let (Some(winner), None) = (agreed.next(), agreed.next()) else {
        return None;
    };
    let unmoved = in_order()
        .filter(|v| {
            !v.moved
                && !v.beside_insertion
                && matches!(&v.vote, Vote::Different(t) if Some(t) == winner.text.as_ref())
        })
        .count();
    if unmoved < 2 {
        return None;
    }
    Some(Decision::Replace {
        text: winner.text.clone().unwrap_or_default(),
        readings: winner
            .sources
            .iter()
            .filter_map(|s| match s {
                Source::Reading(r) => Some(*r),
                Source::Vision => None,
            })
            .collect(),
    })
}

/// Distinct different texts (and the missing option) with their readings,
/// in order of first appearance.
fn others_of<'a>(votes: impl Iterator<Item = &'a WordVote>) -> Vec<Candidate> {
    let mut others: Vec<Candidate> = Vec::new();
    for WordVote { reading, vote, .. } in votes {
        let text = match vote {
            Vote::Same => continue,
            Vote::Different(t) => Some(t.as_str()),
            Vote::Missing => None,
        };
        match others.iter_mut().find(|c| c.text.as_deref() == text) {
            Some(c) => c.sources.push(Source::Reading(*reading)),
            None => others.push(Candidate {
                text: text.map(str::to_owned),
                sources: vec![Source::Reading(*reading)],
            }),
        }
    }
    others
}

/// The dispute over all votes: Vision's text first, with every reading that
/// voted `Same`, then each different text and the missing option in order of
/// first appearance.
fn dispute(vision_text: &str, votes: &[WordVote]) -> Decision {
    let mut others = others_of(votes.iter());
    let mut vision_sources = vec![Source::Vision];
    vision_sources.extend(
        votes
            .iter()
            .filter(|v| v.vote == Vote::Same)
            .map(|v| Source::Reading(v.reading)),
    );
    let mut candidates = vec![Candidate {
        text: Some(vision_text.trim().to_owned()),
        sources: vision_sources,
    }];
    candidates.append(&mut others);
    Decision::Dispute { candidates }
}

#[cfg(test)]
mod tests;
