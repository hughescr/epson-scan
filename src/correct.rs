//! Text-correction core: merge language-model readings into Vision's words.
//!
//! Apple Vision reads a scanned page into words with exact positions but
//! sometimes wrong characters ("B-l" for "B-1"). A language model then reads
//! images of the page *blind* (it never sees Vision's text) and returns plain
//! text with no positions. Every part of the page is read at least twice by
//! independent requests, for example once as a whole page and once as
//! overlapping bands. This module merges those readings: positions always come
//! from Vision, and a word's text changes only where the evidence supports it.
//!
//! It is pure logic: no I/O, no model calls, no clocks. One call to
//! [`correct`] takes a page's Vision words and all readings and returns every
//! decision.
//!
//! # Pipeline
//!
//! 1. **Align.** Each [`Reading`] is word-aligned against the span of Vision
//!    words it covers ([`Aligner`]; cost model in the [`Aligner`] docs). The
//!    alignment is by word sequence, never by line, so the reading's line
//!    breaks are irrelevant; [`Reading::new`] splits on any whitespace.
//! 2. **Guardrail.** A reading that differs from Vision in more than
//!    [`Params::max_change_fraction`] of its words is discarded and reported in
//!    [`Outcome::discarded`]. It casts no votes.
//! 3. **Votes.** Each Vision word collects one [`Vote`] per surviving reading
//!    that covers it: the same text, a different text, or missing.
//! 4. **Decision.** Each Vision word gets a [`Decision`]: keep, replace, or
//!    dispute. Reading words that no Vision word matches are listed in
//!    [`Outcome::insertions`] and are never placed.
//!
//! # Anchoring a band reading to Vision's words
//!
//! A band reading covers only part of the page, so it is aligned against only
//! the matching part of Vision's words. The caller knows which Vision words
//! fall inside the band's image area (the words are numbered in Vision's own
//! order) and passes that range as the reading's `span`. The alignment is
//! anchored at both ends of the span: the reading's first word is expected at
//! or near the span's first word, its last near the span's last. Choose the
//! span from words wholly inside the band, and give both Vision and the model
//! the same reading order; words the band cuts in half show up as `Missing`
//! votes or insertions and push the reading toward the guardrail. A reading of
//! the whole page uses `0..vision.len()`. Words outside every reading's span
//! get no votes and are kept.
//!
//! Alignment is by word order, so a reading that interleaves two columns of
//! text that Vision lists one after the other will not align and is discarded
//! by the guardrail; the caller should cut such a page into per-column spans.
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
//! # Guardrail
//!
//! The fraction is `(Vision words not matched + reading words not matched) /
//! max(Vision words, reading words)` over the span, counting substitutions,
//! deletions, and insertions; regroups do not count. A reading is discarded
//! when the fraction is strictly greater than the threshold (default 30 %)
//! **and** more than [`Params::min_changed_words`] (default 2) words differ:
//! one good fix in a three-word heading is 33 %, and the percentage alone
//! would throw it away.
//! The prototype only applied this when Vision's line confidence was above
//! 0.8. Measurement showed Vision's confidence is always exactly 1.0 at the
//! accurate recognition setting, so the confidence carries no information and
//! is not an input here.
//!
//! The threshold applies to the whole reading, so very short spans make it
//! coarse: one fix in a three-word span is 33 %. Pass bands of at least a few
//! lines.
//!
//! # Decision rules
//!
//! For each Vision word, over the surviving readings that cover it:
//!
//! - **Keep**: no reading covers it, or every vote is `Same`.
//! - **Replace**: no vote is `Same`, and exactly one different text is voted
//!   for by two or more readings (the readings are assumed to be independent
//!   requests). A lone dissenting vote for a third text does not prevent
//!   this; two texts each with two or more votes is a dispute.
//! - **Dispute**: anything else where a reading differs: one reading differs
//!   and another agrees, readings differ from each other, or only one reading
//!   covers the word and it differs. A reading that omits the word votes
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
//! cells is refused with [`CorrectError::TooLarge`].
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

pub use align::{Aligner, Op, char_distance, fits, line_change_ratio, tokens};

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
    /// is the fraction alone. A reading with no words is always discarded.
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
    /// `source` labels the request for reports (for example `"whole page"` or
    /// `"band 2"`). `text` is split into words on any whitespace, so its line
    /// breaks do not matter. `span` is the range of Vision word indices the
    /// reading covers (see the module docs on anchoring).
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
    /// The reading has the same text.
    Same,
    /// The reading has this other text in the word's place.
    Different(String),
    /// The reading has nothing in the word's place.
    Missing,
}

/// One reading's vote on a word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordVote {
    /// Index into the `readings` slice passed to [`correct`].
    pub reading: usize,
    /// What it said.
    pub vote: Vote,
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
    /// Readings dropped by the guardrail.
    pub discarded: Vec<Discarded>,
    /// Merges and splits that counted as the same text.
    pub regroups: Vec<Regroup>,
    /// All votes, ordered by (word, reading).
    votes: Vec<WordVote>,
    /// `votes[offsets[w]..offsets[w + 1]]` are word `w`'s votes.
    offsets: Vec<usize>,
}

impl Outcome {
    /// The votes on one Vision word, one per surviving reading that covers it,
    /// in reading order. Empty for a word no reading covers or one that does
    /// not exist.
    #[must_use]
    pub fn votes_for(&self, word: usize) -> &[WordVote] {
        match (self.offsets.get(word), self.offsets.get(word + 1)) {
            (Some(&from), Some(&to)) => &self.votes[from..to],
            _ => &[],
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
            Self::TooLarge { cells } => {
                write!(f, "alignment table of {cells} cells is too large")
            }
        }
    }
}

impl Error for CorrectError {}

/// Merge all readings of one page into per-word decisions.
///
/// `vision` is the page's Vision words in Vision's order; each reading's
/// `span` indexes into it. Readings are independent of each other; their order
/// in `readings` is only used to name them in the outcome.
///
/// # Errors
/// [`CorrectError::BadThreshold`] for a threshold outside 0 to 1 (or NaN),
/// [`CorrectError::BadSpan`] for a reading whose span is reversed or past the
/// end of `vision`, and [`CorrectError::TooLarge`] if an alignment table would
/// exceed 16 million cells.
pub fn correct<S: AsRef<str>>(
    vision: &[S],
    readings: &[Reading],
    params: &Params,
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

    let mut aligner = Aligner::new();
    let mut flat: Vec<(usize, WordVote)> = Vec::new();
    let mut insertions = Vec::new();
    let mut discarded = Vec::new();
    let mut regroups = Vec::new();

    for (reading, r) in readings.iter().enumerate() {
        let base = r.span.start;
        let ops = aligner.align(&vision[r.span.clone()], &r.words)?;

        let (differing, total) = difference(ops, r.span.len(), r.words.len());
        let fraction = align::ratio(differing, total.max(1));
        // Both limits must be exceeded. A reading with no words over a span
        // that has some never passes, however short the span: it says
        // nothing, and the count would otherwise let it through.
        if (r.words.is_empty() && !r.span.is_empty())
            || (fraction > params.max_change_fraction && differing > params.min_changed_words)
        {
            discarded.push(Discarded {
                reading,
                differing,
                total,
                fraction,
            });
            continue;
        }

        let mut vote = |word: usize, vote: Vote| {
            flat.push((base + word, WordVote { reading, vote }));
        };
        let mut previous = None;
        for op in ops {
            match op {
                Op::Same { v, .. } => vote(*v, Vote::Same),
                Op::Sub { v, h } => vote(*v, Vote::Different(r.words[*h].clone())),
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
        regroups,
        votes,
        offsets,
    })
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
fn decide(vision_text: &str, votes: &[WordVote]) -> Decision {
    if votes.iter().all(|v| v.vote == Vote::Same) {
        return Decision::Keep;
    }
    let any_same = votes.iter().any(|v| v.vote == Vote::Same);

    // Distinct different texts (and the missing option) with their readings,
    // in order of first appearance.
    let mut others: Vec<Candidate> = Vec::new();
    for WordVote { reading, vote } in votes {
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

    if !any_same {
        let mut agreed = others
            .iter()
            .filter(|c| c.text.is_some() && c.sources.len() >= 2);
        if let (Some(winner), None) = (agreed.next(), agreed.next()) {
            return Decision::Replace {
                text: winner.text.clone().unwrap_or_default(),
                readings: winner
                    .sources
                    .iter()
                    .filter_map(|s| match s {
                        Source::Reading(r) => Some(*r),
                        Source::Vision => None,
                    })
                    .collect(),
            };
        }
    }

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
