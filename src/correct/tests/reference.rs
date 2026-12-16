//! Frozen reference copy of the correction and decision logic (called `main`
//! in the tests' comments): `correct()` with its types from `src/correct.rs`,
//! and `is_similar`, `Applied` and `apply_decision` from `src/pipeline.rs`.
//! The differential test runs it next to the current code. Do not edit: it
//! has no class-B readings, count rule, moved or beside-insertion votes or
//! fill-equal rule. Docs are shortened; the code is unchanged apart from
//! reading [`Reading`]'s fields through its accessors.

#![allow(dead_code)]

use std::ops::Range;

use super::Reading;

mod align;

use align::{Aligner, Op};

/// Tunable parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    pub max_change_fraction: f64,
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

/// What one reading says about one Vision word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Vote {
    Same,
    Different(String),
    Missing,
}

/// One reading's vote on a word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordVote {
    pub reading: usize,
    pub vote: Vote,
}

/// Who supports a [`Candidate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Vision,
    Reading(usize),
}

/// One candidate text for a disputed word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub text: Option<String>,
    pub sources: Vec<Source>,
}

/// What to do with one Vision word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    Keep,
    Replace { text: String, readings: Vec<usize> },
    Dispute { candidates: Vec<Candidate> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Insertion {
    pub reading: usize,
    pub word: usize,
    pub text: String,
    pub after_vision: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Discarded {
    pub reading: usize,
    pub differing: usize,
    pub total: usize,
    pub fraction: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Regroup {
    pub reading: usize,
    pub vision: Range<usize>,
    pub words: Range<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    pub decisions: Vec<Decision>,
    pub insertions: Vec<Insertion>,
    pub discarded: Vec<Discarded>,
    pub regroups: Vec<Regroup>,
    votes: Vec<WordVote>,
    offsets: Vec<usize>,
}

impl Outcome {
    #[must_use]
    pub fn votes_for(&self, word: usize) -> &[WordVote] {
        match (self.offsets.get(word), self.offsets.get(word + 1)) {
            (Some(&from), Some(&to)) => &self.votes[from..to],
            _ => &[],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorrectError {
    BadThreshold,
    BadSpan {
        reading: usize,
        span: Range<usize>,
        vision_len: usize,
    },
    TooLarge {
        cells: usize,
    },
}

pub fn correct<S: AsRef<str>>(
    vision: &[S],
    readings: &[Reading],
    params: &Params,
) -> Result<Outcome, CorrectError> {
    if !(0.0..=1.0).contains(&params.max_change_fraction) {
        return Err(CorrectError::BadThreshold);
    }
    for (reading, r) in readings.iter().enumerate() {
        if r.span().start > r.span().end || r.span().end > vision.len() {
            return Err(CorrectError::BadSpan {
                reading,
                span: r.span().clone(),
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
        let base = r.span().start;
        let ops = aligner.align(&vision[r.span().clone()], r.words())?;

        let (differing, total) = difference(ops, r.span().len(), r.words().len());
        let fraction = align::ratio(differing, total.max(1));
        // Both limits must be exceeded. A reading with no words over a span
        // that has some never passes, however short the span: it says
        // nothing, and the count would otherwise let it through.
        if (r.words().is_empty() && !r.span().is_empty())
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
                Op::Sub { v, h } => vote(*v, Vote::Different(r.words()[*h].clone())),
                Op::DelV { v } => vote(*v, Vote::Missing),
                Op::InsH { h } => insertions.push(Insertion {
                    reading,
                    word: *h,
                    text: r.words()[*h].clone(),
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

// ---- from src/pipeline.rs --------------------------------------------------

/// What to do with one word, after the digit rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Applied {
    Keep,
    Replace(String),
    Held(String),
    Dissimilar(String),
    Dispute,
}

#[must_use]
pub fn is_similar(a: &str, b: &str) -> bool {
    let (a, b) = (a.trim(), b.trim());
    let longer = a.chars().count().max(b.chars().count());
    // distance / longer <= 1 / 2, without a float.
    align::char_distance(a, b) * 2 <= longer
}

#[must_use]
pub fn apply_decision(vision: &str, decision: &Decision) -> Applied {
    match decision {
        Decision::Keep => Applied::Keep,
        Decision::Dispute { .. } => Applied::Dispute,
        Decision::Replace { text, readings } => {
            let has_digit = |s: &str| s.bytes().any(|b| b.is_ascii_digit());
            if (has_digit(vision) || has_digit(text)) && readings.len() < 2 {
                Applied::Held(text.clone())
            } else if !is_similar(vision, text) {
                Applied::Dissimilar(text.clone())
            } else {
                Applied::Replace(text.clone())
            }
        }
    }
}
