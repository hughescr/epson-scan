//! The candidates for a disputed word.
//!
//! The tiebreaker may only choose among what some reader produced. For one
//! disputed word the candidates are:
//!
//! 1. Vision's text, always first;
//! 2. every distinct text that some reader read in that place, in the order
//!    of the alternatives given (the pipeline puts every text with class-A
//!    support before a text only re-ordered readings gave, and in each of
//!    the two groups the texts that differ in a count from Vision's or from
//!    another before the rest, each in order of first appearance, so the cap
//!    below never cuts a class-A text in favour of a class-B one, nor a
//!    count variant in favour of another text of its class; a count dispute
//!    whose candidates after the cap hold no two texts that differ in a count
//!    is not asked at all), including a replacement that the
//!    correction step held back (because it is not similar to Vision's word,
//!    or by the digit rule);
//! 3. "nothing is printed here" ([`None`]), last, but only if at least two
//!    different readers read nothing there: one reader that skipped a word is
//!    a common slip, two are a finding. Choosing it removes the word from the
//!    text layer.

use std::collections::BTreeSet;

use crate::pipeline::Alternative;

/// The most candidates one dispute can have: one letter each, `A` to `Z`.
/// More than that (three readers cannot produce it) are cut from the end.
pub const MAX_CANDIDATES: usize = 26;

/// The candidates for a word that Vision read as `vision` and that the readers
/// read differently, as `alternatives` (see the module docs). Vision's text is
/// first; a text that equals Vision's, or one already listed, is not repeated;
/// `None` stands for "nothing is printed here".
#[must_use]
pub fn candidates(vision: &str, alternatives: &[Alternative]) -> Vec<Option<String>> {
    let mut out = vec![Some(vision.to_owned())];
    let mut absent: BTreeSet<&str> = BTreeSet::new();
    for alternative in alternatives {
        match &alternative.text {
            Some(text) => {
                if text != vision && !out.iter().flatten().any(|c| c == text) {
                    out.push(Some(text.clone()));
                }
            }
            None => absent.extend(alternative.readers.iter().map(String::as_str)),
        }
    }
    if absent.len() >= 2 {
        out.push(None);
    }
    out.truncate(MAX_CANDIDATES);
    out
}

/// Whether `text` holds an ASCII digit.
#[must_use]
pub fn has_digit(text: &str) -> bool {
    text.bytes().any(|b| b.is_ascii_digit())
}

/// Whether the digit rule applies to a dispute: some candidate (Vision's
/// included) holds an ASCII digit. Meaning must never decide a digit, so such
/// a dispute is asked without any document text.
#[must_use]
pub fn is_digit_dispute(candidates: &[Option<String>]) -> bool {
    candidates.iter().flatten().any(|c| has_digit(c))
}
