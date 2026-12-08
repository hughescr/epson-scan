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

use crate::correct::fill;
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

/// Whether a dispute is a *lone omission*: no reader read a text other than
/// Vision's, and exactly one reader read nothing there. [`candidates`] then
/// has only Vision's text (one omission is not a finding on its own); the
/// tiebreaker can be asked it as Vision's word against "nothing is printed
/// here" ([`Options::ask_lone_omissions`](super::Options::ask_lone_omissions)),
/// with the digit rule as for any dispute.
#[must_use]
pub fn lone_omission(vision: &str, alternatives: &[Alternative]) -> bool {
    let mut absent: BTreeSet<&str> = BTreeSet::new();
    for alternative in alternatives {
        match &alternative.text {
            Some(text) if text != vision => return false,
            Some(_) => {}
            None => absent.extend(alternative.readers.iter().map(String::as_str)),
        }
    }
    absent.len() == 1
}

/// Glyphs that mask the digits of a number: bullets (`••••1234`), stars
/// (`***-**-0418`) and number signs (`####`), in their ASCII, typographic
/// and full-width forms.
const MASK_GLYPHS: [char; 12] = [
    '\u{2022}', '\u{25cf}', '\u{2219}', '\u{25e6}', '\u{2981}', '*', '\u{2217}', '\u{204e}',
    '\u{2731}', '\u{ff0a}', '#', '\u{ff03}',
];

/// Whether `text` looks like a masked number: a mask glyph ([`MASK_GLYPHS`])
/// or two or more `x` in a row in any mix of case (`xx`, `XxX`). Such a
/// dispute is never settled as fill only, whatever its fill runs.
fn masked(text: &str) -> bool {
    text.contains(MASK_GLYPHS)
        || text
            .as_bytes()
            .windows(2)
            .any(|w| w.iter().all(|b| b.eq_ignore_ascii_case(&b'x')))
}

/// Whether `text` holds a separator of an identifier as the correction's
/// strict rule has it ([`fill::differ_only_in_fill`](crate::correct::fill::differ_only_in_fill)):
/// a stretch of dashes (a hyphen-minus `-` only with others of itself)
/// standing for at least [`fill::MIN_WEIGHT`] but fewer than
/// [`fill::MIN_SEPARATED_DASHES`], with a letter or digit right before and
/// right after it (`10---20`, `A----B`). The loose rule would take it for a
/// fill run; it is part of the word.
fn has_separator(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if fill::family(chars[i]) != Some(fill::Family::Dashes) {
            i += 1;
            continue;
        }
        let (start, mut total, mut last) = (i, fill::weight(chars[i]), chars[i]);
        i += 1;
        while i < chars.len()
            && fill::family(chars[i]) == Some(fill::Family::Dashes)
            && (chars[i] == last || (chars[i] != '-' && last != '-'))
        {
            total += fill::weight(chars[i]);
            last = chars[i];
            i += 1;
        }
        let before = start.checked_sub(1).map(|k| chars[k]);
        let after = chars.get(i).copied();
        if (fill::MIN_WEIGHT..fill::MIN_SEPARATED_DASHES).contains(&total)
            && before.is_some_and(char::is_alphanumeric)
            && after.is_some_and(char::is_alphanumeric)
        {
            return true;
        }
    }
    false
}

/// The text of `text` with its fill runs taken out, as the pieces between
/// them ([`fill::parts`](crate::correct::fill::parts) over its
/// whitespace-separated words: runs of three or more fill characters of any
/// family, spaces allowed between them), each piece one word or part of
/// one, with whether it is glued to the piece before it (the same word,
/// with only a fill run between: `US` and `CA` of `US...CA`). Nothing for a
/// text that is all fill.
fn without_fill(text: &str) -> Vec<(&str, bool)> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut previous: Option<usize> = None;
    fill::parts(&words)
        .into_iter()
        .filter(|p| !p.fill)
        .map(|p| {
            let glued = previous == Some(p.word());
            previous = Some(p.word());
            (&words[p.word()][p.start..p.end], glued)
        })
        .collect()
}

/// Whether every reading of a dispute differs from Vision's word `vision`
/// only in fill, *loosely*: with every fill run of each text taken out (any
/// family, any length, [`fill::parts`](crate::correct::fill::parts)), the
/// pieces of text that are left are the same, in order and byte for byte,
/// and are split into words the same way. So a leader against a rule
/// (`______` against `------`), a reader that leaves a leader out
/// (`Contents......` against `Contents`, `Contents...... ix` against
/// `Contents ix`, or nothing at all against `........`) or splits it off,
/// and runs of mixed families (`----===`) count; `Total.....100` against
/// `Total.....1000`, against `Total100` (a run is a boundary between
/// pieces) or against `Total 100` (the run joined the pieces into one word),
/// never does. Never fill only: a text that looks like a masked number (a
/// bullet, star or `#`, or `xx` in any case, [`MASK_GLYPHS`]), and a text
/// with an identifier's separator (`10---20`, as the correction's strict
/// rule has it). A reading of "nothing" counts only against a Vision word
/// that is all fill. Such a dispute is settled as Vision's word and never
/// asked ([`NotSent::FillOnly`](super::NotSent::FillOnly)); the
/// correction's votes and replacements are untouched (its own rule,
/// [`fill::differ_only_in_fill`](crate::correct::fill::differ_only_in_fill),
/// is the strict one).
#[must_use]
pub fn differ_only_in_fill_loosely(vision: &str, alternatives: &[Alternative]) -> bool {
    let has_fill = |t: &str| t.chars().any(fill::is_fill_char);
    let excluded = |t: &str| masked(t) || has_separator(t);
    if alternatives.is_empty()
        || excluded(vision)
        || !(has_fill(vision)
            || alternatives
                .iter()
                .flat_map(|a| &a.text)
                .any(|t| has_fill(t)))
    {
        return false;
    }
    let own = without_fill(vision);
    alternatives.iter().all(|a| match &a.text {
        Some(text) => !excluded(text) && without_fill(text) == own,
        None => own.is_empty(),
    })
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
