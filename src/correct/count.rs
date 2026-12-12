//! Count differences: two texts that differ only in how many times a
//! character repeats.
//!
//! Readers miscount runs of one character: `***-**-5336` for
//! `***-***-5336`, `10000` for `1000`, `...` for `....`, and two of them
//! can agree on the same wrong count. Agreement is therefore no evidence
//! about a count, and a word whose readings differ from Vision's, or from
//! each other, in a count is never replaced automatically (see the module
//! docs of [`correct`](super), "Decision rules").
//!
//! # The relation
//!
//! Two texts *differ in count* when they are different and become equal once
//! every maximal run of one repeated character is collapsed to a single
//! character ([`differ_in_count`]). Texts are compared as the rest of the
//! correction compares them: surrounding whitespace trimmed, case and
//! everything else kept, character by Unicode scalar value, no normalization.
//! So `***-**-5336`/`***-***-5336`, `1000`/`10000`, `....`/`...`,
//! `XXXX1234`/`XXX1234` and `aaa`/`aa` differ in count, and `Helo`/`Hello`
//! does too (a doubled letter is a run of two). `100`/`101`, `10`/`01`,
//! `abc`/`abd` and two equal texts do not.
//!
//! The relation knows nothing of fill runs. A reading's word that [differs
//! from Vision's only in fill](super::fill::differ_only_in_fill)
//! (`Total.....100` against `Total...100`) votes `Same` (module docs of
//! [`correct`](super), "Comparison rules"), so its leader's length never
//! makes a count dispute; two readings' texts that differ from Vision's in
//! more than fill are compared as here, a leader's length included.
//!
//! Only runs of one character count. A repeated group of several characters
//! is not a run: `*-*-*` and `*-*-*-*` do not differ in count (no character
//! repeats next to itself), and are compared as any two texts are. A run that
//! is split over several words (`. . .`, `* * *`) is not a run either: the
//! reading's words are aligned with Vision's one by one, so an extra or
//! missing word of such a run is an insertion (never placed) or a `Missing`
//! vote (a dispute, never a replacement), as for any word. When a count
//! difference changes the number of words (Vision `* * *` as three words, a
//! reading `****` as one), the alignment pairs the reading's word with one of
//! Vision's, which differs from it in count (`*` and `****`) and is a count
//! dispute; Vision's other words of the run get `Missing` votes and are
//! ordinary disputes; and a reading that spreads a run over more words than
//! Vision has leaves its extra words as insertions, which no candidate lists.

/// Whether `a` and `b` differ only in the length of runs of one repeated
/// character (see the module docs): they are different after trimming
/// surrounding whitespace, and equal once every maximal run of one character
/// is collapsed to one character. Allocates nothing.
#[must_use]
pub fn differ_in_count(a: &str, b: &str) -> bool {
    let (a, b) = (a.trim(), b.trim());
    a != b && collapsed(a).eq(collapsed(b))
}

/// Whether any two of `texts` [`differ_in_count`]. Compares every pair, so it
/// is for the few texts of one word.
#[must_use]
pub fn has_count_difference<'a, I>(texts: I) -> bool
where
    I: IntoIterator<Item = &'a str>,
    I::IntoIter: Clone,
{
    let texts = texts.into_iter();
    texts
        .clone()
        .enumerate()
        .any(|(i, a)| texts.clone().skip(i + 1).any(|b| differ_in_count(a, b)))
}

/// Orders texts by their collapsed form (surrounding whitespace trimmed,
/// every maximal run of one character collapsed to one): two texts compare
/// equal exactly when they are equal after trimming or [`differ_in_count`].
/// Allocates nothing.
pub(crate) fn cmp_collapsed(a: &str, b: &str) -> std::cmp::Ordering {
    collapsed(a.trim()).cmp(collapsed(b.trim()))
}

/// The maximal runs of one character in `text`, in order, as `(character,
/// length)`: `1000` is `('1', 1), ('0', 3)`. The tiebreaker spells a
/// candidate of a count dispute out with them.
pub fn runs(text: &str) -> impl Iterator<Item = (char, usize)> + '_ {
    let mut chars = text.chars().peekable();
    std::iter::from_fn(move || {
        let c = chars.next()?;
        let mut length = 1;
        while chars.next_if_eq(&c).is_some() {
            length += 1;
        }
        Some((c, length))
    })
}

/// `text` with every maximal run of one character collapsed to one.
fn collapsed(text: &str) -> impl Iterator<Item = char> + '_ {
    runs(text).map(|(c, _)| c)
}
