//! Fill runs: leader dots, the underscores of a form blank, a ruled line.
//!
//! The correction uses one thing from this module, [`differ_only_in_fill`]:
//! a reading's word that differs from Vision's word only in the length or
//! the characters of a fill run is a `Same` vote (module docs of
//! [`correct`](super), "Comparison rules"). Nothing is ever split, dropped,
//! rewritten or deleted because of fill. The rest of the module (the run
//! definition over words, [`parts`], [`is_fill`]) is the tokenisation the
//! tiebreaker's candidates, the missed-text check and `tools/panel` use; the
//! correction does not use it.
//!
//! # Fill characters
//!
//! The fill characters, listed explicitly ([`weight`], [`family`]), in five
//! families:
//!
//! - dots and leaders: `.` `·` `․` `‧` `．`, and `‥` (two) and `…` `⋯`
//!   (three);
//! - underscores: `_` `‗` `＿` `﹍` `﹎` `﹏`;
//! - dashes and rules: `-` `‐` `‑` `‒` `–` `—` `―` `−` `﹘` `﹣` `－` `‾`,
//!   `⸺` (two) and `⸻` (three), and every box-drawing character (U+2500
//!   to U+257F);
//! - `=` `＝`;
//! - `~` `～`.
//!
//! Not fill: bullets (`•` `●` `∙`, which mask digits: `••••1234`), stars
//! `*`, `#`, `x`/`X`, digits, letters and anything else, so a masked number
//! (`***-**-0418`, `XXXX1234`, `••••1234`) keeps every character, and its
//! counts stay disputed ([`super::count`]).
//!
//! # The correction's rule: differing only in fill
//!
//! Within one word (trimmed), a *fill run* for [`differ_only_in_fill`] is a
//! maximal stretch of fill characters of one family, standing for three or
//! more ([`MIN_WEIGHT`]; `…` stands for three, `‥` for two), where a full
//! stop `.` or a hyphen `-` belongs to a stretch only if every character of
//! it is that same character: `end.` before `_____` keeps its full stop, and
//! `-` before `———` or `…` after `.` starts a stretch of its own. A stretch
//! of dashes that stands for fewer than five, with a letter or digit right
//! before **and** right after it (`A---B`, `12----34`), is a separator in an
//! identifier, not a fill run. The text outside the runs is the word's
//! *segments*. Two words *differ only in fill* when they are different and
//! both have at least one run, the same number of them, each pair of the
//! same family (any length, any characters of the family), and the segments
//! before, between and after the runs pairwise byte-identical: no trimming
//! of a segment's edges and no punctuation equivalence. So `Total.....100`
//! and `Total...100`, `wait...` and `wait\u{2026}`, `Name:____` and
//! `Name:__________`, `........` and `...` differ only in fill, while `..`
//! and `.....` (two dots are no run), `wait...` and `wait`, `end.____` and
//! `end____`, `Total.....100` and `Total.....1000`, `......` and `______`
//! (dots against underscores), `A---B` and `A----B` (separators) and
//! `••••1234` and `•••1234` (bullets) do not.
//!
//! # Runs over words (the panel's tokenisation)
//!
//! [`parts`] takes words as joined by single spaces and finds maximal runs
//! of fill characters of any family, single spaces allowed between them,
//! standing for three or more: a run may be a whole word (`........`,
//! `______`), glued to a word or two (`Contents.........1`, `Name:______`),
//! spread over several words (`. . . . .`), or the three dots of an
//! ellipsis in prose (`wait...`); a full stop glued to a word joins a run
//! that follows it after a space (`Contents. ......` is `Contents` and one
//! run). A text part lies within one word; a fill run can span words. A text
//! part records whether a fill run is right before or after it
//! ([`Part::fill_before`], [`Part::fill_after`]), with at most one space
//! between.

use std::borrow::Cow;
use std::ops::Range;

/// The weight a fill run needs: the characters of `...`.
pub const MIN_WEIGHT: usize = 3;

/// A stretch of dashes standing for fewer than this, between a letter or
/// digit on each side, is a separator in an identifier (`A---B`), not a fill
/// run, for [`differ_only_in_fill`].
pub const MIN_SEPARATED_DASHES: usize = 5;

/// The family of a fill character (module docs): runs of different families
/// never differ only in fill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Dots and leaders.
    Dots,
    /// Underscores.
    Underscores,
    /// Dashes, rules and box drawing.
    Dashes,
    /// Equals signs.
    Equals,
    /// Tildes.
    Tildes,
}

/// The family of fill character `c`; `None` if it is no fill character (see
/// the module docs for the list).
#[must_use]
pub const fn family(c: char) -> Option<Family> {
    match c {
        '.' | '\u{00b7}' | '\u{2024}' | '\u{2027}' | '\u{ff0e}' | '\u{2025}' | '\u{2026}'
        | '\u{22ef}' => Some(Family::Dots),
        '_' | '\u{2017}' | '\u{ff3f}' | '\u{fe4d}'..='\u{fe4f}' => Some(Family::Underscores),
        '-'
        | '\u{2010}'..='\u{2015}'
        | '\u{2212}'
        | '\u{fe58}'
        | '\u{fe63}'
        | '\u{ff0d}'
        | '\u{203e}'
        | '\u{2e3a}'
        | '\u{2e3b}'
        | '\u{2500}'..='\u{257f}' => Some(Family::Dashes),
        '=' | '\u{ff1d}' => Some(Family::Equals),
        '~' | '\u{ff5e}' => Some(Family::Tildes),
        _ => None,
    }
}

/// How many fill characters `c` stands for; 0 if it is no fill character
/// (see the module docs for the list).
#[must_use]
pub const fn weight(c: char) -> usize {
    match c {
        '\u{2025}' | '\u{2e3a}' => 2,
        '\u{2026}' | '\u{22ef}' | '\u{2e3b}' => 3,
        _ if family(c).is_some() => 1,
        _ => 0,
    }
}

/// Whether `c` is a fill character.
#[must_use]
pub const fn is_fill_char(c: char) -> bool {
    family(c).is_some()
}

/// The next fill run of [`differ_only_in_fill`] (module docs) in `text` at
/// or after byte `from`, which must be a character boundary right after a
/// run or 0: its byte range and family.
fn next_run(text: &str, from: usize) -> Option<(Range<usize>, Family)> {
    // `.` and `-` belong to a stretch only of themselves.
    let plain = |c: char| c == '.' || c == '-';
    let mut before = text[..from].chars().next_back();
    let mut at = from;
    while let Some(c) = text[at..].chars().next() {
        let Some(f) = family(c) else {
            before = Some(c);
            at += c.len_utf8();
            continue;
        };
        let start = at;
        let (mut end, mut total, mut last) = (at + c.len_utf8(), weight(c), c);
        for d in text[end..].chars() {
            if family(d) != Some(f) || (d != last && (plain(d) || plain(last))) {
                break;
            }
            total += weight(d);
            end += d.len_utf8();
            last = d;
        }
        let after = text[end..].chars().next();
        let separator = f == Family::Dashes
            && total < MIN_SEPARATED_DASHES
            && before.is_some_and(char::is_alphanumeric)
            && after.is_some_and(char::is_alphanumeric);
        if total >= MIN_WEIGHT && !separator {
            return Some((start..end, f));
        }
        before = Some(last);
        at = end;
    }
    None
}

/// Whether `a` and `b` (each trimmed) are different texts that differ only
/// in fill (module docs, "The correction's rule"): both have one or more
/// fill runs, as many, pairwise of the same family, and byte-identical text
/// before, between and after them. Allocates nothing; linear in the texts.
#[must_use]
pub fn differ_only_in_fill(a: &str, b: &str) -> bool {
    let (a, b) = (a.trim(), b.trim());
    if a == b || !a.chars().any(is_fill_char) || !b.chars().any(is_fill_char) {
        return false;
    }
    let (mut i, mut j, mut runs) = (0, 0, 0_usize);
    loop {
        match (next_run(a, i), next_run(b, j)) {
            (None, None) => return runs > 0 && a[i..] == b[j..],
            (Some((ra, fa)), Some((rb, fb))) => {
                if fa != fb || a[i..ra.start] != b[j..rb.start] {
                    return false;
                }
                runs += 1;
                (i, j) = (ra.end, rb.end);
            }
            _ => return false,
        }
    }
}

/// One part of a sequence of words ([`parts`]): a fill run or a stretch of
/// text between fill runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    /// A fill run (else text).
    pub fill: bool,
    /// The words it starts and ends in (the same word for a text part).
    pub words: Range<usize>,
    /// Its first byte in the first word.
    pub start: usize,
    /// One past its last byte in the last word.
    pub end: usize,
    /// A text part with a fill run right before it (at most one space
    /// between). Always `false` for a fill run.
    pub fill_before: bool,
    /// A text part with a fill run right after it. Always `false` for a fill
    /// run.
    pub fill_after: bool,
}

impl Part {
    /// The word it starts in.
    #[must_use]
    pub fn word(&self) -> usize {
        self.words.start
    }

    /// Its text: a text part's slice of its word, a fill run's characters
    /// with its words joined by single spaces.
    #[must_use]
    pub fn text<'a, S: AsRef<str>>(&self, words: &'a [S]) -> Cow<'a, str> {
        let (first, last) = (self.words.start, self.words.end - 1);
        if first == last {
            return Cow::Borrowed(&words[first].as_ref()[self.start..self.end]);
        }
        let mut out = words[first].as_ref()[self.start..].to_owned();
        for w in &words[first + 1..last] {
            out.push(' ');
            out.push_str(w.as_ref());
        }
        out.push(' ');
        out.push_str(&words[last].as_ref()[..self.end]);
        Cow::Owned(out)
    }
}

/// The fill runs and the text between them of `words` taken as joined by
/// single spaces, in order (module docs, "Runs over words"). Every
/// character of every word is in exactly one part, except the spaces inside
/// a fill run that a word's own whitespace makes. A word with no fill run is
/// one text part, the whole word; a word wholly inside a fill run has no
/// text part. Linear in the characters. Used by the tiebreaker and the panel,
/// not by the correction.
#[must_use]
pub fn parts<S: AsRef<str>>(words: &[S]) -> Vec<Part> {
    // Every character as (word, byte offset, char), with a virtual space
    // (word `usize::MAX`) between words.
    let mut chars: Vec<(usize, usize, char)> = Vec::new();
    for (w, word) in words.iter().enumerate() {
        if w > 0 {
            chars.push((usize::MAX, 0, ' '));
        }
        chars.extend(word.as_ref().char_indices().map(|(at, c)| (w, at, c)));
    }
    // The fill runs, as ranges of `chars`.
    let mut runs: Vec<Range<usize>> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let w0 = weight(chars[i].2);
        if w0 == 0 {
            i += 1;
            continue;
        }
        let (mut total, mut last, mut j) = (w0, i, i + 1);
        while j < chars.len() {
            let w = weight(chars[j].2);
            if w > 0 {
                total += w;
                last = j;
                j += 1;
            } else if chars[j].2.is_whitespace()
                && chars.get(j + 1).is_some_and(|c| is_fill_char(c.2))
            {
                j += 1;
            } else {
                break;
            }
        }
        if total >= MIN_WEIGHT {
            runs.push(i..last + 1);
        }
        i = last + 1;
    }
    let end_of = |k: usize| {
        let (w, at, c) = chars[k];
        (w, at + c.len_utf8())
    };
    let mut out = Vec::new();
    // Text parts: maximal stretches of one word's characters outside runs.
    let mut run = 0;
    let mut k = 0;
    let mut previous_fill_end: Option<usize> = None;
    while k < chars.len() {
        if run < runs.len() && runs[run].start == k {
            let r = runs[run].clone();
            let (first, start) = (chars[r.start].0, chars[r.start].1);
            let (last, end) = end_of(r.end - 1);
            out.push(Part {
                fill: true,
                words: first..last + 1,
                start,
                end,
                fill_before: false,
                fill_after: false,
            });
            previous_fill_end = Some(r.end);
            k = r.end;
            run += 1;
            continue;
        }
        let (w, start, _) = chars[k];
        if w == usize::MAX {
            k += 1;
            continue;
        }
        let from = k;
        while k < chars.len() && chars[k].0 == w && !(run < runs.len() && runs[run].start == k) {
            k += 1;
        }
        let (_, end) = end_of(k - 1);
        // A run right before: it ends at `from`, or one space before it.
        let fill_before = previous_fill_end
            .is_some_and(|e| e == from || (e + 1 == from && chars[e].2.is_whitespace()));
        // A run right after: it starts at `k`, or one space after it.
        let next = runs.get(run).map(|r| r.start);
        let fill_after = next.is_some_and(|s| {
            s == k || (s == k + 1 && chars.get(k).is_some_and(|c| c.2.is_whitespace()))
        });
        out.push(Part {
            fill: false,
            words: w..w + 1,
            start,
            end,
            fill_before,
            fill_after,
        });
    }
    out
}

/// Whether `words` hold a fill run ([`parts`]). Allocates nothing for words
/// with no fill character.
#[must_use]
pub fn has_fill<S: AsRef<str>>(words: &[S]) -> bool {
    words.iter().any(|w| w.as_ref().chars().any(is_fill_char))
        && parts(words).iter().any(|p| p.fill)
}

/// Whether `text` (surrounding whitespace aside) is one fill run of
/// [`parts`] and nothing else: `......`, `___`, `. . . .`, `—·—·—`.
#[must_use]
pub fn is_fill(text: &str) -> bool {
    let text = text.trim();
    if text.is_empty() || !text.chars().all(|c| is_fill_char(c) || c == ' ') {
        return false;
    }
    let parts = parts(&[text]);
    parts.len() == 1 && parts[0].fill
}

/// The byte ranges of the fill runs of [`parts`] in `text`, a word or
/// several joined by spaces.
#[must_use]
pub fn runs(text: &str) -> Vec<Range<usize>> {
    parts(&[text])
        .into_iter()
        .filter(|p| p.fill)
        .map(|p| p.start..p.end)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(words: &[&str]) -> Vec<(bool, String, bool, bool)> {
        parts(words)
            .iter()
            .map(|p| {
                (
                    p.fill,
                    p.text(words).into_owned(),
                    p.fill_before,
                    p.fill_after,
                )
            })
            .collect()
    }

    #[test]
    fn every_fill_character_has_one_family_and_a_weight() {
        for c in (0..=0x10_ffff).filter_map(char::from_u32) {
            assert_eq!(family(c).is_some(), weight(c) > 0, "{c:?}");
        }
        // Bullets mask digits: never fill.
        for c in ['\u{2022}', '\u{25cf}', '\u{2219}', '*', '#', 'x', 'X', '0'] {
            assert_eq!(family(c), None, "{c:?}");
        }
        assert_eq!(family('\u{00b7}'), Some(Family::Dots));
        assert_eq!(family('\u{2026}'), Some(Family::Dots));
        assert_eq!(family('\u{2500}'), Some(Family::Dashes));
        assert_eq!(family('\u{2014}'), Some(Family::Dashes));
    }

    #[test]
    fn fill_runs_are_three_or_more_fill_characters_and_masks_are_not() {
        for t in [
            "...",
            "......",
            "___",
            "---",
            "-_-",
            "\u{2026}",
            "\u{2500}\u{2500}\u{2500}",
            "._.",
            "\u{2014}\u{2014}\u{2014}",
            ". . . .",
            "_ _ _",
            "===",
            "~~~",
            "\u{00b7}\u{2025}",
        ] {
            assert!(is_fill(t), "{t:?}");
        }
        for t in [
            "__",
            "--",
            "..",
            ". .",
            "\u{2026}x",
            "***-**-1234",
            "***",
            "###",
            "XXX",
            "xxx",
            "123",
            "1___",
            "",
            "-1-",
            "A...",
            ".  . .",
            // Bullets mask digits.
            "\u{2022}\u{2022}\u{2022}",
            "\u{2219}\u{2219}\u{2219}",
            "\u{25cf}\u{25cf}\u{25cf}",
        ] {
            assert!(!is_fill(t), "{t:?}");
        }
        assert!(!has_fill(&["Card", "\u{2022}\u{2022}\u{2022}\u{2022}1234"]));
    }

    #[test]
    fn a_glued_leader_splits_its_word_into_text_and_fill() {
        assert_eq!(
            texts(&["Contents.........1"]),
            [
                (false, "Contents".into(), false, true),
                (true, ".........".into(), false, false),
                (false, "1".into(), true, false),
            ]
        );
        assert_eq!(
            texts(&["Name:______"]),
            [
                (false, "Name:".into(), false, true),
                (true, "______".into(), false, false)
            ]
        );
        // Several runs in one word, mixed fill characters.
        assert_eq!(
            texts(&["a.-.b___c"]),
            [
                (false, "a".into(), false, true),
                (true, ".-.".into(), false, false),
                (false, "b".into(), true, true),
                (true, "___".into(), false, false),
                (false, "c".into(), true, false),
            ]
        );
    }

    #[test]
    fn spaced_leaders_are_one_run_over_several_words() {
        let words = ["Contents.", ".", ".", ".", "1"];
        let p = parts(&words);
        assert_eq!(p.len(), 3);
        assert_eq!((p[0].fill, p[0].text(&words).as_ref()), (false, "Contents"));
        assert!(p[0].fill_after);
        assert_eq!(
            (p[1].fill, p[1].words.clone(), p[1].text(&words).as_ref()),
            (true, 0..4, ". . . .")
        );
        assert_eq!((p[2].fill, p[2].word(), p[2].fill_before), (false, 4, true));
        // Two dots alone are no run, and their words stay text.
        assert_eq!(
            texts(&["a", ".", ".", "b"]).iter().filter(|p| p.0).count(),
            0
        );
        // A word with no fill run is one part, the whole word.
        assert_eq!(
            texts(&["***-**-0418"]),
            [(false, "***-**-0418".into(), false, false)]
        );
        assert!(!has_fill(&["***-**-0418", "..", "x"]));
        assert!(has_fill(&["wait..."]));
    }

    /// `differ_only_in_fill` both ways round.
    fn only_fill(a: &str, b: &str) -> bool {
        let (x, y) = (differ_only_in_fill(a, b), differ_only_in_fill(b, a));
        assert_eq!(x, y, "{a:?} {b:?} not symmetric");
        x
    }

    #[test]
    fn texts_that_differ_only_in_a_fill_run_s_length_or_characters() {
        for (a, b) in [
            ("Total.....100", "Total...100"),
            ("Total.....100", "Total\u{2026}100"),
            ("Total.....100", "Total\u{00b7}\u{00b7}\u{00b7}100"),
            ("........", "..."),
            ("\u{2026}", "....."),
            ("Name:____", "Name:__________"),
            ("Name:____", "Name:\u{ff3f}\u{ff3f}\u{ff3f}"),
            ("----------", "\u{2500}\u{2500}\u{2500}"),
            ("A-----B", "A------B"),
            ("\u{2014}\u{2014}\u{2014}", "---"),
            ("=====", "==="),
            ("~~~", "~~~~~~"),
            // An ellipsis in prose.
            ("wait...", "wait....."),
            ("wait...", "wait\u{2026}"),
            // Two runs.
            ("a...b___c", "a.....b______c"),
            // Surrounding whitespace is not part of the text.
            (" x... ", "x....."),
        ] {
            assert!(only_fill(a, b), "{a:?} {b:?}");
        }
    }

    #[test]
    fn anything_else_is_a_difference_as_before() {
        for (a, b) in [
            // Equal texts do not differ.
            ("Total.....100", "Total.....100"),
            // Two dots are no run.
            ("..", "....."),
            ("x..", "x....."),
            // A run against none.
            ("wait...", "wait"),
            ("Total.....100", "Total100"),
            ("Total.....100", "Total 100"),
            // Text outside the runs differs.
            ("Total.....100", "Total.....1000"),
            ("Total.....100", "Totol.....100"),
            ("Total.....12", "Total......12."),
            // A full stop before another family's run is text.
            ("end._____", "end_____"),
            ("end.\u{2026}", "end..."),
            // A minus sign or hyphen beside a leader is text.
            ("Balance...-5", "Balance...5"),
            (
                "Balance\u{2014}\u{2014}\u{2014}-5",
                "Balance\u{2014}\u{2014}\u{2014}5",
            ),
            // A decimal point after a leader of another character.
            ("Total\u{2026}.50", "Total\u{2026}50"),
            // Families differ.
            ("Total.....100", "Total_____100"),
            ("......", "______"),
            ("=====", "-----"),
            ("~~~", "==="),
            // Separators in identifiers.
            ("A---B", "A----B"),
            ("A---12", "A----12"),
            ("12--34", "12---34"),
            // Bullets mask digits.
            (
                "\u{2022}\u{2022}\u{2022}\u{2022}1234",
                "\u{2022}\u{2022}\u{2022}1234",
            ),
            (
                "\u{2219}\u{2219}\u{2219}1234",
                "\u{2219}\u{2219}\u{2219}\u{2219}1234",
            ),
            // Stars and masks.
            ("***-**-0418", "***-***-0418"),
            ("XXXX1234", "XXX1234"),
            // Mixed families in one stretch are two stretches.
            ("-.-.-", "-----"),
            // Different numbers of runs.
            ("a...b...c", "a...bc"),
        ] {
            assert!(!only_fill(a, b), "{a:?} {b:?}");
        }
        // A separator of five or more dashes is a rule.
        assert!(only_fill("A-----B", "A---------B"));
        // A dash run with a letter on one side only is a run.
        assert!(only_fill("A---", "A-----"));
        // A dot run needs no such exception.
        assert!(only_fill("1...2", "1.....2"));
    }
}
