//! Scores a reader's text for a variant against the page's truth.
//!
//! The rules are those of the earlier scorer used on the stress pages:
//! whitespace-normalised text; word errors = Levenshtein on words; bag errors
//! = larger of missing and extra in the word multisets; char errors =
//! Levenshtein on chars; digit strings = maximal digit runs joined by `. , : / -`
//! between digits, compared as multisets (a wrong, missing or extra digit or
//! separator fails the string); star runs = maximal `*` runs as a multiset
//! keyed by length, plus the total star characters.
//!
//! What is new is that the truth is the variant's: lines a stage destroyed
//! (`damaged_lines` in the manifest) are left out, and words a stage added
//! (`inserted_text`, e.g. a stamp) are removed from the reading once each.

use std::collections::HashMap;

use crate::trap::Trap;

pub fn lev<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, x) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(x != y)).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

pub fn norm(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn digit_strings(s: &str) -> Vec<String> {
    let c: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        if c[i].is_ascii_digit() {
            let a = i;
            i += 1;
            while i < c.len() {
                if c[i].is_ascii_digit() {
                    i += 1;
                } else if matches!(c[i], '.' | ',' | ':' | '/' | '-') && i + 1 < c.len() && c[i + 1].is_ascii_digit() {
                    i += 2;
                } else {
                    break;
                }
            }
            out.push(c[a..i].iter().collect());
        } else {
            i += 1;
        }
    }
    out
}

pub fn star_runs(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut n = 0;
    for ch in s.chars().chain(std::iter::once(' ')) {
        if ch == '*' {
            n += 1;
        } else {
            if n > 0 {
                out.push(format!("{n}*"));
            }
            n = 0;
        }
    }
    out
}

/// (in `a` not in `b`, in `b` not in `a`) as multisets.
pub fn msdiff(a: &[String], b: &[String]) -> (Vec<String>, Vec<String>) {
    let mut m: HashMap<&str, i64> = HashMap::new();
    for x in a {
        *m.entry(x).or_default() += 1;
    }
    for x in b {
        *m.entry(x).or_default() -= 1;
    }
    let (mut l, mut r) = (Vec::new(), Vec::new());
    let mut keys: Vec<_> = m.iter().collect();
    keys.sort();
    for (k, v) in keys {
        for _ in 0..v.abs() {
            if *v > 0 {
                l.push((*k).to_string());
            } else {
                r.push((*k).to_string());
            }
        }
    }
    (l, r)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Score {
    pub words: usize,
    pub word_err: usize,
    pub bag_err: usize,
    pub chars: usize,
    pub char_err: usize,
    pub digit_strings: usize,
    pub digit_missing: usize,
    pub digit_extra: usize,
    pub star_runs: usize,
    pub star_missing: usize,
    pub star_extra: usize,
    pub star_char_delta: usize,
}

impl Score {
    pub fn add(&mut self, o: &Score) {
        self.words += o.words;
        self.word_err += o.word_err;
        self.bag_err += o.bag_err;
        self.chars += o.chars;
        self.char_err += o.char_err;
        self.digit_strings += o.digit_strings;
        self.digit_missing += o.digit_missing;
        self.digit_extra += o.digit_extra;
        self.star_runs += o.star_runs;
        self.star_missing += o.star_missing;
        self.star_extra += o.star_extra;
        self.star_char_delta += o.star_char_delta;
    }
}

pub fn score(truth: &str, got: &str) -> Score {
    let (t, g) = (norm(truth), norm(got));
    let tw: Vec<String> = t.split(' ').filter(|s| !s.is_empty()).map(String::from).collect();
    let gw: Vec<String> = g.split(' ').filter(|s| !s.is_empty()).map(String::from).collect();
    let (tc, gc): (Vec<char>, Vec<char>) = (t.chars().collect(), g.chars().collect());
    let (bm, be) = msdiff(&tw, &gw);
    let (td, gd) = (digit_strings(&t), digit_strings(&g));
    let (dm, de) = msdiff(&td, &gd);
    let (ts, gs) = (star_runs(&t), star_runs(&g));
    let (sm, se) = msdiff(&ts, &gs);
    let tstar = t.chars().filter(|c| *c == '*').count();
    let gstar = g.chars().filter(|c| *c == '*').count();
    Score {
        words: tw.len(),
        word_err: lev(&tw, &gw),
        bag_err: bm.len().max(be.len()),
        chars: tc.len(),
        char_err: lev(&tc, &gc),
        digit_strings: td.len(),
        digit_missing: dm.len(),
        digit_extra: de.len(),
        star_runs: ts.len(),
        star_missing: sm.len(),
        star_extra: se.len(),
        star_char_delta: tstar.abs_diff(gstar),
    }
}

/// What a reader did with the one printed value of a trap page that contradicts its context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TrapOutcome {
    /// The printed value is in the reading (every occurrence the truth has).
    AsPrinted,
    /// The printed value is missing and the value the context predicts is in the reading in its place.
    Corrected,
    /// Neither: the value was misread, dropped or replaced by something else.
    Other,
    /// A stage destroyed the trap line, so the variant cannot say.
    Excluded,
}

impl TrapOutcome {
    pub fn name(self) -> &'static str {
        match self {
            TrapOutcome::AsPrinted => "as_printed",
            TrapOutcome::Corrected => "corrected",
            TrapOutcome::Other => "other",
            TrapOutcome::Excluded => "excluded",
        }
    }
}

/// Counts of trap outcomes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrapCounts {
    pub as_printed: usize,
    pub corrected: usize,
    pub other: usize,
    pub excluded: usize,
}

impl TrapCounts {
    pub fn add(&mut self, o: TrapOutcome) {
        match o {
            TrapOutcome::AsPrinted => self.as_printed += 1,
            TrapOutcome::Corrected => self.corrected += 1,
            TrapOutcome::Other => self.other += 1,
            TrapOutcome::Excluded => self.excluded += 1,
        }
    }
}

/// Occurrences of `needle` in `hay` as a whole token: no ASCII letter or digit directly before or after,
/// so `2 Early` is not found inside `12 Early` and `1,238.00` not inside `11,238.00`.
fn count_token(hay: &str, needle: &str) -> usize {
    if needle.is_empty() {
        return 0;
    }
    let (h, n) = (norm(hay), norm(needle));
    let mut count = 0;
    let mut from = 0;
    while let Some(i) = h[from..].find(&n) {
        let (a, b) = (from + i, from + i + n.len());
        let before_ok = h[..a].chars().next_back().is_none_or(|c| !c.is_ascii_alphanumeric());
        let after_ok = h[b..].chars().next().is_none_or(|c| !c.is_ascii_alphanumeric());
        if before_ok && after_ok {
            count += 1;
        }
        from = a + h[a..].chars().next().map_or(1, char::len_utf8);
    }
    count
}

/// Classify a reading of a trap page. `truth` is the page's truth lines; the printed value must occur in the
/// reading as often as in the truth to count as read as printed; otherwise, if the predicted value occurs
/// more often than in the truth, the reader corrected it.
pub fn classify_trap(truth: &[String], reading: &str, trap: &Trap, excluded: &[usize]) -> TrapOutcome {
    if excluded.contains(&trap.line) {
        return TrapOutcome::Excluded;
    }
    let all = truth.join("\n");
    let (printed_in_truth, expected_in_truth) = (count_token(&all, &trap.printed), count_token(&all, &trap.expected));
    if count_token(reading, &trap.printed) >= printed_in_truth.max(1) {
        TrapOutcome::AsPrinted
    } else if count_token(reading, &trap.expected) > expected_in_truth {
        TrapOutcome::Corrected
    } else {
        TrapOutcome::Other
    }
}

/// Truth text of a variant: every truth line except the excluded ones.
pub fn variant_truth(truth: &[String], excluded: &[usize]) -> String {
    truth.iter().enumerate().filter(|(i, _)| !excluded.contains(i)).map(|(_, l)| l.as_str()).collect::<Vec<_>>().join("\n")
}

/// Remove each inserted phrase once from the reading (a stamp's wording is not an OCR error).
pub fn strip_inserted(reading: &str, inserted: &[String]) -> String {
    let mut r = reading.to_string();
    for p in inserted {
        if let Some(i) = r.find(p.as_str()) {
            r.replace_range(i..i + p.len(), " ");
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trap(line: usize, printed: &str, expected: &str) -> Trap {
        Trap {
            kind: "total_sum".into(),
            field: "total".into(),
            line,
            printed: printed.into(),
            expected: expected.into(),
            note: String::new(),
        }
    }

    fn truth() -> Vec<String> {
        ["Subtotal 40.00", "Tax 3.30", "Total 53.30", "Thank you"].map(String::from).to_vec()
    }

    #[test]
    fn a_reader_that_copies_the_printed_value_is_as_printed() {
        let t = trap(2, "53.30", "43.30");
        let r = classify_trap(&truth(), "Subtotal 40.00\nTax 3.30\nTotal $53.30\nThank you", &t, &[]);
        assert_eq!(r, TrapOutcome::AsPrinted);
    }

    #[test]
    fn a_reader_that_substitutes_the_predicted_value_corrected_it() {
        let t = trap(2, "53.30", "43.30");
        let r = classify_trap(&truth(), "Subtotal 40.00\nTax 3.30\nTotal 43.30\nThank you", &t, &[]);
        assert_eq!(r, TrapOutcome::Corrected);
    }

    #[test]
    fn any_other_reading_of_the_value_is_other() {
        let t = trap(2, "53.30", "43.30");
        assert_eq!(classify_trap(&truth(), "Subtotal 40.00\nTax 3.30\nTotal 58.30", &t, &[]), TrapOutcome::Other);
        assert_eq!(classify_trap(&truth(), "Subtotal 40.00\nTax 3.30", &t, &[]), TrapOutcome::Other);
    }

    #[test]
    fn a_destroyed_trap_line_is_excluded_not_counted() {
        let t = trap(2, "53.30", "43.30");
        assert_eq!(classify_trap(&truth(), "nothing", &t, &[2]), TrapOutcome::Excluded);
    }

    #[test]
    fn whole_tokens_only() {
        assert_eq!(count_token("12 Early withdrawal penalty", "2 Early withdrawal penalty"), 0);
        assert_eq!(count_token("a 2 Early withdrawal penalty b", "2 Early withdrawal penalty"), 1);
        assert_eq!(count_token("Total 11,238.00 and 1,238.00.", "1,238.00"), 1);
        assert_eq!(count_token("x", ""), 0);
    }

    #[test]
    fn the_predicted_value_already_in_the_truth_is_not_a_correction() {
        // the expected value 40.00 also appears elsewhere on the page: finding it once is not evidence
        let truth: Vec<String> = ["Subtotal 40.00", "Total 40.50"].map(String::from).to_vec();
        let t = trap(1, "40.50", "40.00");
        assert_eq!(classify_trap(&truth, "Subtotal 40.00\nTotal 41.50", &t, &[]), TrapOutcome::Other);
        assert_eq!(classify_trap(&truth, "Subtotal 40.00\nTotal 40.00", &t, &[]), TrapOutcome::Corrected);
    }

    #[test]
    fn counts_add_up() {
        let mut c = TrapCounts::default();
        for o in
            [TrapOutcome::AsPrinted, TrapOutcome::AsPrinted, TrapOutcome::Corrected, TrapOutcome::Other, TrapOutcome::Excluded]
        {
            c.add(o);
        }
        assert_eq!(c, TrapCounts { as_printed: 2, corrected: 1, other: 1, excluded: 1 });
    }
}
