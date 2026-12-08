//! Scores a reader's text for a variant against the page's truth.
//!
//! The rules are those of the earlier scorer used on the stress pages: the
//! words of truth and reading (markup taken out, see [`crate::markup`]);
//! word errors = Levenshtein on words; bag errors = larger of missing and
//! extra in the word multisets (the order-free measure, for readers that
//! order text differently); char errors = Levenshtein on the words joined by
//! single spaces; digit strings = maximal digit runs joined by `. , : / -`
//! between digits, compared as multisets (a wrong, missing or extra digit or
//! separator fails the string); star runs = maximal `*` runs as a multiset
//! keyed by length, plus the total star characters.
//!
//! The truth is the variant's: lines a stage destroyed (`damaged_lines` in
//! the manifest) are left out of it. A reader must not be charged for text it
//! managed to read there, nor for the words a stage added (`inserted_text`,
//! e.g. a stamp): [`score_variant`] takes such a phrase out of the reading
//! at the one place where doing so lowers the error most, and only if it
//! lowers it. Per-variant counts are held to what they are an error of
//! ([`Score::capped`]) before they are summed, so one reading that ran away
//! cannot weigh more than a variant's whole text.

use std::collections::HashMap;

use crate::markup::words;
use crate::trap::Trap;

/// A reading is a runaway when it has more than this many times the truth's words (and [`RUNAWAY_SLACK`] more).
pub const RUNAWAY_FACTOR: usize = 3;
/// A reading of a short page is not called a runaway for fewer than this many words beyond the truth's.
pub const RUNAWAY_SLACK: usize = 30;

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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Score {
    pub words: usize,
    /// Words of the reading that were compared (after inserted and damaged-line words were taken out).
    pub read_words: usize,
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
        self.read_words += o.read_words;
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

    /// Digit strings that fail: the larger of the missing and the extra ones (a misread string is one of each).
    pub fn digit_fail(&self) -> usize {
        self.digit_missing.max(self.digit_extra)
    }

    /// Star runs that fail: the larger of the missing and the extra ones.
    pub fn star_fail(&self) -> usize {
        self.star_missing.max(self.star_extra)
    }

    /// Every error held to the number it is an error of, so that a reading with a flood of extra words, digit
    /// strings or stars counts as at worst a total loss of the variant's text: word and bag errors at the truth's
    /// words, char errors at its chars, digit and star counts at its digit strings and star runs.
    pub fn capped(&self) -> Score {
        Score {
            word_err: self.word_err.min(self.words),
            bag_err: self.bag_err.min(self.words),
            char_err: self.char_err.min(self.chars),
            digit_missing: self.digit_missing.min(self.digit_strings),
            digit_extra: self.digit_extra.min(self.digit_strings),
            star_missing: self.star_missing.min(self.star_runs),
            star_extra: self.star_extra.min(self.star_runs),
            ..*self
        }
    }

    /// The reading has more than [`RUNAWAY_FACTOR`] times the truth's words and [`RUNAWAY_SLACK`] more than it.
    pub fn runaway(&self) -> bool {
        self.read_words > RUNAWAY_FACTOR * self.words && self.read_words > self.words + RUNAWAY_SLACK
    }
}

/// Score a reading's text against a truth text: both are reduced to their words first ([`words`]).
pub fn score(truth: &str, got: &str) -> Score {
    score_words(&words(truth), &words(got))
}

/// Score a reading's words against the truth's words.
pub fn score_words(tw: &[String], gw: &[String]) -> Score {
    let (t, g) = (tw.join(" "), gw.join(" "));
    let (tc, gc): (Vec<char>, Vec<char>) = (t.chars().collect(), g.chars().collect());
    let (bm, be) = msdiff(tw, gw);
    let (td, gd) = (digit_strings(&t), digit_strings(&g));
    let (dm, de) = msdiff(&td, &gd);
    let (ts, gs) = (star_runs(&t), star_runs(&g));
    let (sm, se) = msdiff(&ts, &gs);
    let tstar = t.chars().filter(|c| *c == '*').count();
    let gstar = g.chars().filter(|c| *c == '*').count();
    Score {
        words: tw.len(),
        read_words: gw.len(),
        word_err: lev(tw, gw),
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

/// What a removal from the reading is judged by: the bag error first (the order-free measure), then the word error.
fn error_key(tw: &[String], gw: &[String]) -> (usize, usize) {
    (bag_err(tw, gw), lev(tw, gw))
}

/// The larger of the words in `a` not in `b` and in `b` not in `a`, as multisets.
fn bag_err(a: &[String], b: &[String]) -> usize {
    let mut m: HashMap<&str, i64> = HashMap::new();
    for x in a {
        *m.entry(x).or_default() += 1;
    }
    for x in b {
        *m.entry(x).or_default() -= 1;
    }
    let (missing, extra) = m.values().fold((0, 0), |(l, r), &v| if v > 0 { (l + v, r) } else { (l, r - v) });
    usize::try_from(missing.max(extra)).unwrap_or(0)
}

/// Take one occurrence of `phrase` (consecutive words) out of the reading `gw`: the occurrence whose removal
/// leaves the lowest error against the truth `tw` (the first of equals), and only if that error is lower than
/// the reading's now. Returns whether a removal was made. The first substring match would delete the wrong
/// occurrence when the phrase's words also occur earlier in the page.
fn remove_best(tw: &[String], gw: &mut Vec<String>, phrase: &[String]) -> bool {
    let n = phrase.len();
    if n == 0 || n > gw.len() {
        return false;
    }
    let at: Vec<usize> = (0..=gw.len() - n).filter(|&i| gw[i..i + n] == *phrase).collect();
    let without = |i: usize| -> Vec<String> { gw[..i].iter().chain(&gw[i + n..]).cloned().collect() };
    // Cheap bag error for every candidate first; the word error (quadratic) only among the best of those.
    let bags: Vec<(usize, usize)> = at.iter().map(|&i| (bag_err(tw, &without(i)), i)).collect();
    let Some(least) = bags.iter().map(|b| b.0).min() else { return false };
    let best = bags.iter().filter(|b| b.0 == least).map(|&(bag, i)| ((bag, lev(tw, &without(i))), i)).min();
    match best {
        Some((key, i)) if key < error_key(tw, gw) => {
            gw.drain(i..i + n);
            true
        }
        _ => false,
    }
}

/// Words of a destroyed line that a reader read only in part: for each word the reading has more often than the
/// kept truth does, take out the one occurrence that lowers the error most, if any does.
fn remove_surplus(tw: &[String], gw: &mut Vec<String>, line: &[String]) {
    for w in line {
        let in_truth = tw.iter().filter(|t| *t == w).count();
        let in_read = gw.iter().filter(|g| *g == w).count();
        if in_read > in_truth {
            remove_best(tw, gw, std::slice::from_ref(w));
        }
    }
}

/// Score one variant's reading. `truth` are the truth lines of the clean page, `excluded` the lines a stage
/// destroyed (`scoring_exclude_lines`), `inserted` the phrases a stage added (`inserted_text`).
///
/// The truth is the lines that were not destroyed. From the reading, each inserted phrase and then each
/// destroyed line is taken out where it lowers the error ([`remove_best`]); a destroyed line that was read only
/// in part has its surplus words taken out instead. So a reader that reads what is there is not charged for
/// reading more, and a reading equal to the full truth (every line, damaged ones included) scores 0.
pub fn score_variant(truth: &[String], excluded: &[usize], reading: &str, inserted: &[String]) -> Score {
    let tw = words(&variant_truth(truth, excluded));
    let mut gw = words(reading);
    for phrase in inserted {
        remove_best(&tw, &mut gw, &words(phrase));
    }
    let mut lines = excluded.to_vec();
    lines.sort_unstable();
    lines.dedup();
    for line in lines.iter().filter_map(|&i| truth.get(i)) {
        let lw = words(line);
        if !remove_best(&tw, &mut gw, &lw) {
            remove_surplus(&tw, &mut gw, &lw);
        }
    }
    score_words(&tw, &gw)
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

    fn lines(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn sv(truth: &[&str], excluded: &[usize], reading: &str, inserted: &[&str]) -> Score {
        score_variant(&lines(truth), excluded, reading, &lines(inserted))
    }

    #[test]
    fn markup_around_the_truth_costs_nothing() {
        let truth = "Invoice 1,108.442\nTotal $53.30 & tax\nref ************1234";
        let md = "## Invoice 1,108.442\n- Total $53.30 &amp; tax\n| ref | ************1234 |\n|---|---|";
        let html = "<table><tr><td>Invoice</td><td>1,108.442</td></tr><tr><td>Total</td><td>$53.30</td><td>&amp;</td><td>tax</td></tr><tr><td>ref</td><td>************1234</td></tr></table>";
        for reading in [md, html] {
            let s = score(truth, reading);
            assert_eq!((s.word_err, s.bag_err, s.char_err, s.digit_fail(), s.star_fail()), (0, 0, 0, 0, 0), "{reading}");
        }
        let short = score(truth, "Invoice 1,108.442 Total $53.30 & tax ref ***********1234");
        assert_eq!((short.star_fail(), short.word_err), (1, 1), "a star run of the wrong length is still wrong");
    }

    #[test]
    fn the_bag_error_ignores_order() {
        let t = lines(&["a", "b", "c", "d"]);
        let g = lines(&["d", "c", "b", "a"]);
        assert_eq!(bag_err(&t, &g), 0);
        assert_eq!(lev(&t, &g), 4, "the ordered error of the same reading is not 0");
        assert_eq!(bag_err(&t, &lines(&["a", "b", "x"])), 2, "larger of missing (c, d) and extra (x)");
        assert_eq!(bag_err(&t, &lines(&["a", "a", "a", "b", "c", "d"])), 2, "extra copies count");
        let s = score_words(&t, &g);
        assert_eq!((s.bag_err, s.word_err), (0, 4));
    }

    #[test]
    fn an_inserted_phrase_is_taken_out_where_it_lowers_the_error_most() {
        // the stamp's words also occur in the truth, earlier: removing the first match would take out printed text
        let truth = ["Invoice PAID IN FULL by cheque", "Total 5.00"];
        let reading = "Invoice PAID IN FULL by cheque\nPAID IN FULL\nTotal 5.00";
        let s = sv(&truth, &[], reading, &["PAID IN FULL"]);
        assert_eq!((s.word_err, s.bag_err), (0, 0), "{s:?}");
        let first_match = "Invoice by cheque PAID IN FULL Total 5.00";
        assert!(lev(&words(&truth.join("\n")), &words(first_match)) > 0, "what removing the first match would have left");
    }

    #[test]
    fn an_inserted_phrase_is_not_taken_out_when_that_would_raise_the_error() {
        // the reader missed the stamp; its word PAID is printed text too
        let s = sv(&["Invoice PAID", "Total 5.00"], &[], "Invoice PAID\nTotal 5.00", &["PAID"]);
        assert_eq!((s.word_err, s.bag_err), (0, 0));
        // a phrase that is not in the reading changes nothing
        let s = sv(&["Total 5.00"], &[], "Total 5.00", &["VOID"]);
        assert_eq!(s.word_err, 0);
        // the phrase is taken out as words, so markup or spacing around it does not hide it
        let s = sv(&["Total 5.00"], &[], "Total **PAID  IN** FULL 5.00", &["PAID IN FULL"]);
        assert_eq!(s.word_err, 0, "{s:?}");
    }

    #[test]
    fn a_reader_is_not_charged_for_reading_a_destroyed_line() {
        let truth = ["Total 1,108.442", "lost line 99", "ref ************1234"];
        let full = "Total 1,108.442\nlost line 99\nref ************1234";
        for reading in [full, "Total 1,108.442\nref ************1234", "lost line 99\nTotal 1,108.442\nref ************1234"] {
            let s = sv(&truth, &[1], reading, &[]);
            assert_eq!((s.words, s.word_err, s.bag_err, s.digit_fail(), s.star_fail()), (4, 0, 0, 0, 0), "{reading:?}");
        }
        // partly read: the words of the destroyed line that the kept truth does not have are taken out
        let s = sv(&truth, &[1], "Total 1,108.442 lost ref ************1234", &[]);
        assert_eq!(s.word_err, 0, "{s:?}");
        // a garbled destroyed line is still extra text, but only for what is not in it
        let s = sv(&truth, &[1], "Total 1,108.442 lost line 98 ref ************1234", &[]);
        assert_eq!((s.word_err, s.bag_err, s.digit_fail()), (1, 1, 1), "{s:?}");
        // damaged text also in the kept truth is taken out only once, at its own place
        let s = sv(&["Total 5", "Thank you", "Thank you"], &[2], "Total 5\nThank you\nThank you", &[]);
        assert_eq!((s.word_err, s.bag_err), (0, 0));
        // a destroyed line the reader could not read leaves the reading as it is: missing words stay missing
        let s = sv(&truth, &[1], "Total 1,108.442\nref ************1234 xx", &[]);
        assert_eq!((s.word_err, s.bag_err), (1, 1));
    }

    #[test]
    fn a_reading_equal_to_the_truth_scores_zero_with_any_lines_destroyed() {
        let truth = ["Name Smith", "Account 12-3456", "Name Smith", "Balance 1,000.00", "Account 12-3456"];
        for excluded in [vec![], vec![0], vec![2], vec![1, 4], vec![0, 1, 2, 3, 4], vec![3, 3]] {
            let s = sv(&truth, &excluded, &truth.join("\n"), &[]);
            assert_eq!(s.word_err + s.bag_err + s.char_err + s.digit_fail() + s.star_fail(), 0, "{excluded:?}: {s:?}");
        }
    }

    #[test]
    fn errors_are_held_to_what_they_are_an_error_of() {
        let s = Score {
            words: 10,
            read_words: 100,
            word_err: 95,
            bag_err: 90,
            chars: 40,
            char_err: 400,
            digit_strings: 4,
            digit_missing: 4,
            digit_extra: 30,
            star_runs: 2,
            star_missing: 1,
            star_extra: 9,
            star_char_delta: 70,
        };
        let c = s.capped();
        assert_eq!((c.word_err, c.bag_err, c.char_err), (10, 10, 40));
        assert_eq!((c.digit_missing, c.digit_extra, c.digit_fail()), (4, 4, 4));
        assert_eq!((c.star_missing, c.star_extra, c.star_fail()), (1, 2, 2));
        assert_eq!((c.words, c.read_words, c.star_char_delta), (10, 100, 70), "counts that are not errors stay");
        assert_eq!(c.capped(), c, "capping twice changes nothing");
        // within the cap nothing changes
        let ok = Score { words: 10, word_err: 3, digit_strings: 4, digit_missing: 1, digit_extra: 2, ..Score::default() };
        assert_eq!(ok.capped(), ok);
        assert_eq!(ok.digit_fail(), 2, "the larger of missing and extra");
    }

    #[test]
    fn a_runaway_reading_has_more_than_three_times_the_words() {
        let mk = |words, read_words| Score { words, read_words, ..Score::default() };
        assert!(mk(50, 200).runaway());
        assert!(!mk(50, 150).runaway(), "exactly three times is not more");
        assert!(mk(50, 151).runaway());
        assert!(!mk(10, 40).runaway(), "a short page needs 30 more words than the truth as well");
        assert!(mk(10, 41).runaway());
        assert!(!mk(0, 0).runaway());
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
