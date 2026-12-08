//! Candidate building: distinct readings, held replacements, and "missing"
//! only on the word of two readers.

use super::fixture::{page, prepared, text_line};
use crate::pipeline::Alternative;
use crate::tiebreak::candidates::{
    candidates, differ_only_in_fill_loosely, has_digit, is_digit_dispute,
};

fn alt(text: Option<&str>, readers: &[&str]) -> Alternative {
    Alternative {
        text: text.map(str::to_owned),
        readers: readers.iter().map(|r| (*r).to_owned()).collect(),
    }
}

#[allow(clippy::unnecessary_wraps)]
fn some(text: &str) -> Option<String> {
    Some(text.to_owned())
}

#[test]
fn vision_is_first_then_each_distinct_reading_in_order_of_appearance() {
    let got = candidates(
        "beta",
        &[
            alt(Some("bexa"), &["r1"]),
            alt(Some("beda"), &["r2"]),
            alt(Some("bexa"), &["r3"]),
        ],
    );
    assert_eq!(got, [some("beta"), some("bexa"), some("beda")]);
}

#[test]
fn a_reading_equal_to_vision_is_not_a_second_candidate() {
    let got = candidates(
        "beta",
        &[alt(Some("beta"), &["r1"]), alt(Some("bexa"), &["r2"])],
    );
    assert_eq!(got, [some("beta"), some("bexa")]);
}

#[test]
fn a_word_nobody_read_differently_has_vision_alone() {
    assert_eq!(candidates("beta", &[]), [some("beta")]);
}

#[test]
fn missing_is_a_candidate_only_when_two_readers_agree_the_word_is_absent() {
    let one = candidates("beta", &[alt(None, &["r1"]), alt(Some("bexa"), &["r2"])]);
    assert_eq!(one, [some("beta"), some("bexa")], "one reader is a slip");

    let two = candidates(
        "beta",
        &[alt(None, &["r1", "r2"]), alt(Some("bexa"), &["r3"])],
    );
    assert_eq!(
        two,
        [some("beta"), some("bexa"), None],
        "two readers agree; the missing option comes last"
    );

    let both = candidates("beta", &[alt(None, &["r1", "r2"])]);
    assert_eq!(both, [some("beta"), None]);
}

#[test]
fn the_same_reader_twice_is_still_one_reader() {
    // A block reader's label can repeat across blocks; one voice is one vote.
    let got = candidates("beta", &[alt(None, &["r1", "r1"])]);
    assert_eq!(got, [some("beta")]);
    // Split over two entries of the same reader: still one.
    let split = candidates("beta", &[alt(None, &["r1"]), alt(None, &["r1"])]);
    assert_eq!(split, [some("beta")]);
    // Two entries by two readers add up to two.
    let added = candidates("beta", &[alt(None, &["r1"]), alt(None, &["r2"])]);
    assert_eq!(added, [some("beta"), None]);
}

#[test]
fn a_held_dissimilar_replacement_is_a_candidate() {
    // Two readers agree on an unrelated word: held as dissimilar, disputed.
    let vision = page(vec![text_line("alpha beta gamma", 100.0, 200.0)]);
    let prepared = prepared(&vision, &["alpha Zzzzzzzz gamma", "alpha Zzzzzzzz gamma"]);
    assert_eq!(prepared.summary.held_dissimilar.len(), 1);
    let dispute = &prepared.summary.disputed[0];
    let got = candidates(&dispute.vision, &dispute.alternatives);
    assert_eq!(got, [some("beta"), some("Zzzzzzzz")]);
}

#[test]
fn readings_from_a_real_page_give_distinct_candidates_and_missing_needs_two() {
    let vision = page(vec![text_line("alpha beta gamma delta", 100.0, 200.0)]);
    // r1 and r2 both omit "gamma"; "beta" is read two different ways.
    let prepared = prepared(
        &vision,
        &[
            "alpha bexa delta",
            "alpha beda delta",
            "alpha beta gamma delta",
        ],
    );
    let by_word = |n| {
        prepared
            .summary
            .disputed
            .iter()
            .find(|d| d.word == n)
            .unwrap_or_else(|| panic!("word {n} is not disputed"))
    };
    let beta = by_word(1);
    assert_eq!(
        candidates(&beta.vision, &beta.alternatives),
        [some("beta"), some("bexa"), some("beda")]
    );
    let gamma = by_word(2);
    assert_eq!(
        candidates(&gamma.vision, &gamma.alternatives),
        [some("gamma"), None]
    );
}

#[test]
fn one_reader_that_skips_a_word_does_not_make_it_a_candidate() {
    let vision = page(vec![text_line("alpha beta gamma delta", 100.0, 200.0)]);
    let prepared = prepared(&vision, &["alpha beta delta", "alpha beta gamma delta"]);
    let gamma = prepared
        .summary
        .disputed
        .iter()
        .find(|d| d.word == 2)
        .expect("gamma is disputed");
    assert_eq!(
        candidates(&gamma.vision, &gamma.alternatives),
        [some("gamma")]
    );
}

// ---- fill only, loosely ------------------------------------------------------

fn loosely(vision: &str, readings: &[Option<&str>]) -> bool {
    let alternatives: Vec<Alternative> = readings
        .iter()
        .enumerate()
        .map(|(k, t)| alt(*t, &[["r1", "r2", "r3"][k % 3]]))
        .collect();
    differ_only_in_fill_loosely(vision, &alternatives)
}

#[test]
fn a_dispute_whose_readings_differ_only_in_fill_runs_is_fill_only() {
    // Another length or another family of leader.
    assert!(loosely("Contents......", &[Some("Contents........")]));
    assert!(loosely("______", &[Some("------"), Some("=====")]));
    assert!(loosely(
        "Page......12",
        &[Some("Page___12"), Some("Page.........12")]
    ));
    // A reader that leaves the leader out, or reads it as a word of its own
    // (one word each side of a split is one piece: the same pieces).
    assert!(loosely("Contents......", &[Some("Contents")]));
    assert!(loosely("Contents", &[Some("Contents.......")]));
    assert!(loosely("Name:........", &[Some("Name: ........")]));
    // Mixed families and spaced runs.
    assert!(loosely("Total----===", &[Some("Total.  .  .  .")]));
    // A Vision word that is all fill against a reader that saw nothing.
    assert!(loosely("..........", &[None]));
    assert!(loosely("..........", &[None, Some("______")]));
}

#[test]
fn a_dispute_with_any_other_difference_is_not_fill_only() {
    // The text beside the run differs.
    assert!(!loosely("Total.....100", &[Some("Total.....1000")]));
    assert!(!loosely("Total.....100", &[Some("Tota1.....100")]));
    // A run is a boundary: pieces either side of it are not one word.
    assert!(!loosely("Total.....100", &[Some("Total100")]));
    // A short run (one or two characters) is text, not fill.
    assert!(!loosely("e.g.", &[Some("e.g")]));
    assert!(!loosely("1.5", &[Some("1,5")]));
    assert!(!loosely("co-op", &[Some("coop")]));
    assert!(!loosely(
        "Contents......",
        &[Some("Contents.."), Some("Contents....")]
    ));
    // One reading of several differs.
    assert!(!loosely(
        "Contents......",
        &[Some("Contents...."), Some("Contacts....")]
    ));
    // Nothing against a word that is not all fill.
    assert!(!loosely("Contents......", &[None]));
    // No fill anywhere: an ordinary dispute.
    assert!(!loosely("beta", &[Some("bexa")]));
    assert!(!loosely("beta", &[Some("beta")]));
    // Nothing to compare.
    assert!(!loosely("......", &[]));
}

#[test]
fn a_masked_number_is_never_fill_only() {
    for (vision, other) in [
        ("***-**-5336", "***-***-5336"),
        ("****......", "***......"),
        ("••••1234", "•••1234"),
        ("####.....", "###....."),
        ("XX-....", "XXX-...."),
        ("xx.....", "xxx....."),
        ("Account.....", "Account.....**"),
    ] {
        assert!(!loosely(vision, &[Some(other)]), "{vision} {other}");
        assert!(!loosely(other, &[Some(vision)]), "{other} {vision}");
    }
}

#[test]
fn a_short_dash_run_between_letters_or_digits_is_text_not_fill() {
    // A run of dashes of weight under 5 between alphanumerics is a
    // separator (a range, a code), as in the correction's strict rule.
    for (vision, other) in [
        ("10---20", "10----20"),
        ("10----20", "10---20"),
        ("A---B", "A----B"),
        ("10\u{2014}\u{2014}20", "10\u{2014}\u{2014}\u{2014}20"),
    ] {
        assert!(!loosely(vision, &[Some(other)]), "{vision} {other}");
        assert!(!loosely(other, &[Some(vision)]), "{other} {vision}");
    }
    // A long dash run, or a short one at the edge of a word, is fill.
    assert!(loosely("10----------20", &[Some("10-----------20")]));
    assert!(loosely("Total---", &[Some("Total----")]));
}

#[test]
fn removing_fill_that_changes_the_word_boundaries_is_not_fill_only() {
    // "US...CA" is two pieces glued by a run; "US CA" is two words: not
    // the same text with the fill taken out.
    assert!(!loosely("US...CA", &[Some("US CA")]));
    assert!(!loosely("US CA", &[Some("US...CA")]));
    assert!(!loosely("US...CA", &[Some("USCA")]));
    // A run between the same two pieces either way is fill.
    assert!(loosely("US...CA", &[Some("US.....CA")]));
}

#[test]
fn any_double_x_or_mask_glyph_is_never_fill_only() {
    for (vision, other) in [
        ("xXxX____1234", "xXxX______1234"),
        ("Xx......", "Xx........"),
        ("xX______", "xX____"),
        ("Acct:xx......", "Acct:xx...."),
        ("\u{2022}\u{2022}......", "\u{2022}\u{2022}...."),
        ("\u{25cf}\u{25cf}......", "\u{25cf}\u{25cf}...."),
        ("\u{2217}\u{2217}......", "\u{2217}\u{2217}...."),
        ("\u{ff0a}......", "\u{ff0a}...."),
        ("\u{ff03}......", "\u{ff03}...."),
        ("Name......", "Name......#"),
    ] {
        assert!(!loosely(vision, &[Some(other)]), "{vision} {other}");
        assert!(!loosely(other, &[Some(vision)]), "{other} {vision}");
    }
    // A single x is a letter like any other.
    assert!(loosely("Box......", &[Some("Box........")]));
}

#[test]
fn the_digit_rule_looks_at_vision_and_every_candidate() {
    assert!(has_digit("a1"));
    assert!(has_digit("42"));
    assert!(!has_digit("abc"));
    assert!(!has_digit("\u{663}"), "only ASCII digits count");
    assert!(is_digit_dispute(&[some("B-l"), some("B-1")]));
    assert!(is_digit_dispute(&[some("Bl"), some("B1"), None]));
    assert!(is_digit_dispute(&[some("1"), None]));
    assert!(!is_digit_dispute(&[some("Roma"), some("Rome"), None]));
}
