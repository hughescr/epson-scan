//! Count differences: the relation, and the rule that a word whose texts
//! differ only in a count of repeated characters is a count dispute, never a
//! replacement, through the pipeline's real decision function.

use super::differential::{Fate, Page, Scope, compare, reading};
use super::*;
use crate::pipeline::{Applied, decide_word};

#[test]
fn texts_that_differ_only_in_the_length_of_a_run_differ_in_count() {
    for (a, b) in [
        ("***-**-5336", "***-***-5336"),
        ("1000", "10000"),
        ("....", "..."),
        ("XXXX1234", "XXX1234"),
        ("aaa", "aa"),
        ("Helo", "Hello"),
        ("___", "_"),
        // Several runs, each a different length.
        ("**-*", "*-***"),
        // Surrounding whitespace is not part of the text.
        (" 1000", "100 "),
        // Unicode scalar values, not bytes.
        ("ééé", "é"),
        ("——x", "—x"),
    ] {
        assert!(differ_in_count(a, b), "{a:?} {b:?}");
        assert!(differ_in_count(b, a), "{b:?} {a:?}");
    }
}

#[test]
fn other_differences_and_equal_texts_are_not_count_differences() {
    for (a, b) in [
        ("100", "101"),
        ("10", "01"),
        ("abc", "abd"),
        ("1000", "1000"),
        (" 1000 ", "1000"),
        ("", ""),
        // A count slip together with another change.
        ("1000", "2000O"),
        // Case is kept.
        ("XX1", "xx1"),
        // A repeated group of several characters is not a run.
        ("*-*-*", "*-*-*-*"),
        ("1010", "10"),
        // A character that appears twice apart is not a run.
        ("aba", "ab"),
        ("1000", ""),
    ] {
        assert!(!differ_in_count(a, b), "{a:?} {b:?}");
        assert!(!differ_in_count(b, a), "{b:?} {a:?}");
    }
}

#[test]
fn a_set_of_texts_has_a_count_difference_when_any_two_have_one() {
    assert!(has_count_difference(["1000", "abc", "10000"]));
    assert!(!has_count_difference(["1000", "abc", "1000"]));
    assert!(!has_count_difference(["1000"]));
    assert!(!has_count_difference(std::iter::empty::<&str>()));
}

#[test]
fn runs_are_the_maximal_runs_in_order() {
    let runs: Vec<(char, usize)> = crate::correct::count::runs("***-**-5336").collect();
    assert_eq!(
        runs,
        [
            ('*', 3),
            ('-', 1),
            ('*', 2),
            ('-', 1),
            ('5', 1),
            ('3', 2),
            ('6', 1)
        ]
    );
    assert_eq!(crate::correct::count::runs("").count(), 0);
}

// ---- decisions, through `decide_word` -------------------------------------------------

/// The fate of each word of `vision` (one block of one line) read by page
/// readers `texts`, checked against the frozen reference by `compare`.
fn fates(vision: &str, texts: &[&str]) -> (Page, super::differential::Compared) {
    let page = Page::parse(vision);
    let readings: Vec<Reading> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| reading(&page, &format!("r{i}"), Scope::Page, t))
        .collect();
    let compared = compare(&page, &readings, &|| format!("{vision} | {texts:?}"));
    (page, compared)
}

#[test]
fn two_readers_agreeing_on_another_star_count_than_vision_make_a_count_dispute() {
    let (page, c) = fates(
        "SSN ***-**-5336 on file",
        &["SSN ***-***-5336 on file", "SSN ***-***-5336 on file"],
    );
    let w = 1;
    assert_eq!(page.words[w], "***-**-5336");
    // The frozen reference (`main`) replaces it.
    assert_eq!(c.reference[w], Fate::Replace("***-***-5336".into()));
    assert_eq!(c.current[w], Fate::CountDispute);
    let decision = &c.outcome.decisions[w];
    assert!(decision.is_count_dispute(), "{decision:?}");
    assert_eq!(
        decision,
        &Decision::Dispute {
            candidates: vec![
                cand(Some("***-**-5336"), &[Source::Vision]),
                cand(
                    Some("***-***-5336"),
                    &[Source::Reading(0), Source::Reading(1)]
                ),
            ]
        }
    );
    assert_eq!(
        decide_word(&page.words[w], decision, c.outcome.votes_for(w)),
        Applied::CountDispute
    );
    // Before any tiebreak the word keeps Vision's text.
    assert_eq!(c.current[w].text(&page.words[w]), "***-**-5336");
    for other in [0, 2, 3] {
        assert_eq!(c.current[other], Fate::Keep);
    }
}

#[test]
fn two_readers_agreeing_on_an_ordinary_substitution_still_replace() {
    let (page, c) = fates(
        "Template B-l attached",
        &["Template B-1 attached", "Template B-1 attached"],
    );
    assert_eq!(page.words[1], "B-l");
    assert_eq!(c.current[1], Fate::Replace("B-1".into()));
    assert!(!c.outcome.decisions[1].is_count_dispute());
}

#[test]
fn one_reader_off_by_a_count_and_one_agreeing_with_vision_is_a_count_dispute() {
    let (_, c) = fates("total 1000 due", &["total 10000 due", "total 1000 due"]);
    assert_eq!(c.reference[1], Fate::Dispute);
    assert_eq!(c.current[1], Fate::CountDispute);
    // A lone reader off by a count, too.
    let (_, c) = fates("total 1000 due", &["total 100 due"]);
    assert_eq!(c.current[1], Fate::CountDispute);
}

#[test]
fn a_count_difference_between_two_readers_alone_makes_a_count_dispute() {
    // Vision's text is a third one; the readers differ from each other in a
    // count.
    let (_, c) = fates(
        "ref XXXXl234 ok",
        &["ref XXXX1234 ok", "ref XXXX1234 ok", "ref XXX1234 ok"],
    );
    assert_eq!(c.reference[1], Fate::Replace("XXXX1234".into()));
    assert_eq!(c.current[1], Fate::CountDispute);
}

#[test]
fn a_run_spread_over_several_words_disputes_the_paired_word_by_count() {
    // Vision has three words, the readers one word of four stars: the word
    // paired with it differs in count, the other two are missing in the
    // readings (ordinary disputes, never removed without the tiebreaker).
    // The line is long enough for three differing words to pass the
    // guardrail.
    let line = "the account number is * * * and the balance due is shown below";
    let read = line.replace("* * *", "****");
    let (page, c) = fates(line, &[&read, &read]);
    assert_eq!(c.outcome.discarded, []);
    let first = page.words.iter().position(|w| w == "*").unwrap();
    let disputed: Vec<&Fate> = c.current[first..first + 3].iter().collect();
    assert_eq!(
        disputed
            .iter()
            .filter(|f| ***f == Fate::CountDispute)
            .count(),
        1,
        "{disputed:?}"
    );
    assert!(
        disputed
            .iter()
            .all(|f| matches!(f, Fate::CountDispute | Fate::Dispute)),
        "{disputed:?}"
    );
}

#[test]
fn a_replacement_handed_to_decide_word_with_a_count_difference_is_a_count_dispute() {
    // `correct` never decides this; `decide_word` checks it where text
    // changes all the same.
    let replace = Decision::Replace {
        text: "10000".into(),
        readings: vec![0, 1],
    };
    let vote = |reading| WordVote {
        reading,
        vote: Vote::Different("10000".into()),
        class: Class::InOrder,
        moved: false,
        beside_insertion: false,
    };
    assert_eq!(
        decide_word("1000", &replace, &[vote(0), vote(1)]),
        Applied::CountDispute
    );
    assert_eq!(
        crate::pipeline::apply_decision("1000", &replace),
        Applied::CountDispute
    );
    // A third reader's count slip stops a replacement on another text.
    let replace = Decision::Replace {
        text: "B-1".into(),
        readings: vec![0, 1],
    };
    let fix = |reading| WordVote {
        reading,
        vote: Vote::Different("B-1".into()),
        class: Class::InOrder,
        moved: false,
        beside_insertion: false,
    };
    let slip = WordVote {
        reading: 2,
        vote: Vote::Different("B--1".into()),
        class: Class::Reordered,
        moved: false,
        beside_insertion: false,
    };
    assert_eq!(
        decide_word("B-l", &replace, &[fix(0), fix(1), slip]),
        Applied::CountDispute
    );
}
