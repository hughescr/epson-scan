//! Strict answer parsing.

use crate::tiebreak::answer::{Asked, Verdict, parse};

use Verdict::{CannotTell, Invalid, Pick};

/// Disputes 3, 7 and 9 with 3, 2 and 4 candidates.
fn asked() -> Vec<Asked> {
    vec![
        Asked {
            number: 3,
            candidates: 3,
        },
        Asked {
            number: 7,
            candidates: 2,
        },
        Asked {
            number: 9,
            candidates: 4,
        },
    ]
}

const GOOD: &str = r#"{"3": "B", "7": "?", "9": "A"}"#;

fn all_invalid() -> Vec<Verdict> {
    vec![Invalid, Invalid, Invalid]
}

#[test]
fn a_valid_answer_gives_a_letter_or_cannot_tell_per_dispute() {
    assert_eq!(parse(GOOD, &asked()), [Pick(1), CannotTell, Pick(0)]);
    // Order, spacing and line breaks do not matter.
    let spaced = "\n {\n \"9\" : \"D\" ,\n\"3\":\"C\",\t\"7\": \"B\"\n}\n ";
    assert_eq!(parse(spaced, &asked()), [Pick(2), Pick(1), Pick(3)]);
}

#[test]
fn one_surrounding_code_fence_is_tolerated() {
    for fenced in [
        format!("```json\n{GOOD}\n```"),
        format!("```\n{GOOD}\n```"),
        format!("\n  ```JSON\n{GOOD}\n```  \n"),
        format!("```json\r\n{GOOD}\r\n```"),
    ] {
        assert_eq!(
            parse(&fenced, &asked()),
            [Pick(1), CannotTell, Pick(0)],
            "{fenced:?}"
        );
    }
}

#[test]
fn anything_else_around_the_object_makes_the_whole_reply_invalid() {
    for bad in [
        format!("Here is the answer: {GOOD}"),
        format!("{GOOD}\nThat is my answer."),
        format!("```json\n{GOOD}\n```\nHope that helps"),
        format!("Sure!\n```json\n{GOOD}\n```"),
        format!("```json\n```json\n{GOOD}\n```\n```"),
        format!("```json\n{GOOD}"),
        format!("{GOOD}\n```"),
        format!("{GOOD}{GOOD}"),
        format!("`{GOOD}`"),
    ] {
        assert_eq!(parse(&bad, &asked()), all_invalid(), "{bad:?}");
    }
}

#[test]
fn a_closing_fence_must_be_alone_on_the_last_line() {
    for bad in [
        format!("```json\n{GOOD}```"),
        format!("```\n{GOOD}```"),
        format!("```json\n{GOOD} ```"),
        format!("```json\n{GOOD}\r\n``` x"),
        format!("```json\n{GOOD}\n```json"),
        format!("```json\n{GOOD}\n x```"),
    ] {
        assert_eq!(parse(&bad, &asked()), all_invalid(), "{bad:?}");
    }
}

#[test]
fn prose_and_a_truncated_object_are_invalid() {
    for bad in [
        "I think the first one is B and the second is unclear.",
        "",
        "   ",
        "?",
        "B",
        r#"{"3": "B", "7":"#,
        r#"{"3": "B", "7": "?""#,
        r#"{"3": "B", "7": "?", "9": "A""#,
        r#"{"3": "B", "7": "?", "9": "A"},"#,
        r#""3": "B""#,
    ] {
        assert_eq!(parse(bad, &asked()), all_invalid(), "{bad:?}");
    }
}

#[test]
fn a_shape_other_than_an_object_of_strings_is_invalid() {
    for bad in [
        r#"["B", "?", "A"]"#,
        r#"{"3": 2, "7": "?", "9": "A"}"#,
        r#"{"3": null, "7": "?", "9": "A"}"#,
        r#"{"3": ["B"], "7": "?", "9": "A"}"#,
        r#"{"3": {"x": "B"}, "7": "?", "9": "A"}"#,
        r#"{"3": true, "7": "?", "9": "A"}"#,
        r#"{3: "B", "7": "?", "9": "A"}"#,
        r"{'3': 'B', '7': '?', '9': 'A'}",
        r#"{"3": "B", "7": "?", "9": "A",}"#,
        r#"{"3": "B" "7": "?", "9": "A"}"#,
        r#"{"3": "\"B", "7": "?", "9": "A"}"#,
        r#"{"3": "B\n", "7": "?", "9": "A"}"#,
        r#"{"3": "B\\", "7": "?", "9": "A"}"#,
    ] {
        assert_eq!(parse(bad, &asked()), all_invalid(), "{bad:?}");
    }
}

#[test]
fn a_repeated_key_makes_the_whole_reply_invalid() {
    let repeated = r#"{"3": "B", "7": "?", "9": "A", "3": "C"}"#;
    assert_eq!(parse(repeated, &asked()), all_invalid());
}

#[test]
fn a_number_that_was_not_asked_makes_the_whole_reply_invalid() {
    for bad in [
        r#"{"3": "B", "7": "?", "9": "A", "5": "A"}"#,
        r#"{"3": "B", "7": "?", "9": "A", "x": "A"}"#,
        r#"{"3": "B", "7": "?", "9": "A", "": "A"}"#,
        r#"{"3": "B", "07": "?", "9": "A"}"#,
        r#"{"3": "B", "+7": "?", "9": "A"}"#,
        r#"{"3": "B", "7.0": "?", "9": "A"}"#,
    ] {
        assert_eq!(parse(bad, &asked()), all_invalid(), "{bad:?}");
    }
}

#[test]
fn a_missing_number_is_invalid_for_that_dispute_alone() {
    assert_eq!(
        parse(r#"{"3": "B", "9": "A"}"#, &asked()),
        [Pick(1), Invalid, Pick(0)]
    );
    assert_eq!(parse("{}", &asked()), all_invalid());
}

#[test]
fn a_letter_that_is_not_a_candidate_is_invalid_for_that_dispute_alone() {
    // Dispute 3 has candidates A to C, dispute 7 has A and B.
    assert_eq!(
        parse(r#"{"3": "D", "7": "?", "9": "A"}"#, &asked()),
        [Invalid, CannotTell, Pick(0)]
    );
    assert_eq!(
        parse(r#"{"3": "B", "7": "C", "9": "E"}"#, &asked()),
        [Pick(1), Invalid, Invalid]
    );
    for bad in [
        "b", "AB", "", " B", "B ", "??", "0", "1", "Z", "\u{c0}", "no",
    ] {
        let reply = format!(r#"{{"3": "{bad}", "7": "?", "9": "A"}}"#);
        assert_eq!(
            parse(&reply, &asked()),
            [Invalid, CannotTell, Pick(0)],
            "{bad:?}"
        );
    }
}

#[test]
fn twenty_six_candidates_are_the_most_and_z_is_the_last() {
    let many = [Asked {
        number: 1,
        candidates: 26,
    }];
    assert_eq!(parse(r#"{"1": "Z"}"#, &many), [Pick(25)]);
    assert_eq!(parse(r#"{"1": "A"}"#, &many), [Pick(0)]);
    let few = [Asked {
        number: 1,
        candidates: 25,
    }];
    assert_eq!(parse(r#"{"1": "Z"}"#, &few), [Invalid]);
}

#[test]
fn no_disputes_asked_gives_no_verdicts() {
    assert_eq!(parse(GOOD, &[]), []);
}

#[test]
fn a_huge_reply_is_invalid_not_a_problem() {
    let huge = format!("{{\"3\": \"{}\"}}", "B".repeat(2_000_000));
    assert_eq!(parse(&huge, &asked()), all_invalid());
}
