//! Strict answer parsing.

use crate::tiebreak::answer::{Asked, Verdict, parse, parse_counted};

use Verdict::{CannotTell, Invalid, Pick};

/// Disputes keyed "3", "7" and "9" with 3, 2 and 4 candidates (the parse
/// takes any key text; real keys are five letters).
fn asked() -> Vec<Asked<'static>> {
    vec![
        Asked {
            key: "3",
            candidates: 3,
        },
        Asked {
            key: "7",
            candidates: 2,
        },
        Asked {
            key: "9",
            candidates: 4,
        },
    ]
}

#[test]
fn a_reply_keyed_by_image_numbers_instead_of_the_keys_is_wholly_invalid() {
    let keyed = [
        Asked {
            key: "kqzb",
            candidates: 2,
        },
        Asked {
            key: "tvhn",
            candidates: 2,
        },
    ];
    assert_eq!(
        parse(r#"{"kqzb": "B", "tvhn": "?"}"#, &keyed),
        [Pick(1), CannotTell]
    );
    // Renumbered 1, 2 (the images' order): never mapped back.
    for bad in [
        r#"{"1": "B", "2": "?"}"#,
        r#"{"kqzb": "B", "2": "?"}"#,
        r#"{"KQZB": "B", "tvhn": "?"}"#,
        r#"{"kqz": "B", "tvhn": "?"}"#,
        r#"{"kqzb ": "B", "tvhn": "?"}"#,
    ] {
        assert_eq!(parse(bad, &keyed), [Invalid, Invalid], "{bad:?}");
    }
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
fn only_json_whitespace_may_pad_the_reply() {
    // Space, tab, line feed and carriage return are JSON's whitespace; a
    // no-break space or another Unicode space is not, around the object or
    // around a fence.
    for pad in ["\u{a0}", "\u{2003}", "\u{3000}", "\u{feff}", "\u{85}"] {
        for bad in [
            format!("{pad}{GOOD}"),
            format!("{GOOD}{pad}"),
            format!("{pad}{GOOD}{pad}"),
            format!("{pad}```json\n{GOOD}\n```"),
            format!("```json\n{GOOD}\n```{pad}"),
        ] {
            assert_eq!(parse(&bad, &asked()), all_invalid(), "{bad:?}");
        }
    }
    assert_eq!(
        parse(&format!(" \t\r\n{GOOD} \t\r\n"), &asked()),
        [Pick(1), CannotTell, Pick(0)]
    );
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
        key: "1",
        candidates: 26,
    }];
    assert_eq!(parse(r#"{"1": "Z"}"#, &many), [Pick(25)]);
    assert_eq!(parse(r#"{"1": "A"}"#, &many), [Pick(0)]);
    let few = [Asked {
        key: "1",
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

// ---- count disputes ----------------------------------------------------------------

#[test]
fn a_count_answer_states_the_count_then_the_pick() {
    let good = r#"```json
{"3": {"count": "3 stars, a dash, 2 stars", "pick": "B"},
 "7": {"count": "the dots run together", "pick": "?"},
 "9": { "count" : "4 X" , "pick" : "D" }}
```"#;
    assert_eq!(
        parse_counted(good, &asked()),
        [Pick(1), CannotTell, Pick(3)]
    );
    // The count may hold escapes and any text; it is not checked.
    let escaped = r#"{"3": {"count": "3 \"*\" BS 2\n", "pick": "A"}, "7": {"count": "x", "pick": "B"}, "9": {"count": "x", "pick": "A"}}"#
        .replace("BS", &format!("{}u00d7", '\\'));
    assert!(
        escaped.contains("u00d7") && !escaped.contains('×'),
        "{escaped}"
    );
    assert_eq!(
        parse_counted(&escaped, &asked()),
        [Pick(0), Pick(1), Pick(0)]
    );
}

#[test]
fn a_count_answer_of_another_shape_is_no_answer() {
    for reply in [
        // The plain format.
        r#"{"3": "B", "7": "?", "9": "A"}"#,
        // One value in the plain format.
        r#"{"3": {"count": "3", "pick": "B"}, "7": "?", "9": {"count": "1", "pick": "A"}}"#,
        // The members in the other order, missing, extra or renamed.
        r#"{"3": {"pick": "B", "count": "3"}}"#,
        r#"{"3": {"pick": "B"}}"#,
        r#"{"3": {"count": "3"}}"#,
        r#"{"3": {"count": "3", "pick": "B", "why": "x"}}"#,
        r#"{"3": {"Count": "3", "pick": "B"}}"#,
        // A value that is not a string.
        r#"{"3": {"count": 3, "pick": "B"}}"#,
        r#"{"3": {"count": "3", "pick": ["B"]}}"#,
        // A bad escape in the count, an escape in the pick.
        r#"{"3": {"count": "3 \x", "pick": "B"}}"#,
        r#"{"3": {"count": "3 BSu12", "pick": "B"}}"#,
        r#"{"3": {"count": "3", "pick": "BSu0042"}}"#,
        // An unclosed count, text after the object.
        r#"{"3": {"count": "3, "pick": "B"}}"#,
        r#"{"3": {"count": "3", "pick": "B"}} done"#,
    ] {
        // `BS` is a backslash.
        let reply = reply.replace("BS", r"\");
        assert_eq!(parse_counted(&reply, &asked()), all_invalid(), "{reply}");
    }
    // A count answer is no answer to a plain request either.
    let counted = r#"{"3": {"count": "3", "pick": "B"}}"#;
    assert_eq!(parse(counted, &asked()), all_invalid());
}

#[test]
fn a_blank_count_or_a_letter_outside_the_candidates_loses_only_its_dispute() {
    let reply = r#"{"3": {"count": "  ", "pick": "B"}, "7": {"count": "2", "pick": "C"}, "9": {"count": "4", "pick": "B"}}"#;
    assert_eq!(parse_counted(reply, &asked()), [Invalid, Invalid, Pick(1)]);
}

#[test]
fn a_count_is_judged_once_decoded() {
    let with = |count: &str| {
        format!(
            r#"{{"3": {{"count": "{count}", "pick": "B"}}, "7": {{"count": "2", "pick": "A"}}, "9": {{"count": "4", "pick": "B"}}}}"#
        )
    };
    // Blank once decoded: escaped whitespace, Unicode whitespace written as
    // itself or as an escape. Not valid text: half a surrogate pair.
    for count in [
        r"\n\t ",
        r"\r\f",
        "\u{3000}\u{a0}",
        r"　 ",
        r" ",
        r"\uD800",
        r"\uDC00",
        r"3 \uD800 stars",
        r"\uD800A",
        r"\uD800\n",
        r"\uDBFF",
    ] {
        assert_eq!(
            parse_counted(&with(count), &asked()),
            [Invalid, Pick(0), Pick(1)],
            "{count}"
        );
    }
    // Text, written or escaped, and a whole surrogate pair.
    for count in [r"3", r"3 stars", r"😀", r"\n3\t", r"\/", r#"\""#] {
        assert_eq!(
            parse_counted(&with(count), &asked()),
            [Pick(1), Pick(0), Pick(1)],
            "{count}"
        );
    }
}
