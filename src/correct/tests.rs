//! Unit tests for the correction core.
//!
//! Groups: the aligner (a one-for-one port of the prototype's `align.test.ts`,
//! then splits, merges, insertions, deletions), votes and decisions, the
//! guardrail, input errors, and a property-style test with a hand-rolled
//! deterministic generator.

use super::*;
use std::fmt;

// ---- helpers -------------------------------------------------------------

fn words(s: &str) -> Vec<&str> {
    s.split_whitespace().collect()
}

fn kind(op: &Op) -> &'static str {
    match op {
        Op::Same { .. } => "same",
        Op::Sub { .. } => "sub",
        Op::DelV { .. } => "delV",
        Op::InsH { .. } => "insH",
        Op::Merge { .. } => "merge",
        Op::Split { .. } => "split",
    }
}

fn align(vision: &str, reading: &str) -> Vec<Op> {
    Aligner::new()
        .align(&tokens(vision), &tokens(reading))
        .unwrap()
        .to_vec()
}

fn kinds(vision: &str, reading: &str) -> Vec<&'static str> {
    align(vision, reading).iter().map(kind).collect()
}

/// Every reading covers the whole page.
fn page(vision: &str, readings: &[&str]) -> Outcome {
    let vw = words(vision);
    let rs: Vec<Reading> = readings
        .iter()
        .enumerate()
        .map(|(i, t)| Reading::new(format!("r{i}"), t, 0..vw.len()))
        .collect();
    correct(&vw, &rs, &Params::default()).unwrap()
}

fn changed(o: &Outcome) -> Vec<(usize, &Decision)> {
    o.decisions
        .iter()
        .enumerate()
        .filter(|(_, d)| **d != Decision::Keep)
        .collect()
}

/// Assert a slice is empty, showing its contents on failure.
fn none<T: fmt::Debug>(items: &[T]) {
    assert_eq!(items.len(), 0, "expected nothing, got {items:?}");
}

fn cand(text: Option<&str>, sources: &[Source]) -> Candidate {
    Candidate {
        text: text.map(str::to_owned),
        sources: sources.to_vec(),
    }
}

const B1_LINE: &str = "Complete Template B-l to support the changes you made with";

// ---- aligner: port of align.test.ts --------------------------------------

#[test]
fn align_port_identical_lines_are_all_same() {
    assert_eq!(kinds("Dear Borrower:", "Dear Borrower:"), ["same", "same"]);
}

#[test]
fn align_port_confusable_character_becomes_one_dispute_in_place() {
    let ops = align("Complete Template B-l to", "Complete Template B-1 to");
    assert_eq!(
        ops.iter().map(kind).collect::<Vec<_>>(),
        ["same", "same", "sub", "same"]
    );
    assert_eq!(ops[2], Op::Sub { v: 2, h: 2 });
}

#[test]
fn align_port_stray_vision_token_is_a_deletion_not_a_shifted_line() {
    assert_eq!(
        kinds("- ZZ 12345-6789", "ZZ 12345-6789"),
        ["delV", "same", "same"]
    );
}

#[test]
fn align_port_word_vision_missed_is_an_insertion() {
    assert_eq!(
        kinds(
            "Department of the Archives",
            "RLN Department of the Archives"
        ),
        ["insH", "same", "same", "same", "same"]
    );
}

#[test]
fn align_port_garbled_heading_still_aligns_the_matching_tail() {
    let k = kinds(
        "Ko Regional Libr the Archives",
        "RLN Department of the Archives",
    );
    assert_eq!(&k[k.len() - 2..], ["same", "same"]);
}

#[test]
fn align_port_change_ratio_flags_rewrites_but_not_single_glyph_fixes() {
    assert!(line_change_ratio("Template B-l", "Template B-1") < 0.1);
    assert!(line_change_ratio("Dear Borrower:", "Pay this invoice now") > 0.5);
}

#[test]
fn align_port_char_distance_counts_characters_not_bytes() {
    assert_eq!(char_distance("kitten", "sitting"), 3);
    assert_eq!(char_distance("", "abc"), 3);
    assert_eq!(char_distance("\u{e9}", "e"), 1);
}

#[test]
fn align_port_tokens_split_on_any_whitespace() {
    assert_eq!(tokens("  a\tb\n c  "), ["a", "b", "c"]);
    none(&tokens(" \n "));
}

// ---- aligner: splits, merges, insertions, deletions ----------------------

#[test]
fn align_merge_two_vision_words_into_one_reading_word() {
    let ops = align("Complete Templ ate to", "Complete Template to");
    assert_eq!(
        ops,
        [
            Op::Same { v: 0, h: 0 },
            Op::Merge { v: 1..3, h: 1 },
            Op::Same { v: 3, h: 2 },
        ]
    );
}

#[test]
fn align_split_one_vision_word_into_two_reading_words() {
    let ops = align("Complete Template to", "Complete Templ ate to");
    assert_eq!(
        ops,
        [
            Op::Same { v: 0, h: 0 },
            Op::Split { v: 1, h: 1..3 },
            Op::Same { v: 2, h: 3 },
        ]
    );
}

#[test]
fn align_merge_and_split_of_three_words() {
    assert_eq!(
        align("see B - 1 now", "see B-1 now")[1],
        Op::Merge { v: 1..4, h: 1 }
    );
    assert_eq!(
        align("see B-1 now", "see B - 1 now")[1],
        Op::Split { v: 1, h: 1..4 }
    );
}

#[test]
fn align_a_join_with_other_character_changes_is_not_a_merge() {
    let k = kinds("Complete Templ ate to", "Complete Temp1ate to");
    assert!(!k.contains(&"merge"), "{k:?}");
    assert!(k.contains(&"sub"), "{k:?}");
}

#[test]
fn align_insertion_and_deletion_in_the_middle() {
    assert_eq!(
        kinds("Dear Borrower: Thank you", "Dear Borrower: very Thank you"),
        ["same", "same", "insH", "same", "same"]
    );
    assert_eq!(
        kinds("Dear Borrower: - Thank you", "Dear Borrower: Thank you"),
        ["same", "same", "delV", "same", "same"]
    );
}

#[test]
fn align_empty_sides() {
    none(&align("", ""));
    assert_eq!(kinds("a b", ""), ["delV", "delV"]);
    assert_eq!(kinds("", "a b"), ["insH", "insH"]);
}

#[test]
fn align_reuses_its_buffers_across_calls() {
    let big: Vec<String> = (0..40).map(|i| format!("word{i}")).collect();
    let mut aligner = Aligner::new();
    aligner.align(&big, &big).unwrap();
    let cap = aligner.buffer_capacity();
    assert!(cap >= 41 * 41);
    aligner.align(&big[..5], &big[..7]).unwrap();
    aligner.align(&big, &big).unwrap();
    assert_eq!(aligner.buffer_capacity(), cap);
}

#[test]
fn align_refuses_a_table_that_is_too_large() {
    let a: Vec<&str> = vec!["x"; 5000];
    let err = Aligner::new().align(&a, &a).unwrap_err();
    assert!(matches!(err, CorrectError::TooLarge { .. }), "{err:?}");
}

// ---- votes and decisions: the main case -----------------------------------

#[test]
fn correct_two_readings_agreeing_on_b1_replace() {
    let o = page(B1_LINE, &[B1_LINE.replace("B-l", "B-1").as_str(); 2]);
    assert_eq!(
        changed(&o),
        [(
            2,
            &Decision::Replace {
                text: "B-1".into(),
                readings: vec![0, 1]
            }
        )]
    );
    assert!(o.insertions.is_empty() && o.discarded.is_empty());
}

#[test]
fn correct_one_reading_b1_and_one_b_l_is_a_dispute() {
    let fixed = B1_LINE.replace("B-l", "B-1");
    let o = page(B1_LINE, &[fixed.as_str(), B1_LINE]);
    assert_eq!(
        changed(&o),
        [(
            2,
            &Decision::Dispute {
                candidates: vec![
                    cand(Some("B-l"), &[Source::Vision, Source::Reading(1)]),
                    cand(Some("B-1"), &[Source::Reading(0)]),
                ]
            }
        )]
    );
}

#[test]
fn correct_a_single_reading_that_differs_is_a_dispute() {
    let fixed = B1_LINE.replace("B-l", "B-1");
    let o = page(B1_LINE, &[fixed.as_str()]);
    assert_eq!(
        changed(&o),
        [(
            2,
            &Decision::Dispute {
                candidates: vec![
                    cand(Some("B-l"), &[Source::Vision]),
                    cand(Some("B-1"), &[Source::Reading(0)]),
                ]
            }
        )]
    );
}

#[test]
fn correct_votes_are_recorded_per_word_per_reading() {
    let fixed = B1_LINE.replace("B-l", "B-1");
    let o = page(B1_LINE, &[fixed.as_str(), B1_LINE]);
    assert_eq!(
        o.votes_for(2),
        [
            WordVote {
                reading: 0,
                vote: Vote::Different("B-1".into()),
                class: Class::InOrder,
                moved: false,
                beside_insertion: false,
            },
            WordVote {
                reading: 1,
                vote: Vote::Same,
                class: Class::InOrder,
                moved: false,
                beside_insertion: false,
            },
        ]
    );
    assert_eq!(o.votes_for(0).len(), 2);
    none(o.votes_for(999));
}

// ---- decision rules --------------------------------------------------------

#[test]
fn correct_all_readings_agreeing_with_vision_keeps_everything() {
    let o = page(B1_LINE, &[B1_LINE, B1_LINE, B1_LINE]);
    none(&changed(&o));
}

#[test]
fn correct_no_readings_keeps_everything() {
    let o = page(B1_LINE, &[]);
    assert_eq!(o.decisions.len(), 10);
    none(&changed(&o));
}

#[test]
fn correct_agreement_of_two_does_not_override_a_reading_that_sides_with_vision() {
    let fixed = B1_LINE.replace("B-l", "B-1");
    let o = page(B1_LINE, &[fixed.as_str(), fixed.as_str(), B1_LINE]);
    assert_eq!(
        changed(&o),
        [(
            2,
            &Decision::Dispute {
                candidates: vec![
                    cand(Some("B-l"), &[Source::Vision, Source::Reading(2)]),
                    cand(Some("B-1"), &[Source::Reading(0), Source::Reading(1)]),
                ]
            }
        )]
    );
}

#[test]
fn correct_two_agreeing_beat_one_odd_reading_when_none_sides_with_vision() {
    let a = B1_LINE.replace("B-l", "B-1");
    let b = B1_LINE.replace("B-l", "B-I");
    let o = page(B1_LINE, &[a.as_str(), a.as_str(), b.as_str()]);
    assert_eq!(
        changed(&o),
        [(
            2,
            &Decision::Replace {
                text: "B-1".into(),
                readings: vec![0, 1]
            }
        )]
    );
}

#[test]
fn correct_two_pairs_that_disagree_are_a_dispute() {
    let a = B1_LINE.replace("B-l", "B-1");
    let b = B1_LINE.replace("B-l", "B-I");
    let o = page(B1_LINE, &[a.as_str(), a.as_str(), b.as_str(), b.as_str()]);
    let [(2, Decision::Dispute { candidates })] = changed(&o)[..] else {
        panic!("expected one dispute at word 2: {:?}", o.decisions);
    };
    assert_eq!(candidates.len(), 3);
}

#[test]
fn correct_readings_that_all_differ_from_each_other_are_a_dispute() {
    let a = B1_LINE.replace("B-l", "B-1");
    let b = B1_LINE.replace("B-l", "B-I");
    let o = page(B1_LINE, &[a.as_str(), b.as_str()]);
    assert!(matches!(changed(&o)[..], [(2, Decision::Dispute { .. })]));
}

#[test]
fn correct_comparison_is_exact_apart_from_surrounding_whitespace() {
    // Differences the module exists to catch: none of these may fold.
    for (vision, model) in [
        ("B-1", "b-1"),
        ("B-1", "B-l"),
        ("B-1", "B-I"),
        ("OR", "0R"),
        ("Archives.", "Archives"),
        ("don't", "don\u{2019}t"),
        ("co-op", "co\u{2013}op"),
    ] {
        let v = format!("alpha beta gamma delta epsilon {vision} zeta eta theta iota");
        let m = v.replace(vision, model);
        let o = page(&v, &[m.as_str()]);
        assert!(
            matches!(changed(&o)[..], [(5, Decision::Dispute { .. })]),
            "{vision} vs {model}: {:?}",
            o.decisions
        );
    }
    // Surrounding whitespace on either side is not a difference.
    let vision = ["alpha ", " B-1", "\tomega\n"];
    let reading = Reading::new("r", "alpha B-1 omega", 0..3);
    let o = correct(&vision, &[reading], &Params::default()).unwrap();
    assert!(changed(&o).is_empty(), "{:?}", o.decisions);
}

#[test]
fn correct_a_vision_word_missing_from_every_reading_is_never_deleted() {
    let line = "Millbrook - ZZ 12345-6789 on the avenue of art";
    let model = "Millbrook ZZ 12345-6789 on the avenue of art";
    let one = page(line, &[model]);
    let two = page(line, &[model, model]);
    for o in [&one, &two] {
        let [(1, Decision::Dispute { candidates })] = changed(o)[..] else {
            panic!("{:?}", o.decisions);
        };
        assert_eq!(candidates[0], cand(Some("-"), &[Source::Vision]));
        assert_eq!(candidates[1].text, None);
        none(&o.insertions);
    }
    assert_eq!(
        two.votes_for(1),
        [
            WordVote {
                reading: 0,
                vote: Vote::Missing,
                class: Class::InOrder,
                moved: false,
                beside_insertion: false,
            },
            WordVote {
                reading: 1,
                vote: Vote::Missing,
                class: Class::InOrder,
                moved: false,
                beside_insertion: false,
            },
        ]
    );
}

#[test]
fn correct_words_vision_lacks_are_reported_as_insertions_and_never_placed() {
    let line = "Department of the Archives Regional Library Network";
    let model = "RLN Department of the Archives Regional Library Network";
    let o = page(line, &[model, model]);
    none(&changed(&o));
    assert_eq!(
        o.insertions,
        [
            Insertion {
                reading: 0,
                word: 0,
                text: "RLN".into(),
                after_vision: None
            },
            Insertion {
                reading: 1,
                word: 0,
                text: "RLN".into(),
                after_vision: None
            },
        ]
    );
    assert_eq!(o.decisions.len(), 7);
}

#[test]
fn correct_insertion_remembers_the_vision_word_it_follows() {
    let line = "alpha beta gamma delta epsilon zeta eta theta";
    let model = "alpha beta gamma NEW delta epsilon zeta eta theta";
    let o = page(line, &[model]);
    assert_eq!(o.insertions.len(), 1);
    assert_eq!(o.insertions[0].after_vision, Some(2));
    assert_eq!(o.insertions[0].word, 3);
}

#[test]
fn correct_merged_and_split_words_agree_with_vision() {
    let vision = "Complete Templ ate B-l to support the changes you made";
    let merged = "Complete Template B-1 to support the changes you made";
    let o = page(vision, &[merged, merged]);
    assert_eq!(
        changed(&o),
        [(
            3,
            &Decision::Replace {
                text: "B-1".into(),
                readings: vec![0, 1]
            }
        )]
    );
    assert_eq!(
        o.regroups,
        [
            Regroup {
                reading: 0,
                vision: 1..3,
                words: 1..2
            },
            Regroup {
                reading: 1,
                vision: 1..3,
                words: 1..2
            },
        ]
    );

    let vision = "Complete Template B-l to support the changes you made";
    let split = "Complete Templ ate B-1 to support the changes you made";
    let o = page(vision, &[split, split]);
    assert_eq!(changed(&o).len(), 1);
    assert_eq!(o.regroups.len(), 2);
    assert_eq!(o.regroups[0].words, 1..3);
    assert_eq!(
        o.votes_for(1),
        [
            WordVote {
                reading: 0,
                vote: Vote::Same,
                class: Class::InOrder,
                moved: false,
                beside_insertion: false,
            },
            WordVote {
                reading: 1,
                vote: Vote::Same,
                class: Class::InOrder,
                moved: false,
                beside_insertion: false,
            }
        ]
    );
}

#[test]
fn correct_a_reading_that_covers_only_a_middle_span() {
    let vision = "The quick brown fox jumps over the lazy dog near B-l form today";
    let whole = vision.replace("B-l", "B-1");
    let band = "jumps over the lazy dog\nnear B-1";
    let vw = words(vision);
    let readings = [
        Reading::new("whole", &whole, 0..vw.len()),
        Reading::new("band", band, 4..11),
    ];
    let o = correct(&vw, &readings, &Params::default()).unwrap();
    assert_eq!(
        changed(&o),
        [(
            10,
            &Decision::Replace {
                text: "B-1".into(),
                readings: vec![0, 1]
            }
        )]
    );
    assert_eq!(o.votes_for(0).len(), 1, "outside the band: whole page only");
    assert_eq!(o.votes_for(4).len(), 2);
    assert_eq!(o.votes_for(10).len(), 2);
    assert_eq!(o.votes_for(11).len(), 1);

    // The band alone leaves words outside it untouched and disputes inside.
    let o = correct(&vw, &readings[1..], &Params::default()).unwrap();
    assert!(matches!(o.decisions[10], Decision::Dispute { .. }));
    none(o.votes_for(3));
    assert_eq!(o.decisions[3], Decision::Keep);

    // A band that also reads the next word, past its span, has that word as
    // an insertion right after its fix: its vote is beside an insertion and
    // no longer supports the replacement, which becomes a dispute.
    let wider = [
        Reading::new("whole", &whole, 0..vw.len()),
        Reading::new("band", "jumps over the lazy dog\nnear B-1 form", 4..11),
    ];
    let o = correct(&vw, &wider, &Params::default()).unwrap();
    assert!(o.votes_for(10)[1].beside_insertion);
    assert!(matches!(o.decisions[10], Decision::Dispute { .. }));
}

#[test]
fn correct_line_breaks_in_the_reading_do_not_matter() {
    let vision = "in the heading of this notice. Please remember to quote your borrower\ncard number with the items. Please send the listed\nitems within 21 days";
    let model = "in the heading\r\nof this notice. Please remember to quote your borrower card number\n\n   with the items.\nPlease send the listed items within 21 days\n";
    let o = page(vision, &[model, model]);
    assert!(changed(&o).is_empty(), "{:?}", o.decisions);
    assert!(o.insertions.is_empty() && o.discarded.is_empty());
}

#[test]
fn correct_a_reading_with_columns_interleaved_is_discarded_not_applied() {
    // Known limit: alignment is by word order, so a reading that merges two
    // columns onto one line must be given the Vision words in the same order.
    let vision = "alpha bravo charlie delta echo foxtrot golf hotel";
    let o = page(
        vision,
        &["alpha echo bravo foxtrot charlie golf delta hotel"],
    );
    assert_eq!(o.discarded.len(), 1);
    none(&changed(&o));
}

// ---- guardrail -------------------------------------------------------------

#[test]
fn correct_a_garbage_reading_is_discarded_and_the_single_remainder_disputes() {
    let garbage = "Pay this invoice now or else we shall come around tomorrow morning please";
    let fixed = B1_LINE.replace("B-l", "B-1");
    let o = page(B1_LINE, &[garbage, fixed.as_str()]);
    assert_eq!(o.discarded.len(), 1);
    assert_eq!(o.discarded[0].reading, 0);
    assert!(o.discarded[0].fraction > 0.3);
    assert!(matches!(changed(&o)[..], [(2, Decision::Dispute { .. })]));
    // The discarded reading does not vote: one slot per surviving reading.
    assert!(o.votes_for(2).iter().all(|v| v.reading == 1));
    assert_eq!(o.votes_for(2).len(), 1);
    assert!(o.insertions.iter().all(|i| i.reading == 1));
}

#[test]
fn correct_two_garbage_readings_that_agree_cannot_replace_anything() {
    let garbage = "Pay this invoice now or else we shall come around tomorrow morning please";
    let o = page(B1_LINE, &[garbage, garbage]);
    assert_eq!(o.discarded.len(), 2);
    none(&changed(&o));
}

#[test]
fn correct_guardrail_threshold_is_strictly_greater_than() {
    let vision = "a1 b2 c3 d4 e5 f6 g7 h8 i9 j0";
    let three = "a1 b2 c3 d4 e5 f6 g7 ZZ1 ZZ2 ZZ3"; // 3 of 10 differ
    let four = "a1 b2 c3 d4 e5 f6 ZZ0 ZZ1 ZZ2 ZZ3"; // 4 of 10 differ
    none(&page(vision, &[three]).discarded);
    let o = page(vision, &[four]);
    assert_eq!(o.discarded.len(), 1);
    assert_eq!((o.discarded[0].differing, o.discarded[0].total), (4, 10));

    let vw = words(vision);
    let r = [Reading::new("r", four, 0..10)];
    let loose = Params {
        max_change_fraction: 1.0,
        ..Params::default()
    };
    none(&correct(&vw, &r, &loose).unwrap().discarded);
    let r = [Reading::new("r", three, 0..10)];
    let strict = Params {
        max_change_fraction: 0.2,
        ..Params::default()
    };
    assert_eq!(correct(&vw, &r, &strict).unwrap().discarded.len(), 1);
}

#[test]
fn b2_a_short_span_is_discarded_only_when_more_than_min_changed_words_differ() {
    // One fix in a three-word span is 33 %, over the 30 % limit, but it is
    // one word: a short heading must not lose a good correction to the
    // percentage.
    let o = page("Complete Template B-l", &["Complete Template B-1"]);
    none(&o.discarded);
    assert_eq!(changed(&o).len(), 1);
    // Two words differing: still within the default of 2.
    let o = page("Complete Template B-l", &["Complete Templatc B-1"]);
    none(&o.discarded);

    // Three of eight words (37 %) is both over the fraction and over the
    // count: discarded.
    let vision = "a1 b2 c3 d4 e5 f6 g7 h8";
    let o = page(vision, &["a1 b2 c3 d4 e5 ZZ1 ZZ2 ZZ3"]);
    assert_eq!(o.discarded.len(), 1);
    assert_eq!((o.discarded[0].differing, o.discarded[0].total), (3, 8));

    // Three of twenty (15 %) is over the count but not the fraction: kept.
    let long: Vec<String> = (0..20).map(|i| format!("w{i}x")).collect();
    let vision = long.join(" ");
    let mut read = long.clone();
    read[3] = "QQ1".into();
    read[8] = "QQ2".into();
    read[15] = "QQ3".into();
    none(&page(&vision, &[&read.join(" ")]).discarded);
}

#[test]
fn b2_min_changed_words_is_a_parameter_and_zero_restores_the_pure_fraction() {
    let vw = words("Complete Template B-l");
    let r = [Reading::new("r", "Complete Template B-1", 0..3)];
    let pure = Params {
        min_changed_words: 0,
        ..Params::default()
    };
    assert_eq!(correct(&vw, &r, &pure).unwrap().discarded.len(), 1);
    assert_eq!(Params::default().min_changed_words, 2);
}

#[test]
fn b2_a_reading_with_no_words_is_discarded_however_short_the_span() {
    let vw = words("Hello world");
    let r = [Reading::new("r", "  ", 0..2)];
    let o = correct(&vw, &r, &Params::default()).unwrap();
    assert_eq!(o.discarded.len(), 1);
}

#[test]
fn correct_guardrail_ignores_vision_confidence_by_construction() {
    // There is no confidence input: the same reading gets the same verdict.
    let garbage = "Pay this invoice now or else we shall come around tomorrow morning please";
    let a = page(B1_LINE, &[garbage]);
    let b = page(B1_LINE, &[garbage]);
    assert_eq!(a, b);
    assert_eq!(a.discarded.len(), 1);
}

#[test]
fn correct_a_reading_with_no_words_is_discarded_as_unreliable() {
    let o = page(B1_LINE, &["   \n "]);
    assert_eq!(o.discarded.len(), 1);
    assert_eq!(o.discarded[0].fraction, 1.0);
}

// ---- input errors ----------------------------------------------------------

#[test]
fn correct_rejects_bad_thresholds_and_spans() {
    let vw = words(B1_LINE);
    let r = [Reading::new("r", B1_LINE, 0..10)];
    for bad in [f64::NAN, -0.1, 1.5, f64::INFINITY] {
        let p = Params {
            max_change_fraction: bad,
            ..Params::default()
        };
        assert_eq!(correct(&vw, &r, &p), Err(CorrectError::BadThreshold));
    }
    let p = Params::default();
    let (reversed_start, reversed_end) = (5, 4);
    for span in [0..11, reversed_start..reversed_end, 11..12] {
        let r = [Reading::new("r", B1_LINE, span.clone())];
        assert_eq!(
            correct(&vw, &r, &p),
            Err(CorrectError::BadSpan {
                reading: 0,
                span,
                vision_len: 10
            })
        );
    }
    let msg = CorrectError::BadThreshold.to_string();
    assert!(msg.contains("threshold"), "{msg}");
    let _: &dyn Error = &CorrectError::BadThreshold;
}

// ---- property-style test (hand-rolled deterministic generator) -------------

pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[allow(clippy::cast_possible_truncation)] // the modulus is below usize::MAX
    pub(super) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const ALPHABET: &[char] = &[
    'a', 'b', 'c', 'K', '-', '1', 'l', 'I', '0', 'O', '.', ',', '5', 'x', 'e', '\u{e9}',
];

fn random_word(rng: &mut Rng) -> String {
    (0..=rng.below(7))
        .map(|_| ALPHABET[rng.below(ALPHABET.len())])
        .collect()
}

/// Light corruption: substitutions, drops, extra words, joins, splits.
fn corrupt(rng: &mut Rng, src: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < src.len() {
        let w = &src[i];
        match rng.below(100) {
            0..=3 => {
                let mut cs: Vec<char> = w.chars().collect();
                let k = rng.below(cs.len().max(1));
                if let Some(c) = cs.get_mut(k) {
                    *c = ALPHABET[rng.below(ALPHABET.len())];
                }
                out.push(cs.into_iter().collect());
            }
            4..=5 => {}
            6..=7 => {
                out.push(w.clone());
                out.push(random_word(rng));
            }
            8..=9 if i + 1 < src.len() => {
                out.push(format!("{w}{}", src[i + 1]));
                i += 1;
            }
            10..=11 if w.chars().count() >= 2 => {
                let cut = w.char_indices().nth(1).map_or(0, |(b, _)| b);
                out.push(w[..cut].to_owned());
                out.push(w[cut..].to_owned());
            }
            _ => out.push(w.clone()),
        }
        i += 1;
    }
    out
}

/// Join with randomly chosen separators (spaces, newlines, CRLF).
fn flow(rng: &mut Rng, ws: &[String]) -> String {
    let mut s = String::new();
    for (i, w) in ws.iter().enumerate() {
        if i > 0 {
            s.push_str(["  ", " ", "\n", "\r\n", " \n "][rng.below(5)]);
        }
        s.push_str(w);
    }
    s
}

fn check_ops_cover_once(ops: &[Op], nv: usize, nh: usize) {
    let (mut v_seen, mut h_seen) = (vec![0u8; nv], vec![0u8; nh]);
    for op in ops {
        let (vs, hs) = match op {
            Op::Same { v, h } | Op::Sub { v, h } => (*v..*v + 1, *h..*h + 1),
            Op::DelV { v } => (*v..*v + 1, 0..0),
            Op::InsH { h } => (0..0, *h..*h + 1),
            Op::Merge { v, h } => (v.clone(), *h..*h + 1),
            Op::Split { v, h } => (*v..*v + 1, h.clone()),
        };
        vs.for_each(|i| v_seen[i] += 1);
        hs.for_each(|i| h_seen[i] += 1);
    }
    assert!(v_seen.iter().all(|&c| c == 1), "vision coverage {v_seen:?}");
    assert!(
        h_seen.iter().all(|&c| c == 1),
        "reading coverage {h_seen:?}"
    );
}

#[test]
fn correct_property_votes_slots_and_identity() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut aligner = Aligner::new();
    // (kept readings, discarded readings, regroups, insertions, non-keep decisions)
    let mut seen = (0, 0, 0, 0, 0);
    for case in 0..300 {
        let n = rng.below(41);
        let vision: Vec<String> = (0..n).map(|_| random_word(&mut rng)).collect();

        // Aligner alone: every word on both sides appears in exactly one op.
        let noisy = corrupt(&mut rng, &vision);
        let ops = aligner.align(&vision, &noisy).unwrap().to_vec();
        check_ops_cover_once(&ops, vision.len(), noisy.len());
        let same = aligner.align(&vision, &vision).unwrap();
        assert!(
            same.iter()
                .enumerate()
                .all(|(i, op)| *op == Op::Same { v: i, h: i }),
            "case {case}: self-alignment"
        );

        // Whole pipeline with several readings over random spans.
        let mut readings = Vec::new();
        for r in 0..=rng.below(4) {
            let start = rng.below(n + 1);
            let end = start + rng.below(n - start + 1);
            let noisy_span = corrupt(&mut rng, &vision[start..end]);
            let text = flow(&mut rng, &noisy_span);
            readings.push(Reading::new(format!("r{r}"), &text, start..end));
        }
        let o = correct(&vision, &readings, &Params::default()).unwrap();
        assert_eq!(o.decisions.len(), n, "case {case}");
        seen.0 += readings.len() - o.discarded.len();
        seen.1 += o.discarded.len();
        seen.2 += o.regroups.len();
        seen.3 += o.insertions.len();
        seen.4 += o.decisions.iter().filter(|d| **d != Decision::Keep).count();
        let kept = |r: usize| !o.discarded.iter().any(|d| d.reading == r);
        for i in 0..n {
            let expect: Vec<usize> = readings
                .iter()
                .enumerate()
                .filter(|(r, rd)| kept(*r) && rd.span().contains(&i))
                .map(|(r, _)| r)
                .collect();
            let got: Vec<usize> = o.votes_for(i).iter().map(|v| v.reading).collect();
            assert_eq!(got, expect, "case {case}, word {i}");
            if expect.is_empty() {
                assert_eq!(o.decisions[i], Decision::Keep, "case {case}, word {i}");
            }
        }

        // A reading identical to Vision (any line breaks, any span) keeps.
        let start = rng.below(n + 1);
        let end = start + rng.below(n - start + 1);
        let text = flow(&mut rng, &vision[start..end]);
        let ident = [
            Reading::new("whole", &flow(&mut rng, &vision), 0..n),
            Reading::new("part", &text, start..end),
        ];
        let o = correct(&vision, &ident, &Params::default()).unwrap();
        assert!(
            o.decisions.iter().all(|d| *d == Decision::Keep),
            "case {case}"
        );
        assert!(o.insertions.is_empty() && o.discarded.is_empty() && o.regroups.is_empty());
        assert!((0..n).all(|i| o.votes_for(i).iter().all(|v| v.vote == Vote::Same)));
    }
    // The generator really exercised every path.
    let (kept, discarded, regroups, insertions, changed) = seen;
    assert!(kept > 100 && discarded > 0, "{seen:?}");
    assert!(regroups > 0 && insertions > 0 && changed > 0, "{seen:?}");
}

mod beside;
mod count;
mod differential;
mod filler;
mod moved;
mod reference;
mod reordered;
