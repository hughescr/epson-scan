//! The fill-equal rule ([`differ_only_in_fill`]): a reading's word that
//! differs from Vision's only in the length or characters of a fill run
//! (leader dots, the underscores of a blank, a rule) votes `Same`. Every case
//! goes through the pipeline's real decision function and every property of
//! the differential test (`compare`), which holds the rule to be the only
//! difference from the same code with the rule off (`Compared::parent`, the
//! behaviour before the rule).

use super::differential::{Compared, Fate, Page};
use super::moved::{applied, fates};
use super::*;
use crate::correct::fill::differ_only_in_fill;
use crate::pipeline::Applied;

/// Every word kept, at least one by the rule, and no reading discarded.
fn all_kept(page: &Page, c: &Compared) {
    assert!(c.fill_same.iter().any(|&f| f), "the rule applied");
    assert_eq!(c.outcome.discarded, []);
    for (w, f) in c.current.iter().enumerate() {
        assert_eq!(*f, Fate::Keep, "word {w} {:?}", page.words[w]);
        assert_eq!(applied(page, c, w), Applied::Keep);
        assert!(
            c.outcome.votes_for(w).iter().all(|v| v.vote == Vote::Same),
            "word {w}"
        );
    }
}

/// Every word's fate is the one it has with the rule off, or `Keep`: never
/// a replacement, a held replacement or a dispute the rule-off code does not
/// make.
fn parent_or_keep(page: &Page, c: &Compared) {
    for (w, f) in c.current.iter().enumerate() {
        assert!(
            *f == c.parent[w] || *f == Fate::Keep,
            "word {w} {:?}: {} with the rule off, now {}",
            page.words[w],
            c.parent[w].short(),
            f.short()
        );
    }
}

/// The rule changed nothing: the same fates and votes as with it off.
fn unchanged(page: &Page, c: &Compared) {
    assert!(c.fill_same.iter().all(|&f| !f), "{:?}", page.words);
    assert_eq!(c.current, c.parent, "{:?}", page.words);
}

#[test]
fn glued_leaders_of_different_lengths_are_the_same_word() {
    let (page, c) = fates(
        "Preface.........3 / Early winters.............11",
        &[
            "Preface..............3\nEarly winters.....11",
            "Preface.....3\nEarly winters..........................11",
            "Preface\u{2026}\u{2026}3\nEarly winters\u{00b7}\u{00b7}\u{00b7}\u{00b7}11",
        ],
    );
    all_kept(&page, &c);
    // With the rule off they were count disputes over the dots.
    assert_eq!(c.parent[0], Fate::CountDispute);
    assert_eq!(c.parent[2], Fate::CountDispute);
}

#[test]
fn whole_word_fill_runs_and_blanks_are_the_same_word() {
    // Around enough unchanged text that the readings pass the guardrail,
    // which counts the words as they are.
    let text = "Please complete every part of this form in ink and sign below";
    let (page, c) = fates(
        &format!("{text} / Name:______ Date:________ / ........ / ---------- / ====="),
        &[
            &format!("{text}\nName:___________ Date:____\n...\n\u{2500}\u{2500}\u{2500}\n========"),
            &format!(
                "{text}\nName:____ Date:__________\n\u{2026}\u{2026}\n\u{2014}\u{2014}\u{2014}\u{2014}\n==="
            ),
        ],
    );
    all_kept(&page, &c);
    assert!(c.fill_same[c.fill_same.len() - 5..].iter().all(|&f| f));
}

#[test]
fn an_ellipsis_in_prose_is_the_same_word_and_a_missing_one_is_not() {
    let (page, c) = fates(
        "and then... the lights went out",
        &[
            "and then..... the lights went out",
            "and then\u{2026} the lights went out",
        ],
    );
    all_kept(&page, &c);
    // `wait...` against `wait`: no fill run on one side, as before.
    let (page, c) = fates(
        "and then... the lights went out",
        &[
            "and then the lights went out",
            "and then the lights went out",
        ],
    );
    unchanged(&page, &c);
    assert_ne!(c.current[1], Fate::Keep);
}

#[test]
fn a_reader_with_only_the_leader_s_length_different_confirms_vision() {
    // Two readers agree on another page number; a third reads Vision's
    // number with another leader. That reader confirms Vision's word: no
    // replacement (as a reader agreeing with Vision always stops one).
    let (page, c) = fates(
        "Appendix.....17 / Index 12",
        &[
            "Appendix.....12\nIndex 12",
            "Appendix.....12\nIndex 12",
            "Appendix\u{2026}17\nIndex 12",
        ],
    );
    assert_eq!(c.parent[0], Fate::Replace("Appendix.....12".into()));
    assert!(c.fill_same[0]);
    assert_eq!(c.current[0], Fate::Dispute);
    assert_eq!(applied(&page, &c, 0), Applied::Dispute);
    parent_or_keep_or_dispute(&page, &c);
    // With a longer leader the rule-off code made it a count dispute over
    // the dots; now it is a plain dispute over the page number.
    let (page, c) = fates(
        "Appendix.....17 / Index 12",
        &[
            "Appendix.....12\nIndex 12",
            "Appendix.....12\nIndex 12",
            "Appendix..........17\nIndex 12",
        ],
    );
    assert_eq!(c.parent[0], Fate::CountDispute);
    assert_eq!(c.current[0], Fate::Dispute);
    parent_or_keep_or_dispute(&page, &c);
    // Without that reader, the replacement is made as before.
    let (page, c) = fates(
        "Appendix.....17 / Index 12",
        &["Appendix.....12\nIndex 12", "Appendix.....12\nIndex 12"],
    );
    unchanged(&page, &c);
    assert_eq!(c.current[0], Fate::Replace("Appendix.....12".into()));
}

/// As [`parent_or_keep`], but a replacement with the rule off may also be a
/// dispute now, where a reader confirms Vision's word by the rule.
fn parent_or_keep_or_dispute(page: &Page, c: &Compared) {
    for (w, f) in c.current.iter().enumerate() {
        let confirmed = c.fill_same[w] && *f == Fate::Dispute;
        assert!(
            *f == c.parent[w] || *f == Fate::Keep || confirmed,
            "word {w} {:?}: {} with the rule off, now {}",
            page.words[w],
            c.parent[w].short(),
            f.short()
        );
    }
}

#[test]
fn a_count_beside_a_leader_is_still_a_count_dispute() {
    let (page, c) = fates(
        "Fees.......100 / Index 12",
        &["Fees....1000\nIndex 12", "Fees..........1000\nIndex 12"],
    );
    unchanged(&page, &c);
    assert_eq!(c.current[0], Fate::CountDispute);
    // A star mask on a page that also has a leader.
    let (page, c) = fates(
        "Account ***-**-0418 / Contents.......2",
        &[
            "Account ***-***-0418\nContents..2",
            "Account ***-***-0418\nContents...........2",
        ],
    );
    assert_eq!(c.current[1], Fate::CountDispute);
    assert!(!c.fill_same[1]);
    // `Contents..2` has two dots, no run: as before, a count dispute.
    assert_eq!(c.current[2], c.parent[2]);
    assert_eq!(c.current[2], Fate::CountDispute);
    parent_or_keep(&page, &c);
}

#[test]
fn bullets_mask_digits_and_are_never_fill() {
    let (page, c) = fates(
        "Card \u{2022}\u{2022}\u{2022}\u{2022}1234",
        &[
            "Card \u{2022}\u{2022}\u{2022}1234",
            "Card \u{2022}\u{2022}\u{2022}1234",
        ],
    );
    unchanged(&page, &c);
    assert_eq!(c.current[1], Fate::CountDispute);
    let (page, c) = fates(
        "Card \u{2219}\u{2219}\u{2219}\u{2219}1234",
        &[
            "Card \u{2219}\u{2219}\u{2219}\u{2219}\u{2219}1234",
            "Card \u{2219}\u{2219}\u{2219}\u{2219}\u{2219}1234",
        ],
    );
    unchanged(&page, &c);
    assert_eq!(c.current[1], Fate::CountDispute);
}

#[test]
fn dashes_between_letters_or_digits_are_separators() {
    for (vision, read) in [
        ("A---B", "A----B"),
        ("A---12", "A----12"),
        ("12--34", "12---34"),
    ] {
        let (page, c) = fates(vision, &[read, read]);
        unchanged(&page, &c);
        assert_eq!(c.current[0], Fate::CountDispute, "{vision}");
    }
    // A changed digit after a separator is decided as before.
    let (page, c) = fates("A---12", &["A---13", "A---13"]);
    unchanged(&page, &c);
}

#[test]
fn a_decimal_point_or_minus_sign_beside_a_leader_is_text() {
    for (vision, read) in [
        ("Total\u{2026}.50", "Total\u{2026}50"),
        ("Balance...-5", "Balance...5"),
        (
            "Balance\u{2014}\u{2014}\u{2014}-5",
            "Balance\u{2014}\u{2014}\u{2014}5",
        ),
        ("end._____", "end_____"),
        ("Total.....12", "Total......12."),
    ] {
        assert!(!differ_only_in_fill(vision, read), "{vision} {read}");
        let (page, c) = fates(vision, &[read, read]);
        unchanged(&page, &c);
    }
}

#[test]
fn two_dots_against_a_run_and_mixed_families_are_unchanged() {
    for (vision, read) in [
        ("Preface..3", "Preface.......3"),
        ("Total.....100", "Total_____100"),
        ("......", "______"),
    ] {
        let (page, c) = fates(vision, &[read, read]);
        unchanged(&page, &c);
        assert_ne!(c.current[0], Fate::Keep, "{vision}");
    }
}

/// The cases the review of the earlier design (fill runs set aside before
/// alignment) demonstrated, each with Vision's text and two or three
/// readings: every word's fate is the one before the rule, or `Keep`, or a
/// dispute where a reader confirms Vision's word.
const REVIEW_PROBES: &[(&str, &[&str])] = &[
    // A partial `Missing` became a shorter replacement.
    (
        "Description.....12",
        &["Description", "Description ......."],
    ),
    (
        "Description.....12.....confirmed",
        &["Description confirmed", "Description........confirmed"],
    ),
    // Folding hid a count dispute in another piece.
    ("T0tal.....100", &["Total ... 1000", "Total ...... 1000"]),
    // ... and a confirming reader.
    (
        "Total.....100",
        &["Totol ... 100", "Totol ..... 100", "Total ... 1000"],
    ),
    (
        "Total.....100",
        &["Totol ... 100", "Totol ..... 100", "Total ... 101"],
    ),
    ("Description.....7", &["Description 4", "Description 4"]),
    // Edge equivalence hid `.12` against `12`, `-5` against `5`.
    ("Total.....1.50", &["Total .1.50", "Total 1.50"]),
    ("Balance ... -5", &["Balance ... 5", "Balance ... 5"]),
    // Bullets in the fill list broke mask protection.
    (
        "Card \u{2022}\u{2022}\u{2022}\u{2022}1234",
        &[
            "Card \u{2022}\u{2022}\u{2022}1234",
            "Card \u{2022}\u{2022}\u{2022}1234",
        ],
    ),
    (
        "No. .... 1.50 .... U.S. e.g.",
        &["No 1.50 U.S e.g.", "No 1.50 U.S e.g."],
    ),
    // Dashes in an identifier.
    ("A---B", &["A----B", "A----B"]),
    ("A---12", &["A---13", "A---13"]),
    // Dropping fill shrank the guardrail's denominator.
    (
        "Title A .... 12 / Title B .... 21",
        &["Title A 21 Title B 12", "Title A 21 Title B 12"],
    ),
    (
        "Amber ... Alpha12 / Cider ... Cedar13 | Bravo ... Birch14 / Delta ... Dates15",
        &[
            "Amber Alpha12 Bravo Birch14 Cider Cedar13 Delta Dates15",
            "Amber Alpha12 Bravo Birch14 Cider Cedar13 Delta Dates15",
        ],
    ),
    (
        "Title .... Alpha12 End 150",
        &["Title Alpha13 End 151", "Title Alpha13 End 151"],
    ),
    (
        "Title .... Alpha12 End 150",
        &[
            "Title .... Alpha13 End 151",
            "Title Alpha13 End 151",
            "Title Alpha13 End 151",
        ],
    ),
    ("Conclude. / . / . / . / -5", &["Conclude 5", "Conclude 5"]),
    (
        "Mark -5 10-20 2024-01-03 ISBN-978-0-11-000222-3 555-1212 x--y caf\u{e9}\u{2014}\u{65e5}",
        &[
            "Mark -5 10-21 2024-01-04 ISBN-978-0-11-000222-4 555-1312 x--y caf\u{e9}\u{2014}\u{65e5}",
            "Mark -5 10-21 2024-01-04 ISBN-978-0-11-000222-4 555-1312 x--y caf\u{e9}\u{2014}\u{65e5}",
        ],
    ),
    // Fill-length disagreement rewrote Vision's fill.
    (
        "Pr\u{e9}face\u{2026}\u{ff11}\u{ff12} / \u{e9}\u{2e3b}\u{7532} / \u{97f3}\u{2025}.\u{6a02} / A===B / A~~~B / \u{2022} \u{2022} \u{2022} / 10 - - - 20",
        &[
            "Pr\u{e9}face...\u{ff11}\u{ff13} \u{e9} \u{7532} \u{97f3} \u{6a02} A B A B 10 20",
            "Pr\u{e9}face......\u{ff11}\u{ff13} \u{e9} \u{7532} \u{97f3} \u{6a02} A B A B 10 20",
        ],
    ),
    ("I wait... you go", &["I wait you go", "I wait you go"]),
    (
        "Name.. / ..... / Total",
        &["Nam..e...... Totel", "Nam..e.... Totel"],
    ),
];

#[test]
fn the_review_s_probes_are_decided_as_before_or_more_conservatively() {
    for (vision, readings) in REVIEW_PROBES {
        let (page, c) = fates(vision, readings);
        parent_or_keep_or_dispute(&page, &c);
    }
}

#[test]
fn the_review_s_probes_make_no_new_replacement_and_delete_nothing() {
    // `T0tal.....100`: the count dispute in `1000` is seen (the rule-off
    // fate), never hidden by the leader.
    let (_, c) = fates("T0tal.....100", &["Total ... 1000", "Total ...... 1000"]);
    assert!(!matches!(c.current[0], Fate::Replace(_)), "{:?}", c.current);
    // `A---B` against `A----B`: a count dispute, never `A--B`.
    let (_, c) = fates("A---B", &["A----B", "A----B"]);
    assert_eq!(c.current[0], Fate::CountDispute);
    // `Description.....12` read without its number: nothing shorter replaces
    // it.
    let (_, c) = fates(
        "Description.....12",
        &["Description", "Description ......."],
    );
    assert!(!matches!(c.current[0], Fate::Replace(_)), "{:?}", c.current);
    // Readings that take Vision's lines in another order stay class B, with
    // their counts unchanged by any leader.
    let (_, c) = fates(
        "Title A .... 12 / Title B .... 21",
        &["Title A 21 Title B 12", "Title A 21 Title B 12"],
    );
    for f in &c.current {
        assert!(!matches!(f, Fate::Replace(_)), "{:?}", c.current);
    }
}

#[test]
fn the_review_s_page_number_searches_make_no_cross_replacement() {
    // The review searched tables of contents whose readers drop the leaders
    // and take the lines in other orders, some with only some titles or
    // numbers read, for a page number replaced by another line's (`12` by
    // `13`), and for readings moved from class B into class A by leaders
    // that no longer counted. `compare` holds every case to the rule-off
    // code's outcome (class B readings included) but for fill-equal votes.
    let numbers = ["12", "13", "13", "14"];
    for titles in [["A", "B", "A", "B"], ["A", "B", "C", "D"]] {
        for glue in [false, true] {
            let vision = (0..4)
                .map(|i| {
                    let gap = if glue { "" } else { " " };
                    format!("Title {}{gap}....{gap}{}", titles[i], numbers[i])
                })
                .collect::<Vec<_>>()
                .join(" / ");
            let page = Page::parse(&vision);
            for order in [[1, 0, 2, 3], [0, 2, 1, 3], [2, 3, 0, 1], [0, 3, 1, 2]] {
                for (title_mask, number_mask) in [(15, 15), (15, 7), (7, 15), (5, 10), (10, 5)] {
                    let mut words = Vec::new();
                    for i in order {
                        if title_mask & (1 << i) != 0 {
                            words.push("Title");
                            words.push(titles[i]);
                        }
                        if number_mask & (1 << i) != 0 {
                            words.push(numbers[i]);
                        }
                    }
                    let text = words.join(" ");
                    let readings = [
                        Reading::new("a", &text, 0..page.words.len()),
                        Reading::new("b", &text, 0..page.words.len()),
                    ];
                    let c = super::differential::compare(&page, &readings, &|| {
                        format!("{vision} | {text}")
                    });
                    for (w, word) in page.words.iter().enumerate() {
                        if let Fate::Replace(t) = &c.current[w] {
                            let cross = numbers.iter().any(|n| t.ends_with(n))
                                && !t.ends_with(&word[word.len() - 2..]);
                            assert!(!cross, "{vision} | {text}: {word:?} -> {t:?}");
                        }
                    }
                }
            }
        }
    }
    // Leaders that differ only in length leave the class of a re-ordered
    // reading as it was.
    for dotted in [".....", "..........", "\u{2026}"] {
        let vision =
            "First.....12 | Second.....13 | Target ... 100 Anchor ... Final Extra | More notes";
        let text = format!(
            "Second{dotted}13 First{dotted}12 Target ... 101 Anchor ... Final Extra More notes"
        );
        let (page, c) = fates(vision, &[&text, &text]);
        parent_or_keep_or_dispute(&page, &c);
        // `100` is decided as before the rule: the leaders' lengths count
        // toward the guardrail as any difference does.
        let at = page.words.iter().position(|w| w == "100").unwrap();
        assert_eq!(c.current[at], c.parent[at], "{dotted}: {:?}", c.current);
    }
}

#[test]
fn a_page_of_many_glued_leaders_is_corrected_as_before() {
    // The earlier design cut every word into pieces, doubling the alignment
    // table past its limit; the rule cuts nothing.
    let words = vec!["a...b"; 3000];
    let text = words.join(" ");
    let r = Reading::new("r", &text, 0..words.len());
    let o = correct(&words, &[r], &Params::default()).unwrap();
    assert!(o.decisions.iter().all(|d| *d == Decision::Keep));
    let mut longer = words.clone();
    longer[7] = "a.....b";
    longer[2900] = "a\u{2026}b";
    let r = Reading::new("r", &longer.join(" "), 0..words.len());
    let o = correct(&words, &[r], &Params::default()).unwrap();
    assert_eq!(o.discarded, []);
    assert!(o.decisions.iter().all(|d| *d == Decision::Keep));
    assert!((0..words.len()).all(|w| o.votes_for(w)[0].vote == Vote::Same));
}

#[test]
fn a_class_b_reading_whose_word_differs_only_in_fill_votes_same() {
    // Vision lists two columns one after the other; the readers read them
    // row by row (class B), one with a longer leader in one cell.
    let vision =
        "Alpha.....1 / Bravo.....2 / Charlie.....3 | Delta.....4 / Echo.....5 / Foxtrot.....6";
    let (page, c) = fates(
        vision,
        &[
            "Alpha.....1 Delta.....4 Bravo..........2 Echo.....5 Charlie.....3 Foxtrot.....6",
            "Alpha.....1 Delta.....4 Bravo.....2 Echo.....5 Charlie.....3 Foxtrot.....6",
        ],
    );
    assert_eq!(c.outcome.reordered.len(), 2, "{:?}", c.outcome);
    for w in 0..page.words.len() {
        let votes = c.outcome.votes_for(w);
        assert_eq!(votes.len(), 2, "word {w}: {votes:?}");
        assert!(
            votes
                .iter()
                .all(|v| v.vote == Vote::Same && v.class == Class::Reordered)
        );
    }
    all_kept(&page, &c);
    // With the rule off the cell's vote was a text that no replacement
    // could use, or none.
    assert!(c.fill_same[1]);
}

#[test]
fn a_reading_whose_leaders_all_differ_is_still_set_aside_by_the_guardrail() {
    // The guardrail counts the words as they are: a reader whose every
    // leader differs in length from Vision's differs in every word, and is
    // set aside as before the rule (a known limit, DESIGN.md).
    let vision = "Preface.....1 / Contents.....3 / Index.....9";
    let (page, c) = fates(
        vision,
        &["Preface..........1 Contents..........3 Index..........9"],
    );
    unchanged(&page, &c);
    assert_eq!(c.outcome.discarded.len(), 1);
}
