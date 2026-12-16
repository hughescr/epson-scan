//! Moved texts: a reading that takes the cells of a small table in another
//! order passes the guardrail in Vision's order when few words differ, and
//! two such readings "agree" on each other's cells. A moved text disputes
//! but never supports a replacement. Every case goes through the pipeline's
//! real decision function and is checked against the frozen reference (called
//! `main` in the comments).

use super::differential::{Compared, Fate, Page, Scope, compare, reading};
use super::*;
use crate::pipeline::{Applied, decide_word};

/// Page readings `texts` of `vision` (`|` a block break, `/` a line break),
/// compared with the frozen reference.
pub(super) fn fates(vision: &str, texts: &[&str]) -> (Page, Compared) {
    let page = Page::parse(vision);
    let readings: Vec<Reading> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| reading(&page, &format!("r{i}"), Scope::Page, t))
        .collect();
    let compared = compare(&page, &readings, &|| format!("{vision} | {texts:?}"));
    (page, compared)
}

/// The fate `decide_word` gives word `w`.
pub(super) fn applied(page: &Page, c: &Compared, w: usize) -> Applied {
    decide_word(
        &page.words[w],
        &c.outcome.decisions[w],
        c.outcome.votes_for(w),
    )
}

/// Whether every vote on word `w` with a different text is moved.
fn all_moved(c: &Compared, w: usize) -> bool {
    c.outcome
        .votes_for(w)
        .iter()
        .filter(|v| matches!(v.vote, Vote::Different(_)))
        .all(|v| v.moved)
}

#[test]
fn a_two_by_two_table_read_row_by_row_does_not_swap_its_cells() {
    // Vision lists the table by column; both readers read it row by row.
    let row_by_row = "100 120 110 130";
    let (page, c) = fates("100 / 110 | 120 / 130", &[row_by_row, row_by_row]);
    // Two of four words differ: the readings pass the guardrail in Vision's
    // order, and `main` swaps the middle cells.
    assert!(c.outcome.discarded.is_empty() && c.outcome.reordered.is_empty());
    assert_eq!(c.reference[1], Fate::Replace("120".into()));
    assert_eq!(c.reference[2], Fate::Replace("110".into()));
    for w in [1, 2] {
        assert!(all_moved(&c, w), "{:?}", c.outcome.votes_for(w));
        assert_eq!(applied(&page, &c, w), Applied::Dispute);
        assert_eq!(c.current[w], Fate::Dispute);
    }
    assert_eq!(c.current[0], Fate::Keep);
    assert_eq!(c.current[3], Fate::Keep);
}

#[test]
fn a_swap_of_a_cell_vision_misread_is_still_recognised_from_either_side() {
    // Vision misread 1100 as 11O0. Word 1's reading, 1200, is Vision's text
    // of word 2 (taken); word 2's reading, 1100, matches no Vision word, but
    // Vision's 1200 turns up in the readings at word 1 (displaced).
    let row_by_row = "1000 1200 1100 1300";
    let (page, c) = fates("1000 / 11O0 | 1200 / 1300", &[row_by_row, row_by_row]);
    assert_eq!(c.reference[1], Fate::Replace("1200".into()));
    assert_eq!(c.reference[2], Fate::Replace("1100".into()));
    for w in [1, 2] {
        assert!(all_moved(&c, w), "{:?}", c.outcome.votes_for(w));
        assert_eq!(applied(&page, &c, w), Applied::Dispute);
    }
}

#[test]
fn a_swap_of_two_cells_vision_both_misread_is_not_recognised() {
    // The limit: the moved texts match no Vision text, exactly or by a
    // count, so the swap replaces as in `main`.
    let row_by_row = "1000 1200 1100 1300";
    let (_, c) = fates("1000 / 11O0 | 12O0 / 1300", &[row_by_row, row_by_row]);
    assert_eq!(c.current[1], c.reference[1]);
    assert_eq!(c.current[1], Fate::Replace("1200".into()));
    assert_eq!(c.current[2], Fate::Replace("1100".into()));
}

#[test]
fn wider_and_taller_tables_read_row_by_row_replace_nothing() {
    for (vision, row_by_row) in [
        // Two rows, three columns.
        (
            "100 / 110 | 120 / 130 | 101 / 111",
            "100 120 101 110 130 111",
        ),
        // Three rows, two columns.
        (
            "100 / 110 / 120 | 130 / 101 / 111",
            "100 130 110 101 120 111",
        ),
        // The same with a heading and a footer around them.
        (
            "Annual Summary | 100 / 110 | 120 / 130 | 101 / 111 | please retain this statement for your records",
            "Annual Summary 100 120 101 110 130 111 please retain this statement for your records",
        ),
        (
            "Annual Summary | 100 / 110 / 120 | 130 / 101 / 111 | please retain this statement for your records",
            "Annual Summary 100 130 110 101 120 111 please retain this statement for your records",
        ),
    ] {
        let (page, c) = fates(vision, &[row_by_row, row_by_row]);
        if vision.starts_with("Annual") {
            // Enough text around the table passes the guardrail in Vision's
            // order, and `main` swaps cells.
            assert!(c.outcome.reordered.is_empty(), "{vision}");
            assert!(
                c.reference.iter().any(|f| matches!(f, Fate::Replace(_))),
                "{vision}: {:?}",
                c.reference
            );
        } else {
            // The table alone fails in Vision's order and is kept
            // re-ordered (class B).
            assert_eq!(c.outcome.reordered.len(), 2, "{vision}");
        }
        for w in 0..page.words.len() {
            assert!(
                !matches!(c.current[w], Fate::Replace(_)),
                "{vision}: word {w} {:?}",
                c.current[w]
            );
        }
    }
}

#[test]
fn three_rotated_cells_replace_nothing() {
    // Each reader reads the three cells of a row one place round, inside
    // enough text that the reading passes the guardrail in Vision's order.
    let vision = "Annual Summary | 100 | 110 | 120 | please retain this statement for your records";
    let rotated = "Annual Summary 110 120 100 please retain this statement for your records";
    let (page, c) = fates(vision, &[rotated, rotated]);
    assert!(c.outcome.discarded.is_empty() && c.outcome.reordered.is_empty());
    let cells = 2..5;
    assert!(
        cells
            .clone()
            .any(|w| matches!(c.reference[w], Fate::Replace(_))),
        "{:?}",
        c.reference
    );
    for w in cells {
        assert!(
            !matches!(c.current[w], Fate::Replace(_)),
            "word {w}: {:?}",
            c.current[w]
        );
        assert!(
            !matches!(applied(&page, &c, w), Applied::Replace(_)),
            "word {w}"
        );
    }
}

#[test]
fn a_fix_whose_text_the_readers_also_read_in_its_own_place_still_replaces() {
    // Vision `100 / 1O0`: the readers read 100 twice. The other 100 is read
    // in its own place, so the text is not moved.
    let (page, c) = fates("100 / 1O0", &["100 100", "100 100"]);
    assert!(!all_moved(&c, 1));
    assert_eq!(applied(&page, &c, 1), Applied::Replace("100".into()));
    assert_eq!(c.current[1], Fate::Replace("100".into()));
    assert_eq!(c.current[0], Fate::Keep);
}

#[test]
fn a_one_word_reading_that_corrects_vision_still_replaces() {
    let (page, c) = fates("Totl", &["Total", "Total"]);
    assert_eq!(applied(&page, &c, 0), Applied::Replace("Total".into()));
    let (page, c) = fates("Annual Reprot", &["Annual Report", "Annual Report"]);
    assert_eq!(applied(&page, &c, 1), Applied::Replace("Report".into()));
}

#[test]
fn a_one_word_reading_is_moved_when_it_also_holds_the_word_s_own_text() {
    // A one-word span has no other Vision word to take a text from, but a
    // reading that also has the word's own text (here but for a count)
    // unpaired has displaced it.
    for texts in [
        ["1200 10000000", "1200 10000000"],
        ["10000000 1200", "10000000 1200"],
    ] {
        let (page, c) = fates("1000", &texts);
        assert_eq!(c.outcome.insertions.len(), 2, "{texts:?}");
        assert!(all_moved(&c, 0), "{:?}", c.outcome.votes_for(0));
        assert_eq!(applied(&page, &c, 0), Applied::Dispute);
        assert_eq!(c.reference[0], Fate::Replace("1200".into()));
    }
}

#[test]
fn a_swap_that_also_changes_word_boundaries_or_punctuation_is_not_seen() {
    // Limits (module docs): the swapped texts are no Vision word's, exactly
    // or but for a count, so the cells are swapped as in the reference.
    let row = "12000 11 000";
    let (page, c) = fates("11000 | 12 000", &[row, row]);
    assert_eq!(applied(&page, &c, 0), Applied::Replace("12000".into()));
    assert_eq!(applied(&page, &c, 1), Applied::Replace("11".into()));
    let row = "120,00 110,00";
    let (page, c) = fates("110.00 | 120.00", &[row, row]);
    assert_eq!(applied(&page, &c, 0), Applied::Replace("120,00".into()));
    assert_eq!(applied(&page, &c, 1), Applied::Replace("110,00".into()));
}

#[test]
fn a_table_read_row_by_row_that_fails_in_vision_s_order_is_class_b_and_replaces_nothing() {
    // Three by three: too many words differ in Vision's order, and the
    // reading is kept re-ordered, which confirms every cell.
    let vision = "100 / 110 / 120 | 130 / 101 / 111 | 121 / 131 / 102";
    let row_by_row = "100 130 121 110 101 131 120 111 102";
    let (page, c) = fates(vision, &[row_by_row, row_by_row]);
    assert_eq!(c.outcome.reordered.len(), 2, "{:?}", c.outcome.discarded);
    for w in 0..page.words.len() {
        assert_eq!(c.current[w], Fate::Keep, "word {w}");
    }
}

#[test]
fn a_moved_supporter_handed_to_decide_word_stops_a_replacement() {
    let replace = Decision::Replace {
        text: "120".into(),
        readings: vec![0, 1],
    };
    let vote = |reading, moved| WordVote {
        reading,
        vote: Vote::Different("120".into()),
        class: Class::InOrder,
        moved,
        beside_insertion: false,
    };
    assert_eq!(
        decide_word("110", &replace, &[vote(0, true), vote(1, false)]),
        Applied::Dispute
    );
    assert_eq!(
        decide_word("110", &replace, &[vote(0, false), vote(1, false)]),
        Applied::Replace("120".into())
    );
    // Two supporters whose votes are not moved are enough.
    let replace = Decision::Replace {
        text: "120".into(),
        readings: vec![0, 1, 2],
    };
    assert_eq!(
        decide_word(
            "110",
            &replace,
            &[vote(0, false), vote(1, true), vote(2, false)]
        ),
        Applied::Replace("120".into())
    );
}
