//! Class-B readings: pages and reading sets that each must be decided as
//! `main` (the frozen reference) decides them or more conservatively, and
//! what a class-B reading may do.

// Slices of one line or one block are what these tests mean.
#![allow(clippy::single_range_in_vec_init)]

use std::fmt::Write as _;

use super::differential::{Compared, Fate, Page, Scope, compare, reading};
use super::*;

/// One named page and reading set.
struct Case {
    name: &'static str,
    /// `|` is a block break, `/` a line break.
    vision: &'static str,
    readings: &'static [(Scope, &'static str)],
}

const P: Scope = Scope::Page;

const CASES: &[Case] = &[
    Case {
        name: "an exact match in the wrong column",
        vision: "100 / 248 / 559 / 781 | 100 / 623 / 904 / 336",
        readings: &[
            (P, "109 100 248 623 559 904 781 336"),
            (P, "109 100 248 623 559 904 781 336"),
        ],
    },
    Case {
        name: "two totals found in each other's place",
        vision: "Reference Statement Regulatory Notice | Annual Report 0.00 | 0.00 / 10,507 | 10,579",
        readings: &[(
            P,
            "Annual Report 0.00 10,507 0.00 10,579 Reference Statement Regulatory Notice",
        )],
    },
    Case {
        name: "two totals found in each other's place, two readers",
        vision: "Reference Statement Regulatory Notice | Annual Report 0.00 | 0.00 / 10,507 | 10,579",
        readings: &[
            (
                P,
                "Annual Report 0.00 10,507 0.00 10,579 Reference Statement Regulatory Notice",
            ),
            (
                P,
                "Annual Report 0.00 10,507 0.00 10,579 Reference Statement Regulatory Notice",
            ),
        ],
    },
    Case {
        name: "a split number in a block of one word",
        vision: "10,507",
        readings: &[(P, "10, 507"), (P, "10,5 07"), (P, "10, 507")],
    },
    Case {
        name: "bare markers around a heading and a total",
        vision: "#1 Annual Report / Total 10,507",
        readings: &[
            (P, "# Annual Report ##\n# Total 10,579 ##"),
            (P, "# Annual Report ##\n# Total 10,579 ##"),
        ],
    },
    Case {
        name: "a wrong page sharing boilerplate",
        vision: "Invoice Summary / Please retain this statement | Transaction Details / Net Total / 10,507",
        readings: &[
            (
                P,
                "Transaction Details Net Total 10,579 Invoice Summary Please retain this statement",
            ),
            (
                P,
                "Transaction Details Net Total 10,579 Invoice Summary Please retain this statement",
            ),
        ],
    },
    Case {
        name: "short cells with one reading word for two",
        vision: "3 | 11 13 / 12 | 9",
        readings: &[(P, "11 9 1 3"), (P, "11 9 1 3")],
    },
    Case {
        name: "two readings of a column in different orders",
        vision: "100 / 100 | 102 / 101",
        readings: &[(P, "100 101 100 101"), (P, "100 100 101 101")],
    },
    Case {
        name: "a block reader and a page reader that moves a value",
        vision: "Apr / May / Jun | 100 / 110 / 491",
        readings: &[(Scope::Block(1), "101 491"), (P, "Apr May 101 Jun 491")],
    },
    Case {
        name: "two pairs of readers with cells in different places",
        vision: "100 | 010 | 111 | 101 | please retain this statement for your records",
        readings: &[
            (
                P,
                "101 010 111 101 please retain this statement for your records",
            ),
            (
                P,
                "101 010 111 101 please retain this statement for your records",
            ),
            (
                P,
                "101 110 010 111 please retain this statement for your records",
            ),
            (
                P,
                "101 110 010 111 please retain this statement for your records",
            ),
        ],
    },
    Case {
        name: "a marker in place of a number",
        vision: "111 110 this statement includes all payments made during June",
        readings: &[
            (
                P,
                "# 101 this statement includes all payments made during June",
            ),
            (
                P,
                "# 101 this statement includes all payments made during June",
            ),
        ],
    },
    Case {
        name: "a number read short and split around a marker",
        vision: "invoice 1000 total",
        readings: &[(P, "invoice 00 total"), (P, "invoice 10 # 00 total")],
    },
    Case {
        name: "markers only",
        vision: "100 200",
        readings: &[(P, "# ## ### #### #####")],
    },
    Case {
        name: "two misread words facing each other's text",
        vision: "41742 69140 41742 69140 / 41742 | 41S42 69O40",
        readings: &[
            (P, "41742 69140 41742 69140 41742 69140 41742"),
            (P, "41742 69140 41742 69140 41742 69140 41742"),
        ],
    },
];

fn run(page: &Page, set: &[(Scope, &str)]) -> Compared {
    let readings: Vec<Reading> = set
        .iter()
        .enumerate()
        .map(|(i, (scope, text))| reading(page, &format!("r{i}"), *scope, text))
        .collect();
    compare(page, &readings, &|| format!("{set:?}"))
}

#[test]
fn every_review_counterexample_is_decided_as_main_does_or_more_conservatively() {
    let mut table = String::new();
    for case in CASES {
        let page = Page::parse(case.vision);
        // `compare` asserts the subset property word by word.
        let c = run(&page, case.readings);
        let _ = writeln!(
            table,
            "{}: {} class B, {} discarded",
            case.name,
            c.outcome.reordered.len(),
            c.outcome.discarded.len()
        );
        for (w, vision) in page.words.iter().enumerate() {
            if c.reference[w] != Fate::Keep || c.current[w] != Fate::Keep {
                let _ = writeln!(
                    table,
                    "  {vision}: main {}, now {}",
                    c.reference[w].short(),
                    c.current[w].short()
                );
            }
        }
        // None of these gives ground for a replacement that main does not
        // make; most give none at all.
        for (w, fate) in c.current.iter().enumerate() {
            if let Fate::Replace(t) = fate {
                assert_eq!(c.reference[w], Fate::Replace(t.clone()), "{}", case.name);
            }
        }
    }
    eprintln!("{table}");
}

fn case(name: &str) -> (Page, Compared) {
    let case = CASES
        .iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("no case {name:?}"));
    let page = Page::parse(case.vision);
    let c = run(&page, case.readings);
    (page, c)
}

fn fate_of<'a>(page: &Page, c: &'a Compared, word: &str) -> &'a Fate {
    let mut at = page.words.iter().enumerate().filter(|(_, w)| *w == word);
    let (Some((i, _)), None) = (at.next(), at.next()) else {
        panic!("{word:?} is not exactly once in {:?}", page.words);
    };
    &c.current[i]
}

#[test]
fn review_counterexamples_that_must_replace_nothing() {
    for name in [
        "an exact match in the wrong column",
        "two totals found in each other's place",
        "two totals found in each other's place, two readers",
        "a split number in a block of one word",
        "a wrong page sharing boilerplate",
        "short cells with one reading word for two",
        "two readings of a column in different orders",
        "a block reader and a page reader that moves a value",
        "a marker in place of a number",
        "a number read short and split around a marker",
        "markers only",
        "two misread words facing each other's text",
    ] {
        let (_, c) = case(name);
        assert!(
            !c.current.iter().any(|f| matches!(f, Fate::Replace(_))),
            "{name}: {:?}",
            c.current
        );
    }
}

#[test]
fn april_never_becomes_a_number_and_the_top_of_column_two_stays() {
    let (page, c) = case("a block reader and a page reader that moves a value");
    assert!(!matches!(fate_of(&page, &c, "Apr"), Fate::Replace(_)));
    let (page, c) = case("two readings of a column in different orders");
    assert!(!matches!(fate_of(&page, &c, "102"), Fate::Replace(_)));
}

#[test]
fn cell_one_is_replaced_only_as_main_replaces_it() {
    let (_, c) = case("two pairs of readers with cells in different places");
    if let Fate::Replace(t) = &c.current[0] {
        assert_eq!(c.reference[0], Fate::Replace(t.clone()));
    }
}

// ---- what a class-B reading may do ------------------------------------------------

/// A table that Vision lists column by column (one block per column), and the
/// print read row by row.
const COLUMNS: &str =
    "Item / Widget / Gadget / Sprocket | Qty / 10 / 15 / 20 | Price / $4.00 / $5.50 / $7.25";
const ROWS: &str = "Item Qty Price\nWidget 10 $4.00\nGadget 15 $5.50\nSprocket 20 $7.25";

fn same(reading: usize) -> WordVote {
    WordVote {
        reading,
        vote: Vote::Same,
        class: Class::Reordered,
        moved: false,
        beside_insertion: false,
    }
}

#[test]
fn a_column_major_table_read_row_by_row_is_kept_as_class_b_and_agrees() {
    let page = Page::parse(COLUMNS);
    let c = run(&page, &[(P, ROWS)]);
    let o = &c.outcome;
    assert_eq!(o.discarded, []);
    assert_eq!(o.reordered.len(), 1);
    assert_eq!(o.reordered[0].in_order.reading, 0);
    assert_eq!(o.reordered[0].differing, 0);
    for w in 0..page.words.len() {
        assert_eq!(o.votes_for(w), [same(0)], "word {w}");
        assert_eq!(o.decisions[w], Decision::Keep, "word {w}");
    }
    assert_eq!(o.insertions, []);
}

#[test]
fn a_lone_block_dissent_against_a_class_b_agreement_is_disputed_as_main_would() {
    // The block reader reads "16" for Vision's "15"; the row-by-row page
    // reading has "15". A class-B `Same` counts as a reader agreeing with
    // Vision: one agrees and one differs is a dispute.
    let page = Page::parse(COLUMNS);
    let c = run(&page, &[(Scope::Block(1), "Qty 10 16 20"), (P, ROWS)]);
    let w = page.words.iter().position(|w| w == "15").unwrap();
    assert_eq!(c.reference[w], Fate::Dispute);
    assert_eq!(
        c.outcome.decisions[w],
        Decision::Dispute {
            candidates: vec![
                cand(Some("15"), &[Source::Vision, Source::Reading(1)]),
                cand(Some("16"), &[Source::Reading(0)]),
            ]
        }
    );
    assert_eq!(c.current.iter().filter(|f| **f != Fate::Keep).count(), 1);
}

#[test]
fn a_block_reader_and_a_class_b_reader_with_one_text_dispute_and_do_not_replace() {
    // Vision misread the print's "16" as "15"; the block reader and the
    // row-by-row page reading both have "16".
    let page = Page::parse(COLUMNS);
    let rows = ROWS.replace("15", "16");
    let c = run(
        &page,
        &[(Scope::Block(1), "Qty 10 16 20"), (P, rows.as_str())],
    );
    let w = page.words.iter().position(|w| w == "15").unwrap();
    assert_eq!(
        c.outcome.decisions[w],
        Decision::Dispute {
            candidates: vec![
                cand(Some("15"), &[Source::Vision]),
                cand(Some("16"), &[Source::Reading(0), Source::Reading(1)]),
            ]
        }
    );
    assert_eq!(c.current[w], Fate::Dispute);
}

#[test]
fn two_class_a_readers_replace_whatever_a_class_b_reader_says_unless_it_agrees_with_vision() {
    let page = Page::parse(COLUMNS);
    let w = page.words.iter().position(|w| w == "15").unwrap();
    let block = (Scope::Block(1), "Qty 10 16 20");

    // A class-B dissent with a third text neither blocks nor joins.
    let rows = ROWS.replace("15", "17");
    let c = run(&page, &[block, block, (P, rows.as_str())]);
    assert_eq!(c.outcome.reordered.len(), 1);
    assert_eq!(
        c.outcome.decisions[w],
        Decision::Replace {
            text: "16".into(),
            readings: vec![0, 1]
        }
    );
    assert_eq!(c.current[w], Fate::Replace("16".into()));

    // A class-B reading that agrees with Vision stops the replacement.
    let c = run(&page, &[block, block, (P, ROWS)]);
    assert_eq!(c.reference[w], Fate::Replace("16".into()));
    assert_eq!(c.current[w], Fate::Dispute);
    assert_eq!(
        c.outcome.decisions[w],
        Decision::Dispute {
            candidates: vec![
                cand(Some("15"), &[Source::Vision, Source::Reading(2)]),
                cand(Some("16"), &[Source::Reading(0), Source::Reading(1)]),
            ]
        }
    );
}

#[test]
fn two_class_b_readers_that_agree_on_a_text_only_dispute() {
    let page = Page::parse(COLUMNS);
    let rows = ROWS.replace("15", "16");
    let c = run(&page, &[(P, rows.as_str()), (P, rows.as_str())]);
    assert_eq!(c.outcome.reordered.len(), 2);
    let w = page.words.iter().position(|w| w == "15").unwrap();
    assert_eq!(
        c.outcome.decisions[w],
        Decision::Dispute {
            candidates: vec![
                cand(Some("15"), &[Source::Vision]),
                cand(Some("16"), &[Source::Reading(0), Source::Reading(1)]),
            ]
        }
    );
}

#[test]
fn a_class_b_reading_votes_no_unlike_or_ambiguous_text_and_no_missing() {
    let page = Page::parse(COLUMNS);
    // "Gizmo" is not like "Gadget"; "$4.00" is printed elsewhere in the
    // span.
    let rows = "Item Qty Price\nWidget 10 $4.00\nGizmo 15 $4.00\nSprocket 20 $7.25";
    let c = run(&page, &[(P, rows)]);
    assert_eq!(c.outcome.reordered.len(), 1, "{:?}", c.outcome.discarded);
    for w in 0..page.words.len() {
        let votes = c.outcome.votes_for(w);
        match page.words[w].as_str() {
            "Gadget" | "$5.50" => assert_eq!(votes, [], "word {w}"),
            _ => assert_eq!(votes, [same(0)], "word {w}"),
        }
    }
    // A row left out: its words get no vote, not `Missing`.
    let rows = "Item Qty Price\nWidget 10 $4.00\nGadget 15 $5.50";
    let c = run(&page, &[(P, rows)]);
    assert_eq!(c.outcome.reordered.len(), 1, "{:?}", c.outcome.discarded);
    for w in 0..page.words.len() {
        let votes = c.outcome.votes_for(w);
        match page.words[w].as_str() {
            "Sprocket" | "20" | "$7.25" => assert_eq!(votes, [], "word {w}"),
            _ => assert_eq!(votes, [same(0)], "word {w}"),
        }
    }
    assert_eq!(c.outcome.insertions, []);
}

#[test]
fn a_reading_of_one_block_or_a_span_off_the_lines_is_never_class_b() {
    // A block reading cannot move lines between blocks.
    let page = Page::parse("a b c / d e f / g h i");
    let c = run(&page, &[(Scope::Block(0), "g h i d e f a b c")]);
    assert_eq!(c.outcome.reordered, []);
    assert_eq!(c.outcome.discarded.len(), 1);
    // A span that cuts a line is aligned in Vision's order only.
    let page = Page::parse("a b c | d e f | g h i");
    let r = Reading::new("r", "h i d e f", 4..9);
    let o = correct_with_layout(
        &page.words,
        &page.lines,
        &page.blocks,
        &[r],
        &Params::default(),
    )
    .unwrap();
    assert_eq!(o.reordered, []);
}

#[test]
fn a_layout_that_does_not_tile_is_refused() {
    let vision = ["a", "b", "c"];
    let r = [Reading::new("r", "a b c", 0..3)];
    let p = Params::default();
    assert_eq!(
        correct_with_layout(&vision, &[0..1, 2..3], &[0..1, 1..2], &r, &p),
        Err(CorrectError::BadLayout)
    );
    assert_eq!(
        correct_with_layout(&vision, &[0..1, 1..3], &[0..1], &r, &p),
        Err(CorrectError::BadLayout)
    );
    assert!(correct_with_layout(&vision, &[0..1, 1..3], &[0..1, 1..2], &r, &p).is_ok());
}

#[test]
fn votes_for_a_word_past_the_end_is_empty() {
    let o = correct(&["a"], &[Reading::new("r", "a", 0..1)], &Params::default()).unwrap();
    assert_eq!(o.votes_for(1), []);
    assert_eq!(o.votes_for(usize::MAX), []);
}

#[test]
fn align_lines_takes_lines_in_the_order_given_and_merges_within_a_line() {
    let vision = ["10,", "507", "Total", "due"];
    let mut aligner = Aligner::new();
    // "Total due" first, then "10, 507": the number merges within its line.
    let ops = aligner
        .align_lines(&vision, &[2..4, 0..2], &["Total", "due", "10,507"])
        .unwrap()
        .to_vec();
    assert_eq!(
        ops,
        [
            Op::Same { v: 0, h: 0 },
            Op::Same { v: 1, h: 1 },
            Op::Merge { v: 2..4, h: 2 },
        ]
    );
    // Across two lines placed next to each other it is no merge.
    let ops = aligner
        .align_lines(&vision, &[0..1, 1..2], &["10,507"])
        .unwrap()
        .to_vec();
    assert!(
        !ops.iter().any(|op| matches!(op, Op::Merge { .. })),
        "{ops:?}"
    );
    // Without lines (Vision's order) the merge across lines stays.
    let ops = aligner.align(&vision[..2], &["10,507"]).unwrap().to_vec();
    assert_eq!(ops, [Op::Merge { v: 0..2, h: 0 }]);
}

#[test]
fn anchor_finds_a_column_inside_a_row_by_row_reading() {
    let page = Page::parse(COLUMNS);
    let words: Vec<&str> = ROWS.split_whitespace().collect();
    let mut claimed = vec![false; words.len()];
    let mut aligner = Aligner::new();
    let spans = aligner
        .anchor(
            &page.words,
            &page.lines[page.blocks[1].clone()],
            &words,
            &mut claimed,
        )
        .unwrap()
        .to_vec();
    assert_eq!(spans, [Some(1..2), Some(4..5), Some(7..8), Some(10..11)]);
    assert_eq!(claimed.iter().filter(|c| **c).count(), 4);
}

#[test]
fn the_tables_of_a_class_b_attempt_are_refused_before_anything_is_copied() {
    let mut aligner = Aligner::new();
    let vision = ["a"];
    let reading = vec!["a"; 5000];
    let lines = vec![0..1; 4000];
    assert_eq!(
        aligner
            .align_lines(&vision, &lines, &reading)
            .map(<[Op]>::len),
        Err(CorrectError::TooLarge { cells: 4001 * 5001 })
    );
    assert_eq!(aligner.buffer_capacity(), 0);
    // A line reaching past the end counts only its words inside.
    let ops = aligner
        .align_lines(&vision, &[0..usize::MAX], &["a"])
        .unwrap()
        .to_vec();
    assert_eq!(ops, [Op::Same { v: 0, h: 0 }]);
}

// ---- more inputs, through `decide_word` -----------------------------------------------

/// The words that end up changed or held by `c`'s decisions, and the words
/// disputed: no word may be replaced, held or held as dissimilar in these.
fn changed_words(c: &Compared) -> Vec<(usize, String)> {
    c.current
        .iter()
        .enumerate()
        .filter(|(_, f)| matches!(f, Fate::Replace(_) | Fate::Held(_) | Fate::Dissimilar(_)))
        .map(|(w, f)| (w, f.short()))
        .collect()
}

/// The texts of the candidates of a dispute decision.
fn candidate_texts(decision: &Decision) -> Vec<Option<&str>> {
    match decision {
        Decision::Dispute { candidates } => candidates.iter().map(|c| c.text.as_deref()).collect(),
        other => panic!("not a dispute: {other:?}"),
    }
}

#[test]
fn a_page_reading_that_pairs_a_value_with_the_wrong_label_disputes_and_replaces_nothing() {
    // Vision: labels, then values. The page reading puts 102 after Alpha and
    // pairs 200 with Gamma's row by text alone.
    let page = Page::parse("Alpha / Beta / Gamma / Delta | 100 / 101 / 200 / 300");
    let c = run(&page, &[(P, "Alpha 102 Beta Gamma 200 Delta 300")]);
    assert_eq!(c.outcome.reordered.len(), 1);
    let beta_value = page.words.iter().position(|w| w == "101").unwrap();
    assert_eq!(c.current[beta_value], Fate::Dispute);
    assert_eq!(
        candidate_texts(&c.outcome.decisions[beta_value]),
        [Some("101"), Some("102")]
    );
    assert_eq!(changed_words(&c), []);
    assert_eq!(
        c.reference,
        c.current.iter().map(|_| Fate::Keep).collect::<Vec<_>>()
    );
}

#[test]
fn a_class_b_same_vetoes_a_replacement_from_two_value_block_readers() {
    // Vision read Beta's value 100 (the print says 105); two readers of the
    // value block say 105. The page reading, which pairs Beta's value with
    // the first 100 it finds, says Same, and its pairing is only a text
    // alignment: it vetoes the fix and the word is a dispute.
    let page = Page::parse("Alpha / Beta / Gamma / Delta | 100 / 100 / 200 / 300");
    let value_block = (Scope::Block(1), "100 105 200 300");
    let c = run(
        &page,
        &[
            (P, "Alpha 100 Beta Gamma 200 Delta 300"),
            value_block,
            value_block,
        ],
    );
    assert_eq!(c.outcome.reordered.len(), 1);
    let beta_value = page.words.iter().rposition(|w| w == "100").unwrap();
    // `main` replaces it; the current code only disputes, and keeps Vision's
    // text.
    assert_eq!(c.reference[beta_value], Fate::Replace("105".into()));
    assert_eq!(c.current[beta_value], Fate::Dispute);
    assert_eq!(
        candidate_texts(&c.outcome.decisions[beta_value]),
        [Some("100"), Some("105")]
    );
    assert_eq!(changed_words(&c), []);
}

#[test]
fn a_class_b_split_of_a_number_vetoes_two_block_readers_and_disputes_the_first_word() {
    // Vision has "1020" as one word; the page reading, in its own order,
    // splits it ("10" "20" across a line break), which counts as the same
    // text; two readers of the first block say "10".
    let page = Page::parse("1020 300 400 | Alpha Beta Gamma Delta");
    let first_block = (Scope::Block(0), "10 300 400");
    let c = run(
        &page,
        &[
            (P, "Alpha Beta Gamma Delta 10\n20 300 400"),
            first_block,
            first_block,
        ],
    );
    assert_eq!(c.outcome.reordered.len(), 1, "{:?}", c.outcome.discarded);
    assert_eq!(c.current[0], Fate::Dispute);
    assert_eq!(
        candidate_texts(&c.outcome.decisions[0]),
        [Some("1020"), Some("10")]
    );
    assert_eq!(changed_words(&c), []);
}

#[test]
fn a_marker_after_a_number_in_a_re_ordered_reading_raises_a_dispute_without_a_replacement() {
    let page = Page::parse("100 | amber");
    let c = run(&page, &[(P, "amber 109 #")]);
    assert_eq!(c.outcome.reordered.len(), 1, "{:?}", c.outcome.discarded);
    assert_eq!(c.current[0], Fate::Dispute);
    assert_eq!(
        candidate_texts(&c.outcome.decisions[0]),
        [Some("100"), Some("109")]
    );
    assert_eq!(changed_words(&c), []);
    // The text before the tiebreaker is Vision's.
    assert_eq!(c.current[0].text(&page.words[0]), "100");
}

// ---- a span within one block is not searched ---------------------------------------------

/// A word that counts how often it is looked at.
struct Counted<'a>(&'a str, &'a std::cell::Cell<usize>);

impl AsRef<str> for Counted<'_> {
    fn as_ref(&self) -> &str {
        self.1.set(self.1.get() + 1);
        self.0
    }
}

/// How many times the Vision words were looked at by `run`.
fn accesses(
    words: &[&str],
    run: impl FnOnce(&[Counted<'_>]) -> Result<Outcome, CorrectError>,
) -> (usize, Outcome) {
    let count = std::cell::Cell::new(0);
    let counted: Vec<Counted<'_>> = words.iter().map(|w| Counted(w, &count)).collect();
    let outcome = run(&counted).unwrap();
    (count.get(), outcome)
}

#[test]
fn a_failed_reading_within_one_block_costs_no_second_try() {
    let words: Vec<&str> = "a b c d e f g h i j k l".split(' ').collect();
    let lines = [0..3, 3..6, 6..9, 9..12];
    let readings = [Reading::new("r", "g h i j k l a b c d e f", 0..12)];
    let p = Params::default();

    let (plain, o) = accesses(&words, |v| correct(v, &readings, &p));
    assert_eq!(o.discarded.len(), 1);
    // One block: the same cost as with no layout, and still discarded.
    let (one, o) = accesses(&words, |v| {
        correct_with_layout(v, &lines, &[0..4], &readings, &p)
    });
    assert_eq!((one, o.discarded.len(), o.reordered.len()), (plain, 1, 0));
    // Two blocks: the search runs, costs more, and keeps the reading.
    let (two, o) = accesses(&words, |v| {
        correct_with_layout(v, &lines, &[0..2, 2..4], &readings, &p)
    });
    assert!(two > plain, "{two} <= {plain}");
    assert_eq!(o.reordered.len(), 1, "{:?}", o.discarded);
}
