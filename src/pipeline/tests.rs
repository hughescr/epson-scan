//! Pipeline logic on hand-built Vision pages and fake readers. No Vision, no
//! model, no network.

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use super::*;
use crate::correct::{Candidate, Source};
use crate::imageio::PixelRect;
use crate::pdf;
use crate::vision::{self, Point, Rect};

mod batch;
mod bleed;
mod blocks;
mod masks;
mod missed;
mod orient;
mod schedule;
mod strips;
mod textlayer;

const TINY_JPEG: &[u8] = include_bytes!("../../tests/fixtures/tiny-baseline.jpg");

// ---- builders ------------------------------------------------------------

const CHAR_W: f64 = 20.0;
const HEIGHT: f64 = 40.0;
const SPACE: f64 = 20.0;

fn corners(r: Rect) -> [Point; 4] {
    [
        Point { x: r.x, y: r.y },
        Point {
            x: r.x + r.width,
            y: r.y,
        },
        Point {
            x: r.x + r.width,
            y: r.y + r.height,
        },
        Point {
            x: r.x,
            y: r.y + r.height,
        },
    ]
}

fn rect(x: f64, y: f64, width: f64, height: f64) -> Rect {
    Rect {
        x,
        y,
        width,
        height,
    }
}

fn vword(text: &str, x: f64, y: f64, width: f64) -> vision::Word {
    let bounds = rect(x, y, width, HEIGHT);
    vision::Word {
        text: text.to_owned(),
        bounds,
        corners: corners(bounds),
    }
}

/// A line of words at `(x, y)`, each as wide as its characters, with its
/// corners equal to its box.
fn text_line(text: &str, x: f64, y: f64) -> vision::Line {
    let mut at = x;
    let mut words = Vec::new();
    for w in text.split_whitespace() {
        #[allow(clippy::cast_precision_loss)]
        let width = CHAR_W * w.chars().count() as f64;
        words.push(vword(w, at, y, width));
        at += width + SPACE;
    }
    let bounds = rect(x, y, at - SPACE - x, HEIGHT);
    vision::Line {
        text: text.to_owned(),
        candidates: vec![text.to_owned()],
        bounds,
        corners: corners(bounds),
        words,
    }
}

fn page(lines: Vec<vision::Line>) -> vision::Page {
    vision::Page {
        width: 3000,
        height: 3000,
        lines,
    }
}

/// A whole-page reading.
fn ok(name: &str, text: &str) -> ReadOutcome {
    ReadOutcome {
        reader: name.to_owned(),
        block: None,
        started: Duration::ZERO,
        elapsed: Duration::from_millis(10),
        result: Ok(text.to_owned()),
    }
}

/// A reading of one layout block.
fn block_ok(name: &str, block: usize, text: &str) -> ReadOutcome {
    ReadOutcome {
        block: Some(block),
        ..ok(name, text)
    }
}

fn failed(name: &str) -> ReadOutcome {
    ReadOutcome {
        reader: name.to_owned(),
        block: None,
        started: Duration::ZERO,
        elapsed: Duration::from_millis(5),
        result: Err(ReadError::Transport("connection refused".to_owned())),
    }
}

/// A failed call on one layout block.
fn block_failed(name: &str, block: usize) -> ReadOutcome {
    ReadOutcome {
        block: Some(block),
        ..failed(name)
    }
}

/// Each line's words joined with spaces, in written order.
fn texts(prepared: &PreparedPage) -> Vec<String> {
    prepared
        .lines
        .iter()
        .map(|l| {
            l.words
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

/// The readers behind `outcomes`: each label once, in order of first
/// appearance, with the scope of its calls.
fn infos(outcomes: &[ReadOutcome]) -> Vec<ReaderInfo> {
    let mut found: Vec<ReaderInfo> = Vec::new();
    for o in outcomes {
        if found.iter().all(|i| i.name != o.reader) {
            found.push(ReaderInfo {
                name: o.reader.clone(),
                scope: if o.block.is_some() {
                    Scope::Block
                } else {
                    Scope::Page
                },
            });
        }
    }
    found
}

fn prepare_one(page: &vision::Page, outcomes: &[ReadOutcome]) -> PreparedPage {
    prepare_page(page, &infos(outcomes), outcomes, &Options::default())
}

// ---- one block: a short paragraph ------------------------------------------

const VISION_PARAGRAPH: [&str; 3] = [
    "Complete Template B-l to",
    "support the changes",
    "you made today",
];
const READING_PARAGRAPH: &str = "Complete Template B-1 to\nsupport the changes\nyou made today";

fn paragraph() -> vision::Page {
    page(
        VISION_PARAGRAPH
            .iter()
            .enumerate()
            .map(|(i, t)| {
                #[allow(clippy::cast_precision_loss)]
                text_line(t, 100.0, 100.0 + 50.0 * i as f64)
            })
            .collect(),
    )
}

#[test]
fn two_readers_agreeing_replace_the_word_and_nothing_else() {
    let prepared = prepare_one(
        &paragraph(),
        &[ok("a", READING_PARAGRAPH), ok("b", READING_PARAGRAPH)],
    );
    assert_eq!(
        texts(&prepared),
        [
            "Complete Template B-1 to",
            "support the changes",
            "you made today"
        ]
    );
    let s = &prepared.summary;
    assert_eq!(s.words, 10);
    assert_eq!(
        s.replaced,
        [Replacement {
            word: 2,
            vision: "B-l".into(),
            text: "B-1".into(),
            readers: vec!["a".into(), "b".into()],
        }]
    );
    assert!(s.disputed.is_empty() && s.held.is_empty() && s.discarded.is_empty());
}

#[test]
fn the_prepared_page_keeps_every_reader_outcome_for_diagnosis() {
    let outcomes = [ok("a", READING_PARAGRAPH), failed("down")];
    let prepared = prepare_page(
        &paragraph(),
        &infos(&outcomes),
        &outcomes,
        &Options {
            keep_readings: true,
            ..Options::default()
        },
    );
    assert_eq!(prepared.readings, outcomes);
}

#[test]
fn a17_raw_readings_are_not_held_unless_asked_for() {
    let outcomes = [ok("a", READING_PARAGRAPH), failed("down")];
    let infos = infos(&outcomes);
    let default = prepare_page(&paragraph(), &infos, &outcomes, &Options::default());
    assert!(default.readings.is_empty(), "{:?}", default.readings);
    // The summary is the same either way.
    let kept = prepare_page(
        &paragraph(),
        &infos,
        &outcomes,
        &Options {
            keep_readings: true,
            ..Options::default()
        },
    );
    assert_eq!(kept.readings, outcomes);
    assert_eq!(kept.summary, default.summary);
}

#[test]
fn a_replacement_keeps_the_position_of_vision_s_word() {
    let prepared = prepare_one(
        &paragraph(),
        &[ok("a", READING_PARAGRAPH), ok("b", READING_PARAGRAPH)],
    );
    let vision_box = &paragraph().lines[0].words[2].bounds;
    let word = &prepared.lines[0].words[2];
    assert_eq!(word.text, "B-1");
    assert_eq!(
        (word.x, word.y, word.width, word.height),
        (
            vision_box.x,
            vision_box.y,
            vision_box.width,
            vision_box.height
        )
    );
}

#[test]
fn a_dispute_keeps_vision_s_word_and_is_reported() {
    // One reader agrees with Vision, one differs: neither wins.
    let prepared = prepare_one(
        &paragraph(),
        &[
            ok("a", READING_PARAGRAPH),
            ok("b", &VISION_PARAGRAPH.join("\n")),
        ],
    );
    assert_eq!(texts(&prepared)[0], "Complete Template B-l to");
    let s = &prepared.summary;
    assert_eq!(s.replaced, Vec::new());
    assert_eq!(s.disputed.len(), 1);
    assert_eq!(s.disputed[0].word, 2);
    assert_eq!(s.disputed[0].vision, "B-l");
    assert_eq!(
        s.disputed[0].alternatives,
        [Alternative {
            text: Some("B-1".into()),
            readers: vec!["a".into()]
        }]
    );
}

#[test]
fn a_single_reader_that_differs_only_disputes() {
    let prepared = prepare_one(
        &paragraph(),
        &[ok("a", &READING_PARAGRAPH.replace("changes", "chances"))],
    );
    // "B-1" and "chances" both differ from Vision, and one reading cannot
    // outvote Vision.
    assert_eq!(texts(&prepared)[0], "Complete Template B-l to");
    assert_eq!(texts(&prepared)[1], "support the changes");
    assert_eq!(prepared.summary.disputed.len(), 2);
    assert_eq!(prepared.summary.replaced, Vec::new());
}

#[test]
fn the_digit_rule_one_reader_two_agreeing_two_disagreeing() {
    // One reader: never replaced.
    let one = prepare_one(&paragraph(), &[ok("a", READING_PARAGRAPH)]);
    assert_eq!(texts(&one)[0], "Complete Template B-l to");
    assert_eq!(one.summary.disputed.len(), 1);

    // Two agreeing: replaced.
    let agree = prepare_one(
        &paragraph(),
        &[ok("a", READING_PARAGRAPH), ok("b", READING_PARAGRAPH)],
    );
    assert_eq!(texts(&agree)[0], "Complete Template B-1 to");

    // Two disagreeing about the digit word: Vision stays.
    let disagree = prepare_one(
        &paragraph(),
        &[
            ok("a", READING_PARAGRAPH),
            ok("b", &READING_PARAGRAPH.replace("B-1", "B-I")),
        ],
    );
    assert_eq!(texts(&disagree)[0], "Complete Template B-l to");
    assert_eq!(disagree.summary.disputed.len(), 1);
    assert_eq!(disagree.summary.replaced, Vec::new());
}

#[test]
fn apply_decision_holds_digit_words_unless_two_readers_agree() {
    let replace = |text: &str, readings: Vec<usize>| Decision::Replace {
        text: text.to_owned(),
        readings,
    };
    // A digit in the replacement or in Vision's word: two readers needed.
    assert_eq!(
        apply_decision("B-l", &replace("B-1", vec![0])),
        Applied::Held("B-1".into())
    );
    assert_eq!(
        apply_decision("4O", &replace("forty", vec![1])),
        Applied::Held("forty".into())
    );
    assert_eq!(
        apply_decision("B-l", &replace("B-1", vec![0, 1])),
        Applied::Replace("B-1".into())
    );
    // No digit anywhere: the decision stands on its own.
    assert_eq!(
        apply_decision("chance", &replace("change", vec![0])),
        Applied::Replace("change".into())
    );
    assert_eq!(apply_decision("x", &Decision::Keep), Applied::Keep);
    let dispute = Decision::Dispute {
        candidates: vec![Candidate {
            text: Some("x".into()),
            sources: vec![Source::Vision],
        }],
    };
    assert_eq!(apply_decision("x", &dispute), Applied::Dispute);
}

#[test]
fn decide_word_applies_a_replacement_only_on_class_a_votes() {
    let replace = Decision::Replace {
        text: "B-1".into(),
        readings: vec![0, 1],
    };
    let vote = |reading: usize, vote: Vote, class: Class| WordVote {
        reading,
        vote,
        class,
        moved: false,
        beside_insertion: false,
    };
    let fix = || Vote::Different("B-1".into());
    let in_order = [
        vote(0, fix(), Class::InOrder),
        vote(1, fix(), Class::InOrder),
    ];
    assert_eq!(
        decide_word("B-l", &replace, &in_order),
        Applied::Replace("B-1".into())
    );
    // A class-B dissent with another text does not stop it.
    let dissent = [
        vote(0, fix(), Class::InOrder),
        vote(1, fix(), Class::InOrder),
        vote(2, Vote::Different("K-7".into()), Class::Reordered),
    ];
    assert_eq!(
        decide_word("B-l", &replace, &dissent),
        Applied::Replace("B-1".into())
    );
    // A class-B reading that agrees with Vision does.
    let agrees = [
        vote(0, fix(), Class::InOrder),
        vote(1, fix(), Class::InOrder),
        vote(2, Vote::Same, Class::Reordered),
    ];
    assert_eq!(decide_word("B-l", &replace, &agrees), Applied::Dispute);
    // So does a class-B supporter.
    let supporter = [
        vote(0, fix(), Class::InOrder),
        vote(1, fix(), Class::Reordered),
    ];
    assert_eq!(decide_word("B-l", &replace, &supporter), Applied::Dispute);
    // Other decisions are apply_decision's.
    assert_eq!(decide_word("x", &Decision::Keep, &[]), Applied::Keep);
}

#[test]
fn a_failing_reader_costs_only_its_own_reading() {
    let prepared = prepare_one(
        &paragraph(),
        &[
            failed("down"),
            ok("a", READING_PARAGRAPH),
            ok("b", READING_PARAGRAPH),
        ],
    );
    assert_eq!(texts(&prepared)[0], "Complete Template B-1 to");
    let s = &prepared.summary;
    assert_eq!(s.replaced.len(), 1);
    assert_eq!(s.discarded.len(), 1);
    assert_eq!(s.discarded[0].reader, "down");
    // The reason that is safe to print has the kind; the raw detail is kept
    // apart for `--show-text`.
    assert_eq!(s.discarded[0].reason, "failed: connection failed");
    assert!(
        s.discarded[0]
            .private_reason
            .as_deref()
            .is_some_and(|r| r.contains("connection refused")),
        "{:?}",
        s.discarded[0].private_reason
    );
    // The per-reader stats cover every reader, failed or not.
    let names: Vec<&str> = s.readers.iter().map(|t| t.reader.as_str()).collect();
    assert_eq!(names, ["down", "a", "b"]);
    assert_eq!((s.readers[0].calls, s.readers[0].failed), (1, 1));
    assert_eq!((s.readers[1].calls, s.readers[1].failed), (1, 0));
    assert_eq!(s.readers[1].wall, Duration::from_millis(10));
}

#[test]
fn every_reader_failing_leaves_vision_s_text() {
    let prepared = prepare_one(&paragraph(), &[failed("a"), failed("b")]);
    assert_eq!(texts(&prepared), VISION_PARAGRAPH);
    assert_eq!(prepared.summary.discarded.len(), 2);
}

#[test]
fn no_readers_gives_vision_s_text_in_block_order() {
    let prepared = prepare_one(&paragraph(), &[]);
    assert_eq!(texts(&prepared), VISION_PARAGRAPH);
    let s = &prepared.summary;
    assert_eq!((s.words, s.blocks), (10, 1));
    assert!(s.replaced.is_empty() && s.disputed.is_empty() && s.readers.is_empty());
}

#[test]
fn a_page_with_no_text_gives_no_lines() {
    let prepared = prepare_one(&page(Vec::new()), &[ok("a", "stray words")]);
    assert_eq!(prepared.lines, Vec::new());
    assert_eq!(prepared.summary.words, 0);
}

#[test]
fn a_garbage_reading_is_discarded_with_its_reason_and_changes_nothing() {
    let prepared = prepare_one(
        &paragraph(),
        &[
            ok("good", READING_PARAGRAPH),
            ok(
                "garbage",
                "completely unrelated words that share nothing here",
            ),
        ],
    );
    assert_eq!(texts(&prepared), VISION_PARAGRAPH);
    let d = &prepared.summary.discarded;
    assert_eq!(d.len(), 1);
    assert_eq!(d[0].reader, "garbage");
    assert!(d[0].reason.contains('%'), "{}", d[0].reason);
}

#[test]
fn readings_are_sanitised_before_alignment() {
    let marked_up =
        "**Complete** Template B-1 to<br>support the changes\n![x](y.png)\nyou made today";
    let prepared = prepare_one(&paragraph(), &[ok("a", marked_up), ok("b", marked_up)]);
    assert_eq!(texts(&prepared)[0], "Complete Template B-1 to");
    assert_eq!(prepared.summary.discarded, Vec::new());
    assert_eq!(prepared.summary.insertions, 0);
}

#[test]
fn regroups_and_insertions_are_counted_and_never_applied() {
    // "supportthe" joins two Vision words (a regroup: same text); "extra" is a
    // word Vision does not have (an insertion: never placed). They are apart
    // so that the aligner cannot trade one for the other.
    let reading = "Complete Template B-1 to\nsupportthe changes extra\nyou made today";
    let prepared = prepare_one(&paragraph(), &[ok("a", reading), ok("b", reading)]);
    assert_eq!(
        texts(&prepared),
        [
            "Complete Template B-1 to",
            "support the changes",
            "you made today"
        ]
    );
    assert_eq!(prepared.summary.regroups, 2);
    assert_eq!(prepared.summary.insertions, 2);
}

// ---- two columns -------------------------------------------------------------

const ROWS: usize = 6;

fn letter(i: usize) -> char {
    char::from(b'a' + u8::try_from(i).unwrap())
}

/// The text of one cell: three words, the last of the bottom-left cell being
/// Vision's "B-l".
fn cell(column: char, row: usize) -> String {
    let words: Vec<String> = (0..3)
        .map(|k| {
            if column == 'L' && row == ROWS - 1 && k == 2 {
                "B-l".to_owned()
            } else {
                format!("{column}{}{}", letter(row), letter(k))
            }
        })
        .collect();
    words.join(" ")
}

/// Two columns far apart, rows of 50 px pitch. Vision lists them row by row,
/// left cell then right cell.
fn two_columns() -> vision::Page {
    let mut lines = Vec::new();
    for row in 0..ROWS {
        #[allow(clippy::cast_precision_loss)]
        let y = 100.0 + 50.0 * row as f64;
        lines.push(text_line(&cell('L', row), 100.0, y));
        lines.push(text_line(&cell('R', row), 1500.0, y));
    }
    page(lines)
}

fn left_then_right(fix: bool) -> String {
    let column = |c: char| (0..ROWS).map(|r| cell(c, r)).collect::<Vec<_>>().join("\n");
    let text = format!("{}\n{}", column('L'), column('R'));
    if fix {
        text.replace("B-l", "B-1")
    } else {
        text
    }
}

fn straight_across(fix: bool) -> String {
    let text = (0..ROWS)
        .map(|r| format!("{} {}", cell('L', r), cell('R', r)))
        .collect::<Vec<_>>()
        .join("\n");
    if fix {
        text.replace("B-l", "B-1")
    } else {
        text
    }
}

#[test]
fn words_are_numbered_in_layout_order_so_a_column_by_column_reading_aligns() {
    let vision_page = two_columns();
    let layout = layout::group_page(&vision_page, &layout::Options::default());
    assert_eq!(layout.blocks.len(), 2, "two columns are two blocks");
    let words = flat_words(&vision_page, &layout);
    assert_eq!(words.len(), ROWS * 6);
    // All of the left block, then all of the right block.
    assert_eq!(words[0], "Laa");
    assert_eq!(words[ROWS * 3 - 1], "B-l");
    assert_eq!(words[ROWS * 3], "Raa");

    let prepared = prepare_one(
        &vision_page,
        &[
            ok("a", &left_then_right(true)),
            ok("b", &left_then_right(true)),
        ],
    );
    assert_eq!(prepared.summary.discarded, Vec::new());
    assert_eq!(prepared.summary.replaced.len(), 1);
    assert_eq!(prepared.summary.replaced[0].word, ROWS * 3 - 1);
    assert_eq!(
        texts(&prepared)[ROWS - 1],
        cell('L', ROWS - 1).replace("B-l", "B-1")
    );
}

#[test]
fn a_reading_straight_across_the_columns_is_kept_reordered_and_not_applied() {
    let vision_page = two_columns();
    let prepared = prepare_one(
        &vision_page,
        &[
            ok("col-a", &left_then_right(true)),
            ok("col-b", &left_then_right(true)),
            ok("across", &straight_across(true)),
        ],
    );
    assert_eq!(prepared.summary.discarded, Vec::new());
    let reordered: Vec<&str> = prepared
        .summary
        .reordered
        .iter()
        .map(|d| d.reader.as_str())
        .collect();
    assert_eq!(reordered, ["across"]);
    assert!(
        prepared
            .summary
            .to_string()
            .contains("kept re-ordered across: confirms and disputes only"),
        "{}",
        prepared.summary
    );
    // The two column readers still carry the fix.
    assert_eq!(
        prepared
            .summary
            .replaced
            .iter()
            .map(|r| r.readers.clone())
            .collect::<Vec<_>>(),
        [vec!["col-a".to_owned(), "col-b".to_owned()]]
    );
}

#[test]
fn the_across_reader_cannot_corrupt_text_even_when_it_is_the_only_help() {
    let vision_page = two_columns();
    let prepared = prepare_one(
        &vision_page,
        &[
            ok("col", &left_then_right(true)),
            ok("across", &straight_across(true)),
        ],
    );
    // The across reading is kept re-ordered: it agrees with the column
    // reading on the fix, but a re-ordered reading never makes a
    // replacement, so the digit word is only disputed; every word is
    // Vision's.
    assert_eq!(prepared.summary.discarded, Vec::new());
    assert_eq!(prepared.summary.reordered.len(), 1);
    let vision_texts: Vec<String> = prepare_one(&vision_page, &[])
        .lines
        .iter()
        .map(line_text)
        .collect();
    assert_eq!(texts(&prepared), vision_texts);
    assert_eq!(prepared.summary.disputed.len(), 1);
}

fn line_text(l: &pdf::Line) -> String {
    l.words
        .iter()
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn lines_are_written_block_by_block_in_layout_order() {
    let prepared = prepare_one(&two_columns(), &[]);
    let expected: Vec<String> = ['L', 'R']
        .iter()
        .flat_map(|&c| (0..ROWS).map(move |r| cell(c, r)))
        .collect();
    assert_eq!(texts(&prepared), expected);
    assert_eq!(prepared.summary.blocks, 2);
}

// ---- rows and baselines ------------------------------------------------------

/// A fragment whose word boxes end at `y + HEIGHT` but whose line corners
/// reach `drop` pixels lower, so the two baselines can be told apart.
fn fragment(text: &str, x: f64, y: f64, drop: f64) -> vision::Line {
    let mut line = text_line(text, x, y);
    let mut deep = line.bounds;
    deep.height += drop;
    line.corners = corners(deep);
    line
}

#[test]
fn fragments_of_one_row_in_one_block_merge_into_one_line() {
    // Gap 30 px: same block (limit 2 x 40) and same printed row.
    let left = fragment("PHILADELPHIA PA", 100.0, 500.0, 8.0);
    let right_x = left.bounds.x + left.bounds.width + 30.0;
    let right = fragment("0 19255", right_x, 500.0, 8.0);
    let prepared = prepare_one(&page(vec![left, right]), &[]);
    assert_eq!(texts(&prepared), ["PHILADELPHIA PA 0 19255"]);
    // A merged line is fitted to its word boxes, not to the corners.
    let base = prepared.lines[0].baseline;
    assert!((base.start.1 - 540.0).abs() < 1.5, "{base:?}");
}

#[test]
fn fragments_on_one_row_in_different_blocks_stay_separate_lines() {
    // Gap 100 px: wider than the block limit (80 px), narrower than the row
    // merge limit (3 x 40 = 120 px, `rows::same_row`), which only applies
    // inside a block.
    let left = fragment("PHILADELPHIA PA", 100.0, 500.0, 8.0);
    let right_x = left.bounds.x + left.bounds.width + 100.0;
    let right = fragment("0 19255", right_x, 500.0, 8.0);
    let vision_page = page(vec![left, right]);
    let layout = layout::group_page(&vision_page, &layout::Options::default());
    assert_eq!(layout.blocks.len(), 2);
    let prepared = prepare_one(&vision_page, &[]);
    assert_eq!(texts(&prepared), ["PHILADELPHIA PA", "0 19255"]);
    // An unmerged line takes its baseline from Vision's corner points.
    for line in &prepared.lines {
        assert!(
            (line.baseline.start.1 - 548.0).abs() < 1e-9,
            "{:?}",
            line.baseline
        );
        assert!((line.height - 48.0).abs() < 1e-9);
    }
}

#[test]
fn the_baseline_follows_the_corners_with_a_real_tilt_kept() {
    // The text itself is rotated by slope 0.1: bottom-left (100, 540),
    // bottom-right (500, 580), top edge 40 px above, perpendicular-ish.
    let mut line = text_line("tilted text", 100.0, 500.0);
    line.corners = [
        Point { x: 100.0, y: 500.0 },
        Point { x: 500.0, y: 540.0 },
        Point { x: 500.0, y: 580.0 },
        Point { x: 100.0, y: 540.0 },
    ];
    let prepared = prepare_one(&page(vec![line]), &[]);
    let base = prepared.lines[0].baseline;
    assert_eq!(base.start, (100.0, 540.0));
    assert_eq!(base.end, (500.0, 580.0));
    assert!((prepared.lines[0].height - 40.0).abs() < 1e-9);
}

#[test]
fn a_slope_under_the_levelling_limit_is_written_level() {
    let mut line = text_line("nearly level", 100.0, 500.0);
    let rise = 400.0 * pdf::baseline::LEVEL_SLOPE / 2.0;
    line.corners = [
        Point { x: 100.0, y: 500.0 },
        Point {
            x: 500.0,
            y: 500.0 + rise,
        },
        Point {
            x: 500.0,
            y: 540.0 + rise,
        },
        Point { x: 100.0, y: 540.0 },
    ];
    let prepared = prepare_one(&page(vec![line]), &[]);
    let base = prepared.lines[0].baseline;
    assert_eq!(base.start.1, base.end.1);
}

#[test]
fn a_line_with_unusable_corners_falls_back_to_its_word_boxes() {
    let mut line = text_line("odd corners", 100.0, 500.0);
    line.corners = [Point {
        x: f64::NAN,
        y: 0.0,
    }; 4];
    let prepared = prepare_one(&page(vec![line]), &[]);
    assert_eq!(texts(&prepared), ["odd corners"]);
    assert!((prepared.lines[0].baseline.start.1 - 540.0).abs() < 1.5);
}

/// A line whose corners give the baseline `start` to `end` and whose word
/// boxes are level (the words sit where the line is read).
fn line_with_corner_baseline(start: (f64, f64), end: (f64, f64)) -> vision::Line {
    let mut line = text_line("steep but readable text", 100.0, 500.0);
    line.corners = [
        Point {
            x: start.0,
            y: start.1 - 40.0,
        },
        Point {
            x: end.0,
            y: end.1 - 40.0,
        },
        Point { x: end.0, y: end.1 },
        Point {
            x: start.0,
            y: start.1,
        },
    ];
    line
}

#[test]
fn a12_one_reading_too_large_to_align_costs_only_itself() {
    const FILLER: &str = "lorem ipsum dolor sit amet lorem ipsum dolor";
    let mut lines = paragraph().lines;
    for i in 0..5_u8 {
        lines.push(text_line(FILLER, 100.0, 300.0 + 50.0 * f64::from(i)));
    }
    let full = format!("{READING_PARAGRAPH}\n{}", [FILLER; 5].join("\n"));
    // 500 000 words in under 1 MiB: with the page's 50 words the alignment
    // table would have 25 million cells, over the aligner's 16 million.
    let huge = "a ".repeat(500_000);
    let prepared = prepare_one(
        &page(lines),
        &[ok("a", &full), ok("b", &full), ok("huge", &huge)],
    );
    let s = &prepared.summary;
    assert!(s.warnings.is_empty(), "{:?}", s.warnings);
    assert_eq!(s.replaced.len(), 1, "the two good readings still replace");
    assert_eq!(texts(&prepared)[0], "Complete Template B-1 to");
    assert_eq!(s.discarded.len(), 1, "{:?}", s.discarded);
    assert_eq!(s.discarded[0].reader, "huge");
    assert!(
        s.discarded[0].reason.contains("too large to align"),
        "{}",
        s.discarded[0].reason
    );
    // The other readers are counted as read and kept.
    assert_eq!(s.readers.iter().map(|r| r.discarded).sum::<usize>(), 1);
}

#[test]
fn a8_a_corner_baseline_the_writer_would_refuse_falls_back_to_the_word_boxes() {
    // 70 degrees, leftwards, and a zero-length baseline: the writer takes
    // none of them (it wants rightwards, within 60 degrees of level).
    for (start, end) in [
        ((100.0, 540.0), (250.0, 940.0)),
        ((500.0, 540.0), (100.0, 540.0)),
        ((100.0, 540.0), (100.0, 540.0)),
    ] {
        let prepared = prepare_one(&page(vec![line_with_corner_baseline(start, end)]), &[]);
        assert_eq!(
            texts(&prepared),
            ["steep but readable text"],
            "{start:?} {end:?}"
        );
        assert!(
            prepared.lines.iter().all(pdf::Line::is_placeable),
            "{start:?} {end:?}: {:?}",
            prepared.lines
        );
        // The word boxes' baseline: the bottom of the level words.
        assert!((prepared.lines[0].baseline.start.1 - 540.0).abs() < 1.5);
    }
}

#[test]
fn a8_a_corner_baseline_the_writer_accepts_is_kept_even_when_steep() {
    // 59 degrees: steep, but the writer takes it, so it is kept.
    let line = line_with_corner_baseline((100.0, 540.0), (300.0, 540.0 + 200.0 * 1.66));
    let prepared = prepare_one(&page(vec![line]), &[]);
    assert!(prepared.lines[0].is_placeable());
    assert_eq!(prepared.lines[0].baseline.start, (100.0, 540.0));
}

#[test]
fn a8_words_the_text_layer_lacks_are_counted_per_page() {
    use crate::pdf::PageReport;

    let kept = text_line("kept words here", 100.0, 100.0);
    // No usable word box and no usable corners: the whole line has no place.
    let mut lost = text_line("lost one", 100.0, 200.0);
    for w in &mut lost.words {
        w.bounds.width = 0.0;
    }
    lost.corners = [Point {
        x: f64::NAN,
        y: 0.0,
    }; 4];
    let prepared = prepare_one(&page(vec![kept, lost]), &[]);
    assert_eq!(prepared.summary.words, 5);
    let report = |words_written, lines_skipped| PageReport {
        width_pt: 1.0,
        height_pt: 1.0,
        lines_written: 1,
        lines_skipped,
        words_written,
        words_skipped: 0,
        added_written: 0,
        picture_replaced: false,
    };
    // The writer saw only the kept line: 2 of 5 words are missing.
    let found = omissions(std::slice::from_ref(&prepared), &[report(3, 0)]);
    assert_eq!(
        found,
        [Omission {
            page: 0,
            words: 2,
            added: 0,
            lines_skipped: 0
        }]
    );
    // Nothing missing: nothing reported.
    let none = omissions(&[prepared], &[report(5, 0)]);
    assert!(none.is_empty(), "{none:?}");
}

#[test]
fn a_vision_line_without_words_is_skipped() {
    let mut empty = text_line("x", 100.0, 100.0);
    empty.words.clear();
    let prepared = prepare_one(&page(vec![empty, text_line("kept", 100.0, 150.0)]), &[]);
    assert_eq!(texts(&prepared), ["kept"]);
}

// ---- the run: page and block calls on one bounded pool ---------------------------

/// Cuts nothing: every crop is the text `crop:PAGE-BYTE:x:y:w:h`, and every
/// call is recorded.
#[derive(Default)]
struct FakeCutter {
    calls: AtomicUsize,
    /// The rectangles of each call, in call order.
    seen: Mutex<Vec<Vec<PixelRect>>>,
    /// The index of a rectangle that cannot be cut.
    fail: Option<usize>,
}

impl Cutter for FakeCutter {
    fn cut(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen.lock().unwrap().push(rects.to_vec());
        rects
            .iter()
            .enumerate()
            .map(|(i, r)| {
                if self.fail == Some(i) {
                    Err("no pixels".to_owned())
                } else {
                    Ok(
                        format!("crop:{}:{}:{}:{}:{}", image[0], r.x, r.y, r.width, r.height)
                            .into_bytes(),
                    )
                }
            })
            .collect()
    }
}

/// The pages' readings, as `prepare_with` makes them on empty pages (so only
/// the calls themselves matter), per page in reader order.
fn read_pages(
    images: &[Vec<u8>],
    readers: &[Box<dyn Reader>],
    workers: usize,
) -> Vec<Vec<ReadOutcome>> {
    let options = Options {
        workers,
        keep_readings: true,
        ..Options::default()
    };
    prepare_with(
        images,
        || images.iter().map(|_| Ok(page(Vec::new()))).collect(),
        readers,
        &options,
        &FakeCutter::default(),
    )
    .unwrap()
    .into_iter()
    .map(|p| p.readings)
    .collect()
}

/// Shared by every [`Echo`]: how many calls overlap, and which replies were
/// made.
#[derive(Clone, Default)]
struct Counters {
    running: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
    seen: Arc<Mutex<HashSet<String>>>,
}

/// Echoes `name:first-byte`, counting how many calls overlap.
struct Echo {
    name: String,
    scope: Scope,
    nap: Duration,
    counters: Counters,
}

impl Echo {
    fn new(name: &str, counters: &Counters) -> Self {
        Self {
            name: name.to_owned(),
            scope: Scope::Page,
            nap: Duration::from_millis(30),
            counters: counters.clone(),
        }
    }
}

impl Reader for Echo {
    fn name(&self) -> &str {
        &self.name
    }
    fn scope(&self) -> Scope {
        self.scope
    }
    fn read(&self, image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        let c = &self.counters;
        let now = c.running.fetch_add(1, Ordering::SeqCst) + 1;
        c.peak.fetch_max(now, Ordering::SeqCst);
        thread::sleep(self.nap);
        c.running.fetch_sub(1, Ordering::SeqCst);
        let reply = match self.scope {
            Scope::Page => format!("{}:{}", self.name, image[0]),
            Scope::Block => format!("{}:{}", self.name, String::from_utf8_lossy(image)),
        };
        c.seen.lock().unwrap().insert(reply.clone());
        if image[0] == 250 {
            return Err(ReadError::Protocol("boom".into()));
        }
        Ok(reply)
    }
}

#[test]
fn read_pages_runs_every_page_and_reader_with_bounded_workers_in_input_order() {
    let counters = Counters::default();
    let readers: Vec<Box<dyn Reader>> = ["r0", "r1"]
        .iter()
        .map(|n| Box::new(Echo::new(n, &counters)) as Box<dyn Reader>)
        .collect();
    let images: Vec<Vec<u8>> = vec![vec![1], vec![2], vec![250], vec![4], vec![5]];
    let outcomes = read_pages(&images, &readers, 3);
    let (peak, seen) = (&counters.peak, &counters.seen);

    assert_eq!(outcomes.len(), 5);
    for (p, per_page) in outcomes.iter().enumerate() {
        assert_eq!(per_page.len(), 2);
        for (r, outcome) in per_page.iter().enumerate() {
            assert_eq!(outcome.reader, format!("r{r}"));
            assert_eq!(outcome.block, None);
            if images[p][0] == 250 {
                assert!(matches!(outcome.result, Err(ReadError::Protocol(_))));
            } else {
                assert_eq!(
                    outcome.result.as_ref().unwrap(),
                    &format!("r{r}:{}", images[p][0])
                );
            }
            assert!(outcome.elapsed >= Duration::from_millis(30));
        }
    }
    let peak = peak.load(Ordering::SeqCst);
    assert!((2..=3).contains(&peak), "peak concurrency {peak}");
    assert_eq!(seen.lock().unwrap().len(), 10);
}

#[test]
fn read_pages_with_no_readers_or_no_pages_is_empty_per_page() {
    let images: Vec<Vec<u8>> = vec![vec![1], vec![2]];
    let none: Vec<Box<dyn Reader>> = Vec::new();
    assert_eq!(read_pages(&images, &none, 8), vec![Vec::new(), Vec::new()]);
    assert_eq!(
        read_pages(&Vec::<Vec<u8>>::new(), &none, 8),
        Vec::<Vec<ReadOutcome>>::new()
    );
}

/// Replies with the paragraph text (or fails) whatever the image.
struct Fixed(&'static str, Option<&'static str>);

impl Reader for Fixed {
    fn name(&self) -> &str {
        self.0
    }
    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        self.1
            .map(str::to_owned)
            .ok_or_else(|| ReadError::Protocol("no reply".into()))
    }
}

#[test]
fn prepare_runs_vision_and_readers_and_returns_one_prepared_page_per_image() {
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Fixed("a", Some(READING_PARAGRAPH))),
        Box::new(Fixed("b", Some(READING_PARAGRAPH))),
        Box::new(Fixed("c", None)),
    ];
    let images = vec![TINY_JPEG.to_vec(), TINY_JPEG.to_vec()];
    let pages = prepare(
        &images,
        || vec![Ok(paragraph()), Ok(page(Vec::new()))],
        &readers,
        &Options::default(),
    )
    .unwrap();
    assert_eq!(pages.len(), 2);
    assert_eq!(texts(&pages[0])[0], "Complete Template B-1 to");
    assert_eq!(pages[0].summary.discarded.len(), 1);
    assert_eq!(pages[1].lines, Vec::new());
}

#[test]
fn a_vision_failure_fails_the_run_naming_the_page() {
    let images = vec![TINY_JPEG.to_vec(), TINY_JPEG.to_vec()];
    let result = prepare(
        &images,
        || vec![Ok(paragraph()), Err(vision::VisionError::UndecodableImage)],
        &[],
        &Options::default(),
    );
    match result {
        Err(PipelineError::Vision { page, error }) => {
            assert_eq!(page, 1);
            assert_eq!(error, vision::VisionError::UndecodableImage);
        }
        other => panic!("expected a Vision error, got {other:?}"),
    }
}

#[test]
fn a_worker_that_cannot_start_closes_the_queue_and_fails_the_run_instead_of_hanging() {
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Fixed("a", Some(READING_PARAGRAPH)))];
    let images = vec![TINY_JPEG.to_vec()];
    let recognized = std::cell::Cell::new(false);
    pool::FAIL_SPAWN_AT.with(|f| f.set(Some(1)));
    let result = prepare(
        &images,
        || {
            recognized.set(true);
            vec![Ok(paragraph())]
        },
        &readers,
        &Options {
            workers: 3,
            ..Options::default()
        },
    );
    pool::FAIL_SPAWN_AT.with(|f| f.set(None));
    assert!(
        matches!(
            result,
            Err(PipelineError::Spawn(std::io::ErrorKind::WouldBlock))
        ),
        "{result:?}"
    );
    assert!(!recognized.get(), "nothing was sent to Vision");
}

#[test]
fn a_recognizer_that_returns_the_wrong_number_of_pages_is_an_error_not_a_panic() {
    let images = vec![TINY_JPEG.to_vec()];
    let result = prepare(&images, Vec::new, &[], &Options::default());
    assert!(
        matches!(result, Err(PipelineError::PageCount { .. })),
        "{result:?}"
    );
}

// ---- PDF -----------------------------------------------------------------------

#[test]
fn write_pdf_streams_pages_whose_text_layer_has_the_corrected_words() {
    let prepared = vec![
        prepare_one(
            &paragraph(),
            &[ok("a", READING_PARAGRAPH), ok("b", READING_PARAGRAPH)],
        ),
        prepare_one(&page(Vec::new()), &[]),
    ];
    let images = vec![TINY_JPEG.to_vec(), TINY_JPEG.to_vec()];
    let (bytes, reports) = write_pdf(Vec::new(), &images, &prepared, 72.0).unwrap();
    assert_eq!(reports.len(), 2);
    assert_eq!(reports[0].lines_written, 3);
    assert_eq!(reports[0].words_written, 10);
    let doc = lopdf::Document::load_mem(&bytes).unwrap();
    assert_eq!(doc.get_pages().len(), 2);
    let text = doc.extract_text(&[1]).unwrap();
    assert!(text.contains("Template B-1 to"), "{text:?}");
    assert!(!text.contains("B-l"));
}

#[test]
fn a_stored_picture_the_writer_rejects_becomes_the_scan_not_a_failed_document() {
    let prepared = vec![
        prepare_one(&paragraph(), &[]),
        prepare_one(&page(Vec::new()), &[]),
    ];
    let images = vec![TINY_JPEG.to_vec(), TINY_JPEG.to_vec()];
    // Page 1's re-encoded picture is not a JPEG at all; page 2's layers
    // claim a background that does not cover the page. The background is
    // a JPEG of other bytes than the scan's (a comment segment after its
    // start), so that finding the scan's bytes twice means both pages hold
    // the scan, not that the background was written.
    let bad_jpeg = crate::pageimage::Image {
        bytes: b"not a jpeg".to_vec(),
        width: 40,
        height: 30,
        grey: false,
        codec: crate::pageimage::Codec::Jpeg,
    };
    let mut background = TINY_JPEG[..2].to_vec();
    background.extend_from_slice(&[0xFF, 0xFE, 0x00, 0x08, b'o', b't', b'h', b'e', b'r', b'!']);
    background.extend_from_slice(&TINY_JPEG[2..]);
    let short = crate::pageimage::Layers {
        width: 40,
        height: 30,
        background: crate::pageimage::Image {
            bytes: background.clone(),
            width: 40,
            height: 30,
            grey: false,
            codec: crate::pageimage::Codec::Jpeg,
        },
        background_scale: 0,
        pictures: Vec::new(),
        inks: Vec::new(),
        bitonal: false,
    };
    let stored = vec![Stored::Recompressed(bad_jpeg), Stored::Layered(short)];
    let (bytes, reports) = write_pdf_stored(
        Vec::new(),
        &images,
        &stored,
        &prepared,
        72.0,
        Metadata::untitled_now(),
    )
    .unwrap();
    assert_eq!(reports.len(), 2);
    assert_eq!(reports[0].words_written, 10);
    assert!(reports.iter().all(|r| r.picture_replaced));
    let doc = lopdf::Document::load_mem(&bytes).unwrap();
    assert_eq!(doc.get_pages().len(), 2);
    // Both pages embed the scan as received, and nothing of the refused
    // pictures was written.
    let count = |what: &[u8]| bytes.windows(what.len()).filter(|w| *w == what).count();
    assert_eq!(count(TINY_JPEG), 2);
    assert_eq!(count(&background), 0);
    // Pages stored as received are not replaced.
    let good = vec![Stored::Original, Stored::Original];
    let (_, reports) = write_pdf_stored(
        Vec::new(),
        &images,
        &good,
        &prepared,
        72.0,
        Metadata::untitled_now(),
    )
    .unwrap();
    assert!(reports.iter().all(|r| !r.picture_replaced));
}

#[test]
fn a_placement_the_writer_refuses_writes_the_rendered_page_and_counts_as_replaced() {
    // Two placed pages stored as received: page 1's placement has an
    // unusable map (the writer refuses it), page 2's is good. The scanner's
    // JPEG is other bytes than the rendered page's (a comment segment), so
    // where each was embedded can be told.
    let prepared = vec![
        prepare_one(&page(Vec::new()), &[]),
        prepare_one(&page(Vec::new()), &[]),
    ];
    let rendered = vec![TINY_JPEG.to_vec(), TINY_JPEG.to_vec()];
    let mut scanned = TINY_JPEG[..2].to_vec();
    scanned.extend_from_slice(&[0xFF, 0xFE, 0x00, 0x08, b's', b'c', b'a', b'n', b'n', b'r']);
    scanned.extend_from_slice(&TINY_JPEG[2..]);
    let placement = |to_page| pdf::Placement {
        width: 40,
        height: 30,
        to_page,
        paper_rgb: [255, 255, 255],
    };
    let bad = crate::geometry::Affine {
        a: 0.0,
        d: 0.0,
        ..crate::geometry::Affine::IDENTITY
    };
    let originals = vec![
        Some(Original {
            jpeg: scanned.clone(),
            placement: placement(bad),
        }),
        Some(Original {
            jpeg: scanned.clone(),
            placement: placement(crate::geometry::Affine::IDENTITY),
        }),
    ];
    let (bytes, reports) = write_pdf_placed(
        Vec::new(),
        &rendered,
        &originals,
        &[Stored::Original, Stored::Original],
        &prepared,
        72.0,
        Metadata::untitled_now(),
    )
    .unwrap();
    assert_eq!(
        reports
            .iter()
            .map(|r| r.picture_replaced)
            .collect::<Vec<_>>(),
        [true, false]
    );
    let doc = lopdf::Document::load_mem(&bytes).unwrap();
    assert_eq!(doc.get_pages().len(), 2);
    // Page 1 holds the rendered page, page 2 the scanner's JPEG.
    let count = |what: &[u8]| bytes.windows(what.len()).filter(|w| *w == what).count();
    assert_eq!(count(&scanned), 1);
    assert_eq!(count(TINY_JPEG), 1);
}

#[test]
fn write_pdf_refuses_a_page_count_mismatch() {
    let prepared = vec![prepare_one(&page(Vec::new()), &[])];
    let images: Vec<Vec<u8>> = Vec::new();
    assert!(write_pdf(Vec::new(), &images, &prepared, 72.0).is_err());
}

#[test]
fn expected_json_lists_pages_lines_and_words_for_the_pdf_checker() {
    let prepared = vec![prepare_one(&paragraph(), &[])];
    let images = vec![TINY_JPEG.to_vec()];
    let (_, reports) = write_pdf(Vec::new(), &images, &prepared, 72.0).unwrap();
    let json = expected_json(&prepared, &reports, 72.0, false);
    let page = &json["pages"][0];
    assert_eq!(page["dpi"], 72.0);
    assert_eq!(page["lines"].as_array().unwrap().len(), 3);
    assert_eq!(page["lines"][0]["words"][2]["text"], "B-l");
    assert_eq!(page["lines"][0]["words"][0]["x"], 100.0);
    assert!(page["lines"][0]["baseline"][0][0].is_number());
    assert!(page["width_pt"].is_number());
}

// ---- summary text ----------------------------------------------------------------

#[test]
fn the_summary_lists_counts_replacements_disputes_discards_and_timings() {
    let prepared = prepare_one(
        &paragraph(),
        &[
            ok("a", READING_PARAGRAPH),
            ok("b", READING_PARAGRAPH),
            ok("c", "unrelated nonsense words only"),
            failed("d"),
        ],
    );
    let text = prepared.summary.with_text().to_string();
    for needle in [
        "10 words",
        "1 replaced",
        "0 disputed",
        "B-l -> B-1",
        "discarded c",
        "discarded d",
        "connection refused",
        "reader a (page): calls 1, failed 0, discarded 0, re-ordered 0, wall 0.01s",
    ] {
        assert!(text.contains(needle), "summary lacks {needle:?}:\n{text}");
    }
    // The default form has the same facts without the words.
    let safe = prepared.summary.to_string();
    for needle in [
        "1 replaced",
        "replaced word 2 (a, b)",
        "discarded d: failed: connection failed",
    ] {
        assert!(safe.contains(needle), "summary lacks {needle:?}:\n{safe}");
    }
    for word in ["B-l", "B-1", "connection refused"] {
        assert!(!safe.contains(word), "summary leaks {word:?}:\n{safe}");
    }
}

#[test]
fn the_summary_names_a_dispute_with_its_alternatives() {
    let prepared = prepare_one(
        &paragraph(),
        &[
            ok("a", READING_PARAGRAPH),
            ok("b", &VISION_PARAGRAPH.join("\n")),
        ],
    );
    let text = prepared.summary.with_text().to_string();
    assert!(text.contains("1 disputed"), "{text}");
    assert!(text.contains("B-l"), "{text}");
    assert!(text.contains("B-1 (a)"), "{text}");
    let safe = prepared.summary.to_string();
    assert!(
        safe.contains("disputed word 2: 1 alternative(s) (a)"),
        "{safe}"
    );
    assert!(!safe.contains("B-l") && !safe.contains("B-1"), "{safe}");
}

// ---- the candidates of a dispute: class A before class B -------------------------

/// Vision's `100` and `amber` as two blocks, side by side.
fn value_and_label() -> vision::Page {
    page(vec![
        text_line("100", 100.0, 100.0),
        text_line("amber", 1500.0, 100.0),
    ])
}

/// The tiebreaker's candidates for the page's first word after `outcomes`.
fn candidates_of_word_zero(outcomes: &[ReadOutcome]) -> Vec<Option<String>> {
    let prepared = prepare_one(&value_and_label(), outcomes);
    assert_eq!(prepared.summary.replaced, Vec::new());
    assert_eq!(prepared.summary.reordered.len(), 1, "{}", prepared.summary);
    let dispute = prepared
        .summary
        .disputed
        .iter()
        .find(|d| d.word == 0)
        .unwrap_or_else(|| panic!("word 0 is not disputed: {}", prepared.summary));
    assert_eq!(dispute.vision, "100");
    tiebreak::candidates::candidates(&dispute.vision, &dispute.alternatives)
}

#[test]
fn a_text_only_a_re_ordered_reading_gave_comes_after_every_class_a_text() {
    // The re-ordered reading comes first and says 109; class-A readers say
    // 200 and 201.
    let c = candidates_of_word_zero(&[
        ok("moved", "amber 109 #"),
        ok("a", "200 amber"),
        ok("b", "201 amber"),
    ]);
    let texts: Vec<&str> = c.iter().map(|t| t.as_deref().unwrap()).collect();
    assert_eq!(texts, ["100", "200", "201", "109"]);
}

#[test]
fn the_candidate_cap_never_drops_a_class_a_text_for_a_class_b_one() {
    let mut outcomes = vec![ok("moved", "amber 109 #")];
    for n in 0..25 {
        outcomes.push(ok(&format!("p{n}"), &format!("{} amber", 200 + n)));
    }
    let c = candidates_of_word_zero(&outcomes);
    assert_eq!(c.len(), tiebreak::candidates::MAX_CANDIDATES);
    let texts: Vec<&str> = c.iter().map(|t| t.as_deref().unwrap()).collect();
    assert!(texts.contains(&"224"), "{texts:?}");
    assert!(!texts.contains(&"109"), "{texts:?}");
    assert_eq!(texts[0], "100");
}

#[test]
fn alternatives_of_puts_class_a_texts_before_class_b_ones_and_joins_readers() {
    let vote = |reading, text: &str, class| WordVote {
        reading,
        vote: Vote::Different(text.to_owned()),
        class,
        moved: false,
        beside_insertion: false,
    };
    let votes = [
        vote(0, "109", Class::Reordered),
        vote(1, "200", Class::InOrder),
        vote(2, "109", Class::InOrder),
        vote(3, "109", Class::Reordered),
        vote(4, "300", Class::Reordered),
    ];
    let names = ["b0", "a1", "a2", "b3", "b4"];
    let alternatives = alternatives_of("100", &votes, &names);
    let found: Vec<(&str, Vec<&str>)> = alternatives
        .iter()
        .map(|a| {
            (
                a.text.as_deref().unwrap(),
                a.readers.iter().map(String::as_str).collect(),
            )
        })
        .collect();
    assert_eq!(
        found,
        [
            ("109", vec!["b0", "a2", "b3"]),
            ("200", vec!["a1"]),
            ("300", vec!["b4"]),
        ]
    );
}

#[test]
fn alternatives_of_puts_count_variants_first_within_each_class() {
    let vote = |reading, text: &str, class| WordVote {
        reading,
        vote: Vote::Different(text.to_owned()),
        class,
        moved: false,
        beside_insertion: false,
    };
    let votes = [
        vote(0, "zz", Class::Reordered),
        vote(1, "abc", Class::InOrder),
        vote(2, "1O0", Class::Reordered),
        // Differs from Vision's 100 in a count.
        vote(3, "10000", Class::InOrder),
        // Differs from 1O0 in a count.
        vote(4, "1OO0", Class::Reordered),
    ];
    let names = ["b0", "a1", "b2", "a3", "b4"];
    let found: Vec<String> = alternatives_of("100", &votes, &names)
        .into_iter()
        .filter_map(|a| a.text)
        .collect();
    assert_eq!(found, ["10000", "abc", "1O0", "1OO0", "zz"]);
}
