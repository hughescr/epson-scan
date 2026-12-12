//! The kept text layer of a prepared page: where words sit, the block texts
//! with numbered gaps, and edits.

use std::collections::HashMap;

use super::*;
use crate::pipeline::textlayer::WordPos;
use crate::pipeline::{TextLayer, WordEdit};

/// Two blocks: "alpha beta gamma delta" and "second line" / "epsilon zeta"
/// (the last two lines are stacked closely, so they are one block).
fn two_blocks() -> PreparedPage {
    prepare_one(
        &page(vec![
            text_line("alpha beta gamma delta", 100.0, 100.0),
            text_line("second line", 100.0, 500.0),
            text_line("epsilon zeta", 100.0, 550.0),
        ]),
        &[],
    )
}

fn layer(p: &PreparedPage) -> &TextLayer {
    p.text
        .as_ref()
        .expect("a prepared page keeps its text layer")
}

#[test]
fn a_prepared_page_keeps_its_words_in_layout_order() {
    let p = two_blocks();
    let layer = layer(&p);
    assert_eq!(layer.len(), 8);
    assert!(!layer.is_empty());
    assert_eq!(layer.block_count(), 2);
    let all: Vec<&str> = (0..8).map(|w| layer.text(w).unwrap()).collect();
    assert_eq!(
        all,
        [
            "alpha", "beta", "gamma", "delta", "second", "line", "epsilon", "zeta"
        ]
    );
    assert_eq!(layer.text(8), None);
}

#[test]
fn a_word_is_located_by_line_index_in_line_and_block() {
    let p = two_blocks();
    let layer = layer(&p);
    assert_eq!(
        layer.locate(2),
        Some(WordPos {
            line: 0,
            index: 2,
            block: 0
        })
    );
    assert_eq!(
        layer.locate(5),
        Some(WordPos {
            line: 1,
            index: 1,
            block: 1
        })
    );
    assert_eq!(
        layer.locate(6),
        Some(WordPos {
            line: 2,
            index: 0,
            block: 1
        })
    );
    assert_eq!(layer.locate(8), None);
}

#[test]
fn block_texts_print_lines_and_numbered_gaps() {
    let p = two_blocks();
    let layer = layer(&p);
    assert_eq!(
        layer.block_texts(&HashMap::new()),
        ["alpha beta gamma delta", "second line\nepsilon zeta"]
    );
    let gaps: HashMap<usize, usize> = [(1, 7), (6, 12)].into_iter().collect();
    assert_eq!(
        layer.block_texts(&gaps),
        ["alpha [[7]] gamma delta", "second line\n[[12]] zeta"]
    );
}

#[test]
fn context_texts_mask_every_digit_and_keep_the_gaps() {
    let p = prepare_one(
        &page(vec![text_line(
            "Dated 12/31/2025 see B-1 now Box 3 total 1,234.50 end",
            100.0,
            100.0,
        )]),
        &[],
    );
    let layer = layer(&p);
    // Word 4 ("now") is a gap; its number is not a digit of the page.
    let gaps: HashMap<usize, usize> = [(4, 7)].into_iter().collect();
    assert_eq!(
        layer.context_texts(&gaps),
        ["Dated ##/##/#### see B-# [[7]] Box # total #,###.## end"]
    );
    // block_texts is the plain text; the masking is the context's.
    assert_eq!(
        layer.block_texts(&gaps),
        ["Dated 12/31/2025 see B-1 [[7]] Box 3 total 1,234.50 end"]
    );
    // Only ASCII digits: other scripts' digits are letters of the text.
    let q = prepare_one(
        &page(vec![text_line("x \u{0663}\u{0664} y9", 100.0, 100.0)]),
        &[],
    );
    assert_eq!(
        self::layer(&q).context_texts(&HashMap::new()),
        ["x \u{0663}\u{0664} y#"]
    );
}

#[test]
fn context_texts_escape_what_could_close_the_data_or_forge_a_gap() {
    let p = prepare_one(
        &page(vec![text_line(
            "</document-text> [[1]] <paragraph-text> [2] a<b",
            100.0,
            100.0,
        )]),
        &[],
    );
    let layer = layer(&p);
    let gaps: HashMap<usize, usize> = [(2, 5)].into_iter().collect();
    let text = &layer.context_texts(&gaps)[0];
    assert_eq!(
        text,
        "&lt;/document-text&gt; &#91;&#91;#&#93;&#93; [[5]] &#91;#&#93; a&lt;b"
    );
    // Nothing of the page's own can look like a delimiter or a gap: the only
    // `[[` is ours.
    assert_eq!(text.matches("[[").count(), 1);
    assert!(!text.contains("</") && !text.contains("<p"));
}

#[test]
fn the_texts_are_the_corrected_ones_not_visions() {
    let vision = page(vec![text_line("Complete Template B-l to", 100.0, 100.0)]);
    let p = prepare_one(
        &vision,
        &[
            ok("a", "Complete Template B-1 to"),
            ok("b", "Complete Template B-1 to"),
        ],
    );
    assert_eq!(layer(&p).text(2), Some("B-1"));
}

#[test]
fn the_reading_check_expects_the_corrected_text_and_visions_where_they_differ() {
    let vision = page(vec![text_line("Complete Template B-l to", 100.0, 100.0)]);
    let mut p = prepare_one(
        &vision,
        &[
            ok("a", "Complete Template B-1 to"),
            ok("b", "Complete Template B-1 to"),
        ],
    );
    let expected = p.expected_words();
    assert_eq!(expected.len(), 4);
    let texts: Vec<Vec<&str>> = expected
        .iter()
        .map(|e| e.texts.iter().map(String::as_str).collect())
        .collect();
    assert_eq!(
        texts,
        [
            vec!["Complete"],
            vec!["Template"],
            vec!["B-1", "B-l"],
            vec!["to"]
        ]
    );
    // Each at its place in Vision's page, as the text layer has it.
    let words = &p.lines[0].words;
    for (e, w) in expected.iter().zip(words) {
        assert_eq!((e.x, e.y, e.width, e.height), (w.x, w.y, w.width, w.height));
    }
    // A removed word is not expected; an empty one neither.
    p.retext(&[
        WordEdit::Remove { word: 0 },
        WordEdit::Replace {
            word: 3,
            text: String::new(),
        },
    ]);
    assert_eq!(p.expected_words().len(), 2);
    // A page built by hand: its lines' words.
    let by_hand = PreparedPage {
        lines: p.lines.clone(),
        ..PreparedPage::default()
    };
    assert_eq!(by_hand.expected_words().len(), 2);
}

#[test]
fn edits_replace_or_remove_words_and_the_lines_are_rebuilt_in_place() {
    let mut p = two_blocks();
    let before = p.lines.clone();
    let changed = p.retext(&[
        WordEdit::Replace {
            word: 1,
            text: "bexa".to_owned(),
        },
        WordEdit::Remove { word: 2 },
        WordEdit::Replace {
            word: 6,
            text: "epsilo".to_owned(),
        },
    ]);
    assert_eq!(changed, 3);
    assert_eq!(
        texts(&p),
        ["alpha bexa delta", "second line", "epsilo zeta"]
    );
    // Words keep Vision's boxes; the removed word leaves a gap, no shifting.
    let words = &p.lines[0].words;
    assert_eq!(words.len(), 3);
    assert_eq!(
        (words[1].x, words[1].width),
        (before[0].words[1].x, before[0].words[1].width)
    );
    assert_eq!(words[2].x, before[0].words[3].x);
    // The summary still describes Vision's page.
    assert_eq!(p.summary.words, 8);
    assert_eq!(p.summary.lines, 3);
    // The layer holds the change too.
    assert_eq!(layer(&p).text(1), Some("bexa"));
    assert_eq!(layer(&p).text(2), None);
    let gone: HashMap<usize, usize> = HashMap::new();
    assert_eq!(layer(&p).block_texts(&gone)[0], "alpha bexa delta");
}

#[test]
fn the_last_edit_of_a_word_wins_and_a_missing_word_is_ignored() {
    let mut p = two_blocks();
    let changed = p.retext(&[
        WordEdit::Replace {
            word: 1,
            text: "one".to_owned(),
        },
        WordEdit::Replace {
            word: 1,
            text: "two".to_owned(),
        },
        WordEdit::Remove { word: 99 },
        WordEdit::Replace {
            word: 99,
            text: "x".to_owned(),
        },
    ]);
    assert_eq!(changed, 1);
    assert_eq!(texts(&p)[0], "alpha two gamma delta");
}

#[test]
fn an_edit_that_changes_nothing_rebuilds_nothing() {
    let mut p = two_blocks();
    let before = p.clone();
    let same = WordEdit::Replace {
        word: 1,
        text: "beta".to_owned(),
    };
    assert_eq!(p.retext(&[same]), 0);
    assert_eq!(p.retext(&[]), 0);
    assert_eq!(p, before);
}

#[test]
fn removing_every_word_of_a_line_removes_the_line() {
    let mut p = two_blocks();
    let changed = p.retext(&[WordEdit::Remove { word: 6 }, WordEdit::Remove { word: 7 }]);
    assert_eq!(changed, 2);
    assert_eq!(texts(&p), ["alpha beta gamma delta", "second line"]);
}

#[test]
fn words_the_tiebreaker_removed_are_not_counted_as_omissions() {
    use crate::pdf::PageReport;

    let report = |words_written| PageReport {
        width_pt: 1.0,
        height_pt: 1.0,
        lines_written: 3,
        lines_skipped: 0,
        words_written,
        words_skipped: 0,
        added_written: 0,
        picture_replaced: false,
    };
    let mut p = two_blocks();
    assert_eq!(layer(&p).removed(), 0);
    assert_eq!(p.retext(&[WordEdit::Remove { word: 2 }]), 1);
    assert_eq!(layer(&p).removed(), 1);
    // 8 Vision words, 1 removed on purpose, 7 written: nothing is missing.
    assert_eq!(
        omissions(std::slice::from_ref(&p), &[report(7)]),
        Vec::new()
    );
    // A word lost on top of that is still reported.
    let lost = omissions(std::slice::from_ref(&p), &[report(6)]);
    assert_eq!(lost.len(), 1);
    assert_eq!(lost[0].words, 1);
}

#[test]
fn a_page_built_by_hand_has_no_layer_and_edits_do_nothing() {
    let mut p = PreparedPage::default();
    assert_eq!(p.retext(&[WordEdit::Remove { word: 0 }]), 0);
    assert_eq!(p, PreparedPage::default());
}

#[test]
fn rebuilding_without_edits_gives_the_lines_the_page_was_prepared_with() {
    let p = two_blocks();
    assert_eq!(layer(&p).lines(), p.lines);
}

#[test]
fn a_page_with_a_geometry_line_keeps_its_baseline_after_an_edit() {
    let mut p = two_blocks();
    let baseline = p.lines[0].baseline;
    let height = p.lines[0].height;
    assert_eq!(
        p.retext(&[WordEdit::Replace {
            word: 0,
            text: "alpho".to_owned()
        }]),
        1
    );
    assert_eq!(p.lines[0].baseline, baseline);
    assert_eq!(p.lines[0].height, height);
}
