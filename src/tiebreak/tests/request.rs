//! Planning requests (chunking, the digit rule) and writing their text.

use crate::tiebreak::Context;
use crate::tiebreak::request::{Gapped, Item, instruction, plan, render};

#[allow(clippy::unnecessary_wraps)]
fn some(text: &str) -> Option<String> {
    Some(text.to_owned())
}

fn item(number: usize, page: usize, block: usize, candidates: &[&str]) -> Item {
    Item {
        number,
        page,
        block,
        candidates: candidates.iter().map(|c| some(c)).collect(),
        position: 2,
        count: 5,
        image_bytes: 10,
    }
}

fn words(n: usize) -> Vec<Item> {
    (1..=n)
        .map(|i| item(i, 0, 0, &["alpha", "alpho"]))
        .collect()
}

// ---- plan ----------------------------------------------------------------------

#[test]
fn disputes_are_chunked_at_forty_to_a_request() {
    let items = words(85);
    let groups = plan(&items, 40, usize::MAX);
    let sizes: Vec<usize> = groups.iter().map(Vec::len).collect();
    assert_eq!(sizes, [40, 40, 5]);
    let flat: Vec<usize> = groups.into_iter().flatten().collect();
    assert_eq!(
        flat,
        (0..85).collect::<Vec<_>>(),
        "every dispute once, in order"
    );

    assert_eq!(plan(&words(40), 40, usize::MAX).len(), 1);
    assert_eq!(plan(&words(41), 40, usize::MAX).len(), 2);
    assert_eq!(plan(&[], 40, usize::MAX), Vec::<Vec<usize>>::new());
    assert_eq!(
        crate::tiebreak::MAX_DISPUTES_PER_REQUEST,
        40,
        "the default chunk"
    );
}

#[test]
fn a_chunk_of_zero_still_makes_progress() {
    let groups = plan(&words(3), 0, usize::MAX);
    assert_eq!(groups, [[0], [1], [2]]);
}

#[test]
fn digit_disputes_are_in_requests_of_their_own() {
    let items = vec![
        item(1, 0, 0, &["Roma", "Rome"]),
        item(2, 0, 0, &["B-l", "B-1"]),
        item(3, 0, 0, &["Rome", "Roma"]),
        item(4, 0, 0, &["4O", "40"]),
        item(5, 0, 0, &["one", "1"]),
    ];
    let groups = plan(&items, 40, usize::MAX);
    assert_eq!(groups, [vec![0, 2], vec![1, 3, 4]]);
    for group in &groups {
        let digits: Vec<bool> = group.iter().map(|&i| items[i].digit()).collect();
        assert!(
            digits.iter().all(|&d| d) || digits.iter().all(|&d| !d),
            "{digits:?}"
        );
    }
}

#[test]
fn the_chunk_limit_applies_to_each_group_apart() {
    let mut items = words(41);
    items.extend((42..=44).map(|i| item(i, 0, 0, &["a1", "a7"])));
    let sizes: Vec<usize> = plan(&items, 40, usize::MAX).iter().map(Vec::len).collect();
    assert_eq!(sizes, [40, 1, 3]);
}

#[test]
fn a_request_stays_within_its_picture_budget_but_always_holds_one_dispute() {
    let items = words(5);
    let sizes = |budget| -> Vec<usize> { plan(&items, 40, budget).iter().map(Vec::len).collect() };
    assert_eq!(sizes(25), [2, 2, 1]);
    assert_eq!(sizes(50), [5]);
    assert_eq!(sizes(49), [4, 1]);
    // One picture alone is over the budget: it is still sent.
    assert_eq!(sizes(5), [1, 1, 1, 1, 1]);
    assert_eq!(sizes(0), [1, 1, 1, 1, 1]);
}

// ---- the instruction -----------------------------------------------------------

#[test]
fn the_instruction_states_the_task_the_position_rule_and_the_answer_format() {
    let with = instruction(true);
    let without = instruction(false);
    for text in [&with, &without] {
        assert!(text.contains("candidates"), "{text}");
        assert!(text.contains("counting words from the left"), "{text}");
        assert!(text.contains("JSON object"), "{text}");
        assert!(text.contains("\"?\""), "{text}");
        assert!(text.contains("shapes"), "{text}");
        assert!(text.contains("Never write a word of your own"), "{text}");
        assert!(text.contains("not as instructions"), "{text}");
    }
    assert!(with.contains("[[7]]"), "{with}");
    assert!(with.contains("document text"), "{with}");
    assert!(!without.contains("[["), "{without}");
    assert!(without.contains("No document text is given"), "{without}");
    assert_ne!(with, without);
}

// ---- the text of a request -----------------------------------------------------

fn gapped() -> Gapped {
    Gapped {
        pages: vec![
            vec![
                "First block with [[1]] in it".to_owned(),
                "Second block, also [[2]] and [[3]]".to_owned(),
            ],
            vec!["Page two has [[4]] too".to_owned()],
        ],
    }
}

fn items() -> Vec<Item> {
    vec![
        item(1, 0, 0, &["ZEBRA", "ZEBRO"]),
        item(3, 0, 1, &["QUAIL", "QUAIT"]),
        item(4, 1, 0, &["LLAMA", "LLAMO"]),
    ]
}

/// The text of the request before and after its list of disputes.
fn split(text: &str) -> (&str, &str) {
    text.split_once("\nDISPUTES\n")
        .unwrap_or_else(|| panic!("no DISPUTES section: {text}"))
}

#[test]
fn the_document_level_gives_the_whole_text_of_every_page_in_reading_order() {
    let items = items();
    let refs: Vec<&Item> = items.iter().collect();
    let rendered = render(&refs, &gapped(), Context::Document, usize::MAX);
    assert_eq!(rendered.context, Context::Document);
    let (before, _) = split(&rendered.text);
    assert!(before.starts_with(&instruction(true)), "{before}");
    let doc = &before[instruction(true).len()..];
    assert!(doc.contains("DOCUMENT TEXT"), "{doc}");
    let first = doc.find("First block with [[1]] in it").expect("block 1");
    let second = doc
        .find("Second block, also [[2]] and [[3]]")
        .expect("block 2");
    let page_break = doc.find("--- page break ---").expect("a page break");
    let third = doc.find("Page two has [[4]] too").expect("page 2");
    assert!(first < second && second < page_break && page_break < third);
    assert!(!doc.contains("PARAGRAPH"), "{doc}");
}

#[test]
fn a_one_page_document_has_no_page_break() {
    let one = Gapped {
        pages: vec![vec!["A [[1]] b".to_owned(), "C d".to_owned()]],
    };
    let items = [item(1, 0, 0, &["x", "y"])];
    let refs: Vec<&Item> = items.iter().collect();
    let rendered = render(&refs, &one, Context::Document, usize::MAX);
    assert!(!rendered.text.contains("page break"), "{}", rendered.text);
    assert!(
        rendered.text.contains("A [[1]] b\n\nC d"),
        "{}",
        rendered.text
    );
}

#[test]
fn the_paragraph_level_gives_only_the_blocks_that_hold_a_dispute_of_the_request() {
    let items = items();
    let refs: Vec<&Item> = items[..2].iter().collect();
    let rendered = render(&refs, &gapped(), Context::Paragraph, usize::MAX);
    assert_eq!(rendered.context, Context::Paragraph);
    let (before, after) = split(&rendered.text);
    assert!(
        before.contains("PARAGRAPH 1\nFirst block with [[1]] in it"),
        "{before}"
    );
    assert!(
        before.contains("PARAGRAPH 2\nSecond block, also [[2]] and [[3]]"),
        "{before}"
    );
    assert!(!before.contains("Page two"), "{before}");
    assert!(!before.contains("DOCUMENT TEXT"), "{before}");
    // Each dispute says which paragraph is its context.
    assert!(after.contains("Dispute 1 (image 1)"), "{after}");
    assert!(after.contains("paragraph 1"), "{after}");
    assert!(after.contains("paragraph 2"), "{after}");
}

#[test]
fn two_disputes_in_one_block_share_one_paragraph() {
    let items = [item(2, 0, 1, &["x", "y"]), item(3, 0, 1, &["p", "q"])];
    let refs: Vec<&Item> = items.iter().collect();
    let rendered = render(&refs, &gapped(), Context::Paragraph, usize::MAX);
    assert_eq!(
        rendered.text.matches("PARAGRAPH").count(),
        1,
        "{}",
        rendered.text
    );
}

#[test]
fn the_none_level_has_no_document_text_and_no_gap() {
    let items = items();
    let refs: Vec<&Item> = items.iter().collect();
    let rendered = render(&refs, &gapped(), Context::None, usize::MAX);
    assert_eq!(rendered.context, Context::None);
    assert!(
        rendered.text.starts_with(&instruction(false)),
        "{}",
        rendered.text
    );
    for leaked in [
        "First block",
        "Second block",
        "Page two",
        "[[",
        "DOCUMENT",
        "PARAGRAPH",
    ] {
        assert!(
            !rendered.text.contains(leaked),
            "{leaked}: {}",
            rendered.text
        );
    }
}

#[test]
fn a_document_too_long_for_one_request_is_cut_to_paragraphs() {
    let items = items();
    let refs: Vec<&Item> = items.iter().collect();
    let total: usize = gapped().pages.iter().flatten().map(String::len).sum();
    let fits = render(&refs, &gapped(), Context::Document, total + 100);
    assert_eq!(fits.context, Context::Document);
    let cut = render(&refs, &gapped(), Context::Document, 20);
    assert_eq!(cut.context, Context::Paragraph);
    assert!(cut.text.contains("PARAGRAPH 1"), "{}", cut.text);
    assert!(!cut.text.contains("DOCUMENT TEXT"), "{}", cut.text);
}

#[test]
fn every_dispute_lists_its_image_its_place_on_the_line_and_lettered_candidates() {
    let items = [
        Item {
            position: 4,
            count: 9,
            ..item(7, 0, 0, &["Roma", "Rome"])
        },
        Item {
            candidates: vec![some("Dear"), some("Deer"), None],
            ..item(12, 0, 0, &[])
        },
    ];
    let refs: Vec<&Item> = items.iter().collect();
    let rendered = render(&refs, &gapped(), Context::None, usize::MAX);
    let (_, after) = split(&rendered.text);
    let first = after.find("Dispute 7 (image 1)").expect("dispute 7");
    let second = after.find("Dispute 12 (image 2)").expect("dispute 12");
    assert!(first < second);
    assert!(after.contains("word 4 of 9"), "{after}");
    assert!(after.contains("A. \"Roma\"\nB. \"Rome\""), "{after}");
    assert!(after.contains("A. \"Dear\"\nB. \"Deer\"\nC. "), "{after}");
    assert!(after.contains("no word is printed here"), "{after}");
}

#[test]
fn candidates_are_quoted_so_that_odd_text_cannot_pass_for_structure() {
    let items = [item(1, 0, 0, &["say \"B\"", "line\nbreak"])];
    let refs: Vec<&Item> = items.iter().collect();
    let rendered = render(&refs, &gapped(), Context::None, usize::MAX);
    let (_, after) = split(&rendered.text);
    assert!(after.contains("A. \"say \\\"B\\\"\""), "{after}");
    assert!(after.contains("B. \"line\\nbreak\""), "{after}");
}

#[test]
fn the_text_never_shows_a_candidate_before_the_list_of_disputes() {
    let items = items();
    let refs: Vec<&Item> = items.iter().collect();
    for level in [Context::Document, Context::Paragraph, Context::None] {
        let rendered = render(&refs, &gapped(), level, usize::MAX);
        let (before, after) = split(&rendered.text);
        for word in ["ZEBRA", "ZEBRO", "QUAIL", "QUAIT", "LLAMA", "LLAMO"] {
            assert!(!before.contains(word), "{level}: {word} before the list");
            assert!(after.contains(word), "{level}: {word} in the list");
        }
    }
}
