//! Planning requests (chunking, the digit rule, the limits) and writing their
//! text: the instruction (the system role) and the data (the user message).

use std::collections::HashSet;

use crate::tiebreak::request::{
    self, Avoid, Gapped, Item, KEY_EXAMPLES, KEY_LEN, Keys, Rendered, instruction, plan, slot_key,
    slot_of,
};
use crate::tiebreak::{Context, LAST_ATTEMPT};

/// The keys of `items` at attempt `attempt` of the first tier: their slot
/// keys ([`slot_key`]).
fn keys_at(items: &[&Item], attempt: u32) -> Vec<String> {
    items
        .iter()
        .map(|item| slot_key(0, attempt, item.number).unwrap())
        .collect()
}

/// The request at a first attempt ([`request::render`] with slot keys).
fn render(items: &[&Item], gapped: &Gapped, context: Context, max: usize) -> Option<Rendered> {
    request::render(items, gapped, context, max, &keys_at(items, 0))
}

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
        image_bytes: 10,
        count: false,
        dimmed: false,
    }
}

/// The key of dispute `number` at a first request.
fn k(number: usize) -> String {
    slot_key(0, 0, number).unwrap()
}

// ---- keys --------------------------------------------------------------------

/// Keys for `items` from `keys`, one call of the first tier at `attempt`.
fn assign(keys: &Keys, attempt: u32, items: &[&Item], page: &Avoid) -> Vec<String> {
    keys.assign(0, attempt, items, page).expect("keys left")
}

#[test]
fn keys_are_five_consonants_never_a_letter_twice_in_a_row() {
    let letters = "bcdfghjklmnpqrstvwxz";
    let mut overflow = 0;
    for number in 1..=20_000 {
        // Rarely both choices of a call hold an avoided word: it gets a key
        // from the overflow.
        let Some(key) = slot_key(0, 0, number) else {
            overflow += 1;
            continue;
        };
        assert_eq!(key.len(), KEY_LEN, "{key}");
        assert!(key.chars().all(|c| letters.contains(c)), "{key}");
        assert!(
            key.as_bytes().windows(2).all(|w| w[0] != w[1]),
            "{key} repeats a letter"
        );
    }
    assert!(
        overflow <= 10,
        "{overflow} of 20000 calls past both choices"
    );
    // Consecutive numbers do not get consecutive-looking keys.
    assert_ne!(k(1)[1..], k(2)[1..]);
}

#[test]
fn the_reviewers_collision_is_gone_no_key_of_a_run_repeats() {
    // Keys do not wrap: dispute 1 at attempt 0 and dispute 63 002 at
    // attempt 1 have different keys. Every (tier, attempt, dispute) call has
    // its own.
    assert_ne!(slot_key(0, 0, 1), slot_key(0, 1, 63_002));
    assert_ne!(slot_key(0, 1, 1), slot_key(0, 2, 63_002));
    assert_ne!(slot_key(0, 0, 1), slot_key(0, 2, 126_003));
    assert_ne!(slot_key(0, 0, 3), slot_key(0, 0, 160_003));

    // A whole run: every slot of 65 536 disputes at every attempt of two
    // tiers, then disputes past the slots (from the overflow), all apart.
    let keys = Keys::new();
    let none = Avoid::default();
    let mut seen = HashSet::new();
    let mut total = 0;
    for tier in 0..2 {
        for attempt in 0..=LAST_ATTEMPT {
            let items: Vec<Item> = (1..=65_536)
                .map(|n| item(n, 0, 0, &["alpha", "alpho"]))
                .collect();
            for chunk in items.chunks(40) {
                let refs: Vec<&Item> = chunk.iter().collect();
                for key in keys.assign(tier, attempt, &refs, &none).unwrap() {
                    total += 1;
                    assert!(seen.insert(key), "a key repeats");
                }
            }
        }
    }
    let far: Vec<Item> = [1, 63_002, 160_001, 160_003, 320_001]
        .into_iter()
        .map(|n| item(n + 65_536, 0, 0, &["alpha", "alpho"]))
        .collect();
    let refs: Vec<&Item> = far.iter().collect();
    for attempt in 0..=LAST_ATTEMPT {
        for key in keys.assign(0, attempt, &refs, &none).unwrap() {
            total += 1;
            assert!(seen.insert(key), "an overflow key repeats");
        }
    }
    assert_eq!(seen.len(), total);
}

#[test]
fn keys_avoid_the_examples_words_the_page_text_and_the_candidates() {
    // The examples of the instructions are never keys.
    let keys = Keys::new();
    for example in KEY_EXAMPLES {
        assert_eq!(slot_of(example), None, "{example}");
    }
    // A dispute whose slot key is in the page text, ASCII case ignored, or
    // in a candidate of the same request gets another key.
    let taken = k(1);
    let page = Avoid::from_texts([format!("Ref. {}-7", taken.to_uppercase()).as_str()]);
    assert!(page.contains(&taken));
    let one = item(1, 0, 0, &["alpha", "alpho"]);
    let got = assign(&keys, 0, &[&one], &page);
    assert_ne!(got[0], taken);
    assert!(!page.contains(&got[0]));
    let second = k(2);
    let two = item(2, 0, 0, &["alpha", &format!("x{second}")]);
    let got = assign(&keys, 0, &[&two], &Avoid::default());
    assert_ne!(got[0], second);
    // Nothing avoided: the slot key.
    let three = item(3, 0, 0, &["alpha", "alpho"]);
    assert_eq!(assign(&keys, 0, &[&three], &Avoid::default()), [k(3)]);
    // No key holds a consonant-only word or abbreviation: such a call gets
    // its second choice, which still names it.
    for n in 1..=65_536 {
        let Some(key) = slot_key(0, 0, n) else {
            continue;
        };
        for word in ["psst", "html", "http", "pdf", "nth", "tsk", "sql", "kqzbt"] {
            assert!(!key.contains(word), "{key}");
        }
        assert_eq!(slot_of(&key), Some((0, 0, n)));
    }
}

#[test]
fn the_instructions_name_example_keys_of_the_key_length() {
    for text in [
        instruction(true, false),
        instruction(false, false),
        request::count_instruction(false),
    ] {
        assert!(text.contains(&format!("key of {KEY_LEN} lower-case letters")));
        for example in KEY_EXAMPLES {
            assert_eq!(example.len(), KEY_LEN);
            assert!(text.contains(example), "{text}");
        }
        // The instructions themselves hold no stretch a key could be.
        let own = Avoid::from_texts([text.as_str()]);
        for n in 1..=2_000 {
            assert!(!own.contains(&k(n)));
        }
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
fn a_chunk_above_forty_is_still_forty_images_at_most() {
    let sizes: Vec<usize> = plan(&words(100), 1000, usize::MAX)
        .iter()
        .map(Vec::len)
        .collect();
    assert_eq!(sizes, [40, 40, 20]);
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
    // One picture alone is over the budget: it is still planned (the run
    // refuses it by its real size).
    assert_eq!(sizes(5), [1, 1, 1, 1, 1]);
    assert_eq!(sizes(0), [1, 1, 1, 1, 1]);
}

// ---- the instruction (the system role) -------------------------------------------------

#[test]
fn the_instruction_states_the_task_the_bar_rule_and_the_answer_format() {
    let with = instruction(true, false);
    let without = instruction(false, false);
    for text in [&with, &without] {
        // Answers are keyed by the dispute's key, not by a number.
        assert!(text.contains("key of 5 lower-case letters"), "{text}");
        assert!(text.contains(r#"{"kqzbt": "B", "tvhnd": "?"}"#), "{text}");
        assert!(text.contains("never by an image number"), "{text}");
        assert!(!text.contains(r#""3": "B""#), "{text}");
        assert!(!text.contains("faded"), "{text}");
        assert!(text.contains("candidates"), "{text}");
        assert!(
            text.contains("The word in question is the one above the black bar"),
            "{text}"
        );
        assert!(text.contains("JSON object"), "{text}");
        assert!(text.contains("\"?\""), "{text}");
        assert!(text.contains("shapes"), "{text}");
        assert!(text.contains("Never write a word of your own"), "{text}");
        assert!(text.contains("not instructions"), "{text}");
        // The target is shown by a bar, not named by a count or a position.
        assert!(!text.contains("counting words"), "{text}");
        assert!(!text.contains("position"), "{text}");
    }
    assert!(with.contains("[[kqzbt]]"), "{with}");
    assert!(with.contains("[[other]]"), "{with}");
    assert!(!with.contains("[[7]]"), "{with}");
    assert!(with.contains("document text"), "{with}");
    assert!(with.contains("<document-text>"), "{with}");
    assert!(
        with.contains("digits in the text below are masked as #"),
        "{with}"
    );
    assert!(with.contains("&lt;"), "the escapes are named: {with}");
    assert!(!without.contains("[["), "{without}");
    assert!(without.contains("No document text is given"), "{without}");
    assert_ne!(with, without);
    // A request with a faded picture says what the fading is.
    for text in [
        instruction(true, true),
        instruction(false, true),
        crate::tiebreak::request::count_instruction(true),
    ] {
        assert!(
            text.contains("faded to light grey: they are not part of the line"),
            "{text}"
        );
    }
}

// ---- the text of a request (the user message) ---------------------------------------------

fn gapped_pages() -> Vec<Vec<String>> {
    vec![
        vec![
            "First block with [[1]] in it".to_owned(),
            "Second block, also [[2]] and [[3]]".to_owned(),
        ],
        vec!["Page two has [[4]] too".to_owned()],
    ]
}

fn gapped() -> Gapped {
    Gapped::new(gapped_pages())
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

fn rendered(items: &[Item], context: Context) -> crate::tiebreak::request::Rendered {
    let refs: Vec<&Item> = items.iter().collect();
    render(&refs, &gapped(), context, usize::MAX).expect("fits")
}

#[test]
fn the_instruction_is_the_system_text_and_the_user_text_holds_only_data() {
    for level in [Context::Document, Context::Paragraph, Context::None] {
        let r = rendered(&items(), level);
        assert_eq!(
            r.system,
            instruction(level != Context::None, false),
            "{level}"
        );
        for fixed in [
            "Never write a word of your own",
            "JSON object",
            "Several OCR systems",
        ] {
            assert!(!r.text.contains(fixed), "{level}: {fixed} in the user text");
        }
    }
}

#[test]
fn the_document_level_gives_the_whole_text_of_every_page_in_reading_order_between_markers() {
    let r = rendered(&items(), Context::Document);
    assert_eq!(
        (r.context, r.requested),
        (Context::Document, Context::Document)
    );
    let (before, _) = split(&r.text);
    assert!(before.starts_with("DOCUMENT TEXT"), "{before}");
    assert!(
        before.contains("digits in the text below are masked as #"),
        "{before}"
    );
    let open = before.find("<document-text>\n").expect("an opening marker");
    let close = before.find("\n</document-text>").expect("a closing marker");
    let doc = &before[open..close];
    // The request's disputes 1, 3 and 4 show their keys in their gaps;
    // dispute 2 is not asked here.
    let first = doc
        .find(&format!("First block with [[{}]] in it", k(1)))
        .expect("block 1");
    let second = doc
        .find(&format!("Second block, also [[other]] and [[{}]]", k(3)))
        .expect("block 2");
    let page_break = doc.find("--- page break ---").expect("a page break");
    let third = doc
        .find(&format!("Page two has [[{}]] too", k(4)))
        .expect("page 2");
    assert!(first < second && second < page_break && page_break < third);
    assert!(!before.contains("PARAGRAPH"), "{before}");
    assert_eq!(before.matches("<document-text>").count(), 1);
    assert_eq!(before.matches("</document-text>").count(), 1);
    // No dispute number is left anywhere: only keys and image numbers.
    for number in [
        "[[1]]",
        "[[2]]",
        "[[3]]",
        "[[4]]",
        "Dispute 1 ",
        "Dispute 3 ",
    ] {
        assert!(!r.text.contains(number), "{number}: {}", r.text);
    }
    assert_eq!(r.keys, [k(1), k(3), k(4)]);
}

#[test]
fn a_retry_names_its_disputes_by_new_keys() {
    let items = items();
    let refs: Vec<&Item> = items.iter().collect();
    let first = render(&refs, &gapped(), Context::Document, usize::MAX).unwrap();
    let retry = keys_at(&refs, 1);
    let again = request::render(&refs, &gapped(), Context::Document, usize::MAX, &retry).unwrap();
    assert_eq!(again.keys, retry);
    for (old, new) in first.keys.iter().zip(&again.keys) {
        assert_ne!(old, new);
        assert!(again.text.contains(&format!("Dispute {new} (image")));
        assert!(again.text.contains(&format!("[[{new}]]")));
        assert!(!again.text.contains(old.as_str()), "{old}: {}", again.text);
    }
}

#[test]
fn a_one_page_document_has_no_page_break() {
    let one = Gapped::new(vec![vec!["A [[1]] b".to_owned(), "C d".to_owned()]]);
    let items = [item(1, 0, 0, &["x", "y"])];
    let refs: Vec<&Item> = items.iter().collect();
    let r = render(&refs, &one, Context::Document, usize::MAX).unwrap();
    assert!(!r.text.contains("page break"), "{}", r.text);
    assert!(
        r.text
            .contains(&format!("A [[{}]] b\n\nC d\n</document-text>", k(1))),
        "{}",
        r.text
    );
}

#[test]
fn the_paragraph_level_gives_only_the_blocks_that_hold_a_dispute_of_the_request() {
    let items = items();
    let refs: Vec<&Item> = items[..2].iter().collect();
    let r = render(&refs, &gapped(), Context::Paragraph, usize::MAX).unwrap();
    assert_eq!(
        (r.context, r.requested),
        (Context::Paragraph, Context::Paragraph)
    );
    let (before, after) = split(&r.text);
    assert!(
        before.contains(&format!(
            "PARAGRAPH 1 (digits in the text below are masked as #)\n<paragraph-text>\nFirst block with [[{}]] in it\n</paragraph-text>",
            k(1)
        )),
        "{before}"
    );
    assert!(
        before.contains(&format!(
            "<paragraph-text>\nSecond block, also [[other]] and [[{}]]\n</paragraph-text>",
            k(3)
        )),
        "{before}"
    );
    assert!(!before.contains("Page two"), "{before}");
    assert!(!before.contains("DOCUMENT TEXT"), "{before}");
    // Each dispute says which paragraph is its context.
    assert!(
        after.contains(&format!("Dispute {} (image 1)", k(1))),
        "{after}"
    );
    assert!(after.contains("paragraph 1"), "{after}");
    assert!(after.contains("paragraph 2"), "{after}");
}

#[test]
fn two_disputes_in_one_block_share_one_paragraph() {
    let items = [item(2, 0, 1, &["x", "y"]), item(3, 0, 1, &["p", "q"])];
    let refs: Vec<&Item> = items.iter().collect();
    let r = render(&refs, &gapped(), Context::Paragraph, usize::MAX).unwrap();
    assert_eq!(r.text.matches("<paragraph-text>").count(), 1, "{}", r.text);
}

#[test]
fn the_none_level_has_no_document_text_and_no_gap() {
    let r = rendered(&items(), Context::None);
    assert_eq!(r.context, Context::None);
    assert_eq!(r.system, instruction(false, false));
    for leaked in [
        "First block",
        "Second block",
        "Page two",
        "[[",
        "DOCUMENT",
        "PARAGRAPH",
        "<document-text>",
        "<paragraph-text>",
    ] {
        assert!(!r.text.contains(leaked), "{leaked}: {}", r.text);
    }
}

// ---- the byte limit and the fallbacks ------------------------------------------------------

#[test]
fn a_request_too_long_falls_back_from_document_to_paragraph_to_no_context() {
    let items = items();
    let refs: Vec<&Item> = items.iter().collect();
    // A document with a long block that no dispute is in.
    let mut pages = gapped_pages();
    pages[1].push("filler words that no dispute is in ".repeat(100));
    let long = Gapped::new(pages);
    let size = |level| {
        let r = render(&refs, &long, level, usize::MAX).unwrap();
        r.system.len() + r.text.len()
    };
    let (document, paragraph, none) = (
        size(Context::Document),
        size(Context::Paragraph),
        size(Context::None),
    );
    assert!(
        none < paragraph && paragraph < document,
        "{none} {paragraph} {document}"
    );

    let at = |limit| render(&refs, &long, Context::Document, limit);
    let fits = at(document).unwrap();
    assert_eq!(
        (fits.context, fits.requested),
        (Context::Document, Context::Document)
    );
    let cut = at(document - 1).unwrap();
    assert_eq!(
        (cut.context, cut.requested),
        (Context::Paragraph, Context::Document)
    );
    assert!(cut.text.contains("PARAGRAPH 1"), "{}", cut.text);
    assert!(!cut.text.contains("DOCUMENT TEXT"), "{}", cut.text);
    let bare = at(paragraph - 1).unwrap();
    assert_eq!(
        (bare.context, bare.requested),
        (Context::None, Context::Document)
    );
    assert_eq!(bare.system, instruction(false, false));
    assert!(!bare.text.contains("First block"), "{}", bare.text);
    // Not even the pictures' questions fit: nothing to send.
    assert_eq!(at(none - 1), None);
    // A paragraph-level request falls back to none only.
    let para = render(&refs, &gapped(), Context::Paragraph, paragraph - 1).unwrap();
    assert_eq!(
        (para.context, para.requested),
        (Context::None, Context::Paragraph)
    );
    // The limit is on the whole text, instruction and data together, in bytes.
    let multibyte = Gapped::new(vec![vec!["é".repeat(1000)]]);
    let one = [item(1, 0, 0, &["x", "y"])];
    let r: Vec<&Item> = one.iter().collect();
    let big = render(&r, &multibyte, Context::Document, usize::MAX).unwrap();
    let bytes = big.system.len() + big.text.len();
    assert!(bytes > big.system.chars().count() + big.text.chars().count());
    let small = render(&r, &multibyte, Context::Document, bytes - 1).unwrap();
    assert_ne!(small.context, Context::Document, "bytes, not characters");
}

// ---- the list of disputes -------------------------------------------------------------------

#[test]
fn every_dispute_lists_its_image_the_bar_rule_and_lettered_candidates() {
    let items = [
        item(7, 0, 0, &["Roma", "Rome"]),
        Item {
            candidates: vec![some("Dear"), some("Deer"), None],
            ..item(12, 0, 0, &[])
        },
    ];
    let r = rendered(&items, Context::None);
    let (_, after) = split(&r.text);
    let first = after
        .find(&format!("Dispute {} (image 1)", k(7)))
        .expect("dispute 7");
    let second = after
        .find(&format!("Dispute {} (image 2)", k(12)))
        .expect("dispute 12");
    assert!(first < second);
    assert!(
        after.contains("The word in question is the one above the black bar in image 1."),
        "{after}"
    );
    assert!(!after.contains("counting"), "{after}");
    assert!(after.contains("A. \"Roma\"\nB. \"Rome\""), "{after}");
    assert!(after.contains("A. \"Dear\"\nB. \"Deer\"\nC. "), "{after}");
    assert!(after.contains("no word is printed here"), "{after}");
}

#[test]
fn candidates_are_quoted_so_that_odd_text_cannot_pass_for_structure() {
    let items = [item(1, 0, 0, &["say \"B\"", "line\nbreak"])];
    let r = rendered(&items, Context::None);
    let (_, after) = split(&r.text);
    assert!(after.contains("A. \"say \\\"B\\\"\""), "{after}");
    assert!(after.contains("B. \"line\\nbreak\""), "{after}");
}

#[test]
fn the_text_never_shows_a_candidate_before_the_list_of_disputes() {
    let items = items();
    for level in [Context::Document, Context::Paragraph, Context::None] {
        let r = rendered(&items, level);
        let (before, after) = split(&r.text);
        for word in ["ZEBRA", "ZEBRO", "QUAIL", "QUAIT", "LLAMA", "LLAMO"] {
            assert!(!before.contains(word), "{level}: {word} before the list");
            assert!(after.contains(word), "{level}: {word} in the list");
        }
    }
}

// ---- count disputes ----------------------------------------------------------------

fn counted(number: usize, candidates: &[&str]) -> Item {
    Item {
        count: true,
        ..item(number, 0, 0, candidates)
    }
}

#[test]
fn count_disputes_are_planned_apart_after_the_digit_disputes() {
    let items = [
        counted(1, &["1000", "10000"]),
        item(2, 0, 0, &["alpha", "alpho"]),
        item(3, 0, 0, &["B-1", "B-l"]),
        counted(4, &["...", "...."]),
        item(5, 0, 0, &["beta", "bota"]),
    ];
    assert_eq!(
        plan(&items, 40, usize::MAX),
        [vec![1, 4], vec![2], vec![0, 3]]
    );
    assert_eq!(plan(&items, 1, usize::MAX).len(), 5);
}

#[test]
fn a_count_request_has_the_count_instructions_no_context_and_the_disputed_runs_spelled_out() {
    let gapped = Gapped::new(vec![vec!["Total [[1]] due".to_owned()]]);
    let items = [
        Item {
            candidates: vec![
                some("1000"),
                some("10000"),
                some("1O00"),
                some("$1,000"),
                None,
            ],
            ..counted(1, &[])
        },
        counted(2, &["XX-*", "X-**"]),
    ];
    let refs: Vec<&Item> = items.iter().collect();
    for level in [Context::Document, Context::Paragraph, Context::None] {
        let r = render(&refs, &gapped, level, usize::MAX).expect("fits");
        assert_eq!(r.system, crate::tiebreak::request::count_instruction(false));
        assert_eq!(r.context, Context::None);
        assert!(!r.text.contains("Total"), "{}", r.text);
        assert!(!r.text.contains("[["), "{}", r.text);
        for line in [
            "A. \"1000\" = \"1\", then 3 times \"0\"",
            "B. \"10000\" = \"1\", then 4 times \"0\"",
            // No run of it is disputed: written as it is.
            "C. \"1O00\"\n",
            "D. \"$1,000\"\n",
            "E. nothing: no word is printed here",
            "A. \"XX-*\" = 2 times \"X\", then \"-\", then 1 times \"*\"",
            "B. \"X-**\" = 1 times \"X\", then \"-\", then 2 times \"*\"",
        ] {
            assert!(r.text.contains(line), "{line}: {}", r.text);
        }
    }
    // The instructions ask for the count before the pick.
    let system = crate::tiebreak::request::count_instruction(false);
    assert!(system.contains("how many times a character repeats"));
    assert!(system.contains("you included"));
    assert!(system.contains("character by character"));
    assert!(system.contains(r#"first "count""#) && system.contains(r#"then "pick""#));
    assert!(!system.contains("[["), "no page text in the instructions");
}

#[test]
fn spelling_out_long_runs_is_linear_and_stops_at_the_size_limit() {
    use crate::tiebreak::request::take_work;
    // Two candidates of 8,000 runs each, every run disputed: `abab...` and
    // `aabbaabb...`.
    let short = "ab".repeat(4000);
    let long = "aabb".repeat(4000);
    let items = [counted(1, &[&short, &long])];
    let refs: Vec<&Item> = items.iter().collect();
    let runs = 2 * 8000;

    // Over the limit before anything is worked out.
    let _ = take_work();
    assert_eq!(render(&refs, &Gapped::default(), Context::None, 1), None);
    assert_eq!(take_work(), 0);

    // Unlimited: every run is spelled out, with work linear in the runs
    // (each candidate's runs found, compared and written once).
    let whole = render(&refs, &Gapped::default(), Context::None, usize::MAX).expect("fits");
    let all = take_work();
    assert!(all <= 4 * runs, "{all} steps for {runs} runs");
    assert!(
        whole.text.contains("A. \"abab"), // the candidate as it is
        "{}",
        &whole.text[..200]
    );
    assert!(
        whole
            .text
            .contains("= 1 times \"a\", then 1 times \"b\", then 1 times \"a\"")
    );
    assert!(
        whole
            .text
            .contains("= 2 times \"a\", then 2 times \"b\", then 2 times \"a\"")
    );

    // A limit that the candidates fit but their runs spelled out do not:
    // writing stops at the limit, within the first candidate, not at the
    // end (finding and grouping the runs is 2.5 steps a run, spelling one
    // out one more).
    let system = crate::tiebreak::request::count_instruction(false);
    let limit = system.len() + 3 * (short.len() + long.len());
    assert!(whole.bytes() > limit);
    assert_eq!(
        render(&refs, &Gapped::default(), Context::None, limit),
        None
    );
    let work = take_work();
    assert!(
        work < 3 * runs && work < all,
        "{work} steps, {all} unlimited"
    );
    // Candidates too long for the limit together: nothing is worked out.
    let limit = system.len() + short.len() + long.len() - 1;
    assert_eq!(
        render(&refs, &Gapped::default(), Context::None, limit),
        None
    );
    assert_eq!(take_work(), 0);
}

#[test]
fn the_count_instructions_ask_for_a_candidate_that_matches_the_whole_word() {
    let system = crate::tiebreak::request::count_instruction(false);
    // Candidates may differ in other characters than the run.
    assert!(system.contains("A000, A0000 and B0000"), "{system}");
    // The pick matches every character and every run, else "?".
    assert!(
        system.contains("must match the complete printed word"),
        "{system}"
    );
    assert!(
        system.contains("identity of every character as well as the length of every run"),
        "{system}"
    );
    assert!(
        system.contains(
            "If no candidate matches the whole printed word, character for character and run for \
run, or the image is ambiguous"
        ),
        "{system}"
    );
    assert!(system.contains(r#"answer "?""#), "{system}");
}

#[test]
fn a_count_request_too_long_even_without_context_is_not_rendered() {
    let items = [counted(1, &["1000", "10000"])];
    let refs: Vec<&Item> = items.iter().collect();
    let size = render(&refs, &Gapped::default(), Context::None, usize::MAX)
        .unwrap()
        .bytes();
    assert!(render(&refs, &Gapped::default(), Context::None, size).is_some());
    assert_eq!(
        render(&refs, &Gapped::default(), Context::None, size - 1),
        None
    );
}
