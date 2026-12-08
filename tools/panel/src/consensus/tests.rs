use super::*;

fn rd(text: &str) -> Reading {
    Reading::parse(text).unwrap()
}

fn run_with(texts: [Option<&str>; N], opts: &Options) -> PageConsensus {
    let readings: [Option<Reading>; N] = std::array::from_fn(|r| texts[r].map(rd));
    let refs: [Option<&Reading>; N] = std::array::from_fn(|r| readings[r].as_ref());
    page(&refs, opts, &mut Aligner::new())
}

fn run(texts: [Option<&str>; N]) -> PageConsensus {
    run_with(texts, &Options::default())
}

fn classes(p: &PageConsensus) -> Vec<(&str, Class)> {
    p.tokens.iter().map(|t| (t.best_text().unwrap_or("-"), t.class)).collect()
}

/// The classes of the tokens standing for `text`.
fn class_of(p: &PageConsensus, text: &str) -> Vec<Class> {
    p.tokens.iter().filter(|t| t.best_text() == Some(text)).map(|t| t.class).collect()
}

fn no_truth(p: &PageConsensus, text: &str) -> bool {
    let c = class_of(p, text);
    !c.is_empty() && c.iter().all(|c| !c.is_truth())
}

#[test]
fn kinds() {
    assert_eq!(Kind::of("$1,204.00"), Kind::Digits);
    assert_eq!(Kind::of("B-1"), Kind::Word);
    assert_eq!(Kind::of("--"), Kind::Punct);
    // Full-width digits are digits.
    assert_eq!(Kind::of("\u{ff11}\u{ff12}\u{ff13}"), Kind::Digits);
}

#[test]
fn unanimous_page_is_settled_and_text_keeps_lines() {
    let t = "Invoice 42\nTotal $10.00";
    let p = run([Some(t); N]);
    assert!(p.tokens.iter().all(|t| t.class == Class::Settled));
    assert_eq!(p.text(), "Invoice 42\nTotal $10.00\n");
}

#[test]
fn one_family_dissenting_is_probable_two_is_disputed() {
    // Vision says 1O0 where the rest say 100: one family against.
    let mut x = [Some("Pay 100 now"); N];
    x[0] = Some("Pay 1O0 now");
    let p = run(x);
    assert_eq!(classes(&p), [("Pay", Class::Settled), ("100", Class::Probable), ("now", Class::Settled)]);
    // Vision and Paddle both say 1O0: two families against.
    x[1] = Some("Pay 1O0 now");
    let p = run(x);
    assert_eq!(p.tokens[1].class, Class::Disputed);
    assert_eq!(p.tokens[1].winner, Val::Text("100".into()));
    // Vision and Paddle both lack it: Paddle reads only Vision's blocks,
    // so that is one family against.
    x[0] = Some("Pay now");
    x[1] = Some("Pay now");
    let p = run(x);
    assert_eq!(classes(&p), [("Pay", Class::Settled), ("100", Class::Probable), ("now", Class::Settled)]);
    // Vision and Ovis lack it: two families.
    x[1] = Some("Pay 100 now");
    x[2] = Some("Pay now");
    assert_eq!(run(x).tokens[1].class, Class::Disputed);
}

#[test]
fn a_family_alone_cannot_settle() {
    // Only the three Claude readers have a reading.
    let x = [None, None, None, Some("a b"), Some("a b"), Some("a b"), None, None, None];
    let p = run(x);
    assert!(p.tokens.iter().all(|t| t.class == Class::Disputed));
}

#[test]
fn count_differences_are_their_own_class() {
    let mut x = [Some("Ref ***-**-5336 ok"); N];
    x[4] = Some("Ref ***-***-5336 ok");
    let p = run(x);
    assert_eq!(p.tokens[1].class, Class::Count);
    assert_eq!(p.tokens[0].class, Class::Settled);
}

#[test]
fn filler_runs_are_recognised_and_masks_are_not() {
    for t in [
        "___",
        "______",
        "---",
        "...",
        "-_-",
        "\u{2026}",
        "\u{2500}\u{2500}\u{2500}",
        "._.",
        "\u{2014}\u{2014}\u{2014}",
        "_ _ _",
        ". . . .",
        "===",
        "~~~",
    ] {
        assert!(is_filler(t), "{t:?}");
    }
    for t in ["__", "--", "..", ". .", "\u{2026}x", "***-**-1234", "***", "###", "XXX", "123", "1___", "", "-1-", "A..."] {
        assert!(!is_filler(t), "{t:?}");
    }
    // Bullets mask digits: never filler.
    for t in [
        "\u{2022}\u{2022}\u{2022}",
        "\u{2219}\u{2219}\u{2219}",
        "\u{25cf}\u{25cf}\u{25cf}",
        "\u{2022}\u{2022}\u{2022}\u{2022}1234",
    ] {
        assert!(!is_filler(t), "{t:?}");
    }
}

#[test]
fn equal_modulo_fill_ignores_run_lengths_and_fill_beside_a_run() {
    assert!(equal_modulo_fill("Contents.....1", "Contents..........1"));
    assert!(equal_modulo_fill("Contents.....1", "Contents_-_-_1"));
    assert!(equal_modulo_fill("wait...", "wait"));
    assert!(equal_modulo_fill("wait\u{2026}", "wait..."));
    assert!(equal_modulo_fill("Contents..", "Contents....."));
    assert!(equal_modulo_fill("......", "___"));
    assert!(equal_modulo_fill("Contents..1", "Contents.........1"));
    assert!(equal_modulo_fill("a...b", "ab"));
    assert!(equal_modulo_fill("Name:______", "Name: ____"));
    assert!(!equal_modulo_fill("Contents..1", "Contents.1"));
    assert!(!equal_modulo_fill("a...b", "a...c"));
    assert!(!equal_modulo_fill("Contents.....1", "Contents.....7"));
    assert!(!equal_modulo_fill("Contents.....10", "Contents.....100"));
    assert!(!equal_modulo_fill("end.", "end"));
    assert!(!equal_modulo_fill(".", ".."));
    assert!(!equal_modulo_fill("***-**-0418", "***-***-0418"));
    // Bullets are no fill: a count.
    assert!(!equal_modulo_fill("\u{2022}\u{2022}\u{2022}\u{2022}1234", "\u{2022}\u{2022}\u{2022}1234"));
    assert!(counts_differ("\u{2022}\u{2022}\u{2022}\u{2022}1234", "\u{2022}\u{2022}\u{2022}1234"));
    assert!(counts_differ("1000", "10000"));
    assert!(counts_differ("..", "."));
    assert!(!counts_differ("......", "..."));
    assert!(!counts_differ("Index.....1", "Index..........1"));
}

#[test]
fn bullets_are_a_counted_mask_not_filler() {
    let mut x = [Some("Card \u{2022}\u{2022}\u{2022}\u{2022}1234"); N];
    x[4] = Some("Card \u{2022}\u{2022}\u{2022}1234");
    x[7] = Some("Card \u{2022}\u{2022}\u{2022}1234");
    let p = run(x);
    assert_eq!(class_of(&p, "\u{2022}\u{2022}\u{2022}\u{2022}1234"), [Class::Count], "{:?}", classes(&p));
    assert!(p.tokens.iter().all(|t| t.class != Class::Filler), "{:?}", classes(&p));
}

/// No token of `p` is a count difference, and the tokens standing for each
/// of `words` are settled.
fn words_settled_no_count(p: &PageConsensus, words: &[&str]) {
    assert!(p.tokens.iter().all(|t| t.class != Class::Count), "{:?}", classes(p));
    for w in words {
        assert_eq!(class_of(p, w), [Class::Settled], "{w}: {:?}", classes(p));
    }
}

#[test]
fn glued_leaders_of_different_lengths_are_filler_beside_settled_words() {
    let mut x = [Some("Preface.........3\nEarly winters.............11"); N];
    x[0] = Some("Preface..............3\nEarly winters.....11");
    x[3] = Some("Preface.....3\nEarly winters..........................11");
    x[6] = Some("Preface\u{2026}\u{2026}3\nEarly winters\u{00b7}\u{00b7}\u{00b7}\u{00b7}11");
    let p = run(x);
    words_settled_no_count(&p, &["Preface", "3", "Early", "winters", "11"]);
    let fillers: Vec<&Token> = p.tokens.iter().filter(|t| t.class == Class::Filler).collect();
    assert_eq!(fillers.len(), 2, "{:?}", classes(&p));
    assert!(fillers.iter().all(|t| t.why == 0 && !t.class.needs_ruling() && !t.class.is_truth()));
    // The text keeps the winning leader in its own place.
    assert_eq!(p.text(), "Preface ......... 3\nEarly winters ............. 11\n");
}

#[test]
fn spaced_leaders_are_one_filler_token() {
    let mut x = [Some("Glossary . . . . . . 9"); N];
    x[1] = Some("Glossary..........9");
    x[4] = Some("Glossary ....... 9");
    x[7] = Some("Glossary. . . 9");
    let p = run(x);
    words_settled_no_count(&p, &["Glossary", "9"]);
    assert_eq!(p.tokens.iter().filter(|t| t.class == Class::Filler).count(), 1, "{:?}", classes(&p));
}

#[test]
fn underscores_glued_to_a_label_and_a_ruled_line_are_filler() {
    let mut x = [Some("Name:______ Date:________\n----------------\nSigned"); N];
    x[0] = Some("Name:___________ Date:____\n========\nSigned");
    x[5] = Some("Name: ____ Date: __________\n\u{2500}\u{2500}\u{2500}\u{2500}\nSigned");
    x[8] = Some("Name:_-_-_-_ Date:...\n-.-.-.-.\nSigned");
    let p = run(x);
    words_settled_no_count(&p, &["Name:", "Date:", "Signed"]);
    assert_eq!(p.tokens.iter().filter(|t| t.class == Class::Filler).count(), 3, "{:?}", classes(&p));
}

#[test]
fn a_fill_run_against_nothing_is_filler_and_never_reviewed() {
    // Four readers leave the leader out altogether.
    let mut x = [Some("Notes ........ 12"); N];
    for r in [0, 2, 4, 7] {
        x[r] = Some("Notes 12");
    }
    let p = run(x);
    words_settled_no_count(&p, &["Notes", "12"]);
    let filler: Vec<&Token> = p.tokens.iter().filter(|t| t.best_text().is_some_and(is_filler)).collect();
    assert_eq!(filler.len(), 1);
    assert_eq!(filler[0].class, Class::Filler);
    assert!(crate::review::bucket_of(filler[0]).is_none());
}

#[test]
fn an_ellipsis_in_prose_is_filler() {
    let mut x = [Some("and then... the lights went out"); N];
    x[2] = Some("and then..... the lights went out");
    x[3] = Some("and then\u{2026} the lights went out");
    x[6] = Some("and then the lights went out");
    let p = run(x);
    words_settled_no_count(&p, &["and", "then", "the", "lights", "went", "out"]);
}

#[test]
fn masks_and_digit_runs_beside_a_leader_stay_count_differences() {
    let mut x = [Some("Fees.......100\nAccount ***-**-0418"); N];
    x[4] = Some("Fees..........1000\nAccount ***-***-0418");
    x[7] = Some("Fees..1000\nAccount ***-***-0418");
    let p = run(x);
    assert_eq!(class_of(&p, "100"), [Class::Count]);
    assert_eq!(class_of(&p, "***-**-0418"), [Class::Count]);
    assert_eq!(class_of(&p, "Fees"), [Class::Settled]);
}

#[test]
fn a_wrong_page_number_after_a_leader_is_disputed_as_a_number() {
    // Three families read 7, three read 1: the number is disputed on its
    // own, the leader is filler and the label settled.
    let mut x = [Some("Appendix.........1"); N];
    for r in [0, 1, 6, 7, 8] {
        x[r] = Some("Appendix.....7");
    }
    let p = run(x);
    assert_eq!(class_of(&p, "Appendix"), [Class::Settled]);
    let number: Vec<&Token> = p.tokens.iter().filter(|t| t.kind == Kind::Digits).collect();
    assert_eq!(number.len(), 1);
    assert_eq!(number[0].class, Class::Disputed);
    assert_eq!(crate::review::bucket_of(number[0]), Some(crate::review::Bucket::Numbers));
    assert!(p.tokens.iter().all(|t| t.class != Class::Count));
}

#[test]
fn filler_lengths_differing_are_filler_not_count() {
    // Readers disagree on a blank's length: kept in the text, never a
    // count dispute, never sent for a ruling.
    let mut x = [Some("Name ______ here"); N];
    x[0] = Some("Name ____ here");
    x[3] = Some("Name ________ here");
    x[5] = Some("Name ........ here");
    let p = run(x);
    assert_eq!(p.tokens[1].class, Class::Filler);
    assert_eq!(p.tokens[1].why, 0);
    assert!(!p.tokens[1].class.needs_ruling() && !p.tokens[1].class.is_truth());
    assert!(p.text().starts_with("Name ______ here"));
    // Unanimous filler is filler too: never truth for scoring.
    assert_eq!(run([Some("Name ___ here"); N]).tokens[1].class, Class::Filler);
    // A mask with differing counts stays a count dispute.
    let mut x = [Some("Ref ***-**-5336 ok"); N];
    x[4] = Some("Ref ***-***-5336 ok");
    assert_eq!(run(x).tokens[1].class, Class::Count);
    // A blank some readers read as a word is not filler.
    let mut x = [Some("Name ______ here"); N];
    for r in x.iter_mut().take(4) {
        *r = Some("Name Smith here");
    }
    assert_ne!(run(x).tokens[1].class, Class::Filler);
}

#[test]
fn markers_are_annotations_and_unreadable_counts() {
    let mut x = [Some("Signed <hw>Smith</hw> today"); N];
    x[0] = Some("Signed Srnith today");
    x[3] = Some("Signed [?] today");
    let p = run(x);
    assert_eq!(p.tokens[1].winner, Val::Text("Smith".into()));
    assert_eq!(p.tokens[1].class, Class::Probable);
    let (marked, hosted) = p.tokens[1].hw_votes();
    assert_eq!((marked, hosted), (5, 6));
    x[4] = Some("Signed [?] today");
    assert_eq!(run(x).tokens[1].class, Class::Disputed);
}

#[test]
fn a_skipped_block_is_an_omission_not_a_dispute() {
    let full = "Header line here\nrow one a b c\nrow two d e f\nFooter";
    let skipped = "Header line here\nFooter";
    let mut x = [Some(full); N];
    x[5] = Some(skipped);
    x[2] = Some(skipped);
    let p = run(x);
    assert_eq!(p.omitted[5], 10);
    assert_eq!(p.omitted[2], 10);
    assert!(p.tokens.iter().all(|t| t.class == Class::Settled), "{:?}", classes(&p));
    // A single missing word is dissent, not an omission.
    let mut y = [Some("a b c d"); N];
    y[0] = Some("a c d");
    let q = run(y);
    assert_eq!(q.omitted[0], 0);
    assert_eq!(q.tokens[1].class, Class::Probable);
}

#[test]
fn a_single_missing_line_is_a_vote_not_an_omission() {
    // Vision and Ovis both lack the middle line: that is absence by two
    // families, not an omission, so the line is disputed.
    let full = "alpha beta gamma\ndelta epsilon\nzeta eta theta";
    let short = "alpha beta gamma\nzeta eta theta";
    let mut x = [Some(full); N];
    x[0] = Some(short);
    x[2] = Some(short);
    let p = run(x);
    assert_eq!(p.omitted, [0; N]);
    assert_eq!(class_of(&p, "delta"), [Class::Disputed]);
    assert_eq!(class_of(&p, "epsilon"), [Class::Disputed]);
    // With PaddleOCR-VL lacking it too, Vision's layout family is against
    // as well: a presence conflict of two presence families.
    x[1] = Some(short);
    let p = run(x);
    assert_eq!(p.omitted, [0; N]);
    assert_eq!(p.tokens.iter().filter(|t| t.presence_conflict).count(), 2);
    assert!(no_truth(&p, "delta") && no_truth(&p, "epsilon"));
}

#[test]
fn pass_two_keeps_a_pass_one_presence_conflict() {
    // Four hosted readers (two families, weight 2) insert a line that five
    // readers of four families do not have.
    let full = "before now\nnever release\nafter now";
    let short = "before now\nafter now";
    let mut weights = Weights::default();
    for r in [3, 4, 6, 7] {
        weights.0[r] = [2.0; 3];
    }
    let x = [Some(short), Some(short), Some(short), Some(full), Some(full), Some(short), Some(full), Some(full), Some(short)];
    for passes in [1, 2] {
        let p = run_with(x, &Options { passes, weights, ..Options::default() });
        assert!(no_truth(&p, "never") && no_truth(&p, "release"), "passes {passes}: {:?}", classes(&p));
        assert_eq!(p.omitted, [0; N]);
    }
}

#[test]
fn a_wrong_hosted_backbone_line_is_not_settled() {
    // Three Claude readers and one OpenAI reader invent a title line.
    let plain = "start end";
    let fake = "start\nfake title\nend";
    let x = [Some(plain), Some(plain), Some(plain), Some(fake), Some(fake), Some(fake), Some(fake), Some(plain), Some(plain)];
    for passes in [1, 2] {
        let p = run_with(x, &Options { passes, ..Options::default() });
        assert!(no_truth(&p, "fake") && no_truth(&p, "title"), "passes {passes}: {:?}", classes(&p));
    }
}

#[test]
fn shared_layout_readers_alone_do_not_settle_presence() {
    // Only Vision, Paddle and Ovis read the page; Vision and Paddle (one
    // layout) have a line Ovis lacks.
    let full = "before now\nnever release\nafter now";
    let short = "before now\nafter now";
    let x = [Some(full), Some(full), Some(short), None, None, None, None, None, None];
    let p = run(x);
    assert!(no_truth(&p, "never") && no_truth(&p, "release"), "{:?}", classes(&p));
}

#[test]
fn an_omission_covers_only_whole_corroborated_lines() {
    // Ovis lacks the end of one line and the whole next line: no omission,
    // and nothing spills onto the word of the line it partly has.
    let a = "prefix yes tail\nfalse line\nsuffix yes";
    let b = "prefix yes\nsuffix yes";
    let mut x = [Some(a); N];
    x[2] = Some(b);
    let p = run(x);
    assert_eq!(p.omitted[2], 0);
    let tail = p.tokens.iter().find(|t| t.best_text() == Some("tail")).unwrap();
    assert!(tail.votes[2].as_ref().is_some_and(|v| !v.omitted && v.val == Val::Nothing));
}

#[test]
fn nothing_winning_against_two_readers_goes_to_review() {
    // A true line read only by Vision and one Claude reader.
    let full = "before now\nsmall print\nafter now";
    let short = "before now\nafter now";
    let mut x = [Some(short); N];
    x[0] = Some(full);
    x[3] = Some(full);
    let p = run(x);
    let small = p.tokens.iter().find(|t| t.best_text() == Some("small")).unwrap();
    assert_eq!(small.winner, Val::Nothing);
    assert_eq!(small.class, Class::Disputed);
    assert!(small.presence_conflict);
}

#[test]
fn swapped_identical_rows_are_content_with_their_order_flagged() {
    // Content truth apart from order truth: three local readers and the
    // hosted backbone give the same two lines of three tokens in the other
    // order. Each line equals one backbone line in full, once on each side,
    // so each is pinned there as content; which comes first is not known,
    // and is flagged.
    let x = [
        Some("charge 20 due\ncharge 10 due"),
        Some("charge 20 due\ncharge 10 due"),
        Some("charge 20 due\ncharge 10 due"),
        Some("charge 10 due\ncharge 20 due"),
        None,
        None,
        None,
        None,
        None,
    ];
    let p = run(x);
    assert!(p.reordered[0] && p.reordered[1] && p.reordered[2]);
    for t in &p.tokens {
        assert_eq!(t.class, Class::Settled, "{:?}", classes(&p));
        assert!(t.order_uncertain && t.exact_support);
    }
    assert_eq!(p.text(), "charge 10 due\ncharge 20 due\n");
}

#[test]
fn short_swapped_rows_are_not_paired_by_content() {
    // Regression (review probe "swaps"): lines of two tokens are too short to
    // be paired by their content; OvisOCR2's swapped values stay in its own
    // order and settle nothing.
    let p = run([None, None, Some("charge 20\ncharge 10"), Some("charge 10\ncharge 20"), None, None, None, None, None]);
    assert!(!p.reordered[2]);
    for t in p.tokens.iter().filter(|t| t.kind == Kind::Digits) {
        assert!(!t.class.is_truth() && !t.exact_support, "{:?}", classes(&p));
    }
}

#[test]
fn order_read_in_order_by_two_families_is_not_flagged() {
    // OvisOCR2 alone gives the rows in the other order; Claude and OpenAI
    // read them as the backbone does: content and order are both confirmed.
    let rows = "charge 20 due\ncharge 10 due";
    let mut x = [Some(rows); N];
    x[2] = Some("charge 10 due\ncharge 20 due");
    let p = run(x);
    assert!(p.reordered[2]);
    for t in &p.tokens {
        assert_eq!(t.class, Class::Settled, "{:?}", classes(&p));
        assert!(!t.order_uncertain);
    }
}

#[test]
fn swapped_rows_that_differ_stay_ambiguous() {
    // The same labels, values in the other order, and no line equal to a
    // backbone line: each local line matches either backbone line in part,
    // so its place is chosen by its values, and its votes support nothing.
    let x = [
        Some("charge 20 due\ncharge 10 due"),
        Some("charge 20 due\ncharge 10 due"),
        Some("charge 20 due\ncharge 10 due"),
        Some("charge 10 paid\ncharge 20 paid"),
        None,
        None,
        None,
        None,
        None,
    ];
    let p = run(x);
    for t in p.tokens.iter().filter(|t| t.kind == Kind::Digits) {
        assert!(!t.class.is_truth(), "{:?}", classes(&p));
    }
}

#[test]
fn repeated_lines_are_not_paired_by_content() {
    // Two Claude readers (the backbone among them) repeat a line; the others
    // have it once. A repeated line is never paired by its content: the
    // repeat pairs with nobody else's line, so it is not truth, and the first
    // copy is.
    let once = "head line\nfee 5 due\ntail line";
    let twice = "head line\nfee 5 due\nfee 5 due\ntail line";
    let mut x = [Some(once); N];
    x[3] = Some(twice);
    x[4] = Some(twice);
    let p = run(x);
    let fives: Vec<Class> = class_of(&p, "5");
    assert_eq!(fives.len(), 2, "{:?}", classes(&p));
    assert_eq!(fives.iter().filter(|c| c.is_truth()).count(), 1, "{:?}", classes(&p));
    assert!(p.tokens.iter().all(|t| !t.exact_support));
    assert_eq!(p.text(), "head line\nfee 5 due\ntail line\n");
}

#[test]
fn a_value_never_places_its_own_line() {
    // Claude reads two rows with a repeated label; OvisOCR2 reads them in the
    // other order with a word more. Nothing but the values could place Ovis's
    // lines, and values do not place lines: Ovis is read in its own order,
    // and its values support nothing they did not meet there.
    let x = [
        None,
        None,
        Some("item 99 hrs 4,321\nitem 77 hrs 1,234"),
        Some("item 77 1,234\nitem 99 4,321"),
        Some("item 77 1,234\nitem 99 4,321"),
        Some("item 77 1,234\nitem 99 4,321"),
        None,
        None,
        None,
    ];
    let p = run(x);
    assert!(!p.reordered[2]);
    for t in p.tokens.iter().filter(|t| t.kind == Kind::Digits) {
        assert!(!t.class.is_truth(), "{:?}", classes(&p));
    }
}

#[test]
fn an_ambiguous_vote_carries_no_weight() {
    // Regression (review probe "self-anchor weight"): a vote placed by its own
    // content was left out of the families but kept its weight, so a heavy
    // reader's ambiguous vote could win a column. Ambiguous votes are out of
    // the tally: the winner comes from the votes that were placed on
    // evidence.
    let b = "fee 100 10\nlevy 200 20\nfee 300 30\nlevy 400 40";
    let c = "levy 400 41\nfee 300 31\nlevy 200 21\nfee 100 10 extra";
    let mut weights = Weights::default();
    weights.0[2] = [9.0; 3];
    let p = run_with([None, None, Some(c), Some(b), None, None, Some(b), None, None], &Options { weights, ..Options::default() });
    let mut seen = 0;
    for t in &p.tokens {
        let Some(v) = t.votes[2].as_ref().filter(|v| v.ambiguous && !v.omitted) else { continue };
        assert_eq!(t.effective & (1 << 2), 0);
        assert_eq!(t.support & (1 << 2), 0);
        let (h, l) = (t.votes[3].as_ref().map(|v| &v.val), t.votes[6].as_ref().map(|v| &v.val));
        if h.is_some() && h == l && Some(&v.val) != h {
            assert_eq!(Some(&t.winner), h, "{:?}", classes(&p));
            seen += 1;
        }
    }
    assert!(seen > 0, "{:?}", classes(&p));
    // Every winner has the support of a vote placed on evidence.
    for t in p.tokens.iter().filter(|t| t.class.is_truth()) {
        assert!(t.support != 0, "{:?}", classes(&p));
    }
}

#[test]
fn a_hyphen_inside_a_line_is_not_a_join() {
    let x = [
        Some("keep re- cover today"),
        Some("keep re- cover today"),
        Some("keep re- cover today"),
        Some("keep recover today"),
        None,
        None,
        None,
        None,
        None,
    ];
    let p = run(x);
    assert!(p.tokens.iter().all(|t| t.winner != Val::Text("recover".into()) || !t.class.is_truth()), "{:?}", classes(&p));
}

#[test]
fn word_boundaries_are_disagreements() {
    // The backbone's spelling is not imposed on readers that split it.
    let x = [
        Some("say can not now"),
        Some("say can not now"),
        Some("say can not now"),
        Some("say cannot now"),
        None,
        None,
        None,
        None,
        None,
    ];
    let p = run(x);
    assert!(p.tokens.iter().all(|t| t.winner != Val::Text("cannot".into()) || !t.class.is_truth()), "{:?}", classes(&p));
    // Evenly split on the boundary: a boundary item, not a dispute about the
    // characters.
    let c = Some("say cannot now");
    let s = Some("say can not now");
    let p = run([c, s, c, s, c, s, c, s, c]);
    assert_eq!(p.tokens[1].class, Class::Boundary, "{:?}", classes(&p));
}

#[test]
fn merges_splits_and_line_end_hyphens_keep_their_own_text() {
    let a = "Balance 10,507 is the infor-\nmation here";
    let b = "Balance 10, 507 is the information\nhere";
    let x = [Some(b), Some(a), Some(a), Some(a), Some(a), Some(b), Some(a), Some(b), Some(a)];
    let p = run(x);
    let col = p.tokens.iter().find(|t| t.winner == Val::Text("10,507".into())).unwrap();
    assert_eq!(col.class, Class::Probable);
    // The splitting readers vote their own text.
    assert_eq!(col.votes[0].as_ref().unwrap().val, Val::Text("10, 507".into()));
    assert!(col.votes[0].as_ref().unwrap().join);
    let hy = p.tokens.iter().find(|t| t.winner == Val::Text("infor-".into())).unwrap();
    assert_eq!(hy.votes[0].as_ref().unwrap().val, Val::Text("information".into()));
    assert!(!hy.class.is_truth() || hy.class == Class::Probable);
    assert!(p.tokens.iter().all(|t| t.class != Class::Settled || t.votes.iter().flatten().all(|v| !v.join)));
}

#[test]
fn a_hallucinated_line_is_single_and_not_in_the_text() {
    let mut x = [Some("one two\nthree four"); N];
    x[7] = Some("one two\nInvented words\nthree four");
    let p = run(x);
    let singles: Vec<&str> = p.tokens.iter().filter(|t| t.class == Class::Single).filter_map(Token::best_text).collect();
    assert_eq!(singles, ["Invented", "words"]);
    assert_eq!(p.text(), "one two\nthree four\n");
}

#[test]
fn missing_readers_do_not_count_against_a_page() {
    let mut x = [Some("alpha beta"); N];
    x[1] = None;
    x[8] = None;
    let p = run(x);
    assert!(p.tokens.iter().all(|t| t.class == Class::Settled));
    assert!(!p.usable[1] && !p.usable[8]);
}

#[test]
fn empty_readings_do_not_vote() {
    let x = [Some("<hw></hw>"), None, None, Some("z"), Some("z"), Some("z"), Some("z"), None, None];
    let p = run(x);
    assert!(p.empty[0] && !p.usable[0]);
    assert!(p.tokens[0].votes[0].is_none());
    assert_eq!(p.tokens[0].class, Class::Settled);
}

#[test]
fn nfc_forms_are_one_candidate() {
    let composed = "caf\u{e9} au lait";
    let decomposed = "cafe\u{301} au lait";
    let x = [
        Some(composed),
        Some(decomposed),
        Some(composed),
        Some(decomposed),
        Some(composed),
        Some(decomposed),
        Some(composed),
        Some(decomposed),
        Some(composed),
    ];
    let p = run(x);
    assert_eq!(p.tokens[0].class, Class::Settled);
    assert_eq!(p.tokens[0].candidates().len(), 1);
}

#[test]
fn kind_is_digits_when_any_candidate_is() {
    let mut x = [Some("pay l00 now"); N];
    for r in [0, 3, 6] {
        x[r] = Some("pay 100 now");
    }
    let p = run(x);
    assert_eq!(p.tokens[1].kind, Kind::Digits);
}

#[test]
fn weights_change_the_winner() {
    // Four readers say "x", five say "y"; the four weigh far more.
    let x = [Some("x"), Some("x"), Some("x"), Some("x"), Some("y"), Some("y"), Some("y"), Some("y"), Some("y")];
    let mut w = Weights::default();
    for r in 0..4 {
        w.0[r] = [5.0; 3];
    }
    let p = run_with(x, &Options { weights: w, ..Options::default() });
    assert_eq!(p.tokens[0].winner, Val::Text("x".into()));
    assert_eq!(run(x).tokens[0].winner, Val::Text("y".into()));
}

#[test]
fn no_family_carries_the_share_alone() {
    // The three Claude readers weigh 6 each and say "x"; everyone else says
    // "y". Claude's weight is capped at the others' total.
    let x = [Some("y"), Some("y"), Some("y"), Some("x"), Some("x"), Some("x"), Some("y"), Some("y"), Some("y")];
    let mut w = Weights::default();
    for r in 3..6 {
        w.0[r] = [6.0; 3];
    }
    let p = run_with(x, &Options { weights: w, ..Options::default() });
    assert_eq!(p.tokens[0].winner, Val::Text("y".into()));
    assert!(p.tokens[0].share <= 0.5 + 1e-9);
    assert!(!p.tokens[0].class.is_truth());
}

#[test]
fn paddle_nothing_does_not_add_to_vision() {
    let mut x = [Some("pay fee now"); N];
    for v in x.iter_mut().take(3) {
        *v = Some("pay now");
    }
    let p = run(x);
    let fee = p.tokens.iter().find(|t| t.best_text() == Some("fee")).unwrap();
    // Six hosted words against Vision's and Ovis's "nothing" (Paddle's
    // follows from Vision's layout).
    assert!((fee.share - 0.75).abs() < 1e-9, "{}", fee.share);
    assert_eq!(fee.class, Class::Disputed);
}

#[test]
fn column_blocks_follow_geometry_rows() {
    // Vision lists the columns as blocks; its line boxes put each value on
    // the row of its date.
    let rows = "Date Amount\nJan 10.00\nFeb 20.00\nMar 30.00";
    let cols = "Date\nJan\nFeb\nMar\nAmount\n10.00\n20.00\n30.00";
    let boxes: Vec<LineBox> = vec![
        [0.0, 0.0, 50.0, 10.0],
        [0.0, 20.0, 50.0, 10.0],
        [0.0, 40.0, 50.0, 10.0],
        [0.0, 60.0, 50.0, 10.0],
        [100.0, 0.0, 60.0, 10.0],
        [100.0, 20.0, 60.0, 10.0],
        [100.0, 40.0, 60.0, 10.0],
        [100.0, 60.0, 60.0, 10.0],
    ];
    let mut x = [Some(rows); N];
    x[0] = Some(cols);
    let readings: [Option<Reading>; N] = std::array::from_fn(|r| x[r].map(rd));
    let refs: [Option<&Reading>; N] = std::array::from_fn(|r| readings[r].as_ref());
    let mut geo: [Option<&[LineBox]>; N] = [None; N];
    geo[0] = Some(&boxes);
    let p = page_geo(&refs, &geo, &Options::default(), &mut Aligner::new());
    assert!(p.reordered[0]);
    assert!(p.tokens.iter().all(|t| t.class == Class::Settled), "{:?}", classes(&p));
    assert_eq!(p.text(), format!("{rows}\n"));
}

#[test]
fn column_blocks_without_evidence_do_not_settle_by_their_values() {
    // The local readers list the amounts as a block, in an order that does
    // not match the hosted rows; nothing but the amounts themselves would
    // place them on rows.
    let rows = "Date Amount\nJan 10.00\nFeb 20.00\nMar 30.00";
    let cols = "Date\nJan\nFeb\nMar\nAmount\n10.00\n30.00\n20.00";
    let x = [Some(cols), Some(cols), Some(cols), Some(rows), Some(rows), Some(rows), Some(rows), Some(rows), Some(rows)];
    let p = run(x);
    for v in ["20.00", "30.00"] {
        assert!(class_of(&p, v).iter().all(|c| *c != Class::Settled), "{v}: {:?}", classes(&p));
    }
}

#[test]
fn a_long_page_of_identical_readings_is_not_empty() {
    // Over one alignment table (16 million cells) for a word-by-word table.
    let huge = "alpha ".repeat(4500);
    let p = run([Some(&huge); N]);
    assert!(!p.unaligned);
    assert_eq!(p.tokens.len(), 4500);
    assert!(p.tokens.iter().all(|t| t.class == Class::Settled));
    assert_eq!(p.text().split_whitespace().count(), 4500);
}

#[test]
fn a_long_page_with_differences_is_aligned_in_segments() {
    let words: Vec<String> = (0..4200).map(|i| format!("w{i}")).collect();
    let lines: Vec<String> = words.chunks(10).map(|c| c.join(" ")).collect();
    let base = lines.join("\n");
    let changed = base.replacen("w2100 ", "w2l00 ", 1).replacen("w3000 ", "", 1);
    let mut x: [Option<&str>; N] = [Some(&base); N];
    x[0] = Some(&changed);
    let p = run(x);
    assert!(!p.unaligned && p.too_large.iter().all(|t| !t));
    assert_eq!(p.tokens.iter().filter(|t| t.in_text()).count(), 4200);
    assert_eq!(class_of(&p, "w2100"), [Class::Probable]);
    assert_eq!(class_of(&p, "w3000"), [Class::Probable]);
}

#[test]
fn giant_tokens_are_refused_not_compared() {
    let a = format!("a {}", "x".repeat(1 << 19));
    let b = format!("a {}", "y".repeat(1 << 19));
    let x = [Some("a b"), Some("a b"), Some("a b"), Some(&a), Some(&b), Some("a b"), Some("a b"), Some("a b"), Some("a b")];
    let t0 = std::time::Instant::now();
    let p = run(x);
    assert!(t0.elapsed().as_secs() < 20, "took {:?}", t0.elapsed());
    assert_ne!(p.tokens.len(), 0);
    assert_eq!(class_of(&p, "a"), [Class::Settled]);
}

#[test]
fn an_unalignable_page_is_reported_not_emitted_empty() {
    // Two readings whose alignment is over the character budget.
    let a = "x".repeat(1 << 20);
    let b = "y".repeat(1 << 20);
    let x = [None, None, None, Some(a.as_str()), Some(b.as_str()), None, None, None, None];
    let p = run(x);
    assert!(p.unaligned);
    assert_eq!(p.tokens.len(), 0);
}

#[test]
fn segmented_alignment_matches_where_it_can() {
    let a: Vec<String> = (0..6000).map(|i| format!("t{i}")).collect();
    let mut b = a.clone();
    b.remove(10);
    b[2000] = "changed".into();
    let ops = align_ops(&mut Aligner::new(), &a, &b).unwrap();
    let same = ops.iter().filter(|o| matches!(o, Op::Same { .. })).count();
    assert_eq!(same, 5998);
}

#[test]
fn reliability_counts_unanimous_others_and_gives_log_odds() {
    let mut x = [Some("a 1 ."); N];
    x[0] = Some("a 7 .");
    let p = run(x);
    let mut rel = Reliability::default();
    rel.observe(&p.tokens);
    assert_eq!(rel.seen[0], [1, 1, 1]);
    assert_eq!(rel.agree[0], [0, 1, 1]);
    // For any other reader, the digit column's others are not unanimous.
    assert_eq!((rel.seen[4], rel.agree[4]), ([0, 1, 1], [0, 1, 1]));
    let w = Weights::from_reliability(&rel);
    // Unseen: the prior, ln(0.9 / 0.1); one miss in one: ln(9 / 2).
    assert!((w.of(4, Kind::Digits) - 9.0_f64.ln()).abs() < 1e-9);
    assert!((w.of(0, Kind::Digits) - 4.5_f64.ln()).abs() < 1e-9);
}

#[test]
fn text_of_carries_line_breaks_over_dropped_tokens() {
    let s = text_of([(true, Some("a")), (true, None), (false, Some("b")), (false, Some("c"))].into_iter());
    assert_eq!(s, "a\nb c\n");
}

/// OvisOCR2 reads `c`, the hosted backbone (haiku) `b`, and luna `third` if
/// given.
fn dual(b: &str, c: &str, third: Option<&str>) -> PageConsensus {
    run([None, None, Some(c), Some(b), None, None, third, None, None])
}

#[test]
fn repeated_and_displaced_values_never_make_false_truth() {
    // Regression (review probes on exact lines and value anchors): OvisOCR2
    // against the hosted backbone, rows repeated, swapped, misread or
    // displaced. A truth token is one every voter read alike; a token from
    // a moved line has its order flagged.
    let cases: [(&str, &str, &str, Option<&str>); 12] = [
        ("swaps", "charge 10\ncharge 20", "charge 20\ncharge 10", None),
        (
            "extra duplicate",
            "before now\nTotal\nbridge words\nTotal\nafter now",
            "before now\nbridge words\nTotal\nafter now",
            None,
        ),
        (
            "duplicate discrepancy",
            "before now\nfee 10\nbridge words\nfee 10\nafter now",
            "before now\nfee 12\nbridge words\nfee 10\nafter now",
            None,
        ),
        (
            "unique displaced",
            "north stop\nTotal\nsouth stop\n10.00\nend stop",
            "north stop\n10.00\nsouth stop\nTotal\nend stop",
            None,
        ),
        ("value displaces wrong label", "fee 100\nfee 200\nfee 300", "fee 201\nfee 301\nfee 100", None),
        ("value wrong repeated label", "fee 100\nlevy 200\nfee 300\nlevy 400", "levy 201\nfee 301\nlevy 401\nfee 100", None),
        (
            "false value contextual rows",
            "north stop\n20.00\nsouth stop\n30.00\nend stop",
            "north stop\n30.00\nsouth stop\n20.00\nend stop",
            None,
        ),
        (
            "duplicate vs reliable context",
            "one stop\nfee 20\ntwo stop\nfee 20\nlast stop",
            "one stop\nfee 10\ntwo stop\nfee 20\nlast stop",
            Some("one stop\nfee 10\ntwo stop\nfee 20\nlast stop"),
        ),
        (
            "B/C extras",
            "fee 100 10\nlevy 200 10\nfee 300 30\nlevy 400 40",
            "fee 101 20\nlevy 100 10\nfee 300 31\nlevy 400 41",
            None,
        ),
        (
            "B/C disjoint",
            "fee 100 10\nlevy 200 10\nfee 300 30\nlevy 400 40",
            "levy 400 41\nfee 300 31\nlevy 100 10\nfee 101 20",
            None,
        ),
        (
            "grant support",
            "fee 100 10\nlevy 200 20\nfee 300 30\nlevy 400 40",
            "levy 400 41\nfee 300 31\nlevy 200 21\nfee 100 10 extra",
            None,
        ),
        (
            "one copy elsewhere",
            "north stop\nfee 20\nsouth stop\nfee 20\nend stop",
            "north stop\nfee 10\nsouth stop\nfee 20\nend stop",
            None,
        ),
    ];
    for (name, b, c, third) in cases {
        let p = dual(b, c, third);
        for t in p.tokens.iter().filter(|t| t.class.is_truth()) {
            assert_eq!(t.candidates().len(), 1, "{name}: {:?}", classes(&p));
            assert!(!t.exact_support, "{name}");
            if t.votes.iter().flatten().any(|v| v.moved) {
                assert!(t.order_uncertain, "{name}: {:?}", classes(&p));
            }
        }
    }
    // The misread copy of a repeated row is not settled with the other
    // copy's value.
    let p = dual(cases[2].1, cases[2].2, None);
    assert!(p.tokens.iter().filter(|t| t.candidates().iter().any(|(v, _)| v.text() == Some("12"))).all(|t| !t.class.is_truth()));
    let p = dual(cases[7].1, cases[7].2, cases[7].3);
    let first = p.tokens.iter().find(|t| t.candidates().len() == 2).unwrap();
    assert!(!first.class.is_truth() && first.winner.text() != Some("20"), "{:?}", classes(&p));
}

#[test]
fn content_pairing_never_settles_a_repeated_value_where_plain_alignment_did_not() {
    // Regression (review probe "duplicate grid"): the backbone repeats a row
    // (`early`) on both sides of a line; OvisOCR2 has another row (`good`) in
    // the first place, and a tail of rows in the other order. Whatever pairs
    // lines by content must not make the first copy's value truth where the
    // plain alignment in the reader's own order did not.
    let (before, middle, end) = ("north stop", "south stop", "end stop");
    let goods = ["fee 10", "fee $10", "fee 10 plus", "tax 10", "fee 10 2", "no item", "fee", ""];
    let tails =
        ["apple item\nbanana item", "apple\nbanana", "apple item\nbanana item\ncarrot item", "apple\nnot fee here\nbanana"];
    let earlies = ["fee 20", "fee 20 2", "fee 20 due now", "Total", "20.00"];
    let mut cases = 0;
    for good in goods {
        for tail in tails {
            for early in earlies {
                let b = rd(&format!("{before}\n{early}\n{middle}\n{early}\n{end}\n{tail}"));
                let rev = tail.lines().rev().collect::<Vec<_>>().join("\n");
                let value = early.split_whitespace().nth(1).or_else(|| early.split_whitespace().next());
                for text in [
                    format!("{before}\n{good}\n{middle}\n{early}\n{end}\n{rev}"),
                    format!("{rev}\n{before}\n{good}\n{middle}\n{early}\n{end}"),
                ] {
                    let r = rd(&text);
                    let inp = [None, None, Some(&r), Some(&b), None, None, None, None, None];
                    let opts = Options::default();
                    let plain = Options { rules: Rules { exact_lines: false, ..opts.rules }, ..opts };
                    let has = |pc: &PageConsensus| {
                        pc.tokens
                            .iter()
                            .skip_while(|t| t.winner.text() != Some("north"))
                            .take_while(|t| t.winner.text() != Some("south"))
                            .any(|t| t.class.is_truth() && t.winner.text() == value)
                    };
                    let with = page(&inp, &opts, &mut Aligner::new());
                    let without = page(&inp, &plain, &mut Aligner::new());
                    assert!(!has(&with) || has(&without), "good {good:?} tail {tail:?} early {early:?}: {:?}", classes(&with));
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 320);
}

#[test]
fn a_unique_exact_line_is_pinned_and_a_repeated_one_is_not() {
    // Lines of three values and no word to anchor them, in the other order:
    // each occurs once on each side, so each is pinned to its backbone line
    // and settles as content, its order flagged.
    let b = "10 20 30\nTotal due\n40 50 60";
    let c = "40 50 60\nTotal due\n10 20 30";
    let p = dual(b, c, None);
    assert!(p.reordered[2]);
    for t in p.tokens.iter().filter(|t| t.kind == Kind::Digits) {
        assert_eq!(t.class, Class::Settled, "{:?}", classes(&p));
        assert!(t.exact_support && t.order_uncertain);
    }
    // The same line twice in the backbone: not paired by content.
    let p = dual("10 20 30\nmid line\n10 20 30\nend line", "end line\n10 20 30\nmid line", None);
    assert!(p.tokens.iter().all(|t| !t.exact_support), "{:?}", classes(&p));
    // Twice in the reading: neither copy is paired.
    let p = dual("10 20 30\nmid line\nend line", "end line\n10 20 30\nmid line\n10 20 30", None);
    assert!(p.tokens.iter().all(|t| !t.exact_support), "{:?}", classes(&p));
}

#[test]
fn pinned_lines_bind_the_alignment() {
    // The pinned line's tokens are paired with its backbone line's, never
    // with a lookalike next to it.
    let b = "10 20 30\n10 20 31\nhead word";
    let r = rd("head word\n10 20 31\n10 20 30");
    let seq = Seq::of_reading(&rd(b));
    let p = place(&mut Aligner::new(), &seq, &r, &Placing::default(), None).unwrap();
    assert!(p.reordered);
    // Reading line "10 20 30" (words 5..8) on backbone words 0..3.
    assert_eq!(&p.at[0..3], &[Slot::Tok(5), Slot::Tok(6), Slot::Tok(7)]);
    assert_eq!(&p.at[3..6], &[Slot::Tok(2), Slot::Tok(3), Slot::Tok(4)]);
    assert!((2..8).all(|i| p.pinned(i)));
}

#[test]
fn a_readers_own_words_never_place_its_lines_in_pass_two() {
    // Placement provenance: a backbone word made by reader 2 alone is not
    // reader 2's anchor word nor part of its exact line; made with another
    // reader's vote, it is.
    let r = rd("alpha 1 2\nzebra 7 8 9");
    let mut b = Seq::of_reading(&rd("zebra 7 8 9\nalpha 1 2"));
    b.support = vec![1 << 2; b.len()];
    assert_eq!(anchored_lines(&b, &r, Some(2)), [None, None]);
    assert_eq!(exact_lines(&b, &r, Some(2)), [None, None]);
    assert_eq!(anchored_lines(&b, &r, Some(3)), [Some(4), Some(0)]);
    assert_eq!(exact_lines(&b, &r, Some(3)), [Some(4), Some(0)]);
    b.support = vec![(1 << 2) | (1 << 5); b.len()];
    assert_eq!(anchored_lines(&b, &r, Some(2)), [Some(4), Some(0)]);
}

fn rebuilt(text: &str) -> Reading {
    let mut r = rd(text);
    for t in &mut r.toks {
        t.rebuilt = true;
    }
    r
}

#[test]
fn rebuilt_rows_count_for_content_not_order() {
    // Vision and PaddleOCR-VL in rows rebuilt from other readers' lines (each
    // row with a word of its own to place it): their tokens vote for
    // content; the rows' order is not their evidence.
    let rows = "regular 10 due\novertime 20 due";
    let (v, pd) = (rebuilt(rows), rebuilt(rows));
    let (o, h) = (rd(rows), rd(rows));
    let refs = [Some(&v), Some(&pd), Some(&o), Some(&h), None, None, None, None, None];
    let p = page(&refs, &Options::default(), &mut Aligner::new());
    for t in &p.tokens {
        assert!(t.rebuilt_support && !t.exact_support);
        // Two families (OvisOCR2, Claude) read the order themselves.
        assert!(!t.order_uncertain);
    }
    // With only one family reading the order itself, the order is not
    // confirmed.
    let refs = [Some(&v), Some(&pd), None, Some(&h), None, None, None, None, None];
    let p = page(&refs, &Options::default(), &mut Aligner::new());
    assert!(p.tokens.iter().all(|t| t.order_uncertain), "{:?}", classes(&p));
    // A rebuilt line is never an exact line, and without an anchor word of its
    // own it is ambiguous: its votes support nothing.
    let swapped = rebuilt("charge 20 due\ncharge 10 due");
    let refs = [Some(&swapped), None, Some(&o), Some(&h), None, None, None, None, None];
    let p = page(&refs, &Options::default(), &mut Aligner::new());
    for t in &p.tokens {
        assert!(!t.exact_support);
        assert!(t.votes[0].as_ref().is_none_or(|v| v.ambiguous || v.omitted), "{:?}", classes(&p));
        assert_eq!(t.effective & 1, 0);
    }
}
