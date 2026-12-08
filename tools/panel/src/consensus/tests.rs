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
fn swapped_row_values_are_disputed() {
    // Three local readers and the hosted backbone give the same labels with
    // the values in the other order.
    let x = [
        Some("charge 20\ncharge 10"),
        Some("charge 20\ncharge 10"),
        Some("charge 20\ncharge 10"),
        Some("charge 10\ncharge 20"),
        None,
        None,
        None,
        None,
        None,
    ];
    // "charge" is no anchor (it is on both lines), so no line moves; the
    // hosted reading's line order is then ambiguous and its values are
    // dissent, not support.
    let p = run(x);
    assert!(p.reordered.iter().all(|r| !r));
    for t in p.tokens.iter().filter(|t| t.kind == Kind::Digits) {
        assert_eq!(t.class, Class::Disputed, "{:?}", classes(&p));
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
