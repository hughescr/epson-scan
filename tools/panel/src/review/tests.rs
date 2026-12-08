use super::*;

#[test]
fn buckets_put_counts_and_amounts_first() {
    assert_eq!(bucket("disputed", "digits", "$12.50", false, true), Some(Bucket::AmountDigits));
    assert_eq!(bucket("disputed", "digits", "$12.50", false, false), Some(Bucket::Amounts));
    assert_eq!(bucket("count", "digits", "12/31/2025", false, false), Some(Bucket::Counts));
    assert_eq!(bucket("disputed", "digits", "12/31/2025", false, false), Some(Bucket::Dates));
    assert_eq!(bucket("disputed", "digits", "4417123", true, false), Some(Bucket::Identifiers));
    assert_eq!(bucket("disputed", "digits", "12", false, false), Some(Bucket::Numbers));
    assert_eq!(bucket("count", "punct", "***", false, false), Some(Bucket::Counts));
    assert_eq!(bucket("boundary", "word", "cannot", false, false), Some(Bucket::Boundary));
    assert_eq!(bucket("disputed", "word", "fee", true, false), Some(Bucket::Presence));
    assert_eq!(bucket("disputed", "punct", ";", false, false), Some(Bucket::Punctuation));
    assert_eq!(bucket("disputed", "word", "Smith", false, false), Some(Bucket::Words));
    assert_eq!(bucket("single", "word", "x", false, false), Some(Bucket::Single));
    assert_eq!(bucket("settled", "digits", "1", false, false), None);
    // The winner's kind decides: a column that is digits because one reader
    // read "l0" for "lo" is a word.
    assert_eq!(bucket("disputed", "word", "lo", false, true), Some(Bucket::Words));
    assert!(Bucket::ALL.windows(2).all(|w| w[0] < w[1]));
    assert!(Bucket::ALL.iter().all(|b| Bucket::from_key(b.key()) == Some(*b)));
    assert!(is_amount("1,204.00") && !is_amount("2025"));
    assert!(is_date("1/2/25") && !is_date("1.50"));
}

#[test]
fn unicode_digits_fall_in_the_digit_buckets() {
    // Regression (review probe: a full-width amount was a number).
    assert_eq!(bucket("disputed", "digits", "$\u{ff11}\u{ff12}.\u{ff13}\u{ff14}", false, true), Some(Bucket::AmountDigits));
    assert_eq!(
        bucket("disputed", "digits", "\u{ff11}\u{ff12}\u{ff0f}\u{ff13}\u{ff11}\u{ff0f}25", false, false),
        Some(Bucket::Dates)
    );
    assert_eq!(bucket("disputed", "digits", "\u{0661}\u{0662}\u{0663}\u{0664}", false, false), Some(Bucket::Identifiers));
    assert!(digits_differ(["$\u{ff11}0", "$20"].into_iter()));
    assert!(!digits_differ(["$\u{ff11}0", "$10"].into_iter()));
}

#[test]
fn default_samples_are_bounded_and_full_shows_dispute_items() {
    let o = ReviewOptions::default();
    let most: usize = Bucket::ALL.iter().map(|b| b.shown(1_000_000, &o)).sum();
    assert_eq!(most, 1600);
    assert_eq!(Bucket::Counts.shown(5000, &o), o.counts);
    assert_eq!(Bucket::AmountDigits.shown(5000, &o), o.amounts);
    assert_eq!(Bucket::Words.shown(5000, &o), o.sample);
    assert_eq!(Bucket::AuditSettledWords.shown(5000, &o), o.audit);
    assert_eq!(Bucket::AuditOrder.shown(5000, &o), o.audit_other);
    assert_eq!(Bucket::Words.shown(10, &o), 10);
    let full = ReviewOptions { full: true, ..o };
    assert_eq!(Bucket::Single.shown(5000, &full), 5000);
    assert_eq!(Bucket::AuditSettledDigits.shown(5000, &full), full.audit);
}

#[test]
fn finite_population_bounds() {
    // All right in a sample of a large population: about 0.05^(1/n).
    let rate = |pop: usize, n: usize, k: usize| lower_bound(pop, n, k) as f64 / pop as f64;
    assert!(rate(100_000, 150, 150) >= ACCEPT_LOWER);
    assert!(rate(100_000, 140, 140) < ACCEPT_LOWER);
    assert!((rate(100_000, 59, 59) - 0.05_f64.powf(1.0 / 59.0)).abs() < 2e-3);
    // A sample of the whole population knows the count.
    assert_eq!(lower_bound(10, 10, 9), 9);
    // A small population needs fewer draws than a large one.
    assert!(rate(200, 150, 150) > rate(100_000, 150, 150));
    // None right: nothing known.
    assert_eq!(lower_bound(1000, 50, 0), 0);
    // Monotone in the successes.
    assert!((0..50).all(|k| lower_bound(1000, 50, k) <= lower_bound(1000, 50, k + 1)));
    assert!(sample_power(50, 1000).starts_with("all right: >= "));
}

#[test]
fn samples_are_seeded_and_bounded() {
    let v: Vec<u32> = (0..1000).collect();
    let a = sample(v.clone(), 150, 7);
    assert_eq!(a.len(), 150);
    assert_eq!(a, sample(v.clone(), 150, 7));
    assert_ne!(a, sample(v.clone(), 150, 8));
    let mut d = a.clone();
    d.sort_unstable();
    d.dedup();
    assert_eq!(d.len(), 150);
    assert_eq!(sample(vec![1, 2], 150, 7).len(), 2);
}

#[test]
fn embedded_json_cannot_end_its_block() {
    let hostile = "</script><script>x()</script><!-- \u{2028}\u{2029} & >";
    let v = json!({"t": hostile});
    let e = embed_json(&v);
    assert!(!e.contains('<') && !e.contains('>') && !e.contains('&'));
    assert!(!e.contains('\u{2028}') && !e.contains('\u{2029}'));
    let back: Value = serde_json::from_str(&e).unwrap();
    assert_eq!(back["t"], hostile);
    let html = render(&v);
    assert_eq!(html.matches("</script>").count(), 2);
    assert!(!html.contains("unsafe-inline"));
    assert!(html.contains("base-uri 'none'; form-action 'none'"));
    let script = inline_hash(&html, "<script>", "</script>");
    assert!(html.contains(&format!("script-src {script}")));
}

use scand::vision::{self, Rect};

/// A made-up token line: its text, whether it starts a reference line, its
/// precise box (an anchor) and the text Vision gave it.
fn tok(text: &str, starts: bool, anchor: Option<[f64; 4]>, vision: Option<&str>) -> Value {
    let mut cands = vec![json!({"val": "text", "text": text, "readers": ["opus", "sol"]})];
    if let Some(v) = vision {
        if v == text {
            cands[0]["readers"] = json!(["opus", "sol", "vision"]);
        } else {
            cands.push(json!({"val": "text", "text": v, "readers": ["vision"]}));
        }
    }
    json!({"text": text, "in_text": true, "line_start": starts, "loc": if anchor.is_some() { "precise" } else { "unknown" },
           "box": anchor, "cands": cands, "sig": "0".repeat(32)})
}

/// A Vision line of `words` (text, x) at height `y`, each word 50 wide.
fn vline(words: &[(&str, f64)], y: f64) -> vision::Line {
    let x0 = words.first().map_or(0.0, |w| w.1);
    let x1 = words.last().map_or(0.0, |w| w.1 + 50.0);
    let bounds = Rect { x: x0, y, width: x1 - x0, height: 20.0 };
    let p = |x: f64, y: f64| vision::Point { x, y };
    let corners = [p(x0, y), p(x1, y), p(x1, y + 20.0), p(x0, y + 20.0)];
    let words = words
        .iter()
        .map(|(t, x)| vision::Word { text: (*t).into(), bounds: Rect { x: *x, y, width: 50.0, height: 20.0 }, corners })
        .collect::<Vec<_>>();
    let text = words_text(&words);
    vision::Line { candidates: vec![text.clone()], text, bounds, corners, words }
}

fn words_text(words: &[vision::Word]) -> String {
    words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ")
}

/// A precise word box (an anchor) at `(x, y)`.
#[allow(clippy::unnecessary_wraps)]
fn wbox(x: f64, y: f64) -> Option<[f64; 4]> {
    Some([x, y, 50.0, 20.0])
}

#[test]
fn every_item_is_placed_by_the_best_evidence_it_has() {
    use locate::{Class as L, PageMap};
    let page = vision::Page {
        width: 1000,
        height: 1200,
        lines: vec![
            vline(&[("Alpha", 10.0), ("Beta", 70.0), ("Gamma", 130.0)], 100.0),
            vline(&[("Delta", 10.0), ("Eps", 70.0), ("Zeta", 130.0)], 140.0),
            vline(&[("Smudge", 10.0)], 180.0),
            vline(&[("Omega", 10.0)], 220.0),
        ],
    };
    let toks = vec![
        tok("Alpha", true, wbox(10.0, 100.0), Some("Alpha")),
        // Vision read it, but it is not confirmed: found between the anchors.
        tok("Beta", false, None, Some("Beta")),
        tok("Gamma", false, wbox(130.0, 100.0), Some("Gamma")),
        tok("Delta", true, wbox(10.0, 140.0), Some("Delta")),
        // Vision gave it no reading, and its word there reads otherwise:
        // estimated on its line.
        tok("Epsilon", false, None, None),
        tok("Zeta", false, wbox(130.0, 140.0), Some("Zeta")),
        // A line with nothing located: between the anchors around it.
        tok("Lost", true, None, None),
        tok("Omega", true, wbox(10.0, 220.0), Some("Omega")),
    ];
    let map = PageMap::new(&toks, Some(&page), None);
    let all = |_: usize| true;
    let classes: Vec<L> = (0..toks.len()).map(|k| map.place(k, &all).class).collect();
    assert_eq!(classes, [L::Exact, L::Found, L::Exact, L::Exact, L::Line, L::Exact, L::Region, L::Exact]);
    // The found word is Vision's own box.
    let found = map.place(1, &all);
    assert_eq!(found.mark, Some(Rect { x: 70.0, y: 100.0, width: 50.0, height: 20.0 }));
    assert_eq!(found.around, [Some(0), Some(2)]);
    // On its line: only the gap between its anchors is outlined, not the
    // line.
    let line = map.place(4, &all);
    let m = line.mark.unwrap();
    assert!(m.x >= 60.0 - 1e-9 && m.right() <= 130.0 + 1e-9, "{m:?}");
    assert!(locate::overlaps(&m, &Rect { x: 70.0, y: 140.0, width: 50.0, height: 20.0 }));
    assert_eq!(line.anchors.iter().map(|a| a.0).collect::<Vec<_>>(), [3, 5]);
    // Between located words: the Vision line between the anchor before and
    // the one after (one column), outlined dashed; both anchors outlined; no
    // word mark.
    let region = map.place(6, &all);
    assert!(region.mark.is_none());
    assert_eq!(region.zone, [Rect { x: 10.0, y: 180.0, width: 50.0, height: 20.0 }]);
    assert_eq!(region.anchors.iter().map(|a| a.0).collect::<Vec<_>>(), [5, 7]);
    assert!(locate::contains(&region.crop, &region.zone[0]));
    let c = caption(&region, |i| locate::display(&toks[i]));
    assert!(c.starts_with("3 ·") && c.contains("‹Zeta›") && c.contains("‹Omega›") && c.contains("dashed"), "{c}");
    // No anchor at all: the whole page.
    let bare = vec![tok("One", true, None, None), tok("Two", false, None, None)];
    let none = PageMap::new(&bare, Some(&page), None);
    assert_eq!(none.place(0, &all).class, L::Whole);
    // Without Vision's lines: anchors still place a token on their line, but
    // nothing tells whether two anchors bracket a place.
    let blind = PageMap::new(&toks, None, Some((1000.0, 1200.0)));
    let classes: Vec<L> = (0..toks.len()).map(|k| blind.place(k, &all).class).collect();
    assert_eq!(classes, [L::Exact, L::Line, L::Exact, L::Exact, L::Line, L::Exact, L::Unplaced, L::Exact]);
    assert_eq!(blind.place(6, &all).doubt, Some(locate::Doubt::NoLines));
}

/// Places the second of three made-up tokens, each starting a reference
/// line: an anchor (`a`, or none), the token, an anchor (`b`, or none), on a
/// page of Vision `lines`.
fn place_between(a: Option<[f64; 4]>, b: Option<[f64; 4]>, lines: Vec<vision::Line>, tabular: bool) -> locate::Placed {
    let page = vision::Page { width: 1000, height: 1200, lines };
    let mut toks = vec![tok("Before", true, a, None), tok("Lost", true, None, None), tok("After", true, b, None)];
    if tabular {
        toks[1]["rebuilt_support"] = json!(true);
    }
    let map = locate::PageMap::new(&toks, Some(&page), None);
    map.place(1, &|_| true)
}

#[test]
fn between_anchors_only_where_the_page_supports_it() {
    use locate::{Class as L, Doubt};
    let unplaced = |p: &locate::Placed, why: Doubt| {
        assert_eq!((p.class, p.doubt), (L::Unplaced, Some(why)), "{p:?}");
        assert!(p.mark.is_none() && p.zone.is_empty() && p.anchors.is_empty(), "{p:?}");
        assert_eq!(drawn(p, 1000.0, 1200.0), []);
        let c = caption(p, |_| "‹w›".to_owned());
        assert!(c.starts_with("4 · no reliable location") && c.contains("search it") && !c.contains("located now"), "{c}");
    };
    // In one column with a line between: that line, in the zone.
    let ok = place_between(
        wbox(10.0, 100.0),
        wbox(10.0, 180.0),
        vec![vline(&[("Before", 10.0)], 100.0), vline(&[("Lost", 10.0)], 140.0), vline(&[("After", 10.0)], 180.0)],
        false,
    );
    assert_eq!(ok.class, L::Region);
    assert!(ok.zone.iter().any(|z| locate::contains(z, &Rect { x: 10.0, y: 140.0, width: 50.0, height: 20.0 })));
    // On one row: the text puts a line between them that the page does not.
    unplaced(
        &place_between(
            wbox(10.0, 100.0),
            wbox(400.0, 100.0),
            vec![vline(&[("Before", 10.0)], 100.0), vline(&[("After", 400.0)], 100.0)],
            false,
        ),
        Doubt::Row,
    );
    // The later above the earlier.
    unplaced(
        &place_between(
            wbox(10.0, 300.0),
            wbox(10.0, 100.0),
            vec![vline(&[("After", 10.0)], 100.0), vline(&[("Before", 10.0)], 300.0)],
            false,
        ),
        Doubt::Order,
    );
    // Below and to the right, no overlap side by side: another column.
    unplaced(
        &place_between(
            wbox(10.0, 100.0),
            wbox(600.0, 300.0),
            vec![vline(&[("Before", 10.0)], 100.0), vline(&[("After", 600.0)], 300.0)],
            false,
        ),
        Doubt::Column,
    );
    // Below and further left: a row read across into the next, unless the
    // token is tabular (a table's cells are no prose to read across).
    let across = || vec![vline(&[("Before", 600.0), ("rest", 660.0)], 100.0), vline(&[("After", 10.0)], 140.0)];
    let wrap = place_between(wbox(600.0, 100.0), wbox(10.0, 140.0), across(), false);
    assert_eq!(wrap.class, L::Region);
    assert_eq!(wrap.zone, [Rect { x: 650.0, y: 100.0, width: 60.0, height: 20.0 }]);
    unplaced(&place_between(wbox(600.0, 100.0), wbox(10.0, 140.0), across(), true), Doubt::Column);
    // More rows between them than the text has lines (one), plus one.
    let many: Vec<vision::Line> = (0..6).map(|i| vline(&[("w", 10.0)], 100.0 + 40.0 * f64::from(i))).collect();
    unplaced(&place_between(wbox(10.0, 100.0), wbox(10.0, 300.0), many, false), Doubt::Far);
    // As many rows as the text has lines, but more than a zone may hold.
    let tall = |n: usize| {
        let mut toks = vec![tok("Before", true, wbox(10.0, 100.0), None)];
        toks.extend((0..n).map(|_| tok("Lost", true, None, None)));
        toks.push(tok("After", true, wbox(10.0, 100.0 + 40.0 * (n + 1) as f64), None));
        let lines = (0..n + 2).map(|i| vline(&[("w", 10.0)], 100.0 + 40.0 * i as f64)).collect();
        let page = vision::Page { width: 1000, height: 1200, lines };
        locate::PageMap::new(&toks, Some(&page), None).place(1, &|_| true)
    };
    assert_eq!(tall(locate::MAX_ROWS).class, L::Region);
    unplaced(&tall(locate::MAX_ROWS + 1), Doubt::Far);
    // Further apart than the cap (a quarter of the page's height).
    unplaced(
        &place_between(
            wbox(10.0, 100.0),
            wbox(10.0, 1000.0),
            vec![vline(&[("Before", 10.0)], 100.0), vline(&[("After", 10.0)], 1000.0)],
            false,
        ),
        Doubt::Far,
    );
    // An anchor on one side only.
    unplaced(
        &place_between(wbox(10.0, 100.0), None, vec![vline(&[("Before", 10.0)], 100.0), vline(&[("Lost", 10.0)], 140.0)], false),
        Doubt::OneSide,
    );
    unplaced(
        &place_between(None, wbox(10.0, 140.0), vec![vline(&[("Lost", 10.0)], 100.0), vline(&[("After", 10.0)], 140.0)], false),
        Doubt::OneSide,
    );
}

#[test]
fn a_place_outside_the_image_is_shown_as_no_location() {
    use locate::{Class as L, Doubt, PageMap};
    // The last word of a line at the page's right edge; the token after it
    // on its line is estimated past the edge.
    let page = vision::Page { width: 300, height: 400, lines: vec![vline(&[("Edge", 250.0)], 100.0)] };
    let toks = vec![tok("Edge", true, wbox(250.0, 100.0), Some("Edge")), tok("Beyond", false, None, None)];
    let map = PageMap::new(&toks, Some(&page), None);
    assert_eq!(map.place(1, &|_| true).class, L::Line);
    let s = shown(&map, &fragment::groups(&toks), 1);
    assert_eq!((s.placed.class, s.placed.doubt), (L::Unplaced, Some(Doubt::Outside)));
    assert_eq!(s.drawn, []);
    // A word inside the image: drawn.
    let s = shown(&map, &fragment::groups(&toks), 0);
    assert_eq!(s.placed.class, L::Exact);
    assert_eq!(s.drawn, [Rect { x: 250.0, y: 100.0, width: 50.0, height: 20.0 }]);
}

#[test]
fn wrong_place_rulings_are_asked_again_only_where_the_place_changed() {
    // From this page's location rules on: never (the same rules).
    assert!(!place_changed(LOCATE_SCHEME, false, true, true));
    // Scheme 1 from a file: made on the first page (the reference's own
    // location); the place must differ from that one, whatever the earlier
    // rules gave.
    assert!(place_changed(1, false, true, true));
    assert!(place_changed(1, false, true, false));
    assert!(!place_changed(1, false, false, true));
    assert!(!place_changed(1, false, false, false));
    // Scheme 2, or scheme 1 made in this browser on a later page: the rules
    // of scheme 2.
    assert!(place_changed(2, false, false, true));
    assert!(!place_changed(2, false, true, false));
    assert!(place_changed(1, true, false, true));
    assert!(!place_changed(1, true, true, false));
}

#[test]
fn the_check_measures_each_method_on_the_anchors() {
    use locate::{Class as L, PageMap};
    let page = vision::Page {
        width: 1000,
        height: 1200,
        lines: vec![vline(&[("Pay", 10.0), ("the", 70.0), ("sum", 130.0), ("now", 190.0)], 100.0)],
    };
    let toks = vec![
        tok("Pay", true, wbox(10.0, 100.0), Some("Pay")),
        tok("the", false, wbox(70.0, 100.0), Some("the")),
        tok("sum", false, wbox(130.0, 100.0), Some("sum")),
        tok("now", false, wbox(190.0, 100.0), Some("now")),
    ];
    let c = locate::check(&PageMap::new(&toks, Some(&page), None));
    let one = c.rows[&("one", false, L::Found)];
    assert_eq!((one.n, one.crop_has, one.mark_exact), (4, 4, 4));
    let line_only = c.rows[&("one-nf", false, L::Line)];
    assert_eq!((line_only.n, line_only.crop_has), (4, 4));
    assert_eq!(line_only.mark_overlaps, 4);
    assert!(c.table().contains("crop%"));
}

#[test]
fn context_shows_the_tokens_row_with_its_cells_apart() {
    use locate::PageMap;
    // One reference line joining two cells of one row and a part of the
    // next row; one line before and after.
    let page = vision::Page {
        width: 1000,
        height: 1200,
        lines: vec![
            vline(&[("Head", 10.0)], 60.0),
            vline(&[("Name", 10.0)], 100.0),
            vline(&[("Paid", 400.0), ("100", 460.0)], 100.0),
            vline(&[("Later", 10.0)], 140.0),
            vline(&[("Tail", 10.0)], 180.0),
        ],
    };
    let toks = vec![
        tok("Head", true, wbox(10.0, 60.0), None),
        tok("Name", true, wbox(10.0, 100.0), None),
        tok("Paid", false, wbox(400.0, 100.0), None),
        tok("100", false, None, None),
        tok("Later", false, wbox(10.0, 140.0), None),
        tok("Tail", true, wbox(10.0, 180.0), None),
    ];
    let map = PageMap::new(&toks, Some(&page), None);
    let (ctx, note) = context::context(&toks, &map, 3, None);
    assert!(note.is_null());
    let lines = ctx.as_array().unwrap();
    let roles: Vec<&str> = lines.iter().map(|l| l["role"].as_str().unwrap()).collect();
    // The row the token is on; the line before it; its line's part on the
    // next row as the line after (never run together).
    assert_eq!(roles, ["prev", "own", "next"]);
    assert_eq!(lines[0]["cells"], json!([["Head"]]));
    assert_eq!(lines[1]["cells"], json!([["Name"], ["Paid", {"tok": "100"}]]));
    assert_eq!(lines[2]["cells"], json!([["Later"]]));
    // Without Vision's words: the reference lines as they are.
    let blind = PageMap::new(&toks, None, Some((1000.0, 1200.0)));
    let (ctx, _) = context::context(&toks, &blind, 3, None);
    assert_eq!(ctx[1]["cells"], json!([["Name", "Paid", {"tok": "100"}, "Later"]]));
    assert_eq!((ctx[0]["role"].as_str(), ctx[2]["cells"].clone()), (Some("prev"), json!([["Tail"]])));
    // Line order uncertain: only the token's own cell, and why.
    let mut unsure = toks.clone();
    unsure[3]["order_uncertain"] = json!(true);
    let (ctx, note) = context::context(&unsure, &map, 3, None);
    assert_eq!(ctx, json!([{"role": "own", "cells": [["Paid", {"tok": "100"}]]}]));
    assert!(note.as_str().unwrap().contains("order uncertain"));
}

#[test]
fn the_queue_puts_relocated_items_first_and_unlocatable_ones_last() {
    use locate::Class as L;
    let mut v = [
        (queue_group(L::Line, false, false, false), 0),
        (queue_group(L::Region, true, false, false), 1),
        (queue_group(L::Whole, false, true, false), 2),
        (queue_group(L::Exact, false, true, false), 3),
        (queue_group(L::Whole, true, false, false), 4),
        (queue_group(L::Found, true, false, false), 5),
        // Asked again: after the re-queued items, before the audit.
        (queue_group(L::Line, false, false, true), 6),
        (queue_group(L::Exact, true, true, true), 7),
        (queue_group(L::Whole, false, false, true), 8),
    ];
    v.sort_unstable();
    assert_eq!(v.iter().map(|x| x.1).collect::<Vec<_>>(), [3, 7, 6, 1, 5, 0, 2, 4, 8]);
}

#[test]
fn crops_are_scaled_but_stay_legible() {
    let s = SCALINGS[0];
    // A 300 dpi page: a line crop at the scaling's resolution, a very wide
    // one fitted to the width but not below the floor, a whole page at its
    // own resolution.
    assert!((crop_scale(1200, 300, 300.0, false, s) - 0.5).abs() < 1e-9);
    assert!((crop_scale(2550, 300, 300.0, false, s) - 0.5).abs() < 1e-9);
    assert!((crop_scale(4000, 300, 300.0, false, s) - 1500.0 / 4000.0).abs() < 1e-9);
    assert!((crop_scale(9000, 300, 300.0, false, s) - MIN_DPI / 300.0).abs() < 1e-9);
    assert!((crop_scale(2550, 3300, 300.0, true, s) - s.whole_dpi / 300.0).abs() < 1e-9);
    // Never enlarged: a 100 dpi page is shown as it is.
    assert!((crop_scale(800, 200, 100.0, false, s) - 1.0).abs() < 1e-9);
    for s in SCALINGS {
        assert!(s.crop_dpi >= MIN_DPI && s.whole_dpi >= MIN_DPI);
        assert!(crop_scale(5000, 5000, 600.0, false, s) * 600.0 >= MIN_DPI - 1e-9);
    }
}

#[test]
fn context_gives_the_line_around_the_token_and_one_line_either_side() {
    let toks = vec![
        json!({"text": "Head", "in_text": true, "line_start": true}),
        json!({"text": "Pay", "in_text": true, "line_start": true}),
        json!({"text": "100", "in_text": true, "line_start": false}),
        json!({"text": null, "in_text": false, "line_start": false, "cands": [{"text": "xx"}]}),
        json!({"text": "now", "in_text": true, "line_start": false}),
        json!({"text": "Next", "in_text": true, "line_start": true}),
        json!({"text": "Last", "in_text": true, "line_start": true}),
    ];
    let map = locate::PageMap::new(&toks, None, Some((100.0, 100.0)));
    let (c, _) = context::context(&toks, &map, 2, None);
    assert_eq!(
        c,
        json!([{"role": "prev", "cells": [["Head"]]}, {"role": "own", "cells": [["Pay", {"tok": "100"}, "now"]]},
               {"role": "next", "cells": [["Next"]]}])
    );
    // A token not in the text is shown in its place; others not in the text
    // are left out.
    let (c, _) = context::context(&toks, &map, 3, None);
    assert_eq!(c[1]["cells"], json!([["Pay", "100", {"tok": "xx"}, "now"]]));
    let (c, _) = context::context(&toks, &map, 0, None);
    assert_eq!((c[0]["role"].as_str(), c[1]["cells"].clone()), (Some("own"), json!([["Pay", "100", "now"]])));
}

/// A reference of one page "p" whose tokens are placed in every class: an
/// anchor, a token on its line, one between lines, and on page "q" (no
/// anchor) one that cannot be located. Buckets: two dispute, one audit.
fn placed_reference(tag: &str) -> PathBuf {
    let dir = crate::testutil::temp_root(tag);
    std::fs::create_dir_all(&dir).unwrap();
    let t = |sig: char, text: &str, starts: bool, anchor: Option<[f64; 4]>, bucket: &str| {
        let mut v = tok(text, starts, anchor, None);
        v["sig"] = json!(sig.to_string().repeat(32));
        v["sig_n"] = json!(1);
        v["bucket"] = json!(bucket);
        v["class"] = json!(if bucket.starts_with("audit") { "settled" } else { "disputed" });
        v["win_key"] = json!(format!("t:{text}"));
        v["cands"] =
            json!([{"val": "text", "text": text, "readers": ["opus"]}, {"val": "nothing", "text": null, "readers": ["sol"]}]);
        v
    };
    let p = [
        t('a', "Anchor", true, wbox(10.0, 100.0), "words"),
        t('b', "Online", false, None, "words"),
        t('c', "Between", true, None, "audit_settled_words"),
        t('d', "Below", true, wbox(10.0, 180.0), "single"),
    ];
    let q = [t('e', "Lost", true, None, "words")];
    let lines = |ts: &[Value]| ts.iter().map(|t| t.to_string() + "\n").collect::<String>();
    write_private(&dir.join("p.tokens.jsonl"), lines(&p).as_bytes()).unwrap();
    write_private(&dir.join("q.tokens.jsonl"), lines(&q).as_bytes()).unwrap();
    write_private(&dir.join("summary.tsv"), b"page_id\ttokens\np\t4\nq\t1\n").unwrap();
    write_private(&dir.join("generation.json"), json!({"generation": "a".repeat(64)}).to_string().as_bytes()).unwrap();
    dir
}

fn prior_file(frame: &Frame, rulings: &[Value]) -> Rulings {
    parse_rulings(&json!({"format": FORMAT, "generation": "a".repeat(64), "review_id": frame.review_id(),
        "frame": frame.to_json(), "rulings": rulings}))
    .unwrap()
}

fn prior_rule(sig: char, page: &str, cands: &[&str], action: &str) -> Value {
    json!({"page": page, "sig": sig.to_string().repeat(32), "sig_n": 1, "cands": cands, "action": action})
}

/// Page "p" of [`placed_reference`]: a white image and Vision's lines.
fn placed_page(dir: &Path) -> (PathBuf, vision::Page) {
    let png = dir.join("p.png");
    let blank = scand::imageio::RgbaImage::new(1000, 1200, vec![255; 1000 * 1200 * 4]).unwrap();
    std::fs::write(&png, blank.into_png_scaled(1000, 1200).unwrap()).unwrap();
    let page = vision::Page {
        width: 1000,
        height: 1200,
        lines: vec![
            vline(&[("Anchor", 10.0), ("Online", 70.0)], 100.0),
            vline(&[("Between", 10.0)], 140.0),
            vline(&[("Below", 10.0)], 180.0),
        ],
    };
    (png, page)
}

#[test]
fn prior_rulings_open_as_done_and_wrong_place_ones_come_first_when_located() {
    let dir = placed_reference("review-prior");
    let (png, page) = placed_page(&dir);
    let image_of = move |id: &str| (id == "p").then(|| (png.clone(), 100.0));
    let geo_of = move |id: &str| (id == "p").then(|| page.clone());
    let build = |dir: &Path, _: ImageOf<'_>, _: GeoOf<'_>, opts: &ReviewOptions| build(dir, &image_of, &geo_of, opts);
    let opts = ReviewOptions::default();
    let base = build(&dir, &|_| None, &|_| None, &opts).unwrap();
    let frame = base.frame.clone().unwrap();
    let ids = |b: &Built| -> Vec<String> {
        let d = data_of(&b.html);
        d["items"].as_array().unwrap().iter().map(|i| i["sig"].as_str().unwrap()[..1].to_owned()).collect()
    };
    // Without rulings: the audit item first, the dispute items, the item that
    // cannot be located last.
    assert_eq!(ids(&base), ["c", "a", "b", "d", "e"]);
    // The one item with no location and no answer is set aside by the page;
    // the page's data holds no ruling for it.
    assert_eq!(base.set_aside, 1);
    assert!(data_of(&base.html)["items"].as_array().unwrap().iter().all(|i| i["prior"].is_null()));
    let cands = ["nothing", "t:Online"];
    let mut choose = prior_rule('a', "p", &["nothing", "t:Anchor"], "choose");
    choose["choice"] = json!("t:Anchor");
    let rulings = [
        choose,
        // Marked "wrong place shown" before, and located now (on a line).
        prior_rule('b', "p", &cands, "wrong_place"),
        // Marked so too, and still not located: not re-queued.
        prior_rule('e', "q", &["nothing", "t:Lost"], "wrong_place"),
        // Its candidates differ now: stale, kept as it was.
        prior_rule('d', "p", &["t:Other"], "skip"),
        // For no item of this page: kept as it was.
        prior_rule('f', "p", &["t:Gone"], "absent"),
    ];
    let with = ReviewOptions { prior: Some(prior_file(&frame, &rulings)), ..ReviewOptions::default() };
    let built = build(&dir, &|_| None, &|_| None, &with).unwrap();
    assert_eq!(built.frame, base.frame, "rulings do not change the draw");
    assert_eq!(ids(&built), ["b", "c", "a", "d", "e"]);
    assert_eq!((built.prior_attached, built.prior_stale, built.prior_outside, built.requeued), (3, 1, 1, 1));
    // Its ruling ("wrong place shown") keeps it out of the set-aside items.
    assert_eq!(built.set_aside, 0);
    assert_eq!(built.prior_place.get(&locate::Class::Line), Some(&1));
    assert_eq!(built.prior_place.get(&locate::Class::Whole), Some(&1));
    let d = data_of(&built.html);
    let items = d["items"].as_array().unwrap();
    assert_eq!(items[0]["requeue"], true);
    assert_eq!(items[0]["prior"], json!({"action": "wrong_place"}));
    // Re-queued at another place than the first page's, with its word drawn.
    assert_eq!((items[0]["locatable"].clone(), items[0]["moved_first"].clone()), (json!(true), json!(true)));
    assert!(items[0]["mark"].is_array(), "{}", items[0]);
    // Between lines: a dashed zone drawn, both anchors.
    assert_eq!(items[1]["rank"], 3);
    assert!(!items[1]["zone"].as_array().unwrap().is_empty() && items[1]["anchors"].as_array().unwrap().len() == 2);
    assert_eq!(items[2]["prior"], json!({"action": "choose", "choice": "t:Anchor"}));
    assert_eq!((items[4]["requeue"].clone(), items[4]["rank"].clone()), (json!(false), json!(4)));
    // Every prior ruling is on the page: attached to its item or carried for
    // the export as it was.
    let carried: Vec<&str> = d["carry"].as_array().unwrap().iter().map(|r| &r["sig"].as_str().unwrap()[..1]).collect();
    assert_eq!(carried, ["d", "f"]);
    assert_eq!(d["carry"][1], json!({"page": "p", "sig": "f".repeat(32), "sig_n": 1, "cands": ["t:Gone"], "action": "absent"}));
    // Rulings of another draw or generation are refused.
    let mut other = prior_file(&frame, &rulings);
    other.review_id = Some("0".repeat(16));
    assert!(build(&dir, &|_| None, &|_| None, &ReviewOptions { prior: Some(other), ..ReviewOptions::default() }).is_err());
    let mut old = prior_file(&frame, &rulings);
    old.generation = "b".repeat(64);
    assert!(build(&dir, &|_| None, &|_| None, &ReviewOptions { prior: Some(old), ..ReviewOptions::default() }).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_outline_check_finds_every_claimed_place_drawn() {
    use locate::Class as L;
    let dir = placed_reference("review-outline");
    let (_, page) = placed_page(&dir);
    let c = shown_check(&dir, &move |id: &str| (id == "p").then(|| page.clone())).unwrap();
    assert_eq!((c.pages, c.unsized_pages, c.violations()), (1, 1, 0));
    let n = |k: L| c.classes.get(&k).copied().unwrap_or_default();
    assert_eq!((n(L::Exact), n(L::Line), n(L::Region)), ([2, 2, 0], [1, 1, 0], [1, 1, 0]));
    assert_eq!(c.apart.iter().sum::<usize>(), 1);
    assert!(c.table().contains("violations in all: 0"));
    // A page whose image is narrower than its words: the place found lies
    // outside it, and the page says it has no reliable location.
    let narrow = vision::Page { width: 5, height: 1200, lines: Vec::new() };
    let c = shown_check(&dir, &move |id: &str| (id == "p").then(|| narrow.clone())).unwrap();
    assert_eq!(c.violations(), 0);
    assert!(c.classes.iter().all(|(k, v)| !k.located() || v[1] == v[0]), "{c:?}");
    assert_eq!(c.doubts.get("outside the image"), Some(&3), "{c:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

fn data_of(html: &str) -> Value {
    let tag = "<script id=\"data\" type=\"application/json\">";
    let start = html.find(tag).unwrap() + tag.len();
    let end = start + html[start..].find("</script>").unwrap();
    serde_json::from_str(&html[start..end]).unwrap()
}

#[test]
fn readers_are_measured_against_the_rulings() {
    let dir = placed_reference("review-readers");
    let frame = build(&dir, &|_| None, &|_| None, &ReviewOptions::default()).unwrap().frame.unwrap();
    let mut a = prior_rule('a', "p", &["nothing", "t:Anchor"], "choose");
    a["choice"] = json!("t:Anchor");
    let mut b = prior_rule('b', "p", &["nothing", "t:Online"], "other");
    b["text"] = json!("Typed");
    let rulings =
        [a, b, prior_rule('e', "q", &["nothing", "t:Lost"], "absent"), prior_rule('c', "p", &["nothing", "t:Between"], "absent")];
    let f = dir.join("rulings.json");
    let v = json!({"format": FORMAT, "generation": "a".repeat(64), "review_id": frame.review_id(), "frame": frame.to_json(), "rulings": rulings});
    std::fs::write(&f, v.to_string()).unwrap();
    let r = rulings_report(&dir, &f).unwrap();
    let w = &r.buckets[&Bucket::Words];
    // Words: "Anchor" (opus right), "Typed" (no reader), "nothing" (sol
    // right); the audit item is left out.
    assert_eq!((w.answered, w.winner, w.no_reader, r.audit), (3, 1, 1, 1));
    let opus = crate::report::READERS.iter().position(|x| *x == "opus").unwrap();
    let sol = crate::report::READERS.iter().position(|x| *x == "sol").unwrap();
    assert_eq!((w.readers[opus], w.readers[sol]), ((1, 3), (1, 3)));
    let table = r.table();
    assert!(table.contains("matched no reader") && !table.contains("Anchor") && !table.contains("Typed"));
    let _ = std::fs::remove_dir_all(&dir);
}

fn file(rulings: &Value) -> Value {
    json!({"format": FORMAT, "generation": "a".repeat(64), "rulings": rulings})
}

fn one(action: &str) -> Value {
    json!({"page": "p", "sig": "b".repeat(32), "sig_n": 1, "cands": ["t:x", "nothing"], "action": action})
}

#[test]
fn malformed_rulings_are_refused_whole() {
    let mut choose = one("choose");
    choose["choice"] = json!("t:x");
    assert_eq!(parse_rulings(&file(&json!([choose.clone(), choose.clone()]))).unwrap().rulings.len(), 1);
    let mut other = choose.clone();
    other["choice"] = json!("nothing");
    assert!(parse_rulings(&file(&json!([choose.clone(), other]))).unwrap_err().contains("says otherwise"));
    let mut no_nothing = choose.clone();
    no_nothing["cands"] = json!(["t:x", "t:y"]);
    no_nothing["choice"] = json!("nothing");
    assert!(parse_rulings(&file(&json!([no_nothing]))).is_err());
    assert_eq!(parse_rulings(&file(&json!([one("absent")]))).unwrap().rulings[0].action, Action::Absent);
    for bad in [
        json!({"page": "p"}),
        json!(1),
        {
            let mut x = choose.clone();
            x["col"] = json!(3);
            x
        },
        {
            let mut x = choose.clone();
            x["cands"] = json!([1]);
            x
        },
        {
            let mut x = choose.clone();
            x["page"] = json!("../etc");
            x
        },
        {
            let mut x = choose.clone();
            x["sig"] = json!("zz");
            x
        },
        {
            let mut x = one("other");
            x["text"] = json!("   ");
            x
        },
        {
            let mut x = one("skip");
            x["choice"] = json!("t:x");
            x
        },
        {
            let mut x = choose.clone();
            x["cands"] = json!(["t:x", "t:x"]);
            x
        },
        {
            let mut x = choose.clone();
            x["bucket"] = json!("no such bucket");
            x
        },
    ] {
        assert!(parse_rulings(&file(&json!([choose.clone(), bad.clone()]))).is_err(), "{bad}");
    }
    assert!(parse_rulings(&json!({"format": "panel-rulings/2", "rulings": []})).is_err());
    assert!(parse_rulings(&json!({"format": FORMAT, "generation": "a".repeat(64), "rulings": {}})).is_err());
}

#[test]
fn a_stored_null_bucket_differs_from_a_missing_one() {
    assert_eq!(stored_bucket(&json!({"bucket": null})), Ok(None));
    assert_eq!(stored_bucket(&json!({"bucket": "words"})), Ok(Some(Bucket::Words)));
    assert!(stored_bucket(&json!({"class": "disputed"})).unwrap_err().contains("consensus"));
}

/// A reference folder of one page "p": token 0 unique, tokens 1 and 2 two
/// occurrences of one signature base.
fn reference(tag: &str, generation: &str) -> PathBuf {
    let dir = crate::testutil::temp_root(tag);
    let tok = |sig: char, n: usize, text: &str| {
        json!({"sig": sig.to_string().repeat(32), "sig_n": n, "class": "disputed", "kind": "word", "text": text, "winner": "text",
               "in_text": true, "line_start": false, "bucket": "presence", "win_key": format!("t:{text}"),
               "cands": [{"val": "text", "text": text, "readers": ["vision"]}, {"val": "nothing", "text": null, "readers": ["opus"]}]})
    };
    let lines = [tok('a', 1, "one"), tok('b', 2, "two"), tok('c', 2, "two")].map(|t| t.to_string()).join("\n");
    write_private(&dir.join("p.tokens.jsonl"), lines.as_bytes()).unwrap();
    write_private(&dir.join("p.txt"), b"one two two\n").unwrap();
    write_private(&dir.join("summary.tsv"), b"page_id\ttokens\tdisputed\truled\np\t3\t3\t0\n").unwrap();
    write_private(&dir.join("generation.json"), json!({"generation": generation}).to_string().as_bytes()).unwrap();
    dir
}

fn rule(gen_id: &str, sig: char, n: usize, cands: &[&str]) -> Value {
    json!({"format": FORMAT, "generation": gen_id, "rulings": [
        {"page": "p", "sig": sig.to_string().repeat(32), "sig_n": n, "cands": cands, "action": "choose", "choice": "nothing"}
    ]})
}

fn apply(dir: &Path, v: &Value) -> Result<Applied, String> {
    let f = dir.join("rulings.json");
    std::fs::write(&f, v.to_string()).unwrap();
    apply_rulings(dir, &f)
}

#[test]
fn rulings_bind_to_occurrences_not_columns() {
    let (now, then) = ("e".repeat(64), "f".repeat(64));
    let dir = reference("rulings-bind", &now);
    let a = apply(&dir, &rule(&now, 'b', 2, &["t:two", "nothing"])).unwrap();
    assert_eq!((a.applied, a.stale, a.rebound), (1, 0, 0));
    let toks = load_tokens(&dir, "p").unwrap();
    assert_eq!((toks[1]["class"].as_str(), toks[2]["class"].as_str()), (Some("ruled"), Some("disputed")));
    // The bucket and the winner stay as built.
    assert_eq!((toks[1]["bucket"].as_str(), toks[1]["win_key"].as_str()), (Some("presence"), Some("t:two")));
    assert_eq!(std::fs::read_to_string(dir.join("p.txt")).unwrap(), "one two\n");
    let before = std::fs::metadata(dir.join("p.tokens.jsonl")).unwrap().modified().unwrap();
    let a = apply(&dir, &rule(&now, 'b', 2, &["nothing", "t:two"])).unwrap();
    assert_eq!((a.applied, a.unchanged, a.pages), (0, 1, 0));
    assert_eq!(std::fs::metadata(dir.join("p.tokens.jsonl")).unwrap().modified().unwrap(), before);
    let a = apply(&dir, &rule(&then, 'c', 2, &["t:two", "nothing"])).unwrap();
    assert_eq!((a.applied, a.stale), (0, 1));
    let a = apply(&dir, &rule(&then, 'a', 1, &["t:one", "nothing"])).unwrap();
    assert_eq!((a.applied, a.rebound, a.stale), (1, 1, 0));
    let a = apply(&dir, &rule(&now, 'c', 2, &["t:too", "nothing"])).unwrap();
    assert_eq!((a.applied, a.stale), (0, 1));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_failing_file_or_write_changes_nothing() {
    let now = "e".repeat(64);
    let dir = reference("rulings-fail", &now);
    let tokens = std::fs::read(dir.join("p.tokens.jsonl")).unwrap();
    let mut v = rule(&now, 'a', 1, &["t:one", "nothing"]);
    v["rulings"].as_array_mut().unwrap().push(json!({"page": "p", "sig": "b".repeat(32), "sig_n": 2,
        "cands": ["t:two", "nothing"], "action": "choose", "choice": "t:other"}));
    assert!(apply(&dir, &v).unwrap_err().contains("nothing applied"));
    assert_eq!(std::fs::read(dir.join("p.tokens.jsonl")).unwrap(), tokens);
    std::fs::remove_file(dir.join("summary.tsv")).unwrap();
    assert!(apply(&dir, &rule(&now, 'a', 1, &["t:one", "nothing"])).is_err());
    assert_eq!(std::fs::read(dir.join("p.tokens.jsonl")).unwrap(), tokens);
    let leftovers =
        std::fs::read_dir(&dir).unwrap().filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().ends_with(".part")).count();
    assert_eq!(leftovers, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A reference of one page "p" with `n` amount tokens whose winner is
/// "nothing" (bucket `key`), as the review probe built it.
fn amounts_reference(tag: &str, n: usize, key: &str) -> PathBuf {
    let dir = crate::testutil::temp_root(tag);
    std::fs::create_dir_all(&dir).unwrap();
    let mut toks = String::new();
    for i in 0..n {
        let t = json!({"col": i, "sig": format!("{i:032x}"), "sig_n": 1, "winner": "nothing", "text": null, "class": "disputed",
            "kind": "digits", "win_kind": "digits", "presence": true, "line_start": true, "in_text": false,
            "bucket": key, "win_key": "nothing",
            "cands": [{"val": "nothing", "text": null, "readers": ["vision"]}, {"val": "text", "text": "$10.00", "readers": ["ovis"]},
                      {"val": "text", "text": "$20.00", "readers": ["sol"]}]});
        let _ = writeln!(toks, "{t}");
    }
    write_private(&dir.join("p.tokens.jsonl"), toks.as_bytes()).unwrap();
    write_private(&dir.join("summary.tsv"), b"page_id\ttokens\tdisputed\truled\taccepted\np\t0\t0\t0\t0\n").unwrap();
    write_private(&dir.join("generation.json"), json!({"generation": "a".repeat(64)}).to_string().as_bytes()).unwrap();
    dir
}

/// A rulings file for the review built from `dir`: `rule(k)` gives the
/// action of the k-th drawn item (`None`: no ruling).
fn rulings_for(dir: &Path, generation: &str, rule: impl Fn(usize) -> Option<Value>) -> (PathBuf, Frame) {
    let built = build(dir, &|_| None, &|_| None, &ReviewOptions::default()).unwrap();
    let frame = built.frame.unwrap();
    let mut list = Vec::new();
    let mut k = 0;
    for b in &frame.buckets {
        for (page, sig) in &b.drawn {
            if let Some(mut r) = rule(k) {
                r["page"] = json!(page);
                r["sig"] = json!(sig);
                r["sig_n"] = json!(1);
                r["cands"] = json!(["nothing", "t:$10.00", "t:$20.00"]);
                list.push(r);
            }
            k += 1;
        }
    }
    let f = dir.join("rulings.json");
    let v = json!({"format": FORMAT, "generation": generation, "review_id": frame.review_id(), "frame": frame.to_json(), "rulings": list});
    std::fs::write(&f, v.to_string()).unwrap();
    (f, frame)
}

#[test]
fn estimates_count_unanswered_items_against_the_bucket() {
    // Regression (review probe): 189 drawn items answered right and the
    // rest skipped made a bucket "acceptable" by its answered items alone.
    let dir = amounts_reference("estimate-unanswered", 592, "amount_digits");
    let (f, frame) = rulings_for(&dir, &"a".repeat(64), |k| {
        Some(if k < 189 { json!({"action": "choose", "choice": "nothing"}) } else { json!({"action": "skip"}) })
    });
    assert_eq!(frame.buckets.iter().find(|b| b.bucket == Bucket::AmountDigits).unwrap().drawn.len(), 200);
    let e = estimate(&dir, &f).unwrap();
    let b = &e.buckets[&Bucket::AmountDigits];
    assert_eq!((b.population, b.drawn, b.right, b.skipped, b.untouched), (592, 200, 189, 11, 0));
    assert!(!b.eligible() && !b.acceptable());
    // Items the review page set aside for lack of a location have no ruling:
    // untouched, which the table says.
    assert!(e.table().contains("sets aside") && e.table().contains("no reliable location"));
    assert!(b.rate_lower() < 0.95, "{}", b.rate_lower());
    assert!(accept(&dir, &f, "amount_digits").unwrap_err().contains("answered"));
    assert!(e.table().contains("not elig."));
    // Answered in full and right: acceptable, and accepted.
    let (f, _) = rulings_for(&dir, &"a".repeat(64), |_| Some(json!({"action": "choose", "choice": "nothing"})));
    let b = estimate(&dir, &f).unwrap().buckets[&Bucket::AmountDigits].clone();
    assert!(b.eligible() && b.acceptable(), "{b:?} {}", b.rate_lower());
    let a = accept(&dir, &f, "amount_digits").unwrap();
    assert_eq!((a.tokens, a.ruled, a.pages), (592, 0, 1));
    let toks = load_tokens(&dir, "p").unwrap();
    assert!(toks.iter().all(|t| t["class"] == "accepted_by_sample" && t["class_before"] == "disputed" && t["in_text"] == false));
    assert!(std::fs::read_to_string(dir.join("summary.tsv")).unwrap().ends_with("p\t0\t0\t0\t592\n"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A page "p" of invented text: a table (a header row and two value rows,
/// each cell its own Vision line), its first value row's date cut in two by
/// readers A and read as one token by readers B (a fragment group, bucket
/// dates), the row's amount with rebuilt-row support (amount_digits), and a
/// prose line with a word only one reader has (presence).
fn mixed_reference(tag: &str) -> (PathBuf, vision::Page) {
    const A: &[&str] = &["opus", "sol", "sonnet", "haiku"];
    const B: &[&str] = &["vision", "ovis"];
    let dir = crate::testutil::temp_root(tag);
    std::fs::create_dir_all(&dir).unwrap();
    let page = vision::Page {
        width: 1000,
        height: 1200,
        lines: vec![
            vline(&[("Date", 10.0)], 60.0),
            vline(&[("Amount", 300.0)], 60.0),
            vline(&[("12/15/16", 10.0)], 100.0),
            vline(&[("40.00", 300.0)], 100.0),
            vline(&[("1/2/17", 10.0)], 140.0),
            vline(&[("50.00", 300.0)], 140.0),
            vline(&[("Note", 10.0), ("Paid", 70.0), ("here", 130.0)], 300.0),
        ],
    };
    let t =
        |sig: char, text: &str, starts: bool, anchor: Option<[f64; 4]>, bucket: Option<&str>, cands: Value, joined: &[&str]| {
            json!({"sig": sig.to_string().repeat(32), "sig_n": 1, "text": text, "in_text": true, "line_start": starts,
               "loc": if anchor.is_some() { "precise" } else { "unknown" }, "box": anchor, "bucket": bucket,
               "class": if bucket.is_some() { "disputed" } else { "settled" }, "win_key": format!("t:{text}"),
               "cands": cands, "joined": joined})
        };
    let all = ["opus", "sol", "sonnet", "haiku", "vision", "ovis"];
    let plain = |text: &str| json!([{"val": "text", "text": text, "readers": all}]);
    let toks = [
        t('0', "Date", true, wbox(10.0, 60.0), None, plain("Date"), &[]),
        t('1', "Amount", false, wbox(300.0, 60.0), None, plain("Amount"), &[]),
        t(
            '2',
            "12/",
            true,
            None,
            Some("dates"),
            json!([{"val": "text", "text": "12/", "readers": A}, {"val": "text", "text": "12/15/16", "readers": B}]),
            B,
        ),
        t(
            '3',
            "15/16",
            false,
            None,
            Some("dates"),
            json!([{"val": "text", "text": "15/16", "readers": A}, {"val": "nothing", "text": null, "readers": B}]),
            B,
        ),
        {
            let mut x = t(
                '4',
                "40.00",
                false,
                wbox(300.0, 100.0),
                Some("amount_digits"),
                json!([{"val": "text", "text": "40.00", "readers": A}, {"val": "text", "text": "40.08", "readers": B}]),
                &[],
            );
            x["rebuilt_support"] = json!(true);
            x
        },
        t('5', "1/2/17", true, wbox(10.0, 140.0), None, plain("1/2/17"), &[]),
        t('6', "50.00", false, wbox(300.0, 140.0), None, plain("50.00"), &[]),
        t('7', "Note", true, wbox(10.0, 300.0), None, plain("Note"), &[]),
        t(
            '8',
            "Paid",
            false,
            None,
            Some("presence"),
            json!([{"val": "text", "text": "Paid", "readers": ["opus"]}, {"val": "nothing", "text": null, "readers": ["sol"]}]),
            &[],
        ),
        t('9', "here", false, wbox(130.0, 300.0), None, plain("here"), &[]),
    ];
    let lines: String = toks.iter().map(|t| t.to_string() + "\n").collect();
    write_private(&dir.join("p.tokens.jsonl"), lines.as_bytes()).unwrap();
    write_private(&dir.join("summary.tsv"), b"page_id\ttokens\np\t10\n").unwrap();
    write_private(&dir.join("generation.json"), json!({"generation": "a".repeat(64)}).to_string().as_bytes()).unwrap();
    (dir, page)
}

#[test]
fn presence_fragments_and_tables_are_asked_their_own_question() {
    let (dir, page) = mixed_reference("review-mixed");
    let geo = move |_: &str| Some(page.clone());
    let base = build(&dir, &|_| None, &geo, &ReviewOptions::default()).unwrap();
    let frame = base.frame.clone().unwrap();
    let sig = |c: char| c.to_string().repeat(32);
    let rule = |c: char, cands: &[&str], action: &str, extra: Value| {
        let mut r = json!({"page": "p", "sig": sig(c), "sig_n": 1, "cands": cands, "action": action});
        for (k, v) in extra.as_object().unwrap() {
            r[k] = v.clone();
        }
        r
    };
    let dates2 = ["t:12/", "t:12/15/16"];
    let dates3 = ["nothing", "t:15/16"];
    let rulings = json!([
        // Earlier pages (scheme 1): the whole date chosen at its first part
        // (cut only), the presence word not there, the amount right.
        rule('2', &dates2, "choose", json!({"choice": "t:12/15/16"})),
        rule('8', &["nothing", "t:Paid"], "absent", json!({})),
        rule('4', &["t:40.00", "t:40.08"], "choose", json!({"choice": "t:40.00"})),
        // This page: the whole date as one token, for its second part.
        rule('3', &dates3, "choose", json!({"choice": "t:15/16", "scheme": 2, "whole": "12/15/16"})),
    ]);
    let superseded = json!([rule('3', &dates3, "skip", json!({}))]);
    let v = json!({"format": FORMAT, "generation": "a".repeat(64), "review_id": frame.review_id(), "frame": frame.to_json(),
                   "rulings": rulings, "superseded": superseded});
    let prior = parse_rulings(&v).unwrap();
    assert_eq!((prior.rulings.len(), prior.superseded.len(), prior.rulings[3].scheme), (4, 1, 2));
    let with = ReviewOptions { prior: Some(prior), ..ReviewOptions::default() };
    let built = build(&dir, &|_| None, &geo, &with).unwrap();
    assert_eq!(built.frame, base.frame);
    assert_eq!((built.reopened, built.superseded, built.prior_attached), (2, 1, 4));
    let d = data_of(&built.html);
    let items = d["items"].as_array().unwrap();
    let by = |c: char| items.iter().find(|i| i["sig"] == sig(c)).unwrap();
    // Asked again first (in the draw's order), then the disputes.
    let order: Vec<&str> = items.iter().map(|i| &i["sig"].as_str().unwrap()[..1]).collect();
    assert_eq!(order, ["2", "8", "4", "3"]);
    assert_eq!(built.groups, [0, 2, 0, 2, 0]);
    assert_eq!(
        (by('2')["reopen"].clone(), by('3')["reopen"].clone(), by('4')["reopen"].clone()),
        (json!(true), json!(false), json!(false))
    );
    // The file's rulings ride along as the file has them, for an export
    // that changes nothing.
    assert_eq!(d["superseded"], superseded);
    assert_eq!(by('3')["prior_raw"], v["rulings"][3]);
    // What can be asked again follows the bucket and the group, not the
    // ruling: the browser opens an imported scheme-1 answer too.
    assert_eq!(
        (by('3')["reopenable"].clone(), by('4')["reopenable"].clone(), by('8')["reopenable"].clone()),
        (json!(true), json!(false), json!(true))
    );
    // The date: the whole value asked, each reading with its answer for the
    // item's own token.
    let f = &by('2')["frag"];
    assert_eq!(
        (by('2')["q"].as_str(), f["ref"].as_str(), f["at"].as_u64(), f["n"].as_u64()),
        (Some("frag"), Some("12/ 15/16"), Some(0), Some(2))
    );
    assert_eq!(f["cands"][0]["act"], json!({"action": "choose", "choice": "t:12/", "whole": "12/ 15/16"}));
    assert_eq!(f["cands"][1]["act"], json!({"action": "choose", "choice": "t:12/", "whole": "12/15/16"}));
    assert_eq!(by('3')["frag"]["at"], 1);
    // The presence word: its question, its located neighbours named.
    assert_eq!((by('8')["q"].as_str(), by('8')["near"].clone()), (Some("presence"), json!(["Note", "here"])));
    // The amount: a table item, its row as on the page and its header; no
    // reference-order context.
    let a = by('4');
    assert_eq!((a["q"].as_str(), a["table"].clone(), a["ctx"].clone()), (Some("dispute"), json!(true), Value::Null));
    assert_eq!(a["row"], json!({"cells": ["12/15/16", "40.00"], "at": 1, "header": "Amount"}));
    assert!(a["table_why"].as_array().unwrap().iter().any(|w| w == "rebuilt-row support"));
    assert!(a["table_why"].as_array().unwrap().iter().any(|w| w == "grid of aligned cells"));
    assert_eq!(by('8')["table"], false);
    let c = &built.items_by_bucket;
    assert_eq!((c[&Bucket::Dates].fragments, c[&Bucket::Dates].reopened, c[&Bucket::Dates].kept), (2, 1, 1));
    assert_eq!((c[&Bucket::AmountDigits].tabular, c[&Bucket::AmountDigits].rows, c[&Bucket::AmountDigits].headers), (1, 1, 1));
    assert_eq!((c[&Bucket::Presence].open, c[&Bucket::Presence].done), (1, 0));

    // Estimates: the earlier answers asked again are to re-answer; the whole
    // date cut otherwise than the reference is a cut difference.
    let file = dir.join("rulings.json");
    std::fs::write(&file, v.to_string()).unwrap();
    let e = estimate(&dir, &file).unwrap();
    let dates = &e.buckets[&Bucket::Dates];
    assert_eq!((dates.drawn, dates.right, dates.wrong, dates.cut, dates.reanswer, dates.answered()), (2, 0, 0, 1, 1, 1));
    let pres = &e.buckets[&Bucket::Presence];
    assert_eq!((pres.reanswer, pres.wrong, pres.answered()), (1, 0, 0));
    assert_eq!(e.buckets[&Bucket::AmountDigits].right, 1);
    let table = e.table();
    assert!(table.contains("re-ans.") && table.contains("differs only in where the value is cut: 1"));
    let r = rulings_report(&dir, &file).unwrap();
    assert_eq!((r.reanswer, r.buckets[&Bucket::Dates].answered, r.buckets[&Bucket::Dates].cut), (2, 1, 1));
    // The earlier "winner wrong" answers: the date's is cut only.
    assert_eq!((r.earlier[&Bucket::Dates], r.earlier[&Bucket::Presence]), ((1, 1), (1, 0)));
    assert!(r.table().contains("cut only"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn schemes_and_whole_values_are_checked() {
    let mut choose = one("choose");
    choose["choice"] = json!("t:x");
    let mut s2 = choose.clone();
    s2["scheme"] = json!(SCHEME);
    s2["whole"] = json!("x y");
    let r = parse_rulings(&file(&json!([s2.clone()]))).unwrap();
    assert_eq!((r.rulings[0].scheme, r.rulings[0].whole.as_deref()), (SCHEME, Some("x y")));
    assert_eq!(parse_rulings(&file(&json!([choose.clone()]))).unwrap().rulings[0].scheme, 1);
    for (k, bad) in
        [("scheme", json!(0)), ("scheme", json!(SCHEME + 1)), ("scheme", json!("2")), ("whole", json!("  ")), ("whole", json!(3))]
    {
        let mut x = choose.clone();
        x[k] = bad.clone();
        assert!(parse_rulings(&file(&json!([x]))).is_err(), "{k}: {bad}");
    }
    // Superseded rulings: checked as rulings, kept apart.
    let mut f = file(&json!([s2]));
    f["superseded"] = json!([choose.clone(), choose]);
    assert_eq!(parse_rulings(&f).unwrap().superseded.len(), 2);
    f["superseded"] = json!([{"page": "p"}]);
    assert!(parse_rulings(&f).is_err());
    f["superseded"] = json!({});
    assert!(parse_rulings(&f).is_err());
}

#[test]
fn wrong_place_is_its_own_answer() {
    let mut x = one("wrong_place");
    assert_eq!(parse_rulings(&file(&json!([x.clone()]))).unwrap().rulings[0].action, Action::WrongPlace);
    x["choice"] = json!("t:x");
    assert!(parse_rulings(&file(&json!([x]))).is_err());
    // Counted apart: not right, not wrong, not answered; the bucket is then
    // not eligible, and nothing is applied for it.
    let dir = amounts_reference("estimate-wrong-place", 30, "amounts");
    let (f, _) = rulings_for(&dir, &"a".repeat(64), |k| {
        Some(if k < 2 { json!({"action": "wrong_place"}) } else { json!({"action": "choose", "choice": "nothing"}) })
    });
    let e = estimate(&dir, &f).unwrap();
    let b = &e.buckets[&Bucket::Amounts];
    assert_eq!((b.drawn, b.right, b.wrong, b.skipped, b.wrong_place), (30, 28, 0, 0, 2));
    assert!(!b.eligible() && !b.acceptable());
    assert!(e.table().contains("wrong place shown"));
    let a = apply_rulings(&dir, &f).unwrap();
    assert_eq!((a.applied, a.wrong_place), (28, 2));
    let toks = load_tokens(&dir, "p").unwrap();
    assert_eq!(toks.iter().filter(|t| t["class"] == "disputed").count(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_count_item_says_what_differs() {
    let runs = count_runs(&["***-**-0418", "***-***-0418", "***-**-0418"]);
    assert_eq!(runs, [('*', vec![2, 3])]);
    assert_eq!(count_note(&runs), "2 vs 3 × `*`");
    assert!(is_countable(&runs));
    let runs = count_runs(&["1000", "10000", "100"]);
    assert_eq!(count_note(&runs), "3 vs 4 vs 2 × `0`");
    let runs = count_runs(&["**-*", "*-**"]);
    assert_eq!(count_note(&runs), "2 vs 1 × `*`; 1 vs 2 × `*`");
    // Letters count too; a candidate with other characters is left out.
    let runs = count_runs(&["Hello", "Helo", "Hallo"]);
    assert_eq!((count_note(&runs).as_str(), is_countable(&runs)), ("2 vs 1 × `l`", true));
    // Runs of punctuation are not for counting; nor is nothing.
    assert!(!is_countable(&count_runs(&["end..", "end."])));
    assert!(!is_countable(&count_runs(&["a--b", "a-b"])));
    assert!(!is_countable(&count_runs(&["abc", "abd"])));
}

#[test]
fn only_counts_of_digits_letters_and_masks_are_count_items() {
    use crate::consensus::{N, Options, page};
    use crate::reading::Reading;
    // The bucket of the middle token of a three-word line, with all readers
    // reading `most` there and readers 0 and 4 `other`.
    let middle = |most: &str, other: &str| {
        let texts: [String; N] = std::array::from_fn(|r| format!("Ref {} ok", if r == 0 || r == 4 { other } else { most }));
        let readings: [Option<Reading>; N] = std::array::from_fn(|r| Some(Reading::parse(&texts[r]).unwrap()));
        let refs: [Option<&Reading>; N] = std::array::from_fn(|r| readings[r].as_ref());
        let p = page(&refs, &Options::default(), &mut scand::correct::Aligner::new());
        assert_eq!(p.tokens.len(), 3);
        (p.tokens[1].class, bucket_of(&p.tokens[1]))
    };
    assert_eq!(middle("***-**-0418", "***-***-0418"), (Class::Count, Some(Bucket::Counts)));
    assert_eq!(middle("1000", "10000"), (Class::Count, Some(Bucket::Counts)));
    // A count of full stops or hyphens goes where its kind puts a disputed
    // token: nobody is asked to count punctuation.
    assert_eq!(middle("a--b", "a-b"), (Class::Count, Some(Bucket::Words)));
    assert_eq!(middle("..", "."), (Class::Count, Some(Bucket::Punctuation)));
    // A fill run's length is no count at all.
    assert_eq!(middle("......", "...").0, Class::Filler);
}

#[test]
fn filler_is_never_drawn() {
    assert_eq!(bucket("filler", "punct", "______", false, false), None);
    assert_eq!(bucket("filler", "punct", "______", true, true), None);
}

#[test]
fn estimates_refuse_another_generation_or_frame() {
    // Regression (review probe: rulings of another generation were
    // estimated against this reference).
    let dir = amounts_reference("estimate-generation", 60, "amounts");
    let (f, _) = rulings_for(&dir, &"b".repeat(64), |_| Some(json!({"action": "choose", "choice": "nothing"})));
    assert!(estimate(&dir, &f).unwrap_err().contains("generation"));
    // A frame altered after export.
    let (f, frame) = rulings_for(&dir, &"a".repeat(64), |_| None);
    let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
    let mut altered = frame.clone();
    altered.buckets.iter_mut().find(|b| b.bucket == Bucket::Amounts).unwrap().drawn.pop();
    v["frame"] = altered.to_json();
    std::fs::write(&f, v.to_string()).unwrap();
    assert!(estimate(&dir, &f).unwrap_err().contains("review id"));
    // A reference with another population.
    v["frame"] = frame.to_json();
    std::fs::write(&f, v.to_string()).unwrap();
    assert!(estimate(&dir, &f).is_ok());
    let mut toks = load_tokens(&dir, "p").unwrap();
    toks[0]["bucket"] = Value::Null;
    let lines: String = toks.iter().map(|t| t.to_string() + "\n").collect();
    write_private(&dir.join("p.tokens.jsonl"), lines.as_bytes()).unwrap();
    assert!(estimate(&dir, &f).unwrap_err().contains("not the reference"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn buckets_do_not_drift_when_rulings_are_applied() {
    // Regression (review probe: a "nothing" winner ruled to a date moved its
    // token from the amounts to the dates, and its estimate with it).
    let dir = amounts_reference("estimate-drift", 60, "amounts");
    let (f, _) = rulings_for(&dir, &"a".repeat(64), |k| match k {
        0 => Some(json!({"action": "other", "text": "10/20/2024"})),
        1 => Some(json!({"action": "unreadable"})),
        2 => Some(json!({"action": "absent"})),
        _ => Some(json!({"action": "choose", "choice": "nothing"})),
    });
    let before = estimate(&dir, &f).unwrap();
    let b = &before.buckets[&Bucket::Amounts];
    // The unreadable ruling counts against the winner; "not there" is the
    // winner "nothing".
    assert_eq!((b.population, b.drawn, b.right, b.wrong, b.unreadable), (60, 50, 48, 1, 1));
    assert!(b.eligible() && !b.acceptable());
    let a = apply_rulings(&dir, &f).unwrap();
    assert_eq!(a.applied, 50);
    let after = estimate(&dir, &f).unwrap();
    assert_eq!(before, after);
    assert!(!after.buckets.contains_key(&Bucket::Dates) || after.buckets[&Bucket::Dates].population == 0);
    let _ = std::fs::remove_dir_all(&dir);
}
