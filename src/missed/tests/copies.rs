//! The last gates of a page ([`finish_with`]): eligibility (bleed-through
//! zones, duplicates of the corrected text layer) before any witness is
//! counted; the extra-copy witness ([`Evidence`]): a Paddle reading of the
//! block that holds the candidate by its count, an Ovis page reading (or a
//! Paddle block reading for a candidate in no block) by its count and the
//! candidate's row neighbour, each place claimed once; the band's mask
//! veto; the cap's exemption of witnessed words, the ceiling on them, and
//! their counts.

use std::time::Duration;

use super::super::detect::Area;
use super::super::pixels;
use super::super::*;
use crate::reader::ReadError;

type Reading = Result<String, ReadError>;

#[allow(clippy::unnecessary_wraps)] // a call's result, like the failing ones
fn reading(text: &str) -> Reading {
    Ok(text.to_owned())
}

/// The top of row `row` of the test page.
fn row_y(row: usize) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let r = row as f64;
    100.0 + 200.0 * r
}

/// A text layer: each word `(text, x, row)` a box of 60 x 40 on its row,
/// a line of its own.
fn layer(words: &[(&str, f64, usize)]) -> Vec<pdf::Line> {
    words
        .iter()
        .map(|&(t, x, row)| {
            let y = row_y(row);
            let baseline = pdf::Baseline {
                start: (x, y + 40.0),
                end: (x + 60.0, y + 40.0),
            };
            pdf::Line::new(vec![pdf::Word::new(t, x, y, 60.0, 40.0)], baseline, 40.0)
        })
        .collect()
}

/// A candidate of the stage at `x` on row `row`: `risky` ones need a
/// witness.
fn candidate(text: &str, x: f64, row: usize, risky: bool, contrast: f64) -> Candidate {
    Candidate {
        text: text.to_owned(),
        area: Area::of(x, row_y(row), 60.0, 40.0),
        gate: None,
        risky,
        admitted: None,
        witness: None,
        contrast: Some(contrast),
        ink: pixels::InkShare::default(),
        aspect: 0.5,
    }
}

/// A risky candidate of full contrast.
fn risky(text: &str, x: f64, row: usize) -> Candidate {
    candidate(text, x, row, true, 1.0)
}

/// A candidate that the Paddle band confirmed.
fn banded(mut c: Candidate) -> Candidate {
    c.admitted = Some(Admitted::Band);
    c.witness = Some("engine:paddle".to_owned());
    c
}

fn page(candidates: Vec<Candidate>, pass1: usize) -> Plan {
    Plan {
        candidates,
        pass1,
        line_height: 40.0,
        ..Plan::default()
    }
}

fn gates(outcome: &Outcome) -> Vec<Option<Gate>> {
    outcome.candidates.iter().map(|c| c.gate).collect()
}

fn ovis_only(words: &[(&str, f64, usize)], ovis: &Reading) -> Evidence {
    Evidence::new(&layer(words), &[ovis], &[])
}

// ---- the Ovis page reading: count and row neighbour -------------------------------

#[test]
fn an_extra_copy_in_ovis_beside_the_row_neighbour_admits_a_risky_word() {
    // `Total` on the candidate's row, `12` once in the layer (row 2); Ovis
    // reads two, one right after `Total`.
    let words = [("Total", 0.0, 0), ("12", 0.0, 2)];
    let evidence = ovis_only(&words, &reading("Total 12 due\nfooter 12"));
    let out = finish_with(page(vec![risky("12", 100.0, 0)], 2), &evidence);
    assert_eq!(gates(&out), [None]);
    assert_eq!(out.candidates[0].admitted, Some(Admitted::OvisCopy));
    assert!(out.candidates[0].witness.is_some());
    assert_eq!(out.report.admitted, [0, 1, 0]);
    assert_eq!(out.report.added, 1);
    // The right neighbour serves too.
    let words = [("due", 200.0, 0), ("12", 0.0, 2)];
    let evidence = ovis_only(&words, &reading("Total 12 due\nfooter 12"));
    let out = finish_with(page(vec![risky("12", 100.0, 0)], 2), &evidence);
    assert_eq!(gates(&out), [None]);
}

#[test]
fn a_candidate_the_band_rejected_is_admitted_by_an_extra_copy_too() {
    let words = [("Total", 0.0, 0), ("12", 0.0, 2)];
    let evidence = ovis_only(&words, &reading("Total 12\n12"));
    let mut rejected = risky("12", 100.0, 0);
    rejected.gate = Some(Gate::Witness);
    let mut elsewhere = candidate("hello", 300.0, 0, false, 1.0);
    elsewhere.gate = Some(Gate::Ink);
    let out = finish_with(page(vec![rejected, elsewhere], 2), &evidence);
    assert_eq!(
        gates(&out),
        [None, Some(Gate::Ink)],
        "only the Witness gate is reopened"
    );
}

#[test]
fn one_spare_copy_witnesses_one_candidate() {
    // Ovis holds two `12`, the layer one: one spare copy for two
    // candidates, though each has its own neighbour beside a `12`.
    let words = [("Total", 0.0, 0), ("Tax", 0.0, 1), ("12", 0.0, 2)];
    let evidence = ovis_only(&words, &reading("Total 12\nTax 12"));
    let candidates = vec![risky("12", 100.0, 0), risky("12", 100.0, 1)];
    let out = finish_with(page(candidates, 3), &evidence);
    assert_eq!(gates(&out), [None, Some(Gate::Witness)]);
    assert_eq!(out.report.dropped[Gate::Witness.index()], 1);
}

#[test]
fn a_copy_taken_by_a_band_witnessed_word_is_not_spare() {
    let words = [("Total", 0.0, 0), ("Tax", 0.0, 1), ("12", 0.0, 2)];
    let evidence = ovis_only(&words, &reading("Total 12\nTax 12"));
    // The first `12` was confirmed by Paddle's band, so the spare copy is
    // its.
    let out = finish_with(
        page(
            vec![banded(risky("12", 100.0, 0)), risky("12", 100.0, 1)],
            3,
        ),
        &evidence,
    );
    assert_eq!(gates(&out), [None, Some(Gate::Witness)]);
    assert_eq!(out.report.admitted, [1, 0, 0]);
}

#[test]
fn a_reading_with_as_many_copies_as_the_layer_gives_no_witness() {
    let words = [("Total", 0.0, 0), ("12", 0.0, 2), ("12", 0.0, 3)];
    let evidence = ovis_only(&words, &reading("Total 12 and 12"));
    let out = finish_with(page(vec![risky("12", 100.0, 0)], 3), &evidence);
    assert_eq!(gates(&out), [Some(Gate::Witness)]);
    // Fewer copies than the layer holds: none either.
    let evidence = ovis_only(&words, &reading("Total 12"));
    let out = finish_with(page(vec![risky("12", 100.0, 0)], 3), &evidence);
    assert_eq!(gates(&out), [Some(Gate::Witness)]);
}

#[test]
fn the_word_must_equal_a_whole_token_of_the_reading() {
    let words = [("Total", 0.0, 0)];
    for text in ["Total 2012", "Total +12", "Total $12", "Total 12."] {
        let evidence = ovis_only(&words, &reading(text));
        let out = finish_with(page(vec![risky("12", 100.0, 0)], 1), &evidence);
        assert_eq!(gates(&out), [Some(Gate::Witness)], "{text}");
    }
}

#[test]
fn a_failed_cut_off_or_empty_reading_gives_no_witness() {
    let failed: Reading = Err(ReadError::Timeout(Duration::from_secs(5)));
    // The engine's token limit and its repetition guard both answer
    // `truncated`, with no text.
    let cut_off: Reading = Err(ReadError::Truncated("the engine's token limit".to_owned()));
    let empty = reading("  \n ");
    let words = [("Total", 0.0, 0)];
    let evidence = Evidence::new(
        &layer(&words),
        &[&failed, &cut_off, &empty],
        &[
            (None, Some(&failed)),
            (None, Some(&cut_off)),
            (None, Some(&empty)),
        ],
    );
    let out = finish_with(page(vec![risky("12", 100.0, 0)], 1), &evidence);
    assert_eq!(gates(&out), [Some(Gate::Witness)]);
    // No evidence at all is the same.
    let out = finish(page(vec![risky("12", 100.0, 0)], 1));
    assert_eq!(gates(&out), [Some(Gate::Witness)]);
}

#[test]
fn only_a_healthy_call_of_a_page_with_a_cut_off_neighbour_counts() {
    let cut_off: Reading = Err(ReadError::Truncated("the engine's token limit".to_owned()));
    let good = reading("<td>Total</td> <td>12</td>\n<b>12</b>");
    let words = [("Total", 0.0, 0), ("12", 0.0, 2)];
    let evidence = Evidence::new(&layer(&words), &[&cut_off, &good], &[]);
    let out = finish_with(page(vec![risky("12", 100.0, 0)], 2), &evidence);
    assert_eq!(
        gates(&out),
        [None],
        "the markup is stripped before the count"
    );
}

#[test]
fn a_common_token_elsewhere_on_the_page_does_not_witness_a_smudge() {
    // The footer's `1` (`Page 1`) is missed by Vision, and so is a smudge
    // read as `1` in the amount column beside `Amount`. Ovis holds one
    // `1`, after `Page`: it witnesses the footer's, not the smudge.
    let words = [("Amount", 0.0, 0), ("Page", 0.0, 5)];
    let evidence = ovis_only(&words, &reading("Amount\nPage 1 of 2"));
    let smudge = risky("1", 100.0, 0);
    let footer = risky("1", 100.0, 5);
    let out = finish_with(page(vec![smudge.clone()], 2), &evidence);
    assert_eq!(gates(&out), [Some(Gate::Witness)]);
    let out = finish_with(page(vec![smudge, footer], 2), &evidence);
    assert_eq!(gates(&out), [Some(Gate::Witness), None]);
}

#[test]
fn a_token_beside_a_word_of_another_row_or_on_another_line_is_no_witness() {
    // The candidate's row holds `Tax`; `Total` is a row below. Ovis has the
    // `12` after `Total`, and `Tax` on a line of its own.
    let words = [("Tax", 0.0, 0), ("Total", 0.0, 1)];
    let evidence = ovis_only(&words, &reading("Tax\n12\nTotal 12"));
    let out = finish_with(page(vec![risky("12", 100.0, 0)], 2), &evidence);
    assert_eq!(gates(&out), [Some(Gate::Witness)]);
}

#[test]
fn a_healthy_repetitive_reading_does_not_witness_words_without_their_neighbours() {
    // The review's case: 401 `1` on a page without text-layer words, and an
    // Ovis reading of 401 `1`: no candidate has a row neighbour.
    let many = reading(&vec!["1"; 401].join(" "));
    let candidates: Vec<Candidate> = (0..401_u32)
        .map(|i| {
            let mut c = risky("1", f64::from(i % 50) * 100.0, 0);
            c.area.y0 += f64::from(i / 50) * 100.0;
            c.area.y1 += f64::from(i / 50) * 100.0;
            c
        })
        .collect();
    let out = finish_with(page(candidates, 0), &ovis_only(&[], &many));
    assert_eq!(out.report.added, 0);
    assert_eq!(out.report.admitted, [0, 0, 0]);
    // With a `Qty` at the start of the first row, the reading's `1` never
    // follows it either.
    let out = finish_with(
        page(vec![risky("1", 100.0, 0), risky("1", 200.0, 0)], 1),
        &ovis_only(&[("Qty", 0.0, 0)], &many),
    );
    assert_eq!(out.report.added, 0);
}

#[test]
fn a_candidate_at_a_row_end_has_its_one_neighbour() {
    // `Total` to its left, nothing to its right.
    let words = [("Total", 0.0, 0)];
    let out = finish_with(
        page(vec![risky("12", 100.0, 0)], 1),
        &ovis_only(&words, &reading("Total 12")),
    );
    assert_eq!(gates(&out), [None]);
    // The reading's `12` before `Total` is beside no neighbour of it.
    let out = finish_with(
        page(vec![risky("12", 100.0, 0)], 1),
        &ovis_only(&words, &reading("12 Total")),
    );
    assert_eq!(gates(&out), [Some(Gate::Witness)]);
}

#[test]
fn one_place_beside_a_neighbour_witnesses_one_candidate() {
    // Two `Total` rows, two candidates, two spare copies, but the reading
    // has `12` after `Total` once: the first candidate takes that place.
    let words = [("Total", 0.0, 0), ("Total", 0.0, 1)];
    let evidence = ovis_only(&words, &reading("Total 12\nTotal\nnote 12"));
    let out = finish_with(
        page(vec![risky("12", 100.0, 0), risky("12", 100.0, 1)], 2),
        &evidence,
    );
    assert_eq!(gates(&out), [None, Some(Gate::Witness)]);
    // Twice in the reading: both.
    let evidence = ovis_only(&words, &reading("Total 12\nTotal 12"));
    let out = finish_with(
        page(vec![risky("12", 100.0, 0), risky("12", 100.0, 1)], 2),
        &evidence,
    );
    assert_eq!(gates(&out), [None, None]);
}

#[test]
fn a_candidate_without_a_row_neighbour_gets_no_page_wide_witness_but_keeps_its_band() {
    let evidence = ovis_only(&[("Elsewhere", 0.0, 3)], &reading("12 12"));
    let out = finish_with(
        page(
            vec![risky("12", 100.0, 0), banded(risky("12", 300.0, 0))],
            1,
        ),
        &evidence,
    );
    assert_eq!(gates(&out), [Some(Gate::Witness), None]);
    assert_eq!(out.report.admitted, [1, 0, 0]);
}

// ---- the mask -----------------------------------------------------------------------

#[test]
fn a_token_next_to_a_mask_is_no_copy_in_either_reading() {
    let words = [("Card", 0.0, 0)];
    // Ovis: the `1234` after `Card` is followed by a mask.
    let masked = reading("Card 1234 ••••");
    let out = finish_with(
        page(vec![risky("1234", 100.0, 0)], 1),
        &ovis_only(&words, &masked),
    );
    assert_eq!(gates(&out), [Some(Gate::Witness)]);
    // The control: the same reading without the mask.
    let out = finish_with(
        page(vec![risky("1234", 100.0, 0)], 1),
        &ovis_only(&words, &reading("Card 1234")),
    );
    assert_eq!(gates(&out), [None]);
    // Paddle, the block that holds the candidate: `•••• 1234` is no copy.
    let block = Some(Area::of(0.0, 50.0, 400.0, 150.0));
    let paddle = reading("Card •••• 1234");
    let evidence = Evidence::new(&layer(&words), &[], &[(block, Some(&paddle))]);
    let out = finish_with(page(vec![risky("1234", 100.0, 0)], 1), &evidence);
    assert_eq!(gates(&out), [Some(Gate::Witness)]);
    let clean = reading("Card 1234");
    let evidence = Evidence::new(&layer(&words), &[], &[(block, Some(&clean))]);
    let out = finish_with(page(vec![risky("1234", 100.0, 0)], 1), &evidence);
    assert_eq!(gates(&out), [None]);
    assert_eq!(out.report.admitted, [0, 0, 1]);
}

#[test]
fn the_band_marks_a_member_beside_a_mask() {
    let words = |text: &str| {
        vec![Known {
            text: text.to_owned(),
            x: 0.0,
            member: Some(0),
        }]
    };
    let verdict = confirm_band(&words("1234"), "card •••• 1234");
    assert!(verdict.confirmed.is_empty());
    assert_eq!(verdict.masked, [0]);
    // On another line of the reading too.
    let verdict = confirm_band(&words("1234"), "card 1234 due\nXXXX 1234");
    assert!(verdict.confirmed.is_empty());
    assert_eq!(verdict.masked, [0]);
    // Without a mask: confirmed, not masked.
    let verdict = confirm_band(&words("1234"), "card 1234");
    assert_eq!(verdict.confirmed, [0]);
    assert!(verdict.masked.is_empty());
}

#[test]
fn a_masked_rejection_by_the_band_is_a_veto_no_extra_copy_reopens() {
    // The band reads `•••• 1234` for the candidate; Ovis holds a clean
    // `Card 1234` beside its row neighbour, an extra copy.
    let mut plans = vec![Some(page(vec![risky("1234", 100.0, 0)], 1))];
    if let Some(plan) = plans[0].as_mut() {
        plan.bands = vec![Band {
            png: Some(b"\x89PNG band".to_vec()),
            words: vec![Known {
                text: "1234".to_owned(),
                x: 130.0,
                member: Some(0),
            }],
        }];
    }
    let paddle = super::Witness::new(Some("•••• 1234"));
    witness(&mut plans, Some((&paddle, 2)), 300.0, None, false);
    let plan = plans.pop().flatten().unwrap();
    assert_eq!(plan.candidates[0].gate, Some(Gate::Mask));
    let evidence = ovis_only(&[("Card", 0.0, 0)], &reading("Card 1234"));
    let out = finish_with(plan, &evidence);
    assert_eq!(gates(&out), [Some(Gate::Mask)]);
    assert_eq!(out.report.dropped[Gate::Mask.index()], 1);
    assert_eq!(out.report.added, 0);
}

// ---- Paddle blocks: containment and the fallback ------------------------------------

#[test]
fn a_paddle_block_reading_counts_in_its_block_by_the_plain_count() {
    let near = Some(Area::of(0.0, 50.0, 400.0, 150.0));
    let far = Some(Area::of(0.0, 800.0, 400.0, 150.0));
    let with_copy = reading("12 12");
    let without = reading("12");
    let words = [("12", 0.0, 2)];
    let blocks = |a: &Reading, b: &Reading| {
        Evidence::new(&layer(&words), &[], &[(near, Some(a)), (far, Some(b))])
    };
    // The candidate (centre at y 120) lies in the near block, whose reading
    // has no spare copy: the far block's does not witness it.
    let out = finish_with(
        page(vec![risky("12", 100.0, 0)], 1),
        &blocks(&without, &with_copy),
    );
    assert_eq!(gates(&out), [Some(Gate::Witness)]);
    // In the block that holds the copy, it passes, with no neighbour.
    let out = finish_with(
        page(vec![risky("12", 100.0, 0)], 1),
        &blocks(&with_copy, &without),
    );
    assert_eq!(gates(&out), [None]);
    assert_eq!(out.candidates[0].admitted, Some(Admitted::PaddleCopy));
    assert_eq!(out.report.admitted, [0, 0, 1]);
}

#[test]
fn a_failed_reading_of_the_holding_block_gives_no_paddle_witness() {
    // The review's case: the block that holds the candidate failed, a
    // distant block's healthy reading has the copy (beside the neighbour).
    let near = Some(Area::of(0.0, 50.0, 400.0, 150.0));
    let far = Some(Area::of(0.0, 800.0, 400.0, 150.0));
    let words = [("Total", 0.0, 0)];
    let broken: Reading = Err(ReadError::Truncated("test".to_owned()));
    let distant = reading("Total 12");
    for local in [Some(&broken), None] {
        let evidence = Evidence::new(&layer(&words), &[], &[(near, local), (far, Some(&distant))]);
        let out = finish_with(page(vec![risky("12", 100.0, 0)], 1), &evidence);
        assert_eq!(gates(&out), [Some(Gate::Witness)], "{local:?}");
    }
}

#[test]
fn a_candidate_in_no_block_may_use_any_block_reading_beside_its_neighbour() {
    let outside = Some(Area::of(0.0, 800.0, 100.0, 100.0));
    let words = [("Total", 0.0, 0)];
    let beside = reading("Total 12");
    let apart = reading("Total\n12");
    let out = finish_with(
        page(vec![risky("12", 100.0, 0)], 1),
        &Evidence::new(&layer(&words), &[], &[(outside, Some(&beside))]),
    );
    assert_eq!(gates(&out), [None]);
    assert_eq!(out.report.admitted, [0, 0, 1]);
    // Unknown crops hold nothing: the same.
    let out = finish_with(
        page(vec![risky("12", 100.0, 0)], 1),
        &Evidence::new(&layer(&words), &[], &[(None, Some(&beside))]),
    );
    assert_eq!(gates(&out), [None]);
    // The copy not beside the neighbour: no witness.
    let out = finish_with(
        page(vec![risky("12", 100.0, 0)], 1),
        &Evidence::new(&layer(&words), &[], &[(outside, Some(&apart))]),
    );
    assert_eq!(gates(&out), [Some(Gate::Witness)]);
}

// ---- eligibility before the witness -------------------------------------------------

#[test]
fn a_candidate_dropped_where_bleed_through_was_removed_takes_no_copy() {
    // One spare `12` (the layer has one on row 3, Ovis two). The first
    // candidate lies where bleed-through was removed; the second, the
    // genuine one, gets the copy.
    let words = [("Due", 0.0, 0), ("Paid", 300.0, 0), ("12", 0.0, 3)];
    let evidence = ovis_only(&words, &reading("Due 12 Paid 12")).removed(&[vision::Rect {
        x: 100.0,
        y: row_y(0),
        width: 60.0,
        height: 40.0,
    }]);
    let out = finish_with(
        page(vec![risky("12", 100.0, 0), risky("12", 400.0, 0)], 3),
        &evidence,
    );
    assert_eq!(gates(&out), [Some(Gate::Ghost), None]);
    assert_eq!(out.report.added, 1);
    assert_eq!(out.report.cap_exempt, 1);
    assert_eq!(out.report.admitted, [0, 1, 0]);
}

#[test]
fn a_duplicate_of_the_corrected_layer_takes_no_copy() {
    // The layer's `12` (a pass-1 `21` corrected) sits right before the first
    // candidate, which repeats it; the second, beside `Paid`, is genuine.
    // Ovis holds one `12` more than the layer.
    let words = [("12", 0.0, 0), ("Paid", 300.0, 0)];
    let evidence = ovis_only(&words, &reading("12 Paid 12"));
    let out = finish_with(
        page(vec![risky("12", 70.0, 0), risky("12", 400.0, 0)], 2),
        &evidence,
    );
    assert_eq!(gates(&out), [Some(Gate::Duplicate), None]);
    assert_eq!(out.candidates[1].admitted, Some(Admitted::OvisCopy));
}

// ---- the cap, the ceiling and their counts ------------------------------------------

#[test]
fn a_candidate_that_is_not_risky_needs_no_witness_and_is_not_marked() {
    let out = finish_with(
        page(vec![candidate("Harbour", 0.0, 0, false, 1.0)], 1),
        &Evidence::default(),
    );
    assert_eq!(gates(&out), [None]);
    assert_eq!(out.candidates[0].admitted, None);
    assert_eq!(out.report.cap_exempt, 0);
}

#[test]
fn witnessed_words_survive_a_binding_cap_and_plain_words_are_still_capped() {
    // Page of 4 pass-1 words: the cap is the floor. 3 witnessed risky words
    // (the faintest of all) and CAP_FLOOR + 2 plain ones.
    let mut candidates: Vec<Candidate> = (0..3)
        .map(|i| banded(candidate("7", f64::from(i) * 100.0, 0, true, 0.1)))
        .collect();
    candidates.extend((0..CAP_FLOOR + 2).map(|i| {
        #[allow(clippy::cast_precision_loss)]
        candidate("word", 100.0 * i as f64, 2, false, 1.0 + i as f64)
    }));
    let out = finish_with(page(candidates, 4), &Evidence::default());
    // The three witnessed words are in, though they are the faintest.
    assert_eq!(gates(&out)[..3], [None, None, None]);
    assert_eq!(out.report.admitted, [3, 0, 0]);
    assert_eq!(out.report.cap_exempt, 3);
    // Counted with the words that are added, the cap would drop all three.
    assert_eq!(out.report.cap_saved, 3);
    // Plain words stay at the cap, the two faintest of them gone.
    let plain_in = out.candidates[3..]
        .iter()
        .filter(|c| c.gate.is_none())
        .count();
    assert_eq!(plain_in, CAP_FLOOR);
    assert_eq!(out.candidates[3].gate, Some(Gate::Cap));
    assert_eq!(out.candidates[4].gate, Some(Gate::Cap));
    assert_eq!(out.candidates[5].gate, None);
    assert_eq!(out.report.dropped[Gate::Cap.index()], 2);
    assert_eq!(out.report.added, CAP_FLOOR + 3);
}

#[test]
fn the_ceiling_drops_the_faintest_witnessed_words_over_it() {
    assert_eq!(page_ceiling(0), CEILING_FLOOR);
    assert_eq!(page_ceiling(150), 400);
    assert_eq!(page_ceiling(300), 600);
    // 10 pass-1 words: the ceiling is 400. 405 witnessed words, the first
    // five the faintest.
    let candidates: Vec<Candidate> = (0..405_u32)
        .map(|i| {
            let x = f64::from(i % 40) * 100.0;
            let mut c = banded(candidate("7", x, 0, true, 1.0 + f64::from(i)));
            c.area.y0 += f64::from(i / 40) * 100.0;
            c.area.y1 += f64::from(i / 40) * 100.0;
            c
        })
        .collect();
    let out = finish_with(page(candidates.clone(), 10), &Evidence::default());
    assert_eq!(out.report.added, 400);
    assert_eq!(out.report.dropped[Gate::Ceiling.index()], 5);
    assert!(gates(&out)[..5].iter().all(|g| *g == Some(Gate::Ceiling)));
    assert!(gates(&out)[5..].iter().all(Option::is_none));
    assert_eq!(out.report.cap_exempt, 400);
    let shown = format!("{}", Shown(&out.report, false));
    assert!(shown.contains("ceiling 5"), "{shown}");
    // 300 pass-1 words: the ceiling is 600, none dropped.
    let out = finish_with(page(candidates, 300), &Evidence::default());
    assert_eq!(out.report.added, 405);
}

#[test]
fn the_exemption_counts_follow_the_words_that_are_written() {
    // A witnessed word where bleed-through was removed is not counted.
    let ghost = vision::Rect {
        x: 0.0,
        y: row_y(0),
        width: 60.0,
        height: 40.0,
    };
    let out = finish_with(
        page(vec![banded(risky("12", 0.0, 0))], 1),
        &Evidence::default().removed(&[ghost]),
    );
    assert_eq!((out.report.added, out.report.cap_exempt), (0, 0));
    // One that a later text layer repeats (the tiebreaker's edit) is
    // dropped by `settle`, and the counts follow.
    let mut out = finish_with(
        page(vec![banded(risky("12", 100.0, 0))], 1),
        &Evidence::default(),
    );
    assert_eq!((out.report.added, out.report.cap_exempt), (1, 1));
    settle(&mut out, &layer(&[("12", 30.0, 0)]));
    assert_eq!(out.candidates[0].gate, Some(Gate::Duplicate));
    assert_eq!((out.report.added, out.report.cap_exempt), (0, 0));
    assert_eq!(out.report.admitted, [0, 0, 0]);
}

#[test]
fn the_summary_names_the_witnesses_and_the_exemption() {
    let words = [("Total", 0.0, 0), ("Tax", 0.0, 1)];
    let evidence = ovis_only(&words, &reading("Total 7\nTax 7"));
    let candidates = vec![risky("7", 100.0, 0), risky("7", 100.0, 1)];
    let out = finish_with(page(candidates, 4), &evidence);
    let shown = format!("{}", Shown(&out.report, false));
    assert!(
        shown.contains("witnessed: ovis extra copy 2; cap-exempt 2 (0 past the cap)"),
        "{shown}"
    );
}

/// A report as its summary line prints it.
struct Shown<'a>(&'a Report, bool);

impl std::fmt::Display for Shown<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.write(f, self.1)
    }
}
