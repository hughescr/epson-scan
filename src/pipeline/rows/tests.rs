use super::{LineGroup, merge_rows, same_row};
use crate::pdf::baseline::{Fit, LEVEL_SLOPE};
use crate::pdf::{Baseline, Word};

fn word(text: &str, x: f64, y: f64, w: f64, h: f64) -> Word {
    Word::new(text, x, y, w, h)
}

fn texts(group: &LineGroup) -> Vec<&str> {
    group.words.iter().map(|w| w.text.as_str()).collect()
}

/// "PHILADELPHIA PA" and "0 19255", as Vision splits one printed row.
fn philadelphia() -> (Vec<Word>, Vec<Word>) {
    (
        vec![
            word("PHILADELPHIA", 100.0, 500.0, 400.0, 40.0),
            word("PA", 520.0, 500.0, 60.0, 40.0),
        ],
        vec![
            word("0", 640.0, 502.0, 24.0, 40.0),
            word("19255", 680.0, 502.0, 160.0, 40.0),
        ],
    )
}

#[test]
fn fragments_of_one_printed_row_are_the_same_row() {
    let (left, right) = philadelphia();
    assert!(same_row(&left, &right));
    assert!(same_row(&right, &left));
}

#[test]
fn different_rows_or_far_apart_fragments_are_not() {
    let (left, _) = philadelphia();
    // Next printed line down: no vertical overlap.
    let below = vec![word("below", 100.0, 560.0, 100.0, 40.0)];
    assert!(!same_row(&left, &below));
    // Same height, but a gap of 4 text heights.
    let far = vec![word("far", 740.0, 500.0, 100.0, 40.0)];
    assert!(!same_row(&left, &far));
    // Overlapping by more than a quarter of a text height.
    let over = vec![word("over", 550.0, 500.0, 100.0, 40.0)];
    assert!(!same_row(&left, &over));
}

#[test]
fn merging_joins_fragments_in_left_to_right_order_and_drops_geometry() {
    let (left, right) = philadelphia();
    let geometry = Fit {
        baseline: Baseline {
            start: (100.0, 540.0),
            end: (580.0, 540.0),
        },
        height: 40.0,
    };
    let other = vec![word("other", 100.0, 900.0, 100.0, 40.0)];
    let merged = merge_rows(vec![
        LineGroup::with_geometry(right, geometry),
        LineGroup::new(other),
        LineGroup::with_geometry(left, geometry),
    ]);
    assert_eq!(merged.len(), 2);
    assert_eq!(texts(&merged[0]), ["PHILADELPHIA", "PA", "0", "19255"]);
    assert!(merged[0].geometry.is_none());
    assert_eq!(texts(&merged[1]), ["other"]);
}

#[test]
fn a_group_that_merges_with_nothing_keeps_its_geometry() {
    let geometry = Fit {
        baseline: Baseline {
            start: (0.0, 40.0),
            end: (100.0, 40.0),
        },
        height: 30.0,
    };
    let merged = merge_rows(vec![
        LineGroup::with_geometry(vec![word("a", 0.0, 0.0, 100.0, 40.0)], geometry),
        LineGroup::new(vec![word("b", 0.0, 200.0, 100.0, 40.0)]),
    ]);
    assert_eq!(merged[0].geometry, Some(geometry));
    assert_eq!(merged[1].geometry, None);
}

#[test]
fn three_fragments_chain_into_one_row() {
    let merged = merge_rows(vec![
        LineGroup::new(vec![word("c", 400.0, 0.0, 50.0, 40.0)]),
        LineGroup::new(vec![word("a", 100.0, 0.0, 50.0, 40.0)]),
        LineGroup::new(vec![word("b", 250.0, 0.0, 50.0, 40.0)]),
    ]);
    assert_eq!(merged.len(), 1);
    assert_eq!(texts(&merged[0]), ["a", "b", "c"]);
}

#[test]
fn merging_nothing_gives_nothing() {
    assert_eq!(merge_rows(Vec::new()), Vec::new());
}

#[test]
fn a_line_with_geometry_uses_it_and_levels_a_small_tilt() {
    let words = vec![word("tilt", 0.0, 0.0, 100.0, 40.0)];
    let slope = LEVEL_SLOPE / 2.0;
    let fit = Fit {
        baseline: Baseline {
            start: (0.0, 40.0),
            end: (100.0, 40.0 + 100.0 * slope),
        },
        height: 33.0,
    };
    let line = LineGroup::with_geometry(words, fit).into_line().unwrap();
    assert_eq!(line.height, 33.0);
    assert_eq!(line.baseline.start.1, line.baseline.end.1);
}

#[test]
fn a_line_with_geometry_keeps_a_real_tilt() {
    let words = vec![word("tilt", 0.0, 0.0, 100.0, 40.0)];
    let fit = Fit {
        baseline: Baseline {
            start: (0.0, 40.0),
            end: (100.0, 50.0),
        },
        height: 33.0,
    };
    let line = LineGroup::with_geometry(words, fit).into_line().unwrap();
    assert_eq!(line.baseline.start, (0.0, 40.0));
    assert_eq!(line.baseline.end, (100.0, 50.0));
}

#[test]
fn a_line_without_geometry_is_fitted_to_its_boxes() {
    let line = LineGroup::new(vec![
        word("one", 0.0, 0.0, 50.0, 40.0),
        word("two", 60.0, 0.0, 50.0, 40.0),
    ])
    .into_line()
    .unwrap();
    assert_eq!(line.words.len(), 2);
    assert!((line.baseline.start.1 - 40.0).abs() < 1.0);
    assert_eq!(line.baseline.start.1, line.baseline.end.1);
}

#[test]
fn a_group_with_no_usable_box_makes_no_line() {
    assert!(LineGroup::new(Vec::new()).into_line().is_none());
    assert!(
        LineGroup::new(vec![word("nan", f64::NAN, 0.0, 10.0, 10.0)])
            .into_line()
            .is_none()
    );
}
