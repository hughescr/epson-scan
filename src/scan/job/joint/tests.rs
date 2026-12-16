//! Which faces of jointly judged sheets are dropped, and what keeps them.

use std::collections::HashMap;

use super::{Confirm, Production, Sheet, candidates, confirm_by_check, decide, through_removal};
use crate::blank::{self, KeepReason, Verdict, show_through::Check};
use crate::scan::job::Measured;
use crate::sheetblank::FaceVerdict;

/// A production count the decision explains.
fn passes() -> Production {
    Production::Counted {
        blank: false,
        dark: 500,
        unexplained: 10,
        passes: true,
    }
}

/// A sheet whose faces the decision calls blank or not (`blank`), blank
/// only once their show-through was removed where `through`.
fn sheet(front: usize, blank: [bool; 2], through: [bool; 2]) -> Sheet {
    Sheet {
        front,
        back: front + 1,
        blank,
        production: [passes(), passes()],
        show_through: through,
    }
}

/// Candidates, then the decision with `confirm`: blank, show-through and
/// every reason.
fn run(
    sheets: &[Sheet],
    confirm: &dyn Fn(usize) -> Confirm,
) -> (Vec<usize>, Vec<usize>, HashMap<usize, String>) {
    let (cands, mut why) = candidates(sheets);
    let (blank, show) = decide(sheets, &cands, confirm, &mut why);
    (blank, show, why)
}

fn clear(_: usize) -> Confirm {
    Confirm::Clear
}

#[test]
fn a_blank_face_is_dropped_and_an_inked_one_kept() {
    let (blank, show, why) = run(&[sheet(1, [false, true], [false; 2])], &clear);
    assert_eq!(blank, [2]);
    assert!(show.is_empty());
    assert_eq!(why[&1], "kept: not blank");
    assert_eq!(why[&2], "dropped: blank");
}

#[test]
fn a_face_blank_once_its_show_through_is_removed_goes_as_such() {
    let (blank, show, why) = run(&[sheet(1, [false, true], [false, true])], &clear);
    assert!(blank.is_empty());
    assert_eq!(show, [2]);
    assert_eq!(why[&2], "dropped: blank apart from show-through");
}

#[test]
fn a_blank_sheet_loses_both_faces_as_the_plain_rule_drops_both() {
    let (blank, show, _) = run(&[sheet(1, [true, true], [false; 2])], &clear);
    assert_eq!(blank, [1, 2]);
    assert!(show.is_empty());
}

#[test]
fn the_production_count_vetoes_a_jointly_blank_face() {
    let mut s = sheet(1, [false, true], [false; 2]);
    s.production[1] = Production::Counted {
        blank: false,
        dark: 1800,
        unexplained: 1800,
        passes: false,
    };
    let (blank, show, why) = run(&[s.clone()], &clear);
    assert!(blank.is_empty() && show.is_empty());
    assert_eq!(
        why[&2],
        "kept: vetoed by the production pixel rule (1800 of its 1800 dark pixels not explained)"
    );
    s.production[1] = Production::NotPaper;
    let (_, _, why) = run(&[s.clone()], &clear);
    assert!(why[&2].starts_with("kept: vetoed by the production pixel rule (no paper"));
    s.production[1] = Production::Failed("a kind".to_owned());
    let (_, _, why) = run(&[s], &clear);
    assert!(why[&2].starts_with("kept: vetoed by the production pixel rule (it could not run"));
}

#[test]
fn a_vision_veto_keeps_a_face_and_its_other_face_may_still_go() {
    let words = |side: usize| {
        if side == 3 {
            Confirm::Veto("kept: vetoed by Vision (words found)".to_owned())
        } else {
            Confirm::Clear
        }
    };
    let (blank, show, why) = run(&[sheet(3, [true, true], [false; 2])], &words);
    assert_eq!(blank, [4]);
    assert!(show.is_empty());
    assert_eq!(why[&3], "kept: vetoed by Vision (words found)");
}

#[test]
fn a_face_the_show_through_check_confirms_keeps_that_rules_partner_rule() {
    let confirmed = |_: usize| Confirm::ShowThrough { other_clean: false };
    // Its other face is ink: it goes.
    let (_, show, _) = run(&[sheet(1, [false, true], [false; 2])], &confirmed);
    assert_eq!(show, [2]);
    // Its other face is clean to the show-through check: both stay.
    let other_clean = |_: usize| Confirm::ShowThrough { other_clean: true };
    let (blank, show, why) = run(&[sheet(1, [false, true], [false; 2])], &other_clean);
    assert!(blank.is_empty() && show.is_empty());
    assert!(why[&2].starts_with("kept: vetoed by the show-through rule"));
    // Both faces confirmed: both stay.
    let (blank, show, _) = run(&[sheet(1, [true, true], [false; 2])], &confirmed);
    assert!(blank.is_empty() && show.is_empty());
    // Its other face dropped as blank (no words): it stays.
    let one = |side: usize| {
        if side == 1 {
            Confirm::Clear
        } else {
            Confirm::ShowThrough { other_clean: false }
        }
    };
    let (blank, show, why) = run(&[sheet(1, [true, true], [false; 2])], &one);
    assert_eq!(blank, [1]);
    assert!(show.is_empty());
    assert_eq!(
        why[&2],
        "kept: vetoed by the show-through rule (its other side is dropped)"
    );
}

#[test]
fn the_show_through_checks_vetoes_are_named() {
    let veto = |check: &Check| match confirm_by_check(check, &Check::NoWords) {
        Confirm::Veto(why) => why,
        other => panic!("{other:?}"),
    };
    assert!(veto(&Check::OwnMarks).starts_with("kept: vetoed by the own-mark guard"));
    assert!(veto(&Check::NoneConfirmed).starts_with("kept: vetoed by Vision"));
    assert!(
        veto(&Check::NotJudged("x".to_owned())).starts_with("kept: vetoed by the show-through")
    );
    for passes in [Check::Clean, Check::InkLeft] {
        assert_eq!(
            confirm_by_check(&passes, &Check::Clean),
            Confirm::ShowThrough { other_clean: true }
        );
    }
}

#[test]
fn a_sheet_weighs_both_decodes_their_rgba_copies_and_the_working_planes() {
    use crate::imageio::jpeg_of_pixels;
    let grey = jpeg_of_pixels(&[200_u8; 40 * 30 * 4], 40, 30, 4, 0.9).unwrap();
    let per = 4 + super::RGBA_BYTES + super::PLANE_BYTES;
    // Each face: a 4-byte decode, a 4-byte RGBA copy and its planes.
    assert_eq!(super::pair_weight(&grey, &grey), 2 * 40 * 30 * per);
    // An unreadable file is the largest side the spool takes, turned.
    let unread = super::pair_weight(b"not an image", &grey);
    assert_eq!(
        unread,
        crate::spool::MAX_PIXELS * (8 + super::RGBA_BYTES + super::PLANE_BYTES) + 40 * 30 * per
    );
}

fn face(blank: bool, plain: Verdict, explained: u64, remainder: u64) -> FaceVerdict {
    FaceVerdict {
        blank,
        plain,
        scanned: None,
        level: 238,
        interior: 1_000_000,
        counted: explained + remainder,
        backing: 0,
        crease: explained,
        remainder,
        crease_returned: 0,
        backing_edge: 0,
        edge_returned: 0,
        limit: 100.0,
        detail: None,
    }
}

fn plain_blank() -> Verdict {
    Verdict::Blank {
        level: 238,
        dark_fraction: 0.00003,
    }
}

fn plain_ink() -> Verdict {
    Verdict::Keep(KeepReason::Ink {
        level: 238,
        dark_fraction: 0.005,
    })
}

#[test]
fn a_face_is_blank_through_the_removal_when_its_page_as_scanned_is_not() {
    let mut f = face(true, plain_blank(), 0, 30);
    assert!(!through_removal(&f), "judged as scanned");
    f.scanned = Some(plain_blank());
    assert!(!through_removal(&f));
    f.scanned = Some(plain_ink());
    assert!(through_removal(&f));
}

fn measured(plain: Verdict, interior: u64) -> Measured {
    Measured {
        plain,
        faint: None,
        interior,
    }
}

#[test]
fn the_production_count_less_what_was_explained_must_be_under_the_limit() {
    let params = blank::Params::default();
    // 1800 dark of 1,000,000 against a limit of 100: 1700 explained leaves
    // 100, not under it; 1701 leaves 99.
    let ink = Verdict::Keep(KeepReason::Ink {
        level: 238,
        dark_fraction: 0.0018,
    });
    let of = |explained: u64| {
        Production::of(
            &face(true, plain_ink(), explained, 0),
            &measured(ink, 1_000_000),
            &params,
        )
    };
    assert_eq!(
        of(1700),
        Production::Counted {
            blank: false,
            dark: 1800,
            unexplained: 100,
            passes: false
        }
    );
    assert!(matches!(
        of(1701),
        Production::Counted {
            passes: true,
            unexplained: 99,
            ..
        }
    ));
    // Under the rule's own fraction but not under the decision's limit
    // (a larger production interior): kept.
    let wide = Production::of(
        &face(true, plain_ink(), 0, 0),
        &measured(
            Verdict::Keep(KeepReason::Ink {
                level: 238,
                dark_fraction: 0.00005,
            }),
            4_000_000,
        ),
        &params,
    );
    assert!(matches!(
        wide,
        Production::Counted {
            passes: false,
            dark: 200,
            ..
        }
    ));
    let not_paper = Production::of(
        &face(true, plain_ink(), 0, 0),
        &measured(Verdict::Keep(KeepReason::NotPaper { level: 90 }), 1_000_000),
        &params,
    );
    assert_eq!(not_paper, Production::NotPaper);
}
