//! The show-through decision on hand-built results of the bleed-through
//! step: every case that keeps a side, the words the rule did not confirm,
//! the own-mark guard's place in it, the word contrast measured for the
//! evaluation, and the sheet guards.

use super::{Check, Judged, check_side, drops, judgeable, may_be_show_through, passes_pixel_rule};
use crate::blank::{Params, assess};
use crate::bleed::Report;
use crate::imageio::{DecodedImage, GrayImage};
use crate::pipeline::crop::PaintedPage;
use crate::pipeline::sheets::SideResult;
use crate::scan::testkit::vision_page;

/// A result of the step with one entry per word of `removed`, painted
/// (`painted`) or not, and skipped for `skipped`.
fn result(removed: &[bool], painted: bool, skipped: Option<&str>) -> SideResult {
    SideResult {
        verdicts: Vec::new(),
        removed: removed.to_vec(),
        page: None,
        painted: painted.then(|| PaintedPage {
            bytes: vec![1, 2, 3],
            painted: Vec::new(),
        }),
        removed_boxes: Vec::new(),
        report: Report {
            words: removed.len(),
            judged: removed.iter().filter(|&&r| r).count(),
            skipped: skipped.map(str::to_owned),
            ..Report::default()
        },
    }
}

/// A remaining-ink judge that must not be asked.
fn never(_: &[u8]) -> Result<bool, String> {
    panic!("the painted page was judged")
}

/// A remaining-ink judge that answers `blank`.
fn shows(blank: bool) -> impl FnOnce(&[u8]) -> Result<bool, String> {
    move |bytes| {
        assert!(bytes == [1, 2, 3], "the page as painted is judged");
        Ok(blank)
    }
}

/// A guard that finds no mark of the side's own.
#[allow(clippy::unnecessary_wraps)] // the guard's signature
fn no_marks() -> Result<bool, String> {
    Ok(false)
}

/// A guard that must not be asked.
fn unasked() -> Result<bool, String> {
    panic!("the guard was asked")
}

#[test]
fn every_word_show_through_and_no_ink_left_is_clean() {
    let check = check_side(
        &result(&[true, true, true], true, None),
        no_marks,
        shows(true),
    );
    assert_eq!(check, Check::Clean);
    assert!(check.is_clean());
    assert_eq!(check.kept_because(), None);
}

#[test]
fn a_side_with_no_words_is_kept() {
    let check = check_side(&result(&[], false, None), unasked, never);
    assert_eq!(check, Check::NoWords);
    assert!(!check.is_clean());
}

#[test]
fn a_side_on_which_no_word_is_confirmed_as_show_through_is_kept() {
    // Nothing places the other side behind it, however faint its words.
    let check = check_side(&result(&[false, false], false, None), unasked, never);
    assert_eq!(check, Check::NoneConfirmed);
    assert_eq!(
        check.kept_because(),
        Some("no word confirmed as show-through")
    );
}

#[test]
fn unconfirmed_words_do_not_keep_the_side_the_guard_and_painted_page_decide() {
    // A word the rule did not confirm, beside confirmed ones: the guard and
    // the page as painted decide alone.
    let check = check_side(
        &result(&[true, false, true], true, None),
        no_marks,
        shows(true),
    );
    assert_eq!(check, Check::Clean);
    let check = check_side(
        &result(&[false, true, false], true, None),
        no_marks,
        shows(false),
    );
    assert_eq!(check, Check::InkLeft);
}

#[test]
fn ink_left_after_the_paint_keeps_the_side() {
    let check = check_side(&result(&[true], true, None), no_marks, shows(false));
    assert_eq!(check, Check::InkLeft);
    assert_eq!(check.kept_because(), Some("ink of its own"));
}

#[test]
fn a_mark_the_show_through_does_not_account_for_keeps_the_side() {
    // The guard comes before the pixel rule: a side it keeps is not judged
    // on its painted page. Unconfirmed words do not stop it.
    for removed in [&[true, true][..], &[true], &[true, false]] {
        let check = check_side(&result(removed, true, None), || Ok(true), never);
        assert_eq!(check, Check::OwnMarks);
        assert!(!check.is_clean());
        assert_eq!(
            check.kept_because(),
            Some("darkness show-through does not account for")
        );
    }
}

#[test]
fn a_relation_that_cannot_be_measured_keeps_the_side() {
    let check = check_side(
        &result(&[true], true, None),
        || Err("too little print".to_owned()),
        never,
    );
    assert_eq!(check, Check::NotJudged("too little print".to_owned()));
}

#[test]
fn a_removed_word_whose_place_was_not_all_painted_keeps_the_side() {
    // One word removed and painted; another confirmed whose place could not
    // all be painted, so the step kept it (no longer removed) and counted
    // it. The side is not judged, though the rest of the page would pass.
    let mut partly = result(&[true, false], true, None);
    partly.report.kept_unpainted = 1;
    let check = check_side(&partly, unasked, never);
    assert!(
        matches!(&check, Check::NotJudged(why) if why.contains("not all painted")),
        "{check:?}"
    );
}

#[test]
fn a_side_the_step_did_not_judge_or_could_not_clear_is_kept() {
    // Not judged at all (the sides differ in size), and judged but its
    // removal skipped (its paint over the budget): both keep every word.
    for why in [
        "the sides differ in size",
        "its paint is over the mask budget",
    ] {
        let check = check_side(&result(&[false, false], false, Some(why)), unasked, never);
        assert_eq!(check, Check::NotJudged(why.to_owned()));
        assert!(!check.is_clean());
    }
}

#[test]
fn removed_words_on_a_page_that_was_not_painted_are_not_enough() {
    for removed in [&[true, true][..], &[true, false]] {
        let check = check_side(&result(removed, false, None), unasked, never);
        assert!(matches!(check, Check::NotJudged(_)), "{check:?}");
    }
}

#[test]
fn a_painted_page_that_cannot_be_judged_keeps_the_side() {
    let check = check_side(&result(&[true], true, None), no_marks, |_| {
        Err("undecodable".to_owned())
    });
    assert_eq!(check, Check::NotJudged("undecodable".to_owned()));
}

/// A grey JPEG of `width` x `height` paper, with an orientation tag if
/// `turned` (EXIF 3, a half turn: the size as shown stays).
fn paper_jpeg(width: u32, height: u32, turned: bool) -> Vec<u8> {
    let png = GrayImage::new(width, height, vec![PAPER; (width * height) as usize])
        .unwrap()
        .png()
        .unwrap();
    let jpeg = DecodedImage::decode(&png).unwrap().jpeg(0.9).unwrap();
    if turned {
        crate::orient::exif::retag(&jpeg, crate::orient::Orientation::Down).unwrap()
    } else {
        jpeg
    }
}

#[test]
fn only_sides_of_one_size_upright_and_read_at_that_size_can_be_judged() {
    let (a, b) = (paper_jpeg(300, 200, false), paper_jpeg(300, 200, false));
    let page = vision_page(300, 200, &[]);
    assert_eq!(judgeable([&a, &b], [&page, &page]), Ok(()));
    // A side a pixel narrower: the pipeline would still clear the sheet, the
    // drop decision does not.
    let narrow = paper_jpeg(299, 200, false);
    let narrow_page = vision_page(299, 200, &[]);
    assert!(judgeable([&a, &narrow], [&page, &narrow_page]).is_err());
    // Vision's page of another size than its side.
    assert!(judgeable([&a, &b], [&page, &vision_page(200, 300, &[])]).is_err());
    // An orientation tag that turns a side, though its size as shown and
    // Vision's page agree with the other side.
    let turned = paper_jpeg(300, 200, true);
    assert!(judgeable([&a, &turned], [&page, &page]).is_err());
    // A header that cannot be read.
    assert!(judgeable([&a, &[1, 2, 3]], [&page, &page]).is_err());
}

/// A 300 dpi page of paper (900 x 600) as a PNG, with strokes at `paper -
/// darkness[k]` in the place of word `k` of the fake Vision page's first
/// line (`vision_page`: line 1 at y 40, words 100 x 30 px, 110 px apart).
fn page_with_faint_words(darkness: &[u8]) -> Vec<u8> {
    const W: usize = 900;
    const H: usize = 600;
    let mut px = vec![PAPER; W * H];
    for (k, &d) in darkness.iter().enumerate() {
        let x0 = 20 + 110 * k;
        // Letter-like strokes: 3 px wide, 5 px apart, 20 px tall.
        for x in (x0 + 10..x0 + 90).step_by(8) {
            for row in 45..65 {
                px[row * W + x..row * W + x + 3].fill(PAPER - d);
            }
        }
    }
    GrayImage::new(900, 600, px).unwrap().png().unwrap()
}

#[test]
fn the_pixel_rule_on_a_painted_page_passes_marks_lighter_than_80_percent_of_the_paper() {
    // Strokes 40 grey levels below the paper pass (the own-mark guard, not
    // the pixel rule, sees such a mark); an undecodable page is an error.
    let params = Params::default();
    let png = page_with_faint_words(&[40, 8]);
    assert_eq!(passes_pixel_rule(&png, &params), Ok(true));
    let png = page_with_faint_words(&[90]);
    assert_eq!(passes_pixel_rule(&png, &params), Ok(false));
    assert!(passes_pixel_rule(&[1, 2, 3], &params).is_err());
}

fn judged(side: usize, partner: usize, check: Check) -> Judged {
    Judged {
        side,
        partner,
        check,
    }
}

#[test]
fn a_clean_side_whose_partner_stays_is_dropped() {
    let j = [
        judged(2, 1, Check::Clean),
        judged(1, 2, Check::OwnMarks),
        judged(4, 3, Check::Clean),
    ];
    assert_eq!(drops(&j, &[]), [2, 4]);
    // Its partner need not have been judged at all.
    assert_eq!(drops(&[judged(6, 5, Check::Clean)], &[]), [6]);
}

#[test]
fn both_sides_of_a_sheet_clean_keeps_both() {
    let j = [judged(1, 2, Check::Clean), judged(2, 1, Check::Clean)];
    assert!(drops(&j, &[]).is_empty());
}

#[test]
fn a_clean_side_whose_partner_is_dropped_otherwise_is_kept() {
    let j = [judged(2, 1, Check::Clean)];
    assert!(drops(&j, &[1]).is_empty());
    // Nor is a side dropped twice.
    assert!(drops(&j, &[2]).is_empty());
}

#[test]
fn only_clean_sides_are_dropped() {
    let j = [
        judged(2, 1, Check::NoWords),
        judged(4, 3, Check::NoneConfirmed),
        judged(6, 5, Check::InkLeft),
        judged(8, 7, Check::NotJudged("stopped".to_owned())),
        judged(9, 9, Check::Clean),
    ];
    assert!(drops(&j, &[]).is_empty(), "a side is not its own partner");
}

const W: u32 = 700;
const H: u32 = 1000;
const PAPER: u8 = 240;

/// A page of paper with `lines` lines of "text" at `level`.
fn page_with_text(level: u8, lines: u32) -> GrayImage {
    let mut px = vec![PAPER; (W * H) as usize];
    for line in 0..lines {
        let y = 100 + line * 40;
        for g in 0..40 {
            for row in y..y + 14 {
                let x = 80 + g * 12;
                px[(row * W + x) as usize..(row * W + x + 5) as usize].fill(level);
            }
        }
    }
    GrayImage::new(W, H, px).expect("a W x H buffer")
}

#[test]
fn show_through_dark_enough_to_fail_the_pixel_rule_may_still_be_show_through() {
    // Strong show-through: 0.75 of the paper level, darker than the pixel
    // rule's 0.8.
    let faint = page_with_text(180, 5);
    let params = Params::default();
    assert!(!assess(&faint, &params).is_blank());
    assert!(may_be_show_through(&faint, &params));
    // Light grey print passes the pre-check too: the bleed-through rule
    // decides about it.
    assert!(may_be_show_through(&page_with_text(150, 5), &params));
}

#[test]
fn black_print_is_never_show_through() {
    let params = Params::default();
    assert!(!may_be_show_through(&page_with_text(30, 5), &params));
    // Nor is one line of it.
    assert!(!may_be_show_through(&page_with_text(30, 1), &params));
    // Nor is a page the pixel rule keeps as no paper at all.
    let dark = GrayImage::new(W, H, vec![90; (W * H) as usize]).unwrap();
    assert!(!may_be_show_through(&dark, &params));
}

#[test]
fn a_blank_page_may_be_show_through() {
    let blank = GrayImage::new(W, H, vec![PAPER; (W * H) as usize]).unwrap();
    assert!(may_be_show_through(&blank, &Params::default()));
}
