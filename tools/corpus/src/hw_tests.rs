//! Tests of the handwriting grading on synthetic pages only. The strokes are drawn curves, not real
//! handwriting: these tests show that the grading separates drawn pen strokes from print, pictures,
//! rules, bar codes and stamps, not that it reads real hands correctly.

use crate::features::PageFeat;
use crate::fixtures::Mark;
use crate::handwriting::NONE;
use crate::hwfix::*;

const PAGE: &str = "handwritten_page";
const FORM: &str = "filled_form";
const NOTE: &str = "annotated";

fn grade(p: &Page) -> PageFeat {
    feat(p)
}

fn is(f: &PageFeat, want: &str, what: &str) {
    assert_eq!(
        f.hw.grade, want,
        "{what}: grade {} scores {:?} mass {:.5} ratio {:.2}",
        f.hw.grade, f.hw.scores, f.hw.mass, f.hw.ratio
    );
}

fn stroke_kinds() -> [(Strokes, &'static str); 2] {
    [(Strokes::Cursive, "cursive"), (Strokes::Scribble, "scribble")]
}

fn inks() -> [([u8; 3], bool, &'static str); 2] {
    [(BLACK, false, "black"), (BLUE, true, "blue")]
}

fn tint(p: &Page, rgb: bool) -> Page {
    if rgb { colour(p) } else { p.clone() }
}

#[test]
fn printed_pages_with_nothing_added_are_not_handwriting() {
    is(&grade(&body_page()), NONE, "body text");
    is(&grade(&form_page()), NONE, "blank form");
    is(&grade(&table_page()), NONE, "table");
    for name in ["rd_1098", "rd_bank_p1", "rd_grocery", "rd_invoice"] {
        if let Some(p) = synth(name) {
            is(&grade(&p), NONE, name);
        }
    }
    // The same pages in colour.
    is(&grade(&colour(&body_page())), NONE, "body text in colour");
}

#[test]
fn skewed_noisy_print_is_not_handwriting() {
    let mut rng = Rng::new(11);
    for (name, base) in [("body", body_page()), ("form", form_page()), ("table", table_page())] {
        for deg in [0.4, 1.2] {
            let mut p = Page { r: rotate(&base.r, deg), lines: base.lines.clone() };
            specks(&mut p.r, &mut rng, 400);
            is(&grade(&p), NONE, &format!("{name} skewed {deg} degrees with specks"));
        }
    }
}

#[test]
fn strokes_in_the_margins_of_a_printed_page_are_annotation() {
    for (kind, kn) in stroke_kinds() {
        for (col, rgb, cn) in inks() {
            let mut rng = Rng::new(7);
            let mut p = tint(&body_page(), rgb);
            margin_notes(&mut p.r, &mut rng, kind, col);
            is(&grade(&p), NOTE, &format!("margin notes, {kn}, {cn}"));
        }
    }
}

#[test]
fn strokes_on_the_field_lines_of_a_form_make_it_a_filled_form() {
    for (kind, kn) in stroke_kinds() {
        for (col, rgb, cn) in inks() {
            let mut rng = Rng::new(7);
            let mut p = tint(&form_page(), rgb);
            field_entries(&mut p.r, &mut rng, kind, col);
            let f = grade(&p);
            is(&f, FORM, &format!("field entries, {kn}, {cn}"));
            assert!(f.hw.scores[1] > f.hw.scores[0] && f.hw.scores[1] > f.hw.scores[2], "form score leads: {:?}", f.hw.scores);
        }
    }
}

#[test]
fn strokes_filling_the_page_are_a_handwritten_page() {
    for (kind, kn) in stroke_kinds() {
        for (col, rgb, cn) in inks() {
            let mut rng = Rng::new(7);
            let mut p = tint(&blank(), rgb);
            fill_page(&mut p.r, &mut rng, kind, col);
            is(&grade(&p), PAGE, &format!("page of strokes, {kn}, {cn}"));
        }
    }
}

#[test]
fn print_style_lines_that_wander_off_their_baseline_are_handwriting() {
    for (col, rgb, cn) in inks() {
        let mut rng = Rng::new(11);
        let mut p = tint(&blank(), rgb);
        let mut lines = Vec::new();
        for k in 0..6 {
            lines.push(printed_hand_line(&mut p.r, &mut rng, 160.0, 300.0 + 70.0 * f64::from(k), 40, col));
        }
        p.lines = lines;
        is(&grade(&p), PAGE, &format!("print-style hand, {cn}"));
    }
}

#[test]
fn pictures_and_graphics_are_not_handwriting() {
    let body = body_page();
    let mut rng = Rng::new(3);
    let mut p = body.clone();
    photo(&mut p.r, &mut rng, 700, 900, 420, 300);
    let f = grade(&p);
    is(&f, NONE, "photo texture");
    assert!(f.graphic_share > 0.02, "the photo counts as graphic: {}", f.graphic_share);
    let mut p = body.clone();
    logo(&mut p.r, 300.0, 1200.0, 60.0);
    is(&grade(&p), NONE, "logo");
    let mut p = body.clone();
    barcode(&mut p.r, &mut rng, 200, 1300, 90, 90);
    is(&grade(&p), NONE, "bar code");
    let mut p = blank();
    grid(&mut p.r, 150, 300, 150, 60, 7, 12);
    is(&grade(&p), NONE, "ruled table lines");
    let mut p = tint(&body, true);
    photo(&mut p.r, &mut rng, 700, 900, 420, 300);
    is(&grade(&p), NONE, "photo texture on a colour scan");
}

#[test]
fn a_stamp_is_not_handwriting() {
    let mut marks = crate::fixtures::docs::contract()[1].clone();
    marks.push(Mark::Text(200.0, 270.0, 18.0, "RECEIVED MAR 3 2014".into()));
    let mut p = printed(&marks);
    border(&mut p.r, 395, 1040, 420, 80, 4);
    is(&grade(&p), NONE, "stamp with a border");
}

#[test]
fn a_signature_alone_is_not_handwriting_but_is_marked() {
    let plain = grade(&printed(&signature_marks(false)));
    is(&plain, NONE, "signature block without ink");
    assert!(!plain.hw.signature_only);
    let signed = grade(&printed(&signature_marks(true)));
    is(&signed, NONE, "signed signature block");
    assert!(signed.hw.signature_only, "a bare signature is marked: {:?}", signed.hw);
}

#[test]
fn strokes_beyond_the_signature_are_still_graded() {
    // A signed page that also carries a page of writing is graded, not taken for a bare signature.
    // (A few small notes on a signature page are not told from a signature: a known limit.)
    let mut rng = Rng::new(7);
    let mut p = printed(&signature_marks(true));
    fill_page(&mut p.r, &mut rng, Strokes::Cursive, BLACK);
    let f = grade(&p);
    assert!(!f.hw.signature_only, "{:?}", f.hw);
    assert_ne!(f.hw.grade, NONE, "{:?}", f.hw);
}

#[test]
fn a_few_lines_off_their_baseline_among_many_are_not_evidence() {
    use crate::handwriting::HwEvidence;
    let ev = |tested, off| HwEvidence { lines_tested: tested, hw_lines: off, ..HwEvidence::default() };
    assert!(!ev(30, 9).lines_count(), "9 of 30 lines is what print does");
    assert!(!ev(3, 2).lines_count(), "two lines are not enough");
    assert!(ev(6, 6).lines_count());
    assert!(ev(10, 5).lines_count());
}

#[test]
fn more_ink_scores_higher_within_a_grade() {
    let mut rng = Rng::new(5);
    let mut few = blank();
    let mut many = blank();
    fill_page(&mut few.r, &mut rng, Strokes::Cursive, BLACK);
    let mut rng = Rng::new(5);
    fill_page(&mut many.r, &mut rng, Strokes::Cursive, BLACK);
    fill_page(&mut many.r, &mut rng, Strokes::Cursive, BLACK);
    assert!(grade(&many).hw.scores[0] >= grade(&few).hw.scores[0]);
}
