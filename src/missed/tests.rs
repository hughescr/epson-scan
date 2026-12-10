mod copies;
mod probes;

use std::sync::atomic::{AtomicUsize, Ordering};

use super::detect::{self, Area, MAX_UNITS};
use super::pixels::{self, Cut, Gray};
use super::*;
use crate::reader::ReadError;
use crate::vision::{Point, Rect};

// ---- a synthetic page --------------------------------------------------------

/// A white page of `width` x `height` grey levels.
struct Sheet {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

impl Sheet {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![255; width * height],
        }
    }

    fn fill(&mut self, x0: usize, y0: usize, x1: usize, y1: usize, level: u8) {
        for y in y0..y1 {
            self.pixels[y * self.width + x0..y * self.width + x1].fill(level);
        }
    }

    /// Text-like ink: vertical strokes 3 px wide every 6 px over the box.
    fn strokes(&mut self, x0: usize, y0: usize, x1: usize, y1: usize, level: u8) {
        let mut x = x0;
        while x + 3 <= x1 {
            self.fill(x, y0, x + 3, y1, level);
            x += 6;
        }
    }

    fn gray(&self) -> Gray<'_> {
        Gray {
            width: self.width,
            height: self.height,
            pixels: &self.pixels,
        }
    }

    fn image(&self) -> GrayImage {
        GrayImage::new(
            u32::try_from(self.width).unwrap(),
            u32::try_from(self.height).unwrap(),
            self.pixels.clone(),
        )
        .unwrap()
    }
}

fn corners(r: Rect) -> [Point; 4] {
    [
        Point { x: r.x, y: r.y },
        Point {
            x: r.x + r.width,
            y: r.y,
        },
        Point {
            x: r.x + r.width,
            y: r.y + r.height,
        },
        Point {
            x: r.x,
            y: r.y + r.height,
        },
    ]
}

fn rect(x: f64, y: f64, width: f64, height: f64) -> Rect {
    Rect {
        x,
        y,
        width,
        height,
    }
}

/// A line of one word per `(text, x, width)`, at `y`, `height` tall.
fn vline(words: &[(&str, f64, f64)], y: f64, height: f64) -> vision::Line {
    let words: Vec<vision::Word> = words
        .iter()
        .map(|&(text, x, width)| {
            let bounds = rect(x, y, width, height);
            vision::Word {
                text: text.to_owned(),
                bounds,
                corners: corners(bounds),
            }
        })
        .collect();
    let x0 = words.first().map_or(0.0, |w| w.bounds.x);
    let x1 = words.last().map_or(0.0, |w| w.bounds.x + w.bounds.width);
    let bounds = rect(x0, y, x1 - x0, height);
    vision::Line {
        text: words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" "),
        candidates: Vec::new(),
        bounds,
        corners: corners(bounds),
        words,
    }
}

/// The pass-1 page: two lines of invented words, 40 px tall, inked on `sheet`.
fn pass1(sheet: &mut Sheet) -> vision::Page {
    let lines = vec![
        vline(
            &[("Mossy", 100.0, 100.0), ("lanterns", 220.0, 160.0)],
            100.0,
            40.0,
        ),
        vline(
            &[("glow", 100.0, 80.0), ("softly", 200.0, 120.0)],
            160.0,
            40.0,
        ),
    ];
    for l in &lines {
        for w in &l.words {
            let b = &w.bounds;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            sheet.strokes(
                b.x as usize,
                b.y as usize + 6,
                (b.x + b.width) as usize,
                (b.y + b.height) as usize - 6,
                20,
            );
        }
    }
    vision::Page {
        width: u32::try_from(sheet.width).unwrap(),
        height: u32::try_from(sheet.height).unwrap(),
        lines,
    }
}

fn png_size(png: &[u8]) -> (f64, f64) {
    let n = |at: usize| f64::from(u32::from_be_bytes(png[at..at + 4].try_into().unwrap()));
    (n(16), n(20))
}

/// A second pass that reads every crop as one word, `Quillwort`, over the
/// middle half of the image across and its middle 0.4 down (inside the
/// crop's page pixels, so both reads of a region agree).
fn reread_quillwort(
    images: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Result<vision::Page, VisionError>> {
    reread_as(images, "Quillwort")
}

fn reread_as(images: &[Vec<u8>], text: &str) -> Vec<Result<vision::Page, VisionError>> {
    images
        .iter()
        .map(|png| {
            let (w, h) = png_size(png);
            Ok(vision::Page {
                width: 0,
                height: 0,
                lines: vec![vline(&[(text, 0.25 * w, 0.5 * w)], 0.3 * h, 0.4 * h)],
            })
        })
        .collect()
}

/// A second pass whose two reads disagree: the enlarged crop reads another
/// word.
fn reread_disagreeing(
    images: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Result<vision::Page, VisionError>> {
    images
        .iter()
        .enumerate()
        .flat_map(|(i, png)| {
            let text = if i % 2 == 0 { "Quillwort" } else { "Quillwork" };
            reread_as(std::slice::from_ref(png), text)
        })
        .collect()
}

fn reread_failing(
    images: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Result<vision::Page, VisionError>> {
    images
        .iter()
        .map(|_| Err(VisionError::UndecodableImage))
        .collect()
}

/// A page with a block of strokes below the pass-1 lines, no word over it.
fn page_with_missed_block(level: u8) -> (Sheet, vision::Page) {
    let mut sheet = Sheet::new(800, 500);
    let page = pass1(&mut sheet);
    sheet.strokes(300, 330, 500, 360, level);
    (sheet, page)
}

// ---- regions -------------------------------------------------------------------

#[test]
fn local_ink_marks_strokes_and_not_paper_or_a_flat_grey() {
    let mut sheet = Sheet::new(120, 60);
    sheet.fill(0, 0, 40, 60, 200); // a flat grey band: no ink
    sheet.strokes(60, 20, 90, 40, 0);
    let ink = detect::local_ink(&sheet.pixels, 120, 60, 10, 16);
    assert!(ink[30 * 120 + 60], "a stroke");
    assert!(!ink[30 * 120 + 64], "the paper between strokes");
    assert!(!ink[30 * 120 + 20], "flat grey is not ink");
    assert!(!ink[5 * 120 + 100], "paper");
}

#[test]
fn a_block_of_uncovered_strokes_is_one_region_and_words_rulings_and_specks_are_not() {
    let (mut sheet, page) = page_with_missed_block(20);
    // A ruling across the page and a speck.
    sheet.fill(20, 440, 780, 442, 0);
    sheet.fill(700, 60, 702, 62, 0);
    let words: Vec<Area> = page
        .lines
        .iter()
        .flat_map(|l| &l.words)
        .map(|w| Area::of(w.bounds.x, w.bounds.y, w.bounds.width, w.bounds.height))
        .collect();
    let found = detect::detect(&sheet.pixels, sheet.width, sheet.height, &words);
    assert!((found.line_height - 40.0).abs() < 1e-9);
    assert_eq!(found.units.len(), 1, "{:?}", found.units);
    let unit = &found.units[0].area;
    assert!(
        unit.x0 >= 299.0 && unit.x1 <= 501.0 && unit.y0 >= 329.0 && unit.y1 <= 361.0,
        "{unit:?}"
    );
    // The ruling is not ink in the mask; the strokes are.
    assert!(!found.ink.get(400, 441));
    assert!(found.ink.get(301, 345));
}

#[test]
fn line_height_falls_back_to_the_page_height_and_is_clamped() {
    assert!((detect::line_height(&[], 3300) - 30.0).abs() < 1e-9);
    assert!((detect::line_height(&[], 500) - 12.0).abs() < 1e-9);
    let tall = [Area::of(0.0, 0.0, 10.0, 400.0)];
    assert!((detect::line_height(&tall, 3300) - 120.0).abs() < 1e-9);
}

#[test]
fn diagonal_pixels_are_one_component_and_apart_pixels_two() {
    let (w, h) = (6, 4);
    let mut mask = vec![false; w * h];
    for (x, y) in [(0, 0), (1, 1), (2, 2), (5, 0)] {
        mask[y * w + x] = true;
    }
    let found = detect::components(&mask, w, h, detect::MAX_RUNS).unwrap();
    assert_eq!(found.len(), 2, "{found:?}");
    assert_eq!((found[0].x0, found[0].x1, found[0].area), (0, 3, 3));
}

#[test]
fn at_most_max_units_regions_are_read_the_heaviest() {
    // Many separate stroke blocks on a large page with no words.
    let mut sheet = Sheet::new(2400, 2400);
    let mut n = 0;
    for row in 0..12 {
        for col in 0..10 {
            let (x, y) = (40 + col * 230, 40 + row * 190);
            let wide = if row == 0 && col == 0 { 200 } else { 60 };
            sheet.strokes(x, y, x + wide, y + 30, 0);
            n += 1;
        }
    }
    let found = detect::detect(&sheet.pixels, sheet.width, sheet.height, &[]);
    assert_eq!(found.found, n);
    assert_eq!(found.units.len(), MAX_UNITS);
    assert!(
        found.units.iter().any(|u| u.area.x1 - u.area.x0 > 150.0),
        "the heaviest kept"
    );
}

// ---- crops ---------------------------------------------------------------------

#[test]
fn a_small_crop_is_padded_with_its_paper_and_maps_back_to_the_page() {
    let mut sheet = Sheet::new(200, 100);
    sheet.fill(0, 0, 200, 100, 230);
    sheet.fill(50, 40, 60, 50, 0);
    let cut = Cut::around(&Area::of(50.0, 40.0, 10.0, 10.0), 5.0, 200, 100).unwrap();
    assert_eq!((cut.x0, cut.y0, cut.x1, cut.y1), (45, 35, 65, 55));
    let crop = pixels::plain(sheet.gray(), cut);
    assert_eq!((crop.width, crop.height), (96, 96));
    assert_eq!((crop.pad_left, crop.pad_top), (38, 38));
    assert_eq!(crop.pixels[0], 230, "padded with the crop's paper");
    assert_eq!(
        crop.pixels[(38 + 5) * 96 + 38 + 5],
        0,
        "the ink, shifted by the pad"
    );
    let back = crop.to_page(43.0, 43.0, 10.0, 10.0);
    assert!((back.x0 - 50.0).abs() < 1e-9 && (back.y0 - 40.0).abs() < 1e-9);
    let big = pixels::doubled(&crop);
    assert_eq!((big.width, big.height, big.scale), (192, 192, 2));
    assert_eq!(big.pixels[0], 230, "a flat region keeps its level");
    let back = big.to_page(86.0, 86.0, 20.0, 20.0);
    assert!((back.x0 - 50.0).abs() < 1e-9 && (back.width() - 10.0).abs() < 1e-9);
    // Cut rejects an area off the page or without pixels.
    assert!(Cut::around(&Area::of(500.0, 500.0, 10.0, 10.0), 0.0, 200, 100).is_none());
    assert!(Cut::around(&Area::of(f64::NAN, 0.0, 10.0, 10.0), 0.0, 200, 100).is_none());
}

#[test]
fn percentile_contrast_and_ink_share_measure_what_they_say() {
    assert_eq!(pixels::percentile([0, 10, 20, 30, 40], 0.5), 20);
    assert_eq!(pixels::percentile([7u8; 0], 0.5), u8::MAX);
    let (sheet, page) = page_with_missed_block(20);
    let word = &page.lines[0].words[0].bounds;
    let area = Area::of(word.x, word.y, word.width, word.height);
    assert_eq!(pixels::contrast(sheet.gray(), &area, 10.0), Some(235.0));
    let faint = Sheet {
        pixels: sheet
            .pixels
            .iter()
            .map(|&p| if p < 128 { 200 } else { p })
            .collect(),
        ..Sheet::new(sheet.width, sheet.height)
    };
    assert_eq!(pixels::contrast(faint.gray(), &area, 10.0), Some(55.0));
    let words: Vec<Area> = vec![area];
    let found = detect::detect(&sheet.pixels, sheet.width, sheet.height, &words);
    let share = pixels::ink_share(&found.ink, &Area::of(300.0, 330.0, 200.0, 30.0));
    assert!((share.columns - 0.5).abs() < 0.02, "{share:?}");
    assert!(share.fill > 0.4 && share.fill < 0.55, "{share:?}");
}

// ---- tokens --------------------------------------------------------------------

#[test]
fn noise_mask_risky_and_script_tokens() {
    for t in [".", "—", "......", "|", "··", "_"] {
        assert!(is_noise(t), "{t}");
    }
    for t in ["a", "Fern", "3", "x9", "$", "&", "%"] {
        assert!(!is_noise(t), "{t}");
    }
    for t in [
        "****1234",
        "#12",
        "XXX-XX-4417",
        "xx/xx",
        "•",
        "a_b",
        "●●●",
        "××××1234",
        "✱✱✱✱",
        "∗∗∗-1234",
        "▪▪▪▪5678",
        "XXX",
        "xxx9",
    ] {
        assert!(is_mask(t), "{t}");
    }
    for t in ["Exit", "box", "X-ray", "1234"] {
        assert!(!is_mask(t), "{t}");
    }
    for t in ["7", "ab", "12.50", "A1", "\u{bd}"] {
        assert!(is_risky(t), "{t}");
    }
    for t in ["Fern", "and", "the"] {
        assert!(!is_risky(t), "{t}");
    }
    assert!(is_foreign_letter('Ж') && is_foreign_letter('Ω'));
    assert!(!is_foreign_letter('é') && !is_foreign_letter('ŵ') && !is_foreign_letter('7'));
}

/// One known word of a band.
fn known(text: &str, x: f64, member: Option<usize>) -> Known {
    Known {
        text: text.to_owned(),
        x,
        member,
    }
}

#[test]
fn the_witness_must_hold_the_token_exactly_as_a_whole_word() {
    let one = |text: &str| vec![known(text, 10.0, Some(0))];
    assert_eq!(confirm(&one("1042"), "Ledger 1042 closed"), [0]);
    // The known words are NFC (a candidate's text is); the reading is made
    // so.
    assert_eq!(
        confirm(&one(&nfc("e\u{301}t\u{e9}")), "e\u{301}t\u{e9}"),
        [0],
        "NFC on both"
    );
    // Exact: no trimming, no substring, signs and currency count.
    for (token, reading) in [
        ("1042", "Ledger 10420"),
        ("7", "17 apples"),
        ("ab", ""),
        ("12", "2012"),
        ("-12", "+12"),
        ("$12", "€12"),
        ("$12.50", "Total: 12.50"),
        ("12.50", "Total $12.50."),
        ("1234", "••••1234"),
    ] {
        assert!(
            confirm(&one(token), reading).is_empty(),
            "{token} {reading}"
        );
    }
    // A mask token next to it: nothing.
    assert!(confirm(&one("1234"), "card •••• 1234").is_empty());
    assert!(confirm(&one("1234"), "card XXXX 1234").is_empty());
    assert!(confirm(&one("1234"), "1234 ****").is_empty());
}

#[test]
fn one_witness_occurrence_confirms_one_known_word_in_order() {
    // Two candidates `12` and one `12` in the reading: neither.
    let two = vec![known("12", 10.0, Some(0)), known("12", 50.0, Some(1))];
    assert!(confirm(&two, "12 apples").is_empty());
    assert_eq!(confirm(&two, "12 and 12"), [0, 1]);
    // A pass-1 word `12` in the band takes the one occurrence.
    let beside = vec![known("12", 10.0, None), known("12", 50.0, Some(3))];
    assert!(confirm(&beside, "12 apples").is_empty());
    assert_eq!(confirm(&beside, "12 or 12"), [3]);
    // The known words must come in their order: `9` before `12`.
    let ordered = vec![known("9", 10.0, Some(0)), known("12", 50.0, Some(1))];
    assert_eq!(confirm(&ordered, "9 x 12"), [0, 1]);
    assert!(confirm(&ordered, "12 x 9").is_empty());
}

#[test]
fn a_witness_reading_of_several_lines_counts_only_the_line_of_the_bands_words() {
    let one = vec![known("12", 10.0, Some(0))];
    // A lone word: which line is its own cannot be told.
    assert!(confirm(&one, "2012\n12").is_empty());
    assert!(confirm(&one, "12\n12").is_empty());
    // With neighbours, the line that holds them is used, and only it.
    let band = vec![
        known("Fees", 0.0, None),
        known("12", 40.0, Some(5)),
        known("paid", 80.0, None),
    ];
    assert_eq!(confirm(&band, "Total 9\nFees 12 paid"), [5]);
    assert!(confirm(&band, "Fees 13 paid\nTotal 12").is_empty());
    // Two lines that hold as many: nothing.
    assert!(confirm(&band, "Fees 12\nFees paid").is_empty());
}

fn read(text: &str, x: f64) -> Read {
    Read {
        text: text.to_owned(),
        area: Area::of(x, 10.0, 50.0, 20.0),
        turned: false,
        piece: 0,
    }
}

#[test]
fn reads_agree_only_one_to_one_on_equal_text_at_overlapping_boxes() {
    let plain = vec![
        read("Fern", 0.0),
        read("moss", 100.0),
        read("lichen", 200.0),
    ];
    let doubled = vec![
        read("Fern", 4.0),
        read("mass", 100.0),
        read("lichen", 400.0),
    ];
    let agreed = agree(&plain, &doubled);
    let texts: Vec<&str> = agreed.iter().map(|r| r.text.as_str()).collect();
    assert_eq!(texts, ["Fern"]);
    assert!(
        (agreed[0].area.x0 - 0.0).abs() < 1e-9,
        "the plain read's box"
    );

    // One enlarged word over two plain words of its text vouches for
    // neither (the reviewer's "one doubled detection votes twice").
    let wide = Read {
        area: Area::of(0.0, 10.0, 110.0, 20.0),
        ..read("False", 0.0)
    };
    let narrow = [
        Read {
            area: Area::of(0.0, 10.0, 50.0, 20.0),
            ..read("False", 0.0)
        },
        Read {
            area: Area::of(60.0, 10.0, 50.0, 20.0),
            ..read("False", 0.0)
        },
    ];
    assert!(agree(&narrow, std::slice::from_ref(&wide)).is_empty());
    assert!(agree(std::slice::from_ref(&wide), &narrow).is_empty());

    // Either read turned: the agreed word is turned.
    let turned = Read {
        turned: true,
        ..read("Fern", 4.0)
    };
    assert!(agree(&[read("Fern", 0.0)], std::slice::from_ref(&turned))[0].turned);
    assert!(agree(&[turned], &[read("Fern", 0.0)])[0].turned);
}

#[test]
fn united_reads_leave_out_pass1_words_and_clashing_reads() {
    // A read over a pass-1 word, and a second copy of a read (pieces' crops
    // overlap), go; two reads at one place with other text both go.
    let pass1 = [Area::of(100.0, 10.0, 50.0, 20.0)];
    let kept = unite(
        vec![read("Fern", 0.0), read("Fern", 2.0), read("moss", 100.0)],
        &pass1,
    );
    assert_eq!(kept.len(), 1);
    let clash = unite(vec![read("Fern", 0.0), read("Fem", 2.0)], &[]);
    assert!(clash.is_empty(), "{clash:?}");
}

#[test]
fn a_fragment_is_a_piece_of_a_word_on_its_row_or_touches_one() {
    let words = vec![("Department".to_owned(), Area::of(100.0, 100.0, 200.0, 40.0))];
    let read = |text: &str, x: f64, y: f64| Read {
        text: text.to_owned(),
        area: Area::of(x, y, 60.0, 40.0),
        turned: false,
        piece: 0,
    };
    assert!(
        is_fragment(&read("Depart", 320.0, 100.0), &words, 40.0),
        "a piece, near"
    );
    assert!(
        is_fragment(&read("Hello", 300.0, 100.0), &words, 40.0),
        "touching"
    );
    assert!(
        !is_fragment(&read("Hello", 301.0, 100.0), &words, 40.0),
        "a gap"
    );
    assert!(
        !is_fragment(&read("Hello", 320.0, 100.0), &words, 40.0),
        "a word of its own"
    );
    assert!(
        !is_fragment(&read("Depart", 400.0, 100.0), &words, 40.0),
        "too far"
    );
    assert!(
        !is_fragment(&read("Depart", 320.0, 300.0), &words, 40.0),
        "another row"
    );
}

#[test]
fn the_cap_follows_the_pass1_count() {
    assert_eq!(page_cap(0), CAP_EMPTY);
    assert_eq!(page_cap(10), CAP_FLOOR);
    assert_eq!(page_cap(1000), 500);
}

#[test]
fn finish_drops_the_faintest_over_the_cap_and_counts_every_gate() {
    let candidate = |text: &str, gate: Option<Gate>, contrast: f64| Candidate {
        text: text.to_owned(),
        area: Area::of(0.0, 0.0, 10.0, 10.0),
        gate,
        risky: false,
        admitted: None,
        witness: None,
        contrast: Some(contrast),
        ink: pixels::InkShare::default(),
        aspect: 0.5,
    };
    let mut candidates: Vec<Candidate> = (0..CAP_FLOOR + 2)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            candidate("word", None, 1.0 + i as f64)
        })
        .collect();
    candidates.push(candidate(".", Some(Gate::Noise), 1.0));
    let outcome = finish(Plan {
        candidates,
        pass1: 4,
        ..Plan::default()
    });
    assert_eq!(outcome.report.added, CAP_FLOOR);
    assert_eq!(outcome.report.dropped[Gate::Cap.index()], 2);
    assert_eq!(outcome.report.dropped[Gate::Noise.index()], 1);
    // The two faintest (contrast 1 and 2) went.
    assert_eq!(outcome.candidates[0].gate, Some(Gate::Cap));
    assert_eq!(outcome.candidates[1].gate, Some(Gate::Cap));
    assert_eq!(outcome.candidates[2].gate, None);
}

// ---- one page through the gates --------------------------------------------------

/// [`plan_page`] at the default limits.
fn plan(
    page: &vision::Page,
    gray: Option<&GrayImage>,
    action: Option<Action>,
    reread: Reread,
) -> Plan {
    plan_page(page, gray, action, reread, &Limits::default())
}

#[test]
fn a_block_both_reads_agree_on_is_added() {
    let (sheet, page) = page_with_missed_block(20);
    let plan = plan(&page, Some(&sheet.image()), None, reread_quillwort);
    assert_eq!(plan.report.regions_read, 1);
    assert_eq!(plan.report.images, 2);
    assert_eq!(plan.report.candidates, 1);
    assert!(plan.bands.is_empty(), "not a risky word");
    let outcome = finish(plan);
    let added: Vec<&str> = outcome.added().map(|(_, c)| c.text.as_str()).collect();
    assert_eq!(added, ["Quillwort"]);
    assert_eq!(outcome.report.added_text, ["Quillwort"]);
    let c = &outcome.candidates[0];
    assert!(c.area.y0 > 320.0 && c.area.y1 < 370.0, "{:?}", c.area);
    assert!(c.contrast.is_some_and(|r| r > 0.9));
}

#[test]
fn reads_that_disagree_give_no_candidate() {
    let (sheet, page) = page_with_missed_block(20);
    let plan = plan(&page, Some(&sheet.image()), None, reread_disagreeing);
    assert_eq!(plan.report.candidates, 0);
}

#[test]
fn faint_print_is_a_ghost() {
    // Show-through: the block is far lighter than the page's text.
    let (sheet, page) = page_with_missed_block(190);
    let outcome = finish(plan(&page, Some(&sheet.image()), None, reread_quillwort));
    assert_eq!(outcome.report.added, 0);
    assert_eq!(outcome.candidates[0].gate, Some(Gate::Ghost));
}

#[test]
fn a_page_that_cannot_be_tried_says_why() {
    let (sheet, page) = page_with_missed_block(20);
    let image = sheet.image();
    let unclear = plan(&page, Some(&image), Some(Action::Unclear), reread_quillwort);
    assert_eq!(unclear.report.skipped, Some(Skip::Orientation));
    assert_eq!(
        plan(&page, None, None, reread_quillwort).report.skipped,
        Some(Skip::Decode)
    );
    let failed = plan(&page, Some(&image), None, reread_failing);
    assert_eq!(failed.report.skipped, Some(Skip::Vision));
    // Too little text to tell the orientation: tried, every word risky.
    let little = plan(
        &page,
        Some(&image),
        Some(Action::LittleText),
        reread_quillwort,
    );
    assert_eq!(little.report.skipped, None);
    assert!(little.candidates.iter().all(|c| c.risky));
    // A pass-1 box that is not finite: not tried.
    let mut broken = page.clone();
    broken.lines[0].words[0].bounds.x = f64::NAN;
    assert_eq!(
        plan(&broken, Some(&image), None, reread_quillwort)
            .report
            .skipped,
        Some(Skip::Geometry)
    );
}

static REREADS: AtomicUsize = AtomicUsize::new(0);

fn reread_counted(
    images: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Result<vision::Page, VisionError>> {
    REREADS.fetch_add(1, Ordering::SeqCst);
    reread_quillwort(images, None)
}

#[test]
fn a_stopped_run_makes_no_vision_call() {
    let (sheet, page) = page_with_missed_block(20);
    let stop = AtomicBool::new(true);
    let limits = Limits {
        stop: Some(&stop),
        ..Limits::default()
    };
    let before = REREADS.load(Ordering::SeqCst);
    let stopped = plan_page(&page, Some(&sheet.image()), None, reread_counted, &limits);
    assert_eq!(stopped.report.skipped, Some(Skip::Stopped));
    assert_eq!(REREADS.load(Ordering::SeqCst), before);
}

/// A witness reader: reads every band as `reply`, and counts its calls.
struct Witness {
    reply: Option<&'static str>,
    calls: AtomicUsize,
    items: AtomicUsize,
}

impl Witness {
    fn new(reply: Option<&'static str>) -> Self {
        Self {
            reply,
            calls: AtomicUsize::new(0),
            items: AtomicUsize::new(0),
        }
    }
}

impl Reader for Witness {
    fn name(&self) -> &'static str {
        "engine:paddle"
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(2)
    }
    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        self.reply
            .map(str::to_owned)
            .ok_or_else(|| ReadError::Protocol("no reply".into()))
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.items.fetch_add(items.len(), Ordering::SeqCst);
        items
            .iter()
            .map(|i| self.read(i.image, i.media_type))
            .collect()
    }
}

/// The plans of three copies of a page where Vision read nothing: every
/// word needs a witness.
fn empty_page_plans(reread: Reread) -> Vec<Option<Plan>> {
    let mut sheet = Sheet::new(800, 500);
    sheet.strokes(300, 330, 500, 360, 20);
    let page = vision::Page {
        width: 800,
        height: 500,
        lines: Vec::new(),
    };
    (0..3)
        .map(|_| Some(plan(&page, Some(&sheet.image()), None, reread)))
        .collect()
}

/// Every plan finished: its added words' text.
fn added_after(plans: Vec<Option<Plan>>) -> Vec<Vec<String>> {
    plans
        .into_iter()
        .flatten()
        .map(|p| finish(p).report.added_text)
        .collect()
}

#[test]
fn on_a_page_without_words_every_word_needs_the_witness_read_in_batches_across_pages() {
    let mut plans = empty_page_plans(reread_quillwort);
    assert!(
        plans
            .iter()
            .flatten()
            .all(|p| p.bands.len() == 1 && p.candidates[0].risky)
    );
    let paddle = Witness::new(Some("a Quillwort leaf"));
    // Whole batches only: two of the three bands, the third waits.
    witness(&mut plans, Some((&paddle, 2)), 300.0, None, true);
    assert_eq!(paddle.calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        plans.iter().flatten().map(|p| p.waiting().0).sum::<usize>(),
        1
    );
    witness(&mut plans, Some((&paddle, 2)), 300.0, None, false);
    assert_eq!(paddle.calls.load(Ordering::SeqCst), 2);
    assert_eq!(paddle.items.load(Ordering::SeqCst), 3);
    for plan in plans.into_iter().flatten() {
        assert!(plan.bands.iter().all(|b| b.png.is_none()), "images freed");
        let outcome = finish(plan);
        assert_eq!(outcome.report.added, 1);
        assert_eq!(
            outcome.candidates[0].witness.as_deref(),
            Some("engine:paddle")
        );
    }
}

#[test]
fn without_a_witness_or_with_one_that_reads_otherwise_risky_words_go() {
    let none = vec![Vec::<String>::new(); 3];
    // No reader at all: no band is made, and finish drops the words.
    let (sheet, _) = page_with_missed_block(20);
    let page = vision::Page {
        width: 800,
        height: 500,
        lines: Vec::new(),
    };
    let unwitnessed = Limits {
        witness: false,
        ..Limits::default()
    };
    let lone = plan_page(
        &page,
        Some(&sheet.image()),
        None,
        reread_quillwort,
        &unwitnessed,
    );
    assert!(lone.bands.is_empty() && lone.candidates[0].risky);
    assert_eq!(finish(lone).candidates[0].gate, Some(Gate::Witness));

    let mut plans = empty_page_plans(reread_quillwort);
    witness(&mut plans, None, 300.0, None, false);
    assert_eq!(added_after(plans), none);

    let mut plans = empty_page_plans(reread_quillwort);
    let other = Witness::new(Some("Quillworts"));
    witness(&mut plans, Some((&other, 2)), 300.0, None, false);
    assert_eq!(added_after(plans), none);

    let mut plans = empty_page_plans(reread_quillwort);
    let failing = Witness::new(None);
    witness(&mut plans, Some((&failing, 2)), 300.0, None, false);
    assert_eq!(added_after(plans), none);

    // Stopped: no call, every risky word goes.
    let mut plans = empty_page_plans(reread_quillwort);
    let stopped = Witness::new(Some("Quillwort"));
    let stop = AtomicBool::new(true);
    witness(&mut plans, Some((&stopped, 2)), 300.0, Some(&stop), false);
    assert_eq!(stopped.calls.load(Ordering::SeqCst), 0);
    assert_eq!(added_after(plans), none);

    // The library order without the witness step: finish alone drops them
    // (the reviewer's "public finish without witness").
    let plans = empty_page_plans(reread_quillwort);
    assert_eq!(added_after(plans), none);
}

#[test]
fn the_witness_reader_is_the_first_batching_paddle_engine() {
    struct Named(&'static str, Option<usize>);
    impl Reader for Named {
        fn name(&self) -> &str {
            self.0
        }
        fn batch_limit(&self) -> Option<usize> {
            self.1
        }
        fn read(&self, _: &[u8], _: &str) -> Result<String, ReadError> {
            Ok(String::new())
        }
    }
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Named("engine:ovis", Some(8))),
        Box::new(Named("lmstudio:paddleocr-vl", None)),
        Box::new(Named("engine:paddle", Some(48))),
    ];
    assert_eq!(witness_reader(&readers), Some((2, 48)));
    assert_eq!(witness_reader(&readers[..2]), None);
}

// ---- placing the added words ----------------------------------------------------

fn outcome_of(words: &[(&str, Area)]) -> Outcome {
    Outcome {
        report: Report::default(),
        candidates: words
            .iter()
            .map(|&(text, area)| Candidate {
                text: text.to_owned(),
                area,
                gate: None,
                risky: false,
                admitted: None,
                witness: None,
                contrast: None,
                ink: pixels::InkShare::default(),
                aspect: 0.5,
            })
            .collect(),
        line_height: 40.0,
        pass1: 0,
    }
}

#[test]
fn nothing_is_added_where_bleed_through_was_removed() {
    // A word of 200 x 40 at (100, 100) was removed as bleed-through; its
    // zone is grown by 0.2 x 40 = 8 px.
    let removed = [crate::vision::Rect {
        x: 100.0,
        y: 100.0,
        width: 200.0,
        height: 40.0,
    }];
    let page = |words: &[(&str, Area)]| Plan {
        candidates: outcome_of(words).candidates,
        pass1: 10,
        line_height: 40.0,
        ..Plan::default()
    };
    let words = [
        // Inside it.
        ("ghost", Area::of(150.0, 105.0, 60.0, 30.0)),
        // Its centre in the grown zone, just past the box.
        ("edge", Area::of(290.0, 110.0, 30.0, 20.0)),
        // A third of it over the zone, its centre outside.
        ("near", Area::of(290.0, 100.0, 54.0, 40.0)),
        // Elsewhere.
        ("kept", Area::of(400.0, 100.0, 60.0, 40.0)),
    ];
    let evidence = Evidence::default().removed(&removed);
    let outcome = finish_with(page(&words), &evidence);
    let gates: Vec<Option<Gate>> = outcome.candidates.iter().map(|c| c.gate).collect();
    assert_eq!(gates, [Some(Gate::Ghost), Some(Gate::Ghost), None, None]);
    assert_eq!(outcome.added().count(), 2);
    assert_eq!(outcome.report.dropped[Gate::Ghost.index()], 2);
    // No removed words: nothing changes.
    let untouched = finish_with(page(&words[..1]), &Evidence::default().removed(&[]));
    assert_eq!(untouched.candidates[0].gate, None);
}

fn pline(words: &[(&str, f64)], y: f64) -> pdf::Line {
    let words: Vec<pdf::Word> = words
        .iter()
        .map(|&(t, x)| pdf::Word::new(t, x, y, 60.0, 40.0))
        .collect();
    let baseline = pdf::Baseline {
        start: (words[0].x, y + 40.0),
        end: (words[words.len() - 1].x + 60.0, y + 40.0),
    };
    pdf::Line::new(words, baseline, 40.0)
}

#[test]
fn an_added_word_joins_its_row_in_order_or_becomes_a_line_in_reading_order() {
    let lines = vec![
        pline(&[("Mossy", 100.0), ("glow", 300.0)], 100.0),
        pline(&[("Fern", 100.0)], 300.0),
    ];
    let outcome = outcome_of(&[
        ("lanterns", Area::of(180.0, 102.0, 90.0, 38.0)),
        ("under", Area::of(120.0, 200.0, 70.0, 40.0)),
        ("far", Area::of(2000.0, 200.0, 50.0, 40.0)),
    ]);
    let composed = compose(lines, &outcome);
    let texts: Vec<Vec<&str>> = composed
        .iter()
        .map(|l| l.words.iter().map(|w| w.text.as_str()).collect())
        .collect();
    assert_eq!(
        texts,
        [
            vec!["Mossy", "lanterns", "glow"],
            vec!["under"],
            vec!["Fern"],
            vec!["far"],
        ]
    );
    let ids: Vec<Option<u32>> = composed[0].words.iter().map(|w| w.added).collect();
    assert_eq!(ids, [None, Some(0), None]);
    assert_eq!(composed[1].words[0].added, Some(1));
}

#[test]
fn the_report_line_holds_counts_and_text_only_when_asked() {
    struct Shown<'a>(&'a Report, bool);
    impl std::fmt::Display for Shown<'_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            self.0.write(f, self.1)
        }
    }
    let mut report = Report {
        regions: 3,
        regions_read: 3,
        images: 6,
        candidates: 4,
        added: 2,
        bands: 1,
        added_text: vec!["Quillwort".to_owned(), "1042".to_owned()],
        ..Report::default()
    };
    report.dropped[Gate::Ghost.index()] = 2;
    let plain = Shown(&report, false).to_string();
    assert!(
        plain.contains("4 candidates, 2 added; dropped: ghost 2"),
        "{plain}"
    );
    assert!(!plain.contains("Quillwort"), "{plain}");
    let shown = Shown(&report, true).to_string();
    assert!(shown.ends_with("added: Quillwort | 1042"), "{shown}");
    report.skipped = Some(Skip::Orientation);
    assert_eq!(
        Shown(&report, false).to_string(),
        "missed words: not tried (orientation uncertain)"
    );
    report.skipped = Some(Skip::VisionTimeout);
    assert_eq!(
        Shown(&report, true).to_string(),
        "missed words: skipped: Vision timeout (a crop re-read of the missed-words stage did \
         not answer within its limit, twice; 3 regions, 6 images sent; no word added)"
    );
}

/// The second pass, where the second image of every call did not answer in
/// time (twice: what the watched pool gives).
fn reread_timing_out(
    images: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Result<vision::Page, VisionError>> {
    let mut read = reread_quillwort(images, None);
    if let Some(second) = read.get_mut(1) {
        *second = Err(VisionError::TimedOut {
            limit: std::time::Duration::from_secs(130),
            read: vision::ReadKind::Page,
        });
    }
    read
}

#[test]
fn a_crop_read_that_timed_out_skips_the_page_and_adds_nothing() {
    let (sheet, page) = page_with_missed_block(20);
    let plan = plan(&page, Some(&sheet.image()), None, reread_timing_out);
    assert_eq!(plan.report.skipped, Some(Skip::VisionTimeout));
    assert_eq!(plan.report.images, 2, "the reads were sent");
    let outcome = finish(plan);
    assert_eq!(outcome.report.added, 0);
    assert_eq!(outcome.added().count(), 0);
}
