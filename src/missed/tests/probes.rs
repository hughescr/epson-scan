//! The independent review's probes of `--recover-missed`, each kept as a
//! regression test: a page of known ink, a second Vision pass that returns
//! chosen words at chosen places in each crop, and a witness that returns a
//! chosen reading.

use std::cell::RefCell;

use super::super::detect::{self, Area};
use super::super::pixels::{self, Cut, Gray};
use super::super::*;
use crate::reader::ReadError;
use crate::vision::{Point, Rect};

/// A word the second pass returns: its text, its box on the page, and the
/// angle of its line in degrees.
#[derive(Clone)]
struct Spec {
    text: String,
    area: Area,
    angle: f64,
}

fn spec(text: &str, x: f64, y: f64, w: f64, h: f64, angle: f64) -> Spec {
    Spec {
        text: text.to_owned(),
        area: Area::of(x, y, w, h),
        angle,
    }
}

thread_local! {
    /// The words each image of the next second pass returns, in its
    /// pixels.
    static READS: RefCell<Vec<Vec<Spec>>> = const { RefCell::new(Vec::new()) };
}

/// A line of one word, turned by its angle about its top-left corner.
fn line(s: &Spec) -> vision::Line {
    let Area { x0, x1, y0, y1 } = s.area;
    let bounds = Rect {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    };
    let (sin, cos) = s.angle.to_radians().sin_cos();
    let project = |x: f64, y: f64| Point {
        x: x0 + x * cos - y * sin,
        y: y0 + x * sin + y * cos,
    };
    let corners = [
        project(0.0, 0.0),
        project(bounds.width, 0.0),
        project(bounds.width, bounds.height),
        project(0.0, bounds.height),
    ];
    let words = vec![vision::Word {
        text: s.text.clone(),
        bounds,
        corners,
    }];
    vision::Line {
        text: s.text.clone(),
        bounds,
        corners,
        words,
        candidates: Vec::new(),
    }
}

fn reread(
    images: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Result<vision::Page, VisionError>> {
    READS.with_borrow(|all| {
        assert_eq!(all.len(), images.len(), "one script per image");
        all.iter()
            .zip(images)
            .map(|(specs, png)| {
                let n = |at: usize| u32::from_be_bytes(png[at..at + 4].try_into().unwrap());
                Ok(vision::Page {
                    width: n(16),
                    height: n(20),
                    lines: specs.iter().map(line).collect(),
                })
            })
            .collect()
    })
}

/// Text-like ink: strokes 2 pixels wide every 5 over the box, 2 pixels in
/// from its top and bottom.
fn strokes(pixels: &mut [u8], stride: usize, (x0, y0, w, h): (usize, usize, usize, usize)) {
    for row in pixels.chunks_exact_mut(stride).skip(y0 + 2).take(h - 4) {
        for x in (x0..x0 + w).step_by(5) {
            row[x..(x + 2).min(x0 + w)].fill(20);
        }
    }
}

/// A probe page: `pixels` with the pass-1 words `base`, and the second
/// pass scripted to return, for `(region, scale, word)`, the word (given on
/// the page) in that region's crop at that scale. The page and its image.
fn setup(
    pixels: Vec<u8>,
    (width, height): (usize, usize),
    base: &[Spec],
    outputs: &[(usize, usize, Spec)],
) -> (vision::Page, GrayImage, usize) {
    let boxes: Vec<Area> = base.iter().map(|s| s.area).collect();
    let found = detect::detect(&pixels, width, height, &boxes);
    let gray = Gray {
        width,
        height,
        pixels: &pixels,
    };
    let mut all = vec![Vec::new(); found.units.len() * 2];
    for (unit, scale, original) in outputs {
        let cut = Cut::around(
            &found.units[*unit].area,
            0.6 * found.line_height,
            width,
            height,
        )
        .unwrap();
        let crop = pixels::plain(gray, cut);
        #[allow(clippy::cast_precision_loss)]
        let to_crop = |x: f64, y: f64| {
            let s = *scale as f64;
            (
                (x - cut.x0 as f64 + crop.pad_left as f64) * s,
                (y - cut.y0 as f64 + crop.pad_top as f64) * s,
            )
        };
        let (x, y) = to_crop(original.area.x0, original.area.y0);
        #[allow(clippy::cast_precision_loss)]
        let s = *scale as f64;
        all[unit * 2 + scale - 1].push(spec(
            &original.text,
            x,
            y,
            original.area.width() * s,
            original.area.height() * s,
            original.angle,
        ));
    }
    READS.with_borrow_mut(|cell| *cell = all);
    let page = vision::Page {
        width: u32::try_from(width).unwrap(),
        height: u32::try_from(height).unwrap(),
        lines: base.iter().map(line).collect(),
    };
    let image = GrayImage::new(
        u32::try_from(width).unwrap(),
        u32::try_from(height).unwrap(),
        pixels,
    )
    .unwrap();
    (page, image, found.units.len())
}

/// A witness that reads every band as one text.
struct Paddle(&'static str);

impl Reader for Paddle {
    fn name(&self) -> &'static str {
        "engine:paddle"
    }
    fn read(&self, _: &[u8], _: &str) -> Result<String, ReadError> {
        Ok(self.0.into())
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(8)
    }
}

/// The page through every step, with `paddle` as the witness if given.
fn outcome(page: &vision::Page, image: &GrayImage, paddle: Option<&dyn Reader>) -> Outcome {
    let mut plans = [Some(plan_page(
        page,
        Some(image),
        None,
        reread,
        &Limits::default(),
    ))];
    witness(&mut plans, paddle.map(|p| (p, 8)), 300.0, None, false);
    finish(plans[0].take().unwrap())
}

const W: usize = 350;
const H: usize = 230;

/// The review's page: a pass-1 word `Mossy`, and unread ink at
/// (120, 105), 54 x 24.
fn mossy() -> (Vec<u8>, Vec<Spec>) {
    let mut gray = vec![255; W * H];
    strokes(&mut gray, W, (30, 20, 65, 24));
    strokes(&mut gray, W, (120, 105, 54, 24));
    (gray, vec![spec("Mossy", 30.0, 20.0, 65.0, 24.0, 0.0)])
}

/// Both reads of the unread ink give `plain` and `doubled`.
fn both(plain: Spec, doubled: Spec) -> [(usize, usize, Spec); 2] {
    [(0, 1, plain), (0, 2, doubled)]
}

fn at_ink(text: &str) -> Spec {
    spec(text, 120.0, 105.0, 54.0, 24.0, 0.0)
}

#[test]
fn risky_tokens_need_an_exact_whole_word_witness_on_their_own_line() {
    let (gray, base) = mossy();
    let cases: [(&str, Option<&'static str>, Option<Gate>); 11] = [
        ("12", None, Some(Gate::Witness)),
        ("12", Some("2012"), Some(Gate::Witness)),
        ("12", Some("2012\n12"), Some(Gate::Witness)),
        ("-12", Some("+12"), Some(Gate::Witness)),
        ("$12", Some("€12"), Some(Gate::Witness)),
        ("XXXX1234", Some("XXXX1234"), Some(Gate::Mask)),
        ("***-**-1234", Some("***-**-1234"), Some(Gate::Mask)),
        ("••••1234", Some("••••1234"), Some(Gate::Mask)),
        ("××××1234", Some("××××1234"), Some(Gate::Mask)),
        ("1234", Some("••••1234"), Some(Gate::Witness)),
        // The band reads it beside a mask: a masked value, final.
        ("1234", Some("•••• 1234"), Some(Gate::Mask)),
    ];
    for (token, reading, gate) in cases {
        let (page, image, _) = setup(
            gray.clone(),
            (W, H),
            &base,
            &both(at_ink(token), at_ink(token)),
        );
        let paddle = reading.map(Paddle);
        let out = outcome(&page, &image, paddle.as_ref().map(|p| p as &dyn Reader));
        assert_eq!(out.report.added, 0, "{token} / {reading:?}: {out:?}");
        assert_eq!(out.candidates[0].gate, gate, "{token} / {reading:?}");
    }
    // The control: the exact token on one line confirms it.
    for token in ["12", "-12", "$12", "1234"] {
        let (page, image, _) = setup(
            gray.clone(),
            (W, H),
            &base,
            &both(at_ink(token), at_ink(token)),
        );
        let paddle = Paddle(Box::leak(format!("Total {token}").into_boxed_str()));
        let out = outcome(&page, &image, Some(&paddle));
        assert_eq!(out.report.added, 1, "{token}: {out:?}");
        assert_eq!(out.candidates[0].witness.as_deref(), Some("engine:paddle"));
    }
}

#[test]
fn finish_without_the_witness_step_drops_risky_tokens() {
    let (gray, base) = mossy();
    let (page, image, _) = setup(gray, (W, H), &base, &both(at_ink("12"), at_ink("12")));
    let out = finish(plan_page(
        &page,
        Some(&image),
        None,
        reread,
        &Limits::default(),
    ));
    assert_eq!(out.report.added, 0);
    assert_eq!(out.candidates[0].gate, Some(Gate::Witness));
}

#[test]
fn either_read_turned_or_without_direction_drops_the_word() {
    let (gray, base) = mossy();
    let level = at_ink("False");
    let turned = Spec {
        angle: 90.0,
        ..at_ink("False")
    };
    for (plain, doubled) in [(level.clone(), turned.clone()), (turned, level)] {
        let (page, image, _) = setup(gray.clone(), (W, H), &base, &both(plain, doubled));
        let out = outcome(&page, &image, None);
        assert_eq!(out.report.added, 0);
        assert_eq!(out.candidates[0].gate, Some(Gate::Turned));
    }
}

#[test]
fn boxes_that_are_not_finite_or_not_positive_are_no_candidates() {
    let (gray, base) = mossy();
    for word in [
        spec("False", f64::NAN, 105.0, 54.0, 24.0, 0.0),
        spec("False", 120.0, 105.0, 0.0, 0.0, 0.0),
        spec("False", 120.0, 105.0, -54.0, 24.0, 0.0),
        spec("False", 120.0, 105.0, f64::INFINITY, 24.0, 0.0),
    ] {
        let (page, image, _) = setup(gray.clone(), (W, H), &base, &both(word.clone(), word));
        let out = outcome(&page, &image, None);
        assert!(out.candidates.is_empty(), "{:?}", out.candidates);
    }
}

#[test]
fn one_enlarged_word_cannot_vouch_for_two_plain_words() {
    let (gray, base) = mossy();
    let outputs = [
        (0, 1, spec("False", 120.0, 105.0, 24.0, 24.0, 0.0)),
        (0, 1, spec("False", 150.0, 105.0, 24.0, 24.0, 0.0)),
        (0, 2, spec("False", 120.0, 105.0, 54.0, 24.0, 0.0)),
    ];
    let (page, image, _) = setup(gray, (W, H), &base, &outputs);
    let out = outcome(&page, &image, None);
    assert_eq!(out.report.added, 0, "{out:?}");
    assert!(out.candidates.is_empty());
}

#[test]
fn a_word_partly_off_the_page_or_past_its_crop_is_no_candidate() {
    let mut gray = vec![255; W * H];
    strokes(&mut gray, W, (30, 20, 65, 24));
    strokes(&mut gray, W, (0, 105, 38, 24));
    let base = [spec("Mossy", 30.0, 20.0, 65.0, 24.0, 0.0)];
    let edge = spec("BEYOND", -15.0, 105.0, 54.0, 24.0, 0.0);
    let (page, image, _) = setup(gray.clone(), (W, H), &base, &both(edge.clone(), edge));
    assert!(outcome(&page, &image, None).candidates.is_empty());
    // Past the crop on the right, into its padding.
    let wide = spec("BEYOND", 2.0, 105.0, 120.0, 24.0, 0.0);
    let (page, image, _) = setup(gray, (W, H), &base, &both(wide.clone(), wide));
    assert!(outcome(&page, &image, None).candidates.is_empty());
}

#[test]
fn a_word_over_a_pass1_word_of_its_text_is_a_duplicate() {
    // `ACCOUNT` read again 20 px below the pass-1 `ACCOUNT`: its box shares
    // 20 % with it, under the 30 % that makes a read part of the pass-1
    // word, so it is a candidate; the duplicate gate drops it.
    let mut ink = vec![255; W * H];
    strokes(&mut ink, W, (40, 40, 90, 25));
    strokes(&mut ink, W, (40, 60, 90, 25));
    let first = spec("ACCOUNT", 40.0, 40.0, 90.0, 25.0, 0.0);
    let again = spec("ACCOUNT", 40.0, 60.0, 90.0, 25.0, 0.0);
    let (page, image, _) = setup(ink, (W, H), &[first], &both(again.clone(), again));
    let out = outcome(&page, &image, None);
    assert_eq!(out.report.added, 0, "{out:?}");
    assert_eq!(out.candidates.len(), 1);
    assert_eq!(out.candidates[0].gate, Some(Gate::Duplicate));
}

#[test]
fn the_duplicate_rule_covers_either_box_and_the_same_text_beside() {
    let h = 25.0;
    let words = vec![("ACCOUNT".to_owned(), Area::of(40.0, 40.0, 90.0, 25.0))];
    // 11 % of the candidate's box over the word.
    assert!(is_duplicate(
        "Other",
        &Area::of(40.0, 62.3, 90.0, 25.0),
        &words,
        h
    ));
    // A small box mostly inside a large word: over 10 % of its own box.
    assert!(is_duplicate(
        "x",
        &Area::of(120.0, 40.0, 20.0, 10.0),
        &words,
        h
    ));
    // The same text on a row it shares, within one line height across.
    assert!(is_duplicate(
        "ACCOUNT",
        &Area::of(140.0, 55.0, 90.0, 25.0),
        &words,
        h
    ));
    assert!(is_duplicate(
        "account",
        &Area::of(140.0, 55.0, 90.0, 25.0),
        &words,
        h
    ));
    // Other text beside it, or the same text two lines below, is no
    // duplicate.
    assert!(!is_duplicate(
        "Total",
        &Area::of(140.0, 40.0, 90.0, 25.0),
        &words,
        h
    ));
    assert!(!is_duplicate(
        "ACCOUNT",
        &Area::of(40.0, 100.0, 90.0, 25.0),
        &words,
        h
    ));
}

#[test]
fn on_a_page_vision_read_nothing_one_reading_a_band_cannot_confirm_many_words() {
    // 405 small words in 15 rows of 27: one region, one band a row. A
    // witness that reads each band as one `Wit` confirms none of a row's 27.
    let (width, height) = (550, 330);
    let mut dots = vec![255; width * height];
    let mut emitted = Vec::new();
    for j in 0..15 {
        for i in 0..27 {
            let (x, y) = (30 + i * 18, 30 + j * 18);
            strokes(&mut dots, width, (x, y, 12, 12));
            #[allow(clippy::cast_precision_loss)]
            emitted.push(spec("Wit", x as f64, y as f64, 12.0, 12.0, 0.0));
        }
    }
    let outputs: Vec<(usize, usize, Spec)> = emitted
        .into_iter()
        .flat_map(|word| both(word.clone(), word))
        .collect();
    let (page, image, regions) = setup(dots.clone(), (width, height), &[], &outputs);
    assert_eq!(regions, 1);
    let once = outcome(&page, &image, Some(&Paddle("Wit")));
    assert_eq!(once.report.candidates, 405);
    assert_eq!(once.report.bands, 15);
    assert_eq!(once.report.added, 0, "{:?}", once.report);
    // The control: a witness that reads a row's 27 words confirms them, all
    // 405. A word with a witness is not counted against the cap of a page
    // without pass-1 words; the ceiling (400 there) drops the 5 faintest.
    let (page, image, _) = setup(dots, (width, height), &[], &outputs);
    let row = Paddle(Box::leak(vec!["Wit"; 27].join(" ").into_boxed_str()));
    let all = outcome(&page, &image, Some(&row));
    assert_eq!(all.report.added, CEILING_FLOOR);
    assert_eq!(all.report.cap_exempt, CEILING_FLOOR);
    assert_eq!(all.report.admitted, [CEILING_FLOOR, 0, 0]);
    assert_eq!(all.report.dropped[Gate::Cap.index()], 0);
    assert_eq!(
        all.report.dropped[Gate::Ceiling.index()],
        405 - CEILING_FLOOR
    );
}

#[test]
fn an_added_word_joins_a_line_only_at_its_own_place_across() {
    // A sloped line whose words are 1000 px apart: a word 70 px under its
    // first word must not join it.
    let sloped = pdf::Line::new(
        vec![
            pdf::Word::new("first", 20.0, 20.0, 60.0, 20.0),
            pdf::Word::new("last", 1020.0, 100.0, 60.0, 20.0),
        ],
        pdf::Baseline {
            start: (20.0, 40.0),
            end: (1020.0, 120.0),
        },
        20.0,
    );
    let addition = Outcome {
        report: Report::default(),
        candidates: vec![Candidate {
            text: "under".into(),
            area: Area::of(120.0, 110.0, 80.0, 20.0),
            gate: None,
            risky: false,
            admitted: None,
            witness: None,
            contrast: None,
            ink: pixels::InkShare::default(),
            aspect: 0.0,
        }],
        line_height: 20.0,
        pass1: 1,
    };
    let lines = compose(vec![sloped.clone()], &addition);
    assert_eq!(lines.len(), 2, "a line of its own");
    assert_eq!(lines[0], sloped, "the line is unchanged");
    assert_eq!(lines[1].words[0].text, "under");
}

#[test]
fn added_lines_keep_their_order_down_the_page() {
    // The measured 1099-DIV page: two added lines under the page's first
    // line, the lower one starting left of the upper one (no shared
    // columns). The page's own lines keep their places.
    let first = pdf::Line::from_boxes(vec![pdf::Word::new("CORRECTED", 192.0, 386.0, 330.0, 54.0)])
        .unwrap();
    let last =
        pdf::Line::from_boxes(vec![pdf::Word::new("Tern", 212.0, 580.0, 700.0, 54.0)]).unwrap();
    let candidate = |text: &str, x: f64, y: f64, w: f64| Candidate {
        text: text.into(),
        area: Area::of(x, y, w, 32.0),
        gate: None,
        risky: false,
        admitted: None,
        witness: None,
        contrast: None,
        ink: pixels::InkShare::default(),
        aspect: 0.0,
    };
    for lower_first in [true, false] {
        let mut candidates = vec![
            candidate("name,", 295.0, 503.0, 55.0),
            candidate("street", 356.0, 503.0, 48.0),
            candidate("or", 205.0, 530.0, 20.0),
            candidate("postal", 293.0, 530.0, 55.0),
        ];
        if lower_first {
            candidates.rotate_left(2);
        }
        let addition = Outcome {
            report: Report::default(),
            candidates,
            line_height: 32.0,
            pass1: 2,
        };
        let lines = compose(vec![first.clone(), last.clone()], &addition);
        let texts: Vec<String> = lines
            .iter()
            .map(|l| {
                l.words
                    .iter()
                    .map(|w| w.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        assert_eq!(
            texts,
            ["CORRECTED", "name, street", "or postal", "Tern"],
            "lower first: {lower_first}"
        );
    }
}

#[test]
fn huge_or_broken_boxes_never_panic() {
    let (gray, base) = mossy();
    let (page, image, _) = setup(gray, (W, H), &base, &[]);
    let mut huge = page.clone();
    huge.lines
        .push(line(&spec("Malformed", 1.0e100, 10.0, 100.0, 5.0, 0.0)));
    huge.lines.push(line(&spec(
        "Far", -1.0e300, -1.0e300, 2.0e300, 2.0e300, 0.0,
    )));
    // The page-size box covers every ink: no region, no Vision call.
    let out = finish(plan_page(
        &huge,
        Some(&image),
        None,
        reread,
        &Limits::default(),
    ));
    assert_eq!(out.report.skipped, None);
    assert_eq!(out.report.regions, 0);
    assert!(Cut::around(&Area::of(1.0e100, 0.0, 100.0, 5.0), 0.0, W, H).is_none());
    assert!(Cut::around(&Area::of(-1.0e100, 0.0, 2.0e100, 5.0), 0.0, W, H).is_some());
    assert!(Cut::around(&Area::of(0.0, 0.0, 10.0, 10.0), f64::INFINITY, W, H).is_none());
    let mut ink = vec![true; W * H];
    detect::cover_words(
        &mut ink,
        W,
        H,
        &[
            Area::of(1.0e100, 0.0, 1.0, 1.0),
            Area::of(f64::NAN, 0.0, 1.0, 1.0),
            Area::of(-1.0e300, -1.0e300, 2.0e300, 2.0e300),
        ],
        24.0,
    );
    assert!(ink.iter().all(|&i| !i), "the page-size box covers the page");
    let mut bad = page;
    bad.lines
        .push(line(&spec("Malformed", f64::NAN, 0.0, 100.0, 5.0, 0.0)));
    let out = plan_page(&bad, Some(&image), None, reread, &Limits::default());
    assert_eq!(out.report.skipped, Some(Skip::Geometry));
}

#[test]
fn tiny_and_skinny_pages_find_nothing_and_never_panic() {
    for (width, height) in [(0, 0), (1, 1), (2, 10), (1, 10_000), (10_000, 1)] {
        let found = detect::detect(&vec![255; width * height], width, height, &[]);
        assert_eq!(found.found, 0, "{width}x{height}");
    }
}

#[test]
fn a_page_past_the_detection_limits_finds_no_region() {
    // A stippled page: dots of 3 x 3 pixels every 6, each a component.
    let (width, height) = (400, 400);
    let mut stippled = vec![255; width * height];
    for (y, row) in stippled.chunks_exact_mut(width).enumerate() {
        if y % 6 < 3 {
            for dot in row.as_chunks_mut::<6>().0 {
                dot[..3].fill(0);
            }
        }
    }
    let open = detect::detect(&stippled, width, height, &[]);
    assert!(!open.over_budget);
    for caps in [
        detect::Caps {
            runs: 100,
            ..detect::Caps::default()
        },
        detect::Caps {
            components: 0,
            ..detect::Caps::default()
        },
        detect::Caps {
            grid: 10,
            ..detect::Caps::default()
        },
    ] {
        let words = [Area::of(0.0, 0.0, 30.0, 12.0)];
        let capped = detect::detect_capped(&stippled, width, height, &words, caps);
        assert!(capped.over_budget, "{caps:?}");
        assert!(capped.units.is_empty() && capped.found == 0);
    }
}

#[test]
fn a_region_too_large_for_one_crop_is_cut_into_pieces_at_its_emptiest_rows() {
    // Lines of strokes 30 px high every 45 px: the gaps are the cuts.
    let (width, height) = (600, 1000);
    let mut ink = vec![255; width * height];
    for top in (20..960).step_by(45) {
        strokes(&mut ink, width, (20, top, 560, 30));
    }
    let words = [Area::of(0.0, 0.0, 10.0, 40.0)];
    let found = detect::detect(&ink, width, height, &words);
    assert_eq!(found.units.len(), 1);
    let area = found.units[0].area;
    let margin = 0.6 * found.line_height;
    let most = 150_000;
    let parts = pieces(&area, &found.ink, margin, (width, height), most).unwrap();
    assert!(parts.len() > 1, "{parts:?}");
    for (i, part) in parts.iter().enumerate() {
        let cut = Cut::around(part, margin, width, height).unwrap();
        assert!(crop_pixels(&cut) <= most, "{part:?}");
        // Each cut lies in a gap between lines (no ink in its row).
        if i > 0 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let y = part.y0 as usize;
            assert_eq!(found.ink.row_ink(y, 0, width), 0, "cut at {y}");
        }
    }
    assert!((parts[0].y0 - area.y0).abs() < 1e-9);
    assert!((parts[parts.len() - 1].y1 - area.y1).abs() < 1e-9);
    // Too narrow a budget for even one line: not read at all.
    assert!(pieces(&area, &found.ink, margin, (width, height), 20_000).is_none());
}

#[test]
fn crops_past_the_crop_budget_are_not_made() {
    let (gray, base) = mossy();
    let (page, image, _) = setup(gray, (W, H), &base, &[]);
    let limits = Limits {
        crop_bytes: 1000,
        ..Limits::default()
    };
    READS.with_borrow_mut(Vec::clear);
    let plan = plan_page(&page, Some(&image), None, reread, &limits);
    assert_eq!(plan.report.images, 0);
    assert_eq!(plan.report.over_budget, 1);
    let shown = format!("{}", Shown(&finish(plan).report));
    assert!(shown.contains("skipped: 1 over budget"), "{shown}");
}

/// A report as its summary line, without text.
struct Shown<'a>(&'a Report);

impl std::fmt::Display for Shown<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.write(f, false)
    }
}
