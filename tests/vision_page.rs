//! Real Apple Vision tests on small synthetic fixtures in
//! `tests/fixtures/vision/` (generated text, not scans).
//!
//! Vision does not run inside the Claude command sandbox: every request fails
//! with a generic Objective-C error. The tests that need Vision start with
//! [`vision_for_test`](scand::vision::health::vision_for_test): the process's
//! model self-check, which skips such a test inside the sandbox (a distinct
//! `SKIPPED:` line), fails it instead under `REQUIRE_VISION=1`, and, when the
//! model compiled for this test binary is damaged, repairs it by running the
//! binary again (failing with "Vision model cache damaged for this test
//! binary" if the repairs do not help). The first Vision call from a new
//! executable name compiles Vision's model (30 to 120 seconds).

use std::fs;

use scand::imageio::{DecodedImage, PixelRect};
use scand::vision::health::vision_for_test;
use scand::vision::{Line, Options, Page, TextRecognizer, VisionError, recognize_pages};

const EXPECTED_LINES: [&str; 3] = [
    "Invoice received from Café Roma",
    "Total amount due is 42 dollars",
    "Please remit payment within 30 days",
];

/// Pixel tolerance for "inside the image" and "inside the line box".
const TOLERANCE: f64 = 3.0;

fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/tests/fixtures/vision/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"))
}

macro_rules! require_vision {
    () => {
        if !vision_for_test() {
            return;
        }
    };
}

/// A recognizer for a test that has passed [`vision_for_test`].
fn recognizer(options: &Options) -> TextRecognizer {
    TextRecognizer::new(options).expect("the self-check passed")
}

fn recognize(name: &str) -> Page {
    recognizer(&Options::default())
        .recognize(&fixture(name))
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn assert_inside(
    inner: &scand::vision::Rect,
    outer_x: f64,
    outer_y: f64,
    outer_r: f64,
    outer_b: f64,
    what: &str,
) {
    assert!(
        inner.x >= outer_x - TOLERANCE
            && inner.y >= outer_y - TOLERANCE
            && inner.right() <= outer_r + TOLERANCE
            && inner.bottom() <= outer_b + TOLERANCE,
        "{what}: {inner:?} not inside ({outer_x}, {outer_y}, {outer_r}, {outer_b})"
    );
}

fn assert_geometry_sane(page: &Page) {
    let (w, h) = (f64::from(page.width), f64::from(page.height));
    for line in &page.lines {
        assert_inside(&line.bounds, 0.0, 0.0, w, h, "line box in image");
        let (lx, ly, lr, lb) = (
            line.bounds.x,
            line.bounds.y,
            line.bounds.right(),
            line.bounds.bottom(),
        );
        for word in &line.words {
            assert_inside(&word.bounds, 0.0, 0.0, w, h, "word box in image");
            assert_inside(&word.bounds, lx, ly, lr, lb, "word box in line box");
        }
        for pair in line.words.windows(2) {
            assert!(
                pair[0].bounds.x < pair[1].bounds.x,
                "words out of order in {:?}: {:?} then {:?}",
                line.text,
                pair[0].text,
                pair[1].text
            );
        }
        let rejoined: Vec<&str> = line.words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(rejoined, line.text.split_whitespace().collect::<Vec<_>>());
    }
}

fn slope(line: &Line) -> f64 {
    let (a, b) = (line.corners[0], line.corners[1]);
    (b.y - a.y) / (b.x - a.x)
}

#[test]
fn upright_images_read_exact_lines() {
    require_vision!();
    let expected_words: usize = EXPECTED_LINES
        .iter()
        .map(|l| l.split_whitespace().count())
        .sum();
    for name in ["upright.png", "upright.jpg"] {
        let page = recognize(name);
        assert_eq!((page.width, page.height), (900, 360), "{name}");
        let texts: Vec<&str> = page.lines.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(texts, EXPECTED_LINES, "{name}");
        let words: usize = page.lines.iter().map(|l| l.words.len()).sum();
        assert_eq!(words, expected_words, "{name}");
        for line in &page.lines {
            assert!(
                !line.candidates.is_empty() && line.candidates.len() <= 3,
                "{name}"
            );
            assert_eq!(line.candidates[0], line.text, "{name}");
            // Upright text: the top edge of the quadrilateral is level.
            assert!(slope(line).abs() < 0.02, "{name}: slope {}", slope(line));
        }
        assert_geometry_sane(&page);
    }
}

#[test]
fn rotated_images_keep_slope_and_words() {
    require_vision!();
    let expected = (10.0_f64).to_radians().tan();
    for name in ["rotated.png", "rotated.jpg"] {
        let page = recognize(name);
        assert_eq!((page.width, page.height), (950, 512), "{name}");
        assert_geometry_sane(&page);
        let words: Vec<&str> = page
            .lines
            .iter()
            .flat_map(|l| l.words.iter().map(|w| w.text.as_str()))
            .collect();
        for want in ["Invoice", "Café", "Total", "dollars", "Please", "days"] {
            assert!(
                words.contains(&want),
                "{name}: word {want:?} missing from {words:?}"
            );
        }
        assert_ne!(page.lines, Vec::new(), "{name}: no lines read");
        for line in &page.lines {
            let s = slope(line);
            assert!(
                (s - expected).abs() < 0.05,
                "{name}: line {:?} slope {s}, expected {expected}",
                line.text
            );
            for word in &line.words {
                let (a, b) = (word.corners[0], word.corners[1]);
                let ws = (b.y - a.y) / (b.x - a.x);
                assert!(
                    (ws - expected).abs() < 0.08,
                    "{name}: word {:?} slope {ws}",
                    word.text
                );
            }
        }
    }
}

#[test]
fn candidate_count_is_configurable_and_recognizer_is_reusable() {
    require_vision!();
    let bytes = fixture("upright.png");
    let options = Options {
        candidates: 1,
        ..Options::default()
    };
    let mut recognizer = recognizer(&options);
    let first = recognizer.recognize(&bytes).expect("first call");
    let second = recognizer.recognize(&bytes).expect("second call");
    assert_eq!(first, second);
    assert!(first.lines.iter().all(|l| l.candidates.len() == 1));
}

#[test]
fn garbage_and_empty_bytes_are_errors_not_panics() {
    // These fail before Vision is involved, so they run in the sandbox too.
    let mut recognizer = recognizer(&Options::default());
    assert_eq!(recognizer.recognize(&[]), Err(VisionError::EmptyInput));
    let garbage: Vec<u8> = (0..4096_u32)
        .map(|i| u8::try_from((i.wrapping_mul(2_654_435_761) >> 13) & 0xff).unwrap())
        .collect();
    assert_eq!(
        recognizer.recognize(&garbage),
        Err(VisionError::UndecodableImage)
    );
    assert_eq!(
        recognizer.recognize(b"not an image"),
        Err(VisionError::UndecodableImage)
    );
}

#[test]
fn truncated_image_does_not_panic() {
    require_vision!();
    let bytes = fixture("upright.jpg");
    let mut recognizer = recognizer(&Options::default());
    for cut in [1, 2, 100, bytes.len() / 2, bytes.len() - 1] {
        // Either outcome is fine; the point is that it returns.
        let _ = recognizer.recognize(&bytes[..cut]);
    }
}

#[test]
fn batch_matches_single_calls_in_input_order() {
    require_vision!();
    let pages: Vec<Vec<u8>> = vec![
        fixture("upright.png"),
        fixture("rotated.jpg"),
        b"garbage".to_vec(),
        fixture("upright.jpg"),
        fixture("rotated.png"),
    ];
    let options = Options::default();
    let mut recognizer = recognizer(&options);
    let single: Vec<_> = pages.iter().map(|p| recognizer.recognize(p)).collect();
    for workers in [1, 2, 3] {
        assert_eq!(
            recognize_pages(&pages, &options, workers),
            single,
            "workers = {workers}"
        );
    }
    assert_eq!(single[2], Err(VisionError::UndecodableImage));
}

/// `jpeg` with an EXIF segment that says `orientation`, put right after the
/// start of image marker.
fn with_orientation(jpeg: &[u8], orientation: u16) -> Vec<u8> {
    let mut segment = vec![0xFF, 0xE1, 0x00, 0x22];
    segment.extend_from_slice(b"Exif\0\0");
    segment.extend_from_slice(&[b'I', b'I', 0x2A, 0x00, 8, 0, 0, 0, 1, 0]);
    segment.extend_from_slice(&[0x12, 0x01, 3, 0, 1, 0, 0, 0]);
    segment.extend_from_slice(&orientation.to_le_bytes());
    segment.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    let mut out = jpeg[..2].to_vec();
    out.extend_from_slice(&segment);
    out.extend_from_slice(&jpeg[2..]);
    out
}

/// The dark pixels (under 128) of `box_` on `page`, the box widened by
/// `grow` pixels on every side and kept inside the page.
fn ink(page: &DecodedImage, box_: &scand::vision::Rect, grow: f64) -> usize {
    let (w, h) = (f64::from(page.width()), f64::from(page.height()));
    let x0 = (box_.x - grow).floor().clamp(0.0, w - 1.0);
    let y0 = (box_.y - grow).floor().clamp(0.0, h - 1.0);
    let x1 = (box_.right() + grow).ceil().clamp(x0 + 1.0, w);
    let y1 = (box_.bottom() + grow).ceil().clamp(y0 + 1.0, h);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let rect = PixelRect {
        x: x0 as u32,
        y: y0 as u32,
        width: (x1 - x0) as u32,
        height: (y1 - y0) as u32,
    };
    let gray = page.crop_gray(rect).unwrap();
    gray.pixels().iter().filter(|&&v| v < 128).count()
}

#[test]
fn every_tagged_page_is_read_in_the_pixels_it_decodes_to() {
    // Vision applies the orientation tag of the bytes it is given, and so
    // does the decoder: the page's size, and every box, are in the pixels of
    // the page as shown, the ones its crops are cut from.
    require_vision!();
    let jpeg = fixture("upright.jpg");
    let mut recognizer = recognizer(&Options::default());
    let plain = recognizer.recognize(&jpeg).unwrap();
    let up = recognizer.recognize(&with_orientation(&jpeg, 1)).unwrap();
    assert_eq!(up, plain, "tag 1 is the stored page");
    for tag in 1..=8_u16 {
        let bytes = with_orientation(&jpeg, tag);
        let page = recognizer.recognize(&bytes).unwrap();
        let shown = if tag >= 5 { (360, 900) } else { (900, 360) };
        assert_eq!((page.width, page.height), shown, "tag {tag}");
        let decoded = DecodedImage::decode(&bytes).unwrap();
        assert_eq!((decoded.width(), decoded.height()), shown, "tag {tag}");
        // A mirrored page is not text Vision can read; the turned ones are.
        if matches!(tag, 2 | 4 | 5 | 7) {
            continue;
        }
        assert_eq!(page.lines.len(), 3, "tag {tag}");
        assert_eq!(page.lines[0].text, plain.lines[0].text, "tag {tag}");
        let (w, h) = (f64::from(page.width), f64::from(page.height));
        for line in &page.lines {
            assert_inside(&line.bounds, 0.0, 0.0, w, h, "line box in image");
            // The line's box holds its ink: little more is found around it.
            let inside = ink(&decoded, &line.bounds, 0.0);
            let around = ink(&decoded, &line.bounds, 6.0);
            assert!(
                inside > 200,
                "tag {tag}: {:?} has {inside} ink pixels",
                line.text
            );
            assert!(
                inside * 100 >= around * 97,
                "tag {tag}: {:?} holds {inside} of the {around} ink pixels around it",
                line.text
            );
            for word in &line.words {
                assert!(
                    ink(&decoded, &word.bounds, 0.0) > 20,
                    "tag {tag}: no ink under {:?}",
                    word.text
                );
            }
        }
    }
}

#[test]
fn a_page_turned_by_any_quarter_is_found_turned_and_read_upright() {
    use scand::orient::{Action, Orientation, Setting, Turn, recognize_upright};
    require_vision!();
    let jpeg = fixture("upright.jpg");
    let plain = recognize("upright.jpg");
    // The tag shows the stored (upright) text turned; the page needs the
    // opposite turn.
    let cases = [
        (Orientation::Up, Turn::None),
        (Orientation::Right, Turn::Cw270),
        (Orientation::Down, Turn::Cw180),
        (Orientation::Left, Turn::Cw90),
    ];
    let images: Vec<Vec<u8>> = cases
        .iter()
        .map(|&(o, _)| with_orientation(&jpeg, o.tag()))
        .collect();
    let read = recognize_upright(&images, Setting::Auto, &|pages| {
        recognize_pages(pages, &Options::default(), 2)
    });
    for (page, &(tag, turn)) in cases.iter().enumerate() {
        let o = read.orientation(page);
        assert_eq!(o.turn, turn, "tag {tag}: {o}");
        let detected = o.detected.unwrap();
        assert!(detected.confidence > 0.95, "tag {tag}: {o}");
        let action = if turn == Turn::None {
            Action::Upright
        } else {
            Action::Turned
        };
        assert_eq!(o.action, action, "tag {tag}");
        assert_eq!(o.applied(), Orientation::Up, "tag {tag}: shown upright");
        let upright = read.pages[page].as_ref().unwrap();
        assert_eq!((upright.width, upright.height), (900, 360), "tag {tag}");
        let texts: Vec<_> = upright.lines.iter().map(|l| l.text.as_str()).collect();
        let want: Vec<_> = plain.lines.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(texts, want, "tag {tag}");
    }
}

#[test]
fn batch_edge_cases() {
    // No Vision call succeeds here, so these run in the sandbox too.
    let none: [Vec<u8>; 0] = [];
    assert_eq!(recognize_pages(&none, &Options::default(), 2), Vec::new());
    let bad = [Vec::new(), b"garbage".to_vec()];
    assert_eq!(
        recognize_pages(&bad, &Options::default(), 0),
        vec![
            Err(VisionError::EmptyInput),
            Err(VisionError::UndecodableImage)
        ]
    );
}
