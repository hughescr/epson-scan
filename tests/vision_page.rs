//! Real Apple Vision tests on small synthetic fixtures in
//! `tests/fixtures/vision/` (generated text, not scans).
//!
//! Vision does not run inside the Claude command sandbox: the request fails
//! with a generic Objective-C error. The tests that need Vision therefore run
//! a trivial probe first and, if it fails with that error while the sandbox's
//! `SANDBOX_RUNTIME` variable is set, print a message and return instead of
//! failing. Outside the sandbox the probe passes and every test runs for real.
//! The first Vision call from a new executable path can take about 30 seconds,
//! so the probe may be slow on a fresh build.

use std::fs;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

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

/// The failure Vision gives inside the command sandbox: `performRequests`
/// returns NO without filling in an `NSError`, which the objc2 bindings turn
/// into `(__objc2.missingError error 0.)`. It is only treated as "Vision is
/// unavailable here" when the sandbox's own `SANDBOX_RUNTIME` variable is also
/// set, so the same failure outside the sandbox still fails the tests.
fn is_sandbox_failure(error: &VisionError) -> bool {
    matches!(error, VisionError::Request(desc) if desc.contains("__objc2.missingError"))
        && std::env::var_os("SANDBOX_RUNTIME").is_some()
}

/// `true` if Vision works here. When it does not, every call prints a
/// distinct `SKIPPED:` line naming the test (the thread is named after it)
/// and how many tests have been skipped so far, so that a run that proved
/// nothing cannot pass for one that did: `grep SKIPPED` finds them.
fn vision_available() -> bool {
    static SKIPPED: AtomicUsize = AtomicUsize::new(0);
    let available = probe_vision();
    if !available {
        let n = SKIPPED.fetch_add(1, Ordering::SeqCst) + 1;
        eprintln!(
            "SKIPPED: {} did not run: Vision is unavailable in this sandbox ({n} skipped so far in this binary)",
            std::thread::current().name().unwrap_or("(unnamed)")
        );
    }
    available
}

/// Run the probe once for the whole test binary.
fn probe_vision() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        let started = std::time::Instant::now();
        let probe = TextRecognizer::new(&Options::default()).recognize(&fixture("upright.png"));
        match probe {
            Ok(_) => {
                eprintln!("vision probe ok in {:.1?}", started.elapsed());
                true
            }
            Err(e) if is_sandbox_failure(&e) => {
                eprintln!("SKIPPING real Vision tests: Vision does not run in this sandbox ({e})");
                false
            }
            Err(e) => panic!("Vision probe failed with an unexpected error: {e}"),
        }
    })
}

macro_rules! require_vision {
    () => {
        if !vision_available() {
            eprintln!("skipped: Vision unavailable (sandbox)");
            return;
        }
    };
}

fn recognize(name: &str) -> Page {
    TextRecognizer::new(&Options::default())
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
    let mut recognizer = TextRecognizer::new(&options);
    let first = recognizer.recognize(&bytes).expect("first call");
    let second = recognizer.recognize(&bytes).expect("second call");
    assert_eq!(first, second);
    assert!(first.lines.iter().all(|l| l.candidates.len() == 1));
}

#[test]
fn garbage_and_empty_bytes_are_errors_not_panics() {
    // These fail before Vision is involved, so they run in the sandbox too.
    let mut recognizer = TextRecognizer::new(&Options::default());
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
    let mut recognizer = TextRecognizer::new(&Options::default());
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
    let mut recognizer = TextRecognizer::new(&options);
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

#[test]
fn an_exif_turned_page_is_read_in_turned_coordinates_not_in_its_stored_pixels() {
    // Vision honours the orientation tag of the bytes it is given: the text
    // is read, but its boxes are where the text is on the page as displayed,
    // scaled by the stored size. The page size, the block crops, their masks
    // and the PDF all use the stored pixels, so on a page whose tag is not 1
    // the boxes and the pixels disagree. The pipeline therefore does not
    // mask the crops of such a page.
    if !vision_available() {
        return;
    }
    let jpeg = fixture("upright.jpg");
    let mut recognizer = TextRecognizer::new(&Options::default());
    let plain = recognizer.recognize(&jpeg).unwrap();
    let up = recognizer.recognize(&with_orientation(&jpeg, 1)).unwrap();
    assert_eq!(up, plain, "tag 1 is the stored page");
    let first = &plain.lines[0].bounds;
    assert!(first.x < 45.0 && first.y < 45.0, "{first:?}");
    for tag in [3_u16, 6, 8] {
        let turned = recognizer.recognize(&with_orientation(&jpeg, tag)).unwrap();
        assert_eq!((turned.width, turned.height), (900, 360), "stored size");
        assert_eq!(turned.lines[0].text, plain.lines[0].text, "tag {tag}");
        let b = &turned.lines[0].bounds;
        let moved = (b.x - first.x).abs() > 50.0 || (b.y - first.y).abs() > 50.0;
        assert!(moved, "tag {tag}: {b:?} is where the stored text is");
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
