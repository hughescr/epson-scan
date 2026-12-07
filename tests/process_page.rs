//! The whole pipeline on a synthetic fixture: real Apple Vision, two fake
//! readers that agree on one correction, the real PDF writer, and `lopdf` to
//! read the text layer back.
//!
//! Vision does not run inside the Claude command sandbox, so this follows the
//! same skip pattern as `tests/vision_page.rs`: a probe first, and if it fails
//! with the sandbox's generic error while `SANDBOX_RUNTIME` is set, the test
//! prints a message and returns.

use std::fs;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use scand::pipeline::{self, Options, crop};
use scand::reader::{ReadError, Reader, Scope};
use scand::vision::{self, TextRecognizer, VisionError};

fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/tests/fixtures/vision/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"))
}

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

fn probe_vision() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        match TextRecognizer::new(&vision::Options::default()).recognize(&fixture("upright.png")) {
            Ok(_) => true,
            Err(e) if is_sandbox_failure(&e) => {
                eprintln!("SKIPPING real Vision test: Vision does not run in this sandbox ({e})");
                false
            }
            Err(e) => panic!("Vision probe failed with an unexpected error: {e}"),
        }
    })
}

/// Answers every image with the same text.
struct Fake {
    name: &'static str,
    reply: Result<&'static str, &'static str>,
}

impl Reader for Fake {
    fn name(&self) -> &str {
        self.name
    }
    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        assert!(image.len() > 4, "a real image was sent");
        assert_eq!(media_type, "image/jpeg");
        self.reply
            .map(str::to_owned)
            .map_err(|e| ReadError::Protocol(e.to_owned()))
    }
}

const CORRECTED: &str = "Invoice received from Caf\u{e9} Rome\nTotal amount due is 42 dollars\nPlease remit payment within 30 days";

fn pdf_text(readers: &[Box<dyn Reader>]) -> (String, pipeline::PageSummary) {
    let images = vec![fixture("upright.jpg")];
    let options = Options {
        dpi: 72.0,
        ..Options::default()
    };
    let mut pages = pipeline::prepare(
        &images,
        || vision::recognize_pages(&images, &vision::Options::default(), 1),
        readers,
        &options,
    )
    .expect("pipeline");
    let (bytes, _) = pipeline::write_pdf(Vec::new(), &images, &pages, options.dpi).expect("pdf");
    let doc = lopdf::Document::load_mem(&bytes).expect("a PDF lopdf can read");
    assert_eq!(doc.get_pages().len(), 1);
    (
        doc.extract_text(&[1]).expect("text"),
        pages.remove(0).summary,
    )
}

#[test]
fn two_agreeing_readers_correct_the_text_layer_of_a_real_vision_page() {
    if !vision_available() {
        eprintln!("skipped: Vision unavailable (sandbox)");
        return;
    }
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Fake {
            name: "fake-a",
            reply: Ok(CORRECTED),
        }),
        Box::new(Fake {
            name: "fake-b",
            reply: Ok(CORRECTED),
        }),
        Box::new(Fake {
            name: "fake-down",
            reply: Err("unavailable"),
        }),
    ];
    let (text, summary) = pdf_text(&readers);
    assert!(text.contains("Caf\u{e9} Rome"), "{text:?}");
    assert!(!text.contains("Roma"), "{text:?}");
    assert!(text.contains("Total amount due is 42 dollars"), "{text:?}");
    assert_eq!(summary.words, 17);
    assert_eq!(summary.replaced.len(), 1);
    assert_eq!(
        (
            summary.replaced[0].vision.as_str(),
            summary.replaced[0].text.as_str()
        ),
        ("Roma", "Rome")
    );
    assert_eq!(summary.discarded.len(), 1);
    assert_eq!(summary.discarded[0].reader, "fake-down");
}

/// A block reader: it checks that it was sent a lossless crop (a PNG) and
/// answers with the corrected text of the block whose crop has that size.
struct BlockFake {
    name: &'static str,
    /// The crop size (width, height) of each block, and its corrected text.
    answers: Vec<((u32, u32), String)>,
    calls: AtomicUsize,
}

impl Reader for BlockFake {
    fn name(&self) -> &str {
        self.name
    }
    fn scope(&self) -> Scope {
        Scope::Block
    }
    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        assert_eq!(media_type, "image/png");
        assert!(image.starts_with(b"\x89PNG\r\n\x1a\n"));
        // IHDR: width and height, big-endian, at bytes 16..24.
        let width = u32::from_be_bytes(image[16..20].try_into().unwrap());
        let height = u32::from_be_bytes(image[20..24].try_into().unwrap());
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.answers
            .iter()
            .find(|(size, _)| *size == (width, height))
            .map(|(_, text)| text.clone())
            .ok_or_else(|| ReadError::Protocol(format!("no block has a {width}x{height} crop")))
    }
}

/// The crop size and corrected text of each block of the fixture, found with
/// the layout and crop rules on Vision's own result.
fn block_answers() -> Vec<((u32, u32), String)> {
    let images = vec![fixture("upright.jpg")];
    let page = vision::recognize_pages(&images, &vision::Options::default(), 1)
        .remove(0)
        .expect("vision");
    let layout = scand::layout::group_page(&page, &scand::layout::Options::default());
    let rects = crop::block_rects(&page, &layout, crop::DEFAULT_MARGIN_FACTOR);
    let corrected: Vec<&str> = CORRECTED.lines().collect();
    assert_eq!(page.lines.len(), corrected.len());
    layout
        .blocks
        .iter()
        .zip(rects)
        .map(|(block, rect)| {
            let rect = rect.expect("every block has words");
            // One line per block in this fixture; its corrected text is the
            // line of the same position.
            assert_eq!(block.lines.len(), 1);
            (
                (rect.width, rect.height),
                corrected[block.lines[0]].to_owned(),
            )
        })
        .collect()
}

#[test]
fn two_block_readers_correct_a_real_vision_page_from_real_crops() {
    if !vision_available() {
        eprintln!("skipped: Vision unavailable (sandbox)");
        return;
    }
    let answers = block_answers();
    assert_eq!(
        answers.len(),
        3,
        "the fixture's three lines are three blocks"
    );
    let readers: Vec<Box<dyn Reader>> = ["block-a", "block-b"]
        .into_iter()
        .map(|name| {
            Box::new(BlockFake {
                name,
                answers: answers.clone(),
                calls: AtomicUsize::new(0),
            }) as Box<dyn Reader>
        })
        .collect();
    let (text, summary) = pdf_text(&readers);
    assert_eq!(summary.blocks, 3);
    assert!(text.contains("Caf\u{e9} Rome"), "{text:?}");
    assert!(!text.contains("Roma"), "{text:?}");
    assert_eq!(summary.replaced.len(), 1);
    assert_eq!(summary.replaced[0].readers, ["block-a", "block-b"]);
    assert_eq!(summary.discarded, Vec::new());
    assert_eq!(summary.readers.len(), 2);
    for stats in &summary.readers {
        assert_eq!(
            (stats.scope, stats.calls, stats.failed),
            (Scope::Block, 3, 0)
        );
    }
    assert_eq!((summary.crops.cut, summary.crops.failed), (3, 0));
    assert_eq!(summary.crops.oversize, 0);
}

#[test]
fn with_no_readers_the_text_layer_is_vision_s_own() {
    if !vision_available() {
        eprintln!("skipped: Vision unavailable (sandbox)");
        return;
    }
    let (text, summary) = pdf_text(&[]);
    assert!(
        text.contains("Invoice received from Caf\u{e9} Roma"),
        "{text:?}"
    );
    assert_eq!(summary.replaced, Vec::new());
}

/// Reads "Rome" and "Roms" for the word Vision reads as "Roma": a dispute.
const DISPUTE_A: &str = "Invoice received from Caf\u{e9} Rome\nTotal amount due is 42 dollars\nPlease remit payment within 30 days";
const DISPUTE_B: &str = "Invoice received from Caf\u{e9} Roms\nTotal amount due is 42 dollars\nPlease remit payment within 30 days";

/// A tiebreaker that checks the request it gets (one enlarged grayscale
/// line picture, the instruction, the document with one gap) and picks the
/// candidate "Rome".
struct Judge {
    asked: AtomicUsize,
}

impl Reader for Judge {
    fn name(&self) -> &'static str {
        "judge"
    }

    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Err(ReadError::Protocol("not a reader".to_owned()))
    }

    fn ask(&self, request: &scand::reader::MultiRequest<'_>) -> Result<String, ReadError> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        assert_eq!(request.images.len(), 1);
        let png = request.images[0].bytes;
        assert_eq!(request.images[0].media_type, "image/png");
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        let text = request.text;
        assert!(
            text.contains("Invoice received from Caf\u{e9} [[1]]"),
            "{text}"
        );
        // Digits of the page are masked in the context text.
        assert!(text.contains("Total amount due is ## dollars"), "{text}");
        assert!(
            text.contains("Please remit payment within ## days"),
            "{text}"
        );
        assert!(!text.contains("42") && !text.contains("30"), "{text}");
        assert!(
            request
                .system
                .contains("The word in question is the one above the black bar"),
            "{}",
            request.system
        );
        // The picture has the white band for the bar under the line.
        let height = u32::from_be_bytes(png[20..24].try_into().unwrap());
        assert!(height > scand::imageio::MARK_BAND, "{height}");
        let letter = text
            .lines()
            .find_map(|l| l.strip_suffix(". \"Rome\""))
            .expect("Rome is a candidate");
        Ok(format!("{{\"1\": \"{letter}\"}}"))
    }
}

#[test]
fn a_tiebreaker_settles_a_real_disputed_word_from_a_real_line_picture() {
    if !vision_available() {
        eprintln!("skipped: Vision unavailable (sandbox)");
        return;
    }
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Fake {
            name: "fake-a",
            reply: Ok(DISPUTE_A),
        }),
        Box::new(Fake {
            name: "fake-b",
            reply: Ok(DISPUTE_B),
        }),
    ];
    let images = vec![fixture("upright.jpg")];
    let options = Options {
        dpi: 72.0,
        ..Options::default()
    };
    let mut pages = pipeline::prepare(
        &images,
        || vision::recognize_pages(&images, &vision::Options::default(), 1),
        &readers,
        &options,
    )
    .expect("pipeline");
    assert_eq!(pages[0].summary.disputed.len(), 1, "{}", pages[0].summary);

    let judge = Judge {
        asked: AtomicUsize::new(0),
    };
    let report = scand::tiebreak::run(
        &mut pages,
        &images,
        &[Box::new(judge) as Box<dyn Reader>],
        &crop::ImageIoCutter,
        &scand::tiebreak::Options::default(),
    );
    assert_eq!(report.requests.len(), 1, "{report:?}");
    assert_eq!(report.requests[0].error, None);
    let stats = &pages[0].summary.tiebreak[0];
    assert_eq!((stats.sent, stats.to_other), (1, 1), "{stats}");

    let (bytes, _) = pipeline::write_pdf(Vec::new(), &images, &pages, options.dpi).expect("pdf");
    let doc = lopdf::Document::load_mem(&bytes).expect("a PDF lopdf can read");
    let text = doc.extract_text(&[1]).expect("text");
    assert!(text.contains("Caf\u{e9} Rome"), "{text:?}");
    assert!(!text.contains("Roma"), "{text:?}");
}

#[test]
fn the_line_picture_is_enlarged_grayscale_and_at_least_48_px_of_text() {
    if !vision_available() {
        eprintln!("skipped: Vision unavailable (sandbox)");
        return;
    }
    let images = vec![fixture("upright.jpg")];
    let page = vision::recognize_pages(&images, &vision::Options::default(), 1)
        .remove(0)
        .expect("vision");
    // The word "Roma" is the last word of the first line.
    let line = 0;
    let word = page.lines[line].words.len() - 1;
    assert_eq!(page.lines[line].words[word].text, "Roma");
    let crop = scand::tiebreak::geometry::line_crop(&page, line, word).expect("a crop");
    // The bar goes under the word's own columns, rounded outwards.
    let bounds = page.lines[line].words[word].bounds;
    assert_eq!(f64::from(crop.mark.x), bounds.x.floor().max(0.0));
    assert_eq!(
        f64::from(crop.mark.x + crop.mark.width),
        (bounds.x + bounds.width).ceil()
    );
    let text_height = page.lines[line].bounds.height;
    assert!(
        text_height * f64::from(crop.scale) >= 48.0 || crop.scale == 4,
        "{text_height} x {}",
        crop.scale
    );
    let cuts = crop::Cutter::cut_scaled(
        &crop::ImageIoCutter,
        &images[0],
        &[crop::ScaledRect {
            rect: crop.rect,
            scale: crop.scale,
            mark: Some(crop.mark),
        }],
    );
    let png = cuts.into_iter().next().unwrap().expect("cut");
    let dim = |at: usize| u32::from_be_bytes(png[at..at + 4].try_into().unwrap());
    assert_eq!(dim(16), crop.rect.width * crop.scale);
    // The white band that carries the black bar is under the crop.
    assert_eq!(
        dim(20),
        crop.rect.height * crop.scale + scand::imageio::MARK_BAND
    );
    // 8-bit grayscale.
    assert_eq!((png[24], png[25]), (8, 0));
}
