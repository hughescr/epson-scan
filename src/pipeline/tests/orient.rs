//! Pages that are not shown as their files store them: a file with an
//! orientation tag, and a page that Vision's answer turned. Their page
//! readers get the page as shown, the stale readings of a turned page are
//! dropped, and the cutter decodes the page's turned bytes. Fake readers and
//! a fake cutter; the page files are a small real JPEG, so `ImageIO` reads
//! their tags.

use super::*;
use crate::imageio::ImageHeader;
use crate::orient::{Action, Orientation, PageOrientation, Recognition, Turn, exif, turned_copy};
use crate::reader::BatchItem;

const JPEG: &[u8] = include_bytes!("../../../tests/fixtures/tiny-baseline.jpg");

fn image_io() -> bool {
    let ok = ImageHeader::read(JPEG).is_ok();
    if !ok {
        eprintln!("SKIPPED: ImageIO is unavailable here");
    }
    ok
}

/// What a fake reader answers for an image: `file:<tag>` for a JPEG (its
/// orientation tag, 0 for none), the bytes as text otherwise.
fn describe(image: &[u8]) -> String {
    if image.starts_with(&[0xFF, 0xD8]) {
        format!("file:{}", exif::read(image).unwrap_or(0))
    } else {
        String::from_utf8_lossy(image).into_owned()
    }
}

/// A page reader served by the pool.
struct PoolPage;

impl Reader for PoolPage {
    fn name(&self) -> &'static str {
        "pool-page"
    }
    fn scope(&self) -> Scope {
        Scope::Page
    }
    fn read(&self, image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Ok(describe(image))
    }
}

/// A page reader that takes batches (as a local engine does).
struct BatchPage;

impl Reader for BatchPage {
    fn name(&self) -> &'static str {
        "batch-page"
    }
    fn scope(&self) -> Scope {
        Scope::Page
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(2)
    }
    fn read(&self, image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Ok(describe(image))
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        items.iter().map(|i| Ok(describe(i.image))).collect()
    }
}

/// A block reader that reads every crop as its own text.
struct Blocks;

impl Reader for Blocks {
    fn name(&self) -> &'static str {
        "blocks"
    }
    fn scope(&self) -> Scope {
        Scope::Block
    }
    fn read(&self, image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Ok(String::from_utf8_lossy(image).into_owned())
    }
}

/// A cutter that answers a page as shown with `shown:<tag>` (the tag of the
/// bytes it was given) and records the tag of every page it cuts blocks
/// from. With `refuse`, it cannot make a page as shown.
#[derive(Default)]
struct TagCutter {
    cut_tags: Mutex<Vec<u16>>,
    refuse: bool,
}

impl Cutter for TagCutter {
    fn cut(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        let tag = exif::read(image).unwrap_or(0);
        self.cut_tags.lock().unwrap().push(tag);
        rects
            .iter()
            .map(|_| Ok(format!("crop:{tag}").into_bytes()))
            .collect()
    }
    fn shown_page(&self, image: &[u8]) -> Result<Vec<u8>, String> {
        if self.refuse {
            return Err("cannot".to_owned());
        }
        Ok(format!("shown:{}", exif::read(image).unwrap_or(0)).into_bytes())
    }
}

/// Three pages: an upright file, a file tagged 6 (turned 90° clockwise as
/// shown), and an upright file that Vision's answer turns by 90°.
fn three_pages() -> (Vec<Vec<u8>>, Recognition) {
    let tagged = turned_copy(JPEG, Orientation::Right).unwrap();
    let images = vec![JPEG.to_vec(), tagged, JPEG.to_vec()];
    let turned = turned_copy(JPEG, Orientation::Right).unwrap();
    let recognition = Recognition {
        pages: (0..3).map(|_| Ok(two_columns())).collect(),
        orientations: vec![
            PageOrientation::default(),
            PageOrientation {
                stored: Orientation::Right,
                ..PageOrientation::default()
            },
            PageOrientation {
                turn: Turn::Cw90,
                action: Action::Turned,
                ..PageOrientation::default()
            },
        ],
        turned: vec![None, None, Some(Arc::new(turned))],
    };
    (images, recognition)
}

/// Each reader's readings of each page, in page order.
fn readings_of(pages: &[PreparedPage], reader: &str) -> Vec<Vec<String>> {
    pages
        .iter()
        .map(|p| {
            p.readings
                .iter()
                .filter(|o| o.reader == reader)
                .map(|o| match &o.result {
                    Ok(text) => text.clone(),
                    Err(e) => format!("error: {e}"),
                })
                .collect()
        })
        .collect()
}

fn run(cutter: &TagCutter) -> Vec<PreparedPage> {
    let (images, recognition) = three_pages();
    let readers: Vec<Box<dyn Reader>> =
        vec![Box::new(PoolPage), Box::new(BatchPage), Box::new(Blocks)];
    prepare_upright(
        &images,
        || recognition,
        &readers,
        &Options {
            keep_readings: true,
            ..Options::default()
        },
        cutter,
        None,
    )
    .unwrap()
}

/// The block readings of the turned page: there are some, and every one was
/// cut from its turned bytes.
fn assert_turned_blocks(pages: &[PreparedPage]) {
    let blocks = &readings_of(pages, "blocks")[2];
    assert!(!blocks.is_empty());
    assert!(blocks.iter().all(|r| r == "crop:6"), "{blocks:?}");
}

#[test]
fn page_readers_keep_one_reading_of_each_page_as_shown() {
    if !image_io() {
        return;
    }
    let pages = run(&TagCutter::default());
    // Page 0 goes as its file; page 1 (tagged) and page 2 (turned) as shown,
    // made from the bytes that carry the page's orientation. Page 2 was also
    // sent as its file before Vision answered (an untagged page is sent at
    // once); that reading is dropped, so one reading of it as shown is kept.
    let want = vec![
        vec!["file:0".to_owned()],
        vec!["shown:6".to_owned()],
        vec!["shown:6".to_owned()],
    ];
    assert_eq!(readings_of(&pages, "pool-page"), want);
    assert_eq!(readings_of(&pages, "batch-page"), want);
}

#[test]
fn blocks_are_cut_from_the_bytes_that_carry_the_turn() {
    if !image_io() {
        return;
    }
    let cutter = TagCutter::default();
    let pages = run(&cutter);
    let mut tags = cutter.cut_tags.lock().unwrap().clone();
    tags.sort_unstable();
    assert_eq!(tags, vec![0, 6, 6]);
    assert_turned_blocks(&pages);
}

#[test]
fn each_page_summary_says_what_was_done_about_its_orientation() {
    if !image_io() {
        return;
    }
    let pages = run(&TagCutter::default());
    let actions: Vec<_> = pages
        .iter()
        .map(|p| p.summary.orientation.map(|o| (o.action, o.turn)))
        .collect();
    assert_eq!(
        actions,
        vec![
            Some((Action::Upright, Turn::None)),
            Some((Action::Upright, Turn::None)),
            Some((Action::Turned, Turn::Cw90)),
        ]
    );
    assert!(
        pages[2]
            .summary
            .to_string()
            .contains("orientation: turned 90° clockwise")
    );
}

#[test]
fn a_page_that_cannot_be_made_as_shown_fails_its_page_readers_only() {
    if !image_io() {
        return;
    }
    let pages = run(&TagCutter {
        refuse: true,
        ..TagCutter::default()
    });
    for reader in ["pool-page", "batch-page"] {
        let readings = readings_of(&pages, reader);
        assert_eq!(readings[0], vec!["file:0".to_owned()]);
        for page in [1, 2] {
            assert_eq!(readings[page].len(), 1, "{reader} page {page}");
            assert!(readings[page][0].starts_with("error: "), "{readings:?}");
        }
    }
    // The blocks are still read.
    assert_turned_blocks(&pages);
}

/// A page batch reader that wants hints (as `engine:ovis` with speculative
/// decoding): it waits for each item's cell (60 s at most, a fail-safe;
/// only the pipeline settling the cell ends it sooner), takes it, and
/// records per item what it was sent ([`describe`]), whether the wait ended
/// settled, and whether it took a hint.
#[derive(Default)]
struct HintRecorder {
    seen: Arc<Mutex<Vec<(String, bool, bool)>>>,
}

impl Reader for HintRecorder {
    fn name(&self) -> &'static str {
        "hint-page"
    }
    fn scope(&self) -> Scope {
        Scope::Page
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(2)
    }
    fn wants_hints(&self) -> bool {
        true
    }
    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Err(ReadError::Protocol("batches only".into()))
    }
    fn read_batch_until(
        &self,
        items: &[BatchItem<'_>],
        _stop: Option<&std::sync::atomic::AtomicBool>,
    ) -> Vec<Result<String, ReadError>> {
        let until = std::time::Instant::now() + Duration::from_secs(60);
        for item in items {
            let hint = item.hint.expect("a page of a reader that wants hints");
            let settled = hint.wait(until, None) == crate::reader::HintWait::Settled;
            let took = hint.take().is_some();
            self.seen
                .lock()
                .unwrap()
                .push((describe(item.image), settled, took));
        }
        items.iter().map(|i| Ok(describe(i.image))).collect()
    }
}

#[test]
fn a_turned_page_has_its_hint_on_the_request_whose_reading_is_kept() {
    if !image_io() {
        return;
    }
    // Two untagged pages, both sent before Vision answers: the first stays
    // as stored, the second is turned by Vision's answer and sent again as
    // shown.
    let images = vec![b"plain".to_vec(), JPEG.to_vec()];
    let turned = turned_copy(JPEG, Orientation::Right).unwrap();
    let recognition = Recognition {
        pages: vec![Ok(two_columns()), Ok(two_columns())],
        orientations: vec![
            PageOrientation::default(),
            PageOrientation {
                turn: Turn::Cw90,
                action: Action::Turned,
                ..PageOrientation::default()
            },
        ],
        turned: vec![None, Some(Arc::new(turned))],
    };
    let recorder = HintRecorder::default();
    let seen = Arc::clone(&recorder.seen);
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(recorder)];
    let pages = prepare_upright(
        &images,
        || recognition,
        &readers,
        &Options {
            keep_readings: true,
            ..Options::default()
        },
        &TagCutter::default(),
        None,
    )
    .unwrap();
    // In call order: the first page with its hint; the turned page as
    // stored, superseded, without one; the turned page as shown with it.
    let seen = seen.lock().unwrap().clone();
    let want = [
        ("plain".to_owned(), true, true),
        ("file:0".to_owned(), true, false),
        ("shown:6".to_owned(), true, true),
    ];
    assert_eq!(seen, want, "(sent, settled, took a hint)");
    // The reading kept of the turned page is the one that had the hint.
    assert_eq!(
        readings_of(&pages, "hint-page"),
        vec![vec!["plain".to_owned()], vec!["shown:6".to_owned()]]
    );
}
