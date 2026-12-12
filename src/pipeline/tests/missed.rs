//! The second pass for missed words (`--recover-missed`) inside the run: it
//! adds its words and changes nothing else.

use std::sync::atomic::AtomicBool;

use super::*;
use crate::imageio::GrayImage;
use crate::missed::{Reread, Skip};
use crate::reader::BatchItem;
use crate::vision::VisionError;

const WIDTH: usize = 800;
const HEIGHT_PX: usize = 500;

/// The page's grey pixels: text-like strokes under every pass-1 word, and a
/// block of the same ink below the paragraph that pass 1 did not read.
fn sheet(page: &vision::Page) -> Vec<u8> {
    let mut pixels = vec![255u8; WIDTH * HEIGHT_PX];
    let mut strokes = |x0: usize, y0: usize, x1: usize, y1: usize| {
        let mut x = x0;
        while x + 3 <= x1 {
            for y in y0..y1 {
                pixels[y * WIDTH + x..y * WIDTH + x + 3].fill(20);
            }
            x += 6;
        }
    };
    for line in &page.lines {
        for w in &line.words {
            let b = &w.bounds;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            strokes(
                b.x as usize,
                b.y as usize + 6,
                (b.x + b.width) as usize,
                (b.y + b.height) as usize - 6,
            );
        }
    }
    strokes(300, 330, 500, 360);
    pixels
}

/// Cuts nothing but the page's grey pixels, which it paints with [`sheet`].
struct GrayCutter(Vec<u8>);

impl Cutter for GrayCutter {
    fn cut(&self, _image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        rects.iter().map(|_| Ok(b"crop".to_vec())).collect()
    }

    fn cut_gray(&self, _image: &[u8], rects: &[PixelRect]) -> Vec<Result<GrayImage, String>> {
        rects
            .iter()
            .map(|r| {
                let whole = r.x == 0 && r.y == 0;
                let fits = usize::try_from(r.width).ok() == Some(WIDTH)
                    && usize::try_from(r.height).ok() == Some(HEIGHT_PX);
                if whole && fits {
                    GrayImage::new(r.width, r.height, self.0.clone())
                        .ok_or_else(|| "bad size".to_owned())
                } else {
                    Err("only the whole page".to_owned())
                }
            })
            .collect()
    }
}

/// A second pass that reads every crop as `text` over the middle half of the
/// image, so both reads of a region agree.
fn reread_as(images: &[Vec<u8>], text: &str) -> Vec<Result<vision::Page, VisionError>> {
    images
        .iter()
        .map(|png| {
            let n = |at: usize| u32::from_be_bytes(png[at..at + 4].try_into().unwrap());
            let (width, height) = (n(16), n(20));
            let (w, h) = (f64::from(width), f64::from(height));
            let bounds = rect(w / 4.0, h * 0.3, w / 2.0, h * 0.4);
            let word = vision::Word {
                text: text.to_owned(),
                bounds,
                corners: corners(bounds),
            };
            Ok(vision::Page {
                width,
                height,
                lines: vec![vision::Line {
                    text: word.text.clone(),
                    candidates: vec![word.text.clone()],
                    bounds,
                    corners: corners(bounds),
                    words: vec![word],
                }],
            })
        })
        .collect()
}

fn reread_quillwort(
    images: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Result<vision::Page, VisionError>> {
    reread_as(images, "Quillwort")
}

/// A risky word: it needs the witness.
fn reread_twelve(
    images: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Result<vision::Page, VisionError>> {
    reread_as(images, "12")
}

fn small_paragraph() -> vision::Page {
    vision::Page {
        width: u32::try_from(WIDTH).unwrap(),
        height: u32::try_from(HEIGHT_PX).unwrap(),
        ..paragraph()
    }
}

/// A batching page reader that reads every page as `reading` and every
/// witness band (a PNG) as `band`, and keeps what each batch held.
struct Batching {
    name: &'static str,
    reading: String,
    band: &'static str,
    batches: Mutex<Vec<Vec<&'static str>>>,
}

impl Batching {
    fn new(name: &'static str, reading: String, band: &'static str) -> Self {
        Self {
            name,
            reading,
            band,
            batches: Mutex::new(Vec::new()),
        }
    }

    fn trace(&self) -> Vec<Vec<&'static str>> {
        self.batches.lock().unwrap().clone()
    }
}

impl Reader for Batching {
    fn name(&self) -> &str {
        self.name
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(2)
    }
    fn read(&self, image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Ok(if image.starts_with(b"\x89PNG") {
            self.band.to_owned()
        } else {
            self.reading.clone()
        })
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        self.batches.lock().unwrap().push(
            items
                .iter()
                .map(|i| {
                    if i.image.starts_with(b"\x89PNG") {
                        "band"
                    } else {
                        "page"
                    }
                })
                .collect(),
        );
        items
            .iter()
            .map(|i| self.read(i.image, i.media_type))
            .collect()
    }
}

/// Two batching readers that correct `B-l` together and each dispute
/// other words alone: `engine:paddle` (the witness) reads `chances` and
/// `mode`, `engine:ovis` reads `todav`.
fn disputing_readers() -> (Arc<Batching>, Arc<Batching>) {
    let paddle = READING_PARAGRAPH
        .replace("changes", "chances")
        .replace("made", "mode");
    let ovis = READING_PARAGRAPH.replace("today", "todav");
    (
        Arc::new(Batching::new("engine:paddle", paddle, "Quillwort")),
        Arc::new(Batching::new("engine:ovis", ovis, "nothing")),
    )
}

/// Readers as the run takes them, sharing the test's handles.
struct Shared(Arc<Batching>);

impl Reader for Shared {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn batch_limit(&self) -> Option<usize> {
        self.0.batch_limit()
    }
    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        self.0.read(image, media_type)
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        self.0.read_batch(items)
    }
}

/// Three pages of the paragraph through the run, with the batching readers.
fn run_batching(
    recover_missed: Option<Reread>,
) -> (Vec<PreparedPage>, [Vec<Vec<&'static str>>; 2]) {
    let page = small_paragraph();
    let cutter = GrayCutter(sheet(&page));
    let (paddle, ovis) = disputing_readers();
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Shared(Arc::clone(&paddle))),
        Box::new(Shared(Arc::clone(&ovis))),
    ];
    let options = Options {
        recover_missed,
        ..Options::default()
    };
    let images = [vec![1u8], vec![2u8], vec![3u8]];
    let pages = prepare_with(
        &images,
        || vec![Ok(page.clone()), Ok(page.clone()), Ok(page)],
        &readers,
        &options,
        &cutter,
    )
    .unwrap();
    (pages, [paddle.trace(), ovis.trace()])
}

#[test]
fn recovering_missed_words_adds_them_and_leaves_every_correction_byte_identical() {
    let (off, off_batches) = run_batching(None);
    let (on, on_batches) = run_batching(Some(reread_quillwort as Reread));
    assert_eq!(off.len(), 3);
    for (off, on) in off.iter().zip(&on) {
        // The run without the pass corrects one word and disputes others.
        assert_eq!(off.summary.replaced.len(), 1, "B-l is corrected to B-1");
        assert!(
            off.summary.disputed.len() >= 3,
            "{:?}",
            off.summary.disputed
        );
        // The corrections are the same with and without the pass.
        assert_eq!(
            format!("{:?}", on.summary.replaced),
            format!("{:?}", off.summary.replaced)
        );
        assert_eq!(
            format!("{:?}", on.summary.disputed),
            format!("{:?}", off.summary.disputed)
        );
        assert_eq!(
            format!("{:?}", on.summary.held),
            format!("{:?}", off.summary.held)
        );
        assert_eq!(format!("{:?}", on.base_lines()), format!("{:?}", off.lines));
        assert!(off.summary.missed.is_none());
        assert!(off.missed.is_none());

        // The pass added the one missed word, marked, on a line of its own
        // below the paragraph.
        let report = on.summary.missed.as_ref().expect("the pass ran");
        assert_eq!(report.added, 1, "{report:?}");
        assert_eq!(on.lines.len(), off.lines.len() + 1);
        let last = on.lines.last().unwrap();
        assert_eq!(last.words.len(), 1);
        assert_eq!(last.words[0].text, "Quillwort");
        assert!(last.words[0].added.is_some());
        assert!(
            on.lines[..off.lines.len()]
                .iter()
                .flat_map(|l| &l.words)
                .all(|w| w.added.is_none())
        );
    }
    // The readers' batches are the same: the pass added none to theirs.
    assert_eq!(on_batches, off_batches);
    assert!(off_batches[0].iter().flatten().all(|&k| k == "page"));
}

#[test]
fn witness_bands_are_read_only_after_every_ordinary_batch() {
    let (off, off_batches) = run_batching(None);
    let (on, on_batches) = run_batching(Some(reread_twelve as Reread));
    let pages = off_batches[0].len();
    assert!(pages > 0);
    // The witness's own page batches first, as without the pass, then the
    // bands.
    assert_eq!(on_batches[0][..pages], off_batches[0][..]);
    assert!(
        on_batches[0][pages..]
            .iter()
            .flatten()
            .all(|&k| k == "band")
    );
    assert!(on_batches[0].len() > pages, "the bands were read");
    assert_eq!(on_batches[1], off_batches[1]);
    // `12` was not in the witness's reading: not added.
    for (off, on) in off.iter().zip(&on) {
        assert_eq!(on.summary.missed.as_ref().unwrap().added, 0);
        assert_eq!(format!("{:?}", on.lines), format!("{:?}", off.lines));
    }
}

static STOP: AtomicBool = AtomicBool::new(false);
static SECOND_PASSES: AtomicUsize = AtomicUsize::new(0);

/// The second pass that stops the run once it has answered.
fn reread_then_stop(
    images: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Result<vision::Page, VisionError>> {
    SECOND_PASSES.fetch_add(1, Ordering::SeqCst);
    STOP.store(true, Ordering::SeqCst);
    reread_quillwort(images, None)
}

#[test]
fn a_stop_during_the_pass_makes_no_more_vision_calls() {
    let page = small_paragraph();
    let cutter = GrayCutter(sheet(&page));
    let options = Options {
        recover_missed: Some(reread_then_stop),
        ..Options::default()
    };
    let images = [vec![1u8], vec![2u8], vec![3u8]];
    let pages = prepare_stoppable(
        &images,
        || vec![Ok(page.clone()); 3],
        &[],
        &options,
        &cutter,
        Some(&STOP),
    )
    .unwrap();
    assert_eq!(SECOND_PASSES.load(Ordering::SeqCst), 1);
    // The stop came during the first page's call: none of its results is
    // used, and every page is skipped as stopped.
    let skipped: Vec<Option<Skip>> = pages
        .iter()
        .map(|p| p.summary.missed.as_ref().unwrap().skipped)
        .collect();
    assert_eq!(skipped, [Some(Skip::Stopped); 3]);
    for page in &pages {
        assert_eq!(page.summary.missed.as_ref().unwrap().added, 0);
    }
}

static LANE_STOP: AtomicBool = AtomicBool::new(false);
static LANE_STOP_SEEN: Mutex<bool> = Mutex::new(false);
static LANE_STOP_CV: std::sync::Condvar = std::sync::Condvar::new();
static LANE_STOP_CALLS: AtomicUsize = AtomicUsize::new(0);

/// A crop call during which the run is stopped and whose reads then pass
/// their limits (as a watchdog that was not told of the stop would say).
fn reread_stopped_then_timing_out(
    images: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Result<vision::Page, VisionError>> {
    LANE_STOP_CALLS.fetch_add(1, Ordering::SeqCst);
    LANE_STOP.store(true, Ordering::SeqCst);
    *LANE_STOP_SEEN.lock().unwrap() = true;
    LANE_STOP_CV.notify_all();
    images
        .iter()
        .map(|_| {
            Err(VisionError::TimedOut {
                limit: Duration::from_secs(130),
                read: vision::ReadKind::MissedCrop,
            })
        })
        .collect()
}

/// A page engine whose batch waits (at most 20 s) for the stop.
struct BusyUntilStopped;

impl Reader for BusyUntilStopped {
    fn name(&self) -> &'static str {
        "engine:ovis"
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(8)
    }
    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Ok(READING_PARAGRAPH.to_owned())
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        let seen = LANE_STOP_SEEN.lock().unwrap();
        drop(
            LANE_STOP_CV
                .wait_timeout_while(seen, Duration::from_secs(20), |seen| !*seen)
                .unwrap(),
        );
        items
            .iter()
            .map(|i| self.read(i.image, i.media_type))
            .collect()
    }
}

#[test]
fn a_stop_during_a_crop_call_while_the_readers_work_ends_the_stage_as_if_it_had_not_started() {
    let page = small_paragraph();
    let cutter = GrayCutter(sheet(&page));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(BusyUntilStopped)];
    let options = Options {
        recover_missed: Some(reread_stopped_then_timing_out),
        ..Options::default()
    };
    let images = [vec![1u8], vec![2u8], vec![3u8]];
    let pages = prepare_stoppable(
        &images,
        || vec![Ok(page.clone()); 3],
        &readers,
        &options,
        &cutter,
        Some(&LANE_STOP),
    )
    .unwrap();
    // One crop call; its timeouts came after the stop, so they abandon
    // nothing: every page is stopped, as when the serial stage started after
    // the readers with the flag set, and no word is added.
    assert_eq!(LANE_STOP_CALLS.load(Ordering::SeqCst), 1);
    let skipped: Vec<Option<Skip>> = pages
        .iter()
        .map(|p| p.summary.missed.as_ref().unwrap().skipped)
        .collect();
    assert_eq!(skipped, [Some(Skip::Stopped); 3]);
    for page in &pages {
        assert_eq!(page.summary.missed.as_ref().unwrap().added, 0);
    }
}

/// A page reader that always reads the paragraph with `B-1` right.
struct Fixed(&'static str);

impl Reader for Fixed {
    fn name(&self) -> &str {
        self.0
    }
    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Ok(READING_PARAGRAPH.to_owned())
    }
}

#[test]
fn the_expected_file_holds_a_dropped_candidates_text_only_with_show_text() {
    let page = small_paragraph();
    let cutter = GrayCutter(sheet(&page));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Fixed("a")), Box::new(Fixed("b"))];
    let options = Options {
        recover_missed: Some(reread_twelve),
        ..Options::default()
    };
    let images = [TINY_JPEG.to_vec()];
    let pages = prepare_with(&images, || vec![Ok(page)], &readers, &options, &cutter).unwrap();
    let (_, reports) = write_pdf(Vec::new(), &images, &pages, 72.0).unwrap();
    let word = |show_text: bool| {
        expected_json(&pages, &reports, 72.0, show_text)["pages"][0]["missed"]["words"][0].clone()
    };
    // `12` with no witness reader: dropped.
    let hidden = word(false);
    assert_eq!(hidden["gate"], "witness");
    assert!(hidden.get("text").is_none(), "{hidden}");
    assert_eq!(word(true)["text"], "12");
}

/// The paragraph and a `Total` at the start of the row of the unread ink
/// (330 to 360, from x 300), its row neighbour.
fn paragraph_with_total() -> vision::Page {
    let mut page = small_paragraph();
    page.lines.push(text_line("Total", 100.0, 325.0));
    page
}

/// The paragraph with `Total` through the run with `engine:paddle` (whose
/// bands read as nothing, so it confirms no word) and `engine:ovis` reading
/// the page as `ovis`; the second pass finds `12` beside `Total`.
fn run_with_ovis_reading(ovis: String) -> Vec<PreparedPage> {
    let page = paragraph_with_total();
    let cutter = GrayCutter(sheet(&page));
    let paddle = Arc::new(Batching::new(
        "engine:paddle",
        format!("{READING_PARAGRAPH}\nTotal"),
        "nothing",
    ));
    let ovis = Arc::new(Batching::new("engine:ovis", ovis, "nothing"));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(paddle)), Box::new(Shared(ovis))];
    let options = Options {
        recover_missed: Some(reread_twelve),
        ..Options::default()
    };
    let images = [vec![1u8], vec![2u8]];
    prepare_with(
        &images,
        || vec![Ok(page.clone()), Ok(page)],
        &readers,
        &options,
        &cutter,
    )
    .unwrap()
}

#[test]
fn an_extra_copy_in_ovis_s_page_reading_admits_a_word_the_band_did_not_confirm() {
    // Ovis's reading holds a `12` that the page's text layer lacks, right
    // after its row neighbour `Total`.
    let pages = run_with_ovis_reading(format!("{READING_PARAGRAPH}\nTotal 12"));
    for page in &pages {
        let report = page.summary.missed.as_ref().unwrap();
        assert_eq!(report.added, 1, "{report:?}");
        assert_eq!(report.admitted, [0, 1, 0]);
        assert_eq!(report.cap_exempt, 1);
        let added: Vec<&str> = page
            .lines
            .iter()
            .flat_map(|l| &l.words)
            .filter(|w| w.added.is_some())
            .map(|w| w.text.as_str())
            .collect();
        assert_eq!(added, ["12"]);
    }
    // A reading with no extra `12` witnesses nothing, and neither does one
    // whose `12` is not beside `Total`.
    for ovis in [
        format!("{READING_PARAGRAPH}\nTotal"),
        format!("{READING_PARAGRAPH}\nTotal\n12"),
    ] {
        for page in &run_with_ovis_reading(ovis) {
            let report = page.summary.missed.as_ref().unwrap();
            assert_eq!(report.added, 0, "{report:?}");
            assert_eq!(report.admitted, [0, 0, 0]);
        }
    }
}

static TIMEOUT_CALLS: AtomicUsize = AtomicUsize::new(0);

/// A second pass whose second call (the second page's crops) does not
/// answer in time, twice; every other call reads `12`, a risky word whose
/// band waits for the witness.
fn reread_second_times_out(
    images: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Result<vision::Page, VisionError>> {
    let call = TIMEOUT_CALLS.fetch_add(1, Ordering::SeqCst);
    let mut read = reread_twelve(images, None);
    if call == 1 {
        read[0] = Err(VisionError::TimedOut {
            limit: std::time::Duration::from_secs(130),
            read: vision::ReadKind::MissedCrop,
        });
    }
    read
}

#[test]
fn a_crop_timeout_stops_the_stage_for_the_document_and_every_page_keeps_its_text() {
    let page = small_paragraph();
    let cutter = GrayCutter(sheet(&page));
    let (paddle, ovis) = disputing_readers();
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Shared(Arc::clone(&paddle))),
        Box::new(Shared(Arc::clone(&ovis))),
    ];
    let run = |recover_missed: Option<Reread>| {
        let options = Options {
            recover_missed,
            ..Options::default()
        };
        let images = [vec![1u8], vec![2u8], vec![3u8], vec![4u8]];
        prepare_with(
            &images,
            || vec![Ok(page.clone()); 4],
            &readers,
            &options,
            &cutter,
        )
        .expect("the scan still publishes")
    };
    let off = run(None);
    let batches = paddle.trace().len();
    let on = run(Some(reread_second_times_out));
    // The first page's call, then the second page's, which timed out; no
    // call for the third and fourth pages.
    assert_eq!(TIMEOUT_CALLS.load(Ordering::SeqCst), 2);
    let skipped: Vec<Option<Skip>> = on
        .iter()
        .map(|p| p.summary.missed.as_ref().unwrap().skipped)
        .collect();
    assert_eq!(
        skipped,
        [
            Some(Skip::Abandoned),
            Some(Skip::VisionTimeout),
            Some(Skip::Abandoned),
            Some(Skip::Abandoned)
        ]
    );
    // Every page has its text without the stage, the first one too though
    // its crops were read.
    for (off, on) in off.iter().zip(&on) {
        assert_eq!(on.summary.missed.as_ref().unwrap().added, 0);
        assert_eq!(format!("{:?}", on.lines), format!("{:?}", off.lines));
    }
    // No witness band was read: the witness's batches are its page batches.
    assert_eq!(paddle.trace().len(), 2 * batches);
    assert!(paddle.trace().iter().flatten().all(|&k| k == "page"));
    let line = on[2].summary.missed.as_ref().unwrap();
    let shown = format!("{}", Shown(line));
    assert!(shown.contains("no word added on any page"), "{shown}");
}

static AFTER_PASS1_TIMEOUT: AtomicUsize = AtomicUsize::new(0);

fn reread_counting(
    images: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Result<vision::Page, VisionError>> {
    AFTER_PASS1_TIMEOUT.fetch_add(1, Ordering::SeqCst);
    reread_quillwort(images, None)
}

#[test]
fn a_pass1_vision_timeout_skips_the_stage() {
    let page = small_paragraph();
    let cutter = GrayCutter(sheet(&page));
    let options = Options {
        recover_missed: Some(reread_counting),
        ..Options::default()
    };
    let images = [vec![1u8], vec![2u8], vec![3u8]];
    let timed_out = Err(VisionError::TimedOut {
        limit: std::time::Duration::from_secs(130),
        read: vision::ReadKind::Page,
    });
    let result = prepare_with(
        &images,
        || vec![Ok(page.clone()), timed_out.clone(), Ok(page.clone())],
        &[],
        &options,
        &cutter,
    );
    assert!(
        matches!(result, Err(PipelineError::Vision { page: 1, .. })),
        "{result:?}"
    );
    assert_eq!(AFTER_PASS1_TIMEOUT.load(Ordering::SeqCst), 0);
}

// ---- the stage beside the readers ----------------------------------------------

/// Set once the second pass has read a crop.
static REREAD_SEEN: Mutex<bool> = Mutex::new(false);
static REREAD_SEEN_CV: std::sync::Condvar = std::sync::Condvar::new();

/// The second pass that says it ran.
fn reread_signalling(
    images: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Result<vision::Page, VisionError>> {
    *REREAD_SEEN.lock().unwrap() = true;
    REREAD_SEEN_CV.notify_all();
    reread_quillwort(images, None)
}

/// A page engine whose batch waits (at most 20 s) until the second pass has
/// read a crop, and records whether it saw that happen.
struct WaitsForThePass {
    saw: Mutex<Vec<bool>>,
}

impl Reader for WaitsForThePass {
    fn name(&self) -> &'static str {
        "engine:ovis"
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(8)
    }
    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Ok(READING_PARAGRAPH.to_owned())
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        let seen = REREAD_SEEN.lock().unwrap();
        let (seen, _) = REREAD_SEEN_CV
            .wait_timeout_while(seen, Duration::from_secs(20), |seen| !*seen)
            .unwrap();
        self.saw.lock().unwrap().push(*seen);
        items
            .iter()
            .map(|i| self.read(i.image, i.media_type))
            .collect()
    }
}

/// Shares a test's reader with the run.
struct Lent(Arc<WaitsForThePass>);

impl Reader for Lent {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn batch_limit(&self) -> Option<usize> {
        self.0.batch_limit()
    }
    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        self.0.read(image, media_type)
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        self.0.read_batch(items)
    }
}

#[test]
fn the_second_pass_reads_while_an_engine_batch_is_in_flight() {
    let page = small_paragraph();
    let cutter = GrayCutter(sheet(&page));
    let engine = Arc::new(WaitsForThePass {
        saw: Mutex::new(Vec::new()),
    });
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Lent(Arc::clone(&engine)))];
    let options = Options {
        recover_missed: Some(reread_signalling),
        ..Options::default()
    };
    let images = [vec![1u8], vec![2u8]];
    let pages = prepare_with(
        &images,
        || vec![Ok(page.clone()), Ok(page.clone())],
        &readers,
        &options,
        &cutter,
    )
    .unwrap();
    // The engine's one batch was still running when the second pass read
    // its first crop.
    assert_eq!(*engine.saw.lock().unwrap(), [true]);
    for page in &pages {
        assert_eq!(page.summary.missed.as_ref().unwrap().added, 1);
    }
}

/// What the stage did, in order: `reread` for a second-pass call, `band` for
/// a witness batch.
static EVENTS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

fn reread_twelve_logged(
    images: &[Vec<u8>],
    _stop: Option<&AtomicBool>,
) -> Vec<Result<vision::Page, VisionError>> {
    EVENTS.lock().unwrap().push("reread");
    reread_twelve(images, None)
}

/// `engine:paddle` that confirms every band as `12`, logging its batches.
struct LoggedWitness;

impl Reader for LoggedWitness {
    fn name(&self) -> &'static str {
        "engine:paddle"
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(2)
    }
    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Ok("12".to_owned())
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        EVENTS.lock().unwrap().push("band");
        items.iter().map(|_| Ok("12".to_owned())).collect()
    }
}

#[test]
fn the_planning_runs_ahead_until_the_first_band_read_and_then_waits_for_the_lane() {
    let page = small_paragraph();
    let cutter = GrayCutter(sheet(&page));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(LoggedWitness)];
    let lane_done = Latch::default();
    let recovery = Recovery {
        cutter: &cutter,
        reread: reread_twelve_logged,
        readers: &readers,
        crop_bytes: DEFAULT_CROP_BUDGET,
        dpi: 300.0,
        stop: None,
        lane_done: &lane_done,
    };
    let image = [1u8];
    let input = Planning {
        pages: Arc::new(vec![Ok(page.clone()), Ok(page.clone()), Ok(page)]),
        actions: vec![None; 3],
        images: (0..3).map(|_| PageBytes::File(&image)).collect(),
    };
    let events = || EVENTS.lock().unwrap().clone();
    let (arrived, before, plans) = thread::scope(|s| {
        let planning = s.spawn(|| recover_missed(&input, &recovery));
        // The first two pages are planned beside the lane; their two bands
        // fill a witness batch, which the serial stage read right after the
        // second page: the planning waits there for the lane. The latch is
        // opened and the planning joined before anything is asserted, so a
        // failed assertion cannot leave the planning waiting.
        let arrived = lane_done.wait_for_a_waiter(Duration::from_secs(20));
        let before = events();
        lane_done.open(LaneEnd::Drained { stopped: false });
        (arrived, before, planning.join().unwrap().0)
    });
    assert!(arrived, "the planning never waited for the lane");
    assert_eq!(before, ["reread", "reread"]);
    // Once the lane is done, the batch is read, the third page planned, and
    // its band read at the end: the serial stage's calls, in its order.
    assert_eq!(events(), ["reread", "reread", "band", "reread", "band"]);
    for plan in plans.iter().flatten() {
        assert!(plan.bands.iter().all(|b| b.png.is_none()));
        let twelve = &plan.candidates[0];
        assert_eq!(twelve.admitted, Some(crate::missed::Admitted::Band));
    }
}

/// Witness calls made for a run that unwinds (there must be none).
static UNWOUND_BANDS: AtomicUsize = AtomicUsize::new(0);

/// `engine:paddle` that counts its batches in [`UNWOUND_BANDS`].
struct CountedWitness;

impl Reader for CountedWitness {
    fn name(&self) -> &'static str {
        "engine:paddle"
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(2)
    }
    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Ok("12".to_owned())
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        UNWOUND_BANDS.fetch_add(1, Ordering::SeqCst);
        items.iter().map(|_| Ok("12".to_owned())).collect()
    }
}

#[test]
fn a_run_that_unwinds_before_its_readers_are_joined_reads_no_band() {
    let page = small_paragraph();
    let cutter = GrayCutter(sheet(&page));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(CountedWitness)];
    let lane_done = Latch::default();
    let recovery = Recovery {
        cutter: &cutter,
        reread: reread_twelve,
        readers: &readers,
        crop_bytes: DEFAULT_CROP_BUDGET,
        dpi: 300.0,
        stop: None,
        lane_done: &lane_done,
    };
    let image = [1u8];
    let input = Planning {
        pages: Arc::new(vec![Ok(page.clone()), Ok(page)]),
        actions: vec![None; 2],
        images: (0..2).map(|_| PageBytes::File(&image)).collect(),
    };
    let (arrived, plans) = thread::scope(|s| {
        let planning = s.spawn(|| recover_missed(&input, &recovery));
        let arrived = lane_done.wait_for_a_waiter(Duration::from_secs(20));
        // The run unwinds: its guard opens the latch as cancelled.
        let unwinding = thread::scope(|inner| {
            inner
                .spawn(|| {
                    let _guard = CancelOnDrop(&lane_done);
                    panic!("test: the run unwinds before its readers are joined");
                })
                .join()
        });
        assert!(unwinding.is_err());
        (arrived, planning.join().unwrap().0)
    });
    assert!(arrived, "the planning never waited for the lane");
    // The planning gave its plans up and the witness read nothing.
    assert!(plans.is_empty(), "{plans:?}");
    assert_eq!(UNWOUND_BANDS.load(Ordering::SeqCst), 0);
    // A latch opened as drained after that stays cancelled.
    lane_done.open(LaneEnd::Drained { stopped: false });
    assert_eq!(lane_done.wait(), LaneEnd::Cancelled);
}

#[test]
fn a_planning_thread_that_cannot_start_plans_after_the_lane_with_the_same_result() {
    let (normal, normal_batches) = run_batching(Some(reread_twelve as Reread));
    // Only batch readers: no pool workers, the lane is thread 0 and the
    // planning thread 2.
    pool::FAIL_SPAWN_AT.with(|f| f.set(Some(2)));
    let (inline, inline_batches) = run_batching(Some(reread_twelve as Reread));
    pool::FAIL_SPAWN_AT.with(|f| f.set(None));
    assert_eq!(inline_batches, normal_batches);
    for (normal, inline) in normal.iter().zip(&inline) {
        let report = |p: &PreparedPage| {
            let mut report = p.summary.missed.clone().unwrap();
            report.elapsed = Duration::ZERO;
            report.witness_elapsed = Duration::ZERO;
            report
        };
        assert_eq!(report(inline), report(normal));
        assert_eq!(format!("{:?}", inline.lines), format!("{:?}", normal.lines));
    }
}

#[test]
fn a_run_times_its_stages_and_its_readers() {
    let page = small_paragraph();
    let cutter = GrayCutter(sheet(&page));
    let (paddle, ovis) = disputing_readers();
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(paddle)), Box::new(Shared(ovis))];
    let options = Options {
        recover_missed: Some(reread_twelve),
        ..Options::default()
    };
    let images = [vec![1u8], vec![2u8], vec![3u8]];
    let (pages, _, times) = prepare_painted(
        &images,
        || Recognition::from(vec![Ok(page.clone()); 3]),
        &readers,
        &options,
        &cutter,
        None,
        false,
    )
    .unwrap();
    assert_eq!(pages.len(), 3);
    assert_eq!(times.bleed, None);
    let names: Vec<&str> = times.readers.iter().map(|r| r.reader.as_str()).collect();
    assert_eq!(names, ["engine:paddle", "engine:ovis"]);
    for reader in &times.readers {
        // Three pages in batches of two: two calls, three items.
        let (requests, _) = reader.lane.expect("a lane reader");
        assert_eq!((requests, reader.calls), (2, 3));
    }
    assert!(times.missed.is_some());
    let shown = times.to_string();
    let lines: Vec<&str> = shown.lines().collect();
    assert_eq!(lines.len(), 3, "{shown}");
    assert!(lines[0].starts_with("timings: vision pass 1 "), "{shown}");
    assert!(lines[0].contains("; layout+crop+encode "), "{shown}");
    assert!(!lines[0].contains("bleed-through"), "{shown}");
    assert!(
        lines[1].starts_with("timings: lane wait after the cutting: engine:paddle "),
        "{shown}"
    );
    assert!(
        lines[1].contains("(3 items in 2 lane calls, busy "),
        "{shown}"
    );
    assert!(
        lines[2].starts_with("timings: missed words: planning "),
        "{shown}"
    );
}

/// A report as its summary line prints it.
struct Shown<'a>(&'a crate::missed::Report);

impl std::fmt::Display for Shown<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.write(f, false)
    }
}
