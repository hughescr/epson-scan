//! Strips in the pipeline: a batch reader that asks for them
//! ([`StripPolicy`]) reads each block as strips, one batch item each; the
//! block's reading is the strips' readings in order; every other reader, and
//! a run with no policy, reads each block whole. Fake readers and a fake cutter that
//! can read the pixels of the lines of [`two_columns`]; no model, no Vision.

use super::batch::Shared;
use super::*;
use crate::imageio::GrayImage;
use crate::reader::{BatchItem, StripPolicy};

/// The page of [`two_columns`], 6 lines a block at 50 px pitch (box rows
/// 100..140, 150..190, ...): the left block's crop is x 80, y 80, 260 x 330
/// px, the right block's x 1480. At 3 lines a strip it is cut in the blank
/// rows between lines 3 and 4: rows 245 (page) on, 165 rows each.
const LEFT: u32 = 80;
const RIGHT: u32 = 1480;
const BLOCK_ROWS: u32 = 330;
const CUT: u32 = 165;

/// A batch reader of block crops: the text of a crop `t` is read as
/// `name:t`; a crop whose text has `FAIL` in it is an engine error.
struct StripReader {
    name: &'static str,
    limit: usize,
    policy: Option<StripPolicy>,
    /// The crops of every batch call, as text, in call order.
    batches: Mutex<Vec<Vec<String>>>,
    /// The `dpi` the items came with.
    reads: AtomicUsize,
}

impl StripReader {
    fn new(name: &'static str, limit: usize, policy: impl Into<Option<StripPolicy>>) -> Self {
        Self {
            name,
            limit,
            policy: policy.into(),
            batches: Mutex::new(Vec::new()),
            reads: AtomicUsize::new(0),
        }
    }

    fn sizes(&self) -> Vec<usize> {
        self.batches.lock().unwrap().iter().map(Vec::len).collect()
    }

    fn crops(&self) -> Vec<String> {
        self.batches
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .cloned()
            .collect()
    }
}

impl Reader for StripReader {
    fn name(&self) -> &str {
        self.name
    }
    fn scope(&self) -> Scope {
        Scope::Block
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(self.limit)
    }
    fn strip_policy(&self) -> Option<StripPolicy> {
        self.policy
    }
    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        Err(ReadError::Protocol("one call per item".to_owned()))
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        let texts: Vec<String> = items
            .iter()
            .map(|i| String::from_utf8_lossy(i.image).into_owned())
            .collect();
        let results = texts
            .iter()
            .map(|t| {
                if t.contains("FAIL") {
                    Err(ReadError::Engine("cannot read".to_owned()))
                } else {
                    Ok(format!("{}:{t}", self.name))
                }
            })
            .collect();
        self.batches.lock().unwrap().push(texts);
        results
    }
}

/// A block reader of the worker pool: reads each whole crop as `whole:text`.
struct Whole;

impl Reader for Whole {
    fn name(&self) -> &'static str {
        "whole"
    }
    fn scope(&self) -> Scope {
        Scope::Block
    }
    fn read(&self, image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Ok(format!("whole:{}", String::from_utf8_lossy(image)))
    }
}

/// Cuts a crop as the text `crop:x:y:h`, and can give the pixels of the
/// lines of [`two_columns`] (ink in the rows of each box, a few columns of
/// its own per line).
#[derive(Default)]
struct InkCutter {
    cut_calls: AtomicUsize,
    gray_calls: AtomicUsize,
    /// The rectangles of each `cut` call.
    seen: Mutex<Vec<Vec<PixelRect>>>,
    /// Pixels cannot be had.
    blind: bool,
    /// A crop at this `(x, y)` cannot be cut.
    broken: Option<(u32, u32)>,
}

impl Cutter for InkCutter {
    fn cut(&self, _image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        self.cut_calls.fetch_add(1, Ordering::SeqCst);
        self.seen.lock().unwrap().push(rects.to_vec());
        rects
            .iter()
            .map(|r| {
                if self.broken == Some((r.x, r.y)) {
                    Err("no pixels".to_owned())
                } else {
                    Ok(format!("crop:{}:{}:{}", r.x, r.y, r.height).into_bytes())
                }
            })
            .collect()
    }

    fn cut_gray(&self, _image: &[u8], rects: &[PixelRect]) -> Vec<Result<GrayImage, String>> {
        self.gray_calls.fetch_add(1, Ordering::SeqCst);
        rects
            .iter()
            .map(|r| {
                if self.blind {
                    return Err("no pixels".to_owned());
                }
                let width = r.width as usize;
                let mut pixels = vec![255_u8; width * r.height as usize];
                for line in 0..ROWS {
                    let top = 100 + 50 * u32::try_from(line).unwrap();
                    for y in top.max(r.y)..(top + 40).min(r.y + r.height) {
                        let at = (y - r.y) as usize * width + 10 + 8 * (line % 10);
                        pixels[at..at + 6].fill(0);
                    }
                }
                Ok(GrayImage::new(r.width, r.height, pixels).unwrap())
            })
            .collect()
    }
}

/// An [`InkCutter`] that cannot give pixels (the trait's default
/// `cut_gray`).
struct NoPixels(InkCutter);

impl Cutter for NoPixels {
    fn cut(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        self.0.cut(image, rects)
    }
}

/// An [`InkCutter`] whose strip 1 of the right block is an image that "cannot
/// be read": the crop text has FAIL in it.
struct Failing(InkCutter);

impl Cutter for Failing {
    fn cut(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        let mut cuts = self.0.cut(image, rects);
        for (cut, r) in cuts.iter_mut().zip(rects) {
            if (r.x, r.y) == (RIGHT, 80 + CUT) {
                *cut = Ok(b"FAIL".to_vec());
            }
        }
        cuts
    }

    fn cut_gray(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<GrayImage, String>> {
        self.0.cut_gray(image, rects)
    }
}

fn policy(max_lines: u32, floor_pixels: u32, max_dpi: u32) -> StripPolicy {
    StripPolicy {
        max_lines,
        floor_pixels,
        max_dpi,
    }
}

/// A policy under which the test blocks (85 800 px) are cut in two at
/// 3 lines: no resolution cap, a floor of 10 000 px.
fn small_floor() -> StripPolicy {
    policy(3, 10_000, 2400)
}

fn run(
    readers: &[Box<dyn Reader>],
    cutter: &InkCutter,
    dpi: f64,
    crop_budget: usize,
) -> PreparedPage {
    let images = vec![vec![1_u8]];
    prepare_with(
        &images,
        || vec![Ok(two_columns())],
        readers,
        &Options {
            dpi,
            crop_budget,
            keep_readings: true,
            workers: 2,
            ..Options::default()
        },
        cutter,
    )
    .unwrap()
    .remove(0)
}

fn reading(page: &PreparedPage, reader: &str, block: usize) -> Result<String, ReadError> {
    let mut found = page
        .readings
        .iter()
        .filter(|o| o.reader == reader && o.block == Some(block));
    let outcome = found
        .next()
        .unwrap_or_else(|| panic!("no {reader} {block}"));
    assert!(found.next().is_none(), "two outcomes for {reader} {block}");
    outcome.result.clone()
}

fn crop(x: u32, y: u32, height: u32) -> String {
    format!("crop:{x}:{y}:{height}")
}

#[test]
fn a_block_is_read_as_strips_and_its_reading_is_theirs_in_order() {
    let reader = Arc::new(StripReader::new("s", 48, small_floor()));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&reader)))];
    let cutter = InkCutter::default();
    let page = run(&readers, &cutter, DEFAULT_DPI, DEFAULT_CROP_BUDGET);
    // One item per strip, all in one batch, in block then strip order.
    assert_eq!(
        reader.crops(),
        [
            crop(LEFT, 80, CUT),
            crop(LEFT, 80 + CUT, CUT),
            crop(RIGHT, 80, CUT),
            crop(RIGHT, 80 + CUT, CUT),
        ]
    );
    assert_eq!(reader.sizes(), [4]);
    assert_eq!(reader.reads.load(Ordering::SeqCst), 0);
    // One outcome per block, the strips joined with newlines in order.
    for (block, x) in [(0, LEFT), (1, RIGHT)] {
        assert_eq!(
            reading(&page, "s", block),
            Ok(format!(
                "s:{}\ns:{}",
                crop(x, 80, CUT),
                crop(x, 80 + CUT, CUT)
            ))
        );
    }
    assert_eq!(page.readings.len(), 2);
    // The reader's call count is the blocks', not the strips'.
    let stats = &page.summary.readers[0];
    assert_eq!((stats.calls, stats.failed), (2, 0));
    // The crops are the strips that were cut, not the blocks.
    assert_eq!((page.summary.crops.cut, page.summary.crops.failed), (4, 0));
    // The summary says how many strips each block was cut into.
    let strips: Vec<(usize, usize)> = page
        .summary
        .strips
        .iter()
        .map(|s| (s.block, s.strips))
        .collect();
    assert_eq!(strips, [(0, 2), (1, 2)]);
    let text = page.summary.to_string();
    assert!(
        text.contains("\n  strips (s): block 0 in 2, block 1 in 2; 0 blocks read whole"),
        "{text}"
    );
    // The pixels once, then only the strips cut: no whole crop was needed.
    assert_eq!(cutter.gray_calls.load(Ordering::SeqCst), 1);
    assert_eq!(cutter.cut_calls.load(Ordering::SeqCst), 1);
    assert_eq!(cutter.seen.lock().unwrap()[0].len(), 4);
}

#[test]
fn strips_count_against_the_batch_limit_and_may_span_batches() {
    let reader = Arc::new(StripReader::new("s", 3, small_floor()));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&reader)))];
    let page = run(
        &readers,
        &InkCutter::default(),
        DEFAULT_DPI,
        DEFAULT_CROP_BUDGET,
    );
    // Four strips, three to a batch: the second strip of the right block
    // comes in the second batch, and the block is stitched all the same.
    assert_eq!(reader.sizes(), [3, 1]);
    assert_eq!(
        reading(&page, "s", 1),
        Ok(format!(
            "s:{}\ns:{}",
            crop(RIGHT, 80, CUT),
            crop(RIGHT, 80 + CUT, CUT)
        ))
    );
    assert_eq!(page.readings.len(), 2);
}

#[test]
fn strips_count_against_the_crop_budget() {
    // A budget of one byte lets one crop through at a time: every strip
    // waits for the one before it to be read.
    let reader = Arc::new(StripReader::new("s", 48, small_floor()));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&reader)))];
    let page = run(&readers, &InkCutter::default(), DEFAULT_DPI, 1);
    assert_eq!(reader.sizes(), [1, 1, 1, 1]);
    assert_eq!(
        reading(&page, "s", 0),
        Ok(format!(
            "s:{}\ns:{}",
            crop(LEFT, 80, CUT),
            crop(LEFT, 80 + CUT, CUT)
        ))
    );
    assert_eq!(page.readings.len(), 2);
}

#[test]
fn without_a_policy_the_blocks_are_read_whole_and_no_pixels_are_looked_at() {
    let reader = Arc::new(StripReader::new("s", 48, None));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&reader)))];
    let cutter = InkCutter::default();
    let page = run(&readers, &cutter, DEFAULT_DPI, DEFAULT_CROP_BUDGET);
    assert_eq!(
        reader.crops(),
        [crop(LEFT, 80, BLOCK_ROWS), crop(RIGHT, 80, BLOCK_ROWS)]
    );
    assert_eq!(reader.sizes(), [2]);
    assert_eq!(cutter.gray_calls.load(Ordering::SeqCst), 0);
    assert_eq!(cutter.cut_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        reading(&page, "s", 0),
        Ok(format!("s:{}", crop(LEFT, 80, BLOCK_ROWS)))
    );
}

#[test]
fn a_block_with_no_more_lines_than_a_strip_is_read_whole_without_looking_at_it() {
    let reader = Arc::new(StripReader::new("s", 48, Some(policy(6, 10_000, 2400))));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&reader)))];
    let cutter = InkCutter::default();
    let page = run(&readers, &cutter, DEFAULT_DPI, DEFAULT_CROP_BUDGET);
    assert_eq!(
        reader.crops(),
        [crop(LEFT, 80, BLOCK_ROWS), crop(RIGHT, 80, BLOCK_ROWS)]
    );
    assert_eq!(cutter.gray_calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        reading(&page, "s", 1),
        Ok(format!("s:{}", crop(RIGHT, 80, BLOCK_ROWS)))
    );
}

#[test]
fn every_strip_holds_the_floor_with_a_margin() {
    // The blocks are 260 x 330 px = 85 800 px, cut in two of 165 rows
    // (42 900 px each). A strip is sent only if its area at the resolution
    // cap holds 1.15 times the floor (the engine rounds each side to 28 px);
    // else the whole block is.
    let cases = [
        // (max_dpi, floor, strips per block, whether the pixels are looked at)
        // No cap: 42 900 px a strip, so up to a floor of 37 304.
        (2400, 37_000, 2, true),
        (2400, 38_000, 1, true),
        // The floor itself fits twice but the margin does not.
        (2400, 40_000, 1, true),
        (2400, 50_000, 1, false),
        // A cap of 150 dpi at 300: a quarter, 10 725 px a strip, up to a
        // floor of 9 326.
        (150, 9_000, 2, true),
        (150, 9_500, 1, true),
        (150, 11_000, 1, false),
        // 200 dpi: four ninths, 19 067 px a strip, up to a floor of 16 580.
        (200, 16_000, 2, true),
        (200, 17_000, 1, true),
        (200, 19_000, 1, true),
        (200, 20_000, 1, false),
    ];
    for (max_dpi, floor, strips, looked) in cases {
        let what = format!("cap {max_dpi}, floor {floor}");
        let reader = Arc::new(StripReader::new("s", 48, Some(policy(3, floor, max_dpi))));
        let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&reader)))];
        let cutter = InkCutter::default();
        let _ = run(&readers, &cutter, 300.0, DEFAULT_CROP_BUDGET);
        let crops = reader.crops();
        assert_eq!(crops.len(), 2 * strips, "{what}");
        // The sizes of what was sent, from the crops' text.
        let scale = pixel_scale(max_dpi, 300.0).unwrap_or(1.0);
        for sent in &crops {
            let rows: f64 = sent.rsplit(':').next().unwrap().parse().unwrap();
            let area = f64::from(260_u32) * rows * scale * scale;
            if strips > 1 {
                assert!(area >= 1.15 * f64::from(floor), "{what}: {sent} is {area}");
            } else {
                assert_eq!(rows, f64::from(BLOCK_ROWS), "{what}: {sent}");
            }
        }
        // A block that cannot have two strips is not even looked at.
        assert_eq!(
            cutter.gray_calls.load(Ordering::SeqCst),
            usize::from(looked),
            "{what}"
        );
    }
}

#[test]
fn a_block_whose_pixels_cannot_be_had_is_read_whole() {
    let reader = Arc::new(StripReader::new("s", 48, small_floor()));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&reader)))];
    let cutter = InkCutter {
        blind: true,
        ..InkCutter::default()
    };
    let page = run(&readers, &cutter, DEFAULT_DPI, DEFAULT_CROP_BUDGET);
    assert_eq!(
        reader.crops(),
        [crop(LEFT, 80, BLOCK_ROWS), crop(RIGHT, 80, BLOCK_ROWS)]
    );
    assert_eq!(reading(&page, "s", 0).map(|t| t.lines().count()), Ok(1));
    // And a cutter that cannot give pixels at all (the trait's default).
    let reader = Arc::new(StripReader::new("s", 48, small_floor()));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&reader)))];
    let images = vec![vec![1_u8]];
    let pages = prepare_with(
        &images,
        || vec![Ok(two_columns())],
        &readers,
        &Options::default(),
        &NoPixels(InkCutter::default()),
    )
    .unwrap();
    assert_eq!(pages.len(), 1);
    assert_eq!(reader.sizes(), [2]);
}

#[test]
fn a_strip_that_cannot_be_cut_fails_its_block_and_no_other() {
    let reader = Arc::new(StripReader::new("s", 48, small_floor()));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&reader)))];
    let cutter = InkCutter {
        broken: Some((LEFT, 80 + CUT)),
        ..InkCutter::default()
    };
    let page = run(&readers, &cutter, DEFAULT_DPI, DEFAULT_CROP_BUDGET);
    assert!(
        matches!(reading(&page, "s", 0), Err(ReadError::Image(_))),
        "{page:?}"
    );
    assert!(reading(&page, "s", 1).is_ok());
    // Only the right block's strips were sent.
    assert_eq!(
        reader.crops(),
        [crop(RIGHT, 80, CUT), crop(RIGHT, 80 + CUT, CUT)]
    );
    let stats = &page.summary.readers[0];
    assert_eq!((stats.calls, stats.failed), (2, 1));
    // Three of the four strips were cut; one was not.
    assert_eq!((page.summary.crops.cut, page.summary.crops.failed), (3, 1));
    // The summary counts the blocks that were sent: not the left one.
    let strips: Vec<(usize, usize)> = page
        .summary
        .strips
        .iter()
        .map(|s| (s.block, s.strips))
        .collect();
    assert_eq!(strips, [(1, 2)]);
}

#[test]
fn a_block_whose_whole_crop_cannot_be_cut_is_not_noted_as_read_whole() {
    let reader = Arc::new(StripReader::new("s", 48, small_floor()));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&reader)))];
    // No pixels, so no block is cut into strips; the left block's whole crop
    // fails.
    let cutter = InkCutter {
        blind: true,
        broken: Some((LEFT, 80)),
        ..InkCutter::default()
    };
    let page = run(&readers, &cutter, DEFAULT_DPI, DEFAULT_CROP_BUDGET);
    assert!(matches!(reading(&page, "s", 0), Err(ReadError::Image(_))));
    assert!(reading(&page, "s", 1).is_ok());
    let strips: Vec<(usize, usize)> = page
        .summary
        .strips
        .iter()
        .map(|s| (s.block, s.strips))
        .collect();
    assert_eq!(strips, [(1, 1)]);
    let text = page.summary.to_string();
    assert!(
        text.contains("\n  strips (s): no block cut; 1 blocks read whole"),
        "{text}"
    );
}

#[test]
fn a_strip_that_cannot_be_read_fails_its_block_with_its_error() {
    let reader = Arc::new(StripReader::new("s", 48, small_floor()));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&reader)))];
    let images = vec![vec![1_u8]];
    let page = prepare_with(
        &images,
        || vec![Ok(two_columns())],
        &readers,
        &Options {
            keep_readings: true,
            ..Options::default()
        },
        &Failing(InkCutter::default()),
    )
    .unwrap()
    .remove(0);
    assert_eq!(
        reading(&page, "s", 1),
        Err(ReadError::Engine("cannot read".to_owned()))
    );
    assert!(reading(&page, "s", 0).is_ok());
    let stats = &page.summary.readers[0];
    assert_eq!((stats.calls, stats.failed), (2, 1));
}

#[test]
fn other_readers_are_not_given_strips() {
    let strips = Arc::new(StripReader::new("s", 48, small_floor()));
    let plain = Arc::new(StripReader::new("p", 48, None));
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Shared(Arc::clone(&strips))),
        Box::new(Shared(Arc::clone(&plain))),
        Box::new(Whole),
    ];
    let cutter = InkCutter::default();
    let page = run(&readers, &cutter, DEFAULT_DPI, DEFAULT_CROP_BUDGET);
    // The batch reader without a policy and the pool's reader read the
    // block's one crop.
    let whole = [crop(LEFT, 80, BLOCK_ROWS), crop(RIGHT, 80, BLOCK_ROWS)];
    assert_eq!(plain.crops(), whole);
    assert_eq!(
        reading(&page, "whole", 0),
        Ok(format!("whole:{}", whole[0]))
    );
    assert_eq!(reading(&page, "p", 1), Ok(format!("p:{}", whole[1])));
    // The strip reader reads strips.
    assert_eq!(strips.crops().len(), 4);
    assert_eq!(
        reading(&page, "s", 0),
        Ok(format!(
            "s:{}\ns:{}",
            crop(LEFT, 80, CUT),
            crop(LEFT, 80 + CUT, CUT)
        ))
    );
    // Whole crops and strips come from one cut call and one pixel call.
    assert_eq!(cutter.cut_calls.load(Ordering::SeqCst), 1);
    assert_eq!(cutter.gray_calls.load(Ordering::SeqCst), 1);
    assert_eq!(cutter.seen.lock().unwrap()[0].len(), 2 + 4);
    // One outcome per block and reader.
    assert_eq!(page.readings.len(), 6);
}

#[test]
fn a_lane_that_fails_gives_one_failure_per_block_not_per_strip() {
    let reader = StripReader::new(lane::PANIC_THE_LANE, 48, small_floor());
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(reader)];
    let page = run(
        &readers,
        &InkCutter::default(),
        DEFAULT_DPI,
        DEFAULT_CROP_BUDGET,
    );
    let outcomes: Vec<&ReadOutcome> = page.readings.iter().collect();
    assert_eq!(outcomes.len(), 2, "{outcomes:?}");
    for outcome in outcomes {
        assert_eq!(outcome.result, Err(ReadError::Panicked));
    }
}

// ---- stitching ----------------------------------------------------------------

fn part(started_ms: u64, elapsed_ms: u64, result: Result<&str, ReadError>) -> ReadOutcome {
    ReadOutcome {
        reader: "s".to_owned(),
        block: Some(3),
        started: Duration::from_millis(started_ms),
        elapsed: Duration::from_millis(elapsed_ms),
        result: result.map(str::to_owned),
    }
}

#[test]
fn strips_are_joined_in_strip_order_whatever_order_they_were_read_in() {
    let outcome = lane::stitch(
        vec![
            (2, part(30, 5, Ok("c"))),
            (0, part(10, 5, Ok("a"))),
            (1, part(20, 5, Ok("b"))),
        ],
        3,
    );
    assert_eq!(outcome.result.as_deref(), Ok("a\nb\nc"));
    assert_eq!((outcome.reader.as_str(), outcome.block), ("s", Some(3)));
    // From the first strip's start to the last one's end.
    assert_eq!(outcome.started, Duration::from_millis(10));
    assert_eq!(outcome.elapsed, Duration::from_millis(25));
}

#[test]
fn a_block_with_a_failed_strip_is_a_failed_block_with_the_first_error() {
    let outcome = lane::stitch(
        vec![
            (0, part(0, 1, Ok("a"))),
            (2, part(0, 1, Err(ReadError::Truncated("c".to_owned())))),
            (1, part(0, 1, Err(ReadError::Engine("b".to_owned())))),
        ],
        3,
    );
    assert_eq!(outcome.result, Err(ReadError::Engine("b".to_owned())));
}

#[test]
fn a_strip_read_as_empty_fails_its_block_with_its_own_error() {
    // Every strip holds a text line: an empty or blank reading is a dropped
    // strip, not a strip with nothing to say.
    for empty in ["", " ", "\n", " \t\n "] {
        let outcome = lane::stitch(
            vec![
                (0, part(0, 1, Ok("a"))),
                (1, part(0, 1, Ok(empty))),
                (2, part(0, 1, Ok("c"))),
            ],
            3,
        );
        assert_eq!(outcome.result, Err(ReadError::EmptyStrip), "{empty:?}");
    }
    // An earlier real failure still comes first.
    let outcome = lane::stitch(
        vec![
            (0, part(0, 1, Err(ReadError::Engine("a".to_owned())))),
            (1, part(0, 1, Ok(""))),
        ],
        2,
    );
    assert_eq!(outcome.result, Err(ReadError::Engine("a".to_owned())));
}

#[test]
fn a_block_missing_a_strip_is_a_failed_block() {
    let outcome = lane::stitch(vec![(0, part(0, 1, Ok("a")))], 2);
    assert!(
        matches!(outcome.result, Err(ReadError::Protocol(_))),
        "{outcome:?}"
    );
}

#[test]
fn joined_strips_are_held_to_the_size_of_a_reading() {
    use crate::reader::sanitise::MAX_READING;
    let half = "x".repeat(MAX_READING / 2);
    let outcome = lane::stitch(
        vec![
            (0, part(0, 1, Ok(half.as_str()))),
            (1, part(0, 1, Ok(half.as_str()))),
        ],
        2,
    );
    assert_eq!(outcome.result, Err(ReadError::TooLarge(MAX_READING as u64)));
}

/// An [`InkCutter`] that records every masked job it is given (rectangle,
/// frame and runs) and the rectangles whose pixels the planner asked for.
#[derive(Default)]
struct MaskSpy {
    inner: InkCutter,
    crops: Mutex<Vec<(PixelRect, PixelRect, Vec<crop::Run>)>>,
    pixels: Mutex<Vec<PixelRect>>,
}

impl Cutter for MaskSpy {
    fn cut(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        self.inner.cut(image, rects)
    }

    fn cut_gray(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<GrayImage, String>> {
        self.pixels.lock().unwrap().extend_from_slice(rects);
        self.inner.cut_gray(image, rects)
    }

    fn cut_masked(
        &self,
        image: &[u8],
        jobs: &[crop::MaskedRect<'_>],
    ) -> Vec<Result<Vec<u8>, String>> {
        let mut seen = self.crops.lock().unwrap();
        seen.extend(jobs.iter().map(|j| (j.rect, j.frame, j.mask.to_vec())));
        let rects: Vec<PixelRect> = jobs.iter().map(|j| j.rect).collect();
        self.inner.cut(image, &rects)
    }
}

/// [`two_columns`] with the right column 7 px lower and one line shorter at
/// the bottom, so that the two blocks' masks differ.
fn uneven_columns() -> vision::Page {
    let mut page = two_columns();
    page.lines
        .retain(|l| !(l.bounds.x > 1000.0 && l.bounds.y > 300.0));
    for line in page.lines.iter_mut().filter(|l| l.bounds.x > 1000.0) {
        line.bounds.y += 7.0;
        for p in &mut line.corners {
            p.y += 7.0;
        }
        for w in &mut line.words {
            w.bounds.y += 7.0;
            for p in &mut w.corners {
                p.y += 7.0;
            }
        }
    }
    page
}

#[test]
fn strips_are_planned_on_the_plain_pixels_and_cut_with_their_blocks_exact_mask_and_frame() {
    // A margin of 40 line heights puts each column's lines inside the other
    // column's crop, so both blocks have a mask. The planner is given the
    // plain pixels of each block (`cut_gray`); every crop of a block, its
    // strips included, is cut with that block's own runs, exactly, painted
    // on the block's whole rectangle.
    let spy = MaskSpy::default();
    let reader = Arc::new(StripReader::new("s", 48, small_floor()));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&reader)))];
    let page = uneven_columns();
    let options = Options {
        crop_margin: 40.0,
        keep_readings: true,
        workers: 2,
        ..Options::default()
    };
    prepare_with(
        &[vec![1_u8]],
        || vec![Ok(page.clone())],
        &readers,
        &options,
        &spy,
    )
    .unwrap();
    // The masks, worked out here from the same page.
    let layout = layout::group_page(&page, &options.layout);
    assert_eq!(layout.blocks.len(), 2);
    let rects = crop::block_rects(&page, &layout, options.crop_margin);
    let masks = crop::block_masks(&page, &layout, &rects);
    let (left, right) = (rects[0].unwrap(), rects[1].unwrap());
    assert_ne!(masks[0], masks[1]);
    // The left block's mask is the right column's lines grown by 8 px (0.2 x
    // 40): its first run is the right column's first line, row 99 (107 - 8)
    // from column 1492.
    assert_eq!(masks[0][0].y, 99);
    assert_eq!(masks[0][0].x0, 1492);
    assert!(masks[0].iter().all(|r| r.x0 >= 1492), "{:?}", masks[0]);
    assert!(masks[1].iter().all(|r| r.x1 <= 1300), "{:?}", masks[1]);
    // The planner looked at the plain pixels of both blocks.
    assert_eq!(*spy.pixels.lock().unwrap(), [left, right]);
    let crops = spy.crops.lock().unwrap();
    for (block, rect) in [left, right].into_iter().enumerate() {
        let strips: Vec<_> = crops
            .iter()
            .filter(|(_, frame, _)| *frame == rect)
            .collect();
        assert!(strips.len() >= 2, "block {block}: {strips:?}");
        for (strip, _, runs) in &strips {
            assert_eq!(*runs, masks[block], "block {block}, strip {strip:?}");
            assert_eq!((strip.x, strip.width), (rect.x, rect.width));
            assert!(strip.y >= rect.y && strip.y + strip.height <= rect.y + rect.height);
        }
        // A lower strip starts inside the block, not at its top.
        assert!(strips.iter().any(|(s, _, _)| s.y > rect.y), "{strips:?}");
    }
    assert!(
        crops
            .iter()
            .all(|(_, frame, _)| *frame == left || *frame == right)
    );
}
