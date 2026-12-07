//! Readers that take whole-document batches (the local model engines): one
//! batch call per chunk of the document, off the worker pool, one batch at a
//! time, with failures costing only their own items. Fake readers and a fake
//! cutter; no model, no Vision.

use super::*;
use crate::reader::{BatchItem, StripPolicy};

/// How many batch calls of any [`Batcher`] sharing it run at once.
#[derive(Default)]
struct Gate {
    running: AtomicUsize,
    peak: AtomicUsize,
}

/// What a [`Batcher`] does with a batch.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Answer every item.
    Answer,
    /// Fail every item.
    Fail,
    /// Panic.
    Panic,
    /// Return one result too few.
    Short,
    /// Answer the first item with more text than a reading may hold.
    Huge,
}

/// A reader that wants the document's items in batches of at most `limit`.
/// It answers a page with `name:first-byte` and a crop with `name:crop-text`.
struct Batcher {
    name: &'static str,
    scope: Scope,
    limit: usize,
    nap: Duration,
    mode: Mode,
    /// The size of each batch call, in call order.
    batches: Mutex<Vec<usize>>,
    /// The dpi of every item of every batch.
    dpis: Mutex<Vec<f64>>,
    /// Per-item `read` calls (there should be none).
    reads: AtomicUsize,
    /// `begin_document` calls.
    documents: AtomicUsize,
    gate: Arc<Gate>,
    /// Run at the start of every batch call.
    before: Option<Box<dyn Fn() + Send + Sync>>,
    /// The strips the reader asks for (`None`: whole blocks).
    strips: Option<StripPolicy>,
}

impl Batcher {
    fn new(name: &'static str, scope: Scope, limit: usize, gate: &Arc<Gate>) -> Self {
        Self {
            name,
            scope,
            limit,
            nap: Duration::ZERO,
            mode: Mode::Answer,
            batches: Mutex::new(Vec::new()),
            dpis: Mutex::new(Vec::new()),
            reads: AtomicUsize::new(0),
            documents: AtomicUsize::new(0),
            gate: Arc::clone(gate),
            before: None,
            strips: None,
        }
    }

    fn answer(&self, image: &[u8]) -> String {
        match self.scope {
            Scope::Page => format!("{}:{}", self.name, image[0]),
            Scope::Block => format!("{}:{}", self.name, String::from_utf8_lossy(image)),
        }
    }
}

impl Reader for Batcher {
    fn name(&self) -> &str {
        self.name
    }
    fn scope(&self) -> Scope {
        self.scope
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(self.limit)
    }
    fn strip_policy(&self) -> Option<StripPolicy> {
        self.strips
    }
    fn begin_document(&self) {
        self.documents.fetch_add(1, Ordering::SeqCst);
    }
    fn read(&self, image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        Ok(self.answer(image))
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        if let Some(before) = &self.before {
            before();
        }
        let now = self.gate.running.fetch_add(1, Ordering::SeqCst) + 1;
        self.gate.peak.fetch_max(now, Ordering::SeqCst);
        self.batches.lock().unwrap().push(items.len());
        self.dpis
            .lock()
            .unwrap()
            .extend(items.iter().map(|i| i.dpi));
        thread::sleep(self.nap);
        self.gate.running.fetch_sub(1, Ordering::SeqCst);
        match self.mode {
            Mode::Answer => items.iter().map(|i| Ok(self.answer(i.image))).collect(),
            Mode::Fail => items
                .iter()
                .map(|_| Err(ReadError::Protocol("the engine server crashed".into())))
                .collect(),
            Mode::Panic => panic!("a bug in a batch reader"),
            Mode::Short => items
                .iter()
                .skip(1)
                .map(|i| Ok(self.answer(i.image)))
                .collect(),
            Mode::Huge => items
                .iter()
                .enumerate()
                .map(|(n, i)| {
                    if n == 0 {
                        Ok("x".repeat(crate::reader::sanitise::MAX_READING + 1))
                    } else {
                        Ok(self.answer(i.image))
                    }
                })
                .collect(),
        }
    }
}

/// `pages` one-byte page images (1, 2, ...), each read by Vision as the
/// two-column page (two blocks).
fn run(pages: usize, readers: &[Box<dyn Reader>], dpi: f64) -> Vec<PreparedPage> {
    let images: Vec<Vec<u8>> = (0..pages)
        .map(|p| vec![u8::try_from(p).unwrap() + 1])
        .collect();
    prepare_with(
        &images,
        || (0..pages).map(|_| Ok(two_columns())).collect(),
        readers,
        &Options {
            dpi,
            keep_readings: true,
            ..Options::default()
        },
        &FakeCutter::default(),
    )
    .unwrap()
}

#[test]
fn an_engine_reader_gets_one_batch_call_per_chunk_of_the_whole_document() {
    let gate = Arc::new(Gate::default());
    let page_engine = Arc::new(Batcher::new("pg", Scope::Page, 2, &gate));
    let block_engine = Arc::new(Batcher::new("bk", Scope::Block, 4, &gate));
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Shared(Arc::clone(&page_engine))),
        Box::new(Shared(Arc::clone(&block_engine))),
    ];
    let pages = run(5, &readers, 200.0);

    // 5 pages in chunks of 2; 5 pages x 2 blocks = 10 crops in chunks of 4.
    assert_eq!(*page_engine.batches.lock().unwrap(), [2, 2, 1]);
    assert_eq!(*block_engine.batches.lock().unwrap(), [4, 4, 2]);
    // Never one call per item.
    assert_eq!(page_engine.reads.load(Ordering::SeqCst), 0);
    assert_eq!(block_engine.reads.load(Ordering::SeqCst), 0);
    // Every item carries the run's resolution.
    for engine in [&page_engine, &block_engine] {
        assert!(
            engine
                .dpis
                .lock()
                .unwrap()
                .iter()
                .all(|d| (*d - 200.0).abs() < f64::EPSILON)
        );
        assert_eq!(engine.documents.load(Ordering::SeqCst), 1);
    }
    // Every answer lands on its own page and block.
    for (p, page) in pages.iter().enumerate() {
        let byte = p + 1;
        let calls: Vec<(&str, Option<usize>)> = page
            .readings
            .iter()
            .map(|o| (o.reader.as_str(), o.block))
            .collect();
        assert_eq!(calls, [("pg", None), ("bk", Some(0)), ("bk", Some(1))]);
        assert_eq!(
            page.readings[0].result.as_deref(),
            Ok(format!("pg:{byte}").as_str())
        );
        for o in &page.readings[1..] {
            let text = o.result.as_deref().unwrap();
            assert!(text.starts_with(&format!("bk:crop:{byte}:")), "{text}");
        }
        let stats: Vec<(&str, usize, usize)> = page
            .summary
            .readers
            .iter()
            .map(|r| (r.reader.as_str(), r.calls, r.failed))
            .collect();
        assert_eq!(stats, [("pg", 1, 0), ("bk", 2, 0)]);
    }
}

/// A reader shared with the test, so the test can look at its counters.
pub(super) struct Shared<R>(pub(super) Arc<R>);

impl<R: Reader> Reader for Shared<R> {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn scope(&self) -> Scope {
        self.0.scope()
    }
    fn batch_limit(&self) -> Option<usize> {
        self.0.batch_limit()
    }
    fn strip_policy(&self) -> Option<StripPolicy> {
        self.0.strip_policy()
    }
    fn begin_document(&self) {
        self.0.begin_document();
    }
    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        self.0.read(image, media_type)
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        self.0.read_batch(items)
    }
}

/// Counts finished calls and lets a thread wait for a number of them.
#[derive(Default)]
struct Finished {
    count: Mutex<usize>,
    changed: std::sync::Condvar,
}

impl Finished {
    fn add(&self) {
        *self.count.lock().unwrap() += 1;
        self.changed.notify_all();
    }

    /// Wait up to `limit` for `n` calls; whether they came.
    fn wait_for(&self, n: usize, limit: Duration) -> bool {
        let count = self.count.lock().unwrap();
        let (count, _) = self
            .changed
            .wait_timeout_while(count, limit, |c| *c < n)
            .unwrap();
        *count >= n
    }
}

/// A hosted (pool) page reader that reports each finished call.
struct Reporting(Arc<Finished>);

impl Reader for Reporting {
    fn name(&self) -> &'static str {
        "hosted"
    }
    fn read(&self, image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        self.0.add();
        Ok(format!("hosted:{}", image[0]))
    }
}

#[test]
fn hosted_readers_keep_their_pool_and_run_while_an_engine_batch_runs() {
    // The engine's batch does not return until every hosted call has
    // finished: if the batch held a worker, or the pool waited for the
    // lane, the hosted calls could not finish during it and the wait would
    // run out.
    let finished = Arc::new(Finished::default());
    let met = Arc::new(AtomicBool::new(false));
    let gate = Arc::new(Gate::default());
    let mut engine = Batcher::new("pg", Scope::Page, 8, &gate);
    let (waits, seen) = (Arc::clone(&finished), Arc::clone(&met));
    engine.before = Some(Box::new(move || {
        seen.store(waits.wait_for(3, Duration::from_secs(10)), Ordering::SeqCst);
    }));
    let engine = Arc::new(engine);
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Shared(Arc::clone(&engine))),
        Box::new(Reporting(Arc::clone(&finished))),
    ];
    let images: Vec<Vec<u8>> = vec![vec![1], vec![2], vec![3]];
    let pages = prepare_with(
        &images,
        || (0..3).map(|_| Ok(two_columns())).collect(),
        &readers,
        &Options {
            workers: 1,
            keep_readings: true,
            ..Options::default()
        },
        &FakeCutter::default(),
    )
    .unwrap();
    assert!(
        met.load(Ordering::SeqCst),
        "the hosted calls did not finish while the engine batch ran"
    );
    assert_eq!(*engine.batches.lock().unwrap(), [3]);
    for page in &pages {
        let hosted = page.readings.iter().find(|o| o.reader == "hosted").unwrap();
        assert!(hosted.result.is_ok());
    }
}

/// A cutter whose crops are `size` bytes each; it counts the crops it cut,
/// and on its third page waits (up to 2 s) for `release` before cutting.
struct SizedCutter {
    size: usize,
    cut: Arc<AtomicUsize>,
    pages: AtomicUsize,
    release: Option<Arc<Finished>>,
    waited_out: AtomicBool,
}

impl SizedCutter {
    fn new(size: usize, release: Option<Arc<Finished>>) -> Self {
        Self {
            size,
            cut: Arc::new(AtomicUsize::new(0)),
            pages: AtomicUsize::new(0),
            release,
            waited_out: AtomicBool::new(false),
        }
    }
}

impl Cutter for SizedCutter {
    fn cut(&self, _image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        let page = self.pages.fetch_add(1, Ordering::SeqCst);
        if page == 2
            && let Some(release) = &self.release
            && !release.wait_for(1, Duration::from_secs(2))
        {
            self.waited_out.store(true, Ordering::SeqCst);
        }
        self.cut.fetch_add(rects.len(), Ordering::SeqCst);
        rects.iter().map(|_| Ok(vec![b'c'; self.size])).collect()
    }
}

/// `pages` pages of two columns (two blocks each) through `readers`.
fn run_cut(
    pages: usize,
    readers: &[Box<dyn Reader>],
    cutter: &SizedCutter,
    budget: usize,
    stop: Option<&AtomicBool>,
) -> Vec<PreparedPage> {
    let images: Vec<Vec<u8>> = (0..pages)
        .map(|p| vec![u8::try_from(p % 250).unwrap() + 1])
        .collect();
    prepare_stoppable(
        &images,
        || (0..pages).map(|_| Ok(two_columns())).collect(),
        readers,
        &Options {
            keep_readings: true,
            crop_budget: budget,
            ..Options::default()
        },
        cutter,
        stop,
    )
    .unwrap()
}

#[test]
fn block_batches_are_sent_as_their_crops_are_cut() {
    // The cutter will not cut page 3 until the engine has had its first
    // batch: that only happens if a full batch goes out while pages are
    // still being cut.
    let started = Arc::new(Finished::default());
    let gate = Arc::new(Gate::default());
    let mut engine = Batcher::new("bk", Scope::Block, 4, &gate);
    let signal = Arc::clone(&started);
    engine.before = Some(Box::new(move || signal.add()));
    let engine = Arc::new(engine);
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&engine)))];
    let cutter = SizedCutter::new(16, Some(started));
    let pages = run_cut(20, &readers, &cutter, DEFAULT_CROP_BUDGET, None);
    assert!(
        !cutter.waited_out.load(Ordering::SeqCst),
        "no batch went out before the last page was cut"
    );
    assert_eq!(*engine.batches.lock().unwrap(), [4; 10]);
    assert_eq!(pages.len(), 20);
}

#[test]
fn the_crops_waiting_for_a_reader_stay_within_the_budget() {
    // Crops of 64 KiB and a budget of four of them. While the engine sits in
    // its first batch, the producer may hold at most the budget's four
    // crops, plus the rest of the one page it has cut (two crops a page).
    let size = 64 << 10;
    let gate = Arc::new(Gate::default());
    let cutter = SizedCutter::new(size, None);
    let cut = Arc::clone(&cutter.cut);
    let at_first = Arc::new(AtomicUsize::new(usize::MAX));
    let mut engine = Batcher::new("bk", Scope::Block, 2, &gate);
    let (seen, calls) = (Arc::clone(&at_first), AtomicUsize::new(0));
    engine.before = Some(Box::new(move || {
        if calls.fetch_add(1, Ordering::SeqCst) == 0 {
            thread::sleep(Duration::from_millis(300));
            seen.store(cut.load(Ordering::SeqCst), Ordering::SeqCst);
        }
    }));
    let engine = Arc::new(engine);
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&engine)))];
    let pages = run_cut(20, &readers, &cutter, 4 * size, None);
    let held = at_first.load(Ordering::SeqCst);
    assert!(held <= 6, "{held} crops cut while the first batch ran");
    assert_eq!(engine.batches.lock().unwrap().iter().sum::<usize>(), 40);
    assert_eq!(pages.len(), 20);
}

#[test]
fn a_batch_larger_than_the_budget_is_sent_early_instead_of_waiting_forever() {
    // A batch of 8 crops cannot fill under a budget of 3: the producer
    // sends what it has before it waits for room.
    let size = 1 << 10;
    let (done, result) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let gate = Arc::new(Gate::default());
        let engine = Arc::new(Batcher::new("bk", Scope::Block, 8, &gate));
        let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&engine)))];
        let cutter = SizedCutter::new(size, None);
        let pages = run_cut(6, &readers, &cutter, 3 * size, None);
        let batches = engine.batches.lock().unwrap().clone();
        let _ = done.send((pages.len(), batches));
    });
    let (pages, batches) = result
        .recv_timeout(Duration::from_secs(20))
        .expect("the run waited for room forever");
    assert_eq!(pages, 6);
    assert_eq!(batches.iter().sum::<usize>(), 12);
    assert!(batches.iter().all(|&n| n <= 3), "{batches:?}");
}

#[test]
fn after_a_stop_no_new_engine_batch_starts_and_its_items_fail() {
    let stop = Arc::new(AtomicBool::new(false));
    let gate = Arc::new(Gate::default());
    let mut engine = Batcher::new("bk", Scope::Block, 2, &gate);
    let raise = Arc::clone(&stop);
    // The stop arrives during the first batch.
    engine.before = Some(Box::new(move || raise.store(true, Ordering::SeqCst)));
    let engine = Arc::new(engine);
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Shared(Arc::clone(&engine))),
        Box::new(Fixed("hosted", Some("nothing useful"))),
    ];
    let cutter = SizedCutter::new(16, None);
    let pages = run_cut(4, &readers, &cutter, DEFAULT_CROP_BUDGET, Some(&stop));
    // One batch was read; the other three were failed, not drained.
    assert_eq!(*engine.batches.lock().unwrap(), [2]);
    let results: Vec<&Result<String, ReadError>> = pages
        .iter()
        .flat_map(|p| &p.readings)
        .filter(|o| o.reader == "bk")
        .map(|o| &o.result)
        .collect();
    assert_eq!(results.len(), 8);
    assert!(results[..2].iter().all(|r| r.is_ok()), "{results:?}");
    assert!(
        results[2..].iter().all(|r| **r == Err(ReadError::Stopped)),
        "{results:?}"
    );
}

/// The readers of the lane-failure tests: a block engine and a hosted page
/// reader; the page keeps Vision's text and the hosted reading.
fn lane_failure_run(engine_name: &'static str, fail_spawn: Option<usize>) -> Vec<PreparedPage> {
    let gate = Arc::new(Gate::default());
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Batcher::new(engine_name, Scope::Block, 3, &gate)),
        Box::new(Fixed("hosted", Some("nothing useful"))),
    ];
    pool::FAIL_SPAWN_AT.with(|f| f.set(fail_spawn));
    let images: Vec<Vec<u8>> = vec![vec![1], vec![2]];
    let result = prepare_with(
        &images,
        || (0..2).map(|_| Ok(two_columns())).collect(),
        &readers,
        &Options {
            workers: 2,
            keep_readings: true,
            ..Options::default()
        },
        &FakeCutter::default(),
    );
    pool::FAIL_SPAWN_AT.with(|f| f.set(None));
    let pages = result.expect("a lane failure fails only the lane's items");
    for page in &pages {
        assert_eq!(page.summary.words, ROWS * 6);
        assert_eq!(page.lines.len(), ROWS * 2);
        let hosted = page.readings.iter().find(|o| o.reader == "hosted").unwrap();
        assert!(hosted.result.is_ok());
        assert_eq!(
            page.readings
                .iter()
                .filter(|o| o.reader == engine_name)
                .count(),
            2
        );
    }
    pages
}

#[test]
fn a_batch_lane_that_cannot_start_fails_only_its_own_items() {
    // Two pool workers (0 and 1); the lane is thread 2.
    let pages = lane_failure_run("bk", Some(2));
    for o in pages.iter().flat_map(|p| &p.readings) {
        if o.reader == "bk" {
            assert!(matches!(o.result, Err(ReadError::Spawn(_))), "{o:?}");
        }
    }
}

#[test]
fn a_batch_lane_that_panics_fails_only_its_own_items() {
    let pages = lane_failure_run(lane::PANIC_THE_LANE, None);
    for o in pages.iter().flat_map(|p| &p.readings) {
        if o.reader == lane::PANIC_THE_LANE {
            assert_eq!(o.result, Err(ReadError::Panicked), "{o:?}");
        }
    }
}

#[test]
fn engine_batches_run_one_at_a_time() {
    let gate = Arc::new(Gate::default());
    let mut a = Batcher::new("pg", Scope::Page, 1, &gate);
    a.nap = Duration::from_millis(40);
    let mut b = Batcher::new("bk", Scope::Block, 1, &gate);
    b.nap = Duration::from_millis(40);
    let (a, b) = (Arc::new(a), Arc::new(b));
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Shared(Arc::clone(&a))),
        Box::new(Shared(Arc::clone(&b))),
    ];
    let _ = run(3, &readers, DEFAULT_DPI);
    assert_eq!(a.batches.lock().unwrap().len(), 3);
    assert_eq!(b.batches.lock().unwrap().len(), 6);
    assert_eq!(
        gate.peak.load(Ordering::SeqCst),
        1,
        "two engines on the GPU at once"
    );
}

#[test]
fn a_failed_panicking_or_short_batch_costs_only_its_own_items() {
    for mode in [Mode::Fail, Mode::Panic, Mode::Short, Mode::Huge] {
        let gate = Arc::new(Gate::default());
        let mut broken = Batcher::new("bk", Scope::Block, 3, &gate);
        broken.mode = mode;
        let readers: Vec<Box<dyn Reader>> = vec![
            Box::new(broken),
            Box::new(Fixed("hosted", Some("nothing useful"))),
        ];
        let pages = run(2, &readers, DEFAULT_DPI);
        assert_eq!(pages.len(), 2);
        let failed: usize = pages
            .iter()
            .flat_map(|p| &p.readings)
            .filter(|o| o.reader == "bk" && o.result.is_err())
            .count();
        let expected = match mode {
            // Every item of every batch.
            Mode::Fail | Mode::Panic => 4,
            // Short: one missing result per batch, and the batches are
            // [3, 1]. Huge: the first item of each batch.
            Mode::Short | Mode::Huge => 2,
            Mode::Answer => unreachable!(),
        };
        assert_eq!(failed, expected, "mode {}", mode as u8);
        for page in &pages {
            // Vision's text is still there, block by block.
            assert_eq!(page.summary.words, ROWS * 6);
            assert_eq!(page.lines.len(), ROWS * 2);
            assert_eq!(page.readings.iter().filter(|o| o.reader == "bk").count(), 2);
        }
        if mode == Mode::Panic {
            assert!(
                pages
                    .iter()
                    .flat_map(|p| &p.readings)
                    .filter(|o| o.reader == "bk")
                    .all(|o| o.result == Err(ReadError::Panicked))
            );
        }
        if mode == Mode::Huge {
            assert!(
                pages
                    .iter()
                    .flat_map(|p| &p.readings)
                    .any(|o| matches!(o.result, Err(ReadError::TooLarge(_))))
            );
        }
    }
}

#[test]
fn a_failed_crop_is_a_failed_item_and_is_never_sent_to_the_engine() {
    let gate = Arc::new(Gate::default());
    let engine = Arc::new(Batcher::new("bk", Scope::Block, 48, &gate));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&engine)))];
    let images = vec![vec![1u8], vec![2u8]];
    let cutter = FakeCutter {
        fail: Some(1),
        ..FakeCutter::default()
    };
    let pages = prepare_with(
        &images,
        || vec![Ok(two_columns()), Ok(two_columns())],
        &readers,
        &Options {
            keep_readings: true,
            ..Options::default()
        },
        &cutter,
    )
    .unwrap();
    // Two pages, block 1 of each cannot be cut: one batch of the two crops
    // that were cut.
    assert_eq!(*engine.batches.lock().unwrap(), [2]);
    for page in &pages {
        let results: Vec<(Option<usize>, bool)> = page
            .readings
            .iter()
            .map(|o| (o.block, matches!(o.result, Err(ReadError::Image(_)))))
            .collect();
        assert_eq!(results, [(Some(0), false), (Some(1), true)]);
    }
}

#[test]
fn a_run_without_engine_readers_starts_no_batch() {
    let gate = Arc::new(Gate::default());
    let idle = Arc::new(Batcher::new("bk", Scope::Block, 4, &gate));
    // Vision fails: no crop is cut, so the block engine has nothing to read
    // and is never called; it still hears that a document began.
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&idle)))];
    let result = prepare_with(
        &[vec![1u8]],
        || vec![Err(VisionError::UndecodableImage)],
        &readers,
        &Options::default(),
        &FakeCutter::default(),
    );
    assert!(result.is_err());
    assert!(idle.batches.lock().unwrap().is_empty());
    assert_eq!(idle.documents.load(Ordering::SeqCst), 1);
}

#[test]
fn the_default_batch_call_reads_item_by_item_in_order() {
    let counters = Counters::default();
    let echo = Echo::new("e", &counters);
    let images: Vec<Vec<u8>> = vec![vec![7], vec![250], vec![9]];
    let items: Vec<BatchItem<'_>> = images
        .iter()
        .map(|i| BatchItem {
            image: i,
            media_type: "image/jpeg",
            dpi: 300.0,
        })
        .collect();
    assert_eq!(echo.batch_limit(), None);
    let results = echo.read_batch(&items);
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].as_deref(), Ok("e:7"));
    assert!(matches!(results[1], Err(ReadError::Protocol(_))));
    assert_eq!(results[2].as_deref(), Ok("e:9"));
}
