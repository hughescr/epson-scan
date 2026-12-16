//! Readers that take whole-document batches (the local model engines): one
//! batch call per chunk of the document, off the worker pool, one batch at a
//! time, with failures costing only their own items. Fake readers and a fake
//! cutter; no model, no Vision.

use std::collections::BTreeMap;
use std::time::Instant;

use super::*;
use crate::reader::{BatchItem, PagePolicy, StripPolicy};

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
    /// The page reshaping the reader asks for (`None`: pages as they are).
    pub(super) page_policy: Option<PagePolicy>,
    /// The most items of a joined call (`None`: its batch limit).
    request: Option<usize>,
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
            page_policy: None,
            request: None,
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
    fn request_limit(&self) -> Option<usize> {
        Some(self.request.unwrap_or(self.limit))
    }
    fn strip_policy(&self) -> Option<StripPolicy> {
        self.strips
    }
    fn page_policy(&self) -> Option<PagePolicy> {
        self.page_policy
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

/// `n` page items of `reader` as one queued batch; each item's page is its
/// `tag`, so the joined batch shows whose items it holds, in order.
fn queued(reader: usize, tag: usize, n: usize) -> lane::Batch<'static> {
    lane::Batch {
        reader,
        items: (0..n)
            .map(|_| lane::Item {
                page: tag,
                block: None,
                image: Payload::Page(&[]),
                part: None,
                hint: None,
            })
            .collect(),
    }
}

#[test]
fn the_lane_joins_a_readers_queued_batches_in_order_up_to_its_request_limit() {
    // Reader 0 joins up to 6 items; reader 1 never joins.
    let joins = [Some(6), None];
    let mut queue: std::collections::VecDeque<lane::Batch<'_>> = [
        queued(0, 1, 2),
        queued(1, 2, 3),
        queued(0, 3, 2),
        queued(1, 4, 3),
        queued(0, 5, 2),
        queued(0, 6, 2),
        queued(0, 7, 1),
    ]
    .into();
    let mut calls = Vec::new();
    while let Some(batch) = lane::take_joined(&mut queue, &joins) {
        let tags: Vec<usize> = batch.items.iter().map(|i| i.page).collect();
        calls.push((batch.reader, tags));
    }
    assert_eq!(
        calls,
        [
            // The first batch and the next two of its reader: 6 items.
            (0, vec![1, 1, 3, 3, 5, 5]),
            // Other readers keep their order and are never joined.
            (1, vec![2, 2, 2]),
            (1, vec![4, 4, 4]),
            (0, vec![6, 6, 7]),
        ]
    );
    // The reader's join limit comes from its two limits.
    let gate = Arc::new(Gate::default());
    let mut joining = Batcher::new("bk", Scope::Block, 2, &gate);
    joining.request = Some(6);
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(joining),
        Box::new(Batcher::new("pg", Scope::Page, 2, &gate)),
        Box::new(Fixed("hosted", None)),
    ];
    assert_eq!(lane::join_limits(&readers), [Some(6), None, None]);
}

/// An engine as the lane sees it, with a fake server: a call goes as
/// requests of at most `request` items or the server's own `server` limit;
/// the first request in a document that holds a `CRASH` item kills the
/// server, which fails every item of that request (a transport failure);
/// the next request restarts it, at most once per document.
struct FakeEngine {
    name: &'static str,
    batch: usize,
    request: usize,
    server: usize,
    state: Mutex<FakeServer>,
}

#[derive(Default)]
struct FakeServer {
    /// Servers that failed in this document.
    failures: usize,
    /// Whether the crash already happened (it happens once per test).
    crashed: bool,
    /// Every request the servers got: its items' texts.
    requests: Vec<Vec<String>>,
}

impl FakeEngine {
    fn new(name: &'static str, batch: usize, request: usize, server: usize) -> Self {
        Self {
            name,
            batch,
            request,
            server,
            state: Mutex::new(FakeServer::default()),
        }
    }

    fn requests(&self) -> Vec<usize> {
        let state = self.state.lock().unwrap();
        state.requests.iter().map(Vec::len).collect()
    }
}

impl Reader for FakeEngine {
    fn name(&self) -> &str {
        self.name
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(self.batch)
    }
    fn request_limit(&self) -> Option<usize> {
        Some(self.request)
    }
    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        Err(ReadError::Protocol("read item by item".to_owned()))
    }
    fn begin_document(&self) {
        self.state.lock().unwrap().failures = 0;
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        let mut state = self.state.lock().unwrap();
        let mut out = Vec::with_capacity(items.len());
        for chunk in items.chunks(self.request.max(self.batch).min(self.server)) {
            let texts: Vec<String> = chunk
                .iter()
                .map(|i| String::from_utf8_lossy(i.image).into_owned())
                .collect();
            if state.failures > 1 {
                out.extend(chunk.iter().map(|_| {
                    Err(ReadError::Spawn(
                        "the server failed twice in this document".to_owned(),
                    ))
                }));
                continue;
            }
            state.requests.push(texts.clone());
            if !state.crashed && texts.iter().any(|t| t == "CRASH") {
                state.crashed = true;
                state.failures += 1;
                out.extend(
                    chunk
                        .iter()
                        .map(|_| Err(ReadError::Protocol("the server stopped".to_owned()))),
                );
                continue;
            }
            out.extend(texts.into_iter().map(Ok));
        }
        out
    }
}

/// Each item's reading, by page.
type ReadByPage = BTreeMap<usize, Result<String, ReadError>>;

/// Reader 0 (the engine) and reader 1 (another batch reader) with their
/// batches queued interleaved before the lane starts: the engine's batches
/// of 4 items (pages 0-3, 4-7 with `CRASH` at page 5, 8-11) between the
/// other reader's two batches of 2 (pages 100-101, 102-103). Returns the
/// lane's calls (reader, items) in order and each item's reading by page.
fn interleaved_lane(readers: &[Box<dyn Reader>]) -> (Vec<(usize, usize)>, ReadByPage) {
    static IMAGES: [&[u8]; 12] = [
        b"a0", b"a1", b"a2", b"a3", b"a4", b"CRASH", b"a6", b"a7", b"a8", b"a9", b"a10", b"a11",
    ];
    static OTHER: [&[u8]; 4] = [b"b0", b"b1", b"b2", b"b3"];
    let batch = |reader: usize, pages: std::ops::Range<usize>| lane::Batch {
        reader,
        items: pages
            .map(|page| lane::Item {
                page,
                block: None,
                image: Payload::Page(if reader == 0 {
                    IMAGES[page]
                } else {
                    OTHER[page - 100]
                }),
                part: None,
                hint: None,
            })
            .collect(),
    };
    let (to_lane, batches) = std::sync::mpsc::channel();
    for queued in [
        batch(0, 0..4),
        batch(1, 100..102),
        batch(0, 4..8),
        batch(1, 102..104),
        batch(0, 8..12),
    ] {
        to_lane.send(queued).unwrap();
    }
    drop(to_lane);
    for reader in readers {
        reader.begin_document();
    }
    let (done, calls) = lane::run(&batches, readers, 300.0, Instant::now(), None);
    let read = done
        .into_iter()
        .map(|d| (d.page, d.outcome.result))
        .collect();
    (calls.iter().map(|c| (c.reader, c.items)).collect(), read)
}

/// The pages whose items failed.
fn failed_pages(read: &ReadByPage) -> Vec<usize> {
    read.iter()
        .filter(|(_, r)| r.is_err())
        .map(|(&page, _)| page)
        .collect()
}

#[test]
fn joined_engine_requests_lose_every_item_of_a_failed_request_and_the_default_loses_one_batch() {
    let other = || {
        Box::new(Batcher::new(
            "pg",
            Scope::Page,
            2,
            &Arc::new(Gate::default()),
        ))
    };
    // The default: the engine's request limit is its batch, so the lane
    // makes one call per batch, first in, first out across the readers, and
    // the crash costs only the batch that held it; the restarted server
    // reads the rest.
    let engine = Arc::new(FakeEngine::new("engine:paddle", 4, 4, 256));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(SharedEngine(Arc::clone(&engine))), other()];
    let (calls, read) = interleaved_lane(&readers);
    assert_eq!(calls, [(0, 4), (1, 2), (0, 4), (1, 2), (0, 4)]);
    assert_eq!(failed_pages(&read), [4, 5, 6, 7]);
    assert_eq!(read[&0].as_deref(), Ok("a0"));
    assert_eq!(read[&11].as_deref(), Ok("a11"));
    assert_eq!(read[&100].as_deref(), Ok("pg:98"));
    assert_eq!(engine.requests(), [4, 4, 4]);

    // Joining opted in (requests of up to 12): the engine's three batches
    // go as one call that runs before the other reader's batches queued
    // between them, and the crash fails all 12 of its items.
    let engine = Arc::new(FakeEngine::new("engine:paddle", 4, 12, 256));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(SharedEngine(Arc::clone(&engine))), other()];
    let (calls, read) = interleaved_lane(&readers);
    assert_eq!(calls, [(0, 12), (1, 2), (1, 2)]);
    assert_eq!(failed_pages(&read), (0..12).collect::<Vec<_>>());
    assert_eq!(engine.requests(), [12]);
    // The restart serves the next document whole.
    let (calls, read) = interleaved_lane(&readers);
    assert_eq!(calls, [(0, 12), (1, 2), (1, 2)]);
    assert!(failed_pages(&read).is_empty(), "{read:?}");
    assert_eq!(engine.requests(), [12, 12]);

    // A server that takes at most 8 items: the joined call goes as requests
    // of 8 and 4; the crash fails the first 8 items, the restarted server
    // reads the last 4.
    let engine = Arc::new(FakeEngine::new("engine:paddle", 4, 12, 8));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(SharedEngine(Arc::clone(&engine))), other()];
    let (calls, read) = interleaved_lane(&readers);
    assert_eq!(calls, [(0, 12), (1, 2), (1, 2)]);
    assert_eq!(failed_pages(&read), (0..8).collect::<Vec<_>>());
    assert_eq!(read[&8].as_deref(), Ok("a8"));
    assert_eq!(engine.requests(), [8, 4]);
    let (_, read) = interleaved_lane(&readers);
    assert!(failed_pages(&read).is_empty(), "{read:?}");
}

/// Shares a test's [`FakeEngine`] with the lane.
struct SharedEngine(Arc<FakeEngine>);

impl Reader for SharedEngine {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn batch_limit(&self) -> Option<usize> {
        self.0.batch_limit()
    }
    fn request_limit(&self) -> Option<usize> {
        self.0.request_limit()
    }
    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        self.0.read(image, media_type)
    }
    fn begin_document(&self) {
        self.0.begin_document();
    }
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        self.0.read_batch(items)
    }
}

#[test]
fn queued_engine_batches_join_into_one_call_and_every_answer_lands_in_place() {
    let gate = Arc::new(Gate::default());
    let cutter = Arc::new(FakeCutter::default());
    let mut page_engine = Batcher::new("pg", Scope::Page, 8, &gate);
    let cut = Arc::clone(&cutter);
    // The page batch holds the lane until every page's crops are cut and
    // queued behind it.
    page_engine.before = Some(Box::new(move || {
        let t = Instant::now();
        while cut.calls.load(Ordering::SeqCst) < 5 && t.elapsed() < Duration::from_secs(20) {
            thread::sleep(Duration::from_millis(10));
        }
        thread::sleep(Duration::from_millis(300));
    }));
    let page_engine = Arc::new(page_engine);
    let mut block_engine = Batcher::new("bk", Scope::Block, 2, &gate);
    block_engine.request = Some(6);
    let block_engine = Arc::new(block_engine);
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Shared(Arc::clone(&page_engine))),
        Box::new(Shared(Arc::clone(&block_engine))),
    ];
    let images: Vec<Vec<u8>> = (1..=5).map(|p| vec![p]).collect();
    let pages = prepare_with(
        &images,
        || (0..5).map(|_| Ok(two_columns())).collect(),
        &readers,
        &Options {
            keep_readings: true,
            ..Options::default()
        },
        &*cutter,
    )
    .unwrap();
    assert_eq!(*page_engine.batches.lock().unwrap(), [5]);
    // 10 crops handed over two at a time, read as 6 and 4.
    assert_eq!(*block_engine.batches.lock().unwrap(), [6, 4]);
    for (p, page) in pages.iter().enumerate() {
        let blocks: Vec<(Option<usize>, &str)> = page
            .readings
            .iter()
            .filter(|o| o.reader == "bk")
            .map(|o| (o.block, o.result.as_deref().unwrap()))
            .collect();
        assert_eq!(blocks.len(), 2);
        for (block, text) in blocks {
            assert!(block.is_some());
            assert!(text.starts_with(&format!("bk:crop:{}:", p + 1)), "{text}");
        }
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
    fn request_limit(&self) -> Option<usize> {
        self.0.request_limit()
    }
    fn strip_policy(&self) -> Option<StripPolicy> {
        self.0.strip_policy()
    }
    fn page_policy(&self) -> Option<PagePolicy> {
        self.0.page_policy()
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
            hint: None,
        })
        .collect();
    assert_eq!(echo.batch_limit(), None);
    let results = echo.read_batch(&items);
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].as_deref(), Ok("e:7"));
    assert!(matches!(results[1], Err(ReadError::Protocol(_))));
    assert_eq!(results[2].as_deref(), Ok("e:9"));
}

// ---- reshaped pages ------------------------------------------------------------

/// A cutter that reshapes a page into the one byte `first byte + 100` (so a
/// reader answers `name:101` for page 1), after showing `decide` a white
/// 3000 x 3000 page. It notes whether it was called before Vision answered,
/// and what shapes were decided.
struct ReshapeCutter {
    vision_done: Arc<AtomicBool>,
    too_early: AtomicBool,
    calls: AtomicUsize,
    fail: bool,
    shapes: Mutex<Vec<crate::imageio::PageShape>>,
    /// What the header of every page says (`None`: the cutter does not say).
    header: Option<crate::imageio::ImageHeader>,
    /// How long a reshape takes.
    nap: Duration,
    /// How many reshapes run at once, and the most that did.
    running: AtomicUsize,
    peak: AtomicUsize,
    /// When the first block was cut, and when the last reshape ended.
    first_cut: Mutex<Option<Instant>>,
    last_reshape: Mutex<Option<Instant>>,
    /// Set when the first reshape starts (a stop flag to raise, if any).
    stop_on_first: Option<Arc<AtomicBool>>,
}

impl ReshapeCutter {
    fn new(vision_done: &Arc<AtomicBool>) -> Self {
        Self {
            vision_done: Arc::clone(vision_done),
            too_early: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
            fail: false,
            shapes: Mutex::new(Vec::new()),
            header: None,
            nap: Duration::ZERO,
            running: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            first_cut: Mutex::new(None),
            last_reshape: Mutex::new(None),
            stop_on_first: None,
        }
    }
}

impl Cutter for ReshapeCutter {
    fn cut(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        self.first_cut
            .lock()
            .unwrap()
            .get_or_insert_with(Instant::now);
        FakeCutter::default().cut(image, rects)
    }

    fn page_header(&self, _image: &[u8]) -> Result<Option<crate::imageio::ImageHeader>, String> {
        Ok(self.header)
    }

    fn reshape_page(
        &self,
        image: &[u8],
        decide: &mut dyn FnMut(&crate::imageio::RgbaImage) -> Option<crate::imageio::PageShape>,
    ) -> Result<Option<Vec<u8>>, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        if let Some(stop) = &self.stop_on_first {
            stop.store(true, Ordering::SeqCst);
        }
        thread::sleep(self.nap);
        self.running.fetch_sub(1, Ordering::SeqCst);
        *self.last_reshape.lock().unwrap() = Some(Instant::now());
        if !self.vision_done.load(Ordering::SeqCst) {
            self.too_early.store(true, Ordering::SeqCst);
        }
        if self.fail {
            return Err("no pixels".to_owned());
        }
        let white = crate::imageio::RgbaImage::new(3000, 3000, vec![255; 36_000_000]).unwrap();
        Ok(decide(&white).map(|shape| {
            self.shapes.lock().unwrap().push(shape);
            vec![image[0] + 100]
        }))
    }
}

fn compacting() -> PagePolicy {
    PagePolicy {
        compact: true,
        glyph_px: 0,
        max_pixels: 4_194_304,
    }
}

/// `pages` pages run through `readers` with `cutter`; `vision_done` is set
/// when Vision answers.
fn run_reshaped(
    pages: u8,
    readers: &[Box<dyn Reader>],
    cutter: &ReshapeCutter,
    vision_done: &Arc<AtomicBool>,
) -> Vec<PreparedPage> {
    let images: Vec<Vec<u8>> = (1..=pages).map(|p| vec![p]).collect();
    prepare_with(
        &images,
        || {
            vision_done.store(true, Ordering::SeqCst);
            (0..pages).map(|_| Ok(two_columns())).collect()
        },
        readers,
        &Options {
            keep_readings: true,
            ..Options::default()
        },
        cutter,
    )
    .unwrap()
}

#[test]
fn a_page_reader_with_a_policy_is_sent_reshaped_pages_once_vision_has_answered() {
    let gate = Arc::new(Gate::default());
    let mut engine = Batcher::new("pg", Scope::Page, 2, &gate);
    engine.page_policy = Some(compacting());
    let engine = Arc::new(engine);
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&engine)))];
    let vision_done = Arc::new(AtomicBool::new(false));
    let cutter = ReshapeCutter::new(&vision_done);
    let pages = run_reshaped(3, &readers, &cutter, &vision_done);

    // The reader's batches are its own size, whole document, and it never
    // reads one item at a time.
    assert_eq!(*engine.batches.lock().unwrap(), [2, 1]);
    assert_eq!(engine.reads.load(Ordering::SeqCst), 0);
    // Each page was reshaped, after Vision, once; the reader read the
    // reshaped image.
    assert_eq!(cutter.calls.load(Ordering::SeqCst), 3);
    assert!(!cutter.too_early.load(Ordering::SeqCst));
    for (p, page) in pages.iter().enumerate() {
        assert_eq!(
            page.readings[0].result.as_deref(),
            Ok(format!("pg:{}", p + 101).as_str())
        );
        assert_eq!(page.summary.page_inputs.len(), 1);
        assert_eq!(page.summary.page_inputs[0].reader, "pg");
        let text = page.summary.to_string();
        assert!(text.contains("\n  page input (pg): kept "), "{text}");
        assert!(text.contains("smallest print 40.0 px"), "{text}");
    }
    // The shape is the plan of the module: an exact grid in the budget.
    for shape in cutter.shapes.lock().unwrap().iter() {
        assert_eq!((shape.width % 32, shape.height % 32), (0, 0));
        assert!(!shape.rows.is_empty() && !shape.cols.is_empty());
    }
}

#[test]
fn a_page_the_cutter_cannot_reshape_is_read_as_scanned_and_says_so() {
    let gate = Arc::new(Gate::default());
    let mut engine = Batcher::new("pg", Scope::Page, 8, &gate);
    engine.page_policy = Some(compacting());
    let engine = Arc::new(engine);
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&engine)))];
    let vision_done = Arc::new(AtomicBool::new(false));
    let mut cutter = ReshapeCutter::new(&vision_done);
    cutter.fail = true;
    let pages = run_reshaped(2, &readers, &cutter, &vision_done);

    assert_eq!(*engine.batches.lock().unwrap(), [2]);
    for (p, page) in pages.iter().enumerate() {
        // The page as it is, not reshaped: its own first byte.
        assert_eq!(
            page.readings[0].result.as_deref(),
            Ok(format!("pg:{}", p + 1).as_str())
        );
        assert_eq!(
            page.summary.page_inputs[0].detail,
            "left as scanned: the page could not be reshaped"
        );
    }
}

#[test]
fn a_page_the_policy_leaves_alone_is_read_as_scanned_and_says_why() {
    // The page is not the size Vision read: nothing is reshaped.
    let gate = Arc::new(Gate::default());
    let mut engine = Batcher::new("pg", Scope::Page, 8, &gate);
    engine.page_policy = Some(compacting());
    let engine = Arc::new(engine);
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&engine)))];
    let vision_done = Arc::new(AtomicBool::new(false));
    let cutter = ReshapeCutter::new(&vision_done);
    let images: Vec<Vec<u8>> = vec![vec![1]];
    let pages = prepare_with(
        &images,
        || {
            vision_done.store(true, Ordering::SeqCst);
            let mut small = two_columns();
            small.width = 2999;
            vec![Ok(small)]
        },
        &readers,
        &Options {
            keep_readings: true,
            ..Options::default()
        },
        &cutter,
    )
    .unwrap();
    assert_eq!(pages[0].readings[0].result.as_deref(), Ok("pg:1"));
    assert_eq!(
        pages[0].summary.page_inputs[0].detail,
        "left as scanned: the page is not the size Vision read"
    );
    assert!(cutter.shapes.lock().unwrap().is_empty());
}

/// Whether a batch of `engine` started within `wait` of the start of
/// Vision's work (run on a page reader's items; its `before` hook reports
/// to `started`).
fn batch_started_during_vision(policy: Option<PagePolicy>, wait: Duration) -> bool {
    let gate = Arc::new(Gate::default());
    let started = Arc::new(Finished::default());
    let mut engine = Batcher::new("pg", Scope::Page, 8, &gate);
    engine.page_policy = policy;
    let reported = Arc::clone(&started);
    engine.before = Some(Box::new(move || reported.add()));
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::new(engine)))];
    let met = Arc::new(AtomicBool::new(false));
    let saw = Arc::clone(&met);
    let waits = Arc::clone(&started);
    let images: Vec<Vec<u8>> = vec![vec![1], vec![2]];
    let vision_done = Arc::new(AtomicBool::new(false));
    let cutter = ReshapeCutter::new(&vision_done);
    prepare_with(
        &images,
        || {
            saw.store(waits.wait_for(1, wait), Ordering::SeqCst);
            vision_done.store(true, Ordering::SeqCst);
            (0..2).map(|_| Ok(two_columns())).collect()
        },
        &readers,
        &Options::default(),
        &cutter,
    )
    .unwrap();
    met.load(Ordering::SeqCst)
}

#[test]
fn without_a_policy_pages_go_to_the_engine_before_vision_answers() {
    // As ever: the engine reads while Vision works.
    assert!(batch_started_during_vision(None, Duration::from_secs(10)));
    // A policy that asks for nothing is no policy.
    let nothing = PagePolicy {
        compact: false,
        glyph_px: 0,
        max_pixels: 4_194_304,
    };
    assert!(batch_started_during_vision(
        Some(nothing),
        Duration::from_secs(10)
    ));
}

#[test]
fn with_a_policy_pages_wait_for_vision() {
    assert!(!batch_started_during_vision(
        Some(compacting()),
        Duration::from_millis(400)
    ));
}

#[test]
fn only_a_page_reader_is_reshaped() {
    // A block reader that asks for reshaped pages gets its crops whole.
    let gate = Arc::new(Gate::default());
    let mut engine = Batcher::new("bk", Scope::Block, 4, &gate);
    engine.page_policy = Some(compacting());
    let engine = Arc::new(engine);
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::clone(&engine)))];
    let vision_done = Arc::new(AtomicBool::new(false));
    let cutter = ReshapeCutter::new(&vision_done);
    let pages = run_reshaped(1, &readers, &cutter, &vision_done);
    assert_eq!(cutter.calls.load(Ordering::SeqCst), 0);
    assert!(pages[0].summary.page_inputs.is_empty());
    assert_eq!(*engine.batches.lock().unwrap(), [2]);
}

/// A header of a `side` x `side` page, upright.
fn header(side: u32) -> crate::imageio::ImageHeader {
    crate::imageio::ImageHeader {
        width: side,
        height: side,
        orientation: None,
    }
}

/// `pages` pages through a page reader with a policy, with `options` and
/// `cutter` (which fails every reshape that gets as far as the decode, after
/// the work it counts).
fn run_reshaped_with(
    pages: u8,
    options: &Options,
    cutter: &ReshapeCutter,
    stop: Option<&AtomicBool>,
) -> Vec<PreparedPage> {
    let gate = Arc::new(Gate::default());
    let mut engine = Batcher::new("pg", Scope::Page, 8, &gate);
    engine.page_policy = Some(compacting());
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::new(engine)))];
    let images: Vec<Vec<u8>> = (1..=pages).map(|p| vec![p]).collect();
    prepare_stoppable(
        &images,
        || (0..pages).map(|_| Ok(two_columns())).collect(),
        &readers,
        options,
        cutter,
        stop,
    )
    .unwrap()
}

#[test]
fn the_pages_in_flight_are_bounded_by_their_bytes() {
    let vision_done = Arc::new(AtomicBool::new(true));
    // A 3000 x 3000 page takes 72 000 000 bytes to reshape. With room for
    // one of them (and 4 threads) the pages are reshaped one at a time ...
    let mut cutter = ReshapeCutter::new(&vision_done);
    cutter.header = Some(header(3000));
    cutter.fail = true;
    cutter.nap = Duration::from_millis(40);
    let options = Options {
        workers: 4,
        crop_budget: 100_000_000,
        keep_readings: true,
        ..Options::default()
    };
    run_reshaped_with(6, &options, &cutter, None);
    assert_eq!(cutter.calls.load(Ordering::SeqCst), 6);
    assert_eq!(cutter.peak.load(Ordering::SeqCst), 1);
    // ... and with room for several they overlap, up to the threads.
    let mut cutter = ReshapeCutter::new(&vision_done);
    cutter.header = Some(header(3000));
    cutter.fail = true;
    cutter.nap = Duration::from_millis(40);
    let options = Options {
        crop_budget: 1_000_000_000,
        ..options
    };
    run_reshaped_with(6, &options, &cutter, None);
    let peak = cutter.peak.load(Ordering::SeqCst);
    assert!((2..=4).contains(&peak), "{peak}");
}

#[test]
fn a_page_of_over_512_mib_is_sent_as_scanned_without_a_decode() {
    let vision_done = Arc::new(AtomicBool::new(true));
    let mut cutter = ReshapeCutter::new(&vision_done);
    // 8192 x 8192 x 8 bytes = 512 MiB is the limit; one more row is over.
    cutter.header = Some(crate::imageio::ImageHeader {
        width: 8192,
        height: 8193,
        orientation: None,
    });
    let options = Options {
        keep_readings: true,
        ..Options::default()
    };
    let pages = run_reshaped_with(2, &options, &cutter, None);
    assert_eq!(cutter.calls.load(Ordering::SeqCst), 0);
    for (p, page) in pages.iter().enumerate() {
        assert_eq!(
            page.readings[0].result.as_deref(),
            Ok(format!("pg:{}", p + 1).as_str())
        );
        let detail = &page.summary.page_inputs[0].detail;
        assert!(
            detail.starts_with("left as scanned: the page would take about 512 MiB"),
            "{detail}"
        );
    }
    // Exactly at the limit is reshaped.
    let mut cutter = ReshapeCutter::new(&vision_done);
    cutter.header = Some(crate::imageio::ImageHeader {
        width: 8192,
        height: 8192,
        orientation: None,
    });
    cutter.fail = true;
    run_reshaped_with(1, &options, &cutter, None);
    assert_eq!(cutter.calls.load(Ordering::SeqCst), 1);
}

#[test]
fn a_page_is_reshaped_whatever_its_orientation_tag() {
    // The cutter decodes the page as shown, in the frame of Vision's words.
    let vision_done = Arc::new(AtomicBool::new(true));
    let options = Options {
        keep_readings: true,
        ..Options::default()
    };
    for orientation in [Some(6), Some(3), Some(8), Some(1), None] {
        let mut cutter = ReshapeCutter::new(&vision_done);
        cutter.header = Some(crate::imageio::ImageHeader {
            width: 3000,
            height: 3000,
            orientation,
        });
        let pages = run_reshaped_with(1, &options, &cutter, None);
        let detail = &pages[0].summary.page_inputs[0].detail;
        assert_eq!(cutter.calls.load(Ordering::SeqCst), 1, "{orientation:?}");
        assert!(detail.starts_with("kept "), "{orientation:?}: {detail}");
    }
}

#[test]
fn a_header_that_cannot_be_read_leaves_the_page_as_scanned() {
    struct NoHeader(ReshapeCutter);
    impl Cutter for NoHeader {
        fn cut(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
            self.0.cut(image, rects)
        }
        fn page_header(
            &self,
            _image: &[u8],
        ) -> Result<Option<crate::imageio::ImageHeader>, String> {
            Err("not an image".to_owned())
        }
    }
    let vision_done = Arc::new(AtomicBool::new(true));
    let cutter = NoHeader(ReshapeCutter::new(&vision_done));
    let gate = Arc::new(Gate::default());
    let mut engine = Batcher::new("pg", Scope::Page, 8, &gate);
    engine.page_policy = Some(compacting());
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(Shared(Arc::new(engine)))];
    let pages = prepare_with(
        &[vec![1u8]],
        || vec![Ok(two_columns())],
        &readers,
        &Options {
            keep_readings: true,
            ..Options::default()
        },
        &cutter,
    )
    .unwrap();
    assert_eq!(
        pages[0].summary.page_inputs[0].detail,
        "left as scanned: the page could not be reshaped"
    );
    assert_eq!(pages[0].readings[0].result.as_deref(), Ok("pg:1"));
}

#[test]
fn a_stopped_run_starts_no_more_pages() {
    let vision_done = Arc::new(AtomicBool::new(true));
    // Stopped before it starts: no page is reshaped.
    let stopped = AtomicBool::new(true);
    let cutter = ReshapeCutter::new(&vision_done);
    let options = Options {
        keep_readings: true,
        ..Options::default()
    };
    let pages = run_reshaped_with(4, &options, &cutter, Some(&stopped));
    assert_eq!(cutter.calls.load(Ordering::SeqCst), 0);
    assert!(pages.iter().all(|p| p.summary.page_inputs.is_empty()));
    assert!(
        pages
            .iter()
            .all(|p| p.readings[0].result == Err(ReadError::Stopped))
    );
    // Stopped while the first page of a group is reshaped (one thread): the
    // rest of the group, which is all one batch, is not started.
    let flag = Arc::new(AtomicBool::new(false));
    let mut cutter = ReshapeCutter::new(&vision_done);
    cutter.stop_on_first = Some(Arc::clone(&flag));
    cutter.nap = Duration::from_millis(30);
    let options = Options {
        workers: 1,
        ..options
    };
    run_reshaped_with(5, &options, &cutter, Some(&flag));
    assert_eq!(cutter.calls.load(Ordering::SeqCst), 1);
}

#[test]
fn block_cropping_does_not_wait_for_the_reshaping_of_pages() {
    // A page reader that is reshaped (slowly) and a block reader beside it:
    // the blocks are cut while the pages are being reshaped.
    let gate = Arc::new(Gate::default());
    let mut pages_engine = Batcher::new("pg", Scope::Page, 8, &gate);
    pages_engine.page_policy = Some(compacting());
    let blocks_engine = Batcher::new("bk", Scope::Block, 4, &gate);
    let blocks_engine = Arc::new(blocks_engine);
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(Shared(Arc::new(pages_engine))),
        Box::new(Shared(Arc::clone(&blocks_engine))),
    ];
    let vision_done = Arc::new(AtomicBool::new(true));
    let mut cutter = ReshapeCutter::new(&vision_done);
    cutter.nap = Duration::from_millis(400);
    cutter.fail = true;
    let images: Vec<Vec<u8>> = vec![vec![1], vec![2]];
    let pages = prepare_with(
        &images,
        || vec![Ok(two_columns()), Ok(two_columns())],
        &readers,
        &Options {
            workers: 1,
            keep_readings: true,
            ..Options::default()
        },
        &cutter,
    )
    .unwrap();
    let cut = cutter.first_cut.lock().unwrap().unwrap();
    let reshaped = cutter.last_reshape.lock().unwrap().unwrap();
    assert!(cut < reshaped, "the blocks were cut after the pages");
    // Every reader still read everything.
    assert_eq!(pages[0].readings.len(), 3);
    assert_eq!(*blocks_engine.batches.lock().unwrap(), [4]);
}

// ---- hints ------------------------------------------------------------------

/// A page batch reader that wants hints and, as `engine:ovis` with
/// speculative decoding does, waits for each item's cell (up to
/// `patience`) before it reads the batch, then takes it. It waits without
/// the stop flag, so that only the pipeline settling a cell (or the
/// patience) ends a wait: a test sees whether every cell was settled.
struct HintTaker {
    patience: Duration,
    /// Each batch call whose wait for its first item's cell was seen to
    /// begin ([`PageHint::waiters`]).
    waiting: Arc<Finished>,
    /// Per item, in call order: how its wait ended and the text it took.
    seen: Mutex<Vec<(crate::reader::HintWait, Option<String>)>>,
}

impl HintTaker {
    fn new(patience: Duration) -> Self {
        Self {
            patience,
            waiting: Arc::default(),
            seen: Mutex::default(),
        }
    }

    /// How the items' waits ended: settled, timed out and stopped, in that
    /// order, then how many took text.
    fn counts(&self) -> [usize; 4] {
        use crate::reader::HintWait;
        let seen = self.seen.lock().unwrap();
        let ended = |e: HintWait| seen.iter().filter(|(w, _)| *w == e).count();
        [
            ended(HintWait::Settled),
            ended(HintWait::TimedOut),
            ended(HintWait::Stopped),
            seen.iter().filter(|(_, t)| t.is_some()).count(),
        ]
    }

    /// Per item, in call order, whether it took exactly `text`.
    fn took(&self, text: &str) -> Vec<bool> {
        let seen = self.seen.lock().unwrap();
        seen.iter()
            .map(|(_, t)| t.as_deref() == Some(text))
            .collect()
    }
}

impl Reader for HintTaker {
    fn name(&self) -> &'static str {
        "hints"
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(8)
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
        _stop: Option<&AtomicBool>,
    ) -> Vec<Result<String, ReadError>> {
        let until = Instant::now() + self.patience;
        let hints: Vec<&PageHint> = items
            .iter()
            .map(|item| {
                item.hint
                    .expect("every page of a reader that wants hints has a cell")
            })
            .collect();
        std::thread::scope(|scope| {
            // Reports the batch once its wait for the first cell has begun
            // (or gives up once that cell is settled, or at the patience).
            let first = hints[0];
            scope.spawn(|| {
                while Instant::now() < until && !first.is_settled() {
                    if first.waiters() > 0 {
                        self.waiting.add();
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
            for hint in &hints {
                let ended = hint.wait(until, None);
                self.seen.lock().unwrap().push((ended, hint.take()));
            }
        });
        items
            .iter()
            .map(|i| Ok(format!("hints:{}", i.image[0])))
            .collect()
    }
}

/// Runs `pages` one-byte pages (stored upright, no pairing: sent to the lane
/// before Vision answers) with `taker`; Vision answers `vision` once the
/// reader's batch is seen waiting for its first cell, or after 30 s (a
/// fail-safe) if it never is. Returns whether the batch was waiting while
/// Vision worked.
fn run_hinted(
    taker: &Arc<HintTaker>,
    pages: usize,
    vision: impl FnOnce() -> Vec<Result<vision::Page, VisionError>>,
    stop: Option<&AtomicBool>,
) -> bool {
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(SharedHints(Arc::clone(taker)))];
    let images: Vec<Vec<u8>> = (0..pages)
        .map(|p| vec![u8::try_from(p + 1).unwrap()])
        .collect();
    let mut early = false;
    let _ = prepare_stoppable(
        &images,
        || {
            early = taker.waiting.wait_for(1, Duration::from_secs(30));
            vision()
        },
        &readers,
        &Options::default(),
        &FakeCutter::default(),
        stop,
    );
    early
}

/// A [`HintTaker`] that waits up to 60 s (a fail-safe) for its cells.
fn hint_taker() -> Arc<HintTaker> {
    Arc::new(HintTaker::new(Duration::from_secs(60)))
}

/// [`Shared`] for a [`HintTaker`], with its hints and its stop-aware batch call.
struct SharedHints(Arc<HintTaker>);

impl Reader for SharedHints {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn batch_limit(&self) -> Option<usize> {
        self.0.batch_limit()
    }
    fn wants_hints(&self) -> bool {
        self.0.wants_hints()
    }
    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        self.0.read(image, media_type)
    }
    fn read_batch_until(
        &self,
        items: &[BatchItem<'_>],
        stop: Option<&AtomicBool>,
    ) -> Vec<Result<String, ReadError>> {
        self.0.read_batch_until(items, stop)
    }
}

#[test]
fn pages_sent_before_vision_answers_get_their_hint_once_it_does() {
    let taker = hint_taker();
    let early = run_hinted(
        &taker,
        3,
        || {
            vec![
                Ok(two_columns()),
                Err(VisionError::UndecodableImage),
                Ok(two_columns()),
            ]
        },
        None,
    );
    assert!(early, "the batch waited while Vision worked");
    // Every wait ended settled; each page Vision read has its text, and the
    // page Vision failed has a closed cell: no hint.
    assert_eq!(
        taker.counts(),
        [3, 0, 0, 2],
        "settled, timed out, stopped, text"
    );
    let want = PageHint::vision_text(&two_columns());
    assert!(!want.is_empty());
    assert_eq!(taker.took(&want), [true, false, true]);
}

#[test]
fn a_run_that_stops_or_whose_vision_gives_no_pages_closes_every_hint_cell() {
    // Vision's call returns while the run is stopping: no hint is made, and
    // every cell is closed (the taker does not look at the stop: only the
    // pipeline settling its cells ends its waits).
    let stop = AtomicBool::new(false);
    let taker = hint_taker();
    let early = run_hinted(
        &taker,
        2,
        || {
            stop.store(true, Ordering::SeqCst);
            vec![Ok(two_columns()), Ok(two_columns())]
        },
        Some(&stop),
    );
    assert!(early);
    assert_eq!(
        taker.counts(),
        [2, 0, 0, 0],
        "settled, timed out, stopped, text"
    );
    // Vision gives the wrong number of pages: every cell is closed.
    let taker = hint_taker();
    assert!(run_hinted(&taker, 2, || vec![Ok(two_columns())], None));
    assert_eq!(
        taker.counts(),
        [2, 0, 0, 0],
        "settled, timed out, stopped, text"
    );
}

#[test]
fn a_run_that_unwinds_in_vision_closes_every_hint_cell() {
    let taker = hint_taker();
    let unwound = std::panic::catch_unwind(AssertUnwindSafe(|| {
        run_hinted(&taker, 2, || panic!("a bug in the recognition"), None)
    }));
    assert!(unwound.is_err(), "the panic reaches the caller");
    // The lane was joined after the cells were closed: its waits ended
    // settled, none at its patience, and no hint was taken.
    assert_eq!(
        taker.counts(),
        [2, 0, 0, 0],
        "settled, timed out, stopped, text"
    );
}
