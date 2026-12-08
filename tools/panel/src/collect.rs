//! The hosted collection: every pending page goes to every hosted reader that
//! has not read it yet, each reader with its own bounded pool of workers.
//!
//! One producer thread prepares each page once ([`Preparer`]: the bands of
//! [`crate::tiles`]) and hands the same images to every reader that still
//! needs the page, through one bounded queue per reader, so at most
//! [`QUEUE_DEPTH`] prepared pages wait per reader and the slowest reader paces
//! the producer. A worker reads a page's bands one after the other, retries a
//! failed or timed-out band up to [`HostedOptions::attempts`] times in all,
//! joins the bands ([`crate::tiles::stitch`]), writes the reading and then its
//! record. No reader ever sees another reader's output: each request is the
//! image and the fixed prompt.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::hosted::{Outcome, TileReader};
use crate::manifest::Page;
use crate::store::{Record, Status, Store, Usage};
use crate::tiles::{self, Limits, Prepared, Seam};

/// Prepared pages waiting per reader.
pub const QUEUE_DEPTH: usize = 24;

/// Settings of a hosted run.
#[derive(Debug, Clone)]
pub struct HostedOptions {
    /// Redo pages whose latest record failed or timed out.
    pub retry_failed: bool,
    /// Calls in flight per reader.
    pub workers: usize,
    /// Tries per band (1 = no retry).
    pub attempts: u32,
    /// Pause before a retry, multiplied by the try number.
    pub backoff: Duration,
}

impl Default for HostedOptions {
    fn default() -> Self {
        Self { retry_failed: false, workers: 4, attempts: 2, backoff: Duration::from_secs(10) }
    }
}

/// Makes a page's images.
pub trait Preparer: Send + Sync {
    fn prepare(&self, page: &Page) -> Result<Prepared, String>;
}

/// The real preparer: the page's PNG at its effective resolution.
pub struct PngPreparer {
    pub limits: Limits,
}

impl Preparer for PngPreparer {
    fn prepare(&self, page: &Page) -> Result<Prepared, String> {
        let bytes = std::fs::read(&page.png).map_err(|e| format!("read: {}", e.kind()))?;
        tiles::prepare(&bytes, page.effective_dpi(), &self.limits)
    }
}

/// Per reader and status: pages.
pub type Tally = BTreeMap<String, BTreeMap<&'static str, usize>>;

struct Job {
    page: String,
    prepared: Arc<Prepared>,
}

fn words(text: &str) -> usize {
    text.split_whitespace().count()
}

/// Read one page with one reader and record it.
fn read_page(reader: &dyn TileReader, job: &Job, store: &Store, opts: &HostedOptions) -> Result<Status, String> {
    let started = Instant::now();
    let mut usage = Usage::default();
    let mut any_usage = false;
    let mut model: Option<String> = None;
    let mut requests = 0;
    let mut texts = Vec::with_capacity(job.prepared.tiles.len());
    let mut failure: Option<(Status, String)> = None;
    let mut refusal: Option<String> = None;
    for tile in &job.prepared.tiles {
        let mut attempt = 0;
        let outcome = loop {
            attempt += 1;
            requests += 1;
            let call = reader.read(tile);
            if let Some(u) = call.usage {
                usage.add(&u);
                any_usage = true;
            }
            if model.is_none() {
                model = call.model;
            }
            let retry = matches!(call.outcome, Outcome::Failed(_) | Outcome::Timeout) && attempt < opts.attempts;
            if !retry {
                break call.outcome;
            }
            thread::sleep(opts.backoff * attempt);
        };
        match outcome {
            Outcome::Text(t) => texts.push(t),
            Outcome::Refused { class, text } => {
                refusal.get_or_insert(class);
                texts.push(text);
            }
            Outcome::Failed(class) => {
                failure.get_or_insert((Status::Failed, class));
                break;
            }
            Outcome::Timeout => {
                failure.get_or_insert((Status::Timeout, "timeout".into()));
                break;
            }
        }
    }
    let mut prep = job.prepared.description.clone();
    let (status, error_class, text) = if let Some((status, class)) = failure {
        (status, Some(class), None)
    } else if let Some(class) = refusal {
        (Status::Refused, Some(class), Some(texts.join("\n")))
    } else {
        let (text, st) = tiles::stitch(&texts, &job.prepared.seams);
        if job.prepared.seams.contains(&Seam::Overlapped) {
            let _ = write!(
                prep,
                "; stitched: matched {}, unmatched {}, dropped lines {}",
                st.matched, st.unmatched, st.dropped_lines
            );
        }
        let status = if text.trim().is_empty() { Status::Empty } else { Status::Ok };
        (status, None, Some(text))
    };
    if let Some(t) = &text {
        store.write_reading(reader.name(), &job.page, t)?;
    }
    let text = text.unwrap_or_default();
    store.append(&Record {
        page: job.page.clone(),
        reader: reader.name().to_owned(),
        model: model.unwrap_or_default(),
        prep,
        requests,
        duration_ms: started.elapsed().as_millis() as u64,
        out_chars: text.chars().count(),
        out_words: words(&text),
        status,
        error_class,
        usage: any_usage.then_some(usage),
        image_sha256: job.prepared.source_sha256.clone(),
        ts: 0,
    })?;
    Ok(status)
}

/// Run the hosted readers over `pages`. `openai_stop` set means: the OpenAI
/// readers take no further page (their pages stay pending).
pub fn run_hosted(
    pages: &[Page],
    readers: &[Arc<dyn TileReader>],
    preparer: &dyn Preparer,
    store: &Store,
    opts: &HostedOptions,
    openai_stop: &AtomicBool,
) -> Result<Tally, String> {
    let latest = store.latest()?;
    let tally: Mutex<Tally> = Mutex::new(Tally::new());
    let done = AtomicUsize::new(0);
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let started = Instant::now();
    thread::scope(|scope| {
        let mut senders: Vec<SyncSender<Arc<Job>>> = Vec::new();
        for reader in readers {
            let (tx, rx) = sync_channel::<Arc<Job>>(QUEUE_DEPTH);
            senders.push(tx);
            let rx: Arc<Mutex<Receiver<Arc<Job>>>> = Arc::new(Mutex::new(rx));
            for _ in 0..opts.workers.max(1) {
                let (rx, reader) = (Arc::clone(&rx), Arc::clone(reader));
                let (tally, done, errors) = (&tally, &done, &errors);
                scope.spawn(move || {
                    loop {
                        let job = match rx.lock() {
                            Ok(r) => r.recv(),
                            Err(_) => return,
                        };
                        let Ok(job) = job else { return };
                        if reader.is_openai() && openai_stop.load(Ordering::Relaxed) {
                            continue;
                        }
                        match read_page(reader.as_ref(), &job, store, opts) {
                            Ok(status) => {
                                if let Ok(mut t) = tally.lock() {
                                    *t.entry(reader.name().to_owned()).or_default().entry(status.as_str()).or_default() += 1;
                                }
                                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                                if n.is_multiple_of(25) {
                                    eprintln!("panel: {n} page readings done ({:.0} s)", started.elapsed().as_secs_f64());
                                }
                            }
                            Err(e) => {
                                if let Ok(mut errs) = errors.lock() {
                                    errs.push(e);
                                }
                            }
                        }
                    }
                });
            }
        }
        for page in pages {
            let wanted: Vec<usize> =
                (0..readers.len()).filter(|&r| store.pending(&latest, &page.id, readers[r].name(), opts.retry_failed)).collect();
            if wanted.is_empty() {
                continue;
            }
            let prepared = match preparer.prepare(page) {
                Ok(p) => Arc::new(p),
                Err(e) => {
                    eprintln!("panel: page {} could not be prepared ({e})", page.id);
                    for &r in &wanted {
                        let rec = Record {
                            page: page.id.clone(),
                            reader: readers[r].name().to_owned(),
                            model: String::new(),
                            prep: String::new(),
                            requests: 0,
                            duration_ms: 0,
                            out_chars: 0,
                            out_words: 0,
                            status: Status::Failed,
                            error_class: Some("prepare".into()),
                            usage: None,
                            image_sha256: None,
                            ts: 0,
                        };
                        if let Err(e) = store.append(&rec)
                            && let Ok(mut errs) = errors.lock()
                        {
                            errs.push(e);
                        }
                        if let Ok(mut t) = tally.lock() {
                            *t.entry(rec.reader).or_default().entry(Status::Failed.as_str()).or_default() += 1;
                        }
                    }
                    continue;
                }
            };
            let job = Arc::new(Job { page: page.id.clone(), prepared });
            for &r in &wanted {
                if senders[r].send(Arc::clone(&job)).is_err() {
                    break;
                }
            }
        }
        drop(senders);
    });
    let errors = errors.into_inner().unwrap_or_default();
    if let Some(first) = errors.first() {
        return Err(format!("{} page readings could not be stored; first: {first}", errors.len()));
    }
    Ok(tally.into_inner().unwrap_or_default())
}

/// Watch the local proxy's health page and set `stop` once the Codex quota's
/// primary window is at `threshold` percent or more. Checks every `every`
/// until `end` is set.
pub fn watch_codex_quota(url: &str, threshold: f64, every: Duration, stop: &AtomicBool, end: &AtomicBool) {
    let agent: ureq::Agent =
        ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(5))).max_redirects(0).proxy(None).build().into();
    let mut last_check: Option<Instant> = None;
    while !end.load(Ordering::Relaxed) {
        if last_check.is_none_or(|t| t.elapsed() >= every) {
            last_check = Some(Instant::now());
            let used = agent
                .get(url)
                .call()
                .ok()
                .and_then(|mut r| r.body_mut().with_config().limit(1 << 20).read_to_string().ok())
                .and_then(|b| serde_json::from_str::<serde_json::Value>(&b).ok())
                .and_then(|v| v.pointer("/codex_quota/primary/used_percent").and_then(serde_json::Value::as_f64));
            if let Some(u) = used
                && u >= threshold
                && !stop.swap(true, Ordering::Relaxed)
            {
                eprintln!(
                    "panel: the Codex quota is at {u:.0} % (stop at {threshold:.0} %): the OpenAI readers take no more pages"
                );
            }
        }
        thread::sleep(Duration::from_millis(500));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hosted::Call;
    use std::collections::HashMap;
    use std::path::PathBuf;

    /// A reader that answers from a script: per page id (the tile's bytes),
    /// a list of outcomes for successive calls.
    struct Fake {
        name: String,
        script: Mutex<HashMap<Vec<u8>, Vec<Outcome>>>,
        calls: AtomicUsize,
        openai: bool,
    }

    impl Fake {
        fn new(name: &str, script: Vec<(&str, Vec<Outcome>)>) -> Arc<Self> {
            Arc::new(Self {
                name: name.into(),
                script: Mutex::new(script.into_iter().map(|(k, v)| (k.as_bytes().to_vec(), v)).collect()),
                calls: AtomicUsize::new(0),
                openai: false,
            })
        }
    }

    impl TileReader for Fake {
        fn name(&self) -> &str {
            &self.name
        }
        fn is_openai(&self) -> bool {
            self.openai
        }
        fn read(&self, png: &[u8]) -> Call {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let mut script = self.script.lock().unwrap();
            let list = script.get_mut(png).expect("scripted tile");
            let outcome = if list.len() > 1 { list.remove(0) } else { list[0].clone() };
            Call {
                outcome,
                usage: Some(Usage { input: 100, cache_creation: 0, cache_read: 0, output: 10 }),
                model: Some(format!("{}-model", self.name)),
                elapsed: Duration::from_millis(1),
            }
        }
    }

    /// Pages whose "images" are their ids; page `two-bands` has two tiles
    /// with an overlapped seam.
    struct FakePrep;

    impl Preparer for FakePrep {
        fn prepare(&self, page: &Page) -> Result<Prepared, String> {
            if page.id == "broken" {
                return Err("nope".into());
            }
            if page.id == "two-bands" {
                return Ok(Prepared {
                    tiles: vec![b"tb-top".to_vec(), b"tb-bottom".to_vec()],
                    seams: vec![Seam::Overlapped],
                    description: "2 bands".into(),
                    source_sha256: None,
                });
            }
            Ok(Prepared {
                tiles: vec![page.id.as_bytes().to_vec()],
                seams: vec![],
                description: "1 image".into(),
                source_sha256: Some("fake".into()),
            })
        }
    }

    fn page(id: &str) -> Page {
        Page {
            id: id.into(),
            png: PathBuf::from("/nonexistent"),
            width: 10,
            height: 10,
            dpi_x: 300.0,
            dpi_y: 300.0,
            colour: "gray".into(),
            kind: "k".into(),
            handwriting: "none".into(),
            capture: "scanner".into(),
            ..Page::default()
        }
    }

    fn quick() -> HostedOptions {
        HostedOptions { retry_failed: false, workers: 2, attempts: 2, backoff: Duration::from_millis(1) }
    }

    #[test]
    fn statuses_retries_stitching_and_resume() {
        let root = crate::testutil::temp_root("collect");
        let store = Store::open(&root).unwrap();
        let pages: Vec<Page> =
            ["ok", "empty", "refused", "failed", "timeout", "flaky", "two-bands", "broken"].iter().map(|p| page(p)).collect();
        let text = |s: &str| Outcome::Text(s.into());
        let fake = Fake::new(
            "fake",
            vec![
                ("ok", vec![text("Hello world")]),
                ("empty", vec![text("  \n")]),
                ("refused", vec![Outcome::Refused { class: "reply_refusal".into(), text: "I cannot help.".into() }]),
                ("failed", vec![Outcome::Failed("api_error_500".into())]),
                ("timeout", vec![Outcome::Timeout]),
                ("flaky", vec![Outcome::Failed("api_error_529".into()), text("second try")]),
                ("tb-top", vec![text("Line one is here\nLine two is here\nLine thr")]),
                ("tb-bottom", vec![text("ne two is her\nLine two is here\nLine three is here")]),
            ],
        );
        let readers: Vec<Arc<dyn TileReader>> = vec![fake.clone()];
        let stop = AtomicBool::new(false);
        let tally = run_hosted(&pages, &readers, &FakePrep, &store, &quick(), &stop).unwrap();
        let t = &tally["fake"];
        assert_eq!((t["ok"], t["empty"], t["refused"], t["failed"], t["timeout"]), (3, 1, 1, 2, 1));
        let latest = store.latest().unwrap();
        let rec = |p: &str| latest[&(p.to_owned(), "fake".to_owned())].clone();
        assert_eq!(rec("flaky").status, Status::Ok);
        assert_eq!(rec("flaky").requests, 2);
        assert_eq!(rec("flaky").usage.unwrap().input, 200);
        assert_eq!(rec("failed").error_class.as_deref(), Some("api_error_500"));
        assert_eq!(rec("failed").requests, 2);
        assert_eq!(rec("timeout").status, Status::Timeout);
        assert_eq!(rec("broken").error_class.as_deref(), Some("prepare"));
        assert_eq!(rec("refused").status, Status::Refused);
        assert_eq!(rec("ok").model, "fake-model");
        assert_eq!(rec("ok").out_words, 2);
        assert_eq!(store.read_reading("fake", "two-bands").unwrap(), "Line one is here\nLine two is here\nLine three is here");
        assert!(rec("two-bands").prep.contains("matched 1"));
        assert!(store.read_reading("fake", "failed").is_none());

        // A second run reads nothing; with --retry-failed it reads only the
        // failed, timed-out and unprepared pages.
        let before = fake.calls.load(Ordering::Relaxed);
        let tally = run_hosted(&pages, &readers, &FakePrep, &store, &quick(), &stop).unwrap();
        assert!(tally.is_empty());
        assert_eq!(fake.calls.load(Ordering::Relaxed), before);
        let retry = HostedOptions { retry_failed: true, ..quick() };
        let tally = run_hosted(&pages, &readers, &FakePrep, &store, &retry, &stop).unwrap();
        assert_eq!(tally["fake"].values().sum::<usize>(), 3);
        assert_eq!(fake.calls.load(Ordering::Relaxed), before + 4);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn openai_readers_stop_when_the_flag_is_set() {
        let root = crate::testutil::temp_root("collect-stop");
        let store = Store::open(&root).unwrap();
        let mut fake = Fake::new("luna", vec![("ok", vec![Outcome::Text("x".into())])]);
        Arc::get_mut(&mut fake).unwrap().openai = true;
        let readers: Vec<Arc<dyn TileReader>> = vec![fake.clone()];
        let stop = AtomicBool::new(true);
        let tally = run_hosted(&[page("ok")], &readers, &FakePrep, &store, &quick(), &stop).unwrap();
        assert!(tally.is_empty());
        assert_eq!(fake.calls.load(Ordering::Relaxed), 0);
        assert!(store.pending(&store.latest().unwrap(), "ok", "luna", false));
        let _ = std::fs::remove_dir_all(&root);
    }
}
