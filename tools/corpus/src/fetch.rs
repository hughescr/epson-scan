//! Making cloud placeholders local, on request (`--materialize`). Reading a
//! placeholder under a File Provider folder makes the system's own provider
//! download it, so the download trigger is a plain read behind the
//! [`Provider`] trait; tests replace it with a fake. The pass is bounded in
//! concurrency, each file has a time limit that grows with its size, errors in
//! bursts halve the concurrency and pause the pass, and files that failed get
//! one more try, alone, at the end. Nothing is evicted afterwards and no
//! document is modified: a read is all that happens.
//!
//! Progress and results are counts and bytes; no file name leaves this module
//! except in [`FetchSummary::failures`], which feeds the lists.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, Read};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use crate::discover::{FileStat, stat_file};
use crate::run::{FileResult, Outcome};

const MIB: f64 = 1_048_576.0;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// What brings a placeholder's bytes onto the disk.
pub trait Provider: Send + Sync {
    /// Trigger the download of `path` and wait for it; returns the bytes read.
    fn fetch(&self, path: &Path) -> io::Result<u64>;

    /// The file's state after a fetch: `not_downloaded` stays set when the bytes did not arrive.
    fn restat(&self, path: &Path) -> Option<FileStat> {
        stat_file(path, true)
    }
}

/// The real trigger: open the file and read it through, discarding the bytes.
pub struct ReadProvider;

impl Provider for ReadProvider {
    fn fetch(&self, path: &Path) -> io::Result<u64> {
        let mut file = File::open(path)?;
        let mut buf = vec![0u8; 1 << 20];
        let mut total = 0u64;
        loop {
            match file.read(&mut buf) {
                Ok(0) => return Ok(total),
                Ok(n) => total += n as u64,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FetchConfig {
    /// Downloads in flight at once (the first pass; the retry pass uses one).
    pub concurrency: usize,
    /// A download is abandoned after `base_timeout + per_mib * size in MiB`.
    pub base_timeout: Duration,
    pub per_mib: Duration,
    /// A burst is `burst_failures` failures among the last `burst_window` results.
    pub burst_window: usize,
    pub burst_failures: usize,
    /// First pause after a burst; doubles with each burst in a row, up to `max_pause`.
    pub pause: Duration,
    pub max_pause: Duration,
    /// This many bursts in a row (no clean window between them) stop the pass.
    pub abort_after_bursts: u32,
    pub progress_every: Duration,
}

impl Default for FetchConfig {
    fn default() -> Self {
        FetchConfig {
            concurrency: 4,
            base_timeout: Duration::from_secs(60),
            per_mib: Duration::from_secs(2),
            burst_window: 10,
            burst_failures: 5,
            pause: Duration::from_secs(30),
            max_pause: Duration::from_secs(300),
            abort_after_bursts: 5,
            progress_every: Duration::from_secs(15),
        }
    }
}

impl FetchConfig {
    pub fn timeout_for(&self, size: u64) -> Duration {
        self.base_timeout + self.per_mib.mul_f64(size as f64 / MIB)
    }
}

/// What a burst of errors does to the pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Throttle {
    pub concurrency: usize,
    pub pause: Duration,
    pub abort: bool,
}

/// Watches the last results for a burst of failures (the provider rate limiting or failing).
pub struct Backoff {
    window: VecDeque<bool>,
    size: usize,
    threshold: usize,
    pause: Duration,
    max_pause: Duration,
    abort_after: u32,
    /// Bursts in a row.
    level: u32,
}

impl Backoff {
    pub fn new(cfg: &FetchConfig) -> Self {
        Backoff {
            window: VecDeque::new(),
            size: cfg.burst_window.max(1),
            threshold: cfg.burst_failures.max(1),
            pause: cfg.pause,
            max_pause: cfg.max_pause,
            abort_after: cfg.abort_after_bursts.max(1),
            level: 0,
        }
    }

    /// Record one result; a burst answers with the halved concurrency and a pause.
    pub fn record(&mut self, ok: bool, concurrency: usize) -> Option<Throttle> {
        self.window.push_back(ok);
        while self.window.len() > self.size {
            self.window.pop_front();
        }
        if ok {
            if self.window.len() == self.size && self.window.iter().all(|r| *r) {
                self.level = 0;
            }
            return None;
        }
        if self.window.iter().filter(|r| !**r).count() < self.threshold {
            return None;
        }
        self.window.clear();
        self.level += 1;
        let pause = self.pause.saturating_mul(1 << (self.level - 1).min(10)).min(self.max_pause);
        Some(Throttle { concurrency: (concurrency / 2).max(1), pause, abort: self.level >= self.abort_after })
    }
}

#[derive(Clone, Debug)]
struct Job {
    path: PathBuf,
    size: u64,
}

/// The new stat and the bytes read, or a reason (`download_failed`, `download_timeout`) and a detail.
type JobOutcome = Result<(FileStat, u64), (&'static str, String)>;

fn describe(e: &io::Error) -> String {
    match e.raw_os_error() {
        Some(code) => format!("{} (os error {code})", e.kind()),
        None => e.kind().to_string(),
    }
}

fn run_job(provider: &dyn Provider, job: &Job) -> JobOutcome {
    let read = match provider.fetch(&job.path) {
        Ok(n) => n,
        Err(e) if e.kind() == io::ErrorKind::TimedOut => return Err(("download_timeout", describe(&e))),
        Err(e) => return Err(("download_failed", describe(&e))),
    };
    match provider.restat(&job.path) {
        Some(st) if !st.not_downloaded => Ok((st, read)),
        Some(_) => Err(("download_failed", "still a placeholder after the read".into())),
        None => Err(("download_failed", "not a plain file after the read".into())),
    }
}

struct GateState {
    queue: VecDeque<usize>,
    allowed: usize,
    pause_until: Option<Instant>,
}

/// Hands out jobs: worker `id` gets one only while `id < allowed` and no pause is running.
struct Gate {
    st: Mutex<GateState>,
    cv: Condvar,
}

impl Gate {
    fn new(queue: VecDeque<usize>, allowed: usize) -> Self {
        Gate { st: Mutex::new(GateState { queue, allowed, pause_until: None }), cv: Condvar::new() }
    }

    fn next(&self, id: usize) -> Option<usize> {
        let mut st = lock(&self.st);
        loop {
            if st.queue.is_empty() {
                return None;
            }
            let paused = st.pause_until.is_some_and(|t| Instant::now() < t);
            if id < st.allowed && !paused {
                return st.queue.pop_front();
            }
            st = self.cv.wait_timeout(st, Duration::from_millis(25)).unwrap_or_else(std::sync::PoisonError::into_inner).0;
        }
    }

    fn throttle(&self, allowed: usize, pause_until: Instant) {
        let mut st = lock(&self.st);
        st.allowed = allowed;
        st.pause_until = Some(pause_until);
    }

    /// Take every job not yet started.
    fn drain(&self) -> Vec<usize> {
        lock(&self.st).queue.drain(..).collect()
    }
}

struct Slot {
    current: Mutex<Option<(usize, Instant)>>,
    abandoned: AtomicBool,
}

struct Shared {
    jobs: Vec<Job>,
    provider: Arc<dyn Provider>,
    gate: Gate,
    slots: Mutex<Vec<Option<Arc<Slot>>>>,
}

fn spawn_worker(id: usize, shared: &Arc<Shared>, tx: &Sender<(usize, JobOutcome)>) {
    let slot = Arc::new(Slot { current: Mutex::new(None), abandoned: AtomicBool::new(false) });
    lock(&shared.slots)[id] = Some(slot.clone());
    let shared = shared.clone();
    let tx = tx.clone();
    let _ = thread::Builder::new().spawn(move || {
        loop {
            if slot.abandoned.load(Ordering::SeqCst) {
                return;
            }
            let Some(idx) = shared.gate.next(id) else { return };
            *lock(&slot.current) = Some((idx, Instant::now()));
            let out = catch_unwind(AssertUnwindSafe(|| run_job(shared.provider.as_ref(), &shared.jobs[idx])))
                .unwrap_or_else(|_| Err(("download_failed", "worker panic".into())));
            *lock(&slot.current) = None;
            // A timeout was already recorded for this job; the read finishing late changes nothing here.
            if slot.abandoned.load(Ordering::SeqCst) || tx.send((idx, out)).is_err() {
                return;
            }
        }
    });
}

/// Where a pass stands, for the progress line: counts and bytes only.
#[derive(Clone, Copy, Debug)]
pub struct Progress {
    /// 1 for the main pass, 2 for the retry of failures.
    pub pass: u8,
    pub done: usize,
    pub total: usize,
    pub failed: usize,
    pub bytes: u64,
    pub concurrency: usize,
    pub elapsed: Duration,
}

struct Pass {
    results: Vec<Option<JobOutcome>>,
    bursts: u64,
    aborted: bool,
}

struct Coordinator {
    shared: Arc<Shared>,
    results: Vec<Option<JobOutcome>>,
    backoff: Backoff,
    allowed: usize,
    done: usize,
    failed: usize,
    bytes: u64,
    bursts: u64,
    aborted: bool,
}

impl Coordinator {
    fn complete(&mut self, idx: usize, out: JobOutcome) {
        if self.results[idx].is_some() {
            return;
        }
        let ok = out.is_ok();
        match &out {
            Ok((_, n)) => self.bytes += n,
            Err(_) => self.failed += 1,
        }
        self.results[idx] = Some(out);
        self.done += 1;
        let Some(t) = self.backoff.record(ok, self.allowed) else { return };
        self.bursts += 1;
        self.allowed = t.concurrency;
        if t.abort {
            self.aborted = true;
            for i in self.shared.gate.drain() {
                self.results[i] = Some(Err(("download_failed", "pass stopped after repeated bursts of errors".into())));
                self.done += 1;
                self.failed += 1;
            }
        } else {
            self.shared.gate.throttle(t.concurrency, Instant::now() + t.pause);
        }
    }

    fn progress(&self, pass: u8, started: Instant) -> Progress {
        Progress {
            pass,
            done: self.done,
            total: self.results.len(),
            failed: self.failed,
            bytes: self.bytes,
            concurrency: self.allowed,
            elapsed: started.elapsed(),
        }
    }
}

fn run_pass(
    jobs: Vec<Job>,
    provider: &Arc<dyn Provider>,
    cfg: &FetchConfig,
    concurrency: usize,
    pass: u8,
    started: Instant,
    progress: &dyn Fn(&Progress),
) -> Pass {
    let total = jobs.len();
    let concurrency = concurrency.clamp(1, total.max(1));
    let shared = Arc::new(Shared {
        jobs,
        provider: provider.clone(),
        gate: Gate::new((0..total).collect(), concurrency),
        slots: Mutex::new(vec![None; concurrency]),
    });
    let (tx, rx) = channel::<(usize, JobOutcome)>();
    for id in 0..concurrency {
        spawn_worker(id, &shared, &tx);
    }
    let mut c = Coordinator {
        shared: shared.clone(),
        results: (0..total).map(|_| None).collect(),
        backoff: Backoff::new(cfg),
        allowed: concurrency,
        done: 0,
        failed: 0,
        bytes: 0,
        bursts: 0,
        aborted: false,
    };
    let mut last_watch = Instant::now();
    let mut last_progress = Instant::now();
    while c.done < total {
        if let Ok((idx, out)) = rx.recv_timeout(Duration::from_millis(10)) {
            c.complete(idx, out);
        }
        if last_watch.elapsed() >= Duration::from_millis(20) {
            last_watch = Instant::now();
            let slots: Vec<(usize, Arc<Slot>)> =
                lock(&shared.slots).iter().enumerate().filter_map(|(i, s)| s.clone().map(|s| (i, s))).collect();
            for (id, slot) in slots {
                let cur = *lock(&slot.current);
                if let Some((idx, since)) = cur
                    && since.elapsed() > cfg.timeout_for(shared.jobs[idx].size)
                    && !slot.abandoned.swap(true, Ordering::SeqCst)
                {
                    c.complete(idx, Err(("download_timeout", format!("no answer within {}s", since.elapsed().as_secs()))));
                    spawn_worker(id, &shared, &tx);
                }
            }
        }
        if last_progress.elapsed() >= cfg.progress_every {
            last_progress = Instant::now();
            progress(&c.progress(pass, started));
        }
    }
    progress(&c.progress(pass, started));
    Pass { results: c.results, bursts: c.bursts, aborted: c.aborted }
}

/// What a `--materialize` run did. Counts, bytes, and the per-path outcome that feeds the lists.
#[derive(Debug, Default)]
pub struct FetchSummary {
    /// Placeholders found, and their bytes.
    pub placeholders: u64,
    pub placeholder_bytes: u64,
    /// Placeholders this run tried (all of them, or the `--max-downloads` smallest).
    pub attempted: u64,
    pub downloaded_files: u64,
    pub downloaded_bytes: u64,
    /// Files that failed after the retry, by reason.
    pub failed: BTreeMap<&'static str, u64>,
    pub failed_bytes: u64,
    /// Files tried a second time, and how many of those then worked.
    pub retried: u64,
    pub recovered: u64,
    pub bursts: u64,
    pub aborted: bool,
    pub wall: Duration,
    /// Reason and detail for each file that stayed a placeholder.
    pub failures: BTreeMap<PathBuf, (&'static str, String)>,
    /// Files this run made local.
    pub fetched: HashSet<PathBuf>,
}

impl FetchSummary {
    pub fn render(&self) -> String {
        let secs = self.wall.as_secs_f64();
        let rate = if secs > 0.0 { self.downloaded_bytes as f64 / MIB / secs } else { 0.0 };
        let failed: u64 = self.failed.values().sum();
        let by_reason = if self.failed.is_empty() {
            "(none)".to_string()
        } else {
            self.failed.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(", ")
        };
        let mut o = String::new();
        let _ = writeln!(o, "MATERIALIZE (placeholders read so the system downloads them; nothing evicted)");
        let _ = writeln!(o, "  placeholders found: {} files, {} bytes", self.placeholders, self.placeholder_bytes);
        let _ = writeln!(o, "  attempted: {}", self.attempted);
        let _ = writeln!(
            o,
            "  downloaded: {} files, {} bytes in {secs:.0}s ({rate:.2} MiB/s on average)",
            self.downloaded_files, self.downloaded_bytes
        );
        let _ = writeln!(o, "  failed after the retry: {failed} files, {} bytes ({by_reason})", self.failed_bytes);
        let _ = writeln!(
            o,
            "  retried alone at the end: {}, of which worked: {}; bursts of errors: {}; stopped early: {}",
            self.retried,
            self.recovered,
            self.bursts,
            if self.aborted { "yes" } else { "no" }
        );
        o
    }
}

/// Download every placeholder in `files` (or the `max` smallest) and update its stat in place.
/// Files already local are not touched, so a second run only does what is left.
pub fn materialize(
    files: &mut [FileStat],
    max: Option<usize>,
    provider: &Arc<dyn Provider>,
    cfg: &FetchConfig,
    progress: &dyn Fn(&Progress),
) -> FetchSummary {
    let started = Instant::now();
    let mut sum = FetchSummary::default();
    let mut todo: Vec<usize> = (0..files.len()).filter(|i| files[*i].not_downloaded).collect();
    sum.placeholders = todo.len() as u64;
    sum.placeholder_bytes = todo.iter().map(|i| files[*i].size).sum();
    if let Some(n) = max {
        todo.sort_by_key(|i| (files[*i].size, *i));
        todo.truncate(n);
        todo.sort_unstable();
    }
    sum.attempted = todo.len() as u64;
    if todo.is_empty() {
        return sum;
    }
    let job_of = |i: usize| Job { path: files[i].path.clone(), size: files[i].size };
    let first = run_pass(todo.iter().map(|i| job_of(*i)).collect(), provider, cfg, cfg.concurrency, 1, started, progress);
    sum.bursts += first.bursts;
    sum.aborted = first.aborted;
    let mut outcomes = first.results;
    let retry: Vec<usize> =
        if first.aborted { Vec::new() } else { (0..todo.len()).filter(|p| matches!(outcomes[*p], Some(Err(_)))).collect() };
    if !retry.is_empty() {
        sum.retried = retry.len() as u64;
        let mut second = run_pass(retry.iter().map(|p| job_of(todo[*p])).collect(), provider, cfg, 1, 2, started, progress);
        sum.bursts += second.bursts;
        for (k, p) in retry.iter().enumerate() {
            if matches!(second.results[k], Some(Ok(_))) {
                sum.recovered += 1;
            }
            outcomes[*p] = second.results[k].take();
        }
    }
    for (p, i) in todo.iter().enumerate() {
        match outcomes[p].take() {
            Some(Ok((stat, bytes))) => {
                sum.downloaded_files += 1;
                sum.downloaded_bytes += bytes;
                sum.fetched.insert(stat.path.clone());
                files[*i] = stat;
            }
            Some(Err((reason, detail))) => {
                *sum.failed.entry(reason).or_default() += 1;
                sum.failed_bytes += files[*i].size;
                sum.failures.insert(files[*i].path.clone(), (reason, detail));
            }
            None => unreachable!("every job of a finished pass has an outcome"),
        }
    }
    sum.wall = started.elapsed();
    sum
}

/// Give the placeholders that could not be fetched their reason (`download_failed`,
/// `download_timeout`) in place of the plain `not_downloaded`.
pub fn apply_failures(results: &mut [FileResult], failures: &BTreeMap<PathBuf, (&'static str, String)>) {
    for r in results {
        if let (Outcome::Skipped { reason, detail, .. }, Some((why, what))) = (&mut r.outcome, failures.get(&r.stat.path))
            && *reason == "not_downloaded"
        {
            *reason = why;
            detail.clone_from(what);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicUsize;

    use super::*;

    #[derive(Clone, Copy)]
    enum Mode {
        Ok,
        /// Fails on the first call, works on the second.
        FailOnce,
        AlwaysFail,
        /// Blocks this long, then works.
        Sleep(u64),
        /// Reads fine but the file stays a placeholder.
        Stuck,
    }

    struct Fake {
        modes: HashMap<PathBuf, Mode>,
        calls: Mutex<HashMap<PathBuf, u32>>,
        total_calls: AtomicUsize,
        /// The first this many calls (over all files) fail.
        fail_first: usize,
        in_flight: AtomicUsize,
        max_in_flight: AtomicUsize,
        hold: Duration,
    }

    impl Fake {
        fn new(modes: HashMap<PathBuf, Mode>) -> Self {
            Fake {
                modes,
                calls: Mutex::new(HashMap::new()),
                total_calls: AtomicUsize::new(0),
                fail_first: 0,
                in_flight: AtomicUsize::new(0),
                max_in_flight: AtomicUsize::new(0),
                hold: Duration::ZERO,
            }
        }

        fn calls_for(&self, p: &Path) -> u32 {
            lock(&self.calls).get(p).copied().unwrap_or(0)
        }
    }

    impl Provider for Fake {
        fn fetch(&self, path: &Path) -> io::Result<u64> {
            let nth = {
                let mut c = lock(&self.calls);
                let e = c.entry(path.to_path_buf()).or_insert(0);
                *e += 1;
                *e
            };
            let n = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight.fetch_max(n, Ordering::SeqCst);
            let call_no = self.total_calls.fetch_add(1, Ordering::SeqCst);
            thread::sleep(self.hold);
            let mode = self.modes.get(path).copied().unwrap_or(Mode::Ok);
            let res = if call_no < self.fail_first {
                Err(io::Error::from_raw_os_error(5))
            } else {
                match mode {
                    Mode::FailOnce if nth == 1 => Err(io::Error::from_raw_os_error(35)),
                    Mode::Ok | Mode::Stuck | Mode::FailOnce => Ok(10),
                    Mode::AlwaysFail => Err(io::Error::from(io::ErrorKind::PermissionDenied)),
                    Mode::Sleep(ms) => {
                        thread::sleep(Duration::from_millis(ms));
                        Ok(10)
                    }
                }
            };
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            res
        }

        fn restat(&self, path: &Path) -> Option<FileStat> {
            let mut st = stat_file(path, false)?;
            st.not_downloaded = matches!(self.modes.get(path), Some(Mode::Stuck));
            Some(st)
        }
    }

    fn quick() -> FetchConfig {
        FetchConfig {
            concurrency: 4,
            base_timeout: Duration::from_millis(200),
            per_mib: Duration::ZERO,
            burst_window: 10,
            burst_failures: 5,
            pause: Duration::from_millis(60),
            max_pause: Duration::from_millis(200),
            abort_after_bursts: 3,
            progress_every: Duration::from_secs(3600),
        }
    }

    /// `n` small real files standing in for placeholders: flagged `not_downloaded`, so only the flag differs.
    fn placeholders(tag: &str, n: usize) -> (PathBuf, Vec<FileStat>) {
        let dir = std::env::temp_dir().join(format!("corpus-fetch-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let files = (0..n)
            .map(|i| {
                let p = dir.join(format!("f{i:03}.pdf"));
                std::fs::write(&p, vec![b'x'; 10]).unwrap();
                let mut st = stat_file(&p, false).unwrap();
                st.not_downloaded = true;
                st
            })
            .collect();
        (dir, files)
    }

    fn run(files: &mut [FileStat], fake: &Arc<Fake>, cfg: &FetchConfig, max: Option<usize>) -> FetchSummary {
        let provider: Arc<dyn Provider> = fake.clone();
        materialize(files, max, &provider, cfg, &|_| {})
    }

    #[test]
    fn timeout_grows_with_size() {
        let cfg = FetchConfig::default();
        assert_eq!(cfg.timeout_for(0), Duration::from_secs(60));
        assert_eq!(cfg.timeout_for(10 * 1_048_576), Duration::from_secs(80));
    }

    #[test]
    fn downloads_placeholders_and_leaves_local_files_alone() {
        let (dir, mut files) = placeholders("ok", 6);
        files[2].not_downloaded = false;
        let fake = Arc::new(Fake::new(HashMap::new()));
        let sum = run(&mut files, &fake, &quick(), None);
        assert_eq!((sum.placeholders, sum.attempted, sum.downloaded_files, sum.downloaded_bytes), (5, 5, 5, 50));
        assert!(sum.failed.is_empty() && sum.failures.is_empty() && !sum.aborted);
        assert!(files.iter().all(|f| !f.not_downloaded));
        assert_eq!(fake.calls_for(&files[2].path), 0, "a local file is never fetched");
        assert_eq!(sum.fetched.len(), 5);
        assert!(!sum.fetched.contains(&files[2].path));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_second_run_does_only_what_is_left() {
        let (dir, mut files) = placeholders("resume", 6);
        let mut modes = HashMap::new();
        modes.insert(files[4].path.clone(), Mode::AlwaysFail);
        let fake = Arc::new(Fake::new(modes));
        let first = run(&mut files, &fake, &quick(), None);
        assert_eq!((first.downloaded_files, first.failed.get("download_failed").copied()), (5, Some(1)));
        let before = fake.total_calls.load(Ordering::SeqCst);
        let second = run(&mut files, &fake, &quick(), None);
        assert_eq!((second.placeholders, second.downloaded_files), (1, 0), "only the failed file is still a placeholder");
        assert_eq!(fake.total_calls.load(Ordering::SeqCst) - before, 2, "tried once, retried once, nothing else");
        files[4].not_downloaded = false;
        let third = run(&mut files, &fake, &quick(), None);
        assert_eq!(third.attempted, 0);
        assert_eq!(fake.total_calls.load(Ordering::SeqCst) - before, 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_failure_is_retried_once_alone_and_a_second_failure_is_recorded() {
        let (dir, mut files) = placeholders("retry", 4);
        let mut modes = HashMap::new();
        modes.insert(files[0].path.clone(), Mode::FailOnce);
        modes.insert(files[1].path.clone(), Mode::AlwaysFail);
        let fake = Arc::new(Fake::new(modes));
        let sum = run(&mut files, &fake, &quick(), None);
        assert_eq!((sum.retried, sum.recovered, sum.downloaded_files), (2, 1, 3));
        assert_eq!(fake.calls_for(&files[0].path), 2);
        assert_eq!(fake.calls_for(&files[1].path), 2, "exactly one retry");
        assert_eq!(sum.failed.get("download_failed"), Some(&1));
        assert!(files[0].not_downloaded.eq(&false) && files[1].not_downloaded);
        let (reason, detail) = sum.failures.get(&files[1].path).unwrap();
        assert_eq!(*reason, "download_failed");
        assert!(detail.contains("permission denied"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_read_that_leaves_a_placeholder_is_a_failure() {
        let (dir, mut files) = placeholders("stuck", 2);
        let mut modes = HashMap::new();
        modes.insert(files[1].path.clone(), Mode::Stuck);
        let fake = Arc::new(Fake::new(modes));
        let sum = run(&mut files, &fake, &quick(), None);
        assert_eq!((sum.downloaded_files, sum.failed.get("download_failed").copied()), (1, Some(1)));
        assert!(files[1].not_downloaded);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_hung_download_times_out_and_the_rest_continue() {
        let (dir, mut files) = placeholders("timeout", 8);
        let mut modes = HashMap::new();
        modes.insert(files[0].path.clone(), Mode::Sleep(1500));
        let fake = Arc::new(Fake::new(modes));
        let mut cfg = quick();
        cfg.base_timeout = Duration::from_millis(250);
        let started = Instant::now();
        let sum = run(&mut files, &fake, &cfg, None);
        assert_eq!(sum.failed.get("download_timeout"), Some(&1));
        assert_eq!(sum.downloaded_files, 7);
        assert_eq!(fake.calls_for(&files[0].path), 2, "retried once, and timed out again");
        assert!(started.elapsed() < Duration::from_millis(1400), "the run did not wait for the hung read");
        assert!(files[0].not_downloaded);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn concurrency_is_bounded() {
        let (dir, mut files) = placeholders("conc", 24);
        let mut fake = Fake::new(HashMap::new());
        fake.hold = Duration::from_millis(15);
        let fake = Arc::new(fake);
        let mut cfg = quick();
        cfg.concurrency = 3;
        let sum = run(&mut files, &fake, &cfg, None);
        assert_eq!(sum.downloaded_files, 24);
        let peak = fake.max_in_flight.load(Ordering::SeqCst);
        assert!((2..=3).contains(&peak), "peak in flight was {peak}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_burst_of_errors_halves_concurrency_and_pauses() {
        let (dir, mut files) = placeholders("burst", 40);
        let mut fake = Fake::new(HashMap::new());
        fake.fail_first = 6;
        fake.hold = Duration::from_millis(5);
        let fake = Arc::new(fake);
        let mut cfg = quick();
        cfg.concurrency = 4;
        let started = Instant::now();
        let sum = run(&mut files, &fake, &cfg, None);
        assert!(sum.bursts >= 1, "bursts {}", sum.bursts);
        assert!(started.elapsed() >= Duration::from_millis(60), "the pause was taken");
        assert_eq!(sum.downloaded_files, 40, "the failed ones came back in the retry pass");
        assert_eq!(sum.retried, 6);
        assert!(!sum.aborted);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn repeated_bursts_stop_the_pass_instead_of_hammering_the_provider() {
        let (dir, mut files) = placeholders("abort", 200);
        let modes = files.iter().map(|f| (f.path.clone(), Mode::AlwaysFail)).collect();
        let fake = Arc::new(Fake::new(modes));
        let sum = run(&mut files, &fake, &quick(), None);
        assert!(sum.aborted);
        assert_eq!(sum.downloaded_files, 0);
        assert_eq!(sum.failed.get("download_failed"), Some(&200));
        assert_eq!(sum.retried, 0, "no retry after an abort");
        let calls = fake.total_calls.load(Ordering::SeqCst);
        assert!(calls < 60, "{calls} calls made before stopping");
        assert!(sum.failures.values().any(|(_, d)| d.contains("stopped")));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn max_downloads_takes_the_smallest() {
        let (dir, mut files) = placeholders("max", 4);
        files[0].size = 500;
        files[1].size = 50;
        files[2].size = 5;
        files[3].size = 5000;
        let fake = Arc::new(Fake::new(HashMap::new()));
        let sum = run(&mut files, &fake, &quick(), Some(2));
        assert_eq!((sum.placeholders, sum.attempted, sum.downloaded_files), (4, 2, 2));
        let left: Vec<bool> = files.iter().map(|f| f.not_downloaded).collect();
        assert_eq!(left, [true, false, false, true]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn backoff_halves_pauses_doubles_and_aborts() {
        let cfg = FetchConfig {
            burst_window: 6,
            burst_failures: 3,
            pause: Duration::from_millis(100),
            max_pause: Duration::from_millis(250),
            ..quick()
        };
        let mut b = Backoff::new(&cfg);
        assert_eq!(b.record(false, 8), None);
        assert_eq!(b.record(true, 8), None);
        assert_eq!(b.record(false, 8), None);
        let t = b.record(false, 8).unwrap();
        assert_eq!((t.concurrency, t.pause, t.abort), (4, Duration::from_millis(100), false));
        for _ in 0..2 {
            assert_eq!(b.record(false, 4), None);
        }
        let t = b.record(false, 4).unwrap();
        assert_eq!((t.concurrency, t.abort), (2, false));
        assert_eq!(t.pause, Duration::from_millis(200), "doubled");
        for _ in 0..2 {
            b.record(false, 2);
        }
        let t = b.record(false, 2).unwrap();
        assert_eq!((t.concurrency, t.abort), (1, true), "third burst in a row aborts");
        // a clean window resets the run of bursts
        let mut b = Backoff::new(&cfg);
        for _ in 0..3 {
            b.record(false, 4);
        }
        for _ in 0..6 {
            assert_eq!(b.record(true, 2), None);
        }
        for _ in 0..2 {
            b.record(false, 2);
        }
        let t = b.record(false, 2).unwrap();
        assert!(!t.abort);
        assert_eq!(t.concurrency, 1);
    }

    #[test]
    fn the_real_provider_reads_a_file_through() {
        let dir = std::env::temp_dir().join(format!("corpus-fetch-real-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.pdf");
        std::fs::write(&p, vec![7u8; 3_000_000]).unwrap();
        assert_eq!(ReadProvider.fetch(&p).unwrap(), 3_000_000);
        assert!(ReadProvider.fetch(&dir.join("missing.pdf")).is_err());
        assert!(!ReadProvider.restat(&p).unwrap().not_downloaded);
        let _ = std::fs::remove_dir_all(dir);
    }
}
