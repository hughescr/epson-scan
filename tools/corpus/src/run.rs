//! The worker pool: files go through a fixed number of threads, each file is
//! read once (digest and analysis share the bytes), and a file that hangs is
//! abandoned instead of stalling the run.

use std::collections::VecDeque;
use std::fs::File;
use std::io::Read;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::analyze::{AnalyzeError, DocReport, analyze};
use crate::discover::FileStat;

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub threads: usize,
    /// Files larger than this are hashed but not analysed.
    pub max_bytes: u64,
    /// Bytes of file data held by all workers at once.
    pub memory_budget: u64,
    /// Analysis of one file stops (between pages) after this long.
    pub soft: Duration,
    /// A worker still on one file after this long is abandoned and replaced.
    pub hard: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            threads: 6,
            max_bytes: 2 * 1024 * 1024 * 1024,
            memory_budget: 8 * 1024 * 1024 * 1024,
            soft: Duration::from_secs(90),
            hard: Duration::from_secs(300),
        }
    }
}

#[derive(Debug)]
pub enum Outcome {
    Analysed { sha256: String, report: Box<DocReport> },
    Skipped { reason: &'static str, detail: String, sha256: Option<String> },
}

#[derive(Debug)]
pub struct FileResult {
    pub stat: FileStat,
    pub outcome: Outcome,
}

pub fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(bytes.len() * 2), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn sha256_stream(file: &mut File) -> std::io::Result<String> {
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

/// Process one file. Never opens a placeholder.
pub fn process(stat: &FileStat, limits: &Limits, budget: &Budget) -> Outcome {
    let skip = |reason: &'static str, detail: String| Outcome::Skipped { reason, detail, sha256: None };
    if stat.not_downloaded {
        return skip("not_downloaded", String::new());
    }
    let mut file = match File::open(&stat.path) {
        Ok(f) => f,
        Err(e) => return skip("io_error", e.kind().to_string()),
    };
    if stat.size > limits.max_bytes {
        return match sha256_stream(&mut file) {
            Ok(sha) => Outcome::Skipped { reason: "too_large", detail: String::new(), sha256: Some(sha) },
            Err(e) => skip("io_error", e.kind().to_string()),
        };
    }
    let _held = budget.acquire(stat.size);
    let mut bytes = Vec::with_capacity(stat.size as usize);
    if let Err(e) = file.read_to_end(&mut bytes) {
        return skip("io_error", e.kind().to_string());
    }
    drop(file);
    let sha = sha256_hex(&bytes);
    match analyze(&bytes, Instant::now() + limits.soft) {
        Ok(report) => Outcome::Analysed { sha256: sha, report: Box::new(report) },
        Err(e) => {
            let detail = if let AnalyzeError::Parse(m) = &e { m.chars().take(80).collect() } else { String::new() };
            Outcome::Skipped { reason: e.reason(), detail, sha256: Some(sha) }
        }
    }
}

/// A byte budget: `acquire` waits while the workers already hold too much.
pub struct Budget {
    cap: u64,
    used: Mutex<u64>,
    cv: Condvar,
}

pub struct Held<'a> {
    b: &'a Budget,
    n: u64,
}

impl Budget {
    pub fn new(cap: u64) -> Self {
        Budget { cap, used: Mutex::new(0), cv: Condvar::new() }
    }

    pub fn acquire(&self, n: u64) -> Held<'_> {
        let mut used = self.used.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        while *used > 0 && *used + n > self.cap {
            used = self.cv.wait(used).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *used += n;
        Held { b: self, n }
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        let mut used = self.b.used.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *used -= self.n;
        self.b.cv.notify_all();
    }
}

struct Slot {
    current: Mutex<Option<(usize, Instant)>>,
    abandoned: AtomicBool,
}

struct Shared {
    files: Vec<FileStat>,
    queue: Mutex<VecDeque<usize>>,
    slots: Mutex<Vec<Arc<Slot>>>,
    budget: Budget,
    limits: Limits,
}

fn spawn_worker(shared: &Arc<Shared>, tx: &Sender<(usize, Outcome)>) {
    let slot = Arc::new(Slot { current: Mutex::new(None), abandoned: AtomicBool::new(false) });
    shared.slots.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(slot.clone());
    let shared = shared.clone();
    let tx = tx.clone();
    // A big stack: the page-tree and object parsers recurse on nested structures.
    let _ = thread::Builder::new().stack_size(64 << 20).spawn(move || {
        loop {
            if slot.abandoned.load(Ordering::SeqCst) {
                return;
            }
            let next = shared.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).pop_front();
            let Some(idx) = next else { return };
            *slot.current.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some((idx, Instant::now()));
            let out = catch_unwind(AssertUnwindSafe(|| process(&shared.files[idx], &shared.limits, &shared.budget)))
                .unwrap_or(Outcome::Skipped { reason: "worker_panic", detail: String::new(), sha256: None });
            *slot.current.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            if tx.send((idx, out)).is_err() {
                return;
            }
        }
    });
}

/// Run every file; results come back in input order. `progress` is called with the number finished.
pub fn run_all(files: Vec<FileStat>, limits: Limits, progress: &dyn Fn(usize, usize)) -> Vec<FileResult> {
    let total = files.len();
    // Largest first would starve small files behind huge ones; input order keeps neighbours together.
    let queue: VecDeque<usize> = (0..total).collect();
    let shared = Arc::new(Shared {
        files,
        queue: Mutex::new(queue),
        slots: Mutex::new(Vec::new()),
        budget: Budget::new(limits.memory_budget),
        limits,
    });
    let (tx, rx) = channel::<(usize, Outcome)>();
    for _ in 0..limits.threads.max(1) {
        spawn_worker(&shared, &tx);
    }
    let mut results: Vec<Option<Outcome>> = (0..total).map(|_| None).collect();
    let mut done = 0usize;
    let mut last_check = Instant::now();
    while done < total {
        if let Ok((idx, out)) = rx.recv_timeout(Duration::from_millis(500))
            && results[idx].is_none()
        {
            results[idx] = Some(out);
            done += 1;
            if done.is_multiple_of(250) || done == total {
                progress(done, total);
            }
        }
        if last_check.elapsed() < Duration::from_secs(2) {
            continue;
        }
        last_check = Instant::now();
        let slots = shared.slots.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        for slot in slots {
            let cur = *slot.current.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some((idx, started)) = cur
                && started.elapsed() > limits.hard
                && !slot.abandoned.swap(true, Ordering::SeqCst)
            {
                if results[idx].is_none() {
                    results[idx] = Some(Outcome::Skipped { reason: "timeout", detail: String::new(), sha256: None });
                    done += 1;
                }
                spawn_worker(&shared, &tx);
            }
        }
    }
    let files = shared.files.clone();
    files
        .into_iter()
        .zip(results)
        .map(|(stat, out)| FileResult {
            stat,
            outcome: out.unwrap_or(Outcome::Skipped { reason: "lost", detail: String::new(), sha256: None }),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vector() {
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn budget_allows_one_oversized_holder() {
        let b = Budget::new(10);
        let h = b.acquire(100);
        drop(h);
        let _a = b.acquire(4);
        let _c = b.acquire(5);
    }
}
