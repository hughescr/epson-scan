//! The bounded pool of reader calls.
//!
//! One queue of [`Job`]s and a fixed number of worker threads serve every
//! reader call of a run, whatever its scope: the page calls are queued before
//! Vision has answered, and the block calls are queued page by page as their
//! crops are cut. The number of calls in flight at once therefore never
//! exceeds the worker count, for page and block calls together. Readers that
//! take whole-document batches (the local engines) are not served here but
//! by the batch lane ([`super::lane`]).
//!
//! The queue is closed when the producer has queued everything (or panics);
//! workers finish what is queued and exit.

use std::collections::VecDeque;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, ScopedJoinHandle};
use std::time::{Duration, Instant};

#[cfg(test)]
thread_local! {
    /// Test only: the worker number whose start fails.
    pub(crate) static FAIL_SPAWN_AT: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Start worker `n` on `scope`, failing (not panicking) when the system
/// cannot create the thread.
///
/// # Errors
/// The thread creation's error.
pub(super) fn spawn_worker<'scope, F, T>(
    scope: &'scope thread::Scope<'scope, '_>,
    n: usize,
    body: F,
) -> io::Result<ScopedJoinHandle<'scope, T>>
where
    F: FnOnce() -> T + Send + 'scope,
    T: Send + 'scope,
{
    #[cfg(test)]
    if FAIL_SPAWN_AT.with(std::cell::Cell::get) == Some(n) {
        return Err(io::Error::new(
            io::ErrorKind::WouldBlock,
            "test: thread creation refused",
        ));
    }
    let _ = n;
    thread::Builder::new().spawn_scoped(scope, body)
}

use super::ReadOutcome;
use crate::reader::sanitise::MAX_READING;
use crate::reader::{ReadError, Reader, Scope, media_type};

/// The image of one call.
pub(super) enum Payload<'a> {
    /// A page image as received from the scanner.
    Page(&'a [u8]),
    /// A block crop, shared by every reader that reads that block.
    Crop(Arc<Crop>),
    /// A whole page as shown upright, encoded once Vision has answered, for
    /// a page whose file is not shown as stored or that was turned
    /// ([`crate::orient`]); shared by every page reader of that page.
    Shown(Arc<Crop>),
}

impl Payload<'_> {
    pub(super) fn bytes(&self) -> &[u8] {
        match self {
            Self::Page(bytes) => bytes,
            Self::Crop(crop) | Self::Shown(crop) => &crop.bytes,
        }
    }

    /// Whether this is a page as shown upright ([`Payload::Shown`]).
    pub(super) fn is_shown(&self) -> bool {
        matches!(self, Self::Shown(_))
    }
}

/// The bytes of the block crops that are cut and not yet read, across the
/// pool's queue and the batch lane: the producer waits for room before it
/// queues another crop, so a long document never holds all its crops at
/// once. A crop counts from when it is queued until its last reader is done
/// with it (the [`Crop`] is dropped).
pub(super) struct CropBudget {
    limit: usize,
    used: Mutex<usize>,
    freed: Condvar,
}

impl CropBudget {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            limit,
            used: Mutex::new(0),
            freed: Condvar::new(),
        }
    }

    /// Take `n` bytes, waiting until they fit (a crop larger than the whole
    /// budget is let through when nothing else is held). Before each wait,
    /// `flush` is called once, so that crops held back for a batch go to
    /// their reader and can be freed.
    pub(super) fn take(&self, n: usize, mut flush: impl FnMut()) {
        let mut flushed = false;
        let mut used = self.used.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if *used == 0 || used.saturating_add(n) <= self.limit {
                *used = used.saturating_add(n);
                return;
            }
            if flushed {
                used = self
                    .freed
                    .wait(used)
                    .unwrap_or_else(PoisonError::into_inner);
            } else {
                drop(used);
                flush();
                flushed = true;
                used = self.used.lock().unwrap_or_else(PoisonError::into_inner);
            }
        }
    }

    /// Give `n` bytes back.
    fn give(&self, n: usize) {
        let mut used = self.used.lock().unwrap_or_else(PoisonError::into_inner);
        *used = used.saturating_sub(n);
        self.freed.notify_all();
    }

    /// Take `n` bytes as [`take`](Self::take) does, held until the returned
    /// [`Reservation`] is dropped: for working memory that is not a crop (a
    /// page being reshaped).
    pub(super) fn reserve(self: &Arc<Self>, n: usize, flush: impl FnMut()) -> Reservation {
        self.take(n, flush);
        Reservation {
            budget: Arc::clone(self),
            bytes: n,
        }
    }
}

/// Bytes of a [`CropBudget`] held for work in progress, given back on drop.
pub(super) struct Reservation {
    budget: Arc<CropBudget>,
    bytes: usize,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.budget.give(self.bytes);
    }
}

/// One block crop, counted in its [`CropBudget`] until it is dropped.
pub(super) struct Crop {
    bytes: Vec<u8>,
    budget: Arc<CropBudget>,
}

impl Crop {
    /// A crop whose bytes were already taken from `budget`.
    pub(super) fn new(bytes: Vec<u8>, budget: &Arc<CropBudget>) -> Self {
        Self {
            bytes,
            budget: Arc::clone(budget),
        }
    }
}

impl Drop for Crop {
    fn drop(&mut self) {
        self.budget.give(self.bytes.len());
    }
}

/// One reader call to make.
pub(super) struct Job<'a> {
    /// The page the call belongs to.
    pub page: usize,
    /// The reader's position in the reader list.
    pub reader: usize,
    /// The layout block of a block call.
    pub block: Option<usize>,
    /// What to send.
    pub image: Payload<'a>,
}

/// One finished call, with the page and reader it belongs to.
pub(super) struct Done {
    pub page: usize,
    pub reader: usize,
    pub outcome: ReadOutcome,
    /// Whether the call read the page as shown upright ([`Payload::Shown`]):
    /// a page that was turned after its readers got the file as scanned
    /// keeps only these readings of the whole page.
    pub shown: bool,
}

struct State<'a> {
    jobs: VecDeque<Job<'a>>,
    closed: bool,
}

/// A queue of jobs that workers wait on until it is closed and empty.
pub(super) struct Queue<'a> {
    state: Mutex<State<'a>>,
    ready: Condvar,
}

/// A poisoned lock is still a usable lock here: the state is a plain queue
/// that no panic leaves half-updated.
fn lock<'m, 'a>(state: &'m Mutex<State<'a>>) -> MutexGuard<'m, State<'a>> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<'a> Queue<'a> {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(State {
                jobs: VecDeque::new(),
                closed: false,
            }),
            ready: Condvar::new(),
        }
    }

    /// Queue a job for the next free worker.
    pub fn push(&self, job: Job<'a>) {
        lock(&self.state).jobs.push_back(job);
        self.ready.notify_one();
    }

    /// No more jobs will come: workers exit once the queue is empty.
    pub fn close(&self) {
        lock(&self.state).closed = true;
        self.ready.notify_all();
    }

    /// The next job, waiting for one if the queue is open and empty; `None`
    /// once it is closed and empty.
    fn next(&self) -> Option<Job<'a>> {
        let mut state = lock(&self.state);
        loop {
            if let Some(job) = state.jobs.pop_front() {
                return Some(job);
            }
            if state.closed {
                return None;
            }
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// The body of one worker thread: make calls until the queue is closed
    /// and empty. `t0` is the start of the run, for the calls' start times.
    pub fn work(&self, readers: &[Box<dyn Reader>], t0: Instant) -> Vec<Done> {
        let mut done = Vec::new();
        while let Some(job) = self.next() {
            let Some(reader) = readers.get(job.reader) else {
                continue;
            };
            let started = t0.elapsed();
            let mut outcome = read_once(reader.as_ref(), job.reader, job.image.bytes());
            outcome.block = job.block;
            outcome.started = started;
            done.push(Done {
                page: job.page,
                reader: job.reader,
                outcome,
                shown: job.image.is_shown(),
            });
        }
        done
    }
}

/// Closes the queue when dropped, so that a producer that panics cannot leave
/// workers waiting for jobs forever.
pub(super) struct CloseOnDrop<'q, 'a>(pub &'q Queue<'a>);

impl Drop for CloseOnDrop<'_, '_> {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// How the run's reader calls ended, as a [`Latch`] tells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LaneEnd {
    /// Every reader call of the run returned and the run goes on;
    /// `stopped`: the run's stop flag was set by then.
    Drained { stopped: bool },
    /// The run is unwinding (a panic before every reader call was joined):
    /// nothing more may be read for it.
    Cancelled,
}

/// A gate that opens once, with how the readers ended, and then stays open:
/// a thread waits on it until another opens it. The first opening counts.
#[derive(Default)]
pub(super) struct Latch {
    end: Mutex<Option<LaneEnd>>,
    opened: Condvar,
    /// Threads waiting in [`Latch::wait`] (for tests' rendezvous).
    waiting: Mutex<usize>,
    arrived: Condvar,
}

impl Latch {
    /// Open the gate with `end`, unless it is already open: every waiter goes
    /// on, and no later wait waits.
    pub(super) fn open(&self, end: LaneEnd) {
        self.end
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_or_insert(end);
        self.opened.notify_all();
    }

    /// How the readers ended, if the gate is open.
    pub(super) fn peek(&self) -> Option<LaneEnd> {
        *self.end.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wait until the gate is open; how the readers ended.
    pub(super) fn wait(&self) -> LaneEnd {
        let mut end = self.end.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(end) = *end {
            return end;
        }
        *self.waiting.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        self.arrived.notify_all();
        let end = loop {
            if let Some(end) = *end {
                break end;
            }
            end = self
                .opened
                .wait(end)
                .unwrap_or_else(PoisonError::into_inner);
        };
        *self.waiting.lock().unwrap_or_else(PoisonError::into_inner) -= 1;
        end
    }

    /// Wait (at most `limit`) until a thread waits on the closed gate: the
    /// test's rendezvous with a thread that must stop at it. `false` if none
    /// came in time.
    #[cfg(test)]
    pub(super) fn wait_for_a_waiter(&self, limit: Duration) -> bool {
        let waiting = self.waiting.lock().unwrap_or_else(PoisonError::into_inner);
        let (waiting, _) = self
            .arrived
            .wait_timeout_while(waiting, limit, |n| *n == 0)
            .unwrap_or_else(PoisonError::into_inner);
        *waiting > 0
    }
}

/// Opens the latch as [`LaneEnd::Cancelled`] when dropped, unless it was
/// opened before: a run that unwinds cannot leave a thread waiting on it
/// forever, and that thread learns that the run is not going on.
pub(super) struct CancelOnDrop<'l>(pub &'l Latch);

impl Drop for CancelOnDrop<'_> {
    fn drop(&mut self) {
        self.0.open(LaneEnd::Cancelled);
    }
}

/// The label of `readers[index]`, under the same panic isolation as its
/// calls. A reader whose `name()` panics gets a label that says so and names
/// its position, so the run goes on and the summary shows which one it was.
pub(super) fn safe_name(reader: &dyn Reader, index: usize) -> String {
    catch_unwind(AssertUnwindSafe(|| reader.name().to_owned()))
        .unwrap_or_else(|_| format!("reader {} (name() panicked)", index + 1))
}

/// The scope of a reader, with a panic in `scope()` taken as a page reader.
pub(super) fn safe_scope(reader: &dyn Reader) -> Scope {
    catch_unwind(AssertUnwindSafe(|| reader.scope())).unwrap_or(Scope::Page)
}

/// One timed call, with a panic turned into an error.
fn read_once(reader: &dyn Reader, index: usize, image: &[u8]) -> ReadOutcome {
    let started = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(|| reader.read(image, media_type(image))))
        .unwrap_or(Err(ReadError::Panicked))
        // A reading this long is a model that ran away, not a transcription;
        // it is a failed call, whatever the reader thought of it.
        .and_then(|text| {
            if text.len() > MAX_READING {
                Err(ReadError::TooLarge(MAX_READING as u64))
            } else {
                Ok(text)
            }
        });
    ReadOutcome {
        reader: safe_name(reader, index),
        block: None,
        started: Duration::ZERO,
        elapsed: started.elapsed(),
        result,
    }
}
