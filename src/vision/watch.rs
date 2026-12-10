//! A time limit on every Vision read.
//!
//! A Vision request can hang: the reading thread waits on a semaphore inside
//! `VNRequest performInContext` and uses no CPU, for as long as the process
//! lives (seen in 3 of about 80 runs; DESIGN.md "Vision read time limit").
//! Nothing can end that wait from outside, and a thread cannot be killed. So
//! every read runs on a worker thread that is never joined: the caller waits
//! for its answer at most [`Deadline::for_image`]. When the limit passes, the
//! worker and its recogniser are abandoned (its job channel is dropped, so it
//! is never given another image; if Vision ever answers, the answer is thrown
//! away and the thread ends) and the image is read once more on a new worker
//! with a new recogniser. A second expiry gives [`VisionError::TimedOut`] for
//! that image. Every worker abandoned by Vision reads is counted for the
//! process ([`abandoned`]): a program that lives on (the daemon) restarts
//! itself afterwards, so that no stuck thread and the memory it holds stay.

use std::any::Any;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use objc2::rc::autoreleasepool;

use super::{Page, VisionError};
use crate::imageio::ImageHeader;

/// The default of the configurable part of the limit, in seconds
/// (`vision_timeout_seconds`, `--vision-timeout`): a read of a page takes
/// about 0.2 s, and the first read in a process after Vision compiled its
/// model up to 120 s.
pub const DEFAULT_TIMEOUT_SECONDS: u64 = 120;
/// The least value of the configurable part.
pub const MIN_TIMEOUT_SECONDS: u64 = 10;
/// The largest value of the configurable part.
pub const MAX_TIMEOUT_SECONDS: u64 = 3600;
/// What each megapixel of the image adds to the limit: a 300 dpi letter
/// page (8.4 megapixels) gets 42 s more, about 200 times its measured read.
pub const PER_MEGAPIXEL: Duration = Duration::from_secs(5);

/// The exit status of a one-shot command (`scand process`, `scand scan`)
/// whose Vision read did not answer within its limit, twice.
pub const EXIT_VISION_TIMEOUT: u8 = 8;

/// How many reads a call makes before giving up: the first, and one retry on
/// a new recogniser.
const TRIES: u8 = 2;

/// The process's configured part of the limit, in seconds.
static TIMEOUT_SECONDS: AtomicU64 = AtomicU64::new(DEFAULT_TIMEOUT_SECONDS);
/// Workers abandoned by this process's Vision reads.
static ABANDONED: AtomicUsize = AtomicUsize::new(0);

/// Set the configurable part of the limit for every later read of this
/// process ([`super::recognize_pages`]); clamped to
/// [`MIN_TIMEOUT_SECONDS`]..=[`MAX_TIMEOUT_SECONDS`].
pub fn set_timeout_seconds(seconds: u64) {
    TIMEOUT_SECONDS.store(
        seconds.clamp(MIN_TIMEOUT_SECONDS, MAX_TIMEOUT_SECONDS),
        Ordering::Relaxed,
    );
}

/// The limit this process applies to its reads.
#[must_use]
pub fn deadline() -> Deadline {
    Deadline {
        base: Duration::from_secs(TIMEOUT_SECONDS.load(Ordering::Relaxed)),
        per_megapixel: PER_MEGAPIXEL,
    }
}

/// How many Vision workers this process abandoned (each may still be stuck
/// inside Vision).
#[must_use]
pub fn abandoned() -> usize {
    ABANDONED.load(Ordering::SeqCst)
}

/// Count one abandoned Vision worker for the process (the `note` of
/// [`read_watched`] for Vision's own reads).
pub(super) fn count_abandoned() {
    ABANDONED.fetch_add(1, Ordering::SeqCst);
}

/// The time limit of one read: `base` plus `per_megapixel` for each
/// megapixel of the image as its header gives it (nothing for bytes whose
/// header cannot be read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Deadline {
    pub base: Duration,
    pub per_megapixel: Duration,
}

impl Deadline {
    /// The limit for reading `image`.
    #[must_use]
    pub fn for_image(&self, image: &[u8]) -> Duration {
        let pixels = ImageHeader::read(image).map_or(0, |h| {
            u64::from(h.width).saturating_mul(u64::from(h.height))
        });
        #[allow(clippy::cast_precision_loss)]
        let megapixels = pixels as f64 / 1e6;
        self.base + self.per_megapixel.mul_f64(megapixels)
    }
}

/// Which read of a page a limit was passed on (named in the error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadKind {
    /// The first read of a page.
    Page,
    /// The read of a page with little text, turned by 180° (orientation).
    UpsideDownProbe,
    /// The read of a page turned upright (orientation).
    TurnedPage,
    /// The read that confirms a blank side (`scand scan`).
    BlankCheck,
    /// A crop's read by the missed-words stage.
    MissedCrop,
}

impl ReadKind {
    /// The read's name in messages.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Page => "first read of the page",
            Self::UpsideDownProbe => "upside-down probe of the page",
            Self::TurnedPage => "re-read of the turned page",
            Self::BlankCheck => "blank-side check",
            Self::MissedCrop => "crop re-read of the missed-words stage",
        }
    }
}

/// A reader of one image at a time, used on one thread: Vision's
/// [`super::TextRecognizer`], or a test's stand-in.
pub trait PageRead {
    /// Read one encoded image.
    ///
    /// # Errors
    /// As [`super::TextRecognizer::recognize`].
    fn read(&mut self, image: &[u8]) -> Result<Page, VisionError>;
}

impl PageRead for super::TextRecognizer {
    fn read(&mut self, image: &[u8]) -> Result<Page, VisionError> {
        self.recognize(image)
    }
}

/// Makes the reader of a new worker, on that worker's thread.
pub type MakeReader = dyn Fn() -> Result<Box<dyn PageRead>, VisionError> + Send + Sync;

/// The results of [`read_watched`].
#[derive(Debug)]
pub struct Watched {
    /// One result per image, in order.
    pub pages: Vec<Result<Page, VisionError>>,
    /// Workers this call abandoned.
    pub abandoned: usize,
}

/// What a worker sends back: its id, the image's index, and the result (or
/// the payload of a panic in the reader or in making it).
type Answer = (
    usize,
    usize,
    Result<Result<Page, VisionError>, Box<dyn Any + Send>>,
);

/// A live worker: its id, its job channel, and the read it is doing. Its
/// thread is never joined: dropping the worker closes the channel, and the
/// thread ends after its current read, if that ever ends.
struct Worker {
    id: usize,
    jobs: Sender<(usize, Vec<u8>)>,
    busy: Option<Busy>,
}

struct Busy {
    index: usize,
    until: Instant,
    limit: Duration,
}

/// Start a worker. Its reader is made on its own thread when the first image
/// arrives (inside the read's time limit and its panic catch), and it reads
/// the images it is sent until its job channel is dropped or a panic.
fn spawn(id: usize, make: &Arc<MakeReader>, answers: &Sender<Answer>) -> std::io::Result<Worker> {
    let (jobs, inbox) = mpsc::channel::<(usize, Vec<u8>)>();
    let make = Arc::clone(make);
    let answers = answers.clone();
    thread::Builder::new()
        .name(format!("vision-read-{id}"))
        .spawn(move || {
            autoreleasepool(|_| {
                let mut reader: Option<Result<Box<dyn PageRead>, VisionError>> = None;
                while let Ok((index, image)) = inbox.recv() {
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        match reader.get_or_insert_with(|| make()) {
                            Ok(r) => r.read(&image),
                            Err(e) => Err(e.clone()),
                        }
                    }));
                    drop(image);
                    let panicked = result.is_err();
                    if answers.send((id, index, result)).is_err() || panicked {
                        break;
                    }
                }
            });
        })?;
    Ok(Worker {
        id,
        jobs,
        busy: None,
    })
}

/// The state of one [`read_watched`] call.
struct Pool<'a, B> {
    images: &'a [B],
    limit: &'a dyn Fn(&[u8]) -> Duration,
    make: &'a Arc<MakeReader>,
    note: &'a dyn Fn(),
    answers: Sender<Answer>,
    live: Vec<Worker>,
    next_id: usize,
    wanted: usize,
    /// The images still to send, retries first.
    queue: VecDeque<usize>,
    /// Expiries per image.
    tries: Vec<u8>,
    pages: Vec<Option<Result<Page, VisionError>>>,
    left: usize,
    abandoned: usize,
}

impl<B: AsRef<[u8]>> Pool<'_, B> {
    fn finish(&mut self, index: usize, result: Result<Page, VisionError>) {
        self.pages[index] = Some(result);
        self.left -= 1;
    }

    /// The worker that reads `index` next: an idle one, or for a retry
    /// always a new one (an idle worker is let go to make room); `None`
    /// when every worker is busy. An image that cannot get one is finished
    /// with the error.
    fn worker_for(&mut self, index: usize) -> Result<Option<usize>, VisionError> {
        let idle = self.live.iter().position(|w| w.busy.is_none());
        let retry = self.tries[index] > 0;
        if !retry && let Some(slot) = idle {
            return Ok(Some(slot));
        }
        if self.live.len() >= self.wanted {
            match idle {
                // Its thread ends when its job channel goes.
                Some(slot) if retry => drop(self.live.remove(slot)),
                _ => return Ok(None),
            }
        }
        match spawn(self.next_id, self.make, &self.answers) {
            Ok(worker) => {
                self.next_id += 1;
                self.live.push(worker);
                Ok(Some(self.live.len() - 1))
            }
            Err(e) => Err(VisionError::Request(format!(
                "a Vision worker thread could not start: {e}"
            ))),
        }
    }

    /// Send queued images to workers while there are workers for them.
    fn dispatch(&mut self) {
        while let Some(&index) = self.queue.front() {
            let slot = match self.worker_for(index) {
                Ok(Some(slot)) => slot,
                Ok(None) => break,
                Err(e) => {
                    self.queue.pop_front();
                    self.finish(index, Err(e));
                    continue;
                }
            };
            self.queue.pop_front();
            let image = self.images[index].as_ref();
            let limit = (self.limit)(image);
            if self.live[slot].jobs.send((index, image.to_vec())).is_err() {
                // The worker's thread is gone (it cannot be, short of a bug).
                self.live.remove(slot);
                self.finish(
                    index,
                    Err(VisionError::Request(
                        "a Vision worker ended unexpectedly".to_owned(),
                    )),
                );
                continue;
            }
            self.live[slot].busy = Some(Busy {
                index,
                until: Instant::now() + limit,
                limit,
            });
        }
    }

    /// Take an answer: a late one of an abandoned worker is not used. A
    /// panic is passed on, after every worker still reading is counted as
    /// abandoned (its thread is left as it is).
    fn take(&mut self, (id, index, result): Answer) {
        let Some(worker) = self.live.iter_mut().find(|w| w.id == id) else {
            return;
        };
        if worker.busy.as_ref().is_none_or(|b| b.index != index) {
            return;
        }
        worker.busy = None;
        match result {
            Ok(result) => self.finish(index, result),
            Err(panic) => {
                for _ in self.live.iter().filter(|w| w.busy.is_some()) {
                    (self.note)();
                }
                std::panic::resume_unwind(panic);
            }
        }
    }

    /// Every read past its limit: its worker is abandoned (dropping its job
    /// channel is all; the thread is never joined), and its image is queued
    /// to be read again on a new worker, or given [`VisionError::TimedOut`]
    /// after [`TRIES`] expiries.
    fn abandon_expired(&mut self) {
        let now = Instant::now();
        let mut k = 0;
        while k < self.live.len() {
            let expired = self.live[k].busy.as_ref().filter(|b| b.until <= now);
            let Some(&Busy { index, limit, .. }) = expired else {
                k += 1;
                continue;
            };
            drop(self.live.remove(k));
            self.abandoned += 1;
            (self.note)();
            self.tries[index] += 1;
            if self.tries[index] < TRIES {
                self.queue.push_front(index);
            } else {
                self.finish(
                    index,
                    Err(VisionError::TimedOut {
                        limit,
                        read: ReadKind::Page,
                    }),
                );
            }
        }
    }

    /// Wait for answers until the soonest deadline (with a stop flag, at
    /// most [`STOP_SLICE`]), take every answer that has arrived by then (so
    /// that none that came in time is expired), then, unless the stop flag
    /// is set, abandon the reads past their limits. `false` when nothing is
    /// in flight.
    fn wait(&mut self, inbox: &Receiver<Answer>, stop: Option<&AtomicBool>) -> bool {
        let Some(soonest) = self
            .live
            .iter()
            .filter_map(|w| w.busy.as_ref().map(|b| b.until))
            .min()
        else {
            return false;
        };
        let mut left = soonest.saturating_duration_since(Instant::now());
        if stop.is_some() {
            left = left.min(STOP_SLICE);
        }
        if let Ok(answer) = inbox.recv_timeout(left) {
            self.take(answer);
        }
        while let Ok(answer) = inbox.try_recv() {
            self.take(answer);
        }
        if !stopping(stop) {
            self.abandon_expired();
        }
        true
    }

    /// Give up every image not read yet, for a stop: its result says so,
    /// and the workers still reading are let go (their channels dropped)
    /// without being counted as abandoned: a stop is not a hung read, and the
    /// program that asked for it ends soon.
    fn stop(&mut self) {
        self.live.clear();
        for index in 0..self.pages.len() {
            if self.pages[index].is_none() {
                self.finish(index, Err(stopped()));
            }
        }
    }
}

/// How often a watched read under a stop flag looks at the flag: the
/// longest a stop waits for a Vision read in flight.
pub const STOP_SLICE: Duration = Duration::from_millis(100);

/// The result of an image not read because of a stop.
fn stopped() -> VisionError {
    VisionError::Request("not read: the run was stopped".to_owned())
}

fn stopping(stop: Option<&AtomicBool>) -> bool {
    stop.is_some_and(|s| s.load(Ordering::SeqCst))
}

/// Read `images` on at most `workers` threads (at least 1, at most one per
/// image), each with its own reader from `make`, waiting for each read at
/// most `limit` of its image. A read past its limit abandons its worker
/// (`note` is called once for each) and is made once more on a new worker
/// with a new reader; a second expiry is [`VisionError::TimedOut`]
/// ([`ReadKind::Page`]). One image failing does not affect the others. Each
/// image is copied to its worker when it is sent (at most `workers` copies
/// at once): a worker that is abandoned keeps its copy. No worker thread is
/// joined: those that answered end once this returns.
///
/// # Panics
/// When a reader, or making one, panics (a bug): the panic is passed on,
/// after `note` was called for each worker still reading.
pub fn read_watched<B: AsRef<[u8]>>(
    images: &[B],
    workers: usize,
    limit: &dyn Fn(&[u8]) -> Duration,
    make: &Arc<MakeReader>,
    note: &dyn Fn(),
) -> Watched {
    read_watched_until(images, workers, limit, make, note, None)
}

/// [`read_watched`] under a stop flag: once `stop` is set no image is sent
/// to a worker, the wait for the reads in flight ends within
/// [`STOP_SLICE`], no read is abandoned or counted for passing its limit
/// after that, and every image not read gets an error
/// ([`VisionError::Request`]); a caller that sees the flag uses none of the
/// results. The workers still reading are let go uncounted.
///
/// # Panics
/// As [`read_watched`].
pub fn read_watched_until<B: AsRef<[u8]>>(
    images: &[B],
    workers: usize,
    limit: &dyn Fn(&[u8]) -> Duration,
    make: &Arc<MakeReader>,
    note: &dyn Fn(),
    stop: Option<&AtomicBool>,
) -> Watched {
    let count = images.len();
    let (answers, inbox) = mpsc::channel::<Answer>();
    let mut pool = Pool {
        images,
        limit,
        make,
        note,
        answers,
        live: Vec::new(),
        next_id: 0,
        wanted: workers.clamp(1, count.max(1)),
        queue: (0..count).collect(),
        tries: vec![0; count],
        pages: images.iter().map(|_| None).collect(),
        left: count,
        abandoned: 0,
    };
    while pool.left > 0 {
        if stopping(stop) {
            pool.stop();
            break;
        }
        pool.dispatch();
        if pool.left == 0 || !pool.wait(&inbox, stop) {
            // Done, or nothing in flight and nothing could be sent (each
            // such image already has its error).
            break;
        }
    }
    Watched {
        pages: pool
            .pages
            .into_iter()
            .map(|p| p.unwrap_or_else(|| Err(VisionError::Request("no result".to_owned()))))
            .collect(),
        abandoned: pool.abandoned,
    }
}

#[cfg(test)]
mod tests;
