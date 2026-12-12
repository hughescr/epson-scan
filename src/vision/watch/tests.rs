//! The time limit with stand-in readers that block: no test waits for more
//! than a few hundred milliseconds of limits.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::{Deadline, MakeReader, PageRead, ReadKind, read_watched, read_watched_until};
use crate::vision::{Page, VisionError};

/// The limit of every read in these tests.
const LIMIT: Duration = Duration::from_millis(150);

/// An image's stand-in bytes: its name.
fn images(names: &[&str]) -> Vec<Vec<u8>> {
    names.iter().map(|n| n.as_bytes().to_vec()).collect()
}

/// A page whose width says which reader read it.
fn page(reader: usize) -> Page {
    Page {
        width: u32::try_from(reader).unwrap(),
        height: 1,
        lines: Vec::new(),
    }
}

/// What the stand-in readers share: how many were made, which reader read
/// which image, and the gate that blocked readers wait on.
struct Bench {
    made: AtomicUsize,
    /// `(reader, image)` for every read begun.
    reads: Mutex<Vec<(usize, Vec<u8>)>>,
    /// How many reads of the blocking image block (the rest answer).
    blocks_left: AtomicUsize,
    /// A blocked read waits on this until the test drops the sender (or
    /// sends): then it returns late.
    release: Mutex<Option<Receiver<()>>>,
    /// How long a read of the blocking image takes once it no longer blocks.
    retry_takes: Duration,
}

/// No count of abandoned workers (the process's count is for Vision only).
fn quiet() {}

fn watched(names: &[&str], workers: usize, make: &Arc<MakeReader>) -> super::Watched {
    read_watched(&images(names), workers, &|_| LIMIT, make, &quiet)
}

struct Stand {
    id: usize,
    bench: Arc<Bench>,
    blocking: Vec<u8>,
}

impl PageRead for Stand {
    fn read(&mut self, image: &[u8]) -> Result<Page, VisionError> {
        self.bench
            .reads
            .lock()
            .unwrap()
            .push((self.id, image.to_vec()));
        if image == self.blocking.as_slice()
            && self
                .bench
                .blocks_left
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                .is_ok()
        {
            // Stuck, as a Vision read in its semaphore wait; whoever holds
            // the gate's receiver first waits on it.
            let gate = self.bench.release.lock().unwrap().take();
            if let Some(gate) = gate {
                let _ = gate.recv();
            } else {
                std::thread::sleep(Duration::from_secs(1));
            }
        } else if image == self.blocking.as_slice() {
            std::thread::sleep(self.bench.retry_takes);
        }
        Ok(page(self.id))
    }
}

/// A bench whose reads of `blocking` block `blocks` times; the sender opens
/// the gate (dropping it does too).
fn bench(blocking: &str, blocks: usize) -> (Arc<Bench>, Arc<MakeReader>, Sender<()>) {
    bench_with(blocking, blocks, Duration::ZERO)
}

/// [`bench`], where a read of `blocking` that does not block takes
/// `retry_takes`.
fn bench_with(
    blocking: &str,
    blocks: usize,
    retry_takes: Duration,
) -> (Arc<Bench>, Arc<MakeReader>, Sender<()>) {
    let (open, gate) = mpsc::channel();
    let bench = Arc::new(Bench {
        made: AtomicUsize::new(0),
        reads: Mutex::new(Vec::new()),
        blocks_left: AtomicUsize::new(blocks),
        release: Mutex::new(Some(gate)),
        retry_takes,
    });
    let shared = Arc::clone(&bench);
    let blocking = blocking.as_bytes().to_vec();
    let make: Arc<MakeReader> = Arc::new(move || {
        let id = shared.made.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(Stand {
            id,
            bench: Arc::clone(&shared),
            blocking: blocking.clone(),
        }) as Box<dyn PageRead>)
    });
    (bench, make, open)
}

#[test]
fn a_stop_during_a_stuck_read_ends_the_wait_and_abandons_nothing() {
    // `b` blocks for good; the limit is long, so only the stop can end it.
    let (bench, make, open) = bench("b", 1);
    let noted = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let started = std::time::Instant::now();
    let watched = std::thread::scope(|scope| {
        scope.spawn(|| {
            // Once `b` is being read, stop.
            while !bench.reads.lock().unwrap().iter().any(|(_, i)| i == b"b") {
                std::thread::sleep(Duration::from_millis(5));
            }
            stop.store(true, Ordering::SeqCst);
        });
        read_watched_until(
            &images(&["a", "b", "c", "d"]),
            1,
            &|_| Duration::from_secs(60),
            &make,
            &|| {
                noted.fetch_add(1, Ordering::SeqCst);
            },
            Some(&stop),
        )
    });
    // Within about one slice of the stop, without a minute's limit.
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(watched.abandoned, 0);
    assert_eq!(noted.load(Ordering::SeqCst), 0);
    assert!(watched.pages[0].is_ok());
    // The stuck image and those never sent are not read, and none is a
    // timeout; `c` and `d` never reached a reader.
    for page in &watched.pages[1..] {
        assert!(matches!(page, Err(VisionError::Request(_))), "{page:?}");
    }
    let reads = bench.reads.lock().unwrap().clone();
    assert!(
        reads.iter().all(|(_, i)| i != b"c" && i != b"d"),
        "{reads:?}"
    );
    drop(open);
}

#[test]
fn a_stop_set_before_the_call_sends_nothing() {
    let (bench, make, open) = bench("none", 0);
    let stop = AtomicBool::new(true);
    let watched = read_watched_until(
        &images(&["a", "b"]),
        2,
        &|_| LIMIT,
        &make,
        &quiet,
        Some(&stop),
    );
    assert!(watched.pages.iter().all(Result::is_err));
    assert!(bench.reads.lock().unwrap().is_empty());
    drop(open);
}

#[test]
fn a_read_past_its_limit_is_made_again_on_a_fresh_reader() {
    let (bench, make, open) = bench("b", 1);
    let noted = AtomicUsize::new(0);
    let watched = read_watched(&images(&["a", "b", "c"]), 1, &|_| LIMIT, &make, &|| {
        noted.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(watched.abandoned, 1);
    assert_eq!(noted.load(Ordering::SeqCst), 1);
    let widths: Vec<u32> = watched
        .pages
        .iter()
        .map(|p| p.as_ref().unwrap().width)
        .collect();
    // Reader 0 read `a` and hung on `b`; `b` and `c` were read by reader 1.
    assert_eq!(widths, vec![0, 1, 1]);
    assert_eq!(bench.made.load(Ordering::SeqCst), 2);
    let reads = bench.reads.lock().unwrap().clone();
    // The stuck reader was never given another image.
    let by_zero: Vec<&[u8]> = reads
        .iter()
        .filter(|(id, _)| *id == 0)
        .map(|(_, i)| i.as_slice())
        .collect();
    assert_eq!(by_zero, vec![b"a".as_slice(), b"b".as_slice()]);
    drop(open);
}

#[test]
fn a_second_expiry_gives_the_timeout_and_the_other_pages_are_read() {
    let (bench, make, open) = bench("b", 2);
    let watched = watched(&["a", "b", "c", "d"], 2, &make);
    assert_eq!(watched.abandoned, 2);
    match &watched.pages[1] {
        Err(e @ VisionError::TimedOut { limit, read }) => {
            assert_eq!(*limit, LIMIT);
            assert_eq!(*read, ReadKind::Page);
            assert!(e.is_timeout());
            assert_eq!(
                e.to_string(),
                "Vision did not answer within 1 s (first read of the page; tried twice)"
            );
        }
        other => panic!("{other:?}"),
    }
    for k in [0, 2, 3] {
        assert!(watched.pages[k].is_ok(), "{k}: {:?}", watched.pages[k]);
    }
    // Two readers were abandoned, each after it hung on `b`, and neither read
    // anything after it.
    let reads = bench.reads.lock().unwrap().clone();
    let stuck: Vec<usize> = reads
        .iter()
        .filter(|(_, i)| i.as_slice() == b"b")
        .map(|(id, _)| *id)
        .collect();
    assert_eq!(stuck.len(), 2);
    for id in stuck {
        let last = reads.iter().rposition(|(r, _)| *r == id).unwrap();
        assert_eq!(reads[last].1, b"b".to_vec(), "reader {id} was used again");
    }
    drop(open);
}

#[test]
fn a_late_answer_of_an_abandoned_reader_is_not_used() {
    // The retry takes 100 ms (within its limit); the stuck read answers
    // 20 ms after its limit, while the retry still runs.
    let (bench, make, open) = bench_with("a", 1, Duration::from_millis(100));
    let gate = std::thread::spawn(move || {
        std::thread::sleep(LIMIT + Duration::from_millis(20));
        let _ = open.send(());
    });
    let watched = watched(&["a"], 1, &make);
    gate.join().unwrap();
    assert_eq!(watched.abandoned, 1);
    assert_eq!(watched.pages[0].as_ref().unwrap().width, 1);
    assert_eq!(bench.made.load(Ordering::SeqCst), 2);
}

#[test]
fn a_retry_never_goes_to_a_reader_that_already_read_something() {
    // Two workers: one reader reads `a` and is idle; the other hangs on `b`.
    // The retry of `b` goes to a third, new reader, not to the idle one.
    // Readers are told apart by what they read, not by their numbers: each
    // worker makes its reader on its own thread when its first image comes,
    // so the reader that hangs on `b` may well be made, and numbered, first.
    let (bench, make, open) = bench("b", 1);
    let watched = watched(&["a", "b"], 2, &make);
    let widths: Vec<usize> = watched
        .pages
        .iter()
        .map(|p| p.as_ref().unwrap().width as usize)
        .collect();
    let reads = bench.reads.lock().unwrap().clone();
    let read_by = |reader: usize| -> Vec<&[u8]> {
        reads
            .iter()
            .filter(|(id, _)| *id == reader)
            .map(|(_, image)| image.as_slice())
            .collect()
    };
    // The reader of `a` read nothing else, and the answer for `b` came from a
    // reader that had read nothing before it.
    assert_eq!(read_by(widths[0]), vec![b"a".as_slice()], "{reads:?}");
    assert_eq!(read_by(widths[1]), vec![b"b".as_slice()], "{reads:?}");
    // The reader that hung on `b` is neither of them.
    let hung = reads.iter().find(|(_, image)| image == b"b").unwrap().0;
    assert!(hung != widths[0] && hung != widths[1], "{reads:?}");
    assert_eq!(bench.made.load(Ordering::SeqCst), 3);
    drop(open);
}

#[test]
fn answers_that_came_in_time_are_taken_even_when_the_caller_was_late() {
    // Sending `c` holds the caller for twice the limit, while `a` and `b`
    // were answered at once: both answers are queued, both deadlines have
    // passed, and neither read is abandoned.
    let (_bench, make, _open) = bench("none", 0);
    let limit = |image: &[u8]| {
        if image == b"c" {
            std::thread::sleep(LIMIT * 2);
        }
        LIMIT
    };
    let watched = read_watched(&images(&["a", "b", "c"]), 3, &limit, &make, &quiet);
    assert_eq!(watched.abandoned, 0);
    assert!(watched.pages.iter().all(Result::is_ok));
}

#[test]
fn a_reader_that_panics_while_it_is_made_passes_the_panic_on_at_once() {
    let make: Arc<MakeReader> = Arc::new(|| panic!("no reader"));
    let started = std::time::Instant::now();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        watched(&["a", "b"], 2, &make)
    }));
    assert!(result.is_err());
    assert!(started.elapsed() < LIMIT, "no wait for a limit");
}

#[test]
fn reads_within_their_limit_abandon_nothing() {
    let (bench, make, _open) = bench("none", 0);
    let watched_now = watched(&["a", "b", "c", "d", "e"], 3, &make);
    assert_eq!(watched_now.abandoned, 0);
    assert!(watched_now.pages.iter().all(Result::is_ok));
    assert!(bench.made.load(Ordering::SeqCst) <= 3);
    assert!(watched(&[], 2, &make).pages.is_empty());
}

#[test]
fn a_reader_that_cannot_be_made_fails_its_images_without_waiting() {
    let make: Arc<MakeReader> = Arc::new(|| Err(VisionError::ModelDamaged("refused".to_owned())));
    let watched = watched(&["a", "b"], 2, &make);
    assert_eq!(watched.abandoned, 0);
    for p in &watched.pages {
        assert_eq!(p, &Err(VisionError::ModelDamaged("refused".to_owned())));
    }
}

#[test]
fn the_limit_grows_with_the_image() {
    let d = Deadline {
        base: Duration::from_secs(120),
        per_megapixel: Duration::from_secs(5),
    };
    // Not an image: the base alone.
    assert_eq!(d.for_image(b"not an image"), Duration::from_secs(120));
    let png = crate::imageio::GrayImage::new(1000, 2000, vec![255; 2_000_000])
        .unwrap()
        .png()
        .unwrap();
    assert_eq!(d.for_image(&png), Duration::from_secs(130));
}

#[test]
fn a_timeout_is_named_as_the_read_it_was() {
    let e = VisionError::TimedOut {
        limit: Duration::from_millis(161_600),
        read: ReadKind::Page,
    }
    .as_read(ReadKind::TurnedPage);
    assert_eq!(
        e.to_string(),
        "Vision did not answer within 162 s (re-read of the turned page; tried twice)"
    );
    assert_eq!(e.reveal().to_string(), e.to_string());
    assert_eq!(
        VisionError::EmptyInput.as_read(ReadKind::TurnedPage),
        VisionError::EmptyInput
    );
}
