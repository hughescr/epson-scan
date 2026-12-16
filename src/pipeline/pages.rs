//! The page step for the batch readers that ask for reshaped pages
//! ([`Reader::page_policy`]; `engine:ovis` with `--ovis-compact` or
//! `--ovis-glyph-px`).
//!
//! The reshaping needs Vision's words, so these readers' pages are not queued
//! before Vision answers, as the other page readers' are: once Vision has
//! answered, the pages are reshaped one batch of the reader's size at a time
//! ([`compact`]; a few pages at once on threads of their own, because the
//! pool serves the readers that are not batch readers and may have no
//! threads), and each batch is handed to the batch lane as soon as it is
//! ready, so the reader's first batch is read while the next is reshaped. The
//! step runs beside the cutting of the other readers' blocks, not before it.
//!
//! A page is decoded as 8-bit colour, so before it is decoded its working
//! bytes (read from the image's header) are reserved from the run's crop
//! budget and held until it is reshaped: the pages in flight are bounded by
//! bytes, not by the thread count. A page is reshaped upright: it is decoded
//! from its bytes as the cutter decodes them, which carry the page's turn in
//! their orientation tag ([`crate::orient`]), so Vision's words and the
//! pixels are in one frame. A page whose estimate passes
//! [`compact::MAX_WORKING_BYTES`] and one whose header cannot be read are
//! sent without a decode. A reshaped page is then held in the budget like a
//! block crop. A page that is not reshaped (Vision failed on it, the policy
//! found nothing safe to do, or the page could not be decoded or encoded) is
//! sent exactly as the other page readers get it (its file, or the page as
//! shown when its file is not shown as stored or it was turned); what was
//! done to each page is noted for its summary. A page Vision found no word
//! on is not sent at all ([`super::Run::wordless`]).
//!
//! Once the run's stop flag is set no further page is started: a page that
//! was not started is handed to the lane as its file, which fails it as
//! stopped without reading it, and has no note.
//!
//! The reading of a page is plain text that is aligned to Vision's words by
//! their order alone, so nothing of the reshaping needs to be mapped back.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;

use super::compact::{self, Outcome, Reason};
use super::crop::Cutter;
use super::pool::{Crop, CropBudget, Done, Payload, Reservation};
use super::{LaneFeed, PageInput, PageNotes, Run, lane, page_failed, page_payload};
use crate::reader::PagePolicy;
use crate::vision::{self, VisionError};

/// The most pages reshaped at once, whatever the budget would allow.
const MAX_THREADS: usize = 4;

/// The most pages reshaped in one group: a group's finished pages are held
/// until the whole group is done and only then counted in the crop budget,
/// so this bounds that uncounted memory (the reader's batch can be larger;
/// the lane feed fills it from several groups).
const MAX_GROUP: usize = 8;

/// One page after the policy: its new image, if it has one, and what was done.
struct Reshaped {
    bytes: Option<Vec<u8>>,
    outcome: Outcome,
}

impl Reshaped {
    /// A page sent as scanned, for `reason`.
    fn as_scanned(reason: Reason) -> Self {
        Self {
            bytes: None,
            outcome: Outcome::AsScanned(reason),
        }
    }
}

/// What the page's header says before it is decoded: the working bytes to
/// reserve for it, or the page's outcome if it is not to be decoded.
fn precheck(image: &[u8], cutter: &dyn Cutter) -> Result<usize, Reshaped> {
    let header = match catch_unwind(AssertUnwindSafe(|| cutter.page_header(image))) {
        Ok(Ok(Some(header))) => header,
        // A cutter that does not say: no reservation.
        Ok(Ok(None)) => return Ok(0),
        _ => return Err(Reshaped::as_scanned(Reason::Failed)),
    };
    let bytes = header.working_bytes();
    if bytes > compact::MAX_WORKING_BYTES {
        return Err(Reshaped::as_scanned(Reason::TooLarge {
            mebibytes: bytes / (1024 * 1024),
        }));
    }
    Ok(usize::try_from(bytes).unwrap_or(usize::MAX))
}

/// Reshape one page: `None` for `vision` (Vision gave no reading) leaves it
/// as scanned. A cutter that fails or panics leaves it as scanned too.
fn reshape_one(
    image: &[u8],
    vision: Option<&vision::Page>,
    policy: &PagePolicy,
    cutter: &dyn Cutter,
) -> Reshaped {
    let Some(vision) = vision else {
        return Reshaped::as_scanned(Reason::NoVision);
    };
    let mut planned = None;
    let result = catch_unwind(AssertUnwindSafe(|| {
        cutter.reshape_page(
            image,
            &mut |pixels| match compact::plan(pixels, vision, policy) {
                Ok(plan) => {
                    planned = Some(Outcome::Reshaped(plan.report));
                    Some(plan.shape)
                }
                Err(reason) => {
                    planned = Some(Outcome::AsScanned(reason));
                    None
                }
            },
        )
    }));
    match (result, planned) {
        (Ok(Ok(Some(bytes))), Some(outcome @ Outcome::Reshaped(_))) => Reshaped {
            bytes: Some(bytes),
            outcome,
        },
        (Ok(Ok(None)), Some(outcome)) => Reshaped {
            bytes: None,
            outcome,
        },
        _ => Reshaped::as_scanned(Reason::Failed),
    }
}

/// What a group of pages is reshaped with.
struct Group<'g> {
    /// The page numbers, in order.
    pages: &'g [usize],
    /// Every page's bytes as the cutter decodes them (upright).
    images: &'g [&'g [u8]],
    recognized: &'g [Result<vision::Page, VisionError>],
    policy: &'g PagePolicy,
    cutter: &'g dyn Cutter,
    /// Where the pages' working bytes are reserved.
    budget: &'g Arc<CropBudget>,
    /// The most pages reshaped at once.
    threads: usize,
    stop: Option<&'g AtomicBool>,
}

impl Group<'_> {
    fn stopped(&self) -> bool {
        self.stop.is_some_and(|s| s.load(Ordering::SeqCst))
    }

    /// Reshape the page at position `n` of the group.
    fn reshape(&self, n: usize) -> Reshaped {
        let page = self.pages[n];
        let vision = self.recognized.get(page).and_then(|r| r.as_ref().ok());
        reshape_one(self.images[page], vision, self.policy, self.cutter)
    }

    /// Reshape the pages, at most `threads` at once and as many as their
    /// working bytes fit in the budget (`flush` is called before the
    /// producer waits for room, so that what is held back is read and freed),
    /// and return the results in the group's order. A page not started
    /// because the run was stopped has `None`.
    fn run(&self, flush: &mut dyn FnMut()) -> Vec<Option<Reshaped>> {
        let slots: Vec<Mutex<Option<Reshaped>>> =
            self.pages.iter().map(|_| Mutex::new(None)).collect();
        let put = |n: usize, reshaped: Reshaped| {
            *slots[n].lock().unwrap_or_else(PoisonError::into_inner) = Some(reshaped);
        };
        let (send, receive) = mpsc::channel::<(usize, Reservation)>();
        let receive = Mutex::new(receive);
        let work = || {
            loop {
                let job = receive
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .recv();
                let Ok((n, reservation)) = job else {
                    break;
                };
                if !self.stopped() {
                    put(n, self.reshape(n));
                }
                drop(reservation);
            }
        };
        thread::scope(|scope| {
            let mut started = 0;
            for _ in 0..self.threads.min(self.pages.len()) {
                // A thread that cannot start leaves its share to the others.
                if thread::Builder::new().spawn_scoped(scope, work).is_err() {
                    break;
                }
                started += 1;
            }
            // This thread reserves each page's bytes, in order, and hands
            // the page to a worker: the workers never wait for the budget,
            // so what they hold is always freed.
            for (n, &page) in self.pages.iter().enumerate() {
                if self.stopped() {
                    break;
                }
                let bytes = match precheck(self.images[page], self.cutter) {
                    Ok(bytes) => bytes,
                    Err(reshaped) => {
                        put(n, reshaped);
                        continue;
                    }
                };
                let reservation = self.budget.reserve(bytes, &mut *flush);
                if started == 0 {
                    put(n, self.reshape(n));
                } else if send.send((n, reservation)).is_err() {
                    break;
                }
            }
            drop(send);
        });
        slots
            .into_iter()
            .map(|slot| slot.into_inner().unwrap_or_else(PoisonError::into_inner))
            .collect()
    }
}

/// A page reader that wants its pages reshaped: its position, its safe name
/// (for the summary) and its policy.
pub(super) type Policed = (usize, String, PagePolicy);

/// Queue every page for each of the page readers `policed`, reshaped as its
/// policy asks, in groups of at most [`MAX_GROUP`] pages, sent in batches of
/// the reader's size. A page is reshaped upright
/// (from its bytes as the cutter decodes them); one that is not reshaped is
/// sent as the other page readers get it ([`super::page_payload`]: its file,
/// or the page as shown), and one not started because the run was stopped
/// is queued as its file. What was done goes to the page's `notes`. Returns
/// the failed calls of pages that could not be made as shown.
pub(super) fn queue_reshaped_pages<'a, B: AsRef<[u8]> + Sync>(
    images: &'a [B],
    recognized: &[Result<vision::Page, VisionError>],
    policed: &[Policed],
    run: &Run<'_, 'a>,
    feed: &mut LaneFeed<'a, '_>,
    stop: Option<&AtomicBool>,
    notes: &mut [PageNotes],
) -> Vec<Done> {
    let threads = run.options.workers.clamp(1, MAX_THREADS);
    // A page Vision found no word on is not sent ([`Run::wordless`]).
    let pages: Vec<usize> = (0..images.len()).filter(|&p| !run.wordless(p)).collect();
    let mut failed = Vec::new();
    for &(reader, ref name, policy) in policed {
        for group in pages.chunks(feed.limit(reader).min(MAX_GROUP)) {
            let reshaped = Group {
                pages: group,
                images: run.bytes,
                recognized,
                policy: &policy,
                cutter: run.cutter,
                budget: run.budget,
                threads,
                stop,
            }
            .run(&mut || feed.flush());
            let mut reshaped = reshaped.into_iter();
            for &page in group {
                let (image, detail) = match reshaped.next().flatten() {
                    Some(Reshaped {
                        bytes: Some(bytes),
                        outcome,
                    }) => {
                        run.budget.take(bytes.len(), || feed.flush());
                        (
                            Payload::Crop(Arc::new(Crop::new(bytes, run.budget))),
                            Some(outcome),
                        )
                    }
                    Some(Reshaped {
                        bytes: None,
                        outcome,
                    }) => {
                        let payload =
                            page_payload(page, images[page].as_ref(), run, &mut || feed.flush());
                        match payload {
                            Ok(payload) => (payload, Some(outcome)),
                            Err(message) => {
                                failed.push(page_failed(page, reader, name, run.t0, &message));
                                continue;
                            }
                        }
                    }
                    None => (Payload::Page(images[page].as_ref()), None),
                };
                if let Some(outcome) = detail {
                    notes[page].inputs.push(PageInput {
                        reader: name.clone(),
                        detail: outcome.to_string(),
                    });
                }
                feed.push(
                    reader,
                    lane::Item {
                        page,
                        block: None,
                        image,
                        part: None,
                        hint: run.hint(reader, page),
                    },
                );
            }
        }
    }
    feed.flush();
    failed
}
