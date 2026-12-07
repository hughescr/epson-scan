//! The batch lane: one thread that runs the batch calls of readers that want
//! whole-document batches ([`Reader::batch_limit`]), one batch at a time, in
//! the order they were queued.
//!
//! The lane is not one of the pool's workers: a long engine batch neither
//! holds a worker nor waits for one, so the hosted readers keep the whole
//! pool. And because there is one lane, two engines never run a batch at
//! the same time in one run (they share the GPU; the engine readers also
//! hold a process-wide lock for the case of two runs at once).
//!
//! Batches arrive as the producer fills them (a block batch is sent as soon
//! as enough crops are cut), so the first engine batch starts while later
//! pages are still being cut. Once the run's stop flag is set, the lane
//! starts no new batch: every batch still queued or sent later fails
//! ([`ReadError::Stopped`]) without a call.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use super::ReadOutcome;
use super::pool::{Done, Payload, safe_name};
use crate::reader::sanitise::MAX_READING;
use crate::reader::{BatchItem, ReadError, Reader, media_type};

/// One item of a batch: where its result goes, and its image.
pub(super) struct Item<'a> {
    pub page: usize,
    pub block: Option<usize>,
    pub image: Payload<'a>,
}

/// One batch call to make.
pub(super) struct Batch<'a> {
    /// The reader's position in the reader list.
    pub reader: usize,
    pub items: Vec<Item<'a>>,
}

/// The lane's body: run every batch sent until the sender is dropped.
/// `dpi` is the run's resolution; `t0` the start of the run; once `stop` is
/// set, the batches that remain fail without a call.
pub(super) fn run(
    batches: &Receiver<Batch<'_>>,
    readers: &[Box<dyn Reader>],
    dpi: f64,
    t0: Instant,
    stop: Option<&AtomicBool>,
) -> Vec<Done> {
    let mut done = Vec::new();
    for batch in batches {
        let Some(reader) = readers.get(batch.reader) else {
            continue;
        };
        let name = safe_name(reader.as_ref(), batch.reader);
        #[cfg(test)]
        assert!(name != PANIC_THE_LANE, "test: the lane itself panics");
        let started = t0.elapsed();
        let (results, elapsed) = if stop.is_some_and(|s| s.load(Ordering::SeqCst)) {
            let stopped = batch.items.iter().map(|_| Err(ReadError::Stopped));
            (stopped.collect(), Duration::ZERO)
        } else {
            read_batch(reader.as_ref(), &batch.items, dpi)
        };
        for (item, result) in batch.items.iter().zip(results) {
            done.push(Done {
                page: item.page,
                reader: batch.reader,
                outcome: ReadOutcome {
                    reader: name.clone(),
                    block: item.block,
                    started,
                    elapsed,
                    result,
                },
            });
        }
    }
    done
}

/// Test only: a batch reader with this name makes the lane itself panic
/// (outside the reader's own panic guard).
#[cfg(test)]
pub(super) const PANIC_THE_LANE: &str = "test:panic-the-lane";

/// One timed batch call: exactly one result per item, a panic turned into
/// [`ReadError::Panicked`] for every item, a missing result into
/// [`ReadError::Protocol`], and a reading over [`MAX_READING`] into
/// [`ReadError::TooLarge`] (as for a single call).
fn read_batch(
    reader: &dyn Reader,
    items: &[Item<'_>],
    dpi: f64,
) -> (Vec<Result<String, ReadError>>, Duration) {
    let started = Instant::now();
    let batch: Vec<BatchItem<'_>> = items
        .iter()
        .map(|item| {
            let image = item.image.bytes();
            BatchItem {
                image,
                media_type: media_type(image),
                dpi,
            }
        })
        .collect();
    let mut results = catch_unwind(AssertUnwindSafe(|| reader.read_batch(&batch)))
        .unwrap_or_else(|_| batch.iter().map(|_| Err(ReadError::Panicked)).collect());
    results.truncate(items.len());
    results.resize_with(items.len(), || {
        Err(ReadError::Protocol(
            "the reader returned no result for this item".to_owned(),
        ))
    });
    let results = results
        .into_iter()
        .map(|r| {
            r.and_then(|text| {
                if text.len() > MAX_READING {
                    Err(ReadError::TooLarge(MAX_READING as u64))
                } else {
                    Ok(text)
                }
            })
        })
        .collect();
    (results, started.elapsed())
}
