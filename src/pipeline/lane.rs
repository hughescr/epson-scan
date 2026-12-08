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

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use super::ReadOutcome;
use super::pool::{Done, Payload, safe_name};
use crate::reader::sanitise::MAX_READING;
use crate::reader::{BatchItem, ReadError, Reader, media_type};

/// Which strip of a block an item is: the reading of the block is its strips'
/// readings in order, joined with newlines ([`stitch`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Part {
    /// The strip's position in its block, from 0.
    pub index: usize,
    /// How many strips the block was cut into (at least 2).
    pub count: usize,
}

/// One item of a batch: where its result goes, and its image.
pub(super) struct Item<'a> {
    pub page: usize,
    pub block: Option<usize>,
    pub image: Payload<'a>,
    /// `Some` for one strip of a block: the item's result is a part of the
    /// block's, which is one outcome once all its strips are read.
    pub part: Option<Part>,
}

/// One batch call to make.
pub(super) struct Batch<'a> {
    /// The reader's position in the reader list.
    pub reader: usize,
    pub items: Vec<Item<'a>>,
}

/// The strips read so far, by `(page, reader, block)`, each with its position
/// in the block.
type HeldStrips = HashMap<(usize, usize, Option<usize>), Vec<(usize, ReadOutcome)>>;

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
    // The strips read so far of each block that has some, by block.
    let mut strips = HeldStrips::new();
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
            let outcome = ReadOutcome {
                reader: name.clone(),
                block: item.block,
                started,
                elapsed,
                result,
            };
            let Some(part) = item.part else {
                done.push(Done {
                    page: item.page,
                    reader: batch.reader,
                    outcome,
                    shown: item.image.is_shown(),
                });
                continue;
            };
            let key = (item.page, batch.reader, item.block);
            let held = strips.entry(key).or_default();
            held.push((part.index, outcome));
            if held.len() >= part.count {
                let parts = strips.remove(&key).unwrap_or_default();
                done.push(Done {
                    page: item.page,
                    reader: batch.reader,
                    outcome: stitch(parts, part.count),
                    shown: false,
                });
            }
        }
    }
    // Strips of a block whose other strips never arrived: the block fails.
    for ((page, reader, _), parts) in strips {
        done.push(Done {
            page,
            reader,
            outcome: stitch(parts, usize::MAX),
            shown: false,
        });
    }
    done
}

/// One block's outcome from the outcomes of its strips (`count` of them, or
/// fewer if some never came): the strips' texts in strip order, joined with
/// newlines. If any strip failed, so does the block, with the error of the
/// first strip that failed (a block missing a reading would be a wrong
/// reading); a strip read as empty or only whitespace is a failure too
/// ([`ReadError::EmptyStrip`]), because every strip holds a text line. The
/// block's call started with its first strip and ended with its last.
pub(super) fn stitch(mut parts: Vec<(usize, ReadOutcome)>, count: usize) -> ReadOutcome {
    parts.sort_by_key(|(index, _)| *index);
    let started = parts
        .iter()
        .map(|(_, o)| o.started)
        .min()
        .unwrap_or_default();
    let ended = parts
        .iter()
        .map(|(_, o)| o.started.saturating_add(o.elapsed))
        .max()
        .unwrap_or_default();
    let (reader, block) = parts
        .first()
        .map(|(_, o)| (o.reader.clone(), o.block))
        .unwrap_or_default();
    let mut texts = Vec::with_capacity(parts.len());
    let mut failure = None;
    for (_, outcome) in &parts {
        match &outcome.result {
            // Every strip holds at least one text line, so a strip with no
            // text is one the model dropped: the block would lack its lines.
            Ok(text) if text.trim().is_empty() => {
                failure.get_or_insert(ReadError::EmptyStrip);
            }
            Ok(text) => texts.push(text.as_str()),
            Err(error) => {
                failure.get_or_insert_with(|| error.clone());
            }
        }
    }
    let result = match failure {
        Some(error) => Err(error),
        None if parts.len() < count => Err(ReadError::Protocol(
            "a strip of the block was never read".to_owned(),
        )),
        None => {
            let joined = texts.join("\n");
            if joined.len() > MAX_READING {
                Err(ReadError::TooLarge(MAX_READING as u64))
            } else {
                Ok(joined)
            }
        }
    };
    ReadOutcome {
        reader,
        block,
        started,
        elapsed: ended.saturating_sub(started),
        result,
    }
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
