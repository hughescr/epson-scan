//! The blank check's pixel rule on many sides at once, within a memory
//! admission limit.
//!
//! Judging a side decodes the whole scan before it is thumbnailed (`ImageIO`
//! decodes the original, `imageio::DecodedImage::decode`), and the spool
//! takes sides of up to 250 megapixels: eight such sides judged at once
//! would hold about 8 GB of pixels where the serial check held one. So a side
//! is admitted to the judging threads only while the decode memory of the
//! admitted sides, estimated from each side's header, stays within
//! [`DECODE_BUDGET`], and the encoded bytes of the admitted sides within
//! [`ENCODED_BUDGET`]; a side over either budget alone is admitted when
//! nothing else is, and nothing else is admitted beside it. The decode and
//! the thumbnail are those of the serial check, so the verdicts are the same,
//! and they are put back in side order. The joint decision of a sheet not
//! placed (`joint::judge_pairs`) is admitted the same way
//! ([`judge_with`]), a sheet as one item weighed by both its frames'
//! decodes, their RGBA copies and the decision's working planes.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

use crate::imageio::ImageHeader;
use crate::spool::{MAX_PIXELS, SideRecord};

/// The decode memory the parallel blank check admits at once: 1 GiB. A
/// 300 dpi US-letter side (2550 x 3300, 8.4 megapixels) is about 34 MB of
/// decoded pixels, 67 MB when its orientation tag turns it (decoded, then
/// drawn turned), so eight of them, the default `--workers`, take 538 MB and
/// are all judged at once; so are eight turned legal sides (690 MB). A side
/// at the spool's 250-megapixel limit takes 1 GB, nearly all of the budget
/// (only sides under 74 MB of decode go beside it), and turned (2 GB) it is
/// judged alone, as the serial check judged every side. The worst case is
/// so about 1 GiB, or one side over it, instead of `--workers` such sides.
pub(super) const DECODE_BUDGET: u64 = 1 << 30;

/// The encoded bytes of the sides read from the spool and not yet judged,
/// at most (a larger side alone is admitted by itself): 256 MiB, some 100
/// letter-size JPEGs at 300 dpi.
pub(super) const ENCODED_BUDGET: u64 = 256 << 20;

/// Bytes of one decoded pixel: `ImageIO` decodes a colour JPEG to 32-bit
/// pixels (a grey side takes less; it is counted the same).
const DECODED_PIXEL_BYTES: u64 = 4;

/// How often a side waiting for admission looks at the stop flag.
const STOP_SLICE: Duration = Duration::from_millis(50);

/// The decode memory of a side of `width` x `height` pixels with orientation
/// tag `orientation` (EXIF; `None` or 1 is upright): its pixels at 4 bytes,
/// twice if the tag turns or mirrors it (the decode is drawn into a turned
/// copy).
#[must_use]
pub(super) fn weight(width: u32, height: u32, orientation: Option<u32>) -> u64 {
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    let turned = orientation.is_some_and(|tag| tag != 1);
    pixels
        .saturating_mul(DECODED_PIXEL_BYTES)
        .saturating_mul(if turned { 2 } else { 1 })
}

/// The decode memory of a side (its JPEG bytes), from its header; a side
/// whose header cannot be read counts as the largest turned side the spool
/// takes, so it is judged alone.
#[must_use]
pub(super) fn decode_weight(bytes: &[u8]) -> u64 {
    ImageHeader::read(bytes).map_or_else(
        |_| MAX_PIXELS.saturating_mul(DECODED_PIXEL_BYTES * 2),
        |h| weight(h.width, h.height, h.orientation),
    )
}

/// How much the judging may hold at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Budgets {
    /// Decode memory of the admitted sides ([`decode_weight`]).
    pub decode: u64,
    /// Encoded bytes of the admitted sides.
    pub encoded: u64,
}

impl Budgets {
    /// [`DECODE_BUDGET`] and [`ENCODED_BUDGET`].
    pub(super) const DEFAULT: Self = Self {
        decode: DECODE_BUDGET,
        encoded: ENCODED_BUDGET,
    };
}

/// What the admitted sides hold, and the most they held at once.
#[derive(Debug, Default)]
struct Held {
    decode: u64,
    encoded: u64,
    sides: usize,
    peak_decode: u64,
    peak_encoded: u64,
}

/// The admission of sides to the judging threads.
struct Admission {
    budgets: Budgets,
    held: Mutex<Held>,
    freed: Condvar,
}

impl Admission {
    /// Wait until a side of `decode` and `encoded` bytes fits beside those
    /// admitted, or nothing is admitted (a side over a budget goes alone);
    /// `false` if the stop flag is set first.
    fn admit(&self, decode: u64, encoded: u64, stop: Option<&AtomicBool>) -> bool {
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if stopping(stop) {
                return false;
            }
            let fits = held.sides == 0
                || (held.decode.saturating_add(decode) <= self.budgets.decode
                    && held.encoded.saturating_add(encoded) <= self.budgets.encoded);
            if fits {
                held.decode = held.decode.saturating_add(decode);
                held.encoded = held.encoded.saturating_add(encoded);
                held.sides += 1;
                held.peak_decode = held.peak_decode.max(held.decode);
                held.peak_encoded = held.peak_encoded.max(held.encoded);
                return true;
            }
            held = self
                .freed
                .wait_timeout(held, STOP_SLICE)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// A side admitted with `decode` and `encoded` bytes is judged.
    fn release(&self, decode: u64, encoded: u64) {
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        held.decode = held.decode.saturating_sub(decode);
        held.encoded = held.encoded.saturating_sub(encoded);
        held.sides = held.sides.saturating_sub(1);
        drop(held);
        self.freed.notify_all();
    }
}

fn stopping(stop: Option<&AtomicBool>) -> bool {
    stop.is_some_and(|s| s.load(Ordering::SeqCst))
}

/// The verdict of a side not judged because of a stop.
pub(super) const STOPPED: &str = "not judged: the job is stopping";

/// What [`judge_sides_with`] gives: one verdict per side in side order, and
/// the most decode memory and encoded bytes the admitted sides held at once.
#[derive(Debug)]
pub(super) struct Judged<T> {
    pub verdicts: Vec<Result<T, String>>,
    #[cfg_attr(not(test), allow(dead_code))] // the tests' measure
    pub peak_decode: u64,
    #[cfg_attr(not(test), allow(dead_code))] // the tests' measure
    pub peak_encoded: u64,
}

/// One item handed to a judging thread: its position, what was read of it
/// and its weights (decode memory, encoded bytes).
type Admitted<B> = (usize, B, u64, u64);

/// An item's position and its verdict.
type Verdict<T> = (usize, Result<T, String>);

/// `judge` on every side of `sides`, one verdict per side in their order, or
/// why a side could not be judged. The sides are read (`read`) and weighed
/// (`weigh`, their decode memory) here, one after another, and judged on up
/// to `workers` threads, each side once it is admitted within `budgets`. A
/// thread that cannot start leaves its share to the others, or to this one
/// if none started; a side whose judging panics is kept, as a side that
/// cannot be judged (its admission is given back). Once `stop` is set no
/// more side is read or admitted, and every side not judged gets
/// [`STOPPED`]; the sides being judged finish.
pub(super) fn judge_sides_with<T: Send>(
    sides: &[SideRecord],
    read: &mut dyn FnMut(&SideRecord) -> Result<Vec<u8>, String>,
    judge: &(dyn Fn(&[u8]) -> Result<T, String> + Sync),
    weigh: &dyn Fn(&[u8]) -> u64,
    budgets: Budgets,
    workers: usize,
    stop: Option<&AtomicBool>,
) -> Judged<T> {
    judge_with(
        sides,
        read,
        &|bytes: &Vec<u8>| judge(bytes),
        &|bytes: &Vec<u8>| (weigh(bytes), u64::try_from(bytes.len()).unwrap_or(u64::MAX)),
        budgets,
        workers,
        stop,
    )
}

/// [`judge_sides_with`] for any items: each read (`read`) into what its
/// judging takes (`B`), weighed (`weigh`: its decode memory and its encoded
/// bytes, both counted against `budgets`) and judged (`judge`) as a side
/// is there, with the same admission, threads, panics and stop.
pub(super) fn judge_with<I, B: Send, T: Send>(
    items: &[I],
    read: &mut dyn FnMut(&I) -> Result<B, String>,
    judge: &(dyn Fn(&B) -> Result<T, String> + Sync),
    weigh: &dyn Fn(&B) -> (u64, u64),
    budgets: Budgets,
    workers: usize,
    stop: Option<&AtomicBool>,
) -> Judged<T> {
    let workers = workers
        .clamp(1, crate::pipeline::cli::MAX_WORKERS)
        .min(items.len());
    let verdict_of = |read: &B| {
        catch_unwind(AssertUnwindSafe(|| judge(read)))
            .unwrap_or_else(|_| Err("the blank check panicked".to_owned()))
    };
    let mut verdicts: Vec<Option<Result<T, String>>> = items.iter().map(|_| None).collect();
    let admission = Admission {
        budgets,
        held: Mutex::new(Held::default()),
        freed: Condvar::new(),
    };
    let (to_judges, waiting) = mpsc::channel::<Admitted<B>>();
    let waiting = Mutex::new(waiting);
    let here = std::thread::scope(|scope| {
        let judge_next = || {
            let mut mine: Vec<Verdict<T>> = Vec::new();
            loop {
                let next = waiting
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .recv();
                let Ok((n, bytes, decode, encoded)) = next else {
                    return mine;
                };
                let verdict = verdict_of(&bytes);
                drop(bytes);
                admission.release(decode, encoded);
                mine.push((n, verdict));
            }
        };
        let judges: Vec<_> = if workers <= 1 {
            Vec::new()
        } else {
            (0..workers)
                .filter_map(|_| {
                    std::thread::Builder::new()
                        .spawn_scoped(scope, judge_next)
                        .ok()
                })
                .collect()
        };
        let mut here: Vec<Verdict<T>> = Vec::new();
        for (n, item) in items.iter().enumerate() {
            if stopping(stop) {
                break;
            }
            let bytes = match read(item) {
                Ok(bytes) => bytes,
                Err(why) => {
                    here.push((n, Err(why)));
                    continue;
                }
            };
            if judges.is_empty() {
                here.push((n, verdict_of(&bytes)));
                continue;
            }
            let (decode, encoded) = weigh(&bytes);
            if !admission.admit(decode, encoded, stop) {
                break;
            }
            if let Err(mpsc::SendError((n, bytes, decode, encoded))) =
                to_judges.send((n, bytes, decode, encoded))
            {
                here.push((n, verdict_of(&bytes)));
                admission.release(decode, encoded);
            }
        }
        drop(to_judges);
        for handle in judges {
            match handle.join() {
                Ok(theirs) => here.extend(theirs),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        here
    });
    for (n, verdict) in here {
        verdicts[n] = Some(verdict);
    }
    let held = admission
        .held
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    Judged {
        verdicts: verdicts
            .into_iter()
            .map(|v| v.unwrap_or_else(|| Err(STOPPED.to_owned())))
            .collect(),
        peak_decode: held.peak_decode,
        peak_encoded: held.peak_encoded,
    }
}

#[cfg(test)]
mod tests;
