//! Where the time goes while pages are fed: the measurement behind the
//! `timings: feeding` line of a job.
//!
//! The session wraps the caller's [`ScanSink`] in a `FeedMeter` for the
//! length of a scan. Every `IMG ` poll costs a handful of `Instant::now()`
//! calls and a few additions; nothing is allocated per poll and nothing is
//! logged. A [`FeedStats`] comes out at the end, and its [`Display`] is the
//! one line.
//!
//! # What each time covers
//!
//! * **Reply wait**: from just before the `IMG ` request is written to the
//!   moment its reply head (the 64-byte reply with the tokens) has been read
//!   and checked. Counted for polls whose reply declares image data; the
//!   same wait of a poll without data is kept apart ([`FeedStats::empty_wait`]).
//!   It does not include the data that follows.
//! * **Receive**: the time in the data read of a poll that brought data,
//!   less the time the sink spent inside it. It begins before the read
//!   request for the data is written, so it holds that request, the
//!   scanner's wait before its first data frame (a paper pause shows here as
//!   well as in the reply wait) and every data frame to the last, and it
//!   holds nothing the sink did.
//! * **Storing**: the time inside every sink call, `side_started`, `data` and
//!   `side_ended` alike. The `data` calls are made from inside the data read,
//!   so they are taken out of the receive time and counted here.
//! * **Idle**: the time inside the caller's idle hook (production: the
//!   configured wait after a poll with no data, none by default).
//! * **Wall**: from just before the first `IMG ` request to the moment the
//!   polling loop exits, which is after the reply that ends the job (or the
//!   error that ends it), so the idle waits and replies that follow the last
//!   page end are inside it. The parts above do not overlap, so their sum
//!   never exceeds it; what is left is parsing and the loop itself.
//!
//! Each side is timed from its first data block to its page end, and its
//! bytes are those the scanner sent for it.
//!
//! [`Display`]: std::fmt::Display

use std::fmt;
use std::io;
use std::time::{Duration, Instant};

use super::session::ScanSink;
use super::token::{PageEnd, PageStart, Side};

/// Bytes in a megabyte, as the line counts them.
const MEGABYTE: f64 = 1_000_000.0;
/// Receive times below this are too short to give a rate.
const MIN_RATE_TIME: Duration = Duration::from_millis(1);

/// What a scan's feeding measured. See the module documentation for what
/// each time covers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FeedStats {
    /// Image bytes the scanner sent.
    pub bytes: u64,
    /// `IMG ` polls whose reply declared image data.
    pub data_polls: usize,
    /// `IMG ` polls whose reply declared none.
    pub empty_polls: usize,
    /// Reply-head waits of the polls with data.
    pub reply_wait: Duration,
    /// The longest of them.
    pub max_reply_wait: Duration,
    /// Reply-head waits of the polls without data.
    pub empty_wait: Duration,
    /// Receiving image data from the network, the sink's time not counted.
    pub receive: Duration,
    /// Inside the sink's calls.
    pub storing: Duration,
    /// The longest single sink call.
    pub max_store: Duration,
    /// Inside the idle hook.
    pub idle: Duration,
    /// First `IMG ` request to the moment the polling loop exited (the end
    /// of the job, or the error that ended it); zero if no `IMG ` request
    /// was made.
    pub wall: Duration,
    /// Bytes of each completed side, in order.
    pub side_bytes: Vec<u64>,
    /// First data block to page end of each completed side, in order.
    pub side_times: Vec<Duration>,
}

impl FeedStats {
    /// Whether anything was fed (a line is worth writing).
    #[must_use]
    pub fn fed(&self) -> bool {
        self.bytes > 0 || !self.side_times.is_empty()
    }
}

/// Minimum, median and maximum of `values` (the median of an even count is
/// the mean of the middle two); `None` for no values.
fn spread(mut values: Vec<f64>) -> Option<[f64; 3]> {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    let (&first, &last) = (values.first()?, values.last()?);
    let median = if n % 2 == 1 {
        values[n / 2]
    } else {
        f64::midpoint(values[n / 2 - 1], values[n / 2])
    };
    Some([first, median, last])
}

fn plural<'a>(n: usize, one: &'a str, many: &'a str) -> &'a str {
    if n == 1 { one } else { many }
}

impl fmt::Display for FeedStats {
    /// `timings: feeding 45.1 s: 164.2 MB in 163 data polls (3.64 MB/s over
    /// receive time), reply wait 21.0 s (max 0.92 s), receive 19.8 s, storing
    /// 0.9 s (max 0.11 s), idle 1.2 s and reply wait 0.3 s in 24 empty polls;
    /// sides 4.1/8.2/9.0 MB, 1.9/2.2/3.8 s (min/median/max)`
    #[allow(clippy::cast_precision_loss)] // byte counts far below 2^52
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = Duration::as_secs_f64;
        write!(
            f,
            "timings: feeding {:.1} s: {:.1} MB in {} data {}",
            s(&self.wall),
            self.bytes as f64 / MEGABYTE,
            self.data_polls,
            plural(self.data_polls, "poll", "polls"),
        )?;
        if self.receive >= MIN_RATE_TIME {
            write!(
                f,
                " ({:.2} MB/s over receive time)",
                self.bytes as f64 / MEGABYTE / s(&self.receive)
            )?;
        }
        write!(
            f,
            ", reply wait {:.1} s (max {:.2} s), receive {:.1} s, storing {:.1} s \
             (max {:.2} s), idle {:.1} s and reply wait {:.1} s in {} empty {}",
            s(&self.reply_wait),
            s(&self.max_reply_wait),
            s(&self.receive),
            s(&self.storing),
            s(&self.max_store),
            s(&self.idle),
            s(&self.empty_wait),
            self.empty_polls,
            plural(self.empty_polls, "poll", "polls"),
        )?;
        let sizes = spread(
            self.side_bytes
                .iter()
                .map(|&b| b as f64 / MEGABYTE)
                .collect(),
        );
        let times = spread(self.side_times.iter().map(Duration::as_secs_f64).collect());
        if let (Some([a, b, c]), Some([d, e, g])) = (sizes, times) {
            write!(
                f,
                "; sides {a:.1}/{b:.1}/{c:.1} MB, {d:.1}/{e:.1}/{g:.1} s (min/median/max)"
            )?;
        }
        Ok(())
    }
}

/// A side whose page has started and not ended.
#[derive(Clone, Copy, Default)]
struct OpenSide {
    first_data: Option<Instant>,
    bytes: u64,
}

fn side_index(side: Side) -> usize {
    match side {
        Side::A => 0,
        Side::B => 1,
    }
}

/// A [`ScanSink`] that passes every call to the sink it wraps and measures
/// the scan around it; the session's polling loop adds the network side.
pub(super) struct FeedMeter<'a, S: ?Sized> {
    inner: &'a mut S,
    stats: FeedStats,
    open: [OpenSide; 2],
    first_poll: Option<Instant>,
}

impl<'a, S: ScanSink + ?Sized> FeedMeter<'a, S> {
    pub(super) fn new(inner: &'a mut S) -> Self {
        FeedMeter {
            inner,
            stats: FeedStats::default(),
            open: [OpenSide::default(); 2],
            first_poll: None,
        }
    }

    /// The moment an `IMG ` request is about to be written.
    pub(super) fn poll_began(&mut self) -> Instant {
        let now = Instant::now();
        self.first_poll.get_or_insert(now);
        now
    }

    /// The reply head of the poll begun at `began` has been read.
    pub(super) fn head_read(&mut self, began: Instant, has_data: bool) {
        let wait = began.elapsed();
        if has_data {
            self.stats.data_polls += 1;
            self.stats.reply_wait += wait;
            self.stats.max_reply_wait = self.stats.max_reply_wait.max(wait);
        } else {
            self.stats.empty_polls += 1;
            self.stats.empty_wait += wait;
        }
    }

    /// The sink time so far, to give [`FeedMeter::data_read`] when a data
    /// read begins.
    pub(super) fn storing(&self) -> Duration {
        self.stats.storing
    }

    /// A data read begun at `began` has ended (well or not); `stored` is
    /// [`FeedMeter::storing`] from its start.
    pub(super) fn data_read(&mut self, began: Instant, stored: Duration) {
        let in_sink = self.stats.storing.saturating_sub(stored);
        self.stats.receive += began.elapsed().saturating_sub(in_sink);
    }

    /// The idle hook took `took`.
    pub(super) fn idled(&mut self, took: Duration) {
        self.stats.idle += took;
    }

    /// The stats of the scan, called as the polling loop exits: its wall time
    /// is closed now, so that the idle waits and replies that follow the last
    /// page end are inside it. A scan that never polled has no wall time.
    pub(super) fn finish(mut self) -> FeedStats {
        self.stats.wall = self
            .first_poll
            .map_or(Duration::ZERO, |first| first.elapsed());
        self.stats
    }

    fn stored(&mut self, took: Duration) {
        self.stats.storing += took;
        self.stats.max_store = self.stats.max_store.max(took);
    }
}

impl<S: ScanSink + ?Sized> ScanSink for FeedMeter<'_, S> {
    fn side_started(&mut self, side: Side, page: PageStart) -> io::Result<()> {
        self.open[side_index(side)] = OpenSide::default();
        let began = Instant::now();
        let result = self.inner.side_started(side, page);
        self.stored(began.elapsed());
        result
    }

    fn data(&mut self, side: Side, chunk: &[u8]) -> io::Result<()> {
        let began = Instant::now();
        let result = self.inner.data(side, chunk);
        self.stored(began.elapsed());
        let open = &mut self.open[side_index(side)];
        open.first_data.get_or_insert(began);
        open.bytes += chunk.len() as u64;
        self.stats.bytes += chunk.len() as u64;
        result
    }

    fn side_ended(&mut self, side: Side, page: PageEnd) -> io::Result<()> {
        let began = Instant::now();
        let result = self.inner.side_ended(side, page);
        let ended = Instant::now();
        self.stored(ended.saturating_duration_since(began));
        if result.is_ok() {
            let open = std::mem::take(&mut self.open[side_index(side)]);
            self.stats.side_bytes.push(open.bytes);
            self.stats
                .side_times
                .push(open.first_data.map_or(Duration::ZERO, |first| {
                    began.saturating_duration_since(first)
                }));
        }
        result
    }
}

#[cfg(test)]
mod tests;
