use std::io;
use std::time::Duration;

use super::*;
use crate::esci2::session::{ScanLimits, Session};
use crate::esci2::testutil::{Fake, ScanScript, assert_released};
use crate::esci2::token::{ImageFormat, ParaParams};

/// A sink that counts what it is given and takes `delay` over each data
/// block.
struct Counting {
    delay: Duration,
    starts: usize,
    ends: usize,
    bytes: u64,
}

impl Counting {
    fn new(delay: Duration) -> Self {
        Counting {
            delay,
            starts: 0,
            ends: 0,
            bytes: 0,
        }
    }
}

impl ScanSink for Counting {
    fn side_started(&mut self, _: Side, _: PageStart) -> io::Result<()> {
        self.starts += 1;
        Ok(())
    }
    fn data(&mut self, _: Side, chunk: &[u8]) -> io::Result<()> {
        std::thread::sleep(self.delay);
        self.bytes += chunk.len() as u64;
        Ok(())
    }
    fn side_ended(&mut self, _: Side, _: PageEnd) -> io::Result<()> {
        self.ends += 1;
        Ok(())
    }
}

const STORE_DELAY: Duration = Duration::from_millis(5);
const IDLE_DELAY: Duration = Duration::from_millis(2);

/// Scan a two-sided sheet scripted as the scanner sends it: one empty poll,
/// then side A (2500 bytes, a block to a reply: 3 polls with data, then its
/// page end in a poll with none), then side B (1800 bytes: 2 polls with data
/// and a page end). Returns what the session measured and what the sink saw.
fn two_sided_sheet() -> (FeedStats, Counting) {
    let steps = ScanScript::new()
        .reply(b"", &[])
        .sheet(&[1; 2500], &[2; 1800], 1000)
        .steps();
    let (fake, handle) = Fake::new(steps);
    let mut session = Session::open(fake).unwrap();
    assert_eq!(*session.feed_stats(), FeedStats::default());
    let mut sink = Counting::new(STORE_DELAY);
    let params = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    let done = session
        .scan(&params, ScanLimits::default(), &mut sink, || {
            std::thread::sleep(IDLE_DELAY);
        })
        .unwrap();
    assert_eq!(done.completed, [Side::A, Side::B]);
    let stats = session.feed_stats().clone();
    session.close().unwrap();
    assert_released(&handle);
    (stats, sink)
}

#[test]
fn a_two_sided_sheet_is_counted_by_bytes_polls_and_sides() {
    let (stats, sink) = two_sided_sheet();
    assert_eq!((sink.starts, sink.ends, sink.bytes), (2, 2, 4300));
    assert_eq!(stats.bytes, 4300);
    assert_eq!(stats.data_polls, 5);
    // The explicit empty poll and the two page ends.
    assert_eq!(stats.empty_polls, 3);
    assert_eq!(stats.side_bytes, [2500, 1800]);
    assert_eq!(stats.side_times.len(), 2);
    assert!(stats.fed());
}

#[test]
fn the_times_of_a_scan_are_consistent() {
    let (stats, _) = two_sided_sheet();
    // Five data blocks of 5 ms each in the sink; two idle waits of 2 ms (the
    // last empty poll ends the job, so it is not followed by one).
    assert!(stats.storing >= STORE_DELAY * 5, "{stats:?}");
    assert!(stats.idle >= IDLE_DELAY * 2, "{stats:?}");
    assert!(stats.max_store >= STORE_DELAY && stats.max_store <= stats.storing);
    assert!(stats.max_reply_wait <= stats.reply_wait);
    // The sink's time is not receive time: the five blocks' delays are in
    // `storing` and are taken out of the receive time, so the parts do not
    // overlap and cannot add up to more than the wall. (Had the delays been
    // counted in both, the sum would exceed the wall by about 25 ms.)
    let parts = stats.reply_wait + stats.empty_wait + stats.receive + stats.storing + stats.idle;
    assert!(parts <= stats.wall, "{parts:?} > {:?}", stats.wall);
    assert!(stats.receive + stats.storing <= stats.wall, "{stats:?}");
    // A side's time runs inside the scan, from its first block to its end.
    for time in &stats.side_times {
        assert!(*time >= STORE_DELAY && *time <= stats.wall, "{stats:?}");
    }
}

#[test]
fn a_scan_that_fed_nothing_says_so() {
    let steps = ScanScript::new().reply(b"", &[]).steps();
    let (fake, _handle) = Fake::new(steps);
    let mut session = Session::open(fake).unwrap();
    let mut sink = Counting::new(Duration::ZERO);
    let params = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    session
        .scan(&params, ScanLimits::default(), &mut sink, || {})
        .unwrap();
    let stats = session.feed_stats();
    assert!(!stats.fed());
    assert_eq!((stats.data_polls, stats.empty_polls), (0, 1));
    // The one poll is inside the wall, which closed as the loop exited.
    assert!(stats.empty_wait <= stats.wall, "{stats:?}");
}

/// A sheet whose last page end comes in a poll of its own, a long idle wait
/// follows it, and only then does the reply that ends the job arrive.
#[test]
fn the_wall_holds_the_idle_wait_and_the_reply_that_follow_the_last_page_end() {
    const LONG_IDLE: Duration = Duration::from_millis(30);
    let steps = ScanScript::new()
        .sheet(&[1; 2500], &[2; 1800], 1000)
        // The end-of-job reply: no data, no page event, `lft` of zero.
        .reply(b"", &[])
        .steps();
    let (fake, handle) = Fake::new(steps);
    let mut session = Session::open(fake).unwrap();
    let mut sink = Counting::new(Duration::ZERO);
    let params = ParaParams::us_legal(300, ImageFormat::Jpeg { quality: 95 });
    let done = session
        .scan(&params, ScanLimits::default(), &mut sink, || {
            std::thread::sleep(LONG_IDLE);
        })
        .unwrap();
    assert_eq!(done.completed, [Side::A, Side::B]);
    let stats = session.feed_stats().clone();
    session.close().unwrap();
    assert_released(&handle);
    // Side A's page end, side B's page end and the final reply are each an
    // empty poll; the idle hook ran after the first two.
    assert_eq!(stats.empty_polls, 3, "{stats:?}");
    assert!(stats.idle >= LONG_IDLE * 2, "{stats:?}");
    let parts = stats.reply_wait + stats.empty_wait + stats.receive + stats.storing + stats.idle;
    assert!(parts <= stats.wall, "{parts:?} > {:?}", stats.wall);
}

fn secs(s: f64) -> Duration {
    Duration::from_secs_f64(s)
}

#[test]
fn the_line_names_every_total_and_the_spread_of_the_sides() {
    let stats = FeedStats {
        bytes: 100_000_000,
        data_polls: 100,
        empty_polls: 24,
        reply_wait: secs(21.0),
        max_reply_wait: secs(0.92),
        empty_wait: secs(0.3),
        receive: secs(20.0),
        storing: secs(0.9),
        max_store: secs(0.11),
        idle: secs(1.2),
        wall: secs(45.1),
        side_bytes: vec![9_000_000, 4_100_000, 8_200_000],
        side_times: vec![secs(3.8), secs(1.9), secs(2.2)],
    };
    assert_eq!(
        stats.to_string(),
        "timings: feeding 45.1 s: 100.0 MB in 100 data polls (5.00 MB/s over receive time), \
         reply wait 21.0 s (max 0.92 s), receive 20.0 s, storing 0.9 s (max 0.11 s), \
         idle 1.2 s and reply wait 0.3 s in 24 empty polls; \
         sides 4.1/8.2/9.0 MB, 1.9/2.2/3.8 s (min/median/max)"
    );
}

#[test]
fn the_median_of_an_even_number_of_sides_is_the_mean_of_the_middle_two() {
    let stats = FeedStats {
        bytes: 3_000_000,
        data_polls: 1,
        empty_polls: 1,
        side_bytes: vec![1_000_000, 2_000_000],
        side_times: vec![secs(1.0), secs(2.0)],
        ..FeedStats::default()
    };
    let line = stats.to_string();
    assert!(line.contains("in 1 data poll,"), "{line}");
    assert!(line.contains("in 1 empty poll;"), "{line}");
    assert!(
        line.ends_with("sides 1.0/1.5/2.0 MB, 1.0/1.5/2.0 s (min/median/max)"),
        "{line}"
    );
}

#[test]
fn a_scan_without_completed_sides_has_no_side_figures_and_a_tiny_receive_time_no_rate() {
    let stats = FeedStats {
        bytes: 500,
        data_polls: 1,
        receive: Duration::from_micros(10),
        ..FeedStats::default()
    };
    let line = stats.to_string();
    assert!(!line.contains("sides"), "{line}");
    assert!(!line.contains("MB/s"), "{line}");
    assert!(stats.fed());
    assert!(!FeedStats::default().fed());
}
