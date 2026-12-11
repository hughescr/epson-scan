//! The admission of the parallel blank check, with a judge that is told
//! what to do by each side's bytes (`n:weight`) and that the tests hold and
//! release: the peak memory admitted, a side over the budget alone, a judge
//! that panics, failed sides finishing out of order, and a stop while sides
//! wait for room.

use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::*;
use crate::esci2::token::Side;

/// Side records 1..=n.
fn records(n: usize) -> Vec<SideRecord> {
    (1..=n)
        .map(|index| SideRecord {
            index,
            sheet: u32::try_from(index).unwrap(),
            face: Side::A,
            bytes: 8,
            complete: true,
            blank: false,
            show_through: false,
        })
        .collect()
}

/// A side's bytes: its position and its decode weight, padded to `len`.
fn bytes_of(n: usize, weight: u64, len: usize) -> Vec<u8> {
    let mut bytes = format!("{n}:{weight}:").into_bytes();
    bytes.resize(len.max(bytes.len()), b'.');
    bytes
}

fn parse(bytes: &[u8]) -> (usize, u64) {
    let text = String::from_utf8_lossy(bytes);
    let mut parts = text.split(':');
    (
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
    )
}

fn weigh(bytes: &[u8]) -> u64 {
    parse(bytes).1
}

/// Reads side `index` as `bytes_of(index - 1, weights[index - 1], len)`.
fn reader(weights: &[u64], len: usize) -> impl FnMut(&SideRecord) -> Result<Vec<u8>, String> + '_ {
    move |side| Ok(bytes_of(side.index - 1, weights[side.index - 1], len))
}

/// What the judges did: how many judge at once now and at most, and the
/// order sides began and ended.
#[derive(Default)]
struct Bench {
    now: AtomicUsize,
    most: AtomicUsize,
    events: Mutex<Vec<String>>,
}

impl Bench {
    fn enter(&self, n: usize) {
        let now = self.now.fetch_add(1, Ordering::SeqCst) + 1;
        self.most.fetch_max(now, Ordering::SeqCst);
        self.events.lock().unwrap().push(format!("in {n}"));
    }
    fn leave(&self, n: usize) {
        self.events.lock().unwrap().push(format!("out {n}"));
        self.now.fetch_sub(1, Ordering::SeqCst);
    }
    fn events(&self) -> Vec<String> {
        self.events.lock().unwrap().clone()
    }
}

const BUDGETS: Budgets = Budgets {
    decode: 100,
    encoded: 1 << 20,
};

#[test]
fn sides_that_fit_are_judged_at_once_and_the_admitted_weight_stays_within_the_budget() {
    // Eight sides of 12: all fit (96 of 100), and the judge waits until all
    // eight are judging at once.
    let bench = Arc::new(Bench::default());
    let all_in = std::sync::Barrier::new(8);
    let weights = [12; 8];
    let judge = |bytes: &[u8]| {
        let (n, _) = parse(bytes);
        bench.enter(n);
        all_in.wait();
        bench.leave(n);
        Ok(n % 2 == 0)
    };
    let judged = judge_sides_with(
        &records(8),
        &mut reader(&weights, 8),
        &judge,
        &weigh,
        BUDGETS,
        8,
        None,
    );
    assert_eq!(bench.most.load(Ordering::SeqCst), 8);
    assert_eq!(judged.peak_decode, 96);
    let want: Vec<Result<bool, String>> = (0..8).map(|n| Ok(n % 2 == 0)).collect();
    assert_eq!(judged.verdicts, want);
    // Heavier sides: never more than the budget admitted at once.
    let bench = Bench::default();
    let weights = [30, 45, 20, 60, 10, 35, 50, 5, 40, 25];
    let judge = |bytes: &[u8]| {
        let (n, _) = parse(bytes);
        bench.enter(n);
        std::thread::sleep(Duration::from_millis(5 * (n as u64 % 3)));
        bench.leave(n);
        Ok(true)
    };
    let judged = judge_sides_with(
        &records(10),
        &mut reader(&weights, 8),
        &judge,
        &weigh,
        BUDGETS,
        8,
        None,
    );
    assert!(judged.peak_decode <= 100, "{}", judged.peak_decode);
    assert!(judged.verdicts.iter().all(|v| v == &Ok(true)));
}

#[test]
fn a_side_over_the_budget_is_judged_alone() {
    let bench = Bench::default();
    let weights = [30, 500, 30, 30];
    let judge = |bytes: &[u8]| {
        let (n, _) = parse(bytes);
        bench.enter(n);
        // Long enough for another side to come in if it were let.
        std::thread::sleep(Duration::from_millis(50));
        bench.leave(n);
        Ok(false)
    };
    let judged = judge_sides_with(
        &records(4),
        &mut reader(&weights, 8),
        &judge,
        &weigh,
        BUDGETS,
        4,
        None,
    );
    assert_eq!(judged.peak_decode, 500);
    let events = bench.events();
    let at = |e: &str| events.iter().position(|x| x == e).unwrap();
    // Side 1 began after side 0 ended, and side 2 after side 1 ended.
    assert!(at("in 1") > at("out 0"), "{events:?}");
    assert!(at("in 2") > at("out 1"), "{events:?}");
    assert!(at("in 3") > at("out 1"), "{events:?}");
    // Encoded bytes too: a side larger than that budget goes alone.
    let budgets = Budgets {
        decode: 1000,
        encoded: 100,
    };
    let judged = judge_sides_with(
        &records(4),
        &mut reader(&[1, 1, 1, 1], 60),
        &|_| Ok(true),
        &weigh,
        budgets,
        4,
        None,
    );
    assert_eq!(judged.peak_encoded, 60);
}

#[test]
fn a_judge_that_panics_keeps_its_side_and_gives_its_room_back() {
    let weights = [60, 60, 60, 60];
    let judge = |bytes: &[u8]| {
        let (n, _) = parse(bytes);
        assert!(n != 1, "test: the judge panics on side 1");
        Ok(true)
    };
    let judged = judge_sides_with(
        &records(4),
        &mut reader(&weights, 8),
        &judge,
        &weigh,
        BUDGETS,
        4,
        None,
    );
    assert_eq!(
        judged.verdicts,
        [
            Ok(true),
            Err("the blank check panicked".to_owned()),
            Ok(true),
            Ok(true)
        ]
    );
}

#[test]
fn failed_sides_that_finish_in_reverse_order_keep_side_order() {
    // Sides 1 and 4 fail (as a timed-out read would); side 1's judge waits
    // until side 4's has finished, so side 4's error comes first.
    let four_done = Mutex::new(false);
    let finished = std::sync::Condvar::new();
    let order = Mutex::new(Vec::new());
    let judge = |bytes: &[u8]| {
        let (n, _) = parse(bytes);
        match n {
            1 => {
                let done = four_done.lock().unwrap();
                drop(
                    finished
                        .wait_timeout_while(done, Duration::from_secs(10), |d| !*d)
                        .unwrap(),
                );
                order.lock().unwrap().push(n);
                Err(format!("side {n} timed out"))
            }
            4 => {
                order.lock().unwrap().push(n);
                *four_done.lock().unwrap() = true;
                finished.notify_all();
                Err(format!("side {n} timed out"))
            }
            _ => {
                order.lock().unwrap().push(n);
                Ok(n == 2)
            }
        }
    };
    let judged = judge_sides_with(
        &records(6),
        &mut reader(&[10; 6], 8),
        &judge,
        &weigh,
        BUDGETS,
        6,
        None,
    );
    let order = order.lock().unwrap().clone();
    let at = |n| order.iter().position(|&m| m == n).unwrap();
    assert!(at(4) < at(1), "{order:?}");
    assert_eq!(
        judged.verdicts,
        [
            Ok(false),
            Err("side 1 timed out".to_owned()),
            Ok(true),
            Ok(false),
            Err("side 4 timed out".to_owned()),
            Ok(false)
        ]
    );
    // The first error in side order is side 1's.
    let first = judged.verdicts.iter().find_map(|v| v.as_ref().err());
    assert_eq!(first.map(String::as_str), Some("side 1 timed out"));
}

#[test]
fn a_stop_while_sides_wait_for_room_reads_no_more_and_the_judged_sides_finish() {
    // Two sides fill the budget and their judges hold until released; the
    // third waits for room when the stop comes.
    let (release, held) = std::sync::mpsc::channel::<()>();
    let held = Mutex::new(held);
    let entered = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let read = AtomicUsize::new(0);
    let judge = |bytes: &[u8]| {
        let (n, _) = parse(bytes);
        entered.fetch_add(1, Ordering::SeqCst);
        let _ = held.lock().unwrap().recv_timeout(Duration::from_secs(10));
        Ok(n == 0)
    };
    let weights = [50; 6];
    let started = Instant::now();
    let judged = std::thread::scope(|scope| {
        scope.spawn(|| {
            while entered.load(Ordering::SeqCst) < 1 || read.load(Ordering::SeqCst) < 3 {
                std::thread::sleep(Duration::from_millis(5));
            }
            std::thread::sleep(Duration::from_millis(50));
            stop.store(true, Ordering::SeqCst);
            // The held judges finish once the stop is in.
            std::thread::sleep(Duration::from_millis(100));
            drop(release);
        });
        let mut reading = reader(&weights, 8);
        judge_sides_with(
            &records(6),
            &mut |side| {
                read.fetch_add(1, Ordering::SeqCst);
                reading(side)
            },
            &judge,
            &weigh,
            BUDGETS,
            4,
            Some(&stop),
        )
    });
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(
        read.load(Ordering::SeqCst),
        3,
        "no side read after the stop"
    );
    assert_eq!(judged.peak_decode, 100);
    assert_eq!(judged.verdicts[0], Ok(true));
    assert_eq!(judged.verdicts[1], Ok(false));
    for verdict in &judged.verdicts[2..] {
        assert_eq!(verdict, &Err(STOPPED.to_owned()));
    }
}

#[test]
fn letter_sides_at_300_dpi_are_judged_eight_at_once_and_the_largest_alone() {
    let letter = weight(2550, 3300, None);
    let turned = weight(2550, 3300, Some(6));
    assert_eq!(turned, 2 * letter);
    assert!(8 * turned <= DECODE_BUDGET, "{turned}");
    assert!(8 * weight(2550, 4200, Some(8)) <= DECODE_BUDGET);
    // A side at the spool's pixel limit takes nearly the whole budget (only
    // a small side fits beside it), and turned it is over it: alone.
    let largest = weight(25_000, 10_000, None);
    assert!(largest * 10 > DECODE_BUDGET * 9, "{largest}");
    assert!(largest + 2 * turned > DECODE_BUDGET, "{largest}");
    assert!(weight(25_000, 10_000, Some(6)) > DECODE_BUDGET);
    assert_eq!(decode_weight(b"not an image"), MAX_PIXELS * 8);
}
