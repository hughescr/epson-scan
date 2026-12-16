//! The display supervisor. Its rules are replayed against a fake clock and
//! a scripted helper: one helper per generation, lines in order, the end
//! and the close, the deadlines, a slow start, a stalled pipe, stale
//! snapshots, a missing helper, a broken or crashed one, the next job at
//! once, a lost job and a retried recovery. Its thread is shown never to
//! hold up a job, and to stop when dropped. Then the real process, with
//! shell scripts standing in for the helper: what it is given (input,
//! environment, folder, descriptors), what it cannot hold, a stalled pipe,
//! a crash, retirement and the checks of its file; and where it is looked
//! for.

use std::fmt::Write as _;
use std::fs;
use std::net::{TcpListener, TcpStream};
use std::num::NonZeroU32;
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use rustix::process::{Pid, test_kill_process};
use serde_json::Value;

use super::testkit::{Call, FakeLauncher, Lines, Shared, logging_to};
use super::{
    ALLOWANCE, BUNDLE_HELPER, GRACE, HELPER_NAME, Helper, KILL_WAIT, Launcher, NotShown,
    ProcessLauncher, RETIRE_WAIT, RETRY, SHUTDOWN_WAIT, Sent, Supervisor, helper_for, start,
};
use crate::daemon::Log;
use crate::notify::Attention;
use crate::progress::{Count, Kind, Latest, Outcome, Sink, Snapshot, Step, Terminal};
use crate::testdir::Scratch;

// ---- the rules, on a fake clock --------------------------------------------------------------------------------

/// The slot, a supervisor over a scripted launcher, and the clock (the
/// supervisor reads it when it makes a line; each wake sets it).
struct Rig {
    latest: Latest,
    supervisor: Supervisor<FakeLauncher>,
    shared: Shared,
    log: Arc<Lines>,
    clock: Arc<Mutex<Instant>>,
    t0: Instant,
    kind: Kind,
}

impl Rig {
    fn new() -> Self {
        Self::with(FakeLauncher::new())
    }

    fn with((launcher, shared): (FakeLauncher, Shared)) -> Self {
        let log = Arc::new(Lines::default());
        let t0 = Instant::now();
        let clock = Arc::new(Mutex::new(t0));
        let reads = Arc::clone(&clock);
        Self {
            latest: Latest::new(),
            supervisor: Supervisor::new(launcher, logging_to(&log))
                .with_clock(Box::new(move || *reads.lock().unwrap())),
            shared,
            log,
            clock,
            t0,
            kind: Kind::Live,
        }
    }

    fn at(&self, ms: u64) -> Instant {
        self.t0 + Duration::from_millis(ms)
    }

    /// The clock at `ms`.
    fn set(&self, ms: u64) -> Instant {
        let now = self.at(ms);
        *self.clock.lock().unwrap() = now;
        now
    }

    fn snapshot(&self, generation: u64, sequence: u64, step: Step, count: Count) -> Snapshot {
        Snapshot {
            generation,
            sequence,
            kind: self.kind,
            step,
            count,
            started: self.t0,
            terminal: None,
        }
    }

    fn live(&self, generation: u64, sequence: u64, step: Step, count: Count) {
        self.latest
            .replace(self.snapshot(generation, sequence, step, count));
    }

    /// The terminal snapshot, then the seal, as a tracker ends.
    fn end(&self, generation: u64, sequence: u64, outcome: Outcome) {
        let mut last = self.snapshot(generation, sequence, Step::BuildingPdf, pages(3));
        last.terminal = Some(Terminal {
            outcome,
            elapsed: Duration::from_secs(46),
        });
        self.latest.replace(last);
        self.latest.seal(generation);
    }

    /// One return of `wait` at `ms`: what `take` gives.
    fn run(&mut self, ms: u64) {
        let got = self.latest.take();
        let now = self.set(ms);
        self.supervisor.handle(got, &self.latest, now);
    }

    /// One return of `wait` that gave `got`.
    fn give(&mut self, got: Snapshot, ms: u64) {
        let now = self.set(ms);
        self.supervisor.handle(Some(got), &self.latest, now);
    }

    fn calls(&self) -> Vec<Call> {
        self.shared.calls()
    }

    /// The calls, with each line as (sequence, step or result).
    fn summary(&self) -> Vec<String> {
        self.calls()
            .into_iter()
            .map(|call| match call {
                Call::Launch(i) => format!("launch {i}"),
                Call::Refused => "refused".to_owned(),
                Call::Line(i, line, sent) => {
                    let what = line
                        .get("result")
                        .unwrap_or(&line["step"])
                        .as_str()
                        .unwrap()
                        .to_owned();
                    let sent = match sent {
                        Sent::Written => "",
                        Sent::Full => " (full)",
                        Sent::Gone => " (gone)",
                    };
                    format!("{i}: {} {what}{sent}", line["seq"])
                }
                Call::Close(i) => format!("close {i}"),
                Call::Retire(i) => format!("retire {i}"),
                Call::Kill(i) => format!("kill {i}"),
                Call::ShutDown(i) => format!("shut down {i}"),
            })
            .collect()
    }
}

fn sheets(n: u32) -> Count {
    Count::Sheets(NonZeroU32::new(n).unwrap())
}

fn pages(n: u32) -> Count {
    Count::Pages(NonZeroU32::new(n).unwrap())
}

/// `duration` in whole milliseconds.
fn ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap()
}

#[test]
fn a_job_starts_one_helper_gets_its_lines_in_order_then_its_end_and_a_close() {
    let mut rig = Rig::new();
    let g = rig.latest.begin();
    rig.live(g, 1, Step::Feeding, Count::None);
    rig.run(0);
    rig.live(g, 2, Step::Feeding, sheets(1));
    rig.run(4000);
    rig.live(g, 3, Step::PreparingPages, sheets(1));
    rig.run(5000);
    rig.live(g, 4, Step::RecognisingText, pages(2));
    rig.run(6000);
    rig.live(g, 5, Step::BuildingPdf, pages(2));
    rig.run(9000);
    rig.end(g, 6, Outcome::Saved);
    rig.run(10000);
    assert_eq!(
        rig.summary(),
        [
            "launch 0",
            "0: 1 feeding",
            "0: 2 feeding",
            "0: 3 preparing_pages",
            "0: 4 recognising_text",
            "0: 5 building_pdf",
            "0: 6 saved",
            "close 0",
        ]
    );
    let lines = rig.shared.written(0);
    assert!(
        lines
            .iter()
            .all(|line| line["gen"] == g && line["kind"] == "live")
    );
    // The elapsed time as each line was made, on the fake clock.
    assert_eq!(lines[1]["elapsed_ms"], 4000);
    assert_eq!(lines[1]["sheets"], 1);
    assert_eq!(lines[3]["pages"], 2);
    // The step's own time: the same step keeps its start, a new one starts
    // again.
    assert_eq!(lines[0]["step_ms"], 0);
    assert_eq!(lines[1]["step_ms"], 4000);
    assert_eq!(lines[2]["step_ms"], 0);
    assert_eq!(lines[5]["elapsed_ms"], 46_000, "frozen at the end");
    // Closed with a delivered end: the grace and the allowance.
    assert_eq!(rig.supervisor.open_generation(), None);
    assert_eq!(
        rig.supervisor.deadline(),
        Some(rig.at(10000) + GRACE + ALLOWANCE)
    );
    assert!(rig.log.lines().is_empty(), "{:?}", rig.log.lines());
}

#[test]
fn a_helper_that_ends_after_its_close_is_reaped_and_not_killed() {
    let mut rig = Rig::new();
    let g = rig.latest.begin();
    rig.live(g, 1, Step::Feeding, Count::None);
    rig.run(0);
    rig.end(g, 2, Outcome::FeederEmpty);
    rig.run(1000);
    rig.shared.set(0, |helper| helper.exited = true);
    rig.run(1500);
    assert_eq!(rig.supervisor.shown_generation(), None);
    assert_eq!(rig.supervisor.deadline(), None, "nothing more to wait for");
    assert!(!rig.calls().iter().any(|call| matches!(call, Call::Kill(_))));
    assert!(rig.log.lines().is_empty());
}

#[test]
fn a_helper_still_there_after_the_open_menu_grace_and_allowance_is_killed() {
    let mut rig = Rig::new();
    let g = rig.latest.begin();
    rig.live(g, 1, Step::RecognisingText, pages(1));
    rig.run(0);
    rig.end(g, 2, Outcome::Saved);
    rig.run(10000);
    let deadline = 10_000 + ms(GRACE + ALLOWANCE);
    rig.run(deadline - 1);
    assert!(!rig.calls().contains(&Call::Kill(0)), "not before");
    rig.run(deadline);
    assert_eq!(rig.calls().last(), Some(&Call::Kill(0)));
    assert_eq!(rig.supervisor.shown_generation(), None);
    assert_eq!(
        rig.log.lines(),
        ["progress display: the helper did not end in time; it was killed"]
    );
}

#[test]
fn a_slow_start_during_which_the_job_ended_shows_only_its_end() {
    // The job ends while the helper starts: the stale live line is not
    // written, the end is, and the pipe closes.
    let (mut launcher, shared) = FakeLauncher::new();
    let latest = Arc::new(Latest::new());
    let during = Arc::clone(&latest);
    launcher.during = Some(Box::new(move || {
        let mut last = Snapshot {
            generation: 1,
            sequence: 2,
            kind: Kind::Live,
            step: Step::Feeding,
            count: Count::None,
            started: Instant::now(),
            terminal: None,
        };
        last.terminal = Some(Terminal {
            outcome: Outcome::Attention(Attention::DidNotFinish),
            elapsed: Duration::from_secs(3),
        });
        during.replace(last);
        during.seal(1);
    }));
    let log = Arc::new(Lines::default());
    let mut supervisor = Supervisor::new(launcher, logging_to(&log));
    let g = latest.begin();
    latest.replace(Snapshot {
        generation: g,
        sequence: 1,
        kind: Kind::Live,
        step: Step::Feeding,
        count: Count::None,
        started: Instant::now(),
        terminal: None,
    });
    let now = Instant::now();
    supervisor.handle(latest.take(), &*latest, now);
    let after = Instant::now();
    let calls = shared.calls();
    assert_eq!(calls.len(), 3, "{calls:?}");
    assert_eq!(calls[0], Call::Launch(0));
    let Call::Line(0, line, Sent::Written) = &calls[1] else {
        panic!("{calls:?}");
    };
    assert_eq!(line["result"], "attention");
    assert_eq!(line["attention"], "did_not_finish");
    assert_eq!(calls[2], Call::Close(0));
    // The grace counts from when the end was written, after the start.
    let deadline = supervisor.deadline().unwrap();
    assert!(deadline >= now + GRACE + ALLOWANCE);
    assert!(deadline <= after + GRACE + ALLOWANCE);
}

#[test]
fn a_generation_sealed_before_its_helper_would_start_starts_none() {
    let mut rig = Rig::new();
    let g = rig.latest.begin();
    let live = rig.snapshot(g, 1, Step::Feeding, Count::None);
    rig.latest.seal(g);
    // `wait` gave the live snapshot just before the seal.
    rig.give(live, 0);
    assert!(rig.calls().is_empty(), "{:?}", rig.calls());
}

#[test]
fn a_stalled_pipe_keeps_only_the_newest_snapshot_and_the_end_closes_instead() {
    let mut rig = Rig::new();
    let g = rig.latest.begin();
    rig.live(g, 1, Step::Feeding, Count::None);
    rig.run(0);
    rig.shared.set(0, |helper| helper.full = true);
    rig.live(g, 2, Step::Feeding, sheets(1));
    rig.run(1000);
    assert_eq!(rig.supervisor.deadline(), Some(rig.at(1000) + RETRY));
    rig.live(g, 3, Step::Feeding, sheets(2));
    rig.run(1200);
    rig.live(g, 4, Step::Feeding, sheets(3));
    rig.run(1300);
    // Before the retry: nothing is tried.
    rig.run(1300 + ms(RETRY) - 1);
    rig.shared.set(0, |helper| helper.full = false);
    rig.run(1300 + ms(RETRY));
    // Still no room at the end: closed without it.
    rig.shared.set(0, |helper| helper.full = true);
    rig.live(g, 5, Step::PreparingPages, sheets(3));
    rig.run(2000);
    rig.end(g, 6, Outcome::Saved);
    rig.run(3000);
    assert_eq!(
        rig.summary(),
        [
            "launch 0",
            "0: 1 feeding",
            "0: 2 feeding (full)",
            "0: 3 feeding (full)",
            "0: 4 feeding (full)",
            "0: 4 feeding",
            "0: 5 preparing_pages (full)",
            "0: 6 saved (full)",
            "close 0",
        ]
    );
    // The retried line was made when it was retried.
    let retried = rig.shared.written(0)[1].clone();
    assert_eq!(retried["sheets"], 3);
    assert_eq!(retried["elapsed_ms"], 1300 + ms(RETRY));
    // No grace without a delivered end.
    assert_eq!(rig.supervisor.deadline(), Some(rig.at(3000) + ALLOWANCE));
    assert_eq!(
        rig.log.lines(),
        [
            "progress display: the helper is not reading its input; it is closed without the \
             job's end"
        ]
    );
}

#[test]
fn stale_snapshots_and_other_generations_ends_show_nothing() {
    let mut rig = Rig::new();
    let g1 = rig.latest.begin();
    rig.live(g1, 1, Step::Feeding, Count::None);
    rig.run(0);
    let old = rig.snapshot(g1, 2, Step::Feeding, sheets(1));
    let g2 = rig.latest.begin();
    rig.live(g2, 1, Step::Feeding, Count::None);
    rig.run(1000);
    // Generation 1's snapshot and end, come late: obsolete.
    rig.give(old, 1500);
    let mut old_end = old;
    old_end.sequence = 3;
    old_end.terminal = Some(Terminal {
        outcome: Outcome::Saved,
        elapsed: Duration::from_secs(1),
    });
    rig.give(old_end, 1600);
    // An older sequence of the generation shown is the slot's to refuse;
    // the helper drops one too. A result of a generation never shown
    // starts nothing.
    let g3 = rig.latest.begin();
    rig.end(g3, 1, Outcome::Attention(Attention::CouldNotStart));
    rig.run(2000);
    assert_eq!(
        rig.summary(),
        [
            "launch 0",
            "0: 1 feeding",
            "retire 0",
            "launch 1",
            "1: 1 feeding",
            "retire 1"
        ]
    );
    // Generation 2 lost its job when 3 began: its helper goes at once.
    assert_eq!(rig.supervisor.shown_generation(), None);
}

#[test]
fn a_missing_helper_costs_its_generation_one_log_line_and_the_next_tries_again() {
    let (launcher, shared) = FakeLauncher::new();
    shared
        .lock()
        .launches
        .push_back(Err(NotShown::Missing(PathBuf::from(
            "/nowhere/scand-progress",
        ))));
    let mut rig = Rig::with((launcher, shared));
    rig.kind = Kind::Recovery;
    let g1 = rig.latest.begin();
    rig.live(g1, 1, Step::CountingSheets, sheets(2));
    rig.run(0);
    rig.live(g1, 2, Step::CheckingBlanks, sheets(2));
    rig.run(1000);
    rig.live(g1, 3, Step::RecognisingText, pages(2));
    rig.run(2000);
    rig.end(g1, 4, Outcome::Attention(Attention::DidNotFinish));
    rig.run(3000);
    assert_eq!(rig.summary(), ["refused"]);
    assert_eq!(rig.log.lines().len(), 1);
    assert!(
        rig.log.lines()[0].starts_with(
            "progress display: the helper is not installed (/nowhere/scand-progress is missing"
        ),
        "{:?}",
        rig.log.lines()
    );
    assert!(rig.log.lines()[0].ends_with("; no menu bar item for this job"));
    // The retry of the recovery, two seconds on: a new generation.
    let g2 = rig.latest.begin();
    rig.live(g2, 1, Step::CountingSheets, sheets(2));
    rig.run(5000);
    assert_eq!(
        rig.summary(),
        ["refused", "launch 0", "0: 1 counting_sheets"]
    );
    assert_eq!(rig.shared.written(0)[0]["kind"], "recovery");
}

#[test]
fn a_broken_pipe_ends_its_generation_s_display_with_no_new_helper() {
    let mut rig = Rig::new();
    let g1 = rig.latest.begin();
    rig.live(g1, 1, Step::Feeding, Count::None);
    rig.run(0);
    // The helper refused a line and went: its pipe is broken.
    rig.shared.set(0, |helper| helper.gone = true);
    rig.live(g1, 2, Step::Feeding, sheets(1));
    rig.run(1000);
    rig.live(g1, 3, Step::PreparingPages, sheets(1));
    rig.run(2000);
    rig.end(g1, 4, Outcome::Saved);
    rig.run(2500);
    // Before its deadline (closed at 1000, with the allowance).
    let g2 = rig.latest.begin();
    rig.live(g2, 1, Step::Feeding, Count::None);
    rig.run(2800);
    assert_eq!(
        rig.summary(),
        [
            "launch 0",
            "0: 1 feeding",
            "0: 2 feeding (gone)",
            "close 0",
            "retire 0",
            "launch 1",
            "1: 1 feeding",
        ]
    );
    assert_eq!(
        rig.log.lines(),
        ["progress display: the helper ended unexpectedly; no menu bar item until the next job"]
    );
}

#[test]
fn a_crashed_helper_is_reaped_logged_once_and_not_replaced_in_its_generation() {
    let mut rig = Rig::new();
    let g1 = rig.latest.begin();
    rig.live(g1, 1, Step::RecognisingText, pages(4));
    rig.run(0);
    rig.shared.set(0, |helper| helper.exited = true);
    // Whatever wakes the supervisor next finds it gone (here a seal of
    // nothing new: a timeout).
    rig.run(30000);
    assert_eq!(rig.supervisor.shown_generation(), None);
    rig.live(g1, 2, Step::BuildingPdf, pages(4));
    rig.run(31000);
    rig.end(g1, 3, Outcome::Saved);
    rig.run(32000);
    assert_eq!(rig.summary(), ["launch 0", "0: 1 recognising_text"]);
    assert_eq!(rig.log.lines().len(), 1);
    let g2 = rig.latest.begin();
    rig.live(g2, 1, Step::Feeding, Count::None);
    rig.run(40000);
    assert_eq!(rig.shared.launched(), 2);
}

#[test]
fn the_next_job_at_once_retires_the_helper_in_its_grace_before_starting_its_own() {
    let mut rig = Rig::new();
    let g1 = rig.latest.begin();
    rig.live(g1, 1, Step::BuildingPdf, pages(1));
    rig.run(0);
    rig.end(g1, 2, Outcome::Saved);
    rig.run(1000);
    let g2 = rig.latest.begin();
    rig.live(g2, 1, Step::Feeding, Count::None);
    rig.run(1100);
    assert_eq!(
        rig.summary(),
        [
            "launch 0",
            "0: 1 building_pdf",
            "0: 2 saved",
            "close 0",
            "retire 0",
            "launch 1",
            "1: 1 feeding",
        ]
    );
    assert_eq!(rig.supervisor.open_generation(), Some(g2));
}

#[test]
fn a_generation_sealed_without_its_end_closes_the_pipe_at_once_with_no_grace() {
    // The tracker was dropped, or the worker lost its job: no terminal.
    let mut rig = Rig::new();
    let g = rig.latest.begin();
    rig.live(g, 1, Step::RecognisingText, pages(2));
    rig.run(0);
    rig.latest.seal(g);
    rig.run(3000);
    assert_eq!(
        rig.summary(),
        ["launch 0", "0: 1 recognising_text", "close 0"]
    );
    assert_eq!(rig.supervisor.deadline(), Some(rig.at(3000) + ALLOWANCE));
    rig.run(3000 + ms(ALLOWANCE));
    assert_eq!(rig.calls().last(), Some(&Call::Kill(0)));
}

#[test]
fn shutting_down_shuts_the_helper_down_by_the_deadline() {
    let mut rig = Rig::new();
    let g = rig.latest.begin();
    rig.live(g, 1, Step::Feeding, Count::None);
    rig.run(0);
    rig.supervisor
        .shut_down(None, &rig.latest, rig.at(0) + SHUTDOWN_WAIT);
    assert_eq!(rig.summary(), ["launch 0", "0: 1 feeding", "shut down 0"]);
    assert_eq!(rig.supervisor.shown_generation(), None);
}

#[test]
fn the_worker_s_end_writes_the_job_s_end_it_had_not_written_before_the_helper_goes() {
    // The job ended (terminal and seal) just before the stop: the terminal
    // is still in the slot, or the last `wait` returned it.
    for in_got in [false, true] {
        let mut rig = Rig::new();
        let g = rig.latest.begin();
        rig.live(g, 1, Step::RecognisingText, pages(2));
        rig.run(0);
        rig.end(g, 2, Outcome::Saved);
        let got = in_got.then(|| rig.latest.take()).flatten();
        rig.set(4000);
        rig.supervisor
            .shut_down(got, &rig.latest, rig.at(4000) + SHUTDOWN_WAIT);
        assert_eq!(
            rig.summary(),
            [
                "launch 0",
                "0: 1 recognising_text",
                "0: 2 saved",
                "shut down 0"
            ],
            "in got: {in_got}"
        );
    }
    // Nothing else is written: not a live snapshot, not another
    // generation's end, not an end already written.
    let mut rig = Rig::new();
    let g = rig.latest.begin();
    rig.live(g, 1, Step::RecognisingText, pages(2));
    rig.run(0);
    rig.live(g, 2, Step::BuildingPdf, pages(2));
    rig.supervisor
        .shut_down(None, &rig.latest, rig.at(0) + SHUTDOWN_WAIT);
    let mut other = rig.snapshot(g + 1, 1, Step::BuildingPdf, pages(1));
    other.terminal = Some(Terminal {
        outcome: Outcome::Saved,
        elapsed: Duration::from_secs(1),
    });
    let mut rig2 = Rig::new();
    let g2 = rig2.latest.begin();
    rig2.live(g2, 1, Step::Feeding, Count::None);
    rig2.run(0);
    rig2.supervisor
        .shut_down(Some(other), &rig2.latest, rig2.at(0) + SHUTDOWN_WAIT);
    let mut rig3 = Rig::new();
    let g3 = rig3.latest.begin();
    rig3.live(g3, 1, Step::Feeding, Count::None);
    rig3.run(0);
    rig3.end(g3, 2, Outcome::FeederEmpty);
    rig3.run(100);
    rig3.supervisor
        .shut_down(None, &rig3.latest, rig3.at(100) + SHUTDOWN_WAIT);
    assert_eq!(
        rig.summary(),
        ["launch 0", "0: 1 recognising_text", "shut down 0"]
    );
    assert_eq!(rig2.summary(), ["launch 0", "0: 1 feeding", "shut down 0"]);
    assert_eq!(
        rig3.summary(),
        [
            "launch 0",
            "0: 1 feeding",
            "0: 2 feeder_empty",
            "close 0",
            "shut down 0"
        ]
    );
}

#[test]
fn a_newer_generation_begun_ends_the_older_one_s_grace_before_it_shows_anything() {
    // The next job has begun but not yet connected (or fails before its
    // first snapshot): the previous result's grace ends now.
    let mut rig = Rig::new();
    let g1 = rig.latest.begin();
    rig.live(g1, 1, Step::BuildingPdf, pages(1));
    rig.run(0);
    rig.end(g1, 2, Outcome::Saved);
    rig.run(1000);
    assert_eq!(
        rig.supervisor.deadline(),
        Some(rig.at(1000) + GRACE + ALLOWANCE)
    );
    let _g2 = rig.latest.begin();
    rig.run(1500);
    assert_eq!(
        rig.summary(),
        [
            "launch 0",
            "0: 1 building_pdf",
            "0: 2 saved",
            "close 0",
            "retire 0"
        ]
    );
    assert_eq!(rig.supervisor.shown_generation(), None);
    assert_eq!(rig.supervisor.deadline(), None);

    // A newer generation whose first snapshot was replaced by its result
    // before the supervisor looked: no helper of its own, and the older
    // one goes all the same.
    let mut rig = Rig::new();
    let g1 = rig.latest.begin();
    rig.live(g1, 1, Step::Feeding, sheets(2));
    rig.run(0);
    let g2 = rig.latest.begin();
    rig.live(g2, 1, Step::Feeding, Count::None);
    rig.end(g2, 2, Outcome::Attention(Attention::DidNotFinish));
    rig.run(500);
    assert_eq!(rig.summary(), ["launch 0", "0: 1 feeding", "retire 0"]);
    assert_eq!(rig.supervisor.shown_generation(), None);
    assert!(rig.log.lines().is_empty(), "{:?}", rig.log.lines());
}

#[test]
fn the_first_line_is_made_when_it_is_written_after_a_slow_start() {
    let mut rig = Rig::new();
    // The helper takes 3 s to start.
    let clock = Arc::clone(&rig.clock);
    rig.supervisor.launcher.during = Some(Box::new(move || {
        *clock.lock().unwrap() += Duration::from_secs(3);
    }));
    let g = rig.latest.begin();
    rig.live(g, 1, Step::Feeding, Count::None);
    rig.run(1000);
    let first = &rig.shared.written(0)[0];
    assert_eq!(first["elapsed_ms"], 4000, "{first}");
    assert_eq!(first["step_ms"], 0, "{first}");
    rig.live(g, 2, Step::Feeding, sheets(1));
    rig.run(5000);
    let second = &rig.shared.written(0)[1];
    assert_eq!(second["elapsed_ms"], 5000, "{second}");
    assert_eq!(
        second["step_ms"], 1000,
        "the step began when it was written"
    );
}

// ---- the thread ------------------------------------------------------------------------------------------------

/// Run `f` and how long it took.
fn timed(f: impl FnOnce()) -> Duration {
    let started = Instant::now();
    f();
    started.elapsed()
}

#[test]
fn a_job_never_waits_for_a_display_that_is_slow_to_start() {
    let (mut launcher, shared) = FakeLauncher::new();
    let (release, gate) = mpsc::channel();
    let (entered, launching) = mpsc::channel();
    launcher.gate = Some(gate);
    launcher.entered = Some(entered);
    let latest = Arc::new(Latest::new());
    let log: Arc<dyn Log> = Arc::new(Lines::default());
    let thread = start(Arc::clone(&latest), launcher, &log).unwrap();
    // A whole job while the helper's start hangs.
    let mut slowest = Duration::ZERO;
    let total = timed(|| {
        let g = latest.begin();
        let started = Instant::now();
        for sequence in 1..=200 {
            let step = if sequence < 100 {
                Step::Feeding
            } else {
                Step::RecognisingText
            };
            let snapshot = Snapshot {
                generation: g,
                sequence,
                kind: Kind::Live,
                step,
                count: sheets(u32::try_from(sequence).unwrap()),
                started,
                terminal: None,
            };
            slowest = slowest.max(timed(|| latest.replace(snapshot)));
            if sequence == 1 {
                // The rest comes while the supervisor is inside the launch.
                launching.recv_timeout(Duration::from_secs(10)).unwrap();
            }
        }
        let mut last = Snapshot {
            generation: g,
            sequence: 201,
            kind: Kind::Live,
            step: Step::BuildingPdf,
            count: pages(3),
            started,
            terminal: None,
        };
        last.terminal = Some(Terminal {
            outcome: Outcome::Saved,
            elapsed: started.elapsed(),
        });
        slowest = slowest.max(timed(|| latest.replace(last)));
        slowest = slowest.max(timed(|| latest.seal(g)));
    });
    assert!(
        slowest < Duration::from_millis(20),
        "a producer call took {slowest:?}"
    );
    assert!(total < Duration::from_secs(1), "the job took {total:?}");
    assert_eq!(shared.launched(), 0, "the helper is still starting");
    release.send(()).unwrap();
    // Once started it is given the end only, and closed.
    let until = Instant::now() + Duration::from_secs(5);
    while !shared.calls().contains(&Call::Close(0)) {
        assert!(Instant::now() < until, "{:?}", shared.calls());
        thread::sleep(Duration::from_millis(5));
    }
    let written = shared.written(0);
    assert_eq!(written.len(), 1, "{written:?}");
    assert_eq!(written[0]["result"], "saved");
    drop(thread);
    assert_eq!(shared.calls().last(), Some(&Call::ShutDown(0)));
}

#[test]
fn dropping_the_thread_stops_it_at_once_and_retires_its_helper() {
    let (launcher, shared) = FakeLauncher::new();
    let latest = Arc::new(Latest::new());
    let log: Arc<dyn Log> = Arc::new(Lines::default());
    let thread = start(Arc::clone(&latest), launcher, &log).unwrap();
    let g = latest.begin();
    latest.replace(Snapshot {
        generation: g,
        sequence: 1,
        kind: Kind::Live,
        step: Step::Feeding,
        count: Count::None,
        started: Instant::now(),
        terminal: None,
    });
    let until = Instant::now() + Duration::from_secs(5);
    while shared.written(0).is_empty() {
        assert!(Instant::now() < until);
        thread::sleep(Duration::from_millis(5));
    }
    // The thread now sleeps with no deadline: the drop must wake it.
    let stopping = timed(|| drop(thread));
    assert!(stopping < Duration::from_secs(1), "{stopping:?}");
    let calls = shared.calls();
    assert_eq!(calls.len(), 3, "{calls:?}");
    assert_eq!(calls[0], Call::Launch(0));
    assert!(matches!(calls[1], Call::Line(0, _, Sent::Written)));
    assert_eq!(calls[2], Call::ShutDown(0));
}

#[test]
fn the_worker_s_end_waits_at_most_its_bound_for_a_helper_start_that_never_returns() {
    let (mut launcher, shared) = FakeLauncher::new();
    let (release, gate) = mpsc::channel::<()>();
    let (entered, launching) = mpsc::channel();
    launcher.gate = Some(gate);
    launcher.entered = Some(entered);
    let latest = Arc::new(Latest::new());
    let log: Arc<dyn Log> = Arc::new(Lines::default());
    let thread = start(Arc::clone(&latest), launcher, &log).unwrap();
    let g = latest.begin();
    latest.replace(Snapshot {
        generation: g,
        sequence: 1,
        kind: Kind::Live,
        step: Step::Feeding,
        count: Count::None,
        started: Instant::now(),
        terminal: None,
    });
    launching.recv_timeout(Duration::from_secs(10)).unwrap();
    // The start never returns while the worker ends.
    let stopping = timed(|| drop(thread));
    assert!(
        stopping < SHUTDOWN_WAIT + Duration::from_millis(300),
        "{stopping:?}"
    );
    assert!(
        stopping + Duration::from_millis(50) >= SHUTDOWN_WAIT,
        "{stopping:?}"
    );
    // When it does return, the helper it started is given nothing and shut
    // down by the thread left behind.
    drop(release);
    let until = Instant::now() + Duration::from_secs(5);
    while !shared.calls().contains(&Call::ShutDown(0)) {
        assert!(Instant::now() < until, "{:?}", shared.calls());
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(shared.calls(), [Call::Launch(0), Call::ShutDown(0)]);
}

/// A log whose writes block until it is opened (a daemon that does not
/// read the worker's log pipe).
struct Blocked {
    open: std::sync::Mutex<mpsc::Receiver<()>>,
    lines: Lines,
}

impl Log for Blocked {
    fn line(&self, text: &str) {
        let _ = self.open.lock().unwrap().recv();
        self.lines.line(text);
    }
}

#[test]
fn a_log_that_blocks_holds_up_neither_the_display_nor_its_stop() {
    let (launcher, shared) = FakeLauncher::new();
    shared
        .lock()
        .launches
        .push_back(Err(NotShown::Missing(PathBuf::from("/nowhere"))));
    let (opener, open) = mpsc::channel::<()>();
    let blocked = Arc::new(Blocked {
        open: std::sync::Mutex::new(open),
        lines: Lines::default(),
    });
    let log: Arc<dyn Log> = Arc::clone(&blocked) as Arc<dyn Log>;
    let latest = Arc::new(Latest::new());
    let thread = start(Arc::clone(&latest), launcher, &log).unwrap();
    let live = |generation, sequence| Snapshot {
        generation,
        sequence,
        kind: Kind::Live,
        step: Step::Feeding,
        count: Count::None,
        started: Instant::now(),
        terminal: None,
    };
    // The first generation's helper is missing: a diagnostic, whose write
    // blocks.
    let g1 = latest.begin();
    latest.replace(live(g1, 1));
    let until = Instant::now() + Duration::from_secs(5);
    while !shared.calls().contains(&Call::Refused) {
        assert!(Instant::now() < until);
        thread::sleep(Duration::from_millis(5));
    }
    latest.seal(g1);
    // The next one is shown all the same, and its broken pipe closes it
    // though its diagnostic cannot be written either.
    let g2 = latest.begin();
    latest.replace(live(g2, 1));
    while shared.written(0).is_empty() {
        assert!(Instant::now() < until, "{:?}", shared.calls());
        thread::sleep(Duration::from_millis(5));
    }
    shared.set(0, |helper| helper.gone = true);
    latest.replace(live(g2, 2));
    while !shared.calls().contains(&Call::Close(0)) {
        assert!(Instant::now() < until, "{:?}", shared.calls());
        thread::sleep(Duration::from_millis(5));
    }
    let stopping = timed(|| drop(thread));
    assert!(stopping < SHUTDOWN_WAIT, "{stopping:?}");
    // Once the log is read again, the diagnostics are written.
    drop(opener);
    while blocked.lines.lines().len() < 2 {
        assert!(Instant::now() < until, "{:?}", blocked.lines.lines());
        thread::sleep(Duration::from_millis(5));
    }
    assert!(blocked.lines.lines()[0].contains("/nowhere"));
    assert!(blocked.lines.lines()[1].contains("ended unexpectedly"));
}

// ---- the real process, with scripts for the helper ------------------------------------------------------------

/// An executable shell script in `dir`.
fn script(dir: &Scratch, name: &str, body: &str) -> PathBuf {
    let path = dir.path(name);
    fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    path
}

/// `path`'s text once it exists (written to a temporary and renamed by the
/// script), waiting at most 10 s.
fn wait_for_file(path: &Path) -> String {
    let until = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(text) = fs::read_to_string(path) {
            return text;
        }
        assert!(Instant::now() < until, "{} never came", path.display());
        thread::sleep(Duration::from_millis(5));
    }
}

/// Whether process `pid` is gone (reaped: a zombie still counts as there)
/// within 5 s.
fn gone(pid: i32) -> bool {
    let until = Instant::now() + Duration::from_secs(5);
    while Instant::now() < until {
        if test_kill_process(Pid::from_raw(pid).unwrap()).is_err() {
            return true;
        }
        thread::sleep(Duration::from_millis(5));
    }
    false
}

/// Write `pid` of the shell to `file` atomically (a script fragment).
fn pid_to(file: &Path) -> String {
    format!("echo $$ > '{0}.tmp' && mv '{0}.tmp' '{0}'", file.display())
}

fn live(generation: u64, sequence: u64, step: Step, started: Instant) -> Snapshot {
    Snapshot {
        generation,
        sequence,
        kind: Kind::Live,
        step,
        count: Count::None,
        started,
        terminal: None,
    }
}

/// Handle wake-ups until `done`, at most 10 s.
fn run_until<L: Launcher>(
    supervisor: &mut Supervisor<L>,
    latest: &Latest,
    mut done: impl FnMut(&Supervisor<L>) -> bool,
) {
    let until = Instant::now() + Duration::from_secs(10);
    while !done(supervisor) {
        assert!(Instant::now() < until, "not done within 10 s");
        thread::sleep(Duration::from_millis(5));
        supervisor.handle(None, latest, Instant::now());
    }
}

#[test]
fn the_helper_reads_its_lines_with_a_minimal_environment_and_sees_the_end_of_input() {
    let dir = Scratch::new("display-process");
    let out = dir.path("out");
    let seen = dir.path("seen");
    let path = script(
        &dir,
        "helper",
        &format!(
            r#"quiet=no
[ -c /dev/fd/1 ] && [ -c /dev/fd/2 ] && quiet=quiet
cat > '{out}'
{{ env; echo "cwd=$(pwd)"; echo "args=$#"; echo "$quiet"; }} > '{seen}.tmp'
mv '{seen}.tmp' '{seen}'"#,
            out = out.display(),
            seen = seen.display()
        ),
    );
    let latest = Latest::new();
    let log = Arc::new(Lines::default());
    let mut supervisor = Supervisor::new(ProcessLauncher::at(path), logging_to(&log));
    let t0 = Instant::now();
    let g = latest.begin();
    latest.replace(live(g, 1, Step::Feeding, t0));
    supervisor.handle(latest.take(), &latest, Instant::now());
    latest.replace(live(g, 2, Step::PreparingPages, t0));
    supervisor.handle(latest.take(), &latest, Instant::now());
    let mut last = live(g, 3, Step::PreparingPages, t0);
    last.terminal = Some(Terminal {
        outcome: Outcome::Paused,
        elapsed: Duration::from_millis(1500),
    });
    latest.replace(last);
    latest.seal(g);
    supervisor.handle(latest.take(), &latest, Instant::now());
    // The end of input reached it: it wrote what it saw and ended.
    let seen = wait_for_file(&seen);
    run_until(&mut supervisor, &latest, |s| s.shown_generation().is_none());
    let text = fs::read_to_string(&out).unwrap();
    let lines: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(lines.len(), 3, "{text}");
    assert_eq!(lines[0]["step"], "feeding");
    assert_eq!(lines[1]["step"], "preparing_pages");
    assert_eq!(lines[2]["result"], "paused");
    assert_eq!(lines[2]["elapsed_ms"], 1500);
    // Nothing but PATH and HOME (and what the shell sets itself), no
    // arguments, the root folder, output and errors discarded.
    let variables: Vec<&str> = seen
        .lines()
        .filter_map(|line| line.split_once('=').map(|(name, _)| name))
        .filter(|name| !["PWD", "SHLVL", "_", "OLDPWD", "cwd", "args"].contains(name))
        .collect();
    let mut expected = vec!["PATH"];
    if std::env::var_os("HOME").is_some() {
        expected.push("HOME");
    }
    let mut sorted = variables.clone();
    sorted.sort_unstable();
    expected.sort_unstable();
    assert_eq!(sorted, expected, "{seen}");
    assert!(seen.contains("PATH=/usr/bin:/bin\n"), "{seen}");
    assert!(seen.contains("cwd=/\n"), "{seen}");
    assert!(seen.contains("args=0\n"), "{seen}");
    assert!(seen.contains("quiet\n"), "{seen}");
    assert!(log.lines().is_empty(), "{:?}", log.lines());
}

#[test]
fn no_descriptor_of_the_worker_reaches_the_helper() {
    let dir = Scratch::new("display-fds");
    // Descriptors as a library might leave them, not close-on-exec: a
    // stand-in for a spool file, the scanner's socket, and a pipe of the
    // daemon's protocol.
    let spool_file = fs::File::create(dir.path("spool-side.jpg")).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let scanner = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (protocol_read, protocol_write) = std::io::pipe().unwrap();
    let leaked = [
        rustix::io::dup(&spool_file).unwrap(),
        rustix::io::dup(&scanner).unwrap(),
        rustix::io::dup(&protocol_write).unwrap(),
    ];
    for fd in &leaked {
        assert!(
            !rustix::io::fcntl_getfd(fd)
                .unwrap()
                .contains(rustix::io::FdFlags::CLOEXEC)
        );
    }
    let numbers: Vec<i32> = leaked.iter().map(AsRawFd::as_raw_fd).collect();
    let (peer, _) = listener.accept().unwrap();
    peer.set_nonblocking(true).unwrap();
    rustix::fs::fcntl_setfl(&protocol_read, rustix::fs::OFlags::NONBLOCK).unwrap();
    let report = dir.path("report");
    // The helper writes through each number, and the other end of each
    // descriptor tells whether it reached it. Whether a number is merely
    // open in the helper says nothing: `/bin/sh` keeps descriptors of its
    // own (10, for one), which the numbers can match.
    let mut probes = String::new();
    for n in &numbers {
        let _ = writeln!(probes, "( printf 'x' >&{n} ) >/dev/null 2>&1");
    }
    let path = script(
        &dir,
        "helper",
        &format!(
            "{probes}echo done > '{0}.tmp'\nmv '{0}.tmp' '{0}'\ncat >/dev/null",
            report.display()
        ),
    );
    let reached = || {
        let mut byte = [0_u8; 1];
        let socket = std::io::Read::read(&mut &peer, &mut byte).is_ok();
        let pipe = rustix::io::read(&protocol_read, &mut byte).is_ok();
        let file = !fs::read(dir.path("spool-side.jpg")).unwrap().is_empty();
        [file, socket, pipe]
    };
    let mut helper = ProcessLauncher::at(path.clone()).launch().unwrap();
    wait_for_file(&report);
    assert_eq!(reached(), [false; 3], "a descriptor reached the helper");
    helper.retire();
    assert!(helper.exited());
    // The script does write through them when they are inherited.
    fs::remove_file(&report).unwrap();
    let plain = std::process::Command::new(&path)
        .stdin(std::process::Stdio::null())
        .status()
        .unwrap();
    assert!(plain.success());
    assert_eq!(reached(), [true; 3]);
    drop((leaked, protocol_write, scanner, spool_file));
}

#[test]
fn the_helper_cannot_hold_the_worker_lease() {
    let dir = Scratch::new("display-lease");
    let lease_path = crate::daemon::lease::worker_lease(&dir.path("spool"));
    let held = crate::daemon::lease::try_take(&lease_path)
        .unwrap()
        .unwrap();
    let started = dir.path("started");
    let path = script(
        &dir,
        "helper",
        &format!("{}\ncat >/dev/null", pid_to(&started)),
    );
    let mut helper = ProcessLauncher::at(path).launch().unwrap();
    wait_for_file(&started);
    drop(held);
    assert_eq!(
        crate::daemon::lease::probe(&lease_path).unwrap(),
        crate::daemon::lease::State::Free,
        "the running helper holds the lease"
    );
    helper.retire();
}

#[test]
fn a_later_child_of_the_worker_cannot_keep_the_display_pipe_open() {
    let dir = Scratch::new("display-later-child");
    let eof = dir.path("eof");
    let path = script(
        &dir,
        "helper",
        &format!(
            "cat >/dev/null\necho eof > '{0}.tmp'\nmv '{0}.tmp' '{0}'",
            eof.display()
        ),
    );
    let mut helper = ProcessLauncher::at(path).launch().unwrap();
    // A child started afterwards, as std starts them (it inherits every
    // descriptor not marked close-on-exec), that outlives the close.
    let mut later = std::process::Command::new("/bin/sleep")
        .arg("30")
        .spawn()
        .unwrap();
    let closed = Instant::now();
    helper.close();
    wait_for_file(&eof);
    assert!(
        closed.elapsed() < Duration::from_secs(5),
        "the end of input waited for the later child"
    );
    assert!(
        later.try_wait().unwrap().is_none(),
        "the later child still runs"
    );
    let _ = later.kill();
    let _ = later.wait();
    helper.retire();
}

#[test]
fn a_helper_that_never_reads_fills_its_pipe_without_holding_anyone_up_and_is_killed() {
    let dir = Scratch::new("display-stalled");
    let pid_file = dir.path("pid");
    let path = script(
        &dir,
        "helper",
        &format!("{}\nexec sleep 60", pid_to(&pid_file)),
    );
    let latest = Latest::new();
    let log = Arc::new(Lines::default());
    let mut supervisor = Supervisor::new(ProcessLauncher::at(path), logging_to(&log));
    let t0 = Instant::now();
    let g = latest.begin();
    // The first snapshot starts the helper (a spawn, timed by nothing
    // here); then far more than a pipe holds.
    latest.replace(live(g, 1, Step::Feeding, t0));
    supervisor.handle(latest.take(), &latest, Instant::now());
    let mut slowest = Duration::ZERO;
    for sequence in 2..=3000 {
        latest.replace(live(g, sequence, Step::Feeding, t0));
        slowest = slowest.max(timed(|| {
            supervisor.handle(latest.take(), &latest, Instant::now());
        }));
    }
    assert!(
        slowest < Duration::from_millis(100),
        "a write waited: {slowest:?}"
    );
    assert!(
        supervisor.deadline().is_some(),
        "a snapshot is held for a retry"
    );
    let pid: i32 = wait_for_file(&pid_file).trim().parse().unwrap();
    let mut last = live(g, 3001, Step::Feeding, t0);
    last.terminal = Some(Terminal {
        outcome: Outcome::FeederEmpty,
        elapsed: Duration::from_secs(1),
    });
    latest.replace(last);
    latest.seal(g);
    let now = Instant::now();
    supervisor.handle(latest.take(), &latest, now);
    assert_eq!(
        supervisor.deadline(),
        Some(now + ALLOWANCE),
        "closed instead"
    );
    // It ignores the end of its input; at the deadline it is killed.
    let killing = timed(|| supervisor.handle(None, &latest, now + ALLOWANCE));
    assert!(
        killing < KILL_WAIT + Duration::from_millis(500),
        "{killing:?}"
    );
    assert_eq!(supervisor.shown_generation(), None);
    assert!(gone(pid), "the helper was not reaped");
    assert_eq!(
        log.lines(),
        [
            "progress display: the helper is not reading its input; it is closed without the \
             job's end",
            "progress display: the helper did not end in time; it was killed",
        ]
    );
}

#[test]
fn a_helper_that_crashes_is_reaped_and_the_worker_survives_its_broken_pipe() {
    let dir = Scratch::new("display-crash");
    let pid_file = dir.path("pid");
    // Reads one line, then fails.
    let path = script(
        &dir,
        "helper",
        &format!("{}\nread line\nexit 1", pid_to(&pid_file)),
    );
    let latest = Latest::new();
    let log = Arc::new(Lines::default());
    let mut supervisor = Supervisor::new(ProcessLauncher::at(path), logging_to(&log));
    let t0 = Instant::now();
    let g = latest.begin();
    latest.replace(live(g, 1, Step::Feeding, t0));
    supervisor.handle(latest.take(), &latest, Instant::now());
    let pid: i32 = wait_for_file(&pid_file).trim().parse().unwrap();
    // Lines go on until its end is seen: on a write (a broken pipe) or when
    // the supervisor looks.
    let mut sequence = 1;
    let until = Instant::now() + Duration::from_secs(10);
    while supervisor.shown_generation().is_some() {
        assert!(Instant::now() < until, "its end was never seen");
        thread::sleep(Duration::from_millis(5));
        sequence += 1;
        latest.replace(live(g, sequence, Step::Feeding, t0));
        supervisor.handle(latest.take(), &latest, Instant::now());
    }
    // More of the generation starts nothing.
    for _ in 0..5 {
        sequence += 1;
        latest.replace(live(g, sequence, Step::Feeding, t0));
        supervisor.handle(latest.take(), &latest, Instant::now());
    }
    assert!(gone(pid));
    assert_eq!(supervisor.shown_generation(), None, "no new helper");
    assert_eq!(
        log.lines(),
        ["progress display: the helper ended unexpectedly; no menu bar item until the next job"]
    );
}

#[test]
fn a_write_to_a_closed_pipe_is_an_error_not_a_signal() {
    let dir = Scratch::new("display-epipe");
    let closed = dir.path("closed");
    // It closes its input and lives on.
    let path = script(
        &dir,
        "helper",
        &format!("exec 0<&-\n{}\nexec sleep 60", pid_to(&closed)),
    );
    let mut helper = ProcessLauncher::at(path).launch().unwrap();
    let pid: i32 = wait_for_file(&closed).trim().parse().unwrap();
    // Were SIGPIPE not ignored, this test process would end here. (A child
    // another test forked while this helper started holds a copy of the
    // reading end until its `exec`, after its descriptor sweep: a write may
    // still go into the pipe for that moment.)
    let until = Instant::now() + Duration::from_secs(5);
    while helper.send(b"{}\n") == Sent::Written {
        assert!(Instant::now() < until, "the pipe never broke");
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(helper.send(b"{}\n"), Sent::Gone);
    assert_eq!(helper.send(b"{}\n"), Sent::Gone);
    assert!(!helper.exited());
    helper.kill();
    assert!(helper.exited());
    assert!(gone(pid));
}

#[test]
fn a_retired_helper_is_asked_to_end_and_one_that_will_not_is_killed() {
    let dir = Scratch::new("display-retire");
    // One that ends on SIGTERM, saying so; one that ignores it (and its
    // input's end).
    let marker = dir.path("term");
    let started = dir.path("started");
    let polite = script(
        &dir,
        "polite",
        &format!(
            "trap 'echo term > \"{m}\"; exit 0' TERM\n{p}\nsleep 60 &\nwait $!",
            m = marker.display(),
            p = pid_to(&started)
        ),
    );
    let mut helper = ProcessLauncher::at(polite).launch().unwrap();
    let pid: i32 = wait_for_file(&started).trim().parse().unwrap();
    let retiring = timed(|| helper.retire());
    assert!(retiring < RETIRE_WAIT, "{retiring:?}");
    assert_eq!(wait_for_file(&marker), "term\n");
    assert!(gone(pid));

    let stubborn_started = dir.path("stubborn-started");
    let stubborn = script(
        &dir,
        "stubborn",
        &format!(
            "trap '' TERM\n{}\nwhile :; do sleep 1; done",
            pid_to(&stubborn_started)
        ),
    );
    let mut helper = ProcessLauncher::at(stubborn).launch().unwrap();
    let pid: i32 = wait_for_file(&stubborn_started).trim().parse().unwrap();
    let retiring = timed(|| helper.retire());
    assert!(retiring >= RETIRE_WAIT, "{retiring:?}");
    assert!(
        retiring < RETIRE_WAIT + KILL_WAIT + Duration::from_millis(500),
        "{retiring:?}"
    );
    assert!(helper.exited());
    assert!(gone(pid));
}

#[test]
fn only_a_helper_that_passes_the_checks_is_started() {
    let dir = Scratch::new("display-checks");
    let missing = dir.path("missing");
    assert_eq!(
        ProcessLauncher::at(missing.clone()).launch().err(),
        Some(NotShown::Missing(missing))
    );
    let plain = dir.path("plain");
    fs::write(&plain, "#!/bin/sh\n").unwrap();
    fs::set_permissions(&plain, fs::Permissions::from_mode(0o644)).unwrap();
    assert_eq!(
        ProcessLauncher::at(plain.clone()).launch().err(),
        Some(NotShown::NotExecutable(plain))
    );
    let writable = dir.path("writable");
    fs::write(&writable, "#!/bin/sh\n").unwrap();
    fs::set_permissions(&writable, fs::Permissions::from_mode(0o775)).unwrap();
    assert_eq!(
        ProcessLauncher::at(writable.clone()).launch().err(),
        Some(NotShown::Unsafe(writable, "group or others may write it"))
    );
    let folder = dir.path("folder");
    fs::create_dir(&folder).unwrap();
    assert_eq!(
        ProcessLauncher::at(folder.clone()).launch().err(),
        Some(NotShown::Unsafe(folder, "it is not a regular file"))
    );
    let link = dir.path("link");
    let real = script(&dir, "real", "cat >/dev/null");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    assert_eq!(
        ProcessLauncher::at(link.clone()).launch().err(),
        Some(NotShown::Unsafe(link, "it is not a regular file"))
    );
    // A resolver that cannot find the executable.
    let mut nowhere = ProcessLauncher::resolved_by(Box::new(|| Err(NotShown::NoExecutable)));
    assert_eq!(nowhere.launch().err(), Some(NotShown::NoExecutable));
    for why in [
        NotShown::NoExecutable,
        NotShown::Missing(PathBuf::from("/a/scand-progress")),
        NotShown::NotExecutable(PathBuf::from("/a/scand-progress")),
        NotShown::Unsafe(PathBuf::from("/a/scand-progress"), "x"),
        NotShown::CannotStart(std::io::ErrorKind::PermissionDenied),
        NotShown::ShuttingDown,
    ] {
        let text = why.to_string();
        assert!(!text.is_empty() && !text.contains('\n'), "{text:?}");
    }
}

// ---- where the helper is looked for ----------------------------------------------------------------------------

#[test]
fn the_helper_is_in_the_bundle_of_a_bundled_executable_and_beside_any_other() {
    assert_eq!(
        helper_for(Path::new("/Applications/Scand.app/Contents/MacOS/scand")),
        Some(PathBuf::from(
            "/Applications/Scand.app/Contents/Helpers/scand Progress.app/Contents/MacOS/scand-progress"
        ))
    );
    assert_eq!(
        helper_for(Path::new(
            "/tmp/fixture/Applications/Scand.app/Contents/MacOS/scand"
        )),
        Some(PathBuf::from("/tmp/fixture/Applications/Scand.app").join(BUNDLE_HELPER))
    );
    for exe in [
        "/Users/me/epson-scan/target/debug/scand",
        "/Users/me/Library/Application Support/scand/bin/scand",
        // Not a bundle's layout: beside the executable.
        "/Applications/Scand.app/MacOS/scand",
        "/Applications/Scand/Contents/MacOS/scand",
        "/Applications/Scand.app/Contents/Resources/scand",
    ] {
        let exe = Path::new(exe);
        assert_eq!(
            helper_for(exe),
            Some(exe.parent().unwrap().join(HELPER_NAME)),
            "{}",
            exe.display()
        );
    }
    assert_eq!(helper_for(Path::new("/")), None);
}

#[test]
fn the_installed_helper_is_looked_for_beside_this_executable() {
    let exe = fs::canonicalize(std::env::current_exe().unwrap()).unwrap();
    assert_eq!(
        super::installed_helper(),
        Ok(exe.parent().unwrap().join(HELPER_NAME))
    );
}

/// Wait at most 10 s for `done`.
fn eventually(what: &str, mut done: impl FnMut() -> bool) {
    let until = Instant::now() + Duration::from_secs(10);
    while !done() {
        assert!(Instant::now() < until, "{what}: not within 10 s");
        thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn a_helper_that_crashes_while_nothing_happens_is_reaped_at_once() {
    let dir = Scratch::new("display-crash-idle");
    let pid_file = dir.path("pid");
    // Reads its first line, then fails; nothing more comes from the job.
    let path = script(
        &dir,
        "helper",
        &format!("{}\nread line\nexit 1", pid_to(&pid_file)),
    );
    let latest = Arc::new(Latest::new());
    let lines = Arc::new(Lines::default());
    let log: Arc<dyn Log> = Arc::clone(&lines) as Arc<dyn Log>;
    let thread = start(Arc::clone(&latest), ProcessLauncher::at(path), &log).unwrap();
    let g = latest.begin();
    latest.replace(live(g, 1, Step::RecognisingText, Instant::now()));
    let pid: i32 = wait_for_file(&pid_file).trim().parse().unwrap();
    // Its exit wakes the supervisor, which has nothing else to wait for.
    let crashed = Instant::now();
    assert!(gone(pid), "the crashed helper was not reaped");
    assert!(
        crashed.elapsed() < Duration::from_secs(2),
        "{:?}",
        crashed.elapsed()
    );
    eventually("the diagnostic", || {
        lines
            .lines()
            .iter()
            .any(|line| line.contains("ended unexpectedly"))
    });
    drop(thread);
}

#[test]
fn the_worker_s_end_delivers_the_job_s_end_to_the_helper() {
    let dir = Scratch::new("display-end-at-stop");
    let out = dir.path("out");
    let path = script(&dir, "helper", &format!("cat > '{}'", out.display()));
    let latest = Arc::new(Latest::new());
    let log: Arc<dyn Log> = Arc::new(Lines::default());
    let thread = start(Arc::clone(&latest), ProcessLauncher::at(path), &log).unwrap();
    let t0 = Instant::now();
    let g = latest.begin();
    latest.replace(live(g, 1, Step::BuildingPdf, t0));
    eventually("the first line", || {
        fs::read_to_string(&out).is_ok_and(|text| text.lines().count() == 1)
    });
    // The job ends and the worker with it, at once.
    let mut last = live(g, 2, Step::BuildingPdf, t0);
    last.terminal = Some(Terminal {
        outcome: Outcome::Saved,
        elapsed: Duration::from_secs(2),
    });
    latest.replace(last);
    latest.seal(g);
    let stopping = timed(|| drop(thread));
    assert!(
        stopping < SHUTDOWN_WAIT + Duration::from_millis(300),
        "{stopping:?}"
    );
    let text = fs::read_to_string(&out).unwrap();
    let lines: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(lines.len(), 2, "{text}");
    assert_eq!(lines[1]["result"], "saved");
}

#[test]
fn the_worker_s_end_is_bounded_with_a_helper_that_ignores_sigterm_and_its_input() {
    let dir = Scratch::new("display-stubborn-stop");
    let started = dir.path("started");
    let path = script(
        &dir,
        "helper",
        &format!(
            "trap '' TERM\n{}\nwhile :; do sleep 1; done",
            pid_to(&started)
        ),
    );
    let latest = Arc::new(Latest::new());
    let log: Arc<dyn Log> = Arc::new(Lines::default());
    let thread = start(Arc::clone(&latest), ProcessLauncher::at(path), &log).unwrap();
    let g = latest.begin();
    latest.replace(live(g, 1, Step::Feeding, Instant::now()));
    let pid: i32 = wait_for_file(&started).trim().parse().unwrap();
    let stopping = timed(|| drop(thread));
    assert!(
        stopping < SHUTDOWN_WAIT + Duration::from_millis(300),
        "{stopping:?}"
    );
    assert!(gone(pid), "the helper outlived the worker's end");
}

#[test]
fn a_spawned_helper_s_pipe_is_nonblocking_and_close_on_exec() {
    let dir = Scratch::new("display-pipe-flags");
    let path = script(&dir, "helper", "cat >/dev/null");
    let mut helper = ProcessLauncher::at(path).launch().unwrap();
    let stdin = helper.stdin.as_ref().unwrap();
    assert!(
        rustix::fs::fcntl_getfl(stdin)
            .unwrap()
            .contains(rustix::fs::OFlags::NONBLOCK)
    );
    assert!(
        rustix::io::fcntl_getfd(stdin)
            .unwrap()
            .contains(rustix::io::FdFlags::CLOEXEC)
    );
    helper.retire();
}
