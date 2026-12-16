//! The job worker's life as the daemon runs it, with fake worker processes:
//! when a worker is started and greeted, which worker a job goes to, when
//! the worker is released, and what happens when it ends or speaks at the
//! wrong moment.

use std::collections::VecDeque;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{Launch, Link, ProcessJobs, Received, Startup};
use crate::daemon::testkit::scanned_ok;
use crate::daemon::worker::{FromWorker, PROTOCOL, STARTUP_LINE, job_line};
use crate::daemon::{JobEnd, JobRunner, JobTarget, Log, StartError};
use crate::scan::outcome::{Failure, ScanEnd};

/// The configuration line the rig's daemon sends.
const CONFIG: &str = r#"{"type":"config","config":{},"log_file":null}"#;

/// What a fake worker was told and what it says.
// Each flag is one thing that happened to it.
#[allow(clippy::struct_excessive_bools)]
#[derive(Default)]
struct Worker {
    /// Lines the daemon wrote to it.
    sent: Vec<String>,
    /// Lines it writes; `None`: its output closes.
    says: VecDeque<Option<Received>>,
    input_closed: bool,
    stopped: bool,
    killed: bool,
    /// How it ended, once it has.
    ended: Option<String>,
    /// It ends as soon as its input closes (else the test ends it).
    ends_on_close: bool,
}

impl Worker {
    /// Whether it was sent the start-up work.
    fn startup(&self) -> bool {
        self.sent.iter().any(|l| l == STARTUP_LINE)
    }

    /// The jobs it was sent.
    fn jobs(&self) -> Vec<String> {
        self.sent
            .iter()
            .filter(|l| l.contains(r#""type":"job""#))
            .cloned()
            .collect()
    }
}

type Shared = Arc<Mutex<Worker>>;

struct FakeLink(Shared);

impl Link for FakeLink {
    fn send(&mut self, line: &str) -> io::Result<()> {
        let mut w = self.0.lock().unwrap();
        if w.ended.is_some() || w.input_closed {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        w.sent.push(line.to_owned());
        Ok(())
    }

    fn recv(&mut self, wait: Duration) -> Received {
        let next = self.0.lock().unwrap().says.pop_front();
        match next {
            Some(Some(received)) => received,
            Some(None) => Received::Closed,
            None => {
                std::thread::sleep(wait.min(Duration::from_millis(2)));
                Received::Nothing
            }
        }
    }

    fn close(&mut self) {
        let mut w = self.0.lock().unwrap();
        w.input_closed = true;
        if w.ends_on_close {
            w.ended.get_or_insert_with(|| "exit status: 0".to_owned());
        }
    }

    fn stop(&mut self) {
        self.0.lock().unwrap().stopped = true;
    }

    fn exited(&mut self) -> Option<String> {
        self.0.lock().unwrap().ended.clone()
    }

    fn kill(&mut self) {
        let mut w = self.0.lock().unwrap();
        w.killed = true;
        w.ended
            .get_or_insert_with(|| "signal: 9 (SIGKILL)".to_owned());
    }
}

#[derive(Clone)]
struct Launcher {
    workers: Arc<Mutex<Vec<Shared>>>,
    /// Workers end as soon as their input closes.
    prompt_exit: Arc<AtomicBool>,
    /// Launches that fail (counted down).
    fail: Arc<AtomicUsize>,
    /// The protocol of each new worker's hello; `None`: it says nothing.
    hello: Arc<Mutex<Option<u64>>>,
}

impl Default for Launcher {
    fn default() -> Self {
        Self {
            workers: Arc::default(),
            prompt_exit: Arc::default(),
            fail: Arc::default(),
            hello: Arc::new(Mutex::new(Some(PROTOCOL))),
        }
    }
}

impl Launch for Launcher {
    fn launch(&mut self) -> io::Result<Box<dyn Link>> {
        if self
            .fail
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok()
        {
            return Err(io::ErrorKind::NotFound.into());
        }
        let mut says = VecDeque::new();
        if let Some(protocol) = *self.hello.lock().unwrap() {
            says.push_back(Some(Received::Line(
                FromWorker::Hello { protocol }.to_line(),
            )));
        }
        let worker = Arc::new(Mutex::new(Worker {
            says,
            ends_on_close: self.prompt_exit.load(Ordering::SeqCst),
            ..Worker::default()
        }));
        self.workers.lock().unwrap().push(Arc::clone(&worker));
        Ok(Box::new(FakeLink(worker)))
    }
}

impl Launcher {
    fn count(&self) -> usize {
        self.workers.lock().unwrap().len()
    }

    fn worker(&self, n: usize) -> Shared {
        Arc::clone(&self.workers.lock().unwrap()[n])
    }

    fn say(&self, n: usize, message: &FromWorker) {
        self.say_raw(n, Received::Line(message.to_line()));
    }

    fn say_raw(&self, n: usize, received: Received) {
        self.worker(n)
            .lock()
            .unwrap()
            .says
            .push_back(Some(received));
    }

    fn end_output(&self, n: usize) {
        self.worker(n).lock().unwrap().says.push_back(None);
    }

    fn sent(&self, n: usize) -> Vec<String> {
        self.worker(n).lock().unwrap().sent.clone()
    }

    fn jobs(&self, n: usize) -> Vec<String> {
        self.worker(n).lock().unwrap().jobs()
    }

    /// Wait (on another thread) for worker `n` to exist.
    fn wait_for(&self, n: usize) {
        while self.count() <= n {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

#[derive(Default)]
struct Lines(Mutex<Vec<String>>);

impl Log for Lines {
    fn line(&self, text: &str) {
        self.0.lock().unwrap().push(text.to_owned());
    }
}

impl Lines {
    fn has(&self, part: &str) -> bool {
        self.0.lock().unwrap().iter().any(|l| l.contains(part))
    }
}

const IDLE: Duration = Duration::from_secs(60);

/// The hello wait of the rig.
const HELLO: Duration = Duration::from_millis(200);

fn secs(s: u64) -> Duration {
    Duration::from_secs(s)
}

fn target() -> JobTarget {
    JobTarget {
        addr: "192.0.2.10:1865".parse().unwrap(),
    }
}

struct Rig {
    launcher: Launcher,
    jobs: ProcessJobs,
    log: Arc<Lines>,
    fingerprint: Arc<AtomicU64>,
}

fn rig() -> Rig {
    let launcher = Launcher::default();
    launcher.prompt_exit.store(true, Ordering::SeqCst);
    let log = Arc::new(Lines::default());
    let fingerprint = Arc::new(AtomicU64::new(1));
    let seen = Arc::clone(&fingerprint);
    let jobs = ProcessJobs::new(
        Box::new(launcher.clone()),
        IDLE,
        CONFIG.to_owned(),
        Box::new(move || seen.load(Ordering::SeqCst)),
        log.clone(),
    )
    .with_hello_wait(HELLO);
    Rig {
        launcher,
        jobs,
        log,
        fingerprint,
    }
}

fn ended_well() -> FromWorker {
    FromWorker::End {
        end: JobEnd::Done(Box::new(scanned_ok())),
        restart: None,
    }
}

/// Run one job in `rig` at `now`, on worker `n`, to its end.
fn one_job(rig: &mut Rig, now: Duration, n: usize) {
    rig.jobs.tick(now);
    rig.jobs.start(&target()).unwrap();
    rig.launcher.say(n, &ended_well());
    let end = rig.jobs.try_result().expect("the job's end");
    assert_eq!(end, JobEnd::Done(Box::new(scanned_ok())));
    rig.jobs.tick(now);
}

/// The end of a job that failed because its worker was lost.
fn assert_lost(end: Option<JobEnd>, rig: &Rig, reason_part: &str) {
    let Some(JobEnd::Done(result)) = end else {
        panic!("no end")
    };
    assert!(matches!(result.scan, ScanEnd::Failed(Failure::Protocol(_))));
    assert_eq!(result.after_job(), None, "the scanner's state is unknown");
    assert!(!rig.jobs.is_busy());
    assert!(!rig.jobs.has_worker());
    let reason = rig.jobs.restart_reason().lock().unwrap().clone().unwrap();
    assert!(reason.contains(reason_part), "{reason}");
}

#[test]
fn a_job_starts_a_worker_that_is_greeted_first_and_its_end_comes_back() {
    let mut r = rig();
    assert!(!r.jobs.has_worker());
    r.jobs.tick(secs(0));
    r.jobs.start(&target()).unwrap();
    assert!(r.jobs.is_busy());
    assert_eq!(r.launcher.count(), 1);
    assert!(!r.launcher.worker(0).lock().unwrap().startup());
    // Its configuration after its hello, then the job.
    assert_eq!(
        r.launcher.sent(0),
        vec![CONFIG.to_owned(), job_line(&target())]
    );
    assert_eq!(r.jobs.start(&target()), Err(StartError::Busy));
    assert!(r.jobs.try_result().is_none(), "still running");
    r.launcher.say(0, &ended_well());
    assert_eq!(
        r.jobs.try_result(),
        Some(JobEnd::Done(Box::new(scanned_ok())))
    );
    assert!(!r.jobs.is_busy());
    assert!(r.jobs.try_result().is_none(), "an end is handed over once");
    assert!(r.jobs.has_worker(), "the worker stays for the idle time");
}

#[test]
fn the_worker_is_released_once_it_has_been_idle_for_the_idle_time() {
    let mut r = rig();
    one_job(&mut r, secs(10), 0);
    r.jobs.tick(secs(69));
    assert!(r.jobs.has_worker(), "59 s idle: still loaded");
    assert!(!r.launcher.worker(0).lock().unwrap().input_closed);
    r.jobs.tick(secs(70));
    assert!(!r.jobs.has_worker(), "released after 60 s");
    assert!(r.launcher.worker(0).lock().unwrap().input_closed);
    assert!(r.log.has("no job for 60 s"));
    // It ended on its own once its input closed, and is reaped.
    r.jobs.tick(secs(71));
    assert_eq!(r.jobs.retiring(), 0);
    assert!(!r.launcher.worker(0).lock().unwrap().killed);
}

#[test]
fn a_job_within_the_idle_time_reuses_the_loaded_worker_and_starts_the_idle_time_again() {
    let mut r = rig();
    one_job(&mut r, secs(10), 0);
    one_job(&mut r, secs(65), 0);
    assert_eq!(r.launcher.count(), 1, "one worker for both jobs");
    assert_eq!(r.launcher.jobs(0).len(), 2);
    assert_eq!(r.launcher.sent(0)[0], CONFIG, "greeted once");
    r.jobs.tick(secs(124));
    assert!(
        r.jobs.has_worker(),
        "the idle time counts from the last job"
    );
    r.jobs.tick(secs(125));
    assert!(!r.jobs.has_worker());
}

#[test]
fn the_worker_is_never_released_while_a_job_runs() {
    let mut r = rig();
    r.jobs.tick(secs(0));
    r.jobs.start(&target()).unwrap();
    for t in [1, 60, 600, 3600] {
        r.jobs.tick(secs(t));
        assert!(r.jobs.has_worker(), "released during a job at {t} s");
        assert!(!r.launcher.worker(0).lock().unwrap().input_closed);
    }
    r.launcher.say(0, &ended_well());
    assert!(r.jobs.try_result().is_some());
    r.jobs.tick(secs(3601));
    r.jobs.tick(secs(3661));
    assert!(!r.jobs.has_worker());
}

#[test]
fn a_job_that_comes_while_the_last_worker_ends_goes_to_a_new_worker_and_succeeds() {
    let mut r = rig();
    // This worker takes its time to end once released.
    r.launcher.prompt_exit.store(false, Ordering::SeqCst);
    one_job(&mut r, secs(0), 0);
    r.jobs.tick(secs(60));
    assert!(!r.jobs.has_worker());
    assert_eq!(r.jobs.retiring(), 1);
    // The next job comes while the released worker is still ending.
    r.jobs.tick(secs(60));
    r.jobs.start(&target()).unwrap();
    assert_eq!(r.launcher.count(), 2, "a new worker for the new job");
    assert_eq!(r.launcher.jobs(0).len(), 1, "nothing more to the old one");
    assert_eq!(r.launcher.jobs(1), vec![job_line(&target())]);
    // The old one ends meanwhile; the new job is not affected.
    r.launcher.worker(0).lock().unwrap().ended = Some("exit status: 0".to_owned());
    r.jobs.tick(secs(61));
    assert_eq!(r.jobs.retiring(), 0);
    r.launcher.say(1, &ended_well());
    assert_eq!(
        r.jobs.try_result(),
        Some(JobEnd::Done(Box::new(scanned_ok())))
    );
}

#[test]
fn a_released_worker_that_does_not_end_is_killed() {
    let mut r = rig();
    r.launcher.prompt_exit.store(false, Ordering::SeqCst);
    one_job(&mut r, secs(0), 0);
    r.jobs.tick(secs(60));
    r.jobs.tick(secs(89));
    assert!(!r.launcher.worker(0).lock().unwrap().killed);
    r.jobs.tick(secs(90));
    assert!(r.launcher.worker(0).lock().unwrap().killed);
    assert_eq!(r.jobs.retiring(), 0);
}

#[test]
fn a_worker_that_ended_on_its_own_while_idle_is_replaced_by_the_next_job() {
    let mut r = rig();
    one_job(&mut r, secs(0), 0);
    r.launcher.worker(0).lock().unwrap().ended = Some("signal: 11 (SIGSEGV)".to_owned());
    r.jobs.tick(secs(5));
    assert!(!r.jobs.has_worker());
    assert!(r.log.has("the job worker had ended"));
    r.jobs.start(&target()).unwrap();
    assert_eq!(r.launcher.count(), 2);
    assert_eq!(r.launcher.jobs(1), vec![job_line(&target())]);
}

#[test]
fn a_worker_whose_input_is_gone_at_dispatch_is_replaced_once() {
    let mut r = rig();
    one_job(&mut r, secs(0), 0);
    // Its input closed between the check and the write.
    r.launcher.worker(0).lock().unwrap().input_closed = true;
    r.jobs.start(&target()).unwrap();
    assert_eq!(r.launcher.count(), 2);
    assert_eq!(r.launcher.jobs(1), vec![job_line(&target())]);
    assert!(r.launcher.worker(0).lock().unwrap().killed);
}

#[test]
fn a_worker_that_cannot_be_started_fails_the_start() {
    let mut r = rig();
    r.launcher.fail.store(1, Ordering::SeqCst);
    assert_eq!(
        r.jobs.start(&target()),
        Err(StartError::Spawn(io::ErrorKind::NotFound))
    );
    assert!(!r.jobs.is_busy());
}

#[test]
fn a_worker_that_says_no_hello_in_time_is_ended_and_sent_nothing() {
    let mut r = rig();
    *r.launcher.hello.lock().unwrap() = None;
    let started = Instant::now();
    assert_eq!(
        r.jobs.start(&target()),
        Err(StartError::Spawn(io::ErrorKind::TimedOut))
    );
    assert!(started.elapsed() >= HELLO, "it waited for the hello");
    assert!(started.elapsed() < HELLO * 10, "and not longer");
    let w = r.launcher.worker(0);
    assert!(
        w.lock().unwrap().sent.is_empty(),
        "no job, no configuration"
    );
    assert!(w.lock().unwrap().killed);
    assert!(!r.jobs.is_busy());
    assert!(r.log.has("said no hello"));
}

#[test]
fn a_worker_that_ends_before_its_hello_fails_the_start() {
    let mut r = rig();
    *r.launcher.hello.lock().unwrap() = None;
    let launcher = r.launcher.clone();
    let ends = std::thread::spawn(move || {
        launcher.wait_for(0);
        launcher.worker(0).lock().unwrap().ended = Some("exit status: 2".to_owned());
        launcher.end_output(0);
    });
    assert!(r.jobs.start(&target()).is_err());
    ends.join().unwrap();
    assert!(r.launcher.sent(0).is_empty());
}

#[test]
fn a_worker_of_another_version_is_ended_before_it_is_sent_anything_and_the_daemon_restarts() {
    let mut r = rig();
    *r.launcher.hello.lock().unwrap() = Some(PROTOCOL + 1);
    r.jobs.start(&target()).unwrap();
    let Some(JobEnd::Done(result)) = r.jobs.try_result() else {
        panic!("no end")
    };
    assert!(matches!(
        result.scan,
        ScanEnd::Failed(Failure::NotStarted(_))
    ));
    let w = r.launcher.worker(0);
    assert!(
        w.lock().unwrap().sent.is_empty(),
        "no configuration and no job reached it"
    );
    assert!(w.lock().unwrap().killed);
    let reason = r.jobs.restart_reason().lock().unwrap().clone().unwrap();
    assert!(reason.contains("installed program changed"), "{reason}");
    assert!(!r.jobs.has_worker());
}

#[test]
fn a_version_2_worker_meets_a_version_3_daemon_as_a_changed_program() {
    // The installed program went back to (or still is) version 2, whose
    // worker reads the configuration strictly and would refuse `progress`
    // and `"notify": "failures"`: it is never sent one, as a job's worker or
    // as the start-up worker, and the daemon restarts.
    assert_eq!(PROTOCOL, 3);
    let mut r = rig();
    *r.launcher.hello.lock().unwrap() = Some(2);
    r.jobs.start(&target()).unwrap();
    let Some(JobEnd::Done(result)) = r.jobs.try_result() else {
        panic!("no end")
    };
    assert!(matches!(
        result.scan,
        ScanEnd::Failed(Failure::NotStarted(_))
    ));
    assert!(r.launcher.sent(0).is_empty(), "no configuration reached it");
    let reason = r.jobs.restart_reason().lock().unwrap().clone().unwrap();
    assert!(reason.contains("protocol 2, this daemon 3"), "{reason}");

    let mut r = rig();
    *r.launcher.hello.lock().unwrap() = Some(2);
    let stop = AtomicBool::new(false);
    assert_eq!(r.jobs.startup(&stop, secs(5)), Startup::Changed);
    assert!(r.launcher.sent(0).is_empty(), "no configuration reached it");
    assert!(r.jobs.restart_reason().lock().unwrap().is_some());
}

#[test]
fn a_worker_that_ends_during_a_job_fails_the_job_and_asks_for_a_restart() {
    let mut r = rig();
    r.jobs.tick(secs(0));
    r.jobs.start(&target()).unwrap();
    r.launcher.worker(0).lock().unwrap().ended = Some("signal: 6 (SIGABRT)".to_owned());
    r.launcher.end_output(0);
    let end = r.jobs.try_result();
    assert_lost(end, &r, "ended during a job");
}

#[test]
fn a_damaged_end_ends_the_worker_fails_the_job_and_asks_for_a_restart() {
    let mut r = rig();
    r.jobs.start(&target()).unwrap();
    r.launcher
        .say_raw(0, Received::Line("{not json".to_owned()));
    let end = r.jobs.try_result();
    assert_lost(end, &r, "damaged message");
    assert!(r.launcher.worker(0).lock().unwrap().killed);
}

#[test]
fn an_oversized_or_cut_line_ends_the_worker_fails_the_job_and_asks_for_a_restart() {
    let mut r = rig();
    r.jobs.start(&target()).unwrap();
    r.launcher
        .say_raw(0, Received::Damaged("a line longer than 4 MiB".to_owned()));
    let end = r.jobs.try_result();
    assert_lost(end, &r, "longer than 4 MiB");
    assert!(r.launcher.worker(0).lock().unwrap().killed);
}

#[test]
fn a_message_out_of_turn_during_a_job_ends_the_worker() {
    let mut r = rig();
    r.jobs.start(&target()).unwrap();
    r.launcher.say(
        0,
        &FromWorker::Ready {
            refused: None,
            restart: None,
        },
    );
    let end = r.jobs.try_result();
    assert_lost(end, &r, "out of turn");
}

#[test]
fn a_worker_that_needs_a_fresh_process_makes_the_daemon_restart() {
    let mut r = rig();
    r.jobs.tick(secs(0));
    r.jobs.start(&target()).unwrap();
    r.launcher.say(
        0,
        &FromWorker::End {
            end: JobEnd::Done(Box::new(scanned_ok())),
            restart: Some("1 Vision read did not answer in time".to_owned()),
        },
    );
    assert!(r.jobs.try_result().is_some());
    let reason = r.jobs.restart_reason().lock().unwrap().clone();
    assert_eq!(
        reason.as_deref(),
        Some("1 Vision read did not answer in time")
    );
}

#[test]
fn the_start_up_worker_is_greeted_again_after_each_repair_and_then_takes_the_jobs() {
    let mut r = rig();
    let stop = AtomicBool::new(false);
    // The worker restarted itself once for a repair: a second hello.
    let launcher = r.launcher.clone();
    let says = std::thread::spawn(move || {
        launcher.wait_for(0);
        // Its first configuration and start-up came before the restart.
        while launcher.sent(0).len() < 2 {
            std::thread::sleep(Duration::from_millis(1));
        }
        launcher.say(0, &FromWorker::Hello { protocol: PROTOCOL });
        while launcher.sent(0).len() < 4 {
            std::thread::sleep(Duration::from_millis(1));
        }
        launcher.say(
            0,
            &FromWorker::Ready {
                refused: None,
                restart: None,
            },
        );
    });
    assert_eq!(
        r.jobs.startup(&stop, secs(5)),
        Startup::Ready {
            refused: None,
            restart: None
        }
    );
    says.join().unwrap();
    assert_eq!(
        r.launcher.sent(0),
        [CONFIG, STARTUP_LINE, CONFIG, STARTUP_LINE]
    );
    assert!(r.jobs.has_worker());
    one_job(&mut r, secs(1), 0);
    assert_eq!(r.launcher.count(), 1, "the first job went to it");
}

#[test]
fn a_start_up_worker_that_says_no_hello_or_another_version_gets_nothing() {
    let mut r = rig();
    let stop = AtomicBool::new(false);
    *r.launcher.hello.lock().unwrap() = None;
    let outcome = r.jobs.startup(&stop, secs(5));
    assert!(
        matches!(&outcome, Startup::Lost(how) if how.contains("no hello")),
        "{outcome:?}"
    );
    assert!(r.launcher.sent(0).is_empty());
    assert!(r.launcher.worker(0).lock().unwrap().killed);

    *r.launcher.hello.lock().unwrap() = Some(PROTOCOL + 1);
    assert_eq!(r.jobs.startup(&stop, secs(5)), Startup::Changed);
    assert!(r.launcher.sent(1).is_empty(), "no start-up work was sent");
    assert!(r.launcher.worker(1).lock().unwrap().killed);
    assert!(r.jobs.restart_reason().lock().unwrap().is_some());
    assert!(!r.jobs.has_worker());
}

#[test]
fn a_start_up_worker_that_is_ready_before_its_hello_is_refused() {
    let mut r = rig();
    let stop = AtomicBool::new(false);
    *r.launcher.hello.lock().unwrap() = None;
    let launcher = r.launcher.clone();
    let says = std::thread::spawn(move || {
        launcher.wait_for(0);
        launcher.say(
            0,
            &FromWorker::Ready {
                refused: None,
                restart: None,
            },
        );
    });
    let outcome = r.jobs.startup(&stop, secs(5));
    says.join().unwrap();
    assert!(matches!(outcome, Startup::Lost(_)), "{outcome:?}");
}

#[test]
fn a_stop_during_start_up_is_passed_on_and_waited_for_at_most_the_bound() {
    let mut r = rig();
    let stop = AtomicBool::new(true);
    let outcome = r.jobs.startup(&stop, Duration::from_millis(50));
    assert_eq!(outcome, Startup::Abandoned);
    let w = r.launcher.worker(0);
    assert!(w.lock().unwrap().stopped);
    assert!(w.lock().unwrap().input_closed);
}

#[test]
fn a_start_up_worker_that_ends_early_is_reported_lost() {
    let mut r = rig();
    let stop = AtomicBool::new(false);
    let launcher = r.launcher.clone();
    let ends = std::thread::spawn(move || {
        launcher.wait_for(0);
        launcher.worker(0).lock().unwrap().ended = Some("exit status: 2".to_owned());
        launcher.end_output(0);
    });
    let outcome = r.jobs.startup(&stop, secs(5));
    ends.join().unwrap();
    assert_eq!(outcome, Startup::Lost("exit status: 2".to_owned()));
    assert!(!r.jobs.has_worker());
}

#[test]
fn a_failed_start_up_is_tried_again_after_each_wait_and_then_reported() {
    let mut r = rig();
    let stop = AtomicBool::new(false);
    let waits = [Duration::from_millis(20), Duration::from_millis(40)];
    // Every launch fails: three tries, then the failure.
    r.launcher.fail.store(3, Ordering::SeqCst);
    let started = Instant::now();
    let outcome = r.jobs.startup_retrying(&stop, secs(5), &waits);
    assert_eq!(outcome, Startup::Failed(io::ErrorKind::NotFound));
    assert!(started.elapsed() >= Duration::from_millis(60));
    assert!(r.log.has("trying again in 0.02 s"));
    assert!(r.log.has("trying again in 0.04 s"));
    // Two failures, then a worker that finishes: ready on the third try.
    r.launcher.fail.store(2, Ordering::SeqCst);
    let launcher = r.launcher.clone();
    let says = std::thread::spawn(move || {
        launcher.wait_for(0);
        while launcher.sent(0).len() < 2 {
            std::thread::sleep(Duration::from_millis(1));
        }
        launcher.say(
            0,
            &FromWorker::Ready {
                refused: None,
                restart: None,
            },
        );
    });
    let outcome = r.jobs.startup_retrying(&stop, secs(5), &waits);
    says.join().unwrap();
    assert!(matches!(outcome, Startup::Ready { .. }), "{outcome:?}");
    // A stop ends the waits.
    r.launcher.fail.store(5, Ordering::SeqCst);
    let stopping = AtomicBool::new(true);
    let started = Instant::now();
    let outcome = r.jobs.startup_retrying(&stopping, secs(5), &[secs(30)]);
    assert!(matches!(outcome, Startup::Failed(_)));
    assert!(started.elapsed() < secs(5));
}

#[test]
fn a_refused_model_refuses_jobs_before_they_scan_until_the_program_or_cache_changes() {
    let mut r = rig();
    let stop = AtomicBool::new(false);
    let launcher = r.launcher.clone();
    let says = std::thread::spawn(move || {
        launcher.wait_for(0);
        while launcher.sent(0).len() < 2 {
            std::thread::sleep(Duration::from_millis(1));
        }
        launcher.say(
            0,
            &FromWorker::Ready {
                refused: Some("the model is damaged".to_owned()),
                restart: None,
            },
        );
    });
    let outcome = r.jobs.startup(&stop, secs(5));
    says.join().unwrap();
    assert!(matches!(
        outcome,
        Startup::Ready {
            refused: Some(_),
            ..
        }
    ));
    r.jobs.tick(secs(1));
    r.jobs.start(&target()).unwrap();
    let Some(JobEnd::Done(result)) = r.jobs.try_result() else {
        panic!("no end")
    };
    assert_eq!(
        result.scan,
        ScanEnd::Failed(Failure::NotStarted("the model is damaged".to_owned()))
    );
    assert!(
        r.launcher.jobs(0).is_empty(),
        "the scanner was not contacted"
    );
    // `scand doctor --repair` changed the cache: the next job runs, in a
    // new worker that checks the model again.
    r.fingerprint.store(2, Ordering::SeqCst);
    r.jobs.start(&target()).unwrap();
    assert_eq!(r.launcher.count(), 2);
    assert_eq!(r.launcher.jobs(1), vec![job_line(&target())]);
    assert!(r.launcher.worker(0).lock().unwrap().input_closed);
}

#[test]
fn a_stop_during_a_job_is_passed_to_the_worker_and_its_end_awaited() {
    let mut r = rig();
    r.jobs.start(&target()).unwrap();
    // The wait runs out with the job still running.
    assert!(r.jobs.wait(Duration::from_millis(30)).is_none());
    assert!(r.launcher.worker(0).lock().unwrap().stopped);
    assert!(r.jobs.is_busy());
    r.launcher.say(
        0,
        &FromWorker::End {
            end: JobEnd::Interrupted {
                spool: PathBuf::from("/tmp/spool/job"),
                failed: false,
            },
            restart: None,
        },
    );
    assert_eq!(
        r.jobs.wait(secs(5)),
        Some(JobEnd::Interrupted {
            spool: PathBuf::from("/tmp/spool/job"),
            failed: false,
        })
    );
}

#[test]
fn dropping_the_runner_closes_the_workers_input() {
    let mut r = rig();
    one_job(&mut r, secs(0), 0);
    let w = r.launcher.worker(0);
    drop(r.jobs);
    assert!(w.lock().unwrap().input_closed);
    assert!(!w.lock().unwrap().killed, "an idle worker ends on its own");
}

#[test]
fn before_the_daemon_executes_itself_every_worker_is_closed_waited_for_and_reaped() {
    let mut r = rig();
    r.launcher.prompt_exit.store(false, Ordering::SeqCst);
    // A retiring worker that ends a moment after it is closed, and a current
    // one that does not end: it is killed after the bound.
    one_job(&mut r, secs(0), 0);
    r.jobs.tick(secs(60));
    assert_eq!(r.jobs.retiring(), 1);
    one_job(&mut r, secs(60), 1);
    assert_eq!(r.jobs.retiring(), 1);
    let launcher = r.launcher.clone();
    let ends = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        launcher.worker(0).lock().unwrap().ended = Some("exit status: 0".to_owned());
    });
    let started = Instant::now();
    r.jobs.reap_all(Duration::from_millis(100));
    ends.join().unwrap();
    assert!(started.elapsed() >= Duration::from_millis(100));
    let (old, new) = (r.launcher.worker(0), r.launcher.worker(1));
    assert!(old.lock().unwrap().input_closed && !old.lock().unwrap().killed);
    assert!(new.lock().unwrap().input_closed && new.lock().unwrap().killed);
    assert!(new.lock().unwrap().ended.is_some(), "reaped");
    assert!(!r.jobs.has_worker());
    assert_eq!(r.jobs.retiring(), 0);
    assert!(r.log.has("did not end within"));
}

/// The lines a real worker's output pump hands over.
fn pumped(bytes: Vec<u8>) -> Vec<Result<String, String>> {
    let (tx, rx) = std::sync::mpsc::channel();
    super::pump_messages(io::Cursor::new(bytes), &tx);
    drop(tx);
    rx.into_iter().collect()
}

#[test]
fn the_output_pump_hands_over_whole_lines_and_stops_at_a_damaged_one() {
    assert_eq!(
        pumped(b"{\"a\":1}\n\n {\"b\":2} \n".to_vec()),
        [Ok("{\"a\":1}".to_owned()), Ok("{\"b\":2}".to_owned())]
    );
    // Cut short by the end of the output: damaged, not a message.
    assert_eq!(
        pumped(b"{\"a\":1}\n{\"type\":\"en".to_vec()),
        [
            Ok("{\"a\":1}".to_owned()),
            Err("a line cut short".to_owned())
        ]
    );
    // Longer than the bound: damaged, and nothing after it is read.
    let mut long = vec![b'x'; (4 << 20) + 10];
    long.extend_from_slice(b"\n{\"after\":1}\n");
    assert_eq!(pumped(long), [Err("a line longer than 4 MiB".to_owned())]);
    assert_eq!(
        pumped(b"\xff\xfe\n".to_vec()),
        [Err("a line that is not UTF-8".to_owned())]
    );
}

#[test]
fn the_worker_s_log_lines_are_relayed_one_by_one_and_a_long_one_in_pieces() {
    let log = Lines::default();
    let mut bytes = b"2026-12-12T10:00:00-08:00 one\r\n\n2026-12-12T10:00:01-08:00 two\n".to_vec();
    bytes.extend(vec![b'y'; 64 * 1024 + 5]);
    super::relay_log(io::Cursor::new(bytes), &log);
    let lines = log.0.lock().unwrap().clone();
    assert_eq!(
        lines.len(),
        4,
        "{:?}",
        lines.iter().map(String::len).collect::<Vec<_>>()
    );
    assert_eq!(lines[0], "2026-12-12T10:00:00-08:00 one");
    assert_eq!(lines[1], "2026-12-12T10:00:01-08:00 two");
    assert_eq!(lines[2].len(), 64 * 1024);
    assert_eq!(lines[3].len(), 5);
}
