//! The job worker's life as the daemon runs it, with fake worker processes:
//! when a worker is started, which worker a job goes to, when the worker is
//! released, and what happens when it ends at the wrong moment.

use std::collections::VecDeque;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::{Launch, Link, ProcessJobs, Received, Startup};
use crate::daemon::testkit::scanned_ok;
use crate::daemon::worker::{FromWorker, PROTOCOL, job_line};
use crate::daemon::{JobEnd, JobRunner, JobTarget, Log, StartError};
use crate::scan::outcome::{Failure, NoDocument, ScanEnd};

/// What a fake worker was told and what it says.
// Each flag is one thing that happened to it.
#[allow(clippy::struct_excessive_bools)]
#[derive(Default)]
struct Worker {
    startup: bool,
    /// Lines the daemon wrote to it.
    sent: Vec<String>,
    /// Lines it writes; `None`: its output closes.
    says: VecDeque<Option<String>>,
    input_closed: bool,
    stopped: bool,
    killed: bool,
    /// How it ended, once it has.
    ended: Option<String>,
    /// It ends as soon as its input closes (else the test ends it).
    ends_on_close: bool,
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
            Some(Some(line)) => Received::Line(line),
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

#[derive(Clone, Default)]
struct Launcher {
    workers: Arc<Mutex<Vec<Shared>>>,
    /// Workers end as soon as their input closes.
    prompt_exit: Arc<AtomicBool>,
    fail: Arc<AtomicBool>,
}

impl Launch for Launcher {
    fn launch(&mut self, startup: bool) -> io::Result<Box<dyn Link>> {
        if self.fail.load(Ordering::SeqCst) {
            return Err(io::ErrorKind::NotFound.into());
        }
        let worker = Arc::new(Mutex::new(Worker {
            startup,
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
        self.worker(n)
            .lock()
            .unwrap()
            .says
            .push_back(Some(message.to_line()));
    }

    fn end_output(&self, n: usize) {
        self.worker(n).lock().unwrap().says.push_back(None);
    }

    fn sent(&self, n: usize) -> Vec<String> {
        self.worker(n).lock().unwrap().sent.clone()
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
        Box::new(move || seen.load(Ordering::SeqCst)),
        log.clone(),
    );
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
    rig.launcher
        .say(n, &FromWorker::Hello { protocol: PROTOCOL });
    rig.launcher.say(n, &ended_well());
    let end = rig.jobs.try_result().expect("the job's end");
    assert_eq!(end, JobEnd::Done(Box::new(scanned_ok())));
    rig.jobs.tick(now);
}

#[test]
fn a_job_starts_a_worker_and_its_end_comes_back() {
    let mut r = rig();
    assert!(!r.jobs.has_worker());
    r.jobs.tick(secs(0));
    r.jobs.start(&target()).unwrap();
    assert!(r.jobs.is_busy());
    assert_eq!(r.launcher.count(), 1);
    assert!(!r.launcher.worker(0).lock().unwrap().startup);
    assert_eq!(r.launcher.sent(0), vec![job_line(&target())]);
    assert_eq!(r.jobs.start(&target()), Err(StartError::Busy));
    assert!(r.jobs.try_result().is_none(), "still running");
    r.launcher.say(0, &FromWorker::Hello { protocol: PROTOCOL });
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
    assert_eq!(r.launcher.sent(0).len(), 2);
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
    assert_eq!(r.launcher.sent(0).len(), 1, "nothing more to the old one");
    assert_eq!(r.launcher.sent(1), vec![job_line(&target())]);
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
    assert_eq!(r.launcher.sent(1), vec![job_line(&target())]);
}

#[test]
fn a_worker_whose_input_is_gone_at_dispatch_is_replaced_once() {
    let mut r = rig();
    one_job(&mut r, secs(0), 0);
    // Its input closed between the check and the write.
    r.launcher.worker(0).lock().unwrap().input_closed = true;
    r.jobs.start(&target()).unwrap();
    assert_eq!(r.launcher.count(), 2);
    assert_eq!(r.launcher.sent(1), vec![job_line(&target())]);
    assert!(r.launcher.worker(0).lock().unwrap().killed);
}

#[test]
fn a_worker_that_cannot_be_started_fails_the_start() {
    let mut r = rig();
    r.launcher.fail.store(true, Ordering::SeqCst);
    assert_eq!(
        r.jobs.start(&target()),
        Err(StartError::Spawn(io::ErrorKind::NotFound))
    );
    assert!(!r.jobs.is_busy());
}

#[test]
fn a_worker_that_ends_during_a_job_fails_the_job_and_asks_for_a_restart() {
    let mut r = rig();
    r.jobs.tick(secs(0));
    r.jobs.start(&target()).unwrap();
    r.launcher.worker(0).lock().unwrap().ended = Some("signal: 6 (SIGABRT)".to_owned());
    r.launcher.end_output(0);
    let Some(JobEnd::Done(result)) = r.jobs.try_result() else {
        panic!("no end")
    };
    assert!(matches!(result.scan, ScanEnd::Failed(Failure::Protocol(_))));
    assert_eq!(result.after_job(), None, "the scanner's state is unknown");
    assert!(!r.jobs.is_busy());
    assert!(!r.jobs.has_worker());
    let reason = r.jobs.restart_reason().lock().unwrap().clone().unwrap();
    assert!(reason.contains("ended during a job"), "{reason}");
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
fn a_worker_of_another_version_is_refused_and_the_daemon_restarts() {
    let mut r = rig();
    r.jobs.start(&target()).unwrap();
    r.launcher.say(
        0,
        &FromWorker::Hello {
            protocol: PROTOCOL + 1,
        },
    );
    let Some(JobEnd::Done(result)) = r.jobs.try_result() else {
        panic!("no end")
    };
    assert!(matches!(
        result.scan,
        ScanEnd::Failed(Failure::NotStarted(_))
    ));
    assert!(r.launcher.worker(0).lock().unwrap().killed);
    assert!(r.jobs.restart_reason().lock().unwrap().is_some());
}

#[test]
fn the_start_up_worker_is_waited_for_and_then_takes_the_jobs() {
    let mut r = rig();
    let stop = AtomicBool::new(false);
    // The worker restarted itself once for a repair: two hellos.
    let launcher = r.launcher.clone();
    let says = std::thread::spawn(move || {
        while launcher.count() == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        launcher.say(0, &FromWorker::Hello { protocol: PROTOCOL });
        launcher.say(0, &FromWorker::Hello { protocol: PROTOCOL });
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
    assert!(r.launcher.worker(0).lock().unwrap().startup);
    assert!(r.jobs.has_worker());
    one_job(&mut r, secs(1), 0);
    assert_eq!(r.launcher.count(), 1, "the first job went to it");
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
        while launcher.count() == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        launcher.worker(0).lock().unwrap().ended = Some("exit status: 2".to_owned());
        launcher.end_output(0);
    });
    let outcome = r.jobs.startup(&stop, secs(5));
    ends.join().unwrap();
    assert_eq!(outcome, Startup::Lost("exit status: 2".to_owned()));
    assert!(!r.jobs.has_worker());
}

#[test]
fn a_refused_model_refuses_jobs_before_they_scan_until_the_program_or_cache_changes() {
    let mut r = rig();
    let stop = AtomicBool::new(false);
    let launcher = r.launcher.clone();
    let says = std::thread::spawn(move || {
        while launcher.count() == 0 {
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
        r.launcher.sent(0).is_empty(),
        "the scanner was not contacted"
    );
    // `scand doctor --repair` changed the cache: the next job runs, in a
    // new worker that checks the model again.
    r.fingerprint.store(2, Ordering::SeqCst);
    r.jobs.start(&target()).unwrap();
    assert_eq!(r.launcher.count(), 2);
    assert_eq!(r.launcher.sent(1), vec![job_line(&target())]);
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
            },
            restart: None,
        },
    );
    assert_eq!(
        r.jobs.wait(secs(5)),
        Some(JobEnd::Interrupted {
            spool: PathBuf::from("/tmp/spool/job")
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
fn a_damaged_line_is_logged_and_the_job_goes_on() {
    let mut r = rig();
    r.jobs.start(&target()).unwrap();
    r.launcher
        .worker(0)
        .lock()
        .unwrap()
        .says
        .push_back(Some("{not json".to_owned()));
    assert!(r.jobs.try_result().is_none());
    assert!(r.log.has("does not read"));
    r.launcher.say(
        0,
        &FromWorker::End {
            end: JobEnd::Done(Box::new(crate::scan::outcome::JobResult {
                document: crate::scan::outcome::Document::NotPublished(NoDocument::Deferred),
                ..scanned_ok()
            })),
            restart: None,
        },
    );
    assert!(r.jobs.try_result().is_some());
}
