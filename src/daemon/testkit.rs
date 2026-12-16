//! A virtual world for the loop's tests: a clock that only moves when the
//! loop sleeps, a scripted scanner (status by time), scripted discovery,
//! scripted jobs, and recorders for steps, log lines and notices. Every
//! script is keyed by virtual time, so a scenario reads like a timeline and
//! its result is exact.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use super::{
    Clock, Daemon, JobEnd, JobRunner, JobTarget, Log, Outcome, Parts, StartError, Step, Timing,
};
use crate::discover::{Discovery, DiscoveryEvent, Endpoint};
use crate::esci2::token::DeviceError;
use crate::escl::{AdfState, EsclStatus, PwgState, StatusError, StatusSource, Target};
use crate::notify::{
    Attention, FAILURE_TITLE, Notice, Notifier, NotifyMode, failure_text, notification,
};
use crate::scan::outcome::{
    Document, Failure, JobResult, Link, NoDocument, ScanEnd, ScannerStatus, SpoolFate,
};
use crate::trigger::{Action, Actions, Event, Feeder, State};

/// Whole seconds.
pub(crate) fn s(n: u64) -> Duration {
    Duration::from_secs(n)
}

/// Timing with one 5 s settle delay however the paper came (on appearance
/// or put in later), the rest as by default. A scenario that is about
/// something other than the delays takes it, so its timeline does not depend
/// on which of the two delays the paper started; the tests of the delays
/// themselves name the delays they mean.
pub(crate) fn even_settle() -> Timing {
    Timing {
        settle: s(5),
        appear_settle: s(5),
        ..Timing::default()
    }
}

/// What the scanner's status answer is, from some moment on.
#[derive(Clone, Debug)]
pub(crate) enum Reading {
    /// An answer with this `AdfState` token (`ScannerAdfEmpty`, ...); an
    /// empty string is a reply with no `AdfState`.
    Adf(&'static str),
    /// No answer (powered off, unreachable).
    Fail,
}

pub(crate) const EMPTY: Reading = Reading::Adf("ScannerAdfEmpty");
pub(crate) const LOADED: Reading = Reading::Adf("ScannerAdfLoaded");
pub(crate) const FAIL: Reading = Reading::Fail;

pub(crate) fn endpoint() -> Endpoint {
    endpoint_at("192.0.2.10:443")
}

pub(crate) fn endpoint_at(addr: &str) -> Endpoint {
    Endpoint {
        status: addr.parse().unwrap(),
    }
}

/// The certificate fingerprint the scripted scanner presents.
pub(crate) const FINGERPRINT: [u8; 32] = [0xAB; 32];

pub(crate) fn appeared() -> DiscoveryEvent {
    DiscoveryEvent::Appeared(endpoint())
}

// ---- job results ------------------------------------------------------------------------------------

fn result(scan: ScanEnd, scanner: ScannerStatus, document: Document, sides: usize) -> JobResult {
    JobResult {
        job_id: "20261206-143012".to_owned(),
        scan,
        scanner,
        sides_scanned: sides,
        blank_dropped: Vec::new(),
        show_through_dropped: Vec::new(),
        document,
        spool: SpoolFate::Removed,
        warnings: Vec::new(),
    }
}

/// A complete scan that became a whole document; the feeder ran out.
pub(crate) fn scanned_ok() -> JobResult {
    result(
        ScanEnd::Complete,
        ScannerStatus {
            link: Link::Up,
            feeder: Some(Feeder::Empty),
        },
        Document::Published {
            path: PathBuf::from("/Users/Shared/Desktop/2026-12-06 Scan.pdf"),
            pages: 3,
            incomplete: false,
            model_named: false,
        },
        6,
    )
}

/// A jam: the scan ended early, nothing is known of the feeder, no document.
pub(crate) fn jammed() -> JobResult {
    result(
        ScanEnd::Failed(Failure::Device(DeviceError {
            part: *b"ADF ",
            reason: *b"PJ  ",
        })),
        ScannerStatus {
            link: Link::Up,
            feeder: None,
        },
        Document::NotPublished(NoDocument::NothingScanned),
        0,
    )
}

/// A jam after two sides: an incomplete document was published.
pub(crate) fn jammed_after_two_sides() -> JobResult {
    let mut r = jammed();
    r.sides_scanned = 2;
    r.document = Document::Published {
        path: PathBuf::from("/Users/Shared/Desktop/2026-12-06 Scan (incomplete).pdf"),
        pages: 1,
        incomplete: true,
        model_named: false,
    };
    r
}

/// The connection was lost mid-job: the job cannot say what the scanner is.
pub(crate) fn connection_lost() -> JobResult {
    result(
        ScanEnd::Failed(Failure::ConnectionLost(std::io::ErrorKind::TimedOut)),
        ScannerStatus {
            link: Link::Lost,
            feeder: None,
        },
        Document::NotPublished(NoDocument::NothingScanned),
        0,
    )
}

// ---- what each mode shows ------------------------------------------------------------------------------

/// What Notification Centre shows of `notices` in `mode`.
pub(crate) fn shown_in(mode: NotifyMode, notices: &[Notice]) -> Vec<(&'static str, String)> {
    notices
        .iter()
        .filter_map(|n| notification(mode, n))
        .collect()
}

/// One outcome that needs attention, told as `notices` (everything sent for
/// it): off shows nothing; failures exactly the fixed notice of `what`; full
/// the outcome's own full notices `full`, unchanged, or, when it has none,
/// that same fixed notice, never both.
pub(crate) fn assert_told_once(
    notices: &[Notice],
    what: Attention,
    blocked: bool,
    full: &[Notice],
    label: &str,
) {
    let fixed = vec![(FAILURE_TITLE, failure_text(what, blocked))];
    assert!(
        shown_in(NotifyMode::Off, notices).is_empty(),
        "{label}: off: {notices:?}"
    );
    assert_eq!(
        shown_in(NotifyMode::Failures, notices),
        fixed,
        "{label}: failures: {notices:?}"
    );
    let wanted = if full.is_empty() {
        fixed
    } else {
        full.iter().map(|n| (n.title(), n.text())).collect()
    };
    assert_eq!(
        shown_in(NotifyMode::Full, notices),
        wanted,
        "{label}: full: {notices:?}"
    );
}

// ---- the world ------------------------------------------------------------------------------------------

#[derive(Default)]
struct Shared {
    now: Duration,
    end: Duration,
    status: Vec<(Duration, Reading)>,
    polls: Vec<(Duration, bool)>,
    discovery: VecDeque<(Duration, DiscoveryEvent)>,
    jobs: VecDeque<(Duration, JobEnd)>,
    started: Vec<(Duration, JobTarget)>,
    running: Option<(Duration, JobEnd)>,
    spawn_fails: bool,
    notices: Vec<Notice>,
    /// The first successful poll pins the certificate (enrolment).
    enrols: bool,
    /// How long each status poll takes.
    poll_takes: Duration,
    /// The addresses polled, in order.
    polled: Vec<std::net::SocketAddr>,
    /// A stop request arrives during the first poll at or after this time.
    stop_during_poll_at: Option<Duration>,
    stop: Option<Rc<AtomicBool>>,
    /// Addresses whose certificate does not match the pin.
    impostors: Vec<std::net::SocketAddr>,
}

type World = Rc<RefCell<Shared>>;

/// Time moves only here: `sleep` adds to it and raises the stop flag once
/// the scenario's end has been reached.
struct VirtualClock {
    world: World,
    stop: Rc<AtomicBool>,
}

impl Clock for VirtualClock {
    fn now(&self) -> Duration {
        self.world.borrow().now
    }

    fn sleep(&mut self, d: Duration) {
        let mut w = self.world.borrow_mut();
        w.now += d;
        if w.now >= w.end {
            self.stop.store(true, Ordering::SeqCst);
        }
    }
}

struct ScriptedScanner {
    world: World,
}

impl StatusSource for ScriptedScanner {
    fn take_enrolment(&mut self) -> Option<[u8; 32]> {
        let mut w = self.world.borrow_mut();
        std::mem::take(&mut w.enrols).then_some(FINGERPRINT)
    }

    fn verified_fingerprint(&self) -> Option<[u8; 32]> {
        Some(FINGERPRINT)
    }

    fn status(&mut self, target: &Target) -> Result<EsclStatus, StatusError> {
        let mut w = self.world.borrow_mut();
        w.polled.push(target.addr);
        let now = w.now;
        if w.stop_during_poll_at.is_some_and(|at| now >= at) {
            w.stop_during_poll_at = None;
            if let Some(stop) = &w.stop {
                stop.store(true, Ordering::SeqCst);
            }
        }
        let takes = w.poll_takes;
        w.now += takes;
        if w.impostors.contains(&target.addr) {
            w.polls.push((now, false));
            return Err(StatusError::PinMismatch);
        }
        let reading = w
            .status
            .iter()
            .rev()
            .find(|(at, _)| *at <= now)
            .map_or(Reading::Fail, |(_, r)| r.clone());
        w.polls.push((now, !matches!(reading, Reading::Fail)));
        match reading {
            Reading::Fail => Err(StatusError::Io(std::io::ErrorKind::TimedOut)),
            Reading::Adf(token) => Ok(EsclStatus {
                state: PwgState::Idle,
                adf: match token {
                    "" => AdfState::Missing,
                    "ScannerAdfEmpty" => AdfState::Empty,
                    "ScannerAdfLoaded" => AdfState::Loaded,
                    other => AdfState::Unknown(other.to_owned()),
                },
            }),
        }
    }
}

struct ScriptedDiscovery {
    world: World,
}

impl Discovery for ScriptedDiscovery {
    fn poll(&mut self) -> Vec<DiscoveryEvent> {
        let mut w = self.world.borrow_mut();
        let now = w.now;
        let mut out = Vec::new();
        while w.discovery.front().is_some_and(|(at, _)| *at <= now) {
            out.push(w.discovery.pop_front().unwrap().1);
        }
        out
    }
}

/// Jobs that take a scripted time and end with a scripted result.
pub(crate) struct ScriptedJobs {
    world: World,
}

impl JobRunner for ScriptedJobs {
    fn start(&mut self, target: &JobTarget) -> Result<(), StartError> {
        let mut w = self.world.borrow_mut();
        if w.running.is_some() {
            return Err(StartError::Busy);
        }
        if w.spawn_fails {
            return Err(StartError::Spawn(std::io::ErrorKind::OutOfMemory));
        }
        let now = w.now;
        let (takes, end) = w
            .jobs
            .pop_front()
            .expect("the scenario scripted no job for this start");
        w.started.push((now, *target));
        w.running = Some((now + takes, end));
        Ok(())
    }

    fn try_result(&mut self) -> Option<JobEnd> {
        let mut w = self.world.borrow_mut();
        let now = w.now;
        if w.running.as_ref().is_some_and(|(at, _)| *at <= now) {
            return w.running.take().map(|(_, end)| end);
        }
        None
    }

    fn is_busy(&self) -> bool {
        self.world.borrow().running.is_some()
    }

    fn wait(&mut self, bound: Duration) -> Option<JobEnd> {
        let mut w = self.world.borrow_mut();
        let (at, _) = w.running.as_ref()?;
        let left = at.saturating_sub(w.now);
        if left <= bound {
            w.now += left;
            return w.running.take().map(|(_, end)| end);
        }
        w.now += bound;
        None
    }
}

struct Recorder {
    world: World,
}

impl Notifier for Recorder {
    fn notify(&mut self, notice: &Notice) {
        self.world.borrow_mut().notices.push(notice.clone());
    }
}

#[derive(Default)]
struct Lines {
    lines: Mutex<Vec<String>>,
    steps: Mutex<Vec<Step>>,
}

impl Log for Lines {
    fn line(&self, text: &str) {
        self.lines.lock().unwrap().push(text.to_owned());
    }

    fn step(&self, step: &Step) {
        self.steps.lock().unwrap().push(*step);
        self.line(&step.to_string());
    }
}

// ---- a scenario ---------------------------------------------------------------------------------------------

/// A timeline and what to run it against.
pub(crate) struct Scenario {
    world: World,
    timing: Timing,
    observe: bool,
    /// The restart check says yes once a job has been started (as if that
    /// job abandoned a Vision read).
    restart_after_a_job: bool,
}

/// What a scenario did.
pub(crate) struct Run {
    pub outcome: Outcome,
    pub steps: Vec<Step>,
    pub lines: Vec<String>,
    pub notices: Vec<Notice>,
    /// When each job was started, and where.
    pub started: Vec<(Duration, JobTarget)>,
    /// When each status poll was made, and whether it was answered.
    pub polls: Vec<(Duration, bool)>,
    /// The address each status poll went to.
    pub polled: Vec<std::net::SocketAddr>,
    pub end_time: Duration,
}

impl Run {
    /// The events and what each led to, without times.
    pub(crate) fn sequence(&self) -> Vec<(Event, State, Actions)> {
        self.steps
            .iter()
            .map(|s| (s.event, s.to, s.action))
            .collect()
    }

    pub(crate) fn events(&self) -> Vec<Event> {
        self.steps.iter().map(|s| s.event).collect()
    }

    /// When the first step with this event was taken.
    pub(crate) fn time_of(&self, event: Event) -> Duration {
        self.steps
            .iter()
            .find(|s| s.event == event)
            .unwrap_or_else(|| panic!("no step with {event:?} in {:?}", self.events()))
            .at
    }

    pub(crate) fn start_times(&self) -> Vec<Duration> {
        self.started.iter().map(|(at, _)| *at).collect()
    }

    pub(crate) fn lines_with(&self, needle: &str) -> usize {
        self.lines.iter().filter(|l| l.contains(needle)).count()
    }

    pub(crate) fn action_count(&self, action: Action) -> usize {
        self.steps
            .iter()
            .filter(|s| s.action == Some(action))
            .count()
    }
}

impl Scenario {
    /// A scenario that ends at virtual second `end`.
    pub(crate) fn until(end: u64) -> Self {
        let world = World::default();
        world.borrow_mut().end = s(end);
        Self {
            world,
            timing: even_settle(),
            observe: false,
            restart_after_a_job: false,
        }
    }

    /// The restart check says yes once a job has been started.
    pub(crate) fn restart_after_a_job(mut self) -> Self {
        self.restart_after_a_job = true;
        self
    }

    pub(crate) fn timing(mut self, timing: Timing) -> Self {
        self.timing = timing;
        self
    }

    /// Run the loop in observe-only mode.
    pub(crate) fn observe_only(mut self) -> Self {
        self.observe = true;
        self
    }

    pub(crate) fn status(self, at: u64, reading: Reading) -> Self {
        self.world.borrow_mut().status.push((s(at), reading));
        self
    }

    pub(crate) fn discover(self, at: u64, event: DiscoveryEvent) -> Self {
        self.world.borrow_mut().discovery.push_back((s(at), event));
        self
    }

    /// The next job takes this long and ends this way.
    pub(crate) fn job(self, takes: u64, result: JobResult) -> Self {
        self.job_end(takes, JobEnd::Done(Box::new(result)))
    }

    pub(crate) fn job_end(self, takes: u64, end: JobEnd) -> Self {
        self.world.borrow_mut().jobs.push_back((s(takes), end));
        self
    }

    /// Starting a job fails (the thread cannot be created).
    pub(crate) fn spawn_fails(self) -> Self {
        self.world.borrow_mut().spawn_fails = true;
        self
    }

    /// The first successful poll enrols the scanner's certificate.
    pub(crate) fn enrols(self) -> Self {
        self.world.borrow_mut().enrols = true;
        self
    }

    /// The host at this address presents a certificate other than the
    /// pinned one.
    pub(crate) fn impostor(self, addr: &str) -> Self {
        self.world
            .borrow_mut()
            .impostors
            .push(addr.parse().unwrap());
        self
    }

    /// Each status poll takes this long (in milliseconds of virtual time).
    pub(crate) fn polls_take_ms(self, ms: u64) -> Self {
        self.world.borrow_mut().poll_takes = Duration::from_millis(ms);
        self
    }

    /// A stop request arrives during the first poll at or after `at`.
    pub(crate) fn stop_during_poll_at(self, at: Duration) -> Self {
        self.world.borrow_mut().stop_during_poll_at = Some(at);
        self
    }

    /// Discovery says this at a time given in milliseconds.
    pub(crate) fn discover_ms(self, at_ms: u64, event: DiscoveryEvent) -> Self {
        self.world
            .borrow_mut()
            .discovery
            .push_back((Duration::from_millis(at_ms), event));
        self
    }

    /// Run with the scripted jobs.
    pub(crate) fn run(self) -> Run {
        let mut jobs = ScriptedJobs {
            world: self.world.clone(),
        };
        self.run_with(&mut jobs)
    }

    /// Run with other jobs (the observe-only runner).
    pub(crate) fn run_with(self, jobs: &mut dyn JobRunner) -> Run {
        let stop = Rc::new(AtomicBool::new(false));
        self.world.borrow_mut().stop = Some(stop.clone());
        let mut clock = VirtualClock {
            world: self.world.clone(),
            stop: stop.clone(),
        };
        let mut discovery = ScriptedDiscovery {
            world: self.world.clone(),
        };
        let mut status = ScriptedScanner {
            world: self.world.clone(),
        };
        let mut notifier = Recorder {
            world: self.world.clone(),
        };
        let log = Lines::default();
        let world = self.world.clone();
        let after_a_job = move || !world.borrow().started.is_empty();
        let outcome = {
            let mut daemon = Daemon::new(
                Parts {
                    clock: &mut clock,
                    discovery: &mut discovery,
                    status: &mut status,
                    jobs,
                    notifier: &mut notifier,
                    log: &log,
                },
                self.timing,
                &stop,
            );
            daemon.set_observe_only(self.observe);
            if self.restart_after_a_job {
                daemon.set_restart_when(&after_a_job);
            }
            daemon.run()
        };
        let w = self.world.borrow();
        Run {
            outcome,
            steps: log.steps.into_inner().unwrap(),
            lines: log.lines.into_inner().unwrap(),
            notices: w.notices.clone(),
            started: w.started.clone(),
            polls: w.polls.clone(),
            polled: w.polled.clone(),
            end_time: w.now,
        }
    }
}
