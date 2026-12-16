//! A scripted [`Launcher`] for the tests of the display supervisor and of
//! the worker: every call it gets, in order, and what each helper answers.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, mpsc};

use serde_json::Value;

use super::{Helper, Launcher, NotShown, Report, Sent};
use crate::daemon::Log;

/// One call, with the index of the helper it went to (launches count from
/// 0; a failed launch takes no index).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Call {
    /// A helper was started.
    Launch(usize),
    /// A launch failed.
    Refused,
    /// A line was offered; what became of it.
    Line(usize, Value, Sent),
    Close(usize),
    Retire(usize),
    Kill(usize),
    /// Shut down for the worker's end.
    ShutDown(usize),
}

/// What one fake helper does.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Behaviour {
    /// Its pipe has no room.
    pub full: bool,
    /// Its pipe is broken.
    pub gone: bool,
    /// It has ended.
    pub exited: bool,
}

#[derive(Default)]
pub(crate) struct Script {
    pub calls: Vec<Call>,
    /// The answers of the next launches (none left: a helper starts).
    pub launches: VecDeque<Result<(), NotShown>>,
    /// Each helper's behaviour, by index.
    pub helpers: Vec<Behaviour>,
    /// What a new helper starts with.
    pub start_with: Behaviour,
}

/// The shared script of a [`FakeLauncher`] and its helpers.
#[derive(Clone, Default)]
pub(crate) struct Shared(Arc<Mutex<Script>>);

impl Shared {
    pub(crate) fn lock(&self) -> MutexGuard<'_, Script> {
        self.0.lock().unwrap()
    }

    pub(crate) fn calls(&self) -> Vec<Call> {
        self.lock().calls.clone()
    }

    /// The lines written (all of them) to helper `index`.
    pub(crate) fn written(&self, index: usize) -> Vec<Value> {
        self.calls()
            .into_iter()
            .filter_map(|call| match call {
                Call::Line(i, line, Sent::Written) if i == index => Some(line),
                _ => None,
            })
            .collect()
    }

    /// Change helper `index`'s behaviour.
    pub(crate) fn set(&self, index: usize, change: impl FnOnce(&mut Behaviour)) {
        change(&mut self.lock().helpers[index]);
    }

    /// How many helpers were started.
    pub(crate) fn launched(&self) -> usize {
        self.lock().helpers.len()
    }
}

/// Launches fake helpers as the script says. Each launch first says so on
/// `entered`, then waits for a message on `gate` (a slow start), and calls
/// `during` (the job moving on meanwhile).
pub(crate) struct FakeLauncher {
    pub shared: Shared,
    pub entered: Option<mpsc::Sender<()>>,
    pub gate: Option<mpsc::Receiver<()>>,
    pub during: Option<Box<dyn FnMut() + Send>>,
}

impl FakeLauncher {
    pub(crate) fn new() -> (Self, Shared) {
        let shared = Shared::default();
        (
            Self {
                shared: shared.clone(),
                entered: None,
                gate: None,
                during: None,
            },
            shared,
        )
    }
}

impl Launcher for FakeLauncher {
    type Helper = FakeHelper;

    fn launch(&mut self) -> Result<FakeHelper, NotShown> {
        if let Some(entered) = &self.entered {
            let _ = entered.send(());
        }
        if let Some(gate) = &self.gate {
            let _ = gate.recv();
        }
        if let Some(during) = self.during.as_mut() {
            during();
        }
        let mut script = self.shared.lock();
        if let Some(Err(why)) = script.launches.pop_front() {
            script.calls.push(Call::Refused);
            return Err(why);
        }
        let index = script.helpers.len();
        let start = script.start_with;
        script.helpers.push(start);
        script.calls.push(Call::Launch(index));
        Ok(FakeHelper {
            index,
            shared: self.shared.clone(),
        })
    }
}

pub(crate) struct FakeHelper {
    index: usize,
    shared: Shared,
}

impl Helper for FakeHelper {
    fn send(&mut self, line: &[u8]) -> Sent {
        let mut script = self.shared.lock();
        let behaviour = script.helpers[self.index];
        let sent = if behaviour.gone || behaviour.exited {
            Sent::Gone
        } else if behaviour.full {
            Sent::Full
        } else {
            Sent::Written
        };
        assert_eq!(line.last(), Some(&b'\n'), "one whole line");
        let value: Value = serde_json::from_slice(line).expect("a line is JSON");
        script.calls.push(Call::Line(self.index, value, sent));
        sent
    }

    fn close(&mut self) {
        self.shared.lock().calls.push(Call::Close(self.index));
    }

    fn exited(&mut self) -> bool {
        self.shared.lock().helpers[self.index].exited
    }

    fn retire(&mut self) {
        let mut script = self.shared.lock();
        script.calls.push(Call::Retire(self.index));
        script.helpers[self.index].exited = true;
    }

    fn kill(&mut self) {
        let mut script = self.shared.lock();
        script.calls.push(Call::Kill(self.index));
        script.helpers[self.index].exited = true;
    }

    fn shut_down(&mut self, _deadline: std::time::Instant) {
        let mut script = self.shared.lock();
        script.calls.push(Call::ShutDown(self.index));
        script.helpers[self.index].exited = true;
    }
}

/// A [`Report`] that writes each diagnostic to `log` at once (the tests'
/// logs never wait).
pub(crate) fn logging_to(log: &Arc<Lines>) -> Report {
    let log = Arc::clone(log);
    Box::new(move |diagnostic| log.line(&diagnostic.to_string()))
}

/// A log that keeps its lines.
#[derive(Default)]
pub(crate) struct Lines(Mutex<Vec<String>>);

impl Lines {
    pub(crate) fn lines(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
}

impl Log for Lines {
    fn line(&self, text: &str) {
        self.0.lock().unwrap().push(text.to_owned());
    }
}
