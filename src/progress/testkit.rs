//! A recording [`Sink`] for the tests of the job, recovery and progress
//! code: every call it gets, in order.

use std::sync::Mutex;

use super::{Count, Kind, Outcome, Sink, Snapshot, Step};

/// One call a sink got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Event {
    Begin(u64),
    Snapshot(Snapshot),
    Seal(u64),
}

/// Records every call; generations are numbered from 1.
#[derive(Default)]
pub(crate) struct Recording {
    events: Mutex<Vec<Event>>,
    begun: Mutex<u64>,
}

impl Recording {
    /// Every call so far.
    pub(crate) fn events(&self) -> Vec<Event> {
        self.events.lock().unwrap().clone()
    }

    /// The snapshots so far.
    pub(crate) fn snapshots(&self) -> Vec<Snapshot> {
        self.events()
            .into_iter()
            .filter_map(|event| match event {
                Event::Snapshot(snapshot) => Some(snapshot),
                Event::Begin(_) | Event::Seal(_) => None,
            })
            .collect()
    }

    /// The snapshots so far as (step, count, outcome): what a display
    /// would show, without the clock.
    pub(crate) fn shown(&self) -> Vec<(Step, Count, Option<Outcome>)> {
        self.snapshots()
            .into_iter()
            .map(|s| (s.step, s.count, s.terminal.map(|t| t.outcome)))
            .collect()
    }

    /// The kinds of the snapshots so far.
    pub(crate) fn kinds(&self) -> Vec<Kind> {
        self.snapshots().into_iter().map(|s| s.kind).collect()
    }
}

impl Sink for Recording {
    fn begin(&self) -> u64 {
        let mut begun = self.begun.lock().unwrap();
        *begun += 1;
        self.events.lock().unwrap().push(Event::Begin(*begun));
        *begun
    }

    fn replace(&self, snapshot: Snapshot) {
        self.events.lock().unwrap().push(Event::Snapshot(snapshot));
    }

    fn seal(&self, generation: u64) {
        self.events.lock().unwrap().push(Event::Seal(generation));
    }
}

/// `n` sheets (`n` > 0).
pub(crate) fn sheets(n: u32) -> Count {
    Count::Sheets(n.try_into().unwrap())
}

/// `n` pages (`n` > 0).
pub(crate) fn pages(n: u32) -> Count {
    Count::Pages(n.try_into().unwrap())
}
