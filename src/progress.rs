//! What the job worker observes of a job's progress, for the menu bar item
//! (GitHub issue #2, "Where progress comes from"): which stage a job is in,
//! how many sheets it has scanned or pages it is working on, since when, and
//! how it ended. Nothing here shows anything: the worker's supervisor thread
//! ([`display`]) takes the observations from [`Latest`] and hands them, as
//! the lines of [`wire`], to the display helper `scand-progress`. With
//! `progress` off in the configuration nothing is observed at all
//! ([`Tracker::off`]) and no supervisor runs.
//!
//! # What an observation holds
//!
//! A [`Snapshot`] holds typed fields only: a generation and a sequence
//! number, whether the work is a live job or a resumed one ([`Kind`]), the
//! [`Step`] (and with it the [`Stage`]: Scanning, Reading or Saving), a
//! [`Count`] (sheets while feeding, pages afterwards, never zero), when the
//! work began on the monotonic clock, and on the last snapshot of a
//! generation its [`Outcome`] and frozen elapsed time. No field can hold a
//! document's name, a path, a title, page text or an error's text: the
//! types leave no room for them. The words the user reads ("Scanning",
//! "3 sheets scanned", "Reading (resumed scan)", ...) are the display
//! helper's, made from these fields; none of that text is made here.
//!
//! # Who observes, and where
//!
//! A [`Tracker`] is one generation: one daemon job, from the worker's entry
//! to [`crate::daemon::jobs::run_job`], or one document that start-up
//! recovery resumes. The job code calls it at the serial boundaries the
//! design names, and nowhere else (no polling, no callback per region or
//! per page):
//!
//! * the connection to the scanner succeeded ([`Tracker::connected`]):
//!   Scanning, no count yet;
//! * a side was stored ([`SheetWatch`], after `Spool::side_ended` returned
//!   success): the sheet count is recounted ([`sheets_scanned`]);
//! * feeding ended with sides to process ([`Tracker::preparing_pages`]), or
//!   recovery resumes a document ([`Tracker::resuming`]): Reading;
//! * the blank check begins ([`Tracker::checking_blanks`]), and ends with
//!   pages kept ([`Tracker::recognising`]): the count turns from sheets to
//!   pages;
//! * the name model is about to be asked ([`Tracker::choosing_filename`]):
//!   Saving;
//! * the PDF is about to be built ([`Tracker::building_pdf`]);
//! * the job has its end ([`Tracker::end`], [`Tracker::end_result`]): the
//!   outcome, then the generation is sealed.
//!
//! A step never goes back: an observation of an earlier step than the last
//! one is ignored. A tracker that showed nothing (the scanner was never
//! reached) sends no outcome either: a result is never the first thing
//! shown. After its end a tracker observes nothing more, and a tracker
//! dropped without an end seals its generation all the same.
//!
//! # Never waiting for the display
//!
//! The job's thread never waits for a consumer, not even on a lock.
//! [`Latest`], the production [`Sink`], keeps the latest live snapshot and,
//! apart from it, the last snapshot of the generation that ended. The
//! consumer's side ([`Latest::take`], [`Latest::wait`]) uses atomic
//! operations only and holds no lock a producer could need: a snapshot is
//! stored as a few atomic words under a version counter, and a consumer
//! that read words a producer was replacing finds the counter changed and
//! reads again. A producer stores, raises the event counter and unparks the
//! consumer's thread; none of these waits. Producers are serialised among
//! themselves by a lock the consumer never takes (there is one producer, the
//! job's thread, at a time). See [`Latest`] for the consumer's contract.
//!
//! # Counting sheets
//!
//! [`spool::sheet_pairs`] is the one place that says two side records are
//! one sheet's faces; [`sheets_scanned`] is the number of sheets it pairs,
//! recomputed over the manifest's records after every side stored. So a
//! sheet counts when the second of its faces to finish is stored, whichever
//! face that is; a front alone, a side whose write failed and a side cut off
//! never count; after an irregular sheet (one face, two of one face, faces
//! out of order) nothing more pairs, so the count stops rising, and it never
//! falls. A blank back counts in its sheet; it leaves the page count only
//! after the blank check.
//!
//! A failed side end can leave the spool's record of that side marked
//! complete in memory though its manifest write failed, and a later
//! successful end then writes it out. So once any side's end has failed,
//! [`SheetWatch`] stops recounting for that scan: the count stays where it
//! was, and the sides are still processed and counted as pages.

use std::io;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use crate::daemon::JobEnd;
use crate::daemon::jobs::is_lost;
use crate::esci2::session::ScanSink;
use crate::esci2::token::{PageEnd, PageStart, Side};
use crate::notify::{self, Attention};
use crate::scan::outcome::{Document, JobResult, ScanEnd};
use crate::spool::{self, SideRecord, Spool};

/// What the item's shape says: the three stages of a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage {
    /// The scanner feeds (`scanner`).
    Scanning,
    /// The pages are prepared, checked for blanks and read
    /// (`text.page.badge.magnifyingglass`).
    Reading,
    /// The document is named and its PDF built and published
    /// (`tray.and.arrow.down`).
    Saving,
}

/// The detail of a stage, in the order a job passes them. Each belongs to
/// one [`Stage`] ([`Step::stage`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Step {
    /// Connected to the scanner; it feeds (or finds the feeder empty).
    Feeding,
    /// Feeding ended with sides to process: waiting for Vision's check and
    /// the scanner's name.
    PreparingPages,
    /// A resumed document has been opened and its sheets counted from its
    /// manifest.
    CountingSheets,
    /// The blank check runs.
    CheckingBlanks,
    /// The kept pages are read and corrected.
    RecognisingText,
    /// The name model is asked for the document's title.
    ChoosingFilename,
    /// The PDF is built, written and published.
    BuildingPdf,
}

impl Step {
    /// The stage this step belongs to.
    #[must_use]
    pub const fn stage(self) -> Stage {
        match self {
            Self::Feeding => Stage::Scanning,
            Self::PreparingPages
            | Self::CountingSheets
            | Self::CheckingBlanks
            | Self::RecognisingText => Stage::Reading,
            Self::ChoosingFilename | Self::BuildingPdf => Stage::Saving,
        }
    }
}

/// Whose work a generation is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    /// A daemon job: the scanner feeds first.
    Live,
    /// A document start-up recovery resumes from the spool: no feeding.
    Recovery,
}

/// The count a snapshot carries: sheets while feeding and checking blanks,
/// pages once the blank check kept some. Never zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Count {
    /// Nothing to count yet ("No complete sheet yet" while feeding, no
    /// count line otherwise).
    None,
    /// Sheets with both faces stored ([`sheets_scanned`]).
    Sheets(NonZeroU32),
    /// Pages kept after the blank check (the workload, not pages read), or
    /// the pages of the published document.
    Pages(NonZeroU32),
}

impl Count {
    /// `n` sheets (none for zero; a count past `u32::MAX` stays there).
    #[must_use]
    pub fn sheets(n: usize) -> Self {
        NonZeroU32::new(u32::try_from(n).unwrap_or(u32::MAX)).map_or(Self::None, Self::Sheets)
    }

    /// `n` pages (none for zero; a count past `u32::MAX` stays there).
    #[must_use]
    pub fn pages(n: usize) -> Self {
        NonZeroU32::new(u32::try_from(n).unwrap_or(u32::MAX)).map_or(Self::None, Self::Pages)
    }
}

/// How a generation ended, for a menu that is open when it ends. Fixed
/// kinds only; what the job really did is its result's, not this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// A complete PDF was published (a fallback name included): "Saved".
    Saved,
    /// The feeder was empty: nothing was scanned.
    FeederEmpty,
    /// Processing was left for the next start, with no error of the scan's
    /// own.
    Paused,
    /// Anything that needs the owner's attention, as the failure-only
    /// notice names it ([`notify::attention`]).
    Attention(Attention),
}

impl Outcome {
    /// The outcome of a job's end: a pause for a job told to stop after a
    /// clean scan, a failure for one whose scan had failed.
    #[must_use]
    pub fn of_end(end: &JobEnd) -> Self {
        match end {
            JobEnd::Done(result) => Self::of_result(result),
            JobEnd::Interrupted { failed: false, .. } => Self::Paused,
            JobEnd::Interrupted { failed: true, .. } => Self::Attention(Attention::DidNotFinish),
        }
    }

    /// The outcome of a job's (or a resumed document's) result, decided as
    /// the failure-only notices decide ([`notify::attention`]).
    #[must_use]
    pub fn of_result(result: &JobResult) -> Self {
        if is_lost(result) {
            return Self::Attention(Attention::Interrupted);
        }
        if notify::is_deferral(result) {
            return Self::Paused;
        }
        if let Some(what) = notify::attention(result) {
            return Self::Attention(what);
        }
        match (&result.scan, &result.document) {
            (_, Document::Published { .. }) => Self::Saved,
            (ScanEnd::EmptyFeeder, _) => Self::FeederEmpty,
            // `attention` names every other outcome; should it ever not,
            // the result is not a success to announce.
            _ => Self::Attention(Attention::DidNotFinish),
        }
    }
}

/// The end of a generation, on its last snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Terminal {
    pub outcome: Outcome,
    /// The elapsed time when the work ended: the clock stops here.
    pub elapsed: Duration,
}

/// One observation. See the module documentation for what it may hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Snapshot {
    /// The work it belongs to: a new number for each job and each resumed
    /// document, rising within one worker process.
    pub generation: u64,
    /// Its place within the generation, from 1: a later snapshot has a
    /// higher number.
    pub sequence: u64,
    pub kind: Kind,
    pub step: Step,
    pub count: Count,
    /// When the work began (the worker's entry to the job, or this attempt
    /// at a resumed document), on the monotonic clock.
    pub started: Instant,
    /// Only on the generation's last snapshot: how it ended.
    pub terminal: Option<Terminal>,
}

impl Snapshot {
    /// The stage the step belongs to.
    #[must_use]
    pub const fn stage(&self) -> Stage {
        self.step.stage()
    }

    /// The elapsed time at `now`; frozen at the end for the last snapshot.
    #[must_use]
    pub fn elapsed(&self, now: Instant) -> Duration {
        match self.terminal {
            Some(terminal) => terminal.elapsed,
            None => now.saturating_duration_since(self.started),
        }
    }
}

/// Where the observations go. Every call returns at once: none waits for
/// whoever consumes them, not even on a lock.
pub trait Sink: Sync {
    /// A new generation begins: its number, higher than every earlier one.
    /// Whatever is still live of an earlier generation is obsolete.
    fn begin(&self) -> u64;

    /// The latest observation: it replaces the one before (a generation's
    /// last snapshot, the one with its terminal, is kept apart).
    fn replace(&self, snapshot: Snapshot);

    /// The generation has ended: nothing of it may be shown from now on
    /// unless it is already showing (a display must not be started for
    /// it), and nothing live of it is given any more. Set before the worker
    /// sends the job's end.
    fn seal(&self, generation: u64);
}

/// The sheets a job has scanned: the sheets [`spool::sheet_pairs`] pairs in
/// `sides` (every side record, as the manifest holds them).
#[must_use]
pub fn sheets_scanned(sides: &[SideRecord]) -> usize {
    spool::sheet_pairs(sides).pairs.len()
}

/// The tracker that observes nothing, for [`Tracker::or_off`].
static OFF: Tracker<'static> = Tracker::off();

/// One generation's observer. See the module documentation.
pub struct Tracker<'s> {
    /// `None`: progress is off, and nothing is observed.
    on: Option<On<'s>>,
}

struct On<'s> {
    sink: &'s dyn Sink,
    generation: u64,
    kind: Kind,
    started: Instant,
    state: Mutex<State>,
}

/// What the tracker has observed so far.
#[derive(Clone, Copy)]
struct State {
    /// The sequence number of the last snapshot sent (0: none yet).
    sequence: u64,
    /// The last step observed (`None`: nothing shown yet).
    step: Option<Step>,
    count: Count,
    /// The generation has ended: nothing more is observed.
    ended: bool,
}

impl<'s> Tracker<'s> {
    /// A tracker that observes nothing (`progress` off, or work that shows
    /// no item).
    #[must_use]
    pub const fn off() -> Self {
        Self { on: None }
    }

    /// A new generation of `kind`, beginning now, observed into `sink`.
    #[must_use]
    pub fn start(sink: &'s dyn Sink, kind: Kind) -> Self {
        Self::start_at(sink, kind, Instant::now())
    }

    /// A new generation that began at `started`.
    #[must_use]
    pub fn start_at(sink: &'s dyn Sink, kind: Kind, started: Instant) -> Self {
        Self {
            on: Some(On {
                sink,
                generation: sink.begin(),
                kind,
                started,
                state: Mutex::new(State {
                    sequence: 0,
                    step: None,
                    count: Count::None,
                    ended: false,
                }),
            }),
        }
    }

    /// `progress`, or a tracker that observes nothing: for code that may run
    /// without one (`scand scan`).
    #[must_use]
    pub fn or_off<'t>(progress: Option<&'t Tracker<'t>>) -> &'t Tracker<'t> {
        progress.unwrap_or(&OFF)
    }

    /// A tracker into `sink` if there is one (progress on), else
    /// [`Tracker::off`].
    #[must_use]
    pub fn start_if(sink: Option<&'s dyn Sink>, kind: Kind) -> Self {
        sink.map_or_else(Self::off, |sink| Self::start(sink, kind))
    }

    /// Whether anything is observed.
    #[must_use]
    pub fn is_on(&self) -> bool {
        self.on.is_some()
    }

    /// The generation's number (`None` when off).
    #[must_use]
    pub fn generation(&self) -> Option<u64> {
        self.on.as_ref().map(|on| on.generation)
    }

    /// The scanner accepted the connection: Scanning.
    pub fn connected(&self) {
        self.observe(|state| state.step = Some(Step::Feeding));
    }

    /// A side was stored (`sides`: every side record now): the sheet count
    /// is recounted, and sent if it rose. Only while feeding.
    pub fn side_stored(&self, sides: &[SideRecord]) {
        let Some(on) = &self.on else {
            return;
        };
        if on.lock().step != Some(Step::Feeding) {
            return;
        }
        let count = Count::sheets(sheets_scanned(sides));
        self.observe(|state| {
            if rises(state.count, count) {
                state.count = count;
            }
        });
    }

    /// Feeding ended with sides to process: Reading, the sheet count kept.
    pub fn preparing_pages(&self) {
        self.step(Step::PreparingPages);
    }

    /// Recovery resumes a document (`sides`: its reopened manifest's
    /// records): Reading, with the sheets they pair.
    pub fn resuming(&self, sides: &[SideRecord]) {
        if self.on.is_none() {
            return;
        }
        let count = Count::sheets(sheets_scanned(sides));
        self.observe(|state| {
            state.step = Some(Step::CountingSheets);
            state.count = count;
        });
    }

    /// The blank check begins: the sheet count kept.
    pub fn checking_blanks(&self) {
        self.step(Step::CheckingBlanks);
    }

    /// The blank check kept `pages` pages, which are now read: the count
    /// turns to pages.
    pub fn recognising(&self, pages: usize) {
        self.observe(|state| {
            state.step = Some(Step::RecognisingText);
            state.count = Count::pages(pages);
        });
    }

    /// The name model is about to be asked: Saving.
    pub fn choosing_filename(&self) {
        self.step(Step::ChoosingFilename);
    }

    /// The PDF is about to be built: Saving.
    pub fn building_pdf(&self) {
        self.step(Step::BuildingPdf);
    }

    /// The job ended with `end`: its outcome, if anything was shown, then
    /// the seal.
    pub fn end(&self, end: &JobEnd) {
        let pages = match end {
            JobEnd::Done(result) => published_pages(result),
            JobEnd::Interrupted { .. } => None,
        };
        self.close(Outcome::of_end(end), pages);
    }

    /// The resumed document (or the job) ended with `result`.
    pub fn end_result(&self, result: &JobResult) {
        self.close(Outcome::of_result(result), published_pages(result));
    }

    /// Move to `step`, keeping the count.
    fn step(&self, step: Step) {
        self.observe(|state| state.step = Some(step));
    }

    /// Apply `change` to the state and send what it became, if it changed
    /// and the step did not go back. Nothing after the end.
    fn observe(&self, change: impl FnOnce(&mut State)) {
        let Some(on) = &self.on else {
            return;
        };
        let snapshot = {
            let mut state = on.lock();
            if state.ended {
                return;
            }
            let before = (state.step, state.count);
            let mut next = *state;
            change(&mut next);
            let backwards = matches!((before.0, next.step), (Some(was), Some(now)) if now < was);
            if backwards || (next.step, next.count) == before {
                return;
            }
            let Some(step) = next.step else {
                return;
            };
            next.sequence += 1;
            *state = next;
            on.snapshot(&state, step, None)
        };
        on.sink.replace(snapshot);
    }

    /// The end: the last snapshot with `outcome` (only if something was
    /// shown), then the seal. Once only.
    fn close(&self, outcome: Outcome, pages: Option<usize>) {
        let Some(on) = &self.on else {
            return;
        };
        let last = {
            let mut state = on.lock();
            if state.ended {
                return;
            }
            state.ended = true;
            state.step.map(|step| {
                state.sequence += 1;
                if let Some(pages) = pages {
                    state.count = Count::pages(pages);
                }
                let terminal = Terminal {
                    outcome,
                    elapsed: on.started.elapsed(),
                };
                on.snapshot(&state, step, Some(terminal))
            })
        };
        if let Some(last) = last {
            on.sink.replace(last);
        }
        on.sink.seal(on.generation);
    }
}

impl Drop for Tracker<'_> {
    /// A generation that was never ended is sealed all the same, without an
    /// outcome: no display may start for it later.
    fn drop(&mut self) {
        let Some(on) = &self.on else {
            return;
        };
        let ended = std::mem::replace(&mut on.lock().ended, true);
        if !ended {
            on.sink.seal(on.generation);
        }
    }
}

impl On<'_> {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn snapshot(&self, state: &State, step: Step, terminal: Option<Terminal>) -> Snapshot {
        Snapshot {
            generation: self.generation,
            sequence: state.sequence,
            kind: self.kind,
            step,
            count: state.count,
            started: self.started,
            terminal,
        }
    }
}

/// Whether the sheet count `to` is higher than `from` (a count of pages is
/// never replaced by sheets).
fn rises(from: Count, to: Count) -> bool {
    match (from, to) {
        (Count::None, Count::Sheets(_)) => true,
        (Count::Sheets(a), Count::Sheets(b)) => b > a,
        _ => false,
    }
}

/// The pages of the document `result` published, if it published one.
fn published_pages(result: &JobResult) -> Option<usize> {
    match &result.document {
        Document::Published { pages, .. } => Some(*pages),
        Document::NotPublished(_) => None,
    }
}

/// The spool as the scan session's sink, with the sheet count observed:
/// after every side the spool stored (its `side_ended` returned success:
/// the JPEG checked, synced, renamed and recorded in the manifest), the
/// tracker recounts the sheets. Everything else is the spool's own: the
/// session sees the same answers, so the scanner gets the same commands.
///
/// Once any side's end has failed, nothing more is recounted for this scan:
/// the spool may have marked that side complete in memory before the write
/// that failed (its manifest), and a later successful end would write that
/// mark out, so a recount could pair a face whose write failed. The count
/// stays where it was; it never falls.
pub struct SheetWatch<'a, 's> {
    spool: &'a mut Spool,
    progress: &'a Tracker<'s>,
    /// A side's end failed: the count rises no more.
    failed: bool,
}

impl<'a, 's> SheetWatch<'a, 's> {
    #[must_use]
    pub fn new(spool: &'a mut Spool, progress: &'a Tracker<'s>) -> Self {
        Self {
            spool,
            progress,
            failed: false,
        }
    }
}

impl ScanSink for SheetWatch<'_, '_> {
    fn side_started(&mut self, side: Side, page: PageStart) -> io::Result<()> {
        self.spool.side_started(side, page)
    }

    fn data(&mut self, side: Side, chunk: &[u8]) -> io::Result<()> {
        self.spool.data(side, chunk)
    }

    fn side_ended(&mut self, side: Side, page: PageEnd) -> io::Result<()> {
        if let Err(e) = self.spool.side_ended(side, page) {
            self.failed = true;
            return Err(e);
        }
        if !self.failed {
            self.progress.side_stored(&self.spool.manifest().sides);
        }
        Ok(())
    }
}

/// The production [`Sink`]: the latest live snapshot and, kept apart, the
/// last snapshot (the one with the terminal) of the generation that ended,
/// for the worker's display supervisor. Bounded: it never holds more than
/// those two.
///
/// # What is kept
///
/// Only the newest generation begun is current. A snapshot is refused
/// unless it belongs to the current generation, that generation is neither
/// sealed nor already given its terminal snapshot, and its sequence is
/// higher than every sequence accepted for that generation before, whether
/// that one is still held, was taken or was replaced: the high-water mark
/// is the producer's, not what the slots hold. A terminal snapshot drops
/// the live one, and a terminal not yet taken is replaced by a newer
/// generation's (whose display must then close the older one: see below).
/// [`Sink::begin`] drops the live snapshot of the generation before;
/// [`Sink::seal`] of the current generation drops its live snapshot. A
/// seal of a generation never begun is ignored.
///
/// # The producer never waits
///
/// [`Sink::begin`], [`Sink::replace`] and [`Sink::seal`] take only a lock
/// that serialises producers among themselves; the consumer never takes it.
/// A snapshot is stored as atomic words under a version counter, the event
/// counter is raised, and the consumer's thread, if one has waited, is
/// unparked: no step waits for the consumer, whatever the consumer is doing
/// or wherever it was descheduled. A live snapshot is never dropped because
/// the consumer is busy; a terminal and a seal are never lost.
///
/// # The consumer
///
/// One consumer thread, the supervisor: the first thread that calls
/// [`Latest::wait`] is the one woken, and `wait` from any other thread
/// panics. It is woken by [`Thread::unpark`], so any other parking it does
/// may wake early. [`Latest::take`] and [`Latest::is_sealed`] never wait
/// for a producer.
///
/// * [`Latest::take`] gives the next snapshot at once, or `None`: the
///   ended generation's terminal snapshot first, then the live one; each
///   once. Generations come in order: an earlier generation's terminal is
///   given before anything of a later one, unless a later terminal
///   replaced it. A live snapshot is never one of a generation sealed, or
///   older than the newest begun, before the call began, nor one that
///   arrived after its generation's terminal, nor older than one already
///   given.
/// * [`Latest::wait`] gives what `take` would, as soon as there is
///   something; and it returns `None` early when anything else happened
///   (a generation begun or sealed) since the consumer's previous return
///   from `take` or `wait` (or since the slot was made), so a seal that
///   comes between the consumer's last look and its `wait` still wakes it
///   at once; otherwise `None` at `timeout`.
/// * [`Latest::is_sealed`] says whether a generation has ended, and
///   [`Latest::begun`] which is the newest begun.
/// * [`Latest::nudge`] makes the consumer's `wait` return at once, with no
///   change to the slot: for the consumer's owner, to stop it.
///
/// On every return of `wait`, whatever it returned, the consumer:
///
/// 1. shows a live snapshot it got (a display for its generation, after
///    retiring one of an earlier generation);
/// 2. freezes the display on a terminal of the generation it shows, and
///    ignores a terminal of any other (no display starts for a result);
/// 3. ends the display it shows, open or frozen, if `begun` names a newer
///    generation, whether or not that one has shown anything;
/// 4. asks `is_sealed` of the generation it shows. If it has ended and its
///    terminal was not given, the consumer calls `take` once more: a
///    [`Tracker`] stores its terminal before its seal, so that `take` gives
///    it unless a newer generation's terminal replaced it. Without it, the
///    display closes.
pub struct Latest {
    /// The producers' own state; only producers lock it.
    producer: Mutex<Producer>,
    /// The latest live snapshot.
    live: Shelf,
    /// The last snapshot of the generation that ended.
    last: Shelf,
    /// The newest generation begun.
    begun: AtomicU64,
    /// The newest generation sealed: every generation up to it is over.
    sealed: AtomicU64,
    /// Raised by every change a consumer should look at: a snapshot kept, a
    /// generation begun or sealed.
    events: AtomicU64,
    /// The event count when the consumer last returned from `take` or
    /// `wait`.
    seen: AtomicU64,
    /// The consumer's own (no producer locks it): a live snapshot taken
    /// together with an earlier generation's terminal, given after it.
    held: Mutex<Option<Snapshot>>,
    /// The consumer's thread, once it has waited.
    waiter: OnceLock<Thread>,
    /// The origin of the snapshots' start times as stored.
    epoch: Instant,
}

/// What the producers know of the current generation.
struct Producer {
    /// The newest generation begun (0: none yet).
    generation: u64,
    /// The highest sequence accepted for it (0: none).
    high: u64,
    /// Its terminal snapshot was accepted: nothing more of it is.
    ended: bool,
}

impl Default for Latest {
    fn default() -> Self {
        Self::new()
    }
}

impl Latest {
    #[must_use]
    pub fn new() -> Self {
        Self {
            producer: Mutex::new(Producer {
                generation: 0,
                high: 0,
                ended: false,
            }),
            live: Shelf::new(),
            last: Shelf::new(),
            begun: AtomicU64::new(0),
            sealed: AtomicU64::new(0),
            events: AtomicU64::new(0),
            seen: AtomicU64::new(0),
            held: Mutex::new(None),
            waiter: OnceLock::new(),
            epoch: Instant::now(),
        }
    }

    /// The producers' lock (never the consumer's).
    fn producer(&self) -> MutexGuard<'_, Producer> {
        self.producer.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The next snapshot to show, without waiting: an ended generation's
    /// last snapshot first, then the live one. Each is given once. See the
    /// type's documentation.
    #[must_use]
    pub fn take(&self) -> Option<Snapshot> {
        // The events counted before the slots are looked at are seen; any
        // later one makes the next `wait` return at once.
        self.seen
            .store(self.events.load(Ordering::Acquire), Ordering::Relaxed);
        self.next()
    }

    /// The next snapshot, waiting up to `timeout` for one, or for any other
    /// change since the consumer's previous return from `take` or `wait`
    /// (then `None` at once). For the one consumer thread, never a job's:
    /// see the type's documentation.
    ///
    /// # Panics
    ///
    /// If called from a thread other than the first that called it.
    #[must_use]
    pub fn wait(&self, timeout: Duration) -> Option<Snapshot> {
        let me = thread::current();
        let waiter = self.waiter.get_or_init(|| me.clone());
        assert_eq!(
            waiter.id(),
            me.id(),
            "progress::Latest::wait is for one consumer thread"
        );
        // Either a producer that raises the event count after this fence
        // finds the waiter, or this thread sees its event below.
        fence(Ordering::SeqCst);
        let deadline = Instant::now().checked_add(timeout);
        loop {
            let events = self.events.load(Ordering::Acquire);
            let before = self.seen.swap(events, Ordering::Relaxed);
            let next = self.next();
            if next.is_some() || events != before {
                return next;
            }
            // Nothing new. A producer's unpark that comes after the load
            // above makes the park return at once (its token is kept).
            match deadline {
                Some(deadline) => {
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return None;
                    }
                    thread::park_timeout(left);
                }
                None => thread::park(),
            }
        }
    }

    /// Wake the consumer: its `wait` returns at once (with `None` unless a
    /// snapshot is there), though no snapshot, generation or seal changed.
    /// For whoever owns the consumer's thread, to stop it; never waits.
    pub fn nudge(&self) {
        self.changed();
    }

    /// The newest generation begun (0: none yet): a display of an older one
    /// has been superseded, ended or not.
    #[must_use]
    pub fn begun(&self) -> u64 {
        self.begun.load(Ordering::Acquire)
    }

    /// Whether `generation` has ended: no display may be started for it.
    #[must_use]
    pub fn is_sealed(&self, generation: u64) -> bool {
        generation <= self.sealed.load(Ordering::Acquire)
    }

    /// The terminal snapshot if there is one, else the live one if it is
    /// still current.
    fn next(&self) -> Option<Snapshot> {
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(last) = self.last.take().and_then(|words| self.unpack(words)) {
            // A held live snapshot of the same generation is superseded.
            if held.is_some_and(|live| live.generation <= last.generation) {
                *held = None;
            }
            return Some(last);
        }
        // A newer live snapshot on the shelf replaces the one held.
        let was_held = held.take();
        let live = self
            .live
            .take()
            .and_then(|words| self.unpack(words))
            .or(was_held)?;
        // The terminal of an earlier generation may have come just before
        // this live one: it is given first, and the live one after it.
        if let Some(last) = self.last.take().and_then(|words| self.unpack(words)) {
            if last.generation < live.generation {
                *held = Some(live);
            }
            return Some(last);
        }
        // A begin or a seal drops the live snapshot too; this covers a
        // consumer between the producer's two steps, and a held one.
        let current = live.generation == self.begun.load(Ordering::Acquire)
            && !self.is_sealed(live.generation);
        current.then_some(live)
    }

    /// A change the consumer should look at: counted, then its thread
    /// woken. Neither step waits.
    fn changed(&self) {
        self.events.fetch_add(1, Ordering::Release);
        // Pairs with the fence in `wait`: see there.
        fence(Ordering::SeqCst);
        if let Some(waiter) = self.waiter.get() {
            waiter.unpark();
        }
    }

    fn pack(&self, snapshot: &Snapshot) -> [u64; WORDS] {
        pack(snapshot, self.epoch)
    }

    fn unpack(&self, words: [u64; WORDS]) -> Option<Snapshot> {
        unpack(words, self.epoch)
    }
}

impl Sink for Latest {
    fn begin(&self) -> u64 {
        let generation = {
            let mut producer = self.producer();
            producer.generation += 1;
            producer.high = 0;
            producer.ended = false;
            self.begun.store(producer.generation, Ordering::Release);
            self.live.clear();
            producer.generation
        };
        self.changed();
        generation
    }

    fn replace(&self, snapshot: Snapshot) {
        let words = self.pack(&snapshot);
        {
            let mut producer = self.producer();
            let current = producer.generation != 0 && snapshot.generation == producer.generation;
            if !current
                || producer.ended
                || snapshot.sequence <= producer.high
                || self.is_sealed(snapshot.generation)
            {
                return;
            }
            producer.high = snapshot.sequence;
            if snapshot.terminal.is_some() {
                producer.ended = true;
                // The live one first: a consumer never gets it after the
                // terminal.
                self.live.clear();
                self.last.put(words);
            } else {
                self.live.put(words);
            }
        }
        self.changed();
    }

    fn seal(&self, generation: u64) {
        {
            let producer = self.producer();
            if generation == 0 || generation > producer.generation {
                return;
            }
            if self.sealed.fetch_max(generation, Ordering::AcqRel) >= generation {
                return;
            }
            // The live shelf holds nothing but the current generation.
            if generation == producer.generation {
                self.live.clear();
            }
        }
        self.changed();
    }
}

/// The atomic words one snapshot is stored as ([`pack`]).
const WORDS: usize = 5;

/// [`Shelf::state`]: a producer is writing the words.
const WRITING: u64 = 1;
/// [`Shelf::state`]: the words hold a snapshot not yet taken.
const FULL: u64 = 2;
/// [`Shelf::state`]: one step of the version, above the two flags.
const VERSION: u64 = 4;

/// One snapshot's place, written by one producer at a time and taken by the
/// consumer, with atomic operations only (a sequence lock whose reader
/// claims what it read). Neither side waits for the other: a writer marks
/// the state, stores the words and publishes a new version; a reader that
/// read words while a writer stored them finds the state changed when it
/// claims them, and reads again (or finds the shelf being written, and
/// takes nothing: the writer's event follows).
struct Shelf {
    /// [`WRITING`], [`FULL`] and the version.
    state: AtomicU64,
    words: [AtomicU64; WORDS],
}

impl Shelf {
    const fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            words: [const { AtomicU64::new(0) }; WORDS],
        }
    }

    /// Store `words`, replacing what is there. Producers only, one at a time
    /// (under [`Latest::producer`]).
    fn put(&self, words: [u64; WORDS]) {
        // Acquire: the stores below stay after the mark, and a reader's
        // claim that came first is seen.
        let before = self.state.fetch_or(WRITING, Ordering::Acquire);
        for (word, value) in self.words.iter().zip(words) {
            word.store(value, Ordering::Relaxed);
        }
        self.state.store(
            (before & !WRITING).wrapping_add(VERSION) | FULL,
            Ordering::Release,
        );
    }

    /// Drop what is there. Producers only, one at a time.
    fn clear(&self) {
        self.state.fetch_and(!FULL, Ordering::AcqRel);
    }

    /// The words, claimed: `None` if the shelf is empty or being written.
    fn take(&self) -> Option<[u64; WORDS]> {
        let mut seen = self.peek()?;
        loop {
            match self.claim(seen.0) {
                Ok(()) => return Some(seen.1),
                Err(()) => seen = self.peek()?,
            }
        }
    }

    /// The first half of [`Shelf::take`]: the state and the words, read but
    /// not claimed.
    fn peek(&self) -> Option<(u64, [u64; WORDS])> {
        let state = self.state.load(Ordering::Acquire);
        if state & FULL == 0 || state & WRITING != 0 {
            return None;
        }
        let words = std::array::from_fn(|i| self.words[i].load(Ordering::Relaxed));
        Some((state, words))
    }

    /// The second half: claim the words read under `state`. Fails if a
    /// producer wrote or cleared the shelf, or the words were taken, since.
    fn claim(&self, state: u64) -> Result<(), ()> {
        self.state
            .compare_exchange(state, state & !FULL, Ordering::AcqRel, Ordering::Acquire)
            .map(drop)
            .map_err(drop)
    }
}

/// [`Snapshot::step`] by its place in the order of [`Step`].
const STEPS: [Step; 7] = [
    Step::Feeding,
    Step::PreparingPages,
    Step::CountingSheets,
    Step::CheckingBlanks,
    Step::RecognisingText,
    Step::ChoosingFilename,
    Step::BuildingPdf,
];

/// Every [`Attention`], each at the index [`attention_index`] gives it.
const ATTENTIONS: [Attention; 11] = [
    Attention::CouldNotStart,
    Attention::IncompletePdf,
    Attention::AllBlank,
    Attention::KeptNoPdf,
    Attention::NoPagesScanned,
    Attention::DidNotFinish,
    Attention::Interrupted,
    Attention::Paused,
    Attention::Quarantined,
    Attention::ServiceFailed,
    Attention::VisionDamaged,
];

const fn step_index(step: Step) -> u64 {
    match step {
        Step::Feeding => 0,
        Step::PreparingPages => 1,
        Step::CountingSheets => 2,
        Step::CheckingBlanks => 3,
        Step::RecognisingText => 4,
        Step::ChoosingFilename => 5,
        Step::BuildingPdf => 6,
    }
}

const fn attention_index(attention: Attention) -> u64 {
    match attention {
        Attention::CouldNotStart => 0,
        Attention::IncompletePdf => 1,
        Attention::AllBlank => 2,
        Attention::KeptNoPdf => 3,
        Attention::NoPagesScanned => 4,
        Attention::DidNotFinish => 5,
        Attention::Interrupted => 6,
        Attention::Paused => 7,
        Attention::Quarantined => 8,
        Attention::ServiceFailed => 9,
        Attention::VisionDamaged => 10,
    }
}

/// A snapshot as [`WORDS`] words: generation, sequence, the start as signed
/// nanoseconds from `epoch`, the small fields, and the frozen elapsed
/// nanoseconds. The small fields: bit 0 the kind, bits 1-3 the step, bits
/// 4-5 the count's unit, bit 6 a terminal, bits 7-8 the outcome, bits 9-12
/// the attention, bits 32-63 the count.
fn pack(snapshot: &Snapshot, epoch: Instant) -> [u64; WORDS] {
    let nanos = |d: Duration| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX);
    let started = match snapshot.started.checked_duration_since(epoch) {
        Some(after) => nanos(after),
        None => -nanos(epoch.duration_since(snapshot.started)),
    };
    let (unit, count) = match snapshot.count {
        Count::None => (0, 0),
        Count::Sheets(n) => (1, n.get()),
        Count::Pages(n) => (2, n.get()),
    };
    let mut small = u64::from(snapshot.kind == Kind::Recovery)
        | step_index(snapshot.step) << 1
        | unit << 4
        | u64::from(count) << 32;
    let mut elapsed = 0;
    if let Some(terminal) = snapshot.terminal {
        let (outcome, attention) = match terminal.outcome {
            Outcome::Saved => (0, 0),
            Outcome::FeederEmpty => (1, 0),
            Outcome::Paused => (2, 0),
            Outcome::Attention(what) => (3, attention_index(what)),
        };
        small |= 1 << 6 | outcome << 7 | attention << 9;
        elapsed = u64::try_from(terminal.elapsed.as_nanos()).unwrap_or(u64::MAX);
    }
    [
        snapshot.generation,
        snapshot.sequence,
        started.cast_unsigned(),
        small,
        elapsed,
    ]
}

/// The snapshot [`pack`] made `words` from (`None` only for words it
/// cannot have made).
fn unpack(words: [u64; WORDS], epoch: Instant) -> Option<Snapshot> {
    let [generation, sequence, started, small, elapsed] = words;
    let started = started.cast_signed();
    let started = if started >= 0 {
        epoch.checked_add(Duration::from_nanos(started.unsigned_abs()))?
    } else {
        epoch.checked_sub(Duration::from_nanos(started.unsigned_abs()))?
    };
    let field = |shift: u32, bits: u32| (small >> shift) & ((1 << bits) - 1);
    let kind = if field(0, 1) == 0 {
        Kind::Live
    } else {
        Kind::Recovery
    };
    let step = *STEPS.get(usize::try_from(field(1, 3)).ok()?)?;
    let n = u32::try_from(small >> 32).ok()?;
    let count = match field(4, 2) {
        0 => Count::None,
        1 => Count::Sheets(NonZeroU32::new(n)?),
        2 => Count::Pages(NonZeroU32::new(n)?),
        _ => return None,
    };
    let terminal = if field(6, 1) == 0 {
        None
    } else {
        let outcome = match field(7, 2) {
            0 => Outcome::Saved,
            1 => Outcome::FeederEmpty,
            2 => Outcome::Paused,
            _ => Outcome::Attention(*ATTENTIONS.get(usize::try_from(field(9, 4)).ok()?)?),
        };
        Some(Terminal {
            outcome,
            elapsed: Duration::from_nanos(elapsed),
        })
    };
    Some(Snapshot {
        generation,
        sequence,
        kind,
        step,
        count,
        started,
        terminal,
    })
}

pub mod display;
pub mod wire;

#[cfg(test)]
pub(crate) mod testkit;

#[cfg(test)]
mod tests;
