//! The tracker's rules (order, no progress after the end, the seal), the
//! sheet count over a real spool driven as the scan session drives it (both
//! faces open at once, ends in either order, a failed write, a side cut
//! off, irregular sheets, recovery from the reopened manifest), the outcome
//! of each kind of end, and the latest-snapshot slot.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::{FixedOffset, TimeZone};

use super::testkit::{Event, Recording, pages, sheets};
use super::{
    ATTENTIONS, Count, Kind, Latest, Outcome, STEPS, SheetWatch, Sink, Snapshot, Stage, Step,
    Terminal, Tracker, attention_index, sheets_scanned,
};
use crate::daemon::JobEnd;
use crate::daemon::jobs::{lost_end, refused_end};
use crate::esci2::session::ScanSink;
use crate::esci2::token::{ImageFormat, PageEnd, PageStart, ParaParams, Side};
use crate::notify::Attention;
use crate::publish::fault::{self, Point};
use crate::scan::outcome::{
    Document, Failure, JobResult, Link, NoDocument, ScanEnd, ScannerStatus, SpoolFate,
};
use crate::spool::{JobParams, Spool, test_info, test_limits};
use crate::testdir::{Scratch, frame_jpeg};

// ---- the tracker ----------------------------------------------------------------------------------------------

/// A finished job's result with this scan end and document.
fn result(scan: ScanEnd, document: Document) -> JobResult {
    JobResult {
        job_id: "job".to_owned(),
        scan,
        scanner: ScannerStatus {
            link: Link::Up,
            feeder: None,
        },
        sides_scanned: 2,
        blank_dropped: Vec::new(),
        show_through_dropped: Vec::new(),
        document,
        spool: SpoolFate::Removed,
        warnings: Vec::new(),
    }
}

fn published(pages: usize, incomplete: bool) -> Document {
    Document::Published {
        path: PathBuf::from("/out/2026-12-06 Scan.pdf"),
        pages,
        incomplete,
        model_named: false,
    }
}

fn saved(pages: usize) -> JobEnd {
    JobEnd::Done(Box::new(result(ScanEnd::Complete, published(pages, false))))
}

#[test]
fn a_job_is_one_generation_whose_steps_come_once_each_in_order() {
    let sink = Recording::default();
    let tracker = Tracker::start(&sink, Kind::Live);
    assert_eq!(tracker.generation(), Some(1));
    tracker.connected();
    tracker.preparing_pages();
    tracker.checking_blanks();
    tracker.recognising(3);
    tracker.choosing_filename();
    tracker.building_pdf();
    tracker.end(&saved(3));
    let snapshots = sink.snapshots();
    assert_eq!(
        sink.shown(),
        [
            (Step::Feeding, Count::None, None),
            (Step::PreparingPages, Count::None, None),
            (Step::CheckingBlanks, Count::None, None),
            (Step::RecognisingText, pages(3), None),
            (Step::ChoosingFilename, pages(3), None),
            (Step::BuildingPdf, pages(3), None),
            (Step::BuildingPdf, pages(3), Some(Outcome::Saved)),
        ]
    );
    let stages: Vec<Stage> = snapshots.iter().map(Snapshot::stage).collect();
    assert_eq!(
        stages,
        [
            Stage::Scanning,
            Stage::Reading,
            Stage::Reading,
            Stage::Reading,
            Stage::Saving,
            Stage::Saving,
            Stage::Saving,
        ]
    );
    // One generation, numbered in order, all live, from one start.
    assert!(snapshots.iter().all(|s| s.generation == 1));
    let sequences: Vec<u64> = snapshots.iter().map(|s| s.sequence).collect();
    assert_eq!(sequences, [1, 2, 3, 4, 5, 6, 7]);
    assert!(snapshots.iter().all(|s| s.kind == Kind::Live));
    assert!(snapshots.iter().all(|s| s.started == snapshots[0].started));
    // Begun first, sealed last, after the outcome.
    let events = sink.events();
    assert_eq!(events.first(), Some(&Event::Begin(1)));
    assert_eq!(events.last(), Some(&Event::Seal(1)));
}

#[test]
fn a_step_never_goes_back_and_an_unchanged_one_sends_nothing() {
    let sink = Recording::default();
    let tracker = Tracker::start(&sink, Kind::Live);
    tracker.connected();
    tracker.connected();
    tracker.checking_blanks();
    tracker.preparing_pages();
    tracker.connected();
    tracker.checking_blanks();
    assert_eq!(
        sink.shown(),
        [
            (Step::Feeding, Count::None, None),
            (Step::CheckingBlanks, Count::None, None),
        ]
    );
}

#[test]
fn nothing_is_observed_after_the_end_and_the_end_comes_once() {
    let sink = Recording::default();
    let tracker = Tracker::start(&sink, Kind::Live);
    tracker.connected();
    tracker.end(&saved(1));
    tracker.preparing_pages();
    tracker.recognising(2);
    tracker.building_pdf();
    tracker.end(&saved(1));
    tracker.end_result(&result(ScanEnd::Complete, published(1, false)));
    drop(tracker);
    assert_eq!(
        sink.events()
            .into_iter()
            .map(|e| match e {
                Event::Snapshot(s) => format!("{:?} {:?}", s.step, s.terminal.map(|t| t.outcome)),
                other => format!("{other:?}"),
            })
            .collect::<Vec<_>>(),
        ["Begin(1)", "Feeding None", "Feeding Some(Saved)", "Seal(1)"]
    );
}

#[test]
fn a_generation_that_showed_nothing_ends_with_a_seal_and_no_outcome() {
    // A job that never reached the scanner: no Scanning, and no result
    // shown out of nowhere either.
    let sink = Recording::default();
    let tracker = Tracker::start(&sink, Kind::Live);
    tracker.end(&refused_end("the scanner cannot be reached".to_owned()));
    assert_eq!(sink.events(), [Event::Begin(1), Event::Seal(1)]);
}

#[test]
fn a_tracker_dropped_without_an_end_seals_its_generation() {
    let sink = Recording::default();
    {
        let tracker = Tracker::start(&sink, Kind::Live);
        tracker.connected();
    }
    let events = sink.events();
    assert_eq!(events.len(), 3, "{events:?}");
    assert_eq!(events.last(), Some(&Event::Seal(1)));
    assert!(sink.snapshots().iter().all(|s| s.terminal.is_none()));
}

#[test]
fn each_generation_has_a_new_number_and_its_own_clock() {
    let sink = Recording::default();
    let first = Tracker::start(&sink, Kind::Live);
    first.connected();
    first.end(&saved(1));
    let later = Instant::now() + Duration::from_secs(1);
    let second = Tracker::start_at(&sink, Kind::Recovery, later);
    second.resuming(&[]);
    second.end(&saved(1));
    let snapshots = sink.snapshots();
    assert_eq!(
        snapshots
            .iter()
            .map(|s| (s.generation, s.sequence, s.kind))
            .collect::<Vec<_>>(),
        [
            (1, 1, Kind::Live),
            (1, 2, Kind::Live),
            (2, 1, Kind::Recovery),
            (2, 2, Kind::Recovery),
        ]
    );
    assert_eq!(snapshots[2].started, later);
}

#[test]
fn the_elapsed_time_runs_from_the_start_and_stops_at_the_end() {
    let sink = Recording::default();
    let started = Instant::now().checked_sub(Duration::from_secs(25)).unwrap();
    let tracker = Tracker::start_at(&sink, Kind::Live, started);
    tracker.connected();
    tracker.end(&saved(1));
    let [live, last] = sink.snapshots()[..] else {
        panic!("{:?}", sink.snapshots());
    };
    let now = Instant::now();
    assert!(live.elapsed(now) >= Duration::from_secs(25));
    let frozen = last.terminal.unwrap().elapsed;
    assert!(frozen >= Duration::from_secs(25));
    assert_eq!(last.elapsed(now + Duration::from_secs(60)), frozen);
}

#[test]
fn an_off_tracker_observes_nothing() {
    let tracker = Tracker::off();
    assert!(!tracker.is_on());
    assert_eq!(tracker.generation(), None);
    tracker.connected();
    tracker.side_stored(&[]);
    tracker.resuming(&[]);
    tracker.recognising(4);
    tracker.end(&saved(4));
    assert!(Tracker::start_if(None, Kind::Live).generation().is_none());
    let sink = Recording::default();
    assert_eq!(
        Tracker::start_if(Some(&sink), Kind::Live).generation(),
        Some(1)
    );
}

/// A snapshot is plain data: it can hold no name, path, title or text.
#[test]
fn a_snapshot_is_small_plain_data() {
    fn plain<T: Copy + Send + Sync + 'static>() {}
    plain::<Snapshot>();
    assert!(std::mem::size_of::<Snapshot>() <= 96);
}

// ---- outcomes -------------------------------------------------------------------------------------------------

#[test]
fn every_end_has_the_outcome_its_failure_only_notice_names() {
    let deferred = Document::NotPublished(NoDocument::Deferred);
    let cases = [
        (saved(3), Outcome::Saved, Some(pages(3))),
        (
            JobEnd::Done(Box::new(result(
                ScanEnd::Failed(Failure::Interrupted),
                published(2, true),
            ))),
            Outcome::Attention(Attention::IncompletePdf),
            Some(pages(2)),
        ),
        (
            JobEnd::Done(Box::new(result(
                ScanEnd::EmptyFeeder,
                Document::NotPublished(NoDocument::NothingScanned),
            ))),
            Outcome::FeederEmpty,
            None,
        ),
        (
            JobEnd::Done(Box::new(result(
                ScanEnd::Complete,
                Document::NotPublished(NoDocument::AllBlank),
            ))),
            Outcome::Attention(Attention::AllBlank),
            None,
        ),
        (
            JobEnd::Done(Box::new(result(ScanEnd::Complete, deferred.clone()))),
            Outcome::Paused,
            None,
        ),
        (
            JobEnd::Done(Box::new(result(
                ScanEnd::Failed(Failure::Busy),
                Document::NotPublished(NoDocument::NothingScanned),
            ))),
            Outcome::Attention(Attention::CouldNotStart),
            None,
        ),
        (
            lost_end("the job panicked"),
            Outcome::Attention(Attention::Interrupted),
            None,
        ),
        (
            JobEnd::Interrupted {
                spool: PathBuf::from("/spool/job"),
                failed: false,
            },
            Outcome::Paused,
            None,
        ),
        (
            JobEnd::Interrupted {
                spool: PathBuf::from("/spool/job"),
                failed: true,
            },
            Outcome::Attention(Attention::DidNotFinish),
            None,
        ),
    ];
    for (end, outcome, count) in cases {
        assert_eq!(Outcome::of_end(&end), outcome, "{end:?}");
        let sink = Recording::default();
        let tracker = Tracker::start(&sink, Kind::Live);
        tracker.connected();
        tracker.end(&end);
        let last = *sink.snapshots().last().unwrap();
        assert_eq!(last.terminal.map(|t| t.outcome), Some(outcome), "{end:?}");
        // A published document's pages; otherwise the count as it was.
        assert_eq!(last.count, count.unwrap_or(Count::None), "{end:?}");
    }
}

// ---- the sheet count over a real spool ------------------------------------------------------------------------

const START: PageStart = PageStart {
    width: 850,
    padding: 10,
    height_estimate: 1550,
};
const END: PageEnd = PageEnd {
    width: 850,
    height: 1550,
};

fn new_spool(scratch: &Scratch) -> Spool {
    let started = FixedOffset::west_opt(8 * 3600)
        .unwrap()
        .with_ymd_and_hms(2026, 12, 6, 14, 30, 12)
        .unwrap();
    Spool::create(
        &scratch.path("spool"),
        "job-1",
        started,
        JobParams::from_para(&ParaParams::us_legal(
            300,
            ImageFormat::Jpeg { quality: 95 },
        )),
        test_info(&scratch.path("out")),
        test_limits(),
    )
    .unwrap()
}

/// Drives a [`SheetWatch`] as the scan session does, and reads back the
/// sheet counts the tracker sent.
struct Feed {
    scratch: Scratch,
    spool: Spool,
    sink: Recording,
}

impl Feed {
    fn new() -> Self {
        let scratch = Scratch::new("progress");
        let spool = new_spool(&scratch);
        Self {
            scratch,
            spool,
            sink: Recording::default(),
        }
    }

    /// Run `feed` against the watched spool, with the tracker connected.
    fn run(&mut self, feed: impl FnOnce(&mut SheetWatch<'_, '_>)) {
        let tracker = Tracker::start(&self.sink, Kind::Live);
        tracker.connected();
        let mut watch = SheetWatch::new(&mut self.spool, &tracker);
        feed(&mut watch);
    }

    /// The counts the tracker sent after Scanning began.
    fn counts(&self) -> Vec<Count> {
        self.sink
            .snapshots()
            .iter()
            .skip(1)
            .map(|s| s.count)
            .collect()
    }
}

fn begin(watch: &mut SheetWatch<'_, '_>, side: Side) {
    watch.side_started(side, START).unwrap();
    watch.data(side, &frame_jpeg(850, 1550, 64)).unwrap();
}

fn finish(watch: &mut SheetWatch<'_, '_>, side: Side) {
    watch.side_ended(side, END).unwrap();
}

fn whole(watch: &mut SheetWatch<'_, '_>, side: Side) {
    begin(watch, side);
    finish(watch, side);
}

#[test]
fn a_sheet_counts_when_its_second_face_is_stored_front_first_or_back_first() {
    for back_first in [false, true] {
        let scratch = Scratch::new("progress");
        let mut spool = new_spool(&scratch);
        let sink = Recording::default();
        let tracker = Tracker::start(&sink, Kind::Live);
        tracker.connected();
        let mut watch = SheetWatch::new(&mut spool, &tracker);
        // Both faces are open at once, as in a duplex feed.
        begin(&mut watch, Side::A);
        begin(&mut watch, Side::B);
        let (first, second) = if back_first {
            (Side::B, Side::A)
        } else {
            (Side::A, Side::B)
        };
        finish(&mut watch, first);
        assert_eq!(sink.snapshots().len(), 1, "{back_first}: one face stored");
        finish(&mut watch, second);
        assert_eq!(
            sink.shown(),
            [
                (Step::Feeding, Count::None, None),
                (Step::Feeding, sheets(1), None),
            ],
            "{back_first}"
        );
    }
}

#[test]
fn sheets_count_one_then_three_as_their_backs_are_stored() {
    let mut feed = Feed::new();
    feed.run(|watch| {
        for _ in 0..3 {
            whole(watch, Side::A);
            whole(watch, Side::B);
        }
    });
    assert_eq!(feed.counts(), [sheets(1), sheets(2), sheets(3)]);
}

#[test]
fn a_front_alone_never_counts() {
    // Simplex: every sheet is a front alone.
    let mut feed = Feed::new();
    feed.run(|watch| {
        for _ in 0..3 {
            whole(watch, Side::A);
        }
    });
    assert!(feed.counts().is_empty(), "{:?}", feed.counts());
    assert_eq!(sheets_scanned(&feed.spool.manifest().sides), 0);
}

#[test]
fn a_back_whose_write_failed_never_counts_its_sheet() {
    fault::reset();
    let mut feed = Feed::new();
    let mut failed = None;
    feed.run(|watch| {
        whole(watch, Side::A);
        whole(watch, Side::B);
        whole(watch, Side::A);
        begin(watch, Side::B);
        // The second sheet's back is renamed, then the spool fails before
        // its manifest says so: the side is not stored.
        fault::fail_at(Point::SideRenamed, 0);
        failed = Some(watch.side_ended(Side::B, END));
    });
    fault::reset();
    assert!(failed.unwrap().is_err(), "the session sees the error");
    assert_eq!(feed.counts(), [sheets(1)]);
    let sides = &feed.spool.manifest().sides;
    assert!(!sides[3].complete);
    assert_eq!(sheets_scanned(sides), 1);
}

#[test]
fn after_a_failed_side_end_the_count_rises_no_more() {
    // Sheet 2's faces are both open. Its back's end fails at the manifest
    // write, after the spool marked the back complete in memory; its front
    // then ends successfully, and that manifest write records the back as
    // complete too. The sheet must not count: a face's write failed.
    fault::reset();
    let mut feed = Feed::new();
    let mut ends = Vec::new();
    feed.run(|watch| {
        whole(watch, Side::A);
        whole(watch, Side::B);
        begin(watch, Side::A);
        begin(watch, Side::B);
        fault::fail_at(Point::ManifestStaged, 0);
        ends.push(watch.side_ended(Side::B, END).is_ok());
        ends.push(watch.side_ended(Side::A, END).is_ok());
        // And nothing later counts either.
        whole(watch, Side::A);
        whole(watch, Side::B);
    });
    fault::reset();
    assert_eq!(
        ends,
        [false, true],
        "the back's end failed, the front's not"
    );
    // What the spool now says would pair sheet 2 (and 3): the hazard.
    assert_eq!(sheets_scanned(&feed.spool.manifest().sides), 3);
    assert_eq!(feed.counts(), [sheets(1)]);
}

#[test]
fn a_side_cut_off_never_counts() {
    let mut feed = Feed::new();
    feed.run(|watch| {
        whole(watch, Side::A);
        // The back starts and its data flows, but the scan ends first.
        begin(watch, Side::B);
    });
    feed.spool.abort_open_sides();
    assert!(feed.counts().is_empty(), "{:?}", feed.counts());
    assert_eq!(sheets_scanned(&feed.spool.manifest().sides), 0);
}

#[test]
fn an_irregular_sheet_stops_the_count_without_lowering_it() {
    let mut feed = Feed::new();
    feed.run(|watch| {
        // Sheet 1: front and back.
        whole(watch, Side::A);
        whole(watch, Side::B);
        // Sheet 2: a front with no back; then whole sheets again, which
        // can no longer be told apart.
        whole(watch, Side::A);
        whole(watch, Side::A);
        whole(watch, Side::B);
        whole(watch, Side::A);
        whole(watch, Side::B);
    });
    assert_eq!(feed.counts(), [sheets(1)]);
    // A back with no front first: nothing counts at all.
    let mut feed = Feed::new();
    feed.run(|watch| {
        whole(watch, Side::B);
        whole(watch, Side::A);
        whole(watch, Side::B);
    });
    assert!(feed.counts().is_empty(), "{:?}", feed.counts());
}

#[test]
fn the_sheet_watch_answers_the_session_as_the_spool_would() {
    let mut feed = Feed::new();
    let mut answers = Vec::new();
    feed.run(|watch| {
        // A page ending on a side with no page open, and data with none.
        answers.push(watch.side_ended(Side::A, END).is_err());
        answers.push(watch.data(Side::B, b"x").is_err());
        whole(watch, Side::A);
        // A page starting on a side that is still open.
        watch.side_started(Side::B, START).unwrap();
        answers.push(watch.side_started(Side::B, START).is_err());
    });
    assert_eq!(answers, [true, true, true]);
    assert!(feed.counts().is_empty());
}

#[test]
fn recovery_counts_the_sheets_of_the_reopened_manifest() {
    let mut feed = Feed::new();
    feed.run(|watch| {
        whole(watch, Side::A);
        whole(watch, Side::B);
        whole(watch, Side::A);
        whole(watch, Side::B);
        // A third front whose back never came.
        whole(watch, Side::A);
    });
    let Feed { scratch, spool, .. } = feed;
    let dir = spool.dir().to_path_buf();
    drop(spool);
    let reopened = Spool::open(&dir, test_limits()).unwrap();
    let sink = Recording::default();
    let tracker = Tracker::start(&sink, Kind::Recovery);
    tracker.resuming(&reopened.manifest().sides);
    tracker.checking_blanks();
    tracker.recognising(5);
    assert_eq!(
        sink.shown(),
        [
            (Step::CountingSheets, sheets(2), None),
            (Step::CheckingBlanks, sheets(2), None),
            (Step::RecognisingText, pages(5), None),
        ]
    );
    assert!(sink.kinds().iter().all(|k| *k == Kind::Recovery));
    // Nothing that pairs: no count line.
    let sink = Recording::default();
    let tracker = Tracker::start(&sink, Kind::Recovery);
    tracker.resuming(&reopened.manifest().sides[4..]);
    assert_eq!(sink.shown(), [(Step::CountingSheets, Count::None, None)]);
    drop(scratch);
}

#[test]
fn a_count_is_never_zero() {
    assert_eq!(Count::sheets(0), Count::None);
    assert_eq!(Count::pages(0), Count::None);
    assert_eq!(Count::sheets(1), sheets(1));
    assert_eq!(Count::pages(3), pages(3));
    // Sheets are counted only while feeding: not once Reading began.
    let sink = Recording::default();
    let tracker = Tracker::start(&sink, Kind::Live);
    tracker.connected();
    tracker.preparing_pages();
    let scratch = Scratch::new("progress");
    let mut spool = new_spool(&scratch);
    let mut watch = SheetWatch::new(&mut spool, &tracker);
    whole(&mut watch, Side::A);
    whole(&mut watch, Side::B);
    assert_eq!(
        sink.shown(),
        [
            (Step::Feeding, Count::None, None),
            (Step::PreparingPages, Count::None, None),
        ]
    );
    // Nor before the scanner is connected.
    let sink = Recording::default();
    let tracker = Tracker::start(&sink, Kind::Live);
    tracker.side_stored(&spool.manifest().sides);
    assert!(sink.snapshots().is_empty());
}

// ---- the latest-snapshot slot ---------------------------------------------------------------------------------

fn snap(generation: u64, sequence: u64, step: Step, terminal: Option<Outcome>) -> Snapshot {
    Snapshot {
        generation,
        sequence,
        kind: Kind::Live,
        step,
        count: Count::None,
        started: Instant::now(),
        terminal: terminal.map(|outcome| Terminal {
            outcome,
            elapsed: Duration::from_secs(1),
        }),
    }
}

#[test]
fn the_slot_keeps_only_the_latest_live_snapshot_and_gives_it_once() {
    let latest = Latest::new();
    assert_eq!(latest.begin(), 1);
    latest.replace(snap(1, 1, Step::Feeding, None));
    latest.replace(snap(1, 2, Step::PreparingPages, None));
    // A stale one does not replace a later one.
    latest.replace(snap(1, 1, Step::Feeding, None));
    assert_eq!(latest.take().map(|s| s.sequence), Some(2));
    assert_eq!(latest.take(), None);
}

#[test]
fn the_last_snapshot_is_kept_apart_and_nothing_of_its_generation_follows() {
    let latest = Latest::new();
    latest.begin();
    latest.replace(snap(1, 1, Step::Feeding, None));
    latest.replace(snap(1, 2, Step::Feeding, Some(Outcome::FeederEmpty)));
    // Late live news of the ended generation is dropped.
    latest.replace(snap(1, 3, Step::PreparingPages, None));
    // The next generation's live snapshot is kept beside the last one.
    latest.begin();
    latest.replace(snap(2, 1, Step::Feeding, None));
    let first = latest.take().unwrap();
    assert_eq!(
        (first.generation, first.terminal.map(|t| t.outcome)),
        (1, Some(Outcome::FeederEmpty))
    );
    let second = latest.take().unwrap();
    assert_eq!((second.generation, second.terminal), (2, None));
    assert_eq!(latest.take(), None);
}

#[test]
fn an_obsolete_or_sealed_generation_shows_nothing_more() {
    let latest = Latest::new();
    latest.begin();
    latest.begin();
    // Generation 1 is older than the newest begun.
    latest.replace(snap(1, 1, Step::Feeding, None));
    assert_eq!(latest.take(), None);
    latest.seal(2);
    assert!(latest.is_sealed(1) && latest.is_sealed(2) && !latest.is_sealed(3));
    latest.replace(snap(2, 1, Step::Feeding, None));
    latest.replace(snap(2, 2, Step::Feeding, Some(Outcome::Saved)));
    assert_eq!(latest.take(), None);
}

#[test]
fn a_snapshot_leaves_the_slot_exactly_as_it_went_in() {
    let latest = Latest::new();
    let now = Instant::now();
    let mut cases = Vec::new();
    for step in STEPS {
        for kind in [Kind::Live, Kind::Recovery] {
            cases.push(Snapshot {
                kind,
                step,
                ..snap(0, 1, step, None)
            });
        }
    }
    let outcomes = [Outcome::Saved, Outcome::FeederEmpty, Outcome::Paused]
        .into_iter()
        .chain(ATTENTIONS.map(Outcome::Attention));
    for outcome in outcomes {
        cases.push(snap(0, 7, Step::BuildingPdf, Some(outcome)));
    }
    for count in [
        Count::None,
        sheets(1),
        Count::sheets(usize::MAX),
        pages(3),
        Count::pages(usize::MAX),
    ] {
        cases.push(Snapshot {
            count,
            ..snap(0, 2, Step::RecognisingText, None)
        });
    }
    // Started before the slot was made, and long after; a sequence and an
    // elapsed time at their extremes.
    cases.push(Snapshot {
        started: now.checked_sub(Duration::from_secs(3600)).unwrap(),
        ..snap(0, u64::MAX, Step::Feeding, None)
    });
    cases.push(Snapshot {
        started: now + Duration::from_hours(24 * 365),
        terminal: Some(Terminal {
            outcome: Outcome::Saved,
            elapsed: Duration::new(12, 345_678_901),
        }),
        ..snap(0, 3, Step::BuildingPdf, None)
    });
    for case in cases {
        let generation = latest.begin();
        let case = Snapshot { generation, ..case };
        latest.replace(case);
        assert_eq!(latest.take(), Some(case));
    }
    // Every attention is in the table at its own index.
    for (i, what) in ATTENTIONS.into_iter().enumerate() {
        assert_eq!(attention_index(what), u64::try_from(i).unwrap());
    }
}

// The slot's stale checks hold whatever it holds now.

#[test]
fn an_older_sequence_is_refused_after_a_newer_one_was_taken() {
    let latest = Latest::new();
    latest.begin();
    latest.replace(snap(1, 2, Step::PreparingPages, None));
    assert_eq!(latest.take().map(|s| s.sequence), Some(2));
    latest.replace(snap(1, 1, Step::Feeding, None));
    latest.replace(snap(1, 2, Step::Feeding, None));
    assert_eq!(latest.take(), None);
    latest.replace(snap(1, 3, Step::CheckingBlanks, None));
    assert_eq!(latest.take().map(|s| s.sequence), Some(3));
}

#[test]
fn nothing_live_follows_a_terminal_once_taken_even_before_the_seal() {
    let latest = Latest::new();
    latest.begin();
    latest.replace(snap(1, 1, Step::Feeding, None));
    latest.replace(snap(1, 2, Step::Feeding, Some(Outcome::FeederEmpty)));
    assert!(latest.take().unwrap().terminal.is_some());
    assert!(!latest.is_sealed(1));
    latest.replace(snap(1, 3, Step::PreparingPages, None));
    // Nor a second terminal.
    latest.replace(snap(1, 4, Step::PreparingPages, Some(Outcome::Saved)));
    assert_eq!(latest.take(), None);
}

#[test]
fn a_terminal_older_than_the_live_snapshot_is_refused() {
    let latest = Latest::new();
    latest.begin();
    latest.replace(snap(1, 3, Step::CheckingBlanks, None));
    latest.replace(snap(1, 2, Step::Feeding, Some(Outcome::Saved)));
    let live = latest.take().unwrap();
    assert_eq!((live.sequence, live.terminal), (3, None));
    assert_eq!(latest.take(), None);
    // A later terminal is still accepted, and drops the live one.
    latest.replace(snap(1, 4, Step::CheckingBlanks, None));
    latest.replace(snap(1, 5, Step::CheckingBlanks, Some(Outcome::Paused)));
    assert_eq!(latest.take().map(|s| s.sequence), Some(5));
    assert_eq!(latest.take(), None);
}

#[test]
fn a_generation_never_begun_shows_nothing_and_cannot_be_sealed() {
    let latest = Latest::new();
    latest.replace(snap(0, 1, Step::Feeding, None));
    latest.replace(snap(1, 1, Step::Feeding, None));
    assert_eq!(latest.take(), None);
    latest.seal(1);
    assert!(!latest.is_sealed(1));
    assert_eq!(latest.begin(), 1);
    latest.replace(snap(1, 1, Step::Feeding, None));
    assert_eq!(latest.take().map(|s| s.generation), Some(1));
}

// Nothing stale is given after a seal or a newer generation.

#[test]
fn a_seal_without_a_terminal_drops_the_live_snapshot() {
    let latest = Latest::new();
    latest.begin();
    latest.replace(snap(1, 1, Step::Feeding, None));
    latest.seal(1);
    assert_eq!(latest.take(), None);
    assert_eq!(latest.wait(Duration::from_millis(1)), None);
    // As a tracker dropped without its end does it.
    {
        let tracker = Tracker::start(&latest, Kind::Live);
        tracker.connected();
        tracker.preparing_pages();
    }
    assert!(latest.is_sealed(2));
    assert_eq!(latest.take(), None);
}

#[test]
fn a_newer_generation_drops_the_older_live_snapshot() {
    let latest = Latest::new();
    latest.begin();
    latest.replace(snap(1, 1, Step::Feeding, None));
    latest.begin();
    assert_eq!(latest.take(), None);
    assert_eq!(latest.wait(Duration::from_millis(1)), None);
    // Its terminal, kept apart, is still given.
    latest.replace(snap(2, 1, Step::Feeding, None));
    latest.replace(snap(2, 2, Step::Feeding, Some(Outcome::FeederEmpty)));
    latest.begin();
    latest.replace(snap(3, 1, Step::Feeding, None));
    let [first, second] = [latest.take().unwrap(), latest.take().unwrap()];
    assert_eq!((first.generation, first.sequence), (2, 2));
    assert_eq!((second.generation, second.sequence), (3, 1));
    assert_eq!(latest.take(), None);
}

// The producer never waits for the consumer.

#[test]
fn a_consumer_stopped_inside_a_take_holds_up_no_producer() {
    // The consumer has read the live words but not claimed them: the one
    // moment it is inside the slot. On this same thread, every producer call
    // returns (were any to wait for the consumer, this would never end), and
    // the consumer's claim of what it read then fails.
    let latest = Latest::new();
    latest.begin();
    latest.replace(snap(1, 1, Step::Feeding, None));
    let (state, _) = latest.live.peek().unwrap();
    latest.replace(snap(1, 2, Step::PreparingPages, None));
    latest.replace(snap(1, 3, Step::CheckingBlanks, None));
    assert!(latest.live.claim(state).is_err(), "it read stale words");
    assert_eq!(latest.take().map(|s| s.sequence), Some(3));
    // Stopped inside a take of the terminal: the next generation begins,
    // and the seal and the next terminal are not lost.
    latest.replace(snap(1, 4, Step::CheckingBlanks, Some(Outcome::Saved)));
    let (state, _) = latest.last.peek().unwrap();
    latest.seal(1);
    latest.begin();
    latest.replace(snap(2, 1, Step::Feeding, None));
    latest.replace(snap(2, 2, Step::Feeding, Some(Outcome::FeederEmpty)));
    latest.seal(2);
    assert!(latest.last.claim(state).is_err());
    assert!(latest.is_sealed(2));
    let last = latest.take().unwrap();
    assert_eq!((last.generation, last.sequence), (2, 2));
    assert_eq!(latest.take(), None);
    // Stopped inside a take of a live snapshot that a seal then drops.
    latest.begin();
    latest.replace(snap(3, 1, Step::Feeding, None));
    let (state, _) = latest.live.peek().unwrap();
    latest.seal(3);
    assert!(latest.live.claim(state).is_err());
    assert_eq!(latest.take(), None);
}

/// A snapshot whose fields all follow from its generation and sequence, so
/// that a torn one shows.
fn marked(generation: u64, sequence: u64, terminal: bool) -> Snapshot {
    let step = STEPS[usize::try_from(sequence).unwrap() % STEPS.len()];
    Snapshot {
        count: Count::pages(usize::try_from(generation * 1000 + sequence).unwrap()),
        ..snap(
            generation,
            sequence,
            step,
            terminal.then_some(Outcome::Saved),
        )
    }
}

#[test]
fn producers_finish_while_a_consumer_takes_without_pause() {
    const GENERATIONS: u64 = 400;
    const LIVE: u64 = 20;
    let latest = Arc::new(Latest::new());
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let consumer = {
        let (latest, done) = (Arc::clone(&latest), Arc::clone(&done));
        std::thread::spawn(move || {
            let mut got = Vec::new();
            let mut spins = 0_u64;
            loop {
                let finished = done.load(std::sync::atomic::Ordering::SeqCst);
                // Alternate taking at once and waiting briefly.
                let next = if spins.is_multiple_of(2) {
                    latest.take()
                } else {
                    latest.wait(Duration::from_millis(1))
                };
                spins += 1;
                match next {
                    Some(snapshot) => got.push(snapshot),
                    None if finished => return got,
                    None => {}
                }
            }
        })
    };
    let (sent, finished) = std::sync::mpsc::channel();
    let producer = {
        let latest = Arc::clone(&latest);
        std::thread::spawn(move || {
            for _ in 0..GENERATIONS {
                let generation = latest.begin();
                for sequence in 1..=LIVE {
                    latest.replace(marked(generation, sequence, false));
                }
                latest.replace(marked(generation, LIVE + 1, true));
                latest.seal(generation);
            }
            sent.send(()).unwrap();
        })
    };
    // A producer held up by the consumer would not finish in time.
    finished
        .recv_timeout(Duration::from_secs(60))
        .expect("the producer finished");
    producer.join().unwrap();
    done.store(true, std::sync::atomic::Ordering::SeqCst);
    let got = consumer.join().unwrap();
    assert!(!got.is_empty());
    let mut last_of = std::collections::HashMap::<u64, (u64, bool)>::new();
    let mut newest = 0;
    for snapshot in &got {
        // Generations in order: an earlier terminal never after a later
        // generation's snapshot.
        assert!(snapshot.generation >= newest, "{snapshot:?} after {newest}");
        newest = snapshot.generation;
        // Never torn.
        let whole = marked(
            snapshot.generation,
            snapshot.sequence,
            snapshot.terminal.is_some(),
        );
        assert_eq!(
            (
                snapshot.count,
                snapshot.step,
                snapshot.terminal.map(|t| t.outcome)
            ),
            (whole.count, whole.step, whole.terminal.map(|t| t.outcome)),
            "{snapshot:?}"
        );
        // Each generation's snapshots in order, nothing after its terminal.
        let seen = last_of.entry(snapshot.generation).or_insert((0, false));
        assert!(!seen.1, "after the terminal: {snapshot:?}");
        assert!(snapshot.sequence > seen.0, "out of order: {snapshot:?}");
        *seen = (snapshot.sequence, snapshot.terminal.is_some());
    }
    // The last generation's terminal is never lost.
    let last = got.last().unwrap();
    assert_eq!(
        (last.generation, last.sequence, last.terminal.is_some()),
        (GENERATIONS, LIVE + 1, true)
    );
}

// The consumer's wait.

/// Run `wait(timeout)` on a thread of its own once the slot was looked at
/// (so nothing earlier is news), and give its result and how long it took.
/// `act` runs on this thread once the waiter is about to wait.
fn timed_wait(
    latest: &Arc<Latest>,
    timeout: Duration,
    act: impl FnOnce(),
) -> (Option<Snapshot>, Duration) {
    let ready = Arc::new(std::sync::Barrier::new(2));
    let waiter = {
        let (latest, ready) = (Arc::clone(latest), Arc::clone(&ready));
        std::thread::spawn(move || {
            assert_eq!(latest.take(), None);
            ready.wait();
            let start = Instant::now();
            let got = latest.wait(timeout);
            (got, start.elapsed())
        })
    };
    ready.wait();
    // Long enough for the waiter to be asleep.
    std::thread::sleep(Duration::from_millis(100));
    act();
    waiter.join().unwrap()
}

#[test]
fn a_waiter_asleep_on_empty_slots_wakes_at_once_for_a_snapshot() {
    let latest = Arc::new(Latest::new());
    latest.begin();
    let (got, took) = timed_wait(&latest, Duration::from_secs(60), || {
        latest.replace(snap(1, 1, Step::Feeding, None));
    });
    assert_eq!(got.map(|s| s.sequence), Some(1));
    assert!(took < Duration::from_secs(5), "{took:?}");
}

#[test]
fn a_waiter_asleep_on_empty_slots_wakes_at_once_for_a_seal_alone() {
    let latest = Arc::new(Latest::new());
    latest.begin();
    let (got, took) = timed_wait(&latest, Duration::from_secs(60), || latest.seal(1));
    assert_eq!(got, None);
    assert!(latest.is_sealed(1));
    assert!(took < Duration::from_secs(5), "{took:?}");
}

#[test]
fn a_waiter_asleep_on_empty_slots_wakes_at_once_for_a_new_generation() {
    let latest = Arc::new(Latest::new());
    let (got, took) = timed_wait(&latest, Duration::from_secs(60), || {
        latest.begin();
    });
    assert_eq!(got, None);
    assert!(took < Duration::from_secs(5), "{took:?}");
}

#[test]
fn a_wait_with_nothing_new_ends_at_its_timeout() {
    let latest = Arc::new(Latest::new());
    latest.begin();
    let (got, took) = timed_wait(&latest, Duration::from_millis(300), || {});
    assert_eq!(got, None);
    assert!(took >= Duration::from_millis(300), "{took:?}");
    // A refused snapshot is no news either (a new slot: a new consumer).
    let latest = Arc::new(Latest::new());
    latest.begin();
    let (got, took) = timed_wait(&latest, Duration::from_millis(300), || {
        latest.replace(snap(7, 1, Step::Feeding, None));
    });
    assert_eq!(got, None);
    assert!(took >= Duration::from_millis(300), "{took:?}");
}

#[test]
fn a_seal_between_the_consumer_s_look_and_its_wait_still_wakes_it() {
    // The consumer looks (take, then is_sealed), and only then waits; the
    // seal comes anywhere around that. No wait may sleep through it.
    let latest = Arc::new(Latest::new());
    let start = Arc::new(std::sync::Barrier::new(2));
    let rounds = 300_u64;
    let consumer = {
        let (latest, start) = (Arc::clone(&latest), Arc::clone(&start));
        std::thread::spawn(move || {
            let mut longest = Duration::ZERO;
            for generation in 1..=rounds {
                start.wait();
                let _ = latest.take();
                while !latest.is_sealed(generation) {
                    let began = Instant::now();
                    let _ = latest.wait(Duration::from_secs(20));
                    longest = longest.max(began.elapsed());
                }
            }
            longest
        })
    };
    for round in 0..rounds {
        let generation = latest.begin();
        start.wait();
        for _ in 0..(round % 8) * 50 {
            std::hint::spin_loop();
        }
        if round % 3 == 0 {
            std::thread::yield_now();
        }
        latest.seal(generation);
    }
    let longest = consumer.join().unwrap();
    assert!(longest < Duration::from_secs(5), "a wait slept {longest:?}");
}

#[test]
fn only_the_first_thread_that_waits_may_wait() {
    let latest = Arc::new(Latest::new());
    assert_eq!(latest.wait(Duration::from_millis(1)), None);
    let other = {
        let latest = Arc::clone(&latest);
        std::thread::spawn(move || latest.wait(Duration::from_millis(1)))
    };
    assert!(other.join().is_err(), "a second consumer thread panics");
    // The first still waits as before; take works from anywhere.
    assert_eq!(latest.wait(Duration::from_millis(1)), None);
    let taker = {
        let latest = Arc::clone(&latest);
        std::thread::spawn(move || latest.take())
    };
    assert_eq!(taker.join().unwrap(), None);
}
