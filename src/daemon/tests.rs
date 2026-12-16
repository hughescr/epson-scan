//! The loop against scripted timelines (virtual clock, scripted scanner,
//! discovery and jobs): the exact sequence of events and actions for each
//! scenario of the design.

use std::path::PathBuf;

use super::jobs::ObserveJobs;
use super::jobs::{lost_end, refused_end};
use super::testkit::{
    EMPTY, FAIL, FINGERPRINT, LOADED, Reading, Run, Scenario, appeared, connection_lost,
    endpoint_at, even_settle, jammed, jammed_after_two_sides, s, scanned_ok,
};
use super::{JobEnd, Shutdown, Timing};
use crate::discover::DiscoveryEvent;
use crate::notify::{Attention, Notice, NotifyMode, failure_text, notification};
use crate::scan::outcome::{Document, JobResult, Link, NoDocument, ScannerStatus};
use crate::trigger::Action::{CancelSettleTimer, Notify, StartJob, StartSettleTimer};
use crate::trigger::Event::{
    FeederEmpty, FeederLoaded, JobFailed, JobFinished, ScannerAppeared, ScannerDisappeared,
    SettleExpired,
};
use crate::trigger::Feeder::{Empty, Loaded};
use crate::trigger::NotifyReason;
use crate::trigger::ScannerAfterJob::{Gone, Present};
use crate::trigger::State::{Absent, Blocked, Scanning, Settling, Waiting};

fn no_job_started(run: &Run) {
    assert!(
        run.started.is_empty(),
        "a job started at {:?}",
        run.start_times()
    );
}

// ---- model-written names --------------------------------------------------------------------------

#[test]
fn a_model_written_name_reaches_no_daemon_log_line() {
    use std::sync::Arc;

    use super::Log;
    use super::cli::WriterLog;
    use crate::notify::{HIDDEN_NAME, LogNotifier, Notifier};
    use crate::scan::outcome::Document;

    let mut result = scanned_ok();
    result.document = Document::Published {
        path: PathBuf::from("/Users/Shared/Desktop/2026-12-06 ZEBRAFISHTITLE Bill.pdf"),
        pages: 3,
        incomplete: false,
        model_named: true,
    };
    let run = Scenario::until(40)
        .discover(0, appeared())
        .status(0, LOADED)
        .status(12, EMPTY)
        .job(10, result)
        .run();
    assert_eq!(
        run.lines_with("published /Users/Shared/Desktop/<named by model>"),
        1
    );
    // Every line of the loop and every notice, through the daemon's real log
    // writer and its log notifier.
    let log = Arc::new(WriterLog::new(Vec::<u8>::new()));
    let dyn_log: Arc<dyn Log> = log.clone();
    let mut notifier = LogNotifier::new(Arc::clone(&dyn_log));
    for line in &run.lines {
        dyn_log.line(line);
    }
    for notice in &run.notices {
        notifier.notify(notice);
    }
    drop(notifier);
    drop(dyn_log);
    let text = String::from_utf8(Arc::try_unwrap(log).ok().unwrap().into_inner()).unwrap();
    assert!(!text.contains("ZEBRAFISH"), "{text}");
    assert!(
        text.contains(&format!("notice: Scan saved: {HIDDEN_NAME} saved")),
        "{text}"
    );
    // The notice itself carries the name, for the opt-in notification.
    assert!(
        matches!(
            &run.notices[..],
            [Notice::Published { name, model_named: true, .. }] if name.contains("ZEBRAFISH")
        ),
        "{:?}",
        run.notices
    );
}

// ---- the scenarios of the design ----------------------------------------------------------------------

#[test]
fn power_on_with_paper_waits_the_appearance_delay_then_runs_one_job() {
    let run = Scenario::until(40)
        .discover(0, appeared())
        .status(0, LOADED)
        .status(12, EMPTY)
        .job(10, scanned_ok())
        .run();
    assert_eq!(
        run.sequence(),
        [
            (ScannerAppeared(Loaded), Settling, Some(StartSettleTimer)),
            (SettleExpired, Scanning, Some(StartJob)),
            // The feeder runs empty while the job still runs: the machine
            // notes it and changes nothing.
            (FeederEmpty, Scanning, None),
            (JobFinished(Present(Empty)), Waiting, None),
        ]
    );
    assert_eq!(run.time_of(ScannerAppeared(Loaded)), s(0));
    assert_eq!(
        run.time_of(SettleExpired),
        s(5),
        "the appearance delay is 5 s in these scenarios"
    );
    assert_eq!(run.start_times(), [s(5)]);
    assert_eq!(run.time_of(JobFinished(Present(Empty))), s(15));
    // Exactly one job, aimed at the scanner's ESC/I-2 port.
    assert_eq!(run.started[0].1.addr, "192.0.2.10:1865".parse().unwrap());
    assert_eq!(run.outcome.state, Waiting);
    assert_eq!(run.outcome.shutdown, Shutdown::NoJob);
    // The finished document is announced.
    assert_eq!(
        run.notices,
        [Notice::Published {
            name: "2026-12-06 Scan.pdf".to_owned(),
            pages: 3,
            incomplete: false,
            model_named: false,
        }]
    );
}

// ---- the two settle delays -------------------------------------------------------------------------------------

#[test]
fn a_scanner_that_appears_with_paper_starts_its_job_at_once_by_default() {
    // The daemon's first answer is an appearance too: a daemon that starts
    // while the scanner is online and loaded falls under this case.
    let run = Scenario::until(30)
        .timing(Timing::default())
        .discover(0, appeared())
        .status(0, LOADED)
        .status(3, EMPTY)
        .job(10, scanned_ok())
        .run();
    assert_eq!(
        run.sequence(),
        [
            (ScannerAppeared(Loaded), Settling, Some(StartSettleTimer)),
            (SettleExpired, Scanning, Some(StartJob)),
            (FeederEmpty, Scanning, None),
            (JobFinished(Present(Empty)), Waiting, None),
        ]
    );
    assert_eq!(run.time_of(ScannerAppeared(Loaded)), s(0));
    assert_eq!(run.time_of(SettleExpired), s(0), "no wait on appearance");
    assert_eq!(run.start_times(), [s(0)]);
}

#[test]
fn the_appearance_delay_is_configurable_and_the_load_delay_does_not_apply_to_it() {
    let timing = Timing {
        appear_settle: s(3),
        settle: s(9),
        ..Timing::default()
    };
    let run = Scenario::until(30)
        .timing(timing)
        .discover(0, appeared())
        .status(0, LOADED)
        .status(12, EMPTY)
        .job(4, scanned_ok())
        .run();
    assert_eq!(run.time_of(SettleExpired), s(3));
    assert_eq!(run.start_times(), [s(3)]);
}

#[test]
fn paper_put_into_a_scanner_already_online_waits_the_load_delay_two_seconds_by_default() {
    let run = Scenario::until(60)
        .timing(Timing::default())
        .discover(0, appeared())
        .status(0, EMPTY)
        .status(20, LOADED)
        .status(28, EMPTY)
        .job(8, scanned_ok())
        .run();
    assert_eq!(
        run.sequence(),
        [
            (ScannerAppeared(Empty), Waiting, None),
            (FeederLoaded, Settling, Some(StartSettleTimer)),
            (SettleExpired, Scanning, Some(StartJob)),
            (FeederEmpty, Scanning, None),
            (JobFinished(Present(Empty)), Waiting, None),
        ]
    );
    assert_eq!(run.time_of(FeederLoaded), s(20));
    assert_eq!(run.time_of(SettleExpired), s(22), "the load delay is 2 s");
    assert_eq!(run.start_times(), [s(22)]);
}

#[test]
fn the_load_delay_is_configurable_and_the_appearance_delay_does_not_apply_to_it() {
    let timing = Timing {
        appear_settle: s(9),
        settle: s(3),
        ..Timing::default()
    };
    let run = Scenario::until(60)
        .timing(timing)
        .discover(0, appeared())
        .status(0, EMPTY)
        .status(20, LOADED)
        .status(28, EMPTY)
        .job(8, scanned_ok())
        .run();
    assert_eq!(run.time_of(FeederLoaded), s(20));
    assert_eq!(run.time_of(SettleExpired), s(23));
}

#[test]
fn paper_taken_out_within_the_load_delay_starts_no_job() {
    let run = Scenario::until(40)
        .timing(Timing {
            poll: s(1),
            ..Timing::default()
        })
        .discover(0, appeared())
        .status(0, EMPTY)
        .status(20, LOADED)
        .status(21, EMPTY)
        .run();
    assert_eq!(
        run.sequence(),
        [
            (ScannerAppeared(Empty), Waiting, None),
            (FeederLoaded, Settling, Some(StartSettleTimer)),
            (FeederEmpty, Waiting, Some(CancelSettleTimer)),
        ]
    );
    assert_eq!(run.time_of(FeederLoaded), s(20));
    assert_eq!(run.time_of(FeederEmpty), s(21));
    no_job_started(&run);
    assert_eq!(run.outcome.state, Waiting);
}

#[test]
fn an_unknown_first_reading_is_not_an_appearance_with_paper() {
    // The first answer has no usable feeder reading: it counts as empty, so
    // nothing starts at once; paper read afterwards is paper put in, and
    // waits the load delay.
    let run = Scenario::until(40)
        .timing(Timing::default())
        .discover(0, appeared())
        .status(0, Reading::Adf("ScannerAdfJam"))
        .status(10, LOADED)
        .status(16, EMPTY)
        .job(4, scanned_ok())
        .run();
    assert_eq!(run.events()[..2], [ScannerAppeared(Empty), FeederLoaded]);
    assert_eq!(
        run.start_times(),
        [run.time_of(FeederLoaded) + s(2)],
        "the load delay after the paper was seen"
    );
}

#[test]
fn a_job_that_left_paper_waits_the_load_delay_before_the_next_scan() {
    // The job says the feeder still holds paper (a second stack put in
    // while it ran): the next scan is a paper-put-in case, not an
    // appearance.
    let mut again = scanned_ok();
    again.scanner.feeder = Some(Loaded);
    let run = Scenario::until(60)
        .timing(Timing::default())
        .discover(0, appeared())
        .status(0, LOADED)
        .status(14, EMPTY)
        .job(10, again)
        .job(4, scanned_ok())
        .run();
    let after_job = run
        .sequence()
        .into_iter()
        .skip_while(|(e, ..)| *e != JobFinished(Present(Loaded)))
        .nth(1);
    assert_eq!(after_job, Some((SettleExpired, Scanning, Some(StartJob))));
    assert_eq!(run.start_times(), [s(0), s(10) + s(2)]);
}

#[test]
fn a_jam_still_blocks_a_rescan_of_the_paper_with_no_appearance_delay() {
    let run = Scenario::until(70)
        .timing(Timing::default())
        .discover(0, appeared())
        .status(0, LOADED)
        .status(40, EMPTY)
        .job(6, jammed())
        .run();
    let seq = run.sequence();
    assert_eq!(seq[1], (SettleExpired, Scanning, Some(StartJob)));
    assert_eq!(
        seq[2],
        (
            JobFailed(Present(Loaded)),
            Blocked,
            Some(Notify(NotifyReason::JobFailedPaperRemains))
        )
    );
    assert_eq!(seq[3], (FeederEmpty, Waiting, None));
    assert!(run.time_of(FeederEmpty) >= s(40));
    assert_eq!(
        run.start_times(),
        [s(0)],
        "the jammed paper is not scanned again"
    );
}

#[test]
fn a_scanner_that_reappears_while_a_job_runs_starts_no_second_job_with_no_appearance_delay() {
    let run = Scenario::until(100)
        .timing(Timing::default())
        .discover(0, appeared())
        .status(0, LOADED)
        .status(10, FAIL)
        .status(40, LOADED)
        .job(60, connection_lost())
        .run();
    assert!(
        run.sequence()
            .contains(&(ScannerAppeared(Loaded), Scanning, None)),
        "{:?}",
        run.sequence()
    );
    assert_eq!(run.start_times(), [s(0)], "one job only");
    assert_eq!(run.action_count(StartJob), 1);
}

#[test]
fn a_stop_during_the_poll_that_sees_the_appearance_starts_no_job() {
    let run = Scenario::until(20)
        .timing(Timing::default())
        .discover(0, appeared())
        .status(0, LOADED)
        .stop_during_poll_at(s(0))
        .run();
    no_job_started(&run);
    assert_eq!(
        run.lines_with("the service is stopping"),
        1,
        "{:?}",
        run.lines
    );
}

#[test]
fn power_on_empty_then_paper_added_later() {
    let run = Scenario::until(60)
        .discover(0, appeared())
        .status(0, EMPTY)
        .status(20, LOADED)
        .status(28, EMPTY)
        .job(8, scanned_ok())
        .run();
    assert_eq!(
        run.sequence(),
        [
            (ScannerAppeared(Empty), Waiting, None),
            (FeederLoaded, Settling, Some(StartSettleTimer)),
            (SettleExpired, Scanning, Some(StartJob)),
            (FeederEmpty, Scanning, None),
            (JobFinished(Present(Empty)), Waiting, None),
        ]
    );
    assert_eq!(run.time_of(FeederLoaded), s(20));
    assert_eq!(run.time_of(SettleExpired), s(25));
    assert_eq!(run.start_times(), [s(25)]);
}

#[test]
fn paper_removed_during_the_settle_delay_cancels_it_and_no_job_runs() {
    let run = Scenario::until(30)
        .discover(0, appeared())
        .status(0, LOADED)
        .status(3, EMPTY)
        .run();
    assert_eq!(
        run.sequence(),
        [
            (ScannerAppeared(Loaded), Settling, Some(StartSettleTimer)),
            (FeederEmpty, Waiting, Some(CancelSettleTimer)),
        ]
    );
    no_job_started(&run);
    assert_eq!(run.outcome.state, Waiting);
}

#[test]
fn a_second_document_after_the_first_runs_a_second_job_and_never_two_at_once() {
    let run = Scenario::until(70)
        .discover(0, appeared())
        .status(0, EMPTY)
        .status(4, LOADED)
        .status(10, EMPTY)
        .status(30, LOADED)
        .status(36, EMPTY)
        .job(6, scanned_ok())
        .job(6, scanned_ok())
        .run();
    assert_eq!(
        run.sequence(),
        [
            (ScannerAppeared(Empty), Waiting, None),
            (FeederLoaded, Settling, Some(StartSettleTimer)),
            (SettleExpired, Scanning, Some(StartJob)),
            (FeederEmpty, Scanning, None),
            (JobFinished(Present(Empty)), Waiting, None),
            (FeederLoaded, Settling, Some(StartSettleTimer)),
            (SettleExpired, Scanning, Some(StartJob)),
            (FeederEmpty, Scanning, None),
            (JobFinished(Present(Empty)), Waiting, None),
        ]
    );
    // Polls fall on odd seconds after the first job's settle: the second
    // document is seen at 31 and scanned 5 s later.
    assert_eq!(run.start_times(), [s(9), s(36)]);
    assert_eq!(run.notices.len(), 2);
}

#[test]
fn paper_added_while_the_job_ran_starts_another_settle_when_it_ends() {
    // The job says the feeder is empty (its own word), but more paper was
    // put in meanwhile: the first poll after the job reads it as newly
    // loaded.
    let run = Scenario::until(60)
        .discover(0, appeared())
        .status(0, LOADED)
        .status(8, EMPTY)
        .status(10, LOADED)
        .status(20, EMPTY)
        .job(6, scanned_ok())
        .job(6, scanned_ok())
        .run();
    assert_eq!(run.start_times(), [s(5), s(16)]);
    assert_eq!(run.time_of(JobFinished(Present(Empty))), s(11));
    let after_job = run
        .sequence()
        .into_iter()
        .skip_while(|(e, ..)| *e != JobFinished(Present(Empty)))
        .nth(1)
        .unwrap();
    assert_eq!(after_job, (FeederLoaded, Settling, Some(StartSettleTimer)));
}

#[test]
fn the_scanner_disappearing_mid_job_starts_no_second_job_until_the_outcome_arrives() {
    let run = Scenario::until(100)
        .discover(0, appeared())
        .status(0, LOADED)
        .status(10, FAIL)
        .status(40, LOADED)
        .job(60, connection_lost())
        .run();
    assert_eq!(
        run.sequence(),
        [
            (ScannerAppeared(Loaded), Settling, Some(StartSettleTimer)),
            (SettleExpired, Scanning, Some(StartJob)),
            // Three failed polls: the machine hears it and keeps Scanning.
            (ScannerDisappeared, Scanning, None),
            // The scanner answers again: still the same job.
            (ScannerAppeared(Loaded), Scanning, None),
            // The job's own outcome, with a fresh poll for what it could not
            // see: paper is still there.
            (
                JobFailed(Present(Loaded)),
                Blocked,
                Some(Notify(NotifyReason::JobFailedPaperRemains))
            ),
        ]
    );
    assert_eq!(run.start_times(), [s(5)], "one job only");
    // Polls fall on odd seconds: failures at 11, 13 and 17.
    assert_eq!(run.time_of(ScannerDisappeared), s(17));
    assert_eq!(run.time_of(JobFailed(Present(Loaded))), s(65));
    assert_eq!(run.outcome.state, Blocked);
}

#[test]
fn a_scanner_still_gone_when_the_job_ends_is_gone_after_three_failed_polls() {
    let run = Scenario::until(120)
        .discover(0, appeared())
        .status(0, LOADED)
        .status(10, FAIL)
        .job(60, connection_lost())
        .run();
    let last = run.steps.last().unwrap();
    assert_eq!(last.event, JobFailed(Gone));
    assert_eq!(last.to, Absent);
    assert_eq!(
        last.action,
        Some(Notify(NotifyReason::JobFailedScannerGone))
    );
    assert!(last.at >= s(65) && last.at <= s(72), "{:?}", last.at);
    assert_eq!(run.start_times(), [s(5)]);
    // The scanner is gone: no feeder to empty.
    assert_eq!(
        run.notices,
        [
            Notice::Trigger(NotifyReason::JobFailedScannerGone),
            Notice::Attention {
                what: Attention::NoPagesScanned,
                blocked: false,
                covered: true,
            },
        ]
    );
}

#[test]
fn a_job_that_failed_with_paper_remaining_blocks_until_the_feeder_is_emptied() {
    let run = Scenario::until(90)
        .discover(0, appeared())
        .status(0, LOADED)
        .status(30, EMPTY)
        .status(40, LOADED)
        .status(50, EMPTY)
        .job(6, jammed())
        .job(6, scanned_ok())
        .run();
    assert_eq!(
        run.sequence(),
        [
            (ScannerAppeared(Loaded), Settling, Some(StartSettleTimer)),
            (SettleExpired, Scanning, Some(StartJob)),
            (
                JobFailed(Present(Loaded)),
                Blocked,
                Some(Notify(NotifyReason::JobFailedPaperRemains))
            ),
            (FeederEmpty, Waiting, None),
            (FeederLoaded, Settling, Some(StartSettleTimer)),
            (SettleExpired, Scanning, Some(StartJob)),
            (FeederEmpty, Scanning, None),
            (JobFinished(Present(Empty)), Waiting, None),
        ]
    );
    // Nothing started between the jam and the paper being taken out. The
    // paper comes back at 40 and is seen at 41 (polls fall on odd seconds).
    assert_eq!(run.start_times(), [s(5), s(46)]);
    assert_eq!(
        run.notices[0],
        Notice::Trigger(NotifyReason::JobFailedPaperRemains)
    );
}

#[test]
fn a_jam_the_status_reports_gives_no_feeder_reading_and_still_blocks() {
    // After a jam the scanner reports `ScannerAdfJam`: a known state, but no
    // feeder reading.
    let run = Scenario::until(70)
        .discover(0, appeared())
        .status(0, LOADED)
        .status(10, Reading::Adf("ScannerAdfJam"))
        .status(40, EMPTY)
        .job(6, jammed())
        .run();
    let seq = run.sequence();
    assert_eq!(
        seq[2],
        (
            JobFailed(Present(Loaded)),
            Blocked,
            Some(Notify(NotifyReason::JobFailedPaperRemains))
        ),
        "{seq:?}"
    );
    assert_eq!(seq[3], (FeederEmpty, Waiting, None));
    assert_eq!(run.time_of(FeederEmpty), s(41));
    assert_eq!(run.start_times(), [s(5)]);
    assert_eq!(
        run.lines_with("the scanner reports a paper jam in the feeder"),
        1,
        "the jam is told once, not once per poll"
    );
    assert_eq!(run.lines_with("does not know"), 0);
}

#[test]
fn an_incomplete_document_from_a_failed_job_is_announced_as_such() {
    let run = Scenario::until(40)
        .discover(0, appeared())
        .status(0, LOADED)
        .job(6, jammed_after_two_sides())
        .run();
    assert_eq!(
        run.notices,
        [
            Notice::Published {
                name: "2026-12-06 Scan (incomplete).pdf".to_owned(),
                pages: 1,
                incomplete: true,
                model_named: false,
            },
            Notice::Trigger(NotifyReason::JobFailedPaperRemains),
            // Once the feeder is known to hold paper: one failure-only
            // notice, with the instruction.
            Notice::Attention {
                what: Attention::IncompletePdf,
                blocked: true,
                covered: true,
            },
        ]
    );
}

#[test]
fn flapping_status_never_starts_a_job_until_the_paper_stays() {
    let run = Scenario::until(40)
        .discover(0, appeared())
        .status(0, LOADED)
        .status(2, EMPTY)
        .status(4, LOADED)
        .status(6, EMPTY)
        .status(8, LOADED)
        .status(10, EMPTY)
        .status(12, LOADED)
        .status(18, EMPTY)
        .job(5, scanned_ok())
        .run();
    assert_eq!(
        &run.sequence()[..8],
        [
            (ScannerAppeared(Loaded), Settling, Some(StartSettleTimer)),
            (FeederEmpty, Waiting, Some(CancelSettleTimer)),
            (FeederLoaded, Settling, Some(StartSettleTimer)),
            (FeederEmpty, Waiting, Some(CancelSettleTimer)),
            (FeederLoaded, Settling, Some(StartSettleTimer)),
            (FeederEmpty, Waiting, Some(CancelSettleTimer)),
            (FeederLoaded, Settling, Some(StartSettleTimer)),
            (SettleExpired, Scanning, Some(StartJob)),
        ]
    );
    assert_eq!(
        run.start_times(),
        [s(17)],
        "5 s after the paper finally stayed"
    );
    assert_eq!(run.action_count(StartJob), 1);
}

#[test]
fn isolated_failed_polls_do_not_make_the_scanner_disappear() {
    let run = Scenario::until(30)
        .discover(0, appeared())
        .status(0, EMPTY)
        .status(4, FAIL)
        .status(7, EMPTY)
        .run();
    assert_eq!(run.sequence(), [(ScannerAppeared(Empty), Waiting, None)]);
    assert!(run.polls.iter().filter(|(_, ok)| !ok).count() >= 2);
}

#[test]
fn three_failed_polls_in_a_row_mean_the_scanner_is_gone_and_polls_back_off_to_30_s() {
    let run = Scenario::until(123)
        .discover(0, appeared())
        .status(0, EMPTY)
        .status(1, FAIL)
        .status(100, LOADED)
        .run();
    let times: Vec<u64> = run.polls.iter().map(|(at, _)| at.as_secs()).collect();
    assert_eq!(
        times,
        [0, 2, 4, 8, 16, 32, 62, 92, 122],
        "2, 4, 8, ... capped at 30 s"
    );
    assert_eq!(
        run.events()[..2],
        [ScannerAppeared(Empty), ScannerDisappeared]
    );
    assert_eq!(run.time_of(ScannerDisappeared), s(8), "the third failure");
    // It answers again: the scanner appears again, with paper.
    assert_eq!(run.events()[2], ScannerAppeared(Loaded));
    assert_eq!(run.time_of(ScannerAppeared(Loaded)), s(122));
    assert_eq!(run.outcome.state, Settling);
}

#[test]
fn a_scanner_announced_but_not_answering_never_appears_nor_disappears() {
    // The polls back off (at 0, 2, 6, 14, 30), so the first answer comes at
    // 30; the settle delay would end at 35, after the scenario.
    let run = Scenario::until(33)
        .discover(0, appeared())
        .status(0, FAIL)
        .status(25, LOADED)
        .run();
    assert_eq!(run.events()[0], ScannerAppeared(Loaded));
    assert!(run.time_of(ScannerAppeared(Loaded)) >= s(25));
    assert!(!run.events().contains(&ScannerDisappeared));
}

#[test]
fn an_announcement_withdrawn_makes_the_scanner_disappear_and_stops_the_polling() {
    let run = Scenario::until(40)
        .discover(0, appeared())
        .status(0, LOADED)
        .discover(3, DiscoveryEvent::Disappeared)
        .discover(20, appeared())
        .status(20, EMPTY)
        .run();
    assert_eq!(
        run.sequence(),
        [
            (ScannerAppeared(Loaded), Settling, Some(StartSettleTimer)),
            (ScannerDisappeared, Absent, Some(CancelSettleTimer)),
            (ScannerAppeared(Empty), Waiting, None),
        ]
    );
    assert_eq!(run.time_of(ScannerDisappeared), s(3));
    let during: Vec<_> = run
        .polls
        .iter()
        .filter(|(at, _)| *at > s(3) && *at < s(20))
        .collect();
    assert!(during.is_empty(), "polled while not announced: {during:?}");
    no_job_started(&run);
}

#[test]
fn a_repeated_announcement_reads_the_feeder_again_at_once_without_a_second_appearance() {
    let run = Scenario::until(20)
        .discover(0, appeared())
        .discover(1, appeared())
        .status(0, EMPTY)
        .status(1, LOADED)
        .status(8, EMPTY)
        .job(4, scanned_ok())
        .run();
    // The re-announcement at 1 polled at once and saw the paper.
    assert_eq!(run.events()[..2], [ScannerAppeared(Empty), FeederLoaded]);
    assert_eq!(run.time_of(FeederLoaded), s(1));
    assert!(run.polls.iter().any(|(at, _)| *at == s(1)));
}

// ---- unknown values ---------------------------------------------------------------------------------------

#[test]
fn an_unknown_adf_state_is_logged_once_and_never_starts_or_cancels_anything() {
    let run = Scenario::until(50)
        .discover(0, appeared())
        .status(0, Reading::Adf("ScannerAdfFuture"))
        .status(10, LOADED)
        .status(12, Reading::Adf("ScannerAdfOther"))
        .status(20, LOADED)
        .status(23, EMPTY)
        .job(4, scanned_ok())
        .run();
    // At first no known reading: treated as empty, so nothing starts.
    assert_eq!(
        run.sequence()[..3],
        [
            (ScannerAppeared(Empty), Waiting, None),
            (FeederLoaded, Settling, Some(StartSettleTimer)),
            // The settle delay ended at 15 on an unknown reading: no scan.
            // The first reading that says Loaded after that starts it.
            (SettleExpired, Scanning, Some(StartJob)),
        ]
    );
    assert_eq!(run.time_of(FeederLoaded), s(10));
    // Polls fall on odd seconds from 15 on: the first one that reads Loaded
    // after the unknown readings is at 21.
    assert_eq!(run.time_of(SettleExpired), s(21));
    assert_eq!(run.start_times(), [s(21)]);
    assert_eq!(run.lines_with("does not know: ScannerAdfFuture"), 1);
    assert_eq!(run.lines_with("does not know: ScannerAdfOther"), 1);
}

#[test]
fn processing_and_the_faults_are_known_states_with_no_feeder_reading() {
    let run = Scenario::until(70)
        .discover(0, appeared())
        .status(0, Reading::Adf("ScannerAdfJam"))
        .status(10, LOADED)
        .status(12, Reading::Adf("ScannerAdfHatchOpen"))
        .status(14, Reading::Adf("ScannerAdfJam"))
        .status(16, LOADED)
        .status(18, EMPTY)
        .status(30, Reading::Adf("ScannerAdfProcessing"))
        .status(40, Reading::Adf("ScannerAdfMultipickDetected"))
        .status(50, EMPTY)
        .job(4, scanned_ok())
        .run();
    // The same course as with unknown values: nothing starts on them, and
    // the first poll that reads Loaded afterwards ends the settle wait.
    assert_eq!(
        run.sequence()[..3],
        [
            (ScannerAppeared(Empty), Waiting, None),
            (FeederLoaded, Settling, Some(StartSettleTimer)),
            (SettleExpired, Scanning, Some(StartJob)),
        ]
    );
    assert_eq!(run.start_times().len(), 1);
    // Told in plain words, once per occurrence: the jam at 0 to 9, the cover
    // open at 12, the jam again at 14; processing is not told at all.
    assert_eq!(
        run.lines_with("the scanner reports a paper jam in the feeder"),
        2
    );
    assert_eq!(
        run.lines_with("the scanner reports that the feeder cover is open"),
        1
    );
    assert_eq!(
        run.lines_with("the scanner reports that the feeder picked up more than one sheet"),
        1
    );
    assert_eq!(run.lines_with("Processing"), 0);
    assert_eq!(run.lines_with("does not know"), 0);
    // After the job, the stretches of processing and multipick change no
    // state: the machine hears nothing until the feeder reads empty.
    assert_eq!(run.outcome.state, Waiting);
}

#[test]
fn a_fault_is_told_once_through_a_failed_poll_and_again_after_the_scanner_returns() {
    let run = Scenario::until(60)
        .discover(0, appeared())
        .status(0, Reading::Adf("ScannerAdfJam"))
        .status(8, FAIL)
        .status(9, Reading::Adf("ScannerAdfJam"))
        .status(20, FAIL)
        .status(40, Reading::Adf("ScannerAdfJam"))
        .run();
    assert!(
        run.events().contains(&ScannerDisappeared),
        "{:?}",
        run.lines
    );
    assert_eq!(
        run.lines_with("the scanner reports a paper jam in the feeder"),
        2,
        "once before the scanner went, once after it came back: {:?}",
        run.lines
    );
}

#[test]
fn a_reply_without_an_adf_state_is_no_reading_and_is_logged_once() {
    let run = Scenario::until(30)
        .discover(0, appeared())
        .status(0, Reading::Adf(""))
        .run();
    assert_eq!(run.sequence(), [(ScannerAppeared(Empty), Waiting, None)]);
    assert_eq!(run.lines_with("no AdfState"), 1);
}

// ---- jobs that cannot start ----------------------------------------------------------------------------------

#[test]
fn a_job_that_cannot_be_started_fails_instead_of_leaving_the_machine_scanning() {
    let run = Scenario::until(30)
        .discover(0, appeared())
        .status(0, LOADED)
        .spawn_fails()
        .run();
    assert_eq!(
        run.sequence(),
        [
            (ScannerAppeared(Loaded), Settling, Some(StartSettleTimer)),
            (SettleExpired, Scanning, Some(StartJob)),
            (
                JobFailed(Present(Loaded)),
                Blocked,
                Some(Notify(NotifyReason::JobFailedPaperRemains))
            ),
        ]
    );
}

#[test]
fn observe_only_runs_the_machine_but_never_a_job() {
    let mut jobs = ObserveJobs::default();
    let run = Scenario::until(30)
        .discover(0, appeared())
        .status(0, LOADED)
        .observe_only()
        .run_with(&mut jobs);
    assert_eq!(jobs.asked(), 1);
    assert_eq!(
        run.sequence(),
        [
            (ScannerAppeared(Loaded), Settling, Some(StartSettleTimer)),
            (SettleExpired, Scanning, Some(StartJob)),
            (JobFinished(Present(Empty)), Waiting, None),
        ]
    );
    // Paper that stays does not ask again.
    assert_eq!(run.action_count(StartJob), 1);
    assert!(run.notices.is_empty());
    assert!(run.started.is_empty());
}

// ---- stopping ------------------------------------------------------------------------------------------------

#[test]
fn a_stop_with_no_job_ends_the_loop_within_one_tick() {
    let run = Scenario::until(10)
        .discover(0, appeared())
        .status(0, EMPTY)
        .run();
    assert_eq!(run.outcome.shutdown, Shutdown::NoJob);
    assert!(run.end_time <= s(10) + super::TICK, "{:?}", run.end_time);
}

#[test]
fn a_stop_with_a_running_job_waits_for_it_up_to_the_bound() {
    let timing = Timing {
        shutdown_wait: s(20),
        ..even_settle()
    };
    // The job started at 5 and takes 30: at the stop (10) 25 s remain, more
    // than the 20 s wait.
    let run = Scenario::until(10)
        .timing(timing)
        .discover(0, appeared())
        .status(0, LOADED)
        .job(30, scanned_ok())
        .run();
    assert_eq!(run.outcome.shutdown, Shutdown::WaitExpired);
    assert!(
        run.end_time >= s(30) && run.end_time <= s(31),
        "{:?}",
        run.end_time
    );
    assert!(run.notices.is_empty());
}

#[test]
fn a_job_that_ends_within_the_wait_is_finished_and_its_document_announced() {
    let timing = Timing {
        shutdown_wait: s(20),
        ..even_settle()
    };
    let run = Scenario::until(10)
        .timing(timing)
        .discover(0, appeared())
        .status(0, LOADED)
        .job(12, scanned_ok())
        .run();
    assert_eq!(run.outcome.shutdown, Shutdown::JobFinished);
    assert_eq!(run.notices.len(), 1);
    // The stop did not feed the machine any more events.
    assert_eq!(run.outcome.state, Scanning);
}

#[test]
fn a_job_stopped_after_its_scan_leaves_the_spool_for_recovery() {
    let timing = Timing {
        shutdown_wait: s(20),
        ..even_settle()
    };
    let spool = PathBuf::from("/spool/20261206-143012");
    let run = Scenario::until(10)
        .timing(timing)
        .discover(0, appeared())
        .status(0, LOADED)
        .job_end(
            8,
            JobEnd::Interrupted {
                spool: spool.clone(),
                failed: false,
            },
        )
        .run();
    assert_eq!(run.outcome.shutdown, Shutdown::JobInterrupted(spool));
    assert!(run.lines_with("recovery") >= 1, "{:?}", run.lines);
}

#[test]
fn a_job_that_ended_by_itself_while_running_is_collected_before_a_stop() {
    // The job ends at 9 and is handled in the loop; the stop at 10 finds none.
    let run = Scenario::until(14)
        .discover(0, appeared())
        .status(0, LOADED)
        .status(9, EMPTY)
        .job(4, scanned_ok())
        .run();
    assert_eq!(run.outcome.shutdown, Shutdown::NoJob);
    assert_eq!(run.outcome.state, Waiting);
}

// ---- the restart after a Vision read was abandoned ------------------------------------------------------------

#[test]
fn a_restart_waits_for_the_job_and_its_report_then_ends_the_loop() {
    let run = Scenario::until(60)
        .restart_after_a_job()
        .discover(0, appeared())
        .status(0, LOADED)
        .status(8, EMPTY)
        .job(10, jammed_after_two_sides())
        .run();
    assert_eq!(run.outcome.shutdown, Shutdown::Restart);
    assert_eq!(run.outcome.state, Waiting);
    // The job ran to its end and was reported before the loop ended.
    assert_eq!(run.start_times(), [s(5)]);
    assert!(!run.notices.is_empty(), "the failure was notified");
    assert!(run.end_time < s(20), "ended at {:?}", run.end_time);
    assert_eq!(run.lines_with("stopping the loop to restart"), 1);
}

#[test]
fn a_restart_waits_while_a_failed_job_left_paper_in_the_feeder() {
    let run = Scenario::until(90)
        .restart_after_a_job()
        .discover(0, appeared())
        .status(0, LOADED)
        .status(30, EMPTY)
        .job(6, jammed())
        .run();
    assert_eq!(run.outcome.shutdown, Shutdown::Restart);
    // Blocked from the jam (11) until the feeder was emptied (seen at 31).
    assert!(
        run.end_time >= s(30) && run.end_time < s(35),
        "ended at {:?}",
        run.end_time
    );
    assert_eq!(run.outcome.state, Waiting);
    assert_eq!(run.start_times(), [s(5)], "no second job");
    assert_eq!(
        run.lines_with("restarts once the feeder has been emptied"),
        1
    );
}

#[test]
fn without_a_restart_check_the_loop_never_restarts() {
    let run = Scenario::until(30)
        .discover(0, appeared())
        .status(0, LOADED)
        .status(8, EMPTY)
        .job(4, scanned_ok())
        .run();
    assert_eq!(run.outcome.shutdown, Shutdown::NoJob);
    assert_eq!(run.lines_with("restart"), 0);
}

// ---- privacy ----------------------------------------------------------------------------------------------------

#[test]
fn log_lines_carry_states_events_times_and_tokens_only() {
    let run = Scenario::until(30)
        .discover(0, appeared())
        .status(0, Reading::Adf("ScannerAdfJam"))
        .status(10, LOADED)
        .status(16, EMPTY)
        .job(4, scanned_ok())
        .run();
    assert!(!run.lines.is_empty());
    for line in &run.lines {
        assert!(line.chars().all(|c| !c.is_control()), "{line:?}");
        assert!(line.len() < 300, "{line:?}");
    }
}

#[test]
fn the_real_log_writes_every_control_character_as_an_escape_so_a_message_stays_one_line() {
    let line = super::cli::log_safe("jam\r\nFAKE 2026 job started\u{1b}[2J\t\u{85}end");
    assert_eq!(
        line,
        "jam\\x0D\\x0AFAKE 2026 job started\\x1B[2J\\x09\\xC2\\x85end"
    );
    assert!(!line.chars().any(char::is_control));
}

// ---- enrolment and the job's address (item 1) ---------------------------------------------------------------

#[test]
fn the_first_pin_is_logged_once_on_an_enrolled_line_with_fingerprint_and_address() {
    let run = Scenario::until(10)
        .discover(0, appeared())
        .status(0, EMPTY)
        .enrols()
        .run();
    let hex = crate::escl::pin::to_hex(&FINGERPRINT);
    let enrolled: Vec<&String> = run
        .lines
        .iter()
        .filter(|l| l.starts_with("ENROLLED"))
        .collect();
    assert_eq!(enrolled.len(), 1, "{:?}", run.lines);
    assert!(enrolled[0].contains(&hex), "{enrolled:?}");
    assert!(enrolled[0].contains("192.0.2.10:443"), "{enrolled:?}");
    assert!(enrolled[0].contains("delete the pin file"), "{enrolled:?}");
}

#[test]
fn observe_only_prints_the_certificate_fingerprint_once() {
    let mut jobs = ObserveJobs::default();
    let run = Scenario::until(10)
        .discover(0, appeared())
        .status(0, EMPTY)
        .observe_only()
        .run_with(&mut jobs);
    let hex = crate::escl::pin::to_hex(&FINGERPRINT);
    assert_eq!(run.lines_with(&hex), 1, "{:?}", run.lines);
}

#[test]
fn a_job_goes_to_the_verified_address_on_the_esci2_port_not_to_a_new_unverified_one() {
    // The scanner is verified at .10 and reads Loaded, then an announcement
    // moves it to .99 just before the settle delay ends, and before .99 can
    // be polled (forced polls are a second apart). The machine still holds
    // the Loaded reading, so it asks for a job: none may start, at either
    // address, until an address proves the pin again.
    let run = Scenario::until(20)
        .timing(Timing {
            appear_settle: std::time::Duration::from_millis(800),
            ..even_settle()
        })
        .discover(0, appeared())
        .discover_ms(400, DiscoveryEvent::Appeared(endpoint_at("192.0.2.99:443")))
        .status(0, LOADED)
        .impostor("192.0.2.99:443")
        .run();
    no_job_started(&run);
    assert!(
        run.polled.contains(&"192.0.2.99:443".parse().unwrap()),
        "{:?}",
        run.polled
    );
    assert_eq!(
        run.lines_with("no address has a verified certificate"),
        1,
        "{:?}",
        run.lines
    );
}

#[test]
fn a_withdrawn_announcement_clears_the_verified_address() {
    let run = Scenario::until(20)
        .discover(0, appeared())
        .discover(1, DiscoveryEvent::Disappeared)
        .status(0, LOADED)
        .run();
    no_job_started(&run);
}

// ---- discovery churn (item 12) ----------------------------------------------------------------------------

#[test]
fn a_storm_of_announcements_forces_at_most_one_poll_a_second() {
    let mut scenario = Scenario::until(5).status(0, EMPTY);
    for i in 0..50 {
        scenario = scenario.discover_ms(i * 40, appeared());
    }
    let run = scenario.run();
    // 50 announcements in 2 s: the polls they force are at least 1 s
    // apart.
    let times: Vec<_> = run.polls.iter().map(|(at, _)| *at).collect();
    for pair in times.windows(2) {
        assert!(pair[1].saturating_sub(pair[0]) >= s(1), "{times:?}");
    }
    assert!(times.len() <= 5, "{times:?}");
    // The endpoint did not change: it was logged once.
    assert_eq!(run.lines_with("announced at"), 1);
}

#[test]
fn the_next_poll_is_measured_from_the_end_of_a_slow_poll() {
    let run = Scenario::until(30)
        .discover(0, appeared())
        .status(0, EMPTY)
        .polls_take_ms(1500)
        .run();
    let times: Vec<_> = run.polls.iter().map(|(at, _)| *at).collect();
    assert!(times.len() >= 3, "{times:?}");
    for pair in times.windows(2) {
        // A 2 s interval after a poll that took 1.5 s.
        assert!(
            pair[1].saturating_sub(pair[0]) >= s(2) + std::time::Duration::from_millis(1500),
            "{times:?}"
        );
    }
}

// ---- shutdown (item 13) ---------------------------------------------------------------------------------

#[test]
fn the_job_line_counts_the_sides_dropped_as_show_through_apart() {
    let mut result = scanned_ok();
    let line = super::summarise(&result);
    assert!(line.contains(", 0 blank, published"), "{line}");
    assert!(!line.contains("show-through"), "{line}");
    result.blank_dropped = vec![2];
    result.show_through_dropped = vec![4, 6];
    let line = super::summarise(&result);
    assert!(
        line.contains(", 1 blank, 2 show-through only, published"),
        "{line}"
    );
}

// ---- failure-only notices ------------------------------------------------------------------------------------

/// What Notification Centre would show of a run's notices in `mode`.
fn shown(run: &Run, mode: NotifyMode) -> Vec<(&'static str, String)> {
    run.notices
        .iter()
        .filter_map(|n| notification(mode, n))
        .collect()
}

fn attentions(run: &Run) -> Vec<Notice> {
    run.notices
        .iter()
        .filter(|n| matches!(n, Notice::Attention { .. }))
        .cloned()
        .collect()
}

/// `scanned_ok`, with processing left for the next start (a stop at a phase
/// boundary, or Vision's model refused during the job) and the feeder not
/// known to the job.
fn deferred() -> JobResult {
    let mut r = scanned_ok();
    r.document = Document::NotPublished(NoDocument::Deferred);
    r.scanner = ScannerStatus {
        link: Link::Up,
        feeder: None,
    };
    r
}

#[test]
fn a_deferred_job_with_paper_left_asks_only_to_empty_the_feeder() {
    let run = Scenario::until(30)
        .discover(0, appeared())
        .status(0, LOADED)
        .job(6, deferred())
        .run();
    // The machine hears a failed job, as before: it blocks.
    assert_eq!(
        run.sequence()[2],
        (
            JobFailed(Present(Loaded)),
            Blocked,
            Some(Notify(NotifyReason::JobFailedPaperRemains))
        )
    );
    assert_eq!(
        run.notices,
        [
            Notice::TriggerDeferred(NotifyReason::JobFailedPaperRemains),
            Notice::Attention {
                what: Attention::Paused,
                blocked: true,
                covered: false,
            },
        ]
    );
    // Both modes show the neutral instruction, never the failure.
    let paused = vec![(
        "scand",
        "Processing paused until restart. Empty the feeder before reloading.".to_owned(),
    )];
    assert_eq!(shown(&run, NotifyMode::Failures), paused);
    assert_eq!(shown(&run, NotifyMode::Full), paused);
    assert!(shown(&run, NotifyMode::Off).is_empty());
}

#[test]
fn a_deferred_job_that_left_no_paper_tells_nobody() {
    let mut result = deferred();
    result.scanner.feeder = Some(Empty);
    let run = Scenario::until(30)
        .discover(0, appeared())
        .status(0, LOADED)
        .status(8, EMPTY)
        .job(6, result)
        .run();
    assert_eq!(
        run.notices,
        [Notice::TriggerDeferred(NotifyReason::JobFailedFeederEmpty)]
    );
    for mode in [NotifyMode::Off, NotifyMode::Failures, NotifyMode::Full] {
        assert!(shown(&run, mode).is_empty(), "{mode:?}");
    }
}

#[test]
fn a_scan_error_whose_processing_was_also_deferred_is_a_failure() {
    let mut result = jammed();
    result.document = Document::NotPublished(NoDocument::Deferred);
    let run = Scenario::until(30)
        .discover(0, appeared())
        .status(0, LOADED)
        .job(6, result)
        .run();
    assert_eq!(
        run.notices,
        [
            Notice::Trigger(NotifyReason::JobFailedPaperRemains),
            Notice::Attention {
                what: Attention::DidNotFinish,
                blocked: true,
                covered: true,
            },
        ]
    );
}

#[test]
fn each_failed_job_gives_one_failure_only_notice_in_failure_mode_and_none_in_full_mode() {
    for (result, what) in [
        (jammed(), Attention::NoPagesScanned),
        (jammed_after_two_sides(), Attention::IncompletePdf),
        (
            match lost_end("internal error: the job worker ended during the job") {
                JobEnd::Done(result) => *result,
                JobEnd::Interrupted { .. } => unreachable!(),
            },
            Attention::Interrupted,
        ),
        (
            match refused_end("another scand job worker holds the scanner".to_owned()) {
                JobEnd::Done(result) => *result,
                JobEnd::Interrupted { .. } => unreachable!(),
            },
            Attention::CouldNotStart,
        ),
    ] {
        // The job fails with paper left; the feeder is emptied, and a second
        // document scans well.
        let run = Scenario::until(90)
            .discover(0, appeared())
            .status(0, LOADED)
            .status(30, EMPTY)
            .status(40, LOADED)
            .status(50, EMPTY)
            .job(6, result)
            .job(6, scanned_ok())
            .run();
        assert_eq!(run.start_times().len(), 2, "{what:?}");
        assert_eq!(
            attentions(&run),
            [Notice::Attention {
                what,
                blocked: true,
                covered: true,
            }],
            "{what:?}: {:?}",
            run.notices
        );
        let failures = shown(&run, NotifyMode::Failures);
        assert_eq!(
            failures,
            [("scand", failure_text(what, true))],
            "{what:?}: one message, nothing of the second job's success"
        );
        // The full notices: the trigger's and the publications', no
        // failure-only stream.
        let full = shown(&run, NotifyMode::Full);
        assert!(full.iter().all(|(title, _)| *title != "scand"), "{full:?}");
        assert!(
            full.iter().any(|(title, _)| *title == "Scan failed"),
            "{full:?}"
        );
    }
}

#[test]
fn a_job_that_could_not_be_dispatched_could_not_start() {
    let run = Scenario::until(30)
        .discover(0, appeared())
        .status(0, LOADED)
        .spawn_fails()
        .run();
    assert_eq!(
        attentions(&run),
        [Notice::Attention {
            what: Attention::CouldNotStart,
            blocked: true,
            covered: true,
        }]
    );
}

#[test]
fn a_dispatch_suppressed_by_a_stop_is_no_failure() {
    for at in [s(0), s(5)] {
        let run = Scenario::until(30)
            .timing(Timing {
                poll: s(1),
                ..even_settle()
            })
            .discover(0, appeared())
            .status(0, LOADED)
            .stop_during_poll_at(at)
            .run();
        assert!(attentions(&run).is_empty(), "{at:?}: {:?}", run.notices);
        // No mode shows anything: no "Scan failed" for a job never started.
        for mode in [NotifyMode::Off, NotifyMode::Failures, NotifyMode::Full] {
            assert!(
                shown(&run, mode).is_empty(),
                "{at:?}, {mode:?}: {:?}",
                run.notices
            );
        }
    }
    // The stop arrives during the poll at the settle deadline: the machine
    // still hears a failed job with paper left and blocks, as before, and the
    // log says why no job started and has the trigger's notice line.
    let run = Scenario::until(30)
        .timing(Timing {
            poll: s(1),
            ..even_settle()
        })
        .discover(0, appeared())
        .status(0, LOADED)
        .stop_during_poll_at(s(5))
        .run();
    assert_eq!(
        run.sequence().last(),
        Some(&(
            JobFailed(Present(Loaded)),
            Blocked,
            Some(Notify(NotifyReason::JobFailedPaperRemains))
        )),
        "{:?}",
        run.sequence()
    );
    assert_eq!(
        run.lines_with("no job started: the service is stopping"),
        1,
        "{:?}",
        run.lines
    );
    assert_eq!(
        run.notices,
        [Notice::TriggerDeferred(NotifyReason::JobFailedPaperRemains)]
    );
    let logged = |notice: &Notice| {
        use std::sync::{Arc, Mutex};

        use super::Log;
        use crate::notify::{LogNotifier, Notifier};

        #[derive(Default)]
        struct Lines(Mutex<Vec<String>>);
        impl Log for Lines {
            fn line(&self, text: &str) {
                self.0.lock().unwrap().push(text.to_owned());
            }
        }
        let log = Arc::new(Lines::default());
        let dyn_log: Arc<dyn Log> = log.clone();
        LogNotifier::new(dyn_log).notify(notice);
        log.0.lock().unwrap().clone()
    };
    assert_eq!(
        logged(&run.notices[0]),
        logged(&Notice::Trigger(NotifyReason::JobFailedPaperRemains)),
        "the log line of the trigger's notice is unchanged"
    );
}

#[test]
fn a_job_finished_during_the_stop_wait_is_told_once_without_a_feeder() {
    let timing = Timing {
        shutdown_wait: s(20),
        ..even_settle()
    };
    let run = Scenario::until(10)
        .timing(timing)
        .discover(0, appeared())
        .status(0, LOADED)
        .job(12, jammed_after_two_sides())
        .run();
    assert_eq!(run.outcome.shutdown, Shutdown::JobFinished);
    assert_eq!(
        attentions(&run),
        [Notice::Attention {
            what: Attention::IncompletePdf,
            blocked: false,
            covered: true,
        }]
    );
    // A job that only deferred its processing during the stop: nothing.
    let run = Scenario::until(10)
        .timing(timing)
        .discover(0, appeared())
        .status(0, LOADED)
        .job(12, deferred())
        .run();
    assert_eq!(run.outcome.shutdown, Shutdown::JobFinished);
    assert!(attentions(&run).is_empty(), "{:?}", run.notices);
}

#[test]
fn a_job_end_still_waiting_for_a_poll_at_the_stop_is_told_once_without_a_feeder() {
    // The job ends at 11 while the scanner no longer answers: the machine
    // waits for a poll that never answers, and the stop comes at 14.
    let run = Scenario::until(14)
        .discover(0, appeared())
        .status(0, LOADED)
        .status(8, FAIL)
        .job(6, connection_lost())
        .run();
    assert!(
        !run.events().iter().any(|e| matches!(e, JobFailed(_))),
        "{:?}",
        run.events()
    );
    assert_eq!(
        run.notices,
        [Notice::Attention {
            what: Attention::NoPagesScanned,
            blocked: false,
            covered: false,
        }]
    );
}

/// Notices, collected.
#[derive(Default)]
struct Collect(Vec<Notice>);

impl crate::notify::Notifier for Collect {
    fn notify(&mut self, notice: &Notice) {
        self.0.push(notice.clone());
    }
}

/// Every failure-only notice the daemon's process sends, at every place it
/// sends one, in each mode: off shows nothing, failures the one fixed
/// notice, full the outcome's own full notices or, where it has none, the
/// fixed notice (start-up recovery's are in `recover::tests`).
#[test]
#[allow(clippy::too_many_lines)] // one flat table of outcomes and places
fn every_outcome_that_needs_attention_is_shown_once_in_each_mode() {
    use std::sync::atomic::AtomicBool;

    use super::cli::{WriterLog, start_up_ended};
    use super::process_jobs::Startup;
    use super::testkit::assert_told_once;
    use crate::scan::outcome::{Failure, ScanEnd};

    // The job cannot say what the feeder holds: the daemon asks.
    let unsure = |mut r: JobResult| {
        r.scanner = ScannerStatus {
            link: Link::Up,
            feeder: None,
        };
        r
    };
    let with_document = |document| {
        let mut r = scanned_ok();
        r.document = document;
        unsure(r)
    };
    let failed_with = |failure| {
        let mut r = jammed();
        r.scan = ScanEnd::Failed(failure);
        r
    };
    let result_of = |end| match end {
        JobEnd::Done(result) => unsure(*result),
        JobEnd::Interrupted { .. } => unreachable!(),
    };
    let mut kept = jammed();
    kept.sides_scanned = 2;
    kept.document = Document::NotPublished(NoDocument::KeptByPolicy);
    let mut deferred_after_jam = jammed();
    deferred_after_jam.document = Document::NotPublished(NoDocument::Deferred);
    let outcomes = [
        (
            "refused",
            result_of(refused_end("another worker holds the scanner".to_owned())),
            Attention::CouldNotStart,
        ),
        (
            "unreachable",
            failed_with(Failure::Unreachable(std::io::ErrorKind::ConnectionRefused)),
            Attention::CouldNotStart,
        ),
        ("busy", failed_with(Failure::Busy), Attention::CouldNotStart),
        (
            "incomplete",
            jammed_after_two_sides(),
            Attention::IncompletePdf,
        ),
        (
            "all blank",
            with_document(Document::NotPublished(NoDocument::AllBlank)),
            Attention::AllBlank,
        ),
        ("kept", kept, Attention::KeptNoPdf),
        ("nothing scanned", jammed(), Attention::NoPagesScanned),
        (
            "not published",
            with_document(Document::NotPublished(NoDocument::Failed(
                "cannot write".to_owned(),
            ))),
            Attention::DidNotFinish,
        ),
        (
            "vision timeout",
            with_document(Document::NotPublished(NoDocument::VisionTimeout(
                "no answer".to_owned(),
            ))),
            Attention::DidNotFinish,
        ),
        (
            "scan error, processing deferred",
            deferred_after_jam,
            Attention::DidNotFinish,
        ),
        (
            "lost worker",
            result_of(lost_end("the job worker ended during the job")),
            Attention::Interrupted,
        ),
    ];
    // The full notice of a published document ([`super::Daemon::report`]).
    let announced = |r: &JobResult| -> Vec<Notice> {
        match &r.document {
            Document::Published {
                path,
                pages,
                incomplete,
                model_named,
            } => vec![Notice::Published {
                name: path.file_name().unwrap().to_string_lossy().into_owned(),
                pages: *pages,
                incomplete: *incomplete,
                model_named: *model_named,
            }],
            Document::NotPublished(_) => Vec::new(),
        }
    };
    let paper_remains = Notice::Trigger(NotifyReason::JobFailedPaperRemains);
    let stop_wait = Timing {
        shutdown_wait: s(20),
        ..even_settle()
    };
    for (name, result, what) in outcomes {
        // The machine hears the end, with paper left: the trigger's notice
        // is the full notice (after the publication's, if there was one).
        let run = Scenario::until(30)
            .discover(0, appeared())
            .status(0, LOADED)
            .job(6, result.clone())
            .run();
        let mut full = announced(&result);
        full.push(paper_remains.clone());
        assert_told_once(&run.notices, what, true, &full, &format!("{name}, heard"));
        // The job ends during the stop's wait: the machine never hears it.
        let run = Scenario::until(10)
            .timing(stop_wait)
            .discover(0, appeared())
            .status(0, LOADED)
            .job(12, result.clone())
            .run();
        assert_eq!(run.outcome.shutdown, Shutdown::JobFinished, "{name}");
        assert_told_once(
            &run.notices,
            what,
            false,
            &announced(&result),
            &format!("{name}, ended in the stop's wait"),
        );
        // The end still waits for a poll when the stop comes.
        let run = Scenario::until(14)
            .discover(0, appeared())
            .status(0, LOADED)
            .status(8, FAIL)
            .job(6, result.clone())
            .run();
        assert!(
            !run.events().iter().any(|e| matches!(e, JobFailed(_))),
            "{name}: {:?}",
            run.events()
        );
        assert_told_once(
            &run.notices,
            what,
            false,
            &announced(&result),
            &format!("{name}, pending at the stop"),
        );
    }

    // A job that could not be dispatched.
    let run = Scenario::until(30)
        .discover(0, appeared())
        .status(0, LOADED)
        .spawn_fails()
        .run();
    assert_told_once(
        &run.notices,
        Attention::CouldNotStart,
        true,
        std::slice::from_ref(&paper_remains),
        "not dispatched",
    );

    // A deferral that left paper: the trigger's notice is held back, so the
    // paused notice is the only one in every mode that shows notices.
    let run = Scenario::until(30)
        .discover(0, appeared())
        .status(0, LOADED)
        .job(6, deferred())
        .run();
    assert_told_once(
        &run.notices,
        Attention::Paused,
        true,
        &[],
        "paused, blocked",
    );

    // A scan error before a stop seen after the scan: the job ends
    // interrupted, in the loop or during the stop's wait.
    for takes in [2, 8] {
        let run = Scenario::until(10)
            .timing(stop_wait)
            .discover(0, appeared())
            .status(0, LOADED)
            .job_end(
                takes,
                JobEnd::Interrupted {
                    spool: PathBuf::from("/spool/20261206-143012"),
                    failed: true,
                },
            )
            .run();
        assert_told_once(
            &run.notices,
            Attention::DidNotFinish,
            false,
            &[],
            &format!("interrupted after a scan error, job takes {takes}"),
        );
    }

    // A service whose start-up failed every try.
    let mut notices = Collect::default();
    let log = WriterLog::new(Vec::<u8>::new());
    start_up_ended(
        Startup::Failed(std::io::ErrorKind::NotFound),
        &AtomicBool::new(false),
        &mut notices,
        &log,
    );
    assert_told_once(&notices.0, Attention::ServiceFailed, false, &[], "start-up");

    // A damaged Vision model (the worker's own notice, which has its full
    // form).
    assert_told_once(
        &[Notice::VisionDamaged],
        Attention::VisionDamaged,
        false,
        &[Notice::VisionDamaged],
        "vision damaged",
    );
}

#[test]
fn a_start_up_that_failed_every_try_is_told_once_and_nothing_else_is() {
    use std::sync::atomic::AtomicBool;

    use super::cli::{Begun, WriterLog, start_up_ended};
    use super::process_jobs::Startup;

    let failed = Notice::Attention {
        what: Attention::ServiceFailed,
        blocked: false,
        covered: false,
    };
    for (outcome, stopped, begun, told) in [
        (
            Startup::Lost("it ended".to_owned()),
            false,
            Begun::Failed,
            true,
        ),
        (
            Startup::Failed(std::io::ErrorKind::NotFound),
            false,
            Begun::Failed,
            true,
        ),
        // A stop is no failure, nor is a worker of another version.
        (
            Startup::Lost("it ended".to_owned()),
            true,
            Begun::Stopped,
            false,
        ),
        (Startup::Abandoned, true, Begun::Stopped, false),
        (Startup::Changed, false, Begun::Ready, false),
        (
            Startup::Ready {
                refused: None,
                restart: None,
            },
            false,
            Begun::Ready,
            false,
        ),
        // A refused Vision model is the worker's own notice.
        (
            Startup::Ready {
                refused: Some("damaged".to_owned()),
                restart: None,
            },
            false,
            Begun::Ready,
            false,
        ),
    ] {
        let mut notices = Collect::default();
        let log = WriterLog::new(Vec::<u8>::new());
        let what = format!("{outcome:?}, stopped {stopped}");
        let got = start_up_ended(outcome, &AtomicBool::new(stopped), &mut notices, &log);
        assert_eq!(got, begun, "{what}");
        let wanted: &[Notice] = if told {
            std::slice::from_ref(&failed)
        } else {
            &[]
        };
        assert_eq!(notices.0, wanted, "{what}");
    }
}

#[test]
fn the_notifiers_log_every_notice_and_post_what_their_mode_shows() {
    use std::sync::{Arc, Mutex};

    use super::Log;
    use super::cli::{WriterLog, notifiers};
    use crate::notify::Notifier;

    let notices = [
        Notice::Trigger(NotifyReason::JobFailedPaperRemains),
        Notice::Attention {
            what: Attention::IncompletePdf,
            blocked: true,
            covered: true,
        },
        Notice::Published {
            name: "x.pdf".to_owned(),
            pages: 1,
            incomplete: true,
            model_named: false,
        },
    ];
    for (mode, posts) in [
        (NotifyMode::Off, 0),
        (NotifyMode::Failures, 1),
        (NotifyMode::Full, 2),
    ] {
        let calls: Arc<Mutex<Vec<Vec<String>>>> = Arc::default();
        let seen = Arc::clone(&calls);
        let log = Arc::new(WriterLog::new(Vec::<u8>::new()));
        let dyn_log: Arc<dyn Log> = log.clone();
        let mut n = notifiers(
            mode,
            Box::new(move |args| {
                seen.lock().unwrap().push(args.to_vec());
                Ok(())
            }),
            &dyn_log,
        );
        for notice in &notices {
            n.notify(notice);
        }
        drop(n);
        drop(dyn_log);
        assert_eq!(calls.lock().unwrap().len(), posts, "{mode:?}");
        let text = String::from_utf8(Arc::try_unwrap(log).ok().unwrap().into_inner()).unwrap();
        // The log notifier in every mode, as before.
        assert_eq!(text.matches("notice: ").count(), 2, "{mode:?}: {text}");
    }
}

#[test]
fn no_failure_only_notice_holds_a_name_a_path_or_an_error() {
    const SENTINEL: &str = "ZEBRAFISH";
    let mut partial = jammed_after_two_sides();
    partial.job_id = format!("20261206-{SENTINEL}");
    partial.document = Document::Published {
        path: PathBuf::from(format!(
            "/Users/Shared/{SENTINEL}/2026-12-06 {SENTINEL}.pdf"
        )),
        pages: 1,
        incomplete: true,
        model_named: true,
    };
    let mut failed = scanned_ok();
    failed.document = Document::NotPublished(NoDocument::Failed(format!(
        "cannot write /Users/Shared/{SENTINEL}.pdf"
    )));
    failed.warnings = vec![SENTINEL.to_owned()];
    for result in [partial, failed] {
        let run = Scenario::until(30)
            .discover(0, appeared())
            .status(0, LOADED)
            .status(8, EMPTY)
            .job(6, result)
            .run();
        let failures = shown(&run, NotifyMode::Failures);
        assert_eq!(failures.len(), 1, "{failures:?}");
        for (title, body) in failures {
            assert_eq!(title, "scand");
            assert!(!body.contains(SENTINEL) && !body.contains('/'), "{body}");
        }
    }
}

#[test]
fn a_stop_that_arrives_just_before_a_job_would_start_starts_no_job() {
    // Polls every second; the settle delay ends at 5 s, in the same pass of
    // the loop as the poll during which the stop arrives.
    let run = Scenario::until(30)
        .timing(Timing {
            poll: s(1),
            ..even_settle()
        })
        .discover(0, appeared())
        .status(0, LOADED)
        .stop_during_poll_at(s(5))
        .run();
    no_job_started(&run);
    assert_eq!(
        run.lines_with("the service is stopping"),
        1,
        "{:?}",
        run.lines
    );
}

// ---- the status poll suspended while a job runs ---------------------------------------------------------

/// The even 5 s settle timing with the status poll off while a job runs.
fn poll_suspended() -> Timing {
    Timing {
        poll_during_scan: false,
        ..even_settle()
    }
}

/// How many status requests were made strictly between `from` and `to`.
fn polls_between(run: &Run, from: std::time::Duration, to: std::time::Duration) -> usize {
    run.polls
        .iter()
        .filter(|(at, _)| *at > from && *at < to)
        .count()
}

#[test]
fn with_the_poll_suspended_no_status_request_is_made_while_a_job_runs() {
    // Paper is read until 20, then the feeder reads empty. A job of 30 s
    // starts at 5 and ends at 35.
    let scenario = || {
        Scenario::until(60)
            .discover(0, appeared())
            .status(0, LOADED)
            .status(20, EMPTY)
            .job(30, scanned_ok())
    };
    let run = scenario().timing(poll_suspended()).run();
    let start = run.start_times()[0];
    let end = start + s(30);
    assert_eq!(polls_between(&run, start, end), 0, "{:?}", run.polls);
    // The first request after the job is due at once, and a poll like any
    // other: it reads Empty, which the job's end had already told the machine.
    let first_after = run.polls.iter().find(|(at, _)| *at >= end).unwrap();
    assert!(first_after.0 < end + s(1), "{:?}", run.polls);
    assert!(first_after.1);
    assert_eq!(
        run.sequence(),
        [
            (ScannerAppeared(Loaded), Settling, Some(StartSettleTimer)),
            (SettleExpired, Scanning, Some(StartJob)),
            (JobFinished(Present(Empty)), Waiting, None),
        ]
    );
    assert_eq!(run.lines_with("(none while a job runs)"), 1);
    // Polls resume at their usual interval.
    assert!(polls_between(&run, end, s(60)) >= 10, "{:?}", run.polls);

    // The same timeline with the poll on: requests during the job, and the
    // feeder emptying shows as an event the machine ignores in Scanning.
    let run = scenario().timing(even_settle()).run();
    let start = run.start_times()[0];
    assert!(polls_between(&run, start, start + s(30)) >= 10);
    assert!(run.events().contains(&FeederEmpty));
    assert_eq!(run.lines_with("(none while a job runs)"), 0);
}

#[test]
fn a_suspended_poll_counts_no_failed_polls_and_loses_no_scanner() {
    // The scanner stops answering at 10 and never answers again. While the
    // job runs nobody asks, so nothing fails; the failures count from the
    // first request after the job, as they would in any other state.
    let run = Scenario::until(80)
        .timing(poll_suspended())
        .discover(0, appeared())
        .status(0, LOADED)
        .status(10, FAIL)
        .job(30, scanned_ok())
        .run();
    let end = run.start_times()[0] + s(30);
    assert!(
        run.polls
            .iter()
            .all(|(at, answered)| *answered || *at >= end),
        "{:?}",
        run.polls
    );
    assert_eq!(run.lines_with("status poll failed (1 in a row)"), 1);
    assert!(run.time_of(ScannerDisappeared) > end);

    // With the poll on the same timeline loses the scanner during the job.
    let run = Scenario::until(80)
        .timing(even_settle())
        .discover(0, appeared())
        .status(0, LOADED)
        .status(10, FAIL)
        .job(30, scanned_ok())
        .run();
    let end = run.start_times()[0] + s(30);
    assert!(run.time_of(ScannerDisappeared) < end);
}

#[test]
fn a_job_end_that_is_not_certain_of_the_feeder_reads_it_fresh_after_a_suspended_stretch() {
    // The reading before the job is Loaded, and by the end of the job the
    // scanner reports a jam. The job's end holds for a poll, made at once,
    // which reads the jam and so (as for any reading that is not Empty after
    // a failure) paper still in the feeder.
    let run = Scenario::until(80)
        .timing(poll_suspended())
        .discover(0, appeared())
        .status(0, LOADED)
        .status(10, Reading::Adf("ScannerAdfJam"))
        .status(50, EMPTY)
        .job(30, jammed())
        .run();
    let start = run.start_times()[0];
    let end = start + s(30);
    assert_eq!(polls_between(&run, start, end), 0, "{:?}", run.polls);
    assert_eq!(
        run.sequence()[2],
        (
            JobFailed(Present(Loaded)),
            Blocked,
            Some(Notify(NotifyReason::JobFailedPaperRemains))
        ),
        "{:?}",
        run.sequence()
    );
    assert!(run.time_of(JobFailed(Present(Loaded))) < end + s(1));
    assert_eq!(
        run.lines_with("the scanner reports a paper jam in the feeder"),
        1
    );
    // The paper is taken out at 50: the machine hears of it at the next poll.
    assert_eq!(run.sequence()[3].0, FeederEmpty);
    assert_eq!(run.outcome.state, Waiting);
}
