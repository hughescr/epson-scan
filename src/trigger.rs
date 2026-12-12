//! Trigger state machine.
//!
//! The state machine from `DESIGN.md` "Trigger" → "State machine" as a pure
//! function from (state, event) to (state, actions), so it can be unit-tested
//! without a scanner. No I/O, no clocks: the caller owns the settle timer and
//! the network polling, feeds [`Event`]s in, and carries out the returned
//! [`Action`]. The timer's length is the caller's too: the daemon makes it
//! the appearance delay after [`Event::ScannerAppeared`] and the settle delay
//! after any other event that starts it.
//!
//! Safety property: [`Action::StartJob`] is emitted only from
//! [`State::Settling`] on [`Event::SettleExpired`]. Every other pair that is
//! not in the design table resolves to whichever transition cannot cause an
//! unrequested scan.

/// Whether the feeder holds paper, as read from eSCL status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Feeder {
    Empty,
    Loaded,
}

/// What the job saw of the scanner when it ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScannerAfterJob {
    /// The scanner is no longer announced.
    Gone,
    /// The scanner is still there, with this feeder reading.
    Present(Feeder),
}

/// Where the trigger logic currently is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    /// Scanner is not announced on the network.
    Absent,
    /// Scanner is present and idle, waiting for paper.
    Waiting,
    /// Paper is loaded; the settle timer is running.
    Settling,
    /// A scan job is running.
    Scanning,
    /// A job failed with paper still in the feeder (jam); no scan until the
    /// feeder is emptied.
    Blocked,
}

/// Something the caller observed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// The scanner was announced (also a re-announcement), with the feeder
    /// reading taken at that moment.
    ScannerAppeared(Feeder),
    /// The feeder changed from empty to loaded.
    FeederLoaded,
    /// The feeder changed from loaded to empty.
    FeederEmpty,
    /// The settle timer fired.
    SettleExpired,
    /// The job finished successfully; carries the scanner state at the end.
    JobFinished(ScannerAfterJob),
    /// The job failed; carries the scanner state at the end.
    JobFailed(ScannerAfterJob),
    /// The scanner is no longer announced.
    ScannerDisappeared,
}

/// Why the caller should notify the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotifyReason {
    /// The job failed and paper is still in the feeder (jam or similar); no
    /// further scan starts until the feeder is emptied.
    JobFailedPaperRemains,
    /// The job failed and the feeder is empty.
    JobFailedFeederEmpty,
    /// The job failed and the scanner is gone from the network.
    JobFailedScannerGone,
}

/// An effect for the caller to carry out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    StartSettleTimer,
    CancelSettleTimer,
    StartJob,
    Notify(NotifyReason),
}

/// Actions from one step. No transition needs more than one action, so an
/// `Option` is cheap and allocation-free.
pub type Actions = Option<Action>;

/// Advance the state machine by one event.
#[must_use]
pub fn step(state: State, event: Event) -> (State, Actions) {
    use Action::{CancelSettleTimer, Notify, StartJob, StartSettleTimer};
    use Event::{
        FeederEmpty, FeederLoaded, JobFailed, JobFinished, ScannerAppeared, ScannerDisappeared,
        SettleExpired,
    };
    use Feeder::{Empty, Loaded};
    use ScannerAfterJob::{Gone, Present};
    use State::{Absent, Blocked, Scanning, Settling, Waiting};

    match (state, event) {
        // Scanner disappears: Absent, except while a job runs. The job is the
        // only thing that ends Scanning (it notices the loss itself and
        // reports `Gone`), so the scanner re-announcing in the meantime can
        // never lead to a second job. Only a running timer needs cancelling.
        (Scanning, ScannerDisappeared) => (Scanning, None),
        (Settling, ScannerDisappeared) => (Absent, Some(CancelSettleTimer)),
        // A job that ends with the scanner gone also lands in Absent.
        (_, ScannerDisappeared) | (Scanning, JobFinished(Gone)) => (Absent, None),

        // The only path to a scan.
        (Settling, SettleExpired) => (Scanning, Some(StartJob)),

        // Paper seen while idle (appearance, feeder change, or paper left
        // after a job): start the settle timer.
        (Absent | Waiting, ScannerAppeared(Loaded))
        | (Waiting, FeederLoaded)
        | (Scanning, JobFinished(Present(Loaded))) => (Settling, Some(StartSettleTimer)),

        // Idle with an empty feeder: nothing to do.
        (Absent | Waiting, ScannerAppeared(Empty))
        | (Blocked, FeederEmpty)
        | (Scanning, JobFinished(Present(Empty))) => (Waiting, None),

        // Paper removed during the settle delay.
        (Settling, ScannerAppeared(Empty) | FeederEmpty) => (Waiting, Some(CancelSettleTimer)),

        // Job failed with the scanner gone (`JobFinished(Gone)` is above).
        (Scanning, JobFailed(Gone)) => (Absent, Some(Notify(NotifyReason::JobFailedScannerGone))),

        // Job failed.
        (Scanning, JobFailed(Present(Loaded))) => {
            (Blocked, Some(Notify(NotifyReason::JobFailedPaperRemains)))
        }
        (Scanning, JobFailed(Present(Empty))) => {
            (Waiting, Some(Notify(NotifyReason::JobFailedFeederEmpty)))
        }

        // Everything else changes nothing and can never start a scan:
        // - stale timer outside Settling;
        // - re-announcement with paper while settling (keep the timer), or
        //   while a job runs or after a jam;
        // - feeder events that are redundant, arrive while Absent, are the
        //   feeder emptying during a scan, or arrive while still jammed;
        // - a job outcome with no job running.
        (_, SettleExpired | FeederLoaded | FeederEmpty | JobFinished(_) | JobFailed(_))
        | (Settling, ScannerAppeared(Loaded))
        | (Scanning | Blocked, ScannerAppeared(_)) => (state, None),
    }
}

#[cfg(test)]
mod tests {
    use super::Action::{CancelSettleTimer, Notify, StartJob, StartSettleTimer};
    use super::Event::{
        FeederEmpty, FeederLoaded, JobFailed, JobFinished, ScannerAppeared, ScannerDisappeared,
        SettleExpired,
    };
    use super::Feeder::{Empty, Loaded};
    use super::ScannerAfterJob::{Gone, Present};
    use super::State::{Absent, Blocked, Scanning, Settling, Waiting};
    use super::*;

    const ALL_STATES: [State; 5] = [Absent, Waiting, Settling, Scanning, Blocked];
    const ALL_EVENTS: [Event; 12] = [
        ScannerAppeared(Loaded),
        ScannerAppeared(Empty),
        FeederLoaded,
        FeederEmpty,
        SettleExpired,
        JobFinished(Present(Empty)),
        JobFinished(Present(Loaded)),
        JobFinished(Gone),
        JobFailed(Present(Empty)),
        JobFailed(Present(Loaded)),
        JobFailed(Gone),
        ScannerDisappeared,
    ];
    const JOB_OUTCOMES: [Event; 6] = [
        JobFinished(Present(Empty)),
        JobFinished(Present(Loaded)),
        JobFinished(Gone),
        JobFailed(Present(Empty)),
        JobFailed(Present(Loaded)),
        JobFailed(Gone),
    ];

    fn check(state: State, event: Event, next: State, action: Actions) {
        assert_eq!(
            step(state, event),
            (next, action),
            "step({state:?}, {event:?})"
        );
    }

    // ---- DESIGN.md table, one test per row ----

    #[test]
    fn table_absent_appears_loaded() {
        check(
            Absent,
            ScannerAppeared(Loaded),
            Settling,
            Some(StartSettleTimer),
        );
    }

    #[test]
    fn table_absent_appears_empty() {
        check(Absent, ScannerAppeared(Empty), Waiting, None);
    }

    #[test]
    fn table_waiting_feeder_loaded() {
        check(Waiting, FeederLoaded, Settling, Some(StartSettleTimer));
    }

    #[test]
    fn table_settling_feeder_empty() {
        check(Settling, FeederEmpty, Waiting, Some(CancelSettleTimer));
    }

    #[test]
    fn table_settling_timer_expires() {
        check(Settling, SettleExpired, Scanning, Some(StartJob));
    }

    #[test]
    fn table_scanning_job_done_empty() {
        check(Scanning, JobFinished(Present(Empty)), Waiting, None);
    }

    #[test]
    fn table_scanning_job_done_paper_remains() {
        check(
            Scanning,
            JobFinished(Present(Loaded)),
            Settling,
            Some(StartSettleTimer),
        );
    }

    #[test]
    fn table_scanning_job_failed_paper_remains() {
        check(
            Scanning,
            JobFailed(Present(Loaded)),
            Blocked,
            Some(Notify(NotifyReason::JobFailedPaperRemains)),
        );
    }

    #[test]
    fn table_scanning_job_done_scanner_gone() {
        check(Scanning, JobFinished(Gone), Absent, None);
    }

    #[test]
    fn table_scanning_job_failed_scanner_gone() {
        check(
            Scanning,
            JobFailed(Gone),
            Absent,
            Some(Notify(NotifyReason::JobFailedScannerGone)),
        );
    }

    #[test]
    fn table_blocked_feeder_empty() {
        check(Blocked, FeederEmpty, Waiting, None);
    }

    #[test]
    fn table_not_scanning_scanner_disappears() {
        for s in [Absent, Waiting, Blocked] {
            check(s, ScannerDisappeared, Absent, None);
        }
        check(
            Settling,
            ScannerDisappeared,
            Absent,
            Some(CancelSettleTimer),
        );
    }

    #[test]
    fn table_scanning_scanner_disappears_changes_nothing() {
        // The running job notices the loss itself and reports its outcome.
        check(Scanning, ScannerDisappeared, Scanning, None);
    }

    // ---- Gap rules ----

    #[test]
    fn gap_stale_timer_ignored_outside_settling() {
        for s in [Absent, Waiting, Scanning, Blocked] {
            check(s, SettleExpired, s, None);
        }
    }

    #[test]
    fn gap_feeder_events_ignored_while_scanning() {
        check(Scanning, FeederEmpty, Scanning, None);
        check(Scanning, FeederLoaded, Scanning, None);
    }

    #[test]
    fn gap_job_done_with_paper_restarts_settle() {
        check(
            Scanning,
            JobFinished(Present(Loaded)),
            Settling,
            Some(StartSettleTimer),
        );
    }

    #[test]
    fn gap_job_failed_feeder_empty_notifies() {
        check(
            Scanning,
            JobFailed(Present(Empty)),
            Waiting,
            Some(Notify(NotifyReason::JobFailedFeederEmpty)),
        );
    }

    #[test]
    fn gap_reappear_in_scanning_and_blocked_changes_nothing() {
        for s in [Scanning, Blocked] {
            check(s, ScannerAppeared(Loaded), s, None);
            check(s, ScannerAppeared(Empty), s, None);
        }
    }

    #[test]
    fn gap_reappear_in_waiting_is_a_feeder_reading() {
        check(
            Waiting,
            ScannerAppeared(Loaded),
            Settling,
            Some(StartSettleTimer),
        );
        check(Waiting, ScannerAppeared(Empty), Waiting, None);
    }

    #[test]
    fn gap_reappear_in_settling_is_a_feeder_reading() {
        // Loaded: the timer is already running, do not restart it.
        check(Settling, ScannerAppeared(Loaded), Settling, None);
        check(
            Settling,
            ScannerAppeared(Empty),
            Waiting,
            Some(CancelSettleTimer),
        );
    }

    // ---- Other gaps chosen by the implementer ----

    #[test]
    fn gap_feeder_loaded_while_settling_keeps_timer() {
        check(Settling, FeederLoaded, Settling, None);
    }

    #[test]
    fn gap_redundant_feeder_events_in_waiting() {
        check(Waiting, FeederEmpty, Waiting, None);
    }

    #[test]
    fn gap_feeder_events_while_absent_ignored() {
        check(Absent, FeederLoaded, Absent, None);
        check(Absent, FeederEmpty, Absent, None);
    }

    #[test]
    fn gap_blocked_ignores_feeder_loaded() {
        check(Blocked, FeederLoaded, Blocked, None);
    }

    #[test]
    fn gap_job_outcome_without_running_job_ignored() {
        for s in [Absent, Waiting, Settling, Blocked] {
            for ev in JOB_OUTCOMES {
                check(s, ev, s, None);
            }
        }
    }

    // ---- Sequences ----

    fn run(start: State, events: &[(Event, State, Actions)]) {
        let mut state = start;
        for &(event, next, action) in events {
            let (s, a) = step(state, event);
            assert_eq!((s, a), (next, action), "from {state:?} on {event:?}");
            state = s;
        }
    }

    #[test]
    fn sequence_full_two_documents() {
        run(
            Absent,
            &[
                (ScannerAppeared(Empty), Waiting, None),
                (FeederLoaded, Settling, Some(StartSettleTimer)),
                (SettleExpired, Scanning, Some(StartJob)),
                (JobFinished(Present(Empty)), Waiting, None),
                (FeederLoaded, Settling, Some(StartSettleTimer)),
                (SettleExpired, Scanning, Some(StartJob)),
                (JobFinished(Present(Empty)), Waiting, None),
            ],
        );
    }

    #[test]
    fn sequence_appear_loaded_then_scan_then_reload() {
        run(
            Absent,
            &[
                (ScannerAppeared(Loaded), Settling, Some(StartSettleTimer)),
                (SettleExpired, Scanning, Some(StartJob)),
                (FeederEmpty, Scanning, None),
                (JobFinished(Present(Empty)), Waiting, None),
                (FeederLoaded, Settling, Some(StartSettleTimer)),
                (SettleExpired, Scanning, Some(StartJob)),
            ],
        );
    }

    #[test]
    fn sequence_jam() {
        run(
            Waiting,
            &[
                (FeederLoaded, Settling, Some(StartSettleTimer)),
                (SettleExpired, Scanning, Some(StartJob)),
                (
                    JobFailed(Present(Loaded)),
                    Blocked,
                    Some(Notify(NotifyReason::JobFailedPaperRemains)),
                ),
                // A stale timer or a re-announcement must not restart a scan.
                (SettleExpired, Blocked, None),
                (ScannerAppeared(Loaded), Blocked, None),
                (FeederEmpty, Waiting, None),
                (FeederLoaded, Settling, Some(StartSettleTimer)),
            ],
        );
    }

    #[test]
    fn sequence_cancelled_settle_then_stale_timer() {
        run(
            Waiting,
            &[
                (FeederLoaded, Settling, Some(StartSettleTimer)),
                (FeederEmpty, Waiting, Some(CancelSettleTimer)),
                // Timer fired before the cancel reached it: must be ignored.
                (SettleExpired, Waiting, None),
            ],
        );
    }

    #[test]
    fn sequence_wifi_drop_during_job_does_not_start_second_job() {
        // The scanner re-announces with paper while the first job is still
        // alive: the state machine must not start another job.
        run(
            Scanning,
            &[
                (ScannerDisappeared, Scanning, None),
                (ScannerAppeared(Loaded), Scanning, None),
                (
                    JobFinished(Present(Loaded)),
                    Settling,
                    Some(StartSettleTimer),
                ),
            ],
        );
    }

    #[test]
    fn sequence_job_ends_with_scanner_gone_then_returns() {
        run(
            Scanning,
            &[
                (ScannerDisappeared, Scanning, None),
                (
                    JobFailed(Gone),
                    Absent,
                    Some(Notify(NotifyReason::JobFailedScannerGone)),
                ),
                (ScannerAppeared(Loaded), Settling, Some(StartSettleTimer)),
            ],
        );
    }

    // ---- Exhaustive invariants ----

    #[test]
    fn all_events_list_covers_every_variant() {
        // Compile-time exhaustiveness: adding a variant breaks this match.
        for e in ALL_EVENTS {
            match e {
                ScannerAppeared(Empty | Loaded)
                | FeederLoaded
                | FeederEmpty
                | SettleExpired
                | JobFinished(Present(Empty | Loaded) | Gone)
                | JobFailed(Present(Empty | Loaded) | Gone)
                | ScannerDisappeared => {}
            }
        }
        for want in [
            ScannerAppeared(Loaded),
            ScannerAppeared(Empty),
            FeederLoaded,
            FeederEmpty,
            SettleExpired,
            JobFinished(Present(Empty)),
            JobFinished(Present(Loaded)),
            JobFinished(Gone),
            JobFailed(Present(Empty)),
            JobFailed(Present(Loaded)),
            JobFailed(Gone),
            ScannerDisappeared,
        ] {
            assert!(ALL_EVENTS.contains(&want), "{want:?} missing");
        }
        for want in JOB_OUTCOMES {
            assert!(ALL_EVENTS.contains(&want), "{want:?} missing");
        }
    }

    #[test]
    fn exhaustive_only_job_outcomes_leave_scanning() {
        for e in ALL_EVENTS {
            let (next, _) = step(Scanning, e);
            let is_outcome = matches!(e, JobFinished(_) | JobFailed(_));
            assert_eq!(next != Scanning, is_outcome, "Scanning + {e:?} -> {next:?}");
        }
    }

    #[test]
    fn exhaustive_start_job_only_from_settling_on_expiry() {
        for s in ALL_STATES {
            for e in ALL_EVENTS {
                let (next, action) = step(s, e);
                if action == Some(StartJob) {
                    assert_eq!((s, e), (Settling, SettleExpired));
                    assert_eq!(next, Scanning);
                }
                // Converse: entering Scanning happens only with StartJob.
                if next == Scanning && s != Scanning {
                    assert_eq!(action, Some(StartJob), "{s:?} + {e:?}");
                }
            }
        }
    }

    #[test]
    fn exhaustive_timer_actions_match_state_changes() {
        for s in ALL_STATES {
            for e in ALL_EVENTS {
                let (next, action) = step(s, e);
                // A timer runs exactly while Settling: entering Settling
                // starts one (unless already Settling), leaving cancels it
                // unless leaving by expiry.
                if next == Settling && s != Settling {
                    assert_eq!(action, Some(StartSettleTimer), "{s:?} + {e:?}");
                }
                if s == Settling && next != Settling && e != SettleExpired {
                    assert_eq!(action, Some(CancelSettleTimer), "{s:?} + {e:?}");
                }
            }
        }
    }
}
