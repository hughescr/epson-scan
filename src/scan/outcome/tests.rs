//! The result vocabulary: exit codes, the trigger mapping, and how session
//! errors are classified.

use std::io;
use std::path::PathBuf;

use super::{
    Document, EXIT_EMPTY_FEEDER, EXIT_FAILED, EXIT_OK, EXIT_PARTIAL, EXIT_SCAN_FAILED,
    EXIT_UNREACHABLE, EXIT_USAGE, Failure, JobResult, Link, NoDocument, ScanEnd, ScannerStatus,
    SpoolFate,
};
use crate::esci2::frame::FrameError;
use crate::esci2::session::SessionError;
use crate::esci2::token::{DeviceError, Side, TokenError};
use crate::trigger::{Event, Feeder, ScannerAfterJob};

fn jam() -> DeviceError {
    DeviceError {
        part: *b"ADF ",
        reason: *b"PJ  ",
    }
}

fn empty_error() -> DeviceError {
    DeviceError {
        part: *b"ADF ",
        reason: *b"PE  ",
    }
}

fn result(scan: ScanEnd, document: Document, scanner: ScannerStatus) -> JobResult {
    JobResult {
        job_id: "job".to_owned(),
        scan,
        scanner,
        sides_scanned: 0,
        blank_dropped: Vec::new(),
        show_through_dropped: Vec::new(),
        document,
        spool: SpoolFate::Removed,
        warnings: Vec::new(),
    }
}

fn up(feeder: Option<Feeder>) -> ScannerStatus {
    ScannerStatus {
        link: Link::Up,
        feeder,
    }
}

fn published(incomplete: bool) -> Document {
    Document::Published {
        path: PathBuf::from("/out/x.pdf"),
        pages: 2,
        incomplete,
        model_named: false,
    }
}

fn nothing(why: NoDocument) -> Document {
    Document::NotPublished(why)
}

#[test]
fn exit_codes_are_distinct_per_case() {
    let all = [
        EXIT_OK,
        EXIT_FAILED,
        EXIT_USAGE,
        EXIT_EMPTY_FEEDER,
        EXIT_UNREACHABLE,
        EXIT_PARTIAL,
        EXIT_SCAN_FAILED,
    ];
    assert_eq!(all, [0, 1, 2, 3, 4, 5, 6]);
}

#[test]
fn every_end_of_a_job_has_its_exit_code() {
    let ok = result(ScanEnd::Complete, published(false), up(Some(Feeder::Empty)));
    assert_eq!(ok.exit_code(), EXIT_OK);

    let empty = result(
        ScanEnd::EmptyFeeder,
        nothing(NoDocument::NothingScanned),
        up(Some(Feeder::Empty)),
    );
    assert_eq!(empty.exit_code(), EXIT_EMPTY_FEEDER);

    for failure in [Failure::Unreachable(io::ErrorKind::TimedOut), Failure::Busy] {
        let r = result(
            ScanEnd::Failed(failure.clone()),
            nothing(NoDocument::NothingScanned),
            ScannerStatus {
                link: Link::Lost,
                feeder: None,
            },
        );
        assert_eq!(r.exit_code(), EXIT_UNREACHABLE, "{failure:?}");
    }

    for failure in [
        Failure::Device(jam()),
        Failure::Cancelled,
        Failure::Stalled,
        Failure::ConnectionLost(io::ErrorKind::UnexpectedEof),
        Failure::Protocol("x".into()),
        Failure::Spool("x".into()),
    ] {
        let partial = result(ScanEnd::Failed(failure.clone()), published(true), up(None));
        assert_eq!(partial.exit_code(), EXIT_PARTIAL, "{failure:?}");
        for why in [
            NoDocument::KeptByPolicy,
            NoDocument::NothingScanned,
            NoDocument::AllBlank,
            NoDocument::Failed("x".into()),
        ] {
            let none = result(ScanEnd::Failed(failure.clone()), nothing(why), up(None));
            assert_eq!(none.exit_code(), EXIT_SCAN_FAILED, "{failure:?}");
        }
    }

    for why in [NoDocument::AllBlank, NoDocument::Failed("ocr".into())] {
        let r = result(ScanEnd::Complete, nothing(why), up(Some(Feeder::Empty)));
        assert_eq!(r.exit_code(), EXIT_FAILED);
    }
}

#[test]
fn only_a_complete_published_document_or_an_empty_feeder_is_finished() {
    assert!(result(ScanEnd::Complete, published(false), up(Some(Feeder::Empty))).is_finished());
    assert!(
        result(
            ScanEnd::EmptyFeeder,
            nothing(NoDocument::NothingScanned),
            up(Some(Feeder::Empty))
        )
        .is_finished()
    );
    assert!(
        !result(
            ScanEnd::Failed(Failure::Device(jam())),
            published(true),
            up(None)
        )
        .is_finished(),
        "an incomplete document is a failed job"
    );
    assert!(
        !result(
            ScanEnd::Complete,
            nothing(NoDocument::Failed("ocr".into())),
            up(Some(Feeder::Empty))
        )
        .is_finished()
    );
    assert!(
        !result(
            ScanEnd::Complete,
            nothing(NoDocument::AllBlank),
            up(Some(Feeder::Empty))
        )
        .is_finished()
    );
}

#[test]
fn the_trigger_event_follows_finished_or_failed_and_the_scanner_state() {
    use ScannerAfterJob::{Gone, Present};
    let polled = Present(Feeder::Loaded);
    let ok = result(ScanEnd::Complete, published(false), up(Some(Feeder::Empty)));
    assert_eq!(
        ok.trigger_event(polled),
        Event::JobFinished(Present(Feeder::Empty)),
        "the job's own knowledge wins over the caller's poll"
    );
    assert_eq!(ok.after_job(), Some(Present(Feeder::Empty)));

    let jammed = result(
        ScanEnd::Failed(Failure::Device(jam())),
        published(true),
        up(None),
    );
    assert_eq!(jammed.after_job(), None);
    assert_eq!(
        jammed.trigger_event(polled),
        Event::JobFailed(Present(Feeder::Loaded)),
        "unknown after a jam: the caller's poll decides"
    );
    assert_eq!(jammed.trigger_event(Gone), Event::JobFailed(Gone));

    let lost = result(
        ScanEnd::Failed(Failure::ConnectionLost(io::ErrorKind::TimedOut)),
        nothing(NoDocument::NothingScanned),
        ScannerStatus {
            link: Link::Lost,
            feeder: Some(Feeder::Loaded),
        },
    );
    assert_eq!(lost.after_job(), None, "a lost link is never certain");
    assert_eq!(lost.trigger_event(Gone), Event::JobFailed(Gone));

    let empty = result(
        ScanEnd::EmptyFeeder,
        nothing(NoDocument::NothingScanned),
        up(Some(Feeder::Empty)),
    );
    assert_eq!(
        empty.trigger_event(polled),
        Event::JobFinished(Present(Feeder::Empty))
    );
}

#[test]
fn a_paper_empty_error_in_a_failed_job_still_leaves_the_feeder_empty_only_if_known() {
    let known = ScannerStatus {
        link: Link::Up,
        feeder: Some(Feeder::Empty),
    };
    assert_eq!(
        known.after_job(),
        Some(ScannerAfterJob::Present(Feeder::Empty))
    );
    let unknown = ScannerStatus {
        link: Link::Up,
        feeder: None,
    };
    assert_eq!(unknown.after_job(), None);
}

// ---- classification of session errors -----------------------------------------------

fn classify(error: &SessionError) -> (Failure, Link) {
    Failure::from_session(error)
}

#[test]
fn transport_errors_are_a_lost_connection() {
    for kind in [
        io::ErrorKind::TimedOut,
        io::ErrorKind::UnexpectedEof,
        io::ErrorKind::ConnectionReset,
        io::ErrorKind::BrokenPipe,
    ] {
        let error = SessionError::Io(io::Error::new(kind, "x"));
        assert_eq!(
            classify(&error),
            (Failure::ConnectionLost(kind), Link::Lost)
        );
    }
}

#[test]
fn scanner_reported_ends_leave_the_link_up() {
    assert_eq!(
        classify(&SessionError::Device { error: jam() }),
        (Failure::Device(jam()), Link::Up)
    );
    assert_eq!(
        classify(&SessionError::Cancelled),
        (Failure::Cancelled, Link::Up)
    );
    assert_eq!(
        classify(&SessionError::Stalled {
            idle_polls: 2400,
            open: vec![Side::A]
        }),
        (Failure::Stalled, Link::Up)
    );
    assert_eq!(
        classify(&SessionError::LockRefused { reply: vec![0x15] }),
        (Failure::Busy, Link::Up)
    );
}

#[test]
fn protocol_violations_and_sink_errors_leave_the_link_up() {
    for error in [
        SessionError::Protocol("odd".into()),
        SessionError::Token(TokenError::BadCommandName),
        SessionError::Frame(FrameError::BadMagic { found: *b"XX" }),
        SessionError::TooManySides { limit: 2000 },
        SessionError::Closed,
    ] {
        let (failure, link) = classify(&error);
        assert!(matches!(failure, Failure::Protocol(_)), "{error:?}");
        assert_eq!(link, Link::Up);
    }
    let (failure, link) = classify(&SessionError::Sink(io::Error::other("disk full")));
    assert!(matches!(failure, Failure::Spool(ref why) if why.contains("disk full")));
    assert_eq!(link, Link::Up);
}

#[test]
fn failure_text_and_kinds_say_what_happened_without_page_content() {
    assert_eq!(
        Failure::Device(jam()).to_string(),
        "scanner error ADF/PJ (paper jam)"
    );
    assert_eq!(
        Failure::Device(empty_error()).to_string(),
        "scanner error ADF/PE (paper empty)"
    );
    assert!(Failure::Busy.to_string().contains("lock"));
    for failure in [
        Failure::Unreachable(io::ErrorKind::TimedOut),
        Failure::Busy,
        Failure::Device(jam()),
        Failure::Cancelled,
        Failure::Stalled,
        Failure::ConnectionLost(io::ErrorKind::TimedOut),
        Failure::Protocol("x".into()),
        Failure::Spool("x".into()),
    ] {
        let kind = failure.kind();
        assert_ne!(kind, "");
        assert!(!kind.contains('\n'), "{kind:?}");
    }
    assert_eq!(Failure::Device(jam()).kind(), "device error ADF/PJ");
    assert_eq!(Failure::Cancelled.kind(), "cancelled");
    assert_eq!(Failure::Stalled.kind(), "stalled");
}
