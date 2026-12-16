//! Notices: fixed text, the osascript argument list, and the two notifiers.

use std::sync::{Arc, Mutex};

use std::path::PathBuf;

use super::{
    Attention, EMPTY_THE_FEEDER, FAILURE_TITLE, Fanout, LogNotifier, MacNotifier, Notice, Notifier,
    NotifyMode, attention, failure_text, is_deferral, notification, osascript_args,
};
use crate::daemon::JobEnd;
use crate::daemon::Log;
use crate::daemon::jobs::{lost_end, refused_end};
use crate::esci2::token::DeviceError;
use crate::scan::outcome::{
    Document, Failure, JobResult, Link, NoDocument, ScanEnd, ScannerStatus, SpoolFate,
};
use crate::trigger::NotifyReason;

#[derive(Default)]
struct Lines(Mutex<Vec<String>>);

impl Log for Lines {
    fn line(&self, text: &str) {
        self.0.lock().unwrap().push(text.to_owned());
    }
}

impl Lines {
    fn all(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
}

const REASONS: [NotifyReason; 3] = [
    NotifyReason::JobFailedPaperRemains,
    NotifyReason::JobFailedFeederEmpty,
    NotifyReason::JobFailedScannerGone,
];

// ---- failure-only notices -------------------------------------------------------------------------

/// Text that must never reach a failure-only notice: it stands for a file
/// name a model wrote, a path, an error message, a job identifier.
const SENTINEL: &str = "ZEBRAFISH";

const EVERY_ATTENTION: [Attention; 11] = [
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

/// A result whose every free-text field carries [`SENTINEL`].
fn result(scan: ScanEnd, document: Document) -> JobResult {
    JobResult {
        job_id: format!("20261206-{SENTINEL}"),
        scan,
        scanner: ScannerStatus {
            link: Link::Up,
            feeder: None,
        },
        sides_scanned: 4,
        blank_dropped: vec![2],
        show_through_dropped: Vec::new(),
        document,
        spool: SpoolFate::Kept(PathBuf::from(format!("/spool/{SENTINEL}"))),
        warnings: vec![format!("warning {SENTINEL}")],
    }
}

fn published(incomplete: bool) -> Document {
    Document::Published {
        path: PathBuf::from(format!(
            "/Users/Shared/Desktop/2026-12-06 {SENTINEL} Bill.pdf"
        )),
        pages: 3,
        incomplete,
        model_named: true,
    }
}

fn not_published(why: NoDocument) -> Document {
    Document::NotPublished(why)
}

fn why() -> String {
    format!("cannot write /Users/Shared/Desktop/{SENTINEL}.pdf: denied")
}

fn jam() -> Failure {
    Failure::Device(DeviceError {
        part: *b"ADF ",
        reason: *b"PJ  ",
    })
}

fn done(end: JobEnd) -> JobResult {
    match end {
        JobEnd::Done(result) => *result,
        JobEnd::Interrupted { .. } => panic!("not a result"),
    }
}

/// Every kind of job result, as the daemon and start-up recovery see them,
/// and the failure-only notice it gives.
#[allow(clippy::too_many_lines)] // one flat table of results
fn every_result() -> Vec<(&'static str, JobResult, Option<Attention>)> {
    use Attention::{
        AllBlank, CouldNotStart, DidNotFinish, IncompletePdf, Interrupted, KeptNoPdf,
        NoPagesScanned,
    };
    let fallback_name = {
        let mut r = result(ScanEnd::Complete, published(false));
        r.document = Document::Published {
            path: PathBuf::from("/Users/Shared/Desktop/2026-12-06 Scan.pdf"),
            pages: 1,
            incomplete: false,
            model_named: false,
        };
        r
    };
    vec![
        (
            "complete",
            result(ScanEnd::Complete, published(false)),
            None,
        ),
        ("complete, fallback name", fallback_name, None),
        (
            "partial after Stop",
            result(ScanEnd::Failed(Failure::Cancelled), published(true)),
            Some(IncompletePdf),
        ),
        (
            "partial after a jam",
            result(ScanEnd::Failed(jam()), published(true)),
            Some(IncompletePdf),
        ),
        (
            "empty feeder",
            result(
                ScanEnd::EmptyFeeder,
                not_published(NoDocument::NothingScanned),
            ),
            None,
        ),
        (
            "not started",
            result(
                ScanEnd::Failed(Failure::NotStarted(why())),
                not_published(NoDocument::NothingScanned),
            ),
            Some(CouldNotStart),
        ),
        (
            "refused before the scanner",
            done(refused_end(why())),
            Some(CouldNotStart),
        ),
        (
            "unreachable",
            result(
                ScanEnd::Failed(Failure::Unreachable(std::io::ErrorKind::ConnectionRefused)),
                not_published(NoDocument::NothingScanned),
            ),
            Some(CouldNotStart),
        ),
        (
            "busy",
            result(
                ScanEnd::Failed(Failure::Busy),
                not_published(NoDocument::NothingScanned),
            ),
            Some(CouldNotStart),
        ),
        (
            "all blank",
            result(ScanEnd::Complete, not_published(NoDocument::AllBlank)),
            Some(AllBlank),
        ),
        (
            "kept by policy",
            result(
                ScanEnd::Failed(jam()),
                not_published(NoDocument::KeptByPolicy),
            ),
            Some(KeptNoPdf),
        ),
        (
            "kept by policy after a limit",
            result(
                ScanEnd::Failed(Failure::Limit(why())),
                not_published(NoDocument::KeptByPolicy),
            ),
            Some(KeptNoPdf),
        ),
        (
            "no usable side",
            result(
                ScanEnd::Failed(jam()),
                not_published(NoDocument::NothingScanned),
            ),
            Some(NoPagesScanned),
        ),
        (
            "a real protocol error is no lost worker",
            result(
                ScanEnd::Failed(Failure::Protocol(why())),
                not_published(NoDocument::NothingScanned),
            ),
            Some(NoPagesScanned),
        ),
        (
            "publication failed",
            result(ScanEnd::Complete, not_published(NoDocument::Failed(why()))),
            Some(DidNotFinish),
        ),
        (
            "spool failure",
            result(
                ScanEnd::Failed(Failure::Spool(why())),
                not_published(NoDocument::Failed(why())),
            ),
            Some(DidNotFinish),
        ),
        (
            "stalled",
            result(
                ScanEnd::Failed(Failure::Stalled),
                not_published(NoDocument::Failed(why())),
            ),
            Some(DidNotFinish),
        ),
        (
            "connection lost",
            result(
                ScanEnd::Failed(Failure::ConnectionLost(std::io::ErrorKind::TimedOut)),
                not_published(NoDocument::Failed(why())),
            ),
            Some(DidNotFinish),
        ),
        (
            "Vision timeout",
            result(
                ScanEnd::Complete,
                not_published(NoDocument::VisionTimeout(why())),
            ),
            Some(DidNotFinish),
        ),
        (
            "deferred after a complete scan",
            result(ScanEnd::Complete, not_published(NoDocument::Deferred)),
            None,
        ),
        (
            "recovery deferred again",
            result(
                ScanEnd::Failed(Failure::Interrupted),
                not_published(NoDocument::Deferred),
            ),
            None,
        ),
        (
            "deferred after a real scan error",
            result(ScanEnd::Failed(jam()), not_published(NoDocument::Deferred)),
            Some(DidNotFinish),
        ),
        (
            "worker ended during the job",
            done(lost_end(
                "internal error: the job worker ended during the job",
            )),
            Some(Interrupted),
        ),
        (
            "job panicked",
            done(lost_end("internal error: the job panicked")),
            Some(Interrupted),
        ),
        (
            "recovered complete",
            result(ScanEnd::Complete, published(false)),
            None,
        ),
        (
            "recovered incomplete",
            result(ScanEnd::Failed(Failure::Interrupted), published(true)),
            Some(IncompletePdf),
        ),
        (
            "recovery failed",
            result(
                ScanEnd::Failed(Failure::Interrupted),
                not_published(NoDocument::Failed(why())),
            ),
            Some(DidNotFinish),
        ),
        (
            "recovered all blank",
            result(
                ScanEnd::Failed(Failure::Interrupted),
                not_published(NoDocument::AllBlank),
            ),
            Some(AllBlank),
        ),
    ]
}

#[test]
fn every_result_variant_has_its_failure_only_outcome() {
    let table = every_result();
    for (_, r, _) in &table {
        // Compile-time exhaustiveness: a new variant breaks these matches.
        match &r.scan {
            ScanEnd::Complete
            | ScanEnd::EmptyFeeder
            | ScanEnd::Failed(
                Failure::Unreachable(_)
                | Failure::Busy
                | Failure::Device(_)
                | Failure::Cancelled
                | Failure::Stalled
                | Failure::ConnectionLost(_)
                | Failure::Protocol(_)
                | Failure::Spool(_)
                | Failure::Limit(_)
                | Failure::NotStarted(_)
                | Failure::Interrupted,
            ) => {}
        }
        match &r.document {
            Document::Published { .. }
            | Document::NotPublished(
                NoDocument::NothingScanned
                | NoDocument::KeptByPolicy
                | NoDocument::AllBlank
                | NoDocument::Failed(_)
                | NoDocument::VisionTimeout(_)
                | NoDocument::Deferred,
            ) => {}
        }
    }
    // Every failure and every missing document is in the table at least once.
    let kinds: Vec<String> = table
        .iter()
        .filter_map(|(_, r, _)| match &r.scan {
            ScanEnd::Failed(f) => Some(f.kind()),
            _ => None,
        })
        .collect();
    for kind in [
        "unreachable",
        "busy",
        "device error",
        "cancelled",
        "stalled",
        "connection lost",
        "protocol error",
        "spool error",
        "limit exceeded",
        "not started",
        "interrupted",
    ] {
        assert!(
            kinds.iter().any(|k| k.starts_with(kind)),
            "no {kind} failure in the table"
        );
    }
    for missing in [
        NoDocument::NothingScanned,
        NoDocument::KeptByPolicy,
        NoDocument::AllBlank,
        NoDocument::Failed(why()),
        NoDocument::VisionTimeout(why()),
        NoDocument::Deferred,
    ] {
        assert!(
            table
                .iter()
                .any(|(_, r, _)| r.document == Document::NotPublished(missing.clone())),
            "no {missing:?} in the table"
        );
    }
    for (name, r, wanted) in &table {
        assert_eq!(attention(r), *wanted, "{name}");
        // A notice, when there is one, holds nothing of the result's text.
        if let Some(what) = wanted {
            for blocked in [false, true] {
                let text = failure_text(*what, blocked);
                assert!(!text.contains(SENTINEL), "{name}: {text}");
                assert!(!text.contains('/'), "{name}: {text}");
                assert!(!text.contains("20261206"), "{name}: {text}");
            }
        }
    }
}

#[test]
fn only_a_deferral_after_a_scan_without_error_is_no_failure() {
    for (name, r, _) in every_result() {
        let deferral = matches!(r.document, Document::NotPublished(NoDocument::Deferred))
            && !matches!(r.scan, ScanEnd::Failed(ref f) if *f != Failure::Interrupted);
        assert_eq!(is_deferral(&r), deferral, "{name}");
    }
}

#[test]
fn every_failure_only_notice_is_one_fixed_sentence_titled_scand() {
    let mut seen = Vec::new();
    for what in EVERY_ATTENTION {
        let text = what.text();
        assert!(text.len() > 10 && text.len() < 100, "{text}");
        assert!(text.ends_with('.'), "{text}");
        assert!(text.chars().all(|c| !c.is_control()), "{text:?}");
        assert!(!seen.contains(&text), "{text} repeats");
        seen.push(text);
        let notice = Notice::Attention {
            what,
            blocked: false,
            covered: false,
        };
        assert_eq!(notice.title(), "scand");
        assert_eq!(notice.text(), text);
        let blocked = Notice::Attention {
            what,
            blocked: true,
            covered: true,
        };
        assert_eq!(blocked.text(), format!("{text} {EMPTY_THE_FEEDER}"));
        assert_eq!(blocked.text().matches(EMPTY_THE_FEEDER).count(), 1);
    }
    assert_eq!(FAILURE_TITLE, "scand");
    assert_eq!(
        Attention::CouldNotStart.text(),
        "Could not start scan. Check the scanner and scand status."
    );
    assert_eq!(
        failure_text(Attention::Paused, true),
        "Processing paused until restart. Empty the feeder before reloading."
    );
}

/// Every notice there is, with [`SENTINEL`] in each free field.
fn every_notice() -> Vec<Notice> {
    let mut all = vec![
        Notice::Published {
            name: format!("2026-12-06 {SENTINEL}.pdf"),
            pages: 2,
            incomplete: false,
            model_named: true,
        },
        Notice::Published {
            name: format!("2026-12-06 {SENTINEL} (incomplete).pdf"),
            pages: 1,
            incomplete: true,
            model_named: true,
        },
        Notice::Recovered {
            name: format!("{SENTINEL}.pdf"),
            pages: 2,
            incomplete: true,
            model_named: false,
        },
        Notice::RecoveryFailed,
        Notice::VisionDamaged,
    ];
    for reason in REASONS {
        all.push(Notice::Trigger(reason));
        all.push(Notice::TriggerDeferred(reason));
    }
    for what in EVERY_ATTENTION {
        for blocked in [false, true] {
            for covered in [false, true] {
                all.push(Notice::Attention {
                    what,
                    blocked,
                    covered,
                });
            }
        }
    }
    all
}

#[test]
fn each_mode_shows_its_own_notices() {
    for notice in every_notice() {
        assert_eq!(notification(NotifyMode::Off, &notice), None, "{notice:?}");
        let failures = notification(NotifyMode::Failures, &notice);
        let full = notification(NotifyMode::Full, &notice);
        match &notice {
            Notice::Attention {
                what,
                blocked,
                covered,
            } => {
                assert_eq!(
                    failures,
                    Some(("scand", failure_text(*what, *blocked))),
                    "{notice:?}"
                );
                // Full mode shows the same fixed notice for an outcome that
                // has no full notice of its own, and nothing more for one
                // that has.
                if *covered {
                    assert_eq!(full, None, "{notice:?}");
                } else {
                    assert_eq!(full, failures, "{notice:?}");
                }
            }
            Notice::VisionDamaged => {
                assert_eq!(
                    failures,
                    Some(("scand", Attention::VisionDamaged.text().to_owned()))
                );
                assert_eq!(full, Some((notice.title(), notice.text())));
            }
            Notice::TriggerDeferred(_) => {
                assert_eq!(failures, None);
                assert_eq!(full, None, "a deferral is no failure");
            }
            Notice::Trigger(_)
            | Notice::Published { .. }
            | Notice::Recovered { .. }
            | Notice::RecoveryFailed => {
                assert_eq!(failures, None, "{notice:?}");
                assert_eq!(full, Some((notice.title(), notice.text())), "{notice:?}");
            }
        }
        // Nothing a failure-only notice shows comes from a document.
        if let Some((title, body)) = failures {
            assert_eq!(title, "scand");
            assert!(!body.contains(SENTINEL), "{body}");
        }
    }
}

#[test]
fn a_notifier_in_each_mode_runs_osascript_only_for_what_it_shows() {
    for mode in [NotifyMode::Off, NotifyMode::Failures, NotifyMode::Full] {
        let calls: Arc<Mutex<Vec<Vec<String>>>> = Arc::default();
        let seen = calls.clone();
        let run: super::RunOsascript = Box::new(move |args| {
            seen.lock().unwrap().push(args.to_vec());
            Ok(())
        });
        let mut n = MacNotifier::new(mode, run, Arc::new(Lines::default()));
        let notices = every_notice();
        let mut wanted = Vec::new();
        for notice in &notices {
            n.notify(notice);
            if let Some((title, body)) = notification(mode, notice) {
                wanted.push(osascript_args(title, &body));
            }
        }
        assert_eq!(*calls.lock().unwrap(), wanted, "{mode:?}");
        let count = wanted.len();
        match mode {
            NotifyMode::Off => assert_eq!(count, 0),
            // Every failure-only notice, and the damaged model's.
            NotifyMode::Failures => assert_eq!(count, EVERY_ATTENTION.len() * 4 + 1),
            // Two publications, a recovery, a failed recovery, the damaged
            // model, three triggers, and every failure-only notice that no
            // full notice covers.
            NotifyMode::Full => assert_eq!(count, 8 + EVERY_ATTENTION.len() * 2),
        }
    }
}

#[test]
fn the_log_notifier_skips_failure_only_notices_and_logs_a_deferral_like_its_trigger() {
    let log = Arc::new(Lines::default());
    let mut n = LogNotifier::new(log.clone());
    for covered in [false, true] {
        n.notify(&Notice::Attention {
            what: Attention::DidNotFinish,
            blocked: true,
            covered,
        });
    }
    assert!(log.all().is_empty(), "{:?}", log.all());
    n.notify(&Notice::Trigger(NotifyReason::JobFailedPaperRemains));
    n.notify(&Notice::TriggerDeferred(
        NotifyReason::JobFailedPaperRemains,
    ));
    let lines = log.all();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0], lines[1]);
}

#[test]
fn every_trigger_reason_has_its_own_fixed_text() {
    let mut texts = Vec::new();
    for reason in REASONS {
        let notice = Notice::Trigger(reason);
        assert!(!notice.title().is_empty());
        let text = notice.text();
        assert!(text.len() > 20 && text.len() < 200, "{text}");
        assert!(!texts.contains(&text), "{text} repeats");
        texts.push(text);
    }
    assert!(texts[0].contains("feeder"), "{}", texts[0]);
    assert!(
        texts[2].contains("offline") || texts[2].contains("network"),
        "{}",
        texts[2]
    );
}

#[test]
fn a_published_notice_names_the_file_and_says_when_it_is_incomplete() {
    let whole = Notice::Published {
        name: "2026-12-06 Scan.pdf".to_owned(),
        pages: 3,
        incomplete: false,
        model_named: false,
    };
    assert!(
        whole.text().contains("2026-12-06 Scan.pdf"),
        "{}",
        whole.text()
    );
    assert!(whole.text().contains("3 pages"), "{}", whole.text());
    let part = Notice::Published {
        name: "Scan x (incomplete).pdf".to_owned(),
        pages: 1,
        incomplete: true,
        model_named: false,
    };
    assert!(
        part.text().to_lowercase().contains("incomplete"),
        "{}",
        part.text()
    );
    assert!(
        part.text().contains("1 page") && !part.text().contains("1 pages"),
        "{}",
        part.text()
    );
    assert_ne!(whole.title(), part.title());

    let recovered = Notice::Recovered {
        name: "r.pdf".to_owned(),
        pages: 2,
        incomplete: false,
        model_named: false,
    };
    assert!(recovered.text().contains("r.pdf"), "{}", recovered.text());
    assert!(
        recovered.text().to_lowercase().contains("recover"),
        "{}",
        recovered.text()
    );
    assert_ne!(recovered.title(), whole.title());
}

#[test]
fn a_failed_recovery_says_the_pages_are_kept() {
    let n = Notice::RecoveryFailed;
    assert!(n.text().contains("kept"), "{}", n.text());
    for reason in REASONS {
        assert_ne!(Notice::Trigger(reason).title(), n.title());
    }
}

#[test]
fn a_damaged_vision_model_notice_says_what_to_run() {
    let n = Notice::VisionDamaged;
    assert!(n.text().contains("scand doctor --repair"), "{}", n.text());
    assert_eq!(n.text(), n.log_text());
    assert_eq!(n.title(), "Scanning stopped");
}

#[test]
fn control_characters_in_a_file_name_never_reach_the_text() {
    let notice = Notice::Published {
        name: "a\nb\u{1b}[31mc\0d.pdf".to_owned(),
        pages: 1,
        incomplete: false,
        model_named: false,
    };
    let text = notice.text();
    assert!(text.chars().all(|c| !c.is_control()), "{text:?}");
    assert!(text.contains("ab[31mcd.pdf"), "{text:?}");
}

#[test]
fn the_osascript_arguments_pass_the_text_as_data_never_inside_the_script() {
    let body = "He said \"hi\"; do shell script \"rm -rf ~\" -- \\ \n";
    let args = osascript_args("scand", body);
    // The script is fixed: every `-e` element is free of the text.
    let mut data = Vec::new();
    let mut it = args.iter();
    let mut script = Vec::new();
    while let Some(a) = it.next() {
        if a == "-e" {
            script.push(it.next().unwrap().clone());
        } else if a == "--" {
            data.extend(it.by_ref().cloned());
        } else {
            panic!("unexpected argument {a:?} in {args:?}");
        }
    }
    let script = script.join("\n");
    assert!(script.contains("display notification"), "{script}");
    assert!(
        script.contains("on run argv") && script.contains("end run"),
        "{script}"
    );
    assert!(
        !script.contains("rm -rf") && !script.contains("hi"),
        "{script}"
    );
    assert_eq!(data, [body.to_owned(), "scand".to_owned()]);
}

#[test]
fn the_log_notifier_writes_one_line_per_notice() {
    let log = Arc::new(Lines::default());
    let mut n = LogNotifier::new(log.clone());
    n.notify(&Notice::Trigger(NotifyReason::JobFailedFeederEmpty));
    n.notify(&Notice::Published {
        name: "x.pdf".to_owned(),
        pages: 2,
        incomplete: false,
        model_named: false,
    });
    let lines = log.all();
    assert_eq!(lines.len(), 2);
    assert!(
        lines[0].contains("notice")
            && lines[0].contains(&Notice::Trigger(NotifyReason::JobFailedFeederEmpty).text()),
        "{lines:?}"
    );
    assert!(lines[1].contains("x.pdf"), "{lines:?}");
}

#[test]
fn a_model_written_name_is_hidden_in_the_log_and_shown_in_the_notification() {
    const TITLE: &str = "2026-12-06 ZEBRAFISHTITLE Statement.pdf";
    let log = Arc::new(Lines::default());
    let mut n = LogNotifier::new(log.clone());
    let published = Notice::Published {
        name: TITLE.to_owned(),
        pages: 2,
        incomplete: false,
        model_named: true,
    };
    let recovered = Notice::Recovered {
        name: TITLE.to_owned(),
        pages: 2,
        incomplete: true,
        model_named: true,
    };
    n.notify(&published);
    n.notify(&recovered);
    let lines = log.all();
    assert_eq!(lines.len(), 2);
    for line in &lines {
        assert!(!line.contains("ZEBRAFISH"), "{lines:?}");
        assert!(line.contains(super::HIDDEN_NAME), "{lines:?}");
    }
    // The opt-in notification shows the name: that is where the owner
    // learns it.
    assert!(published.text().contains("ZEBRAFISHTITLE"));
    assert!(recovered.text().contains("ZEBRAFISHTITLE"));
}

#[test]
fn the_mac_notifier_runs_osascript_with_the_notices_title_and_text_and_logs_a_failure() {
    let log = Arc::new(Lines::default());
    let calls: Arc<Mutex<Vec<Vec<String>>>> = Arc::default();
    let seen = calls.clone();
    let mut fail_next = false;
    let run: super::RunOsascript = Box::new(move |args| {
        seen.lock().unwrap().push(args.to_vec());
        if std::mem::take(&mut fail_next) {
            return Err(std::io::Error::other("no GUI session"));
        }
        fail_next = true;
        Ok(())
    });
    let mut n = MacNotifier::new(NotifyMode::Full, run, log.clone());
    let notice = Notice::Trigger(NotifyReason::JobFailedPaperRemains);
    n.notify(&notice);
    n.notify(&notice);
    let calls = calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0], osascript_args(notice.title(), &notice.text()));
    // The second call failed: one log line, no panic, and the text is not in it.
    let lines = log.all();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("notification"), "{lines:?}");
    assert!(!lines[0].contains(&notice.text()), "{lines:?}");
}

#[test]
fn a_fanout_sends_every_notice_to_every_notifier_in_order() {
    struct Count(Arc<Mutex<Vec<String>>>, &'static str);
    impl Notifier for Count {
        fn notify(&mut self, notice: &Notice) {
            self.0
                .lock()
                .unwrap()
                .push(format!("{}:{}", self.1, notice.title()));
        }
    }
    let seen: Arc<Mutex<Vec<String>>> = Arc::default();
    let mut f = Fanout(vec![
        Box::new(Count(seen.clone(), "a")),
        Box::new(Count(seen.clone(), "b")),
    ]);
    let notice = Notice::Trigger(NotifyReason::JobFailedScannerGone);
    f.notify(&notice);
    let title = notice.title();
    assert_eq!(
        *seen.lock().unwrap(),
        [format!("a:{title}"), format!("b:{title}")]
    );
}
