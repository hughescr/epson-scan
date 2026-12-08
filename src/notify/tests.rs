//! Notices: fixed text, the osascript argument list, and the two notifiers.

use std::sync::{Arc, Mutex};

use super::{Fanout, LogNotifier, MacNotifier, Notice, Notifier, osascript_args};
use crate::daemon::Log;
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
        name: "Scan 2026-12-06 14.30.12.pdf".to_owned(),
        pages: 3,
        incomplete: false,
        model_named: false,
    };
    assert!(
        whole.text().contains("Scan 2026-12-06 14.30.12.pdf"),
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
    let mut n = MacNotifier::new(run, log.clone());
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
