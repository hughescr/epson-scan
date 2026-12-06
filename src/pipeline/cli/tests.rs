use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Duration;

use super::{dump_readings, parse_args, run};
use crate::pipeline::{DEFAULT_WORKERS, PageSummary, PreparedPage, ReadOutcome};
use crate::reader::ReadError;

fn args(list: &[&str]) -> Vec<OsString> {
    list.iter().map(OsString::from).collect()
}

fn error(list: &[&str]) -> String {
    match parse_args(&args(list)) {
        Err(message) => message,
        Ok(_) => panic!("{list:?} should be rejected"),
    }
}

#[test]
fn a_full_command_line_parses() {
    let parsed = parse_args(&args(&[
        "--out",
        "o.pdf",
        "--reader",
        "claude:haiku",
        "--reader",
        "lmstudio:paddleocr-vl-1.8",
        "--workers",
        "3",
        "--dpi",
        "600",
        "--expected",
        "e.json",
        "a.jpg",
        "b.jpg",
    ]))
    .unwrap();
    assert_eq!(parsed.out, PathBuf::from("o.pdf"));
    let names: Vec<&str> = parsed.readers.iter().map(|r| r.name()).collect();
    assert_eq!(names, ["claude:haiku", "lmstudio:paddleocr-vl-1.8"]);
    assert_eq!(parsed.workers, 3);
    assert!((parsed.dpi - 600.0).abs() < f64::EPSILON);
    assert_eq!(parsed.expected, Some(PathBuf::from("e.json")));
    assert_eq!(
        parsed.pages,
        [PathBuf::from("a.jpg"), PathBuf::from("b.jpg")]
    );
}

#[test]
fn dump_readings_takes_a_directory() {
    let parsed = parse_args(&args(&["--out", "o.pdf", "--dump-readings", "d", "a.jpg"])).unwrap();
    assert_eq!(parsed.dump_readings, Some(PathBuf::from("d")));
    assert!(error(&["--out", "o.pdf", "a.jpg", "--dump-readings"]).contains("--dump-readings"));
}

#[test]
fn dumped_readings_are_one_file_per_page_and_successful_reader() {
    let dir = std::env::temp_dir().join(format!("scand-dump-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let outcome = |reader: &str, result| ReadOutcome {
        reader: reader.to_owned(),
        elapsed: Duration::ZERO,
        result,
    };
    let page = |texts: Vec<ReadOutcome>| PreparedPage {
        lines: Vec::new(),
        summary: PageSummary::default(),
        readings: texts,
    };
    let pages = [
        page(vec![
            outcome("claude:haiku", Ok("raw **text**".to_owned())),
            outcome("openai:http://h/v1#m", Err(ReadError::Panicked)),
        ]),
        page(vec![outcome("claude:haiku", Ok("second".to_owned()))]),
    ];
    dump_readings(&dir, &pages).unwrap();
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    assert_eq!(read("page-1-claude_haiku.txt"), "raw **text**");
    assert_eq!(read("page-2-claude_haiku.txt"), "second");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn defaults_are_no_readers_eight_workers_and_300_dpi() {
    let parsed = parse_args(&args(&["--out", "o.pdf", "a.jpg"])).unwrap();
    assert!(parsed.readers.is_empty());
    assert_eq!(parsed.workers, DEFAULT_WORKERS);
    assert_eq!(DEFAULT_WORKERS, 8);
    assert!((parsed.dpi - 300.0).abs() < f64::EPSILON);
    assert_eq!(parsed.expected, None);
}

#[test]
fn a_double_dash_ends_the_options() {
    let parsed = parse_args(&args(&["--out", "o.pdf", "--", "--odd-name.jpg"])).unwrap();
    assert_eq!(parsed.pages, [PathBuf::from("--odd-name.jpg")]);
}

#[test]
fn usage_errors_say_what_is_wrong() {
    assert!(error(&["a.jpg"]).contains("--out"));
    assert!(error(&["--out", "o.pdf"]).contains("page"));
    assert!(error(&["--out"]).contains("--out"));
    assert!(error(&["--out", "o.pdf", "--bogus", "a.jpg"]).contains("--bogus"));
    assert!(error(&["--out", "o.pdf", "--reader", "nonsense", "a.jpg"]).contains("nonsense"));
    assert!(error(&["--out", "o.pdf", "--reader"]).contains("--reader"));
    assert!(error(&["--out", "o.pdf", "--workers", "0", "a.jpg"]).contains("--workers"));
    assert!(error(&["--out", "o.pdf", "--workers", "x", "a.jpg"]).contains("--workers"));
    assert!(error(&["--out", "o.pdf", "--dpi", "-3", "a.jpg"]).contains("--dpi"));
    assert!(error(&["--out", "o.pdf", "--dpi", "nan", "a.jpg"]).contains("--dpi"));
}

#[test]
fn run_reports_usage_errors_with_status_2() {
    let mut err = Vec::new();
    assert_eq!(run(&args(&["a.jpg"]), &mut err), 2);
    let text = String::from_utf8(err).unwrap();
    assert!(text.contains("--out"), "{text}");
    assert!(text.contains("usage"), "{text}");
}

#[test]
fn run_reports_an_unreadable_page_with_status_1_before_doing_anything() {
    let dir = std::env::temp_dir();
    let out = dir.join("scand-cli-test-never-written.pdf");
    let _ = std::fs::remove_file(&out);
    let missing = dir.join("scand-cli-test-no-such-page.jpg");
    let mut err = Vec::new();
    let status = run(
        &[
            OsString::from("--out"),
            out.clone().into_os_string(),
            missing.clone().into_os_string(),
        ],
        &mut err,
    );
    assert_eq!(status, 1);
    let text = String::from_utf8(err).unwrap();
    assert!(text.contains("scand-cli-test-no-such-page.jpg"), "{text}");
    assert!(!out.exists(), "no output file for a failed run");
}
