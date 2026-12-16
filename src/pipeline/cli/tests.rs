use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Duration;

use super::{dump_readings, parse_args, run, run_with, say_replaced_pictures};
use crate::pipeline::{DEFAULT_WORKERS, PageSummary, PreparedPage, ReadOutcome};
use crate::reader::{ReadError, Scope};
use crate::tiebreak::Context;

mod run;

#[test]
fn a14_dpi_is_accepted_from_50_to_2400_only() {
    for ok in ["50", "300", "2400", "72.5"] {
        assert!(
            parse_args(&args(&["--out", "o.pdf", "--dpi", ok, "a.jpg"])).is_ok(),
            "{ok}"
        );
    }
    for bad in ["49.9", "0", "2400.5", "99999", "1e9", "inf"] {
        assert!(error(&["--out", "o.pdf", "--dpi", bad, "a.jpg"]).contains("--dpi"));
    }
}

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
fn a_value_option_refuses_an_empty_value_or_the_next_option() {
    for option in [
        "--out",
        "--reader",
        "--tiebreak",
        "--tiebreak-context",
        "--reader-timeout",
        "--workers",
        "--dpi",
        "--expected",
        "--dump-readings",
        "--engine-dir",
    ] {
        let mut list = vec!["--out", "o.pdf"];
        if option == "--out" {
            list.clear();
        }
        let empty = error(&[&list[..], &[option, "", "a.jpg"]].concat());
        assert!(empty.contains(option), "{option}: {empty}");
        assert!(empty.contains("empty"), "{option}: {empty}");
        let swallowed = error(&[&list[..], &[option, "--strict", "a.jpg"]].concat());
        assert!(swallowed.contains(option), "{option}: {swallowed}");
        assert!(swallowed.contains("--strict"), "{option}: {swallowed}");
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
        block: None,
        started: Duration::ZERO,
        elapsed: Duration::ZERO,
        result,
    };
    let page = |texts: Vec<ReadOutcome>| PreparedPage {
        lines: Vec::new(),
        summary: PageSummary::default(),
        readings: texts,
        ..PreparedPage::default()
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
    assert_eq!(read("page-1-r1-claude_haiku.txt"), "raw **text**");
    assert_eq!(read("page-2-r1-claude_haiku.txt"), "second");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dumped_block_readings_carry_their_block_index() {
    let dir = std::env::temp_dir().join(format!("scand-dump-blocks-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let outcome = |reader: &str, block: Option<usize>, result| ReadOutcome {
        reader: reader.to_owned(),
        block,
        started: Duration::ZERO,
        elapsed: Duration::ZERO,
        result,
    };
    let pages = [PreparedPage {
        lines: Vec::new(),
        summary: PageSummary::default(),
        text: None,
        missed: None,
        readings: vec![
            outcome(
                "lmstudio:paddleocr-vl-1.8",
                Some(0),
                Ok("block zero".to_owned()),
            ),
            outcome(
                "lmstudio:paddleocr-vl-1.8",
                Some(12),
                Ok("block twelve".to_owned()),
            ),
            outcome(
                "lmstudio:paddleocr-vl-1.8",
                Some(3),
                Err(ReadError::Panicked),
            ),
            outcome("lmstudio:ovisocr2-mlx", None, Ok("whole page".to_owned())),
        ],
    }];
    dump_readings(&dir, &pages).unwrap();
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    assert_eq!(
        read("page-1-r1-lmstudio_paddleocr-vl-1.8-block-0.txt"),
        "block zero"
    );
    assert_eq!(
        read("page-1-r1-lmstudio_paddleocr-vl-1.8-block-12.txt"),
        "block twelve"
    );
    assert_eq!(read("page-1-r2-lmstudio_ovisocr2-mlx.txt"), "whole page");
    // The failed block call has no text and no file.
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 3);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a16_dump_files_are_owner_only_in_an_owner_only_directory_and_never_collide() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("scand-dump-private-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let outcome = |reader: &str, text: &str| ReadOutcome {
        reader: reader.to_owned(),
        block: None,
        started: Duration::ZERO,
        elapsed: Duration::ZERO,
        result: Ok(text.to_owned()),
    };
    // Two labels the file name cannot tell apart.
    let pages = [PreparedPage {
        lines: Vec::new(),
        summary: PageSummary::default(),
        text: None,
        missed: None,
        readings: vec![
            outcome("lmstudio:a/b", "first"),
            outcome("lmstudio:a_b", "second"),
        ],
    }];
    dump_readings(&dir, &pages).unwrap();
    let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&dir), 0o700);
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(
        names,
        ["page-1-r1-lmstudio_a_b.txt", "page-1-r2-lmstudio_a_b.txt"]
    );
    for name in &names {
        assert_eq!(mode(&dir.join(name)), 0o600);
    }
    assert_eq!(
        std::fs::read_to_string(dir.join("page-1-r1-lmstudio_a_b.txt")).unwrap(),
        "first"
    );
    // A second dump into the same (now non-empty) directory is refused.
    assert!(dump_readings(&dir, &pages).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_reader_spec_may_carry_a_scope_and_paddleocr_reads_blocks_by_default() {
    let parsed = parse_args(&args(&[
        "--out",
        "o.pdf",
        "--reader",
        "lmstudio:paddleocr-vl-1.8",
        "--reader",
        "lmstudio:ovisocr2-mlx",
        "--reader",
        "block=claude:haiku",
        "--reader",
        "page=openai:http://127.0.0.1:1235/v1#paddleocr-vl-1.8",
        "a.jpg",
    ]))
    .unwrap();
    let scopes: Vec<_> = parsed.readers.iter().map(|r| r.scope()).collect();
    assert_eq!(
        scopes,
        [Scope::Block, Scope::Page, Scope::Block, Scope::Page]
    );
    let names: Vec<&str> = parsed.readers.iter().map(|r| r.name()).collect();
    assert_eq!(
        names,
        [
            "lmstudio:paddleocr-vl-1.8",
            "lmstudio:ovisocr2-mlx",
            "claude:haiku",
            "openai:http://127.0.0.1:1235/v1#paddleocr-vl-1.8"
        ]
    );
}

#[test]
fn a_bad_scope_prefix_is_a_usage_error_naming_the_option() {
    let message = error(&["--out", "o.pdf", "--reader", "line=claude:haiku", "a.jpg"]);
    assert!(message.contains("--reader") && message.contains("line=claude:haiku"));
    assert!(error(&["--out", "o.pdf", "--reader", "block=", "a.jpg"]).contains("--reader"));
}

#[test]
fn the_usage_text_documents_the_scope_prefix() {
    let mut err = Vec::new();
    run(&args(&["a.jpg"]), &mut err);
    let text = String::from_utf8(err).unwrap();
    assert!(text.contains("block="), "{text}");
    assert!(text.contains("page="), "{text}");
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
fn orientation_is_auto_by_default_and_takes_off_or_a_quarter_turn() {
    use crate::orient::{Setting, Turn};
    let parsed = parse_args(&args(&["--out", "o.pdf", "a.jpg"])).unwrap();
    assert_eq!(parsed.orientation, Setting::Auto);
    for (word, setting) in [
        ("auto", Setting::Auto),
        ("off", Setting::Off),
        ("0", Setting::Force(Turn::None)),
        ("90", Setting::Force(Turn::Cw90)),
        ("180", Setting::Force(Turn::Cw180)),
        ("270", Setting::Force(Turn::Cw270)),
    ] {
        let parsed =
            parse_args(&args(&["--out", "o.pdf", "--orientation", word, "a.jpg"])).unwrap();
        assert_eq!(parsed.orientation, setting, "{word}");
    }
    for bad in ["45", "up", "-90"] {
        let message = error(&["--out", "o.pdf", "--orientation", bad, "a.jpg"]);
        assert!(message.contains("--orientation"), "{message}");
    }
}

#[test]
fn recover_missed_is_on_unless_turned_off() {
    let parsed = |flags: &[&str]| {
        let mut all = vec!["--out", "o.pdf"];
        all.extend_from_slice(flags);
        all.push("a.jpg");
        parse_args(&args(&all)).map(|a| a.recover_missed)
    };
    assert_eq!(parsed(&[]), Ok(crate::missed::ON_BY_DEFAULT));
    assert_eq!(parsed(&[]), Ok(true));
    assert_eq!(parsed(&["--recover-missed"]), Ok(true));
    assert_eq!(parsed(&["--no-recover-missed"]), Ok(false));
    assert_eq!(
        parsed(&["--no-recover-missed", "--no-recover-missed"]),
        Ok(false)
    );
    for both in [
        ["--recover-missed", "--no-recover-missed"],
        ["--no-recover-missed", "--recover-missed"],
    ] {
        let message = parsed(&both).err().unwrap();
        assert!(message.contains("cannot be used together"), "{message}");
    }
}

#[test]
fn duplex_pairing_is_off_unless_asked_for_and_bleed_removal_is_the_default() {
    use crate::bleed::Setting;
    let parsed = parse_args(&args(&["--out", "o.pdf", "a.jpg"])).unwrap();
    assert!(!parsed.duplex);
    assert_eq!(parsed.bleed_through, crate::bleed::DEFAULT_SETTING);
    assert_eq!(parsed.bleed_through, Setting::Remove);
    let parsed = parse_args(&args(&[
        "--out",
        "o.pdf",
        "--duplex",
        "--bleed-through",
        "keep",
        "a.jpg",
        "b.jpg",
    ]))
    .unwrap();
    assert!(parsed.duplex);
    assert_eq!(parsed.bleed_through, Setting::Keep);
    let parsed = parse_args(&args(&[
        "--out",
        "o.pdf",
        "--duplex",
        "--bleed-through",
        "remove",
        "a.jpg",
        "b.jpg",
    ]))
    .unwrap();
    assert!(parsed.duplex);
    assert_eq!(parsed.bleed_through, Setting::Remove);
    let message = error(&["--out", "o.pdf", "--bleed-through", "off", "a.jpg"]);
    assert!(message.contains("--bleed-through"), "{message}");
}

#[test]
fn page_geometry_is_off_unless_asked_for() {
    use crate::geometry::StandardSize;
    use crate::scan::job::PageGeometry;
    let parsed = parse_args(&args(&["--out", "o.pdf", "a.jpg"])).unwrap();
    assert_eq!(
        (parsed.page_geometry, parsed.paper_size),
        (PageGeometry::None, StandardSize::Letter)
    );
    let parsed = parse_args(&args(&[
        "--out",
        "o.pdf",
        "--page-geometry",
        "mac",
        "--paper-size",
        "a4",
        "a.jpg",
    ]))
    .unwrap();
    assert_eq!(
        (parsed.page_geometry, parsed.paper_size),
        (PageGeometry::Mac, StandardSize::A4)
    );
    // The scanner's geometry is a scan's, not a folder's.
    for (flag, value) in [("--page-geometry", "scanner"), ("--paper-size", "a3")] {
        let message = error(&["--out", "o.pdf", flag, value, "a.jpg"]);
        assert!(message.contains(flag), "{message}");
    }
}

#[test]
fn page_pictures_are_layered_unless_another_level_is_named() {
    use crate::pageimage::Level;
    let parsed = parse_args(&args(&["--out", "o.pdf", "a.jpg"])).unwrap();
    assert_eq!(parsed.pdf_images, Level::Layered);
    for level in Level::ALL {
        let parsed = parse_args(&args(&[
            "--out",
            "o.pdf",
            "--pdf-images",
            level.name(),
            "a.jpg",
        ]))
        .unwrap();
        assert_eq!(parsed.pdf_images, level);
    }
    let message = error(&["--out", "o.pdf", "--pdf-images", "tiny", "a.jpg"]);
    assert!(message.contains("--pdf-images"), "{message}");
    assert!(
        message.contains("layered, recompressed or original"),
        "{message}"
    );
}

#[test]
fn ink_edges_are_sharp_unless_another_setting_is_named() {
    use crate::pageimage::Edge;
    let parsed = parse_args(&args(&["--out", "o.pdf", "a.jpg"])).unwrap();
    assert_eq!(parsed.pdf_edges, Edge::Stencil);
    for (name, edge) in [
        ("soft", Edge::Soft { bits: 4 }),
        ("soft2", Edge::Soft { bits: 2 }),
        ("sharp", Edge::Stencil),
    ] {
        let parsed = parse_args(&args(&["--out", "o.pdf", "--pdf-edges", name, "a.jpg"])).unwrap();
        assert_eq!(parsed.pdf_edges, edge);
    }
    let message = error(&["--out", "o.pdf", "--pdf-edges", "stencil", "a.jpg"]);
    assert!(message.contains("--pdf-edges"), "{message}");
    assert!(message.contains("sharp, soft or soft2"), "{message}");
    assert!(error(&["--out", "o.pdf", "a.jpg", "--pdf-edges"]).contains("--pdf-edges"));
}

#[test]
fn by_default_there_are_no_tiebreak_tiers_and_the_context_is_the_document() {
    let parsed = parse_args(&args(&["--out", "o.pdf", "a.jpg"])).unwrap();
    assert!(parsed.tiebreaks.is_empty());
    assert_eq!(parsed.tiebreak_context, Context::Document);
    assert!(
        !parsed.tiebreak_omissions,
        "lone omissions are off by default"
    );
    let on = parse_args(&args(&["--out", "o.pdf", "--tiebreak-omissions", "a.jpg"])).unwrap();
    assert!(on.tiebreak_omissions);
}

#[test]
fn tiebreak_tiers_are_kept_in_the_order_given() {
    let parsed = parse_args(&args(&[
        "--out",
        "o.pdf",
        "--tiebreak",
        "claude:haiku",
        "--tiebreak",
        "openai:http://127.0.0.1:9/v1#big",
        "--tiebreak",
        "lmstudio:qwen",
        "--tiebreak-context",
        "paragraph",
        "a.jpg",
    ]))
    .unwrap();
    let names: Vec<&str> = parsed.tiebreaks.iter().map(|r| r.name()).collect();
    assert_eq!(
        names,
        [
            "claude:haiku",
            "openai:http://127.0.0.1:9/v1#big",
            "lmstudio:qwen"
        ]
    );
    assert_eq!(parsed.tiebreak_context, Context::Paragraph);
}

#[test]
fn each_context_level_is_accepted_and_anything_else_is_a_usage_error() {
    for (word, level) in [
        ("document", Context::Document),
        ("paragraph", Context::Paragraph),
        ("none", Context::None),
    ] {
        let parsed = parse_args(&args(&[
            "--out",
            "o.pdf",
            "--tiebreak-context",
            word,
            "a.jpg",
        ]))
        .unwrap();
        assert_eq!(parsed.tiebreak_context, level);
    }
    let message = error(&["--out", "o.pdf", "--tiebreak-context", "page", "a.jpg"]);
    assert!(message.contains("--tiebreak-context"), "{message}");
    assert!(message.contains("document, paragraph or none"), "{message}");
    assert!(
        error(&["--out", "o.pdf", "a.jpg", "--tiebreak-context"]).contains("--tiebreak-context")
    );
    assert!(error(&["--out", "o.pdf", "a.jpg", "--tiebreak"]).contains("--tiebreak"));
}

#[test]
fn a_tiebreak_spec_takes_no_scope_prefix_and_must_be_a_known_kind() {
    for bad in ["page=claude:haiku", "block=claude:haiku"] {
        let message = error(&["--out", "o.pdf", "--tiebreak", bad, "a.jpg"]);
        assert!(message.contains("--tiebreak"), "{message}");
        assert!(message.contains("scope"), "{message}");
    }
    let message = error(&["--out", "o.pdf", "--tiebreak", "nonsense", "a.jpg"]);
    assert!(
        message.contains("--tiebreak") && message.contains("nonsense"),
        "{message}"
    );
    assert!(error(&["--out", "o.pdf", "--tiebreak", "claude:", "a.jpg"]).contains("--tiebreak"));
}

#[test]
fn a_tiebreak_tier_may_not_repeat() {
    let message = error(&[
        "--out",
        "o.pdf",
        "--tiebreak",
        "claude:haiku",
        "--tiebreak",
        "claude:haiku",
        "a.jpg",
    ]);
    assert!(message.contains("--tiebreak"), "{message}");
}

#[test]
fn a_tiebreak_on_another_host_needs_the_remote_opt_in_like_a_reader() {
    let spec = "openai:http://api.example.com/v1#big";
    let message = error(&["--out", "o.pdf", "--tiebreak", spec, "a.jpg"]);
    assert!(message.contains("--tiebreak"), "{message}");
    assert!(message.contains("api.example.com"), "{message}");
    // The opt-in may come after the spec, as for readers.
    let parsed = parse_args(&args(&[
        "--out",
        "o.pdf",
        "--tiebreak",
        spec,
        "--allow-remote-readers",
        "a.jpg",
    ]))
    .unwrap();
    assert_eq!(parsed.tiebreaks.len(), 1);
    // A Claude tier is the child-process backend and needs no opt-in.
    assert!(
        parse_args(&args(&[
            "--out",
            "o.pdf",
            "--tiebreak",
            "claude:haiku",
            "a.jpg"
        ]))
        .is_ok()
    );
}

#[test]
fn the_usage_text_documents_the_tiebreak_options() {
    let mut err = Vec::new();
    run(&args(&["a.jpg"]), &mut err);
    let text = String::from_utf8(err).unwrap();
    assert!(text.contains("--tiebreak SPEC"), "{text}");
    assert!(text.contains("--tiebreak-context"), "{text}");
    assert!(text.contains("--tiebreak-omissions"), "{text}");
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
    // Without the Vision self-check (which needs a working Vision), and with
    // a recognizer that counts its calls: none is made.
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let recognize = |images: &[Vec<u8>]| {
        calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        images
            .iter()
            .map(|_| Err(crate::vision::VisionError::Request("never".into())))
            .collect()
    };
    let status = run_with(
        &[
            OsString::from("--out"),
            out.clone().into_os_string(),
            missing.clone().into_os_string(),
        ],
        &mut err,
        &recognize,
    );
    assert_eq!(status, 1);
    let text = String::from_utf8(err).unwrap();
    assert!(text.contains("scand-cli-test-no-such-page.jpg"), "{text}");
    assert!(!out.exists(), "no output file for a failed run");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[test]
fn the_self_check_lines_go_out_prefixed_as_soon_as_each_is_complete() {
    use std::io::Write;
    let mut out = Vec::new();
    {
        let mut p = super::Prefixed {
            prefix: "scand process: ".to_owned(),
            out: &mut out,
            partial: Vec::new(),
        };
        write!(p, "one\ntw").unwrap();
        writeln!(p, "o").unwrap();
        write!(p, "three").unwrap();
    }
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "scand process: one\nscand process: two\nscand process: three\n"
    );
}

#[test]
fn a_picture_the_writer_refused_is_said_with_its_page_and_counted() {
    use crate::pageimage::{Image, Stored};
    use crate::pdf::PageReport;
    let report = |picture_replaced| PageReport {
        width_pt: 1.0,
        height_pt: 1.0,
        lines_written: 0,
        lines_skipped: 0,
        words_written: 0,
        words_skipped: 0,
        added_written: 0,
        picture_replaced,
    };
    let picture = Stored::Recompressed(Image {
        bytes: Vec::new(),
        width: 1,
        height: 1,
        grey: true,
        codec: crate::pageimage::Codec::Jpeg,
    });
    let mut err = Vec::new();
    say_replaced_pictures(
        &[report(false), report(true)],
        &[Stored::Original, picture.clone()],
        std::path::Path::new("OUT.pdf"),
        &mut err,
    );
    assert_eq!(
        String::from_utf8(err).unwrap(),
        "OUT.pdf: page 2: the PDF writer refused the recompressed picture; wrote the scan as \
         received\npage pictures: 1 refused by the PDF writer and written as the scan\n"
    );
    // A page stored as received whose placement was refused: the rendered
    // page was written, and that is said.
    let mut err = Vec::new();
    say_replaced_pictures(
        &[report(true)],
        &[Stored::Original],
        std::path::Path::new("OUT.pdf"),
        &mut err,
    );
    assert_eq!(
        String::from_utf8(err).unwrap(),
        "OUT.pdf: page 1: the PDF writer refused the placement of the scanner's JPEG; wrote \
         the rendered page\npage pictures: 1 refused by the PDF writer and written as the scan\n"
    );
    // Nothing refused: nothing said.
    let mut err = Vec::new();
    say_replaced_pictures(
        &[report(false)],
        &[picture],
        std::path::Path::new("OUT.pdf"),
        &mut err,
    );
    assert!(err.is_empty());
}

#[test]
fn a_cleaned_pages_picture_is_what_its_re_encoded_pictures_must_beat_and_covers_its_page() {
    use crate::pipeline::Original;
    let jpeg = |w: u32, h: u32, quality: f64| {
        crate::imageio::jpeg_of_pixels(&vec![180; (w * h * 4) as usize], w, h, 4, quality).unwrap()
    };
    // The page the readers read (and the re-encoded pictures are made
    // from) at the reading quality; its picture smaller.
    let (read, picture) = (jpeg(64, 48, 0.95), jpeg(64, 48, 0.4));
    let original = Original::page_picture(picture.clone()).expect("a JPEG");
    assert_eq!(original.jpeg, picture);
    assert_eq!(
        (original.placement.width, original.placement.height),
        (64, 48)
    );
    assert_eq!(
        original.placement.to_page,
        crate::geometry::Affine::IDENTITY
    );
    assert!(Original::page_picture(b"not a jpeg".to_vec()).is_none());
    let plain = jpeg(32, 32, 0.9);
    let images = vec![read, plain.clone()];
    assert_eq!(
        super::received_bytes(&images, &[Some(original), None]),
        vec![picture.len(), plain.len()]
    );
    // No page with a JPEG of its own as received: each page's own size.
    assert!(super::received_bytes(&images, &[]).is_empty());
}
