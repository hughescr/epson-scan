//! `scand scan`'s command line (no filesystem, no scanner), then the whole
//! command in `run`.

use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Duration;

use super::{Args, DEFAULT_DPI, DEFAULT_PORT, parse_args};
use crate::geometry::StandardSize;
use crate::namegen::{NameContext, NameModel};
use crate::pipeline::DEFAULT_WORKERS;
use crate::scan::acquire::RequestExtras;
use crate::scan::job::{BlankCheck, OnFailure, PageGeometry};
use crate::tiebreak::Context;

mod run;

fn os(list: &[&str]) -> Vec<OsString> {
    list.iter().map(OsString::from).collect()
}

fn parse(list: &[&str]) -> Result<Args, String> {
    parse_args(&os(list))
}

fn error(list: &[&str]) -> String {
    match parse(list) {
        Err(message) => message,
        Ok(_) => panic!("{list:?} should be rejected"),
    }
}

#[test]
fn the_host_alone_gets_every_default() {
    let a = parse(&["192.0.2.10"]).unwrap();
    assert_eq!(a.host, "192.0.2.10");
    assert_eq!(a.port, DEFAULT_PORT);
    assert_eq!(DEFAULT_PORT, 1865);
    assert_eq!(a.dpi, DEFAULT_DPI);
    assert_eq!(DEFAULT_DPI, 300);
    assert_eq!(a.out_dir, None);
    assert_eq!(a.spool_dir, None);
    assert_eq!(a.name, None);
    assert_eq!(a.record, None);
    assert!(!a.keep_spool);
    assert_eq!(a.on_failure, OnFailure::PublishPartial);
    assert_eq!(a.blank_check, BlankCheck::ShowThrough);
    assert!((a.blank_threshold - crate::blank::MAX_DARK_FRACTION).abs() < f64::EPSILON);
    assert!(a.readers.is_empty() && a.tiebreaks.is_empty());
    assert_eq!(a.workers, DEFAULT_WORKERS);
    assert_eq!(a.reader_timeout, crate::reader::DEFAULT_TIMEOUT);
    assert!(!a.allow_remote_readers && !a.show_text && !a.strict);
    assert_eq!(a.tiebreak_context, Context::default());
    assert!(!a.tiebreak_omissions, "lone omissions are off by default");
    assert_eq!(a.orientation, crate::orient::Setting::Auto);
    assert!(a.recover_missed, "the missed-words stage is on by default");
    assert_eq!(a.page_geometry, PageGeometry::Mac);
    assert_eq!(a.paper_size, StandardSize::Letter);
    assert_eq!(a.scanner_jpeg_quality, 50);
}

#[test]
fn the_scanner_jpeg_quality_is_a_whole_number_from_1_to_100() {
    for (given, want) in [("1", 1), ("80", 80), ("095", 95), ("100", 100)] {
        let a = parse(&["h", "--scanner-jpeg-quality", given]).unwrap();
        assert_eq!(a.scanner_jpeg_quality, want, "{given}");
    }
    for bad in ["0", "101", "-5", "80.5", "x", "65536", "1e2", " 80"] {
        let message = error(&["h", "--scanner-jpeg-quality", bad]);
        assert!(
            message.contains("--scanner-jpeg-quality"),
            "{bad}: {message}"
        );
        assert!(message.contains("1 to 100"), "{bad}: {message}");
    }
    assert!(error(&["h", "--scanner-jpeg-quality"]).contains("--scanner-jpeg-quality"));
    let twice = error(&[
        "h",
        "--scanner-jpeg-quality",
        "80",
        "--scanner-jpeg-quality",
        "70",
    ]);
    assert!(twice.contains("given twice"), "{twice}");
}

#[test]
fn the_diagnostic_request_flags_default_to_nothing_extra() {
    let a = parse(&["h"]).unwrap();
    assert_eq!(a.scanner_extras, RequestExtras::default());
    assert_eq!(a.scanner_idle_poll, Duration::ZERO);
}

#[test]
fn the_diagnostic_request_flags_are_checked_and_kept() {
    let a = parse(&[
        "h",
        "--scanner-adf-flag",
        "PEDT",
        "--scanner-adf-flag",
        "LDF ",
        "--scanner-para-extra",
        "#PAGd000#LAMOFF ",
        "--scanner-idle-poll-ms",
        "0",
    ])
    .unwrap();
    assert_eq!(a.scanner_extras.adf_flags, [*b"PEDT", *b"LDF "]);
    assert_eq!(a.scanner_extras.para_extra, b"#PAGd000#LAMOFF ");
    assert_eq!(a.scanner_idle_poll, Duration::ZERO);
    for (flag, value, says) in [
        ("--scanner-adf-flag", "LDF", "pad with spaces"),
        ("--scanner-adf-flag", "CRP ", "already set"),
        ("--scanner-adf-flag", "h008", "uppercase letter"),
        ("--scanner-adf-flag", "i000", "uppercase letter"),
        ("--scanner-para-extra", "#PAGd00", "does not decode"),
        ("--scanner-para-extra", "#FOOh008#PAGd000", "blob"),
        ("--scanner-para-extra", "PAGd000", "start with '#'"),
        ("--scanner-para-extra", "#JPGd080", "already sets"),
        ("--scanner-idle-poll-ms", "1001", "from 0 to 1000"),
        ("--scanner-idle-poll-ms", "-1", "--scanner-idle-poll-ms"),
    ] {
        let message = error(&["h", flag, value]);
        assert!(message.contains(says), "{flag} {value:?}: {message}");
    }
    let twice = error(&[
        "h",
        "--scanner-adf-flag",
        "LDF ",
        "--scanner-adf-flag",
        "LDF ",
    ]);
    assert!(twice.contains("twice"), "{twice}");
    for (flag, value) in [
        ("--page-geometry", "none"),
        ("--paper-size", "a4"),
        ("--scanner-para-extra", "#PAGd000"),
        ("--scanner-idle-poll-ms", "0"),
    ] {
        let message = error(&["h", flag, value, flag, value]);
        assert!(message.contains("given twice"), "{flag}: {message}");
    }
}

#[test]
fn the_page_geometry_and_paper_size_flags_are_checked_and_kept() {
    for (geometry, paper, want) in [
        ("mac", "a4", (PageGeometry::Mac, StandardSize::A4)),
        (
            "scanner",
            "letter",
            (PageGeometry::Scanner, StandardSize::Letter),
        ),
        ("none", "legal", (PageGeometry::None, StandardSize::Legal)),
    ] {
        let a = parse(&["h", "--page-geometry", geometry, "--paper-size", paper]).unwrap();
        assert_eq!((a.page_geometry, a.paper_size), want);
    }
    for (flag, value) in [("--page-geometry", "auto"), ("--paper-size", "a3")] {
        let message = error(&["h", flag, value]);
        assert!(message.contains(flag), "{flag} {value}: {message}");
    }
    // There are no separate deskew, crop or length flags: unknown options.
    for old in [
        "--no-scanner-deskew",
        "--no-scanner-crop",
        "--scanner-scan-length",
    ] {
        assert!(error(&["h", old]).contains("unknown option"), "{old}");
    }
}

#[test]
fn recover_missed_is_on_unless_turned_off() {
    assert_eq!(
        parse(&["h"]).unwrap().recover_missed,
        crate::missed::ON_BY_DEFAULT
    );
    assert!(parse(&["h", "--recover-missed"]).unwrap().recover_missed);
    assert!(!parse(&["h", "--no-recover-missed"]).unwrap().recover_missed);
    assert!(
        error(&["h", "--recover-missed", "--no-recover-missed"])
            .contains("cannot be used together")
    );
}

#[test]
fn page_pictures_are_layered_unless_another_level_is_named_once() {
    use crate::pageimage::Level;
    assert_eq!(parse(&["h"]).unwrap().pdf_images, Level::Layered);
    for level in Level::ALL {
        assert_eq!(
            parse(&["h", "--pdf-images", level.name()])
                .unwrap()
                .pdf_images,
            level
        );
    }
    assert!(error(&["h", "--pdf-images", "jbig2"]).contains("--pdf-images"));
    assert!(
        error(&["h", "--pdf-images", "original", "--pdf-images", "layered"])
            .contains("--pdf-images")
    );
}

#[test]
fn ink_edges_are_sharp_unless_another_setting_is_named_once() {
    use crate::pageimage::Edge;
    assert_eq!(parse(&["h"]).unwrap().pdf_edges, Edge::Stencil);
    for edge in Edge::ALL {
        let parsed = parse(&["h", "--pdf-edges", edge.name()]).unwrap();
        assert_eq!(parsed.pdf_edges, edge);
        // It reaches the job.
        assert_eq!(
            super::job_settings(&parsed, std::path::Path::new("out")).pdf_edges,
            edge
        );
    }
    assert!(error(&["h", "--pdf-edges", "blurry"]).contains("--pdf-edges"));
    assert!(error(&["h", "--pdf-edges", "soft", "--pdf-edges", "sharp"]).contains("--pdf-edges"));
}

#[test]
fn bleed_removal_is_on_unless_turned_off() {
    use crate::bleed::Setting;
    assert_eq!(
        parse(&["h"]).unwrap().bleed_through,
        crate::bleed::DEFAULT_SETTING
    );
    assert_eq!(parse(&["h"]).unwrap().bleed_through, Setting::Remove);
    assert_eq!(
        parse(&["h", "--bleed-through", "keep"])
            .unwrap()
            .bleed_through,
        Setting::Keep
    );
    assert_eq!(
        parse(&["h", "--bleed-through", "remove"])
            .unwrap()
            .bleed_through,
        Setting::Remove
    );
    assert!(error(&["h", "--bleed-through", "no"]).contains("--bleed-through"));
    assert!(
        error(&["h", "--bleed-through", "keep", "--bleed-through", "remove"])
            .contains("--bleed-through")
    );
}

#[test]
fn orientation_is_given_once_as_auto_off_or_a_quarter_turn() {
    use crate::orient::{Setting, Turn};
    let a = parse(&["h", "--orientation", "off"]).unwrap();
    assert_eq!(a.orientation, Setting::Off);
    let a = parse(&["h", "--orientation", "90"]).unwrap();
    assert_eq!(a.orientation, Setting::Force(Turn::Cw90));
    assert!(error(&["h", "--orientation", "45"]).contains("--orientation"));
    assert!(
        error(&["h", "--orientation", "off", "--orientation", "auto"]).contains("--orientation")
    );
}

#[test]
fn a_full_command_line_parses() {
    let a = parse(&[
        "scanner.local",
        "--port",
        "1866",
        "--dpi",
        "600",
        "--out-dir",
        "/out",
        "--spool-dir",
        "/spool",
        "--name",
        "Tax 2026",
        "--record",
        "t.transcript",
        "--keep-spool",
        "--on-failure",
        "keep-spool",
        "--blank-threshold",
        "0.0005",
        "--blank-check",
        "pixels",
        "--reader",
        "claude:haiku",
        "--reader",
        "lmstudio:paddleocr-vl-1.8",
        "--workers",
        "3",
        "--reader-timeout",
        "60",
        "--show-text",
        "--strict",
        "--tiebreak",
        "claude:sonnet",
        "--tiebreak-context",
        "paragraph",
        "--tiebreak-omissions",
    ])
    .unwrap();
    assert_eq!(a.host, "scanner.local");
    assert_eq!(a.port, 1866);
    assert_eq!(a.dpi, 600);
    assert_eq!(a.out_dir, Some(PathBuf::from("/out")));
    assert_eq!(a.spool_dir, Some(PathBuf::from("/spool")));
    assert_eq!(a.name.as_deref(), Some("Tax 2026"));
    assert_eq!(a.record, Some(PathBuf::from("t.transcript")));
    assert!(a.keep_spool);
    assert_eq!(a.on_failure, OnFailure::KeepSpool);
    assert!((a.blank_threshold - 0.0005).abs() < f64::EPSILON);
    assert_eq!(a.blank_check, BlankCheck::Pixels);
    let names: Vec<&str> = a.readers.iter().map(|r| r.name()).collect();
    assert_eq!(names, ["claude:haiku", "lmstudio:paddleocr-vl-1.8"]);
    assert_eq!(a.workers, 3);
    assert_eq!(a.reader_timeout, Duration::from_secs(60));
    assert!(a.show_text && a.strict);
    assert_eq!(a.tiebreaks.len(), 1);
    assert_eq!(a.tiebreak_context, Context::Paragraph);
    assert!(a.tiebreak_omissions);
}

#[test]
fn options_may_come_before_or_after_the_host() {
    let a = parse(&["--dpi", "200", "host", "--keep-spool"]).unwrap();
    assert_eq!((a.host.as_str(), a.dpi, a.keep_spool), ("host", 200, true));
}

#[test]
fn exactly_one_host_is_required() {
    assert!(error(&[]).contains("host"));
    assert!(error(&["a", "b"]).contains("host"));
    assert!(error(&["--keep-spool"]).contains("host"));
    assert!(error(&[""]).contains("host"));
}

#[test]
fn a_host_that_is_not_utf8_is_refused() {
    use std::os::unix::ffi::OsStringExt;
    let args = [OsString::from_vec(vec![0x66, 0xff, 0x6f])];
    let message = parse_args(&args).err().expect("refused");
    assert!(message.contains("UTF-8"), "{message}");
}

#[test]
fn the_dpi_is_one_the_feeder_lists() {
    for ok in ["200", "300", "600"] {
        assert_eq!(
            parse(&["h", "--dpi", ok]).unwrap().dpi,
            ok.parse::<u32>().unwrap()
        );
    }
    for bad in ["0", "50", "150", "301", "1200", "-300", "300.5", "x", "1e2"] {
        let message = error(&["h", "--dpi", bad]);
        assert!(message.contains("--dpi"), "{bad}: {message}");
        assert!(message.contains("200, 300, 600"), "{bad}: {message}");
    }
    assert!(error(&["h", "--dpi"]).contains("--dpi"));
    // An empty value is refused before it is parsed.
    let empty = error(&["h", "--dpi", ""]);
    assert!(
        empty.contains("--dpi") && empty.contains("empty"),
        "{empty}"
    );
}

#[test]
fn a_value_option_refuses_an_empty_value_or_the_next_option() {
    for option in [
        "--port",
        "--dpi",
        "--scanner-jpeg-quality",
        "--out-dir",
        "--spool-dir",
        "--name",
        "--record",
        "--on-failure",
        "--blank-threshold",
        "--engine-dir",
        "--name-model",
        "--reader",
    ] {
        let empty = error(&["h", option, ""]);
        assert!(empty.contains(option), "{option}: {empty}");
        assert!(empty.contains("empty"), "{option}: {empty}");
        // The value was left out, so the next option would be taken as it.
        let swallowed = error(&["h", option, "--keep-spool"]);
        assert!(swallowed.contains(option), "{option}: {swallowed}");
        assert!(swallowed.contains("--keep-spool"), "{option}: {swallowed}");
    }
}

#[test]
fn the_port_is_1_to_65535() {
    assert_eq!(parse(&["h", "--port", "1"]).unwrap().port, 1);
    assert_eq!(parse(&["h", "--port", "65535"]).unwrap().port, 65535);
    for bad in ["0", "65536", "-1", "x", "", "18.65"] {
        assert!(error(&["h", "--port", bad]).contains("--port"), "{bad}");
    }
    assert!(error(&["h", "--port"]).contains("--port"));
}

#[test]
fn the_blank_threshold_is_a_fraction_up_to_five_percent() {
    for ok in ["0", "0.0001", "0.05", "1e-5"] {
        assert!(parse(&["h", "--blank-threshold", ok]).is_ok(), "{ok}");
    }
    for bad in ["-0.1", "0.06", "1", "nan", "inf", "x", ""] {
        let message = error(&["h", "--blank-threshold", bad]);
        assert!(message.contains("--blank-threshold"), "{bad}: {message}");
    }
}

#[test]
fn blank_check_and_on_failure_take_their_words_only() {
    assert_eq!(
        parse(&["h", "--blank-check", "ocr"]).unwrap().blank_check,
        BlankCheck::Ocr
    );
    assert_eq!(
        parse(&["h", "--blank-check", "pixels"])
            .unwrap()
            .blank_check,
        BlankCheck::Pixels
    );
    assert_eq!(
        parse(&["h", "--blank-check", "show-through"])
            .unwrap()
            .blank_check,
        BlankCheck::ShowThrough
    );
    assert!(error(&["h", "--blank-check", "vision"]).contains("ocr, pixels or show-through"));
    // These are not modes: unknown values like any other.
    for removed in ["show-through-strict", "show-through-reread"] {
        let message = error(&["h", "--blank-check", removed]);
        assert!(
            message.contains("ocr, pixels or show-through") && message.contains(removed),
            "{message}"
        );
    }
    assert_eq!(
        parse(&["h", "--on-failure", "publish-partial"])
            .unwrap()
            .on_failure,
        OnFailure::PublishPartial
    );
    assert!(error(&["h", "--on-failure", "delete"]).contains("--on-failure"));
}

#[test]
fn the_name_is_validated_at_parse_time() {
    assert_eq!(
        parse(&["h", "--name", "Tax 2026.pdf"])
            .unwrap()
            .name
            .as_deref(),
        Some("Tax 2026")
    );
    for bad in ["a/b", "a:b", "", ".hidden", "a\nb"] {
        let message = error(&["h", "--name", bad]);
        assert!(message.contains("--name"), "{bad:?}: {message}");
    }
}

#[test]
fn the_reader_options_are_those_of_process() {
    // Strict reader addresses: a remote host needs the opt-in.
    let spec = "openai:http://10.0.0.5:8080/v1#m";
    assert!(parse(&["h", "--reader", spec]).is_err());
    parse(&["h", "--allow-remote-readers", "--reader", spec]).unwrap();
    parse(&["h", "--reader", spec, "--allow-remote-readers"]).unwrap();
    // The same reader twice is rejected.
    assert!(
        error(&["h", "--reader", "claude:haiku", "--reader", "claude:haiku"]).contains("--reader")
    );
    for ok in ["5", "1800"] {
        assert!(parse(&["h", "--reader-timeout", ok]).is_ok());
    }
    for bad in ["4", "1801", "x"] {
        assert!(error(&["h", "--reader-timeout", bad]).contains("--reader-timeout"));
    }
    assert!(error(&["h", "--workers", "0"]).contains("--workers"));
    assert!(error(&["h", "--tiebreak", "page=claude:haiku"]).contains("--tiebreak"));
    assert!(error(&["h", "--tiebreak-context", "all"]).contains("--tiebreak-context"));
}

#[test]
fn unknown_options_and_missing_values_are_refused() {
    assert!(error(&["h", "--bogus"]).contains("--bogus"));
    assert!(error(&["h", "--out-dir"]).contains("--out-dir"));
    assert!(error(&["h", "--record"]).contains("--record"));
    assert!(error(&["h", "--spool-dir"]).contains("--spool-dir"));
    assert!(error(&["h", "--name"]).contains("--name"));
    // A page image from `process` is not an argument here.
    assert!(error(&["h", "a.jpg"]).contains("host"));
}

#[test]
fn a_repeated_single_value_option_is_refused() {
    assert!(error(&["h", "--record", "a", "--record", "b"]).contains("--record"));
    assert!(error(&["h", "--out-dir", "a", "--out-dir", "b"]).contains("--out-dir"));
    assert!(
        error(&[
            "h",
            "--name-model",
            "claude:haiku",
            "--name-model",
            "claude:haiku"
        ])
        .contains("--name-model")
    );
    assert!(
        error(&["h", "--name-context", "none", "--name-context", "none"])
            .contains("--name-context")
    );
    assert!(error(&["h", "--name-timeout", "9", "--name-timeout", "9"]).contains("--name-timeout"));
}

#[test]
fn the_name_model_is_apple_by_default_and_none_turns_it_off() {
    let a = parse(&["h"]).unwrap();
    assert_eq!(a.name_model.as_ref().map(NameModel::label), Some("apple"));
    let off = parse(&["h", "--name-model", "none"]).unwrap();
    assert!(off.name_model.is_none());
    assert_eq!(a.name_context, NameContext::FirstPage);
    assert_eq!(a.name_timeout, Duration::from_secs(15));
    let reader = parse(&["h", "--name-model", "claude:haiku"]).unwrap();
    assert_eq!(reader.name_timeout, Duration::from_secs(30));
}

#[test]
fn the_name_options_parse() {
    let a = parse(&[
        "h",
        "--name-model",
        "claude:haiku",
        "--name-timeout",
        "60",
        "--name",
        "Mine",
    ])
    .unwrap();
    assert_eq!(
        a.name_model.as_ref().map(NameModel::label),
        Some("claude:haiku")
    );
    assert_eq!(a.name_context, NameContext::FirstPage);
    assert_eq!(a.name_timeout, Duration::from_secs(60));
    // An explicit name wins at run time; both may be given.
    assert_eq!(a.name.as_deref(), Some("Mine"));
    let a = parse(&["h", "--name-model", "lmstudio:some-model"]).unwrap();
    assert_eq!(
        a.name_model.as_ref().map(NameModel::label),
        Some("lmstudio:some-model")
    );
}

#[test]
fn name_context_none_turns_the_model_off() {
    let a = parse(&[
        "h",
        "--name-model",
        "claude:haiku",
        "--name-context",
        "none",
    ])
    .unwrap();
    assert!(a.name_model.is_none());
    assert_eq!(a.name_context, NameContext::None);
    // The spec is still checked.
    assert!(
        error(&["h", "--name-model", "bogus:x", "--name-context", "none"]).contains("--name-model")
    );
}

#[test]
fn name_input_chooses_what_the_apple_models_requests_carry() {
    use crate::namegen::{InputMode, NameInput};
    // By default the picture goes with the naming request, and the
    // shortening request is sent the text alone.
    let image = Some(NameInput {
        naming: InputMode::ImageText,
        shortening: InputMode::Text,
    });
    let a = parse(&["h"]).unwrap();
    assert_eq!(a.name_model.as_ref().map(NameModel::input), image);
    assert_eq!(image, Some(NameInput::default()));
    let a = parse(&["h", "--name-input", "image+text"]).unwrap();
    assert_eq!(a.name_model.as_ref().map(NameModel::input), image);
    let a = parse(&["h", "--name-input", "text"]).unwrap();
    assert_eq!(
        a.name_model.as_ref().map(NameModel::input),
        Some(NameInput::both(InputMode::Text))
    );
    assert!(error(&["h", "--name-input", "image"]).contains("--name-input"));
    assert!(error(&["h", "--name-input", "text", "--name-input", "text"]).contains("--name-input"));
}

#[test]
fn the_name_options_are_checked() {
    assert!(error(&["h", "--name-context", "all"]).contains("--name-context"));
    for bad in ["4", "301", "x", "-3"] {
        assert!(
            error(&["h", "--name-timeout", bad]).contains("--name-timeout"),
            "{bad}"
        );
    }
    assert!(error(&["h", "--name-model", "bogus:x"]).contains("--name-model"));
    assert!(error(&["h", "--name-model", "claude:"]).contains("--name-model"));
    assert!(error(&["h", "--name-model"]).contains("--name-model"));
}

#[test]
fn the_name_model_obeys_the_remote_reader_rule() {
    let remote = "openai:http://example.com:1234/v1#some-model";
    assert!(error(&["h", "--name-model", remote]).contains("--allow-remote-readers"));
    let a = parse(&["h", "--name-model", remote, "--allow-remote-readers"]).unwrap();
    assert!(a.name_model.is_some());
    assert!(
        parse(&["h", "--name-model", "openai:http://127.0.0.1:8080/v1#m"])
            .unwrap()
            .name_model
            .is_some()
    );
}
