//! Configuration: defaults, the file, flag overrides, unknown keys, bad
//! values, and the printed form.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::{Config, ConfigError, DaemonArgs, Raw, load, parse_flags};
use crate::geometry::StandardSize;
use crate::namegen::NameContext;
use crate::notify::NotifyMode;
use crate::scan::job::{BlankCheck, OnFailure, PageGeometry};
use crate::testdir::Scratch;
use crate::tiebreak::Context;

fn os(args: &[&str]) -> Vec<OsString> {
    args.iter().map(OsString::from).collect()
}

fn flags(args: &[&str]) -> DaemonArgs {
    parse_flags(&os(args)).unwrap_or_else(|e| panic!("{e}: {args:?}"))
}

fn flag_error(args: &[&str]) -> String {
    match parse_flags(&os(args)) {
        Err(ConfigError::Flag(why)) => why,
        other => panic!("expected a flag error for {args:?}, got {other:?}"),
    }
}

fn home(dir: &Scratch) -> PathBuf {
    let home = dir.path("home");
    fs::create_dir_all(home.join("Library/Application Support/scand")).unwrap();
    home
}

fn write_config(home: &Path, text: &str) {
    fs::write(home.join(super::CONFIG_RELATIVE), text).unwrap();
}

#[test]
fn the_missed_words_stage_is_on_unless_the_file_or_a_flag_turns_it_off() {
    let dir = Scratch::new("cfg-recover");
    let home = home(&dir);
    let recover = |args: &[&str]| {
        load(&flags(args), Some(&home))
            .unwrap()
            .job_settings()
            .unwrap()
            .recover_missed
    };
    // No file: on.
    assert!(recover(&[]));
    assert!(!recover(&["--no-recover-missed"]));
    write_config(&home, r#"{"recover_missed": false}"#);
    assert!(!recover(&[]));
    // A flag overrides the file.
    assert!(recover(&["--recover-missed"]));
    write_config(&home, r#"{"recover_missed": true}"#);
    assert!(!recover(&["--no-recover-missed"]));
    assert_eq!(
        flags(&["--no-recover-missed"]).flags.recover_missed,
        Some(false)
    );
    assert!(
        flag_error(&["--recover-missed", "--no-recover-missed"]).contains("--no-recover-missed")
    );
}

#[test]
fn a_config_file_that_is_not_trusted_is_refused_not_read() {
    use std::os::unix::fs::PermissionsExt;
    let dir = Scratch::new("cfg-trust");
    let home = home(&dir);
    let file = home.join(super::CONFIG_RELATIVE);
    let untrusted = |home: &Path| match load(&flags(&[]), Some(home)) {
        Err(ConfigError::Untrusted { .. }) => {}
        other => panic!("expected a refusal, got {other:?}"),
    };
    write_config(&home, r#"{"dpi": 600}"#);
    assert_eq!(load(&flags(&[]), Some(&home)).unwrap().dpi, 600);

    // Writable by group or others.
    fs::set_permissions(&file, fs::Permissions::from_mode(0o666)).unwrap();
    untrusted(&home);
    fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
    // Its directory writable by others.
    let parent = file.parent().unwrap();
    fs::set_permissions(parent, fs::Permissions::from_mode(0o777)).unwrap();
    untrusted(&home);
    fs::set_permissions(parent, fs::Permissions::from_mode(0o700)).unwrap();
    // Reached through a symlink (dangling or not).
    let real = dir.path("real.json");
    fs::rename(&file, &real).unwrap();
    std::os::unix::fs::symlink(&real, &file).unwrap();
    untrusted(&home);
    fs::remove_file(&file).unwrap();
    std::os::unix::fs::symlink(dir.path("missing.json"), &file).unwrap();
    untrusted(&home);
    fs::remove_file(&file).unwrap();
    // Not a regular file.
    fs::create_dir(&file).unwrap();
    untrusted(&home);
    fs::remove_dir(&file).unwrap();
    // Too large.
    let big = format!("{{\"dpi\": 600{}}}", " ".repeat(256 * 1024));
    write_config(&home, &big);
    untrusted(&home);
    // A named file is checked the same way.
    let named = dir.path("named.json");
    fs::write(&named, "{}").unwrap();
    fs::set_permissions(&named, fs::Permissions::from_mode(0o622)).unwrap();
    assert!(matches!(
        load(&flags(&["--config", named.to_str().unwrap()]), Some(&home)),
        Err(ConfigError::Untrusted { .. })
    ));
    // Owned by another user: checked as a uid that is not this one.
    write_config(&home, "{}");
    let other = crate::publish::current_uid() + 1;
    assert!(matches!(
        super::load_as(&flags(&[]), Some(&home), other),
        Err(ConfigError::Untrusted { .. })
    ));
}

fn value_error(text: &str) -> (String, String) {
    let dir = Scratch::new("cfg-bad");
    let home = home(&dir);
    write_config(&home, text);
    match load(&flags(&[]), Some(&home)) {
        Err(ConfigError::Value { key, why }) => (key, why),
        other => panic!("expected a value error for {text}, got {other:?}"),
    }
}

#[test]
fn a_blank_check_that_is_not_ocr_pixels_or_show_through_is_an_unknown_value() {
    // In the file and on the command line alike; the removed
    // `show-through-strict` and `show-through-reread` are such words.
    for word in ["show-through-strict", "show-through-reread", "eyes"] {
        let (key, why) = value_error(&format!(r#"{{"blank_check": "{word}"}}"#));
        assert_eq!(key, "blank_check");
        assert!(
            why.contains(r#"must be "ocr", "pixels" or "show-through""#) && why.contains(word),
            "{word}: {why}"
        );
        let dir = Scratch::new("cfg-bad-flag");
        let home = home(&dir);
        match load(&flags(&["--blank-check", word]), Some(&home)) {
            Err(ConfigError::Value { key, why }) => {
                assert_eq!(key, "blank_check");
                assert!(why.contains(word), "{word}: {why}");
            }
            other => panic!("{word}: expected a value error, got {other:?}"),
        }
    }
}

#[test]
fn the_scanner_jpeg_quality_takes_1_to_100_and_a_bad_one_names_its_range() {
    for ok in [1_u16, 80, 95, 100] {
        let dir = Scratch::new("cfg-quality");
        let home = home(&dir);
        write_config(&home, &format!(r#"{{"scanner_jpeg_quality": {ok}}}"#));
        let c = load(&flags(&[]), Some(&home)).unwrap();
        assert_eq!(c.scanner_jpeg_quality, ok);
        assert_eq!(c.job_settings().unwrap().scanner_jpeg_quality, ok);
        // The printed configuration says it, and loads back the same.
        let printed = Raw::from_json(&c.to_json()).unwrap();
        assert_eq!(printed.scanner_jpeg_quality, Some(u64::from(ok)));
    }
    for bad in ["0", "101", "70000"] {
        let (key, why) = value_error(&format!(r#"{{"scanner_jpeg_quality": {bad}}}"#));
        assert_eq!(key, "scanner_jpeg_quality");
        assert!(why.contains("from 1 to 100"), "{bad}: {why}");
    }
}

#[test]
fn the_diagnostic_scan_request_keys_reach_the_job_and_print_back() {
    let dir = Scratch::new("cfg-request");
    let at = home(&dir);
    write_config(
        &at,
        r##"{
            "scanner_adf_flags": ["PEDT", "LDF "],
            "scanner_para_extra": "#PAGd000#LAMOFF #eDCOFF ",
            "scanner_idle_poll_ms": 25
        }"##,
    );
    let c = load(&flags(&[]), Some(&at)).unwrap();
    assert_eq!(c.scanner_adf_flags, ["PEDT", "LDF "]);
    assert_eq!(c.scanner_para_extra, "#PAGd000#LAMOFF #eDCOFF ");
    assert_eq!(c.scanner_idle_poll, Duration::from_millis(25));
    let js = c.job_settings().unwrap();
    assert_eq!(js.scanner_extras.adf_flags, [*b"PEDT", *b"LDF "]);
    assert_eq!(js.scanner_extras.para_extra, b"#PAGd000#LAMOFF #eDCOFF ");
    assert_eq!(js.scanner_idle_poll, Duration::from_millis(25));
    // The printed configuration says it, and loads back the same.
    let printed = Raw::from_json(&c.to_json()).unwrap();
    assert_eq!(
        printed.scanner_adf_flags.as_deref(),
        Some(&["PEDT".to_owned(), "LDF ".to_owned()][..])
    );
    assert_eq!(
        printed.scanner_para_extra.as_deref(),
        Some("#PAGd000#LAMOFF #eDCOFF ")
    );
    assert_eq!(printed.scanner_idle_poll_ms, Some(25));
}

#[test]
fn the_page_geometry_and_paper_size_reach_the_job_and_print_back() {
    for (geometry, paper, want) in [
        ("mac", "letter", (PageGeometry::Mac, StandardSize::Letter)),
        ("mac", "a4", (PageGeometry::Mac, StandardSize::A4)),
        (
            "scanner",
            "legal",
            (PageGeometry::Scanner, StandardSize::Legal),
        ),
        ("none", "a4", (PageGeometry::None, StandardSize::A4)),
    ] {
        let dir = Scratch::new("cfg-geometry");
        let at = home(&dir);
        write_config(
            &at,
            &format!(r#"{{"page_geometry": "{geometry}", "paper_size": "{paper}"}}"#),
        );
        let c = load(&flags(&[]), Some(&at)).unwrap();
        assert_eq!((c.page_geometry, c.paper_size), want);
        let js = c.job_settings().unwrap();
        assert_eq!((js.page_geometry, js.paper_size), want);
        let printed = Raw::from_json(&c.to_json()).unwrap();
        assert_eq!(printed.page_geometry.as_deref(), Some(geometry));
        assert_eq!(printed.paper_size.as_deref(), Some(paper));
    }
    // The keys they replace are gone: a typo-safe file refuses them.
    for old in ["scanner_deskew", "scanner_crop", "scanner_scan_length"] {
        let dir = Scratch::new("cfg-old");
        let at = home(&dir);
        write_config(&at, &format!(r#"{{"{old}": true}}"#));
        assert_eq!(
            load(&flags(&[]), Some(&at)).unwrap_err(),
            ConfigError::UnknownKey(old.to_owned())
        );
    }
}

#[test]
fn bad_diagnostic_scan_request_values_say_why() {
    let nine = format!("[{}]", [r#""AAAA""#; 9].join(", "));
    let long = format!(r##""#PAG{}""##, "d".repeat(260));
    let cases: [(&str, &str, &str); 25] = [
        (
            "page_geometry",
            r#""Mac""#,
            "\"mac\", \"scanner\" or \"none\"",
        ),
        (
            "page_geometry",
            r#""auto""#,
            "\"mac\", \"scanner\" or \"none\"",
        ),
        (
            "paper_size",
            r#""Letter""#,
            "\"letter\", \"legal\" or \"a4\"",
        ),
        ("paper_size", r#""a3""#, "\"letter\", \"legal\" or \"a4\""),
        ("scanner_adf_flags", r#"["PEDTX"]"#, "exactly four"),
        ("scanner_adf_flags", r#"["LDF"]"#, "pad with spaces"),
        ("scanner_adf_flags", r##"["#PAG"]"##, "without '#'"),
        ("scanner_adf_flags", r#"["SKEW"]"#, "already set"),
        // A number or blob prefix would swallow the next token.
        ("scanner_adf_flags", r#"["h008"]"#, "uppercase letter"),
        ("scanner_adf_flags", r#"["i000"]"#, "uppercase letter"),
        ("scanner_adf_flags", r#"["PE T"]"#, "trailing spaces"),
        ("scanner_adf_flags", r#"["PEDT", "PEDT"]"#, "twice"),
        ("scanner_adf_flags", &nine, "more than 8"),
        ("scanner_para_extra", r#""PAGd000""#, "start with '#'"),
        ("scanner_para_extra", r##""#PA""##, "shorter"),
        ("scanner_para_extra", r##""#P-Gd000""##, "letters or digits"),
        ("scanner_para_extra", r##""#ACQd000""##, "already sets"),
        ("scanner_para_extra", r##""#PAGd000#PAGd002""##, "twice"),
        ("scanner_para_extra", r##""#PAGd00""##, "does not decode"),
        ("scanner_para_extra", r##""#FOOh008#PAGd000""##, "blob"),
        ("scanner_para_extra", r##""#PAGd0x0""##, "does not decode"),
        ("scanner_para_extra", r##""#PAGd000\n""##, "printable"),
        ("scanner_para_extra", r##""#PAGd000é""##, "printable"),
        ("scanner_para_extra", &long, "longer than 256"),
        ("scanner_idle_poll_ms", "1001", "from 0 to 1000"),
    ];
    for (key, value, says) in cases {
        let text = format!(r#"{{"{key}": {value}}}"#);
        let (k, why) = value_error(&text);
        assert_eq!(k, key, "{text}");
        assert!(why.contains(says), "{text}: {why}");
    }
}

// ---- defaults --------------------------------------------------------------------------------------

#[test]
fn with_no_file_and_no_flags_the_defaults_are_the_scan_defaults_below_home() {
    let dir = Scratch::new("cfg-default");
    let home = home(&dir);
    let c = load(&flags(&[]), Some(&home)).unwrap();
    assert_eq!(c.out_dir, home.join("Desktop"));
    assert_eq!(
        c.spool_dir,
        home.join("Library/Application Support/scand/spool")
    );
    assert_eq!(
        c.pin_file,
        home.join("Library/Application Support/scand/escl-pin.json")
    );
    assert_eq!(c.dpi, 300);
    // scand places each sheet on a Letter page itself unless told not to.
    assert_eq!(
        (c.page_geometry, c.paper_size),
        (PageGeometry::Mac, StandardSize::Letter)
    );
    let js = c.job_settings().unwrap();
    assert_eq!(
        (js.page_geometry, js.paper_size),
        (PageGeometry::Mac, StandardSize::Letter)
    );
    // The scanner's JPEG quality is 50 unless set.
    assert_eq!(c.scanner_jpeg_quality, 50);
    assert_eq!(js.scanner_jpeg_quality, 50);
    // The diagnostic request keys add nothing unless set, and the next
    // poll after an empty one goes at once.
    assert!(c.scanner_adf_flags.is_empty() && c.scanner_para_extra.is_empty());
    assert_eq!(
        js.scanner_extras,
        crate::scan::acquire::RequestExtras::default()
    );
    assert_eq!(c.scanner_idle_poll, Duration::ZERO);
    assert_eq!(js.scanner_idle_poll, Duration::ZERO);
    // The status poll goes on while a job runs unless told not to.
    assert!(c.status_poll_during_scan);
    assert!(c.timing().poll_during_scan);
    assert_eq!(c.settle, Duration::from_secs(2));
    assert_eq!(c.appear_settle, Duration::ZERO);
    // Failure-only notices and the progress item, for new and existing
    // installations alike.
    assert_eq!(c.notify, NotifyMode::Failures);
    assert!(c.progress);
    assert!(c.readers.is_empty() && c.tiebreaks.is_empty());
    assert_eq!(c.tiebreak_context, Context::Document);
    assert!(
        !c.tiebreak_omissions,
        "lone omissions are not asked by default"
    );
    assert_eq!(c.workers, 8);
    assert_eq!(c.reader_timeout, Duration::from_secs(120));
    assert!(!c.allow_remote_readers && !c.keep_spool && !c.strict);
    // The second pass for missed words is on.
    assert!(c.recover_missed);
    assert_eq!(c.recover_missed, crate::missed::ON_BY_DEFAULT);
    // Bleed-through of a sheet's other side is removed unless turned off.
    assert_eq!(c.bleed_through, crate::bleed::DEFAULT_SETTING);
    assert_eq!(c.bleed_through, crate::bleed::Setting::Remove);
    // Page pictures are layered unless set otherwise.
    assert_eq!(c.pdf_images, crate::pageimage::Level::Layered);
    // Names come from Apple's model on this Mac.
    assert_eq!(c.name_model.as_deref(), Some("apple"));
    assert_eq!(c.name_context, NameContext::FirstPage);
    assert_eq!(c.name_timeout, Duration::from_secs(15));
    // From the first page's picture and its text.
    assert_eq!(c.name_input, crate::namegen::InputMode::ImageText);
    assert_eq!(c.vision_timeout, Duration::from_secs(120));
    assert_eq!(c.blank_check, BlankCheck::ShowThrough);
    assert_eq!(c.orientation, crate::orient::Setting::Auto);
    assert!((c.blank_threshold - 0.0001).abs() < f64::EPSILON);
    assert_eq!(c.on_failure, OnFailure::PublishPartial);
    assert_eq!(c.scanner_address, None);
    assert_eq!(c.scanner_fingerprint, None);
    assert_eq!((c.escl_port, c.esci2_port), (443, 1865));
    assert_eq!(c.scanner_name, "ES-C320W");
    assert_eq!(c.shutdown_wait, Duration::from_secs(600));
    assert_eq!(c.idle_unload, Duration::from_secs(60));
    assert_eq!(c.limits, crate::spool::SpoolLimits::default());
    assert_eq!(c.limits.side_bytes, 64 << 20);
    assert_eq!(c.limits.job_bytes, 4 << 30);
    assert_eq!(c.limits.sides, 400);
    assert_eq!(c.limits.deadline, Duration::from_mins(30));
    assert_eq!(c.limits.min_free_bytes, 1 << 30);
}

#[test]
fn a_missing_default_file_is_fine_and_a_missing_named_file_is_an_error() {
    let dir = Scratch::new("cfg-missing");
    let home = home(&dir);
    assert!(load(&flags(&[]), Some(&home)).is_ok());
    let named = dir.path("nope.json");
    let args = flags(&["--config", named.to_str().unwrap()]);
    assert!(matches!(
        load(&args, Some(&home)),
        Err(ConfigError::Read { .. })
    ));
}

#[test]
fn without_a_home_the_defaults_that_need_one_are_an_error_and_explicit_paths_are_not() {
    assert_eq!(load(&flags(&[]), None), Err(ConfigError::NoHome));
    let c = load(
        &flags(&["--out-dir", "/o", "--spool-dir", "/s", "--pin-file", "/p"]),
        None,
    )
    .unwrap();
    assert_eq!(c.out_dir, PathBuf::from("/o"));
}

// ---- the file ----------------------------------------------------------------------------------------

#[test]
#[allow(clippy::too_many_lines)] // one flat table of options
fn the_file_sets_every_documented_option() {
    let dir = Scratch::new("cfg-file");
    let home = home(&dir);
    write_config(
        &home,
        r#"{
            "readers": ["lmstudio:paddleocr-vl-1.8", "lmstudio:ovisocr2-mlx"],
            "tiebreaks": ["claude:haiku"],
            "tiebreak_context": "paragraph",
            "out_dir": "/Users/Shared/Scans",
            "spool_dir": "/Users/Shared/spool",
            "dpi": 600,
            "page_geometry": "scanner",
            "paper_size": "legal",
            "scanner_jpeg_quality": 80,
            "status_poll_during_scan": false,
            "settle_seconds": 7.5,
            "appear_settle_seconds": 1.5,
            "notify": true,
            "progress": false,
            "workers": 4,
            "reader_timeout_seconds": 60,
            "allow_remote_readers": false,
            "name_model": "claude:haiku",
            "name_context": "first-page",
            "name_timeout_seconds": 45,
            "vision_timeout_seconds": 300,
            "blank_check": "pixels",
            "orientation": "off",
            "blank_threshold": 0.001,
            "on_failure": "keep-spool",
            "keep_spool": true,
            "strict": true,
            "recover_missed": true,
            "bleed_through": "remove",
            "pdf_images": "original",
            "pdf_edges": "soft2",
            "scanner_address": "192.0.2.10",
            "escl_port": 8443,
            "esci2_port": 1866,
            "scanner_fingerprint": "AB:CD:ef:01:23:45:67:89:ab:cd:ef:01:23:45:67:89:ab:cd:ef:01:23:45:67:89:ab:cd:ef:01:23:45:67:89",
            "scanner_name": "Scanner",
            "pin_file": "/Users/Shared/pin.json",
            "shutdown_wait_seconds": 30,
            "idle_unload_seconds": 0,
            "max_side_mib": 32,
            "max_job_mib": 1024,
            "max_sides": 100,
            "scan_deadline_seconds": 600,
            "min_free_mib": 2048
        }"#,
    );
    let c = load(&flags(&[]), Some(&home)).unwrap();
    assert_eq!(
        c.readers,
        ["lmstudio:paddleocr-vl-1.8", "lmstudio:ovisocr2-mlx"]
    );
    assert_eq!(c.tiebreaks, ["claude:haiku"]);
    assert_eq!(c.tiebreak_context, Context::Paragraph);
    assert_eq!(c.out_dir, PathBuf::from("/Users/Shared/Scans"));
    assert_eq!(c.spool_dir, PathBuf::from("/Users/Shared/spool"));
    assert_eq!(c.dpi, 600);
    assert_eq!(
        (c.page_geometry, c.paper_size),
        (PageGeometry::Scanner, StandardSize::Legal)
    );
    let js = c.job_settings().unwrap();
    assert_eq!(
        (js.page_geometry, js.paper_size),
        (PageGeometry::Scanner, StandardSize::Legal)
    );
    assert_eq!(c.scanner_jpeg_quality, 80);
    assert_eq!(js.scanner_jpeg_quality, 80);
    assert!(!c.status_poll_during_scan);
    assert!(!c.timing().poll_during_scan);
    assert_eq!(c.settle, Duration::from_millis(7500));
    assert_eq!(c.appear_settle, Duration::from_millis(1500));
    assert_eq!(c.notify, NotifyMode::Full);
    assert!(!c.progress);
    assert_eq!(c.workers, 4);
    assert_eq!(c.reader_timeout, Duration::from_secs(60));
    assert_eq!(c.name_model.as_deref(), Some("claude:haiku"));
    assert_eq!(c.name_context, NameContext::FirstPage);
    assert_eq!(c.name_timeout, Duration::from_secs(45));
    assert_eq!(c.vision_timeout, Duration::from_secs(300));
    assert_eq!(c.blank_check, BlankCheck::Pixels);
    assert_eq!(c.orientation, crate::orient::Setting::Off);
    assert!((c.blank_threshold - 0.001).abs() < f64::EPSILON);
    assert_eq!(c.on_failure, OnFailure::KeepSpool);
    assert!(c.keep_spool && c.strict && c.recover_missed);
    assert!(c.job_settings().unwrap().recover_missed);
    assert_eq!(c.bleed_through, crate::bleed::Setting::Remove);
    assert_eq!(
        c.job_settings().unwrap().bleed_through,
        crate::bleed::Setting::Remove
    );
    assert_eq!(c.pdf_images, crate::pageimage::Level::Original);
    assert_eq!(
        c.job_settings().unwrap().pdf_images,
        crate::pageimage::Level::Original
    );
    // Not the default: the file is what sets it.
    assert_eq!(c.pdf_edges, crate::pageimage::Edge::Soft { bits: 2 });
    assert_eq!(
        c.job_settings().unwrap().scan_settings(300.0).pdf_edges,
        crate::pageimage::Edge::Soft { bits: 2 }
    );
    assert_eq!(c.scanner_address, Some("192.0.2.10".parse().unwrap()));
    assert_eq!(
        c.scanner_fingerprint.map(|f| crate::escl::pin::to_hex(&f)),
        Some("abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789".to_owned())
    );
    assert_eq!(c.limits.side_bytes, 32 << 20);
    assert_eq!(c.limits.job_bytes, 1 << 30);
    assert_eq!(c.limits.sides, 100);
    assert_eq!(c.limits.deadline, Duration::from_secs(600));
    assert_eq!(c.limits.min_free_bytes, 2 << 30);
    assert_eq!((c.escl_port, c.esci2_port), (8443, 1866));
    assert_eq!(c.scanner_name, "Scanner");
    assert_eq!(c.pin_file, PathBuf::from("/Users/Shared/pin.json"));
    assert_eq!(c.shutdown_wait, Duration::from_secs(30));
    assert_eq!(c.idle_unload, Duration::ZERO);
}

#[test]
fn an_unknown_key_is_an_error_naming_it() {
    for text in [
        r#"{"dpii": 300}"#,
        r#"{"dpi": 300, "Notify": true}"#,
        r#"{"": 1}"#,
    ] {
        let dir = Scratch::new("cfg-unknown");
        let home = home(&dir);
        write_config(&home, text);
        match load(&flags(&[]), Some(&home)) {
            Err(ConfigError::UnknownKey(key)) => assert!(text.contains(&key), "{key} in {text}"),
            other => panic!("{text}: {other:?}"),
        }
    }
    assert_eq!(
        Raw::from_json(r#"{"dpii": 300}"#).unwrap_err().to_string(),
        "unknown config key \"dpii\""
    );
}

#[test]
fn text_that_is_not_one_json_object_is_an_error() {
    for (text, want) in [
        ("", "json"),
        ("not json", "json"),
        ("{\"dpi\": 300,}", "json"),
        ("[]", "object"),
        ("42", "object"),
        ("null", "object"),
    ] {
        let err = Raw::from_json(text).unwrap_err();
        match (&err, want) {
            (ConfigError::Json(_), "json") | (ConfigError::NotObject, "object") => {}
            _ => panic!("{text:?}: {err:?}"),
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)] // one flat table of values
fn values_of_the_wrong_type_or_range_name_their_key() {
    for (text, key) in [
        (r#"{"dpi": "300"}"#, "dpi"),
        (r#"{"dpi": 250}"#, "dpi"),
        (r#"{"dpi": 300.5}"#, "dpi"),
        (r#"{"page_geometry": true}"#, "page_geometry"),
        (r#"{"page_geometry": null}"#, "page_geometry"),
        (r#"{"page_geometry": "on"}"#, "page_geometry"),
        (r#"{"paper_size": 11}"#, "paper_size"),
        (r#"{"paper_size": null}"#, "paper_size"),
        (r#"{"paper_size": "A4"}"#, "paper_size"),
        (r#"{"scanner_jpeg_quality": 0}"#, "scanner_jpeg_quality"),
        (r#"{"scanner_jpeg_quality": 101}"#, "scanner_jpeg_quality"),
        (r#"{"scanner_jpeg_quality": 65536}"#, "scanner_jpeg_quality"),
        (r#"{"scanner_jpeg_quality": -1}"#, "scanner_jpeg_quality"),
        (r#"{"scanner_jpeg_quality": 80.5}"#, "scanner_jpeg_quality"),
        (r#"{"scanner_jpeg_quality": "80"}"#, "scanner_jpeg_quality"),
        (r#"{"scanner_jpeg_quality": null}"#, "scanner_jpeg_quality"),
        (r#"{"scanner_adf_flags": "PEDT"}"#, "scanner_adf_flags"),
        (r#"{"scanner_adf_flags": [1]}"#, "scanner_adf_flags"),
        (r#"{"scanner_adf_flags": null}"#, "scanner_adf_flags"),
        (
            r##"{"scanner_para_extra": ["#PAGd000"]}"##,
            "scanner_para_extra",
        ),
        (r#"{"scanner_para_extra": null}"#, "scanner_para_extra"),
        (r#"{"scanner_idle_poll_ms": -1}"#, "scanner_idle_poll_ms"),
        (r#"{"scanner_idle_poll_ms": 2.5}"#, "scanner_idle_poll_ms"),
        (r#"{"scanner_idle_poll_ms": "50"}"#, "scanner_idle_poll_ms"),
        (
            r#"{"status_poll_during_scan": "false"}"#,
            "status_poll_during_scan",
        ),
        (
            r#"{"status_poll_during_scan": 0}"#,
            "status_poll_during_scan",
        ),
        (
            r#"{"status_poll_during_scan": null}"#,
            "status_poll_during_scan",
        ),
        (r#"{"settle_seconds": 0}"#, "settle_seconds"),
        (r#"{"settle_seconds": -3}"#, "settle_seconds"),
        (r#"{"settle_seconds": 100000}"#, "settle_seconds"),
        (r#"{"settle_seconds": "5"}"#, "settle_seconds"),
        (r#"{"notify": "yes"}"#, "notify"),
        (r#"{"notify": 1}"#, "notify"),
        (r#"{"notify": "Failures"}"#, "notify"),
        (r#"{"notify": "full"}"#, "notify"),
        (r#"{"notify": null}"#, "notify"),
        (r#"{"notify": ["failures"]}"#, "notify"),
        (r#"{"progress": "true"}"#, "progress"),
        (r#"{"progress": 1}"#, "progress"),
        (r#"{"progress": null}"#, "progress"),
        (r#"{"readers": "lmstudio:x"}"#, "readers"),
        (r#"{"readers": [1]}"#, "readers"),
        (r#"{"readers": ["nonsense"]}"#, "readers"),
        (
            r#"{"readers": ["lmstudio:x", "openai:http://127.0.0.1:1234/v1#x"]}"#,
            "readers",
        ),
        (
            r#"{"readers": ["openai:http://example.com/v1#m"]}"#,
            "readers",
        ),
        (r#"{"tiebreaks": ["page=lmstudio:x"]}"#, "tiebreaks"),
        (r#"{"tiebreak_context": "everything"}"#, "tiebreak_context"),
        (r#"{"workers": 0}"#, "workers"),
        (r#"{"name_model": 5}"#, "name_model"),
        (r#"{"name_model": "nonsense"}"#, "name_model"),
        (r#"{"name_model": "claude:"}"#, "name_model"),
        (r#"{"name_model": "engine:paddle"}"#, "name_model"),
        (
            r#"{"name_model": "engine:ovis#/nonexistent"}"#,
            "name_model",
        ),
        (
            r#"{"name_model": "openai:http://example.com/v1#m"}"#,
            "name_model",
        ),
        (
            r#"{"name_model": "openai:http://example.com/v1#m", "name_context": "none"}"#,
            "name_model",
        ),
        (r#"{"name_context": "both"}"#, "name_context"),
        (r#"{"name_context": 1}"#, "name_context"),
        (r#"{"name_timeout_seconds": 4}"#, "name_timeout_seconds"),
        (r#"{"name_timeout_seconds": 301}"#, "name_timeout_seconds"),
        (r#"{"name_timeout_seconds": "30"}"#, "name_timeout_seconds"),
        (r#"{"vision_timeout_seconds": 9}"#, "vision_timeout_seconds"),
        (
            r#"{"vision_timeout_seconds": 3601}"#,
            "vision_timeout_seconds",
        ),
        (
            r#"{"vision_timeout_seconds": -1}"#,
            "vision_timeout_seconds",
        ),
        (r#"{"reader_timeout_seconds": 1}"#, "reader_timeout_seconds"),
        (r#"{"blank_check": "eyes"}"#, "blank_check"),
        (r#"{"blank_check": "show-through-strict"}"#, "blank_check"),
        (r#"{"blank_check": "show-through-reread"}"#, "blank_check"),
        (r#"{"orientation": "45"}"#, "orientation"),
        (r#"{"orientation": "upright"}"#, "orientation"),
        (r#"{"orientation": 90}"#, "orientation"),
        (r#"{"bleed_through": "erase"}"#, "bleed_through"),
        (r#"{"bleed_through": true}"#, "bleed_through"),
        (r#"{"pdf_images": "tiny"}"#, "pdf_images"),
        (r#"{"pdf_images": 1}"#, "pdf_images"),
        (r#"{"blank_threshold": 0.9}"#, "blank_threshold"),
        (r#"{"on_failure": "shrug"}"#, "on_failure"),
        (r#"{"workers": 65}"#, "workers"),
        (r#"{"scanner_address": "scanner.local"}"#, "scanner_address"),
        (r#"{"scanner_address": ""}"#, "scanner_address"),
        (r#"{"scanner_address": "[10.0.0.1]"}"#, "scanner_address"),
        (r#"{"scanner_address": "0.0.0.0"}"#, "scanner_address"),
        (r#"{"scanner_address": "224.0.0.251"}"#, "scanner_address"),
        (
            r#"{"scanner_address": "::ffff:10.0.0.1"}"#,
            "scanner_address",
        ),
        (r#"{"scanner_address": "fe80::1"}"#, "scanner_address"),
        (r#"{"scanner_fingerprint": "abc"}"#, "scanner_fingerprint"),
        (r#"{"scanner_fingerprint": "zz"}"#, "scanner_fingerprint"),
        (r#"{"shutdown_wait_seconds": 601}"#, "shutdown_wait_seconds"),
        (r#"{"idle_unload_seconds": 3601}"#, "idle_unload_seconds"),
        (r#"{"idle_unload_seconds": -1}"#, "idle_unload_seconds"),
        (r#"{"max_side_mib": 0}"#, "max_side_mib"),
        (r#"{"max_job_mib": 0}"#, "max_job_mib"),
        (r#"{"max_sides": 0}"#, "max_sides"),
        (r#"{"max_sides": 10000}"#, "max_sides"),
        (r#"{"scan_deadline_seconds": 0}"#, "scan_deadline_seconds"),
        (r#"{"min_free_mib": 0}"#, "min_free_mib"),
        (r#"{"escl_port": 0}"#, "escl_port"),
        (r#"{"esci2_port": 70000}"#, "esci2_port"),
        (r#"{"scanner_name": ""}"#, "scanner_name"),
        (r#"{"out_dir": "relative/dir"}"#, "out_dir"),
        (r#"{"spool_dir": ""}"#, "spool_dir"),
        (r#"{"pin_file": "pin.json"}"#, "pin_file"),
        (r#"{"shutdown_wait_seconds": 0}"#, "shutdown_wait_seconds"),
        (r#"{"keep_spool": null}"#, "keep_spool"),
    ] {
        let (got, why) = value_error(text);
        assert_eq!(got, key, "{text}: {why}");
        assert!(!why.is_empty());
    }
}

#[test]
fn an_ink_edge_that_is_not_a_setting_names_pdf_edges() {
    for text in [
        r#"{"pdf_edges": "stencil"}"#,
        r#"{"pdf_edges": "soft8"}"#,
        r#"{"pdf_edges": 4}"#,
    ] {
        let (got, why) = value_error(text);
        assert_eq!(got, "pdf_edges", "{text}: {why}");
        assert!(!why.is_empty());
    }
}

// ---- flags -------------------------------------------------------------------------------------------

#[test]
fn flags_override_the_file_and_the_file_overrides_the_defaults() {
    let dir = Scratch::new("cfg-override");
    let home = home(&dir);
    write_config(
        &home,
        r#"{"dpi": 600, "settle_seconds": 9, "notify": true,
            "readers": ["lmstudio:a", "lmstudio:b"], "out_dir": "/file/out"}"#,
    );
    let c = load(
        &flags(&[
            "--dpi",
            "200",
            "--settle",
            "2.5",
            "--appear-settle",
            "0.5",
            "--no-notify",
            "--reader",
            "lmstudio:c",
            "--out-dir",
            "/flag/out",
        ]),
        Some(&home),
    )
    .unwrap();
    assert_eq!(c.dpi, 200);
    assert_eq!(c.settle, Duration::from_millis(2500));
    assert_eq!(c.appear_settle, Duration::from_millis(500));
    assert_eq!(c.notify, NotifyMode::Off, "--no-notify beats the file");
    assert_eq!(
        c.readers,
        ["lmstudio:c"],
        "flag readers replace the file's list"
    );
    assert_eq!(c.out_dir, PathBuf::from("/flag/out"));
    let c = load(&flags(&["--orientation", "270"]), Some(&home)).unwrap();
    assert_eq!(
        c.orientation,
        crate::orient::Setting::Force(crate::orient::Turn::Cw270)
    );
    let c = load(&flags(&["--blank-check", "ocr"]), Some(&home)).unwrap();
    assert_eq!(c.blank_check, BlankCheck::Ocr);
    assert_eq!(c.job_settings().unwrap().blank_check, BlankCheck::Ocr);
    // Untouched settings keep the file's, then the defaults.
    let c = load(&flags(&["--dpi", "300"]), Some(&home)).unwrap();
    assert_eq!(c.readers, ["lmstudio:a", "lmstudio:b"]);
    assert_eq!(c.notify, NotifyMode::Full);
    assert_eq!(c.settle, Duration::from_secs(9));
    assert_eq!(
        c.spool_dir,
        home.join("Library/Application Support/scand/spool")
    );
}

/// `c` printed (`--print-config`) and sent to a job worker
/// (`worker::config_line`) reads back to `c` both ways.
fn assert_round_trips(c: &Config, home: &Path) {
    let text = c.to_json();
    let printed = Raw::from_json(&text)
        .and_then(|raw| Config::resolve(raw, Some(home)))
        .unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(&printed, c, "{text}");
    let line = crate::daemon::worker::config_line(&text, None);
    let crate::daemon::worker::ToWorker::Config { config, .. } =
        crate::daemon::worker::parse_to_worker(&line).unwrap()
    else {
        panic!("not a configuration line: {line}")
    };
    let sent = Raw::from_json(&config)
        .and_then(|raw| Config::resolve(raw, Some(home)))
        .unwrap_or_else(|e| panic!("{e}\n{config}"));
    assert_eq!(&sent, c, "{config}");
}

#[test]
fn notify_has_three_modes_progress_is_on_unless_turned_off_and_flags_win() {
    use NotifyMode::{Failures, Full, Off};
    let dir = Scratch::new("cfg-notify");
    let home = home(&dir);
    let file = home.join(super::CONFIG_RELATIVE);
    for (text, args, notify, progress) in [
        // No file, an empty one, or the explicit word: failure-only notices.
        (None, &[][..], Failures, true),
        (Some("{}"), &[], Failures, true),
        (Some(r#"{"notify": "failures"}"#), &[], Failures, true),
        (Some(r#"{"notify": false}"#), &[], Off, true),
        (Some(r#"{"notify": true}"#), &[], Full, true),
        // The two keys are independent.
        (Some(r#"{"progress": false}"#), &[], Failures, false),
        (Some(r#"{"progress": true}"#), &[], Failures, true),
        (
            Some(r#"{"progress": false, "notify": "failures"}"#),
            &[],
            Failures,
            false,
        ),
        (
            Some(r#"{"progress": false, "notify": true}"#),
            &[],
            Full,
            false,
        ),
        // Flags override the file.
        (None, &["--notify"], Full, true),
        (None, &["--no-notify"], Off, true),
        (Some(r#"{"notify": false}"#), &["--notify"], Full, true),
        (
            Some(r#"{"notify": "failures"}"#),
            &["--no-notify"],
            Off,
            true,
        ),
        (Some(r#"{"notify": true}"#), &["--no-notify"], Off, true),
        (
            Some(r#"{"notify": "failures", "progress": false}"#),
            &["--notify"],
            Full,
            false,
        ),
    ] {
        match text {
            Some(text) => write_config(&home, text),
            None => {
                let _ = fs::remove_file(&file);
            }
        }
        let c = load(&flags(args), Some(&home)).unwrap();
        assert_eq!(
            (c.notify, c.progress),
            (notify, progress),
            "{text:?} {args:?}"
        );
        assert_round_trips(&c, &home);
        let printed: serde_json::Value = serde_json::from_str(&c.to_json()).unwrap();
        assert_eq!(
            printed["notify"],
            match notify {
                Off => serde_json::json!(false),
                Failures => serde_json::json!("failures"),
                Full => serde_json::json!(true),
            },
            "{text:?} {args:?}"
        );
        assert_eq!(printed["progress"], serde_json::json!(progress));
    }
    // Both flags together stay an error; there is no progress flag.
    assert!(flag_error(&["--no-notify", "--notify"]).contains("--notify"));
    assert!(flag_error(&["--progress"]).contains("--progress"));
    assert!(flag_error(&["--no-progress"]).contains("--no-progress"));
}

#[test]
fn a_file_printed_by_an_earlier_version_keeps_its_notices_off() {
    // Version 1.0 printed every key with `"notify": false`, which then meant
    // the default; it now means no notices. It has no `progress`.
    let dir = Scratch::new("cfg-old-print");
    let home = home(&dir);
    let current = load(&flags(&[]), Some(&home)).unwrap();
    let mut old: serde_json::Value = serde_json::from_str(&current.to_json()).unwrap();
    let object = old.as_object_mut().unwrap();
    object.remove("progress");
    object.insert("notify".to_owned(), serde_json::json!(false));
    write_config(&home, &old.to_string());
    let c = load(&flags(&[]), Some(&home)).unwrap();
    assert_eq!(c.notify, NotifyMode::Off);
    assert!(c.progress, "an absent progress key is on");
    assert_round_trips(&c, &home);
}

#[test]
fn lone_omissions_are_asked_only_when_the_file_or_the_flag_turns_them_on() {
    let dir = Scratch::new("cfg-omissions");
    let home = home(&dir);
    write_config(&home, r#"{"dpi": 300}"#);
    let off = load(&flags(&[]), Some(&home)).unwrap();
    assert!(!off.tiebreak_omissions);
    assert!(!off.job_settings().unwrap().tiebreak_omissions);
    let on = load(&flags(&["--tiebreak-omissions"]), Some(&home)).unwrap();
    assert!(on.tiebreak_omissions);
    assert!(on.job_settings().unwrap().tiebreak_omissions);
    write_config(&home, r#"{"tiebreak_omissions": true}"#);
    assert!(load(&flags(&[]), Some(&home)).unwrap().tiebreak_omissions);
    write_config(&home, r#"{"tiebreak_omissions": "yes"}"#);
    assert!(load(&flags(&[]), Some(&home)).is_err(), "not a boolean");
}

#[test]
fn a_named_config_file_replaces_the_default_one() {
    let dir = Scratch::new("cfg-named");
    let home = home(&dir);
    write_config(&home, r#"{"dpi": 600}"#);
    let named = dir.path("other.json");
    fs::write(&named, r#"{"dpi": 200}"#).unwrap();
    let c = load(&flags(&["--config", named.to_str().unwrap()]), Some(&home)).unwrap();
    assert_eq!(c.dpi, 200);
}

#[test]
fn name_input_is_text_or_image_plus_text_in_the_file_and_as_a_flag() {
    for text in [r#"{"name_input": "image"}"#, r#"{"name_input": true}"#] {
        let (got, why) = value_error(text);
        assert_eq!(got, "name_input", "{text}: {why}");
    }
    let a = flags(&["--name-input", "text"]);
    assert_eq!(a.flags.name_input.as_deref(), Some("text"));
    let dir = Scratch::new("cfg-nameinput");
    let home = home(&dir);
    for (text, input) in [
        (r#"{"name_input": "text"}"#, crate::namegen::InputMode::Text),
        (
            r#"{"name_input": "image+text"}"#,
            crate::namegen::InputMode::ImageText,
        ),
    ] {
        let c = Config::resolve(Raw::from_json(text).unwrap(), Some(&home)).unwrap();
        assert_eq!(c.name_input, input, "{text}");
    }
}

#[test]
fn the_appearance_delay_is_zero_or_more_and_at_most_an_hour_in_the_file_and_in_the_flag() {
    let dir = Scratch::new("cfg-appear");
    let home = home(&dir);
    for text in [
        r#"{"appear_settle_seconds": -1}"#,
        r#"{"appear_settle_seconds": 3601}"#,
        r#"{"appear_settle_seconds": "0"}"#,
    ] {
        match Raw::from_json(text).and_then(|raw| Config::resolve(raw, Some(&home))) {
            Err(ConfigError::Value { key, .. }) => assert_eq!(key, "appear_settle_seconds"),
            other => panic!("{text}: {other:?}"),
        }
    }
    for args in [["--appear-settle", "-1"], ["--appear-settle", "3601"]] {
        match load(&flags(&args), Some(&home)) {
            Err(ConfigError::Value { key, .. }) => assert_eq!(key, "appear_settle_seconds"),
            other => panic!("{args:?}: {other:?}"),
        }
    }
    let c = load(&flags(&["--appear-settle", "3600"]), Some(&home)).unwrap();
    assert_eq!(c.appear_settle, Duration::from_secs(3600));
    assert_eq!(
        c.settle,
        Duration::from_secs(2),
        "the other delay is its own"
    );
}

#[test]
#[allow(clippy::too_many_lines)] // one flat table of options
fn every_daemon_flag_parses() {
    let a = flags(&[
        "--config",
        "/c.json",
        "--print-config",
        "--observe-only",
        "--duration",
        "15",
        "--scanner-address",
        "192.0.2.10",
        "--scanner-fingerprint",
        "00",
        "--escl-port",
        "8443",
        "--esci2-port",
        "1866",
        "--settle",
        "3",
        "--appear-settle",
        "0",
        "--notify",
        "--scanner-name",
        "Epson",
        "--pin-file",
        "/pin",
        "--shutdown-wait",
        "20",
        "--idle-unload",
        "15",
        "--log-file",
        "/l/scand.log",
        "--dpi",
        "200",
        "--out-dir",
        "/o",
        "--spool-dir",
        "/s",
        "--reader",
        "lmstudio:a",
        "--reader",
        "lmstudio:b",
        "--tiebreak",
        "claude:haiku",
        "--tiebreak-context",
        "none",
        "--workers",
        "2",
        "--reader-timeout",
        "30",
        "--allow-remote-readers",
        "--name-model",
        "claude:haiku",
        "--name-context",
        "none",
        "--name-timeout",
        "40",
        "--keep-spool",
        "--on-failure",
        "keep-spool",
        "--blank-check",
        "pixels",
        "--blank-threshold",
        "0.01",
        "--strict",
        "--recover-missed",
        "--bleed-through",
        "keep",
        "--pdf-images",
        "recompressed",
        "--pdf-edges",
        "soft2",
        "--vision-timeout",
        "600",
    ]);
    assert_eq!(a.config, Some(PathBuf::from("/c.json")));
    assert!(a.print_config && a.observe_only);
    assert_eq!(a.duration, Some(Duration::from_secs(15)));
    assert_eq!(a.log_file, Some(PathBuf::from("/l/scand.log")));
    let f = &a.flags;
    assert_eq!(f.scanner_address.as_deref(), Some("192.0.2.10"));
    assert_eq!(f.scanner_fingerprint.as_deref(), Some("00"));
    assert_eq!((f.escl_port, f.esci2_port), (Some(8443), Some(1866)));
    assert_eq!(f.settle_seconds, Some(3.0));
    assert_eq!(f.appear_settle_seconds, Some(0.0));
    assert_eq!(f.notify, Some(NotifyMode::Full));
    assert_eq!(f.scanner_name.as_deref(), Some("Epson"));
    assert_eq!(
        f.readers.as_deref(),
        Some(&["lmstudio:a".to_owned(), "lmstudio:b".to_owned()][..])
    );
    assert_eq!(
        f.tiebreaks.as_deref(),
        Some(&["claude:haiku".to_owned()][..])
    );
    assert_eq!(f.tiebreak_context.as_deref(), Some("none"));
    assert_eq!(f.allow_remote_readers, Some(true));
    assert_eq!(f.name_model.as_deref(), Some("claude:haiku"));
    assert_eq!(f.name_context.as_deref(), Some("none"));
    assert_eq!(f.name_timeout_seconds, Some(40));
    assert_eq!(f.keep_spool, Some(true));
    assert_eq!(f.strict, Some(true));
    assert_eq!(f.recover_missed, Some(true));
    assert_eq!(f.bleed_through.as_deref(), Some("keep"));
    assert_eq!(f.pdf_images.as_deref(), Some("recompressed"));
    assert_eq!(f.pdf_edges.as_deref(), Some("soft2"));
    assert_eq!(f.vision_timeout_seconds, Some(600));
    assert_eq!(f.shutdown_wait_seconds, Some(20));
    assert_eq!(f.idle_unload_seconds, Some(15));
    // With no flags nothing is set.
    assert_eq!(flags(&[]).flags, Raw::default());
}

#[test]
fn bad_flags_are_errors_that_name_the_flag() {
    assert!(flag_error(&["--bogus"]).contains("--bogus"));
    assert!(flag_error(&["stray"]).contains("stray"));
    assert!(flag_error(&["--dpi"]).contains("--dpi"));
    assert!(flag_error(&["--dpi", "abc"]).contains("--dpi"));
    for workers in ["0", "65", "100000"] {
        assert!(
            flag_error(&["--workers", workers]).contains("1 to 64"),
            "{workers}"
        );
    }
    assert!(
        flag_error(&["--host", "10.0.0.1"]).contains("--host"),
        "--host is gone"
    );
    assert!(flag_error(&["--dpi", "300", "--dpi", "600"]).contains("--dpi"));
    assert!(flag_error(&["--duration", "0"]).contains("--duration"));
    assert!(flag_error(&["--duration", "-1"]).contains("--duration"));
    assert!(flag_error(&["--settle", "nan"]).contains("--settle"));
    assert!(flag_error(&["--appear-settle", "nan"]).contains("--appear-settle"));
    assert!(
        flag_error(&["--appear-settle", "1", "--appear-settle", "2"]).contains("--appear-settle")
    );
    assert!(flag_error(&["--notify", "--no-notify"]).contains("--notify"));
    assert!(flag_error(&["--workers", "x"]).contains("--workers"));
    assert!(flag_error(&["--name-model"]).contains("--name-model"));
    assert!(flag_error(&["--name-timeout", "x"]).contains("--name-timeout"));
    assert!(flag_error(&["--name-timeout", "-5"]).contains("--name-timeout"));
    assert!(
        flag_error(&["--name-model", "claude:a", "--name-model", "claude:b"])
            .contains("--name-model")
    );
}

#[test]
fn flag_values_are_checked_like_file_values_when_resolved() {
    let dir = Scratch::new("cfg-flagvalues");
    let home = home(&dir);
    for (args, key) in [
        (&["--reader", "nonsense"][..], "readers"),
        (&["--scanner-address", "scanner.local"], "scanner_address"),
        (&["--out-dir", "rel"], "out_dir"),
        (&["--blank-threshold", "7"], "blank_threshold"),
        (&["--dpi", "250"], "dpi"),
        (&["--tiebreak-context", "x"], "tiebreak_context"),
        (&["--name-model", "nonsense"], "name_model"),
        (&["--name-model", "engine:ovis"], "name_model"),
        (&["--name-context", "x"], "name_context"),
        (&["--name-input", "pixels"], "name_input"),
        (&["--name-timeout", "4"], "name_timeout_seconds"),
        (&["--name-timeout", "301"], "name_timeout_seconds"),
        (&["--vision-timeout", "5"], "vision_timeout_seconds"),
        (
            &["--name-model", "openai:http://example.com/v1#m"],
            "name_model",
        ),
        (&["--on-failure", "x"], "on_failure"),
        (&["--settle", "0"], "settle_seconds"),
    ] {
        match load(&flags(args), Some(&home)) {
            Err(ConfigError::Value { key: got, .. }) => assert_eq!(got, key, "{args:?}"),
            other => panic!("{args:?}: {other:?}"),
        }
    }
}

// ---- the printed form ---------------------------------------------------------------------------------

#[test]
#[allow(clippy::too_many_lines)] // one flat table of keys
fn the_printed_configuration_is_json_in_the_files_own_format_and_loads_back_the_same() {
    let dir = Scratch::new("cfg-print");
    let home = home(&dir);
    write_config(
        &home,
        r#"{"readers": ["lmstudio:a"], "dpi": 200, "settle_seconds": 3.5, "notify": true}"#,
    );
    let c = load(&flags(&["--keep-spool"]), Some(&home)).unwrap();
    let text = c.to_json();
    let raw = Raw::from_json(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let again = Config::resolve(raw, Some(&home)).unwrap();
    assert_eq!(again, c, "{text}");
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    let object = value.as_object().unwrap();
    for key in [
        "readers",
        "tiebreaks",
        "tiebreak_context",
        "orientation",
        "out_dir",
        "spool_dir",
        "dpi",
        "settle_seconds",
        "appear_settle_seconds",
        "notify",
        "progress",
        "workers",
        "reader_timeout_seconds",
        "allow_remote_readers",
        "name_model",
        "name_context",
        "name_timeout_seconds",
        "name_input",
        "blank_check",
        "blank_threshold",
        "on_failure",
        "keep_spool",
        "strict",
        "allow_damaged_vision",
        "recover_missed",
        "scanner_address",
        "escl_port",
        "esci2_port",
        "scanner_fingerprint",
        "scanner_name",
        "pin_file",
        "shutdown_wait_seconds",
        "idle_unload_seconds",
        "max_side_mib",
        "max_job_mib",
        "max_sides",
        "scan_deadline_seconds",
        "min_free_mib",
        "engine_dir",
        "paddle_max_dpi",
        "paddle_min_pixels",
        "paddle_strip_lines",
        "paddle_request_items",
        "ovis_max_pixels",
        "ovis_glyph_px",
        "ovis_compact",
        "ovis_spec",
        "tiebreak_omissions",
        "vision_timeout_seconds",
        "bleed_through",
        "pdf_images",
        "pdf_edges",
        "page_geometry",
        "paper_size",
        "scanner_jpeg_quality",
        "scanner_adf_flags",
        "scanner_para_extra",
        "scanner_idle_poll_ms",
        "status_poll_during_scan",
    ] {
        assert!(object.contains_key(key), "{key} missing from {text}");
    }
    assert_eq!(object.len(), 59, "{text}");
    assert_eq!(object["page_geometry"], serde_json::json!("mac"));
    assert_eq!(object["paper_size"], serde_json::json!("letter"));
    assert_eq!(object["status_poll_during_scan"], serde_json::json!(true));
    assert_eq!(object["notify"], serde_json::json!(true));
    assert_eq!(object["progress"], serde_json::json!(true));
    assert_eq!(object["idle_unload_seconds"], serde_json::json!(60));
    assert_eq!(
        object["ovis_spec"],
        serde_json::json!(crate::reader::engine::DEFAULT_OVIS_SPEC)
    );
    assert_eq!(object["paddle_request_items"], serde_json::json!(48));
    assert_eq!(object["vision_timeout_seconds"], serde_json::json!(120));
    assert_eq!(object["bleed_through"], serde_json::json!("remove"));
    assert_eq!(object["pdf_images"], serde_json::json!("layered"));
    assert_eq!(object["pdf_edges"], serde_json::json!("sharp"));
    assert_eq!(object["tiebreak_omissions"], serde_json::json!(false));
    assert_eq!(object["allow_damaged_vision"], serde_json::json!(false));
    assert_eq!(object["recover_missed"], serde_json::json!(true));
    assert_eq!(object["orientation"], serde_json::json!("auto"));
    assert_eq!(object["paddle_min_pixels"], serde_json::json!(112_896));
    assert_eq!(object["paddle_strip_lines"], serde_json::json!(0));
    assert_eq!(object["ovis_glyph_px"], serde_json::json!(0));
    assert_eq!(object["ovis_compact"], serde_json::json!(false));
    assert_eq!(object["name_model"], serde_json::json!("apple"));
    assert_eq!(object["name_context"], serde_json::json!("first-page"));
    assert_eq!(object["name_timeout_seconds"], serde_json::json!(15));
    assert_eq!(object["name_input"], serde_json::json!("image+text"));
    assert_eq!(object["settle_seconds"], serde_json::json!(3.5));
    assert_eq!(object["appear_settle_seconds"], serde_json::json!(0.0));
    assert_eq!(
        object["out_dir"],
        serde_json::json!(home.join("Desktop").to_str().unwrap())
    );
    assert_eq!(object["scanner_address"], serde_json::Value::Null);
    assert_eq!(object["scanner_fingerprint"], serde_json::Value::Null);
    assert!(text.ends_with('\n'));
}

// ---- derived values ------------------------------------------------------------------------------------

#[test]
fn the_loop_timing_takes_the_settle_delays_and_the_shutdown_wait() {
    let dir = Scratch::new("cfg-timing");
    let home = home(&dir);
    let c = load(
        &flags(&[
            "--settle",
            "12",
            "--appear-settle",
            "4",
            "--shutdown-wait",
            "45",
        ]),
        Some(&home),
    )
    .unwrap();
    let t = c.timing();
    assert_eq!(t.settle, Duration::from_secs(12));
    assert_eq!(t.appear_settle, Duration::from_secs(4));
    assert_eq!(t.shutdown_wait, Duration::from_secs(45));
    assert_eq!(t.poll, Duration::from_secs(2));
    assert_eq!(t.poll_max, Duration::from_secs(30));
    assert_eq!(t.max_failures, 3);
}

#[test]
fn job_settings_build_the_readers_from_their_specs() {
    let dir = Scratch::new("cfg-jobs");
    let home = home(&dir);
    let c = load(
        &flags(&[
            "--reader",
            "lmstudio:paddleocr-vl-1.8",
            "--reader",
            "lmstudio:ovisocr2-mlx",
            "--tiebreak",
            "claude:haiku",
            "--dpi",
            "200",
        ]),
        Some(&home),
    )
    .unwrap();
    let s = c.job_settings().unwrap();
    let names: Vec<&str> = s.readers.iter().map(|r| r.name()).collect();
    assert_eq!(
        names,
        ["lmstudio:paddleocr-vl-1.8", "lmstudio:ovisocr2-mlx"]
    );
    assert_eq!(s.tiebreaks.len(), 1);
    assert_eq!(s.dpi, 200);
    assert_eq!(s.out_dir, home.join("Desktop"));
    assert_eq!(s.on_failure, OnFailure::PublishPartial);
    assert_eq!(s.tiebreak_context, Context::Document);
    assert_eq!(
        s.name_model.as_ref().map(crate::namegen::NameModel::label),
        Some("apple"),
        "Apple's model names documents unless told otherwise"
    );
}

#[test]
fn the_name_model_none_turns_naming_off_and_prints_back() {
    let dir = Scratch::new("cfg-namenone");
    let home = home(&dir);
    for c in [
        load(&flags(&["--name-model", "none"]), Some(&home)).unwrap(),
        Config::resolve(
            Raw::from_json(r#"{"name_model": "none"}"#).unwrap(),
            Some(&home),
        )
        .unwrap(),
    ] {
        assert_eq!(c.name_model.as_deref(), Some("none"));
        assert!(c.job_settings().unwrap().name_model.is_none());
        let again = Config::resolve(Raw::from_json(&c.to_json()).unwrap(), Some(&home)).unwrap();
        assert_eq!(again, c);
    }
    // `apple` by name is the same as the default.
    let c = Config::resolve(
        Raw::from_json(r#"{"name_model": "apple"}"#).unwrap(),
        Some(&home),
    )
    .unwrap();
    assert_eq!(
        c,
        Config::resolve(Raw::from_json("{}").unwrap(), Some(&home)).unwrap()
    );
}

#[test]
fn an_explicit_null_name_model_still_means_none_and_only_a_missing_key_is_apple() {
    let dir = Scratch::new("cfg-namenull");
    let home = home(&dir);
    // What `--print-config` wrote before `apple` was the default: "no model".
    let old = Config::resolve(
        Raw::from_json(r#"{"name_model": null}"#).unwrap(),
        Some(&home),
    )
    .unwrap();
    assert_eq!(old.name_model.as_deref(), Some("none"));
    assert!(old.job_settings().unwrap().name_model.is_none());
    // A missing key takes the default.
    let fresh = Config::resolve(Raw::from_json("{}").unwrap(), Some(&home)).unwrap();
    assert_eq!(fresh.name_model.as_deref(), Some("apple"));
    assert!(fresh.job_settings().unwrap().name_model.is_some());
    // The file's null against the flags: a flag wins either way.
    write_config(&home, r#"{"name_model": null}"#);
    let from_file = load(&flags(&[]), Some(&home)).unwrap();
    assert_eq!(from_file.name_model.as_deref(), Some("none"));
    let flagged = load(&flags(&["--name-model", "apple"]), Some(&home)).unwrap();
    assert_eq!(flagged.name_model.as_deref(), Some("apple"));
    write_config(&home, r#"{"name_model": "apple"}"#);
    let off = load(&flags(&["--name-model", "none"]), Some(&home)).unwrap();
    assert_eq!(off.name_model.as_deref(), Some("none"));
}

#[test]
fn an_old_printed_config_round_trips_with_naming_off() {
    let dir = Scratch::new("cfg-oldprint");
    let home = home(&dir);
    // The printed form of the defaults before `apple` became the default:
    // `name_model` null, the deadline 30.
    let mut old: serde_json::Value = serde_json::from_str(
        &Config::resolve(Raw::default(), Some(&home))
            .unwrap()
            .to_json(),
    )
    .unwrap();
    old["name_model"] = serde_json::Value::Null;
    old["name_timeout_seconds"] = serde_json::json!(30);
    let read = Config::resolve(Raw::from_json(&old.to_string()).unwrap(), Some(&home)).unwrap();
    assert_eq!(read.name_model.as_deref(), Some("none"));
    assert_eq!(read.name_timeout, Duration::from_secs(30));
    assert!(read.job_settings().unwrap().name_model.is_none());
    // Printed again, it says "none" and reads back the same.
    let printed: serde_json::Value = serde_json::from_str(&read.to_json()).unwrap();
    assert_eq!(printed["name_model"], serde_json::json!("none"));
    let again = Config::resolve(Raw::from_json(&read.to_json()).unwrap(), Some(&home)).unwrap();
    assert_eq!(again, read);
}

#[test]
fn the_default_name_deadline_follows_the_model_unless_one_is_given() {
    let dir = Scratch::new("cfg-namedeadline");
    let home = home(&dir);
    let at = |json: &str| {
        Config::resolve(Raw::from_json(json).unwrap(), Some(&home))
            .unwrap()
            .name_timeout
    };
    assert_eq!(at("{}"), Duration::from_secs(15));
    assert_eq!(at(r#"{"name_model": "apple"}"#), Duration::from_secs(15));
    assert_eq!(
        at(r#"{"name_model": "claude:haiku"}"#),
        Duration::from_secs(30)
    );
    assert_eq!(
        at(r#"{"name_model": "apple", "name_timeout_seconds": 40}"#),
        Duration::from_secs(40)
    );
}

#[test]
fn job_settings_build_the_name_model_unless_the_context_is_none() {
    let dir = Scratch::new("cfg-namejobs");
    let home = home(&dir);
    let c = load(&flags(&["--name-model", "claude:haiku"]), Some(&home)).unwrap();
    let s = c.job_settings().unwrap();
    assert_eq!(
        s.name_model.as_ref().map(crate::namegen::NameModel::label),
        Some("claude:haiku")
    );
    // The recovery of a job never asks a model: it uses the recorded name,
    // else the default.
    let info = crate::spool::test_info(&home);
    assert!(s.recovery_settings(&info, 300.0).name_model.is_none());
    // The namer's requests carry what name_input says: by default the
    // picture goes with the naming request, and the shortening request is
    // sent the text alone.
    let default = s.name_model.as_ref().unwrap().input();
    assert_eq!(default, crate::namegen::NameInput::default());
    assert_eq!(
        default,
        crate::namegen::NameInput {
            naming: crate::namegen::InputMode::ImageText,
            shortening: crate::namegen::InputMode::Text,
        }
    );
    let c = load(
        &flags(&["--name-model", "apple", "--name-input", "text"]),
        Some(&home),
    )
    .unwrap();
    assert_eq!(c.name_input, crate::namegen::InputMode::Text);
    assert_eq!(
        c.job_settings().unwrap().name_model.unwrap().input(),
        crate::namegen::NameInput::both(crate::namegen::InputMode::Text)
    );
    let again = Config::resolve(Raw::from_json(&c.to_json()).unwrap(), Some(&home)).unwrap();
    assert_eq!(again, c);

    let c = load(
        &flags(&["--name-model", "claude:haiku", "--name-context", "none"]),
        Some(&home),
    )
    .unwrap();
    assert!(c.job_settings().unwrap().name_model.is_none());
    // The printed form keeps both, and loads back the same.
    let again = Config::resolve(Raw::from_json(&c.to_json()).unwrap(), Some(&home)).unwrap();
    assert_eq!(again, c);
    assert_eq!(again.name_model.as_deref(), Some("claude:haiku"));
}

#[test]
fn the_name_model_obeys_the_remote_endpoint_rule() {
    let dir = Scratch::new("cfg-nameremote");
    let home = home(&dir);
    let remote = "openai:http://example.com:1234/v1#some-model";
    match load(&flags(&["--name-model", remote]), Some(&home)) {
        Err(ConfigError::Value { key, why }) => {
            assert_eq!(key, "name_model");
            assert!(why.contains("--allow-remote-readers"), "{why}");
        }
        other => panic!("{other:?}"),
    }
    let c = load(
        &flags(&["--name-model", remote, "--allow-remote-readers"]),
        Some(&home),
    )
    .unwrap();
    assert!(c.job_settings().unwrap().name_model.is_some());
    // A local server needs nothing.
    assert!(
        load(
            &flags(&["--name-model", "lmstudio:some-model"]),
            Some(&home)
        )
        .is_ok()
    );
    // The file's own `allow_remote_readers` counts the same.
    write_config(
        &home,
        &format!(r#"{{"name_model": "{remote}", "allow_remote_readers": true}}"#),
    );
    assert!(load(&flags(&[]), Some(&home)).is_ok());
}

#[test]
fn a_printed_null_name_model_reads_back_as_none() {
    let raw = Raw::from_json(r#"{"name_model": null}"#).unwrap();
    assert_eq!(raw.name_model.as_deref(), Some("none"));
    assert_eq!(Raw::from_json("{}").unwrap().name_model, None);
}
