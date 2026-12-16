//! The engine reader settings in the daemon's configuration and in
//! `scand scan`: `engine_dir`, `paddle_max_dpi`, `ovis_max_pixels` and their
//! flags. No server is started.

use std::ffi::OsString;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use scand::config::{Config, Raw, parse_flags};
use scand::reader::engine::{
    DEFAULT_OVIS_GLYPH_PX, DEFAULT_OVIS_MAX_PIXELS, DEFAULT_OVIS_SPEC, DEFAULT_PADDLE_MAX_DPI,
    DEFAULT_PADDLE_MIN_PIXELS, DEFAULT_PADDLE_STRIP_LINES,
};
use scand::reader::{PagePolicy, StripPolicy};
use serde_json::Value;

static SERIAL: AtomicUsize = AtomicUsize::new(0);

/// A directory with fake server programs and a fake model.
struct Dirs {
    root: PathBuf,
}

impl Dirs {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "scand-engine-config-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("engines")).unwrap();
        fs::create_dir_all(root.join("model")).unwrap();
        fs::create_dir_all(root.join("home")).unwrap();
        // Never run: a server program need only be a safe executable file.
        for name in ["paddle-serve", "ovis-serve"] {
            let program = root.join("engines").join(name);
            fs::write(&program, b"").unwrap();
            fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
        }
        fs::set_permissions(root.join("engines"), fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(root.join("model/config.json"), b"{}").unwrap();
        fs::write(root.join("model/tokenizer.json"), b"{}").unwrap();
        fs::write(root.join("model/preprocessor_config.json"), b"{}").unwrap();
        let mut weights = 2u64.to_le_bytes().to_vec();
        weights.extend_from_slice(b"{}");
        fs::write(root.join("model/model.safetensors"), weights).unwrap();
        Self { root }
    }

    fn engines(&self) -> PathBuf {
        self.root.join("engines")
    }

    fn model(&self) -> String {
        self.root
            .join("model")
            .canonicalize()
            .unwrap()
            .display()
            .to_string()
    }

    fn home(&self) -> PathBuf {
        self.root.join("home")
    }
}

impl Drop for Dirs {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn os(args: &[&str]) -> Vec<OsString> {
    args.iter().map(OsString::from).collect()
}

fn resolve(json: &str, home: &Path) -> Result<Config, String> {
    let raw = Raw::from_json(json).map_err(|e| e.to_string())?;
    Config::resolve(raw, Some(home)).map_err(|e| e.to_string())
}

#[test]
fn the_engine_keys_default_and_print() {
    let dirs = Dirs::new();
    let c = resolve("{}", &dirs.home()).unwrap();
    assert_eq!(c.engine_dir, None);
    assert_eq!(c.paddle_max_dpi, DEFAULT_PADDLE_MAX_DPI);
    assert_eq!(c.ovis_max_pixels, DEFAULT_OVIS_MAX_PIXELS);
    assert_eq!(
        (DEFAULT_PADDLE_MAX_DPI, DEFAULT_OVIS_MAX_PIXELS),
        (200, 4_194_304)
    );
    let printed: Value = serde_json::from_str(&c.to_json()).unwrap();
    assert_eq!(printed["engine_dir"], Value::Null);
    assert_eq!(printed["paddle_max_dpi"], 200);
    assert_eq!(printed["ovis_max_pixels"], 4_194_304);
    // The printed form loads back the same.
    assert_eq!(resolve(&c.to_json(), &dirs.home()).unwrap(), c);
}

#[test]
fn the_file_sets_the_engine_keys_and_the_readers_use_them() {
    let dirs = Dirs::new();
    let json = format!(
        r#"{{"engine_dir": "{}", "paddle_max_dpi": 150, "ovis_max_pixels": 2359296,
            "readers": ["engine:paddle#{m}", "engine:ovis#{m}", "lmstudio:qwen"]}}"#,
        dirs.engines().display(),
        m = dirs.model()
    );
    let c = resolve(&json, &dirs.home()).unwrap();
    assert_eq!(c.engine_dir, Some(dirs.engines()));
    assert_eq!(c.paddle_max_dpi, 150);
    assert_eq!(c.ovis_max_pixels, 2_359_296);
    let settings = c.job_settings().unwrap();
    let names: Vec<&str> = settings.readers.iter().map(|r| r.name()).collect();
    assert_eq!(
        names,
        [
            format!("engine:paddle#{}", dirs.model()).as_str(),
            &format!("engine:ovis#{}", dirs.model()),
            "lmstudio:qwen"
        ]
    );
    assert_eq!(settings.readers[0].batch_limit(), Some(48));
    assert_eq!(settings.readers[2].batch_limit(), None);
    let printed: Value = serde_json::from_str(&c.to_json()).unwrap();
    assert_eq!(printed["engine_dir"], dirs.engines().display().to_string());
    assert_eq!(resolve(&c.to_json(), &dirs.home()).unwrap(), c);
}

#[test]
fn bad_engine_values_name_their_key() {
    let dirs = Dirs::new();
    for (json, key) in [
        (r#"{"engine_dir": "relative/dir"}"#, "engine_dir"),
        (r#"{"engine_dir": 3}"#, "engine_dir"),
        (r#"{"paddle_max_dpi": 49}"#, "paddle_max_dpi"),
        (r#"{"paddle_max_dpi": 2401}"#, "paddle_max_dpi"),
        (r#"{"paddle_max_dpi": 200.5}"#, "paddle_max_dpi"),
        (r#"{"ovis_max_pixels": 200703}"#, "ovis_max_pixels"),
        (r#"{"ovis_max_pixels": 16777217}"#, "ovis_max_pixels"),
        (r#"{"ovis_max_pixels": "big"}"#, "ovis_max_pixels"),
    ] {
        let error = resolve(json, &dirs.home()).expect_err(json);
        assert!(error.contains(key), "{json}: {error}");
    }
    // A reader that names a missing server program is refused at start-up.
    let json = format!(
        r#"{{"engine_dir": "{}", "readers": ["engine:paddle#{}"]}}"#,
        dirs.home().display(),
        dirs.model()
    );
    let error = resolve(&json, &dirs.home()).unwrap_err();
    assert!(error.contains("paddle-serve"), "{error}");
    // And an engine cannot be a tiebreak tier.
    let json = format!(
        r#"{{"engine_dir": "{}", "tiebreaks": ["engine:ovis#{}"]}}"#,
        dirs.engines().display(),
        dirs.model()
    );
    let error = resolve(&json, &dirs.home()).unwrap_err();
    assert!(error.contains("tiebreak"), "{error}");
}

#[test]
fn the_daemon_flags_set_the_engine_keys() {
    let dirs = Dirs::new();
    let engines = dirs.engines().display().to_string();
    let args = parse_flags(&os(&[
        "--engine-dir",
        &engines,
        "--paddle-max-dpi",
        "300",
        "--ovis-max-pixels",
        "8294400",
    ]))
    .unwrap();
    assert_eq!(args.flags.engine_dir, Some(dirs.engines()));
    assert_eq!(args.flags.paddle_max_dpi, Some(300));
    assert_eq!(args.flags.ovis_max_pixels, Some(8_294_400));
    let c = Config::resolve(args.flags, Some(&dirs.home())).unwrap();
    assert_eq!(c.paddle_max_dpi, 300);
    for twice in ["--engine-dir", "--paddle-max-dpi", "--ovis-max-pixels"] {
        let value = if twice == "--engine-dir" {
            "/e"
        } else {
            "300000"
        };
        assert!(
            parse_flags(&os(&[twice, value, twice, value])).is_err(),
            "{twice} twice"
        );
    }
}

#[test]
fn scand_scan_takes_the_engine_options() {
    let dirs = Dirs::new();
    let engines = dirs.engines().display().to_string();
    let spec = format!("engine:ovis#{}", dirs.model());
    let parsed = scand::scan::cli::parse_args(&os(&[
        "10.0.0.2",
        "--engine-dir",
        &engines,
        "--ovis-max-pixels",
        "2359296",
        "--paddle-max-dpi",
        "150",
        "--reader",
        &spec,
    ]))
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(parsed.readers.len(), 1);
    assert_eq!(parsed.readers[0].name(), spec);
    let error = scand::scan::cli::parse_args(&os(&["10.0.0.2", "--tiebreak", &spec]))
        .err()
        .expect("an engine tier is refused");
    assert!(error.contains("--tiebreak"), "{error}");
    let error = scand::scan::cli::parse_args(&os(&["10.0.0.2", "--paddle-max-dpi", "10"]))
        .err()
        .expect("out of range");
    assert!(error.contains("--paddle-max-dpi"), "{error}");
}

// ---- the strip options (off by default) --------------------------------------

#[test]
fn the_strip_options_default_to_off_and_the_models_floor() {
    let dirs = Dirs::new();
    let c = resolve("{}", &dirs.home()).unwrap();
    assert_eq!(c.paddle_min_pixels, DEFAULT_PADDLE_MIN_PIXELS);
    assert_eq!(c.paddle_strip_lines, DEFAULT_PADDLE_STRIP_LINES);
    assert_eq!((c.paddle_min_pixels, c.paddle_strip_lines), (112_896, 0));
    let printed: Value = serde_json::from_str(&c.to_json()).unwrap();
    assert_eq!(printed["paddle_min_pixels"], 112_896);
    assert_eq!(printed["paddle_strip_lines"], 0);
    assert_eq!(resolve(&c.to_json(), &dirs.home()).unwrap(), c);
    // A paddle reader with the defaults reads blocks whole.
    let json = format!(
        r#"{{"engine_dir": "{}", "readers": ["engine:paddle#{}"]}}"#,
        dirs.engines().display(),
        dirs.model()
    );
    let settings = resolve(&json, &dirs.home())
        .unwrap()
        .job_settings()
        .unwrap();
    assert_eq!(settings.readers[0].strip_policy(), None);
}

#[test]
fn the_file_sets_the_strip_options_and_the_reader_asks_for_strips() {
    let dirs = Dirs::new();
    let json = format!(
        r#"{{"engine_dir": "{}", "paddle_max_dpi": 150, "paddle_min_pixels": 56448,
            "paddle_strip_lines": 4, "readers": ["engine:paddle#{}"]}}"#,
        dirs.engines().display(),
        dirs.model()
    );
    let c = resolve(&json, &dirs.home()).unwrap();
    assert_eq!((c.paddle_min_pixels, c.paddle_strip_lines), (56_448, 4));
    let settings = c.job_settings().unwrap();
    assert_eq!(
        settings.readers[0].strip_policy(),
        Some(StripPolicy {
            max_lines: 4,
            floor_pixels: 56_448,
            max_dpi: 150
        })
    );
    assert_eq!(resolve(&c.to_json(), &dirs.home()).unwrap(), c);
    // A floor alone changes the floor, not the blocks.
    let json = r#"{"paddle_min_pixels": 70000}"#;
    assert_eq!(
        resolve(json, &dirs.home()).unwrap().paddle_min_pixels,
        70_000
    );
}

#[test]
fn bad_strip_values_name_their_key_and_strips_need_the_small_floor() {
    let dirs = Dirs::new();
    for (json, key) in [
        (r#"{"paddle_min_pixels": 56447}"#, "paddle_min_pixels"),
        (r#"{"paddle_min_pixels": 112897}"#, "paddle_min_pixels"),
        (r#"{"paddle_min_pixels": 60000.5}"#, "paddle_min_pixels"),
        (r#"{"paddle_min_pixels": "small"}"#, "paddle_min_pixels"),
        (r#"{"paddle_strip_lines": 1}"#, "paddle_strip_lines"),
        (r#"{"paddle_strip_lines": 2}"#, "paddle_strip_lines"),
        (r#"{"paddle_strip_lines": 7}"#, "paddle_strip_lines"),
        (r#"{"paddle_strip_lines": -1}"#, "paddle_strip_lines"),
        (r#"{"paddle_strip_lines": 4.5}"#, "paddle_strip_lines"),
        // Strips with the model's own floor (the default or given): refused.
        (r#"{"paddle_strip_lines": 4}"#, "paddle_strip_lines"),
        (
            r#"{"paddle_strip_lines": 4, "paddle_min_pixels": 112896}"#,
            "paddle_strip_lines",
        ),
        (
            r#"{"paddle_strip_lines": 3, "paddle_min_pixels": 56449}"#,
            "paddle_strip_lines",
        ),
    ] {
        let error = resolve(json, &dirs.home()).expect_err(json);
        assert!(error.contains(key), "{json}: {error}");
    }
    let error = resolve(r#"{"paddle_strip_lines": 4}"#, &dirs.home()).unwrap_err();
    assert!(error.contains("paddle_min_pixels"), "{error}");
    assert!(error.contains("56448"), "{error}");
    // 0 is off, with any floor.
    resolve(r#"{"paddle_strip_lines": 0}"#, &dirs.home()).unwrap();
    resolve(
        r#"{"paddle_strip_lines": 6, "paddle_min_pixels": 56448}"#,
        &dirs.home(),
    )
    .unwrap();
}

#[test]
fn the_daemon_flags_set_the_strip_options() {
    let dirs = Dirs::new();
    let args = parse_flags(&os(&[
        "--paddle-min-pixels",
        "56448",
        "--paddle-strip-lines",
        "5",
    ]))
    .unwrap();
    assert_eq!(args.flags.paddle_min_pixels, Some(56_448));
    assert_eq!(args.flags.paddle_strip_lines, Some(5));
    let c = Config::resolve(args.flags, Some(&dirs.home())).unwrap();
    assert_eq!((c.paddle_min_pixels, c.paddle_strip_lines), (56_448, 5));
    for twice in ["--paddle-min-pixels", "--paddle-strip-lines"] {
        let value = if twice == "--paddle-min-pixels" {
            "56448"
        } else {
            "4"
        };
        assert!(
            parse_flags(&os(&[twice, value, twice, value])).is_err(),
            "{twice} twice"
        );
    }
    // The flags alone are not checked against each other: the configuration is.
    let args = parse_flags(&os(&["--paddle-strip-lines", "4"])).unwrap();
    let error = Config::resolve(args.flags, Some(&dirs.home())).unwrap_err();
    assert!(error.to_string().contains("paddle_strip_lines"), "{error}");
}

// ---- larger Paddle requests (one batch by default) ----------------------------

#[test]
fn paddle_requests_hold_one_batch_unless_the_option_asks_for_more() {
    let dirs = Dirs::new();
    let paddle = |json: &str| {
        let c = resolve(json, &dirs.home()).unwrap();
        let limits = c.job_settings().unwrap().readers[0].request_limit();
        (c.paddle_request_items, limits)
    };
    let readers = format!(
        r#""engine_dir": "{}", "readers": ["engine:paddle#{}"]"#,
        dirs.engines().display(),
        dirs.model()
    );
    assert_eq!(paddle(&format!("{{{readers}}}")), (48, Some(48)));
    let c = resolve("{}", &dirs.home()).unwrap();
    let printed: Value = serde_json::from_str(&c.to_json()).unwrap();
    assert_eq!(printed["paddle_request_items"], 48);
    let opted = format!(r#"{{"paddle_request_items": 256, {readers}}}"#);
    assert_eq!(paddle(&opted), (256, Some(256)));
    let c = resolve(&opted, &dirs.home()).unwrap();
    assert_eq!(resolve(&c.to_json(), &dirs.home()).unwrap(), c);
    for bad in ["47", "257", "0", "-1", "100.5", "\"many\""] {
        let json = format!(r#"{{"paddle_request_items": {bad}}}"#);
        let error = resolve(&json, &dirs.home()).expect_err(&json);
        assert!(error.contains("paddle_request_items"), "{json}: {error}");
    }
    // The daemon's flag, once only.
    let args = parse_flags(&os(&["--paddle-request-items", "128"])).unwrap();
    let c = Config::resolve(args.flags, Some(&dirs.home())).unwrap();
    assert_eq!(c.paddle_request_items, 128);
    assert!(
        parse_flags(&os(&[
            "--paddle-request-items",
            "64",
            "--paddle-request-items",
            "64"
        ]))
        .is_err()
    );
    // `scand scan` and `scand process` take it too, within its range.
    let spec = format!("engine:paddle#{}", dirs.model());
    let engines = dirs.engines().display().to_string();
    let scan = |n: &str| {
        scand::scan::cli::parse_args(&os(&[
            "10.0.0.2",
            "--engine-dir",
            &engines,
            "--reader",
            &spec,
            "--paddle-request-items",
            n,
        ]))
    };
    let args = scan("200").unwrap();
    assert_eq!(args.readers[0].request_limit(), Some(200));
    let error = scan("300").err().expect("out of range");
    assert!(error.contains("--paddle-request-items"), "{error}");
    let process = |n: &str| {
        scand::pipeline::cli::parse_args(&os(&[
            "--out",
            "o.pdf",
            "--engine-dir",
            &engines,
            "--reader",
            &spec,
            "--paddle-request-items",
            n,
            "page.jpg",
        ]))
    };
    let args = process("96").unwrap();
    assert_eq!(args.readers[0].request_limit(), Some(96));
    let error = process("12").err().expect("out of range");
    assert!(error.contains("--paddle-request-items"), "{error}");
}

/// What `scand scan` and `scand process` say to the strip options.
#[test]
fn the_command_lines_take_the_strip_options_and_refuse_strips_with_the_default_floor() {
    let dirs = Dirs::new();
    let engines = dirs.engines().display().to_string();
    let spec = format!("engine:paddle#{}", dirs.model());
    let process = |extra: &[&str]| {
        let mut args = vec![
            "--out",
            "o.pdf",
            "--engine-dir",
            &engines,
            "--reader",
            &spec,
        ];
        args.extend_from_slice(extra);
        args.push("page.jpg");
        scand::pipeline::cli::parse_args(&os(&args))
    };
    let scan = |extra: &[&str]| {
        let mut args = vec!["10.0.0.2", "--engine-dir", &engines, "--reader", &spec];
        args.extend_from_slice(extra);
        scand::scan::cli::parse_args(&os(&args))
    };
    // Both without options: whole blocks.
    assert_eq!(process(&[]).unwrap().readers[0].strip_policy(), None);
    assert_eq!(scan(&[]).unwrap().readers[0].strip_policy(), None);
    // Both with: strips, in either order of the flags.
    for order in [
        ["--paddle-min-pixels", "56448", "--paddle-strip-lines", "4"],
        ["--paddle-strip-lines", "4", "--paddle-min-pixels", "56448"],
    ] {
        let policy = |readers: &[Box<dyn scand::reader::Reader>]| readers[0].strip_policy();
        let want = Some(StripPolicy {
            max_lines: 4,
            floor_pixels: 56_448,
            max_dpi: 200,
        });
        assert_eq!(policy(&process(&order).unwrap().readers), want);
        assert_eq!(policy(&scan(&order).unwrap().readers), want);
    }
    // Strips with the model's floor, given or not: a usage error that says
    // what to do.
    for extra in [
        &["--paddle-strip-lines", "4"][..],
        &["--paddle-strip-lines", "4", "--paddle-min-pixels", "112896"],
        &["--paddle-strip-lines", "4", "--paddle-min-pixels", "60000"],
    ] {
        for error in [
            process(extra).err().expect("process refuses"),
            scan(extra).err().expect("scan refuses"),
        ] {
            assert!(error.contains("--paddle-strip-lines"), "{extra:?}: {error}");
            assert!(error.contains("--paddle-min-pixels"), "{extra:?}: {error}");
            assert!(error.contains("56448"), "{extra:?}: {error}");
        }
    }
    // Even with no engine reader named: the options contradict each other.
    let plain = scand::pipeline::cli::parse_args(&os(&[
        "--out",
        "o.pdf",
        "--paddle-strip-lines",
        "4",
        "page.jpg",
    ]))
    .err()
    .expect("refused");
    assert!(plain.contains("--paddle-min-pixels"), "{plain}");
    // The ranges.
    for (option, value) in [
        ("--paddle-min-pixels", "56447"),
        ("--paddle-min-pixels", "112897"),
        ("--paddle-min-pixels", "many"),
        ("--paddle-strip-lines", "1"),
        ("--paddle-strip-lines", "2"),
        ("--paddle-strip-lines", "7"),
        ("--paddle-strip-lines", "-1"),
    ] {
        let extra = [option, value];
        let error = process(&extra).err().expect(value);
        assert!(error.contains(option), "{option} {value}: {error}");
        let error = scan(&extra).err().expect(value);
        assert!(error.contains(option), "{option} {value}: {error}");
    }
    // 0 is off.
    process(&["--paddle-strip-lines", "0"]).unwrap();
    scan(&["--paddle-strip-lines", "0"]).unwrap();
    // Given twice to `scan`.
    assert!(
        scan(&[
            "--paddle-strip-lines",
            "4",
            "--paddle-strip-lines",
            "4",
            "--paddle-min-pixels",
            "56448"
        ])
        .is_err()
    );
}

// ---- the page input options of engine:ovis (off by default) -------------------

#[test]
fn the_page_input_options_default_to_off() {
    let dirs = Dirs::new();
    let c = resolve("{}", &dirs.home()).unwrap();
    assert_eq!((c.ovis_glyph_px, c.ovis_compact), (0, false));
    assert_eq!(DEFAULT_OVIS_GLYPH_PX, 0);
    let printed: Value = serde_json::from_str(&c.to_json()).unwrap();
    assert_eq!(printed["ovis_glyph_px"], 0);
    assert_eq!(printed["ovis_compact"], false);
    assert_eq!(resolve(&c.to_json(), &dirs.home()).unwrap(), c);
    // An ovis reader with the defaults asks for no page reshaping.
    let json = format!(
        r#"{{"engine_dir": "{}", "readers": ["engine:ovis#{}"]}}"#,
        dirs.engines().display(),
        dirs.model()
    );
    let settings = resolve(&json, &dirs.home())
        .unwrap()
        .job_settings()
        .unwrap();
    assert_eq!(settings.readers[0].page_policy(), None);
}

#[test]
fn each_page_input_option_alone_makes_the_reader_ask_for_reshaped_pages() {
    let dirs = Dirs::new();
    let policy = |options: &str| {
        let json = format!(
            r#"{{"engine_dir": "{}", {options} "readers": ["engine:ovis#{}"]}}"#,
            dirs.engines().display(),
            dirs.model()
        );
        let c = resolve(&json, &dirs.home()).unwrap();
        assert_eq!(resolve(&c.to_json(), &dirs.home()).unwrap(), c);
        c.job_settings().unwrap().readers[0].page_policy()
    };
    assert_eq!(
        policy(r#""ovis_compact": true,"#),
        Some(PagePolicy {
            compact: true,
            glyph_px: 0,
            max_pixels: DEFAULT_OVIS_MAX_PIXELS
        })
    );
    assert_eq!(
        policy(r#""ovis_glyph_px": 16,"#),
        Some(PagePolicy {
            compact: false,
            glyph_px: 16,
            max_pixels: DEFAULT_OVIS_MAX_PIXELS
        })
    );
    assert_eq!(
        policy(r#""ovis_compact": true, "ovis_glyph_px": 14, "ovis_max_pixels": 2359296,"#),
        Some(PagePolicy {
            compact: true,
            glyph_px: 14,
            max_pixels: 2_359_296
        })
    );
    // A paddle reader is not asked.
    let json = format!(
        r#"{{"engine_dir": "{}", "ovis_compact": true, "readers": ["engine:paddle#{}"]}}"#,
        dirs.engines().display(),
        dirs.model()
    );
    let settings = resolve(&json, &dirs.home())
        .unwrap()
        .job_settings()
        .unwrap();
    assert_eq!(settings.readers[0].page_policy(), None);
}

#[test]
fn bad_page_input_values_name_their_key() {
    let dirs = Dirs::new();
    for (json, key) in [
        (r#"{"ovis_glyph_px": 1}"#, "ovis_glyph_px"),
        (r#"{"ovis_glyph_px": 13}"#, "ovis_glyph_px"),
        (r#"{"ovis_glyph_px": 33}"#, "ovis_glyph_px"),
        (r#"{"ovis_glyph_px": -1}"#, "ovis_glyph_px"),
        (r#"{"ovis_glyph_px": 16.5}"#, "ovis_glyph_px"),
        (r#"{"ovis_glyph_px": "16"}"#, "ovis_glyph_px"),
        (r#"{"ovis_compact": "yes"}"#, "ovis_compact"),
        (r#"{"ovis_compact": 1}"#, "ovis_compact"),
    ] {
        let error = resolve(json, &dirs.home()).expect_err(json);
        assert!(error.contains(key), "{json}: {error}");
    }
    for ok in [0, 14, 16, 32] {
        resolve(&format!(r#"{{"ovis_glyph_px": {ok}}}"#), &dirs.home()).unwrap();
    }
}

#[test]
fn the_daemon_flags_set_the_page_input_options() {
    let dirs = Dirs::new();
    let args = parse_flags(&os(&["--ovis-glyph-px", "18"])).unwrap();
    assert_eq!(args.flags.ovis_glyph_px, Some(18));
    assert_eq!(args.flags.ovis_compact, None);
    let c = Config::resolve(args.flags, Some(&dirs.home())).unwrap();
    assert_eq!((c.ovis_glyph_px, c.ovis_compact), (18, false));
    let args = parse_flags(&os(&["--ovis-compact"])).unwrap();
    assert_eq!(args.flags.ovis_compact, Some(true));
    let c = Config::resolve(args.flags, Some(&dirs.home())).unwrap();
    assert_eq!((c.ovis_glyph_px, c.ovis_compact), (0, true));
    assert!(parse_flags(&os(&["--ovis-glyph-px", "20", "--ovis-glyph-px", "20"])).is_err());
    for bad in ["13", "33", "x", "", "16.5"] {
        let args = parse_flags(&os(&["--ovis-glyph-px", bad]));
        if let Ok(args) = args {
            assert!(
                Config::resolve(args.flags, Some(&dirs.home())).is_err(),
                "{bad}"
            );
        }
    }
}

#[test]
fn the_command_lines_take_the_page_input_options() {
    let dirs = Dirs::new();
    let engines = dirs.engines().display().to_string();
    let spec = format!("engine:ovis#{}", dirs.model());
    let process = |extra: &[&str]| {
        let mut args = vec![
            "--out",
            "o.pdf",
            "--engine-dir",
            &engines,
            "--reader",
            &spec,
        ];
        args.extend_from_slice(extra);
        args.push("page.jpg");
        scand::pipeline::cli::parse_args(&os(&args))
    };
    let scan = |extra: &[&str]| {
        let mut args = vec!["10.0.0.2", "--engine-dir", &engines, "--reader", &spec];
        args.extend_from_slice(extra);
        scand::scan::cli::parse_args(&os(&args))
    };
    // Neither option: pages are not reshaped.
    assert_eq!(process(&[]).unwrap().readers[0].page_policy(), None);
    assert_eq!(scan(&[]).unwrap().readers[0].page_policy(), None);
    // Each alone, and both.
    for (extra, compact, glyph_px) in [
        (&["--ovis-compact"][..], true, 0),
        (&["--ovis-glyph-px", "16"][..], false, 16),
        (&["--ovis-compact", "--ovis-glyph-px", "16"][..], true, 16),
        (&["--ovis-glyph-px", "14", "--ovis-compact"][..], true, 14),
        (&["--ovis-glyph-px", "0", "--ovis-compact"][..], true, 0),
    ] {
        let want = Some(PagePolicy {
            compact,
            glyph_px,
            max_pixels: DEFAULT_OVIS_MAX_PIXELS,
        });
        assert_eq!(process(extra).unwrap().readers[0].page_policy(), want);
        assert_eq!(scan(extra).unwrap().readers[0].page_policy(), want);
    }
    // 0 is off.
    assert_eq!(
        process(&["--ovis-glyph-px", "0"]).unwrap().readers[0].page_policy(),
        None
    );
    for bad in ["1", "13", "33", "-16", "x", "", "16.5"] {
        let error = process(&["--ovis-glyph-px", bad]).err().expect(bad);
        assert!(error.contains("--ovis-glyph-px"), "{bad}: {error}");
        let error = scan(&["--ovis-glyph-px", bad]).err().expect(bad);
        assert!(error.contains("--ovis-glyph-px"), "{bad}: {error}");
    }
    assert!(process(&["--ovis-glyph-px"]).is_err());
    assert!(scan(&["--ovis-glyph-px"]).is_err());
    // Given twice to `scand scan`.
    assert!(scan(&["--ovis-glyph-px", "16", "--ovis-glyph-px", "16"]).is_err());
    // The page size cap of the reader is the policy's cap.
    let want = Some(PagePolicy {
        compact: true,
        glyph_px: 0,
        max_pixels: 2_359_296,
    });
    assert_eq!(
        process(&["--ovis-compact", "--ovis-max-pixels", "2359296"])
            .unwrap()
            .readers[0]
            .page_policy(),
        want
    );
}

// ---- speculative decoding of engine:ovis --------------------------------------

#[test]
fn ovis_spec_follows_its_key_and_flags_and_defaults_to_the_constant() {
    let dirs = Dirs::new();
    let c = resolve("{}", &dirs.home()).unwrap();
    assert_eq!(c.ovis_spec, DEFAULT_OVIS_SPEC);
    let printed: Value = serde_json::from_str(&c.to_json()).unwrap();
    assert_eq!(printed["ovis_spec"], DEFAULT_OVIS_SPEC);
    assert_eq!(resolve(&c.to_json(), &dirs.home()).unwrap(), c);
    for on in [true, false] {
        let json = format!(
            r#"{{"engine_dir": "{}", "ovis_spec": {on}, "readers": ["engine:ovis#{}", "engine:paddle#{}"]}}"#,
            dirs.engines().display(),
            dirs.model(),
            dirs.model()
        );
        let settings = resolve(&json, &dirs.home())
            .unwrap()
            .job_settings()
            .unwrap();
        // Only the ovis reader takes hints, and only with the key on.
        assert_eq!(settings.readers[0].wants_hints(), on);
        assert!(!settings.readers[1].wants_hints());
    }
    assert!(resolve(r#"{"ovis_spec": "yes"}"#, &dirs.home()).is_err());
    assert!(resolve(r#"{"ovis_spec": 1}"#, &dirs.home()).is_err());
    // The daemon's flags.
    assert_eq!(
        parse_flags(&os(&["--ovis-spec"])).unwrap().flags.ovis_spec,
        Some(true)
    );
    assert_eq!(
        parse_flags(&os(&["--no-ovis-spec"]))
            .unwrap()
            .flags
            .ovis_spec,
        Some(false)
    );
    assert_eq!(parse_flags(&os(&[])).unwrap().flags.ovis_spec, None);
    assert!(parse_flags(&os(&["--ovis-spec", "--no-ovis-spec"])).is_err());
    // `scand process` and `scand scan`.
    let engines = dirs.engines().display().to_string();
    let spec = format!("engine:ovis#{}", dirs.model());
    let process = |extra: &[&str]| {
        let mut args = vec![
            "--out",
            "o.pdf",
            "--engine-dir",
            &engines,
            "--reader",
            &spec,
        ];
        args.extend_from_slice(extra);
        args.push("page.jpg");
        scand::pipeline::cli::parse_args(&os(&args))
    };
    let scan = |extra: &[&str]| {
        let mut args = vec!["10.0.0.2", "--engine-dir", &engines, "--reader", &spec];
        args.extend_from_slice(extra);
        scand::scan::cli::parse_args(&os(&args))
    };
    assert_eq!(
        process(&[]).unwrap().readers[0].wants_hints(),
        DEFAULT_OVIS_SPEC
    );
    assert_eq!(
        scan(&[]).unwrap().readers[0].wants_hints(),
        DEFAULT_OVIS_SPEC
    );
    for (flag, on) in [("--ovis-spec", true), ("--no-ovis-spec", false)] {
        assert_eq!(process(&[flag]).unwrap().readers[0].wants_hints(), on);
        assert_eq!(scan(&[flag]).unwrap().readers[0].wants_hints(), on);
    }
    assert!(process(&["--ovis-spec", "--no-ovis-spec"]).is_err());
    assert!(scan(&["--no-ovis-spec", "--ovis-spec"]).is_err());
    // After `--` an argument is a page, whatever it looks like: no conflict.
    let args = process(&["--ovis-spec", "--", "--no-ovis-spec"]).unwrap();
    assert!(args.readers[0].wants_hints());
    assert_eq!(
        args.pages.len(),
        2,
        "the page named --no-ovis-spec and page.jpg"
    );
}
