//! The engine reader settings in the daemon's configuration and in
//! `scand scan`: `engine_dir`, `paddle_max_dpi`, `ovis_max_pixels` and their
//! flags. No server is started.

use std::ffi::OsString;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use scand::config::{Config, Raw, parse_flags};
use scand::reader::engine::{DEFAULT_OVIS_MAX_PIXELS, DEFAULT_PADDLE_MAX_DPI};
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
