//! The login job's property list, checked by macOS's own `plutil`, never
//! registered or loaded.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

use super::{LABEL, LOG_ARG, LOG_FILE, PLIST_NAME, expand_home, log_file, plist_xml};
use crate::testdir::Scratch;

/// The plist as JSON, through macOS's own `plutil` (so it is a plist that
/// launchd's parser reads, not just text that looks like one).
pub(crate) fn plist_as_json(xml: &str) -> Value {
    let dir = Scratch::new("plist");
    let path = dir.path("t.plist");
    fs::write(&path, xml).unwrap();
    let lint = Command::new("plutil")
        .arg("-lint")
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        lint.status.success(),
        "plutil -lint: {}{}",
        String::from_utf8_lossy(&lint.stdout),
        String::from_utf8_lossy(&lint.stderr)
    );
    let out = Command::new("plutil")
        .args(["-convert", "json", "-o", "-"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn the_plist_is_valid_and_has_the_keys_launchd_needs() {
    let xml = plist_xml("Contents/MacOS/scand", "com.rungie.scand");
    assert!(
        xml.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"),
        "{xml}"
    );
    assert!(xml.contains("<!DOCTYPE plist"), "{xml}");
    let json = plist_as_json(&xml);
    assert_eq!(json["Label"], "com.rungie.scand");
    assert_eq!(json["BundleProgram"], "Contents/MacOS/scand");
    assert_eq!(
        json["ProgramArguments"],
        serde_json::json!([
            "scand",
            "daemon",
            "--log-file",
            "~/Library/Logs/scand/scand.log"
        ])
    );
    assert_eq!(
        json["AssociatedBundleIdentifiers"],
        serde_json::json!(["com.rungie.scand"])
    );
    assert_eq!(json["RunAtLoad"], true);
    // Started again after a crash or an error exit, not after a clean stop,
    // and at most twice a minute.
    assert_eq!(
        json["KeepAlive"],
        serde_json::json!({"SuccessfulExit": false})
    );
    assert_eq!(json["ThrottleInterval"], 30);
    assert_eq!(json["ProcessType"], "Interactive");
    assert_eq!(json["LimitLoadToSessionType"], "Aqua");
    // The daemon opens its log file itself (`--log-file`), owner only.
    assert!(json.get("StandardOutPath").is_none(), "{json}");
    assert!(json.get("StandardErrorPath").is_none(), "{json}");
    // The longest shutdown wait plus 30 s, whatever one account configures.
    assert_eq!(json["ExitTimeOut"], 630);
    assert_eq!(json.as_object().unwrap().len(), 10, "{json}");
    // Nothing of one account's: no absolute home path.
    assert!(!xml.contains("/Users/"), "{xml}");
}

#[test]
fn the_label_the_plist_name_and_the_main_program_agree() {
    assert_eq!(PLIST_NAME, format!("{LABEL}.plist"));
    // The main program registers the job by the same names.
    let swift = include_str!("../../bridge/scand-app/main.swift");
    assert!(
        swift.contains(&format!("let jobLabel = \"{LABEL}\"")),
        "bridge/scand-app/main.swift names another label"
    );
    assert!(
        swift.contains(&format!("let jobPlistName = \"{PLIST_NAME}\"")),
        "bridge/scand-app/main.swift names another property list"
    );
}

#[test]
fn the_log_path_is_below_the_home_of_whoever_runs_the_job() {
    assert_eq!(
        log_file(Path::new("/Users/Shared/home")),
        PathBuf::from("/Users/Shared/home/Library/Logs/scand").join(LOG_FILE)
    );
    let home = Path::new("/Users/Shared/home");
    assert_eq!(
        expand_home(Path::new(LOG_ARG), Some(home)),
        Some(log_file(home))
    );
    assert_eq!(expand_home(Path::new(LOG_ARG), None), None);
    // Any other path is used as given.
    assert_eq!(
        expand_home(Path::new("/var/log/x.log"), None),
        Some(PathBuf::from("/var/log/x.log"))
    );
    assert_eq!(
        expand_home(Path::new("~other/x.log"), Some(home)),
        Some(PathBuf::from("~other/x.log"))
    );
}

#[test]
fn shell_quoting_leaves_plain_paths_and_quotes_the_rest() {
    assert_eq!(super::shell_quote("/plain/path.plist"), "/plain/path.plist");
    assert_eq!(super::shell_quote("a b"), "'a b'");
    assert_eq!(super::shell_quote("$(x)"), "'$(x)'");
    assert_eq!(super::shell_quote("it's"), "'it'\\''s'");
}
