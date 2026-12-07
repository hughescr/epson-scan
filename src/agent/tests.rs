//! The `LaunchAgent` plist and install/uninstall under a temporary home. Never
//! the real one: every function takes the home directory it works below.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

use super::{AgentError, AgentSpec, LABEL, LOG_FILE, install, plist_xml, uninstall};
use crate::testdir::Scratch;

const EXE: &str = "/Applications/scand/scand";

fn spec(exe: &str, config: Option<&str>) -> AgentSpec {
    AgentSpec {
        label: LABEL.to_owned(),
        exe: PathBuf::from(exe),
        config: config.map(PathBuf::from),
        log_file: PathBuf::from("/Users/Shared/Library/Logs/scand/scand.log"),
        exit_timeout: 630,
    }
}

/// The plist as JSON, through macOS's own `plutil` (so it is a plist that
/// launchd's parser reads, not just text that looks like one).
fn plist_as_json(xml: &str) -> Value {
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

fn text(out: Vec<u8>) -> String {
    String::from_utf8(out).unwrap()
}

#[test]
fn the_plist_is_valid_and_has_the_keys_launchd_needs() {
    let xml = plist_xml(&spec(EXE, None));
    assert!(
        xml.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"),
        "{xml}"
    );
    assert!(xml.contains("<!DOCTYPE plist"), "{xml}");
    let json = plist_as_json(&xml);
    assert_eq!(json["Label"], "com.hughescr.scand");
    assert_eq!(json["ProgramArguments"], serde_json::json!([EXE, "daemon"]));
    assert_eq!(json["RunAtLoad"], true);
    assert_eq!(json["KeepAlive"], true);
    assert_eq!(
        json["StandardOutPath"],
        "/Users/Shared/Library/Logs/scand/scand.log"
    );
    assert_eq!(
        json["StandardErrorPath"],
        "/Users/Shared/Library/Logs/scand/scand.log"
    );
    assert_eq!(json["ExitTimeOut"], 630);
    assert_eq!(json.as_object().unwrap().len(), 7, "{json}");
}

#[test]
fn a_config_file_is_passed_to_the_daemon() {
    let json = plist_as_json(&plist_xml(&spec(EXE, Some("/Users/Shared/scand.json"))));
    assert_eq!(
        json["ProgramArguments"],
        serde_json::json!([EXE, "daemon", "--config", "/Users/Shared/scand.json"])
    );
}

#[test]
fn paths_with_xml_metacharacters_and_spaces_survive_a_round_trip() {
    let nasty = "/Users/Shared/a & b/<x>/\"q\" 'p'/scand";
    let json = plist_as_json(&plist_xml(&spec(nasty, Some("/c & d/<e>.json"))));
    assert_eq!(json["ProgramArguments"][0], nasty);
    assert_eq!(json["ProgramArguments"][3], "/c & d/<e>.json");
}

#[test]
fn a_dry_run_prints_the_plist_and_the_commands_and_writes_nothing() {
    let dir = Scratch::new("agent-dry");
    let home = dir.path("home");
    fs::create_dir(&home).unwrap();
    let mut out = Vec::new();
    let plan = install(Some(&home), Path::new(EXE), None, 501, true, &mut out).unwrap();
    assert_eq!(
        plan.plist_path,
        home.join("Library/LaunchAgents/com.hughescr.scand.plist")
    );
    assert_eq!(plan.log_dir, home.join("Library/Logs/scand"));
    assert!(
        dir.names_in(&home).is_empty(),
        "nothing was created in the home directory"
    );
    let out = text(out);
    assert!(out.contains("dry run"), "{out}");
    assert!(
        out.contains(&plan.plist_path.display().to_string()),
        "{out}"
    );
    assert!(out.contains("<key>RunAtLoad</key>"), "{out}");
    assert!(
        out.contains(&format!(
            "launchctl bootstrap gui/501 {}",
            plan.plist_path.display()
        )),
        "{out}"
    );
    assert!(
        out.contains("launchctl bootout gui/501/com.hughescr.scand"),
        "{out}"
    );
    assert!(
        out.contains(
            &home
                .join("Library/Logs/scand")
                .join(LOG_FILE)
                .display()
                .to_string()
        ),
        "{out}"
    );
}

#[test]
fn install_writes_the_plist_and_the_log_directory_and_prints_the_commands() {
    let dir = Scratch::new("agent-install");
    let home = dir.path("home");
    fs::create_dir(&home).unwrap();
    let mut out = Vec::new();
    let plan = install(
        Some(&home),
        Path::new(EXE),
        Some(Path::new("/c.json")),
        502,
        false,
        &mut out,
    )
    .unwrap();
    let xml = fs::read_to_string(&plan.plist_path).unwrap();
    let json = plist_as_json(&xml);
    assert_eq!(
        json["ProgramArguments"],
        serde_json::json!([EXE, "daemon", "--config", "/c.json"])
    );
    assert_eq!(
        json["StandardErrorPath"],
        home.join("Library/Logs/scand")
            .join(LOG_FILE)
            .to_str()
            .unwrap()
    );
    assert_eq!(
        fs::metadata(&plan.plist_path).unwrap().permissions().mode() & 0o777,
        0o644
    );
    assert!(plan.log_dir.is_dir());
    let out = text(out);
    assert!(!out.contains("dry run"), "{out}");
    assert!(out.contains("launchctl bootstrap gui/502"), "{out}");
    assert!(
        out.contains("launchctl bootout gui/502/com.hughescr.scand"),
        "{out}"
    );
    assert!(
        out.contains(EXE),
        "the owner is told which program the agent runs: {out}"
    );
    // Nothing but the plist is left in the agents directory.
    assert_eq!(
        dir.names_in(&home.join("Library/LaunchAgents")),
        ["com.hughescr.scand.plist"]
    );
}

#[test]
fn installing_again_replaces_the_plist() {
    let dir = Scratch::new("agent-reinstall");
    let home = dir.path("home");
    fs::create_dir(&home).unwrap();
    install(
        Some(&home),
        Path::new("/old/scand"),
        None,
        501,
        false,
        &mut Vec::new(),
    )
    .unwrap();
    let plan = install(
        Some(&home),
        Path::new("/new/scand"),
        None,
        501,
        false,
        &mut Vec::new(),
    )
    .unwrap();
    let json = plist_as_json(&fs::read_to_string(&plan.plist_path).unwrap());
    assert_eq!(json["ProgramArguments"][0], "/new/scand");
    assert_eq!(dir.names_in(&home.join("Library/LaunchAgents")).len(), 1);
}

#[test]
fn uninstall_removes_the_plist_keeps_the_logs_and_prints_the_bootout() {
    let dir = Scratch::new("agent-uninstall");
    let home = dir.path("home");
    fs::create_dir(&home).unwrap();
    let plan = install(
        Some(&home),
        Path::new(EXE),
        None,
        501,
        false,
        &mut Vec::new(),
    )
    .unwrap();
    fs::write(plan.log_dir.join(LOG_FILE), "old log\n").unwrap();
    let mut out = Vec::new();
    uninstall(Some(&home), 501, &mut out).unwrap();
    assert!(!plan.plist_path.exists());
    assert!(plan.log_dir.join(LOG_FILE).exists(), "the logs stay");
    let out = text(out);
    assert!(
        out.contains("launchctl bootout gui/501/com.hughescr.scand"),
        "{out}"
    );

    // Again: nothing to remove, still fine, and it says so.
    let mut out = Vec::new();
    uninstall(Some(&home), 501, &mut out).unwrap();
    assert!(text(out).contains("not installed"));
}

#[test]
fn without_a_home_directory_nothing_is_attempted() {
    assert!(matches!(
        install(None, Path::new(EXE), None, 501, false, &mut Vec::new()),
        Err(AgentError::NoHome)
    ));
    assert!(matches!(
        uninstall(None, 501, &mut Vec::new()),
        Err(AgentError::NoHome)
    ));
}

#[test]
fn a_relative_program_path_is_refused_because_launchd_would_run_it_from_nowhere() {
    let dir = Scratch::new("agent-relative");
    let home = dir.path("home");
    fs::create_dir(&home).unwrap();
    let err = install(
        Some(&home),
        Path::new("target/debug/scand"),
        None,
        501,
        false,
        &mut Vec::new(),
    )
    .unwrap_err();
    assert!(matches!(err, AgentError::NoExe(_)), "{err}");
    assert!(dir.names_in(&home).is_empty());
}
