//! The `LaunchAgent` plist, written and removed under a temporary home.
//! Never the real one: every function takes the home directory it works
//! below. The plist is checked by macOS's own `plutil`, never loaded.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

use super::{AgentError, AgentSpec, LABEL, LOG_FILE, Plan, plist_xml, remove_plist, write_plist};
use crate::testdir::Scratch;

const EXE: &str = "/Applications/scand/scand";
const LOG: &str = "/Users/Shared/Library/Logs/scand/scand.log";

fn spec(exe: &str, config: Option<&str>) -> AgentSpec {
    AgentSpec {
        label: LABEL.to_owned(),
        exe: PathBuf::from(exe),
        config: config.map(PathBuf::from),
        log_file: PathBuf::from(LOG),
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
    assert_eq!(
        json["ProgramArguments"],
        serde_json::json!([EXE, "daemon", "--log-file", LOG])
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
    assert_eq!(json["ExitTimeOut"], 630);
    assert_eq!(json.as_object().unwrap().len(), 8, "{json}");
}

#[test]
fn a_config_file_is_passed_to_the_daemon() {
    let json = plist_as_json(&plist_xml(&spec(EXE, Some("/Users/Shared/scand.json"))));
    assert_eq!(
        json["ProgramArguments"],
        serde_json::json!([
            EXE,
            "daemon",
            "--log-file",
            LOG,
            "--config",
            "/Users/Shared/scand.json"
        ])
    );
}

#[test]
fn paths_with_xml_metacharacters_and_spaces_survive_a_round_trip() {
    let nasty = "/Users/Shared/a & b/<x>/\"q\" 'p'/scand";
    let json = plist_as_json(&plist_xml(&spec(nasty, Some("/c & d/<e>.json"))));
    assert_eq!(json["ProgramArguments"][0], nasty);
    assert_eq!(json["ProgramArguments"][5], "/c & d/<e>.json");
}

#[test]
fn the_plan_puts_the_plist_and_the_log_below_home_and_the_exit_timeout_after_the_wait() {
    let plan = Plan::below(Path::new("/Users/Shared/home"));
    assert_eq!(
        plan.plist_path,
        PathBuf::from("/Users/Shared/home/Library/LaunchAgents/com.hughescr.scand.plist")
    );
    assert_eq!(
        plan.log_file(),
        PathBuf::from("/Users/Shared/home/Library/Logs/scand").join(LOG_FILE)
    );
    let spec = plan.spec(Path::new(EXE), None, 120).unwrap();
    assert_eq!(spec.exit_timeout, 150, "the shutdown wait plus 30 s");
    assert_eq!(spec.log_file, plan.log_file());
}

#[test]
fn writing_makes_the_log_directory_and_a_private_plist_and_replaces_an_older_one() {
    let dir = Scratch::new("agent-write");
    let home = dir.path("home");
    fs::create_dir(&home).unwrap();
    let plan = Plan::below(&home);
    let old = plan.spec(Path::new("/old/scand"), None, 600).unwrap();
    write_plist(&plan, &plist_xml(&old)).unwrap();
    let new = plan.spec(Path::new("/new/scand"), None, 600).unwrap();
    write_plist(&plan, &plist_xml(&new)).unwrap();
    let json = plist_as_json(&fs::read_to_string(&plan.plist_path).unwrap());
    assert_eq!(json["ProgramArguments"][0], "/new/scand");
    assert_eq!(
        fs::metadata(&plan.plist_path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert!(plan.log_dir.is_dir());
    assert_eq!(
        dir.names_in(&home.join("Library/LaunchAgents")),
        ["com.hughescr.scand.plist"],
        "no temporary file is left"
    );
    assert!(remove_plist(&plan).unwrap());
    assert!(!plan.plist_path.exists());
    assert!(!remove_plist(&plan).unwrap(), "removing it twice is fine");
}

#[test]
fn a_relative_program_path_is_refused_because_launchd_would_run_it_from_nowhere() {
    let plan = Plan::below(Path::new("/Users/Shared/home"));
    let err = plan
        .spec(Path::new("target/debug/scand"), None, 600)
        .unwrap_err();
    assert!(matches!(err, AgentError::NoExe(_)), "{err}");
}

#[test]
fn a_path_with_a_control_character_or_not_utf8_is_refused_not_altered() {
    use std::os::unix::ffi::OsStrExt;
    let plan = Plan::below(Path::new("/Users/Shared/home"));
    for exe in ["/opt/sc\nand", "/opt/sc\u{7}and", "/opt/sc\u{9b}and"] {
        let err = plan.spec(Path::new(exe), None, 600).unwrap_err();
        assert!(matches!(err, AgentError::BadPath(_)), "{exe:?}: {err}");
    }
    assert!(matches!(
        plan.spec(Path::new(EXE), Some(Path::new("/c\r.json")), 600)
            .unwrap_err(),
        AgentError::BadPath(_)
    ));
    let not_utf8 = Path::new(std::ffi::OsStr::from_bytes(b"/opt/\xff/scand"));
    assert!(matches!(
        plan.spec(not_utf8, None, 600).unwrap_err(),
        AgentError::BadPath(_)
    ));
    let weird = Plan::below(Path::new("/Users/ho\tme"));
    assert!(matches!(
        weird.spec(Path::new(EXE), None, 600).unwrap_err(),
        AgentError::BadPath(_)
    ));
}

#[test]
fn shell_quoting_leaves_plain_paths_and_quotes_the_rest() {
    assert_eq!(super::shell_quote("/plain/path.plist"), "/plain/path.plist");
    assert_eq!(super::shell_quote("a b"), "'a b'");
    assert_eq!(super::shell_quote("$(x)"), "'$(x)'");
    assert_eq!(super::shell_quote("it's"), "'it'\\''s'");
}

#[test]
fn directories_others_can_write_to_and_a_symlinked_log_file_are_refused() {
    let dir = Scratch::new("agent-trust");
    let home = dir.path("home");
    fs::create_dir(&home).unwrap();
    let plan = Plan::below(&home);
    let xml = plist_xml(&plan.spec(Path::new(EXE), None, 600).unwrap());
    let agents = home.join("Library/LaunchAgents");
    fs::create_dir_all(&agents).unwrap();
    fs::set_permissions(&agents, fs::Permissions::from_mode(0o777)).unwrap();
    let err = write_plist(&plan, &xml).unwrap_err();
    assert!(matches!(err, AgentError::Untrusted { .. }), "{err}");
    assert!(dir.names_in(&agents).is_empty());
    fs::set_permissions(&agents, fs::Permissions::from_mode(0o755)).unwrap();

    let logs = home.join("Library/Logs/scand");
    fs::set_permissions(&logs, fs::Permissions::from_mode(0o777)).unwrap();
    let err = write_plist(&plan, &xml).unwrap_err();
    assert!(matches!(err, AgentError::Untrusted { .. }), "{err}");
    fs::set_permissions(&logs, fs::Permissions::from_mode(0o700)).unwrap();

    std::os::unix::fs::symlink(dir.path("elsewhere"), logs.join(LOG_FILE)).unwrap();
    let err = write_plist(&plan, &xml).unwrap_err();
    assert!(matches!(err, AgentError::Untrusted { .. }), "{err}");
    fs::remove_file(logs.join(LOG_FILE)).unwrap();
    assert!(write_plist(&plan, &xml).is_ok());
}
