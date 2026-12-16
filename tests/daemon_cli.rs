//! `scand daemon`, its job worker, `install`, `uninstall` and `status` as the
//! owner runs them: the real binary, a temporary HOME, and (for the watch) an in-process
//! TLS server standing in for the scanner's eSCL status port. Nothing here
//! touches the real home directory, the real `/Applications`, launchd, the
//! login items, a real scanner or the network beyond loopback.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::{ServerConfig, ServerConnection, StreamOwned};

const BIN: &str = env!("CARGO_BIN_EXE_scand");

struct Home(PathBuf);

impl Home {
    fn new(tag: &str) -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "scand-cli-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir.canonicalize().unwrap())
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }

    fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&self.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scand(home: &Home, args: &[&str]) -> Command {
    let mut c = Command::new(BIN);
    c.args(args)
        .env("HOME", &home.0)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    c
}

fn run(home: &Home, args: &[&str]) -> Output {
    scand(home, args).output().unwrap()
}

fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

// ---- the configuration ---------------------------------------------------------------------------

#[test]
fn print_config_shows_the_defaults_below_home_and_creates_nothing() {
    let home = Home::new("print-defaults");
    let o = run(&home, &["daemon", "--print-config"]);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    let json: serde_json::Value = serde_json::from_str(&out(&o)).unwrap();
    assert_eq!(json["out_dir"], home.path("Desktop").to_str().unwrap());
    assert_eq!(
        json["spool_dir"],
        home.path("Library/Application Support/scand/spool")
            .to_str()
            .unwrap()
    );
    assert_eq!(json["settle_seconds"], 2.0);
    assert_eq!(json["appear_settle_seconds"], 0.0);
    assert_eq!(json["dpi"], 300);
    assert_eq!(json["notify"], "failures");
    assert_eq!(json["progress"], true);
    assert!(
        home.names().is_empty(),
        "printing the configuration wrote nothing"
    );
}

#[test]
fn print_config_applies_the_file_then_the_flags() {
    let home = Home::new("print-layers");
    let dir = home.path("Library/Application Support/scand");
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{"dpi": 600, "notify": true, "readers": ["lmstudio:a"], "settle_seconds": 8,
            "appear_settle_seconds": 1}"#,
    )
    .unwrap();
    let o = run(
        &home,
        &["daemon", "--print-config", "--dpi", "200", "--no-notify"],
    );
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    let json: serde_json::Value = serde_json::from_str(&out(&o)).unwrap();
    assert_eq!(json["dpi"], 200);
    assert_eq!(json["notify"], false);
    assert_eq!(json["readers"], serde_json::json!(["lmstudio:a"]));
    assert_eq!(json["settle_seconds"], 8.0);
    assert_eq!(json["appear_settle_seconds"], 1.0);
}

#[test]
fn an_empty_or_relative_home_is_no_home_for_the_engine_readers_default_model() {
    // Not a model folder relative to the working directory, which the load
    // check of the engines would not recognise as scand's.
    let home = Home::new("empty-home");
    for value in ["", "relative/home"] {
        let o = Command::new(BIN)
            .args(["daemon", "--print-config", "--reader", "engine:paddle"])
            .env("HOME", value)
            .current_dir(&home.0)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert_eq!(o.status.code(), Some(2), "HOME={value:?}: {}", out(&o));
        assert!(
            err(&o).contains("there is no home directory to find the default model in"),
            "HOME={value:?}: {}",
            err(&o)
        );
    }
}

#[test]
fn an_unknown_key_in_the_file_is_a_usage_error_naming_the_key() {
    let home = Home::new("print-unknown");
    let dir = home.path("Library/Application Support/scand");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), r#"{"settel_seconds": 3}"#).unwrap();
    let o = run(&home, &["daemon", "--print-config"]);
    assert_eq!(o.status.code(), Some(2));
    assert_eq!(out(&o), "");
    assert!(err(&o).contains("settel_seconds"), "{}", err(&o));
}

#[test]
fn bad_flags_are_usage_errors_with_the_usage_text() {
    let home = Home::new("bad-flags");
    for args in [
        &["daemon", "--bogus"][..],
        &["daemon", "--dpi", "abc"],
        &["daemon", "--duration", "0"],
        &["daemon", "--notify", "--no-notify"],
    ] {
        let o = run(&home, args);
        assert_eq!(o.status.code(), Some(2), "{args:?}");
        assert!(
            err(&o).contains("usage: scand daemon"),
            "{args:?}: {}",
            err(&o)
        );
    }
}

#[test]
fn a_value_option_refuses_an_empty_value_or_the_next_option() {
    let home = Home::new("empty-values");
    for (args, usage) in [
        (&["daemon", "--engine-dir", ""][..], "usage: scand daemon"),
        (
            &["daemon", "--engine-dir", "--notify"],
            "usage: scand daemon",
        ),
        (&["daemon", "--reader", "--notify"], "usage: scand daemon"),
        (&["daemon", "--out-dir", ""], "usage: scand daemon"),
        (&["install", "--engine", ""], "usage: scand install"),
        (&["install", "--from"], "usage: scand install"),
        (&["install", "--home", "--dry-run"], "usage: scand install"),
        (&["uninstall", "--home"], "usage: scand uninstall"),
        (&["status", "--home", ""], "usage: scand status"),
    ] {
        let o = run(&home, args);
        assert_eq!(o.status.code(), Some(2), "{args:?}: {}", err(&o));
        let text = err(&o);
        assert!(text.contains(usage), "{args:?}: {text}");
        assert!(text.contains("needs a value"), "{args:?}: {text}");
    }
}

// ---- the agent ----------------------------------------------------------------------------------------------

/// Stand-in model files (not the pinned ones) for both engines in
/// `<home>/<below>/paddle` and `…/ovis`.
fn stand_ins(home: &Home, below: &str) {
    for (name, files) in [
        (
            "paddle",
            &["config.json", "preprocessor_config.json", "tokenizer.json"][..],
        ),
        ("ovis", &["config.json", "tokenizer.json"]),
    ] {
        let dir = home.path(below).join(name);
        fs::create_dir_all(&dir).unwrap();
        for file in files {
            fs::write(dir.join(file), "{}").unwrap();
        }
        let mut weights = 2u64.to_le_bytes().to_vec();
        weights.extend_from_slice(b"{}weights");
        fs::write(dir.join("model.safetensors"), weights).unwrap();
    }
}

/// A built tree to install from (this test binary's `scand`, and two engine
/// servers that are shell scripts), and a configuration whose engine
/// readers name stand-in model folders of their own (`engine:<name>#dir`),
/// so that it loads and the install needs no model of scand's (none is
/// found, and `--no-download` keeps it from downloading). It names no
/// engine folder: the installed daemon finds the servers beside itself in
/// the app. `--home` keeps launchd, the registration and the real
/// `/Applications` out of it.
fn install_args(home: &Home) -> Vec<String> {
    stand_ins(home, "stand-ins");
    let support = home.path("Library/Application Support/scand");
    fs::create_dir_all(&support).unwrap();
    fs::set_permissions(&support, fs::Permissions::from_mode(0o700)).unwrap();
    let config = support.join("config.json");
    fs::write(
        &config,
        serde_json::json!({
            "readers": [
                format!("engine:paddle#{}", home.path("stand-ins/paddle").display()),
                format!("engine:ovis#{}", home.path("stand-ins/ovis").display()),
            ],
        })
        .to_string(),
    )
    .unwrap();
    fs::set_permissions(&config, fs::Permissions::from_mode(0o600)).unwrap();
    build_args(home)
}

/// A built tree below `home`: this test's `scand`, a stand-in for the
/// window's program (a copy of `scand`: a real Mach-O to sign, never run
/// here), and the icon from the checkout. The name model program and the
/// menu bar helper are left out (each is a warning).
fn built_tree(home: &Home) -> PathBuf {
    let from = home.path("build");
    fs::create_dir_all(&from).unwrap();
    fs::copy(BIN, from.join("scand")).unwrap();
    fs::copy(BIN, from.join("scand-app")).unwrap();
    fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/app-icon/Scand.icns"),
        from.join("Scand.icns"),
    )
    .unwrap();
    from
}

/// The install command line for a built tree below `home`.
fn build_args(home: &Home) -> Vec<String> {
    let engines = home.path("engines-build");
    fs::create_dir_all(&engines).unwrap();
    for name in ["paddle-serve", "ovis-serve"] {
        let path = engines.join(name);
        fs::write(&path, "#!/bin/sh\n").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let from = built_tree(home);
    [
        "install",
        "--home",
        home.0.to_str().unwrap(),
        "--from",
        from.to_str().unwrap(),
        "--engine",
        engines.join("paddle-serve").to_str().unwrap(),
        "--engine",
        engines.join("ovis-serve").to_str().unwrap(),
        "--no-sign",
        "--no-download",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect()
}

fn run_owned(home: &Home, args: &[String]) -> Output {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    run(home, &args)
}

#[test]
fn install_puts_the_service_below_home_runs_twice_harmlessly_and_uninstalls() {
    let home = Home::new("install");
    let args = install_args(&home);
    let o = run_owned(&home, &args);
    assert_eq!(o.status.code(), Some(0), "{}{}", out(&o), err(&o));
    let support = home.path("Library/Application Support/scand");
    let app = home.path("Applications/Scand.app");
    // The command is a link to the service in the app, which `scand
    // install` signed ad hoc with codesign, inside out, and verified.
    let scand = support.join("bin/scand");
    assert_eq!(
        fs::read_link(&scand).unwrap(),
        app.join("Contents/MacOS/scand")
    );
    assert!(app.join("Contents/MacOS/paddle-serve").is_file());
    assert!(app.join("Contents/MacOS/ovis-serve").is_file());
    let verify = Command::new("codesign")
        .args(["--verify", "--strict", "--deep"])
        .arg(&app)
        .output()
        .unwrap();
    assert!(
        verify.status.success(),
        "{}",
        String::from_utf8_lossy(&verify.stderr)
    );
    let config: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(support.join("config.json")).unwrap()).unwrap();
    assert!(
        config["readers"][0]
            .as_str()
            .unwrap()
            .starts_with("engine:paddle#"),
        "the configuration is kept: {config}"
    );
    // The login job is in the app, not in ~/Library/LaunchAgents.
    let plist = app.join("Contents/Library/LaunchAgents/com.rungie.scand.plist");
    let lint = Command::new("plutil")
        .arg("-lint")
        .arg(&plist)
        .output()
        .unwrap();
    assert!(
        lint.status.success(),
        "{}",
        String::from_utf8_lossy(&lint.stdout)
    );
    assert!(!home.path("Library/LaunchAgents").exists());
    let text = out(&o);
    assert!(text.contains("launchd is not used"), "{text}");
    assert!(text.contains("Library/Logs/scand/scand.log"), "{text}");
    assert!(
        text.contains("Models (pinned") && text.contains("Not downloading (--no-download)"),
        "{text}"
    );

    // The installed daemon loads the configuration, which the install kept
    // as it was.
    let printed = Command::new(&scand)
        .args(["daemon", "--print-config"])
        .env("HOME", &home.0)
        .output()
        .unwrap();
    assert_eq!(printed.status.code(), Some(0), "{}", err(&printed));

    // Again: nothing to do.
    let o = run_owned(&home, &args);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    assert!(out(&o).contains("up to date"), "{}", out(&o));

    let home_arg = home.0.to_str().unwrap().to_owned();
    let o = run(&home, &["status", "--home", &home_arg]);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    assert!(out(&o).contains("Installed:     scand"), "{}", out(&o));
    // scand's model folder holds no model (the readers name their own).
    assert!(out(&o).contains("paddle  missing"), "{}", out(&o));

    let o = run(&home, &["uninstall", "--home", &home_arg]);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    assert!(fs::symlink_metadata(&scand).is_err() && !app.exists());
    assert!(!support.join("models").exists(), "{}", out(&o));
    assert!(
        support.join("config.json").exists(),
        "the configuration stays"
    );
    let o = run(&home, &["uninstall", "--home", &home_arg, "--purge"]);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    assert!(!support.exists(), "{}", out(&o));
}

#[test]
fn an_install_or_uninstall_is_refused_while_another_runs() {
    let home = Home::new("install-locked");
    let args = install_args(&home);
    // Another install or uninstall holds the command lock (this process
    // stands in for it).
    let held = scand::models::command_lock(&home.0).unwrap();
    let o = run_owned(&home, &args);
    assert_eq!(o.status.code(), Some(1), "{}", out(&o));
    assert!(
        err(&o).contains("another scand install or uninstall is running"),
        "{}",
        err(&o)
    );
    let home_arg = home.0.to_str().unwrap().to_owned();
    let o = run(&home, &["uninstall", "--home", &home_arg]);
    assert_eq!(o.status.code(), Some(1), "{}", out(&o));
    assert!(
        err(&o).contains("another scand install or uninstall is running"),
        "{}",
        err(&o)
    );
    let support = home.path("Library/Application Support/scand");
    assert!(!support.join("bin").exists() && !support.join("models").exists());
    drop(held);
    let o = run_owned(&home, &args);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
}

#[test]
fn an_install_dry_run_writes_nothing() {
    let home = Home::new("install-dry");
    let mut args = install_args(&home);
    args.push("--dry-run".to_owned());
    let before = home.names();
    let o = run_owned(&home, &args);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    assert!(out(&o).contains("Dry run"), "{}", out(&o));
    assert_eq!(home.names(), before);
}

#[test]
fn an_install_whose_default_readers_lack_their_models_changes_nothing() {
    // No configuration: the one an install writes reads engine:paddle and
    // engine:ovis from scand's model folder. Nothing is there, and nothing
    // may be downloaded: the install stops before the programs.
    let home = Home::new("install-no-models");
    let args = build_args(&home);
    let o = run_owned(&home, &args);
    assert_ne!(o.status.code(), Some(0), "{}", out(&o));
    assert!(
        err(&o).contains("engine:paddle and engine:ovis need their model"),
        "{}",
        err(&o)
    );
    let support = home.path("Library/Application Support/scand");
    assert!(!support.join("bin/scand").exists());
    assert!(!support.join("config.json").exists());
    assert!(!home.path("Applications").exists());

    // Stand-ins put in scand's model folder by hand (they do not verify):
    // refused as well, and left as they are.
    let home = Home::new("install-stand-ins");
    stand_ins(&home, "Library/Application Support/scand/models");
    let args = build_args(&home);
    let o = run_owned(&home, &args);
    assert_ne!(o.status.code(), Some(0), "{}", out(&o));
    assert!(err(&o).contains("did not make"), "{}", err(&o));
    let support = home.path("Library/Application Support/scand");
    assert!(!support.join("bin/scand").exists());
    assert_eq!(
        fs::read(support.join("models/paddle/config.json")).unwrap(),
        b"{}"
    );
}

// ---- running ----------------------------------------------------------------------------------------------------

fn closed_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn wait_for(child: &mut Child, limit: Duration) -> Option<std::process::ExitStatus> {
    let started = Instant::now();
    while started.elapsed() < limit {
        if let Some(status) = child.try_wait().unwrap() {
            return Some(status);
        }
        thread::sleep(Duration::from_millis(50));
    }
    None
}

fn read_all(mut pipe: impl Read) -> String {
    let mut text = String::new();
    pipe.read_to_string(&mut text).unwrap();
    text
}

/// A `scand worker` as the daemon runs it, greeted and configured: its
/// input, its messages, and the process.
struct Worker {
    child: Child,
    stdin: Option<std::process::ChildStdin>,
    lines: std::io::Lines<std::io::BufReader<std::process::ChildStdout>>,
}

impl Worker {
    /// Start a worker below `home` with `spool` and `out_dir`, read its
    /// hello and send the configuration.
    fn start(home: &Home, spool: &Path, out_dir: &Path) -> Self {
        use std::io::BufRead;
        let mut child = scand(home, &["worker"])
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
        let hello: serde_json::Value =
            serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
        assert_eq!(hello["type"], "hello");
        assert_eq!(hello["protocol"], 3);
        // No notices and no progress item: a test never posts a
        // notification or shows a menu bar item (the job connects to a
        // scanner, and the helper of this build is beside the worker).
        let config = serde_json::json!({
            "type": "config",
            "config": {"out_dir": out_dir, "spool_dir": spool, "name_model": null,
                       "notify": false, "progress": false},
            "log_file": null,
        });
        writeln!(stdin, "{config}").unwrap();
        Self {
            child,
            stdin: Some(stdin),
            lines,
        }
    }

    fn send(&mut self, line: &str) {
        writeln!(self.stdin.as_mut().unwrap(), "{line}").unwrap();
    }

    fn next(&mut self) -> serde_json::Value {
        serde_json::from_str(&self.lines.next().unwrap().unwrap()).unwrap()
    }

    fn pid(&self) -> rustix::process::Pid {
        rustix::process::Pid::from_raw(i32::try_from(self.child.id()).unwrap()).unwrap()
    }

    /// Wait for it to end, or kill it and fail.
    fn ended(&mut self, limit: Duration, what: &str) -> std::process::ExitStatus {
        wait_for(&mut self.child, limit).unwrap_or_else(|| {
            let _ = self.child.kill();
            let _ = self.child.wait();
            panic!("the worker did not end: {what}");
        })
    }

    fn log(&mut self) -> String {
        read_all(self.child.stderr.take().unwrap())
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// A scanner that accepts the connection and then says nothing, as one
/// that is feeding a long stack: the job stays in its scan until the test
/// ends the connection.
struct SilentScanner {
    port: u16,
    accepted: std::sync::mpsc::Receiver<TcpStream>,
}

impl SilentScanner {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, accepted) = std::sync::mpsc::channel();
        thread::spawn(move || {
            for tcp in listener.incoming().flatten() {
                if tx.send(tcp).is_err() {
                    return;
                }
            }
        });
        Self { port, accepted }
    }

    fn job_line(&self) -> String {
        format!(r#"{{"type":"job","addr":"127.0.0.1:{}"}}"#, self.port)
    }

    /// The connection of the next job, once it is made.
    fn connection(&self) -> TcpStream {
        self.accepted
            .recv_timeout(Duration::from_secs(20))
            .expect("the job connected to the scanner")
    }
}

fn lease_state(spool: &Path) -> scand::daemon::lease::State {
    scand::daemon::lease::probe(&scand::daemon::lease::worker_lease(spool)).unwrap()
}

/// `scand worker` as the daemon runs it: it says hello, takes its
/// configuration, runs the job it is sent (here one whose scanner does not
/// answer, so nothing is loaded and Vision is never asked), answers with
/// the job's end on one line, waits for the next, and ends when its input
/// closes.
#[test]
fn the_job_worker_runs_a_job_line_and_ends_when_its_input_closes() {
    let home = Home::new("worker");
    let out_dir = home.path("out");
    fs::create_dir(&out_dir).unwrap();
    let spool = home.path("spool");
    let mut worker = Worker::start(&home, &spool, &out_dir);
    let port = closed_port();
    worker.send(&format!(r#"{{"type":"job","addr":"127.0.0.1:{port}"}}"#));
    let end = worker.next();
    assert_eq!(end["type"], "end", "{end}");
    assert_eq!(
        end["result"]["scan"]["failed"]["kind"], "unreachable",
        "{end}"
    );
    assert_eq!(end["restart"], serde_json::Value::Null);
    // The lease was let go before the end was sent.
    assert_eq!(lease_state(&spool), scand::daemon::lease::State::Free);
    // The worker lives on for the next job until its input closes.
    thread::sleep(Duration::from_millis(300));
    assert!(
        worker.child.try_wait().unwrap().is_none(),
        "it ended on its own"
    );
    worker.stdin = None;
    let status = worker.ended(Duration::from_secs(5), "its input closed");
    assert_eq!(status.code(), Some(0));
    let log = worker.log();
    assert!(log.contains("connecting to the scanner"), "{log}");
    assert!(
        !log.contains("ahead of the pages"),
        "nothing was loaded: {log}"
    );
}

/// The daemon disappears (its end of the worker's input closes) while a
/// scan feeds: the worker takes it as a stop, never cuts the scan off,
/// holds the worker lease until the scan is over and it has ended, and
/// then ends on its own.
#[test]
fn a_worker_whose_daemon_disappears_mid_scan_finishes_the_scan_and_ends_holding_the_lease() {
    let home = Home::new("worker-orphan");
    let out_dir = home.path("out");
    fs::create_dir(&out_dir).unwrap();
    let spool = home.path("spool");
    let scanner = SilentScanner::start();
    let mut worker = Worker::start(&home, &spool, &out_dir);
    worker.send(&scanner.job_line());
    let connection = scanner.connection();
    let held = scand::daemon::lease::State::Held(Some(worker.child.id()));
    assert_eq!(lease_state(&spool), held, "the job holds the lease");
    // The daemon is gone.
    worker.stdin = None;
    thread::sleep(Duration::from_millis(1500));
    assert!(
        worker.child.try_wait().unwrap().is_none(),
        "the scan was cut off"
    );
    assert_eq!(
        lease_state(&spool),
        held,
        "the lease is held while it scans"
    );
    // The scanner is done (here: it ends the connection).
    drop(connection);
    let status = worker.ended(Duration::from_secs(30), "after its scan");
    assert_eq!(status.code(), Some(0));
    assert_eq!(lease_state(&spool), scand::daemon::lease::State::Free);
    // Its last message was still written (nobody read it).
    let end = worker.next();
    assert_eq!(end["type"], "end", "{end}");
}

/// A daemon's wait for a running scan ran out: the worker was asked to stop
/// (`SIGTERM`) and then lost its daemon, and goes on scanning with the job
/// spool locked. A new start-up worker on the same spool waits for the
/// lease before start-up recovery (so that job is finished as soon as the
/// old worker has ended, not skipped as busy), and does not open the
/// scanner meanwhile.
#[test]
fn a_new_start_up_waits_for_a_worker_still_scanning_after_the_stop_deadline() {
    let home = Home::new("worker-deadline");
    let out_dir = home.path("out");
    fs::create_dir(&out_dir).unwrap();
    let spool = home.path("spool");
    let scanner = SilentScanner::start();
    let mut old = Worker::start(&home, &spool, &out_dir);
    old.send(&scanner.job_line());
    let connection = scanner.connection();
    // The job's spool is locked by the old worker.
    let jobs: Vec<PathBuf> = fs::read_dir(&spool)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| !p.file_name().unwrap().to_string_lossy().starts_with('.'))
        .collect();
    assert_eq!(jobs.len(), 1, "{jobs:?}");
    rustix::process::kill_process(old.pid(), rustix::process::Signal::TERM).unwrap();
    old.stdin = None;
    thread::sleep(Duration::from_millis(500));
    assert!(
        old.child.try_wait().unwrap().is_none(),
        "the scan was cut off"
    );
    // The new daemon's start-up worker.
    let mut new = Worker::start(&home, &spool, &out_dir);
    new.send(r#"{"type":"startup"}"#);
    thread::sleep(Duration::from_millis(1500));
    assert!(
        new.child.try_wait().unwrap().is_none(),
        "the start-up worker waits"
    );
    assert!(
        scanner
            .accepted
            .recv_timeout(Duration::from_millis(100))
            .is_err(),
        "the scanner was not opened again"
    );
    assert_eq!(
        lease_state(&spool),
        scand::daemon::lease::State::Held(Some(old.child.id()))
    );
    // Once the lease is free the new one takes it and runs start-up
    // recovery, with Apple Vision's check (the lease's own tests show the
    // taking); this test stops it while it still waits.
    new.stdin = None;
    new.ended(Duration::from_secs(10), "its input closed while it waited");
    // The old worker's scan ends; it ends, and lets go of the lease.
    drop(connection);
    let status = old.ended(Duration::from_secs(30), "after its scan");
    assert_eq!(status.code(), Some(0));
    assert_eq!(lease_state(&spool), scand::daemon::lease::State::Free);
    let log = new.log();
    assert!(
        log.contains(&format!(
            "another job worker (process {}) still holds the worker lease",
            old.child.id()
        )),
        "{log}"
    );
}

#[test]
fn a_daemon_refuses_to_start_while_another_holds_the_spool() {
    let home = Home::new("two-daemons");
    let spool = home.path("spool");
    let out_dir = home.path("out");
    fs::create_dir(&out_dir).unwrap();
    // Another daemon on that spool (this process stands in for it).
    let _other = scand::daemon::lease::try_take(&scand::daemon::lease::daemon_lock(&spool))
        .unwrap()
        .unwrap();
    let port = closed_port().to_string();
    let o = run(
        &home,
        &[
            "daemon",
            "--no-notify",
            "--scanner-address",
            "127.0.0.1",
            "--escl-port",
            &port,
            "--spool-dir",
            spool.to_str().unwrap(),
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--pin-file",
            home.path("pin.json").to_str().unwrap(),
            "--duration",
            "5",
        ],
    );
    assert_eq!(o.status.code(), Some(1), "{}", err(&o));
    assert!(
        err(&o).contains(&format!(
            "another scand daemon (process {}) is running",
            std::process::id()
        )),
        "{}",
        err(&o)
    );
}

#[test]
fn the_daemon_writes_its_own_log_file_owner_only_and_refuses_a_link() {
    let home = Home::new("logfile");
    let logs = home.path("Logs/scand");
    let log = logs.join("scand.log");
    let port = closed_port().to_string();
    let args = |log: &Path| {
        vec![
            "daemon".to_owned(),
            "--no-notify".to_owned(),
            "--observe-only".to_owned(),
            "--scanner-address".to_owned(),
            "127.0.0.1".to_owned(),
            "--escl-port".to_owned(),
            port.clone(),
            "--pin-file".to_owned(),
            home.path("pin.json").to_string_lossy().into_owned(),
            "--log-file".to_owned(),
            log.to_string_lossy().into_owned(),
            "--duration".to_owned(),
            "1".to_owned(),
        ]
    };
    let o = run_owned(&home, &args(&log));
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    assert!(
        err(&o).is_empty(),
        "everything went to the file: {}",
        err(&o)
    );
    let text = fs::read_to_string(&log).unwrap();
    assert!(text.contains("daemon starting"), "{text}");
    assert_eq!(
        fs::metadata(&log).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(
        fs::metadata(&logs).unwrap().permissions().mode() & 0o777,
        0o700
    );
    // A link where the log should be: refused, and nothing written there.
    let elsewhere = home.path("elsewhere");
    fs::write(&elsewhere, "").unwrap();
    fs::remove_file(&log).unwrap();
    std::os::unix::fs::symlink(&elsewhere, &log).unwrap();
    let o = run_owned(&home, &args(&log));
    assert_eq!(o.status.code(), Some(1));
    assert!(err(&o).contains("symbolic link"), "{}", err(&o));
    assert_eq!(fs::read_to_string(&elsewhere).unwrap(), "");

    // As the login job names it (launchd expands nothing): `~/…` is below
    // this process's HOME.
    let o = run_owned(&home, &args(Path::new("~/Library/Logs/scand/scand.log")));
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    let text = fs::read_to_string(home.path("Library/Logs/scand/scand.log")).unwrap();
    assert!(text.contains("daemon starting"), "{text}");
    assert!(!Path::new("~").exists(), "no folder named ~ was made");
}

#[test]
fn sigterm_and_sigint_stop_the_daemon_cleanly() {
    for (name, signal) in [
        ("TERM", rustix::process::Signal::TERM),
        ("INT", rustix::process::Signal::INT),
    ] {
        let home = Home::new("signal");
        let port = closed_port().to_string();
        let pin = home.path("pin.json");
        let mut child = scand(
            &home,
            &[
                "daemon",
                "--no-notify",
                "--observe-only",
                "--scanner-address",
                "127.0.0.1",
                "--escl-port",
                &port,
                "--pin-file",
                pin.to_str().unwrap(),
            ],
        )
        .spawn()
        .unwrap();
        // Let it start and poll (and fail: nothing listens on the port).
        thread::sleep(Duration::from_millis(1200));
        assert!(
            child.try_wait().unwrap().is_none(),
            "SIG{name}: it is running until told to stop"
        );
        let pid = rustix::process::Pid::from_raw(i32::try_from(child.id()).unwrap()).unwrap();
        rustix::process::kill_process(pid, signal).unwrap();
        let status = wait_for(&mut child, Duration::from_secs(5)).unwrap_or_else(|| {
            let _ = child.kill();
            panic!("SIG{name}: the daemon did not stop within 5 s");
        });
        assert_eq!(status.code(), Some(0), "SIG{name}");
        let stderr = read_all(child.stderr.take().unwrap());
        assert!(stderr.contains("stopping"), "SIG{name}: {stderr}");
    }
}

#[test]
fn a_daemon_that_cannot_write_its_output_directory_says_so_and_exits_1() {
    let home = Home::new("outdir");
    let port = closed_port().to_string();
    let missing = home.path("no-such-dir");
    let pin = home.path("pin.json");
    let o = run(
        &home,
        &[
            "daemon",
            "--no-notify",
            "--scanner-address",
            "127.0.0.1",
            "--escl-port",
            &port,
            "--out-dir",
            missing.to_str().unwrap(),
            "--pin-file",
            pin.to_str().unwrap(),
            "--duration",
            "2",
        ],
    );
    assert_eq!(o.status.code(), Some(1), "{}", err(&o));
    assert!(
        err(&o).contains("--out-dir") || err(&o).contains("out_dir"),
        "{}",
        err(&o)
    );
}

// ---- watching a scanner (a TLS server on loopback) ----------------------------------------------------------------

struct StatusServer {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl StatusServer {
    fn start(adf: &'static str) -> Self {
        let rcgen::CertifiedKey { cert, signing_key } =
            rcgen::generate_simple_self_signed(vec!["Scanner.local".to_owned()]).unwrap();
        let key = PrivateKeyDer::from(PrivatePkcs8KeyDer::from(signing_key.serialize_der()));
        #[allow(deprecated)] // ring's provider lacks post-quantum key exchange; irrelevant here
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let config = Arc::new(
            ServerConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_no_client_auth()
                .with_single_cert(vec![cert.der().clone()], key)
                .unwrap(),
        );
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let handle = thread::spawn(move || {
            while !flag.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((tcp, _)) => answer(&config, tcp, adf),
                    Err(_) => thread::sleep(Duration::from_millis(20)),
                }
            }
        });
        Self {
            port,
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for StatusServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn answer(config: &Arc<ServerConfig>, tcp: TcpStream, adf: &str) {
    tcp.set_nonblocking(false).unwrap();
    tcp.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let mut tls = StreamOwned::new(ServerConnection::new(Arc::clone(config)).unwrap(), tcp);
    let mut got = Vec::new();
    let mut buf = [0_u8; 2048];
    while !got.windows(4).any(|w| w == b"\r\n\r\n") {
        match tls.read(&mut buf) {
            Ok(0) | Err(_) => return,
            Ok(n) => got.extend_from_slice(&buf[..n]),
        }
    }
    let request = String::from_utf8_lossy(&got);
    let body = if request.starts_with("GET /eSCL/ScannerStatus HTTP/1.1\r\n") {
        format!(
            "<scan:ScannerStatus xmlns:pwg=\"p\" xmlns:scan=\"s\"><pwg:State>Idle</pwg:State>\
             <scan:AdfState>{adf}</scan:AdfState></scan:ScannerStatus>"
        )
    } else {
        "not found".to_owned()
    };
    let _ = write!(
        tls,
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = tls.flush();
    tls.conn.send_close_notify();
    let _ = tls.flush();
}

#[test]
fn observe_only_prints_the_transitions_and_never_starts_a_job_or_writes_a_scan_directory() {
    let server = StatusServer::start("ScannerAdfLoaded");
    let home = Home::new("observe");
    let port = server.port.to_string();
    let pin = home.path("pin.json");
    let o = run(
        &home,
        &[
            "daemon",
            "--no-notify",
            "--observe-only",
            "--scanner-address",
            "127.0.0.1",
            "--escl-port",
            &port,
            "--pin-file",
            pin.to_str().unwrap(),
            "--appear-settle",
            "1",
            "--duration",
            "4",
        ],
    );
    let stderr = err(&o);
    assert_eq!(o.status.code(), Some(0), "{stderr}");
    assert!(stderr.contains("ScannerAppeared(Loaded)"), "{stderr}");
    assert!(stderr.contains("StartSettleTimer"), "{stderr}");
    assert!(stderr.contains("SettleExpired"), "{stderr}");
    assert!(stderr.contains("observe-only"), "{stderr}");
    assert!(out(&o).is_empty(), "{}", out(&o));
    // Only the certificate pin was written: no spool, no Desktop, no config.
    assert_eq!(home.names(), ["pin.json"], "{stderr}");
    let pin_text = fs::read_to_string(&pin).unwrap();
    assert!(pin_text.contains("sha256"), "{pin_text}");
}
