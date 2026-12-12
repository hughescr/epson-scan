//! `scand daemon`, `install-agent` and `uninstall-agent` as the owner runs
//! them: the real binary, a temporary HOME, and (for the watch) an in-process
//! TLS server standing in for the scanner's eSCL status port. Nothing here
//! touches the real home directory, the real `LaunchAgents` folder, a real
//! scanner or the network beyond loopback.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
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
    assert_eq!(json["notify"], false);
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
        (
            &["install-agent", "--config", "--dry-run"],
            "usage: scand install-agent",
        ),
        (
            &["install-agent", "--config", ""],
            "usage: scand install-agent",
        ),
    ] {
        let o = run(&home, args);
        assert_eq!(o.status.code(), Some(2), "{args:?}: {}", err(&o));
        let text = err(&o);
        assert!(text.contains(usage), "{args:?}: {text}");
        assert!(text.contains("needs a value"), "{args:?}: {text}");
    }
}

// ---- the agent ----------------------------------------------------------------------------------------------

#[test]
fn install_agent_dry_run_prints_the_plist_and_commands_and_writes_nothing() {
    let home = Home::new("agent-dry");
    let o = run(&home, &["install-agent", "--dry-run"]);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    let text = out(&o);
    assert!(
        text.contains("<key>Label</key>") && text.contains("com.hughescr.scand"),
        "{text}"
    );
    assert!(
        text.contains("<key>RunAtLoad</key>") && text.contains("<key>KeepAlive</key>"),
        "{text}"
    );
    assert!(
        text.contains(BIN)
            || text.contains(Path::new(BIN).canonicalize().unwrap().to_str().unwrap()),
        "{text}"
    );
    assert!(text.contains("launchctl bootstrap gui/"), "{text}");
    assert!(text.contains("launchctl bootout gui/"), "{text}");
    assert!(text.contains("Library/Logs/scand/scand.log"), "{text}");
    assert!(
        home.names().is_empty(),
        "a dry run writes nothing: {:?}",
        home.names()
    );
}

#[test]
fn uninstall_agent_removes_the_plist_below_home_and_says_the_bootout_command() {
    let home = Home::new("agent-uninstall");
    let agents = home.path("Library/LaunchAgents");
    fs::create_dir_all(&agents).unwrap();
    let plist = agents.join("com.hughescr.scand.plist");
    fs::write(&plist, "<plist/>").unwrap();
    let o = run(&home, &["uninstall-agent"]);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    assert!(!plist.exists());
    assert!(out(&o).contains("launchctl bootout gui/"), "{}", out(&o));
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

/// `scand worker` as the daemon runs it: it says hello, runs the job it is
/// sent (here one whose scanner does not answer, so nothing is loaded and
/// Vision is never asked), answers with the job's end on one line, waits
/// for the next, and ends when its input closes.
#[test]
fn the_job_worker_runs_a_job_line_and_ends_when_its_input_closes() {
    use std::io::BufRead;
    let home = Home::new("worker");
    let out_dir = home.path("out");
    fs::create_dir(&out_dir).unwrap();
    let spool = home.path("spool");
    let mut child = scand(
        &home,
        &[
            "worker",
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--spool-dir",
            spool.to_str().unwrap(),
            "--name-model",
            "none",
        ],
    )
    .stdin(Stdio::piped())
    .spawn()
    .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
    let hello: serde_json::Value = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
    assert_eq!(hello["type"], "hello");
    assert_eq!(hello["protocol"], 1);
    let port = closed_port();
    writeln!(stdin, r#"{{"type":"job","addr":"127.0.0.1:{port}"}}"#).unwrap();
    let end: serde_json::Value = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
    assert_eq!(end["type"], "end", "{end}");
    assert_eq!(
        end["result"]["scan"]["failed"]["kind"], "unreachable",
        "{end}"
    );
    assert_eq!(end["restart"], serde_json::Value::Null);
    // The worker lives on for the next job until its input closes.
    thread::sleep(Duration::from_millis(300));
    assert!(child.try_wait().unwrap().is_none(), "it ended on its own");
    drop(stdin);
    let status = wait_for(&mut child, Duration::from_secs(5)).unwrap_or_else(|| {
        let _ = child.kill();
        panic!("the worker did not end when its input closed");
    });
    assert_eq!(status.code(), Some(0));
    let log = read_all(child.stderr.take().unwrap());
    assert!(log.contains("connecting to the scanner"), "{log}");
    assert!(
        !log.contains("ahead of the pages"),
        "nothing was loaded: {log}"
    );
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
