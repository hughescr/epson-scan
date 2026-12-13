//! A measured run of the daemon and its job worker (ignored by default):
//! the real `scand` executable, Apple Vision and both engines, against a
//! scanner on loopback (a TLS status server whose feeder this run loads and
//! empties, and an ESC/I-2 server that serves the given JPEG pages at a set
//! pace from the fake scanner's scripts). It reports, per job, the time from
//! the scan's start to the published PDF and from the scan's end to the PDF,
//! the worker's own lines on what it loaded and how long that took, and the
//! memory of the daemon, the worker and the engine servers when idle, while a
//! job runs, and after the worker was released; and it checks that a job
//! that comes just as the worker is released still publishes.
//!
//! The engines read their models from their default folder, scand's model
//! folder below `HOME`, so that their load-time check runs as in service. A
//! scratch home prepared by the install provides it (the models found in
//! that home's `.lmstudio/models`, which may be APFS clones of the real
//! ones, and referred to without a copy):
//!
//! ```sh
//! ./install.sh --home "$H" --no-download --no-sign
//! S="$H/Library/Application Support/scand"
//! mkdir -p "$H/m" && cp "$S/bin/scand" "$H/m/scandm" && cp "$S/bin/scand-apple-name" "$H/m/"
//! HOME="$H" "$H/m/scandm" doctor --repair          # another name: its own Vision model
//! cargo test --release --lib --no-run              # then run the test binary itself:
//! HOME="$H" SCAND_MEASURE_BIN="$H/m/scandm" SCAND_MEASURE_ENGINES="$S/engines" \
//! SCAND_MEASURE_PAGES="$DIR/pages" target/release/deps/scand-<hash> \
//!     measure_idle_unloading --ignored --nocapture
//! ```
//!
//! Optional: `SCAND_MEASURE_IDLE` (the idle time, seconds, default 20) and
//! `SCAND_MEASURE_SIDE_SECONDS` (how long the fake scanner takes per side,
//! default 4). It runs `footprint` and `ps` on its own children only. Run it
//! outside any sandbox (Vision and Metal), with no other engine at work.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::{ServerConfig, ServerConnection, StreamOwned};

use crate::esci2::testutil::{Fake, ScanScript};
use crate::esci2::token::Side;

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} is not set")))
}

fn env_secs(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

// ---- the scanner's status page ------------------------------------------------------------------------

struct Status {
    port: u16,
    loaded: Arc<AtomicBool>,
}

fn status_server() -> Status {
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
    let port = listener.local_addr().unwrap().port();
    let loaded = Arc::new(AtomicBool::new(false));
    let feeder = Arc::clone(&loaded);
    thread::spawn(move || {
        for tcp in listener.incoming().flatten() {
            let adf = if feeder.load(Ordering::SeqCst) {
                "ScannerAdfLoaded"
            } else {
                "ScannerAdfEmpty"
            };
            answer(&config, tcp, adf);
        }
    });
    Status { port, loaded }
}

fn answer(config: &Arc<ServerConfig>, tcp: TcpStream, adf: &str) {
    let _ = tcp.set_read_timeout(Some(Duration::from_secs(3)));
    let Ok(conn) = ServerConnection::new(Arc::clone(config)) else {
        return;
    };
    let mut tls = StreamOwned::new(conn, tcp);
    let mut got = Vec::new();
    let mut buf = [0_u8; 2048];
    while !got.windows(4).any(|w| w == b"\r\n\r\n") {
        match tls.read(&mut buf) {
            Ok(0) | Err(_) => return,
            Ok(n) => got.extend_from_slice(&buf[..n]),
        }
    }
    let body = format!(
        "<scan:ScannerStatus xmlns:pwg=\"p\" xmlns:scan=\"s\"><pwg:State>Idle</pwg:State>\
         <scan:AdfState>{adf}</scan:AdfState></scan:ScannerStatus>"
    );
    let _ = write!(
        tls,
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = tls.flush();
    tls.conn.send_close_notify();
    let _ = tls.flush();
}

// ---- the scan connection --------------------------------------------------------------------------------

/// One scan the fake scanner served whole.
#[derive(Clone, Copy, Debug)]
struct Served {
    started: Instant,
    ended: Instant,
}

struct Scanner {
    port: u16,
    served: Arc<Mutex<Vec<Served>>>,
}

/// Each connection gets the whole scan, one side per page, sent at
/// `per_side` a side; a scan served whole empties the feeder.
fn scan_server(pages: Arc<Vec<Vec<u8>>>, per_side: Duration, feeder: Arc<AtomicBool>) -> Scanner {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let served = Arc::new(Mutex::new(Vec::new()));
    let record = Arc::clone(&served);
    thread::spawn(move || {
        for tcp in listener.incoming().flatten() {
            let (pages, record, feeder) =
                (Arc::clone(&pages), Arc::clone(&record), Arc::clone(&feeder));
            thread::spawn(move || {
                let started = Instant::now();
                if serve_scan(tcp, &pages, per_side) {
                    feeder.store(false, Ordering::SeqCst);
                    record.lock().unwrap().push(Served {
                        started,
                        ended: Instant::now(),
                    });
                }
            });
        }
    });
    Scanner { port, served }
}

/// Pump bytes between the socket and a scripted scanner; `true` once the
/// script was used up (a whole scan; the name lookup's session is not).
fn serve_scan(mut tcp: TcpStream, pages: &[Vec<u8>], per_side: Duration) -> bool {
    const CHUNK: usize = 16 * 1024;
    let mut script = ScanScript::new();
    for page in pages {
        script = script.side(Side::A, page, CHUNK);
    }
    let (mut fake, handle) = Fake::new(script.steps());
    let _ = tcp.set_read_timeout(Some(Duration::from_secs(30)));
    // A side is sent in chunks; each waits its share of the side's time.
    let chunks = pages.iter().map(|p| p.len().div_ceil(CHUNK)).sum::<usize>() / pages.len().max(1);
    let pause = per_side / u32::try_from(chunks.max(1)).unwrap_or(1);
    let mut buf = vec![0_u8; 256 * 1024];
    loop {
        // Everything the scanner has to say, paced like a scanner feeding.
        loop {
            match fake.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if n >= CHUNK / 2 {
                        thread::sleep(pause);
                    }
                    if tcp.write_all(&buf[..n]).is_err() {
                        return false;
                    }
                }
            }
        }
        match tcp.read(&mut buf) {
            Ok(0) | Err(_) => return handle.steps_left() == 0,
            Ok(n) => {
                let _ = fake.write(&buf[..n]);
            }
        }
    }
}

// ---- the daemon and its processes -----------------------------------------------------------------------

/// `pid`'s children.
fn children(pid: u32) -> Vec<u32> {
    let out = Command::new("pgrep")
        .args(["-P", &pid.to_string()])
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.trim().parse().ok())
        .collect()
}

fn command_name(pid: u32) -> String {
    let out = Command::new("ps")
        .args(["-o", "comm=", "-p", &pid.to_string()])
        .output()
        .unwrap();
    let name = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    Path::new(&name)
        .file_name()
        .map_or(name.clone(), |n| n.to_string_lossy().into_owned())
}

/// `footprint`'s total for `pid`, in MB, and `ps`'s resident size in MB.
fn memory(pid: u32) -> (f64, f64) {
    let out = Command::new("footprint")
        .arg(pid.to_string())
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    let footprint = text
        .lines()
        .find_map(|l| l.split("Footprint:").nth(1))
        .and_then(|rest| {
            let mut words = rest.split_whitespace();
            let n: f64 = words.next()?.parse().ok()?;
            Some(match words.next()? {
                "KB" => n / 1024.0,
                "GB" => n * 1024.0,
                _ => n,
            })
        })
        .unwrap_or(f64::NAN);
    let out = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
        .unwrap();
    let rss_kib: f64 = String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse()
        .unwrap_or(f64::NAN);
    (footprint, rss_kib / 1024.0)
}

/// The daemon and every process below it, with their memory, printed.
fn snapshot(label: &str, daemon: u32) -> Vec<(String, u32, f64, f64)> {
    let rows = snapshot_quiet(daemon);
    println!("memory, {label}:");
    for (name, pid, fp, rss) in &rows {
        println!("  {name:<14} {pid:>6}  footprint {fp:>8.1} MB  resident {rss:>8.1} MB");
    }
    rows
}

struct Log {
    path: PathBuf,
}

impl Log {
    fn text(&self) -> String {
        fs::read_to_string(&self.path).unwrap_or_default()
    }

    fn lines_after(&self, from: usize) -> Vec<String> {
        self.text().lines().skip(from).map(str::to_owned).collect()
    }

    fn count(&self) -> usize {
        self.text().lines().count()
    }

    /// Wait until a line after `from` contains `part`.
    fn wait_for(&self, from: usize, part: &str, limit: Duration) -> String {
        let until = Instant::now() + limit;
        loop {
            if let Some(line) = self
                .lines_after(from)
                .into_iter()
                .find(|l| l.contains(part))
            {
                return line;
            }
            assert!(
                Instant::now() < until,
                "no log line with {part:?} within {limit:?}:\n{}",
                self.lines_after(from).join("\n")
            );
            thread::sleep(Duration::from_millis(50));
        }
    }
}

fn pdfs(out: &Path) -> usize {
    fs::read_dir(out).map_or(0, |d| {
        d.flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "pdf"))
            .count()
    })
}

/// One job: load the feeder, wait for its PDF; the times from the scan's
/// start and end to the PDF, and the peak memory per process while it ran.
fn job(
    label: &str,
    status: &Status,
    scanner: &Scanner,
    out: &Path,
    daemon: u32,
    log: &Log,
) -> (f64, f64) {
    let from = log.count();
    let before = pdfs(out);
    let served_before = scanner.served.lock().unwrap().len();
    status.loaded.store(true, Ordering::SeqCst);
    let mut peak: Vec<(String, f64)> = Vec::new();
    let until = Instant::now() + Duration::from_mins(15);
    while pdfs(out) == before {
        assert!(Instant::now() < until, "no PDF for {label}");
        for (name, _, fp, _) in snapshot_quiet(daemon) {
            match peak.iter_mut().find(|(n, _)| *n == name) {
                Some((_, p)) => *p = p.max(fp),
                None => peak.push((name, fp)),
            }
        }
        thread::sleep(Duration::from_millis(250));
    }
    let published = Instant::now();
    let served = scanner.served.lock().unwrap()[served_before..].to_vec();
    let scan = served.first().copied().expect("a scan was served");
    let total = published.duration_since(scan.started).as_secs_f64();
    let after = published.duration_since(scan.ended).as_secs_f64();
    println!(
        "{label}: scan {:.1} s; scan start to PDF {total:.1} s; scan end to PDF {after:.1} s",
        scan.ended.duration_since(scan.started).as_secs_f64()
    );
    for line in log.lines_after(from) {
        if line.contains("ahead of the pages")
            || line.contains("job worker")
            || line.contains("published")
        {
            println!("  log: {line}");
        }
    }
    println!("  peak footprint while the job ran:");
    for (name, fp) in &peak {
        println!("    {name:<14} {fp:>8.1} MB");
    }
    (total, after)
}

/// The daemon and every process below it: name, id, footprint and resident
/// size (MB).
fn snapshot_quiet(daemon: u32) -> Vec<(String, u32, f64, f64)> {
    let mut rows = Vec::new();
    let mut queue = vec![daemon];
    while let Some(pid) = queue.pop() {
        let (fp, rss) = memory(pid);
        rows.push((command_name(pid), pid, fp, rss));
        queue.extend(children(pid));
    }
    rows
}

struct Daemon(Child);

impl Drop for Daemon {
    fn drop(&mut self) {
        if let Some(pid) = i32::try_from(self.0.id())
            .ok()
            .and_then(rustix::process::Pid::from_raw)
        {
            let _ = rustix::process::kill_process(pid, rustix::process::Signal::TERM);
        }
        let _ = self.0.wait();
    }
}

#[test]
#[ignore = "a measured run with the real engines and Vision; see the module documentation"]
#[allow(clippy::too_many_lines)] // one scenario, in order
fn measure_idle_unloading() {
    let bin = env_path("SCAND_MEASURE_BIN");
    let engines = env_path("SCAND_MEASURE_ENGINES");
    let page_dir = env_path("SCAND_MEASURE_PAGES");
    let idle = env_secs("SCAND_MEASURE_IDLE", 20.0);
    let per_side = Duration::from_secs_f64(env_secs("SCAND_MEASURE_SIDE_SECONDS", 4.0));
    let mut names: Vec<PathBuf> = fs::read_dir(&page_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "jpg"))
        .collect();
    names.sort();
    let pages: Arc<Vec<Vec<u8>>> = Arc::new(names.iter().map(|p| fs::read(p).unwrap()).collect());
    println!(
        "{} pages, {:.1} s a side, idle time {idle} s",
        pages.len(),
        per_side.as_secs_f64()
    );

    let work = std::env::temp_dir().join(format!("scand-measure-{}", std::process::id()));
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(work.join("out")).unwrap();
    let config = work.join("config.json");
    fs::write(&config, "{}").unwrap();
    let out = work.join("out");
    let status = status_server();
    let scanner = scan_server(Arc::clone(&pages), per_side, Arc::clone(&status.loaded));
    let log = Log {
        path: work.join("daemon.log"),
    };
    let child = Command::new(&bin)
        .args(["daemon", "--config"])
        .arg(&config)
        .args(["--scanner-address", "127.0.0.1", "--escl-port"])
        .arg(status.port.to_string())
        .arg("--esci2-port")
        .arg(scanner.port.to_string())
        .arg("--pin-file")
        .arg(work.join("pin.json"))
        .arg("--out-dir")
        .arg(&out)
        .arg("--spool-dir")
        .arg(work.join("spool"))
        .args([
            "--reader",
            "engine:paddle",
            "--reader",
            "engine:ovis",
            "--engine-dir",
        ])
        .arg(&engines)
        .args(["--name-model", "none", "--no-notify", "--idle-unload"])
        .arg(format!("{idle}"))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(fs::File::create(&log.path).unwrap())
        .spawn()
        .unwrap();
    let daemon = Daemon(child);
    let pid = daemon.0.id();
    let idle_wait = Duration::from_secs_f64(idle + 60.0);

    // The start-up worker checks Vision, then is released after the idle
    // time: the daemon alone.
    log.wait_for(0, "vision self-check", Duration::from_secs(600));
    log.wait_for(0, "the job worker ends", idle_wait);
    thread::sleep(Duration::from_secs(3));
    let idle_before = snapshot("idle, before any job", pid);
    assert_eq!(idle_before.len(), 1, "only the daemon runs while idle");

    let (cold1, cold1_after) = job(
        "job 1 (after idle: nothing loaded)",
        &status,
        &scanner,
        &out,
        pid,
        &log,
    );
    thread::sleep(Duration::from_secs(2));
    snapshot("loaded, between jobs", pid);
    let (warm1, warm1_after) = job(
        "job 2 (within the idle time: all loaded)",
        &status,
        &scanner,
        &out,
        pid,
        &log,
    );

    let from = log.count();
    log.wait_for(from, "the job worker ends", idle_wait);
    thread::sleep(Duration::from_secs(3));
    let idle_after = snapshot("idle again, after the release", pid);
    assert_eq!(idle_after.len(), 1, "the worker and the engines ended");

    let (cold2, cold2_after) = job(
        "job 3 (after idle again)",
        &status,
        &scanner,
        &out,
        pid,
        &log,
    );
    let (warm2, warm2_after) = job("job 4 (all loaded)", &status, &scanner, &out, pid, &log);

    // A job that comes just as the worker is released.
    let from = log.count();
    log.wait_for(from, "the job worker ends", idle_wait);
    let (racing, racing_after) = job(
        "job 5 (paper loaded as the worker was released)",
        &status,
        &scanner,
        &out,
        pid,
        &log,
    );

    println!(
        "\nscan start to PDF: after idle {cold1:.1} s and {cold2:.1} s; loaded {warm1:.1} s and \
         {warm2:.1} s; at the release {racing:.1} s"
    );
    println!(
        "scan end to PDF:   after idle {cold1_after:.1} s and {cold2_after:.1} s; loaded \
         {warm1_after:.1} s and {warm2_after:.1} s; at the release {racing_after:.1} s"
    );
    let log_text = log.text();
    println!("\nthe daemon's log:\n{log_text}");
    assert!(!log_text.contains("not published"), "a job did not publish");
    drop(daemon);
    let _ = fs::remove_dir_all(&work);
}
