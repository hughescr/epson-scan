//! The commands `scand daemon`, `scand install-agent` and
//! `scand uninstall-agent`.
//!
//! ```text
//! scand daemon [--config FILE] [--print-config] [--observe-only] [--duration SECS]
//!              [--scanner-address IP] [--scanner-fingerprint HEX]
//!              [--escl-port N] [--esci2-port N] [--settle SECS]
//!              [--appear-settle SECS] [--notify | --no-notify]
//!              [--scanner-name TEXT] [--pin-file FILE]
//!              [--shutdown-wait SECS] [--dpi N] [--out-dir DIR] [--spool-dir DIR]
//!              [--reader SPEC]... [--tiebreak SPEC]... [--tiebreak-context LEVEL]
//!              [--tiebreak-omissions] [--orientation auto|off|0|90|180|270]
//!              [--recover-missed | --no-recover-missed] [--bleed-through remove|keep]
//!              [--pdf-images layered|recompressed|original] [--pdf-edges sharp|soft|soft2]
//!              [--vision-timeout SECS]
//!              [--workers N] [--reader-timeout SECS] [--allow-remote-readers]
//!              [--engine-dir DIR] [--paddle-max-dpi N] [--ovis-max-pixels N]
//!              [--paddle-min-pixels N] [--paddle-strip-lines N]
//!              [--paddle-request-items N] [--ovis-glyph-px N] [--ovis-compact]
//!              [--ovis-spec | --no-ovis-spec]
//!              [--name-model SPEC] [--name-context first-page|none] [--name-timeout SECS]
//!              [--name-input image+text|text]
//!              [--keep-spool] [--on-failure publish-partial|keep-spool]
//!              [--blank-check show-through|ocr|pixels]
//!              [--blank-threshold X] [--strict]
//! scand install-agent [--dry-run] [--config FILE]
//! scand uninstall-agent
//! ```
//!
//! The settings of `daemon` are those of `scand scan` and `scand process`
//! plus the daemon's own; they come from the defaults, then the config file
//! ([`crate::config`]), then these flags.
//!
//! # Signals
//!
//! `SIGTERM` and `SIGINT` set the stop flag (nothing else happens in the
//! handler). The loop notices within [`super::TICK`], stops polling, and
//! gives a running scan up to `shutdown_wait_seconds` to finish and release
//! the scanner; its pages, if processing did not finish, are left in the
//! spool for the next start. A second `SIGINT` or `SIGTERM` ends the process
//! at once (exit status 1): the scanner is then left to time out its lock,
//! and the spool is still recovered at the next start.
//!
//! # A Vision read that hangs
//!
//! Every Vision read has a time limit ([`crate::vision::watch`]); a read past
//! it leaves a thread stuck inside Vision that nothing can end. Once a job
//! (or start-up recovery) that abandoned such a thread has been reported,
//! the daemon executes itself again ([`health::restart_keeping_repairs`],
//! the self-check's restart), so that no stuck thread and its memory live
//! on. A job that failed that way is a failed job like any other: it is
//! notified, its pages stay in the spool, and start-up recovery of the new
//! process finishes them; it counts as an attempt that ended the program,
//! so a job that does it twice is quarantined. The restart waits while paper
//! a failed job left in the feeder is still there (the machine is
//! `Blocked`), and is never made once a stop was asked for.
//!
//! # Exit status
//!
//! 0 after a stop, `--print-config`, or a finished `install-agent`; 1 when
//! the daemon cannot start (the output directory, Bonjour, the signal
//! handlers) or an agent file cannot be written; 2 for a wrong command line
//! or configuration; 8 when the restart after a Vision read that hung
//! failed (launchd then starts the daemon again).

use std::ffi::OsString;
use std::io::{self, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use chrono::SecondsFormat;
use signal_hook::consts::{SIGINT, SIGTERM};
use signal_hook::flag;

use super::jobs::{JobSettings, LineLog, ObserveJobs, ThreadJobs, real_job};
use super::recover::recover;
use super::{Clock, Daemon, Log, Parts, Shutdown};
use crate::agent;
use crate::config::{Config, ConfigError, DaemonArgs, Raw, load, parse_flags};
use crate::discover::mdns::MdnsDiscovery;
use crate::discover::{Discovery, Endpoint, StaticHost};
use crate::escl::https::HttpsStatusClient;
use crate::notify::{Fanout, LogNotifier, MacNotifier, Notice, Notifier};
use crate::pipeline::cli::vision_recognize_until;
use crate::scan::cli::check_out_dir;
use crate::scan::name::local_now;
use crate::vision::{self, health};

/// Exit status of a wrong command line or configuration.
const EXIT_USAGE: u8 = 2;
/// Exit status of a command that could not do its work.
const EXIT_FAILED: u8 = 1;

/// How long one status request may take altogether.
const STATUS_TIMEOUT: Duration = Duration::from_secs(5);

const DAEMON_USAGE: &str = "usage: scand daemon [--config FILE] [--print-config] [--observe-only] [--duration SECS]\n  \
[--scanner-address IP] [--scanner-fingerprint HEX] [--escl-port N] [--esci2-port N]\n  \
[--settle SECS] [--appear-settle SECS] [--notify | --no-notify]\n  \
[--scanner-name TEXT] [--pin-file FILE] [--shutdown-wait SECS] [--dpi N] [--out-dir DIR]\n  \
[--spool-dir DIR] [--reader SPEC]... [--tiebreak SPEC]... [--tiebreak-context LEVEL]\n  \
[--tiebreak-omissions] [--orientation auto|off|0|90|180|270]\n  \
[--workers N] [--reader-timeout SECS] [--allow-remote-readers]\n  \
[--engine-dir DIR] [--paddle-max-dpi N] [--ovis-max-pixels N]\n  \
[--paddle-min-pixels N] [--paddle-strip-lines N] [--paddle-request-items N]\n  \
[--ovis-glyph-px N] [--ovis-compact] [--ovis-spec | --no-ovis-spec]\n  \
[--name-model SPEC] [--name-context first-page|none] [--name-timeout SECS]\n  \
[--name-input image+text|text] [--keep-spool]\n  \
[--on-failure publish-partial|keep-spool]\n  \
[--blank-check show-through|ocr|pixels]\n  \
[--blank-threshold X] [--strict]\n  \
[--allow-damaged-vision] [--recover-missed | --no-recover-missed] [--bleed-through remove|keep]\n  \
[--pdf-images layered|recompressed|original] [--pdf-edges sharp|soft|soft2]\n  \
[--vision-timeout SECS]";

const INSTALL_USAGE: &str = "usage: scand install-agent [--dry-run] [--config FILE]";
const UNINSTALL_USAGE: &str = "usage: scand uninstall-agent";

/// What a command needs from the process around it.
pub struct Env {
    pub home: Option<PathBuf>,
    pub exe: PathBuf,
    pub uid: u32,
}

/// The log: one line per message, with a local time stamp, on a writer. The
/// daemon's is standard error (launchd points standard error at the log
/// file); tests give it a buffer.
pub(crate) struct WriterLog<W> {
    out: std::sync::Mutex<W>,
}

impl<W: Write + Send> WriterLog<W> {
    pub(crate) fn new(out: W) -> Self {
        Self {
            out: std::sync::Mutex::new(out),
        }
    }

    /// The writer back (tests read what was logged).
    #[cfg(test)]
    pub(crate) fn into_inner(self) -> W {
        self.out
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl<W: Write + Send> Log for WriterLog<W> {
    fn line(&self, text: &str) {
        let stamp = local_now().to_rfc3339_opts(SecondsFormat::Secs, false);
        let mut out = self
            .out
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = writeln!(out, "{stamp} {}", log_safe(text));
    }
}

/// A log line with every control character (CR and LF included) written as
/// `\xNN`: whatever reached the text, one message stays one line.
#[must_use]
pub fn log_safe(text: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_control() {
            let mut buf = [0_u8; 4];
            for b in c.encode_utf8(&mut buf).bytes() {
                let _ = write!(out, "\\x{b:02X}");
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Real time, with an optional end (`--duration`).
struct RealClock {
    start: Instant,
    limit: Option<Duration>,
    stop: Arc<AtomicBool>,
}

impl Clock for RealClock {
    fn now(&self) -> Duration {
        self.start.elapsed()
    }

    fn sleep(&mut self, d: Duration) {
        std::thread::sleep(d);
        if self
            .limit
            .is_some_and(|limit| self.start.elapsed() >= limit)
        {
            self.stop.store(true, Ordering::SeqCst);
        }
    }
}

fn usage_error(err: &mut dyn Write, command: &str, message: &str, usage: &str) -> u8 {
    let _ = writeln!(err, "scand {command}: {message}\n{usage}");
    EXIT_USAGE
}

/// Run `scand daemon`.
pub fn run_daemon(args: &[OsString], env: &Env, out: &mut dyn Write, err: &mut dyn Write) -> u8 {
    let parsed = match parse_flags(args) {
        Ok(parsed) => parsed,
        Err(e) => return usage_error(err, "daemon", &e.to_string(), DAEMON_USAGE),
    };
    let config = match load(&parsed, env.home.as_deref()) {
        Ok(config) => config,
        Err(e) => {
            let _ = writeln!(err, "scand daemon: {e}");
            return EXIT_USAGE;
        }
    };
    if parsed.print_config {
        let _ = out.write_all(config.to_json().as_bytes());
        return 0;
    }
    serve(&parsed, &config, err)
}

/// The scanner source: the fixed `scanner_address`, or a Bonjour browser.
/// `None` (with the reason on `err`) if Bonjour cannot start.
fn start_discovery(config: &Config, err: &mut dyn Write) -> Option<Box<dyn Discovery>> {
    if let Some(ip) = config.scanner_address {
        return Some(Box::new(StaticHost::new(Endpoint {
            status: SocketAddr::new(ip, config.escl_port),
        })));
    }
    match MdnsDiscovery::start(&config.scanner_name) {
        Ok(discovery) => Some(Box::new(discovery)),
        Err(e) => {
            let _ = writeln!(
                err,
                "scand daemon: {e}\n\
                 (macOS asks once for permission to find devices on the local network; \
                 see the README, or give --scanner-address)"
            );
            None
        }
    }
}

/// Everything after the configuration is known: the daemon itself.
fn serve(args: &DaemonArgs, config: &Config, err: &mut dyn Write) -> u8 {
    let observe_only = args.observe_only;
    let settings = match config.job_settings() {
        Ok(settings) => Arc::new(settings),
        Err(e) => {
            let _ = writeln!(err, "scand daemon: {e}");
            return EXIT_USAGE;
        }
    };
    // What can be checked before anything starts: a Desktop permission
    // prompt comes now, at the first start, not after the first scan.
    if !observe_only && let Err(message) = check_out_dir(&config.out_dir) {
        let _ = writeln!(err, "scand daemon: {message}");
        return EXIT_FAILED;
    }

    let stop = Arc::new(AtomicBool::new(false));
    if let Err(e) = register_signals(&stop) {
        let _ = writeln!(err, "scand daemon: cannot install the signal handlers: {e}");
        return EXIT_FAILED;
    }
    let log = Arc::new(WriterLog::new(io::stderr()));
    let dyn_log: Arc<dyn Log> = log.clone();
    log.line(&format!(
        "scand {} daemon starting (process {})",
        env!("CARGO_PKG_VERSION"),
        std::process::id()
    ));

    // Vision's compiled model is checked (and repaired by a restart) before
    // anything is read with it. A restart is never made once a stop was
    // asked for (it would be lost with the process image).
    health::refuse_restart_when(Arc::clone(&stop));
    vision::watch::set_timeout_seconds(config.vision_timeout.as_secs());
    let vision_refused = !observe_only
        && !vision_check_at_start(config.allow_damaged_vision, config.notify, &dyn_log);

    // Pages an earlier run left in the spool are finished before anything
    // else, so that nothing scanned is ever lost: on a worker thread, before
    // discovery starts, under the same stop policy as a job (it stops between
    // jobs and at phase boundaries; a stop waits for it at most
    // `shutdown_wait_seconds`). Not with a damaged Vision model: the spool
    // stays for the next start.
    if vision_refused {
        log.line("start-up recovery skipped: any interrupted job stays in the spool");
    } else if !observe_only
        && run_recovery(&settings, config, &stop, &dyn_log) == RecoveryEnd::Abandoned
    {
        log.line("stopped with start-up recovery still running");
        return 0;
    }
    if stop.load(Ordering::SeqCst) {
        log.line("stopped");
        return 0;
    }
    if vision_reads_abandoned() {
        return restart_after_hang(&stop, &*dyn_log);
    }

    let Some(mut discovery) = start_discovery(config, err) else {
        return EXIT_FAILED;
    };
    let mut status = HttpsStatusClient::new(&config.pin_file, STATUS_TIMEOUT)
        .with_fingerprint(config.scanner_fingerprint);
    let mut notifier = make_notifier(config.notify, &dyn_log);

    let mut observe_jobs = ObserveJobs::default();
    let mut thread_jobs = ThreadJobs::new(real_job(
        Arc::clone(&settings),
        Arc::clone(&stop),
        Arc::clone(&dyn_log),
    ));
    let mut clock = RealClock {
        start: Instant::now(),
        limit: args.duration,
        stop: Arc::clone(&stop),
    };
    let outcome = {
        let mut daemon = Daemon::new(
            Parts {
                clock: &mut clock,
                discovery: &mut *discovery,
                status: &mut status,
                jobs: if observe_only {
                    &mut observe_jobs
                } else {
                    &mut thread_jobs
                },
                notifier: &mut notifier,
                log: &*log,
            },
            config.timing(),
            &stop,
        );
        daemon.set_observe_only(observe_only);
        daemon.set_esci2_port(config.esci2_port);
        daemon.set_restart_when(&vision_reads_abandoned);
        daemon.run()
    };
    match outcome.shutdown {
        Shutdown::NoJob | Shutdown::JobFinished => log.line("stopped"),
        Shutdown::JobInterrupted(spool) => log.line(&format!(
            "stopped; {} is finished at the next start",
            spool.display()
        )),
        Shutdown::WaitExpired => log.line("stopped with a scan still running"),
        Shutdown::Restart => return restart_after_hang(&stop, &*dyn_log),
    }
    0
}

/// Whether this process abandoned a Vision read ([`vision::watch`]): its
/// thread may still be stuck inside Vision.
fn vision_reads_abandoned() -> bool {
    vision::watch::abandoned() > 0
}

/// Execute the daemon again after a Vision read was abandoned, so that the
/// stuck thread and its memory do not live on (the self-check's restart:
/// engine servers stopped, output flushed, same arguments). Returns only if
/// that fails: then the daemon ends with [`vision::EXIT_VISION_TIMEOUT`],
/// and launchd starts it again; or 0 if a stop was asked for meanwhile.
fn restart_after_hang(stop: &AtomicBool, log: &dyn Log) -> u8 {
    if stop.load(Ordering::SeqCst) {
        log.line("stopped");
        return 0;
    }
    log.line(&format!(
        "{} Vision {} did not answer in time and cannot be ended; restarting the daemon so that \
         no stuck thread lives on (start-up recovery then finishes any job left in the spool)",
        vision::watch::abandoned(),
        if vision::watch::abandoned() == 1 {
            "read"
        } else {
            "reads"
        }
    ));
    let e = health::restart_keeping_repairs();
    if stop.load(Ordering::SeqCst) {
        log.line("stopped");
        return 0;
    }
    log.line(&format!(
        "the restart failed ({e}); the daemon ends with exit status {} so that it is started again",
        vision::EXIT_VISION_TIMEOUT
    ));
    vision::EXIT_VISION_TIMEOUT
}

/// The Vision self-check at start ([`health::startup`]: a damaged model is
/// repaired by removing this program's model cache and restarting the
/// daemon). A model that stays damaged does not stop the daemon (the agent
/// would only be started again): it is logged and notified, and every job is
/// refused before it scans (see [`super::jobs::real_job`]) until the model
/// cache changes. Returns `false` in that case.
fn vision_check_at_start(allow_damaged: bool, notify: bool, log: &Arc<dyn Log>) -> bool {
    if allow_damaged {
        health::set_on_damage(health::OnDamage::Continue);
    }
    let result = {
        let mut lines = LineLog::new(&**log);
        health::startup(&mut lines)
    };
    match result {
        Ok(report) => {
            let verdict = match &report.status {
                health::Status::Sound => "sound".to_owned(),
                health::Status::Unavailable(why) => {
                    format!("could not run ({why}); reading anyway, as configured")
                }
                health::Status::Damaged => {
                    "FAILED; reading with it anyway, as configured".to_owned()
                }
                health::Status::Hung => {
                    "did not finish; reading with it anyway, as configured".to_owned()
                }
            };
            log.line(&format!(
                "vision self-check: {verdict}, in {:.2} s",
                report.elapsed.as_secs_f64()
            ));
            true
        }
        Err(damaged) => {
            log.line(&format!(
                "vision self-check: {damaged} Every job is refused, before it scans, until \
                 the model cache changes (`scand doctor --repair`); paper left in the feeder by \
                 a refused job is scanned only after the feeder was emptied and loaded again."
            ));
            make_notifier(notify, log).notify(&Notice::VisionDamaged);
            false
        }
    }
}

/// The notifiers: the log, and the Notification Centre when enabled.
fn make_notifier(notify: bool, log: &Arc<dyn Log>) -> Fanout {
    let mut notifier = Fanout(vec![Box::new(LogNotifier::new(Arc::clone(log)))]);
    if notify {
        notifier.0.push(Box::new(MacNotifier::new(
            MacNotifier::spawning(),
            Arc::clone(log),
        )));
    }
    notifier
}

/// How start-up recovery ended.
#[derive(Debug, PartialEq, Eq)]
enum RecoveryEnd {
    Finished,
    /// A stop came and the wait for recovery ran out.
    Abandoned,
}

/// Run start-up recovery on its own thread; wait for it, and after a stop
/// wait at most the shutdown wait.
fn run_recovery(
    settings: &Arc<JobSettings>,
    config: &Config,
    stop: &Arc<AtomicBool>,
    log: &Arc<dyn Log>,
) -> RecoveryEnd {
    let (tx, rx) = std::sync::mpsc::channel();
    let spool_dir = config.spool_dir.clone();
    let notify = config.notify;
    let (worker_settings, worker_stop, worker_log) =
        (Arc::clone(settings), Arc::clone(stop), Arc::clone(log));
    let spawned = std::thread::Builder::new()
        .name("scand-recovery".to_owned())
        .spawn(move || {
            let mut notifier = make_notifier(notify, &worker_log);
            // Vision stops reading when the daemon is asked to stop.
            let recognize = |images: &[Vec<u8>]| vision_recognize_until(images, &worker_stop);
            recover(
                &spool_dir,
                &worker_settings,
                &recognize,
                &worker_stop,
                &mut notifier,
                &*worker_log,
            );
            let _ = tx.send(());
        });
    if let Err(e) = spawned {
        log.line(&format!(
            "start-up recovery could not start ({}); the spool is left for the next start",
            e.kind()
        ));
        return RecoveryEnd::Finished;
    }
    loop {
        match rx.recv_timeout(super::TICK) {
            Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                return RecoveryEnd::Finished;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
        }
        if stop.load(Ordering::SeqCst) {
            return match rx.recv_timeout(config.shutdown_wait) {
                Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    RecoveryEnd::Finished
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => RecoveryEnd::Abandoned,
            };
        }
    }
}

/// `SIGTERM` and `SIGINT` set `stop`; a second one ends the process.
fn register_signals(stop: &Arc<AtomicBool>) -> io::Result<()> {
    for signal in [SIGTERM, SIGINT] {
        // Registered first, so that it sees the flag the next registration
        // sets: the first signal only sets the flag, the second exits.
        flag::register_conditional_shutdown(signal, 1, Arc::clone(stop))?;
        flag::register(signal, Arc::clone(stop))?;
    }
    Ok(())
}

/// The path as an absolute one (relative to the current directory).
fn absolute(path: &Path) -> io::Result<PathBuf> {
    std::path::absolute(path)
}

/// Run `scand install-agent`.
pub fn run_install(args: &[OsString], env: &Env, out: &mut dyn Write, err: &mut dyn Write) -> u8 {
    let mut dry_run = false;
    let mut config: Option<PathBuf> = None;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        match arg.to_str() {
            Some("--dry-run") => dry_run = true,
            Some("--config") => match rest.next() {
                Some(path)
                    if let Err(why) = crate::pipeline::cli::check_value("--config", path) =>
                {
                    return usage_error(err, "install-agent", &why, INSTALL_USAGE);
                }
                Some(path) if config.is_none() => match absolute(Path::new(path)) {
                    Ok(path) => config = Some(path),
                    Err(e) => {
                        let _ = writeln!(err, "scand install-agent: --config: {e}");
                        return EXIT_USAGE;
                    }
                },
                Some(_) => {
                    return usage_error(
                        err,
                        "install-agent",
                        "--config was given twice",
                        INSTALL_USAGE,
                    );
                }
                None => {
                    return usage_error(
                        err,
                        "install-agent",
                        "--config needs a value",
                        INSTALL_USAGE,
                    );
                }
            },
            other => {
                let shown = other.map_or_else(|| "an argument".to_owned(), str::to_owned);
                return usage_error(
                    err,
                    "install-agent",
                    &format!("unexpected {shown}"),
                    INSTALL_USAGE,
                );
            }
        }
    }
    // A configuration the daemon would refuse is refused here, not at the
    // next login.
    let check = DaemonArgs {
        config: config.clone(),
        print_config: false,
        observe_only: false,
        duration: None,
        flags: Raw::default(),
    };
    let checked = match load(&check, env.home.as_deref()) {
        Ok(checked) => checked,
        Err(e) => {
            let _ = writeln!(
                err,
                "scand install-agent: the configuration is not usable: {e}"
            );
            return if matches!(e, ConfigError::Read { .. } | ConfigError::Untrusted { .. }) {
                EXIT_FAILED
            } else {
                EXIT_USAGE
            };
        }
    };
    if env.exe.components().any(|c| c.as_os_str() == "target") {
        let _ = writeln!(
            err,
            "scand install-agent: warning: {} looks like a build directory; \
             a rebuild changes or removes it. Install a copy first (see the README).",
            env.exe.display()
        );
    }
    match agent::install(
        env.home.as_deref(),
        &env.exe,
        config.as_deref(),
        env.uid,
        checked.shutdown_wait.as_secs(),
        dry_run,
        out,
    ) {
        Ok(_) => 0,
        Err(e) => {
            let _ = writeln!(err, "scand install-agent: {e}");
            EXIT_FAILED
        }
    }
}

/// Run `scand uninstall-agent`.
pub fn run_uninstall(args: &[OsString], env: &Env, out: &mut dyn Write, err: &mut dyn Write) -> u8 {
    if let Some(arg) = args.first() {
        return usage_error(
            err,
            "uninstall-agent",
            &format!("unexpected {}", arg.to_string_lossy()),
            UNINSTALL_USAGE,
        );
    }
    match agent::uninstall(env.home.as_deref(), env.uid, out) {
        Ok(_) => 0,
        Err(e) => {
            let _ = writeln!(err, "scand uninstall-agent: {e}");
            EXIT_FAILED
        }
    }
}
