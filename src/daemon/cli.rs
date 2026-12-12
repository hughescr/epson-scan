//! The commands `scand daemon`, `scand install-agent` and
//! `scand uninstall-agent`.
//!
//! ```text
//! scand daemon [--config FILE] [--print-config] [--observe-only] [--duration SECS]
//!              [--scanner-address IP] [--scanner-fingerprint HEX]
//!              [--escl-port N] [--esci2-port N] [--settle SECS]
//!              [--appear-settle SECS] [--notify | --no-notify]
//!              [--scanner-name TEXT] [--pin-file FILE]
//!              [--shutdown-wait SECS] [--idle-unload SECS] [--log-file FILE]
//!              [--dpi N] [--out-dir DIR] [--spool-dir DIR]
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
//! # Jobs run in the job worker
//!
//! The daemon itself never loads Apple Vision or an engine: its jobs, the
//! Vision self-check and start-up recovery run in the job worker
//! ([`super::worker`], [`super::process_jobs`]), a `scand worker` process
//! that the daemon starts at its own start and again when a job comes after
//! the last one was released, and ends once it has been idle for
//! `idle_unload_seconds` (`--idle-unload`).
//!
//! # A job that needs a fresh process
//!
//! Every Vision read has a time limit ([`crate::vision::watch`]); a read past
//! it leaves a thread stuck inside Vision that nothing can end. A worker that
//! abandoned such a thread, whose Vision model failed its check during a
//! job, or that ended during a job, makes the daemon execute itself again
//! once that job has been reported ([`health::restart_keeping_repairs`], the
//! self-check's restart): the new daemon's start-up worker checks and
//! repairs the model and finishes the job from the spool. A job that failed
//! that way is a failed job like any other: it is notified, its pages stay
//! in the spool, and it counts as an attempt that ended the program, so a
//! job that does it twice is quarantined. The restart waits while paper a
//! failed job left in the feeder is still there (the machine is `Blocked`),
//! and is never made once a stop was asked for.
//!
//! # The log
//!
//! One line per event on standard error, which the agent points at
//! `~/Library/Logs/scand/scand.log` and names with `--log-file`; the daemon
//! rotates that file by size ([`super::logfile`]).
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

use super::jobs::ObserveJobs;
use super::process_jobs::{ChildLaunch, ProcessJobs, Startup};
use super::{Clock, Daemon, Log, Parts, Shutdown};
use crate::agent;
use crate::config::{Config, ConfigError, DaemonArgs, Raw, load, parse_flags};
use crate::discover::mdns::MdnsDiscovery;
use crate::discover::{Discovery, Endpoint, StaticHost};
use crate::escl::https::HttpsStatusClient;
use crate::notify::{Fanout, LogNotifier, MacNotifier};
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
[--scanner-name TEXT] [--pin-file FILE] [--shutdown-wait SECS] [--idle-unload SECS]\n  \
[--log-file FILE] [--dpi N] [--out-dir DIR]\n  \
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
/// file, which the daemon rotates: [`super::logfile`]); tests give it a
/// buffer.
pub(crate) struct WriterLog<W> {
    out: std::sync::Mutex<W>,
    /// The log file to rotate after each line, if this is the daemon's.
    rotate: Option<PathBuf>,
    rotate_failed: AtomicBool,
}

impl<W: Write + Send> WriterLog<W> {
    pub(crate) fn new(out: W) -> Self {
        Self {
            out: std::sync::Mutex::new(out),
            rotate: None,
            rotate_failed: AtomicBool::new(false),
        }
    }

    /// Rotate `path` after each line when it is the file written to and is
    /// full ([`super::logfile::rotate_own`]).
    pub(crate) fn rotating(mut self, path: Option<PathBuf>) -> Self {
        self.rotate = path;
        self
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
        if let Some(path) = &self.rotate {
            let _ = out.flush();
            // Under the lock: no line is half in the old file. A failure is
            // said once.
            if let Err(e) = super::logfile::rotate_own(path, super::logfile::MAX_LOG_BYTES)
                && !self.rotate_failed.swap(true, Ordering::Relaxed)
            {
                let _ = writeln!(out, "{stamp} the log could not be rotated: {e}");
            }
        }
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
    serve(&parsed, &config, env, args, err)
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
fn serve(
    args: &DaemonArgs,
    config: &Config,
    env: &Env,
    flags: &[OsString],
    err: &mut dyn Write,
) -> u8 {
    let observe_only = args.observe_only;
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
    let log = Arc::new(WriterLog::new(io::stderr()).rotating(args.log_file.clone()));
    let dyn_log: Arc<dyn Log> = log.clone();
    log.line(&format!(
        "scand {} daemon starting (process {})",
        env!("CARGO_PKG_VERSION"),
        std::process::id()
    ));
    // A restart is never made once a stop was asked for (it would be lost
    // with the process image).
    health::refuse_restart_when(Arc::clone(&stop));

    // Jobs run in the job worker ([`super::worker`]). The first one starts
    // now: it checks Vision's model (repairing it by restarting itself) and
    // finishes the pages an earlier run left in the spool, before discovery
    // starts, under the same stop policy as a job (a stop waits for it at
    // most `shutdown_wait_seconds`); then it stays for jobs until it has
    // been idle for `idle_unload_seconds`.
    let mut process_jobs = ProcessJobs::new(
        Box::new(ChildLaunch {
            exe: env.exe.clone(),
            args: flags.to_vec(),
        }),
        config.idle_unload,
        Box::new(health::fingerprint),
        Arc::clone(&dyn_log),
    );
    let restart = process_jobs.restart_reason();
    if !observe_only && !start_up(&mut process_jobs, config, &stop, &*dyn_log) {
        return 0;
    }
    if stop.load(Ordering::SeqCst) {
        log.line("stopped");
        return 0;
    }
    if let Some(why) = taken(&restart) {
        drop(process_jobs);
        return restart_daemon(&why, &stop, &*dyn_log);
    }

    let Some(mut discovery) = start_discovery(config, err) else {
        return EXIT_FAILED;
    };
    let mut status = HttpsStatusClient::new(&config.pin_file, STATUS_TIMEOUT)
        .with_fingerprint(config.scanner_fingerprint);
    let mut notifier = make_notifier(config.notify, &dyn_log);

    let mut observe_jobs = ObserveJobs::default();
    let restart_due = || {
        restart
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    };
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
                    &mut process_jobs
                },
                notifier: &mut notifier,
                log: &*log,
            },
            config.timing(),
            &stop,
        );
        daemon.set_observe_only(observe_only);
        daemon.set_esci2_port(config.esci2_port);
        daemon.set_restart_when(&restart_due);
        daemon.run()
    };
    // The worker's input closes: an idle one ends now, one still running a
    // job (the wait for it ran out) after the job.
    drop(process_jobs);
    match outcome.shutdown {
        Shutdown::NoJob | Shutdown::JobFinished => log.line("stopped"),
        Shutdown::JobInterrupted(spool) => log.line(&format!(
            "stopped; {} is finished at the next start",
            spool.display()
        )),
        Shutdown::WaitExpired => log.line("stopped with a scan still running"),
        Shutdown::Restart => {
            let why = taken(&restart).unwrap_or_default();
            return restart_daemon(&why, &stop, &*dyn_log);
        }
    }
    0
}

/// Run the start-up worker ([`ProcessJobs::startup`]) and log how it
/// ended; `false` when a stop came and the wait for it ran out (the daemon
/// ends).
fn start_up(jobs: &mut ProcessJobs, config: &Config, stop: &AtomicBool, log: &dyn Log) -> bool {
    match jobs.startup(stop, config.shutdown_wait) {
        Startup::Ready { .. } => {}
        Startup::Lost(how) => log.line(&format!(
            "the start-up worker ended before it was done ({how}); the next job starts a new \
             worker, and the next start of the daemon finishes the spool"
        )),
        Startup::Failed(kind) => log.line(&format!(
            "the start-up worker could not be started ({kind}); the next job tries again"
        )),
        Startup::Abandoned => {
            log.line("stopped with start-up recovery still running");
            return false;
        }
    }
    true
}

/// The reason in `slot`, taken.
fn taken(slot: &std::sync::Mutex<Option<String>>) -> Option<String> {
    slot.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take()
}

/// Execute the daemon again because a job worker needs it (`why`): it
/// abandoned a Vision read, its model failed its check during a job, or it
/// ended during a job. The new daemon's start-up worker checks (and repairs)
/// Vision's model and finishes what the job left in the spool (the
/// self-check's restart: output flushed, same arguments). Returns only if
/// that fails: then the daemon ends with [`vision::EXIT_VISION_TIMEOUT`],
/// and launchd starts it again; or 0 if a stop was asked for meanwhile.
fn restart_daemon(why: &str, stop: &AtomicBool, log: &dyn Log) -> u8 {
    if stop.load(Ordering::SeqCst) {
        log.line("stopped");
        return 0;
    }
    log.line(&format!(
        "restarting the daemon: {why} (start-up recovery then finishes any job left in the spool)"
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

/// The notifiers: the log, and the Notification Centre when enabled.
pub(super) fn make_notifier(notify: bool, log: &Arc<dyn Log>) -> Fanout {
    let mut notifier = Fanout(vec![Box::new(LogNotifier::new(Arc::clone(log)))]);
    if notify {
        notifier.0.push(Box::new(MacNotifier::new(
            MacNotifier::spawning(),
            Arc::clone(log),
        )));
    }
    notifier
}

/// `SIGTERM` and `SIGINT` set `stop`; a second one ends the process.
pub(super) fn register_signals(stop: &Arc<AtomicBool>) -> io::Result<()> {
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
        log_file: None,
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
