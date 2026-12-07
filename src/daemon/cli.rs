//! The commands `scand daemon`, `scand install-agent` and
//! `scand uninstall-agent`.
//!
//! ```text
//! scand daemon [--config FILE] [--print-config] [--observe-only] [--duration SECS]
//!              [--host HOST] [--escl-port N] [--esci2-port N] [--settle SECS]
//!              [--notify | --no-notify] [--scanner-name TEXT] [--pin-file FILE]
//!              [--shutdown-wait SECS] [--dpi N] [--out-dir DIR] [--spool-dir DIR]
//!              [--reader SPEC]... [--tiebreak SPEC]... [--tiebreak-context LEVEL]
//!              [--workers N] [--reader-timeout SECS] [--allow-remote-readers]
//!              [--keep-spool] [--on-failure publish-partial|keep-spool]
//!              [--blank-check ocr|pixels] [--blank-threshold X] [--strict]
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
//! # Exit status
//!
//! 0 after a stop, `--print-config`, or a finished `install-agent`; 1 when
//! the daemon cannot start (the output directory, Bonjour, the signal
//! handlers) or an agent file cannot be written; 2 for a wrong command line
//! or configuration.

use std::ffi::OsString;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use chrono::SecondsFormat;
use signal_hook::consts::{SIGINT, SIGTERM};
use signal_hook::flag;

use super::jobs::{ObserveJobs, ThreadJobs, real_job};
use super::recover::recover;
use super::{Clock, Daemon, Log, Parts, Shutdown};
use crate::agent;
use crate::config::{Config, ConfigError, DaemonArgs, Raw, load, parse_flags};
use crate::discover::mdns::MdnsDiscovery;
use crate::discover::{Discovery, Endpoint, StaticHost};
use crate::escl::https::HttpsStatusClient;
use crate::notify::{Fanout, LogNotifier, MacNotifier};
use crate::pipeline::cli::vision_recognize;
use crate::scan::cli::check_out_dir;
use crate::scan::name::local_now;

/// Exit status of a wrong command line or configuration.
const EXIT_USAGE: u8 = 2;
/// Exit status of a command that could not do its work.
const EXIT_FAILED: u8 = 1;

/// How long one status request may take altogether.
const STATUS_TIMEOUT: Duration = Duration::from_secs(5);

const DAEMON_USAGE: &str = "usage: scand daemon [--config FILE] [--print-config] [--observe-only] [--duration SECS]\n  \
[--host HOST] [--escl-port N] [--esci2-port N] [--settle SECS] [--notify | --no-notify]\n  \
[--scanner-name TEXT] [--pin-file FILE] [--shutdown-wait SECS] [--dpi N] [--out-dir DIR]\n  \
[--spool-dir DIR] [--reader SPEC]... [--tiebreak SPEC]... [--tiebreak-context LEVEL]\n  \
[--workers N] [--reader-timeout SECS] [--allow-remote-readers] [--keep-spool]\n  \
[--on-failure publish-partial|keep-spool] [--blank-check ocr|pixels] [--blank-threshold X] [--strict]";

const INSTALL_USAGE: &str = "usage: scand install-agent [--dry-run] [--config FILE]";
const UNINSTALL_USAGE: &str = "usage: scand uninstall-agent";

/// What a command needs from the process around it.
pub struct Env {
    pub home: Option<PathBuf>,
    pub exe: PathBuf,
    pub uid: u32,
}

/// The log: one line per message on standard error, with a local time stamp
/// (launchd points standard error at the log file).
struct StderrLog;

impl Log for StderrLog {
    fn line(&self, text: &str) {
        let stamp = local_now().to_rfc3339_opts(SecondsFormat::Secs, false);
        let _ = writeln!(io::stderr().lock(), "{stamp} {text}");
    }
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

/// The scanner source: the fixed `--host`, or a Bonjour browser. `None` (with
/// the reason on `err`) if Bonjour cannot start.
fn start_discovery(config: &Config, err: &mut dyn Write) -> Option<Box<dyn Discovery>> {
    if let Some(host) = &config.host {
        return Some(Box::new(StaticHost::new(Endpoint {
            host: host.clone(),
            escl_port: config.escl_port,
            esci2_port: config.esci2_port,
        })));
    }
    match MdnsDiscovery::start(&config.scanner_name) {
        Ok(discovery) => Some(Box::new(discovery)),
        Err(e) => {
            let _ = writeln!(
                err,
                "scand daemon: {e}\n\
                 (macOS asks once for permission to find devices on the local network; \
                 see the README, or give --host)"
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
    let log = Arc::new(StderrLog);
    let dyn_log: Arc<dyn Log> = log.clone();
    log.line(&format!(
        "scand {} daemon starting (process {})",
        env!("CARGO_PKG_VERSION"),
        std::process::id()
    ));

    let Some(mut discovery) = start_discovery(config, err) else {
        return EXIT_FAILED;
    };
    let mut status = HttpsStatusClient::new(&config.pin_file, STATUS_TIMEOUT);
    let mut notifier = Fanout(vec![Box::new(LogNotifier::new(Arc::clone(&dyn_log)))]);
    if config.notify {
        notifier.0.push(Box::new(MacNotifier::new(
            MacNotifier::spawning(),
            Arc::clone(&dyn_log),
        )));
    }

    // Pages an earlier run left in the spool are finished before anything
    // else, so that nothing scanned is ever lost.
    if !observe_only {
        recover(
            &config.spool_dir,
            &settings,
            &vision_recognize,
            &stop,
            &mut notifier,
            &*log,
        );
    }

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
        daemon.run()
    };
    match outcome.shutdown {
        Shutdown::NoJob | Shutdown::JobFinished => log.line("stopped"),
        Shutdown::JobInterrupted(spool) => log.line(&format!(
            "stopped; {} is finished at the next start",
            spool.display()
        )),
        Shutdown::WaitExpired => log.line("stopped with a scan still running"),
    }
    0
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
    if let Err(e) = load(&check, env.home.as_deref()) {
        let _ = writeln!(
            err,
            "scand install-agent: the configuration is not usable: {e}"
        );
        return if matches!(e, ConfigError::Read { .. }) {
            EXIT_FAILED
        } else {
            EXIT_USAGE
        };
    }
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
