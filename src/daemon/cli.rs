//! The command `scand daemon` (`scand install`, which installs `Scand.app`
//! and its login job, is in [`crate::install`]).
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
//!              [--blank-threshold X] [--strict] [--allow-damaged-vision]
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
//! Before it executes itself again it closes every job worker's input, waits
//! at most [`EXEC_REAP`] for them to end, kills the ones that have not, and
//! reaps them all.
//!
//! # The configuration
//!
//! The daemon resolves its configuration once, as it starts, and passes that
//! one snapshot to every job worker over the worker's private pipe: a
//! change to the file takes effect when the daemon starts again (its own
//! restarts included), never halfway through its life. `scand status` says
//! when the file changed after the running daemon started.
//!
//! # One daemon per spool
//!
//! A daemon that is not `--observe-only` holds the daemon lock of its spool
//! folder ([`super::lease`]) while it runs; a second one on the same spool
//! refuses to start.
//!
//! # The log
//!
//! One line per event on standard error. With `--log-file FILE` (the agent
//! passes `~/Library/Logs/scand/scand.log`) the daemon opens that file
//! itself, owner only, and makes it its standard output and error; it is the
//! file's only writer (the job worker's lines come through it) and rotates
//! it by size ([`super::logfile`]).
//!
//! # Exit status
//!
//! 0 after a stop or `--print-config`; 1 when the daemon cannot start (the
//! log file, the output directory, another daemon on the same spool,
//! Bonjour, the signal handlers, or a start-up worker that failed every
//! try); 2 for a wrong command line or configuration; 8 when a restart the
//! job worker asked for failed. launchd starts the daemon again after 1 and
//! 8.

use std::ffi::OsString;
use std::io::{self, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use chrono::SecondsFormat;
use signal_hook::consts::{SIGINT, SIGTERM};
use signal_hook::flag;

use super::jobs::ObserveJobs;
use super::process_jobs::{ChildLaunch, EXEC_REAP, ProcessJobs, STARTUP_RETRIES, Startup};
use super::{Clock, Daemon, Log, Parts, Shutdown, lease, worker};
use crate::config::{Config, DaemonArgs, load, parse_flags};
use crate::discover::mdns::MdnsDiscovery;
use crate::discover::{Discovery, Endpoint, StaticHost};
use crate::escl::https::HttpsStatusClient;
use crate::notify::{
    Attention, Fanout, LogNotifier, MacNotifier, Notice, Notifier, NotifyMode, RunOsascript,
};
use crate::scan::cli::check_out_dir;
use crate::scan::name::local_now;
use crate::selfwatch::{MacUninstaller, SelfWatch};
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

/// What a command needs from the process around it.
pub struct Env {
    pub home: Option<PathBuf>,
    pub exe: PathBuf,
    pub uid: u32,
}

/// A rotation of the log, after a line: whether it rotated.
pub(crate) type Rotate = Box<dyn Fn() -> io::Result<bool> + Send + Sync>;

/// The log: one line per message, with a local time stamp, on a writer. The
/// daemon's is standard error (with `--log-file`, the log file it opened and
/// rotates: [`super::logfile`]); tests give it a buffer.
pub(crate) struct WriterLog<W> {
    out: std::sync::Mutex<W>,
    /// The rotation after each line, if this is the daemon's log file.
    rotate: Option<Rotate>,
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
        self.rotate = path.map(|path| {
            Box::new(move || super::logfile::rotate_own(&path, super::logfile::MAX_LOG_BYTES))
                as Rotate
        });
        self
    }

    /// Another rotation (tests).
    #[cfg(test)]
    pub(crate) fn rotating_with(mut self, rotate: Rotate) -> Self {
        self.rotate = Some(rotate);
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

impl<W: Write + Send> WriterLog<W> {
    /// Write `line` (with its newline) in one write, then rotate the file if
    /// it is full, all under the lock: no line is split, and none is half in
    /// the old file.
    fn write_whole(&self, line: &str) {
        let mut out = self
            .out
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = out.write_all(line.as_bytes());
        if let Some(rotate) = &self.rotate {
            let _ = out.flush();
            match rotate() {
                Ok(true) => self.rotate_failed.store(false, Ordering::Relaxed),
                // A failure is said once until a rotation works again; each
                // line tries again.
                Err(e) if !self.rotate_failed.swap(true, Ordering::Relaxed) => {
                    let stamp = local_now().to_rfc3339_opts(SecondsFormat::Secs, false);
                    let _ = writeln!(out, "{stamp} the log could not be rotated: {e}");
                }
                Ok(false) | Err(_) => {}
            }
        }
    }
}

impl<W: Write + Send> Log for WriterLog<W> {
    fn line(&self, text: &str) {
        let stamp = local_now().to_rfc3339_opts(SecondsFormat::Secs, false);
        self.write_whole(&format!("{stamp} {}\n", log_safe(text)));
    }

    fn relay(&self, text: &str) {
        self.write_whole(&format!("{}\n", log_safe(text)));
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
    let mut parsed = match parse_flags(args) {
        Ok(parsed) => parsed,
        Err(e) => return usage_error(err, "daemon", &e.to_string(), DAEMON_USAGE),
    };
    // The login job's property list names the log `~/…` (launchd expands
    // nothing): below this process's home.
    if let Some(path) = &parsed.log_file {
        let Some(expanded) = crate::agent::expand_home(path, env.home.as_deref()) else {
            let _ = writeln!(
                err,
                "scand daemon: the log file {} names the home folder, and HOME is not set",
                path.display()
            );
            return EXIT_FAILED;
        };
        parsed.log_file = Some(expanded);
    }
    // The log file first, so that a configuration error is in it.
    if !parsed.print_config
        && let Some(path) = &parsed.log_file
        && let Err(e) = super::logfile::open_own(path)
    {
        let _ = writeln!(err, "scand daemon: the log file cannot be used: {e}");
        return EXIT_FAILED;
    }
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
    serve(&parsed, &config, env, err)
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
fn serve(args: &DaemonArgs, config: &Config, env: &Env, err: &mut dyn Write) -> u8 {
    let observe_only = args.observe_only;
    // What can be checked before anything starts: a Desktop permission
    // prompt comes now, at the first start, not after the first scan.
    if !observe_only && let Err(message) = check_out_dir(&config.out_dir) {
        let _ = writeln!(err, "scand daemon: {message}");
        return EXIT_FAILED;
    }
    // One daemon per spool ([`super::lease`]); held until the process ends
    // (or executes itself again).
    let _daemon_lock = if observe_only {
        None
    } else {
        let path = lease::daemon_lock(&config.spool_dir);
        match lease::try_take(&path) {
            Ok(Some(held)) => Some(held),
            Ok(None) => {
                let who = match lease::probe(&path) {
                    Ok(lease::State::Held(Some(pid))) => format!(" (process {pid})"),
                    _ => String::new(),
                };
                let _ = writeln!(
                    err,
                    "scand daemon: another scand daemon{who} is running with the spool folder \
                     {}; stop it first",
                    config.spool_dir.display()
                );
                return EXIT_FAILED;
            }
            Err(e) => {
                let _ = writeln!(err, "scand daemon: the daemon's lock cannot be taken: {e}");
                return EXIT_FAILED;
            }
        }
    };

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
    // A service run from Scand.app stops, and uninstalls itself, when the
    // app is put in the Trash or deleted ([`crate::selfwatch`]); a
    // development build is not in a bundle and never does.
    let watch = match (&env.home, observe_only) {
        (Some(home), false) => SelfWatch::start(
            &env.exe,
            &stop,
            &dyn_log,
            &crate::selfwatch::Gate::real(home, env.uid),
        ),
        _ => None,
    };
    let code = run_service(args, config, env, err, &stop, &log, &dyn_log);
    match watch.as_ref().and_then(|w| w.verdict().map(|v| (w, v))) {
        Some((watch, verdict)) => self_uninstall(watch, &verdict, config, env, &*dyn_log),
        None => code,
    }
}

/// After the stop the bundle's watch asked for: wait (within the shutdown
/// wait) for the job worker to end, then the rest of the self-uninstall
/// ([`crate::selfwatch::finish`]), holding the command lock it takes until
/// the process exits; exit status 0. A worker that is not seen to end (the
/// wait ran out, or its lease cannot be looked at) keeps the model files.
fn self_uninstall(
    watch: &SelfWatch,
    verdict: &crate::selfwatch::Verdict,
    config: &Config,
    env: &Env,
    log: &dyn Log,
) -> u8 {
    let worker_ended = crate::selfwatch::wait_for_worker(&config.spool_dir, config.shutdown_wait);
    if !worker_ended {
        log.line(
            "self-uninstall: the job worker was not seen to end within the shutdown wait; it \
             finishes on its own and leaves its pages in the spool, and the model files are kept",
        );
    }
    let Some(home) = env.home.clone() else {
        log.line("self-uninstall: HOME is not set; nothing is removed");
        return 0;
    };
    log.line(&format!(
        "self-uninstall: the service stopped because the app was {}",
        verdict.name()
    ));
    let mut uninstaller = MacUninstaller { home, uid: env.uid };
    let (_finished, held) =
        crate::selfwatch::finish(&watch.bundle, &mut uninstaller, log, worker_ended);
    // The command lock stays held until this process exits: the kernel lets
    // it go then, never earlier.
    std::mem::forget(held);
    0
}

/// The daemon's life after its lock, stop flag and log are set up.
#[allow(clippy::too_many_lines)] // the daemon's life, in order
fn run_service(
    args: &DaemonArgs,
    config: &Config,
    env: &Env,
    err: &mut dyn Write,
    stop: &Arc<AtomicBool>,
    log: &Arc<WriterLog<io::Stderr>>,
    dyn_log: &Arc<dyn Log>,
) -> u8 {
    let observe_only = args.observe_only;
    let stop = Arc::clone(stop);
    let log = Arc::clone(log);
    let dyn_log = Arc::clone(dyn_log);

    // Jobs run in the job worker ([`super::worker`]). The first one starts
    // now: it checks Vision's model (repairing it by restarting itself) and
    // finishes the pages an earlier run left in the spool, before discovery
    // starts, under the same stop policy as a job (a stop waits for it at
    // most `shutdown_wait_seconds`); then it stays for jobs until it has
    // been idle for `idle_unload_seconds`.
    // Every worker gets this daemon's configuration, as resolved now: a
    // change to the file takes effect when the daemon starts again.
    let mut process_jobs = ProcessJobs::new(
        Box::new(ChildLaunch {
            exe: env.exe.clone(),
            log: Arc::clone(&dyn_log),
        }),
        config.idle_unload,
        worker::config_line(&config.to_json(), args.log_file.as_deref()),
        Box::new(health::fingerprint),
        Arc::clone(&dyn_log),
    );
    let restart = process_jobs.restart_reason();
    let mut notifier = make_notifier(config.notify, &dyn_log);
    if !observe_only {
        match start_up(&mut process_jobs, config, &stop, &mut notifier, &*dyn_log) {
            Begun::Ready => {}
            Begun::Stopped => return 0,
            Begun::Failed => {
                process_jobs.reap_all(EXEC_REAP);
                return EXIT_FAILED;
            }
        }
    }
    if stop.load(Ordering::SeqCst) {
        log.line("stopped");
        return 0;
    }
    if let Some(why) = taken(&restart) {
        process_jobs.reap_all(EXEC_REAP);
        return restart_daemon(&why, &stop, &*dyn_log);
    }

    let Some(mut discovery) = start_discovery(config, err) else {
        return EXIT_FAILED;
    };
    let mut status = HttpsStatusClient::new(&config.pin_file, STATUS_TIMEOUT)
        .with_fingerprint(config.scanner_fingerprint);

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
    if let Shutdown::Restart = outcome.shutdown {
        process_jobs.reap_all(EXEC_REAP);
        let why = taken(&restart).unwrap_or_default();
        return restart_daemon(&why, &stop, &*dyn_log);
    }
    // The worker's input closes: an idle one ends now; one still running a
    // job (the wait for it ran out) takes it as a stop, finishes its scan,
    // and ends after the job, holding the worker lease until it has.
    drop(process_jobs);
    match outcome.shutdown {
        Shutdown::JobInterrupted(spool) => log.line(&format!(
            "stopped; {} is finished at the next start",
            spool.display()
        )),
        Shutdown::WaitExpired => log.line(
            "stopped with a scan still running: the job worker finishes it and leaves its pages \
             for start-up recovery",
        ),
        Shutdown::NoJob | Shutdown::JobFinished | Shutdown::Restart => log.line("stopped"),
    }
    0
}

/// How the start-up ended.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Begun {
    /// The daemon goes on (also when a restart was asked for: the caller
    /// looks).
    Ready,
    /// A stop came and the wait for the worker ran out.
    Stopped,
    /// The start-up worker failed every try: the daemon ends with a failure,
    /// so that launchd shows it and starts the daemon again.
    Failed,
}

/// Run the start-up worker ([`ProcessJobs::startup_retrying`]) and log how
/// it ended. A start-up that failed every try is told to `notifier` once
/// (the failure-only notice of a service that could not start; no notice
/// for each try, and none for a stop).
fn start_up(
    jobs: &mut ProcessJobs,
    config: &Config,
    stop: &AtomicBool,
    notifier: &mut dyn Notifier,
    log: &dyn Log,
) -> Begun {
    let outcome = jobs.startup_retrying(stop, config.shutdown_wait, &STARTUP_RETRIES);
    start_up_ended(outcome, stop, notifier, log)
}

/// How the start-up ended (after its last try), logged, and told once if it
/// failed.
pub(super) fn start_up_ended(
    outcome: Startup,
    stop: &AtomicBool,
    notifier: &mut dyn Notifier,
    log: &dyn Log,
) -> Begun {
    let begun = startup_outcome(outcome, stop, log);
    if matches!(begun, Begun::Failed) {
        notifier.notify(&Notice::Attention {
            what: Attention::ServiceFailed,
            blocked: false,
            covered: false,
        });
    }
    begun
}

/// How the start-up ended, logged.
fn startup_outcome(outcome: Startup, stop: &AtomicBool, log: &dyn Log) -> Begun {
    match outcome {
        Startup::Ready { .. } | Startup::Changed => Begun::Ready,
        Startup::Abandoned => {
            log.line("stopped with start-up recovery still running");
            Begun::Stopped
        }
        _ if stop.load(Ordering::SeqCst) => {
            log.line("stopped during the start-up");
            Begun::Stopped
        }
        Startup::Lost(how) => {
            log.line(&format!(
                "the start-up worker did not finish in {} tries ({how}); the daemon ends with \
                 exit status {EXIT_FAILED} and launchd starts it again",
                STARTUP_RETRIES.len() + 1
            ));
            Begun::Failed
        }
        Startup::Failed(kind) => {
            log.line(&format!(
                "the start-up worker could not be started in {} tries ({kind}); the daemon ends \
                 with exit status {EXIT_FAILED} and launchd starts it again",
                STARTUP_RETRIES.len() + 1
            ));
            Begun::Failed
        }
    }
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

/// The notifiers: the log, always, and Notification Centre unless `notify`
/// is off (showing what its mode shows: [`crate::notify::notification`]).
pub(super) fn make_notifier(notify: NotifyMode, log: &Arc<dyn Log>) -> Fanout {
    notifiers(notify, MacNotifier::spawning(), log)
}

/// [`make_notifier`] with another `osascript` runner (tests).
pub(super) fn notifiers(notify: NotifyMode, run: RunOsascript, log: &Arc<dyn Log>) -> Fanout {
    let mut notifier = Fanout(vec![Box::new(LogNotifier::new(Arc::clone(log)))]);
    if notify != NotifyMode::Off {
        notifier
            .0
            .push(Box::new(MacNotifier::new(notify, run, Arc::clone(log))));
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
