//! The job worker: `scand worker`, the process in which the daemon's jobs
//! run, and the lines it exchanges with the daemon.
//!
//! # Why a process
//!
//! Apple Vision keeps its text model in the process that used it: measured
//! on the synthetic pages, a process that had read six pages stayed at about
//! 85 MB of footprint 35 s after the last read (70 MB of `malloc` memory and
//! the model's neural-engine buffers, against 4 MB before), and no Vision
//! call gives it back. The local engines' servers load about 1 GB of model
//! each, and `ovis-serve` peaks at 5.6 to 5.9 GB during a job. So everything
//! a job loads lives in a worker process of its own,
//! the same `scand` executable run as `scand worker`, and is given back by
//! ending that process: the daemon ([`super::process_jobs`]) starts the
//! worker at its own start and again when a job comes after the worker was
//! released, sends it every job while it lives, and ends it
//! once no job has run for the idle time (`idle_unload_seconds`). The engine
//! servers are the worker's children and end with it.
//!
//! # What the worker does
//!
//! It says hello and waits for the daemon's configuration: the daemon's own,
//! resolved once when the daemon started, sent over the pipe (the worker
//! never reads the config file, so every worker of one daemon runs with the
//! same settings). Then it does what the daemon sends. The start-up work
//! (sent once, by the daemon at its own start): it takes the worker lease
//! ([`super::lease`], waiting while an earlier worker still holds it, so
//! that the job that worker leaves is finished now and not skipped as busy),
//! checks Apple Vision's model as the daemon did ([`health::startup`],
//! repairing by restarting itself) and runs start-up recovery
//! ([`super::recover`]), and reports both. Jobs, one line each, run one at a
//! time ([`real_job`]), each under the lease from before the scanner is
//! contacted until its end is sent (a job that cannot take the lease within
//! [`JOB_LEASE_WAIT`] is refused before the scanner is contacted): when a
//! job starts, while the scanner is still feeding the first sheet, each
//! reader is told to get ready on a thread of its own (an engine reader
//! starts its server, which loads its model: [`crate::reader::Reader::warm_up`]) and
//! Vision's check (which loads Vision's model) runs on another, so the
//! loading is over before the pages are; once the pages are on disk the job
//! waits for that check ([`health::before_pages`]) and reads them.
//!
//! It ends when its input closes, on `SIGTERM` or `SIGINT`, and after a job
//! that needs a fresh process. Its input is read on a thread of its own from
//! the start, so a closed input is seen at any moment, during the start-up
//! work and during a job too: the daemon released the worker, ended after
//! its wait for the job ran out, or died. It counts as a stop, like the
//! signals: a running scan is finished (never cut off), the job's
//! processing is left for start-up recovery, and the worker ends after the
//! job; a worker that ends while it works keeps the lease until it has
//! ended. If the daemon is gone (the worker has a new parent), the worker
//! writes its remaining lines to the log file itself, as the daemon named it.
//!
//! # Progress
//!
//! With `progress` on, the worker observes each job, and each document
//! start-up recovery processes, as one generation ([`crate::progress`]) into
//! a [`Latest`] slot: the latest snapshot only, never waited on. A job's
//! generation begins once the job has the lease and ends, with its outcome
//! and a seal, before the job's end is sent. A supervisor thread of its own
//! ([`display`]) shows them in the menu bar through the `scand-progress`
//! helper, one helper per generation; no job, end or ready line waits for
//! it, and a helper it cannot start or that fails costs that generation its
//! item and nothing else. The worker's end waits for the display at most
//! [`display::SHUTDOWN_WAIT`] in all (its last terminal, then the helper
//! closed and gone) and then goes on without it; a self-replacement for a
//! repair kills and reaps the helper before the `exec` (with the engine
//! servers). With `progress` off there is no supervisor.
//!
//! # A fresh process
//!
//! A job that abandoned a Vision read (its thread is stuck in Vision) or
//! whose model failed its check reports that it needs a fresh process, and
//! the worker ends: the daemon then restarts itself, and its start-up worker
//! repairs the model and finishes the job from the spool. The job's pages stay in the spool meanwhile.
//!
//! # The lines
//!
//! One JSON object per line, in both directions. From the worker:
//! `{"type":"hello","protocol":3}` first (again after a restart for a
//! repair), `{"type":"ready","refused":null,"restart":null}` after the
//! start-up work, and `{"type":"end",...}` after each job, with the job's
//! result ([`crate::scan::outcome::wire`]) or the spool it left (with
//! `"failed":true` when its scan had failed before the stop was seen), and
//! the reason it needs a fresh process, if it does. To the worker, only after a
//! hello of this [`PROTOCOL`]: `{"type":"config","config":{...},"log_file":...}`
//! (the configuration in the file's own format, [`config_line`]), then
//! `{"type":"startup"}` or `{"type":"job","addr":"192.0.2.10:1865"}`.
//!
//! The messages from the worker go to a descriptor of their own (a copy of
//! the standard output it was started with); its standard output is then
//! pointed at its standard error, so that nothing else the process prints (a
//! library, a child that inherits it) can be taken for a message. Log lines
//! go to standard error, which the daemon reads and writes to its log.

use std::ffi::OsString;
use std::io::{self, BufRead, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::cli::{Env, WriterLog, make_notifier};
use super::jobs::{JobSettings, LineLog, real_job, refused_end};
use super::lease;
use super::recover::recover;
use super::{JobEnd, JobTarget, Log};
use crate::config::{Config, Raw};
use crate::notify::{Notice, Notifier, NotifyMode};
use crate::pipeline::cli::vision_recognize_until;
use crate::progress::display::{self, ProcessLauncher};
use crate::progress::{Kind, Latest, Sink, Tracker};
use crate::reader::ReadError;
use crate::scan::outcome::wire;
use crate::vision::{self, health};

/// The version of the lines; a worker of another version is refused. It
/// changes with the configuration the daemon sends, not only with the
/// messages: a worker reads that configuration strictly, so one of version 2
/// would refuse the `progress` key and the `"failures"` value of `notify`
/// that every configuration of version 3 carries.
pub const PROTOCOL: u64 = 3;

/// The command that runs a worker (`scand worker`).
pub const COMMAND: &str = "worker";

/// The line that sends the start-up work.
pub const STARTUP_LINE: &str = r#"{"type":"startup"}"#;

/// How long a worker waits for its configuration after its hello.
pub const CONFIG_WAIT: Duration = Duration::from_secs(60);

/// How long a job waits for the worker lease before it is refused.
pub const JOB_LEASE_WAIT: Duration = Duration::from_secs(3);

/// Exit status of a worker whose arguments or configuration are refused.
const EXIT_USAGE: u8 = 2;

/// The longest line read from the daemon (the configuration is the longest).
const MAX_LINE: u64 = 1 << 20;

/// The log file the daemon named, for a worker whose daemon is gone.
static LOG_FILE: OnceLock<PathBuf> = OnceLock::new();

/// Vision's check has been made, or begun, in this process.
static VISION_CHECKED: AtomicBool = AtomicBool::new(false);

/// A line from the worker.
#[derive(Debug, PartialEq)]
pub enum FromWorker {
    /// The worker started (or restarted itself for a repair).
    Hello { protocol: u64 },
    /// The start-up work is done: `refused` says why Vision's model may not
    /// be used, `restart` why the worker needs a fresh process.
    Ready {
        refused: Option<String>,
        restart: Option<String>,
    },
    /// A job ended.
    End {
        end: JobEnd,
        restart: Option<String>,
    },
}

impl FromWorker {
    /// The message as one line (no newline).
    #[must_use]
    pub fn to_line(&self) -> String {
        let value = match self {
            Self::Hello { protocol } => json!({"type": "hello", "protocol": protocol}),
            Self::Ready { refused, restart } => {
                json!({"type": "ready", "refused": refused, "restart": restart})
            }
            Self::End { end, restart } => match end {
                JobEnd::Done(result) => {
                    json!({"type": "end", "result": wire::to_json(result), "restart": restart})
                }
                JobEnd::Interrupted { spool, failed } => {
                    let mut line = json!({
                        "type": "end",
                        "interrupted": spool.to_string_lossy(),
                        "restart": restart,
                    });
                    // Only when set: a clean pause's line has no `failed`.
                    if *failed {
                        line["failed"] = Value::Bool(true);
                    }
                    line
                }
            },
        };
        value.to_string()
    }

    /// One line back as a message.
    ///
    /// # Errors
    /// What in the line is not a message this program writes.
    pub fn parse(line: &str) -> Result<Self, String> {
        let value: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
        let text = |key: &str| -> Result<Option<String>, String> {
            match value.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::String(s)) => Ok(Some(s.clone())),
                Some(_) => Err(format!("{key} is not text")),
            }
        };
        match value.get("type").and_then(Value::as_str) {
            Some("hello") => Ok(Self::Hello {
                protocol: value
                    .get("protocol")
                    .and_then(Value::as_u64)
                    .ok_or("the hello has no protocol")?,
            }),
            Some("ready") => Ok(Self::Ready {
                refused: text("refused")?,
                restart: text("restart")?,
            }),
            Some("end") => {
                let end = match (value.get("result"), text("interrupted")?) {
                    (Some(result), None) => JobEnd::Done(Box::new(wire::from_json(result)?)),
                    (None, Some(spool)) => JobEnd::Interrupted {
                        spool: PathBuf::from(spool),
                        failed: match value.get("failed") {
                            None | Some(Value::Null) => false,
                            Some(Value::Bool(failed)) => *failed,
                            Some(_) => return Err("failed is not true or false".to_owned()),
                        },
                    },
                    _ => return Err("an end holds neither a result nor a spool".to_owned()),
                };
                Ok(Self::End {
                    end,
                    restart: text("restart")?,
                })
            }
            _ => Err("not a message from a job worker".to_owned()),
        }
    }
}

/// The line that sends a job.
#[must_use]
pub fn job_line(target: &JobTarget) -> String {
    json!({"type": "job", "addr": target.addr.to_string()}).to_string()
}

/// The line that sends a worker the daemon's configuration: `config_json`
/// ([`Config::to_json`], the file's own format) and the log file the daemon
/// writes, if it names one.
#[must_use]
pub fn config_line(config_json: &str, log_file: Option<&Path>) -> String {
    let config: Value = serde_json::from_str(config_json).unwrap_or(Value::Null);
    json!({
        "type": "config",
        "config": config,
        "log_file": log_file.map(|p| p.to_string_lossy().into_owned()),
    })
    .to_string()
}

/// A line from the daemon.
#[derive(Debug, PartialEq)]
pub enum ToWorker {
    /// The configuration (as the file's JSON text) and the daemon's log file.
    Config {
        config: String,
        log_file: Option<PathBuf>,
    },
    Startup,
    Job(JobTarget),
}

/// A line from the daemon back as its message.
///
/// # Errors
/// What in the line is not a message the daemon writes.
pub fn parse_to_worker(line: &str) -> Result<ToWorker, String> {
    let value: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    match value.get("type").and_then(Value::as_str) {
        Some("config") => {
            let config = match value.get("config") {
                Some(config @ Value::Object(_)) => config.to_string(),
                _ => return Err("the configuration is not an object".to_owned()),
            };
            let log_file = match value.get("log_file") {
                None | Some(Value::Null) => None,
                Some(Value::String(path)) => Some(PathBuf::from(path)),
                Some(_) => return Err("the log file is not a path".to_owned()),
            };
            Ok(ToWorker::Config { config, log_file })
        }
        Some("startup") => Ok(ToWorker::Startup),
        Some("job") => parse_job(line).map(ToWorker::Job),
        _ => Err("not a message from the daemon".to_owned()),
    }
}

/// A job line back as its target.
///
/// # Errors
/// What in the line is not a job.
pub fn parse_job(line: &str) -> Result<JobTarget, String> {
    let value: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    if value.get("type").and_then(Value::as_str) != Some("job") {
        return Err("not a job".to_owned());
    }
    let addr: SocketAddr = value
        .get("addr")
        .and_then(Value::as_str)
        .ok_or("the job has no address")?
        .parse()
        .map_err(|_| "the job's address is not an address".to_owned())?;
    Ok(JobTarget { addr })
}

/// Write one message to the daemon. A daemon that is gone cannot be told
/// anything: the error ends the worker.
fn send(out: &mut dyn Write, message: &FromWorker) -> io::Result<()> {
    let mut line = message.to_line();
    line.push('\n');
    out.write_all(line.as_bytes())?;
    out.flush()
}

/// Run `scand worker` as the daemon starts it ([`super::process_jobs`]):
/// the messages get a descriptor of their own (a copy of standard output),
/// and standard output becomes standard error, so that nothing else this
/// process prints is taken for a message. Then [`run`].
pub fn run_process(args: &[OsString], env: &Env, _out: &mut dyn Write, err: &mut dyn Write) -> u8 {
    let protocol = match rustix::io::fcntl_dupfd_cloexec(io::stdout(), 3) {
        Ok(fd) => fd,
        Err(e) => {
            let _ = writeln!(err, "scand worker: cannot set up its messages: {e}");
            return 1;
        }
    };
    if let Err(e) = rustix::stdio::dup2_stdout(io::stderr()) {
        let _ = writeln!(err, "scand worker: cannot set up its messages: {e}");
        return 1;
    }
    let mut out = std::fs::File::from(protocol);
    run(args, env, &mut out, err)
}

/// `SIGTERM` and `SIGINT` set `stop`; a second signal ends the process at
/// once. Only signals count towards that second one: a closed input sets
/// `stop` too, and a single signal that comes with it (the daemon passes its
/// stop on and then, its wait over, closes the input) must not end a scan.
fn register_worker_signals(stop: &Arc<AtomicBool>) -> io::Result<()> {
    use signal_hook::consts::{SIGINT, SIGTERM};
    use signal_hook::flag;
    let signalled = Arc::new(AtomicBool::new(false));
    for signal in [SIGTERM, SIGINT] {
        // Registered first, so that it sees the flag the next registration
        // sets: the first signal only sets the flags, the second exits.
        flag::register_conditional_shutdown(signal, 1, Arc::clone(&signalled))?;
        flag::register(signal, Arc::clone(&signalled))?;
        flag::register(signal, Arc::clone(stop))?;
    }
    Ok(())
}

/// The daemon's lines, read on a thread of their own from the start. A
/// closed input (the daemon released this worker, ended, or died) sets
/// `stop`; if the daemon is gone, this process's log lines then go to the
/// log file the daemon named.
fn read_input(stop: Arc<AtomicBool>) -> io::Result<mpsc::Receiver<String>> {
    let (lines, inbox) = mpsc::channel::<String>();
    let parent = rustix::process::getppid();
    std::thread::Builder::new()
        .name("scand-worker-input".to_owned())
        .spawn(move || {
            let mut input = io::stdin().lock();
            loop {
                let mut line = Vec::new();
                match io::Read::take(&mut input, MAX_LINE).read_until(b'\n', &mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let text = String::from_utf8_lossy(&line).trim().to_owned();
                        if lines.send(text).is_err() {
                            return;
                        }
                    }
                }
            }
            stop.store(true, Ordering::SeqCst);
            drop(lines);
            // The daemon may take a moment to end after it closed the
            // input; once this process has a new parent, nobody reads its
            // standard error any more.
            let until = Instant::now() + Duration::from_secs(10);
            while Instant::now() < until {
                if rustix::process::getppid() != parent {
                    if let Some(path) = LOG_FILE.get() {
                        let _ = super::logfile::open_own(path);
                    }
                    return;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        })?;
    Ok(inbox)
}

/// The next line from the daemon, waiting at most `wait` if given (and only
/// while no stop came); `None` at a stop, a closed input or the end of the
/// wait.
fn next_line(
    inbox: &mpsc::Receiver<String>,
    stop: &AtomicBool,
    wait: Option<Duration>,
) -> Option<String> {
    let until = wait.map(|w| Instant::now() + w);
    loop {
        if stop.load(Ordering::SeqCst) {
            return None;
        }
        let left = until.map_or(super::TICK, |t| t.saturating_duration_since(Instant::now()));
        if left.is_zero() {
            return None;
        }
        match inbox.recv_timeout(left.min(super::TICK)) {
            Ok(line) if line.is_empty() => {}
            Ok(line) => return Some(line),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return None,
        }
    }
}

/// The worker's settings, from the daemon's configuration message.
struct Setup {
    config: Config,
    settings: Arc<JobSettings>,
}

/// The configuration message, resolved as the daemon resolved it.
fn setup(line: &str, env: &Env) -> Result<Setup, String> {
    let ToWorker::Config { config, log_file } = parse_to_worker(line)? else {
        return Err("the first message is not the configuration".to_owned());
    };
    let config = Raw::from_json(&config)
        .and_then(|raw| Config::resolve(raw, env.home.as_deref()))
        .map_err(|e| e.to_string())?;
    let settings = Arc::new(config.job_settings().map_err(|e| e.to_string())?);
    if let Some(path) = log_file {
        let _ = LOG_FILE.set(path);
    }
    Ok(Setup { config, settings })
}

/// Run `scand worker`: the daemon starts it; it is not a command for people.
/// `out` takes the messages to the daemon; the daemon's arrive on standard
/// input.
pub fn run(args: &[OsString], env: &Env, out: &mut dyn Write, err: &mut dyn Write) -> u8 {
    if !args.is_empty() {
        let _ = writeln!(
            err,
            "scand worker: no arguments: the daemon starts it and sends its configuration"
        );
        return EXIT_USAGE;
    }
    let stop = Arc::new(AtomicBool::new(false));
    if let Err(e) = register_worker_signals(&stop) {
        let _ = writeln!(err, "scand worker: cannot install the signal handlers: {e}");
        return 1;
    }
    let log: Arc<dyn Log> = Arc::new(WriterLog::new(io::stderr()));
    health::refuse_restart_when(Arc::clone(&stop));
    let inbox = match read_input(Arc::clone(&stop)) {
        Ok(inbox) => inbox,
        Err(e) => {
            let _ = writeln!(err, "scand worker: cannot read its input: {e}");
            return 1;
        }
    };
    if send(out, &FromWorker::Hello { protocol: PROTOCOL }).is_err() {
        return 0;
    }
    let Some(line) = next_line(&inbox, &stop, Some(CONFIG_WAIT)) else {
        return 0;
    };
    let Setup { config, settings } = match setup(&line, env) {
        Ok(setup) => setup,
        Err(e) => {
            let _ = writeln!(err, "scand worker: {e}");
            return EXIT_USAGE;
        }
    };
    vision::watch::set_timeout_seconds(config.vision_timeout.as_secs());
    if config.allow_damaged_vision {
        health::set_on_damage(health::OnDamage::Continue);
    }
    // What the jobs observe of their progress, for the menu bar item: the
    // latest snapshot only, shown by the display supervisor's thread.
    // Nothing is observed, and no supervisor runs, with `progress` off.
    let progress = config.progress.then(|| Arc::new(Latest::new()));
    let display = progress
        .as_ref()
        .and_then(|latest| display::start(Arc::clone(latest), ProcessLauncher::installed(), &log));
    let sink = progress.as_deref().map(|latest| latest as &dyn Sink);
    serve(&config, &settings, &stop, &log, &inbox, sink, out);
    // Its helper, if one is still there, is shut down before the worker
    // ends, waiting at most `display::SHUTDOWN_WAIT`.
    drop(display);
    0
}

/// Do what the daemon sends until the input closes, a stop comes, or a job
/// or the start-up needs a fresh process. `progress` (`None`: off) observes
/// each job and each recovered document; a job's generation is ended and
/// sealed before its end is sent.
fn serve(
    config: &Config,
    settings: &Arc<JobSettings>,
    stop: &Arc<AtomicBool>,
    log: &Arc<dyn Log>,
    inbox: &mpsc::Receiver<String>,
    progress: Option<&dyn Sink>,
    out: &mut dyn Write,
) {
    let lease_path = lease::worker_lease(&config.spool_dir);
    while let Some(line) = next_line(inbox, stop, None) {
        let (message, lease, restart) = match parse_to_worker(&line) {
            Ok(ToWorker::Startup) => {
                let (ready, lease) = start_up(config, settings, stop, log, progress, &lease_path);
                let Some(ready) = ready else {
                    // Stopped while it waited for the lease.
                    return;
                };
                let restart = match &ready {
                    FromWorker::Ready { restart, .. } => restart.clone(),
                    _ => None,
                };
                (ready, lease, restart)
            }
            Ok(ToWorker::Job(target)) => {
                let (end, restart, lease) =
                    run_one(settings, stop, &target, log, progress, &lease_path);
                if let Some(why) = &restart {
                    log.line(&format!("the job worker ends after this job: {why}"));
                }
                let message = FromWorker::End {
                    end,
                    restart: restart.clone(),
                };
                (message, lease, restart)
            }
            Ok(ToWorker::Config { .. }) | Err(_) => {
                log.line("the job worker got a line it does not know; it is ignored");
                continue;
            }
        };
        // A worker that ends now keeps the lease until the process has
        // ended; one that goes on lets go of it before it reports, so that
        // the daemon, told, finds it free.
        let ending = restart.is_some() || stop.load(Ordering::SeqCst);
        if let Some(held) = lease {
            if ending {
                held.until_exit();
            } else {
                drop(held);
            }
        }
        if send(out, &message).is_err() || ending {
            return;
        }
    }
}

/// Take the worker lease at `path` for a job, waiting at most
/// [`JOB_LEASE_WAIT`]; the reason the job is refused if it cannot be had.
fn job_lease(path: &Path, stop: &AtomicBool) -> Result<lease::Held, String> {
    let mut holder = None;
    match lease::take_waiting(path, stop, Some(Instant::now() + JOB_LEASE_WAIT), |pid| {
        holder = pid;
    }) {
        Ok(Some(held)) => Ok(held),
        Ok(None) => Err(format!(
            "another scand job worker{} holds the scanner and the spool; this job does not \
             start (the paper stays in the feeder)",
            holder.map_or_else(String::new, |pid| format!(" (process {pid})"))
        )),
        Err(e) => Err(format!(
            "the worker lease cannot be taken ({e}); this job does not start"
        )),
    }
}

/// The start-up work, under the worker lease: the Vision check (with
/// repairs) and start-up recovery. `None` if a stop came while it waited for
/// the lease.
fn start_up(
    config: &Config,
    settings: &Arc<JobSettings>,
    stop: &Arc<AtomicBool>,
    log: &Arc<dyn Log>,
    progress: Option<&dyn Sink>,
    lease_path: &Path,
) -> (Option<FromWorker>, Option<lease::Held>) {
    let lease = match lease::take_waiting(lease_path, stop, None, |pid| {
        log.line(&format!(
            "another job worker{} still holds the worker lease (a scan or its processing is \
             not over); start-up recovery waits for it",
            pid.map_or_else(String::new, |pid| format!(" (process {pid})"))
        ));
    }) {
        Ok(Some(held)) => Some(held),
        Ok(None) => return (None, None),
        Err(e) => {
            log.line(&format!(
                "the worker lease cannot be taken ({e}); start-up recovery is skipped and any \
                 interrupted job stays in the spool"
            ));
            None
        }
    };
    VISION_CHECKED.store(true, Ordering::SeqCst);
    let refused = check_at_start(config.notify, log).err();
    if refused.is_some() {
        log.line("start-up recovery skipped: any interrupted job stays in the spool");
    } else if lease.is_some() {
        let mut notifier = make_notifier(config.notify, log);
        let recognize = |images: &[Vec<u8>]| vision_recognize_until(images, stop);
        recover(
            &config.spool_dir,
            settings,
            &recognize,
            stop,
            &mut notifier,
            progress,
            &**log,
        );
    }
    let restart = hang_reason();
    (Some(FromWorker::Ready { refused, restart }), lease)
}

/// One job, under the worker lease, with its readers and Vision getting
/// ready while the scan runs. Returns the job's end, why the worker must end
/// after it (if it must), and the lease. Its progress is one generation in
/// `progress`, begun as the job begins (a job refused for the lease shows
/// nothing) and ended, and sealed, with the job's end before it returns.
fn run_one(
    settings: &Arc<JobSettings>,
    stop: &Arc<AtomicBool>,
    target: &JobTarget,
    log: &Arc<dyn Log>,
    progress: Option<&dyn Sink>,
    lease_path: &Path,
) -> (JobEnd, Option<String>, Option<lease::Held>) {
    let held = match job_lease(lease_path, stop) {
        Ok(held) => held,
        Err(why) => {
            log.line(&why);
            return (refused_end(why), None, None);
        }
    };
    // The elapsed time starts here, at the job's own start: not while the
    // paper waited in the feeder or the job waited for a worker.
    let tracker = Tracker::start_if(progress, Kind::Live);
    let mut scan_starts = || warm_up(settings, stop, log);
    let mut refused: Option<String> = None;
    let mut before_pages = || {
        let gate = {
            let mut lines = LineLog::new(&**log);
            health::before_pages(&mut lines)
        };
        match gate {
            Ok(_) => health::job_ran(),
            Err(damaged) => {
                log.line(&format!("vision self-check: {damaged}"));
                refused = Some(
                    "Apple Vision's model failed its check during the job; its pages wait in \
                     the spool for the repair"
                        .to_owned(),
                );
                // Processing stops at its first step and leaves the pages
                // in the spool; this worker ends after the job.
                stop.store(true, Ordering::SeqCst);
            }
        }
    };
    let end = real_job(
        settings,
        stop,
        target,
        &mut scan_starts,
        &mut before_pages,
        &tracker,
        &**log,
    );
    // The outcome, then the seal: a display started late must not show a
    // job whose end is already on its way to the daemon.
    tracker.end(&end);
    let restart = refused.or_else(hang_reason);
    (end, restart, Some(held))
}

/// Start getting every reader and Vision ready, each on a thread of its own
/// that logs how long it took (counts and times only). The job does not wait
/// for them: a batch that comes before its reader is ready waits for it
/// there, and the job waits for Vision's check once its pages are on disk.
fn warm_up(settings: &Arc<JobSettings>, stop: &Arc<AtomicBool>, log: &Arc<dyn Log>) {
    let readers = settings.readers.len() + settings.tiebreaks.len();
    for index in 0..readers {
        let (settings, stop, log) = (Arc::clone(settings), Arc::clone(stop), Arc::clone(log));
        let _ = std::thread::Builder::new()
            .name("scand-warm-up".to_owned())
            .spawn(move || {
                let Some(reader) = settings
                    .readers
                    .iter()
                    .chain(&settings.tiebreaks)
                    .nth(index)
                else {
                    return;
                };
                let started = Instant::now();
                match reader.warm_up(Some(&stop)) {
                    Ok(false) | Err(ReadError::Stopped) => {}
                    Ok(true) => log.line(&format!(
                        "{}: ready ahead of the pages in {:.2} s",
                        reader.name(),
                        started.elapsed().as_secs_f64()
                    )),
                    Err(e) => log.line(&format!(
                        "{}: could not get ready ahead of the pages ({e}); its first batch \
                         tries again",
                        reader.name()
                    )),
                }
            });
    }
    // Vision's model is loaded by its check, once per process (a later job
    // checks again before its pages only if the model changed).
    if VISION_CHECKED.swap(true, Ordering::SeqCst) {
        return;
    }
    let log = Arc::clone(log);
    let _ = std::thread::Builder::new()
        .name("scand-warm-up-vision".to_owned())
        .spawn(move || {
            let started = Instant::now();
            let report = health::check();
            log.line(&format!(
                "vision: model loaded and checked ahead of the pages in {:.2} s ({})",
                started.elapsed().as_secs_f64(),
                if report.usable() {
                    "sound"
                } else {
                    "not sound"
                }
            ));
        });
}

/// Why the worker needs a fresh process because of Vision reads it
/// abandoned ([`vision::watch`]): their threads may still be stuck in Vision.
fn hang_reason() -> Option<String> {
    let abandoned = vision::watch::abandoned();
    (abandoned > 0).then(|| {
        format!(
            "{abandoned} Vision {} did not answer in time and cannot be ended",
            if abandoned == 1 { "read" } else { "reads" }
        )
    })
}

/// The Vision self-check at the start ([`health::startup`]: a damaged model
/// is repaired by removing this program's model cache and restarting the
/// worker). A model that stays damaged is logged and notified, and the
/// daemon refuses every job before it scans until the model cache changes;
/// the message is the error.
fn check_at_start(notify: NotifyMode, log: &Arc<dyn Log>) -> Result<(), String> {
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
            Ok(())
        }
        Err(damaged) => {
            log.line(&format!(
                "vision self-check: {damaged} Every job is refused, before it scans, until \
                 the model cache changes (`scand doctor --repair`); paper left in the feeder by \
                 a refused job is scanned only after the feeder was emptied and loaded again."
            ));
            make_notifier(notify, log).notify(&Notice::VisionDamaged);
            Err(damaged.to_string())
        }
    }
}

#[cfg(test)]
mod tests;
