//! The job worker: `scand worker`, the process in which the daemon's jobs
//! run, and the lines it exchanges with the daemon.
//!
//! # Why a process
//!
//! Apple Vision keeps its text model in the process that used it: measured
//! on the synthetic pages, a process that had read six pages stayed at about
//! 85 MB of footprint 35 s after the last read (70 MB of `malloc` memory and
//! the model's neural-engine buffers, against 4 MB before), and no Vision
//! call gives it back. The local engines' servers hold about 1 GB of model
//! each. So everything a job loads lives in a worker process of its own,
//! the same `scand` executable run as `scand worker`, and is given back by
//! ending that process: the daemon ([`super::process_jobs`]) starts the
//! worker when a job starts, sends it every job while it lives, and ends it
//! once no job has run for the idle time (`idle_unload_seconds`). The engine
//! servers are the worker's children and end with it.
//!
//! # What the worker does
//!
//! It loads the same configuration as the daemon (the daemon's own
//! arguments, after `worker`) and says hello. Started with `--startup` (by
//! the daemon at its own start), it first checks Apple Vision's model as the
//! daemon did ([`health::startup`], repairing by restarting itself) and runs
//! start-up recovery ([`super::recover`]), and reports both. Then it reads
//! jobs, one line each, and runs them one at a time ([`real_job`]): when a
//! job starts, while the scanner is still feeding the first sheet, each
//! reader is told to get ready on a thread of its own (an engine reader
//! starts its server, which loads its model: [`crate::reader::Reader::warm_up`]) and
//! Vision's check (which loads Vision's model) runs on another, so the
//! loading is over before the pages are; once the pages are on disk the job
//! waits for that check ([`health::before_pages`]) and reads them. It ends
//! when its input closes (the daemon releases it, or the daemon ended), on
//! `SIGTERM` or `SIGINT` (as the daemon's stop: a running scan is finished
//! and its processing left for start-up recovery), and after a job that
//! needs a fresh process.
//!
//! # A fresh process
//!
//! A job that abandoned a Vision read (its thread is stuck in Vision) or
//! whose model failed its check reports that it needs a fresh process, and
//! the worker ends: the daemon then restarts itself (as it did before there
//! was a worker), and its start-up worker repairs the model and finishes the
//! job from the spool. The job's pages stay in the spool meanwhile.
//!
//! # The lines
//!
//! One JSON object per line, in both directions. To the worker:
//! `{"type":"job","addr":"192.0.2.10:1865"}`. From it:
//! `{"type":"hello","protocol":1}` first (again after a restart for a
//! repair), `{"type":"ready","refused":null,"restart":null}` after the
//! start-up work, and `{"type":"end",...}` after each job, with the job's
//! result ([`crate::scan::outcome::wire`]) or the spool it left, and the
//! reason it needs a fresh process, if it does. Log lines go to standard
//! error, which the worker shares with the daemon.

use std::ffi::OsString;
use std::io::{self, BufRead, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Instant;

use serde_json::{Value, json};

use super::cli::{Env, WriterLog, make_notifier, register_signals};
use super::jobs::{JobSettings, LineLog, real_job};
use super::recover::recover;
use super::{JobEnd, JobTarget, Log};
use crate::config::{load, parse_flags};
use crate::notify::{Notice, Notifier};
use crate::pipeline::cli::vision_recognize_until;
use crate::reader::ReadError;
use crate::scan::outcome::wire;
use crate::vision::{self, health};

/// The version of the lines; a worker of another version is refused.
pub const PROTOCOL: u64 = 1;

/// The command that runs a worker (`scand worker`).
pub const COMMAND: &str = "worker";

/// The flag that makes it the start-up worker.
pub const STARTUP: &str = "--startup";

/// Exit status of a worker whose arguments or configuration are refused.
const EXIT_USAGE: u8 = 2;

/// The longest line read from the daemon.
const MAX_LINE: u64 = 64 * 1024;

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
                JobEnd::Interrupted { spool } => json!({
                    "type": "end",
                    "interrupted": spool.to_string_lossy(),
                    "restart": restart,
                }),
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

/// Run `scand worker [--startup] <the daemon's arguments>`: the daemon starts
/// it; it is not a command for people.
pub fn run(args: &[OsString], env: &Env, out: &mut dyn Write, err: &mut dyn Write) -> u8 {
    let (startup, rest) = match args.first() {
        Some(first) if first == STARTUP => (true, &args[1..]),
        _ => (false, args),
    };
    let config = match parse_flags(rest).and_then(|parsed| load(&parsed, env.home.as_deref())) {
        Ok(config) => config,
        Err(e) => {
            let _ = writeln!(err, "scand worker: {e}");
            return EXIT_USAGE;
        }
    };
    let settings = match config.job_settings() {
        Ok(settings) => Arc::new(settings),
        Err(e) => {
            let _ = writeln!(err, "scand worker: {e}");
            return EXIT_USAGE;
        }
    };
    let stop = Arc::new(AtomicBool::new(false));
    if let Err(e) = register_signals(&stop) {
        let _ = writeln!(err, "scand worker: cannot install the signal handlers: {e}");
        return 1;
    }
    let log: Arc<dyn Log> = Arc::new(WriterLog::new(io::stderr()));
    health::refuse_restart_when(Arc::clone(&stop));
    vision::watch::set_timeout_seconds(config.vision_timeout.as_secs());
    if config.allow_damaged_vision {
        health::set_on_damage(health::OnDamage::Continue);
    }
    if send(out, &FromWorker::Hello { protocol: PROTOCOL }).is_err() {
        return 0;
    }
    if startup {
        VISION_CHECKED.store(true, Ordering::SeqCst);
        let refused = check_at_start(config.notify, &log).err();
        if refused.is_some() {
            log.line("start-up recovery skipped: any interrupted job stays in the spool");
        } else {
            let mut notifier = make_notifier(config.notify, &log);
            let recognize = |images: &[Vec<u8>]| vision_recognize_until(images, &stop);
            recover(
                &config.spool_dir,
                &settings,
                &recognize,
                &stop,
                &mut notifier,
                &*log,
            );
        }
        let restart = hang_reason();
        let ended = restart.is_some();
        if send(out, &FromWorker::Ready { refused, restart }).is_err() || ended {
            return 0;
        }
    }
    serve(&settings, &stop, &log, out);
    0
}

/// Read jobs until the input closes or a stop comes, and run each.
fn serve(
    settings: &Arc<JobSettings>,
    stop: &Arc<AtomicBool>,
    log: &Arc<dyn Log>,
    out: &mut dyn Write,
) {
    let (lines, inbox) = mpsc::channel::<String>();
    // Standard input is read on a thread of its own, so that a stop is seen
    // while no job runs.
    let reader = std::thread::Builder::new()
        .name("scand-worker-input".to_owned())
        .spawn(move || {
            let mut input = io::stdin().lock();
            loop {
                let mut line = Vec::new();
                match io::Read::take(&mut input, MAX_LINE).read_until(b'\n', &mut line) {
                    Ok(0) | Err(_) => return,
                    Ok(_) => {
                        let text = String::from_utf8_lossy(&line).trim().to_owned();
                        if lines.send(text).is_err() {
                            return;
                        }
                    }
                }
            }
        });
    if reader.is_err() {
        log.line("the job worker cannot read its input; it ends");
        return;
    }
    loop {
        if stop.load(Ordering::SeqCst) {
            return;
        }
        let line = match inbox.recv_timeout(super::TICK) {
            Ok(line) => line,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        };
        if line.is_empty() {
            continue;
        }
        let target = match parse_job(&line) {
            Ok(target) => target,
            Err(why) => {
                log.line(&format!(
                    "the job worker got a line it does not know ({why})"
                ));
                continue;
            }
        };
        let (end, restart) = run_one(settings, stop, &target, log);
        if let Some(why) = &restart {
            log.line(&format!("the job worker ends after this job: {why}"));
        }
        let ended = restart.is_some();
        if send(out, &FromWorker::End { end, restart }).is_err() || ended {
            return;
        }
    }
}

/// One job, with its readers and Vision getting ready while the scan runs.
/// Returns the job's end and why the worker must end after it, if it must.
fn run_one(
    settings: &Arc<JobSettings>,
    stop: &Arc<AtomicBool>,
    target: &JobTarget,
    log: &Arc<dyn Log>,
) -> (JobEnd, Option<String>) {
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
        &**log,
    );
    let restart = refused.or_else(hang_reason);
    (end, restart)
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
fn check_at_start(notify: bool, log: &Arc<dyn Log>) -> Result<(), String> {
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
