//! Fetching from Hugging Face: the [`Fetch`] trait (the tests give a fake
//! hub), and [`Curl`], which runs the system's `/usr/bin/curl`.
//!
//! `curl` is run with an explicit argument vector (no shell), with `-q`
//! first so that no `~/.curlrc` adds options, headers or credentials;
//! `--proto =https --proto-redir =https --tlsv1.2`, so that it speaks
//! HTTPS only, also after Hugging Face's redirect to its download network;
//! `--fail`, so that an HTTP error is an error and its page is not taken for
//! the file; and no token, cookie or `.netrc`. A redirect may lead to any
//! HTTPS host (there is no list of allowed hosts): what is fetched counts
//! only once it has the pinned size and SHA-256, so the host is trusted for
//! nothing. The proxy variables of the environment (`https_proxy`,
//! `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`) are honoured by `curl` as usual,
//! credentials in them included. Its output goes to a pipe that this
//! program reads, counts and hashes: `curl` never opens a file.
//!
//! Every fetch has a time limit in proportion to the bytes expected
//! ([`time_limit`]), given to `curl` (`--max-time`) and kept by a watchdog
//! thread that owns the child: on the limit, when the bytes are refused or
//! cannot be written, and on SIGINT or SIGTERM to scand during the fetch, it
//! kills `curl` and reaps it. Outside a fetch those signals keep their
//! default action.

use std::io::{self, Read};
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// Where models are fetched from.
pub const HUB: &str = "https://huggingface.co";

/// The system's `curl`.
const CURL: &str = "/usr/bin/curl";

/// The `User-Agent` sent: the program's name only.
const USER_AGENT: &str = "scand-model-install";

/// The time limit's fixed part, in seconds.
const LIMIT_BASE_SECS: u64 = 120;

/// The slowest average rate a fetch may have, in bytes per second.
const LIMIT_MIN_RATE: u64 = 50_000;

/// How long past `curl`'s own limit the watchdog waits before it kills it.
const GRACE: Duration = Duration::from_secs(15);

/// How often the watchdog looks.
const TICK: Duration = Duration::from_millis(20);

/// The most of `curl`'s standard error kept (its end).
const STDERR_LIMIT: usize = 64 << 10;

/// Why a fetch did not finish.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FetchError {
    /// The server said the URL is not there (HTTP 401, 403 or 404:
    /// Hugging Face answers 401 for a repository that does not exist).
    NotFound(u16),
    /// The sink refused the bytes (more than expected); holds why.
    Refused(String),
    /// The sink could not keep the bytes (a write on this Mac failed: a
    /// full disk); holds why.
    Local(String),
    /// SIGINT or SIGTERM arrived during the fetch.
    Interrupted,
    /// Anything else: no network, a reset connection, a server error, the
    /// time limit.
    Failed(String),
}

impl std::fmt::Display for FetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound(code) => write!(f, "not found (HTTP {code})"),
            Self::Interrupted => write!(f, "interrupted"),
            Self::Refused(why) | Self::Local(why) | Self::Failed(why) => write!(f, "{why}"),
        }
    }
}

/// Why a sink stopped a fetch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SinkError {
    /// The bytes are not wanted (more than expected).
    Refused(String),
    /// The bytes could not be kept here (a failed write).
    Local(String),
}

/// The receiver of a fetch's bytes; an error stops the fetch.
pub type Sink<'a> = dyn FnMut(&[u8]) -> Result<(), SinkError> + 'a;

/// Something that fetches URLs below [`HUB`].
pub trait Fetch {
    /// Give the bytes of `url` from byte `offset` on to `sink`, as they
    /// come; about `expect` bytes are expected (for the time limit).
    ///
    /// # Errors
    /// See [`FetchError`].
    fn fetch(
        &mut self,
        url: &str,
        offset: u64,
        expect: u64,
        sink: &mut Sink<'_>,
    ) -> Result<(), FetchError>;
}

/// The time limit of a fetch of `bytes` bytes: two minutes, and a second
/// for each 50 kB.
#[must_use]
pub fn time_limit(bytes: u64) -> Duration {
    Duration::from_secs(LIMIT_BASE_SECS + bytes / LIMIT_MIN_RATE)
}

/// [`Fetch`] with `curl`.
pub struct Curl {
    program: PathBuf,
    /// Set when the fetch is to stop (SIGINT or SIGTERM, or a test).
    interrupt: Arc<AtomicBool>,
    /// Whether this fetch takes SIGINT and SIGTERM over while it runs.
    signals: bool,
    limit: fn(u64) -> Duration,
    grace: Duration,
}

impl Curl {
    /// `/usr/bin/curl`, stopped by SIGINT or SIGTERM to this program.
    #[must_use]
    pub fn system() -> Self {
        Self {
            program: PathBuf::from(CURL),
            interrupt: signal_flags().0.clone(),
            signals: true,
            limit: time_limit,
            grace: GRACE,
        }
    }

    /// Another program in `curl`'s place (the tests' fake child), stopped
    /// by `interrupt`, with its own time limit and no grace.
    #[cfg(test)]
    pub(crate) fn fake(
        program: PathBuf,
        interrupt: Arc<AtomicBool>,
        limit: fn(u64) -> Duration,
    ) -> Self {
        Self {
            program,
            interrupt,
            signals: false,
            limit,
            grace: Duration::ZERO,
        }
    }
}

/// The flag that SIGINT and SIGTERM set, and the flag that says no fetch
/// runs (when it is set, those signals take their default action: the
/// program ends). Registered once.
fn signal_flags() -> &'static (Arc<AtomicBool>, Arc<AtomicBool>) {
    static FLAGS: OnceLock<(Arc<AtomicBool>, Arc<AtomicBool>)> = OnceLock::new();
    FLAGS.get_or_init(|| {
        let interrupted = Arc::new(AtomicBool::new(false));
        let idle = Arc::new(AtomicBool::new(true));
        for signal in [signal_hook::consts::SIGINT, signal_hook::consts::SIGTERM] {
            // Outside a fetch the default action stays: a signal ends the
            // program (curl, in the same process group, gets SIGINT from
            // the terminal too).
            let _ = signal_hook::flag::register_conditional_default(signal, Arc::clone(&idle));
            let _ = signal_hook::flag::register(signal, Arc::clone(&interrupted));
        }
        (interrupted, idle)
    })
}

/// While it lives, SIGINT and SIGTERM only set the interrupt flag.
struct Busy(&'static AtomicBool);

impl Busy {
    fn enter() -> Self {
        let idle = &signal_flags().1;
        idle.store(false, Ordering::SeqCst);
        Self(idle)
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// The argument vector for fetching `url` from byte `offset` on, to
/// standard output, within `limit`, with the HTTP status of the last
/// response written to standard error as the last line.
#[must_use]
pub fn curl_args(url: &str, offset: u64, limit: Duration) -> Vec<String> {
    let mut args: Vec<String> = [
        "-q",
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--max-redirs",
        "5",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--tlsv1.2",
        "--user-agent",
        USER_AGENT,
        "--connect-timeout",
        "30",
        // A transfer slower than 1 kB/s for a minute has stalled.
        "--speed-limit",
        "1024",
        "--speed-time",
        "60",
        "--write-out",
        "%{stderr}\n%{http_code}\n",
        "--output",
        "-",
    ]
    .iter()
    .map(|&s| s.to_owned())
    .collect();
    args.push("--max-time".to_owned());
    args.push(limit.as_secs().max(1).to_string());
    if offset > 0 {
        args.push("--continue-at".to_owned());
        args.push(offset.to_string());
    }
    args.push("--".to_owned());
    args.push(url.to_owned());
    args
}

/// The HTTP status on the last line of `curl`'s standard error, and the
/// rest of it.
fn split_status(stderr: &str) -> (Option<u16>, String) {
    let text = stderr.trim_end();
    match text.rsplit_once('\n') {
        Some((rest, last)) => (last.trim().parse().ok(), rest.trim().to_owned()),
        None => (text.trim().parse().ok(), String::new()),
    }
}

/// How the child ended.
enum End {
    /// On its own.
    Exited(io::Result<ExitStatus>),
    /// Killed by the watchdog, for this reason, then reaped.
    Killed(Stop),
}

/// Why the watchdog killed the child.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stop {
    /// The reader stopped (the sink refused or failed).
    Abort,
    Interrupt,
    Deadline,
}

/// Watch `child` until it ends, or kill and reap it when `abort` or
/// `interrupt` is set or `deadline` passes.
fn watch(mut child: Child, abort: &AtomicBool, interrupt: &AtomicBool, deadline: Instant) -> End {
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return End::Exited(Ok(status)),
            Ok(None) => {}
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return End::Exited(Err(e));
            }
        }
        let stop = if abort.load(Ordering::SeqCst) {
            Some(Stop::Abort)
        } else if interrupt.load(Ordering::SeqCst) {
            Some(Stop::Interrupt)
        } else if Instant::now() >= deadline {
            Some(Stop::Deadline)
        } else {
            None
        };
        if let Some(stop) = stop {
            let _ = child.kill();
            let _ = child.wait();
            return End::Killed(stop);
        }
        std::thread::sleep(TICK);
    }
}

/// Read `stream` to its end, keeping its last [`STDERR_LIMIT`] bytes.
fn drain_tail(mut stream: impl Read) -> String {
    let mut kept: Vec<u8> = Vec::new();
    let mut buf = [0_u8; 8192];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                kept.extend_from_slice(&buf[..n]);
                if kept.len() > 2 * STDERR_LIMIT {
                    kept.drain(..kept.len() - STDERR_LIMIT);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    if kept.len() > STDERR_LIMIT {
        kept.drain(..kept.len() - STDERR_LIMIT);
    }
    String::from_utf8_lossy(&kept).into_owned()
}

impl Fetch for Curl {
    fn fetch(
        &mut self,
        url: &str,
        offset: u64,
        expect: u64,
        sink: &mut Sink<'_>,
    ) -> Result<(), FetchError> {
        if !url.starts_with(&format!("{HUB}/")) {
            return Err(FetchError::Failed(format!("refused to fetch {url}")));
        }
        let _busy = self.signals.then(Busy::enter);
        if self.interrupt.load(Ordering::SeqCst) {
            return Err(FetchError::Interrupted);
        }
        let limit = (self.limit)(expect);
        let mut child = Command::new(&self.program)
            .args(curl_args(url, offset, limit))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| FetchError::Failed(format!("{}: {e}", self.program.display())))?;
        let mut stdout = child.stdout.take().expect("piped");
        let stderr = child.stderr.take().expect("piped");
        let abort = Arc::new(AtomicBool::new(false));
        let deadline = Instant::now() + limit + self.grace;
        let (end, errors, stopped) = std::thread::scope(|s| {
            let errors = s.spawn(move || drain_tail(stderr));
            let watchdog = {
                let (abort, interrupt) = (Arc::clone(&abort), Arc::clone(&self.interrupt));
                s.spawn(move || watch(child, &abort, &interrupt, deadline))
            };
            let mut buf = vec![0_u8; 1 << 20];
            let mut stopped = None;
            loop {
                match stdout.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if let Err(why) = sink(&buf[..n]) {
                            stopped = Some(why);
                            break;
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => {
                        stopped = Some(SinkError::Local(format!("reading from curl: {e}")));
                        break;
                    }
                }
            }
            if stopped.is_some() {
                abort.store(true, Ordering::SeqCst);
            }
            drop(stdout);
            let end = watchdog
                .join()
                .unwrap_or_else(|_| End::Exited(Err(io::Error::other("the watchdog failed"))));
            (end, errors.join().unwrap_or_default(), stopped)
        });
        let (code, message) = split_status(&errors);
        match stopped {
            Some(SinkError::Refused(why)) => return Err(FetchError::Refused(why)),
            Some(SinkError::Local(why)) => return Err(FetchError::Local(why)),
            None => {}
        }
        match end {
            End::Killed(Stop::Interrupt) => Err(FetchError::Interrupted),
            End::Killed(Stop::Deadline) => Err(FetchError::Failed(format!(
                "no end within the time limit of {} s",
                limit.as_secs()
            ))),
            End::Killed(Stop::Abort) => Err(FetchError::Failed("stopped".to_owned())),
            End::Exited(Ok(s)) if s.success() => Ok(()),
            End::Exited(Ok(s)) => match code {
                Some(c @ (401 | 403 | 404)) => Err(FetchError::NotFound(c)),
                _ => Err(FetchError::Failed(if message.is_empty() {
                    format!("curl {s}")
                } else {
                    message
                })),
            },
            End::Exited(Err(e)) => Err(FetchError::Failed(format!(
                "{}: {e}",
                self.program.display()
            ))),
        }
    }
}

#[cfg(test)]
mod tests;
