//! Apple's language model on this Mac as the name model (`--name-model apple`).
//!
//! The Foundation Models framework is Swift only, so `scand` talks to it
//! through a small helper program, `scand-apple-name` (`bridge/apple-name`).
//! `build.rs` compiles it with `swiftc` and places it beside the `scand`
//! executable of the build (`target/<profile>/`); an installed `scand` needs
//! it in the same directory. Nothing is embedded, copied or cached.
//!
//! # Finding and running the helper
//!
//! The helper is looked for in one place only: the directory of `scand`'s
//! own executable, canonicalised (symbolic links resolved). It is used only
//! if it is a regular file (not a link), owned by the user `scand` runs as or
//! by root, executable by its owner and not writable by group or others, in
//! a directory owned by that user or root that is not writable by group or
//! others; otherwise the model reports itself unavailable and says which of
//! these failed ([`Unavailable`]). It is run by that absolute path, once per
//! request, as the leader of its own process group, with a fixed minimal
//! environment ([`ENVIRONMENT`] copied from `scand`'s, `PATH` fixed), the
//! working directory `/`, and no descriptor of `scand` but its three pipes
//! (`child_fds`). The page text goes to its standard input, never into its
//! arguments or environment. One JSON object goes in, one JSON line comes
//! out; the helper contains no network code and passes the text (and the
//! page's picture, when the request names one) to the Foundation Models
//! service of this Mac.
//!
//! # The deadline, the stop flag and shutdown
//!
//! Each request has one deadline: `--name-timeout` from its start, or the
//! naming deadline of the request ([`Request::deadline`]) if that comes
//! first. It starts before the helper is looked for: the lookup, the spawn
//! and the answer are all inside it, and once it has passed no helper is
//! started. The wait for the answer
//! also watches the daemon's stop flag. Whenever the wait ends (answer,
//! deadline, stop), the helper's process group gets SIGKILL and its leader is
//! reaped within [`REAP_BUDGET`], after which it is left to a background
//! reaper; nothing waits longer. The group is registered with the program's
//! shutdown (`reader::group`): `scand`'s exit kills it, and after
//! that no helper starts.
//!
//! # What the helper does
//!
//! `check` reports `SystemLanguageModel.default.availability` (and the
//! context window, which is 0 when the model service cannot be reached from
//! this process). `name` measures the prompt with the model's own token
//! counter, shortens only the page text and only from its end until the
//! prompt fits the request's token budget
//! ([`TOKEN_BUDGET`](super::request::TOKEN_BUDGET)) and, with 256 tokens for
//! the answer, the context window, and then
//! asks for a plain text answer of at most 96 tokens under Apple's default
//! guardrails, with greedy sampling (the same text gives the same name): for
//! naming, a title line and a source line. A plain answer, not a
//! guided-generation schema: on made-up pages the schema was refused where
//! plain text was not, under either guardrail setting, for a title alone and
//! for a title and a source (DESIGN.md, "Model-written names"). The
//! instructions are the system role, the page text is in the prompt. The
//! answer goes through the same cleaning and checks as every other model's.
//!
//! A request may also name a picture of the first page ([`Request::image`],
//! `--name-input image+text`): a JPEG or PNG file the job wrote, whose path
//! goes in the JSON on standard input. The helper reads it (the one file it
//! opens), scales it to
//! [`IMAGE_MAX_PIXELS`](super::request::IMAGE_MAX_PIXELS) on its longer side
//! as its orientation tag shows it, and attaches it to the prompt after the
//! text (`Attachment` of the Foundation Models framework, macOS 27); its
//! tokens count against the budget like the text's. On a macOS older than
//! 27, with a model that lacks the vision capability, or when the framework
//! refuses the attachment, it answers `image_unsupported`
//! ([`BridgeError::ImageUnsupported`]); a file it cannot read is
//! `image_unreadable`. The namer then asks again with the text alone. A
//! successful answer to a request with a picture says `"image":true`; one
//! without it (a helper built before pictures, which ignores the picture) is
//! [`BridgeError::ImageNotAttached`], and the namer asks again with the text
//! alone as well. `check` says `"image":true` when the helper attaches
//! pictures and the model takes them ([`ProcessBridge::takes_pictures`]).
//!
//! # Failures
//!
//! The helper names a kind of failure, never text, and nothing the helper
//! writes is ever copied into a message: an answer that is not the protocol
//! is one of the fixed [`Fault`]s, an unknown reason is
//! [`Unavailable::Unknown`]. A helper that exits with a status other than 0
//! has failed whatever it printed.

use std::fmt;
use std::fs;
use std::io::{Read, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::reader::group::Group;

/// The `--name-model` spec of this model.
pub const SPEC: &str = "apple";

/// The helper's file name, beside `scand`.
pub const HELPER_NAME: &str = "scand-apple-name";

/// How this `scand` was built (from `build.rs`): `built`, `skipped`
/// (`SCAND_SKIP_APPLE_BRIDGE=1`), `unsupported` (not macOS) or `failed`.
const BUILD: &str = env!("SCAND_APPLE_BRIDGE");

/// The variables copied from `scand`'s environment to the helper's, if set.
/// Nothing else is passed but `PATH`, which is [`PATH`].
pub const ENVIRONMENT: [&str; 8] = [
    "HOME",
    "USER",
    "LOGNAME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "LC_MESSAGES",
];

/// The helper's `PATH`: the system's directories only.
pub const PATH: &str = "/usr/bin:/bin:/usr/sbin:/sbin";

/// The most bytes of helper output that are read.
pub const MAX_OUTPUT: u64 = 16 * 1024;

/// How long the leader may take to be reaped after SIGKILL before it is left
/// to a background reaper.
pub const REAP_BUDGET: Duration = Duration::from_secs(2);

/// How often the wait looks at the clock and the stop flag.
const POLL: Duration = Duration::from_millis(20);

/// Why this `scand` has no helper of its own build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotBuilt {
    /// It was built with `SCAND_SKIP_APPLE_BRIDGE=1`.
    Skipped,
    /// It was built for a system other than macOS.
    Unsupported,
    /// The Swift build failed (no `swiftc`, an SDK older than 27, or a
    /// compile error; the build's warning said which).
    Failed,
}

/// Which check the helper's file or directory failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unsafe {
    /// The helper is not a regular file (a link, a directory, ...).
    NotAFile,
    /// The helper belongs to another user.
    FileOwner,
    /// Group or others may write the helper.
    FileWritable,
    /// Its owner may not execute the helper.
    NotExecutable,
    /// The directory belongs to another user.
    DirOwner,
    /// Group or others may write the directory.
    DirWritable,
}

impl fmt::Display for Unsafe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotAFile => "it is not a regular file",
            Self::FileOwner => "it belongs to neither this user nor root",
            Self::FileWritable => "group or others may write it",
            Self::NotExecutable => "it is not executable",
            Self::DirOwner => "its directory belongs to neither this user nor root",
            Self::DirWritable => "group or others may write its directory",
        })
    }
}

/// Why the model cannot be used now. The texts are fit for logs: they hold
/// no document text and nothing the helper wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unavailable {
    /// This `scand` was built without its helper, and none is beside it.
    NotBuilt(NotBuilt),
    /// The helper is not where it is looked for.
    Missing(PathBuf),
    /// The helper is there but fails a check.
    Unsafe(PathBuf, Unsafe),
    /// The directory of `scand`'s own executable is not known.
    NoExecutable,
    /// The helper could not be started.
    CannotStart(std::io::ErrorKind),
    /// The helper started but did not speak the protocol.
    Helper(Fault),
    /// The helper gave no answer within the deadline.
    NoAnswer,
    /// This Mac cannot run Apple Intelligence.
    DeviceNotEligible,
    /// Apple Intelligence is switched off.
    AppleIntelligenceNotEnabled,
    /// The model is not downloaded yet, or still being prepared.
    ModelNotReady,
    /// The model service did not answer this process (a sandbox, or no
    /// user session).
    ServiceUnreachable,
    /// A reason this `scand` does not know.
    Unknown,
}

impl Unavailable {
    /// The reason the helper reports, as a variant. Anything unknown is
    /// [`Unavailable::Unknown`]: the helper's text is never kept.
    fn from_code(code: &str) -> Self {
        match code {
            "deviceNotEligible" => Self::DeviceNotEligible,
            "appleIntelligenceNotEnabled" => Self::AppleIntelligenceNotEnabled,
            "modelNotReady" => Self::ModelNotReady,
            "serviceUnreachable" => Self::ServiceUnreachable,
            _ => Self::Unknown,
        }
    }
}

impl fmt::Display for Unavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotBuilt(NotBuilt::Skipped) => f.write_str(
                "this scand was built without its Apple model helper (SCAND_SKIP_APPLE_BRIDGE=1)",
            ),
            Self::NotBuilt(NotBuilt::Unsupported) => {
                f.write_str("this scand was built for a system without Apple's model")
            }
            Self::NotBuilt(NotBuilt::Failed) => f.write_str(
                "this scand was built without its Apple model helper (the Swift build failed: \
                 it needs swiftc and the macOS 27 SDK)",
            ),
            Self::Missing(path) => write!(
                f,
                "the Apple model helper is not installed beside scand ({} is missing)",
                path.display()
            ),
            Self::Unsafe(path, why) => {
                write!(
                    f,
                    "the Apple model helper {} is not used: {why}",
                    path.display()
                )
            }
            Self::NoExecutable => f.write_str("the directory of the scand program is not known"),
            Self::CannotStart(kind) => {
                write!(f, "the Apple model helper cannot be started ({kind})")
            }
            Self::Helper(fault) => write!(f, "the Apple model helper failed: {fault}"),
            Self::NoAnswer => f.write_str("the Apple model helper gave no answer in time"),
            Self::DeviceNotEligible => f.write_str("this Mac does not support Apple Intelligence"),
            Self::AppleIntelligenceNotEnabled => f.write_str(
                "Apple Intelligence is turned off (System Settings > Apple Intelligence & Siri)",
            ),
            Self::ModelNotReady => f.write_str(
                "the Apple language model on this Mac is not ready (still downloading or preparing)",
            ),
            Self::ServiceUnreachable => f.write_str(
                "the Apple language model service on this Mac did not answer (a sandbox or a \
                 session without a user)",
            ),
            Self::Unknown => f.write_str(
                "the Apple language model on this Mac is unavailable for a reason scand does \
                 not know",
            ),
        }
    }
}

/// Whether the model can be used, as `scand doctor` reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Availability {
    /// Ready; the context window is this many tokens.
    Available { context_tokens: u64 },
    /// Not usable, and why.
    Unavailable(Unavailable),
}

/// How the helper broke the protocol. Fixed texts only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// It wrote more than [`MAX_OUTPUT`] bytes.
    TooLarge,
    /// Its output is not one JSON object.
    NotJson,
    /// The object has neither a title nor a known error.
    NoTitle,
    /// It exited with a status other than 0 (or by a signal).
    ExitStatus,
    /// Its output could not be read, or a thread could not be started.
    Lost,
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TooLarge => "its answer is too large",
            Self::NotJson => "its answer is not a JSON object",
            Self::NoTitle => "its answer has no title",
            Self::ExitStatus => "it exited with a failure status",
            Self::Lost => "its answer was lost",
        })
    }
}

/// Why one request got no title. No document text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BridgeError {
    /// The model cannot be used.
    Unavailable(Unavailable),
    /// The model refused (a guardrail, or it declined to answer).
    Refused,
    /// The model does not support the language of the text.
    Language,
    /// The prompt did not fit the context window even after shortening.
    Context,
    /// The system limited the request rate.
    RateLimited,
    /// The deadline passed.
    Timeout(Duration),
    /// The stop flag was raised, or the program is shutting down.
    Stopped,
    /// The helper did not speak the protocol.
    Protocol(Fault),
    /// The model failed for another reason the helper reported.
    Failed,
    /// The request carried a picture and the model cannot take one here (a
    /// macOS older than 27, a model without the vision capability, or the
    /// framework refused the attachment as unsupported content).
    ImageUnsupported,
    /// The request carried a picture that the helper could not read, or
    /// whose path is not UTF-8.
    ImageUnreadable,
    /// The request carried a picture and the helper answered without saying
    /// that it attached it (`"image":true`): a helper built before pictures
    /// ignores the picture and answers from the text, so the answer cannot
    /// count as one with the picture.
    ImageNotAttached,
}

impl BridgeError {
    /// Whether this is a failure of the machinery rather than an answer
    /// about this text: the model or its helper cannot be reached or used
    /// (unavailable, timed out, rate limited, broken helper). A refusal, an
    /// unsupported language, a context overflow or a stop is not.
    #[must_use]
    pub fn is_outage(&self) -> bool {
        matches!(
            self,
            Self::Unavailable(_) | Self::Timeout(_) | Self::RateLimited | Self::Protocol(_)
        )
    }
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(why) => why.fmt(f),
            Self::Refused => f.write_str("the model declined to answer"),
            Self::Language => f.write_str("the model does not support this language"),
            Self::Context => f.write_str("the text does not fit the model's context window"),
            Self::RateLimited => f.write_str("the model is rate limited"),
            Self::Timeout(d) => write!(f, "timed out after {:.0} s", d.as_secs_f64()),
            Self::Stopped => f.write_str("stopped"),
            Self::Protocol(fault) => write!(f, "the Apple model helper failed: {fault}"),
            Self::Failed => f.write_str("the model failed"),
            Self::ImageUnsupported => f.write_str("the model cannot take the page's picture here"),
            Self::ImageUnreadable => f.write_str("the page's picture could not be read"),
            Self::ImageNotAttached => {
                f.write_str("the helper did not confirm that it attached the page's picture")
            }
        }
    }
}

/// One naming request. `head + text + tail` is the prompt, followed by the
/// picture of `image` if there is one: only `text` is ever shortened, from its end,
/// until the prompt (picture included) and the instructions fit `budget`
/// tokens (and the context window, less room for the answer). Its `Debug`
/// shows the sizes only: `text` is document text.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Request<'a> {
    /// A JPEG or PNG of the first page that the helper reads, scales down to
    /// [`IMAGE_MAX_PIXELS`](super::request::IMAGE_MAX_PIXELS) on its longer
    /// side (as its orientation tag shows it) and attaches after the prompt
    /// text; `None` for a text-only request, which is the same request as
    /// before pictures existed.
    pub image: Option<&'a Path>,
    /// The fixed instructions (the system role).
    pub instructions: &'a str,
    /// The prompt before the page text.
    pub head: &'a str,
    /// The page text, prepared as for every name model.
    pub text: &'a str,
    /// The prompt after the page text.
    pub tail: &'a str,
    /// The most tokens of the prompt, instructions included, as the model
    /// counts them.
    pub budget: u64,
    /// The request ends by this time at the latest, as by its own deadline
    /// if that comes first (naming as a whole has one deadline, of which
    /// each request gets what is left).
    pub deadline: Option<Instant>,
}

impl fmt::Debug for Request<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Request")
            .field("instructions_chars", &self.instructions.chars().count())
            .field("text_chars", &self.text.chars().count())
            .field("budget", &self.budget)
            .field("image", &self.image.is_some())
            .finish_non_exhaustive()
    }
}

/// What the model answered, and how the prompt was fitted.
#[derive(Clone, PartialEq, Eq)]
pub struct Answer {
    /// The title, as the model wrote it: untrusted, document text.
    pub title: String,
    /// The context window, in tokens.
    pub context_tokens: u64,
    /// The measured size of the prompt, instructions and schema, in tokens.
    pub prompt_tokens: u64,
    /// The text was shortened to fit.
    pub cut: bool,
    /// How much of the request's text the model was given, in UTF-8 bytes
    /// from its start (all of it unless `cut`), as the helper reports it.
    pub kept: Option<usize>,
}

impl Answer {
    /// The part of `text`, the request's text, that the model was given: its
    /// first [`kept`](Self::kept) bytes, or all of it when the helper did not
    /// say or said something that is not a prefix of it.
    #[must_use]
    pub fn seen<'t>(&self, text: &'t str) -> &'t str {
        self.kept.and_then(|kept| text.get(..kept)).unwrap_or(text)
    }
}

impl fmt::Debug for Answer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Answer")
            .field("title_chars", &self.title.chars().count())
            .field("context_tokens", &self.context_tokens)
            .field("prompt_tokens", &self.prompt_tokens)
            .field("cut", &self.cut)
            .field("kept", &self.kept)
            .finish()
    }
}

/// The way to the model: the helper process, or a fake in the tests.
pub trait Bridge: Send + Sync {
    /// Whether the model can be used.
    fn check(&self) -> Availability;

    /// Ask for a title. A raised `stop` ends the wait. An answer to a
    /// request with a picture ([`Request::image`]) means that the picture
    /// went with it: the helper said it attached it.
    ///
    /// # Errors
    /// See [`BridgeError`].
    fn name(&self, request: &Request<'_>, stop: Option<&AtomicBool>)
    -> Result<Answer, BridgeError>;
}

/// Where the helper is.
#[derive(Debug, Clone)]
enum Helper {
    /// Beside the running executable (`scand`).
    BesideExe,
    /// In this directory, checked as beside `scand` (the example and the
    /// real-model test, which run from other directories of the build).
    InDir(PathBuf),
    /// This program, unchecked (tests only).
    Program(PathBuf),
}

/// The real bridge: one helper process per request.
#[derive(Debug, Clone)]
pub struct ProcessBridge {
    timeout: Duration,
    helper: Helper,
}

impl ProcessBridge {
    /// The bridge `scand` uses: the helper beside its own executable, each
    /// request with `timeout` as its one deadline. Building it looks at
    /// nothing; the helper is first looked for by the first request.
    #[must_use]
    pub fn beside_exe(timeout: Duration) -> Self {
        Self {
            timeout,
            helper: Helper::BesideExe,
        }
    }

    /// The helper in `dir`, with the same checks as beside `scand` (for a
    /// program of the build that is not `scand` itself: the example, the
    /// real-model test).
    #[must_use]
    pub fn in_dir(dir: PathBuf, timeout: Duration) -> Self {
        Self {
            timeout,
            helper: Helper::InDir(dir),
        }
    }

    /// `program` run as the helper with no lookup and no check. For tests
    /// with scripted helpers only: `scand` never uses it.
    #[doc(hidden)]
    #[must_use]
    pub fn with_program(program: PathBuf, timeout: Duration) -> Self {
        Self {
            timeout,
            helper: Helper::Program(program),
        }
    }

    /// The program to run.
    fn program(&self) -> Result<PathBuf, Unavailable> {
        #[cfg(test)]
        tally::count(&tally::LOOKUPS);
        match &self.helper {
            Helper::Program(path) => Ok(path.clone()),
            Helper::InDir(dir) => locate(dir),
            Helper::BesideExe => {
                let exe = std::env::current_exe()
                    .and_then(fs::canonicalize)
                    .map_err(|_| Unavailable::NoExecutable)?;
                locate(exe.parent().ok_or(Unavailable::NoExecutable)?)
            }
        }
    }

    /// Run the helper with `args`, send it `input`, and return its one JSON
    /// answer, all within the one deadline.
    fn exchange(
        &self,
        args: &[&str],
        input: &[u8],
        stop: Option<&AtomicBool>,
        until: Option<Instant>,
    ) -> Result<Value, BridgeError> {
        let start = Instant::now();
        let own = start + self.timeout;
        let deadline = until.map_or(own, |until| until.min(own));
        // What the request was given, for its timeout's message.
        let allowed = deadline.saturating_duration_since(start);
        let stopped = || stop.is_some_and(|s| s.load(Ordering::SeqCst));
        let program = self.program().map_err(BridgeError::Unavailable)?;
        if stopped() {
            return Err(BridgeError::Stopped);
        }
        // A late start starts nothing.
        if Instant::now() >= deadline {
            return Err(BridgeError::Timeout(allowed));
        }
        let mut command = Command::new(&program);
        command
            .args(args)
            .env_clear()
            .env("PATH", PATH)
            .current_dir("/")
            .process_group(0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        for name in ENVIRONMENT {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
        crate::child_fds::only_the_pipes(&mut command);
        #[cfg(test)]
        tally::count(&tally::SPAWNS);
        let (mut group, pipes) = Group::spawn_registered(&mut command).map_err(|e| {
            if e.kind() == std::io::ErrorKind::Interrupted {
                BridgeError::Stopped
            } else {
                BridgeError::Unavailable(Unavailable::CannotStart(e.kind()))
            }
        })?;
        let outcome = wait(&mut group, pipes, input, deadline, &stopped).map_err(|e| match e {
            // The program's shutdown killed the helper.
            _ if crate::reader::group::shutting_down() => BridgeError::Stopped,
            BridgeError::Timeout(_) => BridgeError::Timeout(allowed),
            other => other,
        });
        group.kill_reap_within(REAP_BUDGET);
        let bytes = outcome?;
        if bytes.len() as u64 > MAX_OUTPUT {
            return Err(BridgeError::Protocol(Fault::TooLarge));
        }
        serde_json::from_slice::<Value>(&bytes)
            .ok()
            .filter(Value::is_object)
            .ok_or(BridgeError::Protocol(Fault::NotJson))
    }
}

/// Feed the helper `input`, read its output, and wait for it to exit, until
/// `deadline` or a stop. The output is returned only if the helper exited
/// with status 0.
fn wait(
    group: &mut Group,
    pipes: crate::reader::group::Pipes,
    input: &[u8],
    deadline: Instant,
    stopped: &dyn Fn() -> bool,
) -> Result<Vec<u8>, BridgeError> {
    let (Some(mut stdin), Some(stdout)) = (pipes.stdin, pipes.stdout) else {
        return Err(BridgeError::Protocol(Fault::Lost));
    };
    let input = input.to_vec();
    spawn(move || {
        // A helper that exits early closes the pipe; its status says why.
        let _ = stdin.write_all(&input);
    })?;
    let (sender, receiver) = mpsc::channel::<Vec<u8>>();
    spawn(move || {
        let mut bytes = Vec::new();
        let _ = stdout.take(MAX_OUTPUT + 1).read_to_end(&mut bytes);
        let _ = sender.send(bytes);
    })?;
    let bytes = loop {
        if stopped() {
            return Err(BridgeError::Stopped);
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(BridgeError::Timeout(Duration::ZERO));
        }
        match receiver.recv_timeout(left.min(POLL)) {
            Ok(bytes) => break bytes,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // A leader that has exited takes its group with it, so a
                // descendant cannot hold the output open.
                let _ = group.exited();
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(BridgeError::Protocol(Fault::Lost));
            }
        }
    };
    if bytes.len() as u64 > MAX_OUTPUT {
        return Ok(bytes);
    }
    // The output is complete; the helper must also have ended well.
    loop {
        if let Some(status) = group.exited() {
            return if status.success() {
                Ok(bytes)
            } else {
                Err(BridgeError::Protocol(Fault::ExitStatus))
            };
        }
        if stopped() {
            return Err(BridgeError::Stopped);
        }
        if Instant::now() >= deadline {
            return Err(BridgeError::Timeout(Duration::ZERO));
        }
        thread::sleep(POLL.min(deadline.saturating_duration_since(Instant::now())));
    }
}

/// The helper in `dir`, if it passes the checks of the module documentation.
///
/// # Errors
/// [`Unavailable::Missing`] or [`Unavailable::NotBuilt`] when it is not
/// there, [`Unavailable::Unsafe`] when a check fails.
pub fn locate(dir: &Path) -> Result<PathBuf, Unavailable> {
    let path = dir.join(HELPER_NAME);
    let me = rustix::process::getuid().as_raw();
    let trusted = |uid: u32| uid == me || uid == 0;
    let meta = match fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(match BUILD {
                "skipped" => Unavailable::NotBuilt(NotBuilt::Skipped),
                "unsupported" => Unavailable::NotBuilt(NotBuilt::Unsupported),
                "failed" => Unavailable::NotBuilt(NotBuilt::Failed),
                _ => Unavailable::Missing(path),
            });
        }
        Err(_) => return Err(Unavailable::Missing(path)),
    };
    let unsafe_ = |why| Err(Unavailable::Unsafe(path.clone(), why));
    if !meta.file_type().is_file() {
        return unsafe_(Unsafe::NotAFile);
    }
    if !trusted(meta.uid()) {
        return unsafe_(Unsafe::FileOwner);
    }
    if meta.mode() & 0o022 != 0 {
        return unsafe_(Unsafe::FileWritable);
    }
    if meta.mode() & 0o100 == 0 {
        return unsafe_(Unsafe::NotExecutable);
    }
    let Ok(dir_meta) = fs::metadata(dir) else {
        return Err(Unavailable::Missing(path));
    };
    if !trusted(dir_meta.uid()) {
        return unsafe_(Unsafe::DirOwner);
    }
    if dir_meta.mode() & 0o022 != 0 {
        return unsafe_(Unsafe::DirWritable);
    }
    Ok(path)
}

/// Start `work` on a thread of its own.
fn spawn(work: impl FnOnce() + Send + 'static) -> Result<(), BridgeError> {
    thread::Builder::new()
        .spawn(work)
        .map(drop)
        .map_err(|_| BridgeError::Protocol(Fault::Lost))
}

impl Bridge for ProcessBridge {
    fn check(&self) -> Availability {
        match self.exchange(&["check"], b"", None, None) {
            Ok(answer) => parse_check(&answer),
            Err(BridgeError::Unavailable(why)) => Availability::Unavailable(why),
            Err(BridgeError::Protocol(fault)) => {
                Availability::Unavailable(Unavailable::Helper(fault))
            }
            Err(BridgeError::Timeout(_) | BridgeError::Stopped) => {
                Availability::Unavailable(Unavailable::NoAnswer)
            }
            Err(_) => Availability::Unavailable(Unavailable::Unknown),
        }
    }

    fn name(
        &self,
        request: &Request<'_>,
        stop: Option<&AtomicBool>,
    ) -> Result<Answer, BridgeError> {
        let mut input = json!({
            "instructions": request.instructions,
            "head": request.head,
            "text": request.text,
            "tail": request.tail,
            "budget": request.budget,
        });
        // Only a request with a picture names one: a text-only request is
        // the same object as before pictures existed.
        if let Some(image) = request.image {
            let path = image.to_str().ok_or(BridgeError::ImageUnreadable)?;
            input["image"] = json!(path);
            input["image_max"] = json!(super::request::IMAGE_MAX_PIXELS);
        }
        let input = input.to_string();
        let reply = self.exchange(&["name"], input.as_bytes(), stop, request.deadline)?;
        let answer = parse_name(&reply, self.timeout)?;
        // A helper built before pictures reads the keys it knows, ignores
        // the picture and answers from the text: only an answer that says
        // the picture was attached counts as one with it.
        if request.image.is_some() && !attached(&reply) {
            return Err(BridgeError::ImageNotAttached);
        }
        Ok(answer)
    }
}

/// Whether a successful answer of the helper says that the request's
/// picture went with the prompt.
fn attached(answer: &Value) -> bool {
    answer.get("image").and_then(Value::as_bool) == Some(true)
}

impl ProcessBridge {
    /// Whether a request with a picture can be answered with it here: `Some(true)`
    /// when the helper says that it attaches pictures and that the model takes
    /// them, `Some(false)` when it says the model does not, `None` when the
    /// model is not available or the helper does not say (one built before
    /// pictures). It asks the helper `check` only, which sends no page text.
    /// For a run that must not count a text answer as one with the picture
    /// (the comparison tool, `examples/name_compare.rs`).
    #[must_use]
    pub fn takes_pictures(&self) -> Option<bool> {
        let answer = self.exchange(&["check"], b"", None, None).ok()?;
        match parse_check(&answer) {
            Availability::Available { .. } => answer.get("image").and_then(Value::as_bool),
            Availability::Unavailable(_) => None,
        }
    }
}

/// What `scand doctor` prints about the model: whether it is available, and
/// if not why and what that means for naming. It asks the helper `check`
/// only, which sends no page text: a capability probe.
pub fn report(bridge: &dyn Bridge, out: &mut dyn Write) {
    let _ = writeln!(
        out,
        "Apple name model on this Mac (--name-model apple, the default)"
    );
    match bridge.check() {
        Availability::Available { context_tokens } => {
            let _ = writeln!(
                out,
                "  status: available (context window {context_tokens} tokens)"
            );
        }
        Availability::Unavailable(why) => {
            let _ = writeln!(out, "  status: unavailable: {why}");
            let _ = writeln!(
                out,
                "  effect: documents get the default name (YYYY-MM-DD Scan) and are \
                 still published; --name-model none stops asking"
            );
        }
    }
}

/// The helper's answer to `check`.
fn parse_check(answer: &Value) -> Availability {
    match answer.get("status").and_then(Value::as_str) {
        Some("available") => match answer.get("context").and_then(Value::as_u64) {
            Some(context_tokens) if context_tokens > 0 => {
                Availability::Available { context_tokens }
            }
            // Availability says yes but there is no window: the service is
            // out of reach of this process.
            _ => Availability::Unavailable(Unavailable::ServiceUnreachable),
        },
        Some("unavailable") => Availability::Unavailable(Unavailable::from_code(
            answer
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        )),
        _ => Availability::Unavailable(Unavailable::Unknown),
    }
}

/// The helper's answer to `name`; `timeout` is the request's deadline (for a
/// timeout the helper itself reports).
fn parse_name(answer: &Value, timeout: Duration) -> Result<Answer, BridgeError> {
    if let Some(kind) = answer.get("error").and_then(Value::as_str) {
        return Err(match kind {
            "unavailable" => BridgeError::Unavailable(Unavailable::from_code(
                answer
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
            )),
            "refused" => BridgeError::Refused,
            "language" => BridgeError::Language,
            "context" => BridgeError::Context,
            "rate_limited" => BridgeError::RateLimited,
            "timeout" => BridgeError::Timeout(timeout),
            "failed" => BridgeError::Failed,
            "image_unsupported" => BridgeError::ImageUnsupported,
            "image_unreadable" => BridgeError::ImageUnreadable,
            _ => BridgeError::Protocol(Fault::NoTitle),
        });
    }
    let number = |key: &str| answer.get(key).and_then(Value::as_u64).unwrap_or(0);
    match answer.get("title") {
        Some(Value::String(title)) => Ok(Answer {
            title: title.clone(),
            context_tokens: number("context"),
            prompt_tokens: number("tokens"),
            cut: answer.get("cut").and_then(Value::as_bool).unwrap_or(false),
            kept: answer
                .get("kept")
                .and_then(Value::as_u64)
                .and_then(|kept| usize::try_from(kept).ok()),
        }),
        _ => Err(BridgeError::Protocol(Fault::NoTitle)),
    }
}

/// Counts of helper lookups and spawns on this thread, for the test that
/// building a namer touches nothing.
#[cfg(test)]
pub(crate) mod tally {
    use std::cell::Cell;
    use std::thread::LocalKey;

    thread_local! {
        pub(crate) static LOOKUPS: Cell<u64> = const { Cell::new(0) };
        pub(crate) static SPAWNS: Cell<u64> = const { Cell::new(0) };
    }

    pub(crate) fn count(which: &'static LocalKey<Cell<u64>>) {
        which.with(|c| c.set(c.get() + 1));
    }

    pub(crate) fn get(which: &'static LocalKey<Cell<u64>>) -> u64 {
        which.with(Cell::get)
    }
}

#[cfg(test)]
mod image_tests;
#[cfg(test)]
mod tests;
