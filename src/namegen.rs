//! Model-generated document names (`--name-model`).
//!
//! After OCR and correction, and before the job records its publish intent,
//! a job may ask a language model for a short title and publish as
//! `YYYY-MM-DD Scan of <Title>.pdf`, the date being the scan date in local
//! time ([`crate::scan::name`]). The default model is Apple's on-device model
//! (`apple`, see [`apple`]): its helper passes the text to the Foundation
//! Models service on this Mac and contains no network code. With
//! `--name-model none`, or with `--name-context none`, no request is made and
//! the document is named `--name`, else `YYYY-MM-DD Scan`; so it is when the
//! model is unavailable or fails.
//!
//! # What is sent, and to whom
//!
//! The corrected text of the **first kept page only**, in reading order, and
//! nothing else: no image, no later page. Before it goes
//! ([`request::prepare`]):
//!
//! * every run of 5 or more digits is masked (each digit becomes `#`), where a
//!   run may be broken by spaces, tabs, hyphens and dots between its digits,
//!   so an account number written `1234 5678 9012` or `1234-5678` is masked
//!   too; shorter runs (a year, a small amount, a form number) are kept;
//! * `<` and `>` are written as `&lt;` and `&gt;`, so the text cannot close
//!   the section it is sent in;
//! * the text is cut to 2,000 characters at a word boundary;
//! * a page with fewer than 5 words sends nothing.
//!
//! It goes to the model named by `--name-model` (default `apple`, the model
//! on this Mac; `none` sends nothing), with the reader spec grammar and the
//! same loopback rule as readers (`--allow-remote-readers` allows another
//! host). With `claude:<model>` it leaves the Mac, through the Claude
//! subscription.
//!
//! # The request and the answer
//!
//! One attempt, one deadline (`--name-timeout`; by default [`APPLE_TIMEOUT`]
//! for `apple`, [`DEFAULT_TIMEOUT`] for a reader). The fixed instructions are
//! the system part, [`request::SYSTEM`]; the page text is the user part,
//! inside `<page-text>` tags, as data. A reader's answer must be one JSON
//! object `{"title":"..."}` (one code fence around it is tolerated, nothing
//! else); the Apple model answers in plain text, which is the title. The
//! answer is untrusted: [`title::clean`] strips control and direction
//! characters, turns `/` and `:` into `-`, collapses white space, removes one
//! pair of surrounding double quotes, strips leading dots and trailing dots
//! and spaces and a trailing file extension such as `.pdf`, and rejects an
//! empty title, one over 80 characters, one with a run of 5 digits, one with
//! `<` or `>`, one with any digit that is not a form or notice identifier the
//! page labels ([`labels`]), and one that
//! [`validate_name`](crate::scan::name::validate_name) refuses. No
//! Unicode normalisation is done: the crate has no such facility and takes no
//! new dependency.
//!
//! # Failure and privacy
//!
//! Any failure leaves the default name. The reason is one of the categories of
//! [`Failure`], counted in [`NameModel::failures`] and logged by its label
//! only (for a failure of the Apple model as a service a fixed description of
//! the system's state is added: [`NameModel::explain`]). After such a failure
//! the Apple model rests for [`COOL_OFF`]. The title is document text: it may
//! appear in the file name and in a notification, never in a log line, and
//! the job's output replaces the file name by `<named by model>` wherever it
//! prints a path.

pub mod apple;
pub mod digits;
pub mod labels;
pub mod request;
pub mod title;

use std::fmt;
use std::str::FromStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::reader::{MultiRequest, ReadError, Reader, SpecError, SpecOptions, parse_spec};
use apple::{Bridge, BridgeError};

/// The name model when none is given: Apple's on-device model.
pub const DEFAULT_MODEL: &str = apple::SPEC;

/// The `--name-model` spec that turns naming off.
pub const NO_MODEL: &str = "none";

#[cfg(test)]
pub(crate) mod testkit;

/// The shortest `--name-timeout`, in seconds.
pub const MIN_TIMEOUT_SECS: u64 = 5;

/// The longest `--name-timeout`, in seconds.
pub const MAX_TIMEOUT_SECS: u64 = 300;

/// The default deadline of the one request to a reader model.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

/// The default deadline of the one request to Apple's model (the default
/// model): a healthy request took 0.7 to 2.4 s on 45 made-up first pages, so
/// this is six times the slowest, and half the reader deadline; a hung model
/// service holds a job up for at most this long, and then not again for
/// [`COOL_OFF`].
pub const APPLE_TIMEOUT: Duration = Duration::from_secs(15);

/// After the Apple model failed as a service (unavailable, timed out, rate
/// limited, its helper broken or missing), it is not asked again for this
/// long: the following documents get the default name at once.
pub const COOL_OFF: Duration = Duration::from_mins(10);

/// The deadline when no `--name-timeout` is given, for the model `spec`
/// names (`None`: the default model).
#[must_use]
pub fn default_timeout(spec: Option<&str>) -> Duration {
    if spec.unwrap_or(DEFAULT_MODEL) == apple::SPEC {
        APPLE_TIMEOUT
    } else {
        DEFAULT_TIMEOUT
    }
}

/// What the model is given (`--name-context`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NameContext {
    /// The first page's text, as described in the module documentation. The
    /// default.
    #[default]
    FirstPage,
    /// Nothing: no model is called.
    None,
}

impl fmt::Display for NameContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::FirstPage => "first-page",
            Self::None => "none",
        })
    }
}

impl FromStr for NameContext {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "first-page" => Ok(Self::FirstPage),
            "none" => Ok(Self::None),
            other => Err(format!(
                "{other:?} is not a name context (use first-page or none)"
            )),
        }
    }
}

/// `text` as a `--name-timeout`: whole seconds from [`MIN_TIMEOUT_SECS`] to
/// [`MAX_TIMEOUT_SECS`].
///
/// # Errors
/// A message that names the limits.
pub fn parse_timeout(text: &str) -> Result<Duration, String> {
    text.parse::<u64>()
        .ok()
        .filter(|secs| (MIN_TIMEOUT_SECS..=MAX_TIMEOUT_SECS).contains(secs))
        .map(Duration::from_secs)
        .ok_or_else(|| {
            format!(
                "the name timeout needs whole seconds from {MIN_TIMEOUT_SECS} to \
                 {MAX_TIMEOUT_SECS}, got {text:?}"
            )
        })
}

/// Why a document got the default name instead of a model's title. A
/// category only: it never holds text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Failure {
    /// The first page has fewer than 5 words; no request was made.
    TooLittleText,
    /// The call did not finish in time.
    Timeout,
    /// Any other failure of the call.
    ModelError,
    /// The answer is not the one JSON object asked for.
    InvalidAnswer,
    /// The title is empty (also after cleaning).
    EmptyTitle,
    /// The title was refused: too long, a run of digits, or not a valid name.
    RejectedTitle,
    /// The model cannot be used now (the Apple model: not built in, Apple
    /// Intelligence off, model not downloaded, unsupported Mac).
    Unavailable,
    /// The model declined to answer (a guardrail, an unsupported language).
    Refused,
    /// The model was not asked: it failed as a service less than
    /// [`COOL_OFF`] ago.
    Resting,
    /// The daemon is stopping: the request was abandoned, and the job is
    /// left for start-up recovery without a recorded name.
    Stopped,
}

impl Failure {
    /// Every category, in the order of [`label`](Self::label)s in the docs.
    pub const ALL: [Self; 10] = [
        Self::TooLittleText,
        Self::Timeout,
        Self::ModelError,
        Self::InvalidAnswer,
        Self::EmptyTitle,
        Self::RejectedTitle,
        Self::Unavailable,
        Self::Refused,
        Self::Resting,
        Self::Stopped,
    ];

    /// The words a log line uses.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::TooLittleText => "too little text",
            Self::Timeout => "timeout",
            Self::ModelError => "model error",
            Self::InvalidAnswer => "invalid answer",
            Self::EmptyTitle => "empty title",
            Self::RejectedTitle => "rejected title",
            Self::Unavailable => "model unavailable",
            Self::Refused => "model refused",
            Self::Resting => "model not asked after a recent failure",
            Self::Stopped => "stopped",
        }
    }

    fn slot(self) -> usize {
        Self::ALL.iter().position(|&f| f == self).unwrap_or(0)
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl From<&ReadError> for Failure {
    fn from(error: &ReadError) -> Self {
        match error {
            ReadError::Timeout(_) => Self::Timeout,
            _ => Self::ModelError,
        }
    }
}

impl From<&BridgeError> for Failure {
    fn from(error: &BridgeError) -> Self {
        match error {
            BridgeError::Unavailable(_) => Self::Unavailable,
            BridgeError::Refused | BridgeError::Language => Self::Refused,
            BridgeError::Timeout(_) => Self::Timeout,
            BridgeError::Stopped => Self::Stopped,
            BridgeError::Context
            | BridgeError::RateLimited
            | BridgeError::Protocol(_)
            | BridgeError::Failed => Self::ModelError,
        }
    }
}

/// What a namer asks.
enum Backend {
    /// A language model behind a reader: one chat request, a JSON answer.
    Reader(Box<dyn Reader>),
    /// Apple's on-device model, through its bridge.
    Apple(Box<dyn Bridge>),
}

/// A model that names documents, and how often it did and did not.
pub struct NameModel {
    backend: Backend,
    named: AtomicU64,
    failed: [AtomicU64; Failure::ALL.len()],
    /// What the last failure of the Apple model was, in words fit for a log
    /// line (no document text), if it is worth more than its category.
    said: Mutex<Option<String>>,
    /// The Apple model is not asked before this time (see [`COOL_OFF`]).
    resting_until: Mutex<Option<Instant>>,
    /// The rest after a service failure: [`COOL_OFF`], shorter in tests.
    cool_off: Duration,
}

fn locked<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl fmt::Debug for NameModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NameModel")
            .field("model", &self.label())
            .finish_non_exhaustive()
    }
}

impl NameModel {
    /// A namer that asks `reader`. The reader's own deadline is the request's.
    #[must_use]
    pub fn new(reader: Box<dyn Reader>) -> Self {
        Self::with(Backend::Reader(reader))
    }

    /// A namer that asks Apple's on-device model through `bridge`. The
    /// bridge's own deadline is the request's.
    #[must_use]
    pub fn apple(bridge: Box<dyn Bridge>) -> Self {
        Self::with(Backend::Apple(bridge))
    }

    fn with(backend: Backend) -> Self {
        Self {
            backend,
            named: AtomicU64::new(0),
            failed: Default::default(),
            said: Mutex::new(None),
            resting_until: Mutex::new(None),
            cool_off: COOL_OFF,
        }
    }

    /// The same namer with a rest of `cool_off` after a service failure.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_cool_off(mut self, cool_off: Duration) -> Self {
        self.cool_off = cool_off;
        self
    }

    /// The model's label, such as `claude:haiku` or `apple`.
    #[must_use]
    pub fn label(&self) -> &str {
        match &self.backend {
            Backend::Reader(reader) => reader.name(),
            Backend::Apple(_) => apple::SPEC,
        }
    }

    /// The words for a log line about `failure`, the last failure of this
    /// namer: its label, and for a failure of the Apple model as a service
    /// also why (a fixed description of the system's state, never document
    /// text and never the helper's words) and that the model now rests for
    /// [`COOL_OFF`].
    #[must_use]
    pub fn explain(&self, failure: Failure) -> String {
        match locked(&self.said).as_ref() {
            Some(said) if failure != Failure::Resting => format!("{failure}: {said}"),
            _ => failure.label().to_owned(),
        }
    }

    /// The description of a document whose first page reads `page_text`: the
    /// cleaned title, which [`base_name`](crate::scan::name::base_name) puts
    /// after the date and `Scan of`. One request, no retry. The outcome is
    /// counted.
    ///
    /// # Errors
    /// The [`Failure`] category; the caller names the document without a
    /// description.
    pub fn suggest(&self, page_text: &str) -> Result<String, Failure> {
        self.suggest_until(page_text, None)
    }

    /// [`suggest`](Self::suggest), abandoned as [`Failure::Stopped`] as soon
    /// as `stop` is raised (the Apple model; a reader's own deadline holds).
    ///
    /// # Errors
    /// As [`suggest`](Self::suggest).
    pub fn suggest_until(
        &self,
        page_text: &str,
        stop: Option<&AtomicBool>,
    ) -> Result<String, Failure> {
        *locked(&self.said) = None;
        let outcome = self.ask(page_text, stop);
        match outcome {
            Ok(_) => self.named.fetch_add(1, Ordering::Relaxed),
            Err(failure) => self.failed[failure.slot()].fetch_add(1, Ordering::Relaxed),
        };
        outcome
    }

    fn ask(&self, page_text: &str, stop: Option<&AtomicBool>) -> Result<String, Failure> {
        let text = request::prepare(page_text).ok_or(Failure::TooLittleText)?;
        match &self.backend {
            Backend::Reader(reader) => {
                let user = request::user_message(&text);
                let reply = reader
                    .ask(&MultiRequest {
                        system: request::SYSTEM,
                        images: &[],
                        text: &user,
                    })
                    .map_err(|e| Failure::from(&e))?;
                title::parse(&reply, &text)
            }
            Backend::Apple(bridge) => {
                if locked(&self.resting_until).is_some_and(|until| Instant::now() < until) {
                    return Err(Failure::Resting);
                }
                let answer = bridge
                    .name(
                        &apple::Request {
                            instructions: request::SYSTEM_TASK,
                            head: request::USER_HEAD,
                            text: &text,
                            tail: request::USER_TAIL,
                        },
                        stop,
                    )
                    .map_err(|e| {
                        if e.is_outage() {
                            *locked(&self.resting_until) = Some(Instant::now() + self.cool_off);
                            *locked(&self.said) = Some(format!(
                                "{e}; the model is not asked again for {} minutes",
                                self.cool_off.as_secs().div_ceil(60)
                            ));
                        }
                        Failure::from(&e)
                    })?;
                title::clean(&answer.title, &text)
            }
        }
    }

    /// How many documents this namer has named.
    #[must_use]
    pub fn named(&self) -> u64 {
        self.named.load(Ordering::Relaxed)
    }

    /// How many times a document got the default name for this reason.
    #[must_use]
    pub fn failures(&self, why: Failure) -> u64 {
        self.failed[why.slot()].load(Ordering::Relaxed)
    }
}

/// The namer the options describe: the model of `spec` (`apple` when no
/// `--name-model` is given), or `None` when the spec is `none` or
/// `--name-context` is `none`.
///
/// The spec is checked either way, so a bad one is found at start-up: it must
/// be `apple`, `none` or a reader spec, and a host other than this machine
/// needs `allow_remote` (`--allow-remote-readers`). Building the Apple namer
/// starts nothing: the helper is first used with the first document.
///
/// # Errors
/// [`SpecError`] for a spec that does not parse or names a remote host.
pub fn build(
    spec: Option<&str>,
    context: NameContext,
    timeout: Duration,
    allow_remote: bool,
) -> Result<Option<NameModel>, SpecError> {
    let spec = spec.unwrap_or(DEFAULT_MODEL);
    if spec == NO_MODEL {
        return Ok(None);
    }
    if spec == apple::SPEC {
        return Ok((context == NameContext::FirstPage).then(|| {
            #[cfg(test)]
            if let Some(bridge) = testkit::installed_bridge() {
                return NameModel::apple(bridge);
            }
            NameModel::apple(Box::new(apple::ProcessBridge::beside_exe(timeout)))
        }));
    }
    // An engine reads images and has no chat; it cannot write a title. This
    // is refused from the spec's text alone, before anything on disk is
    // looked at.
    let plain = spec
        .strip_prefix("page=")
        .or_else(|| spec.strip_prefix("block="))
        .unwrap_or(spec);
    if plain.starts_with("engine:") {
        return Err(SpecError::EngineNamer(spec.to_owned()));
    }
    let parsed = parse_spec(
        spec,
        &SpecOptions {
            timeout,
            allow_remote,
        },
    )?;
    Ok((context == NameContext::FirstPage).then(|| NameModel::new(parsed.build())))
}

#[cfg(test)]
mod tests;
