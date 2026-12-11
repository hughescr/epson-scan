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
//! The corrected text of the **first kept page**, in reading order, and
//! nothing else: no image. Apple's model gets the second kept page with text
//! as well in two cases only: when the first has fewer than
//! [`request::SPARSE_WORDS`] (10) words (a near-empty cover), and in a second
//! attempt after the first page alone gave no usable title ([`retries`]).
//! Before it goes ([`request::prepare`], [`request::prepare_document`]):
//!
//! * every run of 5 or more digits is masked (each digit becomes `#`), where a
//!   run may be broken by spaces, tabs, hyphens and dots between its digits,
//!   so an account number written `1234 5678 9012` or `1234-5678` is masked
//!   too; shorter runs (a year, a small amount, a form number) are kept;
//! * `<` and `>` are written as `&lt;` and `&gt;`, so the text cannot close
//!   the section it is sent in;
//! * for a reader model the text is cut to 2,000 characters at a word
//!   boundary; Apple's model gets the whole page, and its helper cuts it
//!   from its end only if the prompt would pass [`request::TOKEN_BUDGET`]
//!   (4,096) tokens by the model's own count;
//! * a text with fewer than 5 words sends nothing.
//!
//! It goes to the model named by `--name-model` (default `apple`, the model
//! on this Mac; `none` sends nothing), with the reader spec grammar and the
//! same loopback rule as readers (`--allow-remote-readers` allows another
//! host). With `claude:<model>` it leaves the Mac, through the Claude
//! subscription.
//!
//! # The request and the answer
//!
//! One attempt for a reader, at most two for Apple's model (see above) and
//! one shortening request (below), each with one deadline (`--name-timeout`;
//! by default [`APPLE_TIMEOUT`] for `apple`, [`DEFAULT_TIMEOUT`] for a
//! reader). The fixed instructions are
//! the system part, [`request::SYSTEM`]; the page text is the user part,
//! inside `<page-text>` tags, as data. A reader's answer must be one JSON
//! object `{"title":"..."}` (one code fence around it is tolerated, nothing
//! else); the Apple model answers in plain text, which is the title. The
//! answer is untrusted: [`title::clean`] strips control and direction
//! characters, turns `/` and `:` into `-`, collapses white space, removes one
//! pair of surrounding double quotes, strips leading dots and trailing dots
//! and spaces and a trailing file extension such as `.pdf`, and one pair of
//! angle brackets around a capitalised name; it shortens a title over 80
//! characters (the issuer's subdivision after a comma first, then at a word
//! boundary, [`title::shorten`]); and it rejects an empty title, one with a
//! run of 5 digits, one with `<` or `>` (or `&lt;` or `&gt;`), one with any
//! digit that is not a form or notice identifier the page labels
//! ([`labels`]), and one that
//! [`validate_name`](crate::scan::name::validate_name) refuses, each by its
//! [`Rule`]. No Unicode normalisation is done: the crate has no such facility
//! and takes no new dependency.
//!
//! Apple's model is asked once more when its title is over 80 characters and
//! passes every other rule (applied to the mechanical cut, as above): the
//! shortening request ([`request::SHORTEN_TASK`]) sends that cleaned title
//! alone, no page text, and asks for at most [`request::SHORTEN_TO`]
//! characters. Its answer is the title if it is within 80 characters as it
//! is ([`title::clean_within`]), passes the same rules, has no word the
//! long title lacks ([`title::only_words_of`]) and keeps the issuer the long
//! title names after ` from ` ([`title::keeps_issuer`]); otherwise, and when
//! the request fails, the title is the mechanical cut of the long title, so
//! length alone never gives the default name. A stop ends naming as during
//! any request. The log line says how it ended ([`Shortening`]).
//!
//! # Failure and privacy
//!
//! Any failure leaves the default name. The reason is one of the categories of
//! [`Failure`] (for a rejected title with its [`Rule`]), counted in
//! [`NameModel::failures`] and logged as one line by
//! [`NameModel::explain`]: the category, for a failure of the Apple model as a
//! service a fixed description of the system's state, and how much text the
//! model was given ([`Sent`]: pages, characters, the model's token count, and
//! the first attempt's reason after a second). After a service failure the
//! Apple model rests for [`COOL_OFF`]. The title is document text: it may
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
pub use title::Rule;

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
    /// The title was refused, by this rule.
    RejectedTitle(Rule),
    /// The model cannot be used now (the Apple model: not built in, Apple
    /// Intelligence off, model not downloaded, unsupported Mac).
    Unavailable,
    /// The model declined to answer (a guardrail, an unsupported language).
    Refused,
    /// The text did not fit the model's context window.
    TooLong,
    /// The model was not asked: it failed as a service less than
    /// [`COOL_OFF`] ago.
    Resting,
    /// The daemon is stopping: the request was abandoned, and the job is
    /// left for start-up recovery without a recorded name.
    Stopped,
}

impl Failure {
    /// Every category, in the order of [`label`](Self::label)s in the docs (a
    /// rejected title stands for every [`Rule`]: they are counted together).
    pub const ALL: [Self; 11] = [
        Self::TooLittleText,
        Self::Timeout,
        Self::ModelError,
        Self::InvalidAnswer,
        Self::EmptyTitle,
        Self::RejectedTitle(Rule::TooLong),
        Self::Unavailable,
        Self::Refused,
        Self::TooLong,
        Self::Resting,
        Self::Stopped,
    ];

    /// The category's words, without the rule of a rejected title.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::TooLittleText => "too little text",
            Self::Timeout => "timeout",
            Self::ModelError => "model error",
            Self::InvalidAnswer => "invalid answer",
            Self::EmptyTitle => "empty title",
            Self::RejectedTitle(_) => "rejected title",
            Self::Unavailable => "model unavailable",
            Self::Refused => "model refused",
            Self::TooLong => "text too long for the model",
            Self::Resting => "model not asked after a recent failure",
            Self::Stopped => "stopped",
        }
    }

    /// The counter of this category (every rule of a rejected title shares
    /// one).
    fn slot(self) -> usize {
        match self {
            Self::TooLittleText => 0,
            Self::Timeout => 1,
            Self::ModelError => 2,
            Self::InvalidAnswer => 3,
            Self::EmptyTitle => 4,
            Self::RejectedTitle(_) => 5,
            Self::Unavailable => 6,
            Self::Refused => 7,
            Self::TooLong => 8,
            Self::Resting => 9,
            Self::Stopped => 10,
        }
    }

    /// Whether the model was given the text (so the log line says how much).
    fn reached_model(self) -> bool {
        !matches!(
            self,
            Self::TooLittleText | Self::Unavailable | Self::Resting | Self::Stopped
        )
    }
}

/// The words a log line uses: the category, and for a rejected title the
/// rule (`rejected title: too long`).
impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RejectedTitle(rule) => write!(f, "{}: {}", self.label(), rule.label()),
            _ => f.write_str(self.label()),
        }
    }
}

/// How much text the last request gave the model: counts only, never text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Sent {
    /// The number of the later page sent after the first, if one was.
    pub next: Option<usize>,
    /// Pages of the document.
    pub of: usize,
    /// Characters of page text given to the model (before any cut).
    pub chars: usize,
    /// The prompt's size in the model's tokens, instructions included, when
    /// the model measured it.
    pub tokens: Option<u64>,
    /// The helper cut the text from its end to fit
    /// [`request::TOKEN_BUDGET`].
    pub cut: bool,
    /// This was the second attempt, made because the first, with the first
    /// page alone, failed for this reason.
    pub after: Option<Failure>,
    /// The title was over the limit, and the model was asked to shorten it.
    pub shortening: Option<Shortening>,
}

/// How a shortening request ended (Apple's model, for a title over
/// [`title::MAX_CHARS`]): a category only, never text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shortened {
    /// The model's shorter title passed every rule and is the title.
    Accepted,
    /// The model's answer was still over the limit, at this many characters
    /// once cleaned; the long title was cut mechanically ([`title::shorten`]).
    StillTooLong(usize),
    /// The model's answer was refused (an empty title, or a [`Rule`]); the
    /// long title was cut mechanically.
    Rejected(Failure),
    /// The request failed (the category, and after an outage the minutes
    /// the model now rests, [`COOL_OFF`]); the long title was cut
    /// mechanically.
    Failed(Failure, Option<u64>),
}

/// A shortening request: how it ended, and the title's length in characters
/// before (the model's long title) and after (the title used).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shortening {
    /// How the request ended.
    pub outcome: Shortened,
    /// The long title's characters.
    pub before: usize,
    /// The final title's characters.
    pub after: usize,
}

impl fmt::Display for Shortening {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("shortening call: ")?;
        match self.outcome {
            Shortened::Accepted => f.write_str("accepted")?,
            Shortened::StillTooLong(chars) => {
                write!(f, "still too long ({chars} characters), cut mechanically")?;
            }
            Shortened::Rejected(Failure::RejectedTitle(rule)) => {
                write!(f, "rejected: {}, cut mechanically", rule.label())?;
            }
            Shortened::Rejected(failure) => write!(f, "rejected: {failure}, cut mechanically")?,
            Shortened::Failed(failure, rest) => {
                write!(f, "failed: {failure}")?;
                if let Some(minutes) = rest {
                    write!(f, " (the model is not asked again for {minutes} minutes)")?;
                }
                f.write_str(", cut mechanically")?;
            }
        }
        write!(f, ", {} to {} characters", self.before, self.after)
    }
}

impl fmt::Display for Sent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.next {
            Some(next) => write!(f, "sent pages 1 and {next} of {}", self.of)?,
            None => write!(f, "sent page 1 of {}", self.of)?,
        }
        write!(f, ", {} characters", self.chars)?;
        if let Some(tokens) = self.tokens {
            write!(f, ", {tokens} tokens")?;
        }
        if self.cut {
            f.write_str(", cut to fit")?;
        }
        if let Some(first) = self.after {
            write!(f, "; second attempt, page 1 alone failed: {first}")?;
        }
        if let Some(shortening) = self.shortening {
            write!(f, "; {shortening}")?;
        }
        Ok(())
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
            BridgeError::Context => Self::TooLong,
            BridgeError::RateLimited | BridgeError::Protocol(_) | BridgeError::Failed => {
                Self::ModelError
            }
        }
    }
}

/// Whether Apple's model is asked again, with the first page and its next
/// page, after the first page alone ended in `failure`: when the answer was
/// not usable (a rejected or empty title, a failure the helper reported that
/// is not an outage). Not after a refusal (more of the same document would
/// be refused too), an outage (the model rests), text too long for the model
/// (more text cannot fit) or a stop.
#[must_use]
pub fn retries(failure: Failure) -> bool {
    matches!(
        failure,
        Failure::RejectedTitle(_)
            | Failure::EmptyTitle
            | Failure::InvalidAnswer
            | Failure::ModelError
    )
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
    /// How much text the last request gave the model (counts only).
    sent: Mutex<Option<Sent>>,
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
            sent: Mutex::new(None),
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
        let words = match locked(&self.said).as_ref() {
            Some(said) if failure != Failure::Resting => format!("{failure}: {said}"),
            _ => failure.to_string(),
        };
        match *locked(&self.sent) {
            Some(sent) if failure.reached_model() => format!("{words}; {sent}"),
            _ => words,
        }
    }

    /// How much text the last request gave the model (counts only), if it
    /// made one.
    #[must_use]
    pub fn sent(&self) -> Option<Sent> {
        *locked(&self.sent)
    }

    /// The description of a one-page document that reads `page_text`: see
    /// [`suggest_until`](Self::suggest_until).
    ///
    /// # Errors
    /// As [`suggest_until`](Self::suggest_until).
    pub fn suggest(&self, page_text: &str) -> Result<String, Failure> {
        self.suggest_until(&[page_text.to_owned()], None)
    }

    /// The description of a document whose pages read `pages` (in order;
    /// the first is the first kept page): the cleaned title, which
    /// [`base_name`](crate::scan::name::base_name) puts after the date and
    /// `Scan of`. The outcome is counted, and [`sent`](Self::sent) says how
    /// much text the model was given.
    ///
    /// A reader model is given the first page alone, cut to 2,000
    /// characters ([`request::prepare`]), once. Apple's model is given the
    /// first page whole, which its helper fits to [`request::TOKEN_BUDGET`]
    /// tokens ([`request::prepare_document`]). It is given the first page
    /// together with the next page that has text instead when the first has
    /// fewer than [`request::SPARSE_WORDS`] words, and in a second attempt
    /// when the first page alone gave no usable title: [`retries`] says after
    /// which failures. The request is abandoned as [`Failure::Stopped`] as
    /// soon as `stop` is raised (the Apple model; a reader's own deadline
    /// holds).
    ///
    /// # Errors
    /// The [`Failure`] category; the caller names the document without a
    /// description.
    pub fn suggest_until(
        &self,
        pages: &[String],
        stop: Option<&AtomicBool>,
    ) -> Result<String, Failure> {
        *locked(&self.said) = None;
        *locked(&self.sent) = None;
        let outcome = self.ask(pages, stop);
        match outcome {
            Ok(_) => self.named.fetch_add(1, Ordering::Relaxed),
            Err(failure) => self.failed[failure.slot()].fetch_add(1, Ordering::Relaxed),
        };
        outcome
    }

    fn ask(&self, pages: &[String], stop: Option<&AtomicBool>) -> Result<String, Failure> {
        match &self.backend {
            Backend::Reader(reader) => {
                let first = pages.first().map_or("", String::as_str);
                let text = request::prepare(first).ok_or(Failure::TooLittleText)?;
                *locked(&self.sent) = Some(Sent {
                    of: pages.len(),
                    chars: text.chars().count(),
                    ..Sent::default()
                });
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
                let document = request::prepare_document(pages).ok_or(Failure::TooLittleText)?;
                if self.resting() {
                    return Err(Failure::Resting);
                }
                let bridge = bridge.as_ref();
                let has_next = document.next.is_some();
                if document.sparse() && has_next {
                    return self.ask_apple(bridge, &document, true, None, stop);
                }
                match self.ask_apple(bridge, &document, false, None, stop) {
                    Err(failure) if has_next && retries(failure) && !self.resting() => {
                        self.ask_apple(bridge, &document, true, Some(failure), stop)
                    }
                    first => first,
                }
            }
        }
    }

    /// Whether the Apple model rests after a service failure ([`COOL_OFF`]).
    fn resting(&self) -> bool {
        locked(&self.resting_until).is_some_and(|until| Instant::now() < until)
    }

    /// One request to Apple's model: the first page of `document`, alone or,
    /// with `with_next`, followed by its next page (`after`: the first
    /// attempt's failure, for a second attempt). What was sent is recorded
    /// for the log line, the title is cleaned against the first page, and an
    /// outage makes the model rest.
    fn ask_apple(
        &self,
        bridge: &dyn Bridge,
        document: &request::Document,
        with_next: bool,
        after: Option<Failure>,
        stop: Option<&AtomicBool>,
    ) -> Result<String, Failure> {
        let both = document.with_next().filter(|_| with_next);
        let next = document
            .next
            .as_ref()
            .map(|(number, _)| *number)
            .filter(|_| both.is_some());
        let text = both.as_deref().unwrap_or(&document.first);
        *locked(&self.sent) = Some(Sent {
            next,
            of: document.of,
            chars: text.chars().count(),
            tokens: None,
            cut: false,
            after,
            shortening: None,
        });
        let answer = bridge
            .name(
                &apple::Request {
                    instructions: request::SYSTEM_TASK,
                    head: if next.is_some() {
                        request::USER_HEAD_PAGES
                    } else {
                        request::USER_HEAD
                    },
                    text,
                    tail: request::USER_TAIL,
                    budget: request::TOKEN_BUDGET,
                },
                stop,
            )
            .map_err(|e| {
                self.rest_after(&e);
                Failure::from(&e)
            })?;
        if let Some(sent) = locked(&self.sent).as_mut() {
            sent.tokens = Some(answer.prompt_tokens);
            sent.cut = answer.cut;
        }
        let cleaned = title::clean_long(&answer.title, &document.first)?;
        match cleaned.long {
            None => Ok(cleaned.title),
            Some(long) => self.shorten_apple(bridge, &long, cleaned.title, &document.first, stop),
        }
    }

    /// After `error`, if it is an outage: the Apple model rests for
    /// [`COOL_OFF`], and the log line will say why. Returns the minutes of
    /// the rest, if it began.
    fn rest_after(&self, error: &BridgeError) -> Option<u64> {
        if !error.is_outage() {
            return None;
        }
        let minutes = self.cool_off.as_secs().div_ceil(60);
        *locked(&self.resting_until) = Some(Instant::now() + self.cool_off);
        *locked(&self.said) = Some(format!(
            "{error}; the model is not asked again for {minutes} minutes"
        ));
        Some(minutes)
    }

    /// The title for a model title `long` (cleaned, over
    /// [`title::MAX_CHARS`]) that passed every other rule: Apple's model is
    /// asked once to shorten it ([`request::SHORTEN_TASK`]), with `long`
    /// alone and no page text. Its answer is the title if it passes
    /// [`title::clean_within`] against `page`, [`title::only_words_of`] and
    /// [`title::keeps_issuer`] against `long`; otherwise, and when the
    /// request fails, `cut`, the mechanical shortening of `long`. The
    /// request has the bridge's own deadline; an outage makes the model rest
    /// as after any request. How it ended is recorded for the log line
    /// ([`Sent::shortening`]).
    ///
    /// # Errors
    /// [`Failure::Stopped`] when the stop flag ended the request; no other.
    fn shorten_apple(
        &self,
        bridge: &dyn Bridge,
        long: &str,
        cut: String,
        page: &str,
        stop: Option<&AtomicBool>,
    ) -> Result<String, Failure> {
        let text = request::prepare_title(long);
        let before = long.chars().count();
        let outcome = match bridge.name(
            &apple::Request {
                instructions: request::SHORTEN_TASK,
                head: &request::shorten_head(before),
                text: &text,
                tail: request::SHORTEN_TAIL,
                budget: request::TOKEN_BUDGET,
            },
            stop,
        ) {
            Err(BridgeError::Stopped) => return Err(Failure::Stopped),
            Err(e) => Err(Shortened::Failed(Failure::from(&e), self.rest_after(&e))),
            Ok(answer) => match title::clean_within(&answer.title, page) {
                Ok(short) if !title::only_words_of(&short, long) => {
                    Err(Shortened::Rejected(Failure::RejectedTitle(Rule::Added)))
                }
                Ok(short) if !title::keeps_issuer(&short, long) => {
                    Err(Shortened::Rejected(Failure::RejectedTitle(Rule::Issuer)))
                }
                Ok(short) => Ok(short),
                Err(Failure::RejectedTitle(Rule::TooLong)) => Err(Shortened::StillTooLong(
                    title::cleaned_chars(&answer.title).unwrap_or_default(),
                )),
                Err(refused) => Err(Shortened::Rejected(refused)),
            },
        };
        let (title, outcome) = match outcome {
            Ok(short) => (short, Shortened::Accepted),
            Err(how) => (cut, how),
        };
        if let Some(sent) = locked(&self.sent).as_mut() {
            sent.shortening = Some(Shortening {
                outcome,
                before,
                after: title.chars().count(),
            });
        }
        Ok(title)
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
