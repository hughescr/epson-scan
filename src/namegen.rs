//! Model-generated document names (`--name-model`).
//!
//! After OCR and correction, and before the job records its publish intent,
//! a job may ask a language model for a short title and publish as
//! `YYYY-MM-DD <Title>.pdf`, the date being the scan date in local time.
//! The default is off: with no `--name-model`, or with `--name-context none`,
//! no request is made and the document is named as before (`--name`, else
//! `Scan YYYY-MM-DD HH.MM.SS`).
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
//! It goes to the model named by `--name-model`, with the reader spec grammar
//! and the same loopback rule as readers (`--allow-remote-readers` allows
//! another host). With `claude:<model>` it leaves the Mac, through the Claude
//! subscription.
//!
//! # The request and the answer
//!
//! One attempt, one deadline (`--name-timeout`, 30 s by default). The fixed
//! instructions are the system part, [`request::SYSTEM`]; the page text is the
//! user part, inside `<page-text>` tags, as data. The answer must be one JSON
//! object `{"title":"..."}` (one code fence around it is tolerated, nothing
//! else) and is untrusted: [`title::clean`] strips control and direction
//! characters, turns `/` and `:` into `-`, collapses white space, strips
//! leading dots and trailing dots and spaces, and rejects an empty title, one
//! over 80 characters, one with a run of 5 digits, and one that
//! [`validate_name`] refuses. No Unicode
//! normalisation is done: the crate has no such facility and takes no new
//! dependency.
//!
//! # Failure and privacy
//!
//! Any failure leaves the default name. The reason is one of the categories of
//! [`Failure`], counted in [`NameModel::failures`] and logged by its label
//! only. The title is document text: it may appear in the file name and in a
//! notification, never in a log line, and the job's output replaces the file
//! name by `<named by model>` wherever it prints a path.

pub mod digits;
pub mod request;
pub mod title;

use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use chrono::{DateTime, FixedOffset};

use crate::reader::{MultiRequest, ReadError, Reader, SpecError, SpecOptions, parse_spec};
use crate::scan::name::validate_name;

#[cfg(test)]
pub(crate) mod testkit;

/// The shortest `--name-timeout`, in seconds.
pub const MIN_TIMEOUT_SECS: u64 = 5;

/// The longest `--name-timeout`, in seconds.
pub const MAX_TIMEOUT_SECS: u64 = 300;

/// The default deadline of the one request.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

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
}

impl Failure {
    /// Every category, in the order of [`label`](Self::label)s in the docs.
    pub const ALL: [Self; 6] = [
        Self::TooLittleText,
        Self::Timeout,
        Self::ModelError,
        Self::InvalidAnswer,
        Self::EmptyTitle,
        Self::RejectedTitle,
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

/// A model that names documents, and how often it did and did not.
pub struct NameModel {
    reader: Box<dyn Reader>,
    named: AtomicU64,
    failed: [AtomicU64; 6],
}

impl fmt::Debug for NameModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NameModel")
            .field("reader", &self.reader.name())
            .finish_non_exhaustive()
    }
}

impl NameModel {
    /// A namer that asks `reader`. The reader's own deadline is the request's.
    #[must_use]
    pub fn new(reader: Box<dyn Reader>) -> Self {
        Self {
            reader,
            named: AtomicU64::new(0),
            failed: Default::default(),
        }
    }

    /// The reader's label, such as `claude:haiku`.
    #[must_use]
    pub fn label(&self) -> &str {
        self.reader.name()
    }

    /// The base name of a document first-paged with `page_text` and scanned
    /// at `started`: `YYYY-MM-DD Title` (local date), ready for
    /// [`pdf_file_name`](crate::scan::name::pdf_file_name). One request, no
    /// retry. The outcome is counted.
    ///
    /// # Errors
    /// The [`Failure`] category; the caller uses the default name.
    pub fn suggest(
        &self,
        page_text: &str,
        started: DateTime<FixedOffset>,
    ) -> Result<String, Failure> {
        let outcome = self.ask(page_text, started);
        match outcome {
            Ok(_) => self.named.fetch_add(1, Ordering::Relaxed),
            Err(failure) => self.failed[failure.slot()].fetch_add(1, Ordering::Relaxed),
        };
        outcome
    }

    fn ask(&self, page_text: &str, started: DateTime<FixedOffset>) -> Result<String, Failure> {
        let text = request::prepare(page_text).ok_or(Failure::TooLittleText)?;
        let user = request::user_message(&text);
        let reply = self
            .reader
            .ask(&MultiRequest {
                system: request::SYSTEM,
                images: &[],
                text: &user,
            })
            .map_err(|e| Failure::from(&e))?;
        let title = title::parse(&reply)?;
        let base = format!("{} {title}", started.format("%Y-%m-%d"));
        validate_name(&base).map_err(|_| Failure::RejectedTitle)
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

/// The namer the options describe: `None` when no `--name-model` is given or
/// `--name-context` is `none`.
///
/// The spec is checked either way, so a bad one is found at start-up: it must
/// parse as a reader spec, and a host other than this machine needs
/// `allow_remote` (`--allow-remote-readers`).
///
/// # Errors
/// [`SpecError`] for a spec that does not parse or names a remote host.
pub fn build(
    spec: Option<&str>,
    context: NameContext,
    timeout: Duration,
    allow_remote: bool,
) -> Result<Option<NameModel>, SpecError> {
    let Some(spec) = spec else {
        return Ok(None);
    };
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
