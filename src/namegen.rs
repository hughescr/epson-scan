//! Model-generated document names (`--name-model`).
//!
//! After OCR and correction, and before the job records its publish intent,
//! a job may ask a language model what the document is (its title) and who
//! it comes from (its source), and publish as
//! `YYYY-MM-DD <Source> - <Title>.pdf`, or `YYYY-MM-DD <Title>.pdf` without
//! a source, the date being the scan date in local time ([`crate::scan::name`], which also
//! fits the name to its length). The default model is Apple's model on this Mac
//! (`apple`, see [`apple`]): its helper passes the text to the Foundation
//! Models service on this Mac and contains no network code. With
//! `--name-model none`, or with `--name-context none`, no request is made and
//! the document is named `--name`, else `YYYY-MM-DD Scan`; so it is when the
//! model is unavailable or fails.
//!
//! # What is sent, and to whom
//!
//! The corrected text of the **first kept page**, in reading order. By
//! default (`--name-input image+text`: [`NameInput`],
//! [`InputMode::ImageText`]) Apple's model also gets the picture of the
//! first kept page as it reads upright, in the naming request (the
//! shortening request too only if [`NameInput`] says so, which the setting
//! never does: [`NameInput::from_setting`]); with `--name-input text` it gets
//! the text alone. The requests with the picture have instructions of
//! their own ([`request::SYSTEM_TASK_IMAGE`],
//! [`request::SHORTEN_TASK_IMAGE`]). The job writes the picture to its
//! spool for the helper to read and deletes it after naming
//! ([`crate::spool::NAME_IMAGE`]). A request whose picture the model
//! will not take (a macOS older than 27, no vision capability, a refusal), or
//! whose answer the helper does not confirm as one with the picture, is
//! made again with the text alone, and the log line says why
//! ([`ImageUse`], [`ImageFallback`]). A reader is always sent text. Apple's
//! model gets the second kept page with text
//! as well in two cases only: when the first has fewer than
//! [`request::SPARSE_WORDS`] (10) words (a near-empty cover), and in a second
//! attempt after the first page alone gave no usable title ([`retries`]).
//! Before it goes ([`request::prepare`], [`request::prepare_document`]):
//!
//! * numbers stay as the page prints them: the model sees the page's digits,
//!   and the name may hold any digits;
//! * invisible characters (zero-width and direction marks, tag characters)
//!   are removed, so nothing hidden in the text reaches the model;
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
//! One attempt for a reader, with the deadline `--name-timeout`. For Apple's
//! model at most two attempts (see above) and one shortening request
//! (below), which share one deadline, `--name-timeout` from the start of
//! naming: each request gets what is left of it, and a later request is not
//! made with less than [`MIN_CALL`] (1 s) left, the best name so far being
//! used instead (the mechanical cut of a long title, or the default name).
//! So a hung model holds a scan up for at most `--name-timeout` (by default
//! [`APPLE_TIMEOUT`] for `apple`, [`DEFAULT_TIMEOUT`] for a reader), plus
//! the moments it takes to end the helper. The fixed instructions are the system part ([`request::SYSTEM`],
//! [`request::SYSTEM_TASK`]); the page text is the user part, inside
//! `<page-text>` tags, as data. The model is asked for two answers: the
//! title, what the document is, which must stand on its own, and the source,
//! the person or organisation it comes from or was issued by (the sender of
//! a letter, the shop of a receipt, the bank of a statement), left empty
//! when the page names none. A reader's answer must be one JSON object
//! `{"title":"...","source":"..."}` (one code fence around it is tolerated,
//! nothing else; the source may be empty, `null` or absent); Apple's model
//! answers two plain text lines, `Title: ...` and `Source: ...`
//! ([`title::parse_lines`]), not a guided-generation structure, which its
//! guardrails refused more often.
//!
//! The answer is untrusted. [`title::clean`] strips control and direction
//! characters, turns `/` and `:` into `-`, turns an echoed `&amp;` into `&`,
//! collapses white space, removes one pair of surrounding double quotes, strips leading dots and
//! trailing dots and spaces and a trailing file extension such as `.pdf`,
//! one pair of angle brackets around a capitalised name, and an opening that
//! describes the scan rather than the document (`Scan of`, `Copy of`,
//! `Scanned`: [`title::LEAD_INS`]); a title that only describes the scan
//! (`Scan`, `Scanned document`) is refused ([`Rule::ScanOnly`]). These steps
//! are repeated until nothing changes, so a cleaned title or source cleans
//! to itself and reads back from a job's manifest unchanged. It cuts a title
//! over its room (45 characters, [`crate::scan::name::soft_room`] of
//! [`crate::scan::name::description_room`]) or over
//! [`MAX_NAME_BYTES`](crate::scan::name::MAX_NAME_BYTES) (200) bytes at a
//! word boundary ([`title::cut`]); and it rejects an empty title, one with
//! `<` or `>` (or `&lt;` or `&gt;`), and one that
//! [`validate_name`](crate::scan::name::validate_name) refuses, each by its
//! [`Rule`]. Digits are allowed. The source is cleaned the same way
//! ([`title::clean_source`]) and is never a reason to refuse the name: an
//! empty answer, a placeholder or a role ([`source::is_placeholder`]), an
//! invalid name, or a name with a word the text the model was given does
//! not have ([`source::on_page`]: made up; compared after Unicode
//! compatibility decomposition, without accents and letter case, with
//! line-end hyphenation joined) counts as no source, and the title is kept.
//! The text the model was given is what Apple's helper kept of the page
//! when it cut it to fit ([`apple::Answer::seen`]). A source the model
//! repeated at the end or start of the title is left off the title
//! ([`title::without_source`]).
//!
//! The name is aimed at [`DESCRIPTION_TARGET`](crate::scan::name::DESCRIPTION_TARGET)
//! (30) characters, and the title matters more than the source. The model
//! is asked for a short title. A title over its room (45 characters) in
//! characters or bytes is shortened: Apple's model is asked once more, when
//! the title passes every other rule (applied to the mechanical cut) and
//! time is left: the shortening request ([`request::shorten_task`]) sends
//! that cleaned title alone, no page text, and asks for at most
//! [`request::shorten_to`] characters (the target, fewer for multi-byte
//! characters). Its answer is the title if it passes the same rules and has
//! no word the long title lacks ([`title::only_words_of`]), cut at a word
//! boundary when it is still over the room or the bytes
//! ([`title::clean_shorter`]); otherwise, and when the request fails or is
//! not made, the title is the mechanical cut of the long title, so length
//! alone never gives the default name. A reader's
//! long title is cut without a second request. A stop ends naming as during
//! any request. Then, with the title final, the source is placed beside it
//! ([`source::place`]): whole when `<Source> - <Title>` is within the room,
//! else in its short form without a legal form such as `LLC` or `Inc.`
//! ([`source::short_form`]) when that is, else not at all. A generic title
//! ([`title::is_generic`]: only a kind of document and words any
//! organisation's could have, such as `Statement` or `Purchase Receipt`)
//! says little without its source, so its source is placed with more room:
//! whole within 45 characters, else the first of its shorter forms within
//! 45 (words dropped by rule, [`source::shorter_forms`]), else the first of
//! them, else the whole, within 60
//! ([`crate::scan::name::DESCRIPTION_GENERIC`]), else its shortest form cut
//! at a word boundary within 60, else not at all. The file name
//! fits the whole again to its own wider limit, with a number if the name
//! is taken ([`crate::scan::name::fit`]). The log line says what became of
//! both and how a shortening ended ([`Sent::outcome`]).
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
//! Apple model rests for [`COOL_OFF`]. The title and the source are document
//! text: they may appear in the file name and in a notification, never in a
//! log line, and the job's output replaces the file name by `<named by
//! model>` wherever it prints a path.

pub mod apple;
pub mod request;
pub mod source;
pub mod title;

use std::cell::Cell;
use std::fmt;
use std::path::Path;
use std::str::FromStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::reader::{MultiRequest, ReadError, Reader, SpecError, SpecOptions, parse_spec};
use crate::scan::name::{Fitted, SourceFit, generic_room, soft_room};
use apple::{Bridge, BridgeError};
pub use request::InputMode;
pub use title::{Rule, SourceAnswer};

/// The name model when none is given: Apple's model on this Mac.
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

/// The default deadline of naming a document with Apple's model (the default
/// model), all its requests together: a healthy request took 0.7 to 2.4 s on
/// 45 made-up first pages, so this is six times the slowest, and half the
/// reader deadline; a hung model service holds a job up for at most this
/// long, and then not again for [`COOL_OFF`].
pub const APPLE_TIMEOUT: Duration = Duration::from_secs(15);

/// A later request to Apple's model (the second attempt, the shortening
/// request) is not made when less than this is left of the naming deadline:
/// a healthy request takes 0.7 s at the least. The best name so far is used
/// instead (the mechanical cut of a long title, or the default name).
pub const MIN_CALL: Duration = Duration::from_secs(1);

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
        Self::RejectedTitle(Rule::Markup),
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
/// rule (`rejected title: angle brackets`).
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
    /// What the model's source answer came to, once it answered.
    pub source: Option<SourceAnswer>,
    /// The title's characters once cleaned, before any shortening, once the
    /// model answered with a usable title.
    pub title_chars: Option<usize>,
    /// The title was over the limit, and the model was asked to shorten it.
    pub shortening: Option<Shortening>,
    /// The title opened with words that describe the scan (`Scan of`,
    /// [`title::LEAD_INS`]), which were removed.
    pub lead_in: bool,
    /// The description's room in characters, the title's and the source's
    /// together ([`crate::scan::name::soft_room`] of
    /// [`crate::scan::name::description_room`]).
    pub room: usize,
    /// When the final title is generic ([`title::is_generic`]), the
    /// description's room in characters its source was placed within
    /// ([`crate::scan::name::generic_room`]); `None` for any other title.
    pub generic: Option<usize>,
    /// The cleaned title was over its room or
    /// [`MAX_NAME_BYTES`](crate::scan::name::MAX_NAME_BYTES), so it was
    /// shortened.
    pub long: bool,
    /// What became of a usable source beside the final title
    /// ([`source::place`]).
    pub placed: Option<source::Placed>,
    /// What became of the page's picture in the naming request, when the
    /// naming input is [`InputMode::ImageText`]; `None` with text input.
    pub image: Option<ImageUse>,
}

/// What a request was to carry, per request kind (`--name-input`): the page
/// text alone or the page's picture with it, for the naming request and for
/// the shortening request. By default what the setting's default gives
/// ([`from_setting`](Self::from_setting) of [`InputMode::default`]): the
/// picture and the text for the naming request, the text alone for the
/// shortening request. Apple's model only: a reader is always sent text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NameInput {
    /// The naming request (and its second attempt).
    pub naming: InputMode,
    /// The shortening request.
    pub shortening: InputMode,
}

impl NameInput {
    /// `mode` for both requests.
    #[must_use]
    pub fn both(mode: InputMode) -> Self {
        Self {
            naming: mode,
            shortening: mode,
        }
    }

    /// What the setting `mode` (`--name-input`, config `name_input`) gives:
    /// `mode` for the naming request, and the text alone for the shortening
    /// request. Measured on 53 made-up first pages whose titles were made
    /// too long on purpose (49 shortening requests): without the picture
    /// the model's shorter title was used 43 times (6 cut mechanically) in
    /// 0.8 s a request; with it, 37 times (12 cut, 11 of them for an answer
    /// the checks refused) in 1.1 s, and the titles were no better.
    #[must_use]
    pub fn from_setting(mode: InputMode) -> Self {
        Self {
            naming: mode,
            shortening: InputMode::Text,
        }
    }

    /// Whether either request is to carry the page's picture.
    #[must_use]
    pub fn uses_image(self) -> bool {
        self.naming == InputMode::ImageText || self.shortening == InputMode::ImageText
    }
}

/// What the setting's default gives: the picture with the naming request,
/// the text alone with the shortening request.
impl Default for NameInput {
    fn default() -> Self {
        Self::from_setting(InputMode::default())
    }
}

/// Why a request that was to carry the page's picture went without it.
/// A category only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFallback {
    /// The job had no picture to give (none was written).
    NoImage,
    /// The model cannot take a picture here ([`BridgeError::ImageUnsupported`]:
    /// a macOS older than 27, no vision capability, or the attachment was
    /// refused as unsupported content).
    Unsupported,
    /// The picture could not be read ([`BridgeError::ImageUnreadable`]).
    Unreadable,
    /// The model declined to answer with the picture
    /// ([`BridgeError::Refused`], [`BridgeError::Language`]).
    Refused,
    /// The helper answered without saying that it attached the picture
    /// ([`BridgeError::ImageNotAttached`]: one built before pictures).
    NotAttached,
}

impl ImageFallback {
    /// The category of a failed request with a picture after which the
    /// request is made again with the text alone; `None` for every other
    /// failure.
    #[must_use]
    pub fn of(error: &BridgeError) -> Option<Self> {
        match error {
            BridgeError::ImageUnsupported => Some(Self::Unsupported),
            BridgeError::ImageUnreadable => Some(Self::Unreadable),
            BridgeError::Refused | BridgeError::Language => Some(Self::Refused),
            BridgeError::ImageNotAttached => Some(Self::NotAttached),
            _ => None,
        }
    }
}

impl fmt::Display for ImageFallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoImage => "no picture",
            Self::Unsupported => "the model cannot take a picture here",
            Self::Unreadable => "the picture could not be read",
            Self::Refused => "the model declined the request with the picture",
            Self::NotAttached => "the helper did not confirm the picture",
        })
    }
}

/// What became of the page's picture in a request that was to carry it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageUse {
    /// It went with the text, and the model answered: the helper said it
    /// attached it ([`Bridge::name`]).
    Sent,
    /// The request with it failed for a reason that says nothing about the
    /// picture (an outage, a stop, a context overflow): whether it went
    /// with the text is not known, and no answer came.
    Unconfirmed,
    /// The request was made with the text alone, for this reason.
    TextOnly(ImageFallback),
    /// The request with it failed for this reason and too little of the
    /// naming deadline was left ([`MIN_CALL`]) to ask with the text alone.
    Failed(ImageFallback),
}

/// `picture: sent`, `picture: unconfirmed, the request failed`, `picture:
/// not used (<reason>), text only` or `picture: failed (<reason>), no time
/// left for text only`.
impl fmt::Display for ImageUse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sent => f.write_str("picture: sent"),
            Self::Unconfirmed => f.write_str("picture: unconfirmed, the request failed"),
            Self::TextOnly(why) => write!(f, "picture: not used ({why}), text only"),
            Self::Failed(why) => write!(f, "picture: failed ({why}), no time left for text only"),
        }
    }
}

/// A model's name for a document: what the document is, and who it is from
/// if the model named a usable source. Both are document text, cleaned for a
/// file name; `Debug` shows their sizes only.
#[derive(Clone, PartialEq, Eq)]
pub struct Named {
    /// The title: what the document is. At most the description's soft
    /// room ([`crate::scan::name::soft_room`]) in characters.
    pub title: String,
    /// The source (the person or organisation it comes from or was issued
    /// by), whole, in a shorter form or cut ([`source::place`]): the source,
    /// the separator and the title are within the soft room, or with a
    /// generic title within [`crate::scan::name::generic_room`]. Not yet
    /// fitted to
    /// the file name
    /// ([`crate::scan::name::fit`]). `None` when the model named no usable
    /// source or it does not fit beside the title.
    pub source: Option<String>,
}

impl fmt::Debug for Named {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Named")
            .field("title_chars", &self.title.chars().count())
            .field(
                "source_chars",
                &self.source.as_ref().map(|s| s.chars().count()),
            )
            .finish()
    }
}

/// How a shortening request ended (Apple's model, for a title over the
/// description's soft room, [`crate::scan::name::soft_room`]): a category
/// only, never text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shortened {
    /// The model's shorter title passed every rule and is the title.
    Accepted,
    /// The model's answer was still over the limit, at this many characters
    /// once cleaned, and passed every other rule: the answer was cut at a
    /// word boundary ([`title::cut`]) and is the title.
    StillTooLong(usize),
    /// The model's answer was refused (an empty title, or a [`Rule`]); the
    /// long title was cut mechanically.
    Rejected(Failure),
    /// The request failed (the category, and after an outage the minutes
    /// the model now rests, [`COOL_OFF`]); the long title was cut
    /// mechanically.
    Failed(Failure, Option<u64>),
    /// Less than [`MIN_CALL`] was left of the naming deadline: no request
    /// was made, and the long title was cut mechanically.
    Skipped,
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
    /// What became of the page's picture, when the shortening input is
    /// [`InputMode::ImageText`]; `None` with text input.
    pub image: Option<ImageUse>,
    /// How long the shortening took, its requests together (zero when none
    /// was made).
    pub took: Duration,
}

/// How the call ended: `shortening call: accepted`, `... still too long (N
/// characters), answer cut`, `... rejected: <rule>, cut mechanically`
/// or `... failed: <category>, cut mechanically`; with image input, then
/// what became of the picture (`(picture: sent)`, [`ImageUse`]).
impl fmt::Display for Shortening {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("shortening call: ")?;
        self.fmt_outcome(f)?;
        if let Some(image) = self.image {
            write!(f, " ({image})")?;
        }
        Ok(())
    }
}

impl Shortening {
    fn fmt_outcome(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.outcome {
            Shortened::Accepted => f.write_str("accepted"),
            Shortened::StillTooLong(chars) => {
                write!(f, "still too long ({chars} characters), answer cut")
            }
            Shortened::Rejected(Failure::RejectedTitle(rule)) => {
                write!(f, "rejected: {}, cut mechanically", rule.label())
            }
            Shortened::Rejected(failure) => write!(f, "rejected: {failure}, cut mechanically"),
            Shortened::Failed(failure, rest) => {
                write!(f, "failed: {failure}")?;
                if let Some(minutes) = rest {
                    write!(f, " (the model is not asked again for {minutes} minutes)")?;
                }
                f.write_str(", cut mechanically")
            }
            Shortened::Skipped => {
                f.write_str("not made, the naming deadline was near, cut mechanically")
            }
        }
    }
}

/// What the request gave the model: `sent page 1 of 6, 1690 characters, 843
/// tokens`, `, cut to fit` if the helper cut the text, with image input what
/// became of the picture (`; picture: sent`, [`ImageUse`]), and after a
/// second attempt `; second attempt, page 1 alone failed: <reason>`. Counts
/// only.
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
        if let Some(image) = self.image {
            write!(f, "; {image}")?;
        }
        if let Some(first) = self.after {
            write!(f, "; second attempt, page 1 alone failed: {first}")?;
        }
        Ok(())
    }
}

impl Sent {
    /// The counts of a name that was accepted, for the `name: model` line,
    /// given `fitted`, the description as the file name holds it
    /// ([`crate::scan::name::fit_for`]): whether the model named a source
    /// and whether it was kept, used in its short form, left out beside the
    /// title or shortened or dropped to fit the file name, the characters
    /// of the source and the title before and after, and how a shortening
    /// call ended. Never text:
    ///
    /// `source: kept, 25 characters; title: 18 characters`,
    /// `source: short form, 32 to 28 characters; title: 14 characters`,
    /// `source: left out, 31 characters (over 45 characters beside the
    /// title); title: 22 characters`, `source: none; title: 96 to 28
    /// characters, shortening call: accepted`, `source: unusable, left out;
    /// title: ...`. A generic title ([`title::is_generic`]) adds `, generic`
    /// to the title's part, its source may be `cut, 62 to 40 characters`,
    /// and one left out is over the [`generic`](Self::generic) room:
    /// `source: short form, 47 to 36 characters; title: 9 characters,
    /// generic`.
    #[must_use]
    pub fn outcome(&self, fitted: &Fitted) -> String {
        let source = match self.source {
            None | Some(SourceAnswer::None) => "source: none".to_owned(),
            Some(SourceAnswer::Unusable) => "source: unusable, left out".to_owned(),
            Some(SourceAnswer::NotOnPage) => "source: not on the page, left out".to_owned(),
            Some(SourceAnswer::Found(_)) => match (self.placed, fitted.source) {
                (Some(source::Placed::LeftOut(chars)), _) => format!(
                    "source: left out, {chars} characters (over {} characters beside the title)",
                    self.generic.unwrap_or(self.room)
                ),
                (Some(source::Placed::ShortForm(before, after)), SourceFit::Kept(_)) => {
                    format!("source: short form, {before} to {after} characters")
                }
                (Some(source::Placed::Cut(before, after)), SourceFit::Kept(_)) => {
                    format!("source: cut, {before} to {after} characters")
                }
                (_, fit) => Self::fitted_source(fit),
            },
        };
        let generic = if self.generic.is_some() {
            ", generic"
        } else {
            ""
        };
        let before = self.title_chars.unwrap_or(fitted.title_before);
        let after = fitted.title_after;
        let title = match self.shortening {
            Some(shortening) => format!("title: {before} to {after} characters, {shortening}"),
            None if before != after => format!("title: cut, {before} to {after} characters"),
            None => format!("title: {after} characters"),
        };
        let lead_in = if self.lead_in {
            ", scan lead-in removed"
        } else {
            ""
        };
        format!("{source}; {title}{generic}{lead_in}")
    }

    /// What the file name made of a source the namer kept ([`SourceFit`]).
    fn fitted_source(fit: SourceFit) -> String {
        match fit {
            SourceFit::None => "source: none".to_owned(),
            SourceFit::Kept(chars) => format!("source: kept, {chars} characters"),
            SourceFit::Shortened(before, after) => {
                format!("source: shortened, {before} to {after} characters")
            }
            SourceFit::Dropped(chars) => {
                format!("source: dropped, {chars} characters (too little room)")
            }
        }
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
            BridgeError::RateLimited
            | BridgeError::Protocol(_)
            | BridgeError::Failed
            | BridgeError::ImageUnsupported
            | BridgeError::ImageUnreadable
            | BridgeError::ImageNotAttached => Self::ModelError,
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
    /// Apple's model on this Mac, through its bridge.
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
    /// The deadline of naming a document with Apple's model, all its
    /// requests together (`--name-timeout`).
    budget: Duration,
    /// The least time left for a later request: [`MIN_CALL`], shorter in
    /// tests.
    min_call: Duration,
    /// What the requests to Apple's model carry (`--name-input`).
    input: NameInput,
    /// The instructions of the requests that carry the page's picture.
    image_prompts: request::ImagePrompts,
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

    /// A namer that asks Apple's model on this Mac through `bridge`. Naming a
    /// document has one deadline, [`APPLE_TIMEOUT`] unless
    /// [`within`](Self::within) says otherwise; each request ends by it, or
    /// by the bridge's own deadline if that comes first.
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
            budget: APPLE_TIMEOUT,
            min_call: MIN_CALL,
            input: NameInput::default(),
            image_prompts: request::ImagePrompts::default(),
        }
    }

    /// The same namer with `input` as what the requests to Apple's model
    /// carry (`--name-input`; [`NameInput::default`] until this is called).
    /// With [`InputMode::ImageText`] a request
    /// carries the picture the caller gives
    /// ([`suggest_with_image`](Self::suggest_with_image)); without one, or
    /// when the model will not take it, the request is made with the text
    /// alone and the log line says why ([`ImageUse`]). A reader is always
    /// sent text.
    #[must_use]
    pub fn with_input(mut self, input: NameInput) -> Self {
        self.input = input;
        self
    }

    /// What the requests to Apple's model carry.
    #[must_use]
    pub fn input(&self) -> NameInput {
        self.input
    }

    /// Whether a request of this namer is to carry the page's picture: the
    /// Apple model with image input. A reader never takes one, so a job
    /// gives it none.
    #[must_use]
    pub fn wants_image(&self) -> bool {
        matches!(self.backend, Backend::Apple(_)) && self.input.uses_image()
    }

    /// The same namer with `prompts` as the instructions of the requests
    /// that carry the page's picture. For experiments (the comparison tool,
    /// `examples/name_compare.rs`); `scand` has no option for it.
    #[must_use]
    pub fn with_image_prompts(mut self, prompts: request::ImagePrompts) -> Self {
        self.image_prompts = prompts;
        self
    }

    /// The same namer with `budget` as the deadline of naming a document,
    /// all its requests together (`--name-timeout`; Apple's model: a reader
    /// is asked once, with its own deadline).
    #[must_use]
    pub fn within(mut self, budget: Duration) -> Self {
        self.budget = budget;
        self
    }

    /// The same namer with a rest of `cool_off` after a service failure.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_cool_off(mut self, cool_off: Duration) -> Self {
        self.cool_off = cool_off;
        self
    }

    /// The same namer that makes a later request with as little as
    /// `min_call` left of its deadline.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_min_call(mut self, min_call: Duration) -> Self {
        self.min_call = min_call;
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

    /// The name of a one-page document that reads `page_text`: see
    /// [`suggest_until`](Self::suggest_until).
    ///
    /// # Errors
    /// As [`suggest_until`](Self::suggest_until).
    pub fn suggest(&self, page_text: &str) -> Result<Named, Failure> {
        self.suggest_until(&[page_text.to_owned()], None)
    }

    /// The name of a document whose pages read `pages` (in order; the first
    /// is the first kept page): the cleaned title and source, which
    /// [`file_name`](crate::scan::name::file_name) puts after the date as
    /// `<Source> - <Title>`. The outcome is counted, and
    /// [`sent`](Self::sent) says how much text the model was given and what
    /// its answer came to.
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
    /// The title stands on its own; the source is never a reason to refuse
    /// the name ([`title::clean_source`]). A title over the description's
    /// soft room ([`crate::scan::name::DESCRIPTION_SOFT`], 45 characters) or
    /// [`MAX_NAME_BYTES`](crate::scan::name::MAX_NAME_BYTES) bytes is
    /// shortened (Apple's model is asked to, [`request::shorten_task`]; a
    /// reader's title is cut, [`title::cut`]). The source is then placed
    /// beside the final title within the same room, whole, in its short
    /// form, or not at all; beside a generic title ([`title::is_generic`])
    /// within 60 characters, whole, in a shorter form or cut at a word
    /// boundary ([`source::place`]).
    ///
    /// # Errors
    /// The [`Failure`] category; the caller names the document without a
    /// description.
    pub fn suggest_until(
        &self,
        pages: &[String],
        stop: Option<&AtomicBool>,
    ) -> Result<Named, Failure> {
        self.suggest_within(pages, stop, title::MAX_CHARS)
    }

    /// As [`suggest_until`](Self::suggest_until), for a description in a
    /// file name with `room` characters for it
    /// ([`crate::scan::name::description_room`], smaller for an incomplete
    /// document): the title and the source beside it keep within its soft
    /// room ([`crate::scan::name::soft_room`]), which is smaller still.
    ///
    /// Naming with Apple's model has one deadline, the namer's
    /// (`--name-timeout`, [`within`](Self::within)), from the start of
    /// naming: each request gets what is left of it, and a later request
    /// (the second attempt, the shortening request) is not made with less
    /// than [`MIN_CALL`] left; the best name so far is used instead (for a
    /// long title its mechanical cut, else the default name).
    ///
    /// # Errors
    /// As [`suggest_until`](Self::suggest_until).
    pub fn suggest_within(
        &self,
        pages: &[String],
        stop: Option<&AtomicBool>,
        room: usize,
    ) -> Result<Named, Failure> {
        self.suggest_with_image(pages, None, stop, room)
    }

    /// As [`suggest_within`](Self::suggest_within), with `image`, a JPEG or
    /// PNG file of the first page as it reads upright, for the requests to
    /// Apple's model whose input ([`with_input`](Self::with_input)) is
    /// [`InputMode::ImageText`]. A request whose picture the model will not
    /// take ([`ImageFallback::of`]) is made again at once with the text
    /// alone, if [`MIN_CALL`] is left of the deadline, and the rest of this
    /// naming sends no picture. The image is ignored with text input and by
    /// a reader.
    ///
    /// # Errors
    /// As [`suggest_until`](Self::suggest_until).
    pub fn suggest_with_image(
        &self,
        pages: &[String],
        image: Option<&Path>,
        stop: Option<&AtomicBool>,
        room: usize,
    ) -> Result<Named, Failure> {
        *locked(&self.said) = None;
        *locked(&self.sent) = None;
        let outcome = self.ask(pages, image, stop, room);
        match outcome {
            Ok(_) => self.named.fetch_add(1, Ordering::Relaxed),
            Err(failure) => self.failed[failure.slot()].fetch_add(1, Ordering::Relaxed),
        };
        outcome
    }

    fn ask(
        &self,
        pages: &[String],
        image: Option<&Path>,
        stop: Option<&AtomicBool>,
        room: usize,
    ) -> Result<Named, Failure> {
        let (room, wide) = (soft_room(room), generic_room(room));
        match &self.backend {
            Backend::Reader(reader) => {
                let first = pages.first().map_or("", String::as_str);
                let text = request::prepare(first).ok_or(Failure::TooLittleText)?;
                *locked(&self.sent) = Some(Sent {
                    of: pages.len(),
                    chars: text.chars().count(),
                    room,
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
                let (raw_title, raw_source) = title::parse(&reply)?;
                let (source, cleaned) =
                    self.clean_answer(&raw_title, raw_source.as_deref(), &text, room)?;
                // A reader's long title is cut: no second request.
                Ok(self.with_source(cleaned.title, source, room, wide))
            }
            Backend::Apple(bridge) => {
                let document = request::prepare_document(pages).ok_or(Failure::TooLittleText)?;
                if self.resting() {
                    return Err(Failure::Resting);
                }
                let call = Call {
                    bridge: bridge.as_ref(),
                    deadline: Instant::now() + self.budget,
                    stop,
                    room,
                    wide,
                    image: Cell::new(match image {
                        Some(path) => Ok(path),
                        None => Err(ImageFallback::NoImage),
                    }),
                };
                let has_next = document.next.is_some();
                if document.sparse() && has_next {
                    return self.ask_apple(&call, &document, true, None);
                }
                match self.ask_apple(&call, &document, false, None) {
                    Err(failure)
                        if has_next
                            && retries(failure)
                            && !self.resting()
                            && call.left() >= self.min_call =>
                    {
                        self.ask_apple(&call, &document, true, Some(failure))
                    }
                    first => first,
                }
            }
        }
    }

    /// Whether the Apple model rests after a service failure ([`COOL_OFF`]):
    /// the next naming will not ask it. A benchmark run stops or starts over
    /// with a fresh namer then, rather than score names that were not asked
    /// for (`examples/name_compare.rs`).
    #[must_use]
    pub fn rests(&self) -> bool {
        self.resting()
    }

    /// Whether the Apple model rests after a service failure ([`COOL_OFF`]).
    fn resting(&self) -> bool {
        locked(&self.resting_until).is_some_and(|until| Instant::now() < until)
    }

    /// One request to Apple's model: the first page of `document`, alone or,
    /// with `with_next`, followed by its next page (`after`: the first
    /// attempt's failure, for a second attempt). What was sent is recorded
    /// for the log line, the source is checked against the text the model
    /// was given (what the helper kept of it, [`apple::Answer::seen`]), and
    /// an outage makes the model rest.
    fn ask_apple(
        &self,
        call: &Call<'_>,
        document: &request::Document,
        with_next: bool,
        after: Option<Failure>,
    ) -> Result<Named, Failure> {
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
            after,
            room: call.room,
            ..Sent::default()
        });
        let text_only = apple::Request {
            image: None,
            instructions: request::SYSTEM_TASK,
            head: if next.is_some() {
                request::USER_HEAD_PAGES
            } else {
                request::USER_HEAD
            },
            text,
            tail: request::USER_TAIL,
            budget: request::TOKEN_BUDGET,
            deadline: Some(call.deadline),
        };
        let (outcome, image) = self.request_with_fallback(
            call,
            self.input.naming,
            &text_only,
            &self.image_prompts.naming,
            request::USER_TAIL_IMAGE,
        );
        if let Some(sent) = locked(&self.sent).as_mut() {
            sent.image = image;
        }
        let answer = outcome.map_err(|e| Failure::from(&e))?;
        if let Some(sent) = locked(&self.sent).as_mut() {
            sent.tokens = Some(answer.prompt_tokens);
            sent.cut = answer.cut;
        }
        let (raw_title, raw_source) = title::parse_lines(&answer.title);
        let (source, cleaned) = self.clean_answer(
            &raw_title,
            raw_source.as_deref(),
            answer.seen(text),
            call.room,
        )?;
        let title = match cleaned.long {
            None => cleaned.title,
            Some(long) => self.shorten_apple(call, &long, cleaned.title)?,
        };
        Ok(self.with_source(title, source, call.room, call.wide))
    }

    /// The name of the final `title` with `source`, the model's usable
    /// source, placed beside it within `room` characters, or `wide` when the
    /// title is generic ([`title::is_generic`]; [`source::place`]: whole, in
    /// a shorter form, cut, or left out); what became of it, and whether the
    /// title is generic, is recorded for the log line.
    fn with_source(
        &self,
        title: String,
        source: Option<String>,
        room: usize,
        wide: usize,
    ) -> Named {
        let generic = title::is_generic(&title).then_some(wide);
        if let Some(sent) = locked(&self.sent).as_mut() {
            sent.generic = generic;
        }
        let source = source.and_then(|source| {
            let (kept, placed) = source::place(&source, &title, room, generic);
            if let Some(sent) = locked(&self.sent).as_mut() {
                sent.placed = Some(placed);
            }
            kept
        });
        Named { title, source }
    }

    /// One request to Apple's model with input `mode`: `text_only`, or with
    /// [`InputMode::ImageText`] while this naming still has a picture
    /// ([`Call::image`]), the same request with the picture, `instructions`
    /// and `tail` (which says that the picture follows the text). A request
    /// with the picture that fails for an
    /// [`ImageFallback`] reason is made again as `text_only` if [`MIN_CALL`]
    /// is left of the deadline, and the rest of this naming sends no
    /// picture. An outage makes the model rest
    /// ([`rest_after`](Self::rest_after)). Returns the outcome, the error as
    /// the bridge gave it, and what became of the picture (`None` with text
    /// input).
    fn request_with_fallback<'c: 'r, 'r>(
        &self,
        call: &Call<'c>,
        mode: InputMode,
        text_only: &apple::Request<'r>,
        instructions: &'r str,
        tail: &'r str,
    ) -> (Result<apple::Answer, BridgeError>, Option<ImageUse>) {
        let ask = |request: &apple::Request<'_>| {
            let given = call.left();
            let outcome = call.bridge.name(request, call.stop);
            if let Err(e) = &outcome {
                self.rest_after(e, given);
            }
            outcome
        };
        if mode == InputMode::Text {
            return (ask(text_only), None);
        }
        let path: &'r Path = match call.image.get() {
            Ok(path) => path,
            Err(why) => return (ask(text_only), Some(ImageUse::TextOnly(why))),
        };
        let with_image = apple::Request {
            image: Some(path),
            instructions,
            tail,
            ..*text_only
        };
        let given = call.left();
        match call.bridge.name(&with_image, call.stop) {
            Ok(answer) => (Ok(answer), Some(ImageUse::Sent)),
            Err(e) => {
                let Some(why) = ImageFallback::of(&e) else {
                    self.rest_after(&e, given);
                    return (Err(e), Some(ImageUse::Unconfirmed));
                };
                call.image.set(Err(why));
                if call.left() < self.min_call {
                    (Err(e), Some(ImageUse::Failed(why)))
                } else {
                    (ask(text_only), Some(ImageUse::TextOnly(why)))
                }
            }
        }
    }

    /// A model's raw title and source for a request that sent `page`,
    /// cleaned for a title of at most `room` characters
    /// ([`title::clean_source`], [`title::clean_long`]), with the source left
    /// off the end of the title if the model repeated it there
    /// ([`title::without_source`]). What the source came to and the title's
    /// length are recorded for the log line.
    fn clean_answer(
        &self,
        raw_title: &str,
        raw_source: Option<&str>,
        page: &str,
        room: usize,
    ) -> Result<(Option<String>, title::Cleaned), Failure> {
        let (source, answer) = title::clean_source(raw_source, page);
        if let Some(sent) = locked(&self.sent).as_mut() {
            sent.source = Some(answer);
        }
        let cleaned = title::clean_long(raw_title, source.as_deref(), room)?;
        if let Some(sent) = locked(&self.sent).as_mut() {
            sent.lead_in = cleaned.lead_in;
            sent.long = cleaned.long.is_some();
            sent.title_chars = Some(
                cleaned
                    .long
                    .as_ref()
                    .unwrap_or(&cleaned.title)
                    .chars()
                    .count(),
            );
        }
        Ok((source, cleaned))
    }

    /// After `error` of a request that was given `given` of the naming
    /// deadline, if it is an outage: the Apple model rests for [`COOL_OFF`],
    /// and the log line will say why. A timeout counts only for a request
    /// that was given at least half the deadline: one that the earlier
    /// requests left less is no sign that the model hangs. Returns the
    /// minutes of the rest, if it began.
    fn rest_after(&self, error: &BridgeError, given: Duration) -> Option<u64> {
        let cut_short = given < self.budget / 2;
        if !error.is_outage() || (matches!(error, BridgeError::Timeout(_)) && cut_short) {
            return None;
        }
        let minutes = self.cool_off.as_secs().div_ceil(60);
        *locked(&self.resting_until) = Some(Instant::now() + self.cool_off);
        *locked(&self.said) = Some(format!(
            "{error}; the model is not asked again for {minutes} minutes"
        ));
        Some(minutes)
    }

    /// The title for a model title `long` (cleaned, over the call's room or
    /// [`MAX_NAME_BYTES`](crate::scan::name::MAX_NAME_BYTES)) that passed
    /// every other rule: Apple's model is asked once to shorten it
    /// ([`request::shorten_task`], to [`request::shorten_to`] characters),
    /// with `long` alone and no page text. Its answer is the title if it
    /// passes [`title::clean_shorter`] (cut at a word boundary if it is
    /// still over the room) and [`title::only_words_of`] against `long`;
    /// otherwise, when the request fails, and when less than
    /// [`MIN_CALL`] is left of the naming deadline (no request is made),
    /// `cut`, the mechanical cut of `long` ([`title::cut`]). The request has
    /// what is left of the naming deadline; an outage makes the model rest
    /// as after any request ([`rest_after`](Self::rest_after)). How it ended is recorded
    /// for the log line ([`Sent::shortening`]).
    ///
    /// # Errors
    /// [`Failure::Stopped`] when the stop flag ended the request; no other.
    fn shorten_apple(&self, call: &Call<'_>, long: &str, cut: String) -> Result<String, Failure> {
        let text = request::prepare_title(long);
        let before = long.chars().count();
        let started = Instant::now();
        let (outcome, image) = if call.left() < self.min_call {
            (Err(Shortened::Skipped), None)
        } else {
            self.ask_shorter(call, long, &text, before)
        };
        let (title, outcome) = match outcome {
            Ok(short) => short,
            Err(Shortened::Failed(Failure::Stopped, _)) => return Err(Failure::Stopped),
            Err(how) => (cut, how),
        };
        let took = if outcome == Shortened::Skipped {
            Duration::ZERO
        } else {
            started.elapsed()
        };
        if let Some(sent) = locked(&self.sent).as_mut() {
            sent.shortening = Some(Shortening {
                outcome,
                before,
                after: title.chars().count(),
                image,
                took,
            });
        }
        Ok(title)
    }

    /// The shortening request of [`shorten_apple`](Self::shorten_apple) for
    /// `long`, sent as `text`, of `before` characters: the shorter title, or
    /// how the request ended without one, and what became of the picture
    /// with image input ([`request_with_fallback`](Self::request_with_fallback)).
    fn ask_shorter(
        &self,
        call: &Call<'_>,
        long: &str,
        text: &str,
        before: usize,
    ) -> (Result<(String, Shortened), Shortened>, Option<ImageUse>) {
        let most = request::shorten_to(call.room, long);
        let instructions = request::shorten_task(most);
        let head = request::shorten_head(before);
        let text_only = apple::Request {
            image: None,
            instructions: &instructions,
            head: &head,
            text,
            tail: request::SHORTEN_TAIL,
            budget: request::TOKEN_BUDGET,
            deadline: Some(call.deadline),
        };
        let image_instructions = request::fill_most(&self.image_prompts.shortening, most);
        let (outcome, image) = self.request_with_fallback(
            call,
            self.input.shortening,
            &text_only,
            &image_instructions,
            request::SHORTEN_TAIL_IMAGE,
        );
        let shortened = match outcome {
            Err(BridgeError::Stopped) => Err(Shortened::Failed(Failure::Stopped, None)),
            Err(e) => Err(Shortened::Failed(
                Failure::from(&e),
                // The rest began in the request, if it is an outage.
                e.is_outage()
                    .then(|| self.cool_off.as_secs().div_ceil(60))
                    .filter(|_| self.resting()),
            )),
            Ok(answer) => {
                // The title only is asked for; should the model label it or
                // add a line, the first line or the labelled title is it.
                let (raw, _) = title::parse_lines(&answer.title);
                match title::clean_shorter(&raw, call.room) {
                    Ok(short)
                        if !title::only_words_of(
                            short.long.as_deref().unwrap_or(&short.title),
                            long,
                        ) =>
                    {
                        Err(Shortened::Rejected(Failure::RejectedTitle(Rule::Added)))
                    }
                    Ok(title::Cleaned {
                        title, long: None, ..
                    }) => Ok((title, Shortened::Accepted)),
                    // Still too long: the answer, which leads with the
                    // words the model kept, is cut rather than the long
                    // title.
                    Ok(title::Cleaned {
                        title,
                        long: Some(whole),
                        ..
                    }) => Ok((title, Shortened::StillTooLong(whole.chars().count()))),
                    Err(refused) => Err(Shortened::Rejected(refused)),
                }
            }
        };
        (shortened, image)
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

/// What every request of one naming with Apple's model shares: the bridge,
/// the naming deadline, the stop flag, the description's soft room in
/// characters ([`crate::scan::name::soft_room`]) and with a generic title
/// ([`crate::scan::name::generic_room`]), and the page's picture.
struct Call<'a> {
    bridge: &'a dyn Bridge,
    deadline: Instant,
    stop: Option<&'a AtomicBool>,
    room: usize,
    wide: usize,
    /// The picture of the first page for the requests with image input, or
    /// why there is none: the caller gave none, or a request with it failed
    /// for this reason and the rest of the naming goes without it.
    image: Cell<Result<&'a Path, ImageFallback>>,
}

impl Call<'_> {
    /// What is left of the naming deadline.
    fn left(&self) -> Duration {
        self.deadline.saturating_duration_since(Instant::now())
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
                return NameModel::apple(bridge).within(timeout);
            }
            NameModel::apple(Box::new(apple::ProcessBridge::beside_exe(timeout))).within(timeout)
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
