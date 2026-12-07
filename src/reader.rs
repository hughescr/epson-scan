//! Readers: language models that transcribe an image blind.
//!
//! A [`Reader`] gets the bytes of one image and returns its text as plain
//! text, or an error. It never sees Apple Vision's text (see
//! [`correct`](crate::correct): blind readings are the point). Readers are
//! `Send + Sync` and are called from a bounded pool of threads (see
//! [`pipeline`](crate::pipeline)); a reader that fails costs its own reading
//! of that image and nothing else.
//!
//! # Scope
//!
//! Each reader has a [`Scope`], which says what one call reads:
//!
//! - `page`: the whole page image (the scanner's JPEG), one call per page.
//! - `block`: a lossless crop of one layout block, one call per block, with
//!   the reading anchored to that block's words only.
//!
//! The default follows how the model is documented to be used: a model whose
//! id contains `paddleocr` reads one cropped region per call (`block`);
//! every other model reads whole pages (`page`). A `page=` or `block=` prefix
//! on the spec overrides it (`block=claude:haiku`).
//!
//! # Prompts
//!
//! [`prompt_for`] picks the text of the request from the model id:
//! `paddleocr` gets `OCR:`, `ovisocr` gets the prompt its model card documents
//! ([`OVISOCR2_PROMPT`], verbatim), anything else gets the [`INSTRUCTION`].
//!
//! # Implementations
//!
//! Two implementations, chosen by a spec string ([`from_spec`]):
//!
//! | Spec | Reader |
//! |---|---|
//! | `claude:<model>` | [`claude::ClaudeReader`]: one Claude Code CLI process per call. The program is `claude`, or `$SCAND_CLAUDE_BIN` |
//! | `openai:<base-url>#<model>` | [`openai::OpenAiReader`]: `POST <base-url>/chat/completions`, plain HTTP only |
//! | `lmstudio:<model>` | the same, at `http://127.0.0.1:1234/v1` |
//!
//! The spec is parsed ([`parse_spec`]) into a [`ReaderSpec`] before anything
//! connects: for `openai:` the text is split at the **first** `#` (the model
//! may contain more), the model may not be empty, and the base URL goes
//! through [`endpoint::Endpoint::parse`], which refuses user information,
//! queries, fragments, `..` segments, bad hosts and ports, and anything but
//! `http`. A host that is not this machine (`localhost`, `127.0.0.0/8`,
//! `[::1]`) is refused unless [`SpecOptions::allow_remote`] is set
//! (`--allow-remote-readers`), because the page image would leave the Mac.
//! The HTTP client follows no redirects.
//!
//! Two specs for the same reader ([`ReaderSpec::identity`]: same backend,
//! endpoint and model, with `lmstudio:X` equal to
//! `openai:http://127.0.0.1:1234/v1#X` and `localhost` equal to `127.0.0.1`)
//! would cast two votes from one voice, so [`distinct`] rejects the list.
//!
//! Whatever a reader returns is cleaned by [`sanitise::sanitise`] before it is
//! aligned to Vision's words; the readers return the model's text as it came.
//!
//! # Privacy
//!
//! The page image (for a `block` reader, crops of the page's blocks, which
//! together cover all of its text) goes to the model behind each configured
//! reader and nowhere else. The HTTP client does not use proxy environment variables, so
//! a local server stays local. Errors are safe to print by default: the
//! [`Display`](fmt::Display) of a [`ReadError`] names only its kind and
//! non-private facts (a status code, a timeout); the model's text, an error
//! body, a CLI diagnostic and the like are in [`ReadError::reveal`], which
//! callers print only when the user asked for text.

pub mod claude;
pub mod endpoint;
pub mod openai;
pub mod sanitise;

use std::error::Error;
use std::ffi::OsString;
use std::fmt;
use std::time::{Duration, Instant};

use endpoint::{Endpoint, EndpointError};

/// How long one call may take before it is abandoned. Default for both
/// readers.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);

/// The shortest per-call timeout `--reader-timeout` accepts, in seconds.
pub const MIN_TIMEOUT_SECS: u64 = 5;

/// The longest per-call timeout `--reader-timeout` accepts, in seconds.
pub const MAX_TIMEOUT_SECS: u64 = 1800;

/// The environment variable that names the `claude` program.
pub const CLAUDE_BIN_VAR: &str = "SCAND_CLAUDE_BIN";

/// Where `lmstudio:<model>` sends requests.
pub const LMSTUDIO_BASE_URL: &str = "http://127.0.0.1:1234/v1";

/// What a reader is asked to do with a page image.
pub const INSTRUCTION: &str = "Transcribe all printed text on this page exactly as printed, \
one output line per printed line, in reading order. Correct nothing: keep misspellings, odd \
punctuation and numbers as they are printed. Reply with only the transcription.";

/// The prompt for a model that wants a bare task word instead of an
/// instruction (`PaddleOCR-VL`).
pub const PADDLEOCR_PROMPT: &str = "OCR:";

/// The prompt `OvisOCR2` documents, used verbatim for a model whose id
/// contains `ovisocr`.
///
/// Source: the inference example on <https://huggingface.co/ATH-MaaS/OvisOCR2>
/// (the same text is on the `tokimoa/ovisocr2-mlx-8bit` card). The example
/// starts the string with a newline, which only separates it from the image
/// placeholder in a raw prompt; a chat request carries the image as its own
/// part, so the text starts at "Extract". The model answers in Markdown with
/// HTML tables and `<img>` placeholders; [`sanitise`](sanitise::sanitise)
/// removes the markup before the reading is aligned.
pub const OVISOCR2_PROMPT: &str = r#"Extract all readable content from the image in natural human reading order and output the result as a single Markdown document. For charts or images, represent them using an HTML image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. Transcribe all other text as standard Markdown. Preserve the original text without translation or paraphrasing."#;

/// The largest image `PaddleOCR-VL` takes without downsizing it, in pixels:
/// 1280 x 28 x 28 (its documentation). A block crop above this is scaled
/// down by the server.
pub const PADDLEOCR_MAX_PIXELS: u64 = 1280 * 28 * 28;

/// What a reader reads in one call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// The whole page image, one call per page; the reading covers the whole
    /// page.
    Page,
    /// A crop of one layout block, one call per block; the reading covers
    /// that block's words only.
    Block,
}

impl Scope {
    /// The scope a model reads by default: `block` for a model whose id
    /// contains `paddleocr` (it is documented to read one cropped region per
    /// call), `page` for every other.
    #[must_use]
    pub fn default_for_model(model: &str) -> Self {
        if model.to_ascii_lowercase().contains("paddleocr") {
            Self::Block
        } else {
            Self::Page
        }
    }

    /// The scope prefix of a spec (`page=` or `block=`) and the rest of the
    /// spec; `None` for the scope if there is no prefix.
    fn split_prefix(spec: &str) -> (Option<Self>, &str) {
        if let Some(rest) = spec.strip_prefix("page=") {
            (Some(Self::Page), rest)
        } else if let Some(rest) = spec.strip_prefix("block=") {
            (Some(Self::Block), rest)
        } else {
            (None, spec)
        }
    }
}

impl fmt::Display for Scope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Page => "page",
            Self::Block => "block",
        })
    }
}

/// One image of a [`MultiRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImagePart<'a> {
    /// The encoded image.
    pub bytes: &'a [u8],
    /// Its MIME type, such as `image/png`.
    pub media_type: &'a str,
}

/// One request that holds several images and one text, for a model that is
/// asked a question about them (the dispute tiebreaker; see
/// [`tiebreak`](crate::tiebreak)). The fixed instructions go in the system
/// role; the images come first, in order, then the text, in one user message.
/// Text copied from a document therefore never shares a role with the
/// instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiRequest<'a> {
    /// The fixed instructions, sent as the system prompt (the Claude CLI's
    /// `--system-prompt`, an `OpenAI` `system` message). Empty: the reader's
    /// own default, and for an `OpenAI` reader no system message.
    pub system: &'a str,
    /// The images, in the order the text refers to them.
    pub images: &'a [ImagePart<'a>],
    /// The question, with the data it is about (the user message's text).
    pub text: &'a str,
}

/// A model that transcribes one page image.
pub trait Reader: Send + Sync {
    /// The spec-like label used in reports, such as `claude:haiku`.
    fn name(&self) -> &str;

    /// What one call reads: the whole page, or one block's crop. The default
    /// is [`Scope::Page`].
    fn scope(&self) -> Scope {
        Scope::Page
    }

    /// What makes this reader the same voice as another: two readers with
    /// equal identities are one reader listed twice. The default is the
    /// [`name`](Self::name).
    fn identity(&self) -> String {
        self.name().to_owned()
    }

    /// Transcribe the image (`media_type` is its MIME type, such as
    /// `image/jpeg`) into plain text.
    ///
    /// # Errors
    /// See [`ReadError`]. An error is final for this call; the caller does not
    /// retry.
    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError>;

    /// Answer one question about several images: one user message with the
    /// images, then the text. The same timeout, size caps, truncation checks
    /// and process-group cleanup apply as for [`read`](Self::read). The
    /// default refuses, for a reader that takes one image per call.
    ///
    /// # Errors
    /// See [`ReadError`]; an error is final for this call.
    fn ask(&self, request: &MultiRequest<'_>) -> Result<String, ReadError> {
        let _ = request;
        Err(ReadError::Protocol(
            "this reader takes one image per call".to_owned(),
        ))
    }
}

/// Why a reader gave no text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadError {
    /// The command could not be started.
    Spawn(String),
    /// The call did not finish in time; a child process was killed.
    Timeout(Duration),
    /// The command ran but did not give a usable answer (an error result, or
    /// output that ended without one).
    Protocol(String),
    /// The server answered with a status other than 200.
    Http {
        /// The status code.
        status: u16,
        /// The start of the response body.
        body: String,
    },
    /// The server could not be reached or the connection failed.
    Transport(String),
    /// The server's reply was not what the interface specifies.
    Malformed(String),
    /// The reader panicked (a bug in it); the pipeline caught it.
    Panicked,
    /// The image for the call could not be made (a block crop that could not
    /// be cut); no call was sent.
    Image(String),
    /// The server stopped before the model finished (`finish_reason` other
    /// than `stop`, such as `length`): the text is cut off, so none of it is
    /// used.
    Truncated(String),
    /// The reply is larger than the reader accepts, in bytes.
    TooLarge(u64),
}

/// Safe to print anywhere: the kind of failure and facts that are not
/// document text (a status code, a limit, a timeout). The raw detail, which
/// can hold the model's text, an error body or a CLI diagnostic, is in
/// [`ReadError::reveal`].
impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Image(_) => f.write_str("no image to send (a block crop could not be made)"),
            Self::Spawn(_) => f.write_str("cannot start the command"),
            Self::Timeout(d) => write!(f, "timed out after {:.0} s", d.as_secs_f64()),
            Self::Protocol(_) => f.write_str("the command gave no usable answer"),
            Self::Http { status, .. } => write!(f, "HTTP status {status}"),
            Self::Transport(_) => f.write_str("connection failed"),
            Self::Malformed(_) => f.write_str("malformed reply"),
            Self::Panicked => f.write_str("the reader panicked"),
            Self::Truncated(_) => f.write_str("the reply was cut off before the model finished"),
            Self::TooLarge(limit) => write!(f, "the reply is larger than {limit} bytes"),
        }
    }
}

/// The text-revealing form of a [`ReadError`]: its kind and its raw detail.
/// Print it only when the user asked to see document text.
#[derive(Debug, Clone, Copy)]
pub struct Revealed<'a>(&'a ReadError);

impl fmt::Display for Revealed<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            ReadError::Image(m) => write!(f, "no image to send: {m}"),
            ReadError::Spawn(m) => write!(f, "cannot start the command: {m}"),
            ReadError::Protocol(m) => write!(f, "{m}"),
            ReadError::Http { status, body } => write!(f, "HTTP status {status}: {body}"),
            ReadError::Transport(m) => write!(f, "connection failed: {m}"),
            ReadError::Malformed(m) => write!(f, "malformed reply: {m}"),
            ReadError::Truncated(reason) => write!(f, "the reply was cut off ({reason})"),
            ReadError::Timeout(_) | ReadError::Panicked | ReadError::TooLarge(_) => {
                write!(f, "{}", self.0)
            }
        }
    }
}

impl ReadError {
    /// This error with its raw detail (see [`Revealed`]).
    #[must_use]
    pub fn reveal(&self) -> Revealed<'_> {
        Revealed(self)
    }
}

impl Error for ReadError {}

/// Why a reader spec could not be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecError {
    /// Not `claude:`, `openai:` or `lmstudio:`.
    Unknown(String),
    /// The model (or, for `openai:`, the `#<model>` part) is missing.
    MissingModel(String),
    /// An `openai:` base URL that is not plain `http://`.
    NotHttp(String),
    /// An `openai:` base URL that breaks the URL rules of
    /// [`endpoint::Endpoint::parse`].
    BadUrl(EndpointError),
    /// An `openai:` base URL whose host is not this machine, and remote
    /// readers were not allowed. Holds the host.
    Remote(String),
    /// Two readers are the same reader ([`ReaderSpec::identity`]); holds the
    /// two labels.
    Duplicate(String, String),
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(spec) => write!(
                f,
                "unknown reader {spec:?} (use claude:<model>, openai:<base-url>#<model> or lmstudio:<model>)"
            ),
            Self::MissingModel(_) => write!(f, "the reader names no model"),
            Self::NotHttp(_) => write!(
                f,
                "only plain http:// base URLs are supported (a local server)"
            ),
            Self::BadUrl(e) => write!(f, "{e}"),
            Self::Remote(host) => write!(
                f,
                "host {host:?} is not this machine, so page images would leave the Mac; \
                 add --allow-remote-readers to send them there"
            ),
            Self::Duplicate(first, second) => write!(
                f,
                "{second} is the same reader as {first}: listing it twice would count one reader's answer as two votes"
            ),
        }
    }
}

impl Error for SpecError {}

/// How a reader spec is turned into a reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecOptions {
    /// The deadline of one call (both backends).
    pub timeout: Duration,
    /// Whether an `openai:` host other than this machine is allowed.
    pub allow_remote: bool,
}

impl Default for SpecOptions {
    fn default() -> Self {
        Self {
            timeout: DEFAULT_TIMEOUT,
            allow_remote: false,
        }
    }
}

/// Which model service a spec names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Backend {
    /// The Claude Code CLI with this model.
    Claude {
        /// The model id.
        model: String,
    },
    /// An OpenAI-compatible server.
    OpenAi {
        /// Where it is.
        endpoint: Endpoint,
        /// The model id sent in the request.
        model: String,
        /// How the spec was written: `lmstudio` for `lmstudio:<model>`,
        /// `openai` otherwise. The report label follows it.
        written_as: Written,
    },
}

/// How an OpenAI-compatible spec was written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Written {
    /// `lmstudio:<model>`.
    LmStudio,
    /// `openai:<base-url>#<model>`.
    OpenAi,
}

/// A reader spec, parsed and checked, not yet built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReaderSpec {
    /// The service and model.
    pub backend: Backend,
    /// What one call reads.
    pub scope: Scope,
    /// The deadline of one call.
    pub timeout: Duration,
}

impl ReaderSpec {
    /// The label used in reports: `claude:<model>`, `lmstudio:<model>`, or
    /// `openai:<base-url>#<model>`.
    #[must_use]
    pub fn label(&self) -> String {
        match &self.backend {
            Backend::Claude { model } => format!("claude:{model}"),
            Backend::OpenAi {
                model,
                written_as: Written::LmStudio,
                ..
            } => format!("lmstudio:{model}"),
            Backend::OpenAi {
                endpoint, model, ..
            } => format!("openai:{endpoint}#{model}"),
        }
    }

    /// What makes two specs the same reader: the backend, the server (host,
    /// port and path, with `localhost` equal to `127.0.0.1` and no port equal
    /// to port 80) and the model. `lmstudio:X` equals
    /// `openai:http://127.0.0.1:1234/v1#X`. Scope and timeout do not count.
    #[must_use]
    pub fn identity(&self) -> String {
        match &self.backend {
            Backend::Claude { model } => format!("claude:{model}"),
            Backend::OpenAi {
                endpoint, model, ..
            } => format!("openai:{}#{model}", endpoint.identity()),
        }
    }

    /// The reader this spec describes. The Claude program is `claude`, or
    /// `$SCAND_CLAUDE_BIN`.
    #[must_use]
    pub fn build(&self) -> Box<dyn Reader> {
        match &self.backend {
            Backend::Claude { model } => {
                let program = program_from_env(std::env::var_os(CLAUDE_BIN_VAR));
                Box::new(
                    claude::ClaudeReader::new(model.clone(), program)
                        .with_scope(self.scope)
                        .with_timeout(self.timeout),
                )
            }
            Backend::OpenAi {
                endpoint, model, ..
            } => Box::new(
                openai::OpenAiReader::new(endpoint.clone(), model.clone())
                    .with_name(self.label())
                    .with_scope(self.scope)
                    .with_timeout(self.timeout),
            ),
        }
    }
}

/// The endpoint `lmstudio:<model>` talks to ([`LMSTUDIO_BASE_URL`]).
fn lmstudio_endpoint() -> Endpoint {
    Endpoint {
        host: "127.0.0.1".to_owned(),
        port: Some(1234),
        segments: vec!["v1".to_owned()],
    }
}

/// Build a reader from its spec (see the module docs).
///
/// A leading `page=` or `block=` sets the reader's [`Scope`]; without one the
/// scope is [`Scope::default_for_model`] of the model. The reader's label does
/// not change.
///
/// # Errors
/// [`SpecError`] for an unknown kind, a missing model, a base URL that is not
/// acceptable, or a host that is not this machine.
pub fn from_spec(spec: &str) -> Result<Box<dyn Reader>, SpecError> {
    from_spec_with(spec, &SpecOptions::default())
}

/// [`from_spec`] with other [`SpecOptions`].
///
/// # Errors
/// As [`parse_spec`].
pub fn from_spec_with(spec: &str, options: &SpecOptions) -> Result<Box<dyn Reader>, SpecError> {
    parse_spec(spec, options).map(|s| s.build())
}

/// Parse and check a spec without building the reader or connecting to
/// anything. See the module docs for the rules.
///
/// # Errors
/// [`SpecError::Unknown`] for an unknown kind or scope prefix,
/// [`SpecError::MissingModel`], [`SpecError::NotHttp`] and
/// [`SpecError::BadUrl`] for an `openai:` base URL the rules refuse, and
/// [`SpecError::Remote`] for a host other than this machine unless
/// [`SpecOptions::allow_remote`].
pub fn parse_spec(spec: &str, options: &SpecOptions) -> Result<ReaderSpec, SpecError> {
    let (explicit, plain) = Scope::split_prefix(spec);
    let model_of = |rest: &str| {
        if rest.is_empty() {
            Err(SpecError::MissingModel(spec.to_owned()))
        } else {
            Ok(rest.to_owned())
        }
    };
    let (backend, model) = if let Some(model) = plain.strip_prefix("claude:") {
        let model = model_of(model)?;
        (
            Backend::Claude {
                model: model.clone(),
            },
            model,
        )
    } else if let Some(model) = plain.strip_prefix("lmstudio:") {
        let model = model_of(model)?;
        (
            Backend::OpenAi {
                endpoint: lmstudio_endpoint(),
                model: model.clone(),
                written_as: Written::LmStudio,
            },
            model,
        )
    } else if let Some(rest) = plain.strip_prefix("openai:") {
        // The first `#` ends the base URL; a model id may hold more of them.
        let (base, model) = rest
            .split_once('#')
            .ok_or_else(|| SpecError::MissingModel(spec.to_owned()))?;
        let model = model_of(model)?;
        let endpoint = Endpoint::parse(base).map_err(|e| match e {
            EndpointError::NotHttp => SpecError::NotHttp(spec.to_owned()),
            bad @ EndpointError::Bad(_) => SpecError::BadUrl(bad),
        })?;
        if !endpoint.is_loopback() && !options.allow_remote {
            return Err(SpecError::Remote(endpoint.host));
        }
        (
            Backend::OpenAi {
                endpoint,
                model: model.clone(),
                written_as: Written::OpenAi,
            },
            model,
        )
    } else {
        return Err(SpecError::Unknown(spec.to_owned()));
    };
    let scope = explicit.unwrap_or_else(|| Scope::default_for_model(&model));
    Ok(ReaderSpec {
        backend,
        scope,
        timeout: options.timeout,
    })
}

/// Check that no two specs are the same reader ([`ReaderSpec::identity`]).
///
/// # Errors
/// [`SpecError::Duplicate`] naming the first repeated pair.
pub fn distinct(specs: &[ReaderSpec]) -> Result<(), SpecError> {
    for (i, later) in specs.iter().enumerate() {
        let identity = later.identity();
        if let Some(first) = specs[..i].iter().find(|s| s.identity() == identity) {
            return Err(SpecError::Duplicate(first.label(), later.label()));
        }
    }
    Ok(())
}

/// The program for the Claude reader: `value` of [`CLAUDE_BIN_VAR`] if it is
/// set and not empty, else `claude`.
#[must_use]
pub fn program_from_env(value: Option<OsString>) -> OsString {
    value
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| OsString::from("claude"))
}

/// The text part of a request to `model`: the bare `OCR:` for a model whose
/// id contains `paddleocr`, the documented [`OVISOCR2_PROMPT`] for one that
/// contains `ovisocr`, the [`INSTRUCTION`] otherwise (ids compared without
/// regard to case).
#[must_use]
pub fn prompt_for(model: &str) -> &'static str {
    let model = model.to_ascii_lowercase();
    if model.contains("paddleocr") {
        PADDLEOCR_PROMPT
    } else if model.contains("ovisocr") {
        OVISOCR2_PROMPT
    } else {
        INSTRUCTION
    }
}

/// The one deadline of a call, started before the request body is built so
/// that serialising a large request (base64 of many images) counts against
/// the call's time like everything else.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Deadline {
    started: Instant,
    timeout: Duration,
}

impl Deadline {
    /// A deadline `timeout` from now.
    pub(crate) fn start(timeout: Duration) -> Self {
        Self {
            started: Instant::now(),
            timeout,
        }
    }

    /// The time left.
    ///
    /// # Errors
    /// [`ReadError::Timeout`] if none is left: the caller neither spawns nor
    /// sends.
    pub(crate) fn remaining(&self) -> Result<Duration, ReadError> {
        self.timeout
            .checked_sub(self.started.elapsed())
            .filter(|left| !left.is_zero())
            .ok_or(ReadError::Timeout(self.timeout))
    }

    /// The moment the deadline falls.
    pub(crate) fn at(&self) -> Instant {
        self.started + self.timeout
    }
}

/// The MIME type of an encoded image, from its first bytes: `image/png` for a
/// PNG, `image/jpeg` for anything else (the scanner's format).
#[must_use]
pub fn media_type(image: &[u8]) -> &'static str {
    if image.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else {
        "image/jpeg"
    }
}

#[cfg(test)]
mod tests;
