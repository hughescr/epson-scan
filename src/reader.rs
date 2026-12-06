//! Readers: language models that transcribe a page image blind.
//!
//! A [`Reader`] gets the bytes of one page image and returns the page's text
//! as plain text, or an error. It never sees Apple Vision's text (see
//! [`correct`](crate::correct): blind readings are the point). Readers are
//! `Send + Sync` and are called from a bounded pool of threads (see
//! [`pipeline`](crate::pipeline)); a reader that fails costs its own reading
//! of that page and nothing else.
//!
//! Two implementations, chosen by a spec string ([`from_spec`]):
//!
//! | Spec | Reader |
//! |---|---|
//! | `claude:<model>` | [`claude::ClaudeReader`]: one Claude Code CLI process per call. The program is `claude`, or `$SCAND_CLAUDE_BIN` |
//! | `openai:<base-url>#<model>` | [`openai::OpenAiReader`]: `POST <base-url>/chat/completions`, plain HTTP only |
//! | `lmstudio:<model>` | the same, at `http://127.0.0.1:1234/v1` |
//!
//! Whatever a reader returns is cleaned by [`sanitise::sanitise`] before it is
//! aligned to Vision's words; the readers return the model's text as it came.
//!
//! # Privacy
//!
//! The whole page image goes to the model behind each configured reader and
//! nowhere else. The HTTP client does not use proxy environment variables, so
//! a local server stays local.

pub mod claude;
pub mod openai;
pub mod sanitise;

use std::error::Error;
use std::ffi::OsString;
use std::fmt;
use std::time::Duration;

/// How long one call may take before it is abandoned. Default for both
/// readers.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);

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

/// A model that transcribes one page image.
pub trait Reader: Send + Sync {
    /// The spec-like label used in reports, such as `claude:haiku`.
    fn name(&self) -> &str;

    /// Transcribe the image (`media_type` is its MIME type, such as
    /// `image/jpeg`) into plain text.
    ///
    /// # Errors
    /// See [`ReadError`]. An error is final for this call; the caller does not
    /// retry.
    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError>;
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
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn(m) => write!(f, "cannot start the command: {m}"),
            Self::Timeout(d) => write!(f, "timed out after {:.0} s", d.as_secs_f64()),
            Self::Protocol(m) => write!(f, "{m}"),
            Self::Http { status, body } => write!(f, "HTTP status {status}: {body}"),
            Self::Transport(m) => write!(f, "connection failed: {m}"),
            Self::Malformed(m) => write!(f, "malformed reply: {m}"),
            Self::Panicked => f.write_str("the reader panicked"),
        }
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
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(spec) => write!(
                f,
                "unknown reader {spec:?} (use claude:<model>, openai:<base-url>#<model> or lmstudio:<model>)"
            ),
            Self::MissingModel(spec) => write!(f, "reader {spec:?} names no model"),
            Self::NotHttp(spec) => write!(
                f,
                "reader {spec:?}: only plain http:// base URLs are supported (a local server)"
            ),
        }
    }
}

impl Error for SpecError {}

/// Build a reader from its spec (see the module docs).
///
/// # Errors
/// [`SpecError`] for an unknown kind, a missing model, or a base URL that is
/// not plain `http://`.
pub fn from_spec(spec: &str) -> Result<Box<dyn Reader>, SpecError> {
    let model_of = |rest: &str| {
        if rest.is_empty() {
            Err(SpecError::MissingModel(spec.to_owned()))
        } else {
            Ok(rest.to_owned())
        }
    };
    if let Some(model) = spec.strip_prefix("claude:") {
        let program = program_from_env(std::env::var_os(CLAUDE_BIN_VAR));
        Ok(Box::new(claude::ClaudeReader::new(
            model_of(model)?,
            program,
        )))
    } else if let Some(model) = spec.strip_prefix("lmstudio:") {
        let model = model_of(model)?;
        let label = format!("lmstudio:{model}");
        Ok(Box::new(
            openai::OpenAiReader::new(LMSTUDIO_BASE_URL, model).with_name(label),
        ))
    } else if let Some(rest) = spec.strip_prefix("openai:") {
        let (base, model) = rest
            .rsplit_once('#')
            .ok_or_else(|| SpecError::MissingModel(spec.to_owned()))?;
        if !base.starts_with("http://") || base.len() == "http://".len() {
            return Err(SpecError::NotHttp(spec.to_owned()));
        }
        Ok(Box::new(openai::OpenAiReader::new(base, model_of(model)?)))
    } else {
        Err(SpecError::Unknown(spec.to_owned()))
    }
}

/// The program for the Claude reader: `value` of [`CLAUDE_BIN_VAR`] if it is
/// set and not empty, else `claude`.
#[must_use]
pub fn program_from_env(value: Option<OsString>) -> OsString {
    value
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| OsString::from("claude"))
}

/// The text part of a request to `model`: the bare `OCR:` for a `PaddleOCR`
/// model, the [`INSTRUCTION`] otherwise.
#[must_use]
pub fn prompt_for(model: &str) -> &'static str {
    if model.to_ascii_lowercase().contains("paddleocr") {
        PADDLEOCR_PROMPT
    } else {
        INSTRUCTION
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
