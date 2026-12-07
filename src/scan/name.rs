//! The published document's name.
//!
//! * for a job that already recorded its base name in the manifest
//!   ([`crate::spool::Spool::set_name`]), exactly that name;
//! * otherwise `--name NAME` if given (validated, see [`validate_name`]);
//! * otherwise, with `--name-model`, `YYYY-MM-DD <Title>` from the model (see
//!   [`crate::namegen`]; the job asks it, not this module);
//! * otherwise whatever the [`NameSuggester`] extension point returns for the
//!   first page's text (today [`NoSuggestion`], which returns nothing);
//! * otherwise `Scan YYYY-MM-DD HH.MM.SS`, the job's start in local time. (The
//!   design's fallback, `Scan YYYY-MM-DD HHMM`, is minute-resolution; the
//!   seconds make two jobs a minute apart distinct names. A colon is never
//!   used: `DESIGN.md` "Filename" forbids `/` and `:`.)
//!
//! A document built from the sides scanned before a failure gets
//! [`INCOMPLETE_SUFFIX`] after its name. The file is `NAME.pdf`; the publish
//! step adds ` (2)`, ` (3)`, ... if the name is taken.

use std::fmt;

use chrono::{DateTime, FixedOffset, Local};

/// Appended to the name of a document built from a failed scan's sides.
pub const INCOMPLETE_SUFFIX: &str = " (incomplete)";

/// The longest `--name`, in bytes. The file system allows 255 bytes in a
/// name; this leaves room for the incomplete suffix, ` (9999)` and `.pdf`.
pub const MAX_NAME_BYTES: usize = 200;

/// The current time in the system's time zone.
#[must_use]
pub fn local_now() -> DateTime<FixedOffset> {
    Local::now().fixed_offset()
}

/// `Scan YYYY-MM-DD HH.MM.SS` for a job that started at `started` (its own
/// offset, so pass local time).
#[must_use]
pub fn default_name(started: DateTime<FixedOffset>) -> String {
    started.format("Scan %Y-%m-%d %H.%M.%S").to_string()
}

/// Why a name is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameError {
    /// Empty, or only spaces, or only `.pdf`.
    Empty,
    /// Holds `/` or `:`.
    Separator(char),
    /// Holds a control character (a newline, a tab, NUL).
    Control,
    /// Starts with a dot: it would be hidden.
    LeadingDot,
    /// Longer than [`MAX_NAME_BYTES`] bytes.
    TooLong,
}

impl fmt::Display for NameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("the name is empty"),
            Self::Separator(c) => write!(f, "the name holds {c:?}, which a file name may not"),
            Self::Control => f.write_str("the name holds a control character"),
            Self::LeadingDot => f.write_str("the name starts with a dot"),
            Self::TooLong => write!(f, "the name is longer than {MAX_NAME_BYTES} bytes"),
        }
    }
}

impl std::error::Error for NameError {}

/// Check a document name and return it ready to use: surrounding spaces are
/// trimmed and one trailing `.pdf` (any case) is dropped, because the file
/// always gets that extension.
///
/// # Errors
/// [`NameError`] for an empty name, one with `/`, `:` or a control character,
/// one that starts with a dot, or one over [`MAX_NAME_BYTES`] bytes.
pub fn validate_name(name: &str) -> Result<String, NameError> {
    let trimmed = name.trim();
    // One extension, whatever its case; `get` keeps a multi-byte character
    // at the cut from panicking.
    let without = trimmed
        .len()
        .checked_sub(4)
        .and_then(|cut| trimmed.get(cut..).map(|tail| (cut, tail)))
        .filter(|(_, tail)| tail.eq_ignore_ascii_case(".pdf"))
        .map_or(trimmed, |(cut, _)| &trimmed[..cut])
        .trim();
    if without.is_empty() {
        return Err(NameError::Empty);
    }
    for c in without.chars() {
        if c == '/' || c == ':' {
            return Err(NameError::Separator(c));
        }
        if c.is_control() {
            return Err(NameError::Control);
        }
    }
    if without.starts_with('.') {
        return Err(NameError::LeadingDot);
    }
    if without.len() > MAX_NAME_BYTES {
        return Err(NameError::TooLong);
    }
    Ok(without.to_owned())
}

/// The file name for a document: `NAME.pdf`, or `NAME (incomplete).pdf`.
#[must_use]
pub fn pdf_file_name(base: &str, incomplete: bool) -> String {
    let suffix = if incomplete { INCOMPLETE_SUFFIX } else { "" };
    format!("{base}{suffix}.pdf")
}

/// **Extension point for model-generated names (a later task).** Given the
/// text of the document's first page, return a name or nothing. A name that
/// [`validate_name`] refuses is ignored and the default name is used. The text
/// is document content: an implementation that sends it anywhere is bound by
/// the privacy settings of `DESIGN.md`.
pub trait NameSuggester {
    /// A name for the document, if there is one.
    fn suggest(&self, first_page_text: &str) -> Option<String>;
}

/// The default suggester: never suggests anything.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoSuggestion;

impl NameSuggester for NoSuggestion {
    fn suggest(&self, _first_page_text: &str) -> Option<String> {
        None
    }
}

/// The document's base name (no extension, no incomplete suffix): `explicit`
/// (already validated) if given; else the suggester's, if valid; else
/// [`default_name`]. `first_page_text` is called only when the suggester is
/// asked.
#[must_use]
pub fn choose_name(
    explicit: Option<&str>,
    suggester: &dyn NameSuggester,
    first_page_text: &dyn Fn() -> String,
    started: DateTime<FixedOffset>,
) -> String {
    if let Some(name) = explicit {
        return name.to_owned();
    }
    suggester
        .suggest(&first_page_text())
        .and_then(|suggested| validate_name(&suggested).ok())
        .unwrap_or_else(|| default_name(started))
}

#[cfg(test)]
mod tests;
