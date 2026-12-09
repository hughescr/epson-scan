//! The published document's name.
//!
//! The file is `YYYY-MM-DD Scan of <description>.pdf`, the date being the
//! local calendar day of the job's scan time (the job's start; for a job
//! recovered after a restart, the original start, which the manifest keeps).
//! Where the document's base name comes from, in order:
//!
//! * for a job that already recorded its name in the manifest
//!   ([`crate::spool::Spool::set_name`]), exactly that;
//! * otherwise `--name NAME` if given (validated, see [`validate_name`]); it
//!   is used as given, with no date;
//! * otherwise, with `--name-model`, the model's title is the description
//!   (see [`crate::namegen`]; the job asks it, not this module);
//! * otherwise whatever the [`NameSuggester`] extension point returns for the
//!   first page's text (today [`NoSuggestion`], which returns nothing), as the
//!   description;
//! * otherwise there is no description and the file is `YYYY-MM-DD Scan.pdf`.
//!
//! A document built from the sides scanned before a failure gets
//! [`INCOMPLETE_SUFFIX`] after its name. The file is `NAME.pdf`; the publish
//! step puts `-1`, `-2`, ... between the name (the incomplete suffix
//! included) and `.pdf` if the name is taken (`NAME (incomplete)-1.pdf`).
//!
//! The whole file name stays within [`MAX_FILE_NAME_BYTES`] with every suffix
//! the publish step may add: a long description is shortened at a word
//! boundary ([`fit_description`]); the date and `Scan of` never are.

use std::fmt;

use chrono::{DateTime, FixedOffset, Local};

use crate::spool::NameSource;

/// Appended to the name of a document built from a failed scan's sides.
pub const INCOMPLETE_SUFFIX: &str = " (incomplete)";

/// The words between the date and the description.
pub const SCAN_OF: &str = "Scan of";

/// What the title of a document without a description is, and the word of
/// its file name after the date.
pub const PLAIN: &str = "Scan";

/// The longest `--name`, in bytes. The file system allows 255 bytes in a
/// name; this leaves room for the incomplete suffix, `-9999` and `.pdf`.
pub const MAX_NAME_BYTES: usize = 200;

/// The longest file name, in bytes (the file system's limit).
pub const MAX_FILE_NAME_BYTES: usize = 255;

/// The most a numbered name adds before the extension: `-9999`
/// ([`crate::publish::MAX_NUMBERED`] names, the first one unnumbered).
const NUMBER_BYTES: usize = 5;

/// The extension every document has.
const EXTENSION: &str = ".pdf";

/// The current time in the system's time zone.
#[must_use]
pub fn local_now() -> DateTime<FixedOffset> {
    Local::now().fixed_offset()
}

/// `YYYY-MM-DD`, the calendar day of `scan_time` in its own offset (pass
/// local time).
#[must_use]
pub fn date_of(scan_time: DateTime<FixedOffset>) -> String {
    scan_time.format("%Y-%m-%d").to_string()
}

/// The file name's own prefix, `YYYY-MM-DD `.
const DATE_BYTES: usize = "YYYY-MM-DD ".len();

/// The most bytes a description may have in a file name that carries the date,
/// [`SCAN_OF`], the incomplete suffix, a number and the extension.
#[must_use]
pub const fn description_budget() -> usize {
    MAX_FILE_NAME_BYTES
        - DATE_BYTES
        - SCAN_OF.len()
        - 1
        - INCOMPLETE_SUFFIX.len()
        - NUMBER_BYTES
        - EXTENSION.len()
}

/// `description` shortened to at most `budget` bytes at a word boundary: the
/// last whole words that fit (trailing spaces and dots dropped). A single word
/// longer than the budget is cut at a character boundary.
#[must_use]
pub fn fit_description(description: &str, budget: usize) -> String {
    if description.len() <= budget {
        return description.to_owned();
    }
    let mut cut = budget;
    while !description.is_char_boundary(cut) {
        cut -= 1;
    }
    let head = &description[..cut];
    // Whole words only: the cut must fall on a space, or just before one.
    let whole = if description[cut..].starts_with(char::is_whitespace) {
        head
    } else {
        head.rsplit_once(char::is_whitespace)
            .map_or(head, |(words, _)| words)
    };
    whole.trim_end_matches([' ', '.']).to_owned()
}

/// The document's base name (no incomplete suffix, no number, no extension)
/// for `text` of `source` scanned at `scan_time`:
///
/// * [`NameSource::Explicit`]: `text`, as given;
/// * [`NameSource::Model`]: `YYYY-MM-DD Scan of <text>`, `text` shortened if
///   the file name would be too long;
/// * [`NameSource::Default`]: `YYYY-MM-DD Scan`.
#[must_use]
pub fn base_name(source: NameSource, text: &str, scan_time: DateTime<FixedOffset>) -> String {
    match source {
        NameSource::Explicit => text.to_owned(),
        NameSource::Model => {
            let fitted = fit_description(text, description_budget());
            if fitted.is_empty() {
                format!("{} {PLAIN}", date_of(scan_time))
            } else {
                format!("{} {SCAN_OF} {fitted}", date_of(scan_time))
            }
        }
        NameSource::Default => format!("{} {PLAIN}", date_of(scan_time)),
    }
}

/// The document's title inside the PDF (and in its XMP): the description
/// alone, no date; [`PLAIN`] when there is none; the given name for
/// [`NameSource::Explicit`].
#[must_use]
pub fn title_of(source: NameSource, text: &str) -> String {
    match source {
        NameSource::Explicit | NameSource::Model => text.to_owned(),
        NameSource::Default => PLAIN.to_owned(),
    }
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
    format!("{base}{suffix}{EXTENSION}")
}

/// **Extension point for model-generated names (a later task).** Given the
/// text of the document's first page, return a description or nothing. A
/// description that [`validate_name`] refuses is ignored and the document has
/// none. The text is document content: an implementation that sends it
/// anywhere is bound by the privacy settings of `DESIGN.md`.
pub trait NameSuggester {
    /// A description for the document, if there is one.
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

/// The suggester's description of the document, if it has a valid one.
/// `first_page_text` is called only when the suggester is asked.
#[must_use]
pub fn suggested_description(
    suggester: &dyn NameSuggester,
    first_page_text: &dyn Fn() -> String,
) -> Option<String> {
    suggester
        .suggest(&first_page_text())
        .and_then(|suggested| validate_name(&suggested).ok())
}

#[cfg(test)]
mod tests;
