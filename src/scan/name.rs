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
//! * otherwise, with `--name-model`, the model's sender and title are the
//!   description, `<Sender> - <Title>`, or `<Title>` without a sender (see
//!   [`crate::namegen`]; the job asks it, not this module);
//! * otherwise whatever the [`NameSuggester`] extension point returns for the
//!   first page's text (today [`NoSuggestion`], which returns nothing), as the
//!   description;
//! * otherwise there is no description and the file is `YYYY-MM-DD Scan.pdf`.
//!
//! A document built from the sides scanned before a failure gets
//! [`INCOMPLETE_SUFFIX`] after its name. The file is `NAME.pdf`; the publish
//! step puts `-1`, `-2`, ... between the name (the incomplete suffix
//! included) and `.pdf` if the name is taken (`NAME (incomplete)-1.pdf`):
//! see [`file_name`].
//!
//! # The length of a described name
//!
//! A file name with a description has at most [`MAX_DESCRIBED_CHARS`]
//! characters, every suffix and `.pdf` included; the date and `Scan of` are
//! never shortened. The title matters more than the sender, so when the
//! whole does not fit ([`fit`]) the sender gives way first: it is shortened
//! by [`sender::shorten`] to the characters left beside the title, or
//! dropped with its separator when too little of it would be left. Only a
//! title that does not fit alone is cut ([`title::cut`]: at a word boundary,
//! without a dangling connecting word), and then the name has no sender. The
//! namer keeps a title within [`DESCRIPTION_CHARS`]; what it cannot know is
//! the suffix, which [`file_name`] makes room for this way. The name also
//! stays within [`MAX_FILE_NAME_BYTES`], the file system's limit.
//!
//! [`sender::shorten`]: crate::namegen::sender::shorten
//! [`title::cut`]: crate::namegen::title::cut

use std::fmt;

use chrono::{DateTime, FixedOffset, Local};

use crate::namegen::{sender, title};
use crate::spool::{NameSource, RecordedName};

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

/// What comes before a description: `YYYY-MM-DD Scan of ` (ASCII, so its
/// characters are its bytes).
const DESCRIBED_PREFIX: usize = DATE_BYTES + SCAN_OF.len() + 1;

/// The most characters of a file name with a description, `YYYY-MM-DD Scan
/// of ` (19), the description, the incomplete suffix and number if any, and
/// `.pdf` (4) together: 103. That is the longest model-named file name
/// before the sender became its own part (a title of at most 80 characters
/// after the prefix), so no name grows longer, and it now holds every suffix
/// as well. Every other limit of a described name is derived from it.
pub const MAX_DESCRIBED_CHARS: usize = 103;

/// The most characters of the description (`<Sender> - <Title>`, or the
/// title alone) in a file name with no suffix: 80. The namer keeps a title
/// within this ([`crate::namegen::title::MAX_CHARS`]).
pub const DESCRIPTION_CHARS: usize = MAX_DESCRIBED_CHARS - DESCRIBED_PREFIX - EXTENSION.len();

/// Between the sender and the title.
pub const SEPARATOR: &str = " - ";

/// What became of the sender when a description was fitted ([`fit`]):
/// counts only, never text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SenderFit {
    /// There was no sender.
    None,
    /// Kept whole, at this many characters.
    Kept(usize),
    /// Shortened from the first count of characters to the second.
    Shortened(usize, usize),
    /// Dropped with its separator (it had this many characters): too little
    /// of it would have been left, or the title alone did not fit.
    Dropped(usize),
}

/// A description fitted to a number of characters ([`fit`]): the text, and
/// what happened to its parts. `Debug` shows counts only.
#[derive(Clone, PartialEq, Eq)]
pub struct Fitted {
    /// `<Sender> - <Title>` or `<Title>`.
    pub text: String,
    /// What became of the sender.
    pub sender: SenderFit,
    /// The title's characters before fitting.
    pub title_before: usize,
    /// The title's characters in the text.
    pub title_after: usize,
}

impl fmt::Debug for Fitted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fitted")
            .field("text_chars", &self.text.chars().count())
            .field("sender", &self.sender)
            .field("title_before", &self.title_before)
            .field("title_after", &self.title_after)
            .finish()
    }
}

/// The counts of a fit, for the job's `name:` line: what became of the
/// sender and the title's length (`sender: shortened, 52 to 21 characters;
/// title: 58 characters`). Never text.
impl fmt::Display for Fitted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.sender {
            SenderFit::None => f.write_str("sender: none")?,
            SenderFit::Kept(chars) => write!(f, "sender: kept, {chars} characters")?,
            SenderFit::Shortened(before, after) => {
                write!(f, "sender: shortened, {before} to {after} characters")?;
            }
            SenderFit::Dropped(chars) => write!(f, "sender: dropped, {chars} characters")?,
        }
        if self.title_before == self.title_after {
            write!(f, "; title: {} characters", self.title_after)
        } else {
            write!(
                f,
                "; title: cut, {} to {} characters",
                self.title_before, self.title_after
            )
        }
    }
}

/// `sender` and `title` as one description of at most `room` characters
/// and `bytes` bytes: `<Sender> - <Title>`, or `<Title>`.
///
/// The title is kept whole when it fits `room` alone; the sender then gets
/// the characters left beside it and the separator, and is kept, shortened
/// ([`sender::shorten`]) or dropped. A title that does not fit alone is cut
/// at a word boundary ([`title::cut`]), and the description has no sender.
/// Should the result pass `bytes` (multi-byte characters), the sender is
/// dropped and the title cut to the bytes as [`fit_description`] cuts.
#[must_use]
pub fn fit(sender: Option<&str>, title: &str, room: usize, bytes: usize) -> Fitted {
    let title_before = title.chars().count();
    let sender_chars = sender.map(|s| s.chars().count());
    let mut fitted = if title_before <= room {
        let left = room.saturating_sub(title_before + SEPARATOR.len());
        match sender.map(|s| (s, sender::shorten(s, left))) {
            None => Fitted {
                text: title.to_owned(),
                sender: SenderFit::None,
                title_before,
                title_after: title_before,
            },
            Some((whole, Some(short))) => {
                let after = short.chars().count();
                Fitted {
                    text: format!("{short}{SEPARATOR}{title}"),
                    sender: if short == whole {
                        SenderFit::Kept(after)
                    } else {
                        SenderFit::Shortened(whole.chars().count(), after)
                    },
                    title_before,
                    title_after: title_before,
                }
            }
            Some((whole, None)) => Fitted {
                text: title.to_owned(),
                sender: SenderFit::Dropped(whole.chars().count()),
                title_before,
                title_after: title_before,
            },
        }
    } else {
        let cut = title::cut(title, room);
        Fitted {
            title_after: cut.chars().count(),
            text: cut,
            sender: sender_chars.map_or(SenderFit::None, SenderFit::Dropped),
            title_before,
        }
    };
    if fitted.text.len() > bytes {
        let title_part = match fitted.sender {
            SenderFit::Kept(_) | SenderFit::Shortened(..) => title,
            SenderFit::None | SenderFit::Dropped(_) => fitted.text.as_str(),
        };
        let cut = fit_description(title_part, bytes);
        fitted.sender = sender_chars.map_or(SenderFit::None, SenderFit::Dropped);
        fitted.title_after = cut.chars().count();
        fitted.text = cut;
    }
    fitted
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

/// The description of a model-named document (`name.base` the title,
/// `name.sender` the sender) fitted for a file name that ends in `suffix`
/// (the incomplete suffix and number, as [`file_name`] adds them) and
/// `.pdf`: see [`fit`].
#[must_use]
pub fn fit_for(name: &RecordedName, suffix: &str) -> Fitted {
    fit(
        name.sender.as_deref(),
        &name.base,
        DESCRIPTION_CHARS.saturating_sub(suffix.chars().count()),
        MAX_FILE_NAME_BYTES - DESCRIBED_PREFIX - suffix.len() - EXTENSION.len(),
    )
}

/// The document's base name for `name` scanned at `scan_time`, in a file
/// name that ends in `suffix` (the incomplete suffix and number, as
/// [`file_name`] adds them) and `.pdf`:
///
/// * [`NameSource::Explicit`]: `name.base`, as given;
/// * [`NameSource::Model`]: `YYYY-MM-DD Scan of <description>`, the
///   description fitted to [`MAX_DESCRIBED_CHARS`] with the suffix
///   ([`fit_for`]);
/// * [`NameSource::Default`]: `YYYY-MM-DD Scan`.
#[must_use]
pub fn base_name(name: &RecordedName, scan_time: DateTime<FixedOffset>, suffix: &str) -> String {
    match name.source {
        NameSource::Explicit => name.base.clone(),
        NameSource::Model => {
            let fitted = fit_for(name, suffix);
            if fitted.text.is_empty() {
                format!("{} {PLAIN}", date_of(scan_time))
            } else {
                format!("{} {SCAN_OF} {}", date_of(scan_time), fitted.text)
            }
        }
        NameSource::Default => format!("{} {PLAIN}", date_of(scan_time)),
    }
}

/// What follows the base name before `.pdf`: [`INCOMPLETE_SUFFIX`] for an
/// `incomplete` document, then `-<number>` for a number other than 0.
#[must_use]
pub fn suffix(incomplete: bool, number: u32) -> String {
    let incomplete = if incomplete { INCOMPLETE_SUFFIX } else { "" };
    if number > 0 {
        format!("{incomplete}-{number}")
    } else {
        incomplete.to_owned()
    }
}

/// The file name of the document `name` scanned at `scan_time`: its base
/// name ([`base_name`]), [`INCOMPLETE_SUFFIX`] if `incomplete`, `-<number>`
/// for a `number` other than 0 (the publish step's try when the name is
/// taken), and `.pdf`. A model-named document's name stays within
/// [`MAX_DESCRIBED_CHARS`] with its suffix: the sender gives way to the
/// suffix first, then the title's tail ([`fit`]).
#[must_use]
pub fn file_name(
    name: &RecordedName,
    scan_time: DateTime<FixedOffset>,
    incomplete: bool,
    number: u32,
) -> String {
    let suffix = suffix(incomplete, number);
    format!("{}{suffix}{EXTENSION}", base_name(name, scan_time, &suffix))
}

/// The document's title inside the PDF (and in its XMP): the description
/// alone, no date, not shortened (`<Sender> - <Title>`, or the title);
/// [`PLAIN`] when there is none; the given name for
/// [`NameSource::Explicit`].
#[must_use]
pub fn title_of(name: &RecordedName) -> String {
    match (name.source, &name.sender) {
        (NameSource::Model, Some(sender)) => format!("{sender}{SEPARATOR}{}", name.base),
        (NameSource::Explicit | NameSource::Model, _) => name.base.clone(),
        (NameSource::Default, _) => PLAIN.to_owned(),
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

/// The file name for a base name: `NAME.pdf`, or `NAME (incomplete).pdf`.
#[must_use]
pub fn pdf_file_name(base: &str, incomplete: bool) -> String {
    format!("{base}{}{EXTENSION}", suffix(incomplete, 0))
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
