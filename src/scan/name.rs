//! The published document's name.
//!
//! The file is `YYYY-MM-DD <description>.pdf`, the date being the local
//! calendar day of the job's scan time (the job's start; for a job recovered
//! after a restart, the original start, which the manifest keeps).
//! Where the document's base name comes from, in order:
//!
//! * for a job that already recorded its name in the manifest
//!   ([`crate::spool::Spool::set_name`]), exactly that;
//! * otherwise `--name NAME` if given (validated, see [`validate_name`]); it
//!   is used as given, with no date;
//! * otherwise, with `--name-model`, the model's source and title are the
//!   description, `<Source> - <Title>`, or `<Title>` without a source (see
//!   [`crate::namegen`]; the job asks it, not this module);
//! * otherwise whatever the [`NameSuggester`] extension point returns for the
//!   first page's text (the production suggester is [`NoSuggestion`], which
//!   returns nothing), as the description;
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
//! The namer aims a description at [`DESCRIPTION_TARGET`] (30) characters,
//! short enough to read whole in a directory listing, and keeps it within
//! [`DESCRIPTION_SOFT`] (45, [`soft_room`]): a longer title is shortened to
//! it, and the source is in the name only when `<Source> - <Title>` stays
//! within it ([`crate::namegen`]); beside a generic title (`Statement`), the
//! source, without which it says little, may take the name to
//! [`DESCRIPTION_GENERIC`] (60, [`generic_room`]). Those are the namer's
//! limits. The file
//! name's own limit is wider: a file name with a description has at most
//! [`MAX_DESCRIBED_CHARS`] characters, every suffix and `.pdf` included; the
//! date is never shortened. The title matters more than the source, so when
//! the whole does not fit ([`fit`]) the source gives way first: it is
//! shortened by [`source::shorten`] to the characters left beside the title,
//! or dropped with its separator when too little of it would be left. Only a
//! title that does not fit alone is cut ([`title::cut`]: at a word boundary,
//! without a dangling connecting word), and then the name has no source. The
//! namer keeps a title within [`description_room`] (the incomplete suffix
//! taken off) and [`MAX_NAME_BYTES`]; what it cannot know is a number, which
//! [`file_name`] makes room for this way. The name also stays within
//! [`MAX_FILE_NAME_BYTES`], the file system's limit: the source gives way to
//! bytes as it gives way to characters.
//!
//! [`source::shorten`]: crate::namegen::source::shorten
//! [`title::cut`]: crate::namegen::title::cut

use std::fmt;

use chrono::{DateTime, FixedOffset, Local};

use crate::namegen::{source, title};
use crate::spool::{NameSource, RecordedName};

/// Appended to the name of a document built from a failed scan's sides.
pub const INCOMPLETE_SUFFIX: &str = " (incomplete)";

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

/// What comes before a description: the date and a space, `YYYY-MM-DD `
/// (ASCII, so its characters are its bytes).
const DESCRIBED_PREFIX: usize = DATE_BYTES;

/// The most characters of a file name with a description, `YYYY-MM-DD ` (11),
/// the description, the incomplete suffix and number if any, and `.pdf` (4)
/// together: 95, so that a description of 80 characters fills a name with no
/// suffix, and every suffix takes its room from the description. Every other
/// limit of the file name is derived from it; the namer keeps to fewer
/// ([`DESCRIPTION_SOFT`]).
pub const MAX_DESCRIBED_CHARS: usize = 95;

/// The most characters of the description (`<Source> - <Title>`, or the
/// title alone) in a file name with no suffix: 80. A title that the file
/// name holds is within this ([`crate::namegen::title::MAX_CHARS`]); the
/// namer's own limit is [`DESCRIPTION_SOFT`].
pub const DESCRIPTION_CHARS: usize = MAX_DESCRIBED_CHARS - DESCRIBED_PREFIX - EXTENSION.len();

/// The length the namer aims a description at, in characters: short enough
/// to read whole in a typical directory listing. The model is asked for a
/// title of about this length ([`crate::namegen::request`]), and a title
/// that it shortens is asked for in at most this many characters.
pub const DESCRIPTION_TARGET: usize = 30;

/// The most characters the namer lets a description have
/// ([`soft_room`]): a longer title is shortened to it, and the source is
/// left in the name only when `<Source> - <Title>` stays within it
/// ([`crate::namegen::source::place`]). Above [`DESCRIPTION_TARGET`], so a
/// title a little over the target is kept as it is; [`DESCRIPTION_CHARS`]
/// stays the limit of the file name itself.
pub const DESCRIPTION_SOFT: usize = 45;

/// The most characters the namer lets a description have when its title is
/// generic ([`crate::namegen::title::is_generic`]: `Statement`, `Receipt`),
/// so that the source, without which such a name says little, has room
/// beside it ([`crate::namegen::source::place`]; [`generic_room`]). Every
/// other description keeps to [`DESCRIPTION_SOFT`]. Within the room of an
/// incomplete document's description with the largest number, so that the
/// file name never shortens such a source to fit.
pub const DESCRIPTION_GENERIC: usize = 60;

/// Between the source and the title.
pub const SEPARATOR: &str = " - ";

/// The characters of the description in the file name of a document that is
/// `incomplete` or not, before any number: [`DESCRIPTION_CHARS`] less the
/// incomplete suffix (80, or 67). The namer keeps a title within it.
#[must_use]
pub fn description_room(incomplete: bool) -> usize {
    DESCRIPTION_CHARS.saturating_sub(suffix(incomplete, 0).chars().count())
}

/// The characters the namer lets a description have in a file name whose
/// description has `room` ([`description_room`]): [`DESCRIPTION_SOFT`], or
/// `room` when that is smaller.
#[must_use]
pub fn soft_room(room: usize) -> usize {
    DESCRIPTION_SOFT.min(room)
}

/// The characters the namer lets a description with a generic title have in
/// a file name whose description has `room` ([`description_room`]):
/// [`DESCRIPTION_GENERIC`], or `room` when that is smaller.
#[must_use]
pub fn generic_room(room: usize) -> usize {
    DESCRIPTION_GENERIC.min(room)
}

/// What became of the source when a description was fitted ([`fit`]):
/// counts only, never text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceFit {
    /// There was no source.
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
    /// `<Source> - <Title>` or `<Title>`.
    pub text: String,
    /// What became of the source.
    pub source: SourceFit,
    /// The title's characters before fitting.
    pub title_before: usize,
    /// The title's characters in the text.
    pub title_after: usize,
}

impl fmt::Debug for Fitted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fitted")
            .field("text_chars", &self.text.chars().count())
            .field("source", &self.source)
            .field("title_before", &self.title_before)
            .field("title_after", &self.title_after)
            .finish()
    }
}

/// The counts of a fit, for the job's `name:` line: what became of the
/// source and the title's length (`source: shortened, 52 to 21 characters;
/// title: 58 characters`). Never text.
impl fmt::Display for Fitted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.source {
            SourceFit::None => f.write_str("source: none")?,
            SourceFit::Kept(chars) => write!(f, "source: kept, {chars} characters")?,
            SourceFit::Shortened(before, after) => {
                write!(f, "source: shortened, {before} to {after} characters")?;
            }
            SourceFit::Dropped(chars) => write!(f, "source: dropped, {chars} characters")?,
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

/// `source` and `title` as one description of at most `room` characters
/// and `bytes` bytes: `<Source> - <Title>`, or `<Title>`.
///
/// The title is kept whole when it fits `room` and `bytes` alone; the source
/// then gets the characters and bytes left beside it and the separator, and
/// is kept, shortened ([`source::shorten`], to fewer characters until its
/// bytes fit too) or dropped. A title that does not fit alone is cut at a
/// word boundary, to the characters ([`title::cut`]) and then to the bytes
/// ([`fit_description`]), and the description has no source.
#[must_use]
pub fn fit(source: Option<&str>, title: &str, room: usize, bytes: usize) -> Fitted {
    let title_before = title.chars().count();
    let source_chars = source.map(|s| s.chars().count());
    if title_before <= room && title.len() <= bytes {
        let left = room.saturating_sub(title_before + SEPARATOR.len());
        let left_bytes = bytes.saturating_sub(title.len() + SEPARATOR.len());
        match source.map(|s| (s, shorten_within(s, left, left_bytes))) {
            None => Fitted {
                text: title.to_owned(),
                source: SourceFit::None,
                title_before,
                title_after: title_before,
            },
            Some((whole, Some(short))) => {
                let after = short.chars().count();
                Fitted {
                    text: format!("{short}{SEPARATOR}{title}"),
                    source: if short == whole {
                        SourceFit::Kept(after)
                    } else {
                        SourceFit::Shortened(whole.chars().count(), after)
                    },
                    title_before,
                    title_after: title_before,
                }
            }
            Some((whole, None)) => Fitted {
                text: title.to_owned(),
                source: SourceFit::Dropped(whole.chars().count()),
                title_before,
                title_after: title_before,
            },
        }
    } else {
        let cut = fit_description(&title::cut(title, room), bytes);
        Fitted {
            title_after: cut.chars().count(),
            text: cut,
            source: source_chars.map_or(SourceFit::None, SourceFit::Dropped),
            title_before,
        }
    }
}

/// `source` within `chars` characters and `bytes` bytes ([`source::shorten`]
/// to ever fewer characters until the bytes fit), or `None`.
fn shorten_within(source: &str, chars: usize, bytes: usize) -> Option<String> {
    let mut room = chars;
    loop {
        let short = source::shorten(source, room)?;
        if short.len() <= bytes {
            return Some(short);
        }
        room = short.chars().count().checked_sub(1)?;
    }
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
/// `name.document_source` the source) fitted for a file name that ends in `suffix`
/// (the incomplete suffix and number, as [`file_name`] adds them) and
/// `.pdf`: see [`fit`].
#[must_use]
pub fn fit_for(name: &RecordedName, suffix: &str) -> Fitted {
    fit(
        name.document_source.as_deref(),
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
/// * [`NameSource::Model`]: `YYYY-MM-DD <description>`, the description
///   fitted to [`MAX_DESCRIBED_CHARS`] with the suffix ([`fit_for`]);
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
                format!("{} {}", date_of(scan_time), fitted.text)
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
/// [`MAX_DESCRIBED_CHARS`] with its suffix: the source gives way to the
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
/// alone, no date, not shortened (`<Source> - <Title>`, or the title);
/// [`PLAIN`] when there is none; the given name for
/// [`NameSource::Explicit`].
#[must_use]
pub fn title_of(name: &RecordedName) -> String {
    match (name.source, &name.document_source) {
        (NameSource::Model, Some(source)) => format!("{source}{SEPARATOR}{}", name.base),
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

/// **Extension point for a description from the first page's text.** Given
/// the text of the document's first page, return a description or nothing.
/// The model-written names ([`crate::namegen`]) do not go through it. A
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
