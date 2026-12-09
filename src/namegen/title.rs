//! The answer: one JSON object `{"title":"..."}` and a title cleaned for use
//! in a file name. The answer is untrusted.
//!
//! [`parse`] is strict about the shape: one surrounding code fence is
//! tolerated (the tiebreak answer's own rule, `unfence` in
//! [`tiebreak::answer`](crate::tiebreak::answer)); prose before or after the
//! object, a second object, a missing or extra key, and a title that is not a
//! string make the answer invalid. [`clean`] then turns the title into a file
//! name part or refuses it.

use serde_json::Value;

use super::Failure;
use crate::scan::name::validate_name;
use crate::tiebreak::answer::unfence;

/// The longest reply that is looked at, in bytes; a longer one is invalid.
pub const MAX_REPLY: usize = 8 * 1024;

/// The longest title, in characters, after cleaning.
pub const MAX_CHARS: usize = 80;

/// The cleaned title in a model's reply to a request that sent `page` (the
/// prepared text, [`super::request::prepare`]).
///
/// # Errors
/// [`Failure::InvalidAnswer`] for a reply that is not the one object asked
/// for; otherwise as [`clean`].
pub fn parse(reply: &str, page: &str) -> Result<String, Failure> {
    if reply.len() > MAX_REPLY {
        return Err(Failure::InvalidAnswer);
    }
    let inner = unfence(reply).ok_or(Failure::InvalidAnswer)?;
    let Ok(Value::Object(object)) = serde_json::from_str::<Value>(inner) else {
        return Err(Failure::InvalidAnswer);
    };
    match (object.len(), object.get("title")) {
        (1, Some(Value::String(title))) => clean(title, page),
        _ => Err(Failure::InvalidAnswer),
    }
}

/// `raw`, a model's title for a request that sent `page` (the prepared
/// text), as the title part of a file name.
///
/// Control characters are dropped (a line break or tab becomes a space), as
/// are zero-width characters and every Unicode bidirectional control
/// (U+061C, U+200E, U+200F, U+202A to U+202E, U+2066 to U+2069); `/` and
/// `:`, and the characters that look like them (fullwidth, small and other
/// look-alike slashes and colons), become `-`; white space is collapsed to single
/// spaces; one pair of double quotes around the whole title is removed;
/// leading dots and spaces and trailing dots and spaces are
/// stripped, as is one trailing file extension (`.pdf`, `.txt`, ...). What is
/// left must be non-empty, at most [`MAX_CHARS`]
/// characters, hold no digit run (the rule of [`digits`](super::digits),
/// the same that masks the request), no digit at all outside a form or
/// notice identifier that the top of `page` labels as one (the rule of
/// [`labels`](super::labels)), no `<` or `>` (a placeholder of the
/// instructions copied, or markup), and pass [`validate_name`], the
/// validator of `--name`.
///
/// # Errors
/// [`Failure::EmptyTitle`] for nothing left, [`Failure::RejectedTitle`] for
/// the other refusals.
pub fn clean(raw: &str, page: &str) -> Result<String, Failure> {
    let mut text = String::with_capacity(raw.len());
    for c in raw.chars() {
        match c {
            c if is_slash_or_colon(c) => text.push('-'),
            c if c.is_control() => {
                if c.is_whitespace() {
                    text.push(' ');
                }
            }
            c if is_invisible(c) => {}
            c => text.push(c),
        }
    }
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let title = without_extension(
        unquote(&collapsed)
            .trim_start_matches(['.', ' '])
            .trim_end_matches(['.', ' ']),
    )
    .trim_end_matches(['.', ' ']);
    if title.is_empty() {
        return Err(Failure::EmptyTitle);
    }
    if title.chars().count() > MAX_CHARS
        || super::digits::has_run(title)
        || title.contains(['<', '>'])
        || !super::labels::digits_are_labels(title, &super::labels::identifiers(page))
    {
        return Err(Failure::RejectedTitle);
    }
    validate_name(title).map_err(|_| Failure::RejectedTitle)
}

/// `text` without one pair of double quotes around all of it (straight or
/// curly), as a model answering in plain text may write its title.
fn unquote(text: &str) -> &str {
    for (open, close) in [('"', '"'), ('\u{201c}', '\u{201d}')] {
        if let Some(inner) = text
            .strip_prefix(open)
            .and_then(|rest| rest.strip_suffix(close))
        {
            return inner.trim();
        }
    }
    text
}

/// The file extensions a model may write after a name (`Invoice.pdf`).
const EXTENSIONS: [&str; 9] = [
    "pdf", "txt", "doc", "docx", "png", "jpg", "jpeg", "tif", "tiff",
];

/// `title` without one trailing file extension from [`EXTENSIONS`], any
/// case; the name gets its own `.pdf`.
fn without_extension(title: &str) -> &str {
    title
        .rsplit_once('.')
        .filter(|(stem, ext)| {
            !stem.is_empty() && EXTENSIONS.iter().any(|e| e.eq_ignore_ascii_case(ext))
        })
        .map_or(title, |(stem, _)| stem)
}

/// Zero-width, soft-hyphen and text-direction characters: not shown, and
/// able to make a name read as another. Every character with the Unicode
/// `Bidi_Control` property is here (U+061C, U+200E, U+200F, U+202A to
/// U+202E, U+2066 to U+2069).
pub(super) fn is_invisible(c: char) -> bool {
    matches!(
        c,
        '\u{ad}'
            | '\u{61c}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{2069}'
            | '\u{feff}'
    )
}

/// `/`, `:` and the characters that look like them: a name that shows one
/// could pass for a path or a drive in a file browser.
fn is_slash_or_colon(c: char) -> bool {
    matches!(
        c,
        // Slashes: solidus, fraction slash, division slash, big solidus,
        // box-drawing diagonal, mathematical rising diagonal, fullwidth.
        '/' | '\u{2044}'
            | '\u{2215}'
            | '\u{29f8}'
            | '\u{2571}'
            | '\u{27cb}'
            | '\u{ff0f}'
            // Colons: colon, modifier letter colons, Armenian full stop,
            // Hebrew sof pasuq, runic multiple punctuation, two dot
            // punctuation, ratio, small and presentation-form colons,
            // fullwidth colon.
            | ':'
            | '\u{2d0}'
            | '\u{2f8}'
            | '\u{a789}'
            | '\u{589}'
            | '\u{5c3}'
            | '\u{16ec}'
            | '\u{205a}'
            | '\u{2236}'
            | '\u{fe13}'
            | '\u{fe55}'
            | '\u{ff1a}'
    )
}
