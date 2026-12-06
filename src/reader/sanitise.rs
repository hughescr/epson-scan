//! Clean a model's reading before it is aligned to Vision's words.
//!
//! A model asked for a plain transcription sometimes answers with markup: a
//! vision-language OCR model emits `<br>`, `<td>` and image tags freely. Each
//! such token is an insertion the aligner has to explain, and it pushes the
//! reading toward the guardrail. [`sanitise`] removes the markup that the OCR
//! models are known to emit, and **nothing else**: everything that could be
//! printed text stays, because the aligner already copes with a stray token
//! (it is one more difference), while deleting a printed word would make the
//! reading disagree with the page.
//!
//! Removed:
//!
//! - **Markdown images**, `![alt](target)`, on one line, whole.
//! - **HTML tags** whose name is one of [`TAGS`] (`img`, `table`, `thead`,
//!   `tbody`, `tr`, `td`, `th`, `br`, `p`, `div`, `span`, `b`, `i`, `u`,
//!   `sup`, `sub`), opening, closing or self-closing, in any case, with any
//!   attributes. A tag becomes a space, so `a<br>b` stays two words; `<tr>`
//!   and `</tr>` become a line break, so a table keeps one row to a line and
//!   a space between its cells.
//! - **Code fence lines**: a line that starts with three backticks.
//! - **Paired bold wrappers**: `**text**` and `__text__` on one line around
//!   non-empty text. The markers go and the text stays. A `**` opens only at
//!   the start of the line, after whitespace or after `(`, `[`, `{`, `"` or
//!   `'`, before text; it closes only after text, before the end of the line,
//!   whitespace or punctuation.
//!
//! Left alone: any other `<...>` (`<account number>`, an address in angle
//! brackets, a comment), leading `#`, `-`, `*` and `+`, single `*` and `_`,
//! longer or shorter runs of them (`***-**-1234`, `____`, `_ABC_`), and
//! unpaired `**`.
//!
//! Finally each line is trimmed, its runs of whitespace (including no-break
//! spaces) become one space, and empty lines are dropped: the result has one
//! line per non-empty line.
//!
//! # Guarantees
//!
//! - **Idempotent**: `sanitise(sanitise(x)) == sanitise(x)`. A pass that
//!   removes one layer of markup can expose another (`**a **b** c**`), so
//!   passes repeat until one changes nothing; the result is then a fixed
//!   point by construction. Input that still changes after [`MAX_PASSES`]
//!   passes is refused ([`SanitiseError::NotSettled`]).
//! - **Linear time**: each pass scans the text a constant number of times
//!   (no marker searches the rest of the text for a partner more than once),
//!   and there are at most [`MAX_PASSES`] passes.
//! - **Bounded input**: a reading over [`MAX_READING`] bytes is refused
//!   ([`SanitiseError::TooLarge`]) before it is scanned.

use std::error::Error;
use std::fmt;

/// The longest reading, in bytes, that is accepted. A page of dense text is
/// a few thousand bytes; a reading of a megabyte is a model that ran away.
pub const MAX_READING: usize = 1 << 20;

/// The most passes before input is called unsettled.
pub const MAX_PASSES: usize = 8;

/// The longest tag, in bytes, that is removed; a `<` that is not closed within
/// this many bytes is text.
const MAX_TAG: usize = 1000;

/// The names of the tags that are removed.
pub const TAGS: [&str; 16] = [
    "img", "table", "thead", "tbody", "tr", "td", "th", "br", "p", "div", "span", "b", "i", "u",
    "sup", "sub",
];

/// Why a reading was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SanitiseError {
    /// The reading is longer than the limit.
    TooLarge {
        /// Its length in bytes.
        len: usize,
        /// [`MAX_READING`].
        limit: usize,
    },
    /// The markup nests deeper than [`MAX_PASSES`] passes can remove.
    NotSettled,
}

impl fmt::Display for SanitiseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { len, limit } => {
                write!(f, "the reading is {len} bytes, over the {limit}-byte limit")
            }
            Self::NotSettled => write!(
                f,
                "the reading's markup is nested more than {MAX_PASSES} deep"
            ),
        }
    }
}

impl Error for SanitiseError {}

/// Remove markup from a reading and collapse its whitespace. See the module
/// docs for the rules and guarantees.
///
/// # Errors
/// [`SanitiseError::TooLarge`] for a reading over [`MAX_READING`] bytes;
/// [`SanitiseError::NotSettled`] for markup nested too deeply.
pub fn sanitise(text: &str) -> Result<String, SanitiseError> {
    if text.len() > MAX_READING {
        return Err(SanitiseError::TooLarge {
            len: text.len(),
            limit: MAX_READING,
        });
    }
    let mut current = pass(text);
    for _ in 1..MAX_PASSES {
        let next = pass(&current);
        if next == current {
            return Ok(current);
        }
        current = next;
    }
    // Settled only if one more pass changes nothing.
    if pass(&current) == current {
        Ok(current)
    } else {
        Err(SanitiseError::NotSettled)
    }
}

/// One pass of every rule, in order. Never longer than its input.
fn pass(text: &str) -> String {
    let text = strip_tags(text);
    let mut out = String::with_capacity(text.len());
    for raw in text.lines() {
        let trimmed = raw.trim();
        if trimmed.starts_with("```") {
            continue;
        }
        let line = strip_bold(&strip_images(trimmed));
        let mut words = line.split_whitespace();
        let Some(first) = words.next() else {
            continue;
        };
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(first);
        for word in words {
            out.push(' ');
            out.push_str(word);
        }
    }
    out
}

/// `![alt](target)` on one line becomes a space.
///
/// Linear: a `![` that has no `](` after it, or a `](` with no `)` after it,
/// means no later `![` can have one either, so the scan stops there.
fn strip_images(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(start) = rest.find("![") {
        let after = &rest[start + 2..];
        let Some(alt) = after.find("](") else {
            break;
        };
        let target = &after[alt + 2..];
        let Some(close) = target.find(')') else {
            break;
        };
        out.push_str(&rest[..start]);
        out.push(' ');
        rest = &target[close + 1..];
    }
    out.push_str(rest);
    out
}

/// Tags from [`TAGS`] become a space, or a line break for `<tr>`/`</tr>`.
fn strip_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('<') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        // The tag ends at the first `>`; a `<` before it means this one is
        // text. Looking no further than the limit keeps this linear.
        let window = &after.as_bytes()[..after.len().min(MAX_TAG)];
        let close = window
            .iter()
            .position(|&b| b == b'<' || b == b'>')
            .filter(|&at| window[at] == b'>');
        if let Some((at, name)) = close.and_then(|at| tag_name(&after[..at]).map(|name| (at, name)))
        {
            out.push(if name == "tr" { '\n' } else { ' ' });
            rest = &after[at + 1..];
        } else {
            out.push('<');
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

/// The name of the listed tag that `inside` (the text between `<` and `>`)
/// is, in lower case, or `None`.
fn tag_name(inside: &str) -> Option<&'static str> {
    let body = inside.strip_prefix('/').unwrap_or(inside);
    let end = body
        .find(|c: char| c.is_whitespace() || c == '/')
        .unwrap_or(body.len());
    let name = &body[..end];
    TAGS.iter().find(|t| t.eq_ignore_ascii_case(name)).copied()
}

/// One run of exactly two identical `*` or `_` characters.
struct Pair {
    /// Byte offset of the run.
    at: usize,
    mark: u8,
    can_open: bool,
    can_close: bool,
}

/// Remove `**x**` and `__x__` markers that pair up on this line.
///
/// One left-to-right scan: each mark keeps at most one opener waiting; the
/// next run of that mark that can close takes it.
fn strip_bold(line: &str) -> String {
    let bytes = line.as_bytes();
    let mut pairs: Vec<Pair> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let mark = bytes[i];
        if mark != b'*' && mark != b'_' {
            i += 1;
            continue;
        }
        let len = bytes[i..].iter().take_while(|&&b| b == mark).count();
        if len == 2 {
            let before = line[..i].chars().next_back();
            let after = line[i + 2..].chars().next();
            pairs.push(Pair {
                at: i,
                mark,
                can_open: before.is_none_or(|c| c.is_whitespace() || "([{\"'".contains(c))
                    && after.is_some_and(|c| !c.is_whitespace()),
                can_close: before.is_some_and(|c| !c.is_whitespace())
                    && after.is_none_or(|c| c.is_whitespace() || c.is_ascii_punctuation()),
            });
        }
        i += len;
    }

    let mut waiting: [Option<usize>; 2] = [None, None];
    let mut drop = vec![false; pairs.len()];
    for (n, run) in pairs.iter().enumerate() {
        let slot = usize::from(run.mark == b'_');
        match waiting[slot] {
            Some(open) if run.can_close => {
                drop[open] = true;
                drop[n] = true;
                waiting[slot] = None;
            }
            None if run.can_open => waiting[slot] = Some(n),
            _ => {}
        }
    }

    let mut out = String::with_capacity(line.len());
    let mut at = 0;
    for (run, _) in pairs.iter().zip(&drop).filter(|(_, d)| **d) {
        out.push_str(&line[at..run.at]);
        at = run.at + 2;
    }
    out.push_str(&line[at..]);
    out
}

#[cfg(test)]
mod tests;
