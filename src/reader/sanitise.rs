//! Clean a model's reading before it is aligned to Vision's words.
//!
//! A model asked for a plain transcription still sometimes answers in
//! Markdown or HTML (a vision-language OCR model emits `<br>` and image tags
//! freely). Those tokens are not printed text; left in, each is an insertion
//! the aligner has to explain and pushes the reading toward the guardrail.
//! [`sanitise`] removes what is certainly markup and keeps everything else:
//!
//! - HTML-style tags (`<br>`, `</p>`, `<img src="...">`, `<!-- ... -->`):
//!   a `<` followed by a letter, `/` or `!`, up to the next `>` with no `<` in
//!   between. The tag becomes a space so `a<br>b` stays two words. Anything
//!   without whitespace that holds `@` or `://` is an address in angle
//!   brackets (`<jo@example.com>`), which may be printed, and stays. A `<`
//!   with no closing `>` stays, as does `<` before a digit or space.
//! - Markdown images, `![alt](target)`, whole.
//! - Code fence lines (a line starting with three backticks).
//! - Heading markers: one to six `#` followed by a space at the start of a
//!   line.
//! - `*` and `+` list markers at the start of a line (followed by a space).
//!   A `-` marker is **left alone**: whether it is Markdown or a printed dash
//!   depends on Vision's text, which the sanitiser does not see, so the
//!   aligner treats a stray dash like any other extra word.
//! - Emphasis: runs of one to three `*` or `_` that open a span (at the start
//!   of a line or after whitespace or an opening bracket, before a
//!   non-space) and the run of the same length that closes it later on the
//!   line (after a non-space, before the end, whitespace or punctuation).
//!   A `*` that has no partner (`Note*`), a ` * ` between spaces, and long
//!   runs such as a `________` fill-in line are printed text and stay.
//!
//! Finally whitespace is collapsed: each line is trimmed and its runs of
//! whitespace (including no-break spaces) become one space, and empty lines
//! are dropped. The result has one line per non-empty line of input. The
//! function is idempotent.

/// The longest tag, in bytes, that is removed; a `<` that is not closed within
/// this many bytes is text.
const MAX_TAG: usize = 1000;

/// Remove markup from a reading and collapse its whitespace. See the module
/// docs for the rules.
#[must_use]
pub fn sanitise(text: &str) -> String {
    let text = strip_markdown_images(text);
    let text = strip_tags(&text);
    let mut out = String::with_capacity(text.len());
    for raw in text.lines() {
        let line = line_text(raw);
        if line.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&line);
    }
    out
}

/// One line without fences, heading and list markers, or emphasis, with its
/// whitespace collapsed; empty if nothing is left.
fn line_text(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with("```") {
        return String::new();
    }
    let trimmed = strip_heading(trimmed);
    let trimmed = strip_bullet(trimmed);
    let emphasised = strip_emphasis(trimmed);
    let collapsed = emphasised.split_whitespace().collect::<Vec<_>>().join(" ");
    // A line of nothing but emphasis markers (an empty bold span).
    if (2..=3).contains(&collapsed.len()) && collapsed.chars().all(|c| c == '*' || c == '_') {
        return String::new();
    }
    collapsed
}

/// `![alt](target)` becomes a space.
fn strip_markdown_images(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("![") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let end = after
            .find("](")
            .filter(|&alt| !after[..alt].contains('\n'))
            .and_then(|alt| {
                let target = &after[alt + 2..];
                target
                    .find(')')
                    .filter(|&t| !target[..t].contains('\n'))
                    .map(|t| alt + 2 + t + 1)
            });
        if let Some(end) = end {
            out.push(' ');
            rest = &after[end..];
        } else {
            out.push_str("![");
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

/// HTML-style tags become a space.
fn strip_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('<') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        let starts_like_tag = after
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '/' || c == '!');
        let close = after
            .find(['<', '>'])
            .filter(|&at| at < MAX_TAG && after.as_bytes()[at] == b'>');
        match close {
            Some(at) if starts_like_tag && !is_address(&after[..at]) => {
                out.push(' ');
                rest = &after[at + 1..];
            }
            _ => {
                out.push('<');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Whether the inside of `<...>` is an e-mail address or a URL.
fn is_address(inside: &str) -> bool {
    !inside.contains(char::is_whitespace) && (inside.contains('@') || inside.contains("://"))
}

/// `#`..`######` followed by a space.
fn strip_heading(line: &str) -> &str {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) && line[hashes..].starts_with(' ') {
        line[hashes..].trim_start()
    } else {
        line
    }
}

/// A `*` or `+` marker followed by a space and more text.
fn strip_bullet(line: &str) -> &str {
    for marker in ["* ", "+ "] {
        if let Some(rest) = line.strip_prefix(marker)
            && !rest.trim().is_empty()
        {
            return rest.trim_start();
        }
    }
    line
}

/// A run of one to three identical `*` or `_` characters.
#[derive(Clone, Copy)]
struct Run {
    /// Byte offset of the run in the line.
    start: usize,
    len: usize,
    mark: u8,
    can_open: bool,
    can_close: bool,
}

/// Remove emphasis markers that open and close a span on this line.
fn strip_emphasis(line: &str) -> String {
    let bytes = line.as_bytes();
    let mut runs = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let mark = bytes[i];
        if mark != b'*' && mark != b'_' {
            i += 1;
            continue;
        }
        let len = bytes[i..].iter().take_while(|&&b| b == mark).count();
        if len <= 3 {
            let before = line[..i].chars().next_back();
            let after = line[i + len..].chars().next();
            runs.push(Run {
                start: i,
                len,
                mark,
                can_open: before.is_none_or(|c| c.is_whitespace() || "([{\"'".contains(c))
                    && after.is_some_and(|c| !c.is_whitespace()),
                can_close: before.is_some_and(|c| !c.is_whitespace())
                    && after.is_none_or(|c| !c.is_alphanumeric()),
            });
        }
        i += len;
    }

    let mut drop = vec![false; runs.len()];
    for open in 0..runs.len() {
        if drop[open] || !runs[open].can_open {
            continue;
        }
        let partner = (open + 1..runs.len()).find(|&close| {
            !drop[close]
                && runs[close].can_close
                && runs[close].mark == runs[open].mark
                && runs[close].len == runs[open].len
        });
        if let Some(close) = partner {
            drop[open] = true;
            drop[close] = true;
        }
    }

    let mut out = String::with_capacity(line.len());
    let mut at = 0;
    for (run, _) in runs.iter().zip(&drop).filter(|(_, d)| **d) {
        out.push_str(&line[at..run.start]);
        at = run.start + run.len;
    }
    out.push_str(&line[at..]);
    out
}

#[cfg(test)]
mod tests;
