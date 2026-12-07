//! Reading the tiebreaker's answer.
//!
//! The answer must be one JSON object that maps each dispute number, as a
//! string, to the letter of a candidate (`"A"` is the first candidate) or to
//! `"?"` for "cannot tell". The parse is strict:
//!
//! - One surrounding code fence (a first line of three backticks with an
//!   optional language word, a last line of three backticks and nothing
//!   else, so a fence glued to the end of the object is not one) is
//!   tolerated; nothing else may come before or after the object.
//! - The object's keys and values must all be strings with no escape sequence,
//!   and no key may repeat.
//! - Prose, a truncated object, an array, a number or any other shape makes
//!   the whole reply invalid, and so does a key that is not a number of one of
//!   the disputes in the request.
//! - A dispute with no entry, or whose letter is not one of its candidates'
//!   letters (a lower-case letter, a letter past its last candidate, more than
//!   one character), is invalid on its own; the other disputes of the reply
//!   keep their answers.

/// A dispute that was asked, with how many candidates it has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Asked {
    /// The dispute's number in the request.
    pub number: usize,
    /// The number of its candidates (at most 26).
    pub candidates: usize,
}

/// What the tiebreaker said about one dispute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// This candidate (an index into the dispute's candidates).
    Pick(usize),
    /// `"?"`.
    CannotTell,
    /// No usable answer.
    Invalid,
}

/// The verdict on every dispute of `asked`, in order, from the reply text
/// (see the module docs).
#[must_use]
pub fn parse(reply: &str, asked: &[Asked]) -> Vec<Verdict> {
    let Some(pairs) = (reply.len() <= MAX_REPLY)
        .then(|| unfence(reply))
        .flatten()
        .and_then(object)
    else {
        return vec![Verdict::Invalid; asked.len()];
    };
    let known = |key: &str| asked.iter().any(|a| a.number.to_string() == key);
    let repeated = pairs
        .iter()
        .enumerate()
        .any(|(i, (key, _))| pairs[..i].iter().any(|(earlier, _)| earlier == key));
    if repeated || pairs.iter().any(|(key, _)| !known(key)) {
        return vec![Verdict::Invalid; asked.len()];
    }
    asked
        .iter()
        .map(|a| {
            let key = a.number.to_string();
            pairs
                .iter()
                .find(|(k, _)| *k == key)
                .map_or(Verdict::Invalid, |(_, value)| letter(value, a.candidates))
        })
        .collect()
}

/// The longest reply that is looked at, in bytes; a longer one is invalid.
const MAX_REPLY: usize = 64 * 1024;

/// The verdict for one value: a capital letter within the candidates, or `?`.
fn letter(value: &str, candidates: usize) -> Verdict {
    match value.as_bytes() {
        b"?" => Verdict::CannotTell,
        [b @ b'A'..=b'Z'] if usize::from(b - b'A') < candidates => {
            Verdict::Pick(usize::from(b - b'A'))
        }
        _ => Verdict::Invalid,
    }
}

/// The reply without one surrounding code fence, or `None` for a fence that
/// is not closed or not on its own lines.
pub(crate) fn unfence(reply: &str) -> Option<&str> {
    let text = reply.trim();
    let Some(rest) = text.strip_prefix("```") else {
        return Some(text);
    };
    let (language, body) = rest.split_once('\n')?;
    let plain = language
        .trim()
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    // The closing fence is the whole of the last line: a fence glued to the
    // end of the object (`{...}```) is not one.
    let (inner, last) = body.trim_end().rsplit_once('\n')?;
    (plain && last.trim() == "```").then_some(inner.trim())
}

/// The key and value of each entry of a JSON object whose keys and values
/// are all strings without escapes; `None` for anything else (including
/// anything after the closing brace).
fn object(text: &str) -> Option<Vec<(&str, &str)>> {
    let mut at = Scanner { text, at: 0 };
    at.skip_space();
    at.expect(b'{')?;
    let mut pairs = Vec::new();
    at.skip_space();
    if at.peek() == Some(b'}') {
        at.at += 1;
    } else {
        loop {
            at.skip_space();
            let key = at.string()?;
            at.skip_space();
            at.expect(b':')?;
            at.skip_space();
            let value = at.string()?;
            pairs.push((key, value));
            at.skip_space();
            match at.next()? {
                b',' => {}
                b'}' => break,
                _ => return None,
            }
        }
    }
    at.skip_space();
    (at.at == text.len()).then_some(pairs)
}

/// A cursor over the reply's bytes.
struct Scanner<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Scanner<'a> {
    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.at).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.at += 1;
        Some(b)
    }

    fn expect(&mut self, wanted: u8) -> Option<()> {
        (self.next()? == wanted).then_some(())
    }

    fn skip_space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    /// A string literal's content: no escape, no control character.
    fn string(&mut self) -> Option<&'a str> {
        self.expect(b'"')?;
        let rest = &self.text[self.at..];
        let end = rest.find('"')?;
        let content = &rest[..end];
        if content.bytes().any(|b| b == b'\\' || b < 0x20) {
            return None;
        }
        self.at += end + 1;
        Some(content)
    }
}
