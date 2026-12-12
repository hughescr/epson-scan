//! Reading the tiebreaker's answer.
//!
//! The answer must be one JSON object that maps each dispute's key (five
//! lower-case letters, [`request::Keys`](super::request::Keys)) to the letter
//! of a candidate (`"A"` is the first candidate) or to `"?"` for "cannot
//! tell". The parse is strict:
//!
//! - One surrounding code fence (a first line of three backticks with an
//!   optional language word, a last line of three backticks and nothing
//!   else, so a fence glued to the end of the object is not one) is
//!   tolerated; nothing else may come before or after the object.
//! - The object's keys and values must all be strings with no escape sequence,
//!   and no key may repeat.
//! - Prose, a truncated object, an array, a number or any other shape makes
//!   the whole reply invalid, and so does a key that is not exactly the key
//!   of one of the disputes in the request (an answer keyed by image
//!   numbers or positions is invalid: no mapping is ever guessed).
//! - A dispute with no entry, or whose letter is not one of its candidates'
//!   letters (a lower-case letter, a letter past its last candidate, more than
//!   one character), is invalid on its own; the other disputes of the reply
//!   keep their answers.
//!
//! The answer to a request of count disputes ([`parse_counted`]) has the same
//! shape, except that each value is an object of exactly two string members
//! in this order: `"count"`, what the model counted, written before it
//! chooses, and `"pick"`, the letter or `"?"` as above:
//! `{"3": {"count": "3 stars, a dash, 2 stars", "pick": "B"}}`. The count is
//! only there to make the model count before it picks; it is not checked
//! against the pick, and it may hold escape sequences. A value of any other
//! shape (a bare letter, a missing, extra or reordered member, a nested
//! value) makes the whole reply invalid. The count is decoded: one that is
//! not valid text (a `\u` escape of half a surrogate pair, `\uD800`) or is
//! blank once decoded (only whitespace, Unicode whitespace and escaped
//! whitespace such as `"\n\t "` included) makes its dispute invalid.

/// A dispute that was asked, with how many candidates it has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Asked<'a> {
    /// The dispute's key in the request.
    pub key: &'a str,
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
    verdicts(reply, asked, |at| at.string().map(|pick| (pick, true)))
}

/// The verdict on every dispute of `asked`, in order, from the reply to a
/// request of count disputes (see the module docs).
#[must_use]
pub fn parse_counted(reply: &str, asked: &[Asked]) -> Vec<Verdict> {
    verdicts(reply, asked, Scanner::counted)
}

/// The verdicts from `reply`, each value read by `value`, which returns the
/// pick and whether the rest of the value lets it stand.
fn verdicts<'a>(
    reply: &'a str,
    asked: &[Asked],
    value: impl FnMut(&mut Scanner<'a>) -> Option<(&'a str, bool)>,
) -> Vec<Verdict> {
    let Some(pairs) = (reply.len() <= MAX_REPLY)
        .then(|| unfence(reply))
        .flatten()
        .and_then(|text| object(text, value))
    else {
        return vec![Verdict::Invalid; asked.len()];
    };
    let known = |key: &str| asked.iter().any(|a| a.key == key);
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
            pairs.iter().find(|(k, _)| *k == a.key).map_or(
                Verdict::Invalid,
                |(_, (pick, stands))| {
                    if *stands {
                        letter(pick, a.candidates)
                    } else {
                        Verdict::Invalid
                    }
                },
            )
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

/// JSON's whitespace: space, tab, line feed and carriage return. Other
/// Unicode whitespace (a no-break space) around the reply makes it invalid.
fn json_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}

/// The reply without one surrounding code fence, or `None` for a fence that
/// is not closed or not on its own lines. Only JSON whitespace is trimmed.
pub(crate) fn unfence(reply: &str) -> Option<&str> {
    let text = reply.trim_matches(json_space);
    let Some(rest) = text.strip_prefix("```") else {
        return Some(text);
    };
    let (language, body) = rest.split_once('\n')?;
    let plain = language
        .trim_matches(json_space)
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    // The closing fence is the whole of the last line: a fence glued to the
    // end of the object (`{...}```) is not one.
    let (inner, last) = body.trim_end_matches(json_space).rsplit_once('\n')?;
    (plain && last.trim_matches(json_space) == "```").then_some(inner.trim_matches(json_space))
}

/// The key and value of each entry of a JSON object whose keys are strings
/// without escapes and whose values `value` reads; `None` for anything else
/// (including anything after the closing brace).
fn object<'a, V>(
    text: &'a str,
    mut value: impl FnMut(&mut Scanner<'a>) -> Option<V>,
) -> Option<Vec<(&'a str, V)>> {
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
            let value = value(&mut at)?;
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

/// Whether `raw`, a count's string content as written (escapes not yet
/// decoded, but each a well-formed JSON escape, [`Scanner::any_string`]),
/// decodes to valid text with something in it besides whitespace: `false`
/// for a `\u` escape that is half of a surrogate pair without its other
/// half (`\uD800`), and for a count that is blank once decoded (`"\n\t "`
/// written with escapes), Unicode whitespace included.
fn counted_something(raw: &str) -> bool {
    let mut chars = raw.chars();
    let mut something = false;
    while let Some(c) = chars.next() {
        let decoded = if c == '\\' {
            match chars.next() {
                Some('u') => {
                    let Some(unit) = hex4(&mut chars) else {
                        return false;
                    };
                    let scalar = match unit {
                        // A high surrogate must be followed by a low one.
                        0xD800..=0xDBFF => {
                            let (Some('\\'), Some('u')) = (chars.next(), chars.next()) else {
                                return false;
                            };
                            match hex4(&mut chars) {
                                Some(low @ 0xDC00..=0xDFFF) => {
                                    0x1_0000 + ((unit - 0xD800) << 10) + (low - 0xDC00)
                                }
                                _ => return false,
                            }
                        }
                        0xDC00..=0xDFFF => return false,
                        _ => unit,
                    };
                    let Some(decoded) = char::from_u32(scalar) else {
                        return false;
                    };
                    decoded
                }
                Some('b') => '\u{8}',
                Some('f') => '\u{c}',
                Some('n') => '\n',
                Some('r') => '\r',
                Some('t') => '\t',
                Some(escaped @ ('"' | '\\' | '/')) => escaped,
                _ => return false,
            }
        } else {
            c
        };
        something |= !decoded.is_whitespace();
    }
    something
}

/// The value of the next four hex digits.
fn hex4(chars: &mut std::str::Chars<'_>) -> Option<u32> {
    (0..4).try_fold(0, |value, _| Some(value * 16 + chars.next()?.to_digit(16)?))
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

    /// A count dispute's value: `{"count": <string>, "pick": <string>}`,
    /// exactly, as the pick and whether the count, decoded, is valid text
    /// that is not blank ([`counted_something`]). The count may hold escapes
    /// ([`Scanner::any_string`]); the pick may not.
    fn counted(&mut self) -> Option<(&'a str, bool)> {
        self.expect(b'{')?;
        self.skip_space();
        (self.string()? == "count").then_some(())?;
        self.skip_space();
        self.expect(b':')?;
        self.skip_space();
        let count = self.any_string()?;
        self.skip_space();
        self.expect(b',')?;
        self.skip_space();
        (self.string()? == "pick").then_some(())?;
        self.skip_space();
        self.expect(b':')?;
        self.skip_space();
        let pick = self.string()?;
        self.skip_space();
        self.expect(b'}')?;
        Some((pick, counted_something(count)))
    }

    /// A string literal's raw content, escapes left as written: each
    /// backslash must start a JSON escape (`\uXXXX` with four hex digits),
    /// and no control character may appear.
    fn any_string(&mut self) -> Option<&'a str> {
        self.expect(b'"')?;
        let start = self.at;
        loop {
            match self.next()? {
                b'"' => return Some(&self.text[start..self.at - 1]),
                b'\\' => match self.next()? {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                    b'u' => {
                        for _ in 0..4 {
                            self.next().filter(u8::is_ascii_hexdigit)?;
                        }
                    }
                    _ => return None,
                },
                b if b < 0x20 => return None,
                _ => {}
            }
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
