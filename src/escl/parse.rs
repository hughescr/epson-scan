//! Parse the eSCL `ScannerStatus` document.
//!
//! A small, strict reader for the one document shape this program needs, not
//! a general XML parser: it follows the element nesting, matches names by
//! their local part (the prefix is whatever the device chose), and reads the
//! text of the direct children `State` and `AdfState` of the root
//! `ScannerStatus`. A `DOCTYPE` is refused (so no entity is ever expanded),
//! nesting is bounded (so no input can exhaust the stack), and the whole
//! document is bounded by [`MAX_BODY`].

use super::{AdfState, EsclStatus, ParseError, PwgState, sanitise_token};

/// The longest status document read.
pub const MAX_BODY: usize = 64 * 1024;

/// The deepest element nesting accepted.
const MAX_DEPTH: usize = 32;

/// Which of the two wanted children is being read.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Field {
    State,
    Adf,
}

struct Parser<'a> {
    rest: &'a str,
    /// The qualified names of the open elements.
    stack: Vec<&'a str>,
    saw_root: bool,
    root_closed: bool,
    /// The wanted child being read, and its text so far.
    capture: Option<(Field, String)>,
    state: Option<String>,
    adf: Option<String>,
}

fn local(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

impl<'a> Parser<'a> {
    fn run(&mut self) -> Result<(), ParseError> {
        while !self.rest.is_empty() {
            if self.rest.starts_with('<') {
                self.markup()?;
            } else {
                let end = self.rest.find('<').unwrap_or(self.rest.len());
                let (text, tail) = self.rest.split_at(end);
                self.rest = tail;
                self.text(text, !tail.is_empty())?;
            }
        }
        if !self.saw_root {
            return Err(ParseError::Empty);
        }
        if !self.stack.is_empty() {
            return Err(ParseError::Malformed);
        }
        Ok(())
    }

    fn text(&mut self, text: &str, more_markup: bool) -> Result<(), ParseError> {
        if self.stack.is_empty() {
            if text.trim().is_empty() {
                return Ok(());
            }
            // Text outside the root element.
            return Err(if self.saw_root || more_markup {
                ParseError::Malformed
            } else {
                ParseError::Empty
            });
        }
        self.add_text(text);
        Ok(())
    }

    fn add_text(&mut self, text: &str) {
        if self.stack.len() == 2
            && let Some((_, collected)) = &mut self.capture
        {
            collected.push_str(text);
        }
    }

    fn markup(&mut self) -> Result<(), ParseError> {
        let rest = self.rest;
        if let Some(after) = rest.strip_prefix("<!--") {
            let end = after.find("-->").ok_or(ParseError::Malformed)?;
            self.rest = &after[end + 3..];
        } else if let Some(after) = rest.strip_prefix("<![CDATA[") {
            let end = after.find("]]>").ok_or(ParseError::Malformed)?;
            if self.stack.is_empty() {
                return Err(ParseError::Malformed);
            }
            self.add_text(&after[..end]);
            self.rest = &after[end + 3..];
        } else if rest.starts_with("<!DOCTYPE") {
            return Err(ParseError::Doctype);
        } else if rest.starts_with("<!") {
            return Err(ParseError::Malformed);
        } else if let Some(after) = rest.strip_prefix("<?") {
            let end = after.find("?>").ok_or(ParseError::Malformed)?;
            self.rest = &after[end + 2..];
        } else if let Some(after) = rest.strip_prefix("</") {
            let end = after.find('>').ok_or(ParseError::Malformed)?;
            let name = after[..end].trim();
            if self.stack.last() != Some(&name) {
                return Err(ParseError::Malformed);
            }
            self.rest = &after[end + 1..];
            self.close();
        } else {
            self.start_tag(&rest[1..])?;
        }
        Ok(())
    }

    /// `after` is the text after the `<`.
    fn start_tag(&mut self, after: &'a str) -> Result<(), ParseError> {
        let name_end = after
            .find(|c: char| c.is_whitespace() || matches!(c, '/' | '>' | '<' | '"' | '\'' | '='))
            .ok_or(ParseError::Malformed)?;
        let name = &after[..name_end];
        if name.is_empty() {
            return Err(ParseError::Malformed);
        }
        // Skip the attributes: find the closing `>`, outside quotes.
        let bytes = after.as_bytes();
        let mut quote: Option<u8> = None;
        let mut i = name_end;
        let close = loop {
            let Some(&b) = bytes.get(i) else {
                return Err(ParseError::Malformed);
            };
            match (quote, b) {
                (Some(q), b) if b == q => quote = None,
                (None, b'"' | b'\'') => quote = Some(b),
                (None, b'<') => return Err(ParseError::Malformed),
                (None, b'>') => break i,
                (Some(_) | None, _) => {}
            }
            i += 1;
        };
        let self_closing = bytes[name_end..close].last() == Some(&b'/') && quote.is_none();
        self.rest = &after[close + 1..];
        self.open(name)?;
        if self_closing {
            self.close();
        }
        Ok(())
    }

    fn open(&mut self, name: &'a str) -> Result<(), ParseError> {
        if self.root_closed {
            return Err(ParseError::Malformed);
        }
        if self.stack.is_empty() {
            self.saw_root = true;
            if local(name) != "ScannerStatus" {
                return Err(ParseError::WrongRoot);
            }
        }
        if self.stack.len() >= MAX_DEPTH {
            return Err(ParseError::Malformed);
        }
        if self.stack.len() == 1 && self.capture.is_none() {
            match local(name) {
                "State" if self.state.is_none() => {
                    self.capture = Some((Field::State, String::new()));
                }
                "AdfState" if self.adf.is_none() => {
                    self.capture = Some((Field::Adf, String::new()));
                }
                _ => {}
            }
        }
        self.stack.push(name);
        Ok(())
    }

    fn close(&mut self) {
        self.stack.pop();
        if self.stack.len() == 1
            && let Some((field, text)) = self.capture.take()
        {
            let text = text.trim();
            if !text.is_empty() {
                let slot = match field {
                    Field::State => &mut self.state,
                    Field::Adf => &mut self.adf,
                };
                *slot = Some(text.to_owned());
            }
        }
        if self.stack.is_empty() {
            self.root_closed = true;
        }
    }
}

/// Read `State` and `AdfState` from a `ScannerStatus` document.
///
/// # Errors
/// [`ParseError`].
pub fn parse_status(xml: &[u8]) -> Result<EsclStatus, ParseError> {
    if xml.len() > MAX_BODY {
        return Err(ParseError::TooLarge);
    }
    let text = std::str::from_utf8(xml).map_err(|_| ParseError::NotText)?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut parser = Parser {
        rest: text,
        stack: Vec::new(),
        saw_root: false,
        root_closed: false,
        capture: None,
        state: None,
        adf: None,
    };
    parser.run()?;
    let state = parser.state.ok_or(ParseError::MissingState)?;
    Ok(EsclStatus {
        state: match state.as_str() {
            "Idle" => PwgState::Idle,
            "Processing" => PwgState::Processing,
            "Testing" => PwgState::Testing,
            "Stopped" => PwgState::Stopped,
            "Down" => PwgState::Down,
            other => PwgState::Unknown(sanitise_token(other)),
        },
        adf: match parser.adf.as_deref() {
            None => AdfState::Missing,
            Some("ScannerAdfEmpty") => AdfState::Empty,
            Some("ScannerAdfLoaded") => AdfState::Loaded,
            Some(other) => AdfState::Unknown(sanitise_token(other)),
        },
    })
}
