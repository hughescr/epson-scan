//! eSCL scanner status: the one thing the daemon asks the scanner while it
//! idles, "is paper in the feeder" (`DESIGN.md` "Measured facts", "Trigger").
//!
//! `GET /eSCL/ScannerStatus` over HTTPS needs no job lock, so it never blocks
//! another client. This module holds the vocabulary ([`EsclStatus`],
//! [`AdfState`], [`PwgState`]), the parser of the reply ([`parse::parse_status`]),
//! the [`StatusSource`] seam the daemon loop is tested through, and the real
//! source ([`https::HttpsStatusClient`], with its certificate pin in [`pin`]).
//!
//! Protocol tokens (`ScannerAdfEmpty`, `Idle`, ...) are not document text, but
//! they come off the network: a value this program does not know is kept as
//! a [`sanitise_token`]d copy (bounded, protocol characters only) so it can be
//! logged without letting a device write arbitrary bytes into the log.

pub mod https;
pub mod parse;
pub mod pin;

use std::fmt;
use std::io;

use crate::trigger::Feeder;

/// The only path this program ever requests from the scanner.
pub const STATUS_PATH: &str = "/eSCL/ScannerStatus";

/// The longest token kept from a reply, in characters.
pub const MAX_TOKEN_CHARS: usize = 64;

/// `scan:AdfState`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdfState {
    /// `ScannerAdfEmpty`: observed on the ES-C320W with an empty feeder.
    Empty,
    /// `ScannerAdfLoaded`: the standard value for paper in the feeder; not yet
    /// observed on this device.
    Loaded,
    /// Any other value (a jam, an open cover, a value this version does not
    /// know), as a sanitised copy of the token.
    Unknown(String),
    /// The reply has no `AdfState` element.
    Missing,
}

impl AdfState {
    /// The feeder reading this state gives, if it gives one. Unknown and
    /// missing states give none: they never start a scan and never end a
    /// jam.
    #[must_use]
    pub fn feeder(&self) -> Option<Feeder> {
        match self {
            Self::Empty => Some(Feeder::Empty),
            Self::Loaded => Some(Feeder::Loaded),
            Self::Unknown(_) | Self::Missing => None,
        }
    }
}

/// `pwg:State`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PwgState {
    Idle,
    Processing,
    Testing,
    Stopped,
    Down,
    /// Any other value, sanitised.
    Unknown(String),
}

impl PwgState {
    /// The token as the scanner writes it.
    #[must_use]
    pub fn token(&self) -> &str {
        match self {
            Self::Idle => "Idle",
            Self::Processing => "Processing",
            Self::Testing => "Testing",
            Self::Stopped => "Stopped",
            Self::Down => "Down",
            Self::Unknown(token) => token,
        }
    }
}

/// What one status reply says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EsclStatus {
    pub state: PwgState,
    pub adf: AdfState,
}

/// Where to ask: a host name or address and the HTTPS port (443 on the
/// ES-C320W, `_uscan._tcp`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    pub host: String,
    pub port: u16,
}

/// Why a status reply was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseError {
    /// Longer than [`parse::MAX_BODY`] bytes.
    TooLarge,
    /// Not UTF-8.
    NotText,
    /// No element at all.
    Empty,
    /// A `DOCTYPE`: never expected from a scanner, never processed.
    Doctype,
    /// Tags that do not nest or close, or a broken tag.
    Malformed,
    /// The root element is not `ScannerStatus`.
    WrongRoot,
    /// `ScannerStatus` has no `State` child.
    MissingState,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TooLarge => "the status reply is too large",
            Self::NotText => "the status reply is not UTF-8 text",
            Self::Empty => "the status reply is empty",
            Self::Doctype => "the status reply has a DOCTYPE",
            Self::Malformed => "the status reply is not well-formed XML",
            Self::WrongRoot => "the status reply is not a ScannerStatus document",
            Self::MissingState => "the status reply has no State",
        })
    }
}

impl std::error::Error for ParseError {}

/// Why a status request failed.
#[derive(Debug)]
pub enum StatusError {
    /// The host is not a plain host name or address (nothing was sent).
    BadTarget,
    /// The connection or a read or write failed.
    Io(io::ErrorKind),
    /// The TLS handshake failed (the text is rustls's error kind, never
    /// data from the scanner).
    Tls(String),
    /// The scanner's certificate is not the one pinned on first contact.
    PinMismatch,
    /// The pin file could not be read or written.
    Pin(String),
    /// The reply is not HTTP, or too large, or its status is not 200.
    Http(String),
    /// The body is not a status document.
    Parse(ParseError),
}

impl fmt::Display for StatusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadTarget => f.write_str("the scanner address is not a plain host name"),
            Self::Io(kind) => write!(f, "network error ({kind})"),
            Self::Tls(why) => write!(f, "TLS error ({why})"),
            Self::PinMismatch => f.write_str(
                "the scanner's certificate is not the pinned one \
                 (delete the pin file to trust the scanner's current certificate)",
            ),
            Self::Pin(why) => write!(f, "the certificate pin file: {why}"),
            Self::Http(why) => write!(f, "bad HTTP reply ({why})"),
            Self::Parse(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for StatusError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Parse(e) => Some(e),
            _ => None,
        }
    }
}

/// Where the daemon gets scanner status: the real HTTPS client, or a script
/// in a test.
pub trait StatusSource {
    /// Ask the scanner at `target` for its status.
    ///
    /// # Errors
    /// [`StatusError`] for anything that is not a good status reply.
    fn status(&mut self, target: &Target) -> Result<EsclStatus, StatusError>;
}

/// A copy of a protocol token that is safe to log: at most
/// [`MAX_TOKEN_CHARS`] characters, and any character that no eSCL token
/// uses (anything but ASCII letters, digits, `_`, `-`, `.`, `:`) replaced by
/// `?`.
#[must_use]
pub fn sanitise_token(raw: &str) -> String {
    raw.chars()
        .take(MAX_TOKEN_CHARS)
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':') {
                c
            } else {
                '?'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests;
