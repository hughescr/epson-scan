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
//! a [`render_untrusted`] copy (printable ASCII kept, every other byte written
//! `\xNN`, at most [`MAX_TOKEN_CHARS`] characters) so it can be logged without
//! letting a device write arbitrary bytes, CR or LF into the log.
//!
//! The certificate pin authenticates the status channel only. The scan itself
//! runs over ESC/I-2, which is plaintext and unauthenticated: connecting to
//! the address on which the pinned certificate was last verified is not
//! authentication, and anyone on the path can read or replace the page data.

pub mod https;
pub mod parse;
pub mod pin;

use std::fmt;
use std::io;
use std::net::SocketAddr;

use crate::trigger::Feeder;
use pin::Fingerprint;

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
    /// `ScannerAdfProcessing`: the feeder is moving a sheet. It says nothing
    /// of whether paper is waiting in it.
    Processing,
    /// One of the standard fault values (a jam, an open cover, ...).
    Fault(AdfFault),
    /// Any other value (one this version does not know), as a sanitised
    /// copy of the token.
    Unknown(String),
    /// The reply has no `AdfState` element.
    Missing,
}

impl AdfState {
    /// The state a token names. Never [`AdfState::Missing`] (that is no
    /// token at all); a token that is no standard value is kept as
    /// [`AdfState::Unknown`], sanitised.
    #[must_use]
    pub fn from_token(token: &str) -> Self {
        match token {
            "ScannerAdfEmpty" => Self::Empty,
            "ScannerAdfLoaded" => Self::Loaded,
            "ScannerAdfProcessing" => Self::Processing,
            other => AdfFault::from_token(other)
                .map_or_else(|| Self::Unknown(sanitise_token(other)), Self::Fault),
        }
    }

    /// The feeder reading this state gives, if it gives one. Processing,
    /// the faults, unknown and missing states give none: they never start a
    /// scan and never end a jam.
    #[must_use]
    pub fn feeder(&self) -> Option<Feeder> {
        match self {
            Self::Empty => Some(Feeder::Empty),
            Self::Loaded => Some(Feeder::Loaded),
            Self::Processing | Self::Fault(_) | Self::Unknown(_) | Self::Missing => None,
        }
    }
}

/// The `AdfState` values of the eSCL standard that report a fault of the
/// feeder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdfFault {
    /// `ScannerAdfJam`.
    Jam,
    /// `ScannerAdfMispick`.
    Mispick,
    /// `ScannerAdfHatchOpen`.
    HatchOpen,
    /// `ScannerAdfDuplexPageTooShort`.
    DuplexPageTooShort,
    /// `ScannerAdfDuplexPageTooLong`.
    DuplexPageTooLong,
    /// `ScannerAdfMultipickDetected`.
    MultipickDetected,
    /// `ScannerAdfInputTrayFailed`.
    InputTrayFailed,
    /// `ScannerAdfInputTrayOverloaded`.
    InputTrayOverloaded,
}

impl AdfFault {
    /// The fault a standard token names.
    #[must_use]
    pub fn from_token(token: &str) -> Option<Self> {
        Some(match token {
            "ScannerAdfJam" => Self::Jam,
            "ScannerAdfMispick" => Self::Mispick,
            "ScannerAdfHatchOpen" => Self::HatchOpen,
            "ScannerAdfDuplexPageTooShort" => Self::DuplexPageTooShort,
            "ScannerAdfDuplexPageTooLong" => Self::DuplexPageTooLong,
            "ScannerAdfMultipickDetected" => Self::MultipickDetected,
            "ScannerAdfInputTrayFailed" => Self::InputTrayFailed,
            "ScannerAdfInputTrayOverloaded" => Self::InputTrayOverloaded,
            _ => return None,
        })
    }

    /// What the fault is, in plain words, to follow "the scanner reports".
    #[must_use]
    pub fn describe(self) -> &'static str {
        match self {
            Self::Jam => "a paper jam in the feeder",
            Self::Mispick => "that the feeder failed to pick up a sheet",
            Self::HatchOpen => "that the feeder cover is open",
            Self::DuplexPageTooShort => "that a sheet is too short for two-sided scanning",
            Self::DuplexPageTooLong => "that a sheet is too long for two-sided scanning",
            Self::MultipickDetected => "that the feeder picked up more than one sheet at once",
            Self::InputTrayFailed => "a fault in the feeder's input tray",
            Self::InputTrayOverloaded => "that the feeder's input tray is overloaded",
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

/// Where to ask: a numeric socket address (an IPv6 link-local one keeps its
/// interface) with the HTTPS port (443 on the ES-C320W, `_uscan._tcp`).
/// Never a name: nothing here goes through a resolver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target {
    pub addr: SocketAddr,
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

    /// The certificate fingerprint pinned by the latest successful status
    /// request, if that request was the first contact (enrolment). Taken:
    /// it is given once.
    fn take_enrolment(&mut self) -> Option<Fingerprint> {
        None
    }

    /// The certificate fingerprint verified by the latest successful status
    /// request.
    fn verified_fingerprint(&self) -> Option<Fingerprint> {
        None
    }
}

/// A copy of a string that came off the network (a protocol token, a device
/// error code, a Bonjour name), safe to log: printable ASCII kept as it is,
/// every other byte written as `\xNN` (and a backslash as `\\`, so the
/// rendering is unambiguous), and the result at most [`MAX_TOKEN_CHARS`]
/// characters, ending in `...` when it was cut. No control character (CR or
/// LF included) and no look-alike character reaches a log line.
#[must_use]
pub fn render_untrusted(raw: &str) -> String {
    render_untrusted_bytes(raw.as_bytes())
}

/// [`render_untrusted`] of raw bytes.
#[must_use]
pub fn render_untrusted_bytes(raw: &[u8]) -> String {
    let piece = |b: u8| match b {
        b'\\' => "\\\\".to_owned(),
        0x20..=0x7E => char::from(b).to_string(),
        _ => format!("\\x{b:02X}"),
    };
    let whole: usize = raw.iter().map(|&b| piece(b).len()).sum();
    let room = if whole > MAX_TOKEN_CHARS {
        MAX_TOKEN_CHARS - 3
    } else {
        MAX_TOKEN_CHARS
    };
    let mut out = String::with_capacity(MAX_TOKEN_CHARS);
    for &b in raw {
        let p = piece(b);
        if out.len() + p.len() > room {
            break;
        }
        out.push_str(&p);
    }
    if whole > MAX_TOKEN_CHARS {
        out.push_str("...");
    }
    out
}

/// A protocol token as it is logged: [`render_untrusted`].
#[must_use]
pub fn sanitise_token(raw: &str) -> String {
    render_untrusted(raw)
}

#[cfg(test)]
mod tests;
