//! `scand probe <host> [--record <file>]`: a read-only look at a scanner.
//!
//! The probe takes the job lock, enters ESC/I-2 mode, runs `INFO`, `CAPA` and
//! `STAT`, prints each token of the replies with its items, and closes. It
//! never sends `PARA` or `TRDT`, so it cannot feed paper or start a scan.
//!
//! Printed form, one token per line, two spaces of indent. Each reply has two
//! regions: the token region of the 64-byte reply (printed, labelled `reply
//! tokens`, only if it holds any token besides `#---` filler) and the data
//! block (always printed, labelled `data`):
//!
//! ```text
//! INFO data (304 bytes)
//!   ADF 'TYPE' 'FEED'          codes in single quotes (spaces matter)
//!   ADF 'AREA' 850 1550        numbers in decimal; hex items as 0x1f
//!   PRD blob[8] 45 53 2d ...   blobs: length, first eight bytes in hex
//!   AFM                        a token with no value
//! ```
//!
//! # `--record`
//!
//! `--record <file>` writes a transcript (see [`super::transcript`]) of the
//! session. The file is created only after the connection succeeded and only
//! if it does not exist (create-new): an existing file is never overwritten.
//! A transcript write failure never disturbs the probe: the probe finishes and
//! closes the session first, then the failure is reported on stderr and the
//! exit code is 1.
//!
//! This module holds all the logic so it can be tested; `main` only passes
//! the command line in.

use std::ffi::{OsStr, OsString};
use std::fmt::{self, Write as _};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::session::{Query, Response, Session, SessionError};
use super::token::{Item, TokenError, Tokens};
use super::transcript::Recording;

/// The ESC/I-2 TCP port.
pub const PORT: u16 = 1865;
/// Connect, read and write timeout of the probe.
pub const TIMEOUT: Duration = Duration::from_secs(5);

const USAGE: &str = "usage: scand probe <host> [--record <file>]";

/// Bytes of a blob shown in hex.
const BLOB_PREVIEW: usize = 8;

/// Parsed arguments of `scand probe`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeArgs {
    pub host: String,
    /// Where to write a transcript of the session, if asked.
    pub record: Option<PathBuf>,
}

/// `arg` without `prefix`, as an `OsStr` (the rest may be non-UTF-8).
fn strip_prefix_os<'a>(arg: &'a OsStr, prefix: &str) -> Option<&'a OsStr> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        arg.as_bytes()
            .strip_prefix(prefix.as_bytes())
            .map(OsStr::from_bytes)
    }
    #[cfg(not(unix))]
    {
        arg.to_str()?.strip_prefix(prefix).map(OsStr::new)
    }
}

/// Parse the arguments after `probe`: one host, and `--record <file>` (or
/// `--record=<file>`) before or after it.
///
/// The arguments are taken as the operating system gave them: the host must
/// be valid UTF-8 (it is a name to resolve), the record path may be anything.
/// The value after a separate `--record` may not start with `--`, which is
/// far more likely a forgotten file name than a file; `--record=--odd` names
/// such a file explicitly.
///
/// # Errors
/// A message ending with the usage line, for a missing, extra or non-UTF-8
/// host, a missing or repeated `--record` value, or an unknown flag.
pub fn parse_args(args: &[OsString]) -> Result<ProbeArgs, String> {
    let fail = |why: &str| Err(format!("scand: {why}\n{USAGE}"));
    let mut host: Option<String> = None;
    let mut record: Option<PathBuf> = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let value: Option<&OsStr> = if arg == "--record" {
            match it.next() {
                Some(v) if v.as_encoded_bytes().starts_with(b"--") => {
                    return fail("--record needs a file name, not an option");
                }
                Some(v) => Some(v.as_os_str()),
                None => return fail("--record needs a file name"),
            }
        } else {
            strip_prefix_os(arg, "--record=")
        };
        if let Some(value) = value {
            if value.is_empty() {
                return fail("--record needs a file name");
            }
            if record.replace(PathBuf::from(value)).is_some() {
                return fail("--record given twice");
            }
        } else if arg.as_encoded_bytes().starts_with(b"-") {
            return fail(&format!("unknown option '{}'", arg.display()));
        } else {
            let Some(name) = arg.to_str() else {
                return fail("the host name is not valid UTF-8");
            };
            if name.is_empty() || host.replace(name.to_string()).is_some() {
                return fail("expected exactly one host");
            }
        }
    }
    match host {
        Some(host) => Ok(ProbeArgs { host, record }),
        None => fail("expected exactly one host"),
    }
}

/// What can stop a probe.
#[derive(Debug)]
pub enum ProbeError {
    Session(SessionError),
    /// A reply's tokens could not be parsed.
    Token(TokenError),
    /// Writing the report failed.
    Output(io::Error),
}

impl fmt::Display for ProbeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Session(e) => write!(f, "{e}"),
            Self::Token(e) => write!(f, "unreadable reply tokens: {e}"),
            Self::Output(e) => write!(f, "cannot write output: {e}"),
        }
    }
}

impl std::error::Error for ProbeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Session(e) => Some(e),
            Self::Token(e) => Some(e),
            Self::Output(e) => Some(e),
        }
    }
}

impl From<SessionError> for ProbeError {
    fn from(e: SessionError) -> Self {
        Self::Session(e)
    }
}

impl From<io::Error> for ProbeError {
    fn from(e: io::Error) -> Self {
        Self::Output(e)
    }
}

/// A code's four bytes, printable ones as themselves, the rest as `\xNN`.
fn push_code(out: &mut String, code: [u8; 4]) {
    out.push('\'');
    for b in code {
        match b {
            b'\'' => out.push_str("\\'"),
            b'\\' => out.push_str("\\\\"),
            0x20..=0x7e => out.push(char::from(b)),
            _ => {
                let _ = write!(out, "\\x{b:02x}");
            }
        }
    }
    out.push('\'');
}

fn push_item(out: &mut String, item: &Item<'_>) {
    match item {
        Item::Code(code) => push_code(out, *code),
        Item::Decimal(n) => {
            let _ = write!(out, "{n}");
        }
        Item::Int(n) => {
            let _ = write!(out, "{n}");
        }
        Item::Hex(n) => {
            let _ = write!(out, "{n:#x}");
        }
        Item::Blob(bytes) => {
            let _ = write!(out, "blob[{}]", bytes.len());
            for b in bytes.iter().take(BLOB_PREVIEW) {
                let _ = write!(out, " {b:02x}");
            }
            if bytes.len() > BLOB_PREVIEW {
                out.push_str(" ...");
            }
        }
    }
}

/// Print every token of `data` with its items, one per line (see the module
/// documentation). An empty block prints `(no tokens)`. On a token error the
/// tokens before it are printed, then a `!` line, then the error is returned.
///
/// # Errors
/// [`ProbeError::Token`] for unparseable tokens; [`ProbeError::Output`] if
/// `out` fails.
pub fn write_tokens(data: &[u8], out: &mut dyn Write) -> Result<(), ProbeError> {
    let mut any = false;
    let mut line = String::new();
    for token in Tokens::new(data) {
        let token = match token {
            Ok(t) => t,
            Err(e) => {
                writeln!(out, "  ! {e}")?;
                return Err(ProbeError::Token(e));
            }
        };
        any = true;
        line.clear();
        line.push_str("  ");
        line.push_str(&String::from_utf8_lossy(&token.name));
        for item in token.value.items() {
            match item {
                Ok(item) => {
                    line.push(' ');
                    push_item(&mut line, &item);
                }
                Err(e) => {
                    writeln!(out, "  ! {e}")?;
                    return Err(ProbeError::Token(e));
                }
            }
        }
        line.push('\n');
        out.write_all(line.as_bytes())?;
    }
    if !any {
        writeln!(out, "  (no tokens)")?;
    }
    Ok(())
}

fn print_block(label: &str, data: &[u8], out: &mut dyn Write) -> Result<(), ProbeError> {
    writeln!(out, "{label} ({} bytes)", data.len())?;
    write_tokens(data, out)
}

/// Print both regions of a reply: the token region of the 64-byte reply if it
/// holds any token (it is normally all filler), then the data block.
fn print_response(name: &str, response: &Response, out: &mut dyn Write) -> Result<(), ProbeError> {
    if Tokens::new(&response.body).next().is_some() {
        print_block(&format!("{name} reply tokens"), &response.body, out)?;
    }
    print_block(&format!("{name} data"), &response.data, out)
}

fn probe_session<T: Read + Write>(
    session: &mut Session<T>,
    out: &mut dyn Write,
) -> Result<(), ProbeError> {
    for query in [Query::Info, Query::Capa, Query::Stat] {
        let response = session.query(query)?;
        print_response(query.name(), &response, out)?;
    }
    out.flush()?;
    Ok(())
}

/// Run the probe over an already connected transport: open, `INFO`, `CAPA`,
/// `STAT`, close, printing to `out`. The session is closed (`FIN `, unlock)
/// whatever happens; the first error is returned.
///
/// # Errors
/// See [`ProbeError`].
pub fn run_probe<T: Read + Write>(io: T, out: &mut dyn Write) -> Result<(), ProbeError> {
    let mut session = Session::open(io)?;
    let result = probe_session(&mut session, out);
    let closed = session.close();
    result?;
    closed?;
    Ok(())
}

/// Connect to `host` on [`PORT`] with [`TIMEOUT`] as connect, read and write
/// timeout, trying each address the name resolves to.
///
/// # Errors
/// Name resolution or connection failure (the last address's error).
pub fn connect_tcp(host: &str) -> io::Result<TcpStream> {
    let mut last = None;
    for addr in (host, PORT).to_socket_addrs()? {
        match TcpStream::connect_timeout(&addr, TIMEOUT) {
            Ok(stream) => {
                stream.set_read_timeout(Some(TIMEOUT))?;
                stream.set_write_timeout(Some(TIMEOUT))?;
                stream.set_nodelay(true)?;
                return Ok(stream);
            }
            Err(e) => last = Some(e),
        }
    }
    Err(last.unwrap_or_else(|| {
        io::Error::new(io::ErrorKind::NotFound, "host resolved to no addresses")
    }))
}

fn probe_command<C, T, L, W>(
    args: &ProbeArgs,
    out: &mut dyn Write,
    err: &mut dyn Write,
    connect: C,
    open_log: L,
) -> u8
where
    C: FnOnce(&str) -> io::Result<T>,
    T: Read + Write,
    L: FnOnce(&Path) -> io::Result<W>,
    W: Write,
{
    let host = args.host.as_str();
    // Connect first: the transcript file exists only if there is a session to
    // record. A failure below this point has not sent anything to the scanner.
    let io = match connect(host) {
        Ok(io) => io,
        Err(e) => {
            let _ = writeln!(err, "scand: cannot connect to {host}:{PORT}: {e}");
            return 1;
        }
    };
    let Some(path) = &args.record else {
        return match run_probe(io, out) {
            Ok(()) => 0,
            Err(e) => {
                let _ = writeln!(err, "scand: probe of {host} failed: {e}");
                1
            }
        };
    };
    let log = match open_log(path) {
        Ok(log) => log,
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            let _ = writeln!(
                err,
                "scand: {} already exists; not overwriting it (remove it or pick another file)",
                path.display()
            );
            return 1;
        }
        Err(e) => {
            let _ = writeln!(err, "scand: cannot create {}: {e}", path.display());
            return 1;
        }
    };
    let mut recording = Recording::new(io, log);
    if let Err(e) = recording.comment("scand probe transcript (see esci2::transcript)") {
        let _ = writeln!(err, "scand: cannot write {}: {e}", path.display());
        return 1;
    }
    // The recording is borrowed, so its log error survives the session.
    let result = run_probe(&mut recording, out);
    let log_error = recording.take_log_error();
    let mut code = 0;
    if let Err(e) = result {
        let _ = writeln!(err, "scand: probe of {host} failed: {e}");
        code = 1;
    }
    if let Some(e) = log_error {
        let _ = writeln!(
            err,
            "scand: the transcript {} is incomplete: {e}",
            path.display()
        );
        code = 1;
    }
    code
}

/// Open a transcript file for writing, failing if it already exists.
fn create_new(path: &Path) -> io::Result<File> {
    OpenOptions::new().write(true).create_new(true).open(path)
}

/// The `scand` command line (everything after the program name, which must
/// not be empty): `probe <host> [--record <file>]`. Returns the exit code:
/// 0 success, 1 failure (including a transcript that could not be written in
/// full, even if the probe itself succeeded), 2 usage error. `connect` opens
/// the transport to a host; production passes [`connect_tcp`]. The arguments
/// are `OsString`s as the operating system gave them (see [`parse_args`]).
pub fn run<C, T>(args: &[OsString], out: &mut dyn Write, err: &mut dyn Write, connect: C) -> u8
where
    C: FnOnce(&str) -> io::Result<T>,
    T: Read + Write,
{
    if args.first().map(OsString::as_os_str) != Some(OsStr::new("probe")) {
        let _ = writeln!(err, "{USAGE}");
        return 2;
    }
    match parse_args(&args[1..]) {
        Ok(parsed) => probe_command(&parsed, out, err, connect, create_new),
        Err(message) => {
            let _ = writeln!(err, "{message}");
            2
        }
    }
}

#[cfg(test)]
mod tests;
