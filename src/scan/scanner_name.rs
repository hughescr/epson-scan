//! The scanner's make and model for the published file's
//! `kMDItemWhereFroms` ([`crate::filemeta`]): a strictly best-effort lookup
//! that never touches the scan.
//!
//! The scan session ([`super::acquire`]) does not ask the scanner what it is.
//! Nothing else in a session names the model (the welcome frame, the lock
//! reply and the `FS X` reply carry nothing of it; the eSCL status document
//! has only the states), and the product name (the `PRD` token) is in the
//! reply to `INFO`. So, once [`acquire`](super::acquire::acquire) has
//! returned (the scanner is released) and only if the job has sides to
//! publish, [`learn`] asks in a session of its own:
//!
//! 1. a new TCP connection to the same address and port, with timeouts of its
//!    own ([`CONNECT_TIMEOUT`], [`IO_TIMEOUT`]);
//! 2. the sequence `scand probe` already runs on the real scanner: welcome,
//!    lock, `FS X`, `INFO` (head, then its data), `FIN `, unlock
//!    ([`Session::open`], [`Session::info`], [`Session::close`]), and the
//!    connection is dropped;
//! 3. only the `PRD` token of the reply is parsed
//!    ([`product_name`], then
//!    [`scanner_label`]). The rest of the reply, which holds the serial
//!    number, is neither parsed, logged nor kept: the bytes are dropped as
//!    soon as the name is out of them. The name goes into the job's manifest
//!    ([`Spool::set_scanner`]), where the publish step and a recovered job
//!    find it.
//!
//! The answer, found or not, is remembered for the life of the process and
//! the address ([`NameCache`]), so the scanner is asked at most once per
//! process run. A failure of any kind (no connection, a refused lock, a
//! session error, a reply without a product name) leaves the attribute out
//! and is said once per process, in one line that holds no path and no reply
//! byte. It never changes the job's outcome, phase, exit status, warnings or
//! the scanner and link status [`acquire`](super::acquire::acquire) reported.
//!
//! The lookup session is not part of `--record`'s transcript: the recording
//! wraps the scan's connection only.
//!
//! # Time
//!
//! Worst case, for an unreachable or hung scanner: [`CONNECT_TIMEOUT`] to
//! connect (per resolved address, at most two), then a read of
//! [`IO_TIMEOUT`] for each of the welcome frame (a timeout there is
//! tolerated), the lock reply, and, as the session's clean-up after that
//! failure, the reply to `FIN `. Once per process and address. A scanner that
//! is merely busy answers the lock at once.

use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use super::outcome::ScanEnd;
use crate::esci2::session::{Session, SessionError};
use crate::esci2::token::product_name;
use crate::filemeta::scanner_label;
use crate::scan::job::OnFailure;
use crate::spool::Spool;

/// How long the lookup waits for its TCP connection. The scanner is on the
/// local network and has just finished a session; two seconds is far more
/// than it needs, and little to lose when it is gone.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);

/// How long the lookup waits for any read or write. The probe's replies to
/// `INFO` come back at once (the scan allows 60 s for `IMG ` replies, which
/// can be slow; nothing here can be).
pub const IO_TIMEOUT: Duration = Duration::from_secs(3);

/// At most this many of the addresses a name resolves to are tried.
const MAX_ADDRESSES: usize = 2;

/// What a lookup found out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Named {
    /// The make and model as the file's metadata carries them
    /// (`EPSON ES-C320W`), if the scanner gave them.
    pub label: Option<String>,
    /// One line for the log, on the one lookup per process and address that
    /// failed; never a path or any byte of a reply.
    pub failure: Option<String>,
}

impl Named {
    /// A scanner that named itself.
    #[must_use]
    pub fn known(label: &str) -> Self {
        Self {
            label: Some(label.to_owned()),
            failure: None,
        }
    }

    /// No name, and nothing to say about it.
    #[must_use]
    pub const fn unknown() -> Self {
        Self {
            label: None,
            failure: None,
        }
    }
}

/// What each address answered, kept for the life of the process.
pub struct NameCache {
    entries: Mutex<BTreeMap<String, Option<String>>>,
}

impl NameCache {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Mutex::new(BTreeMap::new()),
        }
    }

    /// The answer for `address`: remembered if it was asked before (a
    /// failure too, silently), otherwise from `ask`. Two threads asking for
    /// the same address take turns, so `ask` runs once.
    pub fn get(&self, address: &str, ask: impl FnOnce() -> Result<String, String>) -> Named {
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(known) = entries.get(address) {
            return Named {
                label: known.clone(),
                failure: None,
            };
        }
        let answer = ask();
        let named = match &answer {
            Ok(label) => Named::known(label),
            Err(why) => Named {
                label: None,
                failure: Some(why.clone()),
            },
        };
        entries.insert(address.to_owned(), answer.ok());
        named
    }
}

impl Default for NameCache {
    fn default() -> Self {
        Self::new()
    }
}

/// The process's answers.
static NAMES: NameCache = NameCache::new();

/// The scanner at `host:port`, as the process remembers it or, once, from the
/// scanner. The production lookup of `scand scan`.
#[must_use]
pub fn lookup(host: &str, port: u16) -> Named {
    NAMES.get(&format!("{host}:{port}"), || ask_host(host, port))
}

/// The scanner at `address`; the production lookup of the daemon.
#[must_use]
pub fn lookup_addr(address: SocketAddr) -> Named {
    NAMES.get(&address.to_string(), || ask_addr(address))
}

/// Resolve `host` and ask the first addresses it gives.
fn ask_host(host: &str, port: u16) -> Result<String, String> {
    let addresses = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("the name does not resolve ({})", e.kind()))?;
    let mut last = "the name resolves to no address".to_owned();
    for address in addresses.take(MAX_ADDRESSES) {
        match ask_addr(address) {
            Ok(label) => return Ok(label),
            Err(why) => last = why,
        }
    }
    Err(last)
}

/// Connect to `address` with the lookup's timeouts and ask there.
fn ask_addr(address: SocketAddr) -> Result<String, String> {
    let stream = connect(address).map_err(|e| format!("no connection ({})", e.kind()))?;
    ask(stream)
}

/// The lookup's connection: its own short timeouts.
fn connect(address: SocketAddr) -> io::Result<TcpStream> {
    let stream = TcpStream::connect_timeout(&address, CONNECT_TIMEOUT)?;
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    stream.set_nodelay(true)?;
    Ok(stream)
}

/// The session: open (welcome, lock, `FS X`), `INFO`, close (`FIN `,
/// unlock). The error is a short line without a reply byte in it.
fn ask<T: Read + Write>(io: T) -> Result<String, String> {
    let mut session = Session::open(io).map_err(|e| describe(&e))?;
    // The reply's data is looked at for its product name and dropped here;
    // nothing else of it is read.
    let label = session
        .info()
        .map(|data| product_name(&data).and_then(|name| scanner_label(&name)));
    // A failed `INFO` has closed the session already (and `close` is then a
    // no-op). The name is worth the same either way, so a failed release is
    // not a failure of the lookup.
    let _ = session.close();
    match label {
        Ok(Some(label)) => Ok(label),
        Ok(None) => Err("the scanner's reply has no usable product name".to_owned()),
        Err(e) => Err(describe(&e)),
    }
}

/// What went wrong, as a line that holds no byte of the scanner's reply.
fn describe(error: &SessionError) -> String {
    match error {
        SessionError::Io(e) => format!("the connection failed ({})", e.kind()),
        SessionError::LockRefused { .. } => "the scanner refused the lock".to_owned(),
        SessionError::Frame(_) | SessionError::Token(_) => "the reply was malformed".to_owned(),
        SessionError::Protocol(_) => "the scanner broke the protocol".to_owned(),
        _ => "the session failed".to_owned(),
    }
}

/// Whether the job will have a document to publish: sides were scanned, and
/// a scan that ended early is not left for a later resume.
#[must_use]
pub fn will_publish(spool: &Spool, end: &ScanEnd, on_failure: OnFailure) -> bool {
    spool.completed().count() > 0
        && !(matches!(end, ScanEnd::Failed(_)) && on_failure == OnFailure::KeepSpool)
}

/// After the scan: ask for the scanner's name with `ask` (a [`lookup`]) if
/// the job will publish, and record it in the manifest. Everything that goes
/// wrong is a line to `say` and nothing else; the job is not told.
pub fn learn(
    spool: &mut Spool,
    end: &ScanEnd,
    on_failure: OnFailure,
    ask: impl FnOnce() -> Named,
    say: &mut dyn FnMut(&str),
) {
    if !will_publish(spool, end, on_failure) {
        return;
    }
    let named = ask();
    if let Some(why) = named.failure {
        say(&format!(
            "the scanner's name is not known, so the file has no Where from: {why}"
        ));
    }
    if let Some(label) = named.label
        && spool.set_scanner(&label).is_err()
    {
        say("the manifest could not record the scanner's name");
    }
}

#[cfg(test)]
mod tests;
