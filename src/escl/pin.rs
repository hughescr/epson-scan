//! The certificate pin of the scanner.
//!
//! The scanner's certificate is self-signed, so there is no CA to check it
//! against. The first certificate seen (and only after it carried a good
//! status reply) is recorded here, and every later connection must present
//! the same one: trust on first use, as SSH does. With `scanner_fingerprint`
//! configured, first contact must present that certificate instead (no trust
//! on first use). The file is JSON, `{"version":1,"sha256":"<64 hex
//! digits>"}`, owner-only, and never replaced by the program: to accept a
//! new certificate (re-enrolment), the owner deletes the file.
//!
//! # Trust
//!
//! The pin's directory is created owner-only (0700) and must be owned by
//! this user and not writable by group or others. The pin itself is opened
//! without following a symlink and must be a regular file of at most
//! [`MAX_PIN_BYTES`]: a symlink (dangling or not), a file that is not
//! regular, or one that is not a pin is an error, never "no pin", so a
//! damaged pin fails closed. A new pin is written whole to a uniquely named
//! private temporary file, flushed, and linked into place (which never
//! replaces an existing name); then the directory is flushed. When two
//! processes race, the loser reads the winner's pin and accepts it only if
//! it is the fingerprint it just verified.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

use crate::publish::fault::{self, Point};
use crate::publish::{
    create_private_file, current_uid, ensure_private_dir, read_regular_nofollow, sync_dir,
};

/// A SHA-256 fingerprint of a DER certificate.
pub type Fingerprint = [u8; 32];

/// The largest pin file read.
pub const MAX_PIN_BYTES: u64 = 4096;

/// The pin file: the fingerprint of the certificate seen on first contact.
#[derive(Debug, Clone)]
pub struct PinFile {
    path: PathBuf,
}

fn invalid(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.to_owned())
}

/// What storing a first-contact pin found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stored {
    /// This call wrote the pin.
    New,
    /// Another process wrote the same pin first.
    Same,
}

impl PinFile {
    #[must_use]
    pub fn new(path: &Path) -> Self {
        Self {
            path: path.to_path_buf(),
        }
    }

    /// The pin's path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    fn dir(&self) -> &Path {
        match self.path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        }
    }

    /// The pinned fingerprint, if there is one. Only a name that does not
    /// exist at all is "no pin".
    ///
    /// # Errors
    /// `PermissionDenied` for a symlink, a file that is not regular, or a
    /// directory that fails the trust checks; `InvalidData` for a file that
    /// is not a pin; the read's error otherwise.
    pub fn load(&self) -> io::Result<Option<Fingerprint>> {
        match crate::publish::check_private_dir(self.dir(), current_uid()) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        }
        let bytes = match read_regular_nofollow(&self.path, MAX_PIN_BYTES) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                // A dangling symlink is NotFound to an open that follows it,
                // and an error here: only a missing name is "no pin".
                return match fs::symlink_metadata(&self.path) {
                    Err(m) if m.kind() == io::ErrorKind::NotFound => Ok(None),
                    _ => Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "the pin file is not a regular file",
                    )),
                };
            }
            Err(e) => return Err(e),
        };
        let text = String::from_utf8(bytes).map_err(|_| invalid("not UTF-8"))?;
        let json: Value = serde_json::from_str(&text).map_err(|_| invalid("not JSON"))?;
        if json.get("version").and_then(Value::as_u64) != Some(1) {
            return Err(invalid("unknown pin file version"));
        }
        let hex = json
            .get("sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("no sha256"))?;
        from_hex(hex).map(Some).ok_or_else(|| invalid("bad sha256"))
    }

    /// Record the first-contact fingerprint. Never replaces a pin. See
    /// "Trust" in the module documentation.
    ///
    /// # Errors
    /// `AlreadyExists` if another pin is there (a different fingerprint), or
    /// the write's error.
    pub fn store_new(&self, fingerprint: &Fingerprint) -> io::Result<Stored> {
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        let uid = current_uid();
        ensure_private_dir(self.dir(), uid)?;
        let mut tmp = self.path.clone().into_os_string();
        tmp.push(format!(
            ".tmp{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        let tmp = PathBuf::from(tmp);
        let written = (|| {
            let mut file = create_private_file(&tmp)?;
            writeln!(
                file,
                "{{\"version\":1,\"sha256\":\"{}\"}}",
                to_hex(fingerprint)
            )?;
            file.sync_all()
        })();
        let linked = written.and_then(|()| fs::hard_link(&tmp, &self.path));
        let _ = fs::remove_file(&tmp);
        match linked {
            Ok(()) => {
                fault::hit(Point::SyncPinDir)?;
                sync_dir(self.dir())?;
                Ok(Stored::New)
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => match self.load()? {
                Some(winner) if winner == *fingerprint => Ok(Stored::Same),
                _ => Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "another certificate was pinned at the same time",
                )),
            },
            Err(e) => Err(e),
        }
    }
}

/// Lower-case hex of a fingerprint.
#[must_use]
pub fn to_hex(fingerprint: &Fingerprint) -> String {
    use std::fmt::Write as _;
    fingerprint
        .iter()
        .fold(String::with_capacity(64), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

/// A configured fingerprint: 64 hex digits, optionally in pairs separated
/// by colons (as `openssl x509 -fingerprint -sha256` prints it).
#[must_use]
pub fn parse_fingerprint(text: &str) -> Option<Fingerprint> {
    let digits: String = text.trim().chars().filter(|&c| c != ':').collect();
    from_hex(&digits.to_ascii_lowercase())
}

fn from_hex(hex: &str) -> Option<Fingerprint> {
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0_u8; 32];
    for (slot, pair) in out.iter_mut().zip(hex.as_bytes().chunks(2)) {
        let text = std::str::from_utf8(pair).ok()?;
        *slot = u8::from_str_radix(text, 16).ok()?;
    }
    Some(out)
}
