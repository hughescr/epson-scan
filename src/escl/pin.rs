//! The certificate pin of the scanner.
//!
//! The scanner's certificate is self-signed, so there is no CA to check it
//! against. The first certificate seen (and only after it carried a good
//! status reply) is recorded here, and every later connection must present
//! the same one: trust on first use, as SSH does. The file is JSON,
//! `{"version":1,"sha256":"<64 hex digits>"}`, owner-only, and never
//! replaced by the program (to accept a new certificate, delete the file).

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use serde_json::Value;

/// A SHA-256 fingerprint of a DER certificate.
pub type Fingerprint = [u8; 32];

/// The pin file: the fingerprint of the certificate seen on first contact.
#[derive(Debug, Clone)]
pub struct PinFile {
    path: PathBuf,
}

fn invalid(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.to_owned())
}

impl PinFile {
    #[must_use]
    pub fn new(path: &Path) -> Self {
        Self {
            path: path.to_path_buf(),
        }
    }

    /// The pinned fingerprint, if there is one.
    ///
    /// # Errors
    /// The read's error, or `InvalidData` for a file that is not a pin.
    pub fn load(&self) -> io::Result<Option<Fingerprint>> {
        let text = match fs::read_to_string(&self.path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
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

    /// Record the first-contact fingerprint. Never replaces a pin.
    ///
    /// The pin is written whole to a private temporary file and then linked
    /// into place, so a crash never leaves a half-written pin under the real
    /// name, and an existing pin is never replaced.
    ///
    /// # Errors
    /// `AlreadyExists` if a pin file exists, else the write's error.
    pub fn store_new(&self, fingerprint: &Fingerprint) -> io::Result<()> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut tmp = self.path.clone().into_os_string();
        tmp.push(format!(".tmp{}", std::process::id()));
        let tmp = PathBuf::from(tmp);
        let _ = fs::remove_file(&tmp);
        let written = (|| {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&tmp)?;
            writeln!(
                file,
                "{{\"version\":1,\"sha256\":\"{}\"}}",
                to_hex(fingerprint)
            )?;
            file.sync_all()
        })();
        let linked = written.and_then(|()| fs::hard_link(&tmp, &self.path));
        let _ = fs::remove_file(&tmp);
        linked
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
