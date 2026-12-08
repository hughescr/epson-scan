//! SHA-256 fingerprints: of page images (what a derived reading or geometry
//! was made from), of the reference's inputs (its generation id) and of
//! review items (their occurrence signatures).

use sha2::{Digest, Sha256};

/// Lower-case hex of `bytes`.
pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(char::from(DIGITS[usize::from(b >> 4)]));
        s.push(char::from(DIGITS[usize::from(b & 15)]));
    }
    s
}

/// The SHA-256 of `data`, as hex.
pub fn sha256_hex(data: &[u8]) -> String {
    hex(&Sha256::digest(data))
}

/// The SHA-256 of a file's bytes, as hex; `None` if it cannot be read.
pub fn file_sha256(path: &std::path::Path) -> Option<String> {
    std::fs::read(path).ok().map(|b| sha256_hex(&b))
}

/// An incremental hash of several fields; each field is length-prefixed, so
/// `("ab", "c")` and `("a", "bc")` differ.
#[derive(Clone, Default)]
pub struct Fields(Sha256);

impl Fields {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, field: &[u8]) -> &mut Self {
        self.0.update((field.len() as u64).to_le_bytes());
        self.0.update(field);
        self
    }

    pub fn add_str(&mut self, field: &str) -> &mut Self {
        self.add(field.as_bytes())
    }

    /// The full hex digest.
    pub fn hex(self) -> String {
        hex(&self.0.finalize())
    }

    /// The first 32 hex digits (128 bits).
    pub fn hex32(self) -> String {
        let mut h = self.hex();
        h.truncate(32);
        h
    }

    /// The raw digest.
    pub fn digest(self) -> [u8; 32] {
        self.0.finalize().into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_digest_and_field_boundaries() {
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        let mut a = Fields::new();
        a.add_str("ab").add_str("c");
        let mut b = Fields::new();
        b.add_str("a").add_str("bc");
        assert_ne!(a.hex32(), b.hex32());
    }
}
