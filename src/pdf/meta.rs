//! The document's own metadata: the information dictionary, the XMP packet,
//! the catalog's language and the trailer's file identifier.
//!
//! What is recorded, and nothing else:
//!
//! | Where | Entry | Value |
//! |---|---|---|
//! | Info | `/Title` | the document's title ([`Metadata::title`]) |
//! | Info | `/CreationDate`, `/ModDate` | the scan time, with its UTC offset |
//! | Info | `/Producer` | `scand <crate version>` ([`producer`]) |
//! | Info | `/Keywords` | `scan` ([`KEYWORDS`]) |
//! | XMP | `xmp:CreatorTool` | `scand` ([`CREATOR`]) |
//! | Catalog | `/Lang` | a BCP 47 tag, only if given ([`Metadata::lang`]) |
//! | Catalog | `/Metadata` | the XMP packet, uncompressed |
//! | Trailer | `/ID` | two identical random 16-byte strings |
//!
//! There is no `/Author`, no `/Subject` and, deliberately, no `/Creator`, and
//! nothing about the network, the scanner's address or serial number, the host
//! or the user. Measured with `mdimport -t -d2` on Spotlight's PDF importer:
//! an information dictionary `/Creator` becomes both `kMDItemCreator` and
//! `kMDItemAuthors` (so `scand` would be shown as the document's author, and
//! nothing keeps `kMDItemCreator` without `kMDItemAuthors`); `/Producer`
//! becomes `kMDItemEncodingApplications` (`scand <version>`, which says what
//! made the file); `xmp:CreatorTool` is not read at all, so it stays as the
//! standard place to name the tool. The XMP packet ([`Metadata::xmp`]) says
//! the same things as the information dictionary otherwise (`dc:title`,
//! `xmp:CreateDate`, `xmp:ModifyDate`, `pdf:Producer`, `pdf:Keywords`, and
//! `dc:language` with the catalog's `/Lang`); the two are built from one
//! [`Metadata`] so that they cannot disagree.
//!
//! Text strings are written by `pdf_writer`'s `TextStr`: printable ASCII as
//! a literal string with parentheses and backslashes escaped, anything else
//! as UTF-16BE with a byte order mark.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::{DateTime, FixedOffset, Local};
use ring::rand::{SecureRandom, SystemRandom};

/// `xmp:CreatorTool` (and the name in [`producer`]). Never the information
/// dictionary's `/Creator`, which Spotlight shows as the author.
pub const CREATOR: &str = "scand";

/// `/Keywords` and `pdf:Keywords`.
pub const KEYWORDS: &str = "scan";

/// The title of a document that has no description.
pub const UNTITLED: &str = "Scan";

/// `/Producer` and `pdf:Producer`: the program and its crate version.
#[must_use]
pub fn producer() -> String {
    format!("{CREATOR} {}", env!("CARGO_PKG_VERSION"))
}

/// What a PDF says about itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Metadata {
    /// The title: the document's description alone (no date), `Scan` if it
    /// has none, or the name the user gave.
    pub title: String,
    /// The scan time, with the local UTC offset it was made under; both
    /// `/CreationDate` and `/ModDate`.
    pub created: DateTime<FixedOffset>,
    /// A BCP 47 language tag for the text, only when it is known for certain;
    /// otherwise the catalog has no `/Lang`.
    pub lang: Option<String>,
}

impl Metadata {
    /// Metadata with the given title and scan time and no language.
    #[must_use]
    pub fn new(title: impl Into<String>, created: DateTime<FixedOffset>) -> Self {
        Self {
            title: title.into(),
            created,
            lang: None,
        }
    }

    /// The title [`UNTITLED`] and the time now, in the system's time zone:
    /// for a document that was not scanned by a job (`scand process`).
    #[must_use]
    pub fn untitled_now() -> Self {
        Self::new(UNTITLED, Local::now().fixed_offset())
    }

    /// The date as a PDF date string: `D:YYYYMMDDHHmmSS+HH'mm'`.
    #[must_use]
    pub fn pdf_date(&self) -> String {
        let offset = self.created.offset().local_minus_utc();
        let sign = if offset < 0 { '-' } else { '+' };
        let magnitude = offset.unsigned_abs();
        format!(
            "D:{}{sign}{:02}'{:02}'",
            self.created.format("%Y%m%d%H%M%S"),
            magnitude / 3600,
            magnitude % 3600 / 60
        )
    }

    /// The date as an XMP (ISO 8601) date: `YYYY-MM-DDTHH:MM:SS+HH:MM`.
    #[must_use]
    pub fn iso_date(&self) -> String {
        self.created.format("%Y-%m-%dT%H:%M:%S%:z").to_string()
    }

    /// The XMP packet, as UTF-8 bytes, to be written uncompressed.
    #[must_use]
    pub fn xmp(&self) -> Vec<u8> {
        let title = escape_xml(&self.title);
        let created = self.iso_date();
        let producer = escape_xml(&producer());
        let mut x = String::with_capacity(1024);
        // `begin` holds the byte order mark, as the XMP packet wrapper asks.
        let _ = write!(
            x,
            "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n\
             <x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n\
             <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
             <rdf:Description rdf:about=\"\" \
             xmlns:dc=\"http://purl.org/dc/elements/1.1/\" \
             xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\" \
             xmlns:pdf=\"http://ns.adobe.com/pdf/1.3/\">\n\
             <dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">{title}</rdf:li></rdf:Alt></dc:title>\n"
        );
        if let Some(lang) = &self.lang {
            let _ = writeln!(
                x,
                "<dc:language><rdf:Bag><rdf:li>{}</rdf:li></rdf:Bag></dc:language>",
                escape_xml(lang)
            );
        }
        let _ = write!(
            x,
            "<xmp:CreateDate>{created}</xmp:CreateDate>\n\
             <xmp:ModifyDate>{created}</xmp:ModifyDate>\n\
             <xmp:CreatorTool>{CREATOR}</xmp:CreatorTool>\n\
             <pdf:Producer>{producer}</pdf:Producer>\n\
             <pdf:Keywords>{KEYWORDS}</pdf:Keywords>\n\
             </rdf:Description>\n\
             </rdf:RDF>\n\
             </x:xmpmeta>\n\
             <?xpacket end=\"w\"?>"
        );
        x.into_bytes()
    }
}

/// `text` for XML character data and attribute values: the five markup
/// characters are written as entities and characters XML 1.0 cannot hold
/// (control characters other than tab, line feed and carriage return) are
/// dropped.
#[must_use]
pub fn escape_xml(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\t' | '\n' | '\r' => out.push(c),
            c if c.is_control() || matches!(c, '\u{fffe}' | '\u{ffff}') => {}
            c => out.push(c),
        }
    }
    out
}

/// A random 16-byte file identifier for the trailer's `/ID`. It comes from
/// the system's random source through `ring` (the crate's crypto provider);
/// should that fail, from a SHA-256 of the clock, the process and a counter,
/// which still differs between documents.
#[must_use]
pub fn document_id() -> [u8; 16] {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut id = [0_u8; 16];
    if SystemRandom::new().fill(&mut id).is_ok() {
        return id;
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seed = format!(
        "{nanos}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    );
    let digest = ring::digest::digest(&ring::digest::SHA256, seed.as_bytes());
    id.copy_from_slice(&digest.as_ref()[..16]);
    id
}

/// `bytes` as lowercase hexadecimal.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

#[cfg(test)]
mod tests;
