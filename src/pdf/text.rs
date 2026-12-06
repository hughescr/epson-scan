//! Text encoding for the glyphless font, and its `ToUnicode` map.
//!
//! The font is a Type 0 font with the `Identity-H` encoding, so a string is a
//! sequence of two-byte big-endian codes and a code is also the CID. The
//! writer chooses the codes so that one character is always one code (the
//! advance-width arithmetic in [`super::layout`] relies on that):
//!
//! * a character in the Basic Multilingual Plane uses its own scalar value
//!   (`U+0041` is code `0x0041`);
//! * a character outside the BMP gets a document-local code from the
//!   surrogate block `0xD800..=0xDFFF`. Rust strings never contain surrogate
//!   scalars, so these codes cannot collide with BMP characters. The first
//!   astral character used gets `0xD800`, the next `0xD801`, and so on, up to
//!   2048 distinct characters per document; beyond that a character is
//!   replaced by `U+FFFD`, so the page is still written;
//! * the `ToUnicode` map maps every code that was used back to its character.
//!   An astral code maps to the UTF-16 surrogate pair of its character
//!   (`<D800> <D83DDE00>`), which is how `ToUnicode` expresses a code point
//!   above `U+FFFF`.

use std::collections::HashMap;

use pdf_writer::types::{SystemInfo, UnicodeCmap};
use pdf_writer::{Name, Str};

/// First code used for characters outside the BMP.
const ASTRAL_BASE: u16 = 0xD800;
/// How many distinct astral characters one document can carry.
const ASTRAL_CAPACITY: usize = 0x800;
/// Stand-in for a character that cannot be given a code.
const REPLACEMENT: u16 = 0xFFFD;

/// Document-wide text encoder. One instance serves every page so that the
/// `ToUnicode` map written at the end covers all of them.
pub struct Codec {
    /// One bit per BMP code used so far.
    bmp_used: Vec<u64>,
    /// Astral characters in order of first use; index = code - `ASTRAL_BASE`.
    astral: Vec<char>,
    astral_index: HashMap<char, u16>,
}

impl Codec {
    /// An encoder with nothing used yet.
    #[must_use]
    pub fn new() -> Self {
        Self {
            bmp_used: vec![0; 1024],
            astral: Vec::new(),
            astral_index: HashMap::new(),
        }
    }

    /// Append the codes for `text` to `out` (two bytes per character, big
    /// endian) and return the number of codes appended.
    pub fn encode(&mut self, text: &str, out: &mut Vec<u8>) -> usize {
        out.reserve(text.len() * 2);
        let mut count = 0;
        for ch in text.chars() {
            let code = match u16::try_from(u32::from(ch)) {
                Ok(code) => {
                    self.bmp_used[usize::from(code >> 6)] |= 1 << (code & 63);
                    code
                }
                Err(_) => self.astral_code(ch),
            };
            out.extend_from_slice(&code.to_be_bytes());
            count += 1;
        }
        count
    }

    /// The document-local code for a character outside the BMP.
    fn astral_code(&mut self, ch: char) -> u16 {
        if let Some(&code) = self.astral_index.get(&ch) {
            return code;
        }
        let Some(code) = u16::try_from(self.astral.len())
            .ok()
            .filter(|_| self.astral.len() < ASTRAL_CAPACITY)
            .map(|i| ASTRAL_BASE + i)
        else {
            // Out of codes: fall back to U+FFFD, itself a BMP code.
            self.bmp_used[usize::from(REPLACEMENT >> 6)] |= 1 << (REPLACEMENT & 63);
            return REPLACEMENT;
        };
        self.astral.push(ch);
        self.astral_index.insert(ch, code);
        code
    }

    /// The `ToUnicode` map covering every code used so far.
    #[must_use]
    pub fn to_unicode_cmap(&self) -> Vec<u8> {
        let info = SystemInfo {
            registry: Str(b"Adobe"),
            ordering: Str(b"UCS"),
            supplement: 0,
        };
        let mut cmap = UnicodeCmap::new(Name(b"Adobe-Identity-UCS"), info);
        for (word_index, &word) in self.bmp_used.iter().enumerate() {
            for bit in 0..64u16 {
                if word & (1 << bit) == 0 {
                    continue;
                }
                let code = u16::try_from(word_index).map_or(0, |w| (w << 6) | bit);
                if let Some(ch) = char::from_u32(u32::from(code)) {
                    cmap.pair(code, ch);
                }
            }
        }
        for (i, &ch) in (0..).zip(&self.astral) {
            cmap.pair(ASTRAL_BASE + i, ch);
        }
        cmap.finish().into_vec()
    }
}

impl Default for Codec {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse the `bfchar` entries of a `ToUnicode` map into code -> string.
    fn parse_cmap(cmap: &[u8]) -> HashMap<u16, String> {
        let text = std::str::from_utf8(cmap).unwrap();
        let mut map = HashMap::new();
        let mut in_char = false;
        for line in text.lines() {
            match line.trim() {
                "endbfchar" => in_char = false,
                l if l.ends_with("beginbfchar") => in_char = true,
                l if in_char => {
                    let mut parts = l.split_whitespace();
                    let src = parts.next().unwrap().trim_matches(['<', '>']);
                    let dst = parts.next().unwrap().trim_matches(['<', '>']);
                    assert!(parts.next().is_none(), "{l}");
                    let code = u16::from_str_radix(src, 16).unwrap();
                    let units: Vec<u16> = (0..dst.len())
                        .step_by(4)
                        .map(|i| u16::from_str_radix(&dst[i..i + 4], 16).unwrap())
                        .collect();
                    map.insert(code, String::from_utf16(&units).unwrap());
                }
                _ => {}
            }
        }
        map
    }

    /// Decode encoded bytes the way a viewer would, through the map.
    fn extract(bytes: &[u8], map: &HashMap<u16, String>) -> String {
        assert_eq!(bytes.len() % 2, 0);
        bytes
            .chunks(2)
            .map(|c| map[&u16::from_be_bytes([c[0], c[1]])].as_str())
            .collect()
    }

    fn encode(codec: &mut Codec, s: &str) -> (Vec<u8>, usize) {
        let mut out = Vec::new();
        let n = codec.encode(s, &mut out);
        (out, n)
    }

    #[test]
    fn latin_text_is_two_byte_big_endian_scalar_values() {
        let mut c = Codec::new();
        let (bytes, n) = encode(&mut c, "Hi");
        assert_eq!(bytes, [0x00, 0x48, 0x00, 0x69]);
        assert_eq!(n, 2);
    }

    #[test]
    fn encode_appends_and_empty_text_adds_nothing() {
        let mut c = Codec::new();
        let mut out = vec![0xAA];
        assert_eq!(c.encode("", &mut out), 0);
        assert_eq!(out, [0xAA]);
        assert_eq!(c.encode("a", &mut out), 1);
        assert_eq!(out, [0xAA, 0x00, 0x61]);
    }

    #[test]
    fn non_latin_text_uses_its_own_scalar_values() {
        let mut c = Codec::new();
        let (bytes, n) = encode(&mut c, "Пр日本");
        assert_eq!(bytes, [0x04, 0x1F, 0x04, 0x40, 0x65, 0xE5, 0x67, 0x2C]);
        assert_eq!(n, 4);
    }

    #[test]
    fn a_non_bmp_character_is_one_code_from_the_surrogate_block() {
        let mut c = Codec::new();
        // U+1F600 and U+1D11E (musical G clef); the first gets D800, the
        // second D801, and a repeat reuses its code.
        let (bytes, n) = encode(&mut c, "a\u{1F600}b\u{1D11E}\u{1F600}");
        assert_eq!(n, 5);
        assert_eq!(
            bytes,
            [0x00, 0x61, 0xD8, 0x00, 0x00, 0x62, 0xD8, 0x01, 0xD8, 0x00]
        );
    }

    #[test]
    fn the_cmap_maps_non_bmp_codes_to_surrogate_pairs() {
        let mut c = Codec::new();
        encode(&mut c, "a\u{1F600}");
        let cmap = String::from_utf8(c.to_unicode_cmap()).unwrap();
        assert!(cmap.contains("<D800> <D83DDE00>"), "{cmap}");
        assert!(cmap.contains("<0061> <0061>"), "{cmap}");
    }

    #[test]
    fn the_cmap_declares_a_two_byte_codespace() {
        let cmap = String::from_utf8(Codec::new().to_unicode_cmap()).unwrap();
        assert!(cmap.contains("begincmap"), "{cmap}");
        assert!(cmap.contains("<0000> <FFFF>"), "{cmap}");
        assert!(cmap.contains("endcmap"), "{cmap}");
    }

    #[test]
    fn extracting_through_the_cmap_returns_the_original_text() {
        let mut c = Codec::new();
        let samples = [
            "Hello, world",
            "Привет мир",
            "日本語のテキスト",
            "مرحبا",
            "naïve café ½ € ™",
            "emoji \u{1F600}\u{1F680} and clef \u{1D11E}",
            "(parens) \\ and \u{0}NUL",
        ];
        let encoded: Vec<Vec<u8>> = samples.iter().map(|s| encode(&mut c, s).0).collect();
        let map = parse_cmap(&c.to_unicode_cmap());
        for (s, bytes) in samples.iter().zip(&encoded) {
            assert_eq!(&extract(bytes, &map), s);
        }
    }

    #[test]
    fn at_most_one_hundred_entries_per_bfchar_section() {
        let mut c = Codec::new();
        let many: String = ('\u{4E00}'..).take(350).collect();
        encode(&mut c, &many);
        let cmap = String::from_utf8(c.to_unicode_cmap()).unwrap();
        for line in cmap.lines().filter(|l| l.ends_with("beginbfchar")) {
            let n: usize = line.split_whitespace().next().unwrap().parse().unwrap();
            assert!(n <= 100, "{line}");
        }
        assert_eq!(parse_cmap(cmap.as_bytes()).len(), 350);
    }

    #[test]
    fn running_out_of_astral_codes_substitutes_the_replacement_character() {
        let mut c = Codec::new();
        let all: String = ('\u{10000}'..).take(ASTRAL_CAPACITY + 5).collect();
        let (bytes, n) = encode(&mut c, &all);
        assert_eq!(n, ASTRAL_CAPACITY + 5);
        assert_eq!(&bytes[bytes.len() - 2..], [0xFF, 0xFD]);
        let map = parse_cmap(&c.to_unicode_cmap());
        assert_eq!(map[&0xFFFD], "\u{FFFD}");
        assert_eq!(map[&0xD800], "\u{10000}");
        assert_eq!(map[&0xDFFF], "\u{107FF}");
    }
}
