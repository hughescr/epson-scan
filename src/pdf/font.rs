//! The glyphless font program and its `CIDToGIDMap`.
//!
//! The invisible text layer needs a font that makes every character
//! extractable without drawing anything. It is a Type 0 / `Identity-H` /
//! `CIDFontType2` font, so the embedded program is a TrueType font. Ours is the
//! smallest valid one that has exactly one glyph, an empty `.notdef`, with a
//! fixed advance of [`ADVANCE`] / 1000 em. A `CIDToGIDMap` stream sends every
//! CID (0..=65535) to that glyph, and a `ToUnicode` map (see [`super::text`])
//! gives the text its meaning.
//!
//! The program has ten tables. All numbers are big-endian; `unitsPerEm` is
//! 1000, so font units are the same as the PDF's 1/1000 em glyph space.
//!
//! | tag    | bytes | content |
//! |--------|-------|---------|
//! | `OS/2` | 78    | version 0; weight 400, width 5, typographic and Windows ascent/descent = [`ASCENT`] / [`DESCENT`] |
//! | `cmap` | 36    | one format-4 subtable (platform 3, encoding 1) with only the `0xFFFF` end segment, so no character maps to a glyph |
//! | `glyf` | 12    | glyph 0: `numberOfContours = 0`, zero bounding box, padded to 4 bytes |
//! | `head` | 54    | `unitsPerEm` 1000, empty bounding box, long `loca` format, `checkSumAdjustment` set so the whole file sums to `0xB1B0AFBA` |
//! | `hhea` | 36    | ascender 800, descender -200, no line gap, one long metric |
//! | `hmtx` | 4     | glyph 0: advance 500, left side bearing 0 |
//! | `loca` | 8     | long format: offsets 0 and 12 |
//! | `maxp` | 32    | version 1.0, one glyph, everything else 0 |
//! | `name` | 146   | four Windows/Unicode records (family, subfamily, full name, `PostScript` name) |
//! | `post` | 32    | version 3.0 (no glyph names), fixed pitch |

use super::layout::{ADVANCE, ASCENT, DESCENT};

/// The font's `PostScript` name, used for `/BaseFont` (with a subset tag, as
/// the spec requires for embedded subsets, it would be prefixed; this font is
/// complete, so it is not).
pub const FONT_NAME: &str = "GlyphLessFont";

/// The embedded TrueType program.
#[must_use]
pub fn truetype_program() -> Vec<u8> {
    // Table bodies in directory (tag) order.
    let mut tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"OS/2", os2_table()),
        (b"cmap", cmap_table()),
        (b"glyf", glyf_table()),
        (b"head", head_table()),
        (b"hhea", hhea_table()),
        (b"hmtx", hmtx_table()),
        (b"loca", loca_table()),
        (b"maxp", maxp_table()),
        (b"name", name_table()),
        (b"post", post_table()),
    ];
    let count = u16::try_from(tables.len()).unwrap_or(u16::MAX);
    let entry_selector = count.ilog2();
    let search_range = 16u16 << entry_selector;

    let mut font = Vec::new();
    font.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    put16(&mut font, count);
    put16(&mut font, search_range);
    put16(&mut font, u16::try_from(entry_selector).unwrap_or(0));
    put16(&mut font, count * 16 - search_range);

    let mut offset = 12 + 16 * tables.len();
    let mut head_offset = 0;
    for (tag, body) in &mut tables {
        if *tag == b"head" {
            head_offset = offset;
        }
        font.extend_from_slice(*tag);
        font.extend_from_slice(&checksum(body).to_be_bytes());
        font.extend_from_slice(&u32::try_from(offset).unwrap_or(u32::MAX).to_be_bytes());
        font.extend_from_slice(&u32::try_from(body.len()).unwrap_or(u32::MAX).to_be_bytes());
        offset += body.len().next_multiple_of(4);
    }
    for (_, body) in &tables {
        font.extend_from_slice(body);
        font.resize(font.len().next_multiple_of(4), 0);
    }
    // head.checkSumAdjustment (offset 8 in the table) makes the whole file
    // sum to 0xB1B0AFBA; it was zero while summing.
    let adjustment = 0xB1B0_AFBAu32.wrapping_sub(checksum(&font));
    font[head_offset + 8..head_offset + 12].copy_from_slice(&adjustment.to_be_bytes());
    font
}

fn put16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn put32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes());
}

/// Signed values are stored as their two's-complement bit pattern.
fn put_i16(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&i16::try_from(v).unwrap_or(0).to_be_bytes());
}

fn put_u16_from(out: &mut Vec<u8>, v: i32) {
    put16(out, u16::try_from(v).unwrap_or(0));
}

/// Sum of big-endian 32-bit words, the last one zero-padded.
fn checksum(data: &[u8]) -> u32 {
    data.chunks(4).fold(0u32, |sum, chunk| {
        let mut word = [0u8; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        sum.wrapping_add(u32::from_be_bytes(word))
    })
}

fn os2_table() -> Vec<u8> {
    let mut t = Vec::with_capacity(78);
    put16(&mut t, 0); // version
    put_i16(&mut t, ADVANCE); // xAvgCharWidth
    put16(&mut t, 400); // usWeightClass: regular
    put16(&mut t, 5); // usWidthClass: medium
    put16(&mut t, 0); // fsType: installable embedding
    t.extend_from_slice(&[0; 20]); // ySubscript*, ySuperscript*, yStrikeout*
    put16(&mut t, 0); // sFamilyClass
    t.extend_from_slice(&[0; 10]); // panose
    t.extend_from_slice(&[0; 16]); // ulUnicodeRange1..4
    t.extend_from_slice(b"NONE"); // achVendID
    put16(&mut t, 0x0040); // fsSelection: REGULAR
    put16(&mut t, 0x0020); // usFirstCharIndex
    put16(&mut t, 0x0020); // usLastCharIndex
    put_i16(&mut t, ASCENT); // sTypoAscender
    put_i16(&mut t, DESCENT); // sTypoDescender
    put16(&mut t, 0); // sTypoLineGap
    put_u16_from(&mut t, ASCENT); // usWinAscent
    put_u16_from(&mut t, -DESCENT); // usWinDescent
    t
}

/// Format 4 subtable with a single segment, the mandatory `0xFFFF` end mark,
/// so no character maps to any glyph.
fn cmap_table() -> Vec<u8> {
    let mut t = Vec::with_capacity(36);
    put16(&mut t, 0); // version
    put16(&mut t, 1); // numTables
    put16(&mut t, 3); // platformID: Windows
    put16(&mut t, 1); // encodingID: Unicode BMP
    put32(&mut t, 12); // subtable offset
    put16(&mut t, 4); // format
    put16(&mut t, 24); // length
    put16(&mut t, 0); // language
    put16(&mut t, 2); // segCountX2
    put16(&mut t, 2); // searchRange
    put16(&mut t, 0); // entrySelector
    put16(&mut t, 0); // rangeShift
    put16(&mut t, 0xFFFF); // endCode[0]
    put16(&mut t, 0); // reservedPad
    put16(&mut t, 0xFFFF); // startCode[0]
    put16(&mut t, 1); // idDelta[0]: 0xFFFF + 1 wraps to glyph 0
    put16(&mut t, 0); // idRangeOffset[0]
    t
}

/// Glyph 0: no contours, zero bounding box; 2 bytes of padding so the table
/// is a multiple of 4 and `loca` can point at its true end.
fn glyf_table() -> Vec<u8> {
    vec![0; 12]
}

fn head_table() -> Vec<u8> {
    let mut t = Vec::with_capacity(54);
    put32(&mut t, 0x0001_0000); // version
    put32(&mut t, 0x0001_0000); // fontRevision
    put32(&mut t, 0); // checkSumAdjustment, patched later
    put32(&mut t, 0x5F0F_3CF5); // magicNumber
    put16(&mut t, 0x000B); // flags: baseline at 0, lsb at 0, integer ppem
    put16(&mut t, 1000); // unitsPerEm
    t.extend_from_slice(&[0; 16]); // created, modified
    t.extend_from_slice(&[0; 8]); // xMin yMin xMax yMax
    put16(&mut t, 0); // macStyle
    put16(&mut t, 8); // lowestRecPPEM
    put16(&mut t, 2); // fontDirectionHint
    put16(&mut t, 1); // indexToLocFormat: long
    put16(&mut t, 0); // glyphDataFormat
    t
}

fn hhea_table() -> Vec<u8> {
    let mut t = Vec::with_capacity(36);
    put32(&mut t, 0x0001_0000); // version
    put_i16(&mut t, ASCENT);
    put_i16(&mut t, DESCENT);
    put16(&mut t, 0); // lineGap
    put_u16_from(&mut t, ADVANCE); // advanceWidthMax
    put16(&mut t, 0); // minLeftSideBearing
    put16(&mut t, 0); // minRightSideBearing
    put16(&mut t, 0); // xMaxExtent
    put16(&mut t, 1); // caretSlopeRise
    put16(&mut t, 0); // caretSlopeRun
    put16(&mut t, 0); // caretOffset
    t.extend_from_slice(&[0; 8]); // reserved
    put16(&mut t, 0); // metricDataFormat
    put16(&mut t, 1); // numberOfHMetrics
    t
}

fn hmtx_table() -> Vec<u8> {
    let mut t = Vec::with_capacity(4);
    put_u16_from(&mut t, ADVANCE); // advanceWidth
    put16(&mut t, 0); // leftSideBearing
    t
}

fn loca_table() -> Vec<u8> {
    let mut t = Vec::with_capacity(8);
    put32(&mut t, 0);
    put32(&mut t, 12);
    t
}

fn maxp_table() -> Vec<u8> {
    let mut t = Vec::with_capacity(32);
    put32(&mut t, 0x0001_0000); // version 1.0
    put16(&mut t, 1); // numGlyphs
    put16(&mut t, 0); // maxPoints
    put16(&mut t, 0); // maxContours
    put16(&mut t, 0); // maxCompositePoints
    put16(&mut t, 0); // maxCompositeContours
    put16(&mut t, 1); // maxZones
    t.extend_from_slice(&[0; 16]); // maxTwilightPoints .. maxComponentDepth
    t
}

fn name_table() -> Vec<u8> {
    // nameIDs: 1 family, 2 subfamily, 4 full name, 6 PostScript name.
    let records: [(u16, &str); 4] = [
        (1, FONT_NAME),
        (2, "Regular"),
        (4, FONT_NAME),
        (6, FONT_NAME),
    ];
    let mut t = Vec::new();
    put16(&mut t, 0); // format
    put16(&mut t, 4); // count
    put16(&mut t, 6 + 12 * 4); // stringOffset
    let mut strings = Vec::new();
    for (id, text) in records {
        let utf16: Vec<u8> = text.encode_utf16().flat_map(u16::to_be_bytes).collect();
        put16(&mut t, 3); // platformID: Windows
        put16(&mut t, 1); // encodingID: Unicode BMP
        put16(&mut t, 0x0409); // languageID: en-US
        put16(&mut t, id);
        put16(&mut t, u16::try_from(utf16.len()).unwrap_or(0));
        put16(&mut t, u16::try_from(strings.len()).unwrap_or(0));
        strings.extend_from_slice(&utf16);
    }
    t.extend_from_slice(&strings);
    t
}

fn post_table() -> Vec<u8> {
    let mut t = Vec::with_capacity(32);
    put32(&mut t, 0x0003_0000); // version 3.0: no glyph names
    put32(&mut t, 0); // italicAngle
    put_i16(&mut t, -100); // underlinePosition
    put_i16(&mut t, 50); // underlineThickness
    put32(&mut t, 1); // isFixedPitch
    t.extend_from_slice(&[0; 16]); // min/maxMemType42/Type1
    t
}

/// Packs deflate's bit stream: bits fill each byte from the least
/// significant end; Huffman codes are sent most significant bit first.
struct BitWriter {
    bytes: Vec<u8>,
    used: u32,
}

impl BitWriter {
    fn bit(&mut self, bit: bool) {
        if self.used == 0 {
            self.bytes.push(0);
        }
        if bit && let Some(last) = self.bytes.last_mut() {
            *last |= 1 << self.used;
        }
        self.used = (self.used + 1) % 8;
    }

    /// A Huffman code of `len` bits, most significant first.
    fn code(&mut self, code: u32, len: u32) {
        for i in (0..len).rev() {
            self.bit(code >> i & 1 == 1);
        }
    }

    /// Fixed-Huffman literal/length symbol (RFC 1951 3.2.6).
    fn symbol(&mut self, symbol: u32) {
        match symbol {
            0..=143 => self.code(0b0011_0000 + symbol, 8),
            144..=255 => self.code(0b1_1001_0000 + symbol - 144, 9),
            256..=279 => self.code(symbol - 256, 7),
            _ => self.code(0b1100_0000 + symbol - 280, 8),
        }
    }

    /// A match of `len` (3..=258) bytes at distance 1.
    fn run(&mut self, len: u32) {
        // (first length, extra bits) per length symbol 257..=285.
        const LENGTHS: [(u32, u32); 29] = [
            (3, 0),
            (4, 0),
            (5, 0),
            (6, 0),
            (7, 0),
            (8, 0),
            (9, 0),
            (10, 0),
            (11, 1),
            (13, 1),
            (15, 1),
            (17, 1),
            (19, 2),
            (23, 2),
            (27, 2),
            (31, 2),
            (35, 3),
            (43, 3),
            (51, 3),
            (59, 3),
            (67, 4),
            (83, 4),
            (99, 4),
            (115, 4),
            (131, 5),
            (163, 5),
            (195, 5),
            (227, 5),
            (258, 0),
        ];
        let index = LENGTHS
            .iter()
            .rposition(|&(first, _)| first <= len)
            .unwrap_or(0);
        let (first, extra_bits) = LENGTHS[index];
        self.symbol(257 + u32::try_from(index).unwrap_or(0));
        for i in 0..extra_bits {
            self.bit((len - first) >> i & 1 == 1); // extra bits: LSB first
        }
        self.code(0, 5); // distance code 0 = distance 1
    }
}

/// A zlib stream (RFC 1950) that inflates to `len` zero bytes, made of a
/// single fixed-Huffman deflate block: one literal zero followed by
/// maximum-length back references at distance 1 (13 bits each). For 131072
/// bytes it is about 830 bytes long.
#[must_use]
pub fn zlib_zeros(len: usize) -> Vec<u8> {
    let mut bits = BitWriter {
        bytes: vec![0x78, 0x01], // CMF/FLG: deflate, 32 KiB window, no dictionary
        used: 0,
    };
    bits.bit(true); // BFINAL
    bits.bit(true); // BTYPE = 01 (fixed Huffman), sent LSB first: 1, 0
    bits.bit(false);
    let mut left = len;
    // The first byte must be a literal: a match needs earlier output.
    for _ in 0..left.min(1) {
        bits.symbol(0);
    }
    left = left.saturating_sub(1);
    while left > 0 {
        let run = left.min(258);
        if run < 3 {
            for _ in 0..run {
                bits.symbol(0);
            }
        } else {
            bits.run(u32::try_from(run).unwrap_or(258));
        }
        left -= run;
    }
    bits.symbol(256); // end of block
    let mut out = bits.bytes;
    // Adler-32 of `len` zero bytes: a stays 1, b accumulates a each byte.
    let b = u32::try_from(len % 65_521).unwrap_or(0);
    out.extend_from_slice(&((b << 16) | 1).to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn be16(d: &[u8], at: usize) -> u16 {
        u16::from_be_bytes([d[at], d[at + 1]])
    }
    fn be32(d: &[u8], at: usize) -> u32 {
        u32::from_be_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]])
    }
    fn sum32(d: &[u8]) -> u32 {
        let mut sum = 0u32;
        for chunk in d.chunks(4) {
            let mut w = [0u8; 4];
            w[..chunk.len()].copy_from_slice(chunk);
            sum = sum.wrapping_add(u32::from_be_bytes(w));
        }
        sum
    }

    /// (tag, offset, length) for every table in the directory.
    fn directory(font: &[u8]) -> Vec<(String, usize, usize)> {
        let n = usize::from(be16(font, 4));
        (0..n)
            .map(|i| {
                let rec = 12 + 16 * i;
                let tag = String::from_utf8(font[rec..rec + 4].to_vec()).unwrap();
                let offset = be32(font, rec + 8) as usize;
                let length = be32(font, rec + 12) as usize;
                (tag, offset, length)
            })
            .collect()
    }

    fn table<'a>(font: &'a [u8], tag: &str) -> &'a [u8] {
        let (_, off, len) = directory(font)
            .into_iter()
            .find(|(t, _, _)| t == tag)
            .unwrap_or_else(|| panic!("no {tag} table"));
        &font[off..off + len]
    }

    #[test]
    fn the_font_has_a_valid_sfnt_header_and_a_sorted_directory() {
        let font = truetype_program();
        assert_eq!(be32(&font, 0), 0x0001_0000, "TrueType outlines");
        let tags: Vec<String> = directory(&font).into_iter().map(|(t, _, _)| t).collect();
        assert_eq!(
            tags,
            [
                "OS/2", "cmap", "glyf", "head", "hhea", "hmtx", "loca", "maxp", "name", "post"
            ]
        );
        // searchRange = 16 * 2^floor(log2 10) = 128, entrySelector 3,
        // rangeShift = 16 * 10 - 128 = 32.
        assert_eq!(
            (be16(&font, 6), be16(&font, 8), be16(&font, 10)),
            (128, 3, 32)
        );
    }

    #[test]
    fn tables_are_four_byte_aligned_in_bounds_and_checksummed() {
        let font = truetype_program();
        assert_eq!(font.len() % 4, 0);
        let mut previous_end = 12 + 16 * 10;
        for (i, (tag, off, len)) in directory(&font).into_iter().enumerate() {
            assert_eq!(off % 4, 0, "{tag} offset");
            assert!(off >= previous_end, "{tag} overlaps");
            assert!(off + len <= font.len(), "{tag} out of bounds");
            previous_end = off + len.next_multiple_of(4);
            let mut body = font[off..off + len].to_vec();
            if tag == "head" {
                body[8..12].fill(0); // checkSumAdjustment counts as zero
            }
            assert_eq!(be32(&font, 12 + 16 * i + 4), sum32(&body), "{tag} checksum");
        }
        assert_eq!(previous_end, font.len(), "no trailing bytes");
    }

    #[test]
    fn the_whole_file_sums_to_the_magic_number() {
        let font = truetype_program();
        assert_eq!(sum32(&font), 0xB1B0_AFBA);
    }

    #[test]
    fn head_declares_1000_units_per_em_and_long_loca() {
        let font = truetype_program();
        let head = table(&font, "head");
        assert_eq!(head.len(), 54);
        assert_eq!(be32(head, 12), 0x5F0F_3CF5, "magic");
        assert_eq!(be16(head, 18), 1000, "unitsPerEm");
        assert_eq!(be16(head, 50), 1, "indexToLocFormat long");
        assert_eq!(be16(head, 52), 0, "glyphDataFormat");
    }

    #[test]
    fn one_glyph_with_fixed_advance_and_the_layout_ascent_and_descent() {
        let font = truetype_program();
        let maxp = table(&font, "maxp");
        assert_eq!(
            (be32(maxp, 0), be16(maxp, 4), maxp.len()),
            (0x0001_0000, 1, 32)
        );
        let hhea = table(&font, "hhea");
        assert_eq!(hhea.len(), 36);
        assert_eq!(i32::from(be16(hhea, 4).cast_signed()), ASCENT);
        assert_eq!(i32::from(be16(hhea, 6).cast_signed()), DESCENT);
        assert_eq!(i32::from(be16(hhea, 10)), ADVANCE, "advanceWidthMax");
        assert_eq!(be16(hhea, 34), 1, "numberOfHMetrics");
        let hmtx = table(&font, "hmtx");
        assert_eq!(
            (i32::from(be16(hmtx, 0)), be16(hmtx, 2), hmtx.len()),
            (ADVANCE, 0, 4)
        );
        let os2 = table(&font, "OS/2");
        assert_eq!(os2.len(), 78);
        assert_eq!(
            i32::from(be16(os2, 68).cast_signed()),
            ASCENT,
            "sTypoAscender"
        );
        assert_eq!(
            i32::from(be16(os2, 70).cast_signed()),
            DESCENT,
            "sTypoDescender"
        );
        assert_eq!(i32::from(be16(os2, 74)), ASCENT, "usWinAscent");
        assert_eq!(i32::from(be16(os2, 76)), -DESCENT, "usWinDescent");
    }

    #[test]
    fn the_only_glyph_is_empty() {
        let font = truetype_program();
        let loca = table(&font, "loca");
        let glyf = table(&font, "glyf");
        assert_eq!(loca.len(), 8, "two long offsets for one glyph");
        assert_eq!(be32(loca, 0), 0);
        assert_eq!(be32(loca, 4) as usize, glyf.len());
        assert_eq!(be16(glyf, 0), 0, "numberOfContours");
        assert!(glyf[2..10].iter().all(|&b| b == 0), "empty bounding box");
    }

    #[test]
    fn cmap_has_one_format_4_subtable_that_maps_nothing() {
        let font = truetype_program();
        let cmap = table(&font, "cmap");
        assert_eq!((be16(cmap, 0), be16(cmap, 2)), (0, 1), "version, numTables");
        assert_eq!((be16(cmap, 4), be16(cmap, 6)), (3, 1), "platform, encoding");
        let sub = be32(cmap, 8) as usize;
        assert_eq!(be16(cmap, sub), 4, "format");
        assert_eq!(usize::from(be16(cmap, sub + 2)), cmap.len() - sub, "length");
        assert_eq!(be16(cmap, sub + 6), 2, "one segment");
        assert_eq!(be16(cmap, sub + 14), 0xFFFF, "endCode");
        assert_eq!(be16(cmap, sub + 18), 0xFFFF, "startCode");
    }

    #[test]
    fn name_and_post_tables_are_well_formed() {
        let font = truetype_program();
        let name = table(&font, "name");
        let count = usize::from(be16(name, 2));
        let storage = usize::from(be16(name, 4));
        assert_eq!(count, 4);
        let mut ps_name = None;
        for i in 0..count {
            let rec = 6 + 12 * i;
            let (id, len, off) = (
                be16(name, rec + 6),
                usize::from(be16(name, rec + 8)),
                usize::from(be16(name, rec + 10)),
            );
            let units: Vec<u16> = name[storage + off..storage + off + len]
                .chunks(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            if id == 6 {
                ps_name = Some(String::from_utf16(&units).unwrap());
            }
        }
        assert_eq!(ps_name.as_deref(), Some(FONT_NAME));
        let post = table(&font, "post");
        assert_eq!(
            (post.len(), be32(post, 0), be32(post, 12)),
            (32, 0x0003_0000, 1)
        );
    }

    fn inflate(z: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        flate2::read::ZlibDecoder::new(z)
            .read_to_end(&mut out)
            .unwrap();
        out
    }

    #[test]
    fn zlib_zeros_inflates_to_exactly_that_many_zero_bytes() {
        for len in [
            0usize, 1, 2, 3, 4, 257, 258, 259, 260, 261, 516, 517, 1000, 131_072,
        ] {
            let z = zlib_zeros(len);
            let out = inflate(&z);
            assert_eq!(out.len(), len, "len {len}");
            assert!(out.iter().all(|&b| b == 0), "len {len}");
        }
    }

    #[test]
    fn the_cid_to_gid_map_stream_is_tiny() {
        let z = zlib_zeros(2 * 65_536);
        assert!(z.len() < 1000, "{} bytes", z.len());
        assert_eq!(inflate(&z).len(), 2 * 65_536);
    }
}
