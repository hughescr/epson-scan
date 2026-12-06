//! Searchable PDF output (Stage 1).
//!
//! Each scanned page becomes one PDF page whose size is the image size at the
//! scan resolution. The scanner's JPEG is embedded untouched as a `DCTDecode`
//! image that fills the page, and the OCR words are drawn on top as invisible
//! text (rendering mode 3), one run per word, so that search and selection in
//! a viewer land on the printed word.
//!
//! The writer is a stream: [`PdfWriter::add_page`] writes the page's objects to
//! the output immediately and keeps only a few integers per page, so a long
//! document never holds more than one page image in memory at a time.
//! [`PdfWriter::finish`] writes the font, the page tree, the cross-reference
//! table and the trailer.
//!
//! # Fonts and text
//!
//! The text layer uses one embedded "glyphless" font (see [`font`]) and a
//! document-wide `ToUnicode` map (see [`text`]), so any Unicode text,
//! including characters outside the Basic Multilingual Plane, extracts
//! correctly.
//!
//! # Memory
//!
//! Peak memory is one page image (supplied by the caller) plus one page's
//! content stream, plus `O(pages)` bookkeeping. The JPEG bytes are written
//! straight from the caller's slice and never copied.

pub mod font;
pub mod jpeg;
pub mod layout;
pub mod text;

use std::error::Error;
use std::fmt::{self, Write as _};
use std::io::{self, Write};

use pdf_writer::types::{CidFontType, FontFlags, SystemInfo};
use pdf_writer::{Chunk, Name, Rect, Ref, Str};

use jpeg::{JpegError, Process};
use text::Codec;

/// One recognised word.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    /// The word's text (UTF-8, any script).
    pub text: String,
    /// Left edge of the box, in image pixels from the left.
    pub x: f64,
    /// Top edge of the box, in image pixels from the top.
    pub y: f64,
    /// Box width in pixels.
    pub width: f64,
    /// Box height in pixels.
    pub height: f64,
}

impl Word {
    /// A word with its box in image pixels (origin top-left).
    #[must_use]
    pub fn new(text: impl Into<String>, x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            text: text.into(),
            x,
            y,
            width,
            height,
        }
    }
}

/// One page to add: the scanner's JPEG exactly as received, its resolution,
/// and the words found on it.
#[derive(Debug, Clone, Copy)]
pub struct Page<'a> {
    /// The JPEG file bytes (embedded as-is).
    pub jpeg: &'a [u8],
    /// Scan resolution in dots per inch.
    pub dpi: f64,
    /// Recognised words, in reading order (the text layer keeps this order).
    pub words: &'a [Word],
}

/// What [`PdfWriter::add_page`] did with a page.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageReport {
    /// Page width in points.
    pub width_pt: f64,
    /// Page height in points.
    pub height_pt: f64,
    /// Words written to the text layer.
    pub words_written: usize,
    /// Words left out because they were empty or their box was empty,
    /// negative or not finite.
    pub words_skipped: usize,
}

/// Why a page or document could not be written.
#[derive(Debug)]
pub enum PdfError {
    /// The image is not a readable JPEG.
    Jpeg(JpegError),
    /// The JPEG is not baseline, extended sequential or progressive Huffman
    /// DCT (the only kinds PDF's `DCTDecode` reads). Carries the SOF marker's
    /// second byte.
    UnsupportedProcess(u8),
    /// The JPEG has other than 8 bits per sample.
    UnsupportedPrecision(u8),
    /// The JPEG has other than 1 (grey) or 3 (colour) components.
    UnsupportedComponents(u8),
    /// The resolution is zero, negative or not finite.
    InvalidDpi(f64),
    /// The document has no pages, or too many object numbers were used.
    NoPages,
    /// The document would need more objects than a PDF can number.
    TooManyPages,
    /// Writing to the output failed.
    Io(io::Error),
}

impl fmt::Display for PdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Jpeg(e) => write!(f, "page image is not a usable JPEG: {e}"),
            Self::UnsupportedProcess(m) => write!(
                f,
                "JPEG coding process FF {m:02X} cannot be embedded (need baseline, extended or progressive Huffman)"
            ),
            Self::UnsupportedPrecision(p) => {
                write!(f, "JPEG has {p} bits per sample; only 8 can be embedded")
            }
            Self::UnsupportedComponents(n) => write!(
                f,
                "JPEG has {n} colour components; only 1 (grey) or 3 (colour) can be embedded"
            ),
            Self::InvalidDpi(d) => write!(f, "invalid resolution {d} dpi"),
            Self::NoPages => write!(f, "a PDF needs at least one page"),
            Self::TooManyPages => write!(f, "too many pages for one PDF"),
            Self::Io(e) => write!(f, "writing the PDF failed: {e}"),
        }
    }
}

impl Error for PdfError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Jpeg(e) => Some(e),
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for PdfError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<JpegError> for PdfError {
    fn from(e: JpegError) -> Self {
        Self::Jpeg(e)
    }
}

/// Streams a multi-page PDF to `W`.
///
/// After any error from [`add_page`](Self::add_page) other than a validation
/// error (everything is validated before the first byte of a page is
/// written), the output is incomplete and the writer should be dropped.
pub struct PdfWriter<W: Write> {
    out: W,
    /// Bytes written so far: the offset of the next object.
    written: u64,
    /// Byte offset of each object, indexed by object number - 1.
    offsets: Vec<u64>,
    page_refs: Vec<Ref>,
    next_id: i32,
    codec: Codec,
    /// Reused content-stream buffer.
    content: Vec<u8>,
    /// Reused per-word encoded-text buffer.
    glyphs: Vec<u8>,
}

// Object numbers of the parts that do not depend on the page count. Pages
// follow from `FIRST_PAGE_OBJECT`, three objects each (page, content, image).
const CATALOG: Ref = Ref::new(1);
const PAGE_TREE: Ref = Ref::new(2);
const FONT: Ref = Ref::new(3);
const CID_FONT: Ref = Ref::new(4);
const FONT_DESCRIPTOR: Ref = Ref::new(5);
const FONT_FILE: Ref = Ref::new(6);
const CID_TO_GID_MAP: Ref = Ref::new(7);
const TO_UNICODE: Ref = Ref::new(8);
const FIRST_PAGE_OBJECT: i32 = 9;

impl<W: Write> PdfWriter<W> {
    /// Start a document on `out` by writing the PDF header.
    ///
    /// # Errors
    ///
    /// [`PdfError::Io`] if the header cannot be written.
    pub fn new(out: W) -> Result<Self, PdfError> {
        let mut writer = Self {
            out,
            written: 0,
            offsets: Vec::new(),
            page_refs: Vec::new(),
            next_id: FIRST_PAGE_OBJECT,
            codec: Codec::new(),
            content: Vec::new(),
            glyphs: Vec::new(),
        };
        // The comment line of high-bit bytes marks the file as binary.
        writer.put(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n")?;
        Ok(writer)
    }

    fn put(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.out.write_all(bytes)?;
        self.written += bytes.len() as u64;
        Ok(())
    }

    /// Note that object `id` starts at the current offset.
    fn record(&mut self, id: Ref) {
        let index = usize::try_from(id.get() - 1).unwrap_or(0);
        if self.offsets.len() <= index {
            self.offsets.resize(index + 1, 0);
        }
        self.offsets[index] = self.written;
    }

    /// Write a chunk holding exactly one indirect object.
    fn put_object(&mut self, id: Ref, chunk: &Chunk) -> io::Result<()> {
        self.record(id);
        self.put(chunk.as_bytes())
    }

    /// Write a stream object from a caller-held buffer without copying it.
    /// `dict` holds the extra dictionary entries, each starting with a space.
    fn put_stream(&mut self, id: Ref, dict: &str, data: &[u8]) -> io::Result<()> {
        self.record(id);
        let head = format!(
            "{} 0 obj\n<<{dict} /Length {} >>\nstream\n",
            id.get(),
            data.len()
        );
        self.put(head.as_bytes())?;
        self.put(data)?;
        self.put(b"\nendstream\nendobj\n")
    }

    /// Write one page.
    ///
    /// # Errors
    ///
    /// A validation error ([`PdfError::Jpeg`], `Unsupported*`,
    /// [`PdfError::InvalidDpi`]) leaves the output untouched; [`PdfError::Io`]
    /// means the output is now incomplete.
    pub fn add_page(&mut self, page: &Page<'_>) -> Result<PageReport, PdfError> {
        // Validate everything before the first byte of the page is written.
        if !(page.dpi.is_finite() && page.dpi > 0.0) {
            return Err(PdfError::InvalidDpi(page.dpi));
        }
        let info = jpeg::parse_header(page.jpeg)?;
        if let Process::Other(marker) = info.process {
            return Err(PdfError::UnsupportedProcess(marker));
        }
        if info.precision != 8 {
            return Err(PdfError::UnsupportedPrecision(info.precision));
        }
        let color_space = match info.components {
            1 => "/DeviceGray",
            3 => "/DeviceRGB",
            n => return Err(PdfError::UnsupportedComponents(n)),
        };
        let page_id = self.next_id;
        let last_id = page_id.checked_add(2).ok_or(PdfError::TooManyPages)?;
        let (page_ref, content_ref, image_ref) =
            (Ref::new(page_id), Ref::new(page_id + 1), Ref::new(last_id));

        let (width_pt, height_pt) = layout::page_size(info.width, info.height, page.dpi);
        let (words_written, words_skipped) = self.build_content(page, width_pt, height_pt);

        // Page object.
        let mut chunk = Chunk::new();
        {
            let mut p = chunk.page(page_ref);
            p.media_box(Rect::new(0.0, 0.0, to_f32(width_pt), to_f32(height_pt)));
            p.parent(PAGE_TREE);
            p.contents(content_ref);
            let mut resources = p.resources();
            resources.x_objects().pair(Name(b"Im0"), image_ref);
            resources.fonts().pair(Name(b"F0"), FONT);
        }
        self.put_object(page_ref, &chunk)?;
        let content = std::mem::take(&mut self.content);
        let written = self.put_stream(content_ref, "", &content);
        self.content = content;
        written?;
        let dict = format!(
            " /Type /XObject /Subtype /Image /Width {} /Height {} /ColorSpace {color_space} /BitsPerComponent 8 /Filter /DCTDecode",
            info.width, info.height
        );
        self.put_stream(image_ref, &dict, page.jpeg)?;

        self.page_refs.push(page_ref);
        self.next_id = last_id.checked_add(1).ok_or(PdfError::TooManyPages)?;
        Ok(PageReport {
            width_pt,
            height_pt,
            words_written,
            words_skipped,
        })
    }

    /// Fill `self.content` with the page's content stream: the image, then
    /// every word as invisible text. Returns (written, skipped) word counts.
    fn build_content(&mut self, page: &Page<'_>, width_pt: f64, height_pt: f64) -> (usize, usize) {
        let buf = &mut self.content;
        buf.clear();
        buf.extend_from_slice(b"q\n");
        push_num(buf, width_pt);
        buf.extend_from_slice(b" 0 0 ");
        push_num(buf, height_pt);
        buf.extend_from_slice(b" 0 0 cm\n/Im0 Do\nQ\nBT\n3 Tr\n");
        let (mut written, mut skipped) = (0, 0);
        for word in page.words {
            self.glyphs.clear();
            let glyphs = self.codec.encode(&word.text, &mut self.glyphs);
            let box_ = (word.x, word.y, word.width, word.height);
            let Some(p) = layout::place(box_, glyphs, page.dpi, height_pt) else {
                skipped += 1;
                continue;
            };
            buf.extend_from_slice(b"/F0 ");
            push_num(buf, p.font_size);
            buf.extend_from_slice(b" Tf ");
            push_num(buf, p.h_scale);
            buf.extend_from_slice(b" Tz 1 0 0 1 ");
            push_num(buf, p.x);
            buf.push(b' ');
            push_num(buf, p.y);
            buf.extend_from_slice(b" Tm <");
            for byte in &self.glyphs {
                buf.extend_from_slice(&hex_pair(*byte));
            }
            buf.extend_from_slice(b"> Tj\n");
            written += 1;
        }
        buf.extend_from_slice(b"ET\n");
        (written, skipped)
    }

    /// Write the font, the page tree, the cross-reference table and the
    /// trailer, and return the output.
    ///
    /// # Errors
    ///
    /// [`PdfError::NoPages`] if no page was added; [`PdfError::Io`] on a write
    /// failure.
    pub fn finish(mut self) -> Result<W, PdfError> {
        if self.page_refs.is_empty() {
            return Err(PdfError::NoPages);
        }
        self.write_font()?;

        let mut chunk = Chunk::new();
        let count = i32::try_from(self.page_refs.len()).map_err(|_| PdfError::TooManyPages)?;
        chunk
            .pages(PAGE_TREE)
            .kids(self.page_refs.iter().copied())
            .count(count);
        self.put_object(PAGE_TREE, &chunk)?;

        let mut chunk = Chunk::new();
        chunk
            .indirect(CATALOG)
            .dict()
            .pair(Name(b"Type"), Name(b"Catalog"))
            .pair(Name(b"Pages"), PAGE_TREE);
        self.put_object(CATALOG, &chunk)?;

        let xref_start = self.written;
        let size = self.offsets.len() + 1;
        let mut table = String::with_capacity(20 * size + 128);
        // Writing to a String cannot fail.
        let _ = write!(table, "xref\n0 {size}\n0000000000 65535 f \n");
        for offset in &self.offsets {
            let _ = writeln!(table, "{offset:010} 00000 n ");
        }
        let _ = write!(
            table,
            "trailer\n<< /Size {size} /Root {} 0 R >>\nstartxref\n{xref_start}\n%%EOF\n",
            CATALOG.get()
        );
        self.put(table.as_bytes())?;
        self.out.flush()?;
        Ok(self.out)
    }

    /// The glyphless Type 0 font and its five supporting objects.
    fn write_font(&mut self) -> Result<(), PdfError> {
        let name = Name(font::FONT_NAME.as_bytes());

        let mut chunk = Chunk::new();
        chunk
            .type0_font(FONT)
            .base_font(name)
            .encoding_predefined(Name(b"Identity-H"))
            .descendant_font(CID_FONT)
            .to_unicode(TO_UNICODE);
        self.put_object(FONT, &chunk)?;

        let mut chunk = Chunk::new();
        {
            let mut cid = chunk.cid_font(CID_FONT);
            cid.subtype(CidFontType::Type2)
                .base_font(name)
                .system_info(SystemInfo {
                    registry: Str(b"Adobe"),
                    ordering: Str(b"Identity"),
                    supplement: 0,
                })
                .font_descriptor(FONT_DESCRIPTOR)
                .default_width(font_units(layout::ADVANCE))
                .cid_to_gid_map_stream(CID_TO_GID_MAP);
        }
        self.put_object(CID_FONT, &chunk)?;

        let mut chunk = Chunk::new();
        chunk
            .font_descriptor(FONT_DESCRIPTOR)
            .name(name)
            .flags(FontFlags::SYMBOLIC)
            .bbox(Rect::new(
                0.0,
                font_units(layout::DESCENT),
                font_units(layout::ADVANCE),
                font_units(layout::ASCENT),
            ))
            .italic_angle(0.0)
            .ascent(font_units(layout::ASCENT))
            .descent(font_units(layout::DESCENT))
            .cap_height(font_units(layout::ASCENT))
            .stem_v(80.0)
            .font_file2(FONT_FILE);
        self.put_object(FONT_DESCRIPTOR, &chunk)?;

        let program = font::truetype_program();
        let dict = format!(" /Length1 {}", program.len());
        self.put_stream(FONT_FILE, &dict, &program)?;

        // Two bytes per CID, every one of the 65536 CIDs mapped to glyph 0.
        let map = font::zlib_zeros(2 * 65_536);
        self.put_stream(CID_TO_GID_MAP, " /Filter /FlateDecode", &map)?;

        let cmap = self.codec.to_unicode_cmap();
        self.put_stream(TO_UNICODE, "", &cmap)?;
        Ok(())
    }
}

/// A glyph-space metric (1/1000 em, a small integer) as the `f32` that
/// `pdf-writer` takes.
fn font_units(value: i32) -> f32 {
    f32::from(i16::try_from(value).unwrap_or(0))
}

/// Page coordinates for `pdf-writer`, which stores `f32`. A point is 1/72
/// inch, so the rounding is far below anything visible.
#[allow(clippy::cast_possible_truncation)]
fn to_f32(value: f64) -> f32 {
    value as f32
}

/// Append `value` with at most three decimals and no trailing zeros.
fn push_num(buf: &mut Vec<u8>, value: f64) {
    let start = buf.len();
    // Writing to a Vec cannot fail.
    let _ = write!(buf, "{value:.3}");
    while buf.last() == Some(&b'0') {
        buf.pop();
    }
    if buf.last() == Some(&b'.') {
        buf.pop();
    }
    if &buf[start..] == b"-0" {
        buf.truncate(start);
        buf.push(b'0');
    }
}

fn hex_pair(byte: u8) -> [u8; 2] {
    const DIGITS: &[u8; 16] = b"0123456789ABCDEF";
    [
        DIGITS[usize::from(byte >> 4)],
        DIGITS[usize::from(byte & 15)],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASELINE: &[u8] = include_bytes!("../tests/fixtures/tiny-baseline.jpg");
    const GRAY: &[u8] = include_bytes!("../tests/fixtures/tiny-gray.jpg");
    const PROGRESSIVE: &[u8] = include_bytes!("../tests/fixtures/tiny-progressive.jpg");

    fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
        hay.windows(needle.len()).position(|w| w == needle)
    }

    fn count(hay: &[u8], needle: &[u8]) -> usize {
        hay.windows(needle.len()).filter(|w| *w == needle).count()
    }

    /// Offsets listed in the xref table, in object-number order, after
    /// checking that `startxref` points at the table.
    fn xref_offsets(pdf: &[u8]) -> Vec<usize> {
        let tail = String::from_utf8_lossy(&pdf[pdf.len().saturating_sub(64)..]).into_owned();
        let after = tail.rsplit("startxref\n").next().unwrap();
        let start: usize = after.lines().next().unwrap().parse().unwrap();
        assert!(pdf[start..].starts_with(b"xref\n"), "startxref -> xref");
        let table = std::str::from_utf8(&pdf[start..]).unwrap();
        let mut lines = table.lines();
        lines.next(); // "xref"
        let (first, n) = lines.next().unwrap().split_once(' ').unwrap();
        assert_eq!(first, "0");
        let n: usize = n.parse().unwrap();
        let free = lines.next().unwrap();
        assert_eq!(free, "0000000000 65535 f ");
        (1..n)
            .map(|_| {
                let l = lines.next().unwrap();
                assert_eq!(l.len(), 19, "20-byte entries with the newline: {l:?}");
                assert!(l.ends_with(" 00000 n "), "{l:?}");
                l[..10].parse().unwrap()
            })
            .collect()
    }

    fn two_page_pdf() -> Vec<u8> {
        let words_a = [
            Word::new("Hello", 10.0, 2.0, 12.0, 6.0),
            Word::new("world", 24.0, 2.0, 12.0, 6.0),
        ];
        let words_b = [Word::new("Page2", 4.0, 4.0, 10.0, 5.0)];
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        w.add_page(&Page {
            jpeg: BASELINE,
            dpi: 144.0,
            words: &words_a,
        })
        .unwrap();
        w.add_page(&Page {
            jpeg: GRAY,
            dpi: 72.0,
            words: &words_b,
        })
        .unwrap();
        w.finish().unwrap()
    }

    #[test]
    fn a_two_page_document_has_header_trailer_and_a_consistent_xref() {
        let pdf = two_page_pdf();
        assert!(pdf.starts_with(b"%PDF-1.4\n%"), "header");
        assert!(pdf.ends_with(b"%%EOF\n"), "trailer");
        let offsets = xref_offsets(&pdf);
        // 8 fixed objects (catalog, pages, 6 font) + 3 per page.
        assert_eq!(offsets.len(), 8 + 2 * 3);
        for (i, &off) in offsets.iter().enumerate() {
            let want = format!("{} 0 obj", i + 1);
            assert!(pdf[off..].starts_with(want.as_bytes()), "object {}", i + 1);
        }
        let text = String::from_utf8_lossy(&pdf);
        assert!(text.contains("/Size 15"), "{text}");
        assert!(text.contains("/Root 1 0 R"));
        assert!(text.contains("/Count 2"));
    }

    #[test]
    fn pages_have_the_computed_size_and_one_image_and_one_content_stream() {
        let pdf = two_page_pdf();
        let text = String::from_utf8_lossy(&pdf);
        // Page 1: 40x30 px at 144 dpi = 20 x 15 pt; page 2: 24x16 at 72 dpi.
        assert!(text.contains("/MediaBox [0 0 20 15]"), "{text}");
        assert!(text.contains("/MediaBox [0 0 24 16]"), "{text}");
        assert_eq!(count(&pdf, b"/Type /Page\n"), 2, "{text}");
        assert_eq!(count(&pdf, b"/Subtype /Image"), 2);
        assert!(text.contains("/ColorSpace /DeviceRGB"));
        assert!(text.contains("/ColorSpace /DeviceGray"));
        assert!(text.contains("/Width 40") && text.contains("/Height 30"));
        assert_eq!(count(&pdf, b"/Filter /DCTDecode"), 2);
    }

    #[test]
    fn the_jpeg_bytes_are_embedded_verbatim_exactly_once() {
        let pdf = two_page_pdf();
        assert_eq!(count(&pdf, BASELINE), 1);
        assert_eq!(count(&pdf, GRAY), 1);
        let at = find(&pdf, BASELINE).unwrap();
        assert_eq!(&pdf[at - 7..at], b"stream\n");
        assert_eq!(
            &pdf[at + BASELINE.len()..at + BASELINE.len() + 17],
            b"\nendstream\nendobj"
        );
        let head = String::from_utf8_lossy(&pdf[..at]);
        assert!(
            head.contains(&format!("/Length {}", BASELINE.len())),
            "{head}"
        );
    }

    #[test]
    fn the_content_stream_draws_the_image_then_invisible_words() {
        let pdf = two_page_pdf();
        let text = String::from_utf8_lossy(&pdf);
        assert!(
            text.contains("q\n20 0 0 15 0 0 cm\n/Im0 Do\nQ\nBT\n3 Tr\n"),
            "{text}"
        );
        assert!(text.contains("ET\n"));
        assert_eq!(count(&pdf, b" Tj\n"), 3);
        assert_eq!(count(&pdf, b" Tz "), 3);
    }

    #[test]
    fn the_word_run_is_formatted_from_the_hand_computed_placement() {
        // 72 dpi => 1 pt/px, page 16 pt tall: "Hi" at (4, 4) 10 x 5.
        //   font size 5; bottom = 16 - 9 = 7; baseline = 7 + 1 = 8;
        //   natural advance = 2 * 0.5 * 5 = 5; Tz = 100 * 10 / 5 = 200.
        let words = [Word::new("Hi", 4.0, 4.0, 10.0, 5.0)];
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        w.add_page(&Page {
            jpeg: GRAY,
            dpi: 72.0,
            words: &words,
        })
        .unwrap();
        let one = w.finish().unwrap();
        let text = String::from_utf8_lossy(&one);
        assert!(
            text.contains("/F0 5 Tf 200 Tz 1 0 0 1 4 8 Tm <00480069> Tj\n"),
            "{text}"
        );
    }

    #[test]
    fn invisible_text_uses_the_glyphless_type0_font_and_a_tounicode_map() {
        let pdf = two_page_pdf();
        let text = String::from_utf8_lossy(&pdf);
        for needle in [
            "/Subtype /Type0",
            "/Encoding /Identity-H",
            "/Subtype /CIDFontType2",
            "/CIDToGIDMap",
            "/ToUnicode",
            "/FontFile2",
            "/Filter /FlateDecode",
        ] {
            assert!(text.contains(needle), "missing {needle}");
        }
        assert!(
            find(&pdf, &[0x00, 0x01, 0x00, 0x00]).is_some(),
            "TrueType program"
        );
    }

    #[test]
    fn progressive_jpegs_are_accepted() {
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        let r = w
            .add_page(&Page {
                jpeg: PROGRESSIVE,
                dpi: 300.0,
                words: &[],
            })
            .unwrap();
        assert_eq!((r.words_written, r.words_skipped), (0, 0));
    }

    #[test]
    fn unplaceable_words_are_skipped_and_counted() {
        let words = [
            Word::new("ok", 1.0, 1.0, 5.0, 5.0),
            Word::new("", 1.0, 1.0, 5.0, 5.0),
            Word::new("flat", 1.0, 1.0, 0.0, 5.0),
            Word::new("nan", f64::NAN, 1.0, 5.0, 5.0),
        ];
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        let r = w
            .add_page(&Page {
                jpeg: BASELINE,
                dpi: 72.0,
                words: &words,
            })
            .unwrap();
        assert_eq!((r.words_written, r.words_skipped), (1, 3));
        assert_eq!((r.width_pt, r.height_pt), (40.0, 30.0));
    }

    #[test]
    fn bad_pages_are_rejected_without_writing_anything() {
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        let before = w.out.len();
        let mut try_page = |jpeg: &[u8], dpi: f64| {
            w.add_page(&Page {
                jpeg,
                dpi,
                words: &[],
            })
        };
        assert!(matches!(
            try_page(b"not a jpeg at all", 300.0),
            Err(PdfError::Jpeg(JpegError::NotJpeg))
        ));
        assert!(matches!(
            try_page(&BASELINE[..60], 300.0),
            Err(PdfError::Jpeg(JpegError::Truncated))
        ));
        for dpi in [0.0, -300.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                try_page(BASELINE, dpi),
                Err(PdfError::InvalidDpi(_))
            ));
        }
        // Edit the baseline fixture's SOF0 segment: marker at `sof`, then
        // length(2) precision(1) height(2) width(2) components(1).
        let sof = find(BASELINE, &[0xFF, 0xC0]).unwrap();
        let mut lossless = BASELINE.to_vec();
        lossless[sof + 1] = 0xC3;
        assert!(matches!(
            try_page(&lossless, 300.0),
            Err(PdfError::UnsupportedProcess(0xC3))
        ));
        let mut twelve_bit = BASELINE.to_vec();
        twelve_bit[sof + 4] = 12;
        assert!(matches!(
            try_page(&twelve_bit, 300.0),
            Err(PdfError::UnsupportedPrecision(12))
        ));
        // A 4-component frame header: length 8 + 3 * 4 = 20.
        let mut cmyk = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 20, 8, 0, 5, 0, 7, 4];
        cmyk.extend_from_slice(&[0; 12]);
        cmyk.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x02]);
        assert!(matches!(
            try_page(&cmyk, 300.0),
            Err(PdfError::UnsupportedComponents(4))
        ));
        assert_eq!(w.out.len(), before, "nothing written for rejected pages");
    }

    #[test]
    fn a_document_without_pages_is_an_error() {
        let w = PdfWriter::new(Vec::new()).unwrap();
        assert!(matches!(w.finish(), Err(PdfError::NoPages)));
    }

    /// A sink that records how much has been written so far.
    struct Counting(usize);
    impl Write for Counting {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0 += buf.len();
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn each_page_is_written_to_the_output_before_the_next_is_added() {
        let mut w = PdfWriter::new(Counting(0)).unwrap();
        let mut seen = w.out.0;
        for _ in 0..3 {
            w.add_page(&Page {
                jpeg: BASELINE,
                dpi: 300.0,
                words: &[],
            })
            .unwrap();
            assert!(
                w.out.0 >= seen + BASELINE.len(),
                "page bytes reached the sink"
            );
            seen = w.out.0;
        }
    }

    #[test]
    fn write_errors_are_reported_not_panicked() {
        struct Broken;
        impl Write for Broken {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::Error::other("disk full"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        assert!(matches!(PdfWriter::new(Broken), Err(PdfError::Io(_))));
    }
}
