//! Searchable PDF output (Stage 1).
//!
//! Each scanned page becomes one PDF page whose size is the image size at the
//! scan resolution. The scanner's JPEG is embedded untouched as a `DCTDecode`
//! image that fills the page, and the OCR text is drawn on top as invisible
//! text (rendering mode 3) so that search and selection in a viewer land on the
//! printed words.
//!
//! A JPEG whose EXIF orientation tag is not 1 ([`crate::orient`]) is shown as
//! the tag says, as Vision and the crop decoder show it: the page has the
//! shown image's size (width and height exchanged for tags 5 to 8), and the
//! stored image is drawn through the matrix that turns and mirrors it into
//! place ([`crate::orient::Orientation::pdf_matrix`]). The text layer is in
//! the shown image's pixels, so it lies on the shown page. A page that the
//! pipeline turned upright carries its turn in that tag, so its PDF page is
//! upright.
//!
//! # Lines
//!
//! The text layer is built from [`Line`]s, not loose words. A viewer rebuilds
//! lines and reading order from the geometry of the text, so words of one
//! printed line must share a baseline and a size, or it cannot tell they belong
//! together and orders their fragments by height across the whole page. For
//! each line the writer emits one text object in which every word has the
//! line's font size and sits on the line's baseline (rotated to follow it when
//! the line is skewed); each word is stretched (`Tz`) so that it starts at the
//! left edge and ends at the right edge of its own box; and a real space
//! character, stretched across the gap, separates consecutive words, so text
//! extraction yields `word word word`. Lines are written in the order given.
//! [`Line::from_boxes`] derives a line's baseline and height from the word
//! boxes ([`baseline`]); a caller that knows better (the corners of the line
//! from the OCR engine) builds the line with [`Line::new`].
//!
//! The writer is a stream: [`PdfWriter::add_page`] writes the page's objects to
//! the output immediately and keeps only a few integers per page, so a long
//! document never holds more than one page image in memory at a time.
//! [`PdfWriter::finish`] writes the font, the page tree, the catalog, the
//! document information dictionary and XMP packet ([`meta`]), the
//! cross-reference table and the trailer.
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

pub mod baseline;
pub mod font;
pub mod jpeg;
pub mod layout;
pub mod meta;
pub mod text;

use std::error::Error;
use std::fmt::{self, Write as _};
use std::io::{self, Write};

use pdf_writer::types::{CidFontType, FontFlags, SystemInfo};
use pdf_writer::{Chunk, Name, Rect, Ref, Str, TextStr};

use jpeg::{JpegError, Process};
use meta::Metadata;
use text::Codec;

use crate::orient::{self, Orientation};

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
    /// `Some(id)` for a word that Vision's first pass missed and the second
    /// pass added ([`crate::missed`]): the writer wraps its text in
    /// `/ScandAdded <</Id id>> BDC … EMC` marked content, so a reader of the
    /// PDF can tell it from Vision's words. `None` for every other word.
    pub added: Option<u32>,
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
            added: None,
        }
    }
}

/// The line along the foot of a line of text, in image pixels (origin
/// top-left): the line on which the bottoms of the line's words rest, ignoring
/// descenders and punctuation that hang below it.
///
/// `start` is the left end and `end` the right end; the text runs from `start`
/// to `end`. If the points are not level the line is skewed and the text is
/// rotated to follow it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Baseline {
    /// Left end, `(x, y)`.
    pub start: (f64, f64),
    /// Right end, `(x, y)`.
    pub end: (f64, f64),
}

/// One line of text: its words in reading order and the geometry they share.
///
/// The writer sets every word at the same font size on the same baseline
/// (see [`layout`]), so the viewer sees one line of text and not a heap of
/// unrelated fragments. A word's own box supplies only its left and right
/// edges; its top and bottom are ignored.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    /// The words, in reading order (right to left for a right-to-left line;
    /// the space between two words is the gap between their boxes on either
    /// side).
    pub words: Vec<Word>,
    /// The line's baseline.
    pub baseline: Baseline,
    /// The height of the line's text box in pixels, measured perpendicular to
    /// the baseline, up from it. The glyphless font's em box (the viewer's
    /// selection rectangle) is [`layout::BOX_FILL`] of it, centred on it.
    pub height: f64,
}

impl Line {
    /// A line with caller-supplied geometry (for example the corners of the
    /// line's quadrilateral from Vision).
    #[must_use]
    pub fn new(words: Vec<Word>, baseline: Baseline, height: f64) -> Self {
        Self {
            words,
            baseline,
            height,
        }
    }

    /// A line whose geometry is derived from its words' boxes: the baseline
    /// and text height from [`baseline::fit`], with a tilt of less than
    /// [`baseline::LEVEL_SLOPE`] (about 2 degrees) flattened, because `PDFKit`
    /// cannot select along a rotated line (see there). `None` if no word has a
    /// usable box. To keep any tilt, call [`baseline::fit`] and [`Line::new`].
    #[must_use]
    pub fn from_boxes(words: Vec<Word>) -> Option<Self> {
        let fit = baseline::fit(&words)?.levelled();
        Some(Self::new(words, fit.baseline, fit.height))
    }

    /// Whether the writer accepts this line's geometry: finite numbers, a
    /// positive height, and a baseline that runs rightwards within 60 degrees
    /// of the horizontal. It is the writer's own test
    /// ([`layout::LineFrame::new`], which does not depend on the resolution
    /// or the page size for this verdict), so a caller can find out before
    /// writing that a line would be skipped. Whether any word of the line has
    /// a usable box is a separate matter, which the writer reports in
    /// [`PageReport::words_skipped`].
    #[must_use]
    pub fn is_placeable(&self) -> bool {
        layout::LineFrame::new(self.baseline, self.height, 72.0, 1.0).is_some()
    }
}

/// One page to add: the scanner's JPEG exactly as received (or the copy whose
/// orientation tag turns it upright), its resolution, and the lines of text
/// found on it, in the pixels of the image as its tag shows it.
#[derive(Debug, Clone, Copy)]
pub struct Page<'a> {
    /// The JPEG file bytes (embedded as-is; its EXIF orientation tag is
    /// applied by the drawing matrix).
    pub jpeg: &'a [u8],
    /// Scan resolution in dots per inch.
    pub dpi: f64,
    /// Recognised lines, in reading order (the text layer keeps this order).
    pub lines: &'a [Line],
}

/// What [`PdfWriter::add_page`] did with a page.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageReport {
    /// Page width in points.
    pub width_pt: f64,
    /// Page height in points.
    pub height_pt: f64,
    /// Lines written to the text layer (each has at least one word written).
    pub lines_written: usize,
    /// Lines left out because their baseline or height was unusable (not
    /// finite, not positive, or not running rightwards within 60 degrees of
    /// the horizontal) or none of their words could be placed.
    pub lines_skipped: usize,
    /// Words written to the text layer.
    pub words_written: usize,
    /// Words left out: empty, with a horizontal extent that is empty,
    /// negative or not finite, or in a skipped line.
    pub words_skipped: usize,
    /// Of [`words_written`](Self::words_written), the added words
    /// ([`Word::added`]), each in its own `/ScandAdded` marked content.
    pub added_written: usize,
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
    /// What the document says about itself (see [`meta`]).
    metadata: Metadata,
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
            metadata: Metadata::untitled_now(),
        };
        // The comment line of high-bit bytes marks the file as binary.
        writer.put(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n")?;
        Ok(writer)
    }

    /// Set what the document says about itself, written by
    /// [`finish`](Self::finish). Without it the document is titled `Scan` and
    /// dated now.
    #[must_use]
    pub fn with_metadata(mut self, metadata: Metadata) -> Self {
        self.metadata = metadata;
        self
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

        let orientation = orient::exif::read(page.jpeg)
            .and_then(|tag| Orientation::from_tag(u32::from(tag)))
            .unwrap_or_default();
        let (shown_width, shown_height) = orientation.shown_size(info.width, info.height);
        let (width_pt, height_pt) = layout::page_size(shown_width, shown_height, page.dpi);
        let counts =
            self.build_content(page, height_pt, orientation.pdf_matrix(width_pt, height_pt));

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
            lines_written: counts.lines_written,
            lines_skipped: counts.lines_skipped,
            words_written: counts.words_written,
            words_skipped: counts.words_skipped,
            added_written: counts.added_written,
        })
    }

    /// Fill `self.content` with the page's content stream: the image, then
    /// one text object of invisible text per line.
    /// `image` is the matrix that draws the image (the unit square) on the
    /// page, which is `height_pt` high.
    fn build_content(&mut self, page: &Page<'_>, height_pt: f64, image: [f64; 6]) -> Counts {
        let buf = &mut self.content;
        buf.clear();
        buf.extend_from_slice(b"q\n");
        for (n, value) in image.into_iter().enumerate() {
            if n > 0 {
                buf.push(b' ');
            }
            push_num(buf, value);
        }
        buf.extend_from_slice(b" cm\n/Im0 Do\nQ\n");
        let mut counts = Counts::default();
        for line in page.lines {
            let frame = layout::LineFrame::new(line.baseline, line.height, page.dpi, height_pt);
            let placed = frame.map(|f| (f, line.words.iter().filter_map(word_extent).count()));
            let Some((frame, usable)) = placed.filter(|(_, usable)| *usable > 0) else {
                counts.lines_skipped += 1;
                counts.words_skipped += line.words.len();
                continue;
            };
            counts.lines_written += 1;
            counts.words_written += usable;
            counts.words_skipped += line.words.len() - usable;

            buf.extend_from_slice(b"BT\n3 Tr\n/F0 ");
            push_num(buf, frame.font_size);
            buf.extend_from_slice(b" Tf\n");
            let matrix = frame.matrix();
            // The words that can be placed, with their extents.
            let placed: Vec<(&Word, (f64, f64))> = line
                .words
                .iter()
                .filter_map(|w| word_extent(w).map(|e| (w, e)))
                .collect();
            // An added word is marked content of its own, inside the line's
            // text object, so a reader can tell it from Vision's words. The
            // space before it is inside its mark, and so is the space after
            // it when no Vision word comes before it on the line: with the
            // marked content taken out, Vision's words read exactly as
            // without the added words.
            let mut base_seen = false;
            for (n, &(word, extent)) in placed.iter().enumerate() {
                // A real space, stretched across the gap, so extraction
                // gives "a b" and the gap belongs to the text.
                let space = n
                    .checked_sub(1)
                    .map(|p| frame.space_extent(placed[p].1, extent));
                if word.added.is_none() {
                    // After an added word that leads its line, the space is
                    // in that word's mark.
                    let led = n > 0 && placed[n - 1].0.added.is_some() && !base_seen;
                    if !led && let Some((from, to)) = space {
                        let codec = &mut self.codec;
                        push_space(buf, &mut self.glyphs, codec, &frame, matrix, (from, to));
                    }
                    self.glyphs.clear();
                    let glyphs = self.codec.encode(&word.text, &mut self.glyphs);
                    if let Some(run) = frame.run(extent.0, extent.1, glyphs) {
                        push_run(buf, &run, matrix, &self.glyphs);
                    }
                    base_seen = true;
                    continue;
                }
                self.glyphs.clear();
                let glyphs = self.codec.encode(&word.text, &mut self.glyphs);
                let Some(run) = frame.run(extent.0, extent.1, glyphs) else {
                    continue;
                };
                let shown = self.glyphs.clone();
                let _ = writeln!(buf, "/ScandAdded <</Id {}>> BDC", word.added.unwrap_or(0));
                counts.added_written += 1;
                if let Some(gap) = space {
                    push_space(buf, &mut self.glyphs, &mut self.codec, &frame, matrix, gap);
                }
                push_run(buf, &run, matrix, &shown);
                let next = placed.get(n + 1).filter(|next| next.0.added.is_none());
                if let Some(&(_, after)) = next.filter(|_| !base_seen) {
                    let gap = frame.space_extent(extent, after);
                    push_space(buf, &mut self.glyphs, &mut self.codec, &frame, matrix, gap);
                }
                buf.extend_from_slice(b"EMC\n");
            }
            buf.extend_from_slice(b"ET\n");
        }
        counts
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

        // The information dictionary and the XMP packet follow the pages.
        let info_ref = Ref::new(self.next_id);
        let xmp_ref = Ref::new(self.next_id.checked_add(1).ok_or(PdfError::TooManyPages)?);
        let mut chunk = Chunk::new();
        {
            let mut catalog = chunk.indirect(CATALOG).dict();
            catalog
                .pair(Name(b"Type"), Name(b"Catalog"))
                .pair(Name(b"Pages"), PAGE_TREE)
                .pair(Name(b"Metadata"), xmp_ref);
            if let Some(lang) = &self.metadata.lang {
                catalog.pair(Name(b"Lang"), TextStr(lang));
            }
        }
        self.put_object(CATALOG, &chunk)?;
        let mut chunk = Chunk::new();
        {
            let metadata = &self.metadata;
            let mut info = chunk.indirect(info_ref).dict();
            // No `/Creator` here: Spotlight's PDF importer reads it as both
            // `kMDItemCreator` and `kMDItemAuthors`, which would show `scand`
            // as the author (see `meta`). The tool is `xmp:CreatorTool`, and
            // `/Producer` is the encoding application.
            info.pair(Name(b"Title"), TextStr(&metadata.title))
                .pair(Name(b"Producer"), TextStr(&meta::producer()))
                .pair(Name(b"Keywords"), TextStr(meta::KEYWORDS))
                .pair(Name(b"CreationDate"), TextStr(&metadata.pdf_date()))
                .pair(Name(b"ModDate"), TextStr(&metadata.pdf_date()));
        }
        self.put_object(info_ref, &chunk)?;
        let xmp = self.metadata.xmp();
        let mut chunk = Chunk::new();
        chunk.metadata(xmp_ref, &xmp);
        self.put_object(xmp_ref, &chunk)?;

        let xref_start = self.written;
        let size = self.offsets.len() + 1;
        let mut table = String::with_capacity(20 * size + 128);
        // Writing to a String cannot fail.
        let _ = write!(table, "xref\n0 {size}\n0000000000 65535 f \n");
        for offset in &self.offsets {
            let _ = writeln!(table, "{offset:010} 00000 n ");
        }
        // Two identical random identifiers: the document was created, not
        // revised.
        let id = meta::hex(&meta::document_id());
        let _ = write!(
            table,
            "trailer\n<< /Size {size} /Root {} 0 R /Info {} 0 R /ID [<{id}> <{id}>] >>\n\
             startxref\n{xref_start}\n%%EOF\n",
            CATALOG.get(),
            info_ref.get()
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

/// What `build_content` wrote and left out.
#[derive(Default)]
struct Counts {
    lines_written: usize,
    lines_skipped: usize,
    words_written: usize,
    words_skipped: usize,
    added_written: usize,
}

/// The horizontal extent `(left, right)` of a word that can be placed: it has
/// text and its box has a finite, positive width.
fn word_extent(word: &Word) -> Option<(f64, f64)> {
    let right = word.x + word.width;
    (!word.text.is_empty() && word.x.is_finite() && right.is_finite() && word.width > 0.0)
        .then_some((word.x, right))
}

/// Append one run: `Tz`, the text matrix and the encoded string.
/// A space glyph stretched over `(from, to)` on the line's frame (nothing if
/// the frame cannot place it). `glyphs` is scratch.
fn push_space(
    buf: &mut Vec<u8>,
    glyphs: &mut Vec<u8>,
    codec: &mut Codec,
    frame: &layout::LineFrame,
    matrix: [f64; 4],
    (from, to): (f64, f64),
) {
    glyphs.clear();
    let count = codec.encode(" ", glyphs);
    if let Some(run) = frame.run(from, to, count) {
        push_run(buf, &run, matrix, glyphs);
    }
}

fn push_run(buf: &mut Vec<u8>, run: &layout::Run, matrix: [f64; 4], glyphs: &[u8]) {
    push_num(buf, run.h_scale);
    buf.extend_from_slice(b" Tz ");
    for component in matrix {
        push_fixed(buf, component, 6);
        buf.push(b' ');
    }
    push_num(buf, run.x);
    buf.push(b' ');
    push_num(buf, run.y);
    buf.extend_from_slice(b" Tm <");
    for byte in glyphs {
        buf.extend_from_slice(&hex_pair(*byte));
    }
    buf.extend_from_slice(b"> Tj\n");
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
    push_fixed(buf, value, 3);
}

/// Append `value` with at most `decimals` decimals and no trailing zeros.
fn push_fixed(buf: &mut Vec<u8>, value: f64, decimals: usize) {
    let start = buf.len();
    // Writing to a Vec cannot fail.
    let _ = write!(buf, "{value:.decimals$}");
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

    /// A level line whose words rest on `bottom`, each given as
    /// `(text, left, width)`; the text height is `height`.
    fn level_line(words: &[(&str, f64, f64)], bottom: f64, height: f64) -> Line {
        let boxes: Vec<Word> = words
            .iter()
            .map(|&(text, x, width)| Word::new(text, x, bottom - height, width, height))
            .collect();
        let (first, last) = (&boxes[0], &boxes[boxes.len() - 1]);
        let baseline = Baseline {
            start: (first.x, bottom),
            end: (last.x + last.width, bottom),
        };
        Line::new(boxes, baseline, height)
    }

    /// A one-page document on the 40 x 30 px fixture (30 pt tall at 72 dpi).
    fn pdf_with(lines: &[Line], dpi: f64) -> Vec<u8> {
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        w.add_page(&Page {
            jpeg: BASELINE,
            dpi,
            lines,
        })
        .unwrap();
        w.finish().unwrap()
    }

    /// The strings shown by each text object, in order, one `String` per
    /// object, decoded from the two-byte codes (BMP text only).
    fn shown_text(pdf: &[u8]) -> Vec<String> {
        let text = String::from_utf8_lossy(pdf);
        text.split("BT\n")
            .skip(1)
            .map(|block| {
                let block = block.split("ET\n").next().unwrap();
                let mut line = String::new();
                for part in block.split("> Tj\n") {
                    let Some((_, hex)) = part.rsplit_once('<') else {
                        continue;
                    };
                    for pair in hex.as_bytes().chunks(4) {
                        let code = u32::from_str_radix(std::str::from_utf8(pair).unwrap(), 16);
                        line.push(char::from_u32(code.unwrap()).unwrap());
                    }
                }
                line
            })
            .collect()
    }

    /// Every `Tz` and `Tm` of a page's text, in order:
    /// `(tz, [a, b, c, d, e, f])` per shown string.
    fn runs(pdf: &[u8]) -> Vec<(f64, [f64; 6])> {
        let text = String::from_utf8_lossy(pdf);
        let mut out = Vec::new();
        for l in text.lines().filter(|l| l.ends_with("> Tj")) {
            let (tz, rest) = l.split_once(" Tz ").unwrap();
            let (tm, _) = rest.split_once(" Tm ").unwrap();
            let n: Vec<f64> = tm.split(' ').map(|v| v.parse().unwrap()).collect();
            out.push((tz.parse().unwrap(), n.try_into().unwrap()));
        }
        out
    }

    fn two_page_pdf() -> Vec<u8> {
        let lines_a = [level_line(
            &[("Hello", 10.0, 12.0), ("world", 24.0, 12.0)],
            8.0,
            6.0,
        )];
        let lines_b = [level_line(&[("Page2", 4.0, 10.0)], 9.0, 5.0)];
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        w.add_page(&Page {
            jpeg: BASELINE,
            dpi: 144.0,
            lines: &lines_a,
        })
        .unwrap();
        w.add_page(&Page {
            jpeg: GRAY,
            dpi: 72.0,
            lines: &lines_b,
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
        // 8 fixed objects (catalog, pages, 6 font) + 3 per page + the
        // information dictionary and the XMP packet.
        assert_eq!(offsets.len(), 8 + 2 * 3 + 2);
        for (i, &off) in offsets.iter().enumerate() {
            let want = format!("{} 0 obj", i + 1);
            assert!(pdf[off..].starts_with(want.as_bytes()), "object {}", i + 1);
        }
        let text = String::from_utf8_lossy(&pdf);
        assert!(text.contains("/Size 17"), "{text}");
        assert!(text.contains("/Root 1 0 R"));
        assert!(text.contains("/Info 15 0 R"));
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
    fn the_content_stream_draws_the_image_then_one_invisible_text_object_per_line() {
        let pdf = two_page_pdf();
        let text = String::from_utf8_lossy(&pdf);
        assert!(
            text.contains("q\n20 0 0 15 0 0 cm\n/Im0 Do\nQ\nBT\n3 Tr\n/F0 "),
            "{text}"
        );
        assert_eq!(count(&pdf, b"BT\n"), 2, "one text object per line");
        assert_eq!(count(&pdf, b"ET\n"), 2);
        // Page 1: "Hello", a space, "world"; page 2: "Page2".
        assert_eq!(count(&pdf, b" Tj\n"), 4);
        assert_eq!(count(&pdf, b" Tz "), 4);
        assert_eq!(count(&pdf, b" Tf\n"), 2, "one font setting per line");
    }

    #[test]
    fn only_an_added_word_is_wrapped_in_scand_added_marked_content() {
        let plain = level_line(&[("Hello", 10.0, 12.0), ("world", 24.0, 12.0)], 8.0, 6.0);
        let mut marked = plain.clone();
        marked.words[1].added = Some(12);
        let without = pdf_with(std::slice::from_ref(&plain), 72.0);
        assert_eq!(count(&without, b"BDC"), 0);
        assert_eq!(count(&without, b"EMC"), 0);
        let with = pdf_with(&[marked], 72.0);
        let text = String::from_utf8_lossy(&with);
        assert_eq!(count(&with, b"/ScandAdded <</Id 12>> BDC\n"), 1, "{text}");
        assert_eq!(count(&with, b"EMC\n"), 1);
        // The mark wraps the space before the word and the word's own run,
        // inside the line's text object: without it, the line's text is the
        // line without the word.
        let open = find(&with, b"/ScandAdded").unwrap();
        let close = find(&with, b"EMC\n").unwrap();
        let shown = &with[open..close];
        assert_eq!(count(shown, b" Tj\n"), 2);
        assert_eq!(count(&with[..open], b" Tj\n"), 1, "only Hello before it");
        assert!(find(&with, b"BT\n").unwrap() < open && close < find(&with, b"ET\n").unwrap());
        assert_eq!(shown_text(&with), shown_text(&without));
    }

    #[test]
    fn the_run_is_formatted_from_the_hand_computed_placement() {
        // 72 dpi => 1 pt/px, page 30 pt tall: "Hi" over px 4..14, text bottom
        // at y = 9, height 5.
        //   font size 0.75 * 5 = 3.75; bottom = 30 - 9 = 21;
        //   baseline = 21 + (5 - 3.75) / 2 + 0.2 * 3.75 = 21 + 0.625 + 0.75
        //   = 22.375;
        //   natural advance = 2 * 0.5 * 3.75 = 3.75; Tz = 100 * 10 / 3.75
        //   = 266.667.
        let one = pdf_with(&[level_line(&[("Hi", 4.0, 10.0)], 9.0, 5.0)], 72.0);
        let text = String::from_utf8_lossy(&one);
        assert!(
            text.contains(
                "BT\n3 Tr\n/F0 3.75 Tf\n266.667 Tz 1 0 0 1 4 22.375 Tm <00480069> Tj\nET\n"
            ),
            "{text}"
        );
    }

    #[test]
    fn words_share_the_lines_size_and_baseline_whatever_their_own_boxes_say() {
        // Three words whose own boxes have different heights and bottoms (the
        // middle one has a comma) on a line with baseline y = 40 and height
        // 10: every run has the same y (page 30 pt tall: 30 - 20 = 10, plus
        // (10 - 7.5) / 2 + 0.2 * 7.5 = 2.75, so 12.75) and the same font
        // size 0.75 * 10 = 7.5; the words start at their own left edges.
        let boxes = vec![
            Word::new("one", 0.0, 9.0, 20.0, 11.0),
            Word::new("two,", 25.0, 10.0, 24.0, 14.0),
            Word::new("three", 55.0, 11.0, 30.0, 9.0),
        ];
        let baseline = Baseline {
            start: (0.0, 20.0),
            end: (85.0, 20.0),
        };
        let pdf = pdf_with(&[Line::new(boxes, baseline, 10.0)], 72.0);
        let runs = runs(&pdf);
        // word, space, word, space, word
        assert_eq!(runs.len(), 5);
        assert!(
            runs.iter().all(|(_, m)| (m[5] - 12.75).abs() < 1e-9),
            "{runs:?}"
        );
        assert!(runs.iter().all(|(_, m)| m[..4] == [1.0, 0.0, 0.0, 1.0]));
        let xs: Vec<f64> = runs.iter().map(|(_, m)| m[4]).collect();
        assert_eq!(xs, [0.0, 20.0, 25.0, 49.0, 55.0]);
        let text = String::from_utf8_lossy(&pdf);
        assert_eq!(count(text.as_bytes(), b" Tf\n"), 1);
        assert!(text.contains("/F0 7.5 Tf\n"), "{text}");
        // Tz = 100 * width / (glyphs * 0.5 * 7.5): "one" 20/11.25, space
        // 5/3.75, "two," 24/15, space 6/3.75, "three" 30/18.75.
        let tz: Vec<f64> = runs.iter().map(|(t, _)| *t).collect();
        let want = [177.778, 133.333, 160.0, 160.0, 160.0];
        for (got, want) in tz.iter().zip(want) {
            assert!((got - want).abs() < 1e-3, "{tz:?}");
        }
    }

    #[test]
    fn words_are_separated_by_one_space_and_lines_come_out_in_the_order_given() {
        // The second line is given first although it is higher on the page:
        // the writer keeps the caller's order.
        let low = level_line(&[("alpha", 10.0, 30.0), ("beta", 50.0, 24.0)], 90.0, 8.0);
        let high = level_line(
            &[
                ("gamma", 10.0, 30.0),
                ("delta", 50.0, 30.0),
                ("eps", 90.0, 18.0),
            ],
            30.0,
            8.0,
        );
        let pdf = pdf_with(&[low, high], 72.0);
        assert_eq!(shown_text(&pdf), ["alpha beta", "gamma delta eps"]);
    }

    #[test]
    fn touching_and_overlapping_words_still_get_a_positive_space() {
        // "ab" ends at 30; "cd" starts at 30 (touching), "ef" at 50 where
        // "cd" (30..60) is still running (overlap).
        let line = level_line(
            &[("ab", 10.0, 20.0), ("cd", 30.0, 30.0), ("ef", 50.0, 20.0)],
            50.0,
            10.0,
        );
        let pdf = pdf_with(&[line], 72.0);
        assert_eq!(shown_text(&pdf), ["ab cd ef"]);
        let runs = runs(&pdf);
        assert_eq!(runs.len(), 5);
        // The spaces: minimum width 0.05 * 10 = 0.5 pt over a natural
        // 0.5 * 7.5 = 3.75 pt.
        for space in [&runs[1], &runs[3]] {
            assert!((space.0 - 13.333).abs() < 1e-3, "{runs:?}");
        }
        assert!(runs.iter().all(|(tz, _)| *tz > 0.0), "{runs:?}");
        // The first space starts where "ab" ends; the second where "cd" ends.
        assert_eq!(runs[1].1[4], 30.0);
        assert_eq!(runs[3].1[4], 60.0);
    }

    #[test]
    fn a_right_to_left_line_keeps_reading_order_with_the_space_in_the_gap() {
        // Reading order is right to left: "ab" at px 60..80 first, then "cd"
        // at 20..50. The space is the gap 50..60, between them.
        let boxes = vec![
            Word::new("ab", 60.0, 10.0, 20.0, 10.0),
            Word::new("cd", 20.0, 10.0, 30.0, 10.0),
        ];
        let baseline = Baseline {
            start: (20.0, 20.0),
            end: (80.0, 20.0),
        };
        let pdf = pdf_with(&[Line::new(boxes, baseline, 10.0)], 72.0);
        assert_eq!(shown_text(&pdf), ["ab cd"]);
        let xs: Vec<f64> = runs(&pdf).iter().map(|(_, m)| m[4]).collect();
        assert_eq!(xs, [60.0, 50.0, 20.0]);
    }

    #[test]
    fn a_skewed_line_is_written_with_a_rotated_text_matrix() {
        // Baseline falls 5 px over 50 px (slope 0.1) at 72 dpi.
        let boxes = vec![
            Word::new("up", 10.0, 0.0, 20.0, 10.0),
            Word::new("down", 35.0, 0.0, 25.0, 10.0),
        ];
        let baseline = Baseline {
            start: (10.0, 20.0),
            end: (60.0, 25.0),
        };
        let pdf = pdf_with(&[Line::new(boxes, baseline, 10.0)], 72.0);
        assert_eq!(shown_text(&pdf), ["up down"]);
        let runs = runs(&pdf);
        assert_eq!(runs.len(), 3);
        for (_, m) in &runs {
            // cos = 1 / sqrt(1.01) = 0.995037, sin = -0.099504 (the baseline
            // falls to the right, so the text turns clockwise).
            assert!((m[0] - 0.995_037).abs() < 1e-6, "{m:?}");
            assert!((m[1] + 0.099_504).abs() < 1e-6, "{m:?}");
            assert_eq!(m[2], -m[1]);
            assert_eq!(m[3], m[0]);
        }
        // The words sit on one sloped baseline: "down" starts 25 px to the
        // right of "up", so 2.5 pt lower.
        let drop = runs[0].1[5] - runs[2].1[5];
        assert!((drop - 2.5).abs() < 1e-3, "{drop}");
    }

    #[test]
    fn lines_from_boxes_are_level_for_a_slight_tilt_and_sloped_for_a_clear_one() {
        // Five boxes 120 px apart whose bottoms follow the given slope.
        let boxes = |slope: f64| -> Vec<Word> {
            (0..5)
                .map(|n| {
                    let x = 100.0 + 120.0 * f64::from(n);
                    Word::new("w", x, 170.0 + slope * (x - 100.0), 100.0, 30.0)
                })
                .collect()
        };
        let slight = Line::from_boxes(boxes(0.02)).unwrap();
        assert_eq!(slight.baseline.start.1, slight.baseline.end.1);
        let clear = Line::from_boxes(boxes(0.1)).unwrap();
        assert!(clear.baseline.end.1 - clear.baseline.start.1 > 50.0);
        assert!(Line::from_boxes(Vec::new()).is_none());
    }

    #[test]
    fn non_bmp_and_non_latin_words_keep_one_code_per_character() {
        let line = level_line(
            &[
                ("x\u{1F600}y", 10.0, 30.0),
                ("\u{4e2d}\u{6587}", 50.0, 20.0),
            ],
            40.0,
            8.0,
        );
        let pdf = pdf_with(&[line], 72.0);
        let text = String::from_utf8_lossy(&pdf);
        assert!(text.contains("<0078D8000079> Tj\n"), "{text}");
        assert!(text.contains("<4E2D6587> Tj\n"), "{text}");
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
                lines: &[],
            })
            .unwrap();
        assert_eq!((r.lines_written, r.lines_skipped), (0, 0));
        assert_eq!((r.words_written, r.words_skipped), (0, 0));
    }

    #[test]
    fn unplaceable_words_and_lines_are_skipped_and_counted() {
        let level = Baseline {
            start: (0.0, 20.0),
            end: (30.0, 20.0),
        };
        let lines = [
            // Three of four words unplaceable; the line is still written.
            Line::new(
                vec![
                    Word::new("ok", 1.0, 1.0, 5.0, 5.0),
                    Word::new("", 8.0, 1.0, 5.0, 5.0),
                    Word::new("flat", 14.0, 1.0, 0.0, 5.0),
                    Word::new("nan", f64::NAN, 1.0, 5.0, 5.0),
                ],
                level,
                5.0,
            ),
            // No word can be placed: the line is skipped.
            Line::new(vec![Word::new("", 1.0, 1.0, 5.0, 5.0)], level, 5.0),
            // Unusable geometry: the line and its words are skipped.
            Line::new(vec![Word::new("a", 1.0, 1.0, 5.0, 5.0)], level, 0.0),
            Line::new(
                vec![
                    Word::new("b", 1.0, 1.0, 5.0, 5.0),
                    Word::new("c", 8.0, 1.0, 5.0, 5.0),
                ],
                Baseline {
                    start: (30.0, 20.0),
                    end: (0.0, 20.0),
                },
                5.0,
            ),
            // A line with no words at all.
            Line::new(Vec::new(), level, 5.0),
        ];
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        let r = w
            .add_page(&Page {
                jpeg: BASELINE,
                dpi: 72.0,
                lines: &lines,
            })
            .unwrap();
        assert_eq!((r.lines_written, r.lines_skipped), (1, 4));
        assert_eq!((r.words_written, r.words_skipped), (1, 7));
        assert_eq!((r.width_pt, r.height_pt), (40.0, 30.0));
        let pdf = w.finish().unwrap();
        assert_eq!(shown_text(&pdf), ["ok"]);
    }

    #[test]
    fn bad_pages_are_rejected_without_writing_anything() {
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        let before = w.out.len();
        let mut try_page = |jpeg: &[u8], dpi: f64| {
            w.add_page(&Page {
                jpeg,
                dpi,
                lines: &[],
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
                lines: &[],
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
