//! Searchable PDF output.
//!
//! Each scanned page becomes one PDF page whose size is the image size at the
//! scan resolution. [`PdfWriter::add_page`] embeds the page's JPEG untouched
//! as a `DCTDecode` image that fills the page, and the OCR text is drawn on
//! top as invisible text (rendering mode 3) so that search and selection in a
//! viewer land on the printed words. [`PdfWriter::add_picture_page`] and
//! [`PdfWriter::add_layered_page`] write a re-encoded or layered picture
//! ([`pageimage`]) in the same place, with the same text layer.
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
//! A page whose sheet scand placed itself ([`crate::geometry`]) is the
//! rendered page's size, and [`PdfWriter::add_placed_page`] draws the
//! page's JPEG (the scanner's, or a cleaned page's picture) on it, untouched,
//! through the plan's map ([`Placement`])
//! composed with the page's upright turn, clipped to the page: the text
//! layer is in the rendered page's pixels as shown, so it lines up.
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

use crate::geometry::Affine;
use crate::orient::{self, Orientation};
use crate::pageimage;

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

/// One page to add: a JPEG exactly as it is to be embedded (the scanner's as
/// received, the copy whose orientation tag turns it upright, or a cleaned
/// page's picture), its resolution, and the lines of text found on it, in the
/// pixels of the image as its tag shows it.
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

/// Where a page's JPEG goes on a page that [`crate::geometry`] made: the
/// rendered page's size in pixels (before any upright turn) and the map
/// from the JPEG's pixels, as its own orientation tag shows them (the
/// frame the plan was made from), to the rendered page's
/// ([`crate::geometry::FacePlan::to_page`]), and the paper's colour the
/// rendered page fills where no frame pixel lands
/// ([`crate::geometry::FacePlan::paper_rgb`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement {
    /// The rendered page's width in pixels.
    pub width: u32,
    /// The rendered page's height in pixels.
    pub height: u32,
    /// Frame pixels to page pixels (origin top-left, y down).
    pub to_page: Affine,
    /// The colour the page is filled with before the JPEG is drawn, so a
    /// part of the page the JPEG does not cover shows as on the rendered
    /// page.
    pub paper_rgb: [u8; 3],
}

impl Placement {
    /// The matrix that draws a JPEG (the unit square of PDF image space)
    /// of `stored` pixels with orientation tag `own` on a page of
    /// `page_pt` points that shows the rendered page as `shown` says.
    fn image_matrix(
        &self,
        stored: (u32, u32),
        own: Orientation,
        shown: Orientation,
        page_pt: (f64, f64),
    ) -> Affine {
        let from_array = |m: [f64; 6]| Affine {
            a: m[0],
            b: m[1],
            c: m[2],
            d: m[3],
            tx: m[4],
            ty: m[5],
        };
        // The unit square to the frame as shown, y up, then y down.
        let (fw, fh) = own.shown_size(stored.0, stored.1);
        let to_frame = from_array(own.pdf_matrix(f64::from(fw), f64::from(fh)));
        let y_down = Affine {
            d: -1.0,
            ty: f64::from(fh),
            ..Affine::IDENTITY
        };
        // The rendered page's pixels to its unit square (y up), then to the
        // page as shown.
        let (w, h) = (f64::from(self.width), f64::from(self.height));
        let to_unit = Affine {
            a: 1.0 / w,
            d: -1.0 / h,
            ty: 1.0,
            ..Affine::IDENTITY
        };
        let to_points = from_array(shown.pdf_matrix(page_pt.0, page_pt.1));
        to_frame
            .then(&y_down)
            .then(&self.to_page)
            .then(&to_unit)
            .then(&to_points)
    }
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
    /// The page's stored picture (re-encoded or layered) was refused, and
    /// the scan as received was written in its place
    /// ([`crate::pipeline::write_pdf_stored`]); always `false` from the
    /// writer itself.
    pub picture_replaced: bool,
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
    /// A JPEG 2000 picture is not a JP2 file with an image header and the
    /// enumerated colour space of its components.
    InvalidJpx,
    /// A layered page's background and pictures are not all grey or all
    /// colour: a viewer would draw the same paper in two tones.
    MixedColourSpaces,
    /// A re-encoded picture's file is not the size its page says it is:
    /// the file's width and height, then the size said.
    PictureSize((u32, u32), (u32, u32)),
    /// A layered page has no size, a picture region outside the page, or
    /// a background that does not cover the page.
    LayersOutsidePage,
    /// An ink of a layered page has no mask data, a soft mask of a depth
    /// PDF does not have, or a soft mask outside the page.
    BadInkMask,
    /// The resolution is zero, negative or not finite.
    InvalidDpi(f64),
    /// A placed page ([`Placement`]) has no size, or its map is not a
    /// finite, invertible affine map.
    BadPlacement,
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
            Self::InvalidJpx => write!(
                f,
                "picture is not a JPEG 2000 (JP2) file in the enumerated sRGB or greyscale space"
            ),
            Self::MixedColourSpaces => write!(
                f,
                "a layered page's background and pictures are not all grey or all colour"
            ),
            Self::PictureSize((fw, fh), (w, h)) => write!(
                f,
                "a page picture's file is {fw} x {fh} pixels, not the {w} x {h} it is said to be"
            ),
            Self::LayersOutsidePage => write!(
                f,
                "a layered page has no size, a picture outside the page, or a background that \
                 does not cover it"
            ),
            Self::BadInkMask => write!(
                f,
                "an ink of a layered page has no mask data, a mask depth other than 1, 2, 4 or \
                 8 bits, or a mask outside the page"
            ),
            Self::InvalidDpi(d) => write!(f, "invalid resolution {d} dpi"),
            Self::BadPlacement => write!(
                f,
                "a placed page has no size or a map that is not finite and invertible"
            ),
            Self::NoPages => write!(f, "a PDF needs at least one page"),
            Self::TooManyPages => write!(f, "too many pages for one PDF"),
            Self::Io(e) => write!(f, "writing the PDF failed: {e}"),
        }
    }
}

impl PdfError {
    /// Whether this is a validation error: the page was refused before any
    /// byte of it was written, so the document can go on.
    #[must_use]
    pub fn is_validation(&self) -> bool {
        matches!(
            self,
            Self::Jpeg(_)
                | Self::UnsupportedProcess(_)
                | Self::UnsupportedPrecision(_)
                | Self::UnsupportedComponents(_)
                | Self::InvalidJpx
                | Self::MixedColourSpaces
                | Self::PictureSize(..)
                | Self::LayersOutsidePage
                | Self::BadInkMask
                | Self::InvalidDpi(_)
                | Self::BadPlacement
        )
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
    /// A JPEG 2000 image was written: the catalog says the document is PDF
    /// 1.5 (`JPXDecode` is a 1.5 filter; the header stays 1.4).
    pdf_1_5: bool,
    /// Compress content streams ([`with_compressed_content`](Self::with_compressed_content)).
    compress_content: bool,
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
            pdf_1_5: false,
            compress_content: false,
        };
        // The comment line of high-bit bytes marks the file as binary.
        writer.put(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n")?;
        Ok(writer)
    }

    /// Set what the document says about itself, written by
    /// [`finish`](Self::finish). Without it the document is titled `Scan` and
    /// dated with the time [`PdfWriter::new`] ran.
    #[must_use]
    pub fn with_metadata(mut self, metadata: Metadata) -> Self {
        self.metadata = metadata;
        self
    }

    /// Compress each page's content stream (the drawing of its picture and
    /// its invisible text) with Flate. Off by default: content streams are
    /// then written uncompressed.
    #[must_use]
    pub fn with_compressed_content(mut self, compress: bool) -> Self {
        self.compress_content = compress;
        self
    }

    /// Write a page's content stream, compressed if asked.
    fn put_content(&mut self, id: Ref) -> io::Result<()> {
        let content = std::mem::take(&mut self.content);
        let written = if self.compress_content {
            let mut z = flate2::write::ZlibEncoder::new(
                Vec::with_capacity(content.len() / 4),
                flate2::Compression::best(),
            );
            z.write_all(&content)
                .and_then(|()| z.finish())
                .and_then(|packed| self.put_stream(id, " /Filter /FlateDecode", &packed))
        } else {
            self.put_stream(id, "", &content)
        };
        self.content = content;
        written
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
    /// means the output is incomplete.
    pub fn add_page(&mut self, page: &Page<'_>) -> Result<PageReport, PdfError> {
        self.add_jpeg_page(page, None)
    }

    /// Write one page whose sheet [`crate::geometry`] placed: the page is
    /// `placement`'s rendered page as `shown` (the orientation the page
    /// pipeline gave its rendered copy, [`crate::orient`]) shows it, and
    /// `page.jpeg`, the scanner's JPEG or a cleaned page's picture, untouched,
    /// is drawn on it through
    /// the placement's map composed with that turn (and with the JPEG's own
    /// orientation tag), clipped to the page, over the placement's paper
    /// colour (so a part of the page the JPEG does not reach shows as on
    /// the rendered page). `page.lines` are in the
    /// rendered page's pixels as shown, as for [`add_page`](Self::add_page).
    ///
    /// # Errors
    /// As [`add_page`](Self::add_page); [`PdfError::BadPlacement`] for a
    /// placement with no size or an unusable map, and nothing is written.
    pub fn add_placed_page(
        &mut self,
        page: &Page<'_>,
        placement: &Placement,
        shown: Orientation,
    ) -> Result<PageReport, PdfError> {
        self.add_jpeg_page(page, Some((placement, shown)))
    }

    /// [`add_page`](Self::add_page), or with `placed`
    /// [`add_placed_page`](Self::add_placed_page).
    fn add_jpeg_page(
        &mut self,
        page: &Page<'_>,
        placed: Option<(&Placement, Orientation)>,
    ) -> Result<PageReport, PdfError> {
        // Validate everything before the first byte of the page is written.
        if !(page.dpi.is_finite() && page.dpi > 0.0) {
            return Err(PdfError::InvalidDpi(page.dpi));
        }
        if placed.is_some_and(|(p, _)| p.width == 0 || p.height == 0 || !p.to_page.is_usable()) {
            return Err(PdfError::BadPlacement);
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
        let (width_pt, height_pt, matrix, fill) = match placed {
            None => {
                let (shown_width, shown_height) = orientation.shown_size(info.width, info.height);
                let (w, h) = layout::page_size(shown_width, shown_height, page.dpi);
                (w, h, orientation.pdf_matrix(w, h), None)
            }
            Some((placement, shown)) => {
                let (shown_width, shown_height) =
                    shown.shown_size(placement.width, placement.height);
                let (w, h) = layout::page_size(shown_width, shown_height, page.dpi);
                let matrix =
                    placement.image_matrix((info.width, info.height), orientation, shown, (w, h));
                // The drawing matrix maps the unit square onto the page in
                // points, so its scale is the page's size: only finite and
                // invertible is asked of it (the pixel map's scale is
                // checked above).
                if !is_finite_and_invertible(&matrix) {
                    return Err(PdfError::BadPlacement);
                }
                (w, h, matrix.to_array(), Some(placement.paper_rgb))
            }
        };
        let counts = self.build_content(page, (width_pt, height_pt), matrix, fill);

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
        self.put_content(content_ref)?;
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
            picture_replaced: false,
        })
    }

    /// Write one page whose picture is `image` ([`pageimage::Image`], a JPEG
    /// or a JPEG 2000 file of the page as shown, so no orientation is
    /// applied), filling the page at `dpi`, then the invisible text of
    /// `lines` exactly as [`add_page`](Self::add_page) writes it.
    ///
    /// # Errors
    /// As [`add_page`](Self::add_page); an image that is not what it claims
    /// is a validation error ([`check_image`]) and nothing is written.
    pub fn add_picture_page(
        &mut self,
        image: &pageimage::Image,
        dpi: f64,
        lines: &[Line],
    ) -> Result<PageReport, PdfError> {
        if !(dpi.is_finite() && dpi > 0.0) {
            return Err(PdfError::InvalidDpi(dpi));
        }
        let space = check_image(image)?;
        self.pdf_1_5 |= image.codec == pageimage::Codec::Jpx;
        let page_id = self.next_id;
        let last_id = page_id.checked_add(2).ok_or(PdfError::TooManyPages)?;
        let (page_ref, content_ref, image_ref) =
            (Ref::new(page_id), Ref::new(page_id + 1), Ref::new(last_id));
        let (width_pt, height_pt) = layout::page_size(image.width, image.height, dpi);
        self.content.clear();
        self.content.extend_from_slice(b"q\n");
        for (n, value) in [width_pt, 0.0, 0.0, height_pt, 0.0, 0.0]
            .into_iter()
            .enumerate()
        {
            if n > 0 {
                self.content.push(b' ');
            }
            push_num(&mut self.content, value);
        }
        self.content.extend_from_slice(b" cm\n/Im0 Do\nQ\n");
        let counts = self.append_text(lines, dpi, height_pt);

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
        self.put_content(content_ref)?;
        self.put_stream(image_ref, &image_dict(image, space, ""), &image.bytes)?;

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
            picture_replaced: false,
        })
    }

    /// Write a layered page ([`pageimage::Layers`]): the background over the
    /// page (each of its pixels over `background_scale` page pixels from the
    /// top left; the page clips what reaches past it), each picture region at
    /// its place, each ink's stencil (an image mask, CCITT Group 4) filled
    /// with its colour, then the invisible text of `lines` exactly as
    /// [`add_page`](Self::add_page) writes it. The page is the layers' size
    /// at `dpi`; their pixels are the page as shown, so no orientation is
    /// applied.
    ///
    /// # Errors
    /// As [`add_page`](Self::add_page): a layer that is not a JPEG of the
    /// kind the PDF can embed, of the size it claims, a picture outside the
    /// page or a background that does not cover it, is a validation error and
    /// nothing is written ([`check_layers`]).
    pub fn add_layered_page(
        &mut self,
        layers: &pageimage::Layers,
        dpi: f64,
        lines: &[Line],
    ) -> Result<PageReport, PdfError> {
        if !(dpi.is_finite() && dpi > 0.0) {
            return Err(PdfError::InvalidDpi(dpi));
        }
        let spaces = LayerSpaces::of(layers)?;
        self.pdf_1_5 |= std::iter::once(&layers.background)
            .chain(layers.pictures.iter().map(|p| &p.image))
            .any(|i| i.codec == pageimage::Codec::Jpx);
        let images = 1 + layers.pictures.len() + layers.inks.len() + soft_masks(layers);
        let count = i32::try_from(images + 2).map_err(|_| PdfError::TooManyPages)?;
        let page_id = self.next_id;
        let last_id = page_id
            .checked_add(count - 1)
            .ok_or(PdfError::TooManyPages)?;
        let page_ref = Ref::new(page_id);
        let content_ref = Ref::new(page_id + 1);
        let image_ref = |n: usize| Ref::new(page_id + 2 + i32::try_from(n).unwrap_or(0));

        let (width_pt, height_pt) = layout::page_size(layers.width, layers.height, dpi);
        self.content.clear();
        push_layer_draws(&mut self.content, layers, 72.0 / dpi, (width_pt, height_pt));
        let counts = self.append_text(lines, dpi, height_pt);

        // Page object: the images are numbered after the content stream,
        // background, pictures, then the inks' stencils.
        let mut chunk = Chunk::new();
        {
            let mut p = chunk.page(page_ref);
            p.media_box(Rect::new(0.0, 0.0, to_f32(width_pt), to_f32(height_pt)));
            p.parent(PAGE_TREE);
            p.contents(content_ref);
            let mut resources = p.resources();
            {
                let mut x_objects = resources.x_objects();
                x_objects.pair(Name(b"Bg"), image_ref(0));
                for n in 0..layers.pictures.len() {
                    x_objects.pair(Name(format!("P{n}").as_bytes()), image_ref(1 + n));
                }
                for n in 0..layers.inks.len() {
                    let at = 1 + layers.pictures.len() + n;
                    x_objects.pair(Name(format!("I{n}").as_bytes()), image_ref(at));
                }
            }
            resources.fonts().pair(Name(b"F0"), FONT);
        }
        self.put_object(page_ref, &chunk)?;
        self.put_content(content_ref)?;
        self.put_layer_images(layers, &spaces, image_ref(0))?;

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
            picture_replaced: false,
        })
    }

    /// The image objects of a layered page, numbered from `first`:
    /// background, pictures, then the inks' stencils.
    fn put_layer_images(
        &mut self,
        layers: &pageimage::Layers,
        spaces: &LayerSpaces,
        first: Ref,
    ) -> io::Result<()> {
        let image_ref = |n: usize| Ref::new(first.get() + i32::try_from(n).unwrap_or(0));
        let dict = image_dict(&layers.background, spaces.background, " /Interpolate true");
        self.put_stream(image_ref(0), &dict, &layers.background.bytes)?;
        for (n, (p, space)) in layers.pictures.iter().zip(&spaces.pictures).enumerate() {
            let dict = image_dict(&p.image, space, "");
            self.put_stream(image_ref(1 + n), &dict, &p.image.bytes)?;
        }
        // A stencil mask paints the current fill colour where its bit is 0
        // (`/Decode [0 1]`, the default), and Group 4's black pixels decode
        // to 0 (`/BlackIs1 false`, the default): the ink's pixels. A soft
        // ink is one pixel of its colour with a soft mask the size of its
        // rectangle (an image and its soft mask are both mapped to the unit
        // square, so their sizes may differ); the soft masks follow the
        // inks.
        let mut next_mask = 1 + layers.pictures.len() + layers.inks.len();
        for (n, ink) in layers.inks.iter().enumerate() {
            let at = image_ref(1 + layers.pictures.len() + n);
            match &ink.mask {
                pageimage::Mask::Stencil { g4 } => {
                    let dict = format!(
                        " /Type /XObject /Subtype /Image /Width {w} /Height {h} /ImageMask true /BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns {w} /Rows {h} >>",
                        w = layers.width,
                        h = layers.height
                    );
                    self.put_stream(at, &dict, g4)?;
                }
                pageimage::Mask::Soft {
                    flate,
                    bits,
                    width,
                    height,
                    ..
                } => {
                    let mask = image_ref(next_mask);
                    next_mask += 1;
                    let dict = format!(
                        " /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8 /SMask {} 0 R",
                        mask.get()
                    );
                    self.put_stream(at, &dict, &ink.colour)?;
                    let dict = format!(
                        " /Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceGray /BitsPerComponent {bits} /Filter /FlateDecode",
                    );
                    self.put_stream(mask, &dict, flate)?;
                }
            }
        }
        Ok(())
    }

    /// Fill `self.content` with the page's content stream: the image, then
    /// one text object of invisible text per line.
    /// `image` is the matrix that draws the image (the unit square) on the
    /// page, which is `size_pt` (width, height); with `fill` (a placed page)
    /// the page is clipped to itself and filled with that colour, and then
    /// the image is drawn, clipped to the page.
    fn build_content(
        &mut self,
        page: &Page<'_>,
        size_pt: (f64, f64),
        image: [f64; 6],
        fill: Option<[u8; 3]>,
    ) -> Counts {
        let (width_pt, height_pt) = size_pt;
        let buf = &mut self.content;
        buf.clear();
        buf.extend_from_slice(b"q\n");
        if let Some(rgb) = fill {
            let rect = |buf: &mut Vec<u8>| {
                buf.extend_from_slice(b"0 0 ");
                push_num(buf, width_pt);
                buf.push(b' ');
                push_num(buf, height_pt);
                buf.extend_from_slice(b" re");
            };
            rect(buf);
            buf.extend_from_slice(b" W n\n");
            for value in rgb {
                push_fixed(buf, f64::from(value) / 255.0, 4);
                buf.push(b' ');
            }
            buf.extend_from_slice(b"rg\n");
            rect(buf);
            buf.extend_from_slice(b" f\n");
        }
        for (n, value) in image.into_iter().enumerate() {
            if n > 0 {
                buf.push(b' ');
            }
            push_num(buf, value);
        }
        buf.extend_from_slice(b" cm\n/Im0 Do\nQ\n");
        self.append_text(page.lines, page.dpi, height_pt)
    }

    /// Append to `self.content` one text object of invisible text per line
    /// of `lines` (pixels at `dpi`, on a page `height_pt` high).
    fn append_text(&mut self, lines: &[Line], dpi: f64, height_pt: f64) -> Counts {
        let buf = &mut self.content;
        let mut counts = Counts::default();
        for line in lines {
            let frame = layout::LineFrame::new(line.baseline, line.height, dpi, height_pt);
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
            if self.pdf_1_5 {
                catalog.pair(Name(b"Version"), Name(b"1.5"));
            }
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

/// The colour spaces of a layered page's JPEGs, once each is known to be
/// one the PDF can embed as it claims to be.
struct LayerSpaces {
    background: &'static str,
    pictures: Vec<&'static str>,
}

/// Whether the writer takes `image` as a page or layer image as it claims
/// to be, and the colour space it is written in: a JPEG frame the PDF reads,
/// or a JP2 file ([`jp2_header`]) whose colour specification is the
/// enumerated sRGB or greyscale space of its components (no ICC profile a
/// viewer could prefer to the `/ColorSpace` given), of 8 bits, the size and
/// kind it says.
///
/// # Errors
/// The validation error [`PdfWriter::add_picture_page`] or
/// [`PdfWriter::add_layered_page`] would return.
pub fn check_image(image: &pageimage::Image) -> Result<&'static str, PdfError> {
    let (width, height, components, precision) = match image.codec {
        pageimage::Codec::Jpeg => {
            let info = jpeg::parse_header(&image.bytes)?;
            if let Process::Other(marker) = info.process {
                return Err(PdfError::UnsupportedProcess(marker));
            }
            (info.width, info.height, info.components, info.precision)
        }
        pageimage::Codec::Jpx => {
            let header = jp2_header(&image.bytes).ok_or(PdfError::InvalidJpx)?;
            let space = match header.2 {
                1 => JP2_GREYSCALE,
                _ => JP2_SRGB,
            };
            if header.4 != Some(space) {
                return Err(PdfError::InvalidJpx);
            }
            (header.0, header.1, header.2, header.3)
        }
    };
    if precision != 8 {
        return Err(PdfError::UnsupportedPrecision(precision));
    }
    if (width, height) != (image.width, image.height) {
        return Err(PdfError::PictureSize(
            (width, height),
            (image.width, image.height),
        ));
    }
    match (components, image.grey) {
        (1, true) => Ok("/DeviceGray"),
        (3, false) => Ok("/DeviceRGB"),
        (n, _) => Err(PdfError::UnsupportedComponents(n)),
    }
}

/// The enumerated colour space of sRGB in a JP2 colour specification box.
const JP2_SRGB: u32 = 16;
/// The enumerated greyscale space.
const JP2_GREYSCALE: u32 = 17;

/// The width, height, components and bits a component of a JP2 file (the
/// JPEG 2000 file format PDF's `JPXDecode` reads, not a bare codestream):
/// its signature box first, then its header box's image header; and the
/// enumerated colour space of the header box's first colour specification
/// (`None` when it is an ICC profile or there is none). `None` for anything
/// else.
fn jp2_header(bytes: &[u8]) -> Option<(u32, u32, u8, u8, Option<u32>)> {
    const SIGNATURE: [u8; 12] = [0, 0, 0, 12, b'j', b'P', b' ', b' ', 0x0D, 0x0A, 0x87, 0x0A];
    if bytes.get(..12)? != SIGNATURE {
        return None;
    }
    let be32 = |b: &[u8], at: usize| -> Option<u32> {
        Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?))
    };
    // The top-level boxes, then the header's.
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let length = be32(bytes, at)? as usize;
        let kind = bytes.get(at + 4..at + 8)?;
        if length < 8 {
            return None;
        }
        if kind == b"jp2h" {
            let header = bytes.get(at + 8..at + length)?;
            let mut inner = 0;
            let mut image = None;
            let mut space = None;
            let mut colours = 0;
            while inner + 8 <= header.len() {
                let size = be32(header, inner)? as usize;
                if size < 8 {
                    return None;
                }
                let kind = header.get(inner + 4..inner + 8)?;
                let body = header.get(inner + 8..inner + size)?;
                if kind == b"ihdr" && image.is_none() {
                    let body = body.get(..14)?;
                    let height = be32(body, 0)?;
                    let width = be32(body, 4)?;
                    let components = u8::try_from(u16::from_be_bytes([body[8], body[9]])).ok()?;
                    // Bits less one; the top bit is the sign.
                    let bits = (body[10] & 0x7F) + 1;
                    image = Some((width, height, components, bits));
                } else if kind == b"colr" {
                    // Method 1 (enumerated) then its space; the first box
                    // is the one a reader uses.
                    if colours == 0 && body.first() == Some(&1) {
                        space = be32(body, 3);
                    }
                    colours += 1;
                }
                inner += size;
            }
            let (width, height, components, bits) = image?;
            return Some((width, height, components, bits, space));
        }
        at += length;
    }
    None
}

/// The dictionary entries of a picture image: its size, colour space
/// `space`, eight bits a component and its filter, then `extra`.
fn image_dict(image: &pageimage::Image, space: &str, extra: &str) -> String {
    let filter = match image.codec {
        pageimage::Codec::Jpeg => "/DCTDecode",
        pageimage::Codec::Jpx => "/JPXDecode",
    };
    format!(
        " /Type /XObject /Subtype /Image /Width {} /Height {} /ColorSpace {space} /BitsPerComponent 8 /Filter {filter}{extra}",
        image.width, image.height
    )
}

/// Whether [`PdfWriter::add_layered_page`] takes `layers`: every image as
/// [`check_image`] says, the background and every picture in one colour
/// space, every picture inside the page, a background that covers the page,
/// and inks with stencil data.
///
/// # Errors
/// The validation error [`PdfWriter::add_layered_page`] would return.
pub fn check_layers(layers: &pageimage::Layers) -> Result<(), PdfError> {
    LayerSpaces::of(layers).map(|_| ())
}

impl LayerSpaces {
    /// See [`check_layers`].
    fn of(layers: &pageimage::Layers) -> Result<Self, PdfError> {
        let background = check_image(&layers.background)?;
        let (cover_w, cover_h) = layers.background_cover();
        if cover_w < u64::from(layers.width) || cover_h < u64::from(layers.height) {
            return Err(PdfError::LayersOutsidePage);
        }
        let mut pictures = Vec::with_capacity(layers.pictures.len());
        for p in &layers.pictures {
            let inside = u64::from(p.x) + u64::from(p.image.width) <= u64::from(layers.width)
                && u64::from(p.y) + u64::from(p.image.height) <= u64::from(layers.height);
            if !inside {
                return Err(PdfError::LayersOutsidePage);
            }
            let space = check_image(&p.image)?;
            if space != background {
                return Err(PdfError::MixedColourSpaces);
            }
            pictures.push(space);
        }
        let bad_mask = |m: &pageimage::Mask| match m {
            pageimage::Mask::Stencil { g4 } => g4.is_empty(),
            pageimage::Mask::Soft {
                flate,
                bits,
                x,
                y,
                width,
                height,
            } => {
                flate.is_empty()
                    || !matches!(bits, 1 | 2 | 4 | 8)
                    || *width == 0
                    || *height == 0
                    || u64::from(*x) + u64::from(*width) > u64::from(layers.width)
                    || u64::from(*y) + u64::from(*height) > u64::from(layers.height)
            }
        };
        if layers.width == 0 || layers.height == 0 {
            return Err(PdfError::LayersOutsidePage);
        }
        if layers.inks.iter().any(|i| bad_mask(&i.mask)) {
            return Err(PdfError::BadInkMask);
        }
        Ok(Self {
            background,
            pictures,
        })
    }
}

/// The soft masks of a layered page: one object each, after the inks.
fn soft_masks(layers: &pageimage::Layers) -> usize {
    layers
        .inks
        .iter()
        .filter(|i| matches!(i.mask, pageimage::Mask::Soft { .. }))
        .count()
}

/// Append the drawing of a layered page's images to `buf`: the background
/// from the top left over the page pixels it covers (the `MediaBox` clips the
/// rest), each picture at its place (`scale` points a pixel), each ink's
/// stencil over the whole page (`size` in points) in its colour.
fn push_layer_draws(
    buf: &mut Vec<u8>,
    layers: &pageimage::Layers,
    scale: f64,
    (width_pt, height_pt): (f64, f64),
) {
    let draw = |buf: &mut Vec<u8>, name: &str, matrix: [f64; 6]| {
        for (n, value) in matrix.iter().enumerate() {
            if n > 0 {
                buf.push(b' ');
            }
            push_num(buf, *value);
        }
        let _ = write!(buf, " cm\n/{name} Do\nQ\n");
    };
    #[allow(clippy::cast_precision_loss)] // page pixels, far below 2^52
    let (cover_w, cover_h) = {
        let (w, h) = layers.background_cover();
        (w as f64 * scale, h as f64 * scale)
    };
    buf.extend_from_slice(b"q\n");
    draw(
        buf,
        "Bg",
        [cover_w, 0.0, 0.0, cover_h, 0.0, height_pt - cover_h],
    );
    for (n, p) in layers.pictures.iter().enumerate() {
        let w = f64::from(p.image.width) * scale;
        let h = f64::from(p.image.height) * scale;
        let x = f64::from(p.x) * scale;
        let y = height_pt - f64::from(p.y) * scale - h;
        buf.extend_from_slice(b"q\n");
        draw(buf, &format!("P{n}"), [w, 0.0, 0.0, h, x, y]);
    }
    for (n, ink) in layers.inks.iter().enumerate() {
        buf.extend_from_slice(b"q\n");
        match &ink.mask {
            pageimage::Mask::Stencil { .. } => {
                for c in ink.colour {
                    push_fixed(buf, f64::from(c) / 255.0, 4);
                    buf.push(b' ');
                }
                buf.extend_from_slice(b"rg\n");
                draw(
                    buf,
                    &format!("I{n}"),
                    [width_pt, 0.0, 0.0, height_pt, 0.0, 0.0],
                );
            }
            // A soft ink carries its colour; it is drawn over its rectangle.
            pageimage::Mask::Soft {
                x,
                y,
                width,
                height,
                ..
            } => {
                let w = f64::from(*width) * scale;
                let h = f64::from(*height) * scale;
                let left = f64::from(*x) * scale;
                let bottom = height_pt - f64::from(*y) * scale - h;
                draw(buf, &format!("I{n}"), [w, 0.0, 0.0, h, left, bottom]);
            }
        }
    }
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

/// Whether `m` and its inverse are finite (so it is invertible), at any
/// scale.
fn is_finite_and_invertible(m: &Affine) -> bool {
    let finite = |m: &Affine| m.to_array().iter().all(|v| v.is_finite());
    finite(m) && finite(&m.inverse())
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

    /// A 40 x 30 layered page from the fixtures: the grey fixture (24 x 16)
    /// as the background at two page pixels a pixel and again as a picture
    /// at (0, 0), and two inks, a red bar and a black one.
    fn layers() -> pageimage::Layers {
        let jpeg = |bytes: &[u8], width, height, grey| pageimage::Image {
            bytes: bytes.to_vec(),
            width,
            height,
            grey,
            codec: pageimage::Codec::Jpeg,
        };
        let mut red = pageimage::raster::Bitmap::new(40, 30);
        red.set_run(10, 5, 35);
        let mut black = pageimage::raster::Bitmap::new(40, 30);
        black.set_run(20, 5, 35);
        pageimage::Layers {
            width: 40,
            height: 30,
            background: jpeg(GRAY, 24, 16, true),
            background_scale: 2,
            pictures: vec![pageimage::Picture {
                x: 0,
                y: 0,
                image: jpeg(GRAY, 24, 16, true),
            }],
            inks: vec![
                pageimage::Ink {
                    colour: [204, 0, 51],
                    mask: pageimage::Mask::Stencil {
                        g4: pageimage::g4::encode(&red),
                    },
                },
                pageimage::Ink {
                    colour: [0, 0, 0],
                    mask: pageimage::Mask::Stencil {
                        g4: pageimage::g4::encode(&black),
                    },
                },
            ],
            bitonal: false,
        }
    }

    #[test]
    fn a_soft_ink_is_one_pixel_of_its_colour_with_a_soft_mask_over_its_rectangle() {
        let mut layers = layers();
        // The black ink as a 4-bit soft mask of 20 x 3 pixels from (5, 19).
        let mut c = pageimage::edge::Coverage::new(5, 19, 20, 3, 4);
        c.values.fill(15);
        layers.inks[1].mask = pageimage::encode_mask(&pageimage::guard::Cover::Soft(c));
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        w.add_layered_page(&layers, 72.0, &[]).unwrap();
        let pdf = w.finish().unwrap();
        let text = String::from_utf8_lossy(&pdf);
        // Drawn over its rectangle: 20 x 3 points, its bottom 30 - 19 - 3
        // = 8 points up; no fill colour (the image carries it).
        assert!(
            text.contains("/I0 Do\nQ\nq\n20 0 0 3 5 8 cm\n/I1 Do\nQ\n"),
            "{text}"
        );
        // Page 9, content 10, background 11, picture 12, inks 13 and 14,
        // the soft mask 15.
        assert!(text.contains(
            "14 0 obj\n<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8 /SMask 15 0 R /Length 3 >>\nstream\n\0\0\0\nendstream"
        ), "{text}");
        assert!(
            text.contains(
                "15 0 obj\n<< /Type /XObject /Subtype /Image /Width 20 /Height 3 /ColorSpace /DeviceGray /BitsPerComponent 4 /Filter /FlateDecode"
            ),
            "{text}"
        );
        let offsets = xref_offsets(&pdf);
        for (i, &off) in offsets.iter().enumerate() {
            assert!(pdf[off..].starts_with(format!("{} 0 obj", i + 1).as_bytes()));
        }
        // A rectangle outside the page, or a depth a PDF image cannot have,
        // is refused before anything is written.
        let mut outside = layers.clone();
        if let pageimage::Mask::Soft { x, .. } = &mut outside.inks[1].mask {
            *x = 21;
        }
        assert!(matches!(check_layers(&outside), Err(PdfError::BadInkMask)));
        let mut depth = layers.clone();
        if let pageimage::Mask::Soft { bits, .. } = &mut depth.inks[1].mask {
            *bits = 3;
        }
        assert!(matches!(check_layers(&depth), Err(PdfError::BadInkMask)));
        assert!(check_layers(&layers).is_ok());
    }

    #[test]
    fn a_layered_page_draws_background_pictures_and_inks_then_the_same_text() {
        let lines = [level_line(
            &[("Hello", 10.0, 12.0), ("world", 24.0, 12.0)],
            8.0,
            6.0,
        )];
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        let report = w.add_layered_page(&layers(), 72.0, &lines).unwrap();
        assert_eq!((report.width_pt, report.height_pt), (40.0, 30.0));
        assert_eq!((report.lines_written, report.words_written), (1, 2));
        let pdf = w.finish().unwrap();
        let text = String::from_utf8_lossy(&pdf);
        // The background covers 48 x 32 page pixels from the top left: it
        // reaches 2 points below the page, which clips it.
        assert!(
            text.contains(
                "q\n48 0 0 32 0 -2 cm\n/Bg Do\nQ\nq\n24 0 0 16 0 14 cm\n/P0 Do\nQ\n\
                 q\n0.8 0 0.2 rg\n40 0 0 30 0 0 cm\n/I0 Do\nQ\n\
                 q\n0 0 0 rg\n40 0 0 30 0 0 cm\n/I1 Do\nQ\nBT\n"
            ),
            "{text}"
        );
        assert_eq!(
            count(&pdf, b"/ImageMask true /BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns 40 /Rows 30 >>"),
            2
        );
        assert!(
            text.contains(
                "/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode /Interpolate true"
            ),
            "{text}"
        );
        let offsets = xref_offsets(&pdf);
        for (i, &off) in offsets.iter().enumerate() {
            assert!(pdf[off..].starts_with(format!("{} 0 obj", i + 1).as_bytes()));
        }
        // Page 9, content 10, background 11, picture 12, inks 13 and 14.
        assert!(text.contains("/I0 13 0 R"), "{text}");
        assert!(text.contains("/I1 14 0 R"), "{text}");
        assert_eq!(count(&pdf, b"/Subtype /Image"), 4);
        // The text layer is the one add_page writes.
        let plain = pdf_with(&lines, 72.0);
        assert_eq!(shown_text(&pdf), shown_text(&plain));
        assert_eq!(runs(&pdf), runs(&plain));
    }

    #[test]
    fn a_layered_page_without_ink_has_no_mask_and_bad_layers_write_nothing() {
        let mut bare = layers();
        bare.inks.clear();
        bare.pictures.clear();
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        w.add_layered_page(&bare, 72.0, &[]).unwrap();
        let before = w.out.len();
        let mut outside = layers();
        outside.pictures[0].x = 17;
        assert!(matches!(
            w.add_layered_page(&outside, 72.0, &[]),
            Err(PdfError::LayersOutsidePage)
        ));
        let mut wrong_kind = layers();
        wrong_kind.background.grey = false;
        assert!(matches!(
            w.add_layered_page(&wrong_kind, 72.0, &[]),
            Err(PdfError::UnsupportedComponents(1))
        ));
        // A colour picture on a grey background: two tones of one paper.
        let mut mixed = layers();
        mixed.pictures[0].image = pageimage::Image {
            bytes: BASELINE.to_vec(),
            width: 40,
            height: 30,
            grey: false,
            codec: pageimage::Codec::Jpeg,
        };
        assert!(matches!(
            w.add_layered_page(&mixed, 72.0, &[]),
            Err(PdfError::MixedColourSpaces)
        ));
        let mut wrong_size = layers();
        wrong_size.background.width = 25;
        let refused = w.add_layered_page(&wrong_size, 72.0, &[]);
        assert!(
            matches!(refused, Err(PdfError::PictureSize(_, (25, _)))),
            "{refused:?}"
        );
        let mut short = layers();
        short.background_scale = 1;
        assert!(
            matches!(
                w.add_layered_page(&short, 72.0, &[]),
                Err(PdfError::LayersOutsidePage)
            ),
            "does not cover the page"
        );
        let mut empty_ink = layers();
        empty_ink.inks[1].mask = pageimage::Mask::Stencil { g4: Vec::new() };
        assert!(matches!(
            w.add_layered_page(&empty_ink, 72.0, &[]),
            Err(PdfError::BadInkMask)
        ));
        let mut no_size = layers();
        no_size.width = 0;
        assert!(matches!(
            check_layers(&no_size),
            Err(PdfError::LayersOutsidePage)
        ));
        assert!(
            PdfError::PictureSize((40, 30), (25, 30))
                .to_string()
                .contains("40 x 30 pixels, not the 25 x 30")
        );
        assert!(check_layers(&layers()).is_ok());
        assert!(check_layers(&short).is_err());
        assert!(matches!(
            w.add_layered_page(&layers(), 0.0, &[]),
            Err(PdfError::InvalidDpi(_))
        ));
        assert_eq!(w.out.len(), before, "nothing written for rejected pages");
        let pdf = w.finish().unwrap();
        let text = String::from_utf8_lossy(&pdf);
        assert!(!text.contains("/ImageMask"), "{text}");
        assert!(!text.contains("/I0"), "{text}");
    }

    #[test]
    fn compressed_content_inflates_to_the_same_stream_and_is_off_by_default() {
        let lines = [level_line(
            &[("Hello", 10.0, 12.0), ("world", 24.0, 12.0)],
            8.0,
            6.0,
        )];
        let plain = pdf_with(&lines, 72.0);
        let mut w = PdfWriter::new(Vec::new())
            .unwrap()
            .with_compressed_content(true);
        w.add_page(&Page {
            jpeg: BASELINE,
            dpi: 72.0,
            lines: &lines,
        })
        .unwrap();
        let packed = w.finish().unwrap();
        // Object 10 is the page's content stream (page 9, image 11).
        let stream = |pdf: &[u8]| -> (bool, Vec<u8>) {
            let at = find(pdf, b"10 0 obj\n<<").unwrap();
            let dict = at..at + find(&pdf[at..], b"stream\n").unwrap();
            let flate = find(&pdf[dict.clone()], b"/FlateDecode").is_some();
            let start = dict.end + b"stream\n".len();
            let end = start + find(&pdf[start..], b"\nendstream").unwrap();
            (flate, pdf[start..end].to_vec())
        };
        let (plain_flate, plain_content) = stream(&plain);
        let (packed_flate, packed_content) = stream(&packed);
        assert!(!plain_flate && packed_flate);
        let mut inflated = Vec::new();
        std::io::Read::read_to_end(
            &mut flate2::read::ZlibDecoder::new(&packed_content[..]),
            &mut inflated,
        )
        .unwrap();
        assert!(inflated == plain_content, "inflated content differs");
        assert!(packed_content.len() < plain_content.len());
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

    /// The centre of the pixels darker than half of `image`, or `None`.
    #[allow(clippy::cast_precision_loss)] // pixel indices of a small page
    fn dark_centre(image: &crate::imageio::RgbaImage) -> Option<(f64, f64)> {
        let w = image.width() as usize;
        let (mut n, mut sx, mut sy) = (0.0, 0.0, 0.0);
        for (k, p) in image.pixels().as_chunks::<4>().0.iter().enumerate() {
            if p[1] < 128 {
                n += 1.0;
                sx += (k % w) as f64 + 0.5;
                sy += (k / w) as f64 + 0.5;
            }
        }
        (n > 0.0).then(|| (sx / n, sy / n))
    }

    #[test]
    fn a_placed_page_draws_the_jpeg_through_the_map_and_the_turn_clipped_to_the_page() {
        use crate::imageio::{jpeg_of_pixels, render_pdf_page};
        // A 400 x 600 frame at 72 dpi (a pixel a point), white with a black
        // 20 x 20 square at (100, 200); the map moves it by (-50, -40) onto
        // a 300 x 500 page, so the square's centre lands at (60, 170).
        let (fw, fh) = (400_u32, 600_u32);
        let mut px = vec![255_u8; (fw * fh * 4) as usize];
        for y in 200..220 {
            for x in 100..120 {
                let k = ((y * fw + x) * 4) as usize;
                px[k..k + 3].fill(0);
            }
        }
        let jpeg = jpeg_of_pixels(&px, fw, fh, 4, 0.95).unwrap();
        let placement = Placement {
            width: 300,
            height: 500,
            to_page: Affine {
                tx: -50.0,
                ty: -40.0,
                ..Affine::IDENTITY
            },
            paper_rgb: [255, 255, 255],
        };
        for (shown, size, centre) in [
            (Orientation::Up, (300.0, 500.0), (60.0, 170.0)),
            (Orientation::Down, (300.0, 500.0), (240.0, 330.0)),
            (Orientation::Right, (500.0, 300.0), (330.0, 60.0)),
        ] {
            let mut w = PdfWriter::new(Vec::new()).unwrap();
            let page = Page {
                jpeg: &jpeg,
                dpi: 72.0,
                lines: &[],
            };
            let report = w.add_placed_page(&page, &placement, shown).unwrap();
            assert_eq!((report.width_pt, report.height_pt), size, "{shown}");
            let pdf = w.finish().unwrap();
            let clip = format!("0 0 {} {} re W n", size.0, size.1);
            assert!(find(&pdf, clip.as_bytes()).is_some(), "{shown}: clipped");
            // The JPEG is embedded as received.
            assert!(find(&pdf, &jpeg).is_some(), "{shown}: untouched");
            let drawn = render_pdf_page(&pdf, 0, 1.0).unwrap();
            let (x, y) = dark_centre(&drawn).unwrap();
            assert!(
                (x - centre.0).abs() < 1.0 && (y - centre.1).abs() < 1.0,
                "{shown}: ({x:.1}, {y:.1}) not ({}, {})",
                centre.0,
                centre.1
            );
        }
        // A placement with no size or an unusable map is refused, and
        // nothing is written.
        for bad in [
            Placement {
                width: 0,
                ..placement
            },
            Placement {
                to_page: Affine {
                    a: 0.0,
                    d: 0.0,
                    ..Affine::IDENTITY
                },
                ..placement
            },
        ] {
            let mut w = PdfWriter::new(Vec::new()).unwrap();
            let page = Page {
                jpeg: &jpeg,
                dpi: 72.0,
                lines: &[],
            };
            let e = w.add_placed_page(&page, &bad, Orientation::Up).unwrap_err();
            assert!(matches!(e, PdfError::BadPlacement) && e.is_validation());
            assert!(matches!(w.finish(), Err(PdfError::NoPages)));
        }
    }

    #[test]
    fn a_natural_page_larger_than_a_thousand_points_is_placed() {
        use crate::imageio::jpeg_of_pixels;
        // A 1275 x 3750 frame at 150 dpi placed at life size: a 612 x 1800
        // point page, whose drawing matrix scales the unit square by more
        // than 1000. The pixel map is the identity, well within its cap.
        let (fw, fh) = (1275_u32, 3750_u32);
        let mut px = vec![238_u8; (fw * fh * 4) as usize];
        px[..400].fill(0);
        let jpeg = jpeg_of_pixels(&px, fw, fh, 4, 0.5).unwrap();
        let placement = Placement {
            width: fw,
            height: fh,
            to_page: Affine::IDENTITY,
            paper_rgb: [238, 238, 238],
        };
        let page = Page {
            jpeg: &jpeg,
            dpi: 150.0,
            lines: &[],
        };
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        let report = w
            .add_placed_page(&page, &placement, Orientation::Up)
            .unwrap();
        assert_eq!((report.width_pt, report.height_pt), (612.0, 1800.0));
        let pdf = w.finish().unwrap();
        assert!(find(&pdf, &jpeg).is_some());
        // A pixel map beyond its cap is still refused.
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        let huge = Placement {
            to_page: Affine {
                a: 2000.0,
                d: 2000.0,
                ..Affine::IDENTITY
            },
            ..placement
        };
        let e = w
            .add_placed_page(&page, &huge, Orientation::Up)
            .unwrap_err();
        assert!(matches!(e, PdfError::BadPlacement));
    }

    #[test]
    fn a_placed_page_is_paper_coloured_where_the_jpeg_does_not_reach() {
        use crate::imageio::{jpeg_of_pixels, render_pdf_page};
        // A 400 x 600 white frame at 72 dpi reduced to half size at the top
        // left of a 400 x 600 page: the page's lower right is not covered
        // by the JPEG and shows the paper's colour, as the rendered page
        // fills it.
        let (fw, fh) = (400_u32, 600_u32);
        let px = vec![255_u8; (fw * fh * 4) as usize];
        let jpeg = jpeg_of_pixels(&px, fw, fh, 4, 0.95).unwrap();
        let paper = [200_u8, 180, 120];
        let placement = Placement {
            width: fw,
            height: fh,
            to_page: Affine {
                a: 0.5,
                d: 0.5,
                ..Affine::IDENTITY
            },
            paper_rgb: paper,
        };
        let page = Page {
            jpeg: &jpeg,
            dpi: 72.0,
            lines: &[],
        };
        let mut w = PdfWriter::new(Vec::new()).unwrap();
        w.add_placed_page(&page, &placement, Orientation::Up)
            .unwrap();
        let pdf = w.finish().unwrap();
        let drawn = render_pdf_page(&pdf, 0, 1.0).unwrap();
        let at = |x: u32, y: u32| {
            let k = ((y * drawn.width() + x) * 4) as usize;
            [
                drawn.pixels()[k],
                drawn.pixels()[k + 1],
                drawn.pixels()[k + 2],
            ]
        };
        for (x, y) in [(390, 590), (390, 10), (10, 590)] {
            let p = at(x, y);
            assert!(
                p.iter().zip(paper).all(|(a, b)| a.abs_diff(b) <= 3),
                "({x}, {y}): {p:?}"
            );
        }
        // The JPEG covers the top left quarter.
        assert!(at(100, 150).iter().all(|&v| v >= 250), "{:?}", at(100, 150));
    }
}
