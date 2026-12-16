//! How each page's picture is stored in the PDF (`--pdf-images`): the scan
//! as received, one re-encoded image, or a layered page.
//!
//! The readers never see any of this: Vision and the local engines read the
//! page as the job made it (the scan as received, the rendered page of a
//! sheet the page geometry placed, [`crate::pipeline::place`], or that page
//! with the other face's show-through removed), and the text layer is
//! written from their words as before. Only the picture under the text
//! changes. "The scan" below is that page.
//!
//! # Levels
//!
//! - [`Level::Original`]: the scanner's JPEG, embedded untouched (the PDF is
//!   byte for byte what it was before this module existed; on a placed page
//!   it is drawn through the placement, and a picture is kept only when it
//!   is smaller than that JPEG, [`Job::received`]). A page whose
//!   show-through was removed has no untouched JPEG without it: its scan as
//!   received is the cleaned page's picture, encoded no larger than the
//!   scanner's JPEG ([`crate::pipeline::place::CleanPage::picture`]), while
//!   the other levels are made from, and checked against, the cleaned page
//!   the readers read.
//! - [`Level::Recompressed`]: one image per page at scan resolution, encoded
//!   again at [`Params::recompressed_quality`] (JPEG, or JPEG 2000 where that
//!   is smaller at the JPEG's fidelity); grey when the page has no
//!   meaningful colour ([`has_colour`]), colour otherwise.
//! - [`Level::Layered`]: mixed raster content. Bottom to top:
//!   1. **background**: the page at [`Params::background_dpi`] as a JPEG or
//!      JPEG 2000, each cell the average of the pixels that are neither ink
//!      nor next to ink (the ink is painted over with the paper around it,
//!      so text does not show twice), cells with no such pixel filled from
//!      their neighbours;
//!   2. **pictures**: each image region ([`regions`]) cut from the scan at
//!      full resolution as its own JPEG or JPEG 2000 at
//!      [`Params::picture_quality`]; the
//!      background and the pictures all grey, or all colour when the page
//!      has meaningful colour ([`page_has_colour`]);
//!   3. **inks**: the ink pixels ([`ink`]) at full resolution, split by
//!      colour: a few flat ink colours are found in cells of
//!      [`Params::ink_cell_dpi`] (see `inks`; ruled lines take their own,
//!      `lines_keep_their_colour`), and each colour is painted through a
//!      mask, so black text, a red stamp and a blue signature each keep
//!      their colour, and where two inks meet each pixel has its own
//!      (`--pdf-edges`, [`Edge`]: `sharp`, the default, a 1-bit Group 4
//!      stencil; `soft`, a soft mask ([`edge`]: each pixel's share of the
//!      ink, measured on the scan, in 16 levels, Flate), so strokes keep the
//!      scan's soft edges and thin grey strokes their tone; `soft2`, the same
//!      in 4 levels);
//!   4. the invisible text, as on every page.
//!
//! # Fidelity guard
//!
//! Every page is drawn back from the files that go into the PDF and
//! compared with the scan ([`guard`]); with a reader of drawings
//! ([`Job::read`]), Vision also reads the drawing and must find the scan's
//! words ([`verify`]). A layered page that fails is stored recompressed
//! instead, and a recompressed page that fails the guard keeps the scan as
//! received: a wrong page picture in an archive is worse than a large one.
//! The reading check chooses between the layered and the recompressed page
//! and never sends a page down to the scan (Vision does not read even a
//! plain re-compression of the scan the same as the scan): when both fail
//! it, the layered page is stored if it passed the guard and the
//! recompressed page reads no word better ([`Inconclusive`]: Vision, not the
//! inks, is what disagrees), else the recompressed one ([`ReadsBetter`]).
//! When Vision reads none of the drawings (it is down), the check stops and
//! the pages keep what the guard accepted ([`Encoded::unread`]). A page also
//! keeps the scan when its recompressed picture cannot be made or read back,
//! when its picture would not be smaller than the scan, when the PDF writer
//! would not take it, when the page alone needs more working memory than
//! [`MEMORY_BUDGET`], when its encoder panicked, and when it is not yet done
//! when the run is asked to stop.

pub mod edge;
pub mod g4;
pub mod guard;
pub mod ink;
pub mod raster;
pub mod regions;
pub mod verify;

use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use crate::imageio::{DecodedImage, ImageError, RgbaImage, jpeg_of_pixels, jpx_of_pixels};
use crate::pdf::Line;

use guard::{Bounds, Cover, Drawing, Report};
use raster::{Bitmap, NO_LABEL, Small};
use regions::Rect;

/// How page pictures are stored (`--pdf-images`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Level {
    /// Layered pages: background, pictures, inks.
    #[default]
    Layered,
    /// One re-encoded image (JPEG or JPEG 2000) per page.
    Recompressed,
    /// The scanner's JPEG as received.
    Original,
}

impl Level {
    /// Every level, in order of how much is changed.
    pub const ALL: [Level; 3] = [Level::Layered, Level::Recompressed, Level::Original];

    /// The level's name on the command line and in the config file.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Layered => "layered",
            Self::Recompressed => "recompressed",
            Self::Original => "original",
        }
    }

    /// The level named `text`.
    ///
    /// # Errors
    /// A message naming the levels.
    pub fn parse(text: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|l| l.name() == text)
            .ok_or_else(|| format!("is layered, recompressed or original, got {text:?}"))
    }
}

impl fmt::Display for Level {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The numbers of the encoders and the guard.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    /// Background resolution.
    pub background_dpi: f64,
    /// Background JPEG quality (0 to 1, `ImageIO`'s scale).
    pub background_quality: f64,
    /// The resolution of the cells in which the ink colours are found.
    pub ink_cell_dpi: f64,
    /// Picture region JPEG quality.
    pub picture_quality: f64,
    /// The most ink colours ([`raster::palette`]).
    pub ink_colours: usize,
    /// Ink colours closer than this (RGB distance) are one colour.
    pub ink_merge: f32,
    /// Pixels around the ink that the background leaves out too (the soft
    /// edge of a stroke), at 300 dpi.
    pub halo: usize,
    /// Which pixels are ink.
    pub threshold: ink::Threshold,
    /// Which areas are pictures.
    pub regions: regions::Rule,
    /// The recompressed page's JPEG quality.
    pub recompressed_quality: f64,
    /// What a page must reach to pass the guard.
    pub bounds: Bounds,
    /// Half the side of the window of the guard's word-box comparison, in
    /// scan pixels.
    pub guard_window: usize,
    /// The scale, in scan pixels, at which the guard compares colour
    /// ([`guard::Settings::fringe`]): about the width of the colour fringes
    /// a scanner's lens and JPEG's halved colour leave at the edges of black
    /// strokes.
    pub guard_fringe: usize,
    /// The guard's other sizes in pixels ([`guard::Sizes`]).
    pub guard_sizes: guard::Sizes,
    /// The side, in scan pixels, of the cells in which [`page_has_colour`]
    /// looks for colour (about 75 dpi).
    pub colour_cell: usize,
    /// The side, in scan pixels, of the grid of the places to repair
    /// ([`REPAIR_CELL`] at 300 dpi).
    pub repair_cell: usize,
    /// Store the background, the pictures and the recompressed page as
    /// JPEG 2000 where that is smaller at the JPEG's fidelity (`encode_image`).
    pub jpx: bool,
    /// How the inks' masks draw the edges of strokes ([`edge`]).
    pub edge: Edge,
}

/// How the inks' masks draw the edges of strokes ([`edge`]; see DESIGN.md,
/// "Ink edges", for the measurements); `--pdf-edges`. A page scanned in
/// black and white keeps its one Group 4 stencil whatever the edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edge {
    /// A 1-bit stencil at scan resolution, Group 4 (`sharp`).
    Stencil,
    /// A soft mask of `bits` bits a pixel ([`edge::Coverage`]): `soft` is
    /// 4 bits, `soft2` 2.
    Soft {
        /// 2, 4 or 8.
        bits: u8,
    },
}

impl Default for Edge {
    /// The owner's choice: sharp edges read more easily and are smaller.
    fn default() -> Self {
        Self::Stencil
    }
}

impl Edge {
    /// The settings of `--pdf-edges`, the default first.
    pub const ALL: [Edge; 3] = [
        Edge::Stencil,
        Edge::Soft { bits: 4 },
        Edge::Soft { bits: 2 },
    ];

    /// The edge's name on the command line and in the config file (`soft8`
    /// is a measuring variant only).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Stencil => "sharp",
            Self::Soft { bits: 2 } => "soft2",
            Self::Soft { bits: 8 } => "soft8",
            Self::Soft { .. } => "soft",
        }
    }

    /// The edge named `text` (one of [`Edge::ALL`]).
    ///
    /// # Errors
    /// A message naming the settings.
    pub fn parse(text: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|e| e.name() == text)
            .ok_or_else(|| format!("is sharp, soft or soft2, got {text:?}"))
    }
}

impl fmt::Display for Edge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl Params {
    /// The measured defaults for a scan at `dpi` (see DESIGN.md, "Page
    /// pictures"): sizes in pixels scale with the resolution.
    #[must_use]
    pub fn for_dpi(dpi: f64) -> Self {
        let scale = dpi / 300.0;
        let px = |n: f64| -> usize {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let v = (n * scale).round().max(1.0) as usize;
            v
        };
        Self {
            background_dpi: 100.0,
            background_quality: 0.5,
            ink_cell_dpi: 50.0,
            picture_quality: 0.5,
            ink_colours: 8,
            ink_merge: 24.0,
            halo: px(1.0),
            threshold: ink::Threshold {
                radius: px(15.0),
                k: 0.2,
                min_contrast: 16.0,
                dark_fraction: 0.5,
                outside_contrast: Some(48.0),
                line_run: Some(px(60.0)),
            },
            regions: regions::Rule {
                cell: px(16.0),
                off_paper: 24,
                min_off_paper: 0.6,
                min_mid: 0.4,
                min_spread: 10.0,
                min_side_cells: 4,
                max_text: 0.3,
            },
            recompressed_quality: 0.5,
            bounds: guard::BOUNDS,
            guard_window: px(15.0),
            guard_fringe: px(3.0),
            guard_sizes: guard::Sizes::at(dpi),
            colour_cell: px(4.0),
            #[allow(clippy::cast_precision_loss)]
            repair_cell: px(REPAIR_CELL as f64),
            jpx: true,
            edge: Edge::default(),
        }
    }
}

/// How a continuous-tone image is coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    /// JPEG (`DCTDecode`).
    Jpeg,
    /// JPEG 2000, a JP2 file (`JPXDecode`).
    Jpx,
}

/// A continuous-tone image file and what the PDF needs to know of it.
#[derive(Clone, PartialEq, Eq)]
pub struct Image {
    /// The file.
    pub bytes: Vec<u8>,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// One grey component, not three colour ones.
    pub grey: bool,
    /// How it is coded.
    pub codec: Codec,
}

/// Sizes only: the bytes are page content.
impl fmt::Debug for Image {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Image({:?} {}x{}, {}, {} bytes)",
            self.codec,
            self.width,
            self.height,
            if self.grey { "grey" } else { "colour" },
            self.bytes.len()
        )
    }
}

/// A picture region: its place on the page (pixels from the top left) and
/// its image at scan resolution.
#[derive(Clone, PartialEq, Eq)]
pub struct Picture {
    /// Left edge.
    pub x: u32,
    /// Top edge.
    pub y: u32,
    /// The picture, `width` x `height` page pixels.
    pub image: Image,
}

/// Place and size only.
impl fmt::Debug for Picture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Picture(at {},{}: {:?})", self.x, self.y, self.image)
    }
}

/// One ink: a mask over the page and the flat colour painted through it.
#[derive(Clone, PartialEq, Eq)]
pub struct Ink {
    /// Red, green, blue.
    pub colour: [u8; 3],
    /// Where the colour is painted, and how much of it.
    pub mask: Mask,
}

/// Size only: the colour and the mask are page content.
impl fmt::Debug for Ink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.mask {
            Mask::Stencil { g4 } => write!(f, "Ink(stencil, {} bytes)", g4.len()),
            Mask::Soft { flate, bits, .. } => {
                write!(f, "Ink(soft {bits} bits, {} bytes)", flate.len())
            }
        }
    }
}

/// An ink's mask.
#[derive(Clone, PartialEq, Eq)]
pub enum Mask {
    /// A 1-bit stencil the size of the page, CCITT Group 4 (black is ink):
    /// the colour is painted where it is set.
    Stencil {
        /// The coded stencil.
        g4: Vec<u8>,
    },
    /// A soft mask over the rectangle of the page that the ink reaches, one
    /// sample a page pixel of `bits` bits (0 none of the ink, all ones all
    /// of it), packed as a PDF image's samples and coded with Flate
    /// ([`edge::Coverage`]).
    Soft {
        /// The coded samples.
        flate: Vec<u8>,
        /// Bits a sample: 2, 4 or 8.
        bits: u8,
        /// Left edge of the rectangle, page pixels.
        x: u32,
        /// Top edge.
        y: u32,
        /// Width.
        width: u32,
        /// Height.
        height: u32,
    },
}

impl Mask {
    /// Bytes of coded data.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Stencil { g4, .. } => g4.len(),
            Self::Soft { flate, .. } => flate.len(),
        }
    }

    /// Whether there are no coded data.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A layered page picture.
#[derive(Clone, PartialEq, Eq)]
pub struct Layers {
    /// Page width in pixels.
    pub width: u32,
    /// Page height in pixels.
    pub height: u32,
    /// The background: each of its pixels covers `background_scale` x
    /// `background_scale` page pixels from the top left (its last row and
    /// column may reach past the page, which clips them).
    pub background: Image,
    /// Page pixels a background pixel covers on each axis.
    pub background_scale: u32,
    /// Picture regions, drawn over the background.
    pub pictures: Vec<Picture>,
    /// The inks, drawn last (none on a page with no ink); no two set the
    /// same pixel.
    pub inks: Vec<Ink>,
    /// A page scanned in black and white: a flat background and one ink,
    /// a 1-bit stencil coded as CCITT Group 4 ([`g4`]: dither and dots kept
    /// pixel for pixel; for the run's counts; drawn like any other layers).
    pub bitonal: bool,
}

/// Sizes and counts only.
impl fmt::Debug for Layers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Layers({}x{}{}, background {:?} x{}, {} pictures, {} inks, {} bytes)",
            self.width,
            self.height,
            if self.bitonal { " bitonal" } else { "" },
            self.background,
            self.background_scale,
            self.pictures.len(),
            self.inks.len(),
            self.bytes()
        )
    }
}

impl Layers {
    /// Bytes of image data the layers put in the PDF.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.background.bytes.len()
            + self
                .pictures
                .iter()
                .map(|p| p.image.bytes.len())
                .sum::<usize>()
            + self.inks.iter().map(|i| i.mask.len()).sum::<usize>()
    }

    /// The background's size in page pixels: its pixels times
    /// [`Layers::background_scale`].
    #[must_use]
    pub fn background_cover(&self) -> (u64, u64) {
        let s = u64::from(self.background_scale);
        (
            u64::from(self.background.width) * s,
            u64::from(self.background.height) * s,
        )
    }
}

/// How one page's picture is stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stored {
    /// The scan as received.
    Original,
    /// One image (JPEG or JPEG 2000) of the page as shown (no orientation
    /// tag).
    Recompressed(Image),
    /// The layers.
    Layered(Layers),
}

impl Stored {
    /// The level this is.
    #[must_use]
    pub fn level(&self) -> Level {
        match self {
            Self::Original => Level::Original,
            Self::Recompressed(_) => Level::Recompressed,
            Self::Layered(_) => Level::Layered,
        }
    }

    /// Bytes of image data the picture puts in the PDF (`scan` the page as
    /// received).
    #[must_use]
    pub fn bytes(&self, scan: &[u8]) -> usize {
        match self {
            Self::Original => scan.len(),
            Self::Recompressed(j) => j.bytes.len(),
            Self::Layered(l) => l.bytes(),
        }
    }
}

/// Why a page is not stored at the level asked for. Counts and kinds only,
/// never page content.
#[derive(Debug, Clone, PartialEq)]
pub enum Fallback {
    /// The page's drawing did not pass the guard at this level: its
    /// measures and the names of those outside the bounds.
    Guard(Level, Report, Vec<&'static str>),
    /// Vision did not read the scan's words on the drawing at this level.
    Vision(Level, verify::Agreement),
    /// Vision could not read the drawing at this level.
    Unread(Level),
    /// The level could not be made (an image could not be decoded or
    /// encoded, a stencil did not decode to itself, or the PDF writer would
    /// not take it).
    Failed(Level, String),
    /// The level's picture was not smaller than the scan as received.
    Larger(Level),
    /// The page alone (this many pixels) needs more working memory than
    /// [`MEMORY_BUDGET`]: it is not encoded.
    TooLarge(Level, u64),
    /// The encoder panicked (a bug); the page keeps the scan.
    Panicked(Level),
    /// The run was asked to stop before the page was done.
    Stopped,
}

impl Fallback {
    /// The kind of fallback, for the run's counts.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Guard(..) => "guard",
            Self::Vision(..) | Self::Unread(_) => "vision",
            Self::Failed(..) | Self::Panicked(_) => "failed",
            Self::Larger(_) => "larger",
            Self::TooLarge(..) => "memory",
            Self::Stopped => "stopped",
        }
    }
}

impl fmt::Display for Fallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Guard(level, r, failing) => write!(
                f,
                "{level} failed the fidelity check on {} ({r})",
                failing.join(", ")
            ),
            Self::Vision(level, a) => write!(f, "{level} failed the reading check ({a})"),
            Self::Unread(level) => write!(f, "{level} could not be read back by Vision"),
            Self::Failed(level, why) => write!(f, "{level} could not be made: {why}"),
            Self::Larger(level) => write!(f, "{level} was not smaller than the scan"),
            Self::TooLarge(level, pixels) => write!(
                f,
                "{level} was not made: the page's {:.1} megapixels need more than the {} MiB \
                 the encoder may use",
                pixels_mega(*pixels),
                MEMORY_BUDGET >> 20
            ),
            Self::Panicked(level) => write!(f, "{level} encoder failed (a bug)"),
            Self::Stopped => f.write_str("the run is stopping"),
        }
    }
}

/// One page's result.
#[derive(Debug, Clone, PartialEq)]
pub struct Encoded {
    /// What goes into the PDF.
    pub stored: Stored,
    /// Each level tried before the one stored, and why it was not used.
    pub fallbacks: Vec<Fallback>,
    /// The guard's measures of the stored picture (none for the original).
    pub report: Option<Report>,
    /// Vision's reading of the stored picture, when it was read.
    pub agreement: Option<verify::Agreement>,
    /// The layered picture is stored although Vision read it differently,
    /// because it read the recompressed picture no better (see
    /// [`Inconclusive`]): the reading check's disagreement is Vision's.
    pub inconclusive: Option<Inconclusive>,
    /// The recompressed picture is stored although Vision read it
    /// differently, because it read it better than the layered one (see
    /// [`ReadsBetter`]).
    pub reads_better: Option<ReadsBetter>,
    /// The picture was not read back: Vision read none of the drawings of
    /// the reading check's batch the page was in (Vision is down), so the
    /// check stopped and the page keeps the picture the guard accepted.
    pub unread: bool,
    /// Bytes of the page's picture in the PDF.
    pub bytes: usize,
    /// Seconds spent on the page.
    pub seconds: f64,
}

/// A layered picture that failed the reading check and is stored all the
/// same: the recompressed picture (one image of the scan, no inks) failed
/// it too, and reads no word better ([`verify::Verdict::none_better_in`]:
/// every word the layered picture does not read the same, it does not
/// either, and every digit word the layered picture reads differently, it
/// reads differently too). Counts only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inconclusive {
    /// Vision's reading of the layered picture.
    pub layered: verify::Agreement,
    /// Vision's reading of the recompressed picture.
    pub recompressed: verify::Agreement,
}

impl fmt::Display for Inconclusive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "reading check inconclusive: the plain re-compression reads no better (layered: {} \
             digit words read differently, {} words missed; recompressed: {}, {})",
            self.layered.digits_changed,
            self.layered.missed,
            self.recompressed.digits_changed,
            self.recompressed.missed
        )
    }
}

impl Inconclusive {
    /// The two readings, when the recompressed reading `recompressed`
    /// reads no word better than the layered reading `layered`
    /// ([`verify::Verdict::none_better_in`]): the words each misses are
    /// compared, not their counts.
    #[must_use]
    pub fn of(layered: &verify::Verdict, recompressed: &verify::Verdict) -> Option<Self> {
        layered.none_better_in(recompressed).then_some(Self {
            layered: layered.agreement,
            recompressed: recompressed.agreement,
        })
    }
}

/// A recompressed picture that failed the reading check and is stored all
/// the same: the layered picture failed it too and read worse (more digit
/// words read differently or more words missed), or no layered picture was
/// read (it failed the guard, could not be read, or was not asked for).
/// Counts only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadsBetter {
    /// Vision's reading of the best-read layered picture, if one was read.
    pub layered: Option<verify::Agreement>,
    /// Vision's reading of the recompressed picture.
    pub recompressed: verify::Agreement,
}

impl fmt::Display for ReadsBetter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.layered {
            Some(l) => write!(
                f,
                "reading check: both forms differ from the scan's reading; the plain \
                 re-compression reads better (layered: {} digit words read differently, {} \
                 words missed; recompressed: {}, {})",
                l.digits_changed,
                l.missed,
                self.recompressed.digits_changed,
                self.recompressed.missed
            ),
            None => write!(
                f,
                "reading check: the plain re-compression differs from the scan's reading and \
                 no layered form was read (recompressed: {} digit words read differently, {} \
                 words missed)",
                self.recompressed.digits_changed, self.recompressed.missed
            ),
        }
    }
}

impl Encoded {
    /// The scan as received (`bytes` long), after `fallbacks`.
    fn original(fallbacks: Vec<Fallback>, bytes: usize, seconds: f64) -> Self {
        Self {
            stored: Stored::Original,
            fallbacks,
            report: None,
            agreement: None,
            inconclusive: None,
            reads_better: None,
            unread: false,
            bytes,
            seconds,
        }
    }

    /// `stored` as made for a scan of `scan_bytes` bytes, with its guard
    /// `report`, after `fallbacks`.
    fn made(
        stored: Stored,
        report: Report,
        fallbacks: Vec<Fallback>,
        scan_bytes: usize,
        seconds: f64,
    ) -> Self {
        Self {
            bytes: match &stored {
                Stored::Original => scan_bytes,
                other => other.bytes(&[]),
            },
            stored,
            fallbacks,
            report: Some(report),
            agreement: None,
            inconclusive: None,
            reads_better: None,
            unread: false,
            seconds,
        }
    }
}

/// Pixels in millions, for messages.
#[allow(clippy::cast_precision_loss)]
fn pixels_mega(pixels: u64) -> f64 {
    pixels as f64 / 1e6
}

/// One word box of the text layer, in page pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextBox {
    /// Left edge.
    pub x: f64,
    /// Top edge.
    pub y: f64,
    /// Width.
    pub width: f64,
    /// Height.
    pub height: f64,
}

/// The word boxes of a page's text layer.
#[must_use]
pub fn text_boxes(lines: &[Line]) -> Vec<TextBox> {
    lines
        .iter()
        .flat_map(|l| &l.words)
        .filter(|w| {
            w.x.is_finite()
                && w.y.is_finite()
                && w.width.is_finite()
                && w.height.is_finite()
                && w.width > 0.0
                && w.height > 0.0
        })
        .map(|w| TextBox {
            x: w.x,
            y: w.y,
            width: w.width,
            height: w.height,
        })
        .collect()
}

/// A page decoded as shown: four bytes a pixel.
pub struct PagePixels {
    /// Width.
    pub width: usize,
    /// Height.
    pub height: usize,
    /// Red, green, blue, unused; row by row.
    pub rgbx: Vec<u8>,
}

impl PagePixels {
    /// Decode a page image (any format `ImageIO` reads) as it is shown.
    ///
    /// # Errors
    /// The decoder's error.
    pub fn decode(bytes: &[u8]) -> Result<Self, ImageError> {
        objc2::rc::autoreleasepool(|_| {
            let image = DecodedImage::decode(bytes)?;
            let rgba = image.rgba()?;
            drop(image);
            Ok(Self {
                width: rgba.width() as usize,
                height: rgba.height() as usize,
                rgbx: rgba.into_pixels(),
            })
        })
    }
}

/// Whether the colours of `rgb` (three bytes a cell; with `weight`, only
/// the cells of non-zero weight) hold meaningful colour: at least
/// `min_cells` cells whose blue or red difference from their luminance is
/// above [`COLOUR_DELTA`]. Grey and lightly tinted paper, black ink and
/// sensor noise (averaged over a cell) stay under it; a highlighter stroke,
/// a stamp, a blue signature or a logo does not.
#[must_use]
pub fn has_colour(rgb: &[u8], weight: Option<&[u32]>, min_cells: usize) -> bool {
    let mut count = 0;
    for (i, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
        if weight.is_some_and(|w| w[i] == 0) {
            continue;
        }
        let (r, g, b) = (f32::from(p[0]), f32::from(p[1]), f32::from(p[2]));
        let l = 0.299 * r + 0.587 * g + 0.114 * b;
        if (b - l).abs() > COLOUR_DELTA || (r - l).abs() > COLOUR_DELTA {
            count += 1;
            if count >= min_cells {
                return true;
            }
        }
    }
    false
}

/// See [`has_colour`].
pub const COLOUR_DELTA: f32 = 16.0;

/// The fewest coloured cells (at about 75 dpi) that make a page colour:
/// about 1.5 mm square of colour.
pub const MIN_COLOUR_CELLS: usize = 16;

/// The histogram of luminances `lum`.
fn histogram(lum: &[u8]) -> [u64; 256] {
    let mut hist = [0_u64; 256];
    for &v in lum {
        hist[usize::from(v)] += 1;
    }
    hist
}

/// What the encoders need of a page, found once for all its levels and
/// rounds ([`encode_decoded`]): its luminance and the histogram of it,
/// whether it holds meaningful colour ([`page_has_colour`]), and the scan's
/// side of the guard's checks ([`guard::ScanSide`]).
struct Survey<'a> {
    lum: Vec<u8>,
    hist: [u64; 256],
    colour: bool,
    guard: guard::ScanSide<'a>,
}

impl<'a> Survey<'a> {
    /// The survey of `page`, with the word boxes `boxes` for the guard.
    fn of(page: &'a PagePixels, boxes: &[TextBox], params: &Params) -> Self {
        let lum = raster::luminance(&page.rgbx);
        Self {
            hist: histogram(&lum),
            lum,
            colour: page_has_colour(page, params.colour_cell),
            guard: guard::ScanSide::of(
                &page.rgbx,
                page.width,
                page.height,
                boxes,
                &guard::Settings::of(params),
            ),
        }
    }
}

/// The paper's luminance: the most common luminance at or above the median
/// (the median alone is pulled down by a page dense with ink), from the
/// histogram `hist` of the page's luminances.
fn paper_level(hist: &[u64; 256]) -> u8 {
    let half = hist.iter().sum::<u64>() / 2;
    let mut seen = 0;
    let mut median = 255;
    for (v, &n) in hist.iter().enumerate() {
        seen += n;
        if seen > half {
            median = v;
            break;
        }
    }
    let mut best = median;
    for v in median..256 {
        if hist[v] > hist[best] {
            best = v;
        }
    }
    u8::try_from(best).unwrap_or(u8::MAX)
}

/// An image file of `pixels` (`width` x `height`, `channels` bytes a pixel:
/// 1 grey, 4 colour with an unused fourth): a JPEG at `quality`, then, with
/// `jpx`, a JPEG 2000 file at least as faithful (the PSNR of its luminance
/// against `pixels` at least the JPEG's) and smaller, when `ImageIO` makes
/// one; else the JPEG. `ImageIO`'s JPEG 2000 quality sets the size rather
/// than the fidelity (about `JPX_BYTES_PER_PIXEL` times the quality bytes a
/// pixel whatever the content), so the search starts at
/// [`JPX_START`] of the JPEG's size and grows by [`JPX_STEP`] at most
/// [`JPX_TRIES`] times. The fidelity of the two is measured only once a
/// JPEG 2000 file is smaller (the JPEG's once, then), each file decoded
/// and compared as it streams.
fn encode_image(
    pixels: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    quality: f64,
    jpx: bool,
) -> Result<Image, ImageError> {
    let grey = channels == 1;
    let jpeg = jpeg_of_pixels(pixels, width, height, channels, quality)?;
    let made = |bytes: Vec<u8>, codec: Codec| Image {
        bytes,
        width,
        height,
        grey,
        codec,
    };
    if !jpx {
        return Ok(made(jpeg, Codec::Jpeg));
    }
    let luma = |p: &[u8]| -> f32 {
        if p.len() == 1 {
            f32::from(p[0])
        } else {
            0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2])
        }
    };
    let count = pixels.len() / channels.max(1);
    // The mean squared difference of the luminance of the file decoded
    // and of `pixels`.
    let error = |file: &[u8]| -> Option<f64> {
        let back = PagePixels::decode(file).ok()?;
        if back.rgbx.len() != count * 4 {
            return None;
        }
        let sum: f64 = back
            .rgbx
            .as_chunks::<4>()
            .0
            .iter()
            .zip(pixels.chunks_exact(channels))
            .map(|(a, b)| {
                let d = luma(&a[..3]) - luma(b);
                f64::from(d * d)
            })
            .sum();
        #[allow(clippy::cast_precision_loss)]
        let mse = sum / count.max(1) as f64;
        Some(mse)
    };
    let mut jpeg_error: Option<Option<f64>> = None;
    #[allow(clippy::cast_precision_loss)]
    let px = f64::from(width) * f64::from(height);
    #[allow(clippy::cast_precision_loss)]
    let mut q = (JPX_START * jpeg.len() as f64 / (JPX_BYTES_PER_PIXEL * px)).clamp(0.005, 0.95);
    for _ in 0..JPX_TRIES {
        let Ok(file) = jpx_of_pixels(pixels, width, height, channels, q) else {
            break;
        };
        // A file the PDF writer would not take (one with an ICC profile
        // instead of the enumerated space) is not tried further.
        let candidate = made(file, Codec::Jpx);
        if candidate.bytes.len() >= jpeg.len() || crate::pdf::check_image(&candidate).is_err() {
            break;
        }
        // A JPEG that does not read back is stored as it is.
        let Some(bound) = *jpeg_error.get_or_insert_with(|| error(&jpeg)) else {
            break;
        };
        if error(&candidate.bytes).is_some_and(|e| e <= bound) {
            return Ok(candidate);
        }
        q = (q * JPX_STEP).min(0.95);
    }
    Ok(made(jpeg, Codec::Jpeg))
}

/// `ImageIO`'s JPEG 2000 file, bytes a pixel per unit of quality (measured
/// on backgrounds, a photo and whole pages, grey and colour: 0.36 to 0.39).
const JPX_BYTES_PER_PIXEL: f64 = 0.37;
/// The first JPEG 2000 file tried is this share of the JPEG's size.
const JPX_START: f64 = 0.8;
/// Each further try is this much larger.
const JPX_STEP: f64 = 1.2;
/// At most this many JPEG 2000 files are tried.
const JPX_TRIES: usize = 3;

/// Whether a page holds meaningful colour ([`has_colour`] of its cells of
/// `cell` x `cell` pixels, [`Params::colour_cell`]: 4 at 300 dpi): the one
/// decision, for the whole page, of whether its continuous-tone images are
/// colour or grey. Made per image instead, a grey picture region next to a
/// colour background of the same tinted paper is drawn neutral grey in a
/// tinted page: a visible rectangle, though each tile's colour is within
/// the guard's bound.
#[must_use]
pub fn page_has_colour(page: &PagePixels, cell: usize) -> bool {
    let (w, h) = (page.width, page.height);
    let cells = raster::block_average(&page.rgbx, w, h, cell.max(1), None);
    has_colour(&cells.rgb, None, MIN_COLOUR_CELLS)
}

/// An image of a [`Small`], colour or grey as the page is.
fn small_image(small: &Small, quality: f64, colour: bool, jpx: bool) -> Result<Image, ImageError> {
    let grey = !colour;
    let (w, h) = (
        u32::try_from(small.width).map_err(|_| ImageError::Encode)?,
        u32::try_from(small.height).map_err(|_| ImageError::Encode)?,
    );
    if grey {
        let lum: Vec<u8> = small
            .rgb
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| grey_of(*p))
            .collect();
        encode_image(&lum, w, h, 1, quality, jpx)
    } else {
        let rgbx: Vec<u8> = small
            .rgb
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect();
        encode_image(&rgbx, w, h, 4, quality, jpx)
    }
}

fn grey_of(p: [u8; 3]) -> u8 {
    let sum = u32::from(p[0]) * 299 + u32::from(p[1]) * 587 + u32::from(p[2]) * 114;
    u8::try_from(sum / 1000).unwrap_or(u8::MAX)
}

/// An image of a block of page pixels (four bytes each), colour or grey as
/// the page is; grey from `lum`, their luminance, when it is given.
fn pixels_image(
    rgbx: &[u8],
    lum: Option<&[u8]>,
    (width, height): (usize, usize),
    quality: f64,
    colour: bool,
    jpx: bool,
) -> Result<Image, ImageError> {
    let (w, h) = (
        u32::try_from(width).map_err(|_| ImageError::Encode)?,
        u32::try_from(height).map_err(|_| ImageError::Encode)?,
    );
    if colour {
        encode_image(rgbx, w, h, 4, quality, jpx)
    } else if let Some(lum) = lum {
        encode_image(lum, w, h, 1, quality, jpx)
    } else {
        encode_image(&raster::luminance(rgbx), w, h, 1, quality, jpx)
    }
}

/// Decode an image file this module wrote, as four bytes a pixel.
fn decode_rgbx(file: &[u8]) -> Result<Vec<u8>, ImageError> {
    PagePixels::decode(file).map(|p| p.rgbx)
}

/// Decode an image this module wrote into a [`Small`].
fn decode_small(image: &Image) -> Result<Small, ImageError> {
    let rgbx = decode_rgbx(&image.bytes)?;
    let (w, h) = (image.width as usize, image.height as usize);
    if rgbx.len() != w * h * 4 {
        return Err(ImageError::Undecodable);
    }
    Ok(Small {
        width: w,
        height: h,
        rgb: rgbx
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect(),
        weight: vec![1; w * h],
    })
}

/// The text boxes of a `width` x `height` page as a mask (one byte a
/// pixel), each box grown a little: Vision's boxes can clip ascenders,
/// descenders and the ends of a word.
fn text_zone(boxes: &[TextBox], width: usize, height: usize) -> Vec<u8> {
    let mut zone = vec![0_u8; width * height];
    for b in boxes {
        let r = guard::grown(b, width, height);
        for y in r.y0..r.y1 {
            zone[y * width + r.x0..y * width + r.x1].fill(1);
        }
    }
    zone
}

/// The inks of a page: a few flat colours, each with the ink pixels
/// (`inked`, one byte a pixel) it paints.
///
/// The colours are found in cells of `factor` x `factor` pixels: each ink
/// pixel weighs the square of its darkness below the paper, so a cell's
/// colour is its strokes' rather than their pale rim's; a few ink colours
/// are found among the cells well covered by ink ([`raster::palette`]) and
/// every cell is given one of them ([`raster::label_cells`]). A pixel takes
/// its cell's colour, except in a cell where inks of different hues meet
/// (black text crossing a red stamp): there each pixel takes whichever of
/// the inks around it is nearest to its own colour (the colour of the ink
/// pixels around it, weighed the same way), so the crossing is drawn pixel
/// by pixel and not in blocks of one or the other.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)] // pixel and cell coordinates
fn inks(page: &PagePixels, inked: &[u8], paper: u8, factor: usize, params: &Params) -> Inks {
    let (w, h) = (page.width, page.height);
    let weigh = |p: &[u8]| -> u32 {
        let lum = (u32::from(p[0]) * 299 + u32::from(p[1]) * 587 + u32::from(p[2]) * 114) / 1000;
        let dark = u32::from(paper).saturating_sub(lum).max(1);
        dark * dark
    };
    let cells = raster::block_average_weighted(&page.rgbx, w, h, factor, |i, p| {
        if inked[i] == 0 { 0 } else { weigh(p) }
    });
    let solid = u32::try_from(factor * factor / 4).unwrap_or(1).max(1);
    let mut palette = raster::palette(&cells, params.ink_colours, params.ink_merge, solid);
    if palette.is_empty() {
        // Only thin strokes: no cell is well covered.
        palette = raster::palette(&cells, params.ink_colours, params.ink_merge, 1);
    }
    if palette.is_empty() {
        return Inks {
            colours: Vec::new(),
            labels: vec![NO_LABEL; w * h],
        };
    }
    let labels = raster::label_cells(&cells, &palette, solid);
    let (cw, ch) = (cells.width, cells.height);
    let near = |c: usize| {
        let (cx, cy) = (c % cw, c / cw);
        (cy.saturating_sub(1)..(cy + 2).min(ch)).flat_map(move |ny| {
            (cx.saturating_sub(1)..(cx + 2).min(cw)).map(move |nx| ny * cw + nx)
        })
    };
    let mixed: Vec<bool> = (0..cw * ch)
        .map(|c| {
            let l = labels[c];
            l != NO_LABEL
                && near(c).any(|n| {
                    let m = labels[n];
                    m != NO_LABEL
                        && m != l
                        && !raster::same_hue(&palette[usize::from(l)], &palette[usize::from(m)])
                })
        })
        .collect();
    let mut out = vec![NO_LABEL; w * h];
    for y in 0..h {
        let cy = y / factor;
        for x in 0..w {
            if inked[y * w + x] == 0 {
                continue;
            }
            let c = cy * cw + x / factor;
            let label = if mixed[c] {
                // The ink pixels around this one, weighed by darkness.
                let mut sum = [0.0_f64; 3];
                let mut total = 0.0_f64;
                for ny in y.saturating_sub(1)..(y + 2).min(h) {
                    for nx in x.saturating_sub(1)..(x + 2).min(w) {
                        let j = ny * w + nx;
                        if inked[j] == 0 {
                            continue;
                        }
                        let p = &page.rgbx[4 * j..4 * j + 3];
                        let wt = f64::from(weigh(p));
                        for (s, &v) in sum.iter_mut().zip(p) {
                            *s += f64::from(v) * wt;
                        }
                        total += wt;
                    }
                }
                #[allow(clippy::cast_possible_truncation)]
                let own = sum.map(|s| (s / total.max(1.0)) as f32);
                let mut best = labels[c];
                for n in near(c) {
                    let m = labels[n];
                    if m != NO_LABEL
                        && raster::distance(&palette[usize::from(m)], &own)
                            < raster::distance(&palette[usize::from(best)], &own)
                    {
                        best = m;
                    }
                }
                best
            } else {
                labels[c]
            };
            // An ink pixel's cell has weight, so it has a label.
            out[y * w + x] = label;
        }
    }
    lines_keep_their_colour(
        page,
        inked,
        &weigh,
        &mut palette,
        &mut out,
        params,
        LINE_CELLS * factor,
    );
    // A line may have taken every pixel of an ink, or added one.
    let mut used = vec![0_u64; palette.len()];
    for &l in out.iter().filter(|&&l| l != NO_LABEL) {
        used[usize::from(l)] += 1;
    }
    // Only the colours some pixel takes, numbered again.
    let mut renumber = vec![NO_LABEL; palette.len()];
    let mut colours = Vec::new();
    for (k, p) in palette.iter().enumerate() {
        if used[k] > 0 {
            renumber[k] = u8::try_from(colours.len()).unwrap_or(NO_LABEL);
            colours.push([
                raster::to_u8(p[0]),
                raster::to_u8(p[1]),
                raster::to_u8(p[2]),
            ]);
        }
    }
    for l in &mut out {
        if *l != NO_LABEL {
            *l = renumber[usize::from(*l)];
        }
    }
    Inks {
        colours,
        labels: out,
    }
}

/// A ruled line is a run of ink pixels at least this many ink cells long
/// (60 pixels, 5 mm, at 300 dpi), across or down the page.
const LINE_CELLS: usize = 10;

/// The pixels of a line whose darkness is within this share of its typical
/// dark pixel's (and at most its inverse) give its colour.
const LINE_CORE: f64 = 0.7;

/// A line takes an ink of the palette only within this share of
/// [`Params::ink_merge`]: the palette's colours are averages of cells, and
/// the cells of a thin line next to text are part letters, so the nearest
/// of them is often a mixture, which a soft mask draws in the line's tone
/// but duller.
const LINE_MERGE: f32 = 0.5;

/// Lines may add this many inks to the palette beyond
/// [`Params::ink_colours`] (a ruled form in several colours next to text in
/// several more; a soft ink costs only the rectangle it covers).
const LINE_INKS: usize = 4;

/// Ruled lines and other long straight strokes take their own colour.
///
/// The cells of [`inks`] give a thin line the colour of the text next to
/// it: a 2 to 5 pixel rule under a table's header shares its cells with the
/// header's letters, and is outvoted by them (a grey rule by black text) or
/// never forms a well covered cell of its own colour (a gold rule), so it
/// is drawn in the text's ink, in pieces where the text is. Here every run
/// of ink pixels at least `min_run` long across or down the page is a line
/// pixel; each 8-connected group of line pixels has its own colour (the
/// mean of its core, [`LINE_CORE`]), the nearest ink of the
/// palette, or a new ink when none is within [`LINE_MERGE`] of
/// [`Params::ink_merge`] (up to
/// [`LINE_INKS`] beyond [`Params::ink_colours`]). A line pixel takes the
/// line's ink unless its own colour
/// is nearer to the ink it has: where a black letter crosses a red rule, the
/// letter's pixels stay black.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names
)] // one pass each over runs, groups and pixels
fn lines_keep_their_colour(
    page: &PagePixels,
    inked: &[u8],
    weigh: &dyn Fn(&[u8]) -> u32,
    palette: &mut Vec<[f32; 3]>,
    labels: &mut [u8],
    params: &Params,
    min_run: usize,
) {
    let (w, h) = (page.width, page.height);
    let mut line = vec![0_u8; w * h];
    let mut any = false;
    // Runs across.
    for y in 0..h {
        let row = &inked[y * w..(y + 1) * w];
        let mut x = 0;
        while x < w {
            if row[x] == 0 {
                x += 1;
                continue;
            }
            let start = x;
            while x < w && row[x] != 0 {
                x += 1;
            }
            if x - start >= min_run {
                line[y * w + start..y * w + x].fill(1);
                any = true;
            }
        }
    }
    // Runs down.
    let mut run = vec![0_usize; w];
    for y in 0..=h {
        for x in 0..w {
            if y < h && inked[y * w + x] != 0 {
                run[x] += 1;
                continue;
            }
            if run[x] >= min_run {
                for yy in y - run[x]..y {
                    line[yy * w + x] = 1;
                }
                any = true;
            }
            run[x] = 0;
        }
    }
    if !any {
        return;
    }
    // A pixel's own colour: its neighbours' would give a rule's pixels next
    // to a black letter the letter's.
    let own = |i: usize| -> [f32; 3] {
        let p = &page.rgbx[4 * i..4 * i + 3];
        [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])]
    };
    let (runs, groups, count) = ink::groups(&line, w, h);
    // A line's colour is its core's: the mean of its pixels whose darkness
    // is within LINE_CORE of its typical dark pixel's (the darkest quarter
    // of its pixels begins there), so neither its pale rim nor the letters
    // that cross or touch it count.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let darkness = |p: &[u8]| (f64::from(weigh(p)).sqrt() as usize).min(255);
    let mut hist = vec![[0_u32; 256]; count];
    for (r, &g) in runs.iter().zip(&groups) {
        for x in r.x0 as usize..r.x1 as usize {
            let i = r.y as usize * w + x;
            hist[g as usize][darkness(&page.rgbx[4 * i..4 * i + 3])] += 1;
        }
    }
    let typical: Vec<f64> = hist
        .iter()
        .map(|h| {
            let total: u32 = h.iter().sum();
            let mut seen = 0;
            for d in (0..256).rev() {
                seen += h[d];
                if 4 * seen >= total {
                    #[allow(clippy::cast_precision_loss)]
                    return d as f64;
                }
            }
            0.0
        })
        .collect();
    let mut sums = vec![[0.0_f64; 4]; count];
    for (r, &g) in runs.iter().zip(&groups) {
        let s = &mut sums[g as usize];
        let t = typical[g as usize];
        for x in r.x0 as usize..r.x1 as usize {
            let i = r.y as usize * w + x;
            let p = &page.rgbx[4 * i..4 * i + 3];
            #[allow(clippy::cast_precision_loss)]
            let d = darkness(p) as f64;
            if d < t * LINE_CORE || d > t / LINE_CORE {
                continue;
            }
            for (acc, &v) in s.iter_mut().zip(p) {
                *acc += f64::from(v);
            }
            s[3] += 1.0;
        }
    }
    let mut ink_of = vec![NO_LABEL; count];
    for (g, s) in sums.iter().enumerate() {
        if s[3] <= 0.0 {
            continue;
        }
        #[allow(clippy::cast_possible_truncation)]
        let colour = [s[0], s[1], s[2]].map(|v| (v / s[3]) as f32);
        let k = raster::nearest(palette, &colour);
        let near = palette
            .get(k)
            .is_some_and(|p| raster::distance(p, &colour) <= params.ink_merge * LINE_MERGE);
        let room = (params.ink_colours + LINE_INKS).min(usize::from(NO_LABEL));
        ink_of[g] = if near || palette.len() >= room {
            u8::try_from(k).unwrap_or(NO_LABEL)
        } else {
            palette.push(colour);
            u8::try_from(palette.len() - 1).unwrap_or(NO_LABEL)
        };
    }
    for (r, &g) in runs.iter().zip(&groups) {
        let k = ink_of[g as usize];
        if k == NO_LABEL {
            continue;
        }
        for x in r.x0 as usize..r.x1 as usize {
            let i = r.y as usize * w + x;
            let had = labels[i];
            if had == k {
                continue;
            }
            if had != NO_LABEL {
                let c = own(i);
                let to_line = raster::distance(&palette[usize::from(k)], &c);
                let to_had = raster::distance(&palette[usize::from(had)], &c);
                if to_had < to_line {
                    continue;
                }
            }
            labels[i] = k;
        }
    }
}

/// The inks of a page: their colours, and for each pixel the ink it takes
/// ([`NO_LABEL`] for none).
struct Inks {
    colours: Vec<[u8; 3]>,
    labels: Vec<u8>,
}

/// Each ink's colour and mask, with edges as `params.edge` draws them:
/// `paper` is the paper's luminance, `background` and `background_scale`
/// the background layer as coded
/// (the soft masks are measured against it), `blocked` the picture regions.
/// Inks that paint nothing are left out.
fn ink_covers(
    page: &PagePixels,
    found: &Inks,
    paper: u8,
    (background, background_scale): (&Image, usize),
    blocked: &[u8],
    params: &Params,
) -> Result<Vec<([u8; 3], Cover)>, String> {
    let (w, h) = (page.width, page.height);
    let (colours, covers) = match params.edge {
        Edge::Soft { bits } => {
            let bg = decode_small(background).map_err(|e| format!("background: {e}"))?;
            let colours = soft_tones(page, found, paper);
            let covers = soft_covers(page, found, &colours, &bg, background_scale, blocked, bits);
            (colours, covers)
        }
        Edge::Stencil => {
            let bw = u32::try_from(w).map_err(|_| "page too wide")?;
            let bh = u32::try_from(h).map_err(|_| "page too tall")?;
            let mut maps: Vec<Bitmap> = found.colours.iter().map(|_| Bitmap::new(bw, bh)).collect();
            let stride = w.div_ceil(8);
            // Row by row, eight pixels a byte.
            for (y, row) in found.labels.chunks_exact(w.max(1)).enumerate() {
                for (byte, eight) in row.chunks(8).enumerate() {
                    for (bit, &l) in eight.iter().enumerate() {
                        if l != NO_LABEL {
                            maps[usize::from(l)].bytes_mut()[y * stride + byte] |= 0x80 >> bit;
                        }
                    }
                }
            }
            (
                found.colours.clone(),
                maps.into_iter().map(Cover::Stencil).collect(),
            )
        }
    };
    Ok(colours
        .into_iter()
        .zip(covers)
        .filter(|(_, c)| match c {
            Cover::Stencil(b) => b.count() > 0,
            Cover::Soft(s) => !s.is_empty(),
        })
        .collect())
}

/// The soft masks of the inks of `found`: each ink pixel and each pixel
/// next to one (outside the picture regions `blocked`; it takes the ink of
/// its darkest ink neighbour) gets the share of the way its luminance goes
/// from the background `bg` (as drawn: stretched over `scale` page pixels a
/// cell) to the ink's, in `bits` bits. Where an ink is barely darker than
/// the background, its pixels take it whole.
#[allow(clippy::many_single_char_names)] // pixel coordinates and values
fn soft_covers(
    page: &PagePixels,
    found: &Inks,
    colours: &[[u8; 3]],
    bg: &Small,
    scale: usize,
    blocked: &[u8],
    bits: u8,
) -> Vec<Cover> {
    let (w, h) = (page.width, page.height);
    let lum = raster::luminance(&page.rgbx);
    let n = found.colours.len();
    let max = f32::from(u8::try_from((1_u16 << bits) - 1).unwrap_or(u8::MAX));
    // Each pixel's ink and value, and each ink's rectangle.
    let mut label_of = vec![NO_LABEL; w * h];
    let mut value_of = vec![0_u8; w * h];
    let mut extent = vec![
        Rect {
            x0: usize::MAX,
            y0: usize::MAX,
            x1: 0,
            y1: 0,
        };
        n
    ];
    let ink_lum: Vec<f32> = colours.iter().map(|c| f32::from(grey_of(*c))).collect();
    let stretched = raster::Stretch::new(bg, bg.width * scale, bg.height * scale);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if blocked[i] != 0 {
                continue;
            }
            let own = found.labels[i];
            let label = if own == NO_LABEL {
                // The darkest ink pixel around it.
                let mut best = (NO_LABEL, u8::MAX);
                for ny in y.saturating_sub(1)..(y + 2).min(h) {
                    for nx in x.saturating_sub(1)..(x + 2).min(w) {
                        let j = ny * w + nx;
                        if found.labels[j] != NO_LABEL && lum[j] < best.1 {
                            best = (found.labels[j], lum[j]);
                        }
                    }
                }
                best.0
            } else {
                own
            };
            if label == NO_LABEL {
                continue;
            }
            let k = usize::from(label);
            let b = f32::from(grey_of(stretched.at(x, y)));
            let span = b - ink_lum[k];
            let a = if span < SOFT_MIN_SPAN {
                if own == NO_LABEL { 0.0 } else { 1.0 }
            } else {
                ((b - f32::from(lum[i])) / span).clamp(0.0, 1.0)
            };
            // Sensor grain moves a value by a few hundredths: next to none or
            // all of the ink, it is that.
            let a = if a < SOFT_SNAP {
                0.0
            } else if a > 1.0 - SOFT_SNAP {
                1.0
            } else {
                a
            };
            let v = raster::to_u8(a * max);
            if v == 0 {
                continue;
            }
            label_of[i] = label;
            value_of[i] = v;
            let e = &mut extent[k];
            e.x0 = e.x0.min(x);
            e.y0 = e.y0.min(y);
            e.x1 = e.x1.max(x + 1);
            e.y1 = e.y1.max(y + 1);
        }
    }
    drop(lum);
    let mut out: Vec<edge::Coverage> = extent
        .iter()
        .map(|e| {
            if e.x1 > e.x0 {
                edge::Coverage::new(e.x0, e.y0, e.width(), e.height(), bits)
            } else {
                edge::Coverage::new(0, 0, 0, 0, bits)
            }
        })
        .collect();
    for (i, (&l, &v)) in label_of.iter().zip(&value_of).enumerate() {
        if l == NO_LABEL {
            continue;
        }
        let c = &mut out[usize::from(l)];
        let (x, y) = (i % w - c.x, i / w - c.y);
        c.values[y * c.width + x] = v;
    }
    out.into_iter().map(Cover::Soft).collect()
}

/// The colours of the inks of `found` for soft masks: each as dark as the
/// darkest [`SOFT_CORE`] of its pixels, so that a soft mask reaches every
/// pixel's tone and few pixels are darker than all of the ink (the colour
/// of [`inks`] is an average of the strokes' cores, which the darkest
/// pixels pass). The colour moves on from the `paper` through the ink's
/// colour, so a pixel's share of it, measured from its luminance, gives it
/// its colour too (a gold rule stays gold, not a darker and duller one),
/// and at most [`SOFT_FARTHER`] as far (where inks cross, a few pixels of
/// one ink are another's).
fn soft_tones(page: &PagePixels, found: &Inks, paper: u8) -> Vec<[u8; 3]> {
    let n = found.colours.len();
    let mut hist = vec![[0_u64; 256]; n];
    for (p, &l) in page.rgbx.as_chunks::<4>().0.iter().zip(&found.labels) {
        if l != NO_LABEL {
            hist[usize::from(l)][usize::from(grey_of([p[0], p[1], p[2]]))] += 1;
        }
    }
    found
        .colours
        .iter()
        .zip(&hist)
        .map(|(c, hist)| {
            let total: u64 = hist.iter().sum();
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            let want = (total as f64 * SOFT_CORE).ceil() as u64;
            let mut seen = 0;
            let mut dark = 255_usize;
            for (v, &k) in hist.iter().enumerate() {
                seen += k;
                if seen >= want.max(1) {
                    dark = v;
                    break;
                }
            }
            let own = f32::from(grey_of(*c));
            let paper = f32::from(paper);
            #[allow(clippy::cast_precision_loss)]
            let dark = dark as f32;
            if dark >= own || own >= paper {
                *c
            } else {
                let farther = ((paper - dark) / (paper - own)).min(SOFT_FARTHER);
                c.map(|v| raster::to_u8(paper + (f32::from(v) - paper) * farther))
            }
        })
        .collect()
}

/// See [`soft_tones`].
const SOFT_CORE: f64 = 0.05;

/// See [`soft_tones`].
const SOFT_FARTHER: f32 = 1.25;

/// An ink at most this much darker than the background is painted whole
/// where it is, not in shares.
const SOFT_MIN_SPAN: f32 = 8.0;

/// A share of ink under this is none, over one less this is all.
const SOFT_SNAP: f32 = 0.12;

/// The most rounds of repair ([`layered`]).
pub const REPAIR_ROUNDS: usize = 3;

/// Page pixels added around a repaired place on each side (at 300 dpi; the
/// JPEG of a picture region needs some room, and nearby places merge).
pub const REPAIR_MARGIN: usize = 12;

/// The most picture regions a page may have after repair; with more, the
/// page is not repaired further.
pub const MAX_PICTURES: usize = 64;

/// The largest share of the page that picture regions may cover after
/// repair; beyond it, the page is not repaired further (a recompressed
/// page is then the better picture).
pub const MAX_PICTURE_SHARE: f64 = 0.35;

/// The layered picture of a page, and the guard's measures of it.
///
/// Built, checked, and repaired: every place where the guard finds the
/// drawing unfaithful (a mark the background blurred away, a word the
/// stencil cannot draw, a tile of the wrong tone) becomes a picture region
/// as well, cut from the scan at full resolution, with no ink drawn over
/// it, and the page is built and checked again ([`REPAIR_ROUNDS`] at most,
/// within [`MAX_PICTURES`] and [`MAX_PICTURE_SHARE`]). The guard is not
/// eased: the repaired page must pass the same check.
///
/// # Errors
/// A short description of what could not be made (no page content).
pub fn layered(
    page: &PagePixels,
    boxes: &[TextBox],
    dpi: f64,
    params: &Params,
) -> Result<(Layers, Report), String> {
    let survey = Survey::of(page, boxes, params);
    layered_rounds(page, &survey, boxes, dpi, params, &[], REPAIR_ROUNDS)
}

/// [`layered`] without the rounds of repair: the first layered picture the
/// page gets (the black-and-white form when the guard passes that, else the
/// three layers as first built), and the guard's measures of it. For
/// diagnosis; the encoder never stores a page that way unless it passes.
///
/// # Errors
/// A short description of what could not be made (no page content).
pub fn layered_once(
    page: &PagePixels,
    boxes: &[TextBox],
    dpi: f64,
    params: &Params,
) -> Result<(Layers, Report), String> {
    let survey = Survey::of(page, boxes, params);
    layered_rounds(page, &survey, boxes, dpi, params, &[], 0)
}

/// The composed drawing of `layers` at scan resolution (four bytes a pixel),
/// the guard's measures of it against `page` and every place where a
/// measure is outside the bounds ([`guard::check_items`]): for diagnosis.
///
/// # Errors
/// A layer that does not decode.
pub fn diagnose(
    page: &PagePixels,
    boxes: &[TextBox],
    layers: &Layers,
    params: &Params,
) -> Result<(Vec<u8>, Report, Vec<guard::Item>), String> {
    let decoded = Decoded::of(layers)?;
    let composed = guard::compose(&decoded.drawing(), page.width, page.height);
    drop(decoded);
    let (report, items) = guard::check_items(
        &page.rgbx,
        &Drawing::Whole(&composed),
        page.width,
        page.height,
        boxes,
        &guard::Settings::of(params),
    );
    Ok((composed, report, items))
}

/// [`layered`] of a page already surveyed ([`Survey`]), with the places
/// `repair` (page pixels) made picture regions from the start (the words
/// the reading check found read differently) and at most `rounds` rounds
/// of repair.
fn layered_rounds(
    page: &PagePixels,
    survey: &Survey<'_>,
    boxes: &[TextBox],
    dpi: f64,
    params: &Params,
    repair: &[Rect],
    rounds: usize,
) -> Result<(Layers, Report), String> {
    let (w, h) = (page.width, page.height);
    let rgbx = &page.rgbx;
    let lum = &survey.lum;
    // A page scanned in black and white: one stencil, if the guard agrees
    // (a stencil that cannot be made leaves the three layers to try).
    if repair.is_empty()
        && let Some(levels) = two_levels(&survey.hist, survey.colour)
        && let Ok(made) = bitonal(page, survey, levels)
        && made.1.passes(&params.bounds)
    {
        return Ok(made);
    }
    let colour = survey.colour;
    let paper = paper_level(&survey.hist);
    let zone = text_zone(boxes, w, h);
    let mut rects = regions::find(rgbx, lum, &zone, w, h, paper, &params.regions);
    let blocked = region_mask(&rects, w, h);
    let inked = ink::find(lum, w, h, &zone, &blocked, paper, &params.threshold);
    drop((blocked, zone));
    #[allow(clippy::cast_precision_loss)]
    let page_area = (w * h) as f64;
    #[allow(clippy::cast_precision_loss)]
    let margin = (REPAIR_MARGIN as f64 * dpi / 300.0).round().max(1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let margin = margin as usize;
    let grid = (margin, params.repair_cell.max(1));
    if !repair.is_empty() {
        rects = repaired(&rects, repair, grid, w, h)
            .filter(|r| r.len() <= MAX_PICTURES)
            .ok_or("the words to repair cover too much of the page")?;
    }
    let mut round = 0;
    // Each picture region's image, once made: a region kept from round to
    // round is not encoded again.
    let mut made: Vec<(Rect, Image)> = Vec::new();
    loop {
        let (layers, report, places) = build_layers(
            page,
            survey,
            &inked,
            &rects,
            (paper, colour, dpi),
            params,
            &mut made,
        )?;
        if places.is_empty() || report.passes(&params.bounds) || round == rounds {
            return Ok((layers, report));
        }
        let Some(more) = repaired(&rects, &places, grid, w, h) else {
            return Ok((layers, report));
        };
        #[allow(clippy::cast_precision_loss)]
        let covered = more
            .iter()
            .map(|r| (r.width() * r.height()) as f64)
            .sum::<f64>();
        if more.len() > MAX_PICTURES || covered > MAX_PICTURE_SHARE * page_area || more == rects {
            return Ok((layers, report));
        }
        rects = more;
        round += 1;
    }
}

/// The picture regions `rects` with the `places` to repair added, each
/// grown by `margin`: the cells of `cell` pixels ([`Params::repair_cell`])
/// any of them touches, joined where they touch (8-connected) and boxed,
/// the boxes then merged where they overlap. `None` when the cells cover
/// more than [`MAX_PICTURE_SHARE`] of the page or form more than four times
/// [`MAX_PICTURES`] groups (no repair is worth it then; linear time
/// whatever the number of places). A place is clipped to the page; one
/// wholly off it is none.
fn repaired(
    rects: &[Rect],
    places: &[Rect],
    (margin, cell): (usize, usize),
    width: usize,
    height: usize,
) -> Option<Vec<Rect>> {
    let c = cell;
    let (gw, gh) = (width.div_ceil(c), height.div_ceil(c));
    let mut grid = vec![0_u8; gw * gh];
    let grown = places.iter().map(|p| Rect {
        x0: p.x0.saturating_sub(margin).min(width),
        y0: p.y0.saturating_sub(margin).min(height),
        x1: p.x1.saturating_add(margin).min(width),
        y1: p.y1.saturating_add(margin).min(height),
    });
    for r in rects.iter().copied().chain(grown) {
        if r.x1 <= r.x0 || r.y1 <= r.y0 {
            continue;
        }
        for gy in r.y0 / c..r.y1.div_ceil(c) {
            grid[gy * gw + r.x0 / c..gy * gw + r.x1.div_ceil(c)].fill(1);
        }
    }
    let marked = grid.iter().filter(|&&v| v != 0).count();
    #[allow(clippy::cast_precision_loss)]
    if marked as f64 > MAX_PICTURE_SHARE * (gw * gh) as f64 {
        return None;
    }
    let (runs, labels, count) = ink::groups(&grid, gw, gh);
    if count > 4 * MAX_PICTURES {
        return None;
    }
    let mut boxes = vec![
        Rect {
            x0: usize::MAX,
            y0: usize::MAX,
            x1: 0,
            y1: 0,
        };
        count
    ];
    for (run, &label) in runs.iter().zip(&labels) {
        let b = &mut boxes[label as usize];
        b.x0 = b.x0.min(run.x0 as usize * c);
        b.x1 = b.x1.max((run.x1 as usize * c).min(width));
        b.y0 = b.y0.min(run.y as usize * c);
        b.y1 = b.y1.max(((run.y as usize + 1) * c).min(height));
    }
    regions::merge(&mut boxes);
    Some(boxes)
}

/// The grid of [`repaired`], in page pixels at 300 dpi.
pub const REPAIR_CELL: usize = 16;

/// The levels of a page scanned in black and white and stored as a JPEG
/// (an older archive's way): no colour, a light peak of paper and a dark
/// peak of ink in the luminance, and few pixels between them (the JPEG's
/// ringing at the edges): at most [`BITONAL_MID`] as many as are dark.
/// `(ink, paper, threshold)`, the threshold halfway; `None` for any other
/// page. Only a candidate: the guard decides ([`bitonal`]). From the
/// histogram `hist` of the page's luminances, and whether it holds
/// meaningful colour (`colour`, [`page_has_colour`]).
fn two_levels(hist: &[u64; 256], colour: bool) -> Option<(u8, u8, u8)> {
    let peak = |range: std::ops::Range<usize>| range.max_by_key(|&v| hist[v]).unwrap_or(0);
    let (dark, light) = (peak(0..128), peak(128..256));
    // A peak with no pixels is none (an empty range's last value).
    if dark > 80 || light < 200 || hist[light] == 0 {
        return None;
    }
    let quarter = (light - dark) / 4;
    let count = |range: std::ops::Range<usize>| -> u64 { hist[range].iter().sum() };
    let inked = count(0..dark + quarter + 1);
    let mid = count(dark + quarter + 1..light - quarter);
    let n: u64 = hist.iter().sum();
    #[allow(clippy::cast_precision_loss)]
    let few_mid = mid as f64 <= BITONAL_MID * inked as f64;
    if inked * 1000 < n || !few_mid || colour {
        return None;
    }
    let level = |v: usize| u8::try_from(v).unwrap_or(u8::MAX);
    Some((
        level(dark),
        level(light),
        level(usize::midpoint(dark, light)),
    ))
}

/// See [`two_levels`].
pub const BITONAL_MID: f64 = 0.8;

/// A page scanned in black and white as one layered picture: a flat
/// background of the paper's level (one pixel stretched over the page) and
/// one stencil, every pixel darker than `threshold`, in the ink's level; and
/// the guard's measures of it.
fn bitonal(
    page: &PagePixels,
    survey: &Survey<'_>,
    (ink, paper, threshold): (u8, u8, u8),
) -> Result<(Layers, Report), String> {
    let (w, h) = (page.width, page.height);
    let bw = u32::try_from(w).map_err(|_| "page too wide")?;
    let bh = u32::try_from(h).map_err(|_| "page too tall")?;
    let mask: Vec<u8> = survey
        .lum
        .iter()
        .map(|&v| u8::from(v < threshold))
        .collect();
    let bits = Bitmap::from_mask(bw, bh, &mask);
    drop(mask);
    let background = Small {
        width: 1,
        height: 1,
        rgb: vec![paper; 3],
        weight: vec![1],
    };
    let background_jpeg =
        small_image(&background, 1.0, false, false).map_err(|e| format!("background: {e}"))?;
    let layers = Layers {
        width: bw,
        height: bh,
        background: background_jpeg,
        background_scale: bw.max(bh),
        pictures: Vec::new(),
        inks: vec![Ink {
            colour: [ink; 3],
            mask: Mask::Stencil {
                g4: g4::encode(&bits),
            },
        }],
        bitonal: true,
    };
    let decoded = Decoded::of(&layers)?;
    if decoded.inks.first().and_then(|(_, c)| c.stencil()) != Some(&bits) {
        return Err("stencil: the Group 4 data do not decode to the stencil".to_owned());
    }
    let report = survey.guard.check(&decoded.drawing());
    Ok((layers, report))
}

/// One byte a pixel of a `width` x `height` page, 1 inside `rects`.
fn region_mask(rects: &[Rect], width: usize, height: usize) -> Vec<u8> {
    let mut mask = vec![0_u8; width * height];
    for r in rects {
        for y in r.y0..r.y1 {
            mask[y * width + r.x0..y * width + r.x1].fill(1);
        }
    }
    mask
}

/// The layers of a page (`survey` its [`Survey`]) with ink `inked` (none is
/// drawn inside the picture regions `rects`), the guard's measures of them
/// and the places the guard found wanting. `paper` is the paper's level,
/// `dpi` the scan's resolution. The background and every picture are
/// colour images if `colour` ([`page_has_colour`]), grey ones otherwise.
/// A picture region's image is taken from `made` when it is there (the
/// same region of an earlier round), else made and added to it.
fn build_layers(
    page: &PagePixels,
    survey: &Survey<'_>,
    inked: &[u8],
    rects: &[Rect],
    (paper, colour, dpi): (u8, bool, f64),
    params: &Params,
    made: &mut Vec<(Rect, Image)>,
) -> Result<(Layers, Report, Vec<Rect>), String> {
    let (w, h) = (page.width, page.height);
    let rgbx = &page.rgbx;
    let blocked = region_mask(rects, w, h);
    let inked: Vec<u8> = inked
        .iter()
        .zip(&blocked)
        .map(|(&i, &b)| u8::from(i != 0 && b == 0))
        .collect();

    let bw = u32::try_from(w).map_err(|_| "page too wide")?;
    let bh = u32::try_from(h).map_err(|_| "page too tall")?;

    // Background: everything but the ink, its halo and the pictures.
    let mut keep = raster::dilate(&inked, w, h, params.halo);
    for (k, &b) in keep.iter_mut().zip(&blocked) {
        *k = u8::from(*k == 0 && b == 0);
    }
    let factor = |target: f64| -> usize {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let f = (dpi / target).round().max(1.0) as usize;
        f
    };
    let bg_factor = factor(params.background_dpi);
    let mut background = raster::block_average(rgbx, w, h, bg_factor, Some(&keep));
    drop(keep);
    raster::fill_holes(&mut background, [paper; 3]);
    let background_jpeg = small_image(&background, params.background_quality, colour, params.jpx)
        .map_err(|e| format!("background: {e}"))?;

    // Pictures.
    let mut pictures = Vec::with_capacity(rects.len());
    for r in rects {
        let image = if let Some((_, image)) = made.iter().find(|(m, _)| m == r) {
            image.clone()
        } else {
            let mut block = Vec::with_capacity(r.width() * r.height() * 4);
            for y in r.y0..r.y1 {
                block.extend_from_slice(&rgbx[(y * w + r.x0) * 4..(y * w + r.x1) * 4]);
            }
            let image = pixels_image(
                &block,
                None,
                (r.width(), r.height()),
                params.picture_quality,
                colour,
                params.jpx,
            )
            .map_err(|e| format!("picture: {e}"))?;
            made.push((*r, image.clone()));
            image
        };
        pictures.push(Picture {
            x: u32::try_from(r.x0).map_err(|_| "picture place")?,
            y: u32::try_from(r.y0).map_err(|_| "picture place")?,
            image,
        });
    }

    // Inks.
    let found = inks(page, &inked, paper, factor(params.ink_cell_dpi), params);
    drop(inked);
    let covers = ink_covers(
        page,
        &found,
        paper,
        (&background_jpeg, bg_factor),
        &blocked,
        params,
    )?;
    drop(blocked);
    // Each mask coded, decoded and compared, and dropped before the next:
    // a page's soft masks together can be several times its pixels.
    let mut inks: Vec<Ink> = Vec::with_capacity(covers.len());
    for (colour, cover) in covers {
        let mask = encode_mask(&cover);
        if decode_mask(&mask, bw, bh).ok().as_ref() != Some(&cover) {
            return Err("stencil: the coded masks do not decode to the masks".to_owned());
        }
        inks.push(Ink { colour, mask });
    }

    let layers = Layers {
        width: bw,
        height: bh,
        background: background_jpeg,
        background_scale: u32::try_from(bg_factor).map_err(|_| "background scale")?,
        pictures,
        inks,
        bitonal: false,
    };
    let decoded = Decoded::of(&layers)?;
    let (report, places) = survey.guard.check_places(&decoded.drawing());
    Ok((layers, report, places))
}

/// An ink's mask over a `width` x `height` page, decoded.
///
/// # Errors
/// A mask whose data do not decode to its size.
pub fn decode_mask(mask: &Mask, width: u32, height: u32) -> Result<Cover, String> {
    match mask {
        Mask::Stencil { g4 } => g4::decode(g4, width, height)
            .map(Cover::Stencil)
            .map_err(|e| format!("stencil: {e:?}")),
        Mask::Soft {
            flate,
            bits,
            x,
            y,
            width: mw,
            height: mh,
        } => {
            let inside = u64::from(*x) + u64::from(*mw) <= u64::from(width)
                && u64::from(*y) + u64::from(*mh) <= u64::from(height);
            if !inside {
                return Err("soft mask: outside the page".to_owned());
            }
            edge::Coverage::inflate(
                flate,
                (*x as usize, *y as usize, *mw as usize, *mh as usize),
                *bits,
            )
            .map(Cover::Soft)
            .ok_or_else(|| "soft mask: does not inflate to its size".to_owned())
        }
    }
}

/// An ink's mask coded.
#[must_use]
pub fn encode_mask(cover: &Cover) -> Mask {
    match cover {
        Cover::Stencil(bits) => Mask::Stencil {
            g4: g4::encode(bits),
        },
        Cover::Soft(c) => Mask::Soft {
            flate: c.flate(),
            bits: c.bits(),
            x: u32::try_from(c.x).unwrap_or(u32::MAX),
            y: u32::try_from(c.y).unwrap_or(u32::MAX),
            width: u32::try_from(c.width).unwrap_or(u32::MAX),
            height: u32::try_from(c.height).unwrap_or(u32::MAX),
        },
    }
}

/// Layers decoded from their files, as a viewer has them.
struct Decoded {
    background: Small,
    background_scale: usize,
    pictures: Vec<(Rect, Vec<u8>)>,
    inks: Vec<([u8; 3], Cover)>,
}

impl Decoded {
    fn of(layers: &Layers) -> Result<Self, String> {
        let background =
            decode_small(&layers.background).map_err(|e| format!("background: {e}"))?;
        let (cover_w, cover_h) = layers.background_cover();
        if cover_w < u64::from(layers.width) || cover_h < u64::from(layers.height) {
            return Err("background: does not cover the page".to_owned());
        }
        let mut pictures = Vec::with_capacity(layers.pictures.len());
        for p in &layers.pictures {
            let pixels = decode_rgbx(&p.image.bytes).map_err(|e| format!("picture: {e}"))?;
            let rect = Rect {
                x0: p.x as usize,
                y0: p.y as usize,
                x1: p.x as usize + p.image.width as usize,
                y1: p.y as usize + p.image.height as usize,
            };
            if pixels.len() != rect.width() * rect.height() * 4
                || rect.x1 > layers.width as usize
                || rect.y1 > layers.height as usize
            {
                return Err("picture: decoded size differs".to_owned());
            }
            pictures.push((rect, pixels));
        }
        let mut inks = Vec::with_capacity(layers.inks.len());
        for ink in &layers.inks {
            inks.push((
                ink.colour,
                decode_mask(&ink.mask, layers.width, layers.height)?,
            ));
        }
        Ok(Self {
            background,
            background_scale: layers.background_scale as usize,
            pictures,
            inks,
        })
    }

    fn drawing(&self) -> Drawing<'_> {
        Drawing::Layers {
            background: &self.background,
            background_scale: self.background_scale,
            pictures: &self.pictures,
            inks: &self.inks,
        }
    }
}

/// A stored page picture drawn back at scan resolution from its files,
/// four bytes a pixel: what the guard compares with the scan (for
/// measurements; `scan` is the page as decoded).
///
/// # Errors
/// A layer that does not decode.
pub fn render(stored: &Stored, scan: &PagePixels) -> Result<Vec<u8>, String> {
    match stored {
        Stored::Original => Ok(scan.rgbx.clone()),
        Stored::Recompressed(jpeg) => decode_rgbx(&jpeg.bytes).map_err(|e| e.to_string()),
        Stored::Layered(layers) => {
            let decoded = Decoded::of(layers)?;
            Ok(guard::compose(
                &decoded.drawing(),
                layers.width as usize,
                layers.height as usize,
            ))
        }
    }
}

/// The stored picture of a page as an image file Vision can read: the
/// recompressed JPEG itself, or the layers drawn back and written as a PNG
/// (`None` for the original, which Vision has read already).
///
/// # Errors
/// A layer that does not decode, or the PNG coder's error.
pub fn drawing_file(stored: &Stored) -> Result<Option<Vec<u8>>, String> {
    match stored {
        Stored::Original => Ok(None),
        Stored::Recompressed(jpeg) => Ok(Some(jpeg.bytes.clone())),
        Stored::Layered(layers) => objc2::rc::autoreleasepool(|_| {
            let decoded = Decoded::of(layers)?;
            let pixels = guard::compose(
                &decoded.drawing(),
                layers.width as usize,
                layers.height as usize,
            );
            drop(decoded);
            let image = RgbaImage::new(layers.width, layers.height, pixels)
                .ok_or_else(|| "drawing: size".to_owned())?;
            image
                .into_png_scaled(layers.width, layers.height)
                .map(Some)
                .map_err(|e| e.to_string())
        }),
    }
}

/// The recompressed picture of a page, and the guard's measures of it.
///
/// # Errors
/// A short description of what could not be made.
pub fn recompressed(
    page: &PagePixels,
    boxes: &[TextBox],
    params: &Params,
) -> Result<(Image, Report), String> {
    recompressed_surveyed(page, &Survey::of(page, boxes, params), params)
}

/// [`recompressed`] of a page already surveyed ([`Survey`]).
fn recompressed_surveyed(
    page: &PagePixels,
    survey: &Survey<'_>,
    params: &Params,
) -> Result<(Image, Report), String> {
    let image = pixels_image(
        &page.rgbx,
        Some(&survey.lum),
        (page.width, page.height),
        params.recompressed_quality,
        survey.colour,
        params.jpx,
    )
    .map_err(|e| e.to_string())?;
    let back = decode_rgbx(&image.bytes).map_err(|e| e.to_string())?;
    if back.len() != page.rgbx.len() {
        return Err("decoded size differs".to_owned());
    }
    let report = survey.guard.check(&Drawing::Whole(&back));
    Ok((image, report))
}

/// Whether the PDF writer takes `stored` as it is ([`crate::pdf`]'s own
/// checks, made before anything is written).
fn writable(stored: &Stored) -> Result<(), String> {
    match stored {
        Stored::Original => Ok(()),
        Stored::Recompressed(image) => crate::pdf::check_image(image).map(|_| ()),
        Stored::Layered(layers) => crate::pdf::check_layers(layers),
    }
    .map_err(|e| format!("the PDF writer would not take it: {e}"))
}

/// The page at `level` and the fallbacks it took to get there, from the
/// scan already decoded: a candidate passes when the guard passes it, the
/// PDF writer would take it and it is smaller than the scan (`scan_bytes`).
#[allow(clippy::too_many_arguments)]
fn encode_decoded(
    page: &PagePixels,
    boxes: &[TextBox],
    scan_bytes: usize,
    dpi: f64,
    level: Level,
    repair: &[Rect],
    params: &Params,
    fallbacks: &mut Vec<Fallback>,
) -> Option<(Stored, Report)> {
    let accept = |stored: Stored, report: Report, fallbacks: &mut Vec<Fallback>| {
        let level = stored.level();
        if !report.passes(&params.bounds) {
            let failing = report.failures(&params.bounds);
            fallbacks.push(Fallback::Guard(level, report, failing));
            return None;
        }
        if let Err(why) = writable(&stored) {
            fallbacks.push(Fallback::Failed(level, why));
            return None;
        }
        if stored.bytes(&[]) >= scan_bytes {
            fallbacks.push(Fallback::Larger(level));
            return None;
        }
        Some((stored, report))
    };
    // What every level and round needs of the page, once.
    let survey = Survey::of(page, boxes, params);
    if level == Level::Layered {
        let made = objc2::rc::autoreleasepool(|_| {
            layered_rounds(page, &survey, boxes, dpi, params, repair, REPAIR_ROUNDS)
        });
        match made {
            Ok((layers, report)) => {
                if let Some(done) = accept(Stored::Layered(layers), report, fallbacks) {
                    return Some(done);
                }
            }
            Err(why) => fallbacks.push(Fallback::Failed(Level::Layered, why)),
        }
    }
    match objc2::rc::autoreleasepool(|_| recompressed_surveyed(page, &survey, params)) {
        Ok((jpeg, report)) => accept(Stored::Recompressed(jpeg), report, fallbacks),
        Err(why) => {
            fallbacks.push(Fallback::Failed(Level::Recompressed, why));
            None
        }
    }
}

/// Store one page at `level`, falling back level by level when the guard,
/// an encoder or the PDF writer says no, or when the picture would not be
/// smaller than the scan.
#[must_use]
pub fn encode_page(
    scan: &[u8],
    lines: &[Line],
    dpi: f64,
    level: Level,
    params: &Params,
) -> Encoded {
    encode_repaired((scan, scan.len()), lines, dpi, level, &[], params)
}

/// [`encode_page`] with the places `repair` (page pixels) made picture
/// regions of a layered page from the start: the words the reading check
/// found read differently. `scan` is the page's image and the bytes its
/// scan as received puts in the PDF ([`Job::received`]).
fn encode_repaired(
    scan: (&[u8], usize),
    lines: &[Line],
    dpi: f64,
    level: Level,
    repair: &[Rect],
    params: &Params,
) -> Encoded {
    let (scan, received) = scan;
    let started = Instant::now();
    let mut fallbacks = Vec::new();
    if level == Level::Original {
        return Encoded::original(fallbacks, received, 0.0);
    }
    let page = match PagePixels::decode(scan) {
        Ok(p) => p,
        Err(e) => {
            fallbacks.push(Fallback::Failed(level, e.to_string()));
            return Encoded::original(fallbacks, received, started.elapsed().as_secs_f64());
        }
    };
    let boxes = text_boxes(lines);
    let done = encode_decoded(
        &page,
        &boxes,
        received,
        dpi,
        level,
        repair,
        params,
        &mut fallbacks,
    );
    let seconds = started.elapsed().as_secs_f64();
    match done {
        Some((stored, report)) => Encoded::made(stored, report, fallbacks, received, seconds),
        None => Encoded::original(fallbacks, received, seconds),
    }
}

/// The most pages encoded at once: each takes about 170 MB at its peak at
/// 300 dpi (the page as colour pixels, its masks, and the halved pages the
/// guard compares); see also [`MEMORY_BUDGET`].
pub const MAX_WORKERS: usize = 4;

/// The working memory of one page being encoded, in bytes per pixel of the
/// page (measured peak about 20: colour pixels, masks, the guard's halved
/// pages and decodes).
pub const BYTES_PER_PIXEL: u64 = 20;

/// The most working memory the threads of [`encode_pages`] take together
/// ([`threads_for`]): those that encode the pages, those that draw them
/// for the reading check and those that encode them again after it; 1 GiB,
/// four 300 dpi pages or one 600 dpi page. A page that alone would need
/// more keeps the scan ([`Fallback::TooLarge`]). The drawings handed to
/// Vision in one call (at most [`READ_BATCH_BYTES`]) and Vision's own
/// memory are not part of it.
pub const MEMORY_BUDGET: u64 = 1 << 30;

/// The threads [`encode_pages`] uses for a run with `workers` reader calls
/// in flight: no more than that, than the processors, or than
/// [`MAX_WORKERS`].
#[must_use]
pub fn workers(workers: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    workers.min(cores).clamp(1, MAX_WORKERS)
}

/// `workers`, fewer if that many pages of `pixels` each would take more
/// than [`MEMORY_BUDGET`]; at least 1.
#[must_use]
pub fn threads_for(workers: usize, pixels: u64) -> usize {
    let fit = MEMORY_BUDGET / pixels.saturating_mul(BYTES_PER_PIXEL).max(1);
    workers
        .min(usize::try_from(fit).unwrap_or(usize::MAX))
        .max(1)
}

/// What a run's pages came to: counts and sizes only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// Pages stored layered.
    pub layered: usize,
    /// Of those, pages scanned in black and white ([`Layers::bitonal`]).
    pub bitonal: usize,
    /// The edges of the inks of the other layered pages ([`Job::edge`]).
    pub edge: Edge,
    /// Of the layered pages, those stored on an inconclusive reading check
    /// ([`Encoded::inconclusive`]).
    pub inconclusive: usize,
    /// Pages stored recompressed.
    pub recompressed: usize,
    /// Of those, pages stored although they failed the reading check
    /// ([`Encoded::reads_better`]).
    pub reads_better: usize,
    /// Pages kept as received.
    pub original: usize,
    /// Pages whose picture was not read back: Vision read none of the
    /// drawings of their batch ([`Encoded::unread`]).
    pub unread: usize,
    /// Fallbacks by kind ([`Fallback::kind`]): the guard, Vision's reading,
    /// a level that could not be made, a picture not smaller than the scan,
    /// a page too large for the memory budget, a stop.
    pub fell_back: [usize; 6],
    /// Bytes of the scans as received.
    pub bytes_before: usize,
    /// Bytes of the stored pictures.
    pub bytes_after: usize,
    /// Wall-clock seconds of the whole step.
    pub seconds: f64,
}

/// The kinds of [`Summary::fell_back`], in order.
pub const FALLBACK_KINDS: [&str; 6] = ["guard", "vision", "failed", "larger", "memory", "stopped"];

impl Summary {
    /// The summary of `encoded` (`scans` the pages as received, `edge` the
    /// inks' edges), which took `seconds`.
    #[must_use]
    pub fn of(encoded: &[Encoded], scans: &[&[u8]], edge: Edge, seconds: f64) -> Self {
        let count = |level| encoded.iter().filter(|e| e.stored.level() == level).count();
        let mut fell_back = [0; 6];
        for f in encoded.iter().flat_map(|e| &e.fallbacks) {
            if let Some(k) = FALLBACK_KINDS.iter().position(|&k| k == f.kind()) {
                fell_back[k] += 1;
            }
        }
        Self {
            layered: count(Level::Layered),
            bitonal: encoded
                .iter()
                .filter(|e| matches!(&e.stored, Stored::Layered(l) if l.bitonal))
                .count(),
            edge,
            inconclusive: encoded.iter().filter(|e| e.inconclusive.is_some()).count(),
            recompressed: count(Level::Recompressed),
            reads_better: encoded.iter().filter(|e| e.reads_better.is_some()).count(),
            original: count(Level::Original),
            unread: encoded.iter().filter(|e| e.unread).count(),
            fell_back,
            bytes_before: scans.iter().map(|s| s.len()).sum(),
            bytes_after: encoded.iter().map(|e| e.bytes).sum(),
            seconds,
        }
    }
}

impl fmt::Display for Summary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[allow(clippy::cast_precision_loss)]
        let mb = |b: usize| b as f64 / 1e6;
        // The edge where a layered page drew its inks with it (a black and
        // white page keeps its stencil).
        let edge = if self.layered > self.bitonal {
            format!(" with {} edges", self.edge)
        } else {
            String::new()
        };
        let bitonal = match (self.bitonal, self.inconclusive) {
            (0, 0) => String::new(),
            (b, 0) => format!(" ({b} black and white)"),
            (0, n) => format!(" ({n} on an inconclusive reading check)"),
            (b, n) => format!(" ({b} black and white; {n} on an inconclusive reading check)"),
        };
        let better = match self.reads_better {
            0 => String::new(),
            n => format!(" ({n} on a failed reading check)"),
        };
        write!(
            f,
            "page pictures: {} layered{edge}{bitonal}, {} recompressed{better}, {} kept original; {:.2} MB -> {:.2} MB in {:.1} s",
            self.layered,
            self.recompressed,
            self.original,
            mb(self.bytes_before),
            mb(self.bytes_after),
            self.seconds
        )?;
        if self.unread > 0 {
            write!(
                f,
                "; {} not read back (Vision read none of the drawings)",
                self.unread
            )?;
        }
        let fell: Vec<String> = FALLBACK_KINDS
            .iter()
            .zip(self.fell_back)
            .filter(|&(_, n)| n > 0)
            .map(|(k, n)| format!("{k} {n}"))
            .collect();
        if !fell.is_empty() {
            write!(f, "; fallbacks: {}", fell.join(", "))?;
        }
        Ok(())
    }
}

/// Reads drawings of pages with Vision: one result per file, in order
/// (`None` for a file it could not read), under the run's stop flag.
pub type ReadDrawings<'a> =
    &'a (dyn Fn(&[Vec<u8>], Option<&AtomicBool>) -> Vec<Option<Vec<verify::Word>>> + Sync);

/// A run's pages to store.
pub struct Job<'a> {
    /// Each page's image as received (for a page whose sheet
    /// [`crate::geometry`] placed, the rendered page; for a page whose
    /// show-through was removed, the cleaned page).
    pub scans: &'a [&'a [u8]],
    /// The bytes each page's scan as received puts in the PDF, where that
    /// is not its `scans` image (a placed page's picture as received is the
    /// scanner's JPEG; a cleaned page's, its smaller picture): a picture is
    /// kept only when it is smaller. Empty: the `scans` images' lengths.
    pub received: &'a [usize],
    /// Each page's text layer.
    pub lines: &'a [&'a [Line]],
    /// Each page's words as the scan reads (Vision's words, with the text
    /// layer's text): what Vision must read on the drawing. Used only with
    /// [`Job::read`]; empty for no page.
    pub expected: &'a [Vec<verify::Expected>],
    /// Scan resolution.
    pub dpi: f64,
    /// The level asked for.
    pub level: Level,
    /// How the inks of layered pages draw the edges of strokes
    /// (`--pdf-edges`).
    pub edge: Edge,
    /// Encoding threads (see [`workers`]).
    pub workers: usize,
    /// Once set, the pages not yet stored keep the scan.
    pub stop: Option<&'a AtomicBool>,
    /// Vision's reading of the drawings, for the reading check; `None`
    /// leaves it out.
    pub read: Option<ReadDrawings<'a>>,
}

impl Job<'_> {
    /// The bytes page `i`'s scan as received puts in the PDF
    /// ([`Job::received`]).
    fn received_bytes(&self, i: usize) -> usize {
        self.received
            .get(i)
            .copied()
            .unwrap_or_else(|| self.scans[i].len())
    }
}

fn stopped(stop: Option<&AtomicBool>) -> bool {
    stop.is_some_and(|s| s.load(Ordering::SeqCst))
}

/// Store every page of `job` at its level, on up to `job.workers` threads
/// (fewer for large pages: [`threads_for`]), then with [`Job::read`] check
/// the pictures by Vision's reading ([`verify`]): a page whose layered
/// drawing Vision reads differently falls back to recompressed and is read
/// again, and the better read of the two is stored ([`weigh_reading`]).
/// Every page ends with a picture the PDF writer takes; the scan as
/// received when no other picture passes the guard or can be read back,
/// when the page alone needs more working memory than [`MEMORY_BUDGET`],
/// when the lists of pages differ in length, or when the run is stopping.
#[must_use]
pub fn encode_pages(job: &Job<'_>) -> Vec<Encoded> {
    let scans = job.scans;
    let all_original = |why: Fallback| -> Vec<Encoded> {
        (0..scans.len())
            .map(|i| Encoded::original(vec![why.clone()], job.received_bytes(i), 0.0))
            .collect()
    };
    if job.lines.len() != scans.len()
        || (job.read.is_some() && job.expected.len() != scans.len())
        || (!job.received.is_empty() && job.received.len() != scans.len())
    {
        return all_original(Fallback::Failed(
            job.level,
            "the page lists differ in length".to_owned(),
        ));
    }
    let params = Params {
        edge: job.edge,
        ..Params::for_dpi(job.dpi)
    };
    if job.level == Level::Original {
        return (0..scans.len())
            .map(|i| Encoded::original(Vec::new(), job.received_bytes(i), 0.0))
            .collect();
    }
    let sizes = page_pixels(job.scans);
    // Fewer threads for large pages: the largest page's working memory
    // times the threads stays within the budget (a page too large alone is
    // not encoded, and does not count).
    let largest = sizes
        .iter()
        .flatten()
        .copied()
        .filter(|&p| fits(p))
        .max()
        .unwrap_or(0);
    let threads = threads_for(job.workers, largest);
    let mut encoded = encode_each(job, threads, &sizes, &|i| {
        let scan = (job.scans[i], job.received_bytes(i));
        encode_repaired(scan, job.lines[i], job.dpi, job.level, &[], &params)
    });
    if let Some(read) = job.read {
        verify_pages(job, read, &params, threads, &mut encoded);
    }
    encoded
}

/// The pixels of each page of `scans`, as its header says (`None` for a
/// header that cannot be read: the decoder then says why).
fn page_pixels(scans: &[&[u8]]) -> Vec<Option<u64>> {
    scans
        .iter()
        .map(|s| {
            crate::imageio::ImageHeader::read(s)
                .ok()
                .map(|h| u64::from(h.width) * u64::from(h.height))
        })
        .collect()
}

/// Whether one page of `pixels` fits in [`MEMORY_BUDGET`].
fn fits(pixels: u64) -> bool {
    pixels.saturating_mul(BYTES_PER_PIXEL) <= MEMORY_BUDGET
}

/// `encode` on every page of `job`, on up to `threads` threads (`sizes`
/// the pages' pixels). A page that alone needs more working memory than
/// [`MEMORY_BUDGET`] keeps the scan ([`Fallback::TooLarge`]); so does a
/// page whose `encode` panics (a bug), and the pages not started once
/// `job.stop` is set.
fn encode_each(
    job: &Job<'_>,
    threads: usize,
    sizes: &[Option<u64>],
    encode: &(dyn Fn(usize) -> Encoded + Sync),
) -> Vec<Encoded> {
    let scans = job.scans;
    let original =
        |i: usize, why: Fallback| Encoded::original(vec![why], job.received_bytes(i), 0.0);
    pool(
        scans.len(),
        threads,
        job.stop,
        &|i| match sizes.get(i).copied().flatten() {
            Some(pixels) if !fits(pixels) => original(i, Fallback::TooLarge(job.level, pixels)),
            _ => encode(i),
        },
        &|i| original(i, Fallback::Stopped),
        &|i| original(i, Fallback::Panicked(job.level)),
    )
}

/// `work(n)` for every `n` of `0..count` on up to `threads` threads, each
/// result in its place: `stopping(n)` instead for the items not started
/// once `stop` is set, and `panicked(n)` for an item whose work panicked
/// (a bug).
fn pool<T: Send>(
    count: usize,
    threads: usize,
    stop: Option<&AtomicBool>,
    work: &(dyn Fn(usize) -> T + Sync),
    stopping: &(dyn Fn(usize) -> T + Sync),
    panicked: &(dyn Fn(usize) -> T + Sync),
) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<T>>> = (0..count).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads.clamp(1, count.max(1)) {
            scope.spawn(|| {
                loop {
                    let n = next.fetch_add(1, Ordering::Relaxed);
                    if n >= count {
                        break;
                    }
                    let done = if stopped(stop) {
                        stopping(n)
                    } else {
                        catch_unwind(AssertUnwindSafe(|| work(n))).unwrap_or_else(|_| panicked(n))
                    };
                    if let Ok(mut slot) = results[n].lock() {
                        *slot = Some(done);
                    }
                }
            });
        }
    });
    results
        .into_iter()
        .enumerate()
        .map(|(n, slot)| {
            slot.into_inner()
                .ok()
                .flatten()
                .unwrap_or_else(|| panicked(n))
        })
        .collect()
}

/// The pages of one reading round whose drawings take at most this many
/// bytes together (PNG files of drawn layered pages, about 1 to 3 MB each
/// at 300 dpi): one Vision call each.
pub const READ_BATCH_BYTES: usize = 256 << 20;

/// Check the stored pictures of `encoded` by Vision's reading: every page
/// not stored original is drawn (on `threads` threads, the encoder's) and
/// read (in as few calls of `read` as fit in [`READ_BATCH_BYTES`], the
/// files handed over and dropped before anything is encoded again); a page
/// Vision reads differently from its scan ([`verify::Agreement::passes`])
/// or cannot read falls back one level (encoded again on `threads`
/// threads), and a page that falls back to `recompressed` is read again in
/// a second round, where a recompressed page that fails too is weighed
/// against the page's layered one and the better read is stored
/// ([`weigh_reading`]); a recompressed page Vision cannot read keeps the
/// scan. When Vision reads none of a batch's drawings (it is down), and the
/// batch had two drawings or more, or nothing was read before, the check
/// stops: every page left keeps the picture the guard accepted
/// ([`Encoded::unread`]). A page whose weighing panics (a bug) keeps the
/// scan. Pages left when the run is asked to stop keep the scan.
fn verify_pages(
    job: &Job<'_>,
    read: ReadDrawings<'_>,
    params: &Params,
    threads: usize,
    encoded: &mut [Encoded],
) {
    let keep_scans = |which: &[usize], encoded: &mut [Encoded]| {
        for &i in which {
            let e = &mut encoded[i];
            e.fallbacks.push(Fallback::Stopped);
            *e = Encoded::original(
                std::mem::take(&mut e.fallbacks),
                job.received_bytes(i),
                e.seconds,
            );
        }
    };
    let mut pending: Vec<usize> = (0..encoded.len())
        .filter(|&i| encoded[i].stored.level() != Level::Original)
        .collect();
    let mut repaired = vec![false; encoded.len()];
    // Each page's best-read layered picture that passed the guard and
    // failed the reading check, kept until its recompressed picture is read
    // (fewest digit words read differently, then fewest words missed, then
    // fewest bytes).
    let mut layered_read: Vec<Option<(Encoded, verify::Verdict)>> = vec![None; encoded.len()];
    let mut read_any = false;
    while !pending.is_empty() {
        let mut again = Vec::new();
        let mut start = 0;
        while start < pending.len() {
            if stopped(job.stop) {
                keep_scans(&pending[start..], encoded);
                keep_scans(&again, encoded);
                return;
            }
            // Draw the pages of this batch (in parallel), up to the budget.
            let mut batch: Vec<usize> = Vec::new();
            let mut files: Vec<Option<Vec<u8>>> = Vec::new();
            let mut bytes = 0;
            while start < pending.len() && (batch.is_empty() || bytes < READ_BATCH_BYTES) {
                let end = (start + threads).min(pending.len());
                let drawn = draw_files(&pending[start..end], encoded, threads);
                for (&i, file) in pending[start..end].iter().zip(drawn) {
                    bytes += file.as_ref().map_or(0, Vec::len);
                    batch.push(i);
                    files.push(file);
                }
                start = end;
            }
            let drawn: Vec<bool> = files.iter().map(Option::is_some).collect();
            let readable: Vec<Vec<u8>> = files.into_iter().flatten().collect();
            let reads = read(&readable, job.stop);
            let tried = readable.len();
            drop(readable);
            if stopped(job.stop) {
                // A stopped read leaves pages unread: none of it is used.
                keep_scans(&batch, encoded);
                keep_scans(&pending[start..], encoded);
                keep_scans(&again, encoded);
                return;
            }
            let none_read = tried > 0 && reads.iter().all(Option::is_none);
            if none_read && (tried > 1 || !read_any) {
                // Vision is down: what the guard accepted stays.
                for &i in batch.iter().chain(&pending[start..]).chain(&again) {
                    encoded[i].unread = true;
                }
                return;
            }
            read_any |= !none_read;
            let mut reads = reads.into_iter();
            let mut redo: Vec<(usize, Level, Vec<Rect>)> = Vec::new();
            for (&i, &had) in batch.iter().zip(&drawn) {
                let words = if had { reads.next().flatten() } else { None };
                let level = encoded[i].stored.level();
                let next = catch_unwind(AssertUnwindSafe(|| {
                    judge(
                        &job.expected[i],
                        words,
                        &params.bounds.reading,
                        &mut encoded[i],
                        &mut layered_read[i],
                        &mut repaired[i],
                    )
                }))
                .unwrap_or_else(|_| {
                    encoded[i].fallbacks.push(Fallback::Panicked(level));
                    Next::Scan
                });
                match next {
                    Next::Keep => {}
                    Next::Redo(to, repair) => redo.push((i, to, repair)),
                    Next::Scan => {
                        let e = &mut encoded[i];
                        *e = Encoded::original(
                            std::mem::take(&mut e.fallbacks),
                            job.received_bytes(i),
                            e.seconds,
                        );
                    }
                }
            }
            again.extend(encode_again(job, params, threads, redo, encoded));
        }
        pending = again;
    }
}

/// The pages `redo` of `encoded` that fell back after their reading
/// (each with the level and the places to repair), encoded again together
/// on `threads` threads, their fallbacks so far kept; the pages to read
/// again (those not left with the scan).
fn encode_again(
    job: &Job<'_>,
    params: &Params,
    threads: usize,
    redo: Vec<(usize, Level, Vec<Rect>)>,
    encoded: &mut [Encoded],
) -> Vec<usize> {
    let made = pool(
        redo.len(),
        threads,
        job.stop,
        &|k| {
            let (i, to, repair) = &redo[k];
            let scan = (job.scans[*i], job.received_bytes(*i));
            encode_repaired(scan, job.lines[*i], job.dpi, *to, repair, params)
        },
        &|k| Encoded::original(vec![Fallback::Stopped], job.received_bytes(redo[k].0), 0.0),
        &|k| {
            let (i, to, _) = &redo[k];
            Encoded::original(vec![Fallback::Panicked(*to)], job.received_bytes(*i), 0.0)
        },
    );
    let mut again = Vec::new();
    for ((i, _, _), mut e) in redo.into_iter().zip(made) {
        let mut fallbacks = std::mem::take(&mut encoded[i].fallbacks);
        fallbacks.append(&mut e.fallbacks);
        e.fallbacks = fallbacks;
        if e.stored.level() != Level::Original {
            again.push(i);
        }
        encoded[i] = e;
    }
    again
}

/// What becomes of a page after its reading ([`judge`]).
enum Next {
    /// Its picture stays.
    Keep,
    /// It is encoded again at this level, with these places (page pixels)
    /// made picture regions.
    Redo(Level, Vec<Rect>),
    /// It keeps the scan.
    Scan,
}

/// The reading check of one page's picture `e`: Vision's words on it
/// (`None` when it could not read it) against the scan's `expected`. A
/// picture that passes `bounds` stays, with its agreement; else its
/// fallback is pushed and the reading weighed ([`weigh_reading`]): a
/// layered page falls back once to layered with the misread words made
/// picture regions (`repaired` says it did), then to recompressed; a
/// recompressed page Vision cannot read keeps the scan.
fn judge(
    expected: &[verify::Expected],
    words: Option<Vec<verify::Word>>,
    bounds: &verify::Bounds,
    e: &mut Encoded,
    best: &mut Option<(Encoded, verify::Verdict)>,
    repaired: &mut bool,
) -> Next {
    let level = e.stored.level();
    let verdict = words.as_ref().map(|w| verify::verdict(expected, w));
    drop(words);
    if let Some(v) = &verdict
        && v.agreement.passes(bounds)
    {
        e.agreement = Some(v.agreement);
        return Next::Keep;
    }
    e.fallbacks.push(match &verdict {
        Some(v) => Fallback::Vision(level, v.agreement),
        None => Fallback::Unread(level),
    });
    // Once: the words read differently become picture regions; then
    // recompressed.
    let places = match &verdict {
        Some(v) if level == Level::Layered && !*repaired => misread_places(expected, &v.readings),
        _ => Vec::new(),
    };
    if let Some(kept) = weigh_reading(best, e, verdict) {
        *e = kept;
        return Next::Keep;
    }
    if level != Level::Layered {
        return Next::Scan;
    }
    *repaired = true;
    if places.is_empty() {
        Next::Redo(Level::Recompressed, Vec::new())
    } else {
        Next::Redo(Level::Layered, places)
    }
}

/// A page's picture `e` failed the reading check (`read` Vision's reading
/// of it, `None` when it could not read it; its fallback already pushed).
/// A layered picture read is kept in `best` when it reads better than the
/// one kept (fewest digit words read differently, then fewest words missed,
/// then fewest bytes); `None`: the page goes on to its repair or its
/// recompressed picture. A recompressed picture read is stored: the
/// layered picture kept when the recompressed one reads no word better
/// ([`Inconclusive::of`]: the disagreement is Vision's, not the inks'),
/// else the recompressed one ([`ReadsBetter`]); the reading check never
/// sends a page to the scan. `None` for a picture not read (the page goes
/// down a level).
fn weigh_reading(
    best: &mut Option<(Encoded, verify::Verdict)>,
    e: &mut Encoded,
    read: Option<verify::Verdict>,
) -> Option<Encoded> {
    let read = read?;
    match e.stored.level() {
        Level::Layered => {
            let rank = |v: &verify::Verdict, e: &Encoded| {
                (v.agreement.digits_changed, v.agreement.missed, e.bytes)
            };
            if best
                .as_ref()
                .is_none_or(|(k, b)| rank(&read, e) < rank(b, k))
            {
                *best = Some((e.clone(), read));
            }
            None
        }
        Level::Recompressed => {
            let layered = best.take();
            if let Some((kept, why)) = layered
                .as_ref()
                .and_then(|(kept, l)| Some((kept, Inconclusive::of(l, &read)?)))
            {
                return Some(Encoded {
                    fallbacks: std::mem::take(&mut e.fallbacks),
                    agreement: Some(why.layered),
                    inconclusive: Some(why),
                    seconds: e.seconds,
                    ..kept.clone()
                });
            }
            Some(Encoded {
                fallbacks: std::mem::take(&mut e.fallbacks),
                agreement: Some(read.agreement),
                reads_better: Some(ReadsBetter {
                    layered: layered.map(|(_, l)| l.agreement),
                    recompressed: read.agreement,
                }),
                ..e.clone()
            })
        }
        Level::Original => None,
    }
}

/// The boxes (page pixels) of the words of `expected` that do not read the
/// same (`readings`, one for each word).
fn misread_places(expected: &[verify::Expected], readings: &[verify::Reading]) -> Vec<Rect> {
    let to = |v: f64| -> usize {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let p = v.round().max(0.0) as usize;
        p
    };
    readings
        .iter()
        .zip(expected)
        .filter(|(r, _)| !r.is_same())
        .map(|(_, e)| Rect {
            x0: to(e.x),
            y0: to(e.y),
            x1: to(e.x + e.width),
            y1: to(e.y + e.height),
        })
        .filter(|r| r.x1 > r.x0 && r.y1 > r.y0)
        .collect()
}

/// The drawing files of the pages `which` of `encoded`, on up to `threads`
/// threads; `None` for a page that could not be drawn.
fn draw_files(which: &[usize], encoded: &[Encoded], threads: usize) -> Vec<Option<Vec<u8>>> {
    pool(
        which.len(),
        threads,
        None,
        &|n| drawing_file(&encoded[which[n]].stored).ok().flatten(),
        &|_| None,
        &|_| None,
    )
}

#[cfg(test)]
mod tests;
