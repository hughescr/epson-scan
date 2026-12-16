//! Page orientation: every page is brought upright before it is read.
//!
//! A page has one coordinate space, the **upright pixel buffer**: the
//! stored pixels with the file's EXIF orientation tag applied
//! ([`Orientation`], all eight values, mirrored ones included), turned by
//! the multiple of 90° that detection found. Vision's boxes, the layout, the
//! readers' crops and their masks, the whole-page images sent to page
//! readers, the tiebreaker's pictures and the PDF page all use it.
//!
//! The turn travels with the page's bytes: a page that is turned gets a
//! copy of its JPEG whose orientation tag says the composite orientation
//! ([`exif::retag`]; the entropy-coded pixels are untouched). Everything that
//! decodes a page applies that tag: `ImageIO` and Vision read it, the crop
//! decoder ([`crate::imageio::DecodedImage::decode`]) turns its pixel buffer
//! by it ([`Orientation::display`], an exact permutation of the pixels), and
//! the PDF writer draws the embedded JPEG through the matching matrix
//! ([`Orientation::pdf_matrix`]). A page that is not turned keeps its bytes.
//!
//! # Detection
//!
//! Vision's accurate recognizer reads text at any of the four right angles
//! and reports each line's corners in the order of the text itself
//! (top-left, top-right, bottom-right, bottom-left of the text). So the one
//! recognition pass every page gets anyway says which way each line runs
//! ([`detect()`]): the direction of its top and bottom edges, to the nearest
//! right angle when it is within [`MAX_TILT_DEG`] of one. The page's answer
//! is the direction of most of its text, weighed by characters, and its
//! confidence is that direction's share of all the page's characters (lines
//! too tilted to say count against it). An upright page therefore costs
//! nothing more than its usual pass: the statistics are a loop over its
//! lines.
//!
//! A page is turned only when that direction is not upright, at least
//! [`MIN_CHARACTERS`] characters run that way, and the confidence is at least
//! [`MIN_CONFIDENCE`]: a wrong turn is worse than none, so a page with
//! little text, text at many angles (a map, a diagram) or mixed directions
//! (a landscape table on a portrait page) without a clear majority is left
//! as scanned, and its summary says so. Rotated margin stamps on an
//! otherwise upright page do not move it.
//!
//! Vision sometimes finds no text at all on a page that is upside down (a
//! dense table of short cells, measured), rather than reading it reversed.
//! A page whose first pass has fewer than [`MIN_CHARACTERS`] characters is
//! therefore recognised once more turned by 180° ([`recognize_upright`]);
//! this second pass happens only on such pages.
//!
//! A turned page is recognised again, upright, from its turned copy, rather
//! than keeping the first pass's text with its geometry turned. That second
//! reading must itself find the page upright, or the turn is dropped
//! ([`Action::Unconfirmed`]).
//!
//! Small skew is not corrected here; lines tilted by more than
//! [`MAX_TILT_DEG`] from every right angle say nothing about the turn.

pub mod detect;
pub mod exif;

use std::fmt;
use std::sync::Arc;

use crate::imageio::ImageHeader;
use crate::vision::{self, VisionError};

pub use detect::{Detection, MAX_TILT_DEG, MIN_CHARACTERS, MIN_CONFIDENCE, detect};

/// An EXIF orientation: how the stored pixels are shown. The value is the
/// tag's (1 to 8); each names the transform from the stored image to the
/// image as shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Orientation {
    /// 1: shown as stored.
    #[default]
    Up,
    /// 2: mirrored left to right.
    UpMirrored,
    /// 3: turned by 180°.
    Down,
    /// 4: mirrored top to bottom.
    DownMirrored,
    /// 5: transposed (mirrored left to right, then turned 270° clockwise).
    LeftMirrored,
    /// 6: turned 90° clockwise.
    Right,
    /// 7: transversed (mirrored left to right, then turned 90° clockwise).
    RightMirrored,
    /// 8: turned 270° clockwise (90° counter-clockwise).
    Left,
}

/// A clockwise turn by a multiple of 90°.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Turn {
    /// No turn.
    #[default]
    None,
    /// 90° clockwise.
    Cw90,
    /// 180°.
    Cw180,
    /// 270° clockwise (90° counter-clockwise).
    Cw270,
}

impl Turn {
    /// The four turns, from none.
    pub const ALL: [Turn; 4] = [Turn::None, Turn::Cw90, Turn::Cw180, Turn::Cw270];

    /// The turn in degrees clockwise: 0, 90, 180 or 270.
    #[must_use]
    pub fn degrees(self) -> u16 {
        match self {
            Self::None => 0,
            Self::Cw90 => 90,
            Self::Cw180 => 180,
            Self::Cw270 => 270,
        }
    }

    /// The turn of `degrees` clockwise (0, 90, 180 or 270), if it is one.
    #[must_use]
    pub fn from_degrees(degrees: u16) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.degrees() == degrees)
    }

    /// This turn followed by `then`.
    #[must_use]
    pub fn then(self, then: Turn) -> Turn {
        Self::ALL[(self.quarters() + then.quarters()) % 4]
    }

    /// The turn that undoes this one.
    #[must_use]
    pub fn inverse(self) -> Turn {
        Self::ALL[(4 - self.quarters()) % 4]
    }

    fn quarters(self) -> usize {
        usize::from(self.degrees() / 90)
    }

    /// The orientation that shows stored pixels turned by this much.
    #[must_use]
    pub fn orientation(self) -> Orientation {
        match self {
            Self::None => Orientation::Up,
            Self::Cw90 => Orientation::Right,
            Self::Cw180 => Orientation::Down,
            Self::Cw270 => Orientation::Left,
        }
    }
}

impl fmt::Display for Turn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}°", self.degrees())
    }
}

/// An orientation as an integer matrix acting on column vectors `(x, y)`
/// with y growing downwards: shown = M · stored.
type Matrix = [[i8; 2]; 2];

impl Orientation {
    /// All eight, in tag order.
    pub const ALL: [Orientation; 8] = [
        Orientation::Up,
        Orientation::UpMirrored,
        Orientation::Down,
        Orientation::DownMirrored,
        Orientation::LeftMirrored,
        Orientation::Right,
        Orientation::RightMirrored,
        Orientation::Left,
    ];

    /// The orientation of EXIF tag value `tag`, if it is one (1 to 8).
    #[must_use]
    pub fn from_tag(tag: u32) -> Option<Self> {
        let index = usize::try_from(tag.checked_sub(1)?).ok()?;
        Self::ALL.get(index).copied()
    }

    /// The EXIF tag value, 1 to 8.
    #[must_use]
    pub fn tag(self) -> u16 {
        match self {
            Self::Up => 1,
            Self::UpMirrored => 2,
            Self::Down => 3,
            Self::DownMirrored => 4,
            Self::LeftMirrored => 5,
            Self::Right => 6,
            Self::RightMirrored => 7,
            Self::Left => 8,
        }
    }

    /// Whether the image is shown as stored.
    #[must_use]
    pub fn is_up(self) -> bool {
        self == Self::Up
    }

    /// Whether the shown image is the stored one with width and height
    /// exchanged (tags 5 to 8).
    #[must_use]
    pub fn swaps_axes(self) -> bool {
        matches!(
            self,
            Self::LeftMirrored | Self::Right | Self::RightMirrored | Self::Left
        )
    }

    /// The size of the shown image for a stored image of `width` x `height`.
    #[must_use]
    pub fn shown_size(self, width: u32, height: u32) -> (u32, u32) {
        if self.swaps_axes() {
            (height, width)
        } else {
            (width, height)
        }
    }

    fn matrix(self) -> Matrix {
        match self {
            Self::Up => [[1, 0], [0, 1]],
            Self::UpMirrored => [[-1, 0], [0, 1]],
            Self::Down => [[-1, 0], [0, -1]],
            Self::DownMirrored => [[1, 0], [0, -1]],
            Self::LeftMirrored => [[0, 1], [1, 0]],
            Self::Right => [[0, -1], [1, 0]],
            Self::RightMirrored => [[0, -1], [-1, 0]],
            Self::Left => [[0, 1], [-1, 0]],
        }
    }

    fn from_matrix(m: Matrix) -> Self {
        Self::ALL
            .into_iter()
            .find(|o| o.matrix() == m)
            .unwrap_or_default()
    }

    /// The orientation that shows the stored pixels as this one does, then
    /// turns the shown image by `turn` clockwise.
    #[must_use]
    pub fn then(self, turn: Turn) -> Self {
        let (a, b) = (turn.orientation().matrix(), self.matrix());
        let mut m = [[0_i8; 2]; 2];
        for (i, row) in m.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = a[i][0] * b[0][j] + a[i][1] * b[1][j];
            }
        }
        Self::from_matrix(m)
    }

    /// How a stored image of `width` x `height` is read to show it: for the
    /// pixel at column `x`, row `y` of the shown image, the stored pixel's
    /// column and row. Coordinates must be inside the shown image.
    #[must_use]
    pub fn stored_pixel(self, x: u32, y: u32, width: u32, height: u32) -> (u32, u32) {
        let (swap, flip_x, flip_y) = self.reading();
        let (u, v) = if swap { (y, x) } else { (x, y) };
        (
            if flip_x { width - 1 - u } else { u },
            if flip_y { height - 1 - v } else { v },
        )
    }

    /// How the shown image reads the stored one: (rows and columns
    /// exchanged, stored columns reversed, stored rows reversed).
    fn reading(self) -> (bool, bool, bool) {
        match self {
            Self::Up => (false, false, false),
            Self::UpMirrored => (false, true, false),
            Self::Down => (false, true, true),
            Self::DownMirrored => (false, false, true),
            Self::LeftMirrored => (true, false, false),
            Self::Right => (true, false, true),
            Self::RightMirrored => (true, true, true),
            Self::Left => (true, true, false),
        }
    }

    /// The shown image of `stored`, a buffer of `width` x `height` pixels of
    /// `C` bytes each, row by row from the top: an exact permutation of the
    /// pixels, nothing resampled. `None` if the buffer's length is not
    /// `width * height` pixels or a side is 0.
    #[must_use]
    pub fn display<const C: usize>(
        self,
        stored: &[[u8; C]],
        width: usize,
        height: usize,
    ) -> Option<Vec<[u8; C]>> {
        if width == 0 || height == 0 || width.checked_mul(height)? != stored.len() {
            return None;
        }
        let mut shown = vec![[0_u8; C]; stored.len()];
        self.display_into(stored, width, height, &mut shown);
        Some(shown)
    }

    /// [`display`](Self::display) into `shown`, which holds exactly as many
    /// pixels as `stored` (`width * height`; the caller checks).
    pub fn display_into<const C: usize>(
        self,
        stored: &[[u8; C]],
        width: usize,
        height: usize,
        shown: &mut [[u8; C]],
    ) {
        /// Side of the square tiles a transposing copy walks, in pixels: a
        /// tile's rows of both buffers stay in the cache.
        const TILE: usize = 64;
        debug_assert_eq!(stored.len(), width * height);
        debug_assert_eq!(shown.len(), stored.len());
        let (swap, flip_x, flip_y) = self.reading();
        if !swap {
            for (y, row) in shown.chunks_exact_mut(width).enumerate() {
                let sy = if flip_y { height - 1 - y } else { y };
                let src = &stored[sy * width..(sy + 1) * width];
                if flip_x {
                    for (out, pixel) in row.iter_mut().zip(src.iter().rev()) {
                        *out = *pixel;
                    }
                } else {
                    row.copy_from_slice(src);
                }
            }
            return;
        }
        // The shown image is `height` wide and `width` tall: shown (X, Y)
        // reads stored column u = Y (or its mirror) and row v = X (or its
        // mirror). Walk the stored image tile by tile and scatter.
        let shown_width = height;
        for ty in (0..height).step_by(TILE) {
            for tx in (0..width).step_by(TILE) {
                for sy in ty..(ty + TILE).min(height) {
                    let x = if flip_y { height - 1 - sy } else { sy };
                    let row = &stored[sy * width..(sy + 1) * width];
                    for (sx, pixel) in row.iter().enumerate().take((tx + TILE).min(width)).skip(tx)
                    {
                        let y = if flip_x { width - 1 - sx } else { sx };
                        shown[y * shown_width + x] = *pixel;
                    }
                }
            }
        }
    }

    /// The PDF transformation matrix `[a b c d e f]` that draws an image
    /// `XObject` (the stored pixels, unit square) on a page of
    /// `width_pt` x `height_pt` (the shown image's size) as this orientation
    /// shows it.
    #[must_use]
    pub fn pdf_matrix(self, width_pt: f64, height_pt: f64) -> [f64; 6] {
        let (w, h) = (width_pt, height_pt);
        match self {
            Self::Up => [w, 0.0, 0.0, h, 0.0, 0.0],
            Self::UpMirrored => [-w, 0.0, 0.0, h, w, 0.0],
            Self::Down => [-w, 0.0, 0.0, -h, w, h],
            Self::DownMirrored => [w, 0.0, 0.0, -h, 0.0, h],
            Self::LeftMirrored => [0.0, -h, -w, 0.0, w, h],
            Self::Right => [0.0, -h, w, 0.0, 0.0, h],
            Self::RightMirrored => [0.0, h, w, 0.0, 0.0, 0.0],
            Self::Left => [0.0, h, -w, 0.0, w, 0.0],
        }
    }
}

impl fmt::Display for Orientation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.tag())
    }
}

/// What to do about a page's orientation (`--orientation`, config key
/// `orientation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Setting {
    /// Detect the orientation and turn the page upright when detection is
    /// confident (the default).
    #[default]
    Auto,
    /// Leave every page as scanned. The file's orientation tag is still
    /// applied, so there is one coordinate space.
    Off,
    /// Turn every page by this much (for testing). Detection still runs on
    /// the first reading and is reported, but does not decide. A forced 0°
    /// leaves every page as scanned, as [`Setting::Off`] does, and is
    /// counted with it.
    Force(Turn),
}

impl Setting {
    /// Parse `auto`, `off`, or a forced turn `0`, `90`, `180`, `270`.
    ///
    /// # Errors
    /// A message naming the accepted values.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "auto" => Ok(Self::Auto),
            "off" => Ok(Self::Off),
            other => other
                .parse::<u16>()
                .ok()
                .and_then(Turn::from_degrees)
                .map(Self::Force)
                .ok_or_else(|| format!("orientation {other:?}: use auto, off, 0, 90, 180 or 270")),
        }
    }
}

impl fmt::Display for Setting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Off => f.write_str("off"),
            Self::Force(turn) => write!(f, "{}", turn.degrees()),
        }
    }
}

/// What was done about one page's orientation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Action {
    /// Detection found the page upright.
    #[default]
    Upright,
    /// The page was turned upright.
    Turned,
    /// Left as scanned: too little text to tell.
    LittleText,
    /// Left as scanned: no direction has a clear majority of the text.
    Unclear,
    /// Left as scanned: orientation handling is off.
    Off,
    /// Turned by the forced setting, without detection.
    Forced,
    /// Left as scanned: the turned copy of the page could not be made or read.
    Failed,
    /// Left as scanned: the page turned as detected did not read upright
    /// (its text did not then run left to right with a clear majority).
    Unconfirmed,
}

impl Action {
    /// Whether the page was left as scanned although it might not be
    /// upright (detection could not tell, or turning failed).
    #[must_use]
    pub fn is_uncertain(self) -> bool {
        matches!(
            self,
            Self::LittleText | Self::Unclear | Self::Failed | Self::Unconfirmed
        )
    }
}

/// One page's orientation: what its file says, what detection found and
/// what was done.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PageOrientation {
    /// The orientation tag of the page's file (1 when it has none).
    pub stored: Orientation,
    /// The turn applied on top of the file's tag.
    pub turn: Turn,
    /// What detection found on the first pass (`None` with the setting off
    /// or when Vision failed on the page).
    pub detected: Option<Detection>,
    /// Whether the page was recognised a second time turned by 180° because
    /// its first pass had too little text.
    pub probed: bool,
    /// What was done.
    pub action: Action,
}

impl PageOrientation {
    /// The orientation the page was read in: the file's tag, then the turn.
    #[must_use]
    pub fn applied(&self) -> Orientation {
        self.stored.then(self.turn)
    }
}

/// Safe to print anywhere: no text of the page.
impl fmt::Display for PageOrientation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.action {
            Action::Upright => f.write_str("upright")?,
            Action::Turned => write!(f, "turned {} clockwise", self.turn)?,
            Action::LittleText => f.write_str("left as scanned: too little text to tell")?,
            Action::Unclear => f.write_str("left as scanned: no clear text direction")?,
            Action::Off => f.write_str("left as scanned (orientation off)")?,
            Action::Forced if self.turn == Turn::None => {
                f.write_str("left as scanned (forced 0°)")?;
            }
            Action::Forced => write!(f, "turned {} clockwise (forced)", self.turn)?,
            Action::Failed => f.write_str("left as scanned: the turned page could not be made")?,
            Action::Unconfirmed => {
                f.write_str("left as scanned: turned as detected, it did not read upright")?;
            }
        }
        if let Some(d) = &self.detected {
            write!(
                f,
                "; detected {} turn, confidence {:.2}, {} characters",
                d.turn, d.confidence, d.characters
            )?;
        }
        if self.probed {
            f.write_str("; read again turned 180°")?;
        }
        if !self.stored.is_up() {
            write!(f, "; file orientation tag {}", self.stored)?;
        }
        Ok(())
    }
}

/// Orientation counts over a run's pages, for the run summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Pages found upright.
    pub upright: usize,
    /// Pages turned upright (detected or forced).
    pub turned: usize,
    /// Pages left as scanned because detection could not tell or the turn
    /// failed.
    pub uncertain: usize,
    /// Pages left as scanned with orientation off (or forced to 0°).
    pub off: usize,
    /// Pages whose file carried an orientation tag other than 1.
    pub tagged: usize,
}

impl Counts {
    /// The counts of `pages`.
    #[must_use]
    pub fn of<'a>(pages: impl IntoIterator<Item = &'a PageOrientation>) -> Self {
        let mut counts = Self::default();
        for page in pages {
            match page.action {
                Action::Upright => counts.upright += 1,
                Action::Forced if page.turn == Turn::None => counts.off += 1,
                Action::Turned | Action::Forced => counts.turned += 1,
                Action::LittleText | Action::Unclear | Action::Failed | Action::Unconfirmed => {
                    counts.uncertain += 1;
                }
                Action::Off => counts.off += 1,
            }
            if !page.stored.is_up() {
                counts.tagged += 1;
            }
        }
        counts
    }
}

impl fmt::Display for Counts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "orientation: {} upright, {} turned, {} left as scanned (uncertain)",
            self.upright, self.turned, self.uncertain
        )?;
        if self.off > 0 {
            write!(f, ", {} left as scanned (off)", self.off)?;
        }
        if self.tagged > 0 {
            write!(f, "; {} with a file orientation tag", self.tagged)?;
        }
        Ok(())
    }
}

/// The pages of a run as Vision read them, upright, with what was done to
/// each one's orientation and the turned copies of the pages that were
/// turned. Made by [`recognize_upright`]; a plain list of Vision results
/// converts into one whose pages were all left as their files show them
/// (tests pass hand-built pages that way).
#[derive(Debug, Default)]
pub struct Recognition {
    /// One Vision result per page, in order.
    pub pages: Vec<Result<vision::Page, VisionError>>,
    /// One entry per page, in order (empty: every page as its file shows it).
    pub orientations: Vec<PageOrientation>,
    /// The bytes of each page that was turned: its JPEG with the
    /// orientation tag of [`PageOrientation::applied`] ([`exif::retag`]);
    /// `None` for a page that keeps its own bytes. Empty: none was turned.
    /// Shared, so the caller can keep them for the steps after the page
    /// pipeline (the tiebreaker, the PDF) without a copy.
    pub turned: Vec<Option<Arc<Vec<u8>>>>,
}

impl From<Vec<Result<vision::Page, VisionError>>> for Recognition {
    fn from(pages: Vec<Result<vision::Page, VisionError>>) -> Self {
        Self {
            pages,
            orientations: Vec::new(),
            turned: Vec::new(),
        }
    }
}

impl Recognition {
    /// The orientation entry of `page` (the default, upright as the file
    /// shows it, if there is none).
    #[must_use]
    pub fn orientation(&self, page: usize) -> PageOrientation {
        self.orientations.get(page).copied().unwrap_or_default()
    }

    /// The bytes the rest of the run decodes for `page`: its turned copy, or
    /// `original`.
    #[must_use]
    pub fn bytes<'s>(&'s self, page: usize, original: &'s [u8]) -> &'s [u8] {
        match self.turned.get(page) {
            Some(Some(bytes)) => bytes.as_slice(),
            _ => original,
        }
    }
}

/// The file's orientation tag of `image` as `ImageIO` reads it (`Up` when
/// it has none or the header cannot be read).
#[must_use]
pub fn stored_orientation(image: &[u8]) -> Orientation {
    ImageHeader::read(image)
        .ok()
        .and_then(|h| h.orientation)
        .and_then(Orientation::from_tag)
        .unwrap_or_default()
}

/// `image` with orientation `to`, checked by reading it back through
/// `ImageIO` (the reader Vision and the decoder use): `None` if the copy
/// cannot be made or does not read back as `to`.
#[must_use]
pub fn turned_copy(image: &[u8], to: Orientation) -> Option<Vec<u8>> {
    let bytes = exif::retag(image, to)?;
    let header = ImageHeader::read(&bytes).ok()?;
    let read_back = header.orientation.and_then(Orientation::from_tag);
    // The PDF writer reads the tag with [`exif::read`]: both must agree.
    (read_back.unwrap_or_default() == to && exif::read(&bytes) == Some(to.tag())).then_some(bytes)
}

/// Run `recognize` (one Vision result per image, in order; Vision applies
/// each file's orientation tag) on every page and bring each page upright
/// as `setting` says:
///
/// 1. One pass over all pages. With the setting [`Setting::Off`] that is
///    all: every page is left as its file shows it.
/// 2. With [`Setting::Auto`], [`detect()`] on each page's result. A page with
///    fewer than [`MIN_CHARACTERS`] characters is recognised again turned by
///    180° (one more pass over those pages only), and that pass decides if it
///    has enough text.
/// 3. Each page to turn ([`Setting::Force`]: every page, unless the forced
///    turn is 0°) gets a turned copy of its bytes ([`turned_copy`]), and is
///    recognised again from its copy, upright (one more pass over those pages
///    only; a page the probe turned keeps the probe's reading); a page whose
///    copy cannot be made is left as scanned ([`Action::Failed`]).
/// 4. A detected turn stands only if [`detect()`] finds the turned page's
///    reading upright; otherwise the page keeps its first reading and its
///    bytes, as scanned ([`Action::Unconfirmed`], or [`Action::Failed`] if
///    the second reading failed). Vision guesses a page's orientation from
///    the text it finds first: on a page of tiny print with one turned
///    block of larger print it can read only the block, and the page then
///    looks turned.
#[must_use]
pub fn recognize_upright(
    images: &[Vec<u8>],
    setting: Setting,
    recognize: &Recognize,
) -> Recognition {
    let mut out = Recognition {
        pages: recognize(images),
        orientations: images
            .iter()
            .map(|image| PageOrientation {
                stored: stored_orientation(image),
                ..PageOrientation::default()
            })
            .collect(),
        turned: vec![None; images.len()],
    };
    if out.pages.len() != images.len() {
        // The caller reports the wrong count; nothing to orient.
        return out;
    }
    let mut wanted: Vec<(usize, Turn)> = Vec::new();
    match setting {
        Setting::Off => {
            for o in &mut out.orientations {
                o.action = Action::Off;
            }
        }
        Setting::Force(turn) => {
            for (page, o) in out.orientations.iter_mut().enumerate() {
                o.detected = out.pages[page].as_ref().ok().map(detect);
                o.action = Action::Forced;
                // A first read that Vision did not answer in time fails the
                // page whatever a turned read would give (its reader may
                // still be stuck, see `vision::watch`).
                let timed_out = out.pages[page].as_ref().is_err_and(VisionError::is_timeout);
                if turn != Turn::None && !timed_out {
                    wanted.push((page, turn));
                }
            }
        }
        Setting::Auto => {
            let mut probe: Vec<usize> = Vec::new();
            for (page, o) in out.orientations.iter_mut().enumerate() {
                let Ok(read) = &out.pages[page] else { continue };
                let found = detect(read);
                o.detected = Some(found);
                o.action = found.action();
                if o.action == Action::LittleText {
                    probe.push(page);
                } else if o.action == Action::Turned {
                    wanted.push((page, found.turn));
                }
            }
            probe_upside_down(images, &probe, recognize, &mut out);
        }
    }
    // The pages to turn: their copies, then one pass over those that need
    // reading again.
    let mut again: Vec<usize> = Vec::new();
    let mut copies: Vec<Vec<u8>> = Vec::new();
    for (page, turn) in wanted {
        let o = &mut out.orientations[page];
        match turned_copy(&images[page], o.stored.then(turn)) {
            Some(bytes) => {
                o.turn = turn;
                again.push(page);
                copies.push(bytes);
            }
            None => o.action = Action::Failed,
        }
    }
    if !again.is_empty() {
        let read = recognize(&copies);
        let mut read = read.into_iter();
        for (page, bytes) in again.into_iter().zip(copies) {
            let result = read
                .next()
                .unwrap_or_else(|| Err(VisionError::Request("no result".to_owned())));
            let o = &mut out.orientations[page];
            // A detected turn stands only if the turned page reads upright;
            // otherwise the page keeps its first reading, as scanned. A
            // turned page that cannot be read (detected or forced) keeps its
            // first reading too; one that Vision did not answer for in time
            // fails: its reader may still be stuck (see `vision::watch`).
            match &result {
                Err(e) if e.is_timeout() => {
                    o.action = Action::Failed;
                    o.turn = Turn::None;
                    out.pages[page] = Err(e.clone().as_read(vision::ReadKind::TurnedPage));
                    continue;
                }
                Err(_) => {
                    o.action = Action::Failed;
                    o.turn = Turn::None;
                    continue;
                }
                Ok(turned)
                    if o.action == Action::Turned && detect(turned).action() != Action::Upright =>
                {
                    o.action = Action::Unconfirmed;
                    o.turn = Turn::None;
                    continue;
                }
                Ok(_) => {}
            }
            out.pages[page] = result;
            out.turned[page] = Some(Arc::new(bytes));
        }
    }
    out
}

/// A Vision pass: one result per image, in order.
pub type Recognize<'r> = dyn Fn(&[Vec<u8>]) -> Vec<Result<vision::Page, VisionError>> + 'r;

/// The second look at the pages with too little text (`probe`): each is
/// recognised turned by 180°, and if that reading has enough text in a
/// clear direction, it decides: upright text there means the page is upside
/// down, so it is turned by 180° and keeps the probe's reading and bytes;
/// upside-down text there means the page was upright after all. A probe
/// whose text runs sideways is not followed: the first pass reads sideways
/// text and did not see it.
fn probe_upside_down(
    images: &[Vec<u8>],
    probe: &[usize],
    recognize: &Recognize,
    out: &mut Recognition,
) {
    let mut asked: Vec<usize> = Vec::new();
    let mut copies: Vec<Vec<u8>> = Vec::new();
    for &page in probe {
        let to = out.orientations[page].stored.then(Turn::Cw180);
        if let Some(bytes) = turned_copy(&images[page], to) {
            asked.push(page);
            copies.push(bytes);
        }
    }
    if asked.is_empty() {
        return;
    }
    let read = recognize(&copies);
    for ((page, bytes), result) in asked.into_iter().zip(copies).zip(read) {
        let o = &mut out.orientations[page];
        o.probed = true;
        // A probe that Vision did not answer in time fails the page: its
        // reader may still be stuck (see `vision::watch`).
        if let Err(e) = &result
            && e.is_timeout()
        {
            out.pages[page] = Err(e.clone().as_read(vision::ReadKind::UpsideDownProbe));
            continue;
        }
        let Ok(flipped) = &result else { continue };
        let found = detect(flipped);
        // The probe's own turn, on top of the 180° it was read at.
        if matches!(found.action(), Action::Turned | Action::Upright) {
            match Turn::Cw180.then(found.turn) {
                Turn::None => o.action = Action::Upright,
                Turn::Cw180 => {
                    o.action = Action::Turned;
                    o.turn = Turn::Cw180;
                    o.detected = Some(Detection {
                        turn: Turn::Cw180,
                        ..found
                    });
                    out.pages[page] = result;
                    out.turned[page] = Some(Arc::new(bytes));
                }
                Turn::Cw90 | Turn::Cw270 => {}
            }
        }
    }
}

#[cfg(test)]
mod tests;
