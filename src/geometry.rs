//! Place a scanned sheet on an exact page: "contain the paper" (issue #4,
//! "scand finds, straightens and crops the sheet itself"). The rule; the
//! job's step that runs it on every sheet with `page_geometry` `mac` (the
//! default) is [`crate::pipeline::place`]. `examples/page_geometry.rs` runs
//! it on a folder of scanned sides for a person to inspect.
//!
//! With the scanner's own deskew and crop off, every side arrives as the
//! scanner's fixed **frame** (8.5 in wide, 11 or 14 in long): the sheet, the
//! **backing** (the dark plate the sensor sees where there is no paper) and
//! sometimes rows of near-white **padding** at the end.
//!
//! # The rule
//!
//! The page is a container the paper is placed into, never a knife. One
//! map per face: a rotation by the sheet's angle, one uniform scale no
//! greater than 1 and a shift. The map is chosen so that every pixel either
//! face shows that is not positively the backing lands inside the page;
//! every doubt keeps more. Ink, stamps, ticks, ruled lines, signatures and
//! pencil are never backing, whatever their place on the frame.
//!
//! # The steps ([`plan_sheet`], both faces together, on the source frames)
//!
//! 1. **Backing.** A pixel is positively backing only if it has the
//!    backing's colour (brightness 28 to 187 with its blue-green tint) and
//!    no brightness step over [`BACKING_SMOOTH`] within its 3 x 3
//!    neighbourhood, or, at brightness 80 to 140 and only faintly tinted
//!    (red from 1 under to 2 over green, where the backing's is 2 to 22
//!    under), no step over [`FAINT_TINT_SMOOTH`]. Everything else is
//!    **content**: paper, print, the paper's blurred edge, dirt, a mark in
//!    the backing's own colour where it meets anything else.
//! 2. **Padding.** One sensor appends up to about 14 rows of near-white
//!    padding at the frame's end. The rows at the end every pixel of which
//!    has brightness at least [`PADDING_LUMA`] (at most [`PADDING_ROWS`];
//!    the first row from the end with a darker pixel ends them) are
//!    padding, except where the other face shows content at the mirrored
//!    place: paper is about 238, so such a pixel is lighter than paper and
//!    cannot be a visible mark. Padding is left out of the containment,
//!    the angle, the size class and the check, and counted
//!    ([`FacePlan::padding_rows`]); it is never removed or painted, and
//!    renders as it is wherever it lands on the page. (No real scan showed
//!    such rows at the frame's start, so only the end is tested.)
//!    **Transition.** In the [`TRANSITION_ROWS`] rows just above a face's
//!    padding the backing blends into it (brightness 90 to 255 on real
//!    sides). A pixel there that is not positively backing at its row's
//!    ends is a transition pixel if its column is (so at the row's ends)
//!    in the row just above those rows, and the other face shows nothing
//!    (only its backing or padding) at the mirrored place. Transition
//!    pixels are left out of the containment and the check and counted
//!    ([`FacePlan::transition_pixels`]); like the padding, they are never
//!    removed or painted. Under paper, or under anything else that is not
//!    backing, every pixel of those rows stays content.
//! 3. **Observe the paper.** Along every row from both sides and every
//!    column from both ends, outside the padding, the first run of
//!    [`PAPER_RUN`] pixels at least [`PAPER_BRIGHT`] in brightness: the
//!    backing never reaches it (its brightest measured strip is 168), so
//!    such a run is certainly paper. These runs serve the angle and the size
//!    class only.
//! 4. **One angle** for the sheet, from the long side edges of both faces
//!    (the back is mirrored, so its angles mirror): a median-slope fit of
//!    the run depths in short bins of rows, per edge and face. A reading
//!    counts only where the strip between the frame's border and the run
//!    is positively backing to within [`EDGE_PX`] of the run (so a slope
//!    of print alone gives no angle), and not where the other face shows
//!    paper further out. The same physical edge seen by both faces must
//!    agree within [`FACE_AGREEMENT_DEG`]; the edge with more support wins.
//!    No usable edge, or a tilt under [`MIN_TILT_DEG`], gives 0. Readings
//!    are kept up to 150 pixels (at 300 dpi) deep: a narrow document
//!    further than that from both frame edges gives no angle.
//! 5. **Size class**, separate from placement: the paper's measured width
//!    (the 90th percentile of the rows' spans between their runs) and
//!    length (the median span of the columns of the frame's middle half),
//!    the larger of the two faces', within [`SIZE_TOLERANCE_MM`] of
//!    Letter, A4 or Legal ([`StandardSize`]); otherwise none. A caller may
//!    name the class instead. A frame longer than the class by more than
//!    [`SIZE_TOLERANCE_MM`] (a Letter sheet in a 14 in window) gets no
//!    class: the natural page keeps the whole frame, and an empty tail is
//!    for a later stage to drop.
//! 6. **Contain.** For every row of each face outside the padding, the
//!    outer corners of its first and last content pixel (not a transition
//!    pixel), turned by the angle, must lie inside the exact standard
//!    page: the smallest uniform reduction (never an enlargement) and a
//!    shift that achieve it, the page centred on them.
//! 7. **Check (a veto).** Every frame pixel outside the padding and the
//!    transition whose centre lands outside the page: one paper-bright
//!    pixel, or
//!    [`CHECK_WINDOW_COUNT`] content pixels within any [`CHECK_WINDOW_PX`]
//!    stretch along a page border (a sliding window, at any depth), fails.
//!    By step 6 this should never happen; on failure the page contains the
//!    whole frame instead (the four frame corners of each face).
//! 8. A containment that needs a reduction below [`MIN_SCALE`], or no size
//!    class, gives the **natural** page: the whole frame turned by the
//!    angle at life size.
//! 9. **Output**: one affine map per face, source to page ([`FacePlan`]).
//!    [`render`] resamples once with Accelerate's affine warp (or copies
//!    exactly when the map is a whole-pixel shift); the same matrix can
//!    place the scanner's untouched JPEG in a PDF. Page pixels with no
//!    source pixel are filled with the paper's colour; nothing else is
//!    painted. [`FaceMask`] marks, for analysis only (a blank check,
//!    readers), the pixels positively backing on this face at either end
//!    of their row where the other face is backing too (a transition pixel
//!    is not). The ends of columns are not read: print hanging from a
//!    strip of backing-coloured print at the page's top or bottom (a tab,
//!    a heading bar) would join the backing there and be masked.
//!
//! # The guarantee
//!
//! Every frame pixel of either face that is not positively backing, not
//! padding and not a transition pixel lies between its row's first and
//! last such pixel, so inside the convex hull of the contained points, so
//! its centre lands inside the page. A pixel lighter than paper at the
//! frame's end (padding) may land outside, and so may a pixel in the few
//! rows above it below a column of backing where the other face shows
//! nothing (the transition); nothing else can. A plan is tied to the
//! frames it was made from: [`render`] refuses another image of the same
//! size ([`GeometryError::FrameMismatch`]) and a plan whose page or maps
//! are not usable.
//!
//! # Measured (`examples/page_geometry.rs`, 2026-12-15)
//!
//! 50 real Letter sides at 300 dpi (ten flat sheets at quality 50, fifteen
//! folded in three sets) and 20 at 200 dpi: every side an exact Letter page
//! containing everything it shows, no fallback, no paper-bright or content
//! pixel outside the page. Reduction, median / 90th percentile / worst:
//!
//! | Set | Sides | Reduction % |
//! |---|---|---|
//! | flat (quality 50) | 20 | 0.31 / 0.62 / 0.79 |
//! | folded A | 10 | 0.78 / 1.91 / 1.91 |
//! | folded B | 10 | 0.28 / 0.80 / 0.80 |
//! | folded C | 10 | 0.70 / 3.78 / 3.78 |
//!
//! None at 200 dpi, whose tilts all measure under [`MIN_TILT_DEG`]. Eight
//! folded sides (four sheets) are reduced by more than 1 % (1.02 to
//! 3.78 %): on three sheets the front's last frame rows are near-white but
//! not padding (a pixel darker than [`PADDING_LUMA`] in each), so they have
//! no transition and their corner binds the width with the paper's edge at
//! the frame's border; on the fourth the length binds on such a row under
//! the paper. About 4 to 16 ms to plan a sheet and 14 to 17 ms (median by
//! set) to render a side.
//!
//! # Coordinates
//!
//! Pixels, origin at the frame's top-left corner, x to the right, y down;
//! pixel `(i, j)` covers `[i, i + 1) x [j, j + 1)`, its centre is
//! `(i + 0.5, j + 0.5)`. The page uses the same convention. An angle is the
//! paper's rotation in the front's frame in degrees, positive clockwise on
//! the screen: the paper's right-pointing axis is `(cos a, sin a)`. The
//! back's frame is the front's mirrored left to right (`x -> width - x`);
//! its page is the front's page mirrored back, so it is read as printed.
//!
//! # Constants and their sources
//!
//! | Constant | Value | Source |
//! |---|---|---|
//! | [`PAPER_BRIGHT`], [`PAPER_RUN`] | 188, 5 px | the backing's brightest measured strip is 168 (geometry rethink, round 2) |
//! | [`BACKING_SMOOTH`] | 32 | the backing's 3 x 3 brightness range on real sides (see the constant) |
//! | [`FAINT_TINT_SMOOTH`], faint tint | 10; red -1 to +2 of green, brightness 80 to 140 | the backing far outside the paper on real sides (median brightness 105 to 124 by set): 0.01 to 0.8 % of its pixels of range 10 or less have red -1 to +2 of green, 2 pixels more; inside the paper 99 % of such pixels are darker than 80 or lighter than 140 (see the constant) |
//! | [`PADDING_LUMA`], [`PADDING_ROWS`] | 246, 24 rows at 300 dpi | paper is about 238; on real sides one sensor appends 0 to 12 such rows at 300 dpi and 0 to 10 at 200 dpi, none at the frame's start (review 3) |
//! | [`TRANSITION_ROWS`] | 6 at 300 dpi | the backing's blend into the padding on real sides spans a few rows (issue #4) |
//! | [`EDGE_PX`] | 6 at 300 dpi | the paper's blurred edge and its compression ringing |
//! | [`MIN_TILT_DEG`], [`MAX_TILT_DEG`] | 0.1, 3 | issue #4: correct tilts of about 0.1 to 3 degrees |
//! | [`FACE_AGREEMENT_DEG`] | 0.15 | the two faces' side-edge angles differed by at most 0.08 degrees on real pairs |
//! | [`SIZE_TOLERANCE_MM`] | 4 | issue #4 review, "Standard sizes (rule)" |
//! | [`CHECK_WINDOW_PX`], [`CHECK_WINDOW_COUNT`] | 32 at 300 dpi, 2 | a guard: by construction no content lands outside |
//! | [`MIN_SCALE`] | 0.95 | containing the whole frame needed at most 4.1 % reduction on 50 real sides; more means something besides the sheet, which keeps its natural size |
//! | [`StandardSize`] | Letter 215.9 x 279.4, A4 210 x 297, Legal 215.9 x 355.6 mm | ANSI/ASME Y14.1 and ISO 216 |
//!
//! Lengths in pixels are at 300 dpi and scale with the resolution.
//! Diagnostics are numbers only: nothing here reads or reports what is
//! printed on a page.

use std::fmt;

use crate::imageio::RgbaImage;

mod contain;
mod observe;
mod vimage;
mod warp;

pub use contain::{Cover, FaceMask, Outside};
pub use warp::{PlannedFrame, planned_frame, render, render_edited};

/// The lowest resolution [`plan_sheet`] accepts, dots per inch.
pub const MIN_DPI: f64 = 150.0;

/// The highest resolution [`plan_sheet`] accepts, dots per inch.
pub const MAX_DPI: f64 = 1200.0;

/// Millimetres in an inch.
pub const MM_PER_INCH: f64 = 25.4;

/// The least brightness (Rec. 601 luma, 0 to 255) of a paper-bright pixel.
pub const PAPER_BRIGHT: u8 = 188;

/// The length of a run of paper-bright pixels that is paper, pixels.
pub const PAPER_RUN: usize = 5;

/// The largest brightness range (brightest minus darkest) within a pixel's
/// 3 x 3 neighbourhood for it to be backing. On the folded sets' backing
/// strips the range is at most 1 for half the pixels and at most 9 to 13
/// for all but one in a hundred (compression noise); the paper's edge and
/// a dark mark on the backing step by 60 to 200, and blocks alternating
/// between two backing-tinted levels 40 and 150 by 110. Any value from 16
/// to 64 moved no real side's reduction by more than 0.33 points.
pub const BACKING_SMOOTH: u8 = 32;

/// The largest brightness range within a pixel's 3 x 3 neighbourhood for
/// it to be backing when it is only faintly tinted: red from 1 under to 2
/// over green (not the 2 to 22 under of the backing's tint) at brightness
/// 80 to 140. Lone pixels of the backing beside the paper on real sides
/// have such a colour (colour noise, most at the frame's side columns);
/// those that bound a page had a range of 2 to 9 and brightness 94 to
/// 118. At 6 the worst flat side's reduction rises from 0.74 to 1.22 %;
/// 16 or 32 move no worst side and no median by more than 0.04 points.
pub const FAINT_TINT_SMOOTH: u8 = 10;

/// The least brightness of every pixel of a padding row: lighter than
/// paper (about 238), so a padding row can hold no visible mark, and a
/// row of blank paper at the frame's end is not padding.
pub const PADDING_LUMA: u8 = 246;

/// The rows just above a face's padding in which the backing blends into
/// it (the transition), rows at 300 dpi.
pub const TRANSITION_ROWS: f64 = 6.0;

/// The most padding rows at the frame's end, rows at 300 dpi.
pub const PADDING_ROWS: f64 = 24.0;

/// How far in front of a paper run (the paper's blurred edge) the strip
/// before it need not be backing for an edge reading, pixels at 300 dpi.
pub const EDGE_PX: f64 = 6.0;

/// Tilts under this many degrees are left alone.
pub const MIN_TILT_DEG: f64 = 0.1;

/// An edge tilted more than this many degrees gives no angle.
pub const MAX_TILT_DEG: f64 = 3.0;

/// How far the two faces' angles of one physical edge may differ, degrees.
pub const FACE_AGREEMENT_DEG: f64 = 0.15;

/// How far a sheet's extent may be from a standard size and still be that
/// size, millimetres.
pub const SIZE_TOLERANCE_MM: f64 = 4.0;

/// The stretch of a page border the check counts content pixels in,
/// pixels at 300 dpi (a sliding window).
pub const CHECK_WINDOW_PX: f64 = 32.0;

/// The content pixels outside the page within one stretch that fail the
/// check.
pub const CHECK_WINDOW_COUNT: u64 = 2;

/// The least scale of a standard page: a containment that needs more
/// reduction gives the natural page instead.
pub const MIN_SCALE: f64 = 0.95;

/// The longest page side [`plan_sheet`] makes and [`render`] accepts,
/// pixels (a 15.5 in frame at 600 dpi is 9300).
pub const MAX_OUTPUT_SIDE: u32 = 16_384;

/// Why a sheet could not be planned or a page rendered.
#[derive(Clone, Debug, PartialEq)]
pub enum GeometryError {
    /// The resolution is not a number from [`MIN_DPI`] to [`MAX_DPI`].
    BadDpi(f64),
    /// The frame is smaller than 64 pixels on a side or larger than
    /// [`MAX_OUTPUT_SIDE`].
    BadFrame {
        /// Its width in pixels.
        width: u32,
        /// Its height in pixels.
        height: u32,
    },
    /// The two faces have different frames, or the image given to
    /// [`render`] is not the frame the plan is for.
    FrameMismatch,
    /// [`render`] was asked for the back of a sheet planned without one.
    NoSuchFace,
    /// The page would be empty or larger than [`MAX_OUTPUT_SIDE`].
    BadOutput {
        /// The page width.
        width: u32,
        /// The page height.
        height: u32,
    },
    /// The plan's map is not a finite, invertible affine map.
    BadMap,
    /// Accelerate's warp failed with this `vImage_Error`.
    Warp(isize),
}

impl fmt::Display for GeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadDpi(dpi) => write!(
                f,
                "resolution {dpi} is not a number from {MIN_DPI} to {MAX_DPI}"
            ),
            Self::BadFrame { width, height } => {
                write!(f, "frame {width}x{height} is too small or too large")
            }
            Self::FrameMismatch => f.write_str("the image is not the frame the plan is for"),
            Self::NoSuchFace => f.write_str("the sheet was planned without a back"),
            Self::BadOutput { width, height } => {
                write!(f, "page {width}x{height} is empty or too large")
            }
            Self::BadMap => f.write_str("the plan's map is not finite and invertible"),
            Self::Warp(code) => write!(f, "vImage affine warp failed ({code})"),
        }
    }
}

impl std::error::Error for GeometryError {}

/// A standard paper size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StandardSize {
    /// US Letter, 8.5 x 11 in (215.9 x 279.4 mm).
    Letter,
    /// ISO A4, 210 x 297 mm.
    A4,
    /// US Legal, 8.5 x 14 in (215.9 x 355.6 mm).
    Legal,
}

impl StandardSize {
    /// All three, by height.
    pub const ALL: [StandardSize; 3] =
        [StandardSize::Letter, StandardSize::A4, StandardSize::Legal];

    /// Width and height in millimetres.
    #[must_use]
    pub fn mm(self) -> (f64, f64) {
        match self {
            StandardSize::Letter => (215.9, 279.4),
            StandardSize::A4 => (210.0, 297.0),
            StandardSize::Legal => (215.9, 355.6),
        }
    }

    /// Width and height in whole pixels at `dpi`: the millimetres at that
    /// resolution, rounded to the nearest pixel (exact for Letter and
    /// Legal at whole dots per inch; A4 is 2480 x 3508 at 300 dpi).
    #[must_use]
    pub fn pixels(self, dpi: f64) -> (u32, u32) {
        let (w, h) = self.mm();
        (whole(w * dpi / MM_PER_INCH), whole(h * dpi / MM_PER_INCH))
    }

    /// A short name for reports, the configuration (`paper_size`) and the
    /// command line.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            StandardSize::Letter => "letter",
            StandardSize::A4 => "a4",
            StandardSize::Legal => "legal",
        }
    }

    /// The size [`StandardSize::name`] names.
    ///
    /// # Errors
    /// A message naming the sizes.
    pub fn parse(text: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|s| s.name() == text)
            .ok_or_else(|| format!("must be \"letter\", \"legal\" or \"a4\", got {text:?}"))
    }
}

/// One face of a sheet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Face {
    /// The front, as the first of a pair.
    Front,
    /// The back, mirrored against the front.
    Back,
}

/// What the page contains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    /// Everything both faces show, in the standard page.
    Paper,
    /// The whole frame of both faces, in the standard page: the paper's
    /// containment failed the check.
    Frame,
    /// The whole frame turned by the angle, at life size, on a page of its
    /// own size: no standard size, a frame longer than the size, or a
    /// standard page would need a reduction below [`MIN_SCALE`].
    Natural,
}

impl Container {
    /// A short name for reports.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Container::Paper => "paper",
            Container::Frame => "frame",
            Container::Natural => "natural",
        }
    }
}

/// An affine map of the plane, in pixels with y down: `x' = a x + c y + tx`,
/// `y' = b x + d y + ty` (the order of a PDF or `CoreGraphics` matrix).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine {
    /// `dx' / dx`.
    pub a: f64,
    /// `dy' / dx`.
    pub b: f64,
    /// `dx' / dy`.
    pub c: f64,
    /// `dy' / dy`.
    pub d: f64,
    /// `x'` at the origin.
    pub tx: f64,
    /// `y'` at the origin.
    pub ty: f64,
}

impl Affine {
    /// The identity.
    pub const IDENTITY: Affine = Affine {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        tx: 0.0,
        ty: 0.0,
    };

    /// The point `(x, y)` mapped.
    #[must_use]
    pub fn apply(&self, (x, y): (f64, f64)) -> (f64, f64) {
        (
            self.a * x + self.c * y + self.tx,
            self.b * x + self.d * y + self.ty,
        )
    }

    /// This map, then `next`.
    #[must_use]
    pub fn then(&self, next: &Affine) -> Affine {
        Affine {
            a: next.a * self.a + next.c * self.b,
            b: next.b * self.a + next.d * self.b,
            c: next.a * self.c + next.c * self.d,
            d: next.b * self.c + next.d * self.d,
            tx: next.a * self.tx + next.c * self.ty + next.tx,
            ty: next.b * self.tx + next.d * self.ty + next.ty,
        }
    }

    /// The inverse map (the maps [`plan_sheet`] makes are rotations with a
    /// positive scale, possibly mirrored, so always invertible; see
    /// [`Affine::is_usable`] for any other).
    #[must_use]
    pub fn inverse(&self) -> Affine {
        let det = self.a * self.d - self.b * self.c;
        let (a, b, c, d) = (self.d / det, -self.b / det, -self.c / det, self.a / det);
        Affine {
            a,
            b,
            c,
            d,
            tx: -(a * self.tx + c * self.ty),
            ty: -(b * self.tx + d * self.ty),
        }
    }

    /// The uniform scale of the map (its lengths' factor).
    #[must_use]
    pub fn scale(&self) -> f64 {
        (self.a * self.d - self.b * self.c).abs().sqrt()
    }

    /// Whether the map and its inverse are finite and its scale is from
    /// 1/1000 to 1000.
    #[must_use]
    pub fn is_usable(&self) -> bool {
        let finite = |m: &Affine| m.to_array().iter().all(|v| v.is_finite());
        finite(self) && (1e-3..=1e3).contains(&self.scale()) && finite(&self.inverse())
    }

    /// `[a, b, c, d, tx, ty]`.
    #[must_use]
    pub fn to_array(&self) -> [f64; 6] {
        [self.a, self.b, self.c, self.d, self.tx, self.ty]
    }
}

/// The plan of one face.
#[derive(Clone, Debug, PartialEq)]
pub struct FacePlan {
    to_page: Affine,
    mask: FaceMask,
    paper_rgb: [u8; 3],
    outside: Outside,
    padding_rows: u32,
    transition_pixels: u64,
    fingerprint: u64,
}

impl FacePlan {
    /// The map from this face's frame to its page.
    #[must_use]
    pub fn to_page(&self) -> Affine {
        self.to_page
    }

    /// The verified backing and the unscanned part of the page, for
    /// analysis only.
    #[must_use]
    pub fn mask(&self) -> &FaceMask {
        &self.mask
    }

    /// The paper's colour (the median of the first paper pixels of the
    /// runs): the fill of page pixels with no source.
    #[must_use]
    pub fn paper_rgb(&self) -> [u8; 3] {
        self.paper_rgb
    }

    /// What of this face's frame, apart from its padding, lands outside the
    /// page.
    #[must_use]
    pub fn outside(&self) -> Outside {
        self.outside
    }

    /// The scanner's padding rows at the end of this face's frame, left out
    /// of the containment, the angle, the size class and the check (they
    /// render as they are).
    #[must_use]
    pub fn padding_rows(&self) -> u32 {
        self.padding_rows
    }

    /// The transition pixels of this face (the backing blending into the
    /// padding), left out of the containment and the check (they render
    /// as they are).
    #[must_use]
    pub fn transition_pixels(&self) -> u64 {
        self.transition_pixels
    }
}

/// Where both faces of one sheet go. Made only by [`plan_sheet`], for the
/// frames it was given; nothing outside this module can change it:
///
/// ```compile_fail
/// use scand::geometry::plan_sheet;
/// use scand::imageio::RgbaImage;
/// let image = RgbaImage::new(64, 64, vec![255; 64 * 64 * 4]).unwrap();
/// let mut plan = plan_sheet(&image, None, 300.0, None).unwrap();
/// plan.size = (0, 0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct SheetPlan {
    dpi: f64,
    frame: (u32, u32),
    size: (u32, u32),
    class: Option<StandardSize>,
    angle: f64,
    scale: f64,
    container: Container,
    refused: Option<Outside>,
    front: FacePlan,
    back: Option<FacePlan>,
}

impl SheetPlan {
    /// The resolution, dots per inch.
    #[must_use]
    pub fn dpi(&self) -> f64 {
        self.dpi
    }

    /// The frame's width and height, pixels (the same for both faces).
    #[must_use]
    pub fn frame(&self) -> (u32, u32) {
        self.frame
    }

    /// The page's width and height, pixels (the same for both faces).
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// The page's standard size, or `None` for a natural page.
    #[must_use]
    pub fn class(&self) -> Option<StandardSize> {
        self.class
    }

    /// The paper's angle in the front's frame, degrees (the back's is the
    /// opposite); 0 when not measured or under [`MIN_TILT_DEG`].
    #[must_use]
    pub fn angle(&self) -> f64 {
        self.angle
    }

    /// Page pixels per frame pixel, at most 1.
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// What the page contains.
    #[must_use]
    pub fn container(&self) -> Container {
        self.container
    }

    /// When the paper's containment failed the check: what of both faces
    /// it left outside the page.
    #[must_use]
    pub fn refused(&self) -> Option<Outside> {
        self.refused
    }

    /// The front.
    #[must_use]
    pub fn front(&self) -> &FacePlan {
        &self.front
    }

    /// The plan of `face`, if the sheet has it.
    #[must_use]
    pub fn face(&self, face: Face) -> Option<&FacePlan> {
        match face {
            Face::Front => Some(&self.front),
            Face::Back => self.back.as_ref(),
        }
    }
}

/// Plan both faces of one sheet: `front` and `back` (if any) are the whole
/// frames as scanned, at `dpi`; `target`, if given, is the size class to
/// use instead of the measured one. See the module documentation.
///
/// # Errors
/// [`GeometryError::BadDpi`] for a resolution outside [`MIN_DPI`] to
/// [`MAX_DPI`], [`GeometryError::BadFrame`] for a frame under 64 pixels or
/// over [`MAX_OUTPUT_SIDE`] on a side, [`GeometryError::FrameMismatch`] if
/// the faces' frames differ, [`GeometryError::BadOutput`] if the page (of
/// any kind) would be larger than [`MAX_OUTPUT_SIDE`].
pub fn plan_sheet(
    front: &RgbaImage,
    back: Option<&RgbaImage>,
    dpi: f64,
    target: Option<StandardSize>,
) -> Result<SheetPlan, GeometryError> {
    if !(MIN_DPI..=MAX_DPI).contains(&dpi) {
        return Err(GeometryError::BadDpi(dpi));
    }
    let (width, height) = (front.width(), front.height());
    if width.min(height) < 64 || width.max(height) > MAX_OUTPUT_SIDE {
        return Err(GeometryError::BadFrame { width, height });
    }
    if back.is_some_and(|b| (b.width(), b.height()) != (width, height)) {
        return Err(GeometryError::FrameMismatch);
    }
    contain::plan(front, back, dpi, target)
}

/// A fingerprint of a frame's size and every byte of its pixels (four
/// independent 64-bit multiply-rotate lanes over the bytes, then mixed):
/// cheap next to a warp, and different for any other scan.
fn fingerprint(image: &RgbaImage) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(K).rotate_left(29);
    let mut lanes = [
        0x243f_6a88_85a3_08d3_u64,
        0x1319_8a2e_0370_7344,
        0xa409_3822_299f_31d0,
        0x082e_fa98_ec4e_6c89,
    ];
    let (blocks, rest) = image.pixels().as_chunks::<32>();
    for block in blocks {
        let words = block.as_chunks::<8>().0;
        for (lane, word) in lanes.iter_mut().zip(words) {
            *lane = mix(*lane, u64::from_le_bytes(*word));
        }
    }
    let mut h = mix(
        u64::from(image.width()),
        u64::from(image.height()).rotate_left(32),
    );
    for lane in lanes {
        h = mix(h, lane);
    }
    for &b in rest {
        h = mix(h, u64::from(b));
    }
    h
}

/// `v` rounded to the nearest whole number of pixels, at least 0 and at
/// most `u32::MAX`.
fn whole(v: f64) -> u32 {
    if v.is_nan() || v <= 0.0 {
        0
    } else if v >= f64::from(u32::MAX) {
        u32::MAX
    } else {
        // In range, checked above.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = v.round() as u32;
        n
    }
}

#[cfg(test)]
mod tests;
