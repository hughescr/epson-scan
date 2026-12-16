//! A joint blank decision for the two faces of one duplex sheet, on the
//! pages the readers read: the other face's show-through removed
//! ([`crate::showthrough`]), the blank rule's dark pixels
//! ([`crate::blank::assess`]) split into the scanner's backing, a crease's
//! shading and the rest, and a side blank only if the rest is under the
//! rule's limit, holds no stroke and the frame has no strong colour mark.
//!
//! The decision changes no pixel and publishes nothing: [`judge_sheet`]
//! reads the two raw scanner frames (front as scanned, back as scanned) and
//! the sheet's placement ([`crate::geometry::plan_sheet`]) and returns, per
//! face, a verdict with its breakdown. [`judge_and_clean`] also returns the
//! show-through removal it judged (each face's lift), which the caller
//! applies to the pages every reader reads; without it the pages are judged
//! as scanned (`bleed_through` `keep`).
//!
//! # The count
//!
//! The blank rule looks at a thumbnail of the placed page ([`THUMB_SIDE`]
//! on the longer side). Here that thumbnail is made straight from the
//! frame's luma (`(299 r + 587 g + 114 b) / 1000`, of the frame with its
//! show-through lifted): each thumbnail pixel's centre is carried to the
//! frame through the face's map ([`FacePlan::to_page`]) and the frame round
//! it weighted by a Catmull-Rom cubic stretched to one thumbnail pixel (the
//! plan's paper colour where a weight falls outside the frame). The rule is
//! then [`crate::blank::assess`] itself on that thumbnail: the same ignored
//! margin, paper level (the interior's median), dark threshold (under
//! [`DARK_RATIO`] of the paper level) and limit. Its dark pixels are the
//! side's **counted** pixels.
//!
//! The kernel is the one that reproduces the production thumbnail
//! (`CoreGraphics`, [`crate::imageio::DecodedImage::thumbnail_gray`], of
//! the page rendered by [`crate::geometry::render`]): on 18 real placed
//! pages the mean absolute difference was 1.1 to 2.2 levels for
//! Catmull-Rom (and Lanczos 2), 1.5 to 2.7 for an area mean. On the 110
//! real sides of `examples/sheetblank.rs` the counted pixels are 0.92 to
//! 1.21 times the production rule's on the 19 sides under 2000 and 0.96
//! to 1.02 times on the others. An area mean of a bilinear page counted up
//! to 28 % fewer, which would have dropped sides the rule keeps today.
//!
//! # The causes, in order
//!
//! 1. **Backing**: the counted pixel's centre lies on verified scanner
//!    backing ([`Cover::Backing`] in the plan's mask, which verifies it from
//!    the ends of the frame's rows), or the pixel stops being
//!    dark when the verified backing and the paper's edge ramp beside it
//!    (below) are lifted to the paper's level and the thumbnail pixel made
//!    again with the same weights (`backing_edge`): the backing mixed into
//!    a cell whose centre is on paper. Not counted against the side.
//! 2. **Crease**: likewise with the frame pixels a crease explains also
//!    lifted to their local paper level (below).
//! 3. **Remainder**: everything else.
//!
//! A pixel is explained once, by the first cause that clears it; each
//! lift keeps the earlier ones.
//!
//! **Marks are whole.** A crease leaves its rest in its band. In each
//! 8-connected group of counted pixels whose centre is off the backing, a
//! remainder pixel outside every crease band (at most [`OFF_BAND`] of 255
//! of its footprint in one) is the rest of no crease: the group is a mark,
//! and none of it is crease or backing edge (counted as `crease_returned`
//! and `edge_returned`). A stroke that touches the paper's edge returns
//! the edge cells it touches (and the whole edge line it joins). Within
//! the folds module a crease's own whole-mark rule applies first (below).
//!
//! # The paper's edge beside the backing
//!
//! A cell whose centre is a pixel or two inside the paper's edge mixes the
//! backing into its value; so does the paper's blurred edge, which the
//! positive backing test leaves out (its 3 x 3 neighbourhood is not
//! smooth). Lifted with the backing is the edge ramp at each run's paper
//! side along the row (`edge_ramp`), only where it is a genuine blurred
//! edge: the pixels from the backing's last one up to the first that
//! reaches the paper (within [`EDGE_RAMP_NOISE`] of the paper's level): a
//! rim of at most [`EDGE_RAMP_RIM`] pixels at the backing's level (within
//! [`EDGE_RAMP_RISE`]; one of them may be up to [`EDGE_RAMP_NOISE`]
//! darker), then at most [`EDGE_RAMP_300`] (scaled) each
//! lighter than the one before by at least [`EDGE_RAMP_RISE`] and its
//! share of the whole rise to the paper. A row that does not
//! reach the paper within that width, or has a flat or falling stretch (a
//! line drawn at or beside the edge), lifts nothing beyond the backing; a
//! mark the ramp takes loses at most a pixel or so at the very edge, and
//! any part of it further in is counted and returns the rest by the
//! whole-mark rule. Lifting the backing alone gives exactly what flat paper
//! would show, so a mark counted on flat paper stays counted.
//!
//! Measured (real folded sets, 2026-12-15): on the one sheet with backing
//! inside the counted interior (fed skewed) the ramp's width is 2 to 4
//! pixels at 300 dpi, the edge pixel up to 17 levels darker than the
//! backing. A ramp taken wherever each pixel was at most 24 levels darker
//! than the brightest before it also took a rule drawn in the first paper
//! columns for the ramp (at 90 and 120 levels: wholly lost); demanding the
//! rise keeps such a rule.
//!
//! # Backing at the top and bottom
//!
//! Backing is verified from the rows' ends only. Verifying it from the
//! columns' ends too (where a column's run joined the rows' ends) changed
//! no count on the real sets, and it took print hanging from a printed bar
//! in the backing's colours at the page's top or bottom (a tab, a heading
//! bar) for backing. A *lifted edge* (a curled corner or edge, paper bent
//! off the glass) is not explained: a band 5 to 6 mm deep with plateaus at
//! 90 to 177 levels cannot be told from print beside the edge.
//!
//! # Strokes
//!
//! A side is blank when the rule's thumbnail is paper ([`assess`] gives no
//! `NotPaper` or `NoInterior`), the remainder over the interior is under
//! the limit ([`blank::Params::max_dark_fraction`], strictly, as in
//! [`assess`]) and no connected group of the remainder is a **stroke**: its
//! darkest pixel at most [`STROKE_DARK`] of the paper level and its box
//! [`STROKE_MM`] or more on its longer side ([`SheetVerdict::stroke_mm`]).
//! A black tick a few mm long counts about as many pixels as the limit; a
//! dot may go, a stroke may not. Strong colour in the original frame is
//! a separate veto: both grey thumbnails can miss a saturated yellow rule.
//! Only counted pixels are classified, so the remainder is never more
//! than the rule's own count.
//!
//! # Creases
//!
//! [`crate::folds`] finds the sheet's folds on the blank rule's thumbnails
//! of the two whole frames as scanned (the same Catmull-Rom kernel,
//! upright; before the show-through removal, which takes the panels
//! between them). The crease pixels are found on the thumbnails of the
//! judged frames; the cells on verified backing are white to it, so the
//! backing touching a crease does not give the crease back
//! ([`crate::folds::attribute_sheet_explained`]); every other dark pixel
//! touching or near a crease does. The frame pixels of its crease cells are
//! lifted to their local paper level, and its crease bands are kept for the
//! whole-mark rule above.
//!
//! [`THUMB_SIDE`]: crate::blank::THUMB_SIDE
//! [`DARK_RATIO`]: crate::blank::DARK_RATIO
//! [`FacePlan::to_page`]: crate::geometry::FacePlan::to_page
//! [`Cover::Backing`]: crate::geometry::Cover::Backing
//! [`assess`]: crate::blank::assess

// Pixel counts and coordinates are far inside f64's exact range; frame
// and thumbnail sizes have their usual one-letter names.
#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

mod thumb;

use std::fmt;
use std::time::Instant;

use crate::blank::{self, KeepReason, THUMB_SIDE, Verdict};
use crate::geometry::{Affine, Cover, Face, FaceMask, SheetPlan};
use crate::imageio::{GrayImage, RgbaImage};
use crate::showthrough::{self, Cleaning, PanelRows};

/// The settings of one call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Params {
    /// The blank rule's settings (margin, paper, dark ratio, limit).
    pub blank: blank::Params,
    /// Return each face's thumbnail and every thumbnail pixel's cause.
    pub detail: bool,
}

/// What a thumbnail pixel is to the decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// Not counted (not dark, or in the ignored margin).
    Plain,
    /// Counted, on verified backing.
    Backing,
    /// Counted, explained by a crease.
    Crease,
    /// Counted and not explained.
    Remainder,
}

/// One face's thumbnail and its pixels' causes ([`Params::detail`]).
#[derive(Clone, Debug)]
pub struct FaceDetail {
    /// The blank rule's thumbnail of the placed page, as counted.
    pub thumbnail: GrayImage,
    /// Every thumbnail pixel's cause, row by row.
    pub causes: Vec<Cause>,
    /// The remainder pixels a cause explained, given back by the
    /// whole-mark rule, row by row.
    pub given_back: Vec<bool>,
}

/// One face's verdict and its breakdown (thumbnail pixels).
#[derive(Clone, Debug)]
pub struct FaceVerdict {
    /// Whether the side may be dropped.
    pub blank: bool,
    /// [`blank::assess`] on the same thumbnail, nothing explained.
    pub plain: Verdict,
    /// [`blank::assess`] on the thumbnail of the page as scanned, when the
    /// judged page is the one with show-through removed.
    pub scanned: Option<Verdict>,
    /// The interior's paper level and pixel count.
    pub level: u8,
    pub interior: u64,
    /// Dark pixels as the rule counts them, and of these: explained by the
    /// verified backing (centre on it, or `backing_edge`), by a crease, and
    /// the rest.
    pub counted: u64,
    pub backing: u64,
    pub crease: u64,
    pub remainder: u64,
    /// Of the remainder: pixels a crease explained, given back because
    /// their dark group holds a pixel left unexplained outside every
    /// crease band.
    pub crease_returned: u64,
    /// Of `backing`: pixels whose centre is on paper but which stop being
    /// dark when the verified backing in their footprint is lifted to the
    /// paper's level (the backing mixed into the cell at the paper's edge).
    pub backing_edge: u64,
    /// Of the remainder: pixels the backing explained so, given back by
    /// the whole-mark rule.
    pub edge_returned: u64,
    /// The rule's limit as a pixel count: blank when the remainder is
    /// under it.
    pub limit: f64,
    /// With [`Params::detail`].
    pub detail: Option<FaceDetail>,
}

/// The sheet's verdict.
#[derive(Clone, Debug)]
pub struct SheetVerdict {
    pub front: FaceVerdict,
    pub back: FaceVerdict,
    /// Per face (front, back): the longest side (mm) of a connected group
    /// of the remainder whose darkest pixel is at most [`STROKE_DARK`] of
    /// the paper level (0 for none). One of [`STROKE_MM`] or more keeps
    /// the side (its `blank` is false) whatever the remainder.
    pub stroke_mm: [f64; 2],
    /// Folds across and along the feed found on the sheet.
    pub folds: usize,
    /// Wall-clock milliseconds of the call, and of its stages: lumas and
    /// folds; the show-through removal; the crease term; thumbnails and
    /// counts.
    pub millis: f64,
    pub stage_millis: [f64; 4],
}

impl SheetVerdict {
    /// The verdict of `face`.
    #[must_use]
    pub fn face(&self, face: Face) -> &FaceVerdict {
        match face {
            Face::Front => &self.front,
            Face::Back => &self.back,
        }
    }
}

/// Why a sheet cannot be judged.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The faces' frames differ in size.
    SizeMismatch,
    /// The plan is for another frame size or resolution, has no back, or
    /// was made from other frames (their fingerprints differ).
    PlanMismatch,
    /// The show-through removal cannot measure the frames (resolution,
    /// size).
    Measure(showthrough::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeMismatch => f.write_str("the two faces' frames differ in size"),
            Self::PlanMismatch => f.write_str("the plan is not for these frames"),
            Self::Measure(e) => write!(f, "cannot measure the sheet: {e}"),
        }
    }
}

impl std::error::Error for Error {}

/// Which points of a face's frame a crease explains, and which lie in a
/// crease band: a grid over the whole frame at any resolution (cell
/// `(i, j)` holds the frame pixels `(x, y)` with `i = x * width / frame
/// width`, `j = y * height / frame height`), in the face's own frame as
/// scanned.
#[derive(Clone, Debug, PartialEq)]
struct CreaseMap {
    width: u32,
    height: u32,
    crease: Vec<bool>,
    band: Vec<bool>,
}

impl CreaseMap {
    /// A map of `width` x `height` cells, row by row; `None` if the sizes
    /// do not agree.
    fn new(width: u32, height: u32, crease: Vec<bool>, band: Vec<bool>) -> Option<Self> {
        let n = width as usize * height as usize;
        (width > 0 && height > 0 && crease.len() == n && band.len() == n).then_some(Self {
            width,
            height,
            crease,
            band,
        })
    }

    /// The cell of each frame pixel of a `w` x `h` frame, by index.
    fn cells(&self, w: usize, h: usize) -> impl Fn(usize) -> usize + Sync + use<> {
        let (cw, ch) = (self.width as usize, self.height as usize);
        let cols: Vec<usize> = (0..w).map(|x| x * cw / w).collect();
        let rows: Vec<usize> = (0..h).map(|y| y * ch / h * cw).collect();
        move |i| rows[i / w] + cols[i % w]
    }
}

/// Two frames (the back not mirrored) as the blank rule's thumbnails
/// ([`THUMB_SIDE`], the decision's Catmull-Rom kernel on the whole frame).
struct RawThumbs {
    faces: [GrayImage; 2],
    /// The thumbnails' resolution.
    dpi: f64,
}

impl RawThumbs {
    /// `None` only for an empty frame.
    fn of(luma: [&[u8]; 2], w: usize, h: usize, dpi: f64) -> Option<Self> {
        let size = thumb::thumb_size((to_u32(w), to_u32(h)), THUMB_SIDE);
        let mut thumbs = thumb::thumbnails_upright(&luma, w, h, u8::MAX, size).into_iter();
        let (front, back) = (thumbs.next()?, thumbs.next()?);
        Some(Self {
            faces: [
                GrayImage::new(size.0, size.1, front)?,
                GrayImage::new(size.0, size.1, back)?,
            ],
            dpi: dpi * f64::from(size.0) / w as f64,
        })
    }
}

/// The folds of a sheet from its two frames' lumas as scanned, and the
/// thumbnails they were found on.
fn folds_of(
    luma: [&[u8]; 2],
    w: usize,
    h: usize,
    dpi: f64,
) -> (Vec<crate::folds::Fold>, Option<RawThumbs>) {
    let thumbs = RawThumbs::of(luma, w, h, dpi);
    let folds = thumbs
        .as_ref()
        .map(|t| crate::folds::detect(&t.faces[0], &t.faces[1], t.dpi))
        .unwrap_or_default();
    (folds, thumbs)
}

/// The panels between the folds across the feed of a sheet (`front`,
/// `back` as scanned, the same size, at `dpi`): what
/// [`showthrough::clean_sheet`] registers panel by panel. Empty for frames
/// of different sizes or a sheet without such folds.
#[must_use]
pub fn panels_of(front: &RgbaImage, back: &RgbaImage, dpi: f64) -> Vec<PanelRows> {
    if (front.width(), front.height()) != (back.width(), back.height()) {
        return Vec::new();
    }
    let (w, h) = (front.width() as usize, front.height() as usize);
    let (lf, lb) = (luma(front), luma(back));
    let (folds, _) = folds_of([&lf, &lb], w, h, dpi);
    showthrough::panels(&folds, h, dpi)
}

/// The crease term: the frame points of the front and the back that the
/// creases of `folds` explain, and the crease bands ([`crate::folds`] on
/// the judged frames' thumbnails, with the cells on verified backing white
/// in `explained`).
fn crease_maps(
    judged: &RawThumbs,
    folds: &[crate::folds::Fold],
    explained: [&GrayImage; 2],
    params: &blank::Params,
) -> [Option<CreaseMap>; 2] {
    let [front, back] = &judged.faces;
    let (f, b) = crate::folds::attribute_sheet_explained(
        front,
        back,
        folds,
        judged.dpi,
        params,
        [Some(explained[0]), Some(explained[1])],
    );
    let map = |img: &GrayImage, a: &crate::folds::Attribution| {
        let crease = a
            .classes()
            .iter()
            .map(|c| *c == crate::folds::PixelClass::Crease)
            .collect();
        let band = (0..a.classes().len()).map(|i| a.in_band(i)).collect();
        CreaseMap::new(img.width(), img.height(), crease, band)
    };
    [map(front, &f), map(back, &b)]
}

/// `thumb` with every cell whose centre lies on verified backing of its
/// page (`plan`; the frame `w` x `h`) white; only cells dark enough to be
/// counted on any paper matter.
fn backing_white(
    thumb: &GrayImage,
    plan: Option<&crate::geometry::FacePlan>,
    (w, h): (usize, usize),
    params: &blank::Params,
) -> GrayImage {
    let mut e = thumb.pixels().to_vec();
    let (tw, th) = (thumb.width() as usize, thumb.height() as usize);
    if let Some(fp) = plan {
        let below = (f64::from(u8::MAX) * params.dark_ratio).ceil();
        let (sx, sy) = (w as f64 / tw as f64, h as f64 / th as f64);
        let to_page = fp.to_page();
        let mask = fp.mask();
        let (pw, ph) = mask.size();
        for (i, v) in e.iter_mut().enumerate() {
            if f64::from(*v) >= below {
                continue;
            }
            let p = ((i % tw) as f64 + 0.5) * sx;
            let q = ((i / tw) as f64 + 0.5) * sy;
            let (u, v2) = to_page.apply((p, q));
            if u >= 0.0 && v2 >= 0.0 && u < f64::from(pw) && v2 < f64::from(ph) {
                // Inside the page.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let (u, v2) = (u as u32, v2 as u32);
                if mask.at(u, v2) == Cover::Backing {
                    *v = u8::MAX;
                }
            }
        }
    }
    GrayImage::new(thumb.width(), thumb.height(), e).unwrap_or_else(|| thumb.clone())
}

fn to_u32(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// Luma of a colour frame, `(299 r + 587 g + 114 b) / 1000` rounded down
/// ([`RgbaImage::luminance`]), worked in bands of rows.
fn luma(image: &RgbaImage) -> Vec<u8> {
    let w = image.width() as usize;
    let mut out = vec![0_u8; w * image.height() as usize];
    let px = image.pixels();
    thumb::par_rows(&mut out, w, |y0, band| {
        let src = &px[y0 * w * 4..(y0 * w + band.len()) * 4];
        for (o, p) in band.iter_mut().zip(src.as_chunks::<4>().0) {
            let sum = u32::from(p[0]) * 299 + u32::from(p[1]) * 587 + u32::from(p[2]) * 114;
            *o = u8::try_from(sum / 1000).unwrap_or(u8::MAX);
        }
    });
    out
}

/// Judge both faces of a sheet as scanned: `front` and `back` the raw
/// frames as scanned (the same size), `dpi` their resolution, `plan` the
/// sheet's placement made from these frames (`None`: judge the whole
/// frames, with no backing known). See the module documentation.
///
/// # Errors
/// See [`Error`].
pub fn judge_sheet(
    front: &RgbaImage,
    back: &RgbaImage,
    dpi: f64,
    plan: Option<&SheetPlan>,
    params: &Params,
) -> Result<SheetVerdict, Error> {
    judge_and_clean(front, back, dpi, plan, params, false).map(|(verdict, _)| verdict)
}

/// [`judge_sheet`], and with `clean` on the pages with the other face's
/// show-through removed ([`showthrough::clean_sheet`], with the panels
/// between the sheet's folds), which it also returns.
///
/// # Errors
/// See [`Error`].
#[allow(clippy::too_many_lines)]
pub fn judge_and_clean(
    front: &RgbaImage,
    back: &RgbaImage,
    dpi: f64,
    plan: Option<&SheetPlan>,
    params: &Params,
    clean: bool,
) -> Result<(SheetVerdict, Option<Cleaning>), Error> {
    let started = Instant::now();
    let (fw, fh) = (front.width(), front.height());
    if (back.width(), back.height()) != (fw, fh) {
        return Err(Error::SizeMismatch);
    }
    if let Some(p) = plan
        && (p.frame() != (fw, fh) || (p.dpi() - dpi).abs() > 1e-9 || p.face(Face::Back).is_none())
    {
        return Err(Error::PlanMismatch);
    }
    let (w, h) = (fw as usize, fh as usize);
    // The plan must be made from these very frames (as rendering checks).
    let planned_from = |face: Face, image: &RgbaImage| {
        plan.is_none_or(|p| p.face(face).is_some_and(|fp| fp.is_planned_from(image)))
    };
    let (lf, lb, same) = std::thread::scope(|scope| {
        let job = scope.spawn(|| (luma(back), planned_from(Face::Back, back)));
        let lf = luma(front);
        let same = planned_from(Face::Front, front);
        let (lb, same_back) = job.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
        (lf, lb, same && same_back)
    });
    if !same {
        return Err(Error::PlanMismatch);
    }
    // The folds, from the two frames as scanned: the panels the removal
    // registers one by one, and the creases.
    let (folds, raw_thumbs) = folds_of([&lf, &lb], w, h, dpi);
    let folded = started.elapsed().as_secs_f64() * 1000.0;
    let at = Instant::now();
    let cleaning = if clean {
        let panels = showthrough::panels(&folds, h, dpi);
        Some(showthrough::clean_sheet(front, back, dpi, &panels).map_err(Error::Measure)?)
    } else {
        if !(100.0..=1200.0).contains(&dpi) {
            return Err(Error::Measure(showthrough::Error::BadDpi(dpi)));
        }
        None
    };
    let cleaned_ms = at.elapsed().as_secs_f64() * 1000.0;
    let at = Instant::now();
    // The judged lumas: with show-through lifted, or as scanned.
    let (scanned, lumas) = match &cleaning {
        Some(c) => (Some([lf, lb]), [c.front.luma(front), c.back.luma(back)]),
        None => (None, [lf, lb]),
    };
    let judged = match (&cleaning, raw_thumbs) {
        (Some(_), _) | (None, None) => RawThumbs::of([&lumas[0], &lumas[1]], w, h, dpi),
        (None, Some(t)) => Some(t),
    };
    let face_plans = [Face::Front, Face::Back].map(|f| plan.and_then(|p| p.face(f)));
    // Each face's verified backing lifted to its paper: what a cell would
    // be with paper behind it instead of the backing.
    let backing: [Option<Backing>; 2] = [0, 1].map(|t| {
        face_plans[t]
            .map(|fp| {
                let runs = fp.mask().backing_runs();
                Backing::new(&runs, &lumas[t], w, paper_luma(fp), dpi / 300.0)
            })
            .filter(|b| !b.runs.is_empty())
    });
    let crease_cells = match &judged {
        Some(t) if !folds.is_empty() => {
            let explained =
                [0, 1].map(|k| backing_white(&t.faces[k], face_plans[k], (w, h), &params.blank));
            crease_maps(t, &folds, [&explained[0], &explained[1]], &params.blank)
        }
        _ => [None, None],
    };
    drop(judged);
    let creased_ms = at.elapsed().as_secs_f64() * 1000.0;
    let at = Instant::now();

    let faces = [Face::Front, Face::Back].map(|face| {
        let t = usize::from(face == Face::Back);
        let luma = &lumas[t];
        let unbacked = backing[t].as_ref().map(|b| {
            let mut out = luma.clone();
            b.lift(&mut out, w);
            out
        });
        let cell = crease_cells[t].as_ref().map(|c| c.cells(w, h));
        // Creases lifted to the local paper, with the backing.
        let creased = crease_cells[t]
            .as_ref()
            .zip(cell.as_ref())
            .map(|(c, cell)| {
                let dark = showthrough::darkness_under_paper(luma, w);
                let mut out = lifted(luma, &dark, |i| c.crease[cell(i)]);
                if let Some(b) = &backing[t] {
                    b.lift(&mut out, w);
                }
                out
            });
        // 255 in a crease band.
        let banded = crease_cells[t]
            .as_ref()
            .zip(cell.as_ref())
            .map(|(c, cell)| {
                let mut out = vec![0_u8; w * h];
                thumb::par_rows(&mut out, w, |y0, rows| {
                    for (k, o) in rows.iter_mut().enumerate() {
                        if c.band[cell(y0 * w + k)] {
                            *o = u8::MAX;
                        }
                    }
                });
                out
            });
        let fp = plan.and_then(|p| p.face(face));
        let page = match (plan, fp) {
            (Some(p), Some(fp)) => thumb::Page {
                to_source: fp.to_page().inverse(),
                size: p.size(),
                fill: paper_luma(fp),
            },
            _ => thumb::Page {
                to_source: Affine::IDENTITY,
                size: (fw, fh),
                fill: u8::MAX,
            },
        };
        let size = thumb::thumb_size(page.size, THUMB_SIDE);
        let mut planes: Vec<&[u8]> = vec![luma];
        if let Some(s) = &scanned {
            planes.push(&s[t]);
        }
        let mut thumbs = thumb::thumbnails(&planes, w, h, &page, size).into_iter();
        let base = thumbs.next().unwrap_or_default();
        let as_scanned = thumbs.next().and_then(|px| {
            GrayImage::new(size.0, size.1, px).map(|img| blank::assess(&img, &params.blank))
        });
        // The lifted frames, evaluated only where the base is dark: with
        // the verified backing lifted, with creases too, and the share of
        // the footprint in a crease band.
        let all = [unbacked.as_deref(), creased.as_deref(), banded.as_deref()];
        let lifted_planes: Vec<&[u8]> = all.into_iter().flatten().collect();
        let index = |k: usize| -> Option<usize> {
            let present = all.map(|p| p.is_some());
            present[k].then(|| present[..k].iter().filter(|&&p| p).count())
        };
        let [i0, i1, i2] = [0, 1, 2].map(index);
        let sampler = thumb::Sampler::new(w, h, &page, size);
        let lifted_at = |points: &[(usize, usize)]| -> Vec<Lifted> {
            let values = sampler.at_points(&lifted_planes, points);
            let np = lifted_planes.len();
            (0..points.len())
                .map(|k| {
                    let at = |i: Option<usize>| i.map(|i| values[k * np + i]);
                    let unbacked = at(i0);
                    Lifted {
                        unbacked,
                        creased: at(i1).or(unbacked),
                        band: at(i2).unwrap_or(0),
                    }
                })
                .collect()
        };
        // A thumbnail pixel's length on the sheet: page pixels, frame
        // pixels, mm.
        let mm_per_cell =
            f64::from(page.size.0) / f64::from(size.0.max(1)) * page.to_source.scale() * 25.4 / dpi;
        let (mut verdict, stroke) = tally(
            base,
            size,
            &page,
            fp.map(crate::geometry::FacePlan::mask),
            params,
            mm_per_cell,
            &lifted_at,
        );
        // Both grey thumbnails can be blank on a saturated yellow mark.
        // Check only candidates, in the original channels before clipping.
        // A speck of one or two frame pixels can be JPEG noise; a line
        // or stamp has many more. This veto changes no thumbnail counts.
        if verdict.blank
            && [front, back][t]
                .pixels()
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|&&p| showthrough::strong_colour(p))
                .nth(2)
                .is_some()
        {
            verdict.blank = false;
        }
        verdict.scanned = as_scanned;
        (verdict, stroke)
    });
    let [(front_v, front_stroke), (back_v, back_stroke)] = faces;
    let counted = at.elapsed().as_secs_f64() * 1000.0;
    Ok((
        SheetVerdict {
            front: front_v,
            back: back_v,
            stroke_mm: [front_stroke, back_stroke],
            folds: folds.len(),
            millis: started.elapsed().as_secs_f64() * 1000.0,
            stage_millis: [folded, cleaned_ms, creased_ms, counted],
        },
        cleaning,
    ))
}

/// `luma` with the pixels `chosen` lifted by their darkness (to their
/// local paper level).
fn lifted(luma: &[u8], dark: &[u8], chosen: impl Fn(usize) -> bool + Sync) -> Vec<u8> {
    let mut out = luma.to_vec();
    let w = 4096.min(out.len().max(1));
    thumb::par_rows(&mut out, w, |first, band| {
        let at = first * w;
        for (k, (o, &d)) in band.iter_mut().zip(&dark[at..]).enumerate() {
            if d > 0 && chosen(at + k) {
                *o = o.saturating_add(d);
            }
        }
    });
    out
}

/// The paper's blurred edge beside verified backing is at most this many
/// frame pixels wide (at 300 dpi).
pub const EDGE_RAMP_300: f64 = 5.0;

/// The paper's edge ramp's rim lies within this many levels of the
/// backing's last pixel (the shadowed rim measured up to 17 darker), and
/// the ramp has reached the paper at this many levels under the paper's
/// level.
pub const EDGE_RAMP_NOISE: u8 = 24;

/// Along the paper's edge ramp each pixel is at least this many levels
/// lighter than the one before it (and at least its share of the rise to
/// the paper): a blurred edge rises all the way, a line beside the edge is
/// flat.
pub const EDGE_RAMP_RISE: u8 = 8;

/// The ramp may begin with this many pixels at the backing's level (within
/// [`EDGE_RAMP_NOISE`]): backing beside the edge that the positive test
/// leaves out, and the paper's shadowed rim.
pub const EDGE_RAMP_RIM: usize = 2;

/// A face's verified backing ([`FaceMask::backing_runs`]) with the
/// paper's edge ramp beside it, and the level it is lifted to (the plan's
/// paper, as luma).
struct Backing {
    runs: Vec<(u32, u32, u32)>,
    fill: u8,
}

impl Backing {
    /// The verified backing of a face's frame (`luma`, `w` wide) and, at
    /// each run's paper side, its edge ramp ([`edge_ramp`]).
    fn new(runs: &[(u32, u32, u32)], luma: &[u8], w: usize, fill: u8, scale: f64) -> Self {
        // A few pixels at any accepted resolution.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let most = (EDGE_RAMP_300 * scale).round().max(1.0) as usize;
        let mut all = Vec::with_capacity(runs.len() * 2);
        for &(y, a, b) in runs {
            all.push((y, a, b));
            let row = &luma[y as usize * w..(y as usize + 1) * w];
            let (a, b) = (a as usize, b as usize);
            let ramp = |xs: &mut dyn Iterator<Item = usize>, last: usize| -> usize {
                edge_ramp(row[last], xs.map(|x| row[x]), fill, most)
            };
            if a == 0 && b < w {
                // Paper to the right.
                let n = ramp(&mut (b..w), b - 1);
                if n > 0 {
                    all.push((y, to_u32(b), to_u32(b + n)));
                }
            } else if b == w && a > 0 {
                // Paper to the left.
                let n = ramp(&mut (0..a).rev(), a);
                if n > 0 {
                    all.push((y, to_u32(a - n), to_u32(a)));
                }
            }
        }
        Self { runs: all, fill }
    }

    /// Set every pixel of the backing and its edge ramp in `plane` (a
    /// frame `w` wide) to the paper's level.
    fn lift(&self, plane: &mut [u8], w: usize) {
        for &(y, a, b) in &self.runs {
            let at = y as usize * w;
            plane[at + a as usize..at + b as usize].fill(self.fill);
        }
    }
}

/// The length of the paper's edge ramp beside a run of backing whose last
/// pixel is `last`, `levels` the row's pixels from the backing on: the
/// pixels before the first that reaches the paper (at most
/// [`EDGE_RAMP_NOISE`] under `fill`), if they are a genuine blurred edge.
/// That is a rim of at most [`EDGE_RAMP_RIM`] pixels within
/// [`EDGE_RAMP_RISE`] of `last` (backing the positive test left out beside
/// the edge), one of which may instead be up to [`EDGE_RAMP_NOISE`] darker
/// (the paper's shadowed rim), then at most `most` pixels
/// each lighter than the one before by [`EDGE_RAMP_RISE`] or by the
/// rise from `last` to the paper over `most + 1` steps, whichever is more.
/// Otherwise none: a row that does not reach the paper so, or one with a
/// flat or falling stretch (a line drawn at or beside the edge, a mark
/// darker than the backing at it).
fn edge_ramp(last: u8, levels: impl Iterator<Item = u8>, fill: u8, most: usize) -> usize {
    let paper = fill.saturating_sub(EDGE_RAMP_NOISE);
    let step = u8::try_from(usize::from(fill.saturating_sub(last)) / (most + 1))
        .unwrap_or(u8::MAX)
        .max(EDGE_RAMP_RISE);
    let (mut rim, mut rising) = (0, 0);
    let mut shadowed = false;
    let mut prev = last;
    for (n, v) in levels.take(EDGE_RAMP_RIM + most + 1).enumerate() {
        if v >= paper {
            return n;
        }
        // At the backing's level, or (once) its shadowed rim under it.
        let level = v.abs_diff(last) <= EDGE_RAMP_RISE;
        let shadow = v.saturating_add(EDGE_RAMP_NOISE) >= last && v < last;
        if rising == 0 && rim < EDGE_RAMP_RIM && (level || (shadow && !shadowed)) {
            rim += 1;
            shadowed |= !level;
        } else if v >= prev.saturating_add(step) && rising < most {
            rising += 1;
        } else {
            return 0;
        }
        prev = v;
    }
    0
}

/// The luma of a face's paper colour, `(299 r + 587 g + 114 b) / 1000`.
fn paper_luma(fp: &crate::geometry::FacePlan) -> u8 {
    let [r, g, b] = fp.paper_rgb();
    let sum = u32::from(r) * 299 + u32::from(g) * 587 + u32::from(b) * 114;
    u8::try_from(sum / 1000).unwrap_or(u8::MAX)
}

/// A counted thumbnail pixel with explained frame pixels lifted.
#[derive(Clone, Copy, Debug)]
struct Lifted {
    /// Its level with the verified backing lifted to paper (`None`: no
    /// backing known).
    unbacked: Option<u8>,
    /// With creases lifted too (`None`: nothing lifted).
    creased: Option<u8>,
    /// The share (0 to 255) of its footprint in a crease band.
    band: u8,
}

/// A counted pixel whose footprint is at most this much in a crease band
/// (0 to 255, about 3 %) has no crease under it.
pub const OFF_BAND: u8 = 8;

/// The thumbnail levels at some counted points of a face.
type LiftedAt<'a> = dyn Fn(&[(usize, usize)]) -> Vec<Lifted> + 'a;

/// The 8-connected groups of `points` (thumbnail pixels of a `w` x `h`
/// image): each point's group and the number of groups.
struct Groups {
    of: Vec<usize>,
    count: usize,
}

fn groups(points: &[(usize, usize)], w: usize, h: usize) -> Groups {
    const NONE: u32 = u32::MAX;
    let mut slot = vec![NONE; w * h];
    for (k, &(x, y)) in points.iter().enumerate() {
        slot[y * w + x] = u32::try_from(k).unwrap_or(NONE);
    }
    let mut of = vec![usize::MAX; points.len()];
    let mut count = 0;
    let mut stack = Vec::new();
    for start in 0..points.len() {
        if of[start] != usize::MAX {
            continue;
        }
        of[start] = count;
        stack.push(start);
        while let Some(k) = stack.pop() {
            let (x, y) = points[k];
            for ny in y.saturating_sub(1)..(y + 2).min(h) {
                for nx in x.saturating_sub(1)..(x + 2).min(w) {
                    let s = slot[ny * w + nx];
                    if s != NONE && of[s as usize] == usize::MAX {
                        of[s as usize] = count;
                        stack.push(s as usize);
                    }
                }
            }
        }
        count += 1;
    }
    Groups { of, count }
}

/// A dark group of the remainder whose darkest pixel is at most this share
/// of the paper level is a stroke of definite ink ...
pub const STROKE_DARK: f64 = 0.6;

/// ... and one this long (mm, the longer side of its box) keeps the side
/// whatever the area limit says. On the real sides judged blank the
/// longest such group is 1.6 mm (2026-12-15, 16 sides); a tick of a few mm
/// is longer.
pub const STROKE_MM: f64 = 3.0;

/// The longest side (mm) of the boxes of the 8-connected groups of the
/// counted `points` left as remainder (`causes`, a `w` x `h` thumbnail
/// `px`) whose darkest pixel is under `darkest`; 0 without one.
fn strongest_stroke(
    points: &[(usize, usize)],
    causes: &[Cause],
    px: &[u8],
    (w, h): (usize, usize),
    darkest: f64,
    mm_per_cell: f64,
) -> f64 {
    let left: Vec<(usize, usize)> = points
        .iter()
        .copied()
        .filter(|&(x, y)| causes[y * w + x] == Cause::Remainder)
        .collect();
    let g = groups(&left, w, h);
    // Per group: box (x0, x1, y0, y1) and darkest level.
    let mut boxes = vec![(usize::MAX, 0, usize::MAX, 0, u8::MAX); g.count];
    for (&(x, y), &k) in left.iter().zip(&g.of) {
        let b = &mut boxes[k];
        *b = (
            b.0.min(x),
            b.1.max(x),
            b.2.min(y),
            b.3.max(y),
            b.4.min(px[y * w + x]),
        );
    }
    boxes
        .iter()
        .filter(|b| f64::from(b.4) <= darkest)
        .map(|b| ((b.1 - b.0).max(b.3 - b.2) + 1) as f64 * mm_per_cell)
        .fold(0.0, f64::max)
}

/// One face's counts from its judged thumbnail (`base`) and, at its
/// counted pixels off the backing, the lifted frames' (`lifted_at`);
/// `mm_per_cell` the length of a thumbnail pixel on the sheet. With the
/// verdict, its strongest stroke ([`strongest_stroke`]).
#[allow(clippy::too_many_lines)]
fn tally(
    base: Vec<u8>,
    (tw, th): (u32, u32),
    page: &thumb::Page,
    mask: Option<&FaceMask>,
    params: &Params,
    mm_per_cell: f64,
    lifted_at: &LiftedAt,
) -> (FaceVerdict, f64) {
    let (w, h) = (tw as usize, th as usize);
    let image = GrayImage::new(tw, th, base);
    let plain = image
        .as_ref()
        .map_or(Verdict::Keep(KeepReason::NoInterior), |img| {
            blank::assess(img, &params.blank)
        });
    let mut out = FaceVerdict {
        blank: false,
        plain,
        scanned: None,
        level: 0,
        interior: 0,
        counted: 0,
        backing: 0,
        crease: 0,
        remainder: 0,
        crease_returned: 0,
        backing_edge: 0,
        edge_returned: 0,
        limit: 0.0,
        detail: None,
    };
    let mut stroke_mm = 0.0;
    let mut causes = vec![Cause::Plain; w * h];
    let mut given_back = vec![false; w * h];
    let level = match plain {
        Verdict::Blank { level, .. } | Verdict::Keep(KeepReason::Ink { level, .. }) => Some(level),
        Verdict::Keep(KeepReason::NotPaper { level }) => {
            out.level = level;
            None
        }
        Verdict::Keep(KeepReason::NoInterior) => None,
    };
    if let (Some(level), Some(img)) = (level, image.as_ref()) {
        let mx = blank::margin_pixels(tw, params.blank.margin);
        let my = blank::margin_pixels(th, params.blank.margin);
        let (iw, ih) = (w.saturating_sub(2 * mx), h.saturating_sub(2 * my));
        out.level = level;
        out.interior = iw as u64 * ih as u64;
        out.limit = params.blank.max_dark_fraction * out.interior as f64;
        let below = f64::from(level) * params.blank.dark_ratio;
        let dark = |v: u8| f64::from(v) < below;
        let (sx, sy) = (
            f64::from(page.size.0) / f64::from(tw),
            f64::from(page.size.1) / f64::from(th),
        );
        let px = img.pixels();
        let mut points = Vec::new();
        for y in my..my + ih {
            for x in mx..mx + iw {
                let i = y * w + x;
                if !dark(px[i]) {
                    continue;
                }
                out.counted += 1;
                let on_backing = mask.is_some_and(|mk| {
                    // The thumbnail pixel's centre on the page.
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let (u, v) = (
                        ((x as f64 + 0.5) * sx) as u32,
                        ((y as f64 + 0.5) * sy) as u32,
                    );
                    mk.at(u, v) == Cover::Backing
                });
                if on_backing {
                    out.backing += 1;
                    causes[i] = Cause::Backing;
                } else {
                    points.push((x, y));
                }
            }
        }
        let lifted = lifted_at(&points);
        // Still dark with nothing lifted: `None` keeps the base's dark.
        let still = |v: Option<u8>| v.is_none_or(dark);
        let first: Vec<Cause> = lifted
            .iter()
            .map(|l| {
                if !still(l.unbacked) {
                    Cause::Backing
                } else if !still(l.creased) {
                    Cause::Crease
                } else {
                    Cause::Remainder
                }
            })
            .collect();
        // Marks are whole: a dark group holding a pixel left unexplained
        // outside every crease band is a mark, and none of the group is
        // explained.
        let groups = groups(&points, w, h);
        let mut free = vec![false; groups.count];
        for ((cause, l), &g) in first.iter().zip(&lifted).zip(&groups.of) {
            if *cause == Cause::Remainder && l.band <= OFF_BAND {
                free[g] = true;
            }
        }
        for ((&(x, y), first_cause), &g) in points.iter().zip(first).zip(&groups.of) {
            let cause = match first_cause {
                Cause::Backing if free[g] => {
                    out.edge_returned += 1;
                    Cause::Remainder
                }
                Cause::Crease if free[g] => {
                    out.crease_returned += 1;
                    Cause::Remainder
                }
                c => c,
            };
            match cause {
                Cause::Backing => {
                    out.backing += 1;
                    out.backing_edge += 1;
                }
                Cause::Crease => out.crease += 1,
                _ => out.remainder += 1,
            }
            if cause != first_cause {
                given_back[y * w + x] = true;
            }
            causes[y * w + x] = cause;
        }
        stroke_mm = strongest_stroke(
            &points,
            &causes,
            px,
            (w, h),
            f64::from(level) * STROKE_DARK,
            mm_per_cell,
        );
        out.blank = params.blank.max_dark_fraction > 0.0
            && out.interior > 0
            && (out.remainder as f64 / out.interior as f64) < params.blank.max_dark_fraction
            && stroke_mm < STROKE_MM;
    }
    if params.detail {
        out.detail = image.map(|thumbnail| FaceDetail {
            thumbnail,
            causes,
            given_back,
        });
    }
    (out, stroke_mm)
}

#[cfg(test)]
mod tests;
