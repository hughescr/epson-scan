//! Each sheet placed on its page before anything reads it
//! (`page_geometry` `mac`; [`crate::geometry`]).
//!
//! The scanner's two frames of a sheet are decoded, planned together
//! ([`plan_sheet`], with the configured paper size as the target) and each
//! face rendered onto its page ([`render`]). The rendered page, encoded
//! again as a JPEG at [`PAGE_QUALITY`], is what every later stage of the
//! job works on (the blank check's pixel rule, Apple Vision, the readers,
//! the upright turn, [`crate::orient`], and the page pictures,
//! [`crate::pageimage`]) unless show-through removal was asked for and
//! changed the face: they then work on its cleaned page.
//! The scanner's JPEG is kept as it came with the plan's map and paper
//! colour ([`Placed::placement`]): a page stored as received embeds its
//! bytes unchanged, drawn through that map and clipped to the page over the
//! paper colour ([`crate::pdf::PdfWriter::add_placed_page`]), unless the
//! face was cleaned: the job then stores its cleaned page's picture
//! ([`CleanPage::picture`]).
//!
//! A sheet that cannot be planned or rendered ([`Outcome::Failed`]) is
//! processed as scanned, as with `page_geometry` `none`: the caller keeps
//! its sides' own JPEGs. Nothing here reads or reports what a page says:
//! [`Report`] is numbers and kinds only.
//!
//! Asked to (`judge`), a placed sheet with both faces is also given the
//! joint blank decision ([`crate::sheetblank::judge_sheet`]) of its two
//! frames with its plan, from the frames decoded here: no side is decoded
//! twice for it. Its failure (or a panic in it) is the decision's only
//! ([`PlacedSheet::blank`]); the sheet stays placed.
//!
//! Asked to (`clean`, with `bleed_through` `remove`), a placed sheet with
//! both faces also gets its show-through removed ([`crate::showthrough`],
//! the removal the joint decision judged): each changed face's frame is
//! lifted in place and rendered through the plan once more
//! ([`crate::geometry::render_edited`]), its page with exactly the geometry
//! of [`Placed::page`] ([`Placed::cleaned`]: what the pixel rule, Vision,
//! every reader and the PDF's picture read). A failed removal invalidates
//! the joint verdict as well, never the placement. [`clean_pair`] and
//! [`clean_unplaced`] do
//! the same for a sheet not placed (its frames as shown, encoded alike).
//!
//! A cleaned page is encoded twice from the same lifted pixels
//! ([`CleanPage`]): at [`PAGE_QUALITY`] for the readers and for the page
//! pictures the PDF re-encodes, and once more no larger than the scanner's
//! own JPEG of that side ([`picture_jpeg`]) for the picture the PDF stores
//! as received, so a cleaned page costs the PDF no more than the scanner's
//! JPEG it replaces.

use std::fmt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use crate::geometry::{
    Container, Face, SheetPlan, StandardSize, plan_sheet, planned_frame, render, render_edited,
};
use crate::imageio::{DecodedImage, RgbaImage, jpeg_of_pixels};
use crate::pdf::Placement;
use crate::sheetblank::{self, SheetVerdict};
use crate::showthrough::{Cleaning, Stage};

/// The JPEG quality (`ImageIO`'s scale, 0 to 1) of a rendered page: the
/// working copy every later stage reads, as the crops the readers are sent
/// ([`super::crop::SHOWN_JPEG_QUALITY`]). Its error is far below the
/// scanner's own compression at the default quality 50.
pub const PAGE_QUALITY: f64 = 0.95;

/// The highest quality ([`PAGE_QUALITY`]'s scale) [`picture_jpeg`] tries
/// below [`PAGE_QUALITY`]; its first try is half of it, 0.4, about where
/// `ImageIO`'s JPEG of a 300 dpi Letter page is the size of the scanner's
/// at its default quality 50.
pub const PICTURE_TOP_QUALITY: f64 = 0.8;

/// The most encodes [`picture_jpeg`] makes of one page.
pub const PICTURE_TRIES: usize = 4;

/// A face's page with the other face's show-through removed
/// ([`crate::showthrough`]), encoded twice from the same lifted pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct CleanPage {
    /// At [`PAGE_QUALITY`] with no orientation tag: what the production
    /// pixel rule and every reader read, and what the PDF's re-encoded
    /// pictures of the page (`recompressed`, `layered`) are made from and
    /// checked against.
    pub read: Vec<u8>,
    /// No larger than the scanner's JPEG of that side ([`picture_jpeg`]),
    /// with no orientation tag: the page's picture stored as received
    /// (`--pdf-images original`, and a page that falls back to it), whose
    /// size is also what a re-encoded picture must beat.
    pub picture: Vec<u8>,
}

/// `pixels` (`width` x `height`, RGBA) as the JPEG a cleaned page's picture
/// stored as received is ([`CleanPage::picture`]): the highest quality found
/// whose file is no larger than `budget` bytes, the scanner's own JPEG of
/// that side, so the picture costs no more than the JPEG it replaces.
/// `read`, the same pixels at [`PAGE_QUALITY`], is the picture when it fits
/// (no encode); else up to [`PICTURE_TRIES`] encodes bisect the quality
/// between 0 and [`PICTURE_TOP_QUALITY`], first at its middle, and the
/// best that fits is kept (bytes grow with quality, so the bisection
/// closes on the largest quality that fits, to within 0.05). When none
/// fits, the smallest made is kept. A rate rule, not the scanner's quality
/// number: that number is on the scanner's scale, not `ImageIO`'s, and a
/// side file handed to `scand process` does not say it.
///
/// # Errors
/// The encoder's.
pub fn picture_jpeg(
    pixels: &[u8],
    width: u32,
    height: u32,
    read: &[u8],
    budget: usize,
) -> Result<Vec<u8>, crate::imageio::ImageError> {
    if read.len() <= budget {
        return Ok(read.to_vec());
    }
    let (mut low, mut high) = (0.0, PICTURE_TOP_QUALITY);
    let (mut fits, mut smallest): (Option<Vec<u8>>, Option<Vec<u8>>) = (None, None);
    for _ in 0..PICTURE_TRIES {
        let quality = f64::midpoint(low, high);
        let jpeg = jpeg_of_pixels(pixels, width, height, 4, quality)?;
        if jpeg.len() <= budget {
            low = quality;
            fits = Some(jpeg);
        } else {
            high = quality;
            if smallest.as_ref().is_none_or(|s| jpeg.len() < s.len()) {
                smallest = Some(jpeg);
            }
        }
    }
    Ok(fits.or(smallest).unwrap_or_else(|| read.to_vec()))
}

/// The most sheets placed at once: each holds both frames decoded, a
/// rendered page and its encoding, about 140 MB for a Letter sheet at
/// 300 dpi, and about 560 MB more while its joint blank decision and
/// show-through removal run (about 65 MB without the removal).
pub const MAX_THREADS: usize = 4;

/// One face placed on its page.
#[derive(Debug, Clone, PartialEq)]
pub struct Placed {
    /// The rendered page as scanned, a JPEG at [`PAGE_QUALITY`] with no
    /// orientation tag.
    pub page: Vec<u8>,
    /// The page's size and the map from the scanner's frame onto it.
    pub placement: Placement,
    /// The same page with the other face's show-through removed
    /// ([`crate::showthrough`]), with exactly its geometry: what the
    /// production pixel rule, every reader and the page's picture read.
    /// `None` when nothing was removed (or removal was not asked for): they
    /// read [`Placed::page`].
    pub cleaned: Option<CleanPage>,
}

impl Placed {
    /// The page the readers read: [`CleanPage::read`] of
    /// [`Placed::cleaned`], else [`Placed::page`].
    #[must_use]
    pub fn read_page(&self) -> &[u8] {
        self.cleaned.as_ref().map_or(&self.page, |c| &c.read)
    }
}

/// What the show-through removal did on one duplex sheet: numbers and
/// kinds only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CleanReport {
    /// Where the sheet's map came from, the matches it was fitted from and
    /// kept, and their root mean square distance from it (pixels).
    pub stage: Stage,
    pub tiles: usize,
    pub kept: usize,
    pub residual: Option<f64>,
    /// Panels between folds with a map of their own, of all panels.
    pub panels: (usize, usize),
    /// Per face (front, back): the strength of the other face's ghost on
    /// it, the pixels lifted and the levels lifted.
    pub k: [f64; 2],
    pub lifted: [u64; 2],
    pub levels: [f64; 2],
    /// Milliseconds: the removal itself, and lifting, rendering and
    /// encoding the cleaned pages.
    pub ms: f64,
    pub render_ms: f64,
}

impl fmt::Display for CleanReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({} matches, {} kept",
            self.stage, self.tiles, self.kept
        )?;
        if let Some(r) = self.residual {
            write!(f, ", residual {r:.2} px")?;
        }
        f.write_str(")")?;
        if self.panels.1 > 0 {
            write!(
                f,
                ", {} of {} panels on their own fit",
                self.panels.0, self.panels.1
            )?;
        }
        write!(
            f,
            "; strength front {:.3}, back {:.3}; pixels lifted: front {}, back {}; levels: \
             front {:.0}, back {:.0}; {:.0} + {:.0} ms",
            self.k[0],
            self.k[1],
            self.lifted[0],
            self.lifted[1],
            self.levels[0],
            self.levels[1],
            self.ms,
            self.render_ms
        )
    }
}

/// The removal of a sheet, or why it could not be made (a kind, no page
/// content).
pub type Cleaned = Result<CleanReport, String>;

/// The removal of a sheet not placed, and each face's cleaned page
/// (`None` for a face it does not change).
pub type CleanedPages = (CleanReport, [Option<CleanPage>; 2]);

/// What became of a sheet, in numbers: the page's standard size (or a
/// natural page), what it contains, the angle, the reduction and each
/// face's padding rows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Report {
    /// The page's standard size; `None` for a natural page.
    pub class: Option<StandardSize>,
    /// What the page contains.
    pub container: Container,
    /// The paper's angle in the front's frame, degrees.
    pub angle: f64,
    /// `100 (1 - scale)`.
    pub reduction_pct: f64,
    /// The front's padding rows, and the back's.
    pub padding_rows: (u32, Option<u32>),
    /// Milliseconds to decode, plan, render and encode the sheet.
    pub ms: f64,
}

impl Report {
    fn of(plan: &SheetPlan, ms: f64) -> Self {
        Self {
            class: plan.class(),
            container: plan.container(),
            angle: plan.angle(),
            reduction_pct: 100.0 * (1.0 - plan.scale()),
            padding_rows: (
                plan.front().padding_rows(),
                plan.face(Face::Back)
                    .map(crate::geometry::FacePlan::padding_rows),
            ),
            ms,
        }
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let back = self
            .padding_rows
            .1
            .map_or_else(String::new, |rows| format!("/{rows}"));
        write!(
            f,
            "{}, {}, angle {:.2} deg, reduction {:.2} %, padding rows {}{back}, {:.0} ms",
            self.class.map_or("natural", StandardSize::name),
            self.container.name(),
            self.angle,
            self.reduction_pct,
            self.padding_rows.0,
            self.ms
        )
    }
}

/// The joint blank decision of a placed sheet, or why it could not be made
/// (no page content).
pub type Judged = Result<Box<SheetVerdict>, String>;

/// A sheet placed: its faces and its report.
#[derive(Debug, Clone)]
pub struct PlacedSheet {
    pub front: Placed,
    pub back: Option<Placed>,
    pub report: Report,
    /// The joint blank decision of its two frames with its plan, when it
    /// was asked for and the sheet has a back.
    pub blank: Option<Judged>,
    /// The show-through removal, when it was asked for and the sheet has
    /// a back.
    pub cleaning: Option<Cleaned>,
}

/// What [`place_sheets`] did with one sheet.
#[derive(Debug, Clone)]
pub enum Outcome {
    /// Both faces (or the one) are on their pages.
    Placed(Box<PlacedSheet>),
    /// The sheet could not be planned or rendered: why (no page content).
    Failed(String),
    /// Not started: the run was asked to stop.
    Stopped,
}

/// One sheet's frames as the scanner sent them: the front, and the back
/// when the sheet has one.
#[derive(Debug, Clone, Copy)]
pub struct Sheet<'a> {
    pub front: &'a [u8],
    pub back: Option<&'a [u8]>,
}

/// What [`place_sheet`] is asked for besides the placement, for a sheet
/// with a back: its joint blank decision (with these settings), and the
/// show-through removal for the readers.
#[derive(Debug, Clone, Copy, Default)]
pub struct Also<'a> {
    pub judge: Option<&'a sheetblank::Params>,
    pub clean: bool,
}

/// Place `sheets` (frames at `dpi`) on `target` pages, on up to `threads`
/// threads (at most [`MAX_THREADS`]), each result in its sheet's place.
/// Once `stop` is set, no more sheet is started. Each placed sheet with a
/// back also gets what `also` asks for ([`place_sheet`]).
#[must_use]
pub fn place_sheets(
    sheets: &[Sheet<'_>],
    dpi: f64,
    target: StandardSize,
    threads: usize,
    stop: Option<&AtomicBool>,
    also: Also<'_>,
) -> Vec<Outcome> {
    let results: Mutex<Vec<Option<Outcome>>> = Mutex::new(vec![None; sheets.len()]);
    let next = AtomicUsize::new(0);
    let threads = threads.clamp(1, MAX_THREADS).min(sheets.len().max(1));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    let Some(sheet) = sheets.get(i) else { break };
                    let outcome = if stop.is_some_and(|s| s.load(Ordering::SeqCst)) {
                        Outcome::Stopped
                    } else {
                        // A panic (a bug) fails its sheet only.
                        std::panic::catch_unwind(|| place_sheet(*sheet, dpi, target, also))
                            .unwrap_or_else(|_| Err("placing the sheet panicked".to_owned()))
                            .map_or_else(Outcome::Failed, |s| Outcome::Placed(Box::new(s)))
                    };
                    if let Ok(mut slots) = results.lock() {
                        slots[i] = Some(outcome);
                    }
                }
            });
        }
    });
    results
        .into_inner()
        .unwrap_or_default()
        .into_iter()
        .map(|r| r.unwrap_or(Outcome::Stopped))
        .collect()
}

/// Place one sheet (see the module documentation). With a back, what
/// `also` asks for is made once both faces are rendered as scanned, from
/// the frames decoded for the placement: the joint blank decision of the
/// two frames with the plan, and the show-through removal from the same
/// measurement ([`sheetblank::judge_and_clean`]), each face's lifted frame
/// rendered through the plan once more ([`Placed::cleaned`]). The report's
/// time includes neither (the decision's own time is in its verdict, the
/// removal's in its report). A failed removal invalidates the decision:
/// the sheet's pages are read as scanned and kept.
///
/// # Errors
/// Why the sheet could not be decoded, planned, rendered or encoded.
pub fn place_sheet(
    sheet: Sheet<'_>,
    dpi: f64,
    target: StandardSize,
    also: Also<'_>,
) -> Result<PlacedSheet, String> {
    let started = Instant::now();
    objc2::rc::autoreleasepool(|_| {
        let mut front_frame = frame(sheet.front).map_err(|e| format!("front: {e}"))?;
        let mut back_frame = sheet
            .back
            .map(frame)
            .transpose()
            .map_err(|e| format!("back: {e}"))?;
        let plan = plan_sheet(&front_frame, back_frame.as_ref(), dpi, Some(target))
            .map_err(|e| e.to_string())?;
        let mut front = face(&front_frame, &plan, Face::Front)?;
        let mut back = back_frame
            .as_ref()
            .map(|b| face(b, &plan, Face::Back))
            .transpose()?;
        let report = Report::of(&plan, started.elapsed().as_secs_f64() * 1000.0);
        let (mut blank, mut cleaning) = (None, None);
        if let (Some(back_frame), Some(back_page)) = (back_frame.as_mut(), back.as_mut())
            && (also.judge.is_some() || also.clean)
        {
            let params = also.judge.copied().unwrap_or_default();
            let decided = judge_and_clean_frames(
                &front_frame,
                back_frame,
                dpi,
                Some(&plan),
                &params,
                also.clean,
            );
            // A decision on lifted pixels cannot authorise a drop if we
            // could not actually make the matching reader pages.
            let verdict = decided.and_then(|(verdict, removal)| {
                if let Some(removal) = removal {
                    cleaning = Some(Ok(clean_placed(
                        [&mut front_frame, back_frame],
                        &plan,
                        &removal,
                        [&mut front, back_page],
                        [sheet.front.len(), sheet.back.map_or(0, <[u8]>::len)],
                    )?));
                }
                Ok(verdict)
            });
            if also.clean
                && let Err(why) = &verdict
            {
                cleaning = Some(Err(why.clone()));
            }
            if also.judge.is_some() {
                blank = Some(verdict);
            }
        }
        Ok(PlacedSheet {
            front,
            back,
            report,
            blank,
            cleaning,
        })
    })
}

/// The joint blank decision of a sheet's two frames (as scanned) at `dpi`,
/// with `plan` if the sheet was placed.
///
/// # Errors
/// Why the decision could not be made, a panic in it included (a kind, no
/// page content); it is never passed on.
pub fn judge_frames(
    front: &RgbaImage,
    back: &RgbaImage,
    dpi: f64,
    plan: Option<&SheetPlan>,
    params: &sheetblank::Params,
) -> Judged {
    judge_and_clean_frames(front, back, dpi, plan, params, false).map(|(verdict, _)| verdict)
}

/// [`judge_frames`], and with `clean` the show-through removal from the
/// same measurement ([`sheetblank::judge_and_clean`]).
///
/// # Errors
/// As [`judge_frames`].
pub fn judge_and_clean_frames(
    front: &RgbaImage,
    back: &RgbaImage,
    dpi: f64,
    plan: Option<&SheetPlan>,
    params: &sheetblank::Params,
    clean: bool,
) -> Result<(Box<SheetVerdict>, Option<Cleaning>), String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        sheetblank::judge_and_clean(front, back, dpi, plan, params, clean)
    }))
    .map_or_else(
        |_| Err("the joint blank decision panicked".to_owned()),
        |decided| {
            decided
                .map(|(verdict, removal)| (Box::new(verdict), removal))
                .map_err(|e| e.to_string())
        },
    )
}

/// The report of `removal`, with `render_ms` for its pages.
fn report_of(removal: &Cleaning, render_ms: f64) -> CleanReport {
    let faces = [removal.face(0), removal.face(1)];
    CleanReport {
        stage: removal.sheet.stage,
        tiles: removal.sheet.tiles,
        kept: removal.sheet.kept,
        residual: removal.sheet.residual,
        panels: (removal.own_panels(), removal.panels.len()),
        k: faces.map(|f| f.fit.k()),
        lifted: faces.map(|f| f.fit.lifted),
        levels: faces.map(|f| f.fit.levels),
        ms: removal.millis,
        render_ms,
    }
}

/// Each face of a placed sheet that `removal` changes: its frame (the one
/// its face was planned from) lifted in place, rendered through `plan`
/// and encoded as its [`Placed::cleaned`] page, its picture no larger than
/// `scanned[k]` bytes (the face's scanner's JPEG). A panic costs only the
/// removal.
fn clean_placed(
    frames: [&mut RgbaImage; 2],
    plan: &SheetPlan,
    removal: &Cleaning,
    pages: [&mut Placed; 2],
    scanned: [usize; 2],
) -> Cleaned {
    let at = Instant::now();
    // One face: its proof taken before the frame changes, then lifted,
    // rendered and encoded.
    let one = |k: usize, frame: &mut RgbaImage, face: Face| -> Result<Option<CleanPage>, String> {
        if !removal.face(k).changes() {
            return Ok(None);
        }
        let planned = planned_frame(plan, face, frame)
            .ok_or_else(|| "the frame is not the one the sheet was planned from".to_owned())?;
        removal.face(k).apply(frame);
        let page = render_edited(frame, plan, planned).map_err(|e| e.to_string())?;
        clean_page(&page, scanned[k]).map(Some)
    };
    // The two faces side by side; a panic in either costs the removal.
    let [front, back] = frames;
    let made = std::thread::scope(|scope| {
        let back_job = scope.spawn(|| {
            objc2::rc::autoreleasepool(|_| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| one(1, back, Face::Back)))
            })
        });
        let front_made =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| one(0, front, Face::Front)));
        [front_made, back_job.join().unwrap_or_else(Err)]
    });
    let mut out: [Option<CleanPage>; 2] = [None, None];
    for (slot, made) in out.iter_mut().zip(made) {
        *slot = made.unwrap_or_else(|_| Err("the show-through removal panicked".to_owned()))?;
    }
    for (page, cleaned) in pages.into_iter().zip(out) {
        page.cleaned = cleaned;
    }
    Ok(report_of(removal, at.elapsed().as_secs_f64() * 1000.0))
}

/// A cleaned page's pixels encoded as its [`CleanPage`]: at
/// [`PAGE_QUALITY`] for the readers, then its picture no larger than
/// `scanned` bytes ([`picture_jpeg`]), both from these pixels.
fn clean_page(page: &RgbaImage, scanned: usize) -> Result<CleanPage, String> {
    let (pixels, width, height) = (page.pixels(), page.width(), page.height());
    let read = jpeg_of_pixels(pixels, width, height, 4, PAGE_QUALITY).map_err(|e| e.to_string())?;
    let picture = picture_jpeg(pixels, width, height, &read, scanned).map_err(|e| e.to_string())?;
    Ok(CleanPage { read, picture })
}

/// Each face of an unplaced sheet that `removal` changes: its frame (as
/// shown) lifted in place and encoded as its [`CleanPage`] with no
/// orientation tag (the same pixels as shown, the same size), the page the
/// readers read and the picture is made from instead of the side file, its
/// picture no larger than `scanned[k]` bytes (that side file). A panic
/// costs only the removal.
///
/// # Errors
/// Why the pages could not be made (a kind, no page content).
pub fn clean_unplaced(
    frames: [&mut RgbaImage; 2],
    removal: &Cleaning,
    scanned: [usize; 2],
) -> Result<CleanedPages, String> {
    let at = Instant::now();
    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut out: [Option<CleanPage>; 2] = [None, None];
        for (k, frame) in frames.into_iter().enumerate() {
            if removal.face(k).apply(frame) {
                out[k] = Some(clean_page(frame, scanned[k])?);
            }
        }
        Ok::<_, String>(out)
    }));
    let pages = made.unwrap_or_else(|_| Err("the show-through removal panicked".to_owned()))?;
    Ok((
        report_of(removal, at.elapsed().as_secs_f64() * 1000.0),
        pages,
    ))
}

/// The show-through removal of a sheet not placed: its two side files
/// (front, back as scanned) decoded, measured as the joint decision
/// measures them (with no plan) and each changed face encoded as
/// [`clean_unplaced`] makes it.
///
/// # Errors
/// Why the sheet could not be decoded, measured or encoded (a kind, no
/// page content).
pub fn clean_pair(front: &[u8], back: &[u8], dpi: f64) -> Result<CleanedPages, String> {
    objc2::rc::autoreleasepool(|_| {
        let mut f = frame(front).map_err(|e| format!("front: {e}"))?;
        let mut b = frame(back).map_err(|e| format!("back: {e}"))?;
        let params = sheetblank::Params::default();
        let (_, removal) = judge_and_clean_frames(&f, &b, dpi, None, &params, true)?;
        let removal = removal.ok_or_else(String::new)?;
        clean_unplaced([&mut f, &mut b], &removal, [front.len(), back.len()])
    })
}

/// A frame's pixels, as it is shown.
fn frame(jpeg: &[u8]) -> Result<RgbaImage, String> {
    DecodedImage::decode(jpeg)
        .and_then(|d| d.rgba())
        .map_err(|e| e.to_string())
}

/// `face` of `plan` rendered from `image` and encoded.
fn face(image: &RgbaImage, plan: &SheetPlan, face: Face) -> Result<Placed, String> {
    let face_plan = plan
        .face(face)
        .ok_or_else(|| "the sheet was planned without that face".to_owned())?;
    let (to_page, paper_rgb) = (face_plan.to_page(), face_plan.paper_rgb());
    let page = render(image, plan, face).map_err(|e| e.to_string())?;
    let jpeg = jpeg_of_pixels(page.pixels(), page.width(), page.height(), 4, PAGE_QUALITY)
        .map_err(|e| e.to_string())?;
    Ok(Placed {
        page: jpeg,
        placement: Placement {
            width: page.width(),
            height: page.height(),
            to_page,
            paper_rgb,
        },
        cleaned: None,
    })
}

#[cfg(test)]
pub(crate) mod tests;
