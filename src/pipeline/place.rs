//! Each sheet placed on its page before anything reads it
//! (`page_geometry` `mac`; [`crate::geometry`]).
//!
//! The scanner's two frames of a sheet are decoded, planned together
//! ([`plan_sheet`], with the configured paper size as the target) and each
//! face rendered onto its page ([`render`]). The rendered page, encoded
//! again as a JPEG at [`PAGE_QUALITY`], is what every later stage of the
//! job works on: the upright turn ([`crate::orient`]) and the page
//! pictures ([`crate::pageimage`]); the blank check's pixel rule, Apple
//! Vision and the readers.
//! The scanner's JPEG is kept as it came with the plan's map and paper
//! colour ([`Placed::placement`]): a page stored as received embeds its
//! bytes unchanged, drawn through that map and clipped to the page over the
//! paper colour ([`crate::pdf::PdfWriter::add_placed_page`]).
//!
//! A sheet that cannot be planned or rendered ([`Outcome::Failed`]) is
//! processed as scanned, as with `page_geometry` `none`: the caller keeps
//! its sides' own JPEGs. Nothing here reads or reports what a page says:
//! [`Report`] is numbers and kinds only.

use std::fmt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use crate::geometry::{Container, Face, SheetPlan, StandardSize, plan_sheet, render};
use crate::imageio::{DecodedImage, RgbaImage, jpeg_of_pixels};
use crate::pdf::Placement;

/// The JPEG quality (`ImageIO`'s scale, 0 to 1) of a rendered page: the
/// working copy every later stage reads, as the crops the readers are sent
/// ([`super::crop::SHOWN_JPEG_QUALITY`]). Its error is far below the
/// scanner's own compression at the default quality 50.
pub const PAGE_QUALITY: f64 = 0.95;

/// The most sheets placed at once: each holds both frames decoded, a
/// rendered page and its encoding, about 140 MB for a Letter sheet at
/// 300 dpi.
pub const MAX_THREADS: usize = 4;

/// One face placed on its page.
#[derive(Debug, Clone, PartialEq)]
pub struct Placed {
    /// The rendered page as scanned, a JPEG at [`PAGE_QUALITY`] with no
    /// orientation tag: what the page pictures are made from.
    pub page: Vec<u8>,
    /// The page's size and the map from the scanner's frame onto it.
    pub placement: Placement,
}

impl Placed {
    /// The page the readers read: [`Placed::page`].
    #[must_use]
    pub fn read_page(&self) -> &[u8] {
        &self.page
    }
}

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

/// A sheet placed: its faces and its report.
#[derive(Debug, Clone)]
pub struct PlacedSheet {
    pub front: Placed,
    pub back: Option<Placed>,
    pub report: Report,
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

/// Place `sheets` (frames at `dpi`) on `target` pages, on up to `threads`
/// threads (at most [`MAX_THREADS`]), each result in its sheet's place.
/// Once `stop` is set, no more sheet is started.
#[must_use]
pub fn place_sheets(
    sheets: &[Sheet<'_>],
    dpi: f64,
    target: StandardSize,
    threads: usize,
    stop: Option<&AtomicBool>,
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
                        std::panic::catch_unwind(|| place_sheet(*sheet, dpi, target))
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

/// Place one sheet (see the module documentation).
///
/// # Errors
/// Why the sheet could not be decoded, planned, rendered or encoded.
pub fn place_sheet(
    sheet: Sheet<'_>,
    dpi: f64,
    target: StandardSize,
) -> Result<PlacedSheet, String> {
    let started = Instant::now();
    objc2::rc::autoreleasepool(|_| {
        let front_frame = frame(sheet.front).map_err(|e| format!("front: {e}"))?;
        let back_frame = sheet
            .back
            .map(frame)
            .transpose()
            .map_err(|e| format!("back: {e}"))?;
        let plan = plan_sheet(&front_frame, back_frame.as_ref(), dpi, Some(target))
            .map_err(|e| e.to_string())?;
        let front = face(&front_frame, &plan, Face::Front)?;
        let back = back_frame
            .as_ref()
            .map(|b| face(b, &plan, Face::Back))
            .transpose()?;
        let report = Report::of(&plan, started.elapsed().as_secs_f64() * 1000.0);
        Ok(PlacedSheet {
            front,
            back,
            report,
        })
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
    })
}

#[cfg(test)]
pub(crate) mod tests;
