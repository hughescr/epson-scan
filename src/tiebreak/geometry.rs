//! The picture of a dispute: where to cut, how far to enlarge, and which word
//! of the picture is the one in question.
//!
//! The picture shows the disputed word's whole printed line, so that the
//! model reads the word in its surroundings, enlarged until the text is about
//! [`MIN_TEXT_PX`] high and never by more than [`MAX_SCALE`]. [`PageGeometry`]
//! works out one dispute's [`LineCrop`] from Vision's boxes:
//!
//! * the crop is the **union of the line's word boxes** (a word whose box lies
//!   mostly outside its line's box is an outlier and neither stretches the
//!   crop nor can be a target), grown by a margin of [`MARGIN_FACTOR`] x the
//!   page's median line height;
//! * **horizontal** padding is only clamped to the page;
//! * **vertical** padding is clipped so that it never crosses the vertical
//!   extent of a box of another line that overlaps the crop horizontally: it
//!   stops midway in the gap, and lines that touch or overlap get no padding
//!   on that side;
//! * if a box of another line still intersects the crop by more than a
//!   **sliver** ([`SLIVER_FACTOR`] x the median line height, 10 % of a line,
//!   on the smaller side of the intersection), the dispute is not sent: the
//!   picture would show words of another line that the model could take for
//!   the target's neighbours;
//! * a target box that is degenerate (no area, a negative size, not finite),
//!   mostly outside its line's box or mostly outside the page is not sent;
//! * the picture never has a side longer than [`MAX_SIDE`] pixels, white band
//!   included: the enlargement is lowered, down to 1x, until it fits, and a
//!   crop that is too large even at 1x is not sent.
//!
//! The target's own columns, [`LineCrop::mark`], are what the cutter turns
//! into the black bar under the word ([`crate::imageio::Mark`]).

use crate::imageio::{MARK_BAND, Mark, PixelRect};
use crate::pipeline::crop::median_line_height;
use crate::vision;

/// The text height, in pixels, that a picture is enlarged to.
pub const MIN_TEXT_PX: f64 = 48.0;

/// The largest enlargement.
pub const MAX_SCALE: u32 = 4;

/// The crop margin, as a multiple of the page's median line height.
pub const MARGIN_FACTOR: f64 = 0.25;

/// The longest side, in pixels, of a picture after enlargement, including the
/// band under it that carries the black bar.
pub const MAX_SIDE: u32 = 4000;

/// The most that a box of another line may intersect the crop, as a multiple
/// of the page's median line height (taken on the smaller side of the
/// intersection).
pub const SLIVER_FACTOR: f64 = 0.1;

/// The least share of a target's box that must lie inside its line's box and
/// inside the page.
pub const MIN_TARGET_INSIDE: f64 = 0.5;

/// What to cut for one dispute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineCrop {
    /// The rectangle, in the page's pixels.
    pub rect: PixelRect,
    /// The enlargement, 1 to [`MAX_SCALE`].
    pub scale: u32,
    /// The target word's columns (page pixels, inside `rect`).
    pub mark: Mark,
}

/// Why a dispute gets no picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// There is no such line or word, or the line's box is not usable.
    NoBox,
    /// The target's box is degenerate or mostly outside its line or the page.
    BadTarget,
    /// A box of another line intersects the crop by more than a sliver.
    Crowded,
    /// The picture would pass [`MAX_SIDE`] pixels even at 1x.
    TooLarge,
}

/// A box as `[left, top, right, bottom]`.
type Edges = [f64; 4];

fn edges(r: &vision::Rect) -> Edges {
    [r.x, r.y, r.x + r.width, r.y + r.height]
}

/// Whether `e` is finite with a positive width and height.
fn usable(e: &Edges) -> bool {
    e.iter().all(|v| v.is_finite()) && e[2] > e[0] && e[3] > e[1]
}

fn area(e: &Edges) -> f64 {
    (e[2] - e[0]).max(0.0) * (e[3] - e[1]).max(0.0)
}

/// The share of box `a` that lies inside box `b`.
fn share_inside(a: &Edges, b: &Edges) -> f64 {
    let inside = [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ];
    area(&inside) / area(a)
}

/// One page's geometry: the margin and the sliver (from the page's median
/// line height, worked out once) and the usable word boxes of every line.
#[derive(Debug)]
pub struct PageGeometry<'a> {
    page: &'a vision::Page,
    margin: f64,
    sliver: f64,
    /// Per line, the usable word boxes (with the word's index in the line).
    boxes: Vec<Vec<(usize, Edges)>>,
}

impl<'a> PageGeometry<'a> {
    /// The geometry of `page`.
    #[must_use]
    pub fn new(page: &'a vision::Page) -> Self {
        let median = median_line_height(page);
        let boxes = page
            .lines
            .iter()
            .map(|line| {
                let line_box = edges(&line.bounds);
                line.words
                    .iter()
                    .enumerate()
                    .map(|(i, w)| (i, edges(&w.bounds)))
                    .filter(|(_, e)| usable(e) && share_inside(e, &line_box) >= MIN_TARGET_INSIDE)
                    .collect()
            })
            .collect();
        Self {
            page,
            margin: MARGIN_FACTOR * median,
            sliver: SLIVER_FACTOR * median,
            boxes,
        }
    }

    /// The picture for word `word` of line `line` of Vision's page.
    ///
    /// # Errors
    /// A [`Refusal`] says why the dispute gets no picture.
    pub fn crop(&self, line: usize, word: usize) -> Result<LineCrop, Refusal> {
        let page = self.page;
        let l = page.lines.get(line).ok_or(Refusal::NoBox)?;
        let w = l.words.get(word).ok_or(Refusal::NoBox)?;
        let line_box = edges(&l.bounds);
        if !usable(&line_box) {
            return Err(Refusal::NoBox);
        }
        let target = edges(&w.bounds);
        let page_box = [0.0, 0.0, f64::from(page.width), f64::from(page.height)];
        if !usable(&target)
            || share_inside(&target, &line_box) < MIN_TARGET_INSIDE
            || share_inside(&target, &page_box) < MIN_TARGET_INSIDE
        {
            return Err(Refusal::BadTarget);
        }

        // The union of the line's usable words (the target is one of them).
        let words = self.boxes.get(line).map_or(&[][..], Vec::as_slice);
        let union = words.iter().fold(target, |u, (_, e)| {
            [
                u[0].min(e[0]),
                u[1].min(e[1]),
                u[2].max(e[2]),
                u[3].max(e[3]),
            ]
        });

        // The crop's columns: the union grown by the margin, on the page.
        let (x0, x1) = (
            clamp_edge((union[0] - self.margin).floor(), page.width),
            clamp_edge((union[2] + self.margin).ceil(), page.width),
        );
        let (y0, y1) = self.rows(line, &union, (x0, x1));
        if x1 <= x0 || y1 <= y0 {
            return Err(Refusal::BadTarget);
        }
        let rect = PixelRect {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        };

        // Another line's box that still reaches into the crop by more than a
        // sliver: the picture would show part of another line.
        let crop = [f64::from(x0), f64::from(y0), f64::from(x1), f64::from(y1)];
        if self.others(line, crop[0], crop[2]).any(|o| {
            let across = o[2].min(crop[2]) - o[0].max(crop[0]);
            let down = o[3].min(crop[3]) - o[1].max(crop[1]);
            across > 0.0 && down > 0.0 && across.min(down) > self.sliver
        }) {
            return Err(Refusal::Crowded);
        }

        let scale = scale_for(l.bounds.height, rect.width, rect.height).ok_or(Refusal::TooLarge)?;
        // The target's columns, rounded outwards and kept inside the crop.
        let (m0, m1) = (
            clamp_edge(target[0].floor(), page.width).max(x0),
            clamp_edge(target[2].ceil(), page.width).min(x1),
        );
        if m1 <= m0 {
            return Err(Refusal::BadTarget);
        }
        Ok(LineCrop {
            rect,
            scale,
            mark: Mark {
                x: m0,
                width: m1 - m0,
            },
        })
    }

    /// The crop's top and bottom rows: `union` (the line's word boxes) grown
    /// by the margin, cut back by the boxes of other lines above and below
    /// that overlap the columns `x0..x1` so that the padding never crosses
    /// them, and clamped to the page.
    fn rows(&self, line: usize, union: &Edges, (x0, x1): (u32, u32)) -> (u32, u32) {
        let (mut above, mut below) = (self.margin, self.margin);
        let (mut clipped_above, mut clipped_below) = (false, false);
        for other in self.others(line, f64::from(x0), f64::from(x1)) {
            if other[3] <= union[1] {
                // Wholly above: stop midway in the gap.
                let room = (union[1] - other[3]) / 2.0;
                if room < above {
                    (above, clipped_above) = (room, true);
                }
            } else if other[1] < union[1] {
                // Straddles the top edge: touching or overlapping.
                (above, clipped_above) = (0.0, true);
            }
            if other[1] >= union[3] {
                let room = (other[1] - union[3]) / 2.0;
                if room < below {
                    (below, clipped_below) = (room, true);
                }
            } else if other[3] > union[3] {
                (below, clipped_below) = (0.0, true);
            }
        }
        // A clipped edge rounds towards the word (never past the middle of the
        // gap), but never into the word itself; a free edge rounds outwards.
        let top = union[1] - above;
        let bottom = union[3] + below;
        let height = self.page.height;
        (
            clamp_edge(
                if clipped_above {
                    top.ceil().min(union[1].floor())
                } else {
                    top.floor()
                },
                height,
            ),
            clamp_edge(
                if clipped_below {
                    bottom.floor().max(union[3].ceil())
                } else {
                    bottom.ceil()
                },
                height,
            ),
        )
    }

    /// The usable word boxes of the lines other than `line` that overlap the
    /// columns `x0..x1`.
    fn others(&self, line: usize, x0: f64, x1: f64) -> impl Iterator<Item = Edges> + '_ {
        self.boxes
            .iter()
            .enumerate()
            .filter(move |(i, _)| *i != line)
            .flat_map(|(_, words)| words.iter().map(|(_, e)| *e))
            .filter(move |e| e[2] > x0 && e[0] < x1)
    }
}

/// A float edge as a whole pixel inside `0..=limit`; the value is clamped
/// first, so the cast cannot truncate or change sign.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn clamp_edge(value: f64, limit: u32) -> u32 {
    value.clamp(0.0, f64::from(limit)) as u32
}

/// The enlargement for text `text_height` pixels high in a crop of `width` x
/// `height` pixels: the smallest whole factor that makes the text
/// [`MIN_TEXT_PX`] high, at most [`MAX_SCALE`] (that factor too when the height
/// is not usable), lowered until the picture, with the white band under it,
/// is at most [`MAX_SIDE`] on both sides. `None` if even 1x is too large.
#[must_use]
pub fn scale_for(text_height: f64, width: u32, height: u32) -> Option<u32> {
    let wanted = if text_height.is_finite() && text_height > 0.0 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let factor = (MIN_TEXT_PX / text_height)
            .ceil()
            .clamp(1.0, f64::from(MAX_SCALE)) as u32;
        factor
    } else {
        MAX_SCALE
    };
    let fits = (MAX_SIDE / width.max(1)).min(MAX_SIDE.saturating_sub(MARK_BAND) / height.max(1));
    (fits >= 1).then(|| wanted.min(fits))
}

/// The picture for word `word` of line `line` of `page` (a one-off
/// [`PageGeometry`]; use that directly for many disputes of one page).
///
/// # Errors
/// A [`Refusal`] says why the dispute gets no picture.
pub fn line_crop(page: &vision::Page, line: usize, word: usize) -> Result<LineCrop, Refusal> {
    PageGeometry::new(page).crop(line, word)
}
