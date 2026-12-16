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
//!   on the smaller side of the intersection), the crop is **crowded**: the
//!   picture would show words of another line that the model could take for
//!   the target's neighbours. Without fading the dispute is not sent; with it
//!   (the run's default) the crowding is faded, see "Crowded lines" below;
//! * a target box that is degenerate (no area, a negative size, not finite),
//!   mostly outside its line's box or mostly outside the page is not sent;
//! * the picture never has a side longer than [`MAX_SIDE`] pixels, white band
//!   included: the enlargement is lowered, down to 1x, until it fits, and a
//!   crop that is too large even at 1x is not sent.
//!
//! The target's own columns, [`LineCrop::mark`], are what the cutter turns
//! into the black bar under the word ([`crate::imageio::Mark`]).
//!
//! A **count dispute** (the candidates differ in how many times a character
//! repeats) gets a different picture, [`PageGeometry::count_crop`]: only the
//! word and [`COUNT_CONTEXT_FACTOR`] x the median line height of the line on
//! each side, enlarged until the text is about [`COUNT_TEXT_PX`] high, by at
//! most [`COUNT_MAX_SCALE`]. The question is how many glyphs a run holds,
//! not which word makes sense, so the picture gives the glyphs pixels rather
//! than the line its context: a hosted model scales a large picture down
//! before it looks at it (a whole line at 4x is often several thousand pixels
//! wide), and stars, dots or zeros that are only a few pixels apart after
//! that run together. A narrow picture stays small enough to be seen at the
//! size it is sent. Its framing:
//!
//! * its columns never reach past the line picture's (the line's words and
//!   the margin), so a one-word table cell shows no neighbouring cell that
//!   the line picture leaves out;
//! * its rows are those of the line's words within its columns, padded and
//!   clipped as for a line picture, so a tall word elsewhere on the line
//!   does not stretch it;
//! * while a box of another line crowds it, its side towards that box is
//!   moved to the box's edge, but never closer to the word than the margin;
//! * if it is still crowded, or too large, the last resort is the word's own
//!   columns and margin with the line picture's rows: a part of the line
//!   picture, so a count picture is refused only where the line picture
//!   would be refused too (and is often made where that one is not: its
//!   columns meet fewer other lines).
//!
//! The crowding check, the bar and the size limits are as for a line picture.
//!
//! # Crowded lines
//!
//! A picture that another line crowds (lines set close together, a small
//! label printed over a form field, a line of another column beside this
//! one) is not refused when the caller asks for fading
//! ([`PageGeometry::picture`] with `dim`, the tiebreaker's
//! [`Options::dim_crowded`](super::Options::dim_crowded)): the parts of
//! each crowding box inside the picture are faded to light grey
//! ([`crate::imageio::DecodedImage::crop_png_marked_dimmed`]), except within
//! [`DIM_PROTECT_FACTOR`] x the median line height of the line's own word
//! boxes, so the line stands out and its own ink is never faded. Only whole
//! pixels are faded (each piece's edges are rounded inwards). If more than a
//! sliver of a crowding box would stay unfaded, inside that protected halo
//! (a box that covers one of the line's own words is in it) or lost to the
//! rounding, the dispute is still not sent ([`Refusal::Crowded`]); so is one
//! whose fading would take more than [`MAX_DIMS`] rectangles. The frame, the
//! bar and the enlargement are those of the picture without fading.
//!
//! Fading is presentation, not redaction: the faded ink is still in the
//! picture, lighter, and is sent with it. With fading on, some pictures that
//! another line crowds are sent that would be refused without it.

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

/// The text height, in pixels, that a count dispute's picture is enlarged
/// to: twice a line picture's.
pub const COUNT_TEXT_PX: f64 = 96.0;

/// The largest enlargement of a count dispute's picture (the cutter's own
/// limit, [`crate::imageio::MAX_SCALE`]).
pub const COUNT_MAX_SCALE: u32 = 8;

/// How much of the line a count dispute's picture shows on each side of the
/// word, as a multiple of the page's median line height (about two
/// characters).
pub const COUNT_CONTEXT_FACTOR: f64 = 1.0;

/// The most rounds of narrowing a count dispute's picture away from
/// crowding boxes before the last resort (see [`PageGeometry::count_crop`]).
const COUNT_ROUNDS: usize = 32;

/// How far around each of the line's own word boxes nothing is faded, as a
/// multiple of the page's median line height (the block masks' own halo,
/// [`crate::pipeline::crop::mask::OWN_HALO`]): the ascenders, descenders
/// and punctuation just outside Vision's tight boxes.
pub const DIM_PROTECT_FACTOR: f64 = 0.15;

/// The most rectangles one picture fades; a picture that would need more
/// stays crowded.
pub const MAX_DIMS: usize = 256;

/// How a picture is framed and enlarged.
#[derive(Debug, Clone, Copy)]
struct Shape {
    /// Columns on each side of the target, as a multiple of the median line
    /// height; `None`: the whole line and the margin.
    around: Option<f64>,
    /// The text height to enlarge to.
    text_px: f64,
    /// The largest enlargement.
    max_scale: u32,
}

const LINE: Shape = Shape {
    around: None,
    text_px: MIN_TEXT_PX,
    max_scale: MAX_SCALE,
};

const COUNT: Shape = Shape {
    around: Some(COUNT_CONTEXT_FACTOR),
    text_px: COUNT_TEXT_PX,
    max_scale: COUNT_MAX_SCALE,
};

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
    median: f64,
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
            median,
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
        self.frame(line, word, LINE, false).map(|(crop, _)| crop)
    }

    /// The picture of word `word` of line `line`: [`Self::count_crop`] for
    /// a count dispute (`count`), else [`Self::crop`]. With `dim`, a picture
    /// that another line crowds is made all the same where the crowding can
    /// be faded (see the module docs, "Crowded lines"): the second value is
    /// then the rectangles to fade, else it is empty.
    ///
    /// # Errors
    /// A [`Refusal`] says why the dispute gets no picture.
    pub fn picture(
        &self,
        line: usize,
        word: usize,
        count: bool,
        dim: bool,
    ) -> Result<(LineCrop, Vec<PixelRect>), Refusal> {
        self.frame(line, word, if count { COUNT } else { LINE }, dim)
    }

    /// The picture of a count dispute for word `word` of line `line`: the
    /// word with a little of the line on each side, enlarged more than a line
    /// picture (see the module docs). Refused only where [`Self::crop`] is
    /// refused too.
    ///
    /// # Errors
    /// A [`Refusal`] says why the dispute gets no picture.
    pub fn count_crop(&self, line: usize, word: usize) -> Result<LineCrop, Refusal> {
        self.frame(line, word, COUNT, false).map(|(crop, _)| crop)
    }

    fn frame(
        &self,
        line: usize,
        word: usize,
        shape: Shape,
        dim: bool,
    ) -> Result<(LineCrop, Vec<PixelRect>), Refusal> {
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

        // The line picture's columns: the union grown by the margin, on the
        // page; its rows: the union's, padded and clipped.
        let line_columns = self.columns(union[0] - self.margin, union[2] + self.margin);
        let line_rows = self.rows(line, &union, line_columns);
        let Some(factor) = shape.around else {
            let rect = rectangle(line_columns, line_rows).ok_or(Refusal::BadTarget)?;
            let dims = self.uncrowd(line, rect, dim)?;
            return Ok((self.finish(l, &target, rect, shape)?, dims));
        };

        // A count picture: the target and its context, never wider than the
        // line picture, and narrowed towards the target's own box and margin
        // while a box of another line crowds it.
        let least = (target[0] - self.margin, target[2] + self.margin);
        let (mut left, mut right) = (
            (target[0] - factor * self.median)
                .max(union[0] - self.margin)
                .min(least.0),
            (target[2] + factor * self.median)
                .min(union[2] + self.margin)
                .max(least.1),
        );
        // Each round moves an edge past a crowding box, to that box's edge
        // or to `least`, or ends; past the bound, the last resort below.
        for _ in 0..COUNT_ROUNDS {
            let columns = self.columns(left, right);
            // The rows of the line's words within these columns.
            let own = words
                .iter()
                .filter(|(_, e)| e[2] > f64::from(columns.0) && e[0] < f64::from(columns.1))
                .fold(target, |u, (_, e)| {
                    [
                        u[0].min(e[0]),
                        u[1].min(e[1]),
                        u[2].max(e[2]),
                        u[3].max(e[3]),
                    ]
                });
            let Some(rect) = rectangle(columns, self.rows(line, &own, columns)) else {
                break;
            };
            let (mut narrower_left, mut narrower_right) = (left, right);
            let mut crowded = false;
            for o in self.crowding(line, rect) {
                crowded = true;
                if o[0] >= target[2] {
                    narrower_right = narrower_right.min(o[0].floor());
                } else if o[2] <= target[0] {
                    narrower_left = narrower_left.max(o[2].ceil());
                }
            }
            if !crowded {
                if let Ok(crop) = self.finish(l, &target, rect, shape) {
                    return Ok((crop, Vec::new()));
                }
                break;
            }
            let (narrower_left, narrower_right) =
                (narrower_left.min(least.0), narrower_right.max(least.1));
            if (narrower_left, narrower_right) == (left, right) {
                break;
            }
            (left, right) = (narrower_left, narrower_right);
        }
        // The last resort: the target's own columns and margin with the line
        // picture's rows, a part of the line picture, so a count picture is
        // never refused where the line picture is not.
        let rect =
            rectangle(self.columns(least.0, least.1), line_rows).ok_or(Refusal::BadTarget)?;
        let dims = self.uncrowd(line, rect, dim)?;
        Ok((self.finish(l, &target, rect, shape)?, dims))
    }

    /// For a picture `rect` of line `line`: nothing to fade if no other
    /// line crowds it; else, with `dim`, the rectangles to fade (see the
    /// module docs, "Crowded lines"; they may overlap), or
    /// [`Refusal::Crowded`] when more than a sliver of a crowding box would
    /// stay unfaded (in the line's own protected zone, or lost to rounding
    /// to whole pixels), or the fading would take more than [`MAX_DIMS`]
    /// rectangles.
    fn uncrowd(&self, line: usize, rect: PixelRect, dim: bool) -> Result<Vec<PixelRect>, Refusal> {
        let mut crowding = self.crowding(line, rect).peekable();
        if crowding.peek().is_none() {
            return Ok(Vec::new());
        }
        if !dim {
            return Err(Refusal::Crowded);
        }
        let crop = [
            f64::from(rect.x),
            f64::from(rect.y),
            f64::from(rect.x + rect.width),
            f64::from(rect.y + rect.height),
        ];
        let grow = DIM_PROTECT_FACTOR * self.median;
        let own = self.boxes.get(line).map_or(&[][..], Vec::as_slice);
        let protected: Vec<Edges> = own
            .iter()
            .map(|(_, e)| [e[0] - grow, e[1] - grow, e[2] + grow, e[3] + grow])
            .collect();
        // More than a sliver across, both ways.
        let fat = |r: &Edges| (r[2] - r[0]).min(r[3] - r[1]) > self.sliver;
        let mut dims = Vec::new();
        for o in crowding {
            let Some(inside) = intersection(&o, &crop) else {
                continue;
            };
            // What fading leaves of the crowding box: the part inside the
            // protected halo of the line's own words (a box that covers a
            // word of the line is in it too). More than a sliver of another
            // line's ink would stay in plain view: the picture stays
            // crowded.
            let kept: Vec<Edges> = protected
                .iter()
                .filter_map(|p| intersection(&inside, p))
                .collect();
            if kept.iter().any(fat)
                || kept
                    .iter()
                    .enumerate()
                    .any(|(i, a)| kept[i + 1..].iter().any(|b| joined(a, b).iter().any(fat)))
            {
                return Err(Refusal::Crowded);
            }
            let mut pieces = vec![inside];
            for p in &protected {
                pieces = pieces.iter().flat_map(|q| subtract(q, p)).collect();
                if pieces.len() > MAX_DIMS {
                    return Err(Refusal::Crowded);
                }
            }
            for piece in &pieces {
                // Whole pixels only: what rounding inwards loses stays
                // unfaded, and must be a sliver too.
                match inner_pixels(piece) {
                    Some(r) => {
                        let whole = [
                            f64::from(r.x),
                            f64::from(r.y),
                            f64::from(r.x) + f64::from(r.width),
                            f64::from(r.y) + f64::from(r.height),
                        ];
                        if subtract(piece, &whole).iter().any(fat) {
                            return Err(Refusal::Crowded);
                        }
                        dims.push(r);
                    }
                    None if fat(piece) => return Err(Refusal::Crowded),
                    None => {}
                }
            }
            if dims.len() > MAX_DIMS {
                return Err(Refusal::Crowded);
            }
        }
        Ok(dims)
    }

    /// The columns from `left` to `right`, rounded outwards, on the page.
    fn columns(&self, left: f64, right: f64) -> (u32, u32) {
        (
            clamp_edge(left.floor(), self.page.width),
            clamp_edge(right.ceil(), self.page.width),
        )
    }

    /// The boxes of lines other than `line` that reach into `rect` by more
    /// than a sliver: a picture of it would show part of another line.
    fn crowding(&self, line: usize, rect: PixelRect) -> impl Iterator<Item = Edges> + '_ {
        let crop = [
            f64::from(rect.x),
            f64::from(rect.y),
            f64::from(rect.x + rect.width),
            f64::from(rect.y + rect.height),
        ];
        self.others(line, crop[0], crop[2]).filter(move |o| {
            let across = o[2].min(crop[2]) - o[0].max(crop[0]);
            let down = o[3].min(crop[3]) - o[1].max(crop[1]);
            across > 0.0 && down > 0.0 && across.min(down) > self.sliver
        })
    }

    /// The picture of `rect` (not crowded) for the target box `target` of
    /// line `l`: its enlargement and the target's mark.
    fn finish(
        &self,
        l: &vision::Line,
        target: &Edges,
        rect: PixelRect,
        shape: Shape,
    ) -> Result<LineCrop, Refusal> {
        let scale = scale_to(
            l.bounds.height,
            rect.width,
            rect.height,
            shape.text_px,
            shape.max_scale,
        )
        .ok_or(Refusal::TooLarge)?;
        // The target's columns, rounded outwards and kept inside the crop.
        let width = self.page.width;
        let (m0, m1) = (
            clamp_edge(target[0].floor(), width).max(rect.x),
            clamp_edge(target[2].ceil(), width).min(rect.x + rect.width),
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

/// The overlap of boxes `a` and `b`, or `None` if they do not overlap.
fn intersection(a: &Edges, b: &Edges) -> Option<Edges> {
    let r = [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ];
    (r[2] > r[0] && r[3] > r[1]).then_some(r)
}

/// The rectangles that boxes `a` and `b` cover together beyond either one
/// when they overlap or touch: the band of rows both cover, across the
/// columns of both, and the band of columns both cover, down the rows of
/// both. Empty when they neither overlap nor touch.
fn joined(a: &Edges, b: &Edges) -> Vec<Edges> {
    let columns_meet = a[0] <= b[2] && b[0] <= a[2];
    let rows_meet = a[1] <= b[3] && b[1] <= a[3];
    if !(columns_meet && rows_meet) {
        return Vec::new();
    }
    [
        [
            a[0].min(b[0]),
            a[1].max(b[1]),
            a[2].max(b[2]),
            a[3].min(b[3]),
        ],
        [
            a[0].max(b[0]),
            a[1].min(b[1]),
            a[2].min(b[2]),
            a[3].max(b[3]),
        ],
    ]
    .into_iter()
    .filter(|r| r[2] > r[0] && r[3] > r[1])
    .collect()
}

/// Box `a` without box `b`: at most four boxes that do not overlap (the
/// parts above and below `b` full width, then those left and right of it).
fn subtract(a: &Edges, b: &Edges) -> Vec<Edges> {
    let Some(cut) = intersection(a, b) else {
        return vec![*a];
    };
    [
        [a[0], a[1], a[2], cut[1]],
        [a[0], cut[3], a[2], a[3]],
        [a[0], cut[1], cut[0], cut[3]],
        [cut[2], cut[1], a[2], cut[3]],
    ]
    .into_iter()
    .filter(|r| r[2] > r[0] && r[3] > r[1])
    .collect()
}

/// The whole pixels inside box `e` (its edges rounded inwards, so a faded
/// rectangle never reaches past the box), or `None` if no whole pixel is.
fn inner_pixels(e: &Edges) -> Option<PixelRect> {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let edge = |v: f64| v.clamp(0.0, f64::from(u32::MAX)) as u32;
    let (x0, y0, x1, y1) = (
        edge(e[0].ceil()),
        edge(e[1].ceil()),
        edge(e[2].floor()),
        edge(e[3].floor()),
    );
    rectangle((x0, x1), (y0, y1))
}

/// The rectangle of `columns` and `rows`, or `None` if it is empty.
fn rectangle((x0, x1): (u32, u32), (y0, y1): (u32, u32)) -> Option<PixelRect> {
    (x1 > x0 && y1 > y0).then(|| PixelRect {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    })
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
    scale_to(text_height, width, height, MIN_TEXT_PX, MAX_SCALE)
}

/// [`scale_for`] with the text height `text_px` to reach and the largest
/// factor `max_scale` given.
fn scale_to(
    text_height: f64,
    width: u32,
    height: u32,
    text_px: f64,
    max_scale: u32,
) -> Option<u32> {
    let wanted = if text_height.is_finite() && text_height > 0.0 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let factor = (text_px / text_height)
            .ceil()
            .clamp(1.0, f64::from(max_scale)) as u32;
        factor
    } else {
        max_scale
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
