//! The fidelity guard: draw a page's stored picture the way a viewer does,
//! at scan resolution, and compare it with the scan.
//!
//! [`compose`] draws the layers in their order (the background stretched
//! over the page with bilinear interpolation, the picture regions at their
//! place, each ink's colour through its mask: all of it where a stencil is
//! set, each pixel's share of it blended over what is below through a soft
//! mask, as `CoreGraphics` draws an `/SMask`), from the decoded files
//! that go into the PDF, so a fault in any coder shows. [`check`] compares
//! that drawing with the scan in three ways.
//!
//! **Halved page** (2 x 2 averages: sensor grain is not detail, and the
//! halving is the same for both):
//!
//! - **tile structure:** the structural similarity (SSIM) of the luminance in
//!   every tile of [`TILE`] x [`TILE`] halved pixels (about 5 mm at 300 dpi),
//!   the mean over the page and the worst tile;
//! - **tile tone and colour:** the largest difference of a tile's mean
//!   luminance and of its mean colour (blue and red difference from the
//!   luminance);
//! - **marks:** groups of pixels clearly darker than their surroundings
//!   ([`INK_DELTA`] under the local mean, 8-connected, at least
//!   [`MIN_GROUP`] pixels), on the scan and on the drawing. A group of the
//!   scan is *lost* when the drawing keeps less than [`KEPT`] of its
//!   darkness in all, *thinned* when more than [`Bounds::max_group_loss`] of
//!   its pixels keep less than half their darkness (within one halved pixel:
//!   the drawing may be a pixel off); a group of the drawing is *added* or
//!   *thickened* by the same measures the other way round (ink drawn where
//!   the scan has none: a filled counter, a bridge between letters). A
//!   group's colour, weighed by its darkness, must stay within
//!   [`Bounds::max_group_colour`] of the scan's (a thin red pen stroke drawn
//!   black, a colour snapped to another ink).
//!
//! **Word boxes, at full resolution** (where digits live): inside every word
//! box of the text layer, grown as the ink finder grows it, each pixel's
//! darkness and lightness against the mean of the window around it, and its
//! colour against the window's mean colour, on both images. A pixel of the
//! scan [`BOX_DELTA`] or more darker (or lighter: white on a dark ground)
//! than its window, and at least half as dark as the darkest pixel near it
//! (the core of a stroke, not its rim), is *lost* when no pixel of the
//! drawing within one pixel of it keeps half that darkness; a pixel of the
//! drawing is *gained* the other way round, where the scan has less than
//! half of [`BOX_DELTA`]. A pixel of the scan [`BOX_COLOUR`] or more away
//! from its window's colour is *recoloured* when no pixel of the drawing
//! within one pixel is within half that distance of its colour (and
//! likewise for colour the drawing gains). Faint marks (yellow and pastel
//! text, faded thermal print) are checked here at a delta a third of the
//! halved page's. A box fails when a group of such pixels (8-connected, at
//! least [`BOX_MIN_CLUSTER`]) is larger than [`Bounds::max_box_cluster`] of
//! the square of the word's height (a stroke grows with the text's height
//! and weight): a stroke of a digit gone, a counter filled, a word moved.
//!
//! **Colour at the scale of a stroke** ([`Settings::fringe`]): every colour
//! measure takes the scan's colour with its red and blue moved back onto
//! its green ([`registered`]: a scanner's lens draws them a fraction of a
//! pixel to either side of a black stroke, orange on one side and blue on
//! the other), and the word boxes compare colour as means over small
//! squares. Neutral ink drawn neutral passes; a word, line or block drawn in
//! another colour does not.
//!
//! A page passes when every measure is within [`Bounds`]; [`check_places`]
//! also says where it does not, for the encoder's repair.

use std::fmt;

use super::ink;
use super::raster::{Bitmap, Small, Stretch};
use super::regions::Rect;
use super::{Params, TextBox, verify};

/// Tile side, in halved pixels.
pub const TILE: usize = 32;
/// How much darker than its surroundings (the mean of a square of
/// `2 * MEAN_RADIUS + 1` halved pixels) a halved pixel must be to count as
/// a mark here.
pub const INK_DELTA: f32 = 30.0;
/// Half the side of the window of the local mean, in halved pixels.
pub const MEAN_RADIUS: usize = 12;
/// The smallest group of mark pixels (halved) that is checked.
pub const MIN_GROUP: u32 = 3;
/// The fraction of a group's darkness the other image must keep.
pub const KEPT: f32 = 0.5;
/// The smallest group (halved pixels) whose thinning, thickening and colour
/// are judged: a smaller group has too few pixels for a share.
pub const SHARE_GROUP: u32 = 12;
/// How much darker or lighter than its window a full-resolution pixel of a
/// word box must be to be checked.
pub const BOX_DELTA: f32 = 12.0;
/// How far from its window's colour (blue and red differences, as a
/// distance) a full-resolution pixel of a word box must be to be checked.
pub const BOX_COLOUR: f32 = 24.0;

/// What a page must reach to pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    /// The worst tile's SSIM must be at least this.
    pub min_tile_ssim: f32,
    /// The largest difference of a tile's mean luminance.
    pub max_tile_tone: f32,
    /// The largest difference of a tile's mean colour.
    pub max_tile_colour: f32,
    /// At most this many marks of the scan may be lost, and of the drawing
    /// added.
    pub max_lost: usize,
    /// The largest share of a mark's pixels that may lose (or, on the
    /// drawing, gain) half their darkness.
    pub max_group_loss: f32,
    /// The largest difference of a mark's colour.
    pub max_group_colour: f32,
    /// The largest group of lost, gained or recoloured pixels in a word box
    /// (darkness lost, gained; lightness lost, gained; colour), in squares
    /// of the word box's height (groups under [`BOX_MIN_CLUSTER`] pixels are
    /// not counted).
    pub max_box_cluster: [f32; BOX_KINDS],
    /// The reading check ([`verify`]).
    pub reading: verify::Bounds,
}

/// The kinds of word-box pixels [`check`] counts.
pub const BOX_KINDS: usize = 5;

/// Groups of changed word-box pixels smaller than this are not counted
/// (sensor grain, a pixel of a stroke's rim).
pub const BOX_MIN_CLUSTER: u32 = 6;

/// Their names, in order (for reports).
pub const BOX_KIND_NAMES: [&str; BOX_KINDS] = [
    "dark lost",
    "dark gained",
    "light lost",
    "light gained",
    "colour",
];

/// The bounds the encoder uses (measured on the synthetic pages; see
/// DESIGN.md, "Page pictures").
pub const BOUNDS: Bounds = Bounds {
    min_tile_ssim: 0.5,
    max_tile_tone: 16.0,
    max_tile_colour: 14.0,
    max_lost: 0,
    max_group_loss: 0.5,
    max_group_colour: 30.0,
    max_box_cluster: [0.015, 0.015, 0.015, 0.015, 0.03],
    reading: verify::Bounds {
        max_digits_changed: 0,
        max_missed_free: 2,
        max_missed_share: 0.04,
    },
};

/// The guard's sizes in pixels for a scan of a given resolution: the
/// constants above ([`TILE`], [`MEAN_RADIUS`], [`MIN_GROUP`],
/// [`SHARE_GROUP`], [`BOX_MIN_CLUSTER`]) are for 300 dpi, and lengths scale
/// with the resolution, areas with its square ([`Sizes::at`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sizes {
    /// Tile side, in halved pixels.
    pub tile: usize,
    /// Half the side of the window of the marks' local mean, in halved
    /// pixels.
    pub mean_radius: usize,
    /// The smallest group of mark pixels (halved) that is checked.
    pub min_group: u32,
    /// The smallest group (halved pixels) whose thinning, thickening and
    /// colour are judged.
    pub share_group: u32,
    /// Groups of changed word-box pixels smaller than this are not counted.
    pub box_min_cluster: u32,
}

impl Sizes {
    /// The sizes at 300 dpi.
    pub const AT_300: Sizes = Sizes {
        tile: TILE,
        mean_radius: MEAN_RADIUS,
        min_group: MIN_GROUP,
        share_group: SHARE_GROUP,
        box_min_cluster: BOX_MIN_CLUSTER,
    };

    /// The sizes at `dpi` (those of 300 dpi exactly at 300 dpi).
    #[must_use]
    pub fn at(dpi: f64) -> Self {
        let scale = dpi / 300.0;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let scaled = |n: f64| (n.round().max(1.0)) as usize;
        let length = |n: usize| {
            #[allow(clippy::cast_precision_loss)]
            let n = n as f64;
            scaled(n * scale)
        };
        let area = |n: u32| u32::try_from(scaled(f64::from(n) * scale * scale)).unwrap_or(u32::MAX);
        Self {
            tile: length(TILE),
            mean_radius: length(MEAN_RADIUS),
            min_group: area(MIN_GROUP),
            share_group: area(SHARE_GROUP),
            box_min_cluster: area(BOX_MIN_CLUSTER),
        }
    }
}

/// How [`check`] measures a page of a given resolution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The sizes in pixels ([`Sizes`]).
    pub sizes: Sizes,
    /// Half the side of the window of the word-box comparison, in scan
    /// pixels.
    pub window: usize,
    /// The scale of the colour comparisons, in scan pixels (0: pixel by
    /// pixel, the scan's colour as it is). A scanner's lens draws the red
    /// and blue of a black stroke a fraction of a pixel to either side of
    /// its green (orange on one side, blue on the other), and JPEG's halved
    /// colour spreads that by a pixel: colour of the scan that the ink does
    /// not have. So the scan's red and blue are first moved back onto its
    /// green, by at most `fringe` pixels ([`registered`]), for every colour
    /// measure; and a word box's colours are then compared as means over
    /// squares of `2 fringe + 1` pixels, where what is left of a fringe
    /// cancels and a word or line of another colour does not.
    pub fringe: usize,
    /// What a page must reach ([`check_places`] gives the places that do
    /// not).
    pub bounds: Bounds,
}

impl Settings {
    /// The settings of `params`.
    #[must_use]
    pub fn of(params: &Params) -> Self {
        Self {
            sizes: params.guard_sizes,
            window: params.guard_window,
            fringe: params.guard_fringe,
            bounds: params.bounds,
        }
    }
}

/// The decoded parts of a stored page picture.
pub enum Drawing<'a> {
    /// One image the size of the page (four bytes a pixel).
    Whole(&'a [u8]),
    /// The layers.
    Layers {
        /// The background; each of its pixels covers `background_scale` x
        /// `background_scale` page pixels from the top left.
        background: &'a Small,
        /// See `background`.
        background_scale: usize,
        /// Picture regions: where, and their pixels (four bytes each).
        pictures: &'a [(Rect, Vec<u8>)],
        /// The inks: a colour and its mask over the page.
        inks: &'a [([u8; 3], Cover)],
    },
}

/// An ink's mask decoded: how much of the ink each page pixel takes.
#[derive(Clone, PartialEq, Eq)]
pub enum Cover {
    /// A 1-bit stencil the size of the page: all of the ink where it is set.
    Stencil(Bitmap),
    /// A soft mask over a rectangle of the page, one value a page pixel.
    Soft(super::edge::Coverage),
}

/// Sizes only.
impl fmt::Debug for Cover {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stencil(bits) => write!(f, "Cover({bits:?})"),
            Self::Soft(c) => write!(f, "Cover({c:?})"),
        }
    }
}

impl Cover {
    /// The 1-bit stencil, if this is one.
    #[must_use]
    pub fn stencil(&self) -> Option<&Bitmap> {
        match self {
            Self::Stencil(bits) => Some(bits),
            Self::Soft(_) => None,
        }
    }

    /// Paint `colour` through the mask on row `y` of `row` (three bytes a
    /// pixel, `width` pixels).
    fn paint(&self, colour: [u8; 3], width: usize, y: usize, row: &mut [u8]) {
        let blend = |px: &mut [u8], a: f32| {
            for (p, c) in px.iter_mut().zip(colour) {
                let v = f32::from(*p);
                *p = super::raster::to_u8(v + (f32::from(c) - v) * a);
            }
        };
        match self {
            Self::Stencil(bits) => {
                for (byte_index, &byte) in bits.row(y).iter().enumerate() {
                    if byte == 0 {
                        continue;
                    }
                    for bit in 0..8 {
                        let x = byte_index * 8 + bit;
                        if x < width && byte & (0x80 >> bit) != 0 {
                            row[3 * x..3 * x + 3].copy_from_slice(&colour);
                        }
                    }
                }
            }
            Self::Soft(c) => {
                if y < c.y || y >= c.y + c.height {
                    return;
                }
                let max = f32::from(c.max);
                let r = y - c.y;
                for (dx, &v) in c.values[r * c.width..(r + 1) * c.width].iter().enumerate() {
                    let x = c.x + dx;
                    if v != 0 && x < width {
                        blend(&mut row[3 * x..3 * x + 3], f32::from(v) / max);
                    }
                }
            }
        }
    }
}

/// A word box grown as the ink finder grows it (Vision's boxes can clip
/// ascenders, descenders and the ends of a word), within the page.
#[must_use]
pub fn grown(b: &TextBox, width: usize, height: usize) -> Rect {
    let clamp = |v: f64, max: usize| -> usize {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let p = v.round().max(0.0) as usize;
        p.min(max)
    };
    let pad_x = 0.15 * b.height;
    let pad_y = 0.3 * b.height;
    let x0 = clamp(b.x - pad_x, width);
    let y0 = clamp(b.y - pad_y, height);
    Rect {
        x0,
        y0,
        x1: clamp(b.x + b.width + pad_x, width).max(x0),
        y1: clamp(b.y + b.height + pad_y, height).max(y0),
    }
}

/// Draw row `y` of the page into `row` (three bytes a pixel).
fn draw_row(
    drawing: &Drawing<'_>,
    width: usize,
    y: usize,
    stretch: Option<&Stretch<'_>>,
    row: &mut [u8],
) {
    match drawing {
        Drawing::Whole(rgbx) => {
            for (out, p) in row
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(rgbx[y * width * 4..(y + 1) * width * 4].as_chunks::<4>().0)
            {
                *out = [p[0], p[1], p[2]];
            }
        }
        Drawing::Layers { pictures, inks, .. } => {
            if let Some(bg) = stretch {
                for (x, out) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    *out = bg.at(x, y);
                }
            }
            for (rect, pixels) in *pictures {
                if y < rect.y0 || y >= rect.y1 {
                    continue;
                }
                let w = rect.width();
                let src = &pixels[(y - rect.y0) * w * 4..(y - rect.y0 + 1) * w * 4];
                for (out, p) in row[3 * rect.x0..3 * rect.x1]
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<4>().0)
                {
                    *out = [p[0], p[1], p[2]];
                }
            }
            for (colour, cover) in *inks {
                cover.paint(*colour, width, y, row);
            }
        }
    }
}

fn stretch_of<'a>(drawing: &Drawing<'a>) -> Option<Stretch<'a>> {
    match drawing {
        Drawing::Whole(_) => None,
        Drawing::Layers {
            background,
            background_scale,
            ..
        } => Some(Stretch::new(
            background,
            background.width * background_scale,
            background.height * background_scale,
        )),
    }
}

/// The whole drawing at scan resolution, four bytes a pixel (the fourth
/// 255).
#[must_use]
pub fn compose(drawing: &Drawing<'_>, width: usize, height: usize) -> Vec<u8> {
    let stretch = stretch_of(drawing);
    let mut out = vec![255_u8; width * height * 4];
    let mut row = vec![0_u8; width * 3];
    for y in 0..height {
        draw_row(drawing, width, y, stretch.as_ref(), &mut row);
        for (o, p) in out[y * width * 4..(y + 1) * width * 4]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(row.as_chunks::<3>().0)
        {
            *o = [p[0], p[1], p[2], 255];
        }
    }
    out
}

/// Luminance, and blue and red differences from it.
#[allow(clippy::many_single_char_names)] // r, g, b, l: colour arithmetic
fn split(p: &[u8]) -> (f32, f32, f32) {
    let (r, g, b) = (f32::from(p[0]), f32::from(p[1]), f32::from(p[2]));
    let l = 0.299 * r + 0.587 * g + 0.114 * b;
    (l, b - l, r - l)
}

/// A page halved: luminance and two colour differences per halved pixel.
struct Halved {
    width: usize,
    height: usize,
    lum: Vec<f32>,
    cb: Vec<f32>,
    cr: Vec<f32>,
}

impl Halved {
    /// `rgbx` (`width` x `height`, four bytes a pixel) halved.
    fn of(rgbx: &[u8], width: usize, height: usize) -> Self {
        Self::of_split(rgbx, rgbx, width, height)
    }

    /// The luminance of `lum_of` and the colour of `colour_of` (both
    /// `width` x `height`, four bytes a pixel), halved.
    fn of_split(lum_of: &[u8], colour_of: &[u8], width: usize, height: usize) -> Self {
        let (w, h) = (width.div_ceil(2), height.div_ceil(2));
        let mut out = Self {
            width: w,
            height: h,
            lum: vec![0.0; w * h],
            cb: vec![0.0; w * h],
            cr: vec![0.0; w * h],
        };
        for y in 0..height {
            let hy = y / 2;
            let rows_in = if hy * 2 + 1 < height { 2.0 } else { 1.0 };
            let span = y * width * 4..(y + 1) * width * 4;
            let rows = lum_of[span.clone()]
                .as_chunks::<4>()
                .0
                .iter()
                .zip(colour_of[span].as_chunks::<4>().0);
            for (x, (p, q)) in rows.enumerate() {
                let hx = x / 2;
                let cols_in = if hx * 2 + 1 < width { 2.0 } else { 1.0 };
                let weight = 1.0 / (rows_in * cols_in);
                let (l, _, _) = split(p);
                let (_, cb, cr) = split(q);
                let i = hy * w + hx;
                out.lum[i] += l * weight;
                out.cb[i] += cb * weight;
                out.cr[i] += cr * weight;
            }
        }
        out
    }
}

/// The side of the squares in which [`registered`] measures how far the
/// scan's red and blue lie off its green, in multiples of
/// [`Settings::fringe`] (192 pixels at 300 dpi: lines of text in every
/// square of a text page).
const REGISTER_TILE: usize = 64;

/// How far (pixels, across and down) the red and the blue of each square of
/// [`REGISTER_TILE`] `fringe` pixels of `rgbx` lie off its green, at most
/// `fringe` either way: for each plane `C`, the least-squares fit of
/// `C - G = a + b G + c Gx + d Gy` over the square (`Gx`, `Gy` the green's
/// gradient), whose `-c`, `-d` are the shift (a plane drawn `s` to the
/// right of the green differs from it by `-s Gx` at an edge), and whose `a`
/// and `b` take the paper's tint and the ink's own colour (which is not
/// along the gradient: it is on both sides of a stroke alike). A square
/// with no edges fits no shift (the gradient terms are damped by one level
/// squared a pixel). Squares in rows: `(columns, rows, [red, blue] shifts)`.
#[allow(clippy::many_single_char_names, clippy::cast_precision_loss)] // the fit's terms; pixel counts
fn channel_shifts(
    rgbx: &[u8],
    width: usize,
    height: usize,
    fringe: usize,
) -> (usize, usize, Vec<[[f32; 2]; 2]>) {
    let side = REGISTER_TILE * fringe;
    let (cols, rows) = (width.div_ceil(side), height.div_ceil(side));
    let at = |x: usize, y: usize, c: usize| f64::from(rgbx[(y * width + x) * 4 + c]);
    let mut out = Vec::with_capacity(cols * rows);
    for ty in 0..rows {
        for tx in 0..cols {
            let (x0, y0) = (tx * side, ty * side);
            let (x1, y1) = ((x0 + side).min(width), (y0 + side).min(height));
            // Normal equations of the two fits: the shared 4 x 4 matrix of
            // the terms (1, G, Gx, Gy) and the right-hand side of each.
            let mut m = [[0.0_f64; 4]; 4];
            let mut rhs = [[0.0_f64; 4]; 2];
            let mut n = 0.0_f64;
            for y in y0.max(1)..y1.min(height - 1) {
                for x in x0.max(1)..x1.min(width - 1) {
                    let g = at(x, y, 1);
                    let gx = (at(x + 1, y, 1) - at(x - 1, y, 1)) / 2.0;
                    let gy = (at(x, y + 1, 1) - at(x, y - 1, 1)) / 2.0;
                    let t = [1.0, g, gx, gy];
                    for (i, row) in m.iter_mut().enumerate() {
                        for (j, v) in row.iter_mut().enumerate() {
                            *v += t[i] * t[j];
                        }
                    }
                    for (k, c) in [0, 2].into_iter().enumerate() {
                        let d = at(x, y, c) - g;
                        for (i, v) in rhs[k].iter_mut().enumerate() {
                            *v += t[i] * d;
                        }
                    }
                    n += 1.0;
                }
            }
            m[2][2] += n;
            m[3][3] += n;
            let limit = fringe as f64;
            let mut shifts = [[0.0_f32; 2]; 2];
            for (k, b) in rhs.iter().enumerate() {
                if let Some(coef) = solve4(m, *b) {
                    #[allow(clippy::cast_possible_truncation)]
                    let s = [
                        (-coef[2]).clamp(-limit, limit) as f32,
                        (-coef[3]).clamp(-limit, limit) as f32,
                    ];
                    shifts[k] = s;
                }
            }
            out.push(shifts);
        }
    }
    (cols, rows, out)
}

/// `m x = b` by Gaussian elimination with partial pivoting; `None` when
/// `m` is singular.
fn solve4(mut m: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let pivot = (col..4).max_by(|&a, &c| m[a][col].abs().total_cmp(&m[c][col].abs()))?;
        if m[pivot][col].abs() < 1e-9 {
            return None;
        }
        m.swap(col, pivot);
        b.swap(col, pivot);
        let top = m[col];
        for row in col + 1..4 {
            let f = m[row][col] / top[col];
            for (v, t) in m[row].iter_mut().zip(top).skip(col) {
                *v -= f * t;
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0_f64; 4];
    for row in (0..4).rev() {
        let s: f64 = (row + 1..4).map(|k| m[row][k] * x[k]).sum();
        x[row] = (b[row] - s) / m[row][row];
    }
    Some(x)
}

/// `rgbx` (`width` x `height`, four bytes a pixel) with its red and blue
/// moved onto its green ([`channel_shifts`], the shift of each pixel
/// interpolated between the centres of the squares, each plane sampled
/// bilinearly): a scanner's colour fringes taken out, so that what is left
/// of colour is the page's own. A plane does not move with `fringe` 0.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)] // pixel coordinates
pub fn registered(rgbx: &[u8], width: usize, height: usize, fringe: usize) -> Vec<u8> {
    let mut out = rgbx.to_vec();
    if fringe == 0 || width < 3 || height < 3 {
        return out;
    }
    let (cols, rows, shifts) = channel_shifts(rgbx, width, height, fringe);
    let side = (REGISTER_TILE * fringe) as f32;
    // Between the centres of the squares: the two neighbours on an axis and
    // the second one's weight.
    let between = |v: usize, cells: usize| -> (usize, usize, f32) {
        let u = ((v as f32 + 0.5) / side - 0.5).max(0.0);
        let i = (u.floor() as usize).min(cells - 1);
        (i, (i + 1).min(cells - 1), (u - i as f32).clamp(0.0, 1.0))
    };
    let xs: Vec<(usize, usize, f32)> = (0..width).map(|x| between(x, cols)).collect();
    let sample = |c: usize, fx: f32, fy: f32| -> u8 {
        let fx = fx.clamp(0.0, (width - 1) as f32);
        let fy = fy.clamp(0.0, (height - 1) as f32);
        let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(width - 1), (y0 + 1).min(height - 1));
        let (ax, ay) = (fx - x0 as f32, fy - y0 as f32);
        let p = |x: usize, y: usize| f32::from(rgbx[(y * width + x) * 4 + c]);
        let top = p(x0, y0) + (p(x1, y0) - p(x0, y0)) * ax;
        let bottom = p(x0, y1) + (p(x1, y1) - p(x0, y1)) * ax;
        super::raster::to_u8(top + (bottom - top) * ay)
    };
    for y in 0..height {
        let (r0, r1, wy) = between(y, rows);
        for (x, &(c0, c1, wx)) in xs.iter().enumerate() {
            let s = |k: usize, axis: usize| {
                let v = |r: usize, c: usize| shifts[r * cols + c][k][axis];
                let top = v(r0, c0) + (v(r0, c1) - v(r0, c0)) * wx;
                let bottom = v(r1, c0) + (v(r1, c1) - v(r1, c0)) * wx;
                top + (bottom - top) * wy
            };
            let i = (y * width + x) * 4;
            for (k, c) in [0, 2].into_iter().enumerate() {
                out[i + c] = sample(c, x as f32 + s(k, 0), y as f32 + s(k, 1));
            }
        }
    }
    out
}

/// What [`check`] measured. Numbers only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Report {
    /// Mean SSIM over the tiles.
    pub mean_ssim: f32,
    /// The worst tile's SSIM.
    pub worst_ssim: f32,
    /// The largest difference of a tile's mean luminance.
    pub worst_tone: f32,
    /// The largest difference of a tile's mean colour.
    pub worst_colour: f32,
    /// Marks of the scan checked.
    pub ink_groups: usize,
    /// Of those, the ones the drawing lost.
    pub lost: usize,
    /// Marks of the drawing the scan does not have.
    pub added: usize,
    /// The largest share of a mark's pixels that lost half their darkness
    /// (scan marks) or gained it (drawing marks).
    pub worst_group_loss: f32,
    /// The largest difference of a mark's colour.
    pub worst_group_colour: f32,
    /// Word boxes checked at full resolution.
    pub boxes: usize,
    /// The largest group of lost, gained or recoloured pixels in a word box,
    /// by kind ([`BOX_KIND_NAMES`]), in squares of the word's height.
    pub worst_box_cluster: [f32; BOX_KINDS],
}

impl Report {
    /// Whether the page is within `bounds`.
    #[must_use]
    pub fn passes(&self, bounds: &Bounds) -> bool {
        self.failures(bounds).is_empty()
    }

    /// The names of the measures outside `bounds`.
    #[must_use]
    pub fn failures(&self, bounds: &Bounds) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.worst_ssim < bounds.min_tile_ssim {
            out.push("tile structure");
        }
        if self.worst_tone > bounds.max_tile_tone {
            out.push("tile tone");
        }
        if self.worst_colour > bounds.max_tile_colour {
            out.push("tile colour");
        }
        if self.lost > bounds.max_lost {
            out.push("marks lost");
        }
        if self.added > bounds.max_lost {
            out.push("marks added");
        }
        if self.worst_group_loss > bounds.max_group_loss {
            out.push("marks thinned or thickened");
        }
        if self.worst_group_colour > bounds.max_group_colour {
            out.push("mark colour");
        }
        for (k, name) in BOX_KIND_NAMES.iter().enumerate() {
            if self.worst_box_cluster[k] > bounds.max_box_cluster[k] {
                out.push(name);
            }
        }
        out
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "worst tile SSIM {:.2}, tone {:.1}, colour {:.1}; {} of {} marks lost, {} added, \
             worst share changed {:.2}, worst mark colour {:.1}; word boxes {}: largest changed \
             groups {} (word heights squared)",
            self.worst_ssim,
            self.worst_tone,
            self.worst_colour,
            self.lost,
            self.ink_groups,
            self.added,
            self.worst_group_loss,
            self.worst_group_colour,
            self.boxes,
            self.worst_box_cluster
                .iter()
                .map(|v| format!("{v:.3}"))
                .collect::<Vec<_>>()
                .join("/")
        )
    }
}

/// One place where a measure is outside its bound (numbers and places only,
/// no page content).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Item {
    /// The measure's name, as [`Report::failures`] gives it.
    pub kind: &'static str,
    /// The tile, mark or word box (page pixels) the value belongs to.
    pub area: Rect,
    /// The part of it that is wrong (page pixels): the tile or mark itself,
    /// or the group of changed pixels in the word box; what [`check_places`]
    /// gives to the repair.
    pub place: Rect,
    /// The measured value (for a mark lost or added: the share of the
    /// mark's darkness the other image keeps).
    pub value: f32,
    /// The bound it is held to (for a mark lost or added: [`KEPT`]).
    pub bound: f32,
    /// The bound is a floor (the value must stay above it), not a ceiling.
    pub floor: bool,
}

impl Item {
    /// How far outside the bound the value is, as a share of the bound.
    #[must_use]
    pub fn excess(&self) -> f32 {
        let gap = if self.floor {
            self.bound - self.value
        } else {
            self.value - self.bound
        };
        gap / self.bound.abs().max(f32::EPSILON)
    }
}

/// The mean of every `(2 r + 1)`-square window of `v` (clipped at the
/// edges).
fn box_mean(v: &[f32], width: usize, height: usize, r: usize) -> Vec<f32> {
    let mut out = Vec::new();
    box_mean_into(v, width, height, r, &mut Vec::new(), &mut out);
    out
}

/// [`box_mean`] into `out`, with `cols` for its column sums (both resized).
fn box_mean_into(
    v: &[f32],
    width: usize,
    height: usize,
    r: usize,
    cols: &mut Vec<f32>,
    out: &mut Vec<f32>,
) {
    cols.clear();
    cols.resize(width, 0.0);
    out.clear();
    out.resize(v.len(), 0.0);
    for y in 0..r.min(height) {
        for (c, &p) in cols.iter_mut().zip(&v[y * width..(y + 1) * width]) {
            *c += p;
        }
    }
    for y in 0..height {
        if y + r < height {
            for (c, &p) in cols
                .iter_mut()
                .zip(&v[(y + r) * width..(y + r + 1) * width])
            {
                *c += p;
            }
        }
        let rows_in = (y + r).min(height - 1) + 1 - y.saturating_sub(r);
        let mut sum: f32 = cols[..r.min(width)].iter().sum();
        for x in 0..width {
            if x + r < width {
                sum += cols[x + r];
            }
            let cols_in = (x + r).min(width - 1) + 1 - x.saturating_sub(r);
            #[allow(clippy::cast_precision_loss)]
            let n = (rows_in * cols_in) as f32;
            out[y * width + x] = sum / n;
            if x >= r {
                sum -= cols[x - r];
            }
        }
        if y >= r {
            for (c, &p) in cols
                .iter_mut()
                .zip(&v[(y - r) * width..(y - r + 1) * width])
            {
                *c -= p;
            }
        }
    }
}

/// The largest value of every `(2 r + 1)`-square window of `v` (clipped at
/// the edges).
fn max_filter(v: &[f32], width: usize, height: usize, r: usize) -> Vec<f32> {
    let mut out = Vec::new();
    max_filter_into(v, width, height, r, &mut Vec::new(), &mut out);
    out
}

/// [`max_filter`] into `out`, with `rows` for the maxima along the rows
/// (both resized).
fn max_filter_into(
    v: &[f32],
    width: usize,
    height: usize,
    r: usize,
    rows: &mut Vec<f32>,
    out: &mut Vec<f32>,
) {
    rows.clear();
    rows.resize(v.len(), f32::NEG_INFINITY);
    for y in 0..height {
        let line = &v[y * width..(y + 1) * width];
        for x in 0..width {
            let (a, b) = (x.saturating_sub(r), (x + r + 1).min(width));
            rows[y * width + x] = line[a..b].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        }
    }
    out.clear();
    out.resize(v.len(), f32::NEG_INFINITY);
    for y in 0..height {
        let (a, b) = (y.saturating_sub(r), (y + r + 1).min(height));
        for x in 0..width {
            out[y * width + x] = (a..b)
                .map(|yy| rows[yy * width + x])
                .fold(f32::NEG_INFINITY, f32::max);
        }
    }
}

/// Compare the scan (`original`, four bytes a pixel, `width` x `height`)
/// with the drawing of its stored picture; `boxes` are the text layer's
/// word boxes.
#[must_use]
pub fn check(
    original: &[u8],
    drawing: &Drawing<'_>,
    width: usize,
    height: usize,
    boxes: &[TextBox],
    settings: &Settings,
) -> Report {
    ScanSide::of(original, width, height, boxes, settings)
        .check_items(drawing)
        .0
}

/// [`check`], and the places (page pixels) whose measures are outside
/// [`Settings::bounds`]: a failing tile, the box around a failing mark, a
/// failing group of word-box pixels.
#[must_use]
pub fn check_places(
    original: &[u8],
    drawing: &Drawing<'_>,
    width: usize,
    height: usize,
    boxes: &[TextBox],
    settings: &Settings,
) -> (Report, Vec<Rect>) {
    ScanSide::of(original, width, height, boxes, settings).check_places(drawing)
}

/// [`check`], and every place where a measure is outside
/// [`Settings::bounds`], with its value and bound (a place can have several
/// items, one for each measure it fails).
#[must_use]
pub fn check_items(
    original: &[u8],
    drawing: &Drawing<'_>,
    width: usize,
    height: usize,
    boxes: &[TextBox],
    settings: &Settings,
) -> (Report, Vec<Item>) {
    ScanSide::of(original, width, height, boxes, settings).check_items(drawing)
}

/// The scan's side of every check of one page, made once and used by each
/// check of a drawing of it ([`ScanSide::check_items`]; the encoder checks
/// a page several times): the scan's colour with its fringes taken out
/// ([`registered`]), the halved scan, its marks' darkness and its maximum
/// near each pixel, and for each word box its region's darkness and colour
/// offsets. Every number is the one a single check computes.
pub struct ScanSide<'a> {
    /// The scan, four bytes a pixel.
    original: &'a [u8],
    width: usize,
    height: usize,
    settings: Settings,
    /// The halved scan: its luminance as it is, its colour registered.
    halved: Halved,
    /// The halved scan's darkness against the mean around each pixel.
    dark: Vec<f32>,
    /// The largest of that within one halved pixel.
    near: Vec<f32>,
    /// The word boxes checked, and their regions.
    places: Vec<BoxPlace>,
    /// Each word box's side of the scan, when they are kept (their regions
    /// together take no more than the registered scan would); else the
    /// registered scan, to compute them for each check.
    boxes: BoxSides,
}

/// See [`ScanSide::boxes`].
enum BoxSides {
    Kept(Vec<BoxSide>),
    From(Vec<u8>),
}

/// A word box checked at full resolution: the box grown ([`grown`]), its
/// region (with a margin for the window and the neighbourhood filters) and
/// the word's height.
#[derive(Debug, Clone, Copy)]
struct BoxPlace {
    r: Rect,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    height: f64,
}

/// One image's side of a word box's region: each pixel's darkness against
/// the mean of its window, and its colour offsets from the window's mean
/// colour, as means over squares of [`Settings::fringe`].
#[derive(Default)]
struct BoxSide {
    dark: Vec<f32>,
    tint: Vec<(f32, f32)>,
}

impl<'a> ScanSide<'a> {
    /// The scan's side of the checks of `original` (`width` x `height`,
    /// four bytes a pixel) with the word boxes `boxes`.
    #[must_use]
    pub fn of(
        original: &'a [u8],
        width: usize,
        height: usize,
        boxes: &[TextBox],
        settings: &Settings,
    ) -> Self {
        // The scan's colour with its fringes taken out ([`registered`]);
        // its luminance as it is.
        let colour_of = registered(original, width, height, settings.fringe);
        let halved = Halved::of_split(original, &colour_of, width, height);
        let (w, h) = (halved.width, halved.height);
        let mean = box_mean(&halved.lum, w, h, settings.sizes.mean_radius);
        let dark: Vec<f32> = mean.iter().zip(&halved.lum).map(|(m, v)| m - v).collect();
        drop(mean);
        let near = max_filter(&dark, w, h, 1);
        // Margin around a box for the window and the neighbourhood filters.
        let margin = settings.window + 2;
        let places: Vec<BoxPlace> = boxes
            .iter()
            .filter_map(|b| {
                let r = grown(b, width, height);
                if r.width() == 0 || r.height() == 0 {
                    return None;
                }
                let (x0, y0) = (r.x0.saturating_sub(margin), r.y0.saturating_sub(margin));
                let (x1, y1) = ((r.x1 + margin).min(width), (r.y1 + margin).min(height));
                Some(BoxPlace {
                    r,
                    x0,
                    y0,
                    rw: x1 - x0,
                    rh: y1 - y0,
                    height: b.height,
                })
            })
            .collect();
        // Kept, a region pixel takes 12 bytes; the registered scan 4 a page
        // pixel.
        let region_pixels: usize = places.iter().map(|p| p.rw * p.rh).sum();
        let boxes = if region_pixels.saturating_mul(3) <= width * height {
            let mut scratch = Scratch::default();
            BoxSides::Kept(
                places
                    .iter()
                    .map(|p| {
                        let mut side = BoxSide::default();
                        side_of(
                            original,
                            &colour_of,
                            width,
                            p,
                            settings,
                            &mut scratch,
                            &mut side,
                        );
                        side
                    })
                    .collect(),
            )
        } else {
            BoxSides::From(colour_of)
        };
        Self {
            original,
            width,
            height,
            settings: *settings,
            halved,
            dark,
            near,
            places,
            boxes,
        }
    }

    /// [`check`] of `drawing` against this scan.
    #[must_use]
    pub fn check(&self, drawing: &Drawing<'_>) -> Report {
        self.check_items(drawing).0
    }

    /// [`check_places`] of `drawing` against this scan.
    #[must_use]
    pub fn check_places(&self, drawing: &Drawing<'_>) -> (Report, Vec<Rect>) {
        let (report, items) = self.check_items(drawing);
        (report, items.iter().map(|i| i.place).collect())
    }

    /// [`check_items`] of `drawing` against this scan.
    #[must_use]
    pub fn check_items(&self, drawing: &Drawing<'_>) -> (Report, Vec<Item>) {
        let (width, height) = (self.width, self.height);
        let composed;
        let drawn_rgbx: &[u8] = match drawing {
            Drawing::Whole(rgbx) => rgbx,
            Drawing::Layers { .. } => {
                composed = compose(drawing, width, height);
                &composed
            }
        };
        let bounds = &self.settings.bounds;
        let mut items = Vec::new();
        let drawn = Halved::of(drawn_rgbx, width, height);
        let (ssim, tone, colour, mean_ssim) = tiles(
            &self.halved,
            &drawn,
            (bounds, self.settings.sizes.tile),
            &mut items,
        );
        let marks = marks(self, &drawn, bounds, &mut items);
        drop(drawn);
        // Halved places to page pixels.
        let page = |r: Rect| Rect {
            x0: r.x0 * 2,
            y0: r.y0 * 2,
            x1: (r.x1 * 2).min(width),
            y1: (r.y1 * 2).min(height),
        };
        for item in &mut items {
            item.area = page(item.area);
            item.place = page(item.place);
        }
        let (boxes_checked, worst_box_cluster) = word_boxes(self, drawn_rgbx, &mut items);
        let report = Report {
            mean_ssim,
            worst_ssim: ssim,
            worst_tone: tone,
            worst_colour: colour,
            ink_groups: marks.groups,
            lost: marks.lost,
            added: marks.added,
            worst_group_loss: marks.worst_share,
            worst_group_colour: marks.worst_colour,
            boxes: boxes_checked,
            worst_box_cluster,
        };
        (report, items)
    }
}

/// Buffers the word-box comparison reuses from box to box.
#[derive(Default)]
struct Scratch {
    lum: Vec<f32>,
    cb: Vec<f32>,
    cr: Vec<f32>,
    mean: Vec<f32>,
    offset: Vec<f32>,
    blurred_cb: Vec<f32>,
    blurred_cr: Vec<f32>,
    cols: Vec<f32>,
    rows: Vec<f32>,
}

/// One image's side of the region of the word box `place`: `lum_of`'s
/// luminance and `colour_of`'s colour (both four bytes a pixel, `width`
/// wide) into `side` ([`BoxSide`]).
#[allow(clippy::many_single_char_names)] // pixel coordinates and the scratch buffers
fn side_of(
    lum_of: &[u8],
    colour_of: &[u8],
    width: usize,
    place: &BoxPlace,
    settings: &Settings,
    s: &mut Scratch,
    side: &mut BoxSide,
) {
    let (x0, y0, rw, rh) = (place.x0, place.y0, place.rw, place.rh);
    let n = rw * rh;
    for plane in [&mut s.lum, &mut s.cb, &mut s.cr] {
        plane.clear();
        plane.resize(n, 0.0);
    }
    for y in 0..rh {
        for x in 0..rw {
            let p = ((y0 + y) * width + x0 + x) * 4;
            let i = y * rw + x;
            let (l, _, _) = split(&lum_of[p..p + 3]);
            let (_, cb, cr) = split(&colour_of[p..p + 3]);
            s.lum[i] = l;
            s.cb[i] = cb;
            s.cr[i] = cr;
        }
    }
    let window = settings.window;
    box_mean_into(&s.lum, rw, rh, window, &mut s.cols, &mut s.mean);
    side.dark.clear();
    side.dark.extend((0..n).map(|i| s.mean[i] - s.lum[i]));
    // Colour against the window's, as means over squares of `2 r + 1`
    // pixels (r [`Settings::fringe`]): what is left of a fringe after
    // [`registered`] (JPEG's halved colour spreads it unevenly) cancels
    // there.
    let blur = settings.fringe;
    for (plane, out) in [(&s.cb, &mut s.blurred_cb), (&s.cr, &mut s.blurred_cr)] {
        box_mean_into(plane, rw, rh, window, &mut s.cols, &mut s.mean);
        if blur == 0 {
            out.clear();
            out.extend((0..n).map(|i| plane[i] - s.mean[i]));
        } else {
            s.offset.clear();
            s.offset.extend((0..n).map(|i| plane[i] - s.mean[i]));
            box_mean_into(&s.offset, rw, rh, blur, &mut s.cols, out);
        }
    }
    side.tint.clear();
    side.tint.extend(
        s.blurred_cb
            .iter()
            .copied()
            .zip(s.blurred_cr.iter().copied()),
    );
}

/// The worst tile SSIM, tone and colour differences, and the mean SSIM, in
/// tiles of `tile` halved pixels; each measure of a tile outside `bounds`
/// is added to `items` (halved pixels).
#[allow(clippy::many_single_char_names)] // tile sums
fn tiles(
    scan: &Halved,
    drawn: &Halved,
    (bounds, tile): (&Bounds, usize),
    items: &mut Vec<Item>,
) -> (f32, f32, f32, f32) {
    let (w, h) = (scan.width, scan.height);
    let c1 = f64::from((0.01_f32 * 255.0).powi(2));
    let c2 = f64::from((0.03_f32 * 255.0).powi(2));
    let (mut ssim_sum, mut count) = (0.0_f32, 0_u32);
    let (mut worst_ssim, mut worst_tone, mut worst_colour) = (1.0_f32, 0.0_f32, 0.0_f32);
    for ty in (0..h).step_by(tile) {
        for tx in (0..w).step_by(tile) {
            // Sums in f64: the variances are small differences of large
            // sums.
            let (mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0_f64);
            let (mut cb, mut cr) = (0.0_f32, 0.0_f32);
            let mut n = 0.0_f64;
            for y in ty..(ty + tile).min(h) {
                for x in tx..(tx + tile).min(w) {
                    let i = y * w + x;
                    let (a, b) = (f64::from(scan.lum[i]), f64::from(drawn.lum[i]));
                    sx += a;
                    sy += b;
                    sxx += a * a;
                    syy += b * b;
                    sxy += a * b;
                    cb += scan.cb[i] - drawn.cb[i];
                    cr += scan.cr[i] - drawn.cr[i];
                    n += 1.0;
                }
            }
            let (mx, my) = (sx / n, sy / n);
            let vx = (sxx / n - mx * mx).max(0.0);
            let vy = (syy / n - my * my).max(0.0);
            let cov = sxy / n - mx * my;
            #[allow(clippy::cast_possible_truncation)]
            let ssim = (((2.0 * mx * my + c1) * (2.0 * cov + c2))
                / ((mx * mx + my * my + c1) * (vx + vy + c2))) as f32;
            #[allow(clippy::cast_possible_truncation)]
            let (mx, my, n) = (mx as f32, my as f32, n as f32);
            let tone = (mx - my).abs();
            let colour = (cb / n).abs().max((cr / n).abs());
            ssim_sum += ssim;
            count += 1;
            worst_ssim = worst_ssim.min(ssim);
            worst_tone = worst_tone.max(tone);
            worst_colour = worst_colour.max(colour);
            let area = Rect {
                x0: tx,
                y0: ty,
                x1: (tx + tile).min(w),
                y1: (ty + tile).min(h),
            };
            let mut flag = |kind, value, bound, floor| {
                items.push(Item {
                    kind,
                    area,
                    place: area,
                    value,
                    bound,
                    floor,
                });
            };
            if ssim < bounds.min_tile_ssim {
                flag("tile structure", ssim, bounds.min_tile_ssim, true);
            }
            if tone > bounds.max_tile_tone {
                flag("tile tone", tone, bounds.max_tile_tone, false);
            }
            if colour > bounds.max_tile_colour {
                flag("tile colour", colour, bounds.max_tile_colour, false);
            }
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let mean = ssim_sum / count.max(1) as f32;
    (worst_ssim, worst_tone, worst_colour, mean)
}

/// The marks measures of the halved pages.
struct Marks {
    groups: usize,
    lost: usize,
    added: usize,
    worst_share: f32,
    worst_colour: f32,
}

/// Compare the marks of the halved scan and drawing (see the module
/// documentation); each measure of a mark outside `bounds` is added to
/// `items`, with the box around the mark (halved pixels).
#[allow(clippy::many_single_char_names, clippy::too_many_lines)] // pixel coordinates, group numbers; one pass for both images
fn marks(
    scan_side: &ScanSide<'_>,
    drawn: &Halved,
    bounds: &Bounds,
    items: &mut Vec<Item>,
) -> Marks {
    let scan = &scan_side.halved;
    let sizes = scan_side.settings.sizes;
    let (w, h) = (scan.width, scan.height);
    let mean = box_mean(&drawn.lum, w, h, sizes.mean_radius);
    let dark_drawn: Vec<f32> = mean.iter().zip(&drawn.lum).map(|(m, v)| m - v).collect();
    drop(mean);
    let (dark_scan, near_scan) = (&scan_side.dark, &scan_side.near);
    let near_drawn = max_filter(&dark_drawn, w, h, 1);

    // One image's marks against the other: (marks checked, lost, worst
    // share, worst colour).
    let mut judge = |own: &[f32], other: &[f32], near: &[f32], colour: bool, what: &'static str| {
        let inked: Vec<u8> = own.iter().map(|&d| u8::from(d >= INK_DELTA)).collect();
        let (runs, labels, count) = ink::groups(&inked, w, h);
        let mut size = vec![0_u32; count];
        let mut own_sum = vec![0.0_f32; count];
        let mut other_sum = vec![0.0_f32; count];
        let mut thin = vec![0_u32; count];
        let mut extent = vec![
            Rect {
                x0: usize::MAX,
                y0: usize::MAX,
                x1: 0,
                y1: 0,
            };
            count
        ];
        // Darkness-weighted colour sums: scan blue, red; drawing blue, red;
        // weight.
        let mut tint = vec![[0.0_f64; 5]; if colour { count } else { 0 }];
        for (run, &label) in runs.iter().zip(&labels) {
            let g = label as usize;
            size[g] += run.x1 - run.x0;
            let e = &mut extent[g];
            e.x0 = e.x0.min(run.x0 as usize);
            e.x1 = e.x1.max(run.x1 as usize);
            e.y0 = e.y0.min(run.y as usize);
            e.y1 = e.y1.max(run.y as usize + 1);
            for x in run.x0 as usize..run.x1 as usize {
                let i = run.y as usize * w + x;
                own_sum[g] += own[i];
                other_sum[g] += other[i];
                thin[g] += u32::from(near[i] < 0.5 * own[i]);
                if colour {
                    let wt = f64::from(own[i]);
                    let t = &mut tint[g];
                    t[0] += f64::from(scan.cb[i]) * wt;
                    t[1] += f64::from(scan.cr[i]) * wt;
                    t[2] += f64::from(drawn.cb[i]) * wt;
                    t[3] += f64::from(drawn.cr[i]) * wt;
                    t[4] += wt;
                }
            }
        }
        let checked: Vec<usize> = (0..count).filter(|&g| size[g] >= sizes.min_group).collect();
        let mut lost = 0;
        let mut worst_share = 0.0_f32;
        let mut worst_colour = 0.0_f32;
        for &g in &checked {
            let mut flag = |kind, value, bound, floor| {
                items.push(Item {
                    kind,
                    area: extent[g],
                    place: extent[g],
                    value,
                    bound,
                    floor,
                });
            };
            let gone = other_sum[g] < KEPT * own_sum[g];
            lost += usize::from(gone);
            if gone {
                flag(what, other_sum[g] / own_sum[g], KEPT, true);
            }
            if size[g] >= sizes.share_group {
                #[allow(clippy::cast_precision_loss)]
                let share = thin[g] as f32 / size[g] as f32;
                worst_share = worst_share.max(share);
                if share > bounds.max_group_loss {
                    flag(
                        "marks thinned or thickened",
                        share,
                        bounds.max_group_loss,
                        false,
                    );
                }
                if colour && tint[g][4] > 0.0 {
                    let t = tint[g];
                    #[allow(clippy::cast_possible_truncation)]
                    let d = ((t[0] - t[2]) / t[4]).hypot((t[1] - t[3]) / t[4]) as f32;
                    worst_colour = worst_colour.max(d);
                    if d > bounds.max_group_colour {
                        flag("mark colour", d, bounds.max_group_colour, false);
                    }
                }
            }
        }
        (checked.len(), lost, worst_share, worst_colour)
    };
    let (groups, lost, scan_share, worst_colour) =
        judge(dark_scan, &dark_drawn, &near_drawn, true, "marks lost");
    let (_, added, drawn_share, _) = judge(&dark_drawn, dark_scan, near_scan, false, "marks added");
    Marks {
        groups,
        lost,
        added,
        worst_share: scan_share.max(drawn_share),
        worst_colour,
    }
}

/// The word boxes checked and, by kind, the largest group of changed pixels
/// in any of them (see the module documentation); each group larger than
/// the bound is added to `items`, with the word box it is in. The scan's
/// side of each box is `side`'s ([`ScanSide`]); `drawn` is the drawing,
/// four bytes a pixel.
#[allow(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names
)] // one pass over each box's pixels: coordinates and the two images' planes
fn word_boxes(
    side: &ScanSide<'_>,
    drawn: &[u8],
    items: &mut Vec<Item>,
) -> (usize, [f32; BOX_KINDS]) {
    let settings = &side.settings;
    let width = side.width;
    let mut worst = [0.0_f32; BOX_KINDS];
    // Buffers kept from box to box.
    let mut s = Scratch::default();
    let mut computed = BoxSide::default();
    let mut d = BoxSide::default();
    let (mut light_s, mut light_d) = (Vec::new(), Vec::new());
    let (mut chroma_s, mut chroma_d) = (Vec::new(), Vec::new());
    let (mut peak, mut near) = (Vec::new(), Vec::new());
    let mut flags: [Vec<u8>; BOX_KINDS] = Default::default();
    for (index, place) in side.places.iter().enumerate() {
        let BoxPlace {
            r,
            x0,
            y0,
            rw,
            rh,
            height,
        } = *place;
        let n = rw * rh;
        let scan: &BoxSide = match &side.boxes {
            BoxSides::Kept(sides) => &sides[index],
            BoxSides::From(colour_of) => {
                side_of(
                    side.original,
                    colour_of,
                    width,
                    place,
                    settings,
                    &mut s,
                    &mut computed,
                );
                &computed
            }
        };
        side_of(drawn, drawn, width, place, settings, &mut s, &mut d);
        // Darkness, lightness and colour offset against the window.
        let (dark_s, tint_s) = (&scan.dark, &scan.tint);
        let (dark_d, tint_d) = (&d.dark, &d.tint);
        light_s.clear();
        light_s.extend(dark_s.iter().map(|v| -v));
        light_d.clear();
        light_d.extend(dark_d.iter().map(|v| -v));
        chroma_s.clear();
        chroma_s.extend(tint_s.iter().map(|&(a, b)| a.hypot(b)));
        chroma_d.clear();
        chroma_d.extend(tint_d.iter().map(|&(a, b)| a.hypot(b)));
        // The box inside the region.
        let (ix0, ix1, iy0, iy1) = (r.x0 - x0, r.x1 - x0, r.y0 - y0, r.y1 - y0);
        for mask in &mut flags {
            mask.clear();
            mask.resize(n, 0);
        }
        let [lost_dark, gained_dark, lost_light, gained_light, colour] = &mut flags;
        // Lost: the scan's strong pixel, none of the drawing near keeps half.
        let rows = &mut s.rows;
        let mut lost = |sv: &[f32], dv: &[f32], mask: &mut [u8]| {
            max_filter_into(sv, rw, rh, 2, rows, &mut peak);
            max_filter_into(dv, rw, rh, 1, rows, &mut near);
            for y in iy0..iy1 {
                for i in y * rw + ix0..y * rw + ix1 {
                    mask[i] = u8::from(
                        sv[i] >= BOX_DELTA && sv[i] >= 0.5 * peak[i] && near[i] < 0.5 * sv[i],
                    );
                }
            }
        };
        lost(dark_s, dark_d, lost_dark);
        lost(&light_s, &light_d, lost_light);
        // Gained: the drawing's strong pixel where the scan has (nearly)
        // nothing and nothing near with half of it.
        let mut gained = |sv: &[f32], dv: &[f32], mask: &mut [u8]| {
            max_filter_into(sv, rw, rh, 1, rows, &mut near);
            for y in iy0..iy1 {
                for i in y * rw + ix0..y * rw + ix1 {
                    mask[i] = u8::from(
                        dv[i] >= BOX_DELTA && sv[i] < 0.5 * BOX_DELTA && near[i] < 0.5 * dv[i],
                    );
                }
            }
        };
        gained(dark_s, dark_d, gained_dark);
        gained(&light_s, &light_d, gained_light);
        // Recoloured: a coloured pixel of one image with no pixel of the
        // other near it within half its distance from the window's colour.
        max_filter_into(&chroma_s, rw, rh, 2, &mut s.rows, &mut peak);
        for y in iy0..iy1 {
            for x in ix0..ix1 {
                let i = y * rw + x;
                let near = |from: &[(f32, f32)], c: (f32, f32)| {
                    let mut best = f32::INFINITY;
                    for yy in y.saturating_sub(1)..(y + 2).min(rh) {
                        for xx in x.saturating_sub(1)..(x + 2).min(rw) {
                            let o = from[yy * rw + xx];
                            best = best.min((o.0 - c.0).hypot(o.1 - c.1));
                        }
                    }
                    best
                };
                let from_scan = chroma_s[i] >= BOX_COLOUR
                    && chroma_s[i] >= 0.5 * peak[i]
                    && near(tint_d, tint_s[i]) >= 0.5 * chroma_s[i];
                let from_drawing = chroma_d[i] >= BOX_COLOUR
                    && chroma_s[i] < 0.5 * BOX_COLOUR
                    && near(tint_s, tint_d[i]) >= 0.5 * chroma_d[i];
                colour[i] = u8::from(from_scan || from_drawing);
            }
        }
        for (k, mask) in flags.iter().enumerate() {
            if mask.iter().all(|&v| v == 0) {
                continue;
            }
            let (runs, labels, count) = ink::groups(mask, rw, rh);
            let mut size = vec![0_u32; count];
            for (run, &label) in runs.iter().zip(&labels) {
                size[label as usize] += run.x1 - run.x0;
            }
            // A group's size against the square of the word's height: a
            // stroke of a glyph grows with both its length and its width.
            #[allow(clippy::cast_possible_truncation)]
            let scale = height.max(1.0).powi(2) as f32;
            for (g, &pixels) in size.iter().enumerate() {
                if pixels < settings.sizes.box_min_cluster {
                    continue;
                }
                #[allow(clippy::cast_precision_loss)]
                let share = pixels as f32 / scale;
                worst[k] = worst[k].max(share);
                if share > settings.bounds.max_box_cluster[k] {
                    let mut e = Rect {
                        x0: usize::MAX,
                        y0: usize::MAX,
                        x1: 0,
                        y1: 0,
                    };
                    for (run, _) in runs.iter().zip(&labels).filter(|(_, l)| **l as usize == g) {
                        e.x0 = e.x0.min(x0 + run.x0 as usize);
                        e.x1 = e.x1.max(x0 + run.x1 as usize);
                        e.y0 = e.y0.min(y0 + run.y as usize);
                        e.y1 = e.y1.max(y0 + run.y as usize + 1);
                    }
                    items.push(Item {
                        kind: BOX_KIND_NAMES[k],
                        area: r,
                        place: e,
                        value: share,
                        bound: settings.bounds.max_box_cluster[k],
                        floor: false,
                    });
                }
            }
        }
    }
    (side.places.len(), worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SETTINGS: Settings = Settings {
        sizes: Sizes::AT_300,
        window: 15,
        fringe: 3,
        bounds: BOUNDS,
    };

    #[test]
    fn the_sizes_scale_with_the_resolution_lengths_and_areas_apart() {
        assert_eq!(Sizes::at(300.0), Sizes::AT_300);
        let s = Sizes::at(600.0);
        assert_eq!((s.tile, s.mean_radius), (2 * TILE, 2 * MEAN_RADIUS));
        assert_eq!(
            (s.min_group, s.share_group, s.box_min_cluster),
            (4 * MIN_GROUP, 4 * SHARE_GROUP, 4 * BOX_MIN_CLUSTER)
        );
        let s = Sizes::at(150.0);
        assert_eq!((s.tile, s.min_group, s.box_min_cluster), (16, 1, 2));
    }

    /// A page of paper with three dark words (bars) and a red stamp-like
    /// block; four bytes a pixel.
    fn page(width: usize, height: usize) -> Vec<u8> {
        let mut px = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let grain = u8::try_from((x * 7 + y * 3) % 5).unwrap();
                let p = if (20..30).contains(&y) && (x % 40) < 30 && x < 120 {
                    [30, 30, 30]
                } else if (60..90).contains(&y) && (100..150).contains(&x) {
                    [200, 30, 40]
                } else {
                    [230 + grain, 228 + grain, 220 + grain]
                };
                px.extend_from_slice(&[p[0], p[1], p[2], 255]);
            }
        }
        px
    }

    fn paint(
        px: &mut [u8],
        width: usize,
        xs: std::ops::Range<usize>,
        ys: std::ops::Range<usize>,
        c: [u8; 3],
    ) {
        for y in ys {
            for x in xs.clone() {
                px[(y * width + x) * 4..(y * width + x) * 4 + 3].copy_from_slice(&c);
            }
        }
    }

    /// The three words' boxes of [`page`].
    fn boxes() -> Vec<TextBox> {
        (0..3)
            .map(|n| TextBox {
                x: f64::from(n) * 40.0,
                y: 20.0,
                width: 30.0,
                height: 10.0,
            })
            .collect()
    }

    #[test]
    fn the_scan_itself_passes_with_perfect_scores() {
        let px = page(200, 120);
        let r = check(&px, &Drawing::Whole(&px), 200, 120, &boxes(), &SETTINGS);
        assert!((r.worst_ssim - 1.0).abs() < 1e-3, "{r:?}");
        assert_eq!((r.lost, r.added), (0, 0));
        assert!(r.ink_groups >= 3, "{r:?}");
        assert!(r.worst_tone < 1e-3, "{r:?}");
        assert_eq!(r.boxes, 3);
        assert_eq!(r.worst_box_cluster, [0.0; BOX_KINDS]);
        assert!(r.passes(&BOUNDS));
        // The scan's colour is taken with its red and blue moved onto its
        // green: where black bars and a red block share a square, the fit
        // moves them a little even without fringes; a fraction of a level.
        assert!(r.worst_colour < 0.1 && r.worst_group_colour < 0.5, "{r:?}");
        let pixel = Settings {
            fringe: 0,
            ..SETTINGS
        };
        let r = check(&px, &Drawing::Whole(&px), 200, 120, &boxes(), &pixel);
        assert!(
            r.worst_colour < 1e-3 && r.worst_group_colour < 1e-3,
            "{r:?}"
        );
    }

    #[test]
    fn a_page_with_a_word_missing_fails() {
        let px = page(200, 120);
        let mut broken = px.clone();
        // Paint out the second word.
        paint(&mut broken, 200, 40..70, 20..30, [230, 228, 220]);
        let r = check(&px, &Drawing::Whole(&broken), 200, 120, &boxes(), &SETTINGS);
        assert_eq!(r.lost, 1, "{r:?}");
        assert!(r.worst_ssim < 0.8, "{r:?}");
        assert!(r.worst_box_cluster[0] > BOUNDS.max_box_cluster[0], "{r:?}");
        assert!(!r.passes(&BOUNDS));
        // A whole tile of text gone: its structure is gone too.
        let mut blank = px.clone();
        paint(&mut blank, 200, 0..120, 0..64, [230, 228, 220]);
        let r = check(&px, &Drawing::Whole(&blank), 200, 120, &[], &SETTINGS);
        assert!(r.worst_ssim < BOUNDS.min_tile_ssim, "{r:?}");
        assert!(r.lost >= 2, "{r:?}");
    }

    #[test]
    fn ink_drawn_where_the_scan_has_none_fails() {
        let px = page(200, 120);
        // A bar of ink between the first two words (a bridge).
        let mut bridged = px.clone();
        paint(&mut bridged, 200, 30..40, 22..28, [30, 30, 30]);
        let r = check(
            &px,
            &Drawing::Whole(&bridged),
            200,
            120,
            &boxes(),
            &SETTINGS,
        );
        assert!(r.worst_box_cluster[1] > BOUNDS.max_box_cluster[1], "{r:?}");
        assert!(!r.passes(&BOUNDS));
        // The same away from the text: a mark the scan does not have.
        let mut marked = px.clone();
        paint(&mut marked, 200, 20..30, 100..110, [30, 30, 30]);
        let r = check(&px, &Drawing::Whole(&marked), 200, 120, &boxes(), &SETTINGS);
        assert_eq!(r.added, 1, "{r:?}");
        assert!(!r.passes(&BOUNDS));
    }

    #[test]
    fn a_stamp_turned_grey_fails_on_colour() {
        let px = page(200, 120);
        let mut grey = px.clone();
        for p in grey.as_chunks_mut::<4>().0 {
            let l = u8::try_from(
                (u32::from(p[0]) * 299 + u32::from(p[1]) * 587 + u32::from(p[2]) * 114) / 1000,
            )
            .unwrap();
            *p = [l, l, l, 255];
        }
        let r = check(&px, &Drawing::Whole(&grey), 200, 120, &boxes(), &SETTINGS);
        assert_eq!(r.lost, 0, "{r:?}");
        assert!(r.worst_colour > BOUNDS.max_tile_colour, "{r:?}");
        assert!(r.worst_group_colour > BOUNDS.max_group_colour, "{r:?}");
        assert!(!r.passes(&BOUNDS));
    }

    /// Paper with rows of black "glyphs" (bars 3 and 7 pixels wide, a
    /// pixel of soft edge) and a red one, the scan's red moved `shift`
    /// pixels right and its blue as far left (a lens's colour fringes);
    /// four bytes a pixel. Without fringes and with the red glyph black, it
    /// is the drawing of a faithful page and of a page with a red word drawn
    /// black.
    fn fringed(width: usize, height: usize, shift: f32, red_black: bool) -> Vec<u8> {
        // The ink's cover of a pixel column `x` (0 to 1).
        let cover = |x: f32| -> f32 {
            let mut c = 0.0_f32;
            for g in 0..12 {
                #[allow(clippy::cast_precision_loss)]
                let x0 = 10.0 + 16.0 * g as f32;
                let wide = if g % 3 == 0 { 7.0 } else { 3.0 };
                c = c.max(((x - x0 + 0.5).min(x0 + wide - x + 0.5)).clamp(0.0, 1.0));
            }
            c
        };
        let mut px = vec![0_u8; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                #[allow(clippy::cast_precision_loss)]
                let xf = x as f32;
                let text = (20..40).contains(&y) || (60..80).contains(&y);
                let red = (60..80).contains(&y) && (90..150).contains(&x) && !red_black;
                let ink = if red {
                    [200.0, 30.0, 40.0]
                } else {
                    [25.0, 25.0, 28.0]
                };
                let paper = [236.0_f32, 233.0, 226.0];
                let at = |dx: f32, c: usize| {
                    let k = if text { cover(xf - dx) } else { 0.0 };
                    super::super::raster::to_u8(paper[c] + (ink[c] - paper[c]) * k)
                };
                let i = (y * width + x) * 4;
                px[i..i + 4].copy_from_slice(&[at(shift, 0), at(0.0, 1), at(-shift, 2), 255]);
            }
        }
        px
    }

    #[test]
    fn colour_fringes_of_the_scan_are_not_a_change_of_colour_but_a_recoloured_word_is() {
        let (w, h) = (220, 100);
        let boxes: Vec<TextBox> = [20.0, 60.0]
            .iter()
            .map(|&y| TextBox {
                x: 8.0,
                y,
                width: 196.0,
                height: 20.0,
            })
            .collect();
        let scan = fringed(w, h, 1.0, false);
        let faithful = fringed(w, h, 0.0, false);
        let red_black = fringed(w, h, 0.0, true);
        // Pixel by pixel, the fringes fail the word-box colour measure.
        let pixel = Settings {
            fringe: 0,
            ..SETTINGS
        };
        let r = check(&scan, &Drawing::Whole(&faithful), w, h, &boxes, &pixel);
        assert!(r.worst_box_cluster[4] > BOUNDS.max_box_cluster[4], "{r:?}");
        // With the planes moved back onto the green, the page passes.
        let r = check(&scan, &Drawing::Whole(&faithful), w, h, &boxes, &SETTINGS);
        assert!(r.worst_box_cluster[4] <= BOUNDS.max_box_cluster[4], "{r:?}");
        assert!(r.worst_group_colour <= BOUNDS.max_group_colour, "{r:?}");
        // The red word drawn black fails both colour measures, far out.
        let r = check(&scan, &Drawing::Whole(&red_black), w, h, &boxes, &SETTINGS);
        assert!(
            r.worst_box_cluster[4] > 3.0 * BOUNDS.max_box_cluster[4],
            "{r:?}"
        );
        assert!(
            r.worst_group_colour > 2.0 * BOUNDS.max_group_colour,
            "{r:?}"
        );
        // The shift measured is the one made.
        let (cols, rows, shifts) = channel_shifts(&scan, w, h, 2);
        assert_eq!((cols, rows), (2, 1));
        assert!((shifts[0][0][0] - 1.0).abs() < 0.25, "{shifts:?}");
        assert!((shifts[0][1][0] + 1.0).abs() < 0.25, "{shifts:?}");
        assert!(shifts[0][0][1].abs() < 0.1, "{shifts:?}");
        // A page without fringes does not move.
        let (_, _, still) = channel_shifts(&faithful, w, h, 2);
        assert!(
            still.iter().flatten().flatten().all(|s| s.abs() < 0.1),
            "{still:?}"
        );
    }

    #[test]
    fn layers_draw_background_then_pictures_then_inks() {
        // 4 x 2 page: background grey 200 everywhere, a picture over pixel
        // (0, 0), a red ink at pixel (3, 1).
        let background = Small {
            width: 1,
            height: 1,
            rgb: vec![200, 200, 200],
            weight: vec![1],
        };
        let mut mask = Bitmap::new(4, 2);
        mask.set_run(1, 3, 4);
        // And a blue soft ink over pixels (1, 1) and (2, 1): a third of it
        // at the first, all of it at the second.
        let mut soft = super::super::edge::Coverage::new(1, 1, 2, 1, 2);
        soft.values = vec![1, 3];
        let inks = vec![
            ([255, 0, 0], Cover::Stencil(mask)),
            ([0, 0, 255], Cover::Soft(soft)),
        ];
        let pictures = vec![(
            Rect {
                x0: 0,
                y0: 0,
                x1: 1,
                y1: 1,
            },
            vec![10, 20, 30, 255],
        )];
        let drawing = Drawing::Layers {
            background: &background,
            background_scale: 4,
            pictures: &pictures,
            inks: &inks,
        };
        let out = compose(&drawing, 4, 2);
        assert_eq!(&out[..4], &[10, 20, 30, 255]);
        assert_eq!(&out[4..8], &[200, 200, 200, 255]);
        assert_eq!(&out[28..32], &[255, 0, 0, 255]);
        // 200 a third of the way to blue; then blue; the soft mask's
        // rectangle ends before pixel (3, 1).
        assert_eq!(&out[20..24], &[133, 133, 218, 255]);
        assert_eq!(&out[24..28], &[0, 0, 255, 255]);
        assert_eq!(&out[16..20], &[200, 200, 200, 255]);
    }

    #[test]
    fn a_background_covers_whole_cells_from_the_top_left() {
        // 5 pixels wide, cells of 2: three cells cover 6 pixels, the last
        // one past the page. Each pixel takes the cell it lies in where the
        // cells are flat.
        let background = Small {
            width: 3,
            height: 1,
            rgb: vec![0, 0, 0, 0, 0, 0, 90, 90, 90],
            weight: vec![1; 3],
        };
        let drawing = Drawing::Layers {
            background: &background,
            background_scale: 2,
            pictures: &[],
            inks: &[],
        };
        let out = compose(&drawing, 5, 1);
        // Pixel 4 is the first pixel of the third cell: three quarters of
        // the way from the second cell's centre to the third's (stretched
        // over the page's 5 pixels instead, it would be the third cell's
        // own colour).
        assert_eq!(out[16], 68);
        assert_eq!(out[0], 0);
    }
}
