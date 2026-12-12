//! Orientation: pages fed turned, a block turned in place, and the pixels an EXIF Orientation tag asks a viewer to
//! turn back.
//!
//! All transforms are pixel permutations (no resampling), so the turned page carries exactly the pixels of the
//! upright one and its line boxes follow by exact arithmetic.
//!
//! # EXIF Orientation (tag 0x0112)
//!
//! The tag says how a viewer must transform the *stored* pixels to display the page upright (TIFF 6.0 / Exif 2.3:
//! "the 0th row and 0th column represent the visual top and left", and so on):
//!
//! | tag | stored row 0 is | stored column 0 is | to display the stored pixels |
//! |---|---|---|---|
//! | 1 | top | left | as they are |
//! | 2 | top | right | mirror left to right |
//! | 3 | bottom | right | turn 180 |
//! | 4 | bottom | left | mirror top to bottom |
//! | 5 | left | top | transpose (mirror left to right, then turn 270 clockwise) |
//! | 6 | right | top | turn 90 clockwise |
//! | 7 | right | bottom | transverse (mirror left to right, then turn 90 clockwise) |
//! | 8 | left | bottom | turn 270 clockwise |
//!
//! A stored page is the upright page transformed by the inverse of that: mirrored left to right when the tag is
//! 2, 4, 5 or 7, then turned clockwise by [`ExifTag::stored_turn_cw`] (the "mirror, then turn" order).

use crate::image::Image;
use crate::page::{Page, Rect};

/// The pages that carry the EXIF variants: two stress pages (dense text, a table) and two realistic ones (a
/// thermal receipt, a tax form). None is a trap twin and no two share a document.
pub const EXIF_PAGES: &[&str] = &["page_dense", "page_table", "rd_grocery", "rd_w2"];

/// One EXIF orientation value and how it is stored and displayed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExifTag {
    pub tag: u8,
    /// What a viewer does with the stored pixels.
    pub meaning: &'static str,
    /// The stored pixels are the upright page mirrored left to right ...
    pub mirrored: bool,
    /// ... then turned this many degrees clockwise.
    pub stored_turn_cw: u16,
}

pub const EXIF: [ExifTag; 8] = [
    ExifTag { tag: 1, meaning: "normal", mirrored: false, stored_turn_cw: 0 },
    ExifTag { tag: 2, meaning: "mirror_horizontal", mirrored: true, stored_turn_cw: 0 },
    ExifTag { tag: 3, meaning: "turn_180", mirrored: false, stored_turn_cw: 180 },
    ExifTag { tag: 4, meaning: "mirror_vertical", mirrored: true, stored_turn_cw: 180 },
    ExifTag { tag: 5, meaning: "transpose", mirrored: true, stored_turn_cw: 270 },
    ExifTag { tag: 6, meaning: "turn_90_cw", mirrored: false, stored_turn_cw: 270 },
    ExifTag { tag: 7, meaning: "transverse", mirrored: true, stored_turn_cw: 90 },
    ExifTag { tag: 8, meaning: "turn_270_cw", mirrored: false, stored_turn_cw: 90 },
];

pub fn exif_tag(tag: u8) -> Option<&'static ExifTag> {
    EXIF.iter().find(|t| t.tag == tag)
}

impl ExifTag {
    /// The stored pixels for an upright page.
    pub fn store(&self, upright: &Image) -> Image {
        if self.mirrored { upright.mirrored().turned_cw(self.stored_turn_cw) } else { upright.turned_cw(self.stored_turn_cw) }
    }

    /// What a viewer that honours the tag shows for stored pixels: the inverse of [`ExifTag::store`], written from
    /// the table above (mirror first for the transposes), not from the inverse of `store`.
    pub fn display(&self, stored: &Image) -> Image {
        match self.tag {
            1 => stored.clone(),
            2 => stored.mirrored(),
            3 => stored.turned_cw(180),
            4 => stored.mirrored().turned_cw(180),
            5 => stored.mirrored().turned_cw(270),
            6 => stored.turned_cw(90),
            7 => stored.mirrored().turned_cw(90),
            _ => stored.turned_cw(270),
        }
    }

    /// Source-to-output maps (row-major 2x3, continuous pixel-edge coordinates) of [`ExifTag::store`] on a page of
    /// `w` x `h`, in the order they apply.
    pub fn store_maps(&self, w: usize, h: usize) -> Vec<[f64; 6]> {
        let mut v = Vec::new();
        if self.mirrored {
            v.push(mirror_map(w));
        }
        if self.stored_turn_cw != 0 {
            // a mirror keeps the size; a turn of 90 or 270 swaps it, but it is the last step
            v.push(turn_map(self.stored_turn_cw, w, h));
        }
        v
    }
}

/// Left-to-right mirror of an image `w` wide: x' = w - x.
pub fn mirror_map(w: usize) -> [f64; 6] {
    [-1.0, 0.0, w as f64, 0.0, 1.0, 0.0]
}

/// Clockwise turn of a `w` x `h` image by `deg`: the output is `h` x `w` for 90 and 270.
pub fn turn_map(deg: u16, w: usize, h: usize) -> [f64; 6] {
    let (w, h) = (w as f64, h as f64);
    match deg % 360 {
        90 => [0.0, -1.0, h, 1.0, 0.0, 0.0],
        180 => [-1.0, 0.0, w, 0.0, -1.0, h],
        270 => [0.0, 1.0, 0.0, -1.0, 0.0, w],
        _ => [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    }
}

// ---- a block turned in place --------------------------------------------------------------------------

/// Fewest and most truth lines in a turned block.
const MIN_LINES: usize = 2;
const MAX_LINES: usize = 12;
/// A block carries at most this share of the page's truth characters, so that the page stays upright.
const MAX_SHARE_PERCENT: usize = 40;
/// A block carries at least this many truth characters (a few words, not a lone number).
const MIN_CHARS: usize = 24;
/// Ink-mask cell size in pixels: the free-space test works on cells that are conservative by up to this much.
const CELL: i64 = 4;
/// Paper kept around the block when it is cut out, and clear space kept around the turned block.
const PAD: i64 = 8;
const CLEAR: i64 = 14;
/// Smallest distance of the turned block from the page edge.
const EDGE: i64 = 24;
/// Pixels this much darker than the paper count as ink.
const INK_DELTA: i64 = 40;
/// Share of the cut-out area's ink that may lie outside the block's own line boxes (rules, frames).
const FOREIGN_INK_PERCENT: usize = 15;

/// One way to turn a block in place: lines `first..=last`, cut from `from`, pasted at `to` (same size, width and
/// height swapped).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub first: usize,
    pub last: usize,
    pub from: Rect,
    pub to: Rect,
    /// Ink cells (4 x 4 pixels) in the cut-out area outside the block's own line boxes: rules or frames the cut
    /// leaves broken. 0 for a block that sits in clear paper.
    pub foreign_cells: u32,
}

impl Placement {
    /// Number of truth lines in the block.
    pub fn lines(&self) -> usize {
        self.last + 1 - self.first
    }
}

/// The placements a seed should choose among: clean blocks of three lines or more, then clean blocks, then
/// blocks of three lines or more, then any (the first non-empty tier).
pub fn preferred(all: &[Placement]) -> Vec<Placement> {
    let tiers: [&dyn Fn(&Placement) -> bool; 4] =
        [&|p| p.foreign_cells == 0 && p.lines() >= 3, &|p| p.foreign_cells == 0, &|p| p.lines() >= 3, &|_| true];
    tiers.iter().map(|t| all.iter().filter(|p| t(p)).copied().collect::<Vec<_>>()).find(|v| !v.is_empty()).unwrap_or_default()
}

/// Per-channel median of the page: the paper colour.
pub fn paper_rgb(page: &Page) -> [f32; 3] {
    let mut hist = [[0u32; 256]; 3];
    for p in page.rgb.chunks_exact(3) {
        for c in 0..3 {
            hist[c][usize::from(p[c])] += 1;
        }
    }
    let half = (page.w * page.h) as u32 / 2;
    let median = |h: &[u32; 256]| {
        let mut acc = 0;
        for (v, &n) in h.iter().enumerate() {
            acc += n;
            if acc > half {
                return v as f32;
            }
        }
        255.0
    };
    [median(&hist[0]), median(&hist[1]), median(&hist[2])]
}

/// Ink on a grid of `CELL`-pixel cells with a summed-area table, so that "is there ink in this rectangle" costs four reads.
struct InkGrid {
    cw: usize,
    ch: usize,
    sat: Vec<u32>,
}

impl InkGrid {
    fn new(page: &Page) -> InkGrid {
        let paper = paper_rgb(page);
        let paper_luma = (0.299 * paper[0] + 0.587 * paper[1] + 0.114 * paper[2]) as i64;
        let (cw, ch) = (page.w.div_ceil(CELL as usize), page.h.div_ceil(CELL as usize));
        let mut cells = vec![0u32; cw * ch];
        for y in 0..page.h {
            let row = &page.rgb[y * page.w * 3..(y + 1) * page.w * 3];
            let crow = &mut cells[(y / CELL as usize) * cw..(y / CELL as usize + 1) * cw];
            for (x, p) in row.chunks_exact(3).enumerate() {
                let luma = (299 * i64::from(p[0]) + 587 * i64::from(p[1]) + 114 * i64::from(p[2])) / 1000;
                if luma + INK_DELTA < paper_luma {
                    crow[x / CELL as usize] = 1;
                }
            }
        }
        let mut sat = vec![0u32; (cw + 1) * (ch + 1)];
        for y in 0..ch {
            let mut run = 0;
            for x in 0..cw {
                run += cells[y * cw + x];
                sat[(y + 1) * (cw + 1) + x + 1] = sat[y * (cw + 1) + x + 1] + run;
            }
        }
        InkGrid { cw, ch, sat }
    }

    /// Ink cells in the cell rectangle [cx0, cx1) x [cy0, cy1).
    fn cells(&self, cx0: i64, cy0: i64, cx1: i64, cy1: i64) -> u32 {
        let (cx0, cx1) = (cx0.clamp(0, self.cw as i64) as usize, cx1.clamp(0, self.cw as i64) as usize);
        let (cy0, cy1) = (cy0.clamp(0, self.ch as i64) as usize, cy1.clamp(0, self.ch as i64) as usize);
        if cx0 >= cx1 || cy0 >= cy1 {
            return 0;
        }
        let at = |x: usize, y: usize| self.sat[y * (self.cw + 1) + x];
        at(cx1, cy1) + at(cx0, cy0) - at(cx1, cy0) - at(cx0, cy1)
    }

    /// Ink cells touching the rectangle (cells rounded outward).
    fn touching(&self, r: &Rect) -> u32 {
        if r.x0 >= r.x1 || r.y0 >= r.y1 {
            return 0;
        }
        self.cells(
            r.x0.div_euclid(CELL),
            r.y0.div_euclid(CELL),
            (r.x1 + CELL - 1).div_euclid(CELL),
            (r.y1 + CELL - 1).div_euclid(CELL),
        )
    }

    /// Ink cells touching `r` but not the cut-out area `cut`: the four strips of `r` around `cut` (all of `r`
    /// when they do not meet). The cut-out area keeps `PAD` of paper around its ink, so no cell of a strip
    /// holds ink of the block itself.
    fn ink_outside(&self, r: &Rect, cut: &Rect) -> u32 {
        let i = clip(r, cut);
        if i.x0 >= i.x1 || i.y0 >= i.y1 {
            return self.touching(r);
        }
        [
            Rect { x0: r.x0, y0: r.y0, x1: r.x1, y1: i.y0 },
            Rect { x0: r.x0, y0: i.y1, x1: r.x1, y1: r.y1 },
            Rect { x0: r.x0, y0: i.y0, x1: i.x0, y1: i.y1 },
            Rect { x0: i.x1, y0: i.y0, x1: r.x1, y1: i.y1 },
        ]
        .iter()
        .map(|s| self.touching(s))
        .sum()
    }
}

/// Every way to turn a block of consecutive truth lines in place on this page, in a fixed order: for each
/// block (`first`, then `last`) the anchors centre, the four corners of the block's area, then the left and
/// right page margins at the block's top and middle.
///
/// A placement is valid when the block's area (its line boxes plus `PAD`) holds no other truth line and little
/// ink beyond its own lines, and the turned block stays `EDGE` pixels inside the page, `CLEAR` pixels away from
/// every other truth line, and over paper (no ink within `PAD` of it) outside the cut-out area. The block has
/// `MIN_LINES` to `MAX_LINES` lines, at least `MIN_CHARS` and at most `MAX_SHARE_PERCENT` of the page's
/// truth characters.
pub fn placements(page: &Page) -> Vec<Placement> {
    let n = page.boxes.len();
    let chars: Vec<usize> = page.truth.iter().map(|t| t.chars().count()).collect();
    let total: usize = chars.iter().sum();
    let grid = InkGrid::new(page);
    let (pw, ph) = (page.w as i64, page.h as i64);
    let page_rect = Rect { x0: 0, y0: 0, x1: pw, y1: ph };
    let mut out = Vec::new();
    for first in 0..n {
        let mut area = page.boxes[first];
        let mut sum = chars[first];
        for last in first + 1..n.min(first + MAX_LINES) {
            area = area.union(&page.boxes[last]);
            sum += chars[last];
            if sum * 100 > total * MAX_SHARE_PERCENT {
                break;
            }
            if last + 1 - first < MIN_LINES || sum < MIN_CHARS {
                continue;
            }
            let r = clip(&area.inflate(PAD), &page_rect);
            if page.boxes.iter().enumerate().any(|(j, b)| (j < first || j > last) && b.intersects(&r)) {
                continue;
            }
            let own: u32 = page.boxes[first..=last].iter().map(|b| grid.touching(b)).sum();
            let all = grid.touching(&r);
            let foreign_cells = all.saturating_sub(own);
            if foreign_cells as usize * 100 > all as usize * FOREIGN_INK_PERCENT {
                continue;
            }
            let (fw, fh) = (r.height(), r.width());
            let (cx, cy) = ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2);
            let anchors = [
                (cx - fw / 2, cy - fh / 2),
                (r.x0, r.y0),
                (r.x1 - fw, r.y0),
                (r.x0, r.y1 - fh),
                (r.x1 - fw, r.y1 - fh),
                (EDGE, r.y0),
                (pw - EDGE - fw, r.y0),
                (EDGE, cy - fh / 2),
                (pw - EDGE - fw, cy - fh / 2),
            ];
            let mut seen: Vec<(i64, i64)> = Vec::new();
            for (x0, y0) in anchors {
                if seen.contains(&(x0, y0)) {
                    continue;
                }
                seen.push((x0, y0));
                let to = Rect { x0, y0, x1: x0 + fw, y1: y0 + fh };
                if to.x0 < EDGE || to.y0 < EDGE || to.x1 > pw - EDGE || to.y1 > ph - EDGE {
                    continue;
                }
                let clear = to.inflate(CLEAR);
                if page.boxes.iter().enumerate().any(|(j, b)| (j < first || j > last) && b.intersects(&clear)) {
                    continue;
                }
                if grid.ink_outside(&to.inflate(PAD), &r) > 0 {
                    continue;
                }
                out.push(Placement { first, last, from: r, to, foreign_cells });
            }
        }
    }
    out
}

fn clip(a: &Rect, b: &Rect) -> Rect {
    Rect { x0: a.x0.max(b.x0), y0: a.y0.max(b.y0), x1: a.x1.min(b.x1), y1: a.y1.min(b.y1) }
}

/// Whether the page has a block that can be turned in place (a mixed variant exists for the page).
pub fn has_block(page: &Page) -> bool {
    !placements(page).is_empty()
}

/// The box of a line of the block after the block is turned `turn_cw` (90 or 270) clockwise: `b` lies within
/// `p.from`, the result within `p.to`.
pub fn turned_box(p: &Placement, turn_cw: u16, b: &Rect) -> Rect {
    let (w, h) = (p.from.width(), p.from.height());
    let (lx0, ly0, lx1, ly1) = (b.x0 - p.from.x0, b.y0 - p.from.y0, b.x1 - p.from.x0, b.y1 - p.from.y0);
    if turn_cw == 90 {
        Rect { x0: p.to.x0 + h - ly1, y0: p.to.y0 + lx0, x1: p.to.x0 + h - ly0, y1: p.to.y0 + lx1 }
    } else {
        Rect { x0: p.to.x0 + ly0, y0: p.to.y0 + w - lx1, x1: p.to.x0 + ly1, y1: p.to.y0 + w - lx0 }
    }
}
