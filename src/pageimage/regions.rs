//! Image regions: photos and detailed logos, which the layered page keeps
//! as pictures of their own and never turns into a stencil.
//!
//! The page is cut into square cells. A cell outside the text boxes is a
//! picture cell when most of its pixels are not paper, many are mid-tones
//! (neither paper nor solid ink) and its luminance varies (a flat tint, a
//! highlighter stroke or a coffee stain does not). Picture cells that touch
//! form a group; a group big enough on both axes becomes a rectangle (its
//! bounding box and a cell of margin), and rectangles that overlap are
//! merged. A pen stroke or a line of handwriting is not a picture: too few
//! of its cells' pixels are off the paper.

/// A rectangle of the page, in pixels: `x0..x1` by `y0..y1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    /// Left column.
    pub x0: usize,
    /// Top row.
    pub y0: usize,
    /// One past the right column.
    pub x1: usize,
    /// One past the bottom row.
    pub y1: usize,
}

impl Rect {
    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> usize {
        self.x1 - self.x0
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> usize {
        self.y1 - self.y0
    }

    /// Whether the two rectangles share a pixel.
    #[must_use]
    pub fn overlaps(&self, other: &Rect) -> bool {
        self.x0 < other.x1 && other.x0 < self.x1 && self.y0 < other.y1 && other.y0 < self.y1
    }

    /// The smallest rectangle holding both.
    #[must_use]
    pub fn union(&self, other: &Rect) -> Rect {
        Rect {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }
}

/// The rule's numbers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rule {
    /// Cell side in pixels.
    pub cell: usize,
    /// A pixel is off the paper when its luminance is this far from the
    /// paper's, or its colourfulness (largest minus smallest channel) is
    /// above this.
    pub off_paper: u8,
    /// Fraction of a picture cell's pixels that are off the paper.
    pub min_off_paper: f32,
    /// Fraction of a picture cell's pixels that are mid-tones (luminance
    /// between [`MID_DARK`] and the paper less `off_paper`).
    pub min_mid: f32,
    /// Standard deviation of a picture cell's luminance.
    pub min_spread: f32,
    /// A group must span this many cells on each axis.
    pub min_side_cells: usize,
    /// A cell with more than this fraction of text-box pixels is never a
    /// picture cell.
    pub max_text: f32,
}

/// Luminance under which a pixel counts as solid ink, not a mid-tone.
pub const MID_DARK: u8 = 50;

/// The picture rectangles of a `width` x `height` page (`rgbx`, four bytes
/// a pixel; `lum` its luminance; `zone` non-zero inside text boxes), whose
/// paper has luminance `paper`.
#[must_use]
#[allow(clippy::many_single_char_names)] // pixel and cell coordinates and counts
pub fn find(
    rgbx: &[u8],
    lum: &[u8],
    zone: &[u8],
    width: usize,
    height: usize,
    paper: u8,
    rule: &Rule,
) -> Vec<Rect> {
    let c = rule.cell;
    let (cw, ch) = (width.div_ceil(c), height.div_ceil(c));
    // Per cell: pixels, off the paper, mid-tones, in text boxes, sum, sum of
    // squares.
    let mut n = vec![0_u32; cw * ch];
    let mut off = vec![0_u32; cw * ch];
    let mut mid = vec![0_u32; cw * ch];
    let mut text = vec![0_u32; cw * ch];
    let mut sum = vec![0_u64; cw * ch];
    let mut sq = vec![0_u64; cw * ch];
    let mid_top = paper.saturating_sub(rule.off_paper);
    for y in 0..height {
        let base = (y / c) * cw;
        let row = y * width;
        for x in 0..width {
            let i = row + x;
            let cell = base + x / c;
            let v = lum[i];
            let p = &rgbx[4 * i..4 * i + 3];
            let colour = p.iter().max().unwrap_or(&0) - p.iter().min().unwrap_or(&0);
            n[cell] += 1;
            off[cell] += u32::from(v.abs_diff(paper) > rule.off_paper || colour > rule.off_paper);
            mid[cell] += u32::from(v > MID_DARK && v < mid_top);
            text[cell] += u32::from(zone[i] != 0);
            sum[cell] += u64::from(v);
            sq[cell] += u64::from(v) * u64::from(v);
        }
    }
    let picture: Vec<u8> = (0..cw * ch)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let total = n[i] as f32;
            #[allow(clippy::cast_precision_loss)]
            let (o, m, t) = (off[i] as f32, mid[i] as f32, text[i] as f32);
            #[allow(clippy::cast_precision_loss)]
            let mean = sum[i] as f32 / total;
            #[allow(clippy::cast_precision_loss)]
            let var = (sq[i] as f32 / total - mean * mean).max(0.0);
            u8::from(
                t <= rule.max_text * total
                    && o >= rule.min_off_paper * total
                    && m >= rule.min_mid * total
                    && var.sqrt() >= rule.min_spread,
            )
        })
        .collect();
    let (runs, labels, count) = super::ink::groups(&picture, cw, ch);
    let mut boxes: Vec<Option<[usize; 4]>> = vec![None; count];
    for (run, &label) in runs.iter().zip(&labels) {
        let b = &mut boxes[label as usize];
        let (x0, x1, y) = (run.x0 as usize, run.x1 as usize, run.y as usize);
        *b = Some(match *b {
            None => [x0, y, x1, y + 1],
            Some([a, b0, c1, d]) => [a.min(x0), b0.min(y), c1.max(x1), d.max(y + 1)],
        });
    }
    let mut rects: Vec<Rect> = boxes
        .into_iter()
        .flatten()
        .filter(|b| b[2] - b[0] >= rule.min_side_cells && b[3] - b[1] >= rule.min_side_cells)
        .map(|b| Rect {
            x0: b[0].saturating_sub(1) * c,
            y0: b[1].saturating_sub(1) * c,
            x1: ((b[2] + 1) * c).min(width),
            y1: ((b[3] + 1) * c).min(height),
        })
        .collect();
    merge(&mut rects);
    rects
}

/// Merge overlapping rectangles of `rects` until none overlap, then sort
/// them top to bottom, left to right. Each rectangle in turn takes in every
/// one already merged that it overlaps, growing as it does, so those kept
/// never overlap: quadratic in the rectangles at worst (a merge removes
/// one). The result does not depend on the order: a merge only grows a
/// rectangle, so two that would overlap at any point end up one.
pub fn merge(rects: &mut Vec<Rect>) {
    let mut kept: Vec<Rect> = Vec::with_capacity(rects.len());
    for mut r in rects.drain(..) {
        while let Some(k) = kept.iter().position(|o| o.overlaps(&r)) {
            r = r.union(&kept.swap_remove(k));
        }
        kept.push(r);
    }
    kept.sort_by_key(|r| (r.y0, r.x0));
    *rects = kept;
}

#[cfg(test)]
mod tests {
    use super::*;

    const RULE: Rule = Rule {
        cell: 8,
        off_paper: 24,
        min_off_paper: 0.6,
        min_mid: 0.4,
        min_spread: 10.0,
        min_side_cells: 3,
        max_text: 0.3,
    };

    /// A `w` x `h` page of paper 235 with `paint(x, y)` giving each pixel.
    fn page(w: usize, h: usize, paint: impl Fn(usize, usize) -> [u8; 3]) -> (Vec<u8>, Vec<u8>) {
        let mut rgbx = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                let p = paint(x, y);
                rgbx.extend_from_slice(&[p[0], p[1], p[2], 255]);
            }
        }
        let lum = super::super::raster::luminance(&rgbx);
        (rgbx, lum)
    }

    #[test]
    fn merging_gives_what_merging_pair_by_pair_until_none_overlap_gives() {
        // Merging the first overlapping pair and starting again, the way
        // the result is defined.
        let by_pairs = |mut rects: Vec<Rect>| {
            let mut merged = true;
            while merged {
                merged = false;
                'outer: for i in 0..rects.len() {
                    for j in i + 1..rects.len() {
                        if rects[i].overlaps(&rects[j]) {
                            rects[i] = rects[i].union(&rects[j]);
                            rects.swap_remove(j);
                            merged = true;
                            break 'outer;
                        }
                    }
                }
            }
            rects.sort_by_key(|r| (r.y0, r.x0));
            rects
        };
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            usize::try_from(state % n).unwrap()
        };
        for round in 0..200 {
            let count = 1 + round % 40;
            let rects: Vec<Rect> = (0..count)
                .map(|_| {
                    let (x0, y0) = (next(500), next(500));
                    Rect {
                        x0,
                        y0,
                        x1: x0 + 1 + next(60),
                        y1: y0 + 1 + next(60),
                    }
                })
                .collect();
            let mut merged = rects.clone();
            merge(&mut merged);
            assert_eq!(merged, by_pairs(rects), "round {round}");
        }
        // Two apart, joined by a third that grows into both.
        let r = |x0, x1| Rect {
            x0,
            y0: 0,
            x1,
            y1: 10,
        };
        let mut chain = vec![r(0, 10), r(20, 30), r(8, 22)];
        merge(&mut chain);
        assert_eq!(chain, [r(0, 30)]);
    }

    #[test]
    fn a_textured_colour_patch_is_a_picture_and_a_flat_tint_is_not() {
        let (rgbx, lum) = page(160, 160, |x, y| {
            if (40..100).contains(&x) && (40..100).contains(&y) {
                // A photo-like patch: mid-tones that vary.
                let v = u8::try_from(80 + (x * 7 + y * 13) % 90).unwrap();
                [v, v / 2 + 40, 200 - v / 2]
            } else if (110..150).contains(&x) && (20..140).contains(&y) {
                // A flat highlighter tint.
                [250, 240, 100]
            } else {
                [235, 235, 235]
            }
        });
        let zone = vec![0_u8; lum.len()];
        let rects = find(&rgbx, &lum, &zone, 160, 160, 235, &RULE);
        assert_eq!(rects.len(), 1, "{rects:?}");
        let r = rects[0];
        assert!(
            r.x0 <= 40 && r.x1 >= 100 && r.y0 <= 40 && r.y1 >= 100,
            "{r:?}"
        );
        assert!(r.x1 <= 112, "the tint is not part of it: {r:?}");
    }

    #[test]
    fn pen_strokes_and_text_boxes_are_not_pictures() {
        // Thin dark diagonal strokes every 6 pixels.
        let (rgbx, lum) = page(160, 160, |x, y| {
            if (x + y) % 6 < 2 {
                [30, 30, 90]
            } else {
                [235, 235, 235]
            }
        });
        let zone = vec![0_u8; lum.len()];
        assert!(find(&rgbx, &lum, &zone, 160, 160, 235, &RULE).is_empty());
        // The patch of the first test, but inside a text box.
        let (rgbx, lum) = page(160, 160, |x, y| {
            let v = u8::try_from(80 + (x * 7 + y * 13) % 90).unwrap();
            [v, v, v]
        });
        let zone = vec![1_u8; lum.len()];
        assert!(find(&rgbx, &lum, &zone, 160, 160, 235, &RULE).is_empty());
    }
}
