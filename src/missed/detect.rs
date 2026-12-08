//! Candidate regions: ink on the upright page that no pass-1 word covers.
//!
//! The steps, on the page's grey pixels ([`detect`]):
//!
//! 1. **Ink** is a pixel clearly darker than the mean of its neighbourhood
//!    (a square window of 1.5 median line heights, at least 10 pixels, each
//!    side): darker by more than 16 grey levels and below 225. The mean is a
//!    running box sum, one column of sums and one row at a time, so the page
//!    needs no integral image.
//! 2. **Rulings** are runs of ink at least 4 line heights (at least 60
//!    pixels) long, horizontal or vertical; they and 2 pixels around them
//!    are not ink here.
//! 3. **Covered** ink is inside a pass-1 word's box grown by 0.3 line heights
//!    left and right and 0.25 up and down.
//! 4. The uncovered ink is cut into 8-connected **components** (run-length
//!    labelling: memory grows with the runs, not the page), and these are
//!    dropped: specks (below 0.004 squared line heights, at least 6 pixels),
//!    solid blobs (more than 55 % filled and both sides above 2 line heights:
//!    punch holes, staples), long thin strokes (a side above 12 line heights
//!    and under 30 % filled: frames) and large shapes at the page's edge (a
//!    side above 6 line heights: scanner borders, edge shadows).
//! 5. Components no more than 1.2 line heights apart across and 0.9 apart
//!    down are grouped into **blocks**; a block with less ink than 0.06
//!    squared line heights, narrower than 0.4 or lower than 0.45 line
//!    heights is dropped. The rest are the page's [`Unit`]s, top to bottom,
//!    at most [`MAX_UNITS`] (the heaviest kept).
//!
//! The line height is the median height of the pass-1 words taller than 4
//! pixels, or the page height / 110 on a page without words, clamped to 12 to
//! 120 pixels. The constants are those of the experiment that measured the
//! second pass (`x-reread`, 362 synthetic pages).
//!
//! [`detect`] also returns the page's ink with the rulings taken out, as one
//! bit per pixel ([`InkMask`]), for the ink gate of [`super`].
//!
//! **Budget.** The ink and rulings take 2 bytes a page pixel and the mask 1
//! bit, as the page's own grey pixels do. The labelling holds at most
//! [`MAX_RUNS`] runs (28 bytes each), the grouping at most [`MAX_COMPONENTS`]
//! components and [`MAX_GRID_ENTRIES`] grid entries; a page past any of
//! them finds no region ([`Detection::over_budget`]).

use std::collections::HashMap;

/// The most candidate regions read on one page (the heaviest by ink).
pub const MAX_UNITS: usize = 80;

/// The most runs of uncovered ink labelled on one page (about 28 bytes
/// each: 56 MB at most).
pub const MAX_RUNS: usize = 2_000_000;
/// The most components grouped into blocks on one page, after the specks,
/// blobs, frames and edge shapes are dropped.
pub const MAX_COMPONENTS: usize = 100_000;
/// The most entries of the grouping's grid (a component is entered in every
/// cell its box meets).
pub const MAX_GRID_ENTRIES: usize = 4_000_000;

/// A rectangle in page pixels, `[x0, x1) x [y0, y1)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Area {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Area {
    /// The rectangle of a box given by its top-left corner and size.
    #[must_use]
    pub fn of(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x0: x,
            y0: y,
            x1: x + width,
            y1: y + height,
        }
    }

    #[must_use]
    pub fn width(&self) -> f64 {
        self.x1 - self.x0
    }

    #[must_use]
    pub fn height(&self) -> f64 {
        self.y1 - self.y0
    }

    #[must_use]
    pub fn area(&self) -> f64 {
        self.width().max(0.0) * self.height().max(0.0)
    }

    /// Whether the rectangle has finite edges and a positive width and
    /// height.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        [self.x0, self.y0, self.x1, self.y1]
            .iter()
            .all(|v| v.is_finite())
            && self.x1 > self.x0
            && self.y1 > self.y0
    }

    /// Whether the rectangle is valid ([`is_valid`](Self::is_valid)) and
    /// lies inside `outer`, edges included, give or take `slack`.
    #[must_use]
    pub fn is_inside(&self, outer: &Self, slack: f64) -> bool {
        self.is_valid()
            && self.x0 >= outer.x0 - slack
            && self.y0 >= outer.y0 - slack
            && self.x1 <= outer.x1 + slack
            && self.y1 <= outer.y1 + slack
    }

    /// The rectangle with its edges in order and clipped to a page of
    /// `width` x `height` (`None` if an edge is not finite). A rectangle off
    /// the page clips to one without area.
    #[must_use]
    #[allow(clippy::cast_precision_loss)] // a page side is far below 2^52
    pub fn clipped(&self, width: usize, height: usize) -> Option<Self> {
        if ![self.x0, self.y0, self.x1, self.y1]
            .iter()
            .all(|v| v.is_finite())
        {
            return None;
        }
        let (w, h) = (width as f64, height as f64);
        Some(Self {
            x0: self.x0.min(self.x1).clamp(0.0, w),
            y0: self.y0.min(self.y1).clamp(0.0, h),
            x1: self.x0.max(self.x1).clamp(0.0, w),
            y1: self.y0.max(self.y1).clamp(0.0, h),
        })
    }

    /// The area two rectangles share (0 if they do not meet).
    #[must_use]
    pub fn intersection(&self, other: &Self) -> f64 {
        let w = self.x1.min(other.x1) - self.x0.max(other.x0);
        let h = self.y1.min(other.y1) - self.y0.max(other.y0);
        if w > 0.0 && h > 0.0 { w * h } else { 0.0 }
    }

    /// The centre.
    #[must_use]
    pub fn centre(&self) -> (f64, f64) {
        (
            f64::midpoint(self.x0, self.x1),
            f64::midpoint(self.y0, self.y1),
        )
    }

    /// Whether the point lies in the rectangle, edges included.
    #[must_use]
    pub fn holds(&self, (x, y): (f64, f64)) -> bool {
        x >= self.x0 && x <= self.x1 && y >= self.y0 && y <= self.y1
    }

    /// The experiment's overlap rule: the shared area is at least 30 % of the
    /// smaller box, or either box's centre lies in the other.
    #[must_use]
    pub fn overlaps(&self, other: &Self) -> bool {
        let smaller = self.area().min(other.area()).max(1.0);
        self.intersection(other) / smaller >= 0.3
            || other.holds(self.centre())
            || self.holds(other.centre())
    }
}

/// One candidate region: a block of ink no pass-1 word covers.
#[derive(Clone, Debug, PartialEq)]
pub struct Unit {
    /// The block's box in page pixels (exclusive right and bottom).
    pub area: Area,
    /// Its ink, in pixels.
    pub mass: usize,
}

/// The page's ink, rulings taken out, one bit per pixel, rows from the top.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InkMask {
    width: usize,
    height: usize,
    bits: Vec<u64>,
}

impl InkMask {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            bits: vec![0; (width * height).div_ceil(64)],
        }
    }

    fn set(&mut self, x: usize, y: usize) {
        let i = y * self.width + x;
        self.bits[i / 64] |= 1 << (i % 64);
    }

    /// Whether pixel `(x, y)` is ink (`false` outside the page).
    #[must_use]
    pub fn get(&self, x: usize, y: usize) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let i = y * self.width + x;
        self.bits[i / 64] & (1 << (i % 64)) != 0
    }

    /// The ink pixels of row `y` in columns `[x0, x1)` (0 outside the page).
    #[must_use]
    pub fn row_ink(&self, y: usize, x0: usize, x1: usize) -> usize {
        (x0..x1.min(self.width)).filter(|&x| self.get(x, y)).count()
    }

    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }
}

/// What [`detect`] found on one page.
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    /// The page's line height in pixels (see the module docs).
    pub line_height: f64,
    /// The candidate regions, top to bottom (then left to right).
    pub units: Vec<Unit>,
    /// Regions found before the [`MAX_UNITS`] cap.
    pub found: usize,
    /// The page's ink without the rulings.
    pub ink: InkMask,
    /// The page went past [`MAX_RUNS`], [`MAX_COMPONENTS`] or
    /// [`MAX_GRID_ENTRIES`]: no region was found.
    pub over_budget: bool,
}

/// The page's line height: the median height of the pass-1 word boxes taller
/// than 4 pixels, or `page_height / 110` without such words, clamped to 12 to
/// 120 pixels.
#[must_use]
pub fn line_height(word_boxes: &[Area], page_height: usize) -> f64 {
    let mut heights: Vec<f64> = word_boxes
        .iter()
        .map(Area::height)
        .filter(|&h| h > 4.0)
        .collect();
    heights.sort_by(f64::total_cmp);
    #[allow(clippy::cast_precision_loss)] // a page height is far below 2^52
    let fallback = page_height as f64 / 110.0;
    heights
        .get(heights.len() / 2)
        .copied()
        .unwrap_or(fallback)
        .clamp(12.0, 120.0)
}

/// Find the candidate regions of a page: `pixels` are its grey levels
/// (`width * height`, rows from the top, 255 white), `words` the boxes of the
/// words pass 1 read. See the module docs.
///
/// # Panics
/// If `pixels` does not hold `width * height` bytes.
#[must_use]
pub fn detect(pixels: &[u8], width: usize, height: usize, words: &[Area]) -> Detection {
    detect_capped(pixels, width, height, words, Caps::default())
}

/// The limits of [`detect`] on one page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Caps {
    pub runs: usize,
    pub components: usize,
    pub grid: usize,
}

impl Default for Caps {
    fn default() -> Self {
        Self {
            runs: MAX_RUNS,
            components: MAX_COMPONENTS,
            grid: MAX_GRID_ENTRIES,
        }
    }
}

/// [`detect`] with other limits.
///
/// # Panics
/// If `pixels` does not hold `width * height` bytes.
#[must_use]
pub fn detect_capped(
    pixels: &[u8],
    width: usize,
    height: usize,
    words: &[Area],
    caps: Caps,
) -> Detection {
    assert_eq!(pixels.len(), width * height, "one byte per pixel");
    let h = line_height(words, height);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let radius = ((1.5 * h) as usize).max(10);
    let mut ink = local_ink(pixels, width, height, radius, 16);

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let ruling_length = ((4.0 * h) as usize).max(60);
    let rule = rulings(&ink, width, height, ruling_length);
    let mut mask = InkMask::new(width, height);
    for (i, (is_ink, is_rule)) in ink.iter_mut().zip(&rule).enumerate() {
        *is_ink &= !*is_rule;
        if *is_ink {
            mask.set(i % width, i / width);
        }
    }
    drop(rule);
    cover_words(&mut ink, width, height, words, h);

    let over = |mask| Detection {
        line_height: h,
        units: Vec::new(),
        found: 0,
        ink: mask,
        over_budget: true,
    };
    let Some(components) = components(&ink, width, height, caps.runs) else {
        return over(mask);
    };
    drop(ink);
    let kept = sift(components, width, height, h);
    if kept.len() > caps.components {
        return over(mask);
    }
    let Some(units) = blocks(&kept, h, caps.grid) else {
        return over(mask);
    };
    let found = units.len();
    Detection {
        line_height: h,
        units: cap(units),
        found,
        ink: mask,
        over_budget: false,
    }
}

/// Ink: darker than the mean of the `(2 radius + 1)`-square window around
/// the pixel (clipped at the page's edges) by more than `delta`, and below
/// 225. Running box sums: a column sum per column, slid down the page, and a
/// window sum slid along each row.
#[must_use]
pub fn local_ink(
    pixels: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    delta: i64,
) -> Vec<bool> {
    let mut ink = vec![false; width * height];
    if width == 0 || height == 0 {
        return ink;
    }
    // Column sums over rows [top, bottom) of the current window.
    let mut columns = vec![0_u32; width];
    let (mut top, mut bottom) = (0_usize, 0_usize);
    for y in 0..height {
        let (want_top, want_bottom) = (y.saturating_sub(radius), (y + radius + 1).min(height));
        while bottom < want_bottom {
            for (c, &p) in columns
                .iter_mut()
                .zip(&pixels[bottom * width..(bottom + 1) * width])
            {
                *c += u32::from(p);
            }
            bottom += 1;
        }
        while top < want_top {
            for (c, &p) in columns
                .iter_mut()
                .zip(&pixels[top * width..(top + 1) * width])
            {
                *c -= u32::from(p);
            }
            top += 1;
        }
        let rows = (bottom - top) as u64;
        let row = &pixels[y * width..(y + 1) * width];
        let out = &mut ink[y * width..(y + 1) * width];
        let (mut left, mut right) = (0_usize, 0_usize);
        let mut sum = 0_u64;
        for x in 0..width {
            let (want_left, want_right) = (x.saturating_sub(radius), (x + radius + 1).min(width));
            while right < want_right {
                sum += u64::from(columns[right]);
                right += 1;
            }
            while left < want_left {
                sum -= u64::from(columns[left]);
                left += 1;
            }
            let n = (right - left) as u64 * rows;
            // A mean of grey levels is at most 255.
            let mean = i64::try_from(sum / n).unwrap_or(255);
            let v = i64::from(row[x]);
            out[x] = v < mean - delta && v < 225;
        }
    }
    ink
}

/// Rulings: horizontal and vertical runs of ink at least `length` long,
/// grown by 2 pixels each way.
fn rulings(ink: &[bool], width: usize, height: usize, length: usize) -> Vec<bool> {
    let mut rule = vec![false; width * height];
    let mut mark = |x: usize, y: usize| {
        for yy in y.saturating_sub(2)..(y + 3).min(height) {
            for xx in x.saturating_sub(2)..(x + 3).min(width) {
                rule[yy * width + xx] = true;
            }
        }
    };
    for y in 0..height {
        let row = &ink[y * width..(y + 1) * width];
        let mut x = 0;
        while x < width {
            if !row[x] {
                x += 1;
                continue;
            }
            let start = x;
            while x < width && row[x] {
                x += 1;
            }
            if x - start >= length {
                for xx in start..x {
                    mark(xx, y);
                }
            }
        }
    }
    for x in 0..width {
        let mut y = 0;
        while y < height {
            if !ink[y * width + x] {
                y += 1;
                continue;
            }
            let start = y;
            while y < height && ink[y * width + x] {
                y += 1;
            }
            if y - start >= length {
                for yy in start..y {
                    mark(x, yy);
                }
            }
        }
    }
    rule
}

/// Clear the ink inside every word box grown by 0.3 line heights left and
/// right and 0.25 up and down. A box is clipped to the page before any
/// integer arithmetic; one with an edge that is not finite covers nothing.
pub(super) fn cover_words(ink: &mut [bool], width: usize, height: usize, words: &[Area], h: f64) {
    let (dx, dy) = ((0.3 * h).trunc(), (0.25 * h).trunc());
    for w in words {
        let grown = Area {
            x0: w.x0 - dx,
            y0: w.y0 - dy,
            x1: w.x1 + dx,
            y1: w.y1 + dy,
        };
        let Some(c) = grown.clipped(width, height) else {
            continue;
        };
        // Clipped to the page, so the casts cannot overflow.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (x0, x1, y0, y1) = (
            c.x0.trunc() as usize,
            c.x1.trunc() as usize,
            c.y0.trunc() as usize,
            c.y1.trunc() as usize,
        );
        for y in y0..y1 {
            ink[y * width + x0..y * width + x1.max(x0)].fill(false);
        }
    }
}

/// An 8-connected component: its box (exclusive right and bottom) and pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Component {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
    pub area: usize,
}

fn find(parent: &mut [u32], mut a: u32) -> u32 {
    while parent[a as usize] != a {
        let next = parent[parent[a as usize] as usize];
        parent[a as usize] = next;
        a = next;
    }
    a
}

fn union(parent: &mut [u32], a: u32, b: u32) {
    let (ra, rb) = (find(parent, a), find(parent, b));
    if ra != rb {
        parent[ra.max(rb) as usize] = ra.min(rb);
    }
}

/// The 8-connected components of `mask`, by run-length labelling: each row's
/// runs are joined to the runs of the row above that touch them (a column
/// apart counts, for the diagonals). Sorted by top, then left. `None` past
/// `max_runs` runs ([`MAX_RUNS`] in a run).
pub(super) fn components(
    mask: &[bool],
    width: usize,
    height: usize,
    max_runs: usize,
) -> Option<Vec<Component>> {
    // Runs: (y, x0, x1 exclusive), and the label of each.
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    let mut parent: Vec<u32> = Vec::new();
    let mut previous = 0..0; // the previous row's runs, as indices into `runs`
    for y in 0..height {
        let row = &mask[y * width..(y + 1) * width];
        let first = runs.len();
        let mut x = 0;
        while x < width {
            if !row[x] {
                x += 1;
                continue;
            }
            let start = x;
            while x < width && row[x] {
                x += 1;
            }
            if runs.len() >= max_runs {
                return None;
            }
            let id = u32::try_from(runs.len()).unwrap_or(u32::MAX);
            runs.push((y, start, x));
            parent.push(id);
        }
        // Join with the previous row: both lists are sorted by x.
        let mut j = previous.start;
        for i in first..runs.len() {
            let (_, a0, a1) = runs[i];
            while j < previous.end && runs[j].2 < a0 {
                j += 1; // ends more than a column before this run starts
            }
            let mut k = j;
            while k < previous.end && runs[k].1 <= a1 {
                let (i32_, k32) = (
                    u32::try_from(i).unwrap_or(u32::MAX),
                    u32::try_from(k).unwrap_or(u32::MAX),
                );
                union(&mut parent, i32_, k32);
                k += 1;
            }
        }
        previous = first..runs.len();
    }
    let mut by_root: HashMap<u32, Component> = HashMap::new();
    for (i, &(y, x0, x1)) in runs.iter().enumerate() {
        let root = find(&mut parent, u32::try_from(i).unwrap_or(u32::MAX));
        let c = by_root.entry(root).or_insert(Component {
            x0,
            y0: y,
            x1,
            y1: y + 1,
            area: 0,
        });
        c.x0 = c.x0.min(x0);
        c.y0 = c.y0.min(y);
        c.x1 = c.x1.max(x1);
        c.y1 = c.y1.max(y + 1);
        c.area += x1 - x0;
    }
    let mut out: Vec<Component> = by_root.into_values().collect();
    out.sort_by_key(|c| (c.y0, c.x0, c.x1, c.y1));
    Some(out)
}

/// Drop specks, solid blobs, frames and edge shapes (module docs, step 4).
#[allow(clippy::cast_precision_loss)] // pixel counts far below 2^52
fn sift(components: Vec<Component>, width: usize, height: usize, h: f64) -> Vec<Component> {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let speck = (0.004 * h * h).max(6.0) as usize;
    components
        .into_iter()
        .filter(|c| {
            let (bw, bh) = ((c.x1 - c.x0) as f64, (c.y1 - c.y0) as f64);
            if c.area < speck {
                return false;
            }
            let fill = c.area as f64 / (bw * bh);
            if fill > 0.55 && bw.min(bh) > 2.0 * h {
                return false;
            }
            if (bw > 12.0 * h || bh > 12.0 * h) && fill < 0.3 {
                return false;
            }
            let touches = c.x0 == 0 || c.y0 == 0 || c.x1 == width || c.y1 == height;
            !(touches && (bw > 6.0 * h || bh > 6.0 * h))
        })
        .collect()
}

/// The gaps between two components' boxes, across and down (0 if they meet).
#[allow(clippy::cast_precision_loss)]
fn separation(a: &Component, b: &Component) -> (f64, f64) {
    let gap = |a0: usize, a1: usize, b0: usize, b1: usize| {
        let start = a0.max(b0);
        let end = a1.min(b1);
        if start > end {
            (start - end) as f64
        } else {
            0.0
        }
    };
    (gap(a.x0, a.x1, b.x0, b.x1), gap(a.y0, a.y1, b.y0, b.y1))
}

/// Group components no more than `gx` apart across and `gy` down: the group
/// root of each, by union-find over a grid of cells. `None` past
/// `max_entries` grid entries ([`MAX_GRID_ENTRIES`] in a run).
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn group(components: &[Component], gx: f64, gy: f64, max_entries: usize) -> Option<Vec<u32>> {
    let n = components.len();
    let mut parent: Vec<u32> = (0..n)
        .map(|i| u32::try_from(i).unwrap_or(u32::MAX))
        .collect();
    let cell = (gx.max(gy) * 1.5).max(16.0);
    let index = |v: f64| (v / cell).floor() as i64;
    let mut entries = 0_usize;
    for c in components {
        let across = index(c.x1 as f64) - index(c.x0 as f64) + 1;
        let down = index(c.y1 as f64) - index(c.y0 as f64) + 1;
        let cells = usize::try_from(across.saturating_mul(down)).unwrap_or(usize::MAX);
        entries = entries.saturating_add(cells);
        if entries > max_entries {
            return None;
        }
    }
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, c) in components.iter().enumerate() {
        for cy in index(c.y0 as f64)..=index(c.y1 as f64) {
            for cx in index(c.x0 as f64)..=index(c.x1 as f64) {
                grid.entry((cx, cy)).or_default().push(i);
            }
        }
    }
    for (i, c) in components.iter().enumerate() {
        for cy in index(c.y0 as f64 - gy)..=index(c.y1 as f64 + gy) {
            for cx in index(c.x0 as f64 - gx)..=index(c.x1 as f64 + gx) {
                let Some(near) = grid.get(&(cx, cy)) else {
                    continue;
                };
                for &j in near {
                    if j <= i {
                        continue;
                    }
                    let (dx, dy) = separation(c, &components[j]);
                    if dx <= gx && dy <= gy {
                        union(
                            &mut parent,
                            u32::try_from(i).unwrap_or(u32::MAX),
                            u32::try_from(j).unwrap_or(u32::MAX),
                        );
                    }
                }
            }
        }
    }
    Some(
        (0..n)
            .map(|i| find(&mut parent, u32::try_from(i).unwrap_or(u32::MAX)))
            .collect(),
    )
}

/// The blocks of `components` (module docs, step 5), top to bottom. `None`
/// past the grouping's budget ([`group`]).
#[allow(clippy::cast_precision_loss)]
fn blocks(components: &[Component], h: f64, max_entries: usize) -> Option<Vec<Unit>> {
    let roots = group(components, 1.2 * h, 0.9 * h, max_entries)?;
    let mut by_root: HashMap<u32, Component> = HashMap::new();
    for (c, root) in components.iter().zip(roots) {
        let b = by_root.entry(root).or_insert(Component { area: 0, ..*c });
        b.x0 = b.x0.min(c.x0);
        b.y0 = b.y0.min(c.y0);
        b.x1 = b.x1.max(c.x1);
        b.y1 = b.y1.max(c.y1);
        b.area += c.area;
    }
    let mut blocks: Vec<Component> = by_root.into_values().collect();
    blocks.sort_by_key(|b| (b.y0, b.x0, b.x1, b.y1));
    let units = blocks
        .into_iter()
        .filter(|b| {
            let (bw, bh) = ((b.x1 - b.x0) as f64, (b.y1 - b.y0) as f64);
            b.area as f64 >= 0.06 * h * h && bw >= 0.4 * h && bh >= 0.45 * h
        })
        .map(|b| Unit {
            area: Area {
                x0: b.x0 as f64,
                y0: b.y0 as f64,
                x1: b.x1 as f64,
                y1: b.y1 as f64,
            },
            mass: b.area,
        })
        .collect();
    Some(units)
}

/// At most [`MAX_UNITS`] units: the heaviest, kept in their order.
fn cap(units: Vec<Unit>) -> Vec<Unit> {
    if units.len() <= MAX_UNITS {
        return units;
    }
    let mut order: Vec<usize> = (0..units.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(units[i].mass));
    order.truncate(MAX_UNITS);
    order.sort_unstable();
    let mut keep = vec![false; units.len()];
    for i in order {
        keep[i] = true;
    }
    units
        .into_iter()
        .zip(keep)
        .filter_map(|(u, k)| k.then_some(u))
        .collect()
}
