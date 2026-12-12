//! Plain pixel buffers and the few operations the page layers need: a 1-bit
//! bitmap, luminance, block averages that leave out masked pixels, filling
//! the cells that had nothing to average, and bilinear sampling of a small
//! image over the full page (as a viewer stretches it).

/// A 1-bit image, rows padded to whole bytes, the most significant bit of a
/// byte first. A set bit is ink.
#[derive(Clone, PartialEq, Eq)]
pub struct Bitmap {
    width: u32,
    height: u32,
    stride: usize,
    bits: Vec<u8>,
}

/// The first `n` bits of a byte, most significant first.
const FIRST: [u8; 9] = [0x00, 0x80, 0xC0, 0xE0, 0xF0, 0xF8, 0xFC, 0xFE, 0xFF];

impl std::fmt::Debug for Bitmap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Bitmap({}x{}, {} set)",
            self.width,
            self.height,
            self.count()
        )
    }
}

impl Bitmap {
    /// An empty (all clear) bitmap.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let stride = (width as usize).div_ceil(8);
        Self {
            width,
            height,
            stride,
            bits: vec![0; stride * height as usize],
        }
    }

    /// The bitmap of a byte mask (`width * height` bytes, non-zero is set).
    #[must_use]
    pub fn from_mask(width: u32, height: u32, mask: &[u8]) -> Self {
        let mut bitmap = Self::new(width, height);
        let w = width as usize;
        for (y, row) in mask.chunks_exact(w).enumerate().take(height as usize) {
            let out = &mut bitmap.bits[y * bitmap.stride..(y + 1) * bitmap.stride];
            for (byte, pixels) in out.iter_mut().zip(row.chunks(8)) {
                let mut b = 0_u8;
                for (i, &p) in pixels.iter().enumerate() {
                    if p != 0 {
                        b |= 0x80 >> i;
                    }
                }
                *byte = b;
            }
        }
        bitmap
    }

    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Bytes a row.
    #[must_use]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// All rows, packed.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bits
    }

    /// Row `y`, packed.
    #[must_use]
    pub fn row(&self, y: usize) -> &[u8] {
        &self.bits[y * self.stride..(y + 1) * self.stride]
    }

    /// Row `y`, packed, to change.
    pub fn row_mut(&mut self, y: usize) -> &mut [u8] {
        &mut self.bits[y * self.stride..(y + 1) * self.stride]
    }

    /// Whether pixel `(x, y)` is set.
    #[must_use]
    pub fn get(&self, x: usize, y: usize) -> bool {
        self.bits[y * self.stride + x / 8] & (0x80 >> (x % 8)) != 0
    }

    /// Set the pixels of row `y` from column `from` up to (not including)
    /// `to`.
    pub fn set_run(&mut self, y: usize, from: u32, to: u32) {
        let (from, to) = (from as usize, to as usize);
        if from >= to {
            return;
        }
        let row = self.row_mut(y);
        // The bits of `from..to` that fall in byte `b`.
        let bits = |b: usize| -> u8 {
            let lo = from.max(b * 8) - b * 8;
            let hi = to.min(b * 8 + 8) - b * 8;
            !FIRST[lo] & FIRST[hi]
        };
        let (first, last) = (from / 8, (to - 1) / 8);
        row[first] |= bits(first);
        if last > first {
            row[first + 1..last].fill(0xFF);
            row[last] |= bits(last);
        }
    }

    /// The packed bytes of all rows, to change.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.bits
    }

    /// Set pixel `(x, y)`.
    pub fn set(&mut self, x: usize, y: usize) {
        self.bits[y * self.stride + x / 8] |= 0x80 >> (x % 8);
    }

    /// How many pixels are set.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.bits.iter().map(|b| u64::from(b.count_ones())).sum()
    }
}

/// The luminance of 8-bit colour pixels (four bytes each: red, green, blue,
/// unused), `(299 r + 587 g + 114 b) / 1000`.
#[must_use]
pub fn luminance(rgbx: &[u8]) -> Vec<u8> {
    rgbx.as_chunks::<4>()
        .0
        .iter()
        .map(|p| {
            let sum = u32::from(p[0]) * 299 + u32::from(p[1]) * 587 + u32::from(p[2]) * 114;
            u8::try_from(sum / 1000).unwrap_or(u8::MAX)
        })
        .collect()
}

/// A small colour image: three bytes a pixel (red, green, blue), and how
/// many full-size pixels went into each.
#[derive(Clone, PartialEq, Eq)]
pub struct Small {
    /// Width in cells.
    pub width: usize,
    /// Height in cells.
    pub height: usize,
    /// Three bytes a cell.
    pub rgb: Vec<u8>,
    /// Pixels averaged into each cell; 0 for a cell that was filled from
    /// its neighbours.
    pub weight: Vec<u32>,
}

/// Sizes only: the cells are page content.
impl std::fmt::Debug for Small {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Small({}x{})", self.width, self.height)
    }
}

impl Small {
    /// The colour of cell `(x, y)`.
    #[must_use]
    pub fn at(&self, x: usize, y: usize) -> [u8; 3] {
        let i = 3 * (y * self.width + x);
        [self.rgb[i], self.rgb[i + 1], self.rgb[i + 2]]
    }
}

/// A [`Small`] stretched over `full_w` x `full_h` page pixels, as a viewer
/// stretches an image: each page pixel interpolated bilinearly between the
/// four nearest cell centres. The one stretch of the module: the guard's
/// drawing, the soft masks' background and the filling of empty cells all
/// use it.
pub struct Stretch<'a> {
    small: &'a Small,
    xs: Vec<(usize, usize, f32)>,
    ys: Vec<(usize, usize, f32)>,
}

impl<'a> Stretch<'a> {
    /// `small` stretched over `full_w` x `full_h` page pixels.
    #[must_use]
    pub fn new(small: &'a Small, full_w: usize, full_h: usize) -> Self {
        Self {
            small,
            xs: axis(full_w, small.width),
            ys: axis(full_h, small.height),
        }
    }

    /// The colour of page pixel `(x, y)`.
    #[must_use]
    pub fn at(&self, x: usize, y: usize) -> [u8; 3] {
        let (x0, x1, fx) = self.xs[x];
        let (y0, y1, fy) = self.ys[y];
        let w = self.small.width;
        let rgb = &self.small.rgb;
        let mut out = [0_u8; 3];
        for (c, v) in out.iter_mut().enumerate() {
            let p = |cx: usize, cy: usize| f32::from(rgb[3 * (cy * w + cx) + c]);
            let top = p(x0, y0) + (p(x1, y0) - p(x0, y0)) * fx;
            let bottom = p(x0, y1) + (p(x1, y1) - p(x0, y1)) * fx;
            *v = to_u8(top + (bottom - top) * fy);
        }
        out
    }
}

/// For each of `full` positions on an axis of `cells` cells (a position's
/// centre at `x + 0.5`), the two cells around it and the weight of the
/// second.
fn axis(full: usize, cells: usize) -> Vec<(usize, usize, f32)> {
    (0..full)
        .map(|x| {
            #[allow(clippy::cast_precision_loss)]
            let u = ((x as f32 + 0.5) * cells as f32 / full as f32 - 0.5).max(0.0);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let i = (u.floor() as usize).min(cells - 1);
            #[allow(clippy::cast_precision_loss)]
            let f = (u - i as f32).clamp(0.0, 1.0);
            (i, (i + 1).min(cells - 1), f)
        })
        .collect()
}

/// A float rounded and clamped to a byte.
#[must_use]
pub fn to_u8(v: f32) -> u8 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let b = v.round().clamp(0.0, 255.0) as u8;
    b
}

/// The average colour of each `factor` x `factor` block of `rgbx` (a
/// `width` x `height` page, four bytes a pixel), counting only the pixels
/// whose byte in `keep` is non-zero (every pixel without `keep`). A block
/// with none has weight 0 and colour 0; see [`fill_holes`].
#[must_use]
pub fn block_average(
    rgbx: &[u8],
    width: usize,
    height: usize,
    factor: usize,
    keep: Option<&[u8]>,
) -> Small {
    let sw = width.div_ceil(factor);
    let sh = height.div_ceil(factor);
    let mut sums = vec![0_u32; sw * sh * 3];
    let mut weight = vec![0_u32; sw * sh];
    for y in 0..height {
        let cy = y / factor;
        let row = &rgbx[y * width * 4..(y + 1) * width * 4];
        let keep_row = keep.map(|k| &k[y * width..(y + 1) * width]);
        for (x, p) in row.as_chunks::<4>().0.iter().enumerate() {
            if keep_row.is_some_and(|k| k[x] == 0) {
                continue;
            }
            let cell = cy * sw + x / factor;
            sums[3 * cell] += u32::from(p[0]);
            sums[3 * cell + 1] += u32::from(p[1]);
            sums[3 * cell + 2] += u32::from(p[2]);
            weight[cell] += 1;
        }
    }
    let rgb = sums
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let w = weight[i / 3];
            (s + w / 2)
                .checked_div(w)
                .map_or(0, |v| u8::try_from(v).unwrap_or(u8::MAX))
        })
        .collect();
    Small {
        width: sw,
        height: sh,
        rgb,
        weight,
    }
}

/// The weighted average colour of each `factor` x `factor` block of `rgbx`
/// (a `width` x `height` page, four bytes a pixel), each pixel weighing
/// `weight` of it (0 leaves it out). A block whose pixels all weigh 0 has
/// weight 0; see [`fill_holes`].
#[must_use]
pub fn block_average_weighted(
    rgbx: &[u8],
    width: usize,
    height: usize,
    factor: usize,
    weight: impl Fn(usize, &[u8; 4]) -> u32,
) -> Small {
    let sw = width.div_ceil(factor);
    let sh = height.div_ceil(factor);
    let mut sums = vec![0_u64; sw * sh * 3];
    let mut total = vec![0_u64; sw * sh];
    let mut count = vec![0_u32; sw * sh];
    for y in 0..height {
        let cy = y / factor;
        let row = &rgbx[y * width * 4..(y + 1) * width * 4];
        for (x, p) in row.as_chunks::<4>().0.iter().enumerate() {
            let w = weight(y * width + x, p);
            if w == 0 {
                continue;
            }
            let cell = cy * sw + x / factor;
            for c in 0..3 {
                sums[3 * cell + c] += u64::from(p[c]) * u64::from(w);
            }
            total[cell] += u64::from(w);
            count[cell] += 1;
        }
    }
    let rgb = sums
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let t = total[i / 3];
            (s + t / 2)
                .checked_div(t)
                .map_or(0, |v| u8::try_from(v).unwrap_or(u8::MAX))
        })
        .collect();
    Small {
        width: sw,
        height: sh,
        rgb,
        weight: count,
    }
}

/// A few colours that stand for the colours of the solid cells of `small`
/// (weight at least `solid`): a cell's colour joins the nearest colour
/// found so far when it is within `merge` (see [`distance`]), else starts a
/// new one while there are fewer than `max` (heaviest cells first), and the
/// colours are then the means of the cells nearest to them, each weighing
/// its weight times the square of its darkness (two rounds).
#[must_use]
pub fn palette(small: &Small, max: usize, merge: f32, solid: u32) -> Vec<[f32; 3]> {
    let colour = |i: usize| {
        [
            f32::from(small.rgb[3 * i]),
            f32::from(small.rgb[3 * i + 1]),
            f32::from(small.rgb[3 * i + 2]),
        ]
    };
    let mut cells: Vec<usize> = (0..small.weight.len())
        .filter(|&i| small.weight[i] >= solid)
        .collect();
    cells.sort_by_key(|&i| std::cmp::Reverse(small.weight[i]));
    let mut centres: Vec<[f32; 3]> = Vec::new();
    for &i in &cells {
        let c = colour(i);
        let near = centres
            .iter()
            .map(|p| distance(p, &c))
            .fold(f32::INFINITY, f32::min);
        if near > merge && centres.len() < max {
            centres.push(c);
        }
    }
    for _ in 0..2 {
        let mut sums = vec![[0.0_f64; 4]; centres.len()];
        for &i in &cells {
            let c = colour(i);
            let k = nearest(&centres, &c);
            // Darker cells weigh more: a colour is its strokes' cores'.
            let lum = f64::from(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]);
            let w = f64::from(small.weight[i]) * (256.0 - lum).powi(2);
            for (s, v) in sums[k].iter_mut().zip(c) {
                *s += f64::from(v) * w;
            }
            sums[k][3] += w;
        }
        for (centre, s) in centres.iter_mut().zip(&sums) {
            if s[3] > 0.0 {
                #[allow(clippy::cast_possible_truncation)]
                let mean = |v: f64| (v / s[3]) as f32;
                *centre = [mean(s[0]), mean(s[1]), mean(s[2])];
            }
        }
    }
    centres
}

/// The colour of `palette` each weighted cell of `small` takes, as an index
/// ([`NO_LABEL`] for a cell of weight 0): a solid cell (weight at least
/// `solid`) the one nearest to its own colour, a cell with less ink (the
/// pale rim of a stroke, a thin hairline) the colour its most heavily
/// weighted solid neighbour gets (itself and its eight neighbours), or its
/// own nearest when it has no solid neighbour; then a cell whose colour is
/// outvoted more than two to one in the 5 x 5 cells around it (votes
/// weighted by ink) by a colour of the same hue ([`same_hue`]: a lighter or
/// darker grey, never red over black) takes the winner's. `palette` has at
/// most 255 colours.
#[must_use]
pub fn label_cells(small: &Small, palette: &[[f32; 3]], solid: u32) -> Vec<u8> {
    let (w, h) = (small.width, small.height);
    if palette.is_empty() {
        return vec![NO_LABEL; w * h];
    }
    let before = &small.rgb;
    let mut labels = vec![0_usize; w * h];
    let own = |i: usize| {
        let c = [
            f32::from(before[3 * i]),
            f32::from(before[3 * i + 1]),
            f32::from(before[3 * i + 2]),
        ];
        nearest(palette, &c)
    };
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if small.weight[i] == 0 {
                continue;
            }
            let mut pick = i;
            if small.weight[i] < solid {
                for ny in y.saturating_sub(1)..(y + 2).min(h) {
                    for nx in x.saturating_sub(1)..(x + 2).min(w) {
                        let j = ny * w + nx;
                        let better = small.weight[j] >= solid
                            && (small.weight[pick] < solid || small.weight[j] > small.weight[pick]);
                        if better {
                            pick = j;
                        }
                    }
                }
            }
            labels[i] = own(pick);
        }
    }
    // The most common colour around each cell (itself and its weighted
    // neighbours, 5 x 5) wins over a lone different one: ink colours come
    // in areas (a word, a stamp), and a scattered cell of another colour
    // is a stroke's rim, not another ink.
    let first = labels.clone();
    let mut votes = vec![0_u32; palette.len()];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if small.weight[i] == 0 {
                continue;
            }
            votes.fill(0);
            for ny in y.saturating_sub(2)..(y + 3).min(h) {
                for nx in x.saturating_sub(2)..(x + 3).min(w) {
                    let j = ny * w + nx;
                    if small.weight[j] > 0 {
                        votes[first[j]] += small.weight[j];
                    }
                }
            }
            let best = (0..palette.len())
                .max_by_key(|&k| votes[k])
                .unwrap_or(first[i]);
            if votes[best] > 2 * votes[first[i]] && same_hue(&palette[best], &palette[first[i]]) {
                labels[i] = best;
            }
        }
    }
    labels
        .iter()
        .zip(&small.weight)
        .map(|(&k, &weight)| {
            if weight == 0 {
                NO_LABEL
            } else {
                u8::try_from(k).unwrap_or(NO_LABEL)
            }
        })
        .collect()
}

/// A cell or pixel with no colour of the palette ([`label_cells`]).
pub const NO_LABEL: u8 = u8::MAX;

/// Whether two ink colours differ only in lightness: their colour
/// differences (blue and red less luminance) are within [`SAME_HUE`]. A
/// grey and a black are one hue; black and red, or black and blue, are not.
#[must_use]
pub fn same_hue(a: &[f32; 3], b: &[f32; 3]) -> bool {
    let split = |c: &[f32; 3]| {
        let l = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
        (c[2] - l, c[0] - l)
    };
    let ((ab, ar), (bb, br)) = (split(a), split(b));
    (ab - bb).hypot(ar - br) <= SAME_HUE
}

/// See [`same_hue`].
pub const SAME_HUE: f32 = 20.0;

/// How far apart two ink colours are: their colour differences (blue and
/// red less luminance) in full, their luminance difference at a third, so
/// that the dark core and the paler parts of black print are one ink while
/// black and blue, or black and red, are not.
#[must_use]
pub fn distance(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    let split = |c: &[f32; 3]| {
        let l = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
        (l, c[2] - l, c[0] - l)
    };
    let (la, ba, ra) = split(a);
    let (lb, bb, rb) = split(b);
    (((la - lb) / 3.0).powi(2) + (ba - bb).powi(2) + (ra - rb).powi(2)).sqrt()
}

/// The index of the colour of `palette` nearest to `c` ([`distance`]); 0
/// for an empty palette.
#[must_use]
pub fn nearest(palette: &[[f32; 3]], c: &[f32; 3]) -> usize {
    let mut best = 0;
    for (k, p) in palette.iter().enumerate() {
        if distance(p, c) < distance(&palette[best], c) {
            best = k;
        }
    }
    best
}

/// Give every cell of weight 0 a colour from the cells around it: the image
/// is halved (weighted) until every cell of the coarsest level has a
/// colour, and each empty cell takes the colour of its cell one level up,
/// level by level back down ("push-pull"). Cells with weight keep their
/// colour. An image with no weighted cell at all becomes `fallback`.
pub fn fill_holes(small: &mut Small, fallback: [u8; 3]) {
    if small.weight.iter().all(|&w| w == 0) {
        for cell in small.rgb.as_chunks_mut::<3>().0 {
            *cell = fallback;
        }
        return;
    }
    if small.weight.iter().all(|&w| w > 0) {
        return;
    }
    // Weighted sums at the next level up.
    let (w, h) = (small.width, small.height);
    let (pw, ph) = (w.div_ceil(2), h.div_ceil(2));
    let mut sums = vec![0_u64; pw * ph * 3];
    let mut weight = vec![0_u32; pw * ph];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let wt = small.weight[i];
            if wt == 0 {
                continue;
            }
            let p = (y / 2) * pw + x / 2;
            for c in 0..3 {
                sums[3 * p + c] += u64::from(small.rgb[3 * i + c]) * u64::from(wt);
            }
            weight[p] = weight[p].saturating_add(wt);
        }
    }
    let rgb = sums
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let wt = u64::from(weight[i / 3]);
            (s + wt / 2)
                .checked_div(wt)
                .map_or(0, |v| u8::try_from(v).unwrap_or(u8::MAX))
        })
        .collect();
    let mut parent = Small {
        width: pw,
        height: ph,
        rgb,
        weight,
    };
    fill_holes(&mut parent, fallback);
    let stretched = Stretch::new(&parent, w, h);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if small.weight[i] > 0 {
                continue;
            }
            let colour = stretched.at(x, y);
            small.rgb[3 * i..3 * i + 3].copy_from_slice(&colour);
        }
    }
}

/// `mask` (one byte a pixel, non-zero set) grown by `radius` pixels in
/// every direction (a square neighbourhood).
#[must_use]
pub fn dilate(mask: &[u8], width: usize, height: usize, radius: usize) -> Vec<u8> {
    if radius == 0 {
        return mask.to_vec();
    }
    // Rows first, then columns (a square is separable), each with a running
    // count of the set pixels in the window, row by row.
    let set = |v: u8| usize::from(v != 0);
    let mut rows = vec![0_u8; mask.len()];
    for (src, dst) in mask
        .chunks_exact(width)
        .zip(rows.chunks_exact_mut(width))
        .take(height)
    {
        let mut count: usize = src[..radius.min(width)].iter().map(|&v| set(v)).sum();
        for x in 0..width {
            if x + radius < width {
                count += set(src[x + radius]);
            }
            dst[x] = u8::from(count > 0);
            if x >= radius {
                count -= set(src[x - radius]);
            }
        }
    }
    let mut counts = vec![0_u32; width];
    let add = |counts: &mut [u32], row: &[u8]| {
        for (c, &v) in counts.iter_mut().zip(row) {
            *c += u32::from(v);
        }
    };
    let sub = |counts: &mut [u32], row: &[u8]| {
        for (c, &v) in counts.iter_mut().zip(row) {
            *c -= u32::from(v);
        }
    };
    let row = |y: usize| &rows[y * width..(y + 1) * width];
    for y in 0..radius.min(height) {
        add(&mut counts, row(y));
    }
    let mut out = vec![0_u8; mask.len()];
    for (y, dst) in out.chunks_exact_mut(width).enumerate().take(height) {
        if y + radius < height {
            add(&mut counts, row(y + radius));
        }
        for (d, &c) in dst.iter_mut().zip(&counts) {
            *d = u8::from(c > 0);
        }
        if y >= radius {
            sub(&mut counts, row(y - radius));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bitmap_packs_a_mask_most_significant_bit_first() {
        let mask = [1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        let b = Bitmap::from_mask(10, 2, &mask);
        assert_eq!(b.stride(), 2);
        assert_eq!(b.bytes(), &[0x81, 0x80, 0x80, 0x40]);
        assert!(b.get(0, 0) && b.get(8, 0) && b.get(0, 1) && b.get(9, 1) && !b.get(1, 0));
        assert_eq!(b.count(), 5);
    }

    #[test]
    fn a_run_sets_the_bits_one_by_one_would() {
        for width in [1_u32, 7, 8, 9, 16, 23, 40] {
            for from in 0..=width {
                for to in from..=width {
                    let mut run = Bitmap::new(width, 1);
                    run.set_run(0, from, to);
                    let mut one = Bitmap::new(width, 1);
                    for x in from..to {
                        one.set(x as usize, 0);
                    }
                    assert_eq!(run, one, "{width} {from}..{to}");
                }
            }
        }
        // Over bits already set, and nothing for an empty run.
        let mut b = Bitmap::new(20, 1);
        b.set(2, 0);
        b.set_run(0, 5, 5);
        b.set_run(0, 1, 3);
        assert_eq!(b.bytes(), &[0x60, 0, 0]);
    }

    #[test]
    fn block_average_leaves_out_masked_pixels_and_fill_takes_neighbours() {
        // 4 x 2 page, two 2 x 2 blocks: the left block is all kept grey 100,
        // the right block has every pixel masked.
        let mut rgbx = Vec::new();
        for _ in 0..2 {
            for v in [100, 100, 0, 0] {
                rgbx.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let keep = [1, 1, 0, 0, 1, 1, 0, 0];
        let mut small = block_average(&rgbx, 4, 2, 2, Some(&keep));
        assert_eq!((small.width, small.height), (2, 1));
        assert_eq!(small.weight, [4, 0]);
        assert_eq!(small.at(0, 0), [100, 100, 100]);
        fill_holes(&mut small, [255; 3]);
        assert_eq!(small.at(1, 0), [100, 100, 100]);
        let mut empty = block_average(&rgbx, 4, 2, 2, Some(&[0; 8]));
        fill_holes(&mut empty, [7, 8, 9]);
        assert_eq!(empty.at(1, 0), [7, 8, 9]);
        // Without a mask, every pixel.
        let all = block_average(&rgbx, 4, 2, 2, None);
        assert_eq!(all.weight, [4, 4]);
        assert_eq!(all.at(1, 0), [0, 0, 0]);
    }

    #[test]
    fn sampling_a_stretched_image_interpolates_between_cell_centres() {
        let small = Small {
            width: 2,
            height: 1,
            rgb: vec![0, 0, 0, 200, 200, 200],
            weight: vec![1, 1],
        };
        // Stretched over 4 pixels: centres of the cells fall at x = 0.5 and
        // 2.5 (pixel centres 1 and 3 sit 0.25 and 0.75 between them).
        let s = Stretch::new(&small, 4, 1);
        assert_eq!(s.at(0, 0), [0; 3]);
        assert_eq!(s.at(1, 0), [50; 3]);
        assert_eq!(s.at(2, 0), [150; 3]);
        assert_eq!(s.at(3, 0), [200; 3]);
    }

    #[test]
    fn dilation_grows_a_point_into_a_square() {
        let mut mask = vec![0_u8; 49];
        mask[3 * 7 + 3] = 1;
        let grown = dilate(&mask, 7, 7, 1);
        let set: Vec<usize> = (0..49).filter(|&i| grown[i] != 0).collect();
        assert_eq!(set, [16, 17, 18, 23, 24, 25, 30, 31, 32]);
        assert_eq!(dilate(&mask, 7, 7, 0), mask);
    }
}
