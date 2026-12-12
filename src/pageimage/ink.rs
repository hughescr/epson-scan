//! Which pixels are ink: Sauvola's adaptive threshold, the places it is
//! applied (the text boxes, and optionally strong strokes elsewhere), and
//! connected groups of set pixels.
//!
//! Sauvola's threshold for a pixel is `m (1 + k (s / 128 - 1))`, where `m`
//! and `s` are the mean and standard deviation of the luminance in a square
//! window around it: on bare paper `s` is small and the threshold sits well
//! below the paper, so paper grain is never ink; next to a stroke `s` is
//! large and the threshold rises towards the local mean. The window sums are
//! kept per column over the window's rows and slid down the page, so memory
//! is a few rows and the time is linear in the pixels.

/// How [`find`] decides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Threshold {
    /// Half the window side, in pixels (the window is `2 r + 1` square).
    pub radius: usize,
    /// Sauvola's `k`.
    pub k: f32,
    /// Inside a text box, a pixel must also be this much darker than its
    /// window's mean.
    pub min_contrast: f32,
    /// Inside a text box, a pixel darker than this fraction of the paper's
    /// luminance is ink whatever its window (the inside of large letters,
    /// whose window lies wholly in the stroke).
    pub dark_fraction: f32,
    /// Outside the text boxes: `None` leaves everything to the background;
    /// `Some(c)` makes a pixel ink when Sauvola says so and it is at least
    /// `c` darker than its window's mean (pen strokes, ruled lines;
    /// pencil-faint marks stay in the background).
    pub outside_contrast: Option<f32>,
    /// Outside the text boxes, with `outside_contrast`: a straight run
    /// across or down the page of at least this many pixels that pass the
    /// test inside the boxes (Sauvola's and `min_contrast`) is ink too (a
    /// thin ruled line next to a table's bold header, whose window is
    /// darkened by the letters, is ink all along, not in pieces).
    pub line_run: Option<usize>,
}

/// Mark the ink pixels of a `width` x `height` luminance image `lum`:
/// `zone` (one byte a pixel) is non-zero inside the text boxes, `blocked`
/// non-zero where nothing may be ink (image regions), `paper` the page's
/// paper luminance. Returns one byte a pixel, 1 for ink.
#[must_use]
pub fn find(
    lum: &[u8],
    width: usize,
    height: usize,
    zone: &[u8],
    blocked: &[u8],
    paper: u8,
    t: &Threshold,
) -> Vec<u8> {
    let r = t.radius;
    let mut out = vec![0_u8; lum.len()];
    // Outside the boxes, the pixels that pass the boxes' test (for
    // `line_run`): 1, or 0.
    let lines = t.outside_contrast.is_some() && t.line_run.is_some();
    let mut lenient = if lines {
        vec![0_u8; lum.len()]
    } else {
        Vec::new()
    };
    let mut col_sum = vec![0_u32; width];
    let mut col_sq = vec![0_u32; width];
    let add = |sum: &mut [u32], sq: &mut [u32], row: &[u8]| {
        for ((s, q), &v) in sum.iter_mut().zip(sq.iter_mut()).zip(row) {
            *s += u32::from(v);
            *q += u32::from(v) * u32::from(v);
        }
    };
    let sub = |sum: &mut [u32], sq: &mut [u32], row: &[u8]| {
        for ((s, q), &v) in sum.iter_mut().zip(sq.iter_mut()).zip(row) {
            *s -= u32::from(v);
            *q -= u32::from(v) * u32::from(v);
        }
    };
    let row = |y: usize| &lum[y * width..(y + 1) * width];
    for y in 0..r.min(height) {
        add(&mut col_sum, &mut col_sq, row(y));
    }
    let dark = f32::from(paper) * t.dark_fraction;
    for y in 0..height {
        if y + r < height {
            add(&mut col_sum, &mut col_sq, row(y + r));
        }
        let rows_in = (y + r).min(height - 1) + 1 - y.saturating_sub(r);
        let zone_row = &zone[y * width..(y + 1) * width];
        let blocked_row = &blocked[y * width..(y + 1) * width];
        let any_zone = zone_row.iter().any(|&z| z != 0);
        if any_zone || t.outside_contrast.is_some() {
            let out_row = &mut out[y * width..(y + 1) * width];
            let lum_row = row(y);
            // Horizontal running sums of the column sums.
            let mut sum: u64 = col_sum[..r.min(width)].iter().map(|&v| u64::from(v)).sum();
            let mut sq: u64 = col_sq[..r.min(width)].iter().map(|&v| u64::from(v)).sum();
            for x in 0..width {
                if x + r < width {
                    sum += u64::from(col_sum[x + r]);
                    sq += u64::from(col_sq[x + r]);
                }
                let cols_in = (x + r).min(width - 1) + 1 - x.saturating_sub(r);
                if blocked_row[x] == 0 {
                    #[allow(clippy::cast_precision_loss)]
                    let n = (rows_in * cols_in) as f32;
                    #[allow(clippy::cast_precision_loss)]
                    let mean = sum as f32 / n;
                    #[allow(clippy::cast_precision_loss)]
                    let var = (sq as f32 / n - mean * mean).max(0.0);
                    let threshold = mean * (1.0 + t.k * (var.sqrt() / 128.0 - 1.0));
                    let v = f32::from(lum_row[x]);
                    let sauvola = v <= threshold;
                    let ink = if zone_row[x] != 0 {
                        (sauvola && mean - v >= t.min_contrast) || v < dark
                    } else {
                        if lines {
                            lenient[y * width + x] =
                                u8::from(sauvola && mean - v >= t.min_contrast);
                        }
                        t.outside_contrast.is_some_and(|c| sauvola && mean - v >= c)
                    };
                    out_row[x] = u8::from(ink);
                }
                if x >= r {
                    sum -= u64::from(col_sum[x - r]);
                    sq -= u64::from(col_sq[x - r]);
                }
            }
        }
        if y >= r {
            sub(&mut col_sum, &mut col_sq, row(y - r));
        }
    }
    if let (true, Some(run)) = (lines, t.line_run) {
        line_runs(&mut out, &lenient, width, height, run);
    }
    out
}

/// Make ink of every run across or down of at least `run` pixels that are
/// ink in `out` or pass in `lenient` (the stretches of a ruled line next to
/// letters pass the boxes' test only).
fn line_runs(out: &mut [u8], lenient: &[u8], width: usize, height: usize, run: usize) {
    // Across.
    for y in 0..height {
        let mut x = 0;
        while x < width {
            let i = y * width + x;
            if lenient[i] == 0 && out[i] == 0 {
                x += 1;
                continue;
            }
            let start = x;
            while x < width && (lenient[y * width + x] != 0 || out[y * width + x] != 0) {
                x += 1;
            }
            if x - start >= run {
                out[y * width + start..y * width + x].fill(1);
            }
        }
    }
    // And down.
    let mut length = vec![0_usize; width];
    for y in 0..=height {
        for x in 0..width {
            if y < height && (lenient[y * width + x] != 0 || out[y * width + x] != 0) {
                length[x] += 1;
                continue;
            }
            if length[x] >= run {
                for yy in y - length[x]..y {
                    out[yy * width + x] = 1;
                }
            }
            length[x] = 0;
        }
    }
}

/// A run of set pixels in one row: `y`, columns `x0..x1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Run {
    /// The row.
    pub y: u32,
    /// First column.
    pub x0: u32,
    /// One past the last column.
    pub x1: u32,
}

/// The 8-connected groups of set pixels of `mask` (`width` x `height`, one
/// byte a pixel): every run of set pixels, and for each run the number of
/// its group (groups numbered from 0, in order of their first run).
#[must_use]
pub fn groups(mask: &[u8], width: usize, height: usize) -> (Vec<Run>, Vec<u32>, usize) {
    let mut runs: Vec<Run> = Vec::new();
    let mut row_start: Vec<usize> = Vec::with_capacity(height + 1);
    for y in 0..height {
        row_start.push(runs.len());
        let row = &mask[y * width..(y + 1) * width];
        let mut x = 0;
        while x < width {
            if row[x] == 0 {
                x += 1;
                continue;
            }
            let x0 = x;
            while x < width && row[x] != 0 {
                x += 1;
            }
            runs.push(Run {
                y: u32::try_from(y).unwrap_or(u32::MAX),
                x0: u32::try_from(x0).unwrap_or(u32::MAX),
                x1: u32::try_from(x).unwrap_or(u32::MAX),
            });
        }
    }
    row_start.push(runs.len());
    // Union-find over runs; a run joins every run of the row above that
    // touches it, diagonals included.
    let mut parent: Vec<u32> = (0..u32::try_from(runs.len()).unwrap_or(u32::MAX)).collect();
    for y in 1..height {
        let (above, here) = (
            row_start[y - 1]..row_start[y],
            row_start[y]..row_start[y + 1],
        );
        let mut j = above.start;
        for i in here {
            let run = runs[i];
            while j < above.end && runs[j].x1 < run.x0 {
                j += 1;
            }
            let mut k = j;
            while k < above.end && runs[k].x0 <= run.x1 {
                let (a, b) = (
                    root(&mut parent, u32::try_from(i).unwrap_or(0)),
                    root(&mut parent, u32::try_from(k).unwrap_or(0)),
                );
                if a != b {
                    parent[a.max(b) as usize] = a.min(b);
                }
                k += 1;
            }
        }
    }
    let mut number = vec![u32::MAX; runs.len()];
    let mut labels = Vec::with_capacity(runs.len());
    let mut count = 0_u32;
    for i in 0..runs.len() {
        let r = root(&mut parent, u32::try_from(i).unwrap_or(0)) as usize;
        if number[r] == u32::MAX {
            number[r] = count;
            count += 1;
        }
        labels.push(number[r]);
    }
    (runs, labels, count as usize)
}

/// The root of `i` in the union-find forest `parent`, halving the path.
fn root(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        let up = parent[parent[i as usize] as usize];
        parent[i as usize] = up;
        i = up;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: Threshold = Threshold {
        radius: 7,
        k: 0.2,
        min_contrast: 16.0,
        dark_fraction: 0.5,
        outside_contrast: None,
        line_run: None,
    };

    /// A 40 x 20 page of paper `paper` with a dark bar `ink` at columns
    /// 10..14 and a faint bar `faint` at columns 25..28, rows 5..15.
    fn page(paper: u8, ink: u8, faint: u8) -> Vec<u8> {
        let mut lum = vec![paper; 40 * 20];
        for y in 5..15 {
            for x in 10..14 {
                lum[y * 40 + x] = ink;
            }
            for x in 25..28 {
                lum[y * 40 + x] = faint;
            }
        }
        lum
    }

    #[test]
    fn strokes_inside_a_text_box_are_ink_and_paper_and_faint_marks_are_not() {
        // The faint bar, 30 levels under the paper, stays in the background
        // (Sauvola's threshold sits below it where the window varies
        // little); a grey bar 100 levels under is ink.
        let lum = page(230, 30, 200);
        let zone = vec![1_u8; lum.len()];
        let ink = find(&lum, 40, 20, &zone, &vec![0; lum.len()], 230, &T);
        for y in 5..15 {
            assert!((10..14).all(|x| ink[y * 40 + x] == 1), "row {y}");
            assert!((25..28).all(|x| ink[y * 40 + x] == 0), "faint row {y}");
        }
        let grey = page(230, 30, 130);
        let ink = find(&grey, 40, 20, &zone, &vec![0; lum.len()], 230, &T);
        assert!((25..28).all(|x| ink[10 * 40 + x] == 1));
        let paper: usize = (0..lum.len())
            .filter(|&i| ink[i] == 1 && lum[i] == 230)
            .count();
        assert_eq!(paper, 0);
    }

    #[test]
    fn nothing_is_ink_outside_the_text_boxes_unless_asked_and_blocked_never() {
        let lum = page(230, 30, 200);
        let none = vec![0_u8; lum.len()];
        assert!(
            find(&lum, 40, 20, &none, &none, 230, &T)
                .iter()
                .all(|&v| v == 0)
        );
        let strong = Threshold {
            outside_contrast: Some(48.0),
            ..T
        };
        let ink = find(&lum, 40, 20, &none, &none, 230, &strong);
        assert_eq!(ink[10 * 40 + 11], 1, "the dark bar is ink");
        assert!(
            (25..28).all(|x| ink[10 * 40 + x] == 0),
            "the faint bar is not"
        );
        let all = vec![1_u8; lum.len()];
        assert!(
            find(&lum, 40, 20, &all, &all, 230, &T)
                .iter()
                .all(|&v| v == 0)
        );
    }

    #[test]
    fn a_thin_rule_next_to_dark_letters_is_ink_all_along() {
        // Paper 230, a 3-pixel grey rule of 150 across the page at rows
        // 30..33, and dark letter-like strokes (40) just above its middle
        // third: the rule's window there is darkened by the letters, so the
        // rule is not 48 levels under it.
        let (w, h) = (300, 60);
        let mut lum = vec![230_u8; w * h];
        for y in 30..33 {
            lum[y * w..(y + 1) * w].fill(150);
        }
        for y in 18..28 {
            for x in (100..200).filter(|x| x % 10 < 5) {
                lum[y * w + x] = 40;
            }
        }
        let none = vec![0_u8; w * h];
        let outside = Threshold {
            outside_contrast: Some(48.0),
            ..T
        };
        let broken = find(&lum, w, h, &none, &none, 230, &outside);
        let missing = (0..w).filter(|&x| broken[31 * w + x] == 0).count();
        assert!(missing > 20, "the strict test alone breaks it: {missing}");
        let lines = Threshold {
            line_run: Some(60),
            ..outside
        };
        let whole = find(&lum, w, h, &none, &none, 230, &lines);
        assert!((0..w).all(|x| whole[31 * w + x] == 1), "the rule is whole");
        // Paper and the gaps between the letters stay paper; a short faint
        // dash is no line.
        assert!((0..w).all(|x| whole[5 * w + x] == 0 && whole[45 * w + x] == 0));
        let mut dash = vec![230_u8; w * h];
        dash[31 * w + 10..31 * w + 40].fill(200);
        let found = find(&dash, w, h, &none, &none, 230, &lines);
        assert!(found.iter().all(|&v| v == 0));
    }

    #[test]
    fn paper_grain_is_never_ink() {
        // Paper 230 with a +-8 checker of grain, no strokes.
        let lum: Vec<u8> = (0..40 * 40)
            .map(|i| if (i / 40 + i % 40) % 2 == 0 { 238 } else { 222 })
            .collect();
        let zone = vec![1_u8; lum.len()];
        let ink = find(&lum, 40, 40, &zone, &vec![0; lum.len()], 230, &T);
        assert!(ink.iter().all(|&v| v == 0));
    }

    #[test]
    fn the_inside_of_a_large_dark_letter_is_ink() {
        // A 30 x 30 dark square: the window at its centre lies wholly in
        // the stroke, so only the dark rule makes the centre ink.
        let mut lum = vec![230_u8; 60 * 60];
        for y in 15..45 {
            for x in 15..45 {
                lum[y * 60 + x] = 40;
            }
        }
        let zone = vec![1_u8; lum.len()];
        let ink = find(&lum, 60, 60, &zone, &vec![0; lum.len()], 230, &T);
        assert_eq!(ink[30 * 60 + 30], 1);
    }

    #[test]
    fn groups_join_diagonal_neighbours() {
        #[rustfmt::skip]
        let mask = vec![
            1, 0, 0, 0, 0, 1,
            0, 1, 0, 0, 0, 0,
            0, 0, 1, 1, 0, 0,
            0, 0, 0, 0, 0, 1,
        ];
        let (runs, labels, count) = groups(&mask, 6, 4);
        assert_eq!(count, 3);
        assert_eq!(runs.len(), 5);
        assert_eq!(labels, [0, 1, 0, 0, 2]);
    }
}
