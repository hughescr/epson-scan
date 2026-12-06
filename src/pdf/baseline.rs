//! Fitting a line's baseline and text height from its words' boxes.
//!
//! OCR word boxes hug the ink, so on one printed line the box bottoms differ: a
//! word with a descender (`p`, `y`) or a comma reaches below the baseline and
//! its box bottom hangs lower, and the whole line may be a little skewed. The
//! line's baseline is the line the *other* bottoms rest on. The fit is a
//! deterministic consensus fit (RANSAC without the randomness), because a
//! line has few words and, in running text, a large share of them can have
//! descenders, which defeats median-based estimators:
//!
//! 1. Take each word's bottom edge at the horizontal centre of its box.
//! 2. Candidate baselines: a level line through each word's bottom, and (for
//!    lines of three to [`PAIR_LIMIT`] words) the line through each pair of
//!    words whose centres are at least two text heights apart and whose slope
//!    is at most [`MAX_SLOPE`] (about 11 degrees).
//! 3. A word rests on a candidate when its bottom is within [`TOLERANCE_EM`]
//!    of the median box height (at least [`MIN_TOLERANCE_PX`]) of it. The best level
//!    candidate and the best sloped candidate each have the most words
//!    resting on them; ties go to the candidate with the fewest words *above*
//!    it (descenders only ever hang lower, so a baseline with words above it
//!    is probably through a descender), then to the flatter one, then to the
//!    higher one. The sloped one wins only if [`SLOPE_MARGIN`] more words rest
//!    on it, because within the tolerance a tilted line can always pick up a
//!    word or two by passing through a descender.
//! 4. The winner is refined by a least-squares fit through the words resting
//!    on it (when there are at least three and they span at least two text
//!    heights; otherwise the level line through their mean).
//!
//! The text height is the median height of the words resting on the baseline,
//! so a word with a descender does not make the line taller. The baseline runs
//! from the left edge of the leftmost box to the right edge of the rightmost.
//!
//! Lines of one or two words cannot tell skew from a descender and are fitted
//! level: one word rests on its own bottom, two on the higher bottom (or on
//! their mean when they differ by no more than the tolerance).

use super::{Baseline, Word};

/// The steepest slope (pixels of y per pixel of x) a fitted baseline may have,
/// about 11 degrees. Rotated text beyond this needs the OCR engine's own
/// corners ([`Line::new`](super::Line::new)).
pub const MAX_SLOPE: f64 = 0.2;

/// A word rests on a baseline when its bottom is within this fraction of the
/// text height of it, but not less than [`MIN_TOLERANCE_PX`]. A descender
/// hangs about a fifth of the text height lower, so the tolerance must be well
/// under that.
pub const TOLERANCE_EM: f64 = 0.05;

/// The least tolerance in pixels (box edges are whole pixels).
pub const MIN_TOLERANCE_PX: f64 = 1.5;

/// A sloped baseline replaces the best level one only when this many more
/// words rest on it.
pub const SLOPE_MARGIN: usize = 1;

/// Lines with more words than this are fitted level (sloped candidates are
/// tried for every pair of words, which grows with the square of the count).
pub const PAIR_LIMIT: usize = 32;

/// Baselines tilted by less than this slope (pixels of y per pixel of x, about
/// 2 degrees) are written level by [`Fit::levelled`] and so by
/// [`Line::from_boxes`](super::Line::from_boxes). `PDFKit` (Preview) cannot
/// follow even a slightly rotated line: measured on a real scan, any slope
/// above about 0.003 splits the selection of a line into one fragment per word,
/// and a stepped baseline of level words does the same. A level line keeps
/// every word of the line in one selection, at the price of the text box
/// being off the ink by up to half the line's tilt across its length (at 2
/// degrees, 9 px at either end of a 500 px line).
pub const LEVEL_SLOPE: f64 = 0.035;

/// A fitted baseline and text height for one line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    /// The baseline, in image pixels.
    pub baseline: Baseline,
    /// The text height, in pixels.
    pub height: f64,
}

impl Fit {
    /// This fit with a baseline tilted by less than [`LEVEL_SLOPE`] replaced
    /// by a level one at the same height at the middle of the line; a steeper
    /// baseline is kept.
    #[must_use]
    pub fn levelled(self) -> Self {
        let Baseline { start, end } = self.baseline;
        let run = end.0 - start.0;
        if run > 0.0 && ((end.1 - start.1) / run).abs() < LEVEL_SLOPE {
            let y = f64::midpoint(start.1, end.1);
            Self {
                baseline: Baseline {
                    start: (start.0, y),
                    end: (end.0, y),
                },
                height: self.height,
            }
        } else {
            self
        }
    }
}

/// One usable word box.
#[derive(Clone, Copy)]
struct Item {
    left: f64,
    right: f64,
    centre: f64,
    bottom: f64,
    height: f64,
}

/// A candidate baseline: `bottom = intercept + slope * centre`.
#[derive(Clone, Copy)]
struct Candidate {
    slope: f64,
    intercept: f64,
    resting: usize,
    above: usize,
}

impl Candidate {
    fn at(&self, x: f64) -> f64 {
        self.intercept + self.slope * x
    }

    /// Score `self` against `items`.
    fn scored(mut self, items: &[Item], tolerance: f64) -> Self {
        for i in items {
            let offset = i.bottom - self.at(i.centre);
            if offset.abs() <= tolerance {
                self.resting += 1;
            } else if offset < 0.0 {
                self.above += 1;
            }
        }
        self
    }

    /// Whether `self` is a better baseline than `other` (see the module docs).
    fn beats(&self, other: &Self, at: f64) -> bool {
        (self.resting, other.above)
            .cmp(&(other.resting, self.above))
            .then_with(|| other.slope.abs().total_cmp(&self.slope.abs()))
            .then_with(|| other.at(at).total_cmp(&self.at(at)))
            .is_gt()
    }
}

/// Fit a baseline and a text height to the boxes of one line's words. Boxes
/// that are not finite or have no area are ignored; `None` when none is left.
#[must_use]
pub fn fit(words: &[Word]) -> Option<Fit> {
    let mut items: Vec<Item> = words
        .iter()
        .filter(|w| {
            [w.x, w.y, w.width, w.height].iter().all(|v| v.is_finite())
                && w.width > 0.0
                && w.height > 0.0
        })
        .map(|w| Item {
            left: w.x,
            right: w.x + w.width,
            centre: w.x + w.width / 2.0,
            bottom: w.y + w.height,
            height: w.height,
        })
        .collect();
    if items.is_empty() {
        return None;
    }
    items.sort_by(|a, b| a.centre.total_cmp(&b.centre));
    let median_height = median(items.iter().map(|i| i.height).collect());
    let tolerance = (TOLERANCE_EM * median_height).max(MIN_TOLERANCE_PX);
    let wide_enough =
        |items: &[Item]| items[items.len() - 1].centre - items[0].centre >= 2.0 * median_height;
    let reference = items[items.len() / 2].centre;

    // Steps 2 and 3: the best candidate baseline.
    let level = |i: &Item| Candidate {
        slope: 0.0,
        intercept: i.bottom,
        resting: 0,
        above: 0,
    };
    let mut best_level: Option<Candidate> = None;
    let mut best_sloped: Option<Candidate> = None;
    let consider = |slot: &mut Option<Candidate>, c: Candidate| {
        let c = c.scored(&items, tolerance);
        if slot.as_ref().is_none_or(|b| c.beats(b, reference)) {
            *slot = Some(c);
        }
    };
    for (n, a) in items.iter().enumerate() {
        consider(&mut best_level, level(a));
        if items.len() < 3 || items.len() > PAIR_LIMIT {
            continue;
        }
        for b in &items[n + 1..] {
            let run = b.centre - a.centre;
            if run < 2.0 * median_height {
                continue;
            }
            let slope = (b.bottom - a.bottom) / run;
            if slope.abs() <= MAX_SLOPE {
                let c = Candidate {
                    slope,
                    intercept: a.bottom - slope * a.centre,
                    resting: 0,
                    above: 0,
                };
                consider(&mut best_sloped, c);
            }
        }
    }
    // Within the tolerance a tilted line can always collect an extra word or
    // two by passing through a descender, so a sloped line has to beat the
    // best level one clearly.
    let best = match (best_level, best_sloped) {
        (Some(l), Some(s)) if s.resting >= l.resting + SLOPE_MARGIN => s,
        (Some(l), _) => l,
        (None, _) => return None,
    };

    // Step 4: refine on the words that rest on the winner.
    let resting: Vec<Item> = items
        .iter()
        .copied()
        .filter(|i| (i.bottom - best.at(i.centre)).abs() <= tolerance)
        .collect();
    let (slope, intercept) = if resting.len() >= 3 && wide_enough(&resting) {
        least_squares(&resting)
    } else {
        let mean = resting
            .iter()
            .map(|i| i.bottom - best.slope * i.centre)
            .sum::<f64>()
            / f64::from(count(resting.len()));
        (best.slope, mean)
    };
    let (start_x, end_x) = items
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), i| {
            (lo.min(i.left), hi.max(i.right))
        });
    let at = |x: f64| intercept + slope * x;
    Some(Fit {
        baseline: Baseline {
            start: (start_x, at(start_x)),
            end: (end_x, at(end_x)),
        },
        height: median(resting.iter().map(|i| i.height).collect()),
    })
}

/// A count as the `u32` that converts exactly to `f64`.
fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// The median (the mean of the two middle values for an even count) of a
/// non-empty list.
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        f64::midpoint(values[n / 2 - 1], values[n / 2])
    }
}

/// Least-squares `(slope, intercept)` of bottoms against centres. The
/// centres must not all be equal.
fn least_squares(items: &[Item]) -> (f64, f64) {
    let n = f64::from(count(items.len()));
    let mean_x = items.iter().map(|i| i.centre).sum::<f64>() / n;
    let mean_y = items.iter().map(|i| i.bottom).sum::<f64>() / n;
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for i in items {
        sxy += (i.centre - mean_x) * (i.bottom - mean_y);
        sxx += (i.centre - mean_x) * (i.centre - mean_x);
    }
    let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
    let slope = if slope.abs() <= MAX_SLOPE { slope } else { 0.0 };
    (slope, mean_y - slope * mean_x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// A word whose box has its bottom edge at `bottom`.
    fn w(x: f64, bottom: f64, width: f64, height: f64) -> Word {
        Word::new("w", x, bottom - height, width, height)
    }

    #[test]
    fn a_level_line_with_a_descender_and_a_comma_fits_the_level_bottoms() {
        // Five words on a baseline at y = 100, text height 30. The third word
        // has a comma, so its box reaches 8 px lower (bottom 108, height 38);
        // the fifth has a descender (bottom 111, height 41).
        let words = [
            w(10.0, 100.0, 80.0, 30.0),
            w(100.0, 100.0, 60.0, 30.0),
            w(170.0, 108.0, 70.0, 38.0),
            w(250.0, 100.0, 90.0, 30.0),
            w(350.0, 111.0, 50.0, 41.0),
        ];
        let f = fit(&words).unwrap();
        assert!(close(f.baseline.start.1, 100.0, 1e-9), "{f:?}");
        assert!(close(f.baseline.end.1, 100.0, 1e-9), "{f:?}");
        assert!(close(f.height, 30.0, 1e-9), "{f:?}");
        // The baseline spans the line from the first left edge to the last
        // right edge.
        assert!(close(f.baseline.start.0, 10.0, 1e-9), "{f:?}");
        assert!(close(f.baseline.end.0, 400.0, 1e-9), "{f:?}");
    }

    #[test]
    fn descenders_on_the_right_do_not_tilt_the_baseline() {
        // Three clean words then two with descenders: the descenders must not
        // look like a slope.
        let words = [
            w(0.0, 100.0, 80.0, 30.0),
            w(100.0, 100.0, 80.0, 30.0),
            w(200.0, 100.0, 80.0, 30.0),
            w(300.0, 109.0, 80.0, 39.0),
            w(400.0, 109.0, 80.0, 39.0),
        ];
        let f = fit(&words).unwrap();
        assert!(close(f.baseline.start.1, 100.0, 1e-9), "{f:?}");
        assert!(close(f.baseline.end.1, 100.0, 1e-9), "{f:?}");
        assert!(close(f.height, 30.0, 1e-9), "{f:?}");
    }

    #[test]
    fn a_skewed_line_gets_a_sloped_baseline_that_ignores_a_descender() {
        // A line that falls 1 px for every 20 px to the right (slope 0.05):
        // the baseline is y = 200 + 0.05 * (x - 100). Boxes are 30 high with
        // their bottoms on it, except the third word, whose descender reaches
        // 9 px lower.
        let on = |x: f64, width: f64, extra: f64| {
            let bottom = 200.0 + 0.05 * (x + width / 2.0 - 100.0) + extra;
            Word::new("w", x, bottom - 30.0 - extra, width, 30.0 + extra)
        };
        let words = [
            on(100.0, 100.0, 0.0),
            on(220.0, 100.0, 0.0),
            on(340.0, 100.0, 9.0),
            on(460.0, 100.0, 0.0),
            on(580.0, 100.0, 0.0),
        ];
        let f = fit(&words).unwrap();
        let want = |x: f64| 200.0 + 0.05 * (x - 100.0);
        assert!(close(f.baseline.start.0, 100.0, 1e-9), "{f:?}");
        assert!(close(f.baseline.end.0, 680.0, 1e-9), "{f:?}");
        assert!(close(f.baseline.start.1, want(100.0), 0.01), "{f:?}");
        assert!(close(f.baseline.end.1, want(680.0), 0.01), "{f:?}");
        assert!(close(f.height, 30.0, 1e-9), "{f:?}");
    }

    #[test]
    fn a_one_word_line_sits_on_its_own_bottom_edge() {
        let f = fit(&[Word::new("alone", 40.0, 70.0, 120.0, 25.0)]).unwrap();
        assert_eq!(f.baseline.start, (40.0, 95.0));
        assert_eq!(f.baseline.end, (160.0, 95.0));
        assert!(close(f.height, 25.0, 1e-9), "{f:?}");
    }

    #[test]
    fn a_two_word_line_is_level_and_takes_the_higher_bottom() {
        // Two words cannot tell skew from a descender: the line is level and
        // rests on the higher bottom (descenders only ever hang lower).
        let f = fit(&[w(0.0, 100.0, 50.0, 30.0), w(60.0, 109.0, 50.0, 39.0)]).unwrap();
        assert!(close(f.baseline.start.1, 100.0, 1e-9), "{f:?}");
        assert!(close(f.baseline.end.1, 100.0, 1e-9), "{f:?}");
        assert!(close(f.height, 30.0, 1e-9), "{f:?}");
        // Level within the tolerance (1.5 px): their mean.
        let f = fit(&[w(0.0, 100.0, 50.0, 30.0), w(60.0, 101.0, 50.0, 30.0)]).unwrap();
        assert!(close(f.baseline.start.1, 100.5, 1e-9), "{f:?}");
    }

    #[test]
    fn a_slight_tilt_is_levelled_at_the_middle_of_the_line_and_a_clear_one_is_kept() {
        let fit_with_slope = |slope: f64| {
            // Five words, 100 px apart, on y = 200 + slope * (x - 100).
            let words: Vec<Word> = (0..5)
                .map(|n| {
                    let x = 100.0 + 120.0 * f64::from(n);
                    let bottom = 200.0 + slope * (x + 50.0 - 100.0);
                    Word::new("w", x, bottom - 30.0, 100.0, 30.0)
                })
                .collect();
            fit(&words).unwrap()
        };
        // 0.02 (1.1 degrees): the fitted line is tilted, the levelled one is
        // flat at the height of the fitted line at x = (100 + 680) / 2 = 390.
        let slight = fit_with_slope(0.02);
        assert!(
            slight.baseline.end.1 - slight.baseline.start.1 > 10.0,
            "{slight:?}"
        );
        let flat = slight.levelled();
        let mid = 200.0 + 0.02 * (390.0 - 100.0);
        assert!(close(flat.baseline.start.1, mid, 0.01), "{flat:?}");
        assert!(close(flat.baseline.end.1, mid, 0.01), "{flat:?}");
        assert_eq!(flat.baseline.start.0, slight.baseline.start.0);
        assert_eq!(flat.baseline.end.0, slight.baseline.end.0);
        assert_eq!(flat.height, slight.height);
        // 0.1 (5.7 degrees) is left alone.
        let clear = fit_with_slope(0.1);
        assert_eq!(clear.levelled(), clear);
    }

    #[test]
    fn a_line_too_steep_for_the_fit_is_not_tilted() {
        // Bottoms fall 1 px per px (45 degrees): beyond MAX_SLOPE, so no
        // sloped candidate; the level line through the highest bottom wins
        // the tie.
        let words = [
            w(0.0, 100.0, 40.0, 30.0),
            w(100.0, 200.0, 40.0, 30.0),
            w(200.0, 300.0, 40.0, 30.0),
        ];
        let f = fit(&words).unwrap();
        assert!(close(f.baseline.start.1, f.baseline.end.1, 1e-9), "{f:?}");
    }

    #[test]
    fn unusable_boxes_are_ignored_and_no_usable_box_gives_none() {
        assert!(fit(&[]).is_none());
        let bad = [
            Word::new("a", f64::NAN, 0.0, 10.0, 10.0),
            Word::new("b", 0.0, 0.0, 0.0, 10.0),
            Word::new("c", 0.0, 0.0, 10.0, -1.0),
        ];
        assert!(fit(&bad).is_none());
        let mixed = [
            Word::new("a", f64::NAN, 0.0, 10.0, 10.0),
            w(5.0, 50.0, 20.0, 10.0),
        ];
        let f = fit(&mixed).unwrap();
        assert_eq!(f.baseline.start, (5.0, 50.0));
        assert_eq!(f.baseline.end, (25.0, 50.0));
    }
}
