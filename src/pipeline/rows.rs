//! Merging the fragments of one printed row into one PDF line.
//!
//! Vision sometimes splits one printed row into two lines ("PHILADELPHIA PA"
//! and "0 19255"). In the text layer they must be one line, or a viewer
//! selects along the row in two pieces. [`merge_rows`] joins such fragments;
//! the pipeline calls it once per layout block, never across blocks, because
//! two blocks on one row (the address at the left and a reference box at the
//! right) are different text that must not be selected together.
//!
//! The rule ([`same_row`]): two groups are fragments of one row when their
//! boxes overlap vertically by at least half of the shorter one, and the left
//! one ends before the right one starts or overlaps it by less than a quarter
//! of a text height, and the gap is less than three text heights.
//!
//! A [`LineGroup`] may carry the geometry the OCR engine gave its line (the
//! corners of Vision's line). A merged group has none: its words come from
//! different Vision lines, so its baseline is fitted to the word boxes.

use crate::pdf::baseline::Fit;
use crate::pdf::{Line, Word};

/// The words of one Vision line (or of several merged ones) and, if the OCR
/// engine supplied it, the line's own baseline and height.
#[derive(Debug, Clone, PartialEq)]
pub struct LineGroup {
    /// The words, in reading order.
    pub words: Vec<Word>,
    /// Baseline and text height from the OCR engine, if known. Dropped when
    /// the group is merged with another.
    pub geometry: Option<Fit>,
}

impl LineGroup {
    /// A group whose geometry is to be fitted to its word boxes.
    #[must_use]
    pub fn new(words: Vec<Word>) -> Self {
        Self {
            words,
            geometry: None,
        }
    }

    /// A group with the OCR engine's baseline and height.
    #[must_use]
    pub fn with_geometry(words: Vec<Word>, geometry: Fit) -> Self {
        Self {
            words,
            geometry: Some(geometry),
        }
    }

    /// The PDF line: with the OCR engine's geometry if the group has it, else
    /// fitted to the word boxes ([`Line::from_boxes`]). Either way a tilt under
    /// [`LEVEL_SLOPE`](crate::pdf::baseline::LEVEL_SLOPE) is written level,
    /// because `PDFKit` cannot select along a slightly rotated line. The
    /// engine's geometry is used only if the writer would accept it
    /// ([`Line::is_placeable`]); otherwise the word boxes are used, so a
    /// line is not lost to a bad baseline. `None` if the group has no usable
    /// word box and no acceptable geometry.
    #[must_use]
    pub fn into_line(self) -> Option<Line> {
        if let Some(fit) = self.geometry.filter(|_| !self.words.is_empty()) {
            let fit = fit.levelled();
            let line = Line::new(self.words, fit.baseline, fit.height);
            // The writer refuses a baseline that is not finite, runs
            // leftwards or is steeper than 60 degrees; it would drop the
            // line's words. The word boxes still give a baseline it takes.
            if line.is_placeable() {
                return Some(line);
            }
            return Line::from_boxes(line.words);
        }
        Line::from_boxes(self.words)
    }
}

/// The box `(left, top, right, bottom)` around some words.
fn extent(words: &[Word]) -> (f64, f64, f64, f64) {
    words.iter().fold(
        (
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ),
        |(l, t, r, b), w| {
            (
                l.min(w.x),
                t.min(w.y),
                r.max(w.x + w.width),
                b.max(w.y + w.height),
            )
        },
    )
}

/// Whether two word groups are fragments of one printed row (see the module
/// docs for the rule).
#[must_use]
pub fn same_row(a: &[Word], b: &[Word]) -> bool {
    let ((al, at, ar, ab), (bl, bt, br, bb)) = (extent(a), extent(b));
    let overlap = ab.min(bb) - at.max(bt);
    let shorter = (ab - at).min(bb - bt);
    let taller = (ab - at).max(bb - bt);
    let gap = if al <= bl { bl - ar } else { al - br };
    overlap >= shorter / 2.0 && (-0.25 * taller..3.0 * taller).contains(&gap)
}

/// Merge fragments of one printed row into one group, words in left-to-right
/// order; the groups keep the order of their first fragment. A group that is
/// merged with another loses its OCR geometry.
#[must_use]
pub fn merge_rows(mut groups: Vec<LineGroup>) -> Vec<LineGroup> {
    'again: loop {
        for i in 0..groups.len() {
            for j in i + 1..groups.len() {
                if same_row(&groups[i].words, &groups[j].words) {
                    let mut tail = groups.remove(j);
                    groups[i].words.append(&mut tail.words);
                    groups[i].words.sort_by(|p, q| p.x.total_cmp(&q.x));
                    groups[i].geometry = None;
                    continue 'again;
                }
            }
        }
        return groups;
    }
}

#[cfg(test)]
mod tests;
