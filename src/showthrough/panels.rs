//! The panels of a folded sheet between its folds across the feed: the
//! paper is rigid between its folds and hinges at them, so each panel may
//! be registered on its own rows ([`super::clean_sheet`]).

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use crate::folds::{Axis, Face, Fold};

/// A panel's rows on each face are kept this far (mm) from the extremes of
/// the folds' traces that bound it.
pub const PANEL_MARGIN_MM: f64 = 2.0;

/// Points sampled along a fold's trace for its extent across.
const TRACE_SAMPLES: usize = 32;

/// The rows `top..bottom` of each face's frame (front, back as scanned)
/// that one panel covers, and the rows both share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanelRows {
    pub front: (usize, usize),
    pub back: (usize, usize),
}

impl PanelRows {
    /// The rows the two faces share (where the matcher compares them).
    #[must_use]
    pub fn shared(&self) -> (usize, usize) {
        (self.front.0.max(self.back.0), self.front.1.min(self.back.1))
    }

    /// The rows of `face` (0 front, 1 back).
    #[must_use]
    pub fn of(&self, face: usize) -> (usize, usize) {
        if face == 0 { self.front } else { self.back }
    }
}

/// The panels between the folds across the feed of a sheet whose frames
/// are `h` rows at `dpi`: from the frame's top to the first fold, between
/// folds, and from the last fold to the frame's end, each kept
/// [`PANEL_MARGIN_MM`] from the folds' traces on both faces. Empty without
/// such a fold.
#[must_use]
pub fn panels(folds: &[Fold], h: usize, dpi: f64) -> Vec<PanelRows> {
    let margin = (PANEL_MARGIN_MM * dpi / 25.4).ceil() as usize;
    // Each fold's rows on each face (lowest, highest), top to bottom.
    let mut spans: Vec<[(f64, f64); 2]> = folds
        .iter()
        .filter(|f| f.axis == Axis::Across)
        .map(|f| {
            [Face::Front, Face::Back].map(|face| {
                let (lo, hi) = (0..=TRACE_SAMPLES)
                    .map(|k| {
                        let t = f.extent.0
                            + (f.extent.1 - f.extent.0) * k as f64 / TRACE_SAMPLES as f64;
                        f.trace(face, t) * h as f64
                    })
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
                        (a.min(v), b.max(v))
                    });
                (lo, hi)
            })
        })
        .collect();
    if spans.is_empty() {
        return Vec::new();
    }
    spans.sort_by(|a, b| a[0].0.total_cmp(&b[0].0));
    let row = |v: f64| v.clamp(0.0, h as f64) as usize;
    let mut out = Vec::with_capacity(spans.len() + 1);
    let mut start = [0_usize; 2];
    for s in spans.iter().map(Some).chain(std::iter::once(None)) {
        let end = s.map_or([h; 2], |s| {
            [0, 1].map(|k| row(s[k].0).saturating_sub(margin))
        });
        if start[0] < end[0] && start[1] < end[1] {
            out.push(PanelRows {
                front: (start[0], end[0]),
                back: (start[1], end[1]),
            });
        }
        if let Some(s) = s {
            start = [0, 1].map(|k| (row(s[k].1.ceil()) + margin).min(h));
        }
    }
    out
}
