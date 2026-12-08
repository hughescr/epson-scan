//! Which way is up, from one Vision pass: the direction of each line's text.
//!
//! Vision gives a line's corners in the order of its text (top-left,
//! top-right, bottom-right, bottom-left of the text, wherever they are on
//! the page), so the top and bottom edges, left to right, point the way the
//! text runs. On an upright page that is to the right; on a page turned 90°
//! clockwise it is down, and so on. Pure code on a [`vision::Page`].

use super::{Action, Turn};
use crate::vision::{self, Point};

/// The most a line's direction may be off a right angle, in degrees, for the
/// line to count towards that direction. A line tilted more (a stamp at 45°)
/// counts only towards the total, against the confidence.
pub const MAX_TILT_DEG: f64 = 30.0;

/// The least number of characters (letters, digits, marks; not spaces) that
/// must run in the majority direction before a page is turned.
pub const MIN_CHARACTERS: usize = 20;

/// The least share of a page's characters that must run in one direction
/// before the page is turned that way.
pub const MIN_CONFIDENCE: f64 = 0.8;

/// What one pass says about a page's orientation.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Detection {
    /// The clockwise turn that brings the direction of most of the text
    /// upright (`None`: most of it is upright already).
    pub turn: Turn,
    /// The share of the page's characters that run in that direction, 0 to
    /// 1 (0 with no text).
    pub confidence: f64,
    /// The characters that run in that direction.
    pub characters: usize,
    /// All characters of the page's lines.
    pub total: usize,
}

/// The confidence is a share of character counts, never NaN, so equality is
/// an equivalence.
impl Eq for Detection {}

impl Detection {
    /// What the detection says to do on its own: turn when the majority
    /// direction is not upright, has at least [`MIN_CHARACTERS`] characters
    /// and at least [`MIN_CONFIDENCE`] of the page's text. A page with fewer
    /// than [`MIN_CHARACTERS`] characters in all is [`Action::LittleText`];
    /// one with enough text but not enough of it in one direction is
    /// [`Action::Unclear`].
    #[must_use]
    pub fn action(&self) -> Action {
        if self.total < MIN_CHARACTERS {
            Action::LittleText
        } else if self.characters < MIN_CHARACTERS || self.confidence < MIN_CONFIDENCE {
            Action::Unclear
        } else if self.turn == Turn::None {
            Action::Upright
        } else {
            Action::Turned
        }
    }
}

/// The direction of a line's text, in degrees clockwise from "to the right"
/// (image coordinates, y down), from its top and bottom edges; `None` if the
/// corners give no direction.
#[must_use]
pub fn line_angle(corners: &[Point; 4]) -> Option<f64> {
    let [tl, tr, br, bl] = corners;
    let dx = (tr.x - tl.x) + (br.x - bl.x);
    let dy = (tr.y - tl.y) + (br.y - bl.y);
    if !(dx.is_finite() && dy.is_finite()) || (dx == 0.0 && dy == 0.0) {
        return None;
    }
    Some(dy.atan2(dx).to_degrees().rem_euclid(360.0))
}

/// The right angle `angle` is nearest to, as the quarter turn it is
/// (0: right, 1: down, 2: left, 3: up), if it is within [`MAX_TILT_DEG`]
/// of it.
fn quarter(angle: f64) -> Option<usize> {
    let nearest = (angle / 90.0).round();
    if (angle - nearest * 90.0).abs() > MAX_TILT_DEG {
        return None;
    }
    // `nearest` is 0 to 4 for an angle in [0, 360).
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let q = nearest as usize % 4;
    Some(q)
}

/// The orientation of `page` from the direction of its lines' text, weighed
/// by their characters.
#[must_use]
pub fn detect(page: &vision::Page) -> Detection {
    let mut by_quarter = [0_usize; 4];
    let mut total = 0;
    for line in &page.lines {
        let characters = line.text.chars().filter(|c| !c.is_whitespace()).count();
        total += characters;
        if let Some(q) = line_angle(&line.corners).and_then(quarter) {
            by_quarter[q] += characters;
        }
    }
    // The first of the largest, so that a tie favours upright.
    let (q, &characters) = by_quarter
        .iter()
        .enumerate()
        .rev()
        .max_by_key(|&(_, n)| *n)
        .unwrap_or((0, &0));
    // Text that runs down (quarter 1) is on a page turned 90° clockwise,
    // which a turn of 270° brings upright.
    let turn = Turn::ALL[(4 - q) % 4];
    #[allow(clippy::cast_precision_loss)] // character counts are far below 2^52
    let confidence = if total == 0 {
        0.0
    } else {
        characters as f64 / total as f64
    };
    Detection {
        turn,
        confidence,
        characters,
        total,
    }
}
