//! Where to cut the picture of a disputed word, and how much to enlarge it.
//!
//! The picture is the word's whole printed line (the line's box and the
//! word's box together, grown by a margin of [`MARGIN_FACTOR`] times the
//! page's median line height and clamped to the page), so the tiebreaker sees
//! the neighbouring words too. It is enlarged by a whole factor of 1 to
//! [`MAX_SCALE`] so that the line's text is at least [`MIN_TEXT_PX`] pixels
//! high, but never so far that a side passes [`MAX_SIDE`]. Because the picture
//! is not marked, the request says which word is meant: the word at position
//! `k` of `n` on the line, counting from the left.
//!
//! Everything here is pure arithmetic on Vision's boxes.

use crate::imageio::PixelRect;
use crate::layout;
use crate::pipeline::crop::{median_line_height, padded_rect};
use crate::vision;

/// The text height, in pixels, an enlarged picture should reach.
pub const MIN_TEXT_PX: f64 = 48.0;

/// The largest enlargement factor.
pub const MAX_SCALE: u32 = 4;

/// The margin around the line, as a multiple of the page's median line
/// height.
pub const MARGIN_FACTOR: f64 = 0.25;

/// The longest side an enlarged picture may have, in pixels (a hosted model
/// refuses an image above 8000 pixels on a side).
pub const MAX_SIDE: u32 = 8000;

/// The picture of one disputed word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineCrop {
    /// What to cut from the page.
    pub rect: PixelRect,
    /// The enlargement factor, 1 to [`MAX_SCALE`].
    pub scale: u32,
    /// The word's position on the line, counting from the left, from 1.
    pub position: usize,
    /// The number of words on the line.
    pub count: usize,
}

/// The enlargement factor for a line whose text is `text_height` pixels high
/// and whose crop is `width` x `height` pixels: the smallest whole factor that
/// takes the text to [`MIN_TEXT_PX`], at most [`MAX_SCALE`], and no larger
/// than keeps both sides within [`MAX_SIDE`] (but never below 1). A height
/// that is not positive and finite gives [`MAX_SCALE`] before the side limit.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn scale_for(text_height: f64, width: u32, height: u32) -> u32 {
    let wanted = if text_height.is_finite() && text_height > 0.0 {
        // Clamped to 1 to MAX_SCALE before the cast, so it cannot truncate or
        // change sign.
        (MIN_TEXT_PX / text_height)
            .ceil()
            .clamp(1.0, f64::from(MAX_SCALE)) as u32
    } else {
        MAX_SCALE
    };
    let fits = (MAX_SIDE / width.max(height).max(1)).max(1);
    wanted.min(fits)
}

/// The picture of word `word` of line `line` of `page`; `None` if the line or
/// word does not exist, or a box is not usable (not finite, no height, or
/// nothing of it inside the page).
#[must_use]
pub fn line_crop(page: &vision::Page, line: usize, word: usize) -> Option<LineCrop> {
    let l = page.lines.get(line)?;
    let w = l.words.get(word)?;
    let text_height = l.bounds.height;
    if !(text_height.is_finite() && text_height > 0.0) {
        return None;
    }
    // The line and the word together: Vision's word box may poke out of the
    // line's box by a pixel, and the word must be in the picture whole.
    let edges = |r: &vision::Rect| [r.x, r.y, r.x + r.width, r.y + r.height];
    let (a, b) = (edges(&l.bounds), edges(&w.bounds));
    if !a.iter().chain(&b).all(|v| v.is_finite()) {
        return None;
    }
    let (left, top) = (
        a[0].min(a[2]).min(b[0]).min(b[2]),
        a[1].min(a[3]).min(b[1]).min(b[3]),
    );
    let (right, bottom) = (
        a[0].max(a[2]).max(b[0]).max(b[2]),
        a[1].max(a[3]).max(b[1]).max(b[3]),
    );
    let whole = layout::Rect::new(left, top, right - left, bottom - top);
    let margin = MARGIN_FACTOR * median_line_height(page);
    let rect = padded_rect(whole, margin, page.width, page.height)?;
    // Position from the left: by box, not by the order Vision listed the words.
    let position = 1 + l
        .words
        .iter()
        .enumerate()
        .filter(|(i, other)| {
            other
                .bounds
                .x
                .total_cmp(&w.bounds.x)
                .then(i.cmp(&word))
                .is_lt()
        })
        .count();
    Some(LineCrop {
        rect,
        scale: scale_for(text_height, rect.width, rect.height),
        position,
        count: l.words.len(),
    })
}
