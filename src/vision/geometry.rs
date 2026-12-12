//! Pure geometry and text-range logic for the Vision module: no Objective-C,
//! so it is unit-tested without Vision.

/// A point in pixels, origin at the image's top-left, y growing downward.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

/// An axis-aligned box in pixels, origin at the image's top-left.
/// `(x, y)` is the top-left corner.
///
/// Values are Vision's normalized numbers times the image size, with the
/// y axis flipped, and are *not* rounded or truncated: rounding each of
/// position and size separately moves an edge by up to a pixel, which the PDF
/// writer (it takes `f64` boxes) has no need for, and a caller that wants whole
/// pixels can round the final edges itself. Vision may place a box a fraction
/// of a pixel outside the image for text at the edge; nothing is clamped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Rect {
    /// Right edge, `x + width`.
    #[must_use]
    pub fn right(&self) -> f64 {
        self.x + self.width
    }

    /// Bottom edge, `y + height` (larger y is lower on the page).
    #[must_use]
    pub fn bottom(&self) -> f64 {
        self.y + self.height
    }
}

/// A rectangle in Vision's normalized space: unit square, origin bottom-left.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct NormRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// A point in Vision's normalized space: unit square, origin bottom-left.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct NormPoint {
    pub x: f64,
    pub y: f64,
}

/// One run of non-whitespace characters in a line, with its position as
/// UTF-16 code units (what `NSString` ranges count).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WordSpan<'a> {
    pub utf16_start: usize,
    pub utf16_len: usize,
    pub text: &'a str,
}

/// Split `s` into runs of non-whitespace characters (Unicode `White_Space`,
/// so U+00A0 counts as whitespace) with UTF-16 offsets and lengths.
pub(super) fn word_spans(s: &str) -> Vec<WordSpan<'_>> {
    let mut spans = Vec::new();
    let mut utf16_pos = 0;
    // Start of the current run as (byte offset, UTF-16 offset).
    let mut run: Option<(usize, usize)> = None;
    for (byte_pos, c) in s.char_indices() {
        if c.is_whitespace() {
            if let Some((start_byte, start_utf16)) = run.take() {
                spans.push(WordSpan {
                    utf16_start: start_utf16,
                    utf16_len: utf16_pos - start_utf16,
                    text: &s[start_byte..byte_pos],
                });
            }
        } else if run.is_none() {
            run = Some((byte_pos, utf16_pos));
        }
        utf16_pos += c.len_utf16();
    }
    if let Some((start_byte, start_utf16)) = run {
        spans.push(WordSpan {
            utf16_start: start_utf16,
            utf16_len: utf16_pos - start_utf16,
            text: &s[start_byte..],
        });
    }
    spans
}

/// Normalized bottom-left-origin rectangle to pixels with top-left origin.
/// No rounding: `x = nx*W`, `y = (1 - (ny + nh))*H`, `width = nw*W`,
/// `height = nh*H`.
pub(super) fn rect_to_pixels(r: NormRect, image_width: f64, image_height: f64) -> Rect {
    Rect {
        x: r.x * image_width,
        y: (1.0 - (r.y + r.height)) * image_height,
        width: r.width * image_width,
        height: r.height * image_height,
    }
}

/// Normalized bottom-left-origin point to pixels with top-left origin:
/// `x = nx*W`, `y = (1 - ny)*H`. No rounding.
pub(super) fn point_to_pixels(p: NormPoint, image_width: f64, image_height: f64) -> Point {
    Point {
        x: p.x * image_width,
        y: (1.0 - p.y) * image_height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(utf16_start: usize, utf16_len: usize, text: &str) -> WordSpan<'_> {
        WordSpan {
            utf16_start,
            utf16_len,
            text,
        }
    }

    #[test]
    fn utf16_ascii() {
        assert_eq!(
            word_spans("In reply  to:"),
            vec![span(0, 2, "In"), span(3, 5, "reply"), span(10, 3, "to:")]
        );
    }

    #[test]
    fn utf16_accented_is_one_unit() {
        // 'é' and 'ï' are two UTF-8 bytes but one UTF-16 unit each, so byte
        // offsets would drift from the second word on.
        assert_eq!(
            word_spans("Café naïve"),
            vec![span(0, 4, "Café"), span(5, 5, "naïve")]
        );
    }

    #[test]
    fn utf16_outside_bmp_is_two_units() {
        // U+1F600 is four UTF-8 bytes and two UTF-16 units.
        assert_eq!(
            word_spans("a\u{1F600}b c"),
            vec![span(0, 4, "a\u{1F600}b"), span(5, 1, "c")]
        );
    }

    #[test]
    fn utf16_non_breaking_space_separates_words() {
        assert_eq!(
            word_spans("a\u{A0}b"),
            vec![span(0, 1, "a"), span(2, 1, "b")]
        );
    }

    #[test]
    fn utf16_leading_trailing_and_empty() {
        assert_eq!(word_spans("  x \t"), vec![span(2, 1, "x")]);
        assert_eq!(word_spans(""), Vec::new());
        assert_eq!(word_spans(" \u{A0}\t"), Vec::new());
    }

    #[test]
    fn rect_flips_y_and_scales() {
        // 400x200 image; every value is a power of two so the f64 math is exact.
        // Normalized (0.25, 0.125) size (0.5, 0.25) spans y 0.125..0.375 from
        // the bottom, so its top edge is 0.625 below the top = 125 px.
        let r = rect_to_pixels(
            NormRect {
                x: 0.25,
                y: 0.125,
                width: 0.5,
                height: 0.25,
            },
            400.0,
            200.0,
        );
        assert_eq!(
            r,
            Rect {
                x: 100.0,
                y: 125.0,
                width: 200.0,
                height: 50.0
            }
        );
        assert_eq!(r.right(), 300.0);
        assert_eq!(r.bottom(), 175.0);
    }

    #[test]
    fn rect_keeps_subpixel_values() {
        // 101x51 image, top-right quarter: no truncation or rounding.
        let r = rect_to_pixels(
            NormRect {
                x: 0.5,
                y: 0.5,
                width: 0.5,
                height: 0.5,
            },
            101.0,
            51.0,
        );
        assert_eq!(
            r,
            Rect {
                x: 50.5,
                y: 0.0,
                width: 50.5,
                height: 25.5
            }
        );
    }

    #[test]
    fn rect_whole_image_and_bottom_strip() {
        let whole = rect_to_pixels(
            NormRect {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 1.0,
            },
            640.0,
            480.0,
        );
        assert_eq!(
            whole,
            Rect {
                x: 0.0,
                y: 0.0,
                width: 640.0,
                height: 480.0
            }
        );
        // The bottom 25 % strip of the image has normalized y 0..0.25.
        let strip = rect_to_pixels(
            NormRect {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 0.25,
            },
            640.0,
            480.0,
        );
        assert_eq!(strip.y, 360.0);
        assert_eq!(strip.height, 120.0);
    }

    #[test]
    fn point_flips_y_and_scales() {
        let w = 400.0;
        let h = 200.0;
        assert_eq!(
            point_to_pixels(NormPoint { x: 0.0, y: 0.0 }, w, h),
            Point { x: 0.0, y: 200.0 }
        );
        assert_eq!(
            point_to_pixels(NormPoint { x: 1.0, y: 1.0 }, w, h),
            Point { x: 400.0, y: 0.0 }
        );
        assert_eq!(
            point_to_pixels(NormPoint { x: 0.25, y: 0.75 }, w, h),
            Point { x: 100.0, y: 50.0 }
        );
        assert_eq!(
            point_to_pixels(NormPoint { x: 0.5, y: 0.5 }, 101.0, 51.0),
            Point { x: 50.5, y: 25.5 }
        );
    }
}
