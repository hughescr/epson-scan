//! Page size and text placement arithmetic.
//!
//! Image space has its origin at the top-left with y growing downwards, in
//! pixels. PDF user space has its origin at the bottom-left with y growing
//! upwards, in points (1/72 inch). A page is exactly the scanned image, so one
//! pixel is `72 / dpi` points.
//!
//! # One line, one frame
//!
//! A viewer such as `PDFKit` rebuilds lines and reading order from the geometry
//! of the text it finds, so every word of a printed line has to sit on one
//! baseline at one size. A [`LineFrame`] holds what a line shares: the font
//! size ([`BOX_FILL`] of the line's text height), the baseline and its
//! direction. Each word is then placed by its horizontal extent alone
//! ([`LineFrame::run`]), and the gap between two words is filled by a space
//! character ([`LineFrame::space_extent`]).
//!
//! The glyphless font declares an em box of [`ASCENT`] above and [`DESCENT`]
//! below the baseline (summing to one em). The font size makes that em box
//! [`BOX_FILL`] of the text height, and the em box is centred on the text box,
//! whose bottom edge is the line's [`Baseline`]: the PDF
//! baseline is the line's baseline raised by half the unused height plus
//! `-DESCENT / 1000` of the font size. Every glyph advances by [`ADVANCE`] /
//! 1000 em; the horizontal scaling stretches the advance of a word across its
//! box width.
//!
//! # Skew
//!
//! A baseline that is not level rotates the text matrix to follow it. A word's
//! box gives the horizontal extent of the word; where the baseline is tilted,
//! the word starts on the baseline at its left edge's x and runs along the
//! baseline for the length that ends at its right edge's x.

use super::Baseline;

/// Ascent of the glyphless font, in 1/1000 em.
pub const ASCENT: i32 = 800;
/// Descent of the glyphless font (negative), in 1/1000 em.
pub const DESCENT: i32 = -200;
/// Advance width of every glyph of the glyphless font, in 1/1000 em.
pub const ADVANCE: i32 = 500;

/// How much of the line's text height the em box of the text (and so a
/// viewer's selection rectangle) covers; it is centred on the text box.
///
/// Rows of text whose boxes touch need the margin. `PDFKit` decides which line a
/// point belongs to with a hit region larger than the em box, and where
/// consecutive boxes touch, the earlier line wins: on the real sample, a drag
/// inside the upper part of one line selected text from the line above. At
/// 0.9 two lines of the sample still failed; at 0.8 and below none did.
pub const BOX_FILL: f64 = 0.75;

/// The least width of a space, as a fraction of the text height. Two words
/// whose boxes touch or overlap get a space this wide (starting where the
/// first word ends) so that the space still has a positive scale.
pub const MIN_SPACE_EM: f64 = 0.05;

/// Where and how to draw one run (a word or a space) of a line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Run {
    /// Text origin (start of the PDF baseline), x, in points.
    pub x: f64,
    /// Text origin, y, in points from the bottom of the page.
    pub y: f64,
    /// Horizontal scaling in percent (the `Tz` operand).
    pub h_scale: f64,
}

/// What every run of one line shares.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineFrame {
    /// Font size in points (the text height).
    pub font_size: f64,
    /// Cosine of the baseline's angle to the horizontal.
    cos: f64,
    /// Sine of the baseline's angle in PDF space (y up): negative where the
    /// baseline falls to the right on the page.
    sin: f64,
    /// Points per pixel.
    scale: f64,
    /// The text height in pixels.
    height_px: f64,
    /// The baseline's start in pixels.
    origin: (f64, f64),
    /// Baseline slope in image space, pixels of y per pixel of x.
    slope: f64,
    /// Page height in points.
    page_height_pt: f64,
}

/// Points per pixel at `dpi`.
fn points_per_pixel(dpi: f64) -> f64 {
    72.0 / dpi
}

/// Page size in points for an image of `width_px` x `height_px` at `dpi`.
#[must_use]
pub fn page_size(width_px: u32, height_px: u32, dpi: f64) -> (f64, f64) {
    let scale = points_per_pixel(dpi);
    (f64::from(width_px) * scale, f64::from(height_px) * scale)
}

impl LineFrame {
    /// The frame of a line with `baseline` and text `height` (pixels) on a
    /// page `page_height_pt` points tall at `dpi`. `None` when the numbers
    /// are not finite or not positive, or the baseline does not run to the
    /// right at less than 60 degrees from the horizontal.
    #[must_use]
    pub fn new(baseline: Baseline, height: f64, dpi: f64, page_height_pt: f64) -> Option<Self> {
        let scale = points_per_pixel(dpi);
        let (x0, y0) = baseline.start;
        let (dx, dy) = (baseline.end.0 - x0, baseline.end.1 - y0);
        let all_finite = [x0, y0, dx, dy, height, scale, page_height_pt]
            .iter()
            .all(|v| v.is_finite());
        // Rightwards, and within 60 degrees of the horizontal (cosine > 1/2).
        if !all_finite
            || height <= 0.0
            || scale <= 0.0
            || dx <= 0.0
            || dy.abs() >= 3.0_f64.sqrt() * dx
        {
            return None;
        }
        let length = dx.hypot(dy);
        Some(Self {
            font_size: BOX_FILL * height * scale,
            cos: dx / length,
            sin: -dy / length,
            scale,
            height_px: height,
            origin: (x0, y0),
            slope: dy / dx,
            page_height_pt,
        })
    }

    /// The text matrix's first four operands `[a b c d]`: a rotation that
    /// makes the text follow the baseline (the identity for a level one).
    #[must_use]
    pub fn matrix(&self) -> [f64; 4] {
        [self.cos, self.sin, -self.sin, self.cos]
    }

    /// Place a run that starts at pixel column `left` and whose advance ends
    /// at pixel column `right`, made of `glyphs` glyphs. `None` when the
    /// extent is empty or not finite, or there are no glyphs.
    #[must_use]
    pub fn run(&self, left: f64, right: f64, glyphs: usize) -> Option<Run> {
        let glyphs = f64::from(u32::try_from(glyphs).ok()?);
        if !(left.is_finite() && right.is_finite() && right > left && glyphs >= 1.0) {
            return None;
        }
        // The foot of the text box at column `left`, in points, then raised
        // along the line's normal: half the unused height (the em box is
        // centred on the text box), then the descent, to the PDF baseline.
        let box_bottom_px = self.origin.1 + self.slope * (left - self.origin.0);
        let raise = (1.0 - BOX_FILL) / 2.0 * self.height_px * self.scale
            - f64::from(DESCENT) / 1000.0 * self.font_size;
        let x = left * self.scale - raise * self.sin;
        let y = self.page_height_pt - box_bottom_px * self.scale + raise * self.cos;
        // Length along the baseline of the horizontal extent `left..right`.
        let length = (right - left) * self.scale / self.cos;
        let natural_advance = glyphs * f64::from(ADVANCE) / 1000.0 * self.font_size;
        let h_scale = 100.0 * length / natural_advance;
        [x, y, h_scale]
            .iter()
            .all(|v| v.is_finite())
            .then_some(Run { x, y, h_scale })
    }

    /// The pixel columns `(from, to)` of the space between two consecutive
    /// words whose horizontal extents `(left, right)` are `prev` and `next`:
    /// the gap between the boxes itself, on the right of `prev` for the usual
    /// left-to-right line, on its left when the next word lies wholly to the
    /// left (a right-to-left line). A gap narrower than [`MIN_SPACE_EM`] of
    /// the text height, as when the boxes touch or overlap, is widened to that
    /// (from the edge of the box it follows in reading direction, `prev`'s
    /// right edge for left to right, `next`'s right edge for right to left, and
    /// `prev`'s right edge when the boxes overlap).
    #[must_use]
    pub fn space_extent(&self, prev: (f64, f64), next: (f64, f64)) -> (f64, f64) {
        let least = MIN_SPACE_EM * self.height_px;
        let (from, to) = if next.0 >= prev.1 {
            (prev.1, next.0)
        } else if next.1 <= prev.0 {
            (next.1, prev.0)
        } else {
            (prev.1, prev.1)
        };
        (from, to.max(from + least))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    fn level(x0: f64, x1: f64, y: f64) -> Baseline {
        Baseline {
            start: (x0, y),
            end: (x1, y),
        }
    }

    #[test]
    fn page_size_is_pixels_times_72_over_dpi() {
        let (w, h) = page_size(2550, 3300, 300.0);
        assert!(close(w, 612.0) && close(h, 792.0), "{w} x {h}");
        let (w, h) = page_size(1275, 1650, 150.0);
        assert!(close(w, 612.0) && close(h, 792.0), "{w} x {h}");
        let (w, h) = page_size(1000, 500, 72.0);
        assert!(close(w, 1000.0) && close(h, 500.0), "{w} x {h}");
        // A4 at 300 dpi: 2480 x 3508 px = 595.2 x 841.92 pt.
        let (w, h) = page_size(2480, 3508, 300.0);
        assert!(close(w, 595.2) && close(h, 841.92), "{w} x {h}");
    }

    #[test]
    fn words_of_a_line_share_one_size_and_one_baseline_and_fill_their_boxes() {
        // 300 dpi => 0.24 pt/px, letter page 792 pt tall. Baseline y = 650 px
        // from x = 300 to 900, text height 50 px:
        //   text height = 50 * 0.24            = 12
        //   font size   = 0.75 * 12            = 9
        //   box bottom  = 792 - 650 * 0.24     = 636
        //   PDF baseline= 636 + (12 - 9) / 2 + 0.2 * 9 = 636 + 1.5 + 1.8
        //               = 639.3
        // "Hello" (5 glyphs) over px 300..600: x = 72; advance 5 * 0.5 * 9 =
        //   22.5 pt, box 72 pt => Tz 320.
        // "worl" (4 glyphs) over px 620..900: x = 148.8; box 67.2 pt, natural
        //   18 pt => Tz 373.333.
        let f = LineFrame::new(level(300.0, 900.0, 650.0), 50.0, 300.0, 792.0).unwrap();
        assert!(close(f.font_size, 9.0), "{f:?}");
        assert_eq!(f.matrix(), [1.0, 0.0, -0.0, 1.0]);
        let a = f.run(300.0, 600.0, 5).unwrap();
        assert!(close(a.x, 72.0) && close(a.y, 639.3), "{a:?}");
        assert!(close(a.h_scale, 320.0), "{a:?}");
        let b = f.run(620.0, 900.0, 4).unwrap();
        assert!(close(b.x, 148.8) && close(b.y, 639.3), "{b:?}");
        assert!(close(b.h_scale, 373.333_333), "{b:?}");
        assert!(close(a.y, b.y), "one baseline");
    }

    #[test]
    fn the_end_of_a_run_is_its_right_edge() {
        // Natural advance * Tz / 100 = box width, whatever the glyph count.
        let f = LineFrame::new(level(0.0, 1000.0, 100.0), 40.0, 144.0, 500.0).unwrap();
        for glyphs in [1_usize, 3, 12] {
            let r = f.run(123.0, 456.5, glyphs).unwrap();
            let glyphs = f64::from(u32::try_from(glyphs).unwrap());
            let advance = glyphs * 0.5 * f.font_size * r.h_scale / 100.0;
            assert!(close(advance, (456.5 - 123.0) * 0.5), "{glyphs}: {r:?}");
            assert!(close(r.x, 123.0 * 0.5), "{r:?}");
        }
    }

    #[test]
    fn a_normal_gap_is_a_space_spanning_the_gap() {
        // Same frame as above. "Hello" ends at 600, the next word starts at
        // 620: the space is one glyph over px 600..620 = 4.8 pt against a
        // natural 4.5 pt => Tz 106.667, starting at x = 144.
        let f = LineFrame::new(level(300.0, 900.0, 650.0), 50.0, 300.0, 792.0).unwrap();
        let (l, r) = f.space_extent((300.0, 600.0), (620.0, 900.0));
        assert_eq!((l, r), (600.0, 620.0));
        let s = f.run(l, r, 1).unwrap();
        assert!(close(s.x, 144.0) && close(s.y, 639.3), "{s:?}");
        assert!(close(s.h_scale, 106.666_667), "{s:?}");
    }

    #[test]
    fn a_zero_or_negative_gap_gets_a_small_positive_space() {
        // Minimum width = 0.05 * text height 50 px = 2.5 px, starting at the
        // end of the first word: 0.6 pt against a natural 4.5 pt => Tz 13.333.
        let f = LineFrame::new(level(300.0, 900.0, 650.0), 50.0, 300.0, 792.0).unwrap();
        // The next word touches (600), overlaps a little (590) and overlaps
        // almost entirely (320..620).
        for next in [(600.0, 900.0), (590.0, 900.0), (320.0, 620.0)] {
            let (l, r) = f.space_extent((300.0, 600.0), next);
            assert_eq!((l, r), (600.0, 602.5), "next word at {next:?}");
            let s = f.run(l, r, 1).unwrap();
            assert!(close(s.h_scale, 13.333_333) && s.h_scale > 0.0, "{s:?}");
        }
    }

    #[test]
    fn in_a_right_to_left_line_the_space_is_the_gap_on_the_left_of_the_previous_word() {
        // Reading order runs right to left: the first word is at px 700..900
        // and the next at 300..640, so the space is the 60 px gap 640..700 =
        // 14.4 pt against a natural 4.5 pt => Tz 320, starting at x = 153.6.
        let f = LineFrame::new(level(300.0, 900.0, 650.0), 50.0, 300.0, 792.0).unwrap();
        let (l, r) = f.space_extent((700.0, 900.0), (300.0, 640.0));
        assert_eq!((l, r), (640.0, 700.0));
        let s = f.run(l, r, 1).unwrap();
        assert!(close(s.x, 153.6) && close(s.h_scale, 320.0), "{s:?}");
        // Touching boxes get the minimum width, from the next word's edge.
        assert_eq!(
            f.space_extent((700.0, 900.0), (300.0, 700.0)),
            (700.0, 702.5)
        );
    }

    #[test]
    fn a_skewed_baseline_rotates_the_text_matrix_and_the_origin_follows_it() {
        // 72 dpi (1 pt/px), page 500 pt tall. Baseline from (0, 100) to
        // (1000, 200): slope 0.1, so cos = 1/sqrt(1.01) = 0.9950372,
        // sin (y up) = -0.0995037. Text height 40, font size 0.75 * 40 = 30.
        //   word at px 100..300: baseline y at x = 100 is 110 => PDF y 390;
        //   raised (40 - 30) / 2 + 0.2 * 30 = 11 pt along the normal
        //   (-sin, cos) = (0.0995037, 0.9950372):
        //   origin = (100 + 1.0945, 390 + 10.9454) = (101.09454, 400.94541).
        //   run length = 200 * sqrt(1.01) = 200.9975 pt; natural (2 glyphs) =
        //   30 pt => Tz 669.9917.
        let falling = Baseline {
            start: (0.0, 100.0),
            end: (1000.0, 200.0),
        };
        let frame = LineFrame::new(falling, 40.0, 72.0, 500.0).unwrap();
        let matrix = frame.matrix();
        assert!(close(matrix[0], 0.995_037_19), "{matrix:?}");
        assert!(close(matrix[1], -0.099_503_72), "{matrix:?}");
        assert!(close(matrix[2], 0.099_503_72), "{matrix:?}");
        assert!(close(matrix[3], 0.995_037_19), "{matrix:?}");
        let run = frame.run(100.0, 300.0, 2).unwrap();
        assert!((run.x - 101.094_54).abs() < 1e-4, "{run:?}");
        assert!((run.y - 400.945_41).abs() < 1e-4, "{run:?}");
        assert!((run.h_scale - 669.9917).abs() < 1e-3, "{run:?}");
        // A rising baseline mirrors the sign of the sine.
        let rising = Baseline {
            start: (0.0, 200.0),
            end: (1000.0, 100.0),
        };
        let frame = LineFrame::new(rising, 40.0, 72.0, 500.0).unwrap();
        assert!(
            close(frame.matrix()[1], 0.099_503_72),
            "{:?}",
            frame.matrix()
        );
    }

    #[test]
    fn unusable_frames_and_runs_are_none() {
        let ok = level(0.0, 100.0, 50.0);
        assert!(LineFrame::new(ok, 10.0, 300.0, 792.0).is_some());
        assert!(LineFrame::new(ok, 0.0, 300.0, 792.0).is_none(), "no height");
        assert!(LineFrame::new(ok, -4.0, 300.0, 792.0).is_none());
        assert!(LineFrame::new(ok, f64::NAN, 300.0, 792.0).is_none());
        assert!(LineFrame::new(ok, 10.0, 0.0, 792.0).is_none(), "zero dpi");
        assert!(LineFrame::new(ok, 10.0, 300.0, f64::NAN).is_none());
        let nan = Baseline {
            start: (0.0, f64::NAN),
            end: (100.0, 50.0),
        };
        assert!(LineFrame::new(nan, 10.0, 300.0, 792.0).is_none());
        let backwards = Baseline {
            start: (100.0, 50.0),
            end: (0.0, 50.0),
        };
        assert!(LineFrame::new(backwards, 10.0, 300.0, 792.0).is_none());
        let point = Baseline {
            start: (5.0, 5.0),
            end: (5.0, 5.0),
        };
        assert!(LineFrame::new(point, 10.0, 300.0, 792.0).is_none());
        let steep = Baseline {
            start: (0.0, 0.0),
            end: (10.0, 100.0),
        };
        assert!(LineFrame::new(steep, 10.0, 300.0, 792.0).is_none());
        let f = LineFrame::new(ok, 10.0, 300.0, 792.0).unwrap();
        assert!(f.run(10.0, 10.0, 1).is_none(), "empty extent");
        assert!(f.run(20.0, 10.0, 1).is_none(), "negative extent");
        assert!(f.run(10.0, 20.0, 0).is_none(), "no glyphs");
        assert!(f.run(f64::NAN, 20.0, 1).is_none());
        assert!(f.run(10.0, f64::INFINITY, 1).is_none());
    }
}
