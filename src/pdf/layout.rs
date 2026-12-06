//! Page size and word placement arithmetic.
//!
//! Image space has its origin at the top-left with y growing downwards, in
//! pixels. PDF user space has its origin at the bottom-left with y growing
//! upwards, in points (1/72 inch). A page is exactly the scanned image, so one
//! pixel is `72 / dpi` points.
//!
//! The invisible text for a word is laid out so that the viewer's selection
//! rectangle lands on the printed word. The glyphless font declares an em box
//! of [`ASCENT`] above and [`DESCENT`] below the baseline (summing to one em),
//! so a font size equal to the word box height makes the em box exactly as tall
//! as the word box, and the baseline sits `-DESCENT / 1000` of the font size
//! above the bottom edge of the box. Every glyph advances by [`ADVANCE`] / 1000
//! em; the horizontal scaling stretches that advance across the box width.

/// Ascent of the glyphless font, in 1/1000 em.
pub const ASCENT: i32 = 800;
/// Descent of the glyphless font (negative), in 1/1000 em.
pub const DESCENT: i32 = -200;
/// Advance width of every glyph of the glyphless font, in 1/1000 em.
pub const ADVANCE: i32 = 500;

/// Where and how to draw one word's invisible text run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement {
    /// Text origin (start of the baseline), x, in points.
    pub x: f64,
    /// Text origin, y, in points from the bottom of the page.
    pub y: f64,
    /// Font size in points.
    pub font_size: f64,
    /// Horizontal scaling in percent (the `Tz` operand).
    pub h_scale: f64,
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

/// Place a word whose box is `(x, y, width, height)` in image pixels (origin
/// top-left) and whose text encodes to `glyphs` glyphs, on a page
/// `page_height_pt` points tall. Returns `None` when the box cannot hold text
/// (non-finite, or a non-positive width or height) or `glyphs` is zero.
#[must_use]
pub fn place(
    word_box: (f64, f64, f64, f64),
    glyphs: usize,
    dpi: f64,
    page_height_pt: f64,
) -> Option<Placement> {
    let (x, y, width, height) = word_box;
    let glyphs = f64::from(u32::try_from(glyphs).ok()?);
    let scale = points_per_pixel(dpi);
    let all_finite = [x, y, width, height, scale, page_height_pt]
        .iter()
        .all(|v| v.is_finite());
    if !all_finite || glyphs < 1.0 || width <= 0.0 || height <= 0.0 || scale <= 0.0 {
        return None;
    }
    let font_size = height * scale;
    let bottom = page_height_pt - (y + height) * scale;
    let natural_advance = glyphs * f64::from(ADVANCE) / 1000.0 * font_size;
    Some(Placement {
        x: x * scale,
        y: bottom - f64::from(DESCENT) / 1000.0 * font_size,
        font_size,
        h_scale: 100.0 * (width * scale) / natural_advance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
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
    fn placement_flips_the_y_axis_and_scales_to_points() {
        // 300 dpi => 0.24 pt/px, letter page 792 pt tall.
        // Box x=300 y=600 w=600 h=50, "Hello" (5 glyphs):
        //   font size   = 50 * 0.24            = 12
        //   x           = 300 * 0.24           = 72
        //   box bottom  = 792 - (600+50)*0.24  = 636
        //   baseline    = 636 + 0.2 * 12       = 638.4
        //   natural adv = 5 * 0.5 * 12         = 30
        //   box width   = 600 * 0.24           = 144  => Tz = 480
        let p = place((300.0, 600.0, 600.0, 50.0), 5, 300.0, 792.0).unwrap();
        assert!(close(p.x, 72.0), "{p:?}");
        assert!(close(p.y, 638.4), "{p:?}");
        assert!(close(p.font_size, 12.0), "{p:?}");
        assert!(close(p.h_scale, 480.0), "{p:?}");
    }

    #[test]
    fn placement_at_72_dpi_is_one_to_one() {
        // 1 px = 1 pt, page 100 pt tall. Box x=10 y=20 w=30 h=10, "ab":
        //   font size 10, baseline = 100 - 30 + 2 = 72, natural adv = 10,
        //   box width 30 => Tz = 300.
        let p = place((10.0, 20.0, 30.0, 10.0), 2, 72.0, 100.0).unwrap();
        assert!(close(p.x, 10.0) && close(p.y, 72.0), "{p:?}");
        assert!(close(p.font_size, 10.0) && close(p.h_scale, 300.0), "{p:?}");
    }

    #[test]
    fn a_word_at_the_top_edge_sits_below_the_page_top() {
        // 150 dpi => 0.48 pt/px. Box x=100 y=0 w=50 h=100, one glyph:
        //   font size 48, width 24, bottom = 792 - 48 = 744,
        //   baseline = 744 + 9.6 = 753.6, natural adv = 24 => Tz = 100.
        let p = place((100.0, 0.0, 50.0, 100.0), 1, 150.0, 792.0).unwrap();
        assert!(close(p.x, 48.0) && close(p.y, 753.6), "{p:?}");
        assert!(close(p.font_size, 48.0) && close(p.h_scale, 100.0), "{p:?}");
    }

    #[test]
    fn fractional_boxes_are_kept() {
        let p = place((0.5, 0.5, 10.25, 4.5), 3, 72.0, 50.0).unwrap();
        assert!(close(p.x, 0.5) && close(p.font_size, 4.5), "{p:?}");
        // bottom = 50 - 5 = 45; baseline = 45 + 0.9 = 45.9
        assert!(close(p.y, 45.9), "{p:?}");
        // natural = 3 * 0.5 * 4.5 = 6.75; Tz = 100 * 10.25 / 6.75
        assert!(close(p.h_scale, 100.0 * 10.25 / 6.75), "{p:?}");
    }

    #[test]
    fn unplaceable_boxes_return_none() {
        let ok = (10.0, 10.0, 10.0, 10.0);
        assert!(place(ok, 1, 300.0, 792.0).is_some());
        assert!(place(ok, 0, 300.0, 792.0).is_none(), "no glyphs");
        assert!(place((10.0, 10.0, 0.0, 10.0), 1, 300.0, 792.0).is_none());
        assert!(place((10.0, 10.0, 10.0, 0.0), 1, 300.0, 792.0).is_none());
        assert!(place((10.0, 10.0, -5.0, 10.0), 1, 300.0, 792.0).is_none());
        assert!(place((f64::NAN, 10.0, 10.0, 10.0), 1, 300.0, 792.0).is_none());
        assert!(place((10.0, f64::INFINITY, 10.0, 10.0), 1, 300.0, 792.0).is_none());
        assert!(place((10.0, 10.0, 10.0, f64::NAN), 1, 300.0, 792.0).is_none());
        assert!(place(ok, 1, 0.0, 792.0).is_none(), "zero dpi");
    }
}
