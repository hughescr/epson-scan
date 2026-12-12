//! Sanity checks of the clean pages: do the line boxes cover the ink?

use crate::page::Page;

pub struct InkCheck {
    pub ink_pixels: u64,
    /// Ink pixels outside every line box.
    pub outside: u64,
    /// Boxes that contain no ink at all.
    pub empty_boxes: usize,
}

/// Dark pixels (luma below 200) against the union of the line boxes. Rules and frames drawn
/// without text show up as `outside`; a mislocated box shows up as `empty_boxes` plus a large `outside`.
pub fn ink_in_boxes(page: &Page) -> InkCheck {
    let (w, h) = (page.w, page.h);
    let mut covered = vec![false; w * h];
    for b in &page.boxes {
        let (x0, x1) = (b.x0.clamp(0, w as i64) as usize, b.x1.clamp(0, w as i64) as usize);
        for y in b.y0.clamp(0, h as i64) as usize..b.y1.clamp(0, h as i64) as usize {
            covered[y * w + x0..y * w + x1].fill(true);
        }
    }
    let mut ink = 0u64;
    let mut outside = 0u64;
    let mut inside_per_box = vec![0u64; page.boxes.len()];
    for y in 0..h {
        let row = &page.rgb[y * w * 3..(y + 1) * w * 3];
        for (x, p) in row.chunks_exact(3).enumerate() {
            let l = 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
            if l < 200.0 {
                ink += 1;
                if !covered[y * w + x] {
                    outside += 1;
                }
            }
        }
    }
    for (i, b) in page.boxes.iter().enumerate() {
        let (x0, x1) = (b.x0.clamp(0, w as i64) as usize, b.x1.clamp(0, w as i64) as usize);
        for y in b.y0.clamp(0, h as i64) as usize..b.y1.clamp(0, h as i64) as usize {
            inside_per_box[i] += page.rgb[(y * w + x0) * 3..(y * w + x1) * 3]
                .chunks_exact(3)
                .filter(|p| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]) < 600)
                .count() as u64;
        }
    }
    InkCheck { ink_pixels: ink, outside, empty_boxes: inside_per_box.iter().filter(|&&n| n == 0).count() }
}
