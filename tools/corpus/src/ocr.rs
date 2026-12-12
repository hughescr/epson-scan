//! What triage keeps of one page: Vision's lines with their word boxes, and a few measurements of
//! the rendered pixels (dark share, a coarse ink grid, horizontal rules, handwriting evidence). Page features
//! ([`crate::features`]) are computed from this record, so they can be tuned without reading the
//! page again. The records live only in the private triage cache.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::cg::Raster;

/// One recognised line.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OcrLine {
    /// Vision's best reading.
    pub t: String,
    /// x, y, width, height in pixels of the rendered page, origin top-left.
    pub b: [f32; 4],
    /// Text angle in degrees: 0 for upright text, 90 for text running top to bottom.
    pub a: f32,
    /// One box per whitespace-separated word of `t`, x, y, width, height.
    pub w: Vec<[f32; 4]>,
}

impl OcrLine {
    pub fn words(&self) -> impl Iterator<Item = (&str, Option<&[f32; 4]>)> {
        self.t.split_whitespace().enumerate().map(|(i, s)| (s, self.w.get(i)))
    }

    /// Height of the text (the box side across the text direction).
    pub fn text_height(&self) -> f32 {
        if self.a.abs() > 45.0 && self.a.abs() < 135.0 { self.b[2] } else { self.b[3] }
    }

    pub fn centre_y(&self) -> f32 {
        self.b[1] + self.b[3] / 2.0
    }
}

/// A coarse grid of ink density over the page: square cells, `d` one hex byte (00 to ff, share of
/// dark pixels) per cell, row by row from the top.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InkGrid {
    pub cols: u16,
    pub rows: u16,
    /// Cell side in pixels.
    pub cell: u16,
    pub d: String,
}

impl InkGrid {
    pub fn values(&self) -> Vec<u8> {
        self.d
            .as_bytes()
            .chunks(2)
            .map(|c| std::str::from_utf8(c).ok().and_then(|s| u8::from_str_radix(s, 16).ok()).unwrap_or(0))
            .collect()
    }
}

/// One page as triage saw it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PageScan {
    /// Page number in the PDF, from 1.
    pub n: u32,
    /// Rendered size in pixels.
    pub w: u32,
    pub h: u32,
    pub lines: Vec<OcrLine>,
    /// Share of dark pixels inside a 3% margin.
    pub ink: f32,
    pub grid: InkGrid,
    /// Horizontal rules: row, first and last column, in pixels.
    pub rules: Vec<[u16; 3]>,
    /// Handwriting evidence from the page's pixels ([`crate::handwriting`]); added to a cache by a
    /// pass that does not run Vision again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hw: Option<crate::handwriting::HwEvidence>,
}

impl PageScan {
    pub fn text(&self) -> String {
        let mut s = String::new();
        for l in &self.lines {
            s.push_str(&l.t);
            s.push('\n');
        }
        s
    }

    pub fn word_count(&self) -> usize {
        self.lines.iter().map(|l| l.t.split_whitespace().count()).sum()
    }
}

/// Cells per page width of the ink grid.
pub const GRID_COLS: u32 = 40;

/// The paper's brightness: the 80th percentile of the luminance.
pub fn paper_level(luma: &[u8]) -> u8 {
    let mut hist = [0u64; 256];
    for &v in luma {
        hist[v as usize] += 1;
    }
    let target = luma.len() as u64 * 8 / 10;
    let mut acc = 0;
    for (i, &c) in hist.iter().enumerate() {
        acc += c;
        if acc >= target {
            return i as u8;
        }
    }
    255
}

/// The dark threshold for a given paper brightness: well under it, so a gray phone capture or a
/// tinted statement is not all ink.
pub fn dark_from_paper(paper: u8) -> u8 {
    ((u32::from(paper) * 55 / 100).clamp(40, 140)) as u8
}

fn dark_threshold(luma: &[u8]) -> u8 {
    dark_from_paper(paper_level(luma))
}

/// Dark share, ink grid and horizontal rules of a rendered page.
pub fn measure(r: &Raster) -> (f32, InkGrid, Vec<[u16; 3]>) {
    let luma = r.luma();
    let (w, h) = (r.width as usize, r.height as usize);
    if w == 0 || h == 0 || luma.len() != w * h {
        return (0.0, InkGrid::default(), Vec::new());
    }
    let t = dark_threshold(&luma);
    let dark = |x: usize, y: usize| luma[y * w + x] < t;

    let (mx, my) = (w * 3 / 100, h * 3 / 100);
    let mut n_dark = 0u64;
    let mut n_all = 0u64;
    for y in my..h - my {
        for x in mx..w - mx {
            n_all += 1;
            n_dark += u64::from(dark(x, y));
        }
    }
    let ink = if n_all > 0 { n_dark as f32 / n_all as f32 } else { 0.0 };

    let cell = (w as u32).div_ceil(GRID_COLS).max(1) as usize;
    let cols = w.div_ceil(cell);
    let rows = h.div_ceil(cell);
    let mut counts = vec![0u32; cols * rows];
    for y in 0..h {
        let row = &luma[y * w..(y + 1) * w];
        let cy = y / cell;
        for (x, &v) in row.iter().enumerate() {
            if v < t {
                counts[cy * cols + x / cell] += 1;
            }
        }
    }
    let mut d = String::with_capacity(cols * rows * 2);
    for (i, &c) in counts.iter().enumerate() {
        let (cx, cy) = (i % cols, i / cols);
        let cw = (w - cx * cell).min(cell);
        let ch = (h - cy * cell).min(cell);
        let v = (c as usize * 255 / (cw * ch).max(1)).min(255);
        let _ = write!(d, "{v:02x}");
    }
    let grid = InkGrid { cols: cols as u16, rows: rows as u16, cell: cell as u16, d };

    // Rules: rows whose longest dark run (gaps up to 2 px bridged) spans at least 8% of the width;
    // neighbouring rows with overlapping runs merge into one rule if it stays thin.
    let min_len = (w * 8 / 100).max(10);
    let mut cands: Vec<(usize, usize, usize)> = Vec::new();
    for y in my..h - my {
        let (mut best, mut start, mut gap, mut run_start) = ((0, 0), None::<usize>, 0, 0);
        for x in mx..w - mx {
            if dark(x, y) {
                if start.is_none() {
                    start = Some(x);
                    run_start = x;
                }
                gap = 0;
                if x + 1 - run_start > best.1 - best.0 {
                    best = (run_start, x + 1);
                }
            } else if start.is_some() {
                gap += 1;
                if gap > 2 {
                    start = None;
                }
            }
        }
        if best.1 - best.0 >= min_len {
            cands.push((y, best.0, best.1));
        }
    }
    let mut rules: Vec<[u16; 3]> = Vec::new();
    let mut i = 0;
    while i < cands.len() {
        let (y0, mut x0, mut x1) = cands[i];
        let mut j = i + 1;
        while j < cands.len() && cands[j].0 == cands[j - 1].0 + 1 && cands[j].1 < x1 && cands[j].2 > x0 {
            x0 = x0.min(cands[j].1);
            x1 = x1.max(cands[j].2);
            j += 1;
        }
        let thickness = j - i;
        if thickness <= 8 && rules.len() < 400 {
            rules.push([(y0 + thickness / 2).min(65_535) as u16, x0.min(65_535) as u16, x1.min(65_535) as u16]);
        }
        i = j;
    }
    (ink, grid, rules)
}

/// Vision's page as an [`OcrLine`] list.
pub fn lines_from_vision(page: &scand::vision::Page) -> Vec<OcrLine> {
    page.lines
        .iter()
        .map(|l| {
            let (p0, p1) = (l.corners[0], l.corners[1]);
            let a = (p1.y - p0.y).atan2(p1.x - p0.x).to_degrees() as f32;
            OcrLine {
                t: l.text.clone(),
                b: [l.bounds.x as f32, l.bounds.y as f32, l.bounds.width as f32, l.bounds.height as f32],
                a,
                w: l.words
                    .iter()
                    .map(|w| [w.bounds.x as f32, w.bounds.y as f32, w.bounds.width as f32, w.bounds.height as f32])
                    .collect(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(w: u32, h: u32) -> Raster {
        Raster { width: w, height: h, gray: true, pixels: vec![250; (w * h) as usize] }
    }

    #[test]
    fn a_blank_page_has_no_ink_and_no_rules() {
        let (ink, grid, rules) = measure(&page(400, 500));
        assert!(ink < 1e-6);
        assert_eq!(rules.len(), 0);
        assert_eq!(grid.cols, 40);
        assert!(grid.values().iter().all(|&v| v == 0));
    }

    #[test]
    fn a_signature_rule_is_found_once() {
        let mut r = page(1000, 1300);
        for y in 1000..1003 {
            for x in 100..400 {
                r.pixels[y * 1000 + x] = 10;
            }
        }
        let (ink, grid, rules) = measure(&r);
        assert!(ink > 0.0);
        assert_eq!(rules.len(), 1, "{rules:?}");
        assert_eq!((rules[0][1], rules[0][2]), (100, 400));
        assert!(grid.values().iter().any(|&v| v > 0));
    }
}
