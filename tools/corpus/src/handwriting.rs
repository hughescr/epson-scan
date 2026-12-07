//! Handwriting evidence of one rendered page, and the grade it supports.
//!
//! Evidence ([`analyse`]) comes from the page's pixels and Vision's recognised lines; it is counted
//! once, stored in the triage cache, and graded later by [`score`], so the grading can be tuned
//! without rendering again.
//!
//! What counts as handwriting here is ink that is neither print nor a picture:
//!
//! 1. Long runs of ink (rules, box edges, barcode bars, solid shapes) are taken out first, so a
//!    pen stroke over a form line still stands alone.
//! 2. Photo and dense graphic blocks (a large share of the block dark or mid-tone) are masked.
//! 3. What is left is split into connected pieces. A piece is *stroke-like* when it is long, thin,
//!    curved and winding (a pen's path); print glyphs are small, picture edges are fringes of
//!    removed shapes, rules are straight.
//! 4. Pieces outside recognised lines, and stroke-like pieces inside them, are grouped into
//!    clusters (words, scribbles, marks). A cluster is handwriting when a piece is stroke-like
//!    (`cursive`), or its separate marks sit off a common baseline (`irregular`), or it is in blue
//!    pen with several marks (`pen`).
//! 5. Inside recognised lines, a line whose marks sit off a common baseline is handwriting that
//!    Vision happened to read.
//!
//! The thresholds were set on synthetic strokes; see the README for what that means.

use serde::{Deserialize, Serialize};

use crate::cg::Raster;
use crate::ocr::{OcrLine, dark_from_paper, paper_level};

/// Bump when [`HwEvidence`] changes meaning; older records are computed again.
pub const EVIDENCE_VERSION: u32 = 1;

/// The grades a page can have, in the order of [`HwScore::scores`].
pub const GRADES: [&str; 3] = ["handwritten_page", "filled_form", "annotated"];
/// No handwriting.
pub const NONE: &str = "none";

/// A run of ink this share of the page width long, across or down, is a rule, edge or bar.
pub const RUN_FRAC: f64 = 0.035;
/// A stroke-like piece spans at least this share of the page width in one direction.
pub const EXTENT_FRAC: f64 = 0.025;
/// A pen stroke is at most this share of the page width thick.
pub const THICK_FRAC: f64 = 0.0065;
/// Path length over the piece's diagonal: a straight line is 1.
pub const TORTUOSITY_MIN: f64 = 1.05;
/// Spread across the piece's main direction over the stroke width: a straight line is under 0.5.
pub const WANDER_MIN: f64 = 1.5;
/// Ink over bounding-box area at most.
pub const FILL_MAX: f64 = 0.45;
/// A piece that is this share within 2 px of removed rules is a fringe, not a stroke.
pub const FRINGE_SHARE: f64 = 0.6;
/// Inside a recognised line a stroke-like piece is at least this many line heights wide.
pub const IN_LINE_WIDE: f64 = 1.6;
/// Marks off a common baseline by this much of their height (median) are irregular.
pub const BASELINE_MAD: f64 = 0.10;
/// ... and by at least this share of the page width (2.5 px on a 150 dpi letter page).
pub const BASELINE_MIN_PX_FRAC: f64 = 0.002;
/// Mean colour spread (largest minus smallest channel) of pen ink.
pub const PEN_CHROMA: f64 = 35.0;
/// A block this share dark or mid-tone, and not mostly text, is picture.
pub const DENSE_BLOCK: f64 = 0.5;
/// Cluster gaps bridged, as shares of the page width.
pub const GAP_X_FRAC: f64 = 0.008;
pub const GAP_Y_FRAC: f64 = 0.004;
/// Most a page's scores are cut for picture (a page 30% or more picture loses this share).
pub const PICTURE_DISCOUNT: f64 = 0.7;
/// Lines off their baseline count as handwriting evidence from this many ...
pub const HW_LINES_MIN: u16 = 3;
/// ... and when they are at least this share of the lines tested.
pub const HW_LINES_SHARE: f64 = 0.5;
/// Most clusters kept in a record (largest first).
pub const MAX_CLUSTERS: usize = 40;

/// One cluster of handwriting ink.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Cluster {
    /// x, y, width, height in pixels.
    pub b: [u16; 4],
    pub px: u32,
    /// Connected pieces in it.
    pub comps: u16,
    /// `cursive`, `irregular` or `pen`.
    pub why: String,
    /// Blue-pen colour (colour scans only).
    pub pen: bool,
    /// Near a field: on a form rule, inside a drawn box, or beside a label.
    pub field: bool,
}

/// What the pixels and the recognised lines of one page show of handwriting.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HwEvidence {
    pub v: u32,
    /// The page was analysed in colour.
    pub colour: bool,
    /// Dark pixels on the page.
    pub ink_px: u32,
    /// Ink taken out as long runs (rules, edges, bars, solid shapes).
    pub rect_px: u32,
    /// Ink in photo or dense graphic blocks.
    pub photo_px: u32,
    /// Share of the page area in photo or dense graphic blocks.
    pub graphic_share: f32,
    /// Remaining ink inside recognised lines, apart from stroke-like pieces.
    pub text_px: u32,
    /// Upright lines with enough marks to test for a baseline.
    pub lines_tested: u16,
    /// Of those, lines whose marks are off a common baseline.
    pub hw_lines: u16,
    pub hw_line_px: u32,
    /// Remaining ink outside recognised lines that is not handwriting (unrecognised print, specks).
    pub other_px: u32,
    pub other_clusters: u16,
    /// All handwriting clusters and their ink, whether or not stored below.
    pub cluster_n: u16,
    pub cluster_px: u32,
    /// Clusters near a field.
    pub field_n: u16,
    /// Handwriting clusters in blue pen.
    pub pen_n: u16,
    /// The largest clusters.
    pub clusters: Vec<Cluster>,
}

impl HwEvidence {
    /// Whether the lines off their baseline are evidence of handwriting: at least
    /// [`HW_LINES_MIN`] of them and [`HW_LINES_SHARE`] of the lines tested. Print read by Vision
    /// shows a baseline oddity on 5 to 30 per cent of its lines (about half the pages of a real
    /// scanned corpus have 2 or more), handwriting read line by line on most of them.
    pub fn lines_count(&self) -> bool {
        self.hw_lines >= HW_LINES_MIN && f64::from(self.hw_lines) >= HW_LINES_SHARE * f64::from(self.lines_tested)
    }
}

// ---- pixel helpers ----

/// `mask` grown by `rx` pixels across and `ry` down (a box dilation).
pub fn dilate(mask: &[u8], w: usize, h: usize, rx: usize, ry: usize) -> Vec<u8> {
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        let row = &mask[y * w..(y + 1) * w];
        let out = &mut tmp[y * w..(y + 1) * w];
        let mut last = usize::MAX;
        for x in 0..w {
            if row[x] != 0 {
                last = x;
            }
            if last != usize::MAX && x - last <= rx {
                out[x] = 1;
            }
        }
        let mut next = usize::MAX;
        for x in (0..w).rev() {
            if row[x] != 0 {
                next = x;
            }
            if next != usize::MAX && next - x <= rx {
                out[x] = 1;
            }
        }
    }
    let mut res = vec![0u8; w * h];
    let mut last = vec![usize::MAX; w];
    for y in 0..h {
        let (t, r) = (&tmp[y * w..(y + 1) * w], &mut res[y * w..(y + 1) * w]);
        for x in 0..w {
            if t[x] != 0 {
                last[x] = y;
            }
            if last[x] != usize::MAX && y - last[x] <= ry {
                r[x] = 1;
            }
        }
    }
    let mut next = vec![usize::MAX; w];
    for y in (0..h).rev() {
        let (t, r) = (&tmp[y * w..(y + 1) * w], &mut res[y * w..(y + 1) * w]);
        for x in 0..w {
            if t[x] != 0 {
                next[x] = y;
            }
            if next[x] != usize::MAX && next[x] - y <= ry {
                r[x] = 1;
            }
        }
    }
    res
}

fn find(parent: &mut [u32], mut a: u32) -> u32 {
    while parent[a as usize] != a {
        parent[a as usize] = parent[parent[a as usize] as usize];
        a = parent[a as usize];
    }
    a
}

/// Eight-connected labelling: a label per pixel (0 for none) numbered from 1, and the count.
pub fn label(mask: &[u8], w: usize, h: usize) -> (Vec<u32>, usize) {
    let mut lab = vec![0u32; w * h];
    let mut parent: Vec<u32> = vec![0];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if mask[i] == 0 {
                continue;
            }
            let mut near = [0u32; 4];
            let mut k = 0;
            if x > 0 && lab[i - 1] != 0 {
                near[k] = lab[i - 1];
                k += 1;
            }
            if y > 0 {
                if x > 0 && lab[i - w - 1] != 0 {
                    near[k] = lab[i - w - 1];
                    k += 1;
                }
                if lab[i - w] != 0 {
                    near[k] = lab[i - w];
                    k += 1;
                }
                if x + 1 < w && lab[i - w + 1] != 0 {
                    near[k] = lab[i - w + 1];
                    k += 1;
                }
            }
            if k == 0 {
                let id = parent.len() as u32;
                parent.push(id);
                lab[i] = id;
            } else {
                let mut root = find(&mut parent, near[0]);
                for &o in &near[1..k] {
                    let r = find(&mut parent, o);
                    if r < root {
                        parent[root as usize] = r;
                        root = r;
                    } else {
                        parent[r as usize] = root;
                    }
                }
                lab[i] = root;
            }
        }
    }
    let mut dense = vec![0u32; parent.len()];
    let mut count = 0usize;
    for l in &mut lab {
        if *l != 0 {
            let r = find(&mut parent, *l);
            if dense[r as usize] == 0 {
                count += 1;
                dense[r as usize] = count as u32;
            }
            *l = dense[r as usize];
        }
    }
    (lab, count)
}

/// Sum and sum of squares of a piece's pixel coordinates, bounding box and the like.
#[derive(Clone, Copy, Debug)]
struct Comp {
    area: u32,
    boundary: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    sx: f64,
    sy: f64,
    sxx: f64,
    syy: f64,
    sxy: f64,
    in_line: u32,
    near_rect: u32,
    line: u16,
    first: u32,
    chroma: u64,
    blue: i64,
}

impl Comp {
    fn new() -> Comp {
        Comp {
            area: 0,
            boundary: 0,
            x0: u32::MAX,
            y0: u32::MAX,
            x1: 0,
            y1: 0,
            sx: 0.0,
            sy: 0.0,
            sxx: 0.0,
            syy: 0.0,
            sxy: 0.0,
            in_line: 0,
            near_rect: 0,
            line: 0,
            first: u32::MAX,
            chroma: 0,
            blue: 0,
        }
    }

    fn width(&self) -> f64 {
        f64::from(self.x1 + 1 - self.x0)
    }

    fn height(&self) -> f64 {
        f64::from(self.y1 + 1 - self.y0)
    }

    /// Stroke width, path length, tortuosity, wander and fill.
    fn shape(&self) -> Shape {
        let area = f64::from(self.area.max(1));
        let thick = (2.0 * area / f64::from(self.boundary.max(1))).max(1.0);
        let (w, h) = (self.width(), self.height());
        let diag = w.hypot(h).max(1.0);
        let (mx, my) = (self.sx / area, self.sy / area);
        let (vx, vy, cxy) = (self.sxx / area - mx * mx, self.syy / area - my * my, self.sxy / area - mx * my);
        let minor = ((vx + vy) - ((vx - vy).powi(2) + 4.0 * cxy * cxy).sqrt()) / 2.0;
        Shape {
            extent: w.max(h),
            thick,
            tort: f64::from(self.boundary) / 2.0 / diag,
            wander: minor.max(0.0).sqrt() / thick,
            fill: area / (w * h).max(1.0),
        }
    }

    fn is_fringe(&self) -> bool {
        f64::from(self.near_rect) >= FRINGE_SHARE * f64::from(self.area)
    }

    fn centre(&self) -> (f64, f64) {
        let a = f64::from(self.area.max(1));
        (self.sx / a, self.sy / a)
    }
}

struct Shape {
    extent: f64,
    thick: f64,
    tort: f64,
    wander: f64,
    fill: f64,
}

/// Median of a slice (sorted in place); 0 when empty.
fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// How far marks sit off a common baseline: the median distance of their bottoms from a straight
/// line fitted to them (pixels), and the marks' median height. `None` with fewer than 5 marks.
/// Marks are (centre x, bottom, height).
pub fn baseline_spread(items: &[(f64, f64, f64)]) -> Option<(f64, f64)> {
    if items.len() < 5 {
        return None;
    }
    let med_h = median(&mut items.iter().map(|i| i.2).collect::<Vec<_>>());
    if med_h <= 0.0 {
        return None;
    }
    let fit = |pts: &[(f64, f64, f64)]| -> (f64, f64) {
        let n = pts.len() as f64;
        let (mx, my) = (pts.iter().map(|p| p.0).sum::<f64>() / n, pts.iter().map(|p| p.1).sum::<f64>() / n);
        let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
        let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
        let slope = if sxx > 1e-9 { sxy / sxx } else { 0.0 };
        (slope, my - slope * mx)
    };
    let mut pts: Vec<(f64, f64, f64)> = items.to_vec();
    let mut line = fit(&pts);
    for _ in 0..2 {
        let kept: Vec<(f64, f64, f64)> =
            items.iter().copied().filter(|p| (p.1 - (line.0 * p.0 + line.1)).abs() <= 0.3 * med_h).collect();
        if kept.len() < 4 {
            break;
        }
        pts = kept;
        line = fit(&pts);
    }
    let mut res: Vec<f64> = items.iter().map(|p| (p.1 - (line.0 * p.0 + line.1)).abs()).collect();
    Some((median(&mut res), med_h))
}

/// Whether the marks sit off a common baseline by `rel` of their height and at least `min_px`
/// pixels (quantisation moves small print by a pixel or two). `None` with too few marks.
pub fn off_baseline(items: &[(f64, f64, f64)], rel: f64, min_px: f64) -> Option<bool> {
    baseline_spread(items).map(|(mad, h)| mad >= (rel * h).max(min_px))
}

/// Fraction `v` of the way from `lo` (0) to `hi` (1), clamped.
pub fn sat(v: f64, lo: f64, hi: f64) -> f64 {
    ((v - lo) / (hi - lo)).clamp(0.0, 1.0)
}

/// Whether a ray from `from` in direction `dir` meets a marked pixel within `max` steps.
fn ray_hits(rect: &[u8], (w, h): (usize, usize), from: (usize, usize), (dx, dy): (isize, isize), max: usize) -> bool {
    let (mut cx, mut cy) = (from.0 as isize, from.1 as isize);
    for _ in 0..max {
        cx += dx;
        cy += dy;
        if cx < 0 || cy < 0 || cx >= w as isize || cy >= h as isize {
            return false;
        }
        if rect[cy as usize * w + cx as usize] != 0 {
            return true;
        }
    }
    false
}

/// A line that names a field: ends with a colon or holds a run of underscores.
pub fn is_label(text: &str) -> bool {
    let t = text.trim();
    t.ends_with(':') || t.contains("___")
}

#[derive(Default)]
struct ClusterAcc {
    px: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    comps: Vec<usize>,
    chroma: u64,
    blue: i64,
}

/// Evidence from a rendered page (`r`, gray or colour), the lines Vision recognised on it and the
/// horizontal rules triage found (row, first and last column).
pub fn analyse(r: &Raster, lines: &[OcrLine], rules: &[[u16; 3]]) -> HwEvidence {
    let (w, h) = (r.width as usize, r.height as usize);
    let mut ev = HwEvidence { v: EVIDENCE_VERSION, colour: !r.gray, ..HwEvidence::default() };
    let luma = r.luma();
    if w < 64 || h < 64 || luma.len() != w * h {
        return ev;
    }
    let wf = w as f64;
    let paper = paper_level(&luma);
    let t = dark_from_paper(paper);
    let mut ink: Vec<u8> = luma.iter().map(|&v| u8::from(v < t)).collect();
    ev.ink_px = ink.iter().map(|&v| u32::from(v)).sum();

    // Line map: which recognised line covers a pixel (the last one drawn wins).
    let mut lid = vec![0u16; w * h];
    for (li, l) in lines.iter().enumerate().take(60_000) {
        let [x, y, bw, bh] = l.b;
        let lh = f64::from(l.text_height().max(4.0));
        let (px, py) = ((lh * 0.4) as f32, (lh * 0.25) as f32);
        let x0 = (x - px).max(0.0) as usize;
        let y0 = (y - py).max(0.0) as usize;
        let x1 = ((x + bw + px).ceil() as usize).min(w);
        let y1 = ((y + bh + py).ceil() as usize).min(h);
        for yy in y0..y1 {
            lid[yy * w + x0.min(x1)..yy * w + x1].fill(li as u16 + 1);
        }
    }

    // Photo and dense graphic blocks.
    let bs = (w / 50).max(16);
    let (bw, bh) = (w.div_ceil(bs), h.div_ceil(bs));
    let mid_hi = (f64::from(paper) * 0.85) as u8;
    let mut tone = vec![0u32; bw * bh];
    let mut text = vec![0u32; bw * bh];
    for y in 0..h {
        let by = y / bs;
        for x in 0..w {
            let i = y * w + x;
            let b = by * bw + x / bs;
            tone[b] += u32::from(ink[i] != 0 || luma[i] < mid_hi);
            text[b] += u32::from(lid[i] != 0);
        }
    }
    let area_of = |bx: usize, by: usize| ((w - bx * bs).min(bs) * (h - by * bs).min(bs)) as f64;
    let dense: Vec<u8> = (0..bw * bh)
        .map(|b| {
            let a = area_of(b % bw, b / bw);
            u8::from(f64::from(tone[b]) >= DENSE_BLOCK * a && f64::from(text[b]) < 0.5 * a)
        })
        .collect();
    let mut kept = vec![0u8; bw * bh];
    let mut kept_area = 0.0;
    for b in 0..bw * bh {
        if dense[b] == 0 {
            continue;
        }
        let (bx, by) = (b % bw, b / bw);
        let mut n = 0;
        for dy in -1i64..=1 {
            for dx in -1i64..=1 {
                let (nx, ny) = (bx as i64 + dx, by as i64 + dy);
                if (dx, dy) != (0, 0) && nx >= 0 && ny >= 0 && nx < bw as i64 && ny < bh as i64 {
                    n += usize::from(dense[ny as usize * bw + nx as usize]);
                }
            }
        }
        if n >= 3 {
            kept[b] = 1;
            kept_area += area_of(bx, by);
        }
    }
    ev.graphic_share = (kept_area / (wf * h as f64)).min(1.0) as f32;
    if kept_area > 0.0 {
        let grown = dilate(&kept, bw, bh, 1, 1);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if ink[i] != 0 && grown[(y / bs) * bw + x / bs] != 0 {
                    ink[i] = 0;
                    ev.photo_px += 1;
                }
            }
        }
    }

    // Long runs: rules, box edges, bars, solid shapes.
    let run = ((wf * RUN_FRAC) as usize).max(24);
    let mut rect = vec![0u8; w * h];
    for y in 0..h {
        let row = &ink[y * w..(y + 1) * w];
        let mut x = 0;
        while x < w {
            if row[x] == 0 {
                x += 1;
                continue;
            }
            let s = x;
            while x < w && row[x] != 0 {
                x += 1;
            }
            if x - s >= run {
                rect[y * w + s..y * w + x].fill(1);
            }
        }
    }
    let mut cur = vec![0usize; w];
    for y in 0..=h {
        for x in 0..w {
            if y < h && ink[y * w + x] != 0 {
                cur[x] += 1;
            } else {
                if cur[x] >= run {
                    for k in 1..=cur[x] {
                        rect[(y - k) * w + x] = 1;
                    }
                }
                cur[x] = 0;
            }
        }
    }
    ev.rect_px = rect.iter().zip(&ink).map(|(&a, &b)| u32::from(a & b)).sum();
    let rect1 = dilate(&rect, w, h, 1, 1);
    let rect2 = dilate(&rect, w, h, 2, 2);
    let rest: Vec<u8> = ink.iter().zip(&rect1).map(|(&a, &b)| a & u8::from(b == 0)).collect();

    // Pieces and their shapes.
    let (lab, n_comps) = label(&rest, w, h);
    let mut comps = vec![Comp::new(); n_comps + 1];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let l = lab[i] as usize;
            if l == 0 {
                continue;
            }
            let c = &mut comps[l];
            c.area += 1;
            c.x0 = c.x0.min(x as u32);
            c.x1 = c.x1.max(x as u32);
            c.y0 = c.y0.min(y as u32);
            c.y1 = c.y1.max(y as u32);
            let (fx, fy) = (x as f64, y as f64);
            c.sx += fx;
            c.sy += fy;
            c.sxx += fx * fx;
            c.syy += fy * fy;
            c.sxy += fx * fy;
            if c.first == u32::MAX {
                c.first = i as u32;
            }
            let edge = x == 0
                || y == 0
                || x + 1 == w
                || y + 1 == h
                || rest[i - 1] == 0
                || rest[i + 1] == 0
                || rest[i - w] == 0
                || rest[i + w] == 0;
            c.boundary += u32::from(edge);
            if lid[i] != 0 {
                c.in_line += 1;
                c.line = lid[i];
            }
            c.near_rect += u32::from(rect2[i] != 0);
            if !r.gray {
                let p = &r.pixels[i * 4..i * 4 + 3];
                let (mx, mn) = (p[0].max(p[1]).max(p[2]), p[0].min(p[1]).min(p[2]));
                c.chroma += u64::from(mx - mn);
                c.blue += i64::from(p[2]) - i64::from(p[0]);
            }
        }
    }

    // Which pieces are candidates for handwriting.
    let emin = (wf * EXTENT_FRAC).max(16.0);
    let tmax = (wf * THICK_FRAC).max(8.0);
    let stroke_like = |c: &Comp| {
        let s = c.shape();
        s.extent >= emin && s.thick <= tmax && s.tort >= TORTUOSITY_MIN && s.wander >= WANDER_MIN && s.fill <= FILL_MAX
    };
    let line_h = |c: &Comp| lines.get(c.line as usize - 1).map_or(0.0, |l| f64::from(l.text_height()));
    let mut cand = vec![0u8; w * h];
    let mut is_cand = vec![false; n_comps + 1];
    let mut in_line = vec![false; n_comps + 1];
    for (k, c) in comps.iter().enumerate().skip(1) {
        in_line[k] = f64::from(c.in_line) >= 0.6 * f64::from(c.area);
        if c.area < 4 || c.is_fringe() {
            continue;
        }
        is_cand[k] =
            if in_line[k] { c.line > 0 && stroke_like(c) && c.width().max(c.height()) >= IN_LINE_WIDE * line_h(c) } else { true };
    }
    let mut text_px = 0u32;
    let mut line_marks: Vec<Vec<(f64, f64, f64)>> = vec![Vec::new(); lines.len()];
    let mut line_ink = vec![0u32; lines.len()];
    let mut line_chroma = vec![0u64; lines.len()];
    let mut line_blue = vec![0i64; lines.len()];
    for (k, c) in comps.iter().enumerate().skip(1) {
        if in_line[k] && !is_cand[k] && !c.is_fringe() && c.line > 0 {
            text_px += c.area;
            let li = c.line as usize - 1;
            line_ink[li] += c.area;
            line_chroma[li] += c.chroma;
            line_blue[li] += c.blue;
            if c.area >= 6 && li < line_marks.len() {
                line_marks[li].push((c.centre().0, f64::from(c.y1), c.height()));
            }
        }
    }
    ev.text_px = text_px;
    for i in 0..w * h {
        let l = lab[i] as usize;
        if l != 0 && is_cand[l] {
            cand[i] = 1;
        }
    }

    // Recognised lines whose marks are off a common baseline.
    let min_off = (wf * BASELINE_MIN_PX_FRAC).max(2.0);
    for (li, l) in lines.iter().enumerate() {
        let upright = l.a.abs() < 20.0 || l.a.abs() > 160.0;
        let lh = f64::from(l.text_height());
        let mut marks = std::mem::take(&mut line_marks[li]);
        marks.retain(|m| m.2 >= 0.35 * lh);
        if !upright || marks.len() < 5 {
            continue;
        }
        ev.lines_tested += 1;
        let n = line_ink[li].max(1) as f64;
        let bluish = !r.gray && line_chroma[li] as f64 / n >= PEN_CHROMA && line_blue[li] as f64 / n >= 20.0;
        let rel = if bluish { 0.6 * BASELINE_MAD } else { BASELINE_MAD };
        if off_baseline(&marks, rel, min_off).unwrap_or(false) {
            ev.hw_lines += 1;
            ev.hw_line_px += line_ink[li];
        }
    }

    // Clusters of candidate pieces.
    let gx = ((wf * GAP_X_FRAC) as usize).max(3);
    let gy = ((wf * GAP_Y_FRAC) as usize).max(2);
    let grown = dilate(&cand, w, h, gx, gy);
    let (clab, n_cl) = label(&grown, w, h);
    let mut acc: Vec<ClusterAcc> =
        (0..=n_cl).map(|_| ClusterAcc { x0: u32::MAX, y0: u32::MAX, ..ClusterAcc::default() }).collect();
    for (k, c) in comps.iter().enumerate().skip(1) {
        if !is_cand[k] {
            continue;
        }
        let cl = clab[c.first as usize] as usize;
        let a = &mut acc[cl];
        a.px += c.area;
        a.x0 = a.x0.min(c.x0);
        a.y0 = a.y0.min(c.y0);
        a.x1 = a.x1.max(c.x1);
        a.y1 = a.y1.max(c.y1);
        a.chroma += c.chroma;
        a.blue += c.blue;
        a.comps.push(k);
    }
    let rule_hit = |a: &ClusterAcc| {
        let (cx0, cx1) = (f64::from(a.x0), f64::from(a.x1 + 1));
        let ch = f64::from(a.y1 + 1 - a.y0).max(wf * 0.01);
        rules.iter().any(|ru| {
            let y = f64::from(ru[0]);
            let overlap = (cx1.min(f64::from(ru[2])) - cx0.max(f64::from(ru[1]))).max(0.0);
            overlap >= 0.3 * (cx1 - cx0) && y >= f64::from(a.y0) + 0.3 * ch && y <= f64::from(a.y1) + 0.8 * ch
        })
    };
    let label_hit = |a: &ClusterAcc| {
        let (cx0, cy0, cx1, cy1) = (f64::from(a.x0), f64::from(a.y0), f64::from(a.x1 + 1), f64::from(a.y1 + 1));
        lines.iter().any(|l| {
            if !is_label(&l.t) {
                return false;
            }
            let [lx, ly, lw, lhh] = l.b.map(f64::from);
            let lh = f64::from(l.text_height());
            let beside =
                cy1 >= ly - 0.5 * lh && cy0 <= ly + lhh + 0.5 * lh && cx0 >= lx + lw - 0.5 * lh && cx0 - (lx + lw) <= 0.35 * wf;
            let below = cy0 >= ly + lhh - 0.5 * lh && cy0 <= ly + lhh + 2.5 * lh && cx1 >= lx && cx0 <= lx + lw;
            beside || below
        })
    };
    let mut found: Vec<Cluster> = Vec::new();
    for a in acc.iter().skip(1) {
        if a.comps.is_empty() {
            continue;
        }
        let (bw_, bh_) = (f64::from(a.x1 + 1 - a.x0), f64::from(a.y1 + 1 - a.y0));
        let n = f64::from(a.px.max(1));
        let pen = !r.gray && a.chroma as f64 / n >= PEN_CHROMA && a.blue as f64 / n >= 20.0;
        let cursive = a.comps.iter().any(|&k| stroke_like(&comps[k]));
        let marks: Vec<(f64, f64, f64)> = a
            .comps
            .iter()
            .filter(|&&k| comps[k].area >= 6)
            .map(|&k| (comps[k].centre().0, f64::from(comps[k].y1), comps[k].height()))
            .collect();
        let max_h = marks.iter().map(|m| m.2).fold(0.0, f64::max);
        let marks: Vec<(f64, f64, f64)> = marks.into_iter().filter(|m| m.2 >= 0.35 * max_h).collect();
        let irregular = off_baseline(&marks, BASELINE_MAD, min_off).unwrap_or(false);
        let weak_pen = pen && a.comps.len() >= 3 && a.px >= 60;
        let why = if cursive {
            "cursive"
        } else if irregular {
            "irregular"
        } else if weak_pen {
            "pen"
        } else {
            ""
        };
        if why.is_empty() || bw_.max(bh_) < (wf * 0.02).max(12.0) {
            ev.other_clusters += 1;
            continue;
        }
        let centre = (((a.x0 + a.x1) as usize / 2).min(w - 1), ((a.y0 + a.y1) as usize / 2).min(h - 1));
        let reach = (wf * 0.1) as usize;
        let boxed = [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().all(|&dir| ray_hits(&rect, (w, h), centre, dir, reach));
        found.push(Cluster {
            b: [a.x0.min(65_535) as u16, a.y0.min(65_535) as u16, bw_.min(65_535.0) as u16, bh_.min(65_535.0) as u16],
            px: a.px,
            comps: a.comps.len().min(65_535) as u16,
            why: why.into(),
            pen,
            field: rule_hit(a) || label_hit(a) || boxed,
        });
    }
    // Ink that is neither print in a line nor handwriting: specks, fringe pieces, unrecognised print.
    let rest_px: u32 = comps.iter().skip(1).map(|c| c.area).sum();
    ev.other_px = rest_px.saturating_sub(ev.text_px + found.iter().map(|c| c.px).sum::<u32>());
    ev.cluster_n = found.len().min(65_535) as u16;
    ev.cluster_px = found.iter().map(|c| c.px).sum();
    ev.field_n = found.iter().filter(|c| c.field).count() as u16;
    ev.pen_n = found.iter().filter(|c| c.pen).count() as u16;
    found.sort_by(|a, b| b.px.cmp(&a.px).then(a.b.cmp(&b.b)));
    found.truncate(MAX_CLUSTERS);
    ev.clusters = found;
    ev
}

/// What the grading needs of a page besides its evidence.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScoreCtx {
    pub w: u32,
    pub h: u32,
    /// Horizontal rules on the page.
    pub rules: u32,
    /// Lines that name a field.
    pub labels: u32,
    /// Signature cues on the page (a signing phrase, a label, a short rule).
    pub sig_cue: bool,
}

/// A page's scores per grade, 0 to 1, and the grade they support.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HwScore {
    /// In the order of [`GRADES`].
    pub scores: [f64; 3],
    /// A [`GRADES`] name, or [`NONE`].
    pub grade: String,
    /// The ink is a bare signature: it grades as none (the page keeps its `signature` role).
    pub signature_only: bool,
    /// Handwriting ink over page area.
    pub mass: f64,
    /// Handwriting ink over handwriting plus print ink.
    pub ratio: f64,
    /// The page has evidence to grade.
    pub graded: bool,
}

impl HwScore {
    /// The score of the page's own grade (or the best one when it has none).
    pub fn best(&self) -> f64 {
        self.scores.iter().copied().fold(0.0, f64::max)
    }

    pub fn of(&self, grade: &str) -> f64 {
        GRADES.iter().position(|g| *g == grade).map_or(0.0, |i| self.scores[i])
    }
}

/// Score at which a grade is given.
pub const GRADE_MIN: f64 = 0.5;

/// Grade a page from its evidence.
pub fn score(ev: Option<&HwEvidence>, ctx: &ScoreCtx) -> HwScore {
    let Some(ev) = ev else { return HwScore { grade: NONE.into(), ..HwScore::default() } };
    let area = (f64::from(ctx.w) * f64::from(ctx.h)).max(1.0);
    // A few lines off their baseline are printed oddities: most of the lines must agree.
    let line_px = if ev.lines_count() { ev.hw_line_px } else { 0 };
    let hw_px = f64::from(ev.cluster_px) + f64::from(line_px);
    let print_px = f64::from(ev.text_px.saturating_sub(line_px));
    let mass = hw_px / area;
    let ratio = hw_px / (hw_px + print_px).max(1.0);
    let mut out = HwScore { mass, ratio, graded: true, grade: NONE.into(), ..HwScore::default() };

    // A bare signature: a few small clusters on a page with signature cues, and no handwritten lines.
    let sig_like = |c: &Cluster| {
        f64::from(c.b[2]) <= 0.45 * f64::from(ctx.w)
            && f64::from(c.b[3]) <= 0.08 * f64::from(ctx.h)
            && f64::from(c.px) <= 0.0025 * area
    };
    if ctx.sig_cue
        && !ev.lines_count()
        && (1..=4).contains(&ev.cluster_n)
        && ev.clusters.len() == usize::from(ev.cluster_n)
        && ev.clusters.iter().all(sig_like)
    {
        out.signature_only = true;
        return out;
    }

    let printed = sat(print_px / area, 0.002, 0.008);
    let any = sat(mass, 0.0003, 0.001);
    let hand = sat(ratio, 0.4, 0.75) * sat(mass, 0.0006, 0.003);
    let field_px: f64 = ev.clusters.iter().filter(|c| c.field).map(|c| f64::from(c.px)).sum();
    let all_px: f64 = ev.clusters.iter().map(|c| f64::from(c.px)).sum::<f64>().max(1.0);
    let structure = sat(f64::from(ctx.rules), 2.0, 6.0).max(sat(f64::from(ctx.labels), 2.0, 5.0));
    let form = structure * sat(field_px / all_px, 0.3, 0.7) * any * printed;
    let annotated = any * printed * (1.0 - hand) * (1.0 - form);
    // Ink on a page with a large picture is more likely the picture's edges than a pen.
    let picture = 1.0 - PICTURE_DISCOUNT * sat(f64::from(ev.graphic_share), 0.05, 0.30);
    out.scores = [hand * picture, form * picture, annotated * picture];
    out.grade = if hand >= GRADE_MIN {
        GRADES[0]
    } else if form >= GRADE_MIN {
        GRADES[1]
    } else if annotated >= GRADE_MIN {
        GRADES[2]
    } else {
        NONE
    }
    .into();
    out
}
