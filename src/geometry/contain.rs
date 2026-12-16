//! Contain everything the faces show (or the frame) in the page, check
//! what is left outside, and the analysis mask.

// Pixel counts and coordinates (at most `MAX_OUTPUT_SIDE` squared) are
// exact in f64; coordinates have the formulas' short names.
#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

use super::observe::{self, Extents, Pixels, Seen};
use super::{
    Affine, CHECK_WINDOW_COUNT, CHECK_WINDOW_PX, Container, FacePlan, GeometryError,
    MAX_OUTPUT_SIDE, MIN_SCALE, MM_PER_INCH, PAPER_BRIGHT, SIZE_TOLERANCE_MM, SheetPlan,
    StandardSize, fingerprint, whole,
};
use crate::imageio::RgbaImage;

/// The extent of a set of points turned by the paper's angle (in the
/// paper's axes: `u` across, `v` along the feed).
struct Turned {
    cos: f64,
    sin: f64,
    u: (f64, f64),
    v: (f64, f64),
}

impl Turned {
    fn new(degrees: f64) -> Self {
        let (sin, cos) = degrees.to_radians().sin_cos();
        Self {
            cos,
            sin,
            u: (f64::INFINITY, f64::NEG_INFINITY),
            v: (f64::INFINITY, f64::NEG_INFINITY),
        }
    }

    fn add(&mut self, x: f64, y: f64) {
        let (u, v) = (self.cos * x + self.sin * y, -self.sin * x + self.cos * y);
        self.u = (self.u.0.min(u), self.u.1.max(u));
        self.v = (self.v.0.min(v), self.v.1.max(v));
    }

    fn is_empty(&self) -> bool {
        self.u.0 > self.u.1
    }

    /// Width and height of the extent.
    fn extent(&self) -> (f64, f64) {
        (self.u.1 - self.u.0, self.v.1 - self.v.0)
    }

    /// Everything one face shows, in the front's frame (`back`: mirrored):
    /// for each row outside the padding, the outer corners of its first
    /// and last pixel that is neither positively backing nor a transition
    /// pixel. Their convex hull holds every such pixel of the face,
    /// whatever lies between.
    fn add_content(&mut self, seen: &Seen, back: bool) {
        let w = f64::from(seen.w);
        let x = |v: f64| if back { w - v } else { v };
        let e = &seen.bare;
        let rows = (seen.h - seen.padding) as usize;
        for (y, (&lead, &trail)) in e.lead.iter().zip(&e.trail).take(rows).enumerate() {
            if lead == seen.w {
                continue;
            }
            let (xl, xr) = (x(f64::from(lead)), x(w - f64::from(trail)));
            let y = y as f64;
            for yy in [y, y + 1.0] {
                self.add(xl, yy);
                self.add(xr, yy);
            }
        }
    }

    /// The whole frame (the same corners mirrored or not).
    fn add_frame(&mut self, w: u32, h: u32) {
        let (w, h) = (f64::from(w), f64::from(h));
        for (x, y) in [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)] {
            self.add(x, y);
        }
    }
}

/// `x -> width - x`.
fn mirror(width: f64) -> Affine {
    Affine {
        a: -1.0,
        tx: width,
        ..Affine::IDENTITY
    }
}

/// A containment: the page size, the scale and each face's map.
struct Placement {
    size: (u32, u32),
    scale: f64,
    front: Affine,
    back: Affine,
}

/// The smallest uniform reduction (never an enlargement) and the shift
/// that put the extent of `t` inside a page of `size`, centred; the back's
/// map is the front's through the mirrored frame and page.
fn place(t: &Turned, size: (u32, u32), frame_width: u32) -> Placement {
    let (pw, ph) = (f64::from(size.0), f64::from(size.1));
    let (ew, eh) = t.extent();
    let s = 1.0_f64.min(pw / ew).min(ph / eh);
    let (uc, vc) = (f64::midpoint(t.u.0, t.u.1), f64::midpoint(t.v.0, t.v.1));
    let front = Affine {
        a: s * t.cos,
        b: -s * t.sin,
        c: s * t.sin,
        d: s * t.cos,
        tx: 0.5 * pw - s * uc,
        ty: 0.5 * ph - s * vc,
    };
    let back = mirror(f64::from(frame_width))
        .then(&front)
        .then(&mirror(pw));
    Placement {
        size,
        scale: s,
        front,
        back,
    }
}

/// The standard size within [`SIZE_TOLERANCE_MM`] of the measured width
/// and length on both axes, the nearest if several.
fn classify((ew, eh): (f64, f64), dpi: f64) -> Option<StandardSize> {
    let tol = SIZE_TOLERANCE_MM * dpi / MM_PER_INCH;
    StandardSize::ALL
        .into_iter()
        .map(|s| {
            let (pw, ph) = s.pixels(dpi);
            (
                s,
                (ew - f64::from(pw)).abs().max((eh - f64::from(ph)).abs()),
            )
        })
        .filter(|&(_, d)| d <= tol)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(s, _)| s)
}

/// What of a face's frame lands outside its page (pixel centres), apart
/// from the scanner's padding and the transition into it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outside {
    /// Frame pixels outside the page.
    pub pixels: u64,
    /// Of those, paper-bright.
    pub paper_bright: u64,
    /// Of those, not positively backing.
    pub not_backing: u64,
    /// The most of those in any stretch of [`CHECK_WINDOW_PX`] (at 300
    /// dpi) along one page border.
    pub window: u64,
}

impl Outside {
    /// Whether this passes the check: no paper-bright pixel outside, and
    /// fewer than [`CHECK_WINDOW_COUNT`] pixels not backing in any stretch
    /// of a border.
    #[must_use]
    pub fn passes(&self) -> bool {
        self.paper_bright == 0 && self.window < CHECK_WINDOW_COUNT
    }

    /// Both faces' together: the sums, and the larger window.
    fn and(self, other: Option<Outside>) -> Outside {
        let o = other.unwrap_or_default();
        Outside {
            pixels: self.pixels + o.pixels,
            paper_bright: self.paper_bright + o.paper_bright,
            not_backing: self.not_backing + o.not_backing,
            window: self.window.max(o.window),
        }
    }
}

/// The columns `lo..hi` of a frame row of `w` pixels whose centres `x`
/// certainly satisfy `0 <= alpha x + beta <= len` (one pixel kept back at
/// each end for rounding; the caller tests the others exactly).
fn inside_columns(alpha: f64, beta: f64, len: f64, w: usize) -> (usize, usize) {
    let wf = w as f64;
    if alpha.abs() < 1e-12 {
        return if (0.0..=len).contains(&beta) {
            (0, w)
        } else {
            (0, 0)
        };
    }
    let (p, q) = ((0.0 - beta) / alpha, (len - beta) / alpha);
    let (p, q) = (p.min(q), p.max(q));
    let lo = ((p - 0.5).ceil() + 1.0).clamp(0.0, wf);
    let hi = ((q - 0.5).floor()).clamp(0.0, wf);
    // Whole numbers in 0..=w.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (lo, hi) = (lo as usize, hi as usize);
    if lo < hi { (lo, hi) } else { (0, 0) }
}

/// What of face `p` lands outside a page of `size` through `to_page`, `sc`
/// being the resolution over 300 dpi; `skip(x, y)` says which pixels are
/// the scanner's padding or the transition into it (not checked).
// Casts of pixel indices and positions, far inside the types.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(super) fn outside(
    p: &Pixels<'_>,
    to_page: &Affine,
    size: (u32, u32),
    sc: f64,
    skip: &dyn Fn(usize, usize) -> bool,
) -> Outside {
    let (w, h) = (p.w, p.h);
    let (pw, ph) = (f64::from(size.0), f64::from(size.1));
    // Non-backing pixels outside, by border (left, right, top, bottom) and
    // by whole page pixel along it.
    let along_len = |k: usize| if k < 2 { size.1 } else { size.0 } as usize + 1;
    let mut by_border: [Vec<u64>; 4] = std::array::from_fn(|k| vec![0; along_len(k)]);
    let mut out = Outside::default();
    for y in 0..h {
        let yc = y as f64 + 0.5;
        let (a, b) = (to_page.c * yc + to_page.tx, to_page.d * yc + to_page.ty);
        let (lo_u, hi_u) = inside_columns(to_page.a, a, pw, w);
        let (lo_v, hi_v) = inside_columns(to_page.b, b, ph, w);
        let (lo, hi) = (lo_u.max(lo_v), hi_u.min(hi_v));
        let (lo, hi) = if lo < hi { (lo, hi) } else { (0, 0) };
        for i in (0..lo).chain(hi..w) {
            let (u, v) = to_page.apply((i as f64 + 0.5, yc));
            let depths = [-u, u - pw, -v, v - ph];
            let (k, d) = depths
                .iter()
                .copied()
                .enumerate()
                .max_by(|p, q| p.1.total_cmp(&q.1))
                .unwrap_or((0, 0.0));
            if d <= 0.0 || skip(i, y) {
                continue;
            }
            out.pixels += 1;
            if p.luma(i, y) >= PAPER_BRIGHT {
                out.paper_bright += 1;
            }
            if !p.backing(i, y) {
                out.not_backing += 1;
                let along = if k < 2 { v } else { u };
                let n = by_border[k].len();
                by_border[k][(along.max(0.0) as usize).min(n - 1)] += 1;
            }
        }
    }
    let window = (CHECK_WINDOW_PX * sc).round().max(1.0) as usize;
    for counts in &by_border {
        // A sliding window: the sum over every run of `window` positions.
        let mut sum: u64 = 0;
        for (i, &c) in counts.iter().enumerate() {
            sum += c;
            if i >= window {
                sum -= counts[i - window];
            }
            out.window = out.window.max(sum);
        }
    }
    out
}

/// What a page pixel shows, for analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cover {
    /// No source pixel: fill.
    Unscanned,
    /// A source pixel positively backing on this face, where the other
    /// face (if any) is positively backing too.
    Backing,
    /// Any other source pixel (a transition pixel included).
    Scanned,
}

impl FacePlan {
    /// Whether `image` is the frame this face was planned from: its size
    /// and fingerprint, as [`super::render`] checks them.
    #[must_use]
    pub fn is_planned_from(&self, image: &RgbaImage) -> bool {
        fingerprint(image) == self.fingerprint
    }
}

/// The analysis mask of one face's page: the verified backing and the
/// unscanned pixels, through the face's map. Not applied to the picture.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceMask {
    /// This face's backing at the rows' ends.
    own: Extents,
    /// The other face's, in its own frame.
    other: Option<Extents>,
    frame: (u32, u32),
    size: (u32, u32),
    to_source: Affine,
}

impl FaceMask {
    /// The page's width and height.
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// The scanned columns of page row `v`, `start..end`: the pixels whose
    /// centres map inside the frame. The rest of the row is fill.
    #[must_use]
    pub fn span(&self, v: u32) -> (u32, u32) {
        span(&self.to_source, self.frame, self.size.0, v)
    }

    /// What page pixel `(u, v)` shows (fill outside the page).
    #[must_use]
    pub fn at(&self, u: u32, v: u32) -> Cover {
        if v >= self.size.1 {
            return Cover::Unscanned;
        }
        let (a, b) = self.span(v);
        if (a..b).contains(&u) {
            self.scanned_cover(u, v)
        } else {
            Cover::Unscanned
        }
    }

    /// [`FaceMask::at`] for a pixel inside its row's span.
    fn scanned_cover(&self, u: u32, v: u32) -> Cover {
        let (x, y) = self
            .to_source
            .apply((f64::from(u) + 0.5, f64::from(v) + 0.5));
        let (w, h) = self.frame;
        // Inside the frame (the span says so), clamped against rounding.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (i, j) = (
            (x.max(0.0) as u32).min(w - 1),
            (y.max(0.0) as u32).min(h - 1),
        );
        if self.backing_at(i, j) {
            Cover::Backing
        } else {
            Cover::Scanned
        }
    }

    /// Whether pixel `(x, y)` of this face's frame as scanned is verified
    /// backing: positively backing at its row's ends on this face, and so
    /// at the mirrored place on the other face (if any). `false` outside
    /// the frame.
    #[must_use]
    pub fn backing_at(&self, x: u32, y: u32) -> bool {
        let (w, h) = self.frame;
        if x >= w || y >= h {
            return false;
        }
        let j = y as usize;
        self.own.at_ends(x, j) && self.other.as_ref().is_none_or(|e| e.at_ends(w - 1 - x, j))
    }

    /// This face's verified backing ([`FaceMask::backing_at`]) as runs of
    /// frame pixels, `(row, first, end)`, row by row, each row's runs from
    /// left to right.
    #[must_use]
    pub fn backing_runs(&self) -> Vec<(u32, u32, u32)> {
        let (w, h) = self.frame;
        let rows = &self.own;
        let mut out = Vec::new();
        for y in 0..h {
            let j = y as usize;
            let (lead, trail) = (rows.lead[j], rows.trail[j]);
            // The row's own runs at its ends (one run if they meet).
            let (left, right) = if lead + trail >= w {
                ((0, w), (w, w))
            } else {
                ((0, lead), (w - trail, w))
            };
            let candidates = (left.0..left.1).chain(right.0..right.1);
            let mut run: Option<(u32, u32)> = None;
            for x in candidates {
                if !self.backing_at(x, y) {
                    continue;
                }
                run = match run {
                    Some((s, e)) if e == x => Some((s, x + 1)),
                    Some((s, e)) => {
                        out.push((y, s, e));
                        Some((x, x + 1))
                    }
                    None => Some((x, x + 1)),
                };
            }
            if let Some((s, e)) = run {
                out.push((y, s, e));
            }
        }
        out
    }

    /// Page pixels that show backing, and that are unscanned.
    #[must_use]
    pub fn counts(&self) -> (u64, u64) {
        let (mut backing, mut unscanned) = (0, 0);
        for v in 0..self.size.1 {
            let (a, b) = self.span(v);
            unscanned += u64::from(self.size.0 - (b - a));
            backing += (a..b)
                .filter(|&u| self.scanned_cover(u, v) == Cover::Backing)
                .count() as u64;
        }
        (backing, unscanned)
    }
}

/// The columns of page row `v` (of a page `width` wide) whose centres map
/// through `to_source` inside a frame of `frame` pixels: `first..end`.
pub(super) fn span(to_source: &Affine, frame: (u32, u32), width: u32, v: u32) -> (u32, u32) {
    let w = f64::from(width);
    let (x0, y0) = to_source.apply((0.0, f64::from(v) + 0.5));
    let (mut first, mut end) = (0.0_f64, w);
    for (start, rate, high) in [
        (x0, to_source.a, f64::from(frame.0)),
        (y0, to_source.b, f64::from(frame.1)),
    ] {
        // Column k's centre u = k + 1/2 maps to start + rate u; it is
        // scanned when 0 <= that < high.
        if rate.abs() < 1e-12 {
            if start < 0.0 || start >= high {
                end = first;
            }
        } else if rate > 0.0 {
            // u >= p and u < q: k >= ceil(p - 1/2), k < ceil(q - 1/2).
            let (p, q) = (-start / rate, (high - start) / rate);
            first = first.max((p - 0.5).ceil());
            end = end.min((q - 0.5).ceil());
        } else {
            // A falling rate turns the half-open bounds round: u > p and
            // u <= q, so k >= floor(p - 1/2) + 1 and k < floor(q - 1/2) + 1.
            let (p, q) = ((high - start) / rate, -start / rate);
            first = first.max((p - 0.5).floor() + 1.0);
            end = end.min((q - 0.5).floor() + 1.0);
        }
    }
    let a = first.clamp(0.0, w);
    let b = end.clamp(a, w);
    (whole(a), whole(b))
}

/// A page of `size` as an error if a side is over [`MAX_OUTPUT_SIDE`].
fn checked(size: (u32, u32)) -> Result<(u32, u32), GeometryError> {
    if size.0.max(size.1) > MAX_OUTPUT_SIDE {
        Err(GeometryError::BadOutput {
            width: size.0,
            height: size.1,
        })
    } else {
        Ok(size)
    }
}

/// [`super::plan_sheet`] after its argument checks.
pub(super) fn plan(
    front: &RgbaImage,
    back: Option<&RgbaImage>,
    dpi: f64,
    target: Option<StandardSize>,
) -> Result<SheetPlan, GeometryError> {
    let sc = dpi / 300.0;
    let (w, h) = (front.width(), front.height());
    let mut seen = (Seen::of(front, sc), back.map(|b| Seen::of(b, sc)));
    observe::settle_transitions(&mut seen.0, seen.1.as_mut(), sc);
    let angle = observe::sheet_angle(&seen.0, seen.1.as_ref(), sc);
    let mut content = Turned::new(angle);
    content.add_content(&seen.0, false);
    if let Some(b) = &seen.1 {
        content.add_content(b, true);
    }
    let mut frame = Turned::new(angle);
    frame.add_frame(w, h);
    if content.is_empty() {
        // Every pixel is backing or padding: keep the frame.
        content.add_frame(w, h);
    }
    let pixels = (
        Pixels::of(front).above(seen.0.padding),
        back.zip(seen.1.as_ref())
            .map(|(b, s)| Pixels::of(b).above(s.padding)),
    );
    let outsides = |p: &Placement| {
        let front_skip =
            |x, y| seen.0.padding_at(seen.1.as_ref(), x, y) || seen.0.transition_at(x, y);
        let out = outside(&pixels.0, &p.front, p.size, sc, &front_skip);
        let back_out = pixels.1.as_ref().zip(seen.1.as_ref()).map(|(px, b)| {
            let back_skip = |x, y| b.padding_at(Some(&seen.0), x, y) || b.transition_at(x, y);
            outside(px, &p.back, p.size, sc, &back_skip)
        });
        (out, back_out)
    };
    let class = target.or_else(|| {
        let (fw, fl) = seen.0.runs.size();
        let (bw, bl) = seen.1.as_ref().map_or((0.0, 0.0), |b| b.runs.size());
        classify((fw.max(bw), fl.max(bl)), dpi)
    });
    // A frame longer than the size by more than the tolerance holds more
    // than the sheet (a Letter sheet in a 14 in window): the natural page.
    let tol = SIZE_TOLERANCE_MM * dpi / MM_PER_INCH;
    let class = class.filter(|s| f64::from(h) <= f64::from(s.pixels(dpi).1) + tol);
    let mut refused = None;
    let mut chosen = None;
    if let Some(size) = class {
        let page = checked(size.pixels(dpi))?;
        let p = place(&content, page, w);
        if p.scale >= MIN_SCALE {
            let out = outsides(&p);
            if out.0.passes() && out.1.is_none_or(|o| o.passes()) {
                chosen = Some((Container::Paper, p, out));
            } else {
                refused = Some(out.0.and(out.1));
                let p = place(&frame, page, w);
                if p.scale >= MIN_SCALE {
                    let out = outsides(&p);
                    chosen = Some((Container::Frame, p, out));
                }
            }
        }
    }
    let (container, p, out) = if let Some(c) = chosen {
        c
    } else {
        let (ew, eh) = frame.extent();
        // Unturned, the extent is exactly the frame.
        let size = checked((whole(ew.ceil()), whole(eh.ceil())))?;
        let p = place(&frame, size, w);
        let out = outsides(&p);
        (Container::Natural, p, out)
    };
    let (front_seen, back_seen) = seen;
    let back_extents = back_seen.as_ref().map(|b| b.extents.clone());
    let face =
        |image: &RgbaImage, own: Seen, other: Option<Extents>, to_page: Affine, outside| FacePlan {
            paper_rgb: own.runs.paper_rgb(image),
            padding_rows: own.padding,
            transition_pixels: own.transition.count(),
            fingerprint: fingerprint(image),
            mask: FaceMask {
                own: own.extents,
                other,
                frame: (w, h),
                size: p.size,
                to_source: to_page.inverse(),
            },
            to_page,
            outside,
        };
    let front_extents = front_seen.extents.clone();
    Ok(SheetPlan {
        dpi,
        frame: (w, h),
        size: p.size,
        class: class.filter(|_| container != Container::Natural),
        angle,
        scale: p.scale,
        container,
        refused,
        front: face(front, front_seen, back_extents, p.front, out.0),
        back: back
            .zip(back_seen)
            .zip(out.1)
            .map(|((image, seen), o)| face(image, seen, Some(front_extents), p.back, o)),
    })
}
