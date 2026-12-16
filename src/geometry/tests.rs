// Synthetic frames: pixel coordinates and levels far inside every type.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::float_cmp,
    clippy::too_many_lines
)]

use super::contain::outside;
use super::observe::{Pixels, Seen};
use super::*;

/// The backing the ES-C320W shows: grey with its blue-green tint.
const BACKING: [u8; 3] = [100, 104, 104];
const PAPER: [u8; 3] = [232, 230, 226];

/// A rectangle in millimetres: left, top, width, height.
type Rect = (f64, f64, f64, f64);

/// A mark on the paper: a rectangle in paper millimetres as the front shows
/// it, and its grey level.
#[derive(Clone, Copy, Debug)]
struct Mark {
    rect: Rect,
    level: u8,
}

/// One synthetic face of a sheet.
#[derive(Clone, Debug)]
struct Sheet {
    dpi: f64,
    /// The frame in inches.
    frame_in: (f64, f64),
    /// The paper in millimetres.
    paper_mm: (f64, f64),
    /// The paper's top-left corner in the front's frame, millimetres.
    corner_mm: (f64, f64),
    /// The paper's rotation in the front's frame, degrees.
    tilt: f64,
    paper: [u8; 3],
    backing: [u8; 3],
    /// Noise standard deviation, grey levels.
    noise: f64,
    /// Pure white rows at the bottom of the frame.
    padding_bottom: u32,
    /// Marks on this face.
    marks: Vec<Mark>,
    /// Further pieces (of paper, or a dark scrap), unturned rectangles in
    /// the front's frame, millimetres (left, top, width, height), and their
    /// colour.
    pieces: Vec<(Rect, [u8; 3])>,
    /// This is the back: the front's frame mirrored left to right, then
    /// moved by this many pixels (`front = (width - x + dx, y + dy)`).
    back: Option<(f64, f64)>,
    seed: u64,
}

impl Sheet {
    /// A Letter sheet in a frame `frame_long` inches long at 150 dpi,
    /// tilted by `tilt` degrees, the middle of its leading edge at the
    /// frame's middle, 0.2 mm into the frame.
    fn letter(frame_long: f64, tilt: f64) -> Self {
        Self::of((215.9, 279.4), frame_long, tilt)
    }

    /// A sheet of `paper_mm` placed as [`Sheet::letter`].
    fn of(paper_mm: (f64, f64), frame_long: f64, tilt: f64) -> Self {
        let (s, c) = tilt.to_radians().sin_cos();
        let mid = (8.5 * MM_PER_INCH / 2.0, 0.2);
        let half = paper_mm.0 / 2.0;
        Self {
            dpi: 150.0,
            frame_in: (8.5, frame_long),
            paper_mm,
            corner_mm: (mid.0 - half * c, mid.1 - half * s),
            tilt,
            paper: PAPER,
            backing: BACKING,
            noise: 3.0,
            padding_bottom: 0,
            marks: Vec::new(),
            pieces: Vec::new(),
            back: None,
            seed: 0x2545_f491_4f6c_dd1d,
        }
    }

    /// The other face of this sheet, with its own marks, seen by a sensor
    /// offset by half a pixel across and two along (the real sensors' one
    /// and four at 300 dpi).
    fn back_face(&self, marks: Vec<Mark>) -> Self {
        Self {
            back: Some((0.5, -2.0)),
            marks,
            seed: self.seed ^ 0x9e37_79b9_7f4a_7c15,
            ..self.clone()
        }
    }

    fn per_mm(&self) -> f64 {
        self.dpi / MM_PER_INCH
    }

    fn frame_px(&self) -> (u32, u32) {
        (
            (self.frame_in.0 * self.dpi).round() as u32,
            (self.frame_in.1 * self.dpi).round() as u32,
        )
    }

    /// Frame point `(x, y)` (pixels, this face) in the front's frame,
    /// millimetres.
    fn front_mm(&self, x: f64, y: f64) -> (f64, f64) {
        let (x, y) = match self.back {
            Some((dx, dy)) => (f64::from(self.frame_px().0) - x + dx, y + dy),
            None => (x, y),
        };
        (x / self.per_mm(), y / self.per_mm())
    }

    /// The paper point `(p, q)` (mm) of frame point `(x, y)`.
    fn to_paper(&self, x: f64, y: f64) -> (f64, f64) {
        let (s, c) = self.tilt.to_radians().sin_cos();
        let (x, y) = self.front_mm(x, y);
        let (x, y) = (x - self.corner_mm.0, y - self.corner_mm.1);
        (c * x + s * y, -s * x + c * y)
    }

    /// The frame point (pixels, this face) of paper point `(p, q)` (mm).
    fn to_frame(&self, p: f64, q: f64) -> (f64, f64) {
        let (s, c) = self.tilt.to_radians().sin_cos();
        let k = self.per_mm();
        let (x, y) = (
            (self.corner_mm.0 + c * p - s * q) * k,
            (self.corner_mm.1 + s * p + c * q) * k,
        );
        match self.back {
            Some((dx, dy)) => (f64::from(self.frame_px().0) - (x - dx), y - dy),
            None => (x, y),
        }
    }

    /// How far paper point `(p, q)` lies outside the paper, mm.
    fn outside(&self, p: f64, q: f64) -> f64 {
        let (pw, ph) = self.paper_mm;
        (-p).max(p - pw).max(-q).max(q - ph)
    }

    fn render(&self) -> RgbaImage {
        let (fw, fh) = self.frame_px();
        let k = self.per_mm();
        let mut seed = self.seed;
        let mut noise = || {
            // Uniform, centred, of standard deviation 1.
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f64 / (1_u64 << 53) as f64 - 0.5) * 12.0_f64.sqrt()
        };
        let mut pixels = Vec::with_capacity(fw as usize * fh as usize * 4);
        for j in 0..fh {
            for i in 0..fw {
                if j >= fh - self.padding_bottom {
                    pixels.extend_from_slice(&[255, 255, 255, 255]);
                    continue;
                }
                let (x, y) = (f64::from(i) + 0.5, f64::from(j) + 0.5);
                let (p, q) = self.to_paper(x, y);
                let mut cover = (0.5 - self.outside(p, q) * k).clamp(0.0, 1.0);
                let (fx, fy) = self.front_mm(x, y);
                let mut paper = self.paper.map(f64::from);
                for &((l, t, w, h), colour) in &self.pieces {
                    if fx >= l && fx < l + w && fy >= t && fy < t + h {
                        cover = 1.0;
                        paper = colour.map(f64::from);
                    }
                }
                for m in &self.marks {
                    let (l, t, w, h) = m.rect;
                    if p >= l && p < l + w && q >= t && q < t + h {
                        paper = [f64::from(m.level); 3];
                    }
                }
                let n = self.noise * noise();
                for (p, b) in paper.iter().zip(self.backing) {
                    let v = cover * p + (1.0 - cover) * f64::from(b) + n;
                    pixels.push(v.round().clamp(0.0, 255.0) as u8);
                }
                pixels.push(255);
            }
        }
        RgbaImage::new(fw, fh, pixels).unwrap()
    }
}

/// Dots 1.5 mm square of level 40 just inside every edge of the paper
/// (0.3 mm in) at five places along it, and at each corner.
fn edge_marks(paper: (f64, f64)) -> Vec<Mark> {
    let (w, h) = paper;
    let d = 1.5;
    let mut marks = Vec::new();
    for k in 0..5 {
        let t = 0.1 + 0.2 * f64::from(k);
        for rect in [
            (0.3, t * h, d, d),
            (w - 0.3 - d, t * h, d, d),
            (t * w, 0.3, d, d),
            (t * w, h - 0.3 - d, d, d),
        ] {
            marks.push(Mark { rect, level: 40 });
        }
    }
    for (x, y) in [
        (0.3, 0.3),
        (w - 0.3 - d, 0.3),
        (0.3, h - 0.3 - d),
        (w - 0.3 - d, h - 0.3 - d),
    ] {
        marks.push(Mark {
            rect: (x, y, d, d),
            level: 40,
        });
    }
    marks
}

/// A front and back, rendered and planned.
struct Run {
    sheets: Vec<Sheet>,
    images: Vec<RgbaImage>,
    plan: SheetPlan,
}

fn run(front: Sheet, back: Option<Sheet>, target: Option<StandardSize>) -> Run {
    let sheets: Vec<Sheet> = std::iter::once(front).chain(back).collect();
    let images: Vec<RgbaImage> = sheets.iter().map(Sheet::render).collect();
    let plan = plan_sheet(&images[0], images.get(1), sheets[0].dpi, target).unwrap();
    Run {
        sheets,
        images,
        plan,
    }
}

/// Both faces of `front`, the back with `back_marks`.
fn pair(front: Sheet, back_marks: Vec<Mark>) -> Run {
    let back = front.back_face(back_marks);
    run(front, Some(back), None)
}

fn faces(r: &Run) -> Vec<(Face, &Sheet, &RgbaImage, &FacePlan)> {
    let mut out = vec![(Face::Front, &r.sheets[0], &r.images[0], &r.plan.front)];
    if let Some(b) = &r.plan.back {
        out.push((Face::Back, &r.sheets[1], &r.images[1], b));
    }
    out
}

/// The luma of a pixel (Rec. 601, as the module's).
fn lum(p: &[u8]) -> u8 {
    ((77 * u32::from(p[0]) + 150 * u32::from(p[1]) + 29 * u32::from(p[2]) + 128) >> 8) as u8
}

/// Rule B restated: the rows at the end of `image` (at most
/// [`PADDING_ROWS`] at 300 dpi) every pixel of which is at least
/// [`PADDING_LUMA`].
fn padding_of(image: &RgbaImage, dpi: f64) -> usize {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let px = image.pixels();
    let most = (PADDING_ROWS * dpi / 300.0).round() as usize;
    (0..h)
        .rev()
        .take(most)
        .take_while(|&y| (0..w).all(|x| lum(&px[(y * w + x) * 4..]) >= PADDING_LUMA))
        .count()
}

/// Rule C restated: pixel `(x, y)` has the backing's colour (brightness 28
/// to 187, blue within -9 to +12 of green) and a 3 x 3 brightness range
/// (clipped by the frame and by the padding, which starts at row `rows`)
/// of at most [`BACKING_SMOOTH`] if red is 2 to 22 under green, or of at
/// most [`FAINT_TINT_SMOOTH`] if red is from 1 under to 2 over green at
/// brightness 80 to 140.
fn is_backing(image: &RgbaImage, rows: usize, x: usize, y: usize) -> bool {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let px = image.pixels();
    let at = |x: usize, y: usize| &px[(y * w + x) * 4..(y * w + x) * 4 + 3];
    let p = at(x, y);
    let l = lum(p);
    let (rg, bg) = (
        i32::from(p[0]) - i32::from(p[1]),
        i32::from(p[2]) - i32::from(p[1]),
    );
    if !((28..PAPER_BRIGHT).contains(&l) && (-9..=12).contains(&bg)) {
        return false;
    }
    let most = if (-22..=-2).contains(&rg) {
        BACKING_SMOOTH
    } else if (-1..=2).contains(&rg) && (80..=140).contains(&l) {
        FAINT_TINT_SMOOTH
    } else {
        return false;
    };
    let last = if y < rows { rows } else { h } - 1;
    let mut range = (l, l);
    for j in y.saturating_sub(1)..=(y + 1).min(last) {
        for i in x.saturating_sub(1)..=(x + 1).min(w - 1) {
            let v = lum(at(i, j));
            range = (range.0.min(v), range.1.max(v));
        }
    }
    range.1 - range.0 <= most
}

/// Row `y`'s runs of positively backing pixels at its ends (rule C): which
/// pixels lie in one.
fn backing_at_ends(image: &RgbaImage, rows: usize, y: usize) -> Vec<bool> {
    let w = image.width() as usize;
    let lead = (0..w)
        .find(|&i| !is_backing(image, rows, i, y))
        .unwrap_or(w);
    let trail = (0..w)
        .find(|&k| !is_backing(image, rows, w - 1 - k, y))
        .unwrap_or(w);
    (0..w).map(|x| x < lead || x + trail >= w).collect()
}

/// Rule T restated: the transition pixels of `image` (at `dpi`, its
/// padding found by rule B), `other` the other face. Within the
/// [`TRANSITION_ROWS`] rows (at 300 dpi) just above a padding: a pixel not
/// in its row's backing at either end, whose column is in it in the row
/// just above those rows, where `other` is in its padding or its row's
/// backing at the mirrored place.
fn transition_of(image: &RgbaImage, other: Option<&RgbaImage>, dpi: f64) -> Vec<(usize, usize)> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let pad = padding_of(image, dpi);
    let rows = (TRANSITION_ROWS * dpi / 300.0).round().max(1.0) as usize;
    let end = h - pad;
    if pad == 0 || end <= rows {
        return Vec::new();
    }
    let top = end - rows;
    let above = backing_at_ends(image, end, top - 1);
    let mut out = Vec::new();
    for y in top..end {
        let own = backing_at_ends(image, end, y);
        let theirs = other.map(|o| {
            let r = h - padding_of(o, dpi);
            (y < r).then(|| backing_at_ends(o, r, y))
        });
        for x in 0..w {
            let shown = matches!(&theirs, Some(Some(t)) if !t[w - 1 - x]);
            if !own[x] && above[x] && !shown {
                out.push((x, y));
            }
        }
    }
    out
}

/// The guarantee: every frame pixel of either face that is not positively
/// backing, not padding and not a transition pixel has its centre inside
/// its page; each face's padding and transition are counted.
fn assert_guarantee(r: &Run) {
    let (pw, ph) = (f64::from(r.plan.size.0), f64::from(r.plan.size.1));
    for (face, sheet, image, fp) in faces(r) {
        let (w, h) = (image.width() as usize, image.height() as usize);
        let pad = padding_of(image, sheet.dpi);
        assert_eq!(fp.padding_rows as usize, pad, "{face:?}");
        let other = match face {
            Face::Front => r.images.get(1),
            Face::Back => Some(&r.images[0]),
        };
        let transition: std::collections::HashSet<(usize, usize)> =
            transition_of(image, other, sheet.dpi).into_iter().collect();
        assert_eq!(fp.transition_pixels, transition.len() as u64, "{face:?}");
        let mut checked = 0_u64;
        for y in 0..h - pad {
            for x in 0..w {
                if is_backing(image, h - pad, x, y) || transition.contains(&(x, y)) {
                    continue;
                }
                checked += 1;
                let (u, v) = fp.to_page.apply((x as f64 + 0.5, y as f64 + 0.5));
                assert!(
                    u >= -1e-9 && v >= -1e-9 && u <= pw + 1e-9 && v <= ph + 1e-9,
                    "{face:?}: content pixel ({x}, {y}) lands at ({u:.2}, {v:.2}) outside {pw}x{ph} ({:?}, scale {})",
                    r.plan.container,
                    r.plan.scale
                );
            }
        }
        assert!(checked > 0);
    }
}

/// Every mark wholly in the frame is in each face's rendered page: its
/// centre lands inside the page, on a pixel nearer the mark's level than
/// halfway to the paper's. Returns how many marks were checked.
fn assert_marks_kept(r: &Run) -> usize {
    let mut checked = 0;
    for (face, sheet, image, fp) in faces(r) {
        let page = render(image, &r.plan, face).unwrap();
        let (pw, ph) = r.plan.size;
        let (fw, fh) = sheet.frame_px();
        for m in &sheet.marks {
            let (l, t, w, h) = m.rect;
            let corners = [(l, t), (l + w, t), (l, t + h), (l + w, t + h)];
            let in_frame = corners.iter().all(|&(p, q)| {
                let (x, y) = sheet.to_frame(p, q);
                x >= 1.0
                    && y >= 1.0
                    && x <= f64::from(fw) - 1.0
                    && y <= f64::from(fh - sheet.padding_bottom) - 1.0
            });
            if !in_frame {
                continue;
            }
            let (x, y) = sheet.to_frame(l + w / 2.0, t + h / 2.0);
            let (u, v) = fp.to_page.apply((x, y));
            assert!(
                u >= 0.0 && v >= 0.0 && u < f64::from(pw) && v < f64::from(ph),
                "{face:?}: mark at {:?} lands at ({u:.1}, {v:.1}) outside the page",
                m.rect
            );
            let at = ((v as u32 * pw + u as u32) * 4) as usize;
            let got = page.pixels()[at + 1];
            let halfway = f64::from(PAPER[1]).midpoint(f64::from(m.level));
            assert!(
                (f64::from(got) - f64::from(m.level)).abs() < (halfway - f64::from(m.level)).abs(),
                "{face:?}: mark at {:?} (level {}) shows {got} at ({u:.1}, {v:.1})",
                m.rect,
                m.level
            );
            checked += 1;
        }
    }
    checked
}

// The review's reproductions: 300 dpi frames 2550 pixels wide, paper rows
// at the top, the backing plate below, marks painted in grey levels.

const W: usize = 2550;
const WHITE: [u8; 4] = [238, 238, 238, 255];
const PLATE: [u8; 4] = [72, 82, 82, 255];

/// A rectangle of pixels (left, top, width, height) and its grey level.
type Paint = (usize, usize, usize, usize, u8);

/// A frame `W` x `h`: paper in rows `0..end`, the plate below, then `marks`.
fn frame(h: usize, end: usize, marks: &[Paint]) -> RgbaImage {
    let mut p = PLATE.repeat(W * h);
    p[..end * W * 4].as_chunks_mut::<4>().0.fill(WHITE);
    paint(&mut p, marks);
    RgbaImage::new(W as u32, h as u32, p).unwrap()
}

fn paint(p: &mut [u8], marks: &[Paint]) {
    for &(x, y, w, h, l) in marks {
        for row in p.as_chunks_mut::<{ W * 4 }>().0.iter_mut().skip(y).take(h) {
            row[x * 4..(x + w) * 4]
                .as_chunks_mut::<4>()
                .0
                .fill([l, l, l, 255]);
        }
    }
}

/// Plan `marked` (with `back`, at 300 dpi), then render it and `clean`
/// through that same plan. Every frame pixel where the two differ must
/// land inside the page, and the page must show the difference: the
/// summed green difference on the page is returned over the frame's times
/// the scale squared (about 1 when the mark is all there, 0 when lost).
fn kept(marked: &RgbaImage, clean: &RgbaImage, back: Option<&RgbaImage>) -> (SheetPlan, f64) {
    let plan = plan_sheet(marked, back, 300.0, None).unwrap();
    let mut through = plan.clone();
    through.front.fingerprint = fingerprint(clean);
    let a = render(marked, &plan, Face::Front).unwrap();
    let b = render(clean, &through, Face::Front).unwrap();
    let (pw, ph) = (f64::from(plan.size.0), f64::from(plan.size.1));
    let w = marked.width() as usize;
    let mut source = 0.0;
    for (k, (p, q)) in marked
        .pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(clean.pixels().as_chunks::<4>().0)
        .enumerate()
    {
        if p != q {
            source += f64::from(p[1].abs_diff(q[1]));
            let (x, y) = ((k % w) as f64 + 0.5, (k / w) as f64 + 0.5);
            let (u, v) = plan.front.to_page.apply((x, y));
            assert!(
                u >= 0.0 && v >= 0.0 && u <= pw && v <= ph,
                "marked pixel ({x}, {y}) lands at ({u:.1}, {v:.1}) outside {pw}x{ph}"
            );
        }
    }
    let page: f64 = a
        .pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.pixels().as_chunks::<4>().0)
        .map(|(p, q)| f64::from(p[1].abs_diff(q[1])))
        .sum();
    assert!(source > 0.0);
    let ratio = page / (source * plan.scale * plan.scale);
    (plan, ratio)
}

#[test]
fn standard_sizes_are_exact_pixels() {
    assert_eq!(StandardSize::Letter.pixels(300.0), (2550, 3300));
    assert_eq!(StandardSize::Legal.pixels(300.0), (2550, 4200));
    assert_eq!(StandardSize::A4.pixels(300.0), (2480, 3508));
    assert_eq!(StandardSize::Letter.pixels(200.0), (1700, 2200));
    assert_eq!(StandardSize::Letter.pixels(150.0), (1275, 1650));
}

#[test]
fn letter_a4_and_legal_get_their_exact_pages() {
    let cases = [
        (StandardSize::Letter, Sheet::letter(11.0, 0.4)),
        (StandardSize::A4, Sheet::of((210.0, 297.0), 11.8, 0.4)),
        (StandardSize::Legal, Sheet::of((215.9, 355.6), 14.0, 0.4)),
    ];
    for (size, mut sheet) in cases {
        sheet.marks = edge_marks(sheet.paper_mm);
        let r = pair(sheet.clone(), edge_marks(sheet.paper_mm));
        assert_eq!(r.plan.class, Some(size), "{size:?}");
        assert_eq!(r.plan.container, Container::Paper, "{size:?}");
        assert_eq!(r.plan.size, size.pixels(150.0), "{size:?}");
        assert!(
            (r.plan.angle - 0.4).abs() < 0.05,
            "{size:?}: {}",
            r.plan.angle
        );
        assert!(
            r.plan.scale > 0.99 && r.plan.scale <= 1.0,
            "{size:?}: {}",
            r.plan.scale
        );
        assert_guarantee(&r);
        assert!(assert_marks_kept(&r) > 20, "{size:?}");
    }
}

#[test]
fn a_straight_sheet_filling_the_frame_is_an_exact_copy() {
    let mut sheet = Sheet::letter(11.0, 0.0);
    sheet.corner_mm = (0.0, 0.0);
    let r = pair(sheet, Vec::new());
    assert_eq!(r.plan.angle, 0.0);
    assert_eq!(r.plan.class, Some(StandardSize::Letter));
    assert_eq!(r.plan.scale, 1.0);
    assert_eq!(r.plan.front.to_page, Affine::IDENTITY);
    let page = render(&r.images[0], &r.plan, Face::Front).unwrap();
    assert_eq!(page.pixels(), r.images[0].pixels());
    let page = render(&r.images[1], &r.plan, Face::Back).unwrap();
    assert_eq!(page.pixels(), r.images[1].pixels());
}

#[test]
fn a_sheet_tilted_two_degrees_either_way_is_straightened_into_letter() {
    for tilt in [2.0, -2.0] {
        let mut sheet = Sheet::letter(11.0, tilt);
        sheet.marks = edge_marks(sheet.paper_mm);
        let r = pair(sheet.clone(), edge_marks(sheet.paper_mm));
        assert!(
            (r.plan.angle - tilt).abs() < 0.05,
            "{tilt}: {}",
            r.plan.angle
        );
        assert_eq!(r.plan.class, Some(StandardSize::Letter));
        assert_eq!(r.plan.container, Container::Paper);
        assert_eq!(r.plan.size, (1275, 1650));
        // A rigid sheet's outline lies on the paper: nearly life size.
        assert!(r.plan.scale > 0.995, "{tilt}: {}", r.plan.scale);
        // The back turns the other way.
        let b = r.plan.back.as_ref().unwrap().to_page;
        let f = r.plan.front.to_page;
        assert!((b.b.atan2(b.a) + f.b.atan2(f.a)).abs() < 1e-12);
        assert_guarantee(&r);
        let kept = assert_marks_kept(&r);
        // Of 48 marks; those near the corners the frame cuts are skipped.
        assert!(kept > 20, "{tilt}: {kept}");
    }
}

#[test]
fn a_sheet_running_off_a_side_of_the_frame_keeps_its_rim() {
    let mut sheet = Sheet::letter(11.0, 0.6);
    // 2 mm over the left border.
    sheet.corner_mm.0 -= 2.0;
    sheet.marks = edge_marks(sheet.paper_mm);
    // A stroke along the visible rim at the left border.
    sheet.marks.push(Mark {
        rect: (2.5, 20.0, 0.6, 200.0),
        level: 60,
    });
    let r = pair(sheet.clone(), edge_marks(sheet.paper_mm));
    assert_eq!(r.plan.class, Some(StandardSize::Letter));
    assert_guarantee(&r);
    assert!(assert_marks_kept(&r) > 20);
}

#[test]
fn a_dark_band_on_the_trailing_edge_of_one_face_is_kept() {
    // The paper ends inside a slightly longer frame (backing below it) and
    // where the frame ends; in a frame longer than Letter by more than the
    // tolerance the page is the natural one.
    for (frame_long, container) in [
        (11.1, Container::Paper),
        (11.0, Container::Paper),
        (11.5, Container::Natural),
    ] {
        let mut sheet = Sheet::letter(frame_long, 0.5);
        let band = Mark {
            rect: (0.0, 279.4 - 3.0, 215.9, 3.0),
            level: 50,
        };
        sheet.marks = vec![band];
        let r = pair(sheet, Vec::new());
        assert_eq!(r.plan.container, container, "{frame_long}");
        assert_guarantee(&r);
        // The band's centre line, along its length, on the front.
        let (s, image, fp) = (&r.sheets[0], &r.images[0], &r.plan.front);
        let page = render(image, &r.plan, Face::Front).unwrap();
        let (pw, ph) = r.plan.size;
        let mut seen = 0;
        for k in 1..20 {
            let (x, y) = s.to_frame(215.9 * f64::from(k) / 20.0, 279.4 - 1.5);
            if y >= f64::from(image.height()) - 1.0 {
                continue;
            }
            let (u, v) = fp.to_page.apply((x, y));
            assert!(u >= 0.0 && v >= 0.0 && u < f64::from(pw) && v < f64::from(ph));
            let got = page.pixels()[((v as u32 * pw + u as u32) * 4 + 1) as usize];
            assert!(got < 140, "{frame_long}: band shows {got}");
            seen += 1;
        }
        assert!(seen > 5, "{frame_long}");
    }
}

#[test]
fn two_pieces_of_paper_are_both_kept_at_life_size() {
    let mut sheet = Sheet::of((80.0, 110.0), 11.0, 0.0);
    sheet.corner_mm = (40.0, 0.2);
    sheet.pieces = vec![((120.0, 150.0, 60.0, 50.0), PAPER)];
    sheet.marks = edge_marks(sheet.paper_mm);
    let r = pair(sheet, Vec::new());
    assert_eq!(r.plan.class, None);
    assert_eq!(r.plan.container, Container::Natural);
    assert_eq!(r.plan.scale, 1.0);
    assert_eq!(r.plan.size, (1275, 1650));
    assert_guarantee(&r);
    assert!(assert_marks_kept(&r) > 20);
    // The second piece's middle is on the page.
    let (x, y) = (150.0 * 150.0 / MM_PER_INCH, 175.0 * 150.0 / MM_PER_INCH);
    let (u, v) = r.plan.front.to_page.apply((x, y));
    assert_eq!(r.plan.front.mask.at(u as u32, v as u32), Cover::Scanned);
}

#[test]
fn faint_strokes_near_the_padding_rows_are_kept() {
    let mut sheet = Sheet::letter(11.0, 0.6);
    sheet.padding_bottom = 4;
    // Faint strokes (darker than paper-bright, no backing tint) 2 to 4 mm
    // above the padding, near both bottom corners and the middle.
    let faint = |p: f64| Mark {
        rect: (p, 279.4 - 4.0, 6.0, 0.5),
        level: 175,
    };
    sheet.marks = vec![faint(5.0), faint(105.0), faint(203.0)];
    let r = pair(sheet, Vec::new());
    assert_eq!(r.plan.class, Some(StandardSize::Letter));
    // Four padding rows on the front (counted by the guarantee), none on
    // the back.
    assert_eq!(r.plan.front.padding_rows, 4);
    assert_guarantee(&r);
    let kept = assert_marks_kept(&r);
    assert_eq!(kept, 3);
}

#[test]
fn no_usable_edge_gives_no_angle() {
    // Paper over the whole frame: no edge at all.
    let mut sheet = Sheet::letter(11.0, 1.5);
    sheet.paper_mm = (400.0, 400.0);
    sheet.corner_mm = (-80.0, -40.0);
    let r = pair(sheet, Vec::new());
    assert_eq!(r.plan.angle, 0.0);
    assert_eq!(r.plan.class, Some(StandardSize::Letter));
    assert_eq!(r.plan.front.to_page, Affine::IDENTITY);
    // Dark paper: nothing paper-bright, no run, no size.
    let mut sheet = Sheet::letter(11.0, 1.5);
    sheet.paper = [150, 150, 150];
    let r = pair(sheet, Vec::new());
    assert_eq!(r.plan.angle, 0.0);
    assert_eq!(r.plan.container, Container::Natural);
    assert_eq!(r.plan.front.to_page, Affine::IDENTITY);
    let page = render(&r.images[0], &r.plan, Face::Front).unwrap();
    assert_eq!(page.pixels(), r.images[0].pixels());
}

#[test]
fn a_band_along_a_whole_rim_on_both_faces_is_kept() {
    // A Letter sheet filling the frame with a 3.5 mm band along its left
    // edge on both faces: not backing, so contained.
    let mut sheet = Sheet::letter(11.0, 0.0);
    sheet.corner_mm = (0.0, 0.0);
    let band = Mark {
        rect: (0.0, 0.0, 3.5, 279.4),
        level: 70,
    };
    // The part of the band wholly in the frame, as a mark to find.
    let inner = Mark {
        rect: (0.5, 1.0, 3.0, 277.0),
        level: 70,
    };
    sheet.marks = vec![band, inner];
    let r = pair(sheet, vec![band, inner]);
    assert_eq!(r.plan.class, Some(StandardSize::Letter));
    assert_eq!(r.plan.container, Container::Paper);
    assert_eq!(r.plan.front.to_page, Affine::IDENTITY);
    assert_eq!(r.plan.front.outside.pixels, 0);
    assert_guarantee(&r);
    assert_eq!(assert_marks_kept(&r), 2);
}

#[test]
fn a_dark_scrap_beyond_the_paper_is_contained() {
    // A Letter sheet in an 11.1 in frame, and a dark scrap on the backing
    // just below its trailing edge, seen by both faces: not backing, so
    // the page contains it with the paper.
    let mut sheet = Sheet::letter(11.1, 0.0);
    let scrap = (100.0, 280.3, 1.5, 1.0);
    sheet.pieces = vec![(scrap, [40, 40, 40])];
    let r = pair(sheet, Vec::new());
    assert_eq!(r.plan.class, Some(StandardSize::Letter));
    assert_eq!(r.plan.container, Container::Paper);
    assert_eq!(r.plan.refused, None);
    assert!(r.plan.scale < 1.0);
    assert_guarantee(&r);
    let (face, s, image, fp) = faces(&r)[0];
    let k = s.per_mm();
    let (x, y) = ((scrap.0 + 0.75) * k, (scrap.1 + 0.5) * k);
    let (u, v) = fp.to_page.apply((x, y));
    let page = render(image, &r.plan, face).unwrap();
    let got = page.pixels()[((v as u32 * r.plan.size.0 + u as u32) * 4) as usize];
    assert!(got < 100, "the scrap shows {got}");
}

#[test]
fn the_scale_is_never_above_one() {
    // An A5 sheet named Letter: placed at life size on the Letter page.
    let mut sheet = Sheet::of((148.0, 210.0), 11.0, 0.8);
    sheet.marks = edge_marks(sheet.paper_mm);
    let marks = sheet.marks.clone();
    let r = run(
        sheet.clone(),
        Some(sheet.back_face(marks)),
        Some(StandardSize::Letter),
    );
    assert_eq!(r.plan.class, Some(StandardSize::Letter));
    assert_eq!(r.plan.container, Container::Paper);
    assert_eq!(r.plan.scale, 1.0);
    assert!((r.plan.front.to_page.scale() - 1.0).abs() < 1e-12);
    assert_guarantee(&r);
    assert!(assert_marks_kept(&r) > 30);
    // Measured, it is no standard size: the natural page, at life size.
    let r = pair(sheet.clone(), Vec::new());
    assert_eq!(r.plan.class, None);
    assert_eq!(r.plan.container, Container::Natural);
    assert_eq!(r.plan.scale, 1.0);
    // A Legal sheet named Letter (in a frame longer than Letter): the
    // natural page instead.
    let sheet = Sheet::of((215.9, 355.6), 14.0, 0.0);
    let r = run(sheet, None, Some(StandardSize::Letter));
    assert_eq!(r.plan.container, Container::Natural);
    assert_eq!(r.plan.scale, 1.0);
}

#[test]
fn a_sheet_without_a_back_is_planned_alone() {
    let mut sheet = Sheet::letter(11.0, -1.2);
    sheet.marks = edge_marks(sheet.paper_mm);
    let r = run(sheet, None, None);
    assert!(r.plan.back.is_none());
    assert!((r.plan.angle + 1.2).abs() < 0.05);
    assert_eq!(r.plan.class, Some(StandardSize::Letter));
    assert_guarantee(&r);
    let kept = assert_marks_kept(&r);
    // Of 24 marks; those near the corners the frame cuts are skipped.
    assert!(kept > 8, "{kept}");
    assert_eq!(
        render(&r.images[0], &r.plan, Face::Back).unwrap_err(),
        GeometryError::NoSuchFace
    );
}

#[test]
fn the_mask_marks_the_verified_backing_only() {
    // A receipt with a dark band along its left rim: not backing.
    let mut sheet = Sheet::of((80.0, 150.0), 11.0, 0.0);
    sheet.corner_mm = (60.0, 0.2);
    sheet.marks = vec![Mark {
        rect: (0.0, 40.0, 4.0, 40.0),
        level: 60,
    }];
    let r = run(sheet, None, None);
    assert_eq!(r.plan.container, Container::Natural);
    let m = &r.plan.front.mask;
    let k = 150.0 / MM_PER_INCH;
    let at = |x_mm: f64, y_mm: f64| m.at((x_mm * k) as u32, (y_mm * k) as u32);
    assert_eq!(at(20.0, 100.0), Cover::Backing);
    assert_eq!(at(100.0, 250.0), Cover::Backing);
    assert_eq!(at(100.0, 75.0), Cover::Scanned);
    assert_eq!(at(61.0, 60.0), Cover::Scanned);
    let (backing, unscanned) = m.counts();
    assert_eq!(unscanned, 0);
    let area = 1275.0 * 1650.0;
    let paper = 80.0 * 150.0 * k * k;
    assert!((backing as f64 - (area - paper)).abs() < 0.01 * area);
}

#[test]
fn the_mask_verifies_backing_from_the_rows_ends_only() {
    // Paper over the whole width down to row 3000, the plate below it, and
    // a notch in the plate's colour up into the paper's lower edge
    // (symmetric about the middle, so the mirrored back shows it at the
    // same columns): the notch's rows begin and end with paper, so it
    // reaches the plate only along its columns, as print hanging from a
    // printed bar would. It is not backing; neither is a box in the
    // plate's colour inside the paper.
    let h = 3300;
    let mut p = PLATE.repeat(W * h);
    p[..3000 * W * 4].as_chunks_mut::<4>().0.fill(WHITE);
    let rows = p.as_chunks_mut::<{ W * 4 }>().0;
    for y in (1000..1200).chain(2800..3000) {
        rows[y][1075 * 4..1475 * 4]
            .as_chunks_mut::<4>()
            .0
            .fill(PLATE);
    }
    let image = RgbaImage::new(W as u32, h as u32, p).unwrap();
    let plan = plan_sheet(&image, Some(&image), 300.0, None).unwrap();
    let m = &plan.front.mask;
    let to_page = plan.front.to_page;
    let at = |x: f64, y: f64| {
        let (u, v) = to_page.apply((x + 0.5, y + 0.5));
        m.at(u as u32, v as u32)
    };
    assert_eq!(at(1275.0, 3100.0), Cover::Backing);
    assert_eq!(at(1275.0, 2900.0), Cover::Scanned);
    assert_eq!(at(1100.0, 2810.0), Cover::Scanned);
    assert_eq!(at(900.0, 2900.0), Cover::Scanned);
    assert_eq!(at(1275.0, 2500.0), Cover::Scanned);
    assert_eq!(at(1275.0, 1100.0), Cover::Scanned);
    assert!(m.backing_at(1275, 3100));
    assert!(!m.backing_at(1275, 2900));
    assert!(!m.backing_at(1275, 1100));
    // The runs hold exactly the verified pixels, row by row.
    let runs = m.backing_runs();
    for y in [1100_u32, 2799, 2800, 2900, 2999, 3000, 3299] {
        let mut from_runs = vec![false; W];
        for &(_, a, b) in runs.iter().filter(|r| r.0 == y) {
            from_runs[a as usize..b as usize].fill(true);
        }
        let direct: Vec<bool> = (0..W as u32).map(|x| m.backing_at(x, y)).collect();
        assert_eq!(from_runs, direct, "row {y}");
    }
}

#[test]
fn fill_and_mask_agree_after_a_warp() {
    let r = pair(Sheet::letter(11.0, 2.0), Vec::new());
    let page = render(&r.images[0], &r.plan, Face::Front).unwrap();
    let m = &r.plan.front.mask;
    let [pr, pg, pb] = r.plan.front.paper_rgb;
    let fill = [pr, pg, pb, 255];
    let (pw, ph) = r.plan.size;
    let mut unscanned = 0;
    for v in 0..ph {
        for u in 0..pw {
            let p = &page.pixels()[((v * pw + u) * 4) as usize..][..4];
            if m.at(u, v) == Cover::Unscanned {
                assert_eq!(p, fill, "({u}, {v})");
                unscanned += 1;
            }
        }
    }
    assert!(unscanned > 0);
    assert_eq!(m.counts().1, unscanned);
    // The paper colour is the paper's.
    for (a, b) in r.plan.front.paper_rgb.iter().zip(PAPER) {
        assert!(a.abs_diff(b) <= 3);
    }
}

#[test]
fn the_back_page_is_the_front_page_mirrored() {
    let r = pair(Sheet::letter(11.0, 1.3), Vec::new());
    let (f, b) = (r.plan.front.to_page, r.plan.back.as_ref().unwrap().to_page);
    let (w, pw) = (f64::from(r.plan.frame.0), f64::from(r.plan.size.0));
    for k in 0..20 {
        let (x, y) = (f64::from(k) * 61.3 % w, f64::from(k) * 97.1 % 1650.0);
        let (u, v) = f.apply((x, y));
        let (ub, vb) = b.apply((w - x, y));
        assert!((u - (pw - ub)).abs() < 1e-9 && (v - vb).abs() < 1e-9);
    }
}

#[test]
fn affine_maps_compose_and_invert() {
    let m = Affine {
        a: 0.99,
        b: 0.03,
        c: -0.03,
        d: 0.99,
        tx: 12.5,
        ty: -7.25,
    };
    let n = Affine {
        a: -1.0,
        tx: 300.0,
        ..Affine::IDENTITY
    };
    let both = m.then(&n);
    for k in 0..10 {
        let p = (f64::from(k) * 37.3, f64::from(k) * 11.9);
        let (x, y) = n.apply(m.apply(p));
        let (x2, y2) = both.apply(p);
        assert!((x - x2).abs() < 1e-9 && (y - y2).abs() < 1e-9);
        let (x3, y3) = m.inverse().apply(m.apply(p));
        assert!((x3 - p.0).abs() < 1e-9 && (y3 - p.1).abs() < 1e-9);
    }
    assert!((m.scale() - (0.99_f64.powi(2) + 0.03_f64.powi(2)).sqrt()).abs() < 1e-12);
    assert!(m.is_usable() && n.is_usable());
    let flat = Affine {
        d: 0.0,
        ..Affine::IDENTITY
    };
    let nan = Affine {
        tx: f64::NAN,
        ..Affine::IDENTITY
    };
    assert!(!flat.is_usable() && !nan.is_usable());
}

/// A plan of `image` (any) with the front's map replaced by `to_page` and
/// the page by `size`, for the renderer's own tests.
fn plan_with(image: &RgbaImage, to_page: Affine, size: (u32, u32)) -> SheetPlan {
    let mut plan = plan_sheet(image, None, 150.0, None).unwrap();
    plan.front.to_page = to_page;
    plan.size = size;
    plan
}

#[test]
fn a_whole_pixel_shift_is_an_exact_copy() {
    let (w, h) = (301_u32, 207_u32);
    let pixels: Vec<u8> = (0..w * h * 4)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect();
    let image = RgbaImage::new(w, h, pixels.clone()).unwrap();
    // Page pixel (u, v) is frame pixel (u + 17, v - 5).
    let to_page = Affine {
        tx: -17.0,
        ty: 5.0,
        ..Affine::IDENTITY
    };
    let mut plan = plan_with(&image, to_page, (250, 220));
    plan.front.paper_rgb = [1, 2, 3];
    let out = render(&image, &plan, Face::Front).unwrap();
    let got = out.pixels();
    for v in 0..220_usize {
        let row = &got[v * 250 * 4..(v + 1) * 250 * 4];
        if (5..5 + h as usize).contains(&v) {
            let y = v - 5;
            let src = &pixels[(y * w as usize + 17) * 4..(y * w as usize + 17 + 250) * 4];
            assert_eq!(row, src, "row {v}");
        } else {
            assert!(
                row.as_chunks::<4>().0.iter().all(|p| *p == [1, 2, 3, 255]),
                "row {v}"
            );
        }
    }
}

#[test]
fn a_dot_lands_where_the_map_says() {
    let (w, h) = (400_u32, 380_u32);
    let dot = (123.4, 210.7);
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for j in 0..h {
        for i in 0..w {
            let (dx, dy) = (f64::from(i) + 0.5 - dot.0, f64::from(j) + 0.5 - dot.1);
            let ink = 200.0 * (-(dx * dx + dy * dy) / (2.0 * 2.5 * 2.5)).exp();
            let v = (250.0 - ink).round() as u8;
            pixels.extend_from_slice(&[v, v, v, 255]);
        }
    }
    let image = RgbaImage::new(w, h, pixels).unwrap();
    for (angle, scale) in [(1.7, 1.0), (-2.3, 0.97), (0.25, 0.99), (30.0, 1.0)] {
        let (s, c) = f64::to_radians(angle).sin_cos();
        let to_page = Affine {
            a: scale * c,
            b: -scale * s,
            c: scale * s,
            d: scale * c,
            tx: 6.0,
            ty: 9.5,
        };
        let mut plan = plan_with(&image, to_page, (410, 380));
        // A fill unlike the picture: it must not shift the dot.
        plan.front.paper_rgb = [250, 250, 250];
        let out = render(&image, &plan, Face::Front).unwrap();
        let (mut sx, mut sy, mut sw) = (0.0, 0.0, 0.0);
        for (k, px) in out.pixels().as_chunks::<4>().0.iter().enumerate() {
            let ink = (250.0 - f64::from(px[0])).max(0.0);
            sx += ink * ((k % 410) as f64 + 0.5);
            sy += ink * ((k / 410) as f64 + 0.5);
            sw += ink;
        }
        let (u, v) = to_page.apply(dot);
        let (cu, cv) = (sx / sw, sy / sw);
        assert!(
            (cu - u).abs() < 0.1 && (cv - v).abs() < 0.1,
            "angle {angle}: dot at ({cu:.3}, {cv:.3}), the map says ({u:.3}, {v:.3})"
        );
    }
}

#[test]
fn bad_inputs_are_errors() {
    let image = Sheet::letter(11.0, 0.0).render();
    assert_eq!(
        plan_sheet(&image, None, 100.0, None).unwrap_err(),
        GeometryError::BadDpi(100.0)
    );
    let small = RgbaImage::new(40, 500, vec![0; 40 * 500 * 4]).unwrap();
    assert!(matches!(
        plan_sheet(&small, None, 150.0, None),
        Err(GeometryError::BadFrame { .. })
    ));
    let other = Sheet::letter(11.5, 0.0).render();
    assert_eq!(
        plan_sheet(&image, Some(&other), 150.0, None).unwrap_err(),
        GeometryError::FrameMismatch
    );
    let plan = plan_sheet(&image, None, 150.0, None).unwrap();
    assert_eq!(
        render(&other, &plan, Face::Front).unwrap_err(),
        GeometryError::FrameMismatch
    );
}

// Review 3's reproductions.

#[test]
fn marks_in_a_backing_row_below_the_paper_are_kept() {
    // The paper ends at row 3260 of 3300 on both faces; the marks sit in
    // rows that are all backing but for them (the old "99 % backing, no
    // observation" exception lost them all).
    let cases: [(&str, Vec<Paint>); 6] = [
        (
            "split",
            vec![
                (1014, 3296, 2, 2, 238),
                (1016, 3296, 16, 2, 0),
                (1032, 3296, 2, 2, 238),
            ],
        ),
        (
            "no split",
            vec![
                (1000, 3296, 2, 2, 238),
                (1002, 3296, 16, 2, 0),
                (1018, 3296, 2, 2, 238),
            ],
        ),
        (
            "pencil",
            vec![
                (1014, 3296, 2, 2, 238),
                (1016, 3296, 16, 2, 175),
                (1032, 3296, 2, 2, 238),
            ],
        ),
        (
            "short tick",
            vec![
                (1000, 3290, 1, 2, 238),
                (1001, 3290, 9, 2, 0),
                (1010, 3290, 1, 2, 238),
            ],
        ),
        ("four", vec![(1000, 3290, 4, 4, 238)]),
        (
            "five",
            vec![
                (1011, 3296, 5, 2, 238),
                (1016, 3296, 16, 2, 0),
                (1032, 3296, 5, 2, 238),
            ],
        ),
    ];
    let back = frame(3300, 3260, &[]);
    let clean = frame(3300, 3260, &[]);
    for (name, marks) in cases {
        let (plan, ratio) = kept(&frame(3300, 3260, &marks), &clean, Some(&back));
        assert_eq!(plan.class, Some(StandardSize::Letter), "{name}");
        assert_eq!(plan.container, Container::Paper, "{name}");
        assert!(ratio > 0.8, "{name}: {ratio:.3} of the mark on the page");
    }
}

#[test]
fn marks_in_the_rows_next_to_the_paper_are_kept() {
    // Rows just past the paper's end (the old "within two lines of paper"
    // exception lost them).
    let cases: [(&str, usize, usize, Vec<Paint>); 3] = [
        (
            "next row",
            3300,
            3298,
            vec![
                (1000, 3299, 2, 1, 238),
                (1002, 3299, 120, 1, 0),
                (1122, 3299, 2, 1, 238),
            ],
        ),
        (
            "next two rows",
            3302,
            3300,
            vec![
                (1000, 3300, 2, 2, 238),
                (1002, 3300, 120, 2, 0),
                (1122, 3300, 2, 2, 238),
            ],
        ),
        (
            "next two rows, dark",
            3302,
            3300,
            vec![(1002, 3300, 120, 2, 0)],
        ),
    ];
    for (name, h, end, marks) in cases {
        let back = frame(h, end, &[]);
        let (plan, ratio) = kept(&frame(h, end, &marks), &frame(h, end, &[]), Some(&back));
        assert_eq!(plan.class, Some(StandardSize::Letter), "{name}");
        assert!(ratio > 0.8, "{name}: {ratio:.3} of the mark on the page");
    }
}

#[test]
fn a_letter_sheet_in_a_long_frame_keeps_the_whole_frame() {
    // A Letter sheet in a 14 in window: no snap, no tail dropped; a mark
    // near the frame's end is kept.
    let marks: [Paint; 3] = [
        (1014, 4196, 2, 2, 238),
        (1016, 4196, 16, 2, 0),
        (1032, 4196, 2, 2, 238),
    ];
    let back = frame(4200, 3300, &[]);
    let clean = frame(4200, 3300, &[]);
    let (plan, ratio) = kept(&frame(4200, 3300, &marks), &clean, Some(&back));
    assert_eq!(plan.container, Container::Natural);
    assert_eq!(plan.class, None);
    assert_eq!(plan.size, (2550, 4200));
    assert_eq!(plan.scale, 1.0);
    assert!(ratio > 0.8, "{ratio:.3} of the mark on the page");
    let plan = plan_sheet(&clean, Some(&back), 300.0, None).unwrap();
    assert_eq!(plan.container, Container::Natural);
    assert_eq!(plan.front.to_page, Affine::IDENTITY);
}

#[test]
fn a_dark_band_where_one_face_ends_is_kept_and_not_backing() {
    // A grey band in the last two rows of the front, the back's paper
    // reaching the frame's end ("dark band mask") or ending with the
    // front's ("different sensor").
    let band: [Paint; 1] = [(0, 3298, W, 2, 50)];
    for (name, back_end) in [("dark band mask", 3300), ("different sensor", 3298)] {
        let back = frame(3300, back_end, &[]);
        let marked = frame(3300, 3298, &band);
        let (plan, ratio) = kept(&marked, &frame(3300, 3298, &[]), Some(&back));
        assert!(ratio > 0.8, "{name}: {ratio:.3} of the band on the page");
        let m = &plan.front.mask;
        for x in (0..W).step_by(50) {
            let (u, v) = plan.front.to_page.apply((x as f64 + 0.5, 3298.5));
            assert_ne!(m.at(u as u32, v as u32), Cover::Backing, "{name}: x {x}");
        }
    }
}

#[test]
fn a_large_dark_mark_in_the_backing_is_kept() {
    // Below a Letter sheet in a 3330-row frame (snapped) and in a 3450-row
    // one (natural).
    for (h, mark) in [
        (3330, (1000, 3290, 18, 32, 0)),
        (3450, (1000, 3350, 18, 32, 0)),
    ] {
        let back = frame(h, 3260, &[]);
        let (_, ratio) = kept(&frame(h, 3260, &[mark]), &frame(h, 3260, &[]), Some(&back));
        assert!(ratio > 0.8, "{h}: {ratio:.3} of the mark on the page");
    }
}

#[test]
fn render_refuses_a_plan_it_cannot_use() {
    let image = frame(3300, 3300, &[(100, 3285, 120, 2, 0)]);
    let plan = plan_sheet(&image, None, 300.0, None).unwrap();
    // A plan made for another image of the same size.
    let clean = frame(3300, 3260, &[]);
    let other = plan_sheet(&clean, None, 300.0, None).unwrap();
    assert_eq!(
        render(&image, &other, Face::Front).unwrap_err(),
        GeometryError::FrameMismatch
    );
    // Pages empty or over the largest side, checked before allocating.
    for size in [
        (0, 3300),
        (2550, 0),
        (MAX_OUTPUT_SIDE + 1, 10),
        (10, u32::MAX),
    ] {
        let mut bad = plan.clone();
        bad.size = size;
        assert_eq!(
            render(&image, &bad, Face::Front).unwrap_err(),
            GeometryError::BadOutput {
                width: size.0,
                height: size.1
            }
        );
    }
    // Maps that are not finite and invertible.
    for to_page in [
        Affine {
            ty: f64::NAN,
            ..Affine::IDENTITY
        },
        Affine {
            a: 0.0,
            d: 0.0,
            ..Affine::IDENTITY
        },
        Affine {
            a: f64::INFINITY,
            ..Affine::IDENTITY
        },
    ] {
        let mut bad = plan.clone();
        bad.front.to_page = to_page;
        assert_eq!(
            render(&image, &bad, Face::Front).unwrap_err(),
            GeometryError::BadMap
        );
    }
    // The plan itself renders.
    assert!(render(&image, &plan, Face::Front).is_ok());
}

#[test]
fn uniform_frames_of_odd_sizes_render_as_themselves() {
    let mut cases = 0;
    for w in [64_u32, 65, 73, 213, 511, 1025, 4095, 16_384] {
        let heights: &[u32] = if w > 2000 { &[64] } else { &[64, 65, 81, 127] };
        for &h in heights {
            for level in [PLATE, WHITE, [0, 0, 0, 255]] {
                let a = RgbaImage::new(w, h, level.repeat((w * h) as usize)).unwrap();
                let plan = plan_sheet(&a, Some(&a), 300.0, None).unwrap();
                assert_eq!(plan.container, Container::Natural, "{w}x{h}");
                assert_eq!(
                    render(&a, &plan, Face::Back).unwrap().pixels(),
                    a.pixels(),
                    "{w}x{h}"
                );
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 3 * (6 * 4 + 2));
}

#[test]
fn a_page_over_the_largest_side_is_an_error() {
    // Legal at 1200 dpi is 10200 x 16800.
    let a = RgbaImage::new(65, 67, WHITE.repeat(65 * 67)).unwrap();
    assert_eq!(
        plan_sheet(&a, None, 1200.0, Some(StandardSize::Legal)).unwrap_err(),
        GeometryError::BadOutput {
            width: 10_200,
            height: 16_800
        }
    );
}

/// A frame `W` x `h` of `level`, with the back given the same, then
/// `edit(y, front row, back row)` for every row.
fn frames(
    h: usize,
    level: [u8; 4],
    edit: impl Fn(usize, &mut [[u8; 4]], &mut [[u8; 4]]),
) -> (RgbaImage, RgbaImage) {
    let mut front = level.repeat(W * h);
    let mut back = level.repeat(W * h);
    let rows = back.as_chunks_mut::<{ W * 4 }>().0.iter_mut();
    for (y, (f, b)) in front
        .as_chunks_mut::<{ W * 4 }>()
        .0
        .iter_mut()
        .zip(rows)
        .enumerate()
    {
        edit(y, f.as_chunks_mut::<4>().0, b.as_chunks_mut::<4>().0);
    }
    (
        RgbaImage::new(W as u32, h as u32, front).unwrap(),
        RgbaImage::new(W as u32, h as u32, back).unwrap(),
    )
}

#[test]
fn a_dark_corner_is_kept_and_not_backing() {
    let (front, back) = frames(3300, WHITE, |y, f, _| {
        if y < 40 {
            f[..40].fill([0, 0, 0, 255]);
        }
    });
    let clean = frames(3300, WHITE, |_, _, _| {}).0;
    let (plan, ratio) = kept(&front, &clean, Some(&back));
    assert!(ratio > 0.8, "{ratio:.3} of the corner on the page");
    let m = &plan.front.mask;
    for (x, y) in (0..40).flat_map(|x| (0..40).map(move |y| (x, y))) {
        let (u, v) = plan
            .front
            .to_page
            .apply((f64::from(x) + 0.5, f64::from(y) + 0.5));
        assert_ne!(m.at(u as u32, v as u32), Cover::Backing, "({x}, {y})");
    }
}

#[test]
fn padding_rows_do_not_change_the_size_class() {
    // A Letter sheet in a 14 in frame, the plate below it and 8 rows of
    // padding at the end of the front (one with a 246 stroke, still
    // lighter than paper): measured as Letter, not Legal, and so the
    // natural page.
    for stroke in [false, true] {
        let (front, back) = frames(4200, WHITE, |y, f, b| {
            if y >= 3300 {
                f.fill(if y >= 4192 { [255; 4] } else { PLATE });
                b.fill(PLATE);
                if stroke && y == 4195 {
                    f[1010..1130].fill([246, 246, 246, 255]);
                }
            }
        });
        let seen = Seen::of(&front, 1.0);
        assert_eq!(seen.padding, 8);
        let (_, length) = seen.runs.size();
        assert!((length - 3300.0).abs() < 2.0, "{length}");
        let plan = plan_sheet(&front, Some(&back), 300.0, None).unwrap();
        assert_eq!(plan.front.padding_rows, 8);
        assert_eq!(plan.back.as_ref().unwrap().padding_rows, 0);
        assert_eq!(plan.container, Container::Natural);
        assert_eq!(plan.size, (2550, 4200));
    }
}

#[test]
fn padding_lighter_than_paper_is_left_out_of_the_containment() {
    // A Letter sheet ending at row 3260, the plate below, and 8 rows of
    // padding at the end of the front with 246 strokes in them: the paper
    // fills the page; the padding is counted and not checked.
    let (front, back) = frames(3300, WHITE, |y, f, b| {
        if y >= 3260 {
            f.fill(PLATE);
            b.fill(PLATE);
            if y >= 3292 {
                f.fill([255; 4]);
                if y == 3295 {
                    f[1010..1130].fill([246, 246, 246, 255]);
                }
            }
        }
    });
    let plan = plan_sheet(&front, Some(&back), 300.0, None).unwrap();
    assert_eq!(plan.front.padding_rows, 8);
    assert_eq!(plan.class, Some(StandardSize::Letter));
    assert_eq!(plan.container, Container::Paper);
    assert_eq!(plan.scale, 1.0);
    assert_eq!(plan.front.outside.paper_bright, 0);
    // A row of 245 in the same place is not padding; with the three white
    // rows above it and the plate's last row (rough against them), over
    // the plate, it is the transition into the four rows of padding below
    // it (left out too), unless the back shows something at the mirrored
    // place: then that is contained.
    for back_mark in [false, true] {
        let (front, back) = frames(3300, WHITE, |y, f, b| {
            if y >= 3260 {
                f.fill(PLATE);
                b.fill(PLATE);
                if y >= 3292 {
                    f.fill([255; 4]);
                    if y == 3295 {
                        f[1010..1130].fill([245, 245, 245, 255]);
                        if back_mark {
                            b[W - 1130..W - 1010].fill([0, 0, 0, 255]);
                        }
                    }
                }
            }
        });
        let plan = plan_sheet(&front, Some(&back), 300.0, None).unwrap();
        assert_eq!(plan.front.padding_rows, 4);
        assert_eq!(plan.scale, 1.0);
        let transition = transition_of(&front, Some(&back), 300.0);
        assert_eq!(plan.front.transition_pixels, transition.len() as u64);
        let stroke = |&(x, y): &(usize, usize)| y == 3295 && (1010..1130).contains(&x);
        assert_eq!(transition.iter().any(stroke), !back_mark);
        if back_mark {
            let (_, v) = plan.front.to_page.apply((1050.5, 3295.5));
            assert!(v < f64::from(plan.size.1), "{v}");
        } else {
            assert_eq!(transition.len(), 5 * W);
        }
    }
}

/// A full-frame Letter sheet of blank paper (luma 238) on both faces at
/// 300 dpi, with a 640 x 8 stripe of `colour` at (800, 3292) on the front,
/// in the frame's last eight rows.
fn pale_stripe_sheet(colour: Option<[u8; 4]>) -> (RgbaImage, RgbaImage) {
    frames(3300, WHITE, |y, f, _| {
        if let Some(c) = colour
            && y >= 3292
        {
            f[800..1440].fill(c);
        }
    })
}

#[test]
fn blank_paper_at_the_frame_end_is_not_padding() {
    // Blank paper is darker than PADDING_LUMA: the sheet's last rows are
    // paper, not padding, so the plan is the identity on both faces (no
    // shift), with or without a pale stripe in those rows.
    for colour in [None, Some([230, 230, 230, 255]), Some([255, 255, 100, 255])] {
        let (front, back) = pale_stripe_sheet(colour);
        let plan = plan_sheet(&front, Some(&back), 300.0, Some(StandardSize::Letter)).unwrap();
        assert_eq!(plan.size, (2550, 3300), "{colour:?}");
        assert_eq!(plan.scale, 1.0, "{colour:?}");
        assert_eq!(plan.front.padding_rows, 0, "{colour:?}");
        assert_eq!(plan.front.to_page, Affine::IDENTITY, "{colour:?}");
        let back_plan = plan.back.as_ref().unwrap();
        assert_eq!(back_plan.padding_rows, 0, "{colour:?}");
        assert_eq!(back_plan.to_page, Affine::IDENTITY, "{colour:?}");
        assert_eq!(
            render(&front, &plan, Face::Front).unwrap().pixels(),
            front.pixels(),
            "{colour:?}: the page is a copy of the frame"
        );
    }
}

#[test]
fn a_pale_stripe_in_the_last_rows_stays_on_the_page() {
    // A grey 230 or pale yellow stripe in the last eight rows of blank
    // paper is darker than PADDING_LUMA: not padding, so contained, and
    // every pixel of it is on the rendered page (render with and without).
    for colour in [[230, 230, 230, 255], [255, 255, 100, 255]] {
        let (marked, back) = pale_stripe_sheet(Some(colour));
        let (clean, _) = pale_stripe_sheet(None);
        let (plan, ratio) = kept(&marked, &clean, Some(&back));
        assert_eq!(plan.front.padding_rows, 0, "{colour:?}");
        assert!((ratio - 1.0).abs() < 1e-9, "{colour:?}: {ratio:.4}");
        let page = render(&marked, &plan, Face::Front).unwrap();
        let shown = page
            .pixels()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| **p == colour)
            .count();
        assert_eq!(shown, 640 * 8, "{colour:?}");
    }
}

#[test]
fn a_slope_of_print_alone_gives_no_angle() {
    // A black wedge along the left of a white frame: its edge slopes, but
    // nothing in front of it is backing.
    let (front, _) = frames(3300, WHITE, |y, f, _| {
        f[..8 + y * 32 / 3299].fill([0, 0, 0, 255]);
    });
    let plan = plan_sheet(&front, None, 300.0, None).unwrap();
    assert_eq!(plan.angle, 0.0);
    // The same slope with backing in front of it is an edge.
    let (front, _) = frames(3300, WHITE, |y, f, _| {
        f[..8 + y * 32 / 3299].fill(PLATE);
    });
    let plan = plan_sheet(&front, None, 300.0, None).unwrap();
    let expected = -(32.0_f64 / 3299.0).atan().to_degrees();
    assert!((plan.angle - expected).abs() < 0.05, "{}", plan.angle);
}

#[test]
fn a_block_pattern_in_the_backings_colours_is_not_backing() {
    // Rows below the paper of 10-pixel blocks alternating between two
    // levels with the backing's tint, on both faces.
    let pattern = |y: usize, f: &mut [[u8; 4]], b: &mut [[u8; 4]]| {
        if y >= 3260 {
            for (x, p) in f.iter_mut().enumerate() {
                *p = if x / 10 % 2 == 0 {
                    [40, 44, 44, 255]
                } else {
                    [150, 154, 154, 255]
                };
            }
            b.copy_from_slice(f);
        }
    };
    let (front, back) = frames(3300, WHITE, pattern);
    let (clean, _) = frames(3300, WHITE, |y, f, _| {
        if y >= 3260 {
            f.fill(PLATE);
        }
    });
    let (plan, ratio) = kept(&front, &clean, Some(&back));
    assert_eq!(plan.container, Container::Paper);
    assert!(ratio > 0.8, "{ratio:.3} of the pattern on the page");
    // Only the blocks at the frame's two edges, smooth inside and with
    // nothing beyond them, can pass for backing.
    let m = &plan.front.mask;
    for y in [3262_usize, 3280, 3298] {
        for x in 10..W - 10 {
            let (u, v) = plan.front.to_page.apply((x as f64 + 0.5, y as f64 + 0.5));
            assert_ne!(m.at(u as u32, v as u32), Cover::Backing, "({x}, {y})");
        }
    }
}

#[test]
fn a_narrow_document_far_from_the_frame_edges_gives_no_angle_and_is_kept() {
    // A strip 945 pixels wide, sloping 1 in 48, 700 pixels from the left
    // border: its edges are deeper than readings go (a known limit).
    let (front, _) = frames(3450, PLATE, |y, f, _| {
        let x = 700 + y / 48;
        if (200..2600).contains(&y) {
            f[x..x + 945].fill(WHITE);
        }
    });
    let clean = frames(3450, PLATE, |_, _, _| {}).0;
    let plan = plan_sheet(&front, None, 300.0, None).unwrap();
    assert_eq!(plan.angle, 0.0);
    assert_eq!(plan.container, Container::Natural);
    let (_, ratio) = kept(&front, &clean, None);
    assert!(ratio > 0.8, "{ratio:.3} of the strip on the page");
}

#[test]
fn the_check_counts_every_content_pixel_outside_along_a_border() {
    // A 200 x 100 plate whose last 10 rows land below a 200 x 90 page.
    let check = |marks: &[(usize, usize, [u8; 4])], padding_from: usize| {
        let mut px = PLATE.repeat(200 * 100);
        for &(x, y, p) in marks {
            px[(y * 200 + x) * 4..(y * 200 + x) * 4 + 4].copy_from_slice(&p);
        }
        let image = RgbaImage::new(200, 100, px).unwrap();
        let p = Pixels::of(&image);
        outside(&p, &Affine::IDENTITY, (200, 90), 1.0, &|_, y| {
            y >= padding_from
        })
    };
    let clean = check(&[], 100);
    assert_eq!(clean.pixels, 2000);
    assert_eq!((clean.not_backing, clean.window), (0, 0));
    assert!(clean.passes());
    // A dark mark half a pixel outside, across what were two bins.
    let dark = check(&[(31, 90, [0, 0, 0, 255]), (32, 90, [0, 0, 0, 255])], 100);
    assert!(
        dark.window >= CHECK_WINDOW_COUNT && !dark.passes(),
        "{dark:?}"
    );
    // One paper-bright pixel.
    let bright = check(&[(150, 99, [240, 240, 240, 255])], 100);
    assert_eq!(bright.paper_bright, 1);
    assert!(!bright.passes());
    // The same in the padding is not checked.
    let padding = check(&[(150, 99, [255, 255, 255, 255])], 95);
    assert_eq!(padding.pixels, 1000);
    assert!(padding.passes(), "{padding:?}");
}

// The transition into the padding, and the faint tint.

/// The levels of the six transition rows (300 dpi) from the plate up to
/// near-white: the first within [`BACKING_SMOOTH`] of the plate, the last
/// just darker than [`PADDING_LUMA`].
const BLEND: [u8; 6] = [100, 130, 160, 190, 220, 245];

/// A front `W` x `h` at 300 dpi: paper in rows `0..3290`, the plate below,
/// the six [`BLEND`] rows and then 8 rows of padding at the end; `edit(y,
/// row)` after. The back: the same paper and plate, no padding.
fn blended(h: usize, edit: impl Fn(usize, &mut [[u8; 4]])) -> (RgbaImage, RgbaImage) {
    frames(h, WHITE, |y, f, b| {
        if y >= 3290 {
            f.fill(PLATE);
            b.fill(PLATE);
        }
        if let Some(k) = (y + 14).checked_sub(h).filter(|&k| k < 6) {
            f.fill([BLEND[k], BLEND[k], BLEND[k], 255]);
        }
        if y + 8 >= h {
            f.fill([255; 4]);
        }
        edit(y, f);
    })
}

#[test]
fn a_transition_above_the_padding_does_not_force_a_reduction() {
    // Content ends at row 3290, inside a Letter page; the transition rows
    // (3316 to 3321) would reach beyond it.
    let (front, back) = blended(3330, |_, _| {});
    let plan = plan_sheet(&front, Some(&back), 300.0, None).unwrap();
    assert_eq!(plan.front.padding_rows, 8);
    assert_eq!(plan.front.transition_pixels, 6 * W as u64);
    assert_eq!(plan.back.as_ref().unwrap().transition_pixels, 0);
    assert_eq!(plan.class, Some(StandardSize::Letter));
    assert_eq!(plan.container, Container::Paper);
    assert_eq!(plan.refused, None);
    assert_eq!(plan.scale, 1.0);
    assert!(plan.front.outside.passes());
    assert_eq!(plan.front.outside.not_backing, 0);
    // Left outside, not painted: they render as they are where they land.
    let (_, v) = plan.front.to_page.apply((1000.5, 3321.5));
    assert!(v > f64::from(plan.size.1), "{v}");
    // On a natural page (a frame longer than Letter) they land inside the
    // page: scanned, not backing, in the mask.
    let (front, back) = blended(3400, |_, _| {});
    let plan = plan_sheet(&front, Some(&back), 300.0, None).unwrap();
    assert_eq!(plan.container, Container::Natural);
    assert_eq!(plan.front.transition_pixels, 6 * W as u64);
    assert_eq!(plan.front.to_page, Affine::IDENTITY);
    let m = &plan.front.mask;
    assert_eq!(m.at(1000, 3350), Cover::Backing);
    for y in 3386..3392 {
        assert_eq!(m.at(1000, y), Cover::Scanned, "{y}");
    }
    let page = render(&front, &plan, Face::Front).unwrap();
    assert_eq!(page.pixels(), front.pixels());
}

#[test]
fn a_mark_in_the_transition_under_paper_is_kept() {
    // A paper tab hangs from the sheet down to the transition (columns
    // 1000 to 1099, rows 3290 to 3315), with the plate under it in the
    // transition rows; a dark mark there, under the tab, is content.
    let tab = |mark: bool| {
        blended(3330, move |y, f| {
            if (3290..3316).contains(&y) {
                f[1000..1100].fill(WHITE);
            } else if (3316..3322).contains(&y) {
                f[1000..1100].fill(PLATE);
                if mark && (3318..3320).contains(&y) {
                    f[1010..1090].fill([0, 0, 0, 255]);
                }
            }
        })
    };
    let ((marked, back), (clean, _)) = (tab(true), tab(false));
    let (plan, ratio) = kept(&marked, &clean, Some(&back));
    assert!(ratio > 0.8, "{ratio:.3} of the mark on the page");
    assert_eq!(plan.container, Container::Paper);
    let transition = transition_of(&marked, Some(&back), 300.0);
    assert_eq!(plan.front.transition_pixels, transition.len() as u64);
    assert!(
        !transition
            .iter()
            .any(|&(x, y)| (1010..1090).contains(&x) && (3318..3320).contains(&y))
    );
    assert!(plan.front.transition_pixels > 0);
}

#[test]
fn a_mark_in_the_transition_where_the_back_shows_something_is_kept() {
    // A dark mark in the transition over the plate; the back shows a dot
    // at the mirrored place, so the mark is content.
    let mark = |y: usize, f: &mut [[u8; 4]]| {
        if (3318..3320).contains(&y) {
            f[1010..1090].fill([0, 0, 0, 255]);
        }
    };
    let (marked, back) = blended(3330, mark);
    let (clean, _) = blended(3330, |_, _| {});
    let (_, dotted) = frames(3330, WHITE, |y, _, b| {
        if y >= 3290 {
            b.fill(PLATE);
        }
        if (3318..3320).contains(&y) {
            b[W - 1090..W - 1010].fill([0, 0, 0, 255]);
        }
    });
    let (plan, ratio) = kept(&marked, &clean, Some(&dotted));
    assert!(ratio > 0.8, "{ratio:.3} of the mark on the page");
    let transition = transition_of(&marked, Some(&dotted), 300.0);
    assert_eq!(plan.front.transition_pixels, transition.len() as u64);
    assert!(
        !transition
            .iter()
            .any(|&(x, y)| (1010..1090).contains(&x) && (3318..3320).contains(&y))
    );
    // With nothing on the back the mark is part of the transition: left
    // out, and so outside the page.
    let plan = plan_sheet(&marked, Some(&back), 300.0, None).unwrap();
    assert_eq!(plan.front.transition_pixels, 6 * W as u64);
    assert_eq!(plan.scale, 1.0);
    let (_, v) = plan.front.to_page.apply((1050.5, 3318.5));
    assert!(v > f64::from(plan.size.1), "{v}");
}

#[test]
fn a_faintly_tinted_pixel_is_backing_only_when_very_smooth() {
    // A 64 x 64 field of `colour` with one pixel next to the middle one
    // brighter by `step`: whether the middle one is backing.
    let backing = |colour: [u8; 3], step: u8| {
        let [r, g, b] = colour;
        let mut px = [r, g, b, 255].repeat(64 * 64);
        let i = (32 * 64 + 33) * 4;
        for c in &mut px[i..i + 3] {
            *c = c.saturating_add(step);
        }
        let image = RgbaImage::new(64, 64, px).unwrap();
        Pixels::of(&image).backing(32, 32)
    };
    // The backing's tint: a step up to BACKING_SMOOTH.
    assert!(backing([100, 104, 104], 32));
    assert!(!backing([100, 104, 104], 33));
    // Red 1 under to 2 over green at brightness 80 to 140: a step up to
    // FAINT_TINT_SMOOTH (a uniform neutral grey there is backing too).
    for colour in [
        [110, 111, 112],
        [110, 110, 110],
        [112, 110, 111],
        [80, 80, 80],
    ] {
        assert!(backing(colour, 0), "{colour:?}");
        assert!(backing(colour, 10), "{colour:?}");
        assert!(!backing(colour, 11), "{colour:?}");
    }
    // Further from the tint, or darker or lighter: never.
    for colour in [
        [113, 110, 110],
        [110, 110, 123],
        [70, 70, 70],
        [150, 150, 150],
        [175, 175, 175],
        [40, 40, 40],
    ] {
        assert!(!backing(colour, 0), "{colour:?}");
    }
}

#[test]
fn a_neutral_grey_mark_on_the_backing_is_kept() {
    // A smooth grey mark of the faint tint's brightness below the paper:
    // its inside passes for backing, its rim does not, so it is content.
    for level in [90, 110, 140] {
        let mark = (1000, 3290, 18, 32, level);
        let back = frame(3330, 3260, &[]);
        let (_, ratio) = kept(
            &frame(3330, 3260, &[mark]),
            &frame(3330, 3260, &[]),
            Some(&back),
        );
        assert!(ratio > 0.8, "{level}: {ratio:.3} of the mark on the page");
    }
}
