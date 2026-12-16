//! Folds of a duplex sheet, found from the lighting of both faces, and the
//! dark pixels of the blank rule ([`crate::blank::assess`]) that a crease's
//! shading explains.
//!
//! A folded sheet that is otherwise blank is kept by the blank rule because
//! its creases cast thin shadows across the page: a few hundred thumbnail
//! pixels 47 or more levels under the paper. How many depends on how the
//! fold stands open under the lamp (the same crease gave 459, 10 and 321
//! dark pixels in three feeds), so a crease cannot be found by counting dark
//! pixels. It is found as a **lighting step**: the paper on one side of the
//! line is brighter than on the other, on both faces of the sheet, at the
//! same (mirrored) place.
//!
//! Nothing here changes a pixel or decides a page. [`detect`] finds folds;
//! [`attribute`] (or [`attribute_sheet`]) splits a face's dark pixels, as
//! the blank rule counts them on the same image with the same [`Params`],
//! into crease and the rest; [`Attribution::remaining`] is the blank rule's
//! count without the creases.
//!
//! # Finding a fold ([`detect`])
//!
//! Both faces are grey pictures of the same frame at the same resolution
//! (the blank rule's thumbnail, about 127 dpi, in practice); the back is
//! mirrored left to right so that a point of the sheet has the same
//! coordinates on both. Folds across the feed (rows) and along it (columns)
//! are sought alike, the second on the transposed pictures.
//!
//! 1. **Profiles.** The paper's extent along the fold is split into ten
//!    sections. In each, every row's 90th percentile level is the paper's
//!    lighting there: text, rules and crease specks are darker than it and
//!    do not move it.
//! 2. **Steps.** At each row, the median of the profile over 3 mm after the
//!    row minus that over 3 mm before it, leaving 1 mm each side out (the
//!    crease's core). A flank more than a quarter under the paper floor (the
//!    blank rule's dark ratio of the page's paper level) is print, not
//!    lighting: no step there.
//! 3. **Both faces.** A section supports a line at a row when both faces
//!    step at least 4 levels the same way there (the back within 0.85 mm,
//!    10 scan pixels at 300 dpi, of the front), and the weaker face's step
//!    is at least 0.3 of the stronger's (a printed band's show-through gives
//!    the other face a tenth to a quarter of the print face's step).
//!    Measured on 47 real folds in five sets: steps of 10 to 47 levels on
//!    each face, always the same sign on both faces (the sign reverses when
//!    the stack is turned over), weaker face 0.6 to 1.0 of the stronger.
//! 4. **Lines.** Every straight line within 3 degrees of the axis is
//!    scored by its supporting sections; from the best, each section's
//!    step is followed within 2 mm and a quadratic (slant and bow) is fitted
//!    with outliers (0.8 mm) dropped. A fold needs at least 7 supporting
//!    sections and 80 % of the sections where both faces are paper, both
//!    end sections (unless print covers one), the same step sign along its
//!    length, and a median step of at least 8 levels. The end sections
//!    matter: text lines and their show-through line up on both faces too,
//!    but stop at the margins; a crease runs from edge to edge. Folds of one
//!    axis lie at least 15 mm apart; at most four.
//!
//! # Telling crease pixels from marks ([`attribute`])
//!
//! For each fold and face, the face is sampled across the fold's trace in
//! every column of the fold's extent, and the crease is followed column by
//! column (each column's smoothed cross-section matched to the fold's,
//! within 1.2 mm, the shifts smoothed along the fold). Then:
//!
//! - **Band.** The fold's cross-section (median over the columns) is the
//!   crease's measured shading profile; its lower decile shows the line of
//!   the crease's sparse dark dashes, which the median does not. The band
//!   is the offsets about each one's darkest point where it lies at least 3
//!   levels under the plain paper on that side (flanks 1.5 mm wide beyond),
//!   widened by 0.2 mm, at most 3 mm each side, the two joined. Measured on
//!   the real blank faces: shading 15 to 44 levels deep, bands 3 to 5.4 mm
//!   wide in all, the dark side of the lighting step being the wide one
//!   (the 3 mm bound reached on one side of most). Outside the band nothing
//!   is crease.
//! - **Consistent with the shading.** The crease's smooth shading at each
//!   place is the running median along the fold (4 mm each way) at the same
//!   offset. A dark pixel in the band is crease if it is at most 3.5 robust
//!   standard deviations of the band's texture darker than that shading (at
//!   the darkest of the neighbouring offsets), the allowance kept between
//!   8 and 24 levels (measured texture 4 to 10 levels at quality 50, so 16
//!   to 24). A stroke crossing the fold, a tick, a dot or text is far darker
//!   than the median along the fold, which ignores it.
//! - **Not its own shading.** The dark pixels must not have made that
//!   shading: the running median of the pixels the blank rule does not
//!   count as dark (same window) may lie at most the allowance above it.
//!   A dashed rule along the fold whose dashes cover most of the window is
//!   its own median; the paper between its dashes lies far above it (a
//!   rule at 175 dashed 18 on, 6 off, along a fold with no shadow valley:
//!   1451 of its 1503 dark pixels were taken for crease before).
//! - **Darker than the shading allows,** a pixel is counted (see below).
//! - **A line along the fold** pulls the running median with it. So in each
//!   column the smoothed shading's darkest point is compared with the
//!   fold's: darker by more than 4 robust deviations of that comparison
//!   along the fold (8 to 20 levels) plus 1.5 times what the other face
//!   departs there (either way: a crease deeper here is deeper or lighter
//!   on both faces; ink shows through at a quarter at most) vetoes the
//!   column. A band darker than 0.6 of the paper, smoothed, is print and
//!   vetoes it too.
//! - **Marks are whole.** A dark group (8-connected) that holds any pixel
//!   not explained, or is longer than 25 mm (real crease dashes are 1 to 5
//!   mm), is given back to the count entire; so is every explained pixel
//!   within 0.5 mm of a dark pixel that is not explained. When in doubt the
//!   pixel is counted. A caller that knows other causes (the joint blank
//!   decision: show-through, scanner backing) passes the faces with those
//!   pixels lifted ([`attribute_sheet_explained`]): a dark pixel they
//!   explain is never crease and no mark, so a ghost or the backing
//!   touching a crease does not give it back.
//!
//! # Dashes darker than the shading: not explained
//!
//! The dark dashes along a real crease that are darker than the shading
//! allows stay counted, even where the other face shows a dark feature at
//! the same place. Taking that as a witness (the other face at least as
//! dark beyond its own shading, 0.4 mm each way) was the rule before; it
//! was dropped because the other face's own print witnesses too: in the
//! injection test (`examples/folds.rs --inject`) on one ten-sheet set it
//! explained 97 of 562 and 81 of 728 pixels of a one-faced dotted line on
//! the core at 40 and 60 levels and took one marked side under the limit
//! at each strength, while on the real blank sides it explained at most 9
//! pixels more (no verdict changed). Without it, over 32 cases (the folded
//! and three ten-sheet sets, the mark's ghost at 30 % on the other face), no
//! pixel of a dash, dot, dashed or dotted line on the core is taken for
//! crease at 60 levels or more (6 of 3921 at 40), and the only marked side
//! that falls under the limit carries a 1-pixel line along the core at 25
//! levels, which flat paper would not count at all.
//!
//! A looser test was measured and rejected too: a dash on the core
//! (within 0.4 mm of the darkest point of the smoothed cross-section)
//! explained when its dark group's darkness beyond the shading is matched
//! on the other face, at the registered place, to at least a share of it.
//! On the real blank sides the groups' matched share spreads from 0 to 0.9
//! with no gap (median about 0.4): crease dashes are only partly two-faced
//! pixel for pixel. At a share of 0.5 it took the remainder of the worst
//! folded blank side only from 496 to 417 (limit 134; most of that side is
//! an open crease's continuous shadow line, its groups at 0.47 and 0.68),
//! while in the injection test (`examples/folds.rs --inject` on the three
//! folded sets, the mark's ghost at 30 % on the other face) it explained
//! 1.5 to 31 % of the pixels of a one-faced printed dashed or dotted line
//! lying on the core (740 of 2699 at 25 levels) against 0 to 9 % without
//! it, and let two marked sides fall under the limit. A one-faced dash on the core meets the other
//! face's own crease dashes there, so the match cannot tell them apart; the
//! side is kept instead.
//!
//! # An open crease's continuous line: not explained
//!
//! Tried and rejected (2026-12-15): a dark group left unexplained, within 3
//! pixels of the core of a fold across the feed along its whole length, at
//! most 4 pixels thick, at least 5 mm long, on sections both faces
//! support, where the other face's local shading departs from its fold's
//! cross-section by at least 0.45 of this face's departure, and no deeper
//! than 80 levels under the flank, taken for crease. On the worst folded
//! blank side (its upper crease standing open: 327 of its 482 remaining
//! pixels on that line, 133 at the left end of the lower fold, 22
//! elsewhere) it took 244 (482 to 238, limit 134: still kept, and a perfect
//! rule for that line would leave 155). In the injection test
//! (`examples/folds.rs --inject --ghost 0.3`, the three folded and three
//! ten-sheet sets, pixels summed over 32 trials) it took more of marks at
//! 40 levels and above: a 40 mm line on the core 36 to 379 pixels (1 px
//! wide) and 161 to 554 (2 px) at
//! 40, a full-width rule 3381 to 4986 at 40, a 1 mm on / 1 mm off dashed
//! line 0 to 25 at 60, 100 and 140, a 3 mm dash 0 to 15 at 40 to 140; and
//! it took 197 and 216 pixels of two content sides. The variant that asked
//! the other face *not* to darken there (no ghost) took nothing on that
//! side: its other face departs by 19 to 31 levels along the line, as the
//! ghost of an ink line at 30 % does. The line is 40 to 75 levels deep,
//! the darkness of ordinary pencil, so neither face's darkness nor the
//! other face's response tells it from a line drawn along the crease.
//!
//! Known limits: a mark no darker than the crease's own core lying exactly
//! on it is indistinguishable from the crease; a mark too faint to be dark
//! on flat paper (under about 47 levels) may be explained where it adds to
//! a crease's shading; a fold whose lighting steps less than 8 levels, or a
//! side without its partner, is not found, and its crease is counted. The
//! shading of a fold that stands far open at one edge (a sharp continuous
//! line instead of shading) stays counted.

use crate::blank::Params;
use crate::imageio::GrayImage;

mod attribute;
mod detect;
mod plane;
#[cfg(test)]
mod tests;

pub use attribute::{
    Attribution, CreaseMeasure, PixelClass, attribute, attribute_sheet, attribute_sheet_explained,
};

use plane::Plane;

/// The direction a fold runs in the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    /// Across the feed: a line of nearly constant row.
    Across,
    /// Along the feed: a line of nearly constant column.
    Along,
}

/// One face of a sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Face {
    /// The front (odd side), as scanned.
    Front,
    /// The back (even side), as scanned (not mirrored).
    Back,
}

/// The relief a face shows at a fold's core, on top of its lighting step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Relief {
    /// A shadow line: the core darker than the step between the flanks.
    Valley,
    /// A highlight: the core lighter.
    Ridge,
    /// Neither by more than [`RELIEF_LEVELS`].
    Flat,
}

/// The least departure, in levels, of a fold's core from its lighting step
/// for [`FaceShading::relief`] to call it a valley or a ridge.
pub const RELIEF_LEVELS: f64 = 3.0;

/// How a face's paper is lit at a fold, in grey levels, medians over the
/// fold's supporting sections.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceShading {
    /// Paper level after the line minus before it (in the turned frame of
    /// the axis, the back mirrored: increasing row for `Across`).
    pub step: f64,
    /// The core's largest departure from the straight line between the two
    /// flanks: negative a shadow (valley), positive a highlight (ridge).
    pub dip: f64,
}

impl FaceShading {
    /// The core's relief.
    #[must_use]
    pub fn relief(&self) -> Relief {
        if self.dip <= -RELIEF_LEVELS {
            Relief::Valley
        } else if self.dip >= RELIEF_LEVELS {
            Relief::Ridge
        } else {
            Relief::Flat
        }
    }
}

/// Whether one section of the fold's length is supported on both faces.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SectionSupport {
    /// Start, as a fraction of the dimension along the fold.
    pub start: f64,
    /// End, likewise.
    pub end: f64,
    /// Both faces step at the trace here.
    pub supported: bool,
}

/// A fold found on both faces.
#[derive(Debug, Clone, PartialEq)]
pub struct Fold {
    /// Which way it runs.
    pub axis: Axis,
    /// Where it crosses the middle of the paper, as a fraction of the length
    /// across it (of the height for `Across`), on the front.
    pub position: f64,
    /// Its angle to the axis, degrees.
    pub slope_deg: f64,
    /// How far its middle departs from the chord through its ends, mm.
    pub bow_mm: f64,
    /// The stretch of the paper it is followed over, fractions along it.
    pub extent: (f64, f64),
    /// 0 to 1: the share of sections supporting it, times its median step
    /// against 12 levels (at most 1).
    pub confidence: f64,
    /// Supporting sections, of all sections.
    pub support: (usize, usize),
    /// Where the back shows it relative to the front, mm along the normal.
    pub offset_mm: f64,
    /// The front's shading.
    pub front: FaceShading,
    /// The back's shading.
    pub back: FaceShading,
    curve: [f64; 3],
    centre: f64,
    offset: f64,
    sections: Vec<SectionSupport>,
}

impl Fold {
    /// The sections along the fold and whether each supports it.
    #[must_use]
    pub fn sections(&self) -> &[SectionSupport] {
        &self.sections
    }

    /// The trace on `face` at `t`, a fraction along the fold: its place
    /// across the fold as a fraction of that length. Both in the turned
    /// frame of the axis with the back mirrored left to right (for
    /// `Across` on the back, `t` counts from the image's right edge).
    #[must_use]
    pub fn trace(&self, face: Face, t: f64) -> f64 {
        let d = t - self.centre;
        let u = self.curve[0] + self.curve[1] * d + self.curve[2] * d * d;
        match face {
            Face::Front => u,
            Face::Back => u + self.offset,
        }
    }
}

/// The folds of a sheet from its two faces as scanned (the back is mirrored
/// here), each a grey picture of the same size at `dpi`. None if the sizes
/// differ.
#[must_use]
pub fn detect(front: &GrayImage, back: &GrayImage, dpi: f64) -> Vec<Fold> {
    if front.width() != back.width()
        || front.height() != back.height()
        || dpi.is_nan()
        || dpi <= 0.0
    {
        return Vec::new();
    }
    let mut out = Vec::new();
    for axis in [Axis::Across, Axis::Along] {
        let f = Plane::oriented(front, axis, false);
        let b = Plane::oriented(back, axis, true);
        out.extend(detect::detect_axis(&f, &b, dpi, axis));
    }
    out
}

/// The blank rule's dark-pixel count on `image` (the face `face` of a
/// sheet, `other` its partner) without the pixels the creases of `folds`
/// explain, and the interior it is out of: what [`crate::blank::assess`]
/// would see with the creases taken out. See [`attribute`].
#[must_use]
pub fn dark_without_creases(
    image: &GrayImage,
    other: &GrayImage,
    face: Face,
    folds: &[Fold],
    dpi: f64,
    params: &Params,
) -> (u64, u64) {
    let at = attribute(image, other, face, folds, dpi, params);
    (at.remaining(), at.interior)
}
