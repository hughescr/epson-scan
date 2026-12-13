//! Blank apart from show-through: a side whose only "text" is the other side
//! of its sheet showing through the paper (`scand scan --blank-check
//! show-through`, the default).
//!
//! A side is judged against its partner (the other face of the same sheet)
//! by the run's own bleed-through step ([`sheets::clear_sheet`]: the same
//! rule of [`crate::bleed`], the same paint and the same check that every
//! removed word's place was painted), and what is left of it is judged by
//! the own-mark guard ([`guard`]) and the pixel rule ([`super::assess`]).
//! Fronts and backs are judged alike: a sheet fed the other way up has its
//! blank side in front. It is blank apart from show-through
//! ([`Check::Clean`]) only when all of these hold:
//!
//! 1. the two sides can be laid over each other exactly ([`judgeable`]: the
//!    same pixel size, Vision's pages that size, no orientation tag that
//!    turns either);
//! 2. Vision found at least one word on it, and the bleed-through rule
//!    confirmed at least one of them as show-through and removed it, with
//!    all of each removed word's place painted out: something places the
//!    other side's print behind it;
//! 3. on the page as scanned, every coherent group of pixels darker than
//!    the sheet's show-through relation predicts stays under the guard's
//!    size ([`GUARD_LEVEL`], [`GUARD_GROUP`]): its darkness is the other
//!    side's print showing through, inside the area the paint changes and
//!    outside it;
//! 4. the page as painted passes the pixel rule.
//!
//! The words the rule did not confirm as show-through do not count against
//! the side: the guard and the pixel rule decide what else is left.
//!
//! Anything else keeps the side: ink left over, a mark of its own, a side
//! or sheet that could not be judged (a decode or paint failure, a relation
//! that cannot be measured). [`drops`] then keeps both sides of a sheet
//! whose two sides are both clean, and a side whose partner is dropped by
//! another rule: this rule alone never takes a whole sheet.
//!
//! The guard is what protects a faint mark of the side's own (a pencilled
//! note, a light stamp, a scribble or signature) that the pixel rule's 80 %
//! of the paper does not see: the words the rule did not confirm do not
//! count, and a mark over the other side's print can be confirmed as
//! show-through with it and painted out, after which the pixel rule does not
//! see it; a mark that is no text is never read by Vision at all. Its limits
//! are measured on the synthetic duplex set (`DESIGN.md`, Bleed-through,
//! Blank backs of the synthetic set).
//!
//! [`may_be_show_through`] picks the sides worth judging before Vision or
//! the bleed-through step is run on them: a side with ink darker than any
//! show-through can be is kept at once.

use super::{Params, THUMB_SIDE, assess};
use crate::bleed::{self, Raster};
use crate::imageio::{DecodedImage, GrayImage, ImageHeader};
use crate::layout;
use crate::orient::Turn;
use crate::pipeline::crop::ImageIoCutter;
use crate::pipeline::sheets::{self, SideInput, SideResult};
use crate::vision;

/// The dark ratio of the pre-check ([`may_be_show_through`]): a pixel under
/// this share of the paper level is ink of the side's own. The bleed-through
/// rule takes a word for show-through only when its contrast is at most half
/// of the print behind it ([`bleed::Params::max_ratio`]), and print is at
/// most black, so show-through at most halves the paper level; 0.4 leaves a
/// tenth of the paper level (24 grey levels on white) for scanner noise. On
/// the synthetic duplex set the strongest show-through (strength 0.28) stays
/// above three quarters of the paper level, and black print is under a
/// quarter of it.
pub const SHOW_THROUGH_DARK_RATIO: f64 = 0.4;

/// The pixel rule's settings for the pre-check ([`may_be_show_through`]):
/// `params` with [`SHOW_THROUGH_DARK_RATIO`] in place of a larger dark
/// ratio.
#[must_use]
pub fn faint_params(params: &Params) -> Params {
    Params {
        dark_ratio: params.dark_ratio.min(SHOW_THROUGH_DARK_RATIO),
        ..*params
    }
}

/// Whether a side (its grey thumbnail) may be blank apart from show-through:
/// the pixel rule with [`faint_params`] calls it blank. A side the plain
/// pixel rule calls blank always may.
#[must_use]
pub fn may_be_show_through(thumb: &GrayImage, params: &Params) -> bool {
    assess(thumb, &faint_params(params)).is_blank()
}

/// What the check found on one side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Check {
    /// The words that count were show-through and the rest is blank paper.
    Clean,
    /// Vision found no word on it: nothing places the other side behind it.
    NoWords,
    /// Vision found words, but the rule confirmed none of them as
    /// show-through: nothing places the other side behind it.
    NoneConfirmed,
    /// Ink is left once the show-through is painted out.
    InkLeft,
    /// On the page as scanned, a coherent group of pixels is darker than
    /// the other side's print showing through accounts for ([`guard`]).
    OwnMarks,
    /// The side could not be judged (why; counts and kinds only).
    NotJudged(String),
}

impl Check {
    /// Whether the side is blank apart from show-through.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        matches!(self, Self::Clean)
    }

    /// Why a side is kept, in a few words (no page text); `None` for a
    /// clean side.
    #[must_use]
    pub fn kept_because(&self) -> Option<&'static str> {
        match self {
            Self::Clean => None,
            Self::NoWords => Some("no words to place the other side by"),
            Self::NoneConfirmed => Some("no word confirmed as show-through"),
            Self::InkLeft => Some("ink of its own"),
            Self::OwnMarks => Some("darkness show-through does not account for"),
            Self::NotJudged(_) => Some("could not be judged"),
        }
    }
}

/// What the own-mark guard ([`Cleared::own_marks`]) found on a side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Guard {
    /// It was not asked: the outcome did not depend on it.
    NotRun,
    /// No mark of the side's own.
    Clear,
    /// A mark the show-through does not account for.
    Marks,
    /// The show-through relation could not be measured.
    Failed,
}

/// A side's check with the counts behind it, for the log (counts only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SideCheck {
    /// What the check found.
    pub check: Check,
    /// Vision's words on the side that the bleed-through rule confirmed as
    /// show-through (0 when its sheet was not cleared).
    pub confirmed: usize,
    /// What the own-mark guard found.
    pub guard: Guard,
}

impl SideCheck {
    /// `check`, with no word confirmed and no guard: a side whose sheet was
    /// not cleared.
    #[must_use]
    pub fn without_counts(check: Check) -> Self {
        Self {
            check,
            confirmed: 0,
            guard: Guard::NotRun,
        }
    }
}

/// The guard's level: a pixel whose darkness on the page as scanned is at
/// least this many grey levels over what the other side's print showing
/// through accounts for (as a 3 x 3 mean, [`guard::Residual`]) counts
/// towards a mark of the side's own. Chosen on the 228 sheets of the
/// synthetic duplex set: of the levels 6 to 15, the one with the widest gap
/// between the largest group on a blank back the rule would drop (24
/// working pixels) and the smallest on a back with a mark of its own of 15
/// grey levels or more (33); see `DESIGN.md`, Bleed-through, Blank backs
/// of the synthetic set.
pub const GUARD_LEVEL: f32 = 9.0;

/// The guard's size: a coherent group of at least this many working pixels
/// (150 dpi, about 0.8 mm² in all) at [`GUARD_LEVEL`] keeps the side. In
/// the middle of that gap, rounded down (towards keeping).
pub const GUARD_GROUP: usize = 28;

/// The check of one side from what the bleed-through step did to it
/// (`result`). `own_marks` is the guard: whether the page as scanned holds a
/// mark the show-through does not account for ([`Cleared::own_marks`]);
/// `remaining_blank` judges the page as painted (its encoded bytes) by the
/// pixel rule. Each is asked only when the outcome depends on it, the guard
/// first. A word the rule did not confirm as show-through does not count
/// against the side.
pub fn check_side(
    result: &SideResult,
    own_marks: impl FnOnce() -> Result<bool, String>,
    remaining_blank: impl FnOnce(&[u8]) -> Result<bool, String>,
) -> Check {
    if let Some(why) = &result.report.skipped {
        return Check::NotJudged(why.clone());
    }
    // A word the rule confirmed whose place was not all painted: what the
    // paint left of the side is not what the rule judged.
    if result.report.kept_unpainted > 0 {
        return Check::NotJudged("a removed word's place was not all painted".to_owned());
    }
    if result.removed.is_empty() {
        return Check::NoWords;
    }
    if !result.removed.iter().any(|&removed| removed) {
        return Check::NoneConfirmed;
    }
    let Some(painted) = &result.painted else {
        return Check::NotJudged("the page was not painted".to_owned());
    };
    match own_marks() {
        Ok(false) => {}
        Ok(true) => return Check::OwnMarks,
        Err(why) => return Check::NotJudged(why),
    }
    match remaining_blank(&painted.bytes) {
        Ok(true) => Check::Clean,
        Ok(false) => Check::InkLeft,
        Err(why) => Check::NotJudged(why),
    }
}

/// Whether an encoded page passes the pixel rule with `params`.
///
/// # Errors
/// The decoder's or the thumbnail's error, as text.
pub fn passes_pixel_rule(bytes: &[u8], params: &Params) -> Result<bool, String> {
    let image = DecodedImage::decode(bytes).map_err(|e| e.to_string())?;
    let thumb = image
        .thumbnail_gray(THUMB_SIDE)
        .map_err(|e| e.to_string())?;
    Ok(assess(&thumb, params).is_blank())
}

/// Whether the two sides of a sheet (`files` as scanned, `pages` Vision's
/// pages of them) can be laid over each other exactly for the drop
/// decision: each file's header readable and without an orientation tag
/// that turns or mirrors it, both files of the same pixel size, and each of
/// Vision's pages of its file's size. The pipeline's bleed-through step
/// tolerates sizes that differ a little (it only paints); a side is not
/// dropped on such a sheet.
///
/// # Errors
/// Why not (kinds only).
pub fn judgeable(files: [&[u8]; 2], pages: [&vision::Page; 2]) -> Result<(), String> {
    let mut sizes = [(0, 0); 2];
    for (k, bytes) in files.iter().enumerate() {
        let header =
            ImageHeader::read(bytes).map_err(|_| "a side's header could not be read".to_owned())?;
        if header.orientation.is_some_and(|tag| tag != 1) {
            return Err("a side has an orientation tag".to_owned());
        }
        if (pages[k].width, pages[k].height) != (header.width, header.height) {
            return Err("Vision's page is not its side's size".to_owned());
        }
        sizes[k] = (header.width, header.height);
    }
    if sizes[0] != sizes[1] {
        return Err("the sides differ in size".to_owned());
    }
    Ok(())
}

/// Whether a side's residual ([`guard::Residual`]) holds a mark of its own:
/// a coherent group of at least [`GUARD_GROUP`] working pixels that is
/// [`GUARD_LEVEL`] or more darker than its show-through relation accounts
/// for, inside the area the paint changes or outside it.
#[must_use]
pub fn holds_marks(residual: &guard::Residual) -> bool {
    let groups = residual.largest(GUARD_LEVEL);
    groups.painted.max(groups.unpainted) >= GUARD_GROUP
}

/// A sheet cleared for the check ([`clear`]): each side's result, and the
/// two sides' working rasters (front, back; each in its file's frame) when
/// both were made.
pub struct Cleared {
    /// Front, back.
    pub results: [SideResult; 2],
    rasters: Option<[Raster; 2]>,
}

impl Cleared {
    /// The guard of side `k` (0 front, 1 back): whether its page as scanned
    /// holds a coherent group of at least [`GUARD_GROUP`] working pixels
    /// that is [`GUARD_LEVEL`] or more darker than its show-through relation
    /// accounts for ([`guard`]), with `params`' margin left out.
    ///
    /// # Errors
    /// The relation cannot be measured: no rasters, no consistent shift of
    /// the side's removed words, too little print behind it.
    pub fn own_marks(&self, k: usize, params: &Params) -> Result<bool, String> {
        self.residual(k, params).map(|r| holds_marks(&r))
    }

    /// What side `k`'s page as scanned leaves unexplained by its
    /// show-through relation ([`guard::Residual`]), for the guard and for
    /// measuring it.
    ///
    /// # Errors
    /// As [`Cleared::own_marks`].
    pub fn residual(&self, k: usize, params: &Params) -> Result<guard::Residual, String> {
        let rasters = self
            .rasters
            .as_ref()
            .ok_or_else(|| "the sheet was not judged".to_owned())?;
        let result = &self.results[k];
        let shift = guard::side_shift(&result.verdicts, &result.removed)
            .ok_or_else(|| "the removed words do not agree on a shift".to_owned())?;
        let painted = result.painted.as_ref().map_or(&[][..], |p| &p.painted[..]);
        guard::Residual::measure(&rasters[k], &rasters[1 - k], shift, painted, params.margin)
    }
}

/// Both sides of one sheet cleared as a run clears them: `files` as scanned
/// (front, back; the frame the mirror is taken in, no turn), `pages`
/// Vision's pages of them, `dpi` the scan resolution, with the bleed-through
/// rule's default thresholds and the page painted; with the rasters the
/// guard measures on.
#[must_use]
pub fn clear(files: [&[u8]; 2], pages: [&vision::Page; 2], dpi: f64) -> Cleared {
    let layout = layout::Options::default();
    let settings = sheets::Settings {
        cutter: &ImageIoCutter,
        dpi,
        layout: &layout,
        params: bleed::Params::default(),
        paint: true,
    };
    let input = |k: usize| SideInput {
        file: files[k],
        shown: files[k],
        page: pages[k],
        turn: Turn::None,
    };
    let (results, rasters) = sheets::clear_sheet_with_rasters([input(0), input(1)], &settings);
    Cleared { results, rasters }
}

/// Both sides of one sheet checked: a sheet that is not [`judgeable`] is not
/// judged; else the sheet [`clear`]ed, and each side [`check_side`]d with its
/// guard and the pixel rule's `params`; with the count of each side's words
/// confirmed as show-through and what its guard found.
#[must_use]
pub fn check_sheet(
    files: [&[u8]; 2],
    pages: [&vision::Page; 2],
    dpi: f64,
    params: &Params,
) -> [SideCheck; 2] {
    if let Err(why) = judgeable(files, pages) {
        return [0, 1].map(|_| SideCheck::without_counts(Check::NotJudged(why.clone())));
    }
    let cleared = clear(files, pages, dpi);
    [0, 1].map(|k| {
        let guard = std::cell::Cell::new(Guard::NotRun);
        let result = &cleared.results[k];
        let check = check_side(
            result,
            || {
                let marks = cleared.own_marks(k, params);
                guard.set(match marks {
                    Ok(true) => Guard::Marks,
                    Ok(false) => Guard::Clear,
                    Err(_) => Guard::Failed,
                });
                marks
            },
            |bytes| passes_pixel_rule(bytes, params),
        );
        SideCheck {
            check,
            confirmed: result.removed.iter().filter(|&&removed| removed).count(),
            guard: guard.get(),
        }
    })
}

/// One side checked, with its partner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Judged {
    /// The side (any numbering the caller uses for sides).
    pub side: usize,
    /// The other face of its sheet.
    pub partner: usize,
    /// What the check found.
    pub check: Check,
}

/// The sides of `judged` to drop as blank apart from show-through: each
/// clean side whose partner stays, that is, whose partner is not in
/// `dropped` (the sides dropped by another rule) and is not clean itself
/// (both sides of a sheet clean keeps both). In the order of `judged`, each
/// side once.
#[must_use]
pub fn drops(judged: &[Judged], dropped: &[usize]) -> Vec<usize> {
    let clean = |side: usize| judged.iter().any(|j| j.side == side && j.check.is_clean());
    let mut out: Vec<usize> = Vec::new();
    for j in judged {
        if j.check.is_clean()
            && j.side != j.partner
            && !dropped.contains(&j.side)
            && !dropped.contains(&j.partner)
            && !clean(j.partner)
            && !out.contains(&j.side)
        {
            out.push(j.side);
        }
    }
    out
}

pub mod guard;
#[cfg(test)]
mod tests;
