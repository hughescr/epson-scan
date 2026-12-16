//! The joint blank decision of a duplex sheet in the blank check
//! ([`crate::sheetblank::judge_sheet`]): which of its faces are dropped,
//! and the decision for the sheets that were not placed on their pages.
//!
//! The joint decision judges the pages every reader reads: with
//! `--bleed-through remove` the other face's show-through removed
//! ([`crate::showthrough`]), else as scanned. Its "blank" is necessary for
//! a face to be dropped, and never enough: every protection of the
//! per-side check still runs on the same pages and can keep it. The
//! decision can only add drops of faces that the per-side check kept
//! solely for dark pixels it explains (the scanner's backing, a crease).
//! In order:
//!
//! 1. **Decision.** A face the decision does not call blank is kept.
//! 2. **Production count** ([`Production`]). The production pixel rule's
//!    dark pixels (on the page the readers read) less those the decision
//!    explained (backing, crease) must be under the limit, both as the
//!    rule's own fraction of its interior and as a count under the
//!    decision's limit: whatever the production thumbnail sees and the
//!    decision does not account for keeps the face (a coloured stamp the
//!    decision's luma does not count, for one). A face the production rule
//!    cannot measure, or that is not paper to it, is kept.
//! 3. **Vision**, in the modes where the per-side check asks it
//!    ([`decide`]), with that check's logic: `--blank-check ocr`, or
//!    `show-through` with `--bleed-through keep`: any word keeps the face.
//!    `show-through` with `--bleed-through remove`: a face with no words
//!    goes; one with words goes only if the show-through check
//!    ([`crate::blank::show_through::check_sheet`]) confirms some of them
//!    as the other face showing through and the own-mark guard finds no
//!    mark of its own; ink left on the painted page is no veto here, since
//!    step 2 has measured it against what the decision explains. Such a
//!    face then also keeps the show-through rule's partner rule
//!    ([`crate::blank::show_through::drops`]): it stays if its other face
//!    is dropped, or is blank apart from show-through too. A face Vision
//!    could not read is kept. `pixels` asks Vision nothing.
//! 4. **Bytes** (in the job): both faces' side files must still be the
//!    bytes the decision judged (and a page Vision read the bytes it read)
//!    when the drop is committed, or neither face is dropped.
//!
//! A face Vision clears goes as blank, or as blank apart from
//! show-through when the plain rule on its page as scanned would have kept
//! it (the removal made it blank).

use std::collections::HashMap;

use super::{Judgement, Measured, judge, judge_decoded, judging, reuse};
use crate::blank::{self, show_through};
use crate::imageio::{DecodedImage, ImageHeader, RgbaImage};
use crate::pipeline::place::{self, Judged};
use crate::sheetblank::{self, FaceVerdict};
use crate::spool::{MAX_PIXELS, SideRecord};

/// What the production pixel rule ([`super::judge`], on the page every
/// reader reads) says of a face the joint decision judged.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Production {
    /// It could not run (why; a kind, no page content).
    Failed(String),
    /// No interior to measure, or not paper.
    NotPaper,
    /// What it counted.
    Counted {
        /// Its own verdict: a blank candidate.
        blank: bool,
        /// Its dark pixels, and of them those that the joint decision's
        /// explained pixels (backing, crease) do not cover.
        dark: u64,
        unexplained: u64,
        /// The unexplained pixels are under the limit: as the rule's own
        /// fraction of its interior and under the decision's limit.
        passes: bool,
    },
}

impl Production {
    /// The production rule's `measured` verdict set against `face`'s
    /// explained pixels, with the run's `params`.
    pub(super) fn of(face: &FaceVerdict, measured: &Measured, params: &blank::Params) -> Self {
        let (blank, dark_fraction) = match measured.plain {
            blank::Verdict::Blank { dark_fraction, .. } => (true, dark_fraction),
            blank::Verdict::Keep(blank::KeepReason::Ink { dark_fraction, .. }) => {
                (false, dark_fraction)
            }
            blank::Verdict::Keep(_) => return Self::NotPaper,
        };
        if measured.interior == 0 {
            return Self::NotPaper;
        }
        // Thumbnail pixel counts, far inside f64's exact range; the
        // fraction was a count over the interior.
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let dark = (dark_fraction * measured.interior as f64).round() as u64;
        let explained = face.backing.saturating_add(face.crease);
        let unexplained = dark.saturating_sub(explained);
        #[allow(clippy::cast_precision_loss)]
        let passes = (unexplained as f64 / measured.interior as f64) < params.max_dark_fraction
            && (unexplained as f64) < face.limit;
        Self::Counted {
            blank,
            dark,
            unexplained,
            passes,
        }
    }

    /// Why it keeps the face, if it does.
    fn veto(&self) -> Option<String> {
        match self {
            Self::Failed(why) => Some(format!(
                "kept: vetoed by the production pixel rule (it could not run: {why})"
            )),
            Self::NotPaper => {
                Some("kept: vetoed by the production pixel rule (no paper to measure)".to_owned())
            }
            Self::Counted { passes: true, .. } => None,
            Self::Counted {
                dark, unexplained, ..
            } => Some(format!(
                "kept: vetoed by the production pixel rule ({unexplained} of its {dark} dark \
                 pixels not explained)"
            )),
        }
    }
}

/// A jointly judged sheet: its front's and back's indices, whether the
/// decision calls each face blank, the production rule on each, and
/// whether each was blank only once its show-through was removed (the
/// plain rule on its page as scanned keeps it).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Sheet {
    pub front: usize,
    pub back: usize,
    pub blank: [bool; 2],
    pub production: [Production; 2],
    pub show_through: [bool; 2],
}

impl Sheet {
    /// Each face with its other face and its position on the sheet.
    fn faces(&self) -> [(usize, usize, usize); 2] {
        [(self.front, self.back, 0), (self.back, self.front, 1)]
    }
}

/// Whether a face the decision judged was blank only once its
/// show-through was removed: its page as scanned is not blank to the
/// plain rule.
pub(super) fn through_removal(face: &FaceVerdict) -> bool {
    face.scanned.is_some_and(|v| !v.is_blank())
}

/// The faces of `sheets` that the decision and the production count let
/// go to the vetoes after them (in the order of `sheets`), and why each
/// other face is kept.
pub(super) fn candidates(sheets: &[Sheet]) -> (Vec<usize>, HashMap<usize, String>) {
    let mut out = Vec::new();
    let mut why: HashMap<usize, String> = HashMap::new();
    for sheet in sheets {
        for (side, _, k) in sheet.faces() {
            let kept = if sheet.blank[k] {
                sheet.production[k].veto()
            } else {
                Some("kept: not blank".to_owned())
            };
            match kept {
                Some(reason) => {
                    why.insert(side, reason);
                }
                None => out.push(side),
            }
        }
    }
    (out, why)
}

/// What the Vision step says of a candidate face.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Confirm {
    /// Nothing keeps it: Vision is not asked (`pixels`), or found no word.
    Clear,
    /// Vision found words, and the show-through check confirmed them as
    /// the other face showing through with no mark of its own; whether
    /// that check found its other face blank apart from show-through too.
    ShowThrough { other_clean: bool },
    /// Kept, and why.
    Veto(String),
}

/// The faces of `sheets` to drop as blank and as blank apart from
/// show-through (each in the order of `sheets`), of the `candidates`
/// ([`candidates`]) and what Vision says of each (`confirm`); `why` gets
/// the reason of every candidate. A face Vision clears is dropped as
/// blank, or as blank apart from show-through when it was blank only once
/// its show-through was removed ([`Sheet::show_through`]); a face the
/// show-through check confirms goes as blank apart from show-through,
/// unless its other face is dropped, confirmed too, or clean to that check.
pub(super) fn decide(
    sheets: &[Sheet],
    candidates: &[usize],
    confirm: &dyn Fn(usize) -> Confirm,
    why: &mut HashMap<usize, String>,
) -> (Vec<usize>, Vec<usize>) {
    let mut blank = Vec::new();
    let mut show = Vec::new();
    let mut confirmed: Vec<(usize, usize, bool)> = Vec::new();
    for sheet in sheets {
        for (side, partner, k) in sheet.faces() {
            if !candidates.contains(&side) {
                continue;
            }
            match confirm(side) {
                Confirm::Clear => {
                    if sheet.show_through[k] {
                        show.push(side);
                        why.insert(side, "dropped: blank apart from show-through".to_owned());
                    } else {
                        blank.push(side);
                        why.insert(side, "dropped: blank".to_owned());
                    }
                }
                Confirm::ShowThrough { other_clean } => {
                    confirmed.push((side, partner, other_clean));
                }
                Confirm::Veto(reason) => {
                    why.insert(side, reason);
                }
            }
        }
    }
    let both: Vec<usize> = confirmed.iter().map(|&(side, ..)| side).collect();
    for (side, partner, other_clean) in confirmed {
        let reason = if blank.contains(&partner) || show.contains(&partner) {
            "kept: vetoed by the show-through rule (its other side is dropped)"
        } else if other_clean || both.contains(&partner) {
            "kept: vetoed by the show-through rule (its other side is blank apart from \
             show-through too)"
        } else {
            show.push(side);
            "dropped: blank apart from show-through"
        };
        why.insert(side, reason.to_owned());
    }
    (blank, show)
}

/// The Vision step's answer on a candidate face from its show-through
/// check (`check`, with the check of its other face, `other`).
pub(super) fn confirm_by_check(
    check: &show_through::Check,
    other: &show_through::Check,
) -> Confirm {
    match check {
        // Ink left once the show-through is painted out is what the
        // production count has measured against the decision.
        show_through::Check::Clean | show_through::Check::InkLeft => Confirm::ShowThrough {
            other_clean: other.is_clean(),
        },
        show_through::Check::OwnMarks => Confirm::Veto(
            "kept: vetoed by the own-mark guard (darkness show-through does not account for)"
                .to_owned(),
        ),
        show_through::Check::NoneConfirmed => {
            Confirm::Veto("kept: vetoed by Vision (no word confirmed as show-through)".to_owned())
        }
        show_through::Check::NoWords => {
            Confirm::Veto("kept: vetoed by Vision (no words to place the other side by)".to_owned())
        }
        show_through::Check::NotJudged(why) => Confirm::Veto(format!(
            "kept: vetoed by the show-through check (it could not judge it: {why})"
        )),
    }
}

/// A sheet not placed, judged here: each side's own pixel rule (the
/// production rule, [`super::judge`], on the page the readers read), the
/// SHA-256 of each side file judged, the joint decision, and when asked
/// the show-through removal it judged with each changed face's page for
/// the readers ([`place::clean_unplaced`]).
pub(super) struct PairJudged {
    pub sides: [Result<Judgement, String>; 2],
    pub digests: [reuse::Digest; 2],
    /// `None` for sub-two-inch inputs outside the cleaner's domain:
    /// the per-side checks apply, not a failed joint verdict.
    pub verdict: Option<Judged>,
    pub cleaned: Option<(place::Cleaned, [Option<place::CleanPage>; 2])>,
}

/// Bytes of one decoded frame's pixels held while its sheet is judged
/// (the frame as RGBA, beside its decode).
const RGBA_BYTES: u64 = 4;

/// Bytes per frame pixel of one face's share of the joint decision with
/// the show-through removal: the removal's planes (both faces' luma as
/// 4-byte floats, the darkness and matching planes while registering, the
/// warped other face and its usable pixels, the lift, and each thread's
/// band of blurs) and then the decision's (luma, the backing and crease
/// lifts, the crease bands). Measured on a folded set (2550 x 3300 frames
/// at 300 dpi): 563 MB more peak than judging as scanned, about 33 bytes a
/// face pixel; counted at 40.
const PLANE_BYTES: u64 = 40;

/// The memory a sheet's judging holds at once, from its two side files'
/// headers: each face's decode ([`judging::decode_weight`]), its RGBA copy
/// and its working planes. A file whose header cannot be read counts as
/// the largest side the spool takes.
pub(super) fn pair_weight(front: &[u8], back: &[u8]) -> u64 {
    let face = |bytes: &[u8]| {
        let pixels = ImageHeader::read(bytes).map_or(MAX_PIXELS, |h| {
            u64::from(h.width).saturating_mul(u64::from(h.height))
        });
        judging::decode_weight(bytes)
            .saturating_add(pixels.saturating_mul(RGBA_BYTES + PLANE_BYTES))
    };
    face(front).saturating_add(face(back))
}

/// One sheet's two side files as read: front and back.
type Read = (Vec<u8>, Vec<u8>);

/// Judge the sheets `pairs` (front, back; frames at `dpi`), each read with
/// `read` here, one after another, and judged (each frame decoded once) on
/// up to `workers` threads (at most [`place::MAX_THREADS`]), each sheet
/// once it is admitted within the blank check's decode and encoded-byte
/// budgets ([`judging::judge_with`], weighed by [`pair_weight`]: a sheet
/// over them is judged alone), each result in its sheet's place; why a
/// sheet could not be judged otherwise (a side file not read, a panic, or
/// [`judging::STOPPED`] for a sheet not started because `stop` was set).
/// The sides' own pixel rule takes `params.blank` and `show_through` as
/// [`super::judge`] does. With `clean`, each sheet's show-through is also
/// removed for the readers ([`PairJudged::cleaned`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn judge_pairs(
    pairs: &[(SideRecord, SideRecord)],
    read: &dyn Fn(&SideRecord) -> std::io::Result<Vec<u8>>,
    dpi: f64,
    params: &sheetblank::Params,
    show_through: bool,
    clean: bool,
    workers: usize,
    stop: Option<&std::sync::atomic::AtomicBool>,
) -> Vec<Result<PairJudged, String>> {
    let unread = |e: std::io::Error| format!("a side could not be read ({})", e.kind());
    judging::judge_with(
        pairs,
        &mut |(front, back): &(SideRecord, SideRecord)| -> Result<Read, String> {
            Ok((read(front).map_err(unread)?, read(back).map_err(unread)?))
        },
        &|(front, back): &Read| Ok(judge_pair(front, back, dpi, params, show_through, clean)),
        &|(front, back): &Read| {
            let encoded = u64::try_from(front.len().saturating_add(back.len())).unwrap_or(u64::MAX);
            (pair_weight(front, back), encoded)
        },
        judging::Budgets::DEFAULT,
        workers.min(place::MAX_THREADS),
        stop,
    )
    .verdicts
}

/// Each face decoded once: its own pixel rule from the decode, then its
/// pixels for the joint decision (the decode let go before the next face)
/// and, with `clean`, the show-through removal the decision judged, lifted
/// into those pixels; a face whose page that changes has its own pixel
/// rule taken again from that page.
fn judge_pair(
    front: &[u8],
    back: &[u8],
    dpi: f64,
    params: &sheetblank::Params,
    show_through: bool,
    clean: bool,
) -> PairJudged {
    objc2::rc::autoreleasepool(|_| {
        let one = |bytes: &[u8]| -> (Result<Judgement, String>, Option<RgbaImage>) {
            match DecodedImage::decode(bytes) {
                Ok(image) => (
                    judge_decoded(&image, bytes, &params.blank, show_through),
                    image.rgba().ok(),
                ),
                Err(e) => (Err(e.to_string()), None),
            }
        };
        let (front_judged, front_pixels) = one(front);
        let (back_judged, back_pixels) = one(back);
        let decided = if let (Some(mut f), Some(mut b)) = (front_pixels, back_pixels) {
            // The per-side check covers small inputs for which there is
            // no sheet measurement. Don't fall back to it on a failure
            // while judging or encoding a measurable sheet.
            let small = |img: &RgbaImage| f64::from(img.width().min(img.height())) < 2.0 * dpi;
            if (100.0..=1200.0).contains(&dpi)
                && (small(&f) || small(&b))
                && (clean || f.width() != b.width() || f.height() != b.height())
            {
                return PairJudged {
                    sides: [front_judged, back_judged],
                    digests: [reuse::digest(front), reuse::digest(back)],
                    verdict: None,
                    cleaned: clean.then(|| {
                        (
                            Err(crate::showthrough::Error::TooSmall.to_string()),
                            [None, None],
                        )
                    }),
                };
            }
            place::judge_and_clean_frames(&f, &b, dpi, None, params, clean).and_then(
                |(verdict, removal)| {
                    let cleaned = removal
                        .map(|c| {
                            place::clean_unplaced([&mut f, &mut b], &c, [front.len(), back.len()])
                        })
                        .transpose()?
                        .map(|(report, pages)| (Ok(report), pages));
                    Ok((verdict, cleaned))
                },
            )
        } else {
            Err("a side could not be decoded".to_owned())
        };
        let (verdict, cleaned) = match decided {
            Ok((verdict, cleaned)) => (Ok(verdict), cleaned),
            Err(why) => {
                let cleaned = clean.then(|| (Err(why.clone()), [None, None]));
                (Err(why), cleaned)
            }
        };
        let mut sides = [front_judged, back_judged];
        if let Some((_, pages)) = &cleaned {
            for (side, page) in sides.iter_mut().zip(pages) {
                if let Some(page) = page {
                    *side = judge(&page.read, &params.blank, show_through);
                }
            }
        }
        PairJudged {
            sides,
            digests: [reuse::digest(front), reuse::digest(back)],
            verdict: Some(verdict),
            cleaned,
        }
    })
}

/// What the production rule says of a jointly judged face, from its own
/// verdict (`None`: it was not judged).
pub(super) fn production_of(
    face: &FaceVerdict,
    judged: Option<&Result<Judgement, String>>,
    params: &blank::Params,
) -> Production {
    match judged {
        Some(Ok((_, _, measured))) => Production::of(face, measured, params),
        Some(Err(why)) => Production::Failed(why.clone()),
        None => Production::Failed(judging::STOPPED.to_owned()),
    }
}

#[cfg(test)]
mod tests;
