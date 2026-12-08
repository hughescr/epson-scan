//! Words Vision missed (`--recover-missed`, off by default): a second Vision
//! pass over the ink that no pass-1 word covers, and the gates a word of that
//! pass must clear before it joins the page's text layer. Every rule fails
//! closed: when a step cannot tell, the word is not added.
//!
//! The steps, page by page (see DESIGN.md, "Words Vision missed"):
//!
//! 1. **Regions** ([`detect`]): ink on the upright page outside every pass-1
//!    word box (grown a little), rulings, specks, blobs and frames taken
//!    out, grouped into blocks. A region whose crop would be larger than
//!    [`MAX_CROP_PIXELS`] is cut into pieces across its emptiest rows.
//! 2. **Two reads** ([`plan_page`]): each piece is cut with a margin of 0.6
//!    line heights, padded with its paper to at least 96 pixels a side, and
//!    read by Vision twice: as cut, and enlarged twice (Lanczos-3). The two
//!    reads are the same model at two scales: their agreement is robustness
//!    to scale, not independent evidence. The crops go to Vision in calls of
//!    at most half the crop budget ([`Limits::crop_bytes`]). A word is a
//!    **candidate** only if a word of each read has its text (NFC) at an
//!    overlapping box, each the other's only such match, inside the crop
//!    and clear of its inner edges, and it overlaps no pass-1 word
//!    ([`Area::overlaps`]).
//! 3. **Gates**, in this order; each can only drop a candidate, and the
//!    first that drops it is recorded ([`Gate`]):
//!    - `turned`: either read's line is not level (or has no direction), or
//!      the pass-1 line nearest to it is rotated against the page (more than
//!      [`TURNED_DEG`]); a page whose orientation is uncertain is not tried.
//!    - `duplicate`: it shares more than [`DUPLICATE_SHARE`] of its box or of
//!      a pass-1 word's box with that word, or has the text of a pass-1 word
//!      whose rows it shares within one line height across.
//!    - `noise`: no letter, digit or sign such as `$`, or a fill run
//!      ([`crate::correct::fill::is_fill`]).
//!    - `mask`: a mask character (`* # _ • × ●` and kin) or two `x` in a row.
//!    - `script`: a letter of a script other than Latin on a page whose
//!      pass-1 words have none (mirrored show-through reads as Cyrillic).
//!    - `fragment`: a piece of an adjacent pass-1 word on its row (its letters
//!      and digits a substring of that word's, equal included), or a box that
//!      touches a pass-1 word with no gap.
//!    - `ink`: the box's ink ([`pixels::ink_share`]) is not what text of its
//!      length makes.
//!    - `ghost`: the print is much lighter than the page's pass-1 text
//!      ([`pixels::contrast`]); a page with many such candidates loses all.
//!    - `witness`: a risky token (a digit, at most 2 characters, or any word
//!      of a page where Vision read nothing) must be confirmed by the local
//!      `engine:paddle` reader's reading of its line band ([`confirm`]);
//!      without one, or without a reading, it is dropped ([`finish`]).
//!    - `cap`: at most [`page_cap`] words a page; the faintest go first.
//!
//! The words that remain are **added**: they join the page's lines after the
//! correction step ([`settle`], [`compose`]), never vote and are never
//! corrected, and the PDF marks each one (`/ScandAdded` marked content).

pub mod detect;
pub mod pixels;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use unicode_normalization::UnicodeNormalization;

use crate::correct::fill;
use crate::imageio::GrayImage;
use crate::orient::Action;
use crate::pdf;
use crate::reader::{BatchItem, Reader, media_type};
use crate::vision::{self, VisionError};
use detect::{Area, InkMask};
use pixels::{Cut, Gray};

/// The second Vision pass: one result per image, in order.
pub type Reread = fn(&[Vec<u8>]) -> Vec<Result<vision::Page, VisionError>>;

/// Vision workers of the second pass (its crops are small).
pub const REREAD_WORKERS: usize = 4;

/// The real second pass: Apple Vision at the settings of the first
/// (accurate, `en-US`, language correction on).
#[must_use]
pub fn reread_with_vision(images: &[Vec<u8>]) -> Vec<Result<vision::Page, VisionError>> {
    vision::recognize_pages(images, &vision::Options::default(), REREAD_WORKERS)
}

/// A line more than this many degrees off level is turned.
pub const TURNED_DEG: f64 = 20.0;

/// The most pixels of one crop as cut (before the enlargement, padding
/// included): a region whose crop is larger is cut into pieces, and one
/// that cannot be (a piece would be under 1.2 line heights) is not read.
pub const MAX_CROP_PIXELS: usize = 2_000_000;

/// Working bytes per crop pixel while a piece's two images are made: the
/// crop and its copy for the encoder (2), the enlarged image (4) and the
/// enlargement's pass across (16, two `f64` a pixel), rounded up.
const WORK_BYTES_PER_PIXEL: usize = 24;
/// Bytes per crop pixel held from encoding until Vision answers: the two
/// images as PNG, at most their raw size (1 + 4) and the PNG overhead.
const HELD_BYTES_PER_PIXEL: usize = 6;

/// The `duplicate` gate: a candidate sharing more than this share of its
/// own box, or of a pass-1 word's box, with that word is dropped.
pub const DUPLICATE_SHARE: f64 = 0.10;

/// A read whose box comes nearer than this many line heights to an edge of
/// its crop that lies inside the page was cut by the crop: it is dropped.
const CROP_EDGE: f64 = 0.1;

/// The `ink` gate: the share of the box's pixels that are ink. Heavier boxes
/// (bled or smeared print) are where the second pass misreads: on the
/// synthetic measurement set, the words added with a fill of 0.45 to 0.60
/// were 70 right and 11 wrong.
pub const INK_FILL: std::ops::RangeInclusive<f64> = 0.03..=0.45;
/// The `ink` gate: the least share of the box's columns with ink.
pub const INK_COLUMNS: f64 = 0.35;
/// The `ink` gate: the box's width over its height per character.
pub const INK_ASPECT: std::ops::RangeInclusive<f64> = 0.15..=1.60;

/// The `ghost` gate: a candidate whose contrast is below this share of the
/// page's pass-1 word contrast is dropped.
pub const GHOST_RATIO: f64 = 0.60;
/// The `ghost` gate, page rule: candidates below this share count as faint;
/// at least [`GHOST_PAGE_COUNT`] of them, and at least [`GHOST_PAGE_SHARE`]
/// of the page's candidates, drop every candidate of the page.
pub const GHOST_PAGE_RATIO: f64 = 0.75;
/// See [`GHOST_PAGE_RATIO`].
pub const GHOST_PAGE_COUNT: usize = 3;
/// See [`GHOST_PAGE_RATIO`].
pub const GHOST_PAGE_SHARE: f64 = 0.30;

/// The `cap` gate on a page with pass-1 words: at most this many added words
/// per pass-1 word, and never fewer than [`CAP_FLOOR`].
pub const CAP_RATIO: f64 = 0.50;
/// See [`CAP_RATIO`].
pub const CAP_FLOOR: usize = 24;
/// The `cap` gate on a page where Vision read nothing (every word of it has
/// a witness).
pub const CAP_EMPTY: usize = 400;

/// The most added words on a page with `pass1` pass-1 words.
#[must_use]
pub fn page_cap(pass1: usize) -> usize {
    if pass1 == 0 {
        return CAP_EMPTY;
    }
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let share = (pass1 as f64 * CAP_RATIO).ceil() as usize;
    share.max(CAP_FLOOR)
}

/// A gate that dropped a candidate (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gate {
    Turned,
    Duplicate,
    Noise,
    Mask,
    Script,
    Fragment,
    Ink,
    Ghost,
    Witness,
    Cap,
}

impl Gate {
    /// Every gate, in the order they run.
    pub const ALL: [Self; 10] = [
        Self::Turned,
        Self::Duplicate,
        Self::Noise,
        Self::Mask,
        Self::Script,
        Self::Fragment,
        Self::Ink,
        Self::Ghost,
        Self::Witness,
        Self::Cap,
    ];

    /// The gate's name in summaries and the `--expected` file.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Turned => "turned",
            Self::Duplicate => "duplicate",
            Self::Noise => "noise",
            Self::Mask => "mask",
            Self::Script => "script",
            Self::Fragment => "fragment",
            Self::Ink => "ink",
            Self::Ghost => "ghost",
            Self::Witness => "witness",
            Self::Cap => "cap",
        }
    }

    fn index(self) -> usize {
        Self::ALL.iter().position(|&g| g == self).unwrap_or(0)
    }
}

/// Why a page was not tried, or not finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    /// Its orientation is uncertain ([`Action::is_uncertain`], except too
    /// little text).
    Orientation,
    /// Its pixels could not be had.
    Decode,
    /// A pass-1 word's box has an edge that is not finite.
    Geometry,
    /// The page's ink went past the detection's limits
    /// ([`detect::MAX_RUNS`] and kin), or the crop budget was not free.
    Budget,
    /// The run was stopped.
    Stopped,
    /// The second Vision pass failed on it.
    Vision,
    /// A crop's read did not answer within its limit, twice
    /// ([`VisionError::TimedOut`]): the page gets no added word.
    VisionTimeout,
}

impl Skip {
    fn name(self) -> &'static str {
        match self {
            Self::Orientation => "orientation uncertain",
            Self::Decode => "page not decoded",
            Self::Geometry => "a Vision word box is not finite",
            Self::Budget => "over budget",
            Self::Stopped => "stopped",
            Self::Vision => "second Vision pass failed",
            Self::VisionTimeout => "Vision timeout",
        }
    }
}

/// What the stage did on one page: counts, timings, and (printed only with
/// `--show-text`) the added words.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Why the page was not tried, if it was not.
    pub skipped: Option<Skip>,
    /// Regions found, and read (at most [`detect::MAX_UNITS`], less those
    /// over budget).
    pub regions: usize,
    pub regions_read: usize,
    /// Images sent to the second Vision pass (two per piece read).
    pub images: usize,
    /// Candidates: words both reads agree on, clear of pass-1 words.
    pub candidates: usize,
    /// Candidates added.
    pub added: usize,
    /// Candidates dropped, by the gate that dropped them ([`Gate::ALL`]
    /// order).
    pub dropped: [usize; 10],
    /// Line bands sent to the witness reader.
    pub bands: usize,
    /// Regions and pieces not read, and risky words whose band was not
    /// made, because they did not fit the budget ([`MAX_CROP_PIXELS`],
    /// [`Limits`]).
    pub over_budget: usize,
    /// Time of the second pass on this page (regions, crops, Vision, gates).
    pub elapsed: Duration,
    /// This page's share of the witness batches' time.
    pub witness_elapsed: Duration,
    /// The added words' text. Document text: printed only with
    /// `--show-text`.
    pub added_text: Vec<String>,
}

impl Report {
    /// The summary line: counts only, or with the added words' text.
    ///
    /// # Errors
    /// As the formatter's.
    pub fn write(&self, f: &mut std::fmt::Formatter<'_>, show_text: bool) -> std::fmt::Result {
        if self.skipped == Some(Skip::VisionTimeout) {
            return write!(
                f,
                "missed words: skipped: {} (a {} did not answer within its limit, twice; \
                 {} regions, {} images sent; no word added)",
                Skip::VisionTimeout.name(),
                vision::ReadKind::MissedCrop.name(),
                self.regions,
                self.images
            );
        }
        if let Some(skip) = self.skipped {
            return write!(f, "missed words: not tried ({})", skip.name());
        }
        write!(
            f,
            "missed words: {} regions ({} read, {} images), {} candidates, {} added",
            self.regions, self.regions_read, self.images, self.candidates, self.added
        )?;
        let dropped: Vec<String> = Gate::ALL
            .iter()
            .zip(self.dropped)
            .filter(|(_, n)| *n > 0)
            .map(|(g, n)| format!("{} {n}", g.name()))
            .collect();
        if !dropped.is_empty() {
            write!(f, "; dropped: {}", dropped.join(", "))?;
        }
        if self.over_budget > 0 {
            write!(f, "; skipped: {} over budget", self.over_budget)?;
        }
        write!(
            f,
            "; {} witness bands; {:.2}s + {:.2}s witness",
            self.bands,
            self.elapsed.as_secs_f64(),
            self.witness_elapsed.as_secs_f64()
        )?;
        if show_text && !self.added_text.is_empty() {
            write!(f, "; added: {}", self.added_text.join(" | "))?;
        }
        Ok(())
    }
}

/// One candidate and what became of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    /// The text both reads gave (NFC).
    pub text: String,
    /// Its box on the page (the plain read's).
    pub area: Area,
    /// The gate that dropped it; `None` if it was added.
    pub gate: Option<Gate>,
    /// Whether it needed a witness.
    pub risky: bool,
    /// The witness reader that confirmed it, if one did.
    pub witness: Option<String>,
    /// Its contrast over the page's pass-1 word contrast (`None` without
    /// pass-1 words to compare with).
    pub contrast: Option<f64>,
    /// Its box's ink ([`pixels::ink_share`]) and width over height per
    /// character: the measures of the `ink` gate.
    pub ink: pixels::InkShare,
    pub aspect: f64,
}

/// A word whose text and place in a band are known: a pass-1 word or a
/// candidate whose box centre lies in the band.
#[derive(Clone, Debug, PartialEq)]
pub struct Known {
    /// Its text (NFC).
    pub text: String,
    /// The centre of its box, across.
    pub x: f64,
    /// Its position in [`Plan::candidates`] if it is a risky candidate the
    /// band stands for.
    pub member: Option<usize>,
}

/// A line band to be read by the witness reader: one text line of risky
/// candidates in one piece, and every word known in it.
#[derive(Clone, Debug, PartialEq)]
pub struct Band {
    /// The band as a grey PNG; `None` once it was read (or given up).
    pub png: Option<Vec<u8>>,
    /// The words known in the band, left to right.
    pub words: Vec<Known>,
}

/// How much a page's second pass may hold, and when it must stop.
#[derive(Clone, Copy, Debug)]
pub struct Limits<'a> {
    /// The crop budget: half of it for the crops of one Vision call, half
    /// for the witness bands waiting for their reader.
    pub crop_bytes: usize,
    /// The bytes this page's witness bands may take (at most half the crop
    /// budget, less the bands of earlier pages still waiting).
    pub band_bytes: usize,
    /// Checked before the page and before each Vision call.
    pub stop: Option<&'a AtomicBool>,
    /// Whether there is a witness reader: without one no band is made.
    pub witness: bool,
}

impl Default for Limits<'_> {
    fn default() -> Self {
        let crop_bytes = 256 << 20;
        Self {
            crop_bytes,
            band_bytes: crop_bytes / 2,
            stop: None,
            witness: true,
        }
    }
}

/// One page part-way: its candidates after every gate but `witness` and
/// `cap`, and the bands that the witness must read.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub report: Report,
    pub candidates: Vec<Candidate>,
    pub bands: Vec<Band>,
    /// The page's pass-1 word count.
    pass1: usize,
    /// The page's line height ([`detect::line_height`]).
    line_height: f64,
}

impl Plan {
    /// A page not tried, and why.
    #[must_use]
    pub fn skipped(why: Skip) -> Self {
        Self {
            report: Report {
                skipped: Some(why),
                ..Report::default()
            },
            ..Self::default()
        }
    }

    /// The bands still waiting for the witness: how many, and their bytes.
    #[must_use]
    pub fn waiting(&self) -> (usize, usize) {
        self.bands
            .iter()
            .filter_map(|b| b.png.as_ref())
            .fold((0, 0), |(n, bytes), png| (n + 1, bytes + png.len()))
    }
}

/// One page's result: what the summary prints and the candidates, the added
/// ones with `gate: None`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outcome {
    pub report: Report,
    pub candidates: Vec<Candidate>,
    /// The page's line height, for [`settle`].
    pub line_height: f64,
}

impl Outcome {
    /// The added words, with their positions in [`Outcome::candidates`].
    pub fn added(&self) -> impl Iterator<Item = (usize, &Candidate)> {
        self.candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| c.gate.is_none())
    }
}

/// NFC.
#[must_use]
pub fn nfc(text: &str) -> String {
    text.nfc().collect()
}

/// A word of the second pass, on the page.
#[derive(Clone, Debug, PartialEq)]
struct Read {
    text: String,
    area: Area,
    /// Its line is more than [`TURNED_DEG`] off level, or has no direction
    /// (for an agreed word: in either read).
    turned: bool,
    /// The piece it was read in.
    piece: usize,
}

/// How far `angle` (degrees, any turn) is from level.
fn off_level(angle: f64) -> f64 {
    let a = angle.rem_euclid(360.0);
    a.min(360.0 - a)
}

/// The words of one crop's reading, mapped to the page: only boxes that are
/// finite and positive, inside the crop's page pixels, and not within
/// [`CROP_EDGE`] line heights of an edge of the crop that lies inside the
/// page (a word the crop cut). `page` is the page's size.
fn reads_of(
    read: &vision::Page,
    crop: &pixels::Crop,
    piece: usize,
    h: f64,
    page: (usize, usize),
) -> Vec<Read> {
    let cut = crop.cut.area();
    let edge = CROP_EDGE * h;
    let near = |inner: bool, d: f64| inner && d < edge;
    let mut out = Vec::new();
    for line in &read.lines {
        let turned = crate::orient::detect::line_angle(&line.corners)
            .is_none_or(|a| off_level(a) > TURNED_DEG);
        for w in &line.words {
            let b = &w.bounds;
            let source = Area::of(b.x, b.y, b.width, b.height);
            if !source.is_valid() {
                continue;
            }
            let area = crop.to_page(b.x, b.y, b.width, b.height);
            if !area.is_inside(&cut, 0.5) {
                continue;
            }
            let cut_edge = near(crop.cut.x0 > 0, area.x0 - cut.x0)
                || near(crop.cut.y0 > 0, area.y0 - cut.y0)
                || near(crop.cut.x1 < page.0, cut.x1 - area.x1)
                || near(crop.cut.y1 < page.1, cut.y1 - area.y1);
            if cut_edge {
                continue;
            }
            out.push(Read {
                text: nfc(&w.text),
                area,
                turned,
                piece,
            });
        }
    }
    out
}

/// The words the two reads of one piece agree on: a plain word and an
/// enlarged word of the same text at overlapping boxes ([`Area::overlaps`]),
/// each the other's only such match (a word that matches two cannot vouch
/// for either). The plain read's box; turned if either read is.
fn agree(plain: &[Read], doubled: &[Read]) -> Vec<Read> {
    let matches = |p: &Read, d: &Read| p.text == d.text && p.area.overlaps(&d.area);
    let mut out = Vec::new();
    for p in plain {
        let mut found = doubled.iter().filter(|d| matches(p, d));
        let (Some(d), None) = (found.next(), found.next()) else {
            continue;
        };
        if plain.iter().filter(|q| matches(q, d)).count() != 1 {
            continue;
        }
        out.push(Read {
            turned: p.turned || d.turned,
            ..p.clone()
        });
    }
    out
}

/// The agreed words of every piece, in piece order, made one set: a word
/// over a pass-1 word ([`Area::overlaps`]) is not a candidate; of two that
/// overlap (pieces' crops overlap), the first is kept if their text is the
/// same, and neither if it is not.
fn unite(reads: Vec<Read>, pass1: &[Area]) -> Vec<Read> {
    let mut kept: Vec<(Read, bool)> = Vec::new();
    for r in reads {
        if pass1.iter().any(|p| p.overlaps(&r.area)) {
            continue;
        }
        let mut seen = false;
        for (k, alive) in kept.iter_mut().filter(|(k, _)| k.area.overlaps(&r.area)) {
            if k.text == r.text {
                seen = true;
            } else {
                *alive = false;
                seen = true;
            }
        }
        if !seen {
            kept.push((r, true));
        }
    }
    kept.into_iter()
        .filter(|(_, a)| *a)
        .map(|(r, _)| r)
        .collect()
}

/// Signs that are words of their own on forms (`$ 120.00`, `Smith & Co`,
/// `5 %`): not noise, though they have no letter or digit (they are short,
/// so they need a witness).
const SIGNS: &[char] = &['$', '€', '£', '¥', '¢', '&', '%', '§'];

/// Whether `text` is noise: no letter, digit or sign (`SIGNS`), or a fill
/// run.
#[must_use]
pub fn is_noise(text: &str) -> bool {
    !text
        .chars()
        .any(|c| c.is_alphanumeric() || SIGNS.contains(&c))
        || fill::is_fill(text)
}

/// The characters that mask a value: one of them anywhere makes a word a
/// mask (a run of them beside digits, `••••1234`, `***-**-1234`, `××××`,
/// or alone).
const MASK: &[char] = &[
    '*', '#', '_', '•', '●', '◦', '○', '◯', '⬤', '▪', '▫', '■', '□', '◼', '◾', '◆', '♦', '█', '∙',
    '·', '⁎', '∗', '✱', '✲', '✳', '×', '✕', '✖', '⨯',
];

/// Whether `text` looks like a masked value: a mask character (`MASK`),
/// or two `x` in a row (`XXXX-1234`, `xx/xx`; a real code with `XX` in it
/// is lost too).
#[must_use]
pub fn is_mask(text: &str) -> bool {
    if text.chars().any(|c| MASK.contains(&c)) {
        return true;
    }
    let mut previous_x = false;
    for c in text.chars() {
        let x = c == 'x' || c == 'X';
        if x && previous_x {
            return true;
        }
        previous_x = x;
    }
    false
}

/// A letter outside the Latin script (Latin-1, Latin Extended A and B,
/// Latin Extended Additional).
fn is_foreign_letter(c: char) -> bool {
    c.is_alphabetic() && !(c <= '\u{024F}' || ('\u{1E00}'..='\u{1EFF}').contains(&c))
}

/// The letters and digits of `text`, lower-cased.
fn core(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// How far `a`'s rows and `b`'s overlap, over the lower box's height.
fn row_overlap(a: &Area, b: &Area) -> f64 {
    let shared = a.y1.min(b.y1) - a.y0.max(b.y0);
    let lower = a.height().min(b.height()).max(1.0);
    shared / lower
}

/// The gap across between two boxes (negative if they overlap across).
fn gap_across(a: &Area, b: &Area) -> f64 {
    (b.x0 - a.x1).max(a.x0 - b.x1)
}

/// The `duplicate` gate: whether a word `text` at `area` repeats one of
/// `words` (the page's words, text NFC): it shares more than
/// [`DUPLICATE_SHARE`] of its own box or of the word's with it, or it has
/// the word's text (or the same letters and digits) and shares rows with it
/// within `h` across.
fn is_duplicate(text: &str, area: &Area, words: &[(String, Area)], h: f64) -> bool {
    let mine = core(text);
    words.iter().any(|(t, a)| {
        let shared = area.intersection(a);
        if shared > DUPLICATE_SHARE * area.area() || shared > DUPLICATE_SHARE * a.area() {
            return true;
        }
        let same = t == text || (!mine.is_empty() && core(t) == mine);
        let rows = area.y1.min(a.y1) > area.y0.max(a.y0);
        same && rows && gap_across(area, a) <= h
    })
}

/// The `fragment` gate: whether `candidate` is a piece of a pass-1 word on
/// its row within one line height (`h`), or touches one with no gap.
fn is_fragment(candidate: &Read, pass1: &[(String, Area)], h: f64) -> bool {
    let mine = core(&candidate.text);
    pass1.iter().any(|(text, area)| {
        if row_overlap(&candidate.area, area) < 0.5 {
            return false;
        }
        let gap = gap_across(&candidate.area, area);
        if gap > h {
            return false;
        }
        gap <= 0.0 || (!mine.is_empty() && core(text).contains(&mine))
    })
}

/// The measures of the `ink` gate: the box's ink, and its width over its
/// height per character of `text`.
fn ink_measures(text: &str, area: &Area, ink: &InkMask) -> (pixels::InkShare, f64) {
    let share = pixels::ink_share(ink, area);
    #[allow(clippy::cast_precision_loss)]
    let chars = text.chars().filter(|c| !c.is_whitespace()).count().max(1) as f64;
    (share, area.width() / (area.height().max(1.0) * chars))
}

/// The `ink` gate: whether the measures are what text makes.
fn ink_fits(share: pixels::InkShare, aspect: f64) -> bool {
    INK_FILL.contains(&share.fill) && share.columns >= INK_COLUMNS && INK_ASPECT.contains(&aspect)
}

/// Whether `text` needs a witness: a digit, or at most 2 characters.
#[must_use]
pub fn is_risky(text: &str) -> bool {
    text.chars().any(|c| c.is_ascii_digit() || c.is_numeric()) || text.chars().count() <= 2
}

/// The witness rule for one band: the members ([`Known::member`]) that the
/// witness's `reading` of the band confirms. Every rule fails closed:
///
/// - The reading's lines are its non-empty lines. With more than one, only
///   the line that holds the most of the band's known words is used, and
///   only if it holds at least 2 and no other line holds as many;
///   otherwise nothing is confirmed.
/// - A member's text must equal a whole token of that line (NFC, split at
///   white space), exactly: `-12` is not `+12`, `$12` not `€12`, `1234` not
///   `••••1234`. An occurrence next to a mask token ([`is_mask`]) confirms
///   nothing of that text.
/// - Each occurrence stands for one known word: when the line holds a text
///   fewer times than the band has known words of it (members, pass-1
///   words and other candidates), no member of that text is confirmed.
/// - The known words of the confirmed texts must be found in the line in
///   their order left to right; if they are not, nothing is confirmed.
#[must_use]
pub fn confirm(words: &[Known], reading: &str) -> Vec<usize> {
    let reading = nfc(reading);
    let lines: Vec<Vec<&str>> = reading
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .filter(|l| !l.is_empty())
        .collect();
    let tokens: &[&str] = match lines.as_slice() {
        [] => return Vec::new(),
        [only] => only,
        _ => {
            let hits = |line: &[&str]| {
                let mut free: Vec<&str> = line.to_vec();
                words
                    .iter()
                    .filter(|k| {
                        free.iter()
                            .position(|t| *t == k.text)
                            .map(|i| free.swap_remove(i))
                            .is_some()
                    })
                    .count()
            };
            let scores: Vec<usize> = lines.iter().map(|l| hits(l)).collect();
            let best = scores.iter().copied().max().unwrap_or(0);
            if best < 2 || scores.iter().filter(|&&s| s == best).count() > 1 {
                return Vec::new();
            }
            let at = scores.iter().position(|&s| s == best).unwrap_or(0);
            &lines[at]
        }
    };
    let texts: BTreeSet<&str> = words
        .iter()
        .filter(|k| k.member.is_some())
        .map(|k| k.text.as_str())
        .collect();
    let confirmed: BTreeSet<&str> = texts
        .into_iter()
        .filter(|text| {
            let at: Vec<usize> = (0..tokens.len()).filter(|&i| tokens[i] == *text).collect();
            let masked = at.iter().any(|&i| {
                (i > 0 && is_mask(tokens[i - 1])) || tokens.get(i + 1).is_some_and(|t| is_mask(t))
            });
            let known = words.iter().filter(|k| k.text == *text).count();
            !masked && at.len() >= known
        })
        .collect();
    let mut from = 0;
    for k in words.iter().filter(|k| confirmed.contains(k.text.as_str())) {
        match tokens[from..].iter().position(|t| *t == k.text) {
            Some(i) => from += i + 1,
            None => return Vec::new(),
        }
    }
    words
        .iter()
        .filter(|k| confirmed.contains(k.text.as_str()))
        .filter_map(|k| k.member)
        .collect()
}

/// The median of `values` (`None` if empty).
fn median(mut values: Vec<f64>) -> Option<f64> {
    values.retain(|v| v.is_finite());
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied()
}

/// The most pass-1 words sampled for the page's text contrast.
const CONTRAST_SAMPLE: usize = 400;

/// The pass-1 text contrast of the page: the median over its words (an
/// even sample of at most [`CONTRAST_SAMPLE`]).
fn page_contrast(gray: Gray<'_>, words: &[Area], h: f64) -> Option<f64> {
    let step = words.len().div_ceil(CONTRAST_SAMPLE).max(1);
    let values: Vec<f64> = words
        .iter()
        .step_by(step)
        .filter_map(|w| pixels::contrast(gray, w, 0.3 * h))
        .collect();
    median(values).filter(|&c| c > 0.0)
}

/// The rotated pass-1 lines: their boxes.
fn rotated_lines(page: &vision::Page) -> Vec<(Area, bool)> {
    page.lines
        .iter()
        .map(|l| {
            let b = &l.bounds;
            let turned = crate::orient::detect::line_angle(&l.corners)
                .is_some_and(|a| off_level(a) > TURNED_DEG);
            (Area::of(b.x, b.y, b.width, b.height), turned)
        })
        .collect()
}

/// The distance between two boxes (0 if they meet).
fn distance(a: &Area, b: &Area) -> f64 {
    let dx = gap_across(a, b).max(0.0);
    let dy = (b.y0 - a.y1).max(a.y0 - b.y1).max(0.0);
    dx.hypot(dy)
}

/// Whether the pass-1 line nearest to `area` (within 4 line heights) is
/// turned.
fn near_turned(area: &Area, lines: &[(Area, bool)], h: f64) -> bool {
    lines
        .iter()
        .map(|(a, turned)| (distance(a, area), *turned))
        .filter(|(d, _)| *d <= 4.0 * h)
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .is_some_and(|(_, turned)| turned)
}

/// Whether the second pass may try a page that orientation left as
/// `action` (`None`: the run did not orient).
#[must_use]
pub fn may_try(action: Option<Action>) -> bool {
    action.is_none_or(|a| !a.is_uncertain() || a == Action::LittleText)
}

fn stopped(stop: Option<&AtomicBool>) -> bool {
    stop.is_some_and(|s| s.load(Ordering::SeqCst))
}

/// The pixels of the crop Vision is sent for `cut` (padded to
/// [`pixels::MIN_CROP_SIDE`] a side).
fn crop_pixels(cut: &Cut) -> usize {
    cut.width()
        .max(pixels::MIN_CROP_SIDE)
        .saturating_mul(cut.height().max(pixels::MIN_CROP_SIDE))
}

/// The pieces of a region read one crop each: the region itself if its crop
/// (grown by `margin`) has at most `most` pixels ([`MAX_CROP_PIXELS`] in a
/// run); otherwise bands of its rows, each cut at the row with the least
/// ink in the lower half of the rows that fit. `None` if a piece would be
/// under 2 margins (1.2 line heights) high; an empty list for a region
/// without pixels.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn pieces(
    area: &Area,
    ink: &InkMask,
    margin: f64,
    page: (usize, usize),
    most: usize,
) -> Option<Vec<Area>> {
    let Some(cut) = Cut::around(area, margin, page.0, page.1) else {
        return Some(Vec::new());
    };
    if crop_pixels(&cut) <= most {
        return Some(vec![*area]);
    }
    let Some(inner) = Cut::around(area, 0.0, page.0, page.1) else {
        return Some(Vec::new());
    };
    let margins = (2.0 * margin).ceil() as usize;
    let rows = (most / cut.width().max(pixels::MIN_CROP_SIDE)).checked_sub(margins)?;
    if rows < margins.max(2) {
        return None;
    }
    let mut out = Vec::new();
    let (mut start, end) = (inner.y0, inner.y1);
    while start < end {
        if end - start <= rows {
            out.push((start, end));
            break;
        }
        let split = (start + rows / 2..start + rows)
            .min_by_key(|&y| (ink.row_ink(y, inner.x0, inner.x1), std::cmp::Reverse(y)))
            .unwrap_or(start + rows);
        out.push((start, split));
        start = split;
    }
    Some(
        out.into_iter()
            .map(|(y0, y1)| Area {
                x0: area.x0,
                y0: y0 as f64,
                x1: area.x1,
                y1: y1 as f64,
            })
            .collect(),
    )
}

/// The crops of one Vision call: the piece and its two crops (pixels
/// dropped once encoded), and their images.
#[derive(Default)]
struct Call {
    crops: Vec<(usize, pixels::Crop, pixels::Crop)>,
    images: Vec<Vec<u8>>,
    held: usize,
}

/// The first steps on one page, up to the witness: regions, the two reads
/// through `reread`, agreement, every gate before `witness`, and (with a
/// witness reader, [`Limits::witness`]) the bands of the risky words. `page`
/// is Vision's first pass, `gray` the upright page's grey pixels (`None` if
/// they could not be had), `action` what orientation did (`None` if the run
/// did not orient).
#[must_use]
#[allow(clippy::too_many_lines)] // one page: regions, reads, agreement, gates
pub fn plan_page(
    page: &vision::Page,
    gray: Option<&GrayImage>,
    action: Option<Action>,
    reread: Reread,
    limits: &Limits<'_>,
) -> Plan {
    let started = Instant::now();
    let pass1 = page.lines.iter().map(|l| l.words.len()).sum();
    let finish = |mut plan: Plan| {
        plan.pass1 = pass1;
        plan.report.elapsed = started.elapsed();
        plan
    };
    if stopped(limits.stop) {
        return finish(Plan::skipped(Skip::Stopped));
    }
    if !may_try(action) {
        return finish(Plan::skipped(Skip::Orientation));
    }
    let Some(gray) = gray else {
        return finish(Plan::skipped(Skip::Decode));
    };
    let (width, height) = (gray.width() as usize, gray.height() as usize);
    let gray = Gray {
        width,
        height,
        pixels: gray.pixels(),
    };
    // The pass-1 words, their boxes clipped to the page before any overlap
    // or integer arithmetic.
    let mut words: Vec<(String, Area)> = Vec::with_capacity(pass1);
    for w in page.lines.iter().flat_map(|l| &l.words) {
        let b = &w.bounds;
        let Some(area) = Area::of(b.x, b.y, b.width, b.height).clipped(width, height) else {
            return finish(Plan::skipped(Skip::Geometry));
        };
        words.push((nfc(&w.text), area));
    }
    let boxes: Vec<Area> = words.iter().map(|(_, a)| *a).collect();
    let found = detect::detect(gray.pixels, width, height, &boxes);
    if found.over_budget {
        return finish(Plan::skipped(Skip::Budget));
    }
    let h = found.line_height;
    let mut plan = Plan {
        line_height: h,
        ..Plan::default()
    };
    plan.report.regions = found.found;
    let margin = 0.6 * h;
    let mut parts: Vec<Area> = Vec::new();
    for unit in &found.units {
        match pieces(
            &unit.area,
            &found.ink,
            margin,
            (width, height),
            MAX_CROP_PIXELS,
        ) {
            Some(p) => {
                plan.report.regions_read += 1;
                parts.extend(p);
            }
            None => plan.report.over_budget += 1,
        }
    }
    if parts.is_empty() {
        return finish(plan);
    }

    // The two reads of every piece, in Vision calls of at most half the
    // crop budget.
    let call_bytes = limits.crop_bytes / 2;
    let mut agreed: Vec<Read> = Vec::new();
    let mut answered = false;
    let mut send = |call: &mut Call, plan: &mut Plan| -> Result<(), Skip> {
        if call.crops.is_empty() {
            return Ok(());
        }
        if stopped(limits.stop) {
            return Err(Skip::Stopped);
        }
        let call = std::mem::take(call);
        plan.report.images += call.images.len();
        let pages = catch_unwind(AssertUnwindSafe(|| reread(&call.images))).unwrap_or_default();
        if pages.len() != call.images.len() {
            return Err(Skip::Vision);
        }
        // A crop Vision did not answer for in time: the page gets no added
        // word (its reader was abandoned, see `vision::watch`).
        if pages
            .iter()
            .any(|p| p.as_ref().err().is_some_and(VisionError::is_timeout))
        {
            return Err(Skip::VisionTimeout);
        }
        drop(call.images);
        for ((piece, plain, doubled), results) in call.crops.iter().zip(pages.chunks(2)) {
            answered |= results.iter().any(Result::is_ok);
            let [Ok(a), Ok(b)] = results else { continue };
            let one = reads_of(a, plain, *piece, h, (width, height));
            let two = reads_of(b, doubled, *piece, h, (width, height));
            agreed.extend(agree(&one, &two));
        }
        Ok(())
    };
    let mut call = Call::default();
    for (k, part) in parts.iter().enumerate() {
        let Some(cut) = Cut::around(part, margin, width, height) else {
            continue;
        };
        let px = crop_pixels(&cut);
        let need = px.saturating_mul(WORK_BYTES_PER_PIXEL + HELD_BYTES_PER_PIXEL);
        if need > call_bytes {
            plan.report.over_budget += 1;
            continue;
        }
        if call.held.saturating_add(need) > call_bytes
            && let Err(why) = send(&mut call, &mut plan)
        {
            plan.report.skipped = Some(why);
            return finish(plan);
        }
        let mut as_cut = pixels::plain(gray, cut);
        let mut doubled = pixels::doubled(&as_cut);
        let (Some(one), Some(two)) = (png_of(&mut as_cut), png_of(&mut doubled)) else {
            continue;
        };
        call.held += one.len() + two.len();
        call.images.push(one);
        call.images.push(two);
        call.crops.push((k, as_cut, doubled));
    }
    if let Err(why) = send(&mut call, &mut plan) {
        plan.report.skipped = Some(why);
        return finish(plan);
    }
    if plan.report.images > 0 && !answered {
        plan.report.skipped = Some(Skip::Vision);
        return finish(plan);
    }
    let agreed = unite(agreed, &boxes);
    plan.report.candidates = agreed.len();

    // The gates before the witness.
    let lines = rotated_lines(page);
    let foreign_page = words.iter().any(|(t, _)| t.chars().any(is_foreign_letter));
    let reference = page_contrast(gray, &boxes, h);
    let everyone_risky = words.is_empty() || action == Some(Action::LittleText);
    let mut candidates: Vec<Candidate> = agreed
        .iter()
        .map(|r| {
            let contrast = reference.and_then(|reference| {
                pixels::contrast(gray, &r.area, 0.3 * h).map(|c| c / reference)
            });
            let (ink, aspect) = ink_measures(&r.text, &r.area, &found.ink);
            let gate = if r.turned || near_turned(&r.area, &lines, h) {
                Some(Gate::Turned)
            } else if is_duplicate(&r.text, &r.area, &words, h) {
                Some(Gate::Duplicate)
            } else if is_noise(&r.text) {
                Some(Gate::Noise)
            } else if is_mask(&r.text) {
                Some(Gate::Mask)
            } else if !foreign_page && r.text.chars().any(is_foreign_letter) {
                Some(Gate::Script)
            } else if is_fragment(r, &words, h) {
                Some(Gate::Fragment)
            } else if !ink_fits(ink, aspect) {
                Some(Gate::Ink)
            } else if contrast.is_some_and(|c| c < GHOST_RATIO) {
                Some(Gate::Ghost)
            } else {
                None
            };
            Candidate {
                text: r.text.clone(),
                area: r.area,
                gate,
                risky: everyone_risky || is_risky(&r.text),
                witness: None,
                contrast,
                ink,
                aspect,
            }
        })
        .collect();
    // The page rule of the ghost gate.
    let faint = candidates
        .iter()
        .filter(|c| c.contrast.is_some_and(|c| c < GHOST_PAGE_RATIO))
        .count();
    #[allow(clippy::cast_precision_loss)]
    let ghosted =
        faint >= GHOST_PAGE_COUNT && faint as f64 >= GHOST_PAGE_SHARE * candidates.len() as f64;
    if ghosted {
        for c in candidates.iter_mut().filter(|c| c.gate.is_none()) {
            c.gate = Some(Gate::Ghost);
        }
    }
    if limits.witness {
        let made = bands(
            &candidates,
            &agreed,
            &parts,
            &words,
            gray,
            h,
            limits.band_bytes,
        );
        plan.report.over_budget += made.over_budget;
        for i in made.unmade {
            candidates[i].gate = Some(Gate::Witness);
        }
        plan.bands = made.bands;
    }
    plan.report.bands = plan.bands.len();
    plan.candidates = candidates;
    finish(plan)
}

/// What [`bands`] made.
struct Made {
    bands: Vec<Band>,
    /// Risky candidates whose band could not be made.
    unmade: Vec<usize>,
    over_budget: usize,
}

/// The witness bands of a page: the risky candidates still in, grouped by
/// piece and text line (rows overlapping the first member's by half the
/// lower height), each band the piece's width and the line's rows, grown by
/// 0.5 line heights across and 0.3 down, at most `room` bytes of PNG in all.
#[allow(clippy::too_many_arguments)]
fn bands(
    candidates: &[Candidate],
    agreed: &[Read],
    parts: &[Area],
    words: &[(String, Area)],
    gray: Gray<'_>,
    h: f64,
    room: usize,
) -> Made {
    let mut groups: Vec<(usize, Area, Area, Vec<usize>)> = Vec::new();
    for (i, (c, r)) in candidates.iter().zip(agreed).enumerate() {
        if c.gate.is_some() || !c.risky {
            continue;
        }
        match groups
            .iter_mut()
            .find(|(p, seed, _, _)| *p == r.piece && row_overlap(seed, &c.area) >= 0.5)
        {
            Some((_, _, rows, members)) => {
                rows.x0 = rows.x0.min(c.area.x0);
                rows.y0 = rows.y0.min(c.area.y0);
                rows.x1 = rows.x1.max(c.area.x1);
                rows.y1 = rows.y1.max(c.area.y1);
                members.push(i);
            }
            None => groups.push((r.piece, c.area, c.area, vec![i])),
        }
    }
    let mut made = Made {
        bands: Vec::new(),
        unmade: Vec::new(),
        over_budget: 0,
    };
    let mut used = 0_usize;
    for (piece, _, rows, members) in groups {
        let part = parts.get(piece).copied().unwrap_or(rows);
        let area = Area {
            x0: part.x0.min(rows.x0) - 0.5 * h,
            y0: rows.y0 - 0.3 * h,
            x1: part.x1.max(rows.x1) + 0.5 * h,
            y1: rows.y1 + 0.3 * h,
        };
        let Some(cut) = Cut::around(&area, 0.0, gray.width, gray.height) else {
            made.unmade.extend(members);
            continue;
        };
        if used.saturating_add(crop_pixels(&cut)) > room {
            made.over_budget += members.len();
            made.unmade.extend(members);
            continue;
        }
        let Some(png) = png_of(&mut pixels::plain(gray, cut)) else {
            made.unmade.extend(members);
            continue;
        };
        used += png.len();
        let seen = cut.area();
        let inside = |a: &Area| seen.holds(a.centre());
        let mut known: Vec<Known> = words
            .iter()
            .filter(|(_, a)| a.is_valid() && inside(a))
            .map(|(t, a)| Known {
                text: t.clone(),
                x: a.centre().0,
                member: None,
            })
            .chain(
                candidates
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| inside(&c.area))
                    .map(|(i, c)| Known {
                        text: c.text.clone(),
                        x: c.area.centre().0,
                        member: members.contains(&i).then_some(i),
                    }),
            )
            .collect();
        known.sort_by(|a, b| a.x.total_cmp(&b.x));
        made.bands.push(Band {
            png: Some(png),
            words: known,
        });
    }
    made
}

/// A crop as a grey PNG (`None` if it cannot be encoded). The crop's pixels
/// are moved to the encoder; its size and place stay.
fn png_of(crop: &mut pixels::Crop) -> Option<Vec<u8>> {
    let pixels = std::mem::take(&mut crop.pixels);
    GrayImage::new(
        u32::try_from(crop.width).ok()?,
        u32::try_from(crop.height).ok()?,
        pixels,
    )?
    .png()
    .ok()
}

/// The witness reader of a run: the first reader whose identity is the
/// local `engine:paddle` and that takes batches, with its batch size.
#[must_use]
pub fn witness_reader(readers: &[Box<dyn Reader>]) -> Option<(usize, usize)> {
    readers.iter().enumerate().find_map(|(i, r)| {
        let paddle = catch_unwind(AssertUnwindSafe(|| {
            r.identity().starts_with("engine:paddle") || r.name().starts_with("engine:paddle")
        }))
        .unwrap_or(false);
        let limit = catch_unwind(AssertUnwindSafe(|| r.batch_limit()))
            .ok()
            .flatten()?;
        paddle.then_some((i, limit.max(1)))
    })
}

/// Read the waiting bands of `plans` with the witness reader (`reader`, at
/// most `limit` bands a batch, across pages), and mark each member
/// confirmed ([`confirm`]) or dropped. With `whole` only as many bands as
/// fill whole batches are read; the rest wait. Once `stop` is set, or
/// without a reader, the bands are given up unread: their members stay
/// unconfirmed, and [`finish`] drops them. `dpi` is the scan's.
pub fn witness(
    plans: &mut [Option<Plan>],
    reader: Option<(&dyn Reader, usize)>,
    dpi: f64,
    stop: Option<&AtomicBool>,
    whole: bool,
) {
    let jobs: Vec<(usize, usize)> = plans
        .iter()
        .enumerate()
        .filter_map(|(p, plan)| plan.as_ref().map(|plan| (p, plan)))
        .flat_map(|(p, plan)| {
            plan.bands
                .iter()
                .enumerate()
                .filter(|(_, b)| b.png.is_some())
                .map(move |(b, _)| (p, b))
        })
        .collect();
    let Some((reader, limit)) = reader else {
        give_up(plans, &jobs);
        return;
    };
    let limit = limit.max(1);
    let n = if whole {
        jobs.len() / limit * limit
    } else {
        jobs.len()
    };
    let label = reader.name().to_owned();
    for (k, chunk) in jobs[..n].chunks(limit).enumerate() {
        if stopped(stop) {
            give_up(plans, &jobs[k * limit..n]);
            return;
        }
        let started = Instant::now();
        let results = {
            let items: Vec<BatchItem<'_>> = chunk
                .iter()
                .filter_map(|&(p, b)| plans[p].as_ref()?.bands[b].png.as_deref())
                .map(|png| BatchItem {
                    image: png,
                    media_type: media_type(png),
                    dpi,
                })
                .collect();
            if items.len() == chunk.len() {
                catch_unwind(AssertUnwindSafe(|| reader.read_batch(&items))).unwrap_or_default()
            } else {
                Vec::new()
            }
        };
        let share = started.elapsed() / u32::try_from(chunk.len().max(1)).unwrap_or(u32::MAX);
        for (j, &(p, b)) in chunk.iter().enumerate() {
            let Some(plan) = plans[p].as_mut() else {
                continue;
            };
            plan.report.witness_elapsed += share;
            let band = &mut plan.bands[b];
            band.png = None;
            let yes = match results.get(j) {
                Some(Ok(text)) if results.len() == chunk.len() => confirm(&band.words, text),
                _ => Vec::new(),
            };
            for i in band.words.iter().filter_map(|k| k.member) {
                let c = &mut plan.candidates[i];
                if yes.contains(&i) {
                    c.witness = Some(label.clone());
                } else {
                    c.gate = Some(Gate::Witness);
                }
            }
        }
    }
}

/// Drop the images of `jobs`' bands unread.
fn give_up(plans: &mut [Option<Plan>], jobs: &[(usize, usize)]) {
    for &(p, b) in jobs {
        if let Some(plan) = plans[p].as_mut() {
            plan.bands[b].png = None;
        }
    }
}

/// The counts of `report` from `candidates`: dropped by gate, added, and the
/// added words' text.
fn recount(report: &mut Report, candidates: &[Candidate]) {
    report.dropped = [0; 10];
    for c in candidates {
        if let Some(g) = c.gate {
            report.dropped[g.index()] += 1;
        }
    }
    report.added_text = candidates
        .iter()
        .filter(|c| c.gate.is_none())
        .map(|c| c.text.clone())
        .collect();
    report.added = report.added_text.len();
}

/// The page's result: a risky word that the witness did not confirm is
/// dropped (whether its band was read or not), then the `cap` gate (the
/// faintest added words over [`page_cap`] go), the counts; the bands'
/// images are dropped.
#[must_use]
pub fn finish(plan: Plan) -> Outcome {
    let Plan {
        mut report,
        mut candidates,
        pass1,
        line_height,
        ..
    } = plan;
    for c in &mut candidates {
        if c.gate.is_none() && c.risky && c.witness.is_none() {
            c.gate = Some(Gate::Witness);
        }
    }
    let cap = page_cap(pass1);
    let mut kept: Vec<usize> = (0..candidates.len())
        .filter(|&i| candidates[i].gate.is_none())
        .collect();
    if kept.len() > cap {
        // Strongest first; a word without a contrast counts as strongest.
        kept.sort_by(|&a, &b| {
            let c = |i: usize| candidates[i].contrast.unwrap_or(f64::INFINITY);
            c(b).total_cmp(&c(a)).then(a.cmp(&b))
        });
        for &i in &kept[cap..] {
            candidates[i].gate = Some(Gate::Cap);
        }
    }
    recount(&mut report, &candidates);
    Outcome {
        report,
        candidates,
        line_height,
    }
}

/// How far a removed word's box ([`exclude`]) is grown on every side, as a
/// fraction of its height: the neighbour mask's halo of a painted word
/// ([`crate::pipeline::crop::mask::NEIGHBOUR_HALO`]).
pub const REMOVED_HALO: f64 = 0.2;

/// The `ghost` gate for the places where bleed-through of the other side
/// was removed ([`crate::bleed`], `removed`: the removed words' boxes): an
/// added word whose centre lies in such a box (grown by [`REMOVED_HALO`] x
/// its height), or half of whose box does, is dropped, and the counts
/// follow. The page those words were painted out of is the one the stage
/// read, so this only holds what the paint did not.
pub fn exclude(outcome: &mut Outcome, removed: &[crate::vision::Rect]) {
    if removed.is_empty() {
        return;
    }
    let zones: Vec<Area> = removed
        .iter()
        .map(|r| {
            let d = REMOVED_HALO * r.height.abs();
            Area::of(r.x - d, r.y - d, r.width + 2.0 * d, r.height + 2.0 * d)
        })
        .filter(Area::is_valid)
        .collect();
    let mut changed = false;
    for c in outcome.candidates.iter_mut().filter(|c| c.gate.is_none()) {
        let a = c.area;
        let (cx, cy) = (f64::midpoint(a.x0, a.x1), f64::midpoint(a.y0, a.y1));
        let inside = zones.iter().any(|z| {
            let centre = cx >= z.x0 && cx < z.x1 && cy >= z.y0 && cy < z.y1;
            let overlap = (a.x1.min(z.x1) - a.x0.max(z.x0)).max(0.0)
                * (a.y1.min(z.y1) - a.y0.max(z.y0)).max(0.0);
            centre || (a.area() > 0.0 && 2.0 * overlap >= a.area())
        });
        if inside {
            c.gate = Some(Gate::Ghost);
            changed = true;
        }
    }
    if changed {
        recount(&mut outcome.report, &outcome.candidates);
    }
}

/// The `duplicate` gate again, against the page's words as they will be
/// written (`lines`, after the correction, without added words): an added
/// word that repeats one of them (`is_duplicate`) is dropped, and the
/// counts follow.
pub fn settle(outcome: &mut Outcome, lines: &[pdf::Line]) {
    let words: Vec<(String, Area)> = lines
        .iter()
        .flat_map(|l| &l.words)
        .filter(|w| w.added.is_none())
        .map(|w| (nfc(&w.text), Area::of(w.x, w.y, w.width, w.height)))
        .filter(|(_, a)| a.is_valid())
        .collect();
    let h = outcome.line_height;
    let mut changed = false;
    for c in outcome.candidates.iter_mut().filter(|c| c.gate.is_none()) {
        if !c.area.is_valid() || is_duplicate(&c.text, &c.area, &words, h) {
            c.gate = Some(Gate::Duplicate);
            changed = true;
        }
    }
    if changed {
        recount(&mut outcome.report, &outcome.candidates);
    }
}

/// Where an added word at `a` joins `lines`: `(line, position)` when
/// exactly one line takes it. A line takes it when the line runs left to
/// right with its words in order and within 0.1 of level, its baseline at
/// the word's own centre across lies within 0.35 of the line's height of the
/// word's bottom, the word fits between two of its words (overlapping
/// neither by more than 0.1 of the line's height), and every word of the
/// line next to it within 3 heights across shares at least half the rows,
/// with at least one such neighbour.
fn place(lines: &[pdf::Line], a: &Area) -> Option<(usize, usize)> {
    let (cx, _) = a.centre();
    let mut found = None;
    for (k, l) in lines.iter().enumerate() {
        let (sx, sy) = l.baseline.start;
        let (ex, ey) = l.baseline.end;
        let dx = ex - sx;
        if !(dx > 0.0 && dx.is_finite() && l.height.is_finite()) {
            continue;
        }
        let slope = (ey - sy) / dx;
        let ordered = l.words.windows(2).all(|w| w[0].x <= w[1].x);
        if !(slope.abs() <= 0.1 && ordered) || l.words.is_empty() {
            continue;
        }
        let h = l.height.max(1.0);
        if (a.y1 - (sy + (cx - sx) * slope)).abs() > 0.35 * h {
            continue;
        }
        let at = l.words.partition_point(|w| w.x + w.width / 2.0 <= cx);
        let boxes: Vec<Area> = l
            .words
            .iter()
            .map(|w| Area::of(w.x, w.y, w.width, w.height))
            .collect();
        let left = at.checked_sub(1).map(|i| boxes[i]);
        let right = boxes.get(at).copied();
        let fits = left.is_none_or(|b| b.x1 <= a.x0 + 0.1 * h)
            && right.is_none_or(|b| b.x0 >= a.x1 - 0.1 * h);
        let near: Vec<Area> = [left, right]
            .into_iter()
            .flatten()
            .filter(|b| gap_across(a, b) <= 3.0 * h)
            .collect();
        if fits && !near.is_empty() && near.iter().all(|b| row_overlap(a, b) >= 0.5) {
            if found.is_some() {
                return None;
            }
            found = Some((k, at));
        }
    }
    found
}

/// The page's lines with the added words of `outcome` placed by geometry: a
/// word that exactly one line takes at its own place across (`place`)
/// joins it between its neighbours; any other word becomes a line of its
/// own, after the last line above it that it shares columns with (else
/// before the first below it, else at the end) and after any line of added
/// words that starts above it. The other words of every
/// line, their order and their baselines are not changed. Each added word
/// carries its position in [`Outcome::candidates`] ([`pdf::Word::added`]).
#[must_use]
pub fn compose(mut lines: Vec<pdf::Line>, outcome: &Outcome) -> Vec<pdf::Line> {
    for (i, c) in outcome.added() {
        let a = c.area;
        if !a.is_valid() {
            continue;
        }
        let mut word = pdf::Word::new(c.text.clone(), a.x0, a.y0, a.width(), a.height());
        word.added = u32::try_from(i).ok();
        if let Some((k, at)) = place(&lines, &a) {
            lines[k].words.insert(at, word);
            continue;
        }
        let bounds: Vec<Option<Area>> = lines.iter().map(line_area).collect();
        let columns = |b: &Area| a.x0 < b.x1 && b.x0 < a.x1;
        let above = bounds
            .iter()
            .rposition(|b| b.is_some_and(|b| b.y0 <= a.y0 && columns(&b)));
        let below = bounds
            .iter()
            .position(|b| b.is_some_and(|b| b.y0 > a.y0 && columns(&b)));
        let mut at = above.map_or(below.unwrap_or(lines.len()), |k| k + 1);
        // Past lines of added words that start above it, so that added lines
        // keep their order down the page (the page's own lines do not move).
        while lines.get(at).is_some_and(|l| {
            !l.words.is_empty()
                && l.words.iter().all(|w| w.added.is_some())
                && bounds[at].is_some_and(|b| b.y0 <= a.y0)
        }) {
            at += 1;
        }
        let baseline = pdf::Baseline {
            start: (a.x0, a.y1),
            end: (a.x1, a.y1),
        };
        lines.insert(at, pdf::Line::new(vec![word], baseline, a.height()));
    }
    lines
}

/// The box around a line's words (`None` for a line without words).
fn line_area(line: &pdf::Line) -> Option<Area> {
    line.words.iter().fold(None, |acc, w| {
        let b = Area::of(w.x, w.y, w.width, w.height);
        Some(acc.map_or(b, |a: Area| Area {
            x0: a.x0.min(b.x0),
            y0: a.y0.min(b.y0),
            x1: a.x1.max(b.x1),
            y1: a.y1.max(b.y1),
        }))
    })
}
