//! Running the tiers over a document's prepared pages (see the
//! [module docs](super)).
//!
//! The work of one tier is cut into batches ([`plan`]): runs of at most 40
//! disputes (digit disputes and count disputes apart), bounded by an estimate of their pictures'
//! pixels. A worker takes a batch, cuts its pictures (one cutter call, so one
//! page decode, per page of the batch), splits them into requests that hold at
//! most `image_budget` bytes, writes and sends each request, and drops the
//! request's pictures when the call returns. At most `workers` batches are in
//! flight, so the pictures held at once are bounded by the batch size, not by
//! the document.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use super::Context;
use super::answer::{Asked, Verdict, parse, parse_counted};
use super::candidates::{candidates, differ_only_in_fill_loosely, has_digit, lone_omission};
use super::geometry::{LineCrop, PageGeometry, Refusal};
use super::request::{Avoid, Gapped, Item, Keys, plan, render};
use crate::correct::has_count_difference;
use crate::imageio::{MARK_BAND, PixelRect};
use crate::pipeline::crop::{Cutter, ScaledRect};
use crate::pipeline::{Alternative, PreparedPage, WordEdit};
use crate::reader::{ImagePart, MultiRequest, ReadError, Reader, media_type};

/// The most pixels, as estimated from the crops, that one batch of pictures
/// holds before it is cut: the memory bound of a batch (a picture is at most
/// 4000 x 4000 pixels, so this is four of the largest).
const MAX_BATCH_PIXELS: usize = 64 * 1024 * 1024;

/// Settings for [`run`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// How much text a request holds. Default [`Context::Document`].
    pub context: Context,
    /// The most disputes (and pictures) in one request. Default and ceiling
    /// [`MAX_DISPUTES_PER_REQUEST`](super::MAX_DISPUTES_PER_REQUEST), 40.
    pub chunk: usize,
    /// The most encoded picture bytes in one request. Default
    /// [`MAX_IMAGE_BYTES_PER_REQUEST`](super::MAX_IMAGE_BYTES_PER_REQUEST),
    /// 16 MiB. A batch whose pictures come to more is split into several
    /// requests; one picture that alone comes to more is not sent.
    pub image_budget: usize,
    /// The most bytes of text (instructions and data) in one request. Default
    /// [`MAX_TEXT_BYTES`](super::MAX_TEXT_BYTES), 256 KiB. A request over it
    /// falls back from `document` to `paragraph` to `none`, for that request
    /// only.
    pub max_text_bytes: usize,
    /// Requests of one tier in flight at once (at least 1). Default 4.
    pub workers: usize,
    /// Ask a dispute where exactly one reader read nothing and no reader
    /// read another text, as Vision's word against "nothing is printed
    /// here" ([`candidates::lone_omission`](super::candidates::lone_omission)),
    /// unless Vision's word holds a digit (such a word is never removed on
    /// one reader's omission). Off (the default, `--tiebreak-omissions` turns
    /// it on): such a dispute has no alternative and is not asked.
    pub ask_lone_omissions: bool,
    /// Ask a dispute whose picture another line crowds with that line's
    /// boxes faded ([`geometry`](super::geometry), "Crowded lines"). Off:
    /// such a dispute is not asked ([`NotSent::Crowded`]).
    pub dim_crowded: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            context: Context::Document,
            chunk: super::MAX_DISPUTES_PER_REQUEST,
            image_budget: super::MAX_IMAGE_BYTES_PER_REQUEST,
            max_text_bytes: super::MAX_TEXT_BYTES,
            workers: 4,
            ask_lone_omissions: false,
            dim_crowded: true,
        }
    }
}

/// The last attempt at a dispute whose answer was invalid: attempt 0 is the
/// request, attempt 1 asks the disputes whose answer was invalid again in
/// one request (with new keys), and attempt 2, if two or more are still
/// invalid, in two halves. So one request makes at most four calls. A
/// dispute still invalid after that stays unresolved; no answer is ever
/// mapped to another key.
pub const LAST_ATTEMPT: u32 = 2;

/// Why a dispute was not asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NotSent {
    /// No candidate besides Vision's: there is nothing to choose.
    NoAlternative,
    /// The word's picture could not be made: no usable box, or the cut failed.
    NoCrop,
    /// The word's box is degenerate or lies mostly outside its line or the
    /// page, so the bar could not mark it.
    BadTarget,
    /// A box of another line reaches into the picture by more than a sliver,
    /// so the picture would show words of another line.
    Crowded,
    /// The picture passes 4000 pixels on a side even at 1x, or its encoded
    /// size alone is over the request's byte budget.
    PictureTooLarge,
    /// The request's text is over the byte limit even with no context.
    TextTooLarge,
    /// A count dispute whose candidates, cut to the most a dispute can have
    /// ([`MAX_CANDIDATES`](super::candidates::MAX_CANDIDATES)), no longer
    /// hold two texts that differ in a count: there is no count left to
    /// ask about, and it is never asked as an ordinary dispute.
    CountCut,
    /// Every reading differs from Vision's word only in fill runs, loosely
    /// ([`candidates::differ_only_in_fill_loosely`](super::candidates::differ_only_in_fill_loosely)):
    /// settled as Vision's word without asking.
    FillOnly,
    /// The run was asked to stop before this dispute's call was made.
    Stopped,
    /// The run handed out every key it has ([`Keys`](super::request::Keys)).
    NoKey,
}

impl NotSent {
    /// A short name for summaries; no document text.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::FillOnly => "fill only, Vision's word kept",
            Self::NoAlternative => "no alternative",
            Self::NoCrop => "no picture",
            Self::BadTarget => "unusable word box",
            Self::Crowded => "crowded by another line",
            Self::PictureTooLarge => "picture too large",
            Self::TextTooLarge => "text too large",
            Self::CountCut => "count variants past the candidate limit",
            Self::Stopped => "stopped before asking",
            Self::NoKey => "no key left",
        }
    }
}

impl From<Refusal> for NotSent {
    fn from(refusal: Refusal) -> Self {
        match refusal {
            Refusal::NoBox => Self::NoCrop,
            Refusal::BadTarget => Self::BadTarget,
            Refusal::Crowded => Self::Crowded,
            Refusal::TooLarge => Self::PictureTooLarge,
        }
    }
}

/// What one tier did to one dispute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fate {
    /// Resolved to Vision's own text (no change).
    ToVision,
    /// Resolved to another candidate (an index into the candidates).
    ToCandidate(usize),
    /// Resolved to "nothing is printed here": the word is removed.
    Removed,
    /// The tiebreaker answered `"?"`.
    CannotTell,
    /// The answer was unusable for this dispute.
    Invalid,
    /// The request failed (an error or a timeout).
    Failed,
    /// Never asked.
    NotSent(NotSent),
}

/// What one tier did on one page, as counts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TierStats {
    /// The tier's label (the reader's name).
    pub tier: String,
    /// Disputes of the page in requests that were sent.
    pub sent: usize,
    /// Of those, count disputes (asked to count).
    pub count_sent: usize,
    /// Resolved to Vision's text.
    pub to_vision: usize,
    /// Resolved to another candidate.
    pub to_other: usize,
    /// Resolved to "nothing": the word was removed.
    pub removed: usize,
    /// Answered `"?"`.
    pub cannot_tell: usize,
    /// Answered with something unusable.
    pub invalid: usize,
    /// In a request that failed.
    pub failed: usize,
    /// Disputes that were not asked at all.
    pub not_sent: usize,
    /// The same, by reason.
    pub not_sent_why: BTreeMap<NotSent, usize>,
    /// Requests that held at least one of the page's disputes.
    pub requests: usize,
    /// Of those, retries of disputes whose answer was invalid
    /// ([`LAST_ATTEMPT`]).
    pub retries: usize,
    /// Of those, requests that had to fall back to less context than was
    /// asked for because their text was over the byte limit.
    pub context_fallbacks: usize,
    /// The wall time of those requests, each in full.
    pub wall: Duration,
}

/// One dispute with everything the tiers said about it. Holds document text:
/// printed only with `--show-text`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    /// The word's number in layout order.
    pub word: usize,
    /// Vision's text.
    pub vision: String,
    /// The candidates, Vision's first.
    pub candidates: Vec<Option<String>>,
    /// A count dispute ([`Dispute::count`](crate::pipeline::Dispute::count)).
    pub count: bool,
    /// Asked as Vision's word against "nothing is printed here" on one
    /// reader's omission ([`Options::ask_lone_omissions`]).
    pub lone: bool,
    /// Its picture has another line's boxes faded ([`Options::dim_crowded`]).
    pub dimmed: bool,
    /// What each tier did, in tier order, until one resolved it.
    pub fates: Vec<(String, Fate)>,
}

/// One request that was sent. No document text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestReport {
    /// The tier's label.
    pub tier: String,
    /// Disputes in the request.
    pub disputes: usize,
    /// Pictures in the request (one per dispute).
    pub images: usize,
    /// The size of the request's text (instructions and data), in bytes.
    pub text_bytes: usize,
    /// The size of its pictures, in bytes.
    pub image_bytes: usize,
    /// Whether it is a request of digit disputes (no document text).
    pub digit: bool,
    /// Whether it is a request of count disputes (no document text, the
    /// count instructions).
    pub count: bool,
    /// The context level its text holds.
    pub context: Context,
    /// The context level that was asked for; `context` is lower when the text
    /// was over the byte limit.
    pub requested: Context,
    /// How long the call took.
    pub wall: Duration,
    /// The failure, as its safe-to-print kind, or `None` if the tiebreaker
    /// answered.
    pub error: Option<String>,
    /// 0 for a request, 1 or 2 for a retry of disputes whose answer was
    /// invalid ([`LAST_ATTEMPT`]).
    pub attempt: u32,
}

/// Counts, sizes, context level, time and the kind of failure; no document
/// text.
impl fmt::Display for RequestReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: {} disputes, {} images ({} bytes), {} bytes of text, context {}",
            self.tier, self.disputes, self.images, self.image_bytes, self.text_bytes, self.context,
        )?;
        if self.context != self.requested {
            write!(f, " (asked for {}, too long)", self.requested)?;
        }
        write!(
            f,
            "{}",
            match (self.count, self.digit) {
                (true, _) => " (count rule)",
                (false, true) => " (digit rule)",
                (false, false) => "",
            },
        )?;
        if self.attempt > 0 {
            write!(f, " (retry {} after an invalid answer)", self.attempt)?;
        }
        write!(f, ", {:.2}s", self.wall.as_secs_f64())?;
        match &self.error {
            Some(error) => write!(f, ", failed: {error}"),
            None => Ok(()),
        }
    }
}

impl TierStats {
    /// The line of the page summary for this tier: counts only.
    fn write(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "tiebreak {}: {} sent{}, {} to Vision's word, {} to another candidate, {} removed, {} cannot tell, {} invalid, {} failed",
            self.tier,
            self.sent,
            if self.count_sent > 0 {
                format!(" ({} on a count)", self.count_sent)
            } else {
                String::new()
            },
            self.to_vision,
            self.to_other,
            self.removed,
            self.cannot_tell,
            self.invalid,
            self.failed
        )?;
        if self.not_sent > 0 {
            let why: Vec<String> = self
                .not_sent_why
                .iter()
                .map(|(why, n)| format!("{n} {}", why.label()))
                .collect();
            write!(f, ", {} not asked ({})", self.not_sent, why.join(", "))?;
        }
        write!(f, "; {} requests", self.requests)?;
        if self.retries > 0 {
            write!(f, " ({} retries after an invalid answer)", self.retries)?;
        }
        write!(f, ", {:.2}s", self.wall.as_secs_f64())?;
        if self.context_fallbacks > 0 {
            write!(
                f,
                ", {} with less context than asked (text over the limit)",
                self.context_fallbacks
            )?;
        }
        Ok(())
    }
}

impl fmt::Display for TierStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write(f)
    }
}

impl Record {
    /// The line of the page summary for this dispute. Holds document text.
    pub(crate) fn write(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shown: Vec<String> = self
            .candidates
            .iter()
            .map(|c| c.clone().unwrap_or_else(|| "<nothing>".to_owned()))
            .collect();
        // The kind labels end with "(count)" when there is one.
        let label = format!(
            "{}{}{}",
            if self.lone {
                " (one reader saw nothing)"
            } else {
                ""
            },
            if self.dimmed {
                " (neighbours faded)"
            } else {
                ""
            },
            if self.count { " (count)" } else { "" }
        );
        write!(
            f,
            "tiebreak word {}{label}: {} ->",
            self.word,
            shown.join(" | ")
        )?;
        for (n, (tier, fate)) in self.fates.iter().enumerate() {
            write!(f, "{} {tier}: ", if n == 0 { "" } else { ";" })?;
            match fate {
                Fate::ToVision | Fate::ToCandidate(_) => {
                    let index = if let Fate::ToCandidate(i) = fate {
                        *i
                    } else {
                        0
                    };
                    let letter = char::from(b'A' + u8::try_from(index.min(25)).unwrap_or(0));
                    write!(
                        f,
                        "{letter} ({})",
                        shown.get(index).map_or("", String::as_str)
                    )?;
                }
                Fate::Removed => write!(f, "removed")?,
                Fate::CannotTell => write!(f, "cannot tell")?,
                Fate::Invalid => write!(f, "invalid answer")?,
                Fate::Failed => write!(f, "request failed")?,
                Fate::NotSent(why) => write!(f, "not asked ({})", why.label())?,
            }
        }
        Ok(())
    }
}

/// Everything a run sent.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    /// Every request, tier by tier.
    pub requests: Vec<RequestReport>,
}

/// Settle the disputes of `pages` with `tiers` in order (see the
/// [module docs](super)). `images[i]` is page `i`'s JPEG, as the readers saw
/// it (show-through removed). Pages without a
/// [`TextLayer`](crate::pipeline::TextLayer) are skipped. A page's changes are
/// applied to it as each tier finishes, and its summary gets the tier's
/// counts ([`PageSummary::tiebreak`](crate::pipeline::PageSummary::tiebreak))
/// and one [`Record`] per dispute.
///
/// A failed request, a failed picture and an unusable answer never fail the
/// run: the disputes concerned stay unresolved for the next tier, or keep
/// Vision's word.
#[must_use]
pub fn run<B: AsRef<[u8]> + Sync>(
    pages: &mut [PreparedPage],
    images: &[B],
    tiers: &[Box<dyn Reader>],
    cutter: &dyn Cutter,
    options: &Options,
) -> Report {
    run_stoppable(pages, images, tiers, cutter, options, None)
}

/// [`run`] under a stop flag: once `stop` is set, no further call is made
/// (no first request, retry, half or tier; a call already made runs to its
/// end). A dispute whose call was not made keeps Vision's word: it is
/// counted as not asked ([`NotSent::Stopped`]), or, if it was waiting for a
/// retry after an invalid answer, as invalid.
#[must_use]
pub fn run_stoppable<B: AsRef<[u8]> + Sync>(
    pages: &mut [PreparedPage],
    images: &[B],
    tiers: &[Box<dyn Reader>],
    cutter: &dyn Cutter,
    options: &Options,
    stop: Option<&AtomicBool>,
) -> Report {
    let mut report = Report::default();
    if tiers.is_empty() {
        return report;
    }
    let (mut entries, gaps) = collect(pages, options);
    if entries.is_empty() {
        return report;
    }
    let mut stats: Vec<Vec<TierStats>> = vec![Vec::new(); pages.len()];
    // One allocator for the whole run: no two calls share a key.
    let keys = Keys::new();
    for (t, tier) in tiers.iter().enumerate() {
        let label = tier_label(tier.as_ref(), t);
        run_tier(
            &Tier {
                reader: tier.as_ref(),
                label: &label,
                index: t,
                keys: &keys,
                stop,
            },
            &mut Ground {
                pages,
                images,
                cutter,
                entries: &mut entries,
                gaps: &gaps,
                stats: &mut stats,
            },
            options,
            &mut report,
        );
    }
    for (p, page) in pages.iter_mut().enumerate() {
        page.summary.tiebreak = std::mem::take(&mut stats[p]);
        page.summary.tiebreak_records = entries
            .iter()
            .filter(|e| e.page == p)
            .map(|e| Record {
                word: e.word,
                vision: e.vision.clone(),
                candidates: e.candidates.clone(),
                count: e.count,
                lone: e.lone,
                dimmed: !e.dims.is_empty(),
                fates: e.fates.clone(),
            })
            .collect();
    }
    report
}

/// A dispute on its way through the tiers.
struct Entry {
    page: usize,
    word: usize,
    /// The number in the document, from 1.
    number: usize,
    vision: String,
    candidates: Vec<Option<String>>,
    /// A count dispute: asked apart, to count, with a narrower picture.
    count: bool,
    /// Asked on one reader's omission ([`Options::ask_lone_omissions`]).
    lone: bool,
    /// The layout block of the word.
    block: usize,
    /// Where and how to cut the picture, if the word may have one.
    crop: Option<LineCrop>,
    /// The parts of the picture to fade (another line's boxes); empty for
    /// a picture no other line crowds.
    dims: Vec<PixelRect>,
    /// Why the dispute can not (any longer) be asked, if it can not.
    refused: Option<NotSent>,
    /// What each tier did, until one resolved the dispute.
    fates: Vec<(String, Fate)>,
    /// A tier chose a candidate (possibly Vision's).
    resolved: bool,
}

impl Entry {
    fn open(&self) -> bool {
        self.refused.is_none() && !self.resolved
    }
}

/// The tier a request goes to.
struct Tier<'a> {
    reader: &'a dyn Reader,
    label: &'a str,
    /// Its place in the tier order, from 0; the first tier counts the
    /// disputes that are never asked.
    index: usize,
    /// The run's keys.
    keys: &'a Keys,
    /// The run's stop flag.
    stop: Option<&'a AtomicBool>,
}

/// Whether the run was asked to stop.
fn stopped(stop: Option<&AtomicBool>) -> bool {
    stop.is_some_and(|s| s.load(Ordering::SeqCst))
}

/// What a tier works on and changes.
struct Ground<'a, B> {
    pages: &'a mut [PreparedPage],
    images: &'a [B],
    cutter: &'a dyn Cutter,
    entries: &'a mut [Entry],
    /// Per page, every word that was ever disputed, with its number.
    gaps: &'a [HashMap<usize, usize>],
    stats: &'a mut [Vec<TierStats>],
}

/// The reader's label, with a panic in `name()` taken as a placeholder.
fn tier_label(reader: &dyn Reader, index: usize) -> String {
    catch_unwind(AssertUnwindSafe(|| reader.name().to_owned()))
        .unwrap_or_else(|_| format!("tier {} (name() panicked)", index + 1))
}

/// Every dispute of every page, numbered across the document in reading
/// order: the disputed words (which include the replacements held as
/// dissimilar) and the replacements held back by the digit rule. The second
/// value is, per page, the gap map: every word that is a dispute, whatever
/// happens to it later, with its number. It is made here once and never
/// shrinks, so a word that was ever disputed is a gap in the text of every
/// tier, one settled as fill only ([`NotSent::FillOnly`]) included.
fn collect(pages: &[PreparedPage], options: &Options) -> (Vec<Entry>, Vec<HashMap<usize, usize>>) {
    let mut entries = Vec::new();
    let mut gaps: Vec<HashMap<usize, usize>> = vec![HashMap::new(); pages.len()];
    for (p, page) in pages.iter().enumerate() {
        let Some(layer) = &page.text else { continue };
        let mut found: Vec<(usize, &str, Vec<Alternative>, bool)> = page
            .summary
            .disputed
            .iter()
            .map(|d| (d.word, d.vision.as_str(), d.alternatives.clone(), d.count))
            .collect();
        found.extend(page.summary.held.iter().map(|h| {
            (
                h.word,
                h.vision.as_str(),
                vec![Alternative {
                    text: Some(h.text.clone()),
                    readers: h.readers.clone(),
                }],
                false,
            )
        }));
        if found.is_empty() {
            continue;
        }
        found.sort_by_key(|(word, ..)| *word);
        // The page's median line height is worked out here, once.
        let geometry = PageGeometry::new(layer.vision());
        for (word, vision, alternatives, count) in found {
            let position = layer.locate(word);
            let mut candidates = candidates(vision, &alternatives);
            // A word with a digit is never removed on one reader's omission.
            let lone = options.ask_lone_omissions
                && candidates.len() < 2
                && !has_digit(vision)
                && lone_omission(vision, &alternatives);
            if lone {
                candidates.push(None);
            }
            let (crop, dims, refused) = if differ_only_in_fill_loosely(vision, &alternatives) {
                (None, Vec::new(), Some(NotSent::FillOnly))
            } else if candidates.len() < 2 {
                (None, Vec::new(), Some(NotSent::NoAlternative))
            } else if count
                && !has_count_difference(candidates.iter().flatten().map(String::as_str))
            {
                // The pipeline puts the texts that differ in a count first
                // in each class, so this happens only when they are past
                // the cap.
                (None, Vec::new(), Some(NotSent::CountCut))
            } else {
                match position.map_or(Err(Refusal::NoBox), |pos| {
                    geometry.picture(pos.line, pos.index, count, options.dim_crowded)
                }) {
                    Ok((crop, dims)) => (Some(crop), dims, None),
                    Err(refusal) => (None, Vec::new(), Some(NotSent::from(refusal))),
                }
            };
            let number = entries.len() + 1;
            gaps[p].insert(word, number);
            entries.push(Entry {
                page: p,
                word,
                number,
                vision: vision.to_owned(),
                candidates,
                count,
                lone,
                block: position.map_or(0, |pos| pos.block),
                crop,
                dims,
                refused,
                fates: Vec::new(),
                resolved: false,
            });
        }
    }
    (entries, gaps)
}

/// What came back from one request.
struct Reply {
    result: Result<String, ReadError>,
    wall: Duration,
}

/// One request that was made (a first request, or a retry).
struct Sent {
    /// Indices into the entries.
    members: Vec<usize>,
    text_bytes: usize,
    image_bytes: usize,
    context: Context,
    requested: Context,
    digit: bool,
    count: bool,
    attempt: u32,
    wall: Duration,
    /// The failure, as its safe-to-print kind.
    error: Option<String>,
}

/// What one batch did: the disputes it found it could not send, the
/// requests it made, and each asked dispute's last verdict (`None` when its
/// request failed).
#[derive(Default)]
struct BatchOutcome {
    refused: Vec<(usize, NotSent)>,
    sent: Vec<Sent>,
    verdicts: Vec<(usize, Option<Verdict>)>,
}

/// What a worker needs to process a batch.
struct Shared<'a, B> {
    tier: &'a Tier<'a>,
    cutter: &'a dyn Cutter,
    images: &'a [B],
    entries: &'a [Entry],
    gapped: &'a Gapped,
    /// The tier's page text, which keys must not occur in.
    avoid: &'a Avoid,
    options: &'a Options,
}

/// One tier over every dispute that is still open.
fn run_tier<B: AsRef<[u8]> + Sync>(
    tier: &Tier<'_>,
    ground: &mut Ground<'_, B>,
    options: &Options,
    report: &mut Report,
) {
    // Disputes that can never be asked leave the pipeline at the first tier.
    if tier.index == 0 {
        for e in ground.entries.iter_mut().filter(|e| e.refused.is_some()) {
            if let Some(why) = e.refused {
                note_refusal(e, why, tier.label, ground.stats);
            }
        }
    }

    let open: Vec<usize> = (0..ground.entries.len())
        .filter(|&i| ground.entries[i].open())
        .collect();
    if open.is_empty() {
        return;
    }
    if stopped(tier.stop) {
        for &i in &open {
            let e = &mut ground.entries[i];
            e.refused = Some(NotSent::Stopped);
            note_refusal(e, NotSent::Stopped, tier.label, ground.stats);
        }
        return;
    }
    // Every dispute of the document is a gap, asked or not, settled or not;
    // other words show their current text.
    let gapped = Gapped::new(
        ground
            .pages
            .iter()
            .zip(ground.gaps)
            .map(|(page, gaps)| {
                page.text
                    .as_ref()
                    .map_or_else(Vec::new, |layer| layer.context_texts(gaps))
            })
            .collect(),
    );
    let avoid = Avoid::from_texts(gapped.pages().iter().flatten().map(String::as_str));
    let items: Vec<Item> = open
        .iter()
        .map(|&i| {
            let e = &ground.entries[i];
            Item {
                number: e.number,
                page: e.page,
                block: e.block,
                candidates: e.candidates.clone(),
                image_bytes: e.crop.as_ref().map_or(0, picture_pixels),
                count: e.count,
                dimmed: !e.dims.is_empty(),
            }
        })
        .collect();
    let batches: Vec<Vec<usize>> = plan(&items, options.chunk, MAX_BATCH_PIXELS)
        .into_iter()
        .map(|batch| batch.into_iter().map(|k| open[k]).collect())
        .collect();

    let outcomes = {
        let shared = Shared {
            tier,
            cutter: ground.cutter,
            images: ground.images,
            entries: ground.entries,
            gapped: &gapped,
            avoid: &avoid,
            options,
        };
        parallel(batches.len(), options.workers, |at| {
            process_batch(&shared, &batches[at])
        })
    };

    let mut edits: Vec<Vec<WordEdit>> = vec![Vec::new(); ground.pages.len()];
    for (batch, outcome) in batches.iter().zip(outcomes) {
        let outcome = outcome.unwrap_or_else(|| never_made(batch));
        for (i, why) in outcome.refused {
            let e = &mut ground.entries[i];
            e.refused = Some(why);
            note_refusal(e, why, tier.label, ground.stats);
        }
        for (i, verdict) in outcome.verdicts {
            let e = &mut ground.entries[i];
            let s = tier_stats(ground.stats, e.page, tier.label);
            s.sent += 1;
            s.count_sent += usize::from(e.count);
            let fate = settle(e, verdict, s, &mut edits[e.page]);
            e.fates.push((tier.label.to_owned(), fate));
        }
        for request in outcome.sent {
            note_request(tier, ground, &request, report);
        }
    }
    for (page, edits) in ground.pages.iter_mut().zip(&edits) {
        page.retext(edits);
    }
}

/// The outcome for a batch that no worker took: its disputes' request failed.
fn never_made(batch: &[usize]) -> BatchOutcome {
    BatchOutcome {
        refused: Vec::new(),
        sent: vec![Sent {
            members: batch.to_vec(),
            text_bytes: 0,
            image_bytes: 0,
            context: Context::None,
            requested: Context::None,
            digit: false,
            count: false,
            attempt: 0,
            wall: Duration::ZERO,
            error: Some(ReadError::Spawn("the request was never made".to_owned()).to_string()),
        }],
        verdicts: batch.iter().map(|&i| (i, None)).collect(),
    }
}

/// An estimate of the pixels of a dispute's picture, band included.
fn picture_pixels(crop: &LineCrop) -> usize {
    let width = u64::from(crop.rect.width) * u64::from(crop.scale);
    let height = u64::from(crop.rect.height) * u64::from(crop.scale) + u64::from(MARK_BAND);
    usize::try_from(width.saturating_mul(height)).unwrap_or(usize::MAX)
}

/// Record that `e` is not asked, and why.
fn note_refusal(e: &mut Entry, why: NotSent, tier: &str, stats: &mut [Vec<TierStats>]) {
    e.fates.push((tier.to_owned(), Fate::NotSent(why)));
    let s = tier_stats(stats, e.page, tier);
    s.not_sent += 1;
    *s.not_sent_why.entry(why).or_default() += 1;
}

/// Count one request on the pages of its disputes, and report it.
fn note_request<B>(
    tier: &Tier<'_>,
    ground: &mut Ground<'_, B>,
    request: &Sent,
    report: &mut Report,
) {
    let mut touched: Vec<usize> = Vec::new();
    for &i in &request.members {
        let page = ground.entries[i].page;
        if !touched.contains(&page) {
            touched.push(page);
        }
    }
    for page in touched {
        let s = tier_stats(ground.stats, page, tier.label);
        s.requests += 1;
        s.retries += usize::from(request.attempt > 0);
        s.wall += request.wall;
        if request.context != request.requested {
            s.context_fallbacks += 1;
        }
    }
    report.requests.push(RequestReport {
        tier: tier.label.to_owned(),
        disputes: request.members.len(),
        images: request.members.len(),
        text_bytes: request.text_bytes,
        image_bytes: request.image_bytes,
        digit: request.digit,
        count: request.count,
        context: request.context,
        requested: request.requested,
        wall: request.wall,
        error: request.error.clone(),
        attempt: request.attempt,
    });
}

/// The statistics of `tier` on `page`, started if this is the tier's first.
fn tier_stats<'a>(stats: &'a mut [Vec<TierStats>], page: usize, tier: &str) -> &'a mut TierStats {
    let list = &mut stats[page];
    if list.last().is_none_or(|s| s.tier != tier) {
        list.push(TierStats {
            tier: tier.to_owned(),
            ..TierStats::default()
        });
    }
    list.last_mut().expect("a tier was just pushed")
}

/// What one answer does to one dispute: its fate, counted in `stats`, and
/// the edit it makes to the text layer, pushed to `edits`.
fn settle(
    e: &mut Entry,
    verdict: Option<Verdict>,
    stats: &mut TierStats,
    edits: &mut Vec<WordEdit>,
) -> Fate {
    match verdict {
        None => {
            stats.failed += 1;
            Fate::Failed
        }
        Some(Verdict::Invalid) => {
            stats.invalid += 1;
            Fate::Invalid
        }
        Some(Verdict::CannotTell) => {
            stats.cannot_tell += 1;
            Fate::CannotTell
        }
        Some(Verdict::Pick(0)) => {
            stats.to_vision += 1;
            e.resolved = true;
            Fate::ToVision
        }
        Some(Verdict::Pick(k)) => {
            e.resolved = true;
            if let Some(Some(text)) = e.candidates.get(k) {
                stats.to_other += 1;
                edits.push(WordEdit::Replace {
                    word: e.word,
                    text: text.clone(),
                });
                Fate::ToCandidate(k)
            } else {
                stats.removed += 1;
                edits.push(WordEdit::Remove { word: e.word });
                Fate::Removed
            }
        }
    }
}

/// `count` jobs, at most `workers` at a time; `result[i]` is job `i`'s result
/// (`None` if no thread ever ran it).
fn parallel<T: Send>(
    count: usize,
    workers: usize,
    job: impl Fn(usize) -> T + Sync,
) -> Vec<Option<T>> {
    let slots: Mutex<Vec<Option<T>>> = Mutex::new((0..count).map(|_| None).collect());
    let next = AtomicUsize::new(0);
    let work = || {
        loop {
            let at = next.fetch_add(1, Ordering::SeqCst);
            if at >= count {
                break;
            }
            let result = job(at);
            slots.lock().unwrap_or_else(PoisonError::into_inner)[at] = Some(result);
        }
    };
    thread::scope(|scope| {
        for _ in 1..workers.max(1).min(count) {
            // A thread that cannot start leaves its share to the others.
            let _ = thread::Builder::new().spawn_scoped(scope, work);
        }
        work();
    });
    slots.into_inner().unwrap_or_else(PoisonError::into_inner)
}

/// One batch: cut its pictures, split them into requests within the byte
/// budget, and make each request, dropping its pictures when it returns.
fn process_batch<B: AsRef<[u8]>>(shared: &Shared<'_, B>, members: &[usize]) -> BatchOutcome {
    let entries = shared.entries;
    let mut outcome = BatchOutcome::default();
    if stopped(shared.tier.stop) {
        outcome.refused = members.iter().map(|&i| (i, NotSent::Stopped)).collect();
        return outcome;
    }
    let (mut pictures, refused) = cut_batch(shared, members);
    outcome.refused = refused;

    // Requests of at most `image_budget` encoded bytes; a picture over the
    // budget by itself is not sent.
    let budget = shared.options.image_budget;
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let (mut current, mut bytes) = (Vec::new(), 0_usize);
    for (k, picture) in pictures.iter().enumerate() {
        let Some(picture) = picture else { continue };
        if picture.len() > budget {
            outcome.refused.push((members[k], NotSent::PictureTooLarge));
            continue;
        }
        if !current.is_empty() && bytes.saturating_add(picture.len()) > budget {
            groups.push(std::mem::take(&mut current));
            bytes = 0;
        }
        current.push(k);
        bytes += picture.len();
    }
    if !current.is_empty() {
        groups.push(current);
    }

    // A batch holds disputes of one kind (`plan`).
    let count = members.first().is_some_and(|&i| entries[i].count);
    let digit = !count
        && members
            .first()
            .is_some_and(|&i| super::candidates::is_digit_dispute(&entries[i].candidates));
    let requested = if digit || count {
        Context::None
    } else {
        shared.options.context
    };
    let kind = Asking {
        members,
        digit,
        count,
        requested,
    };
    for group in groups {
        ask_group(shared, &kind, &pictures, &group, &mut outcome);
        // The group's pictures are dropped as soon as its disputes are
        // settled (retries included).
        for &k in &group {
            pictures[k] = None;
        }
    }
    outcome
}

/// What every request of one batch shares.
struct Asking<'a> {
    /// The batch's members (indices into the entries).
    members: &'a [usize],
    digit: bool,
    count: bool,
    /// The context level the batch's requests ask for.
    requested: Context,
}

/// The request items of the batch positions `ks` (positions in `members`,
/// each with its picture in `pictures`).
fn group_items(
    entries: &[Entry],
    members: &[usize],
    pictures: &[Option<Vec<u8>>],
    ks: &[usize],
) -> Vec<Item> {
    ks.iter()
        .map(|&k| {
            let e = &entries[members[k]];
            Item {
                number: e.number,
                page: e.page,
                block: e.block,
                candidates: e.candidates.clone(),
                image_bytes: pictures[k].as_ref().map_or(0, Vec::len),
                count: e.count,
                dimmed: !e.dims.is_empty(),
            }
        })
        .collect()
}

/// The verdicts of a reply `text` to a request that named `items` by `keys`
/// (a count request's reply in the count format).
fn judge(count: bool, text: &str, keys: &[String], items: &[Item]) -> Vec<Verdict> {
    let asked: Vec<Asked> = keys
        .iter()
        .zip(items)
        .map(|(key, item)| Asked {
            key,
            candidates: item.candidates.len(),
        })
        .collect();
    if count {
        parse_counted(text, &asked)
    } else {
        parse(text, &asked)
    }
}

/// Ask one group of a batch (positions in the batch, each with a picture),
/// retrying the disputes whose answer is invalid: once more together, then
/// in two halves ([`LAST_ATTEMPT`]), each retry with keys no call of the
/// run used before ([`Keys`]). The last verdict of each dispute goes to
/// `outcome`. Once the run is asked to stop, no call is made: a dispute not
/// yet asked is not sent ([`NotSent::Stopped`]), one waiting for a retry
/// keeps its invalid answer.
fn ask_group<B: AsRef<[u8]>>(
    shared: &Shared<'_, B>,
    kind: &Asking<'_>,
    pictures: &[Option<Vec<u8>>],
    group: &[usize],
    outcome: &mut BatchOutcome,
) {
    let members = kind.members;
    // A call not made: at a first attempt its disputes are not sent; a
    // retry's keep the invalid answer that they were to be asked again for.
    let not_made = |ks: &[usize], attempt: u32, why: NotSent, outcome: &mut BatchOutcome| {
        if attempt == 0 {
            outcome
                .refused
                .extend(ks.iter().map(|&k| (members[k], why)));
        } else {
            outcome
                .verdicts
                .extend(ks.iter().map(|&k| (members[k], Some(Verdict::Invalid))));
        }
    };
    let mut queue: VecDeque<(Vec<usize>, u32)> = VecDeque::from([(group.to_vec(), 0)]);
    while let Some((ks, attempt)) = queue.pop_front() {
        let items = group_items(shared.entries, members, pictures, &ks);
        let refs: Vec<&Item> = items.iter().collect();
        if stopped(shared.tier.stop) {
            not_made(&ks, attempt, NotSent::Stopped, outcome);
            continue;
        }
        let Some(keys) = shared
            .tier
            .keys
            .assign(shared.tier.index, attempt, &refs, shared.avoid)
        else {
            not_made(&ks, attempt, NotSent::NoKey, outcome);
            continue;
        };
        let Some(rendered) = render(
            &refs,
            shared.gapped,
            kind.requested,
            shared.options.max_text_bytes,
            &keys,
        ) else {
            outcome
                .refused
                .extend(ks.iter().map(|&k| (members[k], NotSent::TextTooLarge)));
            continue;
        };
        let parts: Vec<ImagePart<'_>> = ks
            .iter()
            .filter_map(|&k| pictures[k].as_deref())
            .map(|bytes| ImagePart {
                bytes,
                media_type: media_type(bytes),
            })
            .collect();
        let image_bytes = parts.iter().map(|p| p.bytes.len()).sum();
        let reply = send(shared.tier.reader, &rendered.system, &parts, &rendered.text);
        outcome.sent.push(Sent {
            members: ks.iter().map(|&k| members[k]).collect(),
            text_bytes: rendered.bytes(),
            image_bytes,
            context: rendered.context,
            requested: rendered.requested,
            digit: kind.digit,
            count: kind.count,
            attempt,
            wall: reply.wall,
            error: reply.result.as_ref().err().map(ToString::to_string),
        });
        let Ok(text) = reply.result else {
            // A failed retry leaves the invalid answer that it was asked
            // again for.
            let verdict = (attempt > 0).then_some(Verdict::Invalid);
            outcome
                .verdicts
                .extend(ks.iter().map(|&k| (members[k], verdict)));
            continue;
        };
        let verdicts = judge(kind.count, &text, &rendered.keys, &items);
        let invalid = verdicts.iter().filter(|&&v| v == Verdict::Invalid).count();
        // Once more together, then (two or more still invalid) in halves.
        let retry = attempt == 0 || (attempt < LAST_ATTEMPT && invalid > 1);
        let mut again = Vec::new();
        for (&k, verdict) in ks.iter().zip(verdicts) {
            if verdict == Verdict::Invalid && retry {
                again.push(k);
            } else {
                outcome.verdicts.push((members[k], Some(verdict)));
            }
        }
        if again.is_empty() {
            continue;
        }
        if attempt == 0 {
            queue.push_back((again, 1));
        } else {
            let second = again.split_off(again.len().div_ceil(2));
            queue.push_back((again, attempt + 1));
            queue.push_back((second, attempt + 1));
        }
    }
}

/// The pictures of a batch's disputes, one cutter call per page. `result.0[k]`
/// is member `k`'s picture, `None` if it could not be cut; the second value
/// lists those members with the reason.
#[allow(clippy::type_complexity)]
fn cut_batch<B: AsRef<[u8]>>(
    shared: &Shared<'_, B>,
    members: &[usize],
) -> (Vec<Option<Vec<u8>>>, Vec<(usize, NotSent)>) {
    let entries = shared.entries;
    let mut pictures: Vec<Option<Vec<u8>>> = vec![None; members.len()];
    let mut pages: Vec<usize> = Vec::new();
    for &i in members {
        if !pages.contains(&entries[i].page) {
            pages.push(entries[i].page);
        }
    }
    for page in pages {
        let wanted: Vec<usize> = (0..members.len())
            .filter(|&k| entries[members[k]].page == page)
            .collect();
        let jobs: Vec<ScaledRect> = wanted
            .iter()
            .filter_map(|&k| entries[members[k]].crop)
            .map(|c| ScaledRect {
                rect: c.rect,
                scale: c.scale,
                mark: Some(c.mark),
            })
            .collect();
        let Some(image) = shared.images.get(page) else {
            continue;
        };
        if jobs.len() != wanted.len() {
            continue;
        }
        let dims: Vec<&[PixelRect]> = wanted
            .iter()
            .map(|&k| entries[members[k]].dims.as_slice())
            .collect();
        let mut cuts = catch_unwind(AssertUnwindSafe(|| {
            if dims.iter().any(|d| !d.is_empty()) {
                shared
                    .cutter
                    .cut_scaled_dimmed(image.as_ref(), &jobs, &dims)
            } else {
                shared.cutter.cut_scaled(image.as_ref(), &jobs)
            }
        }))
        .unwrap_or_default();
        cuts.resize_with(jobs.len(), || Err("no picture".to_owned()));
        for (&k, cut) in wanted.iter().zip(cuts) {
            pictures[k] = cut.ok().filter(|bytes| !bytes.is_empty());
        }
    }
    let refused = pictures
        .iter()
        .enumerate()
        .filter(|(_, p)| p.is_none())
        .map(|(k, _)| (members[k], NotSent::NoCrop))
        .collect();
    (pictures, refused)
}

/// One timed request; a panic in the reader is a failed call.
fn send(reader: &dyn Reader, system: &str, images: &[ImagePart<'_>], text: &str) -> Reply {
    let started = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(|| {
        reader.ask(&MultiRequest {
            system,
            images,
            text,
        })
    }))
    .unwrap_or(Err(ReadError::Panicked));
    Reply {
        result,
        wall: started.elapsed(),
    }
}
