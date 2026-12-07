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

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use super::Context;
use super::answer::{Asked, Verdict, parse, parse_counted};
use super::candidates::candidates;
use super::geometry::{LineCrop, PageGeometry, Refusal};
use super::request::{Gapped, Item, plan, render};
use crate::correct::has_count_difference;
use crate::imageio::MARK_BAND;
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
}

impl Default for Options {
    fn default() -> Self {
        Self {
            context: Context::Document,
            chunk: super::MAX_DISPUTES_PER_REQUEST,
            image_budget: super::MAX_IMAGE_BYTES_PER_REQUEST,
            max_text_bytes: super::MAX_TEXT_BYTES,
            workers: 4,
        }
    }
}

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
}

impl NotSent {
    /// A short name for summaries; no document text.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::NoAlternative => "no alternative",
            Self::NoCrop => "no picture",
            Self::BadTarget => "unusable word box",
            Self::Crowded => "crowded by another line",
            Self::PictureTooLarge => "picture too large",
            Self::TextTooLarge => "text too large",
            Self::CountCut => "count variants past the candidate limit",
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
            "{}, {:.2}s",
            match (self.count, self.digit) {
                (true, _) => " (count rule)",
                (false, true) => " (digit rule)",
                (false, false) => "",
            },
            self.wall.as_secs_f64()
        )?;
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
        write!(
            f,
            "; {} requests, {:.2}s",
            self.requests,
            self.wall.as_secs_f64()
        )?;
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
        let label = if self.count { " (count)" } else { "" };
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
/// [module docs](super)). `images[i]` is page `i`'s JPEG. Pages without a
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
    let mut report = Report::default();
    if tiers.is_empty() {
        return report;
    }
    let (mut entries, gaps) = collect(pages);
    if entries.is_empty() {
        return report;
    }
    let mut stats: Vec<Vec<TierStats>> = vec![Vec::new(); pages.len()];
    for (t, tier) in tiers.iter().enumerate() {
        let label = tier_label(tier.as_ref(), t);
        run_tier(
            &Tier {
                reader: tier.as_ref(),
                label: &label,
                first: t == 0,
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
    /// The layout block of the word.
    block: usize,
    /// Where and how to cut the picture, if the word may have one.
    crop: Option<LineCrop>,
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
    /// The first tier counts the disputes that are never asked.
    first: bool,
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
/// tier.
fn collect(pages: &[PreparedPage]) -> (Vec<Entry>, Vec<HashMap<usize, usize>>) {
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
            let candidates = candidates(vision, &alternatives);
            let (crop, refused) = if candidates.len() < 2 {
                (None, Some(NotSent::NoAlternative))
            } else if count
                && !has_count_difference(candidates.iter().flatten().map(String::as_str))
            {
                // The pipeline puts the texts that differ in a count first
                // in each class, so this happens only when they are past
                // the cap.
                (None, Some(NotSent::CountCut))
            } else {
                match position.map_or(Err(Refusal::NoBox), |pos| {
                    if count {
                        geometry.count_crop(pos.line, pos.index)
                    } else {
                        geometry.crop(pos.line, pos.index)
                    }
                }) {
                    Ok(crop) => (Some(crop), None),
                    Err(refusal) => (None, Some(NotSent::from(refusal))),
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
                block: position.map_or(0, |pos| pos.block),
                crop,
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

/// One request that was made.
struct Sent {
    /// Indices into the entries.
    members: Vec<usize>,
    text_bytes: usize,
    image_bytes: usize,
    context: Context,
    requested: Context,
    digit: bool,
    count: bool,
    reply: Reply,
}

/// What one batch did: the disputes it found it could not send, and the
/// requests it made.
#[derive(Default)]
struct BatchOutcome {
    refused: Vec<(usize, NotSent)>,
    sent: Vec<Sent>,
}

/// What a worker needs to process a batch.
struct Shared<'a, B> {
    reader: &'a dyn Reader,
    cutter: &'a dyn Cutter,
    images: &'a [B],
    entries: &'a [Entry],
    gapped: &'a Gapped,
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
    if tier.first {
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
    // Every dispute of the document is a gap, asked or not, settled or not;
    // other words show their current text.
    let gapped = Gapped {
        pages: ground
            .pages
            .iter()
            .zip(ground.gaps)
            .map(|(page, gaps)| {
                page.text
                    .as_ref()
                    .map_or_else(Vec::new, |layer| layer.context_texts(gaps))
            })
            .collect(),
    };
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
            }
        })
        .collect();
    let batches: Vec<Vec<usize>> = plan(&items, options.chunk, MAX_BATCH_PIXELS)
        .into_iter()
        .map(|batch| batch.into_iter().map(|k| open[k]).collect())
        .collect();

    let outcomes = {
        let shared = Shared {
            reader: tier.reader,
            cutter: ground.cutter,
            images: ground.images,
            entries: ground.entries,
            gapped: &gapped,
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
        for request in outcome.sent {
            settle_request(tier, ground, &request, &mut edits, report);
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
            reply: Reply {
                result: Err(ReadError::Spawn("the request was never made".to_owned())),
                wall: Duration::ZERO,
            },
        }],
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

/// Apply one request's reply to its disputes.
fn settle_request<B>(
    tier: &Tier<'_>,
    ground: &mut Ground<'_, B>,
    request: &Sent,
    edits: &mut [Vec<WordEdit>],
    report: &mut Report,
) {
    let verdicts = match &request.reply.result {
        Ok(text) => {
            let asked: Vec<Asked> = request
                .members
                .iter()
                .map(|&i| Asked {
                    number: ground.entries[i].number,
                    candidates: ground.entries[i].candidates.len(),
                })
                .collect();
            let verdicts = if request.count {
                parse_counted(text, &asked)
            } else {
                parse(text, &asked)
            };
            verdicts.into_iter().map(Some).collect()
        }
        Err(_) => vec![None; request.members.len()],
    };
    let mut touched: Vec<usize> = Vec::new();
    for (&i, verdict) in request.members.iter().zip(verdicts) {
        let e = &mut ground.entries[i];
        let s = tier_stats(ground.stats, e.page, tier.label);
        s.sent += 1;
        s.count_sent += usize::from(e.count);
        let fate = settle(e, verdict, s, &mut edits[e.page]);
        e.fates.push((tier.label.to_owned(), fate));
        if !touched.contains(&e.page) {
            touched.push(e.page);
        }
    }
    for page in touched {
        let s = tier_stats(ground.stats, page, tier.label);
        s.requests += 1;
        s.wall += request.reply.wall;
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
        wall: request.reply.wall,
        error: request.reply.result.as_ref().err().map(ToString::to_string),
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
    for group in groups {
        let ids: Vec<usize> = group.iter().map(|&k| members[k]).collect();
        let items: Vec<Item> = group
            .iter()
            .map(|&k| {
                let e = &entries[members[k]];
                Item {
                    number: e.number,
                    page: e.page,
                    block: e.block,
                    candidates: e.candidates.clone(),
                    image_bytes: pictures[k].as_ref().map_or(0, Vec::len),
                    count: e.count,
                }
            })
            .collect();
        let refs: Vec<&Item> = items.iter().collect();
        let Some(rendered) = render(
            &refs,
            shared.gapped,
            requested,
            shared.options.max_text_bytes,
        ) else {
            outcome
                .refused
                .extend(ids.iter().map(|&i| (i, NotSent::TextTooLarge)));
            for &k in &group {
                pictures[k] = None;
            }
            continue;
        };
        let taken: Vec<Vec<u8>> = group.iter().filter_map(|&k| pictures[k].take()).collect();
        let image_bytes = taken.iter().map(Vec::len).sum();
        let parts: Vec<ImagePart<'_>> = taken
            .iter()
            .map(|bytes| ImagePart {
                bytes,
                media_type: media_type(bytes),
            })
            .collect();
        let reply = send(shared.reader, &rendered.system, &parts, &rendered.text);
        outcome.sent.push(Sent {
            members: ids,
            text_bytes: rendered.bytes(),
            image_bytes,
            context: rendered.context,
            requested: rendered.requested,
            digit,
            count,
            reply,
        });
        // `taken` and `parts` go out of scope here: the request's pictures
        // are dropped as soon as its call has returned.
    }
    outcome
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
        let mut cuts = catch_unwind(AssertUnwindSafe(|| {
            shared.cutter.cut_scaled(image.as_ref(), &jobs)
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
