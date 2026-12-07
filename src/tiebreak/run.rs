//! Running the tiers over a document's prepared pages (see the
//! [module docs](super)).

use std::collections::HashMap;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use super::Context;
use super::answer::{Asked, Verdict, parse};
use super::candidates::candidates;
use super::geometry::{LineCrop, line_crop};
use super::request::{Gapped, Item, plan, render};
use crate::imageio::PixelRect;
use crate::pipeline::crop::{Cutter, ScaledRect};
use crate::pipeline::{Alternative, PreparedPage, WordEdit};
use crate::reader::{ImagePart, MultiRequest, ReadError, Reader, media_type};

/// Settings for [`run`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// How much text a request holds. Default [`Context::Document`].
    pub context: Context,
    /// The most disputes in one request. Default
    /// [`MAX_DISPUTES_PER_REQUEST`](super::MAX_DISPUTES_PER_REQUEST).
    pub chunk: usize,
    /// The most picture bytes in one request. Default
    /// [`MAX_IMAGE_BYTES_PER_REQUEST`](super::MAX_IMAGE_BYTES_PER_REQUEST).
    pub image_budget: usize,
    /// The longest document text, in characters, one request holds. Default
    /// [`MAX_DOCUMENT_CHARS`](super::MAX_DOCUMENT_CHARS).
    pub max_document_chars: usize,
    /// Requests of one tier in flight at once (at least 1). Default 4.
    pub workers: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            context: Context::Document,
            chunk: super::MAX_DISPUTES_PER_REQUEST,
            image_budget: super::MAX_IMAGE_BYTES_PER_REQUEST,
            max_document_chars: super::MAX_DOCUMENT_CHARS,
            workers: 4,
        }
    }
}

/// Why a dispute was not asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotSent {
    /// No candidate besides Vision's: there is nothing to choose.
    NoAlternative,
    /// The word's picture could not be made.
    NoCrop,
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
    /// Disputes that were not asked at all (first tier only).
    pub not_sent: usize,
    /// Requests that held at least one of the page's disputes.
    pub requests: usize,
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
    /// The size of the request's text, in bytes.
    pub text_bytes: usize,
    /// The size of its pictures, in bytes.
    pub image_bytes: usize,
    /// Whether it is a request of digit disputes (no document text).
    pub digit: bool,
    /// The context level its text holds.
    pub context: Context,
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
            "{}: {} disputes, {} images ({} bytes), {} bytes of text, context {}{}, {:.2}s",
            self.tier,
            self.disputes,
            self.images,
            self.image_bytes,
            self.text_bytes,
            self.context,
            if self.digit { " (digit rule)" } else { "" },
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
            "tiebreak {}: {} sent, {} to Vision's word, {} to another candidate, {} removed, {} cannot tell, {} invalid, {} failed",
            self.tier,
            self.sent,
            self.to_vision,
            self.to_other,
            self.removed,
            self.cannot_tell,
            self.invalid,
            self.failed
        )?;
        if self.not_sent > 0 {
            write!(f, ", {} not asked", self.not_sent)?;
        }
        write!(
            f,
            "; {} requests, {:.2}s",
            self.requests,
            self.wall.as_secs_f64()
        )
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
        write!(f, "tiebreak word {}: {} ->", self.word, shown.join(" | "))?;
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
                Fate::NotSent(NotSent::NoAlternative) => write!(f, "not asked (no alternative)")?,
                Fate::NotSent(NotSent::NoCrop) => write!(f, "not asked (no picture)")?,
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
    let mut entries = collect(pages);
    if entries.is_empty() {
        return report;
    }
    cut_pictures(&mut entries, pages, images, cutter);
    let mut stats: Vec<Vec<TierStats>> = vec![Vec::new(); pages.len()];
    for (t, tier) in tiers.iter().enumerate() {
        let label = tier_label(tier.as_ref(), t);
        run_tier(
            &Tier {
                reader: tier.as_ref(),
                label: &label,
                first: t == 0,
            },
            pages,
            &mut entries,
            &mut stats,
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
    /// The layout block of the word.
    block: usize,
    /// Where and how to cut the picture, if the word has a usable box.
    crop: Option<LineCrop>,
    /// The picture, once cut.
    picture: Option<Vec<u8>>,
    /// What each tier did, until one resolved the dispute.
    fates: Vec<(String, Fate)>,
    /// A tier chose a candidate (possibly Vision's).
    resolved: bool,
}

impl Entry {
    /// Whether the dispute can be asked: there is something to choose and a
    /// picture to choose by.
    fn sendable(&self) -> bool {
        self.candidates.len() >= 2 && self.picture.is_some()
    }

    fn open(&self) -> bool {
        self.sendable() && !self.resolved
    }
}

/// The tier a request goes to.
struct Tier<'a> {
    reader: &'a dyn Reader,
    label: &'a str,
    /// The first tier counts the disputes that are never asked.
    first: bool,
}

/// The reader's label, with a panic in `name()` taken as a placeholder.
fn tier_label(reader: &dyn Reader, index: usize) -> String {
    catch_unwind(AssertUnwindSafe(|| reader.name().to_owned()))
        .unwrap_or_else(|_| format!("tier {} (name() panicked)", index + 1))
}

/// Every dispute of every page, numbered across the document in reading
/// order: the disputed words (which include the replacements held as
/// dissimilar) and the replacements held back by the digit rule.
fn collect(pages: &[PreparedPage]) -> Vec<Entry> {
    let mut entries = Vec::new();
    for (p, page) in pages.iter().enumerate() {
        let Some(layer) = &page.text else { continue };
        let mut found: Vec<(usize, &str, Vec<Alternative>)> = page
            .summary
            .disputed
            .iter()
            .map(|d| (d.word, d.vision.as_str(), d.alternatives.clone()))
            .collect();
        found.extend(page.summary.held.iter().map(|h| {
            (
                h.word,
                h.vision.as_str(),
                vec![Alternative {
                    text: Some(h.text.clone()),
                    readers: h.readers.clone(),
                }],
            )
        }));
        found.sort_by_key(|(word, _, _)| *word);
        for (word, vision, alternatives) in found {
            let position = layer.locate(word);
            entries.push(Entry {
                page: p,
                word,
                number: entries.len() + 1,
                vision: vision.to_owned(),
                candidates: candidates(vision, &alternatives),
                block: position.map_or(0, |pos| pos.block),
                crop: position.and_then(|pos| line_crop(layer.vision(), pos.line, pos.index)),
                picture: None,
                fates: Vec::new(),
                resolved: false,
            });
        }
    }
    entries
}

/// Cut the pictures of every dispute that can be asked: one cutter call per
/// page, so that the page is decoded once.
fn cut_pictures<B: AsRef<[u8]>>(
    entries: &mut [Entry],
    pages: &[PreparedPage],
    images: &[B],
    cutter: &dyn Cutter,
) {
    for p in 0..pages.len() {
        let wanted: Vec<usize> = (0..entries.len())
            .filter(|&i| entries[i].page == p && entries[i].candidates.len() >= 2)
            .filter(|&i| entries[i].crop.is_some())
            .collect();
        let Some(image) = images.get(p) else { continue };
        if wanted.is_empty() {
            continue;
        }
        let jobs: Vec<ScaledRect> = wanted
            .iter()
            .filter_map(|&i| entries[i].crop)
            .map(|c| ScaledRect {
                rect: c.rect,
                scale: c.scale,
            })
            .collect();
        let mut cuts = catch_unwind(AssertUnwindSafe(|| {
            cutter.cut_scaled(image.as_ref(), &jobs)
        }))
        .unwrap_or_default();
        cuts.resize_with(jobs.len(), || Err("no picture".to_owned()));
        for (&i, cut) in wanted.iter().zip(cuts) {
            entries[i].picture = cut.ok().filter(|bytes| !bytes.is_empty());
        }
    }
}

/// One request to make.
struct Prepared {
    /// Positions in the tier's open disputes.
    members: Vec<usize>,
    text: String,
    context: Context,
    digit: bool,
}

/// What came back from one request.
struct Reply {
    result: Result<String, ReadError>,
    wall: Duration,
}

/// One tier over every dispute that is still open.
fn run_tier(
    tier: &Tier<'_>,
    pages: &mut [PreparedPage],
    entries: &mut [Entry],
    stats: &mut [Vec<TierStats>],
    options: &Options,
    report: &mut Report,
) {
    // Disputes that can never be asked leave the pipeline at the first tier.
    if tier.first {
        for e in entries.iter_mut().filter(|e| !e.sendable()) {
            let why = if e.candidates.len() < 2 {
                NotSent::NoAlternative
            } else {
                NotSent::NoCrop
            };
            e.fates.push((tier.label.to_owned(), Fate::NotSent(why)));
            tier_stats(stats, e.page, tier.label).not_sent += 1;
        }
    }

    let open: Vec<usize> = (0..entries.len()).filter(|&i| entries[i].open()).collect();
    if open.is_empty() {
        return;
    }
    let prepared = build_requests(pages, entries, &open, options);
    let replies = send_all(tier.reader, &prepared, &open, entries, options.workers);

    let mut edits: Vec<Vec<WordEdit>> = vec![Vec::new(); pages.len()];
    for (request, reply) in prepared.iter().zip(replies) {
        let members: Vec<usize> = request.members.iter().map(|&m| open[m]).collect();
        let verdicts = match &reply.result {
            Ok(text) => {
                let asked: Vec<Asked> = members
                    .iter()
                    .map(|&i| Asked {
                        number: entries[i].number,
                        candidates: entries[i].candidates.len(),
                    })
                    .collect();
                parse(text, &asked).into_iter().map(Some).collect()
            }
            Err(_) => vec![None; members.len()],
        };
        let mut touched: Vec<usize> = Vec::new();
        for (&i, verdict) in members.iter().zip(verdicts) {
            let e = &mut entries[i];
            let s = tier_stats(stats, e.page, tier.label);
            s.sent += 1;
            let fate = settle(e, verdict, s, &mut edits[e.page]);
            e.fates.push((tier.label.to_owned(), fate));
            if !touched.contains(&e.page) {
                touched.push(e.page);
            }
        }
        for page in touched {
            let s = tier_stats(stats, page, tier.label);
            s.requests += 1;
            s.wall += reply.wall;
        }
        report.requests.push(RequestReport {
            tier: tier.label.to_owned(),
            disputes: members.len(),
            images: members.len(),
            text_bytes: request.text.len(),
            image_bytes: members
                .iter()
                .map(|&i| entries[i].picture.as_ref().map_or(0, Vec::len))
                .sum(),
            digit: request.digit,
            context: request.context,
            wall: reply.wall,
            error: reply.result.as_ref().err().map(ToString::to_string),
        });
    }
    for (page, edits) in pages.iter_mut().zip(&edits) {
        page.retext(edits);
    }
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

/// The requests of one tier: the open disputes planned into groups (digit
/// disputes apart) and each group's text written.
fn build_requests(
    pages: &[PreparedPage],
    entries: &[Entry],
    open: &[usize],
    options: &Options,
) -> Vec<Prepared> {
    // Every dispute that is not settled is a gap in the context text, asked
    // or not; settled words show their text.
    let gapped = Gapped {
        pages: pages
            .iter()
            .enumerate()
            .map(|(p, page)| {
                let gaps: HashMap<usize, usize> = entries
                    .iter()
                    .filter(|e| e.page == p && !e.resolved)
                    .map(|e| (e.word, e.number))
                    .collect();
                page.text
                    .as_ref()
                    .map_or_else(Vec::new, |layer| layer.block_texts(&gaps))
            })
            .collect(),
    };
    let items: Vec<Item> = open
        .iter()
        .map(|&i| {
            let e = &entries[i];
            let crop = e.crop.unwrap_or(LineCrop {
                rect: PixelRect {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 1,
                },
                scale: 1,
                position: 1,
                count: 1,
            });
            Item {
                number: e.number,
                page: e.page,
                block: e.block,
                candidates: e.candidates.clone(),
                position: crop.position,
                count: crop.count,
                image_bytes: e.picture.as_ref().map_or(0, Vec::len),
            }
        })
        .collect();
    plan(&items, options.chunk, options.image_budget)
        .into_iter()
        .map(|members| {
            let refs: Vec<&Item> = members.iter().map(|&m| &items[m]).collect();
            let digit = refs.first().is_some_and(|i| i.digit());
            let level = if digit {
                Context::None
            } else {
                options.context
            };
            let rendered = render(&refs, &gapped, level, options.max_document_chars);
            Prepared {
                members,
                text: rendered.text,
                context: rendered.context,
                digit,
            }
        })
        .collect()
}

/// Make every request of a tier, at most `workers` at a time. The replies are
/// in the order of `requests`. A request that cannot be started at all is a
/// failed one.
fn send_all(
    reader: &dyn Reader,
    requests: &[Prepared],
    open: &[usize],
    entries: &[Entry],
    workers: usize,
) -> Vec<Reply> {
    let slots: Mutex<Vec<Option<Reply>>> = Mutex::new((0..requests.len()).map(|_| None).collect());
    let next = AtomicUsize::new(0);
    let work = || {
        loop {
            let at = next.fetch_add(1, Ordering::SeqCst);
            let Some(request) = requests.get(at) else {
                break;
            };
            let reply = send(reader, request, open, entries);
            slots.lock().unwrap_or_else(PoisonError::into_inner)[at] = Some(reply);
        }
    };
    thread::scope(|scope| {
        for _ in 1..workers.max(1).min(requests.len()) {
            // A thread that cannot start leaves its share to the others.
            let _ = thread::Builder::new().spawn_scoped(scope, work);
        }
        work();
    });
    slots
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
        .into_iter()
        .map(|slot| {
            slot.unwrap_or(Reply {
                result: Err(ReadError::Spawn("the request was never made".to_owned())),
                wall: Duration::ZERO,
            })
        })
        .collect()
}

/// One timed request; a panic in the reader is a failed call.
fn send(reader: &dyn Reader, request: &Prepared, open: &[usize], entries: &[Entry]) -> Reply {
    let pictures: Vec<&[u8]> = request
        .members
        .iter()
        .map(|&m| entries[open[m]].picture.as_deref().unwrap_or_default())
        .collect();
    let parts: Vec<ImagePart<'_>> = pictures
        .iter()
        .map(|bytes| ImagePart {
            bytes,
            media_type: media_type(bytes),
        })
        .collect();
    let started = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(|| {
        reader.ask(&MultiRequest {
            images: &parts,
            text: &request.text,
        })
    }))
    .unwrap_or(Err(ReadError::Panicked));
    Reply {
        result,
        wall: started.elapsed(),
    }
}
