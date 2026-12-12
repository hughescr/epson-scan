//! `panel review`: one self-contained local HTML page listing the tokens
//! that need a human and a seeded audit of the tokens the reference already
//! calls true; `panel apply-rulings`, which merges the exported
//! `rulings.json` into the reference; `panel estimate`, which reads the
//! rulings back against the sample frame; and `panel accept`, which accepts a
//! whole bucket on a sample that proves it.
//!
//! # Buckets
//!
//! Every token falls in at most one bucket, fixed when `panel consensus`
//! builds the reference and stored in its token line (`bucket`; `null` when
//! it is in none), so rulings never move a token between buckets.
//!
//! *Dispute buckets* hold the tokens that need a ruling (count, disputed,
//! boundary) and single readers' words ([`bucket`]), by the kind of the
//! token's winner (for a "nothing" winner, of its best text): count
//! differences (only where every run the candidates differ in is of digits,
//! letters or mask characters, [`is_countable`]; a count of other
//! characters, full stops or hyphens, goes where its kind puts a disputed
//! token, and a fill run is never a count at all); amounts whose candidates differ in their digits; other
//! amounts; dates; identifiers (four or more digits); other numbers; words;
//! presence (one text against "nothing" or `[?]`, or a presence conflict);
//! boundary (the readers agree on the characters and differ in token
//! boundaries); punctuation; single reader. Digits are Unicode decimal digits
//! and full-width forms read as ASCII ([`crate::digits`]).
//!
//! *Audit strata* hold the truth tokens in the reference text (settled or
//! probable, winner a text): the audit measures how often the reference's
//! truth is wrong, which nothing else checks. They are disjoint, taken in
//! this order: winning support includes a vote from a line paired by its
//! exact content ([`crate::consensus`]); else includes a vote from a line
//! rebuilt from geometric rows ([`crate::rows`]); else `order_uncertain`;
//! else by class (settled, probable) and the winner's kind (digits; words,
//! which here includes punctuation).
//!
//! # The sample frame
//!
//! The page shows a seeded random sample of each bucket (a partial
//! Fisher–Yates shuffle of the bucket's tokens in page and column order,
//! seeded by `--seed` and the bucket). By default: count differences up to
//! `--counts` (150), amounts whose digits differ up to `--amounts` (200),
//! every other dispute bucket up to `--sample` (50), the settled audit strata
//! up to `--audit` (150) and the other audit strata up to `--audit-other`
//! (100): at most 1,600 items. `--full` shows every item of the dispute
//! buckets (the audit stays a sample). The *frame* (the reference's
//! generation, the seed, and per bucket its population and the exact list of
//! drawn items) is embedded in the page, exported with the rulings, and
//! written next to the page (`frame.json`); the review id is a hash of it.
//!
//! # Estimates
//!
//! `panel estimate` refuses a rulings file whose generation is not the
//! reference's, whose frame does not hash to its review id, or whose
//! populations differ from the reference's. Per bucket it reports the
//! population, the items drawn, answered, right (the ruling is the
//! consensus's winner at build time), wrong, unreadable, skipped, wrong place
//! shown, untouched (no ruling) and stale (the token or its candidates
//! changed). An unreadable ruling is an answer that does not confirm the
//! winner: it counts against it. "Wrong place shown" (the crop shows another
//! place than the token) is a location fault: neither right nor wrong nor
//! answered, counted apart. A bucket is *eligible* when every drawn item is answered;
//! otherwise its bound treats every unanswered item as wrong. The bound is
//! the exact one-sided 95 % lower confidence bound on the number of right
//! tokens in the bucket, from the hypergeometric distribution of a sample
//! drawn without replacement from a finite population (the finite-population
//! form of the Clopper–Pearson bound, [`lower_bound`]); a bucket reviewed in
//! full has its exact rate instead. For the audit strata the report gives the
//! one-sided 95 % upper bound on the error rate and the wrong truth tokens it
//! implies in the whole stratum (point estimate and bound), and their sums
//! over the strata (a sum of separate 95 % bounds, not a joint one).
//!
//! `panel accept --bucket KEY` changes the reference only for a dispute
//! bucket that is eligible and whose lower bound reaches [`ACCEPT_LOWER`]:
//! every token of the bucket not ruled gets class `accepted_by_sample` (the
//! winner kept, a class of its own, never `ruled`), with the review id
//! recorded. `panel estimate` itself writes nothing.
//!
//! # A crop per item
//!
//! The token is located by Apple Vision's word boxes placed on the reference
//! and confirmed by its neighbours ([`crate::reference::locate`]): precise
//! (its own word box), approximate (a region its precise neighbours put it
//! in) or unknown. The crop is the one stored with the token: the full width
//! of its row and two text lines above and below
//! ([`crate::reference::context_crop`]), the word outlined when precise, the
//! region shaded when approximate; unknown shows the whole page. Every item
//! says which. Crops are greyscale JPEGs inside the page, identical crops
//! stored once, drawn at the page's resolution scaled to a [`Scaling`]: line
//! crops fitted to [`CROP_MAX_PX`] but never below [`MIN_DPI`]. The first of
//! [`SCALINGS`] that keeps the page under [`PAGE_BUDGET`] is used.
//!
//! # The page
//!
//! No network and no external resource: a Content-Security-Policy allows
//! only the page's own script and style (by their SHA-256), `data:` images,
//! no `<base>` and no form submission. The items are embedded as JSON with
//! every `<`, `>`, `&`, U+2028 and U+2029 escaped, so no page text can end
//! the data block. Owner-only file in an owner-only folder. Dispute items:
//! keys 1–9 choose a reading, 0 "none of these" (type the text), x not
//! there, u unreadable, s skip. A count item states in one line what its
//! candidates differ in, run by run (`3 vs 4 × `*``, [`count_note`]). Audit items show the reference token with its
//! line and one line either side: c correct, w wrong (type the right text),
//! x not there, u unreadable, s skip. On every item, l: wrong place shown.
//! Arrows or j/k move, n jumps to the next item without a ruling.
//!
//! Progress is kept in the browser's `localStorage` under a key bound to the
//! reference's generation and the review id. Export offers `rulings.json` as
//! a download and shows it in a text box; import reads one back.
//!
//! # Rulings
//!
//! A ruling names the page, the token's signature and occurrence count
//! (`sig`, `sig_n`, see [`crate::reference`]), its candidates, and the action.
//! It applies to the token with that signature and the same candidates. If
//! the reference was rebuilt since (another generation id), it applies only
//! when the signature was unique on its page both then and now (`sig_n` 1);
//! otherwise it is stale. `panel apply-rulings` checks the whole file first
//! (types, sizes, known keys, a choice among the candidates, no conflicting
//! duplicates) and writes nothing if anything is wrong; it then writes every
//! changed page file and the summary together (staged, then renamed into
//! place). A ruling that names another text than the winner (wrong, not
//! there, unreadable), audit items included, is a correction. Applying the
//! same file again changes nothing.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use scand::imageio::{DecodedImage, PixelRect};
use scand::vision::Rect;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use self::locate::{Class as LocClass, Doubt, PageMap, Placed};
use crate::consensus::{Class, Kind, Token, text_of};
use crate::digits;
use crate::manifest::Page;
use crate::reference::{is_presence, load_generation, load_summary, load_tokens, par_map, token_text, val_key};
use crate::store::{stage_private, write_private};
use crate::upright;

const TEMPLATE: &str = include_str!("review.html");

/// The rulings file format.
pub const FORMAT: &str = "panel-rulings/3";

/// The page scheme of this page build: the questions it asks and the rules
/// that locate its items. A ruling records the scheme it was made on
/// (`scheme`; absent: 1, the pages before scheme 2). Scheme 2 asked its own
/// questions of presence, fragment and table items ([`REASK_SCHEME`]);
/// scheme 3 locates items by the rules of [`locate`] ([`LOCATE_SCHEME`]).
pub const SCHEME: u32 = 3;

/// Rulings made before this scheme on an item [`reopens`] names are asked
/// again: presence items ask whether the text is on the page at about this
/// place, fragment items ask about the whole value, table items ask only for
/// the value at its place.
pub const REASK_SCHEME: u32 = 2;

/// The first scheme whose pages located items by the rules of [`locate`]: a
/// "wrong place shown" ruling of this scheme or later saw the place the page
/// shows now ([`place_changed`]).
pub const LOCATE_SCHEME: u32 = 3;

/// The dispute buckets whose fragment items ruled before [`REASK_SCHEME`]
/// are asked again on the whole value.
pub const REOPEN_FRAGMENTS: [Bucket; 5] =
    [Bucket::AmountDigits, Bucket::Amounts, Bucket::Dates, Bucket::Identifiers, Bucket::Numbers];

/// Whether a ruling made before [`REASK_SCHEME`] on an item of bucket `b`
/// must be answered again: every presence item, and fragment items
/// (`fragment`) of [`REOPEN_FRAGMENTS`].
pub fn reopens(b: Bucket, fragment: bool) -> bool {
    b == Bucket::Presence || (fragment && REOPEN_FRAGMENTS.contains(&b))
}

/// The size the default page aims to stay under, in bytes.
pub const PAGE_BUDGET: usize = 150_000_000;
/// Seconds an item is assumed to take, for the workload estimate.
pub const SECONDS_PER_ITEM: u32 = 6;

/// Settings of `panel review`.
#[derive(Debug, Clone)]
pub struct ReviewOptions {
    /// Items shown per other dispute bucket.
    pub sample: usize,
    /// The most amounts whose candidates differ in digits shown.
    pub amounts: usize,
    /// The most count differences shown.
    pub counts: usize,
    /// Items per settled audit stratum.
    pub audit: usize,
    /// Items per other audit stratum.
    pub audit_other: usize,
    /// The seed of the samples.
    pub seed: u64,
    /// Show every item of the dispute buckets.
    pub full: bool,
    /// Rulings already made on this review (`--rulings`), embedded so their
    /// items open as done; they do not change the draw.
    pub prior: Option<Rulings>,
}

impl Default for ReviewOptions {
    fn default() -> Self {
        Self { sample: 50, amounts: 200, counts: 150, audit: 150, audit_other: 100, seed: 1, full: false, prior: None }
    }
}

/// The lower bound on a bucket's winner-was-right rate it needs to be
/// accepted without review.
pub const ACCEPT_LOWER: f64 = 0.98;
/// The one-sided error of the bounds.
pub const ALPHA: f64 = 0.05;

/// A bucket, in review order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Bucket {
    Counts,
    AmountDigits,
    Amounts,
    Dates,
    Identifiers,
    Numbers,
    Words,
    Presence,
    Boundary,
    Punctuation,
    AuditExact,
    AuditRebuilt,
    AuditOrder,
    AuditSettledDigits,
    AuditSettledWords,
    AuditProbableDigits,
    AuditProbableWords,
    Single,
}

impl Bucket {
    pub const ALL: [Self; 18] = [
        Self::Counts,
        Self::AmountDigits,
        Self::Amounts,
        Self::Dates,
        Self::Identifiers,
        Self::Numbers,
        Self::Words,
        Self::Presence,
        Self::Boundary,
        Self::Punctuation,
        Self::AuditExact,
        Self::AuditRebuilt,
        Self::AuditOrder,
        Self::AuditSettledDigits,
        Self::AuditSettledWords,
        Self::AuditProbableDigits,
        Self::AuditProbableWords,
        Self::Single,
    ];

    /// The stable key stored in token lines, frames and rulings.
    pub fn key(self) -> &'static str {
        match self {
            Self::Counts => "counts",
            Self::AmountDigits => "amount_digits",
            Self::Amounts => "amounts",
            Self::Dates => "dates",
            Self::Identifiers => "identifiers",
            Self::Numbers => "numbers",
            Self::Words => "words",
            Self::Presence => "presence",
            Self::Boundary => "boundary",
            Self::Punctuation => "punctuation",
            Self::AuditExact => "audit_exact_line",
            Self::AuditRebuilt => "audit_rebuilt_row",
            Self::AuditOrder => "audit_order_uncertain",
            Self::AuditSettledDigits => "audit_settled_digits",
            Self::AuditSettledWords => "audit_settled_words",
            Self::AuditProbableDigits => "audit_probable_digits",
            Self::AuditProbableWords => "audit_probable_words",
            Self::Single => "single",
        }
    }

    pub fn from_key(k: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|b| b.key() == k)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Counts => "count differences",
            Self::AmountDigits => "amounts: digits differ",
            Self::Amounts => "amounts: other",
            Self::Dates => "dates",
            Self::Identifiers => "identifiers",
            Self::Numbers => "other numbers",
            Self::Words => "words",
            Self::Presence => "presence",
            Self::Boundary => "word boundaries",
            Self::Punctuation => "punctuation",
            Self::AuditExact => "audit: exact-line support",
            Self::AuditRebuilt => "audit: rebuilt-row support",
            Self::AuditOrder => "audit: order uncertain",
            Self::AuditSettledDigits => "audit: settled digits",
            Self::AuditSettledWords => "audit: settled words",
            Self::AuditProbableDigits => "audit: probable digits",
            Self::AuditProbableWords => "audit: probable words",
            Self::Single => "single reader",
        }
    }

    /// An audit stratum (truth tokens), not a dispute bucket.
    pub fn is_audit(self) -> bool {
        matches!(
            self,
            Self::AuditExact
                | Self::AuditRebuilt
                | Self::AuditOrder
                | Self::AuditSettledDigits
                | Self::AuditSettledWords
                | Self::AuditProbableDigits
                | Self::AuditProbableWords
        )
    }

    /// How many of `exist` items are drawn.
    pub fn shown(self, exist: usize, opts: &ReviewOptions) -> usize {
        if opts.full && !self.is_audit() {
            return exist;
        }
        exist.min(match self {
            Self::Counts => opts.counts,
            Self::AmountDigits => opts.amounts,
            Self::AuditSettledDigits | Self::AuditSettledWords => opts.audit,
            b if b.is_audit() => opts.audit_other,
            _ => opts.sample,
        })
    }
}

/// `ln k!` for `k` in `0..=n`.
fn ln_fact(n: usize) -> Vec<f64> {
    let mut v = vec![0.0; n + 1];
    for k in 1..=n {
        v[k] = v[k - 1] + (k as f64).ln();
    }
    v
}

fn ln_choose(lf: &[f64], n: usize, k: usize) -> f64 {
    lf[n] - lf[k] - lf[n - k]
}

/// `P(X >= k)` for `X` the successes in `n` draws without replacement from
/// `pop` items of which `good` are successes.
fn upper_tail(lf: &[f64], pop: usize, good: usize, n: usize, k: usize) -> f64 {
    let lo = k.max(n.saturating_sub(pop - good));
    let hi = n.min(good);
    if lo > hi {
        return 0.0;
    }
    let all = ln_choose(lf, pop, n);
    (lo..=hi).map(|x| (ln_choose(lf, good, x) + ln_choose(lf, pop - good, n - x) - all).exp()).sum::<f64>().min(1.0)
}

/// The exact one-sided `1 - ALPHA` lower confidence bound on the successes
/// in a population of `pop` from `k` successes in a sample of `n` drawn
/// without replacement: the fewest successes `K` for which seeing `k` or
/// more has a probability above [`ALPHA`]. A sample of the whole population
/// gives `k` itself.
pub fn lower_bound(pop: usize, n: usize, k: usize) -> usize {
    if n == 0 || k == 0 || n > pop || k > n {
        return 0;
    }
    let lf = ln_fact(pop);
    let (mut lo, mut hi) = (k, pop - (n - k));
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        if upper_tail(&lf, pop, mid, n, k) > ALPHA {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// What a sample of `shown` of `exist` items can tell: the lower bound on the
/// winner-was-right rate if every shown winner is right, and with one wrong.
pub fn sample_power(shown: usize, exist: usize) -> String {
    if shown == 0 {
        return "-".into();
    }
    let rate = |k: usize| lower_bound(exist, shown, k) as f64 * 100.0 / exist as f64;
    if shown == exist {
        return "all shown: the exact rate".into();
    }
    format!("all right: >= {:.1} %; one wrong: >= {:.1} %", rate(shown), rate(shown - 1))
}

/// The dispute bucket of a token (`None`: it needs no review): `kind` is the
/// kind of its winner, `presence` its presence flag
/// ([`crate::reference::is_presence`]), `digits_differ` whether two of its
/// text candidates have other digits.
pub fn bucket(class: &str, kind: &str, text: &str, presence: bool, digits_differ: bool) -> Option<Bucket> {
    match class {
        "single" => return Some(Bucket::Single),
        "count" => return Some(Bucket::Counts),
        "disputed" | "boundary" => {}
        _ => return None,
    }
    if kind == "digits" {
        let folded = digits::fold(text);
        let n = digits::of(text).chars().count();
        return Some(if is_amount(&folded) {
            if digits_differ { Bucket::AmountDigits } else { Bucket::Amounts }
        } else if is_date(&folded) {
            Bucket::Dates
        } else if n >= 4 {
            Bucket::Identifiers
        } else {
            Bucket::Numbers
        });
    }
    Some(match class {
        "boundary" => Bucket::Boundary,
        _ if presence => Bucket::Presence,
        _ if kind == "punct" => Bucket::Punctuation,
        _ => Bucket::Words,
    })
}

/// The audit stratum of a token (`None`: not a truth token in the text).
pub fn stratum(t: &Token) -> Option<Bucket> {
    if !t.class.is_truth() || !t.in_text() || t.winner.text().is_none() {
        return None;
    }
    let digits = t.win_kind == Kind::Digits;
    Some(if t.exact_support {
        Bucket::AuditExact
    } else if t.rebuilt_support {
        Bucket::AuditRebuilt
    } else if t.order_uncertain {
        Bucket::AuditOrder
    } else {
        match (t.class == Class::Settled, digits) {
            (true, true) => Bucket::AuditSettledDigits,
            (true, false) => Bucket::AuditSettledWords,
            (false, true) => Bucket::AuditProbableDigits,
            (false, false) => Bucket::AuditProbableWords,
        }
    })
}

/// Whether two of a token's text candidates have other digits.
pub fn digits_differ<'a>(texts: impl Iterator<Item = &'a str>) -> bool {
    let seen: HashSet<String> = texts.map(digits::of).filter(|d| !d.is_empty()).collect();
    seen.len() >= 2
}

/// The bucket of a consensus token, dispute or audit (stored in its token
/// line at build time). A count token goes to the count differences only
/// when every run its candidates differ in is of digits, letters or mask
/// characters ([`count_runs`], [`is_countable`]); any other (a run of full
/// stops or hyphens, say) goes to the bucket its kind gives a disputed
/// token, so nobody is asked to count punctuation.
pub fn bucket_of(t: &Token) -> Option<Bucket> {
    let text = token_text(t).unwrap_or("");
    let cands = t.candidates();
    let differ = digits_differ(cands.iter().filter_map(|(v, _)| v.text()));
    let mut class = t.class.as_str();
    if t.class == Class::Count {
        let texts: Vec<&str> = t.winner.text().into_iter().chain(cands.iter().filter_map(|(v, _)| v.text())).collect();
        if !is_countable(&count_runs(&texts)) {
            class = "disputed";
        }
    }
    bucket(class, t.win_kind.as_str(), text, is_presence(t), differ).or_else(|| stratum(t))
}

/// Whether the human can be asked to count character `c`: a digit, a
/// letter, or a mask character (`*`, `#`, `∗`, `•`, `●`).
pub fn countable_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '*' | '#' | '\u{2217}' | '\u{2022}' | '\u{25cf}')
}

/// Whether the runs a count token differs in ([`count_runs`]) are all of
/// characters a human can be asked to count ([`countable_char`]), and there
/// is one.
pub fn is_countable(runs: &[(char, Vec<usize>)]) -> bool {
    !runs.is_empty() && runs.iter().all(|(c, _)| countable_char(*c))
}

/// The runs of one character in which `texts` (the winner first, then the
/// other candidates) differ in count: among the texts with the winner's
/// characters run for run ([`scand::correct::count::runs`]), each run whose
/// length differs, with its character and the lengths given, distinct, in
/// the texts' order. Empty when no text differs from the winner in a count.
pub fn count_runs(texts: &[&str]) -> Vec<(char, Vec<usize>)> {
    use scand::correct::count::runs;
    let Some(first) = texts.first() else { return Vec::new() };
    let chars = |t: &str| runs(t.trim()).map(|(c, _)| c).collect::<Vec<char>>();
    let base = chars(first);
    let group: Vec<Vec<(char, usize)>> = texts.iter().filter(|t| chars(t) == base).map(|t| runs(t.trim()).collect()).collect();
    let mut out = Vec::new();
    for (k, &c) in base.iter().enumerate() {
        let mut lengths: Vec<usize> = Vec::new();
        for g in &group {
            if !lengths.contains(&g[k].1) {
                lengths.push(g[k].1);
            }
        }
        if lengths.len() > 1 {
            out.push((c, lengths));
        }
    }
    out
}

/// One line saying what a count item's candidates differ in, run by run:
/// `3 vs 4 × `*``; several runs joined by `; `.
pub fn count_note(runs: &[(char, Vec<usize>)]) -> String {
    runs.iter()
        .map(|(c, lengths)| {
            let lengths: Vec<String> = lengths.iter().map(ToString::to_string).collect();
            format!("{} × `{c}`", lengths.join(" vs "))
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// The key of a token's winner at build time.
pub fn win_key(t: &Token) -> String {
    val_key(&t.winner)
}

/// A candidate's stable key in a rulings file.
fn cand_key(c: &Value) -> String {
    match c.get("val").and_then(Value::as_str) {
        Some("nothing") => "nothing".into(),
        Some("unreadable") => "unreadable".into(),
        _ => format!("t:{}", c.get("text").and_then(Value::as_str).unwrap_or("")),
    }
}

fn cand_keys(t: &Value) -> Vec<String> {
    t.get("cands").and_then(Value::as_array).map(|a| a.iter().map(cand_key).collect()).unwrap_or_default()
}

fn token_display(v: &Value) -> Option<String> {
    v.get("text")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| v.get("cands")?.as_array()?.iter().find_map(|c| c.get("text").and_then(Value::as_str)).map(str::to_owned))
}

/// Whether `t` (folded, [`digits::fold`]) is an amount.
fn is_amount(t: &str) -> bool {
    let b = t.trim_end_matches(['.', ',', ')', ';', ':']).as_bytes();
    t.contains('$') || (b.len() >= 3 && b[b.len() - 3] == b'.' && b[b.len() - 2..].iter().all(u8::is_ascii_digit))
}

/// Whether `t` (folded) is a date.
fn is_date(t: &str) -> bool {
    let parts: Vec<&str> = t.trim_matches(|c: char| !c.is_ascii_digit()).split(['/', '-', '.']).collect();
    parts.len() >= 2
        && parts.len() <= 3
        && parts.iter().all(|p| !p.is_empty() && p.len() <= 4 && p.bytes().all(|b| b.is_ascii_digit()))
        && (t.contains('/') || t.contains('-'))
}

/// A token line's stored bucket: `Ok(None)` for a stored `null`, an error
/// when the line has none (a reference built before buckets were stored).
fn stored_bucket(t: &Value) -> Result<Option<Bucket>, String> {
    match t.get("bucket") {
        None => Err("the reference has no stored buckets: run `panel consensus` again".into()),
        Some(Value::Null) => Ok(None),
        Some(Value::String(k)) => Bucket::from_key(k).map(Some).ok_or_else(|| format!("unknown bucket {k:?} in the reference")),
        Some(_) => Err("a token's bucket is not a string".into()),
    }
}

/// The next number of a splitmix64 sequence.
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// `n` of `items` drawn at random (a partial Fisher–Yates shuffle seeded by
/// `seed`), all of them if there are no more than `n`.
pub fn sample<T>(mut items: Vec<T>, n: usize, seed: u64) -> Vec<T> {
    let mut state = seed;
    let len = items.len();
    for i in 0..n.min(len) {
        let j = i + (splitmix(&mut state) % (len - i) as u64) as usize;
        items.swap(i, j);
    }
    items.truncate(n);
    items
}

#[derive(Debug, Clone)]
struct Pick {
    page: String,
    col: usize,
    bucket: Bucket,
}

/// A crop in whole page pixels: `r` clipped to a page of `w` x `h`, at least
/// one pixel each way.
pub fn pixel_rect(r: &scand::vision::Rect, w: u32, h: u32) -> PixelRect {
    let (wf, hf) = (f64::from(w), f64::from(h));
    let x0 = r.x.clamp(0.0, wf - 1.0).floor();
    let y0 = r.y.clamp(0.0, hf - 1.0).floor();
    let x1 = r.right().clamp(x0 + 1.0, wf).ceil();
    let y1 = r.bottom().clamp(y0 + 1.0, hf).ceil();
    PixelRect { x: x0 as u32, y: y0 as u32, width: (x1 - x0) as u32, height: (y1 - y0) as u32 }
}

/// The longest anchor name a caption quotes, in characters.
const NAME_CHARS: usize = 32;

/// What the page says under an item's crop: how it was located and how far
/// to trust it; `name` gives an anchor's text.
pub fn caption(p: &Placed, name: impl Fn(usize) -> String) -> String {
    let q = |i: usize| {
        let n = name(i);
        let short: String = n.chars().take(NAME_CHARS).collect();
        format!("‹{short}{}›", if n.chars().count() > NAME_CHARS { "…" } else { "" })
    };
    let blue = |i: usize| p.anchors.iter().any(|(a, _)| *a == i);
    let named = |i: Option<usize>, edge: &str| i.map_or_else(|| edge.to_owned(), q);
    match p.class {
        LocClass::Exact => {
            "1 · exact: the outlined word is this token (its own word on the page, confirmed by the words next to it).".into()
        }
        LocClass::Found => format!(
            "1 · word found: the outlined word is Apple Vision's reading of this token, the only word with that text between {} \
             and {} in the reading order{}; not confirmed by its neighbours.",
            named(p.around[0], "the page's start"),
            named(p.around[1], "the page's end"),
            if p.anchors.is_empty() { "" } else { " (those on its row outlined in blue)" }
        ),
        LocClass::Line => {
            let from: Vec<String> = p.around.iter().flatten().filter(|&&a| blue(a)).map(|&a| q(a)).collect();
            let from = if from.is_empty() {
                "the located words of its line".to_owned()
            } else {
                from.join(" and ") + " (outlined in blue)"
            };
            if p.word.is_some() {
                format!(
                    "2 · on a located line: the dashed outline is the word at this token's place among Apple Vision's words on \
                     the row of {from} (as many words there as the text has tokens); it can be off when Apple Vision \
                     joins or splits words there."
                )
            } else {
                format!(
                    "2 · on a located line: the dashed outline is where this token should be, estimated from its place in the \
                     line relative to {from}; it can be off by a word or so."
                )
            }
        }
        LocClass::Region => format!(
            "3 · between located words: nothing on this token's line is located; it comes after {} and before {} (both outlined \
             in blue, next to each other on the page), so it should be in the dashed area between them. If it is not, press l.",
            named(p.around[0], "the page's start"),
            named(p.around[1], "the page's end")
        ),
        LocClass::Unplaced => {
            let pair = match p.around {
                [Some(a), Some(b)] => {
                    format!("the located words just before and after it in the reading order, {} and {},", q(a), q(b))
                }
                [Some(x), None] | [None, Some(x)] => {
                    format!("the only located word on one side of it in the reading order, {},", q(x))
                }
                [None, None] => "the located words around it".to_owned(),
            };
            let why = match p.doubt {
                Some(Doubt::Order) => format!(
                    "{pair} are not in that order on the page (another column, or a table read in another order), so they \
                     mark no place."
                ),
                Some(Doubt::Row) => format!("{pair} are on one row of the page, although the text puts a line between them."),
                Some(Doubt::Column) => format!("{pair} are in different columns, so they mark no place."),
                Some(Doubt::Far) => format!("{pair} are too far apart on the page to mark a place."),
                Some(Doubt::OneSide) => format!("{pair} marks no place on its own."),
                Some(Doubt::NoLines) => format!("{pair} cannot be checked against Apple Vision's lines (none for this page)."),
                Some(Doubt::Outside) | None => "the place found lies outside the page's image.".to_owned(),
            };
            format!(
                "4 · no reliable location: {why} The whole page is shown with nothing outlined: search it for the token. If \
                 you cannot find it, press d (dismissed as cannot be located: a location fault, like l)."
            )
        }
        LocClass::Whole => {
            "4 · cannot be located: nothing on this page is located, so the whole page is shown. If you cannot find \
                         the token, press d (dismissed as cannot be located: a location fault, like l)."
                .into()
        }
    }
}

/// Whether a "wrong place shown" ruling made on page scheme `scheme` surely
/// saw another place than the page shows now. `moved_first`: the place
/// differs from the reference's own location, which the first page showed;
/// `moved_earlier`: it differs from the place the earlier location rules
/// gave, which the pages after the first and before [`LOCATE_SCHEME`]
/// showed. A ruling of scheme 1 from a file was made on the first page (the
/// later pages write scheme 2 or 3), so the place must differ from the
/// first page's; one made in this browser (`in_browser`) on a page of scheme
/// 1 after the first, and one of scheme 2, saw the earlier rules. A ruling
/// of [`LOCATE_SCHEME`] or later saw the location rules of this page.
pub fn place_changed(scheme: u32, in_browser: bool, moved_first: bool, moved_earlier: bool) -> bool {
    if scheme >= LOCATE_SCHEME {
        false
    } else if scheme <= 1 && !in_browser {
        moved_first
    } else {
        moved_earlier
    }
}

/// The place of an item in the review queue: items marked "wrong place
/// shown" before and shown at another place now (class 1 to 3) first, then
/// the items to answer again ([`reopens`]), then the audit strata, then the
/// dispute buckets, and the items with no location (class 4) last.
pub fn queue_group(class: LocClass, audit: bool, requeued: bool, reopened: bool) -> u8 {
    if !class.located() {
        4
    } else if requeued {
        0
    } else if reopened {
        1
    } else if audit {
        2
    } else {
        3
    }
}

/// A ruling as the page keeps it (`{"action", "choice"?, "text"?}`).
fn state_of(a: &Action) -> Value {
    match a {
        Action::Choose(k) => json!({"action": "choose", "choice": k}),
        Action::Other(t) => json!({"action": "other", "text": t}),
        Action::Absent => json!({"action": "absent"}),
        Action::Unreadable => json!({"action": "unreadable"}),
        Action::Skip => json!({"action": "skip"}),
        Action::WrongPlace => json!({"action": "wrong_place"}),
    }
}

/// A ruling as the page keeps it, with its scheme (when not 1) and whole
/// value.
fn prior_state(r: &Ruling) -> Value {
    let mut v = state_of(&r.action);
    if r.scheme > 1 {
        v["scheme"] = json!(r.scheme);
    }
    if let Some(w) = &r.whole {
        v["whole"] = json!(w);
    }
    v
}

/// How crops are drawn: the resolution aimed at, never below the floor, and
/// the JPEG quality.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scaling {
    /// Crops of lines, in dots per inch of the page.
    pub crop_dpi: f64,
    /// Whole pages.
    pub whole_dpi: f64,
    pub quality: f64,
}

/// The resolution no crop goes below, in dots per inch of the page.
pub const MIN_DPI: f64 = 100.0;
/// The widest and tallest crop drawn above [`MIN_DPI`], in pixels.
pub const CROP_MAX_PX: (f64, f64) = (1500.0, 900.0);
/// The scalings tried in turn until the page fits [`PAGE_BUDGET`].
pub const SCALINGS: [Scaling; 3] = [
    Scaling { crop_dpi: 150.0, whole_dpi: 110.0, quality: 0.6 },
    Scaling { crop_dpi: 125.0, whole_dpi: 100.0, quality: 0.5 },
    Scaling { crop_dpi: MIN_DPI, whole_dpi: MIN_DPI, quality: 0.45 },
];

/// The factor a crop of `w` x `h` page pixels of a page at `dpi` is drawn
/// at: the scaling's resolution, smaller to fit [`CROP_MAX_PX`] but never
/// below [`MIN_DPI`], never enlarged.
pub fn crop_scale(w: u32, h: u32, dpi: f64, whole: bool, s: Scaling) -> f64 {
    let dpi = if dpi.is_finite() && dpi > 0.0 { dpi } else { 300.0 };
    let floor = (MIN_DPI / dpi).min(1.0);
    let aim = ((if whole { s.whole_dpi } else { s.crop_dpi }) / dpi).min(1.0);
    let fit = if whole { 1.0 } else { (CROP_MAX_PX.0 / f64::from(w)).min(CROP_MAX_PX.1 / f64::from(h)) };
    aim.min(fit).max(floor)
}

/// Encode a crop as a JPEG data URL (grey content) scaled by `scale`; its
/// size in pixels.
fn crop_jpeg(img: &DecodedImage, r: PixelRect, scale: f64, quality: f64) -> Result<(String, u32, u32), String> {
    let png = img.crop_png_scaled(r, 1).map_err(|e| e.to_string())?;
    let crop = DecodedImage::decode(&png).map_err(|e| e.to_string())?;
    let (cw, ch) = (crop.width(), crop.height());
    let (sw, sh) = (((f64::from(cw) * scale).round() as u32).max(1), ((f64::from(ch) * scale).round() as u32).max(1));
    let bytes = if (sw, sh) == (cw, ch) {
        crop.jpeg(quality).map_err(|e| e.to_string())?
    } else {
        let small = crop.rgba().map_err(|e| e.to_string())?.into_png_scaled(sw, sh).map_err(|e| e.to_string())?;
        DecodedImage::decode(&small).map_err(|e| e.to_string())?.jpeg(quality).map_err(|e| e.to_string())?
    };
    Ok((format!("data:image/jpeg;base64,{}", STANDARD.encode(bytes)), sw, sh))
}

/// JSON for a `<script type="application/json">` block: every `<`, `>`,
/// `&`, U+2028 and U+2029 escaped (they occur only inside strings, where the
/// escapes mean the same), so no text can close the block or start markup.
pub fn embed_json(v: &Value) -> String {
    let s = v.to_string();
    let mut out = String::with_capacity(s.len() + 64);
    for c in s.chars() {
        match c {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c => out.push(c),
        }
    }
    out
}

/// The CSP source of the element between `open` and `close` in `html`:
/// `'sha256-…'` of its text.
fn inline_hash(html: &str, open: &str, close: &str) -> String {
    let start = html.find(open).map_or(0, |i| i + open.len());
    let end = html[start..].find(close).map_or(html.len(), |i| start + i);
    format!("'sha256-{}'", STANDARD.encode(Sha256::digest(&html.as_bytes()[start..end])))
}

const DATA_TAG: &str = "<script id=\"data\" type=\"application/json\">/*DATA*/</script>";

/// The page from the template and the embedded data.
pub fn render(data: &Value) -> String {
    let script = inline_hash(TEMPLATE, "<script>", "</script>");
    let style = inline_hash(TEMPLATE, "<style>", "</style>");
    let csp =
        format!("default-src 'none'; img-src data:; style-src {style}; script-src {script}; base-uri 'none'; form-action 'none'");
    let html = TEMPLATE.replacen("/*CSP*/", &csp, 1);
    html.replacen(DATA_TAG, &format!("<script id=\"data\" type=\"application/json\">{}</script>", embed_json(data)), 1)
}

/// One item as made for the page.
#[allow(clippy::struct_excessive_bools, reason = "independent facts about one item, each counted on its own")]
struct Made {
    /// Its place among the picks (bucket, then page and column).
    i: usize,
    item: Value,
    class: LocClass,
    /// No reliable location: why.
    doubt: Option<locate::Doubt>,
    /// Class 3 between two anchors: how far apart they are (centres, in
    /// line heights).
    region_pair: Option<f64>,
    audit: bool,
    /// A prior ruling for this token: attached (`Some(true)`), or stale (its
    /// candidates differ, `Some(false)`).
    prior: Option<bool>,
    /// The attached prior ruling is "wrong place shown".
    prior_place: bool,
    /// Re-queued first: marked "wrong place shown", and shown at another
    /// place now ([`place_changed`]).
    requeued: bool,
    /// Its attached prior ruling was made before [`SCHEME`] on an item that
    /// is asked again ([`reopens`]).
    reopened: bool,
    /// The attached prior ruling is a skip.
    prior_skip: bool,
    bucket: Bucket,
    /// A fragment of a whole value ([`fragment`]).
    fragment: bool,
    /// Why it is tabular ([`table::Signals`]), whether its row was built
    /// from geometry, and whether a column header was found.
    table: table::Signals,
    row: bool,
    header: bool,
}

impl Made {
    /// Open on the page: no ruling, re-queued, or to answer again.
    fn open(&self) -> bool {
        self.prior != Some(true) || self.requeued || self.reopened
    }

    /// Done on the page: an attached ruling that is not a skip, not open.
    fn done(&self) -> bool {
        !self.open() && !self.prior_skip
    }
}

/// One bucket's drawn items on the page.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ItemCounts {
    pub drawn: usize,
    /// Fragments of a whole value.
    pub fragments: usize,
    /// Tabular, and of those with a row built from geometry, with a column
    /// header.
    pub tabular: usize,
    pub rows: usize,
    pub headers: usize,
    /// Prior rulings attached and asked again; attached and kept done.
    pub reopened: usize,
    pub kept: usize,
    /// Done and open on the page as built (embedded rulings only).
    pub done: usize,
    pub open: usize,
}

/// One page's items and its crops (id, image).
type PageOut = Result<(Vec<Made>, Vec<(String, Value)>), String>;

/// One bucket of a frame: its population and the items drawn (page, sig).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameBucket {
    pub bucket: Bucket,
    pub population: usize,
    pub drawn: Vec<(String, String)>,
}

/// A review's sample frame (see the module docs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub generation: String,
    pub seed: u64,
    pub buckets: Vec<FrameBucket>,
}

impl Frame {
    pub fn to_json(&self) -> Value {
        json!({
            "generation": self.generation,
            "seed": self.seed,
            "buckets": self.buckets.iter().map(|b| json!({
                "key": b.bucket.key(),
                "population": b.population,
                "drawn": b.drawn.iter().map(|(p, s)| json!([p, s])).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        })
    }

    /// The review id: a hash of the frame.
    pub fn review_id(&self) -> String {
        let mut h = Sha256::new();
        h.update(self.generation.as_bytes());
        h.update([0]);
        h.update(self.seed.to_le_bytes());
        for b in &self.buckets {
            h.update(b.bucket.key().as_bytes());
            h.update([0]);
            h.update((b.population as u64).to_le_bytes());
            for (p, s) in &b.drawn {
                h.update(p.as_bytes());
                h.update([0]);
                h.update(s.as_bytes());
                h.update([0]);
            }
            h.update([1]);
        }
        crate::hash::hex(&h.finalize()[..8])
    }

    /// A frame from its JSON, checked.
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let o = v.as_object().ok_or("the frame is not an object")?;
        only_keys(o, &["generation", "seed", "buckets"], "the frame")?;
        let generation = hex_of(o.get("generation"), "the frame's generation", 64)?;
        let seed = o.get("seed").and_then(Value::as_u64).ok_or("the frame's seed is missing")?;
        let mut buckets = Vec::new();
        for b in o.get("buckets").and_then(Value::as_array).ok_or("the frame's buckets are missing")? {
            let bo = b.as_object().ok_or("a frame bucket is not an object")?;
            only_keys(bo, &["key", "population", "drawn"], "a frame bucket")?;
            let bucket =
                bo.get("key").and_then(Value::as_str).and_then(Bucket::from_key).ok_or("a frame bucket has an unknown key")?;
            let population = bo.get("population").and_then(Value::as_u64).ok_or("a frame bucket has no population")? as usize;
            let mut drawn = Vec::new();
            for d in bo.get("drawn").and_then(Value::as_array).ok_or("a frame bucket has no drawn list")? {
                let pair = d.as_array().filter(|a| a.len() == 2).ok_or("a drawn item is not [page, sig]")?;
                let page = pair[0].as_str().ok_or("a drawn item's page is not a string")?;
                plain_text(page, "a drawn item's page", 512)?;
                let sig = hex_of(pair.get(1), "a drawn item's sig", 32)?;
                drawn.push((page.to_owned(), sig));
            }
            if drawn.len() > population {
                return Err("a frame bucket draws more items than it has".into());
            }
            buckets.push(FrameBucket { bucket, population, drawn });
        }
        Ok(Self { generation, seed, buckets })
    }
}

/// What `build` made.
#[derive(Debug, Clone, Default)]
pub struct Built {
    pub html: String,
    pub frame: Option<Frame>,
    pub items: usize,
    pub pages: usize,
    /// Per bucket in [`Bucket::ALL`] order: items that exist, items shown,
    /// pages shown.
    pub buckets: Vec<(Bucket, usize, usize, usize)>,
    /// Items by how they were located ([`locate::Class`]).
    pub classes: BTreeMap<LocClass, usize>,
    /// Items with no reliable location, by why ([`locate::Doubt`]).
    pub doubts: BTreeMap<&'static str, usize>,
    /// Class 3 items between two anchors, by how far apart the anchors are
    /// (centres, in line heights): under 1, 2, 5, 10, 25, and more.
    pub region_apart: [usize; 6],
    /// Prior rulings (`--rulings`): attached to their items, for an item
    /// whose candidates differ now (stale, kept as they were in the export),
    /// for no item of the page (kept as they were).
    pub prior_attached: usize,
    pub prior_stale: usize,
    pub prior_outside: usize,
    /// Items with an attached "wrong place shown" ruling, by how they are
    /// located now.
    pub prior_place: BTreeMap<LocClass, usize>,
    /// Of those, re-queued first (shown at another place now, class 1 to 3).
    pub requeued: usize,
    /// Prior rulings asked again on this scheme ([`reopens`]).
    pub reopened: usize,
    /// Superseded rulings of the file, kept in the export.
    pub superseded: usize,
    /// Per bucket: its drawn items ([`ItemCounts`]).
    pub items_by_bucket: BTreeMap<Bucket, ItemCounts>,
    /// Tabular items by signal: rebuilt support, order uncertain, a rebuilt
    /// line, a grid row ([`table::Signals`]).
    pub signals: [usize; 4],
    /// The items by queue group ([`queue_group`]).
    pub groups: [usize; 5],
    /// Items with no reliable location (class 4) and no answer yet (open
    /// as built): the page sets them aside, out of its queue and counts,
    /// until asked to bring them back. No ruling is recorded for them.
    pub set_aside: usize,
    /// The scaling the page was drawn at ([`SCALINGS`]).
    pub scaling: Option<Scaling>,
}

/// Every page's token lines under `refdir`, in summary order.
fn all_tokens(refdir: &Path) -> Result<Vec<(String, Vec<Value>)>, String> {
    let summary = load_summary(refdir)?;
    let ids: Vec<String> = summary.iter().filter_map(|r| r.get("page_id").cloned()).collect();
    let loaded: Vec<Result<Vec<Value>, String>> = par_map(&ids, |id, _| load_tokens(refdir, id));
    ids.into_iter().zip(loaded).map(|(id, t)| t.map(|t| (id, t))).collect()
}

/// Per bucket, its tokens (page index, column), in page and column order.
fn populations(pages: &[(String, Vec<Value>)]) -> Result<BTreeMap<Bucket, Vec<(usize, usize)>>, String> {
    let mut out: BTreeMap<Bucket, Vec<(usize, usize)>> = BTreeMap::new();
    for (p, (_, toks)) in pages.iter().enumerate() {
        for (col, t) in toks.iter().enumerate() {
            if let Some(b) = stored_bucket(t)? {
                out.entry(b).or_default().push((p, col));
            }
        }
    }
    Ok(out)
}

/// An item's place as its page shows it ([`shown`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Shown {
    pub placed: Placed,
    /// A fragment: the whole value is outlined, not the token alone.
    pub whole_mark: bool,
    /// The token's own word or span, before the whole value's.
    pub own_mark: Option<Rect>,
    /// The outlines drawn (mark, zone, anchors): each with some area inside
    /// the crop on the page.
    pub drawn: Vec<Rect>,
}

/// The outlines of `p` with some area (a pixel each way at least) inside
/// its crop on a page of `w` x `h`.
pub fn drawn(p: &Placed, w: f64, h: f64) -> Vec<Rect> {
    let crop = locate::clip(&p.crop, w, h);
    p.mark
        .iter()
        .chain(&p.zone)
        .chain(p.anchors.iter().map(|(_, r)| r))
        .filter(|r| {
            let x0 = r.x.max(crop.x);
            let y0 = r.y.max(crop.y);
            r.right().min(crop.right()) - x0 >= 1.0 && r.bottom().min(crop.bottom()) - y0 >= 1.0
        })
        .copied()
        .collect()
}

/// Token `k` as its page shows it: placed ([`PageMap::place`]); a fragment's
/// whole value outlined (its located parts on the token's row joined to its
/// own mark). A place with nothing to draw inside the page's image has no
/// reliable location ([`locate::Doubt::Outside`]), so a located item always
/// has an outline in view.
pub fn shown(map: &PageMap, groups: &fragment::Groups, k: usize) -> Shown {
    let mut placed = map.place(k, &|_| true);
    let own_mark = placed.mark;
    let mut whole_mark = false;
    if let (Some(sp), Some(own)) = (groups.span(k), placed.mark) {
        let whole = sp
            .filter(|&j| j != k)
            .filter_map(|j| {
                let q = map.place(j, &|_| true);
                matches!(q.class, LocClass::Exact | LocClass::Found | LocClass::Line).then_some(q.mark).flatten()
            })
            .filter(|m| locate::same_row(m, &own))
            .fold(own, |a, m| locate::union(&a, &m));
        if whole != own {
            whole_mark = true;
            placed.mark = Some(whole);
            if !locate::contains(&locate::clip(&placed.crop, map.w, map.h), &whole) {
                placed.crop = map.crop_around(&whole);
            }
        }
    }
    // The token's own outline (its word, span or zone) must be in view; the
    // anchors alone place nothing. (A page of unknown size has no image to
    // show: the page shows no place for any item of it.)
    let own_outline = drawn(&Placed { anchors: Vec::new(), ..placed.clone() }, map.w, map.h);
    if map.sized && placed.class.located() && own_outline.is_empty() {
        placed = map.unplaced(&placed, locate::Doubt::Outside);
        whole_mark = false;
    }
    let lines = drawn(&placed, map.w, map.h);
    Shown { placed, whole_mark, own_mark, drawn: lines }
}

/// Where a page's image is and its resolution (dots per inch).
pub type ImageOf<'a> = &'a (dyn Fn(&str) -> Option<(PathBuf, f64)> + Sync);

/// Prior rulings by page and signature.
type PriorOf<'a> = HashMap<(&'a str, &'a str), (&'a Ruling, &'a Value)>;

/// The items of `picks` with their crops, drawn at `scaling`; each placed on
/// its page ([`locate`]) with its context ([`context`]) and its prior ruling.
fn items_of(
    picks: &[Pick],
    pages: &[(String, Vec<usize>)],
    tokens: &HashMap<&str, &Vec<Value>>,
    image_of: ImageOf<'_>,
    geo_of: GeoOf<'_>,
    prior: &PriorOf<'_>,
    scaling: Scaling,
) -> Vec<PageOut> {
    par_map(pages, |(id, idx), _| {
        let toks = tokens[id.as_str()];
        let found = image_of(id);
        let dpi = found.as_ref().map_or(300.0, |(_, d)| *d);
        let img = found.and_then(|(p, _)| std::fs::read(p).ok()).and_then(|b| DecodedImage::decode(&b).ok());
        let geo = geo_of(id);
        let map = PageMap::new(toks, geo.as_ref(), img.as_ref().map(|i| (f64::from(i.width()), f64::from(i.height()))));
        let groups = fragment::groups(toks);
        let vlines: Vec<Rect> = map.vision_lines().map(<[Rect]>::to_vec).unwrap_or_default();
        let vtexts = map.line_texts();
        let vwords: Vec<usize> = vtexts.iter().map(Vec::len).collect();
        let flag = |t: &Value, key: &str| t.get(key).and_then(Value::as_bool).unwrap_or(false);
        let mut items = Vec::new();
        let mut images: Vec<(String, Value)> = Vec::new();
        let mut seen: HashMap<(u32, u32, u32, u32), (String, f64)> = HashMap::new();
        for &i in idx {
            let p = &picks[i];
            let k = p.col;
            let t = &toks[k];
            let Shown { placed, whole_mark, own_mark, drawn: outlines } = shown(&map, &groups, k);
            let span = groups.span(k);
            let presence = p.bucket == Bucket::Presence && span.is_none();
            // A presence item names the located words before and after it
            // that are outlined (those its place was found from).
            let near = if presence {
                placed.around.map(|a| a.filter(|a| placed.anchors.iter().any(|(x, _)| x == a)))
            } else {
                [None, None]
            };
            // Whether the place differs from the one pages of earlier schemes
            // showed: the reference's own location (scheme 1), the location
            // rules of scheme 2.
            let moved_first = placed.class != LocClass::Exact || whole_mark;
            let moved_earlier = placed.earlier.is_none_or(|(c, m)| c != placed.class || Some(m) != own_mark);
            // Tabular content: the row as it lies on the page, never the
            // reference's order.
            let cell = map.cell_of(k, &placed);
            let line = map.lines[map.line_of(k)].clone();
            let signals = table::Signals {
                rebuilt: flag(t, "rebuilt_support"),
                order_uncertain: flag(t, "order_uncertain"),
                rebuilt_line: line.clone().any(|j| j != k && flag(&toks[j], "in_text") && flag(&toks[j], "rebuilt_support")),
                grid: cell.is_some_and(|s| table::grid_row(&vlines, &vwords, s)),
            };
            let tabular = signals.any();
            let row = if tabular {
                cell.map(|s| {
                    let members = table::row_of(&vlines, s);
                    let letter = |l: usize| vtexts[l].iter().any(|w| w.chars().any(char::is_alphabetic));
                    (members, s, table::header_of(&vlines, letter, s))
                })
            } else {
                None
            };
            let (ctx, ctx_note) = if tabular {
                let note = if row.is_some() {
                    "In a table: under the crop, the row as it lies on the page (Apple Vision's reading of each cell, left to right; \
                     its reading may itself be wrong), and the column's header when one is found above. Only the value at this \
                     place is asked, not the order of the reference's line."
                } else {
                    "In a table whose row could not be found on the page's geometry: compare the crop only. Only the value at \
                     this place is asked, not the order of the reference's line."
                };
                (Value::Null, json!(note))
            } else {
                context::context(toks, &map, k, placed.word)
            };
            let row_json = row.as_ref().map(|(members, s, header)| {
                let text = |l: usize| vtexts.get(l).map(|w| w.join(" ")).unwrap_or_default();
                json!({
                    "cells": members.iter().map(|&l| text(l)).collect::<Vec<_>>(),
                    "at": members.iter().position(|l| l == s),
                    "header": header.map(text),
                })
            });
            let (mut img_id, mut mark, mut zone, mut anchors, mut cell_box) =
                (Value::Null, Value::Null, json!([]), json!([]), Value::Null);
            let mut where_ = caption(&placed, |a| locate::display(&toks[a]));
            if let Some(img) = &img {
                let whole = !placed.class.located();
                let rect = pixel_rect(&placed.crop, img.width(), img.height());
                let key = (rect.x, rect.y, rect.width, rect.height);
                let (iid, scale) = if let Some(hit) = seen.get(&key) {
                    hit.clone()
                } else {
                    let scale = crop_scale(rect.width, rect.height, dpi, whole, scaling);
                    let (src, w, h) = crop_jpeg(img, rect, scale, scaling.quality)?;
                    let name = format!("{}/{}", t.get("sig").and_then(Value::as_str).unwrap_or(""), seen.len());
                    images.push((name.clone(), json!({"src": src, "w": w, "h": h})));
                    seen.insert(key, (name.clone(), scale));
                    (name, scale)
                };
                // Overlays in the drawn crop's pixels.
                let at = |r: &scand::vision::Rect| {
                    [
                        ((r.x - f64::from(rect.x)) * scale).round(),
                        ((r.y - f64::from(rect.y)) * scale).round(),
                        (r.width * scale).round().max(1.0),
                        (r.height * scale).round().max(1.0),
                    ]
                };
                img_id = json!(iid);
                // Only outlines in view are drawn ([`shown`]).
                let in_view = |r: &&Rect| outlines.contains(r);
                if let Some(m) = placed.mark.as_ref().filter(in_view) {
                    mark = json!(at(m));
                }
                zone = json!(placed.zone.iter().filter(in_view).map(at).collect::<Vec<_>>());
                anchors = json!(placed.anchors.iter().map(|(_, r)| r).filter(in_view).map(at).collect::<Vec<_>>());
                if let Some((_, s, _)) = &row
                    && let Some(b) = vlines.get(*s)
                {
                    cell_box = json!(at(b));
                }
            } else {
                where_ = format!("The page image could not be read: no crop. {where_}");
            }
            let mut keys = cand_keys(t);
            keys.sort();
            let sig = t.get("sig").and_then(Value::as_str).unwrap_or("");
            let (prior_json, prior_raw, prior_ok, prior_place, prior_skip, prior_scheme) = match prior.get(&(id.as_str(), sig)) {
                Some((r, raw)) if r.cands == keys => (
                    prior_state(r),
                    (*raw).clone(),
                    Some(true),
                    r.action == Action::WrongPlace,
                    r.action == Action::Skip,
                    r.scheme,
                ),
                Some(_) => (Value::Null, Value::Null, Some(false), false, false, SCHEME),
                None => (Value::Null, Value::Null, None, false, false, SCHEME),
            };
            // Located: an outline in view on a crop of the page's image.
            let located = placed.class.located() && img.is_some();
            let requeued = prior_place && located && place_changed(prior_scheme, false, moved_first, moved_earlier);
            let reopenable = reopens(p.bucket, span.is_some());
            let reopened = prior_ok == Some(true) && prior_scheme < REASK_SCHEME && reopenable;
            let win = t.get("win_key").and_then(Value::as_str).unwrap_or("nothing");
            // A fragment: the whole value's readings, each with the answer it
            // gives this token.
            let frag = span.as_ref().map(|sp| {
                let parts = fragment::ref_parts(toks, sp.clone());
                let at = k - sp.start;
                let whole: Vec<Value> = fragment::readings(toks, sp.clone())
                    .into_iter()
                    .map(|w| {
                        let (act, label) = if w.text.is_empty() {
                            (fragment::token_action("", &keys, win, false), "(nothing: the value is not there)".to_owned())
                        } else {
                            (fragment::whole_action(&w.text, &parts, at, &keys, win), w.text.clone())
                        };
                        let mut act = state_of(&act);
                        if !w.text.is_empty() {
                            act["whole"] = json!(fragment::norm(&w.text));
                        }
                        json!({"label": label, "readers": w.readers, "act": act})
                    })
                    .collect();
                json!({"ref": fragment::ref_display(&parts), "parts": parts, "at": at, "n": sp.len(), "cands": whole})
            });
            let q = if span.is_some() {
                "frag"
            } else if presence {
                "presence"
            } else if p.bucket.is_audit() {
                "audit"
            } else {
                "dispute"
            };
            let why: Vec<&str> = [
                (signals.rebuilt, "rebuilt-row support"),
                (signals.order_uncertain, "line order uncertain"),
                (signals.rebuilt_line, "its line is a rebuilt row"),
                (signals.grid, "grid of aligned cells"),
            ]
            .into_iter()
            .filter_map(|(on, s)| on.then_some(s))
            .collect();
            let cands: Vec<Value> = t
                .get("cands")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .map(|c| {
                            let label = match c.get("val").and_then(Value::as_str) {
                                Some("nothing") => "(nothing: the word is not there)".to_owned(),
                                Some("unreadable") => "[?] (marked unreadable)".to_owned(),
                                _ => c.get("text").and_then(Value::as_str).unwrap_or("").to_owned(),
                            };
                            json!({"key": cand_key(c), "label": label, "readers": c.get("readers")})
                        })
                        .collect()
                })
                .unwrap_or_default();
            // What a count item's candidates differ in, so nobody hunts for
            // it: the winner first, then the other candidates.
            let count_note = (p.bucket == Bucket::Counts).then(|| {
                let winner = t.get("win_key").and_then(Value::as_str).and_then(|k| k.strip_prefix("t:"));
                let texts: Vec<&str> = winner
                    .into_iter()
                    .chain(t.get("cands").and_then(Value::as_array).into_iter().flatten().filter_map(|c| {
                        (c.get("val").and_then(Value::as_str) == Some("text"))
                            .then(|| c.get("text").and_then(Value::as_str))
                            .flatten()
                    }))
                    .collect();
                count_note(&count_runs(&texts))
            });
            let item = json!({
                "id": t.get("sig"),
                "page": id,
                "sig": t.get("sig"),
                "sig_n": t.get("sig_n"),
                "bucket": p.bucket.label(),
                "bucket_key": p.bucket.key(),
                "audit": p.bucket.is_audit(),
                "win_key": t.get("win_key"),
                "class": t.get("class"),
                "kind": t.get("kind"),
                "win_kind": t.get("win_kind").or_else(|| t.get("kind")),
                "order_uncertain": t.get("order_uncertain").and_then(Value::as_bool).unwrap_or(false),
                "img": img_id,
                "loc": placed.class.key(),
                "rank": placed.class.rank(),
                "mark": mark,
                "mark_kind": if matches!(placed.class, LocClass::Exact | LocClass::Found) && !whole_mark { "word" } else { "span" },
                "zone": zone,
                "anchors": anchors,
                "near": near.map(|a| a.map(|a| locate::display(&toks[a]))),
                "where": where_,
                "ctx": ctx,
                "ctx_note": ctx_note,
                "context_token": locate::display(t),
                "cands": cands,
                "count_note": count_note,
                "prior": prior_json,
                "prior_raw": prior_raw,
                "requeue": requeued,
                "locatable": located,
                "moved_first": moved_first,
                "moved_earlier": moved_earlier,
                "reopen": reopened,
                "reopenable": reopenable,
                "q": q,
                "frag": frag,
                "table": tabular,
                "table_why": why,
                "row": row_json,
                "cell": cell_box,
            });
            items.push(Made {
                i,
                item,
                class: placed.class,
                doubt: placed.doubt,
                region_pair: (placed.class == LocClass::Region)
                    .then(|| {
                        let (a, b) = (map.anchor(placed.around[0]?)?, map.anchor(placed.around[1]?)?);
                        Some(((b.y + b.height / 2.0) - (a.y + a.height / 2.0)).abs() / a.height.max(b.height).max(1.0))
                    })
                    .flatten(),
                audit: p.bucket.is_audit(),
                prior: prior_ok,
                prior_place,
                requeued,
                reopened,
                prior_skip,
                bucket: p.bucket,
                fragment: span.is_some(),
                table: signals,
                row: row.is_some(),
                header: row.as_ref().is_some_and(|r| r.2.is_some()),
            });
        }
        Ok((items, images))
    })
}

/// Build the page from the reference under `refdir`; `image_of` gives each
/// page's image (the one its token boxes refer to) and its resolution,
/// `geo_of` its Vision geometry. The crops are drawn at the first of
/// [`SCALINGS`] that keeps the page under [`PAGE_BUDGET`] (the last if none
/// does). Prior rulings (`opts.prior`) must be of this reference generation
/// and this draw's review id.
pub fn build(refdir: &Path, image_of: ImageOf<'_>, geo_of: GeoOf<'_>, opts: &ReviewOptions) -> Result<Built, String> {
    let generation = load_generation(refdir)?;
    let pages_toks = all_tokens(refdir)?;
    let tokens: HashMap<&str, &Vec<Value>> = pages_toks.iter().map(|(id, t)| (id.as_str(), t)).collect();
    let pops = populations(&pages_toks)?;
    // Draw each bucket's sample.
    let mut picks: Vec<Pick> = Vec::new();
    let mut frame = Frame { generation: generation.clone(), seed: opts.seed, buckets: Vec::new() };
    for k in Bucket::ALL {
        let list = pops.get(&k).cloned().unwrap_or_default();
        let n = k.shown(list.len(), opts);
        let salt = (k as u64 + 1).wrapping_mul(0x2545_f491_4f6c_dd1d);
        let mut chosen = sample(list.clone(), n, opts.seed ^ salt);
        chosen.sort_unstable();
        let sig = |(p, c): (usize, usize)| pages_toks[p].1[c].get("sig").and_then(Value::as_str).unwrap_or("").to_owned();
        frame.buckets.push(FrameBucket {
            bucket: k,
            population: list.len(),
            drawn: chosen.iter().map(|&x| (pages_toks[x.0].0.clone(), sig(x))).collect(),
        });
        picks.extend(chosen.into_iter().map(|(p, col)| Pick { page: pages_toks[p].0.clone(), col, bucket: k }));
    }
    let review_id = frame.review_id();
    let prior: PriorOf<'_> = match &opts.prior {
        Some(r) => {
            if r.generation != generation {
                return Err(format!(
                    "the rulings are for reference generation {}, the reference is {}",
                    &r.generation[..16],
                    &generation[..16]
                ));
            }
            if r.review_id.as_deref() != Some(review_id.as_str()) {
                return Err(format!(
                    "the rulings are for review {}, this draw is review {review_id}: use the seed and sample sizes they were drawn with",
                    r.review_id.as_deref().unwrap_or("(none)")
                ));
            }
            r.rulings.iter().zip(&r.raw).map(|(x, raw)| ((x.page.as_str(), x.sig.as_str()), (x, raw))).collect()
        }
        None => HashMap::new(),
    };
    // Crops, page by page on all cores.
    let mut by_page: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, p) in picks.iter().enumerate() {
        by_page.entry(p.page.clone()).or_default().push(i);
    }
    let pages: Vec<(String, Vec<usize>)> = by_page.into_iter().collect();
    let mut out = Built { pages: pages.len(), ..Built::default() };
    for k in Bucket::ALL {
        let shown: Vec<&Pick> = picks.iter().filter(|p| p.bucket == k).collect();
        let pages: HashSet<&str> = shown.iter().map(|p| p.page.as_str()).collect();
        out.buckets.push((k, pops.get(&k).map_or(0, Vec::len), shown.len(), pages.len()));
    }
    let mut notes = vec![
        "The audit checks a random sample of tokens the reference already calls true (settled or probable), because nothing else measures how often that truth is wrong. Please answer every audit item: an item left unanswered counts against the reference.".to_owned(),
    ];
    notes.push(if opts.full {
        "Every dispute item is shown (--full); the audit strata are samples.".to_owned()
    } else {
        format!(
            "Random samples (seed {}; panel review --seed N draws another): count differences up to {}, amounts whose readings differ in their digits up to {}, every other dispute bucket up to {}, the settled audit strata up to {} each and the other audit strata up to {} each; --full shows every dispute item. A dispute bucket is placed by the kind of the winning text.",
            opts.seed, opts.counts, opts.amounts, opts.sample, opts.audit, opts.audit_other
        )
    });
    notes.push(format!(
        "What a sample can tell: the exact one-sided 95 % lower bound on the bucket's winner-was-right rate (finite population) if every shown winner is right, and if one is wrong. panel accept needs a lower bound of {:.0} % with every drawn item answered.",
        ACCEPT_LOWER * 100.0
    ));
    notes.push("Single-reader tokens are not in the reference text unless you rule them in.".to_owned());
    notes.push(
        "Each item says how it was located, best first. 1 exact: the outlined word is the token, its own word confirmed by the words next to it; or word found: the outlined word is Apple Vision's reading of it, the only one with that text between the located words around it. 2 on a located line: a dashed outline on its line, the word at its place among Apple Vision's words there or where it should be by its characters, from the located words on that row (outlined in blue). 3 between located words: nothing on its line is located; the located words just before and after it (outlined in blue, named in the caption) lie one above the other on the page, in one column or a row read across into the next, with no more rows between them than the text has lines (at most six), and the dashed area between them is where it should be. 4 no reliable location: the located words around it mark no place (a located word on one side only, in another order on the page, on one row, in another column, or far apart), or cannot be located: nothing on the page is located; the whole page, nothing outlined: search it; d dismisses it as such. If the crop shows another place than the reference text describes, press l (wrong place shown): a location fault, not an answer.".to_owned(),
    );
    notes.push(
        "Under the crop: the token's line as the reference orders it, the token marked, with at most one line above and below. Where a line joins parts that lie apart on the page, it is split: cells of one row are separated by │, and a part on another row is a line of its own. A token in a table shows instead the row as it lies on the page, cell by cell (Apple Vision's reading), with the column's header when one is found; there only the value at its place is asked, never the order of the reference's line.".to_owned(),
    );
    notes.push(
        "Text present or absent: the question is whether the text is on the page at about this place (it may be a little beside the outline); the located words its place was found from are outlined in blue and named. Whole values: where readers cut a value (a date, an amount, an identifier) into tokens differently, the item asks about the whole value and lists each reading of it; your answer is kept for the item's own part.".to_owned(),
    );
    let reopen_why = format!(
        "Asked again: every \"text present or absent\" item, and the whole values among dates, amounts, identifiers and other numbers, answered on an earlier page (scheme 1, before these questions came in with scheme {REASK_SCHEME}). Your earlier answer stays in the export, marked superseded once you answer again; until then panel estimate counts it as to re-answer."
    );
    notes.push(reopen_why);
    // Crops, page by page on all cores, at the first scaling that fits.
    for (n, scaling) in SCALINGS.iter().enumerate() {
        let made = items_of(&picks, &pages, &tokens, image_of, geo_of, &prior, *scaling);
        let mut flat: Vec<Made> = Vec::with_capacity(picks.len());
        let mut images = serde_json::Map::new();
        for m in made {
            let (items, imgs) = m?;
            flat.extend(items);
            images.extend(imgs);
        }
        let group = |m: &Made| queue_group(m.class, m.audit, m.requeued, m.reopened);
        flat.sort_by_key(|m| (group(m), m.i));
        out.classes = BTreeMap::new();
        out.doubts = BTreeMap::new();
        out.region_apart = [0; 6];
        out.prior_place = BTreeMap::new();
        out.items_by_bucket = BTreeMap::new();
        out.signals = [0; 4];
        out.groups = [0; 5];
        for m in &flat {
            *out.classes.entry(m.class).or_default() += 1;
            if let Some(d) = m.doubt {
                *out.doubts.entry(d.key()).or_default() += 1;
            }
            if let Some(d) = m.region_pair {
                out.region_apart[[1.0, 2.0, 5.0, 10.0, 25.0].iter().take_while(|&&x| d >= x).count()] += 1;
            }
            if m.prior_place {
                *out.prior_place.entry(m.class).or_default() += 1;
            }
            let c = out.items_by_bucket.entry(m.bucket).or_default();
            c.drawn += 1;
            c.fragments += usize::from(m.fragment);
            c.tabular += usize::from(m.table.any());
            c.rows += usize::from(m.row);
            c.headers += usize::from(m.header);
            c.reopened += usize::from(m.reopened);
            c.kept += usize::from(m.prior == Some(true) && !m.reopened);
            c.done += usize::from(m.done());
            c.open += usize::from(m.open());
            for (k, on) in [m.table.rebuilt, m.table.order_uncertain, m.table.rebuilt_line, m.table.grid].into_iter().enumerate()
            {
                out.signals[k] += usize::from(on);
            }
            out.groups[usize::from(group(m))] += 1;
        }
        out.set_aside = flat.iter().filter(|m| !m.class.located() && m.open()).count();
        out.requeued = flat.iter().filter(|m| m.requeued).count();
        out.reopened = flat.iter().filter(|m| m.reopened).count();
        out.prior_attached = flat.iter().filter(|m| m.prior == Some(true)).count();
        out.prior_stale = flat.iter().filter(|m| m.prior == Some(false)).count();
        // Prior rulings attached to no item are kept as they were, so the
        // page's export loses none.
        let attached: HashSet<(&str, &str)> = flat
            .iter()
            .filter(|m| m.prior == Some(true))
            .filter_map(|m| Some((m.item.get("page")?.as_str()?, m.item.get("sig")?.as_str()?)))
            .collect();
        // Carried and superseded rulings as the file has them.
        let carry: Vec<Value> = opts
            .prior
            .iter()
            .flat_map(|r| r.rulings.iter().zip(&r.raw))
            .filter(|(r, _)| !attached.contains(&(r.page.as_str(), r.sig.as_str())))
            .map(|(_, raw)| raw.clone())
            .collect();
        out.prior_outside = carry.len() - out.prior_stale;
        let superseded: Option<Vec<Value>> = opts.prior.as_ref().and_then(|r| r.superseded_raw.clone());
        out.superseded = superseded.as_ref().map_or(0, Vec::len);
        let g = out.groups;
        let mut notes = notes.clone();
        notes.push(format!(
            "Order: first the {} items you marked \"wrong place shown\" that are shown at another place now than the page you marked them on; then the {} items asked again; then the {} audit items; then the {} dispute items; last the {} items with no location. Items with no location and no answer are set aside: the page leaves them out of the queue and the counts, records no ruling for them (they stay unanswered in the export), and brings them back when you tick the box on this screen. Items you have answered open as done (you can still change them); n goes to the next one not done.",
            g[0], g[1], g[2], g[3], g[4]
        ));
        let items: Vec<Value> = flat.into_iter().map(|m| m.item).collect();
        let data = json!({
            "generation": generation,
            "review_id": review_id,
            "format": FORMAT,
            "scheme": SCHEME,
            "reask_scheme": REASK_SCHEME,
            "locate_scheme": LOCATE_SCHEME,
            "superseded": superseded,
            "frame": frame.to_json(),
            "workload": {
                "seconds_per_item": SECONDS_PER_ITEM,
                "seed": opts.seed,
                "buckets": out.buckets.iter().map(|(k, e, s, p)| json!({"key": k.key(), "label": k.label(), "audit": k.is_audit(), "exist": e, "shown": s, "pages": p, "ci": sample_power(*s, *e)})).collect::<Vec<_>>(),
                "notes": notes,
                "locations": LocClass::ALL.iter().map(|c| json!({"key": c.key(), "rank": c.rank(), "items": out.classes.get(c).copied().unwrap_or(0)})).collect::<Vec<_>>(),
            },
            "pages": out.pages,
            "items": items,
            "carry": carry,
            "images": images,
        });
        out.html = render(&data);
        out.items = items.len();
        out.scaling = Some(*scaling);
        if out.html.len() <= PAGE_BUDGET || n + 1 == SCALINGS.len() {
            break;
        }
    }
    out.frame = Some(frame);
    Ok(out)
}

/// The prior rulings `panel review --rulings FILE` embeds: checked in full
/// ([`parse_rulings`]) and of the reference under `refdir` (the review id is
/// checked against the draw by [`build`]).
pub fn read_prior(refdir: &Path, rulings: &Path) -> Result<Rulings, String> {
    let file = read_rulings(rulings)?;
    let current = load_generation(refdir)?;
    if file.generation != current {
        return Err(format!(
            "{}: the rulings are for reference generation {}, the reference is {}",
            rulings.display(),
            &file.generation[..16],
            &current[..16]
        ));
    }
    Ok(file)
}

/// The algorithm recorded with the reference (`generation.json`), if any.
pub fn load_algorithm(refdir: &Path) -> Option<String> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(refdir.join("generation.json")).ok()?).ok()?;
    v.get("algorithm").and_then(Value::as_str).map(str::to_owned)
}

/// The image a page's boxes refer to (the upright copy if the reference
/// located it there, else the page as scanned) and the page's resolution.
pub fn image_lookup(refdir: &Path, root: &Path, pages: &[Page]) -> Result<impl Fn(&str) -> Option<(PathBuf, f64)>, String> {
    let summary = load_summary(refdir)?;
    let upright_ids: HashSet<String> = summary
        .iter()
        .filter(|r| r.get("image").map(String::as_str) == Some("upright"))
        .filter_map(|r| r.get("page_id").cloned())
        .collect();
    let png: HashMap<String, (PathBuf, f64)> = pages.iter().map(|p| (p.id.clone(), (p.png.clone(), p.effective_dpi()))).collect();
    let root = root.to_owned();
    Ok(move |id: &str| {
        let (path, dpi) = png.get(id)?.clone();
        Some((if upright_ids.contains(id) { upright::image_path(&root, id) } else { path }, dpi))
    })
}

/// A page's Vision geometry (`None`: none bound to its image).
pub type GeoOf<'a> = &'a (dyn Fn(&str) -> Option<scand::vision::Page> + Sync);

/// Each page's Vision geometry of the image its boxes refer to (the upright
/// copy if the reference located it there, else the page as scanned), bound
/// to that image by its SHA-256 ([`crate::geometry::load_bound`]).
pub fn geometry_lookup(
    refdir: &Path,
    root: &Path,
    pages: &[Page],
) -> Result<impl Fn(&str) -> Option<scand::vision::Page> + Sync, String> {
    let summary = load_summary(refdir)?;
    let upright_ids: HashSet<String> = summary
        .iter()
        .filter(|r| r.get("image").map(String::as_str) == Some("upright"))
        .filter_map(|r| r.get("page_id").cloned())
        .collect();
    let png: HashMap<String, PathBuf> = pages.iter().map(|p| (p.id.clone(), p.png.clone())).collect();
    let root = root.to_owned();
    Ok(move |id: &str| {
        let up = upright_ids.contains(id);
        let path = if up { upright::image_path(&root, id) } else { png.get(id)?.clone() };
        let sha = crate::hash::file_sha256(&path)?;
        crate::geometry::load_bound(&root, id, up, &path, &sha)
    })
}

/// `panel locate-check`: the location methods measured on every anchor of
/// the reference ([`locate::check`]). Reads only.
pub fn locate_check(refdir: &Path, geo_of: GeoOf<'_>) -> Result<locate::Check, String> {
    let pages = all_tokens(refdir)?;
    let checks = par_map(&pages, |(id, toks), _| {
        let g = geo_of(id);
        locate::check(&locate::PageMap::new(toks, g.as_ref(), None))
    });
    let mut out = locate::Check::default();
    for c in &checks {
        out.add(c);
    }
    Ok(out)
}

/// The outline check: every token a review page can draw (a token in a
/// bucket) shown as its page shows it ([`shown`]), per class: how many, how
/// many with their own outline (word, span or zone) in view on the page, and
/// how many claim a place (classes 1 to 3) with none in view (violations; a
/// page never shows one). Then why the items with no reliable location have
/// none, and how far apart the two anchors of class 3 items are.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShownCheck {
    pub classes: BTreeMap<LocClass, [usize; 3]>,
    pub doubts: BTreeMap<&'static str, usize>,
    /// As [`Built::region_apart`].
    pub apart: [usize; 6],
    /// Pages checked (those with Vision's geometry, which gives their size).
    pub pages: usize,
    /// Pages without geometry, not checked.
    pub unsized_pages: usize,
}

impl ShownCheck {
    pub fn add(&mut self, o: &Self) {
        for (c, v) in &o.classes {
            let e = self.classes.entry(*c).or_default();
            for (a, b) in e.iter_mut().zip(v) {
                *a += b;
            }
        }
        for (d, n) in &o.doubts {
            *self.doubts.entry(d).or_default() += n;
        }
        for (a, b) in self.apart.iter_mut().zip(o.apart) {
            *a += b;
        }
        self.pages += o.pages;
        self.unsized_pages += o.unsized_pages;
    }

    /// Items that claim a place with no outline in view.
    pub fn violations(&self) -> usize {
        self.classes.values().map(|v| v[2]).sum()
    }

    /// The table `panel locate-check` prints (counts only).
    pub fn table(&self) -> String {
        let mut s = format!(
            "outline check: every token in a review bucket on {} pages ({} pages without geometry not checked), as the review \
             page shows it; own outline = its word, span or zone in view;\nviolations = a place claimed (classes 1 to 3) with no \
             outline in view\n  {:<10} {:>8} {:>13} {:>11}\n",
            self.pages, self.unsized_pages, "class", "items", "own outline", "violations"
        );
        for (c, v) in &self.classes {
            let _ = writeln!(s, "  {:<10} {:>8} {:>13} {:>11}", c.key(), v[0], v[1], v[2]);
        }
        let _ = writeln!(s, "  violations in all: {}", self.violations());
        let doubts: Vec<String> = self.doubts.iter().map(|(d, n)| format!("{d} {n}")).collect();
        let _ =
            writeln!(s, "  no reliable location, why: {}", if doubts.is_empty() { "none".to_owned() } else { doubts.join(", ") });
        let a = self.apart;
        let _ = writeln!(
            s,
            "  class 3 between two anchors, how far apart (centres, line heights): <1 {}, <2 {}, <5 {}, <10 {}, <25 {}, more {}",
            a[0], a[1], a[2], a[3], a[4], a[5]
        );
        s
    }
}

/// [`ShownCheck`] over every page of the reference. Reads only.
pub fn shown_check(refdir: &Path, geo_of: GeoOf<'_>) -> Result<ShownCheck, String> {
    let pages = all_tokens(refdir)?;
    let checks = par_map(&pages, |(id, toks), _| -> Result<ShownCheck, String> {
        let Some(g) = geo_of(id) else {
            // No size without the page's image: not checked here.
            return Ok(ShownCheck { unsized_pages: 1, ..ShownCheck::default() });
        };
        let map = PageMap::new(toks, Some(&g), None);
        let groups = fragment::groups(toks);
        let mut c = ShownCheck { pages: 1, ..ShownCheck::default() };
        for (k, t) in toks.iter().enumerate() {
            if stored_bucket(t)?.is_none() {
                continue;
            }
            let s = shown(&map, &groups, k);
            let p = &s.placed;
            let own = drawn(&Placed { anchors: Vec::new(), ..p.clone() }, map.w, map.h);
            let e = c.classes.entry(p.class).or_default();
            e[0] += 1;
            e[1] += usize::from(!own.is_empty());
            e[2] += usize::from(p.class.located() && own.is_empty());
            if let Some(d) = p.doubt {
                *c.doubts.entry(d.key()).or_default() += 1;
            }
            if p.class == LocClass::Region
                && let (Some(a), Some(b)) = (p.around[0].and_then(|a| map.anchor(a)), p.around[1].and_then(|b| map.anchor(b)))
            {
                let d = ((b.y + b.height / 2.0) - (a.y + a.height / 2.0)).abs() / a.height.max(b.height).max(1.0);
                c.apart[[1.0, 2.0, 5.0, 10.0, 25.0].iter().take_while(|&&x| d >= x).count()] += 1;
            }
        }
        Ok(c)
    });
    let mut out = ShownCheck::default();
    for c in checks {
        out.add(&c?);
    }
    Ok(out)
}

/// The fragment self-check over every page of the reference
/// ([`fragment::check`]). Reads only.
pub fn fragment_check(refdir: &Path) -> Result<fragment::Check, String> {
    let pages = all_tokens(refdir)?;
    let checks = par_map(&pages, |(_, toks), _| fragment::check(toks));
    let mut out = fragment::Check::default();
    for c in &checks {
        out.add(c);
    }
    Ok(out)
}

/// The table rows self-check ([`table::Check`]): every row the consensus
/// rebuilt from Vision's lines ([`crate::rows`], with the readers' evidence
/// as `consensus` uses it) against the rows [`table::row_of`] builds from the
/// same line boxes. Reads the readings and geometry only.
pub fn table_check(
    root: &Path,
    pages: &[Page],
    store: &crate::store::Store,
    upright_store: Option<&crate::store::Store>,
) -> Result<table::Check, String> {
    use crate::reference::{linear_inputs, load_inputs, page_geometry};
    let turns = upright::load(root);
    let (inputs, _, _) = load_inputs(store, upright_store, pages, &turns, root)?;
    let checks = par_map(&inputs, |inp, _| {
        let mut c = table::Check { pages: 1, ..table::Check::default() };
        let g = page_geometry(inp, root);
        let Some(b) = &g.boxed else { return c };
        let lin = linear_inputs(inp, &g, None, true);
        let Some((order, lines)) = &lin.vision_order else { return c };
        if inp.upright_used[crate::consensus::VISION] != (g.image == "upright") || order.len() != b.reading.len() {
            return c;
        }
        // Vision's line boxes, by line, as the review page has them.
        let mut boxes: Vec<Rect> = Vec::new();
        let mut words: Vec<usize> = Vec::new();
        for (j, &s) in b.src.iter().enumerate() {
            if s == boxes.len() {
                boxes.push(b.src_box[j]);
                words.push(0);
            }
            if let Some(w) = words.get_mut(s) {
                *w += 1;
            }
        }
        for l in lines {
            let members: Vec<usize> = l.clone().filter_map(|i| b.src.get(*order.get(i)?).copied()).collect();
            if members.iter().all(|&s| s < boxes.len()) {
                c.row(&boxes, &words, &members);
            }
        }
        c
    });
    let mut out = table::Check::default();
    for c in &checks {
        out.add(c);
    }
    Ok(out)
}

/// Write the page owner-only, and its frame next to it (`frame.json`): left
/// alone when it already holds this frame; a frame of another draw is first
/// kept as `frame-<its review id>.json`. Returns what was done to the frame.
pub fn write(path: &Path, built: &Built) -> Result<String, String> {
    write_private(path, built.html.as_bytes())?;
    let Some(f) = &built.frame else { return Ok("no frame".into()) };
    let fpath = path.with_file_name("frame.json");
    let bytes = f.to_json().to_string().into_bytes();
    match std::fs::read(&fpath) {
        Ok(old) if old == bytes => Ok(format!("{} unchanged (the same draw)", fpath.display())),
        Ok(old) => {
            let id = serde_json::from_slice::<Value>(&old)
                .ok()
                .and_then(|v| Frame::from_json(&v).ok())
                .map_or_else(|| "unreadable".to_owned(), |f| f.review_id());
            let keep = path.with_file_name(format!("frame-{id}.json"));
            write_private(&keep, &old)?;
            write_private(&fpath, &bytes)?;
            Ok(format!("{} written; the frame of review {id} it held is kept as {}", fpath.display(), keep.display()))
        }
        Err(_) => {
            write_private(&fpath, &bytes)?;
            Ok(format!("{} written", fpath.display()))
        }
    }
}

// ---------------------------------------------------------------- rulings

/// The largest rulings file read, in bytes.
pub const MAX_FILE: u64 = 64 << 20;
/// The most rulings in a file.
pub const MAX_RULINGS: usize = 1_000_000;
/// The most candidates of a ruling, and the longest key or text, in bytes.
pub const MAX_CANDS: usize = 64;
pub const MAX_TEXT: usize = 4096;

/// What a ruling does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// A candidate, by key.
    Choose(String),
    /// A text typed by the human.
    Other(String),
    /// The word is not on the page.
    Absent,
    Unreadable,
    Skip,
    /// The crop showed the wrong place on the page: no answer, a location
    /// fault (counted apart by `panel estimate`).
    WrongPlace,
}

/// One checked ruling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ruling {
    pub page: String,
    pub sig: String,
    pub sig_n: usize,
    /// Candidate keys, sorted.
    pub cands: Vec<String>,
    pub action: Action,
    /// The page scheme it was made on ([`SCHEME`]; 1 when the file does
    /// not say).
    pub scheme: u32,
    /// On a fragment item: the whole value the owner gave (the action is its
    /// piece for this token, [`fragment::whole_action`]).
    pub whole: Option<String>,
}

/// A checked rulings file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rulings {
    pub generation: String,
    pub review_id: Option<String>,
    pub frame: Option<Frame>,
    pub rulings: Vec<Ruling>,
    /// Each ruling of `rulings` as the file has it (same index), so a page
    /// built with them exports them unchanged.
    pub raw: Vec<Value>,
    /// Earlier rulings replaced by a ruling on a later scheme: kept as they
    /// were, never applied or counted.
    pub superseded: Vec<Ruling>,
    /// The file's `superseded` list as it has it (`None`: no such key).
    pub superseded_raw: Option<Vec<Value>>,
}

fn plain_text(s: &str, what: &str, max: usize) -> Result<(), String> {
    if s.len() > max {
        return Err(format!("{what} is longer than {max} bytes"));
    }
    if s.chars().any(char::is_control) {
        return Err(format!("{what} holds a control character"));
    }
    Ok(())
}

fn hex_of(v: Option<&Value>, what: &str, len: usize) -> Result<String, String> {
    let s = v.and_then(Value::as_str).ok_or_else(|| format!("{what} is missing or not a string"))?;
    if s.len() != len || !s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) {
        return Err(format!("{what} is not {len} lower-case hex digits"));
    }
    Ok(s.to_owned())
}

fn only_keys(v: &serde_json::Map<String, Value>, allowed: &[&str], what: &str) -> Result<(), String> {
    match v.keys().find(|k| !allowed.contains(&k.as_str())) {
        Some(k) => Err(format!("{what}: unknown key {k:?}")),
        None => Ok(()),
    }
}

/// Check one ruling of a file (`what` names it in errors).
fn parse_one(r: &Value, what: &str) -> Result<Ruling, String> {
    let o = r.as_object().ok_or_else(|| format!("{what} is not an object"))?;
    only_keys(o, &["page", "sig", "sig_n", "cands", "action", "choice", "text", "bucket", "scheme", "whole"], what)?;
    let page = o.get("page").and_then(Value::as_str).ok_or_else(|| format!("{what}: page is missing or not a string"))?;
    plain_text(page, &format!("{what}: page"), 512)?;
    if page.is_empty() || page.contains(['/', '\\']) || page.starts_with('.') {
        return Err(format!("{what}: not a page id"));
    }
    let sig = hex_of(o.get("sig"), &format!("{what}: sig"), 32)?;
    let sig_n = o
        .get("sig_n")
        .and_then(Value::as_u64)
        .filter(|n| (1..=1_000_000).contains(n))
        .ok_or_else(|| format!("{what}: sig_n is missing or not a count"))? as usize;
    let cands_v = o.get("cands").and_then(Value::as_array).ok_or_else(|| format!("{what}: cands is missing or not a list"))?;
    if cands_v.is_empty() || cands_v.len() > MAX_CANDS {
        return Err(format!("{what}: 1 to {MAX_CANDS} candidates expected"));
    }
    let mut cands = Vec::with_capacity(cands_v.len());
    for c in cands_v {
        let c = c.as_str().ok_or_else(|| format!("{what}: a candidate is not a string"))?;
        plain_text(c, &format!("{what}: a candidate"), MAX_TEXT)?;
        if !(c == "nothing" || c == "unreadable" || c.starts_with("t:")) {
            return Err(format!("{what}: a candidate key is not nothing, unreadable or t:<text>"));
        }
        cands.push(c.to_owned());
    }
    cands.sort();
    if cands.windows(2).any(|w| w[0] == w[1]) {
        return Err(format!("{what}: a candidate is listed twice"));
    }
    if let Some(b) = o.get("bucket").filter(|b| !b.is_null()) {
        b.as_str().and_then(Bucket::from_key).ok_or_else(|| format!("{what}: an unknown bucket"))?;
    }
    let scheme = match o.get("scheme") {
        None | Some(Value::Null) => 1,
        Some(s) => s
            .as_u64()
            .filter(|s| (1..=u64::from(SCHEME)).contains(s))
            .ok_or_else(|| format!("{what}: scheme is not 1 to {SCHEME}"))? as u32,
    };
    let whole = match o.get("whole") {
        None | Some(Value::Null) => None,
        Some(w) => {
            let w = w.as_str().map(str::trim).filter(|w| !w.is_empty()).ok_or_else(|| format!("{what}: whole is not a text"))?;
            plain_text(w, &format!("{what}: whole"), MAX_TEXT)?;
            Some(w.to_owned())
        }
    };
    let text = o.get("text");
    let choice = o.get("choice");
    let action = match o.get("action").and_then(Value::as_str) {
        Some("choose") => {
            let k = choice.and_then(Value::as_str).ok_or_else(|| format!("{what}: choose needs a choice"))?;
            if !cands.iter().any(|c| c == k) {
                return Err(format!("{what}: the choice is not one of its candidates"));
            }
            Action::Choose(k.to_owned())
        }
        Some("other") => {
            let t = text.and_then(Value::as_str).map(str::trim).filter(|t| !t.is_empty());
            let t = t.ok_or_else(|| format!("{what}: other needs a text"))?;
            plain_text(t, &format!("{what}: text"), MAX_TEXT)?;
            Action::Other(t.to_owned())
        }
        Some("absent") => Action::Absent,
        Some("unreadable") => Action::Unreadable,
        Some("skip") => Action::Skip,
        Some("wrong_place") => Action::WrongPlace,
        _ => return Err(format!("{what}: action is not choose, other, absent, unreadable, skip or wrong_place")),
    };
    if !matches!(action, Action::Choose(_)) && choice.is_some_and(|c| !c.is_null()) {
        return Err(format!("{what}: a choice without the choose action"));
    }
    if !matches!(action, Action::Other(_)) && text.is_some_and(|t| !t.is_null()) {
        return Err(format!("{what}: a text without the other action"));
    }
    Ok(Ruling { page: page.to_owned(), sig, sig_n, cands, action, scheme, whole })
}

/// Check a rulings file's JSON in full (see the module docs).
pub fn parse_rulings(v: &Value) -> Result<Rulings, String> {
    let top = v.as_object().ok_or("the rulings file is not a JSON object")?;
    only_keys(top, &["format", "generation", "review_id", "frame", "rulings", "superseded"], "the rulings file")?;
    if top.get("format").and_then(Value::as_str) != Some(FORMAT) {
        return Err(format!("not a panel rulings file (format {FORMAT})"));
    }
    let generation = hex_of(top.get("generation"), "generation", 64)?;
    let review_id = match top.get("review_id") {
        None | Some(Value::Null) => None,
        v => Some(hex_of(v, "review_id", 16)?),
    };
    let frame = match top.get("frame") {
        None | Some(Value::Null) => None,
        Some(f) => Some(Frame::from_json(f)?),
    };
    let list = top.get("rulings").and_then(Value::as_array).ok_or("rulings is missing or not a list")?;
    if list.len() > MAX_RULINGS {
        return Err(format!("more than {MAX_RULINGS} rulings"));
    }
    let mut out: Vec<Ruling> = Vec::with_capacity(list.len());
    let mut raw: Vec<Value> = Vec::with_capacity(list.len());
    let mut seen: HashMap<(String, String), usize> = HashMap::new();
    for (n, r) in list.iter().enumerate() {
        let what = format!("ruling {}", n + 1);
        let ruling = parse_one(r, &what)?;
        match seen.get(&(ruling.page.clone(), ruling.sig.clone())) {
            Some(&k) if out[k] == ruling => {}
            Some(_) => return Err(format!("{what}: another ruling for the same token says otherwise")),
            None => {
                seen.insert((ruling.page.clone(), ruling.sig.clone()), out.len());
                out.push(ruling);
                raw.push(r.clone());
            }
        }
    }
    let (superseded, superseded_raw) = match top.get("superseded") {
        None | Some(Value::Null) => (Vec::new(), None),
        Some(s) => {
            let s = s.as_array().ok_or("superseded is not a list")?;
            if s.len() + list.len() > MAX_RULINGS {
                return Err(format!("more than {MAX_RULINGS} rulings"));
            }
            let parsed = s
                .iter()
                .enumerate()
                .map(|(n, r)| parse_one(r, &format!("superseded ruling {}", n + 1)))
                .collect::<Result<_, _>>()?;
            (parsed, Some(s.clone()))
        }
    };
    Ok(Rulings { generation, review_id, frame, rulings: out, raw, superseded, superseded_raw })
}

fn read_rulings(rulings: &Path) -> Result<Rulings, String> {
    let size = std::fs::metadata(rulings).map_err(|e| format!("cannot read {}: {e}", rulings.display()))?.len();
    if size > MAX_FILE {
        return Err(format!("{} is larger than {MAX_FILE} bytes", rulings.display()));
    }
    let text = std::fs::read_to_string(rulings).map_err(|e| format!("cannot read {}: {e}", rulings.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", rulings.display()))?;
    parse_rulings(&v).map_err(|e| format!("{}: {e}; nothing applied", rulings.display()))
}

/// What applying rulings did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Applied {
    /// Rulings that changed a token.
    pub applied: usize,
    /// Rulings the token already carried.
    pub unchanged: usize,
    pub skipped: usize,
    /// Items marked "wrong place shown" (nothing applied).
    pub wrong_place: usize,
    /// Rulings whose token is not found with the same candidates, or not
    /// uniquely after a rebuild, or whose page is missing.
    pub stale: usize,
    /// Rulings from another generation applied to a token that was unique on
    /// its page then and now.
    pub rebound: usize,
    pub pages: usize,
}

/// The class, text and ruling a token gets from an action.
fn outcome(a: &Action) -> Option<(&'static str, Option<String>, &'static str)> {
    match a {
        Action::Choose(k) if k == "nothing" => Some(("ruled", None, "choose")),
        Action::Choose(k) if k == "unreadable" => {
            Some(("ruled_unreadable", Some(crate::prompt::UNREADABLE.to_owned()), "choose"))
        }
        Action::Choose(k) => Some(("ruled", k.strip_prefix("t:").map(str::to_owned), "choose")),
        Action::Other(t) => Some(("ruled", Some(t.clone()), "other")),
        Action::Absent => Some(("ruled", None, "absent")),
        Action::Unreadable => Some(("ruled_unreadable", Some(crate::prompt::UNREADABLE.to_owned()), "unreadable")),
        Action::Skip | Action::WrongPlace => None,
    }
}

/// Set a token line's class and text, keeping what it was before the first
/// change.
fn set_token(t: &mut Value, class: &str, text: Option<&str>) {
    let before = t.get("class_before").cloned().unwrap_or_else(|| t.get("class").cloned().unwrap_or(Value::Null));
    t["class_before"] = before;
    if t.get("text_before").is_none() {
        t["text_before"] = t.get("text").cloned().unwrap_or(Value::Null);
    }
    t["class"] = json!(class);
    t["in_text"] = json!(text.is_some());
    t["text"] = json!(text);
}

/// Stage a page's changed token lines and text.
fn page_writes(refdir: &Path, page: &str, toks: &[Value], writes: &mut Vec<(PathBuf, Vec<u8>)>) {
    let mut lines = String::new();
    for t in toks {
        lines.push_str(&t.to_string());
        lines.push('\n');
    }
    writes.push((refdir.join(format!("{page}.tokens.jsonl")), lines.into_bytes()));
    let text = text_of(toks.iter().map(|t| {
        let in_text = t.get("in_text").and_then(Value::as_bool).unwrap_or(false);
        (
            t.get("line_start").and_then(Value::as_bool).unwrap_or(false),
            in_text.then(|| t.get("text").and_then(Value::as_str)).flatten(),
        )
    }));
    writes.push((refdir.join(format!("{page}.txt")), text.into_bytes()));
}

/// Merge `rulings.json` into the reference under `refdir`: a ruled token
/// gets class `ruled` (a text, or not in the text for "nothing" or "not
/// there") or `ruled_unreadable`, keeps its candidates, bucket and winner key
/// and records its class before; the changed pages' texts and the summary's
/// counts are rewritten, all staged and then renamed into place. Nothing is
/// written when the file fails its checks or nothing changes.
pub fn apply_rulings(refdir: &Path, rulings: &Path) -> Result<Applied, String> {
    let file = read_rulings(rulings)?;
    let current = load_generation(refdir)?;
    let same_generation = file.generation == current;
    let mut by_page: BTreeMap<&str, Vec<&Ruling>> = BTreeMap::new();
    for r in &file.rulings {
        by_page.entry(&r.page).or_default().push(r);
    }
    let mut out = Applied::default();
    let mut counts: HashMap<String, BTreeMap<&'static str, u64>> = HashMap::new();
    let mut writes: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    for (page, list) in &by_page {
        let Ok(mut toks) = load_tokens(refdir, page) else {
            out.stale += list.len();
            continue;
        };
        let mut changed = false;
        for r in list {
            if r.action == Action::Skip {
                out.skipped += 1;
                continue;
            }
            if r.action == Action::WrongPlace {
                out.wrong_place += 1;
                continue;
            }
            let Some(i) = ruled_token(&toks, r, same_generation) else {
                out.stale += 1;
                continue;
            };
            let Some((class, text, ruling)) = outcome(&r.action) else { continue };
            let t = &mut toks[i];
            let now = (
                t.get("class").and_then(Value::as_str),
                t.get("text").and_then(Value::as_str),
                t.get("ruling").and_then(Value::as_str),
            );
            if now == (Some(class), text.as_deref(), Some(ruling)) {
                out.unchanged += 1;
                continue;
            }
            set_token(t, class, text.as_deref());
            t["ruling"] = json!(ruling);
            out.applied += 1;
            out.rebound += usize::from(!same_generation);
            changed = true;
        }
        if changed {
            out.pages += 1;
            page_writes(refdir, page, &toks, &mut writes);
            counts.insert((*page).to_owned(), recount(&toks));
        }
    }
    if writes.is_empty() {
        return Ok(out);
    }
    writes.push((refdir.join("summary.tsv"), rewrite_summary(refdir, &counts)?.into_bytes()));
    commit(&writes)?;
    Ok(out)
}

/// The token a ruling is for: its signature found once on the page, with the
/// same candidates, and (from another generation) unique then and now.
fn ruled_token(toks: &[Value], r: &Ruling, same_generation: bool) -> Option<usize> {
    let found: Vec<usize> =
        (0..toks.len()).filter(|&i| toks[i].get("sig").and_then(Value::as_str) == Some(r.sig.as_str())).collect();
    let [i] = found[..] else { return None };
    let mut keys = cand_keys(&toks[i]);
    keys.sort();
    let sig_n = toks[i].get("sig_n").and_then(Value::as_u64).unwrap_or(0) as usize;
    (keys == r.cands && (same_generation || (r.sig_n == 1 && sig_n == 1))).then_some(i)
}

/// The answer a ruling gives, as a candidate key (`None`: skipped).
fn answer(a: &Action) -> Option<String> {
    match a {
        Action::Choose(k) => Some(k.clone()),
        Action::Other(t) => Some(format!("t:{t}")),
        Action::Absent => Some("nothing".into()),
        Action::Unreadable => Some("unreadable".into()),
        Action::Skip | Action::WrongPlace => None,
    }
}

/// The reference's parts of token `col`'s fragment group and its place in it
/// (the token alone when it is in none).
fn group_parts(toks: &[Value], g: &fragment::Groups, col: usize) -> (Vec<String>, usize) {
    match g.span(col) {
        Some(sp) => {
            let at = col - sp.start;
            (fragment::ref_parts(toks, sp), at)
        }
        None => (fragment::ref_parts(toks, col..col + 1), 0),
    }
}

/// One bucket's estimate.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BucketEstimate {
    pub population: usize,
    pub drawn: usize,
    pub right: usize,
    /// The ruling has other characters than the winner.
    pub wrong: usize,
    pub unreadable: usize,
    /// The ruling has the winner's characters, cut into tokens in other
    /// places ([`fragment::Verdict::Cut`]): neither right nor wrong, counted
    /// against the winner in the bound.
    pub cut: usize,
    pub skipped: usize,
    /// Marked "wrong place shown": not answered, not wrong.
    pub wrong_place: usize,
    /// Ruled before [`REASK_SCHEME`] on an item asked again ([`reopens`]): not
    /// answered.
    pub reanswer: usize,
    pub untouched: usize,
    pub stale: usize,
}

impl BucketEstimate {
    pub fn answered(&self) -> usize {
        self.right + self.wrong + self.unreadable + self.cut
    }

    /// Every drawn item answered.
    pub fn eligible(&self) -> bool {
        self.drawn > 0 && self.answered() == self.drawn
    }

    /// The lower bound on the right tokens in the bucket (everything not
    /// right counts against the winner), and whether it is exact (the whole
    /// bucket reviewed and answered).
    pub fn right_lower(&self) -> (usize, bool) {
        if self.eligible() && self.drawn == self.population {
            return (self.right, true);
        }
        (lower_bound(self.population, self.drawn, self.right), false)
    }

    /// The lower bound on the winner-was-right rate.
    pub fn rate_lower(&self) -> f64 {
        if self.population == 0 { 0.0 } else { self.right_lower().0 as f64 / self.population as f64 }
    }

    /// Whether `panel accept` may accept the bucket.
    pub fn acceptable(&self) -> bool {
        self.eligible() && self.rate_lower() >= ACCEPT_LOWER
    }

    /// Wrong tokens in the bucket: point estimate and upper bound.
    pub fn wrong_in_bucket(&self) -> (f64, usize) {
        if self.drawn == 0 {
            return (self.population as f64, self.population);
        }
        let bad = self.drawn - self.right;
        (self.population as f64 * bad as f64 / self.drawn as f64, self.population - self.right_lower().0)
    }
}

/// `panel estimate`'s result.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Estimate {
    pub review_id: String,
    pub seed: u64,
    pub buckets: BTreeMap<Bucket, BucketEstimate>,
    /// Rulings for tokens outside the frame (not counted).
    pub outside: usize,
}

/// `panel estimate`: the frame's buckets against the rulings (see the module
/// docs). Reads only.
pub fn estimate(refdir: &Path, rulings: &Path) -> Result<Estimate, String> {
    let file = read_rulings(rulings)?;
    let current = load_generation(refdir)?;
    if file.generation != current {
        return Err(format!(
            "the rulings are for reference generation {}, the reference is {}: estimates need the reference the sample was drawn from",
            &file.generation[..16],
            &current[..16]
        ));
    }
    let frame = file.frame.as_ref().ok_or("the rulings file has no sample frame (export it from the review page)")?;
    if frame.generation != current {
        return Err("the sample frame is of another reference generation".into());
    }
    if file.review_id.as_deref() != Some(frame.review_id().as_str()) {
        return Err("the sample frame does not match its review id".into());
    }
    let pages = all_tokens(refdir)?;
    let pops = populations(&pages)?;
    let page_ix: HashMap<&str, usize> = pages.iter().enumerate().map(|(i, (id, _))| (id.as_str(), i)).collect();
    let mut by_tok: HashMap<(&str, &str), &Ruling> = HashMap::new();
    for r in &file.rulings {
        by_tok.insert((r.page.as_str(), r.sig.as_str()), r);
    }
    let mut out = Estimate { review_id: frame.review_id(), seed: frame.seed, ..Estimate::default() };
    let mut in_frame: HashSet<(&str, &str)> = HashSet::new();
    let mut groups: HashMap<usize, fragment::Groups> = HashMap::new();
    for fb in &frame.buckets {
        let population = pops.get(&fb.bucket).map_or(0, Vec::len);
        if population != fb.population {
            return Err(format!(
                "bucket {}: the frame has {} tokens, the reference {population}: not the reference the sample was drawn from",
                fb.bucket.key(),
                fb.population
            ));
        }
        let mut e = BucketEstimate { population, drawn: fb.drawn.len(), ..BucketEstimate::default() };
        for (page, sig) in &fb.drawn {
            in_frame.insert((page.as_str(), sig.as_str()));
            let tok = page_ix.get(page.as_str()).and_then(|&p| {
                let toks = &pages[p].1;
                let found: Vec<usize> =
                    (0..toks.len()).filter(|&i| toks[i].get("sig").and_then(Value::as_str) == Some(sig)).collect();
                if let [i] = found[..] { Some((p, i)) } else { None }
            });
            let Some((p, col)) = tok.filter(|&(p, i)| stored_bucket(&pages[p].1[i]).ok().flatten() == Some(fb.bucket)) else {
                e.stale += 1;
                continue;
            };
            let toks = &pages[p].1;
            let tok = &toks[col];
            let Some(r) = by_tok.get(&(page.as_str(), sig.as_str())) else {
                e.untouched += 1;
                continue;
            };
            let mut keys = cand_keys(tok);
            keys.sort();
            if keys != r.cands {
                e.stale += 1;
                continue;
            }
            let g = groups.entry(p).or_insert_with(|| fragment::groups(toks));
            if r.scheme < REASK_SCHEME && reopens(fb.bucket, g.span(col).is_some()) {
                e.reanswer += 1;
                continue;
            }
            if r.action == Action::WrongPlace {
                e.wrong_place += 1;
                continue;
            }
            let Some(ans) = answer(&r.action) else {
                e.skipped += 1;
                continue;
            };
            let win = tok.get("win_key").and_then(Value::as_str).unwrap_or("");
            let (parts, at) = group_parts(toks, g, col);
            match fragment::verdict(&ans, win, &parts, at, r.whole.as_deref()) {
                fragment::Verdict::Unreadable => e.unreadable += 1,
                fragment::Verdict::Right => e.right += 1,
                fragment::Verdict::Wrong => e.wrong += 1,
                fragment::Verdict::Cut => e.cut += 1,
            }
        }
        out.buckets.insert(fb.bucket, e);
    }
    out.outside = file.rulings.iter().filter(|r| !in_frame.contains(&(r.page.as_str(), r.sig.as_str()))).count();
    Ok(out)
}

impl Estimate {
    /// The table `panel estimate` prints.
    pub fn table(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "review {} (seed {}). Bounds: exact one-sided 95 % hypergeometric (finite-population Clopper-Pearson) lower bound\n\
             on the winner-was-right rate; unreadable counts against the winner; wrong = other characters than the winner;\n\
             cut = the winner's characters cut into tokens in other places (neither right nor wrong, counted against the\n\
             winner); place = marked \"wrong place shown\" (a location fault: not answered, not wrong); re-ans. = answered on\n\
             an earlier page (scheme 1) for an item asked again since scheme {REASK_SCHEME}: not answered; untch. = no ruling,\n\
             which includes the items with no reliable location that the review page sets aside (it records no ruling for\n\
             them); a bucket with an\n\
             unanswered drawn item is not eligible and its bound counts every unanswered item as wrong; a bucket reviewed in\n\
             full shows its exact rate.\n\
             accept = eligible and lower bound >= {:.0} % (panel accept --bucket KEY)",
            self.review_id,
            self.seed,
            ACCEPT_LOWER * 100.0
        );
        let _ = writeln!(
            s,
            "  {:<24} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>6} {:>6} {:>9} {:>7}",
            "bucket",
            "popul.",
            "drawn",
            "answ.",
            "right",
            "wrong",
            "unrd.",
            "cut",
            "skip",
            "place",
            "re-ans.",
            "untch.",
            "stale",
            "lower%",
            "accept"
        );
        for (b, e) in self.buckets.iter().filter(|(b, _)| !b.is_audit()) {
            let (_, exact) = e.right_lower();
            let _ = writeln!(
                s,
                "  {:<24} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>6} {:>6} {:>9} {:>7}",
                b.key(),
                e.population,
                e.drawn,
                e.answered(),
                e.right,
                e.wrong,
                e.unreadable,
                e.cut,
                e.skipped,
                e.wrong_place,
                e.reanswer,
                e.untouched,
                e.stale,
                if e.drawn == 0 {
                    "-".to_owned()
                } else {
                    format!("{}{:.1}", if exact { "=" } else { "" }, e.rate_lower() * 100.0)
                },
                if e.acceptable() {
                    "yes"
                } else if e.eligible() {
                    "no"
                } else {
                    "not elig."
                }
            );
        }
        let _ = writeln!(
            s,
            "\nAudit of the truth classes: error rate in the sample, its one-sided 95 % upper bound, and the wrong truth\n\
             tokens that implies in the whole stratum (point estimate, upper bound):"
        );
        let _ = writeln!(
            s,
            "  {:<24} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>6} {:>6} {:>8} {:>8} {:>9} {:>8}",
            "stratum",
            "popul.",
            "drawn",
            "answ.",
            "wrong",
            "unrd.",
            "cut",
            "skip",
            "place",
            "re-ans.",
            "untch.",
            "stale",
            "err%",
            "upper%",
            "wrong est",
            "wrong <="
        );
        let (mut point, mut upper) = (0.0_f64, 0_usize);
        let mut all_eligible = true;
        for (b, e) in self.buckets.iter().filter(|(b, _)| b.is_audit()) {
            let (p, u) = e.wrong_in_bucket();
            point += p;
            upper += u;
            all_eligible &= e.eligible() || e.population == 0;
            let bad = e.drawn - e.right;
            let _ = writeln!(
                s,
                "  {:<24} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>6} {:>6} {:>8} {:>8} {:>9.0} {:>8}",
                b.key(),
                e.population,
                e.drawn,
                e.answered(),
                e.wrong,
                e.unreadable,
                e.cut,
                e.skipped,
                e.wrong_place,
                e.reanswer,
                e.untouched,
                e.stale,
                if e.drawn == 0 { "-".to_owned() } else { format!("{:.1}", bad as f64 * 100.0 / e.drawn as f64) },
                if e.population == 0 { "-".to_owned() } else { format!("{:.1}", (1.0 - e.rate_lower()) * 100.0) },
                p,
                u
            );
        }
        let _ = writeln!(
            s,
            "  wrong truth tokens in the whole reference: about {point:.0}, at most {upper} (a sum of the strata's separate 95 %\n\
             \x20 bounds){}",
            if all_eligible { "" } else { "; some strata have unanswered items, counted as wrong" }
        );
        let drawn: usize = self.buckets.values().map(|e| e.drawn).sum();
        let place: usize = self.buckets.values().map(|e| e.wrong_place).sum();
        let cut: usize = self.buckets.values().map(|e| e.cut).sum();
        let reanswer: usize = self.buckets.values().map(|e| e.reanswer).sum();
        let _ = writeln!(s, "location faults (\"wrong place shown\"): {place} of {drawn} drawn items");
        let _ =
            writeln!(s, "differs only in where the value is cut: {cut}; earlier answers to re-answer on this scheme: {reanswer}");
        let _ = writeln!(s, "rulings outside the frame (not counted): {}", self.outside);
        s
    }
}

/// One bucket's line of [`ReaderAgreement`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AgreeTally {
    /// Answered dispute items.
    pub answered: usize,
    /// Per reader ([`crate::report::READERS`]): items where its reading at
    /// the token equals the ruling, and items it has a reading at the token.
    pub readers: [(usize, usize); crate::consensus::N],
    /// The ruling is the consensus's winner.
    pub winner: usize,
    /// The ruling has the winner's characters, cut in other places
    /// ([`fragment::Verdict::Cut`]).
    pub cut: usize,
    /// The ruling is no reader's reading.
    pub no_reader: usize,
}

impl AgreeTally {
    fn add(&mut self, o: &Self) {
        self.answered += o.answered;
        self.winner += o.winner;
        self.cut += o.cut;
        self.no_reader += o.no_reader;
        for (a, b) in self.readers.iter_mut().zip(&o.readers) {
            a.0 += b.0;
            a.1 += b.1;
        }
    }
}

/// `panel rulings-report`: per reader, how often its reading at a token
/// equals the owner's ruling, over the answered dispute items (aggregates
/// only).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReaderAgreement {
    pub buckets: BTreeMap<Bucket, AgreeTally>,
    /// Rulings left out: skipped, wrong place shown, audit items, stale,
    /// made before [`REASK_SCHEME`] on an item asked again ([`reopens`]).
    pub not_answers: usize,
    pub audit: usize,
    pub stale: usize,
    pub reanswer: usize,
    /// Per dispute bucket, the answers made before [`REASK_SCHEME`]: those that do
    /// not give the winner (unreadable aside), and of those the ones that
    /// differ from it only in where the value is cut.
    pub earlier: BTreeMap<Bucket, (usize, usize)>,
}

/// [`ReaderAgreement`] of a rulings file against the reference under
/// `refdir`. A ruling applies to its token as in `apply-rulings` (the same
/// signature and candidates). Reads only.
pub fn rulings_report(refdir: &Path, rulings: &Path) -> Result<ReaderAgreement, String> {
    let file = read_rulings(rulings)?;
    let same = file.generation == load_generation(refdir)?;
    let pages = all_tokens(refdir)?;
    let page_ix: HashMap<&str, usize> = pages.iter().enumerate().map(|(i, (id, _))| (id.as_str(), i)).collect();
    let mut groups: HashMap<usize, fragment::Groups> = HashMap::new();
    let mut out = ReaderAgreement::default();
    for r in &file.rulings {
        let Some(p) = page_ix.get(r.page.as_str()).copied() else {
            out.stale += 1;
            continue;
        };
        let toks = &pages[p].1;
        let Some(i) = ruled_token(toks, r, same) else {
            out.stale += 1;
            continue;
        };
        let t = &toks[i];
        let Some(b) = stored_bucket(t)? else {
            out.stale += 1;
            continue;
        };
        if b.is_audit() {
            out.audit += 1;
            continue;
        }
        let g = groups.entry(p).or_insert_with(|| fragment::groups(toks));
        let win = t.get("win_key").and_then(Value::as_str).unwrap_or("");
        let (parts, at) = group_parts(toks, g, i);
        let verdict = answer(&r.action).map(|ans| fragment::verdict(&ans, win, &parts, at, r.whole.as_deref()));
        if r.scheme < REASK_SCHEME
            && let Some(v) = verdict
        {
            let x = out.earlier.entry(b).or_default();
            x.0 += usize::from(matches!(v, fragment::Verdict::Wrong | fragment::Verdict::Cut));
            x.1 += usize::from(v == fragment::Verdict::Cut);
        }
        if r.scheme < REASK_SCHEME && reopens(b, g.span(i).is_some()) {
            out.reanswer += 1;
            continue;
        }
        let Some(ans) = answer(&r.action) else {
            out.not_answers += 1;
            continue;
        };
        let e = out.buckets.entry(b).or_default();
        e.answered += 1;
        e.winner += usize::from(win == ans.as_str());
        e.cut += usize::from(verdict == Some(fragment::Verdict::Cut));
        let cands = t.get("cands").and_then(Value::as_array).cloned().unwrap_or_default();
        e.no_reader += usize::from(!cands.iter().any(|c| cand_key(c) == ans));
        for (k, name) in crate::report::READERS.iter().enumerate() {
            let read = cands.iter().find(|c| {
                c.get("readers").and_then(Value::as_array).is_some_and(|rs| rs.iter().any(|x| x.as_str() == Some(name)))
            });
            if let Some(c) = read {
                e.readers[k].1 += 1;
                e.readers[k].0 += usize::from(cand_key(c) == ans);
            }
        }
    }
    Ok(out)
}

impl ReaderAgreement {
    /// The table `panel rulings-report` prints: counts and shares only.
    pub fn table(&self) -> String {
        let cell =
            |a: usize, b: usize| if b == 0 { "-".to_owned() } else { format!("{a}/{b} {:.0}%", a as f64 * 100.0 / b as f64) };
        let mut all = AgreeTally::default();
        for e in self.buckets.values() {
            all.add(e);
        }
        let cols: Vec<(&str, &AgreeTally)> =
            std::iter::once(("all", &all)).chain(self.buckets.iter().map(|(b, e)| (b.key(), e))).collect();
        let mut s = String::new();
        let _ = writeln!(
            s,
            "Readers against the owner's rulings: {} answered dispute items (left out: {} skipped or wrong place shown, {} audit, \
             {} stale, {} answered on an earlier page for an item asked again: to re-answer).\n\
             Per reader: its reading at the token equals the ruling / the items it has a reading at the token.",
            all.answered, self.not_answers, self.audit, self.stale, self.reanswer
        );
        let width = 15;
        let _ = write!(s, "  {:<18}", "reader");
        for (k, _) in &cols {
            let _ = write!(s, " {k:>width$}");
        }
        s.push('\n');
        for (r, name) in crate::report::READERS.iter().enumerate() {
            let _ = write!(s, "  {name:<18}");
            for (_, e) in &cols {
                let _ = write!(s, " {:>width$}", cell(e.readers[r].0, e.readers[r].1));
            }
            s.push('\n');
        }
        let _ = write!(s, "  {:<18}", "panel winner");
        for (_, e) in &cols {
            let _ = write!(s, " {:>width$}", cell(e.winner, e.answered));
        }
        s.push('\n');
        let _ = write!(s, "  {:<18}", "cut only");
        for (_, e) in &cols {
            let _ = write!(s, " {:>width$}", cell(e.cut, e.answered));
        }
        s.push('\n');
        let _ = write!(s, "  {:<18}", "matched no reader");
        for (_, e) in &cols {
            let _ = write!(s, " {:>width$}", cell(e.no_reader, e.answered));
        }
        s.push('\n');
        let _ = writeln!(
            s,
            "cut only: the ruling has the winner's characters, cut into tokens in other places (the joined readings are equal).\n\
             Answers made on an earlier page (scheme 1), the items asked again included: not the winner (unreadable aside) /\n\
             of those, differing from it only in where the value is cut."
        );
        for (b, (wrong, cut)) in &self.earlier {
            let _ = writeln!(s, "  {:<18} {wrong:>6} {cut:>6}", b.key());
        }
        s
    }
}

/// What `panel accept` did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Accepted {
    pub tokens: usize,
    /// Tokens of the bucket already ruled (kept).
    pub ruled: usize,
    pub pages: usize,
}

/// `panel accept --bucket KEY`: every unruled token of a dispute bucket gets
/// class `accepted_by_sample`, only when the rulings' estimate makes the
/// bucket acceptable (see the module docs).
pub fn accept(refdir: &Path, rulings: &Path, key: &str) -> Result<Accepted, String> {
    let b = Bucket::from_key(key).ok_or_else(|| format!("unknown bucket {key:?}"))?;
    if b.is_audit() {
        return Err("an audit stratum holds truth tokens already: nothing to accept".into());
    }
    let est = estimate(refdir, rulings)?;
    let e = est.buckets.get(&b).ok_or("the bucket is not in the sample frame")?;
    if !e.eligible() {
        return Err(format!(
            "bucket {key}: {} of {} drawn items answered; every drawn item must be answered",
            e.answered(),
            e.drawn
        ));
    }
    if !e.acceptable() {
        return Err(format!("bucket {key}: lower bound {:.1} % is below {:.0} %", e.rate_lower() * 100.0, ACCEPT_LOWER * 100.0));
    }
    let mut out = Accepted::default();
    let mut writes: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    let mut counts: HashMap<String, BTreeMap<&'static str, u64>> = HashMap::new();
    for (page, mut toks) in all_tokens(refdir)? {
        let mut changed = false;
        for t in &mut toks {
            if stored_bucket(t)? != Some(b) {
                continue;
            }
            let class = t.get("class").and_then(Value::as_str).unwrap_or("");
            if class.starts_with("ruled") || class == "accepted_by_sample" {
                out.ruled += usize::from(class.starts_with("ruled"));
                continue;
            }
            let win = t.get("win_key").and_then(Value::as_str).ok_or("a token has no stored winner")?.to_owned();
            let text = match win.as_str() {
                "nothing" => None,
                "unreadable" => Some(crate::prompt::UNREADABLE.to_owned()),
                w => Some(w.strip_prefix("t:").unwrap_or(w).to_owned()),
            };
            set_token(t, "accepted_by_sample", text.as_deref());
            t["accepted"] = json!({"review_id": est.review_id, "bucket": key});
            out.tokens += 1;
            changed = true;
        }
        if changed {
            out.pages += 1;
            page_writes(refdir, &page, &toks, &mut writes);
            counts.insert(page.clone(), recount(&toks));
        }
    }
    if writes.is_empty() {
        return Ok(out);
    }
    writes.push((refdir.join("summary.tsv"), rewrite_summary(refdir, &counts)?.into_bytes()));
    commit(&writes)?;
    Ok(out)
}

/// Stage every file, then rename them all into place; on a staging error
/// nothing is renamed.
fn commit(writes: &[(PathBuf, Vec<u8>)]) -> Result<(), String> {
    let mut staged: Vec<(PathBuf, &Path)> = Vec::with_capacity(writes.len());
    for (path, bytes) in writes {
        match stage_private(path, bytes) {
            Ok(tmp) => staged.push((tmp, path)),
            Err(e) => {
                for (tmp, _) in &staged {
                    let _ = std::fs::remove_file(tmp);
                }
                return Err(e);
            }
        }
    }
    for (k, (tmp, path)) in staged.iter().enumerate() {
        if let Err(e) = std::fs::rename(tmp, path) {
            for (tmp, _) in &staged[k..] {
                let _ = std::fs::remove_file(tmp);
            }
            return Err(format!("cannot write {}: {e} ({k} of {} files already replaced)", path.display(), staged.len()));
        }
    }
    Ok(())
}

/// The summary's per-page count columns.
pub const RECOUNTED: [&str; 15] = [
    "tokens",
    "settled",
    "probable",
    "count",
    "disputed",
    "boundary",
    "single",
    "filler",
    "ruled",
    "accepted",
    "digits_settled",
    "digits_probable",
    "digits_count",
    "digits_disputed",
    "digits_boundary",
];

/// Class counts of a page's token lines, keyed by the summary's columns.
pub fn recount(toks: &[Value]) -> BTreeMap<&'static str, u64> {
    let mut c: BTreeMap<&'static str, u64> = BTreeMap::new();
    for t in toks {
        let class = t.get("class").and_then(Value::as_str).unwrap_or("");
        let digits = t.get("kind").and_then(Value::as_str) == Some("digits");
        let col = match class {
            "ruled" | "ruled_unreadable" => Some("ruled"),
            "accepted_by_sample" => Some("accepted"),
            c => RECOUNTED[1..8].iter().copied().find(|x| *x == c),
        };
        if let Some(col) = col {
            *c.entry(col).or_default() += 1;
            if digits && let Some(d) = RECOUNTED[10..].iter().copied().find(|x| x.strip_prefix("digits_") == Some(col)) {
                *c.entry(d).or_default() += 1;
            }
        }
        if t.get("in_text").and_then(Value::as_bool).unwrap_or(false) {
            *c.entry("tokens").or_default() += 1;
        }
    }
    c
}

fn rewrite_summary(refdir: &Path, counts: &HashMap<String, BTreeMap<&'static str, u64>>) -> Result<String, String> {
    let path = refdir.join("summary.tsv");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
    let mut out = header.join("\t");
    out.push('\n');
    for l in lines.filter(|l| !l.is_empty()) {
        let mut cells: Vec<String> = l.split('\t').map(str::to_owned).collect();
        if let Some(c) = cells.first().and_then(|id| counts.get(id)) {
            for (i, h) in header.iter().enumerate() {
                if RECOUNTED.contains(h) && i < cells.len() {
                    cells[i] = c.get(h).copied().unwrap_or(0).to_string();
                }
            }
        }
        let _ = writeln!(out, "{}", cells.join("\t"));
    }
    Ok(out)
}

mod context;
pub mod fragment;
pub mod locate;
pub mod table;

#[cfg(test)]
mod tests;
