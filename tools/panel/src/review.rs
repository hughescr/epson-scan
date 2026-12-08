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
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::consensus::{Class, Kind, Token, text_of};
use crate::digits;
use crate::manifest::Page;
use crate::reference::{is_presence, load_generation, load_summary, load_tokens, par_map, token_text, val_key};
use crate::store::{stage_private, write_private};
use crate::upright;

const TEMPLATE: &str = include_str!("review.html");

/// The rulings file format.
pub const FORMAT: &str = "panel-rulings/3";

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
}

impl Default for ReviewOptions {
    fn default() -> Self {
        Self { sample: 50, amounts: 200, counts: 150, audit: 150, audit_other: 100, seed: 1, full: false }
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

/// The reference text of the line range `r` of `tokens`.
fn line_text(tokens: &[Value], r: std::ops::Range<usize>) -> String {
    text_of(r.map(|i| {
        let t = &tokens[i];
        let in_text = t.get("in_text").and_then(Value::as_bool).unwrap_or(false);
        (false, in_text.then(|| t.get("text").and_then(Value::as_str).unwrap_or("")))
    }))
    .trim_end()
    .to_owned()
}

/// The context of token `col`: the line before, its reference line split
/// around it, and the line after.
fn context(tokens: &[Value], col: usize) -> (String, String, String, String, String) {
    let starts = |t: &Value| t.get("line_start").and_then(Value::as_bool).unwrap_or(false);
    let line_start = |mut a: usize| {
        while a > 0 && !starts(&tokens[a]) {
            a -= 1;
        }
        a
    };
    let line_end = |mut b: usize| {
        while b < tokens.len() && !starts(&tokens[b]) {
            b += 1;
        }
        b
    };
    let a = line_start(col);
    let b = line_end(col + 1);
    let prev = if a == 0 { String::new() } else { line_text(tokens, line_start(a - 1)..a) };
    let next = if b >= tokens.len() { String::new() } else { line_text(tokens, b..line_end(b + 1)) };
    let before = line_text(tokens, a..col);
    let after = line_text(tokens, col + 1..b);
    (
        prev,
        if before.is_empty() { String::new() } else { format!("{before} ") },
        token_display(&tokens[col]).unwrap_or_default(),
        if after.is_empty() { String::new() } else { format!(" {after}") },
        next,
    )
}

fn rect_of(v: &Value) -> Option<[f64; 4]> {
    let a = v.as_array()?;
    Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?, a.get(3)?.as_f64()?])
}

/// How an item's place on the page is shown.
#[derive(Debug, Clone, PartialEq)]
pub struct Crop {
    /// The part of the page shown (page pixels).
    pub rect: PixelRect,
    /// Precise: the token's own word box (page pixels), outlined.
    pub mark: Option<[f64; 4]>,
    /// Approximate: the region its neighbours put it in (page pixels),
    /// shaded.
    pub shade: Vec<[f64; 4]>,
    /// 0 precise, 1 approximate, 2 whole page.
    pub how: usize,
}

impl Crop {
    /// What the page says under the crop.
    pub fn note(&self) -> &'static str {
        match self.how {
            0 => "precise: the outlined word is the token (its own word on the page, confirmed by the words next to it)",
            1 => {
                "approximate: no precise box for this token; the shaded part is where the precisely located words next to it in its line put it"
            }
            _ => "location unknown: the whole page (find the line from the reference text below)",
        }
    }
}

/// The crop for a token line: its stored crop rectangle (the full width of
/// its row and two text lines above and below, [`crate::reference::context_crop`])
/// with its word outlined when precise, its region shaded when approximate,
/// else the whole page. Clamped to the page (`w` x `h`).
pub fn crop_for(t: &Value, w: u32, h: u32) -> Crop {
    let (wf, hf) = (f64::from(w), f64::from(h));
    let clip = |r: [f64; 4]| {
        let x0 = r[0].clamp(0.0, wf - 1.0).floor();
        let y0 = r[1].clamp(0.0, hf - 1.0).floor();
        let x1 = (r[0] + r[2]).clamp(x0 + 1.0, wf).ceil();
        let y1 = (r[1] + r[3]).clamp(y0 + 1.0, hf).ceil();
        PixelRect { x: x0 as u32, y: y0 as u32, width: (x1 - x0) as u32, height: (y1 - y0) as u32 }
    };
    let whole = Crop { rect: clip([0.0, 0.0, wf, hf]), mark: None, shade: Vec::new(), how: 2 };
    let crop = t.get("crop").and_then(rect_of);
    let region: Vec<[f64; 4]> =
        t.get("region").and_then(Value::as_array).map(|a| a.iter().filter_map(rect_of).collect()).unwrap_or_default();
    match (t.get("loc").and_then(Value::as_str), crop, t.get("box").and_then(rect_of)) {
        (Some("precise"), Some(c), Some(word)) => Crop { rect: clip(c), mark: Some(word), shade: Vec::new(), how: 0 },
        (Some("approx"), Some(c), _) if !region.is_empty() => Crop { rect: clip(c), mark: None, shade: region, how: 1 },
        _ => whole,
    }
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

/// One page's items (with their place in the review order), its crops (id,
/// image), how its items were located (precise, approximate, whole page),
/// and how many precise ones are of a repeated text.
type PageOut = Result<(Vec<(usize, Value)>, Vec<(String, Value)>, [usize; 3], usize), String>;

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
    /// Items by how they were located.
    pub exact: usize,
    pub approx: usize,
    pub whole: usize,
    /// Precise items whose text occurs more than once on its page.
    pub exact_repeated: usize,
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

/// Where a page's image is and its resolution (dots per inch).
pub type ImageOf<'a> = &'a (dyn Fn(&str) -> Option<(PathBuf, f64)> + Sync);

/// The items of `picks` with their crops, drawn at `scaling`.
fn items_of(
    picks: &[Pick],
    pages: &[(String, Vec<usize>)],
    tokens: &HashMap<&str, &Vec<Value>>,
    image_of: ImageOf<'_>,
    scaling: Scaling,
) -> Vec<PageOut> {
    par_map(pages, |(id, idx), _| {
        let toks = tokens[id.as_str()];
        let found = image_of(id);
        let dpi = found.as_ref().map_or(300.0, |(_, d)| *d);
        let img = found.and_then(|(p, _)| std::fs::read(p).ok()).and_then(|b| DecodedImage::decode(&b).ok());
        let mut items = Vec::new();
        let mut images: Vec<(String, Value)> = Vec::new();
        let mut seen: HashMap<(u32, u32, u32, u32), (String, f64)> = HashMap::new();
        let mut how = [0_usize; 3];
        let mut repeated = 0;
        for &i in idx {
            let p = &picks[i];
            let t = &toks[p.col];
            let (prev, before, token, after, next) = context(toks, p.col);
            let (mut img_id, mut mark, mut shade) = (Value::Null, Value::Null, Value::Null);
            let where_;
            if let Some(img) = &img {
                let c = crop_for(t, img.width(), img.height());
                how[c.how] += 1;
                repeated += usize::from(c.how == 0 && t.get("repeated").and_then(Value::as_bool).unwrap_or(false));
                let key = (c.rect.x, c.rect.y, c.rect.width, c.rect.height);
                let (iid, scale) = if let Some(k) = seen.get(&key) {
                    k.clone()
                } else {
                    let scale = crop_scale(c.rect.width, c.rect.height, dpi, c.how == 2, scaling);
                    let (src, w, h) = crop_jpeg(img, c.rect, scale, scaling.quality)?;
                    let k = format!("{}/{}", t.get("sig").and_then(Value::as_str).unwrap_or(""), seen.len());
                    images.push((k.clone(), json!({"src": src, "w": w, "h": h})));
                    seen.insert(key, (k.clone(), scale));
                    (k, scale)
                };
                // Overlays in the drawn crop's pixels.
                let at = |r: &[f64; 4]| {
                    [
                        ((r[0] - f64::from(c.rect.x)) * scale).round(),
                        ((r[1] - f64::from(c.rect.y)) * scale).round(),
                        (r[2] * scale).round().max(1.0),
                        (r[3] * scale).round().max(1.0),
                    ]
                };
                img_id = json!(iid);
                if let Some(m) = &c.mark {
                    mark = json!(at(m));
                }
                if !c.shade.is_empty() {
                    shade = json!(c.shade.iter().map(at).collect::<Vec<_>>());
                }
                where_ = json!(c.note());
            } else {
                how[2] += 1;
                where_ = json!("the page image could not be read: no crop");
            }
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
            items.push((
                i,
                json!({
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
                    "mark": mark,
                    "shade": shade,
                    "where": where_,
                    "context_prev": prev,
                    "context_before": before,
                    "context_token": token,
                    "context_after": after,
                    "context_next": next,
                    "cands": cands,
                    "count_note": count_note,
                }),
            ));
        }
        Ok((items, images, how, repeated))
    })
}

/// Build the page from the reference under `refdir`; `image_of` gives each
/// page's image (the one its token boxes refer to) and its resolution. The
/// crops are drawn at the first of [`SCALINGS`] that keeps the page under
/// [`PAGE_BUDGET`] (the last if none does).
pub fn build(refdir: &Path, image_of: ImageOf<'_>, opts: &ReviewOptions) -> Result<Built, String> {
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
        "Each crop shows the token's whole row and two text lines above and below. Precise: the outlined word is the token, located on its own word and confirmed by the words next to it. Approximate: the shaded part is where its precisely located neighbours put it. Unknown: the whole page. If the crop shows another place than the reference text describes, press l (wrong place shown): it is counted as a location fault, not as an answer.".to_owned(),
    );
    // Crops, page by page on all cores, at the first scaling that fits.
    for (n, scaling) in SCALINGS.iter().enumerate() {
        let made = items_of(&picks, &pages, &tokens, image_of, *scaling);
        let (mut how, mut repeated) = ([0_usize; 3], 0);
        let mut flat: Vec<(usize, Value)> = Vec::with_capacity(picks.len());
        let mut images = serde_json::Map::new();
        for m in made {
            let (items, imgs, h, r) = m?;
            for k in 0..3 {
                how[k] += h[k];
            }
            repeated += r;
            flat.extend(items);
            images.extend(imgs);
        }
        flat.sort_by_key(|(i, _)| *i);
        let items: Vec<Value> = flat.into_iter().map(|(_, v)| v).collect();
        let mut notes = notes.clone();
        if how[1] + how[2] > 0 {
            notes.push(format!(
                "{} items have no precise word box: {} approximate (a shaded region), {} the whole page.",
                how[1] + how[2],
                how[1],
                how[2]
            ));
        }
        let data = json!({
            "generation": generation,
            "review_id": review_id,
            "format": FORMAT,
            "frame": frame.to_json(),
            "workload": {
                "seconds_per_item": SECONDS_PER_ITEM,
                "seed": opts.seed,
                "buckets": out.buckets.iter().map(|(k, e, s, p)| json!({"label": k.label(), "audit": k.is_audit(), "exist": e, "shown": s, "pages": p, "ci": sample_power(*s, *e)})).collect::<Vec<_>>(),
                "notes": notes,
            },
            "pages": out.pages,
            "items": items,
            "images": images,
        });
        out.html = render(&data);
        out.items = items.len();
        [out.exact, out.approx, out.whole] = how;
        out.exact_repeated = repeated;
        out.scaling = Some(*scaling);
        if out.html.len() <= PAGE_BUDGET || n + 1 == SCALINGS.len() {
            break;
        }
    }
    out.frame = Some(frame);
    Ok(out)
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

/// Write the page owner-only, and its frame next to it.
pub fn write(path: &Path, built: &Built) -> Result<(), String> {
    write_private(path, built.html.as_bytes())?;
    if let Some(f) = &built.frame {
        write_private(&path.with_file_name("frame.json"), f.to_json().to_string().as_bytes())?;
    }
    Ok(())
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
}

/// A checked rulings file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rulings {
    pub generation: String,
    pub review_id: Option<String>,
    pub frame: Option<Frame>,
    pub rulings: Vec<Ruling>,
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

/// Check a rulings file's JSON in full (see the module docs).
pub fn parse_rulings(v: &Value) -> Result<Rulings, String> {
    let top = v.as_object().ok_or("the rulings file is not a JSON object")?;
    only_keys(top, &["format", "generation", "review_id", "frame", "rulings"], "the rulings file")?;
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
    let mut seen: HashMap<(String, String), usize> = HashMap::new();
    for (n, r) in list.iter().enumerate() {
        let what = format!("ruling {}", n + 1);
        let o = r.as_object().ok_or_else(|| format!("{what} is not an object"))?;
        only_keys(o, &["page", "sig", "sig_n", "cands", "action", "choice", "text", "bucket"], &what)?;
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
        let cands_v =
            o.get("cands").and_then(Value::as_array).ok_or_else(|| format!("{what}: cands is missing or not a list"))?;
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
        let ruling = Ruling { page: page.to_owned(), sig, sig_n, cands, action };
        match seen.get(&(ruling.page.clone(), ruling.sig.clone())) {
            Some(&k) if out[k] == ruling => {}
            Some(_) => return Err(format!("{what}: another ruling for the same token says otherwise")),
            None => {
                seen.insert((ruling.page.clone(), ruling.sig.clone()), out.len());
                out.push(ruling);
            }
        }
    }
    Ok(Rulings { generation, review_id, frame, rulings: out })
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

/// One bucket's estimate.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BucketEstimate {
    pub population: usize,
    pub drawn: usize,
    pub right: usize,
    pub wrong: usize,
    pub unreadable: usize,
    pub skipped: usize,
    /// Marked "wrong place shown": not answered, not wrong.
    pub wrong_place: usize,
    pub untouched: usize,
    pub stale: usize,
}

impl BucketEstimate {
    pub fn answered(&self) -> usize {
        self.right + self.wrong + self.unreadable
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
                let found: Vec<&Value> = toks.iter().filter(|t| t.get("sig").and_then(Value::as_str) == Some(sig)).collect();
                if let [t] = found[..] { Some(t) } else { None }
            });
            let Some(tok) = tok.filter(|t| stored_bucket(t).ok().flatten() == Some(fb.bucket)) else {
                e.stale += 1;
                continue;
            };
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
            if r.action == Action::WrongPlace {
                e.wrong_place += 1;
                continue;
            }
            let Some(ans) = answer(&r.action) else {
                e.skipped += 1;
                continue;
            };
            let win = tok.get("win_key").and_then(Value::as_str);
            if ans == "unreadable" && win != Some("unreadable") {
                e.unreadable += 1;
            } else if Some(ans.as_str()) == win {
                e.right += 1;
            } else {
                e.wrong += 1;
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
             on the winner-was-right rate; unreadable counts against the winner; place = marked \"wrong place shown\" (a\n\
             location fault: not answered, not wrong); a bucket with an unanswered drawn item is not eligible and its bound\n\
             counts every unanswered item as wrong; a bucket reviewed in full shows its exact rate.\n\
             accept = eligible and lower bound >= {:.0} % (panel accept --bucket KEY)",
            self.review_id,
            self.seed,
            ACCEPT_LOWER * 100.0
        );
        let _ = writeln!(
            s,
            "  {:<24} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>9} {:>7}",
            "bucket",
            "popul.",
            "drawn",
            "answ.",
            "right",
            "wrong",
            "unrd.",
            "skip",
            "place",
            "untch.",
            "stale",
            "lower%",
            "accept"
        );
        for (b, e) in self.buckets.iter().filter(|(b, _)| !b.is_audit()) {
            let (_, exact) = e.right_lower();
            let _ = writeln!(
                s,
                "  {:<24} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>9} {:>7}",
                b.key(),
                e.population,
                e.drawn,
                e.answered(),
                e.right,
                e.wrong,
                e.unreadable,
                e.skipped,
                e.wrong_place,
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
            "  {:<24} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>8} {:>8} {:>9} {:>8}",
            "stratum",
            "popul.",
            "drawn",
            "answ.",
            "wrong",
            "unrd.",
            "skip",
            "place",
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
                "  {:<24} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>8} {:>8} {:>9.0} {:>8}",
                b.key(),
                e.population,
                e.drawn,
                e.answered(),
                e.wrong,
                e.unreadable,
                e.skipped,
                e.wrong_place,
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
        let _ = writeln!(s, "location faults (\"wrong place shown\"): {place} of {drawn} drawn items");
        let _ = writeln!(s, "rulings outside the frame (not counted): {}", self.outside);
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

#[cfg(test)]
mod tests;
