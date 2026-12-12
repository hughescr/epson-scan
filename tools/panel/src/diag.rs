//! `panel diag`: where the correction pipeline's gain is lost, as counts.
//!
//! The pipeline's own correction is replayed offline on what a real run saw:
//! Apple Vision's words (read again here, upright, as `scand process` reads
//! them), the readers' raw readings as `scand process --dump-readings` wrote
//! them, and scand's own [`prepare_page`] and [`correct_with_layout`] (the
//! votes), with [`decide_word`] for each word's decision. Nothing is
//! re-decided here: a word's decision, its readers' votes and the reasons are
//! the pipeline's. The replay is checked against the run's own `--expected`
//! JSON (the same words) and against [`prepare_page`]'s summary.
//!
//! Each reader's reading, Vision's words, the pipeline's final words and the
//! recorded runs are placed on the reference with [`score::page_detail`] (the
//! placement `panel score` uses), so every reference token has a verdict per
//! reader and the pipeline. Counts are by the reference token's kind: digits
//! (digits and no letter), word (a letter), punct.
//!
//! Questions answered (keys of the output, `q1/` to `q6/`):
//!
//! 1. words disputed (Vision kept): who the reference agrees with;
//! 2. words replaced: whether the replacement or Vision's word was right;
//! 3. Vision's wrong and missed tokens: whether a reader had the reference's
//!    reading, and why the pipeline did not use it ([`cause`]);
//! 4. upper bounds by simulation on the recorded data;
//! 5. the form of Vision's digit errors ([`classify_digit_error`]);
//! 6. the words `--recover-missed` added, against the reference.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::ops::Range;
use std::path::Path;

use scand::correct::{self, Aligner, Class, Decision, Outcome, Vote, WordVote};
use scand::layout;
use scand::orient;
use scand::pipeline::{self, Applied, PreparedPage, ReadOutcome, ReaderInfo, decide_word};
use scand::reader::sanitise::sanitise;
use scand::reader::{ReadError, Scope};
use scand::vision;
use serde_json::Value;

mod design;
mod free;
mod missed;

use crate::consensus::Kind;
use crate::reading::{Reading, Tok, nfc, split_fill};
use crate::score::{RefTok, Role, Score, Seen, Verdict, page_detail, ref_tok_of_json, verdict};

/// The readers' labels in scand's summary.
const PADDLE: &str = "engine:paddle";
const OVIS: &str = "engine:ovis";

// ---- counts --------------------------------------------------------------------------

/// Counts by key, per token kind (digits, word, punct).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Tally(pub BTreeMap<String, [u64; 3]>);

impl Tally {
    pub fn add(&mut self, key: impl Into<String>, kind: Kind, n: u64) {
        self.0.entry(key.into()).or_default()[kind.index()] += n;
    }

    pub fn merge(&mut self, other: Self) {
        for (k, v) in other.0 {
            let e = self.0.entry(k).or_default();
            for i in 0..3 {
                e[i] += v[i];
            }
        }
    }

    /// The score's counts under `name/` (truth, correct, wrong, missed per kind).
    pub fn score(&mut self, name: &str, s: &Score) {
        for (what, v) in [("truth", s.truth), ("correct", s.correct), ("wrong", s.wrong), ("missed", s.missed)] {
            let e = self.0.entry(format!("{name}/{what}")).or_default();
            for i in 0..3 {
                e[i] += v[i];
            }
        }
    }

    /// `key<TAB>digits<TAB>word<TAB>punct`, one line per key.
    pub fn table(&self) -> String {
        let mut s = String::new();
        for (k, v) in &self.0 {
            let _ = writeln!(s, "{k}\t{}\t{}\t{}", v[0], v[1], v[2]);
        }
        s
    }
}

// ---- what a reader had at a word -------------------------------------------------------

/// What one reader did about one Vision word, from the reader's reading and the
/// correction's votes on the word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RState {
    /// The reader's call gave no usable reading (failed, cut off, unusable).
    NoReading,
    /// The reading was dropped by the 30 % guardrail.
    Discarded,
    /// Kept re-ordered (class B: confirms and disputes only); `voted_ref`:
    /// its vote on the word is the reference's text.
    ClassB { voted_ref: bool },
    /// Class A, no vote on the word (it is outside the reading's span).
    NoVote,
    /// Class A, voted "same as Vision".
    Same,
    /// Class A, voted "nothing here".
    Missing,
    /// Class A, voted a text that is not the reference's.
    Other,
    /// Class A, voted the reference's text.
    Ref,
}

impl RState {
    pub fn name(self) -> &'static str {
        match self {
            Self::NoReading => "no reading (call failed or cut off)",
            Self::Discarded => "reading discarded (30% rule)",
            Self::ClassB { voted_ref: true } => "re-ordered (class B), voted the reference text",
            Self::ClassB { voted_ref: false } => "re-ordered (class B), voted otherwise",
            Self::NoVote => "class A, no vote on the word",
            Self::Same => "class A, voted same as Vision",
            Self::Missing => "class A, voted nothing here",
            Self::Other => "class A, voted another text",
            Self::Ref => "class A, voted the reference text",
        }
    }
}

/// The reader named by a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Who {
    Paddle,
    Ovis,
}

impl Who {
    fn label(self) -> &'static str {
        match self {
            Self::Paddle => PADDLE,
            Self::Ovis => OVIS,
        }
    }
}

/// Which readers hold the reference's reading at a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Holders {
    pub ovis: bool,
    pub paddle: bool,
}

impl Holders {
    pub fn name(self) -> &'static str {
        match (self.ovis, self.paddle) {
            (true, true) => "both",
            (true, false) => "ovis only",
            (false, true) => "paddle only",
            (false, false) => "neither",
        }
    }
}

/// How the pipeline treated a word, for the reason of a loss.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum How {
    Keep,
    Replace,
    Held,
    /// A replacement held back as not similar to Vision's word (disputed).
    Dissimilar,
    /// A count dispute.
    Count,
    /// A dispute the correction made.
    Dispute,
    /// The correction decided a replacement and the class rule or the moved /
    /// beside-insertion rule made it a dispute, or a vote for the reference
    /// text is flagged moved or beside an insertion.
    Vetoed,
}

impl RState {
    /// The state in a few words: how the reader's reading stood to the word.
    fn short(self) -> &'static str {
        match self {
            Self::NoReading => "call failed or cut off",
            Self::Discarded => "reading discarded (30% rule)",
            Self::ClassB { .. } => "re-ordered reading (class B)",
            Self::NoVote | Self::Same | Self::Missing | Self::Other => "reading not aligned to the word",
            Self::Ref => "voted the reference text",
        }
    }
}

/// [`cause`] with each reader's state in a few words ([`RState::short`]), so
/// that the causes add up to a short list.
pub fn coarse_cause(h: Holders, o: RState, p: RState, how: How) -> String {
    let voted = |held: bool, s: RState| held && s == RState::Ref;
    if voted(h.ovis, o) || voted(h.paddle, p) {
        return match how {
            How::Replace => "fixed by the pipeline".into(),
            How::Count => "ref voted: count rule".into(),
            How::Dissimilar => "ref voted: held, not similar to Vision's word".into(),
            How::Held => "ref voted: held by the digit rule".into(),
            How::Vetoed => "ref voted: moved-text, beside-insertion or class-B veto".into(),
            How::Dispute | How::Keep => {
                let (me, other, s) = if voted(h.ovis, o) { ("ovis", "paddle", p) } else { ("paddle", "ovis", o) };
                format!("no quorum: {me} alone voted the reference text; {other}: {}", s.short())
            }
        };
    }
    let mut parts = Vec::new();
    if h.ovis {
        parts.push(format!("ovis: {}", o.short()));
    }
    if h.paddle {
        parts.push(format!("paddle: {}", p.short()));
    }
    format!("no holder voted the reference text; {}", parts.join("; "))
}

/// Why a token whose reference reading a reader held was not corrected: the
/// mechanism that stopped it (see [`How`] and [`RState`]). `o` and `p` are the
/// readers' states at the Vision word on the token.
pub fn cause(h: Holders, o: RState, p: RState, how: How) -> String {
    let voted = |held: bool, s: RState| held && s == RState::Ref;
    if voted(h.ovis, o) || voted(h.paddle, p) {
        return match how {
            How::Replace => "fixed by the pipeline".into(),
            How::Count => "ref voted: count rule (texts differ only in a count)".into(),
            How::Dissimilar => "ref voted: held, not similar to Vision's word".into(),
            How::Held => "ref voted: held by the digit rule".into(),
            How::Vetoed => {
                "ref voted: replacement turned to a dispute (moved text, beside an insertion or a class-B Same)".into()
            }
            How::Dispute | How::Keep => {
                let (me, other, s) = if voted(h.ovis, o) { ("ovis", "paddle", p) } else { ("paddle", "ovis", o) };
                format!("ref voted by {me} alone, no quorum; {other}: {}", s.name())
            }
        };
    }
    let mut parts = Vec::new();
    if h.ovis {
        parts.push(format!("ovis: {}", o.name()));
    }
    if h.paddle {
        parts.push(format!("paddle: {}", p.name()));
    }
    format!("no holder voted the reference text; {}", parts.join("; "))
}

// ---- the form of a digit error -------------------------------------------------------------

/// What kind of punctuation a punctuation-only difference is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PunctKind {
    Currency,
    Comma,
    Period,
    Hyphen,
    Slash,
    /// Another symbol, or several kinds at once.
    Other,
}

/// The form of a reading's error on a reference token (by the texts only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DigitError {
    /// The reading has no word there.
    Missing,
    /// Only punctuation or symbols differ.
    Punct(PunctKind),
    /// Same length; every differing character is a letter against a digit.
    LetterDigit,
    /// Same length; one character differs (not a letter against a digit).
    OneDigit,
    /// Same length; several characters differ.
    SeveralDigits,
    /// One alphanumeric character dropped or added.
    OneDropped,
    /// The reading's word is a part of the reference token (a split, or a
    /// truncation).
    Split,
    /// The reference token is a part of the reading's word (a merge, or an
    /// extra tail).
    Merge,
    /// The reading's word has no digit at all (a word or only symbols).
    NoDigit,
    /// The lengths differ and more than half of the longer differs.
    Unrelated,
    /// Anything else (several kinds of difference at once).
    Other,
}

impl DigitError {
    pub fn name(self) -> &'static str {
        match self {
            Self::Missing => "word missing",
            Self::Punct(PunctKind::Currency) => "punctuation only: currency sign",
            Self::Punct(PunctKind::Comma) => "punctuation only: comma",
            Self::Punct(PunctKind::Period) => "punctuation only: period",
            Self::Punct(PunctKind::Hyphen) => "punctuation only: hyphen or dash",
            Self::Punct(PunctKind::Slash) => "punctuation only: slash",
            Self::Punct(PunctKind::Other) => "punctuation only: other symbol or several",
            Self::LetterDigit => "letter/digit confusion",
            Self::OneDigit => "one digit differs",
            Self::SeveralDigits => "several digits differ",
            Self::OneDropped => "one character dropped or added",
            Self::Split => "token split (reading has a part of the token)",
            Self::Merge => "token merge (reading has more than the token)",
            Self::NoDigit => "reading has no digit (a word or symbols)",
            Self::Unrelated => "unrelated text (different length, most characters differ)",
            Self::Other => "other",
        }
    }
}

fn punct_kind(c: char) -> PunctKind {
    match c {
        '$' | '€' | '£' | '¥' | '¢' => PunctKind::Currency,
        ',' => PunctKind::Comma,
        '.' => PunctKind::Period,
        '-' | '–' | '—' | '−' | '‐' | '‑' => PunctKind::Hyphen,
        '/' | '\\' => PunctKind::Slash,
        _ => PunctKind::Other,
    }
}

/// The symbols (not alphanumeric) of `a` and `b` that the other lacks, as a
/// multiset difference both ways.
fn symbol_differences(a: &str, b: &str) -> Vec<char> {
    let mut count: HashMap<char, i64> = HashMap::new();
    for c in a.chars().filter(|c| !c.is_alphanumeric()) {
        *count.entry(c).or_default() += 1;
    }
    for c in b.chars().filter(|c| !c.is_alphanumeric()) {
        *count.entry(c).or_default() -= 1;
    }
    count.into_iter().filter(|&(_, n)| n != 0).map(|(c, _)| c).collect()
}

/// The form of the difference between a reading's word `said` (`None`: no
/// word) and the reference token `reference` (they differ).
///
/// Order: no word; the alphanumeric characters equal (only symbols differ,
/// of one kind or not); the symbols equal and one alphanumeric character
/// more or fewer; the reading's alphanumeric characters the start or end of
/// the reference's (split) or the reverse (merge); the reading has no digit
/// at all; the lengths differ and more than half of the longer differs
/// (unrelated); the symbols differ too (other); same count of alphanumeric
/// characters (each differing one a letter against a digit, or one, or
/// several); else other.
pub fn classify_digit_error(said: Option<&str>, reference: &str) -> DigitError {
    let Some(said) = said else { return DigitError::Missing };
    let alnum = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).collect::<Vec<char>>();
    let (a, r) = (alnum(said), alnum(reference));
    let symbols = symbol_differences(said, reference);
    if a == r {
        let kinds: Vec<PunctKind> = {
            let mut k: Vec<PunctKind> = symbols.iter().map(|&c| punct_kind(c)).collect();
            k.sort();
            k.dedup();
            k
        };
        return DigitError::Punct(if kinds.len() == 1 { kinds[0] } else { PunctKind::Other });
    }
    let (sa, sr): (String, String) = (a.iter().collect(), r.iter().collect());
    // The one-character cases come before the split and merge: a digit lost
    // from the end is a drop, not a split.
    let end_of = |long: &str, short: &str| {
        !short.is_empty() && long.len() > short.len() && (long.starts_with(short) || long.ends_with(short))
    };
    if symbols.is_empty() && a.len() != r.len() && correct::char_distance(&sa, &sr) == 1 {
        return DigitError::OneDropped;
    }
    if end_of(&sr, &sa) {
        return DigitError::Split;
    }
    if end_of(&sa, &sr) {
        return DigitError::Merge;
    }
    if !a.iter().any(|c| c.is_numeric()) {
        return DigitError::NoDigit;
    }
    if a.len() != r.len() && correct::char_distance(&sa, &sr) * 2 > a.len().max(r.len()) {
        return DigitError::Unrelated;
    }
    if !symbols.is_empty() {
        return DigitError::Other;
    }
    if a.len() == r.len() {
        let differing: Vec<(char, char)> = a.iter().zip(&r).filter(|(x, y)| x != y).map(|(x, y)| (*x, *y)).collect();
        let letter_digit =
            |&(x, y): &(char, char)| (x.is_alphabetic() && y.is_numeric()) || (x.is_numeric() && y.is_alphabetic());
        return if differing.iter().all(letter_digit) {
            DigitError::LetterDigit
        } else if differing.len() == 1 {
            DigitError::OneDigit
        } else {
            DigitError::SeveralDigits
        };
    }
    DigitError::Other
}

// ---- who was right -------------------------------------------------------------------------

/// Who the reference agreed with in a dispute or a replacement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Right {
    Vision,
    Ovis,
    Paddle,
    /// A text both readers gave (they agree with each other).
    Both,
    Nobody,
}

impl Right {
    pub fn name(self) -> &'static str {
        match self {
            Self::Vision => "Vision",
            Self::Ovis => "Ovis alone",
            Self::Paddle => "Paddle alone",
            Self::Both => "both readers (same text)",
            Self::Nobody => "nobody",
        }
    }
}

/// One text the readers gave instead of Vision's, and which readers gave it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Alt {
    pub text: Option<String>,
    pub ovis: bool,
    pub paddle: bool,
}

/// Who the reference text `reference` agrees with, given Vision's text and the
/// readers' alternatives.
pub fn who_was_right(reference: &str, vision: &str, alts: &[Alt]) -> Right {
    if reference == vision {
        return Right::Vision;
    }
    let holds = |a: &&Alt| a.text.as_deref() == Some(reference);
    let (ovis, paddle) = alts.iter().filter(holds).fold((false, false), |(o, p), a| (o || a.ovis, p || a.paddle));
    match (ovis, paddle) {
        (true, true) => Right::Both,
        (true, false) => Right::Ovis,
        (false, true) => Right::Paddle,
        (false, false) => Right::Nobody,
    }
}

// ---- the replay -------------------------------------------------------------------------------

/// One reader call as the replay saw it.
#[derive(Debug, Clone)]
struct Call {
    who: Who,
    block: Option<usize>,
    /// The index of its reading in the correction, if it gave a usable one.
    reading: Option<usize>,
}

/// What the readers' raw readings were for one page, from a dump.
#[derive(Debug, Default, Clone)]
pub struct Dump {
    pub ovis: Option<String>,
    pub paddle: BTreeMap<usize, String>,
}

/// The correction of one page, replayed.
struct Replay {
    /// Vision's words in layout order.
    words: Vec<String>,
    /// Vision's lines in layout order, as word ranges.
    lines: Vec<Range<usize>>,
    /// Each layout block's word range.
    spans: Vec<Range<usize>>,
    /// The words after the pipeline's decisions.
    final_text: Vec<String>,
    applied: Vec<Applied>,
    decided_replace: Vec<bool>,
    outcome: Option<Outcome>,
    calls: Vec<Call>,
    prepared: PreparedPage,
}

fn infos() -> Vec<ReaderInfo> {
    vec![ReaderInfo { name: PADDLE.into(), scope: Scope::Block }, ReaderInfo { name: OVIS.into(), scope: Scope::Page }]
}

fn replay(page: &vision::Page, dump: &Dump) -> Replay {
    let options = pipeline::Options::default();
    let lay = layout::group_page(page, &options.layout);
    let words: Vec<String> =
        lay.order.iter().filter_map(|&l| page.lines.get(l)).flat_map(|l| l.words.iter().map(|w| w.text.clone())).collect();
    let counts: Vec<usize> = page.lines.iter().map(|l| l.words.len()).collect();
    let spans = lay.word_spans(&counts);
    let (line_words, block_lines) = lay.line_ranges(&counts);
    // The calls the pipeline made: one per block with words (Paddle), one
    // per page (Ovis); a call without a dump file failed.
    let mut outcomes: Vec<ReadOutcome> = Vec::new();
    let mut who: Vec<(Who, Option<usize>)> = Vec::new();
    let mut push = |w: Who, block: Option<usize>, text: Option<&String>| {
        who.push((w, block));
        outcomes.push(ReadOutcome {
            reader: w.label().to_owned(),
            block,
            started: std::time::Duration::ZERO,
            elapsed: std::time::Duration::ZERO,
            result: text.cloned().ok_or_else(|| ReadError::Truncated("no dump file".into())),
        });
    };
    for (b, span) in spans.iter().enumerate() {
        if !span.is_empty() {
            push(Who::Paddle, Some(b), dump.paddle.get(&b));
        }
    }
    push(Who::Ovis, None, dump.ovis.as_ref());
    let prepared = pipeline::prepare_page(page, &infos(), &outcomes, &options);

    // The readings as the pipeline gathers them.
    let mut readings: Vec<correct::Reading> = Vec::new();
    let mut calls: Vec<Call> = Vec::new();
    for (o, (w, block)) in outcomes.iter().zip(&who) {
        let mut call = Call { who: *w, block: *block, reading: None };
        if let Ok(text) = &o.result
            && let Ok(clean) = sanitise(text)
        {
            let (label, span) = match block {
                None => (w.label().to_owned(), Some(0..words.len())),
                Some(b) => (format!("{}#block{b}", w.label()), spans.get(*b).cloned().filter(|s| !s.is_empty())),
            };
            if let Some(span) = span {
                let reading = correct::Reading::new(label, &clean, span);
                if correct::fits(reading.span().len(), reading.words().len()) {
                    call.reading = Some(readings.len());
                    readings.push(reading);
                }
            }
        }
        calls.push(call);
    }
    let mut final_text = words.clone();
    let mut applied = vec![Applied::Keep; words.len()];
    let mut decided_replace = vec![false; words.len()];
    let mut outcome = None;
    if !readings.is_empty() {
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        let done = match correct::correct_with_layout(&refs, &line_words, &block_lines, &readings, &options.params) {
            Err(correct::CorrectError::BadLayout) => correct::correct(&refs, &readings, &options.params),
            other => other,
        };
        if let Ok(done) = done {
            for (n, d) in done.decisions.iter().enumerate() {
                decided_replace[n] = matches!(d, Decision::Replace { .. });
                applied[n] = decide_word(&words[n], d, done.votes_for(n));
                if let Applied::Replace(t) = &applied[n] {
                    final_text[n].clone_from(t);
                }
            }
            outcome = Some(done);
        }
    }
    Replay { words, lines: line_words, spans, final_text, applied, decided_replace, outcome, calls, prepared }
}

impl Replay {
    fn block_of(&self, w: usize) -> Option<usize> {
        self.spans.iter().position(|s| s.contains(&w))
    }

    /// What `who` did about word `w`, whose reference text is `reference`.
    fn state(&self, who: Who, w: usize, reference: &str) -> RState {
        let block = self.block_of(w);
        let Some(call) = self.calls.iter().find(|c| c.who == who && (who == Who::Ovis || c.block == block)) else {
            return RState::NoReading;
        };
        let (Some(idx), Some(out)) = (call.reading, &self.outcome) else { return RState::NoReading };
        if out.discarded.iter().any(|d| d.reading == idx) {
            return RState::Discarded;
        }
        let vote = out.votes_for(w).iter().find(|v| v.reading == idx);
        let is_ref = |v: &WordVote| matches!(&v.vote, Vote::Different(t) if t == reference);
        if out.reordered.iter().any(|r| r.in_order.reading == idx) {
            return RState::ClassB { voted_ref: vote.is_some_and(is_ref) };
        }
        match vote {
            None => RState::NoVote,
            Some(v) => match &v.vote {
                Vote::Same => RState::Same,
                Vote::Missing => RState::Missing,
                Vote::Different(t) if t == reference => RState::Ref,
                Vote::Different(_) => RState::Other,
            },
        }
    }

    /// The votes of the readings, as (reader, class, vote).
    fn votes(&self, w: usize) -> Vec<(Who, Class, &Vote)> {
        let Some(out) = &self.outcome else { return Vec::new() };
        out.votes_for(w)
            .iter()
            .filter_map(|v| {
                let call = self.calls.iter().find(|c| c.reading == Some(v.reading))?;
                Some((call.who, v.class, &v.vote))
            })
            .collect()
    }

    fn how(&self, w: usize) -> How {
        match &self.applied[w] {
            Applied::Keep => How::Keep,
            Applied::Replace(_) => How::Replace,
            Applied::Held(_) => How::Held,
            Applied::Dissimilar(_) => How::Dissimilar,
            Applied::CountDispute => How::Count,
            Applied::Dispute if self.decided_replace[w] => How::Vetoed,
            Applied::Dispute => How::Dispute,
        }
    }

    /// Whether a class-A vote for `reference` on word `w` is flagged moved or
    /// beside an insertion (such a vote never counts toward a replacement).
    fn ref_flagged(&self, w: usize, reference: &str) -> bool {
        self.outcome.as_ref().is_some_and(|out| {
            out.votes_for(w).iter().any(|v| {
                v.class == Class::InOrder
                    && (v.moved || v.beside_insertion)
                    && matches!(&v.vote, Vote::Different(t) if t == reference)
            })
        })
    }

    fn is_dispute(&self, w: usize) -> bool {
        matches!(self.applied[w], Applied::Dispute | Applied::CountDispute | Applied::Dissimilar(_))
    }

    /// What became of the page's Ovis reading.
    fn ovis_page_state(&self) -> &'static str {
        let reading = self.calls.iter().find(|c| c.who == Who::Ovis).and_then(|c| c.reading);
        let (Some(idx), Some(out)) = (reading, &self.outcome) else { return "no reading (call failed or cut off)" };
        if out.discarded.iter().any(|d| d.reading == idx) {
            "discarded (30% rule)"
        } else if out.reordered.iter().any(|r| r.in_order.reading == idx) {
            "kept re-ordered (class B)"
        } else {
            "class A"
        }
    }
}

// ---- readings of word lists -------------------------------------------------------------------

/// A reading of Vision-form words in lines (ranges of `words`), one token per
/// word except where a fill run is split out (as [`Reading::parse`] does), and
/// for each token the words it comes from.
fn reading_of(words: &[String], lines: &[Range<usize>]) -> (Reading, Vec<Range<usize>>) {
    let mut r = Reading::default();
    let mut map = Vec::new();
    for l in lines {
        let start = r.toks.len();
        let ws: Vec<String> = words[l.clone()].iter().map(|w| nfc(w)).collect();
        for (text, from) in split_fill(&ws) {
            r.toks.push(Tok::plain(&text));
            map.push(l.start + from.start..l.start + from.end);
        }
        if r.toks.len() > start {
            r.lines.push(start..r.toks.len());
        }
    }
    (r, map)
}

/// For each Vision word placed on a truth token (`truth`) or on a token that is
/// not truth: the token's index, and whether it is placed there as part of a
/// join.
fn word_tokens(refs: &[RefTok], seen: &[Seen], map: &[Range<usize>], truth: bool) -> HashMap<usize, (usize, bool)> {
    let mut out = HashMap::new();
    for (i, s) in seen.iter().enumerate() {
        if (refs[i].role == Role::Truth) != truth {
            continue;
        }
        match s {
            Seen::Word { cand, .. } => {
                for w in map[*cand].clone() {
                    out.entry(w).or_insert((i, false));
                }
            }
            Seen::Join { cands, .. } => {
                for c in cands {
                    for w in map[*c].clone() {
                        out.entry(w).or_insert((i, true));
                    }
                }
            }
            Seen::Nothing => {}
        }
    }
    out
}

/// Why a word with no truth token under it is not scored: the role of the token
/// it was placed on (`under`, from [`word_tokens`]), and for a review token
/// whether the panel's winner is `vision`'s text, one of the readers' `others`,
/// or neither.
fn not_scored(refs: &[RefTok], under: &HashMap<usize, (usize, bool)>, w: usize, vision: &str, others: &[&str]) -> String {
    let Some(&(i, _)) = under.get(&w) else { return "no token under the word (extra)".into() };
    let r = &refs[i];
    match r.role {
        Role::Review => {
            let winner = r.winner.as_deref();
            let what = if winner == Some(vision) {
                "the panel's winner is Vision's text"
            } else if winner.is_some_and(|x| others.contains(&x)) {
                "the panel's winner is a reader's text"
            } else {
                "the panel's winner is neither (or nothing)"
            };
            format!("on a review token (undecided in the reference); {what}")
        }
        Role::Absent => "on a single or ruled-absent token".into(),
        Role::Unreadable => "on an unreadable token".into(),
        Role::Filler => "on a filler token".into(),
        Role::Truth => "on a truth token without a text".into(),
    }
}

/// Verdicts per token (`None` for a token that is not truth with a text).
fn verdicts(refs: &[RefTok], seen: &[Seen], rd: &Reading) -> Vec<Option<Verdict>> {
    refs.iter().zip(seen).map(|(t, s)| (t.role == Role::Truth && t.text.is_some()).then(|| verdict(t, s, rd))).collect()
}

fn holds(v: &[Option<Verdict>], i: usize) -> bool {
    v[i].is_some_and(Verdict::is_correct)
}

// ---- one page ----------------------------------------------------------------------------------

/// A recorded run's words on one page: per line, each word and whether the
/// stage added it.
pub type RecordedLines = Vec<Vec<(String, bool)>>;

/// What a page needs.
pub struct PageJob {
    pub id: String,
    pub refs: Vec<RefTok>,
    /// Vision's result upright; `None` where it failed.
    pub vision: Option<vision::Page>,
    pub dump: Dump,
    /// The recorded default run's lines (words joined by spaces).
    pub rec_a: Option<Vec<String>>,
    /// The recorded `--recover-missed` run's lines: each word, and whether the
    /// stage added it.
    pub rec_b: Option<Vec<Vec<(String, bool)>>>,
    /// The recorded replay-run's final words (to check the replay against).
    pub rec_check: Option<Vec<String>>,
    /// The page's effective dpi (its group in `dpi.tsv`).
    pub dpi: u64,
    /// Further recorded runs asked for by name (`missed/NAME/json/DPI.json`
    /// under the run folder): their lines, as `rec_b`.
    pub extra: Vec<(String, Option<RecordedLines>)>,
    /// The missed-words stage's candidates on this page, from the recorded run
    /// asked for as the candidate run (its gate, text and box measures).
    pub cands: Option<Vec<Cand>>,
}

/// One candidate of the missed-words stage, from a run's `--expected` JSON
/// (`pages[].missed.words[]`; the text is there only for a run made with
/// `--show-text`).
#[derive(Debug, Clone, PartialEq)]
pub struct Cand {
    pub text: String,
    /// The gate that dropped it (`None`: added).
    pub gate: Option<String>,
    pub risky: bool,
    /// A witness reader confirmed it.
    pub witnessed: bool,
    pub contrast: Option<f64>,
}

fn score_words(al: &mut Aligner, refs: &[RefTok], words: &[String], lines: &[Range<usize>]) -> Score {
    let (rd, _) = reading_of(words, lines);
    page_detail(al, refs, Some(&rd), None).0
}

/// All counts of one page.
pub fn analyse(al: &mut Aligner, job: &PageJob) -> Tally {
    let mut t = Tally::default();
    let refs = &job.refs;
    if let Some(vpage) = &job.vision {
        analyse_pipeline(al, job, vpage, &mut t);
    } else {
        t.add("skip/no Vision result", Kind::Word, 1);
    }
    // The recorded runs.
    if let Some(lines) = &job.rec_a {
        let rd = Reading::parse(&lines.join("\n")).unwrap_or_default();
        let (s, _) = page_detail(al, refs, Some(&rd), None);
        t.score("rec/default run (recorded)", &s);
    }
    if let (Some(lines), Some(a)) = (&job.rec_b, &job.rec_a) {
        analyse_recover(al, job, lines, a, &mut t);
    }
    t
}

/// The words of lines of (word, added), flat, and each line's range of them.
fn flatten_lines(lines: &[Vec<(String, bool)>]) -> (Vec<(String, bool)>, Vec<Range<usize>>) {
    let flat: Vec<(String, bool)> = lines.iter().flatten().cloned().collect();
    let mut at = 0;
    let ranges = lines
        .iter()
        .map(|l| {
            let r = at..at + l.len();
            at += l.len();
            r
        })
        .collect();
    (flat, ranges)
}

fn analyse_recover(al: &mut Aligner, job: &PageJob, lines: &[Vec<(String, bool)>], rec_a: &[String], t: &mut Tally) {
    let refs = &job.refs;
    let (flat, ranges) = flatten_lines(lines);
    let texts: Vec<String> = flat.iter().map(|(w, _)| w.clone()).collect();
    let (rd, map) = reading_of(&texts, &ranges);
    let (s, seen) = page_detail(al, refs, Some(&rd), None);
    t.score("rec/recover-missed run (recorded)", &s);
    let added_tok = |c: usize| map[c].clone().any(|w| flat[w].1);
    // The added words: where each landed.
    let mut placed: HashMap<usize, usize> = HashMap::new();
    for (i, x) in seen.iter().enumerate() {
        match x {
            Seen::Word { cand, .. } => {
                placed.insert(*cand, i);
            }
            Seen::Join { cands, .. } => {
                for c in cands {
                    placed.insert(*c, i);
                }
            }
            Seen::Nothing => {}
        }
    }
    for c in 0..rd.len() {
        if !added_tok(c) {
            continue;
        }
        let kind = Kind::of(&rd.toks[c].text);
        let key = match placed.get(&c) {
            None => "q6/added: lands where the reference has nothing".to_owned(),
            Some(&i) => {
                let r = &refs[i];
                let same = r.text.as_deref() == Some(rd.toks[c].text.as_str());
                match r.role {
                    Role::Truth if same => "q6/added: matches a reference token".into(),
                    Role::Truth if matches!(&seen[i], Seen::Join { .. }) => {
                        "q6/added: part of a join that matches a reference token".into()
                    }
                    Role::Truth => "q6/added: differs from the reference token it lands on".into(),
                    Role::Review if r.winner.as_deref() == Some(rd.toks[c].text.as_str()) => {
                        "q6/added: on a review token, equals the panel's winner".into()
                    }
                    Role::Review => "q6/added: on a review token, differs from the winner".into(),
                    Role::Absent => "q6/added: on a single or ruled-absent token".into(),
                    Role::Unreadable | Role::Filler => "q6/added: on an unreadable or filler token (not scored)".into(),
                }
            }
        };
        t.add(key, kind, 1);
        t.add("q6/added: all", kind, 1);
    }
    // Truth tokens that changed between the two recorded runs.
    let ra = Reading::parse(&rec_a.join("\n")).unwrap_or_default();
    let (_, seen_a) = page_detail(al, refs, Some(&ra), None);
    let va = verdicts(refs, &seen_a, &ra);
    let vb = verdicts(refs, &seen, &rd);
    for (i, r) in refs.iter().enumerate() {
        let (Some(a), Some(b)) = (va[i], vb[i]) else { continue };
        let k = r.kind;
        match (a.is_correct(), b.is_correct()) {
            (false, true) => {
                let by_added = match &seen[i] {
                    Seen::Word { cand, .. } => added_tok(*cand),
                    Seen::Join { cands, .. } => cands.iter().any(|&c| added_tok(c)),
                    Seen::Nothing => false,
                };
                t.add(
                    format!(
                        "q6/truth tokens gained over the default run ({} before; {})",
                        if a == Verdict::Missed { "missed" } else { "wrong" },
                        if by_added { "by an added word" } else { "otherwise" }
                    ),
                    k,
                    1,
                );
            }
            (true, false) => t.add("q6/truth tokens lost against the default run", k, 1),
            _ => {}
        }
    }
}

fn analyse_pipeline(al: &mut Aligner, job: &PageJob, vpage: &vision::Page, t: &mut Tally) {
    let refs = &job.refs;
    let dump = &job.dump;
    let rep = replay(vpage, dump);
    // ---- the replay against what the pipeline itself reported ------------------
    t.add("check/pages replayed", Kind::Word, 1);
    let summary = &rep.prepared.summary;
    let n_replace = rep.applied.iter().filter(|a| matches!(a, Applied::Replace(_))).count();
    let n_dispute = (0..rep.words.len()).filter(|&w| rep.is_dispute(w)).count();
    let same_summary = n_replace == summary.replaced.len() && n_dispute == summary.disputed.len();
    t.add("check/pages where replaced and disputed counts equal scand's summary", Kind::Word, u64::from(same_summary));
    let layer_same =
        rep.prepared.text.as_ref().is_some_and(|l| (0..rep.words.len()).all(|w| l.text(w) == Some(rep.final_text[w].as_str())));
    t.add("check/pages where final words equal scand's text layer", Kind::Word, u64::from(layer_same));
    if let Some(rec) = &job.rec_check {
        let mut a: Vec<&str> = rep.final_text.iter().map(String::as_str).collect();
        let mut b: Vec<&str> = rec.iter().map(String::as_str).collect();
        a.sort_unstable();
        b.sort_unstable();
        t.add("check/pages where final words equal the recorded run's (as a multiset)", Kind::Word, u64::from(a == b));
        t.add("check/pages with a recorded run", Kind::Word, 1);
    }
    t.add("count/words (Vision)", Kind::Word, rep.words.len() as u64);
    t.add("count/replaced", Kind::Word, n_replace as u64);
    t.add("count/disputed", Kind::Word, n_dispute as u64);
    t.add(
        "count/discarded readings",
        Kind::Word,
        summary.discarded.iter().filter(|d| d.reason.starts_with("differs")).count() as u64,
    );
    t.add(
        "count/failed readings",
        Kind::Word,
        summary.discarded.iter().filter(|d| d.reason.starts_with("failed")).count() as u64,
    );

    // ---- candidates placed on the reference -------------------------------------------
    let (vrd, vmap) = reading_of(&rep.words, &rep.lines);
    let (sv, seen_v) = page_detail(al, refs, Some(&vrd), None);
    let (frd, _) = reading_of(&rep.final_text, &rep.lines);
    let (sf, seen_f) = page_detail(al, refs, Some(&frd), None);
    let ord = dump.ovis.as_deref().and_then(|s| Reading::parse(s).ok());
    let (so, seen_o) = page_detail(al, refs, ord.as_ref(), None);
    let pad: String = dump.paddle.values().map(String::as_str).collect::<Vec<_>>().join("\n\n");
    let prd = (!dump.paddle.is_empty()).then(|| Reading::parse(&pad).ok()).flatten();
    let (sp, seen_p) = page_detail(al, refs, prd.as_ref(), None);
    t.score("acc/Vision alone (layout order)", &sv);
    t.score("acc/pipeline (replayed)", &sf);
    // The same words as the recorded run's text layer, in its lines and order.
    if let Some(lines) = &job.rec_a {
        let rd = Reading::parse(&lines.join("\n")).unwrap_or_default();
        let (sr, _) = page_detail(al, refs, Some(&rd), None);
        let (lo, hi) = (sr.correct_all(), sf.correct_all());
        let key = match lo.cmp(&hi) {
            std::cmp::Ordering::Less => "lines/pages where the text layer's lines score lower than Vision's own lines",
            std::cmp::Ordering::Equal => "lines/pages where they score the same",
            std::cmp::Ordering::Greater => "lines/pages where the text layer's lines score higher",
        };
        t.add(key, Kind::Word, 1);
        t.add("lines/correct tokens lost by the text layer's lines (pages where lower)", Kind::Word, hi.saturating_sub(lo));
        t.add("lines/correct tokens gained by the text layer's lines (pages where higher)", Kind::Word, lo.saturating_sub(hi));
    }
    t.score("acc/Ovis alone (from the dump)", &so);
    t.score("acc/Paddle alone (from the dump, failed blocks absent)", &sp);
    // By what became of the page's Ovis reading.
    let page_state = format!("pg-ovis {}", rep.ovis_page_state());
    t.add(format!("{page_state}/pages"), Kind::Word, 1);
    t.score(&format!("{page_state}/Vision alone"), &sv);
    t.score(&format!("{page_state}/pipeline"), &sf);
    t.score(&format!("{page_state}/Ovis alone"), &so);
    t.score(&format!("{page_state}/Paddle alone"), &sp);
    let empty = Reading::default();
    let v_v = verdicts(refs, &seen_v, &vrd);
    let v_f = verdicts(refs, &seen_f, &frd);
    let v_o = verdicts(refs, &seen_o, ord.as_ref().unwrap_or(&empty));
    let v_p = verdicts(refs, &seen_p, prd.as_ref().unwrap_or(&empty));
    for (i, r) in refs.iter().enumerate() {
        if v_v[i].is_none() {
            continue;
        }
        let k = r.kind;
        if [&v_v, &v_o, &v_p].iter().any(|v| holds(v, i)) {
            t.add("acc/any of Vision, Ovis, Paddle correct (ceiling)", k, 1);
        }
        if holds(&v_v, i) || holds(&v_o, i) {
            t.add("acc/Vision or Ovis correct (ceiling)", k, 1);
        }
    }
    let tok_of = word_tokens(refs, &seen_v, &vmap, true);
    let under = word_tokens(refs, &seen_v, &vmap, false);
    let v_b = job.rec_b.as_ref().map(|lines| {
        let (flat, ranges) = flatten_lines(lines);
        let texts: Vec<String> = flat.into_iter().map(|(w, _)| w).collect();
        let (rd, _) = reading_of(&texts, &ranges);
        let (_, seen) = page_detail(al, refs, Some(&rd), None);
        verdicts(refs, &seen, &rd)
    });

    // ---- Q1 and Q2: the disputed and the replaced words --------------------------------
    for w in 0..rep.words.len() {
        let dispute = rep.is_dispute(w);
        let replaced = matches!(rep.applied[w], Applied::Replace(_));
        if !dispute && !replaced {
            continue;
        }
        let vision = rep.words[w].as_str();
        let (kind, truth) = match tok_of.get(&w) {
            Some(&(i, via_join)) if refs[i].text.is_some() => (refs[i].kind, Some((i, via_join))),
            _ => (Kind::of(vision), None),
        };
        if dispute {
            let class = match rep.applied[w] {
                Applied::CountDispute => "count dispute",
                Applied::Dissimilar(_) => "held: not similar",
                _ => "plain dispute",
            };
            let votes = rep.votes(w);
            let mut alts: Vec<Alt> = Vec::new();
            for (who, _, vote) in &votes {
                let text = match vote {
                    Vote::Same => continue,
                    Vote::Different(x) => Some(x.clone()),
                    Vote::Missing => None,
                };
                let slot = if let Some(p) = alts.iter().position(|a| a.text == text) {
                    p
                } else {
                    alts.push(Alt { text, ovis: false, paddle: false });
                    alts.len() - 1
                };
                match who {
                    Who::Ovis => alts[slot].ovis = true,
                    Who::Paddle => alts[slot].paddle = true,
                }
            }
            t.add(format!("q1/{class}/all"), kind, 1);
            let involves_ovis = votes.iter().any(|(who, _, v)| *who == Who::Ovis && !matches!(v, Vote::Same));
            if involves_ovis {
                t.add(format!("q1/{class}/of which Ovis dissented"), kind, 1);
            }
            match truth {
                Some((i, false)) => {
                    let reference = refs[i].text.as_deref().unwrap_or("");
                    let r = who_was_right(reference, vision, &alts);
                    t.add(format!("q1/{class}/reference agrees with: {}", r.name()), kind, 1);
                    if involves_ovis {
                        t.add(format!("q1/{class}/Ovis dissented; reference agrees with: {}", r.name()), kind, 1);
                    }
                }
                Some((_, true)) => {
                    t.add(format!("q1/{class}/not scored: the word is part of a join with the reference token"), kind, 1);
                }
                None => {
                    let others: Vec<&str> = alts.iter().filter_map(|a| a.text.as_deref()).collect();
                    t.add(format!("q1/{class}/not scored: {}", not_scored(refs, &under, w, vision, &others)), kind, 1);
                }
            }
        }
        if let Applied::Replace(new) = &rep.applied[w] {
            t.add("q2/replaced: all", kind, 1);
            match truth {
                Some((i, false)) => {
                    let reference = refs[i].text.as_deref().unwrap_or("");
                    let key = if new == reference {
                        "the replacement is right (Vision's word was wrong)"
                    } else if vision == reference {
                        "Vision's word was right (the replacement is wrong)"
                    } else {
                        "neither is right"
                    };
                    t.add(format!("q2/{key}"), kind, 1);
                }
                Some((_, true)) => t.add("q2/not scored: the word is part of a join with the reference token", kind, 1),
                None => {
                    t.add(format!("q2/not scored: {}", not_scored(refs, &under, w, vision, &[new.as_str()])), kind, 1);
                }
            }
        }
    }

    // ---- Q3 and Q5: Vision's wrong and missed tokens ------------------------------------
    for (i, r) in refs.iter().enumerate() {
        let Some(vv) = v_v[i] else { continue };
        if vv.is_correct() {
            continue;
        }
        let k = r.kind;
        let reference = r.text.as_deref().unwrap_or("");
        let h = Holders { ovis: holds(&v_o, i), paddle: holds(&v_p, i) };
        let fixed = holds(&v_f, i);
        // Q5: the form of the error.
        let said: Option<&str> = match &seen_v[i] {
            Seen::Word { cand, .. } => Some(vrd.toks[*cand].text.as_str()),
            _ => None,
        };
        let form = classify_digit_error(said, reference);
        t.add(format!("q5/{}", form.name()), k, 1);
        if h.ovis {
            t.add(format!("q5/{}: of which Ovis holds the reference", form.name()), k, 1);
        }
        match vv {
            Verdict::Wrong => {
                t.add("q3/Vision wrong: all", k, 1);
                t.add(format!("q3/Vision wrong, {} hold the reference reading", h.name()), k, 1);
                if fixed {
                    t.add(format!("q3/Vision wrong, {}: fixed by the pipeline", h.name()), k, 1);
                    continue;
                }
                let Seen::Word { cand, .. } = &seen_v[i] else {
                    t.add("q3/Vision wrong, not through one word: not analysed", k, 1);
                    continue;
                };
                let w = vmap[*cand].start;
                if h == (Holders { ovis: false, paddle: false }) {
                    continue;
                }
                let (o, p) = (rep.state(Who::Ovis, w, reference), rep.state(Who::Paddle, w, reference));
                let how = match rep.how(w) {
                    How::Dispute if rep.ref_flagged(w, reference) => How::Vetoed,
                    other => other,
                };
                let c = cause(h, o, p, how);
                t.add(format!("q3/wrong, {} / {c}", h.name()), k, 1);
                t.add(format!("q3/wrong, any holder / {c}"), k, 1);
                let c = coarse_cause(h, o, p, how);
                t.add(format!("q3c/wrong, {} / {c}", h.name()), k, 1);
                t.add(format!("q3c/wrong, any holder / {c}"), k, 1);
            }
            Verdict::Missed => {
                t.add("q3/Vision missed: all", k, 1);
                t.add(format!("q3/Vision missed, {} hold the reference reading", h.name()), k, 1);
                if fixed {
                    t.add(format!("q3/Vision missed, {}: right in the pipeline's text", h.name()), k, 1);
                }
                if v_b.as_ref().is_some_and(|v| holds(v, i)) {
                    t.add(format!("q3/Vision missed, {}: right in the --recover-missed run (recorded)", h.name()), k, 1);
                }
            }
            Verdict::Correct | Verdict::Joined => {}
        }
    }

    // ---- Q4: simulations on the recorded data ---------------------------------------------
    let reference_of = |w: usize| tok_of.get(&w).filter(|(_, j)| !j).map(|&(i, _)| (i, refs[i].text.clone().unwrap_or_default()));
    let sim = |name: &str, texts: &[String], al: &mut Aligner, t: &mut Tally| {
        let s = score_words(al, refs, texts, &rep.lines);
        t.score(&format!("q4/{name}"), &s);
        let changed = texts.iter().zip(&rep.final_text).filter(|(a, b)| a != b).count();
        t.add(format!("q4/{name}/words changed from the pipeline's"), Kind::Word, changed as u64);
    };
    let mut a1 = rep.final_text.clone();
    let mut a2 = rep.final_text.clone();
    let mut b = rep.final_text.clone();
    for w in 0..rep.words.len() {
        if !rep.is_dispute(w) {
            continue;
        }
        for (who, class, vote) in rep.votes(w) {
            if let (Who::Ovis, Vote::Different(text)) = (who, vote) {
                a2[w].clone_from(text);
                if class == Class::InOrder {
                    a1[w].clone_from(text);
                }
            }
        }
        if let Some((_, reference)) = reference_of(w) {
            let given = rep.votes(w).iter().any(|(_, _, v)| matches!(v, Vote::Different(x) if *x == reference));
            if given {
                b[w] = reference;
            }
        }
    }
    let fix = |texts: &mut Vec<String>, any_paddle: bool| {
        for (i, r) in refs.iter().enumerate() {
            if v_v[i] != Some(Verdict::Wrong) {
                continue;
            }
            if !(holds(&v_o, i) || (any_paddle && holds(&v_p, i))) {
                continue;
            }
            if let Seen::Word { cand, .. } = &seen_v[i] {
                texts[vmap[*cand].start] = r.text.clone().unwrap_or_default();
            }
        }
    };
    let mut c0 = rep.final_text.clone();
    fix(&mut c0, false);
    let mut c = b.clone();
    fix(&mut c, false);
    let mut d = b.clone();
    fix(&mut d, true);
    sim("pipeline", &rep.final_text, al, t);
    sim("(a1) disputes with an Ovis class-A dissent resolved to Ovis", &a1, al, t);
    sim("(a2) disputes with any Ovis dissent resolved to Ovis", &a2, al, t);
    sim("(b) every dispute resolved to the candidate that matches the reference", &b, al, t);
    sim("(c) = (b) and every Vision-wrong token Ovis holds corrected", &c, al, t);
    sim("(c0) pipeline and every Vision-wrong token Ovis holds corrected (no dispute resolved)", &c0, al, t);
    sim("(d) = (b) and every Vision-wrong token Ovis or Paddle holds corrected", &d, al, t);
}

// ---- the run -------------------------------------------------------------------------------------

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// The words of every page of a `--expected` JSON: per page, per line, the
/// text of each word and whether it was added.
fn expected_words(v: &Value) -> Vec<Vec<Vec<(String, bool)>>> {
    v.get("pages")
        .and_then(Value::as_array)
        .map(|pages| {
            pages
                .iter()
                .map(|p| {
                    p.get("lines")
                        .and_then(Value::as_array)
                        .map(|ls| {
                            ls.iter()
                                .map(|l| {
                                    l.get("words")
                                        .and_then(Value::as_array)
                                        .map(|ws| {
                                            ws.iter()
                                                .map(|w| {
                                                    (
                                                        w.get("text").and_then(Value::as_str).unwrap_or("").to_owned(),
                                                        w.get("added").and_then(Value::as_bool).unwrap_or(false),
                                                    )
                                                })
                                                .collect()
                                        })
                                        .unwrap_or_default()
                                })
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The dump of one group: per page number (from 1), the readers' raw texts.
fn load_dumps(dir: &Path) -> HashMap<usize, Dump> {
    let mut out: HashMap<usize, Dump> = HashMap::new();
    let Ok(rd) = std::fs::read_dir(dir) else { return out };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix("page-") else { continue };
        let Some((n, tail)) = rest.split_once('-') else { continue };
        let Ok(n) = n.parse::<usize>() else { continue };
        let Ok(text) = std::fs::read_to_string(e.path()) else { continue };
        let d = out.entry(n).or_default();
        if tail.contains("engine_ovis") {
            d.ovis = Some(text);
        } else if tail.contains("engine_paddle")
            && let Some(b) =
                tail.rsplit_once("-block-").and_then(|(_, b)| b.strip_suffix(".txt")).and_then(|b| b.parse::<usize>().ok())
        {
            d.paddle.insert(b, text);
        }
    }
    out
}

/// Run the analysis over a run folder (`dpi.tsv`, `jpg/`, `diag/dump/<dpi>/`,
/// `diag/json/<dpi>.json`, `cfgA/json`, `cfgB/json`) and the reference under
/// `root/reference`; the counts as a table.
pub fn run(root: &Path, run_dir: &Path, only_dpi: Option<&str>) -> Result<String, String> {
    run_with(root, run_dir, only_dpi, &Recorded::default(), analyse).map(|t| t.table())
}

/// The ordered score and the order-free recall of every reading the run
/// holds ([`crate::orderfree`]), as tables.
pub fn run_orderfree(root: &Path, run_dir: &Path, only_dpi: Option<&str>) -> Result<String, String> {
    if !vision::health::check().usable() {
        return Err("order-free replay needs a healthy Vision model; no pages scored".into());
    }
    run_with(root, run_dir, only_dpi, &Recorded::default(), free::analyse).map(|t| free::render_run(&t))
}

/// Where the pages' missing words are, and what the missed-words stage's gates
/// and cap hold, as counts ([`missed`]): the tables, and the per-page counts
/// (no page text or id) as a TSV.
pub fn run_missed(root: &Path, run_dir: &Path, only_dpi: Option<&str>, recorded: &Recorded) -> Result<(String, String), String> {
    // scand's own start-up check, as `collect` makes it: a model that a new executable
    // finds damaged is repaired (its model cache removed, this command restarted).
    if let Err(damaged) = vision::health::startup(&mut std::io::stderr()) {
        return Err(format!("the missed-words replay needs a healthy Vision model; no pages scored: {damaged}"));
    }
    let total = run_with(root, run_dir, only_dpi, recorded, missed::analyse)?;
    let summary = match crate::reference::load_summary(&root.join("reference")) {
        Ok(s) => s,
        // A reference without a summary (the synthetic pages'): the run's pages,
        // classed by the page family and degradation in their ids.
        Err(_) => summary_of_ids(&std::fs::read_to_string(run_dir.join("dpi.tsv")).map_err(|e| format!("dpi.tsv: {e}"))?),
    };
    let names: Vec<String> = recorded.extra.iter().chain(&recorded.txt).cloned().collect();
    Ok(missed::render_run(&total, &summary, &names))
}

/// Replay the experimental row-local rules, without changing scand's decisions.
pub fn run_design(root: &Path, run_dir: &Path, only_dpi: Option<&str>) -> Result<String, String> {
    if !vision::health::check().usable() {
        return Err("design replay needs a healthy Vision model; no pages scored".into());
    }
    run_with(root, run_dir, only_dpi, &Recorded::default(), design::analyse).map(|t| t.table())
}

/// More recorded runs for [`run_with`]: names of runs under `RUN/missed/`, and
/// the one whose candidates (with text) the analysis reads.
#[derive(Debug, Default, Clone)]
pub struct Recorded {
    pub extra: Vec<String>,
    /// Runs read by page id from `RUN/missed/NAME/txt/<page_id>.txt` (one
    /// line of words per line), whatever page groups they were made in.
    pub txt: Vec<String>,
    pub cands: Option<String>,
}

/// Summary rows for page ids of the form `family__degradation-severity` (the
/// first column of a `dpi.tsv`): the family as `kind`, the degradation without
/// its severity as `variant`.
fn summary_of_ids(dpi_tsv: &str) -> Vec<HashMap<String, String>> {
    dpi_tsv
        .lines()
        .filter_map(|l| l.split('\t').next().filter(|id| !id.is_empty()))
        .map(|id| {
            let (family, rest) = id.split_once("__").unwrap_or((id, ""));
            let variant = rest.split('-').next().unwrap_or("");
            [("page_id", id), ("kind", family), ("variant", variant)]
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect()
        })
        .collect()
}

/// The lines of `RUN/missed/NAME/txt/<id>.txt` as a recorded run's words
/// (none added); `None` if the page has no such file.
fn txt_lines(run_dir: &Path, name: &str, id: &str) -> Option<RecordedLines> {
    let text = std::fs::read_to_string(run_dir.join("missed").join(name).join("txt").join(format!("{id}.txt"))).ok()?;
    Some(text.lines().map(|l| l.split_whitespace().map(|w| (w.to_owned(), false)).collect()).collect())
}

/// The candidates of every page of a `--expected` JSON of a run made with the
/// missed-words stage: per page, in the JSON's order.
fn expected_cands(v: &Value) -> Vec<Vec<Cand>> {
    let words = |p: &Value| -> Vec<Cand> {
        p.get("missed")
            .and_then(|m| m.get("words"))
            .and_then(Value::as_array)
            .map(|ws| {
                ws.iter()
                    .map(|w| Cand {
                        text: w.get("text").and_then(Value::as_str).unwrap_or("").to_owned(),
                        gate: w.get("gate").and_then(Value::as_str).map(str::to_owned),
                        risky: w.get("risky").and_then(Value::as_bool).unwrap_or(false),
                        witnessed: w.get("witness").is_some_and(|x| !x.is_null()),
                        contrast: w.get("contrast").and_then(Value::as_f64),
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    v.get("pages").and_then(Value::as_array).map(|pages| pages.iter().map(words).collect()).unwrap_or_default()
}

fn run_with(
    root: &Path,
    run_dir: &Path,
    only_dpi: Option<&str>,
    recorded: &Recorded,
    analyse: fn(&mut Aligner, &PageJob) -> Tally,
) -> Result<Tally, String> {
    let refdir = root.join("reference");
    let dpi_tsv = std::fs::read_to_string(run_dir.join("dpi.tsv")).map_err(|e| format!("dpi.tsv: {e}"))?;
    let mut groups: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    for l in dpi_tsv.lines().filter(|l| !l.is_empty()) {
        let mut c = l.split('\t');
        let (Some(id), Some(dpi)) = (c.next(), c.next()) else { continue };
        groups.entry(dpi.parse().map_err(|_| "dpi.tsv: a dpi is not a number".to_owned())?).or_default().push(id.to_owned());
    }
    let mut total = Tally::default();
    for (dpi, ids) in &groups {
        if only_dpi.is_some_and(|d| d != dpi.to_string()) {
            continue;
        }
        let images: Vec<Vec<u8>> = ids
            .iter()
            .map(|id| std::fs::read(run_dir.join("jpg").join(format!("{id}.jpg"))).map_err(|e| format!("jpg of a page: {e}")))
            .collect::<Result<_, _>>()?;
        let recognise = |imgs: &[Vec<u8>]| vision::recognize_pages(imgs, &vision::Options::default(), vision::DEFAULT_WORKERS);
        let seen = orient::recognize_upright(&images, orient::Setting::Auto, &recognise);
        let dumps = load_dumps(&run_dir.join("diag").join("dump").join(dpi.to_string()));
        let rec = |sub: &str| {
            read_json(&run_dir.join(sub).join("json").join(format!("{dpi}.json"))).map(|v| expected_words(&v)).unwrap_or_default()
        };
        let (rec_a, rec_b, rec_c) = (rec("cfgA"), rec("cfgB"), rec("diag"));
        let missed_json = |name: &str| read_json(&run_dir.join("missed").join(name).join("json").join(format!("{dpi}.json")));
        let extras: Vec<(String, Vec<RecordedLines>)> =
            recorded.extra.iter().map(|n| (n.clone(), missed_json(n).map(|v| expected_words(&v)).unwrap_or_default())).collect();
        let cands: Vec<Vec<Cand>> =
            recorded.cands.as_deref().and_then(missed_json).map(|v| expected_cands(&v)).unwrap_or_default();
        let flat = |p: &Vec<Vec<(String, bool)>>| -> Vec<String> { p.iter().flatten().map(|(w, _)| w.clone()).collect() };
        let mut jobs: Vec<PageJob> = Vec::new();
        for (n, id) in ids.iter().enumerate() {
            let refs: Vec<RefTok> = crate::reference::load_tokens(&refdir, id)?.iter().flat_map(ref_tok_of_json).collect();
            jobs.push(PageJob {
                id: id.clone(),
                refs,
                vision: seen.pages.get(n).and_then(|p| p.as_ref().ok()).cloned(),
                dump: dumps.get(&(n + 1)).cloned().unwrap_or_default(),
                rec_a: rec_a
                    .get(n)
                    .map(|p| p.iter().map(|l| l.iter().map(|(w, _)| w.as_str()).collect::<Vec<_>>().join(" ")).collect()),
                rec_b: rec_b.get(n).cloned(),
                rec_check: rec_c.get(n).map(flat),
                dpi: *dpi,
                extra: extras
                    .iter()
                    .map(|(name, pages)| (name.clone(), pages.get(n).cloned()))
                    .chain(recorded.txt.iter().map(|name| (name.clone(), txt_lines(run_dir, name, id))))
                    .collect(),
                cands: recorded.cands.as_ref().and_then(|_| cands.get(n).cloned()),
            });
        }
        let tallies = crate::reference::par_map(&jobs, |j, al| analyse(al, j));
        for t in tallies {
            total.merge(t);
        }
        eprintln!("panel diag: dpi {dpi}: {} pages", jobs.len());
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form(said: Option<&str>, reference: &str) -> DigitError {
        classify_digit_error(said, reference)
    }

    #[test]
    fn digit_errors_are_classified_by_form() {
        assert_eq!(form(None, "123"), DigitError::Missing);
        assert_eq!(form(Some("1234"), "1,234"), DigitError::Punct(PunctKind::Comma));
        assert_eq!(form(Some("5.00"), "$5.00"), DigitError::Punct(PunctKind::Currency));
        assert_eq!(form(Some("12.5"), "12,5"), DigitError::Punct(PunctKind::Other), "a comma and a period at once");
        assert_eq!(form(Some("123"), "12-3"), DigitError::Punct(PunctKind::Hyphen));
        assert_eq!(form(Some("12/3"), "123"), DigitError::Punct(PunctKind::Slash));
        assert_eq!(form(Some("1O0"), "100"), DigitError::LetterDigit);
        assert_eq!(form(Some("l0O"), "100"), DigitError::LetterDigit);
        assert_eq!(form(Some("183"), "123"), DigitError::OneDigit);
        assert_eq!(form(Some("183"), "129"), DigitError::SeveralDigits);
        assert_eq!(form(Some("12"), "123"), DigitError::OneDropped);
        assert_eq!(form(Some("1234"), "123"), DigitError::OneDropped);
        // A part of the token, or more than the token.
        assert_eq!(form(Some("1,0"), "1,000"), DigitError::Split);
        assert_eq!(form(Some("1000"), "100"), DigitError::OneDropped);
        assert_eq!(form(Some("12345"), "345"), DigitError::Merge);
        assert_eq!(form(Some("1234567"), "345"), DigitError::Unrelated, "inside, not at an end");
        assert_eq!(form(Some("5"), "1234567"), DigitError::Unrelated);
        assert_eq!(form(Some("1234567"), "1234x6"), DigitError::Other);
        assert_eq!(form(Some("abc"), "123"), DigitError::NoDigit);
        assert_eq!(form(Some("--"), "123"), DigitError::NoDigit);
        // Letters and digits differ in place, and a symbol too: other.
        assert_eq!(form(Some("1O,0"), "100"), DigitError::Other);
    }

    #[test]
    fn who_was_right_names_the_reader_that_held_the_reference() {
        let alt = |t: &str, ovis, paddle| Alt { text: Some(t.into()), ovis, paddle };
        let alts = [alt("A", true, false), alt("B", false, true), alt("C", true, true)];
        assert_eq!(who_was_right("V", "V", &alts), Right::Vision);
        assert_eq!(who_was_right("A", "V", &alts), Right::Ovis);
        assert_eq!(who_was_right("B", "V", &alts), Right::Paddle);
        assert_eq!(who_was_right("C", "V", &alts), Right::Both);
        assert_eq!(who_was_right("D", "V", &alts), Right::Nobody);
        assert_eq!(who_was_right("D", "V", &[Alt { text: None, ovis: true, paddle: false }]), Right::Nobody);
    }

    #[test]
    fn a_loss_is_named_by_the_mechanism_that_stopped_it() {
        let ovis = Holders { ovis: true, paddle: false };
        let both = Holders { ovis: true, paddle: true };
        let c = |h, o, p, how| cause(h, o, p, how);
        assert!(c(ovis, RState::Ref, RState::Same, How::Dispute).contains("no quorum; paddle: class A, voted same as Vision"));
        assert!(
            c(ovis, RState::Discarded, RState::Ref, How::Dispute)
                .starts_with("no holder voted the reference text; ovis: reading discarded")
        );
        assert!(c(both, RState::Ref, RState::Ref, How::Count).contains("count rule"));
        assert!(c(both, RState::Ref, RState::Ref, How::Dissimilar).contains("not similar"));
        assert!(c(both, RState::Ref, RState::Ref, How::Vetoed).contains("moved text"));
        assert_eq!(c(both, RState::Ref, RState::Ref, How::Replace), "fixed by the pipeline");
        // The reading that did not hold the reference's text is no cause by itself.
        let c1 = c(ovis, RState::ClassB { voted_ref: true }, RState::NoReading, How::Dispute);
        assert!(c1.contains("re-ordered (class B)") && !c1.contains("paddle"));
        let c2 = c(both, RState::NoReading, RState::Ref, How::Dispute);
        assert!(c2.contains("ref voted by paddle alone") && c2.contains("ovis: no reading"));
        // The coarse form folds the not-aligned states into one.
        assert_eq!(
            coarse_cause(both, RState::Same, RState::Other, How::Dispute),
            "no holder voted the reference text; ovis: reading not aligned to the word; paddle: reading not aligned to the word"
        );
        assert_eq!(
            coarse_cause(both, RState::NoReading, RState::Ref, How::Dispute),
            "no quorum: paddle alone voted the reference text; ovis: call failed or cut off"
        );
        assert_eq!(coarse_cause(ovis, RState::Ref, RState::Ref, How::Count), "ref voted: count rule");
    }

    #[test]
    fn pages_without_a_summary_are_classed_by_their_ids() {
        let rows = summary_of_ids("rd_w2__defocus-harsh\t101\nrd_w2__clean\t101\nplain\t102\n");
        assert_eq!(rows.len(), 3);
        assert_eq!((rows[0]["kind"].as_str(), rows[0]["variant"].as_str()), ("rd_w2", "defocus"));
        assert_eq!(rows[1]["variant"], "clean");
        assert_eq!((rows[2]["kind"].as_str(), rows[2]["variant"].as_str()), ("plain", ""));
        assert_eq!(rows[2]["page_id"], "plain");
    }

    #[test]
    fn a_txt_run_is_read_by_page_id_as_lines_of_words() {
        let root = crate::testutil::temp_root("diag-txt-run");
        let dir = root.join("missed").join("half").join("txt");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("p1.txt"), "Pay 10\n\nDue  20\n").unwrap();
        let lines = txt_lines(&root, "half", "p1").unwrap();
        assert_eq!(lines.len(), 3, "an empty line stays a line without words");
        assert_eq!(lines[0], [("Pay".to_owned(), false), ("10".to_owned(), false)]);
        assert_eq!(lines[2], [("Due".to_owned(), false), ("20".to_owned(), false)]);
        assert!(txt_lines(&root, "half", "p2").is_none());
        assert!(txt_lines(&root, "other", "p1").is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn tallies_add_by_key_and_kind() {
        let mut a = Tally::default();
        a.add("x", Kind::Digits, 2);
        a.add("x", Kind::Word, 1);
        let mut b = Tally::default();
        b.add("x", Kind::Digits, 1);
        b.add("y", Kind::Punct, 4);
        a.merge(b);
        assert_eq!(a.table(), "x\t3\t1\t0\ny\t0\t0\t4\n");
    }

    #[test]
    fn a_reading_of_words_maps_its_tokens_back_to_the_words() {
        let words: Vec<String> = ["Total", ".....", "12", "end"].iter().map(|s| (*s).to_owned()).collect();
        let (rd, map) = reading_of(&words, &[0..3, 3..4]);
        assert_eq!(rd.texts(), ["Total", ".....", "12", "end"]);
        assert_eq!(map, [0..1, 1..2, 2..3, 3..4]);
        assert_eq!(rd.lines, [0..3, 3..4]);
        // A fill run glued to a word becomes tokens of its own, from one word.
        let words: Vec<String> = ["Contents.....1", "x"].iter().map(|s| (*s).to_owned()).collect();
        let (rd, map) = reading_of(&words, &[0..1, 1..2]);
        assert_eq!(rd.texts(), ["Contents", ".....", "1", "x"]);
        assert_eq!(map, [0..1, 0..1, 0..1, 1..2]);
    }
}
