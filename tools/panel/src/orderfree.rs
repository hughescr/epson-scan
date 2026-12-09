//! Order-free scoring: which reference tokens a reading has on the page, and
//! which of its tokens the reference does not have, whatever the order.
//!
//! [`crate::score`] places a reading on the reference in line order, so a
//! table that one reader reads by rows and another by columns costs the second
//! reader words it read correctly. This module counts the same reference
//! tokens as a multiset per page:
//!
//! - **recall**: a truth token is *present* if an unused token of the reading
//!   (readable, not `[?]`) has the same text; each reading token is used at
//!   most once, so two reference `10` need two readings of `10`;
//! - **precision**: a readable token of the reading is *unmatched* if it
//!   matched no reference token (truth or not) with an equal unused text, by
//!   the reading token's own kind.
//!
//! Which reference tokens count is the ordered score's choice
//! ([`crate::score::ref_tok_of_json`], [`crate::score::Role`]): truth
//! (settled, probable, ruled to a text, accepted) is scored; review tokens
//! (count, boundary, disputed) are reported apart against the panel's winner,
//! another reader, or neither; absent (single, ruled absent), filler and
//! ruled-unreadable tokens are not scored. A token whose text holds several
//! words counts once per word, as in the ordered score.
//!
//! Matching goes in this order, on the page:
//!
//! 1. truth tokens by equal text;
//! 2. the truth tokens still absent by a join of the same characters, as
//!    scand's aligner joins ([`scand::correct::Aligner`]: two or three words
//!    next to each other, in the reading's token order and among the
//!    reference's truth tokens, across line breaks): a merge (one reading
//!    token for several reference tokens, or for the two halves of a word
//!    hyphenated at a reference line end), a split (several reading tokens for
//!    one reference token), a line-end hyphen in the reading
//!    ([`crate::consensus::hyphen_join`]); every reference token of a join is
//!    present, counted apart as *joined*. A reference token that is present
//!    by an equal token only may give that token to another reference token
//!    of the same text that has none, when a merge then covers it;
//! 3. the tokens left over, on the reference tokens that are not truth:
//!    review tokens (the winner's text, then another reader's text), absent
//!    and unreadable-ruled tokens by their text, and filler tokens by any fill
//!    run ([`crate::consensus::is_filler`]). Such a token is neither a hit nor
//!    unmatched.
//!
//! Greedy: an exact match is made before any join (so a reading token that
//! equals one reference token is not kept for a split of two reading tokens
//! that would have matched one reference token). Reading tokens of equal text
//! are used once each, so on a page the equal-text matches of the ordered
//! score (one reading token per reference token as well) are at most these;
//! the joins are found by a simpler rule than the ordered placement's
//! alignment, so *present* may fall short of the ordered *correct* by a few
//! joined tokens (the tables show it as a negative "out of order").
//!
//! Limits: a multiset match can pair a reference token with an equal token
//! from another place on the page (a `10` in one cell for a `10` in another),
//! so recall is an upper estimate of the right word at the right box. A
//! reading token that is `[?]` is counted apart and is not unmatched.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::ops::Range;
use std::path::PathBuf;

use scand::correct::Aligner;

use crate::consensus::{Kind, hyphen_join, is_filler};
use crate::diag::Tally;
use crate::reading::Reading;
use crate::reference;
use crate::score::{RefTok, Role, Score, line_ids, page, ref_tok_of_json};

/// The longest join, as scand's aligner (`MAX_REGROUP`).
const MAX_REGROUP: usize = 3;

/// Counts of one page (or many, added). Per-kind arrays are indexed by
/// [`Kind::index`]: the reference token's kind for reference-side counts, the
/// reading token's kind for reading-side counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Free {
    /// Truth tokens, and of those present (joins included).
    pub truth: [u64; 3],
    pub present: [u64; 3],
    /// Of the present, through a join.
    pub joined: [u64; 3],
    /// Readable reading tokens, and where they went: a truth token, another
    /// kind of reference token, none.
    pub words: [u64; 3],
    pub on_truth: [u64; 3],
    pub on_other: [u64; 3],
    pub unmatched: [u64; 3],
    /// Reading tokens that hold `[?]`.
    pub unreadable_words: u64,
    /// Review tokens: total; the reading has the panel's winner text; another
    /// reader's text; neither; the winner is "nothing" (not scorable here).
    pub review: u64,
    pub review_winner: u64,
    pub review_other: u64,
    pub review_none: u64,
    pub review_nothing: u64,
    /// Absent tokens, and of those with an equal reading token left over.
    pub absent: u64,
    pub absent_read: u64,
    /// Ruled-unreadable and filler tokens (not scored).
    pub unreadable_refs: u64,
    pub filler_refs: u64,
    pub pages: u64,
    pub no_reading: u64,
}

impl Free {
    pub fn add(&mut self, o: &Self) {
        for k in 0..3 {
            self.truth[k] += o.truth[k];
            self.present[k] += o.present[k];
            self.joined[k] += o.joined[k];
            self.words[k] += o.words[k];
            self.on_truth[k] += o.on_truth[k];
            self.on_other[k] += o.on_other[k];
            self.unmatched[k] += o.unmatched[k];
        }
        self.unreadable_words += o.unreadable_words;
        self.review += o.review;
        self.review_winner += o.review_winner;
        self.review_other += o.review_other;
        self.review_none += o.review_none;
        self.review_nothing += o.review_nothing;
        self.absent += o.absent;
        self.absent_read += o.absent_read;
        self.unreadable_refs += o.unreadable_refs;
        self.filler_refs += o.filler_refs;
        self.pages += o.pages;
        self.no_reading += o.no_reading;
    }

    /// Every count under its key; a count that is not per kind is the first
    /// number.
    fn pairs(&self) -> Vec<(&'static str, [u64; 3])> {
        let s = |n: u64| [n, 0, 0];
        vec![
            ("truth", self.truth),
            ("present", self.present),
            ("joined", self.joined),
            ("words", self.words),
            ("on_truth", self.on_truth),
            ("on_other", self.on_other),
            ("unmatched", self.unmatched),
            ("unreadable_words", s(self.unreadable_words)),
            ("review", s(self.review)),
            ("review_winner", s(self.review_winner)),
            ("review_other", s(self.review_other)),
            ("review_none", s(self.review_none)),
            ("review_nothing", s(self.review_nothing)),
            ("absent", s(self.absent)),
            ("absent_read", s(self.absent_read)),
            ("unreadable_refs", s(self.unreadable_refs)),
            ("filler_refs", s(self.filler_refs)),
            ("pages", s(self.pages)),
            ("no_reading", s(self.no_reading)),
        ]
    }
}

/// What a reading token came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Use {
    Free,
    Truth,
    Other,
    Unreadable,
}

/// The reading's tokens and which are used.
struct Bag<'a> {
    state: Vec<Use>,
    by_text: HashMap<&'a str, Vec<usize>>,
}

impl<'a> Bag<'a> {
    fn new(rd: &'a Reading) -> Self {
        let mut by_text: HashMap<&str, Vec<usize>> = HashMap::new();
        let state = rd
            .toks
            .iter()
            .enumerate()
            .map(|(i, t)| {
                if t.unreadable {
                    Use::Unreadable
                } else {
                    by_text.entry(t.text.as_str()).or_default().push(i);
                    Use::Free
                }
            })
            .collect();
        Self { state, by_text }
    }

    /// Use an unused token with this text, for `to`.
    fn take(&mut self, text: &str, to: Use) -> Option<usize> {
        let list = self.by_text.get_mut(text)?;
        while let Some(j) = list.pop() {
            if self.state[j] == Use::Free {
                self.state[j] = to;
                return Some(j);
            }
        }
        None
    }

    fn all_free(&self, r: Range<usize>) -> bool {
        r.into_iter().all(|j| self.state[j] == Use::Free)
    }

    fn has(&self, text: &str) -> bool {
        self.by_text.get(text).is_some_and(|l| l.iter().any(|&j| self.state[j] == Use::Free))
    }
}

/// The order-free counts of one page and, per reference token, whether it is
/// a truth token present on the page.
pub fn page_free(refs: &[RefTok], rd: Option<&Reading>) -> (Free, Vec<bool>) {
    let mut f = Free { pages: 1, ..Free::default() };
    let mut present = vec![false; refs.len()];
    for t in refs {
        match t.role {
            Role::Truth => f.truth[t.kind.index()] += 1,
            Role::Review => f.review += 1,
            Role::Absent => f.absent += 1,
            Role::Unreadable => f.unreadable_refs += 1,
            Role::Filler => f.filler_refs += 1,
        }
    }
    let Some(rd) = rd else {
        f.no_reading = 1;
        for t in refs.iter().filter(|t| t.role == Role::Review) {
            if t.winner.is_some() {
                f.review_none += 1;
            } else {
                f.review_nothing += 1;
            }
        }
        return (f, present);
    };
    let mut bag = Bag::new(rd);
    let line = line_ids(refs);
    let truth: Vec<usize> = (0..refs.len()).filter(|&i| refs[i].role == Role::Truth && refs[i].text.is_some()).collect();
    let text = |i: usize| refs[i].text.as_deref().unwrap_or("");
    let mut joined = vec![false; refs.len()];

    // 1. Equal text.
    let mut via_equal = vec![false; refs.len()];
    for &i in &truth {
        if bag.take(text(i), Use::Truth).is_some() {
            present[i] = true;
            via_equal[i] = true;
        }
    }
    // 2a. Merges: one reading token for several reference tokens next to each
    // other among the truth tokens, in one reference line; or for the two
    // halves of a word hyphenated at a reference line end. A reference token
    // that is present only by an equal token may give that token to another
    // reference token of the same text that has none (the glued token covers
    // it instead), so a word is not lost to a page's other copy of it.
    let mut spare: HashMap<&str, Vec<usize>> = HashMap::new();
    for &i in truth.iter().filter(|&&i| !present[i]) {
        spare.entry(text(i)).or_default().push(i);
    }
    let mut spans: Vec<(String, Vec<usize>)> = Vec::new();
    for p in 0..truth.len() {
        for k in 2..=MAX_REGROUP.min(truth.len() - p) {
            let w = &truth[p..p + k];
            let key: String = w.iter().map(|&i| text(i)).collect();
            if bag.has(&key) {
                spans.push((key, w.to_vec()));
            }
        }
        if let Some(&next) = truth.get(p + 1)
            && line[next] != line[truth[p]]
            && let Some(word) = hyphen_join(text(truth[p]), text(next))
            && bag.has(&word)
        {
            spans.push((word, vec![truth[p], next]));
        }
    }
    for (key, w) in spans {
        if !bag.has(&key) || w.iter().any(|&i| present[i] && !via_equal[i]) {
            continue;
        }
        let mut moves: Vec<(usize, usize)> = Vec::new();
        let mut gain = w.iter().filter(|&&i| !present[i]).count();
        for &c in w.iter().filter(|&&i| present[i]) {
            let other = spare.get(text(c)).and_then(|l| {
                l.iter().rev().copied().find(|a| !present[*a] && !w.contains(a) && moves.iter().all(|m| m.1 != *a))
            });
            if let Some(a) = other {
                moves.push((c, a));
                gain += 1;
            }
        }
        if gain == 0 || bag.take(&key, Use::Truth).is_none() {
            continue;
        }
        for &c in &w {
            joined[c] |= !present[c];
            present[c] = true;
        }
        for (c, a) in moves {
            joined[c] = true;
            via_equal[c] = false;
            present[a] = true;
            via_equal[a] = true;
        }
    }
    // 2b. Splits and hyphens, on what is left.
    let absent_truth: Vec<usize> = truth.iter().copied().filter(|&i| !present[i]).collect();
    if !absent_truth.is_empty() {
        // Splits: several tokens of one reading line for one reference token.
        let want: HashSet<&str> = absent_truth.iter().map(|&i| text(i)).collect();
        let mut windows: HashMap<String, Vec<Range<usize>>> = HashMap::new();
        for s in 0..rd.len() {
            for k in 2..=MAX_REGROUP.min(rd.len() - s) {
                let w = s..s + k;
                let key: String = w.clone().map(|j| rd.toks[j].text.as_str()).collect();
                if want.contains(key.as_str()) && bag.all_free(w.clone()) {
                    windows.entry(key).or_default().push(w);
                }
            }
        }
        for &i in &absent_truth {
            let Some(list) = windows.get_mut(text(i)) else { continue };
            while let Some(w) = list.pop() {
                if bag.all_free(w.clone()) {
                    w.for_each(|j| bag.state[j] = Use::Truth);
                    present[i] = true;
                    joined[i] = true;
                    break;
                }
            }
        }
        // A line-end hyphen in the reading: `infor-` ends a line, `mation`
        // starts the next.
        let mut by_text: HashMap<&str, Vec<usize>> = HashMap::new();
        for &i in absent_truth.iter().filter(|&&i| !present[i]) {
            by_text.entry(text(i)).or_default().push(i);
        }
        for pair in rd.lines.windows(2) {
            let (a, c) = (pair[0].end - 1, pair[1].start);
            if !bag.all_free(a..a + 1) || !bag.all_free(c..c + 1) {
                continue;
            }
            let Some(word) = hyphen_join(&rd.toks[a].text, &rd.toks[c].text) else { continue };
            let found = by_text.get_mut(word.as_str()).and_then(|l| {
                while let Some(i) = l.pop() {
                    if !present[i] {
                        return Some(i);
                    }
                }
                None
            });
            if let Some(i) = found {
                bag.state[a] = Use::Truth;
                bag.state[c] = Use::Truth;
                present[i] = true;
                joined[i] = true;
            }
        }
    }
    for &i in &truth {
        let k = refs[i].kind.index();
        f.present[k] += u64::from(present[i]);
        f.joined[k] += u64::from(joined[i]);
    }
    // 3. What is left, on the tokens that are not truth.
    for t in refs.iter().filter(|t| t.role == Role::Review) {
        match (t.winner.as_deref(), t.text.as_deref()) {
            (Some(w), _) => {
                if bag.take(w, Use::Other).is_some() {
                    f.review_winner += 1;
                } else if t.others.iter().any(|o| bag.take(o, Use::Other).is_some()) {
                    f.review_other += 1;
                } else {
                    f.review_none += 1;
                }
            }
            (None, best) => {
                f.review_nothing += 1;
                if let Some(x) = best {
                    bag.take(x, Use::Other);
                }
            }
        }
    }
    for t in refs.iter().filter(|t| matches!(t.role, Role::Absent | Role::Unreadable)) {
        let hit = t.text.as_deref().is_some_and(|x| bag.take(x, Use::Other).is_some());
        f.absent_read += u64::from(hit && t.role == Role::Absent);
    }
    let mut blanks: Vec<usize> = (0..rd.len()).filter(|&j| bag.state[j] == Use::Free && is_filler(&rd.toks[j].text)).collect();
    for _ in refs.iter().filter(|t| t.role == Role::Filler) {
        let Some(j) = blanks.pop() else { break };
        bag.state[j] = Use::Other;
    }
    for (j, t) in rd.toks.iter().enumerate() {
        if t.unreadable {
            f.unreadable_words += 1;
            continue;
        }
        let k = Kind::of(&t.text).index();
        f.words[k] += 1;
        match bag.state[j] {
            Use::Truth => f.on_truth[k] += 1,
            Use::Other => f.on_other[k] += 1,
            Use::Free | Use::Unreadable => f.unmatched[k] += 1,
        }
    }
    (f, present)
}

/// One reading of one page, scored both ways.
#[derive(Debug, Clone)]
pub struct PageResult {
    pub score: Score,
    pub free: Free,
    /// Per reference token: a truth token present on the page.
    pub present: Vec<bool>,
}

/// Score a reading on a page ordered ([`page`]) and order-free.
pub fn read_page(al: &mut Aligner, refs: &[RefTok], rd: Option<&Reading>) -> PageResult {
    let score = page(al, refs, rd);
    let (free, present) = page_free(refs, rd);
    PageResult { score, free, present }
}

fn bump(t: &mut Tally, key: String, v: [u64; 3]) {
    let e = t.0.entry(key).or_default();
    for k in 0..3 {
        e[k] += v[k];
    }
}

/// Put one reader's page into a tally under `name/`.
pub fn put(t: &mut Tally, name: &str, r: &PageResult) {
    t.score(&format!("{name}/ord"), &r.score);
    for (key, v) in
        [("words", r.score.words), ("extra", r.score.extra), ("on_absent", r.score.on_absent), ("joined", r.score.joined)]
    {
        bump(t, format!("{name}/ord/{key}"), [v, 0, 0]);
    }
    for (key, v) in r.free.pairs() {
        bump(t, format!("{name}/free/{key}"), v);
    }
}

/// Put the union of the readers' presence (a truth token present in any of
/// them) under `name/union/`.
pub fn put_union(t: &mut Tally, name: &str, refs: &[RefTok], readers: &[&PageResult]) {
    let (mut truth, mut present) = ([0; 3], [0; 3]);
    for (i, r) in refs.iter().enumerate().filter(|(_, r)| r.role == Role::Truth) {
        let k = r.kind.index();
        truth[k] += 1;
        present[k] += u64::from(readers.iter().any(|x| x.present[i]));
    }
    bump(t, format!("{name}/union/truth"), truth);
    bump(t, format!("{name}/union/present"), present);
}

// ---- the tables ---------------------------------------------------------------------------------

fn get(t: &Tally, key: &str) -> [u64; 3] {
    t.0.get(key).copied().unwrap_or_default()
}

fn pct(n: u64, d: u64) -> String {
    if d == 0 { "-".into() } else { format!("{:.1}", 100.0 * n as f64 / d as f64) }
}

/// `[all, digits, word, punct]` of a per-kind count.
fn four(v: [u64; 3]) -> [u64; 4] {
    [v.iter().sum(), v[Kind::Digits.index()], v[Kind::Word.index()], v[Kind::Punct.index()]]
}

const KINDS: [&str; 4] = ["all", "digit", "word", "punct"];

/// The tables of one tally: the readers side by side, the derived counts, the
/// union ceilings, and what the reference's other tokens took.
pub fn render(t: &Tally, readers: &[String], unions: &[String]) -> String {
    let mut s = String::new();
    let c = |n: &str, what: &str| four(get(t, &format!("{n}/{what}")));
    let _ = writeln!(s, "ordered score and order-free recall, side by side (truth tokens; reading tokens)");
    let _ = writeln!(
        s,
        "{:<14} {:>8} {:>8} | {:>7} {:>7} | {:>7} {:>7} | {:>9} {:>6} {:>9} {:>6}",
        "reader", "truth", "digit", "ord%", "ord-dg%", "free%", "free-dg%", "unm all", "% rd", "unm digit", "% rd"
    );
    for n in readers {
        let (truth, correct) = (c(n, "ord/truth"), c(n, "ord/correct"));
        let (present, words, unm) = (c(n, "free/present"), c(n, "free/words"), c(n, "free/unmatched"));
        let _ = writeln!(
            s,
            "{n:<14} {:>8} {:>8} | {:>7} {:>7} | {:>7} {:>7} | {:>9} {:>6} {:>9} {:>6}",
            truth[0],
            truth[1],
            pct(correct[0], truth[0]),
            pct(correct[1], truth[1]),
            pct(present[0], truth[0]),
            pct(present[1], truth[1]),
            unm[0],
            pct(unm[0], words[0]),
            unm[1],
            pct(unm[1], words[1]),
        );
    }
    let _ = writeln!(s, "\nderived, per reader and kind of reference token (unmatched: by the reading token's kind)");
    let _ = writeln!(
        s,
        "{:<14} {:<6} {:>8} {:>10} {:>10} {:>10} {:>10} {:>9} {:>9}",
        "reader", "kind", "truth", "in order", "out of ord", "absent", "unmatched", "rd words", "unm %rd"
    );
    for n in readers {
        let (truth, correct) = (c(n, "ord/truth"), c(n, "ord/correct"));
        let (present, words, unm) = (c(n, "free/present"), c(n, "free/words"), c(n, "free/unmatched"));
        for (k, name) in KINDS.iter().enumerate() {
            let _ = writeln!(
                s,
                "{n:<14} {name:<6} {:>8} {:>10} {:>10} {:>10} {:>10} {:>9} {:>9}",
                truth[k],
                correct[k],
                i128::from(present[k]) - i128::from(correct[k]),
                truth[k] - present[k].min(truth[k]),
                unm[k],
                words[k],
                pct(unm[k], words[k]),
            );
        }
    }
    if !unions.is_empty() {
        let _ = writeln!(s, "\nceilings: truth tokens present in any of the readers (order-free)");
        let _ = writeln!(s, "{:<28} {:<6} {:>8} {:>10} {:>8}", "readers", "kind", "truth", "present", "%");
        for u in unions {
            let (truth, present) = (c(u, "union/truth"), c(u, "union/present"));
            for (k, name) in KINDS.iter().enumerate() {
                let _ = writeln!(s, "{u:<28} {name:<6} {:>8} {:>10} {:>8}", truth[k], present[k], pct(present[k], truth[k]));
            }
        }
    }
    let _ = writeln!(s, "\nthe reference's other tokens, and the reading's other tokens (counts)");
    let _ = writeln!(
        s,
        "{:<14} {:>6} {:>6} | {:>7} {:>7} {:>7} {:>7} {:>7} | {:>7} {:>7} | {:>8} {:>8} {:>8} {:>8} {:>8}",
        "reader",
        "pages",
        "no rd",
        "review",
        "=winner",
        "=other",
        "=neither",
        "nothing",
        "absent",
        "abs rd",
        "rd [?]",
        "on other",
        "joined",
        "ord-jnd",
        "ord-xtra"
    );
    for n in readers {
        let f = |k: &str| get(t, &format!("{n}/free/{k}"))[0];
        let all = |k: &str| c(n, k)[0];
        let _ = writeln!(
            s,
            "{n:<14} {:>6} {:>6} | {:>7} {:>7} {:>7} {:>7} {:>7} | {:>7} {:>7} | {:>8} {:>8} {:>8} {:>8} {:>8}",
            f("pages"),
            f("no_reading"),
            f("review"),
            f("review_winner"),
            f("review_other"),
            f("review_none"),
            f("review_nothing"),
            f("absent"),
            f("absent_read"),
            f("unreadable_words"),
            all("free/on_other"),
            all("free/joined"),
            all("ord/joined"),
            all("ord/extra"),
        );
    }
    s
}

/// A table of groups (`dim=value`), per dim: pages, digit truth, and per
/// reader the ordered and order-free digit and all-token rates.
pub fn render_groups(groups: &BTreeMap<String, Tally>, readers: &[String]) -> String {
    let mut s = String::new();
    let mut head = format!("{:<28} {:>6} {:>8} {:>8}", "", "pages", "truth", "digit");
    for n in readers {
        let _ = write!(head, " | {n:^31}");
    }
    let sub = format!(
        "{:<28} {:>6} {:>8} {:>8}{}",
        "",
        "",
        "",
        "",
        readers.iter().map(|_| " |  ord%  free%  ord-dg% free-dg%").collect::<String>()
    );
    let mut last = "";
    for (g, t) in groups {
        let (dim, value) = g.split_once('=').unwrap_or(("", g));
        if dim != last {
            let _ = writeln!(s, "\nby {dim}:\n{head}\n{sub}");
            last = dim;
        }
        let pages = get(t, &format!("{}/free/pages", readers[0]))[0];
        let truth = four(get(t, &format!("{}/ord/truth", readers[0])));
        let _ = write!(s, "{value:<28} {pages:>6} {:>8} {:>8}", truth[0], truth[1]);
        for n in readers {
            let (tr, co, pr) = (
                four(get(t, &format!("{n}/ord/truth"))),
                four(get(t, &format!("{n}/ord/correct"))),
                four(get(t, &format!("{n}/free/present"))),
            );
            let _ = write!(
                s,
                " | {:>6} {:>6} {:>7} {:>8}",
                pct(co[0], tr[0]),
                pct(pr[0], tr[0]),
                pct(co[1], tr[1]),
                pct(pr[1], tr[1])
            );
        }
        let _ = writeln!(s);
    }
    s
}

/// The definitions the tables use, for the head of the output.
pub const DEFINITIONS: &str = "\
ord: the ordered score of `panel score` (a reading placed on the reference in line order).
free: order-free, per page as a multiset. A truth token is present if an unused readable reading token has its text
(or a join of the same characters: split, merge, line-end hyphen); each reading token is used once.
unmatched: a readable reading token that matched no reference token (truth or not) with an equal unused text.
in order = ordered correct; out of order = present - ordered correct; absent = truth - present.
review tokens are reported apart (the reading has the panel's winner, another reader's text, or neither), absent
(single, ruled absent), ruled-unreadable and filler tokens are not scored; [?] reading tokens are counted apart.
";

/// Score the `<page_id>.txt` files of each reader folder against the
/// reference under `refdir`, over the pages of its summary: ordered and
/// order-free side by side, for all pages and by page class.
pub fn run_dirs(refdir: &std::path::Path, readers: &[(String, PathBuf)], unions: &[Vec<String>]) -> Result<String, String> {
    let names: Vec<String> = readers.iter().map(|r| r.0.clone()).collect();
    for u in unions {
        if let Some(bad) = u.iter().find(|n| !names.contains(n)) {
            return Err(format!("--union names a reader that is not given: {bad}"));
        }
    }
    let summary = reference::load_summary(refdir)?;
    let pages: Vec<(HashMap<String, String>, Vec<RefTok>)> = summary
        .into_iter()
        .map(|row| {
            let id = row.get("page_id").cloned().unwrap_or_default();
            let toks = reference::load_tokens(refdir, &id)?.iter().flat_map(ref_tok_of_json).collect();
            Ok((row, toks))
        })
        .collect::<Result<_, String>>()?;
    let union_names: Vec<String> = unions.iter().map(|u| u.join("+")).collect();
    let mut unparsed = vec![0_u64; readers.len()];
    let per_page: Vec<(Tally, Vec<bool>)> = reference::par_map(&pages, |(row, refs), al| {
        let id = row.get("page_id").map_or("", String::as_str);
        let mut t = Tally::default();
        let mut results: Vec<PageResult> = Vec::new();
        let mut bad = Vec::new();
        for (name, dir) in readers {
            let rd = std::fs::read_to_string(dir.join(format!("{id}.txt"))).ok().map(|x| Reading::parse(&x));
            bad.push(matches!(rd, Some(Err(_))));
            let r = read_page(al, refs, rd.and_then(Result::ok).as_ref());
            put(&mut t, name, &r);
            results.push(r);
        }
        for (u, nm) in unions.iter().zip(&union_names) {
            let sel: Vec<&PageResult> = u.iter().filter_map(|n| names.iter().position(|x| x == n)).map(|p| &results[p]).collect();
            put_union(&mut t, nm, refs, &sel);
        }
        bump(&mut t, "pages".into(), [1, 0, 0]);
        (t, bad)
    });
    let mut groups: BTreeMap<String, Tally> = BTreeMap::new();
    let mut total = Tally::default();
    for ((row, _), (t, bad)) in pages.iter().zip(per_page) {
        for (u, b) in unparsed.iter_mut().zip(&bad) {
            *u += u64::from(*b);
        }
        for dim in ["hw_label", "dpi_band", "orientation", "kind", "hw_grade"] {
            groups.entry(format!("{dim}={}", row.get(dim).map_or("", String::as_str))).or_default().merge(t.clone());
        }
        total.merge(t);
    }
    let mut out = format!("{DEFINITIONS}pages: {}; readings that could not be parsed, per reader: ", pages.len());
    for (n, u) in names.iter().zip(&unparsed) {
        let _ = write!(out, "{n} {u}  ");
    }
    out.push_str("\n\n");
    out.push_str(&render(&total, &names, &union_names));
    out.push_str(&render_groups(&groups, &names));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rt(text: &str, role: Role) -> RefTok {
        RefTok {
            role,
            text: Some(text.into()),
            winner: Some(text.into()),
            others: vec![],
            kind: Kind::of(text),
            starts_line: false,
        }
    }

    /// Truth tokens of the lines of `text`.
    fn lines(text: &str) -> Vec<RefTok> {
        let mut out = Vec::new();
        for l in text.lines() {
            for (k, w) in l.split_whitespace().enumerate() {
                out.push(RefTok { starts_line: k == 0, ..rt(w, Role::Truth) });
            }
        }
        out
    }

    fn free(refs: &[RefTok], reading: &str) -> Free {
        page_free(refs, Some(&Reading::parse(reading).unwrap())).0
    }

    #[test]
    fn a_table_read_by_columns_is_present_though_not_in_order() {
        let refs = lines("regular 10\novertime 20\nholiday 30");
        let col = "regular\novertime\nholiday\n10\n20\n30";
        let f = free(&refs, col);
        assert_eq!((f.truth, f.present, f.unmatched), ([3, 3, 0], [3, 3, 0], [0, 0, 0]));
        // However the ordered score places it, present is not less.
        let r = read_page(&mut Aligner::new(), &refs, Some(&Reading::parse(col).unwrap()));
        assert!(r.free.present.iter().sum::<u64>() >= r.score.correct_all());
        assert_eq!(r.free.present, [3, 3, 0]);
    }

    #[test]
    fn a_token_is_used_once() {
        // Two reference 10s, one reading of it; the reading's two extra 7s.
        let refs = lines("10 10 a");
        let f = free(&refs, "a 10 7 7");
        assert_eq!((f.truth, f.present), ([2, 1, 0], [1, 1, 0]));
        assert_eq!(f.words, [3, 1, 0]);
        assert_eq!((f.on_truth, f.unmatched), ([1, 1, 0], [2, 0, 0]));
    }

    #[test]
    fn unmatched_reading_tokens_are_counted_by_their_own_kind() {
        let refs = lines("Pay 100");
        let f = free(&refs, "Pay 1OO 100.5 --");
        assert_eq!(f.present, [0, 1, 0]);
        // 1OO has a letter: a word; 100.5 a digit token; -- punct.
        assert_eq!(f.unmatched, [1, 1, 1]);
        assert_eq!(
            f.words.iter().sum::<u64>(),
            f.on_truth.iter().sum::<u64>() + f.on_other.iter().sum::<u64>() + f.unmatched.iter().sum::<u64>()
        );
    }

    #[test]
    fn joins_make_every_reference_token_present() {
        // A split, a merge and a hyphen on each side.
        let refs = lines("Jan 10,507\ncan not\ninfor-\nmation\nrecord");
        let f = free(&refs, "Jan 10, 507 cannot information re-\ncord");
        assert_eq!(f.truth.iter().sum::<u64>(), 7);
        assert_eq!(f.present.iter().sum::<u64>(), 7, "{f:?}");
        assert_eq!(f.joined.iter().sum::<u64>(), 6);
        assert_eq!(f.unmatched.iter().sum::<u64>(), 0);
        // As in the ordered placement, a join may cross a line break of the
        // reading or of the reference; tokens that are not next to each other
        // do not join.
        let g = free(&lines("10,507"), "10,\n507");
        assert_eq!((g.present, g.joined, g.unmatched), ([1, 0, 0], [1, 0, 0], [0, 0, 0]));
        let g = free(&lines("can\nnot"), "cannot");
        assert_eq!(g.present, [0, 2, 0]);
        let g = free(&lines("can\nnot"), "can x not");
        assert_eq!((g.present, g.unmatched), ([0, 2, 0], [0, 1, 0]));
        let g = free(&lines("10,507"), "10, x 507");
        assert_eq!(g.present, [0, 0, 0]);
        // A hyphen that does not end a line is no join.
        let g = free(&lines("infor- mation"), "information");
        assert_eq!(g.present, [0, 0, 0]);
    }

    #[test]
    fn an_exact_match_is_made_before_a_join() {
        let refs = lines("507 10,507");
        // The reading's 507 goes to the reference's 507; "10," is left.
        let f = free(&refs, "10, 507");
        assert_eq!((f.present, f.joined), ([1, 0, 0], [0, 0, 0]));
        assert_eq!(f.unmatched, [1, 0, 0]);
    }

    #[test]
    fn a_glued_word_is_not_lost_to_another_copy_of_a_word_in_it() {
        // The reading has "Form" once on its own and once glued to a number:
        // the glued one covers the first reference "Form", the lone one the
        // second, whichever reference "Form" an equal match would take first.
        let refs = lines("1545-0110 Form\nForm");
        let f = free(&refs, "1545-0110Form Form");
        assert_eq!((f.present, f.joined, f.unmatched), ([1, 2, 0], [1, 1, 0], [0, 0, 0]), "{f:?}");
        // Without the lone copy the glued one still covers its two words.
        let g = free(&refs, "1545-0110Form");
        assert_eq!((g.present, g.joined), ([1, 1, 0], [1, 1, 0]));
    }

    #[test]
    fn roles_that_are_not_truth_are_reported_apart() {
        let mut review = rt("Smith", Role::Review);
        review.others = vec!["Srnith".into()];
        let nothing = RefTok { winner: None, text: Some("fee".into()), ..rt("fee", Role::Review) };
        let mut refs = vec![rt("Pay", Role::Truth), review, rt("ghost", Role::Absent), rt("______", Role::Filler), nothing];
        refs.push(rt("[x]", Role::Unreadable));
        // Pay is truth; Srnith is a reader's text; ghost is read; a blank of
        // another length is not extra; fee has no scorable winner; zebra is
        // unmatched; [?] is apart.
        let f = free(&refs, "Pay Srnith ghost ___ fee zebra [?]");
        assert_eq!((f.review, f.review_winner, f.review_other, f.review_none, f.review_nothing), (2, 0, 1, 0, 1));
        assert_eq!((f.absent, f.absent_read, f.filler_refs, f.unreadable_refs), (1, 1, 1, 1));
        assert_eq!(f.unreadable_words, 1);
        assert_eq!(f.unmatched, [0, 1, 0], "only zebra");
        assert_eq!(f.present, [0, 1, 0]);
        // Without the other tokens' words, they are none.
        let g = free(&refs, "Pay");
        assert_eq!((g.review_winner, g.review_other, g.review_none, g.absent_read), (0, 0, 1, 0));
        // A reading with no word has them all missing, and no unmatched.
        let (n, present) = page_free(&refs, None);
        assert_eq!((n.no_reading, n.present, n.review_none, n.review_nothing), (1, [0, 0, 0], 1, 1));
        assert!(present.iter().all(|p| !p));
    }

    #[test]
    fn folders_are_scored_both_ways_by_page_class() {
        let root = crate::testutil::temp_root("orderfree-dirs");
        let (refdir, by_rows, by_columns) = (root.join("reference"), root.join("rows"), root.join("columns"));
        for d in [&refdir, &by_rows, &by_columns] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(
            refdir.join("summary.tsv"),
            "page_id\tdpi_band\thw_grade\torientation\tkind\thw_label\np1\t<=100\tnone\tupright\tx\tnone\n",
        )
        .unwrap();
        let tok = |text: &str, line_start: bool, kind: &str| {
            format!(r#"{{"class":"ruled","text":"{text}","in_text":true,"line_start":{line_start},"kind":"{kind}","cands":[]}}"#)
        };
        let toks = [tok("Pay", true, "word"), tok("10", false, "digits"), tok("Due", true, "word"), tok("20", false, "digits")];
        std::fs::write(refdir.join("p1.tokens.jsonl"), toks.join("\n")).unwrap();
        std::fs::write(by_rows.join("p1.txt"), "Pay 10\nDue 20\nzz").unwrap();
        std::fs::write(by_columns.join("p1.txt"), "Pay\nDue\n10\n20").unwrap();
        let readers = [("rows".to_owned(), by_rows), ("columns".to_owned(), by_columns)];
        let out = run_dirs(&refdir, &readers, &[vec!["rows".into(), "columns".into()]]).unwrap();
        // Both have all four tokens present; the rows reading has one unmatched word.
        let line = |name: &str| out.lines().find(|l| l.starts_with(name)).unwrap().to_owned();
        assert!(line("rows ").contains("100.0"), "{out}");
        assert!(line("columns ").contains("100.0"), "{out}");
        assert!(out.contains("by dpi_band:") && out.contains("<=100"), "{out}");
        assert!(run_dirs(&refdir, &readers, &[vec!["nobody".into()]]).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_ordered_score_cannot_exceed_presence() {
        // A reading with words in the reference's order but a spaced digit
        // group the ordered score joins: present covers every correct token.
        for reading in ["Jan 10, 507 due", "due 10,507 Jan", "Jan\n10,507\ndue", "Jan due"] {
            let refs = lines("Jan 10,507 due");
            let r = read_page(&mut Aligner::new(), &refs, Some(&Reading::parse(reading).unwrap()));
            assert!(r.free.present.iter().sum::<u64>() >= r.score.correct_all(), "{reading}");
            assert_eq!(r.present.iter().filter(|p| **p).count() as u64, r.free.present.iter().sum::<u64>(), "{reading}");
        }
    }

    #[test]
    fn a_union_counts_a_token_present_in_any_reader() {
        let refs = lines("a 10 b 20");
        let one = read_page(&mut Aligner::new(), &refs, Some(&Reading::parse("a 10").unwrap()));
        let two = read_page(&mut Aligner::new(), &refs, Some(&Reading::parse("20 b").unwrap()));
        let mut t = Tally::default();
        put_union(&mut t, "u", &refs, &[&one, &two]);
        assert_eq!(get(&t, "u/union/truth"), [2, 2, 0]);
        assert_eq!(get(&t, "u/union/present"), [2, 2, 0]);
        let mut t = Tally::default();
        put_union(&mut t, "u", &refs, &[&one]);
        assert_eq!(get(&t, "u/union/present"), [1, 1, 0]);
    }

    #[test]
    fn the_tables_derive_from_the_counts() {
        let refs = lines("a 10\nb 20");
        let r = read_page(&mut Aligner::new(), &refs, Some(&Reading::parse("b 20\na 10 zz").unwrap()));
        let mut t = Tally::default();
        put(&mut t, "x", &r);
        let table = render(&t, &["x".to_owned()], &[]);
        assert!(table.contains("x "), "{table}");
        // Every truth token is in order, out of order or absent.
        let (tr, co, pr) = (four(get(&t, "x/ord/truth")), four(get(&t, "x/ord/correct")), four(get(&t, "x/free/present")));
        assert_eq!(tr[0], 4);
        assert!(co[0] <= pr[0] && pr[0] <= tr[0]);
        assert_eq!(get(&t, "x/free/unmatched"), [0, 1, 0]);
    }
}
