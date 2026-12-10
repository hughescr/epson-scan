//! Speculative decoding: the decoder's verify rounds
//! ([`crate::text::Decoder`]) take proposals from one of two places.
//!
//! - Live ([`Live`], `ReadOptions::live`; what `ovis-serve` runs when a
//!   request asks for it): each page's proposals are drafted while it
//!   decodes, from its hint text and its own output
//!   ([`lookup_draft::live`]), with up to [`LIVE_K`] proposals per round
//!   while at most [`LIVE_MAX_PAGES`] pages decode together, plain steps
//!   while more do.
//! - Replayed ([`Replay`], `ReadOptions::spec`, developer option): the
//!   proposals a drafter would make, dumped offline by `panel draft
//!   --dump-drafts`, so that a round's cost and its exactness can be
//!   measured on fixed proposals.
//!
//! Either way the tokens are those of plain decode.
//!
//! File format (text, one file per draft length `k`):
//!
//! ```text
//! ovis-drafts 1
//! k 3
//! drafter combined c=4 m=2 no-markup
//! page <page id> <token count>
//! <n> <id> [<id> ...]
//! ...
//! ```
//!
//! After the header, each `page` line starts a page (ids are unique; the
//! token count is the page's output length when the drafts were made, at
//! most [`MAX_PAGE_TOKENS`]); each line after it is the proposal for the
//! page's next tokens when it has `n` output tokens (`n` ascending, `n` <
//! the token count, 1 to `k` ids). `k` is 1 to [`MAX_K`]. A position without
//! a line has no proposal. Proposals are only hints: the decoder keeps the
//! tokens it verifies, whatever the file says.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// Longest proposal a verify round takes: each slot holds `k` state banks
/// ([`crate::text::Slots::with_banks`]), and `k + 1` rows per page must fit
/// a round ([`crate::text::MAX_ROUND_ROWS`]).
pub const MAX_K: usize = 4;

/// Largest page token count a drafts file may give: the model card's output
/// limit ([`crate::ReadOptions::max_tokens`]'s default). No page decodes
/// past it, so no proposal past it is ever read.
pub const MAX_PAGE_TOKENS: usize = 16_384;

/// `Ok(k)` if verify rounds support `k` proposals per round (1 to [`MAX_K`]).
pub fn check_k(k: usize) -> Result<usize, String> {
    if (1..=MAX_K).contains(&k) { Ok(k) } else { Err(format!("verify rounds take 1 to {MAX_K} proposals per round, not {k}")) }
}

/// One page's proposals by output position.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Drafts {
    by_pos: Vec<Vec<i32>>,
}

impl Drafts {
    /// `by_pos[n]`: the proposal when the page has `n` output tokens.
    pub fn new(by_pos: Vec<Vec<i32>>) -> Drafts {
        Drafts { by_pos }
    }

    /// The proposal when the page has `n` output tokens (empty: none).
    pub fn at(&self, n: usize) -> &[i32] {
        self.by_pos.get(n).map_or(&[], Vec::as_slice)
    }
}

/// A parsed drafts file.
#[derive(Debug, Clone, Default)]
pub struct DraftFile {
    /// Longest proposal.
    pub k: usize,
    /// The drafter that made the proposals.
    pub drafter: String,
    /// Proposals by page id.
    pub pages: HashMap<String, Arc<Drafts>>,
}

/// Parses a drafts file (module docs).
pub fn parse(text: &str) -> Result<DraftFile, String> {
    let mut lines = text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty());
    let mut next = |what: &str| lines.next().map(|(i, l)| (i + 1, l)).ok_or_else(|| format!("drafts: missing {what}"));
    let (_, magic) = next("header")?;
    if magic.trim() != "ovis-drafts 1" {
        return Err(format!("drafts: not an `ovis-drafts 1` file (first line {magic:?})"));
    }
    let (i, kl) = next("k line")?;
    let k: usize = kl.strip_prefix("k ").and_then(|v| v.trim().parse().ok()).ok_or(format!("drafts line {i}: want `k N`"))?;
    check_k(k).map_err(|e| format!("drafts line {i}: {e}"))?;
    let (i, dl) = next("drafter line")?;
    let drafter = dl.strip_prefix("drafter ").ok_or(format!("drafts line {i}: want `drafter NAME`"))?.trim().to_owned();
    let mut f = DraftFile { k, drafter, pages: HashMap::new() };
    // The page being read: id, token count, proposals so far.
    let mut cur: Option<(String, usize, Vec<Vec<i32>>)> = None;
    let finish = |f: &mut DraftFile, cur: Option<(String, usize, Vec<Vec<i32>>)>| {
        if let Some((id, _, by_pos)) = cur {
            f.pages.insert(id, Arc::new(Drafts::new(by_pos)));
        }
    };
    while let Ok((i, line)) = next("") {
        let mut it = line.split_ascii_whitespace();
        let first = it.next().unwrap_or_default();
        if first == "page" {
            let id = it.next().ok_or(format!("drafts line {i}: `page` without an id"))?.to_owned();
            let n: usize = it.next().and_then(|v| v.parse().ok()).ok_or(format!("drafts line {i}: `page {id}` without a token count"))?;
            if n > MAX_PAGE_TOKENS {
                return Err(format!("drafts line {i}: page {id}: {n} tokens is over the limit of {MAX_PAGE_TOKENS}"));
            }
            if f.pages.contains_key(&id) || cur.as_ref().is_some_and(|c| c.0 == id) {
                return Err(format!("drafts line {i}: page {id} appears twice"));
            }
            finish(&mut f, cur.take());
            cur = Some((id, n, Vec::new()));
            continue;
        }
        let (id, n, by_pos) = cur.as_mut().ok_or(format!("drafts line {i}: a proposal before any `page` line"))?;
        let pos: usize = first.parse().map_err(|_| format!("drafts line {i}: bad position {first:?}"))?;
        let ids: Vec<i32> = it.map(str::parse).collect::<Result<_, _>>().map_err(|_| format!("drafts line {i}: bad token id"))?;
        if pos >= *n || pos < by_pos.len() || ids.is_empty() || ids.len() > k || ids.iter().any(|&t| t < 0) {
            return Err(format!("drafts line {i}: page {id}: position {pos} out of order or past {n}, or 1..={k} non-negative ids wanted"));
        }
        by_pos.resize(pos, Vec::new());
        by_pos.push(ids);
    }
    finish(&mut f, cur);
    Ok(f)
}

/// Verify rounds with replayed proposals for a job
/// ([`crate::ReadOptions::spec`]): up to `k` proposals per round, and each
/// page's proposals (same order as the images; `None`: none, every round of
/// that page is one row).
#[derive(Clone)]
pub struct Replay {
    pub k: usize,
    pub pages: Vec<Option<Arc<Drafts>>>,
}

impl std::fmt::Debug for Replay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let with = self.pages.iter().filter(|p| p.is_some()).count();
        write!(f, "Replay {{ k: {}, pages: {} ({with} with proposals) }}", self.k, self.pages.len())
    }
}

/// Proposals per round of live verify rounds ([`Live`]): of k = 2, 3 and 4,
/// 3 decoded fastest at one and two pages (ARCHITECTURE.md section 3.7).
pub const LIVE_K: usize = 3;

/// Most pages decoding together in live verify rounds ([`Live`]); with
/// more, plain steps (a round of 4 pages gained about 1.28x, the margin
/// past it is unmeasured and the round's rows reach 16).
pub const LIVE_MAX_PAGES: usize = 4;

/// Verify rounds with live proposals for a job (`ReadOptions::live`): up to
/// `k` proposals per round while at most `max_pages` pages decode together,
/// and each page's hint text (same order as the images; `None` or missing:
/// no hint, its own output only; each cut to
/// [`lookup_draft::live::MAX_HINT_BYTES`]). The hints are page text: the
/// [`Debug`] form shows only their count.
#[derive(Clone)]
pub struct Live {
    pub k: usize,
    pub max_pages: usize,
    pub hints: Vec<Option<String>>,
}

impl Default for Live {
    fn default() -> Live {
        Live { k: LIVE_K, max_pages: LIVE_MAX_PAGES, hints: Vec::new() }
    }
}

impl std::fmt::Debug for Live {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let with = self.hints.iter().filter(|h| h.as_ref().is_some_and(|h| !h.is_empty())).count();
        write!(f, "Live {{ k: {}, max_pages: {}, hints: {} ({with} not empty) }}", self.k, self.max_pages, self.hints.len())
    }
}

/// Reads and parses a drafts file.
pub fn load(path: &Path) -> Result<DraftFile, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&text).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pages_and_positions() {
        let f = parse("ovis-drafts 1\nk 3\ndrafter combined c=4 m=2 no-markup\npage a 10\n1 5 6 7\n4 9\n\npage b 3\n").unwrap();
        assert_eq!((f.k, f.drafter.as_str(), f.pages.len()), (3, "combined c=4 m=2 no-markup", 2));
        let a = &f.pages["a"];
        assert_eq!(a.at(1), &[5, 6, 7]);
        assert!(a.at(0).is_empty() && a.at(2).is_empty() && a.at(3).is_empty() && a.at(99).is_empty());
        assert_eq!(a.at(4), &[9]);
        assert_eq!(*f.pages["b"], Drafts::default());
        // The largest k and page token count accepted.
        let big = format!("ovis-drafts 1\nk {MAX_K}\ndrafter x\npage a {MAX_PAGE_TOKENS}\n{} 1 2 3 4\n", MAX_PAGE_TOKENS - 1);
        let f = parse(&big).unwrap();
        assert_eq!((f.k, f.pages["a"].at(MAX_PAGE_TOKENS - 1)), (MAX_K, &[1, 2, 3, 4][..]));
    }

    #[test]
    fn live_options_never_show_their_hints() {
        let l = Live { hints: vec![Some("secret page text".into()), None, Some(String::new())], ..Live::default() };
        let shown = format!("{l:?}");
        assert!(!shown.contains("secret"), "{shown}");
        assert_eq!(shown, "Live { k: 3, max_pages: 4, hints: 3 (1 not empty) }");
    }

    #[test]
    fn k_outside_the_supported_range_is_refused() {
        assert_eq!(check_k(1), Ok(1));
        assert_eq!(check_k(MAX_K), Ok(MAX_K));
        for k in [0, MAX_K + 1, 1 << 40, usize::MAX] {
            assert!(check_k(k).is_err(), "k {k}");
            assert!(parse(&format!("ovis-drafts 1\nk {k}\ndrafter x\n")).is_err(), "k {k}");
        }
        // Past usize: not a number at all.
        assert!(parse("ovis-drafts 1\nk 99999999999999999999999\ndrafter x\n").is_err());
    }

    #[test]
    fn page_token_counts_past_the_limit_are_refused() {
        let head = "ovis-drafts 1\nk 2\ndrafter x\n";
        for n in [MAX_PAGE_TOKENS + 1, 1 << 40, usize::MAX] {
            assert!(parse(&format!("{head}page a {n}\n")).is_err(), "page of {n} tokens");
            // A proposal far out (which would size the page's table) never gets that far.
            assert!(parse(&format!("{head}page a {n}\n{} 1\n", n - 1)).is_err(), "position {}", n - 1);
        }
        // Within the limit, a position at or past the page's count is refused too.
        assert!(parse(&format!("{head}page a 10\n{} 1\n", MAX_PAGE_TOKENS)).is_err());
    }

    #[test]
    fn rejects_malformed_files() {
        let head = "ovis-drafts 1\nk 2\ndrafter x\n";
        for bad in [
            "ovis-drafts 2\nk 2\ndrafter x\n",
            "ovis-drafts 1\nk 0\ndrafter x\n",
            "ovis-drafts 1\nk 2\n",
            &format!("{head}1 2 3\n"),
            &format!("{head}page a 5\n1 2 3 4\n"),
            &format!("{head}page a 5\n3 1\n2 1\n"),
            &format!("{head}page a 5\n5 1\n"),
            &format!("{head}page a 5\n1\n"),
            &format!("{head}page a 5\n1 -3\n"),
            &format!("{head}page a 5\npage a 6\n"),
            &format!("{head}page a\n"),
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }
}
