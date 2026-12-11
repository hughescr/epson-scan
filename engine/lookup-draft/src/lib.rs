//! Lookup drafting for speculative decoding of OvisOCR2: each round a drafter
//! proposes the page's next tokens from what is known before the round (the
//! tokens Ovis has written so far, and free text of the same page, such as
//! Apple Vision's words), and the engine verifies them; whatever is proposed,
//! the engine keeps only the tokens of its own greedy decode.
//!
//! One implementation for two users: `tools/panel` simulates the drafters
//! offline on Ovis's saved tokens (`panel draft`), and the Ovis engine runs
//! [`live::Page`] (the drafter "combined c=4 m=2 no-markup") on its pages
//! while they decode. A drafter's state only grows with the page's output:
//! the self lookup's index and the normalised text of the output are extended
//! by the tokens added since the last round, never rebuilt, in one pass over
//! those tokens (linear in them: a round after a long run of plain steps
//! takes them all at once).
//!
//! - [`TokSource`], [`CharSource`]: a page's free text, indexed by token or by
//!   the 4 normalised bytes ([`Norm`]) that end at each position.
//! - [`Kind`]: a drafter's configuration; [`Drafter`] runs one over one page.
//! - [`build`]: a text continuation re-tokenized after Ovis's last tokens.
//! - [`bpe`]: the model's tokenizer (encode and decode).
//!
//! Licence: GPL-3.0-or-later, because the BPE merge loop in [`bpe`] is
//! adapted from erisinky (https://github.com/Eriskii/erisinky,
//! GPL-3.0-or-later). `scand` does not link this crate.

pub mod bpe;
pub mod live;

use std::cmp::Reverse;
use std::collections::HashMap;

use bpe::{Bpe, Cache};

/// Longest backward match a lookup measures (tokens, or bytes for text).
const CAP_TOK: usize = 64;
const CAP_OWN: usize = 32;
const CAP_CHAR: usize = 64;
/// Most recent earlier occurrences the self lookup examines.
const OWN_CANDIDATES: usize = 256;
/// Ovis tokens kept as context when a text continuation is re-tokenized.
const TAIL_TOKENS: usize = 8;
/// Bytes of a text continuation re-tokenized (cut back to a space).
const CONT_BYTES: usize = 128;

/// The length of the common prefix of two runs.
pub fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Which occurrence a lookup takes among those that match far enough back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pick {
    /// The longest match; of equal ones, the nearest after the cursor.
    Longest,
    /// The nearest after the cursor (else the nearest before it); of equal
    /// distance, the longest.
    Cursor,
}

/// The distance of a continuation start from the cursor: after it first.
fn distance(start: usize, cursor: usize) -> u64 {
    if start >= cursor { (start - cursor) as u64 } else { (1_u64 << 40) + (cursor - start) as u64 }
}

/// The best of `(match length, continuation start)` candidates.
pub fn pick_best(cands: impl Iterator<Item = (usize, usize)>, cursor: usize, pick: Pick) -> Option<(usize, usize)> {
    match pick {
        Pick::Longest => cands.max_by_key(|&(l, s)| (l, Reverse(distance(s, cursor)))),
        Pick::Cursor => cands.max_by_key(|&(l, s)| (Reverse(distance(s, cursor)), l)),
    }
}

/// A token stream to look up in, indexed by token. Page text: its [`Debug`]
/// form shows only counts.
#[derive(Clone, Default)]
pub struct TokSource {
    pub toks: Vec<u32>,
    pub index: HashMap<u32, Vec<u32>>,
}

impl TokSource {
    pub fn new(toks: Vec<u32>) -> TokSource {
        let mut index: HashMap<u32, Vec<u32>> = HashMap::new();
        for (p, &t) in toks.iter().enumerate() {
            index.entry(t).or_default().push(p as u32);
        }
        TokSource { toks, index }
    }
}

impl std::fmt::Debug for TokSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TokSource {{ tokens: {}, distinct: {} }}", self.toks.len(), self.index.len())
    }
}

/// A normalized text to look up in, indexed by the 4 bytes that end at each
/// position. The index is one array of every end position `e` (4 to the
/// text's length), sorted by the gram `text[e - 4..e]` and then by `e`, so
/// the positions of one gram are one ascending run, found by two binary
/// searches ([`CharSource::positions`]): 4 bytes of index per byte of text,
/// in one allocation, whatever the number of distinct grams. Page text: its
/// [`Debug`] form shows only its length.
#[derive(Clone, Default)]
pub struct CharSource {
    pub text: Vec<u8>,
    index: Vec<u32>,
}

impl CharSource {
    pub fn new(raw: &[u8]) -> CharSource {
        let mut n = Norm::default();
        n.feed(raw);
        n.flush();
        let text = n.text;
        let mut index: Vec<u32> = (4..=text.len()).map(|e| e as u32).collect();
        index.sort_unstable_by_key(|&e| (gram_key(&text, e as usize), e));
        CharSource { text, index }
    }

    /// The end positions of the gram `g` in the text, ascending.
    pub fn positions(&self, g: [u8; 4]) -> &[u32] {
        let key = u32::from_be_bytes(g);
        let at = |e: &u32| gram_key(&self.text, *e as usize);
        let lo = self.index.partition_point(|e| at(e) < key);
        let len = self.index[lo..].partition_point(|e| at(e) == key);
        &self.index[lo..lo + len]
    }

    /// Bytes of index ([`CharSource`]: 4 per gram, one gram per byte past the third).
    pub fn index_bytes(&self) -> usize {
        self.index.len() * std::mem::size_of::<u32>()
    }
}

/// The 4 bytes of `text` that end at `e`, as one big-endian number (so the
/// numbers sort as the bytes do).
fn gram_key(text: &[u8], e: usize) -> u32 {
    u32::from_be_bytes([text[e - 4], text[e - 3], text[e - 2], text[e - 1]])
}

impl std::fmt::Debug for CharSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CharSource {{ bytes: {} }}", self.text.len())
    }
}

/// Text as the character lookups compare it: HTML tags become a space,
/// whitespace runs one space. A tag still open at the end is held apart.
/// Page text: its [`Debug`] form shows only lengths.
#[derive(Clone, Default)]
pub struct Norm {
    pub text: Vec<u8>,
    pub pending: Vec<u8>,
}

impl std::fmt::Debug for Norm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Norm {{ bytes: {}, pending: {} }}", self.text.len(), self.pending.len())
    }
}

impl Norm {
    pub fn feed(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.push(b);
        }
    }

    fn push(&mut self, b: u8) {
        if self.pending.is_empty() {
            if b == b'<' {
                self.pending.push(b);
            } else {
                self.text_byte(b);
            }
            return;
        }
        self.pending.push(b);
        if b == b'>' {
            self.pending.clear();
            self.space();
        } else if (self.pending.len() == 2 && !(b.is_ascii_alphabetic() || b == b'/' || b == b'!')) || self.pending.len() > 64 {
            self.flush();
        }
    }

    /// An open tag that was not one: its bytes as text.
    pub fn flush(&mut self) {
        for b in std::mem::take(&mut self.pending) {
            self.text_byte(b);
        }
    }

    fn text_byte(&mut self, b: u8) {
        if matches!(b, b' ' | b'\n' | b'\t' | b'\r') {
            self.space();
        } else {
            self.text.push(b);
        }
    }

    fn space(&mut self) {
        if self.text.last().is_some_and(|&l| l != b' ') {
            self.text.push(b' ');
        }
    }
}

/// What a drafter proposes: the tokens, and how long its match is so far
/// (tokens). Page text: its [`Debug`] form shows only counts.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Prop {
    pub toks: Vec<u32>,
    pub matched: usize,
}

impl std::fmt::Debug for Prop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Prop {{ tokens: {}, matched: {} }}", self.toks.len(), self.matched)
    }
}

/// A drafter's configuration. Source numbers index the page's [`Sources`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    /// Suffix lookup of at least `m` tokens in a token source.
    Tok { src: usize, m: usize, pick: Pick },
    /// Lookup of the last `c` normalized bytes in a text source, the
    /// continuation re-tokenized after Ovis's own last tokens.
    Char { src: usize, c: usize, pick: Pick },
    /// Prompt-lookup over Ovis's own earlier tokens, at least `m`.
    Own { m: usize },
    /// The longest match (in bytes) of the text lookups (sources in order),
    /// the self lookup and, with `tok`, a token lookup (`m = 1`) in that token
    /// source; with `markup`, inside a table at a word boundary, the self
    /// lookup's tags followed by the text source's next words.
    Combined { srcs: Vec<usize>, c: usize, m: usize, markup: bool, tok: Option<usize> },
    /// The best continuation anywhere in the token sources `srcs`, and with
    /// `own` in Ovis's own tokens so far (knows the future: an upper bound).
    /// A [`Drafter`] proposes nothing for it; the panel's simulator runs it.
    Oracle { srcs: Vec<usize>, own: bool },
}

/// A page's free text as the drafters look it up.
#[derive(Debug, Clone, Default)]
pub struct Sources {
    pub toks: Vec<TokSource>,
    pub chars: Vec<CharSource>,
}

/// A re-tokenized continuation with no token boundary where Ovis's tokens end
/// (or bytes that are not UTF-8 there).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryMiss;

/// The text proposal: `prefix` then `cont`, re-tokenized after Ovis's last
/// tokens `h`.
pub fn build(bpe: &Bpe, cache: &mut Cache, h: &[u32], prefix: &[u8], cont: &[u8], kmax: usize) -> Result<Vec<u32>, BoundaryMiss> {
    let mut tail = bpe.decode(&h[h.len().saturating_sub(TAIL_TOKENS)..]);
    let lead = tail.iter().take_while(|&&b| (0x80..0xC0).contains(&b)).count();
    tail.drain(..lead);
    if std::str::from_utf8(&tail).is_err() {
        return Err(BoundaryMiss);
    }
    let mut cont = cont;
    if cont.len() > CONT_BYTES {
        let cut = cont[..CONT_BYTES].iter().rposition(|&b| b == b' ').unwrap_or(CONT_BYTES);
        cont = &cont[..cut];
    }
    let cont = match std::str::from_utf8(cont) {
        Ok(s) => s,
        Err(e) => std::str::from_utf8(&cont[..e.valid_up_to()]).unwrap_or(""),
    };
    let prefix = String::from_utf8_lossy(prefix);
    let text = format!("{}{prefix}{cont}", std::str::from_utf8(&tail).unwrap_or(""));
    let ids = bpe.encode(&text, cache);
    let mut acc = 0;
    for (j, &id) in ids.iter().enumerate() {
        if acc == tail.len() {
            return Ok(ids[j..].iter().take(kmax).copied().collect());
        }
        acc += bpe.token(id).len();
        if acc > tail.len() {
            return Err(BoundaryMiss);
        }
    }
    Ok(Vec::new())
}

/// The leading complete tags of `text` (after the rest of an open tag when
/// `open`).
pub fn markup_prefix(text: &[u8], open: bool) -> &[u8] {
    let mut j = 0;
    if open {
        match text.iter().position(|&b| b == b'>') {
            Some(p) => j = p + 1,
            None => return &[],
        }
    }
    while text[j..].starts_with(b"<") {
        match text[j..].iter().position(|&b| b == b'>') {
            Some(p) => j += p + 1,
            None => break,
        }
    }
    &text[..j]
}

/// Token lookup state.
#[derive(Debug, Clone, Default)]
struct TokState {
    cursor: usize,
    last: Option<usize>,
}

impl TokState {
    fn propose(&mut self, src: &TokSource, h: &[u32], m: usize, pick: Pick, kmax: usize) -> Option<Prop> {
        self.last = None;
        let i = h.len();
        let last = *h.last()?;
        let v = &src.toks;
        let cands = src.index.get(&last)?;
        let it = cands.iter().filter_map(|&p| {
            let p = p as usize;
            let s = p + 1;
            if s >= v.len() {
                return None;
            }
            let mut l = 1;
            while l < CAP_TOK && l <= p && l < i && v[p - l] == h[i - 1 - l] {
                l += 1;
            }
            (l >= m).then_some((l, s))
        });
        let (l, s) = pick_best(it, self.cursor, pick)?;
        self.last = Some(s);
        Some(Prop { toks: v[s..(s + kmax).min(v.len())].to_vec(), matched: l })
    }

    fn commit(&mut self, accepted: usize) {
        if let Some(s) = self.last {
            self.cursor = s + accepted;
        }
    }
}

/// Self lookup state: an index of Ovis's earlier tokens, extended by the
/// tokens added since the last proposal (one pass over them, however many).
/// Page text: its [`Debug`] form shows only counts.
#[derive(Clone, Default)]
struct OwnState {
    index: HashMap<u32, Vec<u32>>,
    seen: usize,
}

impl std::fmt::Debug for OwnState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "OwnState {{ seen: {}, distinct: {} }}", self.seen, self.index.len())
    }
}

impl OwnState {
    fn propose(&mut self, h: &[u32], m: usize, kmax: usize) -> Option<Prop> {
        let i = h.len();
        if i < 2 {
            return None;
        }
        while self.seen < i - 1 {
            self.index.entry(h[self.seen]).or_default().push(self.seen as u32);
            self.seen += 1;
        }
        let cands = self.index.get(&h[i - 1])?;
        let mut best: Option<(usize, usize)> = None;
        for &p in cands.iter().rev().take(OWN_CANDIDATES) {
            let p = p as usize;
            let mut l = 1;
            while l < CAP_OWN && l <= p && h[p - l] == h[i - 1 - l] {
                l += 1;
            }
            if l >= m && best.is_none_or(|(bl, _)| l > bl) {
                best = Some((l, p + 1));
            }
        }
        let (l, s) = best?;
        Some(Prop { toks: h[s..(s + kmax).min(i)].to_vec(), matched: l })
    }
}

/// Text lookup state: Ovis's normalized text so far (extended by the tokens
/// added since the last proposal), and the cursor.
#[derive(Debug, Clone, Default)]
struct CharState {
    norm: Norm,
    fed: usize,
    cursor: usize,
    /// The last proposal's continuation start and prefix bytes.
    last: Option<(usize, usize)>,
}

impl CharState {
    /// Normalises the tokens of `h` not yet fed, in one pass (constant work
    /// per byte; an open tag holds at most 64 bytes apart).
    fn feed(&mut self, bpe: &Bpe, h: &[u32]) {
        while self.fed < h.len() {
            self.norm.feed(bpe.token(h[self.fed]));
            self.fed += 1;
        }
    }

    /// The continuation start and the match length (bytes) in `src`.
    fn find(&self, src: &CharSource, c: usize, pick: Pick) -> Option<(usize, usize)> {
        let n = &self.norm.text;
        let len = n.len();
        if len < c.max(4) {
            return None;
        }
        let g = [n[len - 4], n[len - 3], n[len - 2], n[len - 1]];
        let cands = src.positions(g);
        if cands.is_empty() {
            return None;
        }
        let extend = |e: usize| {
            let mut l = 4;
            while l < CAP_CHAR && l < e && l < len && src.text[e - 1 - l] == n[len - 1 - l] {
                l += 1;
            }
            l
        };
        if pick == Pick::Cursor && c <= 4 {
            // Every candidate matches its 4 bytes, so it is long enough, and
            // no two are at the same distance: the pick is the first start
            // at or after the cursor, else the last before it. The list is
            // ascending, so two binary searches find it whatever the number
            // of occurrences (a hint of one repeated character included).
            let valid = &cands[..cands.partition_point(|&e| (e as usize) < src.text.len())];
            let at = valid.partition_point(|&e| (e as usize) < self.cursor);
            let e = *valid.get(at).or_else(|| valid.last())? as usize;
            return Some((e, extend(e)));
        }
        let it = cands.iter().filter_map(|&e| {
            let e = e as usize;
            if e >= src.text.len() {
                return None;
            }
            let l = extend(e);
            (l >= c).then_some((l, e))
        });
        pick_best(it, self.cursor, pick).map(|(l, e)| (e, l))
    }

    fn commit(&mut self, bpe: &Bpe, prop: &[u32], accepted: usize) {
        if let Some((s, prefix)) = self.last {
            let bytes: usize = prop[..accepted].iter().map(|&t| bpe.token(t).len()).sum();
            self.cursor = s + bytes.saturating_sub(prefix);
        }
    }
}

/// The result of one proposal: the proposal (if any), whether a text
/// continuation had no token boundary where Ovis's tokens end, and whether
/// the combined drafter fused tags and text.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Proposal {
    pub prop: Option<Prop>,
    pub miss: bool,
    pub fused: bool,
}

/// What a drafter knows of a page between rounds: its lookups' indexes and
/// cursors, and where its last proposal came from. It holds no reference, so
/// a page that decodes for a long time can own it ([`live::Page`]).
#[derive(Debug, Clone, Default)]
pub struct State {
    tok: TokState,
    own: OwnState,
    chr: CharState,
    /// Which text source the last proposal came from.
    used_src: Option<usize>,
    /// Whether the last proposal came from the token lookup.
    used_tok: bool,
}

/// What a drafter reads: its configuration, the page's sources, the tokenizer.
#[derive(Clone, Copy)]
pub struct Ctx<'a> {
    pub kind: &'a Kind,
    pub src: &'a Sources,
    pub bpe: &'a Bpe,
}

impl State {
    /// The text proposal from source `src` at continuation start `e`, for a
    /// match of `l` bytes.
    fn text_prop(
        &mut self,
        ctx: Ctx<'_>,
        cache: &mut Cache,
        h: &[u32],
        (src, e, l): (usize, usize, usize),
        kmax: usize,
    ) -> Proposal {
        let text = &ctx.src.chars[src].text;
        let open = !self.chr.norm.pending.is_empty();
        let mut s = e;
        let prefix: &[u8] = if open { b">" } else { b"" };
        if open {
            while text.get(s) == Some(&b' ') {
                s += 1;
            }
        }
        match build(ctx.bpe, cache, h, prefix, &text[s..], kmax) {
            Ok(toks) if !toks.is_empty() => {
                self.chr.last = Some((s, prefix.len()));
                self.used_src = Some(src);
                Proposal { prop: Some(Prop { toks, matched: (l / 4).max(1) }), miss: false, fused: false }
            }
            Ok(_) => Proposal::default(),
            Err(BoundaryMiss) => Proposal { prop: None, miss: true, fused: false },
        }
    }

    /// Up to `kmax` tokens to follow `h` (Ovis's tokens so far); `in_table`:
    /// the last of them ends inside an HTML table (read only with `markup`).
    #[allow(clippy::too_many_lines)]
    pub fn propose(&mut self, ctx: Ctx<'_>, cache: &mut Cache, h: &[u32], in_table: bool, kmax: usize) -> Proposal {
        self.chr.last = None;
        self.used_src = None;
        self.used_tok = false;
        let (kind, page, bpe) = (ctx.kind, ctx.src, ctx.bpe);
        match kind {
            Kind::Tok { src, m, pick } => {
                Proposal { prop: self.tok.propose(&page.toks[*src], h, *m, *pick, kmax), miss: false, fused: false }
            }
            Kind::Own { m } => Proposal { prop: self.own.propose(h, *m, kmax), miss: false, fused: false },
            Kind::Char { src, c, pick } => {
                self.chr.feed(bpe, h);
                match self.chr.find(&page.chars[*src], *c, *pick) {
                    Some((e, l)) => self.text_prop(ctx, cache, h, (*src, e, l), kmax),
                    None => Proposal::default(),
                }
            }
            Kind::Combined { srcs, c, m, markup, tok } => {
                self.chr.feed(bpe, h);
                let a = srcs.iter().find_map(|&s| self.chr.find(&page.chars[s], *c, Pick::Cursor).map(|(e, l)| (s, e, l)));
                let b = self.own.propose(h, *m, kmax);
                let tk = tok.and_then(|s| self.tok.propose(&page.toks[s], h, 1, Pick::Longest, kmax));
                let open = !self.chr.norm.pending.is_empty();
                let i = h.len();
                if *markup
                    && (in_table || open)
                    && let (Some((src, e, _)), Some(bp)) = (a, &b)
                {
                    let bt = bpe.decode(&bp.toks);
                    let mk = markup_prefix(&bt, open);
                    let text = &page.chars[src].text;
                    let boundary = open || self.chr.norm.text.last() == Some(&b' ') || text.get(e) == Some(&b' ');
                    if !mk.is_empty() && boundary {
                        let mut s = e;
                        while text.get(s) == Some(&b' ') {
                            s += 1;
                        }
                        if let Ok(toks) = build(bpe, cache, h, mk, &text[s..], kmax)
                            && !toks.is_empty()
                        {
                            self.chr.last = Some((s, mk.len()));
                            self.used_src = Some(src);
                            return Proposal { prop: Some(Prop { toks, matched: bp.matched }), miss: false, fused: true };
                        }
                    }
                }
                // The token candidates: the self lookup, or the token lookup if it matches longer.
                let bytes = |p: &Option<Prop>| p.as_ref().map_or(0, |bp| bpe.decode(&h[i - bp.matched.min(i)..]).len());
                let (b_bytes, tk_bytes) = (bytes(&b), bytes(&tk));
                let use_tok = tk.is_some() && tk_bytes > b_bytes;
                let (alt, alt_bytes) = if use_tok { (tk, tk_bytes) } else { (b, b_bytes) };
                match a {
                    Some((src, e, l)) if !(open && alt.is_some()) && l >= alt_bytes => {
                        let p = self.text_prop(ctx, cache, h, (src, e, l), kmax);
                        if p.prop.is_some() || alt.is_none() {
                            p
                        } else {
                            self.used_tok = use_tok;
                            Proposal { prop: alt, miss: p.miss, fused: false }
                        }
                    }
                    _ => {
                        self.used_tok = use_tok;
                        Proposal { prop: alt, miss: false, fused: false }
                    }
                }
            }
            Kind::Oracle { .. } => Proposal::default(),
        }
    }

    /// After a round: `prop` was the draft verified, of which the first
    /// `accepted` tokens were Ovis's own. Moves the lookup cursors past them.
    pub fn commit(&mut self, kind: &Kind, bpe: &Bpe, prop: &[u32], accepted: usize) {
        match kind {
            Kind::Tok { .. } => self.tok.commit(accepted),
            Kind::Char { .. } | Kind::Combined { .. } => {
                if self.used_src.is_some() {
                    self.chr.commit(bpe, prop, accepted);
                }
                if self.used_tok {
                    self.tok.commit(accepted);
                }
            }
            _ => {}
        }
    }
}

/// A drafter running over one page.
pub struct Drafter<'a> {
    ctx: Ctx<'a>,
    state: State,
}

impl<'a> Drafter<'a> {
    pub fn new(kind: &'a Kind, src: &'a Sources, bpe: &'a Bpe) -> Drafter<'a> {
        Drafter { ctx: Ctx { kind, src, bpe }, state: State::default() }
    }

    /// [`State::propose`].
    pub fn propose(&mut self, cache: &mut Cache, h: &[u32], in_table: bool, kmax: usize) -> Proposal {
        self.state.propose(self.ctx, cache, h, in_table, kmax)
    }

    /// [`State::commit`].
    pub fn commit(&mut self, prop: &[u32], accepted: usize) {
        self.state.commit(self.ctx.kind, self.ctx.bpe, prop, accepted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lcp_counts_the_common_prefix() {
        assert_eq!(lcp(&[1, 2, 3], &[1, 2, 4]), 2);
        assert_eq!(lcp(&[], &[1]), 0);
        assert_eq!(lcp(&[1, 2], &[1, 2, 3]), 2);
    }

    #[test]
    fn the_cursor_prefers_the_occurrence_after_the_last_match() {
        // Two occurrences of [5, 6]: after each a different continuation.
        let v = TokSource::new(vec![5, 6, 10, 0, 0, 5, 6, 20]);
        let mut st = TokState { cursor: 4, last: None };
        let p = st.propose(&v, &[5, 6], 2, Pick::Cursor, 1).expect("match");
        assert_eq!(p.toks, vec![20]);
        st.commit(1);
        assert_eq!(st.cursor, 8);
        // Before any match, the cursor is 0: the first occurrence.
        let mut st = TokState { cursor: 0, last: None };
        assert_eq!(st.propose(&v, &[5, 6], 2, Pick::Cursor, 1).expect("match").toks, vec![10]);
        // A longer match wins under Longest even before the cursor.
        let v = TokSource::new(vec![4, 5, 6, 10, 0, 5, 6, 20]);
        let mut st = TokState { cursor: 4, last: None };
        assert_eq!(st.propose(&v, &[4, 5, 6], 2, Pick::Longest, 1).expect("match").toks, vec![10]);
        assert_eq!(st.propose(&v, &[4, 5, 6], 2, Pick::Cursor, 1).expect("match").toks, vec![20]);
        // Too short a match proposes nothing.
        assert!(st.propose(&v, &[9, 6], 2, Pick::Cursor, 1).is_none());
    }

    #[test]
    fn the_self_lookup_takes_the_longest_recent_match_within_the_history() {
        let mut st = OwnState::default();
        let h = [1, 2, 3, 7, 1, 2, 3, 8, 2, 3];
        let p = st.propose(&h, 2, 4).expect("match");
        // [1 2 3] matched twice back (ends at 2, 6); [8 2 3] nowhere: both give length 2; most recent wins (6).
        assert_eq!(p.toks, vec![8, 2, 3]);
        assert_eq!(p.matched, 2);
        assert!(st.propose(&h, 3, 4).is_none());
    }

    #[test]
    fn normalization_turns_tags_into_spaces_and_holds_an_open_tag() {
        let mut n = Norm::default();
        n.feed(b"Total</td><td>12\n\n  a < b <t");
        assert_eq!(n.text, b"Total 12 a < b ");
        assert_eq!(n.pending, b"<t");
        n.feed(b"d>x");
        assert_eq!(n.text, b"Total 12 a < b x");
    }

    #[test]
    fn markup_is_taken_as_whole_tags() {
        assert_eq!(markup_prefix(b"</td><td>Harbour", false), b"</td><td>");
        assert_eq!(markup_prefix(b">Harbour", true), b">");
        assert_eq!(markup_prefix(b"d><td>3", true), b"d><td>");
        assert_eq!(markup_prefix(b"Harbour", false), b"");
        assert_eq!(markup_prefix(b"</td", false), b"");
    }

    #[test]
    fn picks_order_by_length_or_distance() {
        let c = [(3, 2), (5, 9), (3, 6)];
        assert_eq!(pick_best(c.into_iter(), 5, Pick::Longest), Some((5, 9)));
        assert_eq!(pick_best(c.into_iter(), 5, Pick::Cursor), Some((3, 6)));
        assert_eq!(pick_best(c.into_iter(), 10, Pick::Cursor), Some((5, 9)));
    }

    /// The general search of [`CharState::find`] (every candidate, then
    /// [`pick_best`]), for comparison with its two binary searches.
    fn find_by_scan(st: &CharState, src: &CharSource, c: usize) -> Option<(usize, usize)> {
        let n = &st.norm.text;
        let len = n.len();
        if len < c.max(4) {
            return None;
        }
        let g = [n[len - 4], n[len - 3], n[len - 2], n[len - 1]];
        let it = src.positions(g).iter().filter_map(|&e| {
            let e = e as usize;
            if e >= src.text.len() {
                return None;
            }
            let mut l = 4;
            while l < CAP_CHAR && l < e && l < len && src.text[e - 1 - l] == n[len - 1 - l] {
                l += 1;
            }
            (l >= c).then_some((l, e))
        });
        pick_best(it, st.cursor, Pick::Cursor).map(|(l, e)| (e, l))
    }

    #[test]
    fn the_gram_index_lists_each_grams_positions_in_order_in_one_array() {
        let texts: [&[u8]; 5] =
            [b"", b"abc", b"aaaaaaaaaaaa", b"the cat the dog the end the", b"\xff\x00\xffab\x00\xff\x00\xffab"];
        for text in texts {
            let src = CharSource::new(text);
            let n = src.text.len();
            // Every gram's positions, by scanning the text.
            let mut by_scan: HashMap<[u8; 4], Vec<u32>> = HashMap::new();
            for e in 4..=n {
                by_scan.entry([src.text[e - 4], src.text[e - 3], src.text[e - 2], src.text[e - 1]]).or_default().push(e as u32);
            }
            for (g, want) in &by_scan {
                assert_eq!(src.positions(*g), want.as_slice(), "{text:?} {g:?}");
            }
            assert_eq!(src.positions(*b"zzzz"), &[] as &[u32]);
            // 4 bytes per gram, one gram per byte past the third.
            assert_eq!(src.index_bytes(), 4 * n.saturating_sub(3));
        }
    }

    #[test]
    fn debug_forms_never_show_page_text() {
        let secret = "Confidential balance 4711 Wolfgang";
        let bpe_json = serde_json::json!({"model": {"vocab": {"a": 0}, "merges": []}});
        let bpe = Bpe::from_json(&bpe_json.to_string()).expect("tokenizer");
        let mut cache = Cache::new();
        let toks = bpe.encode(secret, &mut cache);
        let tok = TokSource::new(secret.bytes().map(u32::from).collect());
        let chr = CharSource::new(secret.as_bytes());
        let mut norm = Norm::default();
        norm.feed(secret.as_bytes());
        norm.feed(b"<Wolfga");
        let prop = Prop { toks: secret.bytes().map(u32::from).collect(), matched: 3 };
        let proposal = Proposal { prop: Some(prop.clone()), miss: false, fused: false };
        let src = Sources { toks: vec![tok.clone()], chars: vec![chr.clone()] };
        let kind = Kind::Combined { srcs: vec![0], c: 4, m: 2, markup: false, tok: Some(0) };
        let mut d = Drafter::new(&kind, &src, &bpe);
        let h: Vec<u32> = secret.bytes().map(u32::from).collect();
        let _ = d.propose(&mut cache, &h, false, 3);
        let mut state = State::default();
        let _ = state.propose(Ctx { kind: &kind, src: &src, bpe: &bpe }, &mut cache, &h, false, 3);
        let shown = [
            format!("{tok:?}"),
            format!("{chr:?}"),
            format!("{norm:?}"),
            format!("{prop:?}"),
            format!("{proposal:?}"),
            format!("{src:?}"),
            format!("{state:?}"),
            format!("{cache:?}"),
        ];
        // The text, its words, and its bytes as numbers ("67, 111, ...").
        let as_numbers = |s: &str| s.bytes().take(3).map(|b| b.to_string()).collect::<Vec<_>>().join(", ");
        for s in &shown {
            for needle in [secret, "Confidential", "Wolfga", "4711", &as_numbers(secret), &as_numbers("Wolfga")] {
                assert!(!s.contains(needle), "{s}");
            }
        }
        assert!(!toks.is_empty() && !cache.is_empty());
        assert_eq!(format!("{chr:?}"), format!("CharSource {{ bytes: {} }}", secret.len()));
    }

    #[test]
    fn the_cursor_search_by_bisection_equals_the_scan() {
        // Texts with many repeats (one character, two, a short word) and
        // histories that end in each of their grams, at every cursor.
        let texts: [&[u8]; 4] =
            [b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", b"abababababab ababab abab", b"the cat the dog the end the", b"x"];
        for text in texts {
            let src = CharSource::new(text);
            for hist in [&b"aaaa"[..], b"zaaaa", b"abab", b"baba", b"the ", b" the", b"abab ab", b"nothing", b"aa"] {
                for cursor in 0..=src.text.len() + 2 {
                    let mut st = CharState::default();
                    st.norm.feed(hist);
                    st.cursor = cursor;
                    for c in [1, 4] {
                        assert_eq!(st.find(&src, c, Pick::Cursor), find_by_scan(&st, &src, c), "{text:?} {hist:?} {cursor} {c}");
                    }
                }
            }
        }
    }
}
