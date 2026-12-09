//! The simulator: drafters that see only the tokens Ovis has written so far,
//! the acceptance of each round against Ovis's own greedy tokens, and the
//! cost model.
//!
//! A round at position `i` of the true stream `t`: the drafter proposes `d`
//! from `t[..i]`; the engine verifies `d` in one step of `k + 1` rows; the
//! accepted `a` is the longest common prefix of `d` and `t[i..]`, and the round
//! emits `a + 1` tokens (the accepted ones and the one the verify step yields),
//! the last round fewer if the stream ends.

use std::cmp::Reverse;
use std::collections::HashMap;

use super::bpe::{Bpe, Cache};

/// Measured decode step (ms) at a number of rows.
pub const STEP_POINTS: [(f64, f64); 5] = [(1.0, 5.48), (2.0, 5.88), (4.0, 7.36), (8.0, 10.32), (16.0, 16.64)];

/// The longest draft any policy proposes.
pub const KMAX: usize = 15;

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

/// ms of one decode step of `rows` rows: linear between the measured points,
/// proportional above 16 rows.
pub fn step_ms(rows: f64) -> f64 {
    if rows <= 0.0 {
        return 0.0;
    }
    if rows <= STEP_POINTS[0].0 {
        return STEP_POINTS[0].1;
    }
    for w in STEP_POINTS.windows(2) {
        let ((r0, c0), (r1, c1)) = (w[0], w[1]);
        if rows <= r1 {
            return c0 + (c1 - c0) * (rows - r0) / (r1 - r0);
        }
    }
    let (r, c) = STEP_POINTS[STEP_POINTS.len() - 1];
    c * rows / r
}

/// The tokens per round at which speculative rounds of draft `k` for `p`
/// pages cost as much as plain decoding.
pub fn break_even(p: usize, k: usize) -> f64 {
    step_ms((p * (k + 1)) as f64) / step_ms(p as f64)
}

/// The length of the common prefix of two runs.
pub fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The total ms of decoding `pages` with `slots` decode slots (continuous
/// batching: a finished page's slot takes the next page at once). Each page is
/// its rounds' row counts; each step every busy slot runs one round.
pub fn batch_cost(pages: &[Vec<u16>], slots: usize) -> f64 {
    let mut next = 0;
    let mut active: Vec<(usize, usize)> = Vec::with_capacity(slots);
    let mut cost = 0.0;
    loop {
        while active.len() < slots && next < pages.len() {
            if !pages[next].is_empty() {
                active.push((next, 0));
            }
            next += 1;
        }
        if active.is_empty() {
            return cost;
        }
        let rows: u32 = active.iter().map(|&(p, r)| u32::from(pages[p][r])).sum();
        cost += step_ms(f64::from(rows));
        for a in &mut active {
            a.1 += 1;
        }
        active.retain(|&(p, r)| r < pages[p].len());
    }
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

/// A token stream to look up in, indexed by token.
#[derive(Debug, Clone, Default)]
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

/// A normalized text to look up in, indexed by the 4 bytes that end at each position.
#[derive(Debug, Clone, Default)]
pub struct CharSource {
    pub text: Vec<u8>,
    pub index: HashMap<[u8; 4], Vec<u32>>,
}

impl CharSource {
    pub fn new(raw: &[u8]) -> CharSource {
        let mut n = Norm::default();
        n.feed(raw);
        n.flush();
        let text = n.text;
        let mut index: HashMap<[u8; 4], Vec<u32>> = HashMap::new();
        for e in 4..=text.len() {
            let g = [text[e - 4], text[e - 3], text[e - 2], text[e - 1]];
            index.entry(g).or_default().push(e as u32);
        }
        CharSource { text, index }
    }
}

/// Text as the character lookups compare it: HTML tags become a space,
/// whitespace runs one space. A tag still open at the end is held apart.
#[derive(Debug, Clone, Default)]
pub struct Norm {
    pub text: Vec<u8>,
    pub pending: Vec<u8>,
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

/// What a drafter proposes: the tokens, and how long its match is so far (tokens).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Prop {
    pub toks: Vec<u32>,
    pub matched: usize,
}

/// A drafter's configuration.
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
    Oracle { srcs: Vec<usize>, own: bool },
}

/// A draft-length policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// Up to `k` tokens every round.
    Fixed(usize),
    /// `k = clamp(matched, 1, 15)`.
    Linear,
    /// `k = clamp(2 * matched, 2, 15)`.
    Double,
    /// `matched` up to 2: 3; up to 5: 7; else 15.
    Tiers,
    /// No draft below 2 matched tokens, else `clamp(2 * matched, 2, 15)`.
    Gated,
    /// From the page's acceptance so far: start at 3; a fully accepted draft
    /// doubles the next (to 15), a partly accepted one sets it to
    /// `max(2, accepted + 1)`.
    Streak,
}

impl Policy {
    pub fn name(self) -> String {
        match self {
            Policy::Fixed(k) => format!("k={k}"),
            Policy::Linear => "adapt k=L".into(),
            Policy::Double => "adapt k=2L".into(),
            Policy::Tiers => "adapt 3/7/15".into(),
            Policy::Gated => "adapt 2L, L>=2".into(),
            Policy::Streak => "adapt streak".into(),
        }
    }

    /// The next streak target after a round that drafted `k` and accepted `a`.
    pub fn next_streak(streak: usize, k: usize, a: usize) -> usize {
        if k == 0 {
            streak
        } else if a == k {
            (2 * k).min(KMAX)
        } else {
            (a + 1).max(2)
        }
    }

    fn kmax(self) -> usize {
        match self {
            Policy::Fixed(k) => k,
            _ => KMAX,
        }
    }

    /// The draft length for a match of `matched` tokens (and the streak target).
    pub fn k(self, matched: usize, streak: usize) -> usize {
        match self {
            Policy::Fixed(k) => k,
            Policy::Streak => streak,
            Policy::Linear => matched.clamp(1, KMAX),
            Policy::Double => (2 * matched).clamp(2, KMAX),
            Policy::Tiers => match matched {
                0..=2 => 3,
                3..=5 => 7,
                _ => KMAX,
            },
            Policy::Gated => {
                if matched < 2 {
                    0
                } else {
                    (2 * matched).clamp(2, KMAX)
                }
            }
        }
    }
}

/// One page as the drafters see it.
#[derive(Debug, Clone, Default)]
pub struct Prepared {
    /// Ovis's tokens, the stop token last when it stopped.
    pub t: Vec<u32>,
    /// Per token: does it end inside an HTML table?
    pub in_table: Vec<bool>,
    pub toks: Vec<TokSource>,
    pub chars: Vec<CharSource>,
}

/// Counts of a simulation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Stats {
    pub rounds: u64,
    pub tokens: u64,
    pub no_prop: u64,
    /// Rounds by accepted tokens: 0, 1-2, 3-7, 8+.
    pub hist: [u64; 4],
    /// Per region (0 outside a table, 1 inside): rounds and tokens.
    pub region: [[u64; 2]; 2],
    /// Text continuations whose re-tokenization had no token boundary where Ovis's tokens end.
    pub boundary_miss: u64,
    /// Rounds the combined drafter fused tags and text.
    pub fused: u64,
    pub draft_tokens: u64,
}

impl Stats {
    pub fn add(&mut self, o: &Stats) {
        self.rounds += o.rounds;
        self.tokens += o.tokens;
        self.no_prop += o.no_prop;
        for j in 0..4 {
            self.hist[j] += o.hist[j];
        }
        for r in 0..2 {
            self.region[r][0] += o.region[r][0];
            self.region[r][1] += o.region[r][1];
        }
        self.boundary_miss += o.boundary_miss;
        self.fused += o.fused;
        self.draft_tokens += o.draft_tokens;
    }

    /// Tokens per round.
    pub fn tpr(&self) -> f64 {
        if self.rounds == 0 { 0.0 } else { self.tokens as f64 / self.rounds as f64 }
    }
}

/// One page simulated: per round the draft length, and the counts.
#[derive(Debug, Clone, Default)]
pub struct PageRun {
    pub drafts: Vec<u8>,
    pub stats: Stats,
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

/// Self lookup state: an index of Ovis's earlier tokens.
#[derive(Default)]
struct OwnState {
    index: HashMap<u32, Vec<u32>>,
    seen: usize,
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

/// Text lookup state: Ovis's normalized text so far, and the cursor.
#[derive(Default)]
struct CharState {
    norm: Norm,
    fed: usize,
    cursor: usize,
    /// The last proposal's continuation start and prefix bytes.
    last: Option<(usize, usize)>,
}

impl CharState {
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
        let cands = src.index.get(&g)?;
        let it = cands.iter().filter_map(|&e| {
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
        pick_best(it, self.cursor, pick).map(|(l, e)| (e, l))
    }

    fn commit(&mut self, bpe: &Bpe, prop: &[u32], accepted: usize) {
        if let Some((s, prefix)) = self.last {
            let bytes: usize = prop[..accepted].iter().map(|&t| bpe.token(t).len()).sum();
            self.cursor = s + bytes.saturating_sub(prefix);
        }
    }
}

/// A drafter running over one page.
pub struct Drafter<'a> {
    kind: &'a Kind,
    page: &'a Prepared,
    bpe: &'a Bpe,
    tok: TokState,
    own: OwnState,
    chr: CharState,
    /// Which text source the last proposal came from (index into `page.chars`).
    used_src: Option<usize>,
    /// Whether the last proposal came from the token lookup.
    used_tok: bool,
}

/// The result of one proposal.
struct Proposal {
    prop: Option<Prop>,
    miss: bool,
    fused: bool,
}

impl<'a> Drafter<'a> {
    pub fn new(kind: &'a Kind, page: &'a Prepared, bpe: &'a Bpe) -> Drafter<'a> {
        Drafter {
            kind,
            page,
            bpe,
            tok: TokState { cursor: 0, last: None },
            own: OwnState::default(),
            chr: CharState::default(),
            used_src: None,
            used_tok: false,
        }
    }

    /// The text proposal from source `src` at continuation start `e`.
    fn text_prop(&mut self, cache: &mut Cache, h: &[u32], src: usize, e: usize, l: usize, kmax: usize) -> Proposal {
        let page = self.page;
        let text = &page.chars[src].text;
        let open = !self.chr.norm.pending.is_empty();
        let mut s = e;
        let prefix: &[u8] = if open { b">" } else { b"" };
        if open {
            while text.get(s) == Some(&b' ') {
                s += 1;
            }
        }
        match build(self.bpe, cache, h, prefix, &text[s..], kmax) {
            Ok(toks) if !toks.is_empty() => {
                self.chr.last = Some((s, prefix.len()));
                self.used_src = Some(src);
                Proposal { prop: Some(Prop { toks, matched: (l / 4).max(1) }), miss: false, fused: false }
            }
            Ok(_) => Proposal { prop: None, miss: false, fused: false },
            Err(BoundaryMiss) => Proposal { prop: None, miss: true, fused: false },
        }
    }

    fn propose(&mut self, cache: &mut Cache, h: &[u32], kmax: usize) -> Proposal {
        let none = Proposal { prop: None, miss: false, fused: false };
        self.chr.last = None;
        self.used_src = None;
        self.used_tok = false;
        let (kind, page) = (self.kind, self.page);
        match kind {
            Kind::Tok { src, m, pick } => {
                Proposal { prop: self.tok.propose(&page.toks[*src], h, *m, *pick, kmax), miss: false, fused: false }
            }
            Kind::Own { m } => Proposal { prop: self.own.propose(h, *m, kmax), miss: false, fused: false },
            Kind::Char { src, c, pick } => {
                self.chr.feed(self.bpe, h);
                match self.chr.find(&page.chars[*src], *c, *pick) {
                    Some((e, l)) => self.text_prop(cache, h, *src, e, l, kmax),
                    None => none,
                }
            }
            Kind::Combined { srcs, c, m, markup, tok } => {
                self.chr.feed(self.bpe, h);
                let a = srcs.iter().find_map(|&s| self.chr.find(&page.chars[s], *c, Pick::Cursor).map(|(e, l)| (s, e, l)));
                let b = self.own.propose(h, *m, kmax);
                let tk = tok.and_then(|s| self.tok.propose(&page.toks[s], h, 1, Pick::Longest, kmax));
                let open = !self.chr.norm.pending.is_empty();
                let i = h.len();
                let in_table = i > 0 && page.in_table[i - 1];
                if *markup
                    && (in_table || open)
                    && let (Some((src, e, _)), Some(bp)) = (a, &b)
                {
                    let bt = self.bpe.decode(&bp.toks);
                    let mk = markup_prefix(&bt, open);
                    let text = &page.chars[src].text;
                    let boundary = open || self.chr.norm.text.last() == Some(&b' ') || text.get(e) == Some(&b' ');
                    if !mk.is_empty() && boundary {
                        let mut s = e;
                        while text.get(s) == Some(&b' ') {
                            s += 1;
                        }
                        if let Ok(toks) = build(self.bpe, cache, h, mk, &text[s..], kmax)
                            && !toks.is_empty()
                        {
                            self.chr.last = Some((s, mk.len()));
                            self.used_src = Some(src);
                            return Proposal { prop: Some(Prop { toks, matched: bp.matched }), miss: false, fused: true };
                        }
                    }
                }
                // The token candidates: the self lookup, or the token lookup if it matches longer.
                let bpe = self.bpe;
                let bytes = |p: &Option<Prop>| p.as_ref().map_or(0, |bp| bpe.decode(&h[i - bp.matched.min(i)..]).len());
                let (b_bytes, tk_bytes) = (bytes(&b), bytes(&tk));
                let use_tok = tk.is_some() && tk_bytes > b_bytes;
                let (alt, alt_bytes) = if use_tok { (tk, tk_bytes) } else { (b, b_bytes) };
                match a {
                    Some((src, e, l)) if !(open && alt.is_some()) && l >= alt_bytes => {
                        let p = self.text_prop(cache, h, src, e, l, kmax);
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
            Kind::Oracle { .. } => none,
        }
    }

    fn commit(&mut self, prop: &[u32], accepted: usize) {
        match self.kind {
            Kind::Tok { .. } => self.tok.commit(accepted),
            Kind::Char { .. } | Kind::Combined { .. } => {
                if self.used_src.is_some() {
                    self.chr.commit(self.bpe, prop, accepted);
                }
                if self.used_tok {
                    self.tok.commit(accepted);
                }
            }
            _ => {}
        }
    }
}

/// Ovis's tokens so far and their index by token.
type History<'a> = (&'a [u32], &'a HashMap<u32, Vec<u32>>);

/// The oracle: the longest continuation of `future` anywhere in `srcs`, or
/// in `own` (Ovis's tokens so far, indexed by `own_index`).
fn oracle(srcs: &[&TokSource], own: Option<History<'_>>, future: &[u32], kmax: usize) -> Option<Prop> {
    let first = future.first()?;
    let from_srcs = srcs.iter().flat_map(|src| {
        src.index.get(first).into_iter().flatten().map(|&p| &src.toks[p as usize..(p as usize + kmax).min(src.toks.len())])
    });
    let from_own = own.into_iter().flat_map(|(h, index)| {
        index.get(first).into_iter().flatten().map(move |&p| &h[p as usize..(p as usize + kmax).min(h.len())])
    });
    let mut best: Option<(usize, &[u32])> = None;
    for v in from_srcs.chain(from_own) {
        let l = lcp(v, future);
        if best.is_none_or(|(b, _)| l > b) {
            best = Some((l, v));
        }
    }
    best.map(|(l, v)| Prop { toks: v.to_vec(), matched: l })
}

/// Bucket of an accepted count: 0, 1-2, 3-7, 8+.
fn bucket(a: usize) -> usize {
    match a {
        0 => 0,
        1..=2 => 1,
        3..=7 => 2,
        _ => 3,
    }
}

/// One page under one drafter and policy.
pub fn simulate(page: &Prepared, kind: &Kind, policy: Policy, bpe: &Bpe, cache: &mut Cache) -> PageRun {
    let t = &page.t;
    let n = t.len();
    let mut d = Drafter::new(kind, page, bpe);
    let mut out = PageRun { drafts: Vec::with_capacity(n / 2 + 1), stats: Stats::default() };
    let mut i = 0;
    let mut streak = 3;
    // The oracle's index of Ovis's own tokens, up to `seen`.
    let mut own_index: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut seen = 0;
    while i < n {
        let kmax = policy.kmax();
        let p = if let Kind::Oracle { srcs, own } = kind {
            let own = own.then(|| {
                while seen < i {
                    own_index.entry(t[seen]).or_default().push(seen as u32);
                    seen += 1;
                }
                (&t[..i], &own_index)
            });
            let srcs: Vec<&TokSource> = srcs.iter().map(|&s| &page.toks[s]).collect();
            Proposal { prop: oracle(&srcs, own, &t[i..], kmax), miss: false, fused: false }
        } else {
            d.propose(cache, &t[..i], kmax)
        };
        let s = &mut out.stats;
        s.boundary_miss += u64::from(p.miss);
        s.fused += u64::from(p.fused);
        let prop = p.prop.unwrap_or_default();
        let k = policy.k(prop.matched, streak).min(prop.toks.len());
        let draft = &prop.toks[..k];
        let a = lcp(draft, &t[i..]);
        let emit = (a + 1).min(n - i);
        d.commit(draft, a);
        streak = Policy::next_streak(streak, k, a);
        s.rounds += 1;
        s.tokens += emit as u64;
        s.no_prop += u64::from(k == 0);
        s.draft_tokens += k as u64;
        s.hist[bucket(a)] += 1;
        let r = usize::from(page.in_table[i]);
        s.region[r][0] += 1;
        s.region[r][1] += emit as u64;
        out.drafts.push(k as u8);
        i += emit;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_step_cost_interpolates_and_extrapolates() {
        assert!((step_ms(1.0) - 5.48).abs() < 1e-9);
        assert!((step_ms(3.0) - 6.62).abs() < 1e-9);
        assert!((step_ms(12.0) - 13.48).abs() < 1e-9);
        assert!((step_ms(32.0) - 33.28).abs() < 1e-9);
        assert!((break_even(1, 3) - 7.36 / 5.48).abs() < 1e-9);
        assert!((break_even(2, 7) - 16.64 / 5.88).abs() < 1e-9);
    }

    #[test]
    fn batches_refill_their_slots() {
        // One slot: every round alone.
        let pages = vec![vec![1, 1], vec![4]];
        assert!((batch_cost(&pages, 1) - (5.48 * 2.0 + 7.36)).abs() < 1e-9);
        // Two slots: rows 1+4, then 1.
        assert!((batch_cost(&pages, 2) - (step_ms(5.0) + 5.48)).abs() < 1e-9);
        // Three pages, two slots: the third takes the first free slot.
        let pages = vec![vec![1], vec![1, 1, 1], vec![2, 2]];
        assert!((batch_cost(&pages, 2) - (5.88 + step_ms(3.0) + step_ms(3.0))).abs() < 1e-9);
    }

    #[test]
    fn lcp_counts_the_common_prefix() {
        assert_eq!(lcp(&[1, 2, 3], &[1, 2, 4]), 2);
        assert_eq!(lcp(&[], &[1]), 0);
        assert_eq!(lcp(&[1, 2], &[1, 2, 3]), 2);
    }

    fn page(t: Vec<u32>, vision: Vec<u32>) -> Prepared {
        let n = t.len();
        Prepared { t, in_table: vec![false; n], toks: vec![TokSource::new(vision)], chars: Vec::new() }
    }

    #[test]
    fn rounds_emit_the_accepted_tokens_plus_one() {
        // Vision holds the whole stream but the 9 that Ovis writes instead of 5.
        let p = page(vec![1, 2, 3, 4, 9, 6, 7, 8], vec![1, 2, 3, 4, 5, 6, 7, 8]);
        let kind = Kind::Tok { src: 0, m: 1, pick: Pick::Longest };
        let bpe = Bpe::default();
        let run = simulate(&p, &kind, Policy::Fixed(3), &bpe, &mut Cache::new());
        // i=0: no history, plain step (1). i=1: after [1], propose 2 3 4: all accepted, +9 (4 tokens).
        // i=5: after ..9: 9 is not in Vision: plain step (1, the 6). i=6: after 6, propose 7 8: accepted, then
        // the stream ends: 2 tokens.
        assert_eq!(run.stats.rounds, 4);
        assert_eq!(run.stats.tokens, 8);
        assert_eq!(run.drafts, vec![0, 3, 0, 2]);
        assert_eq!(run.stats.hist, [2, 1, 1, 0]);
        assert_eq!(run.stats.no_prop, 2);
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
    fn the_streak_doubles_on_full_acceptance_and_falls_back_on_a_miss() {
        assert_eq!(Policy::next_streak(3, 3, 3), 6);
        assert_eq!(Policy::next_streak(12, 12, 12), KMAX);
        assert_eq!(Policy::next_streak(6, 6, 4), 5);
        assert_eq!(Policy::next_streak(6, 6, 0), 2);
        // A round without a draft leaves it.
        assert_eq!(Policy::next_streak(6, 0, 0), 6);
        assert_eq!(Policy::Streak.k(0, 6), 6);
        assert_eq!(Policy::Gated.k(1, 6), 0);
        assert_eq!(Policy::Double.k(3, 6), 6);
    }

    #[test]
    fn the_oracle_takes_the_longest_continuation_of_any_source_or_the_history() {
        // Future 7 8 9: Vision has 7 8 (then 0), the history has 7 8 9 (but cut at its end).
        let v = TokSource::new(vec![7, 8, 0]);
        let h = [7, 8, 9, 1];
        let mut index: HashMap<u32, Vec<u32>> = HashMap::new();
        for (p, &x) in h.iter().enumerate() {
            index.entry(x).or_default().push(p as u32);
        }
        let p = oracle(&[&v], Some((&h[..], &index)), &[7, 8, 9, 2], 4).expect("match");
        assert_eq!(p.toks, vec![7, 8, 9, 1]);
        assert_eq!(p.matched, 3);
        assert_eq!(oracle(&[&v], None, &[7, 8, 9], 4).expect("match").toks, vec![7, 8, 0]);
        assert!(oracle(&[&v], None, &[5], 4).is_none());
        // Through simulate: the stream repeats itself, the oracle copies its own history.
        let p = page(vec![1, 2, 3, 1, 2, 3, 4], vec![]);
        let kind = Kind::Oracle { srcs: Vec::new(), own: true };
        let run = simulate(&p, &kind, Policy::Fixed(3), &Bpe::default(), &mut Cache::new());
        // 1, 2, 3 one by one (nothing earlier), then 1 2 3 proposed at i=3: 3 accepted + 4.
        assert_eq!(run.drafts, vec![0, 0, 0, 3]);
        assert_eq!(run.stats.tokens, 7);
    }

    #[test]
    fn picks_order_by_length_or_distance() {
        let c = [(3, 2), (5, 9), (3, 6)];
        assert_eq!(pick_best(c.into_iter(), 5, Pick::Longest), Some((5, 9)));
        assert_eq!(pick_best(c.into_iter(), 5, Pick::Cursor), Some((3, 6)));
        assert_eq!(pick_best(c.into_iter(), 10, Pick::Cursor), Some((5, 9)));
    }
}
