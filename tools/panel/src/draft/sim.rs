//! The simulator: drafters that see only the tokens Ovis has written so far,
//! the acceptance of each round against Ovis's own greedy tokens, and the
//! cost model.
//!
//! A round at position `i` of the true stream `t`: the drafter proposes `d`
//! from `t[..i]`; the engine verifies `d` in one step of `k + 1` rows; the
//! accepted `a` is the longest common prefix of `d` and `t[i..]`, and the round
//! emits `a + 1` tokens (the accepted ones and the one the verify step yields),
//! the last round fewer if the stream ends.
//!
//! The drafters themselves are the `lookup-draft` crate's (`engine/lookup-draft`),
//! the same code the Ovis engine runs while it decodes.

use std::collections::HashMap;

pub use lookup_draft::{CharSource, Drafter, Kind, Pick, Prop, Proposal, Sources, TokSource, lcp};

use super::bpe::{Bpe, Cache};

/// Measured decode step (ms) at a number of rows.
pub const STEP_POINTS: [(f64, f64); 5] = [(1.0, 5.48), (2.0, 5.88), (4.0, 7.36), (8.0, 10.32), (16.0, 16.64)];

/// The longest draft any policy proposes.
pub const KMAX: usize = 15;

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

/// The cost of one decode step.
pub trait Cost: Sync {
    /// ms of one step of `pages` pages and `rows` rows in all, the widest
    /// page `widest` rows; `spec`: a verify round of speculative decoding,
    /// else a plain step (one row per page). NaN when the model cannot cost it.
    fn step(&self, pages: usize, rows: usize, widest: usize, spec: bool) -> f64;
}

/// The built-in model: [`step_ms`] of the row count, whatever the shape.
pub struct Points;

impl Cost for Points {
    fn step(&self, _pages: usize, rows: usize, _widest: usize, _spec: bool) -> f64 {
        step_ms(rows as f64)
    }
}

/// The tokens per round at which speculative rounds of draft `k` for `p`
/// pages cost as much as plain decoding.
pub fn break_even(cost: &dyn Cost, p: usize, k: usize) -> f64 {
    cost.step(p, p * (k + 1), k + 1, true) / cost.step(p, p, 1, false)
}

/// The total ms of decoding `pages` with `slots` decode slots (continuous
/// batching: a finished page's slot takes the next page at once). Each page is
/// its rounds' row counts; each step every busy slot runs one round, costed
/// by `cost` as a verify round when `spec`.
pub fn batch_cost(pages: &[Vec<u16>], slots: usize, model: &dyn Cost, spec: bool) -> f64 {
    let mut next = 0;
    let mut active: Vec<(usize, usize)> = Vec::with_capacity(slots);
    let mut total = 0.0;
    loop {
        while active.len() < slots && next < pages.len() {
            if !pages[next].is_empty() {
                active.push((next, 0));
            }
            next += 1;
        }
        if active.is_empty() {
            return total;
        }
        let rows: usize = active.iter().map(|&(p, r)| usize::from(pages[p][r])).sum();
        let widest = active.iter().map(|&(p, r)| usize::from(pages[p][r])).max().unwrap_or(0);
        total += model.step(active.len(), rows, widest, spec);
        for a in &mut active {
            a.1 += 1;
        }
        active.retain(|&(p, r)| r < pages[p].len());
    }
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

/// One page as the drafters see it. Page text: its [`Debug`] form shows
/// only counts.
#[derive(Clone, Default)]
pub struct Prepared {
    /// Ovis's tokens, the stop token last when it stopped.
    pub t: Vec<u32>,
    /// Per token: does it end inside an HTML table?
    pub in_table: Vec<bool>,
    /// The page's free text (token and text sources).
    pub src: Sources,
}

impl std::fmt::Debug for Prepared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // `Sources` shows counts only (`lookup_draft`).
        write!(f, "Prepared {{ tokens: {}, src: {:?} }}", self.t.len(), self.src)
    }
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
    simulate_dump(page, kind, policy, bpe, cache, None)
}

/// [`simulate`], and with `every` the draft for every position `i` of the
/// stream (`every[i]`, `i < t.len()`): at a round's start the round's own
/// draft; inside a round (a position no round starts at while the drafts
/// are verified exactly) what the drafter would propose there from `t[..i]`,
/// its lookup cursors as the rounds so far left them. Those extra proposals
/// change nothing the simulated rounds see: the drafter's indexes only grow
/// with the history, and its cursors move only when a round commits.
/// The oracle has no extra proposals.
pub fn simulate_dump(
    page: &Prepared,
    kind: &Kind,
    policy: Policy,
    bpe: &Bpe,
    cache: &mut Cache,
    mut every: Option<&mut Vec<Vec<u32>>>,
) -> PageRun {
    let t = &page.t;
    let n = t.len();
    if let Some(e) = every.as_deref_mut() {
        e.clear();
        e.resize(n, Vec::new());
    }
    let in_table = |i: usize| i > 0 && page.in_table[i - 1];
    let mut d = Drafter::new(kind, &page.src, bpe);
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
            let srcs: Vec<&TokSource> = srcs.iter().map(|&s| &page.src.toks[s]).collect();
            Proposal { prop: oracle(&srcs, own, &t[i..], kmax), miss: false, fused: false }
        } else {
            d.propose(cache, &t[..i], in_table(i), kmax)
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
        if let Some(e) = every.as_deref_mut() {
            e[i] = draft.to_vec();
            if !matches!(kind, Kind::Oracle { .. }) {
                for j in i + 1..i + emit {
                    let p = d.propose(cache, &t[..j], in_table(j), kmax).prop.unwrap_or_default();
                    let k = policy.k(p.matched, streak).min(p.toks.len());
                    e[j] = p.toks[..k].to_vec();
                }
            }
        }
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
        assert!((break_even(&Points, 1, 3) - 7.36 / 5.48).abs() < 1e-9);
        assert!((break_even(&Points, 2, 7) - 16.64 / 5.88).abs() < 1e-9);
    }

    #[test]
    fn batches_refill_their_slots() {
        // One slot: every round alone.
        let pages = vec![vec![1, 1], vec![4]];
        assert!((batch_cost(&pages, 1, &Points, true) - (5.48 * 2.0 + 7.36)).abs() < 1e-9);
        // Two slots: rows 1+4, then 1.
        assert!((batch_cost(&pages, 2, &Points, true) - (step_ms(5.0) + 5.48)).abs() < 1e-9);
        // Three pages, two slots: the third takes the first free slot.
        let pages = vec![vec![1], vec![1, 1, 1], vec![2, 2]];
        assert!((batch_cost(&pages, 2, &Points, true) - (5.88 + step_ms(3.0) + step_ms(3.0))).abs() < 1e-9);
    }

    /// Records each step's shape.
    struct Shapes(std::sync::Mutex<Vec<(usize, usize, usize, bool)>>);

    impl Cost for Shapes {
        fn step(&self, pages: usize, rows: usize, widest: usize, spec: bool) -> f64 {
            self.0.lock().unwrap().push((pages, rows, widest, spec));
            1.0
        }
    }

    #[test]
    fn a_batch_step_reports_its_pages_rows_and_widest_page() {
        let shapes = Shapes(std::sync::Mutex::new(Vec::new()));
        let pages = vec![vec![1, 3], vec![2], vec![4]];
        assert!((batch_cost(&pages, 2, &shapes, true) - 2.0).abs() < 1e-9);
        assert_eq!(*shapes.0.lock().unwrap(), vec![(2, 3, 2, true), (2, 7, 4, true)]);
    }

    fn page(t: Vec<u32>, vision: Vec<u32>) -> Prepared {
        let n = t.len();
        Prepared { t, in_table: vec![false; n], src: Sources { toks: vec![TokSource::new(vision)], chars: Vec::new() } }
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

    /// Rounds of exact verification replayed from per-position drafts: (rounds, tokens).
    fn replay(t: &[u32], every: &[Vec<u32>]) -> (u64, u64) {
        let (mut i, mut rounds) = (0, 0);
        while i < t.len() {
            i += (lcp(&every[i], &t[i..]) + 1).min(t.len() - i);
            rounds += 1;
        }
        (rounds, t.len() as u64)
    }

    #[test]
    fn dumped_drafts_replay_the_simulated_rounds() {
        let t = vec![1, 2, 3, 4, 9, 6, 7, 8, 1, 2, 3, 4, 9, 6, 1, 2, 5];
        let p = page(t.clone(), vec![1, 2, 3, 4, 5, 6, 7, 8]);
        for kind in [Kind::Tok { src: 0, m: 1, pick: Pick::Cursor }, Kind::Own { m: 2 }] {
            for k in [1, 2, 3, 4] {
                let mut every = Vec::new();
                let bpe = Bpe::default();
                let run = simulate_dump(&p, &kind, Policy::Fixed(k), &bpe, &mut Cache::new(), Some(&mut every));
                assert_eq!(every.len(), t.len());
                assert!(every.iter().all(|d| d.len() <= k));
                assert_eq!(replay(&t, &every), (run.stats.rounds, run.stats.tokens), "{kind:?} k={k}");
                // The dump changes nothing the rounds see.
                let plain = simulate(&p, &kind, Policy::Fixed(k), &bpe, &mut Cache::new());
                assert_eq!((plain.drafts, plain.stats), (run.drafts, run.stats));
            }
        }
        // Positions inside a round get the drafter's proposal there: after [1 2], Vision continues 3 4 5.
        let mut every = Vec::new();
        simulate_dump(
            &p,
            &Kind::Tok { src: 0, m: 1, pick: Pick::Longest },
            Policy::Fixed(3),
            &Bpe::default(),
            &mut Cache::new(),
            Some(&mut every),
        );
        assert_eq!(every[1], vec![2, 3, 4]);
        assert_eq!(every[2], vec![3, 4, 5]);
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
}
