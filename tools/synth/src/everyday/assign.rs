//! Builds and extends the everyday table.
//!
//! [`update`] is a pure function of (design: seed, pages, rules, emphasis; previous table). It
//!
//! 1. keeps every previous entry that is still valid (page exists, type still in the subset, page still
//!    suits it, documents still distinct);
//! 2. fills what is missing: first one stress page per type while stress pages are below the even share,
//!    then the remaining copies on the least-loaded suitable pages, most constrained types first, ties
//!    broken by a seeded hash (a second stress page for one type is the last resort among equals);
//! 3. balances: while the per-page counts differ by more than one, moves single entries along the
//!    shortest chain of valid moves from a page with the most to a page with the fewest. Each chain moves
//!    one entry per hop and changes no other page's count.
//!
//! Stability: an entry moves only in step 3 (or is dropped in step 1 because it became invalid). Adding a
//! page that adds no constraint takes exactly the entries it needs to reach the new even share, one per
//! missing slot (3 for 66 pages, 244 balanced slots), each moved from a page that is above the share. A longer
//! chain, and so more moves, is needed only when a tag rule blocks the direct move.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::{Design, MIN_PER_PAGE, PageInfo, Pick};
use crate::plan::VariantType;
use crate::rng::derive;

struct State<'a> {
    d: &'a Design,
    types: Vec<VariantType>,
    copies: BTreeMap<VariantType, Vec<usize>>,
    /// Entries per page that count toward the balance.
    load: Vec<usize>,
    /// Entries per page of pinned types (see `Rule::pinned`): spread evenly among the pages that can take them.
    pin_load: Vec<usize>,
    /// Entries carried over from the previous table: moved last when balancing.
    locked: BTreeSet<(usize, VariantType)>,
    /// How many pages the type may go on at all; fewer means more constrained.
    options: BTreeMap<VariantType, usize>,
    /// Page indices in a seeded pseudo-random order, the order balancing explores neighbours in.
    shuffled: Vec<usize>,
}

impl<'a> State<'a> {
    fn new(d: &'a Design) -> State<'a> {
        let types = d.types();
        let options = types.iter().map(|&t| (t, d.pages.iter().filter(|p| d.suits(p, t)).count())).collect();
        let mut shuffled: Vec<usize> = (0..d.pages.len()).collect();
        shuffled.sort_by_key(|&i| (derive(d.seed, &d.pages[i].id), i));
        State {
            d,
            copies: types.iter().map(|&t| (t, Vec::new())).collect(),
            types,
            load: vec![0; d.pages.len()],
            pin_load: vec![0; d.pages.len()],
            locked: BTreeSet::new(),
            options,
            shuffled,
        }
    }

    fn page(&self, i: usize) -> &PageInfo {
        &self.d.pages[i]
    }

    fn hash(&self, page: usize, t: VariantType) -> u64 {
        derive(derive(self.d.seed, &self.page(page).id), &t.key())
    }

    fn type_hash(&self, t: VariantType) -> u64 {
        derive(self.d.seed, &t.key())
    }

    fn deficit(&self, t: VariantType) -> usize {
        self.d.demand(t).saturating_sub(self.copies[&t].len())
    }

    /// The type's copies if `add` joined and `drop` left.
    fn pages_of(&self, t: VariantType, add: usize, drop: Option<usize>) -> Vec<&PageInfo> {
        self.copies[&t].iter().filter(|&&c| Some(c) != drop).map(|&c| self.page(c)).chain([self.page(add)]).collect()
    }

    /// Whether `page` may take a copy of `t` replacing the copy at `drop`: it suits the type, its document
    /// has no other copy, and the type's `wants` stay met once the type is complete.
    fn fits(&self, t: VariantType, page: usize, drop: Option<usize>) -> bool {
        if !self.d.suits(self.page(page), t) {
            return false;
        }
        let after = self.pages_of(t, page, drop);
        let docs: BTreeSet<&str> = after.iter().map(|p| p.doc.as_str()).collect();
        let complete = after.len() >= self.d.demand(t);
        docs.len() == after.len() && (!complete || self.d.wants_met(t, &after))
    }

    fn counter(&mut self, t: VariantType) -> &mut Vec<usize> {
        if self.d.pinned(t) { &mut self.pin_load } else { &mut self.load }
    }

    fn add(&mut self, t: VariantType, page: usize, lock: bool) {
        self.copies.entry(t).or_default().push(page);
        self.counter(t)[page] += 1;
        if lock {
            self.locked.insert((page, t));
        }
    }

    fn remove(&mut self, t: VariantType, page: usize) {
        self.copies.entry(t).or_default().retain(|&c| c != page);
        self.counter(t)[page] -= 1;
        self.locked.remove(&(page, t));
    }

    fn keep(&mut self, prev: &[Pick]) {
        let index: BTreeMap<&str, usize> = self.d.pages.iter().enumerate().map(|(i, p)| (p.id.as_str(), i)).collect();
        let mut sorted = prev.to_vec();
        sorted.sort();
        for p in &sorted {
            let Some(&i) = index.get(p.page.as_str()) else { continue };
            if self.d.demand(p.ty) > 0 && self.deficit(p.ty) > 0 && !self.copies[&p.ty].contains(&i) && self.fits(p.ty, i, None) {
                self.add(p.ty, i, true);
            }
        }
    }

    /// Stress pages are few: give each one a type that has no stress page yet, up to the even share, so that
    /// types pair a stress with a realistic page wherever the counts allow.
    fn anchor_stress(&mut self) {
        let share =
            self.types.iter().filter(|&&t| !self.d.pinned(t)).map(|&t| self.d.demand(t)).sum::<usize>() / self.d.pages.len();
        loop {
            let mut stress: Vec<usize> = (0..self.d.pages.len()).filter(|&i| !self.page(i).realistic()).collect();
            stress.sort_by_key(|&i| (self.load[i], derive(self.d.seed, &self.page(i).id)));
            let mut progress = false;
            for p in stress {
                if self.load[p] >= share {
                    continue;
                }
                let best = self
                    .types
                    .iter()
                    .copied()
                    .filter(|&t| {
                        !self.d.pinned(t)
                            && self.deficit(t) > 0
                            && self.copies[&t].iter().all(|&c| self.page(c).realistic())
                            && self.fits(t, p, None)
                    })
                    .min_by_key(|&t| (self.options[&t], self.hash(p, t)));
                if let Some(t) = best {
                    self.add(t, p, false);
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
    }

    fn fill(&mut self) -> Result<(), String> {
        loop {
            let mut open: Vec<VariantType> = self.types.iter().copied().filter(|&t| self.deficit(t) > 0).collect();
            if open.is_empty() {
                return Ok(());
            }
            open.sort_by_key(|&t| (self.options[&t], self.type_hash(t)));
            for t in open {
                // A second stress page for one type wastes a stress slot: stress pages are few, and every
                // type that has one can be paired with a realistic page.
                let second_stress =
                    |s: &State, p: usize| !s.page(p).realistic() && s.copies[&t].iter().any(|&c| !s.page(c).realistic());
                // A pinned type has few pages to choose from: it pairs a stress page with a realistic one where it
                // can, then spreads over the pages.
                let same_family =
                    |s: &State, p: usize| s.copies[&t].iter().any(|&c| s.page(c).realistic() == s.page(p).realistic());
                let key = |s: &State, p: usize| {
                    if s.d.pinned(t) {
                        (usize::from(same_family(s, p)), s.pin_load[p], s.hash(p, t))
                    } else {
                        (s.load[p], usize::from(second_stress(s, p)), s.hash(p, t))
                    }
                };
                let best = (0..self.d.pages.len()).filter(|&p| self.fits(t, p, None)).min_by_key(|&p| key(self, p));
                let Some(p) = best else { return Err(format!("no page can take another copy of {}", t.key())) };
                self.add(t, p, false);
            }
        }
    }

    /// The entries of page `a` in the order balancing prefers to move them: new ones first.
    fn movable(&self, a: usize) -> Vec<VariantType> {
        let mut on: Vec<VariantType> =
            self.types.iter().copied().filter(|&t| !self.d.pinned(t) && self.copies[&t].contains(&a)).collect();
        on.sort_by_key(|&t| (self.locked.contains(&(a, t)), self.hash(a, t)));
        on
    }

    /// One chain of moves from a page with `hi` entries to one with `lo`, or `None`.
    fn chain(&self, hi: usize, lo: usize) -> Option<Vec<(usize, usize, VariantType)>> {
        let n = self.d.pages.len();
        let mut parent: Vec<Option<(usize, VariantType)>> = vec![None; n];
        let mut seen = vec![false; n];
        let mut queue = VecDeque::new();
        for &i in self.shuffled.iter().filter(|&&i| self.load[i] == hi) {
            seen[i] = true;
            queue.push_back(i);
        }
        while let Some(a) = queue.pop_front() {
            let mut used = BTreeSet::new();
            let mut at = a;
            while let Some((from, t)) = parent[at] {
                used.insert(t);
                at = from;
            }
            for t in self.movable(a).into_iter().filter(|t| !used.contains(t)) {
                for &b in &self.shuffled {
                    if seen[b] || !self.fits(t, b, Some(a)) {
                        continue;
                    }
                    seen[b] = true;
                    parent[b] = Some((a, t));
                    if self.load[b] == lo {
                        let mut path = Vec::new();
                        let mut at = b;
                        while let Some((from, ty)) = parent[at] {
                            path.push((from, at, ty));
                            at = from;
                        }
                        return Some(path);
                    }
                    queue.push_back(b);
                }
            }
        }
        None
    }

    fn balance(&mut self) -> Result<(), String> {
        loop {
            let hi = self.load.iter().copied().max().unwrap_or(0);
            let lo = self.load.iter().copied().min().unwrap_or(0);
            if hi <= lo + 1 {
                return Ok(());
            }
            let Some(path) = self.chain(hi, lo) else {
                return Err(format!(
                    "cannot balance: pages carry between {lo} and {hi} entries and no chain of valid moves evens them"
                ));
            };
            for (from, to, t) in path {
                self.remove(t, from);
                self.add(t, to, false);
            }
        }
    }

    fn picks(&self) -> Vec<Pick> {
        let mut out: Vec<Pick> = self
            .copies
            .iter()
            .flat_map(|(&t, pages)| pages.iter().map(move |&p| (p, t)))
            .map(|(p, t)| Pick { page: self.page(p).id.clone(), ty: t })
            .collect();
        out.sort();
        out
    }
}

/// The table for this design, starting from `prev` (empty to build from nothing).
pub fn update(d: &Design, prev: &[Pick]) -> Result<Vec<Pick>, String> {
    if d.pages.is_empty() {
        return Err("no pages".to_string());
    }
    let total: usize = d.types().iter().filter(|&&t| !d.pinned(t)).map(|&t| d.demand(t)).sum();
    if total < MIN_PER_PAGE * d.pages.len() {
        return Err(format!("{} entries cannot give {} pages {MIN_PER_PAGE} degraded variants each", total, d.pages.len()));
    }
    let mut s = State::new(d);
    s.keep(prev);
    s.anchor_stress();
    s.fill()?;
    s.balance()?;
    let picks = s.picks();
    let bad = d.violations(&picks);
    if bad.is_empty() { Ok(picks) } else { Err(format!("assignment breaks the rules: {}", bad.join("; "))) }
}
