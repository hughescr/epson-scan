//! A measured cost table (`panel draft --costs FILE`) in place of the
//! built-in step points: plain steps, verify rounds by page and row count,
//! the host gap of a loop that reads every round back, and the extra
//! dispatches a round pays per drafted position.
//!
//! The file has one entry per line, fields separated by white space, `#`
//! starting a comment:
//!
//! - `plain R MS`: a plain decode step of `R` rows (one per page).
//! - `round P R MS`: a verify round of `P` pages and `R` rows in all.
//! - `gap P MS`: added to every verify round of `P` pages (nearest smaller
//!   `P` listed, else the smallest listed; none listed: 0).
//! - `extra P D MS`: added to a verify round of `P` pages whose widest page
//!   drafts `D` tokens (`D` = widest rows - 1; `D` = 0: 0). Page counts as
//!   for `gap` (none listed: 0).
//!
//! Between listed row counts (or draft depths) a cost is linear; past the
//! last it follows the last two points (one point: proportional), and such
//! verify rounds are counted ([`Measured::beyond`]). A round of more pages
//! than any `round` entry lists, or of fewer than the smallest listed, costs
//! NaN (the report prints `-` for what it cannot cost); of a page count in
//! between, the nearest smaller listed page count's rows.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use super::sim::Cost;

/// Linear interpolation over `pts` (sorted by x, not empty) at `x`, and
/// whether `x` is past the last point.
fn interp(pts: &[(usize, f64)], x: usize) -> (f64, bool) {
    if let Ok(j) = pts.binary_search_by_key(&x, |p| p.0) {
        return (pts[j].1, false);
    }
    let last = pts[pts.len() - 1];
    if pts.len() == 1 {
        return (last.1 * x as f64 / last.0 as f64, x > last.0);
    }
    let j = pts.partition_point(|p| p.0 < x).clamp(1, pts.len() - 1);
    let ((x0, y0), (x1, y1)) = (pts[j - 1], pts[j]);
    (y0 + (y1 - y0) * (x as f64 - x0 as f64) / (x1 as f64 - x0 as f64), x > last.0)
}

/// The measured table.
#[derive(Debug, Default)]
pub struct Measured {
    pub plain: Vec<(usize, f64)>,
    /// Per page count, `(rows, ms)`.
    pub round: BTreeMap<usize, Vec<(usize, f64)>>,
    pub gap: BTreeMap<usize, f64>,
    /// Per page count, `(draft depth, ms)`.
    pub extra: BTreeMap<usize, Vec<(usize, f64)>>,
    /// Which parts a verify round pays: the host gap, the extra dispatches.
    pub with_gap: bool,
    pub with_extra: bool,
    /// Verify rounds costed, and those past the table's rows.
    rounds: AtomicU64,
    beyond: AtomicU64,
}

impl Measured {
    pub fn parse(text: &str) -> Result<Measured, String> {
        let mut m = Measured { with_gap: true, with_extra: true, ..Measured::default() };
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let f: Vec<&str> = line.split_whitespace().collect();
            let bad = || format!("--costs line {}: {line:?}", n + 1);
            let int = |s: &str| s.parse::<usize>().map_err(|_| bad());
            let ms = |s: &str| s.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0).ok_or_else(bad);
            match (f[0], f.len()) {
                ("plain", 3) => m.plain.push((int(f[1]).and_then(|r| if r == 0 { Err(bad()) } else { Ok(r) })?, ms(f[2])?)),
                ("round", 4) => {
                    let (p, r) = (int(f[1])?, int(f[2])?);
                    if p == 0 || r < p {
                        return Err(bad());
                    }
                    m.round.entry(p).or_default().push((r, ms(f[3])?));
                }
                ("gap", 3) => {
                    m.gap.insert(int(f[1])?, ms(f[2])?);
                }
                ("extra", 4) => {
                    let (p, d) = (int(f[1])?, int(f[2])?);
                    if p == 0 || d == 0 {
                        return Err(bad());
                    }
                    m.extra.entry(p).or_default().push((d, ms(f[3])?));
                }
                _ => return Err(bad()),
            }
        }
        if m.plain.is_empty() || m.round.is_empty() {
            return Err("--costs: needs `plain` and `round` entries".into());
        }
        m.plain.sort_by_key(|p| p.0);
        for v in m.round.values_mut().chain(m.extra.values_mut()) {
            v.sort_by_key(|p| p.0);
        }
        let dup = |v: &[(usize, f64)]| v.windows(2).any(|w| w[0].0 == w[1].0);
        if dup(&m.plain) || m.round.values().chain(m.extra.values()).any(|v| dup(v)) {
            return Err("--costs: an entry is listed twice".into());
        }
        Ok(m)
    }

    pub fn load(path: &Path) -> Result<Measured, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("--costs {}: {e}", path.display()))?;
        Measured::parse(&text)
    }

    /// The same table, its verify rounds paying the gap and the extra
    /// dispatches only as asked, its round counts at zero.
    #[must_use]
    pub fn parts(&self, with_gap: bool, with_extra: bool) -> Measured {
        Measured {
            plain: self.plain.clone(),
            round: self.round.clone(),
            gap: self.gap.clone(),
            extra: self.extra.clone(),
            with_gap,
            with_extra,
            ..Measured::default()
        }
    }

    /// The host gap of a verify round of `pages` pages.
    pub fn gap_ms(&self, pages: usize) -> f64 {
        self.gap.range(..=pages).next_back().or_else(|| self.gap.iter().next()).map_or(0.0, |(_, &g)| g)
    }

    /// The extra dispatches of a round of `pages` pages whose widest page
    /// drafts `depth` tokens.
    pub fn extra_ms(&self, pages: usize, depth: usize) -> f64 {
        let pts = self.extra.range(..=pages).next_back().or_else(|| self.extra.iter().next());
        match pts {
            Some((_, pts)) if depth > 0 => interp(pts, depth).0,
            _ => 0.0,
        }
    }

    /// Clears the round counts.
    pub fn reset_counts(&self) {
        self.rounds.store(0, Ordering::Relaxed);
        self.beyond.store(0, Ordering::Relaxed);
    }

    /// Verify rounds costed since [`Measured::reset_counts`], and those past
    /// the table's largest row count for their page count.
    pub fn beyond(&self) -> (u64, u64) {
        (self.rounds.load(Ordering::Relaxed), self.beyond.load(Ordering::Relaxed))
    }
}

impl Cost for Measured {
    fn step(&self, pages: usize, rows: usize, widest: usize, spec: bool) -> f64 {
        if !spec {
            return interp(&self.plain, rows).0;
        }
        let Some((_, pts)) = self.round.range(..=pages).next_back() else {
            return f64::NAN;
        };
        if self.round.keys().next_back().is_some_and(|&p| pages > p) {
            return f64::NAN;
        }
        let (ms, beyond) = interp(pts, rows);
        self.rounds.fetch_add(1, Ordering::Relaxed);
        self.beyond.fetch_add(u64::from(beyond), Ordering::Relaxed);
        let gap = if self.with_gap { self.gap_ms(pages) } else { 0.0 };
        let extra = if self.with_extra { self.extra_ms(pages, widest.saturating_sub(1)) } else { 0.0 };
        ms + gap + extra
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TABLE: &str = "# test\nplain 1 5\nplain 2 6\nplain 4 8\nround 1 1 5.5\nround 1 3 7.5\nround 2 2 6.5\nround 2 4 9 # four\n\
                         gap 1 0.2\ngap 2 0.3\nextra 1 1 0.1\nextra 1 3 0.3\nextra 2 1 0.15\nextra 2 3 0.35\n";

    #[test]
    fn plain_steps_interpolate_and_extrapolate() {
        let m = Measured::parse(TABLE).expect("table");
        assert!((m.step(1, 1, 1, false) - 5.0).abs() < 1e-9);
        assert!((m.step(3, 3, 1, false) - 7.0).abs() < 1e-9);
        assert!((m.step(8, 8, 1, false) - 12.0).abs() < 1e-9);
    }

    #[test]
    fn rounds_add_the_gap_and_the_extra_dispatches() {
        let m = Measured::parse(TABLE).expect("table");
        // One page, 2 rows: 6.5 + gap 0.2 + extra(1) 0.1.
        assert!((m.step(1, 2, 2, true) - 6.8).abs() < 1e-9);
        // Two pages, 3 rows, widest 3: 7.75 + 0.3 + extra(2 pages, 2) 0.25.
        assert!((m.step(2, 3, 3, true) - 8.3).abs() < 1e-9);
        // No draft: the round of one row per page and the gap only.
        assert!((m.step(2, 2, 1, true) - 6.8).abs() < 1e-9);
        // Past the rows listed for one page: the last segment, counted.
        m.reset_counts();
        assert!((m.step(1, 5, 5, true) - (9.5 + 0.2 + 0.4)).abs() < 1e-9);
        assert_eq!(m.beyond(), (1, 1));
        // More pages than listed: no cost.
        assert!(m.step(3, 3, 1, true).is_nan());
        assert!((m.parts(false, false).step(1, 2, 2, true) - 6.5).abs() < 1e-9);
        assert!((m.parts(true, false).step(1, 2, 2, true) - 6.7).abs() < 1e-9);
    }

    #[test]
    fn bad_tables_are_refused() {
        assert!(Measured::parse("plain 1 5\n").is_err());
        assert!(Measured::parse("round 1 1 5\n").is_err());
        assert!(Measured::parse("plain 1 5\nround 2 1 5\n").is_err());
        assert!(Measured::parse("plain 1 5\nplain 1 6\nround 1 1 5\n").is_err());
        assert!(Measured::parse("plain 1 x\nround 1 1 5\n").is_err());
        assert!(Measured::parse("plain 1 5\nround 1 1 5\nwhat 1 2\n").is_err());
        assert!(Measured::parse("plain 1 5\nround 1 1 5\nextra 1 0.2\n").is_err());
        assert!(Measured::parse("plain 1 5\nround 1 1 5\nextra 1 0 0.2\n").is_err());
    }
}
