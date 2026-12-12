//! `panel periodic`: where `engine:ovis`'s runaway guard would end each
//! reading, from the output token ids `ovis-read --out` writes
//! (`<stem>.tokens`, space-separated, the stop token included).
//!
//! The guard (engine/ovis `repeat.rs`) ends a row as soon as its last `span`
//! tokens repeat one unit of `p` tokens, for some `p` up to
//! `min(MAX_PERIOD, span / 2)`: per period it counts the consecutive latest
//! tokens equal to the token `p` before them, and fires when that count plus
//! `p` reaches `span`. Decoding is greedy and a page's tokens do not depend on
//! its batch, so a reading made with a longer span is the same as one made
//! with a shorter span up to the point where the shorter one fires: the token
//! at which each span would fire is read off the one reading.
//!
//! A reading that ends on a stop token stopped; one that does not was cut (by
//! the guard or the token limit) and is answered `truncated` either way.

use std::fmt::Write as _;
use std::path::Path;

/// The guard's largest period, as the engine's.
pub const MAX_PERIOD: usize = 200;

/// The engine's stop tokens (`<|im_end|>`, `<|endoftext|>`).
pub const STOP: [i64; 2] = [248_046, 248_044];

/// The number of tokens after which a guard of `span` fires on `tokens` (the
/// index of the token that makes it fire, plus one), or `None` if it never does.
pub fn fires_at(tokens: &[i64], span: usize) -> Option<usize> {
    let periods = MAX_PERIOD.min(span / 2);
    let mut runs = vec![0_usize; periods];
    for n in 1..tokens.len() {
        let t = tokens[n];
        for (k, run) in runs.iter_mut().enumerate() {
            let p = k + 1;
            if n >= p && tokens[n - p] == t {
                *run += 1;
                if *run + p >= span {
                    return Some(n + 1);
                }
            } else {
                *run = 0;
            }
        }
    }
    None
}

/// The longest periodic stretch (`run + p`, period at most [`MAX_PERIOD`]) of
/// `tokens`: the least span a guard could have and not fire.
pub fn longest_periodic(tokens: &[i64]) -> usize {
    let mut runs = vec![0_usize; MAX_PERIOD];
    let mut best = 0;
    for n in 1..tokens.len() {
        let t = tokens[n];
        for (k, run) in runs.iter_mut().enumerate() {
            let p = k + 1;
            if n >= p && tokens[n - p] == t {
                *run += 1;
                best = best.max(*run + p);
            } else {
                *run = 0;
            }
        }
    }
    best
}

/// The buckets of the longest periodic stretch reported, inclusive.
const BUCKETS: [(usize, usize); 7] = [(0, 95), (96, 256), (257, 512), (513, 850), (851, 1023), (1024, 2047), (2048, usize::MAX)];

/// One reading's facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Page {
    pub tokens: usize,
    pub stopped: bool,
    pub longest: usize,
    /// Where guards of 1024 and 2048 tokens would fire.
    pub at_1024: Option<usize>,
    pub at_2048: Option<usize>,
}

pub fn page(tokens: &[i64]) -> Page {
    Page {
        tokens: tokens.len(),
        stopped: tokens.last().is_some_and(|t| STOP.contains(t)),
        longest: longest_periodic(tokens),
        at_1024: fires_at(tokens, 1024),
        at_2048: fires_at(tokens, 2048),
    }
}

/// The summary of every `*.tokens` file of `dir` (counts only), and per-file
/// rows with the file stem if `per_page`.
pub fn run(dir: &Path, per_page: bool) -> Result<(String, String), String> {
    let mut pages: Vec<(String, Page)> = Vec::new();
    for e in std::fs::read_dir(dir).map_err(|e| format!("--run: {e}"))?.flatten() {
        let path = e.path();
        if path.extension().and_then(|x| x.to_str()) != Some("tokens") {
            continue;
        }
        let text = std::fs::read_to_string(&path).map_err(|e| format!("a tokens file: {e}"))?;
        let ids: Vec<i64> = text.split_whitespace().filter_map(|t| t.parse().ok()).collect();
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_owned();
        pages.push((stem, page(&ids)));
    }
    pages.sort_by(|a, b| a.0.cmp(&b.0));
    let stopped: Vec<&Page> = pages.iter().map(|(_, p)| p).filter(|p| p.stopped).collect();
    let cut: Vec<&Page> = pages.iter().map(|(_, p)| p).filter(|p| !p.stopped).collect();
    let mut out = format!("readings {}: stopped {}, cut {}\n", pages.len(), stopped.len(), cut.len());
    out.push_str("stopped readings by their longest periodic stretch (tokens):");
    for (lo, hi) in BUCKETS {
        let n = stopped.iter().filter(|p| (lo..=hi).contains(&p.longest)).count();
        let _ = write!(out, " {lo}-{hi}: {n};");
    }
    out.push('\n');
    let _ = writeln!(
        out,
        "stopped readings a guard of 1024 would cut: {}; of 2048: {}",
        stopped.iter().filter(|p| p.at_1024.is_some()).count(),
        stopped.iter().filter(|p| p.at_2048.is_some()).count()
    );
    let saved: usize = cut.iter().filter_map(|p| p.at_1024.map(|a| p.tokens.saturating_sub(a))).sum();
    let _ = writeln!(
        out,
        "cut readings: tokens {} in all; a guard of 1024 fires on {} of them, {} tokens sooner in all (median per reading {})",
        cut.iter().map(|p| p.tokens).sum::<usize>(),
        cut.iter().filter(|p| p.at_1024.is_some()).count(),
        saved,
        median(cut.iter().filter_map(|p| p.at_1024.map(|a| p.tokens.saturating_sub(a))).collect())
    );
    let mut rows = String::new();
    if per_page {
        rows.push_str("reading\ttokens\tstopped\tlongest_periodic\tfires_1024\tfires_2048\n");
        for (stem, p) in &pages {
            let at = |x: Option<usize>| x.map_or_else(|| "-".to_owned(), |v| v.to_string());
            let _ = writeln!(rows, "{stem}\t{}\t{}\t{}\t{}\t{}", p.tokens, p.stopped, p.longest, at(p.at_1024), at(p.at_2048));
        }
    }
    Ok((out, rows))
}

fn median(mut v: Vec<usize>) -> usize {
    v.sort_unstable();
    v.get(v.len() / 2).copied().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_loop_fires_once_span_tokens_repeat() {
        // 10 distinct tokens, then a 3-token unit repeated.
        let mut t: Vec<i64> = (100..110).collect();
        for _ in 0..400 {
            t.extend([1, 2, 3]);
        }
        // The run of tokens equal to the one 3 before starts at index 13; it fires
        // when run + 3 reaches the span.
        assert_eq!(fires_at(&t, 1024), Some(13 + 1021));
        assert_eq!(fires_at(&t, 2048), None, "only 1200 tokens of loop");
        assert_eq!(longest_periodic(&t), 1200);
    }

    #[test]
    fn text_that_stops_is_not_cut_below_its_longest_stretch() {
        let mut t: Vec<i64> = (0..50).collect();
        t.extend(0..50);
        t.push(STOP[0]);
        let p = page(&t);
        assert!(p.stopped);
        assert_eq!(p.longest, 100);
        assert_eq!((p.at_1024, p.at_2048), (None, None));
        assert_eq!(fires_at(&t, 100), Some(100));
        assert_eq!(fires_at(&t, 101), None);
    }

    #[test]
    fn a_period_above_the_limit_is_not_a_loop() {
        let unit: Vec<i64> = (1000..1250).collect();
        let mut t = Vec::new();
        for _ in 0..20 {
            t.extend(&unit);
        }
        assert_eq!(longest_periodic(&t), 0);
        assert_eq!(fires_at(&t, 1024), None);
    }
}
