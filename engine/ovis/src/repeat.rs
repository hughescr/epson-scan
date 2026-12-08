//! Runaway detection for greedy decoding: a row whose output has become one
//! short unit repeated over and over.
//!
//! The model sometimes falls into a loop (the same few tokens again and
//! again) and would run on to its token limit (16384 for the card), which is
//! the most expensive thing a page can do: a lone looping row decodes about
//! 15,000 steps at about 5 ms each.
//!
//! A page whose text truly repeats one unit for `SPAN` tokens and then
//! stops would also be cut, and read as `truncated`; none of the 362
//! synthetic pages comes within a factor of two of it. Such a page never ends on a stop token,
//! so its reading is `stopped == false` and the server answers `truncated`
//! with no text, whether it is cut at the limit or earlier. [`Guard`] ends
//! the row as soon as its output ends in a periodic run long enough that a
//! page's real text does not contain one: the answer is the same
//! (`truncated`), unless the model would have left the loop by itself and
//! stopped before the limit.
//!
//! The test is incremental and exact on token ids: for each period `p` in
//! `1..=max_period` it keeps the number of consecutive latest tokens equal to
//! the token `p` before them; when that run plus `p` reaches `span`, the last
//! `span` tokens are `p`-periodic and the row is a runaway.

/// Default largest period, in tokens (the card's own clean-up of a truncated
/// repeat looks at units of up to 200 characters).
pub const MAX_PERIOD: usize = 200;

/// Default length, in tokens, of a periodic tail that ends a row. On the
/// 362 synthetic pages (ARCHITECTURE.md, "Runaway pages") the longest such
/// run in a page that stopped is 850 tokens (a page that prints one
/// paragraph five times), and every runaway's loop is this long by its
/// 3,200th token.
pub const SPAN: usize = 2048;

/// Periodic-tail detector of one decode row.
#[derive(Debug, Clone)]
pub struct Guard {
    /// `runs[p - 1]`: how many of the latest tokens each equal the token `p`
    /// before them.
    runs: Vec<u32>,
    span: usize,
}

impl Guard {
    /// A guard that fires once the output ends in `span` tokens that repeat
    /// with a period of at most `max_period` (`max_period` is capped at
    /// `span / 2`, so a run always holds at least two whole units).
    pub fn new(max_period: usize, span: usize) -> Guard {
        Guard { runs: vec![0; max_period.min(span / 2)], span }
    }

    /// Feeds the newest token: `out` is the row's output so far, its last
    /// element the token just appended. Returns true when the row is a runaway.
    pub fn push(&mut self, out: &[i32]) -> bool {
        let Some((&t, before)) = out.split_last() else { return false };
        let n = before.len();
        let mut hit = false;
        for (k, run) in self.runs.iter_mut().enumerate() {
            let p = k + 1;
            if n >= p && before[n - p] == t {
                *run += 1;
                hit |= *run as usize + p >= self.span;
            } else {
                *run = 0;
            }
        }
        hit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(g: &mut Guard, toks: &[i32]) -> Option<usize> {
        (1..=toks.len()).find(|&n| g.push(&toks[..n]))
    }

    #[test]
    fn fires_on_a_long_loop_only() {
        // Varied text, then a 3-token unit repeated.
        let mut toks: Vec<i32> = (0..500).collect();
        for _ in 0..400 {
            toks.extend([7, 8, 9]);
        }
        let mut g = Guard::new(200, 64);
        // The periodic tail starts at index 500; it covers 64 tokens at index 563.
        assert_eq!(feed(&mut g, &toks), Some(564));
        // A shorter loop does not fire.
        let mut g = Guard::new(200, 64);
        let short: Vec<i32> = (0..500).chain([7, 8, 9].repeat(21)).chain(500..600).collect();
        assert_eq!(feed(&mut g, &short), None);
    }

    #[test]
    fn a_long_period_needs_two_units() {
        // Period 150 > span / 2 is not watched: 2 units of 150 = 300 tokens
        // never fire a guard of span 256 (its periods go to 128).
        let unit: Vec<i32> = (1000..1150).collect();
        let toks: Vec<i32> = unit.repeat(2);
        let mut g = Guard::new(200, 256);
        assert_eq!(feed(&mut g, &toks), None);
        // Period 100 repeated: fires once the tail is 256 tokens long.
        let toks: Vec<i32> = (0..50).chain((2000..2100).cycle().take(400)).collect();
        let mut g = Guard::new(200, 256);
        assert_eq!(feed(&mut g, &toks), Some(50 + 256));
    }

    #[test]
    fn single_token_repeat() {
        let toks = vec![5; 3000];
        let mut g = Guard::new(MAX_PERIOD, SPAN);
        assert_eq!(feed(&mut g, &toks), Some(SPAN));
    }
}
