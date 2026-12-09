//! `panel detect`: alternative runaway detectors replayed on the output token
//! ids `ovis-read --out` writes (`<stem>.tokens`, as [`crate::periodic`]).
//!
//! A reading that ends on a stop token is healthy, any other is a runaway the
//! engine's guard cut. Decoding is greedy, so a rule's firing point on a
//! runaway is read off the one reading, and a healthy reading a rule would
//! have cut is a false positive. One pass over a reading keeps, for every unit
//! length `l` up to [`MAX_UNIT`], the run of latest tokens equal to the token
//! `l` before them (the guard's counter) and judges every rule from it:
//!
//! - guard: the run plus `l` reaches the span, `l` at most [`MAX_PERIOD`]
//!   (the engine's rule; spans 2048 (its default), 1024, 512);
//! - tail repeat (HunyuanOCR-1.5, Algorithm 3): the last `l` tokens occur
//!   `1 + run / l` times back to back at the tail; fires at `min_repeats`
//!   copies, `l` at most `max_unit`, a unit of whitespace-only tokens skipped
//!   (it is skipped while the tail has at least `l` whitespace tokens);
//! - hybrid: `R` copies and a periodic stretch (run plus `l`) of `L` tokens,
//!   `l` at most [`HYBRID_UNIT`], whitespace not skipped.
//!
//! The token ids alone cannot say what a token is, so `--tokenizer` points at
//! the model's `tokenizer.json` (byte-level BPE) to find whitespace-only
//! tokens and the tokens inside an HTML table (between `<table` and
//! `</table>`), which splits false positives into table content and prose.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use crate::periodic::{MAX_PERIOD, STOP};

/// The longest unit (period) any rule looks at, in tokens.
pub const MAX_UNIT: usize = 1024;
/// The longest unit of the hybrid rule.
pub const HYBRID_UNIT: usize = 256;
/// Spans of the guard replayed, the engine's default first.
pub const GUARD_SPANS: [usize; 3] = [2048, 1024, 512];
/// `min_repeats` of the tail-repeat rule.
pub const REPEATS: [usize; 6] = [4, 6, 8, 12, 16, 24];
/// `max_unit` of the tail-repeat rule.
pub const UNITS: [usize; 3] = [64, 256, 1024];
/// Repeat counts of the hybrid rule.
pub const HYBRID_R: [usize; 3] = [4, 8, 16];
/// Periodic lengths of the hybrid rule.
pub const HYBRID_L: [usize; 3] = [128, 256, 512];

const N_GUARD: usize = GUARD_SPANS.len();
const N_TAIL: usize = REPEATS.len() * UNITS.len();
const N_HYBRID: usize = HYBRID_R.len() * HYBRID_L.len();
/// The number of rules judged.
pub const N_RULES: usize = N_GUARD + N_TAIL + N_HYBRID;

/// Unit-length buckets of the safety-margin tables (inclusive upper bounds).
const BUCKET_LABELS: [&str; 5] = ["1", "2-8", "9-64", "65-256", ">256 (to 1024)"];

fn bucket(l: usize) -> usize {
    match l {
        1 => 0,
        2..=8 => 1,
        9..=64 => 2,
        65..=256 => 3,
        _ => 4,
    }
}

/// The name of rule `i` of `0..N_RULES`.
pub fn rule_name(i: usize) -> String {
    if i < N_GUARD {
        format!("guard span={}", GUARD_SPANS[i])
    } else if i < N_GUARD + N_TAIL {
        let k = i - N_GUARD;
        format!("tail repeats>={} max_unit={}", REPEATS[k / UNITS.len()], UNITS[k % UNITS.len()])
    } else {
        let k = i - N_GUARD - N_TAIL;
        format!("hybrid repeats>={} len>={}", HYBRID_R[k / HYBRID_L.len()], HYBRID_L[k % HYBRID_L.len()])
    }
}

/// What the model's vocabulary says about each token id.
#[derive(Debug, Clone, Default)]
pub struct Vocab {
    /// The bytes of each token id (`None`: not in the vocabulary, such as a stop token).
    bytes: Vec<Option<Vec<u8>>>,
}

impl Vocab {
    /// The vocabulary of a `tokenizer.json` (byte-level BPE: `model.vocab`, plus `added_tokens`).
    pub fn load(path: &Path) -> Result<Vocab, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("--tokenizer: {e}"))?;
        Vocab::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Vocab, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("--tokenizer: {e}"))?;
        let unmap = byte_level_chars();
        let mut bytes: Vec<Option<Vec<u8>>> = Vec::new();
        let mut put = |id: usize, tok: &str| {
            if bytes.len() <= id {
                bytes.resize(id + 1, None);
            }
            let decoded: Option<Vec<u8>> = tok.chars().map(|c| unmap.get(&c).copied()).collect();
            bytes[id] = Some(decoded.unwrap_or_else(|| tok.as_bytes().to_vec()));
        };
        let vocab = v.pointer("/model/vocab").and_then(|x| x.as_object()).ok_or("--tokenizer: no model.vocab")?;
        for (tok, id) in vocab {
            if let Some(id) = id.as_u64() {
                put(id as usize, tok);
            }
        }
        for t in v.get("added_tokens").and_then(|x| x.as_array()).into_iter().flatten() {
            if let (Some(id), Some(tok)) =
                (t.get("id").and_then(serde_json::Value::as_u64), t.get("content").and_then(serde_json::Value::as_str))
            {
                put(id as usize, tok);
            }
        }
        Ok(Vocab { bytes })
    }

    fn token(&self, id: i64) -> Option<&[u8]> {
        usize::try_from(id).ok().and_then(|i| self.bytes.get(i)).and_then(|b| b.as_deref())
    }

    /// Per token: is it whitespace only (spaces, newlines, tabs; not empty)?
    pub fn whitespace(&self, tokens: &[i64]) -> Vec<bool> {
        tokens
            .iter()
            .map(|&t| self.token(t).is_some_and(|b| !b.is_empty() && b.iter().all(|c| matches!(c, b' ' | b'\n' | b'\t' | b'\r'))))
            .collect()
    }

    /// Per token: does it end inside an HTML table (after a `<table` and
    /// before the end of its `</table>`)?
    pub fn in_table(&self, tokens: &[i64]) -> Vec<bool> {
        let mut text: Vec<u8> = Vec::new();
        let mut ends = Vec::with_capacity(tokens.len());
        for &t in tokens {
            if let Some(b) = self.token(t) {
                text.extend_from_slice(b);
            }
            ends.push(text.len());
        }
        table_flags(&text, &ends)
    }
}

/// Per token of `text` (each ending at its `ends` byte): does it end inside
/// an HTML table (after a `<table` and before the end of its `</table>`)?
pub fn table_flags(text: &[u8], ends: &[usize]) -> Vec<bool> {
    // Events in text order: a table opens at the `<`, closes after the `>`.
    let mut opens = Vec::new();
    let mut closes = Vec::new();
    for i in 0..text.len() {
        if text[i..].starts_with(b"<table") {
            opens.push(i);
        } else if text[i..].starts_with(b"</table>") {
            closes.push(i + b"</table>".len());
        }
    }
    let (mut o, mut c) = (0, 0);
    ends.iter()
        .map(|&end| {
            while o < opens.len() && opens[o] < end {
                o += 1;
            }
            while c < closes.len() && closes[c] < end {
                c += 1;
            }
            o > c
        })
        .collect()
}

/// GPT-2's byte-level alphabet, inverted: the byte each visible character stands for.
fn byte_level_chars() -> HashMap<char, u8> {
    let mut map = HashMap::new();
    let mut extra = 0_u32;
    for b in 0..=255_u8 {
        let visible = matches!(b, 33..=126 | 161..=172 | 174..=255);
        let c = if visible {
            char::from(b)
        } else {
            extra += 1;
            char::from_u32(255 + extra).unwrap_or('?')
        };
        map.insert(c, b);
    }
    map
}

/// The largest value of a statistic and the token index where it was first reached.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Peak {
    pub value: usize,
    pub at: usize,
}

impl Peak {
    fn offer(&mut self, value: usize, at: usize) {
        if value > self.value {
            *self = Peak { value, at };
        }
    }
}

/// What one pass over a reading finds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Scan {
    /// Per rule: the number of tokens after which it fires (`None`: never).
    pub fires: Vec<Option<usize>>,
    /// Per unit-length bucket: the most back-to-back copies of a unit at the
    /// tail (a whitespace-only unit skipped), and the longest periodic stretch.
    pub copies: [Peak; 5],
    pub stretch: [Peak; 5],
    /// Where the tail's periodic stretch starts and its period (the least with
    /// the longest stretch) at the end of the reading.
    pub tail_loop: Option<(usize, usize)>,
}

/// Judges every rule on `tokens`; `ws[i]` says token `i` is whitespace only.
pub fn scan(tokens: &[i64], ws: &[bool]) -> Scan {
    let mut runs = vec![0_usize; MAX_UNIT];
    let mut fires = vec![None; N_RULES];
    let mut copies = [Peak::default(); 5];
    let mut stretch = [Peak::default(); 5];
    let mut trailing_ws = 0_usize;
    for n in 1..tokens.len() {
        let t = tokens[n];
        trailing_ws = if ws.get(n).copied().unwrap_or(false) { trailing_ws + 1 } else { 0 };
        let reach = MAX_UNIT.min(n);
        for (k, run) in runs[..reach].iter_mut().enumerate() {
            let l = k + 1;
            if tokens[n - l] != t {
                *run = 0;
                continue;
            }
            *run += 1;
            let periodic = *run + l;
            let b = bucket(l);
            stretch[b].offer(periodic, n);
            let c = 1 + *run / l;
            let skipped = l <= trailing_ws;
            if !skipped {
                copies[b].offer(c, n);
            }
            let mut fire = |i: usize| {
                if fires[i].is_none() {
                    fires[i] = Some(n + 1);
                }
            };
            if l <= MAX_PERIOD {
                for (i, &span) in GUARD_SPANS.iter().enumerate() {
                    if periodic >= span {
                        fire(i);
                    }
                }
            }
            if !skipped && c >= REPEATS[0] {
                for (ri, &r) in REPEATS.iter().enumerate() {
                    for (mi, &m) in UNITS.iter().enumerate() {
                        if c >= r && l <= m {
                            fire(N_GUARD + ri * UNITS.len() + mi);
                        }
                    }
                }
            }
            if l <= HYBRID_UNIT && c >= HYBRID_R[0] {
                for (ri, &r) in HYBRID_R.iter().enumerate() {
                    for (li, &len) in HYBRID_L.iter().enumerate() {
                        if c >= r && periodic >= len {
                            fire(N_GUARD + N_TAIL + ri * HYBRID_L.len() + li);
                        }
                    }
                }
            }
        }
    }
    let mut tail_loop: Option<(usize, usize)> = None;
    let mut best = 0;
    for (k, &run) in runs.iter().enumerate() {
        if run > 0 && run + k + 1 > best {
            best = run + k + 1;
            tail_loop = Some((tokens.len() - best, k + 1));
        }
    }
    Scan { fires, copies, stretch, tail_loop }
}

/// One reading, judged.
#[derive(Debug, Clone)]
pub struct Reading {
    pub name: String,
    pub tokens: usize,
    pub stopped: bool,
    pub scan: Scan,
    /// Per token: inside an HTML table.
    pub in_table: Vec<bool>,
}

pub fn judge(name: &str, tokens: &[i64], vocab: &Vocab) -> Reading {
    let ws = vocab.whitespace(tokens);
    Reading {
        name: name.to_owned(),
        tokens: tokens.len(),
        stopped: tokens.last().is_some_and(|t| STOP.contains(t)),
        scan: scan(tokens, &ws),
        in_table: vocab.in_table(tokens),
    }
}

/// The value at quantile `q` (nearest rank) of ascending `sorted`.
fn percentile(sorted: &[usize], q: f64) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    let rank = (q * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

fn at_table(r: &Reading, fire: usize) -> bool {
    fire.checked_sub(1).and_then(|i| r.in_table.get(i)).copied().unwrap_or(false)
}

/// The report of `readings` (text) and the long-form rows (one per rule and
/// reading that fires, and per runaway that does not).
pub fn report(readings: &[Reading]) -> (String, String) {
    let healthy: Vec<&Reading> = readings.iter().filter(|r| r.stopped).collect();
    let runaways: Vec<&Reading> = readings.iter().filter(|r| !r.stopped).collect();
    let mut out =
        format!("readings {}: healthy (stopped) {}, runaways (cut) {}\n\n", readings.len(), healthy.len(), runaways.len());

    out.push_str(
        "runaways: loop start (first token from which the tail is periodic to the end), period, tokens in the reading\n",
    );
    out.push_str("  #  reading                                loop_start  period  tokens  in_table_at_start\n");
    let starts: Vec<(usize, usize)> = runaways.iter().map(|r| r.scan.tail_loop.unwrap_or((r.tokens, 0))).collect();
    for (i, (r, (s, p))) in runaways.iter().zip(&starts).enumerate() {
        let tab = r.in_table.get(*s).copied().unwrap_or(false);
        let _ = writeln!(
            out,
            "{:>3}  {:<38} {:>10} {:>7} {:>7}  {}",
            i + 1,
            r.name,
            s,
            p,
            r.tokens,
            if tab { "table" } else { "prose" }
        );
    }

    out.push_str("\nrules: false positives (FP) among the healthy readings, split by whether the rule fires inside a table;\n");
    let _ = writeln!(
        out,
        "runaways of {} a rule cuts (fired); tokens wasted after loop start (fire point minus loop start; negative: the rule cut before the tail's loop began, on\nearlier repetition in the reading), summed and median, a rule that does not fire wasting what the engine's guard did; tokens saved vs guard span=2048, summed",
        runaways.len()
    );
    let _ = writeln!(
        out,
        "{:<34} {:>3} {:>6} {:>6} {:>5} {:>12} {:>12} {:>12}",
        "rule", "FP", "table", "prose", "fired", "wasted_total", "wasted_med", "saved_vs_2048"
    );
    let mut matrix = String::new();
    let mut detail = String::from("rule\treading\tclass\ttokens\tfires_at\tin_table\tloop_start\tperiod\twasted\n");
    let mut fp_lines = String::new();
    for i in 0..N_RULES {
        let name = rule_name(i);
        let fps: Vec<(&Reading, usize)> = healthy.iter().filter_map(|r| r.scan.fires[i].map(|f| (*r, f))).collect();
        let table_fps = fps.iter().filter(|(r, f)| at_table(r, *f)).count();
        let mut wasted = Vec::new();
        let mut saved = 0;
        let mut fired = 0;
        let mut cells = String::new();
        for (r, &(start, period)) in runaways.iter().zip(&starts) {
            let fire = r.scan.fires[i];
            let effective = fire.map_or(r.tokens, |f| f.min(r.tokens));
            wasted.push(effective as isize - start as isize);
            saved += r.tokens - effective;
            fired += usize::from(fire.is_some());
            let _ = write!(cells, " {:>6}", fire.map_or_else(|| "-".to_owned(), |f| (f as isize - start as isize).to_string()));
            let _ = writeln!(
                detail,
                "{name}\t{}\trunaway\t{}\t{}\t{}\t{start}\t{period}\t{}",
                r.name,
                r.tokens,
                fire.map_or_else(|| "-".to_owned(), |f| f.to_string()),
                fire.is_some_and(|f| at_table(r, f)),
                fire.map_or_else(|| "-".to_owned(), |f| (f as isize - start as isize).to_string())
            );
        }
        for (r, f) in &fps {
            let _ = writeln!(detail, "{name}\t{}\thealthy\t{}\t{f}\t{}\t-\t-\t-", r.name, r.tokens, at_table(r, *f));
        }
        wasted.sort_unstable();
        let _ = writeln!(
            out,
            "{:<34} {:>3} {:>6} {:>6} {:>2}/{:<2} {:>12} {:>12} {:>12}",
            name,
            fps.len(),
            table_fps,
            fps.len() - table_fps,
            fired,
            runaways.len(),
            wasted.iter().sum::<isize>(),
            wasted.get(wasted.len() / 2).copied().unwrap_or(0),
            saved
        );
        let _ = writeln!(matrix, "{name:<34}{cells}");
        if !fps.is_empty() {
            let shown: Vec<String> = fps
                .iter()
                .take(6)
                .map(|(r, f)| format!("{}@{}({})", r.name, f, if at_table(r, *f) { "table" } else { "prose" }))
                .collect();
            let _ = writeln!(fp_lines, "{name}: {}{}", shown.join(", "), if fps.len() > 6 { ", ..." } else { "" });
        }
    }

    out.push_str("\ntokens after loop start at which each rule fires, per runaway (column order as above; - never fires)\n");
    let _ = write!(out, "{:<34}", "rule");
    for i in 1..=runaways.len() {
        let _ = write!(out, " {i:>6}");
    }
    out.push('\n');
    out.push_str(&matrix);

    out.push_str("\nfalse positives (reading@tokens at which the rule fires), first six per rule\n");
    out.push_str(&fp_lines);

    out.push_str("\nhealthy readings: safety margin per unit-length bucket, over the readings' own maxima\n");
    for (title, pick) in [
        ("most back-to-back copies of a unit at the tail (whitespace-only units skipped)", 0),
        ("longest periodic stretch, tokens", 1),
    ] {
        let _ = writeln!(out, "{title}\n{:<16} {:>8} {:>8} {:>8}  max at", "unit length", "max", "p99", "p95");
        for (b, label) in BUCKET_LABELS.iter().enumerate() {
            let peaks: Vec<(&Reading, Peak)> =
                healthy.iter().map(|r| (*r, if pick == 0 { r.scan.copies[b] } else { r.scan.stretch[b] })).collect();
            let mut values: Vec<usize> = peaks.iter().map(|(_, p)| p.value).collect();
            values.sort_unstable();
            let top = peaks.iter().max_by_key(|(_, p)| p.value);
            let at = top.map_or_else(String::new, |(r, p)| {
                format!(
                    "{}@{} ({})",
                    r.name,
                    p.at,
                    if r.in_table.get(p.at).copied().unwrap_or(false) { "table" } else { "prose" }
                )
            });
            let _ = writeln!(
                out,
                "{label:<16} {:>8} {:>8} {:>8}  {at}",
                values.last().copied().unwrap_or(0),
                percentile(&values, 0.99),
                percentile(&values, 0.95)
            );
        }
    }
    (out, detail)
}

/// Reads every `*.tokens` file of `dir`, judges them, and reports.
pub fn run(dir: &Path, tokenizer: &Path) -> Result<(String, String), String> {
    let vocab = Vocab::load(tokenizer)?;
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("--run: {e}"))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("tokens"))
        .collect();
    files.sort();
    let mut readings = Vec::with_capacity(files.len());
    for path in files {
        let text = std::fs::read_to_string(&path).map_err(|e| format!("a tokens file: {e}"))?;
        let ids: Vec<i64> = text.split_whitespace().filter_map(|t| t.parse().ok()).collect();
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        readings.push(judge(stem, &ids, &vocab));
    }
    Ok(report(&readings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::periodic::fires_at;

    const NO_WS: bool = false;

    fn distinct(n: i64) -> Vec<i64> {
        (1000..1000 + n).collect()
    }

    fn scan_plain(t: &[i64]) -> Scan {
        scan(t, &vec![NO_WS; t.len()])
    }

    fn rule(name: &str) -> usize {
        (0..N_RULES).find(|&i| rule_name(i) == name).unwrap()
    }

    #[test]
    fn the_guard_rules_agree_with_the_periodic_replay() {
        let mut t = distinct(300);
        for _ in 0..1000 {
            t.extend([1, 2, 3]);
        }
        let s = scan_plain(&t);
        for (i, &span) in GUARD_SPANS.iter().enumerate() {
            assert_eq!(s.fires[i], fires_at(&t, span), "span {span}");
            assert!(s.fires[i].is_some());
        }
        assert_eq!(s.tail_loop, Some((300, 3)));
    }

    #[test]
    fn tail_repeat_fires_when_the_fourth_copy_completes() {
        let mut t = distinct(100);
        for _ in 0..10 {
            t.extend([1, 2, 3]);
        }
        let s = scan_plain(&t);
        // Copies 1..4 of the unit end at index 111; 24 copies never happen.
        assert_eq!(s.fires[rule("tail repeats>=4 max_unit=64")], Some(112));
        assert_eq!(s.fires[rule("tail repeats>=8 max_unit=64")], Some(124));
        assert_eq!(s.fires[rule("tail repeats>=12 max_unit=1024")], None);
        assert_eq!(s.copies[1].value, 10);
    }

    #[test]
    fn tail_repeat_needs_the_unit_to_be_short_enough() {
        let unit = distinct(100);
        let t: Vec<i64> = unit.iter().copied().cycle().take(500).collect();
        let s = scan_plain(&t);
        assert_eq!(s.fires[rule("tail repeats>=4 max_unit=64")], None);
        assert_eq!(s.fires[rule("tail repeats>=4 max_unit=256")], Some(400));
        assert_eq!(s.fires[rule("tail repeats>=4 max_unit=1024")], Some(400));
        assert_eq!(s.copies[3].value, 5);
        assert_eq!(s.tail_loop, Some((0, 100)));
    }

    #[test]
    fn tail_repeat_skips_whitespace_but_the_hybrid_and_guard_do_not() {
        let mut t = distinct(10);
        t.extend([7; 600]);
        let mut ws = vec![false; 10];
        ws.extend([true; 600]);
        let s = scan(&t, &ws);
        for i in N_GUARD..N_GUARD + N_TAIL {
            assert_eq!(s.fires[i], None, "{}", rule_name(i));
        }
        assert_eq!(s.fires[rule("hybrid repeats>=4 len>=128")], Some(10 + 128));
        assert_eq!(s.fires[rule("guard span=512")], Some(10 + 512));
        assert_eq!(s.copies[0].value, 0, "whitespace copies are not counted");
        // The same tokens as text: a single-token loop is caught at four copies.
        let s = scan_plain(&t);
        assert_eq!(s.fires[rule("tail repeats>=4 max_unit=64")], Some(10 + 4));
    }

    #[test]
    fn the_hybrid_needs_both_copies_and_length() {
        let mut t = distinct(50);
        for _ in 0..300 {
            t.extend([1, 2]);
        }
        let s = scan_plain(&t);
        // A 2-token unit: 128 tokens of it end at index 50 + 128 - 1.
        assert_eq!(s.fires[rule("hybrid repeats>=4 len>=128")], Some(50 + 128));
        assert_eq!(s.fires[rule("hybrid repeats>=16 len>=512")], Some(50 + 512));
        // A 100-token unit: four copies is 400 tokens, past a length of 128, so
        // the copies decide.
        let unit = distinct(100);
        let t: Vec<i64> = unit.iter().copied().cycle().take(450).collect();
        let s = scan_plain(&t);
        assert_eq!(s.fires[rule("hybrid repeats>=4 len>=128")], Some(400));
        assert_eq!(s.fires[rule("hybrid repeats>=8 len>=128")], None);
    }

    #[test]
    fn text_without_a_loop_fires_nothing_and_the_peaks_are_by_bucket() {
        let mut t = distinct(300);
        t.extend(distinct(300));
        t.extend([5, 6, 5, 7]);
        let s = scan_plain(&t);
        assert!(s.fires.iter().all(Option::is_none));
        assert_eq!(s.stretch[0].value, 0);
        assert_eq!(s.stretch[4], Peak { value: 600, at: 599 }, "a 300-token unit twice");
        assert_eq!(s.copies[4], Peak { value: 2, at: 599 });
        assert_eq!(s.copies[0].value, 0);
    }

    #[test]
    fn percentiles_are_nearest_rank() {
        let v: Vec<usize> = (1..=100).collect();
        assert_eq!(percentile(&v, 0.99), 99);
        assert_eq!(percentile(&v, 0.95), 95);
        assert_eq!(percentile(&v, 1.0), 100);
        assert_eq!(percentile(&[], 0.5), 0);
    }

    const VOCAB: &str = r#"{"model":{"vocab":{"Ġ":0,"<":1,"table":2,">":3,"Ċ":4,"</":5,"ĠĠ":6,"td":7,"x":8}},
        "added_tokens":[{"id":9,"content":"<|im_end|>"}]}"#;

    #[test]
    fn the_vocabulary_finds_whitespace_and_tables() {
        let v = Vocab::from_json(VOCAB).unwrap();
        let toks = [8, 4, 0, 6, 1, 2, 3, 7, 5, 2, 3, 8, 9];
        assert_eq!(v.whitespace(&toks), [false, true, true, true, false, false, false, false, false, false, false, false, false]);
        // `<table>` opens at token 4, `</table>` ends at token 10.
        assert_eq!(v.in_table(&toks), [false, false, false, false, true, true, true, true, true, true, true, false, false]);
    }

    #[test]
    fn a_report_splits_false_positives_and_names_the_loop() {
        let v = Vocab::from_json(VOCAB).unwrap();
        // Healthy: a table whose rows repeat 5 times (a 3-token row), then a stop token.
        let mut healthy = vec![1, 2, 3];
        for _ in 0..5 {
            healthy.extend([100, 101, 102]);
        }
        healthy.push(STOP[0]);
        // Runaway: prose then a 4-token loop, never stopping.
        let mut runaway = vec![200, 201, 202];
        for _ in 0..40 {
            runaway.extend([300, 301, 302, 303]);
        }
        let readings = [judge("healthy", &healthy, &v), judge("runaway", &runaway, &v)];
        assert!(readings[0].stopped && !readings[1].stopped);
        let (text, rows) = report(&readings);
        assert!(text.contains("healthy (stopped) 1, runaways (cut) 1"), "{text}");
        let line = text.lines().find(|l| l.starts_with("tail repeats>=4 max_unit=64 ")).unwrap();
        assert_eq!(line.split_whitespace().skip(3).take(5).collect::<Vec<_>>(), ["1", "1", "0", "1/1", "16"].map(String::from));
        let row = rows.lines().find(|l| l.starts_with("tail repeats>=4 max_unit=64\trunaway")).unwrap();
        // Loop starts at 3; four copies of 4 tokens end at 3 + 16.
        assert!(row.ends_with("\t19\tfalse\t3\t4\t16"), "{row}");
    }
}
