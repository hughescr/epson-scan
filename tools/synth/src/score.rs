//! Scores a reader's text for a variant against the page's truth.
//!
//! The rules are those of the earlier scorer used on the stress pages:
//! whitespace-normalised text; word errors = Levenshtein on words; bag errors
//! = larger of missing and extra in the word multisets; char errors =
//! Levenshtein on chars; digit strings = maximal digit runs joined by `. , : / -`
//! between digits, compared as multisets (a wrong, missing or extra digit or
//! separator fails the string); star runs = maximal `*` runs as a multiset
//! keyed by length, plus the total star characters.
//!
//! What is new is that the truth is the variant's: lines a stage destroyed
//! (`damaged_lines` in the manifest) are left out, and words a stage added
//! (`inserted_text`, e.g. a stamp) are removed from the reading once each.

use std::collections::HashMap;

pub fn lev<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, x) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(x != y)).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

pub fn norm(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn digit_strings(s: &str) -> Vec<String> {
    let c: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        if c[i].is_ascii_digit() {
            let a = i;
            i += 1;
            while i < c.len() {
                if c[i].is_ascii_digit() {
                    i += 1;
                } else if matches!(c[i], '.' | ',' | ':' | '/' | '-') && i + 1 < c.len() && c[i + 1].is_ascii_digit() {
                    i += 2;
                } else {
                    break;
                }
            }
            out.push(c[a..i].iter().collect());
        } else {
            i += 1;
        }
    }
    out
}

pub fn star_runs(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut n = 0;
    for ch in s.chars().chain(std::iter::once(' ')) {
        if ch == '*' {
            n += 1;
        } else {
            if n > 0 {
                out.push(format!("{n}*"));
            }
            n = 0;
        }
    }
    out
}

/// (in `a` not in `b`, in `b` not in `a`) as multisets.
pub fn msdiff(a: &[String], b: &[String]) -> (Vec<String>, Vec<String>) {
    let mut m: HashMap<&str, i64> = HashMap::new();
    for x in a {
        *m.entry(x).or_default() += 1;
    }
    for x in b {
        *m.entry(x).or_default() -= 1;
    }
    let (mut l, mut r) = (Vec::new(), Vec::new());
    let mut keys: Vec<_> = m.iter().collect();
    keys.sort();
    for (k, v) in keys {
        for _ in 0..v.abs() {
            if *v > 0 {
                l.push((*k).to_string());
            } else {
                r.push((*k).to_string());
            }
        }
    }
    (l, r)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Score {
    pub words: usize,
    pub word_err: usize,
    pub bag_err: usize,
    pub chars: usize,
    pub char_err: usize,
    pub digit_strings: usize,
    pub digit_missing: usize,
    pub digit_extra: usize,
    pub star_runs: usize,
    pub star_missing: usize,
    pub star_extra: usize,
    pub star_char_delta: usize,
}

impl Score {
    pub fn add(&mut self, o: &Score) {
        self.words += o.words;
        self.word_err += o.word_err;
        self.bag_err += o.bag_err;
        self.chars += o.chars;
        self.char_err += o.char_err;
        self.digit_strings += o.digit_strings;
        self.digit_missing += o.digit_missing;
        self.digit_extra += o.digit_extra;
        self.star_runs += o.star_runs;
        self.star_missing += o.star_missing;
        self.star_extra += o.star_extra;
        self.star_char_delta += o.star_char_delta;
    }
}

pub fn score(truth: &str, got: &str) -> Score {
    let (t, g) = (norm(truth), norm(got));
    let tw: Vec<String> = t.split(' ').filter(|s| !s.is_empty()).map(String::from).collect();
    let gw: Vec<String> = g.split(' ').filter(|s| !s.is_empty()).map(String::from).collect();
    let (tc, gc): (Vec<char>, Vec<char>) = (t.chars().collect(), g.chars().collect());
    let (bm, be) = msdiff(&tw, &gw);
    let (td, gd) = (digit_strings(&t), digit_strings(&g));
    let (dm, de) = msdiff(&td, &gd);
    let (ts, gs) = (star_runs(&t), star_runs(&g));
    let (sm, se) = msdiff(&ts, &gs);
    let tstar = t.chars().filter(|c| *c == '*').count();
    let gstar = g.chars().filter(|c| *c == '*').count();
    Score {
        words: tw.len(),
        word_err: lev(&tw, &gw),
        bag_err: bm.len().max(be.len()),
        chars: tc.len(),
        char_err: lev(&tc, &gc),
        digit_strings: td.len(),
        digit_missing: dm.len(),
        digit_extra: de.len(),
        star_runs: ts.len(),
        star_missing: sm.len(),
        star_extra: se.len(),
        star_char_delta: tstar.abs_diff(gstar),
    }
}

/// Truth text of a variant: every truth line except the excluded ones.
pub fn variant_truth(truth: &[String], excluded: &[usize]) -> String {
    truth.iter().enumerate().filter(|(i, _)| !excluded.contains(i)).map(|(_, l)| l.as_str()).collect::<Vec<_>>().join("\n")
}

/// Remove each inserted phrase once from the reading (a stamp's wording is not an OCR error).
pub fn strip_inserted(reading: &str, inserted: &[String]) -> String {
    let mut r = reading.to_string();
    for p in inserted {
        if let Some(i) = r.find(p.as_str()) {
            r.replace_range(i..i + p.len(), " ");
        }
    }
    r
}
