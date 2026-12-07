//! Word errors of an OCR output against known ground truth, for the
//! synthetic pages in `ref/fixtures` (`<page>.txt` next to `<page>.jpg`).
//!
//! Both texts are reduced to whitespace-separated words after removing
//! layout markup the model adds: HTML tags (tables come out as HTML),
//! common entities, Markdown heading/quote/list markers at line start,
//! `**`/`__` emphasis around a word, table pipes and separator rows, and
//! LaTeX-escaped `\$`. Case and punctuation are kept, so `$1,284.60` vs
//! `$1284.60` or `***-***-5336` vs `***-**-5336` count as errors. Masks
//! made only of `*` are content, not emphasis.

/// Edit counts between reference and hypothesis word sequences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WordErrors {
    pub ref_words: usize,
    pub hyp_words: usize,
    pub substitutions: usize,
    pub deletions: usize,
    pub insertions: usize,
}

impl WordErrors {
    pub fn errors(&self) -> usize {
        self.substitutions + self.deletions + self.insertions
    }
    pub fn rate(&self) -> f64 {
        self.errors() as f64 / self.ref_words.max(1) as f64
    }
}

fn strip_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '<' && chars.peek().is_some_and(|n| n.is_ascii_alphabetic() || *n == '/') {
            for d in chars.by_ref() {
                if d == '>' {
                    break;
                }
            }
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&nbsp;", " ").replace("\\$", "$")
}

fn strip_emphasis(w: &str) -> &str {
    let mut w = w;
    for m in ["**", "__"] {
        let mc = m.as_bytes()[0] as char;
        if let Some(rest) = w.strip_prefix(m)
            && rest.chars().next().is_some_and(|c| c != mc)
        {
            w = rest;
        }
        if let Some(rest) = w.strip_suffix(m)
            && rest.chars().last().is_some_and(|c| c != mc)
        {
            w = rest;
        }
    }
    w
}

/// Words of `text` after markup removal (see the module comment).
pub fn words(text: &str) -> Vec<String> {
    let clean = strip_tags(text);
    let mut out = Vec::new();
    for line in clean.lines() {
        let mut l = line.trim_start();
        // Line-start markers: headings, quotes, list bullets.
        let hashes = l.chars().take_while(|&c| c == '#').count();
        if hashes > 0 && l[hashes..].starts_with(' ') {
            l = &l[hashes..];
        }
        for m in ["> ", "- ", "* ", "+ "] {
            if let Some(r) = l.strip_prefix(m) {
                l = r;
            }
        }
        for tok in l.split_whitespace() {
            let t = tok.trim_matches('|');
            if t.is_empty() || (t.len() >= 3 && t.chars().all(|c| matches!(c, '-' | ':' | '|'))) {
                continue;
            }
            let t = strip_emphasis(t);
            if !t.is_empty() {
                out.push(t.to_string());
            }
        }
    }
    out
}

/// Minimum edit (substitution, deletion, insertion) alignment of `hyp` to `reference`.
pub fn word_errors(reference: &str, hyp: &str) -> WordErrors {
    let r = words(reference);
    let h = words(hyp);
    // dp[j] = (cost, subs, dels, ins) for r[..i] vs h[..j].
    let mut prev: Vec<(usize, usize, usize, usize)> = (0..=h.len()).map(|j| (j, 0, 0, j)).collect();
    for i in 1..=r.len() {
        let mut cur = vec![(i, 0, i, 0); h.len() + 1];
        for j in 1..=h.len() {
            let same = r[i - 1] == h[j - 1];
            let d = prev[j - 1];
            let diag = (d.0 + usize::from(!same), d.1 + usize::from(!same), d.2, d.3);
            let u = prev[j];
            let del = (u.0 + 1, u.1, u.2 + 1, u.3);
            let l = cur[j - 1];
            let ins = (l.0 + 1, l.1, l.2, l.3 + 1);
            cur[j] = [diag, del, ins].into_iter().min_by_key(|x| x.0).expect("three candidates");
        }
        prev = cur;
    }
    let (_, s, d, ins) = prev[h.len()];
    WordErrors { ref_words: r.len(), hyp_words: h.len(), substitutions: s, deletions: d, insertions: ins }
}

/// The edits of a minimum alignment, in text order: `(reference word, hypothesis word)`;
/// `None` on one side is a deletion or insertion.
pub fn word_diff(reference: &str, hyp: &str) -> Vec<(Option<String>, Option<String>)> {
    let r = words(reference);
    let h = words(hyp);
    let w = h.len() + 1;
    let mut d = vec![0usize; (r.len() + 1) * w];
    for (j, x) in d.iter_mut().take(w).enumerate() {
        *x = j;
    }
    for i in 1..=r.len() {
        d[i * w] = i;
        for j in 1..=h.len() {
            let sub = d[(i - 1) * w + j - 1] + usize::from(r[i - 1] != h[j - 1]);
            d[i * w + j] = sub.min(d[(i - 1) * w + j] + 1).min(d[i * w + j - 1] + 1);
        }
    }
    let (mut i, mut j) = (r.len(), h.len());
    let mut out = Vec::new();
    while i > 0 || j > 0 {
        if i > 0 && j > 0 && d[i * w + j] == d[(i - 1) * w + j - 1] + usize::from(r[i - 1] != h[j - 1]) {
            if r[i - 1] != h[j - 1] {
                out.push((Some(r[i - 1].clone()), Some(h[j - 1].clone())));
            }
            i -= 1;
            j -= 1;
        } else if i > 0 && d[i * w + j] == d[(i - 1) * w + j] + 1 {
            out.push((Some(r[i - 1].clone()), None));
            i -= 1;
        } else {
            out.push((None, Some(h[j - 1].clone())));
            j -= 1;
        }
    }
    out.reverse();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markup_is_removed_but_masks_are_kept() {
        let hyp = "# **Account** Summary\n\n<table><tr><td>Taxpayer SSN:</td><td>***-**-5336</td></tr></table>\n| a | b |\n|---|---|\n- **** **** **** 2290\nFenwick &amp; Lowe \\$12.00";
        assert_eq!(
            words(hyp),
            ["Account", "Summary", "Taxpayer", "SSN:", "***-**-5336", "a", "b", "****", "****", "****", "2290", "Fenwick", "&", "Lowe", "$12.00"]
        );
    }

    #[test]
    fn edit_counts() {
        let e = word_errors("a b c d", "a x c d e");
        assert_eq!((e.substitutions, e.deletions, e.insertions, e.ref_words), (1, 0, 1, 4));
        let e = word_errors("SSN: ***-**-5336", "SSN: ***-***-5336");
        assert_eq!(e.errors(), 1);
        assert_eq!(word_errors("same words", "same\nwords").errors(), 0);
        let e = word_errors("one two three", "one three");
        assert_eq!((e.deletions, e.errors()), (1, 1));
        let d = word_diff("a b c d", "a x c d e");
        assert_eq!(d, [(Some("b".to_string()), Some("x".to_string())), (None, Some("e".to_string()))]);
    }
}
