//! Per-page features from a triage record ([`PageScan`]): counts, numbers and tables, title-ness,
//! coverage, blank-ness, signature cues, orientation. Pure functions; nothing here reads a file.

use serde::{Deserialize, Serialize};

use crate::handwriting::{HwScore, ScoreCtx, is_label, score};
use crate::ocr::PageScan;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PageFeat {
    pub n: u32,
    pub words: u32,
    pub lines: u32,
    /// Digits as a share of non-space characters.
    pub digit_share: f64,
    pub currency: u32,
    pub percents: u32,
    pub dates: u32,
    pub numeric_tokens: u32,
    /// Numeric tokens whose right edges line up with at least two others on other lines.
    pub table_cells: u32,
    /// Columns of such tokens.
    pub table_cols: u32,
    /// 0 to 1.
    pub table_score: f64,
    /// Tallest line over the median line height.
    pub title_ratio: f64,
    /// Share of the page inside recognised line boxes.
    pub text_cover: f64,
    pub ink: f64,
    pub blank: bool,
    /// Distinct strong signature phrases (in witness whereof, notary public, ...).
    pub sig_strong: u32,
    /// Distinct weak cues (signature, by:, name:, date:, ...) in the lower 65% of the page.
    pub sig_weak: u32,
    /// Short horizontal rules (signature lines) in the lower 65%.
    pub sig_rules: u32,
    /// Lines of underscores.
    pub underscore_lines: u32,
    /// Horizontal rules anywhere on the page (form fields, table borders, signature lines).
    pub rules: u32,
    /// Share of inked grid cells with no recognised text near them, lower 65% of the page.
    pub stray_ink_lower: f64,
    /// The same over the whole page.
    pub stray_ink: f64,
    pub sig_score: f64,
    /// Numbers score: amounts, percentages, dates and table cells.
    pub num_score: f64,
    /// Median text angle in degrees.
    pub angle: f64,
    /// Share of lines more than 45 degrees off upright.
    pub rotated_share: f64,
    /// Table-of-contents lines (dot leaders ending in a page number).
    pub toc_lines: u32,
    pub contents_heading: bool,
    /// Lines that name a field (end with a colon or hold a run of underscores).
    pub labels: u32,
    /// Share of the page area in photo or dense graphic blocks (0 without handwriting evidence).
    pub graphic_share: f64,
    /// Handwriting scores and grade ([`crate::handwriting`]).
    pub hw: HwScore,
}

/// Strong signature phrases: anywhere on the page.
pub const SIG_STRONG: &[&str] = &[
    "in witness whereof",
    "notary public",
    "my commission expires",
    "subscribed and sworn",
    "sworn to and subscribed",
    "sworn to before me",
    "acknowledged before me",
    "witness my hand",
    "signed, sealed and delivered",
    "signed sealed and delivered",
    "duly authorized officer",
    "has executed this",
    "have executed this",
    "signature page",
    "certificate of acknowledgment",
    "authorized signatory",
];

/// Weak signature cues: counted in the lower 65% of the page.
pub const SIG_WEAK: &[&str] =
    &["signature", "signed", "by:", "name:", "title:", "its:", "witness", "date:", "dated:", "print name", "printed name", "x_"];

/// Signature score at which a page gets the `signature` role.
pub const SIG_THRESHOLD: f64 = 5.0;
/// Numbers score at which a page can get the `numbers` role.
pub const NUM_FLOOR: f64 = 12.0;

const MONTHS: [&str; 12] = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];

fn trim_token(t: &str) -> &str {
    t.trim_matches(|c: char| matches!(c, '(' | ')' | ',' | ';' | ':' | '"' | '\'' | '*' | '[' | ']'))
}

/// `1,234.56`, `$12`, `-45.00`, `(1,200.00)`, `€3,50`.
pub fn is_amount(tok: &str) -> bool {
    let t = trim_token(tok);
    let (cur, rest) = match t.chars().next() {
        Some(c @ ('$' | '€' | '£' | '¥')) => (true, &t[c.len_utf8()..]),
        _ => (false, t),
    };
    let rest = rest.trim_start_matches(['-', '+']);
    let rest = rest.strip_suffix("CR").unwrap_or(rest).trim_end_matches('-');
    if rest.is_empty() || !rest.starts_with(|c: char| c.is_ascii_digit()) {
        return false;
    }
    if !rest.chars().all(|c| c.is_ascii_digit() || c == ',' || c == '.') {
        return false;
    }
    if cur {
        return true;
    }
    // Without a currency sign: a decimal part of exactly two digits.
    let bytes = rest.as_bytes();
    bytes.len() >= 4 && matches!(bytes[bytes.len() - 3], b'.' | b',') && bytes[bytes.len() - 2..].iter().all(u8::is_ascii_digit)
}

pub fn is_percent(tok: &str) -> bool {
    let t = trim_token(tok);
    t.len() >= 2 && t.ends_with('%') && t.chars().any(|c| c.is_ascii_digit())
}

/// `12/31/2019`, `2019-12-31`, `31.12.19`.
pub fn is_numeric_date(tok: &str) -> bool {
    let t = trim_token(tok);
    let parts: Vec<&str> = t.split(['/', '-', '.']).collect();
    if parts.len() != 3 || !parts.iter().all(|p| !p.is_empty() && p.len() <= 4 && p.chars().all(|c| c.is_ascii_digit())) {
        return false;
    }
    let lens: Vec<usize> = parts.iter().map(|p| p.len()).collect();
    matches!(lens.as_slice(), [1 | 2, 1 | 2, 2 | 4] | [4, 1 | 2, 1 | 2])
}

/// A token made mostly of digits and number punctuation.
pub fn is_numeric(tok: &str) -> bool {
    let t = trim_token(tok);
    let digits = t.chars().filter(char::is_ascii_digit).count();
    let numberish =
        t.chars().filter(|c| c.is_ascii_digit() || matches!(c, '.' | ',' | '$' | '%' | '-' | '/' | '€' | '£')).count();
    digits > 0 && numberish * 10 >= t.chars().count() * 8
}

/// Lower-case text with single spaces, for phrase matching.
pub fn normalise(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut space = true;
    for c in text.chars().flat_map(char::to_lowercase) {
        if c.is_whitespace() {
            if !space {
                out.push(' ');
                space = true;
            }
        } else {
            out.push(c);
            space = false;
        }
    }
    out.trim_end().to_string()
}

/// Whether `phrase` occurs in `hay` (both normalised) at word boundaries.
pub fn has_phrase(hay: &str, phrase: &str) -> bool {
    if phrase.is_empty() {
        return false;
    }
    let edge_ok = |c: Option<char>| c.is_none_or(|c| !c.is_alphanumeric());
    let first_alnum = phrase.chars().next().is_some_and(char::is_alphanumeric);
    let last_alnum = phrase.chars().last().is_some_and(char::is_alphanumeric);
    let mut from = 0;
    while let Some(i) = hay[from..].find(phrase) {
        let s = from + i;
        let e = s + phrase.len();
        let before = hay[..s].chars().next_back();
        let after = hay[e..].chars().next();
        if (!first_alnum || edge_ok(before)) && (!last_alnum || edge_ok(after)) {
            return true;
        }
        from = s + hay[s..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Features of one page.
pub fn page(p: &PageScan) -> PageFeat {
    let (pw, ph) = (f64::from(p.w.max(1)), f64::from(p.h.max(1)));
    let mut f = PageFeat {
        n: p.n,
        lines: p.lines.len() as u32,
        ink: f64::from(p.ink),
        rules: p.rules.len() as u32,
        ..PageFeat::default()
    };

    let mut chars = 0usize;
    let mut digits = 0usize;
    // (right edge, line index) of numeric tokens.
    let mut numeric: Vec<(f64, usize)> = Vec::new();
    let mut heights = Vec::new();
    let mut area = 0.0;
    let mut angles = Vec::new();
    for (li, l) in p.lines.iter().enumerate() {
        let lower = normalise(&l.t);
        let toks: Vec<&str> = l.t.split_whitespace().collect();
        f.words += toks.len() as u32;
        for (i, (tok, bx)) in l.words().enumerate() {
            chars += tok.chars().count();
            digits += tok.chars().filter(char::is_ascii_digit).count();
            if is_amount(tok) {
                f.currency += 1;
            }
            if is_percent(tok) {
                f.percents += 1;
            }
            if is_numeric_date(tok) {
                f.dates += 1;
            } else if let Some(next) = toks.get(i + 1) {
                let low = tok.to_ascii_lowercase();
                if MONTHS
                    .iter()
                    .any(|m| low.starts_with(m) && low.len() <= 10 && low.chars().all(|c| c.is_ascii_alphabetic() || c == '.'))
                    && trim_token(next).chars().next().is_some_and(|c| c.is_ascii_digit())
                    && trim_token(next).len() <= 4
                {
                    f.dates += 1;
                }
            }
            if is_numeric(tok) {
                f.numeric_tokens += 1;
                if let Some(b) = bx {
                    numeric.push((f64::from(b[0] + b[2]), li));
                }
            }
        }
        if l.t.chars().any(char::is_alphabetic) {
            heights.push(f64::from(l.text_height()));
        }
        area += f64::from(l.b[2]) * f64::from(l.b[3]);
        angles.push(f64::from(l.a));
        if l.t.contains("___") {
            f.underscore_lines += 1;
        }
        if is_label(&l.t) {
            f.labels += 1;
        }
        let dots = l.t.contains("....") || l.t.contains("…") || l.t.contains(". . . .");
        if dots && toks.last().is_some_and(|t| t.chars().all(|c| c.is_ascii_digit() || c.is_ascii_alphabetic()) && t.len() <= 4) {
            f.toc_lines += 1;
        }
        if lower == "contents" || lower == "table of contents" || lower.starts_with("table of contents") || lower == "index" {
            f.contents_heading = true;
        }
    }
    f.digit_share = if chars > 0 { digits as f64 / chars as f64 } else { 0.0 };
    f.text_cover = (area / (pw * ph)).min(1.0);
    let med_h = median(&mut heights.clone());
    let max_h = heights.iter().copied().fold(0.0, f64::max);
    f.title_ratio = if med_h > 0.0 && heights.len() >= 2 { max_h / med_h } else { 1.0 };
    f.angle = median(&mut angles.clone());
    f.rotated_share =
        if angles.is_empty() { 0.0 } else { angles.iter().filter(|a| a.abs() > 45.0).count() as f64 / angles.len() as f64 };

    // Tables: right edges of numeric tokens that line up on three or more lines.
    numeric.sort_by(|a, b| a.0.total_cmp(&b.0));
    let tol = pw * 0.012;
    let mut i = 0;
    while i < numeric.len() {
        let mut j = i + 1;
        while j < numeric.len() && numeric[j].0 - numeric[j - 1].0 <= tol {
            j += 1;
        }
        let mut lines: Vec<usize> = numeric[i..j].iter().map(|t| t.1).collect();
        lines.sort_unstable();
        lines.dedup();
        if lines.len() >= 3 {
            f.table_cols += 1;
            f.table_cells += lines.len() as u32;
        }
        i = j;
    }
    f.table_score = (f64::from(f.table_cells) / 24.0).min(1.0) * if f.table_cols >= 2 { 1.0 } else { 0.5 };
    f.num_score = f64::from(f.currency) + f64::from(f.percents) + 0.5 * f64::from(f.dates) + 0.5 * f64::from(f.table_cells);

    f.blank = f.words <= 2 && f.ink < 0.004;

    // Signature cues.
    let lower_from = ph * 0.35;
    let all_text = normalise(&p.text());
    let lower_text: String = normalise(
        &p.lines.iter().filter(|l| f64::from(l.centre_y()) >= lower_from).map(|l| l.t.as_str()).collect::<Vec<_>>().join("\n"),
    );
    f.sig_strong = SIG_STRONG.iter().filter(|s| has_phrase(&all_text, s)).count() as u32;
    f.sig_weak = SIG_WEAK.iter().filter(|s| has_phrase(&lower_text, s)).count() as u32;
    f.sig_rules = p
        .rules
        .iter()
        .filter(|r| {
            f64::from(r[0]) >= lower_from && {
                let len = f64::from(r[2].saturating_sub(r[1]));
                len >= pw * 0.12 && len <= pw * 0.65
            }
        })
        .count() as u32;
    let (stray, stray_lower) = stray_ink(p);
    f.stray_ink = stray;
    f.stray_ink_lower = stray_lower;
    let ink_term = if stray_lower >= 0.02 {
        2.0
    } else if stray_lower >= 0.006 {
        1.0
    } else {
        0.0
    };
    f.sig_score = 3.0 * f64::from(f.sig_strong.min(2))
        + f64::from(f.sig_weak.min(4))
        + f64::from(f.sig_rules.min(3))
        + f64::from(f.underscore_lines.min(3))
        + ink_term;
    // Rules and stray ink alone (a ruled form, a photo) are not a signature page.
    if f.sig_strong == 0 && f.sig_weak == 0 {
        f.sig_score = f.sig_score.min(SIG_THRESHOLD - 1.0);
    }

    f.graphic_share = p.hw.as_ref().map_or(0.0, |e| f64::from(e.graphic_share));
    let ctx = ScoreCtx {
        w: p.w,
        h: p.h,
        rules: f.rules,
        labels: f.labels,
        sig_cue: f.sig_strong > 0 || f.sig_weak > 0 || f.sig_rules > 0,
    };
    f.hw = score(p.hw.as_ref(), &ctx);
    f
}

/// Share of inked grid cells (whole page, lower 65%) with no recognised line or rule near them:
/// handwriting, signatures, stamps, pictures.
fn stray_ink(p: &PageScan) -> (f64, f64) {
    let g = &p.grid;
    let (cols, rows, cell) = (g.cols as usize, g.rows as usize, f64::from(g.cell.max(1)));
    let vals = g.values();
    if cols == 0 || rows == 0 || vals.len() != cols * rows {
        return (0.0, 0.0);
    }
    let mut covered = vec![false; cols * rows];
    let mut cover = |x0: f64, y0: f64, x1: f64, y1: f64| {
        let c0 = (x0 / cell).floor().max(0.0) as usize;
        let r0 = (y0 / cell).floor().max(0.0) as usize;
        let c1 = ((x1 / cell).ceil() as usize).min(cols);
        let r1 = ((y1 / cell).ceil() as usize).min(rows);
        for r in r0..r1 {
            for c in c0..c1 {
                covered[r * cols + c] = true;
            }
        }
    };
    for l in &p.lines {
        let [x, y, w, h] = l.b.map(f64::from);
        let pad = h.min(w) * 0.4;
        cover(x - pad, y - pad, x + w + pad, y + h + pad);
    }
    for r in &p.rules {
        let y = f64::from(r[0]);
        cover(f64::from(r[1]), y - 6.0, f64::from(r[2]), y + 6.0);
    }
    let (mc, mr) = (cols * 4 / 100 + 1, rows * 4 / 100 + 1);
    let lower_row = (rows as f64 * 0.35) as usize;
    let (mut stray, mut stray_lo, mut cells, mut cells_lo) = (0u32, 0u32, 0u32, 0u32);
    for r in mr..rows.saturating_sub(mr) {
        for c in mc..cols.saturating_sub(mc) {
            let i = r * cols + c;
            cells += 1;
            if r >= lower_row {
                cells_lo += 1;
            }
            // About 2% of the cell dark, and no recognised text near it.
            if vals[i] >= 5 && !covered[i] {
                stray += 1;
                if r >= lower_row {
                    stray_lo += 1;
                }
            }
        }
    }
    let share = |a: u32, b: u32| if b > 0 { f64::from(a) / f64::from(b) } else { 0.0 };
    (share(stray, cells), share(stray_lo, cells_lo))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ocr::OcrLine;

    fn line(t: &str, x: f32, y: f32, h: f32) -> OcrLine {
        let mut w = Vec::new();
        let mut cx = x;
        for tok in t.split_whitespace() {
            let tw = tok.len() as f32 * h * 0.5;
            w.push([cx, y, tw, h]);
            cx += tw + h * 0.4;
        }
        OcrLine { t: t.into(), b: [x, y, cx - x, h], a: 0.0, w }
    }

    #[test]
    fn number_tokens() {
        assert!(is_amount("$1,234.56"));
        assert!(is_amount("(1,200.00)"));
        assert!(is_amount("45.00"));
        assert!(!is_amount("2019"));
        assert!(!is_amount("1.5"));
        assert!(is_percent("4.5%"));
        assert!(is_numeric_date("12/31/2019"));
        assert!(is_numeric_date("2019-12-31"));
        assert!(!is_numeric_date("1/2"));
        assert!(is_numeric("1,000"));
        assert!(!is_numeric("A1B"));
    }

    #[test]
    fn phrases_match_whole_words() {
        let h = normalise("The  TRUSTEE shall\nact. By: ____");
        assert!(has_phrase(&h, "trustee"));
        assert!(!has_phrase(&h, "trust"));
        assert!(has_phrase(&h, "by:"));
        assert!(has_phrase(&h, "shall act"));
    }

    #[test]
    fn aligned_numbers_make_a_table() {
        let mut lines = Vec::new();
        for i in 0..6 {
            let y = 200.0 + i as f32 * 30.0;
            lines.push(OcrLine {
                t: format!("Holder{i} 1,000 25.0% $5,000.00"),
                b: [100.0, y, 900.0, 20.0],
                a: 0.0,
                w: vec![[100.0, y, 100.0, 20.0], [400.0, y, 80.0, 20.0], [600.0, y, 60.0, 20.0], [800.0, y, 120.0, 20.0]],
            });
        }
        let p = PageScan { n: 3, w: 1275, h: 1650, lines, ..PageScan::default() };
        let f = page(&p);
        assert_eq!(f.table_cols, 3);
        assert_eq!(f.table_cells, 18);
        assert!(f.table_score > 0.7);
        assert_eq!(f.currency, 6);
        assert_eq!(f.percents, 6);
        assert!(f.num_score >= NUM_FLOOR);
    }

    #[test]
    fn signature_block_scores_above_threshold() {
        let lines = vec![
            line("IN WITNESS WHEREOF, the parties have executed this Agreement.", 100.0, 300.0, 20.0),
            line("By:", 100.0, 1000.0, 20.0),
            line("Name: Jane Roe", 100.0, 1060.0, 20.0),
            line("Title: President", 100.0, 1100.0, 20.0),
        ];
        let p = PageScan { n: 9, w: 1275, h: 1650, lines, rules: vec![[1010, 160, 520]], ..PageScan::default() };
        let f = page(&p);
        assert!(f.sig_strong >= 1);
        assert!(f.sig_weak >= 3);
        assert_eq!(f.sig_rules, 1);
        assert!(f.sig_score >= SIG_THRESHOLD, "{}", f.sig_score);
    }

    #[test]
    fn a_ruled_form_without_words_is_not_a_signature_page() {
        let rules: Vec<[u16; 3]> = (0..10).map(|i| [900 + i * 40, 100, 500]).collect();
        let p = PageScan {
            n: 1,
            w: 1275,
            h: 1650,
            lines: vec![line("Quantity 3", 100.0, 100.0, 20.0)],
            rules,
            ..PageScan::default()
        };
        assert!(page(&p).sig_score < SIG_THRESHOLD);
    }

    #[test]
    fn title_ratio_sees_large_type() {
        let lines =
            vec![line("REVOCABLE TRUST", 300.0, 400.0, 60.0), line("dated", 500.0, 500.0, 20.0), line("of", 500.0, 540.0, 20.0)];
        let p = PageScan { n: 1, w: 1275, h: 1650, lines, ..PageScan::default() };
        assert!(page(&p).title_ratio >= 2.5);
    }
}
