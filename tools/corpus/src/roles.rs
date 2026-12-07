//! Page roles within one document, by rule: `cover`, `first_text`, `signature`, `numbers`, `toc`,
//! `blank`, `other`; and the document-wide statistics the kind rules can test.

use serde::{Deserialize, Serialize};

use crate::features::{NUM_FLOOR, PageFeat, SIG_THRESHOLD};

/// Roles in priority order (the first one a page has is its main role).
pub const ROLES: [&str; 7] = ["cover", "first_text", "signature", "numbers", "toc", "blank", "other"];

fn is_toc(f: &PageFeat) -> bool {
    f.toc_lines >= 5 || (f.contents_heading && f.toc_lines >= 2)
}

fn is_cover(f: &PageFeat) -> bool {
    !f.blank && f.words <= 150 && f.text_cover < 0.2 && (f.title_ratio >= 1.6 || (f.lines <= 15 && f.words <= 60)) && f.words >= 2
}

fn is_body(f: &PageFeat) -> bool {
    !f.blank && f.words >= 60 && f.lines >= 6
}

/// Roles of each page of one document, `feats` in page order. Every page gets at least one role.
pub fn assign(feats: &[PageFeat]) -> Vec<Vec<&'static str>> {
    let mut out: Vec<Vec<&'static str>> = vec![Vec::new(); feats.len()];
    let multi = feats.len() >= 2;
    let mut cover_at = None;
    // Only the document's own first page can be a cover (scan pages may start later in the file).
    if multi
        && let Some(f) = feats.first()
        && f.n == 1
        && is_cover(f)
    {
        out[0].push("cover");
        cover_at = Some(0);
    }
    if let Some(i) = feats.iter().enumerate().position(|(i, f)| Some(i) != cover_at && !is_toc(f) && is_body(f)) {
        out[i].push("first_text");
    }
    for (i, f) in feats.iter().enumerate() {
        if f.sig_score >= SIG_THRESHOLD {
            out[i].push("signature");
        }
        if f.num_score >= NUM_FLOOR || f.table_score >= 0.5 {
            out[i].push("numbers");
        }
        if is_toc(f) {
            out[i].push("toc");
        }
        if f.blank {
            out[i].push("blank");
        }
        if out[i].is_empty() {
            out[i].push("other");
        }
    }
    out
}

/// Whole-document statistics for the kind rules (names as written in the rules file).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DocStats {
    /// Pages in the PDF.
    pub pages: f64,
    /// Scan pages the survey found.
    pub scan_pages: f64,
    /// Pages triage read.
    pub triaged: f64,
    pub words_per_page: f64,
    pub digit_share: f64,
    pub currency_per_page: f64,
    pub percents_per_page: f64,
    pub dates_per_page: f64,
    pub rules_per_page: f64,
    pub table_pages: f64,
    pub sig_pages: f64,
    pub stray_ink: f64,
    pub blank_share: f64,
    pub cover: f64,
    /// 1 for a phone capture.
    pub phone: f64,
    /// Mean share of the page in photo or dense graphic blocks.
    pub graphic_share: f64,
    /// Share of pages graded `handwritten_page`.
    pub hw_share: f64,
    /// Share of pages graded with any handwriting.
    pub hw_any_share: f64,
}

impl DocStats {
    pub fn get(&self, name: &str) -> Option<f64> {
        Some(match name {
            "pages" => self.pages,
            "scan_pages" => self.scan_pages,
            "triaged" => self.triaged,
            "words_per_page" => self.words_per_page,
            "digit_share" => self.digit_share,
            "currency_per_page" => self.currency_per_page,
            "percents_per_page" => self.percents_per_page,
            "dates_per_page" => self.dates_per_page,
            "rules_per_page" => self.rules_per_page,
            "table_pages" => self.table_pages,
            "sig_pages" => self.sig_pages,
            "stray_ink" => self.stray_ink,
            "blank_share" => self.blank_share,
            "cover" => self.cover,
            "phone" => self.phone,
            "graphic_share" => self.graphic_share,
            "hw_share" => self.hw_share,
            "hw_any_share" => self.hw_any_share,
            _ => return None,
        })
    }

    pub const NAMES: [&'static str; 18] = [
        "pages",
        "scan_pages",
        "triaged",
        "words_per_page",
        "digit_share",
        "currency_per_page",
        "percents_per_page",
        "dates_per_page",
        "rules_per_page",
        "table_pages",
        "sig_pages",
        "stray_ink",
        "blank_share",
        "cover",
        "phone",
        "graphic_share",
        "hw_share",
        "hw_any_share",
    ];

    /// Statistics over the non-blank triaged pages.
    pub fn of(feats: &[PageFeat], roles: &[Vec<&'static str>], pages: u32, scan_pages: u32, phone: bool) -> DocStats {
        let live: Vec<&PageFeat> = feats.iter().filter(|f| !f.blank).collect();
        let n = live.len().max(1) as f64;
        let mean = |g: &dyn Fn(&PageFeat) -> f64| live.iter().map(|f| g(f)).sum::<f64>() / n;
        DocStats {
            pages: f64::from(pages),
            scan_pages: f64::from(scan_pages),
            triaged: feats.len() as f64,
            words_per_page: mean(&|f| f64::from(f.words)),
            digit_share: mean(&|f| f.digit_share),
            currency_per_page: mean(&|f| f64::from(f.currency)),
            percents_per_page: mean(&|f| f64::from(f.percents)),
            dates_per_page: mean(&|f| f64::from(f.dates)),
            rules_per_page: mean(&|f| f64::from(f.rules)),
            table_pages: feats.iter().filter(|f| f.table_score >= 0.5).count() as f64,
            sig_pages: roles.iter().filter(|r| r.contains(&"signature")).count() as f64,
            stray_ink: mean(&|f| f.stray_ink),
            blank_share: if feats.is_empty() { 0.0 } else { (feats.len() - live.len()) as f64 / feats.len() as f64 },
            cover: f64::from(u8::from(roles.first().is_some_and(|r| r.contains(&"cover")))),
            phone: f64::from(u8::from(phone)),
            graphic_share: mean(&|f| f.graphic_share),
            hw_share: mean(&|f| f64::from(u8::from(f.hw.grade == crate::handwriting::GRADES[0]))),
            hw_any_share: mean(&|f| f64::from(u8::from(f.hw.grade != crate::handwriting::NONE && !f.hw.grade.is_empty()))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feat(n: u32) -> PageFeat {
        PageFeat { n, ..PageFeat::default() }
    }

    #[test]
    fn cover_body_signature_and_numbers() {
        let cover = PageFeat { words: 12, lines: 4, title_ratio: 3.0, text_cover: 0.05, ..feat(1) };
        let body = PageFeat { words: 400, lines: 40, text_cover: 0.4, ..feat(2) };
        let table = PageFeat { words: 300, lines: 30, num_score: 40.0, table_score: 0.9, ..feat(3) };
        let sig = PageFeat { words: 40, lines: 8, sig_score: 9.0, ..feat(4) };
        let blank = PageFeat { blank: true, ..feat(5) };
        let r = assign(&[cover, body, table, sig, blank]);
        assert_eq!(r[0], vec!["cover"]);
        assert_eq!(r[1], vec!["first_text"]);
        assert_eq!(r[2], vec!["numbers"]);
        assert_eq!(r[3], vec!["signature"]);
        assert_eq!(r[4], vec!["blank"]);
    }

    #[test]
    fn a_one_page_document_has_no_cover() {
        let only = PageFeat { words: 12, lines: 4, title_ratio: 3.0, ..feat(1) };
        assert_eq!(assign(&[only]), vec![vec!["other"]]);
    }
}
