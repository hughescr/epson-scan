//! Handwriting as the panel sees it: the hosted readers were asked to put
//! `<hw>` … `</hw>` around handwriting.
//!
//! A reference token is *handwritten* when at least [`HW_MIN_MARKS`] hosted
//! readers voting on it marked it and they are at least half of the hosted
//! readers voting there. A page's label is `none` (no handwritten token),
//! `mostly` (at least half its reference tokens handwritten) or `some`.
//!
//! The labels are compared with the user's manual rulings (`hw_review` in
//! `selection.json`; only its `id`, `page`, `proposed` and `corrected` fields
//! are read, and a ruling is matched to a selected page by document id and
//! page number) and with the manifest's detector grade (`handwriting`).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::Path;

use serde_json::Value;

use crate::consensus::{Class, N, PageConsensus, is_hosted};
use crate::manifest::Page;
use crate::reading::Reading;

/// The fewest hosted marks that make a token handwritten.
pub const HW_MIN_MARKS: usize = 2;

/// One page's handwriting by the panel.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PageHw {
    pub label: &'static str,
    /// Handwritten reference tokens, and reference tokens in all.
    pub hw_tokens: usize,
    pub text_tokens: usize,
    /// Hosted readers that marked anything on the page, and hosted readers
    /// with a usable reading.
    pub readers_marking: usize,
    pub hosted: usize,
    /// Tokens each reader marked in its own reading.
    pub marked: [usize; N],
    /// Class counts of the handwritten tokens ([`Class::ALL`] order).
    pub classes: [usize; Class::ALL.len()],
}

pub fn page(pc: &PageConsensus, readings: &[Option<&Reading>; N]) -> PageHw {
    let mut h = PageHw::default();
    for (r, rd) in readings.iter().enumerate() {
        let Some(rd) = rd else { continue };
        h.marked[r] = rd.toks.iter().filter(|t| t.hw).count();
        if is_hosted(r) {
            h.hosted += 1;
            h.readers_marking += usize::from(h.marked[r] > 0);
        }
    }
    for t in pc.tokens.iter().filter(|t| t.in_text()) {
        h.text_tokens += 1;
        let (marked, hosted) = t.hw_votes();
        if marked >= HW_MIN_MARKS && marked * 2 >= hosted {
            h.hw_tokens += 1;
            h.classes[Class::ALL.iter().position(|c| *c == t.class).unwrap_or(0)] += 1;
        }
    }
    h.label = if h.hw_tokens == 0 {
        "none"
    } else if h.hw_tokens * 2 >= h.text_tokens {
        "mostly"
    } else {
        "some"
    };
    h
}

/// Selected page id to the ruling's `(proposed, corrected)` grades.
pub type Rulings = HashMap<String, (String, String)>;

/// The rulings on selected pages, and how many rulings there are in all.
pub fn rulings(selection: &Path, pages: &[Page]) -> Result<(Rulings, usize), String> {
    let text = std::fs::read_to_string(selection).map_err(|e| format!("cannot read {}: {e}", selection.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", selection.display()))?;
    let list = v.get("hw_review").and_then(Value::as_array).ok_or("selection.json has no hw_review array")?;
    let by_doc: HashMap<(&str, u32), &str> =
        pages.iter().filter(|p| !p.doc_id.is_empty()).map(|p| ((p.doc_id.as_str(), p.page_no), p.id.as_str())).collect();
    let mut out = HashMap::new();
    for r in list {
        let (Some(id), Some(page)) = (r.get("id").and_then(Value::as_str), r.get("page").and_then(Value::as_u64)) else {
            continue;
        };
        let field = |k: &str| r.get(k).and_then(Value::as_str).unwrap_or("-").to_owned();
        if let Some(pid) = by_doc.get(&(id, page as u32)) {
            out.insert((*pid).to_owned(), (field("proposed"), field("corrected")));
        }
    }
    Ok((out, list.len()))
}

/// A confusion table of `pairs` (row value, column value), as text.
pub fn confusion(title: &str, rows: &[&str], cols: &[&str], pairs: &[(String, String)]) -> String {
    let mut counts: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for (a, b) in pairs {
        let (Some(ra), Some(cb)) = (rows.iter().find(|r| **r == a), cols.iter().find(|c| **c == b)) else { continue };
        *counts.entry((ra, cb)).or_default() += 1;
    }
    let mut s = format!("{title}\n{:<18}", "");
    for c in cols {
        let _ = write!(s, " {c:>16}");
    }
    s.push('\n');
    for r in rows {
        let _ = write!(s, "{r:<18}");
        for c in cols {
            let _ = write!(s, " {:>16}", counts.get(&(*r, *c)).copied().unwrap_or(0));
        }
        s.push('\n');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consensus::{Options, page as consensus_page};
    use scand::correct::Aligner;

    #[test]
    fn labels_from_hosted_marks() {
        let marked = "Name: <hw>Ann Lee</hw>\nDate printed here today";
        let plain = "Name: Ann Lee\nDate printed here today";
        let mut x: [Option<Reading>; N] =
            std::array::from_fn(|r| Some(Reading::parse(if r >= 3 { marked } else { plain }).unwrap()));
        x[8] = Some(Reading::parse(plain).unwrap());
        let refs: [Option<&Reading>; N] = std::array::from_fn(|r| x[r].as_ref());
        let pc = consensus_page(&refs, &Options::default(), &mut Aligner::new());
        let h = page(&pc, &refs);
        assert_eq!((h.label, h.hw_tokens, h.text_tokens, h.readers_marking, h.hosted), ("some", 2, 7, 5, 6));
        assert_eq!(h.marked[3], 2);
        assert_eq!(h.classes[0], 2);
    }

    #[test]
    fn rulings_match_by_document_and_page_and_confusion_counts() {
        let dir = crate::testutil::temp_root("hand");
        std::fs::create_dir_all(&dir).unwrap();
        let sel = dir.join("selection.json");
        std::fs::write(
            &sel,
            r#"{"hw_review":[{"id":"d1","page":2,"proposed":"annotated","corrected":"none","note":"x"},{"id":"d9","page":1,"proposed":"none","corrected":"none"}]}"#,
        )
        .unwrap();
        let p = Page { id: "d1-p2".into(), doc_id: "d1".into(), page_no: 2, ..Page::default() };
        let (map, total) = rulings(&sel, &[p]).unwrap();
        assert_eq!(total, 2);
        assert_eq!(map["d1-p2"], ("annotated".to_owned(), "none".to_owned()));
        let t = confusion(
            "t",
            &["none", "some"],
            &["none", "annotated"],
            &[("none".into(), "none".into()), ("some".into(), "none".into())],
        );
        assert!(t.lines().nth(2).unwrap().ends_with("1                0"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
