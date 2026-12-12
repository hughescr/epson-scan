//! Hints from file and folder names. Only booleans are stored: which hint
//! groups the name (or a parent folder name) triggers. Names never change a
//! structural class; they are a sorting aid next to it.
//!
//! Matching is on whole words. A name is split into words at anything that is
//! not a letter or digit, at a lower-case to upper-case step (`ScanSnap` is
//! `scan snap`), inside a run of capitals before a capitalised word
//! (`PDFScan` is `pdf scan`) and between letters and digits (`W2_2019` is
//! `w 2 2019`, `scan0003` is `scan 0003`). A hint group fires when one of its
//! words is a whole word, so `scan` does not match `Scandinavia` or `rescan`,
//! and `signed` does not match `designed`. Digit
//! form codes match as word sequences, so `w2` and `w-2` are the same word
//! pair `w 2`, and `k-1` and `k1` likewise.

use std::path::Path;

/// Column names, in the order of [`NameHints::cells`].
pub const COLUMNS: [&str; 10] = [
    "name_scan",
    "name_signed",
    "name_receipt",
    "name_fax",
    "name_invoice",
    "name_statement",
    "name_tax",
    "name_bill",
    "name_letter",
    "name_contract",
];

/// Ten independent yes/no hints; a state machine would not fit them.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NameHints {
    pub scan: bool,
    pub signed: bool,
    pub receipt: bool,
    pub fax: bool,
    pub invoice: bool,
    pub statement: bool,
    pub tax: bool,
    pub bill: bool,
    pub letter: bool,
    pub contract: bool,
}

const SCAN: &[&str] = &["scan", "scans", "scanned", "scanner", "scanners"];
const SIGNED: &[&str] = &["signed", "executed", "countersigned", "notarized", "notarised"];
const RECEIPT: &[&str] = &["receipt", "receipts", "rcpt", "rcpts"];
const FAX: &[&str] = &["fax", "faxes", "faxed"];
const INVOICE: &[&str] = &["invoice", "invoices", "inv"];
const STATEMENT: &[&str] = &["statement", "statements", "stmt", "stmts"];
const TAX_WORDS: &[&str] = &["tax", "taxes", "noa"];
/// Digit-only form numbers. Not counted right after a camera or scanner file prefix (`IMG_1040`).
const TAX_NUMBERS: &[&str] = &["1099", "1040", "1098"];
/// Letter and digit form codes as word pairs: `w2`, `k1`, `t4`, `t5`.
const TAX_PAIRS: &[[&str; 2]] = &[["w", "2"], ["k", "1"], ["t", "4"], ["t", "5"]];
const NUMBER_PREFIXES: &[&str] = &["img", "dsc", "dscn", "image", "pic", "photo", "page", "no"];
const BILL: &[&str] = &["bill", "bills"];
const LETTER: &[&str] = &["letter", "letters", "notice", "notices"];
const CONTRACT: &[&str] = &["contract", "contracts", "agreement", "agreements", "lease", "leases"];

/// Lower-case words of `s`, split as described in the module documentation.
pub fn words(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut prev: Option<char> = None;
    let mut flush = |cur: &mut String| {
        if !cur.is_empty() {
            out.push(cur.to_lowercase());
            cur.clear();
        }
    };
    for (i, &c) in chars.iter().enumerate() {
        if !c.is_alphanumeric() {
            flush(&mut cur);
            prev = None;
            continue;
        }
        if let Some(p) = prev {
            let step_up = p.is_lowercase() && c.is_uppercase();
            let kind_change = p.is_alphabetic() != c.is_alphabetic();
            let capitals_then_word = p.is_uppercase() && c.is_uppercase() && chars.get(i + 1).is_some_and(|n| n.is_lowercase());
            if step_up || kind_change || capitals_then_word {
                flush(&mut cur);
            }
        }
        cur.push(c);
        prev = Some(c);
    }
    flush(&mut cur);
    out
}

fn any_word(w: &[String], forms: &[&str]) -> bool {
    w.iter().any(|t| forms.contains(&t.as_str()))
}

fn any_pair(w: &[String], pairs: &[[&str; 2]]) -> bool {
    w.windows(2).any(|p| pairs.iter().any(|q| p[0] == q[0] && p[1] == q[1]))
}

fn any_form_number(w: &[String]) -> bool {
    w.iter()
        .enumerate()
        .any(|(i, t)| TAX_NUMBERS.contains(&t.as_str()) && !(i > 0 && NUMBER_PREFIXES.contains(&w[i - 1].as_str())))
}

impl NameHints {
    /// Hints from one piece of text (a file name or one folder name).
    pub fn of_text(s: &str) -> NameHints {
        let w = words(s);
        NameHints {
            scan: any_word(&w, SCAN),
            signed: any_word(&w, SIGNED),
            receipt: any_word(&w, RECEIPT),
            fax: any_word(&w, FAX),
            invoice: any_word(&w, INVOICE),
            statement: any_word(&w, STATEMENT),
            tax: any_word(&w, TAX_WORDS) || any_pair(&w, TAX_PAIRS) || any_form_number(&w),
            bill: any_word(&w, BILL),
            letter: any_word(&w, LETTER),
            contract: any_word(&w, CONTRACT),
        }
    }

    fn or(self, o: NameHints) -> NameHints {
        NameHints {
            scan: self.scan || o.scan,
            signed: self.signed || o.signed,
            receipt: self.receipt || o.receipt,
            fax: self.fax || o.fax,
            invoice: self.invoice || o.invoice,
            statement: self.statement || o.statement,
            tax: self.tax || o.tax,
            bill: self.bill || o.bill,
            letter: self.letter || o.letter,
            contract: self.contract || o.contract,
        }
    }

    /// Hints from the file name and every folder name below `home` (the whole path when it is not under `home`).
    pub fn of_path(path: &Path, home: &Path) -> NameHints {
        let rel = path.strip_prefix(home).unwrap_or(path);
        rel.components().map(|c| NameHints::of_text(&c.as_os_str().to_string_lossy())).fold(NameHints::default(), NameHints::or)
    }

    pub fn flags(&self) -> [bool; 10] {
        [
            self.scan,
            self.signed,
            self.receipt,
            self.fax,
            self.invoice,
            self.statement,
            self.tax,
            self.bill,
            self.letter,
            self.contract,
        ]
    }

    /// `1` or `0` per column of [`COLUMNS`].
    pub fn cells(&self) -> Vec<String> {
        self.flags().iter().map(|b| u8::from(*b).to_string()).collect()
    }

    /// How many of the ten hints are set.
    pub fn count(&self) -> u32 {
        self.flags().iter().filter(|b| **b).count() as u32
    }

    /// Hints that name a paperwork type: receipt, invoice, statement, tax, bill, letter, contract.
    pub fn paperwork_types(&self) -> u32 {
        [self.receipt, self.invoice, self.statement, self.tax, self.bill, self.letter, self.contract]
            .iter()
            .filter(|b| **b)
            .count() as u32
    }

    /// 0 to 100 guess that a cloud placeholder is worth downloading for a scan corpus:
    /// scan and fax names +40 each, signed and receipt names +30 each, up to +30 for other paperwork-type
    /// names (15 each), plus a size term of 0 to 10. The size term is weak: the page count is unknown and
    /// a book or slide deck is as large as a scan.
    pub fn scan_hint(&self, size: u64) -> u32 {
        let mut s = 0;
        if self.scan {
            s += 40;
        }
        if self.fax {
            s += 40;
        }
        if self.signed {
            s += 30;
        }
        if self.receipt {
            s += 30;
        }
        let other = [self.invoice, self.statement, self.tax, self.bill, self.letter, self.contract];
        s += (other.iter().filter(|b| **b).count() as u32 * 15).min(30);
        s += match size {
            0..102_400 => 0,
            102_400..1_048_576 => 4,
            1_048_576..5_242_880 => 7,
            _ => 10,
        };
        s.min(100)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(s: &str) -> NameHints {
        NameHints::of_text(s)
    }

    #[test]
    fn scan_matches_whole_words_only() {
        assert!(t("Scan0003.pdf").scan);
        assert!(t("scanned letter.pdf").scan);
        assert!(t("my_scanner_output").scan);
        assert!(t("2019-scan").scan);
        assert!(t("ScanSnap").scan, "a capital step splits the word");
        assert!(!t("Scandinavia trip.pdf").scan);
        assert!(!t("scansion").scan);
        assert!(!t("Rescan").scan);
        assert!(!t("designed.pdf").signed);
        assert!(t("lease signed.pdf").signed && t("Executed-copy").signed && t("notarised").signed);
        assert!(!t("Unsigned").signed);
    }

    #[test]
    fn tax_codes_with_and_without_a_hyphen() {
        assert!(t("w2.pdf").tax && t("W-2 2019.pdf").tax && t("W2_2019").tax);
        assert!(t("K-1.pdf").tax && t("k1").tax && t("T4A 2020").tax && t("t5").tax);
        assert!(t("1099-INT.pdf").tax && t("Form1040EZ").tax && t("1098").tax && t("NOA 2018").tax);
        assert!(t("Income Tax.pdf").tax && t("taxes").tax);
        assert!(!t("W22019").tax);
        assert!(!t("Taxonomy").tax && !t("Syntax notes").tax);
        assert!(!t("IMG_1040.pdf").tax, "a camera number is not a form number");
        assert!(!t("10990").tax && !t("draw 2").tax && !t("part 4").tax);
    }

    #[test]
    fn other_groups() {
        assert!(t("Receipt_March").receipt && t("rcpt 12").receipt);
        assert!(t("FAX from office").fax && !t("Fax").bill);
        assert!(t("Invoice-2020").invoice && t("INV-1234").invoice && t("INV1234").invoice);
        assert!(!t("Invest plan").invoice && !t("Invented").invoice);
        assert!(t("Bank Statement").statement && t("stmt_0319").statement);
        assert!(t("Electric bill").bill && !t("Billing code").bill);
        assert!(t("Cover Letter").letter && t("Notice of change").letter && !t("Newsletter").letter);
        assert!(t("Lease").contract && t("Service Agreement").contract && t("contract").contract);
        assert_eq!(t("plain name").count(), 0);
    }

    #[test]
    fn folders_count_too_and_home_is_ignored() {
        let home = Path::new("/Users/Shared");
        let h = NameHints::of_path(Path::new("/Users/Shared/Documents/Taxes/2019/a.pdf"), home);
        assert!(h.tax && !h.scan);
        let h = NameHints::of_path(Path::new("/Users/Shared/Documents/Receipts/Scans/a.pdf"), home);
        assert!(h.receipt && h.scan);
        assert_eq!(h.count(), 2);
        assert_eq!(h.cells().len(), COLUMNS.len());
    }

    #[test]
    fn scan_hint_orders_names_over_size() {
        let scan = NameHints { scan: true, ..NameHints::default() };
        let tax = NameHints { tax: true, ..NameHints::default() };
        let none = NameHints::default();
        assert!(scan.scan_hint(50_000) > tax.scan_hint(50_000_000));
        assert!(tax.scan_hint(50_000) > none.scan_hint(50_000_000));
        assert!(none.scan_hint(2_000_000) > none.scan_hint(2_000));
        let all = NameHints { scan: true, fax: true, signed: true, receipt: true, tax: true, bill: true, ..NameHints::default() };
        assert_eq!(all.scan_hint(u64::MAX), 100);
    }
}
