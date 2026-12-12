//! One PDF in, one [`DocReport`] out: page classes, scan image facts and text
//! count features, from structure only.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use lopdf::{Document, LoadOptions, Object, ObjectId};

use crate::interp::Interpreter;
use crate::model::{
    BornFeatures, PageClass, PageFacts, classify_page, dpi_band, dpi_unreliable, family, page_size_name, phone_like, producer_os,
};
use crate::textstats::TextStats;

/// Pages analysed per file; longer documents are sampled evenly (first and last included).
pub const MAX_PAGES: usize = 200;

#[derive(Clone, Debug, PartialEq)]
pub struct PageRec {
    /// 1-based page number in the document.
    pub number: u32,
    pub class: PageClass,
    pub w_pt: f64,
    pub h_pt: f64,
    pub n_images: u32,
    /// The image covering most of the page, if any.
    pub main_image: Option<crate::model::ImageFact>,
    pub visible_chars: u32,
    pub invisible_chars: u32,
    pub hidden_chars: u32,
    pub text: TextStats,
    pub type3: bool,
    pub damaged: bool,
}

impl PageRec {
    pub fn has_text_layer(&self) -> bool {
        self.invisible_chars > 0 || self.hidden_chars > 0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DocReport {
    pub pages_total: u32,
    pub pages: Vec<PageRec>,
    /// Stopped early because the time limit for this file ran out.
    pub truncated: bool,
    pub creator: String,
    pub producer: String,
    pub family: &'static str,
    /// `ios`, `macos` or empty: the operating system named in the creator or producer string.
    pub producer_os: &'static str,
    pub encrypted: bool,
    /// Keyword groups found on page 1 (bit per group of `KEYWORD_GROUPS`).
    pub kw_mask: u16,
}

#[derive(Debug, PartialEq, Eq)]
pub enum AnalyzeError {
    /// Cannot be read without a password (or its encryption is not supported).
    Encrypted,
    NotPdf,
    Parse(String),
    NoPages,
    Panic,
}

impl AnalyzeError {
    pub fn reason(&self) -> &'static str {
        match self {
            AnalyzeError::Encrypted => "encrypted",
            AnalyzeError::NotPdf => "not_a_pdf",
            AnalyzeError::Parse(_) => "unreadable",
            AnalyzeError::NoPages => "no_pages",
            AnalyzeError::Panic => "reader_crashed",
        }
    }
}

/// Load filter: image, font-program and attachment bodies are never read, so they are not kept.
pub fn drop_bulk(id: ObjectId, obj: &mut Object) -> Option<(ObjectId, Object)> {
    if let Object::Stream(s) = obj {
        let sub = s.dict.get(b"Subtype").ok().and_then(|o| o.as_name().ok());
        let bulky = matches!(sub, Some(b"Image" | b"OpenType" | b"CIDFontType0C" | b"Type1C"))
            || s.dict.has(b"Length1")
            || matches!(s.dict.get(b"Type").ok().and_then(|o| o.as_name().ok()), Some(b"EmbeddedFile"));
        if bulky {
            s.content = Vec::new();
        }
    }
    Some((id, obj.clone()))
}

fn pdf_string(o: &Object) -> String {
    let Object::String(b, _) = o else { return String::new() };
    let s = if b.starts_with(&[0xFE, 0xFF]) {
        let (pairs, _) = b[2..].as_chunks::<2>();
        let units: Vec<u16> = pairs.iter().map(|c| u16::from_be_bytes(*c)).collect();
        String::from_utf16_lossy(&units)
    } else {
        b.iter().map(|&c| c as char).collect()
    };
    s.chars().filter(|c| !c.is_control()).collect::<String>().trim().to_string()
}

fn info_strings(doc: &Document) -> (String, String) {
    let info = doc.trailer.get(b"Info").ok().and_then(|o| doc.dereference(o).ok()).and_then(|(_, o)| o.as_dict().ok());
    let get = |k: &[u8]| {
        info.and_then(|d| d.get(k).ok()).and_then(|o| doc.dereference(o).ok()).map(|(_, o)| pdf_string(o)).unwrap_or_default()
    };
    (get(b"Creator"), get(b"Producer"))
}

fn load(bytes: &[u8]) -> Result<Document, AnalyzeError> {
    let filtered = LoadOptions { filter: Some(drop_bulk), ..LoadOptions::default() };
    match Document::load_mem_with_options(bytes, filtered) {
        Ok(d) if has_pages(&d) => return Ok(d),
        // An encrypted file that no empty password opens loads as a document with no readable pages.
        Ok(d) if d.trailer.has(b"Encrypt") => return Err(AnalyzeError::Encrypted),
        Err(_) if looks_encrypted(bytes) => return Err(AnalyzeError::Encrypted),
        _ => {}
    }
    // A damaged cross-reference table is repaired only by an unfiltered load; try that once.
    match Document::load_mem(bytes) {
        Ok(d) if has_pages(&d) => Ok(d),
        Ok(d) if d.trailer.has(b"Encrypt") => Err(AnalyzeError::Encrypted),
        Ok(_) => Err(AnalyzeError::NoPages),
        Err(_) if looks_encrypted(bytes) => Err(AnalyzeError::Encrypted),
        Err(e) => Err(AnalyzeError::Parse(e.to_string())),
    }
}

fn has_pages(d: &Document) -> bool {
    d.page_iter().next().is_some()
}

fn looks_encrypted(bytes: &[u8]) -> bool {
    let tail = &bytes[bytes.len().saturating_sub(64 * 1024)..];
    tail.windows(8).any(|w| w == b"/Encrypt") || bytes[..bytes.len().min(4096)].windows(8).any(|w| w == b"/Encrypt")
}

/// Page numbers (1-based) to analyse out of `n`.
pub fn sample_pages(n: usize, cap: usize) -> Vec<usize> {
    if n <= cap {
        return (1..=n).collect();
    }
    let mut v: Vec<usize> = (0..cap).map(|i| 1 + i * (n - 1) / (cap - 1)).collect();
    v.dedup();
    v
}

pub fn analyze(bytes: &[u8], deadline: Instant) -> Result<DocReport, AnalyzeError> {
    let head = &bytes[..bytes.len().min(2048)];
    if !head.windows(5).any(|w| w == b"%PDF-") {
        return Err(AnalyzeError::NotPdf);
    }
    catch_unwind(AssertUnwindSafe(|| analyze_inner(bytes, deadline))).unwrap_or(Err(AnalyzeError::Panic))
}

fn analyze_inner(bytes: &[u8], deadline: Instant) -> Result<DocReport, AnalyzeError> {
    let doc = load(bytes)?;
    let (creator, producer) = info_strings(&doc);
    let fam = family(&creator, &producer);
    let os = producer_os(&creator, &producer);
    let page_map: BTreeMap<u32, ObjectId> = doc.get_pages();
    if page_map.is_empty() {
        return Err(AnalyzeError::NoPages);
    }
    let numbers: Vec<u32> = page_map.keys().copied().collect();
    let mut it = Interpreter::new(&doc);
    let mut pages = Vec::new();
    let mut truncated = false;
    let mut kw_mask = 0;
    for idx in sample_pages(numbers.len(), MAX_PAGES) {
        if Instant::now() > deadline {
            truncated = true;
            break;
        }
        let number = numbers[idx - 1];
        let r = it.page(page_map[&number], idx == 1);
        if idx == 1 {
            kw_mask = r.kw_mask;
        }
        pages.push(page_rec(number, &r.facts, r.text));
    }
    Ok(DocReport {
        pages_total: numbers.len() as u32,
        pages,
        truncated,
        creator,
        producer,
        family: fam,
        producer_os: os,
        encrypted: doc.was_encrypted() || doc.is_encrypted(),
        kw_mask,
    })
}

fn page_rec(number: u32, f: &PageFacts, text: TextStats) -> PageRec {
    let main_image = f.images.iter().max_by(|a, b| a.cover.total_cmp(&b.cover)).cloned();
    PageRec {
        number,
        class: classify_page(f),
        w_pt: f.w_pt,
        h_pt: f.h_pt,
        n_images: f.images.len() as u32,
        main_image,
        visible_chars: f.visible_chars,
        invisible_chars: f.invisible_chars,
        hidden_chars: f.hidden_chars,
        text,
        type3: f.type3,
        damaged: f.damaged,
    }
}

/// Fraction of non-empty analysed pages that must agree for a file-level class.
const FILE_AGREE: f64 = 0.8;

#[derive(Clone, Debug, PartialEq)]
pub struct ScanSummary {
    pub page_w_pt: f64,
    pub page_h_pt: f64,
    pub page_size: &'static str,
    pub dpi_median: f64,
    pub dpi_band: String,
    /// `bilevel`, `gray`, `colour`, `palette`, `unknown` or `mixed`.
    pub colour: &'static str,
    pub compression: &'static str,
    /// `yes`, `no` or `partial`, over the scan pages.
    pub text_layer: &'static str,
    pub phone_like: &'static str,
    /// Pixel size of the main image on the first scan page that has one (0 when none).
    pub pixels_w: u32,
    pub pixels_h: u32,
    /// At least half of the scan pages with an image place it at one pixel per point of the page
    /// (a 72 dpi reading that says nothing about the capture resolution).
    pub dpi_unreliable: bool,
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn dominant<T: Ord + Copy>(items: impl Iterator<Item = T>) -> Option<(T, usize, usize)> {
    let mut counts: BTreeMap<T, usize> = BTreeMap::new();
    let mut total = 0;
    for i in items {
        *counts.entry(i).or_default() += 1;
        total += 1;
    }
    counts.into_iter().max_by_key(|(_, c)| *c).map(|(k, c)| (k, c, total))
}

impl DocReport {
    pub fn analysed(&self) -> u32 {
        self.pages.len() as u32
    }

    pub fn count(&self, c: PageClass) -> u32 {
        self.pages.iter().filter(|p| p.class == c).count() as u32
    }

    /// The class of the whole file: the class at least 80% of the non-empty pages share.
    pub fn file_class(&self) -> PageClass {
        let nonempty = self.pages.iter().filter(|p| p.class != PageClass::Empty).count();
        if nonempty == 0 {
            return if self.pages.is_empty() { PageClass::Unknown } else { PageClass::Empty };
        }
        let scans = self.pages.iter().filter(|p| p.class.is_scan()).count();
        let born = self.count(PageClass::BornDigital) as usize;
        let need = (FILE_AGREE * nonempty as f64).ceil() as usize;
        if scans >= need {
            let with_text = self.pages.iter().filter(|p| p.class == PageClass::ScanWithTextLayer).count();
            return if with_text * 2 >= scans { PageClass::ScanWithTextLayer } else { PageClass::ScanImageOnly };
        }
        if born >= need {
            return PageClass::BornDigital;
        }
        if self.count(PageClass::Unknown) as usize >= need {
            return PageClass::Unknown;
        }
        PageClass::Mixed
    }

    pub fn scan_summary(&self) -> Option<ScanSummary> {
        let scan_pages: Vec<&PageRec> = self.pages.iter().filter(|p| p.class.is_scan()).collect();
        let first = scan_pages.first()?;
        let mut dpis: Vec<f64> =
            scan_pages.iter().filter_map(|p| p.main_image.as_ref()).map(crate::model::ImageFact::dpi).collect();
        let dpi = median(&mut dpis);
        let band = dpi_band(dpi);
        let colours = dominant(scan_pages.iter().filter_map(|p| p.main_image.as_ref()).map(|i| i.colour));
        let colour = match colours {
            Some((c, n, total)) if n * 10 >= total * 8 => c,
            Some(_) => "mixed",
            None => "unknown",
        };
        let compression =
            dominant(scan_pages.iter().filter_map(|p| p.main_image.as_ref()).map(|i| i.filter)).map_or("none", |(f, _, _)| f);
        let with_text = scan_pages.iter().filter(|p| p.has_text_layer()).count();
        let text_layer = if with_text == 0 {
            "no"
        } else if with_text == scan_pages.len() {
            "yes"
        } else {
            "partial"
        };
        let page_size = page_size_name(first.w_pt, first.h_pt);
        let with_image: Vec<(&PageRec, &crate::model::ImageFact)> =
            scan_pages.iter().filter_map(|p| p.main_image.as_ref().map(|i| (*p, i))).collect();
        let (pixels_w, pixels_h) = with_image.first().map_or((0, 0), |(_, i)| (i.px_w, i.px_h));
        let one_to_one = with_image.iter().filter(|(p, i)| dpi_unreliable(i.px_w, i.px_h, p.w_pt, p.h_pt)).count();
        Some(ScanSummary {
            page_w_pt: first.w_pt,
            page_h_pt: first.h_pt,
            page_size,
            dpi_median: dpi,
            phone_like: phone_like(self.family, page_size, &band, self.producer_os),
            dpi_band: band,
            colour,
            compression,
            text_layer,
            pixels_w,
            pixels_h,
            dpi_unreliable: !with_image.is_empty() && one_to_one * 2 >= with_image.len(),
        })
    }

    pub fn born_features(&self) -> BornFeatures {
        let mut st = TextStats::default();
        let mut text_pages = 0;
        for p in self.pages.iter().filter(|p| p.class == PageClass::BornDigital) {
            st.add(p.text);
            text_pages += 1;
        }
        let first = self.pages.iter().find(|p| p.class == PageClass::BornDigital).or(self.pages.first());
        let size = first.map_or("other", |p| page_size_name(p.w_pt, p.h_pt));
        BornFeatures::from_stats(self.pages_total, size, st, text_pages, self.kw_mask, self.family)
    }

    pub fn type3_pages(&self) -> u32 {
        self.pages.iter().filter(|p| p.type3).count() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_keeps_first_and_last() {
        assert_eq!(sample_pages(3, 200), vec![1, 2, 3]);
        let s = sample_pages(1000, 200);
        assert_eq!(s.len(), 200);
        assert_eq!((s[0], s[199]), (1, 1000));
    }

    #[test]
    fn utf16_info_strings_decode() {
        let o = Object::String(vec![0xFE, 0xFF, 0x00, 0x57, 0x00, 0x6F], lopdf::StringFormat::Literal);
        assert_eq!(pdf_string(&o), "Wo");
    }
}
