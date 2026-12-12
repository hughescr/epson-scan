//! What is known about a page and a file, and the rules that turn structural
//! facts into a class. Everything here is pure, so the rules are unit tested
//! without a PDF.

use crate::textstats::{KEYWORD_GROUPS, TextStats};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PageClass {
    ScanImageOnly,
    ScanWithTextLayer,
    BornDigital,
    Mixed,
    Empty,
    Unknown,
}

impl PageClass {
    pub const ALL: [PageClass; 6] = [
        PageClass::ScanImageOnly,
        PageClass::ScanWithTextLayer,
        PageClass::BornDigital,
        PageClass::Mixed,
        PageClass::Empty,
        PageClass::Unknown,
    ];

    pub fn name(self) -> &'static str {
        match self {
            PageClass::ScanImageOnly => "scan_image_only",
            PageClass::ScanWithTextLayer => "scan_with_text_layer",
            PageClass::BornDigital => "born_digital",
            PageClass::Mixed => "mixed",
            PageClass::Empty => "empty",
            PageClass::Unknown => "unknown",
        }
    }

    pub fn is_scan(self) -> bool {
        matches!(self, PageClass::ScanImageOnly | PageClass::ScanWithTextLayer)
    }
}

/// One raster image painted on a page.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageFact {
    pub px_w: u32,
    pub px_h: u32,
    /// Size on the page in points, from the transformation matrix.
    pub placed_w_pt: f64,
    pub placed_h_pt: f64,
    /// Fraction of the page covered by this image.
    pub cover: f64,
    /// `bilevel`, `gray`, `colour`, `palette`, `unknown`.
    pub colour: &'static str,
    /// `DCT`, `JPX`, `CCITT`, `JBIG2`, `Flate`, `LZW`, `RunLength`, `raw`.
    pub filter: &'static str,
    pub is_mask: bool,
    /// The image's object, when it is an indirect object (for extracting it at its own pixels).
    pub obj: Option<(u32, u16)>,
}

impl ImageFact {
    pub fn dpi_x(&self) -> f64 {
        if self.placed_w_pt > 0.0 { f64::from(self.px_w) / (self.placed_w_pt / 72.0) } else { 0.0 }
    }

    pub fn dpi_y(&self) -> f64 {
        if self.placed_h_pt > 0.0 { f64::from(self.px_h) / (self.placed_h_pt / 72.0) } else { 0.0 }
    }

    pub fn dpi(&self) -> f64 {
        f64::midpoint(self.dpi_x(), self.dpi_y())
    }
}

/// Structural facts about one page: no text, only counts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PageFacts {
    pub w_pt: f64,
    pub h_pt: f64,
    pub images: Vec<ImageFact>,
    /// Fraction of the page covered by images (clamped to 1).
    pub image_cover: f64,
    /// Characters shown in a visible render mode and not painted over by a
    /// page-covering image.
    pub visible_chars: u32,
    /// Characters shown in render mode 3 (invisible) or 7 (clip only).
    pub invisible_chars: u32,
    /// Visible characters drawn before a page-covering opaque image.
    pub hidden_chars: u32,
    pub path_ops: u32,
    /// The page used a Type 3 font.
    pub type3: bool,
    /// The content stream could not be read completely.
    pub damaged: bool,
}

pub const SCAN_COVER: f64 = 0.70;
/// Visible characters over a page-covering image above which the page is
/// "mixed" rather than a scan with a stamp or page number on it.
pub const STAMP_CHARS: u32 = 100;
pub const BORN_CHARS: u32 = 20;

pub fn classify_page(f: &PageFacts) -> PageClass {
    if f.damaged && f.images.is_empty() && f.visible_chars == 0 && f.invisible_chars == 0 {
        return PageClass::Unknown;
    }
    if f.image_cover >= SCAN_COVER {
        let layer = f.invisible_chars.saturating_add(f.hidden_chars);
        // Stamps and annotations drawn over a scan do not change what it is: below the stamp limit, or
        // when a text layer holds more than the visible text does.
        if f.visible_chars >= STAMP_CHARS && f.visible_chars > layer {
            return PageClass::Mixed;
        }
        return if layer > 0 { PageClass::ScanWithTextLayer } else { PageClass::ScanImageOnly };
    }
    if f.visible_chars >= BORN_CHARS {
        return PageClass::BornDigital;
    }
    if !f.images.is_empty() {
        return PageClass::Mixed;
    }
    if f.visible_chars == 0 && f.invisible_chars == 0 && f.path_ops == 0 {
        return PageClass::Empty;
    }
    PageClass::Unknown
}

/// Common dpi values; the band of a page is the nearest one when within 6%.
pub const STANDARD_DPI: [u32; 10] = [72, 96, 100, 150, 200, 240, 300, 400, 600, 1200];

pub fn dpi_band(dpi: f64) -> String {
    if dpi <= 0.0 || !dpi.is_finite() {
        return "none".into();
    }
    for s in STANDARD_DPI {
        if (dpi - f64::from(s)).abs() <= 0.06 * f64::from(s) {
            return s.to_string();
        }
    }
    "odd".into()
}

/// `Letter`, `A4`, `Legal`, `A3`, `Tabloid`, `A5`, `Statement` or `other`, within 2% on both sides and either orientation.
pub fn page_size_name(w: f64, h: f64) -> &'static str {
    const SIZES: [(&str, f64, f64); 7] = [
        ("Letter", 612.0, 792.0),
        ("A4", 595.3, 841.9),
        ("Legal", 612.0, 1008.0),
        ("A3", 841.9, 1190.6),
        ("Tabloid", 792.0, 1224.0),
        ("A5", 419.5, 595.3),
        ("Statement", 396.0, 612.0),
    ];
    let (short, long) = if w <= h { (w, h) } else { (h, w) };
    for (name, sw, sh) in SIZES {
        if (short - sw).abs() <= 0.02 * sw && (long - sh).abs() <= 0.02 * sh {
            return name;
        }
    }
    "other"
}

pub fn is_standard_page(name: &str) -> bool {
    name != "other"
}

/// Producer families by substring of `creator + " " + producer`, lower-cased.
/// Order matters: the first hit wins, so specific scanner strings come first.
const FAMILIES: &[(&str, &[&str])] = &[
    ("Epson", &["epson"]),
    ("ScanSnap", &["scansnap", "pfu", "fujitsu"]),
    ("RICOH", &["ricoh"]),
    ("Canon", &["canon"]),
    ("HP", &["hewlett", "hp scan", "hp lj", "hp officejet", "hp laserjet", "hp inc", "hp digital"]),
    ("Xerox", &["xerox"]),
    ("Brother", &["brother"]),
    ("Kodak", &["kodak"]),
    ("Konica", &["konica", "bizhub"]),
    ("Sharp", &["sharp"]),
    ("Box Capture", &["box capture", "box mobile"]),
    ("Scannable/Evernote", &["scannable", "evernote"]),
    ("Adobe Scan", &["adobe scan"]),
    ("CamScanner", &["camscanner"]),
    ("Genius Scan", &["genius scan"]),
    ("Microsoft Lens", &["office lens", "microsoft lens"]),
    ("Google Drive scan", &["google drive", "google scan"]),
    ("Quartz PDFContext", &["quartz pdfcontext"]),
    ("Print to PDF", &["print to pdf", "microsoft: print", "microsoft print"]),
    ("Word", &["microsoft word", "microsoft\u{ae} word", "microsoft office word", "word for"]),
    ("PowerPoint", &["powerpoint"]),
    ("Excel", &["excel"]),
    ("LaTeX", &["latex", "pdftex", "xetex", "luatex", "tex live", "dvips", "dvipdf"]),
    ("Typst", &["typst"]),
    ("Acrobat/Distiller", &["acrobat", "distiller", "pdfmaker", "adobe pdf", "adobe"]),
    ("InDesign", &["indesign"]),
    ("Chrome/Skia", &["skia", "chrome", "chromium"]),
    ("Cairo", &["cairo"]),
    ("LibreOffice", &["libreoffice", "openoffice", "writer"]),
    ("Google Docs", &["google docs", "docs renderer"]),
    ("Apple apps", &["keynote", "pages"]),
    ("Ghostscript", &["ghostscript", "gpl ghost"]),
    ("iText/PDFsharp", &["itext", "pdfsharp"]),
    ("ReportLab/FPDF", &["reportlab", "fpdf", "tcpdf", "dompdf", "mpdf"]),
    ("wkhtmltopdf/Qt", &["wkhtmltopdf", "qt "]),
    ("Print driver", &["pdfcreator", "cutepdf", "bullzip", "pdf24", "novapdf", "primopdf", "foxit"]),
    ("ABBYY/OCR", &["abbyy", "finereader", "omnipage", "readiris", "tesseract", "ocrmypdf", "paperport", "nuance"]),
    ("Image to PDF", &["image2pdf", "img2pdf", "imagemagick", "pillow", "preview"]),
    ("Python/Java", &["python", "java", "apache fop", "fop ", "pdfbox"]),
];

pub fn family(creator: &str, producer: &str) -> &'static str {
    let hay = format!("{creator} {producer}").to_lowercase();
    if hay.trim().is_empty() {
        return "none";
    }
    for (name, needles) in FAMILIES {
        if needles.iter().any(|n| hay.contains(n)) {
            return name;
        }
    }
    "other"
}

/// Families that make slide decks, papers and books rather than paperwork.
pub fn family_is_non_paperwork(f: &str) -> bool {
    matches!(f, "LaTeX" | "Typst" | "PowerPoint" | "InDesign")
}

/// Families that are phone or camera capture apps.
pub fn family_is_phone_capture(f: &str) -> bool {
    matches!(
        f,
        "Box Capture"
            | "Scannable/Evernote"
            | "Adobe Scan"
            | "CamScanner"
            | "Genius Scan"
            | "Microsoft Lens"
            | "Google Drive scan"
    )
}

pub fn family_is_scanner_brand(f: &str) -> bool {
    matches!(f, "Epson" | "ScanSnap" | "RICOH" | "Canon" | "HP" | "Xerox" | "Brother" | "Kodak" | "Konica" | "Sharp")
}

/// The operating system named in a producer or creator string such as
/// `iOS Version 15.0.2 (Build 19A404) Quartz PDFContext`, `Mac OS X 10.8.3 Quartz PDFContext`
/// or "macOS Version 13.1": `ios` (also iPadOS and "iPhone OS"), `macos`, or empty.
pub fn producer_os(creator: &str, producer: &str) -> &'static str {
    let hay = format!("{creator} {producer}").to_lowercase();
    let w: Vec<&str> = hay.split(|c: char| !c.is_alphanumeric()).filter(|t| !t.is_empty()).collect();
    if w.iter().any(|t| matches!(*t, "ios" | "ipados")) || w.windows(2).any(|p| p == ["iphone", "os"]) {
        return "ios";
    }
    if w.contains(&"macos") || w.windows(2).any(|p| p == ["mac", "os"] || p == ["os", "x"]) {
        return "macos";
    }
    ""
}

/// True when the page is about as many points as the image has pixels (within 1%, at least 1 point
/// on each side): the image is placed at one pixel per point, so the computed dpi (72) says nothing
/// about the capture resolution.
pub fn dpi_unreliable(px_w: u32, px_h: u32, w_pt: f64, h_pt: f64) -> bool {
    let near = |px: u32, pt: f64| pt > 0.0 && (f64::from(px) - pt).abs() <= (0.01 * pt).max(1.0);
    near(px_w, w_pt) && near(px_h, h_pt)
}

/// `yes` for a capture app, `no` for a scanner or copier brand, `likely` for a scan made on iOS
/// (the camera and Files scanners write `iOS Version ... Quartz PDFContext`) or when the page is
/// not a standard size and the resolution is odd, `maybe` for one of those two clues, otherwise `no`.
pub fn phone_like(family: &str, page_size: &str, dpi_band: &str, producer_os: &str) -> &'static str {
    if family_is_phone_capture(family) {
        return "yes";
    }
    if family_is_scanner_brand(family) {
        return "no";
    }
    if producer_os == "ios" {
        return "likely";
    }
    let odd_size = !is_standard_page(page_size);
    let odd_dpi = dpi_band == "odd";
    match (odd_size, odd_dpi) {
        (true, true) => "likely",
        (false, false) => "no",
        _ => "maybe",
    }
}

/// File-level features for the born-digital list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BornFeatures {
    pub pages: u32,
    pub page_size: &'static str,
    pub chars_per_page: f64,
    pub digit_share: f64,
    pub currency: u32,
    pub tabular_lines: u32,
    /// Bit `i` is [`KEYWORD_GROUPS`]`[i]` found on page 1.
    pub kw_mask: u16,
    pub family: &'static str,
    /// How many paperwork-type hints (receipt, invoice, statement, tax, bill, letter,
    /// contract) the file or folder names carry; set by the caller, 0 until then.
    pub name_types: u32,
}

impl BornFeatures {
    pub fn from_stats(
        pages: u32,
        page_size: &'static str,
        st: TextStats,
        text_pages: u32,
        kw_mask: u16,
        family: &'static str,
    ) -> Self {
        BornFeatures {
            pages,
            page_size,
            chars_per_page: if text_pages > 0 { f64::from(st.chars) / f64::from(text_pages) } else { 0.0 },
            digit_share: if st.chars > 0 { f64::from(st.digits) / f64::from(st.chars) } else { 0.0 },
            currency: st.currency,
            tabular_lines: st.tabular_lines,
            kw_mask,
            family,
            name_types: 0,
        }
    }

    pub fn kw_groups(&self) -> u32 {
        self.kw_mask.count_ones().min(KEYWORD_GROUPS.len() as u32)
    }
}

/// A 0 to 100 guess that a born-digital PDF is paperwork (statement, bill,
/// invoice, tax form, letter) rather than a book, paper, slide deck or manual.
/// A sum of small, independent clues starting from 10; the README lists them.
pub fn likely_paperwork(b: &BornFeatures) -> u32 {
    let mut s: i32 = 10;
    s += match b.pages {
        0 => -20,
        1..=2 => 20,
        3..=6 => 15,
        7..=12 => 8,
        13..=30 => 0,
        31..=100 => -15,
        _ => -30,
    };
    s += match b.page_size {
        "Letter" | "A4" => 10,
        "Legal" | "Statement" => 8,
        _ => -10,
    };
    s += (b.kw_groups() as i32 * 10).min(40);
    s += match b.digit_share {
        d if (0.10..=0.45).contains(&d) => 10,
        d if (0.05..0.10).contains(&d) => 5,
        d if d < 0.03 => -5,
        _ => 0,
    };
    s += match b.currency {
        0 => 0,
        1..=2 => 5,
        _ => 10,
    };
    s += match b.tabular_lines {
        0 => 0,
        1..=2 => 5,
        _ => 10,
    };
    s += match b.chars_per_page {
        c if c < 100.0 => -10,
        c if c <= 4500.0 => 5,
        c if c > 5500.0 => -10,
        _ => 0,
    };
    s += (b.name_types as i32 * 8).min(16);
    if family_is_non_paperwork(b.family) {
        s -= 15;
    }
    s.clamp(0, 100) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(cover: f64) -> ImageFact {
        ImageFact {
            px_w: 2550,
            px_h: 3300,
            placed_w_pt: 612.0,
            placed_h_pt: 792.0,
            cover,
            colour: "gray",
            filter: "DCT",
            is_mask: false,
            obj: None,
        }
    }

    fn page(images: Vec<ImageFact>, visible: u32, invisible: u32, hidden: u32) -> PageFacts {
        let cover = images.iter().map(|i| i.cover).sum::<f64>().min(1.0);
        PageFacts {
            w_pt: 612.0,
            h_pt: 792.0,
            images,
            image_cover: cover,
            visible_chars: visible,
            invisible_chars: invisible,
            hidden_chars: hidden,
            ..PageFacts::default()
        }
    }

    #[test]
    fn page_rules() {
        assert_eq!(classify_page(&page(vec![img(1.0)], 0, 0, 0)), PageClass::ScanImageOnly);
        assert_eq!(classify_page(&page(vec![img(0.5), img(0.5)], 0, 0, 0)), PageClass::ScanImageOnly);
        assert_eq!(classify_page(&page(vec![img(1.0)], 0, 900, 0)), PageClass::ScanWithTextLayer);
        assert_eq!(classify_page(&page(vec![img(1.0)], 0, 0, 900)), PageClass::ScanWithTextLayer);
        assert_eq!(classify_page(&page(vec![img(1.0)], 12, 0, 0)), PageClass::ScanImageOnly);
        assert_eq!(classify_page(&page(vec![img(1.0)], 800, 0, 0)), PageClass::Mixed);
        // a stamp over a scan that has a larger OCR layer is still a scan
        assert_eq!(classify_page(&page(vec![img(1.0)], 150, 2000, 0)), PageClass::ScanWithTextLayer);
        assert_eq!(classify_page(&page(vec![img(1.0)], 900, 200, 0)), PageClass::Mixed);
        assert_eq!(classify_page(&page(vec![], 800, 0, 0)), PageClass::BornDigital);
        assert_eq!(classify_page(&page(vec![img(0.2)], 800, 0, 0)), PageClass::BornDigital);
        assert_eq!(classify_page(&page(vec![img(0.2)], 0, 0, 0)), PageClass::Mixed);
        assert_eq!(classify_page(&page(vec![], 0, 0, 0)), PageClass::Empty);
        let mut v = page(vec![], 0, 0, 0);
        v.path_ops = 5;
        assert_eq!(classify_page(&v), PageClass::Unknown);
    }

    #[test]
    fn dpi_and_sizes() {
        let i = img(1.0);
        assert!((i.dpi() - 300.0).abs() < 0.5);
        assert_eq!(dpi_band(i.dpi()), "300");
        assert_eq!(dpi_band(311.0), "300");
        assert_eq!(dpi_band(263.0), "odd");
        assert_eq!(page_size_name(612.0, 792.0), "Letter");
        assert_eq!(page_size_name(842.0, 595.0), "A4");
        assert_eq!(page_size_name(500.0, 700.0), "other");
    }

    #[test]
    fn families_and_phone() {
        assert_eq!(family("Microsoft Word", ""), "Word");
        assert_eq!(family("TeX", "pdfTeX-1.40"), "LaTeX");
        assert_eq!(family("", "Typst 0.12"), "Typst");
        assert_eq!(family("", "RICOH MP C3004"), "RICOH");
        assert_eq!(family("", ""), "none");
        assert_eq!(phone_like("Scannable/Evernote", "Letter", "300", ""), "yes");
        assert_eq!(phone_like("Epson", "other", "odd", ""), "no");
        assert_eq!(phone_like("none", "other", "odd", ""), "likely");
        assert_eq!(phone_like("none", "Letter", "300", ""), "no");
        assert_eq!(phone_like("Quartz PDFContext", "Letter", "300", "macos"), "no");
        assert_eq!(phone_like("Quartz PDFContext", "Letter", "300", "ios"), "likely");
        assert_eq!(phone_like("Quartz PDFContext", "Letter", "72", "ios"), "likely");
        assert_eq!(phone_like("Epson", "Letter", "300", "ios"), "no");
        assert_eq!(phone_like("Scannable/Evernote", "Letter", "300", "ios"), "yes");
    }

    #[test]
    fn producer_os_parsing() {
        assert_eq!(producer_os("", "iOS Version 15.0.2 (Build 19A404) Quartz PDFContext"), "ios");
        assert_eq!(producer_os("", "iPadOS Version 16.1 (Build 20B82) Quartz PDFContext"), "ios");
        assert_eq!(producer_os("", "iPhone OS 4.3.5 Quartz PDFContext"), "ios");
        assert_eq!(producer_os("", "Mac OS X 10.8.3 Quartz PDFContext"), "macos");
        assert_eq!(producer_os("", "macOS Version 13.1 (Build 22C65) Quartz PDFContext"), "macos");
        assert_eq!(producer_os("Pages", "Version 13.1 (Build 22C65) macOS"), "macos");
        assert_eq!(producer_os("", "Quartz PDFContext"), "");
        assert_eq!(producer_os("Microsoft Word", "Adobe PDF Library 15.0 radios"), "");
        assert_eq!(producer_os("", ""), "");
    }

    #[test]
    fn dpi_is_unreliable_at_one_pixel_per_point() {
        assert!(dpi_unreliable(612, 792, 612.0, 792.0));
        assert!(dpi_unreliable(614, 790, 612.0, 792.0));
        assert!(dpi_unreliable(3024, 4032, 3024.0, 4032.0));
        assert!(!dpi_unreliable(2550, 3300, 612.0, 792.0));
        assert!(!dpi_unreliable(612, 3300, 612.0, 792.0));
        assert!(!dpi_unreliable(612, 792, 0.0, 0.0));
    }

    #[test]
    fn paperwork_score_orders_statement_above_book() {
        let statement = BornFeatures {
            pages: 3,
            page_size: "Letter",
            chars_per_page: 2500.0,
            digit_share: 0.25,
            currency: 12,
            tabular_lines: 20,
            kw_mask: 0b0001_0011,
            family: "Quartz PDFContext",
            name_types: 0,
        };
        let book = BornFeatures {
            pages: 300,
            page_size: "other",
            chars_per_page: 2800.0,
            digit_share: 0.02,
            currency: 0,
            tabular_lines: 0,
            kw_mask: 0,
            family: "LaTeX",
            name_types: 0,
        };
        assert!(likely_paperwork(&statement) >= 80);
        assert!(likely_paperwork(&book) <= 10);
    }

    #[test]
    fn paperwork_name_hints_add_8_each_up_to_16() {
        let base = BornFeatures { pages: 20, page_size: "other", chars_per_page: 3000.0, ..BornFeatures::default() };
        let score = |n: u32| likely_paperwork(&BornFeatures { name_types: n, ..base.clone() });
        assert_eq!(score(1), score(0) + 8);
        assert_eq!(score(2), score(0) + 16);
        assert_eq!(score(5), score(2));
    }
}
