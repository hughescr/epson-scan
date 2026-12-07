use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::analyze::{AnalyzeError, DocReport, analyze};
use crate::discover::{Roots, stat_file, walk_pdfs};
use crate::model::PageClass;
use crate::report::write_all;
use crate::run::{Limits, Outcome, run_all};
use crate::testpdf::{DRAW_FULL_PAGE, Img, Spec, build, encrypted};
use crate::textstats::KEYWORD_GROUPS;

fn run(bytes: &[u8]) -> Result<DocReport, AnalyzeError> {
    analyze(bytes, Instant::now() + Duration::from_secs(30))
}

fn kw(rep: &DocReport, name: &str) -> bool {
    let i = KEYWORD_GROUPS.iter().position(|(n, _)| *n == name).unwrap();
    rep.kw_mask & (1 << i) != 0
}

const OCR_TEXT: &str = "BT /F1 12 Tf 3 Tr 72 700 Td (Invisible OCR words live here) Tj ET\n";
const VECTOR_TEXT: &str = "BT /F1 12 Tf 72 720 Td (Account Statement for March) Tj 0 -14 Td (Amount due $1,234.56) Tj \
                           0 -14 Td (05/01 Coffee 4.50 120.00) Tj ET\n";

#[test]
fn image_only_page_is_a_scan_with_dpi_colour_and_codec() {
    let pdf = build(&[Spec::new(DRAW_FULL_PAGE).with_image(Img::letter_300_bilevel())], Some("EPSON Scan"), None);
    let rep = run(&pdf).unwrap();
    assert_eq!(rep.pages[0].class, PageClass::ScanImageOnly);
    assert_eq!(rep.file_class(), PageClass::ScanImageOnly);
    let ss = rep.scan_summary().unwrap();
    assert_eq!(ss.dpi_band, "300");
    assert_eq!(ss.colour, "bilevel");
    assert_eq!(ss.compression, "CCITT");
    assert_eq!(ss.text_layer, "no");
    assert_eq!(ss.page_size, "Letter");
    assert_eq!(ss.phone_like, "no");
    assert_eq!(rep.family, "Epson");
}

#[test]
fn striped_image_tiles_still_cover_the_page() {
    let mut content = String::new();
    for i in 0..4 {
        writeln!(content, "q 612 0 0 198 0 {} cm /Im0 Do Q", i * 198).unwrap();
    }
    let img = Img { w: 2550, h: 825, bpc: 8, cs: "DeviceRGB", filter: "DCTDecode" };
    let rep = run(&build(&[Spec::new(&content).with_image(img)], None, None)).unwrap();
    assert_eq!(rep.pages[0].class, PageClass::ScanImageOnly);
    assert_eq!(rep.pages[0].n_images, 4);
    assert_eq!(rep.scan_summary().unwrap().colour, "colour");
}

#[test]
fn image_through_a_form_xobject_is_found() {
    let mut spec = Spec::new(DRAW_FULL_PAGE).with_image(Img::letter_300_bilevel());
    spec.via_form = true;
    let rep = run(&build(&[spec], None, None)).unwrap();
    assert_eq!(rep.pages[0].class, PageClass::ScanImageOnly);
}

#[test]
fn invisible_text_over_an_image_is_a_text_layer() {
    let content = format!("{DRAW_FULL_PAGE}{OCR_TEXT}");
    let rep = run(&build(&[Spec::new(&content).with_image(Img::letter_300_bilevel())], None, None)).unwrap();
    assert_eq!(rep.pages[0].class, PageClass::ScanWithTextLayer);
    assert_eq!(rep.file_class(), PageClass::ScanWithTextLayer);
    assert_eq!(rep.scan_summary().unwrap().text_layer, "yes");
}

#[test]
fn text_painted_under_the_image_is_a_text_layer() {
    let content = format!("BT /F1 12 Tf 72 700 Td (Words an old OCR pass hid under the picture) Tj ET\n{DRAW_FULL_PAGE}");
    let rep = run(&build(&[Spec::new(&content).with_image(Img::letter_300_bilevel())], None, None)).unwrap();
    assert_eq!(rep.pages[0].class, PageClass::ScanWithTextLayer);
}

#[test]
fn vector_text_is_born_digital_with_count_features() {
    let rep = run(&build(&[Spec::new(VECTOR_TEXT)], Some("Microsoft\u{ae} Word 2019"), Some("Microsoft: Print To PDF"))).unwrap();
    assert_eq!(rep.pages[0].class, PageClass::BornDigital);
    assert_eq!(rep.file_class(), PageClass::BornDigital);
    assert!(kw(&rep, "kw_statement"));
    assert!(kw(&rep, "kw_bill"));
    assert!(!kw(&rep, "kw_invoice"));
    let bf = rep.born_features();
    assert_eq!(bf.page_size, "Letter");
    assert!(bf.currency >= 1);
    assert_eq!(bf.tabular_lines, 1);
    assert!(bf.digit_share > 0.1);
    assert!(rep.analysed() == 1 && rep.pages[0].text.lines == 3);
}

#[test]
fn creator_strings_set_the_family() {
    let word = run(&build(&[Spec::new(VECTOR_TEXT)], Some("Microsoft\u{ae} Word for Microsoft 365"), None)).unwrap();
    assert_eq!(word.family, "Word");
    let tex = run(&build(&[Spec::new(VECTOR_TEXT)], Some("LaTeX with hyperref"), Some("pdfTeX-1.40.25"))).unwrap();
    assert_eq!(tex.family, "LaTeX");
    let typst = run(&build(&[Spec::new(VECTOR_TEXT)], None, Some("Typst 0.12.0"))).unwrap();
    assert_eq!(typst.family, "Typst");
    for r in [word, tex, typst] {
        assert_eq!(r.file_class(), PageClass::BornDigital);
    }
}

#[test]
fn page_with_text_and_a_small_picture_stays_born_digital() {
    let content = format!("q 100 0 0 100 50 600 cm /Im0 Do Q\n{VECTOR_TEXT}");
    let rep = run(&build(
        &[Spec::new(&content).with_image(Img { w: 400, h: 400, bpc: 8, cs: "DeviceRGB", filter: "DCTDecode" })],
        None,
        None,
    ))
    .unwrap();
    assert_eq!(rep.pages[0].class, PageClass::BornDigital);
}

#[test]
fn mixed_documents_and_empty_pages() {
    let scan = Spec::new(DRAW_FULL_PAGE).with_image(Img::letter_300_bilevel());
    let rep = run(&build(&[scan.clone(), Spec::new(VECTOR_TEXT), Spec::new("")], None, None)).unwrap();
    assert_eq!(
        rep.pages.iter().map(|p| p.class).collect::<Vec<_>>(),
        [PageClass::ScanImageOnly, PageClass::BornDigital, PageClass::Empty]
    );
    assert_eq!(rep.file_class(), PageClass::Mixed);
    let rep = run(&build(&[scan.clone(), scan, Spec::new("")], None, None)).unwrap();
    assert_eq!(rep.file_class(), PageClass::ScanImageOnly);
}

#[test]
fn phone_capture_has_odd_size_and_dpi() {
    let mut spec = Spec::new("q 540 0 0 720 0 0 cm /Im0 Do Q\n").with_image(Img {
        w: 2500,
        h: 3333,
        bpc: 8,
        cs: "DeviceRGB",
        filter: "DCTDecode",
    });
    spec.media_box = [0, 0, 540, 720];
    let rep = run(&build(&[spec], Some("Scannable"), None)).unwrap();
    let ss = rep.scan_summary().unwrap();
    assert_eq!(ss.dpi_band, "odd");
    assert_eq!(ss.page_size, "other");
    assert_eq!(ss.phone_like, "yes");
}

#[test]
fn encrypted_file_is_reported_not_crashed_on() {
    assert_eq!(run(&encrypted()).unwrap_err(), AnalyzeError::Encrypted);
}

#[test]
fn truncated_and_garbage_files_do_not_crash() {
    let page = Spec::new(DRAW_FULL_PAGE).with_image(Img::letter_300_bilevel());
    let pdf = build(&[page.clone(), page.clone(), page], None, None);
    assert!(run(&pdf[..60]).is_err());
    for cut in [pdf.len() / 4, pdf.len() / 2, pdf.len() - 30] {
        let _ = run(&pdf[..cut]);
    }
    assert_eq!(run(b"hello, this is not a pdf").unwrap_err(), AnalyzeError::NotPdf);
    let mut junk = b"%PDF-1.4\n".to_vec();
    junk.extend((0..5000u32).map(|i| (i * 31 % 251) as u8));
    assert!(run(&junk).is_err());
}

#[test]
fn damaged_content_stream_makes_an_unknown_page_not_a_failure() {
    let rep = run(&build(&[Spec::new("BT (((( [ << q q q Do /Im9 Do ET\n")], None, None)).unwrap();
    assert!(matches!(rep.pages[0].class, PageClass::Unknown | PageClass::Empty));
}

#[test]
fn a_cloud_placeholder_is_never_opened() {
    // The path does not exist: opening it would be an io_error, not not_downloaded.
    let stat = crate::discover::FileStat {
        path: PathBuf::from("/nonexistent/placeholder.pdf"),
        size: 1_000_000,
        mtime: 0,
        not_downloaded: true,
        dev: 0,
        ino: 0,
    };
    let out = crate::run::process(&stat, &Limits::default(), &crate::run::Budget::new(1 << 30));
    assert!(matches!(out, Outcome::Skipped { reason: "not_downloaded", .. }));
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("corpus-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn end_to_end_lists_contain_no_document_text() {
    let home = scratch("home");
    let out = scratch("out");
    let docs = home.join("Documents");
    std::fs::create_dir_all(docs.join("sub")).unwrap();
    let scan = build(&[Spec::new(DRAW_FULL_PAGE).with_image(Img::letter_300_bilevel())], Some("EPSON Scan"), None);
    let born = build(&[Spec::new(VECTOR_TEXT)], Some("Quartz PDFContext"), None);
    std::fs::write(docs.join("scan one.pdf"), &scan).unwrap();
    std::fs::write(docs.join("sub").join("copy of scan.pdf"), &scan).unwrap();
    std::fs::write(docs.join("born.pdf"), &born).unwrap();
    std::fs::write(docs.join("broken.pdf"), b"%PDF-1.4 junk").unwrap();
    std::fs::write(docs.join("locked.pdf"), encrypted()).unwrap();

    let roots = Roots { home: home.clone(), exclude: vec![] };
    let mut paths = Vec::new();
    walk_pdfs(&docs, &roots, &mut paths);
    paths.sort();
    let files: Vec<_> = paths.iter().filter_map(|p| stat_file(p, false)).collect();
    assert_eq!(files.len(), 5);
    let results = run_all(files, Limits { threads: 2, ..Limits::default() }, &|_, _| {});
    let summary = write_all(&results, &roots, &[], &out).unwrap();

    let read = |n: &str| std::fs::read_to_string(out.join(n)).unwrap();
    let scans = read("scans.tsv");
    let born_tsv = read("born_digital.tsv");
    let skipped = read("skipped.tsv");
    let dups = read("duplicates.tsv");
    assert_eq!(scans.lines().count(), 3, "header and two scans");
    assert!(scans.lines().next().unwrap().starts_with("keep\tpath\t"));
    assert!(scans.lines().skip(1).all(|l| l.starts_with('\t') && l.contains("scan_image_only") && l.contains("\td0001\t")));
    assert_eq!(born_tsv.lines().count(), 2);
    assert!(born_tsv.contains("born_digital"));
    assert_eq!(skipped.lines().count(), 3, "header, broken, locked");
    assert!(skipped.contains("encrypted"));
    assert_eq!(dups.lines().count(), 3, "header and both copies");
    assert!(summary.contains("DUPLICATES: 1 groups, 1 extra files"));
    // nothing from inside the documents is stored
    for n in ["scans.tsv", "born_digital.tsv", "pages.jsonl", "summary.txt"] {
        let t = read(n);
        for needle in ["Coffee", "Amount due", "Invisible OCR", "March"] {
            assert!(!t.contains(needle), "{n} leaked document text");
        }
    }
    let _ = std::fs::remove_dir_all(&home);
    let _ = std::fs::remove_dir_all(&out);
}
