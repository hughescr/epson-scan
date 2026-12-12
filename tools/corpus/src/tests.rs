use std::fmt::Write as _;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::analyze::{AnalyzeError, DocReport, analyze};
use crate::discover::{Roots, stat_file, walk_pdfs};
use crate::fetch::{FetchConfig, Provider, apply_failures, materialize};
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

/// The values of one named column of a tab-separated list, one per row.
fn column(tsv: &str, name: &str) -> Vec<String> {
    let mut lines = tsv.lines();
    let at = lines.next().unwrap().split('\t').position(|h| h == name).unwrap_or_else(|| panic!("no column {name}"));
    lines.map(|l| l.split('\t').nth(at).unwrap_or_default().to_string()).collect()
}

/// Survey a home folder holding `Documents/<name>` for each given file; returns the output folder.
fn survey(tag: &str, files: &[(&str, Vec<u8>)]) -> (PathBuf, String) {
    let home = scratch(&format!("{tag}-home"));
    let out = scratch(&format!("{tag}-out"));
    for (name, bytes) in files {
        let p = home.join("Documents").join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    }
    let roots = Roots { home: home.clone(), exclude: vec![] };
    let mut paths = Vec::new();
    walk_pdfs(&home.join("Documents"), &roots, &mut paths);
    paths.sort();
    let found: Vec<_> = paths.iter().filter_map(|p| stat_file(p, false)).collect();
    let results = run_all(found, Limits { threads: 2, ..Limits::default() }, &|_, _| {});
    let summary = write_all(&results, &roots, &[], None, &out).unwrap();
    let _ = std::fs::remove_dir_all(&home);
    (out, summary)
}

#[test]
fn files_with_any_scan_page_are_in_scans_tsv_with_their_scan_page_count() {
    let scan = || Spec::new(DRAW_FULL_PAGE).with_image(Img::letter_300_bilevel());
    let text = || Spec::new(VECTOR_TEXT);
    // 1 scan page of 10: file class born_digital; 2 of 3: mixed; 9 of 10: a scan with one text page
    let mostly_text = build(&[scan(), text(), text(), text(), text(), text(), text(), text(), text(), text()], None, None);
    let half = build(&[scan(), scan(), text()], None, None);
    let mostly_scan = build(&[scan(), scan(), scan(), scan(), scan(), scan(), scan(), scan(), scan(), text()], None, None);
    let all_text = build(&[text()], None, None);
    let (out, summary) =
        survey("mixedscan", &[("a.pdf", mostly_text), ("b.pdf", half), ("c.pdf", mostly_scan), ("d.pdf", all_text.clone())]);
    let read = |n: &str| std::fs::read_to_string(out.join(n)).unwrap();
    let scans = read("scans.tsv");
    assert_eq!(column(&scans, "class"), ["born_digital", "mixed", "scan_image_only"]);
    assert_eq!(column(&scans, "scan_pages"), ["1", "2", "9"]);
    assert_eq!(column(&scans, "pages"), ["10", "3", "10"]);
    assert_eq!(column(&scans, "name_hint_count"), ["0", "0", "0"]);
    let born = read("born_digital.tsv");
    assert_eq!(column(&born, "class").len(), 3, "the three files with text pages, not the scan-class one");
    assert!(!column(&read("skipped.tsv"), "reason").iter().any(|r| r == "class_mixed"));
    assert!(summary.contains("with a non-scan file class: born_digital=1, mixed=1"));
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn dpi_is_flagged_unreliable_for_images_placed_at_one_pixel_per_point() {
    let one_to_one = Img { w: 612, h: 792, bpc: 8, cs: "DeviceRGB", filter: "DCTDecode" };
    let rep = run(&build(&[Spec::new(DRAW_FULL_PAGE).with_image(one_to_one)], None, None)).unwrap();
    let ss = rep.scan_summary().unwrap();
    assert!(ss.dpi_unreliable);
    assert_eq!((ss.pixels_w, ss.pixels_h), (612, 792));
    assert_eq!((ss.dpi_median.round() as u32, ss.dpi_band.as_str()), (72, "72"), "the computed dpi is kept");
    let real = run(&build(&[Spec::new(DRAW_FULL_PAGE).with_image(Img::letter_300_bilevel())], None, None)).unwrap();
    let ss = real.scan_summary().unwrap();
    assert!(!ss.dpi_unreliable);
    assert_eq!((ss.pixels_w, ss.pixels_h), (2550, 3300));
}

#[test]
fn ios_producer_makes_a_scan_likely_phone_capture() {
    let page = || Spec::new(DRAW_FULL_PAGE).with_image(Img { w: 2550, h: 3300, bpc: 8, cs: "DeviceRGB", filter: "DCTDecode" });
    let ios = run(&build(&[page()], None, Some("iOS Version 15.0.2 (Build 19A404) Quartz PDFContext"))).unwrap();
    assert_eq!(ios.producer_os, "ios");
    assert_eq!(ios.family, "Quartz PDFContext");
    // a standard page size at 300 dpi would otherwise be "no"
    assert_eq!(ios.scan_summary().unwrap().phone_like, "likely");
    let mac = run(&build(&[page()], None, Some("Mac OS X 10.8.3 Quartz PDFContext"))).unwrap();
    assert_eq!(mac.producer_os, "macos");
    assert_eq!(mac.scan_summary().unwrap().phone_like, "no");
    let plain = run(&build(&[page()], None, Some("Quartz PDFContext"))).unwrap();
    assert_eq!(plain.producer_os, "");
}

#[test]
fn paperwork_names_raise_the_born_digital_score_but_not_the_class() {
    let plain = build(&[Spec::new(VECTOR_TEXT)], None, None);
    let (out, _) = survey("namescore", &[("notes.pdf", plain.clone()), ("tax/Electric bill invoice.pdf", plain)]);
    let born = std::fs::read_to_string(out.join("born_digital.tsv")).unwrap();
    // sorted by score, highest first: three hints (tax folder, bill, invoice) add 8 each, capped at 16
    let scores: Vec<u32> = column(&born, "likely_paperwork").iter().map(|s| s.parse().unwrap()).collect();
    assert_eq!(scores.len(), 2);
    assert_eq!(scores[0] - scores[1], 16);
    assert_eq!(column(&born, "class"), ["born_digital", "born_digital"]);
    let _ = std::fs::remove_dir_all(&out);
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

    // a placeholder: flagged as not on disk, so it must never be opened
    std::fs::write(docs.join("fax receipt (cloud).pdf"), &scan).unwrap();

    let roots = Roots { home: home.clone(), exclude: vec![] };
    let mut paths = Vec::new();
    walk_pdfs(&docs, &roots, &mut paths);
    paths.sort();
    let mut files: Vec<_> = paths.iter().filter_map(|p| stat_file(p, false)).collect();
    assert_eq!(files.len(), 6);
    for f in &mut files {
        f.not_downloaded = f.path.to_string_lossy().contains("(cloud)");
    }
    let results = run_all(files, Limits { threads: 2, ..Limits::default() }, &|_, _| {});
    let summary = write_all(&results, &roots, &[], None, &out).unwrap();

    let read = |n: &str| std::fs::read_to_string(out.join(n)).unwrap();
    let scans = read("scans.tsv");
    let born_tsv = read("born_digital.tsv");
    let skipped = read("skipped.tsv");
    let dups = read("duplicates.tsv");
    let nd = read("not_downloaded.tsv");
    assert_eq!(scans.lines().count(), 3, "header and two scans");
    assert!(scans.lines().next().unwrap().starts_with("keep\tpath\t"));
    assert!(scans.lines().skip(1).all(|l| l.starts_with('\t') && l.contains("scan_image_only") && l.contains("\td0001\t")));
    assert_eq!(column(&scans, "name_scan"), ["1", "1"], "both scan files have scan in the name");
    assert_eq!(column(&scans, "name_hint_count"), ["1", "1"]);
    assert_eq!(column(&scans, "producer_os"), ["", ""]);
    assert_eq!(column(&scans, "pixels_w"), ["2550", "2550"]);
    assert_eq!(column(&scans, "dpi_unreliable"), ["no", "no"]);
    assert_eq!(born_tsv.lines().count(), 2);
    assert!(born_tsv.contains("born_digital"));
    assert_eq!(column(&born_tsv, "name_scan"), ["0"]);
    assert_eq!(skipped.lines().count(), 3, "header, broken, locked; the placeholder is in not_downloaded.tsv only");
    assert!(skipped.contains("encrypted") && !skipped.contains("not_downloaded"));
    assert_eq!(column(&skipped, "name_scan"), ["0", "0"]);
    assert_eq!(nd.lines().count(), 2, "header and the placeholder");
    assert_eq!(column(&nd, "name_fax"), ["1"]);
    assert_eq!(column(&nd, "name_receipt"), ["1"]);
    assert_eq!(column(&nd, "scan_hint"), ["70"], "fax 40 + receipt 30 + size term 0 for a tiny file");
    assert_eq!(dups.lines().count(), 3, "header and both copies");
    assert!(summary.contains("DUPLICATES: 1 groups, 1 extra files"));
    assert!(
        summary.contains("NOT DOWNLOADED (not_downloaded.tsv; skipped.tsv also lists those that failed to download): 1 files")
    );
    assert!(!summary.contains("MATERIALIZE"), "no --materialize, no download section");
    let folders = read("scan_folders.tsv");
    assert!(folders.lines().next().unwrap().starts_with("keep\tfolder_group\t"));
    assert_eq!(column(&scans, "folder_group"), ["Documents", "Documents/sub"]);
    assert_eq!(column(&folders, "folder_group"), ["Documents", "Documents/sub"]);
    assert_eq!(column(&folders, "keep"), ["", ""]);
    assert_eq!(column(&folders, "dpi_bands"), ["300=1", "300=1"]);
    assert_eq!(column(&folders, "colour"), ["bilevel=1", "bilevel=1"]);
    assert_eq!(column(&folders, "producer_families"), ["Epson=1", "Epson=1"]);
    assert_eq!(column(&folders, "files"), ["1", "1"]);
    assert_eq!(column(&folders, "scan_pages"), ["1", "1"]);
    assert!(summary.contains("SCAN FOLDER GROUPS (scan_folders.tsv): 2 groups; scan files per group: 1=2;"));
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

#[test]
fn pages_jsonl_describes_every_scan_page_of_a_listed_scan_file() {
    let ocr = format!("{DRAW_FULL_PAGE}{OCR_TEXT}");
    let pdf = build(
        &[
            Spec::new(DRAW_FULL_PAGE).with_image(Img::letter_300_bilevel()),
            Spec::new(&ocr).with_image(Img { w: 1700, h: 2200, bpc: 8, cs: "DeviceRGB", filter: "DCTDecode" }),
            Spec::new(VECTOR_TEXT),
        ],
        None,
        None,
    );
    let (out, _) = survey("pagesjson", &[("archive/2020/mail/a.pdf", pdf)]);
    let text = std::fs::read_to_string(out.join("pages.jsonl")).unwrap();
    assert_eq!(text.lines().count(), 1);
    let line: serde_json::Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    assert_eq!(line["listed_scan"], true);
    assert_eq!(line["folder_group"], "Documents/archive/2020/mail");
    assert_eq!((line["pages"].as_u64(), line["pages_checked"].as_u64()), (Some(3), Some(3)));
    let d = line["detail"].as_array().unwrap();
    let scan_pages: Vec<&serde_json::Value> = d.iter().filter(|p| p["scan"] == true).collect();
    assert_eq!(scan_pages.len(), 2);
    let (a, b) = (scan_pages[0], scan_pages[1]);
    assert_eq!((a["n"].as_u64(), b["n"].as_u64()), (Some(1), Some(2)));
    assert_eq!(a["image"]["px"], serde_json::json!([2550, 3300]));
    assert_eq!(a["image"]["dpi"], serde_json::json!([300.0, 300.0]));
    assert_eq!((a["image"]["colour"].as_str(), a["image"]["codec"].as_str()), (Some("bilevel"), Some("CCITT")));
    assert_eq!(a["text_layer"], false);
    assert_eq!(b["image"]["px"], serde_json::json!([1700, 2200]));
    assert_eq!((b["image"]["colour"].as_str(), b["image"]["codec"].as_str()), (Some("colour"), Some("DCT")));
    assert_eq!(b["text_layer"], true);
    assert_eq!(d[2]["scan"], false);
    let _ = std::fs::remove_dir_all(&out);
}

/// Fails for names with `(bad)`; otherwise the file is already readable, so the read "works".
struct Flaky;

impl Provider for Flaky {
    fn fetch(&self, path: &Path) -> io::Result<u64> {
        if path.to_string_lossy().contains("(bad)") {
            return Err(io::Error::from_raw_os_error(5));
        }
        Ok(std::fs::metadata(path)?.len())
    }
}

#[test]
fn materialized_files_are_classified_and_failures_are_listed() {
    let home = scratch("fetch-home");
    let out = scratch("fetch-out");
    let docs = home.join("Documents");
    std::fs::create_dir_all(&docs).unwrap();
    let scan = build(&[Spec::new(DRAW_FULL_PAGE).with_image(Img::letter_300_bilevel())], None, None);
    let born = build(&[Spec::new(VECTOR_TEXT)], None, None);
    for (name, bytes) in [("cloud scan.pdf", &scan), ("cloud born.pdf", &born), ("cloud (bad).pdf", &scan), ("local.pdf", &scan)]
    {
        std::fs::write(docs.join(name), bytes).unwrap();
    }
    let roots = Roots { home: home.clone(), exclude: vec![] };
    let mut paths = Vec::new();
    walk_pdfs(&docs, &roots, &mut paths);
    paths.sort();
    let mut files: Vec<_> = paths.iter().filter_map(|p| stat_file(p, false)).collect();
    for f in &mut files {
        f.not_downloaded = f.path.to_string_lossy().contains("cloud");
    }
    let cfg = FetchConfig { pause: Duration::from_millis(10), ..FetchConfig::default() };
    let provider: Arc<dyn Provider> = Arc::new(Flaky);
    let sum = materialize(&mut files, None, &provider, &cfg, &|_| {});
    assert_eq!((sum.placeholders, sum.downloaded_files, sum.retried, sum.recovered), (3, 2, 1, 0));
    assert_eq!(sum.downloaded_bytes, (scan.len() + born.len()) as u64);

    let mut results = run_all(files, Limits { threads: 2, ..Limits::default() }, &|_, _| {});
    apply_failures(&mut results, &sum.failures);
    let summary = write_all(&results, &roots, &[], Some(&sum), &out).unwrap();
    let read = |n: &str| std::fs::read_to_string(out.join(n)).unwrap();
    assert_eq!(column(&read("scans.tsv"), "size_bytes").len(), 2, "the downloaded scan and the local one");
    let skipped = read("skipped.tsv");
    assert_eq!(column(&skipped, "reason"), ["download_failed"]);
    assert_eq!(column(&skipped, "detail").len(), 1);
    let nd = read("not_downloaded.tsv");
    assert_eq!(nd.lines().count(), 2, "only what could not be fetched");
    assert!(summary.contains("MATERIALIZE"));
    assert!(summary.contains("downloaded: 2 files"));
    assert!(summary.contains("failed after the retry: 1 files"));
    assert!(summary.contains("(files): born_digital=1, scan_image_only=1"));
    assert!(summary.contains("newly downloaded files listed in scans.tsv: 1 files, 1 scan pages checked"));
    assert!(summary.contains("download_failed=1"));
    let _ = std::fs::remove_dir_all(&home);
    let _ = std::fs::remove_dir_all(&out);
}
