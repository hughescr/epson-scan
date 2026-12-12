//! Tests of the curation steps on synthetic scanned documents only. The Vision-backed ones print a
//! `SKIPPED:` line and pass inside the Claude command sandbox, where Vision cannot run.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::apply::{dihedral, extract_page, g4_tiff, png_bytes};
use crate::cg::{Raster, decode_native};
use crate::fixtures::{Codec, docs, render_all, scan_pdf, sideways_scan_pdf, synth_page, vector_pdf};
use crate::gallery::{image_name, shown, wanted, write_gallery};
use crate::kinds::Rules;
use crate::lists::{ListFilter, read_docs};
use crate::sample::{DocInfo, MIN_PER_KIND, PER_CLUSTER, SampleConfig, SampleFile, build, write};
use crate::triage::{Reader, TriageConfig, VisionReader, read_cache, read_index, triage_all};

/// A survey folder with synthetic documents, its lists and a triage cache.
pub struct Fixture {
    pub dir: PathBuf,
    /// File stem to path.
    pub files: BTreeMap<String, PathBuf>,
}

fn vision_works() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        // scand's Vision self-check: skips in the sandbox (a failure under REQUIRE_VISION=1),
        // and repairs a damaged model by running this test binary again (failing with "Vision
        // model cache damaged for this test binary" if that does not help).
        if !scand::vision::health::vision_for_test() {
            return false;
        }
        let tmp = std::env::temp_dir().join(format!("corpus-probe-{}.pdf", std::process::id()));
        let r = render_all(&vector_pdf(&[docs::letter()[0].clone()]), &tmp, 150.0);
        let _ = fs::remove_file(&tmp);
        let mut raster = r[0].clone();
        match VisionReader::new().read(&raster.jpeg(0.85).unwrap()) {
            Ok(lines) => !lines.is_empty(),
            Err(e) if std::env::var_os("SANDBOX_RUNTIME").is_some() => {
                eprintln!("Vision unavailable in this sandbox ({e})");
                false
            }
            Err(e) => panic!("Vision probe failed: {e}"),
        }
    })
}

/// `Some` when Vision works here; otherwise prints a `SKIPPED:` line.
pub fn fixture(test: &str) -> Option<&'static Fixture> {
    static F: OnceLock<Option<Fixture>> = OnceLock::new();
    let f = F.get_or_init(|| vision_works().then(build_fixture)).as_ref();
    if f.is_none() {
        eprintln!("SKIPPED: {test} did not run: Vision is unavailable in this sandbox");
    }
    f
}

fn write_lists(dir: &Path, files: &[(String, PathBuf, Vec<u32>, &str, &str)]) {
    let mut tsv = String::from(
        "keep\tpath\tsha256\tmodified\tpages\tfolder_group\tdup_group\tdup_rank\tin_git_repo\tfamily\tphone_like\tdpi_band\tdpi_unreliable\tcolour\tcompression\tproducer_os\tpage_size\n",
    );
    let mut jsonl = String::new();
    for (i, (stem, path, scan, colour, codec)) in files.iter().enumerate() {
        let sha = crate::triage::sha256_file(path).unwrap();
        let year = 2010 + (i % 9);
        let group = format!("Documents/group{}", i % 4);
        let phone = if stem.contains("receipt") { "likely" } else { "no" };
        let _ = writeln!(
            tsv,
            "\t{}\t{sha}\t{year}-03-0{}\t{}\t{group}\t\t\tno\tEpson\t{phone}\t150\tno\t{colour}\t{codec}\t\tLetter",
            path.display(),
            1 + i % 9,
            scan.len()
        );
        let detail: Vec<serde_json::Value> = scan
            .iter()
            .map(|n| serde_json::json!({"n": n, "scan": true, "image": {"px": [1275, 1650], "dpi": [150, 150], "colour": colour, "codec": codec}}))
            .collect();
        jsonl.push_str(&serde_json::json!({"path": path.to_string_lossy(), "detail": detail}).to_string());
        jsonl.push('\n');
    }
    fs::write(dir.join("scans.tsv"), tsv).unwrap();
    fs::write(dir.join("pages.jsonl"), jsonl).unwrap();
}

/// The synthetic realistic pages, by document.
const SYNTH_DOCS: &[(&str, &[&str])] = &[
    ("bank_a", &["rd_bank_p1", "rd_bank_p2"]),
    ("bank_b", &["rd_bank_p1", "rd_bank_trap_p2"]),
    ("bank_c", &["rd_bank_p1"]),
    ("card", &["rd_card_p1", "rd_card_p2"]),
    ("utility", &["rd_utility_p1", "rd_utility_p2"]),
    ("phone", &["rd_phone_p1", "rd_phone_p2"]),
    ("w2", &["rd_w2"]),
    ("int1099", &["rd_1099int"]),
    ("cp2000", &["rd_cp2000_p1", "rd_cp2000_p2", "rd_cp2000_p3"]),
    ("receipt_grocery", &["rd_grocery"]),
    ("invoice", &["rd_invoice"]),
    ("paystub", &["rd_paystub"]),
    ("eob", &["rd_eob"]),
    ("lease", &["rd_lease"]),
];

fn build_fixture() -> Fixture {
    let dir = std::env::temp_dir().join(format!("corpus-curate-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let src = dir.join("docs");
    fs::create_dir_all(&src).unwrap();
    let mut files = Vec::new();
    let mut add = |stem: &str, rasters: &[Raster], codec: Codec| {
        let path = src.join(format!("{stem}.pdf"));
        fs::write(&path, scan_pdf(rasters, codec, None)).unwrap();
        let scan: Vec<u32> = (1..=rasters.len() as u32).collect();
        let (colour, c) = if codec == Codec::Dct { ("gray", "DCT") } else { ("gray", "Flate") };
        files.push((stem.to_string(), path, scan, colour, c));
    };
    let tmp = dir.join("vector.pdf");
    add("trust", &render_all(&vector_pdf(&docs::trust()), &tmp, 150.0), Codec::Flate);
    add("contract", &render_all(&vector_pdf(&docs::contract()), &tmp, 150.0), Codec::Dct);
    add("deal", &render_all(&vector_pdf(&docs::deal()), &tmp, 150.0), Codec::Flate);
    add("letter", &render_all(&vector_pdf(&docs::letter()), &tmp, 150.0), Codec::Dct);
    // A long contract: title, 26 body pages, signature page; triage reads 13 of its 28 pages.
    let mut long = docs::contract();
    let sig = long.pop().unwrap();
    while long.len() < 27 {
        long.push(long[1 + long.len() % 7].clone());
    }
    long.push(sig);
    add("long_contract", &render_all(&vector_pdf(&long), &tmp, 150.0), Codec::Dct);
    for (stem, pages) in SYNTH_DOCS {
        let rasters: Option<Vec<Raster>> = pages.iter().map(|p| synth_page(p)).collect();
        if let Some(r) = rasters {
            add(stem, &r, Codec::Flate);
        }
    }
    write_lists(&dir, &files);
    let (listed, _) = read_docs(&dir, ListFilter::default()).unwrap();
    let mut cfg = TriageConfig::new(&dir);
    cfg.cap = 13;
    let make: &(dyn Fn() -> Box<dyn Reader> + Sync) = &|| Box::new(VisionReader::new());
    triage_all(&cfg, &listed, make, &|_, _| {}).unwrap();
    Fixture { dir, files: files.into_iter().map(|f| (f.0, f.1)).collect() }
}

fn sample_of(f: &Fixture, seed: u64, target: usize) -> SampleFile {
    let cfg = SampleConfig { target_pages: target, per_stratum: 3, seed, ..SampleConfig::default() };
    build(&f.dir, &Rules::builtin(), "built-in", ListFilter::default(), &cfg, None).unwrap()
}

fn doc<'a>(s: &'a SampleFile, f: &Fixture, stem: &str) -> Option<&'a DocInfo> {
    let p = f.files.get(stem)?;
    s.docs.iter().find(|d| &d.path == p)
}

fn roles_of(d: &DocInfo, n: u32) -> Vec<String> {
    d.page_roles.iter().find(|p| p.n == n).map(|p| p.roles.clone()).unwrap_or_default()
}

#[test]
fn roles_are_found_on_the_synthetic_documents() {
    let Some(f) = fixture("roles_are_found_on_the_synthetic_documents") else { return };
    let s = sample_of(f, 1, 400);
    let trust = doc(&s, f, "trust").unwrap();
    assert_eq!(roles_of(trust, 1), ["cover"]);
    assert!(roles_of(trust, 2).contains(&"first_text".to_string()), "{:?}", trust.page_roles);
    assert!(roles_of(trust, 12).contains(&"signature".to_string()), "{:?}", trust.page_roles);
    assert!(roles_of(trust, 13).contains(&"signature".to_string()), "{:?}", trust.page_roles);
    for n in 3..=11 {
        assert!(!roles_of(trust, n).contains(&"signature".to_string()), "page {n}: {:?}", roles_of(trust, n));
    }
    let deal = doc(&s, f, "deal").unwrap();
    assert!(roles_of(deal, 8).contains(&"numbers".to_string()), "{:?}", deal.page_roles);
    assert!(roles_of(deal, 10).contains(&"signature".to_string()), "{:?}", deal.page_roles);
    assert_eq!(deal.page_roles.iter().filter(|p| p.roles.contains(&"numbers".to_string())).count(), 1);
    let contract = doc(&s, f, "contract").unwrap();
    assert_eq!(roles_of(contract, 1), ["cover"]);
    assert!(roles_of(contract, 9).contains(&"signature".to_string()));
}

#[test]
fn kinds_are_assigned_to_the_synthetic_documents() {
    let Some(f) = fixture("kinds_are_assigned_to_the_synthetic_documents") else { return };
    let s = sample_of(f, 1, 400);
    let mut expect = vec![
        ("trust", "trust"),
        ("contract", "contract_agreement"),
        ("long_contract", "contract_agreement"),
        ("deal", "corporate_deal"),
        ("letter", "letter_correspondence"),
        ("bank_a", "bank_statement"),
        ("bank_b", "bank_statement"),
        ("card", "card_statement"),
        ("utility", "utility_or_phone_bill"),
        ("phone", "utility_or_phone_bill"),
        ("w2", "tax_form"),
        ("int1099", "tax_form"),
        ("cp2000", "tax_notice_letter"),
        ("receipt_grocery", "receipt"),
        ("invoice", "invoice"),
        ("paystub", "payroll"),
        ("eob", "insurance"),
        // The synthetic "lease" page is a lease renewal letter.
        ("lease", "letter_correspondence"),
    ];
    expect.retain(|(stem, _)| f.files.contains_key(*stem));
    let got: Vec<(String, String, f64)> = expect
        .iter()
        .map(|(stem, _)| doc(&s, f, stem).map(|d| (stem.to_string(), d.kind.kind.clone(), d.kind.score)).unwrap())
        .collect();
    let wrong: Vec<_> = expect.iter().zip(&got).filter(|((_, want), (_, kind, _))| want != kind).collect();
    assert!(wrong.is_empty(), "wrong kinds: {wrong:?}");
}

#[test]
fn short_documents_are_proposed_whole_and_long_ones_by_role_with_caps() {
    let Some(f) = fixture("short_documents_are_proposed_whole_and_long_ones_by_role_with_caps") else { return };
    let s = sample_of(f, 1, 400);
    let letter = doc(&s, f, "letter").unwrap();
    assert_eq!(letter.picks.len(), 1);
    assert!(letter.picks[0].why.starts_with("whole document"));
    if let Some(cp) = doc(&s, f, "cp2000") {
        assert_eq!(cp.picks.iter().map(|p| p.n).collect::<Vec<_>>(), [1, 2, 3]);
    }
    let trust = doc(&s, f, "trust").unwrap();
    let pages: Vec<u32> = trust.picks.iter().map(|p| p.n).collect();
    assert!(pages.contains(&1) && pages.contains(&2) && pages.contains(&12) && pages.contains(&13), "{:?}", trust.picks);
    assert!(trust.picks.iter().filter(|p| p.role == "signature").count() <= 3);
    assert_eq!(trust.picks.iter().filter(|p| p.role == "body").count(), 1, "{:?}", trust.picks);
    assert!(trust.picks.len() <= 1 + 1 + 3 + 3 + 1);
    let long = doc(&s, f, "long_contract").unwrap();
    assert!(long.picks.len() < 13, "{:?}", long.picks);
    assert!(long.picks.iter().all(|p| long.page_roles.iter().any(|r| r.n == p.n)), "only triaged pages are proposed");
}

#[test]
fn sampling_collapses_near_duplicates_keeps_a_minimum_per_kind_and_is_deterministic() {
    let Some(f) = fixture("sampling_collapses_near_duplicates_keeps_a_minimum_per_kind_and_is_deterministic") else { return };
    let s = sample_of(f, 7, 400);
    if let (Some(a), Some(b), Some(c)) = (doc(&s, f, "bank_a"), doc(&s, f, "bank_b"), doc(&s, f, "bank_c")) {
        assert_eq!(a.cluster, b.cluster);
        assert_eq!(a.cluster, c.cluster);
        let proposed = [a, b, c].iter().filter(|d| d.proposed).count();
        assert_eq!(proposed, PER_CLUSTER, "near-duplicate statements: keep at most two");
    }
    for k in &s.kinds {
        let avail = s.docs.iter().filter(|d| d.kind.kind == *k).count();
        let clusters: BTreeSet<usize> = s.docs.iter().filter(|d| d.kind.kind == *k).map(|d| d.cluster).collect();
        let reachable: usize = clusters.iter().map(|c| s.docs.iter().filter(|d| d.cluster == *c).count().min(PER_CLUSTER)).sum();
        let proposed = s.docs.iter().filter(|d| d.kind.kind == *k && d.proposed).count();
        assert!(proposed >= avail.min(reachable).min(MIN_PER_KIND), "{k}: {proposed} of {avail}");
    }
    let again = sample_of(f, 7, 400);
    assert_eq!(s, again, "same seed, same sample");
    // A small target still keeps the per-kind minimum and stops adding after it.
    let small = sample_of(f, 7, 10);
    let n = small.docs.iter().filter(|d| d.proposed).count();
    assert!(n <= s.docs.iter().filter(|d| d.proposed).count());
}

#[test]
fn a_second_triage_reads_nothing_new() {
    let Some(f) = fixture("a_second_triage_reads_nothing_new") else { return };
    let (listed, _) = read_docs(&f.dir, ListFilter::default()).unwrap();
    let mut cfg = TriageConfig::new(&f.dir);
    cfg.cap = 13;
    let make: &(dyn Fn() -> Box<dyn Reader> + Sync) = &|| Box::new(Panicky);
    let st = triage_all(&cfg, &listed, make, &|_, _| {}).unwrap();
    assert_eq!(st.pages_read_now, 0);
    assert_eq!(st.docs_from_cache, listed.len());
}

/// A reader that must not be called.
struct Panicky;

impl Reader for Panicky {
    fn read(&mut self, _: &[u8]) -> Result<Vec<crate::ocr::OcrLine>, String> {
        panic!("the cache should have answered");
    }
}

#[test]
fn the_gallery_is_self_contained_and_its_selection_round_trips() {
    let Some(f) = fixture("the_gallery_is_self_contained_and_its_selection_round_trips") else { return };
    let s = sample_of(f, 1, 400);
    write(&f.dir, &s).unwrap();
    let out = f.dir.join("gallery");
    let line = write_gallery(&s, &out, 4).unwrap();
    assert!(line.ends_with("0 failed"), "{line}");
    let html = fs::read_to_string(out.join("index.html")).unwrap();
    for bad in ["http:", "https:", "//cdn", "@import", "url(", "src=\"//", "fetch(", "XMLHttpRequest"] {
        assert!(!html.contains(bad), "the gallery holds {bad}");
    }
    for d in shown(&s) {
        for (n, size) in wanted(d) {
            assert!(out.join("img").join(image_name(&d.id, n, size)).is_file(), "missing image");
        }
    }
    // What "Export selection" writes when nothing was changed: the proposed pages.
    let docs: Vec<serde_json::Value> = s
        .docs
        .iter()
        .filter(|d| d.proposed)
        .map(|d| {
            serde_json::json!({"id": d.id, "sha256": d.sha256, "path": d.path, "kind": d.kind.kind,
                "kind_corrected": if d.path == f.files["letter"] { "mail_envelope_or_flyer" } else { d.kind.kind.as_str() },
                "note": "", "pages": d.picks.iter().map(|p| serde_json::json!({"page": p.n, "role": p.role})).collect::<Vec<_>>()})
        })
        .collect();
    let sel_path = f.dir.join("selection.json");
    fs::write(&sel_path, serde_json::json!({"version": 1, "documents": docs, "dropped": [], "need_more": ["trust"]}).to_string())
        .unwrap();
    crate::apply::run_cli(&f.dir, &sel_path).unwrap();
    let tsv = fs::read_to_string(f.dir.join("selected_pages.tsv")).unwrap();
    let picks: usize = s.docs.iter().filter(|d| d.proposed).map(|d| d.picks.len()).sum();
    assert_eq!(tsv.lines().count(), 1 + picks);
    assert!(tsv.contains("\tmail_envelope_or_flyer\tletter_correspondence\t"), "corrected kind kept");
    let manifest = fs::read_to_string(f.dir.join("selected").join("manifest.tsv")).unwrap();
    assert_eq!(manifest.lines().count(), 1 + picks);
    let mut lines = manifest.lines();
    assert_eq!(lines.next(), Some(crate::apply::MANIFEST_HEADER.trim_end()));
    let method = crate::apply::MANIFEST_HEADER.trim_end().split('\t').position(|c| c == "method").unwrap();
    assert!(lines.all(|l| l.split('\t').nth(method) == Some("embedded")), "{manifest}");
}

/// Words Vision reads from a page of a PDF rendered at the gallery's zoom width, in gray or colour,
/// at the given JPEG quality.
fn zoom_words(pdf: &Path, gray: bool, quality: f64) -> BTreeSet<String> {
    let pdf = crate::cg::Pdf::open(pdf).unwrap();
    let g = pdf.geom(1).unwrap();
    let mut r = pdf.render(1, f64::from(crate::gallery::ZOOM_W) / g.w_pt, gray).unwrap();
    let bytes = r.jpeg(quality).unwrap();
    VisionReader::new()
        .read(&bytes)
        .unwrap()
        .iter()
        .flat_map(|l| l.t.split_whitespace().map(str::to_lowercase).collect::<Vec<_>>())
        .collect()
}

#[test]
fn zoom_images_keep_small_print_legible_at_the_gallery_quality() {
    use crate::gallery::{ZOOM_QUALITY_COLOUR, ZOOM_QUALITY_GRAY};
    let Some(_) = fixture("zoom_images_keep_small_print_legible_at_the_gallery_quality") else { return };
    let tmp = std::env::temp_dir().join(format!("corpus-zoom-{}", std::process::id()));
    fs::create_dir_all(&tmp).unwrap();
    // A dense synthetic statement page at 150 dpi and a text page at 300 dpi.
    let mut pages: Vec<(&str, Raster)> = Vec::new();
    if let Some(p) = synth_page("rd_bank_p1") {
        pages.push(("dense statement", p));
    }
    pages.push(("contract text", render_all(&vector_pdf(&docs::contract()[1..2]), &tmp.join("v.pdf"), 300.0).remove(0)));
    for (name, raster) in pages {
        let path = tmp.join("page.pdf");
        fs::write(&path, scan_pdf(&[raster], Codec::Flate, None)).unwrap();
        let reference = zoom_words(&path, false, 0.92);
        assert!(reference.len() > 20, "{name}: the reference reads {} words", reference.len());
        for (gray, q) in [(true, ZOOM_QUALITY_GRAY), (false, ZOOM_QUALITY_COLOUR)] {
            let got = zoom_words(&path, gray, q);
            let kept = reference.intersection(&got).count() as f64 / reference.len() as f64;
            eprintln!("zoom legibility: {name}, gray={gray}, quality {q}: {:.1}% of the reference words kept", kept * 100.0);
            assert!(kept >= 0.97, "{name}, gray={gray}, quality {q}: only {:.1}% of the words kept", kept * 100.0);
        }
    }
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn native_extraction_returns_the_embedded_pixels() {
    let tmp = std::env::temp_dir().join(format!("corpus-native-{}", std::process::id()));
    fs::create_dir_all(&tmp).unwrap();
    let pages = render_all(&vector_pdf(&docs::contract()[..2]), &tmp.join("v.pdf"), 120.0);
    // Flate gray: the PNG holds exactly the stored samples.
    let flate = tmp.join("flate.pdf");
    fs::write(&flate, scan_pdf(&pages[1..2], Codec::Flate, None)).unwrap();
    let x = extract_page(&flate, 1).unwrap();
    assert_eq!((x.method, x.detail.as_str(), x.codec.as_str()), ("embedded", "none", "Flate"));
    assert_eq!(x.raster, pages[1]);
    assert_eq!(x.dpi, [120.0, 120.0]);
    let png = png_bytes(&x.raster).unwrap();
    assert_eq!(decode_native(&png).unwrap(), pages[1], "the PNG decodes to the same pixels");
    // Colour Flate.
    let colour = Raster {
        width: pages[1].width,
        height: pages[1].height,
        gray: false,
        pixels: pages[1]
            .pixels
            .iter()
            .enumerate()
            .flat_map(|(i, v)| [*v, v.saturating_sub((i % 7) as u8), *v / 2 + 100, 255])
            .collect(),
    };
    let cf = tmp.join("colour.pdf");
    fs::write(&cf, scan_pdf(std::slice::from_ref(&colour), Codec::Flate, None)).unwrap();
    assert_eq!(extract_page(&cf, 1).unwrap().raster, colour);
    // JPEG: the decoded JPEG, at its own size.
    let mut jr = pages[0].clone();
    let jpeg = jr.jpeg(0.92).unwrap();
    let dct = tmp.join("dct.pdf");
    fs::write(&dct, scan_pdf(&pages[0..1], Codec::Dct, None)).unwrap();
    let x = extract_page(&dct, 1).unwrap();
    assert_eq!(x.method, "embedded");
    assert_eq!(x.raster, decode_native(&jpeg).unwrap());
    // A sideways scan comes out upright, turned without resampling.
    let side = tmp.join("side.pdf");
    fs::write(&side, sideways_scan_pdf(&pages[1])).unwrap();
    let x = extract_page(&side, 1).unwrap();
    assert_eq!(x.method, "embedded");
    assert_eq!(x.detail, "rot270");
    assert_eq!((x.raster.width, x.raster.height), (pages[1].height, pages[1].width));
    assert_eq!(dihedral(&x.raster, 5), pages[1], "turning it back gives the stored pixels");
    // A vector page has no page image: rendered at 300 dpi.
    let v = extract_page(&tmp.join("v.pdf"), 1).unwrap();
    assert_eq!((v.method, v.detail.as_str()), ("rendered", "no_page_image"));
    assert_eq!(v.raster.width, 2550);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn the_g4_tiff_wrapper_has_a_valid_header() {
    let t = g4_tiff(&[0u8; 10], 100, 50, false);
    assert_eq!(&t[..4], b"II*\0");
    assert_eq!(u16::from_le_bytes([t[8], t[9]]), 10);
    assert_eq!(t.len(), 8 + 2 + 10 * 12 + 4 + 10);
}

#[test]
fn triage_reads_every_planned_page_and_samples_long_documents() {
    let Some(f) = fixture("triage_reads_every_planned_page_and_samples_long_documents") else { return };
    let index = read_index(&f.dir).unwrap();
    assert_eq!(index.len(), f.files.len());
    assert!(index.iter().all(|r| r.status == "ok"), "{:?}", index.iter().map(|r| &r.status).collect::<Vec<_>>());
    let long = index.iter().find(|r| r.path == f.files["long_contract"]).unwrap();
    let c = read_cache(&f.dir, &long.sha256).unwrap();
    assert_eq!(c.planned.len(), 13);
    assert_eq!(c.sampling, "first6+last6+every16");
    assert_eq!(c.pages.len(), 13);
    let trust = index.iter().find(|r| r.path == f.files["trust"]).unwrap();
    let c = read_cache(&f.dir, &trust.sha256).unwrap();
    assert_eq!(c.pages.len(), 13);
    assert!(c.pages[0].text().contains("REVOCABLE TRUST"), "cover text not read");
}
