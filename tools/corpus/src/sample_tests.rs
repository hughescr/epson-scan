//! Tests of the sampling steps that do not need Vision: the handwriting stratum, keeping an earlier
//! proposal, and the gallery's storage key. The documents are made up in memory.

use std::path::PathBuf;

use crate::handwriting::{GRADES, NONE};
use crate::kinds::KindScore;
use crate::sample::{
    DocInfo, PageHw, PageRoles, Pick, SampleConfig, SampleFile, add_handwriting, hw_candidate_lists, keep_previous, storage_key,
};

const KINDS: [&str; 5] = ["trust", "receipt", "letter_correspondence", "handwritten_note", "tax_form"];

fn hw(n: u32, grade: &str, score: f64) -> PageHw {
    let mut s = [0.0; 3];
    if let Some(i) = GRADES.iter().position(|g| *g == grade) {
        s[i] = score;
    }
    PageHw { n, grade: grade.into(), s, graded: true, ..PageHw::default() }
}

fn doc(i: usize, kind: &str, pages: &[(&str, f64)]) -> DocInfo {
    let sha = format!("{i:064x}");
    DocInfo {
        id: sha[48..].to_string(),
        sha256: sha,
        path: PathBuf::from(format!("/synthetic/doc{i}.pdf")),
        folder_group: format!("g{}", i % 3),
        year: format!("{}", 2010 + i % 5),
        pages: pages.len() as u32,
        scan_pages: pages.len() as u32,
        sampling: "all".into(),
        kind: KindScore { kind: kind.into(), score: 10.0, ..KindScore::default() },
        stratum: "s".into(),
        capture: "scan".into(),
        colour: "gray".into(),
        cluster: i,
        page_roles: (1..=pages.len() as u32).map(|n| PageRoles { n, roles: vec!["body".into()] }).collect(),
        picks: vec![Pick { n: 1, role: "first_page".into(), why: "first page".into() }],
        hw: pages.iter().enumerate().map(|(k, (g, s))| hw(k as u32 + 1, g, *s)).collect(),
        ..DocInfo::default()
    }
}

/// Forty documents over five kinds; every fifth has handwriting of some grade.
fn corpus() -> Vec<DocInfo> {
    (0..40)
        .map(|i| {
            let kind = KINDS[i % KINDS.len()];
            let grade = match i % 10 {
                0 => GRADES[0],
                2 => GRADES[1],
                4 | 6 => GRADES[2],
                _ => NONE,
            };
            let score = 0.55 + (i as f64) / 100.0;
            let pages = [(NONE, 0.0), (grade, if grade == NONE { 0.0 } else { score }), (grade, 0.52)];
            doc(i, kind, &pages)
        })
        .collect()
}

fn proposed_picks(docs: &[DocInfo]) -> Vec<(String, Vec<u32>)> {
    docs.iter().filter(|d| d.proposed).map(|d| (d.id.clone(), d.picks.iter().map(|p| p.n).collect())).collect()
}

fn docs_with_picked(docs: &[DocInfo], grade: &str) -> usize {
    docs.iter().filter(|d| d.proposed && d.picks.iter().any(|p| d.hw.iter().any(|h| h.n == p.n && h.grade == grade))).count()
}

#[test]
fn the_stratum_reaches_the_target_for_each_grade_where_pages_exist() {
    let mut docs = corpus();
    let cfg = SampleConfig { hw_per_grade: 4, ..SampleConfig::default() };
    let added = add_handwriting(&mut docs, &cfg);
    for g in GRADES {
        let have = docs_with_picked(&docs, g);
        let a = &added[g];
        // 4 documents carry each of the two scarcer grades; the rest is short only where the corpus is.
        let exists = docs.iter().filter(|d| d.hw.iter().any(|h| h.grade == g)).count();
        assert_eq!(have, cfg.hw_per_grade.min(exists), "{g}: {a:?}");
        assert_eq!(a.short, cfg.hw_per_grade.saturating_sub(exists), "{g}: {a:?}");
    }
}

#[test]
fn the_stratum_only_adds_and_spreads_over_kinds() {
    let mut docs = corpus();
    // An earlier proposal: three documents, one page each.
    for i in [1, 3, 5] {
        docs[i].proposed = true;
    }
    let before = proposed_picks(&docs);
    let cfg = SampleConfig { hw_per_grade: 3, ..SampleConfig::default() };
    add_handwriting(&mut docs, &cfg);
    // Every previously proposed document is still proposed, and its earlier picks are still picked.
    for (id, picks) in before {
        let d = docs.iter().find(|d| d.id == id).unwrap();
        assert!(d.proposed, "{id}");
        for n in picks {
            assert!(d.picks.iter().any(|p| p.n == n), "{id} page {n}");
        }
    }
    // The first grade has documents of several kinds in the proposal.
    let kinds: std::collections::BTreeSet<&str> = docs
        .iter()
        .filter(|d| d.proposed && d.picks.iter().any(|p| d.hw.iter().any(|h| h.n == p.n && h.grade == GRADES[2])))
        .map(|d| d.kind.kind.as_str())
        .collect();
    assert!(kinds.len() >= 2, "{kinds:?}");
}

#[test]
fn the_stratum_picks_the_best_scoring_pages_first() {
    let mut docs = vec![doc(0, "trust", &[(GRADES[0], 0.6), (GRADES[0], 0.9), (GRADES[0], 0.7)])];
    let cfg = SampleConfig { hw_per_grade: 1, ..SampleConfig::default() };
    add_handwriting(&mut docs, &cfg);
    let hw_picks: Vec<u32> = docs[0].picks.iter().filter(|p| p.role == "handwriting").map(|p| p.n).collect();
    assert_eq!(hw_picks, [2, 3], "the two best pages of the grade");
    assert!(docs[0].picks.iter().any(|p| p.n == 1 && p.role == "first_page"), "the earlier pick stays");
}

#[test]
fn candidates_are_unproposed_documents_best_score_first() {
    let mut docs = corpus();
    let cfg = SampleConfig { hw_per_grade: 2, hw_candidates: 3, ..SampleConfig::default() };
    add_handwriting(&mut docs, &cfg);
    let lists = hw_candidate_lists(&mut docs, &cfg);
    for g in GRADES {
        let ids = &lists[g];
        assert!(ids.len() <= 3);
        let mut last = f64::MAX;
        for id in ids {
            let d = docs.iter().find(|d| &d.id == id).unwrap();
            assert!(!d.proposed, "{id} is a candidate, not proposed");
            let top = d.hw_pages(g)[0].score();
            assert!(top <= last, "best score first");
            last = top;
            assert!(d.picks.iter().any(|p| p.role == "handwriting"), "a page is picked to show");
        }
    }
}

#[test]
fn an_earlier_proposal_is_kept_with_its_pages_and_ids() {
    let mut old = corpus();
    for i in [2, 7, 9] {
        old[i].proposed = true;
        old[i].picks.push(Pick { n: 3, role: "body".into(), why: "kept".into() });
    }
    let prev = SampleFile { docs: old.clone(), ..SampleFile::default() };
    // The new sample has the same documents (ids unchanged) with different picks and one missing.
    let mut now: Vec<DocInfo> = old
        .iter()
        .cloned()
        .map(|mut d| {
            d.proposed = false;
            d.picks = vec![Pick { n: 1, role: "cover".into(), why: "new".into() }];
            d
        })
        .collect();
    now.remove(9);
    let gone = keep_previous(&mut now, &prev);
    assert_eq!(gone, 1, "the document that left the lists is counted");
    let kept: Vec<&DocInfo> = now.iter().filter(|d| d.proposed).collect();
    assert_eq!(kept.len(), 2);
    for d in kept {
        assert!(d.picks.iter().any(|p| p.n == 3 && p.why == "kept"), "picks come from the earlier sample");
    }
}

#[test]
fn the_storage_key_of_an_old_sample_is_the_old_gallery_key_and_stays() {
    // A sample.json written before the key existed has no `key` (nor the handwriting fields).
    let mut docs = corpus();
    docs[0].proposed = true;
    docs[1].proposed = true;
    let s = SampleFile { seed: 7, docs, ..SampleFile::default() };
    let mut json: serde_json::Value = serde_json::to_value(&s).unwrap();
    let o = json.as_object_mut().unwrap();
    for k in ["key", "hw_per_grade", "hw_candidates", "hw_added", "lost_previous"] {
        o.remove(k);
    }
    for d in o.get_mut("docs").unwrap().as_array_mut().unwrap() {
        d.as_object_mut().unwrap().remove("hw");
    }
    let old: SampleFile = serde_json::from_value(json).unwrap();
    assert_eq!(old.key, "");
    assert!(old.docs.iter().all(|d| d.hw.is_empty()));
    // The old gallery's key: a digest of the seed and the ids of the shown documents.
    let ids: String = crate::gallery::shown(&old).iter().map(|d| d.id.as_str()).collect();
    let want = crate::run::sha256_hex(format!("7:{ids}").as_bytes())[..12].to_string();
    assert_eq!(storage_key(&old), want);
    // Once the key is set, changing the shown documents does not change it.
    let mut frozen = old.clone();
    frozen.key = storage_key(&old);
    frozen.docs[5].proposed = true;
    frozen.hw_candidates.insert(GRADES[0].into(), vec![frozen.docs[6].id.clone()]);
    assert_eq!(storage_key(&frozen), want);
    // The gallery page carries it.
    assert!(crate::gallery::html(&frozen).contains(&format!("\"key\":\"{want}\"")));
}

#[test]
fn the_gallery_shows_handwriting_candidates_once() {
    let mut docs = corpus();
    docs[0].proposed = true;
    let mut s = SampleFile { docs, ..SampleFile::default() };
    let id = s.docs[1].id.clone();
    s.candidates.insert("trust".into(), vec![id.clone()]);
    s.hw_candidates.insert(GRADES[0].into(), vec![id.clone(), s.docs[2].id.clone()]);
    s.hw_candidates.insert(GRADES[1].into(), vec![id.clone()]);
    let shown = crate::gallery::shown(&s);
    assert_eq!(shown.iter().filter(|d| d.id == id).count(), 1);
    assert_eq!(shown.len(), 3);
}

/// Writes a small synthetic gallery for the browser check, when `CORPUS_SYNTH_GALLERY` names a folder.
/// Nothing is checked here; `corpus/tools` scripts open the page in a headless browser.
#[test]
fn write_the_synthetic_gallery_when_asked() {
    use crate::fixtures::{Codec, docs, render_all, scan_pdf, vector_pdf};
    let Some(out) = std::env::var_os("CORPUS_SYNTH_GALLERY").map(PathBuf::from) else { return };
    let src = out.join("src");
    std::fs::create_dir_all(&src).unwrap();
    let pages = render_all(&vector_pdf(&docs::contract()[..3]), &src.join("v.pdf"), 100.0);
    let mut docs_v = corpus();
    docs_v.truncate(9);
    let mut s = SampleFile {
        seed: 3,
        kinds: KINDS.iter().map(|k| (*k).to_string()).chain(["unknown".to_string()]).collect(),
        ..SampleFile::default()
    };
    for (i, d) in docs_v.iter_mut().enumerate() {
        let path = src.join(format!("doc{i}.pdf"));
        // A different page height makes each file, and so each id, its own.
        std::fs::write(&path, scan_pdf(&pages, Codec::Flate, Some((612.0, 792.0 + i as f64)))).unwrap();
        let sha = crate::triage::sha256_file(&path).unwrap();
        d.id = sha[..16].to_string();
        d.sha256 = sha;
        d.path = path;
        d.pages = 3;
        d.scan_pages = 3;
        d.proposed = i < 5;
        d.picks = vec![Pick { n: 1, role: "first_page".into(), why: "first page".into() }];
        d.page_roles = (1..=3).map(|n| PageRoles { n, roles: vec!["body".into()] }).collect();
    }
    s.docs = docs_v;
    let cfg = SampleConfig { hw_per_grade: 2, hw_candidates: 2, ..SampleConfig::default() };
    s.hw_added = add_handwriting(&mut s.docs, &cfg);
    s.hw_candidates = hw_candidate_lists(&mut s.docs, &cfg);
    s.candidates.insert("receipt".into(), s.docs.iter().filter(|d| !d.proposed).take(2).map(|d| d.id.clone()).collect());
    s.key = storage_key(&s);
    let line = crate::gallery::write_gallery(&s, &out, 2).unwrap();
    std::fs::write(out.join("sample.json"), serde_json::to_vec(&s).unwrap()).unwrap();
    eprintln!("{line}");
}

/// Makes `driver.html` from the synthetic gallery: `seed.js` runs before the gallery's script and
/// `check.js` after it, both from the same folder, for the browser check.
#[test]
fn write_the_browser_driver_when_asked() {
    let Some(out) = std::env::var_os("CORPUS_SYNTH_GALLERY").map(PathBuf::from) else { return };
    let (Ok(index), Ok(seed), Ok(check)) = (
        std::fs::read_to_string(out.join("index.html")),
        std::fs::read_to_string(out.join("seed.js")),
        std::fs::read_to_string(out.join("check.js")),
    ) else {
        return;
    };
    let at = index.find("<script>\n\"use strict\"").expect("the gallery script");
    let end = index.rfind("</body>").expect("the end of the page");
    let page = format!("{}<script>{seed}</script>\n{}<script>{check}</script>\n{}", &index[..at], &index[at..end], &index[end..]);
    std::fs::write(out.join("driver.html"), page).unwrap();
}

#[test]
fn apply_selection_writes_the_corrected_grades_to_the_manifest() {
    use crate::apply::{Selection, apply};
    use crate::fixtures::{Codec, docs, render_all, scan_pdf, vector_pdf};
    let dir = std::env::temp_dir().join(format!("corpus-apply-hw-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let pages = render_all(&vector_pdf(&docs::contract()[..2]), &dir.join("v.pdf"), 100.0);
    let pdf = dir.join("d.pdf");
    std::fs::write(&pdf, scan_pdf(&pages, Codec::Flate, None)).unwrap();
    let sha = crate::triage::sha256_file(&pdf).unwrap();
    let sel: Selection = serde_json::from_value(serde_json::json!({
        "version": 2,
        "documents": [{"id": &sha[..16], "sha256": sha, "path": pdf, "kind": "contract_agreement", "kind_corrected": "",
            "note": "",
            "pages": [
                {"page": 1, "role": "cover", "hw": "annotated", "hw_corrected": "none"},
                {"page": 2, "role": "body", "hw": "annotated", "hw_corrected": ""}]}],
        "hw_review": [
            {"sha256": sha, "path": pdf, "page": 1, "proposed": "annotated", "corrected": "none", "selected": true},
            {"sha256": sha, "path": pdf, "page": 2, "proposed": "none", "corrected": "filled_form", "selected": false}],
        "need_more": []
    }))
    .unwrap();
    let summary = apply(&dir, &sel).unwrap();
    assert!(summary.contains("handwriting_grades_reviewed: 2"), "{summary}");
    let manifest = std::fs::read_to_string(dir.join("selected").join("manifest.tsv")).unwrap();
    let rows: Vec<Vec<&str>> = manifest.lines().map(|l| l.split('\t').collect()).collect();
    let col = rows[0].iter().position(|c| *c == "handwriting").expect("a handwriting column");
    assert_eq!(rows[1][col], "none", "the reviewer's grade replaces the proposed one");
    assert_eq!(rows[2][col], "annotated", "no correction keeps the proposed grade");
    let pages_tsv = std::fs::read_to_string(dir.join("selected_pages.tsv")).unwrap();
    assert!(pages_tsv.contains("\tnone\tannotated\n"), "{pages_tsv}");
    let review = std::fs::read_to_string(dir.join("handwriting_review.tsv")).unwrap();
    assert_eq!(review.lines().count(), 3);
    assert!(review.contains("\tannotated\tnone\tyes"), "{review}");
    assert!(review.contains("\tnone\tfilled_form\tno"), "{review}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn approving_the_proposal_exports_every_proposed_page_with_the_grade_from_the_cache() {
    use crate::apply::{apply, from_proposal};
    use crate::fixtures::{Codec, docs, render_all, scan_pdf, vector_pdf};
    use crate::handwriting::{EVIDENCE_VERSION, HwEvidence};
    use crate::ocr::PageScan;
    use crate::triage::{CACHE_VERSION, DocCache, cache_path};
    let dir = std::env::temp_dir().join(format!("corpus-approve-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let pages = render_all(&vector_pdf(&docs::contract()[..2]), &dir.join("v.pdf"), 100.0);
    let pdf = dir.join("d.pdf");
    std::fs::write(&pdf, scan_pdf(&pages, Codec::Flate, None)).unwrap();
    let sha = crate::triage::sha256_file(&pdf).unwrap();

    // The cache grades page 1 as handwriting now; page 2 has no current evidence.
    let ev = HwEvidence { v: EVIDENCE_VERSION, cluster_n: 1, cluster_px: 100, ..HwEvidence::default() };
    let cache = DocCache {
        version: CACHE_VERSION,
        sha256: sha.clone(),
        pdf_pages: 2,
        sampling: "all".into(),
        planned: vec![1, 2],
        dpi: 150.0,
        pages: vec![
            PageScan { n: 1, w: 100, h: 100, hw: Some(ev), ..PageScan::default() },
            PageScan { n: 2, w: 100, h: 100, ..PageScan::default() },
        ],
        ..DocCache::default()
    };
    let cp = cache_path(&dir, &sha);
    std::fs::create_dir_all(cp.parent().unwrap()).unwrap();
    std::fs::write(&cp, serde_json::to_vec(&cache).unwrap()).unwrap();

    let mut proposed = doc(1, "contract_agreement", &[("annotated", 0.6), ("filled_form", 0.7)]);
    proposed.sha256 = sha.clone();
    proposed.id = sha[..16].to_string();
    proposed.path = pdf.clone();
    proposed.proposed = true;
    proposed.capture = "scanner".into();
    proposed.page_roles = vec![
        PageRoles { n: 1, roles: vec!["cover".into(), "first_text".into()] },
        PageRoles { n: 2, roles: vec!["body".into()] },
    ];
    proposed.picks = vec![
        Pick { n: 1, role: "cover".into(), why: "cover".into() },
        Pick { n: 2, role: "body".into(), why: "ordinary".into() },
    ];
    let candidate = doc(2, "receipt", &[(NONE, 0.0)]);
    let s = SampleFile { docs: vec![proposed, candidate], ..SampleFile::default() };

    let (sel, fallback) = from_proposal(&dir, &s);
    assert_eq!(sel.documents.len(), 1, "only the proposed document is approved");
    assert_eq!(sel.documents[0].pages.len(), 2);
    assert_eq!(fallback, 1, "page 2 has no current evidence in the cache");

    let summary = apply(&dir, &sel).unwrap();
    assert!(summary.contains("documents: 1"), "{summary}");
    assert!(!summary.contains("failed"), "{summary}");
    let manifest = std::fs::read_to_string(dir.join("selected").join("manifest.tsv")).unwrap();
    let rows: Vec<Vec<&str>> = manifest.lines().map(|l| l.split('\t').collect()).collect();
    assert_eq!(rows.len(), 3);
    let at = |name: &str| rows[0].iter().position(|c| *c == name).unwrap_or_else(|| panic!("no column {name}"));
    for r in &rows[1..] {
        assert_eq!(r.len(), rows[0].len());
    }
    let id = &sha[..16];
    assert_eq!(rows[1][at("page_id")], format!("{id}-p1"));
    assert_eq!(rows[1][at("doc_id")], id);
    assert_eq!(rows[1][at("png")], format!("{id}-p1.png"));
    assert_eq!(rows[1][at("page")], "1");
    assert_eq!(rows[1][at("kind")], "contract_agreement");
    assert_eq!(rows[1][at("role")], "cover");
    assert_eq!(rows[1][at("roles")], "cover+first_text");
    assert_eq!(rows[1][at("capture")], "scanner");
    assert_eq!(rows[1][at("handwriting")], "handwritten_page", "the cache's grade, not the sample file's");
    assert_eq!(rows[1][at("hw_score")], "1.000");
    assert_eq!(rows[2][at("handwriting")], "filled_form", "no current evidence keeps the sample file's grade");
    assert_eq!(rows[2][at("hw_score")], "0.700");
    for r in &rows[1..] {
        assert!(r[at("px_w")].parse::<u32>().unwrap() > 0 && r[at("px_h")].parse::<u32>().unwrap() > 0);
        assert!(r[at("dpi_x")].parse::<f64>().unwrap() > 0.0);
        assert_ne!(r[at("colour")], "");
        assert!(dir.join("selected").join(r[at("png")]).exists());
    }
    let review = std::fs::read_to_string(dir.join("handwriting_review.tsv")).unwrap();
    assert_eq!(review.lines().count(), 1, "approving reviews no grades");
    let _ = std::fs::remove_dir_all(&dir);
}
