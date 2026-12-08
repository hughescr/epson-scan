//! The everyday subset: the committed table satisfies the design rules, the assignment is deterministic and
//! stable when pages change, and an everyday image is the same image as in the full set.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use synth::docs;
use synth::everyday::{COPIES, Design, MIN_PER_PAGE, PageInfo, Pick, assign, format_table, parse_table};
use synth::page::PageFamily;
use synth::plan::{Filter, VariantType, plan_set, plan_variant};
use synth::set::{GenOptions, generate};
use synth::stage::{Kind, Severity};

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("everyday")
}

fn committed() -> (Design, Vec<Pick>) {
    Design::load(&dir()).expect("everyday data loads")
}

fn changed(prev: &[Pick], next: &[Pick]) -> usize {
    prev.iter().filter(|p| !next.contains(p)).count()
}

/// Entries per page that count toward the balance (pinned types, the EXIF ones, sit on top).
fn loads(d: &Design, picks: &[Pick]) -> BTreeMap<String, usize> {
    let mut m: BTreeMap<String, usize> = d.pages.iter().map(|p| (p.id.clone(), 0)).collect();
    for p in picks.iter().filter(|p| !d.pinned(p.ty)) {
        *m.get_mut(&p.page).expect("pick on a listed page") += 1;
    }
    m
}

/// The stress page ids as `pages/render.zsh` lists them.
fn stress_ids() -> Vec<String> {
    let script = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("pages/render.zsh")).unwrap();
    let body = script.split("ALL_PAGES=(").nth(1).expect("ALL_PAGES in render.zsh");
    body.split(')').next().unwrap().split_whitespace().map(str::to_string).collect()
}

// ---- the committed table -------------------------------------------------------------------------

#[test]
fn pages_tsv_lists_exactly_the_pages_the_generators_draw() {
    let (d, _) = committed();
    let mut expect: BTreeMap<String, String> = stress_ids().into_iter().map(|id| (id.clone(), id)).collect();
    for p in docs::all_pages() {
        expect.insert(p.id, p.doc);
    }
    let have: BTreeMap<String, String> = d.pages.iter().map(|p| (p.id.clone(), p.doc.clone())).collect();
    assert_eq!(have, expect, "pages.tsv must list every page once, with its document");
    assert_eq!(d.pages.len(), 66);
    assert_eq!(d.pages.iter().filter(|p| p.twin_of().is_some()).count(), 11, "trap twins");
}

#[test]
fn the_committed_table_satisfies_the_design() {
    let (d, picks) = committed();
    assert_eq!(d.violations(&picks), Vec::<String>::new());
    assert!(d.emphasis.is_empty(), "no harsh-only stages are listed by default");

    // 1. every non-clean type exactly twice, on two pages; size = pages + 260
    let mut by_type: BTreeMap<VariantType, Vec<&str>> = BTreeMap::new();
    for p in &picks {
        by_type.entry(p.ty).or_default().push(&p.page);
    }
    assert_eq!(by_type.len(), 130, "117 defect types, 3 turns, 2 mixed, 8 EXIF");
    assert!(by_type.values().all(|v| v.len() == COPIES && v[0] != v[1]), "every type on exactly two different pages");
    assert_eq!(picks.len(), 260);
    let sel = d.selection(&picks);
    assert_eq!(sel.len(), d.pages.len() + 260);
    assert!((300..=360).contains(&sel.len()), "about 300-360 images, got {}", sel.len());
    // EXIF types sit only on the four EXIF pages, four each, one stress and one realistic page per type, and the
    // page tags agree with the code that decides which pages have EXIF and mixed variants
    let exif: Vec<&Pick> = picks.iter().filter(|p| matches!(p.ty, VariantType::Orient(synth::plan::Orient::Exif(_)))).collect();
    assert_eq!(exif.len(), 16);
    assert!(exif.iter().all(|p| synth::orient::EXIF_PAGES.contains(&p.page.as_str())));
    for page in synth::orient::EXIF_PAGES {
        assert_eq!(exif.iter().filter(|p| p.page == *page).count(), 4, "{page}");
    }
    assert_eq!(d.tag_problems(None), Vec::<String>::new());
    for p in &d.pages {
        assert_eq!(sel.iter().filter(|s| s.page == p.id && s.ty == VariantType::Clean).count(), 1, "{} clean once", p.id);
    }

    // 2. per-page counts, documents, twins
    let l = loads(&d, &picks);
    let (lo, hi) = (*l.values().min().unwrap(), *l.values().max().unwrap());
    assert!(lo >= MIN_PER_PAGE && hi - lo <= 1, "per-page counts {lo}..{hi}");
    for (t, pages) in &by_type {
        let (a, b) = (d.page(pages[0]).unwrap(), d.page(pages[1]).unwrap());
        assert_ne!(a.doc, b.doc, "{}: two pages of one document", t.key());
        assert!(a.twin_of().as_deref() != Some(&b.id) && b.twin_of().as_deref() != Some(&a.id), "{}: base and twin", t.key());
    }
    let s = d.summary(&picks);
    assert!(s.twin_variants >= 3 * s.twin_pages, "trap twins get at least the minimum share: {s:?}");
    assert!(s.twin_variants >= 40, "trap twins get about their fair share (40.7 of 244 balanced entries): {s:?}");
    // stress pages are 19 of 66; every stress entry sits on a different type, so each is paired with a realistic page
    let stress_entries = picks.iter().filter(|p| !docs::is_realistic(&p.page)).count();
    assert_eq!(s.cross_family_types, stress_entries, "no type has two stress pages");
}

#[test]
fn suitability_follows_the_tags() {
    let (d, picks) = committed();
    let tags = |page: &str| &d.page(page).unwrap().tags;
    for p in &picks {
        let t = tags(&p.page);
        match p.ty {
            VariantType::Single(Kind::ThermalFade, _) => assert!(t.contains("receipt"), "{} on {}", p.ty.key(), p.page),
            VariantType::Single(Kind::DotMatrix, _) => assert!(t.contains("listing"), "{} on {}", p.ty.key(), p.page),
            VariantType::Single(Kind::PunchHoles | Kind::Staples, _) => {
                assert!(!t.contains("receipt"), "{} on {}", p.ty.key(), p.page)
            }
            VariantType::Mix(_) if p.ty.label() == "thermal_receipt" => assert!(t.contains("receipt"), "{}", p.page),
            VariantType::Mix(_) if p.ty.label() == "dot_matrix_listing" => assert!(t.contains("listing"), "{}", p.page),
            _ => {}
        }
    }
    for k in [Kind::ResampleDpi, Kind::JpegQuality, Kind::Defocus, Kind::BrokenStrokes, Kind::ColourMode] {
        for s in Severity::ALL {
            let t = VariantType::Single(k, s);
            let n = picks.iter().filter(|p| p.ty == t && tags(&p.page).contains("small_print")).count();
            assert!(n >= 1, "{} has no small-print page", t.key());
        }
    }
}

#[test]
fn the_committed_table_is_what_update_makes_of_it() {
    let (d, picks) = committed();
    assert_eq!(assign::update(&d, &picks).unwrap(), picks, "updating a valid table changes nothing");
    assert_eq!(assign::update(&d, &[]).unwrap(), assign::update(&d, &[]).unwrap(), "from nothing: deterministic");
    let text = format_table(d.seed, &picks);
    assert_eq!(parse_table(&text).unwrap(), (d.seed, picks.clone()));
    assert_eq!(fs::read_to_string(dir().join("table.tsv")).unwrap(), text, "table.tsv is in canonical form");
    let mut other = d.clone();
    other.seed += 1;
    assert_ne!(assign::update(&other, &[]).unwrap(), picks, "the seed matters");
}

// ---- stability ---------------------------------------------------------------------------------------

/// Adding or removing one page moves at most this many existing entries, for every case below.
/// An added page must take `floor(244 / 67) = 3` entries (the even share of the 244 entries that count toward
/// the balance; the 16 EXIF entries sit on top), each moved from a page above the
/// share: 3 moves, measured for every case below. A removed page's own 3 or 4 entries are refilled on the
/// least-loaded suitable pages; at most 2 other entries move (measured: 0, and 1 when a rule blocked a refill).
const MOVES_ADD: usize = 3;
const MOVES_REMOVE: usize = 2;

fn with_page(d: &Design, info: PageInfo) -> Design {
    let mut n = d.clone();
    n.pages.push(info);
    n.pages.sort_by(|a, b| a.id.cmp(&b.id));
    n
}

#[test]
fn adding_a_page_moves_few_entries() {
    let (d, picks) = committed();
    let cases = [
        PageInfo::new("rd_zz_new", "zz_new", &["small_print"]),
        PageInfo::new("rd_zz_new", "zz_new", &[]),
        PageInfo::new("zz_stress", "zz_stress", &["small_print", "listing"]),
        PageInfo::new("rd_hoa_trap", "hoa", &[]),
        PageInfo::new("rd_zz_receipt", "zz_receipt", &["receipt", "small_print"]),
        PageInfo::new("rd_zz_listing", "zz_listing", &["listing"]),
    ];
    for info in cases {
        let name = format!("{} {:?}", info.id, info.tags);
        let n = with_page(&d, info);
        let next = assign::update(&n, &picks).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(n.violations(&next), Vec::<String>::new(), "{name}");
        let moved = changed(&picks, &next);
        println!("add {name}: {moved} entries moved");
        assert!(moved <= MOVES_ADD, "{name}: {moved} entries moved, at most {MOVES_ADD} allowed");
        assert_eq!(loads(&n, &next).values().filter(|&&x| x >= 3).count(), 67);
    }
}

#[test]
fn removing_a_page_moves_few_entries() {
    let (d, picks) = committed();
    for gone in ["rd_hoa", "page_table", "rd_grocery_trap", "receipt_narrow", "rd_cp2000_p2"] {
        let mut n = d.clone();
        n.pages.retain(|p| p.id != gone);
        let next = assign::update(&n, &picks).unwrap_or_else(|e| panic!("{gone}: {e}"));
        assert_eq!(n.violations(&next), Vec::<String>::new(), "{gone}");
        let moved = changed(&picks, &next) - picks.iter().filter(|p| p.page == gone).count();
        println!("remove {gone}: {moved} other entries moved");
        assert!(moved <= MOVES_REMOVE, "{gone}: {moved} other entries moved");
    }
}

// ---- harsh-only emphasis --------------------------------------------------------------------------

#[test]
fn harsh_only_stages_trade_mild_and_typical_for_extra_harsh() {
    let (mut d, picks) = committed();
    d.emphasis = [Kind::Defocus, Kind::Fade].into_iter().collect();
    let next = assign::update(&d, &picks).unwrap();
    assert_eq!(d.violations(&next), Vec::<String>::new());
    assert_eq!(next.len(), 260, "the subset keeps its size");
    for k in [Kind::Defocus, Kind::Fade] {
        let on = |s| next.iter().filter(move |p| p.ty == VariantType::Single(k, s)).collect::<Vec<_>>();
        assert!(on(Severity::Mild).is_empty() && on(Severity::Typical).is_empty(), "{}: mild and typical are gone", k.name());
        let harsh = on(Severity::Harsh);
        assert_eq!(harsh.len(), 6, "{}: harsh on six pages", k.name());
        let docs: BTreeSet<&str> = harsh.iter().map(|p| d.page(&p.page).unwrap().doc.as_str()).collect();
        assert_eq!(docs.len(), 6, "{}: six documents", k.name());
    }
    let others = next.iter().filter(|p| !matches!(p.ty, VariantType::Single(Kind::Defocus | Kind::Fade, _))).count();
    assert_eq!(others, 260 - 12);
    let kept = changed(&picks, &next);
    println!("emphasis on defocus and fade: {kept} entries changed");
    // Every entry of the four dropped types (8) is freed and 8 harsh entries are added; balancing may move a few more.
    assert!(kept <= 16, "{kept} entries changed");
}

#[test]
fn emphasis_file_parses_and_rejects_unknown_stages() {
    assert!(synth::everyday::parse_emphasis("# nothing\n").unwrap().is_empty());
    let e = synth::everyday::parse_emphasis("# c\ndefocus\n\nresample_dpi\n").unwrap();
    assert_eq!(e, [Kind::Defocus, Kind::ResampleDpi].into_iter().collect());
    assert!(synth::everyday::parse_emphasis("blur\n").is_err());
    assert_eq!(fs::read_to_string(dir().join("emphasis.txt")).unwrap().lines().filter(|l| !l.starts_with('#')).count(), 0);
}

// ---- the subset is a selection of the full set -------------------------------------------------------

#[test]
fn everyday_ids_and_plans_are_those_of_the_full_set() {
    let (d, picks) = committed();
    let ids: Vec<String> = d.pages.iter().map(|p| p.id.clone()).collect();
    // every page has 118 defect variants, 3 turns and 2 mixed ones (taking every page to have a block), and the
    // four EXIF pages 8 more
    let full = plan_set(&ids, 20_241_207, &Filter::default(), &|_| true);
    assert_eq!(full.len(), 66 * (118 + 5) + 4 * 8);
    let by_id: BTreeMap<&str, &synth::plan::VariantPlan> = full.iter().map(|p| (p.id.as_str(), p)).collect();
    for pick in d.selection(&picks) {
        let one = plan_variant(&pick.page, pick.ty, 20_241_207);
        let all = by_id[one.id.as_str()];
        assert_eq!((one.seed, one.bg, &one.label, one.severity), (all.seed, all.bg, &all.label, all.severity), "{}", one.id);
        let spec = |p: &synth::plan::VariantPlan| p.stages.iter().map(|s| s.to_json().to_string()).collect::<Vec<_>>();
        assert_eq!(spec(&one), spec(all), "{}", one.id);
    }
}

fn write_clean_page(dir: &Path, id: &str, seed: usize) {
    let (w, h) = (1000usize, 1300usize);
    let mut rgb = vec![[251u8, 250, 245]; w * h];
    let (mut truth, mut boxes) = (String::new(), String::new());
    for i in 0..9usize {
        let y0 = 200 + i * 90 + seed % 7;
        // bars in the left third of the page: the right side is free paper, so blocks can be turned in place
        let x1 = 300 + (i * 37) % 80;
        for y in y0..y0 + 26 {
            for x in 100..x1 {
                if (x / 3 + y / 9) % 4 != 0 {
                    rgb[y * w + x] = [22, 22, 26];
                }
            }
        }
        truth.push_str(&format!("Line {i} total 1,108.442 ref {id}\n"));
        boxes.push_str(&format!("{i}\t100\t{y0}\t{x1}\t{}\n", y0 + 26));
    }
    let file = fs::File::create(dir.join(format!("{id}.png"))).unwrap();
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(&rgb.concat()).unwrap();
    fs::write(dir.join(format!("{id}.txt")), truth).unwrap();
    fs::write(dir.join(format!("{id}.boxes.tsv")), boxes).unwrap();
}

fn files_under(root: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.insert(p.strip_prefix(root).unwrap().display().to_string(), fs::read(&p).unwrap());
            }
        }
    }
    out
}

#[test]
fn everyday_images_are_byte_identical_to_the_full_set_and_score_by_subset() {
    let tmp = std::env::temp_dir().join(format!("synth-everyday-test-{}", std::process::id()));
    let (clean, ev, full_out, ev_out, readings) =
        (tmp.join("clean"), tmp.join("everyday"), tmp.join("full"), tmp.join("ev"), tmp.join("readings"));
    for d in [&clean, &ev, &readings] {
        fs::create_dir_all(d).unwrap();
    }
    // Three tiny pages, two of them receipts: enough to exercise `needs`, distinct documents and a realistic id.
    // They carry the ids of EXIF pages (the EXIF variants exist only there) and have a free block each.
    let ids = ["page_dense", "page_table", "rd_grocery"];
    for (i, id) in ids.iter().enumerate() {
        write_clean_page(&clean, id, i);
    }
    fs::write(
        ev.join("pages.tsv"),
        "page_dense\tpage_dense\treceipt,block,exif\npage_table\tpage_table\treceipt,block,exif\nrd_grocery\tgrocery\tblock,exif\n",
    )
    .unwrap();
    let exif_rules: String = (1..=8).map(|t| format!("exif{t}\texif\t-\t-\tpinned\n")).collect();
    fs::write(
        ev.join("stages.tsv"),
        format!(
            "thermal_fade\treceipt\t-\t-\nmix:thermal_receipt\treceipt\t-\t-\nmixed90\tblock\t-\t-\nmixed270\tblock\t-\t-\n{exif_rules}"
        ),
    )
    .unwrap();
    fs::write(ev.join("emphasis.txt"), "").unwrap();
    let (d, _) = Design::load(&ev).unwrap();
    let table = assign::update(&d, &[]).unwrap();
    fs::write(ev.join("table.tsv"), format_table(d.seed, &table)).unwrap();
    // 117 defect types, 3 turns, 2 mixed and 8 EXIF types, two pages each
    assert_eq!(table.len(), 260);

    let seed = 20_241_207;
    let opts = |out: &Path, picks| GenOptions {
        clean_dir: clean.clone(),
        out_dir: out.to_path_buf(),
        seed,
        jobs: 4,
        pages: None,
        family: PageFamily::All,
        filter: Filter::default(),
        picks,
    };
    let full = generate(&opts(&full_out, None)).unwrap();
    // per page 118 defect variants, 3 turns and 2 mixed; 8 EXIF variants on each of these EXIF pages
    assert_eq!(full.variants, 3 * (118 + 5 + 8));
    // the command line path for the subset
    let exe = env!("CARGO_BIN_EXE_synth");
    let run = |args: &[&str]| {
        let o = Command::new(exe).args(args).output().unwrap();
        assert!(o.status.success(), "{args:?}: {}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8(o.stdout).unwrap()
    };
    let (evs, cs, os) = (ev.to_str().unwrap(), clean.to_str().unwrap(), ev_out.to_str().unwrap());
    run(&["generate", "--set", "everyday", "--everyday", evs, "--clean", cs, "--out", os, "--jobs", "4"]);
    // manifests name their truth as `clean/<page>.txt` inside the set directory
    for out in [&full_out, &ev_out] {
        fs::create_dir_all(out.join("clean")).unwrap();
        for id in ids {
            fs::copy(clean.join(format!("{id}.txt")), out.join(format!("clean/{id}.txt"))).unwrap();
        }
    }
    let (a, b) = (files_under(&full_out), files_under(&ev_out));
    let images: Vec<&String> = b.keys().filter(|k| k.starts_with("variants/") && !k.ends_with(".json")).collect();
    assert_eq!(b.keys().filter(|k| k.starts_with("variants/") && k.ends_with(".json")).count(), images.len());
    assert_eq!(images.len(), 3 + 260, "everyday size");
    for (name, bytes) in b.iter().filter(|(k, _)| k.starts_with("variants/")) {
        assert!(a.get(name).is_some_and(|x| x == bytes), "{name} differs from the full set");
    }
    assert!(b.contains_key("index.json"));

    // plan lists every entry once, with a reason
    let plan = run(&["plan", "--set", "everyday", "--everyday", evs]);
    assert_eq!(plan.lines().count(), 1 + 3 + 260);
    assert!(plan.lines().skip(1).all(|l| l.split('\t').count() == 5 && !l.ends_with('\t')));

    // score: readings equal to the truth for every variant of the full set; --subset keeps only the everyday ones
    let truth: BTreeMap<&str, String> =
        ids.iter().map(|id| (*id, fs::read_to_string(clean.join(format!("{id}.txt"))).unwrap())).collect();
    for name in a.keys().filter(|k| k.ends_with(".json") && k.starts_with("variants/")) {
        let id = name.rsplit('/').next().unwrap().trim_end_matches(".json");
        fs::write(readings.join(format!("{id}.txt")), &truth[id.split("__").next().unwrap()]).unwrap();
    }
    let rows = |args: &[&str]| run(args).lines().filter(|l| l.contains("__") && l.split('\t').count() > 10).count();
    let (fo, rd) = (full_out.to_str().unwrap(), readings.to_str().unwrap());
    assert_eq!(rows(&["score", "--set", fo, "--readings", rd]), 3 * (118 + 5 + 8));
    assert_eq!(rows(&["score", "--set", fo, "--readings", rd, "--subset", "everyday", "--everyday", evs]), 3 + 260);
    assert_eq!(rows(&["score", "--set", os, "--readings", rd, "--subset", "everyday", "--everyday", evs]), 3 + 260);
    fs::remove_dir_all(&tmp).ok();
}
