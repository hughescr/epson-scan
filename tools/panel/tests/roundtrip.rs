//! End to end on made-up pages: readings in a store, `panel consensus`, the
//! review page, rulings applied, and scoring. No real page, no network.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use panel::manifest::{self, Page};
use panel::reference::{self, Run};
use panel::report::READERS;
use panel::review::{self, ReviewOptions};
use panel::store::{Record, Status, Store};
use serde_json::{Value, json};

const HEADER: &str = "page_id\tdoc_id\tpng\tsha256\tpage\tpx_w\tpx_h\tdpi_x\tdpi_y\tcolour\tcodec\tmethod\tdetail\tkind\trole\troles\thandwriting\thw_score\tcapture";

fn temp(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("panel-it-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A plain white page image.
fn white_png(w: u32, h: u32) -> Vec<u8> {
    scand::imageio::RgbaImage::new(w, h, vec![255; (w * h * 4) as usize]).unwrap().into_png_scaled(w, h).unwrap()
}

/// Nine made-up readings per page with disagreements of each kind.
fn readings(page: &str) -> [String; 9] {
    let base = "Invoice 2041 dated 03/14/2024\nTotal due $1,204.00 by Friday\nSigned <hw>Ann Lee</hw> for the firm\nReference ACCT-7731 closing";
    let mut r: [String; 9] = std::array::from_fn(|_| base.to_owned());
    if page == "pa-p1" {
        {
            // Digits disputed by two families (Vision, Paddle).
            r[0] = r[0].replace("$1,204.00", "$1,204.0O");
            r[1] = r[1].replace("$1,204.00", "$1,204.0O");
            // A count difference in digits.
            r[4] = r[4].replace("2041", "20041");
            // A word read three ways.
            r[2] = r[2].replace("Friday", "Fridav");
            r[6] = r[6].replace("Friday", "Fiday");
            r[0] = r[0].replace("Friday", "Fridav");
            r[1] = r[1].replace("Friday", "Fiday");
            // A line only one reader has.
            r[7] = format!("{}\nInvented line here", r[7]);
            // Vision reads the lines in another order.
            let mut lines: Vec<&str> = base.lines().collect();
            lines.rotate_left(2);
            r[0] = lines
                .join("\n")
                .replace("<hw>", "")
                .replace("</hw>", "")
                .replace("$1,204.00", "$1,204.0O")
                .replace("Friday", "Fridav");
        }
    } else {
        r[3] = r[3].replace("closing", "c1osing");
        r[5] = r[5].replace("closing", "c1osing");
        r[8] = r[8].replace("ACCT-7731", "[?]");
    }
    r
}

fn setup(tag: &str) -> (PathBuf, Vec<Page>, Store) {
    let dir = temp(tag);
    let sel = dir.join("selected");
    std::fs::create_dir_all(&sel).unwrap();
    let png = white_png(600, 800);
    let mut man = format!("{HEADER}\n");
    for id in ["pa-p1", "pb-p1"] {
        std::fs::write(sel.join(format!("{id}.png")), &png).unwrap();
        let _ = writeln!(
            man,
            "{id}\t{}\t{id}.png\tx\t1\t600\t800\t100\t100\tgray\tPNG\tscan\t-\tinvoice\t-\t-\tannotated\t0.5\tscanner",
            &id[..2]
        );
    }
    std::fs::write(sel.join("manifest.tsv"), man).unwrap();
    let pages = manifest::load(&sel.join("manifest.tsv")).unwrap();
    let root = dir.join("panel");
    let store = Store::open(&root).unwrap();
    for p in &pages {
        for (r, text) in readings(&p.id).iter().enumerate() {
            store.write_reading(READERS[r], &p.id, text).unwrap();
            store
                .append(&Record {
                    page: p.id.clone(),
                    reader: READERS[r].into(),
                    model: "m".into(),
                    prep: String::new(),
                    requests: 1,
                    duration_ms: 1,
                    out_chars: text.len(),
                    out_words: 1,
                    status: Status::Ok,
                    error_class: None,
                    usage: None,
                })
                .unwrap();
        }
    }
    (root, pages, store)
}

fn build(root: &Path, pages: &[Page], store: &Store) -> review::Built {
    let report = reference::build(&Run { root, pages, store, upright: None, selection: None }).unwrap();
    assert!(!report.contains("Invoice") && !report.contains("ACCT"), "the report holds no page text");
    let refdir = root.join("reference");
    let lookup = review::image_lookup(&refdir, root, pages).unwrap();
    let built = review::build(&refdir, &lookup, &ReviewOptions::default()).unwrap();
    review::write(&root.join("review").join("review.html"), &built.html).unwrap();
    built
}

fn data_of(html: &str) -> Value {
    let tag = "<script id=\"data\" type=\"application/json\">";
    let start = html.find(tag).unwrap() + tag.len();
    let end = start + html[start..].find("</script>").unwrap();
    serde_json::from_str(&html[start..end]).unwrap()
}

fn mode(path: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).unwrap().permissions().mode() & 0o777
}

#[test]
fn consensus_review_rulings_and_score_round_trip() {
    let (root, pages, store) = setup("roundtrip");
    let built = build(&root, &pages, &store);
    let refdir = root.join("reference");
    assert_eq!(mode(&refdir), 0o700);
    assert_eq!(mode(&refdir.join("pa-p1.tokens.jsonl")), 0o600);
    assert_eq!(mode(&root.join("review").join("review.html")), 0o600);
    // The page asks for nothing from the network.
    assert!(built.html.contains("default-src 'none'"));
    assert!(!built.html.contains("http://") && !built.html.contains("https://") && !built.html.contains("src=\"//"));
    let data = data_of(&built.html);
    let items: Vec<&Value> = data["pages"].as_array().unwrap().iter().flat_map(|p| p["items"].as_array().unwrap()).collect();
    assert!(items.len() >= 4, "items: {}", items.len());
    // Digits first: the first page's first items are digit tokens.
    assert_eq!(items[0]["kind"], "digits");
    assert!(items.iter().any(|i| i["class"] == "count"));
    assert!(items.iter().any(|i| i["class"] == "single"));
    // No Vision geometry here, so every crop is the whole page and says so.
    assert!(items.iter().all(|i| i["where"].as_str().unwrap().contains("whole page")));
    assert_eq!(built.whole, items.len());

    // Rulings as the page exports them: choose, other, unreadable, skip.
    let ruling = |it: &Value, action: &str, choice: Option<usize>, text: Option<&str>| {
        let cands: Vec<Value> = it["cands"].as_array().unwrap().iter().map(|c| c["key"].clone()).collect();
        let mut r = json!({"item": it["id"], "page": it["id"].as_str().unwrap().split('#').next().unwrap(), "col": it["col"], "action": action, "text": text, "cands": cands});
        if let Some(k) = choice {
            r["choice"] = it["cands"][k]["key"].clone();
            r["text"] = it["cands"][k]["text"].clone();
        }
        r
    };
    let rulings = json!({"format": "panel-rulings/1", "review_id": data["review_id"], "rulings": [
        ruling(items[0], "choose", Some(0), None),
        ruling(items[1], "other", None, Some("Typed")),
        ruling(items[2], "unreadable", None, None),
        ruling(items[3], "skip", None, None),
    ]});
    let file = root.join("review").join("rulings.json");
    std::fs::write(&file, rulings.to_string()).unwrap();
    let before = reference::load_summary(&refdir).unwrap();
    let applied = review::apply_rulings(&refdir, &file).unwrap();
    assert_eq!((applied.applied, applied.skipped, applied.stale), (3, 1, 0));
    // Again: the same result (idempotent).
    assert_eq!(review::apply_rulings(&refdir, &file).unwrap(), applied);
    let page1 = items[1]["id"].as_str().unwrap().split('#').next().unwrap();
    let toks = reference::load_tokens(&refdir, page1).unwrap();
    let col1 = items[1]["col"].as_u64().unwrap() as usize;
    assert_eq!((toks[col1]["class"].as_str(), toks[col1]["text"].as_str()), (Some("ruled"), Some("Typed")));
    assert!(toks[col1]["class_before"].is_string());
    assert!(std::fs::read_to_string(refdir.join(format!("{page1}.txt"))).unwrap().contains("Typed"));
    let after = reference::load_summary(&refdir).unwrap();
    let ruled: u64 = after.iter().map(|r| r["ruled"].parse::<u64>().unwrap()).sum();
    assert_eq!(ruled, 3);
    let needing = |rows: &[std::collections::HashMap<String, String>]| -> u64 {
        rows.iter()
            .map(|r| {
                r["count"].parse::<u64>().unwrap() + r["disputed"].parse::<u64>().unwrap() + r["single"].parse::<u64>().unwrap()
            })
            .sum()
    };
    assert_eq!(needing(&before) - needing(&after), 3);
    // A ruling whose candidates no longer match is stale, not applied.
    let mut bad = rulings.clone();
    bad["rulings"][0]["cands"] = json!(["t:something else"]);
    std::fs::write(&file, bad.to_string()).unwrap();
    assert_eq!(review::apply_rulings(&refdir, &file).unwrap().stale, 1);

    // Scoring: a reader's own folder against the reference.
    let s = panel::score::score_dir(&refdir, &root.join("readings").join("haiku")).unwrap();
    assert!(s.lines().any(|l| l.starts_with("all ")));
    assert!(!s.contains("Invoice"));
    let _ = std::fs::remove_dir_all(root.parent().unwrap());
}

/// The review page's own script, in headless Google Chrome: keys choose,
/// type, mark unreadable and skip; the export is imported back unchanged; and
/// the exported rulings apply. Needs Google Chrome, so it is not in the
/// default run: `cargo test -- --ignored`.
#[test]
#[ignore = "needs Google Chrome (headless)"]
fn review_page_script_in_headless_chrome() {
    let chrome = std::env::var_os("PANEL_CHROME")
        .map_or_else(|| PathBuf::from("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"), PathBuf::from);
    assert!(chrome.is_file(), "Google Chrome not found (set PANEL_CHROME)");
    let (root, pages, store) = setup("chrome");
    build(&root, &pages, &store);
    let html = root.join("review").join("review.html");
    let profile = root.join("chrome-profile");
    let out = std::process::Command::new(&chrome)
        .args([
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--virtual-time-budget=5000",
            &format!("--user-data-dir={}", profile.display()),
            "--dump-dom",
            &format!("file://{}#selftest", html.display()),
        ])
        .output()
        .unwrap();
    let dom = String::from_utf8_lossy(&out.stdout);
    let start = dom.find("<pre id=\"selftest\"").expect("the self-test ran");
    let body = &dom[start..];
    let body = &body[body.find('>').unwrap() + 1..body.find("</pre>").unwrap()];
    let text = body.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&amp;", "&");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["roundtrip"], true, "{v}");
    assert_eq!(v["imported"], 4);
    assert_eq!(v["stale"], 0);
    let rulings = &v["export"]["rulings"];
    let actions: Vec<&str> = rulings.as_array().unwrap().iter().map(|r| r["action"].as_str().unwrap()).collect();
    assert_eq!(actions, ["choose", "unreadable", "other", "skip"]);
    assert_eq!(rulings[2]["text"], "Typed text");
    let file = root.join("review").join("rulings.json");
    std::fs::write(&file, v["export"].to_string()).unwrap();
    let applied = review::apply_rulings(&root.join("reference"), &file).unwrap();
    assert_eq!((applied.applied, applied.skipped, applied.stale), (3, 1, 0));
    let _ = std::fs::remove_dir_all(root.parent().unwrap());
}
