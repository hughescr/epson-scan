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
        // Hostile text from one reader: it must stay text on the review page.
        r[6] = format!("{}\n{HOSTILE}", r[6]);
    }
    r
}

/// Text that would end the page's data block or start markup if it were not
/// escaped.
const HOSTILE: &str = "</script><script>window.PWNED=1</script><!--\u{2028}x\u{2029}&amp;";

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
                    image_sha256: None,
                    ts: 0,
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
    let geo = review::geometry_lookup(&refdir, root, pages).unwrap();
    let built = review::build(&refdir, &lookup, &geo, &ReviewOptions::default()).unwrap();
    review::write(&root.join("review").join("review.html"), &built).unwrap();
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
    // The page asks for nothing from the network, runs only its own script.
    assert!(built.html.contains("default-src 'none'"));
    assert!(built.html.contains("script-src 'sha256-") && !built.html.contains("unsafe-inline"));
    assert!(!built.html.contains("http://") && !built.html.contains("https://") && !built.html.contains("src=\"//"));
    // Hostile page text stays inside the data block, as data.
    assert_eq!(built.html.matches("</script>").count(), 2);
    assert!(!built.html.contains('\u{2028}'));
    let data = data_of(&built.html);
    assert!(data.to_string().contains("window.PWNED=1"));
    let generation = reference::load_generation(&refdir).unwrap();
    assert_eq!(data["generation"], generation.as_str());
    let items: Vec<&Value> = data["items"].as_array().unwrap().iter().collect();
    assert!(items.len() >= 4, "items: {}", items.len());
    // In the draw's order (all items here cannot be located, one queue
    // group): dispute buckets first (digits first), then the audit of the
    // truth tokens, then single readers.
    assert_eq!(items[0]["kind"], "digits");
    let keys: Vec<&str> = items.iter().map(|i| i["bucket_key"].as_str().unwrap()).collect();
    assert_eq!(keys[..3], ["counts", "amount_digits", "words"]);
    assert!(items[3]["audit"] == true && items.last().unwrap()["bucket_key"] == "single", "{keys:?}");
    assert!(items.iter().any(|i| i["audit"] == true && i["bucket_key"] == "audit_settled_words"));
    // The frame: every drawn item is on the page, and the frame hashes to
    // the review id; it is also written next to the page.
    let frame = built.frame.clone().unwrap();
    assert_eq!(data["review_id"], frame.review_id().as_str());
    assert_eq!(frame.buckets.iter().map(|b| b.drawn.len()).sum::<usize>(), items.len());
    assert_eq!(mode(&root.join("review").join("frame.json")), 0o600);
    assert!(items.iter().any(|i| i["class"] == "count"));
    assert!(items.iter().any(|i| i["class"] == "single"));
    let order: Vec<usize> = items
        .iter()
        .map(|i| review::Bucket::ALL.iter().position(|b| b.label() == i["bucket"].as_str().unwrap()).unwrap())
        .collect();
    assert!(order.windows(2).all(|w| w[0] <= w[1]));
    // Every bucket says how many items exist and how many are shown.
    let buckets = data["workload"]["buckets"].as_array().unwrap();
    assert_eq!(buckets.len(), review::Bucket::ALL.len());
    let shown: u64 = buckets.iter().map(|b| b["shown"].as_u64().unwrap()).sum();
    assert_eq!(shown as usize, items.len());
    // No Vision geometry here, so every crop is the whole page and says so;
    // all are in the last queue group, so the draw's order stands.
    assert!(items.iter().all(|i| i["where"].as_str().unwrap().contains("whole page") && i["rank"] == 4));
    assert_eq!(built.classes.get(&review::locate::Class::Whole), Some(&items.len()));

    // Rulings as the page exports them: choose, other, unreadable, skip.
    let ruling = |it: &Value, action: &str, choice: Option<usize>, text: Option<&str>| {
        let cands: Vec<Value> = it["cands"].as_array().unwrap().iter().map(|c| c["key"].clone()).collect();
        let mut r = json!({"page": it["page"], "sig": it["sig"], "sig_n": it["sig_n"], "action": action, "cands": cands});
        if let Some(k) = choice {
            r["choice"] = it["cands"][k]["key"].clone();
        }
        if let Some(t) = text {
            r["text"] = json!(t);
        }
        r
    };
    let rulings = json!({"format": review::FORMAT, "generation": generation, "review_id": frame.review_id(),
        "frame": frame.to_json(), "rulings": [
        ruling(items[0], "choose", Some(0), None),
        ruling(items[1], "other", None, Some("Typed")),
        ruling(items[2], "unreadable", None, None),
        ruling(items[3], "skip", None, None),
    ]});
    let file = root.join("review").join("rulings.json");
    std::fs::write(&file, rulings.to_string()).unwrap();
    // Estimates read the frame back: four drawn items ruled, one skipped.
    let est = review::estimate(&refdir, &file).unwrap();
    let answered: usize = est.buckets.values().map(review::BucketEstimate::answered).sum();
    let skipped: usize = est.buckets.values().map(|b| b.skipped).sum();
    let untouched: usize = est.buckets.values().map(|b| b.untouched).sum();
    assert_eq!((answered, skipped, untouched), (3, 1, items.len() - 4));
    assert!(est.table().contains("wrong truth tokens in the whole reference"));
    let before = reference::load_summary(&refdir).unwrap();
    let applied = review::apply_rulings(&refdir, &file).unwrap();
    assert_eq!((applied.applied, applied.skipped, applied.stale), (3, 1, 0));
    // Again: nothing changes and nothing is written.
    let summary_bytes = std::fs::read(refdir.join("summary.tsv")).unwrap();
    let again = review::apply_rulings(&refdir, &file).unwrap();
    assert_eq!((again.applied, again.unchanged, again.skipped, again.pages), (0, 3, 1, 0));
    assert_eq!(std::fs::read(refdir.join("summary.tsv")).unwrap(), summary_bytes);
    let page1 = items[1]["page"].as_str().unwrap();
    let toks = reference::load_tokens(&refdir, page1).unwrap();
    let t1 = toks.iter().find(|t| t["sig"] == items[1]["sig"]).unwrap();
    assert_eq!((t1["class"].as_str(), t1["text"].as_str()), (Some("ruled"), Some("Typed")));
    assert!(t1["class_before"].is_string());
    assert!(std::fs::read_to_string(refdir.join(format!("{page1}.txt"))).unwrap().contains("Typed"));
    let after = reference::load_summary(&refdir).unwrap();
    let ruled: u64 = after.iter().map(|r| r["ruled"].parse::<u64>().unwrap()).sum();
    assert_eq!(ruled, 3);
    let needing = |rows: &[std::collections::HashMap<String, String>]| -> u64 {
        rows.iter()
            .map(|r| ["count", "disputed", "boundary", "single"].iter().map(|c| r[*c].parse::<u64>().unwrap()).sum::<u64>())
            .sum()
    };
    assert_eq!(needing(&before) - needing(&after), 3);
    // A ruling whose candidates no longer match is stale, not applied.
    let mut bad = rulings.clone();
    bad["rulings"][0]["cands"] = json!(["t:something else"]);
    bad["rulings"][0]["choice"] = json!("t:something else");
    std::fs::write(&file, bad.to_string()).unwrap();
    assert_eq!(review::apply_rulings(&refdir, &file).unwrap().stale, 1);
    // The old format is refused, whole.
    std::fs::write(&file, json!({"format": "panel-rulings/2", "rulings": []}).to_string()).unwrap();
    assert!(review::apply_rulings(&refdir, &file).is_err());

    // A rebuild from other readings: a new generation, and the old rulings
    // either bind to the same unique occurrence or are stale.
    store.write_reading(READERS[2], "pb-p1", "Invoice 2041 dated 03/14/2024 extra").unwrap();
    build(&root, &pages, &store);
    let regenerated = reference::load_generation(&refdir).unwrap();
    assert_ne!(regenerated, generation);
    std::fs::write(&file, rulings.to_string()).unwrap();
    let rebound = review::apply_rulings(&refdir, &file).unwrap();
    assert_eq!(rebound.applied + rebound.stale + rebound.unchanged, 3);
    assert_eq!(rebound.rebound, rebound.applied);

    // Scoring: a reader's own folder against the reference.
    let s = panel::score::score_dir(&refdir, &root.join("readings").join("haiku"), None).unwrap();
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
    let built = build(&root, &pages, &store);
    let html = root.join("review").join("review.html");
    let v = run_selftest(&chrome, &html, &root.join("chrome-profile"), "selftest");
    let n = built.items;
    assert_eq!(v["roundtrip"], true, "{v}");
    // Four disputes, two audit items, one more in the wrong place, and one
    // that cannot be located dismissed with d (here every item is so).
    assert_eq!(v["imported"], 8, "{v}");
    assert!(n >= 8, "items: {n}");
    assert_eq!(v["stale"], 0);
    // Progress was saved, and "clear progress" removed it.
    assert_eq!((&v["saved"], &v["afterClear"]), (&json!(true), &json!(true)), "{v}");
    // The hostile text is on the page as text: no script was added or run.
    assert_eq!(v["scripts"], 2, "{v}");
    assert_eq!(v["pwned"], false, "{v}");
    assert!(v["hostile"].as_u64().unwrap() >= 1, "{v}");
    // The page splits a whole value as the Rust code does.
    let cases = [
        ("12/15/16", vec!["12/", "15/16"]),
        ("12 / 15/16", vec!["12/", "15/16"]),
        ("12/15/17", vec!["12/", "15/16"]),
        ("$1,204.00", vec!["$", "1,204.00"]),
        ("AB-1234", vec!["AB-", "12", "34"]),
        ("ABX1234", vec!["AB-", "1234"]),
        ("", vec!["a", "b"]),
        ("x", vec!["abc", "def"]),
        ("Zürich 8001", vec!["Zür", "ich8001"]),
        ("a\u{A0}b", vec!["a", "b"]),
        ("a\u{FEFF}b", vec!["a", "b"]),
        ("a\u{85}b", vec!["a", "b"]),
        ("𝟙𝟚", vec!["𝟙", "𝟚"]),
    ];
    let rust: Vec<Vec<String>> =
        cases.iter().map(|(w, p)| review::fragment::split(w, &p.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>())).collect();
    assert_eq!(v["splits"], json!(rust), "{v}");
    let parts = ["12/".to_owned(), "15/16".to_owned()];
    let acts = [
        ("12/15/16", 0, vec!["t:12/", "t:12/15/16"], "t:12/"),
        ("18/15/16", 0, vec!["t:12/", "t:12/15/16"], "t:12/"),
        ("12/", 1, vec!["nothing", "t:15/16"], "t:15/16"),
        ("12/", 1, vec!["t:15/16"], "t:15/16"),
        ("12/ 15/17", 1, vec!["nothing", "t:15/16", "t:15/17"], "t:15/16"),
        ("12/[?]", 1, vec!["unreadable", "t:15/16"], "t:15/16"),
        ("[?] 15/16", 0, vec!["unreadable", "t:12/"], "t:12/"),
        ("[?]", 1, vec!["nothing", "t:15/16"], "t:15/16"),
        ("12/\u{FEFF}15/16", 0, vec!["t:12/", "t:12/\u{FEFF}"], "t:12/"),
    ];
    for (k, (w, at, keys, win)) in acts.iter().enumerate() {
        let keys: Vec<String> = keys.iter().map(|s| (*s).to_owned()).collect();
        let a = review::fragment::whole_action(w, &parts, *at, &keys, win);
        let mut want = match a {
            review::Action::Choose(c) => json!({"action": "choose", "choice": c}),
            review::Action::Other(t) => json!({"action": "other", "text": t}),
            review::Action::Absent => json!({"action": "absent"}),
            review::Action::Unreadable => json!({"action": "unreadable"}),
            other => panic!("{other:?}"),
        };
        want["whole"] = json!(review::fragment::norm(w));
        assert_eq!(v["acts"][k], want, "{k}: {v}");
    }
    assert_eq!(v["frag"]["mismatches"], 0, "{v}");
    // An item asked again: open with an imported scheme-1 answer; answered
    // twice, the earlier answer is superseded once, and survives an import.
    assert_eq!(
        v["supersede"],
        json!({"openBefore": true, "openAfter": false, "superseded": ["absent"], "current": ["skip"], "scheme": [3],
               "reimported": 1, "reexported": 1}),
        "{v}"
    );
    // Items with no reliable location are set aside by default, with the
    // items' locations made so for the test (even ones located, odd ones
    // class 4): out of the queue and the counts, never given a ruling; the
    // box brings them back; a ruling made then stays when they are set
    // aside again; the choice is stored with the progress.
    let odd = n / 2;
    let even = n - odd;
    let a = &v["aside"];
    assert_eq!((&a["off"]["aside"], &a["off"]["queued"], &a["off"]["counted"]), (&json!(odd), &json!(even), &json!(even)), "{v}");
    assert_eq!((&a["off"]["done"], &a["off"]["rulings"], &a["off"]["first"]), (&json!(0), &json!(0), &json!(0)), "{v}");
    assert_eq!(a["off"]["header"], format!("0 of {even} done · {odd} set aside"), "{v}");
    assert!(a["off"]["summary"].as_str().unwrap().starts_with(&format!("{even} items on ")), "{v}");
    assert_eq!(a["off"]["line"], format!("set aside: {odd} with no reliable location."), "{v}");
    // Next and previous skip the set-aside items and stop at either end.
    assert_eq!(
        (&a["nextFromFirst"], &a["nextAgain"], &a["previous"], &a["previousFromFirst"]),
        (&json!(2), &json!(4), &json!(2), &json!(0)),
        "{v}"
    );
    assert_eq!(a["n"], 2, "{v}");
    let last = if n % 2 == 1 { n - 1 } else { n - 2 };
    assert_eq!(a["pastEnd"], json!([last, last]), "{v}");
    assert_eq!(a["box"], json!({"present": true, "checked": false}), "{v}");
    assert_eq!(
        (&a["on"]["aside"], &a["on"]["queued"], &a["on"]["counted"], &a["on"]["rulings"]),
        (&json!(0), &json!(n), &json!(n), &json!(0)),
        "{v}"
    );
    assert_eq!(a["on"]["header"], format!("0 of {n} done"), "{v}");
    assert_eq!(a["on"]["line"], format!("no reliable location: {odd} in the queue."), "{v}");
    assert_eq!((&a["on"]["stored"], &a["nextFromFirstOn"]), (&json!(true), &json!(1)), "{v}");
    assert_eq!(
        (&a["ruled"]["aside"], &a["ruled"]["queued"], &a["ruled"]["done"], &a["ruled"]["rulings"], &a["ruled"]["ruling"]),
        (&json!(odd - 1), &json!(even), &json!(1), &json!(1), &json!("wrong_place")),
        "{v}"
    );
    assert_eq!(a["ruled"]["line"], format!("set aside: {} with no reliable location.", odd - 1), "{v}");
    assert_eq!((&a["savedBefore"], &a["reload"], &a["legacy"]), (&json!(false), &json!(true), &json!(false)), "{v}");
    let rulings = &v["export"]["rulings"];
    let actions: Vec<&str> = rulings.as_array().unwrap().iter().map(|r| r["action"].as_str().unwrap()).collect();
    // Disputes: choose, unreadable, other, skip; the audit: correct (the
    // winner chosen), then not there; and one item's crop in the wrong
    // place (the first item left, wherever it is).
    let rest: Vec<&str> = actions.iter().copied().filter(|a| *a != "wrong_place").collect();
    assert_eq!(rest, ["choose", "unreadable", "other", "skip", "choose", "absent"]);
    assert_eq!(actions.iter().filter(|a| **a == "wrong_place").count(), 2);
    assert_eq!(rulings.as_array().unwrap().iter().find(|r| r["action"] == "other").unwrap()["text"], "Typed text");
    assert!(v["export"]["frame"].is_object() && v["export"]["review_id"].is_string());
    assert!(rulings.as_array().unwrap().iter().all(|r| r["bucket"].is_string()));
    let file = root.join("review").join("rulings.json");
    std::fs::write(&file, v["export"].to_string()).unwrap();
    let refdir = root.join("reference");
    let est = review::estimate(&refdir, &file).unwrap();
    let audit: Vec<&review::BucketEstimate> = est.buckets.iter().filter(|(b, _)| b.is_audit()).map(|(_, e)| e).collect();
    assert_eq!(audit.iter().map(|e| (e.right, e.wrong)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1)), (1, 1));
    let place: usize = est.buckets.values().map(|e| e.wrong_place).sum();
    assert_eq!(place, 2);

    // The page built again with these rulings (`panel review --rulings`), in
    // a fresh browser: they open as done, and its export is the same rulings.
    let prior = review::read_prior(&refdir, &file).unwrap();
    let lookup = review::image_lookup(&refdir, &root, &pages).unwrap();
    let geo = review::geometry_lookup(&refdir, &root, &pages).unwrap();
    let opts = ReviewOptions { prior: Some(prior), ..ReviewOptions::default() };
    let again = review::build(&refdir, &lookup, &geo, &opts).unwrap();
    assert_eq!((again.prior_attached, again.prior_stale, again.prior_outside, again.requeued), (8, 0, 0, 0));
    assert_eq!(again.frame, built.frame);
    let html2 = root.join("review").join("review2.html");
    let frame = review::write(&html2, &again).unwrap();
    assert!(frame.contains("unchanged"), "{frame}");
    let p = run_selftest(&chrome, &html2, &root.join("chrome-profile-2"), "selftest-prior");
    // Done: all but the skip; open: the items with no ruling.
    assert_eq!((p["priors"].as_u64(), p["done"].as_u64(), p["open"].as_u64()), (Some(8), Some(7), Some(n as u64 - 8)), "{p}");
    // Every ruling comes back, in the same form.
    let sorted = |v: &Value| {
        let mut r: Vec<String> = v["rulings"].as_array().unwrap().iter().map(Value::to_string).collect();
        r.sort();
        r
    };
    assert_eq!(sorted(&p["export"]), sorted(&v["export"]));
    assert_eq!(p["cur"], p["first"]);
    // The counts-only check of a page with rulings: its export with no
    // changes is the rulings embedded, in counts and in content.
    let c = run_selftest(&chrome, &html2, &root.join("chrome-profile-3"), "selftest-counts");
    assert_eq!(
        (c["export_is_input"].clone(), c["exported"].as_u64(), c["done"].as_u64()),
        (json!(true), Some(8), Some(7)),
        "{c}"
    );
    // Every item here has no location: the eight ruled ones are counted, the
    // other items are set aside and none is in the queue.
    assert_eq!(
        (&c["aside"], &c["queued"], &c["counted"], &c["include_aside"]),
        (&json!(n - 8), &json!(0), &json!(8), &json!(false)),
        "{c}"
    );
    assert_eq!(c["queue"].as_array().unwrap().iter().map(|r| r[1].as_u64().unwrap()).sum::<u64>(), n as u64);
    assert_eq!(c["superseded_is_input"], true, "{c}");
    assert!(c.get("export").is_none(), "counts only: {c}");

    let applied = review::apply_rulings(&refdir, &file).unwrap();
    assert_eq!((applied.applied + applied.unchanged, applied.skipped, applied.stale, applied.wrong_place), (5, 1, 0, 2));
    let _ = std::fs::remove_dir_all(root.parent().unwrap());
}

/// The page's self-test (`#mode`) in headless Chrome, with its own profile:
/// the JSON it writes.
fn run_selftest(chrome: &Path, html: &Path, profile: &Path, mode: &str) -> Value {
    let out = std::process::Command::new(chrome)
        .args([
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--virtual-time-budget=5000",
            &format!("--user-data-dir={}", profile.display()),
            "--dump-dom",
            &format!("file://{}#{mode}", html.display()),
        ])
        .output()
        .unwrap();
    let dom = String::from_utf8_lossy(&out.stdout);
    let start = dom.find("<pre id=\"selftest\"").expect("the self-test ran");
    let body = &dom[start..];
    let body = &body[body.find('>').unwrap() + 1..body.find("</pre>").unwrap()];
    let text = body.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&amp;", "&");
    serde_json::from_str(&text).unwrap()
}
