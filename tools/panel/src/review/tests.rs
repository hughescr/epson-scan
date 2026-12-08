use super::*;

#[test]
fn buckets_put_counts_and_amounts_first() {
    assert_eq!(bucket("disputed", "digits", "$12.50", false, true), Some(Bucket::AmountDigits));
    assert_eq!(bucket("disputed", "digits", "$12.50", false, false), Some(Bucket::Amounts));
    assert_eq!(bucket("count", "digits", "12/31/2025", false, false), Some(Bucket::Counts));
    assert_eq!(bucket("disputed", "digits", "12/31/2025", false, false), Some(Bucket::Dates));
    assert_eq!(bucket("disputed", "digits", "4417123", true, false), Some(Bucket::Identifiers));
    assert_eq!(bucket("disputed", "digits", "12", false, false), Some(Bucket::Numbers));
    assert_eq!(bucket("count", "punct", "***", false, false), Some(Bucket::Counts));
    assert_eq!(bucket("boundary", "word", "cannot", false, false), Some(Bucket::Boundary));
    assert_eq!(bucket("disputed", "word", "fee", true, false), Some(Bucket::Presence));
    assert_eq!(bucket("disputed", "punct", ";", false, false), Some(Bucket::Punctuation));
    assert_eq!(bucket("disputed", "word", "Smith", false, false), Some(Bucket::Words));
    assert_eq!(bucket("single", "word", "x", false, false), Some(Bucket::Single));
    assert_eq!(bucket("settled", "digits", "1", false, false), None);
    // The winner's kind decides: a column that is digits because one reader
    // read "l0" for "lo" is a word.
    assert_eq!(bucket("disputed", "word", "lo", false, true), Some(Bucket::Words));
    assert!(Bucket::ALL.windows(2).all(|w| w[0] < w[1]));
    assert!(Bucket::ALL.iter().all(|b| Bucket::from_key(b.key()) == Some(*b)));
    assert!(is_amount("1,204.00") && !is_amount("2025"));
    assert!(is_date("1/2/25") && !is_date("1.50"));
}

#[test]
fn unicode_digits_fall_in_the_digit_buckets() {
    // Regression (review probe: a full-width amount was a number).
    assert_eq!(bucket("disputed", "digits", "$\u{ff11}\u{ff12}.\u{ff13}\u{ff14}", false, true), Some(Bucket::AmountDigits));
    assert_eq!(
        bucket("disputed", "digits", "\u{ff11}\u{ff12}\u{ff0f}\u{ff13}\u{ff11}\u{ff0f}25", false, false),
        Some(Bucket::Dates)
    );
    assert_eq!(bucket("disputed", "digits", "\u{0661}\u{0662}\u{0663}\u{0664}", false, false), Some(Bucket::Identifiers));
    assert!(digits_differ(["$\u{ff11}0", "$20"].into_iter()));
    assert!(!digits_differ(["$\u{ff11}0", "$10"].into_iter()));
}

#[test]
fn default_samples_are_bounded_and_full_shows_dispute_items() {
    let o = ReviewOptions::default();
    let most: usize = Bucket::ALL.iter().map(|b| b.shown(1_000_000, &o)).sum();
    assert_eq!(most, 1600);
    assert_eq!(Bucket::Counts.shown(5000, &o), o.counts);
    assert_eq!(Bucket::AmountDigits.shown(5000, &o), o.amounts);
    assert_eq!(Bucket::Words.shown(5000, &o), o.sample);
    assert_eq!(Bucket::AuditSettledWords.shown(5000, &o), o.audit);
    assert_eq!(Bucket::AuditOrder.shown(5000, &o), o.audit_other);
    assert_eq!(Bucket::Words.shown(10, &o), 10);
    let full = ReviewOptions { full: true, ..o };
    assert_eq!(Bucket::Single.shown(5000, &full), 5000);
    assert_eq!(Bucket::AuditSettledDigits.shown(5000, &full), full.audit);
}

#[test]
fn finite_population_bounds() {
    // All right in a sample of a large population: about 0.05^(1/n).
    let rate = |pop: usize, n: usize, k: usize| lower_bound(pop, n, k) as f64 / pop as f64;
    assert!(rate(100_000, 150, 150) >= ACCEPT_LOWER);
    assert!(rate(100_000, 140, 140) < ACCEPT_LOWER);
    assert!((rate(100_000, 59, 59) - 0.05_f64.powf(1.0 / 59.0)).abs() < 2e-3);
    // A sample of the whole population knows the count.
    assert_eq!(lower_bound(10, 10, 9), 9);
    // A small population needs fewer draws than a large one.
    assert!(rate(200, 150, 150) > rate(100_000, 150, 150));
    // None right: nothing known.
    assert_eq!(lower_bound(1000, 50, 0), 0);
    // Monotone in the successes.
    assert!((0..50).all(|k| lower_bound(1000, 50, k) <= lower_bound(1000, 50, k + 1)));
    assert!(sample_power(50, 1000).starts_with("all right: >= "));
}

#[test]
fn samples_are_seeded_and_bounded() {
    let v: Vec<u32> = (0..1000).collect();
    let a = sample(v.clone(), 150, 7);
    assert_eq!(a.len(), 150);
    assert_eq!(a, sample(v.clone(), 150, 7));
    assert_ne!(a, sample(v.clone(), 150, 8));
    let mut d = a.clone();
    d.sort_unstable();
    d.dedup();
    assert_eq!(d.len(), 150);
    assert_eq!(sample(vec![1, 2], 150, 7).len(), 2);
}

#[test]
fn embedded_json_cannot_end_its_block() {
    let hostile = "</script><script>x()</script><!-- \u{2028}\u{2029} & >";
    let v = json!({"t": hostile});
    let e = embed_json(&v);
    assert!(!e.contains('<') && !e.contains('>') && !e.contains('&'));
    assert!(!e.contains('\u{2028}') && !e.contains('\u{2029}'));
    let back: Value = serde_json::from_str(&e).unwrap();
    assert_eq!(back["t"], hostile);
    let html = render(&v);
    assert_eq!(html.matches("</script>").count(), 2);
    assert!(!html.contains("unsafe-inline"));
    assert!(html.contains("base-uri 'none'; form-action 'none'"));
    let script = inline_hash(&html, "<script>", "</script>");
    assert!(html.contains(&format!("script-src {script}")));
}

#[test]
fn crops_outline_only_precise_tokens_and_shade_approximate_ones() {
    let precise =
        json!({"loc": "precise", "box": [100, 200, 50, 20], "region": [[90, 200, 3000, 20]], "crop": [60, 100, 3100, 220]});
    let c = crop_for(&precise, 2550, 3300);
    // Clamped to the page; the word outlined, nothing shaded.
    assert_eq!((c.rect.x, c.rect.y, c.rect.width, c.rect.height, c.how), (60, 100, 2490, 220, 0));
    assert_eq!((c.mark, c.shade.len()), (Some([100.0, 200.0, 50.0, 20.0]), 0));
    assert!(c.note().starts_with("precise"));
    let approx = json!({"loc": "approx", "box": null, "region": [[300, 200, 400, 20]], "crop": [60, 100, 1000, 220]});
    let c = crop_for(&approx, 2550, 3300);
    assert_eq!((c.mark, c.shade.clone(), c.how), (None, vec![[300.0, 200.0, 400.0, 20.0]], 1));
    assert!(c.note().starts_with("approximate"));
    // An approximate token with a stray box still gets no outline.
    let stray = json!({"loc": "approx", "box": [1, 2, 3, 4], "region": [[300, 200, 400, 20]], "crop": [60, 100, 1000, 220]});
    assert!(crop_for(&stray, 2550, 3300).mark.is_none());
    for unknown in [json!({"loc": "unknown", "box": null}), json!({"box": [1, 2, 3, 4]}), json!({"loc": "precise", "box": null})]
    {
        let c = crop_for(&unknown, 2550, 3300);
        assert_eq!((c.rect.width, c.rect.height, c.how, c.mark), (2550, 3300, 2, None));
        assert!(c.note().contains("whole page"));
    }
}

#[test]
fn crops_are_scaled_but_stay_legible() {
    let s = SCALINGS[0];
    // A 300 dpi page: a line crop at the scaling's resolution, a very wide
    // one fitted to the width but not below the floor, a whole page at its
    // own resolution.
    assert!((crop_scale(1200, 300, 300.0, false, s) - 0.5).abs() < 1e-9);
    assert!((crop_scale(2550, 300, 300.0, false, s) - 0.5).abs() < 1e-9);
    assert!((crop_scale(4000, 300, 300.0, false, s) - 1500.0 / 4000.0).abs() < 1e-9);
    assert!((crop_scale(9000, 300, 300.0, false, s) - MIN_DPI / 300.0).abs() < 1e-9);
    assert!((crop_scale(2550, 3300, 300.0, true, s) - s.whole_dpi / 300.0).abs() < 1e-9);
    // Never enlarged: a 100 dpi page is shown as it is.
    assert!((crop_scale(800, 200, 100.0, false, s) - 1.0).abs() < 1e-9);
    for s in SCALINGS {
        assert!(s.crop_dpi >= MIN_DPI && s.whole_dpi >= MIN_DPI);
        assert!(crop_scale(5000, 5000, 600.0, false, s) * 600.0 >= MIN_DPI - 1e-9);
    }
}

#[test]
fn context_gives_the_line_around_the_token_and_one_line_either_side() {
    let toks = vec![
        json!({"text": "Head", "in_text": true, "line_start": true}),
        json!({"text": "Pay", "in_text": true, "line_start": true}),
        json!({"text": "100", "in_text": true, "line_start": false}),
        json!({"text": null, "in_text": false, "line_start": false, "cands": [{"text": "xx"}]}),
        json!({"text": "now", "in_text": true, "line_start": false}),
        json!({"text": "Next", "in_text": true, "line_start": true}),
        json!({"text": "Last", "in_text": true, "line_start": true}),
    ];
    let c = context(&toks, 2);
    assert_eq!((c.0.as_str(), c.1.as_str(), c.2.as_str(), c.3.as_str(), c.4.as_str()), ("Head", "Pay ", "100", " now", "Next"));
    let c = context(&toks, 3);
    assert_eq!((c.1.as_str(), c.2.as_str()), ("Pay 100 ", "xx"));
    let c = context(&toks, 0);
    assert_eq!((c.0.as_str(), c.4.as_str()), ("", "Pay 100 now"));
}

fn file(rulings: &Value) -> Value {
    json!({"format": FORMAT, "generation": "a".repeat(64), "rulings": rulings})
}

fn one(action: &str) -> Value {
    json!({"page": "p", "sig": "b".repeat(32), "sig_n": 1, "cands": ["t:x", "nothing"], "action": action})
}

#[test]
fn malformed_rulings_are_refused_whole() {
    let mut choose = one("choose");
    choose["choice"] = json!("t:x");
    assert_eq!(parse_rulings(&file(&json!([choose.clone(), choose.clone()]))).unwrap().rulings.len(), 1);
    let mut other = choose.clone();
    other["choice"] = json!("nothing");
    assert!(parse_rulings(&file(&json!([choose.clone(), other]))).unwrap_err().contains("says otherwise"));
    let mut no_nothing = choose.clone();
    no_nothing["cands"] = json!(["t:x", "t:y"]);
    no_nothing["choice"] = json!("nothing");
    assert!(parse_rulings(&file(&json!([no_nothing]))).is_err());
    assert_eq!(parse_rulings(&file(&json!([one("absent")]))).unwrap().rulings[0].action, Action::Absent);
    for bad in [
        json!({"page": "p"}),
        json!(1),
        {
            let mut x = choose.clone();
            x["col"] = json!(3);
            x
        },
        {
            let mut x = choose.clone();
            x["cands"] = json!([1]);
            x
        },
        {
            let mut x = choose.clone();
            x["page"] = json!("../etc");
            x
        },
        {
            let mut x = choose.clone();
            x["sig"] = json!("zz");
            x
        },
        {
            let mut x = one("other");
            x["text"] = json!("   ");
            x
        },
        {
            let mut x = one("skip");
            x["choice"] = json!("t:x");
            x
        },
        {
            let mut x = choose.clone();
            x["cands"] = json!(["t:x", "t:x"]);
            x
        },
        {
            let mut x = choose.clone();
            x["bucket"] = json!("no such bucket");
            x
        },
    ] {
        assert!(parse_rulings(&file(&json!([choose.clone(), bad.clone()]))).is_err(), "{bad}");
    }
    assert!(parse_rulings(&json!({"format": "panel-rulings/2", "rulings": []})).is_err());
    assert!(parse_rulings(&json!({"format": FORMAT, "generation": "a".repeat(64), "rulings": {}})).is_err());
}

#[test]
fn a_stored_null_bucket_differs_from_a_missing_one() {
    assert_eq!(stored_bucket(&json!({"bucket": null})), Ok(None));
    assert_eq!(stored_bucket(&json!({"bucket": "words"})), Ok(Some(Bucket::Words)));
    assert!(stored_bucket(&json!({"class": "disputed"})).unwrap_err().contains("consensus"));
}

/// A reference folder of one page "p": token 0 unique, tokens 1 and 2 two
/// occurrences of one signature base.
fn reference(tag: &str, generation: &str) -> PathBuf {
    let dir = crate::testutil::temp_root(tag);
    let tok = |sig: char, n: usize, text: &str| {
        json!({"sig": sig.to_string().repeat(32), "sig_n": n, "class": "disputed", "kind": "word", "text": text, "winner": "text",
               "in_text": true, "line_start": false, "bucket": "presence", "win_key": format!("t:{text}"),
               "cands": [{"val": "text", "text": text, "readers": ["vision"]}, {"val": "nothing", "text": null, "readers": ["opus"]}]})
    };
    let lines = [tok('a', 1, "one"), tok('b', 2, "two"), tok('c', 2, "two")].map(|t| t.to_string()).join("\n");
    write_private(&dir.join("p.tokens.jsonl"), lines.as_bytes()).unwrap();
    write_private(&dir.join("p.txt"), b"one two two\n").unwrap();
    write_private(&dir.join("summary.tsv"), b"page_id\ttokens\tdisputed\truled\np\t3\t3\t0\n").unwrap();
    write_private(&dir.join("generation.json"), json!({"generation": generation}).to_string().as_bytes()).unwrap();
    dir
}

fn rule(gen_id: &str, sig: char, n: usize, cands: &[&str]) -> Value {
    json!({"format": FORMAT, "generation": gen_id, "rulings": [
        {"page": "p", "sig": sig.to_string().repeat(32), "sig_n": n, "cands": cands, "action": "choose", "choice": "nothing"}
    ]})
}

fn apply(dir: &Path, v: &Value) -> Result<Applied, String> {
    let f = dir.join("rulings.json");
    std::fs::write(&f, v.to_string()).unwrap();
    apply_rulings(dir, &f)
}

#[test]
fn rulings_bind_to_occurrences_not_columns() {
    let (now, then) = ("e".repeat(64), "f".repeat(64));
    let dir = reference("rulings-bind", &now);
    let a = apply(&dir, &rule(&now, 'b', 2, &["t:two", "nothing"])).unwrap();
    assert_eq!((a.applied, a.stale, a.rebound), (1, 0, 0));
    let toks = load_tokens(&dir, "p").unwrap();
    assert_eq!((toks[1]["class"].as_str(), toks[2]["class"].as_str()), (Some("ruled"), Some("disputed")));
    // The bucket and the winner stay as built.
    assert_eq!((toks[1]["bucket"].as_str(), toks[1]["win_key"].as_str()), (Some("presence"), Some("t:two")));
    assert_eq!(std::fs::read_to_string(dir.join("p.txt")).unwrap(), "one two\n");
    let before = std::fs::metadata(dir.join("p.tokens.jsonl")).unwrap().modified().unwrap();
    let a = apply(&dir, &rule(&now, 'b', 2, &["nothing", "t:two"])).unwrap();
    assert_eq!((a.applied, a.unchanged, a.pages), (0, 1, 0));
    assert_eq!(std::fs::metadata(dir.join("p.tokens.jsonl")).unwrap().modified().unwrap(), before);
    let a = apply(&dir, &rule(&then, 'c', 2, &["t:two", "nothing"])).unwrap();
    assert_eq!((a.applied, a.stale), (0, 1));
    let a = apply(&dir, &rule(&then, 'a', 1, &["t:one", "nothing"])).unwrap();
    assert_eq!((a.applied, a.rebound, a.stale), (1, 1, 0));
    let a = apply(&dir, &rule(&now, 'c', 2, &["t:too", "nothing"])).unwrap();
    assert_eq!((a.applied, a.stale), (0, 1));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_failing_file_or_write_changes_nothing() {
    let now = "e".repeat(64);
    let dir = reference("rulings-fail", &now);
    let tokens = std::fs::read(dir.join("p.tokens.jsonl")).unwrap();
    let mut v = rule(&now, 'a', 1, &["t:one", "nothing"]);
    v["rulings"].as_array_mut().unwrap().push(json!({"page": "p", "sig": "b".repeat(32), "sig_n": 2,
        "cands": ["t:two", "nothing"], "action": "choose", "choice": "t:other"}));
    assert!(apply(&dir, &v).unwrap_err().contains("nothing applied"));
    assert_eq!(std::fs::read(dir.join("p.tokens.jsonl")).unwrap(), tokens);
    std::fs::remove_file(dir.join("summary.tsv")).unwrap();
    assert!(apply(&dir, &rule(&now, 'a', 1, &["t:one", "nothing"])).is_err());
    assert_eq!(std::fs::read(dir.join("p.tokens.jsonl")).unwrap(), tokens);
    let leftovers =
        std::fs::read_dir(&dir).unwrap().filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().ends_with(".part")).count();
    assert_eq!(leftovers, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A reference of one page "p" with `n` amount tokens whose winner is
/// "nothing" (bucket `key`), as the review probe built it.
fn amounts_reference(tag: &str, n: usize, key: &str) -> PathBuf {
    let dir = crate::testutil::temp_root(tag);
    std::fs::create_dir_all(&dir).unwrap();
    let mut toks = String::new();
    for i in 0..n {
        let t = json!({"col": i, "sig": format!("{i:032x}"), "sig_n": 1, "winner": "nothing", "text": null, "class": "disputed",
            "kind": "digits", "win_kind": "digits", "presence": true, "line_start": true, "in_text": false,
            "bucket": key, "win_key": "nothing",
            "cands": [{"val": "nothing", "text": null, "readers": ["vision"]}, {"val": "text", "text": "$10.00", "readers": ["ovis"]},
                      {"val": "text", "text": "$20.00", "readers": ["sol"]}]});
        let _ = writeln!(toks, "{t}");
    }
    write_private(&dir.join("p.tokens.jsonl"), toks.as_bytes()).unwrap();
    write_private(&dir.join("summary.tsv"), b"page_id\ttokens\tdisputed\truled\taccepted\np\t0\t0\t0\t0\n").unwrap();
    write_private(&dir.join("generation.json"), json!({"generation": "a".repeat(64)}).to_string().as_bytes()).unwrap();
    dir
}

/// A rulings file for the review built from `dir`: `rule(k)` gives the
/// action of the k-th drawn item (`None`: no ruling).
fn rulings_for(dir: &Path, generation: &str, rule: impl Fn(usize) -> Option<Value>) -> (PathBuf, Frame) {
    let built = build(dir, &|_| None, &ReviewOptions::default()).unwrap();
    let frame = built.frame.unwrap();
    let mut list = Vec::new();
    let mut k = 0;
    for b in &frame.buckets {
        for (page, sig) in &b.drawn {
            if let Some(mut r) = rule(k) {
                r["page"] = json!(page);
                r["sig"] = json!(sig);
                r["sig_n"] = json!(1);
                r["cands"] = json!(["nothing", "t:$10.00", "t:$20.00"]);
                list.push(r);
            }
            k += 1;
        }
    }
    let f = dir.join("rulings.json");
    let v = json!({"format": FORMAT, "generation": generation, "review_id": frame.review_id(), "frame": frame.to_json(), "rulings": list});
    std::fs::write(&f, v.to_string()).unwrap();
    (f, frame)
}

#[test]
fn estimates_count_unanswered_items_against_the_bucket() {
    // Regression (review probe): 189 drawn items answered right and the
    // rest skipped made a bucket "acceptable" by its answered items alone.
    let dir = amounts_reference("estimate-unanswered", 592, "amount_digits");
    let (f, frame) = rulings_for(&dir, &"a".repeat(64), |k| {
        Some(if k < 189 { json!({"action": "choose", "choice": "nothing"}) } else { json!({"action": "skip"}) })
    });
    assert_eq!(frame.buckets.iter().find(|b| b.bucket == Bucket::AmountDigits).unwrap().drawn.len(), 200);
    let e = estimate(&dir, &f).unwrap();
    let b = &e.buckets[&Bucket::AmountDigits];
    assert_eq!((b.population, b.drawn, b.right, b.skipped, b.untouched), (592, 200, 189, 11, 0));
    assert!(!b.eligible() && !b.acceptable());
    assert!(b.rate_lower() < 0.95, "{}", b.rate_lower());
    assert!(accept(&dir, &f, "amount_digits").unwrap_err().contains("answered"));
    assert!(e.table().contains("not elig."));
    // Answered in full and right: acceptable, and accepted.
    let (f, _) = rulings_for(&dir, &"a".repeat(64), |_| Some(json!({"action": "choose", "choice": "nothing"})));
    let b = estimate(&dir, &f).unwrap().buckets[&Bucket::AmountDigits].clone();
    assert!(b.eligible() && b.acceptable(), "{b:?} {}", b.rate_lower());
    let a = accept(&dir, &f, "amount_digits").unwrap();
    assert_eq!((a.tokens, a.ruled, a.pages), (592, 0, 1));
    let toks = load_tokens(&dir, "p").unwrap();
    assert!(toks.iter().all(|t| t["class"] == "accepted_by_sample" && t["class_before"] == "disputed" && t["in_text"] == false));
    assert!(std::fs::read_to_string(dir.join("summary.tsv")).unwrap().ends_with("p\t0\t0\t0\t592\n"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wrong_place_is_its_own_answer() {
    let mut x = one("wrong_place");
    assert_eq!(parse_rulings(&file(&json!([x.clone()]))).unwrap().rulings[0].action, Action::WrongPlace);
    x["choice"] = json!("t:x");
    assert!(parse_rulings(&file(&json!([x]))).is_err());
    // Counted apart: not right, not wrong, not answered; the bucket is then
    // not eligible, and nothing is applied for it.
    let dir = amounts_reference("estimate-wrong-place", 30, "amounts");
    let (f, _) = rulings_for(&dir, &"a".repeat(64), |k| {
        Some(if k < 2 { json!({"action": "wrong_place"}) } else { json!({"action": "choose", "choice": "nothing"}) })
    });
    let e = estimate(&dir, &f).unwrap();
    let b = &e.buckets[&Bucket::Amounts];
    assert_eq!((b.drawn, b.right, b.wrong, b.skipped, b.wrong_place), (30, 28, 0, 0, 2));
    assert!(!b.eligible() && !b.acceptable());
    assert!(e.table().contains("wrong place shown"));
    let a = apply_rulings(&dir, &f).unwrap();
    assert_eq!((a.applied, a.wrong_place), (28, 2));
    let toks = load_tokens(&dir, "p").unwrap();
    assert_eq!(toks.iter().filter(|t| t["class"] == "disputed").count(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_count_item_says_what_differs() {
    let runs = count_runs(&["***-**-0418", "***-***-0418", "***-**-0418"]);
    assert_eq!(runs, [('*', vec![2, 3])]);
    assert_eq!(count_note(&runs), "2 vs 3 × `*`");
    assert!(is_countable(&runs));
    let runs = count_runs(&["1000", "10000", "100"]);
    assert_eq!(count_note(&runs), "3 vs 4 vs 2 × `0`");
    let runs = count_runs(&["**-*", "*-**"]);
    assert_eq!(count_note(&runs), "2 vs 1 × `*`; 1 vs 2 × `*`");
    // Letters count too; a candidate with other characters is left out.
    let runs = count_runs(&["Hello", "Helo", "Hallo"]);
    assert_eq!((count_note(&runs).as_str(), is_countable(&runs)), ("2 vs 1 × `l`", true));
    // Runs of punctuation are not for counting; nor is nothing.
    assert!(!is_countable(&count_runs(&["end..", "end."])));
    assert!(!is_countable(&count_runs(&["a--b", "a-b"])));
    assert!(!is_countable(&count_runs(&["abc", "abd"])));
}

#[test]
fn only_counts_of_digits_letters_and_masks_are_count_items() {
    use crate::consensus::{N, Options, page};
    use crate::reading::Reading;
    // The bucket of the middle token of a three-word line, with all readers
    // reading `most` there and readers 0 and 4 `other`.
    let middle = |most: &str, other: &str| {
        let texts: [String; N] = std::array::from_fn(|r| format!("Ref {} ok", if r == 0 || r == 4 { other } else { most }));
        let readings: [Option<Reading>; N] = std::array::from_fn(|r| Some(Reading::parse(&texts[r]).unwrap()));
        let refs: [Option<&Reading>; N] = std::array::from_fn(|r| readings[r].as_ref());
        let p = page(&refs, &Options::default(), &mut scand::correct::Aligner::new());
        assert_eq!(p.tokens.len(), 3);
        (p.tokens[1].class, bucket_of(&p.tokens[1]))
    };
    assert_eq!(middle("***-**-0418", "***-***-0418"), (Class::Count, Some(Bucket::Counts)));
    assert_eq!(middle("1000", "10000"), (Class::Count, Some(Bucket::Counts)));
    // A count of full stops or hyphens goes where its kind puts a disputed
    // token: nobody is asked to count punctuation.
    assert_eq!(middle("a--b", "a-b"), (Class::Count, Some(Bucket::Words)));
    assert_eq!(middle("..", "."), (Class::Count, Some(Bucket::Punctuation)));
    // A fill run's length is no count at all.
    assert_eq!(middle("......", "...").0, Class::Filler);
}

#[test]
fn filler_is_never_drawn() {
    assert_eq!(bucket("filler", "punct", "______", false, false), None);
    assert_eq!(bucket("filler", "punct", "______", true, true), None);
}

#[test]
fn estimates_refuse_another_generation_or_frame() {
    // Regression (review probe: rulings of another generation were
    // estimated against this reference).
    let dir = amounts_reference("estimate-generation", 60, "amounts");
    let (f, _) = rulings_for(&dir, &"b".repeat(64), |_| Some(json!({"action": "choose", "choice": "nothing"})));
    assert!(estimate(&dir, &f).unwrap_err().contains("generation"));
    // A frame altered after export.
    let (f, frame) = rulings_for(&dir, &"a".repeat(64), |_| None);
    let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
    let mut altered = frame.clone();
    altered.buckets.iter_mut().find(|b| b.bucket == Bucket::Amounts).unwrap().drawn.pop();
    v["frame"] = altered.to_json();
    std::fs::write(&f, v.to_string()).unwrap();
    assert!(estimate(&dir, &f).unwrap_err().contains("review id"));
    // A reference with another population.
    v["frame"] = frame.to_json();
    std::fs::write(&f, v.to_string()).unwrap();
    assert!(estimate(&dir, &f).is_ok());
    let mut toks = load_tokens(&dir, "p").unwrap();
    toks[0]["bucket"] = Value::Null;
    let lines: String = toks.iter().map(|t| t.to_string() + "\n").collect();
    write_private(&dir.join("p.tokens.jsonl"), lines.as_bytes()).unwrap();
    assert!(estimate(&dir, &f).unwrap_err().contains("not the reference"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn buckets_do_not_drift_when_rulings_are_applied() {
    // Regression (review probe: a "nothing" winner ruled to a date moved its
    // token from the amounts to the dates, and its estimate with it).
    let dir = amounts_reference("estimate-drift", 60, "amounts");
    let (f, _) = rulings_for(&dir, &"a".repeat(64), |k| match k {
        0 => Some(json!({"action": "other", "text": "10/20/2024"})),
        1 => Some(json!({"action": "unreadable"})),
        2 => Some(json!({"action": "absent"})),
        _ => Some(json!({"action": "choose", "choice": "nothing"})),
    });
    let before = estimate(&dir, &f).unwrap();
    let b = &before.buckets[&Bucket::Amounts];
    // The unreadable ruling counts against the winner; "not there" is the
    // winner "nothing".
    assert_eq!((b.population, b.drawn, b.right, b.wrong, b.unreadable), (60, 50, 48, 1, 1));
    assert!(b.eligible() && !b.acceptable());
    let a = apply_rulings(&dir, &f).unwrap();
    assert_eq!(a.applied, 50);
    let after = estimate(&dir, &f).unwrap();
    assert_eq!(before, after);
    assert!(!after.buckets.contains_key(&Bucket::Dates) || after.buckets[&Bucket::Dates].population == 0);
    let _ = std::fs::remove_dir_all(&dir);
}
