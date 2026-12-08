//! Tests that need no Vision: the verdict rules, the message, the cache
//! hint, the lock. The check against the real model is in
//! `tests/vision_health.rs`.

use std::fs;
use std::sync::Arc;
use std::time::Duration;

use super::{
    CHECK_TIMEOUT, COMPILE_SECONDS, Damaged, MAX_ATTEMPTS, MAX_RESTARTS, PROBES, ProbeResult,
    REPAIR_WAIT, Report, Status, all_request_failures, ane_names, cache_hint, lock_within,
    repair_message,
};
use crate::testdir::Scratch;

/// The measured rate of damaged compiles (DESIGN.md), and the upper end of
/// its 95 % confidence interval (Clopper-Pearson, 35 of 84).
const DAMAGED: f64 = 35.0 / 84.0;
const DAMAGED_UPPER: f64 = 0.53;

#[test]
fn a_fresh_install_refuses_by_bad_luck_alone_less_than_once_in_ten_thousand() {
    // A fresh install compiles once, then once after each removal, and
    // refuses only when every compile is damaged.
    let compiles = MAX_ATTEMPTS + 1;
    let p = |rate: f64| rate.powi(i32::try_from(compiles).unwrap());
    assert!(p(DAMAGED) < 1e-4, "{}", p(DAMAGED));
    assert!(p(DAMAGED_UPPER) < 1e-4, "{}", p(DAMAGED_UPPER));
    // And not by much more than needed: one removal fewer would not do at
    // the upper rate.
    assert!(DAMAGED_UPPER.powi(i32::try_from(compiles - 1).unwrap()) >= 1e-4);
    // Restarts that remove nothing cannot use up the removals.
    const { assert!(MAX_RESTARTS >= 2 * MAX_ATTEMPTS) };
}

#[test]
fn the_repair_message_says_what_happens_and_how_long_it_may_take() {
    let text = repair_message(
        "3 of 6 self-check lines read wrong (a, b, c)",
        "/Users/Shared/Library/Caches/scand/com.apple.e5rt.e5bundlecache",
        0,
    );
    for part in [
        "vision self-check: 3 of 6 self-check lines read wrong (a, b, c).",
        "macOS compiled it wrongly about 2 times in 5 in the measurements",
        // Said before the lock is tried: the removal may not happen.
        "attempting to remove /Users/Shared/Library/Caches/scand/com.apple.e5rt.e5bundlecache \
         and restart so that it is compiled again",
        "(repair 1 of at most 14;",
        "the removal waits for other processes of this program",
        "A compile takes 30 to 120 s on a machine not busy with other work (an estimate)",
        // 14 compiles left, each 120 s plus 30 s for the lock: 35 min. A
        // hung compile is not repaired, so it adds nothing.
        "up to about 35 min before giving up",
    ] {
        assert!(text.contains(part), "{part}: {text}");
    }
    for stale in ["removing /", "at random", "hung"] {
        assert!(!text.contains(stale), "{stale}: {text}");
    }
    assert_eq!(COMPILE_SECONDS, (30, 120));
    assert_eq!((CHECK_TIMEOUT.as_secs(), REPAIR_WAIT.as_secs()), (300, 30));
    // The time left shrinks with each repair.
    let last = repair_message("x", "y", MAX_ATTEMPTS - 1);
    assert!(last.contains("(repair 14 of at most 14;"), "{last}");
    assert!(last.contains("up to about 3 min"), "{last}");
}

#[test]
fn a_hung_check_is_refused_without_removing_the_cache() {
    // The check's thread may still be inside Vision: settling a hung check
    // neither removes the cache nor restarts; it refuses, saying why.
    let dir = Scratch::new("hung-cache");
    let cache = dir.path("com.apple.e5rt.e5bundlecache");
    fs::create_dir_all(cache.join("inner")).unwrap();
    fs::write(cache.join("inner/model.bin"), b"x").unwrap();
    let report = Arc::new(Report {
        status: Status::Hung,
        probes: Vec::new(),
        elapsed: CHECK_TIMEOUT,
        cache_dir: Some(cache.clone()),
        repairs_before: 0,
    });
    let mut out = Vec::new();
    let refused = super::settle(Arc::clone(&report), &mut out).expect_err("refused");
    let said = String::from_utf8(out).unwrap();
    assert!(!said.contains("attempting to remove"), "{said}");
    assert!(cache.join("inner/model.bin").exists(), "the cache is kept");
    let text = refused.to_string();
    for part in [
        "could not be checked",
        "did not finish",
        "the model cache was not removed: Vision may still be using it",
        "removing that directory while no copy of this program runs",
    ] {
        assert!(text.contains(part), "{part}: {text}");
    }
}

fn result(i: usize, reading: Result<&str, &str>) -> ProbeResult {
    ProbeResult {
        probe: PROBES[i],
        reading: reading.map(str::to_owned).map_err(str::to_owned),
        elapsed: Duration::from_millis(40),
    }
}

#[test]
fn a_probe_passes_only_on_its_exact_text() {
    assert!(result(0, Ok(PROBES[0].text)).passed());
    assert!(!result(0, Ok(&format!("{} ", PROBES[0].text))).passed());
    assert!(!result(0, Ok("")).passed());
    assert!(!result(0, Err("Vision request failed: x")).passed());
}

#[test]
fn only_request_errors_on_every_probe_mean_vision_is_unavailable() {
    let all: Vec<_> = (0..PROBES.len())
        .map(|i| {
            result(
                i,
                Err("Vision request failed: (__objc2.missingError error 0.)"),
            )
        })
        .collect();
    assert!(all_request_failures(&all).unwrap().contains("missingError"));
    let mut mixed = all.clone();
    mixed[3] = result(3, Ok(""));
    assert_eq!(all_request_failures(&mixed), None);
    let mut other = all;
    other[0] = result(0, Err("bytes are not a decodable image"));
    assert_eq!(all_request_failures(&other), None);
}

#[test]
fn the_refusal_names_the_problem_the_probes_and_the_cache() {
    let mut probes: Vec<_> = (0..PROBES.len())
        .map(|i| result(i, Ok(PROBES[i].text)))
        .collect();
    probes[0] = result(0, Ok(""));
    probes[4] = result(4, Ok("small something"));
    let report = Arc::new(Report {
        status: Status::Damaged,
        probes,
        elapsed: Duration::from_millis(300),
        cache_dir: Some("/Users/Shared/Library/Caches/scand/com.apple.e5rt.e5bundlecache".into()),
        repairs_before: 3,
    });
    assert!(!report.usable());
    assert_eq!(report.failed(), ["arial-30px-72", "verdana-45px-176"]);
    let text = Damaged {
        report,
        not_repaired: "3 removals and fresh compiles did not help".to_owned(),
    }
    .to_string();
    assert!(
        text.starts_with("Apple Vision's compiled text model for this program is damaged"),
        "{text}"
    );
    for part in [
        "2 of 6 self-check lines read wrong (arial-30px-72, verdana-45px-176)",
        "/Users/Shared/Library/Caches/scand/com.apple.e5rt.e5bundlecache",
        "3 removals",
        "scand doctor --repair",
    ] {
        assert!(text.contains(part), "{part}: {text}");
    }
}

#[test]
fn a_hung_check_says_so() {
    let report = Report {
        status: Status::Hung,
        probes: Vec::new(),
        elapsed: Duration::from_secs(300),
        cache_dir: None,
        repairs_before: 0,
    };
    assert!(!report.usable());
    assert!(report.problem().contains("did not finish"));
    let unavailable = Arc::new(Report {
        status: Status::Unavailable("cannot open the lock file: denied".to_owned()),
        ..report
    });
    // A model that could not be checked is not used.
    assert!(!unavailable.usable());
    let text = Damaged {
        report: unavailable,
        not_repaired: "removing the model cache would not help".to_owned(),
    }
    .to_string();
    assert!(
        text.starts_with(
            "Apple Vision's compiled text model for this program could not be checked \
             (cannot open the lock file: denied;"
        ),
        "{text}"
    );
    assert!(text.contains("nothing is read with it"), "{text}");
}

#[test]
fn the_lock_is_let_go_only_for_a_refused_model_that_nothing_uses() {
    use super::{OnDamage, keeps_lock};
    let unavailable = Status::Unavailable("x".to_owned());
    for status in [Status::Sound, Status::Hung] {
        assert!(keeps_lock(&status, OnDamage::Refuse));
        assert!(keeps_lock(&status, OnDamage::Continue));
    }
    for status in [Status::Damaged, unavailable] {
        assert!(!keeps_lock(&status, OnDamage::Refuse));
        assert!(keeps_lock(&status, OnDamage::Continue));
    }
}

#[test]
fn a_check_locks_exclusively_while_the_cache_is_absent_and_shared_once_it_exists() {
    use super::lock_for_check;
    let s = Scratch::new("vhealth-check-lock");
    let path = s.path("lock");
    fs::write(&path, b"").unwrap();
    let cache = s.path("cache");
    let user = fs::File::open(&path).unwrap();
    let checker = fs::File::open(&path).unwrap();
    // Another process uses the model: with the cache absent, a check (which
    // would compile) waits for it; with the cache there, it shares.
    assert!(lock_within(&user, false, Duration::ZERO).unwrap());
    assert!(!lock_for_check(&checker, &cache, Duration::from_millis(150)).unwrap());
    fs::create_dir_all(&cache).unwrap();
    assert!(lock_for_check(&checker, &cache, Duration::ZERO).unwrap());
    checker.unlock().unwrap();
    user.unlock().unwrap();

    // Alone, with the cache absent: exclusive, so nobody else even shares.
    fs::remove_dir(&cache).unwrap();
    assert!(lock_for_check(&checker, &cache, Duration::ZERO).unwrap());
    assert!(!lock_within(&user, false, Duration::ZERO).unwrap());
}

/// A string table shaped like the compiled bundle's: length-prefixed,
/// NUL-terminated names.
fn table(names: &[&str]) -> Vec<u8> {
    let mut bytes = b"\x00\x01header".to_vec();
    for name in names {
        bytes.extend(u32::try_from(name.len()).unwrap().to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend([0, 0, 0]);
    }
    bytes.extend(b"__data_main_1280__\x00main_ane\x00");
    bytes
}

const WIDTHS: [&str; 6] = [
    "main_ane_128",
    "main_ane_256",
    "main_ane_1024",
    "main_ane_1280",
    "main_ane_2560",
    "main_ane_2816",
];

#[test]
fn ane_names_are_read_from_nul_terminated_strings_only() {
    let names = ane_names(&table(&WIDTHS));
    assert_eq!(names, ["128", "256", "1024", "1280", "2560", "2816"]);
    assert_eq!(
        ane_names(b"main_ane_12x\0main_ane_\0main_ane_99"),
        Vec::<String>::new()
    );
}

#[test]
fn the_cache_hint_names_a_width_stored_one_character_short() {
    let s = Scratch::new("vhealth-hint");
    let dir = s.path("com.apple.e5rt.e5bundlecache");
    let good = dir.join("26B131/1D23F4B0AAAA/CD5B.bundle/H15C.bundle");
    let bad = dir.join("26B131/66F0912ABBBB/8C13.bundle/H15C.bundle");
    fs::create_dir_all(&good).unwrap();
    fs::create_dir_all(&bad).unwrap();
    fs::write(good.join("H15C.e5"), table(&WIDTHS)).unwrap();
    let mut damaged = WIDTHS;
    damaged[3] = "main_ane_128";
    fs::write(bad.join("H15C.e5"), table(&damaged)).unwrap();
    fs::write(dir.join("H15C.e5.txt"), b"not a model").unwrap();
    let hints = cache_hint(&dir);
    assert_eq!(hints.len(), 2, "{hints:?}");
    assert_eq!(hints[0], "1D23F4B0: 6 width variants, none repeated");
    assert!(
        hints[1].starts_with("66F0912A: width variants missing [1280], named twice [128]"),
        "{hints:?}"
    );
    assert!(cache_hint(&s.path("absent")).is_empty());
}

#[test]
fn a_shared_lock_keeps_out_an_exclusive_one_and_not_another_shared_one() {
    let s = Scratch::new("vhealth-lock");
    let path = s.path("lock");
    fs::write(&path, b"").unwrap();
    let first = fs::File::open(&path).unwrap();
    let second = fs::File::open(&path).unwrap();
    let third = fs::File::open(&path).unwrap();
    assert!(lock_within(&first, false, Duration::ZERO).unwrap());
    assert!(lock_within(&second, false, Duration::ZERO).unwrap());
    assert!(!lock_within(&third, true, Duration::from_millis(150)).unwrap());
    drop(first);
    second.unlock().unwrap();
    assert!(lock_within(&third, true, Duration::ZERO).unwrap());
    let fourth = fs::File::open(&path).unwrap();
    assert!(!lock_within(&fourth, false, Duration::ZERO).unwrap());
}
