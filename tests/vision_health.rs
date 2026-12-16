//! The Vision self-check against the real Apple Vision, in this test binary's
//! own process (its model cache is `~/Library/Caches/vision_health-<hash>/`).
//!
//! Inside the Claude command sandbox Vision cannot run: these tests print a
//! `SKIPPED:` line, or fail under `REQUIRE_VISION=1` (see
//! `scand::vision::health::vision_for_test`).

use std::time::Duration;

use scand::vision::health::{
    self, PROBES, Status, changed_since_check, fingerprint, recheck, vision_for_test,
};
use scand::vision::{Options, TextRecognizer};

#[test]
fn a_sound_model_reads_every_probe_exactly_and_a_recheck_changes_nothing_on_disk() {
    if !vision_for_test() {
        return;
    }
    let first = health::check();
    assert_eq!(first.status, Status::Sound);
    assert_eq!(first.probes.len(), PROBES.len());
    assert!(first.failed().is_empty(), "{:?}", first.failed());

    // Reading with the loaded model does not touch the cache files: the
    // job worker's "changed since the last check" stat stays quiet.
    let before = fingerprint();
    let again = recheck();
    assert_eq!(again.status, Status::Sound);
    assert_eq!(fingerprint(), before, "a recheck changed the model cache");
    assert!(!changed_since_check());
    eprintln!(
        "self-check: first {:.0} ms, warm recheck {:.0} ms",
        first.elapsed.as_secs_f64() * 1000.0,
        again.elapsed.as_secs_f64() * 1000.0
    );
    // The warm cost is a few hundred milliseconds; this bound only catches a
    // check that stopped being cheap (a loaded machine is slower).
    assert!(
        again.elapsed < Duration::from_secs(10),
        "{:?}",
        again.elapsed
    );
}

#[test]
fn the_recognizer_is_gated_by_the_check_and_reads_after_it() {
    if !vision_for_test() {
        return;
    }
    let mut recognizer = TextRecognizer::new(&Options::default()).expect("a sound model");
    let page = recognizer
        .recognize(PROBES[0].image)
        .expect("a probe reads");
    let text: Vec<&str> = page.lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(text.join("\n"), PROBES[0].text);
}
