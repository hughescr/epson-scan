//! The lines to the display helper: every field of every snapshot, the
//! bounds, and agreement with the helper's own reading of them (its
//! source's words and texts, and its `--parse-only` and `--self-test` when
//! this build has it).

use std::io::Write;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Map, Value};

use super::{
    ATTENTION_NAMES, MAX_LINE, MAX_NUMBER, VERSION, attention_name, line, stage_name, step_name,
};
use crate::notify::Attention;
use crate::progress::{ATTENTIONS, Count, Kind, Outcome, STEPS, Snapshot, Step, Terminal};

fn snapshot(step: Step, count: Count, started: Instant) -> Snapshot {
    Snapshot {
        generation: 4,
        sequence: 6,
        kind: Kind::Live,
        step,
        count,
        started,
        terminal: None,
    }
}

fn parse(text: &str) -> Map<String, Value> {
    assert!(text.ends_with('\n'), "one line: {text:?}");
    assert_eq!(text.matches('\n').count(), 1, "one line: {text:?}");
    assert!(text.len() <= MAX_LINE, "{} bytes: {text}", text.len());
    match serde_json::from_str::<Value>(text).unwrap() {
        Value::Object(map) => map,
        other => panic!("not an object: {other}"),
    }
}

fn keys(map: &Map<String, Value>) -> Vec<&str> {
    map.keys().map(String::as_str).collect()
}

const OUTCOMES: [Outcome; 14] = [
    Outcome::Saved,
    Outcome::FeederEmpty,
    Outcome::Paused,
    Outcome::Attention(Attention::CouldNotStart),
    Outcome::Attention(Attention::IncompletePdf),
    Outcome::Attention(Attention::AllBlank),
    Outcome::Attention(Attention::KeptNoPdf),
    Outcome::Attention(Attention::NoPagesScanned),
    Outcome::Attention(Attention::DidNotFinish),
    Outcome::Attention(Attention::Interrupted),
    Outcome::Attention(Attention::Paused),
    Outcome::Attention(Attention::Quarantined),
    Outcome::Attention(Attention::ServiceFailed),
    Outcome::Attention(Attention::VisionDamaged),
];

#[test]
fn a_live_line_holds_every_field_of_its_snapshot_in_order() {
    let t0 = Instant::now();
    let now = t0 + Duration::from_millis(38_012);
    let since = t0 + Duration::from_millis(36_812);
    let three = Count::Pages(NonZeroU32::new(3).unwrap());
    let text = line(&snapshot(Step::RecognisingText, three, t0), now, since);
    assert_eq!(
        text,
        "{\"v\":1,\"gen\":4,\"seq\":6,\"kind\":\"live\",\"stage\":\"reading\",\
         \"step\":\"recognising_text\",\"pages\":3,\"elapsed_ms\":38012,\"step_ms\":1200}\n"
    );
    let map = parse(&text);
    let order = [
        "v",
        "gen",
        "seq",
        "kind",
        "stage",
        "step",
        "pages",
        "elapsed_ms",
        "step_ms",
    ];
    let mut sorted = order.to_vec();
    sorted.sort_unstable();
    assert_eq!(keys(&map), sorted);
    let at: Vec<usize> = order
        .iter()
        .map(|key| text.find(&format!("\"{key}\":")).unwrap())
        .collect();
    assert!(at.is_sorted(), "{text}");
}

#[test]
fn every_step_kind_and_count_makes_a_line_whose_stage_is_its_step_s() {
    let t0 = Instant::now();
    let counts = [
        Count::None,
        Count::Sheets(NonZeroU32::new(1).unwrap()),
        Count::Pages(NonZeroU32::new(2).unwrap()),
    ];
    for step in STEPS {
        for kind in [Kind::Live, Kind::Recovery] {
            for count in counts {
                let mut s = snapshot(step, count, t0);
                s.kind = kind;
                let map = parse(&line(&s, t0 + Duration::from_secs(1), t0));
                assert_eq!(map["v"], VERSION);
                assert_eq!(map["step"], step_name(step));
                assert_eq!(map["stage"], stage_name(step.stage()));
                assert_eq!(
                    map["kind"],
                    if kind == Kind::Live {
                        "live"
                    } else {
                        "recovery"
                    }
                );
                match count {
                    Count::None => {
                        assert!(!map.contains_key("sheets") && !map.contains_key("pages"));
                    }
                    Count::Sheets(n) => {
                        assert_eq!(map["sheets"], n.get());
                        assert!(!map.contains_key("pages"));
                    }
                    Count::Pages(n) => {
                        assert_eq!(map["pages"], n.get());
                        assert!(!map.contains_key("sheets"));
                    }
                }
                assert_eq!(map["elapsed_ms"], 1000);
                assert_eq!(map["step_ms"], 1000);
                assert!(!map.contains_key("result"));
            }
        }
    }
}

#[test]
fn the_last_line_carries_its_outcome_and_frozen_elapsed_time_and_no_step_time() {
    let t0 = Instant::now();
    for outcome in OUTCOMES {
        let mut s = snapshot(Step::BuildingPdf, Count::None, t0);
        s.terminal = Some(Terminal {
            outcome,
            elapsed: Duration::from_millis(46_230),
        });
        // Made much later: the elapsed time is the frozen one.
        let map = parse(&line(&s, t0 + Duration::from_mins(15), t0));
        assert_eq!(map["elapsed_ms"], 46_230);
        assert!(!map.contains_key("step_ms"));
        match outcome {
            Outcome::Saved => assert_eq!(map["result"], "saved"),
            Outcome::FeederEmpty => assert_eq!(map["result"], "feeder_empty"),
            Outcome::Paused => assert_eq!(map["result"], "paused"),
            Outcome::Attention(what) => {
                assert_eq!(map["result"], "attention");
                assert_eq!(map["attention"], attention_name(what));
            }
        }
        if !matches!(outcome, Outcome::Attention(_)) {
            assert!(!map.contains_key("attention"));
        }
    }
}

#[test]
fn the_attention_names_follow_the_attentions_one_each() {
    for (index, what) in ATTENTIONS.into_iter().enumerate() {
        assert_eq!(attention_name(what), ATTENTION_NAMES[index]);
    }
    let mut names = ATTENTION_NAMES.to_vec();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), ATTENTION_NAMES.len());
}

#[test]
fn the_largest_values_stay_within_the_bounds() {
    let epoch = Instant::now();
    let mut s = Snapshot {
        generation: u64::MAX,
        sequence: u64::MAX,
        kind: Kind::Recovery,
        step: Step::ChoosingFilename,
        count: Count::Sheets(NonZeroU32::MAX),
        started: epoch,
        terminal: None,
    };
    let far = epoch + Duration::from_secs(1 << 50);
    let map = parse(&line(&s, far, epoch));
    assert_eq!(map["gen"], MAX_NUMBER);
    assert_eq!(map["seq"], MAX_NUMBER);
    assert_eq!(map["sheets"], u32::MAX);
    assert_eq!(map["elapsed_ms"], MAX_NUMBER);
    assert_eq!(map["step_ms"], MAX_NUMBER);
    s.terminal = Some(Terminal {
        outcome: Outcome::Attention(Attention::NoPagesScanned),
        elapsed: Duration::MAX,
    });
    let map = parse(&line(&s, far, epoch));
    assert_eq!(map["elapsed_ms"], MAX_NUMBER);
    // A clock that went backwards (a step seen after `now`) is no time.
    let s = snapshot(Step::Feeding, Count::None, epoch);
    let map = parse(&line(&s, epoch, epoch + Duration::from_secs(5)));
    assert_eq!(map["step_ms"], 0);
}

// ---- the helper's side ----------------------------------------------------------------------------------------

/// The helper's source.
fn swift_source() -> String {
    std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bridge/scand-progress/main.swift"),
    )
    .unwrap()
}

#[test]
fn the_helper_knows_every_word_and_shows_the_notices_fixed_facts() {
    let source = swift_source();
    let mut words: Vec<&str> = ["live", "recovery", "scanning", "reading", "saving"].to_vec();
    words.extend(STEPS.map(step_name));
    words.extend(["saved", "feeder_empty", "paused", "attention"]);
    words.extend(ATTENTION_NAMES);
    for word in words {
        assert!(
            source.contains(&format!("\"{word}\"")),
            "the helper does not know {word:?}"
        );
    }
    for key in [
        "v",
        "gen",
        "seq",
        "kind",
        "stage",
        "step",
        "sheets",
        "pages",
        "elapsed_ms",
        "step_ms",
        "result",
        "attention",
    ] {
        assert!(
            source.contains(&format!("\"{key}\"")),
            "the helper does not know {key:?}"
        );
    }
    for what in ATTENTIONS {
        assert!(
            source.contains(&format!("\"{}\"", what.text())),
            "the helper does not show {:?}",
            what.text()
        );
    }
    assert!(source.contains(&format!("let maxLineBytes = {}", MAX_LINE - 1)));
    assert!(source.contains(&format!("number(\"v\") == {VERSION}")));
}

/// The helper this build placed beside its executables, if it built one.
fn built_helper() -> Option<PathBuf> {
    let exe = std::env::current_exe().unwrap();
    // target/<profile>/deps/<test binary>: the helper is in target/<profile>.
    let helper = exe.parent()?.parent()?.join("scand-progress");
    if env!("SCAND_PROGRESS_HELPER") == "built" {
        assert!(helper.is_file(), "built, but not at {}", helper.display());
        Some(helper)
    } else {
        eprintln!("the progress helper was not built: its own checks are not run");
        None
    }
}

#[test]
fn the_built_helper_passes_its_self_test() {
    let Some(helper) = built_helper() else {
        return;
    };
    let output = Command::new(helper).arg("--self-test").output().unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{text}");
    assert!(text.contains("all checks passed"), "{text}");
}

#[test]
fn the_built_helper_reads_every_line_this_side_writes() {
    let Some(helper) = built_helper() else {
        return;
    };
    let t0 = Instant::now();
    let mut input = String::new();
    let mut sequence = 0;
    // Each line made `at` ms in, its step begun at `step_at`.
    let mut add = |mut s: Snapshot, step_at: u64, at: u64| {
        sequence += 1;
        s.sequence = sequence;
        let ms = |ms: u64| t0 + Duration::from_millis(ms);
        input.push_str(&line(&s, ms(at), ms(step_at)));
    };
    let sheets = Count::Sheets(NonZeroU32::new(3).unwrap());
    let pages = Count::Pages(NonZeroU32::new(1).unwrap());
    add(snapshot(Step::Feeding, Count::None, t0), 0, 310);
    add(snapshot(Step::Feeding, sheets, t0), 0, 25_000);
    add(snapshot(Step::PreparingPages, sheets, t0), 26_000, 26_000);
    add(snapshot(Step::CheckingBlanks, sheets, t0), 27_000, 27_000);
    add(snapshot(Step::RecognisingText, pages, t0), 0, 98_000);
    add(snapshot(Step::ChoosingFilename, pages, t0), 99_000, 99_000);
    add(snapshot(Step::BuildingPdf, pages, t0), 100_000, 100_000);
    let mut last = snapshot(Step::BuildingPdf, pages, t0);
    last.terminal = Some(Terminal {
        outcome: Outcome::Saved,
        elapsed: Duration::from_secs(101),
    });
    add(last, 200_000, 200_000);
    let text = parse_only(&helper, &input);
    for row in [
        "row 1: Scanning",
        "row 2: No complete sheet yet",
        "row 2: 3 sheets scanned",
        "row 4: Preparing pages",
        "row 4: Checking for blank pages",
        "row 1: Reading",
        "row 2: 1 page",
        "row 3: Elapsed 1:38",
        // 98 s in the step, as the line's step time says.
        "row 4: Still recognising text \u{b7} 1:38 in this step",
        "row 4: Choosing a filename",
        "row 1: Saving",
        "row 1: Saved \u{b7} 1 page",
        "row 2: Elapsed 1:41",
        "end of input after the result",
    ] {
        assert!(text.contains(row), "no {row:?} in:\n{text}");
    }
    assert!(!text.contains("dropped"), "{text}");

    // A resumed document and every outcome's fixed fact.
    for (index, outcome) in OUTCOMES.into_iter().enumerate() {
        let mut s = snapshot(Step::CountingSheets, sheets, t0);
        s.kind = Kind::Recovery;
        let mut input = line(&s, t0, t0);
        s.sequence += 1;
        s.terminal = Some(Terminal {
            outcome,
            elapsed: Duration::from_secs(2),
        });
        input.push_str(&line(&s, t0, t0));
        let text = parse_only(&helper, &input);
        assert!(text.contains("row 1: Reading (resumed scan)"), "{text}");
        let fact = match outcome {
            Outcome::Saved => "Saved".to_owned(),
            Outcome::FeederEmpty => "Feeder empty".to_owned(),
            Outcome::Paused => Attention::Paused.text().to_owned(),
            Outcome::Attention(what) => what.text().to_owned(),
        };
        assert!(
            text.contains(&format!("row 1: {fact}\n")),
            "outcome {index}: no {fact:?} in:\n{text}"
        );
    }
}

#[test]
fn the_built_helper_ends_its_display_on_a_line_it_does_not_know() {
    let Some(helper) = built_helper() else {
        return;
    };
    let t0 = Instant::now();
    let good = line(&snapshot(Step::Feeding, Count::None, t0), t0, t0);
    for bad in [
        good.replace("\"v\":1", "\"v\":2"),
        good.replace("\"kind\"", "\"name\":\"x\",\"kind\""),
        good.replace("\"stage\":\"scanning\"", "\"stage\":\"saving\""),
        format!("{}\n", " ".repeat(MAX_LINE)),
        "not json\n".to_owned(),
    ] {
        let (ok, text) = run_parse_only(&helper, &format!("{good}{bad}"));
        assert!(!ok, "{bad:?}: {text}");
        assert!(text.contains("display ends"), "{bad:?}: {text}");
    }
}

fn run_parse_only(helper: &PathBuf, input: &str) -> (bool, String) {
    let mut child = Command::new(helper)
        .arg("--parse-only")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
    )
}

fn parse_only(helper: &PathBuf, input: &str) -> String {
    let (ok, text) = run_parse_only(helper, input);
    assert!(ok, "{text}");
    text
}
