//! `panel diag-orderfree`: the ordered score and the order-free recall
//! ([`crate::orderfree`]) of every reading `panel diag` holds, on the same
//! inputs.
//!
//! The readings are those of [`super::analyse_pipeline`]: Vision's words in
//! scand's layout order (`vision`), the pipeline's replayed text in the same
//! lines (`pipeline`), Ovis's raw reading from the dump (`ovis`), PaddleOCR-VL's
//! block readings from the dump, failed blocks absent (`paddle`), and where the
//! run folder has them the recorded default run (`default-run`) and the
//! recorded `--recover-missed` run (`recover-run`). A page whose Vision result
//! failed has no Vision and pipeline reading. The counts are also given per
//! state of the page's Ovis reading (`pg-ovis`), as `panel diag` gives them.
//! Only counts are written.

use std::collections::BTreeMap;

use scand::correct::Aligner;

use super::{PageJob, Tally, flatten_lines, reading_of, replay};
use crate::orderfree::{DEFINITIONS, PageResult, put, put_union, read_page, render, render_groups};
use crate::reading::Reading;

const READERS: [&str; 6] = ["vision", "pipeline", "ovis", "paddle", "default-run", "recover-run"];
const UNIONS: [&[&str]; 2] = [&["vision", "ovis"], &["vision", "ovis", "paddle"]];

fn union_name(u: &[&str]) -> String {
    u.join("+")
}

/// All counts of one page, under the group `all` and under the group of the
/// state of the page's Ovis reading.
pub fn analyse(al: &mut Aligner, job: &PageJob) -> Tally {
    let refs = &job.refs;
    let dump = &job.dump;
    let mut readings: Vec<(&str, Option<Reading>)> = Vec::new();
    let state = if let Some(vpage) = &job.vision {
        let rep = replay(vpage, dump);
        readings.push(("vision", Some(reading_of(&rep.words, &rep.lines).0)));
        readings.push(("pipeline", Some(reading_of(&rep.final_text, &rep.lines).0)));
        rep.ovis_page_state()
    } else {
        readings.push(("vision", None));
        readings.push(("pipeline", None));
        "no Vision result"
    };
    readings.push(("ovis", dump.ovis.as_deref().and_then(|s| Reading::parse(s).ok())));
    let pad: String = dump.paddle.values().map(String::as_str).collect::<Vec<_>>().join("\n\n");
    readings.push(("paddle", (!dump.paddle.is_empty()).then(|| Reading::parse(&pad).ok()).flatten()));
    if let Some(lines) = &job.rec_a {
        readings.push(("default-run", Some(Reading::parse(&lines.join("\n")).unwrap_or_default())));
    }
    if let Some(lines) = &job.rec_b {
        let (flat, ranges) = flatten_lines(lines);
        let texts: Vec<String> = flat.into_iter().map(|(w, _)| w).collect();
        readings.push(("recover-run", Some(reading_of(&texts, &ranges).0)));
    }
    let results: Vec<(&str, PageResult)> = readings.iter().map(|(n, rd)| (*n, read_page(al, refs, rd.as_ref()))).collect();
    let mut page = Tally::default();
    for (n, r) in &results {
        put(&mut page, n, r);
    }
    for u in UNIONS {
        let sel: Vec<&PageResult> = u.iter().filter_map(|n| results.iter().find(|(x, _)| x == n)).map(|(_, r)| r).collect();
        put_union(&mut page, &union_name(u), refs, &sel);
    }
    page.0.insert("pages".into(), [1, 0, 0]);
    let mut out = Tally::default();
    for group in ["all".to_owned(), format!("pg-ovis={state}")] {
        out.merge(Tally(page.0.iter().map(|(k, v)| (format!("{group}|{k}"), *v)).collect()));
    }
    out
}

/// The report of a run's grouped counts.
pub fn render_run(total: &Tally) -> String {
    let mut groups: BTreeMap<String, Tally> = BTreeMap::new();
    for (k, v) in &total.0 {
        if let Some((g, rest)) = k.split_once('|') {
            groups.entry(g.to_owned()).or_default().0.insert(rest.to_owned(), *v);
        }
    }
    let all = groups.remove("all").unwrap_or_default();
    let readers: Vec<String> =
        READERS.iter().filter(|n| all.0.contains_key(&format!("{n}/ord/truth"))).map(|n| (*n).to_owned()).collect();
    let unions: Vec<String> = UNIONS.iter().map(|u| union_name(u)).collect();
    let mut out = format!(
        "{DEFINITIONS}readings: Vision in layout order, the replayed pipeline, Ovis and Paddle from the dump, the recorded runs\n\n"
    );
    out.push_str(&render(&all, &readers, &unions));
    if !readers.is_empty() {
        out.push_str(&render_groups(&groups, &readers));
    }
    out
}
