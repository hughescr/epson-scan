//! The lines the job worker's display supervisor ([`super::display`]) writes
//! to the display helper `scand-progress` (`bridge/scand-progress/main.swift`
//! reads them): the one definition of the format, version [`VERSION`].
//!
//! # A line
//!
//! One JSON object and a newline per snapshot, its keys in this order:
//!
//! | key | value |
//! | --- | --- |
//! | `v` | [`VERSION`] |
//! | `gen` | the generation ([`Snapshot::generation`]) |
//! | `seq` | its sequence within the generation |
//! | `kind` | `live` or `recovery` ([`Kind`]) |
//! | `stage` | `scanning`, `reading` or `saving`: the stage of `step` |
//! | `step` | `feeding`, `preparing_pages`, `counting_sheets`, `checking_blanks`, `recognising_text`, `choosing_filename` or `building_pdf` ([`Step`]) |
//! | `sheets` or `pages` | the count, 1 or more; neither key when there is none ([`Count`]) |
//! | `elapsed_ms` | milliseconds since the work began, when the line was made; frozen on the last line |
//! | `step_ms` | live lines only: milliseconds since the supervisor first saw this step |
//! | `result` | the last line only: `saved`, `feeder_empty`, `paused` or `attention` ([`Outcome`]) |
//! | `attention` | with `"result":"attention"` only: one of [`ATTENTION_NAMES`] |
//!
//! For example:
//!
//! ```text
//! {"v":1,"gen":4,"seq":1,"kind":"live","stage":"scanning","step":"feeding","elapsed_ms":310,"step_ms":0}
//! {"v":1,"gen":4,"seq":6,"kind":"live","stage":"reading","step":"recognising_text","pages":3,"elapsed_ms":38012,"step_ms":1200}
//! {"v":1,"gen":4,"seq":8,"kind":"live","stage":"saving","step":"building_pdf","pages":3,"elapsed_ms":46230,"result":"saved"}
//! {"v":1,"gen":5,"seq":3,"kind":"recovery","stage":"reading","step":"checking_blanks","sheets":2,"elapsed_ms":1450,"result":"attention","attention":"all_blank"}
//! ```
//!
//! Every value is a number no larger than [`MAX_NUMBER`] (exact in every
//! JSON reader) or one of the fixed words above: no field can carry a
//! document's name, a path, a title or page text, and nothing needs
//! escaping. A line is at most [`MAX_LINE`] bytes, its newline included:
//! `PIPE_BUF` on macOS, so one write of a line to the helper's pipe is
//! atomic. The helper never reads half a line, and a write that finds no
//! room writes nothing.
//!
//! The helper refuses a line of another version, with a key it does not
//! know, with a stage that is not its step's, or above the length: its
//! display then ends. A new field or value is a new version.

use std::fmt::Write as _;
use std::time::{Duration, Instant};

use super::{Count, Kind, Outcome, Snapshot, Stage, Step};
use crate::notify::Attention;

/// The version of the lines (`"v"`).
pub const VERSION: u32 = 1;

/// The longest line, its newline included: `PIPE_BUF` on macOS.
pub const MAX_LINE: usize = 512;

/// The largest number a line carries (2^53 - 1): a larger value is written
/// as this.
pub const MAX_NUMBER: u64 = (1 << 53) - 1;

/// The names of the [`Attention`]s, as `"attention"` carries them, in the
/// order of `progress::ATTENTIONS` (the order of [`Attention`]'s variants).
pub const ATTENTION_NAMES: [&str; 11] = [
    "could_not_start",
    "incomplete_pdf",
    "all_blank",
    "kept_no_pdf",
    "no_pages_scanned",
    "did_not_finish",
    "interrupted",
    "paused",
    "quarantined",
    "service_failed",
    "vision_damaged",
];

/// `kind`'s word.
#[must_use]
pub const fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Live => "live",
        Kind::Recovery => "recovery",
    }
}

/// `stage`'s word.
#[must_use]
pub const fn stage_name(stage: Stage) -> &'static str {
    match stage {
        Stage::Scanning => "scanning",
        Stage::Reading => "reading",
        Stage::Saving => "saving",
    }
}

/// `step`'s word.
#[must_use]
pub const fn step_name(step: Step) -> &'static str {
    match step {
        Step::Feeding => "feeding",
        Step::PreparingPages => "preparing_pages",
        Step::CountingSheets => "counting_sheets",
        Step::CheckingBlanks => "checking_blanks",
        Step::RecognisingText => "recognising_text",
        Step::ChoosingFilename => "choosing_filename",
        Step::BuildingPdf => "building_pdf",
    }
}

/// `attention`'s word.
#[must_use]
pub fn attention_name(attention: Attention) -> &'static str {
    let index = usize::try_from(super::attention_index(attention)).unwrap_or(0);
    ATTENTION_NAMES[index]
}

/// `duration` in whole milliseconds, at most [`MAX_NUMBER`].
fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).map_or(MAX_NUMBER, |ms| ms.min(MAX_NUMBER))
}

/// The line for `snapshot`, made at `now`, its newline included: the step
/// was first seen at `step_since` (for `step_ms`; not on the last line).
/// Never longer than [`MAX_LINE`].
#[must_use]
pub fn line(snapshot: &Snapshot, now: Instant, step_since: Instant) -> String {
    let mut out = String::with_capacity(MAX_LINE);
    let _ = write!(
        out,
        r#"{{"v":{VERSION},"gen":{},"seq":{},"kind":"{}","stage":"{}","step":"{}""#,
        snapshot.generation.min(MAX_NUMBER),
        snapshot.sequence.min(MAX_NUMBER),
        kind_name(snapshot.kind),
        stage_name(snapshot.stage()),
        step_name(snapshot.step),
    );
    match snapshot.count {
        Count::None => {}
        Count::Sheets(n) => {
            let _ = write!(out, r#","sheets":{n}"#);
        }
        Count::Pages(n) => {
            let _ = write!(out, r#","pages":{n}"#);
        }
    }
    let _ = write!(out, r#","elapsed_ms":{}"#, millis(snapshot.elapsed(now)));
    match snapshot.terminal {
        None => {
            let in_step = now.saturating_duration_since(step_since);
            let _ = write!(out, r#","step_ms":{}"#, millis(in_step));
        }
        Some(terminal) => match terminal.outcome {
            Outcome::Saved => out.push_str(r#","result":"saved""#),
            Outcome::FeederEmpty => out.push_str(r#","result":"feeder_empty""#),
            Outcome::Paused => out.push_str(r#","result":"paused""#),
            Outcome::Attention(what) => {
                let _ = write!(
                    out,
                    r#","result":"attention","attention":"{}""#,
                    attention_name(what)
                );
            }
        },
    }
    out.push_str("}\n");
    debug_assert!(out.len() <= MAX_LINE, "a progress line is too long");
    out
}

#[cfg(test)]
mod tests;
