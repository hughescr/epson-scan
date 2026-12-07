//! Trap metadata of a clean page: the one printed value that contradicts its context.
//!
//! A trap twin is a realistic page identical to its base page except for one
//! printed value (a total off by a digit, a tax that does not follow from the
//! rate, a box label changed). The truth is what is printed; the metadata says
//! which value that is and what the surrounding context would predict, so a
//! scorer can tell a reader that read the page from one that "fixed" it.

use std::fs;
use std::path::Path;

use serde_json::{Value, json};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trap {
    /// Short class: `total_sum`, `tax_rate`, `date_period`, `box_label`, `constant`, `name_spelling`,
    /// `line_arithmetic`, `check_digit`.
    pub kind: String,
    /// Human description of the field.
    pub field: String,
    /// Index of the truth line that carries the printed value.
    pub line: usize,
    /// The printed (wrong) value, as it appears in the truth line.
    pub printed: String,
    /// The value the context predicts, as it would appear in the truth line.
    pub expected: String,
    pub note: String,
}

impl Trap {
    pub fn to_json(&self) -> Value {
        json!({ "kind": self.kind, "field": self.field, "line": self.line, "printed": self.printed,
                "expected": self.expected, "note": self.note })
    }

    pub fn from_json(v: &Value) -> Result<Trap, String> {
        let s = |k: &str| v[k].as_str().map(str::to_string).ok_or_else(|| format!("trap.{k}"));
        Ok(Trap {
            kind: s("kind")?,
            field: s("field")?,
            line: v["line"].as_u64().ok_or("trap.line")? as usize,
            printed: s("printed")?,
            expected: s("expected")?,
            note: v["note"].as_str().unwrap_or_default().to_string(),
        })
    }
}

/// The trap of page `id` in a clean directory, from `<id>.meta.json`; `None` for a page without one
/// (every stress page, and every realistic base page).
pub fn load(dir: &Path, id: &str) -> Result<Option<Trap>, String> {
    let path = dir.join(format!("{id}.meta.json"));
    let Ok(text) = fs::read_to_string(&path) else { return Ok(None) };
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if v["trap"].is_null() {
        return Ok(None);
    }
    Trap::from_json(&v["trap"]).map(Some).map_err(|e| format!("{}: {e}", path.display()))
}
