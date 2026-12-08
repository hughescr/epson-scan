//! Reads a generated set and one or more directories of readings and scores every variant of each: the rows
//! that [`crate::report`] turns into tables.

use std::collections::BTreeSet;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde_json::Value;

use crate::markup::words;
use crate::report::{Row, TrapRow};
use crate::score::{Score, classify_trap, score_variant, variant_truth};
use crate::trap::Trap;

/// A directory of readings (`<variant id>.txt`) and the name its column carries in the tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Readings {
    pub name: String,
    pub dir: PathBuf,
}

impl Readings {
    /// `NAME=DIR` or just `DIR` (named after its last component). A name has no `/`, so a path that contains `=` is a path.
    pub fn parse(arg: &str) -> Readings {
        match arg.split_once('=') {
            Some((name, dir)) if !name.is_empty() && !name.contains('/') => Readings { name: name.to_string(), dir: dir.into() },
            _ => Readings {
                name: Path::new(arg).file_name().map_or_else(|| arg.to_string(), |n| n.to_string_lossy().into_owned()),
                dir: arg.into(),
            },
        }
    }
}

/// Reading sets whose names are all different, or the first repeated name.
pub fn check_names(sets: &[Readings]) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    match sets.iter().find(|s| !seen.insert(s.name.as_str())) {
        Some(s) => Err(format!("two reading sets are called `{}`: name them with --readings NAME=DIR", s.name)),
        None => Ok(()),
    }
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default()
}

fn read_json(path: &Path) -> Result<Value, String> {
    serde_json::from_str(&fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// One row per (reading set, variant), reading sets in the order given and variants in the set's index order.
/// `only`, when given, restricts the variants to those ids. A reading file that does not exist is a `noread` row;
/// one that cannot be read is an error.
pub fn collect(set: &Path, sets: &[Readings], only: Option<&BTreeSet<String>>) -> Result<Vec<Row>, String> {
    let index = read_json(&set.join("index.json"))?;
    let variants: Vec<&Value> = index["variants"]
        .as_array()
        .ok_or("index.json: no variants")?
        .iter()
        .filter(|v| only.is_none_or(|o| o.contains(v["variant"].as_str().unwrap_or_default())))
        .collect();
    let per_variant: Vec<Vec<Row>> = variants.par_iter().map(|v| score_one(set, v, sets)).collect::<Result<_, _>>()?;
    Ok((0..sets.len()).flat_map(|c| per_variant.iter().map(move |rows| rows[c].clone())).collect())
}

/// The rows of one variant, one per reading set.
fn score_one(set: &Path, v: &Value, sets: &[Readings]) -> Result<Vec<Row>, String> {
    let id = v["variant"].as_str().unwrap_or_default();
    let m = read_json(&set.join(v["manifest"].as_str().unwrap_or_default()))?;
    let truth_file = set.join(m["truth"]["file"].as_str().unwrap_or_default());
    let truth_text = fs::read_to_string(&truth_file).map_err(|e| format!("{}: {e}", truth_file.display()))?;
    let truth: Vec<String> = truth_text.lines().map(str::to_string).collect();
    let excluded: Vec<usize> = m["scoring_exclude_lines"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_u64().and_then(|n| usize::try_from(n).ok())).collect())
        .unwrap_or_default();
    let inserted = strings(&m["inserted_text"]);
    let trap = if m["trap"].is_null() { None } else { Some(Trap::from_json(&m["trap"]).map_err(|e| format!("{id}: {e}"))?) };
    let truth_words = words(&variant_truth(&truth, &excluded)).len();
    let text = |key: &str| m[key].as_str().unwrap_or_default().to_string();
    let sev = m["severity"].as_str().unwrap_or("-").to_string();
    sets.iter()
        .map(|s| {
            let path = s.dir.join(format!("{id}.txt"));
            let reading = match fs::read_to_string(&path) {
                Ok(t) => Some(t),
                Err(e) if e.kind() == ErrorKind::NotFound => None,
                Err(e) => return Err(format!("{}: {e}", path.display())),
            };
            let (score, trap) = match &reading {
                Some(r) => (
                    score_variant(&truth, &excluded, r, &inserted),
                    trap.as_ref().map(|t| TrapRow {
                        outcome: classify_trap(&truth, &words(r).join(" "), t, &excluded),
                        kind: t.kind.clone(),
                        printed: t.printed.clone(),
                        expected: t.expected.clone(),
                    }),
                ),
                None => (Score { words: truth_words, ..Score::default() }, None),
            };
            Ok(Row {
                cfg: s.name.clone(),
                variant: id.to_string(),
                page: text("page"),
                family: text("family"),
                label: text("label"),
                sev: sev.clone(),
                excluded: excluded.len(),
                score,
                noread: reading.is_none(),
                trap,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readings_are_named_by_flag_or_by_directory() {
        assert_eq!(Readings::parse("V=/x/y/readings"), Readings { name: "V".into(), dir: "/x/y/readings".into() });
        assert_eq!(Readings::parse("/x/y/readings"), Readings { name: "readings".into(), dir: "/x/y/readings".into() });
        // a path with `=` in a directory is a path, not a name
        assert_eq!(Readings::parse("/x/a=b/c").name, "c");
        assert_eq!(Readings::parse("rel").name, "rel");
    }

    #[test]
    fn two_sets_with_one_name_are_refused() {
        let a = Readings::parse("/a/r");
        let b = Readings::parse("/b/r");
        assert!(check_names(&[a.clone(), b]).unwrap_err().contains("`r`"));
        assert!(check_names(&[a, Readings::parse("X=/b/r")]).is_ok());
    }
}
