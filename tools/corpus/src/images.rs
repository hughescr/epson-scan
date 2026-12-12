//! Standalone image files whose Spotlight metadata names a scanner. Metadata
//! only: the image files are never opened.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::process::Command;

use crate::discover::{FileStat, Roots, stat_file};

/// Words that mark scanner hardware or scanning software in a make, model or creator string.
pub const SCANNER_WORDS: [&str; 6] = ["scan", "epson", "fujitsu", "ricoh", "xerox", "brother"];

const ATTRS: [&str; 9] = [
    "kMDItemContentType",
    "kMDItemAcquisitionMake",
    "kMDItemAcquisitionModel",
    "kMDItemCreator",
    "kMDItemEncodingApplications",
    "kMDItemPixelWidth",
    "kMDItemPixelHeight",
    "kMDItemResolutionWidthDPI",
    "kMDItemResolutionHeightDPI",
];

#[derive(Debug)]
pub struct ImageRow {
    pub stat: FileStat,
    pub attrs: BTreeMap<&'static str, String>,
}

pub fn query() -> String {
    let fields = ["kMDItemAcquisitionMake", "kMDItemAcquisitionModel", "kMDItemCreator", "kMDItemEncodingApplications"];
    let clauses: Vec<String> =
        fields.iter().flat_map(|f| SCANNER_WORDS.iter().map(move |w| format!("{f} == \"*{w}*\"c"))).collect();
    format!("kMDItemContentTypeTree == \"public.image\" && ({})", clauses.join(" || "))
}

/// Values of one attribute for every result of `query` (`mdfind -attr`): path to value.
fn attr_values(home: &std::path::Path, query: &str, attr: &str) -> HashMap<PathBuf, String> {
    let Ok(out) = Command::new("mdfind").arg("-0").arg("-onlyin").arg(home).arg("-attr").arg(attr).arg(query).output() else {
        return HashMap::new();
    };
    let tag = format!("{attr} = ");
    let mut map = HashMap::new();
    for rec in out.stdout.split(|b| *b == 0).filter(|r| !r.is_empty()) {
        let rec = String::from_utf8_lossy(rec);
        if let Some(i) = rec.rfind(&tag) {
            let path = PathBuf::from(rec[..i].trim_end());
            let value = rec[i + tag.len()..].split_whitespace().collect::<Vec<_>>().join(" ");
            map.insert(path, if value == "(null)" { String::new() } else { value });
        }
    }
    map
}

pub fn mentions_scanner(attrs: &BTreeMap<&'static str, String>) -> bool {
    ["kMDItemAcquisitionMake", "kMDItemAcquisitionModel", "kMDItemCreator", "kMDItemEncodingApplications"].iter().any(|k| {
        attrs.get(k).is_some_and(|v| {
            let v = v.to_lowercase();
            SCANNER_WORDS.iter().any(|w| v.contains(w))
        })
    })
}

pub fn scanner_images(roots: &Roots) -> Vec<ImageRow> {
    let q = query();
    let per_attr: Vec<(&'static str, HashMap<PathBuf, String>)> =
        ATTRS.iter().map(|a| (*a, attr_values(&roots.home, &q, a))).collect();
    // Any attribute run lists the same files; the make run is the key set.
    let mut paths: Vec<PathBuf> = per_attr.iter().flat_map(|(_, m)| m.keys().cloned()).collect();
    paths.sort();
    paths.dedup();
    let mut rows = Vec::new();
    for p in paths {
        if roots.excluded(&p) {
            continue;
        }
        let attrs: BTreeMap<&'static str, String> =
            per_attr.iter().map(|(a, m)| (*a, m.get(&p).cloned().unwrap_or_default())).collect();
        if !mentions_scanner(&attrs) {
            continue;
        }
        let cloud = roots.location_kind(&p) == "CloudStorage";
        if let Some(stat) = stat_file(&p, cloud) {
            rows.push(ImageRow { stat, attrs });
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_names_each_word_and_field() {
        let q = query();
        assert!(q.contains("kMDItemAcquisitionModel == \"*epson*\"c"));
        assert!(q.contains("kMDItemEncodingApplications == \"*scan*\"c"));
    }

    #[test]
    fn phones_and_cameras_are_not_scanners() {
        let mut a: BTreeMap<&'static str, String> = BTreeMap::new();
        a.insert("kMDItemAcquisitionMake", "Apple".into());
        a.insert("kMDItemAcquisitionModel", "iPhone 16 Pro Max".into());
        assert!(!mentions_scanner(&a));
        a.insert("kMDItemAcquisitionModel", "EPSON ES-C320W".into());
        assert!(mentions_scanner(&a));
    }
}
