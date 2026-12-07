//! Reads the survey's own lists back (`scans.tsv`, `pages.jsonl`) for the curation steps: one
//! [`ListedDoc`] per scan document, exact duplicates collapsed, with the page numbers of its scan
//! pages and their image facts.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// One scan page as the survey saw it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ScanPage {
    pub n: u32,
    /// Main image pixel size (0 when the page had none).
    pub px: [u32; 2],
    pub dpi: [f64; 2],
    pub colour: String,
    pub codec: String,
}

/// One scan document of `scans.tsv`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ListedDoc {
    pub path: PathBuf,
    pub sha256: String,
    pub folder_group: String,
    /// `YYYY-MM-DD` (file modification date).
    pub modified: String,
    pub pages: u32,
    pub scan_pages: Vec<ScanPage>,
    pub family: String,
    pub phone_like: String,
    pub dpi_band: String,
    pub dpi_unreliable: bool,
    pub colour: String,
    pub compression: String,
    pub producer_os: String,
    pub page_size: String,
}

impl ListedDoc {
    pub fn year(&self) -> &str {
        self.modified.get(..4).unwrap_or("")
    }

    /// Capture source: `phone`, `scanner` (a scanner or copier brand in the producer), `mac` (a macOS
    /// producer: Preview, Image Capture, print to PDF) or `other`.
    pub fn capture(&self) -> &'static str {
        const SCANNERS: [&str; 10] =
            ["Epson", "Canon", "HP", "Kodak", "RICOH", "Konica", "Sharp", "Xerox", "Brother", "ScanSnap"];
        if matches!(self.phone_like.as_str(), "yes" | "likely") {
            "phone"
        } else if SCANNERS.contains(&self.family.as_str()) {
            "scanner"
        } else if self.producer_os == "macos" {
            "mac"
        } else {
            "other"
        }
    }

    /// Resolution group: `lo` (100 dpi or less, and 150), `200`, `300`, `hi` (400 and up), `odd`, or
    /// `unk` when the dpi says nothing (images placed at one pixel per point).
    pub fn dpi_group(&self) -> &'static str {
        if self.dpi_unreliable {
            return "unk";
        }
        match self.dpi_band.as_str() {
            "72" | "96" | "100" | "150" => "lo",
            "200" | "240" => "200",
            "300" => "300",
            "400" | "600" | "1200" => "hi",
            _ => "odd",
        }
    }

    /// The source stratum: capture, resolution group and colour mode, such as `scanner/300/bilevel`.
    pub fn stratum(&self) -> String {
        let colour = if self.colour.is_empty() { "unknown" } else { &self.colour };
        format!("{}/{}/{}", self.capture(), self.dpi_group(), colour)
    }

    pub fn scan_page(&self, n: u32) -> Option<&ScanPage> {
        self.scan_pages.iter().find(|p| p.n == n)
    }
}

/// What to leave out when reading the lists.
#[derive(Clone, Copy, Debug, Default)]
pub struct ListFilter {
    /// Keep files inside a development checkout (`in_git_repo` yes); they are usually fixtures.
    pub include_repos: bool,
}

/// Counts of what [`read_docs`] left out.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ListStats {
    pub rows: usize,
    pub duplicates: usize,
    pub repos: usize,
    pub marked_no: usize,
    pub no_scan_detail: usize,
}

fn tsv(text: &str) -> (HashMap<&str, usize>, Vec<Vec<&str>>) {
    let mut lines = text.lines();
    let header: HashMap<&str, usize> = lines.next().unwrap_or("").split('\t').enumerate().map(|(i, h)| (h, i)).collect();
    let rows = lines.filter(|l| !l.is_empty()).map(|l| l.split('\t').collect()).collect();
    (header, rows)
}

#[derive(Deserialize)]
struct JsonImage {
    px: Option<[u32; 2]>,
    dpi: Option<[f64; 2]>,
    colour: Option<String>,
    codec: Option<String>,
}

#[derive(Deserialize)]
struct JsonPage {
    n: u32,
    scan: bool,
    image: Option<JsonImage>,
}

#[derive(Deserialize)]
struct JsonDoc {
    path: String,
    detail: Vec<JsonPage>,
}

/// Scan pages per path from `pages.jsonl`.
pub fn read_scan_pages(path: &Path) -> io::Result<HashMap<PathBuf, Vec<ScanPage>>> {
    let text = fs::read_to_string(path)?;
    let mut out = HashMap::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let doc: JsonDoc = serde_json::from_str(line).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        let pages: Vec<ScanPage> = doc
            .detail
            .into_iter()
            .filter(|p| p.scan)
            .map(|p| {
                let img = p.image;
                ScanPage {
                    n: p.n,
                    px: img.as_ref().and_then(|i| i.px).unwrap_or([0, 0]),
                    dpi: img.as_ref().and_then(|i| i.dpi).unwrap_or([0.0, 0.0]),
                    colour: img.as_ref().and_then(|i| i.colour.clone()).unwrap_or_default(),
                    codec: img.as_ref().and_then(|i| i.codec.clone()).unwrap_or_default(),
                }
            })
            .collect();
        if !pages.is_empty() {
            out.insert(PathBuf::from(doc.path), pages);
        }
    }
    Ok(out)
}

/// The scan documents of `dir/scans.tsv` with their scan pages from `dir/pages.jsonl`, one per set of
/// byte-identical copies (the copy ranked first), in list order.
pub fn read_docs(dir: &Path, filter: ListFilter) -> io::Result<(Vec<ListedDoc>, ListStats)> {
    let text = fs::read_to_string(dir.join("scans.tsv"))?;
    let pages = read_scan_pages(&dir.join("pages.jsonl"))?;
    let (h, rows) = tsv(&text);
    let need = ["path", "sha256", "modified", "pages", "folder_group"];
    if let Some(missing) = need.iter().find(|c| !h.contains_key(*c)) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("scans.tsv has no {missing} column")));
    }
    let mut stats = ListStats::default();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut out = Vec::new();
    for r in rows {
        stats.rows += 1;
        let get = |c: &str| h.get(c).and_then(|&i| r.get(i)).copied().unwrap_or("");
        let keep = get("keep").trim().to_ascii_lowercase();
        if keep == "n" || keep == "no" {
            stats.marked_no += 1;
            continue;
        }
        if get("in_git_repo") == "yes" && !filter.include_repos {
            stats.repos += 1;
            continue;
        }
        let sha = get("sha256").to_string();
        // One copy of each set of byte-identical files: the survey's first-ranked copy.
        let rank = get("dup_rank");
        if (!rank.is_empty() && rank != "1") || (!sha.is_empty() && seen.contains(&sha)) {
            stats.duplicates += 1;
            continue;
        }
        let path = PathBuf::from(get("path"));
        let Some(scan_pages) = pages.get(&path).cloned() else {
            stats.no_scan_detail += 1;
            continue;
        };
        seen.insert(sha.clone());
        out.push(ListedDoc {
            path,
            sha256: sha,
            folder_group: get("folder_group").into(),
            modified: get("modified").into(),
            pages: get("pages").parse().unwrap_or(0),
            scan_pages,
            family: get("family").into(),
            phone_like: get("phone_like").into(),
            dpi_band: get("dpi_band").into(),
            dpi_unreliable: get("dpi_unreliable") == "yes",
            colour: get("colour").into(),
            compression: get("compression").into(),
            producer_os: get("producer_os").into(),
            page_size: get("page_size").into(),
        });
    }
    Ok((out, stats))
}

/// The scan pages triage reads: all when there are at most `cap`; otherwise the first 6, the last 6
/// and every k-th page between them, k chosen so at most `cap` are read. Returns the page numbers and
/// a description of the sampling.
pub fn triage_pages(scan: &[u32], cap: usize) -> (Vec<u32>, String) {
    let cap = cap.max(13);
    if scan.len() <= cap {
        return (scan.to_vec(), "all".into());
    }
    let ends = 6;
    let middle = &scan[ends..scan.len() - ends];
    let room = cap - 2 * ends;
    let k = middle.len().div_ceil(room);
    let mut v: Vec<u32> = scan[..ends].to_vec();
    v.extend(middle.iter().step_by(k));
    v.extend(&scan[scan.len() - ends..]);
    (v, format!("first{ends}+last{ends}+every{k}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_documents_are_read_whole() {
        let s: Vec<u32> = (1..=40).collect();
        assert_eq!(triage_pages(&s, 40), (s.clone(), "all".to_string()));
    }

    #[test]
    fn long_documents_keep_both_ends_and_a_stride() {
        let s: Vec<u32> = (1..=300).collect();
        let (v, how) = triage_pages(&s, 40);
        assert!(v.len() <= 40, "{}", v.len());
        assert_eq!(&v[..6], &[1, 2, 3, 4, 5, 6]);
        assert_eq!(&v[v.len() - 6..], &[295, 296, 297, 298, 299, 300]);
        assert_eq!(how, "first6+last6+every11");
        assert!(v.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn strata_group_capture_dpi_and_colour() {
        let d = ListedDoc {
            family: "Epson".into(),
            phone_like: "no".into(),
            dpi_band: "300".into(),
            colour: "bilevel".into(),
            ..ListedDoc::default()
        };
        assert_eq!(d.stratum(), "scanner/300/bilevel");
        let p = ListedDoc { phone_like: "likely".into(), dpi_band: "odd".into(), colour: "colour".into(), ..d.clone() };
        assert_eq!(p.stratum(), "phone/odd/colour");
        let u = ListedDoc { dpi_unreliable: true, family: "Quartz PDFContext".into(), producer_os: "macos".into(), ..d };
        assert_eq!(u.stratum(), "mac/unk/bilevel");
    }
}
