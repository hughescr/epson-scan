//! The output files: tab-separated lists for the user to prune, the per-page
//! detail file, the README and an aggregate summary. Everything derived from
//! the documents is a number, a class name or a metadata string (creator and
//! producer); no document text is stored.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::analyze::DocReport;
use crate::discover::{Roots, iso_date};
use crate::fetch::FetchSummary;
use crate::images::ImageRow;
use crate::model::{PageClass, likely_paperwork};
use crate::names::{self, NameHints};
use crate::run::{FileResult, Outcome};
use crate::textstats::KEYWORD_GROUPS;

pub const README: &str = include_str!("readme.txt");

fn clean(s: &str) -> String {
    s.chars().map(|c| if c == '\t' || c == '\n' || c == '\r' { ' ' } else { c }).collect()
}

fn write_tsv(path: &Path, header: &[&str], rows: &[Vec<String>]) -> io::Result<()> {
    let mut s = String::new();
    s.push_str(&header.join("\t"));
    s.push('\n');
    for r in rows {
        debug_assert_eq!(r.len(), header.len());
        s.push_str(&r.iter().map(|c| clean(c)).collect::<Vec<_>>().join("\t"));
        s.push('\n');
    }
    fs::write(path, s)
}

fn sha_of(r: &FileResult) -> Option<&str> {
    match &r.outcome {
        Outcome::Analysed { sha256, .. } => Some(sha256),
        Outcome::Skipped { sha256, .. } => sha256.as_deref(),
    }
}

fn parent_and_name(r: &FileResult) -> (String, String) {
    let p = &r.stat.path;
    (
        p.parent().map(|d| d.to_string_lossy().into_owned()).unwrap_or_default(),
        p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
    )
}

const COMMON: [&str; 26] = [
    "keep",
    "path",
    "location",
    "size_bytes",
    "modified",
    "pages",
    "pages_checked",
    "class",
    "scan_pages",
    "scan_text_layer_pages",
    "born_pages",
    "mixed_pages",
    "empty_pages",
    "unknown_pages",
    "page_w_pt",
    "page_h_pt",
    "page_size",
    "creator",
    "producer",
    "family",
    "encrypted",
    "sha256",
    "dup_group",
    "dup_rank",
    "in_git_repo",
    "folder_group",
];

/// Follows `COMMON` and the `name_*` columns.
const SCAN_EXTRA: [&str; 13] = [
    "dpi_median",
    "dpi_band",
    "dpi_unreliable",
    "pixels_w",
    "pixels_h",
    "colour",
    "compression",
    "text_layer",
    "producer_os",
    "phone_like",
    "name_hint_count",
    "type3_pages",
    "truncated",
];

const BORN_EXTRA_HEAD: [&str; 5] = ["likely_paperwork", "chars_per_page", "digit_share", "currency_symbols", "tabular_lines"];
const BORN_EXTRA_TAIL: [&str; 2] = ["type3_pages", "truncated"];

fn yn(b: bool) -> String {
    if b { "yes" } else { "no" }.into()
}

struct Dups {
    /// Group label (`d0001`) and rank (1 is the first path in sort order) per file index.
    of: BTreeMap<usize, (String, u32)>,
    groups: Vec<(String, Vec<usize>)>,
}

fn find_dups(results: &[FileResult]) -> Dups {
    let mut by_sha: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, r) in results.iter().enumerate() {
        if let Some(sha) = sha_of(r) {
            by_sha.entry(sha).or_default().push(i);
        }
    }
    let mut of = BTreeMap::new();
    let mut groups = Vec::new();
    for mut idxs in by_sha.into_values().filter(|v| v.len() > 1) {
        idxs.sort_by(|a, b| results[*a].stat.path.cmp(&results[*b].stat.path));
        let label = format!("d{:04}", groups.len() + 1);
        for (rank, i) in idxs.iter().enumerate() {
            of.insert(*i, (label.clone(), rank as u32 + 1));
        }
        groups.push((label, idxs));
    }
    Dups { of, groups }
}

/// True when some folder above the file (below the home folder) holds a `.git`: a development
/// checkout, where PDFs are usually fixtures, build output or downloaded references.
fn in_git_repo(path: &Path, home: &Path, cache: &mut HashMap<PathBuf, bool>) -> bool {
    let Some(dir) = path.parent() else { return false };
    if dir == home || !dir.starts_with(home) {
        return false;
    }
    if let Some(hit) = cache.get(dir) {
        return *hit;
    }
    let found = dir.join(".git").exists() || in_git_repo(dir, home, cache);
    cache.insert(dir.to_path_buf(), found);
    found
}

#[allow(clippy::too_many_arguments)]
fn common_cells(
    r: &FileResult,
    roots: &Roots,
    rep: &DocReport,
    sha: &str,
    dups: &Dups,
    idx: usize,
    in_repo: bool,
    hints: &NameHints,
) -> Vec<String> {
    let (gl, gr) = dups.of.get(&idx).map_or((String::new(), String::new()), |(l, k)| (l.clone(), k.to_string()));
    let (w, h) = rep.pages.first().map_or((0.0, 0.0), |p| (p.w_pt, p.h_pt));
    let mut cells = vec![
        String::new(),
        r.stat.path.to_string_lossy().into_owned(),
        roots.location_kind(&r.stat.path).into(),
        r.stat.size.to_string(),
        iso_date(r.stat.mtime),
        rep.pages_total.to_string(),
        rep.analysed().to_string(),
        rep.file_class().name().into(),
        (rep.count(PageClass::ScanImageOnly) + rep.count(PageClass::ScanWithTextLayer)).to_string(),
        rep.count(PageClass::ScanWithTextLayer).to_string(),
        rep.count(PageClass::BornDigital).to_string(),
        rep.count(PageClass::Mixed).to_string(),
        rep.count(PageClass::Empty).to_string(),
        rep.count(PageClass::Unknown).to_string(),
        format!("{w:.0}"),
        format!("{h:.0}"),
        crate::model::page_size_name(w, h).into(),
        rep.creator.clone(),
        rep.producer.clone(),
        rep.family.into(),
        yn(rep.encrypted),
        sha.into(),
        gl,
        gr,
        yn(in_repo),
        roots.folder_group(&r.stat.path),
    ];
    cells.extend(hints.cells());
    cells
}

/// Scan files of one `folder_group`, for `scan_folders.tsv`.
#[derive(Default)]
struct GroupAcc {
    location: &'static str,
    files: u64,
    pages: u64,
    scan_pages: u64,
    bytes: u64,
    dpi: Counts,
    colour: Counts,
    family: Counts,
    os: Counts,
    phone: Counts,
    text: Counts,
}

const GROUP_HEAD: [&str; 13] = [
    "keep",
    "folder_group",
    "location",
    "files",
    "pages",
    "scan_pages",
    "size_bytes",
    "dpi_bands",
    "colour",
    "producer_families",
    "producer_os",
    "phone_like",
    "text_layer",
];

impl GroupAcc {
    fn row(&self, group: &str) -> Vec<String> {
        vec![
            String::new(),
            group.into(),
            self.location.into(),
            self.files.to_string(),
            self.pages.to_string(),
            self.scan_pages.to_string(),
            self.bytes.to_string(),
            self.dpi.mix(),
            self.colour.mix(),
            self.family.mix(),
            self.os.mix(),
            self.phone.mix(),
            self.text.mix(),
        ]
    }
}

/// A header made of `base` followed by the `name_*` columns.
fn with_name_columns(base: &[&'static str]) -> Vec<&'static str> {
    let mut h = base.to_vec();
    h.extend(names::COLUMNS);
    h
}

#[derive(Default)]
pub struct Counts(pub BTreeMap<String, u64>);

impl Counts {
    fn bump(&mut self, k: impl Into<String>) {
        *self.0.entry(k.into()).or_default() += 1;
    }

    fn add(&mut self, k: impl Into<String>, n: u64) {
        *self.0.entry(k.into()).or_default() += n;
    }

    /// `300=12;200=3`: most common first, for a spreadsheet cell.
    fn mix(&self) -> String {
        let mut v: Vec<(&String, &u64)> = self.0.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        v.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(";")
    }

    fn line(&self) -> String {
        if self.0.is_empty() {
            return "(none)".into();
        }
        self.0.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(", ")
    }
}

/// Write every list and return the summary text. `fetch` is the outcome of a `--materialize` run.
pub fn write_all(
    results: &[FileResult],
    roots: &Roots,
    images: &[ImageRow],
    fetch: Option<&FetchSummary>,
    out: &Path,
) -> io::Result<String> {
    fs::create_dir_all(out)?;
    let dups = find_dups(results);

    let mut groups: BTreeMap<String, GroupAcc> = BTreeMap::new();
    let mut scan_rows: Vec<(String, String, Vec<String>)> = Vec::new();
    let mut born_rows: Vec<(u32, String, Vec<String>)> = Vec::new();
    let mut skip_rows: Vec<(String, String, Vec<String>)> = Vec::new();
    // Cloud placeholders: (scan_hint, size, path, row). They are listed here only, not in skipped.tsv.
    let mut nd_rows: Vec<(u32, u64, String, Vec<String>)> = Vec::new();
    let mut pages_jsonl = String::new();
    let mut repo_cache: HashMap<PathBuf, bool> = HashMap::new();

    let mut s = Summary::default();
    for (i, r) in results.iter().enumerate() {
        let loc = roots.location_kind(&r.stat.path);
        s.found.bump(loc);
        let hints = NameHints::of_path(&r.stat.path, &roots.home);
        match &r.outcome {
            Outcome::Skipped { reason, detail, sha256 } => {
                s.skipped.bump(*reason);
                s.skipped_bytes.add(*reason, r.stat.size);
                s.skipped_by_loc.bump(format!("{reason}/{loc}"));
                // A placeholder stays in not_downloaded.tsv; one that failed to download also goes to skipped.tsv.
                if matches!(*reason, "not_downloaded" | "download_failed" | "download_timeout") {
                    let score = hints.scan_hint(r.stat.size);
                    s.add_not_downloaded(score, r.stat.size, &hints);
                    let mut row = vec![
                        String::new(),
                        r.stat.path.to_string_lossy().into_owned(),
                        loc.into(),
                        r.stat.size.to_string(),
                        iso_date(r.stat.mtime),
                        score.to_string(),
                    ];
                    row.extend(hints.cells());
                    nd_rows.push((score, r.stat.size, r.stat.path.to_string_lossy().into_owned(), row));
                    if *reason == "not_downloaded" {
                        continue;
                    }
                }
                let (parent, name) = parent_and_name(r);
                let mut row = vec![
                    String::new(),
                    r.stat.path.to_string_lossy().into_owned(),
                    loc.into(),
                    r.stat.size.to_string(),
                    iso_date(r.stat.mtime),
                    (*reason).into(),
                    detail.clone(),
                    sha256.clone().unwrap_or_default(),
                ];
                row.extend(hints.cells());
                skip_rows.push((parent, name, row));
            }
            Outcome::Analysed { sha256, report } => {
                let class = report.file_class();
                s.analysed.bump(loc);
                s.file_class.bump(class.name());
                s.file_class_pages.add(class.name(), u64::from(report.pages_total));
                for c in PageClass::ALL {
                    s.page_class.add(c.name(), u64::from(report.count(c)));
                }
                s.pages_checked += u64::from(report.analysed());
                s.pages_total += u64::from(report.pages_total);
                if report.truncated {
                    s.truncated += 1;
                }
                if report.type3_pages() > 0 {
                    s.type3_files += 1;
                }
                s.damaged_pages += report.pages.iter().filter(|p| p.damaged).count() as u64;
                if report.encrypted {
                    s.encrypted_readable += 1;
                }
                s.family_class.bump(format!("{}|{}", report.family, class.name()));
                if std::env::var_os("CORPUS_CHECK_DIR").is_some_and(|d| r.stat.path.starts_with(d)) {
                    s.epson_folder_class.bump(class.name());
                    for pc in PageClass::ALL {
                        s.epson_folder_pages.add(pc.name(), u64::from(report.count(pc)));
                    }
                }
                let in_repo = in_git_repo(&r.stat.path, &roots.home, &mut repo_cache);
                let cells = common_cells(r, roots, report, sha256, &dups, i, in_repo, &hints);
                let (parent, name) = parent_and_name(r);
                let scan_pages = report.count(PageClass::ScanImageOnly) + report.count(PageClass::ScanWithTextLayer);
                let born_pages = report.count(PageClass::BornDigital);

                // Any file with a scan page is in scans.tsv, whatever its file class, so a long document
                // with a scanned body is not lost; a file with scan and born-digital pages is also in
                // born_digital.tsv.
                let listed_scan = scan_pages > 0;
                let listed_born = born_pages > 0 && matches!(class, PageClass::BornDigital | PageClass::Mixed);

                // per-page detail: for a scan page, the page number and image pixel size, dpi, colour mode,
                // codec and whether a text layer exists
                let pages: Vec<serde_json::Value> = report
                    .pages
                    .iter()
                    .map(|p| {
                        let img = p.main_image.as_ref().map(|im| {
                            serde_json::json!({
                                "px": [im.px_w, im.px_h], "dpi": [im.dpi_x().round(), im.dpi_y().round()],
                                "colour": im.colour, "codec": im.filter, "cover": (im.cover * 100.0).round() / 100.0,
                            })
                        });
                        serde_json::json!({
                            "n": p.number, "class": p.class.name(), "scan": p.class.is_scan(),
                            "w": p.w_pt.round(), "h": p.h_pt.round(),
                            "images": p.n_images, "image": img, "text_layer": p.has_text_layer(),
                            "chars": p.visible_chars, "type3": p.type3, "damaged": p.damaged,
                        })
                    })
                    .collect();
                let line = serde_json::json!({
                    "path": r.stat.path.to_string_lossy(), "folder_group": roots.folder_group(&r.stat.path),
                    "class": class.name(), "listed_scan": listed_scan,
                    "pages": report.pages_total, "pages_checked": report.analysed(), "truncated": report.truncated,
                    "detail": pages,
                });
                pages_jsonl.push_str(&line.to_string());
                pages_jsonl.push('\n');
                if fetch.is_some_and(|f| f.fetched.contains(&r.stat.path)) {
                    s.fetched_class.bump(class.name());
                    s.fetched_class_pages.add(class.name(), u64::from(report.pages_total));
                    if listed_scan {
                        s.fetched_scan_files += 1;
                        s.fetched_scan_pages += u64::from(scan_pages);
                    }
                }
                if listed_scan {
                    let ss = report.scan_summary().expect("scan pages exist");
                    let mut row = cells.clone();
                    row[16] = ss.page_size.into();
                    row.extend([
                        format!("{:.0}", ss.dpi_median),
                        ss.dpi_band.clone(),
                        yn(ss.dpi_unreliable),
                        ss.pixels_w.to_string(),
                        ss.pixels_h.to_string(),
                        ss.colour.into(),
                        ss.compression.into(),
                        ss.text_layer.into(),
                        report.producer_os.into(),
                        ss.phone_like.into(),
                        hints.count().to_string(),
                        report.type3_pages().to_string(),
                        yn(report.truncated),
                    ]);
                    s.add_listed_scan(class, report, &ss, &hints);
                    let g = groups.entry(roots.folder_group(&r.stat.path)).or_default();
                    g.location = loc;
                    g.files += 1;
                    g.pages += u64::from(report.pages_total);
                    g.scan_pages += u64::from(scan_pages);
                    g.bytes += r.stat.size;
                    g.dpi.bump(ss.dpi_band.clone());
                    g.colour.bump(ss.colour);
                    g.family.bump(report.family);
                    g.os.bump(if report.producer_os.is_empty() { "none" } else { report.producer_os });
                    g.phone.bump(ss.phone_like);
                    g.text.bump(ss.text_layer);
                    if class.is_scan() {
                        s.add_scan(report, &ss, loc, &dups, i);
                        if in_repo {
                            s.scan_in_repo += 1;
                        }
                    }
                    scan_rows.push((parent.clone(), name.clone(), row));
                }
                if listed_born {
                    let mut bf = report.born_features();
                    bf.name_types = hints.paperwork_types();
                    let score = likely_paperwork(&bf);
                    let mut row = cells.clone();
                    row[16] = bf.page_size.into();
                    row.extend([
                        score.to_string(),
                        format!("{:.0}", bf.chars_per_page),
                        format!("{:.3}", bf.digit_share),
                        bf.currency.to_string(),
                        bf.tabular_lines.to_string(),
                    ]);
                    for k in 0..KEYWORD_GROUPS.len() {
                        row.push(u8::from(bf.kw_mask & (1 << k) != 0).to_string());
                    }
                    row.extend([report.type3_pages().to_string(), yn(report.truncated)]);
                    if class == PageClass::BornDigital {
                        s.add_born(report, score, loc, &bf, &dups, i, in_repo);
                    } else {
                        s.mixed_with_born += 1;
                    }
                    born_rows.push((score, r.stat.path.to_string_lossy().into_owned(), row));
                }
                if !listed_scan && !listed_born {
                    // empty, unknown, or mixed with nothing usable
                    s.skipped.bump(format!("class_{}", class.name()));
                    let mut row = vec![
                        String::new(),
                        r.stat.path.to_string_lossy().into_owned(),
                        loc.into(),
                        r.stat.size.to_string(),
                        iso_date(r.stat.mtime),
                        format!("class_{}", class.name()),
                        String::new(),
                        sha256.clone(),
                    ];
                    row.extend(hints.cells());
                    skip_rows.push((parent, name, row));
                }
            }
        }
    }

    scan_rows.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    born_rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    skip_rows.sort_by(|a, b| (&a.2[5], &a.0, &a.1).cmp(&(&b.2[5], &b.0, &b.1)));

    nd_rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)).then_with(|| a.2.cmp(&b.2)));

    let mut scan_head = with_name_columns(&COMMON);
    scan_head.extend(SCAN_EXTRA);
    let mut born_head = with_name_columns(&COMMON);
    born_head.extend(BORN_EXTRA_HEAD);
    born_head.extend(KEYWORD_GROUPS.iter().map(|(n, _)| *n));
    born_head.extend(BORN_EXTRA_TAIL);

    write_tsv(&out.join("scans.tsv"), &scan_head, &scan_rows.into_iter().map(|r| r.2).collect::<Vec<_>>())?;
    write_tsv(&out.join("scan_folders.tsv"), &GROUP_HEAD, &groups.iter().map(|(name, acc)| acc.row(name)).collect::<Vec<_>>())?;
    s.set_groups(&groups);
    s.fetch = fetch.map(FetchSummary::render);
    write_tsv(&out.join("born_digital.tsv"), &born_head, &born_rows.into_iter().map(|r| r.2).collect::<Vec<_>>())?;
    write_tsv(
        &out.join("skipped.tsv"),
        &with_name_columns(&["keep", "path", "location", "size_bytes", "modified", "reason", "detail", "sha256"]),
        &skip_rows.into_iter().map(|r| r.2).collect::<Vec<_>>(),
    )?;
    write_tsv(
        &out.join("not_downloaded.tsv"),
        &with_name_columns(&["keep", "path", "location", "size_bytes", "modified", "scan_hint"]),
        &nd_rows.into_iter().map(|r| r.3).collect::<Vec<_>>(),
    )?;

    let mut dup_rows = Vec::new();
    for (label, idxs) in &dups.groups {
        for (rank, i) in idxs.iter().enumerate() {
            let r = &results[*i];
            let class = match &r.outcome {
                Outcome::Analysed { report, .. } => report.file_class().name().to_string(),
                Outcome::Skipped { reason, .. } => format!("skipped:{reason}"),
            };
            let mut row = vec![
                String::new(),
                label.clone(),
                idxs.len().to_string(),
                (rank + 1).to_string(),
                r.stat.path.to_string_lossy().into_owned(),
                roots.location_kind(&r.stat.path).into(),
                r.stat.size.to_string(),
                iso_date(r.stat.mtime),
                class,
                sha_of(r).unwrap_or("").into(),
            ];
            row.extend(NameHints::of_path(&r.stat.path, &roots.home).cells());
            dup_rows.push(row);
        }
    }
    write_tsv(
        &out.join("duplicates.tsv"),
        &with_name_columns(&[
            "keep",
            "dup_group",
            "copies",
            "rank",
            "path",
            "location",
            "size_bytes",
            "modified",
            "class",
            "sha256",
        ]),
        &dup_rows,
    )?;

    let mut img_rows: Vec<Vec<String>> = images
        .iter()
        .map(|im| {
            let a = |k: &str| im.attrs.get(k).cloned().unwrap_or_default();
            let mut row = vec![
                String::new(),
                im.stat.path.to_string_lossy().into_owned(),
                roots.location_kind(&im.stat.path).into(),
                im.stat.size.to_string(),
                iso_date(im.stat.mtime),
                yn(im.stat.not_downloaded),
                a("kMDItemContentType"),
                a("kMDItemAcquisitionMake"),
                a("kMDItemAcquisitionModel"),
                a("kMDItemCreator"),
                a("kMDItemEncodingApplications"),
                a("kMDItemPixelWidth"),
                a("kMDItemPixelHeight"),
                a("kMDItemResolutionWidthDPI"),
            ];
            row.extend(NameHints::of_path(&im.stat.path, &roots.home).cells());
            row
        })
        .collect();
    img_rows.sort_by(|a, b| a[1].cmp(&b[1]));
    write_tsv(
        &out.join("images.tsv"),
        &with_name_columns(&[
            "keep",
            "path",
            "location",
            "size_bytes",
            "modified",
            "not_downloaded",
            "type",
            "make",
            "model",
            "creator",
            "encoding_apps",
            "pixel_w",
            "pixel_h",
            "dpi_w",
        ]),
        &img_rows,
    )?;
    fs::write(out.join("pages.jsonl"), pages_jsonl)?;
    fs::write(out.join("README.txt"), README)?;

    s.images = images.len() as u64;
    s.dup_groups = dups.groups.len() as u64;
    s.dup_extra_files = dups.groups.iter().map(|(_, v)| v.len() as u64 - 1).sum();
    s.dup_extra_bytes = dups.groups.iter().map(|(_, v)| v[1..].iter().map(|i| results[*i].stat.size).sum::<u64>()).sum();
    let text = s.render();
    fs::write(out.join("summary.txt"), &text)?;
    Ok(text)
}

struct BornRow {
    score: u32,
    family: &'static str,
    kw: u32,
    pages: u32,
    in_repo: bool,
}

#[derive(Default)]
struct Summary {
    found: Counts,
    analysed: Counts,
    skipped: Counts,
    skipped_bytes: Counts,
    skipped_by_loc: Counts,
    file_class: Counts,
    file_class_pages: Counts,
    page_class: Counts,
    pages_checked: u64,
    pages_total: u64,
    truncated: u64,
    type3_files: u64,
    damaged_pages: u64,
    encrypted_readable: u64,
    family_class: Counts,
    epson_folder_class: Counts,
    epson_folder_pages: Counts,
    /// Files listed in scans.tsv whose file class is not a scan class, by file class.
    scan_listed_other: Counts,
    mixed_with_born: u64,
    // every row of scans.tsv, whatever the file class
    listed_scan_files: u64,
    listed_scan_pages: u64,
    listed_scan_names: Counts,
    listed_scan_os: Counts,
    listed_scan_os_phone: Counts,
    listed_scan_dpi_unreliable: u64,
    // folder groups of scans.tsv: files per group, and the largest group
    group_sizes: Vec<u64>,
    largest_group: (u64, u64),
    // a --materialize run: its rendered summary, and what the files it made local turned out to be
    fetch: Option<String>,
    fetched_class: Counts,
    fetched_class_pages: Counts,
    fetched_scan_files: u64,
    fetched_scan_pages: u64,
    // cloud placeholders
    nd_files: u64,
    nd_bytes: u64,
    nd_names: Counts,
    nd_scores: Vec<(u32, u64)>,
    // scans
    scan_files: u64,
    scan_pages: u64,
    scan_dpi: Counts,
    scan_colour: Counts,
    scan_comp: Counts,
    scan_text: Counts,
    scan_phone: Counts,
    scan_family: Counts,
    scan_loc: Counts,
    scan_size: Counts,
    scan_unique: u64,
    // born
    born_files: u64,
    born_pages: u64,
    born_scores: Vec<BornRow>,
    scan_in_repo: u64,
    born_family: Counts,
    born_loc: Counts,
    born_unique: u64,
    images: u64,
    dup_groups: u64,
    dup_extra_files: u64,
    dup_extra_bytes: u64,
}

fn bump_names(c: &mut Counts, h: &NameHints) {
    for (name, on) in names::COLUMNS.iter().zip(h.flags()) {
        if on {
            c.bump(*name);
        }
    }
    if h.count() > 0 {
        c.bump("any_hint");
    }
}

impl Summary {
    fn set_groups(&mut self, groups: &BTreeMap<String, GroupAcc>) {
        self.group_sizes = groups.values().map(|g| g.files).collect();
        self.largest_group = groups.values().map(|g| (g.files, g.scan_pages)).max().unwrap_or_default();
    }

    fn add_not_downloaded(&mut self, score: u32, size: u64, h: &NameHints) {
        self.nd_files += 1;
        self.nd_bytes += size;
        self.nd_scores.push((score, size));
        bump_names(&mut self.nd_names, h);
    }

    /// One row of scans.tsv, whatever the file class.
    fn add_listed_scan(&mut self, class: PageClass, rep: &DocReport, ss: &crate::analyze::ScanSummary, h: &NameHints) {
        self.listed_scan_files += 1;
        self.listed_scan_pages += u64::from(rep.count(PageClass::ScanImageOnly) + rep.count(PageClass::ScanWithTextLayer));
        if !class.is_scan() {
            self.scan_listed_other.bump(class.name());
        }
        bump_names(&mut self.listed_scan_names, h);
        let os = if rep.producer_os.is_empty() { "none" } else { rep.producer_os };
        self.listed_scan_os.bump(os);
        self.listed_scan_os_phone.bump(format!("{os}/{}", ss.phone_like));
        if ss.dpi_unreliable {
            self.listed_scan_dpi_unreliable += 1;
        }
    }

    fn add_scan(&mut self, rep: &DocReport, ss: &crate::analyze::ScanSummary, loc: &str, dups: &Dups, idx: usize) {
        self.scan_files += 1;
        self.scan_pages += u64::from(rep.pages_total);
        self.scan_dpi.bump(ss.dpi_band.clone());
        self.scan_colour.bump(ss.colour);
        self.scan_comp.bump(ss.compression);
        self.scan_text.bump(ss.text_layer);
        self.scan_phone.bump(ss.phone_like);
        self.scan_family.bump(rep.family);
        self.scan_loc.bump(loc);
        self.scan_size.bump(ss.page_size);
        if dups.of.get(&idx).is_none_or(|(_, rank)| *rank == 1) {
            self.scan_unique += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_born(
        &mut self,
        rep: &DocReport,
        score: u32,
        loc: &str,
        bf: &crate::model::BornFeatures,
        dups: &Dups,
        idx: usize,
        in_repo: bool,
    ) {
        self.born_files += 1;
        self.born_pages += u64::from(rep.pages_total);
        self.born_scores.push(BornRow { score, family: rep.family, kw: bf.kw_groups(), pages: rep.pages_total, in_repo });
        self.born_family.bump(rep.family);
        self.born_loc.bump(loc);
        if dups.of.get(&idx).is_none_or(|(_, rank)| *rank == 1) {
            self.born_unique += 1;
        }
    }

    fn born_in_repo(&self) -> usize {
        self.born_scores.iter().filter(|b| b.in_repo).count()
    }

    fn render(&self) -> String {
        let mut o = String::new();
        let w = &mut o;
        let _ = writeln!(w, "SURVEY SUMMARY (counts only)");
        let _ = writeln!(w, "files found, by location: {}", self.found.line());
        let _ = writeln!(w, "files analysed, by location: {}", self.analysed.line());
        let total_found: u64 = self.found.0.values().sum();
        let _ = writeln!(w, "files found total: {total_found}");
        if let Some(f) = &self.fetch {
            let _ = writeln!(w, "\n{f}");
            let _ = writeln!(w, "  newly downloaded and analysed, by file class (files): {}", self.fetched_class.line());
            let _ = writeln!(
                w,
                "  newly downloaded and analysed, by file class (document pages): {}",
                self.fetched_class_pages.line()
            );
            let _ = writeln!(
                w,
                "  newly downloaded files listed in scans.tsv: {} files, {} scan pages checked",
                self.fetched_scan_files, self.fetched_scan_pages
            );
        }
        let _ = writeln!(w, "\nSKIPPED / UNLISTED BY REASON (files): {}", self.skipped.line());
        let _ = writeln!(w, "skipped bytes by reason: {}", self.skipped_bytes.line());
        let _ = writeln!(w, "skipped by reason/location: {}", self.skipped_by_loc.line());
        let _ = writeln!(w, "\nFILE CLASS (files): {}", self.file_class.line());
        let _ = writeln!(w, "FILE CLASS (document pages): {}", self.file_class_pages.line());
        let _ = writeln!(
            w,
            "PAGE CLASS (pages checked, {} of {} pages in analysed files): {}",
            self.pages_checked,
            self.pages_total,
            self.page_class.line()
        );
        let _ = writeln!(
            w,
            "files listed in scans.tsv with a non-scan file class: {}; mixed files also listed with born-digital: {}; files with a Type 3 font: {}; truncated by time: {}; damaged pages: {}; encrypted but readable: {}",
            self.scan_listed_other.line(),
            self.mixed_with_born,
            self.type3_files,
            self.truncated,
            self.damaged_pages,
            self.encrypted_readable
        );
        let _ = writeln!(
            w,
            "\nSCANS (file class scan_*): {} files, {} pages, {} after removing exact duplicates",
            self.scan_files, self.scan_pages, self.scan_unique
        );
        let _ = writeln!(w, "  dpi band: {}", self.scan_dpi.line());
        let _ = writeln!(w, "  colour: {}", self.scan_colour.line());
        let _ = writeln!(w, "  compression: {}", self.scan_comp.line());
        let _ = writeln!(w, "  text layer: {}", self.scan_text.line());
        let _ = writeln!(w, "  phone-capture guess: {}", self.scan_phone.line());
        let _ = writeln!(w, "  page size: {}", self.scan_size.line());
        let _ = writeln!(w, "  producer family: {}", self.scan_family.line());
        let _ = writeln!(w, "  location: {}", self.scan_loc.line());
        let _ = writeln!(
            w,
            "SCANS.TSV (every file with a scan page, any file class): {} files, {} scan pages checked",
            self.listed_scan_files, self.listed_scan_pages
        );
        let _ = writeln!(w, "  producer OS: {}", self.listed_scan_os.line());
        let _ = writeln!(w, "  producer OS / phone-capture guess: {}", self.listed_scan_os_phone.line());
        let _ = writeln!(w, "  dpi unreliable (one pixel per point): {}", self.listed_scan_dpi_unreliable);
        let _ = writeln!(w, "  name hints: {}", self.listed_scan_names.line());
        let mut by_size = Counts::default();
        for n in &self.group_sizes {
            let band = match n {
                1 => "1",
                2..=5 => "2-5",
                6..=20 => "6-20",
                21..=50 => "21-50",
                _ => "over 50",
            };
            by_size.bump(band);
        }
        let _ = writeln!(
            w,
            "SCAN FOLDER GROUPS (scan_folders.tsv): {} groups; scan files per group: {}; largest group: {} files, {} scan pages",
            self.group_sizes.len(),
            by_size.line(),
            self.largest_group.0,
            self.largest_group.1
        );

        let _ = writeln!(
            w,
            "\nNOT DOWNLOADED (not_downloaded.tsv; skipped.tsv also lists those that failed to download): {} files, {} bytes",
            self.nd_files, self.nd_bytes
        );
        let _ = writeln!(w, "  name hints: {}", self.nd_names.line());
        for cut in [20u32, 30, 40, 60] {
            let (n, bytes) =
                self.nd_scores.iter().filter(|(sc, _)| *sc >= cut).fold((0u64, 0u64), |(n, b), (_, sz)| (n + 1, b + sz));
            let _ = writeln!(w, "  scan_hint >= {cut}: {n} files, {bytes} bytes");
        }

        let _ = writeln!(
            w,
            "\nBORN-DIGITAL: {} files, {} pages, {} after removing exact duplicates",
            self.born_files, self.born_pages, self.born_unique
        );
        let _ = writeln!(w, "  producer family: {}", self.born_family.line());
        let _ = writeln!(w, "  location: {}", self.born_loc.line());
        let _ = writeln!(w, "  in a git checkout: scans {}, born-digital {}", self.scan_in_repo, self.born_in_repo());
        for (label, repo) in [("all", None), ("outside git checkouts", Some(false)), ("inside git checkouts", Some(true))] {
            let rows: Vec<&BornRow> = self.born_scores.iter().filter(|b| repo.is_none_or(|r| b.in_repo == r)).collect();
            let mut hist = Counts::default();
            for b in &rows {
                let lo = (b.score / 10 * 10).min(90);
                hist.bump(format!("{lo:02}-{}", if lo == 90 { 100 } else { lo + 9 }));
            }
            let _ = writeln!(w, "  likely_paperwork histogram ({label}, {} files): {}", rows.len(), hist.line());
            for cut in [40u32, 50, 60, 70] {
                let (above, below): (Vec<&BornRow>, Vec<&BornRow>) = rows.iter().partition(|b| b.score >= cut);
                let non = |v: &[&BornRow]| {
                    v.iter().filter(|b| matches!(b.family, "LaTeX" | "Typst" | "PowerPoint" | "InDesign")).count()
                };
                let kw = |v: &[&BornRow]| v.iter().filter(|b| b.kw > 0).count();
                let long = |v: &[&BornRow]| v.iter().filter(|b| b.pages > 30).count();
                let _ = writeln!(
                    w,
                    "  [{label}] cut >= {cut}: {} above ({} with a keyword group on page 1, {} slide/paper/book producers, {} over 30 pages); {} below ({} keyword, {} slide/paper/book, {} over 30 pages)",
                    above.len(),
                    kw(&above),
                    non(&above),
                    long(&above),
                    below.len(),
                    kw(&below),
                    non(&below),
                    long(&below)
                );
            }
        }

        let _ = writeln!(
            w,
            "\nDUPLICATES: {} groups, {} extra files, {} extra bytes",
            self.dup_groups, self.dup_extra_files, self.dup_extra_bytes
        );
        let _ = writeln!(w, "scanner images listed (metadata only): {}", self.images);

        let _ = writeln!(
            w,
            "\nCHECK: CORPUS_CHECK_DIR folder, file classes {}; page classes {}",
            self.epson_folder_class.line(),
            self.epson_folder_pages.line()
        );
        let _ = writeln!(w, "CHECK: producer family by file class (files)");
        let mut fams: BTreeMap<&str, Counts> = BTreeMap::new();
        for (k, v) in &self.family_class.0 {
            if let Some((f, c)) = k.split_once('|') {
                fams.entry(f).or_default().add(c, *v);
            }
        }
        for (f, c) in fams {
            let _ = writeln!(w, "  {f}: {}", c.line());
        }
        o
    }
}
