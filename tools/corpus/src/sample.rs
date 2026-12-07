//! `corpus sample`: page roles and a document kind for every triaged document, then a proposed
//! sample stratified by kind and capture source, with the pages worth keeping from each document.
//!
//! Writes, in the survey folder: `documents.tsv` (every triaged document with its kind, score and
//! role counts), `sample.tsv` (one row per proposed page), `sample_summary.txt` (counts only) and
//! `sample.json` (everything `corpus gallery` shows).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::features::{PageFeat, normalise, page};
use crate::kinds::{DocText, KindScore, Rules, UNKNOWN};
use crate::lists::{ListFilter, ListedDoc, read_docs};
use crate::roles::{DocStats, assign};
use crate::triage::{DocCache, read_cache, read_index};

/// Near-duplicate threshold on first-page shingles (Jaccard).
pub const DUP_SIMILARITY: f64 = 0.8;
/// Documents kept from one near-duplicate cluster.
pub const PER_CLUSTER: usize = 2;
/// Documents every kind gets first, where it has them.
pub const MIN_PER_KIND: usize = 3;
/// `unknown` documents proposed at most.
pub const MAX_UNKNOWN: usize = 6;
/// A document with at most this many scan pages is proposed whole.
pub const WHOLE_DOC: usize = 6;
/// Un-proposed candidates listed per kind for the gallery.
pub const CANDIDATES: usize = 10;

/// Kinds whose numbers pages get a larger cap.
const NUMBER_HEAVY: [&str; 3] = ["corporate_deal", "brokerage_statement", "tax_form"];

#[derive(Clone, Debug)]
pub struct SampleConfig {
    pub target_pages: usize,
    pub per_stratum: usize,
    pub seed: u64,
}

impl Default for SampleConfig {
    fn default() -> Self {
        SampleConfig { target_pages: 400, per_stratum: 3, seed: 1 }
    }
}

/// One page picked from a document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pick {
    pub n: u32,
    pub role: String,
    pub why: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PageRoles {
    pub n: u32,
    pub roles: Vec<String>,
}

/// A triaged document with everything the sample and the gallery need.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DocInfo {
    /// First 16 hex digits of the SHA-256.
    pub id: String,
    pub sha256: String,
    pub path: PathBuf,
    pub folder_group: String,
    pub modified: String,
    pub year: String,
    pub pages: u32,
    pub scan_pages: u32,
    pub sampling: String,
    pub kind: KindScore,
    pub stratum: String,
    pub capture: String,
    pub dpi_band: String,
    pub colour: String,
    pub family: String,
    pub cluster: usize,
    pub page_roles: Vec<PageRoles>,
    pub picks: Vec<Pick>,
    pub proposed: bool,
}

impl DocInfo {
    pub fn page_count(&self) -> usize {
        self.picks.len()
    }
}

/// What `corpus gallery` reads.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SampleFile {
    pub version: u32,
    pub seed: u64,
    pub target_pages: usize,
    pub per_stratum: usize,
    pub rules: String,
    pub kinds: Vec<String>,
    /// Proposed documents, then candidates.
    pub docs: Vec<DocInfo>,
    /// Per kind, the ids of up to [`CANDIDATES`] documents not proposed.
    pub candidates: BTreeMap<String, Vec<String>>,
}

fn seeded(seed: u64, key: &str) -> u64 {
    let d = Sha256::digest(format!("{seed}:{key}").as_bytes());
    u64::from_be_bytes(d[..8].try_into().unwrap_or([0; 8]))
}

/// Three-word shingles of a page's text, digits folded (so monthly statements of one account look
/// alike).
pub fn shingles(text: &str) -> BTreeSet<String> {
    let folded: String = normalise(text).chars().map(|c| if c.is_ascii_digit() { '0' } else { c }).collect();
    let words: Vec<&str> = folded.split(' ').filter(|w| w.chars().count() >= 2).collect();
    words.windows(3).map(|w| w.join(" ")).collect()
}

pub fn jaccard(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count();
    inter as f64 / (a.len() + b.len() - inter) as f64
}

/// The pages to propose from one document, in page order.
pub fn pick_pages(
    kind: &str,
    scan_pages: usize,
    feats: &[PageFeat],
    roles: &[Vec<&'static str>],
    seed: u64,
    id: &str,
) -> Vec<Pick> {
    let whole = scan_pages <= WHOLE_DOC && feats.len() >= scan_pages;
    if whole {
        return feats
            .iter()
            .zip(roles)
            .map(|(f, r)| Pick { n: f.n, role: r[0].to_string(), why: format!("whole document ({scan_pages} scan pages)") })
            .collect();
    }
    let mut picks: Vec<Pick> = Vec::new();
    let add = |picks: &mut Vec<Pick>, n: u32, role: &str, why: String| {
        if let Some(p) = picks.iter_mut().find(|p| p.n == n) {
            p.why.push_str("; also ");
            p.why.push_str(role);
        } else {
            picks.push(Pick { n, role: role.into(), why });
        }
    };
    let with =
        |role: &str| -> Vec<usize> { roles.iter().enumerate().filter(|(_, r)| r.contains(&role)).map(|(i, _)| i).collect() };
    if let Some(&i) = with("cover").first() {
        add(&mut picks, feats[i].n, "cover", format!("cover: {} words, title type {:.1}x", feats[i].words, feats[i].title_ratio));
    }
    if let Some(&i) = with("first_text").first() {
        add(&mut picks, feats[i].n, "first_text", format!("first body page: {} words", feats[i].words));
    }
    if picks.is_empty()
        && let Some(i) = feats.iter().position(|f| !f.blank)
    {
        add(&mut picks, feats[i].n, "first_page", "first non-blank page (no cover or body page found)".into());
    }
    let mut sig = with("signature");
    sig.sort_by(|&a, &b| feats[b].sig_score.total_cmp(&feats[a].sig_score).then(a.cmp(&b)));
    for &i in sig.iter().take(3) {
        add(&mut picks, feats[i].n, "signature", format!("signature cues {:.0}", feats[i].sig_score));
    }
    let cap = if NUMBER_HEAVY.contains(&kind) { 6 } else { 3 };
    let mut num = with("numbers");
    num.sort_by(|&a, &b| feats[b].num_score.total_cmp(&feats[a].num_score).then(a.cmp(&b)));
    for &i in num.iter().take(cap) {
        let f = &feats[i];
        add(
            &mut picks,
            f.n,
            "numbers",
            format!("numbers {:.0}: {} amounts, {} table cells", f.num_score, f.currency, f.table_cells),
        );
    }
    let taken: BTreeSet<u32> = picks.iter().map(|p| p.n).collect();
    let mut body: Vec<usize> = (0..feats.len()).filter(|&i| roles[i] == ["other"] && !taken.contains(&feats[i].n)).collect();
    if body.is_empty() {
        body = (0..feats.len()).filter(|&i| !feats[i].blank && !taken.contains(&feats[i].n)).collect();
    }
    if !body.is_empty() {
        let i = body[(seeded(seed, id) % body.len() as u64) as usize];
        add(&mut picks, feats[i].n, "body", format!("ordinary page: {} words", feats[i].words));
    }
    picks.sort_by_key(|p| p.n);
    picks
}

/// Build the per-document records from the lists and the triage cache.
/// Returns the documents and, for each, the text of its first non-blank page read (for the
/// near-duplicate test).
pub fn load_docs(dir: &Path, rules: &Rules, filter: ListFilter, seed: u64) -> Result<(Vec<DocInfo>, Vec<String>), String> {
    let (listed, _) = read_docs(dir, filter).map_err(|e| format!("reading the lists: {e}"))?;
    let index = read_index(dir).map_err(|e| format!("reading triage/index.tsv (run corpus triage first): {e}"))?;
    let by_path: HashMap<&Path, &str> =
        index.iter().filter(|r| !r.sha256.is_empty()).map(|r| (r.path.as_path(), r.sha256.as_str())).collect();
    let mut out = Vec::new();
    let mut first_text = Vec::new();
    for d in &listed {
        let Some(sha) = by_path.get(d.path.as_path()) else { continue };
        let Some(cache) = read_cache(dir, sha) else { continue };
        if cache.pages.is_empty() {
            continue;
        }
        let (info, feats) = doc_info(d, &cache, rules, seed);
        let i = feats.iter().position(|p| !p.blank).unwrap_or(0);
        first_text.push(cache.pages.get(i).map(crate::ocr::PageScan::text).unwrap_or_default());
        out.push(info);
    }
    Ok((out, first_text))
}

pub fn doc_info(d: &ListedDoc, cache: &DocCache, rules: &Rules, seed: u64) -> (DocInfo, Vec<PageFeat>) {
    let feats: Vec<PageFeat> = cache.pages.iter().map(page).collect();
    let roles = assign(&feats);
    let stats = DocStats::of(&feats, &roles, d.pages, d.scan_pages.len() as u32, d.capture() == "phone");
    let text = DocText::of(&cache.pages, &feats);
    let kind = rules.classify(&text, &stats);
    let id = cache.sha256.get(..16).unwrap_or(&cache.sha256).to_string();
    let picks = pick_pages(&kind.kind, d.scan_pages.len(), &feats, &roles, seed, &id);
    let info = DocInfo {
        id,
        sha256: cache.sha256.clone(),
        path: d.path.clone(),
        folder_group: d.folder_group.clone(),
        modified: d.modified.clone(),
        year: d.year().to_string(),
        pages: d.pages,
        scan_pages: d.scan_pages.len() as u32,
        sampling: cache.sampling.clone(),
        kind,
        stratum: d.stratum(),
        capture: d.capture().into(),
        dpi_band: if d.dpi_unreliable { "unreliable".into() } else { d.dpi_band.clone() },
        colour: d.colour.clone(),
        family: d.family.clone(),
        cluster: 0,
        page_roles: feats
            .iter()
            .zip(&roles)
            .map(|(f, r)| PageRoles { n: f.n, roles: r.iter().map(|s| (*s).to_string()).collect() })
            .collect(),
        picks,
        proposed: false,
    };
    (info, feats)
}

/// Cluster near-duplicates within each kind by the first non-blank page's shingles. Sets
/// `DocInfo::cluster` (a number unique across kinds).
pub fn cluster(docs: &mut [DocInfo], first_text: &[String]) {
    let sh: Vec<BTreeSet<String>> = first_text.iter().map(|t| shingles(t)).collect();
    let mut order: Vec<usize> = (0..docs.len()).collect();
    order.sort_by(|&a, &b| docs[a].kind.kind.cmp(&docs[b].kind.kind).then(docs[a].sha256.cmp(&docs[b].sha256)));
    let mut reps: Vec<(String, usize)> = Vec::new();
    for i in order {
        let found = reps.iter().position(|(k, r)| *k == docs[i].kind.kind && jaccard(&sh[i], &sh[*r]) > DUP_SIMILARITY);
        docs[i].cluster = if let Some(c) = found {
            c
        } else {
            reps.push((docs[i].kind.kind.clone(), i));
            reps.len() - 1
        };
    }
}

/// Choose the proposed documents: every kind first gets up to [`MIN_PER_KIND`] documents, then
/// kinds take turns adding one document from a source stratum they have fewer than `per_stratum` of,
/// until the page total reaches the target. Within a kind the next document prefers a new stratum,
/// a new folder group, a new year and a confident kind, in that order; ties go by the seed. At most
/// [`PER_CLUSTER`] documents come from one near-duplicate cluster. Sets `DocInfo::proposed`.
pub fn allocate(docs: &mut [DocInfo], kinds: &[String], cfg: &SampleConfig) {
    let mut all_kinds: Vec<String> = kinds.to_vec();
    if !all_kinds.iter().any(|k| k == UNKNOWN) {
        all_kinds.push(UNKNOWN.into());
    }
    let mut t = Tally::default();
    // Phase 1: the per-kind minimum, one document per kind per round.
    for _ in 0..MIN_PER_KIND {
        for k in &all_kinds {
            if t.kind(k) < MIN_PER_KIND
                && let Some(i) = t.best(docs, k, false, cfg)
            {
                t.take(&mut docs[i]);
            }
        }
    }
    // Phase 2: kinds with the fewest documents go first, one document per turn.
    while t.pages < cfg.target_pages {
        let mut order: Vec<(usize, usize)> = all_kinds.iter().enumerate().map(|(pos, k)| (t.kind(k), pos)).collect();
        order.sort_unstable();
        let mut progressed = false;
        for (_, pos) in order {
            let k = &all_kinds[pos];
            if t.pages >= cfg.target_pages {
                break;
            }
            if k == UNKNOWN && t.kind(k) >= MAX_UNKNOWN {
                continue;
            }
            if let Some(i) = t.best(docs, k, true, cfg) {
                t.take(&mut docs[i]);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
}

/// What has been proposed so far.
#[derive(Default)]
struct Tally {
    kinds: HashMap<String, usize>,
    strata: HashMap<(String, String), usize>,
    clusters: HashMap<usize, usize>,
    groups: HashMap<String, BTreeSet<String>>,
    years: HashMap<String, BTreeSet<String>>,
    pages: usize,
}

impl Tally {
    fn kind(&self, k: &str) -> usize {
        self.kinds.get(k).copied().unwrap_or(0)
    }

    fn take(&mut self, d: &mut DocInfo) {
        d.proposed = true;
        let k = d.kind.kind.clone();
        *self.kinds.entry(k.clone()).or_default() += 1;
        *self.strata.entry((k.clone(), d.stratum.clone())).or_default() += 1;
        *self.clusters.entry(d.cluster).or_default() += 1;
        self.groups.entry(k.clone()).or_default().insert(d.folder_group.clone());
        self.years.entry(k).or_default().insert(d.year.clone());
        self.pages += d.page_count();
    }

    /// The next document for `kind`; `strict` keeps to strata with room.
    fn best(&self, docs: &[DocInfo], kind: &str, strict: bool, cfg: &SampleConfig) -> Option<usize> {
        let mut top: Option<(i64, u64, usize)> = None;
        for (i, d) in docs.iter().enumerate() {
            if d.proposed || d.kind.kind != kind || self.clusters.get(&d.cluster).copied().unwrap_or(0) >= PER_CLUSTER {
                continue;
            }
            let in_stratum = self.strata.get(&(kind.to_string(), d.stratum.clone())).copied().unwrap_or(0);
            if strict && in_stratum >= cfg.per_stratum {
                continue;
            }
            let mut score = 0i64;
            if in_stratum == 0 {
                score += 8;
            }
            if !self.groups.get(kind).is_some_and(|g| g.contains(&d.folder_group)) {
                score += 3;
            }
            if !self.years.get(kind).is_some_and(|y| y.contains(&d.year)) {
                score += 2;
            }
            if !d.kind.low_confidence {
                score += 2;
            }
            let tie = seeded(cfg.seed, &d.sha256);
            if top.is_none_or(|(s, t, _)| score > s || (score == s && tie < t)) {
                top = Some((score, tie, i));
            }
        }
        top.map(|t| t.2)
    }
}

/// Run roles, kinds, clustering and allocation over every triaged document.
pub fn build(dir: &Path, rules: &Rules, rules_name: &str, filter: ListFilter, cfg: &SampleConfig) -> Result<SampleFile, String> {
    let (mut docs, first_text) = load_docs(dir, rules, filter, cfg.seed)?;
    cluster(&mut docs, &first_text);
    allocate(&mut docs, &rules.kinds, cfg);
    let mut kinds = rules.kinds.clone();
    kinds.push(UNKNOWN.into());
    let mut candidates: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for k in &kinds {
        let mut c: Vec<&DocInfo> = docs.iter().filter(|d| !d.proposed && d.kind.kind == *k).collect();
        c.sort_by(|a, b| {
            b.kind.score.total_cmp(&a.kind.score).then(seeded(cfg.seed, &a.sha256).cmp(&seeded(cfg.seed, &b.sha256)))
        });
        let mut seen_clusters = BTreeSet::new();
        let ids: Vec<String> =
            c.iter().filter(|d| seen_clusters.insert(d.cluster)).take(CANDIDATES).map(|d| d.id.clone()).collect();
        candidates.insert(k.clone(), ids);
    }
    Ok(SampleFile {
        version: 1,
        seed: cfg.seed,
        target_pages: cfg.target_pages,
        per_stratum: cfg.per_stratum,
        rules: rules_name.into(),
        kinds,
        docs,
        candidates,
    })
}

fn tsv_cell(s: &str) -> String {
    s.replace(['\t', '\n', '\r'], " ")
}

/// Write `documents.tsv`, `sample.tsv`, `sample_summary.txt` and `sample.json`. Returns the summary.
pub fn write(dir: &Path, s: &SampleFile) -> Result<String, String> {
    let io = |e: std::io::Error| format!("writing the sample: {e}");
    let mut docs_tsv = String::from(
        "path\tsha256\tkind\tkind_score\tsecond_kind\tsecond_score\tlow_confidence\tstratum\tfolder_group\tyear\tpages\tscan_pages\ttriaged\tcover\tfirst_text\tsignature\tnumbers\ttoc\tblank\tcluster\tproposed\n",
    );
    for d in &s.docs {
        let count = |r: &str| d.page_roles.iter().filter(|p| p.roles.iter().any(|x| x == r)).count();
        let _ = writeln!(
            docs_tsv,
            "{}\t{}\t{}\t{:.0}\t{}\t{:.0}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            tsv_cell(&d.path.to_string_lossy()),
            d.sha256,
            d.kind.kind,
            d.kind.score,
            d.kind.second,
            d.kind.second_score,
            if d.kind.low_confidence { "yes" } else { "no" },
            d.stratum,
            tsv_cell(&d.folder_group),
            d.year,
            d.pages,
            d.scan_pages,
            d.page_roles.len(),
            count("cover"),
            count("first_text"),
            count("signature"),
            count("numbers"),
            count("toc"),
            count("blank"),
            d.cluster,
            if d.proposed { "yes" } else { "no" }
        );
    }
    let mut sample_tsv = String::from("path\tsha256\tpage\tkind\tkind_score\trole\twhy\tstratum\n");
    for d in s.docs.iter().filter(|d| d.proposed) {
        for p in &d.picks {
            let _ = writeln!(
                sample_tsv,
                "{}\t{}\t{}\t{}\t{:.0}\t{}\t{}\t{}",
                tsv_cell(&d.path.to_string_lossy()),
                d.sha256,
                p.n,
                d.kind.kind,
                d.kind.score,
                p.role,
                tsv_cell(&p.why),
                d.stratum
            );
        }
    }
    let summary = summary(s);
    fs::write(dir.join("documents.tsv"), docs_tsv).map_err(io)?;
    fs::write(dir.join("sample.tsv"), sample_tsv).map_err(io)?;
    fs::write(dir.join("sample_summary.txt"), &summary).map_err(io)?;
    let json = serde_json::to_vec(s).map_err(|e| e.to_string())?;
    fs::write(dir.join("sample.json"), json).map_err(io)?;
    Ok(summary)
}

/// Counts per kind, stratum and role. No names.
pub fn summary(s: &SampleFile) -> String {
    let mut out = String::new();
    let prop: Vec<&DocInfo> = s.docs.iter().filter(|d| d.proposed).collect();
    let total_pages: usize = prop.iter().map(|d| d.page_count()).sum();
    let _ = writeln!(out, "triaged documents: {}", s.docs.len());
    let _ = writeln!(out, "proposed: {} documents, {} pages (target {})", prop.len(), total_pages, s.target_pages);
    let _ = writeln!(out, "seed {}, per stratum {}, rules {}", s.seed, s.per_stratum, s.rules);
    let _ = writeln!(out, "\nper kind: available (low-confidence) -> proposed documents / pages");
    let mut short = Vec::new();
    for k in &s.kinds {
        let avail: Vec<&DocInfo> = s.docs.iter().filter(|d| d.kind.kind == *k).collect();
        let low = avail.iter().filter(|d| d.kind.low_confidence).count();
        let p: Vec<&&DocInfo> = prop.iter().filter(|d| d.kind.kind == *k).collect();
        let pages: usize = p.iter().map(|d| d.page_count()).sum();
        let _ = writeln!(out, "  {k:<30} {:>4} ({low:>3}) -> {:>3} / {pages:>4}", avail.len(), p.len());
        if avail.len() < MIN_PER_KIND {
            short.push(format!("{k}={}", avail.len()));
        }
    }
    let _ = writeln!(
        out,
        "kinds with fewer than {MIN_PER_KIND} documents available: {}",
        if short.is_empty() { "none".into() } else { short.join(", ") }
    );
    let mut strata: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut roles: BTreeMap<&str, usize> = BTreeMap::new();
    for d in &prop {
        let e = strata.entry(d.stratum.as_str()).or_default();
        e.0 += 1;
        e.1 += d.page_count();
        for p in &d.picks {
            *roles.entry(p.role.as_str()).or_default() += 1;
        }
    }
    let _ = writeln!(out, "\nper source stratum (capture/dpi/colour): proposed documents / pages");
    for (k, (n, p)) in &strata {
        let _ = writeln!(out, "  {k:<30} {n:>3} / {p:>4}");
    }
    let _ = writeln!(out, "\nproposed pages per role");
    for (k, n) in &roles {
        let _ = writeln!(out, "  {k:<12} {n:>4}");
    }
    let mut all_roles: BTreeMap<&str, usize> = BTreeMap::new();
    for d in &s.docs {
        for p in &d.page_roles {
            for r in &p.roles {
                *all_roles.entry(r.as_str()).or_default() += 1;
            }
        }
    }
    let _ = writeln!(out, "\nall triaged pages per role (a page can have several)");
    for (k, n) in &all_roles {
        let _ = writeln!(out, "  {k:<12} {n:>5}");
    }
    let mut hist: BTreeMap<String, usize> = BTreeMap::new();
    for d in &s.docs {
        let b = match d.kind.score {
            x if x < 6.0 => "  <6 (unknown)",
            x if x < 12.0 => " 6-11",
            x if x < 20.0 => "12-19",
            x if x < 30.0 => "20-29",
            _ => "30+",
        };
        *hist.entry(b.into()).or_default() += 1;
    }
    let low = s.docs.iter().filter(|d| d.kind.low_confidence).count();
    let _ = writeln!(out, "\nkind score distribution (all triaged documents; {low} low-confidence)");
    for (k, n) in &hist {
        let _ = writeln!(out, "  {k:<14} {n:>4}");
    }
    out
}

pub fn run_cli(
    dir: &Path,
    rules_path: Option<&Path>,
    target: Option<usize>,
    per: Option<usize>,
    seed: Option<u64>,
    include_repos: bool,
) -> Result<(), String> {
    let (rules, name) = match rules_path {
        Some(p) => {
            let text = fs::read_to_string(p).map_err(|e| format!("reading the rules: {e}"))?;
            (Rules::parse(&text)?, p.to_string_lossy().into_owned())
        }
        None => (Rules::builtin(), "built-in".to_string()),
    };
    let mut cfg = SampleConfig::default();
    if let Some(t) = target {
        cfg.target_pages = t;
    }
    if let Some(p) = per {
        cfg.per_stratum = p.max(1);
    }
    if let Some(s) = seed {
        cfg.seed = s;
    }
    let s = build(dir, &rules, &name, ListFilter { include_repos }, &cfg)?;
    let summary = write(dir, &s)?;
    print!("{summary}");
    Ok(())
}
