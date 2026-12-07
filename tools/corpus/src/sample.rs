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
use crate::handwriting::{GRADES, HwEvidence, NONE};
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
/// Documents with a page of each handwriting grade the proposal holds at least, where available.
pub const HW_PER_GRADE: usize = 6;
/// Un-proposed documents listed per handwriting grade for the gallery's handwriting group.
pub const HW_CANDIDATES: usize = 12;
/// Pages of one grade proposed from one document at most.
pub const HW_PAGES_PER_DOC: usize = 2;

/// Kinds whose numbers pages get a larger cap.
const NUMBER_HEAVY: [&str; 3] = ["corporate_deal", "brokerage_statement", "tax_form"];

#[derive(Clone, Debug)]
pub struct SampleConfig {
    pub target_pages: usize,
    pub per_stratum: usize,
    pub seed: u64,
    /// Documents with a page of each handwriting grade the proposal gets at least.
    pub hw_per_grade: usize,
    /// Un-proposed documents per grade listed in the gallery's handwriting group.
    pub hw_candidates: usize,
}

impl Default for SampleConfig {
    fn default() -> Self {
        SampleConfig { target_pages: 400, per_stratum: 3, seed: 1, hw_per_grade: HW_PER_GRADE, hw_candidates: HW_CANDIDATES }
    }
}

/// A page's handwriting grade, scores and the evidence counts behind them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PageHw {
    pub n: u32,
    /// A [`GRADES`] name or `none`.
    pub grade: String,
    /// Scores in the order of [`GRADES`].
    pub s: [f64; 3],
    pub mass: f64,
    pub ratio: f64,
    /// A bare signature (graded none).
    pub sig_only: bool,
    /// Handwriting clusters, those near a field, those in blue pen; lines read by Vision that are
    /// off their baseline.
    pub clusters: u32,
    pub field: u32,
    pub pen: u32,
    pub hw_lines: u32,
    /// Handwriting ink and print ink, pixels.
    pub hw_px: u32,
    pub print_px: u32,
    /// Share of the page in photo or dense graphic blocks.
    pub graphic: f64,
    /// The page had pixel evidence to grade.
    pub graded: bool,
}

impl PageHw {
    pub fn of(f: &PageFeat, ev: Option<&HwEvidence>) -> PageHw {
        let (clusters, field, pen, hw_lines, hw_px, print_px) = ev.map_or((0, 0, 0, 0, 0, 0), |e| {
            (
                u32::from(e.cluster_n),
                u32::from(e.field_n),
                u32::from(e.pen_n),
                u32::from(e.hw_lines),
                e.cluster_px + if e.lines_count() { e.hw_line_px } else { 0 },
                e.text_px.saturating_sub(if e.lines_count() { e.hw_line_px } else { 0 }),
            )
        });
        PageHw {
            n: f.n,
            grade: if f.hw.grade.is_empty() { NONE.into() } else { f.hw.grade.clone() },
            s: f.hw.scores,
            mass: f.hw.mass,
            ratio: f.hw.ratio,
            sig_only: f.hw.signature_only,
            clusters,
            field,
            pen,
            hw_lines,
            hw_px,
            print_px,
            graphic: f.graphic_share,
            graded: f.hw.graded,
        }
    }

    /// The score of the page's own grade; 0 for none.
    pub fn score(&self) -> f64 {
        GRADES.iter().position(|g| *g == self.grade).map_or(0.0, |i| self.s[i])
    }

    pub fn has(&self, grade: &str) -> bool {
        self.grade == grade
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
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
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
    /// Handwriting grade and evidence of each triaged page.
    #[serde(default)]
    pub hw: Vec<PageHw>,
}

impl DocInfo {
    /// Triaged pages graded `grade`, best score first.
    pub fn hw_pages(&self, grade: &str) -> Vec<&PageHw> {
        let mut v: Vec<&PageHw> = self.hw.iter().filter(|h| h.has(grade)).collect();
        v.sort_by(|a, b| b.score().total_cmp(&a.score()).then(a.n.cmp(&b.n)));
        v
    }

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
    /// The gallery's storage key. Set when the gallery is first written and then kept, so a review in
    /// progress survives regenerating the gallery; empty in a file that predates it.
    #[serde(default)]
    pub key: String,
    /// Documents with a page of each handwriting grade the proposal was asked to hold at least.
    #[serde(default)]
    pub hw_per_grade: usize,
    /// Per grade, the ids of up to [`HW_CANDIDATES`] documents not proposed whose pages have it.
    #[serde(default)]
    pub hw_candidates: BTreeMap<String, Vec<String>>,
    /// What the handwriting stratum added to the proposal, per grade.
    #[serde(default)]
    pub hw_added: BTreeMap<String, HwGradeAdded>,
    /// Documents an earlier sample proposed that are no longer in the lists (their files changed or
    /// went away); they cannot be kept.
    #[serde(default)]
    pub lost_previous: usize,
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
        hw: feats.iter().zip(&cache.pages).map(|(f, p)| PageHw::of(f, p.hw.as_ref())).collect(),
    };
    (info, feats)
}

/// The key the gallery stores a review under: the one the file holds, or for a file that predates
/// it the key the gallery of that file always used (a digest of the seed and the shown documents).
pub fn storage_key(s: &SampleFile) -> String {
    if !s.key.is_empty() {
        return s.key.clone();
    }
    let ids: String = crate::gallery::shown(s).iter().map(|d| d.id.as_str()).collect();
    crate::run::sha256_hex(format!("{}:{ids}", s.seed).as_bytes()).get(..12).unwrap_or("").to_string()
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
    // Documents already proposed (kept from an earlier sample) count first.
    let kept: Vec<usize> = (0..docs.len()).filter(|&i| docs[i].proposed).collect();
    for i in kept {
        t.take(&mut docs[i]);
    }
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

/// What the handwriting stratum did for one grade.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HwGradeAdded {
    /// Proposed documents that already had a picked page of the grade.
    pub had: usize,
    /// Documents newly proposed for it.
    pub added_docs: usize,
    /// Already proposed documents that got a page of the grade picked.
    pub extended_docs: usize,
    /// Pages added to the proposal.
    pub pages: usize,
    /// Documents still missing to reach the target (not enough pages of the grade).
    pub short: usize,
}

/// Keep what an earlier sample proposed: the same documents with the same pages. Returns how many of
/// its proposed documents are no longer in the lists.
pub fn keep_previous(docs: &mut [DocInfo], prev: &SampleFile) -> usize {
    let by_id: HashMap<String, usize> = docs.iter().enumerate().map(|(i, d)| (d.id.clone(), i)).collect();
    let mut gone = 0;
    for p in prev.docs.iter().filter(|d| d.proposed) {
        match by_id.get(&p.id) {
            Some(&i) => {
                docs[i].proposed = true;
                docs[i].picks.clone_from(&p.picks);
            }
            None => gone += 1,
        }
    }
    gone
}

/// Pick the best pages of `grade` in document `d` (at most [`HW_PAGES_PER_DOC`]) and add those not
/// picked yet. Returns how many were added.
fn pick_hw_pages(d: &mut DocInfo, grade: &str) -> usize {
    let best: Vec<(u32, f64)> = d.hw_pages(grade).iter().take(HW_PAGES_PER_DOC).map(|h| (h.n, h.score())).collect();
    let mut added = 0;
    for (n, score) in best {
        if !d.picks.iter().any(|p| p.n == n) {
            d.picks.push(Pick { n, role: "handwriting".into(), why: format!("handwriting {grade}: score {score:.2}") });
            added += 1;
        }
    }
    d.picks.sort_by_key(|p| p.n);
    added
}

/// The handwriting stratum: every grade gets at least `cfg.hw_per_grade` proposed documents with a
/// picked page of it, where the triaged pages have that many. Nothing is removed from the proposal;
/// a proposed document just gets its best pages of the grade picked as well, and documents are added
/// otherwise, preferring kinds the grade has not reached yet, then the highest score.
pub fn add_handwriting(docs: &mut [DocInfo], cfg: &SampleConfig) -> BTreeMap<String, HwGradeAdded> {
    let mut out = BTreeMap::new();
    for g in GRADES {
        let picked = |d: &DocInfo| d.proposed && d.picks.iter().any(|p| d.hw.iter().any(|h| h.n == p.n && h.has(g)));
        let mut have: BTreeSet<usize> = (0..docs.len()).filter(|&i| picked(&docs[i])).collect();
        let mut res = HwGradeAdded { had: have.len(), ..HwGradeAdded::default() };
        let mut kinds: BTreeSet<String> = have.iter().map(|&i| docs[i].kind.kind.clone()).collect();
        let mut clusters: HashMap<usize, usize> = HashMap::new();
        for d in docs.iter().filter(|d| d.proposed) {
            *clusters.entry(d.cluster).or_default() += 1;
        }
        while have.len() < cfg.hw_per_grade {
            // (a kind the grade has not reached, best score, seeded tie-break, index)
            let mut best: Option<(bool, f64, u64, usize)> = None;
            for (i, d) in docs.iter().enumerate() {
                if have.contains(&i) {
                    continue;
                }
                let Some(top) = d.hw_pages(g).first().map(|h| h.score()) else { continue };
                if !d.proposed && clusters.get(&d.cluster).copied().unwrap_or(0) >= PER_CLUSTER {
                    continue;
                }
                let key = (!kinds.contains(&d.kind.kind), top, seeded(cfg.seed, &format!("hw:{g}:{}", d.sha256)));
                let better = best.is_none_or(|b| {
                    key.0.cmp(&b.0).then(key.1.total_cmp(&b.1)).then(b.2.cmp(&key.2)) == std::cmp::Ordering::Greater
                });
                if better {
                    best = Some((key.0, key.1, key.2, i));
                }
            }
            let Some((_, _, _, i)) = best else { break };
            let d = &mut docs[i];
            res.pages += pick_hw_pages(d, g);
            if d.proposed {
                res.extended_docs += 1;
            } else {
                d.proposed = true;
                res.added_docs += 1;
                *clusters.entry(d.cluster).or_default() += 1;
            }
            kinds.insert(d.kind.kind.clone());
            have.insert(i);
        }
        res.short = cfg.hw_per_grade.saturating_sub(have.len());
        out.insert(g.to_string(), res);
    }
    out
}

/// Per grade, up to `cfg.hw_candidates` documents not proposed whose pages have the grade (one per
/// near-duplicate cluster, best score first); their best pages of the grade are picked so the
/// gallery can show them.
pub fn hw_candidate_lists(docs: &mut [DocInfo], cfg: &SampleConfig) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    for g in GRADES {
        let mut c: Vec<usize> = (0..docs.len()).filter(|&i| !docs[i].proposed && !docs[i].hw_pages(g).is_empty()).collect();
        c.sort_by(|&a, &b| {
            let (sa, sb) = (docs[a].hw_pages(g)[0].score(), docs[b].hw_pages(g)[0].score());
            sb.total_cmp(&sa).then(seeded(cfg.seed, &docs[a].sha256).cmp(&seeded(cfg.seed, &docs[b].sha256)))
        });
        let mut seen = BTreeSet::new();
        let chosen: Vec<usize> = c.into_iter().filter(|&i| seen.insert(docs[i].cluster)).take(cfg.hw_candidates).collect();
        let mut ids = Vec::new();
        for i in chosen {
            pick_hw_pages(&mut docs[i], g);
            ids.push(docs[i].id.clone());
        }
        out.insert(g.to_string(), ids);
    }
    out
}

/// Run roles, kinds, clustering and allocation over every triaged document. `prev` is an earlier
/// sample: what it proposed stays proposed with the same pages, the candidates it listed stay listed,
/// and the gallery keeps its storage key, so a review in progress is not lost.
pub fn build(
    dir: &Path,
    rules: &Rules,
    rules_name: &str,
    filter: ListFilter,
    cfg: &SampleConfig,
    prev: Option<&SampleFile>,
) -> Result<SampleFile, String> {
    let (mut docs, first_text) = load_docs(dir, rules, filter, cfg.seed)?;
    cluster(&mut docs, &first_text);
    let lost_previous = prev.map_or(0, |p| keep_previous(&mut docs, p));
    allocate(&mut docs, &rules.kinds, cfg);
    let hw_added = add_handwriting(&mut docs, cfg);
    let mut kinds = rules.kinds.clone();
    kinds.push(UNKNOWN.into());
    let carried: BTreeSet<&str> = prev.map(|p| p.candidates.values().flatten().map(String::as_str).collect()).unwrap_or_default();
    let mut candidates: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for k in &kinds {
        let mut c: Vec<&DocInfo> = docs.iter().filter(|d| !d.proposed && d.kind.kind == *k).collect();
        c.sort_by(|a, b| {
            carried
                .contains(b.id.as_str())
                .cmp(&carried.contains(a.id.as_str()))
                .then(b.kind.score.total_cmp(&a.kind.score))
                .then(seeded(cfg.seed, &a.sha256).cmp(&seeded(cfg.seed, &b.sha256)))
        });
        let mut seen_clusters = BTreeSet::new();
        let kept = c.iter().filter(|d| carried.contains(d.id.as_str())).count();
        let ids: Vec<String> = c
            .iter()
            .filter(|d| carried.contains(d.id.as_str()) || seen_clusters.insert(d.cluster))
            .take(CANDIDATES.max(kept))
            .map(|d| d.id.clone())
            .collect();
        candidates.insert(k.clone(), ids);
    }
    let hw_candidates = hw_candidate_lists(&mut docs, cfg);
    let mut s = SampleFile {
        version: 1,
        seed: cfg.seed,
        target_pages: cfg.target_pages,
        per_stratum: cfg.per_stratum,
        rules: rules_name.into(),
        kinds,
        docs,
        candidates,
        key: String::new(),
        hw_per_grade: cfg.hw_per_grade,
        hw_candidates,
        hw_added,
        lost_previous,
    };
    s.key = prev.map_or_else(|| storage_key(&s), storage_key);
    Ok(s)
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
    let mut hw_tsv = String::from(
        "path\tsha256\tpage\tgrade\ts_handwritten_page\ts_filled_form\ts_annotated\tmass\tratio\tsignature_only\tclusters\tfield_clusters\tpen_clusters\toff_baseline_lines\thw_px\tprint_px\tgraphic_share\tgraded\tproposed_page\n",
    );
    for d in &s.docs {
        for h in &d.hw {
            let _ = writeln!(
                hw_tsv,
                "{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.5}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{}\t{}",
                tsv_cell(&d.path.to_string_lossy()),
                d.sha256,
                h.n,
                h.grade,
                h.s[0],
                h.s[1],
                h.s[2],
                h.mass,
                h.ratio,
                if h.sig_only { "yes" } else { "no" },
                h.clusters,
                h.field,
                h.pen,
                h.hw_lines,
                h.hw_px,
                h.print_px,
                h.graphic,
                if h.graded { "yes" } else { "no" },
                if d.proposed && d.picks.iter().any(|p| p.n == h.n) { "yes" } else { "no" }
            );
        }
    }
    fs::write(dir.join("handwriting.tsv"), hw_tsv).map_err(io)?;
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
    out.push_str(&hw_summary(s));
    out
}

/// Counts of pages and documents per handwriting grade, the score distribution, and what the
/// handwriting stratum added to the proposal. No names.
pub fn hw_summary(s: &SampleFile) -> String {
    let mut out = String::new();
    let pages: Vec<(&DocInfo, &PageHw)> = s.docs.iter().flat_map(|d| d.hw.iter().map(move |h| (d, h))).collect();
    let graded = pages.iter().filter(|(_, h)| h.graded).count();
    let _ = writeln!(out, "\nhandwriting grades over {} triaged pages ({} with pixel evidence)", pages.len(), graded);
    let sig = pages.iter().filter(|(_, h)| h.sig_only).count();
    let none = pages.iter().filter(|(_, h)| h.graded && h.grade == NONE).count();
    let _ = writeln!(out, "  {NONE:<18} pages {none:>5}  (of which bare signatures {sig})");
    for g in GRADES {
        let of: Vec<&(&DocInfo, &PageHw)> = pages.iter().filter(|(_, h)| h.has(g)).collect();
        let docs: BTreeSet<&str> = of.iter().map(|(d, _)| d.id.as_str()).collect();
        let mut bins = [0usize; 5];
        for (_, h) in &of {
            bins[((h.score() - 0.5) / 0.1).clamp(0.0, 4.0) as usize] += 1;
        }
        let _ = writeln!(
            out,
            "  {g:<18} pages {:>5}  documents {:>4}  score 0.5-0.6 {} / 0.6-0.7 {} / 0.7-0.8 {} / 0.8-0.9 {} / 0.9-1.0 {}",
            of.len(),
            docs.len(),
            bins[0],
            bins[1],
            bins[2],
            bins[3],
            bins[4]
        );
    }
    let near: usize =
        pages.iter().filter(|(_, h)| h.graded && h.grade == NONE && h.s.iter().copied().fold(0.0, f64::max) >= 0.3).count();
    let _ = writeln!(out, "  pages graded none with a grade score of 0.3 or more: {near}");
    let big = pages.iter().filter(|(_, h)| h.graphic >= 0.12).count();
    let _ = writeln!(out, "  pages with 12% or more of their area photo or graphic: {big}");
    let _ = writeln!(out, "\nhandwriting in the proposal (target {} documents per grade)", s.hw_per_grade);
    for g in GRADES {
        let picked: Vec<(&DocInfo, &Pick)> = s
            .docs
            .iter()
            .filter(|d| d.proposed)
            .flat_map(|d| d.picks.iter().filter(|p| d.hw.iter().any(|h| h.n == p.n && h.has(g))).map(move |p| (d, p)))
            .collect();
        let docs: BTreeSet<&str> = picked.iter().map(|(d, _)| d.id.as_str()).collect();
        let kinds: BTreeSet<&str> = picked.iter().map(|(d, _)| d.kind.kind.as_str()).collect();
        let added = s.hw_added.get(g).cloned().unwrap_or_default();
        let _ = writeln!(
            out,
            "  {g:<18} proposed documents {:>3} / pages {:>3}, over {} kinds; added now: {} documents, {} extended, {} pages; short {}",
            docs.len(),
            picked.len(),
            kinds.len(),
            added.added_docs,
            added.extended_docs,
            added.pages,
            added.short
        );
    }
    if s.lost_previous > 0 {
        let _ = writeln!(out, "\npreviously proposed documents no longer in the lists: {}", s.lost_previous);
    }
    out
}

/// Documents per kind in an earlier sample and in this one, for the report of what a rule change did.
pub fn kind_changes(before: &SampleFile, after: &SampleFile) -> String {
    let count = |s: &SampleFile, k: &str| s.docs.iter().filter(|d| d.kind.kind == k).count();
    let moved = |k: &str| {
        let prev: BTreeSet<&str> = before.docs.iter().filter(|d| d.kind.kind == k).map(|d| d.id.as_str()).collect();
        after.docs.iter().filter(|d| d.kind.kind != k && prev.contains(d.id.as_str())).count()
    };
    let mut out = String::from("\ndocuments per kind: before -> after (left the kind)\n");
    let mut kinds: Vec<&String> = before.kinds.iter().collect();
    for k in &after.kinds {
        if !kinds.contains(&k) {
            kinds.push(k);
        }
    }
    for k in kinds {
        let _ = writeln!(out, "  {k:<30} {:>4} -> {:>4}  ({} left)", count(before, k), count(after, k), moved(k));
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
    hw: (Option<usize>, Option<usize>),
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
    if let Some(n) = hw.0 {
        cfg.hw_per_grade = n;
    }
    if let Some(n) = hw.1 {
        cfg.hw_candidates = n;
    }
    // An earlier sample.json: what it proposed stays proposed, and its gallery key is kept. One that
    // predates the key is copied to sample.prev.json first, once.
    let path = dir.join("sample.json");
    let prev: Option<SampleFile> = fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok());
    if let Some(p) = &prev
        && p.key.is_empty()
        && !dir.join("sample.prev.json").exists()
    {
        fs::copy(&path, dir.join("sample.prev.json")).map_err(|e| format!("copying sample.json to sample.prev.json: {e}"))?;
    }
    let s = build(dir, &rules, &name, ListFilter { include_repos }, &cfg, prev.as_ref())?;
    let mut summary = write(dir, &s)?;
    if let Some(p) = &prev {
        summary.push_str(&kind_changes(p, &s));
        fs::write(dir.join("sample_summary.txt"), &summary).map_err(|e| format!("writing the summary: {e}"))?;
    }
    print!("{summary}");
    Ok(())
}
