//! `corpus triage`: render the scan pages of every listed document (up to a cap per document), read
//! them with Apple Vision, and keep the lines, word boxes and a few pixel measurements per page in a
//! private cache keyed by the file's SHA-256 and the page number. A second run reads only what the
//! cache lacks.

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, Read, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cg::Pdf;
use crate::handwriting::{EVIDENCE_VERSION, analyse};
use crate::lists::{ListedDoc, triage_pages};
use crate::ocr::{PageScan, lines_from_vision, measure};
use crate::run::hex;

/// Bump when the cached record changes shape; older records are read again.
pub const CACHE_VERSION: u32 = 1;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PageFail {
    pub n: u32,
    /// `render`, `encode`, `vision_<reason>` or `no_such_page`.
    pub kind: String,
}

/// Everything triage keeps of one document.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DocCache {
    pub version: u32,
    pub sha256: String,
    /// Pages `CoreGraphics` sees.
    pub pdf_pages: u32,
    /// `all`, or `firstN+lastN+everyK`.
    pub sampling: String,
    /// Scan pages chosen for reading.
    pub planned: Vec<u32>,
    pub dpi: f64,
    /// Pages read, in page order.
    pub pages: Vec<PageScan>,
    pub failed: Vec<PageFail>,
    /// Set when the file could not be opened at all.
    pub open_failed: Option<String>,
    /// Pages whose handwriting evidence could not be computed (the page would not render the same).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hw_failed: Vec<u32>,
}

impl DocCache {
    pub fn complete(&self) -> bool {
        self.open_failed.is_some()
            || self.planned.iter().all(|n| self.pages.iter().any(|p| p.n == *n) || self.failed.iter().any(|f| f.n == *n))
    }

    /// Pages read that still lack current handwriting evidence.
    pub fn hw_todo(&self) -> Vec<u32> {
        if self.open_failed.is_some() {
            return Vec::new();
        }
        self.pages
            .iter()
            .filter(|p| p.hw.as_ref().is_none_or(|e| e.v != EVIDENCE_VERSION) && !self.hw_failed.contains(&p.n))
            .map(|p| p.n)
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct TriageConfig {
    /// The survey's output folder (`private/corpus`); the cache goes in `triage/` below it.
    pub dir: PathBuf,
    pub threads: usize,
    /// Pages read per document at most.
    pub cap: usize,
    pub dpi: f64,
}

impl TriageConfig {
    pub fn new(dir: &Path) -> Self {
        TriageConfig { dir: dir.to_path_buf(), threads: 6, cap: 40, dpi: 150.0 }
    }
}

pub fn cache_dir(dir: &Path) -> PathBuf {
    dir.join("triage").join("cache")
}

pub fn cache_path(dir: &Path, sha: &str) -> PathBuf {
    cache_dir(dir).join(sha.get(..2).unwrap_or("xx")).join(format!("{sha}.json"))
}

pub fn read_cache(dir: &Path, sha: &str) -> Option<DocCache> {
    let bytes = fs::read(cache_path(dir, sha)).ok()?;
    let c: DocCache = serde_json::from_slice(&bytes).ok()?;
    (c.version == CACHE_VERSION).then_some(c)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)
}

fn write_cache(dir: &Path, c: &DocCache) -> io::Result<()> {
    let bytes = serde_json::to_vec(c).map_err(|e| io::Error::other(e.to_string()))?;
    write_atomic(&cache_path(dir, &c.sha256), &bytes)
}

pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

/// One row of `triage/index.tsv`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IndexRow {
    pub path: PathBuf,
    pub sha256: String,
    /// `ok`, `partial` (some pages failed), `open_failed`, `io_error`.
    pub status: String,
    pub pages_read: usize,
    pub pages_failed: usize,
}

pub const INDEX_HEADER: &str = "path\tsha256\tstatus\tpages_read\tpages_failed";

pub fn read_index(dir: &Path) -> io::Result<Vec<IndexRow>> {
    let text = fs::read_to_string(dir.join("triage").join("index.tsv"))?;
    Ok(text
        .lines()
        .skip(1)
        .filter_map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            (c.len() >= 5).then(|| IndexRow {
                path: PathBuf::from(c[0]),
                sha256: c[1].into(),
                status: c[2].into(),
                pages_read: c[3].parse().unwrap_or(0),
                pages_failed: c[4].parse().unwrap_or(0),
            })
        })
        .collect())
}

/// Counts for the progress lines and the summary. No names.
#[derive(Clone, Debug, Default)]
pub struct TriageStats {
    pub docs: usize,
    pub docs_from_cache: usize,
    pub pages_read_now: usize,
    pub pages_cached: usize,
    /// Pages that got handwriting evidence this run (Vision not involved).
    pub hw_now: usize,
    /// Pages read whose handwriting evidence is missing at the end.
    pub hw_missing: usize,
    pub failures: BTreeMap<String, usize>,
    pub sampled_docs: usize,
    pub hash_changed: usize,
}

/// A recogniser of encoded page images: Vision in the program, a stand-in in some tests.
pub trait Reader {
    fn read(&mut self, jpeg: &[u8]) -> Result<Vec<crate::ocr::OcrLine>, String>;
}

/// Vision with one candidate per line. A model that failed scand's Vision self-check
/// ([`scand::vision::health`]) reads nothing: every page fails `vision_model_damaged`
/// (`corpus triage` runs the check, and its repair, before it starts).
pub struct VisionReader(Result<scand::vision::TextRecognizer, scand::vision::VisionError>);

impl VisionReader {
    pub fn new() -> Self {
        VisionReader(scand::vision::TextRecognizer::new(&scand::vision::Options { candidates: 1, ..Default::default() }))
    }
}

impl Default for VisionReader {
    fn default() -> Self {
        Self::new()
    }
}

impl Reader for VisionReader {
    fn read(&mut self, jpeg: &[u8]) -> Result<Vec<crate::ocr::OcrLine>, String> {
        use scand::vision::VisionError as E;
        let read = match &mut self.0 {
            Ok(recognizer) => recognizer.recognize(jpeg),
            Err(e) => Err(e.clone()),
        };
        match read {
            Ok(p) => Ok(lines_from_vision(&p)),
            Err(e) => Err(match e {
                E::EmptyInput => "vision_empty",
                E::UndecodableImage => "vision_undecodable",
                E::Request(_) => "vision_request",
                E::MissingWordBox { .. } => "vision_word_box",
                E::ModelDamaged(_) => "vision_model_damaged",
                E::TimedOut { .. } => "vision_timeout",
            }
            .into()),
        }
    }
}

/// Read one page: render, measure, encode, recognise.
pub fn read_page(pdf: &Pdf, n: u32, dpi: f64, reader: &mut dyn Reader) -> Result<PageScan, String> {
    if n as usize > pdf.page_count() {
        return Err("no_such_page".into());
    }
    let mut raster = pdf.render(n as usize, dpi / 72.0, true).ok_or("render")?;
    let (ink, grid, rules) = measure(&raster);
    let jpeg = raster.jpeg(0.85).ok_or("encode")?;
    let lines = reader.read(&jpeg)?;
    Ok(PageScan { n, w: raster.width, h: raster.height, lines, ink, grid, rules, hw: None })
}

/// Add handwriting evidence to the pages of `c` that lack it: render each again (in colour for a
/// colour scan) at the cache's dpi and measure it against the lines Vision already found. Vision is
/// not run. Returns how many pages got evidence.
pub fn add_handwriting(pdf: &Pdf, doc: &ListedDoc, c: &mut DocCache) -> usize {
    let mut added = 0;
    for n in c.hw_todo() {
        let gray = doc.scan_page(n).map_or(doc.colour.as_str(), |p| p.colour.as_str());
        let gray = matches!(gray, "bilevel" | "gray");
        let ev = pdf.render(n as usize, c.dpi / 72.0, gray).and_then(|r| {
            let p = c.pages.iter().find(|p| p.n == n)?;
            (r.width == p.w && r.height == p.h).then(|| analyse(&r, &p.lines, &p.rules))
        });
        match ev {
            Some(e) => {
                if let Some(p) = c.pages.iter_mut().find(|p| p.n == n) {
                    p.hw = Some(e);
                    added += 1;
                }
            }
            None => c.hw_failed.push(n),
        }
    }
    added
}

/// Triage one document, reusing and extending its cache. Returns the cache, how many pages Vision
/// read now and how many pages got handwriting evidence now.
pub fn triage_doc(cfg: &TriageConfig, doc: &ListedDoc, sha: &str, reader: &mut dyn Reader) -> (DocCache, usize, usize) {
    let scan: Vec<u32> = doc.scan_pages.iter().map(|p| p.n).collect();
    let (planned, sampling) = triage_pages(&scan, cfg.cap);
    let mut c = match read_cache(&cfg.dir, sha) {
        Some(c) if c.planned == planned && (c.dpi - cfg.dpi).abs() < 1e-9 => c,
        _ => DocCache { version: CACHE_VERSION, sha256: sha.into(), sampling, planned, dpi: cfg.dpi, ..DocCache::default() },
    };
    if c.complete() && c.hw_todo().is_empty() {
        return (c, 0, 0);
    }
    let Some(pdf) = Pdf::open(&doc.path) else {
        c.open_failed = Some("open".into());
        let _ = write_cache(&cfg.dir, &c);
        return (c, 0, 0);
    };
    c.pdf_pages = pdf.page_count() as u32;
    let mut done_now = 0;
    let todo: Vec<u32> =
        c.planned.iter().copied().filter(|n| !c.pages.iter().any(|p| p.n == *n) && !c.failed.iter().any(|f| f.n == *n)).collect();
    for (i, n) in todo.into_iter().enumerate() {
        // Vision drains its own autorelease pool per page; CoreGraphics and ImageIO objects are
        // reference counted and released here.
        match read_page(&pdf, n, cfg.dpi, reader) {
            Ok(p) => {
                c.pages.push(p);
                done_now += 1;
            }
            Err(kind) => c.failed.push(PageFail { n, kind }),
        }
        if i % 8 == 7 {
            c.pages.sort_by_key(|p| p.n);
            let _ = write_cache(&cfg.dir, &c);
        }
    }
    c.pages.sort_by_key(|p| p.n);
    c.failed.sort_by_key(|f| f.n);
    let hw_now = add_handwriting(&pdf, doc, &mut c);
    let _ = write_cache(&cfg.dir, &c);
    (c, done_now, hw_now)
}

/// Triage every document on `cfg.threads` threads (at most 6), longest first. `make_reader` builds
/// one reader per thread. Writes `triage/index.tsv` and `triage/summary.txt`.
pub fn triage_all(
    cfg: &TriageConfig,
    docs: &[ListedDoc],
    make_reader: &(dyn Fn() -> Box<dyn Reader> + Sync),
    progress: &(dyn Fn(&TriageStats, usize) + Sync),
) -> io::Result<TriageStats> {
    fs::create_dir_all(cache_dir(&cfg.dir))?;
    let mut order: Vec<usize> = (0..docs.len()).collect();
    order.sort_by_key(|&i| {
        std::cmp::Reverse(triage_pages(&docs[i].scan_pages.iter().map(|p| p.n).collect::<Vec<_>>(), cfg.cap).0.len())
    });
    let queue = Mutex::new(order.into_iter().collect::<VecDeque<usize>>());
    let rows: Mutex<Vec<Option<IndexRow>>> = Mutex::new(vec![None; docs.len()]);
    let stats = Arc::new(Mutex::new(TriageStats::default()));
    let finished = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..cfg.threads.clamp(1, 6) {
            s.spawn(|| {
                let mut reader = make_reader();
                loop {
                    let next = queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).pop_front();
                    let Some(i) = next else { break };
                    let doc = &docs[i];
                    let row = match sha256_file(&doc.path) {
                        Err(_) => {
                            let mut st = stats.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            st.docs += 1;
                            *st.failures.entry("io_error".into()).or_default() += 1;
                            IndexRow { path: doc.path.clone(), status: "io_error".into(), ..IndexRow::default() }
                        }
                        Ok(sha) => {
                            let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                triage_doc(cfg, doc, &sha, reader.as_mut())
                            }));
                            let mut st = stats.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            record(&mut st, doc, sha, out.ok())
                        }
                    };
                    rows.lock().unwrap_or_else(std::sync::PoisonError::into_inner)[i] = Some(row);
                    let done = finished.fetch_add(1, Ordering::SeqCst) + 1;
                    let st = stats.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
                    progress(&st, done);
                }
            });
        }
    });
    let rows = rows.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut tsv = String::from(INDEX_HEADER);
    tsv.push('\n');
    for r in rows.into_iter().flatten() {
        let _ = writeln!(tsv, "{}\t{}\t{}\t{}\t{}", r.path.to_string_lossy(), r.sha256, r.status, r.pages_read, r.pages_failed);
    }
    write_atomic(&cfg.dir.join("triage").join("index.tsv"), tsv.as_bytes())?;
    let st = stats.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    let mut sum = format!(
        "documents: {}\nfrom cache only: {}\npages read this run: {}\npages from cache: {}\npages given handwriting evidence this run: {}\npages without handwriting evidence: {}\ndocuments sampled (more than {} scan pages): {}\nfile hash differs from the survey: {}\nfailures:\n",
        st.docs,
        st.docs_from_cache,
        st.pages_read_now,
        st.pages_cached,
        st.hw_now,
        st.hw_missing,
        cfg.cap,
        st.sampled_docs,
        st.hash_changed
    );
    for (k, v) in &st.failures {
        let _ = writeln!(sum, "  {k}: {v}");
    }
    write_atomic(&cfg.dir.join("triage").join("summary.txt"), sum.as_bytes())?;
    Ok(st)
}

/// Count one document's outcome (`None` when its triage panicked) and make its index row.
fn record(st: &mut TriageStats, doc: &ListedDoc, sha: String, out: Option<(DocCache, usize, usize)>) -> IndexRow {
    st.docs += 1;
    if sha != doc.sha256 {
        st.hash_changed += 1;
    }
    let Some((c, now, hw_now)) = out else {
        *st.failures.entry("doc_panic".into()).or_default() += 1;
        return IndexRow { path: doc.path.clone(), sha256: sha, status: "panic".into(), ..IndexRow::default() };
    };
    if now == 0 && hw_now == 0 {
        st.docs_from_cache += 1;
    }
    st.pages_read_now += now;
    st.hw_now += hw_now;
    st.hw_missing += c.hw_todo().len() + c.hw_failed.len();
    st.pages_cached += c.pages.len() - now;
    if c.sampling != "all" {
        st.sampled_docs += 1;
    }
    for f in &c.failed {
        *st.failures.entry(f.kind.clone()).or_default() += 1;
    }
    if let Some(k) = &c.open_failed {
        *st.failures.entry(format!("doc_{k}")).or_default() += 1;
    }
    let status = if c.open_failed.is_some() {
        "open_failed"
    } else if c.failed.is_empty() {
        "ok"
    } else {
        "partial"
    };
    IndexRow {
        path: doc.path.clone(),
        sha256: sha,
        status: status.into(),
        pages_read: c.pages.len(),
        pages_failed: c.failed.len(),
    }
}
