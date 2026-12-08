//! The run summary and the agreement report. Both hold counts, rates, token
//! counts and page ids only, never page text.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};

use scand::correct::Aligner;

use crate::agree::{self, Columns, PageAgreement, Totals};
use crate::manifest::Page;
use crate::store::{Record, Status, Store, Usage};

/// The nine readers, in report order.
pub const READERS: [&str; 9] = ["vision", "paddle", "ovis", "haiku", "sonnet", "opus", "luna", "terra", "sol"];

fn pct(r: Option<f64>) -> String {
    r.map_or_else(|| "-".into(), |v| format!("{:.1}", v * 100.0))
}

fn ratio(n: u64, d: u64) -> Option<f64> {
    (d > 0).then(|| n as f64 / d as f64)
}

/// Per reader over `pages`: the latest status counts, and requests, tokens and
/// call time over every attempt.
pub fn status_table(records: &[Record], pages: &[Page]) -> String {
    let ids: std::collections::HashSet<&str> = pages.iter().map(|p| p.id.as_str()).collect();
    let mut latest: HashMap<(&str, &str), &Record> = HashMap::new();
    let mut requests: HashMap<&str, u64> = HashMap::new();
    let mut usage: HashMap<&str, (Usage, bool)> = HashMap::new();
    let mut time: HashMap<&str, u64> = HashMap::new();
    let mut models: HashMap<&str, BTreeMap<&str, usize>> = HashMap::new();
    let mut classes: HashMap<&str, BTreeMap<&str, usize>> = HashMap::new();
    for r in records.iter().filter(|r| ids.contains(r.page.as_str())) {
        latest.insert((r.reader.as_str(), r.page.as_str()), r);
        *requests.entry(&r.reader).or_default() += u64::from(r.requests);
        *time.entry(&r.reader).or_default() += r.duration_ms;
        if let Some(u) = r.usage {
            let e = usage.entry(&r.reader).or_default();
            e.0.add(&u);
            e.1 = true;
        }
        if !r.model.is_empty() {
            *models.entry(&r.reader).or_default().entry(&r.model).or_default() += 1;
        }
    }
    let mut counts: HashMap<&str, BTreeMap<Status, usize>> = HashMap::new();
    for ((reader, _), r) in &latest {
        *counts.entry(reader).or_default().entry(r.status).or_default() += 1;
        if let Some(c) = &r.error_class {
            *classes.entry(reader).or_default().entry(c).or_default() += 1;
        }
    }
    let mut s = String::new();
    let _ = writeln!(
        s,
        "{:<8} {:>5} {:>5} {:>7} {:>6} {:>7} {:>7} {:>9} {:>12} {:>10} {:>9}",
        "reader", "ok", "empty", "refused", "failed", "timeout", "pending", "requests", "input tok", "output tok", "call s"
    );
    for reader in READERS {
        let c = counts.get(reader).cloned().unwrap_or_default();
        let get = |st: Status| c.get(&st).copied().unwrap_or(0);
        let seen: usize = c.values().sum();
        let (u, has) = usage.get(reader).copied().unwrap_or_default();
        let tok = |v: u64| if has { v.to_string() } else { "-".into() };
        let _ = writeln!(
            s,
            "{:<8} {:>5} {:>5} {:>7} {:>6} {:>7} {:>7} {:>9} {:>12} {:>10} {:>9.0}",
            reader,
            get(Status::Ok),
            get(Status::Empty),
            get(Status::Refused),
            get(Status::Failed),
            get(Status::Timeout),
            pages.len().saturating_sub(seen),
            requests.get(reader).copied().unwrap_or(0),
            tok(u.input_total()),
            tok(u.output),
            time.get(reader).copied().unwrap_or(0) as f64 / 1000.0,
        );
    }
    let _ = writeln!(s, "\nmodels reported, and error classes of the latest records:");
    for reader in READERS {
        let m: Vec<String> =
            models.get(reader).map(|m| m.iter().map(|(k, v)| format!("{k} ({v})")).collect()).unwrap_or_default();
        let e: Vec<String> = classes.get(reader).map(|m| m.iter().map(|(k, v)| format!("{k} {v}")).collect()).unwrap_or_default();
        let _ = writeln!(
            s,
            "  {reader:<8} {}{}",
            m.join(", "),
            if e.is_empty() { String::new() } else { format!("; errors: {}", e.join(", ")) }
        );
    }
    s
}

/// The agreement of every page that has at least two usable readings, with
/// the page's grouping values.
pub struct Computed {
    pub pages: Vec<(Page, PageAgreement)>,
    /// Usable readings that could not be tokenised (sanitise refused them).
    pub untokenisable: usize,
}

/// Read the latest usable reading of each reader for each page and measure.
/// Pages are measured on all cores, each thread with its own aligner; the
/// result keeps the order of `pages`.
pub fn compute(store: &Store, pages: &[Page]) -> Result<Computed, String> {
    let latest = store.latest()?;
    let mut untokenisable = 0;
    let mut work: Vec<(&Page, Vec<Option<Vec<String>>>)> = Vec::new();
    for p in pages {
        let readings: Vec<Option<Vec<String>>> = READERS
            .iter()
            .map(|r| {
                let rec = latest.get(&(p.id.clone(), (*r).to_owned()))?;
                if !rec.status.usable() {
                    return None;
                }
                let raw = store.read_reading(r, &p.id)?;
                let tokens = agree::tokens(&raw).ok();
                untokenisable += usize::from(tokens.is_none());
                tokens
            })
            .collect();
        if readings.iter().filter(|r| r.is_some()).count() >= 2 {
            work.push((p, readings));
        }
    }
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get).min(work.len().max(1));
    let mut measured: Vec<(usize, PageAgreement)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut aligner = Aligner::new();
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some((_, readings)) = work.get(i) else { break };
                        done.push((i, agree::page(readings, &mut aligner)));
                    }
                    done
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
    });
    if measured.len() != work.len() {
        return Err("a measuring thread failed".into());
    }
    measured.sort_by_key(|(i, _)| *i);
    let pages = measured.into_iter().map(|(i, a)| (work[i].0.clone(), a)).collect();
    Ok(Computed { pages, untokenisable })
}

fn columns_line(label: &str, t: &Totals, c: &Columns) -> String {
    format!(
        "{label:<22} {:>5} {:>8} {:>7} {:>7} {:>9} {:>7} {:>7}",
        t.pages,
        c.columns,
        pct(ratio(c.ge7, c.columns)),
        pct(ratio(c.ge5, c.columns)),
        c.no_majority,
        pct(t.all_pairs().tolerant_rate()),
        pct(t.all_pairs().sensitive_rate()),
    )
}

const COLUMNS_HEADER: &str = "                       pages  columns  >=7/9%  >=5/9%  no-major  tol%   seq%";

/// The full agreement report.
pub fn agreement_report(c: &Computed) -> String {
    let n = READERS.len();
    let mut total = Totals::new(n);
    let mut groups: BTreeMap<(&'static str, String), Totals> = BTreeMap::new();
    for (p, a) in &c.pages {
        total.add(a, n);
        for (dim, value) in [
            ("kind", p.kind.clone()),
            ("handwriting", p.handwriting.clone()),
            ("dpi", p.dpi_band().to_owned()),
            ("colour", p.colour.clone()),
            ("capture", p.capture.clone()),
        ] {
            groups.entry((dim, value)).or_insert_with(|| Totals::new(n)).add(a, n);
        }
    }
    let mut s = String::new();
    let _ = writeln!(s, "Agreement of the nine readers (no page text; rates in %)\n");
    let _ = writeln!(
        s,
        "Tokens: scand's reading cleaner, hand markers removed, split on whitespace, case kept. tol = multiset overlap;\n\
         seq = words matched by an in-order alignment. Word positions come from one in-order (centre-star) alignment\n\
         of all usable readings, so a reader that orders blocks differently loses majority agreement there too.\n"
    );
    let _ = writeln!(
        s,
        "pages measured {} (all nine usable on {}); word positions {}; pairs too large to align in order {}; readings that could not be tokenised {}",
        total.pages, total.pages_full, total.all.columns, total.too_large, c.untokenisable
    );
    let _ = writeln!(s, "\nWord positions (columns of the centre-star alignment), all tokens and numeric tokens:");
    let _ = writeln!(s, "{COLUMNS_HEADER}");
    let _ = writeln!(s, "{}", columns_line("all", &total, &total.all));
    let _ = writeln!(s, "{}", columns_line("numeric", &total, &total.numeric));
    for (title, tolerant) in [("order-tolerant (multiset overlap)", true), ("order-sensitive (aligned in order)", false)] {
        let _ = writeln!(s, "\nPairwise agreement, {title}, word-weighted:");
        let _ = write!(s, "{:<8}", "");
        for r in READERS {
            let _ = write!(s, " {r:>7}");
        }
        let _ = writeln!(s);
        for (i, a) in READERS.iter().enumerate() {
            let _ = write!(s, "{a:<8}");
            for j in 0..n {
                let cell = if i == j {
                    "-".to_owned()
                } else {
                    let p = &total.pairs[i.min(j) * n + i.max(j)];
                    pct(if tolerant { p.tolerant_rate() } else { p.sensitive_rate() })
                };
                let _ = write!(s, " {cell:>7}");
            }
            let _ = writeln!(s);
        }
    }
    let _ = writeln!(s, "\nPer reader: mean pairwise agreement with the other eight, and agreement with the per-word majority:");
    let _ = writeln!(
        s,
        "{:<8} {:>7} {:>7} {:>10} {:>8} {:>10} {:>8}",
        "reader", "tol%", "seq%", "maj cols", "maj%", "num cols", "num%"
    );
    for (r, name) in READERS.iter().enumerate() {
        let p = total.pairs_of(r, n);
        let m = &total.vs_majority[r];
        let _ = writeln!(
            s,
            "{name:<8} {:>7} {:>7} {:>10} {:>8} {:>10} {:>8}",
            pct(p.tolerant_rate()),
            pct(p.sensitive_rate()),
            m.columns,
            pct(ratio(m.agree, m.columns)),
            m.numeric_columns,
            pct(ratio(m.numeric_agree, m.numeric_columns)),
        );
    }
    let mut last_dim = "";
    for ((dim, value), t) in &groups {
        if *dim != last_dim {
            let _ = writeln!(s, "\nBy {dim} (all tokens; numeric >=7/9% and majority agreement per reader follow):");
            let _ = writeln!(s, "{COLUMNS_HEADER}   num>=7% {}", READERS.map(|r| format!("{r:>7}")).join(""));
            last_dim = dim;
        }
        let per = (0..n).fold(String::new(), |mut acc, r| {
            let _ = write!(acc, "{:>7}", pct(ratio(t.vs_majority[r].agree, t.vs_majority[r].columns)));
            acc
        });
        let _ = writeln!(s, "{}   {:>7} {per}", columns_line(value, t, &t.all), pct(ratio(t.numeric.ge7, t.numeric.columns)));
    }
    s
}

/// One line per page: page id, grouping values, counts and rates.
pub fn pages_tsv(c: &Computed) -> String {
    let n = READERS.len();
    let mut s = String::from(
        "page_id\tkind\thandwriting\tdpi_band\tcolour\tcapture\tusable\tcolumns\tge7\tge5\tno_majority\tnumeric_columns\tnumeric_ge7\ttol\tseq",
    );
    for r in READERS {
        let _ = write!(s, "\tmaj_{r}");
    }
    s.push('\n');
    for (p, a) in &c.pages {
        let mut t = Totals::new(n);
        t.add(a, n);
        let all = t.all_pairs();
        let _ = write!(
            s,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            p.id,
            p.kind,
            p.handwriting,
            p.dpi_band(),
            p.colour,
            p.capture,
            a.usable,
            a.all.columns,
            a.all.ge7,
            a.all.ge5,
            a.all.no_majority,
            a.numeric.columns,
            a.numeric.ge7,
            pct(all.tolerant_rate()),
            pct(all.sensitive_rate()),
        );
        for m in &a.vs_majority {
            let _ = write!(s, "\t{}", pct(ratio(m.agree, m.columns)));
        }
        s.push('\n');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Record;
    use std::path::PathBuf;

    fn page(id: &str, kind: &str) -> Page {
        Page {
            id: id.into(),
            png: PathBuf::new(),
            width: 1,
            height: 1,
            dpi_x: 300.0,
            dpi_y: 300.0,
            colour: "gray".into(),
            kind: kind.into(),
            handwriting: "none".into(),
            capture: "scanner".into(),
            ..Page::default()
        }
    }

    fn rec(page: &str, reader: &str, status: Status) -> Record {
        Record {
            page: page.into(),
            reader: reader.into(),
            model: format!("{reader}-m"),
            prep: String::new(),
            requests: 1,
            duration_ms: 1000,
            out_chars: 0,
            out_words: 0,
            status,
            error_class: (status == Status::Failed).then(|| "x".into()),
            usage: (reader == "haiku").then_some(Usage { input: 5, cache_creation: 0, cache_read: 0, output: 2 }),
            image_sha256: None,
            ts: 0,
        }
    }

    #[test]
    fn report_from_a_synthetic_store() {
        let root = crate::testutil::temp_root("report");
        let store = Store::open(&root).unwrap();
        let pages = vec![page("p1", "letter"), page("p2", "receipt")];
        for p in ["p1", "p2"] {
            for (i, r) in READERS.iter().enumerate() {
                let text = if i == 8 { "Total 12.00 <hw>Paid</hw>" } else { "Total 12.00 Paid" };
                store.write_reading(r, p, text).unwrap();
                store.append(&rec(p, r, Status::Ok)).unwrap();
            }
        }
        store.append(&rec("p2", "sol", Status::Failed)).unwrap();
        let c = compute(&store, &pages).unwrap();
        assert_eq!(c.pages.len(), 2);
        let report = agreement_report(&c);
        assert!(report.contains("pages measured 2 (all nine usable on 1); word positions 6"));
        assert!(report.contains("By kind"));
        assert!(!report.contains("Paid"), "no page text in the report");
        let tsv = pages_tsv(&c);
        assert_eq!(tsv.lines().count(), 3);
        assert!(!tsv.contains("Total"));
        let table = status_table(&store.records().unwrap(), &pages);
        let sol = table.lines().find(|l| l.starts_with("sol")).unwrap();
        // p1 ok, p2 failed (latest); 3 requests over all attempts.
        assert_eq!(sol.split_whitespace().collect::<Vec<_>>()[1..=6], ["1", "0", "0", "1", "0", "0"]);
        let haiku = table.lines().find(|l| l.starts_with("haiku")).unwrap();
        assert!(haiku.contains(" 10 "), "haiku input tokens summed: {haiku}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
