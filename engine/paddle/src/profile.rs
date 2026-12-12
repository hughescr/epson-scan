//! GPU profiling: records that `sys` fills while profiling is on, and the
//! reports built from them. Safe code only. Off by default; when off, `sys`
//! never creates a record and every hook is one branch on an `Option`.
//!
//! Switched on by an environment variable (the crate's `*_PROFILE`):
//! - `cb`: the command-buffer timeline only (creation, commit, GPU start and
//!   end, CPU blocked in waits, readback). Encoding is unchanged, so the
//!   timeline is that of a normal run.
//! - any other non-empty value except `0`/`off`: also every dispatch's GPU
//!   time. Apple GPUs sample timestamp counters only at pass boundaries
//!   (`MTLCounterSamplingPointAtStageBoundary`; dispatch-boundary sampling is
//!   unsupported), so in this mode each dispatch gets its own compute pass,
//!   in the same command buffer, with start and end timestamps written to a
//!   counter sample buffer. That serialises dispatches a concurrent encoder
//!   would overlap and adds a pass boundary per dispatch: compare a run's
//!   GPU time with a `cb` run to see the distortion.
//!
//! Every dispatch carries a tag `phase.class` set by the caller (`tag()` on
//! the batch or encoder); the phase is the part before the first dot, and a
//! command buffer's phase is that of its first tagged dispatch.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// What a profiling run records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// Command-buffer timeline only.
    Cb,
    /// Timeline plus one timed pass per dispatch.
    Kernel,
}

impl Level {
    /// Level from environment variable `var` (unset, empty, `0` or `off`: none).
    pub fn from_env(var: &str) -> Option<Level> {
        let v = std::env::var(var).ok()?;
        match v.as_str() {
            "" | "0" | "off" => None,
            "cb" => Some(Level::Cb),
            _ => Some(Level::Kernel),
        }
    }
}

/// One timed dispatch, in host seconds (the clock of `GPUStartTime`).
#[derive(Clone, Debug)]
pub struct Span {
    pub tag: &'static str,
    pub kernel: String,
    pub start: f64,
    pub end: f64,
}

/// One command buffer. Host seconds throughout (mach uptime).
#[derive(Clone, Debug, Default)]
pub struct CbRecord {
    /// Order of creation within the profile.
    pub seq: usize,
    pub queue: u8,
    pub phase: &'static str,
    pub created: f64,
    pub committed: f64,
    pub wait_begin: f64,
    pub wait_end: f64,
    pub gpu_start: f64,
    pub gpu_end: f64,
    pub dispatches: usize,
    /// Per-dispatch GPU spans (kernel level only).
    pub spans: Vec<Span>,
}

/// Everything recorded since the last `take_profile`.
#[derive(Clone, Debug, Default)]
pub struct Record {
    pub cbs: Vec<CbRecord>,
    pub readback_s: f64,
    pub readback_bytes: u64,
    pub readbacks: u64,
    pub upload_s: f64,
    pub upload_bytes: u64,
    pub uploads: u64,
}

/// Phase of a tag: the text before the first dot.
pub fn phase_of(tag: &'static str) -> &'static str {
    tag.split_once('.').map_or(tag, |(p, _)| p)
}

/// Per-phase totals of one run (seconds).
#[derive(Clone, Debug, Default)]
pub struct PhaseSum {
    pub cbs: usize,
    /// Waits that blocked the CPU for more than 50 us.
    pub blocking_waits: usize,
    pub dispatches: usize,
    /// Wall time of the phase: per run of consecutive command buffers of the
    /// phase, first creation to last wait return, summed.
    pub wall: f64,
    /// Sum of command-buffer GPU times (`GPUEndTime - GPUStartTime`).
    pub gpu_busy: f64,
    /// GPU idle (no command buffer of any phase executing) just before this
    /// phase's command buffers started.
    pub gpu_idle: f64,
    /// The part of `gpu_idle` after the buffer was committed (launch latency;
    /// the rest is CPU work before the commit).
    pub launch: f64,
    /// CPU time from command-buffer creation to commit (encoding).
    pub encode: f64,
    /// CPU time blocked in `waitUntilCompleted`.
    pub wait: f64,
    /// Sum of dispatch spans (kernel level).
    pub kernel_sum: f64,
    /// Per command buffer, the union of its dispatch spans, summed.
    pub kernel_union: f64,
}

/// Per-class totals of one run.
#[derive(Clone, Debug, Default)]
pub struct ClassSum {
    pub calls: usize,
    /// Sum of the class's dispatch spans.
    pub secs: f64,
    /// GPU time attributed to the class: where spans overlap (independent
    /// passes running together), each instant is split evenly between the
    /// spans active then, so classes sum to the union of spans.
    pub attr: f64,
    pub kernels: BTreeSet<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub phases: BTreeMap<&'static str, PhaseSum>,
    pub classes: BTreeMap<&'static str, ClassSum>,
    pub readback_s: f64,
    pub readback_bytes: u64,
    pub readbacks: u64,
    pub upload_s: f64,
    pub upload_bytes: u64,
}

/// Per span, its share of the union: each instant split evenly between the
/// spans active then.
fn attributed(spans: &[Span]) -> Vec<f64> {
    let mut ev: Vec<(f64, bool, usize)> = Vec::with_capacity(spans.len() * 2);
    for (i, s) in spans.iter().enumerate() {
        ev.push((s.start, true, i));
        ev.push((s.end, false, i));
    }
    // Ends before starts at equal times, so touching spans do not overlap.
    ev.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut out = vec![0.0; spans.len()];
    let mut active: Vec<usize> = Vec::new();
    let mut t = f64::NEG_INFINITY;
    for (te, start, i) in ev {
        if !active.is_empty() && te > t {
            let share = (te - t) / active.len() as f64;
            for &j in &active {
                out[j] += share;
            }
        }
        t = te;
        if start {
            active.push(i);
        } else if let Some(p) = active.iter().position(|&j| j == i) {
            active.swap_remove(p);
        }
    }
    out
}

fn union_len(spans: &[Span]) -> f64 {
    let mut iv: Vec<(f64, f64)> = spans.iter().map(|s| (s.start, s.end)).collect();
    iv.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut tot = 0.0;
    let mut cur: Option<(f64, f64)> = None;
    for (s, e) in iv {
        match cur {
            Some((cs, ce)) if s <= ce => cur = Some((cs, ce.max(e))),
            Some((cs, ce)) => {
                tot += ce - cs;
                cur = Some((s, e));
            }
            None => cur = Some((s, e)),
        }
    }
    if let Some((cs, ce)) = cur {
        tot += ce - cs;
    }
    tot
}

impl Record {
    pub fn summarize(&self) -> Summary {
        let mut s = Summary {
            readback_s: self.readback_s,
            readback_bytes: self.readback_bytes,
            readbacks: self.readbacks,
            upload_s: self.upload_s,
            upload_bytes: self.upload_bytes,
            ..Summary::default()
        };
        let mut by_created: Vec<&CbRecord> = self.cbs.iter().collect();
        by_created.sort_by_key(|c| c.seq);
        for c in &by_created {
            let p = s.phases.entry(c.phase).or_default();
            p.cbs += 1;
            p.dispatches += c.dispatches;
            p.gpu_busy += (c.gpu_end - c.gpu_start).max(0.0);
            p.encode += (c.committed - c.created).max(0.0);
            p.wait += (c.wait_end - c.wait_begin).max(0.0);
            if c.wait_end - c.wait_begin > 50e-6 {
                p.blocking_waits += 1;
            }
            p.kernel_sum += c.spans.iter().map(|x| x.end - x.start).sum::<f64>();
            p.kernel_union += union_len(&c.spans);
            let attr = attributed(&c.spans);
            for (sp, a) in c.spans.iter().zip(attr) {
                let k = s.classes.entry(sp.tag).or_default();
                k.calls += 1;
                k.secs += sp.end - sp.start;
                k.attr += a;
                if !k.kernels.contains(&sp.kernel) {
                    k.kernels.insert(sp.kernel.clone());
                }
            }
        }
        // Wall per phase: runs of consecutive command buffers (creation order)
        // with the same phase; first creation to the latest wait return.
        let mut i = 0;
        while i < by_created.len() {
            let ph = by_created[i].phase;
            let t0 = by_created[i].created;
            let mut t1 = by_created[i].wait_end;
            let mut j = i + 1;
            while j < by_created.len() && by_created[j].phase == ph {
                t1 = t1.max(by_created[j].wait_end);
                j += 1;
            }
            s.phases.entry(ph).or_default().wall += (t1 - t0).max(0.0);
            i = j;
        }
        // GPU idle gaps: command buffers in GPU start order; a gap before a
        // command buffer counts for its phase.
        let mut by_gpu: Vec<&CbRecord> = self.cbs.iter().collect();
        by_gpu.sort_by(|a, b| a.gpu_start.total_cmp(&b.gpu_start));
        let mut end: Option<f64> = None;
        for c in by_gpu {
            if let Some(e) = end
                && c.gpu_start > e
            {
                let p = s.phases.entry(c.phase).or_default();
                p.gpu_idle += c.gpu_start - e;
                p.launch += c.gpu_start - c.committed.max(e);
            }
            end = Some(end.map_or(c.gpu_end, |e: f64| e.max(c.gpu_end)));
        }
        s
    }

    /// CSV of the timeline: one line per command buffer (`cb`) and per timed
    /// dispatch (`k`), times in ms from the first command buffer's creation.
    pub fn trace_csv(&self, run: usize) -> String {
        let t0 = self.cbs.iter().map(|c| c.created).fold(f64::INFINITY, f64::min);
        let ms = |t: f64| (t - t0) * 1e3;
        let mut out = String::new();
        let mut cbs: Vec<&CbRecord> = self.cbs.iter().collect();
        cbs.sort_by_key(|c| c.seq);
        for c in cbs {
            let _ = writeln!(
                out,
                "{run},cb,{},{},{},{},,{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
                c.seq,
                c.queue,
                c.phase,
                c.dispatches,
                ms(c.created),
                ms(c.committed),
                ms(c.gpu_start),
                ms(c.gpu_end),
                ms(c.wait_begin),
                ms(c.wait_end)
            );
            for sp in &c.spans {
                let _ = writeln!(
                    out,
                    "{run},k,{},{},{},1,{},{:.4},{:.4},,,,",
                    c.seq,
                    c.queue,
                    sp.tag,
                    sp.kernel,
                    ms(sp.start),
                    ms(sp.end)
                );
            }
        }
        out
    }
}

/// Header line of `Record::trace_csv`.
pub const TRACE_HEADER: &str =
    "run,kind,cb,queue,tag_or_phase,dispatches,kernel,t0_ms,t1_ms,gpu_start_ms,gpu_end_ms,wait_begin_ms,wait_end_ms";

fn sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(f64::total_cmp);
    v
}

fn median(v: &[f64]) -> f64 {
    let v = sorted(v.to_vec());
    if v.is_empty() {
        return 0.0;
    }
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

fn mmm(v: &[f64], per: f64) -> String {
    let s = sorted(v.to_vec());
    if s.is_empty() {
        return "-".into();
    }
    format!("{:.4} / {:.4} / {:.4}", s[0] / per, median(&s) / per, s[s.len() - 1] / per)
}

/// Table of per-phase and per-class figures over several runs, per page
/// (`per` = pages of the job). Phase columns are min / median / max over
/// runs; class columns are medians over runs.
pub fn report(runs: &[Summary], per: f64, level: Level) -> String {
    let mut out = String::new();
    if runs.is_empty() {
        return out;
    }
    let mut phases: BTreeSet<&'static str> = BTreeSet::new();
    for r in runs {
        phases.extend(r.phases.keys().copied());
    }
    let _ = writeln!(
        out,
        "profile ({} runs, level {:?}); seconds per page, phase figures min / median / max over runs",
        runs.len(),
        level
    );
    for ph in &phases {
        let get = |f: &dyn Fn(&PhaseSum) -> f64| -> Vec<f64> { runs.iter().map(|r| r.phases.get(ph).map_or(0.0, f)).collect() };
        let cbs = median(&get(&|p| p.cbs as f64)) / per;
        let bw = median(&get(&|p| p.blocking_waits as f64)) / per;
        let nd = median(&get(&|p| p.dispatches as f64)) / per;
        let _ = writeln!(out, "phase {ph}: {cbs:.1} command buffers, {bw:.1} blocking waits, {nd:.0} dispatches per page");
        let _ = writeln!(out, "  wall (first create .. last wait return)  {}", mmm(&get(&|p| p.wall), per));
        let _ = writeln!(out, "  GPU busy (sum of command buffers)       {}", mmm(&get(&|p| p.gpu_busy), per));
        let _ = writeln!(out, "  GPU idle before the phase's buffers     {}", mmm(&get(&|p| p.gpu_idle), per));
        let _ = writeln!(out, "    of which commit -> GPU start          {}", mmm(&get(&|p| p.launch), per));
        let _ = writeln!(out, "  CPU encode (create .. commit)           {}", mmm(&get(&|p| p.encode), per));
        let _ = writeln!(out, "  CPU blocked in waits                    {}", mmm(&get(&|p| p.wait), per));
        let _ = writeln!(out, "  wall - GPU busy                         {}", mmm(&get(&|p| p.wall - p.gpu_busy), per));
        if level == Level::Kernel {
            let _ = writeln!(out, "  sum of dispatch spans                   {}", mmm(&get(&|p| p.kernel_sum), per));
            let _ = writeln!(out, "  union of dispatch spans                 {}", mmm(&get(&|p| p.kernel_union), per));
            let _ =
                writeln!(out, "  in buffers, between dispatches          {}", mmm(&get(&|p| p.gpu_busy - p.kernel_union), per));
            let mut classes: BTreeSet<&'static str> = BTreeSet::new();
            for r in runs {
                classes.extend(r.classes.keys().copied().filter(|k| phase_of(k) == *ph));
            }
            let total = median(&get(&|p| p.kernel_union));
            let mut rows: Vec<(f64, String)> = classes
                .iter()
                .map(|c| {
                    let col = |f: &dyn Fn(&ClassSum) -> f64| -> Vec<f64> {
                        runs.iter().map(|r| r.classes.get(c).map_or(0.0, f)).collect()
                    };
                    let calls = median(&col(&|k| k.calls as f64));
                    let kern: BTreeSet<String> =
                        runs.iter().filter_map(|r| r.classes.get(c)).flat_map(|k| k.kernels.iter().cloned()).collect();
                    let attr = col(&|k| k.attr);
                    let m = median(&attr);
                    let mn = sorted(attr).first().copied().unwrap_or(0.0);
                    let raw = median(&col(&|k| k.secs));
                    (
                        m,
                        format!(
                            "  | {c:34} | {:>8.1} | {:>9.5} | {:>9.5} | {:>9.5} | {:>5.1}% | {} |",
                            calls / per,
                            m / per,
                            mn / per,
                            raw / per,
                            100.0 * m / total.max(1e-12),
                            kern.into_iter().collect::<Vec<_>>().join(" ")
                        ),
                    )
                })
                .collect();
            rows.sort_by(|a, b| b.0.total_cmp(&a.0));
            let _ = writeln!(
                out,
                "  | class | calls/page | GPU s/page attributed (median) | min | span sum (median) | share of union | kernels |"
            );
            for (_, r) in rows {
                let _ = writeln!(out, "{r}");
            }
        }
    }
    let rb: Vec<f64> = runs.iter().map(|r| r.readback_s).collect();
    let up: Vec<f64> = runs.iter().map(|r| r.upload_s).collect();
    let _ = writeln!(
        out,
        "CPU readback {} s/page ({:.0} reads, {:.1} MB per page); CPU upload {} s/page ({:.1} MB per page)",
        mmm(&rb, per),
        median(&runs.iter().map(|r| r.readbacks as f64).collect::<Vec<_>>()) / per,
        median(&runs.iter().map(|r| r.readback_bytes as f64).collect::<Vec<_>>()) / per / 1e6,
        mmm(&up, per),
        median(&runs.iter().map(|r| r.upload_bytes as f64).collect::<Vec<_>>()) / per / 1e6
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(tag: &'static str, a: f64, b: f64) -> Span {
        Span { tag, kernel: "k".into(), start: a, end: b }
    }

    #[test]
    fn union_merges_overlaps() {
        assert!((union_len(&[span("x.a", 0.0, 1.0), span("x.b", 0.5, 2.0), span("x.c", 3.0, 4.0)]) - 3.0).abs() < 1e-12);
    }

    #[test]
    fn attribution_splits_overlap_evenly() {
        let a = attributed(&[span("x.a", 0.0, 1.0), span("x.b", 0.5, 2.0), span("x.c", 2.0, 3.0)]);
        let want = [0.75, 1.25, 1.0];
        assert!(a.iter().zip(want).all(|(x, w)| (x - w).abs() < 1e-12), "{a:?}");
    }

    #[test]
    fn summary_attributes_gaps_and_walls() {
        let cb = |seq, phase, c: f64, g0: f64, g1: f64, w1: f64| CbRecord {
            seq,
            phase,
            created: c,
            committed: c + 0.1,
            wait_begin: c + 0.1,
            wait_end: w1,
            gpu_start: g0,
            gpu_end: g1,
            dispatches: 1,
            ..CbRecord::default()
        };
        let r =
            Record { cbs: vec![cb(0, "vision", 0.0, 0.2, 1.0, 1.1), cb(1, "decode", 1.1, 1.5, 2.0, 2.0)], ..Record::default() };
        let s = r.summarize();
        assert!((s.phases["vision"].wall - 1.1).abs() < 1e-12);
        assert!((s.phases["decode"].gpu_idle - 0.5).abs() < 1e-12);
        assert!((s.phases["decode"].launch - 0.3).abs() < 1e-12);
        assert!((s.phases["decode"].gpu_busy - 0.5).abs() < 1e-12);
        assert_eq!(phase_of("decode.attn.q"), "decode");
    }
}
