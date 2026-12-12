//! A behavioural self-check of Apple Vision's compiled text model, and its
//! repair.
//!
//! # The fault
//!
//! macOS compiles Vision's text-recognition model for each executable name
//! into `~/Library/Caches/<executable name>/com.apple.e5rt.e5bundlecache`
//! (see [`super::cache`]) the first time that program uses Vision, and
//! reuses it, in every later process of that name, until it is removed (a
//! rebuilt test binary kept its cache; a different program copied under the
//! name compiled a new one).
//! Some compiles come out damaged: one of the model's input-width variants
//! (1280 or 2560) is stored under a name one character short, and Vision
//! then silently drops every text line whose input falls in that variant, on
//! every run, with no error. Measured rates and effects are in DESIGN.md ("Vision model
//! self-check").
//!
//! # The check
//!
//! Once per process, before the first [`TextRecognizer`] is handed out, [`check`] reads the built-in probe lines ([`PROBES`]: three
//! per affected width group, compiled into the binary) with the same settings
//! the program uses and compares each reading with its known text exactly.
//! The verdict is behavioural: it never depends on the cache's undocumented
//! file format (that is looked at only for a hint in [`cache_hint`]). Warm, it
//! costs six small Vision calls, about 0.5 s; on the first run of a new
//! executable it also includes Vision's own compile (30 to 120 s, an
//! uncontended estimate).
//!
//! Only a [`Status::Sound`] model is used. A check that cannot run Vision
//! (the Claude command sandbox, where every request fails) or cannot take
//! the lock below is [`Status::Unavailable`], and is refused like a damaged
//! model: nothing is read with a model that was not checked.
//!
//! # Repair
//!
//! A program that can restart itself calls [`startup`] first: on a failed
//! check it removes this executable's own model cache directory (only that
//! one, see [`super::cache::remove_model_cache`]) and executes itself again
//! with the same arguments; the new process compiles a fresh model and checks
//! it. A check that hung ([`Status::Hung`]) is never repaired this way: its
//! thread may still be in Vision, compiling or reading the cache, so the
//! cache is not removed under it, and the model is refused as one that could
//! not be checked. A process cannot repair itself in place: removing the cache under a
//! running process makes its Vision return empty readings, and the model is
//! not compiled again until a new process starts. Removals are counted across
//! these restarts in [`ATTEMPT_VAR`] and stop after [`MAX_ATTEMPTS`];
//! restarts of any kind (also those that removed nothing) in [`RESTART_VAR`],
//! at most [`MAX_RESTARTS`] in a row. If the model is still damaged, the
//! program refuses ([`Damaged`]; exit status [`EXIT_MODEL_DAMAGED`]) unless
//! the user chose [`OnDamage::Continue`].
//!
//! A restart keeps only the file descriptors that are not close-on-exec:
//! standard input, output and error (Rust opens every file and socket
//! close-on-exec; a system library could open one that is not). Before it,
//! standard output is flushed and the local engine servers are stopped; it is
//! not made once the program was asked to stop ([`refuse_restart_when`]).
//!
//! # Several processes
//!
//! Every process that checks the model holds a `flock` on
//! `~/Library/Caches/<executable name>/.scand-vision-check.lock`, shared
//! while it uses Vision (also a model that failed its check, when the user
//! chose to continue, or a check that hung and may still be running); the
//! check of an absent cache (which compiles it) and every removal hold it
//! exclusively. So a repair never removes a cache another process is using,
//! two processes never compile the same cache at once, and a process that
//! waited for a repair by another sees the new cache and does not remove it
//! again (its record of the cache, taken under the lock, no longer matches,
//! or the lock stays taken past [`REPAIR_WAIT`]: then it restarts without
//! removing anything and checks the cache as it is). A process that cannot
//! take the lock within [`LOCK_WAIT`] does not run Vision at all.
//!
//! The lock protects against other processes of this program. Another
//! program of the same user that writes into the cache directory is outside
//! it (it could change the user's files anyway).

mod probes;

use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{self, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

pub use probes::{PROBES, Probe};

use super::cache::{self, Removal};
use super::{Options, TextRecognizer, VisionError};

/// Exit status of a command that refused to run because the model is damaged
/// (or could not be checked).
pub const EXIT_MODEL_DAMAGED: u8 = 7;

/// Environment variable that counts the cache removals made so far by a
/// chain of restarts (see [`startup`]).
pub const ATTEMPT_VAR: &str = "SCAND_VISION_REPAIR_ATTEMPT";

/// Environment variable that counts the restarts made so far in a row.
pub const RESTART_VAR: &str = "SCAND_VISION_RESTARTS";

/// Most cache removals (each followed by a fresh compile) before giving up.
///
/// Chosen so that a refusal by bad luck alone is rarer than 1 in 10,000
/// fresh installs, *assuming* that compiles are damaged independently of
/// each other. A fresh install makes up to `MAX_ATTEMPTS + 1` compiles (the
/// first one and one after each removal) and refuses only if every one is
/// damaged; 35 of 84 measured compiles were damaged (DESIGN.md, "Vision
/// model self-check"). At that rate 11 compiles would do (0.417^11 =
/// 6.6e-5); at the upper end of its 95 % confidence interval, 0.53, 15 are
/// needed (0.53^15 = 7e-5), hence 14 removals. Independence is an
/// assumption, not a measured fact: runs of 3 and of 7 damaged compiles in
/// a row were seen while the machine was under heavy load (cause unknown),
/// and if damage clusters like that, refusals are more likely than the
/// figure above.
pub const MAX_ATTEMPTS: u32 = 14;

/// Most restarts in a row (with or without a removal; the daemon's count
/// starts again after each job it lets run): twice [`MAX_ATTEMPTS`], so
/// that restarts which removed nothing (another process held or replaced
/// the cache) cannot use up the removals.
pub const MAX_RESTARTS: u32 = 2 * MAX_ATTEMPTS;

/// What one compile of the model takes, in seconds: an uncontended
/// estimate from the measurements (a machine busy with other work takes
/// longer), the range that the progress message names
/// ([`repair_message`]).
pub const COMPILE_SECONDS: (u64, u64) = (30, 120);

/// The lock file, in `~/Library/Caches/<executable name>/`.
pub const LOCK_FILE: &str = ".scand-vision-check.lock";

/// Longest wait for the probes, Vision's compile included (measured 30 to
/// 100 s uncontended; one damaged build was seen to hang for 11 minutes).
pub const CHECK_TIMEOUT: Duration = Duration::from_secs(300);

/// Longest wait for the lock: a first compile by another process may hold it
/// exclusively for as long as its check may take (300 s).
pub const LOCK_WAIT: Duration = Duration::from_secs(330);

/// Longest wait to remove the cache while other processes hold it shared.
pub const REPAIR_WAIT: Duration = Duration::from_secs(30);

/// What a program does when the model is still damaged after the repairs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OnDamage {
    /// Refuse to read pages (the default).
    #[default]
    Refuse,
    /// Read anyway, with a loud warning in the summary.
    Continue,
}

/// The verdict of one check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// Every probe read exactly right.
    Sound,
    /// At least one probe read wrong.
    Damaged,
    /// Vision did not finish the probes within the time limit.
    Hung,
    /// The check could not run: Vision failed every request (it cannot run
    /// here), the check's thread did not start, or the lock could not be
    /// taken. Holds the reason.
    Unavailable(String),
}

/// One probe's outcome.
#[derive(Clone, Debug)]
pub struct ProbeResult {
    pub probe: Probe,
    /// The lines read, joined with `\n`, or the error.
    pub reading: Result<String, String>,
    pub elapsed: Duration,
}

impl ProbeResult {
    /// The reading is exactly the probe's text.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.reading.as_deref() == Ok(self.probe.text)
    }
}

/// The result of one check.
#[derive(Clone, Debug)]
pub struct Report {
    pub status: Status,
    /// In [`PROBES`] order; shorter when Vision hung.
    pub probes: Vec<ProbeResult>,
    /// Wall time of the probes (Vision's compile included).
    pub elapsed: Duration,
    /// This executable's model cache directory, if known.
    pub cache_dir: Option<PathBuf>,
    /// Cache removals made before this check by the chain of restarts.
    pub repairs_before: u32,
}

impl Report {
    /// The model may be used: every probe read right.
    #[must_use]
    pub fn usable(&self) -> bool {
        self.status == Status::Sound
    }

    /// Names of the probes that read wrong.
    #[must_use]
    pub fn failed(&self) -> Vec<&'static str> {
        self.probes
            .iter()
            .filter(|p| !p.passed())
            .map(|p| p.probe.name)
            .collect()
    }

    fn problem(&self) -> String {
        match &self.status {
            Status::Hung => format!(
                "Vision did not finish its self-check within {} s",
                CHECK_TIMEOUT.as_secs()
            ),
            Status::Unavailable(why) => format!("the self-check could not run: {why}"),
            Status::Sound | Status::Damaged => {
                let failed = self.failed();
                format!(
                    "{} of {} self-check lines read wrong ({})",
                    failed.len(),
                    PROBES.len(),
                    failed.join(", ")
                )
            }
        }
    }
}

/// The model failed its check (or could not be checked) and the program
/// refuses to read with it.
#[derive(Clone, Debug)]
pub struct Damaged {
    pub report: Arc<Report>,
    /// Why no (further) repair was made.
    pub not_repaired: String,
}

impl fmt::Display for Damaged {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cache = self
            .report
            .cache_dir
            .as_ref()
            .map_or_else(|| "unknown".to_owned(), |p| p.display().to_string());
        if let Status::Unavailable(why) = &self.report.status {
            return write!(
                f,
                "Apple Vision's compiled text model for this program could not be checked \
                 ({why}; {}), so nothing is read with it. Its compiled model is in {cache}.",
                self.not_repaired
            );
        }
        if self.report.status == Status::Hung {
            return write!(
                f,
                "Apple Vision's compiled text model for this program could not be checked \
                 ({}; {}), so nothing is read with it. Its compiled model is in {cache}; \
                 removing that directory while no copy of this program runs makes the next \
                 run compile it again.",
                self.report.problem(),
                self.not_repaired
            );
        }
        write!(
            f,
            "Apple Vision's compiled text model for this program is damaged: {}; it would \
             silently lose text. Its compiled model is in {cache} ({}). Removing that \
             directory while no copy of this program runs makes the next run compile it again \
             (`scand doctor --repair` does this for scand).",
            self.report.problem(),
            self.not_repaired
        )
    }
}

impl std::error::Error for Damaged {}

/// Process-wide state of the check.
struct State {
    report: Option<Arc<Report>>,
    /// The lock file, locked shared while the model may be in use
    /// (exclusive during a first compile or a removal).
    lock: Option<File>,
    /// Executable and cache as they were at the last check, taken under the
    /// lock.
    fingerprint: Option<u64>,
    on_damage: OnDamage,
    /// Restarts in a row so far (from [`RESTART_VAR`]; the daemon resets it
    /// when it lets a job run).
    restarts: u32,
}

fn state() -> MutexGuard<'static, State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE
        .get_or_init(|| {
            Mutex::new(State {
                report: None,
                lock: None,
                fingerprint: None,
                on_damage: OnDamage::Refuse,
                restarts: env_count(RESTART_VAR),
            })
        })
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Choose what happens when the model stays damaged (default
/// [`OnDamage::Refuse`]). Call it before the first check.
pub fn set_on_damage(on_damage: OnDamage) {
    state().on_damage = on_damage;
}

/// Never restart once `stop` is set (the daemon's stop flag): a stop asked
/// for before a restart would be lost with the process image.
pub fn refuse_restart_when(stop: Arc<AtomicBool>) {
    let _ = stop_flag().set(stop);
}

fn stop_flag() -> &'static OnceLock<Arc<AtomicBool>> {
    static STOP: OnceLock<Arc<AtomicBool>> = OnceLock::new();
    &STOP
}

/// This executable's file name as it was started (a symlink's own name: it
/// is the name macOS keys the model cache on, measured).
#[must_use]
pub fn exe_name() -> Option<OsString> {
    std::env::current_exe()
        .ok()?
        .file_name()
        .map(std::ffi::OsStr::to_os_string)
}

/// This executable's model cache directory.
#[must_use]
pub fn cache_dir() -> Option<PathBuf> {
    let caches = cache::caches_root(&std::env::home_dir()?);
    Some(cache::model_cache_path(&caches, &exe_name()?))
}

/// Open (creating it and its directories if needed) the lock file, following
/// no symlink below the home directory.
fn open_lock() -> Result<File, String> {
    let (Some(home), Some(name)) = (std::env::home_dir(), exe_name()) else {
        return Err("no home directory or executable name".to_owned());
    };
    cache::open_in_exe_dir(&home, &name, LOCK_FILE.as_ref())
        .map_err(|e| format!("cannot open the lock file: {e}"))
}

/// Take `file`'s lock (shared or exclusive), waiting at most `wait`.
fn lock_within(file: &File, exclusive: bool, wait: Duration) -> io::Result<bool> {
    let started = Instant::now();
    loop {
        let got = if exclusive {
            file.try_lock()
        } else {
            file.try_lock_shared()
        };
        match got {
            Ok(()) => return Ok(true),
            Err(fs::TryLockError::WouldBlock) => {}
            Err(fs::TryLockError::Error(e)) => return Err(e),
        }
        if started.elapsed() >= wait {
            return Ok(false);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// The lock for a check: shared while `cache` exists, exclusive while it is
/// absent (the check compiles it, and only one process may). A shared lock
/// is kept only if the cache still exists once it is held (no process of
/// this program can remove or compile it then). Waits at most `wait`.
fn lock_for_check(file: &File, cache: &Path, wait: Duration) -> io::Result<bool> {
    let started = Instant::now();
    loop {
        let exclusive = !cache.exists();
        let got = if exclusive {
            file.try_lock()
        } else {
            file.try_lock_shared()
        };
        match got {
            Ok(()) if exclusive || cache.exists() => return Ok(true),
            // Removed between the look and the lock: try again, exclusively.
            Ok(()) => file.unlock()?,
            Err(fs::TryLockError::WouldBlock) => {}
            Err(fs::TryLockError::Error(e)) => return Err(e),
        }
        if started.elapsed() >= wait {
            return Ok(false);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// The lock for a check, or why it could not be had.
fn take_check_lock(cache: Option<&Path>) -> Result<File, String> {
    let file = open_lock()?;
    let Some(cache) = cache else {
        return Err("no model cache path".to_owned());
    };
    match lock_for_check(&file, cache, LOCK_WAIT) {
        Ok(true) => Ok(file),
        Ok(false) => Err(format!(
            "another process of this program held the model's lock for over {} s",
            LOCK_WAIT.as_secs()
        )),
        Err(e) => Err(format!("cannot lock the model's lock file: {e}")),
    }
}

/// A hash of the executable's identity and the cache tree's names, inodes,
/// sizes and times (not contents): changes when either is rebuilt.
#[must_use]
pub fn fingerprint() -> u64 {
    let mut h = DefaultHasher::new();
    if let Some(meta) = std::env::current_exe()
        .ok()
        .and_then(|p| fs::metadata(p).ok())
    {
        (
            meta.dev(),
            meta.ino(),
            meta.len(),
            meta.mtime(),
            meta.mtime_nsec(),
        )
            .hash(&mut h);
    }
    if let Some(dir) = cache_dir() {
        let mut entries = Vec::new();
        walk(&dir, &mut entries, 0);
        entries.sort();
        entries.hash(&mut h);
    }
    h.finish()
}

/// Names and metadata under `dir`, not following symlinks, at most 8 deep.
fn walk(dir: &Path, out: &mut Vec<(Vec<u8>, u64, u64, i64, i64)>, depth: usize) {
    if depth > 8 {
        return;
    }
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return;
    };
    out.push((
        dir.as_os_str().as_bytes().to_vec(),
        meta.ino(),
        meta.len(),
        meta.mtime(),
        meta.mtime_nsec(),
    ));
    if !meta.is_dir() {
        return;
    }
    if let Ok(read) = fs::read_dir(dir) {
        for entry in read.flatten() {
            walk(&entry.path(), out, depth + 1);
        }
    }
}

/// Read every probe with a fresh recognizer on its own thread, waiting at
/// most `timeout` in all.
#[must_use]
pub fn run_probes(timeout: Duration) -> (Status, Vec<ProbeResult>, Duration) {
    let started = Instant::now();
    let (tx, rx) = mpsc::channel();
    let spawned = std::thread::Builder::new()
        .name("vision-self-check".to_owned())
        .spawn(move || {
            let mut recognizer = TextRecognizer::unchecked(&Options {
                candidates: 1,
                ..Options::default()
            });
            for probe in PROBES {
                let t = Instant::now();
                let reading = recognizer
                    .recognize(probe.image)
                    .map(|page| {
                        page.lines
                            .iter()
                            .map(|l| l.text.as_str())
                            .collect::<Vec<_>>()
                            .join("\n")
                    })
                    .map_err(|e| e.reveal().to_string());
                if tx
                    .send(ProbeResult {
                        probe,
                        reading,
                        elapsed: t.elapsed(),
                    })
                    .is_err()
                {
                    return;
                }
            }
        });
    if let Err(e) = spawned {
        let why = format!("the self-check thread could not start: {e}");
        return (Status::Unavailable(why), Vec::new(), started.elapsed());
    }
    let mut results = Vec::with_capacity(PROBES.len());
    while results.len() < PROBES.len() {
        let left = timeout.saturating_sub(started.elapsed());
        match rx.recv_timeout(left) {
            Ok(result) => results.push(result),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                return (Status::Hung, results, started.elapsed());
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let elapsed = started.elapsed();
    let status = if results.len() == PROBES.len() && results.iter().all(ProbeResult::passed) {
        Status::Sound
    } else if results.len() == PROBES.len()
        && let Some(why) = all_request_failures(&results)
    {
        Status::Unavailable(why)
    } else {
        Status::Damaged
    };
    (status, results, elapsed)
}

/// The first description if every probe failed with a request error (Vision
/// does not run here at all).
fn all_request_failures(results: &[ProbeResult]) -> Option<String> {
    let mut first = None;
    for r in results {
        match &r.reading {
            Err(e) if e.starts_with("Vision request failed") => {
                first.get_or_insert_with(|| e.clone());
            }
            _ => return None,
        }
    }
    first
}

/// A count from the environment (set by the restart before this process).
fn env_count(var: &str) -> u32 {
    std::env::var(var)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

/// Whether the lock is kept after a check that ended with `status`: always
/// while the model may be used or a hung check may still be using it; not
/// for a refused model that nothing uses (so that another process, or
/// `scand doctor --repair`, may repair it).
fn keeps_lock(status: &Status, on_damage: OnDamage) -> bool {
    match status {
        Status::Sound | Status::Hung => true,
        Status::Damaged | Status::Unavailable(_) => on_damage == OnDamage::Continue,
    }
}

/// Run the check now under the lock and record it (the cached report is
/// replaced). Called with the state held. Vision is not run without the
/// lock.
fn check_locked(st: &mut State) -> Arc<Report> {
    let cache = cache_dir();
    let mut lock_failure = None;
    if st.lock.is_none() {
        match take_check_lock(cache.as_deref()) {
            Ok(file) => st.lock = Some(file),
            Err(why) => lock_failure = Some(why),
        }
    }
    let (mut status, probes, elapsed) = match lock_failure {
        Some(why) => (Status::Unavailable(why), Vec::new(), Duration::ZERO),
        None => run_probes(CHECK_TIMEOUT),
    };
    // Recorded under the lock: the cache these probes read.
    st.fingerprint = Some(fingerprint());
    if let Some(file) = &st.lock {
        // Down to shared (a compile held it exclusively). `flock` lets go
        // before it takes the new lock, so this can wait; not for ever.
        if !matches!(lock_within(file, false, LOCK_WAIT), Ok(true)) {
            st.lock = None;
            if status != Status::Hung {
                status = Status::Unavailable(format!(
                    "the model's lock was lost after the check and not taken back within {} s",
                    LOCK_WAIT.as_secs()
                ));
            }
        }
    }
    let report = Arc::new(Report {
        status,
        probes,
        elapsed,
        cache_dir: cache,
        repairs_before: env_count(ATTEMPT_VAR),
    });
    if !keeps_lock(&report.status, st.on_damage) {
        st.lock = None;
    }
    st.report = Some(Arc::clone(&report));
    report
}

/// The process's check: run once, then the same report.
#[must_use]
pub fn check() -> Arc<Report> {
    let mut st = state();
    if let Some(report) = &st.report {
        return Arc::clone(report);
    }
    check_locked(&mut st)
}

/// Run the check again (the model stays loaded, so this is the warm cost).
#[must_use]
pub fn recheck() -> Arc<Report> {
    check_locked(&mut state())
}

/// Whether the executable or its model cache changed since the last check
/// (a few `stat` calls).
#[must_use]
pub fn changed_since_check() -> bool {
    let recorded = state().fingerprint;
    recorded != Some(fingerprint())
}

/// For [`OnDamage::Continue`]: hold the lock shared before a model that
/// failed its check is used (waiting at most `wait`). `false` if it cannot
/// be had: then the model is not used either.
fn hold_shared(st: &mut State, wait: Duration) -> bool {
    if st.lock.is_some() {
        return true;
    }
    let Ok(file) = open_lock() else {
        return false;
    };
    if matches!(lock_within(&file, false, wait), Ok(true)) {
        st.lock = Some(file);
        true
    } else {
        false
    }
}

/// The gate of [`TextRecognizer::new`](super::TextRecognizer::new): the
/// process's check, and the [`OnDamage`] choice.
pub(super) fn gate() -> Result<(), VisionError> {
    let report = check();
    if report.usable() {
        return Ok(());
    }
    let mut st = state();
    if st.on_damage == OnDamage::Continue && hold_shared(&mut st, Duration::ZERO) {
        return Ok(());
    }
    Err(VisionError::ModelDamaged(
        Damaged {
            report,
            not_repaired: "this program does not repair it itself".to_owned(),
        }
        .to_string(),
    ))
}

/// The warning to print when this process reads with a model that failed its
/// check (the user chose [`OnDamage::Continue`]); `None` otherwise.
#[must_use]
pub fn degraded_warning() -> Option<String> {
    let st = state();
    let report = st.report.as_ref()?;
    if report.usable() {
        return None;
    }
    Some(format!(
        "WARNING: Apple Vision's compiled text model for this program failed its self-check \
         ({}); text was read with it anyway, as asked, and may be missing whole lines. \
         Model cache: {}",
        report.problem(),
        report
            .cache_dir
            .as_ref()
            .map_or_else(|| "unknown".to_owned(), |p| p.display().to_string())
    ))
}

/// What [`remove_for_repair`] did.
#[derive(Debug)]
pub enum RepairStep {
    /// The cache was removed (and the exclusive lock is held until this
    /// process ends, executes itself again, or [`restart`] fails).
    Removed(Removal),
    /// The cache changed since this process checked it (another process
    /// repaired it): nothing removed.
    ChangedMeanwhile,
    /// Another process of this program held the lock for longer than
    /// [`REPAIR_WAIT`] (it is using or compiling the model): nothing removed.
    Busy,
}

/// Remove this executable's model cache for a repair: take the lock
/// exclusively (other processes of this program using the model must finish
/// first), make sure the cache is still the one this process checked, and
/// remove it.
///
/// # Errors
///
/// A description when the lock cannot be had or the removal fails.
pub fn remove_for_repair() -> Result<RepairStep, String> {
    let mut st = state();
    let checked = st.fingerprint;
    st.lock = None;
    let file = open_lock()?;
    match lock_within(&file, true, REPAIR_WAIT) {
        Ok(true) => {}
        Ok(false) => return Ok(RepairStep::Busy),
        Err(e) => return Err(format!("cannot lock: {e}")),
    }
    if checked.is_some() && checked != Some(fingerprint()) {
        st.lock = Some(file);
        return Ok(RepairStep::ChangedMeanwhile);
    }
    let (Some(home), Some(name)) = (std::env::home_dir(), exe_name()) else {
        return Err("no home directory or executable name".to_owned());
    };
    let removal = cache::remove_model_cache(&home, &name).map_err(|e| e.to_string())?;
    st.lock = Some(file);
    Ok(RepairStep::Removed(removal))
}

/// Execute this program again with the same arguments, `removals` in
/// [`ATTEMPT_VAR`] and one more restart in [`RESTART_VAR`]: stop the local
/// engine servers and flush standard output first. Not done once the stop
/// flag ([`refuse_restart_when`]) is set. Returns only on failure, after
/// letting go of the lock (an exclusive one taken for a removal would keep
/// every other process of this program out).
#[must_use]
pub fn restart(removals: u32) -> io::Error {
    let error = exec_again(removals);
    state().lock = None;
    error
}

/// [`restart`] keeping the count of removals made so far (a restart for
/// another reason than a repair: a Vision read whose thread is stuck, see
/// [`super::watch`]).
#[must_use]
pub fn restart_keeping_repairs() -> io::Error {
    restart(env_count(ATTEMPT_VAR))
}

fn exec_again(removals: u32) -> io::Error {
    if stop_flag().get().is_some_and(|s| s.load(Ordering::SeqCst)) {
        return io::Error::other("the program is stopping");
    }
    let restarts = state().restarts.saturating_add(1);
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => return e,
    };
    // No engine server may outlive the process image it belongs to.
    let _ = crate::reader::engine::stop_servers();
    let _ = io::stdout().flush();
    let _ = io::stderr().flush();
    // A stop asked for while the servers stopped is not lost in the exec.
    if stop_flag().get().is_some_and(|s| s.load(Ordering::SeqCst)) {
        return io::Error::other("the program is stopping");
    }
    let mut args = std::env::args_os();
    let mut command = Command::new(exe);
    if let Some(arg0) = args.next() {
        command.arg0(arg0);
    }
    command
        .args(args)
        .env(ATTEMPT_VAR, removals.to_string())
        .env(RESTART_VAR, restarts.to_string())
        .exec()
}

/// The check at the start of a program that can restart itself: on a
/// damaged model remove its cache and restart (at most [`MAX_ATTEMPTS`]
/// removals and [`MAX_RESTARTS`] restarts in a chain), reporting each step
/// on `out`. Returns the sound report, or the failed one when the user chose
/// [`OnDamage::Continue`] (a warning is written).
///
/// # Errors
///
/// [`Damaged`] when the model failed its check (or could not be checked) and
/// the choice is [`OnDamage::Refuse`].
pub fn startup(out: &mut dyn Write) -> Result<Arc<Report>, Damaged> {
    let report = check();
    settle(report, out)
}

/// The daemon's check before a job: if the executable or the cache changed
/// since the last check, check the loaded model again; if that fails, or the
/// model had failed before, restart the process (which loads the changed
/// cache and checks it as [`startup`] does, repairing if needed). Otherwise
/// the last verdict. A job that is let run starts the count of restarts in a
/// row again.
///
/// # Errors
///
/// As [`startup`]; also when the restart fails or would be one too many.
pub fn before_job(out: &mut dyn Write) -> Result<Arc<Report>, Damaged> {
    let result = job_verdict(out);
    if result.is_ok() {
        state().restarts = 0;
    }
    result
}

/// A job ran with a sound model (in the daemon's job worker): the count of
/// restarts in a row starts again, as [`before_job`] does for a job it lets
/// run, so that the daemon's own restarts keep their full budget.
pub fn job_ran() {
    state().restarts = 0;
}

/// The daemon's job worker's check before it reads a job's pages (once the
/// scan is on disk): never restarts the process. The process's check
/// ([`check`], run once; the worker starts it while the scan runs, and this
/// waits for it), made again if the executable or its model cache changed
/// since; a model that is not sound is refused, or used with a warning as
/// chosen ([`OnDamage::Continue`]). A refused job's pages stay in the spool:
/// the worker reports it and ends, and the daemon restarts itself, which
/// repairs the model as [`startup`] does and then finishes the job.
///
/// # Errors
///
/// [`Damaged`] when the model failed its check (or could not be checked) and
/// the choice is [`OnDamage::Refuse`].
pub fn before_pages(out: &mut dyn Write) -> Result<Arc<Report>, Damaged> {
    let mut report = check();
    if report.usable() && changed_since_check() {
        report = recheck();
    }
    if report.usable() {
        state().restarts = 0;
    }
    verdict(
        report,
        "the job's pages wait in the spool; the daemon restarts, repairs the model and then \
         finishes them",
        out,
    )
}

fn job_verdict(out: &mut dyn Write) -> Result<Arc<Report>, Damaged> {
    let last = check();
    if !changed_since_check() {
        return verdict(
            last,
            "the model is unchanged since it failed its check",
            out,
        );
    }
    let newest = if last.usable() {
        let report = recheck();
        if report.usable() {
            return Ok(report);
        }
        report
    } else {
        last
    };
    let restarts = state().restarts;
    if restarts >= MAX_RESTARTS {
        return verdict(
            newest,
            &format!("{restarts} restarts in a row did not bring a sound model"),
            out,
        );
    }
    // The model loaded in this process is damaged or stale; a removal here
    // could hit a cache another process just compiled: a new process loads
    // the cache as it is now and repairs it if it must.
    let _ = writeln!(
        out,
        "vision self-check: the executable or its model cache changed; restarting to load it"
    );
    let e = restart(newest.repairs_before);
    verdict(newest, &format!("restarting failed: {e}"), out)
}

/// Repair a failed check if repairs are left, else apply the choice.
fn settle(report: Arc<Report>, out: &mut dyn Write) -> Result<Arc<Report>, Damaged> {
    if report.usable() {
        if report.repairs_before > 0 {
            let _ = writeln!(
                out,
                "vision self-check: the model passed after {} repair(s)",
                report.repairs_before
            );
        }
        return Ok(report);
    }
    if matches!(report.status, Status::Unavailable(_)) {
        return verdict(report, "removing the model cache would not help", out);
    }
    if report.status == Status::Hung {
        // The check's thread may still be in Vision, compiling or reading
        // the cache: it is not removed under it.
        return verdict(
            report,
            "the model cache was not removed: Vision may still be using it",
            out,
        );
    }
    let done = report.repairs_before;
    if done >= MAX_ATTEMPTS {
        return verdict(
            report,
            &format!("{done} removals and fresh compiles did not help"),
            out,
        );
    }
    let restarts = state().restarts;
    if restarts >= MAX_RESTARTS {
        return verdict(
            report,
            &format!("{restarts} restarts in a row did not bring a sound model"),
            out,
        );
    }
    let cache = report
        .cache_dir
        .as_ref()
        .map_or_else(|| "?".to_owned(), |p| p.display().to_string());
    let _ = writeln!(out, "{}", repair_message(&report.problem(), &cache, done));
    match remove_for_repair() {
        Ok(step) => {
            let (done_now, removals) = match step {
                RepairStep::Removed(cache::Removal::Removed { entries }) => (
                    format!("removed the model cache ({entries} entries)"),
                    done + 1,
                ),
                RepairStep::Removed(cache::Removal::Absent) => {
                    ("the model cache was already gone".to_owned(), done)
                }
                RepairStep::ChangedMeanwhile => (
                    "another process replaced the model cache meanwhile; loading that one"
                        .to_owned(),
                    done,
                ),
                RepairStep::Busy => (
                    format!(
                        "another process of this program held the model for over {} s (using \
                         or compiling it); nothing removed, loading the cache as it is",
                        REPAIR_WAIT.as_secs()
                    ),
                    done,
                ),
            };
            let _ = writeln!(out, "vision self-check: {done_now}; restarting");
            let e = restart(removals);
            verdict(report, &format!("restarting failed: {e}"), out)
        }
        Err(why) => verdict(report, &format!("not removed: {why}"), out),
    }
}

/// The progress message of a repair, after `done` removals and before the
/// removal is tried (its lock may not be had): what failed, what is
/// attempted now, and how long it may take. The longest wait from here is
/// every compile left coming out damaged: one more for each removal left,
/// each at most [`COMPILE_SECONDS`] after a wait of at most [`REPAIR_WAIT`]
/// for the lock. The times are uncontended estimates; a compile that hangs
/// ends the repairs ([`Status::Hung`] is not repaired).
#[must_use]
pub fn repair_message(problem: &str, cache: &str, done: u32) -> String {
    let left = u64::from(MAX_ATTEMPTS.saturating_sub(done));
    let (fast, slow) = COMPILE_SECONDS;
    let minutes = |seconds: u64| seconds.div_ceil(60);
    format!(
        "vision self-check: {problem}. The copy of Apple Vision's text model that macOS \
         compiled for this program is not usable (macOS compiled it wrongly about 2 times in 5 \
         in the measurements); attempting to remove {cache} and restart so that it is compiled \
         again (repair {} of at most {MAX_ATTEMPTS}; the removal waits for other processes of \
         this program to let go of the model). A compile takes {fast} to {slow} s on a machine \
         not busy with other work (an estimate), and most installs need one or two. If every \
         compile left came out damaged, this would take up to about {} min before giving up",
        done + 1,
        minutes(left * (slow + REPAIR_WAIT.as_secs())),
    )
}

/// Refuse, or warn and continue, as chosen. Continuing needs the shared
/// lock (so that no other process removes the cache while this one reads):
/// without it the model is refused all the same.
fn verdict(report: Arc<Report>, why: &str, out: &mut dyn Write) -> Result<Arc<Report>, Damaged> {
    if report.usable() {
        return Ok(report);
    }
    let mut damaged = Damaged {
        report: Arc::clone(&report),
        not_repaired: why.to_owned(),
    };
    let mut st = state();
    if st.on_damage == OnDamage::Continue {
        if hold_shared(&mut st, REPAIR_WAIT) {
            drop(st);
            let _ = writeln!(out, "WARNING: {damaged} Continuing anyway, as asked.");
            return Ok(report);
        }
        damaged.not_repaired = format!(
            "{why}; not read with anyway: the model's lock could not be taken within {} s",
            REPAIR_WAIT.as_secs()
        );
    }
    Err(damaged)
}

/// For tests that need the real Vision: `true` when the model passed its
/// check. Otherwise:
///
/// - Vision cannot run here: with `REQUIRE_VISION=1` the test fails (a
///   verification run must not pass on skipped tests); inside the Claude
///   command sandbox (`SANDBOX_RUNTIME` set) it prints a distinct `SKIPPED:`
///   line naming the test and returns `false`; anywhere else it fails.
/// - The check hung: the test fails, and the cache is left alone (Vision
///   may still be using it).
/// - The model is damaged: the test binary repairs itself as [`startup`]
///   does (one thread removes the binary's own model cache and executes the
///   binary again with the same arguments; the tests that were running are
///   cut off and run again in the new process), at most [`MAX_ATTEMPTS`]
///   removals and [`MAX_RESTARTS`] restarts. After that, or if the repair
///   cannot be made, the test fails with "Vision model cache damaged for
///   this test binary".
///
/// # Panics
///
/// In the failing cases above.
#[must_use]
pub fn vision_for_test() -> bool {
    use std::sync::atomic::AtomicUsize;
    static SKIPPED: AtomicUsize = AtomicUsize::new(0);
    static REMOVED: OnceLock<String> = OnceLock::new();
    let test = std::thread::current()
        .name()
        .unwrap_or("(unnamed)")
        .to_owned();
    let report = check();
    match &report.status {
        Status::Sound => true,
        Status::Unavailable(why) => {
            assert!(
                std::env::var("REQUIRE_VISION").as_deref() != Ok("1"),
                "REQUIRE_VISION=1: {test} needs Apple Vision, which cannot run here ({why})"
            );
            assert!(
                std::env::var_os("SANDBOX_RUNTIME").is_some(),
                "Apple Vision's self-check could not run outside the command sandbox: {why}"
            );
            let n = SKIPPED.fetch_add(1, Ordering::SeqCst) + 1;
            eprintln!(
                "SKIPPED: {test} did not run: Vision is unavailable in this sandbox ({n} skipped so far in this binary)"
            );
            false
        }
        Status::Hung => panic!(
            "Vision did not finish its self-check for this test binary; its model cache was \
             not removed (Vision may still be using it). {}",
            Damaged {
                report: Arc::clone(&report),
                not_repaired: "a hung check is never repaired automatically".to_owned(),
            }
        ),
        Status::Damaged => {
            // One thread repairs: it removes the cache and runs the whole test
            // binary again, as `startup` does for a program (the other tests
            // of this process are cut off and run again in the new one).
            let done = report.repairs_before;
            let removed = REMOVED.get_or_init(|| {
                if done >= MAX_ATTEMPTS {
                    return format!("{done} removals and fresh compiles did not help");
                }
                let restarts = state().restarts;
                if restarts >= MAX_RESTARTS {
                    return format!("{restarts} restarts in a row did not help");
                }
                let (step, removals) = match remove_for_repair() {
                    Ok(RepairStep::Removed(Removal::Removed { .. })) => {
                        ("its model cache was removed".to_owned(), done + 1)
                    }
                    Ok(RepairStep::Removed(Removal::Absent)) => {
                        ("its model cache was already gone".to_owned(), done)
                    }
                    Ok(RepairStep::ChangedMeanwhile) => (
                        "its model cache changed meanwhile and was left alone".to_owned(),
                        done,
                    ),
                    Ok(RepairStep::Busy) => (
                        "another process of this binary held its model cache, which was left \
                         alone"
                            .to_owned(),
                        done,
                    ),
                    Err(why) => return format!("its model cache was not removed ({why})"),
                };
                // Straight to stderr: the test harness's capture would be lost
                // with this process image.
                let _ = writeln!(
                    io::stderr(),
                    "Vision model cache damaged for this test binary ({}); {step}; running \
                     the test binary again (repair {} of {MAX_ATTEMPTS})",
                    report.problem(),
                    done + 1
                );
                let e = restart(removals);
                format!("{step}, but running the test binary again failed ({e})")
            });
            panic!(
                "Vision model cache damaged for this test binary ({removed}; run the tests \
                 again: the next run compiles a fresh model). {}",
                Damaged {
                    report: Arc::clone(&report),
                    not_repaired: "see above".to_owned(),
                }
            );
        }
    }
}

/// A hint from the cache files themselves (Apple's undocumented format; for
/// diagnosis only, never for the verdict): per compiled model bundle, the
/// ANE width variants that are missing or named twice.
#[must_use]
pub fn cache_hint(dir: &Path) -> Vec<String> {
    let mut files = Vec::new();
    find_named(dir, b"H15C.e5", &mut files, 0);
    files.sort();
    let mut hints = Vec::new();
    for file in files {
        let Ok(bytes) = fs::read(&file) else { continue };
        let names = ane_names(&bytes);
        let widths: Vec<u32> = names.iter().filter_map(|n| n.parse().ok()).collect();
        if widths.is_empty() {
            continue;
        }
        let bundle = file
            .strip_prefix(dir)
            .ok()
            .and_then(|p| p.components().nth(1))
            .map_or_else(String::new, |c| {
                c.as_os_str().to_string_lossy().chars().take(8).collect()
            });
        let mut twice: Vec<u32> = widths
            .iter()
            .copied()
            .filter(|w| widths.iter().filter(|x| *x == w).count() > 1)
            .collect();
        twice.sort_unstable();
        twice.dedup();
        let missing: Vec<u32> = [1280, 2560]
            .into_iter()
            .filter(|w| !widths.contains(w) && widths.contains(&(w / 10)))
            .collect();
        if twice.is_empty() && missing.is_empty() {
            hints.push(format!(
                "{bundle}: {} width variants, none repeated",
                widths.len()
            ));
        } else {
            hints.push(format!(
                "{bundle}: width variants missing {missing:?}, named twice {twice:?} \
                 (the damage pattern seen in the measurements)"
            ));
        }
    }
    hints
}

fn find_named(dir: &Path, name: &[u8], out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 8 {
        return;
    }
    let Ok(read) = fs::read_dir(dir) else { return };
    for entry in read.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() {
            find_named(&entry.path(), name, out, depth + 1);
        } else if kind.is_file() && entry.file_name().as_bytes() == name {
            out.push(entry.path());
        }
    }
}

/// The digits after each `main_ane_` in `bytes` that ends a NUL-terminated
/// string.
fn ane_names(bytes: &[u8]) -> Vec<String> {
    const TAG: &[u8] = b"main_ane_";
    let mut names = Vec::new();
    let mut i = 0;
    while let Some(at) = bytes[i..].windows(TAG.len()).position(|w| w == TAG) {
        let start = i + at + TAG.len();
        let digits = bytes[start..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count();
        let end = start + digits;
        if digits > 0 && bytes.get(end) == Some(&0) {
            names.push(String::from_utf8_lossy(&bytes[start..end]).into_owned());
        }
        i = end.max(i + at + 1);
    }
    names
}

#[cfg(test)]
mod tests;
