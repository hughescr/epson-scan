//! `scand doctor`: report whether Apple's name model on this Mac is available
//! (see [`crate::namegen::apple`]), run the Vision self-check verbosely and,
//! with `--repair`, repair a damaged model (see [`super::health`]).

use std::ffi::OsString;
use std::io::Write;

use super::cache::{MODEL_CACHE_DIR, aside_leftovers};
use super::health::{self, LOCK_FILE, MAX_ATTEMPTS, PROBES, Status};
use crate::namegen::{self, apple};

pub const USAGE: &str = "usage: scand doctor [--repair]";

/// Exit status of a usage error.
const EXIT_USAGE: u8 = 2;
/// Exit status when Vision cannot run here at all.
const EXIT_UNAVAILABLE: u8 = 1;

/// Run `scand doctor` with the arguments after `doctor`. Returns the exit
/// status: 0 sound, [`health::EXIT_MODEL_DAMAGED`] damaged, 1 Vision cannot
/// run here or did not finish the check (nothing is removed then), 2 usage.
pub fn run(args: &[OsString], out: &mut dyn Write) -> u8 {
    let mut repair = false;
    for arg in args {
        if arg.to_str() == Some("--repair") {
            repair = true;
        } else {
            let _ = writeln!(
                out,
                "scand doctor: unknown argument \"{}\"\n{USAGE}",
                arg.to_string_lossy().escape_debug()
            );
            return EXIT_USAGE;
        }
    }
    // The name model's availability is information, not part of the verdict:
    // an unavailable model leaves the exit status alone (documents get the
    // default name). It is a capability probe: the helper is asked `check`,
    // and no page text is sent.
    apple::report(
        &apple::ProcessBridge::beside_exe(namegen::APPLE_TIMEOUT),
        out,
    );
    // The engines' models, checked cheaply (entries, link targets, sizes):
    // information too, not part of the verdict.
    if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        crate::models::report(std::path::Path::new(&home), false, "", out);
    }
    let cache_dir = describe_paths(out);
    let report = health::check();
    describe_probes(&report, out);
    if let Some(dir) = &cache_dir {
        let hints = health::cache_hint(dir);
        if !hints.is_empty() {
            let _ = writeln!(
                out,
                "cache files (Apple's undocumented format; a hint, not the verdict):"
            );
            for hint in hints {
                let _ = writeln!(out, "  {hint}");
            }
        }
    }
    match report.status {
        Status::Sound => {
            if report.repairs_before > 0 {
                let _ = writeln!(
                    out,
                    "repair: done; the model passed after {} repair(s)",
                    report.repairs_before
                );
            } else {
                let _ = writeln!(out, "repair: nothing to repair");
            }
            0
        }
        Status::Unavailable(_) => EXIT_UNAVAILABLE,
        Status::Hung => {
            // Vision may still be in the check: its cache is not removed
            // under it.
            let _ = writeln!(
                out,
                "repair: not attempted: Vision did not finish its self-check and may still be \
                 using the model cache; remove it by hand while no scand runs, or run \
                 `scand doctor` again later"
            );
            EXIT_UNAVAILABLE
        }
        Status::Damaged => {
            let target = cache_dir.as_ref().map_or_else(
                || format!("~/Library/Caches/<this program>/{MODEL_CACHE_DIR}"),
                |d| d.display().to_string(),
            );
            if !repair {
                let _ = writeln!(
                    out,
                    "repair: `scand doctor --repair` would remove {target} (that directory only; \
                     it waits for other running scand processes to let go of the model), then run \
                     this check again in a new process, which compiles a fresh model; at most \
                     {MAX_ATTEMPTS} times"
                );
                return health::EXIT_MODEL_DAMAGED;
            }
            match health::startup(out) {
                Ok(_) => 0,
                Err(damaged) => {
                    let _ = writeln!(out, "scand doctor: {damaged}");
                    health::EXIT_MODEL_DAMAGED
                }
            }
        }
    }
}

/// The executable, its model cache and its lock file; returns the cache.
fn describe_paths(out: &mut dyn Write) -> Option<std::path::PathBuf> {
    let exe = std::env::current_exe().ok();
    let _ = writeln!(out, "Apple Vision self-check");
    let _ = writeln!(
        out,
        "  executable:  {}",
        exe.as_ref()
            .map_or_else(|| "unknown".to_owned(), |p| p.display().to_string())
    );
    let cache_dir = health::cache_dir();
    match &cache_dir {
        Some(dir) => {
            let _ = writeln!(
                out,
                "  model cache: {} ({})",
                dir.display(),
                if dir.exists() {
                    "present"
                } else {
                    "absent: the check compiles it"
                }
            );
            if let Some(parent) = dir.parent() {
                let _ = writeln!(out, "  lock file:   {}", parent.join(LOCK_FILE).display());
                for name in aside_leftovers(parent) {
                    let _ = writeln!(
                        out,
                        "  left over:   {} (a model cache renamed for removal and not removed; \
                         never removed automatically: delete it by hand)",
                        parent.join(name).display()
                    );
                }
            }
        }
        None => {
            let _ = writeln!(out, "  model cache: unknown (no home directory?)");
        }
    }
    cache_dir
}

/// Each probe's outcome and the verdict.
fn describe_probes(report: &health::Report, out: &mut dyn Write) {
    if report.repairs_before > 0 {
        let _ = writeln!(
            out,
            "  repairs made before this check: {}",
            report.repairs_before
        );
    }
    let _ = writeln!(out, "probes (exact text expected):");
    for (i, probe) in PROBES.iter().enumerate() {
        match report.probes.get(i) {
            Some(r) => {
                let ms = r.elapsed.as_millis();
                if r.passed() {
                    let _ = writeln!(
                        out,
                        "  ok     {:<18} {}  {ms:>6} ms",
                        probe.name, probe.group
                    );
                } else {
                    let read = match &r.reading {
                        Ok(text) => format!("read \"{}\"", text.escape_debug()),
                        Err(e) => format!("error: {e}"),
                    };
                    let _ = writeln!(
                        out,
                        "  WRONG  {:<18} {}  {ms:>6} ms  {read}; expected \"{}\"",
                        probe.name, probe.group, probe.text
                    );
                }
            }
            None => {
                let _ = writeln!(
                    out,
                    "  -      {:<18} {}  (not reached)",
                    probe.name, probe.group
                );
            }
        }
    }
    let verdict = match &report.status {
        Status::Sound => "sound".to_owned(),
        Status::Damaged => "DAMAGED".to_owned(),
        Status::Hung => format!(
            "not checked (Vision did not finish within {} s)",
            health::CHECK_TIMEOUT.as_secs()
        ),
        Status::Unavailable(why) => format!("not checked ({why})"),
    };
    let _ = writeln!(
        out,
        "verdict: {verdict}, in {:.2} s (a first run includes Vision's compile)",
        report.elapsed.as_secs_f64()
    );
}
