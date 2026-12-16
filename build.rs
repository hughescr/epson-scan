//! Builds the Swift programs of `scand`, each as a unit of its own
//! (its own source, checks, deployment target and state), places each next
//! to the executables of the active profile (`target/<profile>/<program>`,
//! beside `target/<profile>/scand`). `scand`
//! runs a helper only from a fixed place relative to its own executable, so
//! a `cargo build`, `cargo run` or `cargo test` binary finds it there.
//! Nothing is embedded in `scand`.
//!
//! * `scand-apple-name` (`bridge/apple-name`, see `src/namegen/apple.rs`)
//!   lets `scand` ask Apple's language model on this Mac for a document
//!   name. The Foundation Models framework has no Objective-C interface,
//!   hence Swift. It needs the macOS 27 SDK (Xcode 27 or its Command Line
//!   Tools): it reads `LanguageModelError`, which older SDKs do not have. It
//!   still runs on macOS 26.4 and later (its deployment target).
//! * `scand-progress` (`bridge/scand-progress`, see
//!   `src/progress/display.rs`) shows a job's progress in the menu bar
//!   (`AppKit` and SF Symbols, hence Swift). It needs the macOS 15 SDK (Xcode
//!   16 or later; the continuous symbol bounce) and runs on macOS 14 and
//!   later (its deployment target; the bounce only from macOS 15). Here it
//!   is placed as a plain executable, which the worker of a development
//!   build finds beside itself.
//!
//! Building `scand` never fails because of a Swift program: if this is not a
//! macOS build, if the program's skip variable is `1`
//! (`SCAND_SKIP_APPLE_BRIDGE`, `SCAND_SKIP_PROGRESS_HELPER`), if there is no `swiftc`, if the SDK is older than the
//! program needs, or if the Swift compilation fails, that program is not
//! placed (an old one there is removed), a cargo warning says why (except
//! for the deliberate skip), the others are built all the same, and the
//! reason this build recorded is in the program's state variable
//! (`SCAND_APPLE_BRIDGE`, `SCAND_PROGRESS_HELPER`: `built`,
//! `skipped`, `unsupported` or `failed`). Without its name helper `scand`
//! reports the `apple` name model as unavailable; without its progress
//! helper it scans with no menu bar item.
//!
//! A program is rebuilt when its source, this file, `SWIFTC`,
//! `DEVELOPER_DIR`, `SDKROOT` or a skip variable change. A program deleted
//! by hand from `target/<profile>/` comes back with the next change to one
//! of those (`touch bridge/apple-name/main.swift`).

use std::env;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

/// One helper program and what its build needs.
struct Unit {
    /// Its file name, beside `scand`.
    helper: &'static str,
    /// Its one source file.
    source: &'static str,
    /// The oldest macOS it runs on.
    deployment_target: &'static str,
    /// The oldest SDK it compiles with, and the first Xcode with that SDK.
    min_sdk_major: u32,
    min_xcode: u32,
    /// `1`: not built, on purpose.
    skip_var: &'static str,
    /// Where the build's state goes (`rustc-env`).
    state_var: &'static str,
    /// Extra `swiftc` arguments.
    extra_args: &'static [&'static str],
    /// What the warning says the helper is, and what its absence means.
    what: &'static str,
    consequence: &'static str,
}

/// `scand-apple-name`: the oldest macOS with token counting in the
/// Foundation Models framework; the first SDK with `LanguageModelError`.
const APPLE_NAME: Unit = Unit {
    helper: "scand-apple-name",
    source: "bridge/apple-name/main.swift",
    deployment_target: "26.4",
    min_sdk_major: 27,
    min_xcode: 27,
    skip_var: "SCAND_SKIP_APPLE_BRIDGE",
    state_var: "SCAND_APPLE_BRIDGE",
    extra_args: &[],
    what: "the Apple name model helper",
    consequence: "`--name-model apple` will report itself unavailable",
};

/// `scand-progress`: macOS 14 has symbol effects on image views; the macOS
/// 15 SDK has the continuous repeat of the bounce, used only on macOS 15
/// and later.
const PROGRESS: Unit = Unit {
    helper: "scand-progress",
    source: "bridge/scand-progress/main.swift",
    deployment_target: "14.0",
    min_sdk_major: 15,
    min_xcode: 16,
    skip_var: "SCAND_SKIP_PROGRESS_HELPER",
    state_var: "SCAND_PROGRESS_HELPER",
    extra_args: &["-swift-version", "5"],
    what: "the menu bar progress helper",
    consequence: "scans will show no menu bar item",
};

/// Why a helper was not built.
enum NotBuilt {
    /// Its skip variable is `1`: on purpose, no warning.
    Skipped,
    /// Not a macOS target, or an architecture the helper is not built for.
    Unsupported(String),
    /// Tried and failed.
    Failed(String),
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    for unit in [&APPLE_NAME, &PROGRESS] {
        println!("cargo:rerun-if-changed={}", unit.source);
        println!("cargo:rerun-if-env-changed={}", unit.skip_var);
    }
    for var in ["SWIFTC", "DEVELOPER_DIR", "SDKROOT"] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    // OUT_DIR is <target>/<profile>/build/scand-<hash>/out: the executables
    // of the profile are three levels up.
    let profile_dir = out_dir.ancestors().nth(3).map(Path::to_path_buf);
    for unit in [&APPLE_NAME, &PROGRESS] {
        let state = build_unit(unit, &out_dir, profile_dir.as_deref());
        println!("cargo:rustc-env={}={state}", unit.state_var);
    }
}

/// Build and place `unit`; its state (`built`, `skipped`, `unsupported` or
/// `failed`), with a warning for every failure but a skip.
fn build_unit(unit: &Unit, out_dir: &Path, profile_dir: Option<&Path>) -> &'static str {
    let placed = profile_dir.map(|dir| dir.join(unit.helper));
    let built = build(unit, out_dir).and_then(|compiled| match &placed {
        Some(placed) => place(unit.helper, &compiled, placed, 0o755).map_err(NotBuilt::Failed),
        None => Err(NotBuilt::Failed(
            "the profile's output directory is not known".to_owned(),
        )),
    });
    let Err(why) = built else {
        return "built";
    };
    // No stale helper of an earlier build stays beside the new scand.
    if let Some(placed) = &placed {
        let _ = fs::remove_file(placed);
    }
    match why {
        NotBuilt::Skipped => "skipped",
        NotBuilt::Unsupported(why) => {
            println!(
                "cargo:warning={} was not built ({why}); {}",
                unit.what, unit.consequence
            );
            "unsupported"
        }
        NotBuilt::Failed(why) => {
            println!(
                "cargo:warning={} was not built ({why}); it needs swiftc and the macOS {} SDK (Xcode {} or its Command Line Tools); {}",
                unit.what, unit.min_sdk_major, unit.min_xcode, unit.consequence
            );
            "failed"
        }
    }
}

/// Compile `unit` into `out_dir` and return its path.
fn build(unit: &Unit, out_dir: &Path) -> Result<PathBuf, NotBuilt> {
    if env::var(unit.skip_var).as_deref() == Ok("1") {
        return Err(NotBuilt::Skipped);
    }
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return Err(NotBuilt::Unsupported("not a macOS build".to_owned()));
    }
    let arch = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("aarch64") => "arm64",
        Ok("x86_64") => "x86_64",
        Ok(other) => return Err(NotBuilt::Unsupported(format!("architecture {other}"))),
        Err(_) => return Err(NotBuilt::Unsupported("no target architecture".to_owned())),
    };
    let sdk = sdk_version()?;
    let major: u32 = sdk
        .split('.')
        .next()
        .and_then(|m| m.parse().ok())
        .ok_or_else(|| NotBuilt::Failed(format!("the SDK version {sdk:?} cannot be read")))?;
    if major < unit.min_sdk_major {
        return Err(NotBuilt::Failed(format!(
            "the macOS SDK is {sdk}, older than {}",
            unit.min_sdk_major
        )));
    }
    let cache = out_dir.join("swift-module-cache");
    fs::create_dir_all(&cache)
        .map_err(|e| NotBuilt::Failed(format!("cannot make {}: {e}", cache.display())))?;
    let helper = out_dir.join(unit.helper);
    let _ = fs::remove_file(&helper);
    let mut args = vec![
        "-O".to_owned(),
        "-target".to_owned(),
        format!("{arch}-apple-macos{}", unit.deployment_target),
    ];
    args.extend(unit.extra_args.iter().map(|&arg| arg.to_owned()));
    args.extend([
        "-module-cache-path".to_owned(),
        cache.display().to_string(),
        "-o".to_owned(),
        helper.display().to_string(),
        unit.source.to_owned(),
    ]);
    let compilers: Vec<(String, Vec<&str>)> = match env::var("SWIFTC") {
        Ok(path) => vec![(path, vec![])],
        Err(_) => vec![
            ("swiftc".to_owned(), vec![]),
            ("xcrun".to_owned(), vec!["swiftc"]),
        ],
    };
    let mut last = "no Swift compiler found".to_owned();
    for (program, lead) in compilers {
        let output = match Command::new(&program)
            .args(&lead)
            .args(&args)
            .env("CLANG_MODULE_CACHE_PATH", &cache)
            .output()
        {
            Ok(output) => output,
            Err(e) => {
                last = format!("{program}: {e}");
                continue;
            }
        };
        if output.status.success() && helper.is_file() {
            return Ok(helper);
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        let first: Vec<&str> = stderr
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with("xcrun: error: couldn't create cache file"))
            .take(3)
            .collect();
        last = format!("{program} failed: {}", first.join(" | "));
    }
    Err(NotBuilt::Failed(last))
}

/// The macOS SDK's version, as `xcrun` reports it (it honours `SDKROOT` and
/// `DEVELOPER_DIR`).
fn sdk_version() -> Result<String, NotBuilt> {
    let output = Command::new("xcrun")
        .args(["--sdk", "macosx", "--show-sdk-version"])
        .output()
        .map_err(|e| NotBuilt::Failed(format!("xcrun: {e}")))?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if !output.status.success() || text.is_empty() {
        return Err(NotBuilt::Failed(
            "xcrun cannot find the macOS SDK".to_owned(),
        ));
    }
    Ok(text)
}

/// Copy `compiled` to `placed` (with `mode`) through a temporary file in the
/// same directory and a rename, so a running test never sees half a file.
fn place(helper: &str, compiled: &Path, placed: &Path, mode: u32) -> Result<(), String> {
    let dir = placed
        .parent()
        .ok_or_else(|| format!("{} has no directory", placed.display()))?;
    fs::create_dir_all(dir).map_err(|e| format!("cannot make {}: {e}", dir.display()))?;
    let temporary = dir.join(format!(".{helper}.{}", std::process::id()));
    let _ = fs::remove_file(&temporary);
    fs::copy(compiled, &temporary)
        .and_then(|_| fs::set_permissions(&temporary, fs::Permissions::from_mode(mode)))
        .and_then(|()| fs::rename(&temporary, placed))
        .map_err(|e| {
            let _ = fs::remove_file(&temporary);
            format!("cannot place it at {}: {e}", placed.display())
        })
}
