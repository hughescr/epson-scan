//! Builds `scand-apple-name`, the helper that lets `scand` ask Apple's
//! language model on this Mac for a document name (`bridge/apple-name`, see
//! `src/namegen/apple.rs`).
//!
//! The helper is Swift (the Foundation Models framework has no Objective-C
//! interface), so it is compiled here with `swiftc` and placed next to the
//! executables of the active profile (`target/<profile>/scand-apple-name`,
//! beside `target/<profile>/scand`): `scand` runs it only from the directory
//! of its own executable, so a `cargo build`, `cargo run` or `cargo test`
//! binary finds it there, and an installed `scand` needs a copy of it beside
//! it (README, "Install as a `LaunchAgent`"). Nothing is embedded in
//! `scand`.
//!
//! The helper needs the macOS 27 SDK (Xcode 27 or its Command Line Tools):
//! it reads `LanguageModelError`, which older SDKs do not have. It still runs
//! on macOS 26.4 and later (its deployment target).
//!
//! Building `scand` never fails because of the helper: if this is not a macOS
//! build, if `SCAND_SKIP_APPLE_BRIDGE=1`, if there is no `swiftc`, if the SDK
//! is older than 27, or if the Swift compilation fails, no helper is placed
//! (an old one there is removed), a cargo warning says why (except for the
//! deliberate skip), and `scand` reports the `apple` name model as
//! unavailable when it runs, with the reason this build recorded in
//! `SCAND_APPLE_BRIDGE` (`built`, `skipped`, `unsupported` or `failed`).
//!
//! The helper is rebuilt when its source, this file, `SWIFTC`,
//! `DEVELOPER_DIR`, `SDKROOT` or `SCAND_SKIP_APPLE_BRIDGE` change. A helper
//! deleted by hand from `target/<profile>/` comes back with the next change
//! to one of those (`touch bridge/apple-name/main.swift`).

use std::env;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The oldest macOS the helper runs on: the first that has token counting
/// in the Foundation Models framework.
const DEPLOYMENT_TARGET: &str = "26.4";

/// The oldest SDK the helper compiles with: the first with
/// `LanguageModelError`.
const MIN_SDK_MAJOR: u32 = 27;

/// The helper's file name, beside `scand`.
const HELPER: &str = "scand-apple-name";

/// Why no helper was built.
enum NotBuilt {
    /// `SCAND_SKIP_APPLE_BRIDGE=1`: on purpose, no warning.
    Skipped,
    /// Not a macOS target, or an architecture the helper is not built for.
    Unsupported(String),
    /// Tried and failed.
    Failed(String),
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=bridge/apple-name/main.swift");
    for var in [
        "SCAND_SKIP_APPLE_BRIDGE",
        "SWIFTC",
        "DEVELOPER_DIR",
        "SDKROOT",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    // OUT_DIR is <target>/<profile>/build/scand-<hash>/out: the executables
    // of the profile are three levels up.
    let profile_dir = out_dir.ancestors().nth(3).map(Path::to_path_buf);
    let placed = profile_dir.as_ref().map(|dir| dir.join(HELPER));
    let state = match build(&out_dir).and_then(|compiled| match &placed {
        Some(placed) => place(&compiled, placed).map_err(NotBuilt::Failed),
        None => Err(NotBuilt::Failed(
            "the profile's output directory is not known".to_owned(),
        )),
    }) {
        Ok(()) => "built",
        Err(why) => {
            // No stale helper of an earlier build stays beside the new scand.
            if let Some(placed) = &placed {
                let _ = fs::remove_file(placed);
            }
            match why {
                NotBuilt::Skipped => "skipped",
                NotBuilt::Unsupported(why) => {
                    println!(
                        "cargo:warning=the Apple name model helper was not built ({why}); `--name-model apple` will report itself unavailable"
                    );
                    "unsupported"
                }
                NotBuilt::Failed(why) => {
                    println!(
                        "cargo:warning=the Apple name model helper was not built ({why}); it needs swiftc and the macOS {MIN_SDK_MAJOR} SDK (Xcode {MIN_SDK_MAJOR} or its Command Line Tools); `--name-model apple` will report itself unavailable"
                    );
                    "failed"
                }
            }
        }
    };
    println!("cargo:rustc-env=SCAND_APPLE_BRIDGE={state}");
}

/// Compile the helper into `out_dir` and return its path.
fn build(out_dir: &Path) -> Result<PathBuf, NotBuilt> {
    if env::var("SCAND_SKIP_APPLE_BRIDGE").as_deref() == Ok("1") {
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
    if major < MIN_SDK_MAJOR {
        return Err(NotBuilt::Failed(format!(
            "the macOS SDK is {sdk}, older than {MIN_SDK_MAJOR}"
        )));
    }
    let cache = out_dir.join("swift-module-cache");
    fs::create_dir_all(&cache)
        .map_err(|e| NotBuilt::Failed(format!("cannot make {}: {e}", cache.display())))?;
    let helper = out_dir.join(HELPER);
    let _ = fs::remove_file(&helper);
    let source = Path::new("bridge/apple-name/main.swift");
    let args = [
        "-O".to_owned(),
        "-target".to_owned(),
        format!("{arch}-apple-macos{DEPLOYMENT_TARGET}"),
        "-module-cache-path".to_owned(),
        cache.display().to_string(),
        "-o".to_owned(),
        helper.display().to_string(),
        source.display().to_string(),
    ];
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

/// Copy `compiled` to `placed` (mode 0755) through a temporary file in the
/// same directory and a rename, so a running test never sees half a file.
fn place(compiled: &Path, placed: &Path) -> Result<(), String> {
    let dir = placed
        .parent()
        .ok_or_else(|| format!("{} has no directory", placed.display()))?;
    fs::create_dir_all(dir).map_err(|e| format!("cannot make {}: {e}", dir.display()))?;
    let temporary = dir.join(format!(".{HELPER}.{}", std::process::id()));
    let _ = fs::remove_file(&temporary);
    fs::copy(compiled, &temporary)
        .and_then(|_| fs::set_permissions(&temporary, fs::Permissions::from_mode(0o755)))
        .and_then(|()| fs::rename(&temporary, placed))
        .map_err(|e| {
            let _ = fs::remove_file(&temporary);
            format!("cannot place it at {}: {e}", placed.display())
        })
}
