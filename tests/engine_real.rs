//! The engine readers as `scand` builds them, with every option at its
//! default except the directory of the server programs, against the real
//! servers and models: `engine/paddle` and `engine/ovis` built in release
//! mode, and the models in their default directories, scand's model folder
//! (`~/Library/Application Support/scand/models`, provisioned by
//! `./install.sh`).
//!
//! The image is the synthetic test page of `tests/fixtures/vision`.
//!
//! Metal does not run inside the Claude command sandbox, so with
//! `SANDBOX_RUNTIME` set the test prints a distinct `SKIPPED:` line and
//! returns. `ENGINE_SKIP_GPU_TESTS=1` skips it the same way on purpose (a
//! machine without the models). Otherwise a missing server program or model
//! fails the test and says what to build or fetch.

use std::fs;
use std::os::unix::fs::{DirBuilderExt, symlink};
use std::path::{Path, PathBuf};
use std::time::Instant;

use scand::reader::engine::{EngineKind, EngineOptions, stop_servers};
use scand::reader::{BatchItem, PageHint, SpecOptions, parse_spec_with_engines};

/// Why the test does not run here, if it does not.
fn skip_reason() -> Option<&'static str> {
    if std::env::var_os("SANDBOX_RUNTIME").is_some() {
        Some("Metal does not run in this sandbox")
    } else if std::env::var_os("ENGINE_SKIP_GPU_TESTS").is_some_and(|v| v == "1") {
        Some("ENGINE_SKIP_GPU_TESTS=1")
    } else {
        None
    }
}

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// A directory holding links to both release servers, owner-only.
fn engine_dir() -> PathBuf {
    let dir =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("engine-real-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
    for kind in [EngineKind::Paddle, EngineKind::Ovis] {
        let crate_dir = match kind {
            EngineKind::Paddle => "paddle",
            EngineKind::Ovis => "ovis",
        };
        let built = repo()
            .join("engine")
            .join(crate_dir)
            .join("target/release")
            .join(kind.program());
        assert!(
            built.is_file(),
            "{} is missing: build it with `cargo build --release` in engine/{crate_dir} \
             (or set ENGINE_SKIP_GPU_TESTS=1 to skip this test)",
            built.display()
        );
        symlink(&built, dir.join(kind.program())).unwrap();
    }
    dir
}

#[test]
fn the_default_engine_readers_read_a_page_with_the_real_servers() {
    if let Some(why) = skip_reason() {
        eprintln!(
            "SKIPPED: the_default_engine_readers_read_a_page_with_the_real_servers did not run: {why}"
        );
        return;
    }
    let engines = EngineOptions {
        dir: Some(engine_dir()),
        ..EngineOptions::default()
    };
    let options = SpecOptions {
        timeout: std::time::Duration::from_secs(300),
        allow_remote: false,
    };
    let page = fs::read(repo().join("tests/fixtures/vision/upright.jpg")).unwrap();
    // The readers are kept so that their servers stay up until the stop.
    let mut readers = Vec::new();
    for spec in ["engine:paddle", "engine:ovis"] {
        // The default model directory; a missing model names its path.
        let reader = parse_spec_with_engines(spec, &options, &engines)
            .unwrap_or_else(|e| {
                panic!("{spec}: {e} (or set ENGINE_SKIP_GPU_TESTS=1 to skip this test)")
            })
            .build();
        assert!(reader.batch_limit().is_some(), "{spec} reads in batches");
        let item = BatchItem {
            image: &page,
            media_type: "image/jpeg",
            dpi: 300.0,
            hint: None,
        };
        // The second with a hint, as the pipeline gives an `engine:ovis`
        // that wants hints (the other reader ignores it).
        let hint = PageHint::new();
        hint.set("Invoice 42 Total due".to_owned());
        let hinted = BatchItem {
            hint: Some(&hint),
            ..item
        };
        let started = Instant::now();
        // Two items in one batch: one request, one reply of two.
        let results = reader.read_batch(&[item, hinted]);
        assert_eq!(results.len(), 2, "{spec}");
        for result in results {
            let text = result.unwrap_or_else(|e| panic!("{spec}: {e}"));
            // Only what was found is printed, never the text.
            assert!(
                text.contains("Invoice") && text.contains("42"),
                "{spec}: the page's words were not read ({} characters)",
                text.chars().count()
            );
        }
        eprintln!("{spec}: 2 items in {:.1?}", started.elapsed());
        readers.push(reader);
    }
    // Both servers are still running, for the next document, until the
    // program's stop kills them; a read after it starts none.
    assert_eq!(stop_servers(), 2);
    let after = readers[0].read_batch(&[BatchItem {
        image: &page,
        media_type: "image/jpeg",
        dpi: 300.0,
        hint: None,
    }]);
    assert!(after[0].is_err(), "no server starts after the stop");
}
