//! `panel`: independent full-page readings of the private OCR test pages from
//! nine readers, and how far they agree (see README.md, "Reader panel").
//!
//! - [`manifest`]: the selection's pages.
//! - [`pilot`]: a small spanning set of pages to check the wiring on first.
//! - [`tiles`]: image preparation for the hosted readers (one image, or bands)
//!   and the stitching of band readings.
//! - [`hosted`]: the six hosted readers through the Claude Code CLI.
//! - [`collect`]: the hosted collection (queues, workers, retries, resume).
//! - [`local`]: Apple Vision and the two local engines through scand's
//!   pipeline.
//! - [`store`]: readings and the run log.
//! - [`agree`], [`report`]: the agreement measures and reports.

pub mod agree;
pub mod collect;
pub mod hosted;
pub mod local;
pub mod manifest;
pub mod pilot;
pub mod prompt;
pub mod report;
pub mod store;
pub mod tiles;

#[cfg(test)]
pub(crate) mod testutil {
    use std::path::PathBuf;

    /// A fresh folder for one test, under the system temp folder.
    pub(crate) fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("panel-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }
}
