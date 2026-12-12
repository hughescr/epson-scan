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
//! - [`upright`], [`geometry`]: the orientation of each page, upright copies
//!   of turned pages, and Vision's word boxes.
//! - [`reading`], [`consensus`], [`reference`]: the reference text per page
//!   with a confidence class per token; [`rows`]: Vision's and
//!   PaddleOCR-VL's readings rebuilt into geometric rows; [`hand`]:
//!   handwriting labels.
//! - [`review`]: the local review page and the rulings it exports;
//!   [`score`]: any reading scored against the reference; [`orderfree`]: the
//!   same readings counted as a multiset per page, whatever their order;
//!   [`diag`]: where scand's correction loses the gain its readers hold, as
//!   counts.
//! - [`paired`]: token-by-token changes between a base run and other runs of
//!   the same pages, replacements included; [`glyph`]: each page's print size
//!   as `--ovis-glyph-px` measures it; [`periodic`]: where `engine:ovis`'s
//!   runaway guard would end each reading at other spans; [`detect`]: other
//!   runaway rules (tail repeat, hybrid) replayed on the same token ids, with
//!   their false positives and the safety margin of the healthy readings;
//!   [`draft`]: lookup-drafted speculative decoding (Vision's words, Ovis's
//!   own output) simulated on the same token ids, with its projected speed-up.
//!
//! Licence: GPL-3.0-or-later, because it links `engine/lookup-draft`, whose
//! BPE merge loop is adapted from erisinky (https://github.com/Eriskii/erisinky,
//! GPL-3.0-or-later). `scand` does not link this crate.

pub mod agree;
pub mod collect;
pub mod consensus;
pub mod detect;
pub mod diag;
pub mod digits;
pub mod draft;
pub mod geometry;
pub mod glyph;
pub mod hand;
pub mod hash;
pub mod hosted;
pub mod local;
pub mod manifest;
pub mod orderfree;
pub mod paired;
pub mod periodic;
pub mod pilot;
pub mod prompt;
pub mod reading;
pub mod reference;
pub mod report;
pub mod review;
pub mod rows;
pub mod score;
pub mod store;
pub mod tiles;
pub mod upright;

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
