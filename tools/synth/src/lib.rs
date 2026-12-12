//! Synthetic OCR test set: clean pages with exact ground truth, plus
//! degraded variants that imitate a sheet-fed contact-image-sensor scanner
//! and the documents people feed it.
//!
//! Every variant is `(clean page, ordered stages with parameters, seed)`; the
//! manifest written next to each image records exactly that, so a reading
//! error can be traced to a defect and the variant rebuilt bit for bit.
//!
//! Layout of the crate:
//! - [`page`]: clean pages (PNG, truth lines, line boxes). The stress family is drawn by
//!   `pages/render.zsh`; [`docs`] draws the realistic family (documents with consistent arithmetic,
//!   plus trap twins described by [`trap`]).
//! - [`stage`], [`params`]: stage kinds, severities, parameter ranges, drawn specs.
//! - [`apply`]: runs a spec on an image; [`stages`] holds the stage bodies.
//! - [`plan`]: the set design (single-defect and realistic-mix variants, plus the orientation family).
//! - [`orient`], [`stages::orient`]: turned pages, one block turned in place, EXIF Orientation tags.
//! - [`everyday`]: the committed selection of about 360 variants for routine checks.
//! - [`set`]: renders a planned set to disk and replays a manifest.
//! - [`jpeg`], [`output`]: file encoding (always JPEG). [`score`], [`markup`], [`score_set`], [`report`]: the
//!   reading scorer, the markup it strips, reading a set against reading directories, and the tables.
//! - [`check`]: sanity checks of the clean pages.

// Pixel buffers are interleaved RGB walked three floats at a time and indexed by
// several parallel row or column tables; the slice-window and index forms read
// better here than `as_chunks` and enumerate chains.
#![allow(clippy::chunks_exact_to_as_chunks, clippy::needless_range_loop)]

pub mod apply;
pub mod check;
pub mod docs;
pub mod draw;
pub mod duplex;
pub mod everyday;
pub mod image;
pub mod jpeg;
pub mod markup;
pub mod orient;
pub mod output;
pub mod page;
pub mod params;
pub mod plan;
pub mod report;
pub mod rng;
pub mod score;
pub mod score_set;
pub mod set;
pub mod stage;
pub mod stages;
pub mod trap;
