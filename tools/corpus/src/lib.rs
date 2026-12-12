//! Survey of the PDFs under a home folder, from PDF structure only, to pick
//! candidates for a private OCR test corpus: real scans (with their image
//! facts) and software-generated documents (with count features that help
//! separate paperwork from books and slide decks).
//!
//! macOS only: discovery uses Spotlight and `stat` flags (cloud placeholders).

pub mod analyze;
pub mod apply;
pub mod cg;
pub mod curate;
pub mod discover;
pub mod features;
pub mod fetch;
pub mod gallery;
pub mod handwriting;
pub mod images;
pub mod interp;
pub mod kinds;
pub mod lists;
pub mod matrix;
pub mod model;
pub mod names;
pub mod ocr;
pub mod report;
pub mod roles;
pub mod run;
pub mod sample;
pub mod textstats;
pub mod triage;

#[cfg(test)]
mod curate_tests;
#[cfg(test)]
mod fixtures;
#[cfg(test)]
mod hw_tests;
#[cfg(test)]
mod hwfix;
#[cfg(test)]
mod sample_tests;
#[cfg(test)]
mod testpdf;
#[cfg(test)]
mod tests;
