//! Survey of the PDFs under a home folder, from PDF structure only, to pick
//! candidates for a private OCR test corpus: real scans (with their image
//! facts) and software-generated documents (with count features that help
//! separate paperwork from books and slide decks).
//!
//! macOS only: discovery uses Spotlight and `stat` flags (cloud placeholders).

pub mod analyze;
pub mod discover;
pub mod fetch;
pub mod images;
pub mod interp;
pub mod matrix;
pub mod model;
pub mod names;
pub mod report;
pub mod run;
pub mod textstats;

#[cfg(test)]
mod testpdf;
#[cfg(test)]
mod tests;
