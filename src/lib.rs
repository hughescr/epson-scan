//! `scand`: a macOS background program that scans from an Epson ES-C320W
//! document feeder and writes searchable PDFs. This library holds the
//! testable pieces: the pure trigger state machine, the ESC/I-2 wire
//! protocol codec, and the streaming PDF writer. The binary wires them to the
//! network, the OCR pipeline, and the filesystem. See `DESIGN.md` for the full
//! design. The pure text-correction core that merges model readings into
//! Vision's words is in [`correct`]. Apple Vision text recognition (macOS
//! only) is in [`vision`]. The pure grouping of a page's lines into blocks in
//! reading order, for the PDF text layer and for cutting correction regions,
//! is in [`layout`]. The language-model readers that transcribe a page image
//! blind, whole pages or cropped blocks, are in [`reader`]; the `ImageIO` wrapper
//! that decodes a page and cuts the crops is in [`imageio`]. The end-to-end run from page JPEGs to a corrected
//! searchable PDF, and the `scand process` command, are in [`pipeline`]. How
//! output files are staged and published without replacing anything is in
//! [`publish`]. The step that asks a larger hosted model to settle the words
//! the readers disputed is in [`tiebreak`]. The one-shot `scand scan` command
//! (scan the feeder, spool the sides, drop blank ones, process and publish one
//! PDF) is in [`scan`]; its job spool is in [`spool`] and its blank-side rule
//! in [`blank`].

pub mod blank;
pub mod correct;
pub mod esci2;
pub mod imageio;
pub mod layout;
pub mod pdf;
pub mod pipeline;
pub mod publish;
pub mod reader;
pub mod scan;
pub mod spool;
#[cfg(test)]
pub(crate) mod testdir;
pub mod tiebreak;
pub mod trigger;
pub mod vision;
