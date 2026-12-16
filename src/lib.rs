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
//! independently of Vision, whole pages or cropped blocks, are in [`reader`]; the `ImageIO` wrapper
//! that decodes a page and cuts the crops is in [`imageio`]. How each page is
//! brought upright (its file's orientation tag, and a turn that the direction
//! of its text calls for) is in [`orient`]. The end-to-end run from page JPEGs to a corrected
//! searchable PDF, and the `scand process` command, are in [`pipeline`]; the
//! optional stage that adds words Vision missed (`--recover-missed`) is in
//! [`missed`], and the rule that removes the words that are the other side of
//! the sheet showing through the paper (`--bleed-through`) is in [`bleed`].
//! How each page's picture is stored in the PDF (layered, re-encoded or the
//! scanner's JPEG as received, with the fidelity guard) is in [`pageimage`]. How
//! output files are staged and published without replacing anything is in
//! [`publish`]. The step that asks a larger hosted model to settle the words
//! the readers disputed is in [`tiebreak`]. The model-written document name,
//! title and source (`--name-model`, Apple's model on this Mac by default), is
//! in [`namegen`]. The one-shot `scand scan` command
//! (scan the feeder, spool the sides, drop blank ones, process and publish one
//! PDF) is in [`scan`]; its job spool is in [`spool`] and its blank-side rule
//! in [`blank`]. The background service that ties these together, `scand
//! daemon`, is in [`daemon`]: it finds the scanner ([`discover`]), watches its
//! feeder ([`escl`]), drives the trigger state machine and runs the scan job,
//! finishes jobs left in the spool at start-up, and tells the owner
//! ([`notify`]); its settings are in [`config`] and its login job in
//! [`agent`]. Everything ships as one application bundle, `Scand.app`
//! ([`bundle`]), which `scand install` makes and puts in `/Applications`
//! ([`install`]); the service uninstalls itself when that bundle is put in
//! the Trash or deleted ([`selfwatch`]). What the job worker observes of a
//! job's progress, and the supervisor that shows it in the menu bar through
//! the `scand-progress` helper, are in [`progress`].

// Tests assert emptiness with `assert!(x.is_empty())`; comparing against an
// empty literal of the right type adds noise, not information.
#![cfg_attr(test, allow(clippy::assert_is_empty))]

pub mod agent;
pub mod blank;
pub mod bleed;
pub mod bundle;
pub(crate) mod child_fds;
pub mod config;
pub mod correct;
pub mod daemon;
pub mod discover;
pub mod esci2;
pub mod escl;
pub mod filemeta;
pub mod folds;
pub mod fsguard;
pub mod geometry;
pub mod imageio;
pub mod install;
pub mod layout;
pub mod missed;
pub mod models;
pub mod namegen;
pub mod notify;
pub mod orient;
pub mod pageimage;
pub mod pdf;
pub mod pipeline;
pub mod procinfo;
pub mod progress;
pub mod publish;
pub mod reader;
pub mod scan;
pub mod selfwatch;
pub mod sheetblank;
pub mod showthrough;
pub mod spool;
#[cfg(test)]
pub(crate) mod testdir;
pub mod tiebreak;
pub mod trigger;
pub mod vision;
