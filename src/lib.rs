//! `scand`: a macOS background program that scans from an Epson ES-C320W
//! document feeder and writes searchable PDFs. This library holds the
//! testable pieces: the pure trigger state machine and the ESC/I-2 wire
//! protocol codec. The binary wires them to the network, the OCR pipeline,
//! and the filesystem. See `DESIGN.md` for the full design.

pub mod esci2;
pub mod trigger;
