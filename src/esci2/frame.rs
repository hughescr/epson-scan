//! Frame layer (`DESIGN.md` "ESC/I-2 session", steps 2 to 4).
//!
//! Will hold the 12-byte `IS` frame header (type, header length `0x000c`,
//! payload size) and the 8-byte passthrough data header (payload length,
//! expected reply length). All integers are big-endian.
