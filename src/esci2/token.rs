//! Command layer (`DESIGN.md` "ESC/I-2 session", step 5).
//!
//! Will hold the command heads (four letters, `x`, seven hex digits of
//! payload length) and the parser for `#`-tokens (three-letter name, then a
//! value in `d`, `i`, or `x` number form).
