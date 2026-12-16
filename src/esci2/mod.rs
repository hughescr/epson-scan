//! ESC/I-2 wire protocol, as described in `DESIGN.md` "ESC/I-2 session".
//!
//! * [`frame`] and [`token`]: the pure codec (no I/O).
//! * [`session`]: the blocking session over any `Read + Write` transport.
//! * [`feed`]: where the time goes while pages are fed (the `timings:
//!   feeding` line).
//! * [`transcript`]: record a session to a text transcript and replay it.
//! * [`probe`]: the read-only `scand probe` command.

pub mod feed;
pub mod frame;
pub mod probe;
pub mod session;
pub mod token;
pub mod transcript;

// Visible to the whole crate's unit tests (the `scand scan` tests script a
// scanner with the same builders as the session tests).
#[cfg(test)]
pub(crate) mod fixtures;
#[cfg(test)]
pub(crate) mod testutil;
