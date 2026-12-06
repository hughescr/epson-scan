//! ESC/I-2 wire protocol, as described in `DESIGN.md` "ESC/I-2 session".
//!
//! * [`frame`] and [`token`]: the pure codec (no I/O).
//! * [`session`]: the blocking session over any `Read + Write` transport.
//! * [`transcript`]: record a session to a text transcript and replay it.
//! * [`probe`]: the read-only `scand probe` command.

pub mod frame;
pub mod probe;
pub mod session;
pub mod token;
pub mod transcript;

#[cfg(test)]
mod fixtures;
#[cfg(test)]
mod testutil;
