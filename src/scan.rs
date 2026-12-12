//! `scand scan`: the one-shot body of the future background service. Scan
//! whatever is in the feeder, spool the page sides to disk, drop blank sides,
//! run the page pipeline and publish one PDF. What triggers a scan (network
//! discovery, feeder watching, the settle timer) is not here.
//!
//! * [`acquire`]: the scanning half. A session on any transport, `STAT`,
//!   duplex colour JPEG `PARA`, `TRDT`, `IMG ` polls into a [`Spool`], then
//!   `FIN ` and unlock.
//! * [`job`]: the processing half: blank-side detection ([`crate::blank`]),
//!   the pipeline of `scand process`, publishing with the numbered rename of
//!   [`crate::publish`], and the spool's fate; and the failure rules.
//! * [`outcome`]: the [`JobResult`] a caller gets, in the vocabulary of the
//!   trigger state machine ([`crate::trigger`]): finished or failed, whether
//!   the scanner is still reachable, and the feeder state if known.
//! * [`name`]: the document's name, with the extension point for a
//!   model-generated one.
//! * [`scanner_name`]: the scanner's make and model for the file's metadata,
//!   asked after the scan, in a session of its own, and never at the scan's
//!   cost.
//! * [`cli`]: the command line.
//!
//! [`Spool`]: crate::spool::Spool

pub mod acquire;
pub mod cli;
pub mod job;
pub mod name;
pub mod outcome;
pub mod scanner_name;
#[cfg(test)]
pub(crate) mod testkit;

pub use outcome::JobResult;
