//! The scanning half of `scand scan`: open a session on a connected
//! transport, scan the feeder duplex, colour, JPEG into a [`Spool`], and
//! release the scanner. Nothing here knows about sockets, OCR or PDFs.
//!
//! # Scan parameters
//!
//! `PARA` is built by the codec ([`build_para`](crate::esci2::token::build_para))
//! from [`scan_params`], which follows `DESIGN.md` "ESC/I-2 session", step 6:
//! feeder, duplex, skew correction and crop; 24-bit colour; the scanner's own
//! JPEG at [`JPEG_QUALITY`]; the given resolution for both axes; 1 MiB
//! blocks; an 8.5 x 14 in acquisition area.
//!
//! # The scanner's name
//!
//! The scan session never sends `INFO`: nothing in it can fail or wait for
//! the sake of the file's `kMDItemWhereFroms`. The make and model are asked
//! for only after this module has returned and the scanner is released, in a
//! separate short session ([`super::scanner_name`]).
//!
//! # Status
//!
//! The design asks for a status check before the scan. The session's `scan`
//! begins with `STAT` and refuses to start on any device error, so that is
//! the one status check (a second `STAT` would only repeat it): a paper-empty
//! error before any page started is [`ScanEnd::EmptyFeeder`], and nothing
//! (`PARA`, `TRDT`, `IMG `) is sent.
//!
//! # The scanner is always released
//!
//! The session guarantees `FIN ` and unlock on every path once its lock
//! request was written (see `crate::esci2::session`); this module adds only
//! the paths the session cannot see. After a successful scan it calls
//! `Session::close` itself (and reports a failure of that as a warning: the
//! pages are safe). A scan the scanner cancelled is answered with `CAN `
//! first (the session does that); a `CAN ` that failed is a warning, by
//! category, and the release goes on. It never leaks the session: every exit drops it, and a
//! dropped open session sends `FIN ` and unlock too. A refused lock sends
//! nothing more, because the scanner then holds nothing of ours.

use std::io::{Read, Write};

use super::outcome::{Failure, Link, ScanEnd, ScannerStatus};
use crate::esci2::feed::FeedStats;
use crate::esci2::session::{ScanLimits, Session};
use crate::esci2::token::{ImageFormat, ParaParams};
use crate::progress::{SheetWatch, Tracker};
use crate::spool::{Phase, Spool};
use crate::trigger::Feeder;

/// The scanner JPEG quality. `DESIGN.md` measured native JPEG at q95 (about
/// 4.1 MB a side at 300 dpi, ~1.8 s a side) and lists the quality for the
/// kept image as an open question (q50 to 75 candidates, not yet measured),
/// so the measured, working setting is used.
pub const JPEG_QUALITY: u16 = 95;

/// The feeder resolutions the scanner lists for the ADF (`CAPA`
/// `#ADFRSMS LIST d200 d300 d600`).
pub const ADF_DPIS: [u32; 3] = [200, 300, 600];

/// The `PARA` parameters of a job at `dpi`.
#[must_use]
pub fn scan_params(dpi: u32) -> ParaParams {
    ParaParams::us_legal(
        dpi,
        ImageFormat::Jpeg {
            quality: JPEG_QUALITY,
        },
    )
}

/// What the scanning half learned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Acquired {
    pub end: ScanEnd,
    pub scanner: ScannerStatus,
    /// Things that did not change the outcome (a `FIN ` that failed after a
    /// complete scan).
    pub warnings: Vec<String>,
    /// Where the time went while the pages were fed; `None` when no scan ran
    /// (no connection, no session) or the job is one recovered at start-up.
    pub feed: Option<FeedStats>,
}

/// Scan whatever is in the feeder over `io` into `spool`, then release the
/// scanner. The spool's manifest ends in the matching phase. `idle` is called
/// between polls that bring nothing (production: `sleep_idle`).
pub fn acquire<T: Read + Write, I: FnMut()>(
    io: T,
    spool: &mut Spool,
    para: &ParaParams,
    limits: ScanLimits,
    idle: I,
) -> Acquired {
    acquire_observed(io, spool, para, limits, idle, &Tracker::off())
}

/// [`acquire`], with the sheets counted into `progress` as each side is
/// stored ([`SheetWatch`]). The scanner gets the same commands either way.
pub fn acquire_observed<T: Read + Write, I: FnMut()>(
    io: T,
    spool: &mut Spool,
    para: &ParaParams,
    limits: ScanLimits,
    idle: I,
    progress: &Tracker<'_>,
) -> Acquired {
    let mut warnings = Vec::new();
    // The spool's side limit is the one that speaks (its error names the
    // limit); the session's own bound stays as a backstop one side later.
    let limits = ScanLimits {
        max_sides: limits.max_sides.min(spool.limits().sides.saturating_add(1)),
        ..limits
    };
    let mut session = match Session::open(io) {
        Ok(session) => session,
        Err(error) => {
            let (failure, link) = Failure::from_session(&error);
            return failed(spool, failure, link, false, warnings, None);
        }
    };

    let scanned = session.scan(para, limits, &mut SheetWatch::new(spool, progress), idle);
    let feed = Some(session.feed_stats().clone());
    match scanned {
        Ok(_) => {
            // The scan is over and every side is on disk. Releasing the
            // scanner can still fail; the pages are safe, so that is a
            // warning, and the link is no longer vouched for.
            let mut link = Link::Up;
            if let Err(error) = session.close() {
                warnings.push(format!("releasing the scanner failed: {error}"));
                link = Failure::from_session(&error).1;
            }
            record(spool, Phase::Scanned, None, &mut warnings);
            Acquired {
                end: ScanEnd::Complete,
                // `lft` of zero ended the job: nothing is left in the feeder.
                scanner: ScannerStatus {
                    link,
                    feeder: Some(Feeder::Empty),
                },
                warnings,
                feed,
            }
        }
        Err(scan_error) => {
            // The session has already sent `FIN ` and unlock where it could.
            let (failure, link) = Failure::from_session(&scan_error.error);
            if let Some(why) = &scan_error.cancel_failure {
                // The category only: no reply bytes in a log line.
                warnings.push(format!(
                    "the scanner's cancel request was not answered cleanly ({})",
                    Failure::from_session(why).0.kind()
                ));
            }
            let paper_empty = matches!(&failure, Failure::Device(e) if e.is_paper_empty());
            let nothing_started = spool.manifest().sides.is_empty();
            if paper_empty && nothing_started {
                // The feeder was empty from the start: not an error of the
                // scanner, and nothing was scanned.
                spool.abort_open_sides();
                record(
                    spool,
                    Phase::Failed,
                    Some("feeder empty".to_owned()),
                    &mut warnings,
                );
                return Acquired {
                    end: ScanEnd::EmptyFeeder,
                    scanner: ScannerStatus {
                        link,
                        feeder: Some(Feeder::Empty),
                    },
                    warnings,
                    feed: None,
                };
            }
            failed(spool, failure, link, paper_empty, warnings, feed)
        }
    }
}

/// The result of a scan that ended early: the half-written side is deleted,
/// and the manifest says why it ended.
fn failed(
    spool: &mut Spool,
    failure: Failure,
    link: Link,
    feeder_empty: bool,
    mut warnings: Vec<String>,
    feed: Option<FeedStats>,
) -> Acquired {
    spool.abort_open_sides();
    record(spool, Phase::Failed, Some(failure.kind()), &mut warnings);
    Acquired {
        end: ScanEnd::Failed(failure),
        scanner: ScannerStatus {
            link,
            // Known only when the scanner said so: a jam, a cancel, a stall
            // or a lost connection tell nothing about the paper left.
            feeder: feeder_empty.then_some(Feeder::Empty),
        },
        warnings,
        feed,
    }
}

/// Write the manifest's phase; a failure to is a warning (the spool may be
/// the very thing that failed).
fn record(spool: &mut Spool, phase: Phase, failure: Option<String>, warnings: &mut Vec<String>) {
    if let Err(error) = spool.set_phase(phase, failure) {
        warnings.push(format!("the manifest could not be updated: {error}"));
    }
}

#[cfg(test)]
mod tests;
