//! The scanning half of `scand scan`: open a session on a connected
//! transport, scan the feeder duplex, colour, JPEG into a [`Spool`], and
//! release the scanner. Nothing here knows about sockets, OCR or PDFs.
//!
//! # Scan parameters
//!
//! `PARA` is built by the codec ([`build_para`](crate::esci2::token::build_para))
//! from [`scan_params_extra`], which follows `DESIGN.md` "ESC/I-2 session",
//! step 6: feeder, duplex; the scanner's skew correction and crop only with
//! `page_geometry` `scanner` ([`PageGeometry`]); 24-bit colour; the
//! scanner's own JPEG at [`JPEG_QUALITY`] unless set; the given resolution
//! for both axes; 1 MiB blocks; an acquisition area 8.5 in wide and as long
//! as [`scan_rows`] says.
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

use super::job::PageGeometry;
use super::outcome::{Failure, Link, ScanEnd, ScannerStatus};
use crate::esci2::feed::FeedStats;
use crate::esci2::session::{ScanLimits, Session};
use crate::esci2::token::{ImageFormat, ParaParams};
use crate::geometry::StandardSize;
use crate::progress::{SheetWatch, Tracker};
use crate::spool::{Phase, Spool};
use crate::trigger::Feeder;

/// The scanner JPEG quality unless `scanner_jpeg_quality` says otherwise:
/// 50 (`DESIGN.md` measured q95 at about 4.1 MB a side at 300 dpi).
pub const JPEG_QUALITY: u16 = 50;

/// The scanner JPEG qualities the scan request can carry (`#JPGdNNN`), which
/// the config key `scanner_jpeg_quality` and `--scanner-jpeg-quality` take.
pub const JPEG_QUALITIES: std::ops::RangeInclusive<u16> = 1..=100;

/// The feeder resolutions the scanner lists for the ADF (`CAPA`
/// `#ADFRSMS LIST d200 d300 d600`).
pub const ADF_DPIS: [u32; 3] = [200, 300, 600];

/// The `PARA` parameters of a default job at `dpi`: `page_geometry` `mac`
/// on Letter paper, at [`JPEG_QUALITY`], nothing extra.
#[must_use]
pub fn scan_params(dpi: u32) -> ParaParams {
    scan_params_with(
        dpi,
        PageGeometry::default(),
        StandardSize::Letter,
        JPEG_QUALITY,
    )
}

/// The `PARA` parameters of a job at `dpi` whose sheets are placed on their
/// pages as `geometry` says, on `paper`, with the scanner's JPEG at
/// `quality` (1 to 100; the request builder refuses others). Only
/// [`PageGeometry::Scanner`] asks the scanner to straighten (`SKEW`) and
/// crop (`CRP `) each side; otherwise the scanner returns the whole area,
/// 8.5 in wide and [`scan_rows`] long.
#[must_use]
pub fn scan_params_with(
    dpi: u32,
    geometry: PageGeometry,
    paper: StandardSize,
    quality: u16,
) -> ParaParams {
    scan_params_extra(dpi, geometry, paper, quality, &RequestExtras::default())
}

/// The diagnostic parts of the scan request (config keys
/// `scanner_adf_flags` and `scanner_para_extra`).
/// [`RequestExtras::default`] adds nothing, so the request is byte for
/// byte the one [`scan_params_with`] builds.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestExtras {
    /// Further codes for the `ADF` run ([`parse_adf_flag`]).
    pub adf_flags: Vec<[u8; 4]>,
    /// Further tokens after `#ACQ` ([`parse_para_extra`]).
    pub para_extra: Vec<u8>,
}

/// The scanner's paper-end detection (`PEDT`), which only
/// [`PageGeometry::Scanner`] may ask for: with the other modes the frame is
/// [`scan_rows`] long, whatever `scanner_adf_flags` lists.
pub const PAPER_END_DETECTION: [u8; 4] = *b"PEDT";

/// The length of the acquisition area in pixels at `dpi`: US Legal (14 in)
/// with [`PageGeometry::Scanner`], else the length of `paper`. It is never
/// shorter than the page the geometry plans on `paper`
/// ([`StandardSize::pixels`]) nor than the paper's exact length rounded up
/// (A4 is 2339 rows at 200 dpi, 3508 at 300 and 7016 at 600; Letter and
/// Legal are whole rows at every whole resolution).
#[must_use]
pub fn scan_rows(dpi: u32, geometry: PageGeometry, paper: StandardSize) -> u32 {
    let paper = if geometry == PageGeometry::Scanner {
        StandardSize::Legal
    } else {
        paper
    };
    let dpi = f64::from(dpi);
    let planned = paper.pixels(dpi).1;
    // The paper's length in rows, rounded up (less a hair, so a whole
    // number of rows that a float puts just above itself stays whole).
    let exact = (paper.mm().1 * dpi / crate::geometry::MM_PER_INCH - 1e-6).ceil();
    // A few thousand rows at the scanner's resolutions; clamped regardless.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let up = exact.clamp(0.0, f64::from(u32::MAX)) as u32;
    planned.max(up)
}

/// [`scan_params_with`] plus the diagnostic [`RequestExtras`]: the area's
/// height is [`scan_rows`], and the extra codes and tokens go into the
/// request as [`build_para`](crate::esci2::token::build_para) describes;
/// [`PAPER_END_DETECTION`] only with [`PageGeometry::Scanner`].
#[must_use]
pub fn scan_params_extra(
    dpi: u32,
    geometry: PageGeometry,
    paper: StandardSize,
    quality: u16,
    extras: &RequestExtras,
) -> ParaParams {
    let scanner = geometry == PageGeometry::Scanner;
    let mut para = ParaParams {
        skew: scanner,
        crop: scanner,
        ..ParaParams::us_legal(dpi, ImageFormat::Jpeg { quality })
    };
    para.area.height = scan_rows(dpi, geometry, paper);
    para.adf_flags = extras
        .adf_flags
        .iter()
        .copied()
        .filter(|code| scanner || *code != PAPER_END_DETECTION)
        .collect();
    para.extra.clone_from(&extras.para_extra);
    para
}

/// One code of `scanner_adf_flags` / `--scanner-adf-flag`: exactly four
/// characters, an uppercase letter, then uppercase letters or digits, then
/// only trailing space padding (`"PEDT"`, `"LDF "`), checked by
/// [`check_adf_flag`](crate::esci2::token::check_adf_flag).
///
/// # Errors
/// Why the code is refused.
pub fn parse_adf_flag(text: &str) -> Result<[u8; 4], String> {
    let code: [u8; 4] = text
        .as_bytes()
        .try_into()
        .map_err(|_| format!("{text:?} is not exactly four characters (pad with spaces)"))?;
    crate::esci2::token::check_adf_flag(code).map_err(|why| format!("{text:?} {why}"))?;
    Ok(code)
}

/// The whole of `scanner_adf_flags` / the repeated `--scanner-adf-flag`:
/// each code as [`parse_adf_flag`], no code twice, at most
/// [`MAX_ADF_FLAGS`](crate::esci2::token::MAX_ADF_FLAGS) (the same check the
/// request builder makes,
/// [`check_adf_flags`](crate::esci2::token::check_adf_flags)).
///
/// # Errors
/// Why the list is refused.
pub fn parse_adf_flags<S: AsRef<str>>(texts: &[S]) -> Result<Vec<[u8; 4]>, String> {
    let codes = texts
        .iter()
        .map(|text| parse_adf_flag(text.as_ref()))
        .collect::<Result<Vec<_>, _>>()?;
    crate::esci2::token::check_adf_flags(&codes)?;
    Ok(codes)
}

/// `scanner_para_extra` / `--scanner-para-extra`: tokens appended to the
/// scan request, checked by
/// [`check_para_extra`](crate::esci2::token::check_para_extra)
/// (`"#PAGd000#LAMOFF "`).
///
/// # Errors
/// Why the text is refused.
pub fn parse_para_extra(text: &str) -> Result<Vec<u8>, String> {
    crate::esci2::token::check_para_extra(text.as_bytes())?;
    Ok(text.as_bytes().to_vec())
}

/// The waits between `IMG ` polls that bring nothing that
/// `scanner_idle_poll_ms` and `--scanner-idle-poll-ms` take, in
/// milliseconds ([`DEFAULT_IDLE_POLL_MS`] by default).
pub const IDLE_POLL_MS: std::ops::RangeInclusive<u64> = 0..=1000;

/// The default wait between `IMG ` polls that bring nothing, in
/// milliseconds: none, the next poll is sent at once (the session's own
/// [`IDLE_POLL`](crate::esci2::session::IDLE_POLL), 50 ms, is the
/// prototype's).
pub const DEFAULT_IDLE_POLL_MS: u64 = 0;

/// How long a scan may go without progress before it ends as stalled: two
/// minutes, as [`ScanLimits::default`] at 50 ms.
const STALL_BUDGET_MS: u64 = 120_000;

/// The [`ScanLimits`] for an idle wait of `idle`: the default sides, and as
/// many idle polls as fit two minutes at that wait (polls of a wait
/// under 10 ms are counted as 10 ms, the least a poll's round trip takes in
/// practice). At 50 ms this is exactly [`ScanLimits::default`].
#[must_use]
pub fn scan_limits_for(idle: std::time::Duration) -> ScanLimits {
    let per_poll = u64::try_from(idle.as_millis()).unwrap_or(u64::MAX).max(10);
    ScanLimits {
        max_idle_polls: usize::try_from(STALL_BUDGET_MS / per_poll).unwrap_or(usize::MAX),
        ..ScanLimits::default()
    }
}

/// The production idle wait for a configured `idle`: sleep that long (no
/// sleep at all for zero).
pub fn sleep_for(idle: std::time::Duration) -> impl FnMut() {
    move || {
        if !idle.is_zero() {
            std::thread::sleep(idle);
        }
    }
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
/// between polls that bring nothing (production: [`sleep_for`] the configured
/// wait).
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
