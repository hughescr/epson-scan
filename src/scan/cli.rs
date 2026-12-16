//! `scand scan`: scan the feeder once and publish one PDF.
//!
//! ```text
//! scand scan <host> [--port 1865] [--dpi 300] [--out-dir DIR] [--spool-dir DIR]
//!            [--page-geometry mac|scanner|none] [--paper-size letter|legal|a4]
//!            [--scanner-jpeg-quality N] [--scanner-adf-flag CODE]...
//!            [--scanner-para-extra TOKENS] [--scanner-idle-poll-ms N]
//!            [--name NAME] [--record FILE] [--keep-spool]
//!            [--on-failure publish-partial|keep-spool]
//!            [--blank-threshold X]
//!            [--blank-check show-through|ocr|pixels]
//!            [--reader SPEC]... [--workers N] [--reader-timeout SECS]
//!            [--allow-remote-readers] [--show-text] [--strict]
//!            [--tiebreak SPEC]... [--tiebreak-context document|paragraph|none]
//!            [--tiebreak-omissions]
//!            [--orientation auto|off|0|90|180|270] [--allow-damaged-vision]
//!            [--recover-missed|--no-recover-missed] [--bleed-through remove|keep]
//!            [--pdf-images layered|recompressed|original] [--pdf-edges sharp|soft|soft2]
//!            [--vision-timeout SECS]
//!            [--engine-dir DIR] [--paddle-max-dpi N] [--ovis-max-pixels N]
//!            [--paddle-min-pixels N] [--paddle-strip-lines N]
//!            [--paddle-request-items N] [--ovis-glyph-px N] [--ovis-compact]
//!            [--ovis-spec|--no-ovis-spec]
//!            [--name-model SPEC] [--name-context first-page|none] [--name-timeout SECS]
//!            [--name-input image+text|text]
//! ```
//!
//! The reader, engine, tiebreak, orientation, missed-words, bleed-through,
//! page picture (`--pdf-images`, `--pdf-edges`), Vision time limit and privacy options are
//! those of `scand process`
//! (see [`crate::pipeline::cli`]); the scan knows which sides are the two
//! faces of one sheet ([`crate::spool::sheet_pairs`]), so
//! `--bleed-through remove` (the default: each duplex sheet's show-through
//! lifted from the pages the readers read and the PDF's pictures, a page
//! stored as received then being its cleaned page encoded no larger than
//! the scanner's JPEG, and its words removed) needs no `--duplex`. `--blank-check`
//! is `show-through` by default: a blank side is dropped as under `ocr`, and a
//! side of a duplex sheet is dropped too when it is blank apart from the
//! other side showing through ([`crate::blank::show_through`]); `ocr` and
//! `pixels` skip that rule. A duplex sheet is first judged as one
//! ([`crate::sheetblank`]): a face is dropped only if that joint decision
//! calls it blank, and every protection of the per-side check still keeps
//! it (the pixel test's count beyond what the decision explains, Vision's
//! words, the own-mark guard; see `job`). `--name-model` (Apple's model on this Mac
//! by default; `none` turns it off) asks a model for the document's title and source; see [`crate::namegen`] for what it sends.
//! `--page-geometry` and `--paper-size` are the config keys `page_geometry`
//! and `paper_size` (see [`crate::config`]): by default (`mac`, `letter`)
//! the scanner returns an 11 in frame, untouched, and each sheet is placed
//! on an exact Letter page before the blank check ([`crate::geometry`]).
//! The order of events, and why:
//!
//! 1. Parse the command line (a usage error exits 2 before anything else).
//! 2. **Checks that touch no scanner**: Vision's compiled model passes its
//!    self-check (see `scand process`: a damaged model is repaired by a
//!    restart, and if it stays damaged the command exits 7 with nothing
//!    scanned, unless `--allow-damaged-vision`), `--out-dir` is a directory this
//!    program can write in (so a Desktop permission prompt comes now, not
//!    after a scan), `--record` is created (create-new, mode 0600; an
//!    existing file is an error, and the file is deleted again if the
//!    scanner cannot be reached), and the job's spool directory is created
//!    fresh and owner-only. A failure exits 1 and the scanner is never
//!    contacted.
//! 3. Connect to `<host>:<port>` ([`connect_scanner`]); a failure exits 4.
//! 4. [`acquire`]: lock, status, scan, release. With
//!    `--record` the connection is wrapped so the transcript holds every
//!    byte of the session, **the page images included**.
//! 5. If there are sides to publish, the scanner's make and model for the
//!    file's "Where from" ([`scanner_name`]): a separate, short session
//!    after the scanner was released, best effort, asked once per process;
//!    never part of the `--record` transcript, and its failure changes
//!    nothing about the job.
//! 6. [`finish`]: page placement, show-through removal, blank sides,
//!    pipeline, publish.
//!
//! Standard output gets the published document's path and nothing else;
//! standard error gets counts, indices, timings and paths, never document
//! text (see `--show-text` of `scand process`).
//!
//! Exit status: see the `EXIT_` constants of [`super::outcome`].

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::Duration;

use chrono::{DateTime, FixedOffset};

use super::acquire::{
    ADF_DPIS, Acquired, DEFAULT_IDLE_POLL_MS, IDLE_POLL_MS, JPEG_QUALITIES, JPEG_QUALITY,
    RequestExtras, acquire, parse_adf_flags, parse_para_extra, scan_limits_for, scan_params_extra,
    sleep_for,
};
use super::job::{BlankCheck, OnFailure, PageGeometry, Settings, finish};
use super::name::{self, NameSuggester, NoSuggestion};
use super::outcome::{
    Document, EXIT_FAILED, EXIT_USAGE, Failure, JobResult, Link, ScanEnd, ScannerStatus,
};
use super::scanner_name::{self, Named};
use crate::blank::{MAX_DARK_FRACTION, MAX_THRESHOLD};
use crate::bleed;
use crate::esci2::session::ScanLimits;
use crate::esci2::token::ParaParams;
use crate::esci2::transcript::Recording;
use crate::geometry::StandardSize;
use crate::namegen::{self, InputMode, NameContext, NameInput, NameModel};
use crate::orient;
use crate::pipeline::DEFAULT_WORKERS;
use crate::pipeline::cli::{
    Recognize, damaged_vision_summary, next_value, parse_ovis_glyph_px, parse_ovis_max_pixels,
    parse_paddle_max_dpi, parse_paddle_min_pixels, parse_paddle_request_items,
    parse_paddle_strip_lines, parse_tiebreaks, parse_timeout, parse_vision_timeout, parse_workers,
    vision_recognize, vision_startup,
};
use crate::publish::{Staging, create_private_file};
use crate::reader::engine::{
    DEFAULT_OVIS_GLYPH_PX, DEFAULT_OVIS_MAX_PIXELS, DEFAULT_PADDLE_MAX_DPI,
    DEFAULT_PADDLE_MIN_PIXELS, DEFAULT_PADDLE_REQUEST_ITEMS, DEFAULT_PADDLE_STRIP_LINES,
    EngineOptions,
};
use crate::reader::{
    DEFAULT_TIMEOUT, Reader, ReaderSpec, SpecOptions, distinct, parse_spec_with_engines,
};
use crate::spool::{JobInfo, JobParams, Origin, Phase, Spool, SpoolError, SpoolLimits};
use crate::tiebreak::Context;

/// Where the PDF goes when `--out-dir` is not given, below the home
/// directory.
const DEFAULT_OUT_DIR: &str = "Desktop";

/// Where job spools go when `--spool-dir` is not given, below the home
/// directory.
const DEFAULT_SPOOL_DIR: &str = "Library/Application Support/scand/spool";

/// How many job-directory names are tried for one start time.
const JOB_ID_ATTEMPTS: u32 = 100;

/// The ESC/I-2 port of the scanner.
pub const DEFAULT_PORT: u16 = 1865;

/// The default resolution.
pub const DEFAULT_DPI: u32 = 300;

/// The longest the scanner may stay silent in the middle of a scan. `IMG `
/// replies can be slow (the prototype allows 60 s).
pub const SCAN_READ_TIMEOUT: Duration = Duration::from_secs(60);

/// How long to wait for the TCP connection and for a write.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

const USAGE: &str = "usage: scand scan <host> [--port 1865] [--dpi 300] [--out-dir DIR] [--spool-dir DIR]\n  \
[--page-geometry mac|scanner|none] [--paper-size letter|legal|a4]\n  \
[--scanner-jpeg-quality N] [--scanner-adf-flag CODE]...\n  \
[--scanner-para-extra TOKENS] [--scanner-idle-poll-ms N]\n  \
[--name NAME] [--record FILE] [--keep-spool] [--on-failure publish-partial|keep-spool]\n  \
[--blank-threshold X]\n  \
[--blank-check show-through|ocr|pixels]\n  \
[--reader SPEC]... [--workers N] [--reader-timeout SECS] [--allow-remote-readers]\n  \
[--show-text] [--strict] [--tiebreak SPEC]... [--tiebreak-context document|paragraph|none]\n  \
[--tiebreak-omissions] [--orientation auto|off|0|90|180|270] [--allow-damaged-vision]\n  \
[--recover-missed|--no-recover-missed] [--bleed-through remove|keep]\n  \
[--pdf-images layered|recompressed|original] [--pdf-edges sharp|soft|soft2]\n  \
[--vision-timeout SECS]\n  \
[--engine-dir DIR] [--paddle-max-dpi N] [--ovis-max-pixels N]\n  \
[--paddle-min-pixels N] [--paddle-strip-lines N] [--paddle-request-items N]\n  \
[--ovis-glyph-px N] [--ovis-compact] [--ovis-spec|--no-ovis-spec]\n  \
[--name-model SPEC] [--name-context first-page|none] [--name-timeout SECS]\n  \
[--name-input image+text|text]";

/// A parsed command line. One field per option, so the flags are separate
/// booleans (as in `scand process`).
#[allow(clippy::struct_excessive_bools)]
pub struct Args {
    pub host: String,
    pub port: u16,
    pub dpi: u32,
    /// Who finds, straightens and fits each sheet (`--page-geometry`;
    /// `mac` by default).
    pub page_geometry: PageGeometry,
    /// The paper the scan area and the pages are sized for
    /// (`--paper-size`; Letter by default).
    pub paper_size: StandardSize,
    /// The JPEG quality the scanner compresses each side at, 1 to 100
    /// (`--scanner-jpeg-quality`; default [`JPEG_QUALITY`]).
    pub scanner_jpeg_quality: u16,
    /// The diagnostic parts of the scan request: the repeated
    /// `--scanner-adf-flag` and `--scanner-para-extra`.
    pub scanner_extras: RequestExtras,
    /// The wait between `IMG ` polls that bring nothing
    /// (`--scanner-idle-poll-ms`; default [`DEFAULT_IDLE_POLL_MS`]).
    pub scanner_idle_poll: Duration,
    /// Where the PDF goes (default `~/Desktop`).
    pub out_dir: Option<PathBuf>,
    /// The spool root (default `~/Library/Application Support/scand/spool`).
    pub spool_dir: Option<PathBuf>,
    /// The validated `--name`.
    pub name: Option<String>,
    pub record: Option<PathBuf>,
    pub keep_spool: bool,
    pub on_failure: OnFailure,
    pub blank_threshold: f64,
    pub blank_check: BlankCheck,
    pub readers: Vec<Box<dyn Reader>>,
    pub reader_timeout: Duration,
    pub allow_remote_readers: bool,
    pub workers: usize,
    pub show_text: bool,
    pub strict: bool,
    /// Scan and read even when Vision's model stays damaged
    /// (`--allow-damaged-vision`), with a warning.
    pub allow_damaged_vision: bool,
    pub tiebreaks: Vec<Box<dyn Reader>>,
    pub tiebreak_context: Context,
    /// `--tiebreak-omissions`.
    pub tiebreak_omissions: bool,
    /// What to do about each page's orientation (`--orientation`).
    pub orientation: orient::Setting,
    /// Add the words Vision missed: on unless `--no-recover-missed`
    /// ([`crate::missed::ON_BY_DEFAULT`]).
    pub recover_missed: bool,
    /// Remove the bleed-through of a sheet's other side (`--bleed-through`).
    pub bleed_through: bleed::Setting,
    /// How each page's picture is stored in the PDF (`--pdf-images`).
    pub pdf_images: crate::pageimage::Level,
    /// How the inks of layered pages draw the edges of strokes
    /// (`--pdf-edges`).
    pub pdf_edges: crate::pageimage::Edge,
    /// The configurable part of each Vision read's limit, in seconds
    /// (`--vision-timeout`).
    pub vision_timeout: u64,
    /// The model that writes the title and source: `--name-model` (`apple` by default),
    /// unless it is `none` or `--name-context` is `none`.
    pub name_model: Option<NameModel>,
    pub name_context: NameContext,
    pub name_timeout: Duration,
}

/// Parse the arguments after `scan`.
///
/// # Errors
/// A message naming the offending option or value.
#[allow(clippy::too_many_lines)] // one flat table of options
pub fn parse_args(args: &[OsString]) -> Result<Args, String> {
    let mut host: Option<String> = None;
    let mut port = None;
    let mut dpi = None;
    let mut page_geometry = None;
    let mut paper_size = None;
    let mut scanner_jpeg_quality = None;
    let mut scanner_adf_flags: Vec<String> = Vec::new();
    let mut scanner_para_extra = None;
    let mut scanner_idle_poll_ms = None;
    let mut out_dir = None;
    let mut spool_dir = None;
    let mut name = None;
    let mut record = None;
    let mut keep_spool = false;
    let mut on_failure = None;
    let mut blank_threshold = None;
    let mut blank_check = None;
    let mut specs: Vec<String> = Vec::new();
    let mut tiebreak_specs: Vec<String> = Vec::new();
    let mut tiebreak_context = None;
    let mut orientation = None;
    let mut name_spec: Option<String> = None;
    let mut name_context = None;
    let mut name_timeout = None;
    let mut name_input = None;
    let mut reader_timeout = None;
    let mut workers = None;
    let mut engine_dir = None;
    let mut paddle_max_dpi = None;
    let mut paddle_min_pixels = None;
    let mut paddle_strip_lines = None;
    let mut paddle_request_items = None;
    let mut ovis_max_pixels = None;
    let mut ovis_glyph_px = None;
    let mut ovis_compact = false;
    let mut ovis_spec: Option<bool> = None;
    let mut allow_remote_readers = false;
    let mut show_text = false;
    let mut strict = false;
    let mut tiebreak_omissions = false;
    let mut allow_damaged_vision = false;
    let mut recover_missed: Option<bool> = None;
    let mut bleed_through = None;
    let mut pdf_images = None;
    let mut pdf_edges = None;
    let mut vision_timeout = None;

    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let Some(text) = arg.to_str() else {
            return Err("an argument is not valid UTF-8".to_owned());
        };
        if !text.starts_with("--") {
            if host.replace(text.to_owned()).is_some() {
                return Err("expected exactly one scanner host".to_owned());
            }
            continue;
        }
        let mut value = |option: &str| -> Result<String, String> {
            next_value(&mut rest, option)?
                .to_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("{option}: the value is not valid UTF-8"))
        };
        match text {
            "--port" => once(&mut port, text, parse_port(&value(text)?)?)?,
            "--dpi" => once(&mut dpi, text, parse_dpi(&value(text)?)?)?,
            "--out-dir" => once(&mut out_dir, text, PathBuf::from(value(text)?))?,
            "--spool-dir" => once(&mut spool_dir, text, PathBuf::from(value(text)?))?,
            "--name" => {
                let checked =
                    name::validate_name(&value(text)?).map_err(|e| format!("--name: {e}"))?;
                once(&mut name, text, checked)?;
            }
            "--record" => once(&mut record, text, PathBuf::from(value(text)?))?,
            "--keep-spool" => keep_spool = true,
            "--on-failure" => once(&mut on_failure, text, parse_on_failure(&value(text)?)?)?,
            "--blank-threshold" => {
                once(&mut blank_threshold, text, parse_threshold(&value(text)?)?)?;
            }
            "--blank-check" => once(&mut blank_check, text, parse_blank_check(&value(text)?)?)?,
            "--reader" => specs.push(value(text)?),
            "--tiebreak" => tiebreak_specs.push(value(text)?),
            "--tiebreak-context" => {
                let context = value(text)?
                    .parse::<Context>()
                    .map_err(|e| format!("--tiebreak-context: {e}"))?;
                once(&mut tiebreak_context, text, context)?;
            }
            "--orientation" => {
                let setting = orient::Setting::parse(&value(text)?)
                    .map_err(|e| format!("--orientation: {e}"))?;
                once(&mut orientation, text, setting)?;
            }
            "--name-model" => once(&mut name_spec, text, value(text)?)?,
            "--name-context" => {
                let context = value(text)?
                    .parse::<NameContext>()
                    .map_err(|e| format!("--name-context: {e}"))?;
                once(&mut name_context, text, context)?;
            }
            "--name-timeout" => {
                let timeout = namegen::parse_timeout(&value(text)?)
                    .map_err(|e| format!("--name-timeout: {e}"))?;
                once(&mut name_timeout, text, timeout)?;
            }
            "--name-input" => {
                let input = value(text)?
                    .parse::<InputMode>()
                    .map_err(|e| format!("--name-input: {e}"))?;
                once(&mut name_input, text, input)?;
            }
            "--reader-timeout" => {
                once(&mut reader_timeout, text, parse_timeout(&value(text)?)?)?;
            }
            "--workers" => once(&mut workers, text, parse_workers(&value(text)?)?)?,
            "--vision-timeout" => {
                once(
                    &mut vision_timeout,
                    text,
                    parse_vision_timeout(&value(text)?)?,
                )?;
            }
            "--engine-dir" => once(&mut engine_dir, text, PathBuf::from(value(text)?))?,
            "--paddle-max-dpi" => {
                once(
                    &mut paddle_max_dpi,
                    text,
                    parse_paddle_max_dpi(&value(text)?)?,
                )?;
            }
            "--paddle-min-pixels" => {
                once(
                    &mut paddle_min_pixels,
                    text,
                    parse_paddle_min_pixels(&value(text)?)?,
                )?;
            }
            "--paddle-strip-lines" => {
                once(
                    &mut paddle_strip_lines,
                    text,
                    parse_paddle_strip_lines(&value(text)?)?,
                )?;
            }
            "--paddle-request-items" => {
                once(
                    &mut paddle_request_items,
                    text,
                    parse_paddle_request_items(&value(text)?)?,
                )?;
            }
            "--ovis-max-pixels" => {
                once(
                    &mut ovis_max_pixels,
                    text,
                    parse_ovis_max_pixels(&value(text)?)?,
                )?;
            }
            "--ovis-glyph-px" => {
                once(
                    &mut ovis_glyph_px,
                    text,
                    parse_ovis_glyph_px(&value(text)?)?,
                )?;
            }
            "--ovis-compact" => ovis_compact = true,
            "--ovis-spec" | "--no-ovis-spec" => {
                ovis_spec = crate::reader::engine::spec_flag(text, ovis_spec)?;
            }
            "--allow-remote-readers" => allow_remote_readers = true,
            "--show-text" => show_text = true,
            "--page-geometry" => {
                let geometry =
                    PageGeometry::parse(&value(text)?).map_err(|e| format!("{text} {e}"))?;
                once(&mut page_geometry, text, geometry)?;
            }
            "--paper-size" => {
                let size = StandardSize::parse(&value(text)?).map_err(|e| format!("{text} {e}"))?;
                once(&mut paper_size, text, size)?;
            }
            "--scanner-jpeg-quality" => once(
                &mut scanner_jpeg_quality,
                text,
                parse_jpeg_quality(&value(text)?)?,
            )?,
            "--scanner-adf-flag" => scanner_adf_flags.push(value(text)?),
            "--scanner-para-extra" => once(
                &mut scanner_para_extra,
                text,
                parse_para_extra(&value(text)?).map_err(|why| format!("{text} {why}"))?,
            )?,
            "--scanner-idle-poll-ms" => once(
                &mut scanner_idle_poll_ms,
                text,
                parse_idle_poll_ms(&value(text)?)?,
            )?,
            "--strict" => strict = true,
            "--tiebreak-omissions" => tiebreak_omissions = true,
            "--allow-damaged-vision" => allow_damaged_vision = true,
            "--recover-missed" | "--no-recover-missed" => {
                recover_missed = crate::missed::flag(text, recover_missed)?;
            }
            "--bleed-through" => {
                let setting = bleed::Setting::parse(&value(text)?)
                    .map_err(|e| format!("--bleed-through: {e}"))?;
                once(&mut bleed_through, text, setting)?;
            }
            "--pdf-images" => {
                let level = crate::pageimage::Level::parse(&value(text)?)
                    .map_err(|e| format!("--pdf-images {e}"))?;
                once(&mut pdf_images, text, level)?;
            }
            "--pdf-edges" => {
                let edge = crate::pageimage::Edge::parse(&value(text)?)
                    .map_err(|e| format!("--pdf-edges {e}"))?;
                once(&mut pdf_edges, text, edge)?;
            }
            other => return Err(format!("unknown option {other}")),
        }
    }

    let host = host
        .filter(|h| !h.is_empty())
        .ok_or("expected exactly one scanner host")?;
    let reader_timeout = reader_timeout.unwrap_or(DEFAULT_TIMEOUT);
    let options = SpecOptions {
        timeout: reader_timeout,
        allow_remote: allow_remote_readers,
    };
    let engines = EngineOptions {
        dir: engine_dir,
        home: None,
        paddle_max_dpi: paddle_max_dpi.unwrap_or(DEFAULT_PADDLE_MAX_DPI),
        paddle_min_pixels: paddle_min_pixels.unwrap_or(DEFAULT_PADDLE_MIN_PIXELS),
        paddle_strip_lines: paddle_strip_lines.unwrap_or(DEFAULT_PADDLE_STRIP_LINES),
        paddle_request_items: paddle_request_items.unwrap_or(DEFAULT_PADDLE_REQUEST_ITEMS),
        ovis_max_pixels: ovis_max_pixels.unwrap_or(DEFAULT_OVIS_MAX_PIXELS),
        ovis_glyph_px: ovis_glyph_px.unwrap_or(DEFAULT_OVIS_GLYPH_PX),
        ovis_compact,
        ovis_spec: ovis_spec.unwrap_or(crate::reader::engine::DEFAULT_OVIS_SPEC),
        provided: Vec::new(),
    };
    engines.check()?;
    let reader_specs = specs
        .iter()
        .map(|spec| {
            parse_spec_with_engines(spec, &options, &engines).map_err(|e| format!("--reader: {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    distinct(&reader_specs).map_err(|e| format!("--reader: {e}"))?;
    let name_context = name_context.unwrap_or_default();
    let name_timeout =
        name_timeout.unwrap_or_else(|| namegen::default_timeout(name_spec.as_deref()));
    let name_model = namegen::build(
        name_spec.as_deref(),
        name_context,
        name_timeout,
        allow_remote_readers,
    )
    .map_err(|e| format!("--name-model: {e}"))?
    .map(|model| model.with_input(NameInput::from_setting(name_input.unwrap_or_default())));
    Ok(Args {
        host,
        port: port.unwrap_or(DEFAULT_PORT),
        dpi: dpi.unwrap_or(DEFAULT_DPI),
        page_geometry: page_geometry.unwrap_or_default(),
        paper_size: paper_size.unwrap_or(StandardSize::Letter),
        scanner_jpeg_quality: scanner_jpeg_quality.unwrap_or(JPEG_QUALITY),
        scanner_extras: RequestExtras {
            adf_flags: parse_adf_flags(&scanner_adf_flags)
                .map_err(|why| format!("--scanner-adf-flag {why}"))?,
            para_extra: scanner_para_extra.unwrap_or_default(),
        },
        scanner_idle_poll: Duration::from_millis(
            scanner_idle_poll_ms.unwrap_or(DEFAULT_IDLE_POLL_MS),
        ),
        out_dir,
        spool_dir,
        name,
        record,
        keep_spool,
        on_failure: on_failure.unwrap_or_default(),
        blank_threshold: blank_threshold.unwrap_or(MAX_DARK_FRACTION),
        blank_check: blank_check.unwrap_or_default(),
        readers: reader_specs.iter().map(ReaderSpec::build).collect(),
        reader_timeout,
        allow_remote_readers,
        workers: workers.unwrap_or(DEFAULT_WORKERS),
        show_text,
        strict,
        allow_damaged_vision,
        tiebreaks: parse_tiebreaks(&tiebreak_specs, &options)?,
        tiebreak_context: tiebreak_context.unwrap_or_default(),
        tiebreak_omissions,
        orientation: orientation.unwrap_or_default(),
        recover_missed: recover_missed.unwrap_or(crate::missed::ON_BY_DEFAULT),
        bleed_through: bleed_through.unwrap_or_default(),
        pdf_images: pdf_images.unwrap_or_default(),
        pdf_edges: pdf_edges.unwrap_or_default(),
        vision_timeout: vision_timeout.unwrap_or(crate::vision::watch::DEFAULT_TIMEOUT_SECONDS),
        name_model,
        name_context,
        name_timeout,
    })
}

/// Set a single-value option; a second occurrence is an error.
fn once<T>(slot: &mut Option<T>, option: &str, value: T) -> Result<(), String> {
    if slot.replace(value).is_some() {
        return Err(format!("{option} was given twice"));
    }
    Ok(())
}

fn parse_port(text: &str) -> Result<u16, String> {
    text.parse::<u16>()
        .ok()
        .filter(|&p| p >= 1)
        .ok_or_else(|| format!("--port needs a number from 1 to 65535, got {text:?}"))
}

fn parse_dpi(text: &str) -> Result<u32, String> {
    text.parse::<u32>()
        .ok()
        .filter(|d| ADF_DPIS.contains(d))
        .ok_or_else(|| {
            let list: Vec<String> = ADF_DPIS.iter().map(ToString::to_string).collect();
            format!(
                "--dpi must be one of the feeder's resolutions ({}), got {text:?}",
                list.join(", ")
            )
        })
}

/// The `PARA` parameters the flags ask for.
fn scan_params_of(parsed: &Args) -> ParaParams {
    scan_params_extra(
        parsed.dpi,
        parsed.page_geometry,
        parsed.paper_size,
        parsed.scanner_jpeg_quality,
        &parsed.scanner_extras,
    )
}

fn parse_idle_poll_ms(text: &str) -> Result<u64, String> {
    text.parse::<u64>()
        .ok()
        .filter(|ms| IDLE_POLL_MS.contains(ms))
        .ok_or_else(|| {
            format!(
                "--scanner-idle-poll-ms needs a whole number from {} to {}, got {text:?}",
                IDLE_POLL_MS.start(),
                IDLE_POLL_MS.end()
            )
        })
}

fn parse_jpeg_quality(text: &str) -> Result<u16, String> {
    text.parse::<u16>()
        .ok()
        .filter(|q| JPEG_QUALITIES.contains(q))
        .ok_or_else(|| {
            format!(
                "--scanner-jpeg-quality needs a whole number from {} to {}, got {text:?}",
                JPEG_QUALITIES.start(),
                JPEG_QUALITIES.end()
            )
        })
}

fn parse_threshold(text: &str) -> Result<f64, String> {
    text.parse::<f64>()
        .ok()
        .filter(|t| t.is_finite() && (0.0..=MAX_THRESHOLD).contains(t))
        .ok_or_else(|| {
            format!("--blank-threshold needs a fraction from 0 to {MAX_THRESHOLD}, got {text:?}")
        })
}

fn parse_blank_check(text: &str) -> Result<BlankCheck, String> {
    BlankCheck::parse(text)
        .map_err(|_| format!("--blank-check is ocr, pixels or show-through, got {text:?}"))
}

fn parse_on_failure(text: &str) -> Result<OnFailure, String> {
    match text {
        "publish-partial" => Ok(OnFailure::PublishPartial),
        "keep-spool" => Ok(OnFailure::KeepSpool),
        _ => Err(format!(
            "--on-failure is publish-partial or keep-spool, got {text:?}"
        )),
    }
}

/// Open the TCP connection to the scanner: [`CONNECT_TIMEOUT`] to connect
/// and write, [`SCAN_READ_TIMEOUT`] to read, no Nagle delay; each address the
/// name resolves to is tried.
///
/// # Errors
/// Name resolution or connection failure (the last address's error).
pub fn connect_scanner(host: &str, port: u16) -> io::Result<TcpStream> {
    let mut last = io::Error::new(io::ErrorKind::NotFound, "the name resolves to no address");
    for address in (host, port).to_socket_addrs()? {
        match connect_addr(address) {
            Ok(stream) => return Ok(stream),
            Err(e) => last = e,
        }
    }
    Err(last)
}

/// Connect to the scanner's ESC/I-2 port at a numeric address (no
/// resolver), with the scan's socket timeouts.
///
/// # Errors
/// The connection's error.
pub fn connect_addr(address: std::net::SocketAddr) -> io::Result<TcpStream> {
    let stream = TcpStream::connect_timeout(&address, CONNECT_TIMEOUT)?;
    stream.set_read_timeout(Some(SCAN_READ_TIMEOUT))?;
    stream.set_write_timeout(Some(CONNECT_TIMEOUT))?;
    stream.set_nodelay(true)?;
    Ok(stream)
}

/// Everything a run needs from outside the program, so tests can supply
/// fakes: how to reach the scanner, how to recognise text, what time it is,
/// how to wait between idle polls, who suggests a name, and the home
/// directory for the default directories.
pub struct Hooks<'a, C> {
    pub connect: C,
    /// The scanner's make and model for the file's `kMDItemWhereFroms`, asked
    /// after the scan (see [`scanner_name`]); production: [`scanner_name::lookup`].
    pub scanner_name: &'a dyn Fn(&str, u16) -> Named,
    pub recognize: Recognize<'a>,
    pub now: &'a dyn Fn() -> DateTime<FixedOffset>,
    pub suggester: &'a dyn NameSuggester,
    pub idle: &'a mut dyn FnMut(),
    pub home: Option<PathBuf>,
}

/// Run `scand scan` with the arguments after `scan`; returns the exit status.
/// Standard output gets the published path.
pub fn run(args: &[OsString], out: &mut dyn Write, err: &mut dyn Write) -> u8 {
    // The Vision self-check comes before the scanner is contacted (a usage
    // error is reported by `run_with` as usual).
    let mut idle_wait = Duration::from_millis(DEFAULT_IDLE_POLL_MS);
    if let Ok(parsed) = parse_args(args) {
        if let Err(code) = vision_startup("scan", parsed.allow_damaged_vision, err) {
            return code;
        }
        crate::vision::watch::set_timeout_seconds(parsed.vision_timeout);
        idle_wait = parsed.scanner_idle_poll;
    }
    let mut idle = sleep_for(idle_wait);
    let code = run_with(
        args,
        out,
        err,
        Hooks {
            connect: |host: &str, port: u16| connect_scanner(host, port),
            scanner_name: &scanner_name::lookup,
            recognize: &vision_recognize,
            now: &name::local_now,
            suggester: &NoSuggestion,
            idle: &mut idle,
            home: std::env::var_os("HOME").map(PathBuf::from),
        },
    )
    .0;
    damaged_vision_summary("scan", err);
    code
}

/// What becomes of the scanned sides, as the options say.
fn job_settings<'a>(parsed: &'a Args, out_dir: &'a Path) -> Settings<'a> {
    Settings {
        out_dir,
        name: parsed.name.as_deref(),
        keep_spool: parsed.keep_spool,
        on_failure: parsed.on_failure,
        blank_threshold: parsed.blank_threshold,
        blank_check: parsed.blank_check,
        dpi: f64::from(parsed.dpi),
        workers: parsed.workers,
        readers: &parsed.readers,
        tiebreaks: &parsed.tiebreaks,
        tiebreak_context: parsed.tiebreak_context,
        tiebreak_omissions: parsed.tiebreak_omissions,
        orientation: parsed.orientation,
        recover_missed: parsed.recover_missed,
        bleed_through: parsed.bleed_through,
        pdf_images: parsed.pdf_images,
        pdf_edges: parsed.pdf_edges,
        read_drawings: &crate::pageimage::verify::read_by_vision,
        strict: parsed.strict,
        show_text: parsed.show_text,
        name_model: parsed.name_model.as_ref(),
        stop: None,
        progress: None,
    }
}

/// [`run`] with the outside world supplied. Returns the exit status and, if a
/// job ran (even one that never reached the scanner), its result.
pub fn run_with<C, T>(
    args: &[OsString],
    out: &mut dyn Write,
    err: &mut dyn Write,
    hooks: Hooks<'_, C>,
) -> (u8, Option<JobResult>)
where
    C: FnOnce(&str, u16) -> io::Result<T>,
    T: io::Read + Write,
{
    let parsed = match parse_args(args) {
        Ok(parsed) => parsed,
        Err(message) => {
            let _ = writeln!(err, "scand scan: {message}\n{USAGE}");
            return (EXIT_USAGE, None);
        }
    };
    let started = (hooks.now)();
    let Hooks {
        connect,
        scanner_name: ask_name,
        recognize,
        suggester,
        idle,
        home,
        ..
    } = hooks;

    // Everything that can be checked without the scanner, before the scanner.
    let (out_dir, spool_dir) = match resolve_dirs(&parsed, home.as_deref()) {
        Ok(dirs) => dirs,
        Err(message) => return fail(err, &message),
    };
    if let Err(message) = check_out_dir(&out_dir) {
        return fail(err, &message);
    }
    let record = match &parsed.record {
        Some(path) => match open_record(path) {
            Ok(file) => Some((file, path.clone())),
            Err(message) => return fail(err, &message),
        },
        None => None,
    };
    let discard_record = |record: &Option<(File, PathBuf)>| {
        if let Some((_, path)) = record {
            let _ = fs::remove_file(path);
        }
    };
    let para = scan_params_of(&parsed);
    let limits = scan_limits_for(parsed.scanner_idle_poll);
    let info = JobInfo {
        origin: Origin::Manual,
        out_dir: out_dir.clone(),
        name: parsed.name.clone(),
        on_failure: parsed.on_failure,
        keep_spool: parsed.keep_spool,
    };
    let mut spool = match create_spool(
        &spool_dir,
        started,
        JobParams::from_para(&para).with_geometry(parsed.page_geometry, parsed.paper_size),
        &info,
        SpoolLimits::default(),
    ) {
        Ok(spool) => spool,
        Err(e) => {
            discard_record(&record);
            return fail(err, &format!("cannot create the job spool: {e}"));
        }
    };
    if let Some((_, path)) = &record {
        let _ = writeln!(
            err,
            "recording the session to {}: the transcript holds every byte of the session, \
             the page images included; keep it private",
            path.display()
        );
    }

    let acquired = match connect(&parsed.host, parsed.port) {
        Err(e) => {
            discard_record(&record);
            let failure = Failure::Unreachable(e.kind());
            let _ = spool.set_phase(Phase::Failed, Some(failure.kind()));
            Acquired {
                end: ScanEnd::Failed(failure),
                scanner: ScannerStatus {
                    link: Link::Lost,
                    feeder: None,
                },
                warnings: Vec::new(),
                feed: None,
            }
        }
        Ok(io) => scan_session(io, record, &mut spool, &para, limits, idle),
    };

    // The scan is over and the scanner released. Only now, and only for a job
    // with something to publish, the scanner is asked what it is, in a
    // session of its own (never part of the `--record` transcript).
    scanner_name::learn(
        &mut spool,
        &acquired.end,
        parsed.on_failure,
        || ask_name(&parsed.host, parsed.port),
        &mut |line| {
            let _ = writeln!(err, "scand scan: {line}");
        },
    );

    let settings = job_settings(&parsed, &out_dir);
    let result = finish(
        spool, acquired, &settings, recognize, suggester, started, err,
    );
    if let Document::Published { path, .. } = &result.document {
        let _ = writeln!(out, "{}", path.display());
    }
    (result.exit_code(), Some(result))
}

/// A failure before the scanner was contacted: the message, exit status 1.
fn fail(err: &mut dyn Write, message: &str) -> (u8, Option<JobResult>) {
    let _ = writeln!(err, "scand scan: {message}");
    (EXIT_FAILED, None)
}

/// The output and spool directories: the given ones, else below the home
/// directory.
fn resolve_dirs(args: &Args, home: Option<&Path>) -> Result<(PathBuf, PathBuf), String> {
    let below_home = |relative: &str, option: &str| {
        home.map(|h| h.join(relative)).ok_or_else(|| {
            format!("there is no home directory to put the default in; give {option}")
        })
    };
    let out = match &args.out_dir {
        Some(dir) => dir.clone(),
        None => below_home(DEFAULT_OUT_DIR, "--out-dir")?,
    };
    let spool = match &args.spool_dir {
        Some(dir) => dir.clone(),
        None => below_home(DEFAULT_SPOOL_DIR, "--spool-dir")?,
    };
    // The job records where its document goes: an absolute path.
    let absolute = |dir: PathBuf, option: &str| {
        std::path::absolute(&dir).map_err(|e| format!("{option} {}: {e}", dir.display()))
    };
    Ok((absolute(out, "--out-dir")?, absolute(spool, "--spool-dir")?))
}

/// Prove the output directory is one this program can write in, by staging
/// (and removing) a file there. The permission prompt macOS shows for the
/// Desktop comes now, not after a scan. The directory must belong to this
/// user (its mode is whatever macOS made it).
pub(crate) fn check_out_dir(dir: &Path) -> Result<(), String> {
    match fs::metadata(dir) {
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => return Err(format!("--out-dir {}: not a directory", dir.display())),
        Err(e) => return Err(format!("--out-dir {}: {e}", dir.display())),
    }
    crate::publish::check_owned_dir(dir, crate::publish::current_uid())
        .map_err(|e| format!("--out-dir: {e}"))?;
    Staging::create_beside(&dir.join(".scand-write-check.pdf"))
        .map(drop)
        .map_err(|e| format!("--out-dir {}: cannot write there: {e}", dir.display()))
}

/// Create the transcript file: new, owner-only; an existing file is never
/// touched.
fn open_record(path: &Path) -> Result<File, String> {
    create_private_file(path).map_err(|e| {
        if e.kind() == io::ErrorKind::AlreadyExists {
            format!(
                "--record {}: already exists (never overwritten)",
                path.display()
            )
        } else {
            format!("--record {}: {e}", path.display())
        }
    })
}

/// Create the job's spool directory, named by the start time (`20261206-143012`,
/// then `-2`, `-3`, ... if that is taken).
pub(crate) fn create_spool(
    root: &Path,
    started: DateTime<FixedOffset>,
    params: JobParams,
    info: &JobInfo,
    limits: SpoolLimits,
) -> Result<Spool, SpoolError> {
    let base = started.format("%Y%m%d-%H%M%S").to_string();
    let mut attempt = 1;
    loop {
        let id = if attempt == 1 {
            base.clone()
        } else {
            format!("{base}-{attempt}")
        };
        match Spool::create(root, &id, started, params, info.clone(), limits) {
            Err(SpoolError::Exists(path)) if attempt >= JOB_ID_ATTEMPTS => {
                return Err(SpoolError::Exists(path));
            }
            Err(SpoolError::Exists(_)) => attempt += 1,
            other => return other,
        }
    }
}

/// Run the scan over a connection, recording it if asked.
fn scan_session<T: Read + Write>(
    io: T,
    record: Option<(File, PathBuf)>,
    spool: &mut Spool,
    para: &crate::esci2::token::ParaParams,
    limits: ScanLimits,
    idle: &mut dyn FnMut(),
) -> Acquired {
    match record {
        None => acquire(io, spool, para, limits, idle),
        Some((file, path)) => {
            let mut recording = Recording::new(io, file);
            let _ = recording
                .comment("scand scan transcript: every byte of the session, page images included");
            let mut acquired = acquire(&mut recording, spool, para, limits, idle);
            if let Some(e) = recording.take_log_error() {
                acquired.warnings.push(format!(
                    "the transcript {} is incomplete: {e}",
                    path.display()
                ));
            }
            acquired
        }
    }
}

#[cfg(test)]
mod tests;
