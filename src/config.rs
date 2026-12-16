//! The daemon's configuration: defaults, then the file
//! (`~/Library/Application Support/scand/config.json`), then the flags.
//!
//! The file is one JSON object. It holds the options of `scand scan` (the
//! readers, the tiebreak tiers and context level, the output directory, the
//! resolution, ...) and the daemon's own (settle delay, notifications, the
//! scanner's name). A key this version does not know is an error, so a typo
//! never silently does nothing. There are no secrets in it: it names models
//! and directories, and `scand daemon --print-config` prints it whole.
//!
//! | key | meaning | default |
//! |---|---|---|
//! | `readers` | `--reader` specs | none |
//! | `tiebreaks` | `--tiebreak` specs | none |
//! | `tiebreak_context` | `document`, `paragraph` or `none` | `document` |
//! | `tiebreak_omissions` | `--tiebreak-omissions`: also ask the tiebreaker about a word only one reader left out (see [`crate::tiebreak::Options::ask_lone_omissions`]) | false |
//! | `orientation` | `--orientation`: `auto`, `off`, or a forced turn `0`, `90`, `180`, `270` (see [`crate::orient`]) | `auto` |
//! | `out_dir` | where PDFs go | `~/Desktop` |
//! | `spool_dir` | job spools | `~/Library/Application Support/scand/spool` |
//! | `dpi` | 200, 300 or 600 | 300 |
//! | `page_geometry` | who finds, straightens and fits each sheet onto its page (`--page-geometry` of `scand scan`): `mac` (the scanner returns its whole frame, with no deskew, crop or paper-end detection, and scand places each sheet itself on an exact page, see [`crate::geometry`]), `scanner` (the scanner straightens and crops each side; nothing more is done) or `none` (the whole frame as it is) | `mac` |
//! | `paper_size` | `letter`, `legal` or `a4` (`--paper-size`): with `mac` and `none` the length of the scan area (11 in, 14 in, or 297 mm: the rows of the page the geometry plans, 3508 at 300 dpi), so a longer sheet is cut off by the scanner at that length, and with `mac` the page each sheet is placed on; `scanner` always scans 14 in | `letter` |
//! | `scanner_jpeg_quality` | the JPEG quality the scanner compresses each side at, 1 to 100 (`#JPGdNNN` of the scan request); lower makes each side smaller, which may let the scanner feed faster, but the readers and the stored page pictures get a more compressed image (`--scanner-jpeg-quality` of `scand scan`) | 50 |
//! | `scanner_adf_flags` | further four-character codes for the `#ADF` run of the scan request, after `DPLX` (and `SKEW` and `CRP ` with `page_geometry` `scanner`) (an uppercase letter, then uppercase letters or digits, then trailing spaces only: `"PEDT"`, `"LDF "`); at most 8, none twice; `PEDT` (paper-end detection) is sent only with `page_geometry` `scanner`; diagnostic (`--scanner-adf-flag`, repeated) | none |
//! | `scanner_para_extra` | further tokens appended to the scan request after `#ACQ`, such as `"#PAGd000#LAMOFF #eDCOFF "`: each `#`, three letters or digits and a printable value that reads completely within its own token as codes, `dNNN`, `iNNNNNNN` or `xNNNNNNN` items (never an `h` blob), at most 256 characters, no name twice and none the request already sets; what the scanner does with a token the request does not normally set is unverified on the device; diagnostic (`--scanner-para-extra`) | `""` |
//! | `scanner_idle_poll_ms` | the wait before asking the scanner for image data again after it had none, 0 to 1000 ms; a scan with no progress for two minutes' worth of such polls ends as stalled (the limit is a number of consecutive empty answers, so its wall time depends on how fast the scanner answers); diagnostic (`--scanner-idle-poll-ms`) | 0 |
//! | `status_poll_during_scan` | false makes the daemon send no eSCL status request from the moment a job starts until its end is taken (true, the default, polls every 2 s throughout); diagnostic, to see whether the polls disturb a scan | true |
//! | `settle_seconds` | wait, before scanning, after paper is put into the feeder of a scanner that is already on the network (`--settle`) | 2 |
//! | `appear_settle_seconds` | wait, before scanning, after the scanner first appears on the network with paper already loaded; 0 scans at once (`--appear-settle`) | 0 |
//! | `notify` | which notices reach Notification Centre: `"failures"` (fixed, name-free failure notices only), `true` (`--notify`: the full notices, a model-written file name included, and the failure notice of an outcome none of them tells) or `false` (`--no-notify`: none); see [`crate::notify`] | `"failures"` |
//! | `progress` | the menu bar progress item: passed to the job worker, which observes each job's progress when it is on ([`crate::progress`]) and shows it through its helper ([`crate::progress::display`]) | true |
//! | `workers`, `reader_timeout_seconds`, `allow_remote_readers` | as the flags | 8, 120, false |
//! | `name_model` | `--name-model`: `apple` (Apple's model on this Mac), `none` (off) or a reader spec for the model that writes document names, title and source (see [`crate::namegen`]); an explicit `null` means `none` | `apple` |
//! | `name_context` | `first-page` or `none` (`none` turns it off) | `first-page` |
//! | `name_timeout_seconds` | the deadline of each naming request, 5 to 300 | 15 for `apple`, 30 for a reader model |
//! | `name_input` | `--name-input`: what the naming request to Apple's model carries: `image+text` (the picture of the first page and the page text; without a picture the model takes, text alone) or `text` (the page text alone); the shortening request always carries the text alone (see [`crate::namegen::NameInput::from_setting`]) | `image+text` |
//! | `blank_check`, `blank_threshold`, `on_failure`, `keep_spool`, `strict` | as the flags (`blank_check` is `show-through`, `ocr` or `pixels`) | `show-through`, 0.0001, `publish-partial`, false, false |
//! | `allow_damaged_vision` | `--allow-damaged-vision`: process jobs with a Vision model that stays damaged after the repairs (with a warning) instead of refusing them (see [`crate::vision::health`]) | false |
//! | `recover_missed` | `--recover-missed` / `--no-recover-missed`: add the words Vision missed, read twice by a second Vision pass and gated (see [`crate::missed`]) | true ([`crate::missed::ON_BY_DEFAULT`]) |
//! | `bleed_through` | `--bleed-through`: `remove` lifts the other side of a duplex sheet showing through the paper from the pages every reader reads and the PDF's pictures (see [`crate::showthrough`]; a page stored as received is the cleaned page encoded no larger than the scanner's JPEG, see [`crate::pipeline::place::picture_jpeg`]) and takes out the words that are that show-through, faint and mirrored (see [`crate::bleed`]); `keep` removes nothing | `remove` ([`crate::bleed::DEFAULT_SETTING`]) |
//! | `pdf_images` | `--pdf-images`: how each page's picture is stored in the PDF: `layered` (a small background, picture regions, and the ink through masks, see `pdf_edges`), `recompressed` (one re-encoded JPEG or JPEG 2000) or `original` (the scanner's JPEG as received; a page whose show-through was removed, its cleaned page encoded no larger than that JPEG); a page that fails the fidelity check falls back a level (see [`crate::pageimage`]) | `layered` |
//! | `pdf_edges` | `--pdf-edges`: how the ink of a layered page draws the edges of strokes: `sharp` (1-bit Group 4 stencils at scan resolution: hard edges, smallest), `soft` (4-bit soft masks: smooth edges, larger files) or `soft2` (2-bit soft masks); a page scanned in black and white keeps its one stencil whatever it is (see [`crate::pageimage::Edge`]) | `sharp` |
//! | `vision_timeout_seconds` | `--vision-timeout`: each Vision read may take this many seconds plus 5 s per megapixel of its image, 10 to 3600 (see [`crate::vision::watch`]) | 120 |
//! | `scanner_address` | bypass Bonjour: the scanner's numeric IP address | none |
//! | `escl_port` | the eSCL status port with `scanner_address` | 443 |
//! | `esci2_port` | the ESC/I-2 port (Bonjour's `_scanner` port is ignored) | 1865 |
//! | `scanner_fingerprint` | the SHA-256 of the scanner's certificate, in hex: first contact must match it | none (trust on first use) |
//! | `scanner_name` | the Bonjour instance name must contain this | `ES-C320W` |
//! | `pin_file` | where the eSCL certificate pin is kept | `~/Library/Application Support/scand/escl-pin.json` |
//! | `shutdown_wait_seconds` | how long a stop waits for a running job (at most 600) | 600 |
//! | `idle_unload_seconds` | `--idle-unload`: how long after the last job the job worker, and with it Apple Vision's model and the engine servers, stays loaded, 0 to 3600 (see [`crate::daemon::process_jobs`]) | 60 |
//! | `max_side_mib` | the largest side, in MiB | 64 |
//! | `max_job_mib` | the largest job (all its side files in the spool; not the pages processing holds in memory: with `page_geometry` `mac` the rendered page, about 1.6 MiB per Letter side at 300 dpi, and with `bleed_through` `remove` the same again for a duplex side whose show-through was removed), in MiB | 4096 |
//! | `max_sides` | the most sides in one job (at most 9999) | 400 |
//! | `scan_deadline_seconds` | the longest one acquisition may take | 1800 |
//! | `min_free_mib` | the least free space on the spool's disk, checked before and during a scan | 1024 |
//! | `engine_dir` | `--engine-dir`: the directory of `paddle-serve` and `ovis-serve` for `engine:` readers (absolute) | beside `scand` |
//! | `paddle_max_dpi` | `--paddle-max-dpi`: `engine:paddle` reads crops scaled down to at most this resolution, 50 to 2400 | 200 |
//! | `paddle_min_pixels` | `--paddle-min-pixels`: the minimum input size of `engine:paddle` in pixels, 56448 to 112896 | 112896 (the model's own) |
//! | `paddle_strip_lines` | `--paddle-strip-lines`: `engine:paddle` reads each block as strips of about this many text lines, 0 (off) or 3 to 6; needs `paddle_min_pixels` of at most 56448 | 0 (off) |
//! | `paddle_request_items` | `--paddle-request-items`: the most crops in one `engine:paddle` request, 48 to 256; above 48 the batches that wait together are joined (more throughput, but a failed request loses every crop in it, a hung server is noticed later, and the lane's order is no longer first in, first out) | 48 (one batch, never joined) |
//! | `ovis_max_pixels` | `--ovis-max-pixels`: `engine:ovis` reads pages scaled down to at most this many pixels, 200704 to 16777216 | 4194304 |
//! | `ovis_glyph_px` | `--ovis-glyph-px`: `engine:ovis` reads each page scaled so that its smallest print is this many pixels tall, 0 (off) or 14 to 32 | 0 (off) |
//! | `ovis_compact` | `--ovis-compact`: `engine:ovis` reads each page cropped to its ink with its blank bands shrunk | false |
//! | `ovis_spec` | `--ovis-spec` / `--no-ovis-spec`: `engine:ovis` decodes with speculative decoding, drafting from each page's text from Vision (same text) | true ([`crate::reader::engine::DEFAULT_OVIS_SPEC`]) |
//!
//! # Trust
//!
//! The file steers where the program writes and which scanner it trusts, so
//! it is read only if it is a regular file (opened without following a
//! symlink), owned by this user, not writable by group or others, and at
//! most [`MAX_CONFIG_BYTES`]; its directory must also be owned by this user
//! and not writable by group or others.

use std::ffi::OsString;
use std::fmt;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Value, json};

use crate::blank::{MAX_DARK_FRACTION, MAX_THRESHOLD};
use crate::bleed;
use crate::daemon::Timing;
use crate::daemon::jobs::JobSettings;
use crate::discover::{DEFAULT_ESCI2_PORT, DEFAULT_ESCL_PORT};
use crate::escl::pin::{Fingerprint, parse_fingerprint, to_hex};
use crate::geometry::StandardSize;
use crate::namegen::{self, InputMode, NameContext, NameInput, NameModel};
use crate::notify::NotifyMode;
use crate::orient;
use crate::pageimage;
use crate::pipeline::DEFAULT_WORKERS;
use crate::pipeline::cli::{MAX_WORKERS, parse_tiebreaks};
use crate::publish::{check_private_dir, current_uid, read_regular_nofollow};
use crate::reader::engine::{
    DEFAULT_OVIS_COMPACT, DEFAULT_OVIS_GLYPH_PX, DEFAULT_OVIS_MAX_PIXELS, DEFAULT_OVIS_SPEC,
    DEFAULT_PADDLE_MAX_DPI, DEFAULT_PADDLE_MIN_PIXELS, DEFAULT_PADDLE_STRIP_LINES, EngineOptions,
    MAX_OVIS_GLYPH_PX, MAX_OVIS_MAX_PIXELS, MAX_PADDLE_MAX_DPI, MAX_PADDLE_MIN_PIXELS,
    MAX_PADDLE_STRIP_LINES, MIN_OVIS_GLYPH_PX, MIN_OVIS_MAX_PIXELS, MIN_PADDLE_MAX_DPI,
    MIN_PADDLE_MIN_PIXELS, MIN_PADDLE_STRIP_LINES,
};
use crate::reader::engine::{
    DEFAULT_PADDLE_REQUEST_ITEMS, MAX_PADDLE_REQUEST_ITEMS, MIN_PADDLE_REQUEST_ITEMS,
};
use crate::reader::{
    DEFAULT_TIMEOUT, MAX_TIMEOUT_SECS, MIN_TIMEOUT_SECS, Reader, ReaderSpec, SpecOptions, distinct,
    parse_spec_with_engines,
};
use crate::scan::acquire::{
    ADF_DPIS, DEFAULT_IDLE_POLL_MS, IDLE_POLL_MS, JPEG_QUALITIES, JPEG_QUALITY, RequestExtras,
    parse_adf_flags, parse_para_extra,
};
use crate::scan::cli::DEFAULT_DPI;
use crate::scan::job::{BlankCheck, OnFailure, PageGeometry};
use crate::spool::{MAX_SIDE_INDEX, SpoolLimits};
use crate::tiebreak::Context;
use crate::vision;

/// The config file, below the home directory.
pub const CONFIG_RELATIVE: &str = "Library/Application Support/scand/config.json";

/// Where PDFs go by default, below the home directory.
const DEFAULT_OUT_DIR: &str = "Desktop";
/// Where job spools go by default, below the home directory.
const DEFAULT_SPOOL_DIR: &str = "Library/Application Support/scand/spool";
/// Where the certificate pin is kept by default, below the home directory.
const DEFAULT_PIN: &str = "Library/Application Support/scand/escl-pin.json";
/// The settle delay when none is configured: the wait after paper is put
/// into a scanner that is already on the network (`DESIGN.md` "Trigger").
const DEFAULT_SETTLE_SECONDS: f64 = 2.0;
/// The wait when the scanner appears with paper already loaded: none.
const DEFAULT_APPEAR_SETTLE_SECONDS: f64 = 0.0;
/// The longest settle delay accepted (either).
const MAX_SETTLE_SECONDS: f64 = 3600.0;
/// The Bonjour instance name of the ES-C320W contains this.
const DEFAULT_SCANNER_NAME: &str = "ES-C320W";
/// How long a stop waits for a running job, in seconds.
const DEFAULT_SHUTDOWN_SECONDS: u64 = 600;
/// The longest stop wait accepted.
pub const MAX_SHUTDOWN_SECONDS: u64 = 600;
/// How long the job worker (Vision's model, the engine servers) stays after
/// the last job, in seconds: loading takes a few seconds and happens while
/// the next job's scan runs, so this can be short.
pub const DEFAULT_IDLE_UNLOAD_SECONDS: u64 = 60;
/// The longest idle time accepted (an hour).
pub const MAX_IDLE_UNLOAD_SECONDS: u64 = 3600;
/// The `notify` value of the failure-only notices (the default).
pub const NOTIFY_FAILURES: &str = "failures";
/// The largest config file read.
pub const MAX_CONFIG_BYTES: u64 = 256 * 1024;
/// The largest value accepted for a MiB limit (1 TiB).
const MAX_MIB: u64 = 1 << 20;
/// The longest acquisition deadline accepted (a day).
const MAX_DEADLINE_SECONDS: u64 = 86_400;

/// Why a configuration is refused.
#[derive(Debug, PartialEq, Eq)]
pub enum ConfigError {
    /// The file could not be read.
    Read {
        path: PathBuf,
        kind: std::io::ErrorKind,
    },
    /// The file is not JSON.
    Json(String),
    /// The JSON is not an object.
    NotObject,
    /// A key this version does not know.
    UnknownKey(String),
    /// A value of the wrong type or out of range.
    Value { key: String, why: String },
    /// A flag problem.
    Flag(String),
    /// There is no home directory for a default.
    NoHome,
    /// The file (or its directory) is not one this program may trust.
    Untrusted { path: PathBuf, why: String },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read { path, kind } => write!(f, "{}: cannot read ({kind})", path.display()),
            Self::Untrusted { path, why } => {
                write!(f, "{}: the config file is refused: {why}", path.display())
            }
            Self::Json(why) => write!(f, "the config file is not valid JSON: {why}"),
            Self::NotObject => f.write_str("the config file must hold one JSON object"),
            Self::UnknownKey(key) => write!(f, "unknown config key {key:?}"),
            Self::Value { key, why } => write!(f, "config key {key:?}: {why}"),
            Self::Flag(why) => f.write_str(why),
            Self::NoHome => f.write_str("there is no home directory (HOME is not set)"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Settings as given, each possibly absent: one layer of the configuration.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Raw {
    pub readers: Option<Vec<String>>,
    pub tiebreaks: Option<Vec<String>>,
    pub tiebreak_context: Option<String>,
    pub tiebreak_omissions: Option<bool>,
    pub orientation: Option<String>,
    pub out_dir: Option<PathBuf>,
    pub spool_dir: Option<PathBuf>,
    pub dpi: Option<u32>,
    pub page_geometry: Option<String>,
    pub paper_size: Option<String>,
    pub scanner_jpeg_quality: Option<u64>,
    pub scanner_adf_flags: Option<Vec<String>>,
    pub scanner_para_extra: Option<String>,
    pub scanner_idle_poll_ms: Option<u64>,
    pub status_poll_during_scan: Option<bool>,
    pub settle_seconds: Option<f64>,
    pub appear_settle_seconds: Option<f64>,
    pub notify: Option<NotifyMode>,
    pub progress: Option<bool>,
    pub workers: Option<usize>,
    pub reader_timeout_seconds: Option<u64>,
    pub allow_remote_readers: Option<bool>,
    pub name_model: Option<String>,
    pub name_context: Option<String>,
    pub name_timeout_seconds: Option<u64>,
    pub name_input: Option<String>,
    pub blank_check: Option<String>,
    pub blank_threshold: Option<f64>,
    pub on_failure: Option<String>,
    pub keep_spool: Option<bool>,
    pub strict: Option<bool>,
    pub allow_damaged_vision: Option<bool>,
    pub recover_missed: Option<bool>,
    pub bleed_through: Option<String>,
    pub pdf_images: Option<String>,
    pub pdf_edges: Option<String>,
    pub vision_timeout_seconds: Option<u64>,
    pub scanner_address: Option<String>,
    pub escl_port: Option<u16>,
    pub esci2_port: Option<u16>,
    pub scanner_fingerprint: Option<String>,
    pub scanner_name: Option<String>,
    pub pin_file: Option<PathBuf>,
    pub shutdown_wait_seconds: Option<u64>,
    pub idle_unload_seconds: Option<u64>,
    pub max_side_mib: Option<u64>,
    pub max_job_mib: Option<u64>,
    pub max_sides: Option<u64>,
    pub scan_deadline_seconds: Option<u64>,
    pub min_free_mib: Option<u64>,
    pub engine_dir: Option<PathBuf>,
    pub paddle_max_dpi: Option<u64>,
    pub paddle_min_pixels: Option<u64>,
    pub paddle_strip_lines: Option<u64>,
    pub paddle_request_items: Option<u64>,
    pub ovis_max_pixels: Option<u64>,
    pub ovis_glyph_px: Option<u64>,
    pub ovis_compact: Option<bool>,
    pub ovis_spec: Option<bool>,
}

/// Every key the file knows, in the order the printed form lists them.
const KNOWN_KEYS: [&str; 59] = [
    "readers",
    "tiebreaks",
    "tiebreak_context",
    "tiebreak_omissions",
    "orientation",
    "out_dir",
    "spool_dir",
    "dpi",
    "page_geometry",
    "paper_size",
    "scanner_jpeg_quality",
    "scanner_adf_flags",
    "scanner_para_extra",
    "scanner_idle_poll_ms",
    "status_poll_during_scan",
    "settle_seconds",
    "appear_settle_seconds",
    "notify",
    "progress",
    "workers",
    "reader_timeout_seconds",
    "allow_remote_readers",
    "name_model",
    "name_context",
    "name_timeout_seconds",
    "name_input",
    "blank_check",
    "blank_threshold",
    "on_failure",
    "keep_spool",
    "strict",
    "allow_damaged_vision",
    "recover_missed",
    "bleed_through",
    "pdf_images",
    "pdf_edges",
    "vision_timeout_seconds",
    "scanner_address",
    "escl_port",
    "esci2_port",
    "scanner_fingerprint",
    "scanner_name",
    "pin_file",
    "shutdown_wait_seconds",
    "idle_unload_seconds",
    "max_side_mib",
    "max_job_mib",
    "max_sides",
    "scan_deadline_seconds",
    "min_free_mib",
    "engine_dir",
    "paddle_max_dpi",
    "paddle_min_pixels",
    "paddle_strip_lines",
    "paddle_request_items",
    "ovis_max_pixels",
    "ovis_glyph_px",
    "ovis_compact",
    "ovis_spec",
];

fn bad(key: &str, why: impl Into<String>) -> ConfigError {
    ConfigError::Value {
        key: key.to_owned(),
        why: why.into(),
    }
}

fn as_strings(key: &str, v: &Value) -> Result<Vec<String>, ConfigError> {
    let items = v
        .as_array()
        .ok_or_else(|| bad(key, "must be a list of strings"))?;
    items
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| bad(key, "must be a list of strings"))
        })
        .collect()
}

fn as_string(key: &str, v: &Value) -> Result<String, ConfigError> {
    v.as_str()
        .map(str::to_owned)
        .ok_or_else(|| bad(key, "must be a string"))
}

fn as_bool(key: &str, v: &Value) -> Result<bool, ConfigError> {
    v.as_bool().ok_or_else(|| bad(key, "must be true or false"))
}

/// `notify`: `true`, `false` or exactly `"failures"`.
fn as_notify(key: &str, v: &Value) -> Result<NotifyMode, ConfigError> {
    match v {
        Value::Bool(true) => Ok(NotifyMode::Full),
        Value::Bool(false) => Ok(NotifyMode::Off),
        Value::String(word) if word == NOTIFY_FAILURES => Ok(NotifyMode::Failures),
        _ => Err(bad(
            key,
            format!("must be true, false or \"{NOTIFY_FAILURES}\""),
        )),
    }
}

/// `notify` as the file writes it.
fn notify_json(mode: NotifyMode) -> Value {
    match mode {
        NotifyMode::Off => json!(false),
        NotifyMode::Failures => json!(NOTIFY_FAILURES),
        NotifyMode::Full => json!(true),
    }
}

fn as_uint(key: &str, v: &Value) -> Result<u64, ConfigError> {
    v.as_u64().ok_or_else(|| bad(key, "must be a whole number"))
}

fn as_number(key: &str, v: &Value) -> Result<f64, ConfigError> {
    v.as_f64().ok_or_else(|| bad(key, "must be a number"))
}

fn as_port(key: &str, v: &Value) -> Result<u16, ConfigError> {
    u16::try_from(as_uint(key, v)?).map_err(|_| bad(key, "must be a port number from 1 to 65535"))
}

impl Raw {
    /// Read the config file's text.
    ///
    /// # Errors
    /// [`ConfigError`] for text that is not a JSON object, an unknown key, or
    /// a value of the wrong type.
    pub fn from_json(text: &str) -> Result<Self, ConfigError> {
        let value: Value =
            serde_json::from_str(text).map_err(|e| ConfigError::Json(e.to_string()))?;
        let Value::Object(map) = value else {
            return Err(ConfigError::NotObject);
        };
        if let Some(key) = map.keys().find(|k| !KNOWN_KEYS.contains(&k.as_str())) {
            return Err(ConfigError::UnknownKey(key.clone()));
        }
        let mut raw = Self::default();
        for (key, v) in &map {
            let key = key.as_str();
            match key {
                "readers" => raw.readers = Some(as_strings(key, v)?),
                "tiebreaks" => raw.tiebreaks = Some(as_strings(key, v)?),
                "tiebreak_context" => raw.tiebreak_context = Some(as_string(key, v)?),
                "tiebreak_omissions" => raw.tiebreak_omissions = Some(as_bool(key, v)?),
                "orientation" => raw.orientation = Some(as_string(key, v)?),
                "out_dir" => raw.out_dir = Some(PathBuf::from(as_string(key, v)?)),
                "spool_dir" => raw.spool_dir = Some(PathBuf::from(as_string(key, v)?)),
                "dpi" => {
                    raw.dpi = Some(
                        u32::try_from(as_uint(key, v)?)
                            .map_err(|_| bad(key, "is not a resolution"))?,
                    );
                }
                "page_geometry" => raw.page_geometry = Some(as_string(key, v)?),
                "paper_size" => raw.paper_size = Some(as_string(key, v)?),
                "scanner_jpeg_quality" => raw.scanner_jpeg_quality = Some(as_uint(key, v)?),
                "scanner_adf_flags" => raw.scanner_adf_flags = Some(as_strings(key, v)?),
                "scanner_para_extra" => raw.scanner_para_extra = Some(as_string(key, v)?),
                "scanner_idle_poll_ms" => raw.scanner_idle_poll_ms = Some(as_uint(key, v)?),
                "status_poll_during_scan" => raw.status_poll_during_scan = Some(as_bool(key, v)?),
                "settle_seconds" => raw.settle_seconds = Some(as_number(key, v)?),
                "appear_settle_seconds" => raw.appear_settle_seconds = Some(as_number(key, v)?),
                "notify" => raw.notify = Some(as_notify(key, v)?),
                "progress" => raw.progress = Some(as_bool(key, v)?),
                "workers" => {
                    raw.workers = Some(
                        usize::try_from(as_uint(key, v)?).map_err(|_| bad(key, "is too large"))?,
                    );
                }
                "reader_timeout_seconds" => raw.reader_timeout_seconds = Some(as_uint(key, v)?),
                "allow_remote_readers" => raw.allow_remote_readers = Some(as_bool(key, v)?),
                "name_context" => raw.name_context = Some(as_string(key, v)?),
                "name_timeout_seconds" => raw.name_timeout_seconds = Some(as_uint(key, v)?),
                "name_input" => raw.name_input = Some(as_string(key, v)?),
                "vision_timeout_seconds" => raw.vision_timeout_seconds = Some(as_uint(key, v)?),
                "blank_check" => raw.blank_check = Some(as_string(key, v)?),
                "blank_threshold" => raw.blank_threshold = Some(as_number(key, v)?),
                "on_failure" => raw.on_failure = Some(as_string(key, v)?),
                "keep_spool" => raw.keep_spool = Some(as_bool(key, v)?),
                "strict" => raw.strict = Some(as_bool(key, v)?),
                "allow_damaged_vision" => raw.allow_damaged_vision = Some(as_bool(key, v)?),
                "recover_missed" => raw.recover_missed = Some(as_bool(key, v)?),
                "bleed_through" => raw.bleed_through = Some(as_string(key, v)?),
                "pdf_images" => raw.pdf_images = Some(as_string(key, v)?),
                "pdf_edges" => raw.pdf_edges = Some(as_string(key, v)?),
                // The printed form writes "not set" as null.
                "scanner_address" | "scanner_fingerprint" | "engine_dir" if v.is_null() => {}
                // An explicit null means "no model"; only a missing key takes
                // the default.
                "name_model" if v.is_null() => raw.name_model = Some(namegen::NO_MODEL.to_owned()),
                "name_model" => raw.name_model = Some(as_string(key, v)?),
                "scanner_address" => raw.scanner_address = Some(as_string(key, v)?),
                "scanner_fingerprint" => raw.scanner_fingerprint = Some(as_string(key, v)?),
                "escl_port" => raw.escl_port = Some(as_port(key, v)?),
                "esci2_port" => raw.esci2_port = Some(as_port(key, v)?),
                "scanner_name" => raw.scanner_name = Some(as_string(key, v)?),
                "pin_file" => raw.pin_file = Some(PathBuf::from(as_string(key, v)?)),
                "shutdown_wait_seconds" => raw.shutdown_wait_seconds = Some(as_uint(key, v)?),
                "idle_unload_seconds" => raw.idle_unload_seconds = Some(as_uint(key, v)?),
                "max_side_mib" => raw.max_side_mib = Some(as_uint(key, v)?),
                "max_job_mib" => raw.max_job_mib = Some(as_uint(key, v)?),
                "max_sides" => raw.max_sides = Some(as_uint(key, v)?),
                "scan_deadline_seconds" => raw.scan_deadline_seconds = Some(as_uint(key, v)?),
                "min_free_mib" => raw.min_free_mib = Some(as_uint(key, v)?),
                "engine_dir" => raw.engine_dir = Some(PathBuf::from(as_string(key, v)?)),
                "paddle_max_dpi" => raw.paddle_max_dpi = Some(as_uint(key, v)?),
                "paddle_min_pixels" => raw.paddle_min_pixels = Some(as_uint(key, v)?),
                "paddle_strip_lines" => raw.paddle_strip_lines = Some(as_uint(key, v)?),
                "paddle_request_items" => raw.paddle_request_items = Some(as_uint(key, v)?),
                "ovis_max_pixels" => raw.ovis_max_pixels = Some(as_uint(key, v)?),
                "ovis_glyph_px" => raw.ovis_glyph_px = Some(as_uint(key, v)?),
                "ovis_compact" => raw.ovis_compact = Some(as_bool(key, v)?),
                "ovis_spec" => raw.ovis_spec = Some(as_bool(key, v)?),
                _ => return Err(ConfigError::UnknownKey(key.to_owned())),
            }
        }
        Ok(raw)
    }

    /// `self` with every setting `over` has replacing `self`'s.
    #[must_use]
    pub fn overlaid(self, over: Raw) -> Self {
        Self {
            readers: over.readers.or(self.readers),
            tiebreaks: over.tiebreaks.or(self.tiebreaks),
            tiebreak_context: over.tiebreak_context.or(self.tiebreak_context),
            tiebreak_omissions: over.tiebreak_omissions.or(self.tiebreak_omissions),
            orientation: over.orientation.or(self.orientation),
            out_dir: over.out_dir.or(self.out_dir),
            spool_dir: over.spool_dir.or(self.spool_dir),
            dpi: over.dpi.or(self.dpi),
            page_geometry: over.page_geometry.or(self.page_geometry),
            paper_size: over.paper_size.or(self.paper_size),
            scanner_jpeg_quality: over.scanner_jpeg_quality.or(self.scanner_jpeg_quality),
            scanner_adf_flags: over.scanner_adf_flags.or(self.scanner_adf_flags),
            scanner_para_extra: over.scanner_para_extra.or(self.scanner_para_extra),
            scanner_idle_poll_ms: over.scanner_idle_poll_ms.or(self.scanner_idle_poll_ms),
            status_poll_during_scan: over
                .status_poll_during_scan
                .or(self.status_poll_during_scan),
            settle_seconds: over.settle_seconds.or(self.settle_seconds),
            appear_settle_seconds: over.appear_settle_seconds.or(self.appear_settle_seconds),
            notify: over.notify.or(self.notify),
            progress: over.progress.or(self.progress),
            workers: over.workers.or(self.workers),
            reader_timeout_seconds: over.reader_timeout_seconds.or(self.reader_timeout_seconds),
            allow_remote_readers: over.allow_remote_readers.or(self.allow_remote_readers),
            name_model: over.name_model.or(self.name_model),
            name_context: over.name_context.or(self.name_context),
            name_timeout_seconds: over.name_timeout_seconds.or(self.name_timeout_seconds),
            name_input: over.name_input.or(self.name_input),
            blank_check: over.blank_check.or(self.blank_check),
            blank_threshold: over.blank_threshold.or(self.blank_threshold),
            on_failure: over.on_failure.or(self.on_failure),
            keep_spool: over.keep_spool.or(self.keep_spool),
            strict: over.strict.or(self.strict),
            allow_damaged_vision: over.allow_damaged_vision.or(self.allow_damaged_vision),
            recover_missed: over.recover_missed.or(self.recover_missed),
            bleed_through: over.bleed_through.or(self.bleed_through),
            pdf_images: over.pdf_images.or(self.pdf_images),
            pdf_edges: over.pdf_edges.or(self.pdf_edges),
            vision_timeout_seconds: over.vision_timeout_seconds.or(self.vision_timeout_seconds),
            scanner_address: over.scanner_address.or(self.scanner_address),
            escl_port: over.escl_port.or(self.escl_port),
            esci2_port: over.esci2_port.or(self.esci2_port),
            scanner_fingerprint: over.scanner_fingerprint.or(self.scanner_fingerprint),
            scanner_name: over.scanner_name.or(self.scanner_name),
            pin_file: over.pin_file.or(self.pin_file),
            shutdown_wait_seconds: over.shutdown_wait_seconds.or(self.shutdown_wait_seconds),
            idle_unload_seconds: over.idle_unload_seconds.or(self.idle_unload_seconds),
            max_side_mib: over.max_side_mib.or(self.max_side_mib),
            max_job_mib: over.max_job_mib.or(self.max_job_mib),
            max_sides: over.max_sides.or(self.max_sides),
            scan_deadline_seconds: over.scan_deadline_seconds.or(self.scan_deadline_seconds),
            min_free_mib: over.min_free_mib.or(self.min_free_mib),
            engine_dir: over.engine_dir.or(self.engine_dir),
            paddle_max_dpi: over.paddle_max_dpi.or(self.paddle_max_dpi),
            paddle_min_pixels: over.paddle_min_pixels.or(self.paddle_min_pixels),
            paddle_strip_lines: over.paddle_strip_lines.or(self.paddle_strip_lines),
            paddle_request_items: over.paddle_request_items.or(self.paddle_request_items),
            ovis_max_pixels: over.ovis_max_pixels.or(self.ovis_max_pixels),
            ovis_glyph_px: over.ovis_glyph_px.or(self.ovis_glyph_px),
            ovis_compact: over.ovis_compact.or(self.ovis_compact),
            ovis_spec: over.ovis_spec.or(self.ovis_spec),
        }
    }
}

/// What `scand daemon` was asked, besides settings.
#[derive(Debug, Clone, PartialEq)]
pub struct DaemonArgs {
    /// `--config FILE`: required to exist.
    pub config: Option<PathBuf>,
    pub print_config: bool,
    pub observe_only: bool,
    /// `--duration SECS`: stop by itself after this long.
    pub duration: Option<Duration>,
    /// `--log-file FILE`: the file the daemon's standard error goes to (the
    /// agent sets it up), which the daemon rotates by size.
    pub log_file: Option<PathBuf>,
    /// The settings the flags gave.
    pub flags: Raw,
}

/// Parse the arguments after `daemon`.
///
/// # Errors
/// [`ConfigError::Flag`] naming the offending option.
#[allow(clippy::too_many_lines)] // one flat table of options
pub fn parse_flags(args: &[OsString]) -> Result<DaemonArgs, ConfigError> {
    let flag = |why: String| ConfigError::Flag(why);
    let mut out = DaemonArgs {
        config: None,
        print_config: false,
        observe_only: false,
        duration: None,
        log_file: None,
        flags: Raw::default(),
    };
    let (mut notify, mut no_notify) = (false, false);
    let mut readers: Vec<String> = Vec::new();
    let mut tiebreaks: Vec<String> = Vec::new();
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let Some(option) = arg.to_str() else {
            return Err(flag("an argument is not valid UTF-8".to_owned()));
        };
        if !option.starts_with("--") {
            return Err(flag(format!("unexpected argument {option:?}")));
        }
        // The text after an option.
        let mut value = || -> Result<String, ConfigError> {
            let value = rest
                .next()
                .ok_or_else(|| flag(format!("{option} needs a value")))?;
            crate::pipeline::cli::check_value(option, value).map_err(flag)?;
            value
                .to_str()
                .map(str::to_owned)
                .ok_or_else(|| flag(format!("{option}: the value is not valid UTF-8")))
        };
        let number = |text: &str| -> Result<f64, ConfigError> {
            text.parse::<f64>()
                .ok()
                .filter(|n| n.is_finite())
                .ok_or_else(|| flag(format!("{option} needs a number, got {text:?}")))
        };
        let whole = |text: &str| -> Result<u64, ConfigError> {
            text.parse::<u64>()
                .map_err(|_| flag(format!("{option} needs a whole number, got {text:?}")))
        };
        let f = &mut out.flags;
        match option {
            "--config" => once(&mut out.config, option, PathBuf::from(value()?))?,
            "--print-config" => out.print_config = true,
            "--observe-only" => out.observe_only = true,
            "--duration" => {
                let text = value()?;
                let secs = whole(&text)?;
                if secs == 0 {
                    return Err(flag(format!("{option} needs at least 1 second")));
                }
                once(&mut out.duration, option, Duration::from_secs(secs))?;
            }
            "--scanner-address" => once(&mut f.scanner_address, option, value()?)?,
            "--scanner-fingerprint" => once(&mut f.scanner_fingerprint, option, value()?)?,
            "--escl-port" => {
                let port = u16::try_from(whole(&value()?)?)
                    .map_err(|_| flag(format!("{option} is not a port number")))?;
                once(&mut f.escl_port, option, port)?;
            }
            "--esci2-port" => {
                let port = u16::try_from(whole(&value()?)?)
                    .map_err(|_| flag(format!("{option} is not a port number")))?;
                once(&mut f.esci2_port, option, port)?;
            }
            "--settle" => once(&mut f.settle_seconds, option, number(&value()?)?)?,
            "--appear-settle" => once(&mut f.appear_settle_seconds, option, number(&value()?)?)?,
            "--notify" => notify = true,
            "--no-notify" => no_notify = true,
            "--scanner-name" => once(&mut f.scanner_name, option, value()?)?,
            "--pin-file" => once(&mut f.pin_file, option, PathBuf::from(value()?))?,
            "--shutdown-wait" => once(&mut f.shutdown_wait_seconds, option, whole(&value()?)?)?,
            "--idle-unload" => once(&mut f.idle_unload_seconds, option, whole(&value()?)?)?,
            "--log-file" => once(&mut out.log_file, option, PathBuf::from(value()?))?,
            "--dpi" => {
                let dpi = u32::try_from(whole(&value()?)?)
                    .map_err(|_| flag(format!("{option} is not a resolution")))?;
                once(&mut f.dpi, option, dpi)?;
            }
            "--out-dir" => once(&mut f.out_dir, option, PathBuf::from(value()?))?,
            "--spool-dir" => once(&mut f.spool_dir, option, PathBuf::from(value()?))?,
            "--reader" => readers.push(value()?),
            "--tiebreak" => tiebreaks.push(value()?),
            "--tiebreak-context" => once(&mut f.tiebreak_context, option, value()?)?,
            "--tiebreak-omissions" => f.tiebreak_omissions = Some(true),
            "--orientation" => once(&mut f.orientation, option, value()?)?,
            "--workers" => {
                let n = usize::try_from(whole(&value()?)?)
                    .ok()
                    .filter(|n| (1..=MAX_WORKERS).contains(n))
                    .ok_or_else(|| flag(format!("{option} must be from 1 to {MAX_WORKERS}")))?;
                once(&mut f.workers, option, n)?;
            }
            "--reader-timeout" => once(&mut f.reader_timeout_seconds, option, whole(&value()?)?)?,
            "--allow-remote-readers" => f.allow_remote_readers = Some(true),
            "--name-model" => once(&mut f.name_model, option, value()?)?,
            "--name-context" => once(&mut f.name_context, option, value()?)?,
            "--name-timeout" => once(&mut f.name_timeout_seconds, option, whole(&value()?)?)?,
            "--name-input" => once(&mut f.name_input, option, value()?)?,
            "--keep-spool" => f.keep_spool = Some(true),
            "--on-failure" => once(&mut f.on_failure, option, value()?)?,
            "--blank-check" => once(&mut f.blank_check, option, value()?)?,
            "--blank-threshold" => once(&mut f.blank_threshold, option, number(&value()?)?)?,
            "--strict" => f.strict = Some(true),
            "--allow-damaged-vision" => f.allow_damaged_vision = Some(true),
            "--recover-missed" | "--no-recover-missed" => {
                f.recover_missed = crate::missed::flag(option, f.recover_missed).map_err(flag)?;
            }
            "--bleed-through" => once(&mut f.bleed_through, option, value()?)?,
            "--pdf-images" => once(&mut f.pdf_images, option, value()?)?,
            "--pdf-edges" => once(&mut f.pdf_edges, option, value()?)?,
            "--vision-timeout" => once(&mut f.vision_timeout_seconds, option, whole(&value()?)?)?,
            "--engine-dir" => once(&mut f.engine_dir, option, PathBuf::from(value()?))?,
            "--paddle-max-dpi" => once(&mut f.paddle_max_dpi, option, whole(&value()?)?)?,
            "--paddle-min-pixels" => once(&mut f.paddle_min_pixels, option, whole(&value()?)?)?,
            "--paddle-strip-lines" => once(&mut f.paddle_strip_lines, option, whole(&value()?)?)?,
            "--paddle-request-items" => {
                once(&mut f.paddle_request_items, option, whole(&value()?)?)?;
            }
            "--ovis-max-pixels" => once(&mut f.ovis_max_pixels, option, whole(&value()?)?)?,
            "--ovis-glyph-px" => once(&mut f.ovis_glyph_px, option, whole(&value()?)?)?,
            "--ovis-compact" => f.ovis_compact = Some(true),
            "--ovis-spec" | "--no-ovis-spec" => {
                f.ovis_spec =
                    crate::reader::engine::spec_flag(option, f.ovis_spec).map_err(flag)?;
            }
            other => return Err(flag(format!("unknown option {other}"))),
        }
    }
    if notify && no_notify {
        return Err(flag(
            "--notify and --no-notify cannot be used together".to_owned(),
        ));
    }
    if notify {
        out.flags.notify = Some(NotifyMode::Full);
    } else if no_notify {
        out.flags.notify = Some(NotifyMode::Off);
    }
    if !readers.is_empty() {
        out.flags.readers = Some(readers);
    }
    if !tiebreaks.is_empty() {
        out.flags.tiebreaks = Some(tiebreaks);
    }
    Ok(out)
}

/// Set a single-value option; a second occurrence is an error.
fn once<T>(slot: &mut Option<T>, option: &str, value: T) -> Result<(), ConfigError> {
    if slot.replace(value).is_some() {
        return Err(ConfigError::Flag(format!("{option} was given twice")));
    }
    Ok(())
}

/// The readers, and the tiebreak tiers, of a configuration, built.
type ReaderLists = (Vec<Box<dyn Reader>>, Vec<Box<dyn Reader>>);

/// The effective configuration.
// One field per setting, as in the file; the on/off settings are plain flags.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub readers: Vec<String>,
    pub tiebreaks: Vec<String>,
    pub tiebreak_context: Context,
    /// Ask the tiebreaker about lone omissions (`tiebreak_omissions`).
    pub tiebreak_omissions: bool,
    pub orientation: orient::Setting,
    pub out_dir: PathBuf,
    pub spool_dir: PathBuf,
    pub dpi: u32,
    /// Who finds, straightens and fits each sheet (`page_geometry`).
    pub page_geometry: PageGeometry,
    /// The paper the scan area and, with [`PageGeometry::Mac`], the pages
    /// are sized for (`paper_size`).
    pub paper_size: StandardSize,
    /// The JPEG quality the scanner compresses each side at, 1 to 100
    /// (`scanner_jpeg_quality`).
    pub scanner_jpeg_quality: u16,
    /// Further codes for the `#ADF` run of the scan request, checked
    /// (`scanner_adf_flags`; diagnostic).
    pub scanner_adf_flags: Vec<String>,
    /// Further tokens appended to the scan request, checked
    /// (`scanner_para_extra`; diagnostic).
    pub scanner_para_extra: String,
    /// The wait between `IMG ` polls that bring nothing
    /// (`scanner_idle_poll_ms`; diagnostic).
    pub scanner_idle_poll: Duration,
    /// Whether the daemon asks the scanner for its status while a job runs
    /// (`status_poll_during_scan`; diagnostic).
    pub status_poll_during_scan: bool,
    /// The wait after paper is put into a scanner already on the network.
    pub settle: Duration,
    /// The wait after the scanner appears with paper already loaded.
    pub appear_settle: Duration,
    /// Which notices reach Notification Centre.
    pub notify: NotifyMode,
    /// The menu bar progress item: the job worker observes progress when it
    /// is on ([`crate::progress`]) and shows it through its helper
    /// ([`crate::progress::display`]).
    pub progress: bool,
    pub workers: usize,
    pub reader_timeout: Duration,
    pub allow_remote_readers: bool,
    /// The reader spec of the model that writes titles; `None`: off.
    pub name_model: Option<String>,
    pub name_context: NameContext,
    pub name_timeout: Duration,
    /// What the naming and shortening requests to Apple's model carry.
    pub name_input: InputMode,
    pub blank_check: BlankCheck,
    pub blank_threshold: f64,
    pub on_failure: OnFailure,
    pub keep_spool: bool,
    pub strict: bool,
    /// Process jobs even when Vision's compiled model stays damaged after
    /// the repairs (with a warning), instead of refusing them.
    pub allow_damaged_vision: bool,
    /// Add the words Vision missed ([`crate::missed`]).
    pub recover_missed: bool,
    /// Remove the bleed-through of a sheet's other side ([`crate::bleed`]).
    pub bleed_through: bleed::Setting,
    /// How each page's picture is stored in the PDF ([`crate::pageimage`]).
    pub pdf_images: pageimage::Level,
    /// How the inks of layered pages draw the edges of strokes
    /// ([`pageimage::Edge`]).
    pub pdf_edges: pageimage::Edge,
    /// The configurable part of each Vision read's limit
    /// ([`crate::vision::watch`]).
    pub vision_timeout: Duration,
    /// The scanner's numeric address (skips Bonjour).
    pub scanner_address: Option<IpAddr>,
    /// The eSCL status port with `scanner_address` (443).
    pub escl_port: u16,
    /// The ESC/I-2 port (1865), on the address whose certificate was
    /// verified.
    pub esci2_port: u16,
    /// The certificate the scanner must present on first contact.
    pub scanner_fingerprint: Option<Fingerprint>,
    pub scanner_name: String,
    pub pin_file: PathBuf,
    pub shutdown_wait: Duration,
    /// How long the job worker stays after the last job.
    pub idle_unload: Duration,
    pub limits: SpoolLimits,
    /// The directory of the engine server programs; `None`: beside `scand`.
    pub engine_dir: Option<PathBuf>,
    /// The home folder the defaults were resolved below: also where the
    /// `engine:` readers' default model folders and `~/` are (not a key of
    /// the file; `scand install --home DIR` resolves below DIR). Only an
    /// absolute path: an empty or relative home is `None`.
    pub home: Option<PathBuf>,
    /// The resolution cap of `engine:paddle`, in dots per inch.
    pub paddle_max_dpi: u32,
    /// The minimum input size of `engine:paddle`, in pixels.
    pub paddle_min_pixels: u32,
    /// The target number of text lines in one strip of an `engine:paddle`
    /// block; 0: no strips.
    pub paddle_strip_lines: u32,
    /// The most crops in one `engine:paddle` request (48, one batch, by
    /// default).
    pub paddle_request_items: u32,
    /// The pixel budget of one `engine:ovis` page.
    pub ovis_max_pixels: u64,
    /// The height in pixels of the smallest print of an `engine:ovis` page at
    /// the model's input; 0: off.
    pub ovis_glyph_px: u32,
    /// Whether `engine:ovis` pages are cropped to their ink with their blank
    /// bands shrunk.
    pub ovis_compact: bool,
    /// Whether `engine:ovis` decodes with speculative decoding, drafting
    /// from each page's text from Vision.
    pub ovis_spec: bool,
}

/// Whether `ip` may be configured as the scanner's address: a unicast
/// address (not unspecified, multicast, broadcast or IPv4-mapped), and not an
/// IPv6 link-local one, which needs an interface to be reached.
#[must_use]
pub fn usable_configured_address(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => !(v4.is_unspecified() || v4.is_multicast() || v4.is_broadcast()),
        IpAddr::V6(v6) => {
            !(v6.is_unspecified()
                || v6.is_multicast()
                || v6.to_ipv4_mapped().is_some()
                || v6.is_unicast_link_local())
        }
    }
}

impl Config {
    /// Fill the defaults (below `home`) into `raw` and check every value.
    ///
    /// # Errors
    /// [`ConfigError::Value`] naming the key; [`ConfigError::NoHome`] if a
    /// default needs a home directory and `home` is `None`.
    pub fn resolve(raw: Raw, home: Option<&Path>) -> Result<Self, ConfigError> {
        Self::resolve_providing(raw, home, &[])
    }

    /// [`Config::resolve`] as `scand install --dry-run` checks the
    /// configuration an install would run with: the models of `provided`,
    /// which its model step reports an install would provide, count as in
    /// their default folders ([`EngineOptions::provided`]).
    ///
    /// # Errors
    /// As [`Config::resolve`].
    #[allow(clippy::too_many_lines)] // one check per key
    pub fn resolve_providing(
        raw: Raw,
        home: Option<&Path>,
        provided: &[crate::models::Provided],
    ) -> Result<Self, ConfigError> {
        let below_home = |relative: &str| -> Result<PathBuf, ConfigError> {
            home.map(|h| h.join(relative)).ok_or(ConfigError::NoHome)
        };
        let absolute = |key: &str, given: Option<PathBuf>, default: &str| match given {
            Some(path) if path.is_absolute() => Ok(path),
            Some(_) => Err(bad(key, "must be an absolute path")),
            None => below_home(default),
        };
        let out_dir = absolute("out_dir", raw.out_dir, DEFAULT_OUT_DIR)?;
        let spool_dir = absolute("spool_dir", raw.spool_dir, DEFAULT_SPOOL_DIR)?;
        let pin_file = absolute("pin_file", raw.pin_file, DEFAULT_PIN)?;

        let dpi = raw.dpi.unwrap_or(DEFAULT_DPI);
        if !ADF_DPIS.contains(&dpi) {
            return Err(bad("dpi", "must be 200, 300 or 600"));
        }
        let scanner_jpeg_quality = raw
            .scanner_jpeg_quality
            .map_or(Some(JPEG_QUALITY), |q| u16::try_from(q).ok())
            .filter(|q| JPEG_QUALITIES.contains(q))
            .ok_or_else(|| {
                bad(
                    "scanner_jpeg_quality",
                    format!(
                        "must be from {} to {}",
                        JPEG_QUALITIES.start(),
                        JPEG_QUALITIES.end()
                    ),
                )
            })?;
        let page_geometry = raw
            .page_geometry
            .as_deref()
            .map_or(Ok(PageGeometry::default()), PageGeometry::parse)
            .map_err(|why| bad("page_geometry", why))?;
        let paper_size = raw
            .paper_size
            .as_deref()
            .map_or(Ok(StandardSize::Letter), StandardSize::parse)
            .map_err(|why| bad("paper_size", why))?;
        let scanner_adf_flags = raw.scanner_adf_flags.unwrap_or_default();
        parse_adf_flags(&scanner_adf_flags).map_err(|why| bad("scanner_adf_flags", why))?;
        let scanner_para_extra = raw.scanner_para_extra.unwrap_or_default();
        parse_para_extra(&scanner_para_extra).map_err(|why| bad("scanner_para_extra", why))?;
        let scanner_idle_poll_ms = raw.scanner_idle_poll_ms.unwrap_or(DEFAULT_IDLE_POLL_MS);
        if !IDLE_POLL_MS.contains(&scanner_idle_poll_ms) {
            return Err(bad(
                "scanner_idle_poll_ms",
                format!(
                    "must be from {} to {}",
                    IDLE_POLL_MS.start(),
                    IDLE_POLL_MS.end()
                ),
            ));
        }
        let settle_seconds = raw.settle_seconds.unwrap_or(DEFAULT_SETTLE_SECONDS);
        if !(settle_seconds.is_finite()
            && settle_seconds > 0.0
            && settle_seconds <= MAX_SETTLE_SECONDS)
        {
            return Err(bad(
                "settle_seconds",
                format!("must be more than 0 and at most {MAX_SETTLE_SECONDS}"),
            ));
        }
        let appear_settle_seconds = raw
            .appear_settle_seconds
            .unwrap_or(DEFAULT_APPEAR_SETTLE_SECONDS);
        if !(appear_settle_seconds.is_finite()
            && (0.0..=MAX_SETTLE_SECONDS).contains(&appear_settle_seconds))
        {
            return Err(bad(
                "appear_settle_seconds",
                format!("must be from 0 to {MAX_SETTLE_SECONDS}"),
            ));
        }
        let workers = raw.workers.unwrap_or(DEFAULT_WORKERS);
        if !(1..=MAX_WORKERS).contains(&workers) {
            return Err(bad("workers", format!("must be from 1 to {MAX_WORKERS}")));
        }
        let timeout_seconds = raw
            .reader_timeout_seconds
            .unwrap_or(DEFAULT_TIMEOUT.as_secs());
        if !(MIN_TIMEOUT_SECS..=MAX_TIMEOUT_SECS).contains(&timeout_seconds) {
            return Err(bad(
                "reader_timeout_seconds",
                format!("must be from {MIN_TIMEOUT_SECS} to {MAX_TIMEOUT_SECS}"),
            ));
        }
        let vision_timeout_seconds = raw
            .vision_timeout_seconds
            .unwrap_or(vision::watch::DEFAULT_TIMEOUT_SECONDS);
        if !(vision::watch::MIN_TIMEOUT_SECONDS..=vision::watch::MAX_TIMEOUT_SECONDS)
            .contains(&vision_timeout_seconds)
        {
            return Err(bad(
                "vision_timeout_seconds",
                format!(
                    "must be from {} to {}",
                    vision::watch::MIN_TIMEOUT_SECONDS,
                    vision::watch::MAX_TIMEOUT_SECONDS
                ),
            ));
        }
        let name_timeout_seconds = raw
            .name_timeout_seconds
            .unwrap_or_else(|| namegen::default_timeout(raw.name_model.as_deref()).as_secs());
        if !(namegen::MIN_TIMEOUT_SECS..=namegen::MAX_TIMEOUT_SECS).contains(&name_timeout_seconds)
        {
            return Err(bad(
                "name_timeout_seconds",
                format!(
                    "must be from {} to {}",
                    namegen::MIN_TIMEOUT_SECS,
                    namegen::MAX_TIMEOUT_SECS
                ),
            ));
        }
        let name_context = match raw.name_context.as_deref() {
            None => NameContext::default(),
            Some(text) => text.parse().map_err(|e: String| bad("name_context", e))?,
        };
        let name_input = match raw.name_input.as_deref() {
            None => InputMode::default(),
            Some(text) => text.parse().map_err(|e: String| bad("name_input", e))?,
        };
        let blank_check = match raw.blank_check.as_deref() {
            None => BlankCheck::default(),
            Some(text) => BlankCheck::parse(text).map_err(|e| bad("blank_check", e))?,
        };
        let blank_threshold = raw.blank_threshold.unwrap_or(MAX_DARK_FRACTION);
        if !(blank_threshold.is_finite() && (0.0..=MAX_THRESHOLD).contains(&blank_threshold)) {
            return Err(bad(
                "blank_threshold",
                format!("must be a fraction from 0 to {MAX_THRESHOLD}"),
            ));
        }
        let on_failure = match raw.on_failure.as_deref() {
            None | Some("publish-partial") => OnFailure::PublishPartial,
            Some("keep-spool") => OnFailure::KeepSpool,
            Some(_) => {
                return Err(bad(
                    "on_failure",
                    "must be \"publish-partial\" or \"keep-spool\"",
                ));
            }
        };
        let tiebreak_context = match raw.tiebreak_context.as_deref() {
            None => Context::default(),
            Some(text) => text
                .parse()
                .map_err(|e: String| bad("tiebreak_context", e))?,
        };
        let orientation = match raw.orientation.as_deref() {
            None => orient::Setting::default(),
            Some(text) => orient::Setting::parse(text).map_err(|e| bad("orientation", e))?,
        };
        let bleed_through = match raw.bleed_through.as_deref() {
            None => bleed::Setting::default(),
            Some(text) => bleed::Setting::parse(text).map_err(|e| bad("bleed_through", e))?,
        };
        let pdf_images = match raw.pdf_images.as_deref() {
            None => pageimage::Level::default(),
            Some(text) => pageimage::Level::parse(text).map_err(|e| bad("pdf_images", e))?,
        };
        let pdf_edges = match raw.pdf_edges.as_deref() {
            None => pageimage::Edge::default(),
            Some(text) => pageimage::Edge::parse(text).map_err(|e| bad("pdf_edges", e))?,
        };
        let scanner_address = match raw.scanner_address {
            None => None,
            Some(text) => {
                let ip = text
                    .parse::<IpAddr>()
                    .ok()
                    .filter(|ip| usable_configured_address(*ip))
                    .ok_or_else(|| {
                        bad(
                            "scanner_address",
                            "must be a numeric unicast IP address (no host name; \
                             an IPv6 link-local address is not accepted)",
                        )
                    })?;
                Some(ip)
            }
        };
        let scanner_fingerprint = match raw.scanner_fingerprint {
            None => None,
            Some(text) => Some(parse_fingerprint(&text).ok_or_else(|| {
                bad(
                    "scanner_fingerprint",
                    "must be the certificate's SHA-256 as 64 hex digits (colons allowed)",
                )
            })?),
        };
        let mib = |key: &str, given: Option<u64>, default: u64| -> Result<u64, ConfigError> {
            let value = given.unwrap_or(default >> 20);
            if !(1..=MAX_MIB).contains(&value) {
                return Err(bad(key, format!("must be from 1 to {MAX_MIB}")));
            }
            Ok(value << 20)
        };
        let defaults = SpoolLimits::default();
        let max_sides = raw.max_sides.unwrap_or(defaults.sides as u64);
        if !(1..=MAX_SIDE_INDEX as u64).contains(&max_sides) {
            return Err(bad(
                "max_sides",
                format!("must be from 1 to {MAX_SIDE_INDEX}"),
            ));
        }
        let deadline = raw
            .scan_deadline_seconds
            .unwrap_or(defaults.deadline.as_secs());
        if !(1..=MAX_DEADLINE_SECONDS).contains(&deadline) {
            return Err(bad(
                "scan_deadline_seconds",
                format!("must be from 1 to {MAX_DEADLINE_SECONDS}"),
            ));
        }
        let limits = SpoolLimits {
            side_bytes: mib("max_side_mib", raw.max_side_mib, defaults.side_bytes)?,
            job_bytes: mib("max_job_mib", raw.max_job_mib, defaults.job_bytes)?,
            sides: usize::try_from(max_sides).unwrap_or(defaults.sides),
            deadline: Duration::from_secs(deadline),
            min_free_bytes: mib("min_free_mib", raw.min_free_mib, defaults.min_free_bytes)?,
        };
        let port = |key: &str, given: Option<u16>, default: u16| match given.unwrap_or(default) {
            0 => Err(bad(key, "must be a port number from 1 to 65535")),
            p => Ok(p),
        };
        let escl_port = port("escl_port", raw.escl_port, DEFAULT_ESCL_PORT)?;
        let esci2_port = port("esci2_port", raw.esci2_port, DEFAULT_ESCI2_PORT)?;
        let scanner_name = raw
            .scanner_name
            .unwrap_or_else(|| DEFAULT_SCANNER_NAME.to_owned());
        if scanner_name.trim().is_empty() {
            return Err(bad("scanner_name", "must not be empty"));
        }
        let shutdown_seconds = raw
            .shutdown_wait_seconds
            .unwrap_or(DEFAULT_SHUTDOWN_SECONDS);
        if !(1..=MAX_SHUTDOWN_SECONDS).contains(&shutdown_seconds) {
            return Err(bad(
                "shutdown_wait_seconds",
                format!("must be from 1 to {MAX_SHUTDOWN_SECONDS}"),
            ));
        }
        let idle_unload_seconds = raw
            .idle_unload_seconds
            .unwrap_or(DEFAULT_IDLE_UNLOAD_SECONDS);
        if idle_unload_seconds > MAX_IDLE_UNLOAD_SECONDS {
            return Err(bad(
                "idle_unload_seconds",
                format!("must be from 0 to {MAX_IDLE_UNLOAD_SECONDS}"),
            ));
        }
        let engine_dir = match raw.engine_dir {
            Some(path) if !path.is_absolute() => {
                return Err(bad("engine_dir", "must be an absolute path"));
            }
            given => given,
        };
        let paddle_max_dpi = raw
            .paddle_max_dpi
            .map_or(Some(DEFAULT_PADDLE_MAX_DPI), |d| u32::try_from(d).ok())
            .filter(|d| (MIN_PADDLE_MAX_DPI..=MAX_PADDLE_MAX_DPI).contains(d))
            .ok_or_else(|| {
                bad(
                    "paddle_max_dpi",
                    format!("must be from {MIN_PADDLE_MAX_DPI} to {MAX_PADDLE_MAX_DPI}"),
                )
            })?;
        let paddle_min_pixels = raw
            .paddle_min_pixels
            .map_or(Some(DEFAULT_PADDLE_MIN_PIXELS), |p| u32::try_from(p).ok())
            .filter(|p| (MIN_PADDLE_MIN_PIXELS..=MAX_PADDLE_MIN_PIXELS).contains(p))
            .ok_or_else(|| {
                bad(
                    "paddle_min_pixels",
                    format!("must be from {MIN_PADDLE_MIN_PIXELS} to {MAX_PADDLE_MIN_PIXELS}"),
                )
            })?;
        let paddle_strip_lines = raw
            .paddle_strip_lines
            .map_or(Some(DEFAULT_PADDLE_STRIP_LINES), |n| u32::try_from(n).ok())
            .filter(|n| *n == 0 || (MIN_PADDLE_STRIP_LINES..=MAX_PADDLE_STRIP_LINES).contains(n))
            .ok_or_else(|| {
                bad(
                    "paddle_strip_lines",
                    format!(
                        "must be 0 (off) or from {MIN_PADDLE_STRIP_LINES} to {MAX_PADDLE_STRIP_LINES}"
                    ),
                )
            })?;
        let paddle_request_items = raw
            .paddle_request_items
            .map_or(Some(DEFAULT_PADDLE_REQUEST_ITEMS), |n| {
                u32::try_from(n).ok()
            })
            .filter(|n| (MIN_PADDLE_REQUEST_ITEMS..=MAX_PADDLE_REQUEST_ITEMS).contains(n))
            .ok_or_else(|| {
                bad(
                    "paddle_request_items",
                    format!(
                        "must be from {MIN_PADDLE_REQUEST_ITEMS} to {MAX_PADDLE_REQUEST_ITEMS}"
                    ),
                )
            })?;
        let ovis_max_pixels = raw.ovis_max_pixels.unwrap_or(DEFAULT_OVIS_MAX_PIXELS);
        if !(MIN_OVIS_MAX_PIXELS..=MAX_OVIS_MAX_PIXELS).contains(&ovis_max_pixels) {
            return Err(bad(
                "ovis_max_pixels",
                format!("must be from {MIN_OVIS_MAX_PIXELS} to {MAX_OVIS_MAX_PIXELS}"),
            ));
        }
        let ovis_glyph_px = raw
            .ovis_glyph_px
            .map_or(Some(DEFAULT_OVIS_GLYPH_PX), |n| u32::try_from(n).ok())
            .filter(|n| *n == 0 || (MIN_OVIS_GLYPH_PX..=MAX_OVIS_GLYPH_PX).contains(n))
            .ok_or_else(|| {
                bad(
                    "ovis_glyph_px",
                    format!("must be 0 (off) or from {MIN_OVIS_GLYPH_PX} to {MAX_OVIS_GLYPH_PX}"),
                )
            })?;

        let config = Self {
            readers: raw.readers.unwrap_or_default(),
            tiebreaks: raw.tiebreaks.unwrap_or_default(),
            tiebreak_context,
            tiebreak_omissions: raw.tiebreak_omissions.unwrap_or(false),
            orientation,
            out_dir,
            spool_dir,
            dpi,
            page_geometry,
            paper_size,
            scanner_jpeg_quality,
            scanner_adf_flags,
            scanner_para_extra,
            scanner_idle_poll: Duration::from_millis(scanner_idle_poll_ms),
            status_poll_during_scan: raw.status_poll_during_scan.unwrap_or(true),
            settle: Duration::from_secs_f64(settle_seconds),
            appear_settle: Duration::from_secs_f64(appear_settle_seconds),
            notify: raw.notify.unwrap_or(NotifyMode::DEFAULT),
            progress: raw.progress.unwrap_or(true),
            workers,
            reader_timeout: Duration::from_secs(timeout_seconds),
            allow_remote_readers: raw.allow_remote_readers.unwrap_or(false),
            name_model: raw
                .name_model
                .or_else(|| Some(namegen::DEFAULT_MODEL.to_owned())),
            name_context,
            name_timeout: Duration::from_secs(name_timeout_seconds),
            name_input,
            blank_check,
            blank_threshold,
            on_failure,
            keep_spool: raw.keep_spool.unwrap_or(false),
            strict: raw.strict.unwrap_or(false),
            allow_damaged_vision: raw.allow_damaged_vision.unwrap_or(false),
            recover_missed: raw.recover_missed.unwrap_or(crate::missed::ON_BY_DEFAULT),
            bleed_through,
            pdf_images,
            pdf_edges,
            vision_timeout: Duration::from_secs(vision_timeout_seconds),
            scanner_address,
            escl_port,
            esci2_port,
            scanner_fingerprint,
            scanner_name,
            pin_file,
            shutdown_wait: Duration::from_secs(shutdown_seconds),
            idle_unload: Duration::from_secs(idle_unload_seconds),
            limits,
            engine_dir,
            // An empty or relative home is no home: the engine readers then
            // say that there is no home to find a default model in.
            home: home.filter(|h| h.is_absolute()).map(Path::to_path_buf),
            paddle_max_dpi,
            paddle_min_pixels,
            paddle_strip_lines,
            paddle_request_items,
            ovis_max_pixels,
            ovis_glyph_px,
            ovis_compact: raw.ovis_compact.unwrap_or(DEFAULT_OVIS_COMPACT),
            ovis_spec: raw.ovis_spec.unwrap_or(DEFAULT_OVIS_SPEC),
        };
        config
            .engine_options()
            .check()
            .map_err(|why| bad("paddle_strip_lines", why))?;
        // The reader specs are checked now, so a bad one is found at start-up
        // and not at the first scan.
        config.reader_lists_providing(provided)?;
        config.build_name_model()?;
        Ok(config)
    }

    /// The model that writes titles, built from its spec: `None` when
    /// `name_model` is `none` (an explicit `null` in the file reads as
    /// `none`; a missing key is `apple`) or `name_context` is `none`. The
    /// spec is `apple`, `none` or has the readers' grammar and remote-host
    /// rule. Its requests carry what `name_input` says.
    fn build_name_model(&self) -> Result<Option<NameModel>, ConfigError> {
        namegen::build(
            self.name_model.as_deref(),
            self.name_context,
            self.name_timeout,
            self.allow_remote_readers,
        )
        .map(|model| model.map(|m| m.with_input(NameInput::from_setting(self.name_input))))
        .map_err(|e| bad("name_model", e.to_string()))
    }

    fn spec_options(&self) -> SpecOptions {
        SpecOptions {
            timeout: self.reader_timeout,
            allow_remote: self.allow_remote_readers,
        }
    }

    fn engine_options(&self) -> EngineOptions {
        EngineOptions {
            dir: self.engine_dir.clone(),
            home: self.home.clone(),
            paddle_max_dpi: self.paddle_max_dpi,
            paddle_min_pixels: self.paddle_min_pixels,
            paddle_strip_lines: self.paddle_strip_lines,
            paddle_request_items: self.paddle_request_items,
            ovis_max_pixels: self.ovis_max_pixels,
            ovis_glyph_px: self.ovis_glyph_px,
            ovis_compact: self.ovis_compact,
            ovis_spec: self.ovis_spec,
            provided: Vec::new(),
        }
    }

    /// The readers and tiebreak tiers, built from their specs.
    fn reader_lists(&self) -> Result<ReaderLists, ConfigError> {
        self.reader_lists_providing(&[])
    }

    /// [`Config::reader_lists`] with the models of `provided` counted as in
    /// their default folders ([`Config::resolve_providing`]).
    fn reader_lists_providing(
        &self,
        provided: &[crate::models::Provided],
    ) -> Result<ReaderLists, ConfigError> {
        let options = self.spec_options();
        let engines = EngineOptions {
            provided: provided.to_vec(),
            ..self.engine_options()
        };
        let specs = self
            .readers
            .iter()
            .map(|spec| parse_spec_with_engines(spec, &options, &engines))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| bad("readers", e.to_string()))?;
        distinct(&specs).map_err(|e| bad("readers", e.to_string()))?;
        let tiebreaks =
            parse_tiebreaks(&self.tiebreaks, &options).map_err(|e| bad("tiebreaks", e))?;
        Ok((specs.iter().map(ReaderSpec::build).collect(), tiebreaks))
    }

    /// The configuration as JSON text, in the file's own format.
    #[must_use]
    pub fn to_json(&self) -> String {
        let path = |p: &Path| json!(p.to_string_lossy());
        // Two `json!` calls: one with every key passes the macro's recursion
        // limit.
        let mut object = json!({
            "readers": self.readers,
            "tiebreaks": self.tiebreaks,
            "tiebreak_context": self.tiebreak_context.to_string(),
            "tiebreak_omissions": self.tiebreak_omissions,
            "orientation": self.orientation.to_string(),
            "out_dir": path(&self.out_dir),
            "spool_dir": path(&self.spool_dir),
            "dpi": self.dpi,
            "page_geometry": self.page_geometry.name(),
            "paper_size": self.paper_size.name(),
            "scanner_jpeg_quality": self.scanner_jpeg_quality,
            "scanner_adf_flags": self.scanner_adf_flags,
            "scanner_para_extra": self.scanner_para_extra,
            "scanner_idle_poll_ms": self.scanner_idle_poll.as_millis(),
            "status_poll_during_scan": self.status_poll_during_scan,
            "settle_seconds": self.settle.as_secs_f64(),
            "appear_settle_seconds": self.appear_settle.as_secs_f64(),
            "notify": notify_json(self.notify),
            "progress": self.progress,
            "workers": self.workers,
            "reader_timeout_seconds": self.reader_timeout.as_secs(),
            "allow_remote_readers": self.allow_remote_readers,
            "name_model": self.name_model,
            "name_context": self.name_context.to_string(),
            "name_timeout_seconds": self.name_timeout.as_secs(),
            "name_input": self.name_input.to_string(),
            "blank_check": self.blank_check.name(),
            "blank_threshold": self.blank_threshold,
            "on_failure": match self.on_failure {
                OnFailure::PublishPartial => "publish-partial",
                OnFailure::KeepSpool => "keep-spool",
            },
            "keep_spool": self.keep_spool,
            "strict": self.strict,
            "allow_damaged_vision": self.allow_damaged_vision,
            "recover_missed": self.recover_missed,
            "bleed_through": self.bleed_through.to_string(),
            "pdf_images": self.pdf_images.name(),
            "pdf_edges": self.pdf_edges.name(),
            "vision_timeout_seconds": self.vision_timeout.as_secs(),
        });
        let rest = json!({
            "scanner_address": self.scanner_address.map(|ip| ip.to_string()),
            "escl_port": self.escl_port,
            "esci2_port": self.esci2_port,
            "scanner_fingerprint": self.scanner_fingerprint.as_ref().map(to_hex),
            "scanner_name": self.scanner_name,
            "pin_file": path(&self.pin_file),
            "shutdown_wait_seconds": self.shutdown_wait.as_secs(),
            "idle_unload_seconds": self.idle_unload.as_secs(),
            "max_side_mib": self.limits.side_bytes >> 20,
            "max_job_mib": self.limits.job_bytes >> 20,
            "max_sides": self.limits.sides,
            "scan_deadline_seconds": self.limits.deadline.as_secs(),
            "min_free_mib": self.limits.min_free_bytes >> 20,
            "engine_dir": self.engine_dir.as_deref().map(path),
            "paddle_max_dpi": self.paddle_max_dpi,
            "paddle_min_pixels": self.paddle_min_pixels,
            "paddle_strip_lines": self.paddle_strip_lines,
            "paddle_request_items": self.paddle_request_items,
            "ovis_max_pixels": self.ovis_max_pixels,
            "ovis_glyph_px": self.ovis_glyph_px,
            "ovis_compact": self.ovis_compact,
            "ovis_spec": self.ovis_spec,
        });
        if let (Some(first), serde_json::Value::Object(rest)) = (object.as_object_mut(), rest) {
            first.extend(rest);
        }
        let mut text = serde_json::to_string_pretty(&object).unwrap_or_default();
        text.push('\n');
        text
    }

    /// The loop's timing.
    #[must_use]
    pub fn timing(&self) -> Timing {
        Timing {
            settle: self.settle,
            appear_settle: self.appear_settle,
            poll_during_scan: self.status_poll_during_scan,
            shutdown_wait: self.shutdown_wait,
            ..Timing::default()
        }
    }

    /// The settings of one job: the readers are built from their specs.
    ///
    /// # Errors
    /// [`ConfigError::Value`] for a reader spec that does not parse.
    pub fn job_settings(&self) -> Result<JobSettings, ConfigError> {
        let (readers, tiebreaks) = self.reader_lists()?;
        let name_model = self.build_name_model()?;
        Ok(JobSettings {
            out_dir: self.out_dir.clone(),
            spool_dir: self.spool_dir.clone(),
            dpi: self.dpi,
            page_geometry: self.page_geometry,
            paper_size: self.paper_size,
            scanner_jpeg_quality: self.scanner_jpeg_quality,
            scanner_extras: RequestExtras {
                adf_flags: parse_adf_flags(&self.scanner_adf_flags)
                    .map_err(|why| bad("scanner_adf_flags", why))?,
                para_extra: parse_para_extra(&self.scanner_para_extra)
                    .map_err(|why| bad("scanner_para_extra", why))?,
            },
            scanner_idle_poll: self.scanner_idle_poll,
            keep_spool: self.keep_spool,
            on_failure: self.on_failure,
            blank_threshold: self.blank_threshold,
            blank_check: self.blank_check,
            workers: self.workers,
            strict: self.strict,
            readers,
            tiebreaks,
            tiebreak_context: self.tiebreak_context,
            tiebreak_omissions: self.tiebreak_omissions,
            orientation: self.orientation,
            recover_missed: self.recover_missed,
            bleed_through: self.bleed_through,
            pdf_images: self.pdf_images,
            pdf_edges: self.pdf_edges,
            read_drawings: &pageimage::verify::read_by_vision,
            name_model,
            limits: self.limits,
        })
    }
}

/// Load the layers and resolve them: defaults, the file, the flags.
///
/// The file is `args.config` (which must exist) or the default path below
/// `home` (which may be missing).
///
/// # Errors
/// [`ConfigError`].
pub fn load(args: &DaemonArgs, home: Option<&Path>) -> Result<Config, ConfigError> {
    load_as(args, home, current_uid())
}

/// [`load`] as the user `uid` (the file and its directory must be theirs).
///
/// # Errors
/// [`ConfigError`].
pub fn load_as(args: &DaemonArgs, home: Option<&Path>, uid: u32) -> Result<Config, ConfigError> {
    load_providing_as(args, home, uid, &[])
}

/// [`load`] as `scand install --dry-run` checks the configuration an
/// install would run with: the models of `provided` count as in their
/// default folders ([`Config::resolve_providing`]).
///
/// # Errors
/// [`ConfigError`].
pub fn load_providing(
    args: &DaemonArgs,
    home: Option<&Path>,
    provided: &[crate::models::Provided],
) -> Result<Config, ConfigError> {
    load_providing_as(args, home, current_uid(), provided)
}

fn load_providing_as(
    args: &DaemonArgs,
    home: Option<&Path>,
    uid: u32,
    provided: &[crate::models::Provided],
) -> Result<Config, ConfigError> {
    let file = match (&args.config, home) {
        (Some(path), _) => Some((path.clone(), true)),
        (None, Some(home)) => Some((home.join(CONFIG_RELATIVE), false)),
        (None, None) => None,
    };
    let from_file = match file {
        None => Raw::default(),
        Some((path, required)) => match read_trusted(&path, uid) {
            Ok(text) => Raw::from_json(&text)?,
            Err(ReadError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound && !required => {
                Raw::default()
            }
            Err(ReadError::Io(e)) => {
                return Err(ConfigError::Read {
                    path,
                    kind: e.kind(),
                });
            }
            Err(ReadError::Untrusted(why)) => return Err(ConfigError::Untrusted { path, why }),
        },
    };
    Config::resolve_providing(from_file.overlaid(args.flags.clone()), home, provided)
}

/// The configuration file at `path` (which must exist), read and parsed as
/// [`load`] reads it, with the same checks and the same refusals (an
/// untrusted file or folder, text that is not UTF-8, JSON that is not a
/// configuration), but not resolved: what `scand install` reads before the
/// models that the file's readers need are there.
///
/// # Errors
/// As [`load`] for that file.
pub fn read_raw(path: &Path) -> Result<Raw, ConfigError> {
    match read_trusted(path, current_uid()) {
        Ok(text) => Raw::from_json(&text),
        Err(ReadError::Io(e)) => Err(ConfigError::Read {
            path: path.to_path_buf(),
            kind: e.kind(),
        }),
        Err(ReadError::Untrusted(why)) => Err(ConfigError::Untrusted {
            path: path.to_path_buf(),
            why,
        }),
    }
}

enum ReadError {
    Io(std::io::Error),
    Untrusted(String),
}

/// The config file's text, if the file and its directory pass the checks of
/// the module documentation.
fn read_trusted(path: &Path, uid: u32) -> Result<String, ReadError> {
    let untrusted = |e: std::io::Error| match e.kind() {
        std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::InvalidData => {
            ReadError::Untrusted(e.to_string())
        }
        _ => ReadError::Io(e),
    };
    // A missing file is not judged; a missing directory means a missing file.
    let meta = std::fs::symlink_metadata(path).map_err(ReadError::Io)?;
    if meta.file_type().is_symlink() {
        return Err(ReadError::Untrusted(
            "it is reached through a symbolic link".to_owned(),
        ));
    }
    let dir = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    check_private_dir(dir, uid).map_err(untrusted)?;
    let file = crate::publish::open_regular_nofollow(path, MAX_CONFIG_BYTES).map_err(untrusted)?;
    let meta = file.metadata().map_err(ReadError::Io)?;
    {
        use std::os::unix::fs::MetadataExt;
        if meta.uid() != uid {
            return Err(ReadError::Untrusted(format!(
                "owned by user id {}, not by this user ({uid})",
                meta.uid()
            )));
        }
        if meta.mode() & 0o022 != 0 {
            return Err(ReadError::Untrusted(format!(
                "writable by group or others (mode {:o}); run chmod go-w on it",
                meta.mode() & 0o7777
            )));
        }
    }
    drop(file);
    let bytes = read_regular_nofollow(path, MAX_CONFIG_BYTES).map_err(untrusted)?;
    String::from_utf8(bytes).map_err(|_| ReadError::Untrusted("it is not UTF-8 text".to_owned()))
}

#[cfg(test)]
mod tests;
