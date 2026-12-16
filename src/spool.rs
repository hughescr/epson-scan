//! The job spool: every page side on disk before any OCR (`DESIGN.md`
//! "Document flow", step 2, and its failure rule "Scanned pages are never
//! lost").
//!
//! One job, one directory `ROOT/<job-id>`, created fresh (a directory that
//! already exists is refused, even an empty one) with mode 0700 below a root
//! that must be owned by this user and not writable by group or others.
//! Inside:
//!
//! * `side-NNNN.jpg`, one per completed side, `NNNN` the side's 1-based index
//!   in the order the scanner started the pages (so page order is fixed:
//!   sheet 1 front, sheet 1 back, sheet 2 front, ...). A side is written to
//!   `side-NNNN.jpg.part` as its data arrives and renamed to its final name
//!   only when the page ended, the data starts with the JPEG start marker and
//!   ends with the end marker, its frame header is within the pixel limits,
//!   and the bytes are on disk (`fsync`). A name without `.part` therefore
//!   always holds a complete JPEG. A failure in the middle of a side deletes
//!   its `.part` file.
//! * `manifest.json`, rewritten atomically (temporary file, `fsync`, rename,
//!   directory `fsync`) whenever it changes. Format version 2: job id, start
//!   time (local, RFC 3339), the scan parameters, who made the job (`daemon`
//!   or `manual`), where its document goes and under which name, its failure
//!   policy and keep-spool flag, the job's phase and failure kind, its state
//!   (`open`, or the terminal `held`, `all-blank`, `published`), how many
//!   processing attempts have not ended, the chosen base name and its source
//!   (`base_name`, `name_source`: `explicit`, `model` or `default`, and for a
//!   model's name the document's source it named, `document_source`, read
//!   from `name_sender` in a manifest written before the key was renamed;
//!   recorded before anything is staged, optional so that a version 2
//!   manifest written before these fields existed still reads; a `scand`
//!   from before `document_source` ignores that key, so a job it finishes is
//!   published under the title alone, without the source), the scanner's make and model
//!   as it reported them (`scanner`, optional), the publish intent (the name
//!   about to be taken and the PDF's SHA-256 and length), the published path,
//!   and per side its index, sheet, face (`front` or `back`), byte length,
//!   `complete` and `blank`. Apart from a base name, source and paths that a
//!   model wrote from the first page (`name_source` `model`), it holds counts and
//!   kinds only, never text from a page. A side's file name is never stored:
//!   it is derived from its index.
//!
//! * `name-page.jpg` ([`NAME_IMAGE`]), only while a job with Apple's name
//!   model and `--name-input image+text` (the default) names its document:
//!   the first page's picture
//!   as it reads upright, for Apple's name model. It is deleted when naming
//!   ends; one a crash left is deleted when the job is reopened.
//!
//! All files are created exclusively with mode 0600, and every rename or
//! create that matters is followed by an `fsync` of the directory, in commit
//! order: a side's rename before the manifest that records it.
//!
//! # Reopening a job ([`Spool::open`])
//!
//! A directory an earlier run left is trusted only after checks: it is a
//! directory owned by this user and not writable by group or others, its
//! manifest is a regular file (not a symlink) of at most
//! [`MAX_MANIFEST_BYTES`], the manifest's job id is the directory's name,
//! its side records have the indices 1, 2, 3, ... (unique and in range), and
//! every record agrees with the disk: a complete side's file is a regular
//! file of the recorded length. The one file that may be ahead of the
//! manifest is the side renamed just before a crash: a whole JPEG under the
//! final name of a side the manifest still calls incomplete. Anything else
//! that looks like a side (an unexplained `side-NNNN.jpg`, a length that
//! differs, a file that cannot be read) makes the job
//! [`SpoolError::Inconsistent`]: it is preserved whole and reported, never
//! published from and never deleted.
//!
//! # Cleanup ([`Spool::remove`])
//!
//! Only the entries of the verified layout are deleted (the manifest, its
//! temporary file, `name-page.jpg`, `side-NNNN.jpg` and `side-NNNN.jpg.part`
//! for the recorded indices). Anything else stays, and so does the directory, which is then
//! reported by path ([`Cleanup::LeftInPlace`]).
//!
//! # Memory
//!
//! [`Spool`] is the [`ScanSink`]. Each open side holds a [`File`], a byte
//! counter and four bytes of marker bookkeeping: the chunks the session lends
//! it are written straight through, with no buffer (`File` is unbuffered), so
//! nothing in the type can hold a side. A side of any size costs the same
//! memory as an empty one.
//!
//! # Limits
//!
//! [`SpoolLimits`] bounds one acquisition: bytes per side and per job, the
//! number of sides, a deadline from the job's start, and a floor of free
//! space on the spool's filesystem (checked when the job starts and every
//! [`FREE_SPACE_EVERY`] bytes). A limit crossed is a sink error
//! ([`LimitError`]), so the session stops the scan cleanly and releases the
//! scanner; the sides completed before stay.

use std::collections::HashSet;
use std::fmt;
use std::fs::{self, DirBuilder, File};
use std::io::{self, Read, Write};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use chrono::{DateTime, FixedOffset};
use serde_json::{Value, json};

use crate::esci2::session::ScanSink;
use crate::esci2::token::{ImageFormat, PageEnd, PageStart, ParaParams, Side};
use crate::geometry::StandardSize;
use crate::pdf::jpeg::parse_header;
use crate::publish::fault::{self, Point};
use crate::publish::{
    Sha256, check_private_dir, create_private_file, current_uid, ensure_private_dir,
    open_regular_nofollow, read_regular_nofollow, rename_no_replace, sync_dir,
};
use crate::scan::job::{OnFailure, PageGeometry};

/// The temporary name a manifest is written under before it replaces the
/// real one.
const MANIFEST_TEMP: &str = "manifest.json.new";

/// The picture of the first page that Apple's name model is given with
/// `--name-input image+text`, the default ([`Spool::write_name_image`]):
/// written just before naming, deleted after it.
pub const NAME_IMAGE: &str = "name-page.jpg";

/// What the first two bytes of a JPEG are.
const JPEG_START: [u8; 2] = [0xFF, 0xD8];

/// What a complete JPEG ends with (before any zero padding).
const JPEG_END: [u8; 2] = [0xFF, 0xD9];

/// The manifest's file name.
pub const MANIFEST_NAME: &str = "manifest.json";

/// The manifest format version.
pub const MANIFEST_VERSION: u32 = 2;

/// The largest manifest read ([`Spool::open`]) and the largest written (a
/// manifest write refuses to write more), so that no job the spool can hold
/// is unreadable: [`MAX_SIDE_INDEX`] sides at the most
/// bytes one side's record can take ([`MAX_SIDE_JSON_BYTES`]) plus the most
/// the rest of the manifest can take ([`MAX_HEADER_JSON_BYTES`]).
///
/// Derived, not a round number, because the manifest is pretty-printed and a
/// side's record takes about 150 to 190 bytes: a job of 9,999 sides (the
/// configurable most) is 1.4 MB with realistic values and 2.0 MB with every
/// value at its widest. Both parts are bounded
/// by what the spool accepts, and a test builds the worst manifest (9,999
/// sides with every field at its widest, every header string at its longest)
/// and holds it to this bound with a margin. The writer's refusal is the
/// backstop for what no type bounds (the `failure` text, and `out_dir` and
/// the published path, which only the file system's path length bounds): an
/// over-long manifest is an error at the write, never a job that cannot be
/// reopened.
pub const MAX_MANIFEST_BYTES: u64 =
    MAX_SIDE_INDEX as u64 * MAX_SIDE_JSON_BYTES + MAX_HEADER_JSON_BYTES;

/// The most bytes one side's record takes in the manifest, pretty-printed:
/// the index at most four digits, the sheet and the byte count at their
/// types' widest (a `u32` and a `u64`, wider than any configured limit
/// allows), the back face, and every flag set. Measured at 189 bytes; this
/// leaves 35 more.
pub const MAX_SIDE_JSON_BYTES: u64 = 224;

/// The most bytes everything but the sides takes in the manifest: the output
/// directory, the intent's path and the published path (each at most a path
/// of 4,096 bytes, and a control character takes six bytes escaped), the job
/// id (a file name, 255 bytes), the names (at most
/// [`crate::scan::name::MAX_NAME_BYTES`]), the scanner's label (64
/// characters), the failure kind and the fixed fields. Measured at 82,070
/// bytes for the worst of these; this leaves 49,002 more.
pub const MAX_HEADER_JSON_BYTES: u64 = 128 << 10;

/// The highest side index a file name can carry (`side-9999.jpg`).
pub const MAX_SIDE_INDEX: usize = 9999;

/// Processing attempts that did not end (the program died during them)
/// after which a job is quarantined: left in place, never retried
/// automatically.
pub const MAX_ATTEMPTS: u32 = 2;

/// The widest or tallest side accepted, in pixels.
pub const MAX_SIDE_PIXELS: u32 = 40_000;

/// The most pixels one side may have.
pub const MAX_PIXELS: u64 = 250_000_000;

/// How much of a side is read to find its JPEG frame header.
pub const HEADER_PREFIX: u64 = 1 << 20;

/// How many bytes are written between two checks of the free space.
pub const FREE_SPACE_EVERY: u64 = 16 << 20;

/// Where a job is, as the manifest records it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// The scan is running (or the program died during it).
    Scanning,
    /// The scan ended normally: every side the scanner sent is complete.
    Scanned,
    /// The scan ended early; see [`Manifest::failure`].
    Failed,
}

/// Who made the job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// The background service: start-up recovery may finish it.
    Daemon,
    /// `scand scan`: left for the owner.
    Manual,
}

/// What became of the job, as far as the spool is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    /// Not finished: no document yet (or processing failed and may be tried
    /// again).
    Open,
    /// Kept on purpose (`--keep-spool`, `--on-failure keep-spool`, or a job
    /// with nothing scanned and `--keep-spool`). Terminal.
    Held,
    /// Every side was blank; nothing is published. Terminal.
    AllBlank,
    /// The document is published; only cleanup may be left. Terminal.
    Published,
}

/// Where a job's document goes and what its policies are: recorded when the
/// job is created, so recovery follows the job's own choices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobInfo {
    pub origin: Origin,
    /// The effective output directory (absolute).
    pub out_dir: PathBuf,
    /// The validated document name, if one was given.
    pub name: Option<String>,
    pub on_failure: OnFailure,
    pub keep_spool: bool,
}

/// The name about to be taken by the PDF, with its SHA-256 and length,
/// recorded before it becomes visible. `Debug` shows sizes only: the path
/// may hold a model's name, which is document text.
#[derive(Clone, PartialEq, Eq)]
pub struct PublishIntent {
    pub path: PathBuf,
    pub sha256: Sha256,
    pub bytes: u64,
}

impl std::fmt::Debug for PublishIntent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PublishIntent")
            .field("path_bytes", &self.path.as_os_str().len())
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

/// Where a document's base name came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameSource {
    /// `--name` (or the job's recorded `name`).
    Explicit,
    /// A model's title (`--name-model`): document text, never logged.
    Model,
    /// No description: `YYYY-MM-DD Scan`.
    Default,
}

impl NameSource {
    /// The manifest's word for it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::Model => "model",
            Self::Default => "default",
        }
    }

    fn from_name(name: &str) -> Result<Self, SpoolError> {
        match name {
            "explicit" => Ok(Self::Explicit),
            "model" => Ok(Self::Model),
            "default" => Ok(Self::Default),
            _ => Err(bad("name_source")),
        }
    }
}

/// The document's name as chosen, recorded before anything is staged so that
/// a recovered job publishes under exactly this name and never asks a model
/// again. `base` is the text the source gives: the `--name` for
/// [`NameSource::Explicit`], the description (a model's title) for
/// [`NameSource::Model`], `Scan` for [`NameSource::Default`];
/// `document_source` is the organisation or person a model named as the
/// document's source, if any (only with [`NameSource::Model`]). `source` says
/// where the name came from, `document_source` where the document came from.
/// [`crate::scan::name::file_name`] makes the file name from them and the
/// job's start, which the manifest also keeps. `Debug` shows sizes only: a
/// model's title and source are document text.
#[derive(Clone, PartialEq, Eq)]
pub struct RecordedName {
    pub base: String,
    pub source: NameSource,
    pub document_source: Option<String>,
}

impl std::fmt::Debug for RecordedName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecordedName")
            .field("base_chars", &self.base.chars().count())
            .field("source", &self.source)
            .field(
                "document_source_chars",
                &self.document_source.as_ref().map(|s| s.chars().count()),
            )
            .finish()
    }
}

/// Bounds on one job. See the module documentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpoolLimits {
    pub side_bytes: u64,
    pub job_bytes: u64,
    pub sides: usize,
    /// How long the acquisition may take from the job's start.
    pub deadline: Duration,
    /// The least free space on the spool's filesystem.
    pub min_free_bytes: u64,
}

/// 64 MiB a side.
pub const DEFAULT_SIDE_BYTES: u64 = 64 << 20;
/// 4 GiB a job.
pub const DEFAULT_JOB_BYTES: u64 = 4 << 30;
/// 400 sides.
pub const DEFAULT_SIDES: usize = 400;
/// 30 minutes.
pub const DEFAULT_DEADLINE: Duration = Duration::from_mins(30);
/// 1 GiB.
pub const DEFAULT_MIN_FREE_BYTES: u64 = 1 << 30;

impl Default for SpoolLimits {
    fn default() -> Self {
        Self {
            side_bytes: DEFAULT_SIDE_BYTES,
            job_bytes: DEFAULT_JOB_BYTES,
            sides: DEFAULT_SIDES,
            deadline: DEFAULT_DEADLINE,
            min_free_bytes: DEFAULT_MIN_FREE_BYTES,
        }
    }
}

/// A limit that stopped a scan or refused a side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LimitError {
    /// A side grew past the per-side byte limit.
    SideBytes(u64),
    /// The job grew past the per-job byte limit.
    JobBytes(u64),
    /// More sides than the limit.
    Sides(usize),
    /// The acquisition took longer than the deadline.
    Deadline(Duration),
    /// The spool's filesystem has less free space than the floor.
    FreeSpace { free: u64, floor: u64 },
    /// The side's frame header declares more pixels than allowed.
    Pixels { width: u32, height: u32 },
    /// The side's frame header cannot be read.
    Header(String),
}

impl fmt::Display for LimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SideBytes(max) => write!(f, "a side is larger than the {max}-byte limit"),
            Self::JobBytes(max) => write!(f, "the job is larger than the {max}-byte limit"),
            Self::Sides(max) => write!(f, "the job has more than the {max}-side limit"),
            Self::Deadline(d) => write!(
                f,
                "the scan took longer than the {}-second limit",
                d.as_secs()
            ),
            Self::FreeSpace { free, floor } => write!(
                f,
                "the spool's disk has {free} bytes free, below the {floor}-byte floor"
            ),
            Self::Pixels { width, height } => write!(
                f,
                "a side of {width} x {height} pixels is over the limit \
                 ({MAX_SIDE_PIXELS} pixels a side, {MAX_PIXELS} in all)"
            ),
            Self::Header(why) => write!(f, "a side's JPEG header cannot be read ({why})"),
        }
    }
}

impl std::error::Error for LimitError {}

impl LimitError {
    /// The limit as a sink error, so the session ends the scan cleanly.
    #[must_use]
    pub fn into_io(self) -> io::Error {
        io::Error::other(self)
    }

    /// The limit inside a sink error, if that is what it is.
    #[must_use]
    pub fn from_io(error: &io::Error) -> Option<&Self> {
        error.get_ref().and_then(|e| e.downcast_ref::<Self>())
    }
}

/// Check a JPEG frame header (in `prefix`, the start of the file) against
/// the pixel limits, without decoding anything.
///
/// # Errors
/// [`LimitError::Pixels`] or [`LimitError::Header`].
pub fn check_frame(prefix: &[u8]) -> Result<(u32, u32), LimitError> {
    let info = parse_header(prefix).map_err(|e| LimitError::Header(e.to_string()))?;
    let (width, height) = (info.width, info.height);
    if width > MAX_SIDE_PIXELS
        || height > MAX_SIDE_PIXELS
        || u64::from(width) * u64::from(height) > MAX_PIXELS
    {
        return Err(LimitError::Pixels { width, height });
    }
    Ok((width, height))
}

/// [`check_frame`] on the side file at `path` (its first [`HEADER_PREFIX`]
/// bytes).
///
/// # Errors
/// The limit, or the read's error as [`LimitError::Header`].
pub fn check_side_file(path: &Path, max_bytes: u64) -> Result<(u32, u32), LimitError> {
    let file =
        open_regular_nofollow(path, max_bytes).map_err(|e| LimitError::Header(e.to_string()))?;
    let mut prefix = Vec::new();
    file.take(HEADER_PREFIX)
        .read_to_end(&mut prefix)
        .map_err(|e| LimitError::Header(e.to_string()))?;
    check_frame(&prefix)
}

/// The scan parameters, as the manifest records them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobParams {
    pub dpi: u32,
    /// The scanner's JPEG quality, or `None` for raw rows.
    pub jpeg_quality: Option<u16>,
    pub block_size: u32,
    /// Acquisition area in pixels at `dpi`: x, y, width, height.
    pub area: [u32; 4],
    /// Who places each sheet on its page (`page_geometry`): processing
    /// runs [`crate::geometry`] only for [`PageGeometry::Mac`]. A manifest
    /// written before the key existed reads as [`PageGeometry::Scanner`],
    /// as such a job was processed.
    pub page_geometry: PageGeometry,
    /// The paper size the sheets are placed on with [`PageGeometry::Mac`]
    /// (`paper_size`; Letter when the manifest has none).
    pub paper_size: StandardSize,
}

impl JobParams {
    /// The parameters of a `PARA` request: [`PageGeometry::Scanner`] if it
    /// asks the scanner to straighten or crop, else [`PageGeometry::None`]
    /// (see [`JobParams::with_geometry`]); Letter paper.
    #[must_use]
    pub fn from_para(para: &ParaParams) -> Self {
        Self {
            dpi: para.dpi,
            jpeg_quality: match para.format {
                ImageFormat::Jpeg { quality } => Some(quality),
                ImageFormat::Raw => None,
            },
            block_size: para.block_size,
            area: [para.area.x, para.area.y, para.area.width, para.area.height],
            page_geometry: if para.skew || para.crop {
                PageGeometry::Scanner
            } else {
                PageGeometry::None
            },
            paper_size: StandardSize::Letter,
        }
    }

    /// These parameters with the job's `page_geometry` and `paper_size`.
    #[must_use]
    pub fn with_geometry(self, page_geometry: PageGeometry, paper_size: StandardSize) -> Self {
        Self {
            page_geometry,
            paper_size,
            ..self
        }
    }
}

/// One side of the job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SideRecord {
    /// 1-based, in the order the scanner started the pages.
    pub index: usize,
    /// 1-based sheet number.
    pub sheet: u32,
    pub face: Side,
    /// Bytes received (and, when `complete`, bytes in the file).
    pub bytes: u64,
    /// The page ended and the file is a whole JPEG under its final name.
    pub complete: bool,
    /// The side was dropped as blank.
    pub blank: bool,
    /// It was dropped as blank apart from the other side of its sheet
    /// showing through (`blank` is set too). Absent from a manifest written
    /// before the field existed, and read there as `false`.
    pub show_through: bool,
}

/// The file name of side `index` (`side-0001.jpg`).
#[must_use]
pub fn side_file_name(index: usize) -> String {
    format!("side-{index:04}.jpg")
}

impl SideRecord {
    /// The side's file name inside the job directory, from its index.
    #[must_use]
    pub fn file_name(&self) -> String {
        side_file_name(self.index)
    }
}

/// Which of a job's sides are the two faces of one physical sheet
/// ([`sheet_pairs`]), and which sheets could not be told.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SheetPairs {
    /// Per sheet that pairs: the indices of its front and of its back.
    pub pairs: Vec<(usize, usize)>,
    /// Per sheet that does not: its number and why (a kind, no text).
    pub abstained: Vec<(u32, &'static str)>,
}

/// The sheets of a job (`sides`: every side record, in index order, as the
/// manifest holds them): the one place that says two side records are the
/// opposite faces of one physical sheet, for `scand scan`, the daemon and
/// start-up recovery alike. The spool numbers the sides in the order the
/// scanner starts them and starts a sheet at each front, so a duplex sheet
/// is its front then its back, at consecutive indices. Two records pair only
/// when they carry the same sheet number, one is the front and the other the
/// back, the back's index is the front's plus one, and both are complete. A
/// sheet that does not hold exactly that (one face only, two records of one
/// face, more than two records, the faces out of order or apart, a face that
/// did not complete) pairs nothing; nor does any sheet after the first sheet
/// that is not a front and its back (one face only, a front followed by
/// another front, a back with no front before it), since after such a sheet
/// the sheet numbers no longer say which back lies behind which front (a
/// scan of front 1, front 2, back 1 numbers back 1 as sheet 2's). A simplex
/// job pairs nothing.
#[must_use]
pub fn sheet_pairs(sides: &[SideRecord]) -> SheetPairs {
    let mut out = SheetPairs::default();
    let mut ordered: Vec<&SideRecord> = sides.iter().collect();
    ordered.sort_by_key(|s| s.index);
    let mut lost = false;
    for group in ordered.chunk_by(|a, b| a.sheet == b.sheet) {
        let sheet = group[0].sheet;
        // The same sheet number again, later on, is out of order too.
        let again = ordered.iter().filter(|s| s.sheet == sheet).count() != group.len();
        let why = match group {
            _ if lost => Some("an earlier sheet did not pair"),
            _ if again => Some("its sides are not together"),
            [front, back]
                if front.face == Side::A
                    && back.face == Side::B
                    && back.index == front.index + 1 =>
            {
                (!(front.complete && back.complete)).then_some("a face did not complete")
            }
            [_] => Some("one face only"),
            [a, b] if a.face == b.face => Some("two records of one face"),
            [_, _] => Some("its faces are out of order"),
            _ => Some("more than two records"),
        };
        match why {
            None => out.pairs.push((group[0].index, group[1].index)),
            Some(why) => {
                out.abstained.push((sheet, why));
                // Only a front and its back, one of which did not complete,
                // leave the order known: after a sheet of one face (a back
                // that never came, or did not come in its place) or any
                // other irregular sheet, no back is known to be behind the
                // front it is numbered with.
                let in_order = matches!(group, [front, back] if front.face == Side::A
                    && back.face == Side::B
                    && back.index == front.index + 1);
                lost |= !in_order;
            }
        }
    }
    out
}

/// The manifest's content. `Debug` shows the name, the intent and the
/// published path by their sizes only: each may hold a model's title and
/// source, which are document text.
#[derive(Clone, PartialEq)]
pub struct Manifest {
    pub job_id: String,
    pub started: DateTime<FixedOffset>,
    pub params: JobParams,
    pub info: JobInfo,
    pub phase: Phase,
    /// What ended the scan early: a kind, never document text.
    pub failure: Option<String>,
    pub state: JobState,
    /// Processing attempts begun and not (yet) ended.
    pub attempts: u32,
    /// The chosen base name and where it came from, once it is chosen
    /// (`base_name` and `name_source`; optional, so a version 2 manifest
    /// written before they existed still reads, as `None`).
    pub name: Option<RecordedName>,
    /// The scanner's make and model as the scanner reported them
    /// (`scanner`; optional): the file's `kMDItemWhereFroms`. Learned after
    /// the scan, in a session of its own ([`crate::scan::scanner_name`]), so
    /// a recovered job still has it unless that never ran or failed.
    pub scanner: Option<String>,
    pub intent: Option<PublishIntent>,
    /// The published document's path, once there is one.
    pub published: Option<String>,
    pub sides: Vec<SideRecord>,
}

impl std::fmt::Debug for Manifest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Manifest")
            .field("job_id", &self.job_id)
            .field("started", &self.started)
            .field("params", &self.params)
            .field("info", &self.info)
            .field("phase", &self.phase)
            .field("failure", &self.failure)
            .field("state", &self.state)
            .field("attempts", &self.attempts)
            .field("name", &self.name)
            .field("scanner", &self.scanner)
            .field("intent", &self.intent)
            .field("published_bytes", &self.published.as_ref().map(String::len))
            .field("sides", &self.sides)
            .finish()
    }
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

fn from_hex(text: &str) -> Option<Sha256> {
    if text.len() != 64 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0_u8; 32];
    for (slot, pair) in out.iter_mut().zip(text.as_bytes().chunks(2)) {
        *slot = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
    }
    Some(out)
}

impl Manifest {
    /// The manifest as JSON text.
    #[must_use]
    pub fn to_json(&self) -> String {
        let sides: Vec<Value> = self
            .sides
            .iter()
            .map(|s| {
                let mut side = json!({
                    "index": s.index,
                    "sheet": s.sheet,
                    "face": match s.face { Side::A => "front", Side::B => "back" },
                    "bytes": s.bytes,
                    "complete": s.complete,
                    // Always written: a scand from before `show_through`
                    // requires it.
                    "blank": s.blank,
                });
                // Written only when set, to keep the record small (the
                // reader takes an absent flag as false).
                if s.show_through {
                    side["show_through"] = Value::Bool(true);
                }
                side
            })
            .collect();
        let doc = json!({
            "version": MANIFEST_VERSION,
            "job_id": self.job_id,
            "started": self.started.to_rfc3339(),
            "origin": match self.info.origin {
                Origin::Daemon => "daemon",
                Origin::Manual => "manual",
            },
            "out_dir": self.info.out_dir.to_string_lossy(),
            "name": self.info.name,
            "on_failure": match self.info.on_failure {
                OnFailure::PublishPartial => "publish-partial",
                OnFailure::KeepSpool => "keep-spool",
            },
            "keep_spool": self.info.keep_spool,
            "params": {
                "dpi": self.params.dpi,
                "jpeg_quality": self.params.jpeg_quality,
                "duplex": true,
                "color": "24-bit",
                "block_size": self.params.block_size,
                "area": {
                    "x": self.params.area[0],
                    "y": self.params.area[1],
                    "width": self.params.area[2],
                    "height": self.params.area[3],
                },
                "page_geometry": self.params.page_geometry.name(),
                "paper_size": self.params.paper_size.name(),
            },
            "phase": self.phase.name(),
            "failure": self.failure,
            "state": self.state.name(),
            "attempts": self.attempts,
            "base_name": self.name.as_ref().map(|n| n.base.as_str()),
            "name_source": self.name.as_ref().map(|n| n.source.name()),
            "document_source": self.name.as_ref().and_then(|n| n.document_source.as_deref()),
            "scanner": self.scanner,
            "intent": self.intent.as_ref().map(|i| json!({
                "path": i.path.to_string_lossy(),
                "sha256": hex(&i.sha256),
                "bytes": i.bytes,
            })),
            "published": self.published,
            "sides": sides,
        });
        let mut text = serde_json::to_string_pretty(&doc).unwrap_or_default();
        text.push('\n');
        text
    }

    /// Parse and check a manifest written by [`Manifest::to_json`]: the
    /// structure, the side indices (1, 2, 3, ... in order), the paths (the
    /// output directory absolute, the intent inside it) and the name.
    ///
    /// # Errors
    /// [`SpoolError::OldFormat`] for a manifest of another version,
    /// [`SpoolError::Manifest`] for anything else that is not a valid
    /// manifest.
    pub fn from_json(text: &str) -> Result<Self, SpoolError> {
        let doc: Value =
            serde_json::from_str(text).map_err(|e| SpoolError::Manifest(e.to_string()))?;
        match doc.get("version").and_then(Value::as_u64) {
            Some(v) if v == u64::from(MANIFEST_VERSION) => {}
            Some(v) => return Err(SpoolError::OldFormat(v)),
            None => return Err(bad("no version")),
        }
        let params = doc.get("params").ok_or_else(|| bad("no params"))?;
        let sides = doc
            .get("sides")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("no sides"))?
            .iter()
            .map(side_from_json)
            .collect::<Result<Vec<_>, _>>()?;
        if sides.len() > MAX_SIDE_INDEX {
            return Err(bad("too many sides"));
        }
        for (at, side) in sides.iter().enumerate() {
            if side.index != at + 1 {
                return Err(bad("the side indices are not 1, 2, 3, ... in order"));
            }
        }
        let out_dir = PathBuf::from(string(&doc, "out_dir")?);
        if !out_dir.is_absolute() {
            return Err(bad("out_dir is not absolute"));
        }
        let name = optional_string(&doc, "name")?;
        if let Some(name) = &name
            && crate::scan::name::validate_name(name).as_deref() != Ok(name.as_str())
        {
            return Err(bad("name is not a valid document name"));
        }
        let recorded = recorded_name_from_json(&doc)?;
        let intent = match doc.get("intent") {
            None | Some(Value::Null) => None,
            Some(i) => {
                let path = PathBuf::from(string(i, "path")?);
                if path.parent() != Some(out_dir.as_path()) || path.file_name().is_none() {
                    return Err(bad("the intent is not a file in out_dir"));
                }
                Some(PublishIntent {
                    path,
                    sha256: from_hex(&string(i, "sha256")?).ok_or_else(|| bad("intent sha256"))?,
                    bytes: number(i, "bytes")?,
                })
            }
        };
        let info = JobInfo {
            origin: match string(&doc, "origin")?.as_str() {
                "daemon" => Origin::Daemon,
                "manual" => Origin::Manual,
                _ => return Err(bad("origin")),
            },
            out_dir,
            name,
            on_failure: match string(&doc, "on_failure")?.as_str() {
                "publish-partial" => OnFailure::PublishPartial,
                "keep-spool" => OnFailure::KeepSpool,
                _ => return Err(bad("on_failure")),
            },
            keep_spool: doc
                .get("keep_spool")
                .and_then(Value::as_bool)
                .ok_or_else(|| bad("keep_spool"))?,
        };
        Ok(Self {
            job_id: string(&doc, "job_id")?,
            started: DateTime::parse_from_rfc3339(&string(&doc, "started")?)
                .map_err(|e| bad(&format!("started: {e}")))?,
            params: params_from_json(params)?,
            info,
            phase: Phase::from_name(&string(&doc, "phase")?)?,
            failure: optional_string(&doc, "failure")?,
            state: JobState::from_name(&string(&doc, "state")?)?,
            attempts: number(&doc, "attempts")?,
            name: recorded,
            scanner: optional_string(&doc, "scanner")?,
            intent,
            published: optional_string(&doc, "published")?,
            sides,
        })
    }
}

/// The manifest key of the document's source as written before it was
/// called the source: read when [`DOCUMENT_SOURCE`] is absent, so that a job
/// spooled by an earlier `scand` keeps its source; never written.
const OLD_DOCUMENT_SOURCE: &str = "name_sender";

/// The manifest key of the document's source (the organisation or person a
/// model named).
const DOCUMENT_SOURCE: &str = "document_source";

/// The manifest's document source: [`DOCUMENT_SOURCE`], or the older
/// [`OLD_DOCUMENT_SOURCE`] when that is absent or `null` (the writer writes
/// `null` for a name without a source, and never the older key, so both
/// are present only in a manifest edited by hand; then the new key wins and
/// the older is not looked at).
fn document_source_from_json(doc: &Value) -> Result<Option<String>, SpoolError> {
    match optional_string(doc, DOCUMENT_SOURCE)? {
        Some(source) => Ok(Some(source)),
        None => optional_string(doc, OLD_DOCUMENT_SOURCE),
    }
}

/// The manifest's `base_name` and `name_source`: both or neither, the name a
/// valid document name.
fn recorded_name_from_json(doc: &Value) -> Result<Option<RecordedName>, SpoolError> {
    let document_source = document_source_from_json(doc)?;
    match (
        optional_string(doc, "base_name")?,
        optional_string(doc, "name_source")?,
    ) {
        (None, None) => {
            if document_source.is_some() {
                return Err(bad("document_source comes with a base_name"));
            }
            Ok(None)
        }
        (Some(base), Some(source)) => {
            let valid = |name: &str| crate::scan::name::validate_name(name).as_deref() == Ok(name);
            if !valid(&base) {
                return Err(bad("base_name is not a valid document name"));
            }
            let source = NameSource::from_name(&source)?;
            match &document_source {
                Some(_) if source != NameSource::Model => {
                    return Err(bad("document_source comes with a model's name only"));
                }
                Some(document) if !valid(document) => {
                    return Err(bad("document_source is not a valid document name"));
                }
                _ => {}
            }
            Ok(Some(RecordedName {
                base,
                source,
                document_source,
            }))
        }
        _ => Err(bad("base_name and name_source come together")),
    }
}

/// Read and parse the manifest of the job directory `dir`: a regular file
/// (not a symlink) of at most [`MAX_MANIFEST_BYTES`], valid.
fn load_manifest(dir: &Path) -> Result<Manifest, SpoolError> {
    let manifest_path = dir.join(MANIFEST_NAME);
    let text = match read_regular_nofollow(&manifest_path, MAX_MANIFEST_BYTES) {
        Ok(bytes) => String::from_utf8(bytes).map_err(|_| bad("not UTF-8"))?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Err(SpoolError::NoManifest(dir.to_path_buf()));
        }
        Err(e) if e.kind() == io::ErrorKind::InvalidData => {
            return Err(bad(&e.to_string()));
        }
        Err(e) => return Err(io_error(&manifest_path, e)),
    };
    Manifest::from_json(&text)
}

fn bad(why: &str) -> SpoolError {
    SpoolError::Manifest(why.to_owned())
}

fn string(v: &Value, key: &str) -> Result<String, SpoolError> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| bad(&format!("{key} is missing or not text")))
}

fn optional_string(v: &Value, key: &str) -> Result<Option<String>, SpoolError> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(bad(&format!("{key} is not text"))),
    }
}

fn number<T: TryFrom<u64>>(v: &Value, key: &str) -> Result<T, SpoolError> {
    v.get(key)
        .and_then(Value::as_u64)
        .and_then(|n| T::try_from(n).ok())
        .ok_or_else(|| bad(&format!("{key} is missing or not a number")))
}

/// The manifest's `params`. A manifest from before page geometry has no
/// `page_geometry` (such a job is processed as it was then, as
/// [`PageGeometry::Scanner`]) and no `paper_size` (Letter).
fn params_from_json(params: &Value) -> Result<JobParams, SpoolError> {
    let area = params.get("area").ok_or_else(|| bad("no area"))?;
    Ok(JobParams {
        dpi: number(params, "dpi")?,
        jpeg_quality: match params.get("jpeg_quality") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_u64()
                    .and_then(|n| u16::try_from(n).ok())
                    .ok_or_else(|| bad("jpeg_quality"))?,
            ),
        },
        block_size: number(params, "block_size")?,
        area: [
            number(area, "x")?,
            number(area, "y")?,
            number(area, "width")?,
            number(area, "height")?,
        ],
        page_geometry: match params.get("page_geometry") {
            None | Some(Value::Null) => PageGeometry::Scanner,
            Some(v) => v
                .as_str()
                .and_then(|name| PageGeometry::parse(name).ok())
                .ok_or_else(|| bad("page_geometry"))?,
        },
        paper_size: match params.get("paper_size") {
            None | Some(Value::Null) => StandardSize::Letter,
            Some(v) => v
                .as_str()
                .and_then(|name| StandardSize::parse(name).ok())
                .ok_or_else(|| bad("paper_size"))?,
        },
    })
}

fn side_from_json(v: &Value) -> Result<SideRecord, SpoolError> {
    let flag = |key: &str| {
        v.get(key)
            .and_then(Value::as_bool)
            .ok_or_else(|| bad(&format!("{key} is missing or not a flag")))
    };
    Ok(SideRecord {
        index: number(v, "index")?,
        sheet: number(v, "sheet")?,
        face: match string(v, "face")?.as_str() {
            "front" => Side::A,
            "back" => Side::B,
            _ => return Err(bad("face")),
        },
        bytes: number(v, "bytes")?,
        complete: flag("complete")?,
        blank: flag("blank")?,
        show_through: match v.get("show_through") {
            None => false,
            Some(_) => flag("show_through")?,
        },
    })
}

impl Phase {
    /// The phase's name in the manifest.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Scanning => "scanning",
            Self::Scanned => "scanned",
            Self::Failed => "failed",
        }
    }

    fn from_name(name: &str) -> Result<Self, SpoolError> {
        match name {
            "scanning" => Ok(Self::Scanning),
            "scanned" => Ok(Self::Scanned),
            "failed" => Ok(Self::Failed),
            _ => Err(bad("phase")),
        }
    }
}

impl JobState {
    /// The state's name in the manifest.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Held => "held",
            Self::AllBlank => "all-blank",
            Self::Published => "published",
        }
    }

    fn from_name(name: &str) -> Result<Self, SpoolError> {
        match name {
            "open" => Ok(Self::Open),
            "held" => Ok(Self::Held),
            "all-blank" => Ok(Self::AllBlank),
            "published" => Ok(Self::Published),
            _ => Err(bad("state")),
        }
    }
}

/// Why the spool could not do something.
#[derive(Debug)]
pub enum SpoolError {
    /// The job directory already exists; nothing was touched.
    Exists(PathBuf),
    /// A file operation failed.
    Io { path: PathBuf, source: io::Error },
    /// The job directory has no manifest.
    NoManifest(PathBuf),
    /// A manifest could not be read: not JSON, or not a valid manifest.
    Manifest(String),
    /// A manifest of another format version (version 1 jobs are not
    /// recovered).
    OldFormat(u64),
    /// Another process (or another handle in this one) holds the job
    /// directory open: a job is running in it right now.
    Locked(PathBuf),
    /// A path is not one this program may trust: a symlink, a file that is
    /// not regular, another user's, or writable by group or others.
    Untrusted { path: PathBuf, why: String },
    /// The manifest and the files on disk disagree in a way a crash does not
    /// explain. The job is preserved whole.
    Inconsistent { path: PathBuf, why: String },
}

impl fmt::Display for SpoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Locked(path) => write!(f, "{}: the job is in use", path.display()),
            Self::Exists(path) => write!(f, "{}: the job directory already exists", path.display()),
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::NoManifest(path) => write!(f, "{}: there is no manifest", path.display()),
            Self::Manifest(why) => write!(f, "unreadable manifest: {why}"),
            Self::OldFormat(v) => write!(
                f,
                "a version {v} manifest (this program reads version {MANIFEST_VERSION})"
            ),
            Self::Untrusted { path, why } => write!(f, "{}: not trusted: {why}", path.display()),
            Self::Inconsistent { path, why } => {
                write!(f, "{}: preserved as it is: {why}", path.display())
            }
        }
    }
}

impl std::error::Error for SpoolError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// What a cleanup did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cleanup {
    /// The directory is gone.
    Removed,
    /// The job's own files are gone, but these other entries were found and
    /// left, with the directory.
    LeftInPlace { dir: PathBuf, foreign: Vec<String> },
}

/// A side being written: a file and a few counters, nothing that grows.
struct OpenSide {
    /// Index into the manifest's `sides`.
    record: usize,
    file: File,
    part: PathBuf,
    /// How many of the two start-marker bytes have been seen.
    head_len: usize,
    /// The byte before the latest non-zero byte, and that byte: a stream is
    /// a complete JPEG (zero padding after the end marker allowed) when
    /// these are the end marker, exactly as `pipeline::jpeg_is_complete`
    /// decides on a whole buffer.
    window: [u8; 2],
    /// The latest byte of the data, zero or not.
    previous: Option<u8>,
}

impl OpenSide {
    /// Update the markers for a chunk; refuse a start that is not a JPEG's.
    fn track(&mut self, chunk: &[u8]) -> io::Result<()> {
        for (&byte, &want) in chunk.iter().zip(&JPEG_START[self.head_len..]) {
            if byte != want {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "the side does not start with a JPEG start marker",
                ));
            }
            self.head_len += 1;
        }
        if let Some(at) = chunk.iter().rposition(|&b| b != 0) {
            let before = if at > 0 {
                chunk[at - 1]
            } else {
                self.previous.unwrap_or(0)
            };
            self.window = [before, chunk[at]];
        }
        if let Some(&last) = chunk.last() {
            self.previous = Some(last);
        }
        Ok(())
    }

    fn is_complete_jpeg(&self) -> bool {
        self.head_len == JPEG_START.len() && self.window == JPEG_END
    }
}

/// `O_CLOFORK` of Darwin's `<sys/fcntl.h>`: the descriptor is not copied into
/// a child that `fork` makes. Neither rustix nor libc names it.
pub(crate) const O_CLOFORK: u32 = 0x0800_0000;

/// Open the job directory (never through a symlink) and take its exclusive
/// lock without waiting.
///
/// The descriptor is close-on-fork as well as close-on-exec. A `flock`
/// belongs to the open file, not to the process, so a copy of the descriptor
/// would hold the lock for as long as it is open: a child that another
/// thread forks while the spool lives (a spawn with a `pre_exec` hook goes
/// through `fork`, `exec` closing the copy only later) would keep the job
/// "in use" after the spool is dropped, and a recovery that looked in that
/// moment would leave the job alone. Close-on-fork keeps the lock this
/// process's alone; `O_CLOFORK` is set by the `open` itself, so no fork in
/// between can copy the descriptor first.
fn lock_dir(dir: &Path) -> Result<File, SpoolError> {
    let fd = rustix::fs::open(
        dir,
        rustix::fs::OFlags::RDONLY
            | rustix::fs::OFlags::DIRECTORY
            | rustix::fs::OFlags::NOFOLLOW
            | rustix::fs::OFlags::CLOEXEC
            | rustix::fs::OFlags::from_bits_retain(O_CLOFORK),
        rustix::fs::Mode::empty(),
    )
    .map_err(|e| io_error(dir, e.into()))?;
    let handle = File::from(fd);
    match rustix::fs::flock(
        &handle,
        rustix::fs::FlockOperation::NonBlockingLockExclusive,
    ) {
        Ok(()) => Ok(handle),
        Err(rustix::io::Errno::WOULDBLOCK) => Err(SpoolError::Locked(dir.to_path_buf())),
        Err(e) => Err(io_error(dir, e.into())),
    }
}

/// An I/O error as a spool error: a trust failure (`PermissionDenied` from
/// the checks) is [`SpoolError::Untrusted`].
fn io_error(path: &Path, source: io::Error) -> SpoolError {
    if source.kind() == io::ErrorKind::PermissionDenied {
        return SpoolError::Untrusted {
            path: path.to_path_buf(),
            why: source.to_string(),
        };
    }
    SpoolError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn inconsistent(dir: &Path, why: String) -> SpoolError {
    SpoolError::Inconsistent {
        path: dir.to_path_buf(),
        why,
    }
}

fn out_of_order(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what.to_owned())
}

fn slot(side: Side) -> usize {
    match side {
        Side::A => 0,
        Side::B => 1,
    }
}

/// How the free space of the spool's filesystem is measured (a test
/// replaces it).
pub type FreeSpace = Box<dyn FnMut(&Path) -> io::Result<u64> + Send>;

/// The bytes available to this user on the filesystem of `path`.
///
/// # Errors
/// The `statvfs` error.
pub fn free_space(path: &Path) -> io::Result<u64> {
    let stat = rustix::fs::statvfs(path)?;
    Ok(stat.f_bavail.saturating_mul(stat.f_frsize))
}

/// What a name in a job directory is.
#[derive(Debug, PartialEq, Eq)]
enum Entry {
    Manifest,
    ManifestTemp,
    /// [`NAME_IMAGE`].
    NameImage,
    /// `side-NNNN.jpg`, with its index.
    Side(usize),
    /// `side-NNNN.jpg.part`, with its index.
    Part(usize),
    Other,
}

fn classify(name: &str) -> Entry {
    if name == MANIFEST_NAME {
        return Entry::Manifest;
    }
    if name == MANIFEST_TEMP {
        return Entry::ManifestTemp;
    }
    if name == NAME_IMAGE {
        return Entry::NameImage;
    }
    let index = |digits: &str| {
        (digits.len() == 4 && digits.bytes().all(|b| b.is_ascii_digit()))
            .then(|| digits.parse::<usize>().ok())
            .flatten()
    };
    if let Some(rest) = name.strip_prefix("side-") {
        if let Some(digits) = rest.strip_suffix(".jpg.part")
            && let Some(n) = index(digits)
        {
            return Entry::Part(n);
        }
        if let Some(digits) = rest.strip_suffix(".jpg")
            && let Some(n) = index(digits)
        {
            return Entry::Side(n);
        }
    }
    Entry::Other
}

/// The first page's picture written for the name model
/// ([`Spool::write_name_image`]): deleted when this drops.
#[derive(Debug)]
pub struct NameImage {
    path: PathBuf,
}

impl NameImage {
    /// The file's path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for NameImage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// A job's spool directory. See the module documentation.
pub struct Spool {
    dir: PathBuf,
    manifest: Manifest,
    open: [Option<OpenSide>; 2],
    sheet: u32,
    limits: SpoolLimits,
    /// When the acquisition must be over.
    deadline: Option<Instant>,
    /// Bytes of side data received in this run.
    total_bytes: u64,
    /// Bytes written since the free space was last measured.
    since_free_check: u64,
    free_space: FreeSpace,
    /// Names in the directory that are not the job's own.
    foreign: Vec<String>,
    /// The job directory, held open with an exclusive `flock` for as long as
    /// the spool lives: it says "a job is running here" to a start-up
    /// recovery in another process, and the system drops it when the process
    /// dies, so a crashed job's spool is never mistaken for a live one. It
    /// is close-on-fork, so no child holds the lock past the spool
    /// ([`lock_dir`]).
    #[allow(dead_code)] // never read: it is held, and dropping it unlocks
    lock: Option<File>,
}

impl Spool {
    /// Create the job directory `root/job_id` (and `root`, owner-only, if it
    /// is missing) and write the first manifest. `root` must be owned by
    /// this user and not writable by group or others.
    ///
    /// # Errors
    /// [`SpoolError::Exists`] if `root/job_id` exists,
    /// [`SpoolError::Untrusted`] for a root that fails the checks,
    /// [`SpoolError::Io`] otherwise.
    pub fn create(
        root: &Path,
        job_id: &str,
        started: DateTime<FixedOffset>,
        params: JobParams,
        info: JobInfo,
        limits: SpoolLimits,
    ) -> Result<Self, SpoolError> {
        let dir = root.join(job_id);
        if job_id.is_empty() || job_id == "." || job_id == ".." || job_id.contains(['/', '\0']) {
            return Err(io_error(
                &dir,
                io::Error::new(io::ErrorKind::InvalidInput, "not a usable job id"),
            ));
        }
        if !info.out_dir.is_absolute() || info.out_dir.to_str().is_none() {
            return Err(io_error(
                &info.out_dir,
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "the output directory must be an absolute UTF-8 path",
                ),
            ));
        }
        ensure_private_dir(root, current_uid()).map_err(|e| io_error(root, e))?;
        match DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                return Err(SpoolError::Exists(dir));
            }
            Err(e) => return Err(io_error(&dir, e)),
        }
        let lock = match lock_dir(&dir) {
            Ok(lock) => lock,
            Err(e) => {
                // The directory is this call's own and holds nothing.
                let _ = fs::remove_dir(&dir);
                return Err(e);
            }
        };
        let spool = Self {
            dir,
            manifest: Manifest {
                job_id: job_id.to_owned(),
                started,
                params,
                info,
                phase: Phase::Scanning,
                failure: None,
                state: JobState::Open,
                attempts: 0,
                name: None,
                scanner: None,
                intent: None,
                published: None,
                sides: Vec::new(),
            },
            open: [None, None],
            sheet: 0,
            limits,
            deadline: Instant::now().checked_add(limits.deadline),
            total_bytes: 0,
            since_free_check: 0,
            free_space: Box::new(free_space),
            foreign: Vec::new(),
            lock: Some(lock),
        };
        // The new directory's name in the root, then its manifest.
        let written = fault::hit(Point::SyncSpoolDir)
            .and_then(|()| sync_dir(root))
            .map_err(|e| io_error(root, e))
            .and_then(|()| spool.write_manifest());
        if let Err(e) = written {
            // The directory is this call's own and holds nothing else.
            let _ = fs::remove_dir_all(&spool.dir);
            return Err(e);
        }
        Ok(spool)
    }

    /// Open a job directory an earlier run left behind, for recovery. See
    /// "Reopening a job" in the module documentation for every check.
    ///
    /// The directory is locked exclusively (and stays locked until the
    /// spool is dropped), so a job that is running in it right now, in any
    /// process, makes this fail with [`SpoolError::Locked`] and is never
    /// touched. When every check passes, the crash leftovers are cleared: a
    /// `.part` file and a half-written manifest are deleted, and a side
    /// renamed just before the manifest could record it is made complete.
    /// When a check fails, nothing is changed.
    ///
    /// # Errors
    /// [`SpoolError::Locked`], [`SpoolError::Untrusted`],
    /// [`SpoolError::NoManifest`], [`SpoolError::Manifest`],
    /// [`SpoolError::OldFormat`], [`SpoolError::Inconsistent`], or
    /// [`SpoolError::Io`].
    pub fn open(dir: &Path, limits: SpoolLimits) -> Result<Self, SpoolError> {
        check_private_dir(dir, current_uid()).map_err(|e| io_error(dir, e))?;
        let lock = lock_dir(dir)?;
        let mut manifest = load_manifest(dir)?;
        if dir.file_name().and_then(|n| n.to_str()) != Some(manifest.job_id.as_str()) {
            return Err(inconsistent(
                dir,
                "the manifest's job id is not the directory's name".to_owned(),
            ));
        }
        let reconciled = reconcile(dir, &mut manifest, &limits)?;
        let sheet = manifest.sides.iter().map(|s| s.sheet).max().unwrap_or(0);
        let spool = Self {
            dir: dir.to_path_buf(),
            manifest,
            open: [None, None],
            sheet,
            limits,
            deadline: None,
            total_bytes: 0,
            since_free_check: 0,
            free_space: Box::new(free_space),
            foreign: reconciled.foreign,
            lock: Some(lock),
        };
        // Only now, with every check passed: the crash leftovers go.
        for name in &reconciled.leftovers {
            let path = spool.dir.join(name);
            fs::remove_file(&path).map_err(|e| io_error(&path, e))?;
        }
        if reconciled.changed {
            spool.write_manifest()?;
        } else if !reconciled.leftovers.is_empty() {
            fault::hit(Point::SyncSpoolDir)
                .and_then(|()| sync_dir(&spool.dir))
                .map_err(|e| io_error(&spool.dir, e))?;
        }
        Ok(spool)
    }

    /// Rewrite the manifest atomically: a new file beside it, flushed to
    /// disk, renamed over it, and the directory flushed.
    ///
    /// A manifest larger than [`MAX_MANIFEST_BYTES`] is refused (the old
    /// manifest stays): [`Spool::open`] could not read it back.
    fn write_manifest(&self) -> Result<(), SpoolError> {
        let temp = self.dir.join(MANIFEST_TEMP);
        let target = self.dir.join(MANIFEST_NAME);
        let text = self.manifest.to_json();
        if text.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(bad(&format!(
                "the manifest would be {} bytes, over the {MAX_MANIFEST_BYTES}-byte limit",
                text.len()
            )));
        }
        // A leftover of a crash would make the exclusive create fail.
        let _ = fs::remove_file(&temp);
        let mut file = create_private_file(&temp).map_err(|e| io_error(&temp, e))?;
        let written = file
            .write_all(text.as_bytes())
            .and_then(|()| file.sync_all())
            .and_then(|()| fault::hit(Point::ManifestStaged));
        drop(file);
        written
            .and_then(|()| fs::rename(&temp, &target))
            .map_err(|e| {
                if !fault::crashed() {
                    let _ = fs::remove_file(&temp);
                }
                io_error(&target, e)
            })?;
        fault::hit(Point::ManifestReplaced)
            .and_then(|()| fault::hit(Point::SyncSpoolDir))
            .and_then(|()| sync_dir(&self.dir))
            .map_err(|e| io_error(&self.dir, e))
    }

    /// The job directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The manifest as it is now.
    #[must_use]
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// The limits this spool was opened with.
    #[must_use]
    pub fn limits(&self) -> SpoolLimits {
        self.limits
    }

    /// Replace how the free space is measured.
    pub fn set_free_space(&mut self, probe: FreeSpace) {
        self.free_space = probe;
    }

    /// Names in the job directory that are not the job's own (left alone by
    /// cleanup).
    #[must_use]
    pub fn foreign(&self) -> &[String] {
        &self.foreign
    }

    /// The path of a side's file.
    #[must_use]
    pub fn side_path(&self, side: &SideRecord) -> PathBuf {
        self.dir.join(side.file_name())
    }

    /// Write `bytes`, the first page's picture as it reads upright, to
    /// [`NAME_IMAGE`] in the job directory (created exclusively, mode 0600;
    /// a leftover of a crash is replaced) for Apple's name model to read.
    /// The file is deleted when the returned guard drops; one a crash
    /// leaves is a leftover that reopening the job deletes, and cleanup
    /// deletes it as the job's own.
    ///
    /// # Errors
    /// The write's error; nothing is left behind.
    pub fn write_name_image(&self, bytes: &[u8]) -> io::Result<NameImage> {
        let path = self.dir.join(NAME_IMAGE);
        let _ = fs::remove_file(&path);
        let mut file = create_private_file(&path)?;
        let guard = NameImage { path };
        file.write_all(bytes)?;
        Ok(guard)
    }

    /// The completed sides, in index order.
    pub fn completed(&self) -> impl Iterator<Item = &SideRecord> {
        self.manifest.sides.iter().filter(|s| s.complete)
    }

    /// Read a completed side's bytes: a regular file (never a symlink) of
    /// exactly the recorded length, within the side limit.
    ///
    /// # Errors
    /// The read's error, or `InvalidData` for a length that is not the
    /// recorded one.
    pub fn read_side(&self, side: &SideRecord) -> io::Result<Vec<u8>> {
        let path = self.side_path(side);
        let bytes = read_regular_nofollow(&path, self.limits.side_bytes)?;
        if bytes.len() as u64 != side.bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{}: {} bytes, but the manifest says {}",
                    path.display(),
                    bytes.len(),
                    side.bytes
                ),
            ));
        }
        Ok(bytes)
    }

    /// Delete the `.part` file of every side still open and leave those sides
    /// recorded as incomplete. Called when a scan ends early; also by `Drop`.
    pub fn abort_open_sides(&mut self) {
        let mut any = false;
        for open in &mut self.open {
            if let Some(side) = open.take() {
                any = true;
                drop(side.file);
                let _ = fs::remove_file(&side.part);
            }
        }
        if any {
            // Best effort: the sides are already recorded as incomplete.
            let _ = self.write_manifest();
        }
    }

    /// Record the job's phase (and failure kind) and write the manifest.
    ///
    /// # Errors
    /// The manifest write's error.
    pub fn set_phase(&mut self, phase: Phase, failure: Option<String>) -> Result<(), SpoolError> {
        self.manifest.phase = phase;
        self.manifest.failure = failure;
        self.write_manifest()
    }

    /// Record which sides this processing attempt dropped, and write the
    /// manifest once: the sides `blank` (by index) as blank, the sides
    /// `show_through` as blank apart from show-through (they need not be in
    /// `blank` too). Both flags of every side are set from these lists alone,
    /// so a side in neither gets neither: a flag an earlier attempt left (it
    /// died, or the job was deferred, before the job ended) does not outlive
    /// a verdict that changed.
    ///
    /// # Errors
    /// The manifest write's error.
    pub fn mark_dropped(
        &mut self,
        blank: &[usize],
        show_through: &[usize],
    ) -> Result<(), SpoolError> {
        let blank: HashSet<usize> = blank.iter().copied().collect();
        let show_through: HashSet<usize> = show_through.iter().copied().collect();
        for side in &mut self.manifest.sides {
            side.show_through = show_through.contains(&side.index);
            side.blank = side.show_through || blank.contains(&side.index);
        }
        self.write_manifest()
    }

    /// Count a processing attempt in the manifest, before it begins.
    ///
    /// # Errors
    /// The manifest write's error: the attempt must not begin.
    pub fn begin_attempt(&mut self) -> Result<(), SpoolError> {
        self.manifest.attempts = self.manifest.attempts.saturating_add(1);
        if let Err(e) = self.write_manifest() {
            self.manifest.attempts -= 1;
            return Err(e);
        }
        fault::hit(Point::AttemptRecorded).map_err(|e| io_error(&self.dir, e))
    }

    /// The attempt ended (well or not, but not by a crash): it no longer
    /// counts. Written with the next manifest change.
    pub fn end_attempt(&mut self) {
        self.manifest.attempts = self.manifest.attempts.saturating_sub(1);
    }

    /// Record the job's state and write the manifest.
    ///
    /// # Errors
    /// The manifest write's error.
    pub fn set_state(&mut self, state: JobState) -> Result<(), SpoolError> {
        self.manifest.state = state;
        self.write_manifest()
    }

    /// Record the document's chosen base name and its source and write the
    /// manifest (before anything is staged).
    ///
    /// # Errors
    /// The manifest write's error (then nothing must be staged).
    pub fn set_name(&mut self, name: RecordedName) -> Result<(), SpoolError> {
        let before = self.manifest.name.replace(name);
        if let Err(e) = self.write_manifest() {
            self.manifest.name = before;
            return Err(e);
        }
        Ok(())
    }

    /// Record the scanner's make and model (as [`crate::filemeta`] labels it)
    /// and write the manifest.
    ///
    /// # Errors
    /// The manifest write's error.
    pub fn set_scanner(&mut self, label: &str) -> Result<(), SpoolError> {
        let before = self.manifest.scanner.replace(label.to_owned());
        if let Err(e) = self.write_manifest() {
            self.manifest.scanner = before;
            return Err(e);
        }
        Ok(())
    }

    /// Record the publish intent and write the manifest.
    ///
    /// # Errors
    /// The manifest write's error (then nothing must be published).
    pub fn set_intent(&mut self, intent: PublishIntent) -> Result<(), SpoolError> {
        self.manifest.intent = Some(intent);
        self.write_manifest()
    }

    /// Record the published document's path, and the state that follows
    /// (`published`, or `held` with `--keep-spool`), and write the manifest.
    ///
    /// # Errors
    /// The manifest write's error.
    pub fn set_published(&mut self, path: &Path) -> Result<(), SpoolError> {
        fault::hit(Point::MarkingPublished).map_err(|e| io_error(&self.dir, e))?;
        let before = (self.manifest.published.clone(), self.manifest.state);
        self.manifest.published = Some(path.display().to_string());
        self.manifest.state = if self.manifest.info.keep_spool {
            JobState::Held
        } else {
            JobState::Published
        };
        if let Err(e) = self.write_manifest() {
            (self.manifest.published, self.manifest.state) = before;
            return Err(e);
        }
        fault::hit(Point::MarkedPublished).map_err(|e| io_error(&self.dir, e))
    }

    /// Delete the job's own files and then its directory. See "Cleanup" in
    /// the module documentation.
    ///
    /// # Errors
    /// A deletion's error; what was deleted stays deleted.
    pub fn remove(mut self) -> Result<Cleanup, SpoolError> {
        self.abort_open_sides();
        let mut foreign = Vec::new();
        let entries = fs::read_dir(&self.dir).map_err(|e| io_error(&self.dir, e))?;
        let count = self.manifest.sides.len();
        let mut manifest_seen = false;
        for entry in entries {
            let entry = entry.map_err(|e| io_error(&self.dir, e))?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                foreign.push(name.to_string_lossy().into_owned());
                continue;
            };
            let ours = match classify(name) {
                Entry::Manifest => {
                    // Last, so that a crash in the middle leaves a job that
                    // still says what it was.
                    manifest_seen = true;
                    false
                }
                Entry::ManifestTemp | Entry::NameImage => true,
                Entry::Side(n) | Entry::Part(n) => (1..=count).contains(&n),
                Entry::Other => false,
            };
            if ours {
                let path = entry.path();
                fs::remove_file(&path).map_err(|e| io_error(&path, e))?;
            } else if classify(name) != Entry::Manifest {
                foreign.push(name.to_owned());
            }
        }
        if !foreign.is_empty() {
            foreign.sort();
            return Ok(Cleanup::LeftInPlace {
                dir: self.dir.clone(),
                foreign,
            });
        }
        if manifest_seen {
            let path = self.dir.join(MANIFEST_NAME);
            fs::remove_file(&path).map_err(|e| io_error(&path, e))?;
        }
        fs::remove_dir(&self.dir).map_err(|e| io_error(&self.dir, e))?;
        if let Some(root) = self.dir.parent() {
            let _ = sync_dir(root);
        }
        Ok(Cleanup::Removed)
    }

    /// The free-space floor, checked now (before a job contacts the
    /// scanner).
    ///
    /// # Errors
    /// [`LimitError::FreeSpace`].
    pub fn check_free(&mut self) -> Result<(), LimitError> {
        self.check_free_space()
    }

    /// The limits that apply before a side may start: the side count, the
    /// deadline, the free space.
    fn check_start(&mut self) -> Result<(), LimitError> {
        // No more than a file name (and the reader) can carry, whatever the
        // configured limit.
        let most = self.limits.sides.min(MAX_SIDE_INDEX);
        if self.manifest.sides.len() >= most {
            return Err(LimitError::Sides(most));
        }
        self.check_deadline()?;
        self.check_free_space()
    }

    fn check_deadline(&self) -> Result<(), LimitError> {
        match self.deadline {
            Some(at) if Instant::now() >= at => Err(LimitError::Deadline(self.limits.deadline)),
            _ => Ok(()),
        }
    }

    fn check_free_space(&mut self) -> Result<(), LimitError> {
        self.since_free_check = 0;
        // A filesystem that cannot say is not a reason to stop: a full disk
        // still ends the scan, as a failed write.
        let Ok(free) = (self.free_space)(&self.dir) else {
            return Ok(());
        };
        if free < self.limits.min_free_bytes {
            return Err(LimitError::FreeSpace {
                free,
                floor: self.limits.min_free_bytes,
            });
        }
        Ok(())
    }
}

/// What [`reconcile`] found.
struct Reconciled {
    /// Crash leftovers to delete once the job is accepted.
    leftovers: Vec<String>,
    /// Names that are not the job's own.
    foreign: Vec<String>,
    /// A side was promoted: the manifest must be written.
    changed: bool,
}

/// Check every record against the disk and every side-like name against
/// the records. See the module documentation.
fn reconcile(
    dir: &Path,
    manifest: &mut Manifest,
    limits: &SpoolLimits,
) -> Result<Reconciled, SpoolError> {
    let count = manifest.sides.len();
    let published = manifest.state == JobState::Published;
    let mut finals = vec![false; count];
    let mut leftovers = Vec::new();
    let mut foreign = Vec::new();
    let entries = fs::read_dir(dir).map_err(|e| io_error(dir, e))?;
    for entry in entries {
        let entry = entry.map_err(|e| io_error(dir, e))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            foreign.push(name.to_string_lossy().into_owned());
            continue;
        };
        match classify(name) {
            Entry::Manifest => {}
            // A crash during naming leaves the picture: a leftover.
            Entry::ManifestTemp | Entry::NameImage => leftovers.push(name.to_owned()),
            Entry::Part(n) if (1..=count).contains(&n) => leftovers.push(name.to_owned()),
            Entry::Side(n) if (1..=count).contains(&n) => finals[n - 1] = true,
            Entry::Side(_) | Entry::Part(_) => {
                return Err(inconsistent(
                    dir,
                    format!("{name} belongs to no side the manifest records"),
                ));
            }
            Entry::Other => foreign.push(name.to_owned()),
        }
    }
    foreign.sort();
    let mut changed = false;
    for (at, side) in manifest.sides.iter_mut().enumerate() {
        let path = dir.join(side.file_name());
        if side.bytes > limits.side_bytes {
            return Err(inconsistent(
                dir,
                format!("side {} is recorded larger than the side limit", side.index),
            ));
        }
        if published {
            // Cleanup may have begun: a missing side is expected.
            continue;
        }
        match (side.complete, finals[at]) {
            (true, false) => {
                return Err(inconsistent(
                    dir,
                    format!(
                        "side {} is recorded complete but its file is missing",
                        side.index
                    ),
                ));
            }
            (true, true) => {
                let file = open_regular_nofollow(&path, limits.side_bytes)
                    .map_err(|e| inconsistent(dir, format!("side {}: {e}", side.index)))?;
                let len = file
                    .metadata()
                    .map_err(|e| inconsistent(dir, format!("side {}: {e}", side.index)))?
                    .len();
                if len != side.bytes {
                    return Err(inconsistent(
                        dir,
                        format!(
                            "side {} has {len} bytes on disk, the manifest says {}",
                            side.index, side.bytes
                        ),
                    ));
                }
            }
            (false, true) => {
                // The program died between the rename and the manifest
                // write: only a whole JPEG under the final name explains it.
                let bytes = read_regular_nofollow(&path, limits.side_bytes)
                    .map_err(|e| inconsistent(dir, format!("side {}: {e}", side.index)))?;
                if !(bytes.starts_with(&JPEG_START) && crate::pipeline::jpeg_is_complete(&bytes)) {
                    return Err(inconsistent(
                        dir,
                        format!(
                            "{} is not a whole JPEG and the manifest does not record it",
                            side.file_name()
                        ),
                    ));
                }
                side.complete = true;
                side.bytes = bytes.len() as u64;
                changed = true;
            }
            (false, false) => {}
        }
    }
    Ok(Reconciled {
        leftovers,
        foreign,
        changed,
    })
}

impl Drop for Spool {
    fn drop(&mut self) {
        // A crash leaves the `.part` files and the manifest as they are.
        if !fault::crashed() {
            self.abort_open_sides();
        }
    }
}

impl ScanSink for Spool {
    fn side_started(&mut self, side: Side, _page: PageStart) -> io::Result<()> {
        if self.open[slot(side)].is_some() {
            return Err(out_of_order("a page started on a side that is still open"));
        }
        self.check_start().map_err(LimitError::into_io)?;
        let index = self.manifest.sides.len() + 1;
        let part = self.dir.join(format!("{}.part", side_file_name(index)));
        let file = create_private_file(&part)?;
        if self.sheet == 0 || side == Side::A {
            self.sheet += 1;
        }
        self.manifest.sides.push(SideRecord {
            index,
            sheet: self.sheet,
            face: side,
            bytes: 0,
            complete: false,
            blank: false,
            show_through: false,
        });
        self.open[slot(side)] = Some(OpenSide {
            record: index - 1,
            file,
            part,
            head_len: 0,
            window: [0, 0],
            previous: None,
        });
        self.write_manifest().map_err(io::Error::other)
    }

    fn data(&mut self, side: Side, chunk: &[u8]) -> io::Result<()> {
        let len = chunk.len() as u64;
        let Some(record) = self.open[slot(side)].as_ref().map(|o| o.record) else {
            return Err(out_of_order("image data with no page open on that side"));
        };
        if self.manifest.sides[record].bytes + len > self.limits.side_bytes {
            return Err(LimitError::SideBytes(self.limits.side_bytes).into_io());
        }
        if self.total_bytes + len > self.limits.job_bytes {
            return Err(LimitError::JobBytes(self.limits.job_bytes).into_io());
        }
        self.check_deadline().map_err(LimitError::into_io)?;
        self.since_free_check += len;
        if self.since_free_check >= FREE_SPACE_EVERY {
            self.check_free_space().map_err(LimitError::into_io)?;
        }
        let open = self.open[slot(side)]
            .as_mut()
            .ok_or_else(|| out_of_order("image data with no page open on that side"))?;
        open.track(chunk)?;
        // Straight to the file: nothing is buffered here.
        open.file.write_all(chunk)?;
        self.manifest.sides[record].bytes += len;
        self.total_bytes += len;
        Ok(())
    }

    fn side_ended(&mut self, side: Side, _page: PageEnd) -> io::Result<()> {
        let side_limit = self.limits.side_bytes;
        let open = self.open[slot(side)]
            .as_mut()
            .ok_or_else(|| out_of_order("a page ended on a side with no page open"))?;
        if !open.is_complete_jpeg() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the side is not a whole JPEG (no start marker, or no end marker)",
            ));
        }
        open.file.sync_all()?;
        // No side over the pixel limits gets a final name. A header that
        // cannot be read is left to processing, which refuses it before
        // anything is decoded ([`check_side_file`] there too).
        if let Err(limit @ LimitError::Pixels { .. }) = check_side_file(&open.part, side_limit) {
            return Err(limit.into_io());
        }
        let record = open.record;
        let target = self.dir.join(self.manifest.sides[record].file_name());
        rename_no_replace(&open.part, &target)?;
        // Renamed: the side is no longer open, and there is no `.part` file
        // left for `abort_open_sides` to look for.
        self.open[slot(side)] = None;
        fault::hit(Point::SideRenamed)?;
        // Commit order: the side's name is durable before the manifest
        // that records it.
        fault::hit(Point::SyncSpoolDir)?;
        sync_dir(&self.dir)?;
        self.manifest.sides[record].complete = true;
        self.write_manifest().map_err(io::Error::other)
    }
}

/// Test only: a daemon job record for `out_dir`.
#[cfg(test)]
pub(crate) fn test_info(out_dir: &Path) -> JobInfo {
    JobInfo {
        origin: Origin::Daemon,
        out_dir: out_dir.to_path_buf(),
        name: None,
        on_failure: OnFailure::PublishPartial,
        keep_spool: false,
    }
}

/// Test only: the default limits without a free-space floor.
#[cfg(test)]
pub(crate) fn test_limits() -> SpoolLimits {
    SpoolLimits {
        min_free_bytes: 0,
        ..SpoolLimits::default()
    }
}

#[cfg(test)]
mod tests;
