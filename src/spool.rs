//! The job spool: every page side on disk before any OCR (`DESIGN.md`
//! "Document flow", step 2, and its failure rule "Scanned pages are never
//! lost").
//!
//! One job, one directory `ROOT/<job-id>`, created fresh (a directory that
//! already exists is refused, even an empty one) with mode 0700. Inside:
//!
//! * `side-NNNN.jpg`, one per completed side, `NNNN` the side's 1-based index
//!   in the order the scanner started the pages (so page order is fixed:
//!   sheet 1 front, sheet 1 back, sheet 2 front, ...). A side is written to
//!   `side-NNNN.jpg.part` as its data arrives and renamed to its final name
//!   only when the page ended, the data starts with the JPEG start marker and
//!   ends with the end marker, and the bytes are on disk (`fsync`). A name
//!   without `.part` therefore always holds a complete JPEG. A failure in the
//!   middle of a side deletes its `.part` file.
//! * `manifest.json`, rewritten atomically (temporary file, `fsync`, rename)
//!   whenever it changes: format version, job id, start time (local, RFC
//!   3339), the scan parameters, the job's phase and failure kind, and per
//!   side its index, sheet, face (`front` or `back`), file name, byte length,
//!   `complete` and `blank`. It holds counts and kinds only, never text from
//!   a page.
//!
//! All files are created exclusively with mode 0600.
//!
//! # Memory
//!
//! [`Spool`] is the [`ScanSink`]. Each open side holds a [`File`], a byte
//! counter and four bytes of marker bookkeeping: the chunks the session lends
//! it are written straight through, with no buffer (`File` is unbuffered), so
//! nothing in the type can hold a side. A side of any size costs the same
//! memory as an empty one.

use std::fmt;
use std::fs::{self, DirBuilder, File};
use std::io::{self, Write};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};

use chrono::{DateTime, FixedOffset};
use serde_json::{Value, json};

use crate::esci2::session::ScanSink;
use crate::esci2::token::{ImageFormat, PageEnd, PageStart, ParaParams, Side};
use crate::publish::{create_private_file, rename_no_replace};

/// The temporary name a manifest is written under before it replaces the
/// real one.
const MANIFEST_TEMP: &str = "manifest.json.new";

/// What the first two bytes of a JPEG are.
const JPEG_START: [u8; 2] = [0xFF, 0xD8];

/// What a complete JPEG ends with (before any zero padding).
const JPEG_END: [u8; 2] = [0xFF, 0xD9];

/// The manifest's file name.
pub const MANIFEST_NAME: &str = "manifest.json";

/// The manifest format version.
pub const MANIFEST_VERSION: u32 = 1;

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

/// The scan parameters, as the manifest records them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobParams {
    pub dpi: u32,
    /// The scanner's JPEG quality, or `None` for raw rows.
    pub jpeg_quality: Option<u16>,
    pub block_size: u32,
    /// Acquisition area in pixels at `dpi`: x, y, width, height.
    pub area: [u32; 4],
}

impl JobParams {
    /// The parameters of a `PARA` request.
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
    /// The file's name inside the job directory (`side-0001.jpg`).
    pub file: String,
    /// Bytes received (and, when `complete`, bytes in the file).
    pub bytes: u64,
    /// The page ended and the file is a whole JPEG under its final name.
    pub complete: bool,
    /// The side was dropped as blank.
    pub blank: bool,
}

/// The manifest's content.
#[derive(Debug, Clone, PartialEq)]
pub struct Manifest {
    pub job_id: String,
    pub started: DateTime<FixedOffset>,
    pub params: JobParams,
    pub phase: Phase,
    /// What ended the scan early: a kind, never document text.
    pub failure: Option<String>,
    /// The published document's path, once there is one.
    pub published: Option<String>,
    pub sides: Vec<SideRecord>,
}

impl Manifest {
    /// The manifest as JSON text.
    #[must_use]
    pub fn to_json(&self) -> String {
        let sides: Vec<Value> = self
            .sides
            .iter()
            .map(|s| {
                json!({
                    "index": s.index,
                    "sheet": s.sheet,
                    "face": match s.face { Side::A => "front", Side::B => "back" },
                    "file": s.file,
                    "bytes": s.bytes,
                    "complete": s.complete,
                    "blank": s.blank,
                })
            })
            .collect();
        let doc = json!({
            "version": MANIFEST_VERSION,
            "job_id": self.job_id,
            "started": self.started.to_rfc3339(),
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
            },
            "phase": self.phase.name(),
            "failure": self.failure,
            "published": self.published,
            "sides": sides,
        });
        let mut text = serde_json::to_string_pretty(&doc).unwrap_or_default();
        text.push('\n');
        text
    }

    /// Parse a manifest written by [`Manifest::to_json`].
    ///
    /// # Errors
    /// [`SpoolError::Manifest`] for text that is not a manifest of this
    /// version.
    pub fn from_json(text: &str) -> Result<Self, SpoolError> {
        let doc: Value =
            serde_json::from_str(text).map_err(|e| SpoolError::Manifest(e.to_string()))?;
        if doc.get("version").and_then(Value::as_u64) != Some(u64::from(MANIFEST_VERSION)) {
            return Err(bad("not a version 1 manifest"));
        }
        let params = doc.get("params").ok_or_else(|| bad("no params"))?;
        let area = params.get("area").ok_or_else(|| bad("no area"))?;
        let sides = doc
            .get("sides")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("no sides"))?
            .iter()
            .map(side_from_json)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            job_id: string(&doc, "job_id")?,
            started: DateTime::parse_from_rfc3339(&string(&doc, "started")?)
                .map_err(|e| bad(&format!("started: {e}")))?,
            params: JobParams {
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
            },
            phase: Phase::from_name(&string(&doc, "phase")?)?,
            failure: optional_string(&doc, "failure")?,
            published: optional_string(&doc, "published")?,
            sides,
        })
    }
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
        file: string(v, "file")?,
        bytes: number(v, "bytes")?,
        complete: flag("complete")?,
        blank: flag("blank")?,
    })
}

impl Phase {
    fn name(self) -> &'static str {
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

/// Why the spool could not do something.
#[derive(Debug)]
pub enum SpoolError {
    /// The job directory already exists; nothing was touched.
    Exists(PathBuf),
    /// A file operation failed.
    Io { path: PathBuf, source: io::Error },
    /// A manifest could not be read.
    Manifest(String),
    /// Another process (or another handle in this one) holds the job
    /// directory open: a job is running in it right now.
    Locked(PathBuf),
}

impl fmt::Display for SpoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Locked(path) => write!(f, "{}: the job is in use", path.display()),
            Self::Exists(path) => write!(f, "{}: the job directory already exists", path.display()),
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Manifest(why) => write!(f, "unreadable manifest: {why}"),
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

/// Open the job directory and take its exclusive lock without waiting.
fn lock_dir(dir: &Path) -> Result<File, SpoolError> {
    let handle = File::open(dir).map_err(|e| io_error(dir, e))?;
    match rustix::fs::flock(
        &handle,
        rustix::fs::FlockOperation::NonBlockingLockExclusive,
    ) {
        Ok(()) => Ok(handle),
        Err(rustix::io::Errno::WOULDBLOCK) => Err(SpoolError::Locked(dir.to_path_buf())),
        Err(e) => Err(io_error(dir, e.into())),
    }
}

fn io_error(path: &Path, source: io::Error) -> SpoolError {
    SpoolError::Io {
        path: path.to_path_buf(),
        source,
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

/// A job's spool directory. See the module documentation.
pub struct Spool {
    dir: PathBuf,
    manifest: Manifest,
    open: [Option<OpenSide>; 2],
    sheet: u32,
    /// The job directory, held open with an exclusive `flock` for as long as
    /// the spool lives: it says "a job is running here" to a start-up
    /// recovery in another process, and the system drops it when the process
    /// dies, so a crashed job's spool is never mistaken for a live one.
    #[allow(dead_code)] // never read: it is held, and dropping it unlocks
    lock: Option<File>,
}

impl Spool {
    /// Create the job directory `root/job_id` (and `root`, owner-only, if it
    /// is missing) and write the first manifest.
    ///
    /// # Errors
    /// [`SpoolError::Exists`] if `root/job_id` exists, [`SpoolError::Io`]
    /// otherwise.
    pub fn create(
        root: &Path,
        job_id: &str,
        started: DateTime<FixedOffset>,
        params: JobParams,
    ) -> Result<Self, SpoolError> {
        let dir = root.join(job_id);
        if job_id.is_empty() || job_id == "." || job_id == ".." || job_id.contains(['/', '\0']) {
            return Err(io_error(
                &dir,
                io::Error::new(io::ErrorKind::InvalidInput, "not a usable job id"),
            ));
        }
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(root)
            .map_err(|e| io_error(root, e))?;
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
                phase: Phase::Scanning,
                failure: None,
                published: None,
                sides: Vec::new(),
            },
            open: [None, None],
            sheet: 0,
            lock: Some(lock),
        };
        if let Err(e) = spool.write_manifest() {
            // The directory is this call's own and holds nothing else.
            let _ = fs::remove_dir_all(&spool.dir);
            return Err(e);
        }
        Ok(spool)
    }

    /// Open a job directory an earlier run left behind, for recovery.
    ///
    /// The directory is locked exclusively (and stays locked until the
    /// spool is dropped), so a job that is running in it right now, in any
    /// process, makes this fail with [`SpoolError::Locked`] and is never
    /// touched. A side the manifest calls incomplete is repaired: a leftover
    /// `.part` file is deleted, and a file under the side's final name that
    /// is a whole JPEG (the program died between the rename and the manifest
    /// write) makes the side complete again.
    ///
    /// # Errors
    /// [`SpoolError::Locked`], [`SpoolError::Manifest`] for a missing or
    /// unreadable manifest, [`SpoolError::Io`] otherwise.
    pub fn open(dir: &Path) -> Result<Self, SpoolError> {
        let lock = lock_dir(dir)?;
        let manifest_path = dir.join(MANIFEST_NAME);
        let text = fs::read_to_string(&manifest_path).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                bad("there is no manifest")
            } else {
                io_error(&manifest_path, e)
            }
        })?;
        let mut manifest = Manifest::from_json(&text)?;
        let mut changed = false;
        // Files a crash can leave: unfinished side data and a half-written
        // manifest. Neither is a record of anything.
        let entries = fs::read_dir(dir).map_err(|e| io_error(dir, e))?;
        for entry in entries {
            let entry = entry.map_err(|e| io_error(dir, e))?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.ends_with(".part") || name == MANIFEST_TEMP {
                fs::remove_file(entry.path()).map_err(|e| io_error(&entry.path(), e))?;
            }
        }
        for side in manifest.sides.iter_mut().filter(|s| !s.complete) {
            let path = dir.join(&side.file);
            // The program died between the rename and the manifest write: a
            // whole JPEG under the final name is a completed side.
            if let Ok(bytes) = fs::read(&path)
                && bytes.starts_with(&JPEG_START)
                && crate::pipeline::jpeg_is_complete(&bytes)
            {
                side.complete = true;
                side.bytes = bytes.len() as u64;
                changed = true;
            }
        }
        let sheet = manifest.sides.iter().map(|s| s.sheet).max().unwrap_or(0);
        let spool = Self {
            dir: dir.to_path_buf(),
            manifest,
            open: [None, None],
            sheet,
            lock: Some(lock),
        };
        if changed {
            spool.write_manifest()?;
        }
        Ok(spool)
    }

    /// Rewrite the manifest atomically: a new file beside it, flushed to
    /// disk, renamed over it.
    fn write_manifest(&self) -> Result<(), SpoolError> {
        let temp = self.dir.join(MANIFEST_TEMP);
        let target = self.dir.join(MANIFEST_NAME);
        // A leftover of a crash would make the exclusive create fail.
        let _ = fs::remove_file(&temp);
        let mut file = create_private_file(&temp).map_err(|e| io_error(&temp, e))?;
        let written = file
            .write_all(self.manifest.to_json().as_bytes())
            .and_then(|()| file.sync_all());
        drop(file);
        written
            .and_then(|()| fs::rename(&temp, &target))
            .map_err(|e| {
                let _ = fs::remove_file(&temp);
                io_error(&target, e)
            })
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

    /// The path of a side's file.
    #[must_use]
    pub fn side_path(&self, side: &SideRecord) -> PathBuf {
        self.dir.join(&side.file)
    }

    /// The completed sides, in index order.
    pub fn completed(&self) -> impl Iterator<Item = &SideRecord> {
        self.manifest.sides.iter().filter(|s| s.complete)
    }

    /// Read a completed side's bytes.
    ///
    /// # Errors
    /// The read's error.
    pub fn read_side(&self, side: &SideRecord) -> io::Result<Vec<u8>> {
        fs::read(self.side_path(side))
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

    /// Record that these sides (by index) were dropped as blank and write the
    /// manifest.
    ///
    /// # Errors
    /// The manifest write's error.
    pub fn mark_blank(&mut self, indices: &[usize]) -> Result<(), SpoolError> {
        for side in &mut self.manifest.sides {
            if indices.contains(&side.index) {
                side.blank = true;
            }
        }
        self.write_manifest()
    }

    /// Record the published document's path and write the manifest.
    ///
    /// # Errors
    /// The manifest write's error.
    pub fn set_published(&mut self, path: &Path) -> Result<(), SpoolError> {
        self.manifest.published = Some(path.display().to_string());
        self.write_manifest()
    }

    /// Delete the job directory and everything in it.
    ///
    /// # Errors
    /// The removal's error.
    pub fn remove(mut self) -> Result<(), SpoolError> {
        self.abort_open_sides();
        fs::remove_dir_all(&self.dir).map_err(|e| io_error(&self.dir, e))
    }
}

impl Drop for Spool {
    fn drop(&mut self) {
        self.abort_open_sides();
    }
}

impl ScanSink for Spool {
    fn side_started(&mut self, side: Side, _page: PageStart) -> io::Result<()> {
        if self.open[slot(side)].is_some() {
            return Err(out_of_order("a page started on a side that is still open"));
        }
        let index = self.manifest.sides.len() + 1;
        let file_name = format!("side-{index:04}.jpg");
        let part = self.dir.join(format!("{file_name}.part"));
        let file = create_private_file(&part)?;
        if self.sheet == 0 || side == Side::A {
            self.sheet += 1;
        }
        self.manifest.sides.push(SideRecord {
            index,
            sheet: self.sheet,
            face: side,
            file: file_name,
            bytes: 0,
            complete: false,
            blank: false,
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
        let open = self.open[slot(side)]
            .as_mut()
            .ok_or_else(|| out_of_order("image data with no page open on that side"))?;
        open.track(chunk)?;
        // Straight to the file: nothing is buffered here.
        open.file.write_all(chunk)?;
        self.manifest.sides[open.record].bytes += chunk.len() as u64;
        Ok(())
    }

    fn side_ended(&mut self, side: Side, _page: PageEnd) -> io::Result<()> {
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
        let record = open.record;
        let target = self.dir.join(&self.manifest.sides[record].file);
        rename_no_replace(&open.part, &target)?;
        // Renamed: the side is no longer open, and there is no `.part` file
        // left for `abort_open_sides` to look for.
        self.open[slot(side)] = None;
        self.manifest.sides[record].complete = true;
        self.write_manifest().map_err(io::Error::other)
    }
}

#[cfg(test)]
mod tests;
