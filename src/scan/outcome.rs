//! What `scand scan` reports: one [`JobResult`] per run, in the vocabulary the
//! trigger state machine needs (`crate::trigger`): did the job finish or
//! fail, is the scanner still reachable, and is the feeder empty.
//!
//! The scan itself ends in a [`ScanEnd`]; what became of the pages is a
//! [`Document`]; what became of the spool is a [`SpoolFate`]. [`JobResult`]
//! puts the three together with the scanner's state.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

use crate::esci2::session::SessionError;
use crate::esci2::token::DeviceError;
use crate::spool::LimitError;
use crate::trigger::{Event, Feeder, ScannerAfterJob};

/// The program finished its job: a complete document is published.
pub const EXIT_OK: u8 = 0;
/// The scan itself was fine (or nothing could be asked of it), but the pages
/// did not become a published document (OCR, publishing, or every side was
/// blank). The spool is kept.
pub const EXIT_FAILED: u8 = 1;
/// A usage error.
pub const EXIT_USAGE: u8 = 2;
/// The feeder is empty: nothing was scanned.
pub const EXIT_EMPTY_FEEDER: u8 = 3;
/// The scanner could not be reached or refused the job lock (somebody else
/// holds it): nothing was scanned.
pub const EXIT_UNREACHABLE: u8 = 4;
/// The scan ended early and an incomplete PDF of the pages scanned so far was
/// published.
pub const EXIT_PARTIAL: u8 = 5;
/// The scan ended early and nothing was published (`--on-failure keep-spool`,
/// no complete side, or the partial document itself failed). The spool is
/// kept if any side was scanned (always with `--keep-spool`).
pub const EXIT_SCAN_FAILED: u8 = 6;
/// Vision's compiled model failed its self-check and the repairs: nothing
/// was scanned (see [`crate::vision::health`]).
pub const EXIT_MODEL_DAMAGED: u8 = crate::vision::health::EXIT_MODEL_DAMAGED;
/// A Vision read did not answer within its limit, twice: nothing was
/// published and the spool is kept (see [`crate::vision::watch`]).
pub const EXIT_VISION_TIMEOUT: u8 = crate::vision::EXIT_VISION_TIMEOUT;

/// Whether the connection to the scanner was alive when the job ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Link {
    /// The session ended by our own decision (success, or we stopped it): the
    /// scanner answered to the end and was released with `FIN ` and unlock.
    Up,
    /// The connection failed (timeout, reset, closed) or never opened. The
    /// scanner may still be on the network; the caller must look again.
    Lost,
}

/// What the job knows of the scanner when it ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScannerStatus {
    pub link: Link,
    /// The feeder, if the session saw it: empty after a normal end (`lft` of
    /// zero) and after a paper-empty error; unknown (`None`) after a jam, a
    /// cancel, a stall or a lost connection.
    pub feeder: Option<Feeder>,
}

impl ScannerStatus {
    /// The trigger's view, when it is certain: the scanner is reachable and
    /// the feeder is known. `None` means the caller must ask the scanner
    /// (eSCL status) before feeding the state machine.
    #[must_use]
    pub fn after_job(&self) -> Option<ScannerAfterJob> {
        match (self.link, self.feeder) {
            (Link::Up, Some(feeder)) => Some(ScannerAfterJob::Present(feeder)),
            _ => None,
        }
    }
}

/// Why a scan ended early.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// The connection could not be opened.
    Unreachable(io::ErrorKind),
    /// The scanner refused the job lock: another client holds it.
    Busy,
    /// The scanner reported an error (a jam is `ADF`/`PJ`).
    Device(DeviceError),
    /// The scan was cancelled at the scanner (the Stop button).
    Cancelled,
    /// The scanner stopped making progress.
    Stalled,
    /// The connection failed in the middle of the job.
    ConnectionLost(io::ErrorKind),
    /// The scanner broke the protocol (a malformed frame or reply, an
    /// unexpected message, too many pages).
    Protocol(String),
    /// The spool could not store a side (a full disk, or data that is not a
    /// whole JPEG).
    Spool(String),
    /// A limit stopped the scan (a side or the job too large, too many
    /// sides, the deadline, the free-space floor) or refused a side (over
    /// the pixel limits): the scanner is treated as misbehaving, like a
    /// device error. The text is the limit, never document text.
    Limit(String),
    /// The job could not be set up and the scanner was never contacted (the
    /// output directory is not writable, the spool could not be created). The
    /// text is a path and an error kind, never document text. Used by the
    /// daemon, which has no exit status to report this with.
    NotStarted(String),
    /// A job an earlier run left in the spool, finished at start-up: the scan
    /// phase did not end normally (the program stopped during it) or the
    /// manifest says it failed.
    Interrupted,
}

/// A device error code as it is shown: it comes off the network, so it goes
/// through [`crate::escl::render_untrusted_bytes`] (trailing spaces trimmed
/// first).
fn show_code(code: [u8; 4]) -> String {
    let end = code.iter().rposition(|&b| b != b' ').map_or(0, |at| at + 1);
    crate::escl::render_untrusted_bytes(&code[..end])
}

impl Failure {
    /// The failure for a [`SessionError`] of a scan or of opening the
    /// session, and whether the connection was lost.
    #[must_use]
    pub fn from_session(error: &SessionError) -> (Self, Link) {
        match error {
            SessionError::Io(e) => (Self::ConnectionLost(e.kind()), Link::Lost),
            SessionError::Device { error } => (Self::Device(*error), Link::Up),
            SessionError::Cancelled => (Self::Cancelled, Link::Up),
            SessionError::Stalled { .. } => (Self::Stalled, Link::Up),
            SessionError::LockRefused { .. } => (Self::Busy, Link::Up),
            SessionError::Sink(e) => match LimitError::from_io(e) {
                Some(limit) => (Self::Limit(limit.to_string()), Link::Up),
                None => (Self::Spool(e.to_string()), Link::Up),
            },
            SessionError::Protocol(_)
            | SessionError::Token(_)
            | SessionError::Frame(_)
            | SessionError::TooManySides { .. }
            | SessionError::Closed => (Self::Protocol(error.to_string()), Link::Up),
        }
    }

    /// A short kind for the manifest and the logs; never document text.
    #[must_use]
    pub fn kind(&self) -> String {
        match self {
            Self::Unreachable(kind) => format!("unreachable: {kind}"),
            Self::Busy => "busy".to_owned(),
            Self::Device(e) => {
                format!("device error {}/{}", show_code(e.part), show_code(e.reason))
            }
            Self::Cancelled => "cancelled".to_owned(),
            Self::Stalled => "stalled".to_owned(),
            Self::ConnectionLost(kind) => format!("connection lost: {kind}"),
            Self::Protocol(_) => "protocol error".to_owned(),
            Self::Spool(_) => "spool error".to_owned(),
            Self::Limit(_) => "limit exceeded".to_owned(),
            Self::NotStarted(_) => "not started".to_owned(),
            Self::Interrupted => "interrupted".to_owned(),
        }
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreachable(kind) => write!(f, "cannot connect to the scanner ({kind})"),
            Self::Busy => f.write_str("the scanner refused the job lock (another client has it)"),
            Self::Device(e) => {
                let hint = if e.is_paper_empty() {
                    " (paper empty)"
                } else if e.is_paper_jam() {
                    " (paper jam)"
                } else {
                    ""
                };
                write!(
                    f,
                    "scanner error {}/{}{hint}",
                    show_code(e.part),
                    show_code(e.reason)
                )
            }
            Self::Cancelled => f.write_str("the scan was cancelled at the scanner"),
            Self::Stalled => f.write_str("the scanner stopped making progress"),
            Self::ConnectionLost(kind) => {
                write!(f, "the connection to the scanner failed ({kind})")
            }
            Self::Protocol(why) => write!(f, "the scanner broke the protocol: {why}"),
            Self::Spool(why) => write!(f, "the spool could not store a side: {why}"),
            Self::Limit(why) => write!(f, "the scan was stopped by a limit: {why}"),
            Self::NotStarted(why) => write!(f, "the job could not be set up: {why}"),
            Self::Interrupted => {
                f.write_str("the scan did not end normally (the program stopped during it)")
            }
        }
    }
}

/// How the scan ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScanEnd {
    /// Every sheet in the feeder was scanned.
    Complete,
    /// The feeder is empty; nothing was scanned.
    EmptyFeeder,
    /// The scan ended early.
    Failed(Failure),
}

/// Why no document was published.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NoDocument {
    /// There was nothing to publish: no side was completed.
    NothingScanned,
    /// `--on-failure keep-spool` after a failed scan.
    KeptByPolicy,
    /// Every completed side was blank.
    AllBlank,
    /// Processing or publishing failed; the text is an error kind and a path,
    /// never document text.
    Failed(String),
    /// Processing failed because a Vision read did not answer within its
    /// limit, twice ([`crate::vision::watch`]); the text names the page (or
    /// side) and the read. Handled as [`NoDocument::Failed`], except that the
    /// processing attempt stays counted: the program ends after it.
    VisionTimeout(String),
    /// A stop request arrived at a phase boundary: processing was left for
    /// the next start, and the spool is kept.
    Deferred,
}

/// What became of the pages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Document {
    Published {
        path: PathBuf,
        pages: usize,
        /// Built from the sides scanned before the scan failed.
        incomplete: bool,
        /// The file name holds a title a model wrote (document text): every
        /// log line shows [`log_path`] instead of the path.
        model_named: bool,
    },
    NotPublished(NoDocument),
}

/// What a log line shows in place of a model-written file name.
pub const HIDDEN_NAME: &str = "<named by model>";

/// `path` as a log line may show it: as it is, or, when its file name was
/// written by a model (`model_named`), its directory and [`HIDDEN_NAME`].
#[must_use]
pub fn log_path(path: &Path, model_named: bool) -> String {
    if !model_named {
        return path.display().to_string();
    }
    match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => {
            format!("{}/{HIDDEN_NAME}", dir.display())
        }
        _ => HIDDEN_NAME.to_owned(),
    }
}

/// What became of the spool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpoolFate {
    Removed,
    Kept(PathBuf),
}

/// The result of one run of `scand scan`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobResult {
    pub job_id: String,
    pub scan: ScanEnd,
    pub scanner: ScannerStatus,
    /// Sides the scanner completed (written whole to the spool).
    pub sides_scanned: usize,
    /// Indices (from 1) of the sides dropped as blank.
    pub blank_dropped: Vec<usize>,
    /// Indices (from 1) of the sides dropped as blank apart from the other
    /// side of their sheet showing through (`--blank-check show-through`).
    pub show_through_dropped: Vec<usize>,
    pub document: Document,
    pub spool: SpoolFate,
    /// Things worth saying that did not change the outcome (an incomplete
    /// transcript, a side whose blank check could not run).
    pub warnings: Vec<String>,
}

impl JobResult {
    /// Whether the trigger should hear `JobFinished`: the job did what it was
    /// started for. A complete scan that became a complete published
    /// document, or a feeder found empty (nothing was asked of it). Every
    /// other end is `JobFailed`, so the user is told.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        match self.scan {
            ScanEnd::EmptyFeeder => true,
            ScanEnd::Complete => matches!(
                self.document,
                Document::Published {
                    incomplete: false,
                    ..
                }
            ),
            ScanEnd::Failed(_) => false,
        }
    }

    /// The scanner as the trigger needs it, if the job is certain of it. See
    /// [`ScannerStatus::after_job`].
    #[must_use]
    pub fn after_job(&self) -> Option<ScannerAfterJob> {
        self.scanner.after_job()
    }

    /// The trigger event for this result. `polled` is what the caller saw of
    /// the scanner (eSCL status) and is used when the job itself is not
    /// certain ([`ScannerStatus::after_job`] is `None`).
    #[must_use]
    pub fn trigger_event(&self, polled: ScannerAfterJob) -> Event {
        let scanner = self.after_job().unwrap_or(polled);
        if self.is_finished() {
            Event::JobFinished(scanner)
        } else {
            Event::JobFailed(scanner)
        }
    }

    /// The process exit code (see the `EXIT_` constants).
    #[must_use]
    pub fn exit_code(&self) -> u8 {
        match (&self.scan, &self.document) {
            (_, Document::NotPublished(NoDocument::VisionTimeout(_))) => EXIT_VISION_TIMEOUT,
            (ScanEnd::EmptyFeeder, _) => EXIT_EMPTY_FEEDER,
            (ScanEnd::Failed(Failure::Unreachable(_) | Failure::Busy), _) => EXIT_UNREACHABLE,
            (ScanEnd::Failed(_), Document::Published { .. }) => EXIT_PARTIAL,
            (ScanEnd::Failed(_), Document::NotPublished(_)) => EXIT_SCAN_FAILED,
            (
                ScanEnd::Complete,
                Document::Published {
                    incomplete: false, ..
                },
            ) => EXIT_OK,
            (ScanEnd::Complete, _) => EXIT_FAILED,
        }
    }
}

pub mod wire;

#[cfg(test)]
mod tests;
