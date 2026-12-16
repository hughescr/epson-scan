//! The local model engines as readers: `engine:paddle` (`PaddleOCR-VL`) and
//! `engine:ovis` (`OvisOCR2`).
//!
//! Each engine is a separate program (`paddle-serve`, `ovis-serve`, built from
//! `engine/paddle` and `engine/ovis`) that this crate starts as a child
//! process and talks to over its stdin and stdout. The engines are GPL code;
//! keeping them in their own processes keeps them out of this crate's binary.
//! The server loads its model once and then reads whole batches until its
//! stdin closes, so a document costs one model load and a few batch calls,
//! not one load or one HTTP request per item.
//!
//! # Protocol (version 1)
//!
//! Every message is a frame: a 4-byte big-endian length, a UTF-8 JSON object
//! of that length, and (requests only) the item images back to back. A frame
//! whose JSON repeats a key in one object breaks the protocol. The server's
//! first frame is a hello that names the engine, the protocol version, the
//! model directory, its [`model_hash`], and the server's limits (items per
//! request, bytes per item, bytes per request); the client checks all of
//! them and sends nothing above the limits. A request
//! (`{"type":"read","id":..,"items":[{"id":..,"len":..}],"options":{..}}`)
//! holds at most one batch ([`EngineKind::batch_limit`]: 48 crops, 64 pages)
//! or the server's lower limit. With the opt-in `paddle_request_items`
//! (`--paddle-request-items`, 48 to 256) a `paddle` reader takes larger
//! requests: the pipeline still hands it its document in batches of 48, and
//! joins those that wait together into one call, which goes as one request,
//! so the engine plans its own batches across all of them
//! ([`Reader::request_limit`]). That trades a larger failure domain (a
//! request that fails as a whole fails every crop in it), a longer deadline
//! before a hung server is noticed, and a lane order that is not first
//! in, first out across readers, for throughput; it is not
//! failure-equivalent to the default. Its reply
//! (`{"type":"result","id":..,"items":[..]}`) has one
//! entry per item, matched by id, with exactly one of `text` (a string) and
//! `error` (`image`, `truncated` or `engine`). A reply with `"exiting": true`
//! comes from a server that hit a panic in its engine: its items carry
//! errors, and the server exits after it. The server sends nothing else: a
//! frame that arrives while no request is waiting for it, or before the
//! request has been written in full, breaks the protocol. Images travel only
//! in the pipe: no file is written, so a scan never touches the disk on the
//! way and nothing is left behind by a crash. `engine/*/ARCHITECTURE.md` has
//! the whole protocol. The request's `options` hold `pixel_scale` (a
//! resolution cap), `max_pixels` (`ovis`), and for `paddle` the optional
//! `min_pixels` (its input floor), sent only when below the model's own. For
//! `ovis` with speculative decoding they also hold `spec`, and each page's
//! hint goes in its item as `hint_text` ([`PageHint`]). The server's hello
//! lists the optional options it accepts (`options`, empty if absent): a
//! reader with a floor below the model's own refuses a server that does not
//! list `min_pixels` ([`ReadError::EngineTooOld`]) before any request is
//! sent, a reader asking for speculative decoding sends `spec` and the hints
//! only to a server that lists `spec`, and a default reader ignores the list.
//!
//! # Strips
//!
//! A `paddle` reader with `paddle_strip_lines` and a `paddle_min_pixels` of at
//! most [`MAX_STRIP_MIN_PIXELS`] asks the pipeline for strips
//! ([`Reader::strip_policy`]): each block is cut into pieces of a few lines,
//! one batch item each, and the lane joins their readings.
//!
//! # Page input
//!
//! An `ovis` reader of `page` scope with `ovis_compact` or an
//! `ovis_glyph_px` above 0 asks the pipeline for reshaped pages
//! ([`Reader::page_policy`]): each page is cropped to its ink with its blank
//! bands shrunk, and/or scaled so its smallest print is `ovis_glyph_px`
//! pixels tall at the model's input, and sent on the exact grid the server
//! would resize it to (so the server does not resize it again). The request
//! is otherwise the same, `max_pixels` included. A page that cannot safely be
//! reshaped is sent unreshaped. See [`crate::pipeline::compact`].
//!
//! # Failure
//!
//! The server runs in its own process group. One deadline per request
//! ([`EngineReader::batch_deadline`]: the reader timeout plus a per-item
//! allowance for each item of the request, so it grows with the request)
//! covers both writing the whole request and receiving a valid reply: the
//! request is written without blocking (the pipe is non-blocking, and the
//! writer waits for room with `poll` only until the deadline), so a server
//! that stops reading cannot hold the caller. A request that misses its
//! deadline, a reply that breaks the protocol, a reply that says the server
//! is exiting, or a server that exits fails the request: the whole group is
//! killed (before anything waits on it) and the next request starts a new
//! server, at most once per document ([`MAX_RESTARTS`]). An item the engine
//! could not read (a bad image, a cut off reading) fails alone. Under a stop
//! flag ([`Reader::read_batch_until`]) every wait looks at the flag: the
//! wait for the reader's state and for the GPU (held by another call) every
//! 5 ms, the server's start and the wait for the reply every
//! [`STOP_SLICE`], and the write before every write and wait for room. A stop
//! gives up the request (its group is killed, its items fail as stopped) and
//! starts no other; a server killed for a stop has not failed, so it does not
//! use the document's restart. Dropping the
//! reader kills the server, and so does [`stop_servers`] (the program's
//! shutdown), after which no server starts again in this process. A reader
//! whose state lock was poisoned by a panic discards its server.
//!
//! The engines share the GPU, and a loaded GPU makes each of them several
//! times slower, so requests of all engine readers in this process run one at
//! a time (a process-wide lock), whichever document they belong to.
//!
//! # The server program
//!
//! Parsing an `engine:` spec
//! ([`parse_spec_with_engines`](super::parse_spec_with_engines)) finds the
//! program in the engine directory (`--engine-dir`, `engine_dir`, which must
//! be an absolute path, or the running executable's own directory, its
//! symbolic links resolved: in `Scand.app`, `Contents/MacOS`, also when the
//! program was run through the command link), resolves it to its canonical
//! path, and accepts it only if
//! it is a regular, executable file owned by the user or by root and not
//! writable by group or others, in a directory with the same ownership and
//! permissions. The reader runs exactly that resolved path, with an
//! environment of only `HOME`, `TMPDIR` and `USER` ([`SERVER_ENV`]).
//!
//! # Privacy
//!
//! The server's stderr carries timings and counts only; this client keeps
//! its last few kilobytes for error details and prints none of it. Of each
//! line it keeps only the numbers of the two per-request formats, matched
//! exactly (`timings`): the run's `engine request:` lines
//! ([`Reader::take_timings`]) are written from those numbers alone. Errors
//! follow [`ReadError`]'s rule: the engine's messages are only in
//! [`ReadError::reveal`].

use std::collections::HashSet;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TryRecvError};
use std::sync::{Arc, LockResult, Mutex, MutexGuard, PoisonError, TryLockError};
use std::thread;
use std::time::{Duration, Instant};

use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::fs::{FileType, Mode, OFlags, fcntl_getfl, fcntl_setfl, fstat};
use serde_json::{Map, Value, json};

use super::group::{self, Group};
use super::sanitise::MAX_READING;
use super::{
    BatchItem, DEFAULT_TIMEOUT, HintWait, PageHint, PagePolicy, ReadError, Reader, Scope,
    SpecError, StripPolicy,
};

/// The protocol version this client speaks.
pub const PROTOCOL: u64 = 1;

/// The default resolution cap of `engine:paddle`, in dots per inch: a crop of
/// a scan above it is scaled down by the engine to this resolution
/// (`paddle_max_dpi`, `--paddle-max-dpi`).
pub const DEFAULT_PADDLE_MAX_DPI: u32 = 200;

/// The smallest `paddle_max_dpi` accepted.
pub const MIN_PADDLE_MAX_DPI: u32 = 50;

/// The largest `paddle_max_dpi` accepted.
pub const MAX_PADDLE_MAX_DPI: u32 = 2400;

/// The default minimum input size of `engine:paddle`, in pixels: the model's
/// own `min_pixels` (144 x 28 x 28). A crop smaller than this is enlarged to
/// it. The engine is sent no floor at this value (`paddle_min_pixels`,
/// `--paddle-min-pixels`).
pub const DEFAULT_PADDLE_MIN_PIXELS: u32 = 112_896;

/// The smallest `paddle_min_pixels` accepted: half the model's floor (72 x
/// 28 x 28).
pub const MIN_PADDLE_MIN_PIXELS: u32 = 56_448;

/// The largest `paddle_min_pixels` accepted: the model's own floor.
pub const MAX_PADDLE_MIN_PIXELS: u32 = DEFAULT_PADDLE_MIN_PIXELS;

/// The largest `paddle_min_pixels` that goes with `paddle_strip_lines`: a
/// strip read at the model's full floor is enlarged, which corrupts digit
/// columns.
pub const MAX_STRIP_MIN_PIXELS: u32 = 56_448;

/// The default of `paddle_strip_lines`: 0, no strips (a block is read whole).
pub const DEFAULT_PADDLE_STRIP_LINES: u32 = 0;

/// The fewest `paddle_strip_lines` accepted besides 0.
pub const MIN_PADDLE_STRIP_LINES: u32 = 3;

/// The most `paddle_strip_lines` accepted.
pub const MAX_PADDLE_STRIP_LINES: u32 = 6;

/// The default pixel budget of one `engine:ovis` page: a larger page is
/// scaled down by the engine to about this many pixels, 2048 x 2048
/// (`ovis_max_pixels`, `--ovis-max-pixels`).
pub const DEFAULT_OVIS_MAX_PIXELS: u64 = 2048 * 2048;

/// The smallest `ovis_max_pixels` accepted (the engine's own minimum).
pub const MIN_OVIS_MAX_PIXELS: u64 = 200_704;

/// The largest `ovis_max_pixels` accepted (4096 x 4096, the engine's limit).
pub const MAX_OVIS_MAX_PIXELS: u64 = 16_777_216;

/// The default of `ovis_glyph_px`: 0, no print-size scaling (a page is scaled
/// only by the pixel budget).
pub const DEFAULT_OVIS_GLYPH_PX: u32 = 0;

/// The fewest `ovis_glyph_px` accepted besides 0.
pub const MIN_OVIS_GLYPH_PX: u32 = 14;

/// The most `ovis_glyph_px` accepted.
pub const MAX_OVIS_GLYPH_PX: u32 = 32;

/// The default of `ovis_compact`: off.
pub const DEFAULT_OVIS_COMPACT: bool = false;

/// The default of `ovis_spec`: on (`engine:ovis` asks its server for
/// speculative decoding with each page's Vision text as a hint, unless
/// `--no-ovis-spec` or `ovis_spec: false` turns it off). The readings are
/// the same either way; on the synthetic pages, documents of 1 to 10 pages
/// ran 1.05 to 1.28 times faster (`engine/ovis/ARCHITECTURE.md`, 4.4).
pub const DEFAULT_OVIS_SPEC: bool = true;

/// `--ovis-spec` (on) or `--no-ovis-spec` (off) given as `flag` when the
/// command line so far set `current`: the new setting (`None` for another
/// flag), or the usage error when both are given.
///
/// # Errors
/// Both flags on one command line.
pub fn spec_flag(flag: &str, current: Option<bool>) -> Result<Option<bool>, String> {
    let wanted = match flag {
        "--ovis-spec" => true,
        "--no-ovis-spec" => false,
        _ => return Ok(None),
    };
    if current == Some(!wanted) {
        return Err("--ovis-spec and --no-ovis-spec cannot be used together".to_owned());
    }
    Ok(Some(wanted))
}

/// The longest hint sent with a page, in bytes of UTF-8: a longer one is
/// cut at the last character boundary within it (the server's limit).
pub const MAX_HINT_BYTES: usize = 32 << 10;

/// The largest request header a server takes (the protocol's limit): hints
/// that would make a header larger are left out, from the last item back.
pub const MAX_HEADER_BYTES: usize = 1 << 20;

/// The most items sent in one request (the protocol's limit; a server's
/// hello may set a lower one).
pub const MAX_ITEMS: usize = 256;

/// The default of `paddle_request_items`: one batch of crops (48), so
/// `engine:paddle`'s batches are never joined and every request is one batch,
/// sent first in, first out with the other readers' batches.
pub const DEFAULT_PADDLE_REQUEST_ITEMS: u32 = 48;

/// The fewest `paddle_request_items` accepted: one batch.
pub const MIN_PADDLE_REQUEST_ITEMS: u32 = DEFAULT_PADDLE_REQUEST_ITEMS;

/// The most `paddle_request_items` accepted: the protocol's [`MAX_ITEMS`].
pub const MAX_PADDLE_REQUEST_ITEMS: u32 = 256;

/// The largest image sent as one item, in bytes (the protocol's limit; a
/// server's hello may set a lower one).
pub const MAX_ITEM_BYTES: usize = 64 << 20;

/// How often a request in flight looks at the run's stop flag: the longest a
/// stop waits for an engine request before the server is killed.
pub const STOP_SLICE: Duration = Duration::from_millis(100);

/// How long [`Reader::take_timings`] waits for the servers' timings of the
/// requests that answered (written before each reply, so normally already
/// read).
const TIMINGS_WAIT: Duration = Duration::from_millis(500);

/// The most image bytes sent in one request (the protocol's limit; a
/// server's hello may set a lower one).
pub const MAX_REQUEST_BYTES: usize = 1 << 30;

/// The largest reply frame accepted, in bytes; a larger one fails its batch.
pub const MAX_REPLY_BYTES: usize = 64 << 20;

/// How long a new server may take to load its model and say hello.
pub const STARTUP_TIMEOUT: Duration = Duration::from_secs(120);

/// The longest an `ovis` request with speculative decoding waits for its
/// pages' hints ([`PageHint::wait`]), counted from the start of the batch
/// call (before it waits for the reader's state or the GPU): the last
/// resort only. The pipeline settles every cell once Vision's recognition
/// call returns (or the run unwinds), and that call has a deadline of its
/// own per read. Past it the cells still waiting are closed, their pages go
/// without a hint, and the run's log says how many hints did not come
/// ([`Reader::take_timings`]).
pub const HINT_TIMEOUT: Duration = Duration::from_secs(600);

/// The longest hint wait [`EngineReader::with_hint_timeout`] accepts.
const MAX_HINT_TIMEOUT: Duration = Duration::from_hours(24);

/// How many times a server is started again in one document after it failed.
pub const MAX_RESTARTS: usize = 1;

/// The environment variables a server is started with (when they are set in
/// this process); every other variable is left out. The engines need the
/// home directory and the temporary directory (Metal's shader cache), and
/// `USER` names the user to the system's frameworks.
pub const SERVER_ENV: [&str; 3] = ["HOME", "TMPDIR", "USER"];

/// The largest `config.json` hashed for [`model_hash`].
const MAX_CONFIG_BYTES: u64 = 16 << 20;

/// The largest safetensors header hashed for [`model_hash`] (the protocol's
/// limit).
const MAX_TENSOR_HEADER: u64 = 100 << 20;

/// How much of the end of the server's stderr is kept for error details.
const STDERR_TAIL: usize = 4096;

/// How long the writer waits for room in the pipe before it looks for an
/// early reply again.
const WRITE_SLICE: Duration = Duration::from_millis(50);

/// Held while any engine reader of this process runs a batch or starts a
/// server: the engines share one GPU.
static GPU: Mutex<()> = Mutex::new(());

/// How often a wait for a reader's state or for the GPU looks at the stop
/// flag.
const LOCK_SLICE: Duration = Duration::from_millis(5);

/// `mutex`, locked once it is free (a poisoned lock as the error). With a
/// stop flag the wait looks at the flag every [`LOCK_SLICE`] and gives up
/// (`None`) once it is set, so a stop never waits for another call that
/// holds the lock.
fn lock_until<'m, T>(
    mutex: &'m Mutex<T>,
    stop: Option<&AtomicBool>,
) -> Option<LockResult<MutexGuard<'m, T>>> {
    if stop.is_none() {
        return Some(mutex.lock());
    }
    loop {
        if stopping(stop) {
            return None;
        }
        match mutex.try_lock() {
            Ok(guard) => return Some(Ok(guard)),
            Err(TryLockError::Poisoned(poisoned)) => return Some(Err(poisoned)),
            Err(TryLockError::WouldBlock) => thread::sleep(LOCK_SLICE),
        }
    }
}

/// Kill and reap every engine server of this process, and start none after
/// this. The program's shutdown calls it on every exit path (a job thread
/// that is still running then fails its batches instead of starting a new
/// server). Returns how many servers were still running.
#[must_use = "the count tells whether any server was still running"]
pub fn stop_servers() -> usize {
    group::stop_all()
}

/// A local model engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngineKind {
    /// `PaddleOCR-VL` 1.8: reads one block crop per item, with the prompt
    /// `OCR:`.
    Paddle,
    /// `OvisOCR2`: reads one whole page per item, with its documented prompt.
    Ovis,
}

impl EngineKind {
    /// The engine named in an `engine:<name>` spec.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "paddle" => Some(Self::Paddle),
            "ovis" => Some(Self::Ovis),
            _ => None,
        }
    }

    /// The name used in specs and in the server's hello.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Paddle => "paddle",
            Self::Ovis => "ovis",
        }
    }

    /// The file name of the server program.
    #[must_use]
    pub fn program(self) -> &'static str {
        match self {
            Self::Paddle => "paddle-serve",
            Self::Ovis => "ovis-serve",
        }
    }

    /// The model family, as [`model_family`] finds it in a model id.
    #[must_use]
    pub fn family(self) -> &'static str {
        match self {
            Self::Paddle => "paddleocr",
            Self::Ovis => "ovisocr",
        }
    }

    /// The files of the model directory that the engine loads; each must be
    /// a regular file ([`check_model_files`]).
    #[must_use]
    pub fn model_files(self) -> &'static [&'static str] {
        match self {
            Self::Paddle => &[
                "config.json",
                "preprocessor_config.json",
                "tokenizer.json",
                "model.safetensors",
            ],
            Self::Ovis => &["config.json", "tokenizer.json", "model.safetensors"],
        }
    }

    /// What one item is by default: a block crop for `PaddleOCR-VL` (it is
    /// documented to read one cropped region per call), a page for
    /// `OvisOCR2`.
    #[must_use]
    pub fn scope(self) -> Scope {
        match self {
            Self::Paddle => Scope::Block,
            Self::Ovis => Scope::Page,
        }
    }

    /// The most items in one batch, the unit in which the pipeline hands a
    /// document's items to the engine as they are made: 48 crops for
    /// `PaddleOCR-VL` (about what its 8 GiB memory budget holds at once, so
    /// the first batch of a document starts early), 64 pages for `OvisOCR2`
    /// (it decodes at most 16 pages at a time whatever the batch, within a
    /// KV cache budget, and gives a finished page's row to the next page of
    /// the batch, so a larger batch keeps its rows full for longer).
    #[must_use]
    pub fn batch_limit(self) -> usize {
        match self {
            Self::Paddle => 48,
            Self::Ovis => 64,
        }
    }

    /// The time each item adds to a batch's deadline.
    #[must_use]
    pub fn per_item(self) -> Duration {
        match self {
            Self::Paddle => Duration::from_secs(5),
            Self::Ovis => Duration::from_secs(60),
        }
    }

    /// The model directory below the home directory `home`: scand's model
    /// folder, which `scand install` provisions
    /// (`~/Library/Application Support/scand/models/<name>`, see
    /// [`crate::models`]). `None` without a home.
    #[must_use]
    pub fn default_model_dir(self, home: Option<&Path>) -> Option<PathBuf> {
        Some(home?.join(self.default_model_relative()))
    }

    fn default_model_relative(self) -> PathBuf {
        Path::new(crate::models::MODELS_RELATIVE).join(self.name())
    }
}

/// The OCR model family that a model id names, if a local engine runs it:
/// `paddleocr` or `ovisocr`, compared without regard to case. This is a
/// heuristic on the name only: an LM Studio model id is an alias that cannot
/// be traced to a directory, so two readers whose ids name one family count
/// as one voice ([`super::distinct`]).
#[must_use]
pub fn model_family(model: &str) -> Option<&'static str> {
    let model = model.to_ascii_lowercase();
    if model.contains("paddleocr") {
        Some(EngineKind::Paddle.family())
    } else if model.contains("ovisocr") {
        Some(EngineKind::Ovis.family())
    } else {
        None
    }
}

/// The settings of the `engine:` readers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineOptions {
    /// The directory of the server programs, absolute; `None`: beside the
    /// running executable.
    pub dir: Option<PathBuf>,
    /// The home folder that the default model folders and a model folder
    /// written `~/...` are below; `None`: `$HOME`.
    pub home: Option<PathBuf>,
    /// The resolution cap of `engine:paddle`, in dots per inch.
    pub paddle_max_dpi: u32,
    /// The minimum input size of `engine:paddle`, in pixels
    /// ([`DEFAULT_PADDLE_MIN_PIXELS`] is the model's own, and is not sent).
    pub paddle_min_pixels: u32,
    /// The target number of text lines in one strip of a block that
    /// `engine:paddle` reads; 0: the block is read whole (the default).
    pub paddle_strip_lines: u32,
    /// The most crops in one `engine:paddle` request
    /// ([`DEFAULT_PADDLE_REQUEST_ITEMS`], one batch, by default; above it the
    /// lane joins waiting batches, an opt-in that is not failure-equivalent).
    pub paddle_request_items: u32,
    /// The pixel budget of one `engine:ovis` page.
    pub ovis_max_pixels: u64,
    /// The height in pixels of the smallest print of a page at the input of
    /// `engine:ovis`; 0: pages are not scaled to their print size (the
    /// default).
    pub ovis_glyph_px: u32,
    /// Whether `engine:ovis` reads pages cropped to their ink with blank
    /// bands shrunk (off by default).
    pub ovis_compact: bool,
    /// Whether `engine:ovis` asks its server for speculative decoding, with
    /// each page's text from Vision as a hint ([`DEFAULT_OVIS_SPEC`]).
    pub ovis_spec: bool,
    /// Only in `scand install --dry-run`: the models its model step reports
    /// an install would provide in scand's model folder. A reader that
    /// loads one of them from its default folder counts it as there: its
    /// files are checked in the copy the install would refer to, if there
    /// is one, else not at all. Empty everywhere else.
    pub provided: Vec<crate::models::Provided>,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            dir: None,
            home: None,
            paddle_max_dpi: DEFAULT_PADDLE_MAX_DPI,
            paddle_min_pixels: DEFAULT_PADDLE_MIN_PIXELS,
            paddle_strip_lines: DEFAULT_PADDLE_STRIP_LINES,
            paddle_request_items: DEFAULT_PADDLE_REQUEST_ITEMS,
            ovis_max_pixels: DEFAULT_OVIS_MAX_PIXELS,
            ovis_glyph_px: DEFAULT_OVIS_GLYPH_PX,
            ovis_compact: DEFAULT_OVIS_COMPACT,
            ovis_spec: DEFAULT_OVIS_SPEC,
            provided: Vec::new(),
        }
    }
}

impl EngineOptions {
    /// Whether the settings agree with each other: strips
    /// (`paddle_strip_lines` above 0) need a minimum input size of at most
    /// [`MAX_STRIP_MIN_PIXELS`], because a strip read at the model's full
    /// floor is enlarged and its digit columns are corrupted. The ranges of
    /// the single values are checked where they are read.
    ///
    /// # Errors
    /// The message of the usage error, naming the flags and the keys.
    pub fn check(&self) -> Result<(), String> {
        if self.paddle_strip_lines > 0 && self.paddle_min_pixels > MAX_STRIP_MIN_PIXELS {
            return Err(format!(
                "--paddle-strip-lines (paddle_strip_lines) needs --paddle-min-pixels \
                 (paddle_min_pixels) of at most {MAX_STRIP_MIN_PIXELS}, got {}: strips read \
                 at the model's default floor of {DEFAULT_PADDLE_MIN_PIXELS} corrupt digit \
                 columns",
                self.paddle_min_pixels
            ));
        }
        Ok(())
    }
}

/// An `engine:` spec, checked: the server program and the model exist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineSpec {
    /// The engine.
    pub kind: EngineKind,
    /// The model directory, canonical (in an install's dry run, for a model
    /// it would provide: the default folder, which is not there yet).
    pub model_dir: PathBuf,
    /// The model directory as written in the spec, for the label; `None`
    /// for the default.
    pub written: Option<String>,
    /// The server program: canonical, and checked as the module
    /// documentation says.
    pub program: PathBuf,
    /// The [`model_hash`] of the model directory.
    pub model_hash: String,
    /// The resolution cap of `engine:paddle`, in dots per inch.
    pub paddle_max_dpi: u32,
    /// The minimum input size of `engine:paddle`, in pixels.
    pub paddle_min_pixels: u32,
    /// The target number of text lines in one strip of an `engine:paddle`
    /// block; 0: no strips.
    pub paddle_strip_lines: u32,
    /// The most crops in one `engine:paddle` request.
    pub paddle_request_items: u32,
    /// The pixel budget of one `engine:ovis` page.
    pub ovis_max_pixels: u64,
    /// The print size of `engine:ovis` pages in pixels; 0: off.
    pub ovis_glyph_px: u32,
    /// Whether `engine:ovis` pages are compacted.
    pub ovis_compact: bool,
    /// Whether `engine:ovis` asks for speculative decoding with hints.
    pub ovis_spec: bool,
}

impl EngineSpec {
    /// `engine:<name>`, or `engine:<name>#<dir>` as written.
    #[must_use]
    pub fn label(&self) -> String {
        match &self.written {
            Some(dir) => format!("engine:{}#{dir}", self.kind.name()),
            None => format!("engine:{}", self.kind.name()),
        }
    }

    /// `engine:<name>:<model hash>`: the same model is the same reader
    /// however its directory is written.
    #[must_use]
    pub fn identity(&self) -> String {
        format!("engine:{}:{}", self.kind.name(), self.model_hash)
    }

    /// The reader, not yet started: its server starts with its first batch.
    #[must_use]
    pub fn reader(&self) -> EngineReader {
        let reader = EngineReader::new(
            self.kind,
            self.program.clone(),
            vec![
                OsString::from("--model-dir"),
                self.model_dir.clone().into_os_string(),
            ],
        )
        .with_expected_hash(self.model_hash.clone())
        .with_paddle_max_dpi(self.paddle_max_dpi)
        .with_paddle_min_pixels(self.paddle_min_pixels)
        .with_paddle_strip_lines(self.paddle_strip_lines)
        .with_ovis_max_pixels(self.ovis_max_pixels)
        .with_ovis_glyph_px(self.ovis_glyph_px)
        .with_ovis_compact(self.ovis_compact)
        .with_ovis_spec(self.ovis_spec);
        match self.kind {
            EngineKind::Paddle => reader.with_request_limit(self.paddle_request_items as usize),
            EngineKind::Ovis => reader,
        }
    }
}

/// The engines that the reader specs `specs` load from their default model
/// folder (`engine:<name>` without `#dir`, with or without a scope prefix),
/// each once, in order: the models `scand install` must provide.
#[must_use]
pub fn default_model_engines(specs: &[String]) -> Vec<&'static str> {
    let mut names = Vec::new();
    for spec in specs {
        let (_, plain) = super::Scope::split_prefix(spec);
        if let Some(kind) = plain
            .strip_prefix("engine:")
            .filter(|rest| !rest.contains('#'))
            .and_then(EngineKind::parse)
            && !names.contains(&kind.name())
        {
            names.push(kind.name());
        }
    }
    names
}

/// Parse the part of a spec after `engine:` (`spec` is the whole spec, for
/// errors).
pub(super) fn parse(
    rest: &str,
    spec: &str,
    options: &EngineOptions,
) -> Result<EngineSpec, SpecError> {
    let (name, written) = match rest.split_once('#') {
        Some((name, dir)) => (name, Some(dir)),
        None => (rest, None),
    };
    let kind = EngineKind::parse(name).ok_or_else(|| SpecError::UnknownEngine(name.to_owned()))?;
    options.check().map_err(SpecError::EngineOptions)?;
    // Only an absolute home counts: an empty or relative one is no home.
    let home = options
        .home
        .clone()
        .filter(|h| h.is_absolute())
        .or_else(|| {
            std::env::var_os("HOME")
                .map(PathBuf::from)
                .filter(|h| h.is_absolute())
        });
    let dir = match written {
        Some("") => return Err(SpecError::MissingModel(spec.to_owned())),
        // `~//x` is below the home too: the slashes after `~/` are dropped,
        // so that the join cannot discard the home.
        Some(dir) => match (dir.strip_prefix("~/"), &home) {
            (Some(below), Some(home)) => home.join(below.trim_start_matches('/')),
            _ => PathBuf::from(dir),
        },
        None => kind
            .default_model_dir(home.as_deref())
            .ok_or_else(|| SpecError::EngineModel {
                path: PathBuf::from("~").join(kind.default_model_relative()),
                why: "there is no home directory to find the default model in".to_owned(),
            })?,
    };
    let program = server_program(kind, options.dir.as_deref())?;
    // The default folder is provisioned by the install: say so.
    let model_error = |why: String| SpecError::EngineModel {
        path: dir.clone(),
        why: if written.is_none() {
            format!(
                "{why}; {} to install the models, or name a folder: engine:{}#/path",
                crate::models::FIX,
                kind.name()
            )
        } else {
            why
        },
    };
    // In an install's dry run, a model its model step would provide in the
    // default folder counts as there: checked in the copy it would refer
    // to, if there is one.
    let provided = options
        .provided
        .iter()
        .find(|p| written.is_none() && p.name == kind.name());
    let (model_dir, model_hash) = if let Some(provided) = provided {
        let identity = match &provided.source {
            Some(source) => {
                check_model_files(source, kind).map_err(model_error)?;
                model_hash(source).map_err(model_error)?
            }
            None => format!("provided by the install: {}", kind.name()),
        };
        (dir.clone(), identity)
    } else {
        let model_dir = dir.canonicalize().map_err(|e| model_error(e.to_string()))?;
        if !model_dir.is_dir() {
            return Err(model_error("it is not a directory".to_owned()));
        }
        check_model_files(&model_dir, kind).map_err(model_error)?;
        let model_hash = model_hash(&model_dir).map_err(model_error)?;
        (model_dir, model_hash)
    };
    Ok(EngineSpec {
        kind,
        model_dir,
        written: written.map(str::to_owned),
        program,
        model_hash,
        paddle_max_dpi: options.paddle_max_dpi,
        paddle_min_pixels: options.paddle_min_pixels,
        paddle_strip_lines: options.paddle_strip_lines,
        paddle_request_items: options.paddle_request_items,
        ovis_max_pixels: options.ovis_max_pixels,
        ovis_glyph_px: options.ovis_glyph_px,
        ovis_compact: options.ovis_compact,
        ovis_spec: options.ovis_spec,
    })
}

/// The server program of `kind` in `dir` (absolute) or beside the running
/// executable: canonical, and checked ([`check_server_file`]).
fn server_program(kind: EngineKind, dir: Option<&Path>) -> Result<PathBuf, SpecError> {
    let unusable = |path: &Path, why: &str| SpecError::EngineServer {
        path: path.to_path_buf(),
        why: why.to_owned(),
    };
    let program_dir = match dir {
        Some(dir) if dir.as_os_str().is_empty() => {
            return Err(unusable(dir, "the engine directory is empty"));
        }
        Some(dir) if !dir.is_absolute() => {
            return Err(unusable(
                dir,
                "the engine directory must be an absolute path",
            ));
        }
        Some(dir) => dir.to_path_buf(),
        // Beside the executable itself, its links resolved: the command
        // link in a terminal leads into Scand.app, where the servers are.
        None => std::env::current_exe()
            .and_then(fs::canonicalize)
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf))
            .ok_or_else(|| SpecError::EngineProgram(PathBuf::from(kind.program())))?,
    };
    let candidate = program_dir.join(kind.program());
    if fs::symlink_metadata(&candidate).is_err() {
        return Err(SpecError::EngineProgram(candidate));
    }
    let program = candidate
        .canonicalize()
        .map_err(|e| unusable(&candidate, &e.to_string()))?;
    check_server_file(&program, rustix::process::getuid().as_raw())
        .map_err(|why| unusable(&program, &why))?;
    Ok(program)
}

/// Whether `program` (canonical) may be run as a server by user `uid`: a
/// regular file that someone may execute, owned by `uid` or by root and not
/// writable by group or others, in a directory with the same ownership and
/// permissions.
///
/// # Errors
/// What is wrong, in words.
pub(crate) fn check_server_file(program: &Path, uid: u32) -> Result<(), String> {
    let owned = |m: &fs::Metadata| m.uid() == uid || m.uid() == 0;
    let shared = |m: &fs::Metadata| m.mode() & 0o022 != 0;
    let file = fs::symlink_metadata(program).map_err(|e| e.to_string())?;
    if !file.file_type().is_file() {
        return Err("it is not a regular file".to_owned());
    }
    if file.mode() & 0o111 == 0 {
        return Err("it is not executable".to_owned());
    }
    if !owned(&file) {
        return Err("it is owned by another user".to_owned());
    }
    if shared(&file) {
        return Err("it is writable by group or others".to_owned());
    }
    let parent = program
        .parent()
        .ok_or_else(|| "it has no directory".to_owned())?;
    let dir = fs::symlink_metadata(parent).map_err(|e| e.to_string())?;
    if !owned(&dir) {
        return Err("its directory is owned by another user".to_owned());
    }
    if shared(&dir) {
        return Err("its directory is writable by group or others".to_owned());
    }
    Ok(())
}

/// Open the model file `name` in `dir`: its path is resolved (a symlink to
/// the file is followed once, here), then the resolved path is opened
/// without following a link and without blocking, and accepted only if it
/// is a regular file. A FIFO or a device in its place therefore cannot hold
/// the open or a read.
fn open_model_file(dir: &Path, name: &str) -> Result<File, String> {
    let path = dir
        .join(name)
        .canonicalize()
        .map_err(|e| format!("{name}: {e}"))?;
    let fd = rustix::fs::open(
        &path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|e| format!("{name}: {e}"))?;
    let stat = fstat(&fd).map_err(|e| format!("{name}: {e}"))?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
        return Err(format!("{name} is not a regular file"));
    }
    Ok(File::from(fd))
}

/// Check that every file the engine `kind` loads ([`EngineKind::model_files`])
/// is a regular file in `dir`. Nothing is read.
///
/// # Errors
/// The first file that is missing or not a regular file, by name.
pub fn check_model_files(dir: &Path, kind: EngineKind) -> Result<(), String> {
    for name in kind.model_files() {
        open_model_file(dir, name)?;
    }
    Ok(())
}

/// FNV-1a, 64 bits.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Fnv(u64);

impl Fnv {
    pub(crate) fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    pub(crate) fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    pub(crate) fn finish(self) -> u64 {
        self.0
    }
}

/// The fingerprint of the model in `dir`, as the server reports it in its
/// hello: `fnv1a64:` and 16 hex digits of FNV-1a over `config.json`, then
/// over the first 8 + N bytes of `model.safetensors` (N is the little-endian
/// length of its JSON header, at most 100 MiB). The weights themselves are
/// not read: the header lists every tensor's name, type, shape and offsets,
/// which with the configuration tells one model from another without hashing
/// a gigabyte.
///
/// The fingerprint is advisory: it only tells whether two readers name the
/// same model (so that one model is not counted as two votes) and whether a
/// server loaded the model it was configured with. FNV-1a is not a
/// cryptographic hash and the weights are not covered, so it is no
/// protection against a model directory that someone changed on purpose.
///
/// Both files are opened as [`check_model_files`] opens them (regular files
/// only), and both reads are bounded.
///
/// # Errors
/// What is missing or wrong, naming the file (no document text).
pub fn model_hash(dir: &Path) -> Result<String, String> {
    let mut hash = Fnv::new();
    let mut config = Vec::new();
    open_model_file(dir, "config.json")?
        .take(MAX_CONFIG_BYTES + 1)
        .read_to_end(&mut config)
        .map_err(|e| format!("config.json: {e}"))?;
    if config.len() as u64 > MAX_CONFIG_BYTES {
        return Err(format!(
            "config.json is larger than {MAX_CONFIG_BYTES} bytes"
        ));
    }
    hash.update(&config);
    let mut weights = open_model_file(dir, "model.safetensors")?;
    let mut length = [0u8; 8];
    weights
        .read_exact(&mut length)
        .map_err(|e| format!("model.safetensors: no header length ({e})"))?;
    let n = u64::from_le_bytes(length);
    if n > MAX_TENSOR_HEADER {
        return Err(format!(
            "model.safetensors: a header of {n} bytes is more than {MAX_TENSOR_HEADER}"
        ));
    }
    let mut header = Vec::new();
    weights
        .take(n)
        .read_to_end(&mut header)
        .map_err(|e| format!("model.safetensors: {e}"))?;
    if header.len() as u64 != n {
        return Err("model.safetensors: the header is cut short".to_owned());
    }
    hash.update(&length);
    hash.update(&header);
    Ok(format!("fnv1a64:{:016x}", hash.finish()))
}

/// The `pixel_scale` that caps a `dpi` scan at `max_dpi`: `max_dpi / dpi` if
/// that is below 1, else `None` (no scaling; a scale of exactly 1 would still
/// change the engine's sizing, so it is not sent).
#[must_use]
pub fn pixel_scale(max_dpi: u32, dpi: f64) -> Option<f64> {
    if !(dpi.is_finite() && dpi > 0.0) {
        return None;
    }
    let scale = f64::from(max_dpi) / dpi;
    (scale < 1.0).then_some(scale)
}

/// One frame from the server.
#[derive(Debug)]
pub(crate) enum Frame {
    /// A JSON object.
    Json(Value),
    /// The stream ended before the first byte of a frame.
    Eof,
    /// The stream broke the framing (cut short, not a JSON object, a key
    /// repeated in one object).
    Malformed(String),
    /// The frame is longer than the limit (held), so it was not read.
    TooLarge(usize),
}

/// Whether the JSON text `json` (already known to parse) repeats a key in
/// one object. Keys are compared after their escapes are decoded.
pub(crate) fn has_duplicate_keys(json: &[u8]) -> bool {
    // One entry per open object (its keys) or array (`None`).
    let mut stack: Vec<Option<HashSet<String>>> = Vec::new();
    let mut expect_key = false;
    let mut i = 0;
    while i < json.len() {
        match json[i] {
            b'{' => {
                stack.push(Some(HashSet::new()));
                expect_key = true;
            }
            b'[' => {
                stack.push(None);
                expect_key = false;
            }
            b'}' | b']' => {
                stack.pop();
                expect_key = false;
            }
            b',' => expect_key = matches!(stack.last(), Some(Some(_))),
            b'"' => {
                let start = i;
                i += 1;
                while i < json.len() && json[i] != b'"' {
                    i += if json[i] == b'\\' { 2 } else { 1 };
                }
                if i >= json.len() {
                    return true;
                }
                if expect_key {
                    let Ok(key) = serde_json::from_slice::<String>(&json[start..=i]) else {
                        return true;
                    };
                    if let Some(Some(keys)) = stack.last_mut()
                        && !keys.insert(key)
                    {
                        return true;
                    }
                    expect_key = false;
                }
            }
            _ => {}
        }
        i += 1;
    }
    false
}

/// Read one frame of at most `limit` bytes.
pub(crate) fn read_frame(input: &mut impl Read, limit: usize) -> Frame {
    let mut length = [0u8; 4];
    let mut got = 0;
    while got < length.len() {
        match input.read(&mut length[got..]) {
            Ok(0) if got == 0 => return Frame::Eof,
            Ok(0) => return Frame::Malformed("the stream ended inside a frame length".to_owned()),
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Frame::Malformed(format!("reading a frame: {e}")),
        }
    }
    let length = u32::from_be_bytes(length) as usize;
    if length > limit {
        return Frame::TooLarge(limit);
    }
    if length == 0 {
        return Frame::Malformed("an empty frame".to_owned());
    }
    let mut body = Vec::new();
    if let Err(e) = input.take(length as u64).read_to_end(&mut body) {
        return Frame::Malformed(format!("reading a frame: {e}"));
    }
    if body.len() != length {
        return Frame::Malformed("the stream ended inside a frame".to_owned());
    }
    match serde_json::from_slice::<Value>(&body) {
        Ok(_) if has_duplicate_keys(&body) => {
            Frame::Malformed("a frame that repeats a key in one object".to_owned())
        }
        Ok(value) if value.is_object() => Frame::Json(value),
        Ok(_) => Frame::Malformed("a frame that is not a JSON object".to_owned()),
        Err(e) => Frame::Malformed(format!("a frame that is not JSON: {e}")),
    }
}

/// The header frame of a request (length included): request `id`, items as
/// `(id, len)`, and the engine options.
pub(crate) fn request_header(id: u64, items: &[(u64, u64)], options: &Value) -> Vec<u8> {
    request_header_hinted(id, items, &[], options)
}

/// [`request_header`] with each item's hint as its `hint_text` (`hints[i]`
/// for item `i`; missing or `None`: none): each cut to [`MAX_HINT_BYTES`]
/// at a character boundary, and in item order only while the header stays
/// within [`MAX_HEADER_BYTES`] (a hint that does not fit is left out, and
/// so is every later one). The items and images are the same either way.
pub(crate) fn request_header_hinted(
    id: u64,
    items: &[(u64, u64)],
    hints: &[Option<&str>],
    options: &Value,
) -> Vec<u8> {
    let plain = |id: &u64, len: &u64| json!({"id": id, "len": len});
    let mut list: Vec<Value> = items.iter().map(|(id, len)| plain(id, len)).collect();
    let body = |list: &[Value]| {
        json!({"type": "read", "id": id, "items": list, "options": options}).to_string()
    };
    let mut size = body(&list).len();
    for (n, hint) in hints.iter().enumerate().take(list.len()) {
        let Some(hint) = hint.map(|h| cut_hint(h, MAX_HINT_BYTES)) else {
            continue;
        };
        // `,"hint_text":` and the string as JSON.
        let added = 13 + Value::from(hint).to_string().len();
        if size + added > MAX_HEADER_BYTES {
            break;
        }
        list[n]["hint_text"] = Value::from(hint);
        size += added;
    }
    let body = body(&list);
    let length = u32::try_from(body.len()).unwrap_or(u32::MAX);
    let mut frame = Vec::with_capacity(4 + body.len());
    frame.extend_from_slice(&length.to_be_bytes());
    frame.extend_from_slice(body.as_bytes());
    frame
}

/// `text` cut to at most `max` bytes at a character boundary.
pub(crate) fn cut_hint(text: &str, max: usize) -> &str {
    if text.len() <= max {
        return text;
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// What a server takes, as this client uses it: the lower of the server's
/// hello and this client's own limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Limits {
    /// Items per request.
    pub items: usize,
    /// Bytes per item.
    pub item_bytes: usize,
    /// Image bytes per request.
    pub request_bytes: usize,
}

/// [`check_hello_for_requests`] for a reader whose requests are its batches.
#[cfg(test)]
pub(crate) fn check_hello(
    hello: &Value,
    kind: EngineKind,
    expected: Option<&str>,
    batch_limit: usize,
) -> Result<Limits, String> {
    check_hello_for_requests(hello, kind, expected, batch_limit, batch_limit)
}

/// Check a server's first frame: a hello for `kind`, protocol
/// [`PROTOCOL`], the `expected` model hash (if known), and limits (each a
/// positive integer) that allow a batch of `batch_limit` items. Returns the
/// limits this client keeps to: the lower of the server's and its own, its
/// requests at most `request_limit` items (never below `batch_limit`).
///
/// # Errors
/// What is wrong, in words that name the field.
pub(crate) fn check_hello_for_requests(
    hello: &Value,
    kind: EngineKind,
    expected: Option<&str>,
    batch_limit: usize,
    request_limit: usize,
) -> Result<Limits, String> {
    match hello.get("type").and_then(Value::as_str) {
        Some("hello") => {}
        Some("error") => {
            let message = hello.get("message").and_then(Value::as_str).unwrap_or("");
            return Err(format!("the server could not load its model: {message}"));
        }
        _ => return Err("the server's first message is not a hello".to_owned()),
    }
    let protocol = hello.get("protocol").and_then(Value::as_u64);
    if protocol != Some(PROTOCOL) {
        return Err(format!(
            "the server speaks protocol {}, not {PROTOCOL}",
            protocol.map_or_else(|| "(none)".to_owned(), |p| p.to_string())
        ));
    }
    let engine = hello.get("engine").and_then(Value::as_str);
    if engine != Some(kind.name()) {
        return Err(format!(
            "the server runs engine {:?}, not {:?}",
            engine.unwrap_or(""),
            kind.name()
        ));
    }
    let hash = hello.pointer("/model/hash").and_then(Value::as_str);
    if let Some(expected) = expected
        && hash != Some(expected)
    {
        return Err(format!(
            "the server loaded model {}, not the configured model {expected}",
            hash.unwrap_or("(none)")
        ));
    }
    let limit = |name: &str| -> Result<usize, String> {
        hello
            .pointer(&format!("/limits/{name}"))
            .and_then(Value::as_u64)
            .filter(|&n| n > 0)
            .map(|n| usize::try_from(n).unwrap_or(usize::MAX))
            .ok_or_else(|| format!("the server's hello has no usable limits.{name}"))
    };
    let max_items = limit("max_items")?;
    if max_items < batch_limit {
        return Err(format!(
            "the server takes at most {max_items} items per request, fewer than a batch of \
             {batch_limit}"
        ));
    }
    Ok(Limits {
        items: request_limit.max(batch_limit).min(max_items),
        item_bytes: limit("max_item_bytes")?.min(MAX_ITEM_BYTES),
        request_bytes: limit("max_request_bytes")?.min(MAX_REQUEST_BYTES),
    })
}

/// The optional request options a server's hello lists (its `options` array
/// of names): empty for a hello without one.
pub(crate) fn hello_options(hello: &Value) -> Vec<String> {
    hello
        .get("options")
        .and_then(Value::as_array)
        .map(|names| {
            names
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// A checked reply: one result per item, and whether the server said it is
/// exiting (its engine panicked).
#[derive(Debug, PartialEq)]
pub(crate) struct Reply {
    pub results: Vec<Result<String, ReadError>>,
    pub exiting: bool,
}

/// The results of a reply to request `id` whose items had `ids`, in that
/// order.
///
/// # Errors
/// [`ReadError::Protocol`] for an error reply, [`ReadError::Malformed`] for a
/// reply that breaks the protocol: another request's id, an item id that
/// was not asked for, missing or repeated, an item without exactly one of a
/// string `text` and a string `error`, a `detail` that is not a string, an
/// unknown error kind, an `exiting` that is not a boolean. Each fails the
/// whole batch.
pub(crate) fn parse_reply(reply: &Value, id: u64, ids: &[u64]) -> Result<Reply, ReadError> {
    let malformed = |why: &str| ReadError::Malformed(why.to_owned());
    match reply.get("type").and_then(Value::as_str) {
        Some("result") => {}
        Some("error") => {
            let kind = reply.get("kind").and_then(Value::as_str).unwrap_or("");
            let message = reply.get("message").and_then(Value::as_str).unwrap_or("");
            return Err(ReadError::Protocol(format!(
                "the engine server refused the request ({kind}): {message}"
            )));
        }
        _ => return Err(malformed("the reply is not a result")),
    }
    if reply.get("id").and_then(Value::as_u64) != Some(id) {
        return Err(malformed("the reply is for another request"));
    }
    let exiting = match reply.get("exiting") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(malformed("the reply's exiting is not a boolean")),
    };
    let items = reply
        .get("items")
        .and_then(Value::as_array)
        .ok_or_else(|| malformed("the reply has no items"))?;
    let mut results: Vec<Option<Result<String, ReadError>>> = vec![None; ids.len()];
    for item in items {
        let item_id = item
            .get("id")
            .and_then(Value::as_u64)
            .ok_or_else(|| malformed("a reply item has no id"))?;
        let slot = ids
            .iter()
            .position(|&i| i == item_id)
            .ok_or_else(|| malformed("a reply item's id was not asked for"))?;
        if results[slot].is_some() {
            return Err(malformed("a reply item's id is repeated"));
        }
        let detail = match item.get("detail") {
            None => String::new(),
            Some(Value::String(detail)) => detail.clone(),
            Some(_) => return Err(malformed("a reply item's detail is not a string")),
        };
        results[slot] = Some(match (item.get("text"), item.get("error")) {
            (Some(Value::String(text)), None) if text.len() > MAX_READING => {
                Err(ReadError::TooLarge(MAX_READING as u64))
            }
            (Some(Value::String(text)), None) => Ok(text.clone()),
            (None, Some(Value::String(kind))) => match kind.as_str() {
                "image" | "engine" => Err(ReadError::Engine(detail)),
                "truncated" => Err(ReadError::Truncated(
                    "the engine's token limit, or its repetition guard".to_owned(),
                )),
                _ => return Err(malformed("a reply item has an unknown error kind")),
            },
            (Some(_), Some(_)) => return Err(malformed("a reply item has both text and error")),
            (None, None) => return Err(malformed("a reply item has neither text nor error")),
            _ => return Err(malformed("a reply item's text or error is not a string")),
        });
    }
    let results = results
        .into_iter()
        .map(|r| r.ok_or_else(|| malformed("the reply leaves out an item")))
        .collect::<Result<_, _>>()?;
    Ok(Reply { results, exiting })
}

/// The next request from items of `sizes` bytes, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NextRequest {
    /// The positions that go in it.
    pub send: Vec<usize>,
    /// The positions passed over because they are larger than the server
    /// takes (they fail alone).
    pub too_large: Vec<usize>,
    /// How many items from the start this decided.
    pub taken: usize,
}

/// The next request from items of `sizes` bytes under `limits`: at most
/// `limits.items` items and `limits.request_bytes` bytes, in order; an item
/// over `limits.item_bytes` is passed over (it fails alone), and an item
/// over the request limit but within the item limit goes alone.
pub(crate) fn next_request(sizes: &[usize], limits: Limits) -> NextRequest {
    let mut next = NextRequest {
        send: Vec::new(),
        too_large: Vec::new(),
        taken: 0,
    };
    let mut bytes = 0usize;
    for (n, &size) in sizes.iter().enumerate() {
        if size > limits.item_bytes {
            next.too_large.push(n);
        } else if next.send.is_empty()
            || (next.send.len() < limits.items.max(1)
                && bytes.saturating_add(size) <= limits.request_bytes)
        {
            next.send.push(n);
            bytes = bytes.saturating_add(size);
        } else {
            break;
        }
        next.taken = n + 1;
    }
    next
}

/// A running server.
pub(crate) struct Server {
    /// Kills the process group when dropped.
    group: Group,
    /// Non-blocking.
    stdin: ChildStdin,
    /// Frames from the stdout reader thread: at most one waits here; the
    /// thread stops at a second, or after the first frame that is not a
    /// JSON object.
    frames: Receiver<Frame>,
    /// The end of the server's stderr.
    tail: Arc<Mutex<Vec<u8>>>,
    /// What the server takes.
    limits: Limits,
    /// The optional request options its hello lists ([`hello_options`]).
    options: Vec<String>,
}

impl Server {
    /// The end of the server's stderr, for error details.
    fn stderr_tail(&self) -> String {
        let tail = self.tail.lock().unwrap_or_else(PoisonError::into_inner);
        String::from_utf8_lossy(&tail).trim().to_owned()
    }
}

/// The stdout reader thread's body. `frames` holds one frame: a frame that
/// finds it full (a frame no request waits for, behind another) ends the
/// thread, so a server that sends too much never piles frames up in memory;
/// the frame already waiting fails the next batch.
pub(crate) fn pump(mut stdout: impl Read, frames: &SyncSender<Frame>) {
    loop {
        let frame = read_frame(&mut stdout, MAX_REPLY_BYTES);
        let last = !matches!(frame, Frame::Json(_));
        if frames.try_send(frame).is_err() || last {
            return;
        }
    }
}

/// The stderr drain's body: read to the end, keep the last [`STDERR_TAIL`]
/// bytes for error details, and give each line to `lines`, which keeps the
/// numbers of the server's per-request timings in `ledger` and nothing else
/// ([`timings`]). A line longer than [`timings::MAX_LINE`] is skipped.
fn drain(
    mut stderr: impl Read,
    tail: &Mutex<Vec<u8>>,
    lines: &mut timings::Lines,
    ledger: &timings::Ledger,
) {
    let mut chunk = [0u8; 4096];
    let mut line: Vec<u8> = Vec::new();
    let mut overlong = false;
    loop {
        match stderr.read(&mut chunk) {
            Ok(0) | Err(_) => return,
            Ok(n) => {
                let mut tail = tail.lock().unwrap_or_else(PoisonError::into_inner);
                tail.extend_from_slice(&chunk[..n]);
                let excess = tail.len().saturating_sub(STDERR_TAIL);
                tail.drain(..excess);
                drop(tail);
                for &byte in &chunk[..n] {
                    if byte == b'\n' {
                        if !overlong && let Ok(text) = std::str::from_utf8(&line) {
                            lines.line(text, ledger);
                        }
                        line.clear();
                        overlong = false;
                    } else if line.len() < timings::MAX_LINE {
                        line.push(byte);
                    } else {
                        overlong = true;
                    }
                }
            }
        }
    }
}

/// Why a request could not be written.
#[derive(Debug)]
enum WriteError {
    /// The deadline passed.
    Timeout,
    /// A frame came before the request was written in full.
    EarlyFrame,
    /// The server's stdout closed.
    Stopped,
    /// The run's stop flag was set.
    Cancelled,
    /// The pipe failed (the server closed its stdin).
    Io(io::Error),
}

/// Whether the run's stop flag is set.
fn stopping(stop: Option<&AtomicBool>) -> bool {
    stop.is_some_and(|s| s.load(Ordering::SeqCst))
}

/// Why no frame came.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wait {
    /// `until` passed.
    Timeout,
    /// The stdout reader thread ended.
    Disconnected,
    /// The run's stop flag was set.
    Stopped,
}

/// The next frame from the server before `until`, looking at `stop` every
/// [`STOP_SLICE`] (without a flag, one wait).
fn recv_until(
    frames: &Receiver<Frame>,
    until: Instant,
    stop: Option<&AtomicBool>,
) -> Result<Frame, Wait> {
    loop {
        if stopping(stop) {
            return Err(Wait::Stopped);
        }
        let left = until.saturating_duration_since(Instant::now());
        let slice = if stop.is_some() {
            left.min(STOP_SLICE)
        } else {
            left
        };
        match frames.recv_timeout(slice) {
            Ok(frame) => return Ok(frame),
            Err(RecvTimeoutError::Disconnected) => return Err(Wait::Disconnected),
            Err(RecvTimeoutError::Timeout) if Instant::now() >= until => {
                return Err(Wait::Timeout);
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
    }
}

/// Write `parts` in order to the non-blocking `stdin` before `until`,
/// waiting for room with `poll`, and looking at `frames` between waits: the
/// server must not send anything before it has the whole request. The stop
/// flag and the deadline are looked at before every write (an interrupted
/// write included) and every wait, so a stop ends the write however the
/// pipe behaves, at most one [`WRITE_SLICE`] after it is set.
fn write_request(
    stdin: &mut ChildStdin,
    parts: &[&[u8]],
    frames: &Receiver<Frame>,
    until: Instant,
    stop: Option<&AtomicBool>,
) -> Result<(), WriteError> {
    for part in parts {
        let mut rest = *part;
        while !rest.is_empty() {
            if stopping(stop) {
                return Err(WriteError::Cancelled);
            }
            if Instant::now() >= until {
                return Err(WriteError::Timeout);
            }
            match stdin.write(rest) {
                Ok(0) => return Err(WriteError::Io(io::ErrorKind::WriteZero.into())),
                Ok(n) => rest = &rest[n..],
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    match frames.try_recv() {
                        Ok(_) => return Err(WriteError::EarlyFrame),
                        Err(TryRecvError::Disconnected) => return Err(WriteError::Stopped),
                        Err(TryRecvError::Empty) => {}
                    }
                    if stopping(stop) {
                        return Err(WriteError::Cancelled);
                    }
                    let left = until.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return Err(WriteError::Timeout);
                    }
                    let wait = Timespec::try_from(left.min(WRITE_SLICE)).unwrap_or_default();
                    let mut fds = [PollFd::new(&*stdin, PollFlags::OUT)];
                    match poll(&mut fds, Some(&wait)) {
                        Ok(_) | Err(rustix::io::Errno::INTR) => {}
                        Err(e) => return Err(WriteError::Io(e.into())),
                    }
                }
                Err(e) => return Err(WriteError::Io(e)),
            }
        }
    }
    match frames.try_recv() {
        Ok(_) => Err(WriteError::EarlyFrame),
        _ => Ok(()),
    }
}

/// One item to send: its position in the batch, its image, its hint cell.
type Slotted<'a> = (usize, &'a [u8], Option<&'a PageHint>);

/// Items that share their engine options: the options, and the items.
type OptionGroup<'a> = (Value, Vec<Slotted<'a>>);

/// The server and the document's failure count.
pub(crate) struct State {
    pub(crate) server: Option<Server>,
    /// Servers that failed in this document.
    failures: usize,
    /// Set when a server started but is too old for this reader's settings
    /// ([`ReadError::EngineTooOld`]): the same binary would be again, so no
    /// server is started for this reader any more (not counted as a failure,
    /// and not reset by a new document).
    too_old: bool,
    /// The next request id.
    next_id: u64,
}

impl State {
    /// The current server is finished: drop it (which kills and reaps its
    /// group) and count the failure.
    fn discard(&mut self) {
        self.give_up();
        self.failures += 1;
    }

    /// The current server is given up because of a stop: drop it (which
    /// kills and reaps its group) without counting a failure, so a stop
    /// never uses the document's restart.
    fn give_up(&mut self) {
        if let Some(mut server) = self.server.take() {
            server.group.kill_and_reap();
        }
    }
}

/// A local model engine as a [`Reader`]: one server process, started with
/// the first batch and kept for the reader's life.
pub struct EngineReader {
    kind: EngineKind,
    name: String,
    scope: Scope,
    program: PathBuf,
    args: Vec<OsString>,
    expected_hash: Option<String>,
    timeout: Duration,
    per_item: Duration,
    startup: Duration,
    batch_limit: usize,
    request_limit: usize,
    paddle_max_dpi: u32,
    paddle_min_pixels: u32,
    paddle_strip_lines: u32,
    ovis_max_pixels: u64,
    ovis_glyph_px: u32,
    ovis_compact: bool,
    ovis_spec: bool,
    /// Whether the last server started lists `spec` in its hello
    /// ([`SPEC_UNKNOWN`] before the first): read without the state's lock,
    /// which a request holds.
    spec_offered: AtomicU8,
    /// How long a request waits for its pages' hints ([`HINT_TIMEOUT`]).
    hint_timeout: Duration,
    state: Mutex<State>,
    /// The requests sent and their servers' timings ([`timings`]).
    ledger: Arc<timings::Ledger>,
    /// Warnings for the run's log since the last [`Reader::take_timings`]:
    /// counts only.
    warnings: Mutex<Vec<String>>,
}

/// What a batch call holds while its requests run: the GPU (given up while
/// it waits for its pages' hints) and the end of that wait.
struct Turn {
    gpu: Option<MutexGuard<'static, ()>>,
    hints_until: Instant,
}

/// [`EngineReader`]'s `spec_offered`: no server started yet, its hello lists
/// `spec`, or it does not.
const SPEC_UNKNOWN: u8 = 0;
const SPEC_OFFERED: u8 = 1;
const SPEC_NOT_OFFERED: u8 = 2;

impl EngineReader {
    /// A reader that runs `program` (exactly this path; [`EngineSpec::reader`]
    /// gives the checked, canonical one) with `args` (such as
    /// `--model-dir DIR`) as the server of `kind`, with the engine's
    /// defaults. The server's `argv[0]` is the program name of `kind`.
    #[must_use]
    pub fn new(kind: EngineKind, program: impl Into<PathBuf>, args: Vec<OsString>) -> Self {
        Self {
            kind,
            name: format!("engine:{}", kind.name()),
            scope: kind.scope(),
            program: program.into(),
            args,
            expected_hash: None,
            timeout: DEFAULT_TIMEOUT,
            per_item: kind.per_item(),
            startup: STARTUP_TIMEOUT,
            batch_limit: kind.batch_limit(),
            request_limit: kind.batch_limit(),
            paddle_max_dpi: DEFAULT_PADDLE_MAX_DPI,
            paddle_min_pixels: DEFAULT_PADDLE_MIN_PIXELS,
            paddle_strip_lines: DEFAULT_PADDLE_STRIP_LINES,
            ovis_max_pixels: DEFAULT_OVIS_MAX_PIXELS,
            ovis_glyph_px: DEFAULT_OVIS_GLYPH_PX,
            ovis_compact: DEFAULT_OVIS_COMPACT,
            ovis_spec: DEFAULT_OVIS_SPEC,
            spec_offered: AtomicU8::new(SPEC_UNKNOWN),
            hint_timeout: HINT_TIMEOUT,
            state: Mutex::new(State {
                server: None,
                failures: 0,
                too_old: false,
                next_id: 0,
            }),
            ledger: Arc::default(),
            warnings: Mutex::default(),
        }
    }

    /// The label in reports.
    #[must_use]
    pub fn with_name(mut self, name: String) -> Self {
        self.name = name;
        self
    }

    /// What one item is.
    #[must_use]
    pub fn with_scope(mut self, scope: Scope) -> Self {
        self.scope = scope;
        self
    }

    /// The fixed part of a batch's deadline.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// What each item adds to a batch's deadline.
    #[must_use]
    pub fn with_per_item(mut self, per_item: Duration) -> Self {
        self.per_item = per_item;
        self
    }

    /// How long a new server may take to say hello.
    #[must_use]
    pub fn with_startup_timeout(mut self, startup: Duration) -> Self {
        self.startup = startup;
        self
    }

    /// The model hash the server's hello must report.
    #[must_use]
    pub fn with_expected_hash(mut self, hash: String) -> Self {
        self.expected_hash = Some(hash);
        self
    }

    /// The most items in one batch and in one request (at least 1): the
    /// batches are not joined ([`with_request_limit`](Self::with_request_limit)
    /// after this sets a larger request).
    #[must_use]
    pub fn with_batch_limit(mut self, limit: usize) -> Self {
        self.batch_limit = limit.max(1);
        self.request_limit = self.batch_limit;
        self
    }

    /// The most items in one request (never below the batch limit, at most
    /// the protocol's [`MAX_ITEMS`]; a server that takes fewer gets requests
    /// of its own limit). Above the batch limit the pipeline's lane joins
    /// this reader's waiting batches into one call (the opt-in
    /// `paddle_request_items`; see the module documentation for what that
    /// trades).
    #[must_use]
    pub fn with_request_limit(mut self, limit: usize) -> Self {
        self.request_limit = limit.clamp(1, MAX_ITEMS);
        self
    }

    /// The most items in one request as this reader asks for them: its
    /// request limit, at least its batch limit.
    fn requested(&self) -> usize {
        self.request_limit.max(self.batch_limit)
    }

    /// The resolution cap of a `paddle` engine, in dots per inch.
    #[must_use]
    pub fn with_paddle_max_dpi(mut self, dpi: u32) -> Self {
        self.paddle_max_dpi = dpi;
        self
    }

    /// The minimum input size of a `paddle` engine, in pixels. Only a value
    /// below [`DEFAULT_PADDLE_MIN_PIXELS`] is sent to the server.
    #[must_use]
    pub fn with_paddle_min_pixels(mut self, pixels: u32) -> Self {
        self.paddle_min_pixels = pixels;
        self
    }

    /// The target number of text lines in one strip of a block that a
    /// `paddle` engine reads; 0 (the default) reads each block whole. Strips are used only
    /// with a minimum input size of at most [`MAX_STRIP_MIN_PIXELS`]
    /// ([`strip_policy`](Reader::strip_policy)).
    #[must_use]
    pub fn with_paddle_strip_lines(mut self, lines: u32) -> Self {
        self.paddle_strip_lines = lines;
        self
    }

    /// The pixel budget of one `ovis` page.
    #[must_use]
    pub fn with_ovis_max_pixels(mut self, pixels: u64) -> Self {
        self.ovis_max_pixels = pixels;
        self
    }

    /// The height in pixels of the smallest print of an `ovis` page at the
    /// model's input; 0 (the default) does not scale pages to their print
    /// size. Used with [`page_policy`](Reader::page_policy).
    #[must_use]
    pub fn with_ovis_glyph_px(mut self, pixels: u32) -> Self {
        self.ovis_glyph_px = pixels;
        self
    }

    /// Whether an `ovis` reader reads pages cropped to their ink with blank
    /// bands shrunk (off by default). Used with
    /// [`page_policy`](Reader::page_policy).
    #[must_use]
    pub fn with_ovis_compact(mut self, compact: bool) -> Self {
        self.ovis_compact = compact;
        self
    }

    /// Whether an `ovis` reader asks its server for speculative decoding
    /// (the request's `spec` option) and sends each page's hint
    /// ([`BatchItem::hint`]) as its `hint_text`, if the server's hello lists
    /// `spec`; a server that does not gets the plain request.
    #[must_use]
    pub fn with_ovis_spec(mut self, spec: bool) -> Self {
        self.ovis_spec = spec;
        self
    }

    /// How long a request with speculative decoding waits for its pages'
    /// hints, counted from the start of the batch call ([`HINT_TIMEOUT`] by
    /// default; at most a day).
    #[must_use]
    pub fn with_hint_timeout(mut self, timeout: Duration) -> Self {
        self.hint_timeout = timeout.min(MAX_HINT_TIMEOUT);
        self
    }

    /// Whether this reader takes the hint cells of its items: an `ovis`
    /// reader of `page` scope with `ovis_spec`. Each is spent when its
    /// page's request is built, whether the server is sent the hint or not;
    /// the request waits for them only if the server takes hints
    /// ([`sends_spec`](Self::sends_spec)).
    fn takes_hints(&self) -> bool {
        self.kind == EngineKind::Ovis && self.scope == Scope::Page && self.ovis_spec
    }

    /// Whether this reader's requests ask for speculative decoding: an
    /// `ovis` reader with `ovis_spec`, to a server that lists `spec`.
    fn sends_spec(&self, server: &Server) -> bool {
        self.kind == EngineKind::Ovis
            && self.ovis_spec
            && server.options.iter().any(|o| o == "spec")
    }

    /// The deadline of a batch of `items` items: the reader timeout plus the
    /// per-item allowance for each. It covers writing the request and
    /// receiving the reply.
    #[must_use]
    pub fn batch_deadline(&self, items: usize) -> Duration {
        let items = u32::try_from(items).unwrap_or(u32::MAX);
        self.timeout
            .saturating_add(self.per_item.saturating_mul(items))
    }

    /// The reader's state. A lock poisoned by a panic during a batch means
    /// the server may be out of step: it is discarded (killed) and counted
    /// as a failure.
    pub(crate) fn lock_state(&self) -> MutexGuard<'_, State> {
        self.recovered(self.state.lock())
    }

    /// The state from its lock: a lock poisoned by a panic discards the
    /// server (see [`lock_state`](Self::lock_state)).
    fn recovered<'s>(&self, locked: LockResult<MutexGuard<'s, State>>) -> MutexGuard<'s, State> {
        match locked {
            Ok(state) => state,
            Err(poisoned) => {
                let mut state = poisoned.into_inner();
                state.discard();
                self.state.clear_poison();
                state
            }
        }
    }

    /// The engine options of an item at `dpi`.
    fn options_for(&self, dpi: f64) -> Value {
        let mut options = Map::new();
        match self.kind {
            EngineKind::Paddle => {
                if let Some(scale) = pixel_scale(self.paddle_max_dpi, dpi) {
                    options.insert("pixel_scale".to_owned(), json!(scale));
                }
                // The model's own floor is the server's default: it is left
                // out.
                if self.sends_min_pixels() {
                    options.insert("min_pixels".to_owned(), json!(self.paddle_min_pixels));
                }
            }
            EngineKind::Ovis => {
                options.insert("max_pixels".to_owned(), json!(self.ovis_max_pixels));
            }
        }
        Value::Object(options)
    }

    /// The server's command: the exact program path, `argv[0]` the program
    /// name, only [`SERVER_ENV`] in its environment, in a process group of
    /// its own.
    fn command(&self) -> Command {
        let mut command = Command::new(&self.program);
        command
            .arg0(self.kind.program())
            .args(&self.args)
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0);
        for name in SERVER_ENV {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
        command
    }

    /// Start a server and wait for its hello (a stop ends the wait and
    /// kills the server).
    fn start(&self, stop: Option<&AtomicBool>) -> Result<Server, ReadError> {
        let spawn_error =
            |why: String| ReadError::Spawn(format!("{}: {why}", self.program.display()));
        let (mut group, pipes) =
            Group::spawn_registered(&mut self.command()).map_err(|e| spawn_error(e.to_string()))?;
        let (Some(stdin), Some(stdout), Some(stderr)) = (pipes.stdin, pipes.stdout, pipes.stderr)
        else {
            group.kill_and_reap();
            return Err(spawn_error("its pipes could not be opened".to_owned()));
        };
        let nonblocking =
            fcntl_getfl(&stdin).and_then(|flags| fcntl_setfl(&stdin, flags | OFlags::NONBLOCK));
        if let Err(e) = nonblocking {
            group.kill_and_reap();
            return Err(spawn_error(format!(
                "its stdin cannot be made non-blocking: {e}"
            )));
        }
        let (sender, frames) = mpsc::sync_channel(1);
        let threads = thread::Builder::new()
            .name(format!("{}-stdout", self.kind.program()))
            .spawn(move || pump(stdout, &sender));
        if let Err(e) = threads {
            group.kill_and_reap();
            return Err(spawn_error(e.to_string()));
        }
        let tail = Arc::new(Mutex::new(Vec::new()));
        let drain_tail = Arc::clone(&tail);
        let ledger = Arc::clone(&self.ledger);
        let mut lines = timings::Lines::new(self.kind);
        let threads = thread::Builder::new()
            .name(format!("{}-stderr", self.kind.program()))
            .spawn(move || drain(stderr, &drain_tail, &mut lines, &ledger));
        if let Err(e) = threads {
            group.kill_and_reap();
            return Err(spawn_error(e.to_string()));
        }
        let mut server = Server {
            group,
            stdin,
            frames,
            tail,
            limits: Limits {
                items: 1,
                item_bytes: 1,
                request_bytes: 1,
            },
            options: Vec::new(),
        };
        let hello = match recv_until(&server.frames, Instant::now() + self.startup, stop) {
            Err(Wait::Stopped) => {
                server.group.kill_and_reap();
                return Err(ReadError::Stopped);
            }
            Err(Wait::Timeout) => Err(RecvTimeoutError::Timeout),
            Err(Wait::Disconnected) => Err(RecvTimeoutError::Disconnected),
            Ok(frame) => Ok(frame),
        };
        let hello = match hello {
            Ok(Frame::Json(hello)) => hello,
            Ok(Frame::Eof | Frame::Malformed(_)) | Err(RecvTimeoutError::Disconnected) => {
                server.group.kill_and_reap();
                return Err(spawn_error(format!(
                    "the server stopped before its hello ({})",
                    server.stderr_tail()
                )));
            }
            Ok(Frame::TooLarge(limit)) => {
                return Err(spawn_error(format!(
                    "the server's hello is larger than {limit} bytes"
                )));
            }
            Err(RecvTimeoutError::Timeout) => {
                return Err(spawn_error(format!(
                    "no hello within {:.0} s",
                    self.startup.as_secs_f64()
                )));
            }
        };
        server.limits = check_hello_for_requests(
            &hello,
            self.kind,
            self.expected_hash.as_deref(),
            self.batch_limit,
            self.requested(),
        )
        .map_err(spawn_error)?;
        server.options = hello_options(&hello);
        let offered = if server.options.iter().any(|o| o == "spec") {
            SPEC_OFFERED
        } else {
            SPEC_NOT_OFFERED
        };
        self.spec_offered.store(offered, Ordering::Relaxed);
        Ok(server)
    }

    /// Whether requests carry `min_pixels`: a `paddle` reader with a floor
    /// below the model's own ([`options_for`](Self::options_for)).
    fn sends_min_pixels(&self) -> bool {
        self.kind == EngineKind::Paddle && self.paddle_min_pixels < DEFAULT_PADDLE_MIN_PIXELS
    }

    /// Send one request and wait for its reply. One deadline covers the
    /// whole write and the reply; on any failure, a stop included, the
    /// caller discards the server (which kills its group first).
    fn exchange(
        &self,
        server: &mut Server,
        id: u64,
        items: &[(u64, &[u8], Option<&PageHint>)],
        options: &Value,
        stop: Option<&AtomicBool>,
    ) -> Result<Reply, ReadError> {
        let deadline = self.batch_deadline(items.len());
        let until = Instant::now() + deadline;
        let stopped = |server: &Server| {
            ReadError::Protocol(format!(
                "the engine server stopped ({})",
                server.stderr_tail()
            ))
        };
        // Nothing may be waiting: a frame now is one no request asked for.
        match server.frames.try_recv() {
            Ok(_) => {
                return Err(ReadError::Malformed(
                    "the engine server sent a message no request asked for".to_owned(),
                ));
            }
            Err(TryRecvError::Disconnected) => return Err(stopped(server)),
            Err(TryRecvError::Empty) => {}
        }
        let sizes: Vec<(u64, u64)> = items
            .iter()
            .map(|(id, image, _)| (*id, image.len() as u64))
            .collect();
        // Each page's hint (its cell settled before the request, unless the
        // wait for it ended early: `read_group`) leaves its cell here, sent
        // or not: the request is the cell's last use ([`PageHint::take`]).
        let hints: Vec<Option<String>> = items
            .iter()
            .map(|(_, _, hint)| hint.and_then(PageHint::take).filter(|h| !h.is_empty()))
            .collect();
        // Speculative decoding: the `spec` option and the hints.
        let header = if self.sends_spec(server) {
            let mut options = options.clone();
            if let Value::Object(map) = &mut options {
                map.insert("spec".to_owned(), Value::Bool(true));
            }
            let hints: Vec<Option<&str>> = hints.iter().map(Option::as_deref).collect();
            request_header_hinted(id, &sizes, &hints, &options)
        } else {
            request_header(id, &sizes, options)
        };
        let mut parts: Vec<&[u8]> = Vec::with_capacity(items.len() + 1);
        parts.push(&header);
        parts.extend(items.iter().map(|(_, image, _)| *image));
        match write_request(&mut server.stdin, &parts, &server.frames, until, stop) {
            Ok(()) => {}
            Err(WriteError::Timeout) => return Err(ReadError::Timeout(deadline)),
            Err(WriteError::Cancelled) => return Err(ReadError::Stopped),
            Err(WriteError::EarlyFrame) => {
                return Err(ReadError::Malformed(
                    "the engine server answered before it had the whole request".to_owned(),
                ));
            }
            Err(WriteError::Stopped) => return Err(stopped(server)),
            Err(WriteError::Io(e)) => {
                return Err(ReadError::Protocol(format!(
                    "the request could not be written: {e} ({})",
                    server.stderr_tail()
                )));
            }
        }
        let ids: Vec<u64> = items.iter().map(|(id, _, _)| *id).collect();
        match recv_until(&server.frames, until, stop) {
            Ok(Frame::Json(reply)) => parse_reply(&reply, id, &ids),
            Ok(Frame::Eof) | Err(Wait::Disconnected) => Err(stopped(server)),
            Ok(Frame::Malformed(why)) => Err(ReadError::Malformed(why)),
            Ok(Frame::TooLarge(limit)) => Err(ReadError::TooLarge(limit as u64)),
            Err(Wait::Timeout) => Err(ReadError::Timeout(deadline)),
            Err(Wait::Stopped) => Err(ReadError::Stopped),
        }
    }

    /// A running server: the current one if it is alive, else a new one
    /// unless this document has used up its restarts. Returns its limits.
    fn ensure_server(
        &self,
        state: &mut State,
        stop: Option<&AtomicBool>,
    ) -> Result<Limits, ReadError> {
        if let Some(server) = state.server.as_mut()
            && server.group.exited().is_some()
        {
            state.discard();
        }
        if let Some(server) = &state.server {
            return Ok(server.limits);
        }
        if state.too_old {
            return Err(ReadError::EngineTooOld);
        }
        if state.failures > MAX_RESTARTS {
            return Err(ReadError::Spawn(format!(
                "the engine server failed {} times in this document; it is not started again \
                 until the next document",
                state.failures
            )));
        }
        match self.start(stop) {
            // A stop is not the server's failure: it uses no restart.
            Err(ReadError::Stopped) => Err(ReadError::Stopped),
            // A server that does not list `min_pixels` would refuse every
            // request that carries it: stop it now, before a page is sent. It
            // is not a failure of the server, so it uses no restart.
            Ok(mut server)
                if self.sends_min_pixels() && !server.options.iter().any(|o| o == "min_pixels") =>
            {
                server.group.kill_and_reap();
                state.too_old = true;
                Err(ReadError::EngineTooOld)
            }
            Ok(server) => {
                let limits = server.limits;
                state.server = Some(server);
                Ok(limits)
            }
            Err(error) => {
                state.failures += 1;
                Err(error)
            }
        }
    }

    /// Read `items` (all with the same options), filling `results` at their
    /// slots: one request at a time, each within the running server's
    /// limits. An item over the server's item limit fails alone; a failed
    /// request discards the server, and the next request starts a new one
    /// if the document's restarts allow. Once `stop` is set no request
    /// starts, and the one in flight is given up (its server killed): the
    /// items left fail with [`ReadError::Stopped`].
    ///
    /// A request to a server that takes hints ([`sends_spec`](Self::sends_spec))
    /// is built only once its pages' hint cells are settled: the server is
    /// started (and its model loaded) first, then the call waits for the
    /// cells with the GPU free for other callers ([`await_hints`](Self::await_hints);
    /// the pipeline's batches queued behind this call wait for it). Each
    /// request is the one [`next_request`] makes of the items left and the
    /// server's limits, so a batch split into several requests waits, before
    /// each, only for that request's own pages.
    fn read_group(
        &self,
        state: &mut State,
        items: &[Slotted<'_>],
        options: &Value,
        results: &mut [Option<Result<String, ReadError>>],
        stop: Option<&AtomicBool>,
        turn: &mut Turn,
    ) {
        let mut rest = items;
        while !rest.is_empty() {
            if stopping(stop) {
                for (slot, _, _) in rest {
                    results[*slot] = Some(Err(ReadError::Stopped));
                }
                return;
            }
            let limits = match self.ensure_server(state, stop) {
                Ok(limits) => limits,
                Err(error) => {
                    for (slot, _, _) in rest {
                        results[*slot] = Some(Err(error.clone()));
                    }
                    return;
                }
            };
            let sizes: Vec<usize> = rest.iter().map(|(_, image, _)| image.len()).collect();
            let next = next_request(&sizes, limits);
            let waiting: Vec<&PageHint> = next
                .send
                .iter()
                .filter_map(|&n| rest[n].2)
                .filter(|hint| !hint.is_settled())
                .collect();
            if !waiting.is_empty() && state.server.as_ref().is_some_and(|s| self.sends_spec(s)) {
                if !self.await_hints(&waiting, turn, stop) {
                    for (slot, _, _) in rest {
                        results[*slot] = Some(Err(ReadError::Stopped));
                    }
                    return;
                }
                // The server is looked at again: it may have gone while the
                // call waited.
                continue;
            }
            for &n in &next.too_large {
                let (slot, image, _) = rest[n];
                results[slot] = Some(Err(ReadError::Image(format!(
                    "an image of {} bytes (the engine server takes at most {})",
                    image.len(),
                    limits.item_bytes
                ))));
            }
            let send: Vec<Slotted<'_>> = next.send.iter().map(|&n| rest[n]).collect();
            rest = &rest[next.taken..];
            if !send.is_empty() {
                self.request(state, &send, options, results, stop);
            }
        }
    }

    /// Waits, with the GPU given up, until every cell of `waiting` is
    /// settled (Vision has read its page, or no hint will come), the
    /// batch's hint deadline passes, or `stop` is set; then takes the GPU
    /// again. Past the deadline the cells still waiting are closed (their
    /// pages go without a hint) and the run's log gets a warning of counts.
    /// Returns `false` once stopped (the GPU is then not held).
    fn await_hints(
        &self,
        waiting: &[&PageHint],
        turn: &mut Turn,
        stop: Option<&AtomicBool>,
    ) -> bool {
        drop(turn.gpu.take());
        let mut outcome = HintWait::Settled;
        for hint in waiting {
            outcome = hint.wait(turn.hints_until, stop);
            if outcome != HintWait::Settled {
                break;
            }
        }
        match outcome {
            HintWait::Stopped => return false,
            HintWait::TimedOut => {
                // Counted as closed under each cell's lock: a cell that
                // Vision's text reached after the deadline keeps it and is
                // not counted.
                let late = waiting.iter().filter(|hint| hint.close()).count();
                if late > 0 {
                    self.warnings
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(format!(
                            "{}: warning: {late} {} did not come within {} s",
                            self.name,
                            if late == 1 { "hint" } else { "hints" },
                            self.hint_timeout.as_secs_f64()
                        ));
                }
            }
            HintWait::Settled => {}
        }
        match lock_until(&GPU, stop) {
            Some(gpu) => {
                turn.gpu = Some(gpu.unwrap_or_else(PoisonError::into_inner));
                true
            }
            None => false,
        }
    }

    /// Run one request of `items`, filling `results` at their slots.
    fn request(
        &self,
        state: &mut State,
        items: &[Slotted<'_>],
        options: &Value,
        results: &mut [Option<Result<String, ReadError>>],
        stop: Option<&AtomicBool>,
    ) {
        let id = state.next_id;
        state.next_id += 1;
        let numbered: Vec<(u64, &[u8], Option<&PageHint>)> = items
            .iter()
            .enumerate()
            .map(|(n, (_, image, hint))| (n as u64, *image, *hint))
            .collect();
        self.ledger.open(id);
        let started = Instant::now();
        let outcome = match state.server.as_mut() {
            Some(server) => self.exchange(server, id, &numbered, options, stop),
            None => Err(ReadError::Spawn(
                "the engine server is not running".to_owned(),
            )),
        };
        self.ledger.sent(timings::Sent {
            id,
            items: items.len(),
            host: started.elapsed(),
            failed: outcome.is_err(),
        });
        let texts = match outcome {
            Ok(reply) => {
                if reply.exiting {
                    // Its engine panicked: the server must not be used
                    // again, whatever it does next.
                    state.discard();
                }
                reply.results
            }
            Err(ReadError::Stopped) => {
                // Given up for a stop: the server is killed (it may be part
                // way through the request), but it did not fail.
                state.give_up();
                vec![Err(ReadError::Stopped); items.len()]
            }
            Err(error) => {
                // Out of step or gone: this server is finished.
                state.discard();
                vec![Err(error); items.len()]
            }
        };
        for ((slot, _, _), text) in items.iter().zip(texts) {
            results[*slot] = Some(text);
        }
    }
}

impl Reader for EngineReader {
    fn name(&self) -> &str {
        &self.name
    }

    fn scope(&self) -> Scope {
        self.scope
    }

    fn identity(&self) -> String {
        match &self.expected_hash {
            Some(hash) => format!("engine:{}:{hash}", self.kind.name()),
            None => self.name.clone(),
        }
    }

    /// One item, as a batch of one. The resolution of a single image is not
    /// known, so `engine:paddle` does not scale it.
    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        self.read_batch(&[BatchItem {
            image,
            media_type,
            dpi: 0.0,
            hint: None,
        }])
        .pop()
        .unwrap_or_else(|| Err(ReadError::Protocol("no result".to_owned())))
    }

    fn batch_limit(&self) -> Option<usize> {
        Some(self.batch_limit)
    }

    fn request_limit(&self) -> Option<usize> {
        Some(self.requested())
    }

    /// Strips for a `paddle` reader of `block` scope with `paddle_strip_lines`
    /// above 0 and a minimum input size of at most [`MAX_STRIP_MIN_PIXELS`]:
    /// with the model's full floor a strip would be enlarged, so no strips.
    fn strip_policy(&self) -> Option<StripPolicy> {
        (self.kind == EngineKind::Paddle
            && self.scope == Scope::Block
            && self.paddle_strip_lines > 0
            && self.paddle_min_pixels <= MAX_STRIP_MIN_PIXELS)
            .then_some(StripPolicy {
                max_lines: self.paddle_strip_lines,
                floor_pixels: self.paddle_min_pixels,
                max_dpi: self.paddle_max_dpi,
            })
    }

    /// A page policy for an `ovis` reader of `page` scope with
    /// `ovis_compact` or an `ovis_glyph_px` above 0: the pipeline sends each
    /// page cropped, shrunk or scaled as [`crate::pipeline::compact`]
    /// decides, within `ovis_max_pixels`. The request's options do not
    /// change: the reshaped page is already on the grid the server would
    /// resize it to.
    fn page_policy(&self) -> Option<PagePolicy> {
        (self.kind == EngineKind::Ovis
            && self.scope == Scope::Page
            && (self.ovis_compact || self.ovis_glyph_px > 0))
            .then_some(PagePolicy {
                compact: self.ovis_compact,
                glyph_px: self.ovis_glyph_px,
                max_pixels: self.ovis_max_pixels,
            })
    }

    /// An `ovis` reader of `page` scope with `ovis_spec`: its server drafts
    /// from each page's text from Vision. Not once its server's hello has
    /// left `spec` out (an older server, or one started with `--no-spec`):
    /// no hint would be sent.
    fn wants_hints(&self) -> bool {
        self.takes_hints() && self.spec_offered.load(Ordering::Relaxed) != SPEC_NOT_OFFERED
    }

    fn begin_document(&self) {
        self.lock_state().failures = 0;
    }

    /// Start the server (and so load its model) ahead of the first batch, if
    /// none is running: under the reader's state lock, as a batch starts
    /// one, so a batch that comes while the server loads waits for it and
    /// uses it, and no second server is started. Not under the GPU lock: the
    /// two engines load their models at the same time, and a batch of the
    /// other engine may run meanwhile. A new job starts here, so the
    /// failures of the last document are forgotten first; a server that
    /// fails to start counts against nothing ([`begin_document`] starts the
    /// document's own count), and the first batch tries again. A stop gives
    /// up the wait for the state and the server's start (the server is
    /// killed).
    ///
    /// [`begin_document`]: Reader::begin_document
    fn warm_up(&self, stop: Option<&AtomicBool>) -> Result<bool, ReadError> {
        let Some(locked) = lock_until(&self.state, stop) else {
            return Err(ReadError::Stopped);
        };
        let mut state = self.recovered(locked);
        state.failures = 0;
        if state
            .server
            .as_mut()
            .is_some_and(|server| server.group.exited().is_none())
        {
            return Ok(false);
        }
        self.ensure_server(&mut state, stop).map(|_| true)
    }

    /// One line per request sent since the last call: the items sent, the
    /// server's phase timings (preparation, vision, prefill, decode, steps,
    /// tokens, wall, and its batches and patches for `paddle` or its pages
    /// and rows for `ovis`) and the time this client saw. Only numbers that
    /// the server wrote in its exact timings format are used
    /// (the private `timings` module); a request without them says so.
    /// Before them, a warning line for each request whose wait for hints
    /// ran out ([`HINT_TIMEOUT`]), with the count of hints that did not come.
    fn take_timings(&self) -> Vec<String> {
        let (taken, dropped) = self.ledger.take(TIMINGS_WAIT);
        let mut lines: Vec<String> =
            std::mem::take(&mut *self.warnings.lock().unwrap_or_else(PoisonError::into_inner));
        lines.reserve(taken.len() + 1);
        if dropped > 0 {
            lines.push(timings::render_dropped(&self.name, dropped));
        }
        lines.extend(
            taken.iter().map(|(sent, record)| {
                timings::render(&self.name, self.kind, sent, record.as_ref())
            }),
        );
        lines
    }

    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        self.read_batch_until(items, None)
    }

    /// The batch as requests of at most the server's item limit (this
    /// reader's [`request_limit`](Reader::request_limit) or lower), one at a
    /// time. Each request has its own deadline ([`Self::batch_deadline`] for
    /// its items), so a larger request gets a proportionally longer one;
    /// the deadline starts once the request's pages have their hints (an
    /// `ovis` reader with `ovis_spec` to a server that offers `spec` waits
    /// for them, at most [`HINT_TIMEOUT`] from the start of the call, with
    /// its server already started). A stop gives up the request in flight,
    /// or the wait for hints, within [`STOP_SLICE`] (a request's server is
    /// killed) and starts no other.
    fn read_batch_until(
        &self,
        items: &[BatchItem<'_>],
        stop: Option<&AtomicBool>,
    ) -> Vec<Result<String, ReadError>> {
        // The end of the wait for hints counts from the call's start, before
        // the waits for this reader's state and for the GPU.
        let hints_until = Instant::now() + self.hint_timeout;
        let mut results: Vec<Option<Result<String, ReadError>>> = vec![None; items.len()];
        // Items with the same options, in order of first appearance.
        let mut groups: Vec<OptionGroup<'_>> = Vec::new();
        for (slot, item) in items.iter().enumerate() {
            if item.image.is_empty() || item.image.len() > MAX_ITEM_BYTES {
                results[slot] = Some(Err(ReadError::Image(format!(
                    "an image of {} bytes (the engine takes 1 to {MAX_ITEM_BYTES})",
                    item.image.len()
                ))));
                continue;
            }
            let options = self.options_for(item.dpi);
            let hint = item.hint.filter(|_| self.takes_hints());
            match groups.iter_mut().find(|(o, _)| *o == options) {
                Some((_, group)) => group.push((slot, item.image, hint)),
                None => groups.push((options, vec![(slot, item.image, hint)])),
            }
        }
        if !groups.is_empty() {
            // The waits for this reader's state and for the GPU look at the
            // stop flag: a stop while another call holds either fails these
            // items as stopped, and no request is made.
            if let Some(locked) = lock_until(&self.state, stop) {
                let mut state = self.recovered(locked);
                if let Some(gpu) = lock_until(&GPU, stop) {
                    let mut turn = Turn {
                        gpu: Some(gpu.unwrap_or_else(PoisonError::into_inner)),
                        hints_until,
                    };
                    for (options, group) in &groups {
                        // A stop while the GPU was taken again after a wait
                        // for hints: the items left fail as stopped (below).
                        if turn.gpu.is_none() {
                            break;
                        }
                        self.read_group(&mut state, group, options, &mut results, stop, &mut turn);
                    }
                }
            }
            for (_, group) in &groups {
                for (slot, _, _) in group {
                    results[*slot].get_or_insert(Err(ReadError::Stopped));
                }
            }
        }
        results
            .into_iter()
            .map(|r| r.unwrap_or_else(|| Err(ReadError::Protocol("no result".to_owned()))))
            .collect()
    }
}

#[cfg(test)]
mod tests;
mod timings;
