//! Readers: language models that transcribe an image on their own.
//!
//! A [`Reader`] gets the bytes of one image and returns its text as plain
//! text, or an error. What it returns is its own reading of the image, which
//! [`correct`](crate::correct) compares with Apple Vision's. No reader's
//! output depends on Vision's text: `engine:paddle` never sees it, and
//! `engine:ovis` is given each page's Vision text only as a hint for
//! speculative decoding ([`PageHint`]), which does not change its output.
//! Readers are `Send + Sync` and are called from a bounded pool of threads
//! (see [`pipeline`](crate::pipeline)); a reader that fails costs its own
//! reading of that image and nothing else.
//!
//! # Scope
//!
//! Each reader has a [`Scope`], which says what one call reads:
//!
//! - `page`: the whole page image as the pipeline places it (with
//!   show-through removed when the job removes it), one call per page.
//! - `block`: a lossless crop of one layout block, one call per block, with
//!   the reading anchored to that block's words only.
//!
//! The default follows how the model is documented to be used: a model whose
//! id contains `paddleocr` reads one cropped region per call (`block`);
//! every other model reads whole pages (`page`). A `page=` or `block=` prefix
//! on the spec overrides it (`block=claude:haiku`).
//!
//! # Prompts
//!
//! [`prompt_for`] picks the text of the request from the model id:
//! `paddleocr` gets `OCR:`, `ovisocr` gets the prompt its model card documents
//! ([`OVISOCR2_PROMPT`], verbatim), anything else gets the [`INSTRUCTION`].
//!
//! # Implementations
//!
//! Three implementations, chosen by a spec string ([`from_spec`]):
//!
//! | Spec | Reader |
//! |---|---|
//! | `claude:<model>` | [`claude::ClaudeReader`]: one Claude Code CLI process per call. The program is `claude`, or `$SCAND_CLAUDE_BIN` |
//! | `openai:<base-url>#<model>` | [`openai::OpenAiReader`]: `POST <base-url>/chat/completions`, plain HTTP only |
//! | `lmstudio:<model>` | the same, at `http://127.0.0.1:1234/v1` |
//! | `engine:paddle[#<dir>]`, `engine:ovis[#<dir>]` | [`engine::EngineReader`]: a local model engine in a child process that loads the model once and reads whole batches ([`Reader::read_batch`]) |
//!
//! The spec is parsed ([`parse_spec`]) into a [`ReaderSpec`] before anything
//! connects: for `openai:` the text is split at the **first** `#` (the model
//! may contain more), the model may not be empty, and the base URL goes
//! through [`endpoint::Endpoint::parse`], which refuses user information,
//! queries, fragments, `..` segments, bad hosts and ports, and anything but
//! `http`. A host that is not this machine (`localhost`, `127.0.0.0/8`,
//! `[::1]`) is refused unless [`SpecOptions::allow_remote`] is set
//! (`--allow-remote-readers`), because the page image would leave the Mac.
//! The HTTP client follows no redirects.
//!
//! Two specs for the same reader ([`ReaderSpec::identity`]: same backend,
//! endpoint and model, with `lmstudio:X` equal to
//! `openai:http://127.0.0.1:1234/v1#X` and `localhost` equal to `127.0.0.1`)
//! would cast two votes from one voice, so [`distinct`] rejects the list.
//!
//! Whatever a reader returns is cleaned by [`sanitise::sanitise`] before it is
//! aligned to Vision's words; the readers return the model's text as it came.
//!
//! # Privacy
//!
//! The page image (for a `block` reader, crops of the page's blocks, which
//! together cover all of its text) goes to the model behind each configured
//! reader and nowhere else. The HTTP client does not use proxy environment variables, so
//! a local server stays local. Errors are safe to print by default: the
//! [`Display`](fmt::Display) of a [`ReadError`] names only its kind and
//! non-private facts (a status code, a timeout); the model's text, an error
//! body, a CLI diagnostic and the like are in [`ReadError::reveal`], which
//! callers print only when the user asked for text.

pub mod claude;
pub mod endpoint;
pub mod engine;
pub(crate) mod group;
pub mod openai;
pub mod sanitise;

use std::error::Error;
use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use endpoint::{Endpoint, EndpointError};

/// How long one call may take before it is abandoned. Default for every
/// reader.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);

/// The shortest per-call timeout `--reader-timeout` accepts, in seconds.
pub const MIN_TIMEOUT_SECS: u64 = 5;

/// The longest per-call timeout `--reader-timeout` accepts, in seconds.
pub const MAX_TIMEOUT_SECS: u64 = 1800;

/// The environment variable that names the `claude` program.
pub const CLAUDE_BIN_VAR: &str = "SCAND_CLAUDE_BIN";

/// Where `lmstudio:<model>` sends requests.
pub const LMSTUDIO_BASE_URL: &str = "http://127.0.0.1:1234/v1";

/// What a reader is asked to do with a page image.
pub const INSTRUCTION: &str = "Transcribe all printed text on this page exactly as printed, \
one output line per printed line, in reading order. Correct nothing: keep misspellings, odd \
punctuation and numbers as they are printed. Reply with only the transcription.";

/// The prompt for a model that wants a bare task word instead of an
/// instruction (`PaddleOCR-VL`).
pub const PADDLEOCR_PROMPT: &str = "OCR:";

/// The prompt `OvisOCR2` documents, used verbatim for a model whose id
/// contains `ovisocr`.
///
/// Source: the inference example on <https://huggingface.co/ATH-MaaS/OvisOCR2>
/// (the same text is on the `tokimoa/ovisocr2-mlx-8bit` card). The example
/// starts the string with a newline, which only separates it from the image
/// placeholder in a raw prompt; a chat request carries the image as its own
/// part, so the text starts at "Extract". The model answers in Markdown with
/// HTML tables and `<img>` placeholders; [`sanitise`](sanitise::sanitise)
/// removes the markup before the reading is aligned.
pub const OVISOCR2_PROMPT: &str = r#"Extract all readable content from the image in natural human reading order and output the result as a single Markdown document. For charts or images, represent them using an HTML image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. Transcribe all other text as standard Markdown. Preserve the original text without translation or paraphrasing."#;

/// The largest image `PaddleOCR-VL` takes without downsizing it, in pixels:
/// 1280 x 28 x 28 (its documentation). A block crop above this is scaled
/// down by the server.
pub const PADDLEOCR_MAX_PIXELS: u64 = 1280 * 28 * 28;

/// What a reader reads in one call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// The whole page image, one call per page; the reading covers the whole
    /// page.
    Page,
    /// A crop of one layout block, one call per block; the reading covers
    /// that block's words only.
    Block,
}

impl Scope {
    /// The scope a model reads by default: `block` for a model whose id
    /// contains `paddleocr` (it is documented to read one cropped region per
    /// call), `page` for every other.
    #[must_use]
    pub fn default_for_model(model: &str) -> Self {
        if model.to_ascii_lowercase().contains("paddleocr") {
            Self::Block
        } else {
            Self::Page
        }
    }

    /// The scope prefix of a spec (`page=` or `block=`) and the rest of the
    /// spec; `None` for the scope if there is no prefix.
    fn split_prefix(spec: &str) -> (Option<Self>, &str) {
        if let Some(rest) = spec.strip_prefix("page=") {
            (Some(Self::Page), rest)
        } else if let Some(rest) = spec.strip_prefix("block=") {
            (Some(Self::Block), rest)
        } else {
            (None, spec)
        }
    }
}

impl fmt::Display for Scope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Page => "page",
            Self::Block => "block",
        })
    }
}

/// One image of a [`MultiRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImagePart<'a> {
    /// The encoded image.
    pub bytes: &'a [u8],
    /// Its MIME type, such as `image/png`.
    pub media_type: &'a str,
}

/// One request that holds several images and one text, for a model that is
/// asked a question about them (the dispute tiebreaker; see
/// [`tiebreak`](crate::tiebreak)). The fixed instructions go in the system
/// role; the images come first, in order, then the text, in one user message.
/// Text copied from a document therefore never shares a role with the
/// instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiRequest<'a> {
    /// The fixed instructions, sent as the system prompt (the Claude CLI's
    /// `--system-prompt`, an `OpenAI` `system` message). Empty: the reader's
    /// own default, and for an `OpenAI` reader no system message.
    pub system: &'a str,
    /// The images, in the order the text refers to them.
    pub images: &'a [ImagePart<'a>],
    /// The question, with the data it is about (the user message's text).
    pub text: &'a str,
}

/// One image of a [`Reader::read_batch`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchItem<'a> {
    /// The encoded image: a page or a block crop.
    pub image: &'a [u8],
    /// Its MIME type, such as `image/jpeg`.
    pub media_type: &'a str,
    /// The resolution of the scan it comes from, in dots per inch (a crop
    /// keeps the page's resolution). An engine reader caps its resolution
    /// with it; other readers ignore it.
    pub dpi: f64,
    /// For a whole page sent to a reader that [wants hints](Reader::wants_hints):
    /// the page's text from Apple Vision once Vision has read it
    /// ([`PageHint`]). Other items and readers have `None`.
    pub hint: Option<&'a PageHint>,
}

/// A page's text from Apple Vision as a hint for a reader that drafts from
/// it (`engine:ovis` with speculative decoding). The pipeline settles it
/// once, after Vision's recognition call returns: with the page's text, cut
/// to [`PageHint::MAX_BYTES`] ([`set`](Self::set)), or as "no hint will
/// come" ([`close`](Self::close): Vision did not read the page, the run is
/// stopping, no reader still wants hints, or the page was turned and its
/// request as shown has a cell of its own); a run that unwinds before
/// that closes every cell. The reader waits for its pages' cells to settle
/// ([`wait`](Self::wait), with a deadline of its own as the last resort)
/// before it builds their request, then takes the text, and that spends the
/// cell: its text is released, and a later `set` keeps nothing. Page text:
/// its [`Debug`] form shows only its length.
#[derive(Default)]
pub struct PageHint {
    slot: std::sync::Mutex<HintSlot>,
    /// Notified when the cell settles.
    settled: std::sync::Condvar,
    /// How many calls are in [`wait`](Self::wait) now ([`waiters`](Self::waiters)).
    waiters: std::sync::atomic::AtomicUsize,
}

/// What a [`PageHint`] holds (page text: no `Debug`).
#[derive(Clone, Default, PartialEq)]
enum HintSlot {
    /// Not settled yet.
    #[default]
    Waiting,
    Text(String),
    /// No hint will come.
    Closed,
    /// Taken for a request (or set aside): nothing more is kept.
    Spent,
}

/// How a wait for a [`PageHint`] ended ([`PageHint::wait`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HintWait {
    /// The cell is settled: its text is there, or no hint will come.
    Settled,
    /// The deadline passed first; the cell may still be waiting.
    TimedOut,
    /// The stop flag was set first.
    Stopped,
}

impl PageHint {
    /// The most text a hint keeps, in bytes of UTF-8 (the engine server's
    /// bound; a longer text is cut at a character boundary).
    pub const MAX_BYTES: usize = engine::MAX_HINT_BYTES;

    /// An empty cell (no text yet).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn slot(&self) -> std::sync::MutexGuard<'_, HintSlot> {
        self.slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Settles a waiting cell as `to` and wakes its waiters; a cell already
    /// settled (or spent) keeps what it has. Returns whether this call
    /// settled it.
    fn settle(&self, to: impl FnOnce() -> HintSlot) -> bool {
        let mut slot = self.slot();
        if *slot != HintSlot::Waiting {
            return false;
        }
        *slot = to();
        drop(slot);
        self.settled.notify_all();
        true
    }

    /// Sets the text, cut to [`PageHint::MAX_BYTES`] at a character
    /// boundary, if the cell is waiting: the first call (or
    /// [`close`](Self::close)) wins, and a cell already spent keeps nothing.
    pub fn set(&self, mut text: String) {
        self.settle(|| {
            text.truncate(engine::cut_hint(&text, Self::MAX_BYTES).len());
            HintSlot::Text(text)
        });
    }

    /// Settles a waiting cell with no text: no hint will come for its page.
    /// A cell already settled keeps what it has. Returns whether this call
    /// closed it (the cell was still waiting), under the cell's lock: a
    /// count of these is a count of pages that got no hint.
    pub fn close(&self) -> bool {
        self.settle(|| HintSlot::Closed)
    }

    /// How many calls are in [`wait`](Self::wait) on this cell now: one
    /// counts from the moment it holds the cell's lock (so a later settle
    /// wakes it) until it returns. Lets a test act only once a reader is
    /// known to wait.
    #[must_use]
    pub fn waiters(&self) -> usize {
        self.waiters.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Whether the cell is settled: set, closed or spent (nothing more will
    /// come for it).
    #[must_use]
    pub fn is_settled(&self) -> bool {
        *self.slot() != HintSlot::Waiting
    }

    /// Waits until the cell is settled, `until` passes, or `stop` is set.
    /// Each time it looks (on entry and on every wake), it looks in that
    /// order and returns the first that holds: a settled cell is
    /// [`HintWait::Settled`] even with the stop set or the deadline passed,
    /// and a stop is [`HintWait::Stopped`] even past the deadline. A
    /// condition variable wakes the wait when the cell settles; with a stop
    /// flag the wait also looks at the flag every [`engine::STOP_SLICE`]
    /// (the flag has no way to wake it), so a stop is seen within that.
    pub fn wait(&self, until: Instant, stop: Option<&std::sync::atomic::AtomicBool>) -> HintWait {
        /// Counts the wait in [`PageHint::waiters`] until it returns.
        struct Counted<'c>(&'c std::sync::atomic::AtomicUsize);
        impl Drop for Counted<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
        let mut slot = self.slot();
        self.waiters
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let _counted = Counted(&self.waiters);
        loop {
            if *slot != HintSlot::Waiting {
                return HintWait::Settled;
            }
            if stop.is_some_and(|s| s.load(std::sync::atomic::Ordering::SeqCst)) {
                return HintWait::Stopped;
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return HintWait::TimedOut;
            }
            let slice = if stop.is_some() {
                left.min(engine::STOP_SLICE)
            } else {
                left
            };
            slot = match self.settled.wait_timeout(slot, slice) {
                Ok((slot, _)) => slot,
                Err(poisoned) => poisoned.into_inner().0,
            };
        }
    }

    /// The text for the page's request, if it has been set; either way the
    /// cell is spent (its text released, later `set`s ignored).
    #[must_use]
    pub fn take(&self) -> Option<String> {
        let taken = std::mem::replace(&mut *self.slot(), HintSlot::Spent);
        // A cell taken while still waiting (its wait timed out) is settled
        // now: wake anyone else waiting on it.
        self.settled.notify_all();
        match taken {
            HintSlot::Text(text) => Some(text),
            HintSlot::Waiting | HintSlot::Closed | HintSlot::Spent => None,
        }
    }

    /// Bytes of text the cell holds now (0: none).
    #[must_use]
    pub fn len(&self) -> usize {
        match &*self.slot() {
            HintSlot::Text(text) => text.len(),
            HintSlot::Waiting | HintSlot::Closed | HintSlot::Spent => 0,
        }
    }

    /// The cell holds no text.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The hint of a Vision page: each line's words joined with spaces, the
    /// lines with newlines, in the order Vision gave them, cut to
    /// [`PageHint::MAX_BYTES`] at a character boundary (built no further
    /// than that).
    #[must_use]
    pub fn vision_text(page: &crate::vision::Page) -> String {
        let mut out = String::new();
        let mut line = String::new();
        for words in page.lines.iter().map(|l| &l.words) {
            if out.len() > Self::MAX_BYTES {
                break;
            }
            line.clear();
            for (n, word) in words.iter().enumerate() {
                if n > 0 {
                    line.push(' ');
                }
                line.push_str(&word.text);
                if out.len() + line.len() > Self::MAX_BYTES {
                    break;
                }
            }
            if line.is_empty() {
                continue;
            }
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&line);
        }
        out.truncate(engine::cut_hint(&out, Self::MAX_BYTES).len());
        out
    }
}

impl std::fmt::Debug for PageHint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &*self.slot() {
            HintSlot::Waiting => f.write_str("PageHint(not set)"),
            HintSlot::Text(text) => write!(f, "PageHint({} bytes)", text.len()),
            HintSlot::Closed => f.write_str("PageHint(none coming)"),
            HintSlot::Spent => f.write_str("PageHint(spent)"),
        }
    }
}

impl PartialEq for PageHint {
    fn eq(&self, other: &Self) -> bool {
        if std::ptr::eq(self, other) {
            return true;
        }
        // One lock at a time, never both.
        let mine = self.slot().clone();
        mine == *other.slot()
    }
}

/// How a batch reader of `block` scope wants its crops cut into strips
/// (see [`crate::pipeline::crop::strips`]): the pipeline cuts each block into
/// full-width strips of about `max_lines` text lines (a strip may hold one
/// more where a cut had to move, and more where a block has no place to cut)
/// and sends the strips, not the block, as items; the strips' readings are
/// joined with newlines into the block's one reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StripPolicy {
    /// The target number of text lines in one strip, at least 1.
    pub max_lines: u32,
    /// The reader's minimum input size in pixels: a strip is never
    /// enlarged to it, so a block is cut into no more strips than its
    /// area (after the resolution cap) holds floors.
    pub floor_pixels: u32,
    /// The reader's resolution cap in dots per inch, as for
    /// [`BatchItem::dpi`]: the strips' area counts at this resolution.
    pub max_dpi: u32,
}

/// How a batch reader of `page` scope wants its page images prepared (an
/// opt-in input policy of `engine:ovis`, see [`crate::pipeline::compact`]):
/// the pipeline sends the reshaped page, which only the reading of the page
/// is made from (a reading is plain text, so nothing maps back to the
/// scan). A page the policy cannot safely reshape is sent unreshaped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagePolicy {
    /// Crop the page to its ink and shrink its blank bands.
    pub compact: bool,
    /// Scale the page so its smallest print is this many pixels tall at the
    /// model's input; 0: no print-size scaling.
    pub glyph_px: u32,
    /// The reader's pixel budget per page: the reshaped page is never larger.
    pub max_pixels: u64,
}

/// A model that transcribes one page image.
pub trait Reader: Send + Sync {
    /// The spec-like label used in reports, such as `claude:haiku`.
    fn name(&self) -> &str;

    /// What one call reads: the whole page, or one block's crop. The default
    /// is [`Scope::Page`].
    fn scope(&self) -> Scope {
        Scope::Page
    }

    /// What makes this reader the same voice as another: two readers with
    /// equal identities are one reader listed twice. The default is the
    /// [`name`](Self::name).
    fn identity(&self) -> String {
        self.name().to_owned()
    }

    /// Transcribe the image (`media_type` is its MIME type, such as
    /// `image/jpeg`) into plain text.
    ///
    /// # Errors
    /// See [`ReadError`]. An error is final for this call; the caller does not
    /// retry.
    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError>;

    /// The most items this reader wants in one [`read_batch`](Self::read_batch)
    /// call, if it wants batches at all. `None` (the default): the pipeline
    /// calls [`read`](Self::read) once per item from its pool of workers.
    /// `Some(n)`: the pipeline hands it all of a document's items, `n` at a
    /// time, one batch at a time, off the pool (the local model engines).
    fn batch_limit(&self) -> Option<usize> {
        None
    }

    /// The most items this batch reader takes in one
    /// [`read_batch`](Self::read_batch) call when several of its batches
    /// wait for it together: the pipeline's batch lane joins the batches of
    /// this reader that are queued when it starts one, up to this many items,
    /// into one call. The default is [`batch_limit`](Self::batch_limit):
    /// batches are never joined. A local engine runs one call as one
    /// request, inside which it plans its own batches and overlaps them.
    fn request_limit(&self) -> Option<usize> {
        self.batch_limit()
    }

    /// Whether this batch reader of `block` scope reads strips of a block
    /// instead of the block (an opt-in input policy of `engine:paddle`).
    /// `None` (the default): one item per block crop.
    fn strip_policy(&self) -> Option<StripPolicy> {
        None
    }

    /// Whether this batch reader of `page` scope wants its pages reshaped
    /// (an opt-in input policy of `engine:ovis`). `None` (the default): the
    /// page is sent unreshaped, and is queued before Vision answers (a
    /// reader that [wants hints](Self::wants_hints) may then wait for them
    /// in its call).
    fn page_policy(&self) -> Option<PagePolicy> {
        None
    }

    /// Whether this batch reader of `page` scope takes each page's text
    /// from Vision as a hint ([`BatchItem::hint`]; `engine:ovis` with
    /// speculative decoding). `false` (the default): the pipeline makes no
    /// hints. Asked when a document starts and again when Vision is done
    /// (the answer may turn `false` meanwhile: then every cell is closed
    /// with no hint). The pipeline settles every cell it makes, so a reader
    /// that wants hints may wait for its pages' cells ([`PageHint::wait`])
    /// before it sends them.
    fn wants_hints(&self) -> bool {
        false
    }

    /// A new document starts: the pipeline calls this once per document,
    /// before the first item. The default does nothing; an engine reader
    /// resets its restart budget here.
    fn begin_document(&self) {}

    /// Get ready to read, ahead of the first item: the daemon's job worker
    /// calls this on a thread of its own when a scan starts, so that a slow
    /// start (an engine server loading its model) is over before the pages
    /// arrive. It returns once the reader is ready or has failed to get
    /// ready; either way a later call reads as usual (a reader that could
    /// not get ready tries again then). The default has nothing to prepare
    /// and returns `Ok(false)`. `Ok(true)`: something was prepared now (an
    /// engine server was started). A stop gives up the preparation.
    ///
    /// # Errors
    /// Why the reader could not get ready (a [`ReadError`], whose display
    /// shows no document text).
    fn warm_up(&self, stop: Option<&std::sync::atomic::AtomicBool>) -> Result<bool, ReadError> {
        let _ = stop;
        Ok(false)
    }

    /// Lines of per-request timings this reader collected since the last
    /// call, for the run's log: counts and seconds only, never document
    /// text. The default has none; a local engine has one line per request
    /// with its server's phase timings.
    fn take_timings(&self) -> Vec<String> {
        Vec::new()
    }

    /// Transcribe several images, one result per item, in item order. The
    /// default calls [`read`](Self::read) for each item in turn, so a reader
    /// without batches behaves exactly as with single calls.
    ///
    /// A result list of the wrong length is a bug in the reader; the pipeline
    /// fails the items that have no result.
    fn read_batch(&self, items: &[BatchItem<'_>]) -> Vec<Result<String, ReadError>> {
        items
            .iter()
            .map(|item| self.read(item.image, item.media_type))
            .collect()
    }

    /// [`read_batch`](Self::read_batch) under a stop flag: a reader that can
    /// gives up a call in flight soon after `stop` is set, and its items
    /// fail with [`ReadError::Stopped`]. The default ignores the flag (the
    /// call runs to its end).
    fn read_batch_until(
        &self,
        items: &[BatchItem<'_>],
        stop: Option<&std::sync::atomic::AtomicBool>,
    ) -> Vec<Result<String, ReadError>> {
        let _ = stop;
        self.read_batch(items)
    }

    /// Answer one question about several images: one user message with the
    /// images, then the text. The same timeout, size caps, truncation checks
    /// and process-group cleanup apply as for [`read`](Self::read). The
    /// default refuses, for a reader that takes one image per call.
    ///
    /// # Errors
    /// See [`ReadError`]; an error is final for this call.
    fn ask(&self, request: &MultiRequest<'_>) -> Result<String, ReadError> {
        let _ = request;
        Err(ReadError::Protocol(
            "this reader takes one image per call".to_owned(),
        ))
    }
}

/// Why a reader gave no text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadError {
    /// The command could not be started.
    Spawn(String),
    /// The call did not finish in time; a child process was killed.
    Timeout(Duration),
    /// The command ran but did not give a usable answer (an error result, or
    /// output that ended without one).
    Protocol(String),
    /// The server answered with a status other than 200.
    Http {
        /// The status code.
        status: u16,
        /// The start of the response body.
        body: String,
    },
    /// The server could not be reached or the connection failed.
    Transport(String),
    /// The server's reply was not what the interface specifies.
    Malformed(String),
    /// The reader panicked (a bug in it); the pipeline caught it.
    Panicked,
    /// The image for the call could not be made (a block crop that could not
    /// be cut); no call was sent.
    Image(String),
    /// The model stopped before it finished: an OpenAI-compatible server
    /// gave a `finish_reason` other than `stop` (such as `length`), or a
    /// local engine reported the item as `truncated` (its token limit). The
    /// text is cut off, so none of it is used and the item fails alone.
    Truncated(String),
    /// The reply is larger than the reader accepts, in bytes.
    TooLarge(u64),
    /// A local model engine could not read this item (an image it could not
    /// decode, a failure on the GPU); the other items of its batch are not
    /// affected. Holds the engine's message.
    Engine(String),
    /// The run was stopping, so the call was not made.
    Stopped,
    /// A strip of a block was read as empty or only whitespace. Every strip
    /// holds at least one text line, so the model dropped it, and the block's
    /// reading would be missing text.
    EmptyStrip,
    /// The engine server is older than this `scand`: its hello does not list
    /// `min_pixels`, which the configured input floor needs. Nothing was sent.
    EngineTooOld,
}

/// What [`ReadError::EngineTooOld`] says (no document text in it).
const ENGINE_TOO_OLD: &str = "the engine server is older than scand: it does not accept the \
     lowered input floor (--paddle-min-pixels); rebuild and reinstall paddle-serve to match scand";

/// Safe to print anywhere: the kind of failure and facts that are not
/// document text (a status code, a limit, a timeout). The raw detail, which
/// can hold the model's text, an error body or a CLI diagnostic, is in
/// [`ReadError::reveal`].
impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Image(_) => f.write_str("no image to send (a block crop could not be made)"),
            Self::Spawn(_) => f.write_str("cannot start the command"),
            Self::Timeout(d) => write!(f, "timed out after {:.0} s", d.as_secs_f64()),
            Self::Protocol(_) => f.write_str("the command gave no usable answer"),
            Self::Http { status, .. } => write!(f, "HTTP status {status}"),
            Self::Transport(_) => f.write_str("connection failed"),
            Self::Malformed(_) => f.write_str("malformed reply"),
            Self::Panicked => f.write_str("the reader panicked"),
            Self::Truncated(_) => f.write_str("the reply was cut off before the model finished"),
            Self::TooLarge(limit) => write!(f, "the reply is larger than {limit} bytes"),
            Self::Engine(_) => f.write_str("the engine could not read this item"),
            Self::Stopped => f.write_str("not read: the run was stopping"),
            Self::EmptyStrip => f.write_str("a strip of the block was read as empty"),
            Self::EngineTooOld => f.write_str(ENGINE_TOO_OLD),
        }
    }
}

/// The text-revealing form of a [`ReadError`]: its kind and its raw detail.
/// Print it only when the user asked to see document text.
#[derive(Debug, Clone, Copy)]
pub struct Revealed<'a>(&'a ReadError);

impl fmt::Display for Revealed<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            ReadError::Image(m) => write!(f, "no image to send: {m}"),
            ReadError::Spawn(m) => write!(f, "cannot start the command: {m}"),
            ReadError::Protocol(m) => write!(f, "{m}"),
            ReadError::Http { status, body } => write!(f, "HTTP status {status}: {body}"),
            ReadError::Transport(m) => write!(f, "connection failed: {m}"),
            ReadError::Malformed(m) => write!(f, "malformed reply: {m}"),
            ReadError::Truncated(reason) => write!(f, "the reply was cut off ({reason})"),
            ReadError::Engine(m) => write!(f, "the engine could not read this item: {m}"),
            ReadError::Timeout(_)
            | ReadError::Panicked
            | ReadError::TooLarge(_)
            | ReadError::EmptyStrip
            | ReadError::EngineTooOld
            | ReadError::Stopped => {
                write!(f, "{}", self.0)
            }
        }
    }
}

impl ReadError {
    /// This error with its raw detail (see [`Revealed`]).
    #[must_use]
    pub fn reveal(&self) -> Revealed<'_> {
        Revealed(self)
    }
}

impl Error for ReadError {}

/// Why a reader spec could not be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecError {
    /// Not `claude:`, `openai:`, `lmstudio:` or `engine:`.
    Unknown(String),
    /// The model (or, for `openai:`, the `#<model>` part) is missing.
    MissingModel(String),
    /// An `openai:` base URL that is not plain `http://`.
    NotHttp(String),
    /// An `openai:` base URL that breaks the URL rules of
    /// [`endpoint::Endpoint::parse`].
    BadUrl(EndpointError),
    /// An `openai:` base URL whose host is not this machine, and remote
    /// readers were not allowed. Holds the host.
    Remote(String),
    /// Two readers are the same reader ([`ReaderSpec::identity`]); holds the
    /// two labels.
    Duplicate(String, String),
    /// `engine:<name>` with a name that is not `paddle` or `ovis`.
    UnknownEngine(String),
    /// The server program of an `engine:` reader is not where it was looked
    /// for; holds that path.
    EngineProgram(PathBuf),
    /// The server program of an `engine:` reader (or its directory) is there
    /// but may not be run: a relative or empty engine directory, not a
    /// regular executable file, owned by another user, or writable by group
    /// or others.
    EngineServer {
        /// The program or directory, as resolved so far.
        path: PathBuf,
        /// What is wrong with it.
        why: String,
    },
    /// An `engine:` spec where a model must write text (the name model): the
    /// engines only transcribe images. Holds the spec.
    EngineNamer(String),
    /// The model directory of an `engine:` reader cannot be used.
    EngineModel {
        /// The directory, as written or as defaulted.
        path: PathBuf,
        /// What is wrong with it (a missing or unreadable file).
        why: String,
    },
    /// The engine settings contradict each other
    /// ([`engine::EngineOptions::check`]); holds what is wrong.
    EngineOptions(String),
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(spec) => write!(
                f,
                "unknown reader {spec:?} (use claude:<model>, openai:<base-url>#<model>, \
                 lmstudio:<model>, engine:paddle or engine:ovis)"
            ),
            Self::UnknownEngine(name) => write!(
                f,
                "unknown engine {name:?} (use engine:paddle or engine:ovis, \
                 optionally followed by #<model-dir>)"
            ),
            Self::EngineProgram(path) => write!(
                f,
                "the engine server {} does not exist: build it (see README.md) and put it \
                 beside scand, or name its directory with --engine-dir or engine_dir",
                path.display()
            ),
            Self::EngineNamer(spec) => write!(
                f,
                "{spec} cannot write document names: the local engines only transcribe \
                 images (use claude:<model>, lmstudio:<model> or openai:<base-url>#<model>)"
            ),
            Self::EngineServer { path, why } => write!(
                f,
                "the engine server {} may not be run: {why}",
                path.display()
            ),
            Self::EngineModel { path, why } => write!(
                f,
                "the model directory {} cannot be used: {why}",
                path.display()
            ),
            Self::EngineOptions(why) => write!(f, "{why}"),
            Self::MissingModel(_) => write!(f, "the reader names no model"),
            Self::NotHttp(_) => write!(
                f,
                "only plain http:// base URLs are supported (a local server)"
            ),
            Self::BadUrl(e) => write!(f, "{e}"),
            Self::Remote(host) => write!(
                f,
                "host {host:?} is not this machine, so page images would leave the Mac; \
                 add --allow-remote-readers to send them there"
            ),
            Self::Duplicate(first, second) => write!(
                f,
                "{second} is the same reader as {first}: listing it twice would count one reader's answer as two votes"
            ),
        }
    }
}

impl Error for SpecError {}

/// How a reader spec is turned into a reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecOptions {
    /// The deadline of one call (both backends).
    pub timeout: Duration,
    /// Whether an `openai:` host other than this machine is allowed.
    pub allow_remote: bool,
}

impl Default for SpecOptions {
    fn default() -> Self {
        Self {
            timeout: DEFAULT_TIMEOUT,
            allow_remote: false,
        }
    }
}

/// Which model service a spec names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Backend {
    /// The Claude Code CLI with this model.
    Claude {
        /// The model id.
        model: String,
    },
    /// An OpenAI-compatible server.
    OpenAi {
        /// Where it is.
        endpoint: Endpoint,
        /// The model id sent in the request.
        model: String,
        /// How the spec was written: `lmstudio` for `lmstudio:<model>`,
        /// `openai` otherwise. The report label follows it.
        written_as: Written,
    },
    /// A local model engine, run as a child process (`engine:<name>`).
    Engine(engine::EngineSpec),
}

/// How an OpenAI-compatible spec was written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Written {
    /// `lmstudio:<model>`.
    LmStudio,
    /// `openai:<base-url>#<model>`.
    OpenAi,
}

/// A reader spec, parsed and checked, not yet built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReaderSpec {
    /// The service and model.
    pub backend: Backend,
    /// What one call reads.
    pub scope: Scope,
    /// The deadline of one call.
    pub timeout: Duration,
}

impl ReaderSpec {
    /// The label used in reports: `claude:<model>`, `lmstudio:<model>`, or
    /// `openai:<base-url>#<model>`.
    #[must_use]
    pub fn label(&self) -> String {
        match &self.backend {
            Backend::Claude { model } => format!("claude:{model}"),
            Backend::OpenAi {
                model,
                written_as: Written::LmStudio,
                ..
            } => format!("lmstudio:{model}"),
            Backend::OpenAi {
                endpoint, model, ..
            } => format!("openai:{endpoint}#{model}"),
            Backend::Engine(engine) => engine.label(),
        }
    }

    /// What makes two specs the same reader: the backend, the server (host,
    /// port and path, with `localhost` equal to `127.0.0.1` and no port equal
    /// to port 80) and the model. `lmstudio:X` equals
    /// `openai:http://127.0.0.1:1234/v1#X`. An engine reader is its engine and
    /// the hash of its model files ([`engine::model_hash`]), so two spellings
    /// of one model directory are one reader. Scope and timeout do not count.
    #[must_use]
    pub fn identity(&self) -> String {
        match &self.backend {
            Backend::Claude { model } => format!("claude:{model}"),
            Backend::OpenAi {
                endpoint, model, ..
            } => format!("openai:{}#{model}", endpoint.identity()),
            Backend::Engine(engine) => engine.identity(),
        }
    }

    /// The OCR model family of the spec's model, if it is one that a local
    /// engine runs: `paddleocr` or `ovisocr` (from an OpenAI-compatible model
    /// id, compared without regard to case, as [`prompt_for`] does).
    #[must_use]
    pub fn family(&self) -> Option<&'static str> {
        match &self.backend {
            Backend::Claude { .. } => None,
            Backend::OpenAi { model, .. } => engine::model_family(model),
            Backend::Engine(engine) => Some(engine.kind.family()),
        }
    }

    /// The reader this spec describes. The Claude program is `claude`, or
    /// `$SCAND_CLAUDE_BIN`.
    #[must_use]
    pub fn build(&self) -> Box<dyn Reader> {
        match &self.backend {
            Backend::Claude { model } => {
                let program = program_from_env(std::env::var_os(CLAUDE_BIN_VAR));
                Box::new(
                    claude::ClaudeReader::new(model.clone(), program)
                        .with_scope(self.scope)
                        .with_timeout(self.timeout),
                )
            }
            Backend::OpenAi {
                endpoint, model, ..
            } => Box::new(
                openai::OpenAiReader::new(endpoint.clone(), model.clone())
                    .with_name(self.label())
                    .with_scope(self.scope)
                    .with_timeout(self.timeout),
            ),
            Backend::Engine(engine) => Box::new(
                engine
                    .reader()
                    .with_name(self.label())
                    .with_scope(self.scope)
                    .with_timeout(self.timeout),
            ),
        }
    }
}

/// The endpoint `lmstudio:<model>` talks to ([`LMSTUDIO_BASE_URL`]).
fn lmstudio_endpoint() -> Endpoint {
    Endpoint {
        host: "127.0.0.1".to_owned(),
        port: Some(1234),
        segments: vec!["v1".to_owned()],
    }
}

/// Build a reader from its spec (see the module docs).
///
/// A leading `page=` or `block=` sets the reader's [`Scope`]; without one the
/// scope is [`Scope::default_for_model`] of the model. The reader's label does
/// not change.
///
/// # Errors
/// [`SpecError`] for an unknown kind, a missing model, a base URL that is not
/// acceptable, or a host that is not this machine.
pub fn from_spec(spec: &str) -> Result<Box<dyn Reader>, SpecError> {
    from_spec_with(spec, &SpecOptions::default())
}

/// [`from_spec`] with other [`SpecOptions`].
///
/// # Errors
/// As [`parse_spec`].
pub fn from_spec_with(spec: &str, options: &SpecOptions) -> Result<Box<dyn Reader>, SpecError> {
    parse_spec(spec, options).map(|s| s.build())
}

/// Parse and check a spec without building the reader or connecting to
/// anything. See the module docs for the rules.
///
/// # Errors
/// [`SpecError::Unknown`] for an unknown kind or scope prefix,
/// [`SpecError::MissingModel`], [`SpecError::NotHttp`] and
/// [`SpecError::BadUrl`] for an `openai:` base URL the rules refuse, and
/// [`SpecError::Remote`] for a host other than this machine unless
/// [`SpecOptions::allow_remote`].
pub fn parse_spec(spec: &str, options: &SpecOptions) -> Result<ReaderSpec, SpecError> {
    parse_spec_with_engines(spec, options, &engine::EngineOptions::default())
}

/// [`parse_spec`] with the settings of the `engine:` readers: where their
/// server programs are and how far their input is scaled down.
///
/// `engine:<name>[#<model-dir>]` names a local model engine (`paddle` or
/// `ovis`) and the directory of its model (default:
/// [`engine::EngineKind::default_model_dir`]). Both the server program and
/// the model are checked here, so a missing one is a start-up error that
/// names its path.
///
/// # Errors
/// As [`parse_spec`], and [`SpecError::UnknownEngine`],
/// [`SpecError::EngineProgram`] and [`SpecError::EngineModel`] for an
/// `engine:` spec.
pub fn parse_spec_with_engines(
    spec: &str,
    options: &SpecOptions,
    engines: &engine::EngineOptions,
) -> Result<ReaderSpec, SpecError> {
    let (explicit, plain) = Scope::split_prefix(spec);
    if let Some(rest) = plain.strip_prefix("engine:") {
        let engine = engine::parse(rest, spec, engines)?;
        return Ok(ReaderSpec {
            scope: explicit.unwrap_or_else(|| engine.kind.scope()),
            backend: Backend::Engine(engine),
            timeout: options.timeout,
        });
    }
    let model_of = |rest: &str| {
        if rest.is_empty() {
            Err(SpecError::MissingModel(spec.to_owned()))
        } else {
            Ok(rest.to_owned())
        }
    };
    let (backend, model) = if let Some(model) = plain.strip_prefix("claude:") {
        let model = model_of(model)?;
        (
            Backend::Claude {
                model: model.clone(),
            },
            model,
        )
    } else if let Some(model) = plain.strip_prefix("lmstudio:") {
        let model = model_of(model)?;
        (
            Backend::OpenAi {
                endpoint: lmstudio_endpoint(),
                model: model.clone(),
                written_as: Written::LmStudio,
            },
            model,
        )
    } else if let Some(rest) = plain.strip_prefix("openai:") {
        // The first `#` ends the base URL; a model id may hold more of them.
        let (base, model) = rest
            .split_once('#')
            .ok_or_else(|| SpecError::MissingModel(spec.to_owned()))?;
        let model = model_of(model)?;
        let endpoint = Endpoint::parse(base).map_err(|e| match e {
            EndpointError::NotHttp => SpecError::NotHttp(spec.to_owned()),
            bad @ EndpointError::Bad(_) => SpecError::BadUrl(bad),
        })?;
        if !endpoint.is_loopback() && !options.allow_remote {
            return Err(SpecError::Remote(endpoint.host));
        }
        (
            Backend::OpenAi {
                endpoint,
                model: model.clone(),
                written_as: Written::OpenAi,
            },
            model,
        )
    } else {
        return Err(SpecError::Unknown(spec.to_owned()));
    };
    let scope = explicit.unwrap_or_else(|| Scope::default_for_model(&model));
    Ok(ReaderSpec {
        backend,
        scope,
        timeout: options.timeout,
    })
}

/// Check that no two specs are the same reader ([`ReaderSpec::identity`]).
///
/// An engine reader is also the same reader as any other reader of its model
/// family ([`ReaderSpec::family`]), such as `engine:ovis` and
/// `lmstudio:ovisocr2-mlx`: an LM Studio model id is a name that LM Studio
/// chose and cannot be traced to a model directory, so whether the two are
/// the same weights is not knowable, and the family decides. Two
/// OpenAI-compatible readers of one family are allowed.
///
/// # Errors
/// [`SpecError::Duplicate`] naming the first repeated pair.
pub fn distinct(specs: &[ReaderSpec]) -> Result<(), SpecError> {
    let is_engine = |s: &ReaderSpec| matches!(s.backend, Backend::Engine(_));
    for (i, later) in specs.iter().enumerate() {
        let identity = later.identity();
        let family = later.family();
        let same = |s: &&ReaderSpec| {
            s.identity() == identity
                || ((is_engine(s) || is_engine(later)) && family.is_some() && s.family() == family)
        };
        if let Some(first) = specs[..i].iter().find(same) {
            return Err(SpecError::Duplicate(first.label(), later.label()));
        }
    }
    Ok(())
}

/// The program for the Claude reader: `value` of [`CLAUDE_BIN_VAR`] if it is
/// set and not empty, else `claude`.
#[must_use]
pub fn program_from_env(value: Option<OsString>) -> OsString {
    value
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| OsString::from("claude"))
}

/// The text part of a request to `model`: the bare `OCR:` for a model whose
/// id contains `paddleocr`, the documented [`OVISOCR2_PROMPT`] for one that
/// contains `ovisocr`, the [`INSTRUCTION`] otherwise (ids compared without
/// regard to case).
#[must_use]
pub fn prompt_for(model: &str) -> &'static str {
    let model = model.to_ascii_lowercase();
    if model.contains("paddleocr") {
        PADDLEOCR_PROMPT
    } else if model.contains("ovisocr") {
        OVISOCR2_PROMPT
    } else {
        INSTRUCTION
    }
}

/// The one deadline of a call, started before the request body is built so
/// that serialising a large request (base64 of many images) counts against
/// the call's time like everything else.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Deadline {
    started: Instant,
    timeout: Duration,
}

impl Deadline {
    /// A deadline `timeout` from now.
    pub(crate) fn start(timeout: Duration) -> Self {
        Self {
            started: Instant::now(),
            timeout,
        }
    }

    /// The time left.
    ///
    /// # Errors
    /// [`ReadError::Timeout`] if none is left: the caller neither spawns nor
    /// sends.
    pub(crate) fn remaining(&self) -> Result<Duration, ReadError> {
        self.timeout
            .checked_sub(self.started.elapsed())
            .filter(|left| !left.is_zero())
            .ok_or(ReadError::Timeout(self.timeout))
    }

    /// The moment the deadline falls.
    pub(crate) fn at(&self) -> Instant {
        self.started + self.timeout
    }
}

/// The MIME type of an encoded image, from its first bytes: `image/png` for a
/// PNG, `image/jpeg` for anything else (the scanner's format).
#[must_use]
pub fn media_type(image: &[u8]) -> &'static str {
    if image.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else {
        "image/jpeg"
    }
}

#[cfg(test)]
mod tests;
