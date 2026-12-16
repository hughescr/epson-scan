//! Session layer (`DESIGN.md` "ESC/I-2 session", "Document flow"): a blocking
//! ESC/I-2 session over any `Read + Write` transport.
//!
//! The session knows nothing about sockets. Production wraps a `TcpStream`
//! with read and write timeouts; tests use an in-memory scanner; the
//! transcript module records and replays byte streams. Framing and token
//! parsing are the codec's ([`super::frame`], [`super::token`]); this module
//! only decides the order of exchanges, which follows the working prototype
//! (`scan.ts`, `probe.ts`) and the capture of a real ES-C320W.
//!
//! The peer is untrusted input, and a scanner left locked blocks every other
//! client until it is power-cycled, so cleanup matters most (see below).
//!
//! # Exchanges
//!
//! Every scanner frame has a type, and the session checks it: a mismatch is a
//! [`SessionError::Protocol`] naming the type. (Bytes 4 to 6 of a scanner
//! header, `38 0c` on the real device where the client sends `00 0c`, are
//! ignored by the codec.)
//!
//! * **Open.** Read the welcome frame (type `0x8000`; a read timeout here is
//!   tolerated, as in the prototype), send the lock frame and require a
//!   `0xa100` reply with [`ACK`] as its first byte, send `FS X` through a
//!   passthrough (expected reply length 1) and require a `0xa000` reply
//!   starting with [`ACK`].
//! * **Command without payload.** One passthrough carrying the 12-byte head,
//!   expected reply length 64; the reply is a `0xa000` frame.
//! * **Command with payload.** Two passthroughs: the head with expected reply
//!   length 0 (the scanner answers with an empty `0xa000` frame, which must
//!   be empty, else the payload is not sent), then the payload with expected
//!   reply length 64.
//! * **Reply data.** If the reply head declares a data length, read it with a
//!   passthrough of empty payload whose expected reply length is that
//!   length, concatenating `0xa000` reply frames until the length is met.
//!   Control replies (`INFO`, `CAPA`, `RESA`, `STAT`, `PARA`, `TRDT`, `FIN `)
//!   may declare at most 64 KiB; image data up to [`MAX_PAYLOAD_LEN`].
//! * **Cancel.** When the scanner flags a cancel request in an `IMG ` reply
//!   (`atn CAN`: the user pressed Stop), the scan ends as
//!   [`SessionError::Cancelled`] and the client answers with `CAN ` (the same
//!   framing as any command, no payload) and reads its reply, before the
//!   close below. A `CAN ` the scanner refuses or does not answer is kept in
//!   [`ScanError::cancel_failure`]; it never keeps the session from closing.
//! * **Close.** `FIN `, then the unlock frame (which has no reply).
//!
//! # Errors close the session
//!
//! Once the lock request has been written, even partly, the scanner may hold
//! our lock and be in ESC/I-2 mode, whatever happened to the reply. So when an
//! operation fails (including the open itself), unless the scanner definitely
//! refused the lock (a well-formed lock reply whose first byte is not
//! [`ACK`]; nothing more is sent then), the session sends `FIN ` and then the
//! unlock frame, each attempted exactly once, even if `FS X` was refused or
//! lost and even if `FIN ` fails. Secondary errors are ignored and the first
//! one is kept. Afterwards every operation returns [`SessionError::Closed`].
//! [`Session::close`] does the same cleanup explicitly and reports its errors.
//!
//! Dropping an open session also runs the cleanup (best effort, no error
//! reporting), but callers should not rely on `Drop`: it is a backstop only.
//! Transports, sinks and idle callbacks must not panic; a panic unwinds past
//! the cleanup of the exchange in progress and nothing isolates it.
//!
//! # Memory
//!
//! One receive buffer is reused for every frame. Image data reaches the
//! [`ScanSink`] as borrowed slices of that buffer, so no side is ever held in
//! memory whole. Every length a peer declares is checked against
//! [`MAX_PAYLOAD_LEN`] (or the smaller control budget) before anything is
//! allocated or read. The buffer starts at 64 KiB, grows by exactly what the
//! frame in progress needs (never beyond [`MAX_PAYLOAD_LEN`] plus one frame
//! header), consumes frames with a cursor and moves the unread tail to the
//! front only when it needs the room.
//!
//! # Timeouts and limits
//!
//! The transport's read and write timeouts bound every wait. `IMG ` replies
//! can be slow (the prototype allows 60 s), so a production transport for a
//! scan needs a read timeout well above the 5 s the probe uses. There is no
//! overall wall-clock deadline in the session: a scan is bounded by the
//! transport timeouts and by [`ScanLimits`] (consecutive idle polls, sides
//! per job). `Interrupted` errors are retried a small fixed number of times
//! in a row, then reported.

use std::fmt;
use std::io::{self, Read, Write};
use std::ops::Range;
use std::time::{Duration, Instant};

use super::feed::{FeedMeter, FeedStats};
use super::frame::{
    ACK, Decoded, FS_X, FrameError, HEADER_LEN, MAX_PAYLOAD_LEN, TYPE_LOCK_REPLY,
    TYPE_PASSTHROUGH_REPLY, TYPE_WELCOME, decode_frame, encode_lock_frame,
    encode_passthrough_frame, encode_unlock_frame,
};
use super::token::{
    DeviceError, HEAD_LEN, ImgEvent, Item, PageEnd, PageStart, ParaParams, Side, Token, TokenError,
    Tokens, build_para, encode_command_head, parse_head, parse_img_reply, parse_reply,
};

/// How long the prototype waits before polling `IMG ` again when a reply
/// carried no data and the job is not done.
pub const IDLE_POLL: Duration = Duration::from_millis(50);

/// The production idle wait for [`Session::scan`]: sleep [`IDLE_POLL`].
pub fn sleep_idle() {
    std::thread::sleep(IDLE_POLL);
}

/// Expected reply length for a command's head or payload passthrough.
const REPLY_LEN: u32 = 64;
/// Receive buffer size to start with.
const MIN_READ: usize = 64 * 1024;
/// Most data a control reply (everything but `IMG `) may declare.
const CONTROL_DATA_LIMIT: usize = 64 * 1024;
/// Most consecutive empty frames tolerated while reading reply data.
const MAX_EMPTY_DATA_FRAMES: usize = 8;
/// Most bytes of a refused reply kept in [`SessionError::LockRefused`].
const MAX_REFUSAL_BYTES: usize = 16;
/// Most `Interrupted` errors in a row one read or write helper retries.
const MAX_INTERRUPTS: usize = 16;

/// Everything that can go wrong in a session.
#[derive(Debug)]
pub enum SessionError {
    /// The transport failed: a timeout, a closed connection (`UnexpectedEof`),
    /// or a write error.
    Io(io::Error),
    /// The [`ScanSink`] reported an error; the scan was aborted.
    Sink(io::Error),
    /// A frame is malformed or over the codec's size budget.
    Frame(FrameError),
    /// A command head or token region is malformed, or a reply names the
    /// wrong command.
    Token(TokenError),
    /// The scanner answered the lock request with something other than ACK.
    /// Holds the first bytes of the reply.
    LockRefused { reply: Vec<u8> },
    /// The scanner broke the protocol; the text says how.
    Protocol(String),
    /// The scanner reported a device error (before the scan, from `STAT` or
    /// the `TRDT` reply; or during it, in an `IMG ` reply).
    Device { error: DeviceError },
    /// The scan was cancelled at the scanner (`atn` starting with `CAN`).
    Cancelled,
    /// The scan stopped making progress: more than the limit's number of
    /// consecutive polls brought no data and no page event. `open` lists the
    /// sides with a page still open.
    Stalled { idle_polls: usize, open: Vec<Side> },
    /// The job started more pages than [`ScanLimits::max_sides`] allows.
    TooManySides { limit: usize },
    /// The session was already closed, by an earlier error or by `close`.
    Closed,
}

fn show_code(code: [u8; 4]) -> String {
    String::from_utf8_lossy(&code).trim_end().to_string()
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "scanner connection: {e}"),
            Self::Sink(e) => write!(f, "scan output: {e}"),
            Self::Frame(e) => write!(f, "scanner frame: {e}"),
            Self::Token(e) => write!(f, "scanner reply: {e}"),
            Self::LockRefused { reply } => {
                write!(f, "scanner refused the job lock (reply ")?;
                for b in reply {
                    write!(f, "{b:02x}")?;
                }
                write!(f, ")")
            }
            Self::Protocol(why) => write!(f, "scanner protocol violation: {why}"),
            Self::Device { error } => {
                let hint = if error.is_paper_empty() {
                    " (paper empty)"
                } else if error.is_paper_jam() {
                    " (paper jam)"
                } else {
                    ""
                };
                write!(
                    f,
                    "scanner error {}/{}{hint}",
                    show_code(error.part),
                    show_code(error.reason),
                )
            }
            Self::Cancelled => write!(f, "scan cancelled at the scanner"),
            Self::Stalled { idle_polls, open } => {
                write!(
                    f,
                    "scanner made no progress for {idle_polls} polls in a row"
                )?;
                if !open.is_empty() {
                    write!(f, " with a page still open on side {open:?}")?;
                }
                Ok(())
            }
            Self::TooManySides { limit } => {
                write!(f, "scan started more than {limit} pages; giving up")
            }
            Self::Closed => write!(f, "session is closed"),
        }
    }
}

impl std::error::Error for SessionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) | Self::Sink(e) => Some(e),
            Self::Frame(e) => Some(e),
            Self::Token(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for SessionError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<FrameError> for SessionError {
    fn from(e: FrameError) -> Self {
        Self::Frame(e)
    }
}

impl From<TokenError> for SessionError {
    fn from(e: TokenError) -> Self {
        Self::Token(e)
    }
}

fn protocol(why: impl Into<String>) -> SessionError {
    SessionError::Protocol(why.into())
}

/// Receives a scan as it arrives, so the caller can write each side to disk
/// without the session holding a document in memory.
///
/// For one page the calls come in this order: [`side_started`], zero or more
/// [`data`] calls, [`side_ended`]. Two sides can be open at once if the
/// scanner interleaves them. An error from any method aborts the scan (as
/// [`SessionError::Sink`]) after the session has closed itself; the session
/// may still deliver `side_ended` for pages that were already complete before
/// the failure, and ignores any error from those calls.
///
/// The session passes the scanner's image data through unexamined: the sink
/// must verify that each side's data starts with the JPEG marker `FF D8`.
///
/// The sink must not panic (see the module documentation).
///
/// [`side_started`]: ScanSink::side_started
/// [`data`]: ScanSink::data
/// [`side_ended`]: ScanSink::side_ended
pub trait ScanSink {
    /// A page starts on `side` (`pst`: width, padding, height estimate).
    ///
    /// # Errors
    /// Any I/O error aborts the scan.
    fn side_started(&mut self, side: Side, page: PageStart) -> io::Result<()>;

    /// Image data for the open page on `side`. The slice is only valid for
    /// the call; it is not copied by the session.
    ///
    /// # Errors
    /// Any I/O error aborts the scan.
    fn data(&mut self, side: Side, chunk: &[u8]) -> io::Result<()>;

    /// The page on `side` ended (`pen`: width, height). All its data has been
    /// delivered.
    ///
    /// # Errors
    /// Any I/O error aborts the scan.
    fn side_ended(&mut self, side: Side, page: PageEnd) -> io::Result<()>;
}

/// What a finished scan delivered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanSummary {
    /// The sides that completed, in order of their page ends (a duplex job of
    /// two sheets is `A, B, A, B`).
    pub completed: Vec<Side>,
}

/// Bounds on one scan, so a scanner that never finishes (or a peer that
/// feeds pages forever) cannot hold the session for ever.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanLimits {
    /// Most consecutive `IMG ` polls that bring no data and no page event
    /// (`pst` or `pen`) before the scan ends with [`SessionError::Stalled`].
    pub max_idle_polls: usize,
    /// Most pages (`pst`) one job may start before the scan ends with
    /// [`SessionError::TooManySides`].
    pub max_sides: usize,
}

impl Default for ScanLimits {
    /// 2400 idle polls (two minutes at [`IDLE_POLL`]) and 2000 sides.
    fn default() -> Self {
        ScanLimits {
            max_idle_polls: 2400,
            max_sides: 2000,
        }
    }
}

/// A failed [`Session::scan`]: what went wrong, and the sides that had
/// completed (had a page end delivered to the sink) before it, in order. Every
/// way a scan can end badly carries them, so the caller can keep what was
/// written.
#[derive(Debug)]
pub struct ScanError {
    pub error: SessionError,
    pub completed: Vec<Side>,
    /// For a scan that ended as [`SessionError::Cancelled`]: why the `CAN `
    /// the session sent in answer failed (an I/O error, a reply of the wrong
    /// shape, a device error in the reply), if it did. `None` when the
    /// scanner accepted it, and for every other end.
    pub cancel_failure: Option<SessionError>,
}

impl fmt::Display for ScanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}; {} side(s) completed",
            self.error,
            self.completed.len()
        )
    }
}

impl std::error::Error for ScanError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

impl From<SessionError> for ScanError {
    fn from(error: SessionError) -> Self {
        ScanError {
            error,
            completed: Vec::new(),
            cancel_failure: None,
        }
    }
}

/// The reusable receive buffer. Bytes `start..filled` are unread; `start` is
/// the cursor: a frame is consumed by moving it past the frame. The bytes of
/// the frame just returned stay valid until the next read.
struct Rx {
    buf: Vec<u8>,
    filled: usize,
    start: usize,
    /// How many times the unread bytes were moved to the front of the buffer.
    shifts: usize,
}

impl Rx {
    fn new() -> Self {
        Rx {
            buf: vec![0; MIN_READ],
            filled: 0,
            start: 0,
            shifts: 0,
        }
    }

    /// Unread bytes.
    fn pending(&self) -> usize {
        self.filled - self.start
    }

    fn clear(&mut self) {
        self.filled = 0;
        self.start = 0;
    }
}

/// A command reply sitting in the receive buffer.
struct Head {
    /// The whole reply payload (head and token region).
    reply: Range<usize>,
    data_len: u32,
}

/// A command's reply as owned bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Response {
    /// The token region after the 12-byte head (for the 64-byte replies seen
    /// so far, 52 bytes, mostly `#---` filler).
    pub body: Vec<u8>,
    /// The data the head declared, read in full.
    pub data: Vec<u8>,
}

/// The read-only commands [`Session::query`] can run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Query {
    Info,
    Capa,
    Resa,
    Stat,
}

impl Query {
    /// The command name as printed.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Query::Info => "INFO",
            Query::Capa => "CAPA",
            Query::Resa => "RESA",
            Query::Stat => "STAT",
        }
    }
}

/// Write all of `bytes` and flush, retrying `Interrupted` a bounded number of
/// times in a row.
fn write_frame<W: Write + ?Sized>(io: &mut W, mut bytes: &[u8]) -> io::Result<()> {
    let mut interrupts = 0;
    while !bytes.is_empty() {
        match io.write(bytes) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "the transport accepted no bytes of a frame",
                ));
            }
            Ok(n) => {
                bytes = &bytes[n..];
                interrupts = 0;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                interrupts += 1;
                if interrupts > MAX_INTERRUPTS {
                    return Err(e);
                }
            }
            Err(e) => return Err(e),
        }
    }
    interrupts = 0;
    loop {
        match io.flush() {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                interrupts += 1;
                if interrupts > MAX_INTERRUPTS {
                    return Err(e);
                }
            }
            Err(e) => return Err(e),
        }
    }
}

/// A blocking ESC/I-2 session. See the module documentation.
pub struct Session<T: Read + Write> {
    io: T,
    rx: Rx,
    /// The lock request has been written (even partly) and the scanner has
    /// not definitely refused it: the scanner may hold our lock and be in
    /// ESC/I-2 mode, so `FIN ` and unlock are due.
    cleanup_due: bool,
    closed: bool,
    /// What the last [`Session::scan`] measured about its feeding.
    feed: FeedStats,
}

impl<T: Read + Write> Drop for Session<T> {
    fn drop(&mut self) {
        if !self.closed {
            let _ = self.shutdown();
        }
    }
}

impl<T: Read + Write> Session<T> {
    /// Connect the protocol: read the welcome frame, take the job lock, enter
    /// ESC/I-2 mode.
    ///
    /// # Errors
    /// [`SessionError::LockRefused`] if the lock is definitely refused
    /// (nothing more is sent); [`SessionError::Protocol`] for a frame of the
    /// wrong type or an `FS X` that is not acknowledged; I/O and frame
    /// errors. On any error the session does not exist, and if the lock
    /// request had been written, `FIN ` and unlock have been attempted.
    pub fn open(io: T) -> Result<Self, SessionError> {
        let mut session = Session {
            io,
            rx: Rx::new(),
            cleanup_due: false,
            closed: false,
            feed: FeedStats::default(),
        };
        match session.handshake() {
            Ok(()) => Ok(session),
            Err(e) => {
                session.shutdown_after_error();
                Err(e)
            }
        }
    }

    fn handshake(&mut self) -> Result<(), SessionError> {
        match self.next_frame() {
            Ok((frame_type, _)) => {
                if frame_type != TYPE_WELCOME {
                    return Err(wrong_type(frame_type, TYPE_WELCOME, "the welcome frame"));
                }
            }
            // The prototype carries on without a welcome frame.
            Err(SessionError::Io(e))
                if matches!(
                    e.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ) && self.rx.pending() == 0 => {}
            Err(e) => return Err(e),
        }

        // From the first byte of the lock request on, the scanner may be
        // locked by us, whatever comes back.
        self.cleanup_due = true;
        self.send(&encode_lock_frame())?;
        let reply = self.next_frame_of(TYPE_LOCK_REPLY, "the lock reply")?;
        let reply = &self.rx.buf[reply];
        if reply.first() != Some(&ACK) {
            let kept = reply.len().min(MAX_REFUSAL_BYTES);
            let reply = reply[..kept].to_vec();
            // A well-formed refusal: we hold nothing, send nothing more.
            self.cleanup_due = false;
            return Err(SessionError::LockRefused { reply });
        }

        self.send_passthrough(&FS_X, 1)?;
        let reply = self.next_reply("the reply to FS X")?;
        let reply = &self.rx.buf[reply];
        if reply.first() != Some(&ACK) {
            return Err(protocol(format!(
                "FS X was not acknowledged (reply {})",
                printable(reply)
            )));
        }
        Ok(())
    }

    /// Run a read-only command and return both regions of its reply.
    ///
    /// # Errors
    /// See [`SessionError`]; any error closes the session.
    pub fn query(&mut self, query: Query) -> Result<Response, SessionError> {
        self.guarded(|s| s.command_inner(query.name(), &[]))
    }

    /// The raw data block of `STAT`.
    ///
    /// # Errors
    /// See [`SessionError`]; any error closes the session.
    pub fn stat_data(&mut self) -> Result<Vec<u8>, SessionError> {
        self.guarded(|s| Ok(s.command_inner("STAT", &[])?.data))
    }

    /// The device errors `STAT` reports: every `ERR` or `err` token in the
    /// token region of its 64-byte reply and in its data block, each distinct
    /// error once, region first. Empty means the scanner is ready.
    ///
    /// # Errors
    /// See [`SessionError`]; any error closes the session. Device errors are
    /// the return value, not an error.
    pub fn stat(&mut self) -> Result<Vec<DeviceError>, SessionError> {
        self.guarded(|s| {
            let reply = s.command_inner("STAT", &[])?;
            device_errors(&reply, true)
        })
    }

    /// The raw data block of `INFO`.
    ///
    /// # Errors
    /// See [`SessionError`]; any error closes the session.
    pub fn info(&mut self) -> Result<Vec<u8>, SessionError> {
        self.guarded(|s| Ok(s.command_inner("INFO", &[])?.data))
    }

    /// The raw data block of `CAPA`.
    ///
    /// # Errors
    /// See [`SessionError`]; any error closes the session.
    pub fn capa(&mut self) -> Result<Vec<u8>, SessionError> {
        self.guarded(|s| Ok(s.command_inner("CAPA", &[])?.data))
    }

    /// The raw data block of `RESA`.
    ///
    /// # Errors
    /// See [`SessionError`]; any error closes the session.
    pub fn resa(&mut self) -> Result<Vec<u8>, SessionError> {
        self.guarded(|s| Ok(s.command_inner("RESA", &[])?.data))
    }

    /// One command exchange with its reply and data as owned bytes.
    ///
    /// # Errors
    /// See [`SessionError`]; any error closes the session.
    #[cfg(test)]
    pub(crate) fn command(&mut self, name: &str, payload: &[u8]) -> Result<Response, SessionError> {
        self.guarded(|s| s.command_inner(name, payload))
    }

    /// Scan every sheet in the feeder and deliver it to `sink` as it arrives.
    ///
    /// Sequence, as the prototype does it: `STAT` (refuse to start on a
    /// device error in either region of its reply: [`SessionError::Device`]);
    /// `PARA` built by the codec, whose reply is checked as the prototype
    /// does, in both regions ([`SessionError::Protocol`] if rejected, and
    /// `TRDT` is not sent); `TRDT`, whose reply is checked for a device error
    /// and for the same rejection patterns; then `IMG ` polls until the job
    /// ends. The session is closed on error but not on success: call
    /// [`Session::close`] afterwards.
    ///
    /// `idle` is called when an `IMG ` reply has no data and the job is not
    /// done, before polling again; production passes [`sleep_idle`], tests
    /// pass a counter.
    ///
    /// # Side attribution
    ///
    /// The rule, from the prototype: **a `typ` token names the side for its
    /// whole `IMG ` reply, wherever it stands in the reply.**
    ///
    /// 1. Before a reply's tokens are acted on, the last `typ` in the reply
    ///    (up to the first tokenizer error, if there is one) becomes the
    ///    current side. This pass looks at `typ` tokens only and judges no
    ///    other token. The current side starts as `A` and carries over from
    ///    reply to reply, so a reply with no `typ` keeps the previous side.
    /// 2. The tokens are then walked in wire order; each `typ` sets the
    ///    current side again from that point, so a `pst` or `pen` takes the
    ///    latest `typ` before it, and one with no `typ` before it takes the
    ///    reply's last `typ`.
    /// 3. The reply's image data goes to the side of rule 1.
    ///
    /// Two further rules keep the sink's call order sane: `pen` is delivered
    /// after the data of the same reply (the last block of a page can arrive
    /// together with its `pen`), and `side_started` for a page that starts in
    /// a reply is delivered before that reply's data.
    ///
    /// # Same-side rollover
    ///
    /// A `pen` followed by a `pst` for the same side in one reply ends the
    /// page and starts the next (a multi-sheet job). The end is delivered at
    /// the `pst`, before the new page starts. **Assumption awaiting a real
    /// capture:** if such a reply also declares data, the data belongs to the
    /// newly started page.
    ///
    /// # Job end
    ///
    /// The first `lft` of zero in a reply latches that no sheets are left; a
    /// later non-zero `lft` cannot undo it. The job is done when that has
    /// been seen and no side has an open page. An `lft` of zero with a page
    /// still open is not an error: polling goes on until the page ends (or
    /// [`ScanLimits::max_idle_polls`] runs out, which then says a page is
    /// open).
    ///
    /// # Failures
    ///
    /// `err` (device error) and `atn` starting with `CAN` (cancel) end the
    /// scan at once: the reply's data is not read. A cancel is answered with
    /// `CAN ` (and its reply read) before `FIN ` and unlock; see
    /// [`ScanError::cancel_failure`]. Whatever ends the scan
    /// (those, a later token problem, a failed data read, a sink error), the
    /// page ends already seen in that reply are delivered and counted as
    /// completed for every side that owes no further data in it; only the
    /// side the reply's data was for, when the data was not delivered, is
    /// withheld. A sink error while delivering those ends is dropped: the
    /// error that ended the scan wins.
    ///
    /// # Errors
    /// [`ScanError`]: a [`SessionError`] (any error closes the session) and
    /// the sides that had completed (had a page end delivered to the sink),
    /// in order. A sink error is [`SessionError::Sink`]. Image data for a
    /// side with no open page, a page end with no open page, a second start
    /// on an open side without a page end between, and an `IMG ` data length
    /// over [`MAX_PAYLOAD_LEN`] are protocol errors.
    pub fn scan<S: ScanSink + ?Sized, I: FnMut()>(
        &mut self,
        params: &ParaParams,
        limits: ScanLimits,
        sink: &mut S,
        idle: I,
    ) -> Result<ScanSummary, ScanError> {
        if self.closed {
            return Err(SessionError::Closed.into());
        }
        let mut state = ScanState::default();
        let mut meter = FeedMeter::new(sink);
        let ran = self.scan_inner(params, limits, &mut meter, idle, &mut state);
        self.feed = meter.finish();
        match ran {
            Ok(()) => Ok(ScanSummary {
                completed: state.completed,
            }),
            Err(error) => {
                // The scanner asked for the cancel: answer it before the
                // session ends. Nothing about the answer can stop the end.
                let cancel_failure = if matches!(error, SessionError::Cancelled) {
                    self.answer_cancel().err()
                } else {
                    None
                };
                self.shutdown_after_error();
                Err(ScanError {
                    error,
                    completed: state.completed,
                    cancel_failure,
                })
            }
        }
    }

    /// Where the time went in the last [`Session::scan`], whether it ended
    /// well or not (see [`super::feed`]); empty before one.
    #[must_use]
    pub fn feed_stats(&self) -> &FeedStats {
        &self.feed
    }

    /// Finish the session: `FIN `, then unlock. Both are always attempted;
    /// the first error is returned. A no-op returning `Ok` if an earlier
    /// error already closed the session.
    ///
    /// # Errors
    /// See [`SessionError`].
    pub fn close(mut self) -> Result<(), SessionError> {
        if self.closed {
            return Ok(());
        }
        self.shutdown()
    }

    // -- cleanup -----------------------------------------------------------

    /// `FIN `, then unlock, each once, if the lock may be held (see
    /// [`Session`]'s `cleanup_due`). Both are attempted whatever happens; the
    /// first error is returned.
    fn shutdown(&mut self) -> Result<(), SessionError> {
        self.closed = true;
        if !std::mem::take(&mut self.cleanup_due) {
            return Ok(());
        }
        let fin = self.fin();
        let unlock = self.send(&encode_unlock_frame());
        fin.and(unlock)
    }

    /// The error-path cleanup: forget unread bytes (they belong to the
    /// failed exchange) and shut down, ignoring errors.
    fn shutdown_after_error(&mut self) {
        self.rx.clear();
        let _ = self.shutdown();
    }

    /// `CAN `, the client's answer to the scanner's cancel request, and its
    /// reply, checked for a device error. Unread bytes of the failed `IMG `
    /// exchange are forgotten first. The session stays open whatever the
    /// result: the caller goes on to `FIN ` and unlock.
    fn answer_cancel(&mut self) -> Result<(), SessionError> {
        self.rx.clear();
        let reply = self.command_inner("CAN ", &[])?;
        match device_errors(&reply, false)?.first() {
            Some(&error) => Err(SessionError::Device { error }),
            None => Ok(()),
        }
    }

    fn fin(&mut self) -> Result<(), SessionError> {
        let head = self.exchange_head("FIN ", &[])?;
        self.read_data(head.data_len, CONTROL_DATA_LIMIT, |_| Ok(()))
    }

    /// Run `op` unless the session is closed; close the session if it fails.
    fn guarded<R>(
        &mut self,
        op: impl FnOnce(&mut Self) -> Result<R, SessionError>,
    ) -> Result<R, SessionError> {
        if self.closed {
            return Err(SessionError::Closed);
        }
        let result = op(self);
        if result.is_err() {
            self.shutdown_after_error();
        }
        result
    }

    // -- frames ------------------------------------------------------------

    fn send(&mut self, bytes: &[u8]) -> Result<(), SessionError> {
        write_frame(&mut self.io, bytes)?;
        Ok(())
    }

    fn send_passthrough(&mut self, payload: &[u8], reply_len: u32) -> Result<(), SessionError> {
        let frame = encode_passthrough_frame(payload, reply_len)?;
        self.send(&frame)
    }

    /// Read one whole frame into the receive buffer. Returns its type and
    /// the range of its payload; the bytes stay valid until the next call.
    fn next_frame(&mut self) -> Result<(u16, Range<usize>), SessionError> {
        let Self { io, rx, .. } = self;
        if rx.start == rx.filled {
            rx.clear();
        }
        let mut interrupts = 0;
        loop {
            let need = match decode_frame(&rx.buf[rx.start..rx.filled])? {
                Decoded::Frame(frame) => {
                    let from = rx.start + HEADER_LEN;
                    let range = from..from + frame.payload.len();
                    rx.start += frame.consumed;
                    return Ok((frame.frame_type, range));
                }
                Decoded::NeedMore(n) => n,
            };
            // The codec has already checked the declared size against the
            // budget, so `need` is bounded, and the unread bytes are the
            // front of one frame of at most a header plus MAX_PAYLOAD_LEN.
            let unread = rx.pending();
            if rx.filled + need > rx.buf.len() {
                if rx.start > 0 {
                    rx.buf.copy_within(rx.start..rx.filled, 0);
                    rx.filled = unread;
                    rx.start = 0;
                    rx.shifts += 1;
                }
                let wanted = unread + need;
                if rx.buf.len() < wanted {
                    rx.buf.reserve_exact(wanted - rx.buf.len());
                    rx.buf.resize(wanted, 0);
                }
            }
            match io.read(&mut rx.buf[rx.filled..]) {
                Ok(0) => {
                    let what = if unread == 0 {
                        "scanner closed the connection".to_string()
                    } else {
                        format!(
                            "scanner closed the connection mid-frame ({unread} bytes in, {need} more needed)"
                        )
                    };
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, what).into());
                }
                Ok(n) => {
                    rx.filled += n;
                    interrupts = 0;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                    interrupts += 1;
                    if interrupts > MAX_INTERRUPTS {
                        return Err(e.into());
                    }
                }
                Err(e) => return Err(e.into()),
            }
        }
    }

    /// As [`Session::next_frame`], requiring frame type `want`; `what` names
    /// the frame in the error.
    fn next_frame_of(&mut self, want: u16, what: &str) -> Result<Range<usize>, SessionError> {
        let (got, range) = self.next_frame()?;
        if got == want {
            Ok(range)
        } else {
            Err(wrong_type(got, want, what))
        }
    }

    /// The next frame, which must be a passthrough reply (type `0xa000`).
    fn next_reply(&mut self, what: &str) -> Result<Range<usize>, SessionError> {
        self.next_frame_of(TYPE_PASSTHROUGH_REPLY, what)
    }

    // -- commands ----------------------------------------------------------

    /// Send a command and read its reply frame (not its data).
    fn exchange_head(&mut self, name: &str, payload: &[u8]) -> Result<Head, SessionError> {
        let len = u32::try_from(payload.len())
            .map_err(|_| TokenError::LengthOutOfRange { len: u32::MAX })?;
        let head = encode_command_head(name, len)?;
        if payload.is_empty() {
            self.send_passthrough(&head, REPLY_LEN)?;
        } else {
            self.send_passthrough(&head, 0)?;
            // The scanner's empty acknowledgement of the head; anything else
            // means the exchange is not what we think, so the payload stays
            // unsent.
            let ack = self.next_reply("the acknowledgement of a command head")?;
            if !ack.is_empty() {
                return Err(protocol(format!(
                    "the scanner answered the {} head with {} bytes instead of an empty acknowledgement",
                    name.trim_end(),
                    ack.len()
                )));
            }
            self.send_passthrough(payload, REPLY_LEN)?;
        }
        let reply = self.next_reply("a command reply")?;
        let parsed = parse_head(&self.rx.buf[reply.clone()])?;
        let expected = [head[0], head[1], head[2], head[3]];
        if parsed.name != expected {
            return Err(TokenError::UnexpectedReply {
                expected,
                found: parsed.name,
            }
            .into());
        }
        Ok(Head {
            reply,
            data_len: parsed.data_len,
        })
    }

    /// Check a declared data length against a budget.
    fn data_budget(declared: u32, limit: usize) -> Result<usize, SessionError> {
        match usize::try_from(declared) {
            Ok(n) if n <= limit => Ok(n),
            _ => Err(protocol(format!(
                "scanner declared {declared} bytes of reply data, over the {limit}-byte limit"
            ))),
        }
    }

    /// Read `declared` bytes of reply data (at most `limit`) with a
    /// passthrough of empty payload, handing each frame's bytes to `on_chunk`
    /// as it arrives.
    fn read_data(
        &mut self,
        declared: u32,
        limit: usize,
        mut on_chunk: impl FnMut(&[u8]) -> Result<(), SessionError>,
    ) -> Result<(), SessionError> {
        let total = Self::data_budget(declared, limit)?;
        if total == 0 {
            return Ok(());
        }
        self.send_passthrough(&[], declared)?;
        let mut got = 0usize;
        let mut empty_run = 0usize;
        while got < total {
            let range = self.next_reply("a data frame")?;
            let n = range.len();
            if n == 0 {
                empty_run += 1;
                if empty_run > MAX_EMPTY_DATA_FRAMES {
                    return Err(protocol(format!(
                        "{empty_run} empty frames in a row while reading {total} bytes of data"
                    )));
                }
                continue;
            }
            empty_run = 0;
            if n > total - got {
                return Err(protocol(format!(
                    "scanner sent {} bytes of data but declared {total}",
                    got + n
                )));
            }
            on_chunk(&self.rx.buf[range])?;
            got += n;
        }
        Ok(())
    }

    /// A control command: its reply (data within the control budget) as
    /// owned bytes.
    fn command_inner(&mut self, name: &str, payload: &[u8]) -> Result<Response, SessionError> {
        let head = self.exchange_head(name, payload)?;
        let body = self.rx.buf[head.reply.start + HEAD_LEN..head.reply.end].to_vec();
        let total = Self::data_budget(head.data_len, CONTROL_DATA_LIMIT)?;
        let mut data = Vec::with_capacity(total);
        self.read_data(head.data_len, CONTROL_DATA_LIMIT, |chunk| {
            data.extend_from_slice(chunk);
            Ok(())
        })?;
        Ok(Response { body, data })
    }

    // -- scan --------------------------------------------------------------

    fn scan_inner<S: ScanSink + ?Sized, I: FnMut()>(
        &mut self,
        params: &ParaParams,
        limits: ScanLimits,
        sink: &mut FeedMeter<'_, S>,
        mut idle: I,
        state: &mut ScanState,
    ) -> Result<(), SessionError> {
        let stat = self.command_inner("STAT", &[])?;
        if let Some(&error) = device_errors(&stat, true)?.first() {
            return Err(SessionError::Device { error });
        }

        let para = build_para(params)?;
        let reply = self.command_inner("PARA", &para)?;
        if let Some((region, bytes)) = rejected_region(&reply) {
            return Err(protocol(format!(
                "PARA rejected: {region}: {}",
                printable(bytes)
            )));
        }

        let reply = self.command_inner("TRDT", &[])?;
        // The shape of the TRDT reply is not known from a capture: a device
        // error is recognised wherever the tokenizer gets to, and the
        // rejection patterns catch the rest.
        if let Some(&error) = device_errors(&reply, false)?.first() {
            return Err(SessionError::Device { error });
        }
        if let Some((region, bytes)) = rejected_region(&reply) {
            return Err(protocol(format!(
                "TRDT rejected: {region}: {}",
                printable(bytes)
            )));
        }

        let mut idle_run = 0usize;
        loop {
            let progress = self.poll_img(state, limits, sink)?;
            if state.lft_zero && !state.any_open() {
                return Ok(());
            }
            if progress.data || progress.page_event {
                idle_run = 0;
            } else {
                idle_run += 1;
                if idle_run > limits.max_idle_polls {
                    return Err(SessionError::Stalled {
                        idle_polls: limits.max_idle_polls,
                        open: state.open_sides(),
                    });
                }
            }
            if !progress.data {
                let began = Instant::now();
                idle();
                sink.idled(began.elapsed());
            }
        }
    }

    /// One `IMG ` poll: act on the reply's tokens, then read and deliver its
    /// data, then deliver its page ends.
    fn poll_img<S: ScanSink + ?Sized>(
        &mut self,
        state: &mut ScanState,
        limits: ScanLimits,
        sink: &mut FeedMeter<'_, S>,
    ) -> Result<Progress, SessionError> {
        let began = sink.poll_began();
        let head = self.exchange_head("IMG ", &[])?;
        // Budget first: nothing of a reply with an absurd length is acted on.
        Self::data_budget(head.data_len, MAX_PAYLOAD_LEN)?;
        let has_data = head.data_len > 0;
        sink.head_read(began, has_data);
        let reply = &self.rx.buf[head.reply.clone()];
        let data_side = reply_side(reply, state.current)?;
        // The side whose data was not delivered cannot have its page end
        // delivered either.
        let withheld = has_data.then_some(data_side);

        let mut pending = Vec::new();
        let mut page_event = false;
        if let Err(e) = state.walk(
            reply,
            data_side,
            limits,
            sink,
            &mut pending,
            &mut page_event,
        ) {
            state.flush_on_failure(&mut pending, withheld, sink);
            return Err(e);
        }

        if has_data {
            if !state.open[side_index(data_side)] {
                state.flush_on_failure(&mut pending, withheld, sink);
                return Err(protocol(format!(
                    "image data for side {data_side:?} outside an open page"
                )));
            }
            let (reading, stored) = (Instant::now(), sink.storing());
            let read = self.read_data(head.data_len, MAX_PAYLOAD_LEN, |chunk| {
                sink.data(data_side, chunk).map_err(SessionError::Sink)
            });
            sink.data_read(reading, stored);
            if let Err(e) = read {
                state.flush_on_failure(&mut pending, withheld, sink);
                return Err(e);
            }
        }
        state.deliver_ends(pending, sink)?;
        Ok(Progress {
            data: has_data,
            page_event,
        })
    }
}

/// What one `IMG ` poll brought.
struct Progress {
    /// The reply carried image data.
    data: bool,
    /// The reply carried a `pst` or `pen`.
    page_event: bool,
}

fn wrong_type(got: u16, want: u16, what: &str) -> SessionError {
    protocol(format!(
        "{what} has frame type {got:#06x}, expected {want:#06x}"
    ))
}

fn side_index(side: Side) -> usize {
    match side {
        Side::A => 0,
        Side::B => 1,
    }
}

/// The side an `IMG ` reply's data belongs to: its last `typ` up to the first
/// tokenizer error, else `default`. Looks at `typ` tokens only; a `typ` of
/// the wrong shape is skipped here and reported, at its position, by the walk.
fn reply_side(reply: &[u8], default: Side) -> Result<Side, SessionError> {
    let reply = parse_reply(reply)?;
    let mut side = default;
    for token in reply.tokens() {
        let Ok(token) = token else { break };
        if token.name == *b"typ"
            && let Some(Ok(Item::Code([_, _, _, last]))) = token.value.items().next()
        {
            match last {
                b'A' => side = Side::A,
                b'B' => side = Side::B,
                _ => {}
            }
        }
    }
    Ok(side)
}

/// What a scan has seen so far.
struct ScanState {
    /// The side the latest `typ` named; `A` until one is seen (the
    /// prototype's initial value).
    current: Side,
    /// Per side: a `pst` has been delivered and its page end has not.
    open: [bool; 2],
    completed: Vec<Side>,
    /// Pages started so far.
    started: usize,
    /// An `lft` of zero has been seen.
    lft_zero: bool,
}

impl Default for ScanState {
    fn default() -> Self {
        ScanState {
            current: Side::A,
            open: [false; 2],
            completed: Vec::new(),
            started: 0,
            lft_zero: false,
        }
    }
}

impl ScanState {
    fn any_open(&self) -> bool {
        self.open.iter().any(|&o| o)
    }

    fn open_sides(&self) -> Vec<Side> {
        [Side::A, Side::B]
            .into_iter()
            .filter(|&s| self.open[side_index(s)])
            .collect()
    }

    /// Walk the tokens of one `IMG ` reply in wire order (see
    /// [`Session::scan`] for the side rule): update the current side, deliver
    /// page starts, queue page ends in `pending`, latch the end of the job,
    /// and turn the first problem into an error at its position.
    fn walk<S: ScanSink + ?Sized>(
        &mut self,
        reply: &[u8],
        data_side: Side,
        limits: ScanLimits,
        sink: &mut S,
        pending: &mut Vec<(Side, PageEnd)>,
        page_event: &mut bool,
    ) -> Result<(), SessionError> {
        let img = parse_img_reply(reply)?;
        self.current = data_side;
        for event in img.events() {
            let event = event?;
            if event.is_cancel() {
                return Err(SessionError::Cancelled);
            }
            match event {
                ImgEvent::Side(side) => self.current = side,
                ImgEvent::PageStart(page) => {
                    let side = self.current;
                    *page_event = true;
                    if let Some(at) = pending.iter().position(|(s, _)| *s == side) {
                        // Rollover: the page ends where the next one starts.
                        let (_, end) = pending.remove(at);
                        self.end_page(side, end, sink)?;
                    } else if self.open[side_index(side)] {
                        return Err(protocol(format!(
                            "page start on side {side:?} while its page is still open"
                        )));
                    }
                    if self.started >= limits.max_sides {
                        return Err(SessionError::TooManySides {
                            limit: limits.max_sides,
                        });
                    }
                    self.started += 1;
                    self.open[side_index(side)] = true;
                    sink.side_started(side, page).map_err(SessionError::Sink)?;
                }
                ImgEvent::PageEnd(page) => {
                    let side = self.current;
                    *page_event = true;
                    if !self.open[side_index(side)] || pending.iter().any(|(s, _)| *s == side) {
                        return Err(protocol(format!(
                            "page end on side {side:?} with no open page"
                        )));
                    }
                    pending.push((side, page));
                }
                ImgEvent::Error(error) => return Err(SessionError::Device { error }),
                // The first zero latches; nothing later clears it.
                ImgEvent::SheetsLeft(0) => self.lft_zero = true,
                ImgEvent::SheetsLeft(_) | ImgEvent::Attention(_) => {}
            }
        }
        Ok(())
    }

    /// Deliver a page end; only a delivered end completes the page.
    fn end_page<S: ScanSink + ?Sized>(
        &mut self,
        side: Side,
        page: PageEnd,
        sink: &mut S,
    ) -> Result<(), SessionError> {
        sink.side_ended(side, page).map_err(SessionError::Sink)?;
        self.open[side_index(side)] = false;
        self.completed.push(side);
        Ok(())
    }

    /// The reply went well: deliver its queued page ends in order.
    fn deliver_ends<S: ScanSink + ?Sized>(
        &mut self,
        ends: Vec<(Side, PageEnd)>,
        sink: &mut S,
    ) -> Result<(), SessionError> {
        for (side, page) in ends {
            self.end_page(side, page, sink)?;
        }
        Ok(())
    }

    /// The reply failed: deliver the queued page ends of every side that owes
    /// no further data in it (all of them, or all but `withheld`). Best
    /// effort: the first sink error stops the delivery and is dropped, so the
    /// error that ended the scan stays the one reported.
    fn flush_on_failure<S: ScanSink + ?Sized>(
        &mut self,
        pending: &mut Vec<(Side, PageEnd)>,
        withheld: Option<Side>,
        sink: &mut S,
    ) {
        for (side, page) in std::mem::take(pending) {
            if Some(side) == withheld {
                continue;
            }
            if self.end_page(side, page, sink).is_err() {
                break;
            }
        }
    }
}

/// The device error a token reports: the first two items of its value must
/// both be codes (part, reason).
fn device_error(token: &Token<'_>) -> Result<DeviceError, TokenError> {
    let mut codes = [[0u8; 4]; 2];
    let mut items = token.value.items();
    for slot in &mut codes {
        match items.next() {
            Some(Ok(Item::Code(code))) => *slot = code,
            Some(Err(e)) => return Err(e),
            _ => return Err(TokenError::BadValue { token: token.name }),
        }
    }
    let [part, reason] = codes;
    Ok(DeviceError { part, reason })
}

/// Every distinct device error (`ERR` or `err` token) in the token region
/// and then the data block of a reply.
///
/// `strict` makes a tokenizing error or a malformed error token a
/// [`TokenError`]; otherwise the walk of a region just stops at a tokenizing
/// error and skips a malformed error token.
fn device_errors(reply: &Response, strict: bool) -> Result<Vec<DeviceError>, SessionError> {
    let mut found: Vec<DeviceError> = Vec::new();
    for region in [&reply.body, &reply.data] {
        for token in Tokens::new(region) {
            let token = match token {
                Ok(token) => token,
                Err(e) if strict => return Err(e.into()),
                Err(_) => break,
            };
            if !matches!(&token.name, b"ERR" | b"err") {
                continue;
            }
            match device_error(&token) {
                Ok(error) => {
                    if !found.contains(&error) {
                        found.push(error);
                    }
                }
                Err(e) if strict => return Err(e.into()),
                Err(_) => {}
            }
        }
    }
    Ok(found)
}

/// Printable ASCII of `bytes`, other bytes as `.`, trailing dots trimmed.
fn printable(bytes: &[u8]) -> String {
    let s: String = bytes
        .iter()
        .map(|&b| {
            if (0x20..=0x7e).contains(&b) {
                char::from(b)
            } else {
                '.'
            }
        })
        .collect();
    s.trim_end_matches('.').to_string()
}

fn contains_ci(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

/// The region of a `PARA` or `TRDT` reply the prototype's check rejects, if
/// any: its name and its bytes. The token region is checked first, then the
/// data block.
fn rejected_region(reply: &Response) -> Option<(&'static str, &[u8])> {
    if para_reply_rejected(&reply.body) {
        Some(("reply token region", &reply.body))
    } else if para_reply_rejected(&reply.data) {
        Some(("data block", &reply.data))
    } else {
        None
    }
}

/// The prototype's check of a `PARA` reply, byte for byte in effect:
/// `/#par(?!OK)|#err|FAIL/i.test(reply) && !/#parOK/.test(reply)`. A reply
/// holding an exact `#parOK` is accepted whatever else it holds; otherwise it
/// is rejected if it holds `#err` or `FAIL` in any case, or `#par` (any case)
/// not followed by `OK` (any case). An empty reply, or one of only filler, is
/// accepted.
pub(crate) fn para_reply_rejected(reply: &[u8]) -> bool {
    if reply.windows(6).any(|w| w == b"#parOK") {
        return false;
    }
    contains_ci(reply, b"#err")
        || contains_ci(reply, b"FAIL")
        || reply.windows(4).enumerate().any(|(i, w)| {
            w.eq_ignore_ascii_case(b"#par")
                && !reply
                    .get(i + 4..i + 6)
                    .is_some_and(|ok| ok.eq_ignore_ascii_case(b"OK"))
        })
}

#[cfg(test)]
mod tests;
