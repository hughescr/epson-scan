//! Session layer (`DESIGN.md` "ESC/I-2 session", "Document flow"): a blocking
//! ESC/I-2 session over any `Read + Write` transport.
//!
//! The session knows nothing about sockets. Production wraps a `TcpStream`
//! with read and write timeouts; tests use an in-memory scanner; the
//! transcript module records and replays byte streams. Framing and token
//! parsing are the codec's ([`super::frame`], [`super::token`]); this module
//! only decides the order of exchanges, which follows the working prototype
//! (`scan.ts`, `probe.ts`).
//!
//! # Exchanges
//!
//! * **Open.** Read the welcome frame (a read timeout here is tolerated, as in
//!   the prototype, and its type is not checked), send the lock frame and
//!   require [`ACK`] as the first byte of the reply, send `FS X` through a
//!   passthrough (expected reply length 1) and require [`ACK`].
//! * **Command without payload.** One passthrough carrying the 12-byte head,
//!   expected reply length 64.
//! * **Command with payload.** Two passthroughs: the head with expected reply
//!   length 0 (the scanner answers with an empty frame, which is read and
//!   dropped), then the payload with expected reply length 64.
//! * **Reply data.** If the reply head declares a data length, read it with a
//!   passthrough of empty payload whose expected reply length is that
//!   length, concatenating reply frames until the length is met.
//! * **Close.** `FIN `, then the unlock frame (which has no reply).
//!
//! # Errors close the session
//!
//! When an operation fails, the session sends `FIN ` and the unlock frame
//! itself, best effort, before returning the error: secondary errors are
//! ignored and the first one is kept. Afterwards every operation returns
//! [`SessionError::Closed`]. [`Session::close`] does the same cleanup
//! explicitly and reports its errors; dropping an open session also runs it
//! (best effort, no error reporting), but callers should not rely on `Drop`.
//!
//! # Memory
//!
//! One receive buffer is reused for every frame. Image data reaches the
//! [`ScanSink`] as borrowed slices of that buffer, so no side is ever held in
//! memory whole. Every length a peer declares is checked against
//! [`MAX_PAYLOAD_LEN`] before anything is allocated or read.
//!
//! # Timeouts
//!
//! The transport's read timeout bounds every wait. `IMG ` replies can be slow
//! (the prototype allows 60 s), so a production transport for a scan needs a
//! read timeout well above the 5 s the probe uses. The session does not bound
//! the number of idle polls: it relies on the scanner to end the job, report
//! an error, or stop answering.

use std::fmt;
use std::io::{self, Read, Write};
use std::ops::Range;
use std::time::Duration;

use super::frame::{
    ACK, Decoded, FS_X, FrameError, HEADER_LEN, MAX_PAYLOAD_LEN, decode_frame, encode_lock_frame,
    encode_passthrough_frame, encode_unlock_frame,
};
use super::token::{
    DeviceError, HEAD_LEN, ImgEvent, PageEnd, PageStart, ParaParams, Side, TokenError, build_para,
    encode_command_head, first_stat_error, parse_head, parse_img_reply, stat_errors,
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
/// Receive buffer size to start with, and the smallest read it makes room for.
const MIN_READ: usize = 64 * 1024;
/// Most consecutive empty frames tolerated while reading reply data.
const MAX_EMPTY_DATA_FRAMES: usize = 8;
/// Most bytes of a refused reply kept in [`SessionError::LockRefused`].
const MAX_REFUSAL_BYTES: usize = 16;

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
    /// The scanner reported a device error (before the scan, from `STAT`; or
    /// during it, in an `IMG ` reply). `completed` lists the sides that had
    /// completed (had a page end delivered to the sink), in order.
    Device {
        error: DeviceError,
        completed: Vec<Side>,
    },
    /// The scan was cancelled at the scanner (`atn` starting with `CAN`).
    /// `completed` is as for [`SessionError::Device`].
    Cancelled { completed: Vec<Side> },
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
            Self::Device { error, completed } => {
                let hint = if error.is_paper_empty() {
                    " (paper empty)"
                } else if error.is_paper_jam() {
                    " (paper jam)"
                } else {
                    ""
                };
                write!(
                    f,
                    "scanner error {}/{}{hint}; {} side(s) completed",
                    show_code(error.part),
                    show_code(error.reason),
                    completed.len()
                )
            }
            Self::Cancelled { completed } => write!(
                f,
                "scan cancelled at the scanner; {} side(s) completed",
                completed.len()
            ),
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
/// [`SessionError::Sink`]) after the session has closed itself.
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

/// The reusable receive buffer. Bytes `consumed..filled` are unread; the
/// frame just returned occupies the front until the next read drops it.
struct Rx {
    buf: Vec<u8>,
    filled: usize,
    consumed: usize,
}

impl Rx {
    fn new() -> Self {
        Rx {
            buf: vec![0; MIN_READ],
            filled: 0,
            consumed: 0,
        }
    }

    fn clear(&mut self) {
        self.filled = 0;
        self.consumed = 0;
    }
}

/// A command reply sitting in the receive buffer.
struct Head {
    /// The whole reply payload (head and token region).
    reply: Range<usize>,
    data_len: u32,
}

/// A command's reply as owned bytes.
pub(crate) struct Response {
    /// The token region after the 12-byte head.
    pub body: Vec<u8>,
    /// The data the head declared, read in full.
    pub data: Vec<u8>,
}

/// A blocking ESC/I-2 session. See the module documentation.
pub struct Session<T: Read + Write> {
    io: T,
    rx: Rx,
    /// The job lock is held.
    locked: bool,
    /// `FS X` was acknowledged: the scanner speaks ESC/I-2 and wants `FIN `.
    in_esci: bool,
    closed: bool,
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
    /// [`SessionError::LockRefused`] if the lock is not granted (nothing more
    /// is sent); [`SessionError::Protocol`] if `FS X` is not acknowledged (the
    /// lock is released); I/O and frame errors. On any error the session
    /// does not exist.
    pub fn open(io: T) -> Result<Self, SessionError> {
        let mut session = Session {
            io,
            rx: Rx::new(),
            locked: false,
            in_esci: false,
            closed: false,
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
            Ok(_) => {}
            // The prototype carries on without a welcome frame.
            Err(SessionError::Io(e))
                if matches!(
                    e.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ) && self.rx.filled == 0 => {}
            Err(e) => return Err(e),
        }

        self.send(&encode_lock_frame())?;
        let (_, reply) = self.next_frame()?;
        let reply = &self.rx.buf[reply];
        if reply.first() != Some(&ACK) {
            let kept = reply.len().min(MAX_REFUSAL_BYTES);
            return Err(SessionError::LockRefused {
                reply: reply[..kept].to_vec(),
            });
        }
        self.locked = true;

        self.send_passthrough(&FS_X, 1)?;
        let (_, reply) = self.next_frame()?;
        let reply = &self.rx.buf[reply];
        if reply.first() != Some(&ACK) {
            return Err(protocol(format!(
                "FS X was not acknowledged (reply {})",
                printable(reply)
            )));
        }
        self.in_esci = true;
        Ok(())
    }

    /// The raw data block of `STAT`.
    ///
    /// # Errors
    /// See [`SessionError`]; any error closes the session.
    pub fn stat_data(&mut self) -> Result<Vec<u8>, SessionError> {
        self.guarded(|s| Ok(s.command_inner("STAT", &[])?.data))
    }

    /// The device errors `STAT` reports: every `#ERR` token in its data
    /// block, via the codec. Empty means the scanner is ready.
    ///
    /// # Errors
    /// See [`SessionError`]; any error closes the session. Device errors are
    /// the return value, not an error.
    pub fn stat(&mut self) -> Result<Vec<DeviceError>, SessionError> {
        self.guarded(|s| {
            let data = s.command_inner("STAT", &[])?.data;
            stat_errors(&data)
                .collect::<Result<Vec<_>, _>>()
                .map_err(SessionError::from)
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
    /// Sequence, as the prototype does it: `STAT` (refuse to start on any
    /// device error: [`SessionError::Device`] with no completed sides);
    /// `PARA` built by the codec, whose reply is checked as the prototype
    /// does ([`SessionError::Protocol`] if rejected, and `TRDT` is not sent);
    /// `TRDT`; then `IMG ` polls until the job ends. The session is closed on
    /// error but not on success: call [`Session::close`] afterwards.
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
    ///    (if any) becomes the current side. The current side starts as
    ///    `A` and carries over from reply to reply, so a reply with no `typ`
    ///    keeps the previous side.
    /// 2. The tokens are then walked in wire order; each `typ` sets the
    ///    current side again from that point, so a `pst` or `pen` takes the
    ///    latest `typ` before it, and one with no `typ` before it takes the
    ///    reply's last `typ`.
    /// 3. The reply's image data goes to the current side after the walk:
    ///    the reply's last `typ`.
    ///
    /// Two further rules keep the sink's call order sane: `pen` is delivered
    /// after the data of the same reply (the last block of a page can arrive
    /// together with its `pen`), and `side_started` for a page that starts in
    /// a reply is delivered before that reply's data.
    ///
    /// # Job end
    ///
    /// The first `lft` of zero in a reply latches the end of the job; a later
    /// non-zero `lft` cannot undo it. The data of that reply is still
    /// delivered. A page still open when the job ends is a protocol error.
    ///
    /// # Failures
    ///
    /// `err` (device error) and `atn` starting with `CAN` (cancel) end the
    /// scan at once: the reply's data is not read. The error lists the sides
    /// that had completed, that is, whose page end had been delivered to the
    /// sink; a `pen` in the failing reply counts only if that reply has no
    /// data to read (otherwise its last block is missing).
    ///
    /// # Errors
    /// See [`SessionError`]; any error closes the session. A sink error is
    /// [`SessionError::Sink`]. Image data for a side with no open page, a page
    /// end with no start, a second start on an open side, and an `IMG ` data
    /// length over [`MAX_PAYLOAD_LEN`] are protocol errors.
    pub fn scan<S: ScanSink + ?Sized, I: FnMut()>(
        &mut self,
        params: &ParaParams,
        sink: &mut S,
        idle: I,
    ) -> Result<ScanSummary, SessionError> {
        self.guarded(|s| s.scan_inner(params, sink, idle))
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

    /// `FIN ` (if ESC/I-2 mode was entered), then unlock (if locked). Both
    /// are attempted whatever happens; the first error is returned.
    fn shutdown(&mut self) -> Result<(), SessionError> {
        self.closed = true;
        let mut first = None;
        if std::mem::take(&mut self.in_esci)
            && let Err(e) = self.fin()
        {
            first = Some(e);
        }
        if std::mem::take(&mut self.locked)
            && let Err(e) = self.send(&encode_unlock_frame())
        {
            first.get_or_insert(e);
        }
        first.map_or(Ok(()), Err)
    }

    /// The error-path cleanup: forget unread bytes (they belong to the
    /// failed exchange) and shut down, ignoring errors.
    fn shutdown_after_error(&mut self) {
        self.rx.clear();
        let _ = self.shutdown();
    }

    fn fin(&mut self) -> Result<(), SessionError> {
        let head = self.exchange_head("FIN ", &[])?;
        self.read_data(head.data_len, |_| Ok(()))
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
        self.io.write_all(bytes)?;
        self.io.flush()?;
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
        if rx.consumed > 0 {
            rx.buf.copy_within(rx.consumed..rx.filled, 0);
            rx.filled -= rx.consumed;
            rx.consumed = 0;
        }
        loop {
            let need = match decode_frame(&rx.buf[..rx.filled])? {
                Decoded::Frame(frame) => {
                    rx.consumed = frame.consumed;
                    return Ok((
                        frame.frame_type,
                        HEADER_LEN..HEADER_LEN + frame.payload.len(),
                    ));
                }
                Decoded::NeedMore(n) => n,
            };
            // The codec has already checked the declared size against the
            // budget, so `need` is bounded.
            let wanted = rx.filled + need;
            if rx.buf.len() < wanted {
                rx.buf.resize(wanted, 0);
            }
            match io.read(&mut rx.buf[rx.filled..]) {
                Ok(0) => {
                    let what = if rx.filled == 0 {
                        "scanner closed the connection".to_string()
                    } else {
                        format!(
                            "scanner closed the connection mid-frame ({} bytes in, {need} more needed)",
                            rx.filled
                        )
                    };
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, what).into());
                }
                Ok(n) => rx.filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e.into()),
            }
        }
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
            // The scanner's empty acknowledgement of the head.
            self.next_frame()?;
            self.send_passthrough(payload, REPLY_LEN)?;
        }
        let (_, reply) = self.next_frame()?;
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

    /// Check a declared data length against the budget.
    fn data_budget(declared: u32) -> Result<usize, SessionError> {
        match usize::try_from(declared) {
            Ok(n) if n <= MAX_PAYLOAD_LEN => Ok(n),
            _ => Err(protocol(format!(
                "scanner declared {declared} bytes of reply data, over the {MAX_PAYLOAD_LEN}-byte limit"
            ))),
        }
    }

    /// Read `declared` bytes of reply data with a passthrough of empty
    /// payload, handing each frame's bytes to `on_chunk` as it arrives.
    fn read_data(
        &mut self,
        declared: u32,
        mut on_chunk: impl FnMut(&[u8]) -> Result<(), SessionError>,
    ) -> Result<(), SessionError> {
        let total = Self::data_budget(declared)?;
        if total == 0 {
            return Ok(());
        }
        self.send_passthrough(&[], declared)?;
        let mut got = 0usize;
        let mut empty_run = 0usize;
        while got < total {
            let (_, range) = self.next_frame()?;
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

    fn command_inner(&mut self, name: &str, payload: &[u8]) -> Result<Response, SessionError> {
        let head = self.exchange_head(name, payload)?;
        let body = self.rx.buf[head.reply.start + HEAD_LEN..head.reply.end].to_vec();
        let mut data = Vec::with_capacity(Self::data_budget(head.data_len)?.min(MIN_READ * 16));
        self.read_data(head.data_len, |chunk| {
            data.extend_from_slice(chunk);
            Ok(())
        })?;
        Ok(Response { body, data })
    }

    // -- scan --------------------------------------------------------------

    fn scan_inner<S: ScanSink + ?Sized, I: FnMut()>(
        &mut self,
        params: &ParaParams,
        sink: &mut S,
        mut idle: I,
    ) -> Result<ScanSummary, SessionError> {
        let stat = self.command_inner("STAT", &[])?;
        if let Some(error) = first_stat_error(&stat.data)? {
            return Err(SessionError::Device {
                error,
                completed: Vec::new(),
            });
        }

        let para = build_para(params)?;
        let reply = self.command_inner("PARA", &para)?;
        if para_reply_rejected(&reply.body) || para_reply_rejected(&reply.data) {
            return Err(protocol(format!(
                "PARA rejected: {}",
                printable(&reply.body)
            )));
        }

        self.command_inner("TRDT", &[])?;

        let mut state = ScanState::default();
        loop {
            let head = self.exchange_head("IMG ", &[])?;
            // Budget first: nothing of a reply with an absurd length is acted on.
            Self::data_budget(head.data_len)?;
            let has_data = head.data_len > 0;
            let outcome = {
                let reply = &self.rx.buf[head.reply.clone()];
                state.apply_reply(reply, has_data, sink)?
            };
            if has_data {
                let side = state.current;
                if !state.open[side_index(side)] {
                    return Err(protocol(format!(
                        "image data for side {side:?} outside an open page"
                    )));
                }
                self.read_data(head.data_len, |chunk| {
                    sink.data(side, chunk).map_err(SessionError::Sink)
                })?;
            }
            state.deliver_ends(outcome.ends, sink)?;
            if outcome.done {
                break;
            }
            if !has_data {
                idle();
            }
        }
        if let Some(side) = [Side::A, Side::B]
            .into_iter()
            .find(|s| state.open[side_index(*s)])
        {
            return Err(protocol(format!(
                "the job ended with a page still open on side {side:?}"
            )));
        }
        Ok(ScanSummary {
            completed: state.completed,
        })
    }
}

fn side_index(side: Side) -> usize {
    match side {
        Side::A => 0,
        Side::B => 1,
    }
}

/// What a scan has seen so far.
struct ScanState {
    /// The side the latest `typ` named; `A` until one is seen (the
    /// prototype's initial value).
    current: Side,
    /// Per side: a `pst` has been delivered and its `pen` has not.
    open: [bool; 2],
    completed: Vec<Side>,
}

impl Default for ScanState {
    fn default() -> Self {
        ScanState {
            current: Side::A,
            open: [false; 2],
            completed: Vec::new(),
        }
    }
}

/// What the tokens of one `IMG ` reply asked for beyond what was already
/// delivered.
struct ReplyOutcome {
    /// An `lft` of zero was seen.
    done: bool,
    /// Page ends to deliver once the reply's data has been.
    ends: Vec<(Side, PageEnd)>,
}

impl ScanState {
    /// Walk the tokens of one `IMG ` reply (see [`Session::scan`] for the
    /// side rule): update the current side, deliver page starts, queue page
    /// ends, latch the end of the job, and turn errors and cancels into
    /// errors.
    fn apply_reply<S: ScanSink + ?Sized>(
        &mut self,
        reply: &[u8],
        has_data: bool,
        sink: &mut S,
    ) -> Result<ReplyOutcome, SessionError> {
        let img = parse_img_reply(reply)?;
        // First pass: the reply's last `typ` names the side for all of it.
        for event in img.events() {
            if let ImgEvent::Side(side) = event? {
                self.current = side;
            }
        }
        let mut outcome = ReplyOutcome {
            done: false,
            ends: Vec::new(),
        };
        // Second pass: in wire order, with `typ` taking effect where it stands.
        for event in img.events() {
            let event = event?;
            if event.is_cancel() {
                self.flush_ends_before_failure(&mut outcome, has_data, sink)?;
                return Err(SessionError::Cancelled {
                    completed: self.completed.clone(),
                });
            }
            match event {
                ImgEvent::Side(side) => self.current = side,
                ImgEvent::PageStart(page) => {
                    let side = self.current;
                    if self.open[side_index(side)] {
                        return Err(protocol(format!(
                            "page start on side {side:?} while its page is still open"
                        )));
                    }
                    self.open[side_index(side)] = true;
                    sink.side_started(side, page).map_err(SessionError::Sink)?;
                }
                ImgEvent::PageEnd(page) => {
                    let side = self.current;
                    if !self.open[side_index(side)] || outcome.ends.iter().any(|(s, _)| *s == side)
                    {
                        return Err(protocol(format!(
                            "page end on side {side:?} with no open page"
                        )));
                    }
                    outcome.ends.push((side, page));
                }
                ImgEvent::Error(error) => {
                    self.flush_ends_before_failure(&mut outcome, has_data, sink)?;
                    return Err(SessionError::Device {
                        error,
                        completed: self.completed.clone(),
                    });
                }
                // The first zero latches; nothing later can clear `done`.
                ImgEvent::SheetsLeft(0) => outcome.done = true,
                ImgEvent::SheetsLeft(_) | ImgEvent::Attention(_) => {}
            }
        }
        Ok(outcome)
    }

    /// Before failing on a reply: its page ends count as completed only if
    /// the reply has no data left to read.
    fn flush_ends_before_failure<S: ScanSink + ?Sized>(
        &mut self,
        outcome: &mut ReplyOutcome,
        has_data: bool,
        sink: &mut S,
    ) -> Result<(), SessionError> {
        if has_data {
            return Ok(());
        }
        self.deliver_ends(std::mem::take(&mut outcome.ends), sink)
    }

    fn deliver_ends<S: ScanSink + ?Sized>(
        &mut self,
        ends: Vec<(Side, PageEnd)>,
        sink: &mut S,
    ) -> Result<(), SessionError> {
        for (side, page) in ends {
            sink.side_ended(side, page).map_err(SessionError::Sink)?;
            self.open[side_index(side)] = false;
            self.completed.push(side);
        }
        Ok(())
    }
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
