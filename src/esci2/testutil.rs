//! Test support shared by the session, transcript and probe tests: byte
//! builders on top of the codec encoders, and an in-memory scripted scanner.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::rc::Rc;

use super::fixtures::{FIN_HEAD, INFO_DATA, INFO_HEAD, STAT_DATA, STAT_HEAD};
use super::frame::{
    ACK, Decoded, TYPE_LOCK_REPLY, TYPE_PASSTHROUGH_REPLY, TYPE_WELCOME, decode_frame,
    encode_header,
};
use super::token::{Side, encode_command_head};

/// Parse spaced or unspaced hex written by hand in a test.
pub(crate) fn hex(s: &str) -> Vec<u8> {
    let digits: Vec<u8> = s
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .map(|b| u8::try_from(char::from(b).to_digit(16).expect("hex digit")).unwrap())
        .collect();
    assert!(digits.len().is_multiple_of(2), "odd number of hex digits");
    digits.chunks(2).map(|p| p[0] << 4 | p[1]).collect()
}

pub(crate) fn to_hex(b: &[u8]) -> String {
    let mut s = String::new();
    for x in b {
        write!(s, "{x:02x}").unwrap();
    }
    s
}

/// A whole frame as the scanner sends it: codec header plus payload, with
/// `38 0c` where the client's header has `00 0c` (bytes 4 to 6; the real
/// ES-C320W does this and the decoder ignores them).
pub(crate) fn frame_bytes(frame_type: u16, payload: &[u8]) -> Vec<u8> {
    let mut v = encode_header(frame_type, u32::try_from(payload.len()).unwrap()).to_vec();
    v[4] = 0x38;
    v.extend_from_slice(payload);
    v
}

/// The welcome frame of the real scanner (5-byte payload).
pub(crate) fn welcome() -> Vec<u8> {
    frame_bytes(TYPE_WELCOME, &[0x01, 0x04, 0x00, 0x00, 0x00])
}

pub(crate) fn lock_granted() -> Vec<u8> {
    frame_bytes(TYPE_LOCK_REPLY, &[ACK])
}

pub(crate) fn lock_refused() -> Vec<u8> {
    frame_bytes(TYPE_LOCK_REPLY, &[0x15])
}

pub(crate) fn ack() -> Vec<u8> {
    frame_bytes(TYPE_PASSTHROUGH_REPLY, &[ACK])
}

pub(crate) fn empty_ack() -> Vec<u8> {
    frame_bytes(TYPE_PASSTHROUGH_REPLY, &[])
}

/// A passthrough reply frame carrying `body`.
pub(crate) fn reply(body: &[u8]) -> Vec<u8> {
    frame_bytes(TYPE_PASSTHROUGH_REPLY, body)
}

/// A 64-byte reply (head, `tokens`, `#---` filler, NUL padding), as the
/// scanner sends for a command with no payload.
pub(crate) fn head64(name: &str, data_len: u32, tokens: &[u8]) -> Vec<u8> {
    assert!(tokens.len() <= 52, "tokens do not fit after the head");
    let mut v = encode_command_head(name, data_len).unwrap().to_vec();
    v.extend_from_slice(tokens);
    while v.len() + 4 <= 64 {
        v.extend_from_slice(b"#---");
    }
    v.resize(64, 0);
    v
}

/// What the scripted scanner does when the session completes a request frame.
#[derive(Debug, Clone)]
pub(crate) enum Step {
    /// Queue these bytes (whole frames) for the session to read.
    Reply(Vec<u8>),
    /// Say nothing (the unlock frame has no reply).
    Silent,
    /// Queue these bytes and then close the connection.
    ReplyThenEof(Vec<u8>),
    /// Say nothing, but make the next read that finds no queued bytes fail
    /// with this error kind (once).
    ReadError(io::ErrorKind),
}

/// One I/O call the session made, in order (see [`Handle::trace`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Io {
    /// A read that returned this many bytes.
    Read(usize),
    /// A write call with this many bytes offered.
    Write(usize),
}

#[derive(Default)]
struct State {
    to_read: VecDeque<u8>,
    eof: bool,
    written: Vec<u8>,
    unparsed: Vec<u8>,
    requests: Vec<(u16, Vec<u8>)>,
    script: VecDeque<Step>,
    read_chunk: usize,
    read_error: Option<io::ErrorKind>,
    trace: Vec<Io>,
    write_calls: usize,
    /// (write call index, bytes of it to accept before failing).
    write_faults: Vec<(usize, usize)>,
    fail_next_write: bool,
}

/// The session's transport: an in-memory scanner following a script.
pub(crate) struct Fake {
    state: Rc<RefCell<State>>,
}

/// The test's view of the same scanner after the session owns the [`Fake`].
#[derive(Clone)]
pub(crate) struct Handle {
    state: Rc<RefCell<State>>,
}

impl Fake {
    /// A scanner that has already sent its welcome frame and answers one
    /// request frame per script step.
    pub(crate) fn new(script: Vec<Step>) -> (Fake, Handle) {
        Self::with_initial(welcome(), script)
    }

    /// As [`Fake::new`] with arbitrary bytes waiting to be read at connect.
    pub(crate) fn with_initial(initial: Vec<u8>, script: Vec<Step>) -> (Fake, Handle) {
        let state = Rc::new(RefCell::new(State {
            to_read: initial.into(),
            script: script.into(),
            read_chunk: usize::MAX,
            ..State::default()
        }));
        (
            Fake {
                state: Rc::clone(&state),
            },
            Handle { state },
        )
    }
}

impl Handle {
    /// Make the scanner deliver at most `n` bytes per read call.
    pub(crate) fn read_chunk(&self, n: usize) {
        self.state.borrow_mut().read_chunk = n;
    }

    /// After the queued bytes are read, report end of file instead of a
    /// timeout.
    pub(crate) fn close_after_queue(&self) {
        self.state.borrow_mut().eof = true;
    }

    /// Make the `call`th write call (0-based, counting every call the session
    /// makes) accept only its first `accept` bytes and then fail: with
    /// `accept == 0` that call itself fails; otherwise it returns a short
    /// count and the next call fails.
    pub(crate) fn fail_write(&self, call: usize, accept: usize) {
        self.state.borrow_mut().write_faults.push((call, accept));
    }

    /// Every read and write call so far, in order.
    pub(crate) fn trace(&self) -> Vec<Io> {
        self.state.borrow().trace.clone()
    }

    /// Everything the session has written, in order.
    pub(crate) fn written(&self) -> Vec<u8> {
        self.state.borrow().written.clone()
    }

    /// Complete request frames seen, as (type, payload).
    pub(crate) fn requests(&self) -> Vec<(u16, Vec<u8>)> {
        self.state.borrow().requests.clone()
    }

    /// Script steps never consumed.
    pub(crate) fn steps_left(&self) -> usize {
        self.state.borrow().script.len()
    }

    /// Bytes queued for the session that it never read.
    pub(crate) fn unread(&self) -> usize {
        self.state.borrow().to_read.len()
    }
}

impl Read for Fake {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let mut s = self.state.borrow_mut();
        if s.to_read.is_empty() {
            if let Some(kind) = s.read_error.take() {
                return Err(io::Error::new(kind, "fake scanner: scripted read error"));
            }
            return if s.eof {
                s.trace.push(Io::Read(0));
                Ok(0)
            } else {
                Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "fake scanner: nothing scripted to say",
                ))
            };
        }
        let n = buf.len().min(s.read_chunk).min(s.to_read.len());
        for slot in &mut buf[..n] {
            *slot = s.to_read.pop_front().unwrap();
        }
        s.trace.push(Io::Read(n));
        Ok(n)
    }
}

impl Write for Fake {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut s = self.state.borrow_mut();
        let call = s.write_calls;
        s.write_calls += 1;
        s.trace.push(Io::Write(buf.len()));
        if std::mem::take(&mut s.fail_next_write) {
            return Err(io::Error::other("fake scanner: scripted write error"));
        }
        let mut buf = buf;
        if let Some(&(_, accept)) = s.write_faults.iter().find(|(at, _)| *at == call) {
            if accept == 0 {
                return Err(io::Error::other("fake scanner: scripted write error"));
            }
            s.fail_next_write = true;
            buf = &buf[..accept.min(buf.len())];
            s.written.extend_from_slice(buf);
            s.unparsed.extend_from_slice(buf);
            return Ok(buf.len());
        }
        s.written.extend_from_slice(buf);
        s.unparsed.extend_from_slice(buf);
        loop {
            let (frame_type, payload, consumed) = match decode_frame(&s.unparsed) {
                Ok(Decoded::NeedMore(_)) => break,
                Ok(Decoded::Frame(f)) => (f.frame_type, f.payload.to_vec(), f.consumed),
                // A torn frame (a short write) leaves garbage; forget it.
                Err(_) => {
                    s.unparsed.clear();
                    break;
                }
            };
            s.unparsed.drain(..consumed);
            s.requests.push((frame_type, payload));
            match s.script.pop_front() {
                Some(Step::Reply(bytes)) => s.to_read.extend(bytes),
                Some(Step::ReplyThenEof(bytes)) => {
                    s.to_read.extend(bytes);
                    s.eof = true;
                }
                Some(Step::ReadError(kind)) => s.read_error = Some(kind),
                Some(Step::Silent) | None => {}
            }
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Scripts of whole scans
// ---------------------------------------------------------------------------

/// The scanner's replies to the lock request and `FS X`.
pub(crate) fn open_steps() -> Vec<Step> {
    vec![Step::Reply(lock_granted()), Step::Reply(ack())]
}

/// The scanner's reply to `FIN `, and silence for the unlock.
pub(crate) fn fin_steps() -> Vec<Step> {
    vec![Step::Reply(reply(FIN_HEAD)), Step::Silent]
}

/// The scanner's reply to `CAN `, its answer to a cancel request: no data.
pub(crate) fn can_steps() -> Vec<Step> {
    vec![Step::Reply(reply(&head64("CAN ", 0, b"")))]
}

/// A no-payload command whose reply head is `head` and data is `data`, the
/// data coming back as frames of at most `frame` bytes.
pub(crate) fn cmd_steps(head: &[u8], data: &[u8], frame: usize) -> Vec<Step> {
    let mut steps = vec![Step::Reply(reply(head))];
    if !data.is_empty() {
        steps.push(Step::Reply(
            data.chunks(frame).flat_map(reply).collect::<Vec<u8>>(),
        ));
    }
    steps
}

/// The `INFO` reply recorded from the real scanner (product `ES-C320W`, and
/// a serial number that must never leave the session).
pub(crate) fn info_steps() -> Vec<Step> {
    cmd_steps(INFO_HEAD, INFO_DATA, 100)
}

/// A `STAT` reply that reports no error.
pub(crate) fn stat_ok() -> Vec<Step> {
    cmd_steps(&head64("STAT", 0, b""), b"", 1)
}

/// A `STAT` reply that reports the empty feeder (`#ERRADF PE`), as recorded
/// from the real scanner.
pub(crate) fn stat_paper_empty() -> Vec<Step> {
    cmd_steps(STAT_HEAD, STAT_DATA, 100)
}

/// Everything before the first `IMG ` poll of a scan: lock, `FS X`, a clean
/// `STAT`, `PARA` accepted, `TRDT` accepted.
pub(crate) fn scan_prefix() -> Vec<Step> {
    [
        open_steps(),
        stat_ok(),
        vec![
            Step::Reply(empty_ack()),
            Step::Reply(reply(&head64("PARA", 0, b"#parOK  "))),
        ],
        cmd_steps(&head64("TRDT", 0, b""), b"", 1),
    ]
    .concat()
}

/// One `IMG ` poll answered with `tokens` and, if `chunks` is not empty, one
/// data read answered with one passthrough frame per chunk.
pub(crate) fn img_reply(tokens: &[u8], chunks: &[&[u8]]) -> Vec<Step> {
    let total: usize = chunks.iter().map(|c| c.len()).sum();
    let mut steps = vec![Step::Reply(reply(&head64(
        "IMG ",
        u32::try_from(total).unwrap(),
        tokens,
    )))];
    if total > 0 {
        steps.push(Step::Reply(
            chunks.iter().flat_map(|c| reply(c)).collect::<Vec<u8>>(),
        ));
    }
    steps
}

/// The page-start token of every scripted page: 850 wide, 10 padding, 155
/// high (an 8.5 x 15.5 inch page at 100 dpi, as in the session tests).
pub(crate) const PST: &[u8] = b"#pstd850d010d155";
/// The page-end token of every scripted page.
pub(crate) const PEN: &[u8] = b"#pend850d155";

/// A scripted scan: the fixed opening, then pages as the scanner sends them.
///
/// Each page is a run of `IMG ` replies: the first has `typ`, `pst` and the
/// first chunk of data, the next ones only `typ` and a chunk, the last `typ`
/// and `pen` with no data. [`ScanScript::steps`] adds `lft` of zero to the
/// last reply (no sheets left, the job is over) and the `FIN ` reply.
pub(crate) struct ScanScript {
    prefix: Vec<Step>,
    entries: Vec<Entry>,
}

/// One thing the scanner does after the opening.
enum Entry {
    /// An `IMG ` poll answered with these tokens and data chunks.
    Img {
        tokens: Vec<u8>,
        chunks: Vec<Vec<u8>>,
    },
    /// Anything else, as given.
    Raw(Vec<Step>),
}

impl ScanScript {
    /// The opening of a scan, no pages yet.
    pub(crate) fn new() -> Self {
        Self {
            prefix: scan_prefix(),
            entries: Vec::new(),
        }
    }

    /// One page on `side` carrying `bytes`, sent in chunks of at most `chunk`
    /// bytes, one chunk to a reply (a page with no bytes has one reply with
    /// `pst` and no data).
    pub(crate) fn side(mut self, side: Side, bytes: &[u8], chunk: usize) -> Self {
        let typ: &[u8] = match side {
            Side::A => b"#typIMGA",
            Side::B => b"#typIMGB",
        };
        let mut head = [typ, PST].concat();
        let mut pieces: Vec<&[u8]> = bytes.chunks(chunk.max(1)).collect();
        if pieces.is_empty() {
            pieces.push(&[]);
        }
        for piece in pieces {
            self.entries.push(Entry::Img {
                tokens: std::mem::replace(&mut head, typ.to_vec()),
                chunks: if piece.is_empty() {
                    Vec::new()
                } else {
                    vec![piece.to_vec()]
                },
            });
        }
        self.entries.push(Entry::Img {
            tokens: [typ, PEN].concat(),
            chunks: Vec::new(),
        });
        self
    }

    /// A duplex sheet: the front on side A, then the back on side B.
    pub(crate) fn sheet(self, front: &[u8], back: &[u8], chunk: usize) -> Self {
        self.side(Side::A, front, chunk).side(Side::B, back, chunk)
    }

    /// Any further `IMG ` reply, as given.
    pub(crate) fn reply(mut self, tokens: &[u8], chunks: &[&[u8]]) -> Self {
        self.entries.push(Entry::Img {
            tokens: tokens.to_vec(),
            chunks: chunks.iter().map(|c| c.to_vec()).collect(),
        });
        self
    }

    /// Any further steps, as given (a hang-up, a read error, silence).
    pub(crate) fn then(mut self, steps: Vec<Step>) -> Self {
        self.entries.push(Entry::Raw(steps));
        self
    }

    fn render(self, no_sheets_left: bool) -> Vec<Step> {
        let last_img = self
            .entries
            .iter()
            .rposition(|e| matches!(e, Entry::Img { .. }));
        let mut steps = self.prefix;
        for (i, entry) in self.entries.into_iter().enumerate() {
            match entry {
                Entry::Img { mut tokens, chunks } => {
                    if no_sheets_left && Some(i) == last_img {
                        tokens.extend_from_slice(b"#lftd000");
                    }
                    let chunks: Vec<&[u8]> = chunks.iter().map(Vec::as_slice).collect();
                    steps.extend(img_reply(&tokens, &chunks));
                }
                Entry::Raw(raw) => steps.extend(raw),
            }
        }
        steps
    }

    /// The steps so far, with nothing added: the caller decides how the
    /// scanner ends (for a scan that fails).
    pub(crate) fn raw(self) -> Vec<Step> {
        self.render(false)
    }

    /// A scan that ends normally: the last `IMG ` reply also says no sheets
    /// are left, and the scanner answers `FIN `.
    pub(crate) fn steps(self) -> Vec<Step> {
        let mut steps = self.render(true);
        steps.extend(fin_steps());
        steps
    }
}

/// What the session wrote, one entry per request frame: `LOCK`, `UNLOCK`,
/// `FS X`, a command name (`STAT`, `FIN`, `IMG`, ...), `READ n` for a data
/// read of reply length `n`, `PAYLOAD n` for a command payload of `n` bytes.
pub(crate) fn sent(handle: &Handle) -> Vec<String> {
    use super::frame::{TYPE_LOCK, TYPE_UNLOCK, decode_passthrough_header};
    handle
        .requests()
        .iter()
        .map(|(frame_type, payload)| match *frame_type {
            TYPE_LOCK => "LOCK".to_string(),
            TYPE_UNLOCK => "UNLOCK".to_string(),
            _ => {
                let header = decode_passthrough_header(payload).unwrap();
                let body = &payload[8..];
                if body == [0x1c, 0x58] {
                    "FS X".to_string()
                } else if body.is_empty() {
                    format!("READ {}", header.reply_len)
                } else if body.len() == 12 && body[4] == b'x' {
                    String::from_utf8_lossy(&body[..4]).trim_end().to_string()
                } else {
                    format!("PAYLOAD {}", body.len())
                }
            }
        })
        .collect()
}

/// The scanner was released: `FIN ` and unlock are the last two requests and
/// each appears exactly once, after exactly one lock.
#[track_caller]
pub(crate) fn assert_released(handle: &Handle) {
    let all = sent(handle);
    let tail = &all[all.len().saturating_sub(2)..];
    assert_eq!(tail, ["FIN", "UNLOCK"], "{all:?}");
    assert_eq!(all.iter().filter(|c| *c == "FIN").count(), 1, "{all:?}");
    assert_eq!(all.iter().filter(|c| *c == "UNLOCK").count(), 1, "{all:?}");
    assert_eq!(all.iter().filter(|c| *c == "LOCK").count(), 1, "{all:?}");
}

#[cfg(test)]
mod tests;
