//! Test support shared by the session, transcript and probe tests: byte
//! builders on top of the codec encoders, and an in-memory scripted scanner.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::rc::Rc;

use super::frame::{
    ACK, Decoded, TYPE_LOCK_REPLY, TYPE_PASSTHROUGH_REPLY, TYPE_WELCOME, decode_frame,
    encode_header,
};
use super::token::encode_command_head;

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
