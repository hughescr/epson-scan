//! Test support shared by the session, transcript and probe tests: byte
//! builders on top of the codec encoders, and an in-memory scripted scanner.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::rc::Rc;

use super::frame::{
    ACK, Decoded, TYPE_LOCK_REPLY, TYPE_PASSTHROUGH, TYPE_WELCOME, decode_frame, encode_header,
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

/// A whole frame: codec header plus payload.
pub(crate) fn frame_bytes(frame_type: u16, payload: &[u8]) -> Vec<u8> {
    let mut v = encode_header(frame_type, u32::try_from(payload.len()).unwrap()).to_vec();
    v.extend_from_slice(payload);
    v
}

pub(crate) fn welcome() -> Vec<u8> {
    frame_bytes(TYPE_WELCOME, b"\x00\x01")
}

pub(crate) fn lock_granted() -> Vec<u8> {
    frame_bytes(TYPE_LOCK_REPLY, &[ACK])
}

pub(crate) fn lock_refused() -> Vec<u8> {
    frame_bytes(TYPE_LOCK_REPLY, &[0x15])
}

pub(crate) fn ack() -> Vec<u8> {
    frame_bytes(TYPE_PASSTHROUGH, &[ACK])
}

pub(crate) fn empty_ack() -> Vec<u8> {
    frame_bytes(TYPE_PASSTHROUGH, &[])
}

/// A passthrough reply frame carrying `body`.
pub(crate) fn reply(body: &[u8]) -> Vec<u8> {
    frame_bytes(TYPE_PASSTHROUGH, body)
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
            return if s.eof {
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
        Ok(n)
    }
}

impl Write for Fake {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut s = self.state.borrow_mut();
        s.written.extend_from_slice(buf);
        s.unparsed.extend_from_slice(buf);
        loop {
            let (frame_type, payload, consumed) = match decode_frame(&s.unparsed).unwrap() {
                Decoded::NeedMore(_) => break,
                Decoded::Frame(f) => (f.frame_type, f.payload.to_vec(), f.consumed),
            };
            s.unparsed.drain(..consumed);
            s.requests.push((frame_type, payload));
            match s.script.pop_front() {
                Some(Step::Reply(bytes)) => s.to_read.extend(bytes),
                Some(Step::ReplyThenEof(bytes)) => {
                    s.to_read.extend(bytes);
                    s.eof = true;
                }
                Some(Step::Silent) | None => {}
            }
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
