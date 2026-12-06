//! Session transcripts: record the bytes of a session to a text file, and
//! replay such a file as a fake scanner.
//!
//! # Format
//!
//! Line oriented, UTF-8. One I/O call per line:
//!
//! ```text
//! # comment (also: blank lines)
//! < 4953800000...    the session read these bytes (scanner to client)
//! > 4953210000...    the session wrote these bytes (client to scanner)
//! <                  a read that returned 0: the scanner closed the connection
//! ```
//!
//! A marker (`<` or `>`) is followed by the bytes in hexadecimal, two digits
//! per byte, no separators when written (readers also accept whitespace
//! between bytes, never inside one, and either case). Lines starting with `#`
//! and blank lines are ignored. A transport error is noted as a comment by
//! [`Recording`], so a transcript of a failed session shows where it failed.
//! Once the scanner has closed the connection (a `<` line with no bytes) it
//! cannot send more: a later `<` line with bytes is rejected when parsing.
//!
//! A transcript records what happened on the wire, not how the calls were
//! split: [`Replay`] compares and serves byte streams, so a session may read
//! and write in different pieces from the recording.

use std::fmt::Write as _;
use std::io::{self, Read, Write};

const HEX: &[u8; 16] = b"0123456789abcdef";

/// A transport wrapper that passes every read and write through and appends
/// it to a log in the transcript format.
///
/// Each I/O call that moved bytes becomes one line, written when the call
/// returns. The log is written unbuffered by this type (give it a `File`, not
/// a `BufWriter`, if the transcript must survive a crash).
///
/// Recording never changes what the transport returns: a failure to write the
/// log does not fail, shorten or otherwise alter the wrapped read, write or
/// flush, because a session must not be disturbed (or left holding a scanner
/// lock) by a full disk. The first log error is remembered and logging stops
/// there, so the transcript ends at a line boundary; the caller reads the
/// error with [`Recording::log_error`] or [`Recording::take_log_error`] when
/// the session is over and reports it then.
#[derive(Debug)]
pub struct Recording<T, W> {
    inner: T,
    log: W,
    line: Vec<u8>,
    log_error: Option<io::Error>,
}

/// A copy of an error that cannot be cloned.
fn copy_error(e: &io::Error) -> io::Error {
    io::Error::new(e.kind(), e.to_string())
}

impl<T, W: Write> Recording<T, W> {
    /// Wrap `inner`, logging to `log`.
    pub fn new(inner: T, log: W) -> Self {
        Recording {
            inner,
            log,
            line: Vec::new(),
            log_error: None,
        }
    }

    /// Append a `#` comment line (one per line of `text`).
    ///
    /// # Errors
    /// The log's write error (also remembered, see [`Recording::log_error`]),
    /// or a copy of the earlier one if the log has already failed.
    pub fn comment(&mut self, text: &str) -> io::Result<()> {
        if let Some(e) = &self.log_error {
            return Err(copy_error(e));
        }
        let result = if text.is_empty() {
            self.log.write_all(b"#\n")
        } else {
            text.lines()
                .try_for_each(|line| self.log.write_all(format!("# {line}\n").as_bytes()))
        };
        if let Err(e) = &result {
            self.log_error = Some(copy_error(e));
        }
        result
    }

    /// The first error the log reported, if any.
    #[must_use]
    pub fn log_error(&self) -> Option<&io::Error> {
        self.log_error.as_ref()
    }

    /// Take the first log error out, leaving none (logging stays stopped).
    pub fn take_log_error(&mut self) -> Option<io::Error> {
        self.log_error.take()
    }

    /// Give back the transport and the log.
    pub fn into_parts(self) -> (T, W) {
        (self.inner, self.log)
    }

    /// Log one I/O call. An empty `bytes` on a read is the end-of-stream
    /// line. A failure is remembered, never returned.
    fn log_call(&mut self, marker: u8, bytes: &[u8]) {
        if self.log_error.is_some() {
            return;
        }
        self.line.clear();
        self.line.push(marker);
        if !bytes.is_empty() {
            self.line.push(b' ');
            for &b in bytes {
                self.line.push(HEX[usize::from(b >> 4)]);
                self.line.push(HEX[usize::from(b & 0xf)]);
            }
        }
        self.line.push(b'\n');
        if let Err(e) = self.log.write_all(&self.line) {
            self.log_error = Some(e);
        }
    }

    /// Note a transport error in the log; the original error is returned to
    /// the caller either way.
    fn note_error(&mut self, what: &str, e: &io::Error) {
        let _ = self.comment(&format!("{what} error: {:?}: {e}", e.kind()));
    }
}

impl<T: Read, W: Write> Read for Recording<T, W> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        match self.inner.read(buf) {
            Ok(n) => {
                self.log_call(b'<', &buf[..n]);
                Ok(n)
            }
            Err(e) => {
                self.note_error("read", &e);
                Err(e)
            }
        }
    }
}

impl<T: Write, W: Write> Write for Recording<T, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self.inner.write(buf) {
            Ok(n) => {
                if n > 0 {
                    self.log_call(b'>', &buf[..n]);
                }
                Ok(n)
            }
            Err(e) => {
                self.note_error("write", &e);
                Err(e)
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        let result = self.inner.flush();
        if self.log_error.is_none()
            && let Err(e) = self.log.flush()
        {
            self.log_error = Some(e);
        }
        result
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Direction {
    /// Scanner to session.
    Read,
    /// Session to scanner.
    Write,
    /// The scanner closes the connection.
    Eof,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Segment {
    direction: Direction,
    bytes: Vec<u8>,
}

/// Plays the scanner's side of a recorded session.
///
/// Reads return the recorded scanner bytes, in order and no further than the
/// next recorded write: a session that reads while the transcript expects it
/// to write, or writes while recorded scanner bytes are still unread, has
/// deviated and gets an [`io::ErrorKind::InvalidData`] error. Writes must
/// equal the recorded writes as a byte stream; the first differing byte is
/// reported with its offset in everything the session has written and both
/// sides' bytes.
///
/// A write is accepted whole or not at all: a rejected write consumes nothing
/// from the transcript. Every rejected read or write is remembered, and
/// [`Replay::finish`] fails after any of them, even if the rest of the
/// transcript was consumed.
#[derive(Debug)]
pub struct Replay {
    segments: Vec<Segment>,
    /// Index of the segment being consumed, and the offset inside it.
    index: usize,
    offset: usize,
    /// Bytes the session has written so far (for error offsets).
    written: usize,
    /// The first rejected call, as its error text.
    rejected: Option<String>,
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Whitespace separates whole bytes (or runs of them); it may not split a
/// byte, so every whitespace-free group has an even number of digits.
fn parse_hex(digits: &str, line: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(digits.len() / 2);
    for group in digits.split_whitespace() {
        let mut high: Option<u8> = None;
        for c in group.chars() {
            let Some(d) = c.to_digit(16) else {
                return Err(invalid(format!("line {line}: invalid hex digit {c:?}")));
            };
            let d = u8::try_from(d).unwrap_or(0);
            match high.take() {
                None => high = Some(d),
                Some(h) => out.push(h << 4 | d),
            }
        }
        if high.is_some() {
            return Err(invalid(format!(
                "line {line}: odd number of hex digits in {group:?} \
                 (whitespace may separate bytes, not split one)"
            )));
        }
    }
    Ok(out)
}

fn hex_preview(bytes: &[u8]) -> String {
    let mut s = String::new();
    for b in bytes.iter().take(8) {
        let _ = write!(s, "{b:02x}");
    }
    if bytes.len() > 8 {
        s.push_str("...");
    }
    if s.is_empty() {
        s.push_str("(nothing)");
    }
    s
}

impl Replay {
    /// Parse a transcript.
    ///
    /// # Errors
    /// [`io::ErrorKind::InvalidData`], naming the line, for an unknown
    /// marker, a bad hex digit, an odd number of digits (including a space
    /// inside a byte), a write line with no bytes, or scanner bytes after the
    /// end of the stream.
    pub fn parse(text: &str) -> io::Result<Replay> {
        let mut segments = Vec::new();
        let mut ended = false;
        for (i, raw) in text.lines().enumerate() {
            let line = i + 1;
            let raw = raw.trim();
            if raw.is_empty() || raw.starts_with('#') {
                continue;
            }
            let (direction, rest) = if let Some(rest) = raw.strip_prefix('<') {
                (Direction::Read, rest)
            } else if let Some(rest) = raw.strip_prefix('>') {
                (Direction::Write, rest)
            } else {
                return Err(invalid(format!(
                    "line {line}: unknown marker {:?} (expected '<' or '>')",
                    raw.chars().next().unwrap_or(' ')
                )));
            };
            let bytes = parse_hex(rest, line)?;
            let direction = match (direction, bytes.is_empty()) {
                (Direction::Read, true) => {
                    ended = true;
                    Direction::Eof
                }
                (Direction::Read, false) if ended => {
                    return Err(invalid(format!(
                        "line {line}: scanner bytes after the end of the stream"
                    )));
                }
                (Direction::Write, true) => {
                    return Err(invalid(format!("line {line}: a write line needs bytes")));
                }
                (d, _) => d,
            };
            segments.push(Segment { direction, bytes });
        }
        Ok(Replay {
            segments,
            index: 0,
            offset: 0,
            written: 0,
            rejected: None,
        })
    }

    /// Check that the whole transcript has been consumed and that no call was
    /// rejected.
    ///
    /// # Errors
    /// [`io::ErrorKind::InvalidData`] naming the first rejected call, or the
    /// next unconsumed line if the session stopped early.
    pub fn finish(&self) -> io::Result<()> {
        if let Some(why) = &self.rejected {
            return Err(invalid(format!(
                "a call was rejected during the replay: {why}"
            )));
        }
        match self.segments.get(self.index) {
            None => Ok(()),
            Some(seg) => Err(invalid(format!(
                "transcript not fully replayed: {} of {} lines consumed; next is a {} of {}",
                self.index,
                self.segments.len(),
                match seg.direction {
                    Direction::Read => "read",
                    Direction::Write => "write",
                    Direction::Eof => "read of end of stream",
                },
                hex_preview(&seg.bytes[self.offset.min(seg.bytes.len())..]),
            ))),
        }
    }

    /// Compare `buf` with the transcript from the current position without
    /// moving it. On a match, the position after the write.
    fn check_write(&self, buf: &[u8]) -> io::Result<(usize, usize)> {
        let (mut index, mut offset, mut n) = (self.index, self.offset, 0);
        while n < buf.len() {
            let Some(seg) = self.segments.get(index) else {
                return Err(invalid(format!(
                    "session wrote {} byte(s) at offset {} past the end of the transcript",
                    buf.len() - n,
                    self.written + n
                )));
            };
            if seg.direction != Direction::Write {
                return Err(invalid(format!(
                    "session wrote at offset {} while the transcript has unread scanner data \
                     ({}) next",
                    self.written + n,
                    hex_preview(&seg.bytes[offset.min(seg.bytes.len())..])
                )));
            }
            let want = &seg.bytes[offset..];
            let take = (buf.len() - n).min(want.len());
            if let Some(at) = (0..take).find(|&j| buf[n + j] != want[j]) {
                return Err(invalid(format!(
                    "write mismatch at offset {} of the session's output: \
                     session wrote {}, transcript has {}",
                    self.written + n + at,
                    hex_preview(&buf[n + at..]),
                    hex_preview(&want[at..]),
                )));
            }
            n += take;
            offset += take;
            if offset >= seg.bytes.len() {
                index += 1;
                offset = 0;
            }
        }
        Ok((index, offset))
    }

    /// Remember the first rejected call and hand the error back.
    fn reject(&mut self, e: io::Error) -> io::Error {
        if self.rejected.is_none() {
            self.rejected = Some(e.to_string());
        }
        e
    }

    fn advance(&mut self, by: usize) {
        self.offset += by;
        if self
            .segments
            .get(self.index)
            .is_some_and(|s| self.offset >= s.bytes.len())
        {
            self.index += 1;
            self.offset = 0;
        }
    }
}

impl Read for Replay {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let mut n = 0;
        while n < buf.len() {
            let Some(seg) = self.segments.get(self.index) else {
                if n > 0 {
                    break;
                }
                let e = io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "session read past the end of the transcript",
                );
                return Err(self.reject(e));
            };
            match seg.direction {
                Direction::Read => {
                    let take = (buf.len() - n).min(seg.bytes.len() - self.offset);
                    buf[n..n + take].copy_from_slice(&seg.bytes[self.offset..self.offset + take]);
                    n += take;
                    self.advance(take);
                }
                Direction::Write => {
                    if n > 0 {
                        break;
                    }
                    let e = invalid(format!(
                        "session read while the transcript expects a write of {}",
                        hex_preview(&seg.bytes[self.offset..])
                    ));
                    return Err(self.reject(e));
                }
                Direction::Eof => {
                    if n > 0 {
                        break;
                    }
                    self.index += 1;
                    return Ok(0);
                }
            }
        }
        Ok(n)
    }
}

impl Write for Replay {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self.check_write(buf) {
            Ok((index, offset)) => {
                // The whole write matches: take it.
                self.index = index;
                self.offset = offset;
                self.written += buf.len();
                Ok(buf.len())
            }
            // A rejected write consumes nothing.
            Err(e) => Err(self.reject(e)),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests;
