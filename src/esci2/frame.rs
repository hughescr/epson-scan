//! Frame layer (`DESIGN.md` "ESC/I-2 session", steps 2 to 4).
//!
//! Every message on TCP port 1865 is a frame: a 12-byte header followed by a
//! payload. All integers are big-endian.
//!
//! ```text
//! offset  size  field
//!  0      2     magic "IS"
//!  2      2     frame type
//!  4      2     header length, always 0x000c
//!  6      4     payload size in bytes
//! 10      2     zero
//! ```
//!
//! A passthrough frame ([`TYPE_PASSTHROUGH`]) carries an 8-byte data header
//! (payload length, expected reply length) and then the payload itself; the
//! frame's own payload size covers all of that.
//!
//! This module is a pure codec: no I/O, no clocks. [`decode_frame`] takes a
//! growing receive buffer and says either how many more bytes it needs or
//! hands back a complete frame borrowed from the buffer.
//!
//! Behaviour taken from the prototype (`scan.ts`), where it differs from a
//! strict reading of the format:
//!
//! * The decoder never looks at the header-length field (bytes 4 to 6) or the
//!   two trailing zero bytes; only magic, type and payload size matter.
//!
//! One addition over the prototype: frames are budgeted. Neither the decoder
//! nor the encoder accepts a payload over [`MAX_PAYLOAD_LEN`], so a caller
//! reading from the network never buffers an absurd declared size.

use std::fmt;

/// First two bytes of every frame.
pub const MAGIC: [u8; 2] = *b"IS";
/// Length of the frame header in bytes.
pub const HEADER_LEN: usize = 12;
/// Value of the header-length field (bytes 4 to 6) when encoding.
pub const HEADER_LEN_FIELD: u16 = 0x000c;
/// Length of the passthrough data header in bytes.
pub const PASSTHROUGH_HEADER_LEN: usize = 8;
/// Largest frame payload the codec accepts, in either direction (16 MiB; the
/// scanner's image blocks are 1 MiB). For a passthrough frame the payload
/// includes the 8-byte data header.
pub const MAX_PAYLOAD_LEN: usize = 16 * 1024 * 1024;

/// Passthrough: carries ESC/I-2 command bytes to the scanner and its replies back.
pub const TYPE_PASSTHROUGH: u16 = 0x2000;
/// Job-control lock request.
pub const TYPE_LOCK: u16 = 0x2100;
/// Job-control unlock request.
pub const TYPE_UNLOCK: u16 = 0x2101;
/// Welcome frame the scanner sends on connect.
pub const TYPE_WELCOME: u16 = 0x8000;
/// Reply to a lock request; its first payload byte is [`ACK`] when granted.
pub const TYPE_LOCK_REPLY: u16 = 0xa100;
/// Reply to a passthrough frame: the type of every scanner frame that
/// answers [`TYPE_PASSTHROUGH`] (ACKs, command heads, data, empty acks).
pub const TYPE_PASSTHROUGH_REPLY: u16 = 0xa000;

/// Payload of the lock request, the same bytes SANE sends.
pub const LOCK_PAYLOAD: [u8; 7] = [0x01, 0xa0, 0x04, 0x00, 0x00, 0x01, 0x2c];
/// `FS X`: sent through passthrough to enter ESC/I-2 mode (expects [`ACK`]).
pub const FS_X: [u8; 2] = [0x1c, 0x58];
/// Positive acknowledgement byte.
pub const ACK: u8 = 0x06;

/// Why a frame could not be encoded or decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameError {
    /// The buffer does not start with `IS`. `found` holds the first two bytes
    /// (a missing second byte is shown as zero).
    BadMagic { found: [u8; 2] },
    /// A fixed-size structure was requested from a shorter slice.
    ShortBuffer { needed: usize, have: usize },
    /// A frame payload exceeds [`MAX_PAYLOAD_LEN`]. `len` is the offending
    /// size: the payload size a received header declares, or, when encoding a
    /// passthrough frame, the payload plus its 8-byte data header.
    PayloadTooLarge { len: usize },
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic { found } => {
                write!(
                    f,
                    "bad frame magic {:02x} {:02x}, expected \"IS\"",
                    found[0], found[1]
                )
            }
            Self::ShortBuffer { needed, have } => {
                write!(f, "buffer too short: need {needed} bytes, have {have}")
            }
            Self::PayloadTooLarge { len } => {
                write!(
                    f,
                    "frame payload of {len} bytes exceeds the {MAX_PAYLOAD_LEN}-byte limit"
                )
            }
        }
    }
}

impl std::error::Error for FrameError {}

/// A decoded 12-byte frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub frame_type: u16,
    pub payload_len: u32,
}

/// A decoded 8-byte passthrough data header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassthroughHeader {
    /// Length of the command bytes that follow the data header.
    pub payload_len: u32,
    /// How many reply bytes the sender expects.
    pub reply_len: u32,
}

/// A complete frame borrowed from the receive buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame<'a> {
    pub frame_type: u16,
    pub payload: &'a [u8],
    /// Bytes of the buffer this frame occupies (header plus payload); drop
    /// this many from the front before decoding the next frame.
    pub consumed: usize,
}

/// Result of looking at the front of a receive buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decoded<'a> {
    /// The buffer holds an incomplete frame. At least this many more bytes
    /// are required to make progress: the rest of the header while it is
    /// incomplete, then the rest of the payload.
    NeedMore(usize),
    /// A complete frame.
    Frame(Frame<'a>),
}

/// Encode a 12-byte frame header.
#[must_use]
pub fn encode_header(frame_type: u16, payload_len: u32) -> [u8; HEADER_LEN] {
    let mut h = [0u8; HEADER_LEN];
    h[0..2].copy_from_slice(&MAGIC);
    h[2..4].copy_from_slice(&frame_type.to_be_bytes());
    h[4..6].copy_from_slice(&HEADER_LEN_FIELD.to_be_bytes());
    h[6..10].copy_from_slice(&payload_len.to_be_bytes());
    h
}

/// Decode the frame header at the start of `buf`; trailing bytes are ignored.
///
/// # Errors
/// [`FrameError::ShortBuffer`] if `buf` is under 12 bytes, and
/// [`FrameError::BadMagic`] if it does not start with `IS`.
pub fn decode_header(buf: &[u8]) -> Result<FrameHeader, FrameError> {
    let Some(h) = buf.first_chunk::<HEADER_LEN>() else {
        return Err(FrameError::ShortBuffer {
            needed: HEADER_LEN,
            have: buf.len(),
        });
    };
    if h[0..2] != MAGIC {
        return Err(FrameError::BadMagic {
            found: [h[0], h[1]],
        });
    }
    Ok(FrameHeader {
        frame_type: u16::from_be_bytes([h[2], h[3]]),
        payload_len: u32::from_be_bytes([h[6], h[7], h[8], h[9]]),
    })
}

/// Encode the 8-byte passthrough data header.
#[must_use]
pub fn encode_passthrough_header(payload_len: u32, reply_len: u32) -> [u8; PASSTHROUGH_HEADER_LEN] {
    let mut h = [0u8; PASSTHROUGH_HEADER_LEN];
    h[0..4].copy_from_slice(&payload_len.to_be_bytes());
    h[4..8].copy_from_slice(&reply_len.to_be_bytes());
    h
}

/// Decode a passthrough data header from the start of `buf`.
///
/// # Errors
/// [`FrameError::ShortBuffer`] if `buf` is under 8 bytes.
pub fn decode_passthrough_header(buf: &[u8]) -> Result<PassthroughHeader, FrameError> {
    let Some(h) = buf.first_chunk::<PASSTHROUGH_HEADER_LEN>() else {
        return Err(FrameError::ShortBuffer {
            needed: PASSTHROUGH_HEADER_LEN,
            have: buf.len(),
        });
    };
    Ok(PassthroughHeader {
        payload_len: u32::from_be_bytes([h[0], h[1], h[2], h[3]]),
        reply_len: u32::from_be_bytes([h[4], h[5], h[6], h[7]]),
    })
}

/// Build a whole passthrough frame: frame header, data header, payload.
/// `reply_len` is the number of reply bytes the caller expects.
///
/// # Errors
/// [`FrameError::PayloadTooLarge`] if the payload plus its 8-byte data header
/// exceeds [`MAX_PAYLOAD_LEN`]. Checked before anything is allocated.
pub fn encode_passthrough_frame(payload: &[u8], reply_len: u32) -> Result<Vec<u8>, FrameError> {
    let frame_len = payload.len().saturating_add(PASSTHROUGH_HEADER_LEN);
    if frame_len > MAX_PAYLOAD_LEN {
        return Err(FrameError::PayloadTooLarge { len: frame_len });
    }
    // Within the budget, so both conversions fit 32 bits.
    let too_large = || FrameError::PayloadTooLarge { len: frame_len };
    let payload_len = u32::try_from(payload.len()).map_err(|_| too_large())?;
    let frame_len = u32::try_from(frame_len).map_err(|_| too_large())?;
    let mut out = Vec::with_capacity(HEADER_LEN + PASSTHROUGH_HEADER_LEN + payload.len());
    out.extend_from_slice(&encode_header(TYPE_PASSTHROUGH, frame_len));
    out.extend_from_slice(&encode_passthrough_header(payload_len, reply_len));
    out.extend_from_slice(payload);
    Ok(out)
}

/// The complete lock request frame ([`TYPE_LOCK`] with [`LOCK_PAYLOAD`]).
#[must_use]
pub fn encode_lock_frame() -> [u8; HEADER_LEN + LOCK_PAYLOAD.len()] {
    let mut f = [0u8; HEADER_LEN + LOCK_PAYLOAD.len()];
    f[..HEADER_LEN].copy_from_slice(&encode_header(TYPE_LOCK, 7));
    f[HEADER_LEN..].copy_from_slice(&LOCK_PAYLOAD);
    f
}

/// The complete unlock request frame ([`TYPE_UNLOCK`], empty payload).
#[must_use]
pub fn encode_unlock_frame() -> [u8; HEADER_LEN] {
    encode_header(TYPE_UNLOCK, 0)
}

/// Look at the front of a receive buffer.
///
/// Returns [`Decoded::NeedMore`] while the frame is incomplete and
/// [`Decoded::Frame`] once it is whole; the caller drops
/// [`Frame::consumed`] bytes and calls again for the next frame. A bad magic
/// is reported as soon as the offending byte has arrived.
///
/// # Errors
/// [`FrameError::BadMagic`] if the buffer does not start with `IS`;
/// [`FrameError::PayloadTooLarge`] as soon as a complete header declares more
/// than [`MAX_PAYLOAD_LEN`] bytes of payload (not [`Decoded::NeedMore`]), so a
/// caller never buffers an absurd size.
pub fn decode_frame(buf: &[u8]) -> Result<Decoded<'_>, FrameError> {
    // Check the magic byte by byte so garbage is caught before a full header.
    for (i, want) in MAGIC.iter().enumerate() {
        if let Some(got) = buf.get(i)
            && got != want
        {
            return Err(FrameError::BadMagic {
                found: [buf[0], buf.get(1).copied().unwrap_or(0)],
            });
        }
    }
    if buf.len() < HEADER_LEN {
        return Ok(Decoded::NeedMore(HEADER_LEN - buf.len()));
    }
    let header = decode_header(buf)?;
    let size = usize::try_from(header.payload_len).unwrap_or(usize::MAX);
    if size > MAX_PAYLOAD_LEN {
        return Err(FrameError::PayloadTooLarge { len: size });
    }
    // `size` is within the budget, so this cannot overflow.
    let total = HEADER_LEN + size;
    match buf.get(HEADER_LEN..total) {
        Some(payload) => Ok(Decoded::Frame(Frame {
            frame_type: header.frame_type,
            payload,
            consumed: total,
        })),
        None => Ok(Decoded::NeedMore(total - buf.len())),
    }
}

#[cfg(test)]
mod tests;
