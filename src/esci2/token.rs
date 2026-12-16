//! Command layer (`DESIGN.md` "ESC/I-2 session", step 5).
//!
//! Once the scanner is in ESC/I-2 mode (after `FS X`), every command and
//! every reply starts with a 12-byte **head**: four ASCII characters (the
//! command name, space-padded: `FIN `, `IMG `), a literal `x`, and seven hex
//! digits. On a command the number is the length of the payload that follows;
//! on a reply it is the length of the further data to be read with a separate
//! passthrough read. A reply head is followed (in the same buffer) by a small
//! region of `#`-tokens; the 64-byte replies seen so far are the 12-byte head
//! plus 52 bytes of that region, mostly `#---` filler.
//!
//! # Tokens
//!
//! A token is `#`, a three-byte **name**, then a **value**. Names are any
//! printable ASCII except `#` (`#S/N` and `#eDC` exist). The value is a
//! sequence of **items**, and it ends at the next `#` that is not inside a
//! blob, at a NUL byte, or at the end of the buffer. Splitting on `#` is
//! therefore wrong: blobs hold arbitrary bytes, including `#`. This module
//! walks items instead, and a blob is skipped by its declared length.
//!
//! The tokenizer needs no per-token schema. An item is one of:
//!
//! | Item | Wire form | Value |
//! |---|---|---|
//! | [`Item::Decimal`] | `d` + 3 decimal digits | `0..=999` |
//! | [`Item::Int`] | `i` + 7 characters: 7 digits, or `-` and 6 digits | `-999999..=9999999` |
//! | [`Item::Hex`] | `x` + 7 hex digits | `0..=0x0fff_ffff` |
//! | [`Item::Blob`] | `h` + 3 hex digits `N`, then `N` raw bytes | the bytes |
//! | [`Item::Code`] | exactly 4 bytes, none `#` or NUL | the four bytes |
//!
//! Hex digits are accepted in either case. A blob length is hexadecimal:
//! `h011` is 17 bytes.
//!
//! # Code versus number
//!
//! A 4-character code could in principle start with `d`, `i`, `x` or `h`, and
//! then `d850` could be a code or a number. The rule is: **an item whose first
//! byte is a lowercase `d`, `i`, `x` or `h` is a number (or blob) and must be
//! well formed; anything else is a 4-byte code.** A lowercase marker followed
//! by malformed digits is an error ([`TokenError::BadNumber`]), not a code.
//!
//! This is safe because every code in the recorded `STAT`, `INFO` and `CAPA`
//! replies is upper case, a digit, or a space-padded upper-case word (`ADF `,
//! `1SCN`, `PF1N`, `C024`, `UG10`, `ON  `), so none starts with a lowercase
//! marker letter; the tests that pin the full item sequences of the recorded
//! `INFO` and `CAPA` tokens check this. The upper-case `D850` is a code, the
//! lowercase `d850` is a number.
//! Lowercase letters do occur in token names (`#eDC`) but never at the start of
//! an item. If a future firmware used a code starting with a lowercase marker,
//! the tokenizer would report an error instead of guessing.
//!
//! # Padding
//!
//! NUL bytes between tokens (apparently padding to 4-byte boundaries, e.g.
//! after the 17-byte `PRV` blob) and `#---` filler tokens are skipped. Filler
//! is exactly `#---`: it must be followed by `#`, a NUL, or the end of the
//! buffer, and value bytes after it (`#---d001`) are [`TokenError::BadFiller`]
//! rather than silently dropped. A truncated filler fragment (`#`, `#-`, `#--`)
//! at the very end of the buffer is also ignored; the prototype dropped such
//! fragments too.
//!
//! # Offsets in errors
//!
//! Errors carry the byte offset of the problem within the slice that was being
//! parsed: the whole buffer for [`Tokens`] and [`parse_head`], the value for
//! [`Value::items`].
//!
//! # Prototype behaviour followed
//!
//! * Command heads encode the length in lowercase hex (`PARAx000007b`); the
//!   scanner replies in upper case. Both parse.
//! * `typ`, `pst`, `pen`, `err`, `atn`, `lft` are lowercase names in `IMG `
//!   replies; `STAT` reports errors as upper-case `ERR`. [`parse_img_reply`]
//!   accepts both spellings of the error token.
//! * The prototype ends the job on `lft` starting `d000`; here a zero in any of
//!   the `d`, `i` or `x` encodings counts (see [`ImgEvent::is_no_sheets_left`]).

use std::fmt;

/// Length of a command or reply head.
pub const HEAD_LEN: usize = 12;
/// Largest length the seven hex digits of a head can express.
pub const MAX_DATA_LEN: u32 = 0x0fff_ffff;
/// Block size the prototype asks for in `PARA` (1 MiB).
pub const DEFAULT_BLOCK_SIZE: u32 = 1_048_576;

const MAX_INT: i32 = 9_999_999;
const MIN_INT: i32 = -999_999;
const FILLER_NAME: [u8; 3] = *b"---";

/// Why a command could not be built or a reply could not be parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenError {
    /// A command name is not 1 to 4 bytes of ASCII letters and digits
    /// followed by optional trailing spaces.
    BadCommandName,
    /// A head length does not fit seven hex digits.
    LengthOutOfRange { len: u32 },
    /// Fewer than 12 bytes where a head was expected.
    TruncatedHead { have: usize },
    /// A head is malformed; `offset` is the first bad byte.
    BadHead { offset: usize },
    /// A reply carries a different command name than expected.
    UnexpectedReply { expected: [u8; 4], found: [u8; 4] },
    /// Something other than `#` or NUL where a token should start.
    UnexpectedByte { offset: usize, byte: u8 },
    /// A `#` with fewer than three bytes after it.
    TruncatedToken { offset: usize },
    /// A token name contains a byte outside printable ASCII, or a `#`.
    BadName { offset: usize },
    /// A `#---` filler token is directly followed by value bytes; filler is
    /// exactly `#---` and then `#`, NUL, or the end of the buffer.
    BadFiller { offset: usize },
    /// An item is cut short by the end of the value, a `#`, or a NUL.
    TruncatedItem { offset: usize },
    /// A `d`, `i`, `x` or `h` item with malformed digits.
    BadNumber { offset: usize },
    /// A blob declares more bytes than the buffer holds.
    BlobPastEnd {
        offset: usize,
        wanted: usize,
        available: usize,
    },
    /// A token the caller needs has a value of the wrong shape.
    BadValue { token: [u8; 3] },
    /// A number to be encoded does not fit its wire form.
    ValueOutOfRange { field: &'static str },
}

impl fmt::Display for TokenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadCommandName => {
                write!(
                    f,
                    "command name must be 1 to 4 ASCII letters or digits, then optional spaces"
                )
            }
            Self::LengthOutOfRange { len } => {
                write!(f, "length {len} does not fit seven hex digits")
            }
            Self::TruncatedHead { have } => {
                write!(f, "reply head truncated: {have} of {HEAD_LEN} bytes")
            }
            Self::BadHead { offset } => write!(f, "malformed reply head at byte {offset}"),
            Self::UnexpectedReply { expected, found } => write!(
                f,
                "expected reply {:?}, got {:?}",
                String::from_utf8_lossy(expected),
                String::from_utf8_lossy(found)
            ),
            Self::UnexpectedByte { offset, byte } => {
                write!(
                    f,
                    "unexpected byte {byte:#04x} at {offset}, expected '#' or NUL"
                )
            }
            Self::TruncatedToken { offset } => write!(f, "token at {offset} is truncated"),
            Self::BadName { offset } => write!(f, "token at {offset} has an invalid name"),
            Self::BadFiller { offset } => {
                write!(f, "filler token at {offset} is followed by value bytes")
            }
            Self::TruncatedItem { offset } => write!(f, "value item at {offset} is truncated"),
            Self::BadNumber { offset } => write!(f, "malformed number at {offset}"),
            Self::BlobPastEnd {
                offset,
                wanted,
                available,
            } => write!(
                f,
                "blob at {offset} wants {wanted} bytes but only {available} remain"
            ),
            Self::BadValue { token } => {
                write!(
                    f,
                    "token {:?} has an unexpected value",
                    String::from_utf8_lossy(token)
                )
            }
            Self::ValueOutOfRange { field } => write!(f, "{field} out of range for its wire form"),
        }
    }
}

impl std::error::Error for TokenError {}

// ---------------------------------------------------------------------------
// Heads
// ---------------------------------------------------------------------------

/// Write `n` as exactly `out.len()` lowercase hex digits (high digits first).
fn put_hex(out: &mut [u8], mut n: u32) {
    for slot in out.iter_mut().rev() {
        *slot = b"0123456789abcdef"[usize::try_from(n & 0xf).unwrap_or(0)];
        n >>= 4;
    }
}

/// Write `n` as exactly `out.len()` decimal digits (high digits first).
fn put_dec(out: &mut [u8], mut n: u32) {
    for slot in out.iter_mut().rev() {
        *slot = b'0' + u8::try_from(n % 10).unwrap_or(0);
        n /= 10;
    }
}

fn parse_digits(s: &[u8]) -> Option<u32> {
    s.iter().try_fold(0u32, |acc, &b| {
        let d = char::from(b).to_digit(10)?;
        acc.checked_mul(10)?.checked_add(d)
    })
}

fn parse_hex(s: &[u8]) -> Option<u32> {
    s.iter().try_fold(0u32, |acc, &b| {
        let d = char::from(b).to_digit(16)?;
        acc.checked_mul(16)?.checked_add(d)
    })
}

/// Encode a command head: the name space-padded to four characters, `x`, and
/// the payload length as seven lowercase hex digits (as the prototype does).
///
/// `name` is 1 to 4 bytes in all: one or more ASCII letters or digits, then
/// optional trailing spaces (the padding itself), so `"FIN"` and `"FIN "` both
/// give `FIN x…`. Nothing else is stripped: a trailing `\n`, a leading space,
/// or a fifth byte is an error.
///
/// # Errors
/// [`TokenError::BadCommandName`] unless the name has that shape;
/// [`TokenError::LengthOutOfRange`] if `payload_len` exceeds
/// [`MAX_DATA_LEN`].
pub fn encode_command_head(name: &str, payload_len: u32) -> Result<[u8; HEAD_LEN], TokenError> {
    let bytes = name.trim_end_matches(' ').as_bytes();
    if name.len() > 4 || bytes.is_empty() || !bytes.iter().all(u8::is_ascii_alphanumeric) {
        return Err(TokenError::BadCommandName);
    }
    if payload_len > MAX_DATA_LEN {
        return Err(TokenError::LengthOutOfRange { len: payload_len });
    }
    let mut head = [b' '; HEAD_LEN];
    head[..bytes.len()].copy_from_slice(bytes);
    head[4] = b'x';
    put_hex(&mut head[5..], payload_len);
    Ok(head)
}

/// A parsed 12-byte reply head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplyHead {
    /// The command name, space-padded to four bytes (`b"FIN "`).
    pub name: [u8; 4],
    /// Length of the further data the scanner has ready to be read.
    pub data_len: u32,
}

/// Parse the 12-byte head at the start of `buf`; further bytes are ignored.
///
/// # Errors
/// [`TokenError::TruncatedHead`] under 12 bytes; [`TokenError::BadHead`] if
/// the name is not printable ASCII, the fifth byte is not `x`, or the length
/// is not seven hex digits.
pub fn parse_head(buf: &[u8]) -> Result<ReplyHead, TokenError> {
    let Some(h) = buf.first_chunk::<HEAD_LEN>() else {
        return Err(TokenError::TruncatedHead { have: buf.len() });
    };
    if let Some(offset) = h[..4].iter().position(|b| !is_name_byte(*b)) {
        return Err(TokenError::BadHead { offset });
    }
    if h[4] != b'x' {
        return Err(TokenError::BadHead { offset: 4 });
    }
    if let Some(i) = h[5..].iter().position(|b| !b.is_ascii_hexdigit()) {
        return Err(TokenError::BadHead { offset: 5 + i });
    }
    let data_len = parse_hex(&h[5..]).ok_or(TokenError::BadHead { offset: 5 })?;
    Ok(ReplyHead {
        name: [h[0], h[1], h[2], h[3]],
        data_len,
    })
}

/// A reply head with the rest of the buffer (the token region) after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reply<'a> {
    pub head: ReplyHead,
    /// Everything after the 12-byte head.
    pub body: &'a [u8],
}

impl<'a> Reply<'a> {
    /// Walk the tokens in the body.
    #[must_use]
    pub fn tokens(&self) -> Tokens<'a> {
        Tokens::new(self.body)
    }
}

/// Split a reply buffer into its head and token region.
///
/// # Errors
/// As [`parse_head`].
pub fn parse_reply(buf: &[u8]) -> Result<Reply<'_>, TokenError> {
    let head = parse_head(buf)?;
    Ok(Reply {
        head,
        body: &buf[HEAD_LEN..],
    })
}

// ---------------------------------------------------------------------------
// Items and tokens
// ---------------------------------------------------------------------------

/// One element of a token value. See the module documentation for the rule
/// that separates codes from numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Item<'a> {
    /// Four bytes, e.g. `ADF `, `DPLX`, `1SCN`.
    Code([u8; 4]),
    /// `d` + 3 decimal digits.
    Decimal(u16),
    /// `i` + 7 decimal digits, possibly negative (`i-000200`).
    Int(i32),
    /// `x` + 7 hex digits.
    Hex(u32),
    /// `h` + 3 hex digits and that many raw bytes.
    Blob(&'a [u8]),
}

impl Item<'_> {
    /// The numeric value of a `Decimal`, `Int` or `Hex` item.
    #[must_use]
    pub fn as_number(&self) -> Option<i64> {
        match *self {
            Item::Decimal(n) => Some(i64::from(n)),
            Item::Int(n) => Some(i64::from(n)),
            Item::Hex(n) => Some(i64::from(n)),
            Item::Code(_) | Item::Blob(_) => None,
        }
    }
}

/// Printable ASCII other than `#`: legal in names.
fn is_name_byte(b: u8) -> bool {
    (0x20..=0x7e).contains(&b) && b != b'#'
}

/// Parse the item at `pos`, returning it and the position after it, or
/// `None` at the end of a value (end of buffer, `#`, or NUL).
fn item_at(buf: &[u8], pos: usize) -> Result<Option<(Item<'_>, usize)>, TokenError> {
    let Some(&marker) = buf.get(pos) else {
        return Ok(None);
    };
    if marker == b'#' || marker == 0 {
        return Ok(None);
    }
    let rest = &buf[pos..];
    let need = if matches!(marker, b'i' | b'x') { 8 } else { 4 };
    if rest.len() < need {
        return Err(TokenError::TruncatedItem { offset: pos });
    }
    let bad = TokenError::BadNumber { offset: pos };
    match marker {
        b'd' => {
            let n = parse_digits(&rest[1..4]).ok_or(bad)?;
            let n = u16::try_from(n).map_err(|_| TokenError::BadNumber { offset: pos })?;
            Ok(Some((Item::Decimal(n), pos + 4)))
        }
        b'i' => {
            let (negative, digits) = match rest[1] {
                b'-' => (true, &rest[2..8]),
                _ => (false, &rest[1..8]),
            };
            let n = i32::try_from(parse_digits(digits).ok_or(bad)?)
                .map_err(|_| TokenError::BadNumber { offset: pos })?;
            Ok(Some((Item::Int(if negative { -n } else { n }), pos + 8)))
        }
        b'x' => {
            let n = parse_hex(&rest[1..8]).ok_or(bad)?;
            Ok(Some((Item::Hex(n), pos + 8)))
        }
        b'h' => {
            let n = parse_hex(&rest[1..4]).ok_or(bad)?;
            let wanted = usize::try_from(n).map_err(|_| TokenError::BadNumber { offset: pos })?;
            let start = pos + 4;
            match buf.get(start..start + wanted) {
                Some(blob) => Ok(Some((Item::Blob(blob), start + wanted))),
                None => Err(TokenError::BlobPastEnd {
                    offset: pos,
                    wanted,
                    available: buf.len() - start,
                }),
            }
        }
        _ => {
            let code = [rest[0], rest[1], rest[2], rest[3]];
            if code.iter().any(|&b| b == b'#' || b == 0) {
                return Err(TokenError::TruncatedItem { offset: pos });
            }
            Ok(Some((Item::Code(code), pos + 4)))
        }
    }
}

/// The value of a token: the bytes after the name, up to the next token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Value<'a> {
    bytes: &'a [u8],
}

impl<'a> Value<'a> {
    /// The raw bytes of the value (without trailing NUL padding).
    #[must_use]
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// True for a token with no value (`#AFM`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Walk the value as a sequence of items.
    #[must_use]
    pub fn items(&self) -> Items<'a> {
        Items {
            buf: self.bytes,
            pos: 0,
            failed: false,
        }
    }
}

/// Iterator over the items of a [`Value`]; stops after the first error.
#[derive(Debug, Clone)]
pub struct Items<'a> {
    buf: &'a [u8],
    pos: usize,
    failed: bool,
}

impl<'a> Iterator for Items<'a> {
    type Item = Result<Item<'a>, TokenError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        match item_at(self.buf, self.pos) {
            Ok(None) => None,
            Ok(Some((item, next))) => {
                self.pos = next;
                Some(Ok(item))
            }
            Err(e) => {
                self.failed = true;
                Some(Err(e))
            }
        }
    }
}

/// A `#`-token: three-byte name and its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token<'a> {
    pub name: [u8; 3],
    pub value: Value<'a>,
}

/// Iterator over the tokens of a buffer. Skips NUL padding and `#---`
/// filler; stops after the first error.
#[derive(Debug, Clone)]
pub struct Tokens<'a> {
    buf: &'a [u8],
    pos: usize,
    failed: bool,
}

impl<'a> Tokens<'a> {
    /// Tokenize `buf`, which starts at a `#` (or NUL padding).
    #[must_use]
    pub fn new(buf: &'a [u8]) -> Self {
        Tokens {
            buf,
            pos: 0,
            failed: false,
        }
    }

    fn fail(&mut self, e: TokenError) -> Result<Token<'a>, TokenError> {
        self.failed = true;
        Err(e)
    }
}

impl<'a> Iterator for Tokens<'a> {
    type Item = Result<Token<'a>, TokenError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        loop {
            while self.buf.get(self.pos) == Some(&0) {
                self.pos += 1;
            }
            let start = self.pos;
            let &first = self.buf.get(start)?;
            if first != b'#' {
                return Some(self.fail(TokenError::UnexpectedByte {
                    offset: start,
                    byte: first,
                }));
            }
            let after = &self.buf[start + 1..];
            if after.len() < 3 {
                if after.iter().all(|&b| b == b'-') {
                    // Truncated `#---` filler at the very end.
                    self.pos = self.buf.len();
                    return None;
                }
                return Some(self.fail(TokenError::TruncatedToken { offset: start }));
            }
            let name = [after[0], after[1], after[2]];
            if !name.iter().all(|&b| is_name_byte(b)) {
                return Some(self.fail(TokenError::BadName { offset: start }));
            }
            let value_start = start + 4;
            if name == FILLER_NAME {
                // Filler is exactly `#---`; value bytes after it are not
                // something to drop silently.
                if self
                    .buf
                    .get(value_start)
                    .is_some_and(|&b| b != b'#' && b != 0)
                {
                    return Some(self.fail(TokenError::BadFiller { offset: start }));
                }
                self.pos = value_start;
                continue;
            }
            let mut pos = value_start;
            loop {
                match item_at(self.buf, pos) {
                    Ok(None) => break,
                    Ok(Some((_, next))) => pos = next,
                    Err(e) => return Some(self.fail(e)),
                }
            }
            self.pos = pos;
            return Some(Ok(Token {
                name,
                value: Value {
                    bytes: &self.buf[value_start..pos],
                },
            }));
        }
    }
}

// ---------------------------------------------------------------------------
// Number encoders
// ---------------------------------------------------------------------------

/// Encode `d` + 3 decimal digits.
///
/// # Errors
/// [`TokenError::ValueOutOfRange`] above 999.
pub fn encode_decimal(n: u32) -> Result<[u8; 4], TokenError> {
    if n > 999 {
        return Err(TokenError::ValueOutOfRange { field: "decimal" });
    }
    let mut out = [b'd'; 4];
    put_dec(&mut out[1..], n);
    Ok(out)
}

/// Encode `i` + 7 characters: seven digits, or `-` and six digits.
///
/// # Errors
/// [`TokenError::ValueOutOfRange`] outside `-999999..=9999999`.
pub fn encode_int(n: i32) -> Result<[u8; 8], TokenError> {
    if !(MIN_INT..=MAX_INT).contains(&n) {
        return Err(TokenError::ValueOutOfRange { field: "integer" });
    }
    let mut out = [b'i'; 8];
    if n < 0 {
        out[1] = b'-';
        put_dec(&mut out[2..], n.unsigned_abs());
    } else {
        put_dec(&mut out[1..], n.unsigned_abs());
    }
    Ok(out)
}

/// Encode `x` + 7 lowercase hex digits.
///
/// # Errors
/// [`TokenError::ValueOutOfRange`] above `0x0fff_ffff`.
pub fn encode_hex(n: u32) -> Result<[u8; 8], TokenError> {
    if n > MAX_DATA_LEN {
        return Err(TokenError::ValueOutOfRange { field: "hex" });
    }
    let mut out = [b'x'; 8];
    put_hex(&mut out[1..], n);
    Ok(out)
}

/// Encode the `h` + 3 hex digit prefix of a blob of `len` bytes.
///
/// # Errors
/// [`TokenError::ValueOutOfRange`] above 4095 bytes.
pub fn encode_blob_header(len: usize) -> Result<[u8; 4], TokenError> {
    let n = u32::try_from(len)
        .ok()
        .filter(|n| *n <= 0xfff)
        .ok_or(TokenError::ValueOutOfRange {
            field: "blob length",
        })?;
    let mut out = [b'h'; 4];
    put_hex(&mut out[1..], n);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Typed helpers for the scan loop
// ---------------------------------------------------------------------------

/// Which side of the sheet an `IMG ` reply carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// Front.
    A,
    /// Back.
    B,
}

/// A scanner-reported error: the part and the reason, as 4-byte codes
/// (`ADF ` / `PE  ` paper empty, `ADF ` / `PJ  ` paper jam).
///
/// The first two items of the token's value must both be codes, in that
/// order; further items are tolerated and ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceError {
    pub part: [u8; 4],
    pub reason: [u8; 4],
}

impl DeviceError {
    /// The feeder is empty.
    #[must_use]
    pub fn is_paper_empty(&self) -> bool {
        self.reason == *b"PE  "
    }

    /// Paper jam.
    #[must_use]
    pub fn is_paper_jam(&self) -> bool {
        self.reason == *b"PJ  "
    }

    /// The first two items of `value` must be codes (part, reason).
    fn from_value(value: Value<'_>, token: [u8; 3]) -> Result<Self, TokenError> {
        let mut codes = [[0u8; 4]; 2];
        let mut items = value.items();
        for slot in &mut codes {
            match items.next() {
                Some(Ok(Item::Code(c))) => *slot = c,
                Some(Err(e)) => return Err(e),
                _ => return Err(TokenError::BadValue { token }),
            }
        }
        let [part, reason] = codes;
        Ok(DeviceError { part, reason })
    }
}

/// `pst`: a page is starting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageStart {
    pub width: u32,
    /// The scanner's padding field; the prototype found it does not give the
    /// raw row stride.
    pub padding: u32,
    pub height_estimate: u32,
}

/// `pen`: a page has ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageEnd {
    pub width: u32,
    pub height: u32,
}

/// One event of an `IMG ` reply, in wire order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImgEvent {
    /// `typ`: from here on, the data belongs to this side.
    Side(Side),
    /// `pst`: a page is starting (on the side named by the latest `Side`).
    PageStart(PageStart),
    /// `pen`: a page has ended.
    PageEnd(PageEnd),
    /// `err` or `ERR`: the scanner reports an error.
    Error(DeviceError),
    /// `atn`: the attention code (`CAN ` means cancelled at the scanner).
    Attention([u8; 4]),
    /// `lft`: sheets left in the feeder.
    SheetsLeft(u32),
}

impl ImgEvent {
    /// `atn CAN`: the user cancelled at the scanner (the prototype tests the
    /// first three bytes of the code). False for every other event.
    #[must_use]
    pub fn is_cancel(&self) -> bool {
        matches!(self, ImgEvent::Attention(code) if code.starts_with(b"CAN"))
    }

    /// `lft` with a number of zero, whether sent as `d000`, `i0000000` or
    /// `x0000000`: no sheets left. False for every other event.
    ///
    /// The first such event ends the job. A reply can carry several `lft`
    /// tokens (`#lftd000#lftd002`), so the caller must latch the first zero
    /// and ignore later `lft` events: a later non-zero count must not un-end
    /// the job.
    #[must_use]
    pub fn is_no_sheets_left(&self) -> bool {
        matches!(self, ImgEvent::SheetsLeft(0))
    }
}

/// An `IMG ` reply: the head's data length and the events in its token region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImgReply<'a> {
    /// Length of the image data to read next (from the head).
    pub data_len: u32,
    body: &'a [u8],
}

impl<'a> ImgReply<'a> {
    /// The events of the token region, in wire order.
    #[must_use]
    pub fn events(&self) -> ImgEvents<'a> {
        ImgEvents {
            tokens: Tokens::new(self.body),
            failed: false,
        }
    }
}

/// Iterator over the events of an [`ImgReply`]; stops after the first error.
#[derive(Debug, Clone)]
pub struct ImgEvents<'a> {
    tokens: Tokens<'a>,
    failed: bool,
}

impl Iterator for ImgEvents<'_> {
    type Item = Result<ImgEvent, TokenError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        loop {
            let token = match self.tokens.next()? {
                Ok(token) => token,
                Err(e) => {
                    self.failed = true;
                    return Some(Err(e));
                }
            };
            match event_from_token(&token) {
                Ok(Some(event)) => return Some(Ok(event)),
                Ok(None) => {}
                Err(e) => {
                    self.failed = true;
                    return Some(Err(e));
                }
            }
        }
    }
}

/// The first item of a token's value; none is [`TokenError::BadValue`].
fn first_item<'a>(token: &Token<'a>) -> Result<Item<'a>, TokenError> {
    token
        .value
        .items()
        .next()
        .ok_or(TokenError::BadValue { token: token.name })?
}

/// The event a token stands for, or `None` for a token the scan loop does not
/// act on.
fn event_from_token(token: &Token<'_>) -> Result<Option<ImgEvent>, TokenError> {
    let bad = TokenError::BadValue { token: token.name };
    let event = match &token.name {
        // The first item must be a 4-byte code whose byte 3 names the side
        // (`IMGA`, as the prototype reads it); further items are ignored.
        b"typ" => match first_item(token)? {
            Item::Code([_, _, _, b'A']) => ImgEvent::Side(Side::A),
            Item::Code([_, _, _, b'B']) => ImgEvent::Side(Side::B),
            _ => return Err(bad),
        },
        b"pst" => {
            let [width, padding, height_estimate] = numbers(token.value, token.name)?;
            ImgEvent::PageStart(PageStart {
                width,
                padding,
                height_estimate,
            })
        }
        b"pen" => {
            let [width, height] = numbers(token.value, token.name)?;
            ImgEvent::PageEnd(PageEnd { width, height })
        }
        b"err" | b"ERR" => ImgEvent::Error(DeviceError::from_value(token.value, token.name)?),
        b"atn" => match first_item(token)? {
            Item::Code(code) => ImgEvent::Attention(code),
            _ => return Err(bad),
        },
        b"lft" => {
            let [n] = numbers(token.value, token.name)?;
            ImgEvent::SheetsLeft(n)
        }
        _ => return Ok(None),
    };
    Ok(Some(event))
}

/// Read the first `N` items of a value as unsigned numbers.
fn numbers<const N: usize>(value: Value<'_>, token: [u8; 3]) -> Result<[u32; N], TokenError> {
    let bad = TokenError::BadValue { token };
    let mut out = [0u32; N];
    let mut items = value.items();
    for slot in &mut out {
        let item = items.next().ok_or_else(|| bad.clone())??;
        *slot = item
            .as_number()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| bad.clone())?;
    }
    Ok(out)
}

/// Parse an `IMG ` reply buffer (head plus token region). The head is parsed
/// here; the tokens are walked lazily by [`ImgReply::events`], which yields
/// one [`ImgEvent`] per recognised token in wire order, repeats included, and
/// skips unknown but well-formed tokens. Order matters: a `pst` belongs to the
/// latest `typ` before it, and `#atnCAN #atnTRDT` is a cancel, which a
/// summary of "the last `atn`" would lose.
///
/// # Errors
/// Any head error; [`TokenError::UnexpectedReply`] if the head is not `IMG `.
/// Token problems come out of the event iterator, which stops after the first:
/// a tokenizing error, or [`TokenError::BadValue`] if a recognised token has
/// the wrong shape (`typ` whose first item is not a 4-byte code ending in `A`
/// or `B`; `pst` or `pen` without enough non-negative numbers; `lft` not a
/// number; `atn` not a code; `err` or `ERR` whose first two items are not both
/// codes).
pub fn parse_img_reply(buf: &[u8]) -> Result<ImgReply<'_>, TokenError> {
    let reply = parse_reply(buf)?;
    if reply.head.name != *b"IMG " {
        return Err(TokenError::UnexpectedReply {
            expected: *b"IMG ",
            found: reply.head.name,
        });
    }
    Ok(ImgReply {
        data_len: reply.head.data_len,
        body: reply.body,
    })
}

/// Iterator over the `#ERR` tokens of `STAT` data; see [`stat_errors`].
#[derive(Debug, Clone)]
pub struct StatErrors<'a> {
    tokens: Tokens<'a>,
}

impl Iterator for StatErrors<'_> {
    type Item = Result<DeviceError, TokenError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            match self.tokens.next()? {
                Ok(t) if t.name == *b"ERR" => {
                    return Some(DeviceError::from_value(t.value, t.name));
                }
                Ok(_) => {}
                Err(e) => return Some(Err(e)),
            }
        }
    }
}

/// Every `#ERR` token in the data of a `STAT` reply (the 12-byte read after
/// the head, not the head's own filler).
#[must_use]
pub fn stat_errors(data: &[u8]) -> StatErrors<'_> {
    StatErrors {
        tokens: Tokens::new(data),
    }
}

/// The first `#ERR` in `STAT` data, if any.
///
/// # Errors
/// Any tokenizing error encountered before an `ERR` token is found.
pub fn first_stat_error(data: &[u8]) -> Result<Option<DeviceError>, TokenError> {
    stat_errors(data).next().transpose()
}

/// The product name in the data of an `INFO` reply (the `PRD` token's blob,
/// `ES-C320W` on the real scanner), if it has one: printable ASCII only, at
/// most 64 bytes, white space collapsed. Tokens after a tokenizing error are
/// not looked at.
#[must_use]
pub fn product_name(info: &[u8]) -> Option<String> {
    let token = Tokens::new(info)
        .map_while(Result::ok)
        .find(|t| &t.name == b"PRD")?;
    let Some(Ok(Item::Blob(blob))) = token.value.items().next() else {
        return None;
    };
    if blob.len() > 64 || !blob.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        return None;
    }
    let text = String::from_utf8_lossy(blob);
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (!text.is_empty()).then_some(text)
}

// ---------------------------------------------------------------------------
// PARA builder
// ---------------------------------------------------------------------------

/// Image format requested in `PARA`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    /// The scanner's own JPEG at this quality (1 to 100).
    Jpeg { quality: u16 },
    /// Uncompressed 24-bit rows (padded; not used by the daemon).
    Raw,
}

/// Acquisition area in pixels at the requested resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcquisitionArea {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Parameters of a `PARA` payload: duplex ADF, optional skew correction and
/// crop, 24-bit colour.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParaParams {
    pub dpi: u32,
    pub format: ImageFormat,
    /// Block size of `IMG ` data transfers.
    pub block_size: u32,
    pub area: AcquisitionArea,
    /// Ask the scanner to straighten each side (the `SKEW` flag).
    pub skew: bool,
    /// Ask the scanner to trim each side to the sheet (the `CRP ` flag);
    /// without it the scanner returns the whole acquisition area.
    pub crop: bool,
    /// Further four-byte codes for the `ADF` run, after `DPLX`, `SKEW` and
    /// `CRP ` (diagnostic; each must pass [`check_adf_flag`]). Empty unless
    /// the configuration lists some.
    pub adf_flags: Vec<[u8; 4]>,
    /// Further whole tokens appended after `#ACQ` (diagnostic; must pass
    /// [`check_para_extra`]). Empty unless the configuration gives some.
    pub extra: Vec<u8>,
}

/// The token names [`build_para`] always writes; [`check_para_extra`] refuses
/// them, so an extra token can never repeat one.
pub const OWN_PARA_TOKENS: [[u8; 3]; 8] = [
    *b"ADF", *b"COL", *b"FMT", *b"JPG", *b"RSM", *b"RSS", *b"BSZ", *b"ACQ",
];

/// Most bytes of [`ParaParams::extra`].
pub const MAX_PARA_EXTRA: usize = 256;

/// Most codes in [`ParaParams::adf_flags`].
pub const MAX_ADF_FLAGS: usize = 8;

/// Whether `code` can stand in the `ADF` run of a `PARA` request as a plain
/// four-byte code: an uppercase ASCII letter, then uppercase letters or
/// digits, then only trailing space padding (`PEDT`, `LDF `). Anything else
/// is refused, because under the item grammar a lowercase `d`, `i`, `x` or
/// `h` first byte starts a number or a length-prefixed blob that would
/// swallow the bytes after it (`h008` takes the next `#COLC024`). The code
/// is also decoded with the item grammar and must read back as exactly one
/// code. `DPLX`, `SKEW` and `CRP `, which the request already controls, are
/// refused.
///
/// # Errors
/// Why the code is refused.
pub fn check_adf_flag(code: [u8; 4]) -> Result<(), &'static str> {
    if !code.iter().all(|b| is_name_byte(*b)) {
        return Err("must be four printable ASCII characters without '#'");
    }
    let unpadded = code.iter().position(|b| *b == b' ').unwrap_or(4);
    let plain = code[0].is_ascii_uppercase()
        && code[..unpadded]
            .iter()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        && code[unpadded..].iter().all(|b| *b == b' ');
    if !plain {
        return Err(
            "must be an uppercase letter, then uppercase letters or digits, then only \
             trailing spaces",
        );
    }
    if !matches!(item_at(&code, 0), Ok(Some((Item::Code(c), 4))) if c == code) {
        return Err("does not read back as a single code");
    }
    if [*b"DPLX", *b"SKEW", *b"CRP "].contains(&code) {
        return Err("DPLX, SKEW and CRP are already set by the scan request");
    }
    Ok(())
}

/// Whether `codes` can follow `DPLX`, `SKEW` and `CRP ` in the `ADF` run: at
/// most [`MAX_ADF_FLAGS`], each passing [`check_adf_flag`], none twice.
///
/// # Errors
/// Why the list is refused.
pub fn check_adf_flags(codes: &[[u8; 4]]) -> Result<(), String> {
    if codes.len() > MAX_ADF_FLAGS {
        return Err(format!("has more than {MAX_ADF_FLAGS} codes"));
    }
    for (i, code) in codes.iter().enumerate() {
        let text = String::from_utf8_lossy(code);
        check_adf_flag(*code).map_err(|why| format!("{text:?} {why}"))?;
        if codes[..i].contains(code) {
            return Err(format!("gives {text:?} twice"));
        }
    }
    Ok(())
}

/// Whether the value of one extra token (the bytes after its three-byte
/// name) decodes completely under the item grammar: a sequence of codes,
/// `dNNN` decimals, `iNNNNNNN` integers and `xNNNNNNN` hex numbers that ends
/// exactly at the end of the value. An `h` item (a length-prefixed blob) is
/// refused, as it could take in the tokens after it.
fn check_extra_value(value: &[u8]) -> Result<(), String> {
    let mut pos = 0;
    while pos < value.len() {
        if value[pos] == b'h' {
            return Err(format!(
                "has an 'h' blob item at {pos}, which could swallow the tokens after it"
            ));
        }
        match item_at(value, pos) {
            Ok(Some((_, next))) => pos = next,
            Ok(None) => break,
            Err(e) => return Err(format!("has a value that does not decode: {e}")),
        }
    }
    if pos == value.len() {
        Ok(())
    } else {
        Err("has a value that does not end where its token ends".to_owned())
    }
}

/// Whether `extra` is a run of well-formed tokens to append to a `PARA`
/// request: at most [`MAX_PARA_EXTRA`] printable ASCII bytes, each token a
/// `#`, three ASCII letters or digits, then a value of printable ASCII
/// without `#` that decodes completely, within its own token, as a sequence
/// of items (codes, `dNNN`, `iNNNNNNN`, `xNNNNNNN`; no `h` blob). A name of
/// [`OWN_PARA_TOKENS`] or a name given twice is refused. Empty is allowed
/// (nothing is appended). What the device does with a token the scan
/// request does not normally set is not verified.
///
/// # Errors
/// Why the text is refused.
pub fn check_para_extra(extra: &[u8]) -> Result<(), String> {
    if extra.len() > MAX_PARA_EXTRA {
        return Err(format!("is longer than {MAX_PARA_EXTRA} characters"));
    }
    if extra.is_empty() {
        return Ok(());
    }
    if let Some(i) = extra.iter().position(|b| !(0x20..=0x7e).contains(b)) {
        return Err(format!(
            "has a character that is not printable ASCII at {i}"
        ));
    }
    if extra[0] != b'#' {
        return Err("must start with '#'".to_owned());
    }
    let mut seen: Vec<[u8; 3]> = Vec::new();
    for token in extra[1..].split(|b| *b == b'#') {
        let Some(name) = token.first_chunk::<3>() else {
            return Err("has a token shorter than '#' and a three-letter name".to_owned());
        };
        if !name.iter().all(u8::is_ascii_alphanumeric) {
            return Err(format!(
                "has a token name that is not three letters or digits: {:?}",
                String::from_utf8_lossy(name)
            ));
        }
        if OWN_PARA_TOKENS.contains(name) {
            return Err(format!(
                "repeats #{}, which the scan request already sets",
                String::from_utf8_lossy(name)
            ));
        }
        if seen.contains(name) {
            return Err(format!("gives #{} twice", String::from_utf8_lossy(name)));
        }
        seen.push(*name);
        check_extra_value(&token[3..])
            .map_err(|why| format!("token #{} {why}", String::from_utf8_lossy(name)))?;
    }
    Ok(())
}

/// Whether `payload`, as [`build_para`] made it from `p`, decodes back to
/// the expected tokens: the request's own tokens in order, the `ADF` run as
/// exactly the expected codes, then each extra token intact.
fn para_reads_back(payload: &[u8], p: &ParaParams) -> bool {
    let mut expected_names: Vec<[u8; 3]> = vec![*b"ADF", *b"COL", *b"FMT"];
    if matches!(p.format, ImageFormat::Jpeg { .. }) {
        expected_names.push(*b"JPG");
    }
    expected_names.extend([*b"RSM", *b"RSS", *b"BSZ", *b"ACQ"]);
    let mut adf: Vec<Item<'_>> = vec![Item::Code(*b"DPLX")];
    if p.skew {
        adf.push(Item::Code(*b"SKEW"));
    }
    if p.crop {
        adf.push(Item::Code(*b"CRP "));
    }
    adf.extend(p.adf_flags.iter().map(|code| Item::Code(*code)));
    let extras: Vec<&[u8]> = if p.extra.is_empty() {
        Vec::new()
    } else {
        p.extra[1..].split(|b| *b == b'#').collect()
    };
    let Ok(tokens) = Tokens::new(payload).collect::<Result<Vec<_>, _>>() else {
        return false;
    };
    if tokens.len() != expected_names.len() + extras.len() {
        return false;
    }
    let (own, appended) = tokens.split_at(expected_names.len());
    let own_ok = own
        .iter()
        .zip(&expected_names)
        .all(|(token, name)| token.name == *name);
    let adf_ok = own[0]
        .value
        .items()
        .collect::<Result<Vec<_>, _>>()
        .is_ok_and(|items| items == adf);
    let extras_ok = appended
        .iter()
        .zip(&extras)
        .all(|(token, text)| token.name[..] == text[..3] && token.value.bytes() == &text[3..]);
    own_ok && adf_ok && extras_ok
}

impl ParaParams {
    /// The prototype's choice: 8.5 x 14 in from the origin, 1 MiB blocks,
    /// skew correction and crop on. Width is rounded half up as
    /// JavaScript's `Math.round` does.
    #[must_use]
    pub fn us_legal(dpi: u32, format: ImageFormat) -> Self {
        let width = u32::try_from((u64::from(dpi) * 17).div_ceil(2)).unwrap_or(u32::MAX);
        ParaParams {
            dpi,
            format,
            block_size: DEFAULT_BLOCK_SIZE,
            area: AcquisitionArea {
                x: 0,
                y: 0,
                width,
                height: dpi.saturating_mul(14),
            },
            skew: true,
            crop: true,
            adf_flags: Vec::new(),
            extra: Vec::new(),
        }
    }
}

fn int7(n: u32, field: &'static str) -> Result<[u8; 8], TokenError> {
    i32::try_from(n)
        .map_err(|_| TokenError::ValueOutOfRange { field })
        .and_then(|n| encode_int(n).map_err(|_| TokenError::ValueOutOfRange { field }))
}

/// Build the `PARA` payload, byte for byte as the prototype does:
/// `#ADFDPLXSKEWCRP #COLC024` then `#FMTJPG #JPGdNNN` or `#FMTRAW `, then
/// `#RSMdNNN#RSSdNNN` (`i` + 7 digits above 999 dpi), `#BSZi…` and
/// `#ACQ` with four `i` + 7 digit numbers.
///
/// The `ADF` token is a run of four-byte codes (`DPLX`, `SKEW`, `CRP `, the
/// last padded with a space), so a flag that is off is left out whole:
/// `#ADFDPLXSKEW#COL…`, `#ADFDPLXCRP #COL…` or `#ADFDPLX#COL…`. The
/// diagnostic [`ParaParams::adf_flags`] follow in the same run
/// (`#ADFDPLXSKEWCRP PEDT#COL…`), and [`ParaParams::extra`] is appended
/// after `#ACQ`; both empty give the prototype's bytes.
///
/// # Errors
/// [`TokenError::ValueOutOfRange`] for a JPEG quality outside 1 to 100, a
/// resolution outside 1 to 9999999, a block size or area value above
/// 9999999, ADF flags that fail [`check_adf_flags`] (too many, one that fails
/// [`check_adf_flag`], or one given twice), or extra tokens that fail
/// [`check_para_extra`]. The finished payload is decoded again and must give
/// the expected tokens (the `ADF` run as exactly the expected codes, the
/// extras after `#ACQ` intact); if not, the same error.
pub fn build_para(p: &ParaParams) -> Result<Vec<u8>, TokenError> {
    if check_adf_flags(&p.adf_flags).is_err() {
        return Err(TokenError::ValueOutOfRange { field: "adf flag" });
    }
    if check_para_extra(&p.extra).is_err() {
        return Err(TokenError::ValueOutOfRange {
            field: "extra parameters",
        });
    }
    let mut out = Vec::with_capacity(128 + p.extra.len());
    out.extend_from_slice(b"#ADFDPLX");
    if p.skew {
        out.extend_from_slice(b"SKEW");
    }
    if p.crop {
        out.extend_from_slice(b"CRP ");
    }
    for code in &p.adf_flags {
        out.extend_from_slice(code);
    }
    out.extend_from_slice(b"#COLC024");
    match p.format {
        ImageFormat::Jpeg { quality } => {
            if !(1..=100).contains(&quality) {
                return Err(TokenError::ValueOutOfRange {
                    field: "jpeg quality",
                });
            }
            out.extend_from_slice(b"#FMTJPG #JPG");
            out.extend_from_slice(&encode_decimal(u32::from(quality))?);
        }
        ImageFormat::Raw => out.extend_from_slice(b"#FMTRAW "),
    }
    if p.dpi == 0 {
        return Err(TokenError::ValueOutOfRange { field: "dpi" });
    }
    for tag in [b"#RSM", b"#RSS"] {
        out.extend_from_slice(tag);
        if p.dpi > 999 {
            out.extend_from_slice(&int7(p.dpi, "dpi")?);
        } else {
            out.extend_from_slice(&encode_decimal(p.dpi)?);
        }
    }
    out.extend_from_slice(b"#BSZ");
    out.extend_from_slice(&int7(p.block_size, "block size")?);
    out.extend_from_slice(b"#ACQ");
    for n in [p.area.x, p.area.y, p.area.width, p.area.height] {
        out.extend_from_slice(&int7(n, "acquisition area")?);
    }
    out.extend_from_slice(&p.extra);
    if !para_reads_back(&out, p) {
        return Err(TokenError::ValueOutOfRange {
            field: "scan request tokens",
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
