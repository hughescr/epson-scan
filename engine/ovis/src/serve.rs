//! Server protocol (version 1): framing, request validation, reply builders,
//! the model hash and a GPU-free request loop. `src/bin/ovis-serve.rs` wires
//! the loop to a loaded [`crate::Engine`]. See ARCHITECTURE.md, "Server
//! protocol".
//!
//! A frame is a 4-byte big-endian length, a UTF-8 JSON header of that many
//! bytes, and (requests only) the page images back to back. Malformed input
//! never panics: it ends in an error reply and either the next request
//! (`bad-request`) or exit status 2 (`framing`, `too-large`).

use crate::pipeline::{Error, PageText};
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::io::{self, Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub const ENGINE: &str = "ovis";
pub const PROTOCOL: u32 = 1;
/// Largest request header; a length of 0 or above this is a framing error.
pub const MAX_HEADER: usize = 1 << 20;
pub const MAX_ITEMS: usize = 256;
pub const MAX_ITEM_BYTES: u64 = 64 << 20;
pub const MAX_REQUEST_BYTES: u64 = 1 << 30;
/// Largest safetensors header length the model hash accepts.
pub const MAX_SAFETENSORS_HEADER: u64 = 100 << 20;
/// Accepted range of the `max_pixels` option (448^2 to 4096^2).
pub const MAX_PIXELS_RANGE: std::ops::RangeInclusive<u64> = 200_704..=16_777_216;
/// Longest `hint_text` of an item, in bytes of UTF-8 (a longer one is a bad
/// request; the parent cuts its hints to this).
pub const MAX_HINT_BYTES: usize = lookup_draft::live::MAX_HINT_BYTES;
/// The optional request options this server accepts, listed in its hello:
/// `spec` (and with it the items' `hint_text`).
pub const OPTIONS: [&str; 1] = ["spec"];

// ------------------------------------------------------------------ types

/// Per-request options (`options` object of the request).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Options {
    /// `ReadOptions::max_pixels`; `None`: the engine default.
    pub max_pixels: Option<usize>,
    /// `spec`: decode in speculative verify rounds with live proposals
    /// (`ReadOptions::live`); off unless asked for.
    pub spec: bool,
}

/// One item of a request: its id, its image, and its hint (`hint_text`, at
/// most [`MAX_HINT_BYTES`]; page text, never logged).
#[derive(Clone, PartialEq, Eq)]
pub struct Item {
    pub id: u64,
    pub data: Vec<u8>,
    pub hint: Option<String>,
}

impl std::fmt::Debug for Item {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let hint = self.hint.as_ref().map(String::len);
        write!(f, "Item {{ id: {}, data: {} bytes, hint: {hint:?} bytes }}", self.id, self.data.len())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub id: u64,
    pub items: Vec<Item>,
    pub options: Options,
}

/// The outcome of one item, as the handler reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ItemResult {
    Text(String),
    /// The bytes could not be decoded or sized (the decoder's message).
    Image(String),
    /// The page hit its token limit; the partial text is never sent.
    Truncated,
    /// Engine or GPU failure for this item, or a panic.
    Engine(String),
}

/// What the parent learns about the loaded model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hello {
    /// Canonical model directory.
    pub dir: String,
    /// `fnv1a64:` + 16 hex digits, see [`model_hash`].
    pub hash: String,
    /// The hello lists `spec` in its `options` ([`OPTIONS`]); false for a
    /// server started with `--no-spec`, which lists none (its requests may
    /// still carry `spec` and hints: they are read plain).
    pub spec: bool,
}

/// How the process ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    /// Stdin closed at a frame boundary.
    Clean,
    /// The model could not be loaded.
    Load,
    /// The stream is out of step (framing or too-large error).
    OutOfStep,
    /// A frame could not be written (the parent went away).
    OutputClosed,
    /// A handler call panicked: its reply was written with `"exiting": true`
    /// and the engine is not trusted with another request.
    Poisoned,
}

impl Exit {
    pub fn code(self) -> u8 {
        match self {
            Exit::Clean => 0,
            Exit::Load | Exit::OutputClosed => 1,
            Exit::OutOfStep => 2,
            Exit::Poisoned => 3,
        }
    }
}

/// The `engine` detail of every item of a request whose handler call panicked.
pub const PANICKED: &str = "engine panicked";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultKind {
    Framing,
    TooLarge,
}

impl FaultKind {
    pub fn name(self) -> &'static str {
        match self {
            FaultKind::Framing => "framing",
            FaultKind::TooLarge => "too-large",
        }
    }
}

/// The stream is out of step: the server replies once and exits with status 2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fault {
    pub kind: FaultKind,
    /// The request id, when the header got far enough to tell.
    pub id: Option<u64>,
    pub message: String,
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kind.name(), self.message)
    }
}
impl std::error::Error for Fault {}

fn framing(id: Option<u64>, message: impl Into<String>) -> Fault {
    Fault { kind: FaultKind::Framing, id, message: message.into() }
}

fn too_large(id: Option<u64>, message: impl Into<String>) -> Fault {
    Fault { kind: FaultKind::TooLarge, id, message: message.into() }
}

fn io_fault(id: Option<u64>, e: &io::Error) -> Fault {
    framing(id, format!("read error: {:?}", e.kind()))
}

/// The next unit of input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Next {
    /// EOF exactly at a frame boundary.
    End,
    Request(Request),
    /// Well framed but invalid (`bad-request`); its payload was consumed.
    Rejected {
        id: Option<u64>,
        message: String,
    },
}

// ---------------------------------------------------------------- reading

/// Read into `buf` until it is full or the input ends; returns the bytes read.
fn fill<R: Read>(r: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

/// Clip text taken from the request before it goes into a message.
fn clip(s: &str) -> String {
    s.chars().take(40).collect()
}

fn parse_options(v: Option<&Value>) -> Result<Options, String> {
    let Some(v) = v else { return Ok(Options::default()) };
    let Some(map) = v.as_object() else { return Err("options must be an object".into()) };
    let mut o = Options::default();
    for (k, val) in map {
        match k.as_str() {
            "max_pixels" => {
                let x = val.as_u64().filter(|x| MAX_PIXELS_RANGE.contains(x));
                let x = x.ok_or_else(|| format!("max_pixels must be an integer in {}..={}", MAX_PIXELS_RANGE.start(), MAX_PIXELS_RANGE.end()))?;
                o.max_pixels = Some(usize::try_from(x).map_err(|_| "max_pixels out of range".to_string())?);
            }
            "spec" => o.spec = val.as_bool().ok_or("spec must be true or false")?,
            other => return Err(format!("unknown option {}", clip(other))),
        }
    }
    Ok(o)
}

/// An item's `hint_text`: absent, or a string of at most [`MAX_HINT_BYTES`].
fn parse_hint(item: u64, v: Option<&Value>) -> Result<Option<String>, String> {
    match v {
        None => Ok(None),
        Some(Value::String(s)) if s.len() <= MAX_HINT_BYTES => Ok(Some(s.clone())),
        Some(Value::String(s)) => Err(format!("item {item}: hint_text of {} bytes, at most {MAX_HINT_BYTES}", s.len())),
        Some(_) => Err(format!("item {item}: hint_text must be a string")),
    }
}

/// Request-level checks that need no payload. Returns the request id,
/// options and each item's hint.
fn validate(obj: &Map<String, Value>, spec: &[(u64, u64)], hints: &[Option<&Value>]) -> Result<(u64, Options, Vec<Option<String>>), String> {
    if obj.get("type").and_then(Value::as_str) != Some("read") {
        return Err("type must be \"read\"".into());
    }
    let id = obj.get("id").and_then(Value::as_u64).ok_or("id missing or not an unsigned integer")?;
    if spec.is_empty() {
        return Err("no items".into());
    }
    let mut seen = HashSet::with_capacity(spec.len());
    for &(item, len) in spec {
        if !seen.insert(item) {
            return Err(format!("duplicate item id {item}"));
        }
        if len == 0 {
            return Err(format!("item {item} has len 0"));
        }
    }
    let options = parse_options(obj.get("options"))?;
    let hints = spec.iter().zip(hints).map(|(&(item, _), &h)| parse_hint(item, h)).collect::<Result<_, _>>()?;
    Ok((id, options, hints))
}

/// Read one request frame (header and payload).
///
/// `Err` means the stream is out of step and cannot be continued. Nothing is
/// allocated for a payload before its length passed the limits.
pub fn read_request<R: Read>(r: &mut R) -> Result<Next, Fault> {
    let mut len = [0u8; 4];
    match fill(r, &mut len).map_err(|e| io_fault(None, &e))? {
        0 => return Ok(Next::End),
        4 => {}
        n => return Err(framing(None, format!("end of input after {n} of 4 length bytes"))),
    }
    let len = u32::from_be_bytes(len) as usize;
    if len == 0 || len > MAX_HEADER {
        return Err(framing(None, format!("header length {len} is outside 1..={MAX_HEADER}")));
    }
    let mut header = vec![0u8; len];
    if fill(r, &mut header).map_err(|e| io_fault(None, &e))? < len {
        return Err(framing(None, "end of input inside the header"));
    }
    let Value::Object(obj) = serde_json::from_slice::<Value>(&header).map_err(|e| framing(None, format!("header is not JSON: {e}")))? else {
        return Err(framing(None, "header is not a JSON object"));
    };
    let known_id = obj.get("id").and_then(Value::as_u64);

    // The payload length must be known: items is a list of {id, len} of u64.
    let list = obj.get("items").and_then(Value::as_array).ok_or_else(|| framing(known_id, "items missing or not a list"))?;
    let mut spec: Vec<(u64, u64)> = Vec::with_capacity(list.len());
    let mut hints: Vec<Option<&Value>> = Vec::with_capacity(list.len());
    for e in list {
        match (e.get("id").and_then(Value::as_u64), e.get("len").and_then(Value::as_u64)) {
            (Some(id), Some(len)) => {
                spec.push((id, len));
                hints.push(e.get("hint_text"));
            }
            _ => return Err(framing(known_id, "an item is not {id, len} with unsigned integer values")),
        }
    }
    if spec.len() > MAX_ITEMS {
        return Err(too_large(known_id, format!("{} items, at most {MAX_ITEMS}", spec.len())));
    }
    if let Some(&(item, len)) = spec.iter().find(|s| s.1 > MAX_ITEM_BYTES) {
        return Err(too_large(known_id, format!("item {item} has len {len}, at most {MAX_ITEM_BYTES}")));
    }
    let total = spec.iter().fold(0u64, |a, s| a.saturating_add(s.1));
    if total > MAX_REQUEST_BYTES {
        return Err(too_large(known_id, format!("payload of {total} bytes, at most {MAX_REQUEST_BYTES}")));
    }

    match validate(&obj, &spec, &hints) {
        Err(message) => {
            // Skip the payload without keeping it.
            let skipped = io::copy(&mut r.by_ref().take(total), &mut io::sink()).map_err(|e| io_fault(known_id, &e))?;
            if skipped < total {
                return Err(framing(known_id, "end of input inside the payload"));
            }
            Ok(Next::Rejected { id: known_id, message })
        }
        Ok((id, options, hints)) => {
            let mut items = Vec::with_capacity(spec.len());
            for ((item, len), hint) in spec.into_iter().zip(hints) {
                let mut data = Vec::with_capacity(len.min(1 << 20) as usize);
                let got = r.by_ref().take(len).read_to_end(&mut data).map_err(|e| io_fault(Some(id), &e))?;
                if got as u64 != len {
                    return Err(framing(Some(id), "end of input inside the payload"));
                }
                items.push(Item { id: item, data, hint });
            }
            Ok(Next::Request(Request { id, items, options }))
        }
    }
}

// ---------------------------------------------------------------- writing

/// Write one frame (length, header) and flush.
pub fn write_frame<W: Write>(w: &mut W, header: &[u8]) -> io::Result<()> {
    let len = u32::try_from(header.len()).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "frame header over 4 GiB"))?;
    let mut frame = Vec::with_capacity(4 + header.len());
    frame.extend_from_slice(&len.to_be_bytes());
    frame.extend_from_slice(header);
    w.write_all(&frame)?;
    w.flush()
}

fn to_bytes(v: &Value) -> Vec<u8> {
    serde_json::to_vec(v).unwrap_or_default()
}

pub fn hello_json(h: &Hello) -> Vec<u8> {
    to_bytes(&json!({
        "type": "hello",
        "protocol": PROTOCOL,
        "engine": ENGINE,
        "model": {"dir": h.dir, "hash": h.hash},
        "limits": {"max_items": MAX_ITEMS, "max_item_bytes": MAX_ITEM_BYTES, "max_request_bytes": MAX_REQUEST_BYTES},
        "options": if h.spec { &OPTIONS[..] } else { &[] },
    }))
}

/// `kind`: `framing`, `too-large`, `bad-request` or `load`.
pub fn error_json(id: Option<u64>, kind: &str, message: &str) -> Vec<u8> {
    to_bytes(&json!({"type": "error", "id": id, "kind": kind, "message": message}))
}

/// Reply to a read: one entry per item, in request order, with the request's
/// item ids. `results` must be as long as `item_ids` (see [`serve`], which
/// pads). `exiting` adds `"exiting": true`: the server exits after this reply.
pub fn reply_json(id: u64, seconds: f64, item_ids: &[u64], results: &[ItemResult], exiting: bool) -> Vec<u8> {
    let entries: Vec<Value> = item_ids
        .iter()
        .zip(results)
        .map(|(&item, r)| match r {
            ItemResult::Text(t) => json!({"id": item, "text": t}),
            ItemResult::Image(d) => json!({"id": item, "error": "image", "detail": d}),
            ItemResult::Truncated => json!({"id": item, "error": "truncated"}),
            ItemResult::Engine(d) => json!({"id": item, "error": "engine", "detail": d}),
        })
        .collect();
    let mut reply = json!({"type": "result", "id": id, "seconds": seconds, "items": entries});
    if exiting {
        reply["exiting"] = Value::Bool(true);
    }
    to_bytes(&reply)
}

/// Map the library's per-page results. A page that did not stop on a stop
/// token (token limit reached) is `Truncated`: its partial text is dropped.
pub fn map_page_results(results: Vec<Result<PageText, Error>>) -> Vec<ItemResult> {
    results
        .into_iter()
        .map(|r| match r {
            Ok(p) if p.stopped => ItemResult::Text(p.text),
            Ok(_) => ItemResult::Truncated,
            Err(Error::Image(e)) => ItemResult::Image(e),
            Err(Error::Engine(e)) => ItemResult::Engine(e),
        })
        .collect()
}

// ------------------------------------------------------------------- loop

/// Serve requests from `input` until it ends: write the hello, then answer
/// each request with one handler call, which owns the request (its item
/// bytes are not copied). `log` receives the stderr lines (counts and
/// seconds only, never text).
///
/// A panic in the handler is caught: every item of that request is answered
/// as an `engine` error with detail [`PANICKED`], the reply carries
/// `"exiting": true`, nothing more is read, and the result is
/// [`Exit::Poisoned`]. The panic payload is never logged.
pub fn serve<R: Read, W: Write>(
    mut input: R,
    mut output: W,
    hello: &Hello,
    mut log: impl FnMut(&str),
    mut handler: impl FnMut(Request) -> Vec<ItemResult>,
) -> Exit {
    if write_frame(&mut output, &hello_json(hello)).is_err() {
        return Exit::OutputClosed;
    }
    loop {
        match read_request(&mut input) {
            Ok(Next::End) => return Exit::Clean,
            Ok(Next::Rejected { id, message }) => {
                log("error bad-request");
                if write_frame(&mut output, &error_json(id, "bad-request", &message)).is_err() {
                    return Exit::OutputClosed;
                }
            }
            Ok(Next::Request(req)) => {
                let id = req.id;
                let item_ids: Vec<u64> = req.items.iter().map(|i| i.id).collect();
                let n = item_ids.len();
                let t = Instant::now();
                // The handler is never called again after a panic, so no
                // state it may have left half-updated is observed.
                let outcome = catch_unwind(AssertUnwindSafe(|| handler(req)));
                let seconds = t.elapsed().as_secs_f64();
                let poisoned = outcome.is_err();
                let mut results = outcome.unwrap_or_default();
                if poisoned {
                    results = vec![ItemResult::Engine(PANICKED.into()); n];
                }
                results.truncate(n);
                results.resize(n, ItemResult::Engine("no result for this item".into()));
                let ok = results.iter().filter(|r| matches!(r, ItemResult::Text(_))).count();
                let tail = if poisoned { ", engine panicked, exiting" } else { "" };
                log(&format!("request {id}: {n} items, {ok} ok, {} failed, {seconds:.2} s{tail}", n - ok));
                let written = write_frame(&mut output, &reply_json(id, seconds, &item_ids, &results, poisoned));
                if poisoned {
                    return Exit::Poisoned;
                }
                if written.is_err() {
                    return Exit::OutputClosed;
                }
            }
            Err(fault) => {
                log(&format!("error {}", fault.kind.name()));
                let _ = write_frame(&mut output, &error_json(fault.id, fault.kind.name(), &fault.message));
                return Exit::OutOfStep;
            }
        }
    }
}

// ---------------------------------------------------------- stdin watcher

/// How long a server whose stdin has closed may go on (loading its model, or
/// in the middle of a request) before it ends itself.
pub const ORPHAN_GRACE: Duration = Duration::from_secs(2);

/// The server's input, read on a thread of its own from the start (see
/// [`watch_input`]); the bytes come through it in order, and its end is the
/// input's end.
pub struct WatchedInput {
    chunks: mpsc::Receiver<Vec<u8>>,
    current: Vec<u8>,
    at: usize,
}

impl Read for WatchedInput {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        while self.at == self.current.len() {
            match self.chunks.recv() {
                Ok(chunk) => {
                    self.current = chunk;
                    self.at = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let n = buf.len().min(self.current.len() - self.at);
        buf[..n].copy_from_slice(&self.current[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

/// Read `input` on a thread of its own and hand its bytes over through the
/// returned reader (for [`serve`]). Once `input` ends (the client closed it,
/// ended or was killed), the reader ends too, and `on_end` is called `grace`
/// later, whatever the server is doing then: a server that is loading its
/// model or in the middle of a request when its client goes away does not
/// outlive it by more than `grace` (`ovis-serve` passes a call that ends the
/// process). An idle server sees the end first and returns from [`serve`]
/// on its own.
pub fn watch_input<R: Read + Send + 'static>(mut input: R, grace: Duration, on_end: impl FnOnce() + Send + 'static) -> WatchedInput {
    let (tx, chunks) = mpsc::channel();
    // Without a thread the sender is dropped with it: an empty input, and
    // the server ends at once.
    let _ = std::thread::Builder::new().name("stdin-watch".into()).spawn(move || {
        let mut buf = vec![0_u8; 64 * 1024];
        loop {
            match input.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if tx.send(buf[..n].to_vec()).is_err() {
                        break;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        drop(tx);
        std::thread::sleep(grace);
        on_end();
    });
    WatchedInput { chunks, current: Vec::new(), at: 0 }
}

// ------------------------------------------------------------- model hash

/// FNV-1a, 64 bit.
#[derive(Debug, Clone, Copy)]
pub struct Fnv64(u64);

impl Default for Fnv64 {
    fn default() -> Self {
        Fnv64(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv64 {
    pub fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    pub fn finish(&self) -> u64 {
        self.0
    }
}

#[derive(Debug)]
pub enum HashError {
    Io {
        path: PathBuf,
        source: io::Error,
    },
    /// The safetensors header length exceeds [`MAX_SAFETENSORS_HEADER`].
    HeaderTooLarge(u64),
    /// The file ends inside the header it announces.
    ShortHeader {
        want: u64,
        got: u64,
    },
}

impl std::fmt::Display for HashError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HashError::Io { path, source } => write!(f, "{}: {source}", path.display()),
            HashError::HeaderTooLarge(n) => write!(f, "safetensors header length {n} exceeds {MAX_SAFETENSORS_HEADER}"),
            HashError::ShortHeader { want, got } => write!(f, "safetensors header is {got} bytes, expected {want}"),
        }
    }
}

impl std::error::Error for HashError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            HashError::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// `fnv1a64:` + 16 hex digits over every byte of `<dir>/config.json` and the
/// first `8 + N` bytes of `<dir>/model.safetensors` (N: its little-endian u64
/// header length). Read from the files, so the parent can compute the same
/// value without loading the model.
pub fn model_hash(dir: &Path) -> Result<String, HashError> {
    let io_err = |path: &Path| {
        let path = path.to_path_buf();
        move |source: io::Error| HashError::Io { path, source }
    };
    let config = dir.join("config.json");
    let config_bytes = std::fs::read(&config).map_err(io_err(&config))?;
    let st = dir.join("model.safetensors");
    let f = std::fs::File::open(&st).map_err(io_err(&st))?;
    hash_of(&config_bytes, f, &st)
}

/// [`model_hash`] of the files the engine loaded, read from their open
/// descriptors (at offsets: their positions are not used).
pub fn model_hash_files(files: &crate::pin::ModelFiles) -> Result<String, HashError> {
    let config = files.dir().join("config.json");
    let st = files.dir().join("model.safetensors");
    let config_bytes = files.read("config.json").map_err(|source| HashError::Io { path: config, source })?;
    let f = files.file("model.safetensors").map_err(|source| HashError::Io { path: st.clone(), source })?;
    hash_of(&config_bytes, ReadAt { file: f, at: 0 }, &st)
}

/// A reader over `file` from offset `at`, which leaves the descriptor's
/// position alone.
struct ReadAt<'a> {
    file: &'a std::fs::File,
    at: u64,
}

impl Read for ReadAt<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = std::os::unix::fs::FileExt::read_at(self.file, buf, self.at)?;
        self.at += n as u64;
        Ok(n)
    }
}

fn hash_of(config: &[u8], mut f: impl Read, st: &Path) -> Result<String, HashError> {
    let io_err = |path: &Path| {
        let path = path.to_path_buf();
        move |source: io::Error| HashError::Io { path, source }
    };
    let mut h = Fnv64::default();
    h.update(config);
    let mut len = [0u8; 8];
    f.read_exact(&mut len).map_err(io_err(st))?;
    let n = u64::from_le_bytes(len);
    if n > MAX_SAFETENSORS_HEADER {
        return Err(HashError::HeaderTooLarge(n));
    }
    h.update(&len);
    let mut header = Vec::with_capacity(n as usize);
    f.take(n).read_to_end(&mut header).map_err(io_err(st))?;
    if header.len() as u64 != n {
        return Err(HashError::ShortHeader { want: n, got: header.len() as u64 });
    }
    h.update(&header);
    Ok(format!("fnv1a64:{:016x}", h.finish()))
}

// ------------------------------------------------------------ command line

pub const USAGE: &str = "usage: ovis-serve [--model-dir DIR] [--kv-budget-mib N] [--no-spec]";

/// The parsed command line.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Args {
    /// `--model-dir`; `None`: use `default_model_dir()`.
    pub model_dir: Option<PathBuf>,
    /// `--kv-budget-mib` in bytes; `None`: `ReadOptions::kv_budget`'s default.
    pub kv_budget: Option<usize>,
    /// `--no-spec`: plain decode even for requests that ask for verify
    /// rounds (their `spec` option and hints are accepted and ignored).
    pub no_spec: bool,
}

/// The command line after the program name, or `Err(message)` for anything
/// it does not accept (an unknown or repeated flag, a missing or bad value).
pub fn parse_args<I: Iterator<Item = std::ffi::OsString>>(mut args: I) -> Result<Args, String> {
    let mut out = Args::default();
    while let Some(a) = args.next() {
        match a.to_str() {
            Some("--model-dir") => {
                let v = args.next().ok_or("--model-dir needs a directory")?;
                if out.model_dir.replace(PathBuf::from(v)).is_some() {
                    return Err("--model-dir given twice".into());
                }
            }
            Some("--kv-budget-mib") => {
                let v = args.next().ok_or("--kv-budget-mib needs a number of MiB")?;
                let mib = v.to_str().and_then(|s| s.parse::<usize>().ok()).filter(|&n| n >= 1).and_then(|n| n.checked_mul(1 << 20));
                let bytes = mib.ok_or_else(|| format!("--kv-budget-mib needs a whole number of MiB from 1, got {}", clip(&v.to_string_lossy())))?;
                if out.kv_budget.replace(bytes).is_some() {
                    return Err("--kv-budget-mib given twice".into());
                }
            }
            Some("--no-spec") => {
                if std::mem::replace(&mut out.no_spec, true) {
                    return Err("--no-spec given twice".into());
                }
            }
            _ => return Err(format!("unexpected argument {}", clip(&a.to_string_lossy()))),
        }
    }
    Ok(out)
}
