//! The Claude Code CLI as a [`Reader`].
//!
//! Each call spawns the CLI once, in the stripped-down setup measured in
//! `DESIGN.md` ("Language-model access"), so that no call shares a
//! conversation with another:
//!
//! ```text
//! claude -p --model <model> --effort low --tools "" --strict-mcp-config \
//!   --setting-sources "" --disable-slash-commands --no-session-persistence \
//!   --system-prompt "You transcribe scanned text exactly." \
//!   --input-format stream-json --output-format stream-json --verbose
//! ```
//!
//! (never `--bare`, which ignores the subscription sign-in). One JSON line
//! goes to its stdin, holding the base64 image and the
//! [`INSTRUCTION`] as one user message; then stdin is
//! closed and the stream-json lines on stdout are read until the `result`
//! message, whose `result` text is the transcription. Lines that are blank or
//! not JSON, and messages of other types, are ignored.
//!
//! [`Reader::ask`] (the dispute tiebreaker) goes through the same process
//! handling and one stdin line that holds several `image` blocks, in order,
//! and then one `text` block. The caller's fixed instructions
//! ([`MultiRequest::system`](super::MultiRequest::system)) are the
//! `--system-prompt`, so page text, which is in the user message only, is
//! never in the system role; with none given, a default is used.
//!
//! # Process group and deadline
//!
//! The CLI may be a wrapper script whose descendants inherit its pipes, so
//! killing only the direct child can leave them running and the pipes open.
//! The child therefore runs in its own process group
//! ([`CommandExt::process_group`], safe std API), and whenever the call ends, by answer, error or deadline,
//! the whole group gets SIGKILL (`rustix::process::kill_process_group`, no
//! `unsafe`) and the direct child is reaped. A guard (the private `Group`)
//! does this when dropped, so no early return can skip it.
//!
//! One deadline, [`ClaudeReader::with_timeout`], covers everything: it starts
//! before the request line (the base64 of the images) is built, a call whose
//! deadline has passed by the time the build is done spawns nothing, and the
//! process gets only the time that is left. It covers the stdin
//! write, the stdout read, the stderr drain and the wait for exit. The stdin
//! writer, the stdout reader and the stderr drain each run on their own
//! thread and report over a channel; the calling thread only waits on that
//! channel (and polls for the child's exit) until the deadline, and never
//! joins a thread. A thread whose pipe a process outside the group holds open
//! simply ends when that pipe does.
//!
//! # Bounds
//!
//! The stdout reader parses as it goes and sends only the terminal outcome. A
//! line over [`MAX_LINE`] bytes, or more than [`MAX_OUTPUT`] bytes in all, is
//! a [`ReadError::TooLarge`]; nothing is buffered past those limits. The
//! stderr drain reads to the end, so a chatty child never meets a closed
//! pipe, but keeps only the last [`STDERR_TAIL`] bytes.

use std::ffi::OsString;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread;
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use rustix::process::{Pid, Signal, kill_process_group};
use serde_json::{Value, json};

use super::{DEFAULT_TIMEOUT, Deadline, INSTRUCTION, MultiRequest, ReadError, Reader, Scope};

/// The system prompt of every call.
const SYSTEM_PROMPT: &str = "You transcribe scanned text exactly.";

/// The system prompt of a multi-image question ([`Reader::ask`]).
const ASK_SYSTEM_PROMPT: &str =
    "You settle disputed words in scanned text by looking at the images.";

/// How much of the end of the child's stderr is kept for error details.
pub const STDERR_TAIL: usize = 4096;

/// The longest stdout line accepted, in bytes.
pub const MAX_LINE: usize = 32 * 1024 * 1024;

/// The most stdout accepted in one call, in bytes.
pub const MAX_OUTPUT: u64 = 64 * 1024 * 1024;

/// How often the caller looks at whether the child has exited while it waits
/// for output.
const POLL: Duration = Duration::from_millis(20);

/// How long, after the child is known to be gone and its group killed, the
/// caller waits for the last output the pipes still hold.
const GRACE: Duration = Duration::from_millis(500);

/// How long, after the group is killed, the caller waits for the stderr tail
/// (the pipe's end of file arrives at once unless a process outside the group
/// holds it).
const TAIL_WAIT: Duration = Duration::from_millis(200);

/// A reader backed by the Claude Code CLI.
#[derive(Debug, Clone)]
pub struct ClaudeReader {
    model: String,
    program: OsString,
    timeout: Duration,
    name: String,
    scope: Scope,
}

impl ClaudeReader {
    /// A reader for `model` (`haiku`, `sonnet`, ...) that runs `program`
    /// (normally `claude`) with [`DEFAULT_TIMEOUT`] and the model's default
    /// [`Scope`].
    pub fn new(model: impl Into<String>, program: impl Into<OsString>) -> Self {
        let model = model.into();
        Self {
            name: format!("claude:{model}"),
            scope: Scope::default_for_model(&model),
            model,
            program: program.into(),
            timeout: DEFAULT_TIMEOUT,
        }
    }

    /// The same reader with another scope.
    #[must_use]
    pub fn with_scope(mut self, scope: Scope) -> Self {
        self.scope = scope;
        self
    }

    /// The same reader with another timeout: the one deadline for a whole
    /// call (see the module docs).
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// The model id.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The deadline of one call.
    #[must_use]
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// The command line after the program name.
    fn arguments<'a>(&'a self, system_prompt: &'a str) -> Vec<&'a str> {
        vec![
            "-p",
            "--model",
            &self.model,
            "--effort",
            "low",
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--system-prompt",
            system_prompt,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
        ]
    }
}

/// The one stdin line: a user message with the image and the instruction.
fn request_line(image: &[u8], media_type: &str) -> String {
    json!({
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": STANDARD.encode(image),
                    },
                },
                {"type": "text", "text": INSTRUCTION},
            ],
        },
    })
    .to_string()
}

/// The one stdin line of a multi-image question: a user message with one
/// `image` block per image, in order, and then one `text` block.
fn multi_request_line(request: &MultiRequest<'_>) -> String {
    let mut content: Vec<Value> = request
        .images
        .iter()
        .map(|image| {
            json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": image.media_type,
                    "data": STANDARD.encode(image.bytes),
                },
            })
        })
        .collect();
    content.push(json!({"type": "text", "text": request.text}));
    json!({
        "type": "user",
        "message": {"role": "user", "content": content},
    })
    .to_string()
}

/// What one stdout line means.
enum Line {
    /// Not a result (blank, not JSON, another message type).
    Other,
    /// The final message, with the transcription or the failure.
    Result(Result<String, ReadError>),
}

fn interpret(line: &str) -> Line {
    let Ok(message) = serde_json::from_str::<Value>(line) else {
        return Line::Other;
    };
    if message.get("type").and_then(Value::as_str) != Some("result") {
        return Line::Other;
    }
    let text = message.get("result").and_then(Value::as_str);
    let failed = message.get("is_error").and_then(Value::as_bool) == Some(true)
        || message.get("subtype").and_then(Value::as_str) != Some("success");
    Line::Result(match (failed, text) {
        (false, Some(text)) => Ok(text.to_owned()),
        (true, text) => Err(ReadError::Protocol(format!(
            "the CLI reported an error: {}",
            text.unwrap_or("(no message)")
        ))),
        (false, None) => Err(ReadError::Protocol(
            "the result message has no result text".to_owned(),
        )),
    })
}

/// The child process and its group, killed and reaped when dropped.
///
/// The group is signalled before the child is reaped wherever the code can
/// choose, so that its id cannot have been reused; after a `try_wait` that
/// reaped the child the signal is sent at once (a group that is empty by then
/// just answers "no such process").
struct Group {
    child: Child,
    reaped: bool,
}

impl Group {
    fn new(child: Child) -> Self {
        Self {
            child,
            reaped: false,
        }
    }

    /// SIGKILL to every process in the child's group. Errors (the group is
    /// already gone) are not interesting.
    fn kill_group(&self) {
        let pid = i32::try_from(self.child.id()).ok().and_then(Pid::from_raw);
        if let Some(pid) = pid {
            let _ = kill_process_group(pid, Signal::KILL);
        }
    }

    /// Whether the child has exited (reaping it if so).
    fn exited(&mut self) -> Option<ExitStatus> {
        if self.reaped {
            return None;
        }
        let status = self.child.try_wait().ok().flatten();
        if status.is_some() {
            self.reaped = true;
        }
        status
    }

    /// Kill the whole group and reap the child. After SIGKILL the wait is
    /// short; it is not under a deadline of its own.
    fn kill_and_reap(&mut self) {
        self.kill_group();
        if !self.reaped {
            let _ = self.child.wait();
            self.reaped = true;
        }
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

/// What the stdout reader found.
enum Event {
    /// The terminal outcome: the result message, or a limit that was hit.
    Done(Result<String, ReadError>),
    /// The output ended without a result message.
    Eof,
}

/// How [`read_line_bounded`] ended.
enum LineEnd {
    /// A complete line (or the last one, unterminated) is in the buffer.
    Line,
    /// The line would exceed the limit.
    TooLong,
    /// No more input.
    Eof,
}

/// Read one line of at most `max` bytes (not counting the newline) into
/// `line`, replacing its content. Never holds more than `max` plus one buffer
/// of input.
fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    line: &mut Vec<u8>,
    max: usize,
) -> std::io::Result<LineEnd> {
    line.clear();
    let mut read_any = false;
    loop {
        let buffer = reader.fill_buf()?;
        if buffer.is_empty() {
            return Ok(if read_any {
                LineEnd::Line
            } else {
                LineEnd::Eof
            });
        }
        read_any = true;
        let (chunk, found) = match buffer.iter().position(|&b| b == b'\n') {
            Some(at) => (&buffer[..at], true),
            None => (buffer, false),
        };
        if line.len() + chunk.len() > max {
            return Ok(LineEnd::TooLong);
        }
        line.extend_from_slice(chunk);
        let used = chunk.len() + usize::from(found);
        reader.consume(used);
        if found {
            return Ok(LineEnd::Line);
        }
    }
}

/// The stdout reader's body: parse lines until the result, a limit, or the
/// end of the output, and send the one terminal event.
fn pump<R: Read>(stdout: R, events: &Sender<Event>) {
    let mut reader = BufReader::with_capacity(64 * 1024, stdout);
    let mut line = Vec::new();
    let mut total: u64 = 0;
    let send = |event| {
        let _ = events.send(event);
    };
    loop {
        match read_line_bounded(&mut reader, &mut line, MAX_LINE) {
            Ok(LineEnd::Line) => {}
            Ok(LineEnd::TooLong) => {
                return send(Event::Done(Err(ReadError::TooLarge(MAX_LINE as u64))));
            }
            Ok(LineEnd::Eof) | Err(_) => return send(Event::Eof),
        }
        total += line.len() as u64 + 1;
        if total > MAX_OUTPUT {
            return send(Event::Done(Err(ReadError::TooLarge(MAX_OUTPUT))));
        }
        // A line that is not UTF-8 is skipped like any other junk.
        if let Ok(text) = std::str::from_utf8(&line)
            && let Line::Result(result) = interpret(text)
        {
            return send(Event::Done(result));
        }
    }
}

/// The stderr drain's body: read to the end, keep the last [`STDERR_TAIL`]
/// bytes, and send them.
fn drain<R: Read>(mut stderr: R, tail: &Sender<String>) {
    let mut kept: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match stderr.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                kept.extend_from_slice(&chunk[..n]);
                if kept.len() > 2 * STDERR_TAIL {
                    kept.drain(..kept.len() - STDERR_TAIL);
                }
            }
        }
    }
    let start = kept.len().saturating_sub(STDERR_TAIL);
    let _ = tail.send(String::from_utf8_lossy(&kept[start..]).trim().to_owned());
}

/// Start `work` on a thread of its own.
fn spawn_thread(work: impl FnOnce() + Send + 'static) -> Result<(), ReadError> {
    thread::Builder::new()
        .spawn(work)
        .map(drop)
        .map_err(|e| ReadError::Spawn(format!("cannot start a thread: {e}")))
}

impl Reader for ClaudeReader {
    fn name(&self) -> &str {
        &self.name
    }

    fn scope(&self) -> Scope {
        self.scope
    }

    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        // The deadline starts before the request is built.
        let deadline = Deadline::start(self.timeout);
        let request = request_line(image, media_type);
        self.exchange(SYSTEM_PROMPT, request, deadline)
    }

    fn ask(&self, request: &MultiRequest<'_>) -> Result<String, ReadError> {
        let deadline = Deadline::start(self.timeout);
        let line = multi_request_line(request);
        let system = if request.system.is_empty() {
            ASK_SYSTEM_PROMPT
        } else {
            request.system
        };
        self.exchange(system, line, deadline)
    }
}

impl ClaudeReader {
    /// One CLI process: send `request` (one stream-json line, without its
    /// newline) and return the result text. Both [`Reader::read`] and
    /// [`Reader::ask`] go through here, so the deadline, the size caps and the
    /// process-group cleanup are the same for both. `deadline` was started
    /// before `request` was built; with no time left the program is not
    /// started.
    fn exchange(
        &self,
        system_prompt: &str,
        mut request: String,
        deadline: Deadline,
    ) -> Result<String, ReadError> {
        deadline.remaining()?;
        let deadline = deadline.at();
        let mut child = Command::new(&self.program)
            .args(self.arguments(system_prompt))
            .process_group(0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| ReadError::Spawn(format!("{}: {e}", self.program.to_string_lossy())))?;

        let (stdin, stdout, stderr) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take());
        let mut group = Group::new(child);
        let (Some(mut stdin), Some(stdout), Some(stderr)) = (stdin, stdout, stderr) else {
            return Err(ReadError::Spawn("the child's pipes are missing".to_owned()));
        };

        // The request is built here, written there: an 8 MP image is several
        // megabytes of base64, more than a pipe buffer holds.
        request.push('\n');
        spawn_thread(move || {
            // A child that exits early gives a broken pipe; its output says why.
            let _ = stdin.write_all(request.as_bytes());
        })?;
        let (tail_sender, tail) = mpsc::channel::<String>();
        spawn_thread(move || drain(stderr, &tail_sender))?;
        let (event_sender, events) = mpsc::channel::<Event>();
        spawn_thread(move || pump(stdout, &event_sender))?;

        let outcome = wait_for(&mut group, &events, deadline);
        group.kill_and_reap();
        match outcome {
            Waited::Answer(result) => result,
            Waited::Ended(status) => {
                let mut message = format!("the output ended without a result message ({status})");
                if let Ok(text) = tail.recv_timeout(TAIL_WAIT)
                    && !text.is_empty()
                {
                    message.push_str(": ");
                    message.push_str(&text);
                }
                Err(ReadError::Protocol(message))
            }
            Waited::TimedOut => Err(ReadError::Timeout(self.timeout)),
        }
    }
}

/// How the wait for the child ended.
enum Waited {
    /// The stdout reader reached a result or a limit.
    Answer(Result<String, ReadError>),
    /// The output ended, or the child exited, without a result; the exit
    /// status as text.
    Ended(String),
    /// The deadline passed.
    TimedOut,
}

/// Wait for the stdout reader's event, the child's exit, or the deadline.
fn wait_for(group: &mut Group, events: &Receiver<Event>, deadline: Instant) -> Waited {
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Waited::TimedOut;
        }
        match events.recv_timeout(remaining.min(POLL)) {
            Ok(Event::Done(result)) => return Waited::Answer(result),
            Ok(Event::Eof) | Err(RecvTimeoutError::Disconnected) => {
                return wait_for_exit(group, deadline);
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
        if let Some(status) = group.exited() {
            // The child is gone but a descendant may hold the pipes: end
            // them, then take whatever the reader still has.
            group.kill_group();
            let grace = GRACE.min(deadline.saturating_duration_since(Instant::now()));
            return match events.recv_timeout(grace) {
                Ok(Event::Done(result)) => Waited::Answer(result),
                _ => Waited::Ended(status.to_string()),
            };
        }
    }
}

/// After the output ended: wait, under the same deadline, for the child to
/// exit.
fn wait_for_exit(group: &mut Group, deadline: Instant) -> Waited {
    loop {
        if let Some(status) = group.exited() {
            return Waited::Ended(status.to_string());
        }
        if Instant::now() >= deadline {
            return Waited::TimedOut;
        }
        thread::sleep(POLL.min(deadline.saturating_duration_since(Instant::now())));
    }
}

#[cfg(test)]
mod tests;
