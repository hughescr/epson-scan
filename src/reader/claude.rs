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
//! [`INSTRUCTION`](super::INSTRUCTION) as one user message; then stdin is
//! closed and the stream-json lines on stdout are read until the `result`
//! message, whose `result` text is the transcription. Lines that are blank or
//! not JSON, and messages of other types, are ignored.
//!
//! The stdin write, the stdout read and the stderr drain each have their own
//! thread, so a child that never reads its input or never closes its output
//! cannot block the caller; the caller waits on a channel with the call's
//! deadline and, when it passes, kills the child ([`ReadError::Timeout`]).
//! After a result the child is killed too: nothing it does after answering
//! matters.

use std::ffi::OsString;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

use super::{DEFAULT_TIMEOUT, INSTRUCTION, ReadError, Reader, Scope};

/// The system prompt of every call.
const SYSTEM_PROMPT: &str = "You transcribe scanned text exactly.";

/// How much of the child's stderr is kept for error messages.
const STDERR_LIMIT: u64 = 4096;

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

    /// The same reader with another timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// The command line after the program name.
    fn arguments(&self) -> Vec<&str> {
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
            SYSTEM_PROMPT,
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

/// Kill the child and reap it; errors are not interesting here.
fn kill(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

impl Reader for ClaudeReader {
    fn name(&self) -> &str {
        &self.name
    }

    fn scope(&self) -> Scope {
        self.scope
    }

    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        let started = Instant::now();
        let mut child = Command::new(&self.program)
            .args(self.arguments())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| ReadError::Spawn(format!("{}: {e}", self.program.to_string_lossy())))?;

        let (Some(mut stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            kill(&mut child);
            return Err(ReadError::Spawn("the child's pipes are missing".to_owned()));
        };

        // The request is built here, written there: an 8 MP image is several
        // megabytes of base64, more than a pipe buffer holds.
        let mut request = request_line(image, media_type);
        request.push('\n');
        thread::spawn(move || {
            // A child that exits early gives a broken pipe; its output says why.
            let _ = stdin.write_all(request.as_bytes());
        });

        let stderr_tail = thread::spawn(move || {
            let mut kept = Vec::new();
            let _ = stderr.take(STDERR_LIMIT).read_to_end(&mut kept);
            String::from_utf8_lossy(&kept).trim().to_owned()
        });

        let (lines, received) = mpsc::channel::<String>();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                match line {
                    Ok(line) => {
                        if lines.send(line).is_err() {
                            break;
                        }
                    }
                    // A line that is not UTF-8 is skipped like any other junk.
                    Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {}
                    Err(_) => break,
                }
            }
        });

        let deadline = started + self.timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            match received.recv_timeout(remaining) {
                Ok(line) => {
                    if let Line::Result(result) = interpret(&line) {
                        kill(&mut child);
                        return result;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    kill(&mut child);
                    return Err(ReadError::Timeout(self.timeout));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    let status = child
                        .wait()
                        .map_or_else(|e| format!("unknown exit status ({e})"), |s| s.to_string());
                    let stderr = stderr_tail.join().unwrap_or_default();
                    return Err(ReadError::Protocol(format!(
                        "the output ended without a result message ({status}){}",
                        if stderr.is_empty() {
                            String::new()
                        } else {
                            format!(": {stderr}")
                        }
                    )));
                }
            }
        }
    }
}
